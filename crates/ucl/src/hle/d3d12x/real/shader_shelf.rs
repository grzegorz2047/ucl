//! The code of pipelines not built yet, kept in a file instead of the heap
//! (`UCL_SHADER_SHELF=1`, default off).
//!
//! A title can register tens of thousands of pipelines and use a few percent of them. Each lazy
//! one keeps its description and the console shaders it names, so that it can be built at its
//! first use. The shaders of all of them together are a few hundred MB that are read once, or
//! never. With the switch they are written to a file that goes with the process, and a build
//! reads its own back.
//!
//! A shader is known by its length and two 64-bit hashes; the same shader is written
//! once. What is read back is checked against both hashes. When the file cannot be made or a
//! write fails, the shaders stay in the heap as before.
use super::*;
use std::os::windows::fs::{FileExt, OpenOptionsExt};

/// Shaders are written in pieces of about this size.
const CHUNK: usize = 1 << 20;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

/// Where a shader is in the file, and what it is known by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::hle::d3d12x) struct ShelfRef {
    at: u64,
    len: u32,
    first: u64,
    second: u64,
}

#[derive(Default)]
struct Pages {
    known: HashMap<(u64, u64, u32), u64>,
    /// What is not in the file yet, and where it will go.
    tail: Vec<u8>,
    tail_at: u64,
    failed: bool,
}

pub(super) struct Shelf {
    file: std::fs::File,
    pages: Mutex<Pages>,
    kept: AtomicU64,
    reads: AtomicU64,
    bad_reads: AtomicU64,
}

/// A 64-bit hash of `bytes`, eight at a time by folded 128-bit products; another `seed` gives an
/// unrelated one. (`fnv64` goes byte by byte, too slow to do once more for every pipeline.)
fn mixed64(bytes: &[u8], seed: u64) -> u64 {
    let fold = |a: u64, b: u64| {
        let p = a as u128 * b as u128;
        (p as u64) ^ ((p >> 64) as u64)
    };
    let mut h = seed ^ bytes.len() as u64;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        h = fold(h ^ u64::from_le_bytes(w.try_into().unwrap()), 0xe703_7ed1_a0b4_28db).wrapping_add(0x8ebc_6af0_9c88_c6e3);
    }
    let mut last = [0u8; 8];
    last[..words.remainder().len()].copy_from_slice(words.remainder());
    fold(h ^ u64::from_le_bytes(last), 0x5899_65cc_7537_4cc3)
}

/// The two hashes a shader is known by.
fn hashes(bytes: &[u8]) -> (u64, u64) {
    (mixed64(bytes, 0x9e37_79b9_7f4a_7c15), mixed64(bytes, 0x2d35_8dcc_aa6c_78a5))
}

impl Shelf {
    pub(super) fn create(path: &std::path::Path) -> std::io::Result<Self> {
        // (nobody else may open it: a second process then keeps its shaders in the heap)
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .share_mode(0)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
            .open(path)?;
        Ok(Self {
            file,
            pages: Mutex::default(),
            kept: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            bad_reads: AtomicU64::new(0),
        })
    }

    /// Put `bytes` away. None when they have to stay where they are.
    pub(super) fn put(&self, bytes: &[u8]) -> Option<ShelfRef> {
        let len = u32::try_from(bytes.len()).ok().filter(|&n| n != 0)?;
        let (first, second) = hashes(bytes);
        let mut p = self.pages.lock().unwrap();
        if let Some(&at) = p.known.get(&(first, second, len)) {
            return Some(ShelfRef { at, len, first, second });
        }
        if p.failed {
            return None;
        }
        if !p.tail.is_empty() && p.tail.len() + bytes.len() > CHUNK {
            if let Err(e) = write_all_at(&self.file, &p.tail, p.tail_at) {
                // (what waits in `tail` stays there and is read from there)
                p.failed = true;
                crate::xlog_warn!("D3D12.X: shader shelf: a write failed ({e}); further shaders stay in the heap");
                return None;
            }
            p.tail_at += p.tail.len() as u64;
            p.tail.clear();
        }
        let at = p.tail_at + p.tail.len() as u64;
        p.tail.extend_from_slice(bytes);
        p.known.insert((first, second, len), at);
        let n = self.kept.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() && n >= 1024 {
            crate::xlog_info!(
                "D3D12.X: shader shelf: {n} shaders, {} MB; {} read back",
                (at + len as u64) >> 20, self.reads.load(Ordering::Relaxed),
            );
        }
        Some(ShelfRef { at, len, first, second })
    }

    /// The bytes `put` was given, or None when they cannot be read back as they were.
    pub(super) fn get(&self, r: &ShelfRef) -> Option<Arc<[u8]>> {
        let mut bytes = vec![0u8; r.len as usize];
        let waiting = {
            let p = self.pages.lock().unwrap();
            let from = r.at.checked_sub(p.tail_at).map(|o| o as usize);
            match from.and_then(|o| p.tail.get(o..o + bytes.len())) {
                Some(b) => {
                    bytes.copy_from_slice(b);
                    true
                }
                None => false,
            }
        };
        // (what has left `tail` never changes in the file)
        let read = if waiting { Ok(()) } else { read_exact_at(&self.file, &mut bytes, r.at) };
        self.reads.fetch_add(1, Ordering::Relaxed);
        if read.is_err() || hashes(&bytes) != (r.first, r.second) {
            if self.bad_reads.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_error!(
                    "D3D12.X: shader shelf: {:016x} ({} bytes at {:#x}) did not come back as it was: {:?}",
                    r.first, r.len, r.at, read.err(),
                );
            }
            return None;
        }
        Some(owned_desc::intern_shader_blob(&bytes))
    }
}

fn write_all_at(f: &std::fs::File, mut b: &[u8], mut at: u64) -> std::io::Result<()> {
    while !b.is_empty() {
        let n = f.seek_write(b, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        b = &b[n..];
        at += n as u64;
    }
    Ok(())
}

fn read_exact_at(f: &std::fs::File, mut b: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !b.is_empty() {
        let n = f.seek_read(b, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        b = &mut b[n..];
        at += n as u64;
    }
    Ok(())
}

/// The process's shelf, None without `UCL_SHADER_SHELF=1` or when its file cannot be made.
pub(super) fn shelf() -> Option<&'static Shelf> {
    static SHELF: std::sync::OnceLock<Option<Shelf>> = std::sync::OnceLock::new();
    SHELF
        .get_or_init(|| {
            if !std::env::var("UCL_SHADER_SHELF").is_ok_and(|v| v.trim() == "1") {
                return None;
            }
            // (a recorded recipe holds the shaders itself)
            if super::super::pso_recipes::enabled() {
                crate::xlog_info!("D3D12.X: shader shelf: off, pipeline recipes are being recorded");
                return None;
            }
            let dir = crate::state::data_dir();
            let _ = std::fs::create_dir_all(&dir);
            match Shelf::create(&dir.join("shader-shelf.tmp")) {
                Ok(s) => {
                    crate::xlog_info!("D3D12.X: shader shelf: the shaders of pipelines not built yet are kept in a file");
                    Some(s)
                }
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: shader shelf: no file ({e}); the shaders stay in the heap");
                    None
                }
            }
        })
        .as_ref()
}

/// Put a tracked base's shader on the process's shelf; None when it has to stay in the heap.
pub(in crate::hle::d3d12x) fn shelve_shader(bytes: &[u8]) -> Option<ShelfRef> {
    shelf()?.put(bytes)
}

/// The shader `shelve_shader` put away.
pub(in crate::hle::d3d12x) fn unshelve_shader(r: &ShelfRef) -> Option<Arc<[u8]>> {
    shelf()?.get(r)
}

/// A pipeline description whose shaders may be on the shelf.
pub(super) enum KeptDesc {
    Whole(Arc<OwnedDesc>),
    Shelved {
        shelf: &'static Shelf,
        /// Its shader pointers are cleared; in a stream each holds its shader's place in `shaders`.
        desc: OwnedDesc,
        shaders: Box<[ShelfRef]>,
        /// The description last put together, while somebody still uses it.
        last: Mutex<std::sync::Weak<OwnedDesc>>,
    },
}

impl KeptDesc {
    /// `owned` with its shaders put away on `shelf`; whole without one, or if any cannot be.
    pub(super) fn new(owned: OwnedDesc, shelf: Option<&'static Shelf>) -> Self {
        let Some(shelf) = shelf else { return KeptDesc::Whole(Arc::new(owned)) };
        let shaders: Option<Box<[ShelfRef]>> = owned.shader_blobs().iter().map(|b| shelf.put(b)).collect();
        match shaders {
            Some(shaders) if !shaders.is_empty() => match owned.without_shaders() {
                Ok(desc) => KeptDesc::Shelved { shelf, desc, shaders, last: Mutex::default() },
                Err(owned) => KeptDesc::Whole(Arc::new(owned)),
            },
            _ => KeptDesc::Whole(Arc::new(owned)),
        }
    }

    /// The description as it was given. None only when a shader cannot be read back.
    pub(super) fn whole(&self) -> Option<Arc<OwnedDesc>> {
        match self {
            KeptDesc::Whole(d) => Some(d.clone()),
            KeptDesc::Shelved { shelf, desc, shaders, last } => {
                let mut last = last.lock().unwrap();
                if let Some(d) = last.upgrade() {
                    return Some(d);
                }
                let blobs: Option<Box<[Arc<[u8]>]>> = shaders.iter().map(|r| shelf.get(r)).collect();
                let d = Arc::new(desc.with_shaders(blobs?)?);
                *last = Arc::downgrade(&d);
                Some(d)
            }
        }
    }

    /// What a compute pipeline's shader is known by, when it is on the shelf.
    pub(super) fn only_shader(&self) -> Option<ShelfRef> {
        match self {
            KeptDesc::Shelved { shaders, .. } if shaders.len() == 1 => Some(shaders[0]),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
