//! `UCL_DS_VERIFY=1` (default off): are the bytes of a request still at its destination when the title
//! is told that the request is done?
//!
//! The title does not touch a destination before the status, fence or event after the request, so
//! other bytes there are lost or were written over by something else. Each queue worker keeps what
//! it delivered since the last such entry and reads it again right before the entry: bytes that
//! differ already after the copy (`copied`), or only later (`told`). A file request that is not
//! compressed is read from the file once more (zlib data has its own checksum). Payload bytes are
//! never logged. Not seen: what happens after the title was told, and page lists the title rewrites.

use super::{cpu_range, read_exact_at, read_own, FileInner, Request};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// Deliveries kept between two entries the title waits for; the oldest go first past it.
const KEPT: usize = 4096;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_DS_VERIFY").is_ok_and(|v| v.trim() == "1"))
}

enum Place {
    At(usize),
    Pages(Vec<usize>, usize),
}

struct Delivery {
    place: Place,
    len: usize,
    hash: u64,
    at: std::time::Instant,
}

thread_local! {
    static RECENT: RefCell<Vec<Delivery>> = const { RefCell::new(Vec::new()) };
}

static CHECKED: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static COPIED_DIFFERS: AtomicU64 = AtomicU64::new(0);
static TOLD_DIFFERS: AtomicU64 = AtomicU64::new(0);
static UNREADABLE: AtomicU64 = AtomicU64::new(0);
static UNCHECKED: AtomicU64 = AtomicU64::new(0);
static FILE_DIFFERS: AtomicU64 = AtomicU64::new(0);
static FILE_CHECKED: AtomicU64 = AtomicU64::new(0);

enum ReadResult {
    Ok(Vec<u8>),
    Unreadable,
    OutOfMemory,
}

fn try_zeroed(len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    out.resize(len, 0);
    Some(out)
}

fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ bytes.len() as u64;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(13);
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(13);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

impl Place {
    fn read(&self, len: usize) -> ReadResult {
        let Some(mut out) = try_zeroed(len) else {
            return ReadResult::OutOfMemory;
        };
        let ok = match self {
            Place::At(at) => {
                crate::hle::kernelx::bring_back(*at, len);
                unsafe { read_own(*at, out.as_mut_ptr(), len) }
            }
            Place::Pages(pages, offset) => unsafe { crate::hle::kernelx::read_physical_pages(pages, *offset, &mut out) },
        };
        if ok { ReadResult::Ok(out) } else { ReadResult::Unreadable }
    }

    fn overlaps(&self, len: usize, other: &Place, other_len: usize) -> bool {
        match (self, other) {
            (Place::At(a), Place::At(b)) => *a < b.saturating_add(other_len) && *b < a.saturating_add(len),
            (Place::Pages(a, _), Place::Pages(b, _)) => a.iter().any(|p| b.contains(p)),
            // (an address and a page number can be the same memory: not told here)
            _ => false,
        }
    }

    fn name(&self) -> String {
        match self {
            Place::At(at) => format!("{at:#x}"),
            Place::Pages(pages, offset) => format!("page {:#x} of {} + {offset:#x}", pages.first().copied().unwrap_or(0), pages.len()),
        }
    }
}

/// The first and last byte that differ and how many, and whether all of those are zero now.
fn difference(was: &[u8], now: &[u8]) -> Option<(usize, usize, usize, bool)> {
    let mut differ = was.iter().zip(now).enumerate().filter(|(_, (a, b))| a != b).map(|(i, (_, b))| (i, *b));
    let (first, b) = differ.next()?;
    let (mut last, mut n, mut zero) = (first, 1, b == 0);
    for (i, b) in differ {
        last = i;
        n += 1;
        zero &= b == 0;
    }
    Some((first, last, n, zero))
}

fn tell(count: &AtomicU64, line: impl FnOnce() -> String) {
    let k = count.fetch_add(1, Relaxed) + 1;
    if k <= 40 || k.is_power_of_two() {
        crate::xlog_error!("DirectStorage check #{k}: {}", line());
    }
}

fn keep(place: Place, payload: &[u8]) {
    if payload.is_empty() {
        return;
    }
    match place.read(payload.len()) {
        ReadResult::OutOfMemory => {
            tell(&UNCHECKED, || format!("{} bytes at {} skipped (out of memory)", payload.len(), place.name()));
            return;
        }
        ReadResult::Unreadable => {
            CHECKED.fetch_add(1, Relaxed);
            BYTES.fetch_add(payload.len() as u64, Relaxed);
            tell(&UNREADABLE, || format!("{} bytes at {} cannot be read right after the copy", payload.len(), place.name()));
        }
        ReadResult::Ok(now) => {
            CHECKED.fetch_add(1, Relaxed);
            BYTES.fetch_add(payload.len() as u64, Relaxed);
            if let Some((first, last, n, zero)) = difference(payload, &now) {
                tell(&COPIED_DIFFERS, || {
                    format!("{n} of {} bytes at {} differ right after the copy (+{first:#x}..=+{last:#x}, {})", payload.len(), place.name(), if zero { "zeros now" } else { "other bytes now" })
                });
                return;
            }
        }
    }
    RECENT.with_borrow_mut(|r| {
        // (a later request into the same bytes: the earlier one's are gone rightly)
        r.retain(|d| !d.place.overlaps(d.len, &place, payload.len()));
        if r.len() >= KEPT {
            r.remove(0);
        }
        r.push(Delivery { hash: hash(payload), len: payload.len(), at: std::time::Instant::now(), place });
    });
}

/// `payload` was copied to the CPU address `at`.
pub(super) fn copied(at: usize, payload: &[u8]) {
    if enabled() {
        keep(Place::At(at), payload);
    }
}

/// `payload` was copied into the physical pages `pages`.
pub(super) fn copied_to_pages(pages: &[usize], offset: usize, payload: &[u8]) {
    if enabled() {
        keep(Place::Pages(pages.to_vec(), offset), payload);
    }
}

/// `source`, read for `r`, against the file once more, when nothing else would tell.
pub(super) fn source(r: &Request, file: Option<&FileInner>, source: &[u8]) {
    if !enabled() || r.zlib() || r.memory_source() {
        return;
    }
    let Some(f) = file.and_then(FileInner::acquire_reader) else { return };
    let Some(mut again) = try_zeroed(source.len()) else {
        UNCHECKED.fetch_add(1, Relaxed);
        return;
    };
    if read_exact_at(&f, r.offset, &mut again).is_err() {
        return;
    }
    FILE_CHECKED.fetch_add(1, Relaxed);
    if let Some((first, last, n, zero)) = difference(source, &again) {
        tell(&FILE_DIFFERS, || format!("two reads of {} bytes at file offset {:#x} differ in {n} bytes (+{first:#x}..=+{last:#x}, {})", source.len(), r.offset, if zero { "zeros the second time" } else { "other bytes" }));
    }
}

/// Right before the title is told that this worker's requests are done (`what`).
pub(super) fn before_told(what: &str) {
    if !enabled() {
        return;
    }
    for d in RECENT.take() {
        // (memory the title gave back meanwhile cannot be read: no fault of the delivery)
        let now = match d.place.read(d.len) {
            ReadResult::Ok(now) => now,
            ReadResult::Unreadable => {
                UNREADABLE.fetch_add(1, Relaxed);
                continue;
            }
            ReadResult::OutOfMemory => {
                UNCHECKED.fetch_add(1, Relaxed);
                continue;
            }
        };
        if hash(&now) != d.hash {
            tell(&TOLD_DIFFERS, || {
                let zeros = now.iter().filter(|b| **b == 0).count();
                format!("{} bytes at {} were right after the copy and are others {} us later, before the title is told ({what}); {zeros} of them zero now", d.len, d.place.name(), d.at.elapsed().as_micros())
            });
        }
    }
}

pub(crate) fn log_totals() {
    if enabled() {
        crate::xlog_info!(
            "DirectStorage checks: {} deliveries ({} MB); differ after the copy {}, before the title is told {}, could not be read {}, unchecked {}; files read again {}, differ {}",
            CHECKED.load(Relaxed), BYTES.load(Relaxed) >> 20, COPIED_DIFFERS.load(Relaxed), TOLD_DIFFERS.load(Relaxed),
            UNREADABLE.load(Relaxed), UNCHECKED.load(Relaxed), FILE_CHECKED.load(Relaxed), FILE_DIFFERS.load(Relaxed)
        );
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn soft_oom_counts_unchecked_without_panicking() {
        assert_eq!(try_zeroed(64), Some(vec![0u8; 64]));
        assert!(try_zeroed(usize::MAX / 2).is_none());
        assert!(matches!(Place::At(0).read(usize::MAX / 2), ReadResult::OutOfMemory));
    }

    #[test]
    fn a_changed_delivery_is_told_and_an_overwritten_one_is_not() {
        // (a process of its own: the switch is read once)
        if std::env::var("UCL_TEST_DS_VERIFY").is_err() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::dstorage::verify::tests::a_changed_delivery_is_told_and_an_overwritten_one_is_not", "--nocapture"])
                .env("UCL_TEST_DS_VERIFY", "1")
                .env("UCL_DS_VERIFY", "1")
                .output().unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "child failed: {} {}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            return;
        }
        let payload = vec![7u8; 300];
        let mut memory = payload.clone();
        let at = memory.as_mut_ptr();
        copied(at as usize, &payload);
        before_told("test");
        assert_eq!((COPIED_DIFFERS.load(Relaxed), TOLD_DIFFERS.load(Relaxed)), (0, 0));

        copied(at as usize, &payload);
        unsafe { at.add(123).write_volatile(8) };
        before_told("test");
        assert_eq!((COPIED_DIFFERS.load(Relaxed), TOLD_DIFFERS.load(Relaxed)), (0, 1));

        // the bytes never arrived
        copied(at as usize, &payload);
        assert_eq!(COPIED_DIFFERS.load(Relaxed), 1);

        // a second request into the same bytes
        unsafe { at.add(123).write_volatile(7) };
        copied(at as usize, &payload);
        unsafe { at.add(5).write_volatile(9) };
        let second = unsafe { std::slice::from_raw_parts(at, 200) }.to_vec();
        copied(at as usize, &second);
        before_told("test");
        assert_eq!((COPIED_DIFFERS.load(Relaxed), TOLD_DIFFERS.load(Relaxed)), (1, 1));
        assert_eq!(difference(&[1, 2, 3, 4], &[1, 0, 3, 0]), Some((1, 3, 2, true)));
    }
}
