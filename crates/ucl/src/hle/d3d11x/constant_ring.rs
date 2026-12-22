//! Shader constants of the ERA virtual GPU.
//!
//! Its shaders find guest constant registers in a large structured buffer at t65, through
//! a table of block numbers at t64. The guest keeps appending constants while the buffer
//! stays bound, so an upload at bind time misses them. A bind only records the address
//! here, and each draw uploads the blocks its table names if they changed.
use super::*;

const TABLE_SLOT: u32 = 64;
const RING_SLOT: u32 = 65;
/// One table entry places four registers of 16 bytes.
const BLOCK: usize = 64;
const ENTRIES: usize = 64;
const PC_STAGES: [usize; 2] = [84, 73]; // VSGetShaderResources, PSGetShaderResources

/// What a host buffer holds and the guest memory behind it. Contexts can share a buffer.
struct Host {
    res: RetainedPc,
    ring: bool,
    /// Written by a software command list, so its content can't be followed here.
    eager: bool,
    va: usize,
    len: usize,
    endian: u32,
    data: Vec<u8>,
    known: Vec<bool>,
    used: u64,
}

static HOSTS: Mutex<Vec<Host>> = Mutex::new(Vec::new());
/// Titles use a few buffers. The rest is left over from earlier ones, so let it go.
const MAX_HOSTS: usize = 64;

fn add(hosts: &mut Vec<Host>, mut new: Host) -> usize {
    new.used = hosts.iter().map(|h| h.used).max().unwrap_or(0) + 1;
    if hosts.len() >= MAX_HOSTS {
        let old = (0..hosts.len()).min_by_key(|&i| hosts[i].used).unwrap();
        hosts.swap_remove(old);
    }
    hosts.push(new);
    hosts.len() - 1
}
static ACTIVE: AtomicBool = AtomicBool::new(false);

impl Host {
    /// Takes over changed blocks and returns the byte ranges to upload. `blocks` is sorted.
    fn update(
        &mut self, blocks: impl Iterator<Item = usize>, read: impl Fn(usize, &mut [u8]) -> bool,
    ) -> Vec<(usize, usize)> {
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for b in blocks {
            let (lo, hi) = (b * BLOCK, ((b + 1) * BLOCK).min(self.len));
            match spans.last_mut() {
                _ if lo >= hi => {}
                Some(s) if s.1 == lo => s.1 = hi,
                _ => spans.push((lo, hi)),
            }
        }
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut guest = Vec::new();
        for (start, end) in spans {
            guest.resize(end - start, 0);
            if !read(start, &mut guest) { continue; }
            for (i, new) in guest.chunks(BLOCK).enumerate() {
                let (b, lo) = (start / BLOCK + i, start + i * BLOCK);
                let hi = lo + new.len();
                if self.known[b] && self.data[lo..hi] == *new { continue; }
                self.data[lo..hi].copy_from_slice(new);
                self.known[b] = true;
                match runs.last_mut() {
                    Some(r) if r.1 == lo => r.1 = hi,
                    _ => runs.push((lo, hi)),
                }
            }
        }
        runs
    }

    unsafe fn refresh(&mut self, inner: *mut c_void, blocks: impl Iterator<Item = usize>) {
        let va = self.va;
        for (lo, hi) in self.update(blocks, |at, out| read_guest(va + at, out)) {
            let mut bytes = self.data[lo..hi].to_vec();
            if self.endian != 0 { apply_gcn_endian_swap(&mut bytes, self.endian); }
            // A box counts texels in a texture and bytes in a buffer.
            let unit = if self.ring { 1 } else { 2 };
            let area = D3D11BoxRaw { left: (lo / unit) as u32, top: 0, front: 0, right: (hi / unit) as u32, bottom: 1, back: 1 };
            let update: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
                std::mem::transmute(pc_slot(inner, 48));
            update(inner, self.res.as_ptr(), 0, &area, bytes.as_ptr().cast(), 0, 0);
            STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
            STAT_SYNC_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
    }
}

/// Copies guest memory that can be unmapped by now. `VirtualQuery` would also tell, but it
/// walks the whole region, which takes long in the emulator's large allocations.
pub(super) fn read_guest(va: usize, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let mut n = 0;
    unsafe { ReadProcessMemory(GetCurrentProcess(), va as *const c_void, out.as_mut_ptr().cast(), out.len(), &mut n) != 0 && n == out.len() }
}

fn entries(table: &[u8]) -> impl Iterator<Item = usize> + '_ {
    table.chunks_exact(2).map(|e| u16::from_le_bytes([e[0], e[1]]) as usize)
}

/// Size of a host buffer if it can be one of the two inputs.
unsafe fn size(res: *mut c_void, slot: u32, elements: u32) -> Option<usize> {
    if slot == RING_SLOT && elements != 0 {
        let mut d = D3D11_BUFFER_DESC::default();
        let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) = std::mem::transmute(pc_slot(res, 10));
        get(res, &mut d);
        (d.StructureByteStride == 16 && d.Usage == D3D11_USAGE_DEFAULT)
            .then(|| (d.ByteWidth as usize).min((elements as usize).saturating_mul(16)))
    } else if slot == TABLE_SLOT && elements == 0 {
        let mut d = D3D11_TEXTURE1D_DESC::default();
        let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE1D_DESC) = std::mem::transmute(pc_slot(res, 10));
        get(res, &mut d);
        (d.Width as usize == ENTRIES && d.Usage == D3D11_USAGE_DEFAULT).then_some(ENTRIES * 2)
    } else {
        None
    }
}

/// Records an address-based bind. False means that the caller must upload as usual.
pub(super) unsafe fn bind(
    this: *mut c_void, res: *mut c_void, va: usize, elements: u32, endian: u32, stage: u32, slot: u32,
) -> bool {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return false; }
    let Some(size) = size(res, slot, elements) else { return false };
    let mut hosts = HOSTS.lock().unwrap();
    let found = hosts.iter().position(|h| h.res.as_ptr() == res);
    let ring = slot == RING_SLOT;
    // Draws refresh the geometry and pixel stages. Compute has its own buffers.
    if addressed_srv_stage_bucket(stage) > 1 { return false; }
    if ctx_recorder(this).is_some() {
        match found {
            Some(i) => hosts[i].eager = true,
            None => {
                add(&mut hosts, Host {
                    res: RetainedPc::from_raw(res), ring, eager: true, va, len: 0, endian,
                    data: Vec::new(), known: Vec::new(), used: 0,
                });
            }
        }
        return false;
    }
    let len = readable_cpu_prefix(va as *const c_void, size).min(size);
    if len < if ring { BLOCK } else { size } { return false; }
    let i = found.unwrap_or_else(|| add(&mut hosts, Host {
        res: RetainedPc::from_raw(res), ring, eager: false, va, len, endian,
        data: vec![0; size], known: vec![false; size.div_ceil(BLOCK)], used: 0,
    }));
    let h = &mut hosts[i];
    if h.eager || h.ring != ring || h.data.len() != size { return false; }
    if h.endian != endian { h.known.fill(false); }
    (h.va, h.len, h.endian) = (va, len, endian);
    ACTIVE.store(true, Ordering::Release);
    true
}

/// Resource bound on the host at one slot. The binding keeps it alive.
unsafe fn bound(inner: *mut c_void, getter: usize, slot: u32) -> Option<usize> {
    let get: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) = std::mem::transmute(pc_slot(inner, getter));
    let mut srv = ptr::null_mut();
    get(inner, slot, 1, &mut srv);
    if srv.is_null() { return None; }
    let srv = RetainedPc(srv);
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(srv.as_ptr(), 7));
    let mut res = ptr::null_mut();
    get(srv.as_ptr(), &mut res);
    Some(RetainedPc(res).as_ptr() as usize)
}

/// Uploads the constants that the coming draw reads. Call it right before every draw.
pub(super) unsafe fn refresh(inner: *mut c_void) {
    if !ACTIVE.load(Ordering::Acquire) { return; }
    for getter in PC_STAGES {
        let Some(ring) = bound(inner, getter, RING_SLOT) else { continue };
        let table = bound(inner, getter, TABLE_SLOT);
        let mut hosts = HOSTS.lock().unwrap();
        let find = |hosts: &[Host], res| hosts.iter().position(|h| h.res.as_ptr() as usize == res && !h.eager);
        let Some(ring) = find(&hosts, ring) else { continue };
        let table = table.and_then(|t| find(&hosts, t));
        let now = hosts.iter().map(|h| h.used).max().unwrap_or(0) + 1;
        for i in [Some(ring), table].into_iter().flatten() { hosts[i].used = now; }
        let mut blocks: Vec<usize> = match table {
            Some(t) => {
                hosts[t].refresh(inner, 0..(ENTRIES * 2).div_ceil(BLOCK));
                entries(&hosts[t].data).collect()
            }
            // Without a known table any part of the ring can be read.
            None => (0..hosts[ring].known.len()).collect(),
        };
        blocks.sort_unstable();
        blocks.dedup();
        hosts[ring].refresh(inner, blocks.into_iter());
    }
}

/// Reports whether the constant ring is active and whether VS slots t64 (table) and t65 (ring) are bound.
pub(super) unsafe fn vs_slots_bound(inner: *mut c_void) -> (bool, bool, bool) {
    (
        ACTIVE.load(Ordering::Acquire),
        bound(inner, PC_STAGES[0], TABLE_SLOT).is_some(),
        bound(inner, PC_STAGES[0], RING_SLOT).is_some(),
    )
}

/// Guest constant registers of the vertex shader after a `refresh`.
pub(super) unsafe fn vertex_registers(inner: *mut c_void) -> Option<Vec<[u32; 4]>> {
    if !ACTIVE.load(Ordering::Acquire) { return None; }
    let (ring, table) = (bound(inner, PC_STAGES[0], RING_SLOT)?, bound(inner, PC_STAGES[0], TABLE_SLOT)?);
    let hosts = HOSTS.lock().unwrap();
    let find = |res| hosts.iter().find(|h| h.res.as_ptr() as usize == res && !h.eager);
    let (ring, table) = (find(ring)?, find(table)?);
    let mut out = Vec::with_capacity(ENTRIES * 4);
    for b in entries(&table.data) {
        let mut block = ring.data.get(b * BLOCK..(b + 1) * BLOCK).map_or([0; BLOCK], |s| s.try_into().unwrap());
        apply_gcn_endian_swap(&mut block, ring.endian);
        out.extend(block.chunks_exact(16).map(|r| {
            std::array::from_fn(|i| u32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap()))
        }));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uploads_only_changed_blocks_of_the_table() {
        let mut guest = vec![0u8; 8 * BLOCK];
        let mut h = Host {
            res: RetainedPc(ptr::null_mut()), ring: true, eager: false, va: 0, len: guest.len(), endian: 0,
            data: vec![0; guest.len()], known: vec![false; 8], used: 0,
        };
        let run = |h: &mut Host, guest: &[u8], blocks: &[usize]| h.update(blocks.iter().copied(), |at, out| {
            out.copy_from_slice(&guest[at..at + out.len()]);
            true
        });
        // Never uploaded blocks count as changed even if they are zero. Neighbours merge.
        assert_eq!(run(&mut h, &guest, &[1, 2, 5]), [(BLOCK, 3 * BLOCK), (5 * BLOCK, 6 * BLOCK)]);
        assert!(run(&mut h, &guest, &[1, 2, 5]).is_empty());
        // The guest appends to the bound buffer.
        guest[2 * BLOCK + 7] = 1;
        guest[3 * BLOCK] = 1;
        assert_eq!(run(&mut h, &guest, &[1, 2, 5]), [(2 * BLOCK, 3 * BLOCK)]);
        assert_eq!(run(&mut h, &guest, &[2, 3]), [(3 * BLOCK, 4 * BLOCK)]);
        assert_eq!(h.data[2 * BLOCK + 7], 1);
        // Unreadable memory keeps the old content and stays unknown.
        assert!(h.update([4].into_iter(), |_, _| false).is_empty() && !h.known[4]);
        // Block numbers past the readable part are ignored.
        h.len = 6 * BLOCK + 16;
        assert_eq!(run(&mut h, &guest, &[6, 7, 4000]), [(6 * BLOCK, 6 * BLOCK + 16)]);
    }

    #[test]
    fn drops_the_least_recently_used_buffer() {
        let host = |va| Host {
            res: RetainedPc(ptr::null_mut()), ring: true, eager: false, va, len: 0, endian: 0,
            data: Vec::new(), known: Vec::new(), used: 0,
        };
        let mut hosts = Vec::new();
        for va in 0..MAX_HOSTS { assert_eq!(add(&mut hosts, host(va)), va); }
        hosts[0].used = 1000; // a draw uses it
        let i = add(&mut hosts, host(777));
        assert!(hosts.len() == MAX_HOSTS && hosts[i].va == 777);
        assert!(hosts.iter().any(|h| h.va == 0) && hosts.iter().all(|h| h.va != 1));
    }

    #[test]
    fn reads_guest_memory_without_faulting() {
        let (src, mut out) = ([7u8; 100], [0u8; 100]);
        assert!(read_guest(src.as_ptr() as usize, &mut out) && out == src);
        assert!(!read_guest(0x1000, &mut out));
    }

    #[test]
    fn reads_table_entries() {
        assert_eq!(entries(&[1, 0, 0, 2, 0xff, 0xff]).collect::<Vec<_>>(), [1, 512, 65535]);
    }
}
