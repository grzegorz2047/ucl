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

const PAGE: usize = 4096;
thread_local! { static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }

/// What a host buffer holds and the guest memory behind it. Contexts can share a buffer.
struct Host {
    res: RetainedPc,
    srv: RetainedPc,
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
        &mut self, blocks: impl Iterator<Item = usize>, mut read: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut tmp = [0u8; BLOCK];
        let mut last_b = usize::MAX;
        for b in blocks {
            if b == last_b { continue; }
            last_b = b;
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(self.len);
            if lo >= hi { continue; }
            let buf = &mut tmp[..hi - lo];
            if !read(lo, buf) || (self.known[b] && self.data[lo..hi] == *buf) { continue; }
            self.data[lo..hi].copy_from_slice(buf);
            self.known[b] = true;
            match runs.last_mut() {
                // An upload may cross a gap only where the host already holds the same bytes.
                Some(r) if r.1 == lo || (lo - r.1 <= PAGE && self.known[r.1 / BLOCK..lo / BLOCK].iter().all(|&k| k)) => r.1 = hi,
                _ => runs.push((lo, hi)),
            }
        }
        runs
    }

    unsafe fn refresh(&mut self, inner: *mut c_void, blocks: impl Iterator<Item = usize>) {
        let va = self.va;
        memexport::before_cpu_read(va, self.len);
        let runs = self.update(blocks, |at, out| read_guest(va.wrapping_add(at), out));
        if runs.is_empty() { return; }
        let mut bytes = SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
        for (lo, hi) in runs {
            bytes.clear();
            bytes.extend_from_slice(&self.data[lo..hi]);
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
        SCRATCH.with(|c| *c.borrow_mut() = bytes);
    }
}

fn read_guest_rpm(va: usize, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let mut n = 0;
    unsafe { ReadProcessMemory(GetCurrentProcess(), va as *const c_void, out.as_mut_ptr().cast(), out.len(), &mut n) != 0 && n == out.len() }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod safe_copy {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_POINTERS,
    };

    // Leaf copy using only volatile Win64 registers so no unwind frame is needed.
    std::arch::global_asm!(
        ".globl ucl_ring_safe_copy",
        "ucl_ring_safe_copy:",
        "cmp r8, 8",
        "jb 2f",
        "ucl_ring_safe_copy_start:",
        "1:",
        "mov r9, [rdx]",
        "mov [rcx], r9",
        "add rdx, 8",
        "add rcx, 8",
        "sub r8, 8",
        "cmp r8, 8",
        "jae 1b",
        "2:",
        "test r8, r8",
        "jz 4f",
        "3:",
        "mov al, [rdx]",
        "mov [rcx], al",
        "inc rdx",
        "inc rcx",
        "dec r8",
        "jnz 3b",
        "ucl_ring_safe_copy_end:",
        "4:",
        "mov eax, 1",
        "ret",
        "ucl_ring_safe_copy_fail:",
        "xor eax, eax",
        "ret",
        ".globl ucl_ring_safe_copy_bounds",
        "ucl_ring_safe_copy_bounds:",
        "lea rax, [rip + ucl_ring_safe_copy_start]",
        "mov [rcx], rax",
        "lea rax, [rip + ucl_ring_safe_copy_end]",
        "mov [rcx + 8], rax",
        "lea rax, [rip + ucl_ring_safe_copy_fail]",
        "mov [rcx + 16], rax",
        "ret",
    );

    extern "C" {
        fn ucl_ring_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
        fn ucl_ring_safe_copy_bounds(out: *mut usize);
    }

    static BOUNDS: OnceLock<Option<[usize; 3]>> = OnceLock::new();

    pub(super) fn bounds() -> Option<[usize; 3]> {
        *BOUNDS.get_or_init(|| {
            let mut b = [0usize; 3];
            unsafe {
                ucl_ring_safe_copy_bounds(b.as_mut_ptr());
                // Tail priority (0) runs after lazy-commit handlers (priority 1) and applies to all threads.
                (!AddVectoredExceptionHandler(0, Some(handler)).is_null()).then_some(b)
            }
        })
    }

    pub(super) unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
        if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
            return 0;
        }
        let r = &*(*info).ExceptionRecord;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 1 || r.ExceptionInformation[0] != 0 {
            return 0;
        }
        let Some(&Some([start, end, fail])) = BOUNDS.get() else {
            return 0;
        };
        let c = &mut *(*info).ContextRecord;
        let rip = c.Rip as usize;
        if rip >= start && rip < end {
            c.Rip = fail as u64;
            return -1;
        }
        0
    }

    pub(super) fn read(va: usize, out: &mut [u8]) -> bool {
        if out.is_empty() { return true; }
        if va < 0x10000 || va.checked_add(out.len()).is_none_or(|e| e > 0x0000_7FFF_FFFF_0000) {
            return false;
        }
        if bounds().is_none() {
            return super::read_guest_rpm(va, out);
        }
        unsafe { ucl_ring_safe_copy(out.as_mut_ptr(), va as *const u8, out.len()) != 0 }
    }
}

/// Copies guest memory that can be unmapped by now. Uses a read-only VEH-guarded leaf copy on x64
/// Windows (tail priority so lazy pages still commit) with `ReadProcessMemory` as fallback.
pub(super) fn read_guest(va: usize, out: &mut [u8]) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    { safe_copy::read(va, out) }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    { read_guest_rpm(va, out) }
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
                    res: RetainedPc::from_raw(res), srv: RetainedPc(ptr::null_mut()), ring, eager: true, va, len: 0, endian,
                    data: Vec::new(), known: Vec::new(), used: 0,
                });
            }
        }
        return false;
    }
    let len = readable_cpu_prefix(va as *const c_void, size).min(size);
    if len < if ring { BLOCK } else { size } { return false; }
    let i = found.unwrap_or_else(|| add(&mut hosts, Host {
        res: RetainedPc::from_raw(res), srv: RetainedPc(ptr::null_mut()), ring, eager: false, va, len, endian,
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

fn note_srv_in(hosts: &mut [Host], res: *mut c_void, srv: *mut c_void) {
    if res.is_null() || srv.is_null() { return; }
    if let Some(h) = hosts.iter_mut().find(|h| h.res.as_ptr() == res) {
        if h.srv.as_ptr() != srv {
            h.srv = unsafe { RetainedPc::from_raw(srv) };
        }
    }
}

/// Records the host SRV paired with a ring or table resource to avoid `GetShaderResources`.
pub(super) unsafe fn note_srv(res: *mut c_void, srv: *mut c_void) {
    if res.is_null() || srv.is_null() { return; }
    let mut hosts = HOSTS.lock().unwrap();
    note_srv_in(&mut hosts, res, srv);
}

unsafe fn refresh_pair(hosts: &mut [Host], inner: *mut c_void, ring: usize, table: Option<usize>) {
    let now = hosts.iter().map(|h| h.used).max().unwrap_or(0) + 1;
    for i in [Some(ring), table].into_iter().flatten() { hosts[i].used = now; }
    if let Some(t) = table {
        hosts[t].refresh(inner, 0..(ENTRIES * 2).div_ceil(BLOCK));
        let mut blocks = [0usize; ENTRIES];
        let mut n = 0usize;
        for b in entries(&hosts[t].data) {
            if n < ENTRIES { blocks[n] = b; n += 1; }
        }
        blocks[..n].sort_unstable();
        hosts[ring].refresh(inner, blocks[..n].iter().copied());
    } else {
        let count = hosts[ring].known.len();
        hosts[ring].refresh(inner, 0..count);
    }
}

/// Returns `false` if a stage has a view at the ring's slot that `note_srv` has not seen.
unsafe fn refresh_from_shadow(hosts: &mut [Host], inner: *mut c_void, shadow: &[[RetainedPc; 128]; 6]) -> bool {
    let mut all_known = true;
    for stage in [0usize, 4usize] {
        let ring_srv = shadow[stage][RING_SLOT as usize].as_ptr();
        if ring_srv.is_null() { continue; }
        let Some(ring) = hosts.iter().position(|h| h.srv.as_ptr() == ring_srv && !h.eager) else {
            all_known = false;
            continue;
        };
        let table_srv = shadow[stage][TABLE_SLOT as usize].as_ptr();
        let table = (!table_srv.is_null())
            .then(|| hosts.iter().position(|h| h.srv.as_ptr() == table_srv && !h.eager))
            .flatten();
        refresh_pair(hosts, inner, ring, table);
    }
    all_known
}

/// Uploads the constants that the coming draw reads using the immediate-context SRV shadow when present.
pub(super) unsafe fn refresh_ctx(this: *mut c_void, inner: *mut c_void) {
    if !ACTIVE.load(Ordering::Acquire) { return; }
    if !this.is_null() && (*(this as *const D3D11ContextXObj)).abi_v2 == 1 {
        let v2 = &*(this as *const D3D11ContextXV2Obj);
        if !v2.srv_shadow.is_null() && v2.recorder.is_null() {
            if refresh_from_shadow(&mut HOSTS.lock().unwrap(), inner, &*v2.srv_shadow) { return; }
        }
    }
    refresh(inner);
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
        refresh_pair(&mut hosts, inner, ring, table);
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
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va: 0, len: guest.len(), endian: 0,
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
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va, len: 0, endian: 0,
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

    #[test]
    fn merges_upload_runs_across_known_gaps_only() {
        let mut guest = vec![0u8; 200 * BLOCK];
        let mut h = Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va: 0, len: guest.len(), endian: 0,
            data: vec![0; guest.len()], known: vec![false; 200], used: 0,
        };
        let run = |h: &mut Host, guest: &[u8], blocks: &[usize]| h.update(blocks.iter().copied(), |at, out| {
            out.copy_from_slice(&guest[at..at + out.len()]);
            true
        });
        assert_eq!(run(&mut h, &guest, &[0, 0, 2, 3]), [(0, BLOCK), (2 * BLOCK, 4 * BLOCK)]);
        guest[0] = 1;
        guest[2 * BLOCK] = 1;
        // Block 1 is still unknown, so blocks 0 and 2 must not merge across it.
        assert_eq!(run(&mut h, &guest, &[0, 2]), [(0, BLOCK), (2 * BLOCK, 3 * BLOCK)]);
        assert_eq!(run(&mut h, &guest, &[1]), [(BLOCK, 2 * BLOCK)]);
        guest[0] = 2;
        guest[2 * BLOCK] = 2;
        assert_eq!(run(&mut h, &guest, &[0, 2]), [(0, 3 * BLOCK)]);
        // Gap larger than one page stays split even when intermediate blocks are known.
        let far = 2 + PAGE / BLOCK + 2;
        assert_eq!(run(&mut h, &guest, &(3..far).collect::<Vec<_>>()).len(), 1);
        guest[0] = 3;
        guest[far * BLOCK] = 3;
        assert_eq!(run(&mut h, &guest, &[0, far]), [(0, BLOCK), (far * BLOCK, (far + 1) * BLOCK)]);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn reads_guest_memory_across_threads_and_handler_ignores_other_faults() {
        use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
        use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_POINTERS, EXCEPTION_RECORD};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(ptr::null(), 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert!(base != 0);
            let mut old = 0u32;
            assert!(VirtualProtect((base + PAGE) as *const c_void, PAGE, PAGE_NOACCESS, &mut old) != 0);
            ptr::write_bytes(base as *mut u8, 0x5Au8, PAGE);
            let mut out = [0u8; 64];
            assert!(read_guest(base + PAGE - 64, &mut out) && out.iter().all(|&b| b == 0x5A));
            assert!(!read_guest(base + PAGE - 32, &mut out));
            let ok = std::thread::spawn(move || {
                let mut t = [0u8; 64];
                read_guest(base + PAGE - 64, &mut t) && !read_guest(base + PAGE - 32, &mut t) && !read_guest(0x1000, &mut t)
            }).join().unwrap();
            assert!(ok);
            assert!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE) != 0);

            let [start, _end, _fail] = safe_copy::bounds().unwrap();
            let mut rec: EXCEPTION_RECORD = std::mem::zeroed();
            let mut ctx: CONTEXT = std::mem::zeroed();
            let mut info = EXCEPTION_POINTERS { ExceptionRecord: &mut rec, ContextRecord: &mut ctx };
            rec.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            rec.NumberParameters = 2;
            rec.ExceptionInformation[0] = 0; // read
            ctx.Rip = start.wrapping_sub(16) as u64;
            assert_eq!(safe_copy::handler(&mut info), 0);
            rec.ExceptionInformation[0] = 1; // write
            ctx.Rip = start as u64;
            assert_eq!(safe_copy::handler(&mut info), 0);
            rec.ExceptionCode = 0xC000_0094u32 as i32; // integer divide by zero
            rec.ExceptionInformation[0] = 0;
            assert_eq!(safe_copy::handler(&mut info), 0);
        }
    }

    #[test]
    fn refresh_from_shadow_updates_changed_blocks_without_querying_context() {
        #[repr(C)]
        struct Dummy { vtbl: *const [usize; 96] }
        #[repr(C)]
        struct MockCtx { vtbl: *const [usize; 96], calls: Vec<(usize, u32, u32, Vec<u8>)> }
        unsafe extern "system" fn noop_add(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn noop_rel(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn forbid_get_srv(_: *mut c_void, _: u32, _: u32, _: *mut *mut c_void) {
            panic!("GetShaderResources must not be called on the shadow fast path");
        }
        unsafe extern "system" fn mock_update(
            this: *mut c_void, res: *mut c_void, _: u32, area: *const D3D11BoxRaw, src: *const c_void, _: u32, _: u32,
        ) {
            let a = &*area;
            let bytes = std::slice::from_raw_parts(src.cast::<u8>(), (a.right - a.left) as usize).to_vec();
            (*(this as *mut MockCtx)).calls.push((res as usize, a.left, a.right, bytes));
        }
        static DV: OnceLock<[usize; 96]> = OnceLock::new();
        static CV: OnceLock<[usize; 96]> = OnceLock::new();
        let dv = DV.get_or_init(|| { let mut v = [0usize; 96]; v[1] = noop_add as usize; v[2] = noop_rel as usize; v });
        let cv = CV.get_or_init(|| {
            let mut v = [0usize; 96];
            (v[48], v[73], v[84]) = (mock_update as usize, forbid_get_srv as usize, forbid_get_srv as usize);
            v
        });
        unsafe {
            let (mut r_res, mut r_srv, mut t_res, mut t_srv) = (Dummy { vtbl: dv }, Dummy { vtbl: dv }, Dummy { vtbl: dv }, Dummy { vtbl: dv });
            let (mut table_mem, mut ring_mem) = (vec![0u8; ENTRIES * 2], vec![0u8; 4 * BLOCK]);
            table_mem[0..2].copy_from_slice(&2u16.to_le_bytes());
            ring_mem[2 * BLOCK] = 0xAB;
            let mk = |res: *mut Dummy, ring, va, len| Host {
                res: RetainedPc::from_raw(res.cast()), srv: RetainedPc(ptr::null_mut()), ring, eager: false,
                va, len, endian: 0, data: vec![0; len], known: vec![false; len.div_ceil(BLOCK)], used: 0,
            };
            let mut hosts = vec![
                mk(&mut r_res, true, ring_mem.as_ptr() as usize, ring_mem.len()),
                mk(&mut t_res, false, table_mem.as_ptr() as usize, table_mem.len()),
            ];
            note_srv_in(&mut hosts, ptr::addr_of_mut!(r_res).cast(), ptr::addr_of_mut!(r_srv).cast());
            note_srv_in(&mut hosts, ptr::addr_of_mut!(t_res).cast(), ptr::addr_of_mut!(t_srv).cast());
            let mut shadow: [[RetainedPc; 128]; 6] = std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())));
            shadow[0][RING_SLOT as usize] = RetainedPc::from_raw(ptr::addr_of_mut!(r_srv).cast());
            shadow[0][TABLE_SLOT as usize] = RetainedPc::from_raw(ptr::addr_of_mut!(t_srv).cast());
            let mut mctx = MockCtx { vtbl: cv, calls: Vec::new() };
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow));
            assert!(mctx.calls.len() >= 2);
            mctx.calls.clear();
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow));
            assert!(mctx.calls.is_empty());
            ring_mem[2 * BLOCK + 4] = 0xCD;
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow));
            assert_eq!(mctx.calls.len(), 1);
            assert_eq!((mctx.calls[0].0, mctx.calls[0].1, mctx.calls[0].2, mctx.calls[0].3[4]), (ptr::addr_of_mut!(r_res) as usize, (2 * BLOCK) as u32, (3 * BLOCK) as u32, 0xCD));
            hosts[0].srv = RetainedPc(ptr::null_mut());
            assert!(!refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow));
        }
    }
}
