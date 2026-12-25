//! Shader constants of the ERA virtual GPU.
//!
//! Its shaders find guest constant registers in a large structured buffer at t65, through
//! a table of block numbers at t64. The guest keeps appending constants while the buffer
//! stays bound, so an upload at bind time misses them. A bind only records the address
//! here, and each draw uploads the blocks its table names if they changed.
use super::*;
use crate::hle::d3d11x_dxbc::{RING_SLOT, TABLE_SLOT};
use crate::hle::kernelx::process::enter_no_suspend;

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
    /// Blocks that went up from `data`.
    known: Vec<bool>,
    /// Something else has written the host buffer since, so it may hold other bytes than `data`.
    /// Only the next bind says from where all of it can go up again.
    foreign: bool,
    /// All writes to the host buffer are reported: it is no target and not shared.
    plain: bool,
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

/// Set once a buffer is followed that the GPU can write through a view.
static WRITABLE: AtomicBool = AtomicBool::new(false);
pub(super) fn writable() -> bool { WRITABLE.load(Ordering::Acquire) }

/// The host buffers in `HOSTS`, and whether something else has written them since the last look.
/// The threads that report a write can hold other locks, so they never wait for `HOSTS`.
#[derive(Default)]
struct Written(Vec<(usize, bool)>);
static WRITTEN: Mutex<Written> = Mutex::new(Written(Vec::new()));
/// Stands for every buffer.
pub(super) const ALL: usize = usize::MAX;

fn written(f: impl FnOnce(&mut Written)) {
    let _no_suspend = enter_no_suspend();
    f(&mut WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
}

/// Call it when anything but `Host::refresh` writes a host buffer.
#[inline]
pub(super) fn overwritten(res: usize) {
    if res != 0 && ACTIVE.load(Ordering::Acquire) { written(|w| w.note(res)); }
}

impl Written {
    fn note(&mut self, res: usize) {
        for e in self.0.iter_mut().filter(|e| res == ALL || e.0 == res) { e.1 = true; }
    }

    /// Call it for a buffer that is new in `hosts`.
    fn follow(&mut self, hosts: &[Host], res: usize) {
        self.0.retain(|e| e.0 != res && hosts.iter().any(|h| h.res.as_ptr() as usize == e.0));
        self.0.push((res, false));
    }

    /// Call it before a look at `Host::foreign`.
    fn look(&mut self, hosts: &mut [Host]) {
        for (res, new) in &mut self.0 {
            if !std::mem::take(new) { continue; }
            for h in hosts.iter_mut().filter(|h| h.res.as_ptr() as usize == *res) { h.foreign = true; }
        }
    }
}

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
            // Of a block that can't be read to its end, the host may hold other bytes there.
            self.known[b] = hi == (lo + BLOCK).min(self.data.len());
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

/// D3D11_BIND_UNORDERED_ACCESS. Buffers for guest memory get it even if the title didn't ask.
const BIND_VIEW: u32 = 0x80;

/// `Host::plain` for these flags. Writes through a view are reported, but not those of a stream
/// output, a target, the CPU or another device.
fn plain(bind: u32, cpu: u32, misc: u32) -> bool {
    // D3D11_BIND_SHADER_RESOURCE; the shared kinds of D3D11_RESOURCE_MISC_FLAG
    bind & !(0x8 | BIND_VIEW) == 0 && cpu == 0 && misc & 0x902 == 0
}

/// Size of a host buffer if it can be one of the two inputs, `Host::plain`, and whether the GPU can
/// write it through a view.
unsafe fn size(res: *mut c_void, slot: u32, elements: u32) -> Option<(usize, bool, bool)> {
    if slot == RING_SLOT && elements != 0 {
        let mut d = D3D11_BUFFER_DESC::default();
        let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) = std::mem::transmute(pc_slot(res, 10));
        get(res, &mut d);
        (d.StructureByteStride == 16 && d.Usage == D3D11_USAGE_DEFAULT).then(|| {
            let len = (d.ByteWidth as usize).min((elements as usize).saturating_mul(16));
            (len, plain(d.BindFlags, d.CPUAccessFlags, d.MiscFlags), d.BindFlags & BIND_VIEW != 0)
        })
    } else if slot == TABLE_SLOT && elements == 0 {
        let mut d = D3D11_TEXTURE1D_DESC::default();
        let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE1D_DESC) = std::mem::transmute(pc_slot(res, 10));
        get(res, &mut d);
        (d.Width as usize == ENTRIES && d.Usage == D3D11_USAGE_DEFAULT)
            .then(|| (ENTRIES * 2, plain(d.BindFlags, d.CPUAccessFlags, d.MiscFlags), d.BindFlags & BIND_VIEW != 0))
    } else {
        None
    }
}

/// Records an address-based bind. False means that the caller must upload as usual.
pub(super) unsafe fn bind(
    this: *mut c_void, res: *mut c_void, va: usize, elements: u32, endian: u32, stage: u32, slot: u32,
) -> bool {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return false; }
    let Some((size, plain, by_view)) = size(res, slot, elements) else { return false };
    let mut hosts = HOSTS.lock().unwrap();
    let ring = slot == RING_SLOT;
    // Draws refresh the geometry and pixel stages. Compute has its own buffers.
    if addressed_srv_stage_bucket(stage) > 1 { return false; }
    if ctx_recorder(this).is_some() {
        match hosts.iter_mut().find(|h| h.res.as_ptr() == res) {
            Some(h) => h.eager = true,
            None => {
                add(&mut hosts, Host {
                    res: RetainedPc::from_raw(res), srv: RetainedPc(ptr::null_mut()), ring, eager: true, va, len: 0, endian,
                    data: Vec::new(), known: Vec::new(), foreign: false, plain, used: 0,
                });
            }
        }
        return false;
    }
    // What was written before this bind doesn't matter after it.
    written(|w| w.look(&mut hosts));
    let new = !hosts.iter().any(|h| h.res.as_ptr() == res);
    if !bind_in(&mut hosts, res, ring, (size, plain), va, endian) { return false; }
    if new { written(|w| w.follow(&hosts, res as usize)); }
    if by_view { WRITABLE.store(true, Ordering::Release); }
    ACTIVE.store(true, Ordering::Release);
    true
}

/// `bind` for the draws of an immediate context.
unsafe fn bind_in(
    hosts: &mut Vec<Host>, res: *mut c_void, ring: bool, (size, plain): (usize, bool), va: usize, endian: u32,
) -> bool {
    let found = hosts.iter().position(|h| h.res.as_ptr() == res);
    let len = readable_cpu_prefix(va as *const c_void, size).min(size);
    let short = len < if ring { BLOCK } else { size };
    if let Some(i) = found {
        if hosts[i].eager { return false; }
        if short || hosts[i].ring != ring || hosts[i].data.len() != size {
            // The caller fills it from the new address. No draw may add bytes of the old one.
            hosts.swap_remove(i);
            return false;
        }
    }
    if short { return false; }
    let i = found.unwrap_or_else(|| add(hosts, Host {
        res: RetainedPc::from_raw(res), srv: RetainedPc(ptr::null_mut()), ring, eager: false, va, len, endian,
        data: vec![0; size], known: vec![false; size.div_ceil(BLOCK)], foreign: false, plain, used: 0,
    }));
    let h = &mut hosts[i];
    if std::mem::take(&mut h.foreign) || h.endian != endian { h.known.fill(false); }
    (h.va, h.len, h.endian) = (va, len, endian);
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

/// Guest constant registers of the vertex shader after a `refresh`, and a bit for each four of
/// them that says whether the host holds the same.
pub(super) unsafe fn vertex_registers(inner: *mut c_void) -> Option<(Vec<[u32; 4]>, u64)> {
    if !ACTIVE.load(Ordering::Acquire) { return None; }
    let (ring, table) = (bound(inner, PC_STAGES[0], RING_SLOT)?, bound(inner, PC_STAGES[0], TABLE_SLOT)?);
    let _no_suspend = enter_no_suspend();
    let mut hosts = HOSTS.lock().unwrap();
    written(|w| w.look(&mut hosts));
    let find = |res| hosts.iter().find(|h| h.res.as_ptr() as usize == res && !h.eager);
    Some(registers(find(ring)?, find(table)?))
}

fn registers(ring: &Host, table: &Host) -> (Vec<[u32; 4]>, u64) {
    let mut out = Vec::with_capacity(ENTRIES * 4);
    let sure = [ring, table].iter().all(|h| h.plain && !h.foreign);
    let table_known = sure && table.endian == 0 && table.known.iter().all(|&k| k);
    let mut known = 0u64;
    for (i, b) in entries(&table.data).enumerate() {
        // A block behind the end of the buffer reads zeros.
        let block_known = b * BLOCK >= ring.data.len() || ring.known[b] && (b + 1) * BLOCK <= ring.len;
        known |= u64::from(table_known && block_known) << i;
        let mut block = ring.data.get(b * BLOCK..(b + 1) * BLOCK).map_or([0; BLOCK], |s| s.try_into().unwrap());
        apply_gcn_endian_swap(&mut block, ring.endian);
        out.extend(block.chunks_exact(16).map(|r| {
            std::array::from_fn(|i| u32::from_le_bytes(r[i * 4..i * 4 + 4].try_into().unwrap()))
        }));
    }
    (out, known)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uploads_only_changed_blocks_of_the_table() {
        let mut guest = vec![0u8; 8 * BLOCK];
        let mut h = Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va: 0, len: guest.len(), endian: 0,
            data: vec![0; guest.len()], known: vec![false; 8], foreign: false, plain: true, used: 0,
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
        // The rest of a block that was cut off has never gone up, though it has the same bytes.
        h.len = guest.len();
        assert_eq!(run(&mut h, &guest, &[6]), [(6 * BLOCK, 7 * BLOCK)]);
        assert!(run(&mut h, &guest, &[6]).is_empty());
    }

    #[test]
    fn drops_the_least_recently_used_buffer() {
        let host = |va| Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va, len: 0, endian: 0,
            data: Vec::new(), known: Vec::new(), foreign: false, plain: true, used: 0,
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
    fn tells_which_registers_the_host_holds() {
        let host = |ring, data: Vec<u8>, known| Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring, eager: false, va: 0,
            len: data.len(), endian: 0, data, known, foreign: false, plain: true, used: 0,
        };
        let mut ring = host(true, vec![7; 3 * BLOCK], vec![true, false, true]);
        // Blocks 0, 1, 2, and one behind the end
        let mut table = host(false, vec![0, 0, 1, 0, 2, 0, 9, 0], vec![true]);
        let (regs, known) = registers(&ring, &table);
        assert_eq!((regs.len(), regs[0], regs[12], known), (16, [0x0707_0707; 4], [0; 4], 0b1101));
        ring.len -= 16; // the guest pages end there
        assert_eq!(registers(&ring, &table).1, 0b1001);
        // Writes to one of them aren't reported, or there was one.
        ring.plain = false;
        assert_eq!(registers(&ring, &table).1, 0);
        ring.plain = true;
        for h in [&mut ring, &mut table] { h.foreign = true; }
        assert_eq!(registers(&ring, &table).1, 0);
        ring.foreign = false;
        assert_eq!(registers(&ring, &table).1, 0);
        table.foreign = false;
        assert_eq!(registers(&ring, &table).1, 0b1001);
        table.known[0] = false;
        assert_eq!(registers(&ring, &table).1, 0);
    }

    #[test]
    fn accepts_only_buffers_whose_writes_are_reported() {
        assert!(plain(0x8, 0, 0x40) && plain(0x88, 0, 0x40));
        // Stream output, render target, CPU writes, shared
        for (bind, cpu, misc) in [(0x18, 0, 0x40), (0x28, 0, 0), (0x8, 0x10000, 0x40), (0x88, 0, 0x42)] {
            assert!(!plain(bind, cpu, misc), "{bind:#x} {cpu:#x} {misc:#x}");
        }
    }

    #[repr(C)]
    struct MockRes { vtbl: *const [usize; 3] }

    /// Host buffers for tests. Nobody counts their references.
    fn mock_res() -> MockRes {
        unsafe extern "system" fn refs(_: *mut c_void) -> u32 { 1 }
        static V: OnceLock<[usize; 3]> = OnceLock::new();
        MockRes { vtbl: V.get_or_init(|| [0, refs as usize, refs as usize]) }
    }

    /// What `refresh` uploads from all blocks of a host buffer.
    unsafe fn uploads(h: &mut Host) -> Vec<(usize, usize)> {
        let va = h.va;
        h.update(0..h.known.len(), |at, out| read_guest(va + at, out))
    }

    #[test]
    fn a_buffer_that_was_written_from_elsewhere_goes_up_after_the_next_bind() {
        let mut objects = [mock_res(), mock_res(), mock_res()];
        let [ring, table, other] = objects.each_mut().map(|o| ptr::from_mut(o).cast::<c_void>());
        let (mut a, b, entries) = (vec![1u8; 4 * BLOCK], vec![2u8; 6 * BLOCK], [0u8; ENTRIES * 2]);
        let mut w = Written::default();
        unsafe {
            let mut hosts = Vec::new();
            let bind = |hosts: &mut Vec<Host>, w: &mut Written, res, data: &[u8]| {
                w.look(hosts);
                let done = bind_in(hosts, res, res != table, (data.len(), true), data.as_ptr() as usize, 0);
                if done { w.follow(hosts, res as usize); }
                done
            };
            assert!(bind(&mut hosts, &mut w, ring, &a) && bind(&mut hosts, &mut w, table, &entries));
            assert_eq!(uploads(&mut hosts[0]), [(0, 4 * BLOCK)]);
            assert_eq!(uploads(&mut hosts[1]), [(0, 2 * BLOCK)]);
            w.note(other as usize);
            w.look(&mut hosts);
            assert_eq!(registers(&hosts[0], &hosts[1]).1, !0);
            for res in [ring as usize, ALL] {
                w.note(res);
                w.look(&mut hosts);
                // The other bytes stay, except where the title changes its own.
                assert_eq!((uploads(&mut hosts[0]), registers(&hosts[0], &hosts[1]).1), (vec![], 0));
                a[BLOCK] ^= 1;
                assert_eq!((uploads(&mut hosts[0]), registers(&hosts[0], &hosts[1]).1), (vec![(BLOCK, 2 * BLOCK)], 0));
                assert!(bind(&mut hosts, &mut w, ring, &a) && bind(&mut hosts, &mut w, table, &entries));
                assert_eq!(uploads(&mut hosts[0]), [(0, 4 * BLOCK)]);
                uploads(&mut hosts[1]);
                assert_eq!(registers(&hosts[0], &hosts[1]).1, !0);
            }
            // Another length: the caller fills the buffer, and nothing comes from the old address.
            assert!(!bind(&mut hosts, &mut w, ring, &b));
            assert!(hosts.len() == 1 && hosts[0].res.as_ptr() == table);
            assert!(bind(&mut hosts, &mut w, ring, &b));
            assert_eq!(uploads(&mut hosts[1]), [(0, 6 * BLOCK)]);
            // Buffers that went away are forgotten.
            assert_eq!(w.0.iter().map(|e| e.0).collect::<Vec<_>>(), [table as usize, ring as usize]);
        }
    }

    #[test]
    fn merges_upload_runs_across_known_gaps_only() {
        let mut guest = vec![0u8; 200 * BLOCK];
        let mut h = Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va: 0, len: guest.len(), endian: 0,
            data: vec![0; guest.len()], known: vec![false; 200], foreign: false, plain: true, used: 0,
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
                va, len, endian: 0, data: vec![0; len], known: vec![false; len.div_ceil(BLOCK)], foreign: false, plain: true, used: 0,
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
