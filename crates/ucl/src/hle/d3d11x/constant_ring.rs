//! Shader constants of the ERA virtual GPU.
//!
//! Its shaders find guest constant registers in a large structured buffer at t65, through
//! a table of block numbers at t64. The guest keeps appending constants while the buffer
//! stays bound, so an upload at bind time misses them. A bind only records the address
//! here, and each draw uploads the blocks its table names if they changed.
//!
//! Shaders that `rewrite_table_to_buffer` could convert read the table from a small dynamic
//! buffer. The driver renames that at each change, which is cheaper than a texture update.
//! All other shaders keep the texture. `pick_tables` binds shader and view as a pair.
use super::*;
use crate::hle::d3d11x_dxbc::RING_SLOT;
pub(super) use crate::hle::d3d11x_dxbc::TABLE_SLOT;
use crate::hle::kernelx::process::enter_no_suspend;

/// One table entry places four registers of 16 bytes.
const BLOCK: usize = 64;
const ENTRIES: usize = 64;
const PC_STAGES: [usize; 2] = [84, 73]; // VSGetShaderResources, PSGetShaderResources
/// Stages with a choice of shader: index in the view shadow, `SetShader`, `SetShaderResources`.
const STAGES: [(usize, usize, usize); 2] = [(0, 11, 25), (4, 9, 8)];
/// Hull, domain and geometry stage, as bits of their index in the view shadow.
const GEOMETRY: u8 = 0b1110;

const PAGE: usize = 4096;
thread_local! { static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) }; }

/// The table's second home, for converted shaders.
#[derive(Default)]
struct TableBuffer {
    host: Option<(RetainedPc, RetainedPc)>, // buffer and view
    failed: bool,
    /// Host context that filled the buffer, or 0. If set, `data` and `known` tell what the
    /// buffer holds, and the texture is out of date.
    filled_by: usize,
}

unsafe fn create_table_buffer(texture: *mut c_void) -> Option<(RetainedPc, RetainedPc)> {
    let get_device: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(texture, 3));
    let mut dev = ptr::null_mut();
    get_device(texture, &mut dev);
    if dev.is_null() { return None; }
    let dev = RetainedPc(dev);
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: (ENTRIES * 2) as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: 8, // SHADER_RESOURCE
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let create: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev.as_ptr(), 3));
    let mut res = ptr::null_mut();
    if create(dev.as_ptr(), &desc, ptr::null(), &mut res) < 0 || res.is_null() { return None; }
    let res = RetainedPc(res);
    let desc: [u32; 6] = [57 /* R16_UINT */, 1 /* BUFFER */, 0, ENTRIES as u32, 0, 0];
    let create: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev.as_ptr(), 7));
    let mut view = ptr::null_mut();
    if create(dev.as_ptr(), res.as_ptr(), desc.as_ptr().cast(), &mut view) < 0 || view.is_null() { return None; }
    Some((res, RetainedPc(view)))
}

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
    /// Something else has written `res` since, so it may hold other bytes than `data`. Only the next
    /// bind says from where all of it can go up again.
    foreign: bool,
    /// All writes to `res` are reported: it is no target and not shared.
    plain: bool,
    buffer: TableBuffer,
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

/// Call it when anything but `Host::refresh` writes a host buffer of the title.
#[inline]
pub(super) fn overwritten(res: usize) {
    if res != 0 && active() { written(|w| w.note(res)); }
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

/// True once a title uses the ring.
fn active() -> bool {
    // Tests that run at the same time have contexts that can't refresh anything.
    #[cfg(test)]
    { if tests::IN_USE.get() { return true; } }
    ACTIVE.load(Ordering::Acquire)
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

    /// Whether the host buffer `res`, which the context `inner` has bound, holds the `known` blocks.
    fn sure(&self, inner: usize, res: usize) -> bool {
        if self.res.as_ptr() as usize == res {
            // While the other buffer is in use, `known` tells nothing about the title's.
            return self.buffer.filled_by == 0 && self.plain && !self.foreign;
        }
        self.buffer.filled_by == inner // nothing but `fill_buffer` writes it
    }

    /// Whether the host resource is the original or the table's buffer.
    fn owns(&self, res: usize) -> bool {
        self.res.as_ptr() as usize == res || self.buffer.host.as_ref().is_some_and(|(b, _)| b.as_ptr() as usize == res)
    }

    /// Brings the table's buffer up to date. Returns its view, or null if the texture has to do.
    unsafe fn fill_buffer(&mut self, inner: *mut c_void) -> *mut c_void {
        if self.endian != 0 { return ptr::null_mut(); } // only `refresh` swaps bytes
        if self.buffer.host.is_none() && !self.buffer.failed {
            self.buffer.host = create_table_buffer(self.res.as_ptr());
            self.buffer.failed = self.buffer.host.is_none();
        }
        if self.buffer.failed { return ptr::null_mut(); }
        let Some((res, view)) = self.buffer.host.as_ref().map(|(r, v)| (r.as_ptr(), v.as_ptr())) else { return ptr::null_mut() };
        if std::mem::replace(&mut self.buffer.filled_by, inner as usize) != inner as usize { self.known.fill(false); }
        let va = self.va;
        memexport::before_cpu_read(va, self.len);
        let runs = self.update(0..(ENTRIES * 2).div_ceil(BLOCK), |at, out| read_guest(va.wrapping_add(at), out));
        if runs.is_empty() {
            return if self.known.contains(&false) { ptr::null_mut() } else { view };
        }
        let map: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 14));
        let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 15));
        let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
        if map(inner, res, 0, D3D11_MAP_WRITE_DISCARD.0 as u32, 0, &mut mapped) < 0 || mapped.p_data.is_null() {
            // The device was removed or has no memory left, so don't try it at every draw.
            self.buffer.failed = true;
            return ptr::null_mut();
        }
        ptr::copy_nonoverlapping(self.data.as_ptr(), mapped.p_data, self.data.len());
        unmap(inner, res, 0);
        STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        STAT_SYNC_BYTES.fetch_add(self.data.len() as u64, Ordering::Relaxed);
        view
    }

    unsafe fn refresh(&mut self, inner: *mut c_void, blocks: impl Iterator<Item = usize>) {
        if std::mem::take(&mut self.buffer.filled_by) != 0 { self.known.fill(false); }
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

/// Shader of one stage and what the host has bound for it.
struct TableStage {
    /// The bound shader if it has a variant for the buffer, else null.
    shader: RetainedChild,
    buffer_shader: bool,
    /// Buffer view that is bound in place of the title's view, or null. The view shadow keeps
    /// the title's. The host's binding keeps this one alive.
    view: *mut c_void,
}

/// Table bindings of an immediate ABI v2 context.
pub(super) struct Tables {
    stages: [TableStage; 2],
    /// Bits of `GEOMETRY` stages with a shader.
    geometry: u8,
    /// Bits of the stages that a slot remap gave the table, or another view in its place.
    remapped: u8,
}

impl Tables {
    pub(super) fn new() -> Self {
        let stage = |_| TableStage { shader: RetainedChild(ptr::null_mut()), buffer_shader: false, view: ptr::null_mut() };
        Self { stages: std::array::from_fn(stage), geometry: 0, remapped: 0 }
    }
}

/// `None` for contexts that can only use the texture. Deferred ones are recorded with it.
unsafe fn tables<'a>(this: *mut c_void) -> Option<&'a mut Tables> {
    if this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return None; }
    let v2 = this as *mut D3D11ContextXV2Obj;
    if (*v2).srv_shadow.is_null() || !(*v2).recorder.is_null() { return None; }
    Some(&mut (*v2).tables)
}

unsafe fn set_host_shader(inner: *mut c_void, slot: usize, pc: *mut c_void) {
    let set: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) = std::mem::transmute(pc_slot(inner, slot));
    set(inner, pc, ptr::null(), 0);
}

/// Binds a vertex or pixel shader. The next draw corrects the choice if the table doesn't fit.
pub(super) unsafe fn set_shader(this: *mut c_void, inner: *mut c_void, slot: usize, shader: *mut c_void) {
    let mut pc = ptr::null_mut();
    if let (Some(t), Some(i)) = (tables(this), STAGES.iter().position(|s| s.1 == slot)) {
        let s = &mut t.stages[i];
        if child_kind_of(shader) == Some(ChildKind::State) {
            pc = (*(shader as *const D3D11ChildObj)).table_shader.as_ptr();
        }
        let converted = if pc.is_null() { ptr::null_mut() } else { shader };
        if s.shader.as_ptr() != converted { s.shader = RetainedChild::from_raw(converted); }
        // Draws look at the tables only once the ring is in use.
        if !active() { pc = ptr::null_mut(); }
        s.buffer_shader = !pc.is_null();
    }
    if pc.is_null() { pc = unwrap_pc_child(shader); }
    set_host_shader(inner, slot, pc);
}

/// Follows the shaders that can read the vertex stage's table too, but only as a texture.
pub(super) unsafe fn note_geometry(this: *mut c_void, slot: usize, shader: *mut c_void) {
    let bit: u8 = match slot { 60 => 1 << 1, 64 => 1 << 2, 23 => 1 << 3, _ => return };
    let Some(t) = tables(this) else { return };
    if shader.is_null() { t.geometry &= !bit } else { t.geometry |= bit }
}

/// The host gets the title's views at these slots, so a buffer at the table's is gone.
pub(super) unsafe fn note_views(this: *mut c_void, stage: usize, start: usize, count: usize) {
    if !(start..start.saturating_add(count)).contains(&(TABLE_SLOT as usize)) { return; }
    let Some(t) = tables(this) else { return };
    t.remapped &= !(1 << stage);
    if let Some(i) = STAGES.iter().position(|s| s.0 == stage) { t.stages[i].view = ptr::null_mut(); }
}

/// Brings the textures up to date whose tables this context has only put into buffers.
unsafe fn restore_textures(inner: *mut c_void) {
    let mut hosts = HOSTS.lock().unwrap();
    for h in hosts.iter_mut().filter(|h| h.buffer.filled_by == inner as usize) {
        h.refresh(inner, 0..(ENTRIES * 2).div_ceil(BLOCK));
    }
}

/// A remap changes host slots but not the shadow, so what these stages read is unknown.
pub(super) unsafe fn note_remap(this: *mut c_void, stage: usize, start: usize, count: usize, from_table: bool) {
    let onto_table = (start..start + count).contains(&(TABLE_SLOT as usize));
    if !from_table && !onto_table { return; }
    if onto_table { note_views(this, stage, start, count); }
    if let Some(t) = tables(this) { t.remapped |= 1 << stage; }
    // A dispatch can read the texture before the next draw sees the remap.
    if from_table && stage == 5 && active() { restore_textures((*(this as *const D3D11ContextXV2Obj)).inner); }
}

/// True if the title binds the view again whose table the host already has as a buffer.
pub(super) unsafe fn keeps_buffer(this: *mut c_void, set_views: usize, slot: u32, view: *mut c_void) -> bool {
    if slot != TABLE_SLOT { return false; }
    let (Some(t), Some(i)) = (tables(this), STAGES.iter().position(|s| s.2 == set_views)) else { return false };
    let shadow = &*(*(this as *const D3D11ContextXV2Obj)).srv_shadow;
    !t.stages[i].view.is_null() && shadow[STAGES[i].0][slot as usize].as_ptr() == view
}

/// Goes back to the title's own shaders and views until it sets a shader again. For command
/// lists, which are recorded without the buffer, and for titles that read the state back.
pub(super) unsafe fn leave_buffers(this: *mut c_void, inner: *mut c_void) {
    let Some(t) = tables(this) else { return };
    if active() {
        // Also the textures that no stage has now, such as after ClearState. A list can bind or
        // write them, and a later refresh would replace what it wrote. Other contexts keep
        // theirs, because only the context that filled a buffer can use the resources.
        restore_textures(inner);
    }
    let mut used = false;
    for (s, (_, set, _)) in t.stages.iter_mut().zip(STAGES) {
        let shader = std::mem::replace(&mut s.shader, RetainedChild(ptr::null_mut()));
        used |= !shader.as_ptr().is_null() || !s.view.is_null();
        if std::mem::take(&mut s.buffer_shader) { set_host_shader(inner, set, unwrap_pc_child(shader.as_ptr())); }
    }
    // Binds the texture again.
    if used { refresh_ctx(this, inner); }
}

/// Decides per stage where the draw reads its table and binds the shader and the view for it.
/// Tells which stages have a buffer. Those are up to date.
unsafe fn pick_tables(hosts: &mut [Host], inner: *mut c_void, shadow: &[[RetainedPc; 128]; 6], t: &mut Tables) -> [bool; 2] {
    let mut filled = [false; 2];
    let geometry = t.geometry;
    let remapped = t.remapped & (geometry | !GEOMETRY) != 0;
    // A command list took these textures over. Leave there what their buffers had.
    for h in hosts.iter_mut().filter(|h| h.eager && h.buffer.filled_by == inner as usize) {
        h.refresh(inner, 0..(ENTRIES * 2).div_ceil(BLOCK));
    }
    for (i, (stage, set, set_views)) in STAGES.into_iter().enumerate() {
        let s = &mut t.stages[i];
        if s.shader.as_ptr().is_null() && s.view.is_null() { continue; }
        let title = shadow[stage][TABLE_SLOT as usize].as_ptr();
        // The other stages before the rasterizer share the vertex stage's texture.
        let shared = remapped || (stage == 0
            && (1..4).any(|g| geometry & (1 << g) != 0 && shadow[g][TABLE_SLOT as usize].as_ptr() == title));
        let mut view = ptr::null_mut();
        if !shared && !title.is_null() && !s.shader.as_ptr().is_null() {
            if let Some(h) = hosts.iter_mut().find(|h| h.srv.as_ptr() == title && !h.ring && !h.eager) {
                view = h.fill_buffer(inner);
            }
        }
        filled[i] = !view.is_null();
        if s.buffer_shader != filled[i] {
            let shader = s.shader.as_ptr();
            let pc = if filled[i] { (*(shader as *const D3D11ChildObj)).table_shader.as_ptr() } else { unwrap_pc_child(shader) };
            set_host_shader(inner, set, pc);
            s.buffer_shader = filled[i];
        }
        if s.view != view {
            bind_raw_pc_slot(inner, set_views, TABLE_SLOT, if filled[i] { view } else { title });
            s.view = view;
        }
    }
    filled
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
                    data: Vec::new(), known: Vec::new(), buffer: TableBuffer::default(), foreign: false, plain, used: 0,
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
        if hosts[i].eager {
            hosts[i].buffer.filled_by = 0; // the caller writes the texture
            hosts[i].known.fill(false);
            return false;
        }
        if short || hosts[i].ring != ring || hosts[i].data.len() != size {
            // The caller fills it from the new address. No draw may add bytes of the old one.
            hosts.swap_remove(i);
            return false;
        }
    }
    if short { return false; }
    let i = found.unwrap_or_else(|| add(hosts, Host {
        res: RetainedPc::from_raw(res), srv: RetainedPc(ptr::null_mut()), ring, eager: false, va, len, endian,
        data: vec![0; size], known: vec![false; size.div_ceil(BLOCK)], buffer: TableBuffer::default(), foreign: false, plain, used: 0,
    }));
    let h = &mut hosts[i];
    // The table's own buffer was not written, and `refresh` fills the texture anew after its use.
    let foreign = std::mem::take(&mut h.foreign) && h.buffer.filled_by == 0;
    if foreign || h.endian != endian { h.known.fill(false); }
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

/// `filled` tells that the table is in its buffer and up to date.
unsafe fn refresh_pair(hosts: &mut [Host], inner: *mut c_void, ring: usize, table: Option<usize>, filled: bool) {
    let now = hosts.iter().map(|h| h.used).max().unwrap_or(0) + 1;
    for i in [Some(ring), table].into_iter().flatten() { hosts[i].used = now; }
    if let Some(t) = table {
        if !filled { hosts[t].refresh(inner, 0..(ENTRIES * 2).div_ceil(BLOCK)); }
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
unsafe fn refresh_from_shadow(
    hosts: &mut [Host], inner: *mut c_void, shadow: &[[RetainedPc; 128]; 6], filled: [bool; 2],
) -> bool {
    let mut all_known = true;
    for (stage, filled) in [0usize, 4usize].into_iter().zip(filled) {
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
        refresh_pair(hosts, inner, ring, table, filled);
    }
    all_known
}

/// Uploads the constants that the coming draw reads using the immediate-context SRV shadow when present.
pub(super) unsafe fn refresh_ctx(this: *mut c_void, inner: *mut c_void) {
    if !active() { return; }
    if let Some(t) = tables(this) {
        let shadow = &*(*(this as *const D3D11ContextXV2Obj)).srv_shadow;
        let mut hosts = HOSTS.lock().unwrap();
        let filled = pick_tables(&mut hosts, inner, shadow, t);
        if refresh_from_shadow(&mut hosts, inner, shadow, filled) { return; }
    }
    refresh(inner);
}

/// Uploads the constants that the coming draw reads. Call it right before every draw.
pub(super) unsafe fn refresh(inner: *mut c_void) {
    if !active() { return; }
    for getter in PC_STAGES {
        let Some(ring) = bound(inner, getter, RING_SLOT) else { continue };
        let table = bound(inner, getter, TABLE_SLOT);
        let mut hosts = HOSTS.lock().unwrap();
        let find = |hosts: &[Host], res| hosts.iter().position(|h| h.owns(res) && !h.eager);
        let Some(ring) = find(&hosts, ring) else { continue };
        let found = table.and_then(|t| find(&hosts, t));
        // `pick_tables` has filled a buffer that is bound.
        let filled = found.is_some_and(|t| Some(hosts[t].res.as_ptr() as usize) != table);
        refresh_pair(&mut hosts, inner, ring, found, filled);
    }
}

/// Reports whether the constant ring is active and whether VS slots t64 (table) and t65 (ring) are bound.
pub(super) unsafe fn vs_slots_bound(inner: *mut c_void) -> (bool, bool, bool) {
    (
        active(),
        bound(inner, PC_STAGES[0], TABLE_SLOT).is_some(),
        bound(inner, PC_STAGES[0], RING_SLOT).is_some(),
    )
}

/// Guest constant registers of the vertex shader after a `refresh`, and a bit for each four of
/// them that says whether the buffers that the draw reads hold the same.
pub(super) unsafe fn vertex_registers(inner: *mut c_void) -> Option<(Vec<[u32; 4]>, u64)> {
    if !active() { return None; }
    let (ring, table) = (bound(inner, PC_STAGES[0], RING_SLOT)?, bound(inner, PC_STAGES[0], TABLE_SLOT)?);
    let _no_suspend = enter_no_suspend();
    let mut hosts = HOSTS.lock().unwrap();
    written(|w| w.look(&mut hosts));
    registers_in(&hosts, inner, ring, table)
}

/// `vertex_registers` if the draw has these host buffers bound.
fn registers_in(hosts: &[Host], inner: *mut c_void, ring: usize, table: usize) -> Option<(Vec<[u32; 4]>, u64)> {
    let find = |res| hosts.iter().find(|h| h.owns(res) && !h.eager).map(|h| (h, h.sure(inner as usize, res)));
    let ((ring, ring_sure), (table, table_sure)) = (find(ring)?, find(table)?);
    Some(registers(ring, table, ring_sure && table_sure))
}

/// `sure`: both bound buffers pass `Host::sure`.
fn registers(ring: &Host, table: &Host, sure: bool) -> (Vec<[u32; 4]>, u64) {
    let mut out = Vec::with_capacity(ENTRIES * 4);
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

    thread_local! {
        /// Makes `active` true for one test only.
        pub(super) static IN_USE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    type Shadow = [[RetainedPc; 128]; 6];
    type Table = [u8; ENTRIES * 2];

    /// What is known if the draw has the title's own buffers bound.
    fn registers(ring: &Host, table: &Host) -> (Vec<[u32; 4]>, u64) {
        let sure = [ring, table].iter().all(|h| h.sure(1, h.res.as_ptr() as usize));
        super::registers(ring, table, sure)
    }

    fn empty_shadow() -> Shadow {
        std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())))
    }

    /// Object of the host. Only the device uses `made`: its next buffer and view.
    #[repr(C)]
    struct HostObj { vtbl: *const [usize; 128], dev: *mut c_void, made: [*mut c_void; 2] }

    /// Context of the host. A call is its slot and the object it got.
    #[repr(C)]
    struct HostCtx {
        vtbl: *const [usize; 128], calls: Vec<(usize, *mut c_void)>, buffer: Table, texture: Table, map_hr: HRESULT,
    }

    unsafe extern "system" fn host_count(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn host_get_device(this: *mut c_void, out: *mut *mut c_void) { *out = (*this.cast::<HostObj>()).dev; }
    unsafe extern "system" fn host_texture_desc(_: *mut c_void, out: *mut D3D11_TEXTURE1D_DESC) {
        (*out).Width = ENTRIES as u32;
        (*out).Usage = D3D11_USAGE_DEFAULT;
    }
    unsafe extern "system" fn host_create_buffer(
        this: *mut c_void, desc: *const D3D11_BUFFER_DESC, _: *const c_void, out: *mut *mut c_void,
    ) -> HRESULT {
        assert_eq!(((*desc).ByteWidth, (*desc).Usage), (128, D3D11_USAGE_DYNAMIC));
        *out = (*this.cast::<HostObj>()).made[0];
        S_OK
    }
    unsafe extern "system" fn host_create_view(
        this: *mut c_void, _: *mut c_void, desc: *const [u32; 6], out: *mut *mut c_void,
    ) -> HRESULT {
        assert_eq!(*desc, [57, 1, 0, 64, 0, 0]);
        *out = (*this.cast::<HostObj>()).made[1];
        S_OK
    }
    unsafe extern "system" fn host_set_shader<const SLOT: usize>(
        this: *mut c_void, pc: *mut c_void, _: *const *mut c_void, _: u32,
    ) {
        (*this.cast::<HostCtx>()).calls.push((SLOT, pc));
    }
    unsafe extern "system" fn host_set_views<const SLOT: usize>(this: *mut c_void, slot: u32, n: u32, views: *const *mut c_void) {
        assert_eq!((slot, n), (TABLE_SLOT, 1));
        (*this.cast::<HostCtx>()).calls.push((SLOT, *views));
    }
    unsafe extern "system" fn host_map(
        this: *mut c_void, res: *mut c_void, _: u32, kind: u32, _: u32, out: *mut D3D11MappedSubresourceRaw,
    ) -> HRESULT {
        assert_eq!(kind, D3D11_MAP_WRITE_DISCARD.0 as u32);
        let ctx = &mut *this.cast::<HostCtx>();
        ctx.calls.push((14, res));
        (*out).p_data = ctx.buffer.as_mut_ptr();
        ctx.map_hr
    }
    unsafe extern "system" fn host_unmap(_: *mut c_void, _: *mut c_void, _: u32) {}
    unsafe extern "system" fn host_update(
        this: *mut c_void, res: *mut c_void, _: u32, area: *const D3D11BoxRaw, src: *const c_void, _: u32, _: u32,
    ) {
        let ctx = &mut *this.cast::<HostCtx>();
        let (lo, hi) = area.as_ref().map_or((0, ENTRIES), |a| (a.left as usize, a.right as usize));
        ctx.texture[lo * 2..hi * 2].copy_from_slice(std::slice::from_raw_parts(src.cast::<u8>(), (hi - lo) * 2));
        ctx.calls.push((48, res));
    }
    unsafe extern "system" fn host_clear_state(this: *mut c_void) {
        (*this.cast::<HostCtx>()).calls.push((110, ptr::null_mut()));
    }

    /// A host context, a table texture with the title's view of it, the buffer and view that the
    /// device makes for it, and a converted shader. `own` is a view of the title's own.
    struct Rig {
        texture: *mut c_void, title: *mut c_void, buffer: *mut c_void, view: *mut c_void,
        plain: *mut c_void, converted: *mut c_void, own: *mut c_void,
        shader: *mut c_void, ctx: *mut HostCtx, inner: *mut c_void,
    }

    impl Rig {
        unsafe fn take_calls(&self) -> Vec<(usize, *mut c_void)> { std::mem::take(&mut (*self.ctx).calls) }
        unsafe fn in_buffer(&self) -> Table { (*self.ctx).buffer }
        unsafe fn in_texture(&self) -> Table { (*self.ctx).texture }

        unsafe fn table(&self, guest: &[u8]) -> Host {
            Host {
                res: RetainedPc::from_raw(self.texture), srv: RetainedPc::from_raw(self.title), ring: false, eager: false,
                va: guest.as_ptr() as usize, len: guest.len(), endian: 0, data: vec![0; guest.len()],
                known: vec![false; guest.len().div_ceil(BLOCK)], buffer: TableBuffer::default(), foreign: false, plain: true, used: 0,
            }
        }

        unsafe fn immediate(&self, shadow: &mut Shadow) -> D3D11ContextXV2Obj {
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.inner = self.inner;
            ctx.srv_shadow = shadow;
            ctx
        }
    }

    unsafe fn with_host(test: impl FnOnce(&Rig)) {
        static VTBLS: OnceLock<[[usize; 128]; 3]> = OnceLock::new();
        let [obj_vtbl, dev_vtbl, ctx_vtbl] = VTBLS.get_or_init(|| {
            let (mut obj, mut dev, mut ctx) = ([0usize; 128], [0usize; 128], [0usize; 128]);
            (obj[1], obj[2]) = (host_count as usize, host_count as usize);
            (obj[3], obj[10]) = (host_get_device as usize, host_texture_desc as usize);
            (dev[1], dev[2]) = (host_count as usize, host_count as usize);
            (dev[3], dev[7]) = (host_create_buffer as usize, host_create_view as usize);
            (ctx[11], ctx[25]) = (host_set_shader::<11> as usize, host_set_views::<25> as usize);
            (ctx[9], ctx[8]) = (host_set_shader::<9> as usize, host_set_views::<8> as usize);
            (ctx[14], ctx[15], ctx[48]) = (host_map as usize, host_unmap as usize, host_update as usize);
            ctx[110] = host_clear_state as usize;
            [obj, dev, ctx]
        });
        let mut objs: [HostObj; 7] =
            std::array::from_fn(|_| HostObj { vtbl: obj_vtbl, dev: ptr::null_mut(), made: [ptr::null_mut(); 2] });
        let base = objs.as_mut_ptr();
        let [texture, title, buffer, view, plain, converted, own]: [*mut c_void; 7] = std::array::from_fn(|i| base.add(i).cast());
        let mut dev = HostObj { vtbl: dev_vtbl, dev: ptr::null_mut(), made: [buffer, view] };
        (*base).dev = ptr::addr_of_mut!(dev).cast();
        let mut ctx = HostCtx {
            vtbl: ctx_vtbl, calls: Vec::new(), buffer: [0; ENTRIES * 2], texture: [0; ENTRIES * 2], map_hr: S_OK,
        };
        let ctx = ptr::addr_of_mut!(ctx);
        let mut wrap: D3D11ChildObj = std::mem::zeroed();
        wrap.vtbl = child_state_vtbl_v2();
        wrap.refs = AtomicU32::new(1);
        wrap.inner = plain;
        wrap.table_shader = RetainedPc(converted);
        let shader = ptr::addr_of_mut!(wrap).cast();
        test(&Rig { texture, title, buffer, view, plain, converted, own, shader, ctx, inner: ctx.cast() });
    }

    /// Puts a host into the global list and the ring into use for this test.
    struct RingInUse(usize);

    impl RingInUse {
        fn new(host: Host) -> Self {
            let res = host.res.as_ptr() as usize;
            add(&mut HOSTS.lock().unwrap(), host);
            IN_USE.set(true);
            Self(res)
        }
    }

    impl Drop for RingInUse {
        fn drop(&mut self) {
            IN_USE.set(false);
            HOSTS.lock().unwrap_or_else(|e| e.into_inner()).retain(|h| h.res.as_ptr() as usize != self.0);
        }
    }

    #[test]
    fn uploads_only_changed_blocks_of_the_table() {
        let mut guest = vec![0u8; 8 * BLOCK];
        let mut h = Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring: true, eager: false, va: 0, len: guest.len(), endian: 0,
            data: vec![0; guest.len()], known: vec![false; 8], buffer: TableBuffer::default(), foreign: false, plain: true, used: 0,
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
            data: Vec::new(), known: Vec::new(), buffer: TableBuffer::default(), foreign: false, plain: true, used: 0,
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
            len: data.len(), endian: 0, data, known, buffer: TableBuffer::default(), foreign: false, plain: true, used: 0,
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
            data: vec![0; guest.len()], known: vec![false; 200], buffer: TableBuffer::default(), foreign: false, plain: true, used: 0,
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
                va, len, endian: 0, data: vec![0; len], known: vec![false; len.div_ceil(BLOCK)], buffer: TableBuffer::default(), foreign: false, plain: true, used: 0,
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
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2]));
            assert!(mctx.calls.len() >= 2);
            mctx.calls.clear();
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2]));
            assert!(mctx.calls.is_empty());
            ring_mem[2 * BLOCK + 4] = 0xCD;
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2]));
            assert_eq!(mctx.calls.len(), 1);
            assert_eq!((mctx.calls[0].0, mctx.calls[0].1, mctx.calls[0].2, mctx.calls[0].3[4]), (ptr::addr_of_mut!(r_res) as usize, (2 * BLOCK) as u32, (3 * BLOCK) as u32, 0xCD));
            hosts[0].srv = RetainedPc(ptr::null_mut());
            assert!(!refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2]));
        }
    }

    #[test]
    fn binds_the_buffer_only_together_with_the_converted_shader() {
        for (i, (stage, set, set_views)) in STAGES.into_iter().enumerate() {
            unsafe { with_host(|h| {
                let mut guest = vec![0u8; ENTRIES * 2];
                guest[0] = 7;
                let mut hosts = vec![h.table(&guest)];
                let mut shadow = empty_shadow();
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                let mut t = Tables::new();
                t.stages[i].shader = RetainedChild::from_raw(h.shader);
                let draw = |hosts: &mut [Host], shadow: &Shadow, t: &mut Tables| {
                    let filled = pick_tables(hosts, h.inner, shadow, t);
                    assert!(!filled[1 - i]);
                    (filled[i], h.take_calls())
                };
                let enter = vec![(14, h.buffer), (set, h.converted), (set_views, h.view)];

                assert_eq!(draw(&mut hosts, &shadow, &mut t), (true, enter.clone()));
                assert_eq!(guest, h.in_buffer());
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (true, vec![]));
                guest[0] = 9;
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (true, vec![(14, h.buffer)]));
                assert!(hosts[0].owns(h.buffer as usize) && hosts[0].owns(h.texture as usize) && !hosts[0].owns(h.view as usize));

                // A geometry shader reads the vertex stage's table, so that texture has to be right again.
                shadow[3][64] = RetainedPc::from_raw(h.title);
                t.geometry = 1 << 3;
                if stage == 0 {
                    assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![(set, h.plain), (set_views, h.title)]));
                    hosts[0].refresh(h.inner, 0..2);
                    assert_eq!(h.take_calls(), [(48, h.texture)]);
                    assert_eq!(guest, h.in_texture());
                    t.geometry = 0;
                    assert_eq!(draw(&mut hosts, &shadow, &mut t), (true, enter.clone()));
                } else {
                    assert_eq!(draw(&mut hosts, &shadow, &mut t), (true, vec![]));
                    t.geometry = 0;
                }

                // A shader without a variant gets the title's view.
                (t.stages[i].shader, t.stages[i].buffer_shader) = (RetainedChild(ptr::null_mut()), false);
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![(set_views, h.title)]));
                t.stages[i].shader = RetainedChild::from_raw(h.shader);
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (true, vec![(set, h.converted), (set_views, h.view)]));

                // So does a converted shader if the title binds a texture of its own.
                shadow[stage][64] = RetainedPc::from_raw(h.own);
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![(set, h.plain), (set_views, h.own)]));

                // A command list takes the table over: the texture gets what only the buffer had.
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                guest[1] = 4;
                assert!(draw(&mut hosts, &shadow, &mut t).0);
                hosts[0].eager = true;
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![(48, h.texture), (set, h.plain), (set_views, h.title)]));
                assert_eq!(guest, h.in_texture());
                hosts[0].eager = false;

                // Also if no converted shader is bound any more.
                assert!(draw(&mut hosts, &shadow, &mut t).0);
                t = Tables::new();
                hosts[0].eager = true;
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![(48, h.texture)]));
                hosts[0].eager = false;

                // The buffer has no byte swap.
                t.stages[i].shader = RetainedChild::from_raw(h.shader);
                hosts[0].endian = 1;
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![]));
                hosts[0].endian = 0;

                // A lost device ends the use of the buffer for good.
                (*h.ctx).map_hr = -1;
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![(14, h.buffer)]));
                assert_eq!(draw(&mut hosts, &shadow, &mut t), (false, vec![]));
            }) }
        }
    }

    #[test]
    fn leaving_the_buffer_gives_back_the_shader_the_view_and_the_texture() {
        for (stage, set, set_views) in STAGES {
            unsafe { with_host(|h| {
                let mut guest = vec![3u8; ENTRIES * 2];
                let _ring = RingInUse::new(h.table(&guest));
                let mut shadow = empty_shadow();
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                let mut ctx = h.immediate(&mut shadow);
                let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
                let enter = [(set, h.converted), (14, h.buffer), (set_views, h.view)];

                set_shader(this, h.inner, set, h.shader);
                refresh_ctx(this, h.inner);
                assert_eq!(h.take_calls(), enter);
                assert_eq!(guest, h.in_buffer());
                assert_eq!(h.in_texture(), [0; ENTRIES * 2]);

                // The context of another device can't use this texture.
                with_host(|other| {
                    let mut shadow = empty_shadow();
                    let mut ctx = other.immediate(&mut shadow);
                    leave_buffers(ptr::addr_of_mut!(ctx).cast(), other.inner);
                    assert!(other.take_calls().is_empty() && h.take_calls().is_empty());
                });

                guest[1] = 5;
                leave_buffers(this, h.inner);
                assert_eq!(h.take_calls(), [(48, h.texture), (set, h.plain), (set_views, h.title)]);
                assert_eq!(guest, h.in_texture());

                // It stays like that until the title sets a shader again.
                leave_buffers(this, h.inner);
                refresh_ctx(this, h.inner);
                assert!(h.take_calls().is_empty());
                set_shader(this, h.inner, set, h.shader);
                refresh_ctx(this, h.inner);
                assert_eq!(h.take_calls(), enter);
            }) }
        }
    }

    #[test]
    fn tells_what_the_buffer_of_the_table_holds_whoever_writes_the_texture() {
        unsafe { with_host(|h| {
            let guest = [0u8; ENTRIES * 2];
            let ring = Host {
                res: RetainedPc::from_raw(h.own), ring: true, len: BLOCK, data: vec![7; BLOCK], known: vec![true],
                ..h.table(&guest)
            };
            let mut hosts = vec![ring, h.table(&guest)];
            let known_in = |hosts: &[Host], inner, table: *mut c_void| {
                registers_in(hosts, inner, h.own as usize, table as usize).unwrap().1
            };
            let known = |hosts: &[Host], table| known_in(hosts, h.inner, table);
            let mut w = Written::default();
            w.follow(&hosts, h.texture as usize);

            assert_eq!(hosts[1].fill_buffer(h.inner), h.view);
            assert_eq!((known(&hosts, h.buffer), known(&hosts, h.texture)), (!0, 0));
            assert_eq!(known_in(&hosts, h.own, h.buffer), 0); // another context
            w.note(h.texture as usize);
            w.look(&mut hosts);
            assert_eq!((known(&hosts, h.buffer), known(&hosts, h.texture)), (!0, 0));
            assert_eq!(hosts[1].fill_buffer(h.inner), h.view);
            assert_eq!(h.take_calls(), [(14, h.buffer)]);

            // The texture gets everything again, but something else may write it at any time.
            hosts[1].refresh(h.inner, 0..2);
            assert_eq!(h.take_calls(), [(48, h.texture)]);
            assert_eq!((known(&hosts, h.buffer), known(&hosts, h.texture)), (0, 0));
            let bind = |hosts: &mut Vec<Host>| bind_in(hosts, h.texture, false, (guest.len(), true), guest.as_ptr() as usize, 0);
            assert!(bind(&mut hosts));
            assert_eq!(known(&hosts, h.texture), 0);
            hosts[1].refresh(h.inner, 0..2);
            assert_eq!(h.take_calls(), [(48, h.texture)]);
            assert_eq!(known(&hosts, h.texture), !0);

            // A bind ends the doubt about the texture, not the use of the buffer.
            assert_eq!(hosts[1].fill_buffer(h.inner), h.view);
            hosts[1].foreign = true;
            assert!(bind(&mut hosts) && !hosts[1].foreign);
            assert_eq!(hosts[1].fill_buffer(h.inner), h.view);
            assert_eq!(h.take_calls(), [(14, h.buffer)]);
            hosts[1].refresh(h.inner, 0..2);
            assert_eq!(h.take_calls(), [(48, h.texture)]);
        }) }
    }

    #[test]
    fn a_table_that_the_caller_fills_is_read_from_the_texture() {
        unsafe { with_host(|h| {
            let guest = [5u8; ENTRIES * 2];
            let mut shadow = empty_shadow();
            shadow[0][64] = RetainedPc::from_raw(h.title);
            for eager in [false, true] {
                let mut hosts = vec![h.table(&guest)];
                let mut t = Tables::new();
                t.stages[0].shader = RetainedChild::from_raw(h.shader);
                assert_eq!(pick_tables(&mut hosts, h.inner, &shadow, &mut t), [true, false]);
                h.take_calls();
                // A command list has it too, or this bind has another length.
                hosts[0].eager = eager;
                let len = if eager { guest.len() } else { BLOCK };
                assert!(!bind_in(&mut hosts, h.texture, false, (len, true), guest.as_ptr() as usize, 0));
                assert_eq!(hosts.len(), usize::from(eager));
                // Nothing of the old table may go up over what the caller has written.
                assert_eq!(pick_tables(&mut hosts, h.inner, &shadow, &mut t), [false; 2]);
                assert_eq!(h.take_calls(), [(11, h.plain), (25, h.title)]);
            }
        }) }
    }

    #[test]
    fn a_table_remapped_to_the_compute_stage_is_up_to_date_before_the_next_draw() {
        for (stage, set, set_views) in STAGES {
            unsafe { with_host(|h| {
                let guest = vec![3u8; ENTRIES * 2];
                let _ring = RingInUse::new(h.table(&guest));
                let mut shadow = empty_shadow();
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                let mut ctx = h.immediate(&mut shadow);
                let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
                set_shader(this, h.inner, set, h.shader);
                refresh_ctx(this, h.inner);
                assert_eq!(h.take_calls(), [(set, h.converted), (14, h.buffer), (set_views, h.view)]);

                note_remap(this, 5, 3, 1, false); // another view
                assert!(h.take_calls().is_empty());
                assert_eq!(h.in_texture(), [0; ENTRIES * 2]);
                note_remap(this, 5, 3, 1, true);
                assert_eq!(h.take_calls(), [(48, h.texture)]);
                assert_eq!(guest, h.in_texture());
            }) }
        }
    }

    #[test]
    fn a_draw_after_a_command_list_keeps_the_table_of_the_list() {
        for (stage, set, set_views) in STAGES {
            unsafe { with_host(|h| {
                let (first, second) = (vec![1u8; ENTRIES * 2], vec![2u8; ENTRIES * 2]);
                let _ring = RingInUse::new(h.table(&first));
                let mut shadow = empty_shadow();
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                let mut ctx = h.immediate(&mut shadow);
                let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
                set_shader(this, h.inner, set, h.shader);
                refresh_ctx(this, h.inner);
                assert_eq!(h.take_calls(), [(set, h.converted), (14, h.buffer), (set_views, h.view)]);
                ctx_clear_state(this);
                assert_eq!(h.take_calls(), [(110, ptr::null_mut::<c_void>())]);

                // The list binds the same table with another address.
                let mut rec = DeferredRecorder::new();
                let mut deferred = D3D11ContextXV2Obj::test_context();
                deferred.abi_v2 = 1;
                deferred.recorder = &mut rec;
                let recording: *mut c_void = ptr::addr_of_mut!(deferred).cast();
                assert!(!bind(recording, h.texture, second.as_ptr() as usize, 0, 0, stage as u32, TABLE_SLOT));
                assert!(upload_addressed_srv(recording, ptr::null_mut(), h.texture, second.as_ptr().cast(), 0));
                rec.cmds.push(RecCmd::BindRawSingle { pc_slot: set_views, slot: TABLE_SLOT, obj: RetainedPc::from_raw(h.title) });
                replay_recorded_cmds(this, &rec.cmds, 0, false);
                // First what only the buffer had, then the list's own.
                assert_eq!(h.take_calls(), [(48, h.texture), (48, h.texture), (set_views, h.title)]);
                assert_eq!(second, h.in_texture());

                set_shader(this, h.inner, set, h.shader);
                refresh_ctx(this, h.inner);
                assert_eq!(h.take_calls(), [(set, h.converted), (set, h.plain)]);
                assert_eq!(second, h.in_texture());
            }) }
        }
    }

    #[test]
    fn creates_the_converted_shader_first_and_the_other_on_demand() {
        #[repr(C)]
        struct Device { vtbl: *const [usize; 16], made: [*mut c_void; 2], calls: Vec<(usize, Vec<u8>)>, hr: HRESULT }
        unsafe extern "system" fn create<const SLOT: usize>(
            this: *mut c_void, code: *const c_void, len: usize, _: *mut c_void, out: *mut *mut c_void,
        ) -> HRESULT {
            let dev = &mut *this.cast::<Device>();
            if dev.hr < 0 { return dev.hr; }
            *out = dev.made[dev.calls.len()];
            dev.calls.push((SLOT, std::slice::from_raw_parts(code.cast::<u8>(), len).to_vec()));
            S_OK
        }
        // A container whose only chunk declares the texture at t64 and the ring at t65.
        let words = [
            u32::from_le_bytes(*b"DXBC"), 0, 0, 0, 0, 1, 88, 1, 36, u32::from_le_bytes(*b"SHEX"), 44,
            0x0001_0050, 11, 0x0400_1058, 0x0010_7000, 64, 0x0000_4444, 0x0400_00A2, 0x0010_7000, 65, 16, 0x0100_003E,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        let converted = crate::hle::d3d11x_dxbc::rewrite_table_to_buffer(&code).unwrap();
        let mut other = code.clone();
        other[15 * 4] = 63; // the texture is at another slot

        let mut vtbl = [0usize; 16];
        (vtbl[12], vtbl[15]) = (create::<12> as usize, create::<15> as usize);
        D3D11_STD_ABI.store(false, Ordering::Release);
        D3D11X_ABI_V2.store(true, Ordering::Release);
        for ((_, set, _), slot) in STAGES.into_iter().zip([12, 15]) {
            unsafe { with_host(|h| {
                let mut dev = Device { vtbl: &vtbl, made: [h.converted, h.plain], calls: Vec::new(), hr: S_OK };
                let mut wrapper: D3D11DeviceXObj = std::mem::zeroed();
                wrapper.inner = ptr::addr_of_mut!(dev).cast();
                let wrapper: *mut c_void = ptr::addr_of_mut!(wrapper).cast();
                let make = |code: &[u8], linkage| create_table_shader(wrapper, slot, code.as_ptr().cast(), code.len(), linkage);

                // No variant: the caller creates the shader as usual.
                assert!(make(&other, ptr::null_mut()).is_null() && make(&code, h.own).is_null());
                dev.hr = -1;
                assert!(make(&code, ptr::null_mut()).is_null());
                dev.hr = S_OK;
                assert!(dev.calls.is_empty());

                let shader = make(&code, ptr::null_mut());
                assert_eq!(dev.calls, [(slot, converted.clone())]);
                assert!(child_kind_of(shader) == Some(ChildKind::State));
                assert_eq!((*shader.cast::<D3D11ChildObj>()).table_shader.as_ptr(), h.converted);

                // Nothing needs the title's own shader until a draw can't use the buffer.
                let mut shadow = empty_shadow();
                let mut ctx = h.immediate(&mut shadow);
                let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
                IN_USE.set(true);
                set_shader(this, h.inner, set, shader);
                IN_USE.set(false);
                assert_eq!(h.take_calls(), [(set, h.converted)]);
                assert_eq!(dev.calls.len(), 1);
                set_shader(this, h.inner, set, shader);
                assert_eq!(h.take_calls(), [(set, h.plain)]);
                assert_eq!(dev.calls[1..], [(slot, code.clone())]);

                set_shader(this, h.inner, set, ptr::null_mut());
                assert_eq!(h.take_calls(), [(set, ptr::null_mut::<c_void>())]);
                assert_eq!(child_release(shader), 0);
            }) }
        }
    }

    #[test]
    fn follows_the_table_slot_through_binds_and_remaps() {
        unsafe {
            let mut shadow: [[RetainedPc; 128]; 6] = std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())));
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.srv_shadow = &mut shadow;
            let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
            let state = || {
                let t = tables(this).unwrap();
                (!t.stages[0].view.is_null(), t.remapped)
            };
            let bind_buffer = || tables(this).unwrap().stages[0].view = 8 as *mut c_void; // never used as a pointer
            bind_buffer();
            assert!(keeps_buffer(this, 25, TABLE_SLOT, ptr::null_mut()));
            assert!(!keeps_buffer(this, 25, TABLE_SLOT, 16 as *mut c_void)); // another view
            assert!(!keeps_buffer(this, 8, TABLE_SLOT, ptr::null_mut())); // the pixel stage has none
            note_views(this, 0, 60, 4);
            note_views(this, 4, 64, 1);
            note_remap(this, 0, 62, 2, false);
            assert_eq!(state(), (true, 0));
            note_views(this, 0, 60, 5);
            assert_eq!(state(), (false, 0));
            bind_buffer();
            note_remap(this, 3, 64, 1, true); // the geometry stage reads the vertex stage's table
            assert_eq!(state(), (true, 1 << 3));
            note_remap(this, 0, 63, 2, false);
            assert_eq!(state(), (false, 0b1001));
            note_views(this, 0, 64, 1);
            assert_eq!(state(), (false, 1 << 3));
            // Deferred contexts always record the texture.
            ctx.srv_shadow = ptr::null_mut();
            assert!(tables(this).is_none());
        }
    }
}
