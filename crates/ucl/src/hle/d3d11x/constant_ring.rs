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
//!
//! The ring has a dynamic buffer too, if only one stage reads it. Blocks that no draw can read
//! yet are appended to it. A changed block that a draw can still read discards the old content,
//! and then each draw appends the blocks it needs. Command lists, geometry shaders and remaps
//! get the title's own buffer, which is brought up to date first.
use super::*;
use crate::hle::d3d11x_dxbc::{RING_SLOT, TABLE_SLOT};
use crate::hle::kernelx::process::enter_no_suspend;
use windows::Win32::Graphics::Direct3D11::{
    D3D11_FEATURE_D3D11_OPTIONS, D3D11_FEATURE_DATA_D3D11_OPTIONS, D3D11_MAP_WRITE_NO_OVERWRITE,
};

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

/// The second home of a ring, or of a table for converted shaders.
#[derive(Default)]
struct DynamicBuffer {
    host: Option<(RetainedPc, RetainedPc)>, // buffer and view
    failed: bool,
    /// Host context that filled the buffer, or 0. If set, `data` and `known` tell what the
    /// buffer holds, and the title's resource is out of date.
    filled_by: usize,
    /// Blocks of a ring that were written since the last discard, so a draw can read them.
    /// Empty if the next write has to discard.
    written: Vec<bool>,
}

/// Whether the driver lets us append to a buffer that shaders read.
unsafe fn can_append(dev: *mut c_void) -> bool {
    let Some(dev) = ID3D11Device::from_raw_borrowed(&dev) else { return false };
    let mut options = D3D11_FEATURE_DATA_D3D11_OPTIONS::default();
    let size = std::mem::size_of_val(&options) as u32;
    dev.CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, ptr::addr_of_mut!(options).cast(), size).is_ok()
        && options.MapNoOverwriteOnDynamicBufferSRV.as_bool()
}

/// Creates the dynamic buffer for a ring or table of the title and a view of it.
unsafe fn create_dynamic_buffer(title: *mut c_void, ring: bool, size: usize) -> Option<(RetainedPc, RetainedPc)> {
    let get_device: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(title, 3));
    let mut dev = ptr::null_mut();
    get_device(title, &mut dev);
    if dev.is_null() { return None; }
    let dev = RetainedPc(dev);
    if ring && !can_append(dev.as_ptr()) { return None; }
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: size as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: 8, // SHADER_RESOURCE
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: if ring { 0x40 /* BUFFER_STRUCTURED */ } else { 0 },
        StructureByteStride: if ring { 16 } else { 0 },
    };
    let create: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev.as_ptr(), 3));
    let mut res = ptr::null_mut();
    if create(dev.as_ptr(), &desc, ptr::null(), &mut res) < 0 || res.is_null() { return None; }
    let res = RetainedPc(res);
    let (format, stride) = if ring { (0, 16) } else { (57 /* R16_UINT */, 2) };
    let desc: [u32; 6] = [format, 1 /* BUFFER */, 0, (size / stride) as u32, 0, 0];
    let create: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev.as_ptr(), 7));
    let mut view = ptr::null_mut();
    if create(dev.as_ptr(), res.as_ptr(), desc.as_ptr().cast(), &mut view) < 0 || view.is_null() { return None; }
    Some((res, RetainedPc(view)))
}

/// Maps a dynamic buffer. Null if the call fails.
unsafe fn map_buffer(inner: *mut c_void, res: *mut c_void, kind: u32) -> *mut u8 {
    let map: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
    if map(inner, res, 0, kind, 0, &mut mapped) < 0 { ptr::null_mut() } else { mapped.p_data }
}

unsafe fn unmap_buffer(inner: *mut c_void, res: *mut c_void) {
    let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 15));
    unmap(inner, res, 0);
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
    buffer: DynamicBuffer,
    used: u64,
    /// `describe` for `res`, once `bind` has asked.
    desc: Option<Desc>,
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
    /// Of a ring's dynamic buffer that also takes `written`.
    fn sure(&self, inner: usize, res: usize) -> bool {
        if self.res.as_ptr() as usize == res {
            // While the other buffer is in use, `known` tells nothing about the title's.
            return self.buffer.filled_by == 0 && self.plain && !self.foreign;
        }
        self.buffer.filled_by == inner // nothing but `fill_buffer` and `fill_ring` writes it
    }

    /// Whether the host resource is the title's or the dynamic buffer.
    fn owns(&self, res: usize) -> bool {
        self.res.as_ptr() as usize == res || self.buffer.host.as_ref().is_some_and(|(b, _)| b.as_ptr() as usize == res)
    }

    /// The dynamic buffer and its view, created at the first use. `None` if there can't be one.
    unsafe fn dynamic(&mut self) -> Option<(*mut c_void, *mut c_void)> {
        if self.buffer.host.is_none() && !self.buffer.failed {
            self.buffer.host = create_dynamic_buffer(self.res.as_ptr(), self.ring, self.data.len());
            self.buffer.failed = self.buffer.host.is_none();
        }
        if self.buffer.failed { return None; }
        self.buffer.host.as_ref().map(|(r, v)| (r.as_ptr(), v.as_ptr()))
    }

    /// Brings the ring's buffer up to date for one draw. Returns its view, or null if the
    /// title's buffer has to do.
    unsafe fn fill_ring(&mut self, inner: *mut c_void, blocks: &[usize]) -> *mut c_void {
        if !self.ring { return ptr::null_mut(); }
        let Some((res, view)) = self.dynamic() else { return ptr::null_mut() };
        if std::mem::replace(&mut self.buffer.filled_by, inner as usize) != inner as usize {
            self.known.fill(false);
            self.buffer.written.clear();
        }
        let va = self.va;
        memexport::before_cpu_read(va, self.len);
        let count = self.known.len();
        let mut discard = self.buffer.written.is_empty();
        let mut missing = false;
        let mut tmp = [0u8; BLOCK];
        for &b in blocks.iter().filter(|&&b| b < count) {
            let written = self.buffer.written.get(b) == Some(&true);
            missing |= !written;
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(self.len);
            if lo >= hi { continue; }
            let at = va.wrapping_add(lo);
            if self.known[b] && equals_guest(at, &self.data[lo..hi]) { continue; }
            // The title may write it again, so all later steps use this one copy.
            let buf = &mut tmp[..hi - lo];
            if !read_guest(at, buf) { continue; }
            self.data[lo..hi].copy_from_slice(buf);
            self.known[b] = true;
            discard |= written; // an earlier draw needs the old bytes
        }
        if !discard && !missing { return view; }
        let kind = if discard { D3D11_MAP_WRITE_DISCARD } else { D3D11_MAP_WRITE_NO_OVERWRITE };
        let mapped = map_buffer(inner, res, kind.0 as u32);
        if mapped.is_null() {
            self.buffer.failed = true; // `refresh` uploads everything again
            return ptr::null_mut();
        }
        if discard {
            self.buffer.written.clear();
            self.buffer.written.resize(count, false);
        }
        let mut bytes = 0;
        for &b in blocks.iter().filter(|&&b| b < count) {
            if std::mem::replace(&mut self.buffer.written[b], true) { continue; }
            // Also blocks that can't be read, because a discard leaves garbage in them.
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(self.data.len());
            let buf = &mut tmp[..hi - lo];
            buf.copy_from_slice(&self.data[lo..hi]);
            apply_gcn_endian_swap(buf, self.endian);
            ptr::copy_nonoverlapping(buf.as_ptr(), mapped.add(lo), buf.len());
            bytes += buf.len() as u64;
        }
        unmap_buffer(inner, res);
        STAT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        STAT_SYNC_BYTES.fetch_add(bytes, Ordering::Relaxed);
        view
    }

    /// Goes back to the title's resource and uploads what only the dynamic buffer had.
    unsafe fn restore(&mut self, inner: *mut c_void) {
        let blocks: Vec<usize> = (0..self.known.len()).filter(|&b| !self.ring || self.known[b]).collect();
        self.refresh(inner, blocks.into_iter());
    }

    /// Brings the table's buffer up to date. Returns its view, or null if the texture has to do.
    unsafe fn fill_buffer(&mut self, inner: *mut c_void) -> *mut c_void {
        if self.endian != 0 { return ptr::null_mut(); } // only `refresh` swaps bytes
        let Some((res, view)) = self.dynamic() else { return ptr::null_mut() };
        if std::mem::replace(&mut self.buffer.filled_by, inner as usize) != inner as usize { self.known.fill(false); }
        let va = self.va;
        memexport::before_cpu_read(va, self.len);
        let runs = self.update(0..(ENTRIES * 2).div_ceil(BLOCK), |at, out| read_guest(va.wrapping_add(at), out));
        if runs.is_empty() {
            return if self.known.contains(&false) { ptr::null_mut() } else { view };
        }
        let mapped = map_buffer(inner, res, D3D11_MAP_WRITE_DISCARD.0 as u32);
        if mapped.is_null() {
            // The device was removed or has no memory left, so don't try it at every draw.
            self.buffer.failed = true;
            return ptr::null_mut();
        }
        ptr::copy_nonoverlapping(self.data.as_ptr(), mapped, self.data.len());
        unmap_buffer(inner, res);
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
    /// The same for the ring.
    ring_view: *mut c_void,
}

/// Table bindings of an immediate ABI v2 context.
pub(super) struct Tables {
    stages: [TableStage; 2],
    /// Bits of `GEOMETRY` stages with a shader.
    geometry: u8,
    /// Bits of the stages that a slot remap gave the table, or another view in its place.
    remapped: u8,
    /// The same for the ring.
    ring_remapped: u8,
}

impl Tables {
    pub(super) fn new() -> Self {
        let stage = |_| TableStage {
            shader: RetainedChild(ptr::null_mut()), buffer_shader: false, view: ptr::null_mut(), ring_view: ptr::null_mut(),
        };
        Self { stages: std::array::from_fn(stage), geometry: 0, remapped: 0, ring_remapped: 0 }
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

/// The host gets the title's views at these slots, so a dynamic buffer there is gone.
pub(super) unsafe fn note_views(this: *mut c_void, stage: usize, start: usize, count: usize) {
    let range = start..start.saturating_add(count);
    let table = range.contains(&(TABLE_SLOT as usize));
    let ring = range.contains(&(RING_SLOT as usize));
    if !table && !ring { return; }
    let Some(t) = tables(this) else { return };
    let i = STAGES.iter().position(|s| s.0 == stage);
    if table {
        t.remapped &= !(1 << stage);
        if let Some(i) = i { t.stages[i].view = ptr::null_mut(); }
    }
    if ring {
        t.ring_remapped &= !(1 << stage);
        if let Some(i) = i { t.stages[i].ring_view = ptr::null_mut(); }
    }
}

/// Brings the title's resources up to date that this context has only put into dynamic buffers.
unsafe fn restore_resources(inner: *mut c_void) {
    let mut hosts = HOSTS.lock().unwrap();
    for h in hosts.iter_mut().filter(|h| h.buffer.filled_by == inner as usize) {
        h.restore(inner);
    }
}

/// Whether the views of a slot may be replaced by one of a dynamic buffer. Another slot that gets
/// the title's view of it needs the title's resource.
pub(super) fn has_buffer(slot: usize) -> bool {
    [TABLE_SLOT, RING_SLOT].contains(&(slot as u32))
}

/// A remap changes host slots but not the shadow, so what these stages read is unknown.
pub(super) unsafe fn note_remap(this: *mut c_void, stage: usize, start: usize, count: usize, from_table: bool) {
    let onto_table = (start..start + count).contains(&(TABLE_SLOT as usize));
    let onto_ring = (start..start + count).contains(&(RING_SLOT as usize));
    if !from_table && !onto_table && !onto_ring { return; }
    note_views(this, stage, start, count);
    if let Some(t) = tables(this) {
        if from_table || onto_table { t.remapped |= 1 << stage; }
        if onto_ring { t.ring_remapped |= 1 << stage; }
    }
    // A dispatch can read the resources before the next draw sees the remap.
    if from_table && stage == 5 && active() { restore_resources((*(this as *const D3D11ContextXV2Obj)).inner); }
}

/// True if the title binds the view again whose table or ring the host already has as a buffer.
pub(super) unsafe fn keeps_buffer(this: *mut c_void, set_views: usize, slot: u32, view: *mut c_void) -> bool {
    let (Some(t), Some(i)) = (tables(this), STAGES.iter().position(|s| s.2 == set_views)) else { return false };
    let buffer = match slot {
        TABLE_SLOT => t.stages[i].view,
        RING_SLOT => t.stages[i].ring_view,
        _ => return false,
    };
    let shadow = &*(*(this as *const D3D11ContextXV2Obj)).srv_shadow;
    !buffer.is_null() && shadow[STAGES[i].0][slot as usize].as_ptr() == view
}

/// Goes back to the title's own shaders and views. For command lists, which are recorded
/// without the buffers, and for titles that read the state back. The table stays in its
/// texture until the title sets a shader again, the ring only until the next draw.
pub(super) unsafe fn leave_buffers(this: *mut c_void, inner: *mut c_void) {
    let Some(t) = tables(this) else { return };
    if active() {
        // Also the resources that no stage has now, such as after ClearState. A list can bind or
        // write them, and a later refresh would replace what it wrote. Other contexts keep
        // theirs, because only the context that filled a buffer can use the resources.
        restore_resources(inner);
    }
    let shadow = &*(*(this as *const D3D11ContextXV2Obj)).srv_shadow;
    let mut used = false;
    for (s, (stage, set, set_views)) in t.stages.iter_mut().zip(STAGES) {
        let shader = std::mem::replace(&mut s.shader, RetainedChild(ptr::null_mut()));
        used |= !shader.as_ptr().is_null() || !s.view.is_null() || !s.ring_view.is_null();
        if std::mem::take(&mut s.buffer_shader) { set_host_shader(inner, set, unwrap_pc_child(shader.as_ptr())); }
        if !std::mem::replace(&mut s.view, ptr::null_mut()).is_null() {
            bind_raw_pc_slot(inner, set_views, TABLE_SLOT, shadow[stage][TABLE_SLOT as usize].as_ptr());
        }
        if !std::mem::replace(&mut s.ring_view, ptr::null_mut()).is_null() {
            bind_raw_pc_slot(inner, set_views, RING_SLOT, shadow[stage][RING_SLOT as usize].as_ptr());
        }
    }
    if !used || !active() { return; }
    // A list inherits table and ring, and the title can have changed them since the last draw.
    let all_known = refresh_from_shadow(&mut HOSTS.lock().unwrap(), inner, shadow, [false; 2], None);
    if !all_known { refresh(inner); }
}

/// Decides per stage where the draw reads its table and binds the shader and the view for it.
/// Tells which stages have a buffer. Those are up to date.
unsafe fn pick_tables(hosts: &mut [Host], inner: *mut c_void, shadow: &[[RetainedPc; 128]; 6], t: &mut Tables) -> [bool; 2] {
    let mut filled = [false; 2];
    let geometry = t.geometry;
    let remapped = t.remapped & (geometry | !GEOMETRY) != 0;
    // A command list took these resources over. Leave there what their buffers had.
    for h in hosts.iter_mut().filter(|h| h.eager && h.buffer.filled_by == inner as usize) {
        h.restore(inner);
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
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_GUARD_PAGE};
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
        // Leaf compare: 1 if equal, 0 if not or if a byte can't be read.
        ".globl ucl_ring_safe_equal",
        "ucl_ring_safe_equal:",
        "ucl_ring_safe_equal_start:",
        "cmp r8, 64",
        "jb 6f",
        "5:",
        "movdqu xmm0, [rcx]",
        "movdqu xmm1, [rcx + 16]",
        "movdqu xmm2, [rcx + 32]",
        "movdqu xmm3, [rcx + 48]",
        "movdqu xmm4, [rdx]",
        "movdqu xmm5, [rdx + 16]",
        "pcmpeqb xmm0, xmm4",
        "pcmpeqb xmm1, xmm5",
        "movdqu xmm4, [rdx + 32]",
        "movdqu xmm5, [rdx + 48]",
        "pcmpeqb xmm2, xmm4",
        "pcmpeqb xmm3, xmm5",
        "pand xmm0, xmm1",
        "pand xmm2, xmm3",
        "pand xmm0, xmm2",
        "pmovmskb eax, xmm0",
        "cmp eax, 0xffff",
        "jne ucl_ring_safe_equal_fail",
        "add rcx, 64",
        "add rdx, 64",
        "sub r8, 64",
        "cmp r8, 64",
        "jae 5b",
        "6:",
        "test r8, r8",
        "jz 8f",
        "7:",
        "mov al, [rcx]",
        "cmp al, [rdx]",
        "jne ucl_ring_safe_equal_fail",
        "inc rcx",
        "inc rdx",
        "dec r8",
        "jnz 7b",
        "ucl_ring_safe_equal_end:",
        "8:",
        "mov eax, 1",
        "ret",
        "ucl_ring_safe_equal_fail:",
        "xor eax, eax",
        "ret",
        // Leaf touch: 1 if a byte of each of rdx pages from rcx on can be read, else 0.
        ".globl ucl_ring_safe_touch",
        "ucl_ring_safe_touch:",
        "ucl_ring_safe_touch_start:",
        "9:",
        "mov al, [rcx]",
        "add rcx, 4096",
        "dec rdx",
        "jnz 9b",
        "ucl_ring_safe_touch_end:",
        "mov eax, 1",
        "ret",
        "ucl_ring_safe_touch_fail:",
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
        "lea rax, [rip + ucl_ring_safe_equal_start]",
        "mov [rcx + 24], rax",
        "lea rax, [rip + ucl_ring_safe_equal_end]",
        "mov [rcx + 32], rax",
        "lea rax, [rip + ucl_ring_safe_equal_fail]",
        "mov [rcx + 40], rax",
        "lea rax, [rip + ucl_ring_safe_touch_start]",
        "mov [rcx + 48], rax",
        "lea rax, [rip + ucl_ring_safe_touch_end]",
        "mov [rcx + 56], rax",
        "lea rax, [rip + ucl_ring_safe_touch_fail]",
        "mov [rcx + 64], rax",
        "ret",
    );

    extern "C" {
        fn ucl_ring_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
        fn ucl_ring_safe_equal(a: *const u8, b: *const u8, len: usize) -> u32;
        fn ucl_ring_safe_touch(first: *const u8, pages: usize) -> u32;
        fn ucl_ring_safe_copy_bounds(out: *mut usize);
    }

    /// Start, end and the place to go on after a fault, for the copy, the compare and the touch.
    static BOUNDS: OnceLock<Option<[[usize; 3]; 3]>> = OnceLock::new();

    pub(super) fn bounds() -> Option<[[usize; 3]; 3]> {
        *BOUNDS.get_or_init(|| {
            let mut b = [[0usize; 3]; 3];
            unsafe {
                ucl_ring_safe_copy_bounds(b.as_mut_ptr().cast());
                // Tail priority (0) runs after lazy-commit handlers (priority 1) and applies to all threads.
                (!AddVectoredExceptionHandler(0, Some(handler)).is_null()).then_some(b)
            }
        })
    }

    /// The first read of a guard page ends the guard. That was not the read its owner waits for.
    unsafe fn guard_again(va: usize) {
        use windows_sys::Win32::System::Memory::{VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, PAGE_GUARD};
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(va as *const _, &mut m, std::mem::size_of_val(&m)) != 0 {
            VirtualProtect(va as *const _, 1, m.Protect | PAGE_GUARD, &mut 0);
        }
    }

    /// Where the leaf that has the instruction goes on after a fault.
    pub(super) fn after_fault_at(rip: usize) -> Option<usize> {
        let leaves = (*BOUNDS.get()?)?;
        leaves.into_iter().find(|&[start, end, _]| rip >= start && rip < end).map(|[_, _, fail]| fail)
    }

    pub(super) unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
        if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
            return 0;
        }
        let r = &*(*info).ExceptionRecord;
        let unreadable = matches!(r.ExceptionCode, EXCEPTION_ACCESS_VIOLATION | EXCEPTION_GUARD_PAGE);
        if !unreadable || r.NumberParameters < 1 || r.ExceptionInformation[0] != 0 {
            return 0;
        }
        let c = &mut *(*info).ContextRecord;
        let Some(fail) = after_fault_at(c.Rip as usize) else {
            return 0;
        };
        if r.ExceptionCode == EXCEPTION_GUARD_PAGE && r.NumberParameters > 1 {
            guard_again(r.ExceptionInformation[1]);
        }
        c.Rip = fail as u64;
        -1
    }

    /// Whether the range is in the part of the address space that programs have.
    fn in_user_space(va: usize, len: usize) -> bool {
        va >= 0x10000 && va.checked_add(len).is_some_and(|e| e <= 0x0000_7FFF_FFFF_0000)
    }

    pub(super) fn touch(va: usize, len: usize) -> bool {
        if len == 0 || !in_user_space(va, len) || bounds().is_none() { return false; }
        let first = va & !(super::PAGE - 1);
        unsafe { ucl_ring_safe_touch(first as *const u8, (va + len - first).div_ceil(super::PAGE)) != 0 }
    }

    pub(super) fn equals(va: usize, bytes: &[u8]) -> bool {
        if bytes.is_empty() { return true; }
        if !in_user_space(va, bytes.len()) { return false; }
        if bounds().is_none() {
            return super::equals_by_copy(va, bytes);
        }
        unsafe { ucl_ring_safe_equal(va as *const u8, bytes.as_ptr(), bytes.len()) != 0 }
    }

    pub(super) fn read(va: usize, out: &mut [u8]) -> bool {
        if out.is_empty() { return true; }
        if !in_user_space(va, out.len()) { return false; }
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

/// Whether the instruction is one of UCL's guarded reads, whose faults are answers and no errors.
pub(crate) fn is_guarded_read(rip: usize) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    { safe_copy::after_fault_at(rip).is_some() }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    { let _ = rip; false }
}

/// Whether each page of the range can be read, by a guarded read of one byte. False only means
/// that Windows has to decide. A guard page stays one. Pages that are committed on first use are.
pub(super) fn touch_guest(va: usize, len: usize) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    { safe_copy::touch(va, len) }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    { let _ = (va, len); false }
}

/// Whether guest memory that can be unmapped by now holds `bytes`. Guarded as `read_guest` is, but
/// nothing is copied.
pub(super) fn equals_guest(va: usize, bytes: &[u8]) -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    { safe_copy::equals(va, bytes) }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    { equals_by_copy(va, bytes) }
}

/// `equals_guest` where the compare can't be guarded.
fn equals_by_copy(va: usize, bytes: &[u8]) -> bool {
    let mut piece = [0u8; PAGE];
    bytes.chunks(PAGE).enumerate().all(|(n, want)| {
        let got = &mut piece[..want.len()];
        read_guest(va + n * PAGE, got) && *got == *want
    })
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

/// What a host buffer is, which never changes: its size, `Host::plain`, and whether the GPU can
/// write it through a view.
#[derive(Clone, Copy)]
struct Desc { size: usize, plain: bool, by_view: bool }

/// Asks the host about a resource. `None` if it can't be the ring or, without `ring`, the table.
unsafe fn describe(res: *mut c_void, ring: bool) -> Option<Desc> {
    if ring {
        let mut d = D3D11_BUFFER_DESC::default();
        let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) = std::mem::transmute(pc_slot(res, 10));
        get(res, &mut d);
        (d.StructureByteStride == 16 && d.Usage == D3D11_USAGE_DEFAULT).then(|| Desc {
            size: d.ByteWidth as usize,
            plain: plain(d.BindFlags, d.CPUAccessFlags, d.MiscFlags),
            by_view: d.BindFlags & BIND_VIEW != 0,
        })
    } else {
        let mut d = D3D11_TEXTURE1D_DESC::default();
        let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_TEXTURE1D_DESC) = std::mem::transmute(pc_slot(res, 10));
        get(res, &mut d);
        (d.Width as usize == ENTRIES && d.Usage == D3D11_USAGE_DEFAULT).then(|| Desc {
            size: ENTRIES * 2,
            plain: plain(d.BindFlags, d.CPUAccessFlags, d.MiscFlags),
            by_view: d.BindFlags & BIND_VIEW != 0,
        })
    }
}

/// Records an address-based bind of `res` through its view `srv`. False means that the caller must
/// upload as usual.
pub(super) unsafe fn bind(
    this: *mut c_void, (res, srv): (*mut c_void, *mut c_void), va: usize, elements: u32, endian: u32, stage: u32, slot: u32,
) -> bool {
    if (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return false; }
    let ring = slot == RING_SLOT;
    if !ring && slot != TABLE_SLOT || ring != (elements != 0) { return false; }
    // Draws refresh the geometry and pixel stages. Compute has its own buffers.
    if addressed_srv_stage_bucket(stage) > 1 { return false; }
    let mut hosts = HOSTS.lock().unwrap();
    // A buffer in `hosts` is held, so no other one can have its address.
    let known = hosts.iter().find(|h| h.res.as_ptr() == res && h.ring == ring).and_then(|h| h.desc);
    let Some(desc) = known.or_else(|| describe(res, ring)) else { return false };
    let Desc { size, plain, by_view } = desc;
    let size = if ring { size.min((elements as usize).saturating_mul(16)) } else { size };
    if ctx_recorder(this).is_some() {
        match hosts.iter_mut().find(|h| h.res.as_ptr() == res) {
            Some(h) => h.eager = true,
            None => {
                add(&mut hosts, Host {
                    res: RetainedPc::from_raw(res), srv: RetainedPc(ptr::null_mut()), ring, eager: true, va, len: 0, endian,
                    data: Vec::new(), known: Vec::new(), buffer: DynamicBuffer::default(), foreign: false, plain, used: 0,
                    desc: Some(desc),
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
    if let Some(h) = hosts.iter_mut().find(|h| h.res.as_ptr() == res) { h.desc = Some(desc); }
    note_srv_in(&mut hosts, res, srv);
    if by_view { WRITABLE.store(true, Ordering::Release); }
    ACTIVE.store(true, Ordering::Release);
    true
}

/// `bind` for the draws of an immediate context.
unsafe fn bind_in(
    hosts: &mut Vec<Host>, res: *mut c_void, ring: bool, (size, plain): (usize, bool), va: usize, endian: u32,
) -> bool {
    let found = hosts.iter().position(|h| h.res.as_ptr() == res);
    // Everything that reads this memory later does it with `read_guest` or `equals_guest`.
    let len = seen_pages::readable(va, size).min(size);
    let short = len < if ring { BLOCK } else { size };
    if let Some(i) = found {
        if hosts[i].eager {
            hosts[i].buffer.filled_by = 0; // the caller writes the title's resource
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
        data: vec![0; size], known: vec![false; size.div_ceil(BLOCK)], buffer: DynamicBuffer::default(), foreign: false, plain, used: 0,
        desc: None,
    }));
    let h = &mut hosts[i];
    // The dynamic buffer was not written, and `refresh` fills the title's resource anew after its use.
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

/// Records the host SRV paired with a ring or table resource to avoid `GetShaderResources`.
fn note_srv_in(hosts: &mut [Host], res: *mut c_void, srv: *mut c_void) {
    if res.is_null() || srv.is_null() { return; }
    if let Some(h) = hosts.iter_mut().find(|h| h.res.as_ptr() == res) {
        if h.srv.as_ptr() != srv {
            h.srv = unsafe { RetainedPc::from_raw(srv) };
        }
    }
}

/// `filled` tells that the table is in its buffer and up to date. With `append`, the constants
/// go to the ring's dynamic buffer if there is one. Returns its view then, else null.
unsafe fn refresh_pair(
    hosts: &mut [Host], inner: *mut c_void, ring: usize, table: Option<usize>, filled: bool, append: bool,
) -> *mut c_void {
    let now = hosts.iter().map(|h| h.used).max().unwrap_or(0) + 1;
    for i in [Some(ring), table].into_iter().flatten() { hosts[i].used = now; }
    if let Some(t) = table {
        if !filled { hosts[t].refresh(inner, 0..(ENTRIES * 2).div_ceil(BLOCK)); }
        let mut blocks = [0usize; ENTRIES];
        let mut n = 0usize;
        for b in entries(&hosts[t].data) {
            if n < ENTRIES { blocks[n] = b; n += 1; }
        }
        if append {
            let view = hosts[ring].fill_ring(inner, &blocks[..n]);
            if !view.is_null() { return view; }
        }
        // `Host::refresh` (`Host::update`) requires ascending block numbers for gap merging; `fill_ring` indexes disjoint blocks directly.
        blocks[..n].sort_unstable();
        hosts[ring].refresh(inner, blocks[..n].iter().copied());
    } else {
        let count = hosts[ring].known.len();
        hosts[ring].refresh(inner, 0..count);
    }
    ptr::null_mut()
}

/// Returns `false` if a stage has a view at the ring's slot that `bind` has not seen.
/// Without `tables`, all constants go to the title's own resources and no view changes.
unsafe fn refresh_from_shadow(
    hosts: &mut [Host], inner: *mut c_void, shadow: &[[RetainedPc; 128]; 6], filled: [bool; 2],
    mut tables: Option<&mut Tables>,
) -> bool {
    let mut all_known = true;
    for (i, (stage, _, set_views)) in STAGES.into_iter().enumerate() {
        let ring_srv = shadow[stage][RING_SLOT as usize].as_ptr();
        if ring_srv.is_null() { continue; }
        let mut view = ptr::null_mut();
        if let Some(ring) = hosts.iter().position(|h| h.srv.as_ptr() == ring_srv && !h.eager) {
            let table_srv = shadow[stage][TABLE_SLOT as usize].as_ptr();
            let table = (!table_srv.is_null())
                .then(|| hosts.iter().position(|h| h.srv.as_ptr() == table_srv && !h.eager))
                .flatten();
            // Any other stage that reads this ring has the title's buffer.
            let append = tables.as_deref().is_some_and(|t| {
                (t.remapped | t.ring_remapped) & (t.geometry | !GEOMETRY) == 0
                    && shadow[STAGES[1 - i].0][RING_SLOT as usize].as_ptr() != ring_srv
                    && !(1..4).any(|g| t.geometry & (1 << g) != 0 && shadow[g][RING_SLOT as usize].as_ptr() == ring_srv)
            });
            view = refresh_pair(hosts, inner, ring, table, filled[i], append);
        } else {
            all_known = false;
        }
        if let Some(t) = tables.as_deref_mut() {
            let s = &mut t.stages[i];
            if s.ring_view != view {
                bind_raw_pc_slot(inner, set_views, RING_SLOT, if view.is_null() { ring_srv } else { view });
                s.ring_view = view;
            }
        }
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
        if refresh_from_shadow(&mut hosts, inner, shadow, filled, Some(t)) { return; }
    }
    refresh(inner);
}

/// Uploads the constants that the coming draw reads. Call it right before every draw.
pub(super) unsafe fn refresh(inner: *mut c_void) {
    if !active() { return; }
    for getter in PC_STAGES {
        let Some(bound_ring) = bound(inner, getter, RING_SLOT) else { continue };
        let table = bound(inner, getter, TABLE_SLOT);
        let mut hosts = HOSTS.lock().unwrap();
        let find = |hosts: &[Host], res| hosts.iter().position(|h| h.owns(res) && !h.eager);
        let Some(ring) = find(&hosts, bound_ring) else { continue };
        // `refresh_from_shadow` has filled a buffer that is bound.
        if hosts[ring].res.as_ptr() as usize != bound_ring { continue; }
        let found = table.and_then(|t| find(&hosts, t));
        // `pick_tables` has filled a buffer that is bound.
        let filled = found.is_some_and(|t| Some(hosts[t].res.as_ptr() as usize) != table);
        refresh_pair(&mut hosts, inner, ring, found, filled, false);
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

/// Decodes the vertex stage's guest constant registers directly from guest memory without
/// updating `Host::data` or uploading to the host. `None` if not followed or not sure.
pub(super) unsafe fn peek_vertex_registers(this: *mut c_void, inner: *mut c_void) -> Option<(Vec<[u32; 4]>, u64)> {
    if !active() { return None; }
    let t = tables(this)?;
    if (t.remapped | t.ring_remapped) & 1 != 0 { return None; }
    let shadow = &*(*(this as *const D3D11ContextXV2Obj)).srv_shadow;
    let _no_suspend = enter_no_suspend();
    let mut hosts = HOSTS.lock().unwrap();
    written(|w| w.look(&mut hosts));
    peek_registers_in(&mut hosts, inner, shadow, t)
}

unsafe fn peek_registers_in(
    hosts: &mut [Host], inner: *mut c_void, shadow: &[[RetainedPc; 128]; 6], t: &Tables,
) -> Option<(Vec<[u32; 4]>, u64)> {
    let ctx = inner as usize;
    let (table_srv, ring_srv) = (shadow[0][TABLE_SLOT as usize].as_ptr(), shadow[0][RING_SLOT as usize].as_ptr());
    if table_srv.is_null() || ring_srv.is_null() { return None; }
    let ti = hosts.iter().position(|h| h.srv.as_ptr() == table_srv && !h.ring && !h.eager)?;
    let ri = hosts.iter().position(|h| h.srv.as_ptr() == ring_srv && h.ring && !h.eager)?;
    let (table, ring) = (&hosts[ti], &hosts[ri]);
    if (table.buffer.filled_by != 0 && table.buffer.filled_by != ctx)
        || (ring.buffer.filled_by != 0 && ring.buffer.filled_by != ctx)
    {
        return None;
    }
    let active = t.geometry | !GEOMETRY;
    let geom = |slot: u32, srv| (1..4).any(|g| t.geometry & (1 << g) != 0 && shadow[g][slot as usize].as_ptr() == srv);
    let table_buf = t.remapped & active == 0 && !geom(TABLE_SLOT, table_srv)
        && !t.stages[0].shader.as_ptr().is_null() && table.endian == 0 && !table.buffer.failed && table.buffer.host.is_some();
    let ring_buf = (t.remapped | t.ring_remapped) & active == 0
        && shadow[STAGES[1].0][RING_SLOT as usize].as_ptr() != ring_srv
        && !geom(RING_SLOT, ring_srv) && !ring.buffer.failed && ring.buffer.host.is_some();
    let sure = (table_buf || (table.buffer.filled_by == 0 && table.plain && !table.foreign))
        && (ring_buf || (ring.buffer.filled_by == 0 && ring.plain && !ring.foreign));
    if !sure || table.endian != 0 || table.len < ENTRIES * 2 { return None; }

    let mut table_bytes = [0u8; ENTRIES * 2];
    memexport::before_cpu_read(table.va, table.len);
    if !read_guest(table.va, &mut table_bytes) { return None; }
    let mut order: [(usize, usize); ENTRIES] = std::array::from_fn(|i| {
        (u16::from_le_bytes([table_bytes[i * 2], table_bytes[i * 2 + 1]]) as usize, i)
    });
    order.sort_unstable_by_key(|&(b, _)| b);

    memexport::before_cpu_read(ring.va, ring.len);
    let (mut out, mut known) = (vec![[0u32; 4]; ENTRIES * 4], 0u64);
    let (mut prev_b, mut prev_ok, mut prev_regs) = (usize::MAX, false, [[0u32; 4]; 4]);
    for (b, i) in order {
        if b != prev_b {
            prev_b = b;
            let mut block = [0u8; BLOCK];
            prev_ok = if b * BLOCK >= ring.data.len() {
                true
            } else if (b + 1) * BLOCK <= ring.len && read_guest(ring.va.wrapping_add(b * BLOCK), &mut block) {
                apply_gcn_endian_swap(&mut block, ring.endian);
                true
            } else {
                if let Some(s) = ring.data.get(b * BLOCK..(b + 1) * BLOCK) {
                    block.copy_from_slice(s);
                    apply_gcn_endian_swap(&mut block, ring.endian);
                }
                false
            };
            prev_regs = std::array::from_fn(|r| {
                std::array::from_fn(|w| u32::from_le_bytes(block[r * 16 + w * 4..r * 16 + w * 4 + 4].try_into().unwrap()))
            });
        }
        known |= u64::from(prev_ok) << i;
        out[i * 4..i * 4 + 4].copy_from_slice(&prev_regs);
    }
    let now = hosts.iter().map(|h| h.used).max().unwrap_or(0) + 1;
    (hosts[ti].used, hosts[ri].used) = (now, now);
    Some((out, known))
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
    // Blocks that no draw has needed since a discard hold garbage in the ring's dynamic buffer.
    let there = |b: usize| ring.buffer.filled_by == 0 || ring.buffer.written.get(b) == Some(&true);
    let mut known = 0u64;
    for (i, b) in entries(&table.data).enumerate() {
        // A block behind the end of the buffer reads zeros.
        let block_known = b * BLOCK >= ring.data.len() || ring.known[b] && there(b) && (b + 1) * BLOCK <= ring.len;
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
    /// Bytes of the ring in these tests.
    const RING: usize = 4 * BLOCK;
    /// Stands for a `Map` that keeps the content, where 14 is one that discards it.
    const APPEND: usize = 1014;

    /// What is known if the draw has the title's own buffers bound.
    fn registers(ring: &Host, table: &Host) -> (Vec<[u32; 4]>, u64) {
        let sure = [ring, table].iter().all(|h| h.sure(1, h.res.as_ptr() as usize));
        super::registers(ring, table, sure)
    }

    fn empty_shadow() -> Shadow {
        std::array::from_fn(|_| std::array::from_fn(|_| RetainedPc(ptr::null_mut())))
    }

    /// Object of the host. A view has the resource `res`. Only the device uses the rest: buffer
    /// and view for the table and for the ring, and whether it can append.
    #[repr(C)]
    struct HostObj {
        vtbl: *const [usize; 128], dev: *mut c_void, res: *mut c_void, made: [*mut c_void; 4], appends: bool,
    }

    /// Context of the host. A call is its slot and the object it got.
    #[repr(C)]
    struct HostCtx {
        vtbl: *const [usize; 128], calls: Vec<(usize, *mut c_void)>, buffer: Table, texture: Table, map_hr: HRESULT,
        /// The title's buffer and view of the ring, the dynamic buffer and its view.
        ring_objs: [*mut c_void; 4],
        ring_title: [u8; RING],
        ring_buffer: [u8; RING],
        /// View at the ring's slot of the vertex and the pixel stage.
        ring_bound: [*mut c_void; 2],
    }

    unsafe extern "system" fn host_count(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn host_get_device(this: *mut c_void, out: *mut *mut c_void) { *out = (*this.cast::<HostObj>()).dev; }
    unsafe extern "system" fn host_get_resource(this: *mut c_void, out: *mut *mut c_void) { *out = (*this.cast::<HostObj>()).res; }
    unsafe extern "system" fn host_feature(this: *mut c_void, _: i32, out: *mut c_void, _: u32) -> HRESULT {
        let options = &mut *out.cast::<D3D11_FEATURE_DATA_D3D11_OPTIONS>();
        options.MapNoOverwriteOnDynamicBufferSRV = (*this.cast::<HostObj>()).appends.into();
        S_OK
    }
    thread_local! { static DESCS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
    unsafe extern "system" fn host_texture_desc(_: *mut c_void, out: *mut D3D11_TEXTURE1D_DESC) {
        DESCS.set(DESCS.get() + 1);
        (*out).Width = ENTRIES as u32;
        (*out).Usage = D3D11_USAGE_DEFAULT;
    }
    unsafe extern "system" fn host_create_buffer(
        this: *mut c_void, desc: *const D3D11_BUFFER_DESC, _: *const c_void, out: *mut *mut c_void,
    ) -> HRESULT {
        let desc = &*desc;
        let ring = desc.StructureByteStride != 0;
        let expected = if ring { (RING as u32, 0x40, 16) } else { (128, 0, 0) };
        assert_eq!((desc.ByteWidth, desc.MiscFlags, desc.StructureByteStride), expected);
        assert_eq!(desc.Usage, D3D11_USAGE_DYNAMIC);
        *out = (*this.cast::<HostObj>()).made[if ring { 2 } else { 0 }];
        S_OK
    }
    unsafe extern "system" fn host_create_view(
        this: *mut c_void, res: *mut c_void, desc: *const [u32; 6], out: *mut *mut c_void,
    ) -> HRESULT {
        let made = (*this.cast::<HostObj>()).made;
        let ring = res == made[2];
        assert_eq!(*desc, if ring { [0, 1, 0, 16, 0, 0] } else { [57, 1, 0, 64, 0, 0] });
        *out = made[if ring { 3 } else { 1 }];
        S_OK
    }
    unsafe extern "system" fn host_set_shader<const SLOT: usize>(
        this: *mut c_void, pc: *mut c_void, _: *const *mut c_void, _: u32,
    ) {
        (*this.cast::<HostCtx>()).calls.push((SLOT, pc));
    }
    unsafe extern "system" fn host_set_views<const SLOT: usize>(this: *mut c_void, slot: u32, n: u32, views: *const *mut c_void) {
        let ctx = &mut *this.cast::<HostCtx>();
        let ring = ctx.ring_objs.contains(&*views);
        assert_eq!((slot, n), (if ring { RING_SLOT } else { TABLE_SLOT }, 1));
        if ring { ctx.ring_bound[usize::from(SLOT == 8)] = *views; }
        ctx.calls.push((SLOT, *views));
    }
    unsafe extern "system" fn host_get_views<const STAGE: usize>(this: *mut c_void, slot: u32, _: u32, out: *mut *mut c_void) {
        *out = if slot == RING_SLOT { (*this.cast::<HostCtx>()).ring_bound[STAGE] } else { ptr::null_mut() };
    }
    unsafe extern "system" fn host_map(
        this: *mut c_void, res: *mut c_void, _: u32, kind: u32, _: u32, out: *mut D3D11MappedSubresourceRaw,
    ) -> HRESULT {
        let ctx = &mut *this.cast::<HostCtx>();
        let ring = res == ctx.ring_objs[2];
        let append = ring && kind == D3D11_MAP_WRITE_NO_OVERWRITE.0 as u32;
        assert!(append || kind == D3D11_MAP_WRITE_DISCARD.0 as u32);
        ctx.calls.push((if append { APPEND } else { 14 }, res));
        if ring && !append { ctx.ring_buffer.fill(0xEE); } // garbage
        (*out).p_data = if ring { ctx.ring_buffer.as_mut_ptr() } else { ctx.buffer.as_mut_ptr() };
        ctx.map_hr
    }
    unsafe extern "system" fn host_unmap(_: *mut c_void, _: *mut c_void, _: u32) {}
    unsafe extern "system" fn host_update(
        this: *mut c_void, res: *mut c_void, _: u32, area: *const D3D11BoxRaw, src: *const c_void, _: u32, _: u32,
    ) {
        let ctx = &mut *this.cast::<HostCtx>();
        let (lo, hi) = area.as_ref().map_or((0, ENTRIES), |a| (a.left as usize, a.right as usize));
        if res == ctx.ring_objs[0] {
            ctx.ring_title[lo..hi].copy_from_slice(std::slice::from_raw_parts(src.cast::<u8>(), hi - lo));
        } else {
            ctx.texture[lo * 2..hi * 2].copy_from_slice(std::slice::from_raw_parts(src.cast::<u8>(), (hi - lo) * 2));
        }
        ctx.calls.push((48, res));
    }
    unsafe extern "system" fn host_clear_state(this: *mut c_void) {
        (*this.cast::<HostCtx>()).calls.push((110, ptr::null_mut()));
    }

    /// A host context, a table texture with the title's view of it, the buffer and view that the
    /// device makes for it, and a converted shader. `own` is a view of the title's own.
    /// The last four objects are the same for a ring.
    struct Rig {
        texture: *mut c_void, title: *mut c_void, buffer: *mut c_void, view: *mut c_void,
        plain: *mut c_void, converted: *mut c_void, own: *mut c_void,
        shader: *mut c_void, ctx: *mut HostCtx, inner: *mut c_void, dev: *mut HostObj,
        ring: *mut c_void, ring_title: *mut c_void, ring_buffer: *mut c_void, ring_view: *mut c_void,
    }

    impl Rig {
        unsafe fn take_calls(&self) -> Vec<(usize, *mut c_void)> { std::mem::take(&mut (*self.ctx).calls) }
        unsafe fn in_buffer(&self) -> Table { (*self.ctx).buffer }
        unsafe fn in_texture(&self) -> Table { (*self.ctx).texture }
        /// First byte of a block in the ring's dynamic buffer and in the title's.
        unsafe fn in_ring_buffer(&self, block: usize) -> u8 { (*self.ctx).ring_buffer[block * BLOCK] }
        unsafe fn in_ring_title(&self, block: usize) -> u8 { (*self.ctx).ring_title[block * BLOCK] }

        unsafe fn ring(&self, guest: &[u8]) -> Host {
            Host {
                res: RetainedPc::from_raw(self.ring), srv: RetainedPc::from_raw(self.ring_title), ring: true,
                ..self.table(guest)
            }
        }

        unsafe fn table(&self, guest: &[u8]) -> Host {
            Host {
                res: RetainedPc::from_raw(self.texture), srv: RetainedPc::from_raw(self.title), ring: false, eager: false,
                va: guest.as_ptr() as usize, len: guest.len(), endian: 0, data: vec![0; guest.len()],
                known: vec![false; guest.len().div_ceil(BLOCK)], buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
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
            (obj[3], obj[7], obj[10]) = (host_get_device as usize, host_get_resource as usize, host_texture_desc as usize);
            (dev[1], dev[2]) = (host_count as usize, host_count as usize);
            (dev[3], dev[7], dev[33]) = (host_create_buffer as usize, host_create_view as usize, host_feature as usize);
            (ctx[11], ctx[25]) = (host_set_shader::<11> as usize, host_set_views::<25> as usize);
            (ctx[9], ctx[8]) = (host_set_shader::<9> as usize, host_set_views::<8> as usize);
            (ctx[14], ctx[15], ctx[48]) = (host_map as usize, host_unmap as usize, host_update as usize);
            (ctx[84], ctx[73]) = (host_get_views::<0> as usize, host_get_views::<1> as usize);
            ctx[110] = host_clear_state as usize;
            [obj, dev, ctx]
        });
        let null = ptr::null_mut();
        let mut objs: [HostObj; 11] = std::array::from_fn(|_| HostObj {
            vtbl: obj_vtbl, dev: null, res: null, made: [null; 4], appends: false,
        });
        let base = objs.as_mut_ptr();
        let [texture, title, buffer, view, plain, converted, own, ring, ring_title, ring_buffer, ring_view]: [*mut c_void; 11] =
            std::array::from_fn(|i| base.add(i).cast());
        let mut dev = HostObj {
            vtbl: dev_vtbl, dev: null, res: null, made: [buffer, view, ring_buffer, ring_view], appends: true,
        };
        let dev = ptr::addr_of_mut!(dev);
        (*base).dev = dev.cast();
        (*base.add(7)).dev = dev.cast();
        (*base.add(8)).res = ring;
        (*base.add(10)).res = ring_buffer;
        let mut ctx = HostCtx {
            vtbl: ctx_vtbl, calls: Vec::new(), buffer: [0; ENTRIES * 2], texture: [0; ENTRIES * 2], map_hr: S_OK,
            ring_objs: [ring, ring_title, ring_buffer, ring_view], ring_title: [0; RING], ring_buffer: [0; RING],
            ring_bound: [null; 2],
        };
        let ctx = ptr::addr_of_mut!(ctx);
        let mut wrap: D3D11ChildObj = std::mem::zeroed();
        wrap.vtbl = child_state_vtbl_v2();
        wrap.refs = AtomicU32::new(1);
        wrap.inner = plain;
        wrap.table_shader = RetainedPc(converted);
        let shader = ptr::addr_of_mut!(wrap).cast();
        test(&Rig {
            texture, title, buffer, view, plain, converted, own, shader, ctx, inner: ctx.cast(), dev,
            ring, ring_title, ring_buffer, ring_view,
        });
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
            data: vec![0; guest.len()], known: vec![false; 8], buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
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
            data: Vec::new(), known: Vec::new(), buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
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
    fn finds_each_byte_that_differs_from_guest_memory() {
        let guest: Vec<u8> = (1..=200).collect();
        let va = guest.as_ptr() as usize;
        for offset in 0..16 {
            for len in 0..=guest.len() {
                let mut other = vec![0u8; offset];
                other.extend_from_slice(&guest[..len]);
                assert!(equals_guest(va, &other[offset..]), "{len} {offset}");
                assert!(equals_guest(other.as_ptr() as usize + offset, &guest[..len]), "{len} {offset}");
                for at in offset..offset + len {
                    other[at] ^= 0x80;
                    assert!(!equals_guest(va, &other[offset..]), "{len} {offset} {at}");
                    other[at] ^= 0x80;
                }
            }
        }
        // Longer than a page, by both ways
        let long = vec![5u8; 2 * PAGE + 77];
        let mut other = long.clone();
        assert!(equals_guest(long.as_ptr() as usize, &other) && equals_by_copy(long.as_ptr() as usize, &other));
        *other.last_mut().unwrap() = 6;
        assert!(!equals_guest(long.as_ptr() as usize, &other) && !equals_by_copy(long.as_ptr() as usize, &other));
        assert!(!equals_guest(0x1000, &[0]) && !equals_guest(usize::MAX - 7, &[0; 16]) && equals_guest(0, &[]));
    }

    #[test]
    fn compares_guest_memory_up_to_a_page_that_is_gone() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        let zeros = [0u8; 2 * PAGE];
        let ones = [1u8; 2 * PAGE];
        unsafe {
            let base = VirtualAlloc(ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let second = base + PAGE;
            // Another thread takes the second page away and gives it back.
            std::thread::scope(|s| {
                let other = s.spawn(|| for _ in 0..500 {
                    assert_ne!(VirtualFree(second as *mut c_void, PAGE, MEM_DECOMMIT), 0);
                    assert!(!VirtualAlloc(second as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
                });
                while !other.is_finished() {
                    equals_guest(base, &zeros);
                    assert!(equals_guest(base, &zeros[..PAGE]) && !equals_guest(base, &ones));
                }
            });
            assert!(equals_guest(base, &zeros));
            assert_ne!(VirtualFree(second as *mut c_void, PAGE, MEM_DECOMMIT), 0);
            for len in 1..200 {
                assert!(equals_guest(second - len, &zeros[..len]));
                assert!(!equals_guest(second - len, &zeros[..len + 1]));
            }
            let there = std::thread::spawn(move || (equals_guest(base, &[0; PAGE]), equals_guest(second - 8, &[0; 16])));
            assert_eq!(there.join().unwrap(), (true, false));
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn reads_table_entries() {
        assert_eq!(entries(&[1, 0, 0, 2, 0xff, 0xff]).collect::<Vec<_>>(), [1, 512, 65535]);
    }

    #[test]
    fn tells_which_registers_the_host_holds() {
        let host = |ring, data: Vec<u8>, known| Host {
            res: RetainedPc(ptr::null_mut()), srv: RetainedPc(ptr::null_mut()), ring, eager: false, va: 0,
            len: data.len(), endian: 0, data, known, buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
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
            data: vec![0; guest.len()], known: vec![false; 200], buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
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
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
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
            // A page counts as a whole, whichever of its bytes are in the range.
            assert!(touch_guest(base, PAGE) && touch_guest(base + PAGE - 1, 1) && touch_guest(base + 8, 16));
            assert!(!touch_guest(base, PAGE + 1) && !touch_guest(base + PAGE - 1, 2) && !touch_guest(base + 2 * PAGE - 1, 1));
            assert!(!touch_guest(base, 0) && !touch_guest(0x1000, 1) && !touch_guest(base, usize::MAX));
            assert!(VirtualProtect((base + PAGE) as *const c_void, PAGE, PAGE_READONLY, &mut old) != 0);
            assert!(touch_guest(base, 2 * PAGE) && touch_guest(base + PAGE - 1, 2));
            assert!(VirtualProtect((base + PAGE) as *const c_void, PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old) != 0);
            // Not the end of the title, and the guard stays.
            for _ in 0..3 { assert!(!touch_guest(base, 2 * PAGE) && !read_guest(base + PAGE - 8, &mut out)); }
            assert!(VirtualProtect((base + PAGE) as *const c_void, PAGE, PAGE_READWRITE, &mut old) != 0);
            assert_eq!(old, PAGE_READWRITE | PAGE_GUARD);
            assert!(touch_guest(base, 2 * PAGE));
            assert!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE) != 0);

            let leaves = safe_copy::bounds().unwrap();
            let [start, _end, _fail] = leaves[0];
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

            // Each leaf goes on at its own end.
            (*info.ExceptionRecord).ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            for [start, end, fail] in leaves {
                assert!(start < end && end < fail);
                for at in [start, end - 1] {
                    ctx.Rip = at as u64;
                    assert_eq!((safe_copy::handler(&mut info), ctx.Rip), (-1, fail as u64));
                    assert!(is_guarded_read(at) && !is_guarded_read(fail));
                }
                for at in [start - 1, end, fail] {
                    ctx.Rip = at as u64;
                    assert_eq!((safe_copy::handler(&mut info), ctx.Rip), (0, at as u64));
                }
            }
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
                va, len, endian: 0, data: vec![0; len], known: vec![false; len.div_ceil(BLOCK)], buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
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
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2], None));
            assert!(mctx.calls.len() >= 2);
            mctx.calls.clear();
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2], None));
            assert!(mctx.calls.is_empty());
            ring_mem[2 * BLOCK + 4] = 0xCD;
            assert!(refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2], None));
            assert_eq!(mctx.calls.len(), 1);
            assert_eq!((mctx.calls[0].0, mctx.calls[0].1, mctx.calls[0].2, mctx.calls[0].3[4]), (ptr::addr_of_mut!(r_res) as usize, (2 * BLOCK) as u32, (3 * BLOCK) as u32, 0xCD));
            hosts[0].srv = RetainedPc(ptr::null_mut());
            assert!(!refresh_from_shadow(&mut hosts, ptr::addr_of_mut!(mctx).cast(), &shadow, [false; 2], None));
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
            let ring = Host { data: vec![7; BLOCK], known: vec![true], ..h.ring(&guest[..BLOCK]) };
            let mut hosts = vec![ring, h.table(&guest)];
            let known_in = |hosts: &[Host], inner, table: *mut c_void| {
                registers_in(hosts, inner, h.ring as usize, table as usize).unwrap().1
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
                assert!(!bind(recording, (h.texture, h.title), second.as_ptr() as usize, 0, 0, stage as u32, TABLE_SLOT));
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
    fn asks_the_host_only_once_what_a_followed_buffer_is() {
        unsafe { with_host(|h| {
            let guest = [0u8; ENTRIES * 2];
            let mut rec = DeferredRecorder::new();
            let mut deferred = D3D11ContextXV2Obj::test_context();
            deferred.abi_v2 = 1;
            deferred.recorder = &mut rec;
            let this: *mut c_void = ptr::addr_of_mut!(deferred).cast();
            let bind = |res, elements, stage, slot| {
                DESCS.set(0);
                assert!(!bind(this, (res, h.title), guest.as_ptr() as usize, elements, 0, stage, slot));
                DESCS.get()
            };
            // Another slot, the kind of view that belongs to the other slot, the compute stage
            assert_eq!((bind(h.texture, 0, 0, 3), bind(h.texture, 16, 0, TABLE_SLOT), bind(h.texture, 0, 5, TABLE_SLOT)), (0, 0, 0));
            for texture in [h.texture, h.own] {
                let asked = bind(texture, 0, 0, TABLE_SLOT);
                let _host = RingInUse(texture as usize); // takes it out of the list again
                assert_eq!((asked, bind(texture, 0, 4, TABLE_SLOT)), (1, 0));
            }
            // It is let go, so the address can belong to another texture.
            assert_eq!(bind(h.texture, 0, 0, TABLE_SLOT), 1);
            drop(RingInUse(h.texture as usize));
        }) }
    }

    #[test]
    fn a_ring_ends_where_its_pages_end_and_survives_an_answer_that_is_out_of_date() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
        };
        let _watch = tex_watch::tests::lock();
        seen_pages::forget();
        unsafe { with_host(|h| {
            let base = VirtualAlloc(ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            // Nobody reports this change.
            let protect = |protection| {
                let mut old = 0;
                assert_ne!(VirtualProtect((base + PAGE) as *const c_void, PAGE, protection, &mut old), 0);
            };
            let va = base + PAGE - 2 * BLOCK;
            let write = |byte| ptr::write_bytes(va as *mut u8, byte, RING);
            let mut hosts = Vec::new();
            let bind = |hosts: &mut Vec<Host>, va| bind_in(hosts, h.ring, true, (RING, true), va, 0);

            write(1);
            protect(PAGE_NOACCESS);
            for _ in 0..2 {
                assert!(bind(&mut hosts, va));
                assert_eq!((hosts[0].len, readable_cpu_prefix(va as *const c_void, RING)), (2 * BLOCK, 2 * BLOCK));
            }
            assert_eq!(uploads(&mut hosts[0]), [(0, 2 * BLOCK)]);
            protect(PAGE_READWRITE);
            assert!(bind(&mut hosts, va) && hosts[0].len == RING);
            assert_eq!(uploads(&mut hosts[0]), [(2 * BLOCK, RING)]);

            // The bind may still take all pages for readable. The draws then keep what they can't read.
            write(2);
            protect(PAGE_NOACCESS);
            assert!(bind(&mut hosts, va));
            assert_eq!(uploads(&mut hosts[0]), [(0, 2 * BLOCK)]);
            assert!(hosts[0].data[..2 * BLOCK] == [2; 2 * BLOCK] && hosts[0].data[2 * BLOCK..] == [1; 2 * BLOCK]);
            // Less than a block is there.
            seen_pages::forget();
            assert!(!bind(&mut hosts, base + PAGE - 16) && hosts.is_empty());
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }) }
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

    #[test]
    fn appends_new_blocks_of_the_ring_and_discards_for_used_ones() {
        unsafe { with_host(|h| {
            let mut guest = vec![0u8; RING];
            for b in 0..4 { guest[b * BLOCK] = b as u8 + 1; }
            let mut host = h.ring(&guest);
            let draw = |host: &mut Host, blocks: &[usize]| {
                assert_eq!(host.fill_ring(h.inner, blocks), h.ring_view);
                h.take_calls()
            };
            let (append, discard) = ([(APPEND, h.ring_buffer)], [(14, h.ring_buffer)]);

            assert_eq!(draw(&mut host, &[0, 0]), discard);
            assert_eq!((h.in_ring_buffer(0), h.in_ring_buffer(1)), (1, 0xEE));
            assert!(draw(&mut host, &[0]).is_empty());
            assert_eq!(draw(&mut host, &[1, 2]), append);
            assert_eq!((h.in_ring_buffer(0), h.in_ring_buffer(1), h.in_ring_buffer(2)), (1, 2, 3));

            // An earlier draw reads block 0.
            guest[0] = 9;
            assert_eq!(draw(&mut host, &[0, 3]), discard);
            assert_eq!((h.in_ring_buffer(0), h.in_ring_buffer(1), h.in_ring_buffer(3)), (9, 0xEE, 4));
            // Block 1 is the same as before, but the discard has lost it.
            assert_eq!(draw(&mut host, &[1]), append);
            assert_eq!((h.in_ring_buffer(0), h.in_ring_buffer(1)), (9, 2));
            guest[3 * BLOCK] = 8;
            assert_eq!(draw(&mut host, &[3]), discard);
            assert_eq!(h.in_ring_buffer(3), 8);

            // The title binds the ring with a byte swap.
            host.endian = 2;
            host.known.fill(false);
            assert_eq!(draw(&mut host, &[0]), append);
            assert_eq!(((*h.ctx).ring_buffer[0], (*h.ctx).ring_buffer[3]), (0, 9));
            assert_eq!(draw(&mut host, &[3]), discard);
            assert_eq!((*h.ctx).ring_buffer[3 * BLOCK + 3], 8);
            host.endian = 0;

            // A block that can't be read keeps its last content. One past the ring is ignored.
            host.buffer.filled_by = 0;
            host.len = 2 * BLOCK;
            assert_eq!(draw(&mut host, &[1, 3, 4000]), discard);
            assert_eq!((h.in_ring_buffer(1), h.in_ring_buffer(3)), (2, 8));

            // A lost device ends the use of the buffer for good.
            guest[BLOCK] = 5;
            (*h.ctx).map_hr = -1;
            assert!(host.fill_ring(h.inner, &[1]).is_null());
            assert_eq!(h.take_calls(), discard);
            host.refresh(h.inner, [1].into_iter());
            assert_eq!(h.take_calls(), [(48, h.ring)]);
            assert_eq!(h.in_ring_title(1), 5);
            assert!(host.fill_ring(h.inner, &[1]).is_null() && h.take_calls().is_empty());

            // So does a driver that can't append.
            (*h.dev).appends = false;
            let mut host = h.ring(&guest);
            assert!(host.fill_ring(h.inner, &[1]).is_null() && host.buffer.failed && h.take_calls().is_empty());
        }) }
    }

    #[test]
    fn tells_which_registers_the_buffer_of_the_ring_holds() {
        unsafe { with_host(|h| {
            let (mut table, mut guest) = (vec![0u8; ENTRIES * 2], vec![0u8; RING]);
            for b in 0..4 { guest[b * BLOCK] = b as u8 + 1; }
            for (i, b) in [0, 1, 2, 9].into_iter().enumerate() { table[2 * i] = b; } // 9 is behind the end
            let mut hosts = vec![h.ring(&guest), h.table(&table)];
            let known_in = |hosts: &[Host], inner, ring: *mut c_void| {
                registers_in(hosts, inner, ring as usize, h.texture as usize).unwrap().1 & 0xF
            };
            let known = |hosts: &[Host], ring| known_in(hosts, h.inner, ring);
            hosts[1].refresh(h.inner, 0..2);
            let mut w = Written::default();
            w.follow(&hosts, h.ring as usize);

            hosts[0].fill_ring(h.inner, &[0]);
            assert_eq!((known(&hosts, h.ring_buffer), known(&hosts, h.ring)), (0b1001, 0));
            assert_eq!(known_in(&hosts, h.own, h.ring_buffer), 0); // another context
            hosts[0].fill_ring(h.inner, &[1, 2]);
            assert_eq!(known(&hosts, h.ring_buffer), 0b1111);
            // The discard loses the blocks that this draw doesn't need.
            guest[0] = 9;
            hosts[0].fill_ring(h.inner, &[0, 1]);
            assert_eq!((known(&hosts, h.ring_buffer), h.in_ring_buffer(2)), (0b1011, 0xEE));
            hosts[0].fill_ring(h.inner, &[2]);
            assert_eq!((known(&hosts, h.ring_buffer), h.in_ring_buffer(2)), (0b1111, 3));
            // Of a block that is cut off, the rest comes from nowhere.
            hosts[0].len = 2 * BLOCK + 16;
            guest[2 * BLOCK] = 7;
            hosts[0].fill_ring(h.inner, &[0, 1, 2]);
            assert_eq!((known(&hosts, h.ring_buffer), h.in_ring_buffer(2)), (0b1011, 7));
            hosts[0].len = RING;

            // Something else writes the title's buffer. Draws don't read that now.
            w.note(h.ring as usize);
            w.look(&mut hosts);
            hosts[0].fill_ring(h.inner, &[0, 1, 2]);
            assert_eq!((known(&hosts, h.ring_buffer), known(&hosts, h.ring)), (0b1111, 0));
            // It gets everything again before they do, but only a bind ends the doubt.
            h.take_calls();
            hosts[0].refresh(h.inner, [0, 1, 2].into_iter());
            assert_eq!(h.take_calls(), [(48, h.ring)]);
            assert_eq!((h.in_ring_title(0), h.in_ring_title(2)), (9, 7));
            assert_eq!((known(&hosts, h.ring_buffer), known(&hosts, h.ring)), (0, 0));
            assert!(bind_in(&mut hosts, h.ring, true, (RING, true), guest.as_ptr() as usize, 0));
            assert_eq!(known(&hosts, h.ring), 0b1000);
            hosts[0].refresh(h.inner, [0, 1, 2].into_iter());
            assert_eq!((h.take_calls(), known(&hosts, h.ring)), (vec![(48, h.ring)], 0b1111));
        }) }
    }

    #[test]
    fn binds_the_buffer_of_the_ring_only_if_one_stage_reads_it() {
        for (i, (stage, _, set_views)) in STAGES.into_iter().enumerate() {
            unsafe { with_host(|h| {
                let (mut table, mut guest) = (vec![0u8; ENTRIES * 2], vec![0u8; RING]);
                for b in 0..4 { guest[b * BLOCK] = b as u8 + 1; }
                table[0] = 1; // blocks 1 and 0
                let _table = RingInUse::new(h.table(&table));
                let _ring = RingInUse::new(h.ring(&guest));
                let mut shadow = empty_shadow();
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                shadow[stage][65] = RetainedPc::from_raw(h.ring_title);
                shadow[3][65] = RetainedPc::from_raw(h.ring_title);
                let mut ctx = h.immediate(&mut shadow);
                let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
                let draw = || {
                    refresh_ctx(this, h.inner);
                    h.take_calls()
                };
                let enter = [(14, h.ring_buffer), (set_views, h.ring_view)];
                let leave = [(48, h.ring), (set_views, h.ring_title)];

                assert_eq!(draw(), [(48, h.texture), (14, h.ring_buffer), (set_views, h.ring_view)]);
                assert_eq!((h.in_ring_buffer(0), h.in_ring_buffer(1), h.in_ring_title(1)), (1, 2, 0));
                assert!(draw().is_empty());
                table[2] = 2;
                assert_eq!(draw(), [(48, h.texture), (APPEND, h.ring_buffer)]);
                assert!(keeps_buffer(this, set_views, RING_SLOT, h.ring_title));
                assert!(!keeps_buffer(this, set_views, RING_SLOT, h.own));

                // A geometry shader reads the ring too.
                tables(this).unwrap().geometry = 1 << 3;
                assert_eq!(draw(), leave);
                assert_eq!((h.in_ring_title(0), h.in_ring_title(1), h.in_ring_title(2)), (1, 2, 3));
                tables(this).unwrap().geometry = 0;
                assert_eq!(draw(), enter);

                // A remapped view stays until the title binds one.
                note_remap(this, stage, 65, 1, false);
                assert_eq!(draw(), [(48, h.ring)]);
                note_views(this, stage, 65, 1);
                assert_eq!(draw(), enter);

                // A dispatch gets the title's buffer up to date.
                guest[BLOCK] = 7;
                assert_eq!(draw(), [(14, h.ring_buffer)]);
                note_remap(this, 5, 64, 2, true);
                assert_eq!(h.take_calls(), [(48, h.ring)]);
                assert_eq!(h.in_ring_title(1), 7);
                note_views(this, 5, 64, 2);
                assert_eq!(draw(), [(14, h.ring_buffer)]);

                // An unknown view in the other stage doesn't upload this ring again.
                let other = STAGES[1 - i].0;
                (*ctx.srv_shadow)[other][65] = RetainedPc::from_raw(h.own);
                guest[0] = 9;
                assert_eq!(draw(), [(14, h.ring_buffer)]);
                assert!(draw().is_empty());

                // Both stages read the ring.
                (*ctx.srv_shadow)[other][65] = RetainedPc::from_raw(h.ring_title);
                let calls = draw();
                assert!(calls.contains(&(set_views, h.ring_title)) && calls.iter().all(|c| c.0 != 14 && c.0 != APPEND));
                assert_eq!(h.in_ring_title(0), 9);
                (*ctx.srv_shadow)[other][65] = RetainedPc(ptr::null_mut());
                assert_eq!(draw(), enter);

                // A command list takes the ring over.
                HOSTS.lock().unwrap().iter_mut().find(|r| r.res.as_ptr() == h.ring).unwrap().eager = true;
                assert_eq!(draw(), leave);
            }) }
        }
    }

    #[test]
    fn a_command_list_gets_the_constants_that_no_draw_has_used() {
        for (stage, set, set_views) in STAGES {
            unsafe { with_host(|h| {
                let (mut table, mut guest) = (vec![0u8; ENTRIES * 2], vec![0u8; RING]);
                for b in 0..4 { guest[b * BLOCK] = b as u8 + 1; }
                table[0] = 1; // blocks 1 and 0
                let _table = RingInUse::new(h.table(&table));
                let _ring = RingInUse::new(h.ring(&guest));
                let mut shadow = empty_shadow();
                shadow[stage][64] = RetainedPc::from_raw(h.title);
                shadow[stage][65] = RetainedPc::from_raw(h.ring_title);
                let mut ctx = h.immediate(&mut shadow);
                let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();

                // No draw at all.
                set_shader(this, h.inner, set, h.shader);
                leave_buffers(this, h.inner);
                assert_eq!(h.take_calls(), [(set, h.converted), (set, h.plain), (48, h.texture), (48, h.ring)]);
                assert_eq!((h.in_ring_title(0), h.in_ring_title(1)), (1, 2));

                refresh_ctx(this, h.inner);
                assert_eq!(h.take_calls(), [(14, h.ring_buffer), (set_views, h.ring_view)]);
                // The title changes a used block, and the table names a new one.
                guest[0] = 9;
                table[2] = 3;
                leave_buffers(this, h.inner);
                assert_eq!(h.take_calls(), [(48, h.ring), (set_views, h.ring_title), (48, h.texture), (48, h.ring)]);
                assert_eq!((h.in_ring_title(0), h.in_ring_title(1), h.in_ring_title(3)), (9, 2, 4));
                assert_eq!(table, h.in_texture());
            }) }
        }
    }

    #[test]
    fn earlier_draws_keep_their_constants_on_warp() {
        use crate::gpu::recomp::runner::skip_test;
        use windows::Win32::Graphics::Direct3D::D3D_SRV_DIMENSION_BUFFER;
        use windows::Win32::Graphics::Direct3D11::{
            ID3D11Buffer, ID3D11ComputeShader, ID3D11ShaderResourceView, ID3D11UnorderedAccessView,
            D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS, D3D11_BUFFER_UAV,
            D3D11_CPU_ACCESS_READ, D3D11_MAP_READ, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS,
            D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_UAV_DIMENSION_BUFFER,
            D3D11_UNORDERED_ACCESS_VIEW_DESC,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN};
        const DRAWS: u32 = 28;
        const SIZE: usize = 8 * BLOCK;
        // Each dispatch writes a register of its own block and one of block 7.
        const CS: &str = "cbuffer P : register(b0) { uint i, o, p0, p1; };
            StructuredBuffer<uint4> r : register(t65);
            RWByteAddressBuffer u : register(u0);
            [numthreads(1, 1, 1)] void main() { u.Store(o, r[i].x); u.Store(o + 4, r[28].x); }";
        unsafe {
            let (mut dev, mut ctx) = (None::<ID3D11Device>, None::<ID3D11DeviceContext>);
            if D3D11CreateDevice(
                None, D3D_DRIVER_TYPE_WARP, Default::default(), D3D11_CREATE_DEVICE_FLAG(0),
                None, D3D11_SDK_VERSION, Some(&mut dev), None, Some(&mut ctx),
            ).is_err() {
                return skip_test("D3D11 WARP unavailable");
            }
            let (dev, ctx) = (dev.unwrap(), ctx.unwrap());
            if !can_append(dev.as_raw()) { return skip_test("WARP can't append to a dynamic buffer"); }
            let Some(code) = crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic(CS, "cs_5_0") else {
                return skip_test("FXC unavailable");
            };
            let mut shader = None::<ID3D11ComputeShader>;
            dev.CreateComputeShader(&code, None, Some(&mut shader)).unwrap();
            let buffer = |desc: D3D11_BUFFER_DESC| {
                let mut out = None::<ID3D11Buffer>;
                dev.CreateBuffer(&desc, None, Some(&mut out)).unwrap();
                out.unwrap()
            };
            let ring = buffer(D3D11_BUFFER_DESC {
                ByteWidth: SIZE as u32,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
                StructureByteStride: 16,
                ..Default::default()
            });
            let params = buffer(D3D11_BUFFER_DESC {
                ByteWidth: 16, BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32, ..Default::default()
            });
            let output = buffer(D3D11_BUFFER_DESC {
                ByteWidth: DRAWS * 8,
                BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
                MiscFlags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS.0 as u32,
                ..Default::default()
            });
            let staging = buffer(D3D11_BUFFER_DESC {
                ByteWidth: DRAWS * 8,
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            });
            let mut desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN, ViewDimension: D3D_SRV_DIMENSION_BUFFER, ..Default::default()
            };
            desc.Anonymous.Buffer.Anonymous2.NumElements = (SIZE / 16) as u32;
            let mut title = None::<ID3D11ShaderResourceView>;
            dev.CreateShaderResourceView(&ring, Some(&desc), Some(&mut title)).unwrap();
            let mut desc = D3D11_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS, ViewDimension: D3D11_UAV_DIMENSION_BUFFER, ..Default::default()
            };
            desc.Anonymous.Buffer = D3D11_BUFFER_UAV { FirstElement: 0, NumElements: DRAWS * 2, Flags: 1 /* RAW */ };
            let mut uav = None::<ID3D11UnorderedAccessView>;
            dev.CreateUnorderedAccessView(&output, Some(&desc), Some(&mut uav)).unwrap();

            let mut guest = vec![0u8; SIZE];
            guest[7 * BLOCK..7 * BLOCK + 4].copy_from_slice(&0xCAFE_0007u32.to_le_bytes());
            let mut host = Host {
                res: RetainedPc::from_raw(ring.as_raw()), srv: RetainedPc::from_raw(title.unwrap().as_raw()),
                ring: true, eager: false, va: guest.as_ptr() as usize, len: SIZE, endian: 0, data: vec![0; SIZE],
                known: vec![false; 8], buffer: DynamicBuffer::default(), foreign: false, plain: true, used: 0, desc: None,
            };
            ctx.CSSetShader(&shader.unwrap(), None);
            ctx.CSSetConstantBuffers(0, Some(&[Some(params.clone())]));
            ctx.CSSetUnorderedAccessViews(0, 1, Some(&uav), None);
            for d in 0..DRAWS {
                let b = d as usize % 7;
                guest[b * BLOCK..b * BLOCK + 4].copy_from_slice(&(0x1000_0000u32 | d).to_le_bytes());
                let view = host.fill_ring(ctx.as_raw(), &[b, 7]);
                assert!(!view.is_null());
                ctx.CSSetShaderResources(65, Some(&[ID3D11ShaderResourceView::from_raw_borrowed(&view).cloned()]));
                let values = [b as u32 * 4, d * 8, 0, 0];
                ctx.UpdateSubresource(&params, 0, None, values.as_ptr().cast(), 0, 0);
                ctx.Dispatch(1, 1, 1);
            }
            ctx.CopyResource(&staging, &output);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
            let got = std::slice::from_raw_parts(mapped.pData as *const [u32; 2], DRAWS as usize).to_vec();
            ctx.Unmap(&staging, 0);
            for (d, got) in got.into_iter().enumerate() {
                assert_eq!(got, [0x1000_0000 | d as u32, 0xCAFE_0007], "draw {d}");
            }
        }
    }

    fn with_late_rig(f: impl FnOnce(&Rig, *mut c_void, &mut [u8], &mut [u8])) {
        unsafe { with_host(|h| unsafe {
            let (mut table, mut guest) = (vec![0u8; ENTRIES * 2], vec![0u8; RING]);
            table[0] = 1;
            for b in 0..4 { guest[b * BLOCK] = b as u8 + 1; }
            let _t = RingInUse::new(h.table(&table));
            let _r = RingInUse::new(h.ring(&guest));
            let mut shadow = empty_shadow();
            (shadow[0][64], shadow[0][65]) = (RetainedPc::from_raw(h.title), RetainedPc::from_raw(h.ring_title));
            let mut ctx = h.immediate(&mut shadow);
            let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
            set_shader(this, h.inner, 11, h.shader);
            f(h, this, &mut table, &mut guest);
        }) }
    }

    #[test]
    fn late_constants_skip_maps_and_next_draw_uploads_put_off_blocks() {
        with_late_rig(|h, this, table, guest| unsafe {
            refresh_ctx(this, h.inner);
            h.take_calls();
            // Left-out draw: new table entry and ring block 2 produce zero host calls.
            (table[2], guest[2 * BLOCK]) = (2, 3);
            let (regs, known) = peek_vertex_registers(this, h.inner).unwrap();
            assert_eq!((known, regs[4][0] as u8, h.take_calls()), (!0, 3, vec![]));
            assert_eq!((h.in_buffer()[2], h.in_ring_buffer(2)), (0, 0xEE));
            // Next running draw uploads the put-off table and appends block 2.
            refresh_ctx(this, h.inner);
            assert_eq!(h.take_calls(), [(14, h.buffer), (APPEND, h.ring_buffer)]);
            assert_eq!((h.in_buffer().as_slice(), h.in_ring_buffer(2)), (&table[..], 3));
            // Modify written block 1; subset draw leaves block 1 untouched, later draw discards.
            guest[BLOCK] = 9;
            assert_eq!((peek_vertex_registers(this, h.inner).unwrap().0[0][0] as u8, h.take_calls()), (9, vec![]));
            (table[0], table[2]) = (0, 0);
            refresh_ctx(this, h.inner);
            assert_eq!(h.take_calls(), [(14, h.buffer)]);
            table[0] = 1;
            refresh_ctx(this, h.inner);
            assert_eq!(h.take_calls(), [(14, h.buffer), (14, h.ring_buffer)]);
            assert_eq!(h.in_ring_buffer(1), 9);
            // Put-off change followed by a command list reaches the title buffer.
            guest[0] = 7;
            assert_eq!((peek_vertex_registers(this, h.inner).unwrap().0[4][0] as u8, h.take_calls()), (7, vec![]));
            leave_buffers(this, h.inner);
            assert_eq!(h.in_ring_title(0), 7);
        });
    }

    #[test]
    fn late_constants_handle_shared_ring_short_bind_foreign_write_and_call_order() {
        with_late_rig(|h, this, _table, guest| unsafe {
            written(|w| w.follow(&HOSTS.lock().unwrap(), h.ring as usize));
            refresh_ctx(this, h.inner);
            h.take_calls();
            let shadow = (*this.cast::<D3D11ContextXV2Obj>()).srv_shadow;
            // Shared ring: dynamic -> title on next running draw, then skip while shared.
            guest[BLOCK] = 6;
            assert!(peek_vertex_registers(this, h.inner).is_some() && h.take_calls().is_empty());
            (*shadow)[4][65] = RetainedPc::from_raw(h.ring_title);
            assert!(peek_vertex_registers(this, h.inner).is_none());
            refresh_ctx(this, h.inner);
            let calls = h.take_calls();
            assert!(calls.contains(&(48, h.ring)) && calls.contains(&(25, h.ring_title)));
            assert_eq!(h.in_ring_title(1), 6);
            guest[BLOCK] = 8;
            assert_eq!((peek_vertex_registers(this, h.inner).unwrap().0[0][0] as u8, h.take_calls()), (8, vec![]));
            refresh_ctx(this, h.inner);
            assert_eq!(h.in_ring_title(1), 8);
            h.take_calls();
            // Foreign write while shared: peek refuses to skip, next draw uploads.
            guest[0] = 5;
            assert!(peek_vertex_registers(this, h.inner).is_some() && h.take_calls().is_empty());
            overwritten(h.ring as usize);
            assert!(peek_vertex_registers(this, h.inner).is_none());
            refresh_ctx(this, h.inner);
            assert_eq!(h.in_ring_title(0), 5);
            // Short/resized bind removes host: peek refuses, next draw restores title view.
            assert!(bind_in(&mut HOSTS.lock().unwrap(), h.ring, true, (RING, true), guest.as_ptr() as usize, 0));
            (*shadow)[4][65] = RetainedPc(ptr::null_mut());
            refresh_ctx(this, h.inner);
            h.take_calls();
            guest[0] = 4;
            assert!(peek_vertex_registers(this, h.inner).is_some() && h.take_calls().is_empty());
            assert!(!bind_in(&mut HOSTS.lock().unwrap(), h.ring, true, (2 * BLOCK, true), guest.as_ptr() as usize, 0));
            assert!(peek_vertex_registers(this, h.inner).is_none());
            refresh_ctx(this, h.inner);
            assert_eq!((h.take_calls(), h.in_ring_title(0)), (vec![(25, h.ring_title)], 5));
        });
        // Exact call order for running draws stays identical with or without peek.
        let run = |with_peek: bool| {
            let mut log = Vec::new();
            with_late_rig(|h, this, table, guest| unsafe {
                for step in 0..3 {
                    if step == 1 { (table[2], guest[2 * BLOCK]) = (2, 3); }
                    if step == 2 { guest[0] = 9; }
                    if with_peek { let _ = peek_vertex_registers(this, h.inner); }
                    refresh_ctx(this, h.inner);
                    log.push(h.take_calls().into_iter().map(|(s, _)| s).collect::<Vec<_>>());
                }
            });
            log
        };
        assert_eq!(run(true), run(false));
    }

    fn make_table(ids: &[u16]) -> Vec<u8> {
        let mut t = vec![0u8; ENTRIES * 2];
        for (i, &id) in ids.iter().take(ENTRIES).enumerate() {
            t[i * 2..i * 2 + 2].copy_from_slice(&id.to_le_bytes());
        }
        t
    }

    #[test]
    fn lazy_sort_fill_ring_matches_sorted_baseline_for_shuffled_repeats_oob_and_partial_tail() {
        let run = |ids_seq: &[Vec<u16>], sorted: bool, tail_len: usize, mutate_step: Option<(usize, usize, u8)>| {
            let mut snap = Vec::new();
            unsafe { with_host(|h| {
                let mut guest: Vec<u8> = (0..tail_len).map(|i| (i as u8).wrapping_mul(37).wrapping_add(5)).collect();
                let mut ring = h.ring(&guest);
                ring.data = vec![0u8; RING];
                ring.known = vec![false; RING.div_ceil(BLOCK)];
                let tbl = h.table(&vec![0u8; ENTRIES * 2]);
                let mut hosts = vec![ring, tbl];
                for (step, ids) in ids_seq.iter().enumerate() {
                    if let Some((ms, off, val)) = mutate_step {
                        if step == ms { guest[off] = val; }
                    }
                    let mut raw_ids = ids.clone();
                    if sorted { raw_ids.sort_unstable(); }
                    hosts[1].data = make_table(&raw_ids);
                    let view = if sorted {
                        let mut blocks = [0usize; ENTRIES];
                        let mut n = 0usize;
                        for b in entries(&hosts[1].data) { if n < ENTRIES { blocks[n] = b; n += 1; } }
                        blocks[..n].sort_unstable();
                        hosts[0].fill_ring(h.inner, &blocks[..n])
                    } else {
                        refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true)
                    };
                    assert_eq!(view, h.ring_view);
                    snap.push((
                        h.take_calls(),
                        (*h.ctx).ring_buffer.to_vec(),
                        hosts[0].data.clone(),
                        hosts[0].known.clone(),
                        hosts[0].buffer.written.clone(),
                    ));
                }
            }) }
            snap
        };

        // Descending, repeated [2,0,2,1,0,3,1], out-of-range IDs, initial DISCARD, unchanged, NO_OVERWRITE, and DISCARD on write.
        let desc = [3, 2, 1, 0];
        let reps = [2, 0, 2, 1, 0, 3, 1];
        let oob = [99, 65535, 4, 2, 99, 0, 3];
        let subset = [2, 0];
        let superset = [3, 2, 1, 0];
        let cases = [
            (vec![desc.to_vec(), desc.to_vec()], RING, None),
            (vec![reps.to_vec(), reps.to_vec()], RING, Some((1, BLOCK + 7, 0xA5))),
            (vec![oob.to_vec(), oob.to_vec()], RING, None),
            (vec![subset.to_vec(), superset.to_vec()], RING, None),
            (vec![reps.to_vec(), oob.to_vec()], 3 * BLOCK + 17, Some((1, 3 * BLOCK + 5, 0x5A))),
        ];
        for (seq, tail_len, mut_step) in cases {
            let got = run(&seq, false, tail_len, mut_step);
            let want = run(&seq, true, tail_len, mut_step);
            assert_eq!(got, want, "tail_len={tail_len} mut={mut_step:?}");
        }
    }

    #[test]
    fn lazy_sort_fallback_paths_always_sort_ascending_for_host_update() {
        // [3, 0, 3, 99] would underflow `lo - r.1` in `Host::update` if passed unsorted.
        let ids = [3u16, 0, 3, 99, 2, 0, 3];
        let guest: Vec<u8> = (0..RING).map(|i| (i as u8).wrapping_add(11)).collect();
        let expect_blocks = |h: &Rig| unsafe {
            for b in [0usize, 2, 3] { assert_eq!(h.in_ring_title(b), guest[b * BLOCK], "block {b}"); }
        };

        // (a) append == false
        unsafe { with_host(|h| {
            let mut tbl = h.table(&vec![0u8; ENTRIES * 2]);
            tbl.data = make_table(&ids);
            let mut hosts = vec![h.ring(&guest), tbl];
            assert!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, false).is_null());
            assert_eq!(h.take_calls(), [(48, h.ring), (48, h.ring)]);
            expect_blocks(h);
        }) }

        // (b) append == true, dynamic buffer unavailable (`appends = false`)
        unsafe { with_host(|h| {
            (*h.dev).appends = false;
            let mut tbl = h.table(&vec![0u8; ENTRIES * 2]);
            tbl.data = make_table(&ids);
            let mut hosts = vec![h.ring(&guest), tbl];
            assert!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true).is_null());
            assert!(hosts[0].buffer.failed);
            assert_eq!(h.take_calls(), [(48, h.ring), (48, h.ring)]);
            expect_blocks(h);
        }) }

        // (c) append == true, Map fails mid-draw (`map_hr = -1`), and next draw stays on fallback
        unsafe { with_host(|h| {
            (*h.ctx).map_hr = -1;
            let mut guest2 = guest.clone();
            let mut tbl = h.table(&vec![0u8; ENTRIES * 2]);
            tbl.data = make_table(&ids);
            let mut hosts = vec![h.ring(&guest2), tbl];
            assert!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true).is_null());
            assert!(hosts[0].buffer.failed);
            assert_eq!(h.take_calls(), [(14, h.ring_buffer), (48, h.ring), (48, h.ring)]);
            expect_blocks(h);
            guest2[2 * BLOCK] = 0x7E;
            assert!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true).is_null());
            assert_eq!(h.take_calls(), [(48, h.ring)]);
            assert_eq!(h.in_ring_title(2), 0x7E);
        }) }

        // (d) table == None (`0..count`)
        unsafe { with_host(|h| {
            let mut hosts = vec![h.ring(&guest)];
            assert!(refresh_pair(&mut hosts, h.inner, 0, None, true, true).is_null());
            assert_eq!(h.take_calls(), [(48, h.ring)]);
            for b in 0..4 { assert_eq!(h.in_ring_title(b), guest[b * BLOCK], "block {b}"); }
        }) }
    }

    #[test]
    fn lazy_sort_handles_endian_swap_and_context_switch() {
        let ids = [3u16, 1, 0, 2];
        let guest: Vec<u8> = (0..RING).map(|i| (i as u8).wrapping_mul(13).wrapping_add(3)).collect();
        let run = |sorted: bool| {
            let mut out = None;
            unsafe { with_host(|h| {
                let mut ring = h.ring(&guest);
                ring.endian = 2;
                let mut tbl = h.table(&vec![0u8; ENTRIES * 2]);
                let mut raw_ids = ids.to_vec();
                if sorted { raw_ids.sort_unstable(); }
                tbl.data = make_table(&raw_ids);
                let mut hosts = vec![ring, tbl];
                let view = if sorted {
                    let mut blocks = [0usize; ENTRIES];
                    let mut n = 0usize;
                    for b in entries(&hosts[1].data) { if n < ENTRIES { blocks[n] = b; n += 1; } }
                    blocks[..n].sort_unstable();
                    hosts[0].fill_ring(h.inner, &blocks[..n])
                } else {
                    refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true)
                };
                assert_eq!(view, h.ring_view);
                out = Some((h.take_calls(), (*h.ctx).ring_buffer.to_vec(), hosts[0].known.clone(), hosts[0].buffer.written.clone()));
            }) }
            out.unwrap()
        };
        assert_eq!(run(false), run(true));

        // Context switch resets `known`/`written` and uploads all requested blocks via DISCARD.
        unsafe { with_host(|h| {
            let mut tbl = h.table(&vec![0u8; ENTRIES * 2]);
            tbl.data = make_table(&ids);
            let mut hosts = vec![h.ring(&guest), tbl];
            assert_eq!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true), h.ring_view);
            assert_eq!(h.take_calls(), [(14, h.ring_buffer)]);
            assert!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true).is_null() == false);
            assert!(h.take_calls().is_empty());
            hosts[0].buffer.filled_by = (h.inner as usize).wrapping_add(0x100);
            assert_eq!(refresh_pair(&mut hosts, h.inner, 0, Some(1), true, true), h.ring_view);
            assert_eq!(h.take_calls(), [(14, h.ring_buffer)]);
            for b in 0..4 { assert_eq!(h.in_ring_buffer(b), guest[b * BLOCK], "block {b}"); }
        }) }
    }
}
