//! Xbox 360 memory export from vertex shaders of the ERA virtual GPU.
//!
//! These shaders write guest memory through typed views of all of it at u56 (bytes) and
//! u60 (dwords). On the host the views have buffers of their own, so the exported range
//! must match guest memory before the draw and is copied back after it. A stream constant
//! in the guest registers describes the range.
//!
//! Emulated titles repeat the same exports every frame. Once a source has written a range
//! several times without a change, its results are still read back and compared, but some
//! frames later, so the CPU doesn't wait for the GPU. If such a result does change the
//! range, guest memory gets it then, and all sources of the range have to wait again.
use super::constant_ring::vertex_registers;
use super::*;
use crate::hle::kernelx::process::enter_no_suspend;

const BYTE_SLOT: u32 = 56;
/// The console view at this slot swaps the bytes of each dword.
const DWORD_SLOT: u32 = 60;
const CS_GET_UAVS: usize = 106;
const MAX_RANGE: usize = 32 << 20;
/// Bytes of all remembered ranges together.
const BUDGET: usize = 64 << 20;
/// Unchanged results after which the next one of the same source may come late.
const STABLE: u32 = 4;
/// Presents before a late result is read. `Map` waits for younger work in some drivers,
/// even with the flag against that.
const DELAY: u32 = 2;

struct Target { va: usize, len: usize, buf: RetainedPc }

/// One exported range. `data` is what guest memory and the host view held last, in guest order.
struct Range {
    dword: bool,
    lo: usize,
    va: [usize; 2],
    data: Vec<u8>,
    /// Value of `OVERWRITTEN` for which the host view holds `data`.
    host: Option<u64>,
    buf: RetainedPc,
    staging: RetainedPc,
    /// A result waits in `staging`.
    pending: bool,
    /// The host view has got a newer result since then.
    newer: bool,
    fetched: u32,
    /// Sources of the draws in `staging`, and of those after them.
    sources: Vec<u64>,
    later: Vec<u64>,
    /// Compared results per source since the range changed last.
    stable: HashMap<u64, u32>,
    used: u64,
}

struct Inner {
    ctx: usize,
    inner: *mut c_void,
    owner_tid: u32,
    detached: bool,
    shader: bool,
    shader_id: usize,
    byte: Target,
    dword: Target,
    ranges: Vec<Range>,
    pending: usize,
    clock: u64,
    /// Guest constants of the vertex shader at the coming draw.
    registers: Vec<[u32; 4]>,
}

// SAFETY: Access to `Inner` (including its raw PC context pointer) is serialized by
// the per-context `Mutex<Inner>` and either `ID3D11Multithread` or owner-thread checks.
// `detach()` clears `inner` and `ranges` under the lock before `ctx_release` releases it.
unsafe impl Send for Inner {}

impl Inner {
    fn new(ctx: usize, inner: *mut c_void) -> Self {
        let none = || Target { va: 0, len: 0, buf: RetainedPc(ptr::null_mut()) };
        Inner {
            ctx, inner, owner_tid: 0, detached: false, shader: false, shader_id: 0,
            byte: none(), dword: none(), ranges: Vec::new(), pending: 0, clock: 0,
            registers: Vec::new(),
        }
    }
}

pub(super) struct State(Option<Arc<Mutex<Inner>>>);

impl Default for State {
    fn default() -> Self {
        State(None)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.detach_inner();
    }
}

struct DirtyEntry {
    ctx: usize,
    owner_tid: u32,
    earliest_fence: u64,
    state: Arc<Mutex<Inner>>,
}

// Lock order (strictly acyclic):
// 1. `kernelx::process::enter_no_suspend()` — entered before `DIRTY`, any `Mutex<Inner>`,
//    or `WRITTEN`, dropped after all of them so `priority.rs` cannot suspend a lock holder.
// 2. `DIRTY` registry mutex — snapshot `Arc` entries or update, then DROP before `Inner`.
// 3. Per-context `Mutex<Inner>` — NEVER hold across `DIRTY`, another `Inner`,
//    `vertex_registers`, `readable_cpu_prefix`, `overwritten_all`, or re-entrant calls.
// 4. Leaf locks: `WRITTEN` and `CE_UAV_SHADOWS`.
static DIRTY: Mutex<Vec<DirtyEntry>> = Mutex::new(Vec::new());
static DIRTY_COUNT: AtomicUsize = AtomicUsize::new(0);
static MT_PROTECTED: AtomicBool = AtomicBool::new(false);

pub(super) fn set_multithread_protected(protected: bool) {
    MT_PROTECTED.store(protected, Ordering::Release);
}

#[inline]
fn cur_tid() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn unregister_arc(arc: &Arc<Mutex<Inner>>) {
    let mut reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    reg.retain(|e| !Arc::ptr_eq(&e.state, arc));
    DIRTY_COUNT.store(reg.len(), Ordering::Release);
}

impl State {
    fn get(&self) -> Option<Arc<Mutex<Inner>>> {
        self.0.as_ref().map(Arc::clone)
    }

    fn ensure(&mut self, ctx: usize, inner: *mut c_void) -> Arc<Mutex<Inner>> {
        if let Some(arc) = &self.0 {
            return Arc::clone(arc);
        }
        let arc = Arc::new(Mutex::new(Inner::new(ctx, inner)));
        self.0 = Some(Arc::clone(&arc));
        arc
    }

    fn detach_inner(&mut self) {
        let Some(arc) = self.0.take() else { return };
        let _no_suspend = enter_no_suspend();
        unregister_arc(&arc);
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        for (idx, buf) in [(0usize, g.byte.buf.as_ptr()), (1usize, g.dword.buf.as_ptr())] {
            if !buf.is_null() {
                let _ = VIEWS[idx].compare_exchange(
                    buf as usize, 0, Ordering::Release, Ordering::Relaxed,
                );
            }
        }
        g.byte = Target { va: 0, len: 0, buf: RetainedPc(ptr::null_mut()) };
        g.dword = Target { va: 0, len: 0, buf: RetainedPc(ptr::null_mut()) };
        g.detached = true;
        g.inner = ptr::null_mut();
        g.ranges.clear();
        g.pending = 0;
    }
}

/// Detaches export state and nulls PC `inner` before `ctx_release` releases it.
pub(super) unsafe fn detach(this: *mut c_void) {
    if this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    (*(this as *mut D3D11ContextXV2Obj)).mem_export.detach_inner();
}

unsafe fn state_arc(this: *mut c_void, create: bool) -> Option<Arc<Mutex<Inner>>> {
    if this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return None;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if create {
        Some(v2.mem_export.ensure(this as usize, ctx_inner(this)))
    } else {
        v2.mem_export.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stream { base: usize, start: usize, count: usize, size: usize }

impl Stream {
    /// Stream constants keep the address behind a 01 tag and biased floats in y and w.
    fn decode(w: [u32; 4]) -> Option<Stream> {
        if w[0] >> 30 != 1 || w[1] >> 24 != 0x4b || w[3] >> 23 != 0x96 { return None; }
        let size = match (w[2] >> 8) & 0x3f {
            2 => 1,
            6 | 7 | 14 | 25 | 31 | 36 => 4,
            26 | 32 | 37 => 8,
            38 => 16,
            _ => return None,
        };
        let (start, count) = ((w[1] & 0xff_ffff) as usize, (w[3] & 0x7f_ffff) as usize);
        (start < count).then_some(Stream { base: (w[0] << 2) as usize, start, count, size })
    }

    fn range(&self) -> (usize, usize) {
        let lo = self.base + self.start * self.size;
        (lo & !3, (self.base + self.count * self.size).next_multiple_of(4))
    }
}

/// True if the shader declares one of the export views.
fn declared(blob: &[u8]) -> bool {
    let rd = |o: usize| blob.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let diag = d3d11_diag_enabled();
    let mut uav_ops: Vec<(u32, u32, u32)> = Vec::new();
    let mut found = false;
    let mut scan = || -> Option<()> {
        if rd(0)? != u32::from_le_bytes(*b"DXBC") { return None; }
        for i in 0..rd(28)?.min(64) as usize {
            let c = rd(32 + 4 * i)? as usize;
            let tag = rd(c)?.to_le_bytes();
            if &tag != b"SHEX" && &tag != b"SHDR" { continue; }
            let end = rd(c + 12)? as usize;
            let mut at = 2usize;
            while at < end {
                let op = rd(c + 8 + 4 * at)?;
                let len = if op & 0x7ff == 0x35 { rd(c + 12 + 4 * at)? } else { (op >> 24) & 0x7f };
                if len == 0 { return None; }
                // dcl_uav_typed, _raw, _structured
                if (0x9c..=0x9e).contains(&(op & 0x7ff)) {
                    let op_tok1 = rd(c + 12 + 4 * at).unwrap_or(0);
                    let reg = rd(c + 16 + 4 * at)?;
                    if diag { uav_ops.push((op & 0x7ff, op_tok1, reg)); }
                    if matches!(reg, BYTE_SLOT | DWORD_SLOT) {
                        found = true;
                        if !diag { return Some(()); }
                    }
                }
                at += len as usize;
            }
        }
        Some(())
    };
    let _ = scan();
    if diag && !uav_ops.is_empty() {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::xlog_info!("d3d11x: DIAG memexport::declared(len={}) hit={found} uav_ops={uav_ops:#x?}", blob.len());
        }
    }
    found
}

pub(super) unsafe fn declared_raw(bc: *const c_void, len: usize) -> bool {
    !bc.is_null() && len >= 32 && declared(std::slice::from_raw_parts(bc.cast(), len))
}

/// Follows the vertex shader of an ABI v2 context.
pub(super) unsafe fn shader(this: *mut c_void, shd: *mut c_void) {
    let Some(arc) = state_arc(this, true) else { return };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
    if g.detached {
        return;
    }
    g.owner_tid = tid;
    g.shader = child_kind_of(shd) == Some(ChildKind::State)
        && (*(shd as *const D3D11ChildObj)).mem_export != 0;
    g.shader_id = shd as usize;
}

/// Follows the export views of an immediate context.
pub(super) unsafe fn bind(this: *mut c_void, start: u32, num: u32, views: *const *mut c_void) {
    if views.is_null() || num > 64 { return; }
    let Some(arc) = state_arc(this, true) else { return };
    let tid = cur_tid();
    let mut changed = false;
    {
        let _no_suspend = enter_no_suspend();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached {
            return;
        }
        g.owner_tid = tid;
        for i in 0..num {
            let slot = start.wrapping_add(i);
            let is_dword = slot == DWORD_SLOT;
            if slot != BYTE_SLOT && !is_dword { continue; }
            let view = *views.add(i as usize);
            let (mut va, mut buf) = (0, ptr::null_mut());
            if child_kind_of(view) == Some(ChildKind::View) {
                let child = &*(view as *const D3D11ChildObj);
                let res = child.xbox_data[0] as usize as *mut c_void;
                if child_kind_of(res) == Some(ChildKind::Resource) {
                    va = child.placement_va as usize;
                    buf = unwrap_pc_child(res);
                }
            }
            let target = if is_dword { &mut g.dword } else { &mut g.byte };
            if target.va != va || target.buf.as_ptr() != buf {
                let mut d = D3D11_BUFFER_DESC::default();
                if !buf.is_null() {
                    let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
                        std::mem::transmute(pc_slot(buf, 10));
                    get(buf, &mut d);
                }
                VIEWS[usize::from(is_dword)].store(buf as usize, Ordering::Release);
                *target = Target { va, len: d.ByteWidth as usize, buf: RetainedPc::from_raw(buf) };
                changed = true;
            }
        }
    }
    if changed {
        OVERWRITTEN.fetch_add(1, Ordering::Release);
    }
}

/// Exported ranges with the number of the last write.
static WRITTEN: Mutex<Vec<(usize, usize, u64)>> = Mutex::new(Vec::new());
const WRITTEN_CAP: usize = 256;

fn note(list: &mut Vec<(usize, usize, u64)>, lo: usize, hi: usize) -> bool {
    let next = list.iter().map(|e| e.2).max().unwrap_or(0) + 1;
    let full = list.len() >= WRITTEN_CAP;
    match list.iter_mut().find(|e| (e.0, e.1) == (lo, hi)) {
        Some(e) => e.2 = next,
        None if full => { list.clear(); return false; }
        None => list.push((lo, hi, next)),
    }
    true
}

/// Generation of the CPU copy of a guest range. It changes when an export writes the range,
/// and unlike `CE_UAV_READBACK_GEN` it leaves every other cached texture alone.
pub(super) fn generation(va: usize, len: usize) -> u64 {
    let _no_suspend = enter_no_suspend();
    let last = WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|e| va < e.1 && e.0 < va.saturating_add(len))
        .map(|e| e.2)
        .max();
    CE_UAV_READBACK_GEN.load(Ordering::Acquire).wrapping_add(last.unwrap_or(0))
}

static VIEWS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
/// Counts events after which a host view may differ from the remembered data.
static OVERWRITTEN: AtomicU64 = AtomicU64::new(0);

/// Call it when anything but an export has written a host buffer.
#[inline]
pub(super) fn overwritten(pc_buf: *mut c_void) {
    if !pc_buf.is_null() && VIEWS.iter().any(|v| v.load(Ordering::Acquire) == pc_buf as usize) {
        OVERWRITTEN.fetch_add(1, Ordering::Release);
    }
}

pub(super) fn overwritten_all() {
    OVERWRITTEN.fetch_add(1, Ordering::Release);
}

pub(super) unsafe fn overwritten_view(pc_view: *mut c_void) {
    if pc_view.is_null() || VIEWS.iter().all(|v| v.load(Ordering::Acquire) == 0) { return; }
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(pc_view, 7));
    let mut res = RetainedPc(ptr::null_mut());
    get(pc_view, &mut res.0);
    overwritten(res.as_ptr());
}

/// Call it after a dispatch, which can write the same buffers.
pub(super) unsafe fn dispatched(inner: *mut c_void) {
    if VIEWS.iter().all(|v| v.load(Ordering::Acquire) == 0) { return; }
    let get: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) = std::mem::transmute(pc_slot(inner, CS_GET_UAVS));
    let mut views = [ptr::null_mut::<c_void>(); 64];
    get(inner, 0, views.len() as u32, views.as_mut_ptr());
    for v in views.map(RetainedPc) { overwritten_view(v.as_ptr()); }
}

/// Content generation of the shader resource views that UCL fills from guest memory.
static CONTENT: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// Call it when such a view is made or gets new content.
pub(super) fn source_changed(pc_srv: *mut c_void) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut map = CONTENT.lock().unwrap();
    let map = map.get_or_insert_with(HashMap::new);
    if map.len() >= 8192 { map.clear(); }
    map.insert(pc_srv as usize, NEXT.fetch_add(1, Ordering::Relaxed));
}

/// Identifies what a draw exports: shader, vertices, guest constants and input views with
/// their content. Only what the GPU itself has written into a view is missing here.
/// The guest may wait for a new result before it presents again, so everything it can
/// change must be part of this.
fn key(shader: usize, draw: [u32; 4], registers: &[[u32; 4]], views: impl Iterator<Item = (usize, Option<u64>)>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (shader, draw, registers).hash(&mut h);
    views.for_each(|v| v.hash(&mut h));
    h.finish()
}

unsafe fn source(inner: *mut c_void, state: &Inner, draw: [u32; 4]) -> u64 {
    let mut views = [ptr::null_mut::<c_void>(); 32];
    let get: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) = std::mem::transmute(pc_slot(inner, 84));
    get(inner, 0, views.len() as u32, views.as_mut_ptr());
    let views = views.map(RetainedPc);
    let content = CONTENT.lock().unwrap();
    let views = views.iter().map(|v| v.as_ptr() as usize);
    key(state.shader_id, draw, &state.registers, views.map(|v| (v, content.as_ref().and_then(|m| m.get(&v)).copied())))
}

unsafe fn new_staging(v2: &D3D11ContextXV2Obj, len: usize) -> Option<RetainedPc> {
    let d = D3D11_BUFFER_DESC {
        ByteWidth: len as u32,
        Usage: D3D11_USAGE_STAGING,
        CPUAccessFlags: 0x20000, // D3D11_CPU_ACCESS_READ
        ..Default::default()
    };
    let dev = unwrap_pc_device(v2.dev_wrapper);
    if dev.is_null() { return None; }
    let create: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev, 3));
    let mut made = ptr::null_mut();
    (create(dev, &d, ptr::null(), &mut made) >= 0 && !made.is_null()).then_some(RetainedPc(made))
}

fn swap(bytes: &mut [u8]) {
    for d in bytes.chunks_exact_mut(4) { d.reverse(); }
}

unsafe fn writable(va: usize, len: usize) -> bool {
    let mut at = 0;
    while at < len {
        let n = writable_cpu_prefix((va + at) as *const c_void, len - at);
        if n == 0 { return false; }
        at += n;
    }
    true
}

/// Compares a result with the remembered data in pieces, passing each changed dword
/// `(offset, old, new)` to `write`. Only commits `new` into `data` when `write` returns `true`.
/// Returns `(changed, written)`.
fn merge_checked(
    data: &mut [u8],
    result: &[u8],
    dword: bool,
    mut write: impl FnMut(usize, [u8; 4], [u8; 4]) -> bool,
) -> (usize, usize) {
    let mut changed = 0;
    let mut written = 0;
    let mut piece = [0u8; 4096];
    for (n, (old, new)) in data.chunks_mut(4096).zip(result.chunks(4096)).enumerate() {
        let new = {
            piece[..new.len()].copy_from_slice(new);
            if dword {
                swap(&mut piece[..new.len()]);
            }
            &piece[..new.len()]
        };
        if *old == *new {
            continue;
        }
        for (i, (a, b)) in old.chunks_exact_mut(4).zip(new.chunks_exact(4)).enumerate() {
            if a != b {
                changed += 1;
                let prev: [u8; 4] = a.try_into().unwrap();
                let next: [u8; 4] = b.try_into().unwrap();
                if write(n * 4096 + 4 * i, prev, next) {
                    a.copy_from_slice(&next);
                    written += 1;
                }
            }
        }
    }
    (changed, written)
}

#[cfg(test)]
fn merge(
    data: &mut [u8],
    result: &[u8],
    dword: bool,
    mut write: impl FnMut(usize, [u8; 4]),
) -> usize {
    merge_checked(data, result, dword, |at, _, new| {
        write(at, new);
        true
    })
    .0
}

impl Range {
    fn overlaps(&self, lo: usize, hi: usize) -> bool { self.lo < hi && lo < self.lo + self.data.len() }

    /// Starts to read back what the host view holds now.
    unsafe fn fetch(&mut self, inner: *mut c_void) {
        let copy: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw) =
            std::mem::transmute(pc_slot(inner, 46));
        let area = D3D11BoxRaw { left: self.lo as u32, top: 0, front: 0, right: (self.lo + self.data.len()) as u32, bottom: 1, back: 1 };
        copy(inner, self.staging.as_ptr(), 0, 0, 0, 0, self.buf.as_ptr(), 0, &area);
        (self.pending, self.newer) = (true, false);
        self.fetched = PRESENT_SEQUENCE.load(Ordering::Relaxed);
        self.sources.append(&mut self.later);
    }

    /// Takes over what the draws so far have written.
    unsafe fn settle(&mut self, inner: *mut c_void) {
        if self.newer && self.host != Some(OVERWRITTEN.load(Ordering::Acquire)) {
            self.newer = false;
        }
        if self.newer {
            self.fetch(inner);
        }
        self.take(inner, true);
    }

    /// Takes over a result that is old enough, without waiting.
    unsafe fn poll(&mut self, inner: *mut c_void) {
        if PRESENT_SEQUENCE.load(Ordering::Relaxed).wrapping_sub(self.fetched) < DELAY {
            return;
        }
        if self.host != Some(OVERWRITTEN.load(Ordering::Acquire)) {
            self.newer = false;
        }
        if self.take(inner, false) && self.newer {
            if self.stable.is_empty() {
                self.settle(inner);
            } else {
                self.fetch(inner);
            }
        }
    }

    /// Takes a result from `staging` over into guest memory. False if it isn't finished.
    unsafe fn take(&mut self, inner: *mut c_void, wait: bool) -> bool {
        const DO_NOT_WAIT: u32 = 0x10_0000;
        const STILL_DRAWING: HRESULT = 0x887A_000Au32 as HRESULT;
        let map: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 14));
        let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 15));
        let mut m = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
        let hr = map(inner, self.staging.as_ptr(), 0, 1, if wait { 0 } else { DO_NOT_WAIT }, &mut m);
        if hr == STILL_DRAWING { return false; }
        self.pending = false;
        if hr < 0 || m.p_data.is_null() { return true; }
        let (len, va) = (self.data.len(), self.va[0]);
        super::tex_watch::before_kernel_write(va, len);
        let result = std::slice::from_raw_parts(m.p_data as *const u8, len);
        let mut last_ok_page: Option<usize> = None;
        // Write only what the shader changed. Check writability per 4 KiB page and
        // skip any dword whose live guest value already changed since `self.data`.
        let (changed, copied) = merge_checked(&mut self.data, result, self.dword, |at, old, new| {
            let Some(dst_addr) = va.checked_add(at) else {
                return false;
            };
            let page = dst_addr & !0xfff;
            let same_page = last_ok_page == Some(page);
            if !same_page || dst_addr + 4 > page + 4096 {
                if writable_cpu_prefix(dst_addr as *const c_void, 4) < 4 {
                    return false;
                }
                if dst_addr + 4 <= page + 4096 {
                    last_ok_page = Some(page);
                }
            }
            let dst = dst_addr as *mut u8;
            let mut live = [0u8; 4];
            ptr::copy_nonoverlapping(dst, live.as_mut_ptr(), 4);
            if live != old {
                return false;
            }
            ptr::copy_nonoverlapping(new.as_ptr(), dst, 4);
            true
        });
        unmap(inner, self.staging.as_ptr(), 0);
        if d3d11_diag_enabled() {
            static DIAG_TAKE: AtomicU32 = AtomicU32::new(0);
            if DIAG_TAKE.fetch_add(1, Ordering::Relaxed) < 16 {
                let p0 = page_protect(self.va[0]);
                let p1 = page_protect(self.va[1]);
                crate::xlog_info!(
                    "d3d11x: DIAG memexport::take va0={:#x}(prot={p0:#x}) va1={:#x}(prot={p1:#x}) len={len:#x} dword={} changed={changed} copied={copied}",
                    self.va[0], self.va[1], self.dword
                );
            }
        }
        if changed == 0 {
            if self.stable.len() >= 256 { self.stable.clear(); }
            for s in self.sources.drain(..) { *self.stable.entry(s).or_insert(0) += 1; }
            return true;
        }
        self.sources.clear();
        self.stable.clear();
        if copied < changed {
            self.host = None;
            self.newer = false;
        }
        if copied == 0 {
            return true;
        }
        for va in self.va {
            if va == 0 {
                continue;
            }
            let Some(hi) = va.checked_add(len) else {
                continue;
            };
            ce_uav_shadow_remove(va);
            if !note(&mut WRITTEN.lock().unwrap(), va, hi) {
                // The list starts over. Move every generation past the ones it gave out.
                CE_UAV_READBACK_GEN.fetch_add(1 << 32, Ordering::Release);
            }
        }
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_info!(
                "d3d11x: memory export va={va:#x} len={len:#x} changed={changed} copied={copied} dwords"
            );
        }
        true
    }
}

unsafe fn page_protect(va: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    if va == 0 { return 0; }
    let mut mbi = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
    if VirtualQuery(va as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0 {
        mbi.Protect
    } else {
        0
    }
}

/// Diagnostic inspection of memory-export state at draws when `UCL_D3D11_DIAG=1`.
pub(super) unsafe fn diag_draw(this: *mut c_void, inner: *mut c_void, kind: &str, args: [u32; 4], pt: u32) {
    if !d3d11_diag_enabled() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return; }
    let Some(arc) = state_arc(this, false) else { return };
    let (is_export_shd, shd_id, byte_info, dword_info) = {
        let _no_suspend = enter_no_suspend();
        let g = arc.lock().unwrap_or_else(|e| e.into_inner());
        (
            g.shader, g.shader_id,
            (g.byte.va, g.byte.len, g.byte.buf.as_ptr() as usize),
            (g.dword.va, g.dword.len, g.dword.buf.as_ptr() as usize),
        )
    };
    if !is_export_shd && pt != 1 { return; }
    static N_PT1: AtomicU32 = AtomicU32::new(0);
    static N_SHD: AtomicU32 = AtomicU32::new(0);
    let log_it = if pt == 1 {
        N_PT1.fetch_add(1, Ordering::Relaxed) < 12
    } else {
        N_SHD.fetch_add(1, Ordering::Relaxed) < 12
    };
    if !log_it { return; }

    let (ring_active, t64_bound, t65_bound) = super::constant_ring::vs_slots_bound(inner);
    let vregs = vertex_registers(inner);
    let vreg_count = vregs.as_ref().map(|v| v.len());
    let ring_streams: Vec<Stream> = vregs
        .as_ref()
        .map(|regs| regs.iter().copied().filter_map(Stream::decode).collect())
        .unwrap_or_default();
    crate::xlog_info!(
        "d3d11x: DIAG memexport::draw kind={kind} args={args:?} pt={pt} shd_flag={is_export_shd} shd={:#x} byte=({:#x},{:#x},{:#x}) dword=({:#x},{:#x},{:#x}) ring=(act={ring_active},t64={t64_bound},t65={t65_bound}) vregs={vreg_count:?} ring_streams={ring_streams:x?}",
        shd_id,
        byte_info.0, byte_info.1, byte_info.2,
        dword_info.0, dword_info.1, dword_info.2,
    );

    let v2 = &*(this as *const D3D11ContextXV2Obj);
    let mut vscbs = [ptr::null_mut::<c_void>(); 6];
    let get_vscb: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 72));
    get_vscb(inner, 0, vscbs.len() as u32, vscbs.as_mut_ptr());
    let vscbs = vscbs.map(RetainedPc);
    let copy_sub: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw) =
        std::mem::transmute(pc_slot(inner, 46));
    let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));
    for (ci, cb) in vscbs.iter().enumerate() {
        let p = cb.as_ptr();
        if p.is_null() { continue; }
        let mut bd = D3D11_BUFFER_DESC::default();
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
            std::mem::transmute(pc_slot(p, 10));
        get_desc(p, &mut bd);
        let len = (bd.ByteWidth as usize).min(4096) & !15;
        let mut le_streams = Vec::new();
        let mut be_streams = Vec::new();
        let mut head = [0u32; 4];
        if len >= 16 {
            if let Some(stg) = new_staging(v2, len) {
                let area = D3D11BoxRaw { left: 0, top: 0, front: 0, right: len as u32, bottom: 1, back: 1 };
                copy_sub(inner, stg.as_ptr(), 0, 0, 0, 0, p, 0, &area);
                let mut m = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
                if map_fn(inner, stg.as_ptr(), 0, 1, 0, &mut m) >= 0 && !m.p_data.is_null() {
                    let bytes = std::slice::from_raw_parts(m.p_data as *const u8, len);
                    for (idx, chunk) in bytes.chunks_exact(16).enumerate() {
                        let w_le: [u32; 4] = std::array::from_fn(|k| u32::from_le_bytes(chunk[k * 4..k * 4 + 4].try_into().unwrap()));
                        let w_be: [u32; 4] = w_le.map(u32::swap_bytes);
                        if idx == 0 { head = w_le; }
                        if let Some(s) = Stream::decode(w_le) { le_streams.push((idx, s)); }
                        if let Some(s) = Stream::decode(w_be) { be_streams.push((idx, s)); }
                    }
                    unmap_fn(inner, stg.as_ptr(), 0);
                }
            }
        }
        let pend = v2.pending_cbs[0][ci];
        crate::xlog_info!(
            "d3d11x: DIAG memexport::vscb[{ci}] bw={} shd_sz={} pend_va={:#x} head={head:08x?} le_streams={le_streams:x?} be_streams={be_streams:x?}",
            bd.ByteWidth, v2.shader_cb_sizes[0][ci], pend.base_va
        );
    }
}

/// Makes the export views match guest memory for the coming draw. Returns the exported
/// ranges as indices.
pub(super) unsafe fn begin(this: *mut c_void, inner: *mut c_void) -> Vec<usize> {
    let mut out = Vec::new();
    let Some(arc) = state_arc(this, false) else { return out };
    let tid = cur_tid();
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    let is_export_shd = {
        let _no_suspend = enter_no_suspend();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return out; }
        g.owner_tid = tid;
        if g.pending != 0 {
            for r in g.ranges.iter_mut().filter(|r| r.pending) { r.poll(inner); }
            g.pending = g.ranges.iter().filter(|r| r.pending).count();
        }
        g.shader
    };
    if !is_export_shd { return out; }
    let Some(registers) = vertex_registers(inner) else { return out };
    let streams: Vec<Stream> = registers.iter().copied().filter_map(Stream::decode).collect();
    {
        let _no_suspend = enter_no_suspend();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return out; }
        g.registers = registers;
    }
    for s in streams {
        let (lo, hi) = s.range();
        let (dword, len) = (s.size >= 4, hi - lo);
        let (covered, base_va, va, other_va, buf, view_len) = {
            let _no_suspend = enter_no_suspend();
            let g = arc.lock().unwrap_or_else(|e| e.into_inner());
            if g.detached { return out; }
            let covered = out
                .iter()
                .filter_map(|&i| g.ranges.get(i))
                .any(|r| r.dword == dword && r.lo <= lo && hi <= r.lo + r.data.len());
            let (target, other) = if dword { (&g.dword, &g.byte) } else { (&g.byte, &g.dword) };
            let other_va = if other.va != 0 { other.va.checked_add(lo).unwrap_or(0) } else { 0 };
            (covered, target.va, target.va.wrapping_add(lo), other_va, target.buf.as_ptr(), target.len)
        };
        if covered { continue; }
        if buf.is_null() || len > MAX_RANGE || hi > view_len || readable_cpu_prefix(va as *const c_void, len) < len {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_warn!("d3d11x: memory export skipped {s:x?} va={va:#x} view={view_len:#x}");
            }
            // The draw still writes the host view.
            overwritten_all();
            continue;
        }
        let vas = [va, other_va];
        let _no_suspend = enter_no_suspend();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return out; }
        let target = if dword { &g.dword } else { &g.byte };
        if target.va != base_va || target.buf.as_ptr() != buf || target.len != view_len { continue; }
        // An older result must not land on top of this one.
        for r in g.ranges.iter_mut().filter(|r| r.pending && r.overlaps(lo, hi) && (r.dword, r.lo, r.data.len()) != (dword, lo, len)) {
            r.settle(inner);
        }
        let i = match g.ranges.iter().position(|r| (r.dword, r.lo, r.data.len(), r.va, r.buf.as_ptr()) == (dword, lo, len, vas, buf)) {
            Some(i) => i,
            None => {
                // Only this draw refers to ranges by index, so drop old ones before it adds any.
                if out.is_empty() {
                    while !g.ranges.is_empty() && g.ranges.iter().map(|r| r.data.len()).sum::<usize>() + len > BUDGET {
                        let old = (0..g.ranges.len()).min_by_key(|&i| g.ranges[i].used).unwrap();
                        let mut r = g.ranges.swap_remove(old);
                        if r.pending { r.settle(inner); }
                    }
                }
                let Some(staging) = new_staging(v2, len) else { continue };
                g.ranges.push(Range {
                    dword, lo, va: vas, data: vec![0; len], host: None, buf: RetainedPc::from_raw(buf), staging,
                    pending: false, newer: false, fetched: 0, sources: Vec::new(), later: Vec::new(),
                    stable: HashMap::new(), used: 0,
                });
                g.ranges.len() - 1
            }
        };
        g.clock += 1;
        let clock = g.clock;
        let r = &mut g.ranges[i];
        r.used = clock;
        let guest = std::slice::from_raw_parts(va as *const u8, len);
        // The guest changed the range. An unread result comes before that.
        let mut differs = *r.data != *guest;
        if differs && r.pending {
            r.settle(inner);
            differs = *r.data != *guest;
        }
        let now = Some(OVERWRITTEN.load(Ordering::Acquire));
        if differs || r.host != now {
            r.data.copy_from_slice(guest);
            r.host = now;
            r.stable.clear();
            let mut upload = r.data.clone();
            if dword { swap(&mut upload); }
            let update: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
                std::mem::transmute(pc_slot(inner, 48));
            let area = D3D11BoxRaw { left: lo as u32, top: 0, front: 0, right: hi as u32, bottom: 1, back: 1 };
            update(inner, buf, 0, &area, upload.as_ptr().cast(), 0, 0);
        }
        if !out.contains(&i) { out.push(i); }
    }
    out
}

/// Copies what the draw exported back to guest memory. `draw` holds its arguments.
pub(super) unsafe fn finish(this: *mut c_void, inner: *mut c_void, exports: Vec<usize>, draw: [u32; 4]) {
    if exports.is_empty() { return; }
    let Some(arc) = state_arc(this, false) else { return };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
    if g.detached { return; }
    g.owner_tid = tid;
    let source = source(inner, &g, draw);
    for &i in &exports {
        let r = &mut g.ranges[i];
        if !r.later.contains(&source) { r.later.push(source); }
        // A result on its way stays there, or it would never be ready in a fast loop.
        if r.pending { r.newer = true; } else { r.fetch(inner); }
    }
    for &i in &exports {
        let r = &mut g.ranges[i];
        if r.stable.get(&source).is_none_or(|&n| n < STABLE) { r.settle(inner); }
    }
    g.pending = g.ranges.iter().filter(|r| r.pending).count();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader(op: u32, reg: u32) -> Vec<u8> {
        let code = [0x10050u32, 7, op | (4 << 24), 0x0011_e000, reg, 0x4444, 0x0100_003e];
        let mut b = b"DXBC".to_vec();
        for w in [0u32, 0, 0, 0, 1, 0, 1, 36] { b.extend(w.to_le_bytes()); }
        b.extend(b"SHEX");
        b.extend((code.len() as u32 * 4).to_le_bytes());
        for w in code { b.extend(w.to_le_bytes()); }
        b
    }

    #[test]
    fn finds_export_views_only() {
        assert!(declared(&shader(0x9c, 56)) && declared(&shader(0x9c, 60)));
        assert!(!declared(&shader(0x9c, 61))); // assert buffer
        assert!(!declared(&shader(0x9c, 0)) && !declared(&shader(0x58, 60)));
        assert!(!declared(&shader(0x9c, 60)[..50]) && !declared(b"DXBC"));
    }

    #[test]
    fn decodes_stream_constants() {
        let s = Stream::decode([0x4000_0000 | 0x1000, 0x4b00_0002, 6 << 8, 0x4b00_0010]).unwrap();
        assert_eq!((s.base, s.size, s.range()), (0x4000, 4, (0x4008, 0x4040)));
        assert_eq!(Stream::decode([0x4000_1000, 0x4b00_0001, 2 << 8, 0x4b00_0006]).unwrap().range(), (0x4000, 0x4008));
        assert!(Stream::decode([0x3f80_0000; 4]).is_none());
        assert!(Stream::decode([0x4000_1000, 0x4b00_0010, 6 << 8, 0x4b00_0010]).is_none());
    }

    #[test]
    fn merges_only_changed_dwords() {
        let mut data = vec![0u8; 5000];
        let mut result = data.clone();
        assert_eq!(merge(&mut data, &result, true, |_, _| panic!("nothing changed")), 0);
        result[4096..4100].copy_from_slice(&[1, 2, 3, 4]);
        result[8..12].copy_from_slice(&[5, 6, 7, 8]);
        let mut writes = Vec::new();
        assert_eq!(merge(&mut data, &result, true, |at, d| writes.push((at, d))), 2);
        assert_eq!(writes, [(8, [8, 7, 6, 5]), (4096, [4, 3, 2, 1])]);
        assert_eq!(data[4096..4100], [4, 3, 2, 1]);
        assert_eq!(merge(&mut data, &result, true, |_, _| panic!("already merged")), 0);
        assert_eq!(merge(&mut data, &result, false, |_, _| {}), 2); // byte view: no swap
    }

    #[test]
    fn every_input_of_the_guest_changes_the_key() {
        let base = || key(1, [2, 1, 0, 0], &[[1, 2, 3, 4], [5, 6, 7, 8]], [(0x10, Some(1)), (0, None)].into_iter());
        assert_eq!(base(), base());
        let others = [
            key(2, [2, 1, 0, 0], &[[1, 2, 3, 4], [5, 6, 7, 8]], [(0x10, Some(1)), (0, None)].into_iter()),
            key(1, [2, 1, 0, 1], &[[1, 2, 3, 4], [5, 6, 7, 8]], [(0x10, Some(1)), (0, None)].into_iter()),
            key(1, [2, 1, 0, 0], &[[1, 2, 3, 4], [5, 6, 7, 9]], [(0x10, Some(1)), (0, None)].into_iter()),
            key(1, [2, 1, 0, 0], &[[1, 2, 3, 4], [5, 6, 7, 8]], [(0x20, Some(1)), (0, None)].into_iter()),
            key(1, [2, 1, 0, 0], &[[1, 2, 3, 4], [5, 6, 7, 8]], [(0x10, Some(2)), (0, None)].into_iter()),
        ];
        assert!(others.iter().all(|&k| k != base()));
    }

    #[test]
    fn numbers_writes_per_range() {
        let mut list = Vec::new();
        assert!(note(&mut list, 0, 16) && note(&mut list, 16, 32) && note(&mut list, 0, 16));
        assert_eq!(list, [(0, 16, 3), (16, 32, 2)]);
        while list.len() < WRITTEN_CAP { let n = list.len() * 16; assert!(note(&mut list, n, n + 16)); }
        assert!(note(&mut list, 0, 16)); // a known range still fits
        assert!(!note(&mut list, 1 << 20, 2 << 20) && list.is_empty());
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[repr(C)]
    struct MockTakeCtx {
        vtbl: *const usize,
        gpu: Vec<u8>,
        stg: Vec<u8>,
        fetches: usize,
        waits: usize,
    }

    fn mock_take_vtbl() -> &'static [usize; 47] {
        unsafe extern "system" fn rel(_: *mut c_void) -> u32 {
            0
        }
        unsafe extern "system" fn map(
            c: *mut c_void,
            _: *mut c_void,
            _: u32,
            _: u32,
            flags: u32,
            out: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            let m = &mut *(c as *mut MockTakeCtx);
            if flags == 0 {
                m.waits += 1;
            }
            (*out).p_data = m.stg.as_mut_ptr();
            S_OK
        }
        unsafe extern "system" fn unmap(_: *mut c_void, _: *mut c_void, _: u32) {}
        unsafe extern "system" fn copy(
            c: *mut c_void,
            _: *mut c_void,
            _: u32,
            _: u32,
            _: u32,
            _: u32,
            _: *mut c_void,
            _: u32,
            _: *const D3D11BoxRaw,
        ) {
            let m = &mut *(c as *mut MockTakeCtx);
            m.stg.copy_from_slice(&m.gpu);
            m.fetches += 1;
        }
        static V: std::sync::OnceLock<[usize; 47]> = std::sync::OnceLock::new();
        V.get_or_init(|| {
            let mut v = [0usize; 47];
            v[2] = rel as usize;
            v[14] = map as usize;
            v[15] = unmap as usize;
            v[46] = copy as usize;
            v
        })
    }

    fn mock_range(va: [usize; 2], data: Vec<u8>, host: Option<u64>) -> Range {
        static DUMMY: [usize; 3] = [0; 3];
        let vtbl = mock_take_vtbl().as_ptr();
        let obj = Box::into_raw(Box::new([vtbl as usize, DUMMY.as_ptr() as usize]));
        let obj2 = Box::into_raw(Box::new([vtbl as usize, DUMMY.as_ptr() as usize]));
        Range {
            dword: false,
            lo: 0,
            va,
            data,
            host,
            buf: RetainedPc(obj.cast()),
            staging: RetainedPc(obj2.cast()),
            pending: false,
            newer: false,
            fetched: 0,
            sources: Vec::new(),
            later: Vec::new(),
            stable: HashMap::new(),
            used: 0,
        }
    }

    #[test]
    fn take_skips_freed_unwritable_and_reused_guest_memory() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let mut ctx = MockTakeCtx {
            vtbl: mock_take_vtbl().as_ptr(),
            gpu: vec![1, 2, 3, 4, 5, 6, 7, 8],
            stg: vec![1, 2, 3, 4, 5, 6, 7, 8],
            fetches: 0,
            waits: 0,
        };
        let va = guest.as_mut_ptr() as usize;
        // Simulate reused dword 0; dword 1 remains untouched.
        guest[0..4].copy_from_slice(&[9, 9, 9, 9]);
        let mut r = mock_range([va, 0], vec![0u8; 8], Some(OVERWRITTEN.load(Ordering::Acquire)));
        r.pending = true;
        unsafe {
            assert!(r.take((&mut ctx as *mut MockTakeCtx).cast(), true));
        }
        assert_eq!(&guest[0..4], &[9, 9, 9, 9]);
        assert_eq!(&guest[4..8], &[5, 6, 7, 8]);
        assert_eq!(r.host, None);
        // Unwritable address must skip without crashing or advancing WRITTEN.
        let mut r_bad = mock_range([0x1000, 0], vec![0u8; 8], Some(0));
        r_bad.pending = true;
        unsafe {
            assert!(r_bad.take((&mut ctx as *mut MockTakeCtx).cast(), true));
        }
        assert_eq!(r_bad.host, None);
    }

    #[test]
    fn late_poll_writes_untouched_clears_stable_and_drops_newer_after_overwrite() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let mut ctx = MockTakeCtx {
            vtbl: mock_take_vtbl().as_ptr(),
            gpu: vec![10, 20, 30, 40, 0, 0, 0, 0],
            stg: vec![1, 2, 3, 4, 0, 0, 0, 0],
            fetches: 0,
            waits: 0,
        };
        let va = guest.as_mut_ptr() as usize;
        let gen0 = OVERWRITTEN.load(Ordering::Acquire);
        let mut r0 = mock_range([va, 0], vec![0u8; 8], Some(gen0));
        r0.pending = true;
        r0.stable.insert(5, STABLE);
        r0.fetched = PRESENT_SEQUENCE.load(Ordering::Relaxed).wrapping_sub(DELAY);
        ctx.stg.copy_from_slice(&[1, 2, 3, 4, 0, 0, 0, 0]);
        unsafe {
            r0.poll((&mut ctx as *mut MockTakeCtx).cast());
        }
        assert_eq!(&guest[0..4], &[1, 2, 3, 4]);
        assert!(r0.stable.is_empty());
        assert_eq!(ctx.fetches, 0);
        assert_eq!(ctx.waits, 0);

        guest[0..4].fill(0);
        let mut r = mock_range([va, 0], vec![0u8; 8], Some(gen0));
        r.pending = true;
        r.newer = true;
        r.stable.insert(7, STABLE);
        r.fetched = PRESENT_SEQUENCE.load(Ordering::Relaxed).wrapping_sub(DELAY);
        unsafe {
            r.poll((&mut ctx as *mut MockTakeCtx).cast());
        }
        assert!(r.stable.is_empty());
        assert_eq!(ctx.fetches, 1);
        assert_eq!(ctx.waits, 1);
        assert_eq!(&guest[0..4], &[10, 20, 30, 40]);

        // An overwrite before poll must drop `newer` without refetching foreign bytes.
        let gen1 = OVERWRITTEN.load(Ordering::Acquire);
        let mut r2 = mock_range([va, 0], vec![10, 20, 30, 40, 0, 0, 0, 0], Some(gen1));
        r2.pending = true;
        r2.newer = true;
        r2.stable.insert(9, STABLE);
        r2.fetched = PRESENT_SEQUENCE.load(Ordering::Relaxed).wrapping_sub(DELAY);
        ctx.stg.copy_from_slice(&[10, 20, 30, 40, 0, 0, 0, 0]);
        ctx.gpu.copy_from_slice(&[99, 99, 99, 99, 0, 0, 0, 0]);
        ctx.fetches = 0;
        overwritten_all();
        unsafe {
            r2.poll((&mut ctx as *mut MockTakeCtx).cast());
        }
        assert_eq!(ctx.fetches, 0);
        assert!(!r2.newer);
    }

    #[test]
    fn va_overflow_does_not_poison_written() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 16];
        let mut ctx = MockTakeCtx {
            vtbl: mock_take_vtbl().as_ptr(),
            gpu: vec![3u8; 16],
            stg: vec![3u8; 16],
            fetches: 0,
            waits: 0,
        };
        let va = guest.as_mut_ptr() as usize;
        let mut r = mock_range([va, usize::MAX - 4], vec![0u8; 16], Some(0));
        r.pending = true;
        unsafe {
            assert!(r.take((&mut ctx as *mut MockTakeCtx).cast(), true));
        }
        assert!(!WRITTEN.is_poisoned());
    }
}
