//! The methods of ID3D12Resource that UCL answers: Map, GetDesc, WriteToSubresource, Release and others.
use super::*;

/// Whether the PC's Map works on `res`: not a reserved resource, and its heap has CPU pages.
pub(super) unsafe fn pc_can_map(res: *mut c_void) -> bool {
    !is_reserved(res) && !is_reserved_promoted_srgb(res) && pc_mappable(heap_properties(res))
}

/// Companion check for reserved resources whose sRGB format (29 / 91) was promoted to `*_TYPELESS`
/// (27 / 90): `note_reserved` snapshots the native typeless desc before `note_promoted_srgb_from_descs`
/// registers the guest format, so hooked `GetDesc` returns 29 / 91 while `RESERVED` holds 27 / 90.
/// Compare against native unhooked `GetDesc` so reserved promoted sRGB resources stay unmappable.
unsafe fn is_reserved_promoted_srgb(res: *mut c_void) -> bool {
    if res.is_null() || super::super::device_x::promoted_srgb_format(res as usize).is_none() {
        return false;
    }
    let Some(kept) = RESERVED.lock().unwrap().as_ref().and_then(|m| m.get(&(res as usize)).copied()) else {
        return false;
    };
    let mut native = D3D12_RESOURCE_DESC::default();
    let f: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC =
        std::mem::transmute(native_fn(res, pc_slot!("ID3D12Resource", "GetDesc")));
    f(res, &mut native);
    native == kept
}

/// The heap `res` lives in (not to be asked of a reserved resource).
unsafe fn heap_properties(res: *mut c_void) -> Option<D3D12_HEAP_PROPERTIES> {
    let r = ID3D12Resource::from_raw_borrowed(&res)?;
    let mut p = D3D12_HEAP_PROPERTIES::default();
    r.GetHeapProperties(Some(&mut p), None).ok().map(|_| p)
}

/// Whether the PC can map a resource in a heap with `props`: not a reserved one (no heap), not
/// one in a DEFAULT heap, not one in a custom heap without CPU pages.
fn pc_mappable(props: Option<D3D12_HEAP_PROPERTIES>) -> bool {
    match props {
        None => false,
        Some(p) if p.Type == D3D12_HEAP_TYPE_DEFAULT => false,
        Some(p) if p.Type == D3D12_HEAP_TYPE_CUSTOM => p.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE,
        Some(_) => true,
    }
}

/// resource Release (every caller): a console buffer's unified memory goes with it
/// Map: on the console every resource is CPU-visible memory. One in unified memory that the
/// PC cannot map (a texture UCL keeps in step with it) gives its unified-memory address – what
/// the console gives; the CPU's writes there reach the texture (`title_textures`).
pub(super) unsafe extern "system" fn res_map(this: *mut c_void, sub: u32, range: *const c_void, data: *mut *mut c_void) -> HRESULT {
    // a resource in unified memory: its console address (no PC mapping – the PC's would be
    // the start of the PC resource, before the address for a buffer placed below it). One in a
    // GPU view gives its GPU-view address too (the console's; the CPU cannot touch it there):
    // what the GPU wrote in the range read lands in its CPU view (`sparse::readback_now` reads
    // and writes a GPU view's tiles at their CPU view).
    if let Some((p, bytes)) = console_buffer(this as usize) {
        if crate::gpu::uma::get().is_some_and(|u| u.is_gpu_copy(p) || u.is_view(p)) {
            if !range.is_null() {
                let r = *(range as *const D3D12_RANGE);
                if r.End > r.Begin {
                    let begin = r.Begin.min(bytes);
                    let end = r.End.min(bytes);
                    if end > begin {
                        super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::MapRead, (p + begin) as u64, (end - begin) as u64);
                        super::super::sparse::readback_now(p + begin, end - begin);
                    }
                }
            } else if SPARSE_READBACK.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(this as usize))) {
                super::super::sparse::readback_now(p, bytes);
            }
        }
        if !data.is_null() {
            *data = p as *mut c_void;
            super::super::title_textures::mark_hot(p, bytes);
        }
        UNMAPPABLE.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
        return S_OK;
    }
    // the PC's Map only on a resource it can map: on a reserved one or one without CPU pages it is
    // an invalid call (debug layer 824 / 822) that the runtime answers with E_INVALIDARG
    let hr = if pc_can_map(this) {
        let f: unsafe extern "system" fn(*mut c_void, u32, *const c_void, *mut *mut c_void) -> HRESULT = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Resource", "Map")));
        f(this, sub, range, data)
    } else {
        E_INVALIDARG
    };
    if hr >= 0 {
        return hr;
    }
    match super::super::title_textures::address(this as usize).or_else(|| TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(this as usize)).copied())) {
        Some(p) => {
            if !data.is_null() {
                *data = p as *mut c_void;
            }
            UNMAPPABLE.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
            S_OK
        }
        None => {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                let d = ID3D12Resource::from_raw_borrowed(&this).map(|r| r.GetDesc());
                crate::xlog_warn!("D3D12.X: Map of a resource not in unified memory → {:#x} ({:?})", hr as u32, d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0, d.Flags.0)));
            }
            hr
        }
    }
}

/// ID3D12Resource::GetDesc (slot 10): returns the true console-placed `D3D12_RESOURCE_DESC` for
/// deferred lazy placeholder textures (`UCL_VRAM_DEFERRED_LAZY=1`) instead of the 4x4 placeholder's
/// geometry, and restores concrete guest sRGB formats (29 / 91) on resources promoted to
/// `*_TYPELESS` (27 / 90) so guest callers observe the concrete format they created while native
/// callers keep seeing `*_TYPELESS`. Handles both C++ `(this, ret)` and C `(ret, this)` sret
/// conventions (`this_first`).
pub(super) unsafe extern "system" fn res_get_desc(a: *mut c_void, b: *mut c_void) -> *mut D3D12_RESOURCE_DESC {
    let (this, ret) = if this_first(a, b) {
        (a, b as *mut D3D12_RESOURCE_DESC)
    } else {
        (b, a as *mut D3D12_RESOURCE_DESC)
    };
    if let Some(mut d) = super::super::vram::deferred_desc(this as usize) {
        if let Some(guest_fmt) = super::super::device_x::promoted_srgb_format(this as usize) {
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(guest_fmt as i32);
        }
        if !ret.is_null() {
            ret.write_unaligned(d);
        }
        return ret;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC =
        std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Resource", "GetDesc")));
    let out = f(this, ret);
    if !out.is_null() {
        if let Some(guest_fmt) = super::super::device_x::promoted_srgb_format(this as usize) {
            let mut d = out.read_unaligned();
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(guest_fmt as i32);
            out.write_unaligned(d);
        }
    }
    out
}

/// ID3D12Resource2::GetDesc1: mirrors `res_get_desc` for callers querying `D3D12_RESOURCE_DESC1`,
/// restoring concrete guest sRGB formats (29 / 91) on promoted `*_TYPELESS` resources.
pub(super) unsafe extern "system" fn res_get_desc1(a: *mut c_void, b: *mut c_void) -> *mut D3D12_RESOURCE_DESC1 {
    let (this, ret) = if this_first(a, b) {
        (a, b as *mut D3D12_RESOURCE_DESC1)
    } else {
        (b, a as *mut D3D12_RESOURCE_DESC1)
    };
    if let Some(mut d) = super::super::vram::deferred_desc(this as usize) {
        if let Some(guest_fmt) = super::super::device_x::promoted_srgb_format(this as usize) {
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(guest_fmt as i32);
        }
        if !ret.is_null() {
            ret.write_unaligned(D3D12_RESOURCE_DESC1 {
                Dimension: d.Dimension,
                Alignment: d.Alignment,
                Width: d.Width,
                Height: d.Height,
                DepthOrArraySize: d.DepthOrArraySize,
                MipLevels: d.MipLevels,
                Format: d.Format,
                SampleDesc: d.SampleDesc,
                Layout: d.Layout,
                Flags: d.Flags,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
            });
        }
        return ret;
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC1) -> *mut D3D12_RESOURCE_DESC1 =
        std::mem::transmute(orig_fn(this, slot_of(this, "GetDesc1")));
    let out = f(this, ret);
    if !out.is_null() {
        if let Some(guest_fmt) = super::super::device_x::promoted_srgb_format(this as usize) {
            let mut d = out.read_unaligned();
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(guest_fmt as i32);
            out.write_unaligned(d);
        }
    }
    out
}

/// WriteToSubresource(subresource, box, data, row pitch, depth pitch): the CPU writing texels.
/// Every console resource is CPU-visible memory, a PC texture only in a CPU-visible heap.
pub(super) unsafe extern "system" fn res_write_to_subresource(this: *mut c_void, sub: u32, dst_box: *const D3D12_BOX, data: *const c_void, row_pitch: u32, depth_pitch: u32) -> HRESULT {
    super::super::target_uses::note(this as usize, super::super::target_uses::By::CpuWrite);
    let hr = if let Some(real_res) = super::super::vram::materialize_deferred(this as usize, true, super::super::vram::MaterializeWhy::CpuWrite) {
        match real_res.WriteToSubresource(sub, dst_box.as_ref().map(|b| b as *const _), data, row_pitch, depth_pitch) {
            Ok(()) => S_OK,
            Err(e) => e.code().0,
        }
    } else {
        type F = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_BOX, *const c_void, u32, u32) -> HRESULT;
        let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Resource", "WriteToSubresource")));
        f(this, sub, dst_box, data, row_pitch, depth_pitch)
    };
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    if hr < 0 && FAILED.fetch_add(1, Ordering::Relaxed) < 8 {
        let d = ID3D12Resource::from_raw_borrowed(&this).map(|r| r.GetDesc());
        let b = dst_box.as_ref().map(|b| (b.left, b.top, b.right, b.bottom));
        crate::xlog_warn!(
            "D3D12.X: WriteToSubresource({sub}, box {b:?}, row pitch {row_pitch}) of {:?} → {:#x} (call #{n})",
            d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0, d.Layout.0, d.Flags.0)),
            hr as u32
        );
    }
    super::super::lut3d::wrote(this as usize, false, || {
        let b = dst_box.as_ref().map(|b| (b.left, b.top, b.front, b.right, b.bottom, b.back));
        format!("WriteToSubresource({sub}, box {b:?}, row pitch {row_pitch}, depth pitch {depth_pitch}) by the CPU → {:#x}", hr as u32)
    });
    hr
}

/// resources the title placed at its own address that got a PC resource of their own: on the
/// console Map gives that address (the CPU's view of the resource)
pub(super) static TITLE_ADDRESS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// The title address a resource stands for (buffers in unified memory, placed resources).
pub(in crate::hle::d3d12x) fn title_address(res: usize) -> Option<usize> {
    console_buffer(res).map(|b| b.0).or_else(|| TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&res).copied()))
}

pub(in crate::hle::d3d12x) fn note_title_address(res: usize, va: usize) {
    TITLE_ADDRESS.lock().unwrap().get_or_insert_with(HashMap::new).insert(res, va);
}

/// resources whose Map gave their unified-memory address (no PC mapping to undo)
static UNMAPPABLE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// resources that received application private data or a debug name (`SetPrivateData`,
/// `SetPrivateDataInterface`, `SetName`): excluded from reserved-texture recycling so
/// private payloads and attached COM references never leak across texture lifetimes
static PRIVATE_DATA: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(super) unsafe extern "system" fn res_set_private_data(this: *mut c_void, guid: *const GUID, size: u32, data: *const c_void) -> HRESULT {
    let f: unsafe extern "system" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT =
        std::mem::transmute(orig_fn(this, slot_of(this, "SetPrivateData")));
    let hr = f(this, guid, size, data);
    if hr >= 0 {
        PRIVATE_DATA.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
    }
    hr
}

pub(super) unsafe extern "system" fn res_set_private_data_interface(this: *mut c_void, guid: *const GUID, data: *const c_void) -> HRESULT {
    let f: unsafe extern "system" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT =
        std::mem::transmute(orig_fn(this, slot_of(this, "SetPrivateDataInterface")));
    let hr = f(this, guid, data);
    if hr >= 0 {
        PRIVATE_DATA.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
    }
    hr
}

pub(super) unsafe extern "system" fn res_set_name(this: *mut c_void, name: *const u16) -> HRESULT {
    let f: unsafe extern "system" fn(*mut c_void, *const u16) -> HRESULT =
        std::mem::transmute(orig_fn(this, slot_of(this, "SetName")));
    let hr = f(this, name);
    if hr >= 0 {
        PRIVATE_DATA.lock().unwrap().get_or_insert_with(HashSet::new).insert(this as usize);
    }
    hr
}

pub(super) unsafe extern "system" fn res_unmap(this: *mut c_void, sub: u32, range: *const c_void) {
    if super::super::title_textures::hot_looks_enabled() {
        if let Some((p, bytes)) = console_buffer(this as usize) {
            if range.is_null() {
                super::super::title_textures::mark_hot(p, bytes);
            } else {
                let r = *(range as *const D3D12_RANGE);
                if r.End > r.Begin {
                    let begin = r.Begin.min(bytes);
                    let end = r.End.min(bytes);
                    if end > begin {
                        super::super::title_textures::mark_hot(p + begin, end - begin);
                    }
                }
            }
        } else if let Some((src, bytes)) = super::super::title_textures::source_range(this as usize) {
            if range.is_null() {
                super::super::title_textures::mark_hot(src, bytes);
            } else {
                let r = *(range as *const D3D12_RANGE);
                if r.End > r.Begin {
                    let begin = r.Begin.min(bytes);
                    let end = r.End.min(bytes);
                    if end > begin {
                        super::super::title_textures::mark_hot(src + begin, end - begin);
                    }
                }
            }
        }
    }
    if UNMAPPABLE.lock().unwrap().as_ref().is_some_and(|s| s.contains(&(this as usize))) {
        return;
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, *const c_void) = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Resource", "Unmap")));
    f(this, sub, range)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(in crate::hle::d3d12x) enum CommittedOwner {
    Other = 0,
    DepthTwin = 1,
    TrackedSampledTexture = 2,
    TwoPass = 3,
    SplitScratch = 4,
    LetGo = 5,
    InternalHelper = 6,
}

const COMMITTED_OWNER_COUNT: usize = 7;

#[derive(Default)]
struct CommittedDefaultTracker {
    /// adopted committed DEFAULT resource raw ptr -> (device raw ptr, PC allocation bytes, owner)
    by_res: HashMap<usize, (usize, u64, CommittedOwner)>,
    /// device raw ptr -> live `(bytes, count)` per `CommittedOwner`
    by_dev: HashMap<usize, [(u64, u64); COMMITTED_OWNER_COUNT]>,
}

impl CommittedDefaultTracker {
    fn insert(&mut self, res: usize, dev: usize, bytes: u64, owner: CommittedOwner) {
        if res == 0 || dev == 0 || bytes == 0 {
            return;
        }
        if let Some((old_dev, old_bytes, old_owner)) = self.by_res.insert(res, (dev, bytes, owner)) {
            self.sub_dev(old_dev, old_owner, old_bytes);
        }
        let buckets = self.by_dev.entry(dev).or_default();
        buckets[owner as usize].0 = buckets[owner as usize].0.saturating_add(bytes);
        buckets[owner as usize].1 = buckets[owner as usize].1.saturating_add(1);
    }

    fn claim(&mut self, res: usize, new_owner: CommittedOwner) -> u64 {
        let Some(&(dev, bytes, old_owner)) = self.by_res.get(&res) else {
            return 0;
        };
        if old_owner != new_owner {
            self.sub_dev(dev, old_owner, bytes);
            let buckets = self.by_dev.entry(dev).or_default();
            buckets[new_owner as usize].0 = buckets[new_owner as usize].0.saturating_add(bytes);
            buckets[new_owner as usize].1 = buckets[new_owner as usize].1.saturating_add(1);
            self.by_res.insert(res, (dev, bytes, new_owner));
        }
        bytes
    }

    fn take(&mut self, res: usize) -> Option<(usize, u64)> {
        let (dev, bytes, owner) = self.by_res.remove(&res)?;
        self.sub_dev(dev, owner, bytes);
        Some((dev, bytes))
    }

    fn sub_dev(&mut self, dev: usize, owner: CommittedOwner, bytes: u64) {
        if let Some(buckets) = self.by_dev.get_mut(&dev) {
            buckets[owner as usize].0 = buckets[owner as usize].0.saturating_sub(bytes);
            buckets[owner as usize].1 = buckets[owner as usize].1.saturating_sub(1);
            if *buckets == [(0, 0); COMMITTED_OWNER_COUNT] {
                self.by_dev.remove(&dev);
            }
        }
    }
}

#[derive(Default)]
struct CommittedNonDefaultTracker {
    /// adopted committed non-DEFAULT resource raw ptr -> (device raw ptr, bytes)
    by_res: HashMap<usize, (usize, u64)>,
    /// device raw ptr -> live `(bytes, count)`
    by_dev: HashMap<usize, (u64, u64)>,
}

impl CommittedNonDefaultTracker {
    fn insert(&mut self, res: usize, dev: usize, bytes: u64) {
        if res == 0 || dev == 0 || bytes == 0 {
            return;
        }
        if let Some((old_dev, old_bytes)) = self.by_res.insert(res, (dev, bytes)) {
            self.sub_dev(old_dev, old_bytes);
        }
        let slot = self.by_dev.entry(dev).or_default();
        slot.0 = slot.0.saturating_add(bytes);
        slot.1 = slot.1.saturating_add(1);
    }

    fn take(&mut self, res: usize) -> Option<(usize, u64)> {
        let (dev, bytes) = self.by_res.remove(&res)?;
        self.sub_dev(dev, bytes);
        Some((dev, bytes))
    }

    fn sub_dev(&mut self, dev: usize, bytes: u64) {
        if let Some(slot) = self.by_dev.get_mut(&dev) {
            slot.0 = slot.0.saturating_sub(bytes);
            slot.1 = slot.1.saturating_sub(1);
            if *slot == (0, 0) {
                self.by_dev.remove(&dev);
            }
        }
    }
}

static COMMITTED_DEFAULT: Mutex<Option<CommittedDefaultTracker>> = Mutex::new(None);
static COMMITTED_DEFAULT_ACTIVE: AtomicBool = AtomicBool::new(false);
static COMMITTED_NON_DEFAULT: Mutex<Option<CommittedNonDefaultTracker>> = Mutex::new(None);
static COMMITTED_NON_DEFAULT_ACTIVE: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static FORCE_COMMITTED_TRACKING_FOR_TEST: AtomicBool = AtomicBool::new(false);

pub(super) fn committed_tracking_enabled() -> bool {
    #[cfg(test)]
    if FORCE_COMMITTED_TRACKING_FOR_TEST.load(Ordering::Acquire) {
        return true;
    }
    super::super::memory_report::enabled()
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct ForceCommittedTrackingGuard {
    prev: bool,
}

#[cfg(test)]
impl ForceCommittedTrackingGuard {
    pub(in crate::hle::d3d12x) fn enter() -> Self {
        let prev = FORCE_COMMITTED_TRACKING_FOR_TEST.swap(true, Ordering::AcqRel);
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for ForceCommittedTrackingGuard {
    fn drop(&mut self) {
        FORCE_COMMITTED_TRACKING_FOR_TEST.store(self.prev, Ordering::Release);
    }
}

/// Record an adopted committed resource's PC allocation size (queried once at creation,
/// only when the periodic memory report is enabled). `DEFAULT` goes into `COMMITTED_DEFAULT`
/// (owner `Other` until claimed); `UPLOAD`/`READBACK`/`CUSTOM`/`GPU_UPLOAD` go into
/// `COMMITTED_NON_DEFAULT` (unless excluded by `track_live_l0_resource`).
pub(super) unsafe fn note_adopted_committed_resource(dev_raw: *mut c_void, res_raw: *mut c_void) {
    if !committed_tracking_enabled() || dev_raw.is_null() || res_raw.is_null() || !is_adopted(res_raw) {
        return;
    }
    let Some(res) = ID3D12Resource::from_raw_borrowed(&res_raw) else { return };
    let mut props = D3D12_HEAP_PROPERTIES::default();
    if res.GetHeapProperties(Some(&mut props), None).is_err() {
        return;
    }
    let desc = res.GetDesc();
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width.next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
    } else {
        let Some(dev) = ID3D12Device::from_raw_borrowed(&dev_raw) else { return };
        let sz = dev.GetResourceAllocationInfo(0, &[desc]).SizeInBytes;
        if sz == u64::MAX { 0 } else { sz }
    };
    if bytes == 0 {
        return;
    }
    if props.Type != D3D12_HEAP_TYPE_DEFAULT {
        COMMITTED_NON_DEFAULT_ACTIVE.store(true, Ordering::Release);
        COMMITTED_NON_DEFAULT
            .lock()
            .unwrap()
            .get_or_insert_with(CommittedNonDefaultTracker::default)
            .insert(res_raw as usize, dev_raw as usize, bytes);
        return;
    }
    // what a memory report's "other committed DEFAULT" is made of: the large ones, the first of them
    static LARGE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if bytes >= 4 << 20 && LARGE.fetch_add(1, Ordering::Relaxed) < 200 {
        crate::xlog_info!(
            "D3D12.X: committed DEFAULT resource of {} KiB: dimension {} {}x{}x{}, {} mips, format {}, {} samples, flags {:#x}",
            bytes >> 10,
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.MipLevels,
            desc.Format.0,
            desc.SampleDesc.Count,
            desc.Flags.0
        );
    }
    COMMITTED_DEFAULT_ACTIVE.store(true, Ordering::Release);
    COMMITTED_DEFAULT
        .lock()
        .unwrap()
        .get_or_insert_with(CommittedDefaultTracker::default)
        .insert(res_raw as usize, dev_raw as usize, bytes, CommittedOwner::Other);
}

/// Move a previously recorded committed DEFAULT resource into a more specific owner row so no byte
/// is counted twice.
pub(in crate::hle::d3d12x) fn claim_committed_default(res: usize, owner: CommittedOwner) -> u64 {
    if !COMMITTED_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    COMMITTED_DEFAULT
        .lock()
        .unwrap()
        .as_mut()
        .map_or(0, |t| t.claim(res, owner))
}

/// Cached creation-time PC allocation size for an adopted committed DEFAULT resource, if tracked.
pub(in crate::hle::d3d12x) fn committed_default_bytes_of(res: usize) -> Option<u64> {
    if !COMMITTED_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    COMMITTED_DEFAULT
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|t| t.by_res.get(&res).map(|&(_, b, _)| b))
}

fn take_committed_default(res: usize) -> Option<(usize, u64)> {
    if !COMMITTED_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    COMMITTED_DEFAULT.lock().unwrap().as_mut().and_then(|t| t.take(res))
}

/// Remove a resource from `COMMITTED_NON_DEFAULT` (called on final release or when promoted into
/// `L0 spilled textures` so it is never double-counted).
pub(in crate::hle::d3d12x) fn exclude_committed_non_default(res: usize) {
    if res == 0 || !COMMITTED_NON_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(t) = COMMITTED_NON_DEFAULT.lock().unwrap().as_mut() {
        t.take(res);
    }
}

/// Live `(bytes, count)` of adopted committed non-DEFAULT resources for `device`.
pub(in crate::hle::d3d12x) fn committed_non_default_stats_for(device: usize) -> (u64, u64) {
    if device == 0 || !COMMITTED_NON_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return (0, 0);
    }
    COMMITTED_NON_DEFAULT
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|t| t.by_dev.get(&device).copied())
        .unwrap_or((0, 0))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn note_committed_non_default_for_test(res: usize, dev: usize, bytes: u64) {
    COMMITTED_NON_DEFAULT_ACTIVE.store(true, Ordering::Release);
    COMMITTED_NON_DEFAULT
        .lock()
        .unwrap()
        .get_or_insert_with(CommittedNonDefaultTracker::default)
        .insert(res, dev, bytes);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn take_committed_non_default_for_test(res: usize) -> Option<(usize, u64)> {
    if !COMMITTED_NON_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    COMMITTED_NON_DEFAULT.lock().unwrap().as_mut().and_then(|t| t.take(res))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn note_committed_default_for_test(res: usize, dev: usize, bytes: u64) {
    COMMITTED_DEFAULT_ACTIVE.store(true, Ordering::Release);
    COMMITTED_DEFAULT
        .lock()
        .unwrap()
        .get_or_insert_with(CommittedDefaultTracker::default)
        .insert(res, dev, bytes, CommittedOwner::Other);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn take_committed_default_for_test(res: usize) -> Option<(usize, u64)> {
    take_committed_default(res)
}

/// Live `(bytes, count)` of adopted committed DEFAULT resources currently in `owner` for `device`.
pub(in crate::hle::d3d12x) fn committed_default_stats_for(device: usize, owner: CommittedOwner) -> (u64, u64) {
    if device == 0 || !COMMITTED_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return (0, 0);
    }
    COMMITTED_DEFAULT
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|t| t.by_dev.get(&device).map(|b| b[owner as usize]))
        .unwrap_or((0, 0))
}

/// Live video-memory bytes of adopted committed DEFAULT resources currently in `owner` for `device`.
pub(in crate::hle::d3d12x) fn committed_default_bytes_for(device: usize, owner: CommittedOwner) -> u64 {
    committed_default_stats_for(device, owner).0
}

/// Snapshot `(TrackedSampledTexture, Other)` adopted committed DEFAULT entries `(res, bytes)` on
/// `device` under one lock acquisition for periodic dead-memory reporting.
pub(in crate::hle::d3d12x) fn committed_default_entries_pair(
    device: usize,
) -> (Vec<(usize, u64)>, Vec<(usize, u64)>) {
    if device == 0 || !COMMITTED_DEFAULT_ACTIVE.load(Ordering::Acquire) {
        return (Vec::new(), Vec::new());
    }
    let Some(t) = COMMITTED_DEFAULT.lock().unwrap().as_ref().map(|t| {
        let mut tracked = Vec::new();
        let mut other = Vec::new();
        for (&res, &(dev, bytes, owner)) in &t.by_res {
            if dev != device {
                continue;
            }
            match owner {
                CommittedOwner::TrackedSampledTexture => tracked.push((res, bytes)),
                CommittedOwner::Other => other.push((res, bytes)),
                _ => {}
            }
        }
        (tracked, other)
    }) else {
        return (Vec::new(), Vec::new());
    };
    t
}

/// Live video-memory bytes of depth/stencil UAV twins and their stencil copy buffers for `device`.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn depth_twin_bytes_for(device: usize) -> u64 {
    committed_default_bytes_for(device, CommittedOwner::DepthTwin)
}

/// Live video-memory bytes of all adopted committed DEFAULT resources not owned by a dedicated row.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn other_committed_default_bytes_for(device: usize) -> u64 {
    committed_default_bytes_for(device, CommittedOwner::Other)
}

/// Immutable native `ID3D12Resource::GetDesc` dimension check (zero UCL locks). Only textures
/// can ever be registered in `title_textures::PENDING_REMAPS`, so buffer Releases skip that gate.
unsafe fn is_texture_native(this: *mut c_void) -> bool {
    let mut desc = std::mem::MaybeUninit::<D3D12_RESOURCE_DESC>::zeroed();
    let f: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC =
        std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Resource", "GetDesc")));
    f(this, desc.as_mut_ptr());
    desc.assume_init().Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
}

/// Per-resource-shard probe locks serializing the `AddRef` + `Release` probe in `res_release`
/// (matching `PSO_RELEASE_LOCKS`) so concurrent releases of the last two adopted references
/// never race `!last` to 0 and destroy the native object before `DESC_CACHE` eviction.
static RES_RELEASE_PROBE_LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

thread_local! {
    /// Bitmask of `RES_RELEASE_PROBE_LOCKS` shards currently held by this thread (bit `i` = shard
    /// `i`). Prevents self-deadlock if a `!last` native `Release()` hits 0 via an unhooked ref and
    /// runs a `SetPrivateDataInterface` destructor that calls `Release()` on another adopted
    /// resource hashing to the same shard.
    static IN_RES_RELEASE_PROBE_SHARDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

struct ResReleaseProbeGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    bit: u64,
}

impl Drop for ResReleaseProbeGuard {
    fn drop(&mut self) {
        IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.set(c.get() & !self.bit));
    }
}

/// Lock `RES_RELEASE_PROBE_LOCKS[shard]` unless this thread already holds `shard` (re-entrant
/// same-thread `res_release` inside a destructor), returning `None` on re-entry so the caller
/// skips re-locking and falls back to conservative `DESC_CACHE` eviction.
fn lock_res_release_probe_shard(shard: usize) -> Option<ResReleaseProbeGuard> {
    debug_assert!(shard < RES_RELEASE_PROBE_LOCKS.len());
    let bit = 1u64 << shard;
    if IN_RES_RELEASE_PROBE_SHARDS.with(|c| (c.get() & bit) != 0) {
        return None;
    }
    let lock = RES_RELEASE_PROBE_LOCKS[shard]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.set(c.get() | bit));
    Some(ResReleaseProbeGuard { _lock: lock, bit })
}

pub(super) unsafe extern "system" fn res_release(this: *mut c_void) -> u32 {
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 2));
    // Immutable native GetDesc dimension check outside all UCL mutexes: only textures can ever
    // live in `title_textures::PENDING_REMAPS`, so buffer Releases skip that lifetime gate.
    let is_tex_for_pending =
        super::super::vram::local_budget_any_active() && is_texture_native(this);
    // When opt-in SRV tracking is active, exclude a future resource lease before the native
    // object can die. This is not the descriptor-write gate: descriptor hooks keep that across
    // driver calls which may make a temporary, non-final Release here.
    let mut tracked_srv_lifetime = super::super::vram::lock_tracked_srv_lifetime();
    let mut owed_buffer_lifetime = super::super::sparse::lock_owed_buffer_lifetime(this as usize);
    #[cfg(test)]
    if is_tex_for_pending {
        if let Some(hook) = TEST_RES_RELEASE_BEFORE_PENDING_GATE.with(|c| c.borrow_mut().take()) {
            hook(this as usize);
        }
    }
    let mut pending_tex_remap_lifetime = if is_tex_for_pending {
        super::super::title_textures::lock_pending_remap_lifetime()
    } else {
        None
    };
    let mut page_target_lifetime = super::super::vram::lock_page_target_lifetime(this as usize);
    let mut native_depth_uav_lifetime = super::super::depth_uav::lock_native_lifetime(this as usize);
    let mut uma_buffer_lifetime = lock_uma_buffer_lifetime(this as usize);
    #[cfg(test)]
    if is_tex_for_pending {
        if let Some(hook) = TEST_RES_RELEASE_AFTER_PENDING_GATE.with(|c| c.borrow_mut().take()) {
            hook(this as usize);
        }
    }
    let add: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 1));
    // Whether this is the last reference shows in the count after an AddRef of our own and its
    // Release: 1 is ours alone. Serializing this probe per resource shard ensures concurrent
    // releases of the last two adopted references observe `!last` (`n >= 1`) followed by
    // `last == true` while `rc == 1` is still alive, so UCL's side tables and `DESC_CACHE` are
    // cleared strictly before address reuse without evicting `DESC_CACHE` on non-final releases.
    // The last reference is kept until the queues are past the work in flight (`late_release`);
    // its tiles are unpinned and its views made null views when it really goes.
    let (last, n, pc_va_ticket, depth_uav_ticket) = {
        let shard = super::super::sharded::part(this as usize, RES_RELEASE_PROBE_LOCKS.len());
        let _probe = lock_res_release_probe_shard(shard);
        let reentrant = _probe.is_none();
        add(this);
        let last = f(this) == 1;
        if last {
            (true, 0, None, None)
        } else {
            let pc_va_ticket = pc_buffer_va_ticket(this as usize);
            let depth_uav_ticket = super::super::depth_uav::release_ticket(this as usize);
            if reentrant {
                // Re-entrant same-shard `res_release` (e.g. inside a `SetPrivateDataInterface`
                // destructor): skipped re-locking `RES_RELEASE_PROBE_LOCKS[shard]` to prevent
                // self-deadlock, so conservatively evict `DESC_CACHE` before native decrement.
                super::super::barrier_groups::evict_desc_cache(this as usize);
            }
            (false, f(this), pc_va_ticket, depth_uav_ticket)
        }
    };
    let held = last && super::super::late_release::enabled();
    let mut pinned = false;
    let mut committed_default: Option<(usize, u64)> = None;
    let mut deferred_real: Option<(ID3D12Resource, usize, u64)> = None;
    if last || n == 0 {
        // Evict cached texture desc (and bump `FORGET_GEN`) on final release (while `rc == 1`
        // keeps the native object alive on `last`, or immediately before cleanup locks if an
        // unhooked ref raced `!last` to 0); `barrier_groups::forget` below also clears `LAST` and
        // `Uncacheable` before `late_release` or native destruction. Non-final (`!last && n > 0`)
        // releases outside same-shard re-entry keep `DESC_CACHE` intact.
        super::super::barrier_groups::evict_desc_cache(this as usize);
    }
    #[cfg(test)]
    if !last && n == 0 {
        if let Some(hook) = TEST_RES_RELEASE_AFTER_DECREMENT.with(|c| c.take()) {
            hook(this as usize);
        }
    }
    if n == 0 {
        // Remove lease candidates while Release is still serialized, then leave the lifetime
        // gate before the independent sparse/page/arena cleanup locks below. Do not wait for the
        // global descriptor-write gate here: an unrelated hook may hold it while a driver call
        // makes a temporary Release that waits for this lifetime gate. Any lease already returned
        // owns a strong resource reference and therefore prevents this logical zero.
        super::super::vram::forget_tracked_after_resource_release(
            this as usize, tracked_srv_lifetime.as_ref(),
        );
        super::super::sparse::forget_owed_buffer_locked(this as usize, owed_buffer_lifetime.as_mut());
        super::super::title_textures::forget_pending_remap_locked(
            this as usize,
            pending_tex_remap_lifetime.as_mut(),
        );
        super::super::vram::forget_page_target_after_release(
            this as usize,
            page_target_lifetime.as_ref(),
        );
        super::super::depth_uav::forget_native_after_release(
            this as usize,
            native_depth_uav_lifetime.as_ref(),
            last,
            depth_uav_ticket,
        );
        let gone = take_uma_buffer_locked(this as usize, uma_buffer_lifetime.as_mut(), held);
        drop(uma_buffer_lifetime.take());
        drop(native_depth_uav_lifetime.take());
        drop(page_target_lifetime.take());
        drop(pending_tex_remap_lifetime.take());
        drop(owed_buffer_lifetime.take());
        drop(tracked_srv_lifetime.take());
        // (a held one's views when `late_release` lets it go)
        if !held {
            let _ = resource_ending(this as usize);
        }
        if let Some(s) = UNMAPPABLE.lock().unwrap().as_mut() {
            s.remove(&(this as usize));
        }
        super::super::device_x::forget_promoted_srgb(this as usize);
        if let Some(s) = SPARSE_READBACK.lock().unwrap().as_mut() {
            s.remove(&(this as usize));
        }
        if let Some(s) = RESERVED.lock().unwrap().as_mut() {
            s.remove(&(this as usize));
        }
        if let Some(m) = BUFFER_DELTA.lock().unwrap().as_mut() {
            m.remove(&(this as usize));
        }
        if let Some(m) = TITLE_ADDRESS.lock().unwrap().as_mut() {
            m.remove(&(this as usize));
        }
        if last {
            forget_pc_buffer_va(this as usize);
        } else if let Some(expected_gen) = pc_va_ticket {
            forget_pc_buffer_va_gen(this as usize, expected_gen);
        }
        let had_private_data = PRIVATE_DATA.lock().unwrap().as_mut().is_some_and(|s| s.remove(&(this as usize)));
        // (a held placed buffer still maps its tiles: unpinned by `late_release` when it lets it go)
        if !held {
            super::super::sparse::forget_buffer(this as usize);
        }
        committed_default = take_committed_default(this as usize);
        exclude_committed_non_default(this as usize);
        if !held {
            super::super::vram::forget_committed_texture(this as usize);
        } else {
            super::super::vram::mark_committed_texture_retiring(this as usize);
        }
        super::super::vram::forget_castable_primary(this as usize);
        deferred_real = super::super::vram::forget_deferred_with_bytes(this as usize);
        super::super::vram::untrack_live_l0_resource(this as usize);
        let recycle = super::super::vram::forget_for_recycle(this as usize, held);
        // (a held one is gone when `late_release` lets it go)
        if !held {
            super::super::placements::gone(this as usize);
            super::super::small_tex::gone(this as usize);
        }
        if last {
            super::super::depth_uav::forget(this as usize);
        } else if let Some(expected_gen) = depth_uav_ticket {
            super::super::depth_uav::forget_gen(this as usize, expected_gen);
        }
        super::super::barrier_groups::forget(this as usize);
        let final_state = super::super::title_textures::forget(this as usize);
        super::super::lut3d::forget(this as usize);
        super::super::tiny_uav_probe::forget_resource(this as usize);
        super::super::hdr_target_scan::forget_resource(this as usize);
        if !had_private_data {
            if let (Some(info), Some(state)) = (recycle, final_state) {
                super::super::vram::park_recyclable(this as usize, info, state.0 as u32);
            }
        }
        // a buffer may be over a heap of pages that are freed next; a texture, and a buffer of UCL's
        // in video memory (or over a GPU view's tiles), is not
        let texture = held && ID3D12Resource::from_raw_borrowed(&this).is_some_and(|r| r.GetDesc().Dimension != D3D12_RESOURCE_DIMENSION_BUFFER);
        let in_video_memory = gone.as_ref().is_some_and(|b| crate::gpu::uma::get().is_some_and(|u| u.shadowed() || u.is_sparse(b.0) || u.is_view(b.0)));
        pinned = !texture && !in_video_memory;
        if let (Some((p, _, true)), Some(u)) = (gone, crate::gpu::uma::get()) {
            if u.is_sparse(p) {
                super::super::sparse::free(p);
            } else {
                u.free(p);
            }
        }
    }
    drop(uma_buffer_lifetime.take());
    drop(native_depth_uav_lifetime.take());
    drop(page_target_lifetime.take());
    drop(pending_tex_remap_lifetime.take());
    drop(owed_buffer_lifetime.take());
    drop(tracked_srv_lifetime.take());
    if held {
        super::super::late_release::hold_resource_with_backing(
            this as usize,
            pinned,
            committed_default,
            deferred_real,
        );
    } else {
        let scratch = if n == 0 { dispatch_chain::scratch_gone_before(this as usize) } else { None };
        if last {
            // (`UCL_LATE_RELEASE=0`: it goes now)
            f(this);
        }
        if let Some(bytes) = scratch {
            dispatch_chain::scratch_gone_after(bytes);
        }
        if let Some((r, _, _)) = deferred_real {
            super::super::vram::forget_retiring_deferred_fallback(r.as_raw() as usize);
            super::super::small_tex::gone(r.as_raw() as usize);
            drop(r);
        }
    }
    n
}

/// The PC resource `res` is destroyed next: its views in the shared view heap become null views
/// first (`console_heap::resource_gone`), so that a T# the title kept of it reads zeros instead
/// of an unmapped address. Returns the number of shared-heap descriptors nulled and logs at the
/// first 16 resources that had any and at powers of two.
pub(in crate::hle::d3d12x) fn resource_ending(res: usize) -> usize {
    super::super::device_x::forget_promoted_srgb(res);
    let n = super::super::console_heap::resource_gone(res);
    if n == 0 {
        return 0;
    }
    static RELEASES: AtomicU64 = AtomicU64::new(0);
    static NULLED: AtomicU64 = AtomicU64::new(0);
    let total = NULLED.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
    let k = RELEASES.fetch_add(1, Ordering::Relaxed) + 1;
    if k <= 16 || k.is_power_of_two() {
        crate::xlog_info!("D3D12.X: {total} descriptors of destroyed resources set to null views so far ({k} resources)");
    }
    n
}

/// Live native PC buffer GPU virtual address ranges (non-UMA buffers whose real PC GPU VA may
/// be passed straight through to the PC command list). Keyed by resource pointer so aliased
/// placed buffers on the same heap stay tracked independently until each resource is released.
///
/// Intervals are partitioned into power-of-two length buckets (`bucket = bytes.ilog2()`), indexed
/// by `non_empty` bitmask:
/// - `insert` / `remove`: O(log N), clearing the bucket bit in O(1) when a bucket empties (never
///   rescanning other buckets).
/// - `room_at(va, needed)`: visits only active buckets from largest down, searching each bucket in
///   `[va - (2^(b+1) - 1), va]` (at most a handful of entries per bucket regardless of a huge
///   buffer in another size class) and stops immediately once a live buffer covers `needed` bytes.
struct PcBufferVas {
    /// resource pointer -> `(insertion_generation, start_va, end_va, overlaps_mirror)`
    by_res: HashMap<usize, (u64, u64, u64, bool)>,
    next_gen: u64,
    buckets: [std::collections::BTreeMap<(u64, u64), u32>; 64],
    non_empty: u64,
    /// Span `[lo, hi)` of global UMA windows when `uma_overlap` was last synchronized.
    uma_span_seen: Option<(u64, u64)>,
    /// Number of currently tracked PC buffers intersecting `uma_span_seen`.
    uma_overlap: usize,
    /// Append-only mirrored title CPU ranges `[start, end)`, maintained as sorted disjoint
    /// coalesced intervals so overlap queries are O(log M).
    mirror_ranges: Vec<(u64, u64)>,
    /// Number of currently tracked PC buffers intersecting at least one entry in `mirror_ranges`.
    mirror_overlap: usize,
}

impl Default for PcBufferVas {
    fn default() -> Self {
        Self {
            by_res: HashMap::new(),
            next_gen: 0,
            buckets: std::array::from_fn(|_| std::collections::BTreeMap::new()),
            non_empty: 0,
            uma_span_seen: None,
            uma_overlap: 0,
            mirror_ranges: Vec::new(),
            mirror_overlap: 0,
        }
    }
}

fn global_uma_span() -> Option<(u64, u64)> {
    let u = crate::gpu::uma::existing()?;
    let n = u.shader_windows();
    if n == 0 {
        return None;
    }
    let mut lo = u64::MAX;
    let mut hi = 0u64;
    for k in 0..n {
        let (base, len) = u.window(k);
        if len == 0 {
            continue;
        }
        lo = lo.min(base as u64);
        hi = hi.max((base as u64).saturating_add(len as u64));
    }
    (lo < hi).then_some((lo, hi))
}

fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

impl PcBufferVas {
    fn bucket_of(bytes: u64) -> usize {
        bytes.ilog2() as usize
    }

    fn sync_bounds(&self) {
        let mut min_va = u64::MAX;
        let mut max_end = 0u64;
        let mut mask = self.non_empty;
        while mask != 0 {
            let b = 63 - mask.leading_zeros() as usize;
            mask &= !(1u64 << b);
            if let Some((&(start, _), _)) = self.buckets[b].first_key_value() {
                min_va = min_va.min(start);
            }
            if let Some((&(last_start, _), _)) = self.buckets[b].last_key_value() {
                let max_span = if b >= 63 { u64::MAX } else { (1u64 << (b + 1)) - 1 };
                max_end = max_end.max(last_start.saturating_add(max_span));
            }
        }
        PC_BUFFER_VA_MIN.store(min_va, Ordering::Release);
        PC_BUFFER_VA_MAX_END.store(max_end, Ordering::Release);
    }

    fn sync_uma_span(&mut self) {
        let cur = global_uma_span();
        if cur != self.uma_span_seen {
            self.uma_span_seen = cur;
            self.uma_overlap = match cur {
                Some((lo, hi)) => self.by_res.values().filter(|&&(_, s, e, _)| ranges_overlap(s, e, lo, hi)).count(),
                None => 0,
            };
        }
        PC_BUFFER_VA_IN_UMA_COUNT.store(self.uma_overlap, Ordering::Release);
        PC_BUFFER_VA_UMA_READY.store(self.uma_span_seen.is_some(), Ordering::Release);
    }

    fn overlaps_any_mirror(&self, va: u64, end: u64) -> bool {
        if va >= end {
            return false;
        }
        let idx = self.mirror_ranges.partition_point(|&(ms, _)| ms < end);
        idx > 0 && self.mirror_ranges[idx - 1].1 > va
    }

    /// Insert `[start, end)` into the sorted disjoint `mirror_ranges` index, merging any
    /// overlapping or adjacent intervals. Returns `false` if `[start, end)` was already wholly
    /// covered by an existing interval.
    fn insert_mirror_range(&mut self, start: u64, end: u64) -> bool {
        let first = self.mirror_ranges.partition_point(|&(_, me)| me < start);
        if first < self.mirror_ranges.len() && self.mirror_ranges[first].0 <= start && self.mirror_ranges[first].1 >= end {
            return false;
        }
        let last = first + self.mirror_ranges[first..].partition_point(|&(ms, _)| ms <= end);
        if first < last {
            let merged_start = start.min(self.mirror_ranges[first].0);
            let merged_end = end.max(self.mirror_ranges[last - 1].1);
            self.mirror_ranges.splice(first..last, [(merged_start, merged_end)]);
        } else {
            self.mirror_ranges.insert(first, (start, end));
        }
        true
    }

    fn note_mirror_range(&mut self, start: u64, end: u64) {
        if start >= end || !self.insert_mirror_range(start, end) {
            return;
        }
        if self.mirror_overlap < self.by_res.len() {
            for &mut (_, s, e, ref mut in_mirror) in self.by_res.values_mut() {
                if !*in_mirror && ranges_overlap(s, e, start, end) {
                    *in_mirror = true;
                    self.mirror_overlap += 1;
                }
            }
            PC_BUFFER_VA_IN_MIRROR_COUNT.store(self.mirror_overlap, Ordering::Release);
        }
    }

    fn insert(&mut self, res: usize, va: u64, bytes: u64) -> Option<u64> {
        if res == 0 || va == 0 || bytes == 0 {
            return None;
        }
        let end = va.checked_add(bytes)?;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let gen = self.next_gen;
        let in_mirror = self.overlaps_any_mirror(va, end);
        if let Some((_, old_va, old_end, old_in_mirror)) = self.by_res.insert(res, (gen, va, end, in_mirror)) {
            self.dec_interval((old_va, old_end));
            if let Some((lo, hi)) = self.uma_span_seen {
                if ranges_overlap(old_va, old_end, lo, hi) {
                    self.uma_overlap = self.uma_overlap.saturating_sub(1);
                }
            }
            if old_in_mirror {
                self.mirror_overlap = self.mirror_overlap.saturating_sub(1);
            }
        }
        let b = Self::bucket_of(bytes);
        *self.buckets[b].entry((va, end)).or_insert(0) += 1;
        self.non_empty |= 1u64 << b;
        if let Some((lo, hi)) = self.uma_span_seen {
            if ranges_overlap(va, end, lo, hi) {
                self.uma_overlap += 1;
            }
        }
        if in_mirror {
            self.mirror_overlap += 1;
        }
        self.sync_bounds();
        self.sync_uma_span();
        PC_BUFFER_VA_IN_MIRROR_COUNT.store(self.mirror_overlap, Ordering::Release);
        Some(gen)
    }

    fn remove(&mut self, res: usize) -> bool {
        let Some((_, va, end, in_mirror)) = self.by_res.remove(&res) else {
            return false;
        };
        self.dec_interval((va, end));
        if let Some((lo, hi)) = self.uma_span_seen {
            if ranges_overlap(va, end, lo, hi) {
                self.uma_overlap = self.uma_overlap.saturating_sub(1);
            }
        }
        if in_mirror {
            self.mirror_overlap = self.mirror_overlap.saturating_sub(1);
        }
        self.sync_bounds();
        self.sync_uma_span();
        PC_BUFFER_VA_IN_MIRROR_COUNT.store(self.mirror_overlap, Ordering::Release);
        true
    }

    fn remove_gen(&mut self, res: usize, expected_gen: u64) -> bool {
        if self.by_res.get(&res).is_some_and(|&(g, _, _, _)| g == expected_gen) {
            self.remove(res)
        } else {
            false
        }
    }

    fn dec_interval(&mut self, key: (u64, u64)) {
        let b = Self::bucket_of(key.1 - key.0);
        match self.buckets[b].get_mut(&key) {
            Some(c) if *c > 1 => {
                *c -= 1;
            }
            Some(_) => {
                self.buckets[b].remove(&key);
                if self.buckets[b].is_empty() {
                    self.non_empty &= !(1u64 << b);
                }
            }
            None => {}
        }
    }

    fn room_at(&self, va: u64, needed: u64) -> Option<u64> {
        if va == 0 || self.non_empty == 0 {
            return None;
        }
        let target = needed.max(1);
        let mut mask = self.non_empty;
        let mut best: Option<u64> = None;
        while mask != 0 {
            let b = 63 - mask.leading_zeros() as usize;
            mask &= !(1u64 << b);
            let max_span = if b >= 63 { u64::MAX } else { (1u64 << (b + 1)) - 1 };
            let min_start = va.saturating_sub(max_span);
            for (&(start, end), _) in self.buckets[b].range((min_start, 0)..=(va, u64::MAX)).rev() {
                if va >= start && va < end {
                    let room = end - va;
                    if room >= target {
                        return Some(room);
                    }
                    best = Some(best.map_or(room, |cur| cur.max(room)));
                }
            }
        }
        best
    }
}

static PC_BUFFER_VAS: std::sync::RwLock<Option<PcBufferVas>> = std::sync::RwLock::new(None);
static PC_BUFFER_VA_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PC_BUFFER_VA_MIN: AtomicU64 = AtomicU64::new(u64::MAX);
static PC_BUFFER_VA_MAX_END: AtomicU64 = AtomicU64::new(0);
static PC_BUFFER_VA_IN_UMA_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PC_BUFFER_VA_UMA_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PC_BUFFER_VA_IN_MIRROR_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    static TEST_RES_RELEASE_AFTER_DECREMENT: std::cell::Cell<Option<fn(usize)>> = const { std::cell::Cell::new(None) };
    static TEST_RES_RELEASE_BEFORE_PENDING_GATE: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
    static TEST_RES_RELEASE_AFTER_PENDING_GATE: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_res_release_before_pending_gate(hook: impl FnOnce(usize) + 'static) {
    TEST_RES_RELEASE_BEFORE_PENDING_GATE.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_test_res_release_after_pending_gate(hook: impl FnOnce(usize) + 'static) {
    TEST_RES_RELEASE_AFTER_PENDING_GATE.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

/// Record a live non-UMA PC buffer resource's `[va, va + bytes)` GPU virtual address range.
pub(super) fn note_pc_buffer_va(res: usize, va: u64, bytes: u64) -> Option<u64> {
    if res == 0 || va == 0 || bytes == 0 || va.checked_add(bytes).is_none() {
        return None;
    }
    let mut g = PC_BUFFER_VAS.write().unwrap();
    let table = g.get_or_insert_with(PcBufferVas::default);
    let gen = table.insert(res, va, bytes);
    PC_BUFFER_VA_COUNT.store(table.by_res.len(), Ordering::Release);
    gen
}

/// Snapshot the insertion generation of `res`, if present (used before a non-probed Release).
fn pc_buffer_va_ticket(res: usize) -> Option<u64> {
    if res == 0 || PC_BUFFER_VA_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    PC_BUFFER_VAS.read().unwrap().as_ref()?.by_res.get(&res).map(|&(g, _, _, _)| g)
}

/// Remove a resource from the live PC buffer GPU VA table (on logical release or UMA placement).
/// Checks membership under a shared read lock first so releasing textures or UMA-placed buffers
/// never acquires the write lock or stalls render-thread readers.
pub(super) fn forget_pc_buffer_va(res: usize) {
    if res == 0 || PC_BUFFER_VA_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if !PC_BUFFER_VAS.read().unwrap().as_ref().is_some_and(|t| t.by_res.contains_key(&res)) {
        return;
    }
    let mut g = PC_BUFFER_VAS.write().unwrap();
    if let Some(table) = g.as_mut() {
        if table.remove(res) {
            PC_BUFFER_VA_COUNT.store(table.by_res.len(), Ordering::Release);
        }
    }
}

/// Remove `res` only if its tracked insertion generation still matches `expected_gen` (avoids
/// stripping a replacement resource that reused both the COM address and the same VA range after
/// a concurrent final Release).
fn forget_pc_buffer_va_gen(res: usize, expected_gen: u64) {
    if res == 0 || PC_BUFFER_VA_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if !PC_BUFFER_VAS.read().unwrap().as_ref().is_some_and(|t| t.by_res.get(&res).is_some_and(|&(g, _, _, _)| g == expected_gen)) {
        return;
    }
    let mut g = PC_BUFFER_VAS.write().unwrap();
    if let Some(table) = g.as_mut() {
        if table.remove_gen(res, expected_gen) {
            PC_BUFFER_VA_COUNT.store(table.by_res.len(), Ordering::Release);
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pc_buffer_va_test_replace_and_forget_stale(key: usize, va: u64, bytes: u64) -> (Option<u64>, Option<u64>) {
    let old_gen = note_pc_buffer_va(key, va, bytes).expect("first insert");
    let _new_gen = note_pc_buffer_va(key, va, bytes).expect("replacement insert at same key and range");
    forget_pc_buffer_va_gen(key, old_gen);
    let after_stale = live_pc_buffer_room(va, bytes);
    forget_pc_buffer_va(key);
    let after_real = live_pc_buffer_room(va, bytes);
    (after_stale, after_real)
}

/// Drive the real `res_release` non-`last` path on a fake adopted COM resource. When `replace` is
/// true, injects a replacement `PC_BUFFER_VAS` generation at the same COM pointer and VA range
/// between the ticket snapshot and `forget_pc_buffer_va_gen` (verifying the stale ticket keeps the
/// replacement). When `replace` is false, verifies the matching ticket removes the entry.
#[cfg(test)]
unsafe fn run_res_release_non_last_test(va: u64, bytes: u64, replace: bool, before: fn(usize)) -> (Option<u64>, Option<u64>, usize) {
    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        refs: std::sync::atomic::AtomicU32,
        va: u64,
        bytes: u64,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *mut FakeRes)).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let obj = &*(this as *mut FakeRes);
        // First call (probe after AddRef): 3 -> 2 (not last).
        // Second call (actual decrement): simulate concurrent drop to 0.
        let prev = obj.refs.load(Ordering::Relaxed);
        if prev == 3 {
            obj.refs.store(2, Ordering::Relaxed);
            2
        } else {
            obj.refs.store(0, Ordering::Relaxed);
            0
        }
    }
    fn replace_in_table(res: usize) {
        let obj = unsafe { &*(res as *const FakeRes) };
        let _ = note_pc_buffer_va(res, obj.va, obj.bytes);
    }
    let mut orig_vt = [0usize; 8];
    orig_vt[1] = add_ref as usize;
    orig_vt[2] = release as usize;
    let mut ext_vt = [0usize; 9];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let mut obj = FakeRes {
        vt: ext_vt.as_ptr().add(1),
        refs: std::sync::atomic::AtomicU32::new(2),
        va,
        bytes,
    };
    let raw = (&mut obj as *mut FakeRes).cast::<c_void>();
    let _ = note_pc_buffer_va(raw as usize, va, bytes);
    before(raw as usize);
    TEST_RES_RELEASE_AFTER_DECREMENT.with(|c| c.set(replace.then_some(replace_in_table as fn(usize))));
    let _ = res_release(raw);
    TEST_RES_RELEASE_AFTER_DECREMENT.with(|c| c.set(None));
    let after_release = live_pc_buffer_room(va, bytes);
    forget_pc_buffer_va(raw as usize);
    let after_cleanup = live_pc_buffer_room(va, bytes);
    (after_release, after_cleanup, raw as usize)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn test_res_release_stale_ticket(va: u64, bytes: u64) -> (Option<u64>, Option<u64>) {
    let (after_release, after_cleanup, _) = run_res_release_non_last_test(va, bytes, true, |_| {});
    (after_release, after_cleanup)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn test_res_release_non_last_removes(va: u64, bytes: u64) -> Option<u64> {
    run_res_release_non_last_test(va, bytes, false, |_| {}).0
}

/// The last two releases at once (`!last`, then 0) of a retired split scratch: whether its
/// retired entry still waits afterwards (it must not: `res_release` is its only Release hook then).
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn test_res_release_concurrent_last_leaves_scratch_pending(va: u64, bytes: u64) -> bool {
    let (_, _, raw) = run_res_release_non_last_test(va, bytes, false, |raw| dispatch_chain::retire_for_test(raw, 4096));
    dispatch_chain::retired_pending_for_test(raw)
}

/// Record a newly created title-CPU mirror range `[start, end)` so mirror-path collision probes
/// (`live_pc_buffer_room_in_mirror`) exit in atomic loads whenever no tracked PC buffer intersects
/// any mirrored CPU range.
pub(in crate::hle::d3d12x) fn note_mirror_va_range(start: u64, end: u64) {
    if start >= end {
        return;
    }
    let mut g = PC_BUFFER_VAS.write().unwrap();
    g.get_or_insert_with(PcBufferVas::default).note_mirror_range(start, end);
}

/// Record an adopted `ID3D12Resource`'s native PC GPU VA if it is a non-empty non-UMA buffer.
/// Must be called while the object still carries its native PC vtable.
pub(super) unsafe fn note_adopted_pc_buffer(obj: *mut c_void) {
    if console_buffer(obj as usize).is_some() {
        return;
    }
    let Some(r) = ID3D12Resource::from_raw_borrowed(&obj) else {
        return;
    };
    let d = r.GetDesc();
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || d.Width == 0 {
        return;
    }
    let va = r.GetGPUVirtualAddress();
    if va != 0 {
        let _ = note_pc_buffer_va(obj as usize, va, d.Width);
    }
}

/// Remaining bytes from `va` to the end of a live non-UMA PC buffer covering `va` (stopping once a
/// buffer covers at least `needed` bytes), or `None` if no live PC buffer contains `va`.
pub(in crate::hle::d3d12x) fn live_pc_buffer_room(va: u64, needed: u64) -> Option<u64> {
    if va == 0 || PC_BUFFER_VA_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    if va < PC_BUFFER_VA_MIN.load(Ordering::Acquire) || va >= PC_BUFFER_VA_MAX_END.load(Ordering::Acquire) {
        return None;
    }
    PC_BUFFER_VAS.read().unwrap().as_ref()?.room_at(va, needed)
}

/// Collision-probe variant of `live_pc_buffer_room` for addresses already matched as live title
/// UMA addresses: exits in atomic loads with zero lock or bucket scan whenever no tracked PC
/// buffer intersects the UMA windows' numeric range or covers `va`.
pub(in crate::hle::d3d12x) fn live_pc_buffer_room_in_uma(va: u64, needed: u64) -> Option<u64> {
    if va == 0 || PC_BUFFER_VA_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    if PC_BUFFER_VA_UMA_READY.load(Ordering::Acquire) && PC_BUFFER_VA_IN_UMA_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    if va < PC_BUFFER_VA_MIN.load(Ordering::Acquire) || va >= PC_BUFFER_VA_MAX_END.load(Ordering::Acquire) {
        return None;
    }
    PC_BUFFER_VAS.read().unwrap().as_ref()?.room_at(va, needed)
}

/// Collision-probe variant of `live_pc_buffer_room` for addresses matched in `MIRRORS`: exits in
/// atomic loads with zero lock or bucket scan whenever no tracked PC buffer intersects any
/// mirrored title CPU range.
pub(in crate::hle::d3d12x) fn live_pc_buffer_room_in_mirror(va: u64, needed: u64) -> Option<u64> {
    if va == 0 || PC_BUFFER_VA_COUNT.load(Ordering::Acquire) == 0 || PC_BUFFER_VA_IN_MIRROR_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    if va < PC_BUFFER_VA_MIN.load(Ordering::Acquire) || va >= PC_BUFFER_VA_MAX_END.load(Ordering::Acquire) {
        return None;
    }
    PC_BUFFER_VAS.read().unwrap().as_ref()?.room_at(va, needed)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pc_buffer_va_count_for_test() -> usize {
    PC_BUFFER_VA_COUNT.load(Ordering::Acquire)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pc_buffer_va_in_uma_count_for_test() -> usize {
    PC_BUFFER_VA_IN_UMA_COUNT.load(Ordering::Acquire)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pc_buffer_va_in_mirror_count_for_test() -> usize {
    PC_BUFFER_VA_IN_MIRROR_COUNT.load(Ordering::Acquire)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pc_buffer_va_mirror_range_count_for_test() -> usize {
    PC_BUFFER_VAS.read().unwrap().as_ref().map_or(0, |t| t.mirror_ranges.len())
}

#[cfg(test)]
pub(in crate::hle::d3d12x) struct TestPcBufferVaGuard {
    key: usize,
}

#[cfg(test)]
impl TestPcBufferVaGuard {
    pub(in crate::hle::d3d12x) fn new(va: u64, bytes: u64) -> Self {
        static NEXT_KEY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let key = NEXT_KEY.fetch_sub(1, Ordering::Relaxed);
        let _ = note_pc_buffer_va(key, va, bytes);
        Self { key }
    }

    pub(in crate::hle::d3d12x) fn replace(&self, va: u64, bytes: u64) {
        let _ = note_pc_buffer_va(self.key, va, bytes);
    }
}

#[cfg(test)]
impl Drop for TestPcBufferVaGuard {
    fn drop(&mut self) {
        forget_pc_buffer_va(self.key);
    }
}

#[cfg(test)]
mod desc_cache_release_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use std::sync::atomic::AtomicBool;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    fn sample_tex_desc(mips: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: mips,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        }
    }

    #[test]
    fn res_release_keeps_desc_cache_on_non_last_and_evicts_before_final_zero() {
        const CHILD: &str = "UCL_TEST_RES_RELEASE_DESC_CACHE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::real::resource_calls::desc_cache_release_tests::res_release_keeps_desc_cache_on_non_last_and_evicts_before_final_zero",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("UCL_LATE_RELEASE", "0")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert!(!super::super::super::late_release::enabled());

        #[repr(C)]
        struct FakeTex {
            vt: *const usize,
            refs: AtomicUsize,
            evicted_before_zero: AtomicBool,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const FakeTex)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let f = &*(this as *const FakeTex);
            let left = f.refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1;
            if left == 0 {
                // Probe DESC_CACHE at the exact moment native refcount reaches 0:
                // must already be evicted (query must run) so unadopted reuse cannot see stale desc.
                let mut queried = false;
                let _ = super::super::super::barrier_groups::resolve_tex_desc(
                    this as usize,
                    || false,
                    || {
                        queried = true;
                        Some(sample_tex_desc(3))
                    },
                );
                f.evicted_before_zero.store(queried, Ordering::SeqCst);
            }
            left
        }
        unsafe extern "system" fn get_desc(_this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
            out.write(sample_tex_desc(2));
            out
        }

        let mut orig = [0usize; 16];
        orig[1] = add_ref as usize;
        orig[2] = release as usize;
        orig[pc_slot!("ID3D12Resource", "GetDesc")] = get_desc as usize;
        let mut ext = vec![0usize; 17];
        ext[0] = orig.as_ptr() as usize;
        ext[1..].copy_from_slice(&orig);
        let fake = Box::new(FakeTex {
            vt: unsafe { ext.as_ptr().add(1) },
            refs: AtomicUsize::new(3),
            evicted_before_zero: AtomicBool::new(false),
        });
        let raw = &*fake as *const FakeTex as *mut c_void;
        let addr = raw as usize;

        super::super::super::barrier_groups::forget(addr);
        let d = super::super::super::barrier_groups::resolve_tex_desc(
            addr,
            || true,
            || Some(sample_tex_desc(5)),
        )
        .expect("initial populate");
        assert_eq!(d.mips, 5);

        // Non-final Releases (3 -> 2 -> 1) must preserve DESC_CACHE.
        unsafe {
            assert_eq!(res_release(raw), 2);
            let hit1 = super::super::super::barrier_groups::resolve_tex_desc(
                addr,
                || panic!("non-last Release 3->2 must keep DESC_CACHE"),
                || panic!("non-last Release 3->2 must keep DESC_CACHE"),
            )
            .expect("cached hit after 3->2");
            assert_eq!(hit1.mips, 5);

            assert_eq!(res_release(raw), 1);
            let hit2 = super::super::super::barrier_groups::resolve_tex_desc(
                addr,
                || panic!("non-last Release 2->1 must keep DESC_CACHE"),
                || panic!("non-last Release 2->1 must keep DESC_CACHE"),
            )
            .expect("cached hit after 2->1");
            assert_eq!(hit2.mips, 5);

            // Final Release (1 -> 0) must evict DESC_CACHE BEFORE native refcount hits 0.
            assert_eq!(res_release(raw), 0);
        }
        assert_eq!(fake.refs.load(Ordering::SeqCst), 0);
        assert!(
            fake.evicted_before_zero.load(Ordering::SeqCst),
            "DESC_CACHE must be evicted strictly before native refcount reaches 0"
        );
        let mut requeried = false;
        let fresh = super::super::super::barrier_groups::resolve_tex_desc(
            addr,
            || false,
            || {
                requeried = true;
                Some(sample_tex_desc(7))
            },
        )
        .expect("post-release lookup");
        assert!(requeried && fresh.mips == 7);
        super::super::super::barrier_groups::forget(addr);
    }

    #[test]
    fn concurrent_last_two_res_releases_serialize_and_evict_desc_cache_before_zero() {
        const CHILD: &str = "UCL_TEST_RES_RELEASE_CONCURRENT_DESC_CACHE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::real::resource_calls::desc_cache_release_tests::concurrent_last_two_res_releases_serialize_and_evict_desc_cache_before_zero",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("UCL_LATE_RELEASE", "0")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert!(!super::super::super::late_release::enabled());

        #[repr(C)]
        struct FakeTex {
            vt: *const usize,
            refs: AtomicUsize,
            evicted_before_zero: AtomicBool,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const FakeTex)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let f = &*(this as *const FakeTex);
            let left = f.refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1;
            if left == 0 {
                let mut queried = false;
                let _ = super::super::super::barrier_groups::resolve_tex_desc(
                    this as usize,
                    || false,
                    || {
                        queried = true;
                        Some(sample_tex_desc(9))
                    },
                );
                f.evicted_before_zero.store(queried, Ordering::SeqCst);
            }
            left
        }
        unsafe extern "system" fn get_desc(_this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
            out.write(sample_tex_desc(2));
            out
        }

        let mut orig = [0usize; 16];
        orig[1] = add_ref as usize;
        orig[2] = release as usize;
        orig[pc_slot!("ID3D12Resource", "GetDesc")] = get_desc as usize;
        let mut ext = vec![0usize; 17];
        ext[0] = orig.as_ptr() as usize;
        ext[1..].copy_from_slice(&orig);

        for _ in 0..64 {
            let fake = Box::new(FakeTex {
                vt: unsafe { ext.as_ptr().add(1) },
                refs: AtomicUsize::new(2),
                evicted_before_zero: AtomicBool::new(false),
            });
            let addr = &*fake as *const FakeTex as usize;
            super::super::super::barrier_groups::forget(addr);
            let _ = super::super::super::barrier_groups::resolve_tex_desc(
                addr,
                || true,
                || Some(sample_tex_desc(4)),
            );
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let b2 = std::sync::Arc::clone(&barrier);
            let t = std::thread::spawn(move || {
                b2.wait();
                unsafe { res_release(addr as *mut c_void) }
            });
            barrier.wait();
            let r1 = unsafe { res_release(addr as *mut c_void) };
            let r2 = t.join().unwrap();
            let mut results = [r1, r2];
            results.sort_unstable();
            assert_eq!(results, [0, 1], "serialized concurrent releases must yield (0, 1)");
            assert_eq!(fake.refs.load(Ordering::SeqCst), 0);
            assert!(
                fake.evicted_before_zero.load(Ordering::SeqCst),
                "concurrent double-Release must still evict DESC_CACHE before native refcount hits 0"
            );
            super::super::super::barrier_groups::forget(addr);
        }
    }

    #[test]
    fn res_release_probe_shard_guard_handles_reentry_and_restores_on_unwind() {
        let shard = 17usize;
        let other_shard = 18usize;
        assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 0);

        {
            let g1 = lock_res_release_probe_shard(shard).expect("first lock on shard");
            assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 1u64 << shard);
            assert!(
                lock_res_release_probe_shard(shard).is_none(),
                "re-entrant lock on same shard must return None without deadlocking"
            );
            {
                let g2 = lock_res_release_probe_shard(other_shard).expect("distinct shard still locks");
                assert_eq!(
                    IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()),
                    (1u64 << shard) | (1u64 << other_shard)
                );
                drop(g2);
            }
            assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 1u64 << shard);
            drop(g1);
        }
        assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 0);

        // Unwind safety: panicking while holding the guard must clear its TLS bit and unlock.
        let panicked = std::panic::catch_unwind(|| {
            let _g = lock_res_release_probe_shard(shard).expect("lock before panic");
            assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 1u64 << shard);
            panic!("simulated unwind inside probe");
        });
        assert!(panicked.is_err());
        assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 0);
        assert!(lock_res_release_probe_shard(shard).is_some(), "shard lock must be usable after unwind");
        assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 0);
    }

    #[test]
    fn res_release_same_shard_reentrant_destructor_avoids_deadlock_and_evicts_desc_cache() {
        const CHILD: &str = "UCL_TEST_RES_RELEASE_REENTRANT_DESC_CACHE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::d3d12x::real::resource_calls::desc_cache_release_tests::res_release_same_shard_reentrant_destructor_avoids_deadlock_and_evicts_desc_cache",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("UCL_LATE_RELEASE", "0")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert!(!super::super::super::late_release::enabled());

        #[repr(C)]
        struct ReentrantTex {
            vt: *const usize,
            refs: AtomicUsize,
            /// Non-zero on outer resource A: when A's `!last` decrement simulates an unhooked ref
            /// dropping to 0, its destructor re-enters `res_release(nested_b)` on the SAME shard.
            nested_b: AtomicUsize,
            nested_returned: AtomicUsize,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const ReentrantTex)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let obj = &*(this as *const ReentrantTex);
            let nested = obj.nested_b.load(Ordering::SeqCst);
            if nested != 0 {
                // Outer A: probe (3 -> 2), then actual decrement simulates unhooked race to 0 and
                // runs SetPrivateDataInterface destructor calling res_release(B) on the same shard.
                let prev = obj.refs.load(Ordering::SeqCst);
                if prev == 3 {
                    obj.refs.store(2, Ordering::SeqCst);
                    return 2;
                }
                obj.refs.store(0, Ordering::SeqCst);
                let b_rc = res_release(nested as *mut c_void);
                obj.nested_returned.store(b_rc as usize, Ordering::SeqCst);
                return 0;
            }
            obj.refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
        }
        unsafe extern "system" fn get_desc(_this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
            out.write(sample_tex_desc(2));
            out
        }

        let mut orig = [0usize; 16];
        orig[1] = add_ref as usize;
        orig[2] = release as usize;
        orig[pc_slot!("ID3D12Resource", "GetDesc")] = get_desc as usize;
        let mut ext = vec![0usize; 17];
        ext[0] = orig.as_ptr() as usize;
        ext[1..].copy_from_slice(&orig);
        let vt = unsafe { ext.as_ptr().add(1) };

        let outer_a = Box::new(ReentrantTex {
            vt,
            refs: AtomicUsize::new(2),
            nested_b: AtomicUsize::new(0),
            nested_returned: AtomicUsize::new(usize::MAX),
        });
        let a_addr = &*outer_a as *const ReentrantTex as usize;
        let target_shard = super::super::super::sharded::part(a_addr, RES_RELEASE_PROBE_LOCKS.len());

        // Allocate candidates until we find a distinct resource B hashing to the exact same shard.
        let mut pool = Vec::new();
        let b_addr = loop {
            let cand = Box::new(ReentrantTex {
                vt,
                refs: AtomicUsize::new(2),
                nested_b: AtomicUsize::new(0),
                nested_returned: AtomicUsize::new(usize::MAX),
            });
            let addr = &*cand as *const ReentrantTex as usize;
            let same = addr != a_addr
                && super::super::super::sharded::part(addr, RES_RELEASE_PROBE_LOCKS.len()) == target_shard;
            pool.push(cand);
            if same {
                break addr;
            }
            assert!(pool.len() < 4096, "failed to find same-shard candidate");
        };
        outer_a.nested_b.store(b_addr, Ordering::SeqCst);

        super::super::super::barrier_groups::forget(a_addr);
        super::super::super::barrier_groups::forget(b_addr);
        let _ = super::super::super::barrier_groups::resolve_tex_desc(a_addr, || true, || Some(sample_tex_desc(3)));
        let _ = super::super::super::barrier_groups::resolve_tex_desc(b_addr, || true, || Some(sample_tex_desc(6)));

        // Must complete without self-deadlock on `target_shard`.
        let a_rc = unsafe { res_release(a_addr as *mut c_void) };
        assert_eq!(a_rc, 0);
        assert_eq!(outer_a.nested_returned.load(Ordering::SeqCst), 1);
        assert_eq!(IN_RES_RELEASE_PROBE_SHARDS.with(|c| c.get()), 0);

        // Both A (`n == 0`) and re-entrant B must have evicted DESC_CACHE.
        let mut queried_a = false;
        let _ = super::super::super::barrier_groups::resolve_tex_desc(
            a_addr,
            || false,
            || {
                queried_a = true;
                Some(sample_tex_desc(8))
            },
        );
        let mut queried_b = false;
        let _ = super::super::super::barrier_groups::resolve_tex_desc(
            b_addr,
            || false,
            || {
                queried_b = true;
                Some(sample_tex_desc(8))
            },
        );
        assert!(queried_a, "outer !last && n == 0 must evict DESC_CACHE");
        assert!(queried_b, "re-entrant same-shard !last release must conservatively evict DESC_CACHE");
        super::super::super::barrier_groups::forget(a_addr);
        super::super::super::barrier_groups::forget(b_addr);
        drop(pool);
    }
}

#[cfg(test)]
mod promoted_srgb_desc_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC,
    };

    #[test]
    fn res_get_desc_and_get_desc1_restore_guest_srgb_for_29_and_91_while_native_stays_typeless() {
        #[repr(C)]
        struct FakeRes {
            vt: *const usize,
            native_fmt: DXGI_FORMAT,
        }
        unsafe extern "system" fn native_get_desc(
            this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC,
        ) -> *mut D3D12_RESOURCE_DESC {
            let fmt = (*(this as *const FakeRes)).native_fmt;
            out.write(D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1280,
                Height: 720,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }
        unsafe extern "system" fn native_get_desc1(
            this: *mut c_void,
            out: *mut D3D12_RESOURCE_DESC1,
        ) -> *mut D3D12_RESOURCE_DESC1 {
            let fmt = (*(this as *const FakeRes)).native_fmt;
            out.write(D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1280,
                Height: 720,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            });
            out
        }

        let iface = layout::chain("ID3D12Resource")
            .into_iter()
            .find(|i| layout::slot(i, "GetDesc1").is_some())
            .expect("ID3D12Resource2 layout with GetDesc1");
        let get_desc_slot = pc_slot!("ID3D12Resource", "GetDesc");
        let get_desc1_slot = layout::slot(iface, "GetDesc1").expect("GetDesc1 slot");
        let nslots = iface.methods.len().max(get_desc1_slot + 1);
        let mut orig = vec![0usize; nslots];
        orig[get_desc_slot] = native_get_desc as usize;
        orig[get_desc1_slot] = native_get_desc1 as usize;
        let mut ext = vec![0usize; nslots + 1];
        ext[0] = orig.as_ptr() as usize;
        ext[1..].copy_from_slice(&orig);
        let vt = unsafe { ext.as_ptr().add(1) };
        let ext_addr = vt as usize;

        struct ClassGuard(usize);
        impl Drop for ClassGuard {
            fn drop(&mut self) {
                CLASSES.write().unwrap_or_else(|e| e.into_inner()).retain(|c| c.ext != self.0);
                EXTS.remove(self.0);
            }
        }
        CLASSES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(Class::synthetic(orig.as_ptr() as usize, Kind::Resource, ext_addr, iface));
        EXTS.insert(ext_addr);
        let _class_guard = ClassGuard(ext_addr);

        for (guest_fmt, native_fmt) in [
            (DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_TYPELESS),
            (DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8A8_TYPELESS),
        ] {
            let fake = Box::new(FakeRes { vt, native_fmt });
            let raw = &*fake as *const FakeRes as *mut c_void;
            let addr = raw as usize;

            struct ForgetPromoted(usize);
            impl Drop for ForgetPromoted {
                fn drop(&mut self) {
                    super::super::super::device_x::forget_promoted_srgb(self.0);
                }
            }
            let _forget = ForgetPromoted(addr);

            // Unregistered typeless resource keeps returning native *_TYPELESS.
            unsafe {
                let mut d = D3D12_RESOURCE_DESC::default();
                res_get_desc(raw, &mut d as *mut _ as *mut c_void);
                assert_eq!(d.Format, native_fmt);
                let mut d1 = D3D12_RESOURCE_DESC1::default();
                res_get_desc1(raw, &mut d1 as *mut _ as *mut c_void);
                assert_eq!(d1.Format, native_fmt);
            }

            // Register promoted sRGB -> *_TYPELESS mapping (29 -> 27 or 91 -> 90).
            let mut console_x = [0u8; 0x38];
            let mut pc_d = [0u8; 0x38];
            console_x[0x20..0x24].copy_from_slice(&(guest_fmt.0 as u32).to_le_bytes());
            pc_d[0x20..0x24].copy_from_slice(&(native_fmt.0 as u32).to_le_bytes());
            super::super::super::device_x::note_promoted_srgb_from_descs(addr, &console_x, &pc_d);

            unsafe {
                // C++ `(this, ret)` sret convention.
                let mut d_cpp = D3D12_RESOURCE_DESC::default();
                res_get_desc(raw, &mut d_cpp as *mut _ as *mut c_void);
                assert_eq!(d_cpp.Format, guest_fmt);

                let mut d1_cpp = D3D12_RESOURCE_DESC1::default();
                res_get_desc1(raw, &mut d1_cpp as *mut _ as *mut c_void);
                assert_eq!(d1_cpp.Format, guest_fmt);

                // C `(ret, this)` sret convention.
                let mut d_c = D3D12_RESOURCE_DESC::default();
                res_get_desc(&mut d_c as *mut _ as *mut c_void, raw);
                assert_eq!(d_c.Format, guest_fmt);

                let mut d1_c = D3D12_RESOURCE_DESC1::default();
                res_get_desc1(&mut d1_c as *mut _ as *mut c_void, raw);
                assert_eq!(d1_c.Format, guest_fmt);

                // Native unhooked GetDesc still reports *_TYPELESS so native Compositor creates
                // a legal linear *_UNORM SRV without double-darkening.
                let mut d_native = D3D12_RESOURCE_DESC::default();
                let f: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC =
                    std::mem::transmute(native_fn(raw, get_desc_slot));
                f(raw, &mut d_native);
                assert_eq!(d_native.Format, native_fmt);
            }
        }
    }
}
