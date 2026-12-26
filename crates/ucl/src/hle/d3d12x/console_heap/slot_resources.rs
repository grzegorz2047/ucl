//! Shared-heap descriptor resource tracking, `SLOT_WRITES` serialization, `resource_gone`, and publication tickets/captures.

use super::*;

/// Which PC resource the descriptor at each index of the shared heap names, and the other way
/// round – so that the views of a resource that is destroyed can be made null views.
///
/// A title keeps T#s (each with an index in the shared heap) in its own memory, and its shaders
/// read them from there. On the console a T# of a released texture still names memory (leftover
/// bytes, nothing faults), and a title can sample a texture it has released (a material table
/// not updated yet, a sample of weight zero). On the PC the slot would keep a descriptor of a
/// destroyed resource: a shader that samples it touches an unmapped address.
#[inline]
fn is_live_res(res: usize) -> bool {
    res != 0 && res != GONE
}

#[derive(Default)]
struct NamedSlots {
    /// Exact number of `Names::slots` entries currently equal to this resource.
    live: usize,
    /// Candidate indices that named this resource (may contain stale/duplicate entries until
    /// compacted, but always covers every index that currently equals this resource).
    slots: Vec<u32>,
}

pub(super) struct Names {
    /// index → the resource its descriptor names (0: none, a null view, or not known; `GONE`: the
    /// null view `resource_gone` wrote there); the truth
    slots: Vec<AtomicUsize>,
    /// resource → exact live slot count + candidate indexes that named it (removed once `live == 0`)
    by: super::super::sharded::Sharded<NamedSlots>,
}

impl Names {
    pub(super) fn new(n: usize) -> Names {
        Names { slots: (0..n).map(|_| AtomicUsize::new(0)).collect(), by: super::super::sharded::Sharded::new() }
    }

    pub(super) fn name(&self, i: u32) -> usize {
        self.slots.get(i as usize).map_or(0, |s| s.load(Relaxed))
    }

    fn dec_live(&self, res: usize) {
        self.by.modify_if_present(res, |ns| {
            ns.live = ns.live.saturating_sub(1);
            ns.live == 0
        });
    }

    /// The descriptor at `i` names `res` now (0: none; `GONE`: it was made the null view of a
    /// destroyed resource's). With `SLOT_WRITES` held, along with the write of the descriptor.
    /// Returns `(prev_live_res, next_live_res)` when the slot changed (0 for non-live/unchanged).
    pub(super) fn note(&self, i: u32, res: usize) -> (usize, usize) {
        let Some(s) = self.slots.get(i as usize) else { return (0, 0) };
        let prev = s.swap(res, Relaxed);
        if prev == res {
            return (0, 0);
        }
        let prev_live = if is_live_res(prev) {
            self.dec_live(prev);
            prev
        } else {
            0
        };
        let next_live = if is_live_res(res) {
            self.by.with(res, |ns| {
                ns.live = ns.live.saturating_add(1);
                ns.slots.push(i);
                // a resource whose views are made again and again: only the indexes that still name it
                if ns.slots.len() >= 64 && ns.slots.len().is_power_of_two() {
                    ns.slots.retain(|&j| self.name(j) == res);
                    ns.slots.sort_unstable();
                    ns.slots.dedup();
                }
            });
            res
        } else {
            0
        };
        (prev_live, next_live)
    }

    pub(super) fn clear_collecting(&self, from: u32, to: u32, collect: bool) -> Vec<(usize, isize)> {
        let mut deltas = Vec::new();
        for i in from..to {
            if let Some(s) = self.slots.get(i as usize) {
                let prev = s.swap(0, Relaxed);
                if is_live_res(prev) {
                    self.dec_live(prev);
                    if collect {
                        deltas.push((prev, -1));
                    }
                }
            }
        }
        deltas
    }

    #[cfg(test)]
    pub(super) fn clear(&self, from: u32, to: u32) {
        let _ = self.clear_collecting(from, to, false);
    }

    /// Exact number of live shared-heap descriptor slots currently naming `res`.
    pub(super) fn live_count(&self, res: usize) -> usize {
        if !is_live_res(res) {
            return 0;
        }
        self.by.read(res, |ns| ns.live).unwrap_or(0)
    }

    /// Whether `res` has any live shared-heap descriptor slots (one sharded lookup).
    pub(super) fn has_candidates(&self, res: usize) -> bool {
        self.live_count(res) > 0
    }

    /// The exact live count and candidate indexes whose descriptor may name `res` (`None` if no
    /// live slots name it — the common case, one lookup), forgotten here.
    pub(super) fn take_candidates(&self, res: usize) -> Option<(usize, Vec<u32>)> {
        self.by.remove(res).map(|ns| (ns.live, ns.slots))
    }

    #[cfg(test)]
    pub(super) fn candidates(&self, res: usize) -> Option<Vec<u32>> {
        self.take_candidates(res).map(|(_, slots)| slots)
    }

    /// Whether the descriptor at `i` still names `res`: then it is `GONE` from now on (the caller
    /// writes a null view there, with `SLOT_WRITES` held). One overwritten since names another
    /// resource and stays.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn claim(&self, i: u32, res: usize) -> bool {
        let claimed = self.slots.get(i as usize).is_some_and(|s| s.compare_exchange(res, GONE, Relaxed, Relaxed).is_ok());
        if claimed && is_live_res(res) {
            self.dec_live(res);
        }
        claimed
    }

    /// Claim slot `i` (`res -> GONE`) after `take_candidates(res)` has already removed `res` from
    /// `self.by`, avoiding a redundant shard lock acquisition per candidate slot.
    pub(super) fn claim_after_take(&self, i: u32, res: usize) -> bool {
        self.slots.get(i as usize).is_some_and(|s| s.compare_exchange(res, GONE, Relaxed, Relaxed).is_ok())
    }
}

/// Exact number of live shared-heap descriptor slots currently naming `res` (O(1) sharded lookup).
pub(in crate::hle::d3d12x) fn live_name_count(res: usize) -> usize {
    NAMES.get().map_or(0, |n| n.live_count(res))
}

/// Whether any live shared-heap descriptor slot currently names `res` (O(1) sharded lookup).
pub(in crate::hle::d3d12x) fn is_named(res: usize) -> bool {
    live_name_count(res) > 0
}

#[inline]
pub(super) fn notify_view_at_name_change(prev: usize, next: usize) {
    if (prev == 0 && next == 0) || !super::super::real::view_at_release_active() {
        return;
    }
    let mut deltas = [(0usize, 0isize); 2];
    let mut len = 0;
    if prev != 0 {
        deltas[len] = (prev, -1);
        len += 1;
    }
    if next != 0 {
        deltas[len] = (next, 1);
        len += 1;
    }
    super::super::real::view_at_apply_named_deltas(&deltas[..len]);
}

/// What `Names` (and `names_of`) give for a descriptor `resource_gone` made a null view. The
/// title's own CPU-only mirror slot still holds the destroyed resource's view there, so a copy
/// of that slot writes the null view in the shared heap instead of the mirror's (`publish_range`).
pub const GONE: usize = usize::MAX;

/// (made with the first view written to the shared heap: 8 bytes an index)
pub(super) static NAMES: std::sync::OnceLock<Names> = std::sync::OnceLock::new();

/// State serialized by `SLOT_WRITES`: tracks in-flight view captures and publications so every
/// `resource_gone` sweep — including a final zero sweep after a source slot was cleared or
/// overwritten — leaves a retirement marker visible until all active captures finish.
pub(super) struct SlotWrites {
    in_flight: usize,
    retired: Option<std::collections::HashMap<usize, u64>>,
}

/// Number of active view capture/publication scopes (`CopySources` / `PublishTicket`). Maintained
/// under `SLOT_WRITES` so `resource_gone` can skip `SLOT_WRITES` and `GLOBAL` when no capture is
/// in flight and the resource has no shared-heap candidates.
static SLOT_WRITES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

impl SlotWrites {
    const fn new() -> Self {
        Self { in_flight: 0, retired: None }
    }

    fn enter_capture(&mut self) {
        self.in_flight += 1;
        SLOT_WRITES_IN_FLIGHT.fetch_add(1, SeqCst);
    }

    pub(super) fn leave_capture(&mut self) {
        debug_assert!(self.in_flight > 0);
        self.in_flight = self.in_flight.saturating_sub(1);
        SLOT_WRITES_IN_FLIGHT.fetch_sub(1, SeqCst);
        if self.in_flight == 0 {
            if let Some(m) = self.retired.as_mut() {
                m.clear();
            }
        }
    }

    pub(super) fn retire_gen(&self, res: usize) -> u64 {
        self.retired.as_ref().and_then(|m| m.get(&res).copied()).unwrap_or(0)
    }

    fn note_retired(&mut self, res: usize) {
        if res != 0 && self.in_flight > 0 {
            let gen = self.retired.get_or_insert_with(std::collections::HashMap::new).entry(res).or_insert(0);
            *gen = gen.wrapping_add(1).max(1);
        }
    }
}

/// Writes of descriptors into the shared heap and of what they name (`NAMES`), one at a time:
/// a null view for a destroyed resource must not come over a view another thread just wrote.
/// Taken before `GLOBAL` or `HEAPS`, never with them held.
pub(super) static SLOT_WRITES: Mutex<SlotWrites> = Mutex::new(SlotWrites::new());

pub(super) fn names() -> &'static Names {
    NAMES.get_or_init(|| Names::new(GLOBAL_MAX as usize))
}

/// What the descriptor at index `i` of the shared heap names (0: nothing).
pub(in crate::hle::d3d12x) fn name_at(i: u32) -> usize {
    NAMES.get().map_or(0, |n| n.name(i))
}

/// The PC resource `res` is destroyed next: every descriptor of the shared heap that still names
/// it becomes the null view of its kind (SRV at even indexes, UAV at odd). The number of them.
/// When no capture is in flight and `res` has no candidates in `NAMES`, exits with a single atomic
/// load and sharded lookup (no `SLOT_WRITES` or `GLOBAL` lock). Otherwise acquires `SLOT_WRITES`
/// before taking `candidates` so even a final zero sweep leaves a retirement marker for in-flight
/// captures, and fetches `global_null_target()` only when candidates are non-empty.
pub fn resource_gone(res: usize) -> usize {
    resource_gone_ended(res, None)
}

/// Like [`resource_gone`], except when `magenta_srv_res` is `Some(mag)` (opt-in
/// `UCL_DEAD_TEX_MARKERS=1` for dead-texture endings, `rev#4223`), even SRV slots receive a
/// `TEXTURE2D R8G8B8A8_UNORM` SRV of the 1x1x6 magenta marker texture while odd UAV slots still
/// receive normal null UAV views.
pub fn resource_gone_ended(res: usize, magenta_srv_res: Option<&ID3D12Resource>) -> usize {
    if res == 0 {
        return 0;
    }
    if SLOT_WRITES_IN_FLIGHT.load(SeqCst) == 0 && !NAMES.get().is_some_and(|n| n.has_candidates(res)) {
        return 0;
    }
    let (nulled, _dev, _null_heap) = {
        let mut w = SLOT_WRITES.lock().unwrap();
        w.note_retired(res);
        let Some(n) = NAMES.get() else { return 0 };
        let Some((live, candidates)) = n.take_candidates(res) else { return 0 };
        if live > 0 && super::super::real::view_at_release_active() {
            super::super::real::view_at_apply_named_deltas(&[(res, -(live as isize))]);
        }
        let Some((dev, cpu, inc, nulls)) = global_null_target() else { return 0 };
        let nulls_at = nulls.as_ref().map(|&(_, at)| at);
        let mut claimed: Vec<u32> = candidates
            .into_iter()
            .filter(|&i| n.claim_after_take(i, res))
            .collect();
        let nulled = claimed.len();
        if nulled > 1 {
            claimed.sort_unstable();
        }
        if let Some(mag) = magenta_srv_res {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            };
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            let raw = dev.as_raw();
            let adopted = unsafe { super::super::real::is_adopted(raw) };
            let mut mag_written = 0u64;
            for &idx in &claimed {
                let at = cpu + idx as u64 * inc as u64;
                if idx % 2 == 0 {
                    if adopted {
                        unsafe {
                            let create_srv: unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) =
                                std::mem::transmute(super::super::real::orig_fn(raw, 18));
                            create_srv(raw, mag.as_raw(), &srv, at);
                        }
                    } else {
                        unsafe {
                            dev.CreateShaderResourceView(Some(mag), Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at as usize });
                        }
                    }
                    mag_written += 1;
                } else if adopted {
                    unsafe {
                        let create_uav: unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, u64) =
                            std::mem::transmute(super::super::real::orig_fn(raw, 19));
                        create_uav(raw, std::ptr::null_mut(), std::ptr::null_mut(), &uav, at);
                    }
                } else {
                    unsafe {
                        dev.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at as usize });
                    }
                }
            }
            if mag_written > 0 {
                super::super::vram::dead_textures::note_marker_magenta_writes(mag_written);
            }
        } else {
            let mut k = 0usize;
            while k < nulled {
                let run_start = claimed[k];
                let mut run_end = run_start + 1;
                k += 1;
                while k < nulled && claimed[k] == run_end {
                    run_end += 1;
                    k += 1;
                }
                unsafe { fill_or_write_nulls(&dev, cpu, inc, run_start, run_end, nulls_at) };
            }
        }
        (nulled, dev, nulls.map(|(h, _)| h))
    };
    nulled
}

/// One captured source view descriptor (`SRV` or `UAV`) for a console-heap copy.
#[derive(Clone, Copy, Debug)]
pub(super) struct CapturedDescriptor {
    pub(super) src_index: Option<u32>,
    pub(super) pre_res: usize,
    pub(super) pre_retire_gen: u64,
}

impl CapturedDescriptor {
    pub(super) const EMPTY: Self = Self { src_index: None, pre_res: 0, pre_retire_gen: 0 };
}

/// Source view metadata captured under `SLOT_WRITES` before a CPU-only descriptor copy.
/// Holds an in-flight capture registration until dropped so any concurrent `resource_gone` sweep
/// — including a final zero sweep after a source slot was cleared — leaves a retirement marker
/// visible to `publish_range` and any follow-up `republish_copied_srv`.
pub struct CopySources {
    pub(super) slots: Vec<(CapturedDescriptor, CapturedDescriptor)>,
    pub(super) registered: bool,
}

impl CopySources {
    pub fn empty() -> Self {
        Self { slots: Vec::new(), registered: false }
    }

    /// Release this capture's in-flight registration early so concurrent `resource_gone` calls can
    /// return to their lock-free fast path without waiting for post-publish work.
    pub fn release(&mut self) {
        if self.registered {
            self.registered = false;
            SLOT_WRITES.lock().unwrap().leave_capture();
        }
    }

    pub(super) fn pre_retire_gen_for(&self, res: usize) -> Option<u64> {
        if res == 0 || res == GONE {
            return None;
        }
        self.slots.iter().find_map(|&(srv, uav)| {
            if srv.pre_res == res {
                Some(srv.pre_retire_gen)
            } else if uav.pre_res == res {
                Some(uav.pre_retire_gen)
            } else {
                None
            }
        })
    }

    pub(super) fn was_retired(&self, res: usize, w: &SlotWrites) -> bool {
        if res == GONE {
            return true;
        }
        if res == 0 || !self.registered {
            return false;
        }
        w.retire_gen(res) != self.pre_retire_gen_for(res).unwrap_or(0)
    }
}

impl Drop for CopySources {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn in_flight_captures_for_test() -> usize {
    SLOT_WRITES_IN_FLIGHT.load(SeqCst)
}

/// Capture source shared-heap indices, current names, and retirement generations under
/// `SLOT_WRITES` before copying CPU descriptors. Each `Some(srv_idx)` names the shared-heap
/// `(srv_idx, srv_idx + 1)` pair of a view slot (`None` if the source slot has no place there).
pub fn capture_copy_sources(src_srv_indices: &[Option<u32>]) -> CopySources {
    if src_srv_indices.is_empty() {
        return CopySources::empty();
    }
    let mut w = SLOT_WRITES.lock().unwrap();
    w.enter_capture();
    let n = NAMES.get();
    let mut slots = Vec::with_capacity(src_srv_indices.len());
    for &idx in src_srv_indices {
        let capture_one = |desc_idx: Option<u32>| {
            let pre_res = match (desc_idx, n) {
                (Some(i), Some(names)) => names.name(i),
                _ => 0,
            };
            let pre_retire_gen = if pre_res != 0 && pre_res != GONE { w.retire_gen(pre_res) } else { 0 };
            CapturedDescriptor { src_index: desc_idx, pre_res, pre_retire_gen }
        };
        slots.push((capture_one(idx), capture_one(idx.map(|i| i + 1))));
    }
    CopySources { slots, registered: true }
}

/// In-flight registration for a single view publication (`publish_with_ticket`), captured before
/// writing the CPU descriptor so a concurrent `resource_gone(res)` sweep — including a zero sweep
/// — resolves the publication to a null view (`GONE`).
pub struct PublishTicket {
    pub(super) res: usize,
    pub(super) retire_gen: u64,
    pub(super) registered: bool,
}

impl Drop for PublishTicket {
    fn drop(&mut self) {
        if self.registered {
            SLOT_WRITES.lock().unwrap().leave_capture();
        }
    }
}

/// Capture the current retirement generation for `res` under `SLOT_WRITES` before creating its
/// CPU view descriptor. For `0` (null view / sampler) or `GONE`, returns an unregistered ticket.
pub fn capture_publish_ticket(res: usize) -> PublishTicket {
    if res == 0 || res == GONE {
        return PublishTicket { res, retire_gen: 0, registered: false };
    }
    let mut w = SLOT_WRITES.lock().unwrap();
    w.enter_capture();
    let retire_gen = w.retire_gen(res);
    PublishTicket { res, retire_gen, registered: true }
}

/// Slot-aware form of `capture_publish_ticket`: skips registering under `SLOT_WRITES` when `s` has
/// no shared-heap destination (`s.shared_srv == 0`).
pub fn capture_publish_ticket_for_slot(s: &Slot, res: usize) -> PublishTicket {
    if s.shared_srv == 0 {
        return PublishTicket { res, retire_gen: 0, registered: false };
    }
    capture_publish_ticket(res)
}

pub(super) fn resolve_captured_descriptor(cap: CapturedDescriptor, m: &Names, w: &SlotWrites) -> usize {
    let cur = cap.src_index.map_or(0, |i| m.name(i));
    if cap.pre_res == GONE || cur == GONE {
        return GONE;
    }
    if cap.pre_res != 0 && w.retire_gen(cap.pre_res) != cap.pre_retire_gen {
        return GONE;
    }
    if cur == cap.pre_res {
        return cur;
    }
    match (cap.pre_res, cur) {
        (0, c) => c,
        (p, 0) => p,
        _ => GONE,
    }
}

/// Tests: install a shared-heap name entry at an unused descriptor index so `resource_gone(res)`
/// exercises the real `NAMES` + `fill_nulls` path without requiring a UMA window.
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn note_test_shared_view(dev: &ID3D12Device, res: usize) -> Option<u32> {
    if !shared_heap(dev) {
        return None;
    }
    let idx = reserve_global(2)?;
    let _w = SLOT_WRITES.lock().unwrap();
    let (prev, next) = names().note(idx, res);
    notify_view_at_name_change(prev, next);
    Some(idx)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_shared_view_name(idx: u32) -> usize {
    NAMES.get().map_or(0, |n| n.name(idx))
}
