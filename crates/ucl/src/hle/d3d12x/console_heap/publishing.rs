//! Single-slot and range descriptor publication into the shared shader-visible view and sampler heaps.

use super::*;

/// Count of SRV descriptors copied/republished while `GONE` (still black; `rev#4226` #5).
static GONE_COPIES: AtomicU64 = AtomicU64::new(0);

/// Total SRV descriptors copied/republished while `GONE`.
pub(in crate::hle::d3d12x) fn gone_copy_count() -> u64 {
    GONE_COPIES.load(Relaxed)
}

/// The view (or sampler) just made in slot `s` (its SRV, or with `uav` its UAV) of the PC
/// resource `res` (0: a null view; samplers: 0) goes to the shared heap.
pub unsafe fn publish(s: &Slot, uav: bool, res: usize) {
    let ticket = PublishTicket { res, retire_gen: 0, registered: false };
    publish_with_ticket(s, uav, ticket);
}

#[allow(clippy::type_complexity)]
unsafe fn snapshot_single_slot(
    s: &Slot,
    uav: bool,
) -> Option<(
    ID3D12Device,
    (ID3D12DescriptorHeap, Option<std::sync::Arc<cpu_pages::Page>>),
    PublishLease,
    u64,
    u32,
    u64,
    u64,
    D3D12_DESCRIPTOR_HEAP_TYPE,
)> {
    let heaps = HEAPS.read().unwrap();
    let h = heaps.iter().find(|h| {
        h.generation == s.generation
            && h.sampler == s.sampler
            && s.k < h.n
            && s.at == h.shadow + (s.k * h.slot_bytes()) as usize
    })?;
    let raw = h.obj as *mut std::ffi::c_void;
    let source_owner = (ID3D12DescriptorHeap::from_raw_borrowed(&raw)?.clone(), h.own_page(s.k));
    if h.sampler {
        let first = *h.pages.get((s.k / SAMPLER_PAGE_SLOTS) as usize)?;
        if first == UNMAPPED || h.own_cpu(s.k) != s.pc_srv || h.own_cmp_cpu(s.k) != s.pc_uav {
            return None;
        }
        let idx = first + s.k % SAMPLER_PAGE_SLOTS;
        let mut globals = GLOBAL_SAMPLER.lock().unwrap();
        let global = globals.as_mut()?;
        let dst = global.cpu + idx as u64 * global.inc as u64;
        if dst != s.shared_srv {
            return None;
        }
        global.leases.acquire(idx, 1);
        Some((global.dev.clone(), source_owner, PublishLease { sampler: true, range: (idx, 1) }, global.cpu, global.inc, dst, s.pc_srv, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER))
    } else {
        let first = *h.pages.get((s.k / PAGE_SLOTS) as usize)?;
        let src = if uav { s.pc_uav } else { s.pc_srv };
        let expected_src = h.own_cpu(s.k) + uav as u64 * h.inc as u64;
        if first == UNMAPPED || expected_src != src {
            return None;
        }
        let idx = first + 2 * (s.k % PAGE_SLOTS) + uav as u32;
        let mut globals = GLOBAL.lock().unwrap();
        let global = globals.as_mut()?;
        let dst = global.cpu + idx as u64 * global.inc as u64;
        if dst != s.shared_srv + uav as u64 * global.inc as u64 {
            return None;
        }
        global.leases.acquire(idx, 1);
        Some((global.dev.clone(), source_owner, PublishLease { sampler: false, range: (idx, 1) }, global.cpu, global.inc, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV))
    }
}

#[cfg(test)]
static TEST_BEFORE_SLOT_WRITES_HOOK: Mutex<Option<std::sync::Arc<dyn Fn() + Send + Sync>>> = Mutex::new(None);

#[cfg(test)]
fn run_test_before_slot_writes_hook() {
    let hook = TEST_BEFORE_SLOT_WRITES_HOOK.lock().unwrap().clone();
    if let Some(f) = hook {
        f();
    }
}

#[cfg(test)]
pub(super) struct TestBeforeSlotWritesGuard;

#[cfg(test)]
impl Drop for TestBeforeSlotWritesGuard {
    fn drop(&mut self) {
        *TEST_BEFORE_SLOT_WRITES_HOOK.lock().unwrap() = None;
    }
}

#[cfg(test)]
pub(super) fn install_test_before_slot_writes_hook(f: impl Fn() + Send + Sync + 'static) -> TestBeforeSlotWritesGuard {
    *TEST_BEFORE_SLOT_WRITES_HOOK.lock().unwrap() = Some(std::sync::Arc::new(f));
    TestBeforeSlotWritesGuard
}

/// Publish a view made in slot `s`, consuming the `PublishTicket` captured before creating the CPU
/// view descriptor (releasing its in-flight registration under the same `SLOT_WRITES` lock). If
/// `resource_gone(ticket.res)` ran since the ticket was captured (even as a zero sweep), writes a
/// null view directly into the shared heap and records `GONE` instead of copying the retired
/// descriptor. Fetches null views lazily only when the slot actually resolved as retired.
pub unsafe fn publish_with_ticket(s: &Slot, uav: bool, mut ticket: PublishTicket) {
    if s.shared_srv == 0 {
        return;
    }
    // Keep the exact source heap generation alive and lease its shared destination before
    // dropping HEAPS. A concurrent final Release can then detach its books, but cannot free the
    // source object or recycle the shared index until CopyDescriptorsSimple returns.
    let Some((dev, _source_owner, _lease, cpu, inc, dst, src, ty)) = snapshot_single_slot(s, uav) else {
        return;
    };
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
        dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst as usize }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src as usize }, ty);
        if s.pc_uav != 0 && s.index < GLOBAL_SAMPLER_HALF {
            let dst_cmp = dst + GLOBAL_SAMPLER_HALF as u64 * inc as u64;
            dev.CopyDescriptorsSimple(1, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst_cmp as usize }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: s.pc_uav as usize }, ty);
        }
        return;
    }
    #[cfg(test)]
    run_test_before_slot_writes_hook();
    // (past the device hook: `SLOT_WRITES` is held, and the lease keeps the index this heap's)
    let mut null_heap_keep = None;
    {
        let mut w = SLOT_WRITES.lock().unwrap();
        let idx = s.index + uav as u32;
        let retired = ticket.res == GONE
            || (ticket.registered && ticket.res != 0 && w.retire_gen(ticket.res) != ticket.retire_gen);
        let (prev, next) = if retired {
            if !uav {
                GONE_COPIES.fetch_add(1, Relaxed);
            }
            null_heap_keep = null_heap();
            fill_or_write_nulls(&dev, cpu, inc, idx, idx + 1, null_heap_keep.as_ref().map(|&(_, at)| at));
            names().note(idx, GONE)
        } else {
            copy_views(&dev, 1, dst, src);
            names().note(idx, ticket.res)
        };
        notify_view_at_name_change(prev, next);
        if ticket.registered {
            ticket.registered = false;
            w.leave_capture();
        }
    }
    drop(null_heap_keep);
}

/// Republish a materialized deferred texture's real SRV over a destination slot written by
/// `publish_range`, while the original `CopySources` capture is still held alive. Under
/// `SLOT_WRITES`, refuses to overwrite the slot if `placeholder` retired since `sources` was
/// captured or if `NAMES[s.index]` was already claimed `GONE`, cleared, or overwritten by another
/// live resource since `publish_range`.
pub unsafe fn republish_copied_srv(s: &Slot, placeholder: usize, sources: &CopySources) {
    if s.shared_srv == 0 || s.sampler {
        return;
    }
    let Some((dev, _source_owner, _lease, cpu, inc, dst, src, ty)) = snapshot_single_slot(s, false) else {
        return;
    };
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
        return;
    }
    let mut null_heap_keep = None;
    {
        let w = SLOT_WRITES.lock().unwrap();
        let idx = s.index;
        let m = self::names();
        let current = m.name(idx);
        let captured = sources.pre_retire_gen_for(placeholder).is_some();
        let retired = sources.was_retired(placeholder, &w);
        if current == GONE || (captured && current != placeholder) || (!captured && current != 0 && current != placeholder) {
            return;
        }
        let (prev, next) = if retired {
            GONE_COPIES.fetch_add(1, Relaxed);
            null_heap_keep = null_heap();
            fill_or_write_nulls(&dev, cpu, inc, idx, idx + 1, null_heap_keep.as_ref().map(|&(_, at)| at));
            m.note(idx, GONE)
        } else {
            copy_views(&dev, 1, dst, src);
            m.note(idx, placeholder)
        };
        notify_view_at_name_change(prev, next);
    }
    drop(null_heap_keep);
}

/// Copy one already-leased SRV from its source CPU heap (`lease.pc_srv`) into the shared
/// shader-visible heap (`lease.shared_srv`), preserving `NAMES[lease.index]` for `resource`.
/// Returns `true` when the slot had been nulled as `GONE` before this write.
/// Caller must already hold queue quiescence and the descriptor-write gate so no GPU shader
/// reads a torn descriptor and no concurrent descriptor hook races this copy.
pub(in crate::hle::d3d12x) unsafe fn republish_leased_srv(lease: &ViewSlotLease, resource: usize) -> bool {
    if lease.shared_srv == 0 {
        return false;
    }
    let _w = SLOT_WRITES.lock().unwrap();
    let m = names();
    let was_gone = m.name(lease.index) == GONE;
    copy_views(&lease._device, 1, lease.shared_srv, lease.pc_srv);
    let (prev, next) = m.note(lease.index, resource);
    notify_view_at_name_change(prev, next);
    was_gone
}

/// The PC resources the SRV and the UAV of view slot `s` name in the shared heap (0: not known,
/// a sampler, or the slot has no place there): what `publish_range` takes for a copy of it.
pub fn names_of(s: &Slot) -> (usize, usize) {
    if s.sampler {
        return (0, 0);
    }
    match (s.shared_srv, NAMES.get()) {
        (0, _) | (_, None) => (0, 0),
        (_, Some(n)) => (n.name(s.index), n.name(s.index + 1)),
    }
}

/// `n` view or sampler slots from `first` were copied (in the title's heap): they go to the shared heap,
/// a run per page (a heap's pages lie apart there), stopping at the title heap's end. `sources`: source
/// slot metadata captured before the CPU copy (`capture_copy_sources`, or `CopySources::empty()` for
/// samplers). Any source descriptor that is `GONE` or whose captured resource retired since capture
/// (even via a final zero sweep after the source slot was cleared) gets the null view directly in the
/// shared heap, never copying the retired descriptor from the title's heap.
pub unsafe fn publish_range(first: &Slot, n: u32, sources: &CopySources) {
    publish_range_slots(first, n, &sources.slots, None);
}

/// Like `publish_range`, releasing `sources`'s in-flight capture registration under the same
/// `SLOT_WRITES` lock when `keep_capture` is false (or immediately on an early exit) so concurrent
/// `resource_gone` calls can take their lock-free fast path right after publishing.
pub unsafe fn publish_range_for_copy(first: &Slot, n: u32, sources: &mut CopySources, keep_capture: bool) {
    if keep_capture {
        publish_range_slots(first, n, &sources.slots, None);
    } else {
        publish_range_slots(first, n, &sources.slots, Some(&mut sources.registered));
        sources.release();
    }
}

unsafe fn publish_range_slots(
    first: &Slot,
    n: u32,
    source_slots: &[(CapturedDescriptor, CapturedDescriptor)],
    release_registered: Option<&mut bool>,
) {
    if n == 0 || first.shared_srv == 0 {
        return;
    }
    // Resolve every page and lease every destination while HEAPS prevents unregister from
    // detaching this exact generation. The device calls then need none of the allocator locks.
    let snapshot = (|| {
        let mut retried = false;
        loop {
            let mut need_drain = None;
            let result = {
                let mut own_pages = Vec::new();
                let mut heaps = HEAPS.write().unwrap();
                let h = heaps.iter_mut().find(|h| {
                    h.generation == first.generation
                        && h.sampler == first.sampler
                        && first.k < h.n
                        && first.at == h.shadow + (first.k * h.slot_bytes()) as usize
                })?;
                let mul = if h.sampler { 1u32 } else { 2u32 };
                if h.own_cpu(first.k) != first.pc_srv {
                    return None;
                }
                let src_inc = h.inc;
                let page_slots = if h.sampler { SAMPLER_PAGE_SLOTS } else { PAGE_SLOTS };
                let limit = n.min(first.remaining).min(h.n - first.k);
                let mut runs = Vec::with_capacity(limit.div_ceil(page_slots) as usize);
                let mut done = 0;
                let mut drain_seq = if h.sampler { 0 } else { GLOBAL_DRAIN_SEQ.load(Acquire) };
                while done < limit {
                    let k = first.k + done;
                    let run = (page_slots - k % page_slots).min(limit - done);
                    let page_res = if h.sampler {
                        sampler_page_of(h, k)
                    } else {
                        match page_of(h, k) {
                            Some(p) => Some(p),
                            None if !h.pages.is_empty() && !retried => {
                                // Check `GLOBAL_RETIRED` before `GLOBAL_DRAIN_SEQ` (reverse of the
                                // Release order in `drain_global_retired_core`): observing
                                // `GLOBAL_RETIRED == false` guarantees the preceding
                                // `GLOBAL_DRAIN_SEQ` increment is visible.
                                if GLOBAL_RETIRED.load(Acquire) {
                                    need_drain = Some(drain_seq);
                                    break;
                                }
                                let next_seq = GLOBAL_DRAIN_SEQ.load(Acquire);
                                if next_seq != drain_seq {
                                    drain_seq = next_seq;
                                    page_of(h, k)
                                } else {
                                    None
                                }
                            }
                            None => None,
                        }
                    };
                    let Some((page, k0)) = page_res else {
                        return None;
                    };
                    let own_page = h.own_page(k);
                    if !h.own.is_empty() && own_page.is_none() {
                        return None; // (no slot of the page was looked up: nothing was copied there)
                    }
                    own_pages.extend(own_page);
                    runs.push((page + mul * (k - k0), h.own_cpu(k), mul * run));
                    done += run;
                }
                if need_drain.is_some() {
                    None
                } else {
                    let raw = h.obj as *mut std::ffi::c_void;
                    let heap_ref = ID3D12DescriptorHeap::from_raw_borrowed(&raw)?;
                    if h.sampler {
                        let (cmp_lo, cmp_hi) = sampler_cmp_range(h.n, h.pc_gpu != 0);
                        let cmp_stride = h.sampler_cmp_stride();
                        let src_cmp_stride_bytes = if h.pc_cpu != 0
                            && first.k >= cmp_lo
                            && first.k.saturating_add(limit) <= cmp_hi
                        {
                            cmp_stride as u64 * src_inc as u64
                        } else {
                            0
                        };
                        let mut globals = GLOBAL_SAMPLER.lock().unwrap();
                        let global = globals.as_mut()?;
                        if global.cpu + runs.first()?.0 as u64 * global.inc as u64 != first.shared_srv {
                            return None;
                        }
                        for &(at, _, count) in &runs {
                            global.leases.acquire(at, count);
                        }
                        let source_owner = (heap_ref.clone(), own_pages);
                        Some((
                            global.dev.clone(),
                            source_owner,
                            PublishRangeLease { sampler: true, ranges: runs.iter().map(|&(at, _, count)| (at, count)).collect() },
                            global.cpu,
                            global.inc,
                            src_inc,
                            src_cmp_stride_bytes,
                            runs,
                            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                        ))
                    } else {
                        let mut globals = GLOBAL.lock().unwrap();
                        let global = globals.as_mut()?;
                        if global.cpu + runs.first()?.0 as u64 * global.inc as u64 != first.shared_srv {
                            return None;
                        }
                        for &(at, _, count) in &runs {
                            global.leases.acquire(at, count);
                        }
                        let source_owner = (heap_ref.clone(), own_pages);
                        Some((
                            global.dev.clone(),
                            source_owner,
                            PublishRangeLease { sampler: false, ranges: runs.iter().map(|&(at, _, count)| (at, count)).collect() },
                            global.cpu,
                            global.inc,
                            src_inc,
                            0u64,
                            runs,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        ))
                    }
                }
            };
            if let Some(snap) = result {
                return Some(snap);
            }
            let Some(drain_seq) = need_drain else {
                return None;
            };
            retried = true;
            // `HEAPS` is strictly dropped before blocking drain (`GLOBAL_DRAIN` -> `SLOT_WRITES` -> `GLOBAL`).
            let drained = drain_global_retired_since(drain_seq);
            if !drained && GLOBAL_DRAIN_SEQ.load(Acquire) == drain_seq {
                return None;
            }
        }
    })();
    let Some((dev, _source_owner, _lease, cpu, inc, src_inc, src_cmp_stride_bytes, runs, ty)) = snapshot else {
        return;
    };
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
        for (at, src, count) in runs {
            dev.CopyDescriptorsSimple(
                count,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + at as u64 * inc as u64) as usize },
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: src as usize },
                ty,
            );
            if src_cmp_stride_bytes != 0 && at.saturating_add(count) <= GLOBAL_SAMPLER_HALF {
                dev.CopyDescriptorsSimple(
                    count,
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + (at + GLOBAL_SAMPLER_HALF) as u64 * inc as u64) as usize },
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (src + src_cmp_stride_bytes) as usize },
                    ty,
                );
            }
        }
        return;
    }
    #[cfg(test)]
    run_test_before_slot_writes_hook();
    // (past the device hook: `SLOT_WRITES` is held, and the leases keep the indexes this heap's)
    let _null_heap_keep = {
        let mut w = SLOT_WRITES.lock().unwrap();
        let m = self::names();
        // Resolve every copied descriptor before mutating any destination in `NAMES` or the shared
        // heap, preserving source names across overlapping ranges and keeping retired descriptors out
        // of the shared heap.
        let total_descs: usize = runs.iter().map(|&(_, _, count)| count as usize).sum();
        let mut resolved = Vec::with_capacity(total_descs);
        for slot_i in 0..total_descs / 2 {
            let (srv_cap, uav_cap) = source_slots
                .get(slot_i)
                .copied()
                .unwrap_or((CapturedDescriptor::EMPTY, CapturedDescriptor::EMPTY));
            resolved.push(resolve_captured_descriptor(srv_cap, m, &w));
            resolved.push(resolve_captured_descriptor(uav_cap, m, &w));
        }
        // Fetch the null-view block lazily only when at least one descriptor resolved to `GONE`
        // (`SLOT_WRITES -> GLOBAL` lock order); fall back to direct parity-correct null writes
        // when `GLOBAL.nulls` is absent.
        let null_heap_keep = resolved.contains(&GONE).then(null_heap).flatten();
        let nulls_at = null_heap_keep.as_ref().map(|&(_, at)| at);
        let track_named = super::super::real::view_at_release_active();
        let mut named_deltas = Vec::new();
        let mut done = 0usize;
        for (at, src, count) in runs {
            let count_usize = count as usize;
            let slice = &resolved[done..done + count_usize];
            if !slice.contains(&GONE) {
                copy_views(&dev, count, cpu + at as u64 * inc as u64, src);
            } else {
                let mut off = 0usize;
                while off < count_usize {
                    let is_gone = slice[off] == GONE;
                    let start = off;
                    while off < count_usize && (slice[off] == GONE) == is_gone {
                        off += 1;
                    }
                    let sub_start = at + start as u32;
                    let sub_end = at + off as u32;
                    if is_gone {
                        let gone_srvs = (sub_start..sub_end).filter(|i| i % 2 == 0).count() as u64;
                        if gone_srvs > 0 {
                            GONE_COPIES.fetch_add(gone_srvs, Relaxed);
                        }
                        fill_or_write_nulls(&dev, cpu, inc, sub_start, sub_end, nulls_at);
                    } else {
                        copy_views(
                            &dev,
                            sub_end - sub_start,
                            cpu + sub_start as u64 * inc as u64,
                            src + start as u64 * src_inc as u64,
                        );
                    }
                }
            }
            for (off, &res) in slice.iter().enumerate() {
                let (prev, next) = m.note(at + off as u32, res);
                if track_named {
                    if prev != 0 {
                        named_deltas.push((prev, -1));
                    }
                    if next != 0 {
                        named_deltas.push((next, 1));
                    }
                }
            }
            done += count_usize;
        }
        if !named_deltas.is_empty() {
            super::super::real::view_at_apply_named_deltas(&named_deltas);
        }
        if let Some(registered) = release_registered {
            if *registered {
                *registered = false;
                w.leave_capture();
            }
        }
        null_heap_keep
    };
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn install_test_copy_heaps(
    dev_raw: *mut std::ffi::c_void,
    global_heap_raw: *mut std::ffi::c_void,
    null_heap_raw: *mut std::ffi::c_void,
    shared_obj: usize,
    shared_shadow: usize,
    non_shared_obj: usize,
    non_shared_shadow: usize,
) {
    *GLOBAL.lock().unwrap() = Some(Global {
        dev: ID3D12Device::from_raw(dev_raw),
        heap: ID3D12DescriptorHeap::from_raw(global_heap_raw),
        cpu: 0x10_0000,
        gpu: 0x18_0000,
        inc: 32,
        cap: 4096,
        next: 128,
        free: Vec::new(),
        leases: PublishLeases::default(),
        retired: VecDeque::new(),
        nulls: Some((ID3D12DescriptorHeap::from_raw(null_heap_raw), 0x40_0000)),
    });
    let mut heaps = HEAPS.write().unwrap();
    heaps.clear();
    heaps.push(Heap {
        generation: 201,
        obj: shared_obj,
        shadow: shared_shadow,
        n: 4,
        pc_cpu: 0x20_0000,
        pc_gpu: 0,
        inc: 32,
        sampler: false,
        pages: vec![64],
        own: Vec::new(),
        visible: true,
        memory: Memory::Uma,
    });
    heaps.push(Heap {
        generation: 202,
        obj: non_shared_obj,
        shadow: non_shared_shadow,
        n: 4,
        pc_cpu: 0x30_0000,
        pc_gpu: 0,
        inc: 32,
        sampler: false,
        pages: Vec::new(),
        own: Vec::new(),
        visible: false,
        memory: Memory::Uma,
    });
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn clear_test_copy_heaps() {
    HEAPS.write().unwrap().clear();
    *GLOBAL.lock().unwrap() = None;
}
