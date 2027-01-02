//! Placed texture creation, page mapping, unmapping, remapping, and teardown entrypoints.

use super::*;

/// The ranges of one UpdateTileMappings call for pool heap `heap` over a resource whose overall
/// tile i goes to `tiles[i]`: (mapped, tile offset in the heap, count) – runs of consecutive
/// tiles of the heap, and skipped runs for tiles of other heaps.
pub(super) fn heap_ranges(heap: u32, tiles: &[Tile]) -> Vec<(bool, u32, u32)> {
    let mut out: Vec<(bool, u32, u32)> = Vec::new();
    for &(h, t) in tiles {
        let mine = h == heap;
        match out.last_mut() {
            Some(r) if mine && r.0 && r.1 + r.2 == t => r.2 += 1,
            Some(r) if !mine && !r.0 => r.2 += 1,
            _ => out.push((mine, if mine { t } else { 0 }, 1)),
        }
    }
    out
}

/// Like `heap_ranges`, with any trailing `SKIP` range trimmed so `UpdateTileMappings` only walks
/// up to the last tile belonging to `heap`.
pub(super) fn heap_ranges_trimmed(heap: u32, tiles: &[Tile]) -> Vec<(bool, u32, u32)> {
    let mut out = heap_ranges(heap, tiles);
    while out.last().is_some_and(|r| !r.0) {
        out.pop();
    }
    out
}

/// 64 KiB page boundaries `P` with `va <= P < va + bytes`, capped at `total` tiles:
/// `(first_page, count)`. Because every `P` lies strictly inside `[va, va + bytes)`, two
/// non-overlapping ranges never share a page here even when `va` is only 4 KiB aligned.
pub(in crate::hle::d3d12x) fn owned_pages(va: usize, console_bytes: Option<u64>, total: usize) -> Option<(usize, usize)> {
    match console_bytes {
        Some(b) => {
            let bytes = usize::try_from(b).ok()?;
            let first = va.checked_next_multiple_of(PAGE)?;
            let end = va.saturating_add(bytes);
            let n = if first < end { (end - first).div_ceil(PAGE) } else { 0 };
            Some((first, n.min(total)))
        }
        None => (va % PAGE == 0).then_some((va, total)),
    }
}

/// A reserved texture needs TILED in the format's support (`support2`) and, multisampled, a
/// tiled quality level at its sample count.
pub(super) fn can_reserve(support2: i32, samples: u32, tiled_msaa_levels: u32) -> bool {
    support2 & D3D12_FORMAT_SUPPORT2_TILED.0 != 0 && (samples <= 1 || tiled_msaa_levels > 0)
}

/// Whether the device can make `desc` a reserved texture, asked before CreateReservedResource:
/// refused, it is an error in the debug layer (#940: R32G8X24_TYPELESS depth, 1 and 4 samples).
/// A query that fails says yes, and creation decides.
pub(super) unsafe fn reservable(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> bool {
    let mut f = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: desc.Format, ..Default::default() };
    if dev.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut f as *mut _ as *mut c_void, std::mem::size_of_val(&f) as u32).is_err() {
        return true;
    }
    // a format without TILED is not reservable whatever the sample count's query says
    if !can_reserve(f.Support2.0, 1, 0) {
        return false;
    }
    let samples = desc.SampleDesc.Count;
    let mut m = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS { Format: desc.Format, SampleCount: samples, Flags: D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_TILED_RESOURCE, NumQualityLevels: 0 };
    if samples > 1 && dev.CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &mut m as *mut _ as *mut c_void, std::mem::size_of_val(&m) as u32).is_err() {
        return true;
    }
    can_reserve(f.Support2.0, samples, m.NumQualityLevels)
}

/// Canonical physical-backing address for `va`: when `va` lies inside an unmapped GPU mirror view
/// of title CPU memory (`kernelx::mirrors::source`), map both views to the same backing address so
/// shared 64 KiB VRAM pages and arenas alias instead of duplicating video memory. If distinct
/// physical or committed pages are mapped directly at `va`, keep `va` unaliased (matching
/// `title_textures::mirror_source`).
pub(in crate::hle::d3d12x) fn canonical_va(va: usize) -> usize {
    canonical_va_if(va, |_| true).unwrap_or(va)
}

/// Only used for demoting duplicate tiles. The original address and the mirror
/// source are the only possible results of canonical_va. If neither is sparse,
/// demote_texture_tiles would return before taking STATE in either case.
pub(in crate::hle::d3d12x) fn canonical_va_for_demote(va: usize) -> Option<usize> {
    canonical_va_if(va, super::super::sparse::may_demote_at)
}

fn canonical_va_if(va: usize, eligible: impl Fn(usize) -> bool) -> Option<usize> {
    let _pages = part(Part::Pages);
    use super::super::barrier_stats::page_gap::{timed, Op};
    resolve_placement_va(
        va,
        eligible,
        || timed(Op::Mirror, || crate::hle::kernelx::mirrors::source(va)),
        || timed(Op::Physical, || crate::hle::kernelx::physical_page_at(va)),
        || {
            let (ok, committed) = timed(Op::Region, || super::super::page_commit::query(va));
            ok && committed
        },
    )
}

/// Apply eligibility to the winning address. Never substitute an eligible
/// address for a different one that won the physical/committed override.
pub(super) fn resolve_placement_va(
    va: usize,
    eligible: impl Fn(usize) -> bool,
    mirror: impl FnOnce() -> Option<usize>,
    physical: impl FnOnce() -> bool,
    committed: impl FnOnce() -> bool,
) -> Option<usize> {
    let Some(src) = mirror() else { return eligible(va).then_some(va) };
    let direct = eligible(va);
    let source = eligible(src);
    if !direct && !source {
        return None;
    }
    if physical() || committed() { direct.then_some(va) } else { source.then_some(src) }
}

/// Log the first 20 sampled-texture fallbacks per fallback subreason under `UCL_ACTIVITY=1`.
fn log_sampled_fallback(
    reason: super::super::title_textures::CommittedReason,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    console_bytes: Option<u64>,
    hr: Option<HRESULT>,
) {
    if !super::super::memory_report::enabled() {
        return;
    }
    let Some(slot) = reason.fallback_log_slot() else { return };
    static COUNTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let n = COUNTS[slot].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 20 {
        return;
    }
    let hr_str = match hr {
        Some(h) => format!("{:#x}", h as u32),
        None => "n/a".to_string(),
    };
    crate::xlog_info!(
        "D3D12.X: sampled pages fallback #{} ({}): dim={} {}x{}x{} mips={} fmt={} samples={} flags={:#x} layout={} va={:#x} console={} KiB hr={hr_str}",
        n + 1,
        reason.as_str(),
        desc.Dimension.0,
        desc.Width,
        desc.Height,
        desc.DepthOrArraySize,
        desc.MipLevels,
        desc.Format.0,
        desc.SampleDesc.Count,
        desc.Flags.0,
        desc.Layout.0,
        va,
        console_bytes.unwrap_or(0) >> 10,
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn place_on_pages(
    dev: &ID3D12Device,
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    console_bytes: Option<u64>,
    require_aligned: bool,
    lazy: bool,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    place_on_pages_reason(dev, this, va, desc, state, clear, console_bytes, require_aligned, lazy, riid, ppv).ok()
}

/// A texture at `va` as a reserved resource on the title's shared 64 KiB pages
/// (`console_bytes`: its size on the console; tiles past the owned page boundaries are shared by
/// `(va, tile_index)` so repeated placements at the same address do not leak). Err: why it could not be.
#[allow(clippy::too_many_arguments)]
unsafe fn place_on_pages_reason(
    dev: &ID3D12Device,
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    console_bytes: Option<u64>,
    require_aligned: bool,
    lazy: bool,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Result<HRESULT, super::super::title_textures::CommittedReason> {
    use super::super::title_textures::CommittedReason;
    local_budget::clear_budget_refused_place();
    let raw_va = va;
    let va = canonical_va(va);
    if desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        return Err(CommittedReason::Non2dArray);
    }
    if (require_aligned || console_bytes.is_none()) && va % PAGE != 0 {
        if !require_aligned {
            log_sampled_fallback(CommittedReason::Misaligned, va, desc, console_bytes, None);
        }
        return Err(CommittedReason::Misaligned);
    }
    // reserved textures have the PC's 64 KiB tiles
    let tiled = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..*desc };
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let log = |why: &str| {
        if require_aligned && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::xlog_info!("D3D12.X: GPU-owned texture at {va:#x} ({}x{}, format {}, {} samples) not reserved ({why}): in an arena", desc.Width, desc.Height, desc.Format.0, desc.SampleDesc.Count);
        }
    };
    let dev_key = dev.as_raw() as usize;
    let recycle_key = (!require_aligned && clear.is_null() && tiled.Flags.0 == 0 && reserved_pool_enabled())
        .then(|| ReservedKey::from_desc(&tiled, state));
    let mut pooled = None;
    let mut defer_candidate: Option<(Option<(ID3D12Heap, u64)>, D3D12_RESOURCE_DESC, bool, bool)> = None;
    let effective_lazy;
    let mut reject_reason: Option<&'static str> = None;
    let mut fail_kind = CommittedReason::NotReservable;
    let is_reservable = {
        let _levels = part(Part::Levels);
        let mut g = lock_pages();
        let Some(pages) = g.entry(dev_key).or_insert_with(|| Pages::new(dev)).as_mut() else {
            if !require_aligned {
                log_sampled_fallback(CommittedReason::NoTier2OrArenas, va, desc, console_bytes, None);
            }
            return Err(CommittedReason::NoTier2OrArenas);
        };
        let has_zero = pages.tier1_lazy_enabled;
        let (eligible, allow_lazy, why) = pages_eligible_with_zero(desc, pages.tiled_tier, has_zero);
        // A sampled texture aliasing live GPU-owned `Pages` (e.g. an R9G9B9E5_SHAREDEXP SRV placed
        // over an R32_UINT UAV target) must bind eagerly onto those shared pages instead of
        // sitting lazily on the zero tile with 0 real pages mapped. Two CPU-sampled aliases stay
        // lazy so mipmapped format aliases still map only uploaded levels.
        let aliases_gpu_target = !require_aligned
            && aliases_gpu_pages_for(raw_va, va, console_bytes, &pages.pages, &pages.gpu_pages);
        effective_lazy = lazy && allow_lazy && !aliases_gpu_target;
        let live_lazy = LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) as usize;
        let hard_cap = resolved_tier1_lazy_max_textures();
        let (lazy_min, lazy_high) = resolved_tier1_lazy_min_bytes();
        let min_bytes = sampled_pages_min_bytes_effective_with(
            pages.sampled_min_bytes,
            effective_lazy,
            has_zero,
            live_lazy,
            hard_cap,
            lazy_min,
            lazy_high,
        );
        if !eligible {
            reject_reason = Some(why);
            fail_kind = if gpu_owned(desc.Flags.0 as u32) {
                CommittedReason::TargetFlags
            } else {
                CommittedReason::Non2dArray
            };
            false
        } else if !require_aligned && !sampled_pages_eligible_for(raw_va, va, console_bytes, min_bytes, &pages.pages) {
            let reason = classify_skipped_pages_reason(
                desc,
                effective_lazy,
                has_zero,
                live_lazy,
                hard_cap,
                pages.sampled_min_bytes,
            );
            // Opt-in deferred `small_tex` path (`UCL_DEFER_SMALL_TEX=1`): 2D sampled textures that
            // fit on 4 KiB `small_tex` placements stay on the 4x4 zero placeholder until first use.
            let can_defer_small_tex = super::super::small_tex::defer_enabled()
                && deferred_lazy_enabled()
                && reason == super::super::title_textures::CommittedReason::BelowThreshold
                && effective_lazy
                && clear.is_null()
                && !aliases_existing_pages_for(raw_va, va, console_bytes, &pages.pages)
                && deferred_placeholder_desc(desc).is_some()
                && super::super::small_tex::would_place(this, desc);
            // Opt-in small deferred→committed path (`UCL_VRAM_DEFERRED_SMALL_MIN_KB`):
            // non-aliasing below-threshold sampled 2D textures stay on the 4x4 zero placeholder
            // while zeroed and materialize directly as committed (skipping CreateReservedResource).
            let can_defer_small = !can_defer_small_tex
                && deferred_lazy_enabled()
                && deferred_small_eligible(
                    reason,
                    deferred_small_min_bytes(),
                    desc,
                    console_bytes,
                    effective_lazy,
                    !clear.is_null(),
                    false,
                    // (one `small_tex` takes on 4 KiB units stays the caller's)
                    || super::super::small_tex::would_place(this, desc),
                );
            if can_defer_small_tex {
                if let Some(dummy) = deferred_placeholder_desc(desc) {
                    let cached = pages.placeholder_heap.as_ref().map(|(h, b)| (h.clone(), *b));
                    defer_candidate = Some((cached, dummy, false, true));
                    true
                } else {
                    return Err(reason);
                }
            } else if can_defer_small {
                debug_assert!(!aliases_existing_pages_for(raw_va, va, console_bytes, &pages.pages));
                if let Some(dummy) = deferred_placeholder_desc(desc) {
                    let cached = pages.placeholder_heap.as_ref().map(|(h, b)| (h.clone(), *b));
                    defer_candidate = Some((cached, dummy, true, false));
                    true
                } else {
                    return Err(reason);
                }
            } else {
                return Err(reason);
            }
        } else {
            let ok = *pages.reservable_cache.entry((tiled.Format.0, tiled.SampleDesc.Count)).or_insert_with(|| reservable(dev, &tiled));
            if ok {
                let can_defer = deferred_lazy_enabled()
                    && !require_aligned
                    && effective_lazy
                    && clear.is_null()
                    && !aliases_existing_pages_for(raw_va, va, console_bytes, &pages.pages);
                if can_defer {
                    if let Some(dummy) = deferred_placeholder_desc(desc) {
                        let cached = pages.placeholder_heap.as_ref().map(|(h, b)| (h.clone(), *b));
                        defer_candidate = Some((cached, dummy, false, false));
                    }
                }
                if defer_candidate.is_none() {
                    if let Some(key) = recycle_key {
                        pooled = pages.reserved_pool.take(&key);
                    }
                }
            } else {
                fail_kind = CommittedReason::NotReservable;
            }
            ok
        }
    };
    if !is_reservable {
        log(reject_reason.unwrap_or("no tiled support for its format or sample count"));
        if !require_aligned && fail_kind == CommittedReason::NotReservable {
            log_sampled_fallback(fail_kind, va, desc, console_bytes, None);
        }
        return Err(fail_kind);
    }
    // `UCL_VRAM_DEFERRED_LAZY=1` (and optional `UCL_VRAM_DEFERRED_SMALL_MIN_KB`): place a tiny 4x4
    // placeholder on the shared zero heap instead of creating the backing resource until this
    // texture first receives non-zero texels or a non-SRV GPU operation.
    if let Some((cached_heap, dummy_desc, prefer_committed, prefer_small_tex)) = defer_candidate {
        let heap_info = match cached_heap {
            Some(info) => Some(info),
            None => ensure_placeholder_heap(dev, dev_key),
        };
        if let Some((placeholder_heap, heap_bytes)) = heap_info {
            let dummy_size = {
                let mut g = lock_pages();
                g.get_mut(&dev_key)
                    .and_then(Option::as_mut)
                    .map(|p| {
                        *p.placeholder_size_cache
                            .entry((
                                dummy_desc.Format.0,
                                dummy_desc.Width as u32,
                                dummy_desc.Height,
                                dummy_desc.DepthOrArraySize,
                            ))
                            .or_insert_with(|| dev.GetResourceAllocationInfo(0, &[dummy_desc]).SizeInBytes)
                    })
                    .unwrap_or(u64::MAX)
            };
            if dummy_size > 0 && dummy_size != u64::MAX && dummy_size <= heap_bytes {
                const PLACEHOLDER_STATE: usize =
                    (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) as usize;
                let driver = part(Part::Driver);
                let hr = super::super::real::dev_create_placed_resource(
                    this,
                    placeholder_heap.as_raw() as usize,
                    0,
                    &dummy_desc as *const _ as usize,
                    PLACEHOLDER_STATE,
                    0,
                    riid,
                    ppv,
                );
                drop(driver);
                if hr >= 0 && !(*ppv).is_null() {
                    let placeholder_raw = *ppv as usize;
                    let texels = (!prefer_small_tex && super::super::memory_report::enabled())
                        .then(|| TexelMeta::from_desc(desc, false));
                    record_texel_insert(&texels);
                    let deferred_bytes = console_bytes.or_else(|| least_texture_bytes(desc)).unwrap_or(0);
                    lock_deferred().get_or_insert_with(std::collections::HashMap::new).insert(
                        placeholder_raw,
                        DeferredEntry {
                            dev_key,
                            va,
                            desc: *desc,
                            initial_state: state,
                            console_bytes,
                            placeholder_array: dummy_desc.DepthOrArraySize,
                            prefer_committed,
                            prefer_small_tex,
                            is_castable_alias: false,
                            ever_materialized: false,
                            ended_saved_bytes: 0,
                            oom_retry_after: None,
                            deferred_bytes,
                            committed_bytes: 0,
                            materialized: None,
                            materialized_reserved: false,
                            materialized_l0: false,
                            texels,
                            touch_mask: 0,
                            min_srv_mip: None,
                            whole_upload_due: false,
                            fallback_reason: None,
                            fallback_uploaded: false,
                            fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
                        },
                    );
                    DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if prefer_small_tex {
                        DEFERRED_SMALL_TEX_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        DEFERRED_SMALL_TEX_STATS[1].fetch_add(deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                        DEFERRED_SMALL_TEX_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else if prefer_committed {
                        DEFERRED_SMALL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        DEFERRED_SMALL_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        DEFERRED_SMALL_STATS[5].fetch_add(deferred_bytes, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        DEFERRED_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        DEFERRED_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    // A small one is no texture on the title's pages: it becomes a committed resource
                    // of its own (or a `small_tex` 4 KiB placement), so it stays out of
                    // `PLACED_TEXTURES` (`title_textures` keeps same-range format aliases of it both
                    // in step, an aliasing barrier names it with the wildcard) and out of `placements`.
                    if !prefer_committed && !prefer_small_tex {
                        note_deferred_raw_va(placeholder_raw, raw_va, va);
                        PLACED_TEXTURES.insert(placeholder_raw, ());
                        // In `placements` now, in placement order, by the title's object: older
                        // targets it supersedes leave the shared pages as for a reserved texture,
                        // and newer ones over its pages stay newer when it materializes later.
                        let (first, own) = owned_pages(va, console_bytes, usize::MAX).unwrap_or((va, 0));
                        let raw_first = if raw_va == va {
                            first
                        } else {
                            owned_pages(raw_va, console_bytes, usize::MAX).map_or(first, |(rf, _)| rf)
                        };
                        for r in super::super::placements::placed_with_raw(
                            placeholder_raw,
                            raw_first,
                            va,
                            (first, first + own * PAGE),
                            super::super::placements::Backing::Pages(dev_key),
                            super::super::placements::Kind::Sampled,
                            desc,
                        ) {
                            super::super::late_release::hold_unmap(r);
                        }
                    }
                    return Ok(hr);
                }
            }
        }
        // Small below-threshold textures must never fall through to `CreateReservedResource` if
        // placeholder placement fails: let the caller fall back to eager `CreateCommittedResource`.
        if prefer_committed || prefer_small_tex {
            return Err(CommittedReason::BelowThreshold);
        }
    }
    let castable_list = if gpu_owned(desc.Flags.0 as u32)
        && pooled.is_none()
        && relaxed_format_casting_supported(dev)
    {
        castable_formats_for(&tiled)
            .zip(castable_initial_state_and_layout(state, tiled.Flags.0 as u32))
    } else {
        None
    };
    let mut used_castable: Option<(&'static [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT], u32, bool)> = None;
    let (hr, cached_total) = if let Some((pooled_raw, cached_total)) = pooled {
        type QiFn = unsafe extern "system" fn(*mut c_void, *const windows_sys::core::GUID, *mut *mut c_void) -> HRESULT;
        type RelFn = unsafe extern "system" fn(*mut c_void) -> u32;
        let qi: QiFn = std::mem::transmute(super::super::real::orig_fn(pooled_raw as *mut c_void, 0));
        let rel: RelFn = std::mem::transmute(super::super::real::orig_fn(pooled_raw as *mut c_void, 2));
        let hr = qi(pooled_raw as *mut c_void, riid, ppv);
        super::super::barrier_groups::forget(pooled_raw);
        rel(pooled_raw as *mut c_void);
        if hr >= 0 && !(*ppv).is_null() {
            super::super::real::note_reserved(hr, ppv);
            static REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let h = REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if h.is_power_of_two() && h >= 16 {
                crate::xlog_info!("D3D12.X: reserved texture pool: {h} reused (skipped CreateReservedResource)");
            }
            (hr, Some(cached_total))
        } else {
            let hr = within(Part::Driver, || super::super::real::dev_create_reserved_resource(this, &tiled as *const _ as usize, state as usize, clear as usize, riid, ppv));
            if hr < 0 || (*ppv).is_null() {
                log(&format!("{hr:#x}"));
                if !require_aligned {
                    log_sampled_fallback(CommittedReason::CreateReservedFailed, va, desc, console_bytes, Some(hr));
                }
                return Err(CommittedReason::CreateReservedFailed);
            }
            (hr, None)
        }
    } else {
        // CreateReservedResource(2) and GetResourceTiling do not touch `PAGES`; keep them outside the
        // lock so concurrent streaming threads, `before_execute`, and `page_bytes` do not serialize.
        let try_create = |used_castable: &mut Option<(&'static [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT], u32, bool)>| -> HRESULT {
            if let Some((fmts, (pc_state, layout, overridden))) = castable_list {
                if let Some(hr2) = within(Part::Driver, || {
                    super::super::real::dev_create_reserved_resource2_castable(
                        this, &tiled, layout, pc_state, clear, fmts, riid, ppv,
                    )
                }) {
                    if hr2 >= 0 && !(*ppv).is_null() {
                        *used_castable = Some((fmts, pc_state, overridden));
                        return hr2;
                    }
                }
            }
            *used_castable = None;
            within(Part::Driver, || super::super::real::dev_create_reserved_resource(this, &tiled as *const _ as usize, state as usize, clear as usize, riid, ppv))
        };
        let mut hr = try_create(&mut used_castable);
        if hr == windows::Win32::Foundation::E_OUTOFMEMORY.0 {
            reclaim_under_pressure_as(dev, dev_key, OomCaller::Placement);
            hr = try_create(&mut used_castable);
        }
        if hr < 0 || (*ppv).is_null() {
            if hr == windows::Win32::Foundation::E_OUTOFMEMORY.0 && !require_aligned && effective_lazy {
                let live_lazy = LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) as usize;
                let tightened = live_lazy.saturating_sub(64).max(1);
                let prev = TIER1_LAZY_OOM_CAP.fetch_min(tightened, std::sync::atomic::Ordering::Relaxed);
                if tightened < prev {
                    crate::xlog_warn!(
                        "D3D12.X: CreateReservedResource hit E_OUTOFMEMORY at {} live lazy textures – tightening Tier-1 lazy cap to {} to preserve VM map entries",
                        live_lazy,
                        tightened,
                    );
                }
            }
            log(&format!("{hr:#x}"));
            if !require_aligned {
                log_sampled_fallback(CommittedReason::CreateReservedFailed, va, desc, console_bytes, Some(hr));
            }
            return Err(CommittedReason::CreateReservedFailed);
        }
        (hr, None)
    };
    let raw = *ppv;
    let Some(res) = ID3D12Resource::from_raw_borrowed(&raw) else {
        if !require_aligned {
            log_sampled_fallback(CommittedReason::BindFailed, va, desc, console_bytes, None);
        }
        return Err(CommittedReason::BindFailed);
    };
    let mut total = 0u32;
    let levels = if effective_lazy {
        let mips = if desc.MipLevels > 0 { desc.MipLevels as u32 } else { res.GetDesc().MipLevels.max(1) as u32 };
        if desc.DepthOrArraySize > 1 {
            if let Some(n) = cached_total {
                total = n;
            } else {
                within(Part::Driver, || dev.GetResourceTiling(res, Some(&mut total), None, None, None, 0, std::ptr::null_mut()));
            }
            Levels::whole(total, mips)
                .filter(|_| owned_pages(va, console_bytes, total as usize).is_some())
        } else {
            let (levels, n) = level_tiling(dev, res, desc, mips);
            total = n;
            levels.filter(|_| total > 0 && owned_pages(va, console_bytes, total as usize).is_some())
        }
    } else if let Some(n) = cached_total {
        total = n;
        None
    } else {
        within(Part::Driver, || dev.GetResourceTiling(res, Some(&mut total), None, None, None, 0, std::ptr::null_mut()));
        None
    };
    let mut texels = (!require_aligned && super::super::memory_report::enabled()).then(|| TexelMeta::from_desc(desc, levels.is_none()));
    let evictable = !gpu_owned(desc.Flags.0 as u32) && super::super::residency_priority::enabled();
    local_budget::clear_budget_refused_place();
    let try_bind = |levels: Option<Levels>, texels: &mut Option<TexelMeta>| -> BindOutcome {
        let (outcome, pending_prio) = {
            let _levels = part(Part::Levels);
            let mut g = lock_pages();
            let Some(Some(pages)) = g.get_mut(&dev_key) else { return BindOutcome::Failed };
            if levels.is_some() {
                // nothing mapped to pool tiles yet: a level gets real pages with its first texels
                // (`map_levels`). On Tier 1, bind all tiles to the shared 64 KiB zero tile up front
                // so shaders never sample unmapped NULL tiles.
                if pages.zero_heap.is_some() {
                    pages.map_zero_range(res, 0, total);
                }
                LEVEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                LEVEL_STATS[1].fetch_add(total as u64, std::sync::atomic::Ordering::Relaxed);
                let t = texels.take();
                record_texel_insert(&t);
                register_adopted_page_target(raw as usize);
                pages.insert_target(
                    raw as usize,
                    TargetAliasMeta { raw_va, placement_key: raw as usize, adopted: true, phys_dirty: false, rebind_gen: 0 },
                    Target { va, console_bytes, total, mapped: true, used: Vec::new(), used_extra: Vec::new(), levels, texels: t, recycle: recycle_key, touch_mask: 0, upload_skipped_while_unmapped: false },
                );
                (BindOutcome::Bound(Vec::new(), Vec::new()), Vec::new())
            } else {
                let outcome = match pages.bind_range_with_raw(dev, res, raw_va, va, console_bytes, total, 0, 0..total as usize, evictable) {
                    BindOutcome::Bound(used, used_extra) => {
                        let t = texels.take();
                        record_texel_insert(&t);
                        register_adopted_page_target(raw as usize);
                        if gpu_owned(desc.Flags.0 as u32) {
                            pages.gpu_pages.extend(used.iter().copied());
                        }
                        pages.insert_target(
                            raw as usize,
                            TargetAliasMeta { raw_va, placement_key: raw as usize, adopted: true, phys_dirty: false, rebind_gen: 0 },
                            Target { va, console_bytes, total, mapped: true, used, used_extra, levels: None, texels: t, recycle: recycle_key, touch_mask: 0, upload_skipped_while_unmapped: false },
                        );
                        BindOutcome::Bound(Vec::new(), Vec::new())
                    }
                    other => other,
                };
                (outcome, pages.take_pending_priorities())
            }
        };
        if !pending_prio.is_empty() {
            super::super::residency_priority::apply_heaps(dev, &pending_prio);
        }
        outcome
    };
    let mut outcome = try_bind(levels, &mut texels);
    if matches!(outcome, BindOutcome::Failed) {
        reclaim_under_pressure_as(dev, dev_key, OomCaller::Placement);
        outcome = try_bind(None, &mut texels);
    }
    if matches!(outcome, BindOutcome::RefusedBudget) {
        local_budget::mark_budget_refused_place();
    }
    let bound = matches!(outcome, BindOutcome::Bound(_, _));
    if !bound {
        drop(windows::core::IUnknown::from_raw(raw));
        *ppv = std::ptr::null_mut();
        if !require_aligned {
            log_sampled_fallback(CommittedReason::BindFailed, va, desc, console_bytes, None);
        }
        return Err(CommittedReason::BindFailed);
    }
    PLACED_TEXTURES.insert(raw as usize, ());
    let (first, own) = owned_pages(va, console_bytes, total as usize).unwrap_or((va, 0));
    let raw_first = if raw_va == va {
        first
    } else {
        owned_pages(raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
    };
    let kind = if gpu_owned(desc.Flags.0 as u32) { super::super::placements::Kind::Target } else { super::super::placements::Kind::Sampled };
    // (the older targets it supersedes leave the shared pages once the work before is done)
    for r in super::super::placements::placed_with_raw(raw as usize, raw_first, va, (first, first + own * PAGE), super::super::placements::Backing::Pages(dev_key), kind, desc) {
        super::super::late_release::hold_unmap(r);
    }
    if kind == super::super::placements::Kind::Target {
        if let Some((fmts, pc_state, overridden)) = used_castable {
            register_castable_primary_with_override(dev_key, va, desc, pc_state, overridden, res, fmts);
        }
        bind_overlapping_lazy_sampled(dev_key, raw as usize, raw_va, va, console_bytes, total);
    }
    Ok(hr)
}

/// Eagerly materialize and bind any deferred or lazy-level sampled textures on `dev_key` whose
/// title pages overlap a newly placed or remapped GPU-owned target, so reverse-order aliasing
/// (sampled view created before GPU writer) never stays bound to the zero tile.
pub(super) unsafe fn bind_overlapping_lazy_sampled(
    dev_key: usize,
    skip_key: usize,
    raw_va: usize,
    va: usize,
    console_bytes: Option<u64>,
    total: u32,
) {
    let has_deferred = any_deferred();
    let has_lazy = LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) != 0;
    if !has_deferred && !has_lazy {
        return;
    }
    let Some((first, own)) = owned_pages(va, console_bytes, total as usize).filter(|&(_, n)| n > 0) else {
        return;
    };
    let raw_first = if raw_va == va {
        first
    } else {
        owned_pages(raw_va, console_bytes, total as usize).map_or(first, |(rf, _)| rf)
    };
    let homes = crate::hle::kernelx::resolve_title_page_homes_for(raw_first, first, own);
    let mut target_keys = HashSet::with_capacity(own.saturating_mul(2));
    for (i, &k) in homes.iter().enumerate() {
        target_keys.insert(k);
        target_keys.insert(first.saturating_add(i.saturating_mul(PAGE)));
    }
    if has_deferred {
        for placeholder_raw in overlapping_deferred_placeholders(dev_key, &target_keys) {
            let _ = materialize_deferred(placeholder_raw, true, MaterializeWhy::GpuWrite);
        }
    }
    if LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let (mut leased, adopted_keys) = {
        let g = lock_pages();
        let Some(Some(pages)) = g.get(&dev_key) else {
            return;
        };
        let mut unadopted = Vec::new();
        let mut adopted = Vec::new();
        let mut home_scratch = crate::hle::kernelx::PageHomeScratch::default();
        for (&key, t) in &pages.targets {
            if key == skip_key || !t.mapped || t.levels.is_none() {
                continue;
            }
            let Some((tf, town)) = owned_pages(t.va, t.console_bytes, t.total as usize).filter(|&(_, n)| n > 0) else {
                continue;
            };
            let meta = pages.target_meta(key, t.va);
            let trf = if meta.raw_va == t.va {
                tf
            } else {
                owned_pages(meta.raw_va, t.console_bytes, t.total as usize).map_or(tf, |(rf, _)| rf)
            };
            let overlaps = home_scratch.with_homes(trf, tf, town, |keys| {
                keys.iter().enumerate().any(|(i, &k)| {
                    let a = tf.saturating_add(i.saturating_mul(PAGE));
                    target_keys.contains(&k) || (k != a && target_keys.contains(&a))
                })
            });
            if !overlaps {
                continue;
            }
            if !meta.adopted {
                let raw = key as *mut c_void;
                if let Some(res) = ID3D12Resource::from_raw_borrowed(&raw).cloned() {
                    unadopted.push(res);
                }
            } else {
                adopted.push(key);
            }
        }
        (unadopted, adopted)
    };
    if !adopted_keys.is_empty() {
        leased.extend(lease_adopted_page_targets(&adopted_keys).into_iter().map(|(_, res)| res));
    }
    for res in leased {
        map_levels(&res, None);
    }
}

/// Whether a `Pages` placement failure on a native Agility 1.621.0 depth+UAV texture
/// (`ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`) must abort the `Arena` fallback and return
/// `None` so `create_placed_resource_x` strips `ALLOW_UNORDERED_ACCESS` and retries on
/// `Backing::Pages` instead of silently demoting to `Backing::Arena` (which breaks page aliasing
/// and superseding with `Pages`-backed resources at `va`).
pub(super) const fn should_abort_arena_fallback_for_native_depth_uav(
    pc_flags: u32,
    reason: super::super::title_textures::CommittedReason,
) -> bool {
    (pc_flags & 6) == 6 && matches!(reason, super::super::title_textures::CommittedReason::CreateReservedFailed)
}

/// Hold a superseded texture's mapping until work submitted before this call has finished.
/// Polling completion on the CPU avoids a dependency from the mapping queue back to a title queue,
/// which may itself already be waiting for later mapping work.
pub(in crate::hle::d3d12x) unsafe fn unmap_superseded(res: &ID3D12Resource) {
    let released = unmap_placed(res, true);
    drop(released);
}

/// `unmap_superseded` for a target superseded by a newer placement over other pages of it
/// (`placements`): its pages no other texture uses stay for `IDLE` with what they hold, as a
/// released target's do – the title may use it again, and it then gets them back.
///
/// Returns every `ID3D12Resource` reference to drop (completed `HeldUnmap` entries and any
/// materialized deferred target) instead of dropping them internally, so callers holding
/// `placements::REGISTRY` drop them strictly after unlocking `REGISTRY` (a final COM `Release`
/// re-enters `placements::released` / `placements::gone`).
#[must_use]
pub(in crate::hle::d3d12x) unsafe fn unmap_superseded_target(res: &ID3D12Resource) -> Vec<ID3D12Resource> {
    unmap_placed(res, false)
}

unsafe fn unmap_placed(res: &ID3D12Resource, immediate_cool: bool) -> Vec<ID3D12Resource> {
    let _levels = part(Part::Levels);
    let orig_key = res.as_raw() as usize;
    let deferred_real = if is_deferred(orig_key) {
        let Some(real_res) = materialized_resource(orig_key) else { return Vec::new() };
        Some(real_res)
    } else {
        None
    };
    let mut to_drop = Vec::new();
    let res = deferred_real.as_ref().unwrap_or(res);
    let mut dev: Option<ID3D12Device> = None;
    if res.GetDevice(&mut dev).is_ok() {
        if let Some(dev) = dev {
            let mut completion = super::super::present::queue_completion_snapshot();
            completion.active.extend(super::super::title_textures::upload_queues());
            to_drop = unmap_placed_with(res, &dev, immediate_cool, completion, || {});
        }
    }
    if let Some(real) = deferred_real {
        to_drop.push(real);
    }
    to_drop
}

pub(super) unsafe fn unmap_placed_with(
    res: &ID3D12Resource,
    dev: &ID3D12Device,
    immediate_cool: bool,
    completion: super::super::present::QueueCompletionSnapshot,
    before_signal: impl FnOnce(),
) -> Vec<ID3D12Resource> {
    unmap_placed_with_hooks(
        res,
        dev,
        immediate_cool,
        completion,
        || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
        before_signal,
    )
}

pub(super) unsafe fn unmap_placed_with_hooks(
    res: &ID3D12Resource,
    dev: &ID3D12Device,
    immediate_cool: bool,
    completion: super::super::present::QueueCompletionSnapshot,
    make_fence: impl FnMut() -> Option<ID3D12Fence>,
    before_signal: impl FnOnce(),
) -> Vec<ID3D12Resource> {
    let dev_key = dev.as_raw() as usize;
    let active = completion.active;
    let key = res.as_raw() as usize;
    // 1. Short check under `PAGES` whether this target is still mapped.
    let still_mapped = {
        let g = lock_pages();
        g.get(&dev_key)
            .and_then(Option::as_ref)
            .is_some_and(|pages| pages.targets.get(&key).is_some_and(|target| target.mapped))
    };
    if !still_mapped {
        super::super::present::drop_later(active);
        return Vec::new();
    }
    // 2. Allocate per-queue completion fences with `PAGES` unlocked so driver kernel calls
    //    cannot block other threads waiting on `PAGES`.
    let Some((marks, signals)) = Pages::mark_unmap_with(dev, &active, &completion.retiring, completion.blocked, make_fence) else {
        super::super::present::drop_later(active);
        crate::xlog_warn!("D3D12.X: could not guard a superseded texture unmap; keeping its mapping");
        return Vec::new();
    };
    let observed = held_unmap_completions(dev_key);
    // 3. Re-lock `PAGES`, verify the target is still mapped, and record the held unmap. If it
    //    was already unmapped in between, return the unused fences to drop outside `PAGES`.
    let result = {
        let mut g = lock_pages();
        match g.get_mut(&dev_key).and_then(Option::as_mut) {
            Some(pages) if pages.targets.get(&key).is_some_and(|target| target.mapped) => {
                let target = pages.targets.get_mut(&key).unwrap();
                let held = HeldUnmap {
                    res: res.clone(),
                    total: target.total,
                    used: std::mem::take(&mut target.used),
                    used_extra: std::mem::take(&mut target.used_extra),
                    level_tiles: take_level_tiles(target.levels.as_mut()),
                    marks,
                    immediate_cool,
                    put_off_since: None,
                };
                target.mapped = false;
                pages.mapped_dirty.remove(&key);
                if super::super::real::view_at_release_active() {
                    super::super::real::note_view_at_pages_bytes(key, 0);
                }
                pages.held_unmaps.push(held);
                let done = pages.release_held_unmaps(std::time::Instant::now(), |fence| {
                    observed_completion(&observed, fence, |known, current| known.as_raw() == current.as_raw())
                });
                Ok((done, signals))
            }
            _ => Err((marks, signals)),
        }
    };
    let (done, signals) = match result {
        Ok(marked) => marked,
        Err((unused_marks, unused_signals)) => {
            drop((unused_marks, unused_signals));
            super::super::present::drop_later(active);
            return Vec::new();
        }
    };
    before_signal();
    super::super::console_heap::sweep_retained_in_flight_fences();
    match super::super::console_heap::signal_prepared_queue_fences(active, signals) {
        Ok(marks) => {
            // Keep an independent owner for every successfully signalled fence through GPU
            // completion so cancelling `HeldUnmap` in `remap_if_unmapped` cannot destroy an
            // in-flight fence while the queue is still stalled before `Signal(1)`.
            super::super::console_heap::retain_in_flight_fences(marks.into_iter().map(|(f, _)| f).collect());
        }
        Err(signaled) => {
            super::super::console_heap::retain_in_flight_fences(signaled);
            crate::xlog_warn!("D3D12.X: could not signal a superseded texture unmap marker; keeping its mapping");
        }
    }
    done
}

/// Result of `remap_if_unmapped`: distinguishes transient `UCL_LOCAL_BUDGET` refusals (which
/// callers must keep pending for retry) from permanent non-tracked resources.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum RemapOutcome {
    Mapped,
    NotTracked,
    RefusedBudget,
    Failed,
}

/// Re-map a previously unmapped placed texture when the newer placement shadowing it is released,
/// and refresh `placements::Registry` physical-home ranges strictly outside `PAGES` when remapping
/// bound the target onto updated physical homes.
pub(in crate::hle::d3d12x) unsafe fn remap_if_unmapped(res: &ID3D12Resource) -> RemapOutcome {
    let mut released = Vec::new();
    let (outcome, updated_ranges) = remap_if_unmapped_with_ranges(res, &mut released);
    drop(released);
    if let Some((placement_key, ranges)) = updated_ranges {
        super::super::placements::update_physical_ranges(placement_key, ranges);
    }
    if outcome == RemapOutcome::Mapped {
        bind_overlapping_lazy_sampled_for_resource(res);
    }
    outcome
}

/// Eagerly materialize and bind any deferred or lazy-level sampled textures overlapping `res`
/// (must be called strictly outside `placements::REGISTRY` and `PAGES`).
pub(in crate::hle::d3d12x) unsafe fn bind_overlapping_lazy_sampled_for_resource(res: &ID3D12Resource) {
    if !any_deferred() && LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    let mut dev: Option<ID3D12Device> = None;
    if res.GetDevice(&mut dev).is_err() {
        return;
    }
    let Some(dev) = dev else { return };
    let dev_key = dev.as_raw() as usize;
    let key = res.as_raw() as usize;
    let info = {
        let g = lock_pages();
        g.get(&dev_key)
            .and_then(Option::as_ref)
            .and_then(|pages| {
                let t = pages.targets.get(&key)?;
                if !t.mapped || t.levels.is_some() {
                    return None;
                }
                let meta = pages.target_meta(key, t.va);
                Some((meta.raw_va, t.va, t.console_bytes, t.total))
            })
    };
    if let Some((raw_va, va, console_bytes, total)) = info {
        bind_overlapping_lazy_sampled(dev_key, key, raw_va, va, console_bytes, total);
    }
}

/// Like [`remap_if_unmapped`], returning any refreshed `(placement_key, physical_ranges)` instead
/// of locking `placements::REGISTRY`, and appending any `ID3D12Resource` references to drop
/// (materialized deferred targets and cancelled `HeldUnmap::res`) to `released` so callers
/// holding `REGISTRY` (such as `placements::map_again`) drop them strictly after unlocking
/// `REGISTRY`.
pub(in crate::hle::d3d12x) unsafe fn remap_if_unmapped_with_ranges(
    res: &ID3D12Resource,
    released: &mut Vec<ID3D12Resource>,
) -> (RemapOutcome, Option<(usize, Vec<(usize, usize)>)>) {
    let orig_key = res.as_raw() as usize;
    let deferred_real = if is_deferred(orig_key) {
        let Some(real_res) = materialized_resource(orig_key) else {
            return (RemapOutcome::Mapped, None);
        };
        Some(real_res)
    } else {
        None
    };
    let (outcome, updated_ranges, cancelled_res) =
        remap_if_unmapped_inner(deferred_real.as_ref().unwrap_or(res));
    if let Some(res) = cancelled_res {
        released.push(res);
    }
    if let Some(real) = deferred_real {
        released.push(real);
    }
    (outcome, updated_ranges)
}

unsafe fn remap_if_unmapped_inner(
    res: &ID3D12Resource,
) -> (RemapOutcome, Option<(usize, Vec<(usize, usize)>)>, Option<ID3D12Resource>) {
    let mut dev: Option<ID3D12Device> = None;
    if res.GetDevice(&mut dev).is_err() {
        return (RemapOutcome::NotTracked, None, None);
    }
    let Some(dev) = dev else { return (RemapOutcome::NotTracked, None, None) };
    let key = res.as_raw() as usize;
    let (outcome, updated_ranges, pending_prio, reupload_notice) = {
        let mut g = lock_pages();
        let Some(Some(pages)) = g.get_mut(&(dev.as_raw() as usize)) else {
            return (RemapOutcome::NotTracked, None, None);
        };
        let Some((va, console_bytes, total, mapped)) = pages.targets.get(&key).map(|t| (t.va, t.console_bytes, t.total, t.mapped)) else {
            return (RemapOutcome::NotTracked, None, None);
        };
        if mapped {
            return (RemapOutcome::Mapped, None, None);
        }
        // A deferred unmap never changed the resource's tiles. Cancel it and restore their ownership.
        if let Some(index) = pages.held_unmaps.iter().position(|held| held.res.as_raw() as usize == key) {
            let HeldUnmap {
                res: held_res,
                used,
                used_extra,
                level_tiles,
                marks,
                ..
            } = pages.held_unmaps.swap_remove(index);
            let mut skipped_while_unmapped = false;
            if let Some(target) = pages.targets.get_mut(&key) {
                target.used = used;
                target.used_extra = used_extra;
                if let Some(levels) = target.levels.as_mut().filter(|levels| levels.group_tiles.len() == level_tiles.len()) {
                    levels.group_tiles = level_tiles;
                } else {
                    for (used, used_extra) in level_tiles {
                        target.used.extend(used);
                        target.used_extra.extend(used_extra);
                    }
                }
                target.mapped = true;
                skipped_while_unmapped = std::mem::take(&mut target.upload_skipped_while_unmapped);
                if super::super::real::view_at_release_active() {
                    super::super::real::note_view_at_pages_bytes(key, target_mapped_bytes(target));
                }
            }
            let meta_placement_key = pages.target_meta(key, va).placement_key;
            let phys_dirty = pages.alias_meta.get(&key).is_some_and(|m| m.phys_dirty);
            let (updated_ranges, mut reupload_notice) = if should_rebind_cancelled_held_unmap(
                alias_invalidate_enabled(),
                phys_dirty,
                current_remap_seq(),
                pages.last_remap_seq,
            ) {
                let rebind = pages.rebind_target_phys(&dev, res, key, std::time::Instant::now(), true);
                if rebind.refused_budget {
                    let over_ceiling = local_budget::local_over_budget_active()
                        || local_budget::hard_reclaim_active();
                    pages.pause_mapped_dirty_retries(
                        local_budget::reclaim_open_epoch(),
                        std::time::Instant::now(),
                        over_ceiling,
                    );
                }
                match rebind.rebound {
                    Some(note) => {
                        let reupload = note.reupload.map(|kind| (note.placement_key, kind));
                        (Some((note.placement_key, note.ranges)), reupload)
                    }
                    None => (None, None),
                }
            } else {
                (None, None)
            };
            if skipped_while_unmapped {
                reupload_notice = Some((meta_placement_key, RebindReupload::WholeIncludeTarget));
            }
            let pending_prio = pages.take_pending_priorities();
            drop(g);
            drop(marks);
            if !pending_prio.is_empty() {
                super::super::residency_priority::apply_heaps(&dev, &pending_prio);
            }
            if let Some(notice) = reupload_notice {
                super::super::title_textures::note_vram_tiles_rebound(&[notice]);
            }
            return (RemapOutcome::Mapped, updated_ranges, Some(held_res));
        }
        // (lazy levels: they get their pages again with their next texels; on Tier 1 re-bind to the
        // shared zero tile first since the completed held unmap left them NULL)
        if pages.targets.get(&key).is_some_and(|t| t.levels.is_some()) {
            if pages.zero_heap.is_some() {
                pages.map_zero_range(res, 0, total);
            }
            let mut skipped_while_unmapped = false;
            if let Some(t) = pages.targets.get_mut(&key) {
                t.mapped = true;
                skipped_while_unmapped = std::mem::take(&mut t.upload_skipped_while_unmapped);
                if super::super::real::view_at_release_active() {
                    super::super::real::note_view_at_pages_bytes(key, target_mapped_bytes(t));
                }
            }
            pages.mapped_dirty.remove(&key);
            let meta = pages.target_meta(key, va);
            let placement_key = meta.placement_key;
            if let Some(m) = pages.alias_meta.get_mut(&key) {
                m.phys_dirty = false;
            }
            let updated_ranges = if alias_invalidate_enabled() {
                resolve_target_physical_ranges(meta.raw_va, va, console_bytes, total)
                    .map(|ranges| (placement_key, ranges))
            } else {
                None
            };
            drop(g);
            let kind = if skipped_while_unmapped {
                RebindReupload::WholeIncludeTarget
            } else {
                RebindReupload::WholeSampled
            };
            super::super::title_textures::note_vram_tiles_rebound(&[(placement_key, kind)]);
            return (RemapOutcome::Mapped, updated_ranges, None);
        }
        let meta = pages.target_meta(key, va);
        let placement_key = meta.placement_key;
        // Hot `gpu_owned` (RT/DS/UAV) targets must never be refused back to NULL tiles under soft
        // `UCL_LOCAL_BUDGET`; cold sampled textures remain budget-refusable and retry on reclaim.
        let allow_budget_refusal = !gpu_owned(res.GetDesc().Flags.0 as u32);
        let mut skipped_while_unmapped = false;
        let (outcome, updated_ranges) =
            match pages.bind_with_raw_checked(&dev, res, meta.raw_va, va, console_bytes, total, allow_budget_refusal) {
            BindOutcome::Bound(used, used_extra) => {
                let updated_ranges = remapped_ranges_for_keys(alias_invalidate_enabled(), placement_key, &used);
                pages.mapped_dirty.remove(&key);
                if let Some(m) = pages.alias_meta.get_mut(&key) {
                    m.phys_dirty = false;
                }
                if let Some(t) = pages.targets.get_mut(&key) {
                    pages.gpu_pages.extend(used.iter().copied());
                    t.used = used;
                    t.used_extra = used_extra;
                    t.mapped = true;
                    skipped_while_unmapped = std::mem::take(&mut t.upload_skipped_while_unmapped);
                    if super::super::real::view_at_release_active() {
                        super::super::real::note_view_at_pages_bytes(key, target_mapped_bytes(t));
                    }
                    if let Some(tm) = t.texels.as_mut() {
                        if tm.resident_texels == 0 && tm.total_texels > 0 {
                            tm.resident_texels = tm.total_texels;
                            TEXEL_STATS[3].fetch_add(tm.total_texels, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
                (RemapOutcome::Mapped, updated_ranges)
            }
            BindOutcome::RefusedBudget => {
                local_budget::note_remap_refused_attempt();
                (RemapOutcome::RefusedBudget, None)
            }
            BindOutcome::Failed => (RemapOutcome::Failed, None),
        };
        let reupload_notice = (outcome == RemapOutcome::Mapped).then(|| {
            let kind = if skipped_while_unmapped {
                RebindReupload::WholeIncludeTarget
            } else {
                RebindReupload::WholeSampled
            };
            (placement_key, kind)
        });
        (outcome, updated_ranges, pages.take_pending_priorities(), reupload_notice)
    };
    if !pending_prio.is_empty() {
        super::super::residency_priority::apply_heaps(&dev, &pending_prio);
    }
    if let Some(notice) = reupload_notice {
        super::super::title_textures::note_vram_tiles_rebound(&[notice]);
    }
    (outcome, updated_ranges, None)
}

#[cfg(test)]
pub(super) static POOL_REUSED_TILES_FOR_TEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(in crate::hle::d3d12x) fn pool_reused_tile_count_for_test() -> u64 {
    POOL_REUSED_TILES_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn flush_cooling_tiles_for_test() -> usize {
    let mut moved = 0usize;
    let mut g = lock_pages();
    for pages in g.values_mut().flatten() {
        while let Some(CoolingEntry(tile, _, proof)) = pages.pool.cooling.pop_front() {
            if proof.is_some() {
                pages.pool.fenced_cooling = pages.pool.fenced_cooling.saturating_sub(1);
            }
            pages.pool.return_cooled_tile(tile);
            moved += 1;
        }
    }
    moved
}

/// A resource released: its pages are no longer its.
pub(super) fn forget_pages(resource: usize, held: bool) -> Option<RecycleInfo> {
    forget_adopted_page_target(resource);
    clear_owed_all(resource);
    let mut g = PAGES.lock().unwrap();
    let now = std::time::Instant::now();
    for (&dev_key, slot) in g.iter_mut() {
        let Some(pages) = slot.as_mut() else { continue };
        let Some(mut t) = pages.remove_target(resource) else { continue };
        if let Some(l) = &t.levels {
            let mapped = l.mapped_tiles();
            if l.trimmed_min_mip > 0 {
                TRIMMED_TEXTURE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
            if l.refused_min_mip > 0 {
                REFUSED_CLAMP_TEXTURE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
            LEVEL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            LEVEL_STATS[1].fetch_sub(t.total as u64, std::sync::atomic::Ordering::Relaxed);
            LEVEL_STATS[2].fetch_sub(mapped, std::sync::atomic::Ordering::Relaxed);
            if super::super::memory_report::tile_telemetry_enabled() {
                DESTROYED_LAZY_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if mapped == 0 {
                    DESTROYED_LAZY_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    DESTROYED_LAZY_STATS[4].fetch_add(t.total.div_ceil(32) as u64, std::sync::atomic::Ordering::Relaxed);
                    if t.touch_mask == 0 {
                        DESTROYED_LAZY_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    } else if t.touch_mask == TOUCH_SRV {
                        DESTROYED_LAZY_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        record_texel_remove(&t.texels);
        if t.mapped {
            pages.release_tiles(t.used, t.used_extra, now, false);
            for (used, used_extra) in take_level_tiles(t.levels.as_mut()) {
                pages.release_tiles(used, used_extra, now, false);
            }
        }
        drop(g);
        upload_pins::forget_resource(resource);
        return (held && reserved_pool_enabled())
            .then(|| t.recycle.map(|key| RecycleInfo { dev_key, key, total: t.total, was_mapped: t.mapped }))
            .flatten();
    }
    drop(g);
    upload_pins::forget_resource(resource);
    None
}

/// Heaps of every kind of resource in one (resource heap tier 2) – else no arenas.
pub(super) fn tier2(dev: &ID3D12Device) -> bool {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_ok() && o.ResourceHeapTier.0 >= 2 }
}

/// A sampled texture of the title at `va` (`desc`: the PC description, `console_bytes` its size on
/// the console) backed by shared 64 KiB video-memory pages; None when reserved placement is not
/// available (the caller falls back to a committed resource).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub unsafe fn place_pages(
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    console_bytes: Option<u64>,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    place_pages_with_reason(this, va, desc, state, clear, console_bytes, riid, ppv).ok()
}

#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn place_pages_with_reason(
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    console_bytes: Option<u64>,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Result<HRESULT, super::super::title_textures::CommittedReason> {
    use super::super::title_textures::CommittedReason;
    local_budget::clear_budget_refused_place();
    let Some(dev) = ID3D12Device::from_raw_borrowed(&this) else {
        log_sampled_fallback(CommittedReason::NoTier2OrArenas, va, desc, console_bytes, None);
        return Err(CommittedReason::NoTier2OrArenas);
    };
    if !tier2(dev) || std::env::var_os("UCL_VRAM_ARENAS").is_some() {
        log_sampled_fallback(CommittedReason::NoTier2OrArenas, va, desc, console_bytes, None);
        return Err(CommittedReason::NoTier2OrArenas);
    }
    if console_has_packed_3d_mips(desc) {
        log_sampled_fallback(CommittedReason::Packed3dMips, va, desc, console_bytes, None);
        return Err(CommittedReason::Packed3dMips);
    }
    // Single-slice 2D textures get per-mip-level lazy groups (`level_tiling`); 2D arrays/cubemaps
    // get a whole-resource lazy zero-tile group (`Levels::whole`) so unstreamed arrays take 0 VRAM.
    // Strip `ALLOW_SIMULTANEOUS_ACCESS` / `ALLOW_CROSS_ADAPTER` on read-only sampled textures so
    // reserved resource creation and lazy residency admit them cleanly.
    let clean_desc = D3D12_RESOURCE_DESC { Flags: sampled_reserved_flags(desc.Flags), ..*desc };
    let lazy = level_pages() && clean_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && clean_desc.DepthOrArraySize >= 1 && clean_desc.SampleDesc.Count == 1 && clean_desc.Flags == D3D12_RESOURCE_FLAG_NONE;
    // (as `place`: without a size every PC tile went on the title's pages from `va` on)
    let console_bytes = console_bytes.or_else(|| {
        let least = least_texture_bytes(&clean_desc);
        note_unknown_size(&clean_desc, least);
        least
    });
    let res = place_on_pages_reason(dev, this, va, &clean_desc, state, clear, console_bytes, false, lazy, riid, ppv);
    if let (Ok(hr), Some(bytes)) = (res, console_bytes) {
        if hr >= 0 && super::super::sparse::may_demote(bytes as usize) {
            if let Some(va) = canonical_va_for_demote(va) {
                within(Part::Sparse, || super::super::sparse::demote_texture_tiles(va, bytes as usize));
            }
        }
    }
    res
}

/// XG and the PC driver pack volume mip tails differently. Keep these textures on the
/// detile/upload path rather than mapping title pages directly onto the driver's packed tail.
pub(super) fn console_has_packed_3d_mips(desc: &D3D12_RESOURCE_DESC) -> bool {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D || desc.MipLevels <= 1 {
        return false;
    }
    let mut console_desc = [0u8; 0x38];
    unsafe {
        std::ptr::copy_nonoverlapping(
            desc as *const _ as *const u8,
            console_desc.as_mut_ptr(),
            console_desc.len(),
        )
    };
    crate::hle::xg::Texture::new(&console_desc)
        .ok()
        .and_then(|t| t.texels().map(|s| s.depth > 0 && s.first_tail < s.chain.levels.len()))
        .unwrap_or(false)
}

/// The least a texture of `desc` takes on the console – the texels of its first level, one
/// after the other (a block-compressed format's by its blocks, a multisampled one's once) – for
/// a texture whose size there is not known: the pages it has to itself at its address. The PC's
/// tiles past those pages are its own (`owned_pages`), not the pages of what the title placed
/// behind it. None: a buffer, or a 1D texture.
pub(super) fn least_texture_bytes(desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        return None;
    }
    let (w, h, d) = (desc.Width, desc.Height as u64, desc.DepthOrArraySize as u64);
    let bytes = match desc.Format.0 {
        // BC1 and BC4: 8 bytes a 4x4 block; BC2, BC3, BC5, BC6H and BC7: 16
        f @ (70..=84 | 94..=99) => w.div_ceil(4) * h.div_ceil(4) * if matches!(f, 70..=72 | 79..=81) { 8 } else { 16 } * d,
        _ => w * h * d * super::super::targets::texel_bytes(desc.Format) as u64,
    };
    Some(bytes).filter(|&b| b != 0)
}

/// A texture placed without a known console size, once for each kind: what `least_texture_bytes`
/// stands in for.
fn note_unknown_size(desc: &D3D12_RESOURCE_DESC, least: Option<u64>) {
    static SEEN: Mutex<Option<HashSet<(i32, i32, i32, u32)>>> = Mutex::new(None);
    let kind = (desc.Dimension.0, desc.Format.0, desc.Flags.0, desc.SampleDesc.Count);
    if SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert(kind) {
        crate::xlog_info!(
            "D3D12.X: a texture's size on the console is not known (dimension {}, {}x{}x{}, {} mips, format {}, flags {:#x}, {} samples): it keeps {} of the title's pages to itself",
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.MipLevels,
            desc.Format.0,
            desc.Flags.0,
            desc.SampleDesc.Count,
            least.map_or("none".to_string(), |b| format!("{} KiB", b >> 10))
        );
    }
}

/// Log once per title VA when a new arena heap overlaps an existing live arena (for example,
/// because `(va - existing.base) % align != 0`), or when a sampled alias misses a covering arena.
fn log_arena_overlap(kind: &str, va: usize, bytes: usize, align: usize, ov: ArenaOverlap) {
    static SEEN: Mutex<Option<HashSet<(bool, usize)>>> = Mutex::new(None);
    let is_miss = kind == "alias miss";
    if !SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert((is_miss, va)) {
        return;
    }
    if va >= ov.base && (va - ov.base) % align != 0 {
        crate::xlog_info!(
            "D3D12.X: arena {kind}: va {va:#x} overlaps arena id {} (offset {:#x} misaligned for align {align:#x}; existing {:#x}..{:#x}, bytes {bytes:#x})",
            ov.id,
            va - ov.base,
            ov.base,
            ov.base.saturating_add(ov.size),
        );
    } else {
        crate::xlog_info!(
            "D3D12.X: arena {kind}: va {va:#x} (bytes {bytes:#x}, align {align:#x}) overlaps arena id {} ({:#x}..{:#x}, arena_align {:#x})",
            ov.id,
            ov.base,
            ov.base.saturating_add(ov.size),
            ov.align,
        );
    }
}

/// A GPU-owned texture of the title at `va` (`desc`: the PC description, `console_bytes` its
/// size on the console): on the title's pages there, else in the arena for that address (None:
/// neither – the caller makes a resource of its own).
#[allow(clippy::too_many_arguments)]
pub unsafe fn place(this: *mut c_void, va: usize, desc: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void, console_bytes: Option<u64>, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    local_budget::clear_budget_refused_place();
    let raw_va = va;
    let va = canonical_va(va);
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    if !tier2(dev) {
        return None;
    }
    // (a 3D render target's size on the console is not modelled: without one, every PC tile of
    // it went on the title's pages from `va` on – more of them than the console's texture takes,
    // so the last ones were the first pages of the title's next texture)
    let console_bytes = console_bytes.or_else(|| {
        let least = least_texture_bytes(desc);
        note_unknown_size(desc, least);
        least
    });
    let mut budget_refused_pages = false;
    if std::env::var_os("UCL_VRAM_ARENAS").is_none() {
        match place_on_pages_reason(dev, this, raw_va, desc, state, clear, console_bytes, true, false, riid, ppv) {
            Ok(hr) => {
                if hr >= 0 {
                    if let Some(bytes) = console_bytes {
                        within(Part::Sparse, || super::super::sparse::demote_texture_tiles(va, bytes as usize));
                    }
                }
                return Some(hr);
            }
            Err(reason) => {
                if should_abort_arena_fallback_for_native_depth_uav(desc.Flags.0 as u32, reason) {
                    return None;
                }
            }
        }
        budget_refused_pages = local_budget::take_budget_refused_place();
    }
    // A GPU-owned texture whose title VA is not 64 KiB aligned (e.g. a 640x360 R32_UINT UAV at
    // 0x1357007400) still gets a valid PC ID3D12Heap starting at heap offset 0 (`a.base = va`,
    // `(va - a.base) % align == 0`), so same-VA sampled aliases (`place_in_existing_arena`) can
    // share the exact same GPU memory instead of falling back to disconnected committed copies.
    let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[*desc]));
    if info.SizeInBytes == u64::MAX || info.SizeInBytes == 0 {
        if budget_refused_pages {
            local_budget::mark_budget_refused_place();
        }
        return None;
    }
    let align = (info.Alignment as usize).max(PAGE);
    let arena_va = crate::hle::kernelx::resolve_contiguous_physical_home(va, info.SizeInBytes as usize)
        .filter(|&h| h as u64 % info.Alignment.max(1) == 0)
        .unwrap_or(va);
    // Keep castable-eligible misaligned GPU targets out of arenas so transient misaligned
    // allocations do not explode overlapping arena heaps; the caller creates them as castable
    // `CreateCommittedResource3` primaries (`register_castable_primary`) so same-VA aliases share
    // the single resource with 0 VRAM. Non-castable misaligned textures (or `UCL_CASTABLE_ALIAS=0` /
    // non-OPTIONS12 adapters) still fall through to arena sharing as a fallback.
    if arena_va % align != 0 && super::castable_primary_eligible(dev, desc) {
        if budget_refused_pages {
            local_budget::mark_budget_refused_place();
        }
        return None;
    }
    let now = std::time::Instant::now();
    let dev_key = dev.as_raw() as usize;
    // Try reusing any matching existing arena first (even if past `IDLE` age or while queues are
    // unavailable) so a fitting arena is never detached just to force a new `CreateHeap`.
    let bytes = info.SizeInBytes as usize;
    let arena_size = bytes.div_ceil(align) * align;
    let mut created_arena = false;
    let mut budget_refused = budget_refused_pages;
    let mut taken = within(Part::OtherWait, || ARENAS.lock().unwrap())
        .take_existing(dev_key, arena_va, bytes, align);
    let take_or_make_unlocked = |enforce_budget: bool,
                                     created_flag: &mut bool,
                                     refused_flag: &mut bool|
     -> Option<(ID3D12Heap, usize, u64)> {
        if let Some(hit) = within(Part::OtherWait, || ARENAS.lock().unwrap())
            .take_existing(dev_key, arena_va, bytes, align)
        {
            return Some(hit);
        }
        // Strictly unlocked across `local_budget::reserve` (DXGI COM) and `dev.CreateHeap`.
        let candidate = match arena_heap_with_budget(dev, arena_va, arena_size, align, enforce_budget) {
            ArenaHeapOutcome::Created(h) => h,
            ArenaHeapOutcome::RefusedBudget => {
                *refused_flag = true;
                return None;
            }
            ArenaHeapOutcome::Failed => return None,
        };
        let (winner, unused, overlap) = {
            let mut arenas = within(Part::OtherWait, || ARENAS.lock().unwrap());
            let ov = arenas.overlapping_for(dev_key, arena_va, arena_size);
            let (winner, unused) = arenas.insert_or_take_existing(dev_key, arena_va, bytes, align, arena_size, candidate);
            let overlap = if unused.is_none() { ov } else { None };
            (winner, unused, overlap)
        };
        if let Some(loser) = unused {
            // Another thread created a fitting arena while we were unlocked; drop loser unlocked.
            drop(loser);
        } else {
            *created_flag = true;
            if let Some(ov) = overlap {
                log_arena_overlap("overlap", arena_va, bytes, align, ov);
            }
        }
        Some(winner)
    };
    let mut arena_budget_refused = false;
    if taken.is_none() {
        // Retire expired non-matching arenas only when a Ready device queue snapshot is available,
        // reconciling against `QUEUES` state generation after detachment (with rollback on failure).
        if within(Part::OtherWait, || ARENAS.lock().unwrap()).has_expired_for(dev_key, now) {
            let (sealed, _, arena_count) = detach_and_retire(
                dev,
                dev_key,
                None,
                true,
                || {
                    let expired = within(Part::OtherWait, || ARENAS.lock().unwrap()).sweep_dropped_arenas_for(dev_key, now);
                    (RetireCandidates { pools: Vec::new(), arenas: expired, small_tex: Vec::new() }, None)
                },
                None,
            );
            if sealed && arena_count > 0 {
                super::super::late_release::drain_known(false);
            }
        }
        taken = take_or_make_unlocked(true, &mut created_arena, &mut arena_budget_refused);
        budget_refused |= arena_budget_refused;
    }
    if taken.is_none() {
        // Soft budget refusal uses the rate-limited, segment-scoped reclaim path; genuine
        // `CreateHeap` failures still run full unconditional OOM reclaim before retrying.
        if arena_budget_refused {
            let _ = reclaim_for_soft_budget_refusal(dev, dev_key, arena_size as u64);
        } else {
            reclaim_under_pressure_as(dev, dev_key, OomCaller::Placement);
        }
        taken = take_or_make_unlocked(false, &mut created_arena, &mut budget_refused);
    }
    let Some((heap, offset, id)) = taken else {
        if budget_refused {
            local_budget::mark_budget_refused_place();
        }
        return None;
    };
    if created_arena {
        super::super::residency_priority::set_heap(
            dev,
            &heap,
            super::super::residency_priority::ResidencyTier::High,
        );
    }
    let mut used_castable: Option<(&'static [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT], u32, bool)> = None;
    let hr = if relaxed_format_casting_supported(dev) {
        if let Some((fmts, (pc_state, layout, overridden))) =
            castable_formats_for(desc).zip(castable_initial_state_and_layout(state, desc.Flags.0 as u32))
        {
            match within(Part::Driver, || {
                super::super::real::dev_create_placed_resource2_castable(
                    this, heap.as_raw() as usize, offset, desc, layout, clear, fmts, riid, ppv,
                )
            }) {
                Some(hr2) if hr2 >= 0 && !(*ppv).is_null() => {
                    used_castable = Some((fmts, pc_state, overridden));
                    hr2
                }
                _ => within(Part::Driver, || super::super::real::dev_create_placed_resource(this, heap.as_raw() as usize, offset, desc as *const _ as usize, state as usize, clear as usize, riid, ppv)),
            }
        } else {
            within(Part::Driver, || super::super::real::dev_create_placed_resource(this, heap.as_raw() as usize, offset, desc as *const _ as usize, state as usize, clear as usize, riid, ppv))
        }
    } else {
        within(Part::Driver, || super::super::real::dev_create_placed_resource(this, heap.as_raw() as usize, offset, desc as *const _ as usize, state as usize, clear as usize, riid, ppv))
    };
    if hr < 0 || (*ppv).is_null() {
        ARENAS.lock().unwrap().release(id, now);
        if budget_refused {
            local_budget::mark_budget_refused_place();
        }
        return None;
    }
    local_budget::clear_budget_refused_place();
    PLACED_TEXTURES.insert(*ppv as usize, ());
    ARENA_OF.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(*ppv as usize, id);
    if let (Some((fmts, pc_state, overridden)), Some(res)) = (used_castable, ID3D12Resource::from_raw_borrowed(&*ppv)) {
        register_castable_primary_with_override(dev_key, va, desc, pc_state, overridden, res, fmts);
    }
    // (an arena has no tiles to unmap: nothing is superseded)
    drop(super::super::placements::placed(*ppv as usize, va, (va, va + info.SizeInBytes as usize), super::super::placements::Backing::Arena(id), super::super::placements::Kind::Target, desc));
    if hr >= 0 {
        within(Part::Sparse, || super::super::sparse::demote_texture_tiles(va, console_bytes.unwrap_or(info.SizeInBytes) as usize));
    }
    Some(hr)
}

/// Place a sampled texture at `va` inside an already-existing GPU-owned `Arena` (never creating a
/// new arena) so format aliases over misaligned or non-tiled GPU-owned targets (e.g.
/// `R9G9B9E5_SHAREDEXP` SRV over an `R32_UINT` UAV at a non-64 KiB-aligned VA) share the exact
/// same PC `ID3D12Heap` memory. Returns `None` when no existing arena fits.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn place_in_existing_arena(
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if MADE_BYTES.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return None;
    }
    let va = canonical_va(va);
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let dev_key = dev.as_raw() as usize;
    let phys_first = (va % PAGE == 0)
        .then(|| crate::hle::kernelx::resolve_title_page_homes(va, 1).into_iter().next())
        .flatten();
    if !within(Part::OtherWait, || ARENAS.lock().unwrap()).has_covering(dev_key, va, phys_first) {
        return None;
    }
    let info = within(Part::Driver, || dev.GetResourceAllocationInfo(0, &[*desc]));
    if info.SizeInBytes == u64::MAX || info.SizeInBytes == 0 {
        return None;
    }
    let align = (info.Alignment as usize).max(PAGE);
    let bytes = info.SizeInBytes as usize;
    let arena_va = crate::hle::kernelx::resolve_contiguous_physical_home(va, bytes)
        .filter(|&h| h as u64 % info.Alignment.max(1) == 0)
        .unwrap_or(va);
    let (taken, overlap) = {
        let mut arenas = within(Part::OtherWait, || ARENAS.lock().unwrap());
        match arenas.take_existing(dev_key, arena_va, bytes, align) {
            Some(hit) => (Some(hit), None),
            None => (None, arenas.overlapping_for(dev_key, arena_va, bytes)),
        }
    };
    let Some((heap, offset, id)) = taken else {
        if let Some(ov) = overlap {
            log_arena_overlap("alias miss", arena_va, bytes, align, ov);
        }
        return None;
    };
    let hr = within(Part::Driver, || {
        super::super::real::dev_create_placed_resource(
            this,
            heap.as_raw() as usize,
            offset,
            desc as *const _ as usize,
            state as usize,
            clear as usize,
            riid,
            ppv,
        )
    });
    if hr < 0 || (*ppv).is_null() {
        ARENAS.lock().unwrap().release(id, std::time::Instant::now());
        return None;
    }
    PLACED_TEXTURES.insert(*ppv as usize, ());
    ARENA_OF.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(*ppv as usize, id);
    drop(super::super::placements::placed(
        *ppv as usize,
        va,
        (va, va + bytes),
        super::super::placements::Backing::Arena(id),
        super::super::placements::Kind::Sampled,
        desc,
    ));
    Some(hr)
}

#[cfg(test)]
mod placement_drop_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use std::collections::HashMap;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    use super::super::deferred::{DeferredEntry, DEFERRED, DEFERRED_LIVE_COUNT};
    use super::super::{sweep_idle_pages_for_test, VRAM_TEST_LOCK};
    use super::{
        place_pages, remap_if_unmapped_with_ranges, unmap_placed_with, unmap_superseded_target,
        RemapOutcome,
    };
    use crate::hle::d3d12x::{console_heap, present::QueueCompletionSnapshot, queue_submit, real};

    /// `unmap_placed_with`, `unmap_superseded_target`, and `remap_if_unmapped_with_ranges` must
    /// return every `ID3D12Resource` to drop (completed `HeldUnmap::res`, cancelled
    /// `HeldUnmap::res`, and materialized `deferred_real`) rather than dropping them internally
    /// while a caller holds `placements::REGISTRY`.
    #[test]
    fn unmap_placed_and_remap_return_completed_cancelled_and_deferred_resources() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(
                None,
                windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0,
            ) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            real::adopt(dev.as_raw(), real::Kind::Device);
            let queue: ID3D12CommandQueue =
                dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let qraw = queue.as_raw() as usize;

            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let riid =
                &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let mut raw_a = std::ptr::null_mut();
            let hr_a = place_pages(
                dev.as_raw(),
                0x7_6800_0000,
                &desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                std::ptr::null(),
                None,
                riid,
                &mut raw_a,
            );
            if hr_a.is_none_or(|hr| hr < 0) || raw_a.is_null() {
                queue_submit::release(qraw, || 0);
                return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
            }
            let mut raw_b = std::ptr::null_mut();
            let hr_b = place_pages(
                dev.as_raw(),
                0x7_6900_0000,
                &desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                std::ptr::null(),
                None,
                riid,
                &mut raw_b,
            );
            if hr_b.is_none_or(|hr| hr < 0) || raw_b.is_null() {
                drop(ID3D12Resource::from_raw(raw_a));
                queue_submit::release(qraw, || 0);
                return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
            }
            let res_a = ID3D12Resource::from_raw(raw_a);
            let res_b = ID3D12Resource::from_raw(raw_b);
            let dev_key = dev.as_raw() as usize;

            // 1. Hold an unmap for `res_a` on `queue`, then drain `queue` so `res_a`'s fence is complete.
            let first_done = unmap_placed_with(
                &res_a,
                &dev,
                false,
                QueueCompletionSnapshot {
                    active: vec![queue.clone()],
                    retiring: Vec::new(),
                    blocked: false,
                },
                || {},
            );
            drop(first_done);
            let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&drain, 1).unwrap();
            drain
                .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
                .unwrap();

            // 2. Gate `queue`, then unmap `res_b`: `unmap_placed_with` drains the completed
            //    `HeldUnmap` for `res_a` and MUST return `res_a` instead of dropping it internally,
            //    while keeping `res_b` pending in `held_unmaps`.
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            struct GateGuard(ID3D12Fence);
            impl Drop for GateGuard {
                fn drop(&mut self) {
                    let _ = unsafe { self.0.Signal(1) };
                }
            }
            let _gate_guard = GateGuard(gate.clone());

            let second_done = unmap_placed_with(
                &res_b,
                &dev,
                false,
                QueueCompletionSnapshot {
                    active: vec![queue.clone()],
                    retiring: Vec::new(),
                    blocked: false,
                },
                || {},
            );
            assert!(
                second_done.iter().any(|r| r.as_raw() == res_a.as_raw()),
                "unmap_placed_with must return completed HeldUnmap::res instead of dropping it"
            );
            drop(second_done);

            // 3. Register a temporary materialized deferred entry mapping `res_a` -> `res_b` to
            //    verify both `unmap_superseded_target` and `remap_if_unmapped_with_ranges` return
            //    `deferred_real` (and `remap_if_unmapped_with_ranges` also returns cancelled `held.res`).
            let placeholder_key = res_a.as_raw() as usize;
            struct DeferredEntryGuard(usize);
            impl Drop for DeferredEntryGuard {
                fn drop(&mut self) {
                    let removed =
                        DEFERRED.lock().unwrap().as_mut().and_then(|m| m.remove(&self.0));
                    if removed.is_some() {
                        DEFERRED_LIVE_COUNT
                            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    drop(removed);
                }
            }
            {
                let mut d = DEFERRED.lock().unwrap();
                d.get_or_insert_with(HashMap::new).insert(
                    placeholder_key,
                    DeferredEntry {
                        dev_key,
                        va: 0x7_6800_0000,
                        desc,
                        initial_state: D3D12_RESOURCE_STATE_COMMON.0 as u32,
                        console_bytes: None,
                        placeholder_array: 1,
                        prefer_committed: false,
                        prefer_small_tex: false,
                        is_castable_alias: false,
                        ever_materialized: false,
                        ended_saved_bytes: 0,
                        oom_retry_after: None,
                        deferred_bytes: 0,
                        committed_bytes: 0,
                        materialized: Some(res_b.clone()),
                        materialized_reserved: true,
                        materialized_l0: false,
                        texels: None,
                        touch_mask: 0,
                        min_srv_mip: None,
                        whole_upload_due: false,
                        fallback_reason: None,
                        fallback_uploaded: false,
                        fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
                    },
                );
                DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let deferred_guard = DeferredEntryGuard(placeholder_key);

            let unmap_released = unmap_superseded_target(&res_a);
            assert!(
                unmap_released.iter().any(|r| r.as_raw() == res_b.as_raw()),
                "unmap_superseded_target must return materialized deferred_real instead of dropping it"
            );
            drop(unmap_released);

            let mut remap_released = Vec::new();
            let (outcome, _) = remap_if_unmapped_with_ranges(&res_a, &mut remap_released);
            assert_eq!(outcome, RemapOutcome::Mapped);
            assert_eq!(
                remap_released.iter().filter(|r| r.as_raw() == res_b.as_raw()).count(),
                2,
                "remap_if_unmapped_with_ranges must return both cancelled HeldUnmap::res and deferred_real"
            );
            drop(remap_released);
            drop(deferred_guard);

            // Unblock and drain `queue` cleanly before releasing resources.
            gate.Signal(1).unwrap();
            queue.Signal(&drain, 2).unwrap();
            drain
                .SetEventOnCompletion(2, windows::Win32::Foundation::HANDLE::default())
                .unwrap();
            console_heap::sweep_retained_in_flight_fences();

            drop(res_b);
            drop(res_a);
            sweep_idle_pages_for_test(dev_key);
            queue_submit::release(qraw, || 0);
        }
    }

    #[test]
    fn native_depth_uav_aborts_arena_fallback_only_on_create_reserved_failed() {
        use crate::hle::d3d12x::title_textures::CommittedReason;
        assert!(super::should_abort_arena_fallback_for_native_depth_uav(
            6,
            CommittedReason::CreateReservedFailed
        ));
        assert!(super::should_abort_arena_fallback_for_native_depth_uav(
            0xE, // DS | UAV | DENY_SHADER_RESOURCE
            CommittedReason::CreateReservedFailed
        ));
        // Non-CreateReservedFailed reasons (misaligned VA, 1D/non-2D, non-tiled format, bind/budget)
        // still allow normal Arena fallback.
        for reason in [
            CommittedReason::Misaligned,
            CommittedReason::Non2dArray,
            CommittedReason::NotReservable,
            CommittedReason::BindFailed,
            CommittedReason::NoTier2OrArenas,
        ] {
            assert!(
                !super::should_abort_arena_fallback_for_native_depth_uav(6, reason),
                "unexpected abort for {reason:?}"
            );
        }
        // Non-(DS|UAV) resources (DS-only, RT|UAV, UAV-only) never abort Arena fallback.
        for flags in [0u32, 1, 2, 4, 5] {
            assert!(!super::should_abort_arena_fallback_for_native_depth_uav(
                flags,
                CommittedReason::CreateReservedFailed
            ));
        }
    }
}
