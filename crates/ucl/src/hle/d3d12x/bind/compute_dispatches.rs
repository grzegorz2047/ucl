//! Dispatch of console code: its groups, the translated pipeline, the upload arena and the full-screen trace.
use super::*;

/// #14 Dispatch: with a translated pipeline, on UCL's ABI with the kept root arguments
pub(in crate::hle::d3d12x) unsafe extern "system" fn dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailDispatch);
    let _ = dispatch_flags(this, x, y, z, 0);
}

/// `DispatchX` flag: x, y, z are thread counts, not group counts; the console launches whole
/// groups and leaves the lanes past the count out of EXEC (0x8000, wave32, needs nothing here)
pub(super) const DISPATCH_THREAD_DIMENSIONS: u32 = 0x20;

/// What a dispatch of `dims` with `flags` launches on pipeline `pso`: its groups and the thread
/// limits for `IO_THREAD_LIMIT` (0: that axis ends on a whole group). None: it cannot be run
/// as the console would (thread dimensions with a group shape not known).
pub(super) fn dispatch_groups(pso: usize, dims: [u32; 3], flags: u32) -> Option<([u32; 3], [u32; 3])> {
    if flags & DISPATCH_THREAD_DIMENSIONS == 0 {
        return Some((dims, [0; 3]));
    }
    let threads = super::super::real::pso_threads_exact(pso)?.map(|t| t.max(1));
    let groups = std::array::from_fn(|k| dims[k].div_ceil(threads[k]));
    let limits = std::array::from_fn(|k| if dims[k] % threads[k] != 0 { dims[k] } else { 0 });
    Some((groups, limits))
}

/// What the frame capture records of a dispatch of `dims` with `flags` on `pso` (the pipeline
/// the title bound): its groups, or a `DispatchX` with thread dimensions' thread counts with the
/// groups they launch, when the group shape is known now (a pipeline still being built has none
/// yet; looked up with nothing sent to the workers, `pso_async::peek`).
pub(super) fn captured_dispatch(pso: usize, dims: [u32; 3], flags: u32) -> super::super::capture::WorkKind {
    if flags & DISPATCH_THREAD_DIMENSIONS == 0 {
        return super::super::capture::WorkKind::Dispatch(dims);
    }
    let groups = if super::super::pso_async::has_real(pso) { dispatch_groups(super::super::pso_async::peek(pso), dims, flags).map(|(g, _)| g) } else { None };
    super::super::capture::WorkKind::DispatchThreads { threads: dims, flags, groups }
}

/// `DispatchX` with thread dimensions launched: how many, and at the first and every power of
/// two the last one's thread counts, its groups and the group shape, logged (whether a title
/// uses the flag, and with what).
fn note_thread_dimensions(threads: [u32; 3], groups: [u32; 3], shape: [u32; 3]) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let [t, g, a] = [threads, groups, shape].map(|v| format!("{}x{}x{}", v[0], v[1], v[2]));
        crate::xlog_info!("D3D12.X: DispatchX with thread dimensions: {n} so far, last {t} threads as {g} groups of {a}");
    }
}

fn skip_untranslated_dispatch(pso: usize) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        crate::xlog_warn!("D3D12.X: Dispatch with a pipeline that has no translated console shader ({pso:#x}) skipped");
    }
    count(DISPATCHES_SKIPPED);
}

/// `Dispatch` / `DispatchX(x, y, z, flags)`. Returns `true` iff a translated dispatch was
/// actually emitted onto `this` (`false` when deferred or skipped).
pub(in crate::hle::d3d12x) unsafe fn dispatch_flags(this: *mut c_void, x: u32, y: u32, z: u32, flags: u32) -> bool {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::DispatchRecord);
    let (bound_pso, resolution) = with(this, |s| (s.pso, s.resolution.clone()));
    let _c = capture_work(this, || captured_dispatch(bound_pso, [x, y, z], flags), false);
    // (recorded at the submit through this call, with everything below: counted there)
    if let Some(resolution) = &resolution {
        if super::super::list_x::defer_retained(this, resolution, super::super::list_x::Deferred::Dispatch(x, y, z, flags)) {
            super::super::capture::outcome(super::super::capture::Outcome::Deferred);
            return false;
        }
    }
    super::super::submit_markers::note_op(this, super::super::submit_markers::OpKind::Dispatch);
    super::super::targets::note_dispatch();
    let Some(pso) = resolve_pipeline(this as usize, bound_pso, resolution) else {
        super::super::pso_async::note_cs_unbuilt_skip_pso(bound_pso);
        super::super::targets::note_compute(bound_pso, super::super::targets::Dispatched::Direct([0; 3]));
        skip_untranslated_dispatch(bound_pso);
        return false;
    };
    // what it launches: its groups (a `DispatchX` with thread dimensions: whole groups of the
    // pipeline's console group shape), and the thread limits; None: thread dimensions on a
    // pipeline whose group shape is not known, nothing launched (noted with no groups)
    let launch = dispatch_groups(pso, [x, y, z], flags);
    super::super::targets::note_compute(bound_pso, super::super::targets::Dispatched::Direct(launch.map_or([0; 3], |(g, _)| g)));
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return false };
    if !super::super::real::is_translated_compute(pso) {
        super::super::pso_async::note_cs_unbuilt_skip_pso(bound_pso);
        // a console pipeline without a translation (including a background build that
        // failed): nothing to run (its root arguments were not given to the PC list either)
        skip_untranslated_dispatch(pso);
        return false;
    }
    let Some((groups, limits)) = launch else {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: DispatchX of {x}x{y}x{z} threads (flags {flags:#x}) with a pipeline whose group shape is not known ({pso:#x}) skipped");
        }
        count(DISPATCHES_SKIPPED);
        return false;
    };
    if flags != 0 {
        // each kind of flags once: what titles pass, and what it launches
        static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let first = { let mut g = SEEN.lock().unwrap(); !g.contains(&flags) && { g.push(flags); true } };
        if first {
            crate::xlog_info!("D3D12.X: DispatchX with flags {flags:#x}: {x}x{y}x{z} launched as {}x{}x{} groups (thread limits {limits:?})", groups[0], groups[1], groups[2]);
        }
    }
    if flags & DISPATCH_THREAD_DIMENSIONS != 0 {
        note_thread_dimensions([x, y, z], groups, super::super::real::pso_threads_exact(pso).unwrap_or_default());
    }
    // (more groups than the PC takes in one dimension are folded or left out there, not skipped)
    let done = translated_dispatch(this, list, bound_pso, pso, groups[0], groups[1], groups[2], limits);
    match done {
        Ok(()) => {
            count(DISPATCHES);
            true
        }
        Err(e) => {
            count(DISPATCHES_SKIPPED);
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: Dispatch with a translated pipeline skipped: {e}");
            }
            false
        }
    }
}

/// `UCL_TRACE_FRAME`: a full-screen dispatch (enough groups to cover a 4K target in tiles of up
/// to 128 pixels) – what its root arguments say. A bindless title passes the indices of its
/// descriptors in root constants and constant buffers: every small value there is looked up
/// in the dispatch's descriptor tables, and the resources found (the pass's inputs and
/// outputs) are logged.
unsafe fn trace_fullscreen(this: *mut c_void, pso: usize, groups: [u32; 3]) {
    if groups[0] < 30 || groups[1] < 17 {
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    let (layout, args) = with(this, |s| (s.layout.clone(), s.args.clone()));
    let Some(layout) = layout else { return };
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    {
        let mut g = SEEN.lock().unwrap();
        if g.contains(&pso) || g.len() >= 12 {
            return;
        }
        g.push(pso);
    }
    let word = |at: usize| args.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut tables: Vec<u32> = Vec::new();
    let mut values: Vec<u32> = Vec::new();
    let mut what: Vec<String> = Vec::new();
    for (i, p) in layout.params.iter().enumerate() {
        match *p {
            Param::Constants { at, count } => {
                let w: Vec<u32> = (0..count as usize).filter_map(|k| word(at as usize + 4 * k)).collect();
                what.push(format!("p{i} constants {w:x?}"));
                values.extend(&w);
            }
            Param::Descriptor { at } => {
                let lo = word(at as usize).unwrap_or(0) as u64;
                let hi = word(at as usize + 4).unwrap_or(0) as u64;
                let va = (lo | hi << 32) as usize;
                let n = 64usize;
                if va != 0 && crate::gpu::shader::readable(va, 4 * n) {
                    let w: Vec<u32> = (0..n).map(|k| ((va + 4 * k) as *const u32).read_unaligned()).collect();
                    what.push(format!("p{i} buffer {va:#x}: {w:x?}"));
                    values.extend(&w);
                } else {
                    what.push(format!("p{i} buffer {va:#x} (not readable)"));
                }
            }
            Param::Table { at } => {
                let v = word(at as usize).unwrap_or(0);
                what.push(format!("p{i} table {v:#x}"));
                tables.push(v);
            }
        }
    }
    let mut found: Vec<(u32, usize)> = Vec::new();
    for &v in &values {
        if v >= 1 << 20 {
            continue;
        }
        for &t in &tables {
            let slot = u.base() + t as usize + 32 * v as usize;
            if let Some(r) = super::super::console_heap::resource_at(slot) {
                if !found.iter().any(|x| x.1 == r) {
                    found.push((v, r));
                }
            }
        }
    }
    let res: Vec<String> = found
        .iter()
        .map(|&(v, r)| {
            let d = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map(|x| x.GetDesc());
            format!("[{v}] {r:#x} {:?}{}", d.map(|d| (d.Dimension.0, d.Width, d.Height, d.Format.0)), if super::super::present::is_presented(r) { " PRESENTED" } else { "" })
        })
        .collect();
    crate::xlog_info!("frame trace: full-screen dispatch {groups:?}, pipeline {pso:#x}: {}", what.join("; "));
    crate::xlog_info!("frame trace: … its indices name: {}", if res.is_empty() { "nothing".to_string() } else { res.join("; ") });
}

/// #148 AllocateUploadMemory(size, alignment) → CPU/GPU pointer in unified memory (used by
/// `XboxBvhBuilder.dll` and other console middleware on default title command lists).
/// Freed automatically when the list's command allocator is reset.
pub(in crate::hle::d3d12x) unsafe extern "system" fn allocate_upload_memory(this: *mut c_void, size: usize, align: usize) -> *mut u8 {
    let Some(u) = crate::gpu::uma::get() else {
        return std::ptr::null_mut();
    };
    let size = size.max(16);
    let align = align.max(16);
    if size <= crate::gpu::uma::ARENA_BLOCK / 2 {
        if let Some(p) = with(this, |s| s.arena.take(u, size, align, &mut s.uma)) {
            return p;
        }
    }
    if u.has_sparse() {
        if let Some((p, _)) = super::super::sparse::alloc(size, align) {
            with(this, |s| s.uma.push(p));
            return p as *mut u8;
        }
    }
    match u.alloc(size, align) {
        Some(p) => {
            with(this, |s| s.uma.push(p as usize));
            p
        }
        None => std::ptr::null_mut(),
    }
}

/// Diagnostic: what the committed window looks like when a draw's arguments find no room in it
/// (the first four times, then every power of two).
pub(super) fn note_arena_full(u: &crate::gpu::uma::Uma, asked: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed) + 1;
    if k > 4 && !k.is_power_of_two() {
        return;
    }
    let (free, largest, used, pool) = u.committed_state();
    let (allocators, blocks) = console_list::pending_blocks();
    crate::xlog_warn!(
        "D3D12.X: no unified memory for draw data ({k} so far): {asked} bytes asked; coherent window {} MB in use, {} MB free (largest run {} KB), {pool} of {} pool blocks left; {blocks} blocks held for {allocators} allocators",
        used >> 20,
        free >> 20,
        largest >> 10,
        crate::gpu::uma::POOL / crate::gpu::uma::ARENA_BLOCK
    );
}

/// A translated dispatch of `x` × `y` × `z` console groups: bound on UCL's ABI, folded where the
/// PC takes fewer groups in a dimension (`fold_counts`), then run (`dispatch_chain::dispatch`:
/// a split program's chain, a wave-local remapped program's scaled grid or its whole form).
unsafe fn translated_dispatch(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    original: usize,
    pso: usize,
    x: u32,
    y: u32,
    z: u32,
    limits: [u32; 3],
) -> Result<(), String> {
    if super::super::present::trace_frame() {
        trace_fullscreen(this, pso, [x, y, z]);
    }
    if super::super::real::skip_named_cs(pso) {
        return Ok(());
    }
    // more groups in X than D3D12 takes: folded (`recomp::IO_GROUP_LIMIT`). The loop budget is
    // the console's groups' share: those are the groups that run
    let (limit, folded) = fold_counts(x, y, z);
    // (the PC takes 65 535 groups a dimension at most, the debug layer's id 1296: what it does
    // with more is not defined. One `fold` cannot fold is clamped: said here, with the program,
    // in place of `fold`'s line)
    if limit == 0 && folded != [x, y, z] {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            let cs = super::super::real::pso_shaders(pso).map_or(0, |(cs, _)| cs);
            if left_out([x, y, z], folded) {
                crate::xlog_warn!("D3D12.X: Dispatch of {x} x {y} x {z} groups with cs {cs:016x}: more groups than a dispatch may have (UCL_INDIRECT_MAX_GROUPS) – left out");
            } else {
                crate::xlog_warn!("D3D12.X: Dispatch of {x} x {y} x {z} groups with cs {cs:016x}: past the PC's 65 535 groups a dimension and not foldable – clamped to 65535 a dimension");
            }
        }
    }
    // a folded dispatch's IO_GROUP_LIMIT is the console's X count, which is the GPU's only
    // where X is not scaled: a wave-local remapped program runs its whole form then
    let whole = if limit != 0 && super::super::real::pso_dispatch_remap_exact(pso).is_some() {
        Some(super::super::real::remap_fallback::whole_exact(pso)?)
    } else {
        None
    };
    let (_, _, allocator) = bind_abi_with_root_borrowed(this, list, original, pso, false, 0, limits, Some([x, y, z]), limit)?;
    // (one span for a split program's whole chain of dispatches, cut into slabs from the folded
    // groups; the span names the console's)
    let t = super::super::gpu_profile::begin(this, pso, super::super::gpu_profile::Kind::Dispatch, [x, y, z]);
    mark_uav_dirty(this);
    let ran = match &whole {
        Some(whole) => {
            let whole_raw = whole.as_raw() as usize;
            super::super::real::bind_pipeline_exact(this, original, whole_raw);
            set_pc_bound_pso_if_present(this, whole_raw);
            list.Dispatch(folded[0], folded[1], folded[2]);
            Ok(())
        }
        None => super::super::real::dispatch_chain::dispatch(list, original, pso, allocator, folded),
    };
    super::super::gpu_profile::end(this, t);
    if ran.is_ok() && super::super::tiny_uav_probe::recording() {
        let mode = if whole.is_some() || super::super::real::dispatch_chain::direct_uses_whole(pso) {
            super::super::tiny_uav_probe::DispatchMode::DirectWhole
        } else if super::super::real::dispatch_chain::is_split(pso) {
            super::super::tiny_uav_probe::DispatchMode::DirectSplit
        } else {
            super::super::tiny_uav_probe::DispatchMode::DirectPlain
        };
        let (layout, args, view_heap) = with(this, |s| (s.layout.clone(), s.args.clone(), s.heaps[0]));
        super::super::tiny_uav_probe::after_compute_dispatch(this, list, pso, mode, [x, y, z], layout.as_ref(), &args, view_heap);
    }
    if ran.is_ok() && super::super::hdr_target_scan::recording() {
        let mode_label = if whole.is_some() || super::super::real::dispatch_chain::direct_uses_whole(pso) {
            "direct-whole"
        } else if super::super::real::dispatch_chain::is_split(pso) {
            "direct-split"
        } else {
            "direct-plain"
        };
        let (layout, args, view_heap) = with(this, |s| (s.layout.clone(), s.args.clone(), s.heaps[0]));
        super::super::hdr_target_scan::after_compute_dispatch(this, list, pso, mode_label, [x, y, z], layout.as_ref(), &args, view_heap);
    }
    ran
}

/// Window 0's GPU address (`window0`: `real::uma_window_va(0)`), which a bind on UCL's ABI
/// reads descriptor tables from and binds for a window without a buffer of its own. Shadowed
/// unified memory whose sparse windows could not be made (no reserved resources either) has
/// none there, and a null root descriptor is not bound.
pub(super) fn first_window(window0: Option<u64>, shadowed: bool) -> Result<u64, String> {
    let first = window0.ok_or("unified memory is not open on the GPU")?;
    if first == 0 && shadowed {
        return Err("window 0 of unified memory has no buffer on the GPU".into());
    }
    Ok(first)
}

/// Whether dispatches pass `recomp::dispatch_loop_budget` (`UCL_DISPATCH_LOOP_BUDGET=0`, read
/// once: they leave `IO_LOOP_BUDGET` at 0 and every loop has the lane's 65 536 passes in both
/// translators, as before, to compare). Here, not in `recomp`: that module's source is part of
/// every translation's cache identity, and the switch changes no translated code.
pub(in crate::hle::d3d12x) fn dispatch_loop_budget_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_DISPATCH_LOOP_BUDGET").map_or(true, |v| v.trim() != "0"))
}
