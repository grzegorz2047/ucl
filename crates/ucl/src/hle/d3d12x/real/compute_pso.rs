//! Compute pipelines: CreateComputePipelineState and the build from a console shader.
use super::*;

thread_local! {
    /// the last compute pipeline created on this thread runs a translated console shader
    pub(super) static LAST_COMPUTE_TRANSLATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// … with this root signature (static samplers; 0 = the plain ABI one)
    pub(super) static LAST_COMPUTE_RS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) unsafe fn translated_compute_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<Result<HRESULT, ()>> {
    with_switch_fallback(|| translated_compute_pso_once(this, f, desc, riid, ppv))
}

pub(super) unsafe fn translated_compute_pso_once(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<Result<HRESULT, ()>> {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
    if !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let d = &*(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    let cs = shader_bytes(&d.CS)?;
    if !is_console(cs) {
        return None;
    }
    // made when first bound (`pso_async::lazy`): not even translated now
    if super::super::pso_async::lazy() && crate::gpu::recomp::dxc::defer() {
        return Some(Err(()));
    }
    let compiled = {
        let _tr_guard = super::super::pso_async::enter_translate();
        match console_to_dxil_for(cs, Stage::Compute, 0, wave32_only(this)) {
            Ok(b) => b,
            Err(e) => {
                note_translation_error(format!("CS: {e}"));
                return Some(Err(()));
            }
        }
    };
    let dxil = compiled.dxil;
    // `UCL_SKIP_CS_KB=<n>` (a diagnostic): a program with n KiB of DXIL or more gets no pipeline
    // and its dispatches are skipped. The biggest programs are most of the driver code a retail
    // title's world has in use at once, and an NVIDIA driver removes the device when that passes
    // 512 MiB: without them a run lives long enough to look at the rest.
    if skip_cs_bytes().is_some_and(|n| dxil.len() >= n) {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            crate::xlog_warn!("D3D12.X: UCL_SKIP_CS_KB: a compute program of {} KiB of DXIL (record {:016x}) gets no pipeline, its dispatches are skipped ({n} so far)", dxil.len() >> 10, crate::gpu::shader::fnv64(cs));
        }
        return Some(Err(()));
    }
    // a big program: the driver's compile takes it seconds to a minute (a retail game's 1 MB
    // ray-tracing resolve programs ~30 s each, ~600 of them): built in the background like one
    // whose DXIL is missing – the title's loading does not wait for it, its first bind does
    let big = dxil.len() >= huge_pso_bytes();
    if big && crate::gpu::recomp::dxc::defer() {
        return Some(Err(()));
    }
    let record = crate::gpu::shader::fnv64(cs);
    let warm = compiled.dispatch_chain.as_ref().and_then(|_| {
        if let Some(rs) = abi_rs_for(this, &compiled.samplers) {
            let result = compute_container(this, f, d, rs, &dxil, &compiled.samplers, record, riid, ppv, ComputeBuild::CachedWhole);
            if result.0 >= 0 {
                return Some((rs, result));
            }
        }
        dispatch_chain::build_cached_whole(this, f, d, riid, ppv, record, &dxil, &compiled.samplers)
    });
    if let Some(plan) = compiled.dispatch_chain.filter(|_| warm.is_none()) {
        if let Some(rs) = dispatch_chain::build(this, f, d, riid, ppv, record, &dxil, &compiled.samplers, plan) {
            LAST_COMPUTE_RS.with(|c| c.set(rs));
            note_pso_rs(*ppv, rs as *mut c_void);
            super::super::dred::label(*ppv as usize, &[("cs", Some(cs))]);
            if let Some(i) = crate::gpu::recomp::pso::compute_interface(cs) {
                PSO_USER_SGPRS.insert(*ppv as usize, (i.user_sgprs, i.threads));
            }
            note_translated_compute(0, ppv);
            super::super::bvh_dispatch_log::note_pso(*ppv as usize, cs);
            PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (record, 0));
            if super::super::gpu_profile::on() || super::super::gpu_times::enabled() {
                super::super::gpu_profile::note_compute(record, cs, dxil.len(), wave32_only(this));
            }
            TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
            return Some(Ok(0));
        }
    }
    let (rs, (hr, in_driver, reused)) = match warm {
        Some(hit) => hit,
        None => {
            let Some(rs) = abi_rs_for(this, &compiled.samplers) else { return Some(Err(())) };
            (rs, compute_container(this, f, d, rs, &dxil, &compiled.samplers, record, riid, ppv, ComputeBuild::Whole))
        }
    };
    LAST_COMPUTE_RS.with(|c| c.set(rs as usize));
    if hr < 0 {
        if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
            return Some(Err(()));
        }
        // A huge program's verdict in the log itself: `note_translation_error` goes to the
        // report, or to the notes of a cached-only attempt – a retail title's 13.8 MB program
        // took an AMD driver 15 – 23 s and ~15 GB to refuse with E_OUTOFMEMORY in every run, and
        // the log showed only its `driver compile finish` and the dispatches skipped after it.
        if dxil.len() >= huge_pso_bytes() {
            // (the record hash is the console program's, as in `driver compile start` and
            // `ucl shaders --measure-pso`; the driver-cache name is the translated DXIL's)
            let scope = driver_cache_scope(this);
            crate::xlog_warn!(
                "D3D12.X: the driver refused the compute PSO of record {record:016x} ({} B DXIL, driver cache {}) with {hr:#x} after {} ms in the driver: its dispatches are skipped",
                dxil.len(),
                driver_cache::scoped_name_for_root_node(&dxil, d.Flags.0, false, &compiled.samplers, d.NodeMask, scope)
                    .unwrap_or_else(|| "<unscoped>".to_string()),
                in_driver.as_millis()
            );
        }
        note_translation_error(format!("the driver rejected the compute PSO with the translated CS ({hr:#x})"));
        return Some(Err(()));
    }
    TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    note_live_pso(*ppv as usize, NativePsoKind::Compute, dxil.len());
    note_pso_rs(*ppv, rs);
    super::super::dred::label(*ppv as usize, &[("cs", Some(cs))]);
    if let Some(i) = crate::gpu::recomp::pso::compute_interface(cs) {
        PSO_USER_SGPRS.insert(*ppv as usize, (i.user_sgprs, i.threads));
    }
    note_pso_dispatch_remap(*ppv, compiled.dispatch_remap);
    remap_fallback::note(*ppv as usize, this, f, rs as usize, &compiled.samplers, d.Flags, d.NodeMask, record, cs,
        wave32_only(this), crate::gpu::recomp::pso::mem_windows(), compiled.dispatch_remap.is_some());
    note_translated_compute(hr, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        super::super::bvh_dispatch_log::note_pso(*ppv as usize, cs);
    }
    PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (record, 0));
    if super::super::gpu_profile::on() || super::super::gpu_times::enabled() {
        super::super::gpu_profile::note_compute(record, cs, dxil.len(), wave32_only(this));
    }
    crate::xlog_info!(
        "D3D12.X: compute PSO with the translated console CS ({} B DXIL, {} ms{})",
        dxil.len(),
        in_driver.as_millis(),
        if reused { ", prepared native pipeline or driver's blob" } else { "" }
    );
    Some(Ok(hr))
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ComputeBuild {
    Whole,
    // Try the existing whole program before building a chain. A miss or rejected blob falls
    // through to building the pieces, whose cold build is cheaper.
    CachedWhole,
    // The chain root signature has a separate on-disk namespace.
    DirectChain,
    // Try a previously cached whole program saved under the DirectChain root signature namespace
    // (`Chain::whole`) before building split pieces on warm runs.
    CachedDirectChain,
}

/// On single-GPU D3D12 adapters, `NodeMask = 0` and `NodeMask = 1` both mean node 0.
/// Canonicalize `1 -> 0` so offline-precompiled driver blobs (`NodeMask = 0`) hit at runtime
/// when console titles pass `NodeMask = 1`.
pub(super) fn canonical_node_mask(node_mask: u32) -> u32 {
    if node_mask == 1 { 0 } else { node_mask }
}

pub(super) unsafe fn compute_container(this: *mut c_void, f: PsoFn, d: &D3D12_COMPUTE_PIPELINE_STATE_DESC, rs: *mut c_void,
    dxil: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], record: u64, riid: *const GUID,
    ppv: *mut *mut c_void, mode: ComputeBuild) -> (HRESULT, std::time::Duration, bool) {
    let scope = driver_cache_scope(this);
    compute_container_scoped(this, f, d, rs, dxil, samplers, record, riid, ppv, mode, scope)
}

pub(super) unsafe fn compute_container_scoped(this: *mut c_void, f: PsoFn, d: &D3D12_COMPUTE_PIPELINE_STATE_DESC, rs: *mut c_void,
    dxil: &[u8], samplers: &[crate::gpu::recomp::pso::StaticSampler], record: u64, riid: *const GUID,
    ppv: *mut *mut c_void, mode: ComputeBuild, scope: driver_cache::DriverCacheScope) -> (HRESULT, std::time::Duration, bool) {
    let mut copy: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::ptr::read(d);
    copy.NodeMask = canonical_node_mask(copy.NodeMask);
    copy.pRootSignature = std::mem::transmute::<*mut c_void, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(rs);
    copy.CS = bytecode(dxil);
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    let library_name = match mode {
        ComputeBuild::DirectChain | ComputeBuild::CachedDirectChain => driver_cache::name_for_chain_root_node(
            dxil, copy.Flags.0, driver_cache::ChainRoot::DirectConstants, samplers, copy.NodeMask),
        _ => driver_cache::name_for_root_node(dxil, copy.Flags.0, false, samplers, copy.NodeMask),
    };
    if !ppv.is_null() {
        if let Some(pso) = crate::shaders::pipeline_library::load_compute(&library_name, &copy) {
            *ppv = adopt_library_pso(pso);
            return (S_OK, std::time::Duration::ZERO, true);
        }
    }
    let origin = driver_cache::current_blob_origin();
    // A program built again gets the driver's own result of its first build: a retail title
    // made 14 big compute pipelines twice while loading, 13 - 30 s each the second time.
    let key = compute_blob_key_for(dxil, rs as usize, copy.Flags.0, copy.NodeMask);
    let mut cached = compute_blob(key);
    // … and one built in an earlier run gets the blob kept on disk then (`driver_cache`)
    let disk = match mode {
        ComputeBuild::DirectChain | ComputeBuild::CachedDirectChain => driver_cache::path_for_chain_root_node(
            dxil, copy.Flags.0, driver_cache::ChainRoot::DirectConstants, samplers, copy.NodeMask, scope),
        _ => driver_cache::path_for_root_node(dxil, copy.Flags.0, false, samplers, copy.NodeMask, scope),
    };
    let from_disk = cached.is_none();
    let mut loaded = None;
    if from_disk {
        loaded = disk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    let rejected_generation = cached.clone();
    if let Some(b) = &cached {
        copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE { pCachedBlob: b.as_ptr() as *const c_void, CachedBlobSizeInBytes: b.len() };
    } else if matches!(mode, ComputeBuild::CachedWhole | ComputeBuild::CachedDirectChain) {
        return (E_INVALIDARG, std::time::Duration::ZERO, false);
    } else if from_disk {
        driver_cache::note_cold_miss(origin);
    }
    // in the background, a few at a time and within the commit headroom the program asks for
    let mem_start = cached.is_some().then(memory_avail_mb).flatten();
    let (mut hr, mut in_driver) = driver_compile_identified_hr(
        "compute",
        dxil.len(),
        gate_compute_driver_compile(cached.is_some()),
        Some(record),
        cached.is_some(),
        || finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv),
    );
    if let Some(b) = cached.as_deref() {
        driver_cache::note_blob_build(
            "compute",
            Some(record),
            dxil.len(),
            hr,
            in_driver,
            b,
            mem_start,
            || (!ppv.is_null()).then(|| read_pso_cached_blob(*ppv)).flatten(),
        );
    }
    let blob_kind = match mode {
        ComputeBuild::DirectChain | ComputeBuild::CachedDirectChain => "compute-chain",
        _ => "compute",
    };
    let blob_key_hash = if record != 0 { record } else { key.0 };
    let mut persist_took = in_driver;
    if hr < 0 && cached.is_some() {
        // a blob the driver does not take (another root signature at the same address…): compiled
        if let Some(expected) = rejected_generation.as_ref() {
            forget_compute_blob_if(key, expected);
        }
        if from_disk {
            driver_cache::note_result(hr, loaded.take(), origin, blob_kind, blob_key_hash, scope);
        }
        if matches!(mode, ComputeBuild::CachedWhole | ComputeBuild::CachedDirectChain) {
            return (hr, in_driver, false);
        }
        copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
        let (retried, took) = driver_compile_identified_hr(
            "compute retry",
            dxil.len(),
            gate_compute_driver_compile(false),
            Some(record),
            false,
            || finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv),
        );
        hr = retried;
        in_driver += took;
        persist_took = took;
    }
    let reused = hr >= 0 && cached.is_some() && copy.CachedPSO.CachedBlobSizeInBytes != 0;
    if hr >= 0 && !reused {
        keep_driver_blob_at(&COMPUTE_BLOBS, COMPUTE_BLOBS_MAX, key, dxil.len(), disk.as_deref(), persist_took,
            driver_cache::compute_keep_threshold(), || read_pso_cached_blob(*ppv));
    } else if reused && from_disk {
        COMPUTE_BLOBS.admit_disk_hit(key, cached.as_ref().unwrap(), COMPUTE_BLOBS_MAX);
        driver_cache::note_result(hr, loaded.take(), origin, blob_kind, blob_key_hash, scope);
    }
    (hr, in_driver, reused)
}

/// Cheap read-only check for whether a compute pipeline's driver blob is already cached in
/// `COMPUTE_BLOBS` or on disk in `driver_cache`. (`ID3D12PipelineLibrary1` exposes no read-only
/// contains query without instantiating a PSO.) Call only from background workers, never hot
/// title threads, because the disk check issues a metadata `stat`.
pub(super) fn compute_blob_cached(
    rs: usize,
    dxil: &[u8],
    flags: i32,
    node_mask: u32,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    mode: ComputeBuild,
    scope: driver_cache::DriverCacheScope,
) -> bool {
    let node_mask = canonical_node_mask(node_mask);
    let key = compute_blob_key_for(dxil, rs, flags, node_mask);
    if has_compute_blob(key) {
        return true;
    }
    let disk = match mode {
        ComputeBuild::DirectChain | ComputeBuild::CachedDirectChain => driver_cache::path_for_chain_root_node(
            dxil, flags, driver_cache::ChainRoot::DirectConstants, samplers, node_mask, scope),
        _ => driver_cache::path_for_root_node(dxil, flags, false, samplers, node_mask, scope),
    };
    disk.as_deref().is_some_and(driver_cache::has_blob)
}

unsafe fn note_translated_compute(hr: HRESULT, ppv: *mut *mut c_void) {
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        TRANSLATED_COMPUTE.insert(*ppv as usize, ());
    }
}

pub(super) unsafe extern "system" fn dev_create_compute_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = compute_pso(this, desc, riid, ppv);
    // `UCL_DUMP_TARGETS`: its CS, for the compute pipelines a dumped frame lists;
    // `UCL_CAPTURE_FRAME`: its shader, for a captured frame's pipelines
    if (super::super::targets::enabled() || super::super::capture::enabled() || super::super::bvh_dispatch_log::enabled()) && hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) {
        if let Some(cs) = shader_bytes(&(*(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC)).CS) {
            if super::super::targets::enabled() || super::super::capture::enabled() {
                super::super::targets::note_pipeline(*ppv as usize, &[("cs", cs)], &D3D12_RENDER_TARGET_BLEND_DESC::default(), &[], wave32_only(this));
                super::super::capture::note_compute(*ppv as usize, cs);
            }
            super::super::bvh_dispatch_log::note_pso(*ppv as usize, cs);
        }
    }
    hr
}

unsafe fn compute_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let _cost = crate::hle::api_cost::time(crate::hle::api_cost::Call::Pipeline);
    super::super::null::capture_compute_desc(desc as *const u8);
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateComputePipelineState")));
    let (mut console, missed) = if super::super::pso_async::enabled() { attempt(|| translated_compute_pso(this, f, desc, riid, ppv)) } else { (translated_compute_pso(this, f, desc, riid, ppv), false) };
    if missed {
        if let Some(hr) = own_compute(desc).and_then(|o| go_background(this, f, desc, riid, ppv, true, o, standin_compute, compute_key, build_compute)) {
            // a console program the worker is translating (its root signature comes with it);
            // the real PSO registers itself in TRANSLATED_COMPUTE once build_compute succeeds
            // (if build_compute fails, the stand-in stays unregistered so Dispatch /
            // ExecuteIndirect never bind UCL's ABI root signature onto it)
            LAST_COMPUTE_TRANSLATED.with(|c| c.set(true));
            LAST_COMPUTE_RS.with(|c| c.set(0));
            note_console_compute(hr, ppv);
            return hr;
        }
        console = translated_compute_pso(this, f, desc, riid, ppv);
    }
    LAST_COMPUTE_TRANSLATED.with(|c| c.set(matches!(console, Some(Ok(hr)) if hr >= 0)));
    if let Some(Ok(hr)) = console {
        if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && super::super::pso_manifest::enabled() {
            let d = &*(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
            if let Some(cs) = shader_bytes(&d.CS) {
                super::super::pso_manifest::register_ready_compute(*ppv as usize, shaders_key(&[cs]));
            }
        }
        return hr;
    }
    // a console shader the recompiler could not take must not reach the driver: AMD's shader
    // compiler crashes on the stripped DXIL (NOBC bitcode) instead of rejecting it
    let hr = if console.is_some() { E_INVALIDARG } else { finish_pso(this, f, desc, riid, ppv) };
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        let cs_bytes = crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>())
            .then(|| shader_bytes(&(*(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC)).CS).map_or(0, <[u8]>::len))
            .unwrap_or(0);
        note_live_pso(*ppv as usize, NativePsoKind::Other, cs_bytes);
    }
    // (a program of UCL's own that the driver refuses is not one that does nothing: its user has
    // another way)
    if hr >= 0 || super::super::title_textures::is_own_work() || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) {
        return hr;
    }
    let mut copy: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    copy.CS = bytecode(&dummy().cs);
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    let hr2 = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr2 >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::Other, dummy().cs.len());
    }
    note_fallback("compute PSO", hr, hr2 >= 0);
    if console.is_some() {
        note_console_compute(hr2, ppv);
    }
    if hr2 >= 0 {
        hr2
    } else {
        hr
    }
}
