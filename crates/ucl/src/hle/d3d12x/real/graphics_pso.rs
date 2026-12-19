//! Graphics pipelines: CreateGraphicsPipelineState and the build from console shaders.
use super::*;

pub(super) struct GraphicsPsoBuild {
    pub(super) hr: HRESULT,
    pub(super) built_in_driver: std::time::Duration,
    pub(super) reused: bool,
    pub(super) cache_eligible: bool,
    pub(super) used_rect_gs: bool,
}

pub(super) fn create_graphics_pso_cached(
    copy: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    cached: Option<&[u8]>,
    rect_gs: bool,
    mut on_stale_cache: impl FnMut(HRESULT),
    mut run: impl FnMut(&str, bool, &mut dyn FnMut() -> HRESULT) -> (HRESULT, std::time::Duration),
    mut create: impl FnMut(&D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> HRESULT,
) -> GraphicsPsoBuild {
    if let Some(b) = cached {
        copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE { pCachedBlob: b.as_ptr() as *const c_void, CachedBlobSizeInBytes: b.len() };
        // Do not strip `rect_gs` while a cached blob is still attached: a stale blob must be
        // discarded first so the uncached retry compiles with `copy.GS` intact.
        let (hr, in_driver) = run("graphics", true, &mut || create(copy));
        if hr >= 0 {
            return GraphicsPsoBuild { hr, built_in_driver: in_driver, reused: true, cache_eligible: false, used_rect_gs: rect_gs };
        }
        on_stale_cache(hr);
        copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
        let (retried, took) = run("graphics retry", false, &mut || retry_without_rect_gs(copy, rect_gs, &mut create));
        let dropped_rect_gs = rect_gs && copy.GS.pShaderBytecode.is_null();
        return GraphicsPsoBuild {
            hr: retried,
            built_in_driver: took,
            reused: false,
            cache_eligible: retried >= 0 && !dropped_rect_gs,
            used_rect_gs: rect_gs && !dropped_rect_gs,
        };
    }
    let (hr, in_driver) = run("graphics", false, &mut || retry_without_rect_gs(copy, rect_gs, &mut create));
    let dropped_rect_gs = rect_gs && copy.GS.pShaderBytecode.is_null();
    GraphicsPsoBuild {
        hr,
        built_in_driver: in_driver,
        reused: false,
        cache_eligible: hr >= 0 && !dropped_rect_gs,
        used_rect_gs: rect_gs && !dropped_rect_gs,
    }
}

pub(super) unsafe fn translated_graphics_pso(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, cacheable: bool) -> Option<HRESULT> {
    with_switch_fallback(|| translated_graphics_pso_once(this, f, desc, riid, ppv, cacheable, false))
}

pub(super) unsafe fn translated_graphics_pso_once(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, cacheable: bool, depth_bounds: bool) -> Option<HRESULT> {
    translated_graphics_pso_once_with(this, f, desc, riid, ppv, cacheable, depth_bounds, false)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn translated_graphics_pso_once_with(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, cacheable: bool, depth_bounds: bool, quad_sample_mask: bool) -> Option<HRESULT> {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
    if !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let d = &*(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    let vs = shader_bytes(&d.VS)?;
    if !is_console(vs) {
        return None;
    }
    if shader_bytes(&d.HS).is_some() || shader_bytes(&d.DS).is_some() {
        note_translation_error("PSO with HS/DS – not supported yet".into());
        return None;
    }
    // made when first used (`pso_async::lazy`): not even translated now (covers both VS+PS and GS)
    if super::super::pso_async::lazy() && crate::gpu::recomp::dxc::defer() {
        return None;
    }
    if let Some(gs) = shader_bytes(&d.GS).filter(|g| is_console(g)) {
        let _ = f;
        return Some(translated_gs_pso(this, d, vs, gs, riid, ppv));
    }
    // a GPU that can run 32-lane waves may run a wave64 VS / PS in waves of 32 (the driver
    // picks; RDNA2 does for pixel shaders): the lanes 32..63 it reads come from `upper_lanes`
    // (split_wave64)
    let split = graphics_wave32(this);
    super::gfx_export_audit::audit_console_vs(vs);
    let vs_started = std::time::Instant::now();
    let vs_c = {
        let _tr_guard = super::super::pso_async::enter_translate();
        match console_to_dxil_for(vs, Stage::Vertex, 0, split) {
            Ok(b) => b,
            Err(e) => {
                note_translation_error(format!("VS: {e}"));
                return None;
            }
        }
    };
    let mut samplers = vs_c.samplers;
    let vs_samplers = samplers.len();
    let vs_dxil = vs_c.dxil;
    let ps_started = std::time::Instant::now();
    let vs_took = ps_started - vs_started;
    let rt32 = rt32_mask_d3d12(d.NumRenderTargets, &d.RTVFormats);
    let ps_dxil = match shader_bytes(&d.PS) {
        Some(p) if is_console(p) => {
            super::gfx_export_audit::audit_console_ps(p, d.NumRenderTargets, &d.RTVFormats);
            let _tr_guard = super::super::pso_async::enter_translate();
            match crate::gpu::recomp::pso::console_ps_to_dxil_with(p, 0, split, rt32, quad_sample_mask) {
                Ok(b) => {
                    samplers.extend(b.samplers);
                    Some(b.dxil)
                }
                Err(e) => {
                    note_translation_error(format!("PS: {e}"));
                    return None;
                }
            }
        }
        Some(p) => Some(p.to_vec()),
        None => None,
    };
    let ps_took = ps_started.elapsed();
    let _probe_root_lookup = super::super::pso_async::enter_root_lookup();
    let rs = abi_rs_for_stages(this, &samplers, vs_samplers)?;
    drop(_probe_root_lookup);
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(d);
    copy.pRootSignature = std::mem::transmute::<*mut c_void, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(rs);
    copy.VS = bytecode(&vs_dxil);
    copy.PS = ps_dxil.as_deref().map(bytecode).unwrap_or_default();
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    // a rect list pipeline: the fourth corner of each rect comes from a generated GS; without
    // it each rect is drawn as the triangle of its three vertices
    let rect_gs = if d.PrimitiveTopologyType.0 == RECT_LIST_TYPE && copy.GS.pShaderBytecode.is_null() {
        rect_list_gs(vs, shader_bytes(&d.PS)).map_err(|e| note_translation_error(format!("rect list drawn as triangles: {e}"))).ok()
    } else {
        None
    };
    if let Some(gs) = &rect_gs {
        copy.GS = bytecode(gs);
    }
    pc_topology_type(&mut copy);
    let ps_hash = shader_bytes(&d.PS).map_or(0, crate::gpu::shader::fnv64);
    if debug_pso_switch("UCL_DEBUG_NO_STENCIL", ps_hash) {
        copy.DepthStencilState.StencilEnable = false.into();
    }
    if debug_pso_switch("UCL_DEBUG_NO_CULL", ps_hash) {
        copy.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    }
    let final_gs = shader_bytes(&copy.GS);
    let bytes = vs_dxil.len() + ps_dxil.as_ref().map_or(0, Vec::len) + final_gs.map_or(0, <[u8]>::len);
    let disk_key = depth_bounds_key(
        graphics_blob_key_for_stages(&copy, &vs_dxil, ps_dxil.as_deref(), final_gs, &samplers, vs_samplers),
        depth_bounds,
    );
    let gkey = (disk_key.0, disk_key.1, rs as usize);
    let cacheable = graphics_blob_cacheable(cacheable, &copy, final_gs.is_some());
    let library_name = driver_cache::graphics_name(disk_key.0, disk_key.1);
    let _probe_library_lookup = super::super::pso_async::enter_library_lookup();
    let library_pso = if !cacheable || ppv.is_null() {
        None
    } else if depth_bounds {
        let stream = depth_bounds_stream(&copy);
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: stream.0.len(), pPipelineStateSubobjectStream: stream.0.as_ptr() as _ };
        crate::shaders::pipeline_library::load_stream(&library_name, &desc)
    } else {
        crate::shaders::pipeline_library::load_graphics(&library_name, &copy)
    };
    drop(_probe_library_lookup);
    let origin = driver_cache::current_blob_origin();
    let _probe_blob_lookup = super::super::pso_async::enter_blob_lookup();
    let scope = driver_cache_scope(this);
    let mut cached = (cacheable && library_pso.is_none()).then(|| graphics_blob(gkey)).flatten();
    // (no file without a known host/runtime/adapter/driver scope; the root signature's memory
    // windows are not in the description)
    let disk = cacheable.then(|| {
        driver_cache::graphics_path_for_scope(disk_key, scope, crate::gpu::recomp::pso::mem_windows())
    }).flatten();
    let from_disk = cacheable && library_pso.is_none() && cached.is_none();
    let mut loaded = None;
    if from_disk {
        loaded = disk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    if from_disk && cached.is_none() {
        driver_cache::note_cold_miss(origin);
    }
    drop(_probe_blob_lookup);
    let rejected_generation = cached.clone();
    // (for the driver compile log of this pipeline only)
    GRAPHICS_STAGES.with(|s| s.set(Some((vs_took, ps_took))));
    let _probe_memory_probe = super::super::pso_async::enter_memory_probe();
    let mem_start = cached.is_some().then(memory_avail_mb).flatten();
    drop(_probe_memory_probe);
    let blob_kind = if depth_bounds { "graphics-stream-db" } else { "graphics" };
    let build = if let Some(pso) = library_pso {
        *ppv = adopt_library_pso(pso);
        GraphicsPsoBuild { hr: S_OK, built_in_driver: std::time::Duration::ZERO, reused: false, cache_eligible: false, used_rect_gs: rect_gs.is_some() }
    } else { create_graphics_pso_cached(
        &mut copy,
        cached.as_deref().map(Vec::as_slice),
        rect_gs.is_some(),
        |stale_hr| {
            if let Some(expected) = rejected_generation.as_ref() {
                forget_graphics_blob_if(gkey, expected);
            }
            if from_disk {
                driver_cache::note_result(stale_hr, loaded.take(), origin, blob_kind, disk_key.0, scope);
            }
        },
        |label, has_cached, f| driver_compile_identified_hr(label, bytes, gate_compute_driver_compile(has_cached), Some(ps_hash), has_cached, f),
        |c| if depth_bounds {
            let stream = depth_bounds_stream(c);
            let desc = D3D12_PIPELINE_STATE_STREAM_DESC { SizeInBytes: stream.0.len(), pPipelineStateSubobjectStream: stream.0.as_ptr() as _ };
            let create: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
            finish_pso(this, create, &desc as *const _ as _, riid, ppv)
        } else { finish_pso(this, f, c as *const _ as *const c_void, riid, ppv) },
    ) };
    GRAPHICS_STAGES.with(|s| s.set(None));
    let hr = build.hr;
    if build.reused {
        if let Some(blob) = cached.as_ref() {
            driver_cache::note_blob_build(
                "graphics",
                Some(ps_hash),
                bytes,
                hr,
                build.built_in_driver,
                blob,
                mem_start,
                || (!ppv.is_null()).then(|| read_pso_cached_blob(*ppv)).flatten(),
            );
            crate::shaders::warm_replay::accepted(disk.as_deref(), blob);
        }
    }
    if cacheable && build.cache_eligible {
        let kept = keep_driver_blob(&GRAPHICS_BLOBS, GRAPHICS_BLOBS_MAX, gkey, bytes, disk.as_deref(), build.built_in_driver,
            || read_pso_cached_blob(*ppv)).or_else(|| graphics_blob(gkey));
        if let (Some(p), Some(b)) = (disk.as_deref(), kept) {
            crate::shaders::warm_replay::accepted(Some(p), &b);
        }
    } else if build.reused && from_disk {
        GRAPHICS_BLOBS.admit_disk_hit(gkey, cached.as_ref().unwrap(), GRAPHICS_BLOBS_MAX);
        driver_cache::note_result(hr, loaded.take(), origin, blob_kind, disk_key.0, scope);
    }
    // Never store a GS-less fallback from `retry_without_rect_gs` under the with-GS `gkey`:
    // otherwise subsequent `load_graphics` would return the GS-less PSO and tag it as `RECT_LIST_GS`.
    if cacheable && hr >= 0 && (rect_gs.is_none() || build.used_rect_gs) && !ppv.is_null() && !(*ppv).is_null() {
        if let Some(pso) = ID3D12PipelineState::from_raw_borrowed(&*ppv) {
            if let Err(e) = crate::shaders::pipeline_library::store(driver_cache::graphics_name(gkey.0, gkey.1), pso) {
                note_translation_error(e);
                return Some(E_INVALIDARG);
            }
        }
    }
    if hr < 0 {
        if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
            return None;
        }
        note_translation_error(format!(
            "the driver rejected the PSO with the translated shaders ({hr:#x}; topology type {}, {} render targets, DSV format {}, HS {}, GS {})",
            copy.PrimitiveTopologyType.0,
            copy.NumRenderTargets,
            copy.DSVFormat.0,
            !copy.HS.pShaderBytecode.is_null(),
            !copy.GS.pShaderBytecode.is_null()
        ));
        return None;
    }
    let n = TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    note_live_pso(*ppv as usize, NativePsoKind::Graphics, bytes);
    note_pso_rs(*ppv, rs);
    super::super::dred::label(*ppv as usize, &[("vs", Some(vs)), ("ps", shader_bytes(&d.PS))]);
    TRANSLATED_GRAPHICS.insert(*ppv as usize, ());
    note_rect_list_gs(*ppv as usize, &copy, build.used_rect_gs);
    if !quad_sample_mask && shader_bytes(&d.PS).is_some_and(is_console) {
        if let Some(owned) = own_graphics(desc) {
            quad_mask_variant::note_graphics(*ppv as usize, this, f, owned, cacheable, depth_bounds);
        }
    }
    if (super::super::gpu_profile::on() || super::super::gpu_times::enabled() || super::super::tiny_uav_probe::follow_enabled()) && !super::super::present::trace_frame() {
        let ps = shader_bytes(&d.PS).map_or(0, crate::gpu::shader::fnv64);
        PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (crate::gpu::shader::fnv64(vs), ps));
    }
    if super::super::present::trace_frame() {
        let ps = shader_bytes(&d.PS).map_or(0, crate::gpu::shader::fnv64);
        PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (crate::gpu::shader::fnv64(vs), ps));
        // the input layout (semantic index, format, slot, offset) – what the vertices are read as
        let il = &d.InputLayout;
        let elems: Vec<String> = if il.NumElements > 0 && !il.pInputElementDescs.is_null() {
            std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize)
                .iter()
                .map(|e| format!("{}{} fmt {} slot {} @{}", e.SemanticName.to_string().unwrap_or_default(), e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset as i32))
                .collect()
        } else {
            Vec::new()
        };
        PSO_LAYOUTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, elems.join(", "));
        static N: AtomicU64 = AtomicU64::new(0);
        // (with `UCL_TRACE_FORMATS`, only pipelines that draw into a target of those formats: a
        // title's menus make the first 400 long before the ones looked for)
        let formats = super::super::bind::trace_formats();
        let wanted = formats.is_empty()
            || d.RTVFormats[..d.NumRenderTargets.min(8) as usize].iter().any(|f| formats.contains(&f.0))
            || super::super::bind::trace_dsv_formats().contains(&d.DSVFormat.0);
        if wanted && N.fetch_add(1, Ordering::Relaxed) < 1500 {
            let b = &d.BlendState.RenderTarget[0];
            let z = &d.DepthStencilState;
            crate::xlog_info!(
                "frame trace: PSO vs {:016x} ps {ps:016x}: RTs {} {:?} DSV {} samples {}, depth (enable {}, write {}, func {}), stencil {}, blend0 (enable {}, src {} dst {} op {}, alpha src {} dst {}, mask {:#x}), cull {} fill {} depth clip {}, sample mask {:#x}",
                crate::gpu::shader::fnv64(vs),
                d.NumRenderTargets,
                &d.RTVFormats[..d.NumRenderTargets.min(8) as usize].iter().map(|f| f.0).collect::<Vec<_>>(),
                d.DSVFormat.0,
                d.SampleDesc.Count,
                z.DepthEnable.as_bool(),
                z.DepthWriteMask.0,
                z.DepthFunc.0,
                z.StencilEnable.as_bool(),
                b.BlendEnable.as_bool(),
                b.SrcBlend.0,
                b.DestBlend.0,
                b.BlendOp.0,
                b.SrcBlendAlpha.0,
                b.DestBlendAlpha.0,
                b.RenderTargetWriteMask,
                d.RasterizerState.CullMode.0,
                d.RasterizerState.FillMode.0,
                d.RasterizerState.DepthClipEnable.as_bool(),
                d.SampleMask
            );
            if z.StencilEnable.as_bool() {
                let f = |o: &D3D12_DEPTH_STENCILOP_DESC| (o.StencilFunc.0, o.StencilPassOp.0, o.StencilFailOp.0, o.StencilDepthFailOp.0);
                crate::xlog_info!(
                    "frame trace: … its stencil: read mask {:#x} write mask {:#x}, front (func, pass, fail, depth fail) {:?}, back {:?}",
                    z.StencilReadMask,
                    z.StencilWriteMask,
                    f(&z.FrontFace),
                    f(&z.BackFace)
                );
            }
        }
    }
    if n < 5 || n % 1000 == 0 {
        crate::xlog_info!("D3D12.X: graphics PSO from translated console shaders (#{})", n + 1);
    }
    Some(hr)
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_graphics_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let _cost = crate::hle::api_cost::time(crate::hle::api_cost::Call::Pipeline);
    let hr = graphics_pso(this, desc, riid, ppv, false, true);
    note_pipeline_for_dump(this, desc, ppv, hr);
    hr
}

/// `UCL_DUMP_TARGETS`: pipeline `*ppv` was made from the graphics desc `desc` – its shaders,
/// blend state and formats, for the pipelines a dumped target lists (`targets::note_pipeline`).
pub(super) unsafe fn note_pipeline_for_dump(this: *mut c_void, desc: *const c_void, ppv: *mut *mut c_void, hr: HRESULT) {
    if !(super::super::targets::enabled() || super::super::capture::enabled()) || hr < 0 || ppv.is_null() || (*ppv).is_null() || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return;
    }
    let d = &*(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    // (in `own_graphics`' order: the set's key is the one `pso_async` and `used-pipelines.txt` know)
    let stages: Vec<(&'static str, &[u8])> = [("vs", &d.VS), ("ps", &d.PS), ("ds", &d.DS), ("hs", &d.HS), ("gs", &d.GS)].into_iter().filter_map(|(s, b)| shader_bytes(b).map(|b| (s, b))).collect();
    super::super::targets::note_pipeline(*ppv as usize, &stages, &d.BlendState.RenderTarget[0], &d.RTVFormats[..d.NumRenderTargets.min(8) as usize], graphics_wave32(this));
    super::super::targets::note_pipeline_depth_stencil(*ppv as usize, &d.DepthStencilState, d.DSVFormat.0);
    super::super::capture::note_graphics(*ppv as usize, d, &stages, graphics_wave32(this));
}

/// Set once an Xbox One embedded-DXIL graphics PSO (`XDAT` entry `0x07` with real `BC\xC0\xDE`
/// bitcode) is built natively on PC D3D12. Stays `false` for all Xbox Series X|S RDNA2 (`NOBC`)
/// titles so their CBV and descriptor-heap hot paths remain 100% untouched.
static EMBEDDED_DXIL_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(in crate::hle::d3d12x) fn embedded_dxil_active() -> bool {
    EMBEDDED_DXIL_ACTIVE.load(Ordering::Acquire)
}

fn unwrap_embedded_dxil_stages(stages: [Option<&[u8]>; 5]) -> Option<[Option<Vec<u8>>; 5]> {
    let mut unwrapped: [Option<Vec<u8>>; 5] = [None, None, None, None, None];
    let mut any_unwrapped = false;
    for (i, st) in stages.iter().enumerate() {
        let Some(bytes) = *st else { continue };
        if crate::gpu::recomp::pso::is_console(bytes) {
            let pc_dxil = crate::gpu::xbox::extract_embedded_dxil(bytes)?;
            unwrapped[i] = Some(pc_dxil);
            any_unwrapped = true;
        }
    }
    any_unwrapped.then_some(unwrapped)
}

/// If running an Xbox One (`d3d12_x.dll`) title and every console shader stage in `desc` carries
/// embedded real DXIL bitcode (Xbox One XDAT), unwrap them into clean PC DXIL containers and build
/// the graphics PSO natively on PC D3D12. Strictly bypassed for Xbox Series X|S (`d3d12_xs.dll`)
/// titles, which must always run on the RDNA2 translation path even if their containers carry
/// embedded DXIL alongside RDNA2 FSSM.
unsafe fn try_embedded_dxil_graphics_pso(
    this: *mut c_void,
    f: PsoFn,
    desc: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if !crate::hle::xg::is_xbox_one_mode() {
        return None;
    }
    if desc.is_null() || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let orig = &*(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    let stages = [
        shader_bytes(&orig.VS),
        shader_bytes(&orig.PS),
        shader_bytes(&orig.DS),
        shader_bytes(&orig.HS),
        shader_bytes(&orig.GS),
    ];
    let unwrapped = unwrap_embedded_dxil_stages(stages)?;

    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(orig);
    if let Some(b) = &unwrapped[0] { copy.VS = bytecode(b); }
    if let Some(b) = &unwrapped[1] { copy.PS = bytecode(b); }
    if let Some(b) = &unwrapped[2] { copy.DS = bytecode(b); }
    if let Some(b) = &unwrapped[3] { copy.HS = bytecode(b); }
    if let Some(b) = &unwrapped[4] { copy.GS = bytecode(b); }
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    pc_topology_type(&mut copy);

    let hr = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let n = LOGGED.fetch_add(1, Ordering::Relaxed);
    if n < 8 {
        crate::xlog_info!("D3D12.X: embedded Xbox One DXIL graphics PSO #{n} -> hr={hr:#x}");
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        EMBEDDED_DXIL_ACTIVE.store(true, Ordering::Release);
        let total: usize = unwrapped.iter().flatten().map(Vec::len).sum();
        note_live_pso(*ppv as usize, NativePsoKind::Other, total);
        return Some(hr);
    }
    None
}

/// `dev_create_graphics_pso`; `stream`: the desc is a pipeline stream's (`stream_pipeline`).
pub(super) unsafe fn graphics_pso(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, stream: bool, cacheable: bool) -> HRESULT {
    super::super::null::capture_graphics_desc(desc as *const u8);
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateGraphicsPipelineState")));
    if let Some(hr) = try_embedded_dxil_graphics_pso(this, f, desc, riid, ppv) {
        return hr;
    }
    let (translated, missed) = if super::super::pso_async::enabled() { attempt(|| translated_graphics_pso(this, f, desc, riid, ppv, cacheable)) } else { (translated_graphics_pso(this, f, desc, riid, ppv, cacheable), false) };
    if missed {
        let build = if cacheable { build_graphics } else { build_graphics_uncacheable };
        if let Some(hr) = own_graphics(desc).and_then(|o| go_background(this, f, desc, riid, ppv, false, o, standin_graphics, graphics_key, build)) {
            return hr;
        }
        if let Some(hr) = translated_graphics_pso(this, f, desc, riid, ppv, cacheable) {
            return hr;
        }
    } else if let Some(hr) = translated {
        return hr;
    }
    let pc = untranslated_stream_desc(desc, stream);
    let hr = finish_pso(this, f, pc.as_ref().map_or(desc, |g| g as *const _ as *const c_void), riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::Other, 0);
    }
    if hr >= 0 || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return hr;
    }
    let d = dummy();
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    copy.VS = bytecode(&d.vs);
    copy.PS = bytecode(&d.ps);
    copy.DS = D3D12_SHADER_BYTECODE::default();
    copy.HS = D3D12_SHADER_BYTECODE::default();
    copy.GS = D3D12_SHADER_BYTECODE::default();
    copy.StreamOutput = std::mem::zeroed();
    copy.InputLayout = D3D12_INPUT_LAYOUT_DESC::default();
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    pc_topology_type(&mut copy);
    let hr2 = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr2 >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::Other, d.vs.len() + d.ps.len());
    }
    note_fallback("graphics PSO", hr, hr2 >= 0);
    if hr2 >= 0 {
        hr2
    } else {
        hr
    }
}

#[cfg(test)]
mod embedded_dxil_pso_tests {
    use super::*;
    use crate::gpu::xbox::tests::{container, embedded_dxil_sample, fssm, sample, CODE};

    #[test]
    fn embedded_dxil_pso_unwraps_console_stages_and_skips_xsx_nobc() {
        let vs_emb = embedded_dxil_sample(1);
        let ps_emb = embedded_dxil_sample(0);
        let ps_nobc = sample(0, &[fssm(&CODE, &[(5, 1)])]);
        let pc_only = container(&[(b"OSGN", &[0u8; 8])]);

        // Pure PC shaders do not engage embedded DXIL unwrapping.
        assert!(unwrap_embedded_dxil_stages([Some(&pc_only), None, None, None, None]).is_none());

        // XSX RDNA2 NOBC shaders must stay on the RDNA2 translation path.
        assert!(unwrap_embedded_dxil_stages([Some(&ps_nobc), None, None, None, None]).is_none());

        // Mixed embedded-DXIL + NOBC stages must bail out atomically.
        assert!(unwrap_embedded_dxil_stages([Some(&vs_emb), Some(&ps_nobc), None, None, None]).is_none());

        // All console stages carrying real embedded DXIL unwrap cleanly to PC DXIL containers.
        let out = unwrap_embedded_dxil_stages([Some(&vs_emb), Some(&ps_emb), None, None, None])
            .expect("embedded DXIL stages must unwrap");
        assert!(out[0].is_some() && out[1].is_some());
        assert!(out[2].is_none() && out[3].is_none() && out[4].is_none());
        assert!(!crate::gpu::xbox::is_xbox(out[0].as_ref().unwrap()));
        assert!(!crate::gpu::xbox::is_xbox(out[1].as_ref().unwrap()));
        assert!(!embedded_dxil_active());

        // When Xbox One mode is off (XSX d3d12_xs.dll), try_embedded_dxil_graphics_pso must
        // immediately bypass even before inspecting the PSO desc.
        assert!(!crate::hle::xg::is_xbox_one_mode());
        let noop_fn: PsoFn = {
            unsafe extern "system" fn dummy(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
                unreachable!("must not be called when Xbox One mode is inactive")
            }
            dummy
        };
        unsafe {
            assert!(
                try_embedded_dxil_graphics_pso(
                    std::ptr::null_mut(),
                    noop_fn,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
                .is_none()
            );
        }
    }
}
