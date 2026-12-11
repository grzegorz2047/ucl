//! CreatePipelineState, and graphics pipelines from streams that keep their form.
use super::*;

pub(super) struct GraphicsStreamBuild {
    pub(super) hr: HRESULT,
    built_in_driver: std::time::Duration,
    reused: bool,
    pub(super) cache_eligible: bool,
    pub(super) used_rect_gs: bool,
}

/// HRESULTs documented for a cached pipeline made by another adapter or driver, plus the
/// invalid-argument result D3D12Core returns for an otherwise unreadable cached blob.
fn stale_cached_pso_refusal(hr: HRESULT) -> bool {
    matches!(hr as u32, 0x8007_0057 | 0x887e_0001 | 0x887e_0002)
}

pub(super) fn create_graphics_stream_cached(
    stream: &StreamOut,
    without_rect_gs: Option<&StreamOut>,
    cached: Option<&[u8]>,
    mut on_stale_cache: impl FnMut(HRESULT),
    mut run: impl FnMut(&str, bool, &StreamOut) -> (HRESULT, std::time::Duration),
) -> GraphicsStreamBuild {
    if let Some(blob) = cached {
        let mut with_cache = stream.clone();
        with_cache.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, &D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: blob.as_ptr() as *const c_void,
            CachedBlobSizeInBytes: blob.len(),
        });
        let (hr, took) = run("graphics stream", true, &with_cache);
        if hr >= 0 {
            return GraphicsStreamBuild { hr, built_in_driver: took, reused: true, cache_eligible: false, used_rect_gs: without_rect_gs.is_some() };
        }
        if !stale_cached_pso_refusal(hr) {
            return GraphicsStreamBuild { hr, built_in_driver: took, reused: false, cache_eligible: false, used_rect_gs: without_rect_gs.is_some() };
        }
        // A cached blob describes the stream including its rect-list GS. Discard it before
        // deciding whether the driver objects to that GS rather than to the stale blob.
        on_stale_cache(hr);
    }
    let label = if cached.is_some() { "graphics stream retry" } else { "graphics stream" };
    let (hr, took) = run(label, false, stream);
    if rejected_rect_list_gs(hr, without_rect_gs.is_some()) {
        note_translation_error(format!("the driver rejected the graphics stream with the rect list GS ({hr:#x}): rect list drawn as triangles"));
        let (fallback, fallback_took) = run("graphics stream without rect GS", false, without_rect_gs.unwrap());
        return GraphicsStreamBuild {
            hr: fallback,
            built_in_driver: fallback_took,
            reused: false,
            // The fallback is a different pipeline and must never replace the with-GS key.
            cache_eligible: false,
            used_rect_gs: false,
        };
    }
    GraphicsStreamBuild {
        hr,
        built_in_driver: took,
        reused: false,
        cache_eligible: hr >= 0,
        used_rect_gs: without_rect_gs.is_some(),
    }
}

pub(super) unsafe fn translated_graphics_stream(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    with_switch_fallback(|| translated_graphics_stream_once(this, desc, riid, ppv))
}

unsafe fn translated_graphics_stream_once(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
    if !crate::gpu::shader::readable(desc as usize, 16) { return None; }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) { return None; }
    let (subs, cacheable) = known_subobjects_checked(std::slice::from_raw_parts(base as *const u8, size));
    if !cacheable { return None; }
    if subobjects_have_unreadable_shader(&subs) { return Some(E_INVALIDARG); }
    let vs = subs.iter().find(|s| s.0 == 1).and_then(|s| payload_shader(s.1)).filter(|b| is_console(b))?;
    if subs.iter().any(|s| matches!(s.0, 3 | 4) && payload_shader(s.1).is_some()) {
        note_translation_error("graphics stream with HS/DS – not supported yet".into());
        return Some(E_INVALIDARG);
    }
    if super::super::pso_async::lazy() && crate::gpu::recomp::dxc::defer() { return None; }
    let split = graphics_wave32(this);
    super::gfx_export_audit::audit_console_vs(vs);
    let vs_c = match console_to_dxil_for(vs, Stage::Vertex, 0, split) { Ok(b) => b, Err(e) => { note_translation_error(format!("VS: {e}")); return Some(E_INVALIDARG); } };
    let mut samplers = vs_c.samplers;
    let vs_samplers = samplers.len();
    let console_ps = subs.iter().find(|s| s.0 == 2).and_then(|s| payload_shader(s.1));
    let (rt_count, rt_formats) = stream_rt_formats(&subs);
    let rt32 = rt32_mask_d3d12(rt_count, &rt_formats);
    let ps_dxil = match console_ps {
        Some(p) if is_console(p) => {
            super::gfx_export_audit::audit_console_ps(p, rt_count, &rt_formats);
            match crate::gpu::recomp::pso::console_ps_to_dxil_for(p, 0, split, rt32) {
                Ok(b) => { samplers.extend(b.samplers); Some(b.dxil) }
                Err(e) => { note_translation_error(format!("PS: {e}")); return Some(E_INVALIDARG); }
            }
        }
        Some(p) => Some(p.to_vec()),
        None => None,
    };
    let is_rect = subs.iter().find(|s| s.0 == 14 && s.1.len() >= 4).is_some_and(|s| i32::from_le_bytes(s.1[0..4].try_into().unwrap()) == RECT_LIST_TYPE);
    let rect_gs = if is_rect && !subs.iter().any(|s| s.0 == 5 && payload_shader(s.1).is_some()) { rect_list_gs(vs, console_ps).map_err(|e| note_translation_error(format!("rect list drawn as triangles: {e}"))).ok() } else { None };
    let Some(rs) = abi_rs_for_stages(this, &samplers, vs_samplers) else { return Some(E_INVALIDARG) };
    let ps_hash = console_ps.map_or(0, crate::gpu::shader::fnv64);
    let (no_stencil, no_cull) = (debug_pso_switch("UCL_DEBUG_NO_STENCIL", ps_hash), debug_pso_switch("UCL_DEBUG_NO_CULL", ps_hash));
    let fs: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
    let caps = stream_caps_for(this);
    let stream = rewrite_graphics_stream_with_caps(&subs, rs, &vs_c.dxil, ps_dxil.as_deref(), rect_gs.as_deref(), no_stencil, no_cull, caps);
    let without_rect_gs = rect_gs.as_ref().map(|_| rewrite_graphics_stream_with_caps(&subs, rs, &vs_c.dxil, ps_dxil.as_deref(), None, no_stencil, no_cull, caps));
    let origin = driver_cache::current_blob_origin();
    let scope = driver_cache_scope(this);
    let mem_windows = crate::gpu::recomp::pso::mem_windows();
    let disk_key = two_pass_identity::graphics_stream_key(&stream.0, &samplers, mem_windows);
    let key = disk_key.map(|(hash, bytes)| (hash, bytes, rs as usize));
    let mut cached = key.and_then(graphics_blob);
    let disk = disk_key.and_then(|k| driver_cache::graphics_path_for_scope(k, scope, mem_windows));
    let from_disk = key.is_some() && cached.is_none();
    let mut loaded = None;
    if from_disk {
        loaded = disk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    if from_disk && cached.is_none() {
        driver_cache::note_cold_miss(origin);
    }
    let submit = |label: &str, has_cached: bool, out: &StreamOut| {
        let d = [out.0.len(), out.0.as_ptr() as usize];
        driver_compile_identified(label, out.shader_bytes(), gate_compute_driver_compile(has_cached), Some(ps_hash), has_cached,
            || finish_pso(this, fs, d.as_ptr() as *const c_void, riid, ppv))
    };
    let blob_key_hash = disk_key.map_or(ps_hash, |(h, _)| h);
    let rejected_generation = cached.clone();
    let build = create_graphics_stream_cached(
        &stream,
        without_rect_gs.as_ref(),
        cached.as_deref().map(Vec::as_slice),
        |stale_hr| {
            if let (Some(k), Some(expected)) = (key, rejected_generation.as_ref()) {
                forget_graphics_blob_if(k, expected);
            }
            if from_disk {
                driver_cache::note_result(stale_hr, loaded.take(), origin, "graphics-stream", blob_key_hash, scope);
            }
        },
        submit,
    );
    let hr = build.hr;
    if let Some(k) = key.filter(|_| build.cache_eligible) {
        keep_driver_blob(&GRAPHICS_BLOBS, GRAPHICS_BLOBS_MAX, k, stream.shader_bytes(), disk.as_deref(), build.built_in_driver,
            || read_pso_cached_blob(*ppv));
    } else if build.reused && from_disk {
        GRAPHICS_BLOBS.admit(key.unwrap(), cached.as_ref().unwrap().clone(), GRAPHICS_BLOBS_MAX);
        driver_cache::note_result(hr, loaded.take(), origin, "graphics-stream", blob_key_hash, scope);
    } else if !build.reused && from_disk && loaded.is_some() {
        driver_cache::note_refusal_only(hr, origin, "graphics-stream", blob_key_hash, scope);
    }
    if hr < 0 {
        note_translation_error(format!("the driver rejected the graphics stream with the translated shaders ({hr:#x})"));
        return Some(hr);
    }
    let n = TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    if !ppv.is_null() && !(*ppv).is_null() {
        let final_bytes = if build.used_rect_gs {
            stream.shader_bytes()
        } else {
            without_rect_gs.as_ref().map_or_else(|| stream.shader_bytes(), StreamOut::shader_bytes)
        };
        note_live_pso(*ppv as usize, NativePsoKind::Graphics, final_bytes);
        note_pso_rs(*ppv, rs);
        super::super::dred::label(*ppv as usize, &[("vs", Some(vs)), ("ps", console_ps)]);
        TRANSLATED_GRAPHICS.insert(*ppv as usize, ());
        if build.used_rect_gs { RECT_LIST_GS.lock().unwrap().get_or_insert_with(HashSet::new).insert(*ppv as usize); }
    }
    if n < 5 || n % 1000 == 0 { crate::xlog_info!("D3D12.X: graphics stream PSO from translated console shaders (#{})", n + 1); }
    Some(hr)
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_pipeline_state(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = pipeline_state(this, desc, riid, ppv);
    // `UCL_CAPTURE_FRAME`: a stream the graphics and compute paths did not note (mesh)
    if super::super::capture::enabled() && hr >= 0 && !ppv.is_null() {
        super::super::capture::note_stream(*ppv as usize);
    }
    note_mesh_stream_for_dump(desc, ppv, hr);
    hr
}

unsafe fn pipeline_state(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    super::super::null::capture_stream_desc(desc as *const u8);
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
    let (translated, missed) = if super::super::pso_async::enabled() { attempt(|| translated_mesh_stream(this, desc, riid, ppv)) } else { (translated_mesh_stream(this, desc, riid, ppv), false) };
    if missed {
        if let Some(hr) = own_stream(desc).and_then(|o| go_background(this, f, desc, riid, ppv, false, o, standin_stream, stream_key, build_stream)) {
            return hr;
        }
        if let Some(hr) = translated_mesh_stream(this, desc, riid, ppv) {
            return hr;
        }
    } else if let Some(hr) = translated {
        return hr;
    }
    match stream_pipeline_for(this, desc) {
        StreamPipeline::Graphics(d, cacheable) => {
            let g = &*d as *const _ as *const c_void;
            let hr = graphics_pso(this, g, riid, ppv, true, cacheable);
            note_pipeline_for_dump(this, g, ppv, hr);
            return hr;
        }
        StreamPipeline::GraphicsStream => {
            let (translated, missed) = if super::super::pso_async::enabled() { attempt(|| translated_graphics_stream(this, desc, riid, ppv)) } else { (translated_graphics_stream(this, desc, riid, ppv), false) };
            if missed {
                if let Some(hr) = own_stream(desc).and_then(|o| go_background(this, f, desc, riid, ppv, false, o, standin_stream, stream_key, build_stream)) {
                    return hr;
                }
                return translated_graphics_stream(this, desc, riid, ppv).unwrap_or(E_INVALIDARG);
            }
            return translated.unwrap_or(E_INVALIDARG);
        }
        StreamPipeline::Compute(d) => return dev_create_compute_pso(this, &*d as *const _ as *const c_void, riid, ppv),
        StreamPipeline::Unknown => {}
    }
    if stream_has_unreadable_shader(desc) {
        return E_INVALIDARG;
    }
    let hr = finish_pso(this, f, desc, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::Other, 0);
    }
    if hr >= 0 || !crate::gpu::shader::readable(desc as usize, 16) {
        return hr;
    }
    let Some((buf, _)) = fallback_stream(desc as *const u8) else {
        note_fallback("PSO stream", hr, false);
        return hr;
    };
    let new_desc: [usize; 2] = [buf.len(), buf.as_ptr() as usize];
    let hr2 = finish_pso(this, f, new_desc.as_ptr() as *const c_void, riid, ppv);
    if hr2 >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::Other, 0);
    }
    note_fallback("PSO stream", hr, hr2 >= 0);
    if hr2 >= 0 {
        hr2
    } else {
        hr
    }
}
