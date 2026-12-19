//! CreatePipelineState, and graphics pipelines from streams that keep their form.
use super::*;

static GRAPHICS_STREAM_UNOWNABLE: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_STREAM_UNCACHEABLE: AtomicU64 = AtomicU64::new(0);
static GRAPHICS_STREAM_UNRECORDABLE: AtomicU64 = AtomicU64::new(0);

const fn should_log_stream_miss(n: u64) -> bool {
    n > 0 && (n <= 8 || n.is_power_of_two())
}

unsafe fn note_graphics_stream_unownable(desc: *const c_void) {
    let n = GRAPHICS_STREAM_UNOWNABLE.fetch_add(1, Ordering::Relaxed) + 1;
    if should_log_stream_miss(n) {
        let types: Vec<u32> = if crate::gpu::shader::readable(desc as usize, 16) {
            let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
            if crate::gpu::shader::readable(base, size) {
                known_subobjects(std::slice::from_raw_parts(base as *const u8, size))
                    .into_iter()
                    .map(|(ty, _)| ty)
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        crate::xlog_warn!(
            "D3D12.X: graphics stream not ownable for async build (#{n}; subobjects {types:?}) – compiling synchronously"
        );
    }
}

fn note_graphics_stream_uncacheable(subs: &[(u32, &[u8])]) {
    let n = GRAPHICS_STREAM_UNCACHEABLE.fetch_add(1, Ordering::Relaxed) + 1;
    if should_log_stream_miss(n) {
        let types: Vec<u32> = subs.iter().map(|(ty, _)| *ty).collect();
        crate::xlog_warn!(
            "D3D12.X: graphics stream not cacheable (#{n}; subobjects {types:?}) – bypassing driver-blob cache"
        );
    }
}

fn note_graphics_stream_unrecordable(reason: &str) {
    let n = GRAPHICS_STREAM_UNRECORDABLE.fetch_add(1, Ordering::Relaxed) + 1;
    if should_log_stream_miss(n) {
        crate::xlog_warn!(
            "D3D12.X: graphics stream not recordable for preparation (#{n}; {reason})"
        );
    }
}

#[cfg(test)]
pub(super) fn graphics_stream_miss_counts() -> (u64, u64, u64) {
    (
        GRAPHICS_STREAM_UNOWNABLE.load(Ordering::Relaxed),
        GRAPHICS_STREAM_UNCACHEABLE.load(Ordering::Relaxed),
        GRAPHICS_STREAM_UNRECORDABLE.load(Ordering::Relaxed),
    )
}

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
    if hr != crate::util::E_ABORT && rejected_rect_list_gs(hr, without_rect_gs.is_some()) {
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
    translated_graphics_stream_once_with(this, desc, riid, ppv, false)
}

pub(super) unsafe fn translated_graphics_stream_once_with(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, quad_sample_mask: bool) -> Option<HRESULT> {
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
    let vs_c = {
        let _tr_guard = super::super::pso_async::enter_translate();
        match console_to_dxil_for(vs, Stage::Vertex, 0, split) { Ok(b) => b, Err(e) => { note_translation_error(format!("VS: {e}")); return Some(E_INVALIDARG); } }
    };
    let mut samplers = vs_c.samplers;
    let vs_samplers = samplers.len();
    let console_ps = subs.iter().find(|s| s.0 == 2).and_then(|s| payload_shader(s.1));
    let (rt_count, rt_formats) = stream_rt_formats(&subs);
    let rt32 = rt32_mask_d3d12(rt_count, &rt_formats);
    let ps_dxil = match console_ps {
        Some(p) if is_console(p) => {
            super::gfx_export_audit::audit_console_ps(p, rt_count, &rt_formats);
            let _tr_guard = super::super::pso_async::enter_translate();
            match crate::gpu::recomp::pso::console_ps_to_dxil_with(p, 0, split, rt32, quad_sample_mask) {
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
    let base_stream = rewrite_graphics_stream_with_caps(&subs, rs, &vs_c.dxil, ps_dxil.as_deref(), rect_gs.as_deref(), no_stencil, no_cull, caps);
    let base_without_rect_gs = rect_gs.as_ref().map(|_| rewrite_graphics_stream_with_caps(&subs, rs, &vs_c.dxil, ps_dxil.as_deref(), None, no_stencil, no_cull, caps));
    let static_bias = stream_static_depth_bias(&subs);
    let already_dynamic = stream_has_dynamic_depth_bias(&subs);
    let want_dynamic = !already_dynamic
        && !stream_has_active_stream_output(&subs)
        && super::super::device_x::stream_dynamic_depth_bias_enabled()
        && super::super::device_x::dynamic_depth_bias_supported(this);
    let (stream, injected_dynamic) = if want_dynamic {
        stream_with_dynamic_depth_bias(&base_stream).unwrap_or_else(|| (base_stream.clone(), false))
    } else {
        (base_stream.clone(), false)
    };
    let without_rect_gs = if injected_dynamic {
        base_without_rect_gs
            .as_ref()
            .map(|s| stream_with_dynamic_depth_bias(s).map_or_else(|| s.clone(), |(out, _)| out))
    } else {
        base_without_rect_gs.clone()
    };
    let mut used_dynamic = already_dynamic || injected_dynamic;
    let origin = driver_cache::current_blob_origin();
    let scope = driver_cache_scope(this);
    let mem_windows = crate::gpu::recomp::pso::mem_windows();
    let disk_key = two_pass_identity::graphics_stream_key_for_stages(&stream.0, &samplers, vs_samplers, mem_windows);
    if disk_key.is_none() {
        note_graphics_stream_uncacheable(&subs);
    }
    let key = disk_key.map(|(hash, bytes)| (hash, bytes, rs as usize));
    let library_pso = if ppv.is_null() {
        None
    } else {
        disk_key.and_then(|(hash, bytes)| {
            let stream_desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                SizeInBytes: stream.0.len(),
                pPipelineStateSubobjectStream: stream.0.as_ptr() as *mut c_void,
            };
            crate::shaders::pipeline_library::load_stream(&driver_cache::graphics_name(hash, bytes), &stream_desc)
        })
    };
    let mut cached = if library_pso.is_some() { None } else { key.and_then(graphics_blob) };
    let disk = disk_key.and_then(|k| driver_cache::graphics_path_for_scope(k, scope, mem_windows));
    let from_disk = key.is_some() && library_pso.is_none() && cached.is_none();
    let mut loaded = None;
    if from_disk {
        loaded = disk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    if from_disk && cached.is_none() {
        driver_cache::note_cold_miss(origin);
    }
    let submit_ppv = ppv;
    let mut submit = |label: &str, has_cached: bool, out: &StreamOut| {
        let d = [out.0.len(), out.0.as_ptr() as usize];
        driver_compile_identified_hr(label, out.shader_bytes(), gate_compute_driver_compile(has_cached), Some(ps_hash), has_cached,
            || finish_pso(this, fs, d.as_ptr() as *const c_void, riid, submit_ppv))
    };
    let blob_key_hash = disk_key.map_or(ps_hash, |(h, _)| h);
    let rejected_generation = cached.clone();
    let mem_start = cached.is_some().then(memory_avail_mb).flatten();
    let mut build = if let Some(pso) = library_pso {
        *ppv = adopt_library_pso(pso);
        GraphicsStreamBuild {
            hr: S_OK,
            built_in_driver: std::time::Duration::ZERO,
            reused: false,
            cache_eligible: false,
            used_rect_gs: without_rect_gs.is_some(),
        }
    } else {
        create_graphics_stream_cached(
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
            &mut submit,
        )
    };
    if build.hr < 0
        && injected_dynamic
        && !(build.hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff())
    {
        let retry = create_graphics_stream_cached(
            &base_stream,
            base_without_rect_gs.as_ref(),
            None,
            |_| {},
            &mut submit,
        );
        if retry.hr >= 0 {
            build = GraphicsStreamBuild {
                cache_eligible: false,
                ..retry
            };
            used_dynamic = false;
        }
    }
    let hr = build.hr;
    if build.reused {
        if let Some(blob) = cached.as_ref() {
            driver_cache::note_blob_build(
                "graphics-stream",
                Some(ps_hash),
                stream.shader_bytes(),
                hr,
                build.built_in_driver,
                blob,
                mem_start,
                || (!ppv.is_null()).then(|| read_pso_cached_blob(*ppv)).flatten(),
            );
            crate::shaders::warm_replay::accepted(disk.as_deref(), blob);
        }
    }
    if let Some(k) = key.filter(|_| build.cache_eligible) {
        let kept = keep_driver_blob(&GRAPHICS_BLOBS, GRAPHICS_BLOBS_MAX, k, stream.shader_bytes(), disk.as_deref(), build.built_in_driver,
            || (!ppv.is_null()).then(|| read_pso_cached_blob(*ppv)).flatten()).or_else(|| graphics_blob(k));
        if let (Some(p), Some(b)) = (disk.as_deref(), kept) {
            crate::shaders::warm_replay::accepted(Some(p), &b);
        }
    } else if build.reused && from_disk {
        GRAPHICS_BLOBS.admit_disk_hit(key.unwrap(), cached.as_ref().unwrap(), GRAPHICS_BLOBS_MAX);
        driver_cache::note_result(hr, loaded.take(), origin, "graphics-stream", blob_key_hash, scope);
    } else if !build.reused && from_disk && loaded.is_some() {
        driver_cache::note_refusal_only(hr, origin, "graphics-stream", blob_key_hash, scope);
    }
    if let Some((hash, bytes)) = disk_key.filter(|_| {
        hr >= 0 && (!injected_dynamic || used_dynamic) && (without_rect_gs.is_none() || build.used_rect_gs)
    }) {
        if !ppv.is_null() && !(*ppv).is_null() {
            if let Some(pso) = ID3D12PipelineState::from_raw_borrowed(&*ppv) {
                if let Err(e) = crate::shaders::pipeline_library::store(driver_cache::graphics_name(hash, bytes), pso) {
                    note_translation_error(e);
                    return Some(E_INVALIDARG);
                }
            }
        }
    }
    if hr < 0 {
        if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
            return Some(hr);
        }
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
        if used_dynamic {
            super::super::device_x::note_dynamic_depth_bias_pso(*ppv as usize, static_bias);
        }
        super::super::dred::label(*ppv as usize, &[("vs", Some(vs)), ("ps", console_ps)]);
        TRANSLATED_GRAPHICS.insert(*ppv as usize, ());
        if build.used_rect_gs {
            RECT_LIST_GS.lock().unwrap().get_or_insert_with(HashSet::new).insert(*ppv as usize);
        } else if let Some(s) = RECT_LIST_GS.lock().unwrap().as_mut() {
            s.remove(&(*ppv as usize));
        }
        if !quad_sample_mask && console_ps.is_some_and(is_console) {
            if let Some(owned) = own_stream(desc) {
                quad_mask_variant::note_graphics_stream(*ppv as usize, this, owned);
            }
        }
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
    let _raw_recipe = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::enter_raw_stream(desc)
    } else {
        None
    };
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
        StreamPipeline::Graphics(mut d, cacheable) => {
            let orig_flags = d.Flags;
            let already_dynamic = (orig_flags.0 as u32 & super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS) != 0;
            let has_console_gs = shader_bytes(&d.GS).is_some_and(crate::gpu::recomp::pso::is_console);
            let want_dynamic = !already_dynamic
                && !has_console_gs
                && d.StreamOutput.NumEntries == 0
                && super::super::device_x::stream_dynamic_depth_bias_enabled()
                && super::super::device_x::dynamic_depth_bias_supported(this);
            let mut used_dynamic = already_dynamic && !has_console_gs;
            if want_dynamic {
                d.Flags = D3D12_PIPELINE_STATE_FLAGS(
                    orig_flags.0 | super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS as i32,
                );
                used_dynamic = true;
            }
            let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
            let static_bias = super::super::device_x::DepthBias::new(
                clean(d.RasterizerState.DepthBias as f32),
                clean(d.RasterizerState.DepthBiasClamp),
                clean(d.RasterizerState.SlopeScaledDepthBias),
            );
            let g = &*d as *const _ as *const c_void;
            let mut hr = graphics_pso(this, g, riid, ppv, true, cacheable);
            if hr < 0
                && want_dynamic
                && !(hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff())
            {
                d.Flags = orig_flags;
                used_dynamic = false;
                let g_orig = &*d as *const _ as *const c_void;
                hr = graphics_pso(this, g_orig, riid, ppv, true, cacheable);
            }
            if hr >= 0 && used_dynamic && !ppv.is_null() && !(*ppv).is_null() {
                super::super::device_x::note_dynamic_depth_bias_pso(*ppv as usize, static_bias);
            }
            note_pipeline_for_dump(this, &*d as *const _ as *const c_void, ppv, hr);
            return hr;
        }
        StreamPipeline::GraphicsStream => {
            let (translated, missed) = if super::super::pso_async::enabled() { attempt(|| translated_graphics_stream(this, desc, riid, ppv)) } else { (translated_graphics_stream(this, desc, riid, ppv), false) };
            if missed {
                if let Some(o) = own_stream(desc) {
                    if let Some(hr) = go_background(this, f, desc, riid, ppv, false, o, standin_stream, stream_key, build_stream) {
                        return hr;
                    }
                } else {
                    note_graphics_stream_unownable(desc);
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
    let mut dyn_pc_stream: Option<(StreamOut, super::super::device_x::DepthBias)> = None;
    let mut pc_already_dynamic: Option<super::super::device_x::DepthBias> = None;
    if crate::gpu::shader::readable(desc as usize, 16) {
        let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
        if size >= 8 && crate::gpu::shader::readable(base, size) {
            let raw = std::slice::from_raw_parts(base as *const u8, size);
            let (subs, ok) = known_subobjects_checked(raw);
            if ok {
                let is_raster = subs.iter().any(|(ty, p)| matches!(*ty, 1 | 25) && payload_shader(p).is_some())
                    && !subs.iter().any(|(ty, p)| *ty == 6 && payload_shader(p).is_some());
                if is_raster {
                    let static_bias = stream_static_depth_bias(&subs);
                    if stream_has_dynamic_depth_bias(&subs) {
                        pc_already_dynamic = Some(static_bias);
                    } else if !stream_has_active_stream_output(&subs)
                        && super::super::device_x::stream_dynamic_depth_bias_enabled()
                        && super::super::device_x::dynamic_depth_bias_supported(this)
                    {
                        let base_stream = StreamOut(raw.to_vec(), 0);
                        if let Some((out, true)) = stream_with_dynamic_depth_bias(&base_stream) {
                            dyn_pc_stream = Some((out, static_bias));
                        }
                    }
                }
            }
        }
    }
    let (hr, pc_used_dynamic) = if let Some((out, static_bias)) = dyn_pc_stream {
        let d = [out.0.len(), out.0.as_ptr() as usize];
        let hr_dyn = finish_pso(this, f, d.as_ptr() as *const c_void, riid, ppv);
        if hr_dyn >= 0 {
            (hr_dyn, Some(static_bias))
        } else {
            (finish_pso(this, f, desc, riid, ppv), None)
        }
    } else {
        (finish_pso(this, f, desc, riid, ppv), pc_already_dynamic)
    };
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::Other, 0);
        if let Some(static_bias) = pc_used_dynamic {
            super::super::device_x::note_dynamic_depth_bias_pso(*ppv as usize, static_bias);
        }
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

/// Serialize a non-mesh console graphics pipeline stream for Phase 3 preparation
/// (`gfx_records::Entry::GraphicsStream`), preserving its exact subobjects, input layout, and
/// view instancing via the shared canonical decoders so replay produces the runtime
/// `graphics_stream_key`.
pub(super) unsafe fn record_graphics_stream(stream: &[u8]) -> Option<Vec<u8>> {
    use crate::gpu::recomp::pso::is_console;
    let (subs, cacheable) = known_subobjects_checked(stream);
    if subobjects_have_unreadable_shader(&subs) {
        return None;
    }
    let has_console_vs = subs
        .iter()
        .find(|(ty, _)| *ty == 1)
        .and_then(|(_, p)| payload_shader(p))
        .is_some_and(is_console);
    if !has_console_vs {
        return None;
    }
    // Mesh/compute/console-GS streams take separate paths and are not native GraphicsStreams.
    if subs.iter().any(|(ty, p)| matches!(*ty, 6 | 24 | 25) && payload_shader(p).is_some()) {
        return None;
    }
    if subs.iter().any(|(ty, p)| *ty == 5 && payload_shader(p).is_some_and(is_console)) {
        return None;
    }
    if !cacheable {
        note_graphics_stream_unrecordable("unknown or truncated subobject suffix");
        return None;
    }

    let mut stage_blobs: [Option<&[u8]>; 5] = [None; 5];
    let mut raw_subs: Vec<(u32, &[u8])> = Vec::with_capacity(subs.len());
    let mut input_layout = CanonicalInputLayout::default();
    let mut view_instancing: Option<CanonicalViewInstancing> = None;
    let mut seen = 0u32;

    for &(ty, payload) in &subs {
        if ty >= 32 {
            note_graphics_stream_unrecordable("unsupported subobject type");
            return None;
        }
        let bit = 1u32 << ty;
        if seen & bit != 0 {
            note_graphics_stream_unrecordable("duplicate subobject type");
            return None;
        }
        seen |= bit;
        match ty {
            0 | 19 => {}
            1 => {
                let Some(code) = payload_shader(payload).filter(|b| is_console(b)) else {
                    note_graphics_stream_unrecordable("missing console VS");
                    return None;
                };
                stage_blobs[0] = Some(code);
            }
            2 => {
                if let Some(code) = payload_shader(payload) {
                    stage_blobs[1] = Some(code);
                }
            }
            3 | 4 => {
                if payload_shader(payload).is_some() {
                    note_graphics_stream_unrecordable("HS/DS not supported");
                    return None;
                }
                if payload.len() >= std::mem::size_of::<D3D12_SHADER_BYTECODE>()
                    && read_sub::<D3D12_SHADER_BYTECODE>(payload).BytecodeLength == 0
                {
                    raw_subs.push((ty, &[]));
                }
            }
            5 => {
                if let Some(code) = payload_shader(payload) {
                    stage_blobs[4] = Some(code);
                } else if payload.len() >= std::mem::size_of::<D3D12_SHADER_BYTECODE>()
                    && read_sub::<D3D12_SHADER_BYTECODE>(payload).BytecodeLength == 0
                {
                    raw_subs.push((ty, &[]));
                }
            }
            6 | 25 => {
                note_graphics_stream_unrecordable("unexpected CS/MS subobject");
                return None;
            }
            24 => {}
            7 => {
                if payload.len() < std::mem::size_of::<D3D12_STREAM_OUTPUT_DESC>() {
                    note_graphics_stream_unrecordable("truncated stream output");
                    return None;
                }
                let so: D3D12_STREAM_OUTPUT_DESC = std::ptr::read_unaligned(payload.as_ptr().cast());
                if so.NumEntries != 0 || so.NumStrides != 0 || so.RasterizedStream != 0 {
                    note_graphics_stream_unrecordable("active stream output");
                    return None;
                }
            }
            12 => {
                let Some(il) = decode_input_layout_subobject(payload) else {
                    note_graphics_stream_unrecordable("invalid or unreadable input layout");
                    return None;
                };
                input_layout = il;
            }
            22 => {
                let Some(vi) = decode_view_instancing_subobject(payload) else {
                    note_graphics_stream_unrecordable("invalid or unreadable view instancing");
                    return None;
                };
                if !vi.is_inert() {
                    view_instancing = Some(vi);
                }
            }
            8 | 9 | 10 | 11 | 13 | 14 | 15 | 16 | 17 | 18 | 20 | 21 | 26 | 27 | 28 => {
                raw_subs.push((ty, payload));
            }
            _ => {
                note_graphics_stream_unrecordable("unsupported subobject");
                return None;
            }
        }
    }

    let shaders = stage_blobs.map(|b| b.map_or(0, shader_key));
    let key = shader_set_key(stage_blobs.into_iter().flatten());
    let stream_inputs: Vec<super::super::gfx_records::StreamInput<'_>> = input_layout
        .elements
        .iter()
        .map(|e| super::super::gfx_records::StreamInput {
            semantic_name: e.semantic_name.as_deref(),
            semantic_index: e.semantic_index,
            format: e.format,
            input_slot: e.input_slot,
            aligned_byte_offset: e.aligned_byte_offset,
            input_slot_class: e.input_slot_class,
            instance_data_step_rate: e.instance_data_step_rate,
        })
        .collect();
    let vi_arg = view_instancing
        .as_ref()
        .map(|vi| (D3D12_VIEW_INSTANCING_FLAGS(vi.flags), vi.locations.as_slice()));
    let encoded = super::super::gfx_records::encode_graphics_stream(
        key,
        shaders,
        &raw_subs,
        &stream_inputs,
        vi_arg,
    );
    if encoded.is_none() {
        note_graphics_stream_unrecordable("graphics stream record validation failed");
    }
    encoded
}

pub(super) fn build_graphics_stream_from_record(
    record: &super::super::gfx_records::GraphicsStreamRecord,
    vs: &[u8],
    ps: Option<&[u8]>,
    gs: Option<&[u8]>,
) -> Result<StreamOut, String> {
    let mut stream = StreamOut::default();
    stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &std::ptr::null::<c_void>());
    stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs);
    if let Some(ps) = ps {
        stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps);
    }
    if let Some(gs) = gs {
        stream.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, gs);
    }
    for (ty, payload) in &record.subobjects {
        if matches!(*ty, 3..=5) && payload.is_empty() {
            stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(*ty as i32), &D3D12_SHADER_BYTECODE::default());
        } else {
            let Some((expected, palign)) = super::super::null::subobject_payload(*ty) else {
                return Err(format!("unsupported graphics stream subobject {ty}"));
            };
            if payload.len() != expected {
                return Err(format!("invalid graphics stream subobject {ty} length {}", payload.len()));
            }
            stream.raw(*ty, payload, palign == 8);
        }
    }
    if let Some(il) = record.input_layout() {
        stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &il);
    }
    if let Some(vi) = record.view_instancing() {
        stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, &vi);
    }
    Ok(stream)
}

/// Build a recorded native graphics pipeline stream on the adopted device from `prepare_device`
/// through `translated_graphics_stream`, reproducing the runtime `graphics_stream_key`,
/// driver-blob filename, and pipeline-library entry.
///
/// # Safety
/// `device` must be the live adopted device returned from `prepare_device`.
pub(crate) unsafe fn replay_graphics_stream_record(
    device: usize,
    record: &super::super::gfx_records::GraphicsStreamRecord,
    shaders: [Option<&[u8]>; 5],
) -> Result<(), String> {
    let [Some(vs), ps, ds, hs, gs] = shaders else {
        return Err("vertex shader missing from the graphics stream job".into());
    };
    if ds.is_some() || hs.is_some() {
        return Err("graphics stream replay does not support HS/DS".into());
    }
    let got_keys = shaders.map(|b| b.map_or(0, shader_key));
    if record.shaders != got_keys || record.key != shader_set_key(shaders.into_iter().flatten()) {
        return Err("graphics stream shaders do not match the recorded keys".into());
    }
    let stream = build_graphics_stream_from_record(record, vs, ps, gs)?;
    let desc = [stream.0.len(), stream.0.as_ptr() as usize];
    let mut out = std::ptr::null_mut();
    let hr = translated_graphics_stream(
        device as *mut c_void,
        desc.as_ptr().cast(),
        &pc_iid(Kind::PipelineState),
        &mut out,
    );
    if !out.is_null() {
        forget_pso(out as usize);
    }
    super::super::pso_async::release(out as usize);
    match hr {
        Some(hr) if hr >= 0 && !out.is_null() => Ok(()),
        Some(hr) => Err(format!("graphics stream replay failed ({hr:#x})")),
        None => Err("graphics stream record could not be translated".into()),
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn graphics_stream_live_vs_gfx_records_replay_produces_identical_cache_key() {
        use std::ffi::CString;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        let vs = crate::gpu::xbox::tests::sample(
            1,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
        );
        let ps = crate::gpu::xbox::tests::sample(
            0,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[(5, 1)])],
        );
        let names = [CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        let elems = [
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(names[0].as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(names[1].as_ptr().cast()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 12,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 1,
            },
        ];
        let locs = [
            D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 0, RenderTargetArrayIndex: 0 },
            D3D12_VIEW_INSTANCE_LOCATION { ViewportArrayIndex: 1, RenderTargetArrayIndex: 2 },
        ];
        let mut ds1_raw = [0xAAu8; std::mem::size_of::<D3D12_DEPTH_STENCIL_DESC1>()];
        let ds1 = D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            StencilEnable: true.into(),
            StencilReadMask: 0xF0,
            StencilWriteMask: 0x0F,
            DepthBoundsTestEnable: true.into(),
            ..Default::default()
        };
        unsafe {
            std::ptr::write_unaligned(ds1_raw.as_mut_ptr().cast(), ds1);
        }
        let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
        rt.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let r2 = D3D12_RASTERIZER_DESC2 {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_BACK,
            DepthBias: -2.5,
            LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW,
            DepthClipEnable: true.into(),
            ..Default::default()
        };
        let fake_cache = [0xCDu8; 16];

        let mut live = StreamOut::default();
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &(0x1000usize as *mut c_void));
        live.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        live.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        live.raw(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32, &ds1_raw, false);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2, &r2);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &DXGI_FORMAT_D32_FLOAT);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &u32::MAX);
        live.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            &D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: elems.len() as u32 },
        );
        live.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
            &D3D12_VIEW_INSTANCING_DESC {
                ViewInstanceCount: locs.len() as u32,
                pViewInstanceLocations: locs.as_ptr(),
                Flags: D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING,
            },
        );
        live.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
            &D3D12_STREAM_OUTPUT_DESC {
                pSODeclaration: 0x3000 as *const _,
                pBufferStrides: 0x4000 as *const _,
                ..Default::default()
            },
        );
        live.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
            &D3D12_CACHED_PIPELINE_STATE {
                pCachedBlob: fake_cache.as_ptr().cast(),
                CachedBlobSizeInBytes: fake_cache.len(),
            },
        );

        let caps = StreamCaps { depth_bounds: true, independent_stencil_masks: true, view_instancing: true };
        let (live_subs, live_ok) = known_subobjects_checked(&live.0);
        assert!(live_ok);
        let rew_live = unsafe {
            rewrite_graphics_stream_with_caps(&live_subs, 0x2000usize as *mut c_void, b"PC VS", Some(b"PC PS"), None, false, false, caps)
        };
        let key_live = unsafe { two_pass_identity::graphics_stream_key(&rew_live.0, &[], 4) }.expect("live key");

        // Own -> record -> decode -> rebuild stream -> rewrite -> key must match bit-for-bit.
        let desc = [live.0.len(), live.0.as_ptr() as usize];
        let owned = unsafe { own_stream(desc.as_ptr().cast()) }.expect("own_stream succeeds");
        let payload = unsafe { owned.record(0, &[]) }.expect("OwnedDesc::record emits tag 5");
        let Some(crate::hle::d3d12x::gfx_records::Entry::GraphicsStream(rec)) =
            crate::hle::d3d12x::gfx_records::decode(&payload)
        else {
            panic!("expected Entry::GraphicsStream");
        };
        assert_eq!(rec.shaders, [shader_key(&vs), shader_key(&ps), 0, 0, 0]);
        assert_eq!(rec.key, shader_set_key([vs.as_slice(), ps.as_slice()]));

        let replay = build_graphics_stream_from_record(&rec, &vs, Some(&ps), None).expect("rebuild stream");
        let (replay_subs, replay_ok) = known_subobjects_checked(&replay.0);
        assert!(replay_ok);
        let rew_replay = unsafe {
            rewrite_graphics_stream_with_caps(&replay_subs, 0x9000usize as *mut c_void, b"PC VS", Some(b"PC PS"), None, false, false, caps)
        };
        let key_replay = unsafe { two_pass_identity::graphics_stream_key(&rew_replay.0, &[], 4) }.expect("replay key");
        assert_eq!(key_live, key_replay, "live and Phase 3 replayed GraphicsStream must share the exact cache key");

        // Unrecordable console-VS graphics stream (active STREAM_OUTPUT) fails closed and increments telemetry.
        let (_, _, before_unrec) = graphics_stream_miss_counts();
        let mut unrec = StreamOut::default();
        unrec.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        unrec.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
            &D3D12_STREAM_OUTPUT_DESC { NumEntries: 1, ..Default::default() },
        );
        assert!(unsafe { record_graphics_stream(&unrec.0) }.is_none());
        let (_, _, after_unrec) = graphics_stream_miss_counts();
        assert!(after_unrec > before_unrec, "unrecordable graphics stream must be counted");
    }

    #[test]
    fn graphics_stream_zero_len_non_null_inactive_shaders_match_live_async_and_replay() {
        let vs = crate::gpu::xbox::tests::sample(
            1,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
        );
        let ps = crate::gpu::xbox::tests::sample(
            0,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[(5, 1)])],
        );
        let stale_empty = D3D12_SHADER_BYTECODE {
            pShaderBytecode: 0x6000usize as *const c_void,
            BytecodeLength: 0,
        };
        let mut live = StreamOut::default();
        live.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        live.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, &stale_empty);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &stale_empty);
        live.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, &stale_empty);
        live.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
            &D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: true.into(),
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );

        let caps = StreamCaps { depth_bounds: true, independent_stencil_masks: true, view_instancing: true };
        let (live_subs, live_ok) = known_subobjects_checked(&live.0);
        assert!(live_ok);
        let rew_live = unsafe {
            rewrite_graphics_stream_with_caps(&live_subs, 0x2000usize as *mut c_void, b"PC VS", Some(b"PC PS"), None, false, false, caps)
        };
        let rew_live_subs = stream_subobjects(&rew_live.0).expect("rewritten live subobjects");
        for ty in [3u32, 4, 5] {
            let (_, p) = rew_live_subs.iter().find(|(t, _)| *t == ty).expect("empty stage preserved");
            assert!(p.iter().all(|&b| b == 0), "rewrite must clear stale pointer on zero-len stage {ty}");
        }
        let key_live = unsafe { two_pass_identity::graphics_stream_key(&rew_live.0, &[], 4) }.expect("live key");

        // Direct key invariance on un-rewritten stream: (non-null, 0) == (null, 0).
        let mut zero_empty = StreamOut::default();
        zero_empty.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, b"PC VS");
        zero_empty.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, b"PC PS");
        zero_empty.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, &D3D12_SHADER_BYTECODE::default());
        zero_empty.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &D3D12_SHADER_BYTECODE::default());
        zero_empty.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, &D3D12_SHADER_BYTECODE::default());
        let mut stale_raw = StreamOut::default();
        stale_raw.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, b"PC VS");
        stale_raw.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, b"PC PS");
        stale_raw.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS, &stale_empty);
        stale_raw.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, &stale_empty);
        stale_raw.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, &stale_empty);
        assert_eq!(
            unsafe { two_pass_identity::graphics_stream_key(&stale_raw.0, &[], 4) },
            unsafe { two_pass_identity::graphics_stream_key(&zero_empty.0, &[], 4) },
        );

        // Async-owned path and Tag 5 record/replay (from both raw and owned streams) must all match.
        let desc = [live.0.len(), live.0.as_ptr() as usize];
        let owned = unsafe { own_stream(desc.as_ptr().cast()) }.expect("own_stream succeeds");
        let owned_buf = unsafe {
            let raw = owned.ptr() as *const usize;
            std::slice::from_raw_parts(*raw.add(1) as *const u8, *raw)
        };
        let (owned_subs, owned_ok) = known_subobjects_checked(owned_buf);
        assert!(owned_ok);
        let rew_async = unsafe {
            rewrite_graphics_stream_with_caps(&owned_subs, 0x3000usize as *mut c_void, b"PC VS", Some(b"PC PS"), None, false, false, caps)
        };
        let key_async = unsafe { two_pass_identity::graphics_stream_key(&rew_async.0, &[], 4) }.expect("async key");
        assert_eq!(key_live, key_async);

        let raw_payload = unsafe { record_graphics_stream(&live.0) }.expect("raw record");
        let owned_payload = unsafe { owned.record(0, &[]) }.expect("owned record");
        assert_eq!(raw_payload, owned_payload);
        let Some(crate::hle::d3d12x::gfx_records::Entry::GraphicsStream(rec)) =
            crate::hle::d3d12x::gfx_records::decode(&owned_payload)
        else {
            panic!("expected Entry::GraphicsStream");
        };
        let replay = build_graphics_stream_from_record(&rec, &vs, Some(&ps), None).expect("rebuild stream");
        let (replay_subs, replay_ok) = known_subobjects_checked(&replay.0);
        assert!(replay_ok);
        let rew_replay = unsafe {
            rewrite_graphics_stream_with_caps(&replay_subs, 0x4000usize as *mut c_void, b"PC VS", Some(b"PC PS"), None, false, false, caps)
        };
        let key_replay = unsafe { two_pass_identity::graphics_stream_key(&rew_replay.0, &[], 4) }.expect("replay key");
        assert_eq!(key_live, key_replay);
    }

    #[test]
    fn graphics_stream_ps_before_vs_matches_owned_shaders_key_and_tag5_record() {
        let vs = crate::gpu::xbox::tests::sample(
            1,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
        );
        let ps = crate::gpu::xbox::tests::sample(
            0,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[(5, 1)])],
        );
        let gs = b"PC-DXIL-GS-BYTES".as_slice();
        let ds1 = D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: true.into(),
            DepthBoundsTestEnable: true.into(),
            ..Default::default()
        };

        // Stream with PS and GS preceding VS.
        let mut ps_first = StreamOut::default();
        ps_first.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        ps_first.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, gs);
        ps_first.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        ps_first.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, &ds1);

        // Stream with canonical VS -> PS -> GS order.
        let mut vs_first = StreamOut::default();
        vs_first.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        vs_first.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        vs_first.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, gs);
        vs_first.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, &ds1);

        let d_rev = [ps_first.0.len(), ps_first.0.as_ptr() as usize];
        let d_std = [vs_first.0.len(), vs_first.0.as_ptr() as usize];
        let owned_rev = unsafe { own_stream(d_rev.as_ptr().cast()) }.expect("own ps_first");
        let owned_std = unsafe { own_stream(d_std.as_ptr().cast()) }.expect("own vs_first");
        let (key_rev, parts_rev) = owned_rev.shaders_key();
        let (key_std, parts_std) = owned_std.shaders_key();
        assert_eq!(key_rev, key_std, "OwnedDesc::shaders_key must match regardless of PS/GS/VS order");
        assert_eq!(parts_rev, parts_std);
        assert_eq!(key_rev, shader_set_key([vs.as_slice(), ps.as_slice(), gs]));

        let payload_rev = unsafe { owned_rev.record(key_rev, &parts_rev) }.expect("record ps_first");
        let payload_std = unsafe { owned_std.record(key_std, &parts_std) }.expect("record vs_first");
        assert_eq!(payload_rev, payload_std);
        assert_eq!(crate::hle::d3d12x::gfx_records::payload_shader_set_key(&payload_rev), Some(key_rev));
        let Some(crate::hle::d3d12x::gfx_records::Entry::GraphicsStream(rec)) =
            crate::hle::d3d12x::gfx_records::decode(&payload_rev)
        else {
            panic!("expected Entry::GraphicsStream");
        };
        assert_eq!(rec.key, key_rev);
        assert_eq!(rec.shaders, [shader_key(&vs), shader_key(&ps), 0, 0, shader_key(gs)]);
    }
}
