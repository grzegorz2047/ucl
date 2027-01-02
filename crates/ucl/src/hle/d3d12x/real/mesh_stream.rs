//! Mesh pipelines from console shaders: the build from a stream, its record for the preparation, and replaying that.
use super::*;
use super::super::gfx_records::MeshPath;

/// Keep the source states the mesh translator will use again during preparation.
pub(super) unsafe fn record_mesh_stream(stream: &[u8]) -> Option<Vec<u8>> {
    let subs = stream_subobjects(stream)?;
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let mut layout = Vec::with_capacity(subs.len());
    let (mut ms, mut amplification, mut ps) = (None, None, None);
    let mut depth_bounds = false;
    let (mut seen, mut size) = (0u32, 0usize);

    fn value<T: Copy>(payload: &[u8]) -> Option<T> {
        (payload.len() == std::mem::size_of::<T>()).then(|| unsafe { std::ptr::read_unaligned(payload.as_ptr().cast()) })
    }

    for (ty, payload) in subs {
        let (_, align) = super::super::null::subobject_payload(ty)?;
        size += (align + payload.len() + 7) & !7;
        let bit = 1u32 << ty;
        if seen & bit != 0 {
            return None;
        }
        seen |= bit;
        match ty {
            0 => {} // The translator supplies its own root signature.
            19 => continue, // The title's cache blob is never an input to translation.
            24 | 25 if payload.iter().all(|&b| b == 0) => continue,
            1..=5 if payload.iter().all(|&b| b == 0) => {}
            2 => ps = Some(payload_shader(payload)?),
            24 => amplification = Some(payload_shader(payload)?),
            25 => ms = Some(payload_shader(payload)?),
            8 => desc.BlendState = value(payload)?,
            9 => desc.SampleMask = value(payload)?,
            10 => desc.RasterizerState = value(payload)?,
            11 => desc.DepthStencilState = value(payload)?,
            12 if value::<D3D12_INPUT_LAYOUT_DESC>(payload).is_some_and(|d| d.NumElements == 0 && d.pInputElementDescs.is_null()) => {}
            21 => {
                let d = value::<D3D12_DEPTH_STENCIL_DESC1>(payload)?;
                depth_bounds = d.DepthBoundsTestEnable.as_bool();
                desc.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: d.DepthEnable, DepthWriteMask: d.DepthWriteMask, DepthFunc: d.DepthFunc,
                    StencilEnable: d.StencilEnable, StencilReadMask: d.StencilReadMask, StencilWriteMask: d.StencilWriteMask,
                    FrontFace: d.FrontFace, BackFace: d.BackFace,
                };
            }
            13 => desc.IBStripCutValue = value(payload)?,
            14 => desc.PrimitiveTopologyType = value(payload)?,
            15 => {
                let rt: D3D12_RT_FORMAT_ARRAY = value(payload)?;
                if rt.NumRenderTargets > 8 {
                    return None;
                }
                desc.NumRenderTargets = rt.NumRenderTargets;
                desc.RTVFormats = rt.RTFormats;
            }
            16 => desc.DSVFormat = value(payload)?,
            17 => desc.SampleDesc = value(payload)?,
            18 => desc.NodeMask = value(payload)?,
            20 => desc.Flags = value(payload)?,
            _ => return None,
        }
        layout.push(ty);
    }
    if size != stream.len() || (ms.is_some() && amplification.is_some()) {
        return None;
    }
    let ms = ms.or(amplification)?;
    if !crate::gpu::xbox::parse(ms).is_some_and(|shader| shader.stage == "MS") {
        return None;
    }
    let shaders = [shader_key(ms), ps.map_or(0, shader_key)];
    let key = shader_set_key(std::iter::once(ms).chain(ps));
    super::super::gfx_records::encode_mesh(key, shaders, &layout, &desc, depth_bounds)
}

/// Build both recorded mesh passes on the adopted device from `prepare_device`.
///
/// # Safety
/// `device` must be the live adopted device returned from `prepare_device`.
pub(crate) unsafe fn replay_mesh_record(
    device: usize,
    record: &super::super::gfx_records::MeshRecord,
    shaders: [Option<&[u8]>; 2],
) -> Result<(), String> {
    let [Some(ms), ps] = shaders else { return Err("mesh shader missing from the job".into()) };
    if record.shaders != [shader_key(ms), ps.map_or(0, shader_key)] ||
        record.key != shader_set_key(std::iter::once(ms).chain(ps))
    {
        return Err("mesh shaders do not match the recorded keys".into());
    }

    let d = record.state();
    let mut stream = StreamOut::default();
    for &ty in &record.layout {
        let subobject = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(ty as i32);
        match ty {
            0 => stream.put(subobject, &std::ptr::null::<c_void>()),
            2 => match ps {
                Some(bytes) => stream.shader(subobject, bytes),
                None => stream.put(subobject, &D3D12_SHADER_BYTECODE::default()),
            },
            1 | 3..=5 => stream.put(subobject, &D3D12_SHADER_BYTECODE::default()),
            24 | 25 => stream.shader(subobject, ms),
            8 => stream.put(subobject, &d.BlendState),
            9 => stream.put(subobject, &d.SampleMask),
            10 => stream.put(subobject, &d.RasterizerState),
            11 => stream.put(subobject, &d.DepthStencilState),
            12 => stream.put(subobject, &D3D12_INPUT_LAYOUT_DESC::default()),
            21 => stream.put(subobject, &super::super::gfx_records::depth_stencil1(&d.DepthStencilState, record.depth_bounds)),
            13 => stream.put(subobject, &d.IBStripCutValue),
            14 => stream.put(subobject, &d.PrimitiveTopologyType),
            15 => stream.put(subobject, &D3D12_RT_FORMAT_ARRAY { RTFormats: d.RTVFormats, NumRenderTargets: d.NumRenderTargets }),
            16 => stream.put(subobject, &d.DSVFormat),
            17 => stream.put(subobject, &d.SampleDesc),
            18 => stream.put(subobject, &d.NodeMask),
            20 => stream.put(subobject, &d.Flags),
            _ => return Err(format!("unsupported mesh subobject {ty}")),
        }
    }
    let desc = [stream.0.len(), stream.0.as_ptr() as usize];
    let mut out = std::ptr::null_mut();
    // A masked recipe must not be certified by building the base pipeline.
    let hr = with_switch_fallback(|| unsafe {
        translated_mesh_stream_once(
            device as *mut c_void, desc.as_ptr().cast(), &pc_iid(Kind::PipelineState), &mut out,
            record.path,
        )
    });
    if !out.is_null() {
        forget_pso(out as usize);
    }
    super::super::pso_async::release(out as usize);
    match hr {
        Some(hr) if hr >= 0 && !out.is_null() => Ok(()),
        Some(hr) => Err(format!("mesh pipeline replay failed ({hr:#x})")),
        None => Err("mesh pipeline record could not be translated".into()),
    }
}

/// The mesh and amplification shaders of a stream, as UCL translates them: a console MS
/// container in the AS slot with no MS subobject (a retail game's minimap pipelines) is the
/// mesh shader it says it is. It used to be refused – translated, the title rendered nothing
/// from then on, which was the translated mesh shaders failing their output budget (ms_6_6),
/// not the slot. With the chunk budget fixed they translate and the title keeps rendering.
/// Returns (MS to translate, AS left): the moved shader is not an AS any more.
fn mesh_shader_slots<'a>(ms_slot: Option<&'a [u8]>, as_slot: Option<&'a [u8]>) -> (Option<&'a [u8]>, Option<&'a [u8]>) {
    use crate::gpu::recomp::pso::is_console;
    match (ms_slot, as_slot) {
        (None, Some(a)) if is_console(a) && crate::gpu::xbox::parse(a).is_some_and(|sh| sh.stage == "MS") => (Some(a), None),
        (ms, a) => (ms, a),
    }
}

/// CreatePipelineState with a console MS: Some(hr) when it was a console mesh pipeline
/// (translated, or E_INVALIDARG – console bytecode must not reach the driver).
pub(super) unsafe fn translated_mesh_stream(this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    with_switch_fallback(|| translated_mesh_stream_once(this, desc, riid, ppv, MeshPath::Base))
}

/// Copy the title's graphics state subobjects onto `out`, translating console render-target/DSV
/// formats and sanitizing integer render-target blend/logic-op flags.
pub(super) unsafe fn copy_mesh_stream_state_subobjects(
    out: &mut StreamOut,
    subs: &[(u32, &[u8])],
    drop_mode: crate::gpu::recomp::pso::TwoPassDraw,
    rt_count: u32,
    rt_formats: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 8],
) {
    for (ty, payload) in subs {
        // (UCL_TWO_PASS_NO_VIEW_INSTANCING: the title's view instancing left out, a diagnostic)
        let skip = two_pass_drops(*ty, drop_mode) || (*ty == 22 && two_pass_no_view_instancing());
        if skip {
            continue;
        }
        let (_, palign) = super::super::null::subobject_payload(*ty).unwrap_or((0, 4));
        if *ty == 8 && payload.len() >= std::mem::size_of::<D3D12_BLEND_DESC>() {
            let mut blend: D3D12_BLEND_DESC = std::ptr::read_unaligned(payload.as_ptr() as *const D3D12_BLEND_DESC);
            sanitize_integer_rt_blend(&mut blend, rt_count, rt_formats, logic_op_supported());
            out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend);
            continue;
        }
        if (*ty == 15 && payload.len() >= 32) || (*ty == 16 && payload.len() >= 4) {
            let mut p = payload.to_vec();
            for k in 0..if *ty == 15 { 8 } else { 1 } {
                let f = if *ty == 15 {
                    super::super::device_x::pc_target_format(u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap()))
                } else {
                    super::super::device_x::pc_view_format(u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap()))
                };
                p[4 * k..4 * k + 4].copy_from_slice(&f.to_le_bytes());
            }
            out.raw(*ty, &p, palign == 8);
            continue;
        }
        out.raw(*ty, payload, palign == 8);
    }
}

fn clone_two_pass(tp: &crate::gpu::recomp::pso::TwoPass) -> crate::gpu::recomp::pso::TwoPass {
    crate::gpu::recomp::pso::TwoPass {
        cs: tp.cs.clone(),
        draw: tp.draw,
        ms: tp.ms.clone(),
        record: tp.record.clone(),
        mesh_groups_per_record: tp.mesh_groups_per_record,
        samplers: tp.samplers.clone(),
    }
}

type CompactDmCacheKey = (u64, u64, bool, bool, u32, bool, u8, bool, bool, bool, bool);

#[derive(Clone)]
struct CompactDmPair {
    ms_dxil: Vec<u8>,
    ms_samplers: Vec<crate::gpu::recomp::pso::StaticSampler>,
    ps_dxil: Vec<u8>,
    ps_samplers: Vec<crate::gpu::recomp::pso::StaticSampler>,
}

enum CompactDmOutcome {
    Compiled(CompactDmPair),
    Ineligible(crate::gpu::dxil::coverage::DirectMeshRejectReason),
    Deferred,
    Failed,
}

/// Fallback-only (`UCL_DIRECT_MESH_COMPACT_LINK=1`) dense MS↔PS repacking compiler invoked ONLY
/// when standard DirectMesh rejects a pipeline with `PassthroughSplit`.
#[allow(clippy::too_many_arguments)]
fn compile_direct_mesh_compact_pair(
    ms_blob: &[u8],
    ps_blob: &[u8],
    caps: crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps,
    windows: u32,
    split_ps: bool,
    rt32_mask: u8,
    quad_sample_mask: bool,
) -> CompactDmOutcome {
    use crate::gpu::dxil::coverage::DirectMeshRejectReason;
    use crate::gpu::dxil::lower_direct_mesh::{
        assess_direct_mesh_eligibility_compact, translate_direct_mesh_with_compact_link,
        translate_pixel_with_compact_link,
    };
    use crate::gpu::recomp::Mode;

    static CACHE: OnceLock<Mutex<HashMap<CompactDmCacheKey, CompactDmPair>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key: CompactDmCacheKey = (
        crate::gpu::shader::fnv64(ms_blob),
        crate::gpu::shader::fnv64(ps_blob),
        caps.wave32_only,
        caps.graphics_wave32,
        windows,
        split_ps,
        rt32_mask,
        quad_sample_mask,
        crate::gpu::dxil::kernel::nv_user_zero_enabled(),
        crate::gpu::dxil::kernel::intel_workarounds_enabled(),
        crate::gpu::dxil::kernel::exact_rcp_enabled(),
    );
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return CompactDmOutcome::Compiled(hit);
    }

    let Some(ms_sh) = crate::gpu::xbox::parse(ms_blob) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(ms_f) = ms_sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(Mode::Mesh(ms_iface)) = crate::gpu::recomp::interface(ms_blob, &ms_sh, ms_f) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(ms_p) = ms_f.programs.first() else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(ms_code) = ms_f.data.get(ms_p.offset..ms_p.offset + ms_p.len) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };

    let Some(ps_sh) = crate::gpu::xbox::parse(ps_blob) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(ps_f) = ps_sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 5)) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(Mode::Pixel(ps_iface)) = crate::gpu::recomp::interface(ps_blob, &ps_sh, ps_f) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(ps_p) = ps_f.programs.first() else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };
    let Some(ps_code) = ps_f.data.get(ps_p.offset..ps_p.offset + ps_p.len) else {
        return CompactDmOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit);
    };

    let guest_wave64 = crate::gpu::recomp::fssm_wave64(ms_f, ms_code);
    let ps_wave64 = crate::gpu::recomp::fssm_wave64(ps_f, ps_code);
    let (elig, link) = match assess_direct_mesh_eligibility_compact(
        ms_code,
        &ms_iface,
        ps_code,
        &ps_iface,
        guest_wave64,
        caps,
    ) {
        Ok(res) => res,
        Err(reason) => return CompactDmOutcome::Ineligible(reason),
    };

    if crate::gpu::recomp::dxc::defer() {
        return CompactDmOutcome::Deferred;
    }

    let dm_windows = windows & !crate::gpu::recomp::HEAP_FLAT;
    let ms_opts = crate::gpu::dxil::kernel::KernelOptions {
        wave64: elig.exec_wave64,
        split: elig.split_wave64,
        mem_windows: dm_windows,
        sampler_base: 0,
    };
    let ms_rodata = ms_f.rodata(ms_p);
    let Ok(k_ms) = translate_direct_mesh_with_compact_link(
        ms_code,
        ms_opts,
        &ms_iface,
        &ps_iface.inputs,
        guest_wave64,
        &ms_rodata,
        link.clone(),
    ) else {
        return CompactDmOutcome::Failed;
    };

    let ps_opts = crate::gpu::dxil::kernel::KernelOptions {
        wave64: ps_wave64,
        split: ps_wave64 && split_ps,
        mem_windows: windows,
        sampler_base: 0,
    };
    let ps_rodata = ps_f.rodata(ps_p);
    let Ok(k_ps) = translate_pixel_with_compact_link(
        ps_code,
        ps_opts,
        &ps_iface,
        &ps_rodata,
        rt32_mask,
        quad_sample_mask,
        link,
    ) else {
        return CompactDmOutcome::Failed;
    };

    let pair = CompactDmPair {
        ms_dxil: k_ms.dxil,
        ms_samplers: k_ms.static_samplers,
        ps_dxil: k_ps.dxil,
        ps_samplers: k_ps.static_samplers,
    };
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() < 512 {
        guard.insert(key, pair.clone());
    }
    CompactDmOutcome::Compiled(pair)
}

/// Attempt direct 1-pass `ms_6_6` pipeline creation (`UCL_DIRECT_MESH=1`). Returns `Some(hr)`
/// when the pipeline succeeded cleanly on the driver; returns `None` (after recording telemetry)
/// so the caller seamlessly falls back to the 2-pass path.
#[allow(clippy::too_many_arguments)]
unsafe fn try_direct_mesh_stream(
    this: *mut c_void,
    ms: &[u8],
    console_ps: Option<&[u8]>,
    ps: Option<&[u8]>,
    subs: &[(u32, &[u8])],
    rt_count: u32,
    rt_formats: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 8],
    rt32: u8,
    quad_sample_mask: bool,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    use crate::gpu::dxil::coverage::{record_direct_mesh_fallback, record_direct_mesh_qualified, DirectMeshRejectReason};
    use crate::gpu::recomp::pso::{
        console_direct_mesh, direct_mesh_caps_for_device, direct_mesh_caps_from_wave_range, is_console, mem_windows,
        DirectMeshOutcome, TwoPassDraw,
    };

    let caps = ID3D12Device::from_raw_borrowed(&this)
        .map(direct_mesh_caps_for_device)
        .unwrap_or_else(|| direct_mesh_caps_from_wave_range(None));
    let windows = mem_windows();
    let dm_outcome = {
        let _tr_guard = super::super::pso_async::enter_translate();
        console_direct_mesh(ms, ps, caps, windows)
    };
    let (ms_dxil, mut samplers, ps_dxil, ps_samplers) = match dm_outcome {
        DirectMeshOutcome::Compiled(c) => {
            let (ps_dxil, ps_samplers) = match two_pass_ps_with(ps, graphics_wave32(this), rt32, quad_sample_mask) {
                Ok(pair) => pair,
                Err(_) => {
                    if !crate::gpu::recomp::dxc::cached_only_missed() {
                        record_direct_mesh_fallback(DirectMeshRejectReason::TranslateFailed);
                    }
                    return None;
                }
            };
            (c.dxil, c.samplers, ps_dxil, ps_samplers)
        }
        DirectMeshOutcome::Ineligible(DirectMeshRejectReason::PassthroughSplit)
            if crate::gpu::dxil::lower_direct_mesh::direct_mesh_compact_link_wanted()
                && ps.is_some_and(is_console) =>
        {
            let compact_outcome = {
                let _tr_guard = super::super::pso_async::enter_translate();
                compile_direct_mesh_compact_pair(
                    ms,
                    ps.unwrap(),
                    caps,
                    windows,
                    graphics_wave32(this),
                    rt32,
                    quad_sample_mask,
                )
            };
            match compact_outcome {
                CompactDmOutcome::Compiled(pair) => {
                    (pair.ms_dxil, pair.ms_samplers, Some(pair.ps_dxil), pair.ps_samplers)
                }
                CompactDmOutcome::Ineligible(reason) => {
                    record_direct_mesh_fallback(reason);
                    return None;
                }
                CompactDmOutcome::Deferred => return None,
                CompactDmOutcome::Failed => {
                    if !crate::gpu::recomp::dxc::cached_only_missed() {
                        record_direct_mesh_fallback(DirectMeshRejectReason::TranslateFailed);
                    }
                    return None;
                }
            }
        }
        DirectMeshOutcome::Ineligible(reason) => {
            record_direct_mesh_fallback(reason);
            return None;
        }
        DirectMeshOutcome::Failed(err) => {
            if !crate::gpu::recomp::dxc::cached_only_missed() && err != "DXIL not compiled yet" {
                record_direct_mesh_fallback(DirectMeshRejectReason::TranslateFailed);
            }
            return None;
        }
    };
    let ms_samplers = samplers.len();
    samplers.extend(ps_samplers);
    let _probe_root_lookup = super::super::pso_async::enter_root_lookup();
    let Some(rs) = abi_rs_for_mesh_stages(this, &samplers, ms_samplers) else {
        record_direct_mesh_fallback(DirectMeshRejectReason::DriverPsoFailed);
        return None;
    };

    drop(_probe_root_lookup);
    let mut base_out = two_pass_mesh_stream(rs, TwoPassDraw::Mesh, &ms_dxil, ps_dxil.as_deref());
    copy_mesh_stream_state_subobjects(&mut base_out, subs, TwoPassDraw::Vertices, rt_count, rt_formats);
    let static_bias = stream_static_depth_bias(subs);
    let already_dynamic = stream_subobjects(&base_out.0).is_some_and(|s| stream_has_dynamic_depth_bias(&s));
    let want_dynamic = !already_dynamic
        && super::super::device_x::stream_dynamic_depth_bias_enabled()
        && super::super::device_x::dynamic_depth_bias_supported(this);
    let (out, injected_dynamic) = if want_dynamic {
        stream_with_dynamic_depth_bias(&base_out).unwrap_or_else(|| (base_out.clone(), false))
    } else {
        (base_out.clone(), false)
    };
    let mut used_dynamic = already_dynamic || injected_dynamic;

    let origin = driver_cache::current_blob_origin();
    let scope = driver_cache_scope(this);
    let shader_bytes = out.shader_bytes();
    if super::super::pso_async::build_is_speculative_preload()
        && compile_slots::speculative_direct_mesh_deferred(shader_bytes)
    {
        let n = compile_slots::record_speculative_direct_mesh_deferral();
        if n <= 8 || n.is_power_of_two() {
            let max_bytes = compile_slots::speculative_direct_mesh_max_bytes();
            let thread = std::thread::current().name().unwrap_or("title").to_string();
            crate::xlog_info!(
                "D3D12.X: {} (#{n})",
                compile_slots::format_speculative_defer_event(
                    "direct mesh",
                    shader_bytes,
                    max_bytes,
                    &thread,
                ),
            );
        }
        super::super::pso_async::mark_speculative_deferred();
        return Some(crate::util::E_PENDING);
    }
    let disk_key = (shader_bytes != 0).then(|| scope.digest()).flatten().and_then(|scope_id| {
        two_pass_identity::direct_mesh_stream_key(&out.0, &samplers, ms_samplers, scope_id, windows)
    });
    let gkey = disk_key.map(|(hash, bytes)| (hash, bytes, rs as usize));
    let gdisk = disk_key.and_then(|(hash, bytes)| driver_cache::graphics_path_with_scope_digest(hash, bytes, scope));
    let _probe_blob_lookup = super::super::pso_async::enter_blob_lookup();
    let mut gcached = gkey.and_then(graphics_blob);
    let gfrom_disk = gcached.is_none();
    let mut gloaded = None;
    if gfrom_disk {
        gloaded = gdisk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        gcached = gloaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    drop(_probe_blob_lookup);
    let rejected_generation = gcached.clone();

    let fs: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
    let create_dm = |label, base_stream: &StreamOut, blob: Option<&[u8]>| {
        let mut cached_stream;
        let stream = if let Some(blob) = blob {
            cached_stream = StreamOut(base_stream.0.clone(), base_stream.1);
            cached_stream.put(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
                &D3D12_CACHED_PIPELINE_STATE {
                    pCachedBlob: blob.as_ptr().cast(),
                    CachedBlobSizeInBytes: blob.len(),
                },
            );
            &cached_stream
        } else {
            base_stream
        };
        let d = [stream.0.len(), stream.0.as_ptr() as usize];
        let mut raw = std::ptr::null_mut();
        let _probe_memory_probe = super::super::pso_async::enter_memory_probe();
        let mem_start = blob.is_some().then(memory_avail_mb).flatten();
        drop(_probe_memory_probe);
        let (hr, took) = driver_compile_identified_hr(label, shader_bytes, blob.is_none(), None, blob.is_some(), || {
            finish_pso(this, fs, d.as_ptr().cast(), riid, &mut raw)
        });
        if let Some(b) = blob {
            driver_cache::note_blob_build(label, None, shader_bytes, hr, took, b, mem_start, || read_pso_cached_blob(raw));
        }
        let pso = (!raw.is_null()).then(|| ID3D12PipelineState::from_raw(raw));
        (hr, pso, took)
    };
    if gcached.is_none() && gfrom_disk {
        driver_cache::note_cold_miss(origin);
    }
    let (mut hr, mut dm_pso, mut took) = create_dm("direct mesh", &out, gcached.as_deref().map(Vec::as_slice));
    let ghash = gkey.map_or(0, |(h, _, _)| h);
    let mut reused = gcached.is_some();
    if (hr < 0 || dm_pso.is_none()) && gcached.is_some() {
        drop(dm_pso.take());
        if let (Some(key), Some(expected)) = (gkey, rejected_generation.as_ref()) {
            forget_graphics_blob_if(key, expected);
        }
        if gfrom_disk {
            driver_cache::note_result(
                if hr < 0 { hr } else { crate::util::E_FAIL },
                gloaded.take(),
                origin,
                "direct-mesh",
                ghash,
                scope,
            );
        }
        (hr, dm_pso, took) = create_dm("direct mesh retry", &out, None);
        reused = false;
    }
    if (hr < 0 || dm_pso.is_none())
        && injected_dynamic
        && !(hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff())
    {
        drop(dm_pso.take());
        let (hr_retry, pso_retry, took_retry) =
            create_dm("direct mesh retry without dynamic depth bias", &base_out, None);
        if hr_retry >= 0 && pso_retry.is_some() {
            hr = hr_retry;
            dm_pso = pso_retry;
            took = took_retry;
            reused = false;
            used_dynamic = false;
        }
    }
    let Some(dm_pso) = dm_pso.filter(|_| hr >= 0) else {
        if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
            return Some(hr);
        }
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("D3D12.X: direct 1-pass mesh PSO refused by driver ({hr:#x}) – falling back to two-pass");
        }
        record_direct_mesh_fallback(DirectMeshRejectReason::DriverPsoFailed);
        return None;
    };
    if let Some(key) = gkey {
        if reused {
            if let Some(blob) = gcached.as_ref() {
                crate::shaders::warm_replay::accepted(gdisk.as_deref(), blob);
            }
            if let Some(blob) = gcached.as_ref().filter(|_| gfrom_disk) {
                GRAPHICS_BLOBS.admit_disk_hit(key, blob, GRAPHICS_BLOBS_MAX);
                driver_cache::note_result(hr, gloaded.take(), origin, "direct-mesh", ghash, scope);
            }
        } else if !injected_dynamic || used_dynamic {
            let kept = keep_driver_blob(
                &GRAPHICS_BLOBS,
                GRAPHICS_BLOBS_MAX,
                key,
                shader_bytes,
                gdisk.as_deref(),
                took,
                || read_pso_cached_blob(dm_pso.as_raw()),
            )
            .or_else(|| graphics_blob(key));
            if let (Some(path), Some(blob)) = (gdisk.as_deref(), kept) {
                crate::shaders::warm_replay::accepted(Some(path), &blob);
            }
        }
    }

    let raw = dm_pso.into_raw();
    *ppv = raw;
    note_live_pso(raw as usize, NativePsoKind::DirectMesh, shader_bytes);
    note_pso_rs(raw, rs);
    note_direct_mesh(raw as usize);
    if used_dynamic {
        super::super::device_x::note_dynamic_depth_bias_pso(raw as usize, static_bias);
    }
    super::super::dred::label(raw as usize, &[("ms", Some(ms)), ("ps", console_ps)]);
    PSO_SHADERS
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(raw as usize, (crate::gpu::shader::fnv64(ms), console_ps.map_or(0, crate::gpu::shader::fnv64)));
    record_direct_mesh_qualified();
    let n = TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    if n < 5 || n % 1000 == 0 || pso_trace() {
        crate::xlog_info!(
            "D3D12.X: direct 1-pass mesh PSO #{n} (MS {} B + PS {} B DXIL; blob reused: {reused})",
            ms_dxil.len(),
            ps_dxil.as_ref().map_or(0, Vec::len)
        );
    }
    Some(hr)
}

/// Build the `quad_sample_mask = true` variant of an already-qualified DirectMesh pipeline from
/// its owned stream description.
pub(super) unsafe fn translated_direct_mesh_quad_mask_variant(
    this: *mut c_void,
    desc: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    use crate::gpu::recomp::pso::is_console;
    if ppv.is_null() || !crate::gpu::shader::readable(desc as usize, 16) {
        return None;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let subs = stream_subobjects(std::slice::from_raw_parts(base as *const u8, size))?;
    let as_slot = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32).and_then(|s| payload_shader(s.1));
    let ms_slot = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32).and_then(|s| payload_shader(s.1));
    let (ms, as_slot) = mesh_shader_slots(ms_slot, as_slot);
    let ms = ms.filter(|m| is_console(m))?;
    if as_slot.is_some() {
        return None;
    }
    let ps = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32).and_then(|s| payload_shader(s.1));
    let (rt_count, rt_formats) = stream_rt_formats(&subs);
    let rt32 = rt32_mask_d3d12(rt_count, &rt_formats);
    *ppv = std::ptr::null_mut();
    try_direct_mesh_stream(this, ms, ps, ps, &subs, rt_count, &rt_formats, rt32, true, riid, ppv)
}

/// Ordinary mesh creation may fall back. Replaying a specialization must build that route.
fn try_direct_for(path: MeshPath, supported: bool) -> Result<bool, HRESULT> {
    match path {
        MeshPath::Base => Ok(supported),
        MeshPath::TwoPassMask => Ok(false),
        MeshPath::DirectMask if supported => Ok(true),
        MeshPath::DirectMask => Err(E_INVALIDARG),
    }
}

unsafe fn translated_mesh_stream_once(
    this: *mut c_void, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void, path: MeshPath,
) -> Option<HRESULT> {
    use crate::gpu::recomp::pso::{console_mesh, is_console};
    if !crate::gpu::shader::readable(desc as usize, 16) {
        return None;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let subs = stream_subobjects(std::slice::from_raw_parts(base as *const u8, size))?;
    let as_slot = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32).and_then(|s| payload_shader(s.1));
    let ms_slot = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32).and_then(|s| payload_shader(s.1));
    // a console MS in the AS slot with no MS subobject: moved, and translated when first
    // bound (below), not on the title's thread for each of tens of thousands
    let moved = ms_slot.is_none();
    let (ms, as_slot) = mesh_shader_slots(ms_slot, as_slot);
    let Some(ms) = ms else { return None };
    if !is_console(ms) {
        return None;
    }
    if let Some(a) = as_slot {
        if crate::gpu::recomp::direct_mesh_wanted() {
            crate::gpu::dxil::coverage::record_direct_mesh_fallback(
                crate::gpu::dxil::coverage::DirectMeshRejectReason::AmplificationStage,
            );
        }
        let types: Vec<u32> = subs.iter().map(|s| s.0).collect();
        note_translation_error(format!(
            "mesh pipeline with AS {:016x} (MS {:016x}) – not supported yet; subobjects {types:?}",
            crate::gpu::shader::fnv64(a),
            crate::gpu::shader::fnv64(ms)
        ));
        return Some(E_INVALIDARG);
    }
    // made when first bound (`pso_async::lazy`): not even translated now. A moved MS too: the
    // title creates tens of thousands of these during boot and uses few; translating each on
    // the calling thread delayed the intro by seconds (NVIDIA) or past a minute (AMD wave64,
    // the split path). The attempt defers, `go_background` hands the title a stand-in and the
    // worker (or the bind) runs this path again outside cached-only.
    if super::super::pso_async::lazy() && crate::gpu::recomp::dxc::defer() {
        return None;
    }
    if moved {
        let n = AS_SLOT_MS.fetch_add(1, Ordering::Relaxed);
        if n < 5 || n % 1000 == 0 {
            crate::xlog_info!("D3D12.X: mesh pipeline with its MS {:016x} in the AS slot – translated as MS (#{})", crate::gpu::shader::fnv64(ms), n + 1);
        }
    }
    let ps = subs.iter().find(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32).and_then(|s| payload_shader(s.1));
    let console_ps = ps;
    let quad_sample_mask = path != MeshPath::Base;
    if quad_sample_mask && (!console_ps.is_some_and(is_console) || two_pass_trivial_ps()) {
        return Some(E_INVALIDARG);
    }
    let (rt_count, rt_formats) = stream_rt_formats(&subs);
    let rt32 = rt32_mask_d3d12(rt_count, &rt_formats);
    if let Some(p) = console_ps.filter(|p| is_console(p)) {
        super::gfx_export_audit::audit_console_ps(p, rt_count, &rt_formats);
    }
    let direct = crate::gpu::recomp::direct_mesh_wanted()
        && two_pass_draw(this) == crate::gpu::recomp::pso::TwoPassDraw::Mesh
        && !two_pass_trivial_ps();
    let try_direct = match try_direct_for(path, direct) {
        Ok(try_direct) => try_direct,
        Err(hr) => return Some(hr),
    };
    if try_direct {
        if ppv.is_null() {
            return Some(E_INVALIDARG);
        }
        *ppv = std::ptr::null_mut();
        if let Some(hr) = try_direct_mesh_stream(this, ms, console_ps, ps, &subs, rt_count, &rt_formats, rt32, quad_sample_mask, riid, ppv) {
            if !quad_sample_mask && hr >= 0 && !(*ppv).is_null() && console_ps.is_some_and(is_console) {
                if let Some(owned) = own_stream(desc) {
                    quad_mask_variant::note_direct_mesh(*ppv as usize, this, owned);
                }
            }
            return Some(hr);
        }
        if path == MeshPath::DirectMask || crate::gpu::recomp::dxc::cached_only_missed() {
            return None;
        }
    }
    let ms_tp = {
        let _tr_guard = super::super::pso_async::enter_translate();
        console_mesh(ms, ps, wave32_only(this), two_pass_draw(this))
    };
    let (tp, (ps, ps_samplers)) = match (ms_tp, two_pass_ps_with(ps, graphics_wave32(this), rt32, quad_sample_mask)) {
        (Ok(tp), Ok(ps)) => (tp, ps),
        (Err(e), _) => {
            note_translation_error(format!("MS: {e}"));
            return Some(E_INVALIDARG);
        }
        (_, Err(e)) => {
            note_translation_error(e);
            return Some(E_INVALIDARG);
        }
    };
    let Some(rs) = abi_rs_for(this, &ps_samplers) else { return Some(E_INVALIDARG) };
    let ps = match ps {
        Some(_) if two_pass_trivial_ps() => match trivial_ps_bytecode() {
            Ok(dxil) => Some(dxil),
            Err(e) => {
                note_translation_error(format!("trivial PS: {e}"));
                return Some(E_INVALIDARG);
            }
        },
        ps => ps,
    };
    // the title's state (blend, rasteriser, depth, formats …) with UCL's RS and shaders
    let mut base_out = two_pass_mesh_stream(rs, tp.draw, &tp.ms, ps.as_deref());
    note_two_pass_view_instancing(&subs, &tp.record);
    copy_mesh_stream_state_subobjects(&mut base_out, &subs, tp.draw, rt_count, &rt_formats);
    let static_bias = stream_static_depth_bias(&subs);
    let already_dynamic = stream_subobjects(&base_out.0).is_some_and(|s| stream_has_dynamic_depth_bias(&s));
    let want_dynamic = !already_dynamic
        && super::super::device_x::stream_dynamic_depth_bias_enabled()
        && super::super::device_x::dynamic_depth_bias_supported(this);
    let (out, injected_dynamic) = if want_dynamic {
        stream_with_dynamic_depth_bias(&base_out).unwrap_or_else(|| (base_out.clone(), false))
    } else {
        (base_out.clone(), false)
    };
    let mut used_dynamic = already_dynamic || injected_dynamic;
    let node_mask = stream_node_mask(&subs);
    let views = view_instance_count(&subs);
    let tp_draw = tp.draw;
    let qm_ms_dxil = (!quad_sample_mask && !two_pass_trivial_ps() && console_ps.is_some_and(is_console))
        .then(|| intern_shader_blob(&tp.ms));
    let tp_retry = injected_dynamic.then(|| clone_two_pass(&tp));
    let mut hr = finish_two_pass(this, &out, tp, rs, &ps_samplers, node_mask, "MS", riid, ppv);
    if hr < 0
        && injected_dynamic
        && !(hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff())
    {
        if let Some(tp_fallback) = tp_retry {
            let mut retry_out = two_pass_mesh_stream(rs, tp_fallback.draw, &tp_fallback.ms, ps.as_deref());
            copy_mesh_stream_state_subobjects(&mut retry_out, &subs, tp_fallback.draw, rt_count, &rt_formats);
            let hr_retry = finish_two_pass(this, &retry_out, tp_fallback, rs, &ps_samplers, node_mask, "MS", riid, ppv);
            if hr_retry >= 0 {
                hr = hr_retry;
                used_dynamic = false;
            }
        }
    }
    if hr >= 0 {
        if used_dynamic && !ppv.is_null() && !(*ppv).is_null() {
            super::super::device_x::note_dynamic_depth_bias_pso(*ppv as usize, static_bias);
        }
        if let (Some(ms_dxil), Some(cp)) = (qm_ms_dxil, console_ps.filter(|p| is_console(p))) {
            if !(*ppv).is_null() {
                if let Some(owned) = own_stream(desc) {
                    quad_mask_variant::note_two_pass_mesh(
                        *ppv as usize,
                        this,
                        owned,
                        ms_dxil,
                        intern_shader_blob(cp),
                        tp_draw,
                        graphics_wave32(this),
                        rt32,
                        "MS",
                    );
                }
            }
        }
        super::super::dred::label(*ppv as usize, &[("ms", Some(ms)), ("ps", console_ps)]);
        name_two_pass_compute(*ppv as usize);
        // (always: a hang report names a two-pass draw's shaders, and there are few of these)
        PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (crate::gpu::shader::fnv64(ms), console_ps.map_or(0, crate::gpu::shader::fnv64)));
        TWO_PASS_VIEWS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, views);
    }
    Some(hr)
}

/// A console MS container in the stream's AS subobject and no MS subobject (`mesh_shader_slots`).
pub(super) unsafe fn console_ms_in_as_slot(subs: &[(u32, &[u8])]) -> bool {
    let shader = |ty: i32| subs.iter().find(|s| s.0 == ty as u32).and_then(|s| payload_shader(s.1));
    shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0).is_none()
        && shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0).is_some_and(|a| crate::gpu::recomp::pso::is_console(a) && crate::gpu::xbox::parse(a).is_some_and(|sh| sh.stage == "MS"))
}

/// `UCL_DUMP_TARGETS`: a pipeline stream with a console mesh shader (`translated_mesh_stream`)
/// is noted with its MS and PS, render target 0's blend and the formats, as a graphics desc is
/// (`note_pipeline_for_dump`): without it a dumped target drawn by mesh pipelines lists them as
/// "not known" and their pixel shaders are not written.
pub(super) unsafe fn note_mesh_stream_for_dump(desc: *const c_void, ppv: *mut *mut c_void, hr: HRESULT) {
    if !super::super::targets::enabled() || hr < 0 || ppv.is_null() || (*ppv).is_null() || !crate::gpu::shader::readable(desc as usize, 16) {
        return;
    }
    let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
    if !crate::gpu::shader::readable(base, size) {
        return;
    }
    let subs = known_subobjects(std::slice::from_raw_parts(base as *const u8, size));
    if let Some(m) = mesh_stream_for_dump(&subs) {
        super::super::targets::note_pipeline(*ppv as usize, &m.stages, &m.blend, &m.formats, false);
    }
}

/// What `note_mesh_stream_for_dump` notes of a stream's subobjects: its MS (also from the AS
/// slot, `mesh_shader_slots`) and PS if the MS is a console one, render target 0's blend and
/// the render target formats.
struct MeshStreamForDump<'a> {
    stages: Vec<(&'static str, &'a [u8])>,
    blend: D3D12_RENDER_TARGET_BLEND_DESC,
    formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>,
}

unsafe fn mesh_stream_for_dump<'a>(subs: &[(u32, &'a [u8])]) -> Option<MeshStreamForDump<'a>> {
    let shader = |ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE| subs.iter().find(|s| s.0 == ty.0 as u32).and_then(|s| payload_shader(s.1));
    let (ms, _) = mesh_shader_slots(shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS), shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS));
    let ms = ms.filter(|ms| crate::gpu::recomp::pso::is_console(ms))?;
    let mut stages = vec![("ms", ms)];
    if let Some(ps) = shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS) {
        stages.push(("ps", ps));
    }
    let payload = |ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE| subs.iter().find(|s| s.0 == ty.0 as u32).map(|s| s.1);
    let blend = payload(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND)
        .filter(|p| p.len() >= std::mem::size_of::<D3D12_BLEND_DESC>())
        .map(|p| std::ptr::read_unaligned(p.as_ptr() as *const D3D12_BLEND_DESC).RenderTarget[0])
        .unwrap_or_default();
    let formats = payload(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS)
        .filter(|p| p.len() >= std::mem::size_of::<D3D12_RT_FORMAT_ARRAY>())
        .map(|p| {
            let rt = std::ptr::read_unaligned(p.as_ptr() as *const D3D12_RT_FORMAT_ARRAY);
            rt.RTFormats[..rt.NumRenderTargets.min(8) as usize].to_vec()
        })
        .unwrap_or_default();
    Some(MeshStreamForDump { stages, blend, formats })
}

#[cfg(test)]
mod slot_tests;
