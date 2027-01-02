//! On-demand `quad_sample_mask = true` PSO specialization (`#2176` P1 Early-Z gate).
//!
//! By default every translated graphics, graphics-stream, direct-mesh, and two-pass pipeline is
//! compiled with `quad_sample_mask = false`, emitting zero `@dx.op.discard` and zero
//! `io[122..=123]` loads so opaque full-mask draws (`#142 SetQuadSampleMaskX == u64::MAX`,
//! `quad_sample_mask_inv == 0`) preserve 100% hardware Early-Z.
//!
//! When a draw executes with a non-full `#142` quad sample mask (`quad_sample_mask_inv != 0`),
//! UCL lazily builds and caches the `quad_sample_mask = true` variant for that base pipeline on
//! `ucl-pso` (`pso_async::build_foreground`) via `WholeBuild` (coalescing concurrent callers and
//! handling transient OOM retry backoff cleanly). Subsequent draws hit `OnceLock` in O(1).
//! When the base pipeline is released (`forget_pso_deferred`), the variant is retired safely via
//! `late_release::hold_pipeline`.

use super::*;
use crate::gpu::recomp::pso::TwoPassDraw;
use std::sync::Arc;

struct QuadMaskBuilt {
    pso_raw: usize,
    rs_raw: usize,
    owned_pipeline: bool,
}

impl Drop for QuadMaskBuilt {
    fn drop(&mut self) {
        if self.owned_pipeline && self.pso_raw != 0 {
            super::super::late_release::hold_pipeline(self.pso_raw);
        }
    }
}

/// Plain value snapshot of a GS graphics pipeline's fixed state (no external pointers).
pub(super) struct GsFixedState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth_stencil: D3D12_DEPTH_STENCIL_DESC,
    num_rts: u32,
    rt_formats: [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 8],
    dsv_format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    sample_desc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC,
    node_mask: u32,
    flags: D3D12_PIPELINE_STATE_FLAGS,
}

impl GsFixedState {
    fn from_desc(d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Self {
        Self {
            blend: d.BlendState,
            sample_mask: d.SampleMask,
            rasterizer: d.RasterizerState,
            depth_stencil: d.DepthStencilState,
            num_rts: d.NumRenderTargets,
            rt_formats: d.RTVFormats,
            dsv_format: d.DSVFormat,
            sample_desc: d.SampleDesc,
            node_mask: d.NodeMask,
            flags: d.Flags,
        }
    }
}

enum Recipe {
    Graphics {
        device: ID3D12Device,
        create: PsoFn,
        owned: OwnedDesc,
        cacheable: bool,
        depth_bounds: bool,
    },
    GraphicsStream {
        device: ID3D12Device,
        owned: OwnedDesc,
    },
    DirectMesh {
        device: ID3D12Device,
        owned: OwnedDesc,
    },
    TwoPassMesh {
        device: ID3D12Device,
        owned: OwnedDesc,
        ms_dxil: Arc<[u8]>,
        console_ps: Arc<[u8]>,
        draw: TwoPassDraw,
        split_wave64: bool,
        rt32_mask: u8,
        kind: &'static str,
    },
    TwoPassGs {
        device: ID3D12Device,
        state: Box<GsFixedState>,
        ms_dxil: Arc<[u8]>,
        console_ps: Arc<[u8]>,
        draw: TwoPassDraw,
        split_wave64: bool,
        rt32_mask: u8,
    },
    #[cfg(test)]
    TestFixed {
        variant_pso: usize,
        variant_rs: usize,
    },
}

unsafe impl Send for Recipe {}
unsafe impl Sync for Recipe {}

struct QuadMaskEntry {
    recipe: Recipe,
    recipe_snap: Option<Arc<super::super::pso_recipes::RecipeSnapshot>>,
    built: dispatch_chain::WholeBuild<Arc<QuadMaskBuilt>>,
}

static VARIANTS: Sharded<Arc<QuadMaskEntry>> = Sharded::new();

pub(super) struct DeferredForget(#[allow(dead_code)] Option<Arc<QuadMaskEntry>>);

pub(super) fn take_for_forget(pso: usize) -> DeferredForget {
    DeferredForget(if pso != 0 { VARIANTS.remove(pso) } else { None })
}

fn insert_recipe(base_pso: usize, recipe: Recipe) {
    if base_pso == 0 {
        return;
    }
    let recipe_snap = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::current_recipe().or_else(|| match &recipe {
            Recipe::Graphics { owned, .. }
            | Recipe::GraphicsStream { owned, .. }
            | Recipe::DirectMesh { owned, .. }
            | Recipe::TwoPassMesh { owned, .. } => owned.recipe_snapshot().cloned(),
            _ => None,
        })
    } else {
        None
    };
    let old = VARIANTS.insert(
        base_pso,
        Arc::new(QuadMaskEntry {
            recipe,
            recipe_snap,
            built: dispatch_chain::WholeBuild::new(),
        }),
    );
    drop(old);
}

pub(super) unsafe fn note_graphics(
    base_pso: usize,
    this: *mut c_void,
    create: PsoFn,
    owned: OwnedDesc,
    cacheable: bool,
    depth_bounds: bool,
) {
    let Some(device) = ID3D12Device::from_raw_borrowed(&this) else { return };
    insert_recipe(
        base_pso,
        Recipe::Graphics {
            device: device.clone(),
            create,
            owned,
            cacheable,
            depth_bounds,
        },
    );
}

pub(super) unsafe fn note_graphics_stream(base_pso: usize, this: *mut c_void, owned: OwnedDesc) {
    let Some(device) = ID3D12Device::from_raw_borrowed(&this) else { return };
    insert_recipe(base_pso, Recipe::GraphicsStream { device: device.clone(), owned });
}

pub(super) unsafe fn note_direct_mesh(base_pso: usize, this: *mut c_void, owned: OwnedDesc) {
    let Some(device) = ID3D12Device::from_raw_borrowed(&this) else { return };
    insert_recipe(base_pso, Recipe::DirectMesh { device: device.clone(), owned });
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn note_two_pass_mesh(
    base_pso: usize,
    this: *mut c_void,
    owned: OwnedDesc,
    ms_dxil: Arc<[u8]>,
    console_ps: Arc<[u8]>,
    draw: TwoPassDraw,
    split_wave64: bool,
    rt32_mask: u8,
    kind: &'static str,
) {
    let Some(device) = ID3D12Device::from_raw_borrowed(&this) else { return };
    insert_recipe(
        base_pso,
        Recipe::TwoPassMesh {
            device: device.clone(),
            owned,
            ms_dxil,
            console_ps,
            draw,
            split_wave64,
            rt32_mask,
            kind,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn note_two_pass_gs(
    base_pso: usize,
    this: *mut c_void,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ms_dxil: Arc<[u8]>,
    console_ps: Arc<[u8]>,
    draw: TwoPassDraw,
    split_wave64: bool,
    rt32_mask: u8,
) {
    let Some(device) = ID3D12Device::from_raw_borrowed(&this) else { return };
    insert_recipe(
        base_pso,
        Recipe::TwoPassGs {
            device: device.clone(),
            state: Box::new(GsFixedState::from_desc(d)),
            ms_dxil,
            console_ps,
            draw,
            split_wave64,
            rt32_mask,
        },
    );
}

/// Record only variants the title actually requested and the driver accepted.
/// The owned stream keeps the shader pointers valid until it has been serialized.
fn note_masked_mesh(recipe: &Recipe) {
    static RECORD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(||
        std::env::var("UCL_RECORD_QUAD_MASK").is_ok_and(|v| v.trim() == "1"));
    if !*RECORD || crate::state::boot().is_none() { return; }
    use super::super::{gfx_records::{self, MeshPath}, pso_manifest};
    let (owned, path) = match recipe {
        Recipe::DirectMesh { owned, .. } => (owned, MeshPath::DirectMask),
        Recipe::TwoPassMesh { owned, .. } => (owned, MeshPath::TwoPassMask),
        _ => return,
    };
    let OwnedDesc::Stream(_, stream, ..) = owned else { return };
    if let Some(payload) = unsafe { record_mesh_stream(stream) }.and_then(|p| gfx_records::masked_mesh(p, path)) {
        // Publish once, after a successful cold build and before this draw resumes.
        // A failed attempt must not add an unbuildable recipe to the startup prefix.
        if let Some(event) = gfx_records::masked_use(&payload) {
            pso_manifest::note(event);
        }
        gfx_records::note(payload);
    }
}

unsafe fn build_variant(entry: &Arc<QuadMaskEntry>) -> Result<Arc<QuadMaskBuilt>, HRESULT> {
    #[cfg(test)]
    if let Recipe::TestFixed { variant_pso, variant_rs } = entry.recipe {
        return Ok(Arc::new(QuadMaskBuilt {
            pso_raw: variant_pso,
            rs_raw: variant_rs,
            owned_pipeline: false,
        }));
    }

    if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::note_variant_for(
            entry.recipe_snap.as_deref(),
            super::super::pso_recipes::VariantKind::QuadSampleMask,
        );
    }
    let build_t0 = std::time::Instant::now();
    let status = Arc::new(std::sync::atomic::AtomicI32::new(E_INVALIDARG));
    let rs_out = Arc::new(AtomicUsize::new(0));
    let (job_entry, job_status, job_rs) = (entry.clone(), status.clone(), rs_out.clone());
    let raw = super::super::pso_async::build_foreground(Box::new(move || unsafe {
        let _recipe = job_entry
            .recipe_snap
            .as_ref()
            .map(|snap| super::super::pso_recipes::enter_active_recipe(Some(snap)));
        let iid = pc_iid(Kind::PipelineState);
        match &job_entry.recipe {
            Recipe::Graphics { device, create, owned, cacheable, depth_bounds } => {
                let mut raw = std::ptr::null_mut();
                match translated_graphics_pso_once_with(
                    device.as_raw(),
                    *create,
                    owned.ptr(),
                    &iid,
                    &mut raw,
                    *cacheable,
                    *depth_bounds,
                    true,
                ) {
                    Some(hr) if hr >= 0 && !raw.is_null() => {
                        job_status.store(hr, Ordering::Release);
                        job_rs.store(pso_root_signature_exact(raw as usize).unwrap_or(0), Ordering::Release);
                        raw as usize
                    }
                    Some(hr) => {
                        job_status.store(hr, Ordering::Release);
                        0
                    }
                    None => 0,
                }
            }
            Recipe::GraphicsStream { device, owned } => {
                let mut raw = std::ptr::null_mut();
                match translated_graphics_stream_once_with(device.as_raw(), owned.ptr(), &iid, &mut raw, true) {
                    Some(hr) if hr >= 0 && !raw.is_null() => {
                        job_status.store(hr, Ordering::Release);
                        job_rs.store(pso_root_signature_exact(raw as usize).unwrap_or(0), Ordering::Release);
                        raw as usize
                    }
                    Some(hr) => {
                        job_status.store(hr, Ordering::Release);
                        0
                    }
                    None => 0,
                }
            }
            Recipe::DirectMesh { device, owned } => {
                let mut raw = std::ptr::null_mut();
                match translated_direct_mesh_quad_mask_variant(device.as_raw(), owned.ptr(), &iid, &mut raw) {
                    Some(hr) if hr >= 0 && !raw.is_null() => {
                        job_status.store(hr, Ordering::Release);
                        job_rs.store(pso_root_signature_exact(raw as usize).unwrap_or(0), Ordering::Release);
                        raw as usize
                    }
                    Some(hr) => {
                        job_status.store(hr, Ordering::Release);
                        0
                    }
                    None => 0,
                }
            }
            Recipe::TwoPassMesh { device, owned, ms_dxil, console_ps, draw, split_wave64, rt32_mask, kind } => {
                let ps_c = match crate::gpu::recomp::pso::console_ps_to_dxil_with(
                    console_ps,
                    0,
                    *split_wave64,
                    *rt32_mask,
                    true,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        job_status.store(remap_fallback::compile_error_hr(&e), Ordering::Release);
                        return 0;
                    }
                };
                let Some(mesh_rs) = abi_rs_for(device.as_raw(), &ps_c.samplers) else {
                    job_status.store(E_INVALIDARG, Ordering::Release);
                    return 0;
                };
                let desc = owned.ptr();
                let (size, base) = (*(desc as *const usize), *((desc as usize + 8) as *const usize));
                let Some(subs) = stream_subobjects(std::slice::from_raw_parts(base as *const u8, size)) else {
                    job_status.store(E_INVALIDARG, Ordering::Release);
                    return 0;
                };
                let (rt_count, rt_formats) = stream_rt_formats(&subs);
                let mut base_out = two_pass_mesh_stream(mesh_rs, *draw, ms_dxil, Some(&ps_c.dxil));
                copy_mesh_stream_state_subobjects(&mut base_out, &subs, *draw, rt_count, &rt_formats);
                let static_bias = stream_static_depth_bias(&subs);
                let already_dynamic = stream_subobjects(&base_out.0).is_some_and(|s| stream_has_dynamic_depth_bias(&s));
                let want_dynamic = !already_dynamic
                    && super::super::device_x::stream_dynamic_depth_bias_enabled()
                    && super::super::device_x::dynamic_depth_bias_supported(device.as_raw());
                let (out, injected_dynamic) = if want_dynamic {
                    stream_with_dynamic_depth_bias(&base_out).unwrap_or_else(|| (base_out.clone(), false))
                } else {
                    (base_out.clone(), false)
                };
                let mut used_dynamic = already_dynamic || injected_dynamic;
                let mut noop_cold = || {};
                let mut created = create_two_pass_mesh_pso(
                    device.as_raw(),
                    &out,
                    mesh_rs,
                    &ps_c.samplers,
                    kind,
                    &iid,
                    &mut noop_cold,
                );
                let retry = matches!(
                    &created,
                    Err(hr) if injected_dynamic
                        && !(*hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff())
                );
                if retry {
                    if let Ok(fallback) = create_two_pass_mesh_pso(
                        device.as_raw(),
                        &base_out,
                        mesh_rs,
                        &ps_c.samplers,
                        kind,
                        &iid,
                        &mut noop_cold,
                    ) {
                        created = Ok(fallback);
                        used_dynamic = false;
                    }
                }
                match created {
                    Ok((mesh_pso, _)) => {
                        let raw = mesh_pso.into_raw();
                        note_live_pso(raw as usize, NativePsoKind::TwoPassMesh, out.shader_bytes());
                        note_pso_rs(raw, mesh_rs);
                        if used_dynamic {
                            super::super::device_x::note_dynamic_depth_bias_pso(raw as usize, static_bias);
                        }
                        job_status.store(S_OK, Ordering::Release);
                        job_rs.store(mesh_rs as usize, Ordering::Release);
                        raw as usize
                    }
                    Err(hr) => {
                        job_status.store(hr, Ordering::Release);
                        0
                    }
                }
            }
            Recipe::TwoPassGs { device, state, ms_dxil, console_ps, draw, split_wave64, rt32_mask } => {
                let ps_c = match crate::gpu::recomp::pso::console_ps_to_dxil_with(
                    console_ps,
                    0,
                    *split_wave64,
                    *rt32_mask,
                    true,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        job_status.store(remap_fallback::compile_error_hr(&e), Ordering::Release);
                        return 0;
                    }
                };
                let Some(mesh_rs) = abi_rs_for(device.as_raw(), &ps_c.samplers) else {
                    job_status.store(E_INVALIDARG, Ordering::Release);
                    return 0;
                };
                let mut base_out = two_pass_mesh_stream(mesh_rs, *draw, ms_dxil, Some(&ps_c.dxil));
                let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: state.num_rts, RTFormats: state.rt_formats };
                for f in rt.RTFormats.iter_mut() {
                    *f = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(
                        super::super::device_x::pc_target_format(f.0 as u32) as i32,
                    );
                }
                let dsv = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(
                    super::super::device_x::pc_view_format(state.dsv_format.0 as u32) as i32,
                );
                let mut blend = state.blend;
                sanitize_integer_rt_blend(&mut blend, rt.NumRenderTargets, &rt.RTFormats, logic_op_supported());
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &state.sample_mask);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &state.rasterizer);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, &state.depth_stencil);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &dsv);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, &state.sample_desc);
                base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, &state.node_mask);
                if state.flags.0 != 0 {
                    base_out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, &state.flags);
                }
                let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
                let static_bias = super::super::device_x::DepthBias::new(
                    state.rasterizer.DepthBias as f32,
                    clean(state.rasterizer.DepthBiasClamp),
                    clean(state.rasterizer.SlopeScaledDepthBias),
                );
                let already_dynamic = stream_subobjects(&base_out.0).is_some_and(|s| stream_has_dynamic_depth_bias(&s));
                let want_dynamic = !already_dynamic
                    && super::super::device_x::stream_dynamic_depth_bias_enabled()
                    && super::super::device_x::dynamic_depth_bias_supported(device.as_raw());
                let (out, injected_dynamic) = if want_dynamic {
                    stream_with_dynamic_depth_bias(&base_out).unwrap_or_else(|| (base_out.clone(), false))
                } else {
                    (base_out.clone(), false)
                };
                let mut used_dynamic = already_dynamic || injected_dynamic;
                let mut noop_cold = || {};
                let mut created = create_two_pass_mesh_pso(
                    device.as_raw(),
                    &out,
                    mesh_rs,
                    &ps_c.samplers,
                    "GS",
                    &iid,
                    &mut noop_cold,
                );
                let retry = matches!(
                    &created,
                    Err(hr) if injected_dynamic
                        && !(*hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff())
                );
                if retry {
                    if let Ok(fallback) = create_two_pass_mesh_pso(
                        device.as_raw(),
                        &base_out,
                        mesh_rs,
                        &ps_c.samplers,
                        "GS",
                        &iid,
                        &mut noop_cold,
                    ) {
                        created = Ok(fallback);
                        used_dynamic = false;
                    }
                }
                match created {
                    Ok((mesh_pso, _)) => {
                        let raw = mesh_pso.into_raw();
                        note_live_pso(raw as usize, NativePsoKind::TwoPassMesh, out.shader_bytes());
                        note_pso_rs(raw, mesh_rs);
                        if used_dynamic {
                            super::super::device_x::note_dynamic_depth_bias_pso(raw as usize, static_bias);
                        }
                        job_status.store(S_OK, Ordering::Release);
                        job_rs.store(mesh_rs as usize, Ordering::Release);
                        raw as usize
                    }
                    Err(hr) => {
                        job_status.store(hr, Ordering::Release);
                        0
                    }
                }
            }
            #[cfg(test)]
            Recipe::TestFixed { .. } => unreachable!(),
        }
    }));
    if raw != 0 {
        static BUILT_COUNT: AtomicU64 = AtomicU64::new(0);
        static BUILT_US: AtomicU64 = AtomicU64::new(0);
        let dt_us = build_t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
        note_masked_mesh(&entry.recipe);
        let tot_us = BUILT_US.fetch_add(dt_us, Ordering::Relaxed) + dt_us;
        let n = BUILT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: compiled quad-sample-mask PS PSO variant #{n} ({raw:#x}, {:.1} ms, total {:.1} ms)",
                dt_us as f64 / 1000.0,
                tot_us as f64 / 1000.0,
            );
        }
        Ok(Arc::new(QuadMaskBuilt {
            pso_raw: raw,
            rs_raw: rs_out.load(Ordering::Acquire),
            owned_pipeline: true,
        }))
    } else {
        Err(status.load(Ordering::Acquire))
    }
}

fn get_or_build(base_pso: usize) -> Option<Arc<QuadMaskBuilt>> {
    if base_pso == 0 {
        return None;
    }
    let entry = VARIANTS.get(base_pso)?;
    match entry.built.get_or_build(std::time::Instant::now(), || unsafe { build_variant(&entry) }) {
        Ok(built) => Some(built),
        Err(hr) => {
            static WARN_COUNT: AtomicU64 = AtomicU64::new(0);
            let n = WARN_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::xlog_warn!(
                    "D3D12.X: quad-sample-mask PS PSO variant build failed for {base_pso:#x} ({hr:#x}; #{n}) – using base PSO"
                );
            }
            None
        }
    }
}

/// Resolve a graphics / graphics-stream / direct-mesh PSO to its `quad_sample_mask = true`
/// variant when registered, falling back cleanly to `base_pso` (e.g. depth-only or PC PSO).
pub(in crate::hle::d3d12x) fn resolve_graphics_or_base(base_pso: usize) -> usize {
    get_or_build(base_pso).map_or(base_pso, |b| b.pso_raw)
}

/// Resolve a two-pass Pass-2 `(mesh_pso, mesh_rs)` pair to its `quad_sample_mask = true` variant
/// when registered, falling back cleanly to `(base_mesh_pso, base_mesh_rs)`.
pub(in crate::hle::d3d12x) fn resolve_two_pass_or_base(
    base_mesh_pso: usize,
    base_mesh_rs: usize,
) -> (usize, usize) {
    match get_or_build(base_mesh_pso) {
        Some(b) => (b.pso_raw, if b.rs_raw != 0 { b.rs_raw } else { base_mesh_rs }),
        None => (base_mesh_pso, base_mesh_rs),
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_test_variant(
    base_pso: usize,
    variant_pso: usize,
    variant_rs: usize,
) {
    insert_recipe(base_pso, Recipe::TestFixed { variant_pso, variant_rs });
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn forget_test_variant(base_pso: usize) {
    drop(take_for_forget(base_pso));
}

#[cfg(test)]
#[test]
fn quad_mask_variant_resolves_registered_variants_and_falls_back_cleanly() {
    let base_gfx = 0x7E57_A100usize;
    let var_gfx = 0x7E57_A101usize;
    let base_tp = 0x7E57_A200usize;
    let var_tp = 0x7E57_A201usize;
    let base_rs = 0x7E57_A300usize;
    let var_rs = 0x7E57_A301usize;

    // Unregistered (depth-only / PC) PSOs pass through unchanged.
    assert_eq!(resolve_graphics_or_base(base_gfx), base_gfx);
    assert_eq!(resolve_two_pass_or_base(base_tp, base_rs), (base_tp, base_rs));

    register_test_variant(base_gfx, var_gfx, var_rs);
    register_test_variant(base_tp, var_tp, var_rs);

    assert_eq!(resolve_graphics_or_base(base_gfx), var_gfx);
    assert_eq!(resolve_graphics_or_base(base_gfx), var_gfx, "cached O(1) lookup");
    assert_eq!(resolve_two_pass_or_base(base_tp, base_rs), (var_tp, var_rs));

    // Forgetting base removes the variant recipe cleanly.
    forget_pso(base_gfx);
    forget_pso(base_tp);
    assert_eq!(resolve_graphics_or_base(base_gfx), base_gfx);
    assert_eq!(resolve_two_pass_or_base(base_tp, base_rs), (base_tp, base_rs));
}
