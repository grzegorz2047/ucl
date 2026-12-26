//! Pipelines built on other threads (`pso_async`): their stand-ins, their keys, and the builds.
use super::*;

/// Raw pointers a one-shot worker needs (the existing process-lifetime device invariant).
#[derive(Clone, Copy)]
pub(super) struct Dev(usize, PsoFn);
unsafe impl Send for Dev {}

/// A gated rebuild recipe owns a device reference independently of the title's references.
#[derive(Clone)]
struct RecipeDev(ID3D12Device, PsoFn);

/// The stand-in for a pipeline with dummy shaders (draws / computes nothing).
pub(super) unsafe fn standin_graphics(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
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
    let hr = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::StandIn, d.vs.len() + d.ps.len());
    }
    hr
}

pub(super) unsafe fn standin_compute(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let mut copy: D3D12_COMPUTE_PIPELINE_STATE_DESC = std::ptr::read(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    let cs = &dummy().cs;
    copy.CS = bytecode(cs);
    copy.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
    let hr = finish_pso(this, f, &copy as *const _ as *const c_void, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::StandIn, cs.len());
    }
    hr
}

pub(super) unsafe fn standin_stream(this: *mut c_void, f: PsoFn, desc: *const c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let Some((buf, _)) = fallback_stream(desc as *const u8) else { return E_INVALIDARG };
    let new_desc: [usize; 2] = [buf.len(), buf.as_ptr() as usize];
    let hr = finish_pso(this, f, new_desc.as_ptr() as *const c_void, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        note_live_pso(*ppv as usize, NativePsoKind::StandIn, 0);
    }
    hr
}

/// What the stand-in of `desc` shares its driver pipeline by (`pso_standin::Key`): None for a desc
/// that cannot be read. The blend, rasterizer and depth state are not in it – a stand-in draws
/// nothing.
pub(super) unsafe fn graphics_key(this: *mut c_void, desc: *const c_void) -> Option<super::super::pso_standin::Key> {
    let d = &*(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    let mut state = Vec::with_capacity(64);
    for w in [
        d.PrimitiveTopologyType.0 as u32,
        d.IBStripCutValue.0 as u32,
        d.NumRenderTargets,
        d.DSVFormat.0 as u32,
        d.SampleDesc.Count,
        d.SampleDesc.Quality,
        d.NodeMask,
        d.Flags.0 as u32,
    ]
    .into_iter()
    .chain(d.RTVFormats.iter().map(|f| f.0 as u32))
    {
        state.extend_from_slice(&w.to_le_bytes());
    }
    Some(super::super::pso_standin::Key { device: this as usize, root_signature: std::mem::transmute_copy::<_, usize>(&d.pRootSignature), kind: 0, state })
}

pub(super) unsafe fn compute_key(this: *mut c_void, desc: *const c_void) -> Option<super::super::pso_standin::Key> {
    let d = &*(desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC);
    let state = [d.NodeMask, d.Flags.0 as u32].iter().flat_map(|w| w.to_le_bytes()).collect();
    Some(super::super::pso_standin::Key { device: this as usize, root_signature: std::mem::transmute_copy::<_, usize>(&d.pRootSignature), kind: 1, state })
}

/// `graphics_key` of a pipeline stream: its subobjects with the stand-in's shaders in place of
/// the title's, but the state a stand-in does not need.
pub(super) unsafe fn stream_key(this: *mut c_void, desc: *const c_void) -> Option<super::super::pso_standin::Key> {
    let (buf, _) = fallback_stream(desc as *const u8)?;
    let (mut state, mut root_signature) = (Vec::new(), 0usize);
    for (ty, p) in stream_subobjects(&buf)? {
        match ty {
            0 => root_signature = u64::from_le_bytes(p.get(..8)?.try_into().ok()?) as usize,
            // blend, sample mask, rasterizer, depth-stencil (and its later forms), cached blob, view instancing
            8..=11 | 19 | 21 | 22 | 26..=28 => {}
            _ => {
                state.extend_from_slice(&ty.to_le_bytes());
                state.extend_from_slice(p);
            }
        }
    }
    Some(super::super::pso_standin::Key { device: this as usize, root_signature, kind: 2, state })
}

/// Hand the title `standin`'s result now and build the real pipeline with `build` on a worker.
pub(super) unsafe fn go_background(
    this: *mut c_void,
    f: PsoFn,
    desc: *const c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
    compute: bool,
    owned: OwnedDesc,
    standin: unsafe fn(*mut c_void, PsoFn, *const c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    shared_by: unsafe fn(*mut c_void, *const c_void) -> Option<super::super::pso_standin::Key>,
    build: unsafe fn(Dev, &OwnedDesc, *mut *mut c_void) -> bool,
) -> Option<HRESULT> {
    let key = if super::super::pso_standin::enabled() && !ppv.is_null() { shared_by(this, desc) } else { None };
    let mut driver = 0;
    let hr = match key {
        Some(key) => {
            let made = super::super::pso_standin::shell(key, || {
                let mut out = std::ptr::null_mut();
                let hr = standin(this, f, desc, &pc_iid(Kind::PipelineState), &mut out);
                if hr < 0 || out.is_null() { Err(hr) } else { Ok(out as usize) }
            });
            match made {
                Ok((shell, d)) => {
                    *ppv = shell;
                    driver = d;
                    S_OK
                }
                Err(hr) => hr,
            }
        }
        None => standin(this, f, desc, riid, ppv),
    };
    if hr < 0 || ppv.is_null() || (*ppv).is_null() {
        static ONCE: AtomicU64 = AtomicU64::new(0);
        if ONCE.fetch_add(1, Ordering::Relaxed) < 3 {
            crate::xlog_warn!("D3D12.X: no stand-in pipeline ({hr:#x}) – building this one in the call");
        }
        return None;
    }
    let dev = Dev(this as usize, f);
    let (key, parts) = owned.shaders_key();
    let lazy = super::super::pso_async::lazy();
    let ahead = super::super::pso_async::ahead_enabled();
    // Eagerly encode `gfx_records` only when its recipe id is needed upfront (manifest tracing,
    // exact-recipe Wine preload matching, or build-ahead that may run the build before first use).
    // Otherwise keep zero serialized bytes until first use to save RAM across tens of thousands of
    // unused lazy pipelines.
    let eager_record = lazy
        && (super::super::pso_manifest::enabled() || super::super::pso_async::has_earlier_key(key) || ahead);
    let described = if eager_record { owned.record(key, &parts) } else { None };
    let recipe_id = described.as_deref().map_or(0, super::super::gfx_records::payload_key);
    // (a compute pipeline's console program, as `translated_compute_pso` names it in the log)
    let record = match &owned {
        OwnedDesc::Compute(_, blobs, _) => blobs.first().map_or(0, |cs| crate::gpu::shader::fnv64(cs)),
        _ => 0,
    };
    let build_key = match &owned {
        OwnedDesc::Compute(desc, shaders, _) => shaders.first().map(|shader| {
            compute_build_key::ComputeBuildKey::capture(this as usize, desc, shader.clone(), wave32_only(this))
        }),
        _ => None,
    };
    // a big compute program that writes nothing but images: binds can go on without it
    let graphics = matches!(&owned, OwnedDesc::Graphics(..));
    let image_only = compute && super::super::pso_async::image_skip() && matches!(&owned, OwnedDesc::Compute(_, b, _) if b.first().is_some_and(|b| crate::gpu::effects::big_and_image_only(b)));
    // (only a lazy pipeline waits for a use that may never come)
    let owned = std::sync::Arc::new(KeptDesc::new(owned, if lazy { shader_shelf::shelf() } else { None }));
    let build_key = match owned.only_shader() {
        Some(shader) if compute => build_key.map(|k| k.with_shelved_shader(shader)),
        _ => build_key,
    };
    let weak_owned = (lazy && !eager_record && !compute).then(|| std::sync::Arc::downgrade(&owned));
    // (only a lazy pipeline is warmed: the backlog translates what it holds before the driver builds)
    let warm: Option<super::super::pso_async::Warm> = (lazy && ahead && graphics).then(|| {
        let owned = owned.clone();
        Box::new(move || {
            if let Some(d) = owned.whole() {
                unsafe { warm_graphics(dev, &d) }
            }
        }) as super::super::pso_async::Warm
    });
    if super::super::pso_async::rebuild_recipes_enabled() {
        let recipe_dev = RecipeDev(ID3D12Device::from_raw_borrowed(&this)?.clone(), f);
        let recipe = super::super::pso_async::Recipe::new(move || {
            let dev = Dev(recipe_dev.0.as_raw() as usize, recipe_dev.1);
            run_owned_build(dev, &owned, build)
        });
        super::super::pso_async::submit_recipe_keyed_with_recipe(
            *ppv as usize, compute, recipe, !lazy, if lazy { key } else { 0 }, build_key, warm, record, recipe_id,
        );
    } else {
        let job: super::super::pso_async::Job = Box::new(move || run_owned_build(dev, &owned, build));
        if lazy {
            super::super::pso_async::submit_lazy_keyed_with_recipe(
                *ppv as usize, compute, job, key, build_key, warm, record, recipe_id,
            );
        } else {
            super::super::pso_async::submit_eager_with(*ppv as usize, compute, job, key, build_key, record);
        }
    }
    if lazy {
        if let Some(entry) = described {
            super::super::pso_async::on_first_use_graphics(*ppv as usize, entry);
        } else if let Some(weak) = weak_owned {
            super::super::pso_async::on_first_use_fn(*ppv as usize, Box::new(move || {
                if let Some(owned) = weak.upgrade().and_then(|kept| kept.whole()) {
                    let parts = owned.shader_parts();
                    if let Some(entry) = unsafe { owned.record(key, &parts) } {
                        super::super::gfx_records::note(entry);
                    }
                }
            }));
        }
    }
    if driver != 0 {
        super::super::pso_async::shared(*ppv as usize, driver);
    }
    if image_only {
        super::super::pso_async::image_only(*ppv as usize);
    }
    Some(hr)
}

/// The translation and DXC compile of a graphics pipeline's console VS and PS as
/// `translated_graphics_pso_once` makes them, without the driver's compile: its later build
/// finds them in the shader caches (`pso_async::Warm`). Errors are left to that build to note.
unsafe fn warm_graphics(dev: Dev, d: &OwnedDesc) {
    use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
    let OwnedDesc::Graphics(desc, ..) = d else { return };
    let this = dev.0 as *mut c_void;
    let Some(vs) = shader_bytes(&desc.VS).filter(|v| is_console(v)) else { return };
    // (with HS / DS or a console GS it takes another path)
    if shader_bytes(&desc.HS).is_some() || shader_bytes(&desc.DS).is_some() || shader_bytes(&desc.GS).is_some_and(|g| is_console(g)) {
        return;
    }
    let split = graphics_wave32(this);
    {
        let _tr_guard = super::super::pso_async::enter_translate();
        if console_to_dxil_for(vs, Stage::Vertex, 0, split).is_err() {
            return;
        }
    }
    if let Some(ps) = shader_bytes(&desc.PS).filter(|p| is_console(p)) {
        let _tr_guard = super::super::pso_async::enter_translate();
        let _ = console_to_dxil_for(ps, Stage::Pixel, 0, split);
    }
}

fn run_owned_build(dev: Dev, kept: &Arc<KeptDesc>, build: unsafe fn(Dev, &OwnedDesc, *mut *mut c_void) -> bool) -> usize {
    // (None: a shader on the shelf could not be read back, which has been logged)
    let Some(owned) = kept.whole() else { return 0 };
    let _recipe = owned
        .recipe_snapshot()
        .map(|snap| super::super::pso_recipes::enter_active_recipe(Some(snap)));
    let mut out: *mut c_void = std::ptr::null_mut();
    if unsafe { build(dev, &owned, &mut out) } && !out.is_null() {
        out as usize
    } else {
        if super::super::pso_async::speculative_deferred() {
            let owned_retry = kept.clone();
            super::super::pso_async::stash_deferred_job(Box::new(move || {
                run_owned_build(dev, &owned_retry, build)
            }));
        }
        0
    }
}

pub(super) unsafe fn build_graphics(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    matches!(translated_graphics_pso(dev.0 as *mut c_void, dev.1, d.ptr(), &iid, out, true), Some(hr) if hr >= 0)
}

pub(super) unsafe fn build_graphics_uncacheable(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    matches!(translated_graphics_pso(dev.0 as *mut c_void, dev.1, d.ptr(), &iid, out, false), Some(hr) if hr >= 0)
}

pub(super) unsafe fn build_compute(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    matches!(translated_compute_pso(dev.0 as *mut c_void, dev.1, d.ptr(), &iid, out), Some(Ok(hr)) if hr >= 0)
}

pub(super) unsafe fn build_stream(dev: Dev, d: &OwnedDesc, out: *mut *mut c_void) -> bool {
    let iid = pc_iid(Kind::PipelineState);
    let this = dev.0 as *mut c_void;
    let hr = translated_mesh_stream(this, d.ptr(), &iid, out).or_else(|| translated_graphics_stream(this, d.ptr(), &iid, out));
    matches!(hr, Some(hr) if hr >= 0)
}
