use super::*;
use std::sync::{Arc, LazyLock};

struct Fallback {
    device: ID3D12Device,
    create: PsoFn,
    signature: ID3D12RootSignature,
    samplers: Vec<crate::gpu::recomp::pso::StaticSampler>,
    flags: D3D12_PIPELINE_STATE_FLAGS,
    node: u32,
    record: u64,
    cs: Vec<u8>,
    split_wave64: bool,
    windows: u32,
    whole: dispatch_chain::WholeBuild<ID3D12PipelineState>,
    recipe: Option<Arc<super::super::pso_recipes::RecipeSnapshot>>,
}

static FALLBACKS: LazyLock<Mutex<HashMap<usize, Arc<Fallback>>>> = LazyLock::new(Default::default);

pub(super) fn compile_error_hr(err: &str) -> HRESULT {
    if crate::gpu::recomp::dxc::is_oom_error(err) { E_OUTOFMEMORY } else { E_INVALIDARG }
}

pub(super) unsafe fn note(pso: usize, this: *mut c_void, create: PsoFn, rs: usize,
    samplers: &[crate::gpu::recomp::pso::StaticSampler], flags: D3D12_PIPELINE_STATE_FLAGS,
    node: u32, record: u64, cs: &[u8], split_wave64: bool, windows: u32, remapped: bool) {
    if remapped && pso != 0 {
        let Some(device) = ID3D12Device::from_raw_borrowed(&this) else { return };
        let raw_rs = rs as *mut c_void;
        let Some(signature) = ID3D12RootSignature::from_raw_borrowed(&raw_rs) else { return };
        let recipe = if super::super::pso_recipes::enabled() {
            super::super::pso_recipes::current_recipe()
        } else {
            None
        };
        let old = FALLBACKS.lock().unwrap().insert(pso, Arc::new(Fallback {
            device: device.clone(), create, signature: signature.clone(), samplers: samplers.to_vec(), flags, node, record,
            cs: cs.to_vec(), split_wave64, windows,
            whole: dispatch_chain::WholeBuild::new(),
            recipe,
        }));
        drop(old);
    }
}

#[allow(dead_code)] // title-address counterpart to whole_exact
pub(in crate::hle::d3d12x) unsafe fn whole(pso: usize) -> Result<ID3D12PipelineState, String> {
    let pso = super::super::pso_async::resolve(pso);
    whole_exact(pso)
}

pub(in crate::hle::d3d12x) unsafe fn whole_exact(pso: usize) -> Result<ID3D12PipelineState, String> {
    let fb = FALLBACKS.lock().unwrap().get(&pso).cloned().ok_or("no remap fallback")?;
    fb.whole.get_or_build(std::time::Instant::now(), || {
        if super::super::pso_recipes::enabled() {
            super::super::pso_recipes::note_variant_for(
                fb.recipe.as_deref(),
                super::super::pso_recipes::VariantKind::RemapFallback,
            );
        }
        let status = Arc::new(std::sync::atomic::AtomicI32::new(E_INVALIDARG));
        let dxil_len = Arc::new(AtomicUsize::new(0));
        let (job_fb, job_status, job_len) = (fb.clone(), status.clone(), dxil_len.clone());
        let raw = super::super::pso_async::build_foreground(Box::new(move || unsafe {
            let _recipe = job_fb
                .recipe
                .as_ref()
                .map(|snap| super::super::pso_recipes::enter_active_recipe(Some(snap)));
            let dxil = match crate::gpu::recomp::pso::console_dxil_noremap(&job_fb.cs, job_fb.split_wave64, job_fb.windows) {
                Ok(dxil) => dxil,
                Err(e) => {
                    job_status.store(compile_error_hr(&e), Ordering::Release);
                    return 0
                }
            };
            job_len.store(dxil.len(), Ordering::Release);
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { NodeMask: job_fb.node, Flags: job_fb.flags, ..Default::default() };
            let mut raw = std::ptr::null_mut();
            let (hr, _, _) = compute_container(job_fb.device.as_raw(), job_fb.create, &desc,
                job_fb.signature.as_raw(), &dxil, &job_fb.samplers, job_fb.record,
                &pc_iid(Kind::PipelineState), &mut raw, ComputeBuild::Whole);
            job_status.store(hr, Ordering::Release);
            if hr >= 0 { raw as usize } else { 0 }
        }));
        if raw != 0 {
            note_live_pso(raw, NativePsoKind::SplitPiece, dxil_len.load(Ordering::Acquire));
            Ok(ID3D12PipelineState::from_raw(raw as *mut c_void))
        }
        else { Err(status.load(Ordering::Acquire)) }
    }).map_err(|hr| format!("un-remapped compute pipeline ({hr:#x})"))
}

pub(super) struct DeferredForget(#[allow(dead_code)] Option<Arc<Fallback>>);

pub(super) fn take_for_forget(pso: usize) -> DeferredForget {
    DeferredForget(FALLBACKS.lock().unwrap().remove(&pso))
}
