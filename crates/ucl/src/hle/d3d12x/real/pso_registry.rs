//! What UCL keeps of each pipeline by its address: what it runs, its root signature, and forgetting it.
use super::*;

/// A pipeline state is gone: drop what UCL keeps by its address (a later pipeline may get the
/// same address and must not inherit its root signature or compute pass).
/// compute pipelines that run a translated console shader
pub(super) static TRANSLATED_COMPUTE: Sharded<()> = Sharded::new();

/// graphics pipelines built from translated console shaders
pub(super) static TRANSLATED_GRAPHICS: Sharded<()> = Sharded::new();

/// direct 1-pass `ms_6_6` mesh pipelines (`UCL_DIRECT_MESH=1`)
pub(super) static DIRECT_MESH: Sharded<()> = Sharded::new();

/// Whether `pso` is a graphics pipeline of translated console shaders.
/// `UCL_TRACE_FRAME`: the console VS and PS (their dump names' hashes) of a translated PSO.
pub(super) static PSO_SHADERS: Mutex<Option<HashMap<usize, (u64, u64)>>> = Mutex::new(None);

/// translated pipeline → its input layout as text (`UCL_TRACE_FRAME`)
pub(super) static PSO_LAYOUTS: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);

pub fn pso_layout(pso: usize) -> Option<String> {
    PSO_LAYOUTS.lock().unwrap().as_ref()?.get(&pso).cloned()
}

/// `UCL_SKIP_CS=<hash>,<hash>` (diagnostic, with `UCL_GPU_PROFILE=1`, whose report names the
/// hashes): dispatches of these console compute programs are left out.
pub fn skip_named_cs(pso: usize) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let list = LIST.get_or_init(|| std::env::var("UCL_SKIP_CS").map(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect()).unwrap_or_default());
    !list.is_empty() && pso_shaders(pso).is_some_and(|(h, _)| list.contains(&h))
}

pub fn pso_shaders(pso: usize) -> Option<(u64, u64)> {
    PSO_SHADERS.lock().unwrap().as_ref()?.get(&pso).copied()
}

pub fn is_translated_graphics(pso: usize) -> bool {
    pso != 0 && TRANSLATED_GRAPHICS.contains(pso)
}

/// Whether `pso` is a direct 1-pass `ms_6_6` mesh pipeline (after resolving any stand-in).
pub fn is_direct_mesh(pso: usize) -> bool {
    is_direct_mesh_exact(super::super::pso_async::resolve(pso))
}

pub(in crate::hle::d3d12x) fn is_direct_mesh_exact(pso: usize) -> bool {
    pso != 0 && DIRECT_MESH.contains(pso)
}

pub(super) fn note_direct_mesh(pso: usize) {
    if pso != 0 {
        DIRECT_MESH.insert(pso, ());
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_direct_mesh_for_test(pso: usize) {
    note_direct_mesh(pso);
}

/// graphics pipelines given the generated rect list GS (`rect_list_gs`)
pub(super) static RECT_LIST_GS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Whether `pso` (as `is_translated_graphics` takes it: a stand-in resolved) draws rect lists
/// whole with the generated GS. Its draws must not be expanded to two triangles a rect as well:
/// each half is three corners of the rect and the GS would complete both.
pub fn has_rect_list_gs(pso: usize) -> bool {
    pso != 0 && RECT_LIST_GS.lock().unwrap().as_ref().is_some_and(|s| s.contains(&pso))
}

/// Note `pso`, made from `copy`, if it kept the generated rect list GS (`rect_gs`; a pipeline
/// made again without it, `retry_without_rect_gs`, did not — and clears any stale tag at `pso`).
pub(super) fn note_rect_list_gs(pso: usize, copy: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, rect_gs: bool) {
    if pso == 0 {
        return;
    }
    let mut g = RECT_LIST_GS.lock().unwrap();
    if rect_gs && !copy.GS.pShaderBytecode.is_null() {
        g.get_or_insert_with(HashSet::new).insert(pso);
    } else if let Some(s) = g.as_mut() {
        s.remove(&pso);
    }
}

/// Whether `pso` runs a translated console compute shader.
pub fn is_translated_compute(pso: usize) -> bool {
    pso != 0 && TRANSLATED_COMPUTE.contains(pso)
}

/// compute pipelines the title made from a console shader that runs untranslated: a background
/// build's stand-in (until it is resolved) and the fallback of a console shader that failed
static CONSOLE_COMPUTE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(super) unsafe fn note_console_compute(hr: HRESULT, ppv: *mut *mut c_void) {
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        CONSOLE_COMPUTE.lock().unwrap().get_or_insert_with(HashSet::new).insert(*ppv as usize);
    }
}

/// Whether `pso` was made from a console compute shader (translated or not); a native PC
/// compute pipeline is not.
pub fn is_console_compute(pso: usize) -> bool {
    pso != 0 && CONSOLE_COMPUTE.lock().unwrap().as_ref().is_some_and(|s| s.contains(&pso))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_console_compute_for_test(pso: usize) {
    if pso != 0 {
        CONSOLE_COMPUTE.lock().unwrap().get_or_insert_with(HashSet::new).insert(pso);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_translated_compute_for_test(pso: usize) {
    if pso != 0 {
        TRANSLATED_COMPUTE.insert(pso, ());
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_rect_list_gs_for_test(pso: usize) {
    if pso != 0 {
        RECT_LIST_GS.lock().unwrap().get_or_insert_with(HashSet::new).insert(pso);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_translated_graphics_for_test(pso: usize) {
    if pso != 0 {
        TRANSLATED_GRAPHICS.insert(pso, ());
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn forget_pso_for_test(pso: usize) {
    forget_pso(pso);
}

/// Classification of every live native `ID3D12PipelineState` tracked by UCL.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum NativePsoKind {
    Compute = 0,
    SplitPiece = 1,
    Graphics = 2,
    TwoPassMesh = 3,
    TwoPassCompute = 4,
    StandIn = 5,
    Other = 6,
    DirectMesh = 7,
}

impl NativePsoKind {
    pub const COUNT: usize = 8;
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LivePsoKindStats {
    pub count: usize,
    pub dxil_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LivePsoStats {
    pub by_kind: [LivePsoKindStats; NativePsoKind::COUNT],
}

impl LivePsoStats {
    pub fn total_count(&self) -> usize {
        self.by_kind.iter().map(|s| s.count).sum()
    }

    pub fn total_dxil_bytes(&self) -> u64 {
        self.by_kind.iter().map(|s| s.dxil_bytes).sum()
    }

    pub fn kind(&self, kind: NativePsoKind) -> LivePsoKindStats {
        self.by_kind[kind as usize]
    }

    pub fn line(&self) -> String {
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let cs = self.kind(NativePsoKind::Compute);
        let sp = self.kind(NativePsoKind::SplitPiece);
        let gfx = self.kind(NativePsoKind::Graphics);
        let tpm = self.kind(NativePsoKind::TwoPassMesh);
        let tpc = self.kind(NativePsoKind::TwoPassCompute);
        let dm = self.kind(NativePsoKind::DirectMesh);
        let si = self.kind(NativePsoKind::StandIn);
        let oth = self.kind(NativePsoKind::Other);
        format!(
            "native PSOs alive: {} ({:.1} MiB DXIL) — compute {} ({:.1} MiB), split {} ({:.1} MiB), graphics {} ({:.1} MiB), two-pass mesh {} ({:.1} MiB), two-pass compute {} ({:.1} MiB), direct mesh {} ({:.1} MiB), stand-in {} ({:.1} MiB), other {} ({:.1} MiB)",
            self.total_count(),
            mib(self.total_dxil_bytes()),
            cs.count,
            mib(cs.dxil_bytes),
            sp.count,
            mib(sp.dxil_bytes),
            gfx.count,
            mib(gfx.dxil_bytes),
            tpm.count,
            mib(tpm.dxil_bytes),
            tpc.count,
            mib(tpc.dxil_bytes),
            dm.count,
            mib(dm.dxil_bytes),
            si.count,
            mib(si.dxil_bytes),
            oth.count,
            mib(oth.dxil_bytes),
        )
    }
}

/// Live native driver `ID3D12PipelineState` objects tracked by address -> `(kind, dxil_bytes)`.
pub(super) static LIVE_NATIVE_PSOS: Sharded<(NativePsoKind, u64)> = Sharded::new();

pub(super) fn note_live_pso(pso: usize, kind: NativePsoKind, dxil_bytes: usize) {
    if pso != 0 {
        LIVE_NATIVE_PSOS.insert(pso, (kind, dxil_bytes as u64));
    }
}

pub(in crate::hle::d3d12x) fn forget_live_pso(pso: usize) {
    if pso != 0 {
        LIVE_NATIVE_PSOS.remove(pso);
    }
}

pub fn live_native_pso_stats() -> LivePsoStats {
    let mut stats = LivePsoStats::default();
    LIVE_NATIVE_PSOS.for_each(|_, &(kind, bytes)| {
        let slot = &mut stats.by_kind[kind as usize];
        slot.count += 1;
        slot.dxil_bytes = slot.dxil_bytes.saturating_add(bytes);
    });
    stats
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn note_live_pso_for_test(pso: usize, kind: NativePsoKind, dxil_bytes: usize) {
    note_live_pso(pso, kind, dxil_bytes);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn live_pso_entry_for_test(pso: usize) -> Option<(NativePsoKind, u64)> {
    LIVE_NATIVE_PSOS.get(pso)
}

/// Owned sub-pipelines extracted from UCL side tables during `forget_pso_deferred` so they can
/// be dropped after the native PSO's final COM `Release` and outside `pipeline_library::block_loads`,
/// avoiding re-entrancy deadlocks when dropping tail, derived depth-bias, or two-pass compute pipelines.
pub(super) struct DeferredPsoDrops {
    #[allow(dead_code)]
    chain: dispatch_chain::DeferredForget,
    #[allow(dead_code)]
    fallback: remap_fallback::DeferredForget,
    #[allow(dead_code)]
    quad_mask: quad_mask_variant::DeferredForget,
    derived_bases: Vec<usize>,
    #[allow(dead_code)]
    two_pass: Option<std::sync::Arc<TwoPassPso>>,
}

impl Drop for DeferredPsoDrops {
    fn drop(&mut self) {
        if !self.derived_bases.is_empty() {
            super::super::device_x::release_derived_bases(std::mem::take(&mut self.derived_bases));
        }
    }
}

pub(super) fn forget_pso_deferred(pso: usize) -> DeferredPsoDrops {
    forget_live_pso(pso);
    super::super::dred::forget_pso(pso);
    super::super::bvh_dispatch_log::forget_pso(pso);
    let chain = dispatch_chain::take_for_forget(pso);
    TRANSLATED_COMPUTE.remove(pso);
    if let Some(s) = CONSOLE_COMPUTE.lock().unwrap().as_mut() {
        s.remove(&pso);
    }
    TRANSLATED_GRAPHICS.remove(pso);
    DIRECT_MESH.remove(pso);
    if let Some(s) = RECT_LIST_GS.lock().unwrap().as_mut() {
        s.remove(&pso);
    }
    PSO_RS.remove(pso);
    PSO_USER_SGPRS.remove(pso);
    if let Some(m) = PSO_SHADERS.lock().unwrap().as_mut() {
        m.remove(&pso);
    }
    if let Some(m) = TWO_PASS_VIEWS.lock().unwrap().as_mut() {
        m.remove(&pso);
    }
    PSO_DISPATCH_REMAP.remove(pso);
    let fallback = remap_fallback::take_for_forget(pso);
    let quad_mask = quad_mask_variant::take_for_forget(pso);
    let derived_bases = super::super::device_x::take_base_for_forget(pso);
    // the compute pass goes with the last user of its entry (`Drop for TwoPassPso`)
    let two_pass = TWO_PASS.lock().unwrap().as_mut().and_then(|m| m.remove(&pso));
    DeferredPsoDrops { chain, fallback, quad_mask, derived_bases, two_pass }
}

pub(super) fn forget_pso(pso: usize) {
    drop(forget_pso_deferred(pso));
}

/// Root signature of every pipeline built from translated console shaders (static samplers
/// make it per pipeline): the draw binds it instead of the title's.
static PSO_RS: Sharded<usize> = Sharded::new();

pub(super) fn note_pso_rs(pso: *mut c_void, rs: *mut c_void) {
    if !pso.is_null() {
        PSO_RS.insert(pso as usize, rs as usize);
    }
}

/// user SGPRs and the console's `numthreads` of the console CS of a translated compute pipeline
pub(super) static PSO_USER_SGPRS: Sharded<(u32, [u32; 3])> = Sharded::new();
static PSO_DISPATCH_REMAP: Sharded<(u32, u32)> = Sharded::new();

/// How many user SGPRs the console compute shader of a translated pipeline has (None: not
/// known). What is above the driver's four holds root arguments (`console_list::inline_for`).
pub fn pso_user_sgprs(pso: usize) -> Option<u32> {
    let pso = super::super::pso_async::resolve(pso);
    pso_user_sgprs_exact(pso)
}

pub(in crate::hle::d3d12x) fn pso_user_sgprs_exact(pso: usize) -> Option<u32> {
    PSO_USER_SGPRS.get(pso).map(|e| e.0)
}

/// The console's group shape (`numthreads`) of a translated compute pipeline (None: not known).
pub fn pso_threads(pso: usize) -> Option<[u32; 3]> {
    let pso = super::super::pso_async::resolve(pso);
    pso_threads_exact(pso)
}

pub(in crate::hle::d3d12x) fn pso_threads_exact(pso: usize) -> Option<[u32; 3]> {
    PSO_USER_SGPRS.get(pso).map(|e| e.1)
}

/// (tests) A translated compute pipeline with this console group shape.
#[cfg(test)]
pub(crate) fn register_threads_for_test(pso: usize, threads: [u32; 3]) {
    PSO_USER_SGPRS.insert(pso, (0, threads));
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_compute_metadata_for_test(
    pso: usize, user_sgprs: u32, threads: [u32; 3], remap: (u32, u32), root: usize,
) {
    PSO_USER_SGPRS.insert(pso, (user_sgprs, threads));
    PSO_DISPATCH_REMAP.insert(pso, remap);
    PSO_RS.insert(pso, root);
}

pub fn pso_dispatch_remap(pso: usize) -> Option<(u32, u32)> {
    let pso = super::super::pso_async::resolve(pso);
    pso_dispatch_remap_exact(pso)
}

pub(in crate::hle::d3d12x) fn pso_dispatch_remap_exact(pso: usize) -> Option<(u32, u32)> {
    PSO_DISPATCH_REMAP.get(pso)
}

pub(super) fn note_pso_dispatch_remap(pso: *mut c_void, remap: Option<(u32, u32)>) {
    if pso.is_null() {
        return;
    }
    if let Some(remap) = remap {
        PSO_DISPATCH_REMAP.insert(pso as usize, remap);
    } else {
        PSO_DISPATCH_REMAP.remove(pso as usize);
    }
}

/// The root signature a translated pipeline state was created with.
pub fn pso_root_signature(pso: usize) -> Option<usize> {
    let pso = super::super::pso_async::resolve(pso);
    pso_root_signature_exact(pso)
}

pub(in crate::hle::d3d12x) fn pso_root_signature_exact(pso: usize) -> Option<usize> {
    PSO_RS.get(pso)
}
