//! Console geometry stages in two passes (`pso::TwoPass`): the compute pass, the pass-through pipeline and what is kept of them.
use super::*;

/// What UCL keeps for a mesh pipeline built from console MS / GS code: the title holds the
/// mesh pipeline state (pass-through MS + PS); the draw first runs `compute` (the console
/// program, one record per thread group into `res`), then the mesh pipeline over the records.
pub struct TwoPassPso {
    /// Also held by recordings that can still write this generation's indirect feedback.
    /// A token does not retain the native PSO or run its destructor under a list lock.
    pub feedback_generation: std::sync::Arc<()>,
    /// compute pipeline state, owned here, and its root signature (static samplers)
    pub compute: usize,
    /// FNV-1a 64 hash of the translated compute-pass DXIL (`tp.cs`), for collision diagnostics.
    pub compute_hash: u64,
    pub compute_rs: usize,
    /// root signature of the mesh pipeline (the title's PSO; its PS's static samplers)
    pub mesh_rs: usize,
    pub record: crate::gpu::recomp::MsInterface,
    /// DispatchMesh groups per record (see `pso::TwoPass`)
    pub mesh_groups_per_record: u32,
    /// what `mesh_pso`, the title's handle, draws with: with `Vertices` it is a vertex pipeline
    pub draw: crate::gpu::recomp::pso::TwoPassDraw,
    /// "MS" or "GS"
    pub kind: &'static str,
}

impl Drop for TwoPassPso {
    fn drop(&mut self) {
        // the compute pipeline state is UCL's (the root signatures are cached or the title's);
        // lists in flight may bind it: `late_release` lets it go once the queues are past them
        super::super::late_release::hold_pipeline(self.compute);
    }
}

pub(super) static TWO_PASS: Mutex<Option<HashMap<usize, std::sync::Arc<TwoPassPso>>>> = Mutex::new(None);

static TWO_PASS_COLLISIONS: AtomicU64 = AtomicU64::new(0);

/// Number of times a newly registered two-pass mesh pipeline displaced an already-live entry
/// with a different compute shader or record layout at the same native mesh PSO address.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn two_pass_collision_count() -> u64 {
    TWO_PASS_COLLISIONS.load(Ordering::Relaxed)
}

fn two_pass_differs(old: &TwoPassPso, new: &TwoPassPso) -> bool {
    old.compute_hash != new.compute_hash
        || old.compute_rs != new.compute_rs
        || old.mesh_rs != new.mesh_rs
        || old.kind != new.kind
        || old.draw != new.draw
        || old.mesh_groups_per_record != new.mesh_groups_per_record
        || old.record.threads != new.record.threads
        || old.record.max_vertices != new.record.max_vertices
        || old.record.max_primitives != new.record.max_primitives
        || old.record.outputs != new.record.outputs
        || old.record.params != new.record.params
}

/// Insert `entry` for `mesh_pso` without clobbering a live conflicting entry.
///
/// On an occupied address:
/// - if the existing entry has conflicting metadata, it is preserved untouched, the collision is
///   counted and logged, and `Err(entry)` is returned so the caller can release its duplicate refs
///   outside the `TWO_PASS` lock;
/// - if the existing entry has identical metadata, it is preserved and the duplicate `entry` is
///   dropped outside the lock (`Ok(())`), keeping `Drop` / `late_release` out of `TWO_PASS`.
pub(super) fn register_two_pass_entry(
    mesh_pso: usize,
    entry: std::sync::Arc<TwoPassPso>,
) -> Result<(), std::sync::Arc<TwoPassPso>> {
    use std::collections::hash_map::Entry;
    let outcome = {
        let mut guard = TWO_PASS.lock().unwrap();
        let map = guard.get_or_insert_with(HashMap::new);
        match map.entry(mesh_pso) {
            Entry::Vacant(v) => {
                v.insert(entry);
                Ok(None)
            }
            Entry::Occupied(o) => {
                if two_pass_differs(o.get(), &entry) {
                    Err((std::sync::Arc::clone(o.get()), entry))
                } else {
                    Ok(Some(entry))
                }
            }
        }
    };
    match outcome {
        Ok(duplicate) => {
            drop(duplicate);
            Ok(())
        }
        Err((existing, rejected)) => {
            let n = TWO_PASS_COLLISIONS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                crate::xlog_warn!(
                    "D3D12.X: two-pass mesh PSO address collision #{n} at {mesh_pso:#x} ({}): preserving cs {:016x} (rs {:#x}/{:#x}, {:?}, {} grp), rejecting cs {:016x} (rs {:#x}/{:#x}, {:?}, {} grp)",
                    rejected.kind,
                    existing.compute_hash,
                    existing.compute_rs,
                    existing.mesh_rs,
                    existing.draw,
                    existing.mesh_groups_per_record,
                    rejected.compute_hash,
                    rejected.compute_rs,
                    rejected.mesh_rs,
                    rejected.draw,
                    rejected.mesh_groups_per_record,
                );
            }
            drop(existing);
            Err(rejected)
        }
    }
}

/// The compute pass of a pipeline state UCL built from console MS / GS code.
pub fn two_pass_of(pso: usize) -> Option<std::sync::Arc<TwoPassPso>> {
    two_pass_of_exact(super::super::pso_async::resolve(pso))
}

/// `two_pass_of` of exactly `pso`, not resolved again: a draw that resolved its pipeline once
/// (`pso_async::resolve_wait`) records its passes with what that gave. (Resolved again, a build
/// that finished in between gave the two-pass entry while the draw held the stand-in.)
pub fn two_pass_of_exact(pso: usize) -> Option<std::sync::Arc<TwoPassPso>> {
    TWO_PASS.lock().unwrap().as_ref()?.get(&pso).cloned()
}

pub fn two_pass_count() -> usize {
    TWO_PASS.lock().unwrap().as_ref().map_or(0, |m| m.len())
}

/// Name the UCL-owned compute pass of `mesh_pso` in DRED (`UCL_DRED_EI=1` only), after `mesh_pso`
/// itself has been labelled. Forgotten at actual release in `late_release::dispose_step`.
pub(super) fn name_two_pass_compute(mesh_pso: usize) {
    if !super::super::dred::dred_ei() {
        return;
    }
    if let (Some(tp), Some(ms_label)) = (two_pass_of_exact(mesh_pso), super::super::dred::label_of(mesh_pso)) {
        super::super::dred::name(tp.compute, format!("ucl two-pass compute of {ms_label}"));
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn register_two_pass_for_test(pso: usize, kind: &'static str) {
    if pso != 0 {
        TWO_PASS.lock().unwrap().get_or_insert_with(HashMap::new).insert(
            pso,
            std::sync::Arc::new(TwoPassPso {
                feedback_generation: Default::default(),
                compute: 0,
                compute_hash: 0,
                compute_rs: 0,
                mesh_rs: 0,
                record: crate::gpu::recomp::MsInterface { outputs: Vec::new(), threads: 64, max_vertices: 64, max_primitives: 64, params: None },
                mesh_groups_per_record: 1,
                draw: Default::default(),
                kind,
            }),
        );
    }
}

/// The passthrough mesh shader emits triangles for both translated MS and GS pipelines.
/// `UCL_TWO_PASS_NO_VIEW_INSTANCING=1` (diagnostic): a console MS's two-pass mesh pipeline leaves
/// out the title's view instancing. With views, RADV on the PS5 gives a mesh shader a per-primitive
/// layer output, and one of more than 85 triangles then runs in parts that wait on each other.
pub(in crate::hle::d3d12x) fn two_pass_no_view_instancing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_TWO_PASS_NO_VIEW_INSTANCING").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_warn!("D3D12.X: two-pass mesh pipelines leave out the title's view instancing (UCL_TWO_PASS_NO_VIEW_INSTANCING=1)");
        }
        on
    })
}

/// The views of each console MS's two-pass mesh pipeline in the title's description (before
/// `UCL_TWO_PASS_NO_VIEW_INSTANCING`), for the draw's log line.
pub(super) static TWO_PASS_VIEWS: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

/// The views a two-pass mesh pipeline was created with (0: none, or not known).
pub(in crate::hle::d3d12x) fn two_pass_views(mesh_pso: usize) -> u32 {
    TWO_PASS_VIEWS.lock().unwrap().as_ref().and_then(|m| m.get(&mesh_pso).copied()).unwrap_or(0)
}

/// The view instance count of a pipeline stream's VIEW_INSTANCING subobject (0: none).
pub(super) fn view_instance_count(subs: &[(u32, &[u8])]) -> u32 {
    subs.iter()
        .find(|(ty, p)| *ty == 22 && p.len() >= 4)
        .map(|(_, p)| u32::from_le_bytes([p[0], p[1], p[2], p[3]]))
        .unwrap_or(0)
}

/// Says (for the first few) how many views a two-pass mesh pipeline has and how many triangles
/// its pass-through outputs a group: with views and over 85 triangles RADV on the PS5 splits it.
pub(super) fn note_two_pass_view_instancing(subs: &[(u32, &[u8])], record: &crate::gpu::recomp::MsInterface) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n < 8 {
        crate::xlog_info!(
            "D3D12.X: two-pass mesh pipeline #{}: {} view instance(s), pass-through of {} vertices / {} triangles a group",
            n + 1, view_instance_count(subs), record.max_vertices, record.max_primitives
        );
    }
}

/// A pixel shader that reads only the position and writes nothing (`UCL_TWO_PASS_TRIVIAL_PS`).
pub(super) const TRIVIAL_PS: &str = "void main(float4 p : SV_Position) {}\n";

/// Bytecode for [`TRIVIAL_PS`]: pure-Rust DXIL by default (`UCL_BUILTIN_SHADERS=0` falls back to DXC).
pub(super) fn trivial_ps_bytecode() -> Result<Vec<u8>, String> {
    use crate::hle::d3d12x::builtin_shaders;
    if builtin_shaders::enabled() {
        return builtin_shaders::trivial_ps();
    }
    crate::gpu::recomp::dxc::compile_cached(TRIVIAL_PS, "main", "ps_6_6").map(|(dxil, _)| dxil)
}

/// `UCL_TWO_PASS_TRIVIAL_PS=1` (diagnostic): a console MS's two-pass mesh pipeline gets a pixel
/// shader that does nothing instead of the title's, to tell a GPU hang in the title's PS from one
/// in rasterising the pass-through's triangles. Depth and the rest of the state stay.
pub(super) fn two_pass_trivial_ps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_TWO_PASS_TRIVIAL_PS").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_warn!("D3D12.X: two-pass mesh pipelines get a pixel shader that does nothing (UCL_TWO_PASS_TRIVIAL_PS=1)");
        }
        on
    })
}

/// The title's subobject `ty` is left out of a two-pass pipeline: UCL's own are there instead
/// (root signature, shaders, topology), or it would change the vertex form, which the title's
/// mesh pipeline never had (a full stream carries empty shaders, stream output, an input layout
/// and a strip cut value, which a mesh pipeline ignores).
pub(super) fn two_pass_drops(ty: u32, draw: TwoPassDraw) -> bool {
    match ty {
        0 | 2 | 14 | 19 | 24 | 25 => true, // RS, PS, topology, cached PSO, AS, MS
        1 | 3..=7 | 12 | 13 => draw == TwoPassDraw::Vertices, // VS, DS, HS, GS, CS, stream output, input layout, strip cut
        _ => false,
    }
}

pub(super) fn two_pass_mesh_stream(rs: *mut c_void, draw: TwoPassDraw, ms: &[u8], ps: Option<&[u8]>) -> StreamOut {
    let mut out = StreamOut::default();
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs);
    out.shader(if draw == TwoPassDraw::Vertices { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS } else { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS }, ms);
    if let Some(ps) = ps {
        out.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps);
    }
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    out
}

#[cfg(test)]
#[test]
fn a_streams_view_instance_count_is_read_from_its_view_instancing_subobject() {
    let views = 4u32.to_le_bytes();
    assert_eq!(view_instance_count(&[(8, &[0u8; 8][..]), (22, &views[..])]), 4);
    assert_eq!(view_instance_count(&[(8, &[0u8; 8][..])]), 0, "none");
    assert_eq!(view_instance_count(&[(22, &[1u8, 0][..])]), 0, "too short");
}

#[cfg(test)]
#[test]
fn a_vertex_form_two_pass_pipeline_keeps_only_the_titles_fixed_state() {
    let kept = |draw| (0..26).filter(|&ty| !two_pass_drops(ty, draw)).collect::<Vec<u32>>();
    // blend, sample mask, rasteriser, depth, formats, samples, node mask, flags, depth 1, views, 23
    assert_eq!(kept(TwoPassDraw::Vertices), [8, 9, 10, 11, 15, 16, 17, 18, 20, 21, 22, 23]);
    assert_eq!(kept(TwoPassDraw::Mesh), [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20, 21, 22, 23], "as before");
    let shader = [7u8; 4];
    for (draw, front) in [(TwoPassDraw::Vertices, 1), (TwoPassDraw::Mesh, 25)] {
        let out = two_pass_mesh_stream(0x1000 as *mut c_void, draw, &shader, None);
        let types: Vec<u32> = stream_subobjects(&out.0).unwrap().iter().map(|s| s.0).collect();
        assert_eq!(types, [0, front, 14], "{draw:?}");
    }
}

#[cfg(test)]
#[test]
fn the_trivial_two_pass_pixel_shader_compiles() {
    use crate::gpu::recomp::{dxc, runner};
    if dxc::location().is_err() {
        return runner::skip_test("no DXC");
    }
    dxc::compile(TRIVIAL_PS, "main", "ps_6_6", &[]).expect("trivial PS");
}

#[cfg(test)]
#[test]
fn passthrough_mesh_stream_accepts_a_triangle_driver_blob() {
    use crate::gpu::recomp::{dxc, runner};
    if dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    if super::super::backend() != super::super::Backend::Real {
        return runner::skip_test("no GPU");
    }
    let raw = device_raw();
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&raw) }.unwrap();
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    if unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS7).cast(), std::mem::size_of_val(&options) as u32) }.is_err()
        || options.MeshShaderTier.0 < D3D12_MESH_SHADER_TIER_1.0
    {
        return runner::skip_test("no mesh shaders");
    }
    let (ms, _) = dummy_mesh().expect("compile a synthetic triangle mesh shader");
    unsafe {
        let mut sig = None;
        D3D12SerializeRootSignature(&D3D12_ROOT_SIGNATURE_DESC::default(), D3D_ROOT_SIGNATURE_VERSION_1, &mut sig, None).unwrap();
        let sig = sig.unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(
            0, std::slice::from_raw_parts(sig.GetBufferPointer() as *const u8, sig.GetBufferSize()),
        ).unwrap();
        let create: PsoFn = std::mem::transmute(orig_fn(raw, slot_of(raw, "CreatePipelineState")));
        let build = |stream: &StreamOut| {
            let desc = [stream.0.len(), stream.0.as_ptr() as usize];
            let mut pso = std::ptr::null_mut();
            let hr = create(raw, desc.as_ptr().cast(), &pc_iid(Kind::PipelineState), &mut pso);
            assert!(hr >= 0 && !pso.is_null(), "mesh PSO creation failed ({hr:#x})");
            ID3D12PipelineState::from_raw(pso)
        };

        let mut reference = StreamOut::default();
        reference.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, &rs.as_raw());
        reference.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms);
        reference.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
        let blob = build(&reference).GetCachedBlob().unwrap();
        let mut translated = two_pass_mesh_stream(rs.as_raw(), TwoPassDraw::Mesh, ms, None);
        let subobjects = stream_subobjects(&translated.0).unwrap();
        let topology = subobjects.iter().find(|(kind, _)| *kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY.0 as u32);
        assert_eq!(topology.map(|(_, payload)| *payload), Some(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0.to_le_bytes().as_slice()));
        translated.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, &D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: blob.GetBufferPointer(),
            CachedBlobSizeInBytes: blob.GetBufferSize(),
        });
        build(&translated);
    }
}

/// Bitmask of render targets 0..8 whose D3D12 format has 32-bit per-channel components.
pub(super) fn rt32_mask_d3d12(count: u32, formats: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT]) -> u8 {
    let mut raw = [0u32; 8];
    let n = (count as usize).min(formats.len()).min(8);
    for i in 0..n {
        raw[i] = formats[i].0 as u32;
    }
    crate::gpu::recomp::rt32_mask_from_formats(&raw[..n])
}

/// Extract PC-mapped render target formats and count from a PSO subobject stream.
pub(super) fn stream_rt_formats(subs: &[(u32, &[u8])]) -> (u32, [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 8]) {
    let mut rt_count = 0u32;
    let mut rt_formats = [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(0); 8];
    if let Some((_, p)) = subs.iter().find(|(ty, p)| *ty == 15 && p.len() >= 36) {
        for k in 0..8 {
            let f = super::super::device_x::pc_target_format(u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap()));
            rt_formats[k] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32);
        }
        rt_count = u32::from_le_bytes(p[32..36].try_into().unwrap());
    }
    (rt_count, rt_formats)
}

/// The PS of a two-pass pipeline (DXIL, static samplers – a PC PS passes as it is).
pub(super) fn two_pass_ps(ps: Option<&[u8]>, split_wave64: bool, rt32_mask: u8) -> Result<(Option<Vec<u8>>, Vec<crate::gpu::recomp::pso::StaticSampler>), String> {
    two_pass_ps_with(ps, split_wave64, rt32_mask, false)
}

pub(super) fn two_pass_ps_with(ps: Option<&[u8]>, split_wave64: bool, rt32_mask: u8, quad_sample_mask: bool) -> Result<(Option<Vec<u8>>, Vec<crate::gpu::recomp::pso::StaticSampler>), String> {
    use crate::gpu::recomp::pso::{console_ps_to_dxil_with, is_console};
    match ps {
        Some(p) if is_console(p) => {
            let _tr_guard = super::super::pso_async::enter_translate();
            console_ps_to_dxil_with(p, 0, split_wave64, rt32_mask, quad_sample_mask).map(|c| (Some(c.dxil), c.samplers)).map_err(|e| format!("PS: {e}"))
        }
        Some(p) => Ok((Some(p.to_vec()), Vec::new())),
        None => Ok((None, Vec::new())),
    }
}

/// Create only the Pass-2 mesh/vertex pipeline state from `stream` using the driver-blob cache
/// (shared by `finish_two_pass` and `quad_mask_variant`). Returns `(mesh_pso, blob_reused)`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn create_two_pass_mesh_pso(
    this: *mut c_void,
    stream: &StreamOut,
    mesh_rs: *mut c_void,
    ps_samplers: &[crate::gpu::recomp::pso::StaticSampler],
    kind: &'static str,
    riid: *const GUID,
    on_cold_miss: &mut dyn FnMut(),
) -> Result<(ID3D12PipelineState, bool), HRESULT> {
    let origin = driver_cache::current_blob_origin();
    let scope = driver_cache_scope(this);
    let mesh_bytes = stream.shader_bytes();
    let disk_key = (mesh_bytes != 0).then(|| scope.digest()).flatten().and_then(|scope_id| {
        two_pass_identity::two_pass_stream_key(&stream.0, ps_samplers, scope_id, crate::gpu::recomp::pso::mem_windows())
    });
    let gkey = disk_key.map(|(hash, bytes)| (hash, bytes, mesh_rs as usize));
    let gdisk = disk_key.and_then(|(hash, bytes)| driver_cache::graphics_path_with_scope_digest(hash, bytes, scope));
    let mut gcached = gkey.and_then(graphics_blob);
    let gfrom_disk = gcached.is_none();
    let mut gloaded = None;
    if gfrom_disk {
        gloaded = gdisk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        gcached = gloaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    let rejected_generation = gcached.clone();
    let fs: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreatePipelineState")));
    let create_mesh = |label, blob: Option<&[u8]>| {
        let mut cached_stream;
        let stream = if let Some(blob) = blob {
            cached_stream = StreamOut(stream.0.clone(), stream.1);
            cached_stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, &D3D12_CACHED_PIPELINE_STATE {
                pCachedBlob: blob.as_ptr().cast(), CachedBlobSizeInBytes: blob.len(),
            });
            &cached_stream
        } else {
            stream
        };
        let desc = [stream.0.len(), stream.0.as_ptr() as usize];
        let mut raw = std::ptr::null_mut();
        let mem_start = blob.is_some().then(memory_avail_mb).flatten();
        let (hr, took) = driver_compile_identified_hr(label, mesh_bytes, false, None, blob.is_some(), || {
            finish_pso(this, fs, desc.as_ptr().cast(), riid, &mut raw)
        });
        if let Some(b) = blob {
            driver_cache::note_blob_build(
                label,
                None,
                mesh_bytes,
                hr,
                took,
                b,
                mem_start,
                || read_pso_cached_blob(raw),
            );
        }
        let pso = (!raw.is_null()).then(|| ID3D12PipelineState::from_raw(raw));
        (hr, pso, took)
    };
    if gcached.is_none() {
        if gfrom_disk {
            driver_cache::note_cold_miss(origin);
        }
        on_cold_miss();
    }
    let (mut hr, mut mesh_pso, mut gin_driver) = create_mesh(kind, gcached.as_deref().map(Vec::as_slice));
    let ghash = gkey.map_or(0, |(h, _, _)| h);
    let mut greused = gcached.is_some();
    if (hr < 0 || mesh_pso.is_none()) && gcached.is_some() {
        drop(mesh_pso.take());
        if let (Some(key), Some(expected)) = (gkey, rejected_generation.as_ref()) {
            forget_graphics_blob_if(key, expected);
        }
        if gfrom_disk {
            driver_cache::note_result(
                if hr < 0 { hr } else { crate::util::E_FAIL },
                gloaded.take(),
                origin,
                "two-pass-mesh",
                ghash,
                scope,
            );
        }
        on_cold_miss();
        (hr, mesh_pso, gin_driver) = create_mesh("mesh pass retry", None);
        greused = false;
    }
    let Some(mesh_pso) = mesh_pso.filter(|_| hr >= 0) else {
        return Err(if hr < 0 { hr } else { E_INVALIDARG });
    };
    if let Some(key) = gkey {
        if greused {
            if let Some(blob) = gcached.as_ref() {
                crate::shaders::warm_replay::accepted(gdisk.as_deref(), blob);
            }
            if let Some(blob) = gcached.as_ref().filter(|_| gfrom_disk) {
                GRAPHICS_BLOBS.admit_disk_hit(key, blob, GRAPHICS_BLOBS_MAX);
                driver_cache::note_result(hr, gloaded.take(), origin, "two-pass-mesh", ghash, scope);
            }
        } else {
            let kept = keep_driver_blob(&GRAPHICS_BLOBS, GRAPHICS_BLOBS_MAX, key, mesh_bytes, gdisk.as_deref(), gin_driver,
                || read_pso_cached_blob(mesh_pso.as_raw())).or_else(|| graphics_blob(key));
            if let (Some(path), Some(blob)) = (gdisk.as_deref(), kept) {
                crate::shaders::warm_replay::accepted(Some(path), &blob);
            }
        }
    }
    Ok((mesh_pso, greused))
}

/// Create the mesh pipeline (RS and shaders already in the stream) and its compute pass.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn finish_two_pass(this: *mut c_void, stream: &StreamOut, tp: crate::gpu::recomp::pso::TwoPass, mesh_rs: *mut c_void, ps_samplers: &[crate::gpu::recomp::pso::StaticSampler], node_mask: u32, kind: &'static str, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_INVALIDARG;
    }
    *ppv = std::ptr::null_mut();
    let Some(rs) = abi_rs_for(this, &tp.samplers) else { return E_INVALIDARG };
    let origin = driver_cache::current_blob_origin();
    let scope = driver_cache_scope(this);
    let mesh_bytes = stream.shader_bytes();
    let bytes = mesh_bytes + tp.cs.len();
    let huge_bytes = huge_pso_bytes();
    let medium = bytes < huge_bytes
        && medium_compute_compile("compute", tp.cs.len(), huge_bytes, ADAPTER_VENDOR.load(Ordering::Acquire));
    let gate = (bytes >= huge_bytes || medium) && std::thread::current().name().is_some_and(|n| n.starts_with("ucl-pso"));
    let mut slot = None;
    let mut take_cold_slot = || {
        if gate && slot.is_none() {
            if should_bail_for_warm_cutoff(false) {
                return;
            }
            let waited = std::time::Instant::now();
            let gate_stall = crate::stall::span(crate::stall::StallKind::DriverCompileGate);
            super::super::pso_async::note_driver_slot_enter();
            slot = if medium {
                try_big_compile_turn_with_priority(
                    &MEDIUM_COMPILES,
                    || big_compile_commit_free(big_compile_headroom(bytes)),
                    super::super::pso_async::build_is_blocked,
                    super::super::pso_async::build_is_wanted,
                    super::super::pso_async::build_is_ahead,
                    super::super::pso_async::build_yields_to_urgent,
                    || should_bail_for_warm_cutoff(false),
                )
            } else {
                try_huge_compile_turn(bytes, || should_bail_for_warm_cutoff(false))
            };
            super::super::pso_async::note_driver_slot_exit(0);
            drop(gate_stall);
            if slot.is_some() {
                crate::xlog_info!("D3D12.X: two-pass {kind} PSO ({bytes} B DXIL) gated, waited {} ms", waited.elapsed().as_millis());
            }
        }
    };
    let (mesh_pso, greused) = match create_two_pass_mesh_pso(this, stream, mesh_rs, ps_samplers, kind, riid, &mut take_cold_slot) {
        Ok(pair) => pair,
        Err(hr) => {
            if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
                return hr;
            }
            note_translation_error(format!("the driver rejected the {} pipeline from the console {kind} ({hr:#x})", if tp.draw == TwoPassDraw::Vertices { "vertex" } else { "mesh" }));
            return E_INVALIDARG;
        }
    };
    let hr = S_OK;
    let node_mask = canonical_node_mask(node_mask);
    let fc: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateComputePipelineState")));
    let mut cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC::default();
    cdesc.NodeMask = node_mask;
    cdesc.pRootSignature = std::mem::transmute::<*mut c_void, std::mem::ManuallyDrop<Option<ID3D12RootSignature>>>(rs);
    cdesc.CS = bytecode(&tp.cs);
    // Reuse the compiled driver blob of the compute pass across all `(MS/GS, PS)` pipelines that
    // share `tp.cs` (in memory and on disk), matching `translated_compute_pso_once`.
    let ckey = compute_blob_key_for(&tp.cs, rs as usize, 0, node_mask);
    let library_compute = crate::shaders::pipeline_library::load_compute(
        &driver_cache::name_for_root_node(&tp.cs, 0, false, &tp.samplers, node_mask),
        &cdesc,
    );
    let compute_from_library = library_compute.is_some();
    let mut ccached = if compute_from_library { None } else { compute_blob(ckey) };
    let cdisk = driver_cache::path_for_root_node(&tp.cs, 0, false, &tp.samplers, node_mask, scope);
    let cfrom_disk = !compute_from_library && ccached.is_none();
    let mut cloaded = None;
    if cfrom_disk {
        cloaded = cdisk.as_deref().and_then(|p| driver_cache::load_scoped(p, scope));
        ccached = cloaded.as_ref().map(driver_cache::LoadedBlob::shared);
    }
    let rejected_cgeneration = ccached.clone();
    if let Some(b) = &ccached {
        cdesc.CachedPSO = D3D12_CACHED_PIPELINE_STATE { pCachedBlob: b.as_ptr() as *const c_void, CachedBlobSizeInBytes: b.len() };
    } else if !compute_from_library {
        if cfrom_disk {
            driver_cache::note_cold_miss(origin);
        }
        take_cold_slot();
    }
    let iid = pc_iid(Kind::PipelineState);
    // Adopt library-loaded compute PSOs just like `compute_pso.rs` so a shared COM object returned
    // by `ID3D12PipelineLibrary1::LoadComputePipeline` cannot race between unadopted two-pass use
    // and in-place vtable adoption on another thread.
    let mut compute: *mut c_void = library_compute.map_or(std::ptr::null_mut(), |pso| adopt_library_pso(pso));
    let c_mem_start = ccached.is_some().then(memory_avail_mb).flatten();
    let (mut hc, mut cin_driver) = if compute_from_library {
        (S_OK, std::time::Duration::ZERO)
    } else { driver_compile_identified_hr("compute pass", tp.cs.len(), false, None, ccached.is_some(), || {
        driver_pso(fc, this, &cdesc as *const _ as *const c_void, &iid, &mut compute)
    }) };
    if let Some(b) = ccached.as_deref() {
        driver_cache::note_blob_build(
            "compute pass",
            None,
            tp.cs.len(),
            hc,
            cin_driver,
            b,
            c_mem_start,
            || read_pso_cached_blob(compute),
        );
    }
    let mut cpersist_took = cin_driver;
    if hc < 0 && ccached.is_some() {
        if let Some(expected) = rejected_cgeneration.as_ref() {
            forget_compute_blob_if(ckey, expected);
        }
        if cfrom_disk {
            driver_cache::note_result(hc, cloaded.take(), origin, "two-pass-compute", ckey.0, scope);
        }
        take_cold_slot();
        cdesc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
        compute = std::ptr::null_mut();
        let (retried, took) = driver_compile_identified_hr("compute pass retry", tp.cs.len(), false, None, false, || {
            driver_pso(fc, this, &cdesc as *const _ as *const c_void, &iid, &mut compute)
        });
        hc = retried;
        cin_driver += took;
        cpersist_took = took;
    }
    let creused = compute_from_library || (hc >= 0 && ccached.is_some() && cdesc.CachedPSO.CachedBlobSizeInBytes != 0);
    if creused {
        if let Some(blob) = ccached.as_ref() {
            crate::shaders::warm_replay::accepted(cdisk.as_deref(), blob);
        }
    }
    if hc >= 0 && !creused && !compute.is_null() {
        let kept = keep_driver_blob_at(&COMPUTE_BLOBS, COMPUTE_BLOBS_MAX, ckey, tp.cs.len(), cdisk.as_deref(), cpersist_took,
            driver_cache::compute_keep_threshold(), || read_pso_cached_blob(compute)).or_else(|| compute_blob(ckey));
        if let (Some(p), Some(b)) = (cdisk.as_deref(), kept) {
            crate::shaders::warm_replay::accepted(Some(p), &b);
        }
    } else if creused && cfrom_disk {
        COMPUTE_BLOBS.admit_disk_hit(ckey, ccached.as_ref().unwrap(), COMPUTE_BLOBS_MAX);
        driver_cache::note_result(hc, cloaded.take(), origin, "two-pass-compute", ckey.0, scope);
    }
    drop(slot);
    if hc < 0 || compute.is_null() {
        if hc == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
            return hc;
        }
        note_translation_error(format!("the driver rejected the compute pass of the console {kind} ({hc:#x})"));
        return E_INVALIDARG;
    }
    // Two-pass mesh PSOs are never stored in `local-graphics.plib` (to prevent COM pointer
    // deduplication from aliasing `TWO_PASS[mesh_pso]` across distinct `tp.cs` shaders); their
    // compute passes are already consolidated into `local-compute.plib` via `MeshCompute`.
    let compute_hash = crate::gpu::shader::fnv64(&tp.cs);
    let mesh_raw = mesh_pso.as_raw();
    let entry = std::sync::Arc::new(TwoPassPso {
        feedback_generation: Default::default(),
        compute: compute as usize,
        compute_hash,
        compute_rs: rs as usize,
        mesh_rs: mesh_rs as usize,
        record: tp.record,
        mesh_groups_per_record: tp.mesh_groups_per_record,
        draw: tp.draw,
        kind,
    });
    if let Err(rejected) = register_two_pass_entry(mesh_raw as usize, entry) {
        // Preserve the existing live entry and balance both COM references: dropping `rejected`
        // releases `compute` via `late_release::hold_pipeline`, and dropping `mesh_pso` releases
        // our duplicate reference on the mesh handle without touching `*ppv` or `PSO_RS`.
        drop(rejected);
        drop(mesh_pso);
        note_translation_error(format!(
            "conflicting live two-pass {kind} PSO address collision at {:#x}",
            mesh_raw as usize
        ));
        return E_INVALIDARG;
    }
    let mesh_pso = mesh_pso.into_raw();
    *ppv = mesh_pso;
    note_live_pso(mesh_pso as usize, NativePsoKind::TwoPassMesh, mesh_bytes);
    note_live_pso(compute as usize, NativePsoKind::TwoPassCompute, tp.cs.len());
    note_pso_rs(mesh_pso, mesh_rs);
    let n = TRANSLATED_PSO.fetch_add(1, Ordering::Relaxed);
    if n < 5 || n % 1000 == 0 || pso_trace() {
        crate::xlog_info!("D3D12.X: pipeline from the console {kind} in two passes (compute {} B + {:?} {} B DXIL; blobs reused: compute {creused}, mesh {greused})", tp.cs.len(), tp.draw, tp.ms.len());
    }
    hr
}

/// A graphics PSO with a console VS + GS: the GS pipeline in two passes, as a mesh pipeline
/// with the description's state.
pub(super) unsafe fn translated_gs_pso(this: *mut c_void, d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, vs: &[u8], gs: &[u8], riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let rt32 = rt32_mask_d3d12(d.NumRenderTargets, &d.RTVFormats);
    if let Some(p) = shader_bytes(&d.PS).filter(|p| crate::gpu::recomp::pso::is_console(p)) {
        super::gfx_export_audit::audit_console_ps(p, d.NumRenderTargets, &d.RTVFormats);
    }
    let gs_tp = {
        let _tr_guard = super::super::pso_async::enter_translate();
        crate::gpu::recomp::pso::console_geometry(vs, gs, shader_bytes(&d.PS), wave32_only(this))
    };
    let (tp, (ps, ps_samplers)) = match (
        gs_tp,
        two_pass_ps(shader_bytes(&d.PS), graphics_wave32(this), rt32),
    ) {
        (Ok(tp), Ok(ps)) => (tp, ps),
        (Err(e), _) => {
            // what the containers hold: each FSSM's hardware stages and its programs
            let describe = |blob: &[u8]| -> String {
                crate::gpu::xbox::parse(blob).map_or("not a console container".into(), |sh| {
                    sh.fssm
                        .iter()
                        .map(|f| {
                            format!(
                                "[{} | {} programs {:?}, version {:#x}, {} B, code {:?} (from header {}), error {:?}]",
                                f.stages.iter().map(|x| x.label()).collect::<Vec<_>>().join(", "),
                                f.programs.len(),
                                f.programs.iter().map(|p| p.len).collect::<Vec<_>>(),
                                f.version,
                                f.data.len(),
                                f.code,
                                f.code_from_header,
                                f.error
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
            };
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: VS+GS pipeline not translated ({e}); VS {}; GS {}", describe(vs), describe(gs));
                if let Ok(dir) = std::env::var("UCL_DUMP_GS") {
                    let k = N.load(Ordering::Relaxed);
                    let _ = std::fs::write(format!("{dir}/vs{k}.bin"), vs);
                    let _ = std::fs::write(format!("{dir}/gs{k}.bin"), gs);
                }
            }
            note_translation_error(format!("VS+GS: {e}"));
            return E_INVALIDARG;
        }
        (_, Err(e)) => {
            note_translation_error(e);
            return E_INVALIDARG;
        }
    };
    let Some(rs) = abi_rs_for(this, &ps_samplers) else { return E_INVALIDARG };
    let mut out = two_pass_mesh_stream(rs, tp.draw, &tp.ms, ps.as_deref());
    let mut rt = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: d.NumRenderTargets, RTFormats: d.RTVFormats };
    for f in rt.RTFormats.iter_mut() {
        *f = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_target_format(f.0 as u32) as i32);
    }
    let dsv = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_view_format(d.DSVFormat.0 as u32) as i32);
    let mut blend = d.BlendState;
    sanitize_integer_rt_blend(&mut blend, rt.NumRenderTargets, &rt.RTFormats, logic_op_supported());
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, &blend);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, &d.SampleMask);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, &d.RasterizerState);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, &d.DepthStencilState);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, &dsv);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, &d.SampleDesc);
    out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, &d.NodeMask);
    if d.Flags.0 != 0 {
        out.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, &d.Flags);
    }
    let tp_draw = tp.draw;
    let console_ps = shader_bytes(&d.PS).filter(|p| crate::gpu::recomp::pso::is_console(p));
    let qm_ms_dxil = console_ps.map(|_| intern_shader_blob(&tp.ms));
    let hr = finish_two_pass(this, &out, tp, rs, &ps_samplers, d.NodeMask, "GS", riid, ppv);
    if hr >= 0 {
        if let (Some(ms_dxil), Some(cp)) = (qm_ms_dxil, console_ps) {
            if !(*ppv).is_null() {
                quad_mask_variant::note_two_pass_gs(
                    *ppv as usize,
                    this,
                    d,
                    ms_dxil,
                    intern_shader_blob(cp),
                    tp_draw,
                    graphics_wave32(this),
                    rt32,
                );
            }
        }
        super::super::dred::label(*ppv as usize, &[("vs", Some(vs)), ("gs", Some(gs)), ("ps", shader_bytes(&d.PS))]);
        name_two_pass_compute(*ppv as usize);
        if super::super::gpu_times::enabled() {
            PSO_SHADERS.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, (crate::gpu::shader::fnv64(gs), shader_bytes(&d.PS).map_or(0, crate::gpu::shader::fnv64)));
        }
    }
    hr
}

#[cfg(test)]
#[test]
fn two_pass_registration_keeps_distinct_handles_and_detects_address_collisions() {
    let make_with_mesh_rs = |cs_hash: u64, compute_rs: usize, mesh_rs: usize| {
        std::sync::Arc::new(TwoPassPso {
            feedback_generation: Default::default(),
            compute: 0, // 0 is a no-op in `late_release::hold_pipeline`
            compute_hash: cs_hash,
            compute_rs,
            mesh_rs,
            record: crate::gpu::recomp::MsInterface {
                outputs: Vec::new(),
                threads: 64,
                max_vertices: 64,
                max_primitives: 64,
                params: None,
            },
            mesh_groups_per_record: 1,
            draw: Default::default(),
            kind: "MS",
        })
    };
    let make = |cs_hash: u64, compute_rs: usize| make_with_mesh_rs(cs_hash, compute_rs, 0x3000);
    let (handle_a, handle_b, handle_collide) = (0x7E57_9101usize, 0x7E57_9102usize, 0x7E57_9103usize);
    let before = two_pass_collision_count();

    // Two simultaneously live logical two-pass PSOs with distinct handles resolve A / B / A cleanly.
    assert!(register_two_pass_entry(handle_a, make(0xAAAA, 0x1001)).is_ok());
    assert!(register_two_pass_entry(handle_b, make(0xBBBB, 0x1002)).is_ok());
    assert_eq!(two_pass_of_exact(handle_a).unwrap().compute_hash, 0xAAAA);
    assert_eq!(two_pass_of_exact(handle_b).unwrap().compute_hash, 0xBBBB);
    assert_eq!(two_pass_of_exact(handle_a).unwrap().compute_hash, 0xAAAA);
    assert_eq!(two_pass_collision_count(), before);

    // Registering a distinct compute shader at an already-live mesh address must reject B and
    // preserve A untouched.
    assert!(register_two_pass_entry(handle_collide, make(0x1111, 0x2001)).is_ok());
    assert!(register_two_pass_entry(handle_collide, make(0x1111, 0x2001)).is_ok(), "identical metadata is not a conflict");
    assert!(register_two_pass_entry(handle_collide, make(0x2222, 0x2001)).is_err(), "distinct compute_hash must be rejected");
    assert_eq!(two_pass_of_exact(handle_collide).unwrap().compute_hash, 0x1111, "existing entry A must stay intact");
    assert_eq!(two_pass_collision_count(), before + 1);

    // Distinct `mesh_rs` must also be treated as a conflict and preserve A.
    assert!(register_two_pass_entry(handle_collide, make_with_mesh_rs(0x1111, 0x2001, 0x4000)).is_err());
    assert_eq!(two_pass_of_exact(handle_collide).unwrap().mesh_rs, 0x3000);
    assert_eq!(two_pass_collision_count(), before + 2);

    forget_pso(handle_a);
    forget_pso(handle_b);
    forget_pso(handle_collide);
}
