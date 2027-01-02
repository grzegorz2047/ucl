//! Console shaders in pipeline states: a shader blob a title passes to Create*PipelineState
//! (DXBC container with XDAT/XBCH/FSSM, no usable DXIL) becomes DXIL through the recompiler,
//! and the pipeline gets UCL's shader ABI root signature instead of the title's one:
//! root UAVs u0 `io` (initial SGPRs = user data), u1 `res`, u2 `mem` (flat memory), plus the
//! directly indexed descriptor heaps (images / samplers). Mapping the title's root arguments
//! onto that ABI at draw time is the next step (needs the console runtime's user-data layout).

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

use super::{dxc, interface, translate, Mode, Options};
use crate::gpu::xbox;

#[cfg(test)]
mod offline_cold_profile_tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
    Mesh,
    /// a legacy GS pipeline's compute pass: the ES variant of its VS + the GS
    /// (`console_geometry`), cached by both containers (`geometry_key_blob`)
    Geometry,
}

/// Output-affecting process policy for a compute shader translation. This is kept semantic:
/// diagnostic/cache switches are absent, while environment values are normalized to the choices
/// the translators actually make.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ComputePolicyKey {
    pub direct: bool,
    pub structured: bool,
    pub precise_x64_masks: bool,
    pub wave64_spin: bool,
    pub safe_barrier: bool,
    pub per_access_coherent: bool,
    pub coherent_images: bool,
    pub native_16bit_store: bool,
    pub byte_store_check: bool,
    pub uniform_mem_handles: bool,
    pub wave_uniform_handles: bool,
    pub x64_lds_mask_demand: bool,
    pub x64_global_waitcnt_order: bool,
    pub x64_pure_lane_w32: bool,
    pub x64_uniform_barrier_sync: bool,
    pub x64_partner_present_verified: bool,
    pub x64_compute_linearize: bool,
    pub x64_compact_lds: bool,
    pub x64_execz_middle: bool,
    pub two_pass_mesh_preclear_nan: bool,
    pub compute_follow_samplers: bool,
    pub direct_compact: Option<bool>,
    pub direct_compact_nest: Option<String>,
    pub direct_piece_limit: usize,
    pub per_lane: bool,
    pub disabled_dxil_optimizations: u8,
    pub intel_workarounds: bool,
    pub exact_rcp: bool,
}

pub(crate) fn parse_x64_execz_middle(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| s.trim() == "1")
}

pub(crate) fn x64_execz_middle_wanted() -> bool {
    parse_x64_execz_middle(std::env::var("UCL_X64_EXECZ_MIDDLE").ok().as_deref())
}

// Before translation, scope both experiments by the same FSSM and program as direct_compute.
// The middle-branch pass may still decline a 64-thread program after inspecting its CFG.
fn split_compute_modes(blob: &[u8], stage: Stage, split: bool) -> (bool, bool) {
    use crate::gpu::dxil::kernel::compact_lds;
    const OFF: (bool, bool) = (false, false);
    if !split || stage != Stage::Compute {
        return OFF;
    }
    let compact = compact_lds::enabled();
    let middle = x64_execz_middle_wanted();
    if !compact && !middle {
        return OFF;
    }
    let Some(sh) = xbox::parse(blob) else { return OFF };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else { return OFF };
    let Some(Mode::Compute(cs)) = interface(blob, &sh, f) else { return OFF };
    let compact = compact && compact_lds::candidate(&cs, true, split);
    let middle = middle && cs.threads.iter().try_fold(1u32, |n, &d| n.checked_mul(d)) == Some(64);
    if !compact && !middle {
        return OFF;
    }
    let Some(p) = f.programs.first() else { return OFF };
    let Some(code) = f.data.get(p.offset..p.offset.saturating_add(p.len)) else { return OFF };
    if super::fssm_wave64(f, code) { (compact, middle) } else { OFF }
}

pub(crate) fn compute_policy_key_for_shader(shader: &[u8]) -> ComputePolicyKey {
    let mut k = compute_policy_key();
    (k.x64_compact_lds, k.x64_execz_middle) = split_compute_modes(shader, Stage::Compute, true);
    if k.native_16bit_store
        && !crate::gpu::dxil::compute_blob_uses_native_16bit_store(shader)
    {
        k.native_16bit_store = false;
    }
    if k.byte_store_check
        && !crate::gpu::dxil::compute_blob_uses_subdword_store(shader)
    {
        k.byte_store_check = false;
    }
    if k.x64_pure_lane_w32 && !compute_blob_uses_pure_lane_split(shader) {
        k.x64_pure_lane_w32 = false;
    }
    if k.wave_uniform_handles && !k.uniform_mem_handles {
        k.wave_uniform_handles = false;
    }
    if k.x64_uniform_barrier_sync && !compute_blob_has_s_barrier(shader) {
        k.x64_uniform_barrier_sync = false;
    }
    if k.coherent_images
        && crate::gpu::recomp::emit::coherent_images_mode()
            == crate::gpu::recomp::emit::CoherentImagesMode::Sync
        && !blob_needs_selective_coherent_images(shader, Stage::Compute)
    {
        k.coherent_images = false;
    }
    k
}

/// Inspect a non-graphics console shader container's RDNA2 microcode for the selective
/// `UCL_COHERENT_IMAGES=sync` predicate (`has_global_uav_sync || has_image_atomic ||
/// (has_image_store && has_glc_or_dlc_image_load)`). Graphics stages (`Vertex` / `Pixel`) and
/// read-only / non-synchronizing compute shaders return `false` so their cache identities and
/// driver PSOs stay shared with `UCL_COHERENT_IMAGES=0`.
pub(crate) fn blob_needs_selective_coherent_images(blob: &[u8], stage: Stage) -> bool {
    match stage {
        Stage::Vertex | Stage::Pixel => false,
        Stage::Compute => {
            if let Some(f) = fspx(blob) {
                return crate::gpu::recomp::emit::code_needs_selective_coherent_images(f.code);
            }
            let Some(sh) = xbox::parse(blob) else {
                return false;
            };
            let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else {
                return false;
            };
            let Some(p) = f.programs.first() else {
                return false;
            };
            let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
                return false;
            };
            crate::gpu::recomp::emit::code_needs_selective_coherent_images(code)
        }
        Stage::Mesh => {
            let Some(sh) = xbox::parse(blob) else {
                return false;
            };
            let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)) else {
                return false;
            };
            let Some(p) = f.programs.first() else {
                return false;
            };
            let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
                return false;
            };
            crate::gpu::recomp::emit::code_needs_selective_coherent_images(code)
        }
        Stage::Geometry => {
            let Some((len_bytes, rest)) = blob.split_first_chunk::<8>() else {
                return false;
            };
            let vs_len = u64::from_le_bytes(*len_bytes) as usize;
            let Some((vs_blob, gs_blob)) = rest.split_at_checked(vs_len) else {
                return false;
            };
            let pick = |b: &[u8], hw: u8| -> Option<Vec<u8>> {
                let sh = xbox::parse(b)?;
                let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == hw))?;
                let p = f.programs.first()?;
                f.data.get(p.offset..p.offset + p.len).map(|c| c.to_vec())
            };
            let (Some(es), Some(gs)) = (pick(vs_blob, 2), pick(gs_blob, 3)) else {
                return false;
            };
            crate::gpu::recomp::emit::code_slices_need_selective_coherent_images(&[&es, &gs])
        }
    }
}

pub(crate) fn compute_blob_uses_pure_lane_split(blob: &[u8]) -> bool {
    let Some(sh) = xbox::parse(blob) else {
        return false;
    };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else {
        return false;
    };
    let Some(Mode::Compute(cs)) = interface(blob, &sh, f) else {
        return false;
    };
    let Some(p) = f.programs.first() else {
        return false;
    };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
        return false;
    };
    if !super::fssm_wave64(f, code) {
        return false;
    }
    crate::gpu::dxil::code_is_pure_lane_split_eligible(code, &cs)
}

pub(crate) fn compute_blob_has_s_barrier(blob: &[u8]) -> bool {
    if let Some(f) = fspx(blob) {
        return crate::gpu::dxil::code_has_s_barrier(f.code);
    }
    let Some(sh) = xbox::parse(blob) else {
        return false;
    };
    let Some(f) = sh
        .fssm
        .iter()
        .find(|f| f.stages.first().is_some_and(|s| s.hw == 6))
    else {
        return false;
    };
    let Some(p) = f.programs.first() else {
        return false;
    };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
        return false;
    };
    crate::gpu::dxil::code_has_s_barrier(code)
}

pub(crate) fn compute_policy_key() -> ComputePolicyKey {
    let direct = crate::gpu::dxil::kernel::enabled();
    let disabled = std::env::var("UCL_DXIL_NO_OPT").unwrap_or_default();
    let skip = |name: &str| disabled.split(',').any(|v| {
        let v = v.trim();
        v == name || v == "all"
    });
    ComputePolicyKey {
        direct,
        structured: std::env::var_os("UCL_RECOMP_NO_STRUCTURED").is_none(),
        precise_x64_masks: std::env::var_os("UCL_X64_ALL_MASKS").is_none(),
        wave64_spin: std::env::var("UCL_WAVE64_SPIN").map_or(true, |v| v.trim() != "0"),
        safe_barrier: std::env::var("UCL_SAFE_BARRIER").map_or(true, |v| v.trim() != "0"),
        per_access_coherent: crate::gpu::recomp::emit::per_access_coherent_wanted(),
        coherent_images: crate::gpu::recomp::emit::coherent_images_mode()
            != crate::gpu::recomp::emit::CoherentImagesMode::Off,
        native_16bit_store: crate::gpu::recomp::emit::native_16bit_store_wanted(),
        byte_store_check: crate::gpu::recomp::emit::byte_store_check_wanted(),
        uniform_mem_handles: crate::gpu::recomp::emit::uniform_mem_handles_wanted(),
        wave_uniform_handles: crate::gpu::recomp::emit::uniform_mem_handles_wanted()
            && crate::gpu::recomp::emit::wave_uniform_handles_wanted(),
        x64_lds_mask_demand: crate::gpu::recomp::emit::x64_lds_mask_demand_wanted(),
        x64_global_waitcnt_order: crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted(),
        x64_pure_lane_w32: crate::gpu::recomp::emit::x64_pure_lane_w32_wanted(),
        x64_uniform_barrier_sync: crate::gpu::recomp::emit::x64_uniform_barrier_sync_wanted(),
        x64_partner_present_verified: crate::gpu::recomp::emit::x64_partner_present_verified_wanted(),
        x64_compute_linearize: crate::gpu::recomp::emit::x64_compute_linearize_wanted(),
        x64_compact_lds: crate::gpu::dxil::kernel::compact_lds::enabled(),
        x64_execz_middle: x64_execz_middle_wanted(),
        two_pass_mesh_preclear_nan: crate::gpu::recomp::emit::two_pass_mesh_preclear_nan_wanted(),
        compute_follow_samplers: super::compute_follow_samplers_wanted(),
        // The HLSL path can route enormous compute programs through the direct translator too.
        direct_compact: crate::gpu::dxil::kernel::compact_mode(),
        direct_compact_nest: crate::gpu::dxil::kernel::compact_nest_tag(),
        direct_piece_limit: crate::gpu::dxil::kernel::dispatch_piece_limit(),
        per_lane: crate::gpu::recomp::lower_dxil::enabled(),
        disabled_dxil_optimizations: ["phi", "cse", "dce", "merge"]
            .iter()
            .enumerate()
            .fold(0, |bits, (i, name)| bits | ((skip(name) as u8) << i)),
        intel_workarounds: crate::gpu::dxil::kernel::intel_workarounds_enabled(),
        exact_rcp: crate::gpu::dxil::kernel::exact_rcp_enabled(),
    }
}

/// A console (xbox-native) shader container?
pub fn is_console(blob: &[u8]) -> bool {
    xbox::is_xbox(blob) || fspx(blob).is_some()
}

/// A compute program in the console driver's own container (an `ACCC` part holding `FSPX`),
/// what AMD FidelityFX (FSR4) creates its passes from on the console: no DXIL, the RDNA2
/// code with its thread geometry and COMPUTE_PGM_RSRC2.
pub struct Fspx<'a> {
    pub threads: [u32; 3],
    pub rsrc1: u32,
    pub rsrc2: u32,
    /// RDNA2 code, from its first instruction to the last `s_endpgm`
    pub code: &'a [u8],
}

/// `FSPX`: 'FSPX', version, entry count, size, then 16-byte entries (type, offset, size, 0)
/// from +0x10, offsets from the start of FSPX. Type 0 (0x1C bytes): numthreads as u16 x3 at
/// +0x0C, RSRC1 at +0x14, RSRC2 at +0x18; type 1: a 0x14-byte hash; type 6: the code behind
/// a 0x24-byte header (the v_nop hash prologue); type 7: resource declarations (32-byte
/// records). Read from FSR4's pipelines (the console upscaler's "NewBE" path).
pub fn fspx(blob: &[u8]) -> Option<Fspx<'_>> {
    let parts = crate::gpu::shader::container_parts(blob)?;
    let p = parts.iter().find(|p| p.fourcc == "ACCC")?;
    let part = blob.get(p.offset..p.offset + p.size)?;
    let u32_at = |b: &[u8], o: usize| b.get(o..o + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap()));
    if part.get(..4)? != b"FSPX" {
        return None;
    }
    let n = u32_at(part, 8)? as usize;
    let entry = |ty: u32| -> Option<&[u8]> {
        (0..n.min(32)).find_map(|e| {
            let at = 0x10 + 16 * e;
            (u32_at(part, at)? == ty).then(|| {
                let (o, s) = (u32_at(part, at + 4)? as usize, u32_at(part, at + 8)? as usize);
                part.get(o..o.checked_add(s)?)
            })?
        })
    };
    let head = entry(0)?;
    let u16_at = |o: usize| head.get(o..o + 2).map(|x| u16::from_le_bytes(x.try_into().unwrap()) as u32);
    let threads = [u16_at(0x0C)?, u16_at(0x0E)?, u16_at(0x10)?];
    if threads.iter().any(|&t| t == 0 || t > 1024) || threads.iter().product::<u32>() > 1024 {
        return None;
    }
    let code = entry(6)?.get(0x24..)?;
    // up to the last s_endpgm (the driver pads with s_code_end)
    let end = (0..code.len() / 4).rev().find(|&i| u32_at(code, 4 * i) == Some(0xBF81_0000))?;
    Some(Fspx { threads, rsrc1: u32_at(head, 0x14)?, rsrc2: u32_at(head, 0x18)?, code: &code[..4 * (end + 1)] })
}

/// Memory windows of the title's unified memory (1 without it), with `HEAP_WINDOWS` when
/// shaders take them from the descriptor heap (`heap_windows`).
pub fn mem_windows() -> u32 {
    let title = TITLE_WINDOWS.load(std::sync::atomic::Ordering::Relaxed);
    if title != 0 {
        let n = title & !super::WINDOW_FLAGS;
        return windows_for_mode(n, title & super::HEAP_WINDOWS != 0 && !SWITCH_FORM.with(|s| s.get()));
    }
    windows_for(crate::gpu::uma::get().map_or(1, |u| u.shader_windows() as u32))
}

/// The title's windows (`mem_windows` with `HEAP_WINDOWS`) for a process without its memory: a
/// shader preparation worker builds the title's pipelines with them (0: none given).
static TITLE_WINDOWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// `mem_windows` is `windows` from here on (a preparation worker: `uma::leave_out`).
pub fn set_title_windows(windows: u32) {
    TITLE_WINDOWS.store(windows, std::sync::atomic::Ordering::Relaxed);
}

/// Current override stored by `set_title_windows` (0: use runtime UMA windows).
pub fn title_windows() -> u32 {
    TITLE_WINDOWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `n` windows as this run's programs take them (`mem_windows`; also the keys
/// `ucl shaders --precompile` makes, so they are the ones the runtime looks up).
pub fn windows_for(n: u32) -> u32 {
    windows_for_mode(n, heap_windows() && !SWITCH_FORM.with(|s| s.get()))
}

/// `n` windows as shaders take them: from the descriptor heap (`heap`), or in the switch form
/// over the root UAVs – of which there are `MAX_WINDOWS`, so never more there (the HLSL path
/// refused a wider switch, and DXIL quietly made it 4: a 16-window run whose heap views could
/// not be made, or a pipeline the driver refused with them, lost every shader on HLSL).
fn windows_for_mode(n: u32, heap: bool) -> u32 {
    if n > 1 && heap {
        n | super::HEAP_WINDOWS | if heap_flat() { super::HEAP_FLAT } else { 0 } | part_guard_flag(n)
    } else {
        n.min(crate::gpu::uma::MAX_WINDOWS as u32)
    }
}

/// `HEAP_FLAT` applies to Compute and two-pass Mesh (`cs_6_6`) translations, and opt-in to Pixel
/// shaders when `UCL_PS_HEAP_FLAT=1` with heap windows; Vertex and Geometry keep the guarded form.
fn windows_for_stage(windows: u32, stage: Stage) -> u32 {
    if matches!(stage, Stage::Compute | Stage::Mesh) {
        windows
    } else if stage == Stage::Pixel
        && (windows & super::HEAP_WINDOWS != 0)
        && crate::gpu::dxil::ps_heap_flat_enabled()
    {
        windows | super::HEAP_FLAT
    } else {
        windows & !super::HEAP_FLAT
    }
}

thread_local! {
    /// this thread translates in the switch form (`in_switch_form`)
    static SWITCH_FORM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with this thread's translations in the switch form over root UAVs (`mem_windows`
/// without `HEAP_WINDOWS`, so other cache keys): for a pipeline the driver would not build with
/// heap windows. The root signature and the binds are the same for both forms.
pub fn in_switch_form<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SWITCH_FORM.with(|s| s.set(self.0));
        }
    }
    let _restore = Restore(SWITCH_FORM.with(|s| s.replace(true)));
    f()
}

/// Whether translated shaders reach the memory windows through the shared descriptor heap
/// (`Options::heap_windows`; descriptors `MEM_HEAP_BASE`.. made by `console_heap::set_window_views`)
/// instead of a `switch` over root UAVs. Opt-in: on with `UCL_HEAP_WINDOWS=1`, unless the views
/// could not be made (no shared heap: then the switch, as before). Off by default: two NVIDIA
/// setups failed with it (the driver's compiler ending the process; a device removal when the
/// views are made on an 8 GB card) that other machines do not show.
pub fn heap_windows() -> bool {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    let requested = match *ENV.get_or_init(|| std::env::var("UCL_HEAP_WINDOWS").ok().map(|v| v.trim() == "1")) {
        Some(explicit) => explicit,
        None => crate::gpu::uma::auto_view_windows_enabled(),
    };
    requested && !crate::hle::d3d12x::console_heap::window_views_failed()
}

/// `UCL_HEAP_FLAT=1` (with heap windows): the direct DXIL translator reads a compute stage's heap
/// windows without a branch per access (`HEAP_FLAT`). Opt-in while it is measured.
pub fn heap_flat() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var("UCL_HEAP_FLAT").is_ok_and(|v| v.trim() == "1"))
}

/// `UCL_PART_GUARD=1` (with heap windows): accesses into the view windows look at the ready mask
/// first (`PART_GUARD`). A prototype to measure its cost: every part is ready. Opt-in.
pub fn part_guard() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var("UCL_PART_GUARD").is_ok_and(|v| v.trim() == "1"))
}

/// `PART_GUARD` for `n` heap windows when it is on and there is a window it looks at.
pub fn part_guard_flag(n: u32) -> u32 {
    if n > super::GUARDED_FIRST && part_guard() { super::PART_GUARD } else { 0 }
}

/// A static sampler of a translated program: (S#, comparison) – see `Translation`.
pub type StaticSampler = ([u32; 4], bool);

/// A console shader as PC DXIL and the static samplers it needs in its root signature.
#[derive(Clone)]
pub struct Compiled {
    pub dispatch_chain: Option<std::sync::Arc<crate::gpu::dxil::kernel::DispatchChain>>,
    pub dxil: Vec<u8>,
    pub samplers: Vec<StaticSampler>,
    pub dispatch_remap: Option<(u32, u32)>,
}

/// Translate a console shader for `stage` to signed DXIL (DXC, disk-cached); its static
/// samplers take registers from `sampler_base` (space 1).
/// Fails when the blob is not a console shader or the program is not fully translated.
pub fn console_to_dxil(blob: &[u8], stage: Stage, sampler_base: u32) -> Result<Compiled, String> {
    console_to_dxil_for(blob, stage, sampler_base, false)
}

/// `console_to_dxil` for a GPU that runs only 32-lane waves when `split_wave64`
/// (`wave32_only_for_device`): a wave64 compute program gets the split form
/// (`Options::split_wave64`) instead of `[WaveSize(64)]`, which such a driver rejects.
/// Finished shaders are also kept in memory (`ShaderCache`): pipelines share their shaders.
pub fn console_to_dxil_for(blob: &[u8], stage: Stage, sampler_base: u32, split_wave64: bool) -> Result<Compiled, String> {
    console_to_dxil_in(blob, stage, sampler_base, split_wave64, mem_windows())
}

/// `console_to_dxil_for` for a pixel shader whose PSO binds one or more 32-bit-channel render
/// targets (`rt32_mask`: bit `k` set when `RTVFormats[k]` is `R32*` / `R32G32*` / `R32G32B32*` /
/// `R32G32B32A32*`). When `rt32_mask == 0`, this uses the exact same cache key as
/// `console_to_dxil_for`.
pub fn console_ps_to_dxil_for(blob: &[u8], sampler_base: u32, split_wave64: bool, rt32_mask: u8) -> Result<Compiled, String> {
    console_ps_to_dxil_with(blob, sampler_base, split_wave64, rt32_mask, false)
}

/// `console_ps_to_dxil_for` with explicit `quad_sample_mask` specialization. When
/// `quad_sample_mask == false` (default), uses the exact unspecialized shader/disk cache key and
/// preserves 100% hardware Early-Z; when `true`, emits the `#142 SetQuadSampleMaskX` check under a
/// distinct `_qm` shader/disk cache entry.
pub fn console_ps_to_dxil_with(
    blob: &[u8],
    sampler_base: u32,
    split_wave64: bool,
    rt32_mask: u8,
    quad_sample_mask: bool,
) -> Result<Compiled, String> {
    console_to_dxil_in_with(blob, Stage::Pixel, sampler_base, split_wave64, mem_windows(), rt32_mask, quad_sample_mask)
}

/// Global in-memory cache for translated shaders shared by `console_to_dxil_in` and `console_mesh`.
fn shader_cache() -> &'static Mutex<ShaderCache> {
    static CACHE: OnceLock<Mutex<ShaderCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ShaderCache::new(64 << 20)))
}

/// `console_to_dxil_for` with the title's memory windows given (`ucl shaders --precompile`
/// fills the caches without a title: the same keys as at its run).
pub fn console_to_dxil_in(blob: &[u8], stage: Stage, sampler_base: u32, split_wave64: bool, windows: u32) -> Result<Compiled, String> {
    console_to_dxil_in_with(blob, stage, sampler_base, split_wave64, windows, 0, false)
}

/// UCL_HEAP_FLAT=wave32 reuses the flat read lowering only for one full
/// native wave per group. No speculative stores, atomics or graphics stages.
fn single_wave_windows(windows: u32, wave64: bool, threads: [u32; 3]) -> u32 {
    let count = threads.into_iter().try_fold(1u32, u32::checked_mul);
    if !wave64 && count == Some(32) && windows & super::HEAP_WINDOWS != 0 {
        windows | super::HEAP_FLAT
    } else {
        windows
    }
}

pub(crate) fn compute_windows_for_blob(blob: &[u8], windows: u32) -> u32 {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if windows & super::HEAP_WINDOWS == 0 || windows & super::HEAP_FLAT != 0
        || !*ENABLED.get_or_init(|| std::env::var("UCL_HEAP_FLAT").is_ok_and(|s| s.trim() == "wave32"))
        || !crate::gpu::dxil::kernel::enabled()
    {
        return windows;
    }
    let Some(sh) = xbox::parse(blob) else { return windows };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)) else { return windows };
    let Some(Mode::Compute(cs)) = interface(blob, &sh, f) else { return windows };
    let Some(p) = f.programs.first() else { return windows };
    let Some(code) = f.data.get(p.offset..p.offset.saturating_add(p.len)) else { return windows };
    single_wave_windows(windows, super::fssm_wave64(f, code), cs.threads)
}

#[test]
fn flat_compute_only_for_one_native_wave_and_distinct_cache_windows() {
    let heap = 16 | super::HEAP_WINDOWS;
    let flat = heap | super::HEAP_FLAT;
    for dims in [[32, 1, 1], [4, 4, 2]] {
        assert_eq!(single_wave_windows(heap, false, dims), flat);
        assert_eq!(single_wave_windows(heap, true, dims), heap);
        assert_eq!(single_wave_windows(4, false, dims), 4);
    }
    for dims in [[64, 1, 1], [16, 1, 1], [0, 1, 1], [u32::MAX, 2, 1]] {
        assert_eq!(single_wave_windows(heap, false, dims), heap);
    }
    assert_eq!(windows_for_stage(flat, Stage::Mesh), flat);
    assert_eq!(windows_for_stage(flat, Stage::Vertex), heap);
    assert_eq!(windows_for_stage(flat, Stage::Pixel), heap);
    assert_eq!(windows_for_stage(flat, Stage::Geometry), heap);
    assert_eq!(windows_for_stage(flat, Stage::Compute), flat);
    let path = |w| translated::file(std::path::Path::new("tmp"), 9, b"test", Stage::Compute, 0, w, false);
    assert_ne!(path(heap), path(flat));
}

fn console_to_dxil_in_with(blob: &[u8], stage: Stage, sampler_base: u32, split_wave64: bool, windows: u32, rt32_mask: u8, quad_sample_mask: bool) -> Result<Compiled, String> {
    console_to_dxil_in_cache(&dxc::cache_dir(), shader_cache(), blob, stage, sampler_base, split_wave64, windows, rt32_mask, quad_sample_mask)
}

#[allow(clippy::too_many_arguments)]
fn console_to_dxil_in_cache(
    cache_dir: &std::path::Path,
    cache: &Mutex<ShaderCache>,
    blob: &[u8],
    stage: Stage,
    sampler_base: u32,
    split_wave64: bool,
    windows: u32,
    rt32_mask: u8,
    quad_sample_mask: bool,
) -> Result<Compiled, String> {
    let windows = windows_for_stage(windows, stage);
    let windows = if stage == Stage::Compute { compute_windows_for_blob(blob, windows) } else { windows };
    let rt32_mask = if stage == Stage::Pixel { rt32_mask } else { 0 };
    let quad_sample_mask = stage == Stage::Pixel && quad_sample_mask;
    let compile_one = || compile_console_shader(blob, stage, sampler_base, windows, split_wave64, rt32_mask, quad_sample_mask);
    // (the compute shader `UCL_DEBUG_CS_SUB` names: neither the memory nor the disk entry of its
    // bytes, which hold it unchanged – translated again, and the result kept in neither)
    if !cache_allowed(stage, |name| std::env::var_os(name).is_some()) || cs_subs(blob, stage).is_some() {
        return compile_one().map(|(c, _)| c);
    }
    let nv_user_zero = matches!(stage, Stage::Vertex | Stage::Pixel) && crate::gpu::dxil::kernel::nv_user_zero_enabled();
    let exact_rcp = crate::gpu::dxil::kernel::exact_rcp_enabled();
    let ps_absent_lane_own = stage != Stage::Pixel || crate::gpu::dxil::kernel::ps_absent_lane_own_enabled();
    let (compact_lds, execz_middle) = split_compute_modes(blob, stage, split_wave64);
    let key = ShaderKey {
        hash: crate::gpu::shader::fnv64(blob),
        stage,
        sampler_base,
        windows,
        split_wave64,
        rt32_mask,
        quad_sample_mask,
        ps_absent_lane_own,
        nv_user_zero,
        intel_workarounds: crate::gpu::dxil::kernel::intel_workarounds_enabled(),
        exact_rcp,
        compact_lds,
        execz_middle,
        cache_dir: cache_dir.to_path_buf(),
    };
    // with `UCL_DIRECT_DXIL` the disk entries live under their own identity (backend tag,
    // direct translator version, routing mode): never mixed with the HLSL path's entries
    let from_disk = || translated::cached_for_ps(cache_dir, blob, stage, sampler_base, windows, split_wave64, rt32_mask, quad_sample_mask, compile_one);
    cached_shader(cache, key, blob, from_disk).map(|shader| shader.as_ref().clone())
}

/// Translations on disk: a console program's (DXIL, static samplers) by its bytes, so a run
/// does not translate again what an earlier run of the same UCL build translated. The DXIL
/// cache is keyed by the generated HLSL, so it needs the translation first: a retail game's
/// ~2 800 programs (611 of more than 10 000 instructions) took its loading threads 0.1 - 0.3 s
/// each at every start. Keyed by two hashes and the length of the bytes, the stage and the
/// translation parameters; translator sources and the DXC toolchain identify compatible builds.
/// `UCL_TRANSLATED_CACHE=0` turns it off.
pub(crate) fn translation_cache_identity() -> u64 { translated::identity() }

pub(crate) fn legacy_translation_cache_identity() -> u64 {
    translated::identity_from_source(env!("UCL_LEGACY_TRANSLATOR_SOURCE_ID"))
}

pub(crate) mod translated {
    use super::{Compiled, Stage};
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    const MAGIC: &[u8; 8] = b"UCLTRAN3";
    const ERR_MAGIC: &[u8; 8] = b"UCLTERR1";
    const MAX_CACHED_ERR_BYTES: usize = 64 * 1024;

    pub(super) fn identity_for(source: &str, toolchain: &str) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for part in ["ucl-translated-cache-v2", source, toolchain] {
            for byte in part.bytes().chain([0]) {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        h | 1
    }

    /// The backend producing an entry: the HLSL path, or `UCL_DIRECT_DXIL` routing (whose
    /// results may also be HLSL fallbacks, so its identity extends the HLSL one).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Backend {
        Hlsl,
        /// direct DXIL for compute + the mesh pass (`=1`)
        DirectCompute,
        /// direct DXIL for VS / PS too (`=all`)
        DirectAll,
    }

    impl Backend {
        pub(super) fn current() -> Self {
            match (crate::gpu::dxil::kernel::enabled(), crate::gpu::dxil::kernel::enabled_graphics()) {
                (_, true) => Backend::DirectAll,
                (true, false) => Backend::DirectCompute,
                _ => Backend::Hlsl,
            }
        }
    }

    /// The direct translator's version: `TRANSLATOR_VERSION` and the hash of its sources (build.rs).
    pub(super) fn direct_version(version: u32, source: &str) -> u64 {
        let id = identity_for(source, &version.to_string());
        single_window_version(id, crate::gpu::dxil::single_window::enabled())
    }

    fn single_window_version(id: u64, enabled: bool) -> u64 {
        if enabled {
            identity_for(&id.to_string(), "single-window-path-v1")
        } else {
            id
        }
    }

    #[cfg(all(test, feature = "t-recomp"))]
    #[test]
    fn single_window_cache_namespaces() {
        let src = env!("UCL_DIRECT_DXIL_SOURCE_ID");
        let v = crate::gpu::dxil::kernel::TRANSLATOR_VERSION;
        let base = identity_for(src, &v.to_string());
        let off = single_window_version(base, false);
        let on = single_window_version(base, true);
        assert_eq!(off, base);
        assert_ne!(off, on);
        for b in [Backend::DirectCompute, Backend::DirectAll] {
            assert_ne!(identity_with("s", "t", b, off), identity_with("s", "t", b, on));
        }
        assert_eq!(identity_with("s", "t", Backend::Hlsl, off), identity_with("s", "t", Backend::Hlsl, on));
        let enabled = std::env::var("UCL_DXIL_SINGLE_WINDOW_PATH").as_deref() == Ok("1");
        assert_eq!(direct_version(v, src), single_window_version(base, enabled));
    }

    /// `identity_for` of `backend`: unchanged for the HLSL path (its entries stay valid),
    /// tagged with the direct translator's version and routing mode otherwise.
    pub(super) fn identity_with(source: &str, toolchain: &str, backend: Backend, direct_version: u64) -> u64 {
        let base = identity_for(source, toolchain);
        let tag = match backend {
            Backend::Hlsl => return base,
            Backend::DirectCompute => "compute",
            Backend::DirectAll => "all",
        };
        identity_tagged(base, tag, direct_version)
    }

    fn identity_tagged(base: u64, tag: &str, direct_version: u64) -> u64 {
        let mut h = base;
        for part in ["ucl-direct-dxil", tag, &direct_version.to_string()] {
            for byte in part.bytes().chain([0]) {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        h | 1
    }

    /// Translation semantics and the DXC DLLs, independent of link metadata and build profile.
    /// Zero means the disk cache is disabled.
    pub(super) fn identity() -> u64 {
        static I: OnceLock<u64> = OnceLock::new();
        *I.get_or_init(|| identity_from_source(env!("UCL_TRANSLATOR_SOURCE_ID")))
    }

    pub(super) fn identity_from_source(source: &str) -> u64 {
        if std::env::var("UCL_TRANSLATED_CACHE").is_ok_and(|v| v == "0") { return 0; }
        let id = identity_with(
            source,
            super::dxc::toolchain_identity(),
            Backend::current(),
            direct_version(crate::gpu::dxil::kernel::TRANSLATOR_VERSION, env!("UCL_DIRECT_DXIL_SOURCE_ID")),
        );
        // `UCL_DIRECT_COMPACT=0` or `1`: the compact form forced off or on is another output
        let id = match crate::gpu::dxil::kernel::compact_mode() {
            Some(on) if Backend::current() != Backend::Hlsl => identity_for(&id.to_string(), if on { "ucl-direct-compact-1" } else { "ucl-direct-compact-0" }),
            _ => id,
        };
        // `UCL_DIRECT_COMPACT_NEST`: a non-default nesting policy changes the compact IR
        let id = match crate::gpu::dxil::kernel::compact_nest_tag() {
            Some(tag) if Backend::current() != Backend::Hlsl => identity_for(&id.to_string(), &tag),
            _ => id,
        };
        let id = if Backend::current() != Backend::Hlsl {
            identity_for(&id.to_string(), &format!("dispatch-split-{}", crate::gpu::dxil::kernel::dispatch_piece_limit()))
        } else { id };
        // `UCL_X_LDS_ORDER=0`: the split wave64 form without its LDS order, in both translators
        let id = if crate::gpu::recomp::emit::lds_order_wanted() { id } else { identity_for(&id.to_string(), "ucl-x-lds-order-0") };
        // `UCL_PER_ACCESS_COHERENT=1`: per-access globallycoherent heap memory views, in both translators
        let id = if crate::gpu::recomp::emit::per_access_coherent_wanted() { identity_for(&id.to_string(), "ucl-per-access-coherent-1") } else { id };
        // `UCL_COHERENT_IMAGES=1`/`all`: global coherent image UAV views and global memory fences,
        // in both translators. `UCL_COHERENT_IMAGES=sync` stays out of the global identity and
        // salts only the selected non-graphics shaders in `effective_identity`.
        let id = if crate::gpu::recomp::emit::coherent_images_mode()
            == crate::gpu::recomp::emit::CoherentImagesMode::All
        {
            identity_for(&id.to_string(), "ucl-coherent-images-1")
        } else {
            id
        };
        // `UCL_PER_LANE=1` (direct compute only): its entries under their own identity
        if Backend::current() != Backend::Hlsl && crate::gpu::recomp::lower_dxil::enabled() {
            identity_for(&id.to_string(), concat!("ucl-per-lane-", env!("UCL_PER_LANE_SOURCE_ID")))
        } else {
            id
        }
    }

    /// a second hash of the bytes, independent of `fnv64`'s
    fn hash2(b: &[u8]) -> u64 {
        b.iter().fold(0x9E37_79B9_7F4A_7C15u64, |h, &x| (h ^ x as u64).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29))
    }

    #[cfg(test)]
    pub(super) fn file(dir: &Path, ident: u64, blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split: bool) -> PathBuf {
        file_for(dir, ident, blob, stage, sampler_base, windows, split, 0)
    }

    #[cfg(test)]
    pub(super) fn file_for(dir: &Path, ident: u64, blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split: bool, rt32_mask: u8) -> PathBuf {
        file_for_ps(dir, ident, blob, stage, sampler_base, windows, split, rt32_mask, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn file_for_ps(dir: &Path, ident: u64, blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split: bool, rt32_mask: u8, quad_sample_mask: bool) -> PathBuf {
        file_for_ps_alo(dir, ident, blob, stage, sampler_base, windows, split, rt32_mask, quad_sample_mask, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn file_for_ps_alo(dir: &Path, ident: u64, blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split: bool, rt32_mask: u8, quad_sample_mask: bool, ps_absent_lane_own: bool) -> PathBuf {
        let rt_suffix = if rt32_mask != 0 { format!("_rt32_{rt32_mask:02x}") } else { String::new() };
        let qm_suffix = if stage == Stage::Pixel && quad_sample_mask { "_qm" } else { "" };
        let alo_suffix = if stage == Stage::Pixel && !ps_absent_lane_own { "_alo0" } else { "" };
        dir.join("translated")
            .join("v2")
            .join(format!("{ident:016x}"))
            .join(format!("{:016x}_{stage:?}_{sampler_base}_{windows}_{}{rt_suffix}{qm_suffix}{alo_suffix}.bin", crate::gpu::shader::fnv64(blob), split as u8))
    }

    fn header(ident: u64, blob: &[u8]) -> Vec<u8> {
        let mut h = MAGIC.to_vec();
        for v in [ident, blob.len() as u64, hash2(blob)] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h
    }

    pub(super) fn load_in(path: &Path, ident: u64, blob: &[u8]) -> Option<Compiled> {
        let b = {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::read(path)
        }.ok()?;
        decode_entry(b, ident, blob)
    }

    pub(super) fn decode_entry(mut b: Vec<u8>, ident: u64, blob: &[u8]) -> Option<Compiled> {
        let head = header(ident, blob);
        let mut r = b.strip_prefix(head.as_slice())?;
        let u32_ = |r: &mut &[u8]| -> Option<u32> {
            let (v, rest) = r.split_first_chunk::<4>()?;
            *r = rest;
            Some(u32::from_le_bytes(*v))
        };
        let ratio = u32_(&mut r)?;
        let dim = u32_(&mut r)?;
        let dispatch_remap = (ratio > 1 && dim < 3).then_some((ratio, dim));
        let n = u32_(&mut r)? as usize;
        if n > r.len() / 17 {
            return None;
        }
        let mut samplers = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            let s = [u32_(&mut r)?, u32_(&mut r)?, u32_(&mut r)?, u32_(&mut r)?];
            let (&cmp, rest) = r.split_first()?;
            r = rest;
            samplers.push((s, cmp != 0));
        }
        let len = u32_(&mut r)? as usize;
        if len == 0 { return None; }
        let (whole, mut rest) = r.split_at_checked(len)?;
        if !super::dxc::valid_dxil_container(whole) { return None; }
        let dispatch_chain = if rest.is_empty() {
            // Keep the file allocation instead of allocating a second payload-sized buffer.
            // Split entries still copy below, so the whole shader does not retain all pieces.
            let start = b.len() - len;
            b.copy_within(start.., 0);
            b.truncate(len);
            return Some(Compiled { dxil: b, samplers, dispatch_chain: None, dispatch_remap });
        } else {
            let dwords_per_group = u32_(&mut rest)?;
            let count = u32_(&mut rest)?;
            if dwords_per_group == 0 || count < 2 || count as usize > rest.len() / 4 { return None; }
            let mut pieces = Vec::new();
            for _ in 0..count {
                let len = u32_(&mut rest)? as usize;
                if len == 0 { return None; }
                let (piece, next) = rest.split_at_checked(len)?;
                if !super::dxc::valid_dxil_container(piece) { return None; }
                pieces.push(piece.to_vec());
                rest = next;
            }
            if !rest.is_empty() { return None; }
            Some(std::sync::Arc::new(crate::gpu::dxil::kernel::DispatchChain { dwords_per_group, pieces }))
        };
        Some(Compiled { dxil: whole.to_vec(), samplers, dispatch_chain, dispatch_remap })
    }

    pub(super) fn store_in(path: &Path, ident: u64, blob: &[u8], c: &Compiled) {
        if !super::dxc::valid_dxil_container(&c.dxil) {
            return;
        }
        let mut b = header(ident, blob);
        let (ratio, dim) = c.dispatch_remap.unwrap_or((1, 0));
        b.extend_from_slice(&ratio.to_le_bytes());
        b.extend_from_slice(&dim.to_le_bytes());
        b.extend_from_slice(&(c.samplers.len() as u32).to_le_bytes());
        for (s, cmp) in &c.samplers {
            s.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
            b.push(*cmp as u8);
        }
        b.extend_from_slice(&(c.dxil.len() as u32).to_le_bytes());
        b.extend_from_slice(&c.dxil);
        if let Some(chain) = &c.dispatch_chain {
            b.extend_from_slice(&chain.dwords_per_group.to_le_bytes());
            b.extend_from_slice(&(chain.pieces.len() as u32).to_le_bytes());
            for piece in &chain.pieces {
                b.extend_from_slice(&(piece.len() as u32).to_le_bytes());
                b.extend_from_slice(piece);
            }
        }
        let Some(dir) = path.parent() else { return };
        let tmp = dir.join(format!("{}.{}.{:?}.tmp", path.file_name().unwrap_or_default().to_string_lossy(), std::process::id(), std::thread::current().id()));
        // written whole, then renamed: a reader never sees half a file
        let written = std::fs::create_dir_all(dir).is_ok() && {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::write(&tmp, &b).is_ok()
        };
        let renamed = written && {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::rename(&tmp, path).is_ok()
        };
        if written && !renamed {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            let _ = std::fs::remove_file(path);
            let retried = {
                let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
                std::fs::rename(&tmp, path).is_ok()
            };
            if !retried {
                let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    fn err_header(ident: u64, blob: &[u8]) -> Vec<u8> {
        let mut h = ERR_MAGIC.to_vec();
        for v in [ident, blob.len() as u64, hash2(blob)] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        h
    }

    fn is_cacheable_error(reason: &str) -> bool {
        if reason.is_empty()
            || reason.len() > MAX_CACHED_ERR_BYTES
            || reason == "DXIL not compiled yet"
        {
            return false;
        }
        // Errors formatted by the lower DXIL cache (`dxc.rs`) are only cacheable when DXC itself
        // deterministically rejected the HLSL (`: dxc: `, excluding internal compiler errors).
        // Transient failures such as OOM (`Compile: ... (0x8007000E)`), invalid DXIL containers,
        // or cross-process mutex lock errors (`DXIL cache: ...`) stay retryable.
        if reason.starts_with("DXIL cache") {
            return reason
                .split_once(": dxc: ")
                .is_some_and(|(_, tail)| !tail.contains("Internal Compiler error:"));
        }
        !reason.contains("dxcompiler.dll not found")
            && !reason.contains("DxcCreateInstance")
            && !reason.contains("is too old")
    }

    pub(super) fn load_err_in(path: &Path, ident: u64, blob: &[u8]) -> Option<String> {
        let b = {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::read(path)
        }.ok()?;
        let head = err_header(ident, blob);
        let rest = b.strip_prefix(head.as_slice())?;
        let (len_bytes, msg_bytes) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len_bytes) as usize;
        if len == 0 || len > MAX_CACHED_ERR_BYTES || msg_bytes.len() != len {
            return None;
        }
        String::from_utf8(msg_bytes.to_vec()).ok()
    }

    pub(super) fn store_err_in(path: &Path, ident: u64, blob: &[u8], reason: &str) {
        if !is_cacheable_error(reason) {
            return;
        }
        let mut b = err_header(ident, blob);
        b.extend_from_slice(&(reason.len() as u32).to_le_bytes());
        b.extend_from_slice(reason.as_bytes());
        let Some(dir) = path.parent() else { return };
        let tmp = dir.join(format!("{}.{}.{:?}.tmp", path.file_name().unwrap_or_default().to_string_lossy(), std::process::id(), std::thread::current().id()));
        let written = std::fs::create_dir_all(dir).is_ok() && {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::write(&tmp, &b).is_ok()
        };
        let renamed = written && {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::rename(&tmp, path).is_ok()
        };
        if written && !renamed {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            let _ = std::fs::remove_file(&tmp);
        }
    }

    /// `cached_rerouted` for a translation that is never rerouted (the tests')
    #[cfg(test)]
    pub(super) fn cached_in(
        dir: &Path,
        ident: u64,
        blob: &[u8],
        stage: Stage,
        sampler_base: u32,
        windows: u32,
        split: bool,
        translate: impl FnOnce() -> Result<Compiled, String>,
    ) -> Result<Compiled, String> {
        if ident == 0 {
            return translate();
        }
        let path = file(dir, ident, blob, stage, sampler_base, windows, split);
        let err_path = path.with_extension("err");
        if let Some(c) = load_in(&path, ident, blob) {
            super::dxc::note_memory_hit();
            return Ok(c);
        }
        if let Some(reason) = load_err_in(&err_path, ident, blob) {
            return Err(reason);
        }
        match translate() {
            Ok(c) => {
                if !super::dxc::valid_dxil_container(&c.dxil) {
                    return Err("translated cache: translator returned an invalid DXIL container".into());
                }
                if err_path.is_file() {
                    let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
                    let _ = std::fs::remove_file(&err_path);
                }
                store_in(&path, ident, blob, &c);
                Ok(c)
            }
            Err(reason) => {
                if !super::dxc::cached_only_missed() && is_cacheable_error(&reason) {
                    store_err_in(&err_path, ident, blob, &reason);
                }
                Err(reason)
            }
        }
    }

    /// `translate` through the disk (`identity()` zero: not used). An enormous compute program
    /// the direct translator made (`translate` says so) is kept under `rerouted_identity`, which
    /// follows that translator's version: the HLSL path's identity does not.
    #[cfg(test)]
    pub(super) fn cached(
        dir: &Path,
        blob: &[u8],
        stage: Stage,
        sampler_base: u32,
        windows: u32,
        split: bool,
        translate: impl FnOnce() -> Result<(Compiled, bool), String>,
    ) -> Result<Compiled, String> {
        cached_for(dir, blob, stage, sampler_base, windows, split, 0, translate)
    }

    /// Partitions translated disk cache identities for graphics stages when the NVIDIA
    /// `IO_USER_ZERO` workaround is active so NVIDIA and non-NVIDIA DXIL never cross-pollute.
    /// Compute, mesh, and geometry stages are unaffected.
    pub(super) fn graphics_ident(ident: u64, stage: Stage, nv_user_zero: bool) -> u64 {
        if ident != 0 && nv_user_zero && matches!(stage, Stage::Vertex | Stage::Pixel) {
            identity_for(&format!("{ident:016x}"), "ucl-nv-user-zero-1")
        } else {
            ident
        }
    }

    /// Intel-specific lowering affects all stages, including HLSL and rerouted direct DXIL.
    pub(super) fn intel_ident(ident: u64, enabled: bool) -> u64 {
        if ident != 0 && enabled {
            identity_for(&format!("{ident:016x}"), "ucl-intel-workarounds-1")
        } else {
            ident
        }
    }

    /// Partitions translated disk cache identities when FP64 `exact_rcp` is disabled
    /// (e.g. non-NVIDIA adapters without `UCL_EXACT_RCP=1`) so non-FP64 and FP64 DXIL
    /// entries never cross-pollute across adapters sharing a `translated/v2` cache.
    pub(super) fn exact_rcp_ident(ident: u64, exact_rcp: bool) -> u64 {
        if ident != 0 && !exact_rcp {
            identity_for(&format!("{ident:016x}"), "ucl-exact-rcp-0")
        } else {
            ident
        }
    }

    /// Partitions translated disk cache identities for `quad_sample_mask = true` pixel shaders so
    /// specialized `#142` quad-mask variants never cross-pollute default Early-Z pixel shaders.
    pub(super) fn quad_mask_ident(ident: u64, stage: Stage, quad_sample_mask: bool) -> u64 {
        if ident != 0 && stage == Stage::Pixel && quad_sample_mask {
            identity_for(&format!("{ident:016x}"), "ucl-ps-quad-sample-mask-1")
        } else {
            ident
        }
    }

    /// Partitions translated disk cache identities when `UCL_PS_ABSENT_LANE_OWN=0` disables the
    /// default own-value fallback for empty partner quads in pixel shaders.
    pub(super) fn ps_absent_lane_own_ident(ident: u64, stage: Stage, ps_absent_lane_own: bool) -> u64 {
        if ident != 0 && stage == Stage::Pixel && !ps_absent_lane_own {
            identity_for(&format!("{ident:016x}"), "ucl-ps-absent-lane-own-0")
        } else {
            ident
        }
    }

    pub(super) fn cached_for(
        dir: &Path,
        blob: &[u8],
        stage: Stage,
        sampler_base: u32,
        windows: u32,
        split: bool,
        rt32_mask: u8,
        translate: impl FnOnce() -> Result<(Compiled, bool), String>,
    ) -> Result<Compiled, String> {
        cached_for_ps(dir, blob, stage, sampler_base, windows, split, rt32_mask, false, translate)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cached_for_ps(
        dir: &Path,
        blob: &[u8],
        stage: Stage,
        sampler_base: u32,
        windows: u32,
        split: bool,
        rt32_mask: u8,
        quad_sample_mask: bool,
        translate: impl FnOnce() -> Result<(Compiled, bool), String>,
    ) -> Result<Compiled, String> {
        let nv_user_zero = matches!(stage, Stage::Vertex | Stage::Pixel)
            && crate::gpu::dxil::kernel::nv_user_zero_enabled();
        let exact_rcp = crate::gpu::dxil::kernel::exact_rcp_enabled();
        let base = intel_ident(identity(), crate::gpu::dxil::kernel::intel_workarounds_enabled());
        let ident = quad_mask_ident(
            exact_rcp_ident(graphics_ident(base, stage, nv_user_zero), exact_rcp),
            stage,
            quad_sample_mask,
        );
        cached_rerouted_for_ps(dir, ident, direct_output(), blob, stage, sampler_base, windows, split, rt32_mask, quad_sample_mask, translate)
    }

    /// What the direct translator's output depends on besides the HLSL path's identity: its
    /// version and sources, compact dispatch policy, the split target, the per-lane form (`direct_compute`).
    fn direct_output() -> u64 {
        static D: OnceLock<u64> = OnceLock::new();
        *D.get_or_init(|| {
            direct_output_identity(
                crate::gpu::dxil::kernel::compact_nest_tag().as_deref(),
                crate::gpu::dxil::kernel::dispatch_piece_limit(),
            )
        })
    }

    pub(super) fn direct_output_identity(nest_tag: Option<&str>, split_limit: usize) -> u64 {
        let id = direct_version(crate::gpu::dxil::kernel::TRANSLATOR_VERSION, env!("UCL_DIRECT_DXIL_SOURCE_ID"));
        let id = match crate::gpu::dxil::kernel::compact_mode() {
            Some(on) => identity_for(&id.to_string(), if on { "ucl-direct-compact-1" } else { "ucl-direct-compact-0" }),
            None => id,
        };
        let id = match nest_tag {
            Some(tag) => identity_for(&id.to_string(), tag),
            None => id,
        };
        let id = identity_for(&id.to_string(), &format!("dispatch-split-{split_limit}"));
        if crate::gpu::recomp::lower_dxil::enabled() {
            identity_for(&id.to_string(), concat!("ucl-per-lane-", env!("UCL_PER_LANE_SOURCE_ID")))
        } else {
            id
        }
    }

    /// The identity of `ident`'s entries the direct translator (`direct`: `direct_output`) made
    /// in its place (`pso::enormous`).
    pub(super) fn rerouted_identity(ident: u64, direct: u64) -> u64 {
        identity_for(&format!("{ident:016x}"), &format!("ucl-enormous-direct-{direct:016x}"))
    }

    #[cfg(test)]
    pub(super) fn cached_rerouted(
        dir: &Path,
        ident: u64,
        direct: u64,
        blob: &[u8],
        stage: Stage,
        sampler_base: u32,
        windows: u32,
        split: bool,
        translate: impl FnOnce() -> Result<(Compiled, bool), String>,
    ) -> Result<Compiled, String> {
        cached_rerouted_for_ps(dir, ident, direct, blob, stage, sampler_base, windows, split, 0, false, translate)
    }

    pub(super) fn effective_identity_with(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        native_16bit_wanted: bool,
        shader_uses_native_16bit: bool,
    ) -> u64 {
        if ident != 0
            && matches!(stage, Stage::Compute | Stage::Mesh | Stage::Vertex | Stage::Pixel)
            && direct_backend
            && native_16bit_wanted
            && shader_uses_native_16bit
        {
            identity_for(&ident.to_string(), "ucl-native-16bit-store-1")
        } else {
            ident
        }
    }

    #[cfg(test)]
    pub(super) fn effective_identity_with_flags(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        native_16bit_wanted: bool,
        shader_uses_native_16bit: bool,
        uniform_mem_handles: bool,
    ) -> u64 {
        effective_identity_with_all_flags(
            ident,
            stage,
            direct_backend,
            native_16bit_wanted,
            shader_uses_native_16bit,
            uniform_mem_handles,
            false,
        )
    }

    pub(super) fn effective_identity_with_all_flags(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        native_16bit_wanted: bool,
        shader_uses_native_16bit: bool,
        uniform_mem_handles: bool,
        x64_lds_mask_demand: bool,
    ) -> u64 {
        let mut out = effective_identity_with(
            ident,
            stage,
            direct_backend,
            native_16bit_wanted,
            shader_uses_native_16bit,
        );
        if out != 0
            && matches!(stage, Stage::Compute | Stage::Mesh)
            && direct_backend
            && uniform_mem_handles
        {
            out = identity_for(&out.to_string(), "ucl-uniform-mem-handles-2");
        }
        if out != 0 && matches!(stage, Stage::Compute | Stage::Mesh) && direct_backend && x64_lds_mask_demand {
            out = identity_for(&out.to_string(), "ucl-x64-lds-mask-demand-2");
        }
        out
    }

    pub(super) fn effective_identity_with_pure_lane(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        native_16bit_wanted: bool,
        shader_uses_native_16bit: bool,
        uniform_mem_handles: bool,
        x64_lds_mask_demand: bool,
        x64_pure_lane_w32: bool,
    ) -> u64 {
        let mut out = effective_identity_with_all_flags(
            ident,
            stage,
            direct_backend,
            native_16bit_wanted,
            shader_uses_native_16bit,
            uniform_mem_handles,
            x64_lds_mask_demand,
        );
        if out != 0 && stage == Stage::Compute && direct_backend && x64_pure_lane_w32 {
            out = identity_for(&out.to_string(), "ucl-x64-pure-lane-w32-3");
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn effective_identity_with_coherent_sync(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        native_16bit_wanted: bool,
        shader_uses_native_16bit: bool,
        uniform_mem_handles: bool,
        x64_lds_mask_demand: bool,
        x64_pure_lane_w32: bool,
        coherent_images_sync: bool,
    ) -> u64 {
        let mut out = effective_identity_with_pure_lane(
            ident,
            stage,
            direct_backend,
            native_16bit_wanted,
            shader_uses_native_16bit,
            uniform_mem_handles,
            x64_lds_mask_demand,
            x64_pure_lane_w32,
        );
        if out != 0 && !matches!(stage, Stage::Vertex | Stage::Pixel) && coherent_images_sync {
            out = identity_for(&out.to_string(), "ucl-coherent-images-sync");
        }
        out
    }

    pub(crate) fn salt_byte_store_check(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        wanted: bool,
        shader_uses_subdword_store: bool,
    ) -> u64 {
        if ident != 0
            && matches!(stage, Stage::Vertex | Stage::Pixel | Stage::Compute | Stage::Mesh)
            && direct_backend
            && wanted
            && shader_uses_subdword_store
        {
            identity_for(&ident.to_string(), "ucl-byte-store-check-3")
        } else {
            ident
        }
    }

    pub(super) fn salt_x64_global_waitcnt_order(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        x64_global_waitcnt_order: bool,
    ) -> u64 {
        if ident != 0
            && matches!(stage, Stage::Compute | Stage::Mesh)
            && direct_backend
            && x64_global_waitcnt_order
        {
            identity_for(&ident.to_string(), "ucl-x64-global-waitcnt-order-1")
        } else {
            ident
        }
    }

    pub(super) fn salt_wave_uniform_handles(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        uniform_mem_handles: bool,
        wave_uniform_handles: bool,
    ) -> u64 {
        if ident != 0
            && matches!(stage, Stage::Compute | Stage::Mesh)
            && direct_backend
            && uniform_mem_handles
            && wave_uniform_handles
        {
            identity_for(&ident.to_string(), "ucl-wave-uniform-handles-1")
        } else {
            ident
        }
    }

    pub(super) fn salt_x64_uniform_barrier_sync(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        x64_uniform_barrier_sync: bool,
        shader_has_s_barrier: bool,
    ) -> u64 {
        if ident != 0
            && stage == Stage::Compute
            && direct_backend
            && x64_uniform_barrier_sync
            && shader_has_s_barrier
        {
            identity_for(&ident.to_string(), "ucl-x64-uniform-barrier-sync-1")
        } else {
            ident
        }
    }

    pub(super) fn salt_x64_partner_present_verified(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        x64_partner_present_verified: bool,
    ) -> u64 {
        if ident != 0
            && matches!(stage, Stage::Compute | Stage::Mesh)
            && direct_backend
            && !x64_partner_present_verified
        {
            identity_for(&ident.to_string(), "ucl-x64-partner-present-off-1")
        } else {
            ident
        }
    }

    pub(super) fn salt_x64_compute_linearize(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        x64_compute_linearize: bool,
    ) -> u64 {
        if ident != 0 && stage == Stage::Compute && direct_backend && x64_compute_linearize {
            identity_for(&ident.to_string(), "ucl-x64-compute-linearize-1")
        } else {
            ident
        }
    }

    pub(super) fn salt_two_pass_mesh_preclear_nan(
        ident: u64,
        stage: Stage,
        direct_backend: bool,
        two_pass_mesh_preclear_nan: bool,
    ) -> u64 {
        if ident != 0 && stage == Stage::Mesh && direct_backend && !two_pass_mesh_preclear_nan {
            identity_for(&ident.to_string(), "ucl-two-pass-mesh-preclear-nan-off-1")
        } else {
            ident
        }
    }

    pub(super) fn salt_compute_follow_samplers(
        ident: u64,
        stage: Stage,
        compute_follow_samplers: bool,
    ) -> u64 {
        if ident != 0
            && matches!(stage, Stage::Compute | Stage::Mesh)
            && compute_follow_samplers
        {
            identity_for(&ident.to_string(), "ucl-compute-follow-samplers-1")
        } else {
            ident
        }
    }

    /// Per-shader cache identity: keeps the base `ident` (preserving warm translated DXIL and
    /// driver PSO caches) unless a selective opt-in translator switch affects this shader.
    pub(super) fn effective_identity(ident: u64, blob: &[u8], stage: Stage) -> u64 {
        let direct = match stage {
            Stage::Vertex | Stage::Pixel => Backend::current() == Backend::DirectAll,
            _ => Backend::current() != Backend::Hlsl,
        };
        effective_identity_for(ident, blob, stage, direct)
    }

    pub(super) fn effective_identity_for(ident: u64, blob: &[u8], stage: Stage, direct: bool) -> u64 {
        let hw_16 = match stage {
            Stage::Vertex => Some(4),
            Stage::Pixel => Some(5),
            Stage::Compute => Some(6),
            Stage::Mesh => Some(7),
            Stage::Geometry => None,
        };
        let wanted_16 = ident != 0
            && hw_16.is_some()
            && direct
            && crate::gpu::recomp::emit::native_16bit_store_wanted();
        let uses_16 = wanted_16
            && hw_16.is_some_and(|hw| {
                if hw == 6 {
                    if let Some(f) = super::fspx(blob) {
                        return crate::gpu::dxil::code_uses_native_16bit_store(f.code);
                    }
                }
                crate::gpu::dxil::stage_blob_uses_native_16bit_store(blob, hw)
            });
        let uniform = crate::gpu::recomp::emit::uniform_mem_handles_wanted();
        let wave_uniform = crate::gpu::recomp::emit::wave_uniform_handles_wanted();
        let lds_mask = crate::gpu::recomp::emit::x64_lds_mask_demand_wanted();
        let global_waitcnt = crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted();
        let uniform_barrier_sync = crate::gpu::recomp::emit::x64_uniform_barrier_sync_wanted();
        let partner_present_verified = crate::gpu::recomp::emit::x64_partner_present_verified_wanted();
        let compute_linearize = crate::gpu::recomp::emit::x64_compute_linearize_wanted();
        let two_pass_mesh_preclear_nan = crate::gpu::recomp::emit::two_pass_mesh_preclear_nan_wanted();
        let compute_follow_samplers = crate::gpu::recomp::compute_follow_samplers_wanted();
        let has_s_barrier = ident != 0
            && stage == Stage::Compute
            && direct
            && uniform_barrier_sync
            && super::compute_blob_has_s_barrier(blob);
        let pure_lane = ident != 0
            && stage == Stage::Compute
            && direct
            && crate::gpu::recomp::emit::x64_pure_lane_w32_wanted()
            && super::compute_blob_uses_pure_lane_split(blob);
        let coherent_sync = ident != 0
            && !matches!(stage, Stage::Vertex | Stage::Pixel)
            && crate::gpu::recomp::emit::coherent_images_mode()
                == crate::gpu::recomp::emit::CoherentImagesMode::Sync
            && super::blob_needs_selective_coherent_images(blob, stage);
        let out = effective_identity_with_coherent_sync(
            ident,
            stage,
            direct,
            wanted_16,
            uses_16,
            uniform,
            lds_mask,
            pure_lane,
            coherent_sync,
        );
        let out = salt_x64_global_waitcnt_order(out, stage, direct, global_waitcnt);
        let wanted_bsc = ident != 0
            && hw_16.is_some()
            && direct
            && crate::gpu::recomp::emit::byte_store_check_wanted();
        let uses_subdword = wanted_bsc
            && hw_16.is_some_and(|hw| {
                if hw == 6 {
                    if let Some(f) = super::fspx(blob) {
                        return crate::gpu::dxil::code_uses_subdword_store(f.code);
                    }
                }
                crate::gpu::dxil::stage_blob_uses_subdword_store(blob, hw)
            });
        let out = salt_byte_store_check(out, stage, direct, wanted_bsc, uses_subdword);
        let out = salt_wave_uniform_handles(out, stage, direct, uniform, wave_uniform);
        let out = salt_x64_uniform_barrier_sync(out, stage, direct, uniform_barrier_sync, has_s_barrier);
        let out = salt_x64_partner_present_verified(out, stage, direct, partner_present_verified);
        let out = salt_x64_compute_linearize(out, stage, direct, compute_linearize);
        let out = salt_two_pass_mesh_preclear_nan(out, stage, direct, two_pass_mesh_preclear_nan);
        let mut out = salt_compute_follow_samplers(out, stage, compute_follow_samplers);
        if out != 0 && stage == Stage::Pixel && direct {
            if !crate::gpu::dxil::ps_uniform_handles_enabled() {
                out = identity_for(&out.to_string(), "ucl-ps-uniform-handles-off-1");
            }
            if !crate::gpu::dxil::ps_early_z_enabled() {
                out = identity_for(&out.to_string(), "ucl-ps-early-z-off-1");
            }
            if !crate::gpu::dxil::ps_fast_f16_rtz_enabled() {
                out = identity_for(&out.to_string(), "ucl-ps-fast-f16-rtz-off-1");
            }
            if !crate::gpu::dxil::ps_direct_mrt_export_enabled() {
                out = identity_for(&out.to_string(), "ucl-ps-direct-mrt-export-off-1");
            }
            if !crate::gpu::dxil::ps_fast_mul_legacy_enabled() {
                out = identity_for(&out.to_string(), "ucl-ps-fast-mul-legacy-off-1");
            }
            if crate::gpu::dxil::ps_hoist_loop_handles_enabled() {
                out = identity_for(&out.to_string(), "ucl-ps-hoist-loop-handles-1");
            }
        }
        out
    }

    pub(super) fn x64_execz_middle_identity(ident: u64, active: bool) -> u64 {
        if ident == 0 || !active {
            return ident;
        }
        identity_for(&ident.to_string(), concat!("ucl-x64-execz-middle-v1-", env!("UCL_DIRECT_DXIL_SOURCE_ID")))
    }

    pub(super) fn compact_lds_identity(ident: u64, active: bool) -> u64 {
        if ident == 0 || !active {
            return ident;
        }
        identity_for(&ident.to_string(), concat!("ucl-x64-proven-lds-v2-", env!("UCL_DIRECT_DXIL_SOURCE_ID")))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cached_rerouted_for_ps(
        dir: &Path,
        ident: u64,
        direct: u64,
        blob: &[u8],
        stage: Stage,
        sampler_base: u32,
        windows: u32,
        split: bool,
        rt32_mask: u8,
        quad_sample_mask: bool,
        translate: impl FnOnce() -> Result<(Compiled, bool), String>,
    ) -> Result<Compiled, String> {
        if ident == 0 {
            return translate().map(|(c, _)| c);
        }
        let (compact, execz_middle) = super::split_compute_modes(blob, stage, split);
        let ident = compact_lds_identity(effective_identity(ident, blob, stage), compact);
        let rerouted_direct = compact_lds_identity(effective_identity_for(direct, blob, stage, true), compact);
        // Salting both routes also isolates cached failures and complete dispatch-chain records.
        let ident = x64_execz_middle_identity(ident, execz_middle);
        let rerouted_direct = x64_execz_middle_identity(rerouted_direct, execz_middle);
        let ps_absent_lane_own = stage != Stage::Pixel || crate::gpu::dxil::kernel::ps_absent_lane_own_enabled();
        let ident = ps_absent_lane_own_ident(ident, stage, ps_absent_lane_own);
        let rerouted_direct = ps_absent_lane_own_ident(rerouted_direct, stage, ps_absent_lane_own);
        let rerouted = rerouted_identity(ident, rerouted_direct);
        for id in [ident, rerouted] {
            if let Some(c) = load_in(&file_for_ps_alo(dir, id, blob, stage, sampler_base, windows, split, rt32_mask, quad_sample_mask, ps_absent_lane_own), id, blob) {
                super::dxc::note_memory_hit();
                if stage == Stage::Compute {
                    super::note_compute_path(
                        blob,
                        match (id == rerouted, Backend::current()) {
                            (true, _) => "direct DXIL (its HLSL is enormous), from the translated cache",
                            (false, Backend::Hlsl) => "HLSL, from the translated cache",
                            (false, _) => "direct DXIL or its HLSL fallback (UCL_DIRECT_DXIL), from the translated cache",
                        },
                    );
                }
                return Ok(c);
            }
        }
        let err_path = file_for_ps_alo(dir, rerouted, blob, stage, sampler_base, windows, split, rt32_mask, quad_sample_mask, ps_absent_lane_own).with_extension("err");
        if let Some(reason) = load_err_in(&err_path, rerouted, blob) {
            return Err(reason);
        }
        match translate() {
            Ok((c, direct)) => {
                if err_path.is_file() {
                    let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
                    let _ = std::fs::remove_file(&err_path);
                }
                let id = if direct { rerouted } else { ident };
                store_in(&file_for_ps_alo(dir, id, blob, stage, sampler_base, windows, split, rt32_mask, quad_sample_mask, ps_absent_lane_own), id, blob, &c);
                Ok(c)
            }
            Err(reason) => {
                if !super::dxc::cached_only_missed() && is_cacheable_error(&reason) {
                    store_err_in(&err_path, rerouted, blob, &reason);
                }
                Err(reason)
            }
        }
    }
}

/// A compute program whose HLSL DXC would compile unoptimised (`dxc::UNOPTIMISED_ABOVE`)
/// goes to the direct DXIL translator. A retail title's fully unrolled probe pass (88 863
/// instructions): 30 MB of HLSL, 29 MB of DXIL at -O0 (14.7 MB at -O1 after 10 min of DXC),
/// which the NVIDIA driver did not finish compiling at 40 GB; its direct DXIL is 4.3 MB and
/// the driver builds it in 5 min within 6 GB.
fn enormous(stage: Stage, hlsl_len: usize) -> bool {
    stage == Stage::Compute && hlsl_len > dxc::UNOPTIMISED_ABOVE
}

// Changes here, in `fspx`, or in `console_translation` that alter the cached result must bump
// `TRANSLATION_GLUE_REVISION` in build.rs; cache serialization changes need not bump it.
/// The program's DXIL, and whether it is an `enormous` one the direct translator made (its
/// disk cache entry then follows that translator's version: `translated::cached`).
fn compile_console_shader(blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split_wave64: bool, rt32_mask: u8, quad_sample_mask: bool) -> Result<(Compiled, bool), String> {
    // `UCL_DEBUG_CS_SUB` names this compute shader: the HLSL path, whatever its size
    let cs_subs = cs_subs(blob, stage);
    // `UCL_DIRECT_DXIL=1`: compute shaders through the direct DXIL translator, the HLSL path
    // for what it cannot translate yet
    if stage == Stage::Compute && cs_subs.is_none() && crate::gpu::dxil::kernel::enabled() {
        defer_direct_compute()?;
        match direct_compute(blob, sampler_base, windows, split_wave64) {
            Ok(c) => {
                crate::gpu::dxil::coverage::record_translated("CS");
                note_compute_path(blob, "direct DXIL (UCL_DIRECT_DXIL)");
                return Ok((c, false));
            }
            Err(e) => {
                note_tgsm_overflow_if_any("CS", crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Direct, &e);
                direct_fallback("CS", &e);
            }
        }
    }
    // a huge compute program through the direct translator also with `UCL_DIRECT_DXIL=0`:
    // the driver compiles its container 3 - 6x faster than DXC's (`huge_direct_min`)
    if stage == Stage::Compute && !crate::gpu::dxil::kernel::enabled() {
        if let Some(min) = huge_direct_min() {
            defer_direct_compute()?;
            match direct_compute(blob, sampler_base, windows, split_wave64) {
                Ok(c) if c.dxil.len() >= min => {
                    crate::xlog_info!("[SHADER] huge compute program {:016x}: direct DXIL ({} B)", crate::gpu::shader::fnv64(blob), c.dxil.len());
                    return Ok((c, true));
                }
                Ok(_) => {}
                Err(e) => {
                    note_tgsm_overflow_if_any("CS", crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Direct, &e);
                    crate::xlog_info!("[SHADER] huge-program direct DXIL unavailable: {}", e.lines().next().unwrap_or(""));
                }
            }
        }
    }
    // `UCL_DIRECT_DXIL=all`: vertex / pixel shaders too (not with the PS debug hooks below)
    let ps_debug = stage == Stage::Pixel
        && (debug_color(blob).is_some() || ["UCL_DEBUG_LOD0", "UCL_DEBUG_PS_SUB", "UCL_DEBUG_PS_EXPR"].iter().any(|v| std::env::var_os(v).is_some()));
    if matches!(stage, Stage::Vertex | Stage::Pixel) && !ps_debug && crate::gpu::dxil::kernel::enabled_graphics() {
        if dxc::defer() {
            return Err("DXIL not compiled yet".into());
        }
        match direct_graphics(blob, stage, sampler_base, windows, split_wave64, rt32_mask, quad_sample_mask) {
            Ok(c) => {
                crate::gpu::dxil::coverage::record_translated(if stage == Stage::Vertex { "VS" } else { "PS" });
                return Ok((c, false));
            }
            Err(e) => direct_fallback(if stage == Stage::Vertex { "VS" } else { "PS" }, &e),
        }
    }
    let (mut t, profile) = match console_translation_with_ps(blob, stage, sampler_base, windows, split_wave64, false, rt32_mask, quad_sample_mask) {
        Ok(v) => v,
        Err(e) => {
            note_tgsm_overflow_if_any(stage_tag(stage), crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Hlsl, &e);
            return Err(e);
        }
    };
    if cs_subs.is_none() && enormous(stage, t.hlsl.len()) && !crate::gpu::dxil::kernel::enabled() {
        if dxc::defer() {
            return Err("DXIL not compiled yet".into());
        }
        match direct_compute(blob, sampler_base, windows, split_wave64) {
            Ok(c) => {
                crate::xlog_info!(
                    "[SHADER] {:016x}: {} KB of HLSL would compile unoptimised – direct DXIL instead ({} KB)",
                    crate::gpu::shader::fnv64(blob),
                    t.hlsl.len() >> 10,
                    c.dxil.len() >> 10
                );
                note_compute_path(blob, "direct DXIL (its HLSL is enormous)");
                return Ok((c, true));
            }
            Err(e) => {
                note_tgsm_overflow_if_any("CS", crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Direct, &e);
                direct_fallback("CS", &e);
            }
        }
    }
    let mut edited = false;
    if let Some([r, g, b]) = (stage == Stage::Pixel).then(|| debug_color(blob)).flatten() {
        t.hlsl = t.hlsl.replacen("    return xo;\n}", &format!("    xo.t0 = float4({r:.3}, {g:.3}, {b:.3}, 1.0);\n    return xo;\n}}"), 1);
        edited = true;
    }
    // `UCL_DEBUG_LOD0=hash,…`: those pixel shaders sample at LOD 0 instead of with implicit
    // derivatives – tells derivative (helper lane) trouble apart from the rest
    if stage == Stage::Pixel && std::env::var("UCL_DEBUG_LOD0").is_ok_and(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).any(|h| h == crate::gpu::shader::fnv64(blob))) {
        t.hlsl = sample_at_lod0(&t.hlsl);
        edited = true;
    }
    // `UCL_DEBUG_PS_SUB=hash:from=>to||from=>to…` (one pixel shader): every `from` in its HLSL
    // becomes `to`
    if let Some(v) = (stage == Stage::Pixel).then(|| std::env::var("UCL_DEBUG_PS_SUB").ok()).flatten() {
        if let Some(subs) = debug_subs(&v, crate::gpu::shader::fnv64(blob)) {
            apply_debug_subs(&mut t.hlsl, &subs, "UCL_DEBUG_PS_SUB");
            edited = true;
        }
    }
    if let Some(subs) = &cs_subs {
        apply_debug_subs(&mut t.hlsl, subs, "UCL_DEBUG_CS_SUB");
        edited = true;
    }
    // `UCL_DEBUG_PS_EXPR=hash:expression` (one pixel shader): its target 0 gets that HLSL
    // expression, e.g. `float4(xi.a1.rgb, 1)` – an input or a register made visible
    if let Some(expr) = (stage == Stage::Pixel).then(|| std::env::var("UCL_DEBUG_PS_EXPR").ok()).flatten().and_then(|v| {
        let (h, e) = v.split_once(':')?;
        (u64::from_str_radix(h.trim(), 16).ok()? == crate::gpu::shader::fnv64(blob)).then(|| e.to_string())
    }) {
        t.hlsl = t.hlsl.replacen("    if (!ucl_live) discard;\n    return xo;\n}", &format!("    xo.t0 = {expr};\n    return xo;\n}}"), 1);
        edited = true;
    }
    let dxil = if edited {
        dxc::compile_cached_in(&dxc::cache_dir(), &t.hlsl, "main", profile)
    } else {
        dxc::compile_cached(&t.hlsl, "main", profile)
    }?.0;
    if stage == Stage::Compute {
        note_compute_path(blob, if cs_subs.is_some() { "HLSL, with UCL_DEBUG_CS_SUB" } else { "HLSL" });
    }
    Ok((Compiled { dispatch_chain: None, dxil, samplers: t.static_samplers, dispatch_remap: t.dispatch_remap }, false))
}

/// `UCL_DEBUG_PS_SUB` / `UCL_DEBUG_CS_SUB` = `hash:from=>to||from=>to…` (a dump hash, hex): the
/// (from, to) pairs when `hash` is `wanted`; None for another shader or a value of another form.
/// A part without `=>` is left out.
fn debug_subs(v: &str, wanted: u64) -> Option<Vec<(String, String)>> {
    let (h, rest) = v.split_once(':')?;
    (u64::from_str_radix(h.trim(), 16).ok()? == wanted).then(|| rest.split("||").filter_map(|s| s.split_once("=>")).map(|(f, t)| (f.to_string(), t.to_string())).collect())
}

/// Every `from` of `subs` in `hlsl` becomes its `to`, one log line each with the occurrences.
fn apply_debug_subs(hlsl: &mut String, subs: &[(String, String)], switch: &str) {
    for (from, to) in subs {
        let n = hlsl.matches(from.as_str()).count();
        crate::xlog_info!("[SHADER] {switch}: {n} occurrence(s) of {from:?} replaced");
        *hlsl = hlsl.replace(from.as_str(), to);
    }
}

/// `UCL_DEBUG_CS_SUB=hash:from=>to||from=>to…` (one compute shader, by its dump hash): every
/// `from` in its HLSL becomes `to`. That shader takes the HLSL path (not direct DXIL, however
/// large) and none of the caches of its console bytes (`console_to_dxil_in`); other compute
/// shaders are not changed. The pairs for `blob`, if it is the one.
fn cs_subs(blob: &[u8], stage: Stage) -> Option<Vec<(String, String)>> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    let v = V.get_or_init(|| std::env::var("UCL_DEBUG_CS_SUB").ok()).as_deref()?;
    (stage == Stage::Compute).then(|| debug_subs(v, crate::gpu::shader::fnv64(blob))).flatten()
}

/// How each compute program (by dump hash) was translated last in this process (`compute_path`)
static COMPUTE_PATHS: Mutex<Option<HashMap<u64, &'static str>>> = Mutex::new(None);

fn note_compute_path(blob: &[u8], path: &'static str) {
    COMPUTE_PATHS.lock().unwrap().get_or_insert_with(HashMap::new).insert(crate::gpu::shader::fnv64(blob), path);
}

/// The path that made the DXIL of the compute program of dump hash `hash` in this process (HLSL,
/// direct DXIL, from the translated cache): None when it was not translated here.
pub fn compute_path(hash: u64) -> Option<&'static str> {
    COMPUTE_PATHS.lock().unwrap().as_ref()?.get(&hash).copied()
}

/// Every `X_T.Sample(args)` of generated HLSL as `X_T.SampleLevel(args, 0.0f)`.
fn sample_at_lod0(hlsl: &str) -> String {
    let mut out = String::with_capacity(hlsl.len());
    let mut rest = hlsl;
    while let Some(at) = rest.find("_T.Sample(") {
        let open = at + "_T.Sample(".len();
        out.push_str(&rest[..at]);
        out.push_str("_T.SampleLevel(");
        let mut depth = 1;
        let mut end = open;
        for (k, ch) in rest[open..].char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + k;
                        break;
                    }
                }
                _ => {}
            }
        }
        out.push_str(&rest[open..end]);
        out.push_str(", 0.0f)");
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

/// `UCL_DEBUG_MAGENTA=hash[:rrggbb],…` (dump hashes, hex; magenta without a colour): those
/// pixel shaders write that opaque colour to target 0 wherever they run – where a draw lands,
/// told apart from what it shades (a colour per shader: which one drew a pixel).
fn debug_color(blob: &[u8]) -> Option<[f32; 3]> {
    static S: std::sync::OnceLock<Vec<(u64, [f32; 3])>> = std::sync::OnceLock::new();
    let wanted = S.get_or_init(|| {
        std::env::var("UCL_DEBUG_MAGENTA")
            .unwrap_or_default()
            .split(',')
            .filter_map(|item| {
                let item = item.trim();
                let (h, c) = item.split_once(':').unwrap_or((item, "ff00ff"));
                let c = u32::from_str_radix(c, 16).ok()?;
                let ch = |shift: u32| ((c >> shift) & 0xFF) as f32 / 255.0;
                Some((u64::from_str_radix(h, 16).ok()?, [ch(16), ch(8), ch(0)]))
            })
            .collect()
    });
    let h = crate::gpu::shader::fnv64(blob);
    wanted.iter().find(|(w, _)| *w == h).map(|(_, c)| *c)
}

/// The HLSL (and its DXC profile) `console_to_dxil` compiles.
pub fn console_to_hlsl(blob: &[u8], stage: Stage) -> Result<(String, &'static str), String> {
    console_translation(blob, stage, 0, mem_windows(), false, false).map(|(t, p)| (t.hlsl, p))
}

/// Upper entry cap for `ShaderCache` (the 64 MiB byte limit is the primary bound; a retail game
/// has ~2 800 unique shaders across ~58 000 PSOs, so a 128-entry cap thrashed RAM to disk).
const SHADER_CACHE_MAX_ENTRIES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ShaderKey {
    hash: u64,
    stage: Stage,
    sampler_base: u32,
    windows: u32,
    split_wave64: bool,
    rt32_mask: u8,
    quad_sample_mask: bool,
    ps_absent_lane_own: bool,
    nv_user_zero: bool,
    intel_workarounds: bool,
    exact_rcp: bool,
    compact_lds: bool,
    execz_middle: bool,
    cache_dir: PathBuf,
}

struct ShaderEntry {
    key: ShaderKey,
    blob: Vec<u8>,
    shader: Arc<Compiled>,
    gen: u64,
}

impl ShaderEntry {
    fn bytes(&self) -> usize {
        self.blob.len()
            + self.key.cache_dir.capacity()
            + self.shader.dxil.capacity()
            + self.shader.dispatch_chain.as_ref().map_or(0, |chain| chain.pieces.iter().map(Vec::capacity).sum())
            + self.shader.samplers.capacity() * std::mem::size_of::<StaticSampler>()
    }
}

struct ShaderCache {
    entries: HashMap<u64, ShaderEntry>,
    by_key: HashMap<ShaderKey, Vec<u64>>,
    lru: VecDeque<(u64, u64)>,
    next_id: u64,
    next_gen: u64,
    bytes: usize,
    limit: usize,
}

impl ShaderCache {
    fn new(limit: usize) -> Self {
        Self {
            entries: HashMap::new(),
            by_key: HashMap::new(),
            lru: VecDeque::new(),
            next_id: 0,
            next_gen: 0,
            bytes: 0,
            limit,
        }
    }

    fn compact_lru(&mut self) {
        if self.lru.len() > self.entries.len().max(64) * 4 {
            self.lru.retain(|&(id, gen)| self.entries.get(&id).is_some_and(|e| e.gen == gen));
        }
    }

    fn evict_one(&mut self) -> bool {
        while let Some((id, gen)) = self.lru.pop_front() {
            if self.entries.get(&id).is_some_and(|e| e.gen == gen) {
                if let Some(old) = self.entries.remove(&id) {
                    self.bytes -= old.bytes();
                    if let Some(ids) = self.by_key.get_mut(&old.key) {
                        ids.retain(|&x| x != id);
                        if ids.is_empty() {
                            self.by_key.remove(&old.key);
                        }
                    }
                    return true;
                }
            }
        }
        false
    }

    fn get(&mut self, key: &ShaderKey, blob: &[u8]) -> Option<Arc<Compiled>> {
        let id = self
            .by_key
            .get(key)?
            .iter()
            .copied()
            .find(|id| self.entries.get(id).is_some_and(|e| e.blob == blob))?;
        self.next_gen += 1;
        let gen = self.next_gen;
        let shader = {
            let entry = self.entries.get_mut(&id)?;
            entry.gen = gen;
            entry.shader.clone()
        };
        self.lru.push_back((id, gen));
        self.compact_lru();
        Some(shader)
    }

    fn insert(&mut self, key: ShaderKey, blob: &[u8], shader: Arc<Compiled>) {
        if let Some(ids) = self.by_key.get(&key) {
            if ids.iter().any(|id| self.entries.get(id).is_some_and(|e| e.blob == blob)) {
                return;
            }
        }
        let bytes = blob.len()
            + key.cache_dir.capacity()
            + shader.dxil.capacity()
            + shader.dispatch_chain.as_ref().map_or(0, |chain| chain.pieces.iter().map(Vec::capacity).sum())
            + shader.samplers.capacity() * std::mem::size_of::<StaticSampler>();
        if bytes > self.limit {
            return;
        }
        while self.bytes + bytes > self.limit || self.entries.len() >= SHADER_CACHE_MAX_ENTRIES {
            if !self.evict_one() {
                break;
            }
        }
        self.next_id += 1;
        self.next_gen += 1;
        let (id, gen) = (self.next_id, self.next_gen);
        self.by_key.entry(key.clone()).or_default().push(id);
        self.entries.insert(
            id,
            ShaderEntry {
                key,
                blob: blob.to_vec(),
                shader,
                gen,
            },
        );
        self.lru.push_back((id, gen));
        self.bytes += bytes;
    }
}

/// Per-`ShaderKey` in-flight mutex so concurrent PSO workers requesting the same shader coalesce
/// into a single translation/compilation instead of translating the same program N times in parallel.
fn shader_flight(key: ShaderKey) -> Arc<Mutex<()>> {
    static FLIGHTS: OnceLock<Mutex<HashMap<ShaderKey, Weak<Mutex<()>>>>> = OnceLock::new();
    let mut flights = FLIGHTS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    flights.retain(|_, v| v.strong_count() != 0);
    if let Some(flight) = flights.get(&key).and_then(Weak::upgrade) {
        return flight;
    }
    let flight = Arc::new(Mutex::new(()));
    flights.insert(key, Arc::downgrade(&flight));
    flight
}

fn cached_shader(
    cache: &Mutex<ShaderCache>,
    key: ShaderKey,
    blob: &[u8],
    compile_one: impl FnOnce() -> Result<Compiled, String>,
) -> Result<Arc<Compiled>, String> {
    if let Some(shader) = cache.lock().unwrap().get(&key, blob) {
        dxc::note_memory_hit();
        return Ok(shader);
    }
    // Cached-only probes (non-blocking PSO creation) must never block on an in-flight worker.
    if dxc::in_cached_only() {
        let shader = Arc::new(compile_one()?);
        let mut cache = cache.lock().unwrap();
        if let Some(existing) = cache.get(&key, blob) {
            return Ok(existing);
        }
        cache.insert(key, blob, shader.clone());
        return Ok(shader);
    }
    let flight = shader_flight(key.clone());
    let _guard = flight.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shader) = cache.lock().unwrap().get(&key, blob) {
        dxc::note_memory_hit();
        return Ok(shader);
    }
    // Keep compilation outside the cache lock.
    let shader = Arc::new(compile_one()?);
    let mut cache = cache.lock().unwrap();
    if let Some(existing) = cache.get(&key, blob) {
        return Ok(existing);
    }
    cache.insert(key, blob, shader.clone());
    Ok(shader)
}

fn cache_allowed(stage: Stage, present: impl Fn(&str) -> bool) -> bool {
    ![
        "UCL_RECOMP_NO_STRUCTURED",
        "UCL_RECOMP_WHY",
        "UCL_X64_ALL_MASKS",
        "UCL_WAVE64_SPIN",
        "UCL_SAFE_BARRIER",
        "UCL_DXIL_NO_OPT",
        "UCL_POINT_SAMPLE_BIAS",
    ]
        .iter()
        .any(|name| present(name))
        && (stage != Stage::Pixel
            || ![
                "UCL_DEBUG_MAGENTA",
                "UCL_DEBUG_LOD0",
                "UCL_DEBUG_PS_SUB",
                "UCL_DEBUG_PS_EXPR",
            ]
            .iter()
            .any(|name| present(name)))
        && !["UCL_DXIL_OPT_V2", "UCL_WATERFALL_COLLAPSE"]
            .iter()
            .any(|name| present(name))
}

/// User SGPRs of a console compute shader (COMPUTE_PGM_RSRC2 in FSPX or FSSM):
/// s0…s3 are the driver's, so what is above 4 is the root arguments its compiler passed in
/// registers. None: not a console compute shader.
pub fn compute_user_sgprs(blob: &[u8]) -> Option<u32> {
    compute_interface(blob).map(|cs| cs.user_sgprs)
}

/// The dispatch ABI of a console compute program: its user SGPRs and the console's group shape
/// (`numthreads`). None: not a console compute program.
pub fn compute_interface(blob: &[u8]) -> Option<super::CsInterface> {
    if let Some(f) = fspx(blob) {
        return Some(super::CsInterface::from_rsrc2(f.threads, f.rsrc2));
    }
    let sh = xbox::parse(blob)?;
    let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6))?;
    match interface(blob, &sh, f)? {
        Mode::Compute(cs) => Some(cs),
        _ => None,
    }
}

/// A console compute shader's thread group size, whether its program is wave64 and the bytes
/// of its RDNA2 code (`UCL_GPU_PROFILE` names a program by them). None: not a console compute
/// shader.
pub fn compute_shape(blob: &[u8]) -> Option<([u32; 3], bool, usize)> {
    if let Some(f) = fspx(blob) {
        return Some((f.threads, super::detect_wave64(f.code), f.code.len()));
    }
    let sh = xbox::parse(blob)?;
    let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6))?;
    let Mode::Compute(cs) = interface(blob, &sh, f)? else { return None };
    let p = f.programs.first()?;
    let code = f.data.get(p.offset..p.offset + p.len)?;
    Some((cs.threads, super::fssm_wave64(f, code), code.len()))
}

/// The HLSL and profile a console program compiles from at pipeline creation (for
/// `ucl shaders --export-hlsl`: compile-time investigations outside a title).
pub fn console_hlsl(blob: &[u8], stage: Stage, windows: u32, split_wave64: bool) -> Result<(String, &'static str), String> {
    console_translation(blob, stage, 0, windows, split_wave64, false).map(|(t, p)| (t.hlsl, p))
}

pub fn console_dxil_noremap(blob: &[u8], split_wave64: bool, windows: u32) -> Result<Vec<u8>, String> {
    let (t, profile) = console_translation(blob, Stage::Compute, 0, windows, split_wave64, true)?;
    Ok(dxc::compile_cached(&t.hlsl, "main", profile)?.0)
}

/// Direct DXIL size from which a compute program takes the direct translator with
/// `UCL_DIRECT_DXIL=0`. Its containers are smaller than DXC's for the same program and
/// lack the HLSL path's per-access window `switch`es and helper inlining, so the driver
/// compiles them much faster (RTX 4090, cold: 11.7 s -> 1.8 s, 17.0 s -> 5.9 s,
/// 19.3 s -> 5.7 s for 107 - 264 KB containers). `UCL_DIRECT_HUGE=0` keeps every program on
/// the HLSL path, `UCL_DIRECT_HUGE=<KiB>` moves the threshold.
pub const HUGE_DIRECT_MIN_DEFAULT: usize = 64 << 10;

/// Inside a cached-only probe (`dxc::cached_only`, the non-blocking PSO path): a compute
/// program bound for the direct translator is not translated there – the translation caches
/// were already checked – but reported as not compiled yet (`dxc::defer` marks the miss), so
/// the probe hands out the stand-in and the build happens in the background. Without this a
/// cold direct translation of a huge program would run synchronously on the title's thread.
fn defer_direct_compute() -> Result<(), String> {
    if dxc::defer() {
        return Err("DXIL not compiled yet".into());
    }
    Ok(())
}

pub fn huge_direct_min() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| huge_direct_min_from(std::env::var("UCL_DIRECT_HUGE").ok().as_deref()))
}

fn huge_direct_min_from(v: Option<&str>) -> Option<usize> {
    match v.map(str::trim) {
        None | Some("") | Some("1") => Some(HUGE_DIRECT_MIN_DEFAULT),
        Some("0") => None,
        Some(kib) => Some(kib.parse::<usize>().map_or(HUGE_DIRECT_MIN_DEFAULT, |k| k.max(1) << 10)),
    }
}

/// A direct DXIL translation that fell back to the HLSL path: one structured log line
/// (`stage=… reason=…`, the reason with operands stripped) and the live summary counter
/// (`UCL_DIRECT_DXIL_STATS=1`, `gpu::dxil::coverage`).
fn direct_fallback(stage: &str, err: &str) {
    let reason = crate::gpu::dxil::coverage::record_fallback(stage, err);
    crate::xlog_info!("[SHADER] direct DXIL fallback stage={stage} reason=\"{reason}\" detail=\"{}\" – HLSL path", err.lines().next().unwrap_or(""));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TgsmOverflowBackend {
    Direct,
    Hlsl,
}

/// Unsampled process-wide TGSM overflow totals across direct DXIL and HLSL paths.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TgsmOverflowTotals {
    pub attempts: u64,
    pub unique: u64,
    pub direct_attempts: u64,
    pub hlsl_attempts: u64,
}

static TGSM_OVERFLOW_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TGSM_OVERFLOW_DIRECT_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TGSM_OVERFLOW_HLSL_ATTEMPTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TGSM_OVERFLOW_UNIQUE: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();

fn stage_tag(stage: Stage) -> &'static str {
    match stage {
        Stage::Vertex => "VS",
        Stage::Pixel => "PS",
        Stage::Compute => "CS",
        Stage::Mesh => "MS",
        Stage::Geometry => "GS",
    }
}

fn hlsl_tgsm_overflow_error(t: &super::Translation) -> Option<String> {
    t.unsupported_why
        .keys()
        .find(|k| k.starts_with("HLSL TGSM overflow"))
        .cloned()
}

fn is_tgsm_overflow_error(err: &str) -> bool {
    err.contains("TGSM overflow")
}

fn note_tgsm_overflow(stage: &str, blob_hash: u64, backend: TgsmOverflowBackend, err: &str) {
    use std::sync::atomic::Ordering::Relaxed;
    let attempts = TGSM_OVERFLOW_ATTEMPTS.fetch_add(1, Relaxed) + 1;
    let (tag, direct, hlsl) = match backend {
        TgsmOverflowBackend::Direct => (
            "direct",
            TGSM_OVERFLOW_DIRECT_ATTEMPTS.fetch_add(1, Relaxed) + 1,
            TGSM_OVERFLOW_HLSL_ATTEMPTS.load(Relaxed),
        ),
        TgsmOverflowBackend::Hlsl => (
            "hlsl",
            TGSM_OVERFLOW_DIRECT_ATTEMPTS.load(Relaxed),
            TGSM_OVERFLOW_HLSL_ATTEMPTS.fetch_add(1, Relaxed) + 1,
        ),
    };
    let unique = {
        let mut set = TGSM_OVERFLOW_UNIQUE
            .get_or_init(|| Mutex::new(HashSet::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set.insert(blob_hash);
        set.len() as u64
    };
    if attempts <= 16 || attempts.is_power_of_two() || attempts % 64 == 0 {
        crate::xlog_info!(
            "dxil tgsm overflow [{stage}/{tag}] attempts={attempts} unique={unique} (direct_attempts={direct} hlsl_attempts={hlsl}): {}",
            err.lines().next().unwrap_or("")
        );
    }
}

fn note_tgsm_overflow_if_any(stage: &str, blob_hash: u64, backend: TgsmOverflowBackend, err: &str) {
    if is_tgsm_overflow_error(err) {
        note_tgsm_overflow(stage, blob_hash, backend, err);
    }
}

pub fn tgsm_overflow_totals() -> TgsmOverflowTotals {
    use std::sync::atomic::Ordering::Relaxed;
    let unique = TGSM_OVERFLOW_UNIQUE
        .get()
        .map_or(0, |m| m.lock().unwrap_or_else(|e| e.into_inner()).len() as u64);
    TgsmOverflowTotals {
        attempts: TGSM_OVERFLOW_ATTEMPTS.load(Relaxed),
        unique,
        direct_attempts: TGSM_OVERFLOW_DIRECT_ATTEMPTS.load(Relaxed),
        hlsl_attempts: TGSM_OVERFLOW_HLSL_ATTEMPTS.load(Relaxed),
    }
}

/// Emit unsampled final telemetry totals for split-wave64 partner classification / single-buffer
/// fallbacks, TGSM overflow attempts / unique records, and sampler resolution categories.
pub fn log_final_telemetry() {
    let p = crate::gpu::dxil::kernel::partner_telemetry_totals();
    crate::xlog_info!(
        "dxil split-wave64 partner final: total={} missing={} present={} present_linear={} spin={} single_buf_fallback={}",
        p.total,
        p.missing,
        p.present,
        p.present_linear,
        p.spin,
        p.single_buf_fallback,
    );
    let t = tgsm_overflow_totals();
    crate::xlog_info!(
        "dxil tgsm overflow final: attempts={} unique={} (direct_attempts={} hlsl_attempts={})",
        t.attempts,
        t.unique,
        t.direct_attempts,
        t.hlsl_attempts,
    );
    let s = crate::gpu::dxil::kernel::sampler_telemetry_totals();
    crate::xlog_info!(
        "dxil sampler final: shaders={} static={} zero={} cmp1024={} dyn={}",
        s.shaders,
        s.static_resolved,
        s.const_zero,
        s.const_cmp_1024,
        s.dynamic_heap,
    );
}

/// Whether the program takes an address in its code region for something else than a far jump
/// (`rdna2::resolve_far_jumps`): an `s_getpc_b64` the compiler emits to reach the constant
/// data after the program.
fn takes_code_address(code: &[u8]) -> bool {
    let mut insts = Vec::new();
    let mut off = 0usize;
    while off + 4 <= code.len() {
        let Ok(d) = crate::gpu::rdna2::decode(&code[off..], off as u64) else { return false };
        off += d.len;
        insts.push(d);
    }
    crate::gpu::rdna2::resolve_far_jumps(&mut insts);
    (0..insts.len()).any(|i| insts[i].inst.name == "S_GETPC_B64" && !insts.get(i + 3).is_some_and(|s| s.far_target.is_some()))
}

/// A console compute shader through the direct DXIL translator (`gpu::dxil::kernel`).
/// FSPX (driver) containers are left to the HLSL path.
pub(crate) fn direct_compute(blob: &[u8], sampler_base: u32, windows: u32, split_wave64: bool) -> Result<Compiled, String> {
    let sh = xbox::parse(blob).ok_or("not a console shader container")?;
    let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6)).ok_or("no hardware CS variant")?;
    let Some(Mode::Compute(cs)) = interface(blob, &sh, f) else { return Err("not a compute interface".into()) };
    let p = f.programs.first().ok_or("FSSM without a program")?;
    let code = &f.data[p.offset..p.offset + p.len];
    // the constant data the program reads from its own code region (`Options::rodata`)
    let rodata = f.rodata(p);
    let wave64 = super::fssm_wave64(f, code);
    let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64 && split_wave64, mem_windows: windows, sampler_base };
    // `UCL_PER_LANE=1`: the per-lane form first, #1426's per-instruction form where it refuses
    // (and for a program that reads constant data in its code: the per-lane form has no table)
    if super::lower_dxil::enabled() && !(!rodata.is_empty() && takes_code_address(code)) {
        match super::lower_dxil::compute_with(code, &cs, o) {
            Ok(k) => {
                crate::gpu::dxil::coverage::record_translated("CS per-lane");
                dump_direct(blob, &k.dxil);
                return Ok(Compiled { dispatch_chain: None, dxil: k.dxil, samplers: k.static_samplers, dispatch_remap: None });
            }
            Err(e) => {
                let reason = crate::gpu::dxil::coverage::record_fallback("CS per-lane", &e);
                crate::xlog_info!("[SHADER] per-lane fallback reason=\"{reason}\" detail=\"{}\" – per-instruction form", e.lines().next().unwrap_or(""));
            }
        }
    }
    let k = crate::gpu::dxil::kernel::translate_compute_rodata(code, o, &cs, &rodata)?;
    dump_direct(blob, &k.dxil);
    Ok(Compiled { dispatch_chain: k.dispatch_chain, dxil: k.dxil, samplers: k.static_samplers, dispatch_remap: None })
}

/// `UCL_DXIL_DUMP=<hash>[,<hash>…]` (`[SHADER]` hashes, or `all`): writes the direct path's
/// DXIL to `%TEMP%\ucl-dxil-dump\<hash>.dxil` (with `UCL_TRANSLATED_CACHE=0`, so cached
/// translations are redone).
fn dump_direct(blob: &[u8], dxil: &[u8]) {
    let Ok(want) = std::env::var("UCL_DXIL_DUMP") else { return };
    let h = crate::gpu::shader::fnv64(blob);
    if want == "all" || want.split(',').filter_map(|v| u64::from_str_radix(v.trim(), 16).ok()).any(|v| v == h) {
        let dir = std::env::temp_dir().join("ucl-dxil-dump");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!("{h:016x}.dxil"));
        match std::fs::write(&path, dxil) {
            Ok(()) => crate::xlog_info!("[SHADER] direct DXIL of {h:016x} ({} B) written to {}", dxil.len(), path.display()),
            Err(e) => crate::xlog_warn!("[SHADER] UCL_DXIL_DUMP {}: {e}", path.display()),
        }
    }
}

/// A console vertex / pixel shader through the direct DXIL translator.
fn direct_graphics(blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split_wave64: bool, rt32_mask: u8, quad_sample_mask: bool) -> Result<Compiled, String> {
    let sh = xbox::parse(blob).ok_or("not a console shader container")?;
    let want = if stage == Stage::Vertex { 4 } else { 5 };
    let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == want)).ok_or("no hardware variant")?;
    let mode = interface(blob, &sh, f).ok_or("unknown shader interface")?;
    let p = f.programs.first().ok_or("FSSM without a program")?;
    let code = &f.data[p.offset..p.offset + p.len];
    let wave64 = super::fssm_wave64(f, code);
    let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64 && split_wave64, mem_windows: windows, sampler_base };
    let entry = match (&mode, stage) {
        (Mode::Vertex(vs), Stage::Vertex) => crate::gpu::dxil::kernel::Entry::Vertex(vs.clone()),
        (Mode::Pixel(ps), Stage::Pixel) => crate::gpu::dxil::kernel::Entry::Pixel(ps.clone()),
        _ => return Err("the shader stage does not match its slot in the PSO".into()),
    };
    let k = crate::gpu::dxil::kernel::translate_entry_rodata_ps(
        code,
        o,
        entry,
        &f.rodata(p),
        if stage == Stage::Pixel { rt32_mask } else { 0 },
        stage == Stage::Pixel && quad_sample_mask,
    )?;
    dump_direct(blob, &k.dxil);
    Ok(Compiled { dispatch_chain: None, dxil: k.dxil, samplers: k.static_samplers, dispatch_remap: None })
}

pub(crate) fn console_translation(blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split_wave64: bool, no_remap: bool) -> Result<(super::Translation, &'static str), String> {
    console_translation_with_ps(blob, stage, sampler_base, windows, split_wave64, no_remap, 0, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn console_translation_with_ps(blob: &[u8], stage: Stage, sampler_base: u32, windows: u32, split_wave64: bool, no_remap: bool, rt32_mask: u8, quad_sample_mask: bool) -> Result<(super::Translation, &'static str), String> {
    if let Some(f) = fspx(blob) {
        if stage != Stage::Compute {
            return Err("an FSPX (driver) container in a graphics slot".into());
        }
        let cs = super::CsInterface::from_rsrc2(f.threads, f.rsrc2);
        let t = translate(f.code, &Options { mode: Mode::Compute(cs), wave64: super::detect_wave64(f.code), split_wave64, static_sampler_base: sampler_base, mem_windows: windows, no_remap, ..Default::default() })?;
        if !t.complete() {
            if let Some(err) = hlsl_tgsm_overflow_error(&t) {
                return Err(err);
            }
            let missing: Vec<&String> = t.unsupported.keys().collect();
            return Err(format!("incomplete translation, missing: {missing:?}"));
        }
        return Ok((t, "cs_6_6"));
    }
    let sh = xbox::parse(blob).ok_or("not a console shader container")?;
    // the hardware variant for this pipeline slot: VS (not the ES variant used with GS), PS
    let want = match stage {
        Stage::Vertex => 4,
        Stage::Pixel => 5,
        Stage::Compute => 6,
        Stage::Mesh => return Err("mesh shaders go through console_mesh".into()),
        Stage::Geometry => return Err("geometry shaders go through console_geometry".into()),
    };
    let f = sh
        .fssm
        .iter()
        .find(|f| f.stages.first().is_some_and(|s| s.hw == want))
        .ok_or_else(|| format!("no hardware variant {}", xbox::hw_stage_name(want)))?;
    let mode = interface(blob, &sh, f).ok_or("unknown shader interface")?;
    let profile = match (&mode, stage) {
        (Mode::Vertex(_), Stage::Vertex) => "vs_6_6",
        (Mode::Pixel(_), Stage::Pixel) => "ps_6_6",
        (Mode::Compute(_), Stage::Compute) => "cs_6_6",
        _ => return Err("the shader stage does not match its slot in the PSO".into()),
    };
    let p = f.programs.first().ok_or("FSSM without a program")?;
    let code = &f.data[p.offset..p.offset + p.len];
    let t = translate(code, &Options { mode, wave64: super::fssm_wave64(f, code), split_wave64, static_sampler_base: sampler_base, mem_windows: windows, rodata: f.rodata(p), no_remap, ps_rt32_mask: rt32_mask, ps_quad_sample_mask: stage == Stage::Pixel && quad_sample_mask, ..Default::default() })?;
    if !t.complete() {
        if let Some(err) = hlsl_tgsm_overflow_error(&t) {
            return Err(err);
        }
        let missing: Vec<&String> = t.unsupported.keys().collect();
        return Err(format!("incomplete translation, missing: {missing:?}"));
    }
    Ok((t, profile))
}

/// A console geometry stage as UCL runs it, in two passes: the console program as a compute
/// shader writes one record per thread group (vertices + primitives, `record`) into `res`,
/// then a pass-through mesh shader rasterises the records with the pixel shader (or a vertex
/// shader, `TwoPassDraw`).
pub struct TwoPass {
    /// compute pass (cs_6_6 DXIL)
    pub cs: Vec<u8>,
    pub draw: TwoPassDraw,
    /// pass-through mesh shader (ms_6_6 DXIL) or vertex shader (vs_6_6), as `draw` says
    pub ms: Vec<u8>,
    pub record: super::MsInterface,
    /// mesh groups of the pass-through per record (> 1: the record is over D3D12's mesh
    /// output limit and goes out in runs of triangles)
    pub mesh_groups_per_record: u32,
    /// static samplers of the compute pass
    pub samplers: Vec<StaticSampler>,
}

/// What the second pass of a two-pass pipeline draws the records with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TwoPassDraw {
    /// a mesh shader and DispatchMesh (`emit::mesh_passthrough_for`)
    #[default]
    Mesh,
    /// a vertex shader and DrawInstanced (`emit::vertex_passthrough_for`): one instance per
    /// record, for a driver whose mesh shaders cannot be used
    Vertices,
}

impl TwoPassDraw {
    /// `UCL_TWO_PASS_DRAW` as `env` has it; unset or anything else: vertices on the PS5 only.
    fn chosen(env: Option<&str>, ps5: bool) -> TwoPassDraw {
        match env.map(str::trim) {
            Some("vertices") => TwoPassDraw::Vertices,
            Some("mesh") => TwoPassDraw::Mesh,
            _ if ps5 => TwoPassDraw::Vertices,
            _ => TwoPassDraw::Mesh,
        }
    }
}

/// What the second pass of a console mesh shader is: a mesh shader, or a vertex shader on the
/// PS5 (`ps5`: the device the pipeline is made on is the PS5's), whose RADV hangs the GPU on every
/// mesh output that is not empty. `UCL_TWO_PASS_DRAW=mesh` or `=vertices` picks one anywhere.
pub fn two_pass_draw(ps5: bool) -> TwoPassDraw {
    static SAID: std::sync::Once = std::sync::Once::new();
    let draw = TwoPassDraw::chosen(std::env::var("UCL_TWO_PASS_DRAW").ok().as_deref(), ps5);
    if draw == TwoPassDraw::Vertices || ps5 {
        SAID.call_once(|| {
            let with = if draw == TwoPassDraw::Vertices { "vertex" } else { "mesh" };
            crate::xlog_info!("Recompiler: two-pass mesh pipelines draw with a {with} shader (UCL_TWO_PASS_DRAW=mesh or vertices picks one)");
        });
    }
    draw
}

#[cfg(test)]
#[test]
fn two_pass_draws_use_a_vertex_shader_on_the_ps5_unless_told_otherwise() {
    use TwoPassDraw::{Mesh, Vertices};
    for (env, pc, ps5) in [(None, Mesh, Vertices), (Some("mesh"), Mesh, Mesh), (Some(" vertices "), Vertices, Vertices), (Some("1"), Mesh, Vertices)] {
        assert_eq!((TwoPassDraw::chosen(env, false), TwoPassDraw::chosen(env, true)), (pc, ps5), "{env:?}");
    }
}

fn finish_two_pass_compiled(cs: Compiled, record: super::MsInterface, ps: Option<&[u8]>, draw: TwoPassDraw) -> Result<TwoPass, String> {
    let ps_inputs = ps.map(|p| crate::gpu::dxbc::signatures(p).0);
    if draw == TwoPassDraw::Vertices {
        let vs = dxc::compile_cached(&super::emit::vertex_passthrough_for(&record, ps_inputs.as_deref()), "main", "vs_6_6")?.0;
        return Ok(TwoPass { cs: cs.dxil, draw, ms: vs, record, mesh_groups_per_record: 1, samplers: cs.samplers });
    }
    let ms = dxc::compile_cached(&super::emit::mesh_passthrough_for(&record, ps_inputs.as_deref()), "main", "ms_6_6")?.0;
    let mesh_groups_per_record = super::emit::passthrough_split(&record, super::emit::passthrough_elements(&record, ps_inputs.as_deref()));
    Ok(TwoPass { cs: cs.dxil, draw, ms, record, mesh_groups_per_record, samplers: cs.samplers })
}

fn compile_console_mesh(
    blob: &[u8],
    code: &[u8],
    rodata: Vec<(u32, Vec<u32>)>,
    ms: &super::MsInterface,
    wave64: bool,
    windows: u32,
    split_wave64: bool,
) -> Result<Compiled, String> {
    // `UCL_DIRECT_DXIL=1`: the compute pass through the direct DXIL translator (HLSL fallback)
    if crate::gpu::dxil::kernel::enabled() {
        if dxc::defer() {
            return Err("DXIL not compiled yet".into());
        }
        let o = crate::gpu::dxil::kernel::KernelOptions {
            wave64,
            split: wave64 && split_wave64,
            mem_windows: windows,
            sampler_base: 0,
        };
        match crate::gpu::dxil::kernel::translate_entry_rodata(code, o, crate::gpu::dxil::kernel::Entry::Mesh(ms.clone()), &rodata) {
            Ok(k) => {
                crate::gpu::dxil::coverage::record_translated("MS");
                dump_direct(blob, &k.dxil);
                return Ok(Compiled { dispatch_chain: None, dxil: k.dxil, samplers: k.static_samplers, dispatch_remap: None });
            }
            Err(e) => {
                note_tgsm_overflow_if_any("MS", crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Direct, &e);
                direct_fallback("MS", &e);
            }
        }
    }
    let t = translate(code, &Options { mode: Mode::Mesh(ms.clone()), wave64, split_wave64, mem_windows: windows, rodata, ..Default::default() })?;
    if !t.complete() {
        if let Some(err) = hlsl_tgsm_overflow_error(&t) {
            note_tgsm_overflow("MS", crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Hlsl, &err);
            return Err(err);
        }
        let missing: Vec<&String> = t.unsupported.keys().collect();
        return Err(format!("incomplete translation, missing: {missing:?}"));
    }
    let dxil = dxc::compile_cached(&t.hlsl, "main", "cs_6_6")?.0;
    Ok(Compiled { dispatch_chain: None, dxil, samplers: t.static_samplers, dispatch_remap: None })
}

fn console_mesh_cs_with(
    blob: &[u8],
    split_wave64: bool,
    windows: u32,
    cache_dir: &std::path::Path,
    cache: &Mutex<ShaderCache>,
    compile: impl FnOnce(&[u8], Vec<(u32, Vec<u32>)>, &super::MsInterface, bool) -> Result<Compiled, String>,
) -> Result<(Compiled, super::MsInterface), String> {
    let sh = xbox::parse(blob).ok_or("not a console shader container")?;
    let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)).ok_or("no NGG hardware variant")?;
    let mode = interface(blob, &sh, f).ok_or("unknown MS interface (e.g. lines / points)")?;
    let Mode::Mesh(ms) = &mode else { return Err("the container is not an MS".into()) };
    let record = ms.clone();
    let p = f.programs.first().ok_or("FSSM without a program")?;
    let code = &f.data[p.offset..p.offset + p.len];
    let wave64 = super::fssm_wave64(f, code);
    let split = wave64 && split_wave64;
    let compile_one = || compile(code, f.rodata(p), ms, wave64);
    // Cache the mesh compute pass in RAM (`ShaderCache` + in-flight coalescing) and on disk
    // (`translated/v2`, namespaced by backend) across all `(MS, PS)` pipelines that share it.
    let cs = if cache_allowed(Stage::Mesh, |name| std::env::var_os(name).is_some()) {
        let key = ShaderKey {
            hash: crate::gpu::shader::fnv64(blob),
            stage: Stage::Mesh,
            sampler_base: 0,
            windows,
            split_wave64: split,
            rt32_mask: 0,
            quad_sample_mask: false,
            ps_absent_lane_own: true,
            nv_user_zero: false,
            intel_workarounds: crate::gpu::dxil::kernel::intel_workarounds_enabled(),
            exact_rcp: crate::gpu::dxil::kernel::exact_rcp_enabled(),
            compact_lds: false,
            execz_middle: false,
            cache_dir: cache_dir.to_path_buf(),
        };
        let from_disk = || translated::cached_for(cache_dir, blob, Stage::Mesh, 0, windows, split, 0, || compile_one().map(|c| (c, false)));
        cached_shader(cache, key, blob, from_disk)?.as_ref().clone()
    } else {
        compile_one()?
    };
    Ok((cs, record))
}

fn console_mesh_with(
    blob: &[u8],
    ps: Option<&[u8]>,
    split_wave64: bool,
    windows: u32,
    cache_dir: &std::path::Path,
    cache: &Mutex<ShaderCache>,
    draw: TwoPassDraw,
    compile: impl FnOnce(&[u8], Vec<(u32, Vec<u32>)>, &super::MsInterface, bool) -> Result<Compiled, String>,
) -> Result<TwoPass, String> {
    let (cs, record) = console_mesh_cs_with(blob, split_wave64, windows, cache_dir, cache, compile)?;
    finish_two_pass_compiled(cs, record, ps, draw)
}

/// The compute producer pass of a console MS container (independent of linked PS and fixed state),
/// translated and cached under the exact same key `console_mesh` uses at runtime.
pub fn console_mesh_cs_in(blob: &[u8], split_wave64: bool, windows: u32) -> Result<Compiled, String> {
    let windows = windows_for_stage(windows, Stage::Mesh);
    let dir = dxc::cache_dir();
    console_mesh_cs_with(blob, split_wave64, windows, &dir, shader_cache(), |code, rodata, ms, wave64| {
        compile_console_mesh(blob, code, rodata, ms, wave64, windows, split_wave64)
    })
    .map(|(cs, _)| cs)
}

/// A console NGG mesh shader compiled directly to a single-pass `ms_6_6` pipeline stage.
#[derive(Clone)]
pub enum DirectMeshOutcome {
    Compiled(Compiled),
    Ineligible(crate::gpu::dxil::coverage::DirectMeshRejectReason),
    Failed(String),
}

pub(crate) fn direct_mesh_key_blob(
    blob: &[u8],
    ps_inputs: Option<&[crate::gpu::dxbc::SigElement]>,
    caps: crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps,
    exec_wave64: bool,
    split_wave64: bool,
) -> Vec<u8> {
    let mut b = Vec::with_capacity(64 + blob.len());
    b.extend_from_slice(b"UCLDM3\0\0");
    b.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    b.extend_from_slice(blob);
    match ps_inputs {
        None => b.extend_from_slice(&u32::MAX.to_le_bytes()),
        Some(ins) => {
            b.extend_from_slice(&(ins.len() as u32).to_le_bytes());
            for e in ins {
                let name = e.name.as_bytes();
                b.extend_from_slice(&(name.len() as u32).to_le_bytes());
                b.extend_from_slice(name);
                for x in [
                    e.index,
                    e.system_value,
                    e.component_type,
                    e.register,
                    e.mask as u32,
                    e.rw_mask as u32,
                    e.stream as u32,
                ] {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    b.push(caps.wave32_only as u8);
    b.push(caps.graphics_wave32 as u8);
    b.push(exec_wave64 as u8);
    b.push(split_wave64 as u8);
    b.push(crate::gpu::recomp::emit::safe_barrier_wanted() as u8);
    b.push(crate::gpu::dxil::kernel::nv_user_zero_enabled() as u8);
    if crate::gpu::dxil::kernel::intel_workarounds_enabled() {
        b.extend_from_slice(b"intel-workarounds-1");
    }
    b.push(crate::gpu::dxil::kernel::exact_rcp_enabled() as u8);
    b.push(crate::gpu::recomp::emit::native_16bit_store_wanted() as u8);
    b.push(crate::gpu::recomp::emit::coherent_images_mode() as u8);
    b.push(crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted() as u8);
    b.push(crate::gpu::recomp::emit::x64_lds_mask_demand_wanted() as u8);
    b.push(super::compute_follow_samplers_wanted() as u8);
    b
}

/// Fail-closed 1-pass `ms_6_6` compiler entry for qualifying NGG console mesh shaders paired with `ps`.
/// Rejects ineligible shaders with [`DirectMeshOutcome::Ineligible`] before code generation.
pub fn console_direct_mesh(
    blob: &[u8],
    ps: Option<&[u8]>,
    caps: crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps,
    windows: u32,
) -> DirectMeshOutcome {
    let Some(sh) = xbox::parse(blob) else {
        return DirectMeshOutcome::Failed("not a console shader container".into());
    };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)) else {
        return DirectMeshOutcome::Failed("no NGG hardware variant".into());
    };
    let Some(mode) = interface(blob, &sh, f) else {
        return DirectMeshOutcome::Failed("unknown MS interface (e.g. lines / points)".into());
    };
    let Mode::Mesh(ms) = mode else {
        return DirectMeshOutcome::Failed("the container is not an MS".into());
    };
    let Some(p) = f.programs.first() else {
        return DirectMeshOutcome::Failed("FSSM without a program".into());
    };
    let Some(code) = f.data.get(p.offset..p.offset + p.len) else {
        return DirectMeshOutcome::Failed("truncated FSSM program".into());
    };
    let ps_inputs = ps.map(|p| crate::gpu::dxbc::signatures(p).0);
    let guest_wave64 = super::fssm_wave64(f, code);
    let elig = match crate::gpu::dxil::lower_direct_mesh::assess_direct_mesh_eligibility(
        code,
        &ms,
        ps_inputs.as_deref(),
        guest_wave64,
        caps,
    ) {
        Ok(elig) => elig,
        Err(reason) => return DirectMeshOutcome::Ineligible(reason),
    };

    let dm_windows = windows & !super::HEAP_FLAT;
    let rodata = f.rodata(p);
    let compile_one = || -> Result<Compiled, String> {
        if dxc::defer() {
            return Err("DXIL not compiled yet".into());
        }
        let o = crate::gpu::dxil::kernel::KernelOptions {
            wave64: elig.exec_wave64,
            split: elig.split_wave64,
            mem_windows: dm_windows,
            sampler_base: 0,
        };
        let k = match crate::gpu::dxil::kernel::translate_direct_mesh_rodata(
            code,
            o,
            &ms,
            ps_inputs.as_deref(),
            guest_wave64,
            &rodata,
        ) {
            Ok(k) => k,
            Err(e) => {
                note_tgsm_overflow_if_any("MS", crate::gpu::shader::fnv64(blob), TgsmOverflowBackend::Direct, &e);
                return Err(e);
            }
        };
        dump_direct(blob, &k.dxil);
        Ok(Compiled {
            dispatch_chain: None,
            dxil: k.dxil,
            samplers: k.static_samplers,
            dispatch_remap: None,
        })
    };

    let res = if cache_allowed(Stage::Mesh, |name| std::env::var_os(name).is_some()) {
        let key_blob = direct_mesh_key_blob(blob, ps_inputs.as_deref(), caps, elig.exec_wave64, elig.split_wave64);
        let dir = dxc::cache_dir();
        let key = ShaderKey {
            hash: crate::gpu::shader::fnv64(&key_blob),
            stage: Stage::Mesh,
            sampler_base: 0,
            windows: dm_windows,
            split_wave64: elig.split_wave64,
            rt32_mask: 0,
            quad_sample_mask: false,
            ps_absent_lane_own: true,
            nv_user_zero: crate::gpu::dxil::kernel::nv_user_zero_enabled(),
            intel_workarounds: crate::gpu::dxil::kernel::intel_workarounds_enabled(),
            exact_rcp: crate::gpu::dxil::kernel::exact_rcp_enabled(),
            compact_lds: false,
            execz_middle: false,
            cache_dir: dir.clone(),
        };
        let from_disk = || {
            translated::cached_for(
                &dir,
                &key_blob,
                Stage::Mesh,
                0,
                dm_windows,
                elig.split_wave64,
                0,
                || compile_one().map(|c| (c, true)),
            )
        };
        cached_shader(shader_cache(), key, &key_blob, from_disk).map(|c| c.as_ref().clone())
    } else {
        compile_one()
    };

    match res {
        Ok(compiled) => DirectMeshOutcome::Compiled(compiled),
        Err(err) => DirectMeshOutcome::Failed(err),
    }
}

/// The mesh-shader (NGG) program of a console MS container; the pass-through carries what
/// the pixel shader `ps` (its container: console or PC) reads, and is of the form `draw`.
pub fn console_mesh(blob: &[u8], ps: Option<&[u8]>, split_wave64: bool, draw: TwoPassDraw) -> Result<TwoPass, String> {
    let windows = windows_for_stage(mem_windows(), Stage::Mesh);
    let dir = dxc::cache_dir();
    console_mesh_with(blob, ps, split_wave64, windows, &dir, shader_cache(), draw, |code, rodata, ms, wave64| {
        compile_console_mesh(blob, code, rodata, ms, wave64, windows, split_wave64)
    })
}

/// Whether the adapter runs only 32-lane waves (its wave range lacks 64): wave64 compute,
/// mesh and geometry programs then need the split form.
pub fn wave32_only(wave_min: u32, wave_max: u32) -> bool {
    !(wave_min <= 64 && wave_max >= 64)
}

/// `UCL_SPLIT_WAVE64=1`: the split wave64 form also where the GPU has 64-lane waves – to check
/// the path of GPUs with 32-lane waves only (NVIDIA) on an RDNA GPU, which runs both sizes.
pub fn split_wave64_forced() -> bool {
    std::env::var("UCL_SPLIT_WAVE64").is_ok_and(|v| v == "1")
}

/// Whether a wave64 VS / PS can run in 32-lane waves on the adapter: D3D12 has no `WaveSize`
/// for graphics shaders, so the driver picks, and one whose range includes 32 may pick 32 –
/// an RDNA2 driver (RX 6600 XT, issue #42) runs pixel shaders in waves of 32 although it
/// reports 32–64. Such a VS / PS needs the `upper_lanes` form (`Options::split_wave64`), which
/// checks the wave size at run time, so a driver that picks 64 lanes runs it as before.
pub fn graphics_wave32(wave_min: u32, wave_max: u32) -> bool {
    wave32_only(wave_min, wave_max) || wave_min <= 32
}

/// The device's wave lane range; `None` when it cannot be asked.
fn wave_range(device: &ID3D12Device) -> Option<(u32, u32)> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS1,
            &mut options as *mut _ as _,
            std::mem::size_of_val(&options) as u32,
        )
    }
    .ok()
    .map(|_| (options.WaveLaneCountMin, options.WaveLaneCountMax))
}

pub fn wave32_only_for_device(device: &ID3D12Device) -> bool {
    split_wave64_forced() || wave_range(device).is_none_or(|(min, max)| wave32_only(min, max))
}

/// Hardware wave-execution capabilities for SM 6.6 `ms_6_6` (`DirectMesh`), which cannot declare
/// `[WaveSize]`. Ignores `UCL_SPLIT_WAVE64=1` and requires strictly `min == 32 && max == 32` for
/// `wave32_only` so variable-wave adapters (e.g. 8..32 or 32..64) fail closed as ambiguous.
pub fn direct_mesh_caps_from_wave_range(range: Option<(u32, u32)>) -> crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps {
    match range {
        Some((min, max)) => crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps {
            wave32_only: min == 32 && max == 32,
            graphics_wave32: graphics_wave32(min, max),
        },
        None => crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps {
            wave32_only: false,
            graphics_wave32: true,
        },
    }
}

/// Hardware [`DirectMeshCaps`] queried directly from `device`.
pub fn direct_mesh_caps_for_device(device: &ID3D12Device) -> crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps {
    direct_mesh_caps_from_wave_range(wave_range(device))
}

/// `graphics_wave32` for the device: the split flag for a wave64 VS / PS. Unknown: assume so.
pub fn graphics_wave32_for_device(device: &ID3D12Device) -> bool {
    split_wave64_forced() || wave_range(device).is_none_or(|(min, max)| graphics_wave32(min, max))
}

/// The compute pass of a legacy GS pipeline from its program (`geometry_program`).
fn compile_console_geometry(code: &[u8], g: super::GsInterface, split_wave64: bool, windows: u32) -> Result<Compiled, String> {
    // `UCL_DIRECT_DXIL=1`: the compute pass through the direct DXIL translator (HLSL fallback)
    if crate::gpu::dxil::kernel::enabled() {
        let o = crate::gpu::dxil::kernel::KernelOptions { wave64: true, split: split_wave64, mem_windows: windows, sampler_base: 0 };
        match crate::gpu::dxil::kernel::translate_geometry(code, o, &g) {
            Ok(k) => {
                crate::gpu::dxil::coverage::record_translated("GS");
                return Ok(Compiled { dispatch_chain: None, dxil: k.dxil, samplers: k.static_samplers, dispatch_remap: None });
            }
            Err(e) => {
                note_tgsm_overflow_if_any("GS", crate::gpu::shader::fnv64(code), TgsmOverflowBackend::Direct, &e);
                direct_fallback("GS", &e);
            }
        }
    }
    let t = super::translate_geometry(code, g, split_wave64, windows)?;
    if !t.complete() {
        if let Some(err) = hlsl_tgsm_overflow_error(&t) {
            note_tgsm_overflow("GS", crate::gpu::shader::fnv64(code), TgsmOverflowBackend::Hlsl, &err);
            return Err(err);
        }
        let missing: Vec<&String> = t.unsupported.keys().collect();
        return Err(format!("incomplete translation, missing: {missing:?}"));
    }
    let dxil = dxc::compile_cached(&t.hlsl, "main", "cs_6_6")?.0;
    Ok(Compiled { dispatch_chain: None, dxil, samplers: t.static_samplers, dispatch_remap: None })
}

/// What a GS pipeline's compute pass is cached by: the VS container's length, the VS's bytes,
/// then the GS's (the pass is made from both, and from nothing else of the pipeline).
fn geometry_key_blob(vs: &[u8], gs: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + vs.len() + gs.len());
    b.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    b.extend_from_slice(vs);
    b.extend_from_slice(gs);
    b
}

fn console_geometry_cs_with(
    vs: &[u8],
    gs: &[u8],
    split_wave64: bool,
    windows: u32,
    cache_dir: &std::path::Path,
    cache: &Mutex<ShaderCache>,
    compile: impl FnOnce(&[u8], super::GsInterface) -> Result<Compiled, String>,
) -> Result<(Compiled, super::MsInterface), String> {
    let (code, g) = super::geometry_program(vs, gs)?;
    let record = g.record();
    let compile_one = || compile(&code, g);
    // As `console_mesh_cs_with`: in RAM (`ShaderCache`) and on disk (`translated/v2`) across all
    // `(VS, GS, PS)` pipelines that share the pass.
    let cs = if cache_allowed(Stage::Geometry, |name| std::env::var_os(name).is_some()) {
        let blob = geometry_key_blob(vs, gs);
        let key = ShaderKey {
            hash: crate::gpu::shader::fnv64(&blob),
            stage: Stage::Geometry,
            sampler_base: 0,
            windows,
            split_wave64,
            rt32_mask: 0,
            quad_sample_mask: false,
            ps_absent_lane_own: true,
            nv_user_zero: false,
            intel_workarounds: crate::gpu::dxil::kernel::intel_workarounds_enabled(),
            exact_rcp: crate::gpu::dxil::kernel::exact_rcp_enabled(),
            compact_lds: false,
            execz_middle: false,
            cache_dir: cache_dir.to_path_buf(),
        };
        let from_disk = || translated::cached_for(cache_dir, &blob, Stage::Geometry, 0, windows, split_wave64, 0, || compile_one().map(|c| (c, false)));
        cached_shader(cache, key, &blob, from_disk)?.as_ref().clone()
    } else {
        compile_one()?
    };
    Ok((cs, record))
}

/// The compute pass of the GS pipeline of console `vs` + `gs` (independent of its PS and fixed
/// state), translated and cached under the key `console_geometry` uses at runtime.
pub fn console_geometry_cs_in(vs: &[u8], gs: &[u8], split_wave64: bool, windows: u32) -> Result<Compiled, String> {
    let windows = windows_for_stage(windows, Stage::Geometry);
    console_geometry_cs_with(vs, gs, split_wave64, windows, &dxc::cache_dir(), shader_cache(), |code, g| {
        compile_console_geometry(code, g, split_wave64, windows)
    })
    .map(|(cs, _)| cs)
}

/// A legacy GS pipeline: the ES variant of a console VS + the GS as one program.
pub fn console_geometry(vs: &[u8], gs: &[u8], ps: Option<&[u8]>, split_wave64: bool) -> Result<TwoPass, String> {
    let windows = windows_for_stage(mem_windows(), Stage::Geometry);
    let (cs, record) = console_geometry_cs_with(vs, gs, split_wave64, windows, &dxc::cache_dir(), shader_cache(), |code, g| {
        compile_console_geometry(code, g, split_wave64, windows)
    })?;
    // (always the mesh form: the second form is for console mesh shaders, whose draws hung)
    finish_two_pass_compiled(cs, record, ps, TwoPassDraw::Mesh)
}

/// The geometry shader (gs_6_6 DXIL) that draws a console rect list's rectangles behind the
/// console VS `vs` (its container): `emit::rect_list_gs` for the VS's output signature, which
/// is what the translated VS's output struct is declared from.
pub fn rect_list_gs(vs: &[u8]) -> Result<Vec<u8>, String> {
    let outputs = crate::gpu::dxbc::signatures(vs).1;
    if outputs.is_empty() {
        return Err("the VS has no output signature".into());
    }
    Ok(dxc::compile_cached(&super::emit::rect_list_gs(&outputs), "main", "gs_6_6")?.0)
}

/// UCL shader ABI root signature (see the module docs); `graphics` allows an input layout.
pub fn abi_root_signature(dev: &ID3D12Device, graphics: bool) -> Result<ID3D12RootSignature, String> {
    abi_root_signature_with(dev, graphics, &[])
}

/// A static sampler (register `k`, space 1) from its S#; static samplers have only three
/// border colours (others: transparent black).
pub fn static_sampler_desc(k: u32, (w, comparison): &StaticSampler) -> D3D12_STATIC_SAMPLER_DESC {
    let d = crate::gpu::desc::sampler_d3d12(w, *comparison);
    let border = match d.BorderColor {
        [0.0, 0.0, 0.0, 1.0] => D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        [1.0, 1.0, 1.0, 1.0] => D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE,
        _ => D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
    };
    D3D12_STATIC_SAMPLER_DESC {
        Filter: d.Filter,
        AddressU: d.AddressU,
        AddressV: d.AddressV,
        AddressW: d.AddressW,
        MipLODBias: d.MipLODBias,
        MaxAnisotropy: d.MaxAnisotropy,
        ComparisonFunc: d.ComparisonFunc,
        BorderColor: border,
        MinLOD: d.MinLOD,
        MaxLOD: d.MaxLOD,
        ShaderRegister: k,
        RegisterSpace: 1,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// The ABI root signature with the pipeline's static samplers (registers 0.., space 1).
pub fn abi_root_signature_with(dev: &ID3D12Device, graphics: bool, samplers: &[StaticSampler]) -> Result<ID3D12RootSignature, String> {
    abi_signature(dev, graphics, samplers, 0, None)
}

/// The ABI root signature of a VS + PS pipeline whose `samplers` are the VS's first `vs` static
/// samplers, then the PS's (`stage_static_samplers`).
pub fn abi_graphics_root_signature_with(dev: &ID3D12Device, samplers: &[StaticSampler], vs: usize) -> Result<ID3D12RootSignature, String> {
    abi_signature_with_statics(dev, true, &stage_static_samplers(samplers, vs), None)
}

/// The ABI root signature of a direct 1-pass MS + PS pipeline whose `samplers` are the MS's
/// first `ms` static samplers, then the PS's (`stage_mesh_static_samplers`).
pub fn abi_mesh_graphics_root_signature_with(dev: &ID3D12Device, samplers: &[StaticSampler], ms: usize) -> Result<ID3D12RootSignature, String> {
    abi_signature_with_statics(dev, true, &stage_mesh_static_samplers(samplers, ms), None)
}

/// The static samplers of a pipeline whose `samplers` are the VS's first `vs`, then the PS's.
/// Each stage's take registers 0.. (space 1), so a PS is translated with `sampler_base` 0
/// whatever VS it is linked with; when both stages have some, they share those registers and
/// each stage sees only its own. With one stage's only (`vs` 0 or all), all stages see them.
pub fn stage_static_samplers(samplers: &[StaticSampler], vs: usize) -> Vec<D3D12_STATIC_SAMPLER_DESC> {
    stage_static_samplers_with(samplers, vs, D3D12_SHADER_VISIBILITY_VERTEX)
}

/// The static samplers of a direct 1-pass `ms_6_6` + `ps_6_6` pipeline whose `samplers` are the
/// MS's first `ms`, then the PS's.
pub fn stage_mesh_static_samplers(samplers: &[StaticSampler], ms: usize) -> Vec<D3D12_STATIC_SAMPLER_DESC> {
    stage_static_samplers_with(samplers, ms, D3D12_SHADER_VISIBILITY_MESH)
}

fn stage_static_samplers_with(
    samplers: &[StaticSampler],
    first: usize,
    first_visibility: D3D12_SHADER_VISIBILITY,
) -> Vec<D3D12_STATIC_SAMPLER_DESC> {
    let at = |s: &[StaticSampler], visibility| -> Vec<D3D12_STATIC_SAMPLER_DESC> {
        s.iter().enumerate().map(|(k, s)| D3D12_STATIC_SAMPLER_DESC { ShaderVisibility: visibility, ..static_sampler_desc(k as u32, s) }).collect()
    };
    if first == 0 || first >= samplers.len() {
        return at(samplers, D3D12_SHADER_VISIBILITY_ALL);
    }
    let (v, p) = samplers.split_at(first);
    let mut out = at(v, first_visibility);
    out.extend(at(p, D3D12_SHADER_VISIBILITY_PIXEL));
    out
}

/// The per-dispatch slab data used by a split compute pipeline. Direct command-list dispatches
/// keep root constants; an indirect-only pipeline can use a root CBV without changing their ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainSlabBinding {
    RootConstants,
    RootCbv,
}

/// Record all piece dispatches after the six common root views have been bound.
/// The slabs of at most `most` groups a chain runs a dispatch of `grid` groups in, as (first
/// group, groups): whole planes, else whole rows, else parts of one. Each uses the same scratch.
pub(crate) fn dispatch_slabs(grid: [u32; 3], most: u64) -> Vec<([u32; 3], [u32; 3])> {
    let [x, y, z] = grid;
    let fit = |n: u32, of: u64| (n as u64).min((most / of.max(1)).max(1)) as u32;
    let sx = fit(x, 1);
    let sy = if sx == x { fit(y, x as u64) } else { 1 };
    let sz = if sx == x && sy == y { fit(z, x as u64 * y as u64) } else { 1 };
    let at = |n: u32, step: u32| (0..n).step_by(step.max(1) as usize).map(move |k| (k, step.min(n - k)));
    let mut out = Vec::new();
    for (oz, nz) in at(z, sz) {
        for (oy, ny) in at(y, sy) {
            for (ox, nx) in at(x, sx) {
                out.push(([ox, oy, oz], [nx, ny, nz]));
            }
        }
    }
    out
}

#[inline]
unsafe fn uav_null_barrier(list: &ID3D12GraphicsCommandList) {
    crate::hle::d3d12x::barrier_stats::note_uav_null_split_chain();
    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }]);
}

use crate::hle::d3d12x::list_x::enhanced_barriers::SplitChainBarriers;

#[inline]
unsafe fn split_chain_inter_piece_barrier(list: &ID3D12GraphicsCommandList, barriers: &mut SplitChainBarriers<'_>) {
    if !barriers.emit() {
        uav_null_barrier(list);
    }
}

#[inline]
unsafe fn split_chain_trailing_barrier(list: &ID3D12GraphicsCommandList) {
    if crate::hle::d3d12x::list_x::enhanced_barriers::emit_split_chain_trailing(list) {
        return;
    }
    uav_null_barrier(list);
}

#[inline]
unsafe fn split_chain_pre_slicer_barrier(list: &ID3D12GraphicsCommandList) {
    if crate::hle::d3d12x::list_x::enhanced_barriers::emit_split_chain_pre_slicer(list) {
        return;
    }
    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }]);
}

/// Record a chain's precomputed `slabs` (`dispatch_slabs`) using `scratch`. `used`: the list (or
/// one before it) has used `scratch`. `bind_pipeline` sets each piece on `list` (on a title's
/// list: past the hook of a title's SetPipelineState). Emits a trailing `UAV(NULL)` barrier
/// whenever at least one piece dispatch was recorded so subsequent commands cannot observe
/// un-drained UAV writes from the final piece.
pub(crate) unsafe fn record_dispatch_chain_slabs<'a>(
    list: &ID3D12GraphicsCommandList, slabs: &[([u32; 3], [u32; 3])], scratch: &ID3D12Resource, used: bool,
    pieces: impl IntoIterator<Item = &'a ID3D12PipelineState> + Clone,
    mut bind_pipeline: impl FnMut(&ID3D12PipelineState),
) {
    list.SetComputeRootUnorderedAccessView(6, scratch.GetGPUVirtualAddress());
    let mut barriers = SplitChainBarriers::new(list);
    let mut emitted_slabs = false;
    for (slab, &(origin, size)) in slabs.iter().enumerate() {
        let ([x, y, z], [ox, oy, oz]) = (size, origin);
        for (i, piece) in pieces.clone().into_iter().enumerate() {
            if i != 0 || slab != 0 || used {
                split_chain_inter_piece_barrier(list, &mut barriers);
            }
            let constants = [x, y, z, i as u32, ox, oy, oz, 0];
            list.SetComputeRoot32BitConstants(7, 8, constants.as_ptr().cast(), 0);
            bind_pipeline(piece);
            list.Dispatch(x, y, z);
            emitted_slabs = true;
        }
    }
    if emitted_slabs {
        split_chain_trailing_barrier(list);
    }
}

/// A chain's dispatch of `grid` groups, `most` of them at once (`dispatch_slabs`). `used`: the
/// list (or one before it) has used `scratch`. `bind` sets each piece on `list` (on a title's
/// list: past the hook of a title's SetPipelineState).
pub(crate) unsafe fn record_dispatch_chain<'a>(
    list: &ID3D12GraphicsCommandList, grid: [u32; 3], most: u64, scratch: &ID3D12Resource, used: bool,
    pieces: impl IntoIterator<Item = &'a ID3D12PipelineState> + Clone,
    bind_pipeline: impl FnMut(&ID3D12PipelineState),
) {
    let slabs = dispatch_slabs(grid, most);
    record_dispatch_chain_slabs(list, &slabs, scratch, used, pieces, bind_pipeline);
}

/// One round of an indirect chain (written by `INDIRECT_SLICER`): the eight words a direct
/// dispatch sets as its root constants, then its Dispatch arguments, then a 4-byte GPU
/// `ExecuteIndirect` count (`1` for active rounds, `0` for empty/skipped rounds), shared by every
/// piece in that round (`chain_command_signature`).
pub(crate) const CHAIN_COMMAND_BYTES: u32 = 256;
pub(crate) const CHAIN_DISPATCH_AT: u64 = 32;
pub(crate) const CHAIN_ROUND_COUNT_AT: u64 = 48;
// (`chain_command_signature` reads the Dispatch arguments right after its eight root constants;
// `CHAIN_ROUND_COUNT_AT` sits in the 4-byte-aligned padding past the 12-byte dispatch arguments
// inside the same 256-byte round slot)
const _: () = assert!(CHAIN_DISPATCH_AT == 8 * 4);
const _: () = assert!(CHAIN_ROUND_COUNT_AT >= CHAIN_DISPATCH_AT + 12);
const _: () = assert!(CHAIN_ROUND_COUNT_AT % 4 == 0);
const _: () = assert!(CHAIN_ROUND_COUNT_AT + 4 <= CHAIN_COMMAND_BYTES as u64);

/// The command signature of a chain piece's indirect dispatch under the chain root signature
/// `rs` (`dispatch_chain_root_signature`): a round's eight words go to the root constants a
/// direct dispatch sets (parameter 7, `record_dispatch_chain`), then its Dispatch arguments. So
/// direct and indirect dispatches run the same pieces, built once under one root signature.
pub(crate) fn chain_command_signature(dev: &ID3D12Device, rs: &ID3D12RootSignature) -> Result<ID3D12CommandSignature, String> {
    // (by root signature, kept alive here so its address names no other)
    static MADE: Mutex<Vec<(ID3D12RootSignature, ID3D12CommandSignature)>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap();
    if let Some((_, sig)) = made.iter().find(|m| windows::core::Interface::as_raw(&m.0) == windows::core::Interface::as_raw(rs)) {
        return Ok(sig.clone());
    }
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 { Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 { RootParameterIndex: 7, DestOffsetIn32BitValues: 0, Num32BitValuesToSet: 8 } },
        },
        D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: CHAIN_COMMAND_BYTES, NumArgumentDescs: 2, pArgumentDescs: args.as_ptr(), NodeMask: 0 };
    let mut sig = None;
    unsafe { dev.CreateCommandSignature(&desc, rs, &mut sig) }.map_err(|e| format!("CreateCommandSignature (chain): {e}"))?;
    let sig: ID3D12CommandSignature = sig.ok_or("CreateCommandSignature (chain)")?;
    made.push((rs.clone(), sig.clone()));
    Ok(sig)
}

pub(crate) fn dispatch_command_signature(dev: &ID3D12Device) -> Result<ID3D12CommandSignature, String> {
    static MADE: Mutex<Option<(usize, ID3D12CommandSignature)>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap();
    if let Some((_, sig)) = made.as_ref().filter(|m| m.0 == windows::core::Interface::as_raw(dev) as usize) {
        return Ok(sig.clone());
    }
    let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
    let mut sig = None;
    unsafe { dev.CreateCommandSignature(&desc, None, &mut sig) }.map_err(|e| format!("CreateCommandSignature: {e}"))?;
    let sig: ID3D12CommandSignature = sig.ok_or("CreateCommandSignature")?;
    *made = Some((windows::core::Interface::as_raw(dev) as usize, sig.clone()));
    Ok(sig)
}

const INDIRECT_SLICER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint rounds; uint most; };
ByteAddressBuffer args : register(t0);
RWByteAddressBuffer cmds : register(u0);
void put(uint r, uint3 n, uint3 o) {
    uint at = r * 256;
    cmds.Store4(at, uint4(n, 0));
    cmds.Store4(at + 16, uint4(o, 0));
    cmds.Store3(at + 32, n);
    cmds.Store(at + 48, all(n != 0) ? 1u : 0u);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = min(args.Load3(0), 65535);
    uint3 s;
    s.x = min(g.x, max(most, 1));
    s.y = s.x == g.x ? min(g.y, max(most / max(g.x, 1), 1)) : 1;
    s.z = s.x == g.x && s.y == g.y ? min(g.z, max(most / max(g.x, 1) / max(g.y, 1), 1)) : 1;
    // Empty axes can have zero slab size. Round counts must be well-defined
    // even for a no-op, before the grid test suppresses all stores of work.
    s = max(s, 1u);
    uint3 c = (g + s - 1) / s;
    bool partial = any(g == 0) ? false : c.x > rounds || c.y > rounds / max(c.x, 1) || c.z > rounds / max(c.x * c.y, 1);
    uint r = 0;
    if (!partial && all(g != 0))
        for (uint oz = 0; oz < g.z; oz += s.z)
            for (uint oy = 0; oy < g.y; oy += s.y)
                for (uint ox = 0; ox < g.x; ox += s.x) {
                    uint3 o = uint3(ox, oy, oz);
                    put(r++, min(s, g - o), o);
                }
    for (; r < rounds; r++) put(r, 0, 0);
    uint at = rounds * 256;
    cmds.Store3(at, partial ? g : 0);
}
"#;

/// Opt-in stats variant of `INDIRECT_SLICER` (`UCL_SPLIT_INDIRECT_STATS=1`): adds root constant
/// `has_whole` (`b0`, 3 dwords) and root UAV `stats` (`u1`, 32 `u32` words = 128 bytes).
const INDIRECT_SLICER_STATS: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint rounds; uint most; uint has_whole; };
ByteAddressBuffer args : register(t0);
RWByteAddressBuffer cmds : register(u0);
RWByteAddressBuffer stats : register(u1);
void put(uint r, uint3 n, uint3 o) {
    uint at = r * 256;
    cmds.Store4(at, uint4(n, 0));
    cmds.Store4(at + 16, uint4(o, 0));
    cmds.Store3(at + 32, n);
    cmds.Store(at + 48, all(n != 0) ? 1u : 0u);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = min(args.Load3(0), 65535);
    uint3 s;
    s.x = min(g.x, max(most, 1));
    s.y = s.x == g.x ? min(g.y, max(most / max(g.x, 1), 1)) : 1;
    s.z = s.x == g.x && s.y == g.y ? min(g.z, max(most / max(g.x, 1) / max(g.y, 1), 1)) : 1;
    // Empty axes can have zero slab size. Round counts must be well-defined
    // even for a no-op, before the grid test suppresses all stores of work.
    s = max(s, 1u);
    uint3 c = (g + s - 1) / s;
    bool partial = any(g == 0) ? false : c.x > rounds || c.y > rounds / max(c.x, 1) || c.z > rounds / max(c.x * c.y, 1);
    uint r = 0;
    if (!partial && all(g != 0))
        for (uint oz = 0; oz < g.z; oz += s.z)
            for (uint oy = 0; oy < g.y; oy += s.y)
                for (uint ox = 0; ox < g.x; ox += s.x) {
                    uint3 o = uint3(ox, oy, oz);
                    put(r++, min(s, g - o), o);
                }
    uint used = r;
    for (; r < rounds; r++) put(r, 0, 0);
    uint at = rounds * 256;
    cmds.Store3(at, partial ? g : 0);
    uint prev;
    stats.InterlockedAdd(0u, 1u, prev);
    // Slots 24..31 classify the already loaded grid. The upper clamp preserves every zero bit.
    uint zero_mask = (g.x == 0u ? 1u : 0u) | (g.y == 0u ? 2u : 0u) | (g.z == 0u ? 4u : 0u);
    stats.InterlockedAdd(96u + zero_mask * 4u, 1u, prev);
    if (any(g == 0)) {
        stats.InterlockedAdd(4u, 1u, prev);
        stats.InterlockedAdd(20u, 1u, prev);
    } else {
        uint xy = c.x * c.y;
        uint needed = c.z > (0xffffffffu / xy) ? 0xffffffffu : (xy * c.z);
        stats.InterlockedMax(16u, needed, prev);
        if (partial) {
            stats.InterlockedAdd(has_whole != 0u ? 8u : 12u, 1u, prev);
        } else {
            uint bin = used <= 16u ? (5u + used) : (used <= 32u ? 22u : 23u);
            stats.InterlockedAdd(bin * 4u, 1u, prev);
        }
    }
}
"#;

/// Count-buffer variant of `INDIRECT_SLICER` (`UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=1`):
/// writes two 4-byte `u32` GPU execute counts right after the 12-byte whole-tail dispatch args
/// at `at = rounds * 256`:
///   `at + 16`: `r0_active` (`1` when `!partial && all(g != 0)`, else `0`)
///   `at + 20`: `whole_tail_active` (`1` when `partial`, else `0`)
/// Mutual exclusion guarantees at most one of the two counts is `1`, and `zero_grid` writes `0`
/// to both so every piece and whole-tail `ExecuteIndirect` is skipped on the GPU.
const INDIRECT_SLICER_COUNT: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer C : register(b0) { uint rounds; uint most; };
ByteAddressBuffer args : register(t0);
RWByteAddressBuffer cmds : register(u0);
void put(uint r, uint3 n, uint3 o) {
    uint at = r * 256;
    cmds.Store4(at, uint4(n, 0));
    cmds.Store4(at + 16, uint4(o, 0));
    cmds.Store3(at + 32, n);
    cmds.Store(at + 48, all(n != 0) ? 1u : 0u);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = min(args.Load3(0), 65535);
    uint3 s;
    s.x = min(g.x, max(most, 1));
    s.y = s.x == g.x ? min(g.y, max(most / max(g.x, 1), 1)) : 1;
    s.z = s.x == g.x && s.y == g.y ? min(g.z, max(most / max(g.x, 1) / max(g.y, 1), 1)) : 1;
    // Empty axes can have zero slab size. Round counts must be well-defined
    // even for a no-op, before the grid test suppresses all stores of work.
    s = max(s, 1u);
    uint3 c = (g + s - 1) / s;
    bool partial = any(g == 0) ? false : c.x > rounds || c.y > rounds / max(c.x, 1) || c.z > rounds / max(c.x * c.y, 1);
    uint r = 0;
    if (!partial && all(g != 0))
        for (uint oz = 0; oz < g.z; oz += s.z)
            for (uint oy = 0; oy < g.y; oy += s.y)
                for (uint ox = 0; ox < g.x; ox += s.x) {
                    uint3 o = uint3(ox, oy, oz);
                    put(r++, min(s, g - o), o);
                }
    uint used = r;
    for (; r < rounds; r++) put(r, 0, 0);
    uint at = rounds * 256;
    cmds.Store3(at, partial ? g : 0);
    cmds.Store(at + 16, used != 0u ? 1u : 0u);
    cmds.Store(at + 20, partial ? 1u : 0u);
}
"#;

/// Combined count-buffer + GPU rounds histogram slicer (`UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=1`
/// with `UCL_SPLIT_INDIRECT_STATS=1`): preserves exact 24-word histogram accounting in `u1`
/// while writing `r0_active` (`at + 16`) and `whole_tail_active` (`at + 20`).
const INDIRECT_SLICER_COUNT_STATS: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint rounds; uint most; uint has_whole; };
ByteAddressBuffer args : register(t0);
RWByteAddressBuffer cmds : register(u0);
RWByteAddressBuffer stats : register(u1);
void put(uint r, uint3 n, uint3 o) {
    uint at = r * 256;
    cmds.Store4(at, uint4(n, 0));
    cmds.Store4(at + 16, uint4(o, 0));
    cmds.Store3(at + 32, n);
    cmds.Store(at + 48, all(n != 0) ? 1u : 0u);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = min(args.Load3(0), 65535);
    uint3 s;
    s.x = min(g.x, max(most, 1));
    s.y = s.x == g.x ? min(g.y, max(most / max(g.x, 1), 1)) : 1;
    s.z = s.x == g.x && s.y == g.y ? min(g.z, max(most / max(g.x, 1) / max(g.y, 1), 1)) : 1;
    // Empty axes can have zero slab size. Round counts must be well-defined
    // even for a no-op, before the grid test suppresses all stores of work.
    s = max(s, 1u);
    uint3 c = (g + s - 1) / s;
    bool partial = any(g == 0) ? false : c.x > rounds || c.y > rounds / max(c.x, 1) || c.z > rounds / max(c.x * c.y, 1);
    uint r = 0;
    if (!partial && all(g != 0))
        for (uint oz = 0; oz < g.z; oz += s.z)
            for (uint oy = 0; oy < g.y; oy += s.y)
                for (uint ox = 0; ox < g.x; ox += s.x) {
                    uint3 o = uint3(ox, oy, oz);
                    put(r++, min(s, g - o), o);
                }
    uint used = r;
    for (; r < rounds; r++) put(r, 0, 0);
    uint at = rounds * 256;
    cmds.Store3(at, partial ? g : 0);
    cmds.Store(at + 16, used != 0u ? 1u : 0u);
    cmds.Store(at + 20, partial ? 1u : 0u);
    uint prev;
    stats.InterlockedAdd(0u, 1u, prev);
    // Slots 24..31 classify the already loaded grid. The upper clamp preserves every zero bit.
    uint zero_mask = (g.x == 0u ? 1u : 0u) | (g.y == 0u ? 2u : 0u) | (g.z == 0u ? 4u : 0u);
    stats.InterlockedAdd(96u + zero_mask * 4u, 1u, prev);
    if (any(g == 0)) {
        stats.InterlockedAdd(4u, 1u, prev);
        stats.InterlockedAdd(20u, 1u, prev);
    } else {
        uint xy = c.x * c.y;
        uint needed = c.z > (0xffffffffu / xy) ? 0xffffffffu : (xy * c.z);
        stats.InterlockedMax(16u, needed, prev);
        if (partial) {
            stats.InterlockedAdd(has_whole != 0u ? 8u : 12u, 1u, prev);
        } else {
            uint bin = used <= 16u ? (5u + used) : (used <= 32u ? 22u : 23u);
            stats.InterlockedAdd(bin * 4u, 1u, prev);
        }
    }
}
"#;

pub(crate) const CHAIN_TAIL_DISPATCH_BYTES: u64 = 12;
pub(crate) const CHAIN_R0_COUNT_OFFSET: u64 = 16;
pub(crate) const CHAIN_WHOLE_COUNT_OFFSET: u64 = 20;
pub(crate) const CHAIN_COUNT_TAIL_BYTES: u64 = 24;
const _: () = assert!(CHAIN_R0_COUNT_OFFSET >= CHAIN_TAIL_DISPATCH_BYTES && CHAIN_R0_COUNT_OFFSET % 4 == 0);
const _: () = assert!(CHAIN_WHOLE_COUNT_OFFSET >= CHAIN_R0_COUNT_OFFSET + 4 && CHAIN_WHOLE_COUNT_OFFSET % 4 == 0);
const _: () = assert!(CHAIN_COUNT_TAIL_BYTES >= CHAIN_WHOLE_COUNT_OFFSET + 4);

pub(crate) fn chain_tail_offset(rounds: u32) -> u64 {
    u64::from(rounds) * u64::from(CHAIN_COMMAND_BYTES)
}

pub(crate) fn chain_r0_count_offset(rounds: u32) -> u64 {
    chain_tail_offset(rounds) + CHAIN_R0_COUNT_OFFSET
}

pub(crate) fn chain_whole_count_offset(rounds: u32) -> u64 {
    chain_tail_offset(rounds) + CHAIN_WHOLE_COUNT_OFFSET
}

pub(crate) fn chain_commands_bytes(rounds: u32, count_buf: bool) -> u64 {
    chain_tail_offset(rounds) + if count_buf { CHAIN_COUNT_TAIL_BYTES } else { CHAIN_TAIL_DISPATCH_BYTES }
}

fn build_indirect_slicer(
    dev: &ID3D12Device, source: &str, label: &str,
) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    let dxil = super::dxc::compile(source, "main", "cs_6_0", &[])?;
    unsafe {
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).map_err(|e| format!("{label} root signature: {e}"))?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: std::mem::transmute_copy(&rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() }, ..Default::default() };
        let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&desc).map_err(|e| format!("{label} pipeline: {e}"))?;
        Ok((rs, pso))
    }
}

fn indirect_slicer(dev: &ID3D12Device) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    static MADE: Mutex<Option<(usize, ID3D12RootSignature, ID3D12PipelineState)>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap();
    if let Some((_, rs, pso)) = made.as_ref().filter(|m| m.0 == windows::core::Interface::as_raw(dev) as usize) {
        return Ok((rs.clone(), pso.clone()));
    }
    let (rs, pso) = build_indirect_slicer(dev, INDIRECT_SLICER, "indirect slicer")?;
    *made = Some((windows::core::Interface::as_raw(dev) as usize, rs.clone(), pso.clone()));
    Ok((rs, pso))
}

fn indirect_slicer_stats(dev: &ID3D12Device) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    static MADE: Mutex<Option<(usize, ID3D12RootSignature, ID3D12PipelineState)>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap();
    if let Some((_, rs, pso)) = made.as_ref().filter(|m| m.0 == windows::core::Interface::as_raw(dev) as usize) {
        return Ok((rs.clone(), pso.clone()));
    }
    let (rs, pso) = build_indirect_slicer(dev, INDIRECT_SLICER_STATS, "indirect slicer stats")?;
    *made = Some((windows::core::Interface::as_raw(dev) as usize, rs.clone(), pso.clone()));
    Ok((rs, pso))
}

fn indirect_slicer_count(dev: &ID3D12Device) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    static MADE: Mutex<Option<(usize, ID3D12RootSignature, ID3D12PipelineState)>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap();
    if let Some((_, rs, pso)) = made.as_ref().filter(|m| m.0 == windows::core::Interface::as_raw(dev) as usize) {
        return Ok((rs.clone(), pso.clone()));
    }
    let (rs, pso) = build_indirect_slicer(dev, INDIRECT_SLICER_COUNT, "indirect slicer count")?;
    *made = Some((windows::core::Interface::as_raw(dev) as usize, rs.clone(), pso.clone()));
    Ok((rs, pso))
}

fn indirect_slicer_count_stats(dev: &ID3D12Device) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    static MADE: Mutex<Option<(usize, ID3D12RootSignature, ID3D12PipelineState)>> = Mutex::new(None);
    let mut made = MADE.lock().unwrap();
    if let Some((_, rs, pso)) = made.as_ref().filter(|m| m.0 == windows::core::Interface::as_raw(dev) as usize) {
        return Ok((rs.clone(), pso.clone()));
    }
    let (rs, pso) = build_indirect_slicer(dev, INDIRECT_SLICER_COUNT_STATS, "indirect slicer count stats")?;
    *made = Some((windows::core::Interface::as_raw(dev) as usize, rs.clone(), pso.clone()));
    Ok((rs, pso))
}

#[cfg(test)]
pub(crate) unsafe fn chain_commands_buffer(dev: &ID3D12Device, rounds: u32) -> Option<ID3D12Resource> {
    chain_commands_storage(dev, chain_tail_offset(rounds) + 12)
}

pub(crate) unsafe fn chain_commands_storage(dev: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let mut resource = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() },
        D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut resource).ok()?;
    resource
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_indirect_slicer_bound(
    list: &ID3D12GraphicsCommandList, rs: &ID3D12RootSignature, pso: &ID3D12PipelineState,
    args: u64, rounds: u32, most: u64, out: &ID3D12Resource,
    stats: Option<(u64, bool)>,
    mut bind_pipeline: impl FnMut(&ID3D12PipelineState),
) {
    let most = most.min(u64::from(u32::MAX)) as u32;
    list.SetComputeRootSignature(rs);
    bind_pipeline(pso);
    match stats {
        None => {
            let constants = [rounds, most];
            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, args);
            list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
        }
        Some((stats_va, has_whole)) => {
            let constants = [rounds, most, u32::from(has_whole)];
            list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, args);
            list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, stats_va);
        }
    }
    // Strictly outside `match stats` so both base and stats slicer variants drain prior UAV
    // writes before Dispatch(1, 1, 1) and transition `out` before the barrierless `(r=0, p=0)` EI.
    split_chain_pre_slicer_barrier(list);
    list.Dispatch(1, 1, 1);
    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
            pResource: std::mem::transmute_copy(out), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            StateAfter: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER }) } }]);
}

pub(crate) unsafe fn record_indirect_slicer(
    list: &ID3D12GraphicsCommandList, args: u64, rounds: u32, most: u64, out: &ID3D12Resource,
    bind_pipeline: impl FnMut(&ID3D12PipelineState),
) -> Result<(), String> {
    record_indirect_slicer_with(list, args, rounds, most, out, None, bind_pipeline)
}

/// Record the indirect slicer; when `stats` is `None`, runs the untouched `INDIRECT_SLICER`
/// with zero extra root parameters, UAVs, or GPU atomics. When `Some((stats_va, has_whole))`,
/// runs `INDIRECT_SLICER_STATS` writing its 32-word histogram to `u1`.
pub(crate) unsafe fn record_indirect_slicer_with(
    list: &ID3D12GraphicsCommandList, args: u64, rounds: u32, most: u64, out: &ID3D12Resource,
    stats: Option<(u64, bool)>,
    bind_pipeline: impl FnMut(&ID3D12PipelineState),
) -> Result<(), String> {
    let mut dev = None;
    list.GetDevice(&mut dev).map_err(|e| e.to_string())?;
    let dev = dev.ok_or("device")?;
    let (rs, pso) = match stats {
        None => indirect_slicer(&dev)?,
        Some(_) => indirect_slicer_stats(&dev)?,
    };
    record_indirect_slicer_bound(list, &rs, &pso, args, rounds, most, out, stats, bind_pipeline);
    Ok(())
}

/// Record the count-buffer indirect slicer (`UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=1`): writes
/// `r0_active` (`tail_offset + 16`) and `whole_tail_active` (`tail_offset + 20`) into `out` so
/// piece and whole-tail `ExecuteIndirect`s skip inactive work on the GPU. Preserves exact 32-word
/// histogram accounting in `u1` when `stats` is `Some((stats_va, has_whole))`.
pub(crate) unsafe fn record_indirect_slicer_count_with(
    list: &ID3D12GraphicsCommandList, args: u64, rounds: u32, most: u64, out: &ID3D12Resource,
    stats: Option<(u64, bool)>,
    bind_pipeline: impl FnMut(&ID3D12PipelineState),
) -> Result<(), String> {
    let mut dev = None;
    list.GetDevice(&mut dev).map_err(|e| e.to_string())?;
    let dev = dev.ok_or("device")?;
    let (rs, pso) = match stats {
        None => indirect_slicer_count(&dev)?,
        Some(_) => indirect_slicer_count_stats(&dev)?,
    };
    record_indirect_slicer_bound(list, &rs, &pso, args, rounds, most, out, stats, bind_pipeline);
    Ok(())
}

/// Complete the command-storage state cycle. A closed list can then be submitted repeatedly, and
/// another indirect dispatch recorded later on this list can overwrite the same commands at zero.
pub(crate) unsafe fn restore_indirect_commands(list: &ID3D12GraphicsCommandList, commands: &ID3D12Resource) {
    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
            pResource: std::mem::transmute_copy(commands), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            StateBefore: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS }) } }]);
}

/// The pieces of a chain for the `rounds` the slicer wrote into `commands`, under the chain root
/// signature: `sig` is its `chain_command_signature`. Each piece `ExecuteIndirect` passes
/// `commands` at `offset + CHAIN_ROUND_COUNT_AT` as `pCountBuffer` (`1` for active rounds, `0`
/// for trailing empty, zero-grid, or partial-overflow rounds) so inactive rounds skip dispatch
/// launch on the GPU front-end with zero extra command-buffer bytes. Assumes
/// `record_indirect_slicer` ran immediately prior (its leading `UAV(NULL)` barrier already drains
/// any earlier writes to `scratch` and title UAVs, so `(r == 0, piece == 0)` needs no extra UAV
/// barrier). Emits a trailing `UAV(NULL)` barrier after the final piece when at least one
/// `ExecuteIndirect` was recorded, preventing RAW hazards when `used == rounds` (no trailing empty
/// rounds to flush the last piece's writes before `restore_indirect_commands` and subsequent title
/// consumers).
pub(crate) unsafe fn record_dispatch_chain_indirect<'a>(
    list: &ID3D12GraphicsCommandList, sig: &ID3D12CommandSignature, commands: &ID3D12Resource, rounds: u32,
    scratch: &ID3D12Resource, pieces: impl IntoIterator<Item = &'a ID3D12PipelineState> + Clone,
    mut bind_pipeline: impl FnMut(&ID3D12PipelineState),
) {
    list.SetComputeRootUnorderedAccessView(6, scratch.GetGPUVirtualAddress());
    let mut barriers = SplitChainBarriers::new(list);
    let mut emitted_indirect = false;
    for r in 0..rounds {
        let offset = u64::from(r) * u64::from(CHAIN_COMMAND_BYTES);
        let count_offset = offset + CHAIN_ROUND_COUNT_AT;
        for (i, piece) in pieces.clone().into_iter().enumerate() {
            if r != 0 || i != 0 {
                split_chain_inter_piece_barrier(list, &mut barriers);
            }
            bind_pipeline(piece);
            list.ExecuteIndirect(sig, 1, commands, offset, commands, count_offset);
            emitted_indirect = true;
        }
    }
    if emitted_indirect {
        split_chain_trailing_barrier(list);
    }
}

/// Single-round (`rounds == 1`) count-buffer piece chain for `UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=1`.
/// Executes each piece with `MaxCommandCount = 1` and `pCountBuffer = commands` at
/// `r0_count_offset` (`tail_offset + 16`). Assumes `record_indirect_slicer_count_with` ran
/// immediately prior: its leading `UAV(NULL)` barrier already drains any earlier list or dispatch
/// writes to Tier-1 shared or private `scratch` and title UAVs (and `whole` never touches `scratch`
/// and is mutually exclusive with `r0_active`), so piece 0 needs no extra UAV barrier; emits
/// `P - 1` `UAV(NULL)` barriers between pieces `1..P` plus 1 trailing `UAV(NULL)` barrier after
/// the final piece (`P` total when `P > 0`) to drain the last piece's UAV writes.
pub(crate) unsafe fn record_dispatch_chain_indirect_r1<'a>(
    list: &ID3D12GraphicsCommandList, sig: &ID3D12CommandSignature, commands: &ID3D12Resource,
    r0_count_offset: u64, scratch: &ID3D12Resource,
    pieces: impl IntoIterator<Item = &'a ID3D12PipelineState>,
    mut bind_pipeline: impl FnMut(&ID3D12PipelineState),
) {
    list.SetComputeRootUnorderedAccessView(6, scratch.GetGPUVirtualAddress());
    let mut barriers = SplitChainBarriers::new(list);
    let mut emitted_r1 = false;
    for (i, piece) in pieces.into_iter().enumerate() {
        if i != 0 {
            split_chain_inter_piece_barrier(list, &mut barriers);
        }
        bind_pipeline(piece);
        list.ExecuteIndirect(sig, 1, commands, 0, commands, r0_count_offset);
        emitted_r1 = true;
    }
    if emitted_r1 {
        split_chain_trailing_barrier(list);
    }
}

pub(crate) fn dispatch_chain_root_signature(dev: &ID3D12Device, samplers: &[StaticSampler]) -> Result<ID3D12RootSignature, String> {
    abi_signature(dev, false, samplers, 0, Some(ChainSlabBinding::RootConstants))
}

/// Pre-run screening handle over UCL's real indirect dispatch-chain recording path
/// (`INDIRECT_SLICER` + `chain_command_signature` + `record_dispatch_chain_indirect`).
#[doc(hidden)]
pub struct IndirectDispatchChainScreen {
    pub root_signature: ID3D12RootSignature,
    pub command_signature: ID3D12CommandSignature,
}

#[doc(hidden)]
impl IndirectDispatchChainScreen {
    pub fn new(dev: &ID3D12Device) -> Result<Self, String> {
        let root_signature = dispatch_chain_root_signature(dev, &[])?;
        let command_signature = chain_command_signature(dev, &root_signature)?;
        Ok(Self { root_signature, command_signature })
    }

    pub unsafe fn alloc_commands(dev: &ID3D12Device, rounds: u32) -> Option<ID3D12Resource> {
        chain_commands_storage(dev, chain_tail_offset(rounds) + 12)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record<'a>(
        &self,
        list: &ID3D12GraphicsCommandList,
        args_va: u64,
        rounds: u32,
        most: u64,
        commands: &ID3D12Resource,
        scratch: &ID3D12Resource,
        pieces: impl IntoIterator<Item = &'a ID3D12PipelineState> + Clone,
        bind_chain_roots: impl FnOnce(&ID3D12GraphicsCommandList, &ID3D12RootSignature),
    ) -> Result<(), String> {
        record_indirect_slicer(list, args_va, rounds, most, commands, |slicer| {
            list.SetPipelineState(slicer);
        })?;
        bind_chain_roots(list, &self.root_signature);
        record_dispatch_chain_indirect(
            list,
            &self.command_signature,
            commands,
            rounds,
            scratch,
            pieces,
            |piece| {
                list.SetPipelineState(piece);
            },
        );
        restore_indirect_commands(list, commands);
        Ok(())
    }
}

/// A split-pipeline root signature specialized for indirect dispatch. Its pipeline states must
/// remain separate from those made by `dispatch_chain_root_signature` because their root ABIs differ.
#[allow(dead_code)]
pub(crate) fn dispatch_chain_indirect_root_signature(dev: &ID3D12Device, samplers: &[StaticSampler]) -> Result<ID3D12RootSignature, String> {
    abi_signature(dev, false, samplers, 0, Some(ChainSlabBinding::RootCbv))
}

fn chain_slab_parameter(binding: ChainSlabBinding) -> D3D12_ROOT_PARAMETER1 {
    let (ty, value) = match binding {
        ChainSlabBinding::RootConstants => (
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            D3D12_ROOT_PARAMETER1_0 { Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0, RegisterSpace: 2, Num32BitValues: 8,
            } },
        ),
        ChainSlabBinding::RootCbv => (
            D3D12_ROOT_PARAMETER_TYPE_CBV,
            D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0, RegisterSpace: 2, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            } },
        ),
    };
    D3D12_ROOT_PARAMETER1 { ParameterType: ty, Anonymous: value, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL }
}

fn abi_signature(
    dev: &ID3D12Device, graphics: bool, samplers: &[StaticSampler], vs: usize, split: Option<ChainSlabBinding>,
) -> Result<ID3D12RootSignature, String> {
    abi_signature_with_statics(dev, graphics, &stage_static_samplers(samplers, vs), split)
}

fn abi_signature_with_statics(
    dev: &ID3D12Device, graphics: bool, statics: &[D3D12_STATIC_SAMPLER_DESC], split: Option<ChainSlabBinding>,
) -> Result<ID3D12RootSignature, String> {
    unsafe {
        // u0 io, u1 res, u2..u5 the memory windows (`gpu::uma`; unused ones need no binding)
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = (0..6)
            .map(|i| D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: i, RegisterSpace: 0, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            })
            .collect();
        if let Some(binding) = split {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0, RegisterSpace: 2, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
            params.push(chain_slab_parameter(binding));
        }
        let mut flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
        if graphics {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        }
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: statics.len() as u32,
                    pStaticSamplers: if statics.is_empty() { std::ptr::null() } else { statics.as_ptr() },
                    Flags: flags,
                },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).map_err(|e| format!("{e}"))?;
        let blob = blob.ok_or("root signature")?;
        dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).map_err(|e| format!("CreateRootSignature: {e}"))
    }
}

#[cfg(test)]
mod slab_tests;

#[cfg(test)]
mod shader_cache_tests;

#[cfg(test)]
mod direct_probe_tests;

#[cfg(test)]
mod compile_time_bench_tests;

#[cfg(test)]
mod tgsm_overflow_tests {
    #![cfg(feature = "t-recomp")]
    use super::*;

    fn synthetic_compute_container(code: &[u8], threads: [u32; 3], lds_bytes: u32, hash_tag: [u8; 20]) -> Vec<u8> {
        use crate::gpu::xbox::tests::{container, dxil_part, fssm};
        assert_eq!(lds_bytes % 512, 0);
        let mut f = fssm(code, &[(6, 3)]);
        let rsrc2 = (lds_bytes / 512) << 15;
        // Stage 0 descriptor sits at +0x100; COMPUTE_PGM_RSRC2 at +0x38, numthreads at +0x3C..+0x48.
        f[0x138..0x13C].copy_from_slice(&rsrc2.to_le_bytes());
        f[0x13C..0x140].copy_from_slice(&threads[0].to_le_bytes());
        f[0x140..0x144].copy_from_slice(&threads[1].to_le_bytes());
        f[0x144..0x148].copy_from_slice(&threads[2].to_le_bytes());
        container(&[
            (b"SFI0", &[0; 8]),
            (b"HASH", &hash_tag),
            (b"DXIL", &dxil_part(5, &[f])),
        ])
    }

    fn tgsm_lds_bpermute_code() -> Vec<u8> {
        let ins = |n: &str, e: &str, f: &[(&str, u64)]| crate::gpu::rdna2::encode(n, e, f, None).unwrap();
        let ins_lit = |n: &str, e: &str, f: &[(&str, u64)], lit: u32| crate::gpu::rdna2::encode(n, e, f, Some(lit)).unwrap();
        [
            ins_lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)], 7552),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 1)]),
            ins_lit("V_OR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 1)], 0xA500_0000),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 2), ("DATA0", 3)]),
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 161), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 4)]),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 4), ("DATA0", 3)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 2)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 10), ("DATA", 8), ("SADDR", 125)]),
            ins_lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 255), ("VSRC1", 10)], 256 * 4),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 12), ("DATA", 5), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat()
    }

    #[test]
    fn production_console_cs_tgsm_overflow_fails_closed_caches_refusal_and_allows_31232b() {
        let _pp = crate::gpu::recomp::emit::set_x64_partner_present_verified_for_test(true);
        let code = tgsm_lds_bpermute_code();
        let overflow_blob = synthetic_compute_container(&code, [256, 1, 1], 32_256, *b"TGSM_OVERFLOW_32256!");
        let fit_blob = synthetic_compute_container(&code, [256, 1, 1], 31_232, *b"TGSM_SINGLEBUF_31232");
        let hlsl_fit_blob = synthetic_compute_container(&code, [256, 1, 1], 30_208, *b"TGSM_HLSL_FIT_30208!");

        let overflow_cs = compute_interface(&overflow_blob).expect("parse 32_256 B compute container");
        assert_eq!(overflow_cs.threads, [256, 1, 1]);
        assert_eq!(overflow_cs.lds_bytes, Some(32_256));
        let fit_cs = compute_interface(&fit_blob).expect("parse 31_232 B compute container");
        assert_eq!(fit_cs.threads, [256, 1, 1]);
        assert_eq!(fit_cs.lds_bytes, Some(31_232));

        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ucl-tgsm-overflow-{}-{nonce}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = Mutex::new(ShaderCache::new(64 << 20));

        // 1. First call on 32_256 B container fails closed with TGSM overflow on both direct DXIL
        //    and HLSL fallback, incrementing attempt counters and recording the unique shader.
        let before = tgsm_overflow_totals();
        let err1 = console_to_dxil_in_cache(&dir, &cache, &overflow_blob, Stage::Compute, 0, true, 1, 0, false)
            .err()
            .expect("32_256 B compute container with 256 threads + ds_bpermute_b32 must fail closed");
        assert!(err1.contains("TGSM overflow"), "expected TGSM overflow error, got: {err1}");
        assert!(err1.contains("HLSL TGSM overflow"), "expected HLSL TGSM guard refusal, got: {err1}");
        assert!(cache.lock().unwrap().entries.is_empty(), "refused shader must never enter RAM ShaderCache");

        let after1 = tgsm_overflow_totals();
        assert!(
            after1.hlsl_attempts >= before.hlsl_attempts + 1,
            "expected hlsl_attempts to increment: before={before:?} after={after1:?}"
        );
        if crate::gpu::dxil::kernel::enabled() || huge_direct_min().is_some() {
            assert!(
                after1.direct_attempts >= before.direct_attempts + 1,
                "expected direct_attempts to increment: before={before:?} after={after1:?}"
            );
            assert!(
                after1.attempts >= before.attempts + 2,
                "expected attempts to include direct + hlsl: before={before:?} after={after1:?}"
            );
        }
        assert!(after1.unique >= 1, "expected unique >= 1: {after1:?}");
        let overflow_hash = crate::gpu::shader::fnv64(&overflow_blob);
        assert!(
            TGSM_OVERFLOW_UNIQUE
                .get()
                .is_some_and(|m| m.lock().unwrap_or_else(|e| e.into_inner()).contains(&overflow_hash)),
            "unique TGSM overflow set must record the overflow container"
        );

        // 2. Second call on the same container & cache hits the cached refusal without re-running
        //    DXC or silently succeeding.
        let err2 = console_to_dxil_in_cache(&dir, &cache, &overflow_blob, Stage::Compute, 0, true, 1, 0, false)
            .err()
            .expect("repeat call on overflowing 32_256 B container must remain refused");
        assert_eq!(err2, err1, "repeat call must return the exact cached refusal");
        assert!(cache.lock().unwrap().entries.is_empty(), "repeat refused shader must not enter RAM ShaderCache");

        if cache_allowed(Stage::Compute, |n| std::env::var_os(n).is_some()) && translated::identity() != 0 {
            let cached_err = translated::cached_for_ps(
                &dir,
                &overflow_blob,
                Stage::Compute,
                0,
                1,
                true,
                0,
                false,
                || panic!("repeat call must hit cached refusal instead of re-translating or invoking DXC"),
            )
            .err()
            .expect("cached refusal must return Err");
            assert_eq!(cached_err, err1);
        } else {
            let mut calls = 0usize;
            let r1 = translated::cached_rerouted_for_ps(
                &dir,
                0x5447_534d,
                0x1111_2222,
                &overflow_blob,
                Stage::Compute,
                0,
                1,
                true,
                0,
                false,
                || {
                    calls += 1;
                    compile_console_shader(&overflow_blob, Stage::Compute, 0, 1, true, 0, false)
                },
            )
            .err()
            .expect("first refusal must fail closed");
            assert!(r1.contains("HLSL TGSM overflow"), "{r1}");
            let r2 = translated::cached_rerouted_for_ps(
                &dir,
                0x5447_534d,
                0x1111_2222,
                &overflow_blob,
                Stage::Compute,
                0,
                1,
                true,
                0,
                false,
                || panic!("repeat call must hit cached refusal"),
            )
            .err()
            .expect("second refusal must hit cache");
            assert_eq!(r2, r1);
            assert_eq!(calls, 1);
        }

        // HLSL rejects 31_232 B (7808 > 7671) and keeps fitting 30_208 B (7552 <= 7671) intact.
        let hlsl_31232_err = console_translation_with_ps(&fit_blob, Stage::Compute, 0, 1, true, false, 0, false)
            .err()
            .expect("HLSL must reject 31_232 B (7808 > 7671) rather than clamping onto 7670");
        assert!(hlsl_31232_err.contains("HLSL TGSM overflow"), "{hlsl_31232_err}");
        let (hlsl_ok, profile) = console_translation_with_ps(&hlsl_fit_blob, Stage::Compute, 0, 1, true, false, 0, false)
            .expect("30_208 B (7552 <= 7671) must emit HLSL cleanly");
        assert_eq!(profile, "cs_6_6");
        assert!(hlsl_ok.hlsl.contains("#define UCL_X_LDS_TOP 7670u"));

        // 3. 31_232 B (7808 dwords) succeeds cleanly via direct DXIL single-buffer fallback through
        //    the production container path and increments unsampled single_buf_fallback telemetry.
        let partner_before = crate::gpu::dxil::kernel::partner_telemetry_totals();
        let compiled_fit = if crate::gpu::dxil::kernel::enabled() {
            console_to_dxil_in_cache(&dir, &cache, &fit_blob, Stage::Compute, 0, true, 1, 0, false)
                .expect("31_232 B (7808 dwords) container must succeed via direct DXIL single-buffer fallback")
        } else {
            direct_compute(&fit_blob, 0, 1, true)
                .expect("31_232 B (7808 dwords) container must succeed via direct DXIL single-buffer fallback")
        };
        crate::gpu::dxil::validate::validate(&compiled_fit.dxil)
            .expect("31_232 B direct DXIL single-buffer container must validate");
        let partner_after = crate::gpu::dxil::kernel::partner_telemetry_totals();
        assert!(
            partner_after.single_buf_fallback >= partner_before.single_buf_fallback + 1,
            "31_232 B single-buffer fallback must increment unsampled single_buf_fallback counter: before={partner_before:?} after={partner_after:?}"
        );
        assert!(
            partner_after.present >= partner_before.present + 1,
            "31_232 B must increment unsampled partner present counter: before={partner_before:?} after={partner_after:?}"
        );

        log_final_telemetry();
        crate::gpu::dxil::kernel::log_final_telemetry();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
