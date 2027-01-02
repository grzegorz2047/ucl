#![cfg(feature = "t-recomp")]
use super::*;

/// The probe contract for both direct compute routes (`UCL_DIRECT_DXIL=1` and the default
/// huge-program route): inside `cached_only` nothing is translated – the blob below is not
/// even a console container, so any translation attempt would fail differently – and the
/// attempt counts as a miss; outside it the same call does translate (and fails to parse).
#[test]
fn direct_compute_routes_defer_inside_cached_only_probes() {
    if !crate::gpu::dxil::kernel::enabled() && huge_direct_min().is_none() {
        return crate::gpu::recomp::runner::skip_test("no direct compute route (UCL_DIRECT_HUGE=0)");
    }
    let blob = b"not a console shader";
    let (r, missed) = dxc::cached_only(|| compile_console_shader(blob, Stage::Compute, 0, 1, false, 0, false));
    assert!(missed, "a cached-only probe must mark the direct route as not compiled yet");
    assert_eq!(r.err().as_deref(), Some("DXIL not compiled yet"));
    // outside a probe the direct route runs (this blob then fails in translation, not deferral)
    let e = compile_console_shader(blob, Stage::Compute, 0, 1, false, 0, false).err().unwrap_or_default();
    assert_ne!(e, "DXIL not compiled yet");
    assert!(!dxc::in_cached_only());
}

/// `defer_direct_compute` only defers inside a probe.
#[test]
fn defer_direct_compute_is_a_no_op_outside_probes() {
    assert!(defer_direct_compute().is_ok());
    let (r, missed) = dxc::cached_only(defer_direct_compute);
    assert!(missed && r.is_err());
}

#[test]
fn rt32_mask_formats_and_cache_key() {
    assert_eq!(crate::gpu::recomp::rt32_mask_from_formats(&[10, 28, 29, 34]), 0);
    assert_eq!(crate::gpu::recomp::rt32_mask_from_formats(&[10, 42]), 1 << 1);
    assert_eq!(crate::gpu::recomp::rt32_mask_from_formats(&[2, 17, 41, 43]), 0b1111);
    assert_eq!(crate::gpu::recomp::rt32_mask_from_formats(&[40]), 0);

    let dir = std::path::Path::new("cache");
    let blob = b"ps-rt32-cache-key";
    let base = translated::file(dir, 0x1234, blob, Stage::Pixel, 0, 1, false);
    let zero = translated::file_for(dir, 0x1234, blob, Stage::Pixel, 0, 1, false, 0);
    let rt1 = translated::file_for(dir, 0x1234, blob, Stage::Pixel, 0, 1, false, 1 << 1);
    assert_eq!(base, zero, "rt32_mask == 0 must preserve the existing cache filename");
    assert_ne!(base, rt1, "non-zero rt32_mask must use a distinct cache filename");
    assert!(rt1.to_string_lossy().ends_with("_rt32_02.bin"));

    let cache = Mutex::new(ShaderCache::new(1 << 20));
    let k0 = ShaderKey { hash: 99, stage: Stage::Pixel, sampler_base: 0, windows: 1, split_wave64: false, rt32_mask: 0, quad_sample_mask: false, ps_absent_lane_own: true, nv_user_zero: false, intel_workarounds: false, exact_rcp: false, compact_lds: false, execz_middle: false, cache_dir: "cache".into() };
    let k1 = ShaderKey { rt32_mask: 1 << 1, ..k0.clone() };
    let k_qm = ShaderKey { quad_sample_mask: true, ..k0.clone() };
    let k_alo0 = ShaderKey { ps_absent_lane_own: false, ..k0.clone() };
    let mk = |m: u8| Compiled { dispatch_chain: None, dxil: vec![m; 68], samplers: Vec::new(), dispatch_remap: None };
    let a = cached_shader(&cache, k0, blob, || Ok(mk(1))).unwrap();
    let b = cached_shader(&cache, k1, blob, || Ok(mk(2))).unwrap();
    let c = cached_shader(&cache, k_qm, blob, || Ok(mk(3))).unwrap();
    let d = cached_shader(&cache, k_alo0, blob, || Ok(mk(4))).unwrap();
    assert!(!Arc::ptr_eq(&a, &b));
    assert!(!Arc::ptr_eq(&a, &c));
    assert!(!Arc::ptr_eq(&a, &d));
    assert_eq!(b.dxil[67], 2);
    assert_eq!(c.dxil[67], 3);
    assert_eq!(d.dxil[67], 4);

    // `#2176` P1: `quad_sample_mask == false` preserves the exact default disk filename and ident,
    // while `quad_sample_mask == true` partitions both filename (`_qm`) and disk cache identity.
    let qm_off = translated::file_for_ps(dir, 0x1234, blob, Stage::Pixel, 0, 1, false, 0, false);
    let qm_on = translated::file_for_ps(dir, 0x1234, blob, Stage::Pixel, 0, 1, false, 0, true);
    let qm_vs = translated::file_for_ps(dir, 0x1234, blob, Stage::Vertex, 0, 1, false, 0, true);
    assert_eq!(qm_off, base, "quad_sample_mask == false must preserve exact default filename");
    assert_ne!(qm_on, base, "quad_sample_mask == true must use a distinct filename");
    assert!(qm_on.to_string_lossy().ends_with("_qm.bin"));
    assert_eq!(qm_vs, translated::file(dir, 0x1234, blob, Stage::Vertex, 0, 1, false), "non-Pixel stages ignore quad_sample_mask");
    assert_eq!(translated::quad_mask_ident(0x1234, Stage::Pixel, false), 0x1234);
    assert_eq!(translated::quad_mask_ident(0x1234, Stage::Vertex, true), 0x1234);
    let qm_id = translated::quad_mask_ident(0x1234, Stage::Pixel, true);
    assert_ne!(qm_id, 0x1234);
    assert_ne!(qm_id, 0);

    // `ps_absent_lane_own == true` (default) preserves the exact default disk filename
    // and ident, while `false` (`UCL_PS_ABSENT_LANE_OWN=0`) partitions Pixel only (`_alo0`).
    let alo_on = translated::file_for_ps_alo(dir, 0x1234, blob, Stage::Pixel, 0, 1, false, 0, false, true);
    let alo_off = translated::file_for_ps_alo(dir, 0x1234, blob, Stage::Pixel, 0, 1, false, 0, false, false);
    let alo_vs = translated::file_for_ps_alo(dir, 0x1234, blob, Stage::Vertex, 0, 1, false, 0, false, false);
    let alo_cs = translated::file_for_ps_alo(dir, 0x1234, blob, Stage::Compute, 0, 1, false, 0, false, false);
    assert_eq!(alo_on, base, "ps_absent_lane_own == true must preserve default filename");
    assert_ne!(alo_off, base, "ps_absent_lane_own == false must use a distinct filename");
    assert!(alo_off.to_string_lossy().ends_with("_alo0.bin"));
    assert_eq!(alo_vs, translated::file(dir, 0x1234, blob, Stage::Vertex, 0, 1, false));
    assert_eq!(alo_cs, translated::file(dir, 0x1234, blob, Stage::Compute, 0, 1, false));
    assert_eq!(translated::ps_absent_lane_own_ident(0x1234, Stage::Pixel, true), 0x1234);
    assert_eq!(translated::ps_absent_lane_own_ident(0x1234, Stage::Vertex, false), 0x1234);
    assert_eq!(translated::ps_absent_lane_own_ident(0x1234, Stage::Compute, false), 0x1234);
    let alo_id = translated::ps_absent_lane_own_ident(0x1234, Stage::Pixel, false);
    assert_ne!(alo_id, 0x1234);
    assert_ne!(alo_id, 0);
}
