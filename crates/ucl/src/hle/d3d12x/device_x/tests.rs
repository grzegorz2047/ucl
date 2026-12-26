#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn sampler_x_preserves_filter_mip_and_border_at_host_boundary() {
    #[repr(C)]
    struct Device { vt: *const usize, desc: D3D12_SAMPLER_DESC }
    unsafe extern "system" fn capture(dev: *mut c_void, d: *const D3D12_SAMPLER_DESC, _: u64) {
        (*dev.cast::<Device>()).desc = *d;
    }
    let mut orig = [0usize; 23];
    orig[22] = capture as usize;
    let ext = [orig.as_ptr() as usize, 0];
    let mut dev = Device { vt: unsafe { ext.as_ptr().add(1) }, desc: Default::default() };
    let mut words = [0u32; 27];
    words[1..4].copy_from_slice(&[0, 1, 0]);
    words[6..9].copy_from_slice(&[4, 3, 5]);
    words[9] = 1.25f32.to_bits();
    words[10] = 8.0f32.to_bits();
    words[13] = 8;
    words[16] = D3D12_COMPARISON_FUNC_LESS_EQUAL.0 as u32;
    words[17..21].copy_from_slice(&[1.0f32, 0.25, 0.5, 1.0].map(f32::to_bits));
    unsafe { create_sampler_x((&mut dev as *mut Device).cast(), words.as_ptr().cast(), 0x80) };
    let d = dev.desc;
    assert_eq!(d.Filter, D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT);
    assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    assert_eq!((d.MinLOD, d.MaxLOD), (1.25, 1.25));
    assert_eq!(d.BorderColor, [1.0, 0.25, 0.5, 1.0]);
    assert_eq!(d.MaxAnisotropy, 1);
}

#[test]
fn sampler_x_with_comparison_func_and_zero_reduction_keeps_standard_reduction_and_func() {
    let mut w = [0u32; 27];
    w[1..4].copy_from_slice(&[1, 0, 0]); // mag=linear, min=point, mip=none
    w[5] = 0; // STANDARD reduction
    w[6..9].copy_from_slice(&[4, 1, 3]);
    w[9] = 2.5f32.to_bits();
    w[10] = 9.0f32.to_bits();
    w[16] = 4; // D3D12_COMPARISON_FUNC_LESS_EQUAL preserved without forcing COMPARISON reduction
    w[17..21].copy_from_slice(&[0.5f32, 0.75, 0.125, 1.0].map(f32::to_bits));
    let d = sampler_x_desc_with(&w, true, false);
    assert_eq!(d.Filter, D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT);
    assert_eq!((d.Filter.0 >> D3D12_FILTER_REDUCTION_TYPE_SHIFT) & 0x3, D3D12_FILTER_REDUCTION_TYPE_STANDARD.0);
    assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC(4));
    assert_eq!(d.BorderColor, [0.5, 0.75, 0.125, 1.0]);
    assert_eq!((d.MinLOD, d.MaxLOD), (2.5, 2.5));
}

#[test]
fn sampler_x_selects_mips_and_reduction_with_and_without_options19() {
    let mut w = [0; 27];
    w[1..4].copy_from_slice(&[1, 1, 2]);
    w[16] = D3D12_COMPARISON_FUNC_ALWAYS.0 as u32;
    assert_eq!(sampler_x_desc(&w, false).Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
    w[1..4].copy_from_slice(&[2, 1, 1]);
    w[13] = 100;
    assert_eq!(sampler_x_desc(&w, false).Filter, D3D12_FILTER_ANISOTROPIC);
    assert_eq!(sampler_x_desc(&w, true).Filter, D3D12_FILTER_MIN_MAG_ANISOTROPIC_MIP_POINT);
    w[16] = D3D12_COMPARISON_FUNC_LESS.0 as u32;
    w[5] = 1;
    let d = sampler_x_desc(&w, true);
    assert_eq!(d.Filter, D3D12_FILTER_MINIMUM_MIN_MAG_ANISOTROPIC_MIP_POINT);
    assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS);
    assert_eq!(d.MaxAnisotropy, 16);
    w[5] = 2;
    w[3] = 2;
    assert_eq!(sampler_x_desc(&w, true).Filter, D3D12_FILTER_MAXIMUM_ANISOTROPIC);
}

#[test]
fn sampler_x_bounds_invalid_host_fields() {
    let mut w = [0; 27];
    w[3] = 1;
    w[6..9].copy_from_slice(&[0, 4, u32::MAX]);
    w[9..12].copy_from_slice(&[3.0f32, -1.0, f32::INFINITY].map(f32::to_bits));
    w[16] = 9;
    w[17..21].copy_from_slice(&[f32::NAN, -1.0, 0.125, f32::INFINITY].map(f32::to_bits));
    let d = sampler_x_desc(&w, false);
    assert_eq!(d.Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
    assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
    assert_eq!((d.MinLOD, d.MaxLOD), (3.0, 3.0));
    assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
    assert_eq!(d.BorderColor, [0.0, 0.0, 0.125, 1.0]);
    assert_eq!(d.AddressU, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
    assert_eq!(d.AddressV, D3D12_TEXTURE_ADDRESS_MODE_BORDER);
    assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
    w[9..12].fill(f32::NAN.to_bits());
    w[16] = 0;
    let d = sampler_x_desc(&w, false);
    assert_eq!((d.MinLOD, d.MaxLOD, d.MipLODBias), (0.0, 0.0, 0.0));
    assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
}

#[test]
fn sampler_x_legacy_toggle_switches_between_default_and_pre_2dd4d9b_modes() {
    assert!(!sampler_x_legacy_for(None) && !sampler_x_legacy_for(Some("0")) && sampler_x_legacy_for(Some("1")));
    let mut w = [0u32; 27];
    w[1..4].copy_from_slice(&[0, 1, 0]);
    w[6..12].copy_from_slice(&[4, 3, 5, 1.25f32.to_bits(), 8.0f32.to_bits(), 0.5f32.to_bits()]);
    w[13] = 8;
    w[16] = D3D12_COMPARISON_FUNC_LESS_EQUAL.0 as u32;
    w[17..21].copy_from_slice(&[1.0f32, 0.25, 0.5, 1.0].map(f32::to_bits));
    let (def, leg) = (sampler_x_desc_with(&w, true, false), sampler_x_desc_with(&w, true, true));
    assert_eq!((def.Filter, def.ComparisonFunc, def.BorderColor, def.MaxLOD, def.MaxAnisotropy), (D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT, D3D12_COMPARISON_FUNC_LESS_EQUAL, [1.0, 0.25, 0.5, 1.0], 1.25, 1));
    assert_eq!((leg.Filter, leg.ComparisonFunc, leg.BorderColor, leg.MaxLOD, leg.MaxAnisotropy), (D3D12_FILTER_ANISOTROPIC, D3D12_COMPARISON_FUNC_LESS_EQUAL, [0.0; 4], 8.0, 8));
}

#[test]
fn new_command_lists_use_the_allocator_pools_active_backing() {
    assert_eq!(active_list_allocator_with(0x1000, |alloc| {
        assert_eq!(alloc, 0x1000);
        0x2000
    }), 0x2000);
}

#[test]
fn console_indirect_argument_types_become_pc_ones() {
    assert_eq!(pc_argument_type(105), D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32);
    assert_eq!(pc_argument_type(107), D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH.0 as u32);
    for t in 0..=10 {
        assert_eq!(pc_argument_type(t), t, "PC type {t} stays");
    }
}

#[test]
fn pc_command_signature_node_mask_clamps_to_single_adapter() {
    assert_eq!(pc_command_signature_node_mask(0), 0);
    assert_eq!(pc_command_signature_node_mask(1), 1);
    assert_eq!(pc_command_signature_node_mask(2), 1);
    assert_eq!(pc_command_signature_node_mask(0x3), 1);
    assert_eq!(pc_command_signature_node_mask(u32::MAX), 1);
}

#[test]
fn create_command_signature_x_clamps_node_mask_and_guards_null_args() {
    const CHILD_ENV: &str = "UCL_TEST_CMD_SIG_NODEMASK_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let exe = std::env::current_exe().expect("test binary path");
        let out = std::process::Command::new(exe)
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "hle::d3d12x::device_x::tests::create_command_signature_x_clamps_node_mask_and_guards_null_args",
                "--nocapture",
            ])
            .output()
            .expect("spawn child test");
        assert!(
            out.status.success(),
            "child test failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        return;
    }

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory4};

    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory4>() }) else {
        return;
    };
    let Ok(warp) = (unsafe { factory.EnumWarpAdapter::<windows::Win32::Graphics::Dxgi::IDXGIAdapter>() }) else {
        return;
    };
    let Ok(dev) = crate::gpu::agility::create_device(&warp, D3D_FEATURE_LEVEL_11_0) else {
        return;
    };

    unsafe {
        real::adopt(dev.as_raw(), real::Kind::Device);
        let iid = GUID::from_u128(ID3D12CommandSignature::IID.to_u128());

        // Console DispatchX argument with multi-bit NodeMask (0x3).
        let dispatch_x_arg: [u32; 4] = [XBOX_ARG_DISPATCH_X, 0, 0, 0];
        let mut desc = [0u8; 24];
        desc[0..4].copy_from_slice(&12u32.to_le_bytes()); // ByteStride
        desc[4..8].copy_from_slice(&1u32.to_le_bytes()); // NumArgumentDescs
        desc[8..16].copy_from_slice(&(dispatch_x_arg.as_ptr() as u64).to_le_bytes());
        desc[16..20].copy_from_slice(&0x3u32.to_le_bytes()); // NodeMask > 1

        let mut out: *mut c_void = std::ptr::null_mut();
        let hr = create_command_signature_x(dev.as_raw(), desc.as_ptr(), 0, &iid, &mut out);
        assert_eq!(hr, S_OK, "NodeMask 0x3 must clamp to 1 on single-adapter PC D3D12, got {hr:#x}");
        assert!(!out.is_null());
        drop(ID3D12CommandSignature::from_raw(out));

        // All-bits NodeMask (0xFFFF_FFFF) with DRAW argument.
        let draw_arg: [u32; 4] = [D3D12_INDIRECT_ARGUMENT_TYPE_DRAW.0 as u32, 0, 0, 0];
        let mut draw_desc = [0u8; 24];
        draw_desc[0..4].copy_from_slice(&16u32.to_le_bytes());
        draw_desc[4..8].copy_from_slice(&1u32.to_le_bytes());
        draw_desc[8..16].copy_from_slice(&(draw_arg.as_ptr() as u64).to_le_bytes());
        draw_desc[16..20].copy_from_slice(&u32::MAX.to_le_bytes());

        let mut out2: *mut c_void = std::ptr::null_mut();
        let hr2 = create_command_signature_x(dev.as_raw(), draw_desc.as_ptr(), 0, &iid, &mut out2);
        assert_eq!(hr2, S_OK, "NodeMask 0xFFFF_FFFF must clamp to 1, got {hr2:#x}");
        assert!(!out2.is_null());
        drop(ID3D12CommandSignature::from_raw(out2));

        // Null desc, riid, or ppv must return E_INVALIDARG without crashing.
        let mut out3: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_command_signature_x(dev.as_raw(), std::ptr::null(), 0, &iid, &mut out3), E_INVALIDARG);
        assert_eq!(create_command_signature_x(dev.as_raw(), desc.as_ptr(), 0, std::ptr::null(), &mut out3), E_INVALIDARG);
        assert_eq!(create_command_signature_x(dev.as_raw(), desc.as_ptr(), 0, &iid, std::ptr::null_mut()), E_INVALIDARG);

        // Invalid ByteStride (too small for DISPATCH) must still fail with E_INVALIDARG.
        let mut bad_desc = desc;
        bad_desc[0..4].copy_from_slice(&4u32.to_le_bytes());
        let mut out4: *mut c_void = std::ptr::null_mut();
        let hr_bad = create_command_signature_x(dev.as_raw(), bad_desc.as_ptr(), 0, &iid, &mut out4);
        assert_eq!(hr_bad, E_INVALIDARG, "undersized ByteStride must remain E_INVALIDARG, got {hr_bad:#x}");
        assert!(out4.is_null());
    }
}

#[test]
fn console_types_and_descs_become_pc_ones() {
    assert_eq!(pc_list_type(XBOX_TYPE_DMA), D3D12_COMMAND_LIST_TYPE_COPY.0 as u32);
    assert_eq!(pc_list_type(2), 2);
    assert_eq!(pc_queue_desc([XBOX_TYPE_DMA, 1, 0, 0x10]), [3, 100, 0, 1]);
    assert_eq!(pc_queue_desc([0, 10000, 1, 0]), [0, 10000, 1, 0]);
    let mut x = [0u8; 0x38];
    x[0] = 1; // buffer
    x[8] = 0x40; // alignment
    x[0x2C] = 0x22; // console layout
    x[0x30..0x34].copy_from_slice(&0x1234u32.to_le_bytes());
    let d = pc_resource_desc(&x);
    assert_eq!((d[8], u32::from_le_bytes(d[0x2C..0x30].try_into().unwrap()), u32::from_le_bytes(d[0x30..0x34].try_into().unwrap())), (0, 1, 0x34));
    x[0] = 3; // texture 2D
    assert_eq!(u32::from_le_bytes(pc_resource_desc(&x)[0x2C..0x30].try_into().unwrap()), 0);
}

/// A depth buffer the console also lets shaders write loses ALLOW_UNORDERED_ACCESS on the PC
/// (`pc_resource_desc`), so it cannot start in UNORDERED_ACCESS there: it starts as depth.
#[test]
fn depth_buffers_created_for_unordered_access_start_as_depth() {
    assert_eq!(pc_initial_state(0x6, 0x8), 0x10); // DEPTH_STENCIL | UNORDERED_ACCESS
    assert_eq!(pc_initial_state(0x8030_0006, 0x8), 0x10); // with console flag bits
    assert_eq!(pc_initial_state(0x2, 0x10_0008), 0x10); // console state bits dropped
    assert_eq!(pc_initial_state(0x4, 0x8), 0x8); // not a depth buffer: a UAV stays one
    assert_eq!(pc_initial_state(0x2, 0x20), 0x20); // depth read: as it is
    assert_eq!(pc_initial_state(0x2, 0x10_0000), 0);
    assert_eq!(pc_initial_state(0, 0x10_0004), 0x4);
}

/// A retail title's 33x33x33 RGBA16F colour LUT targets (render target + UAV), 512 KiB apart:
/// XG does not lay out 3-D render targets, so each is taken at its texels' bytes, and of the
/// PC texture's 18 tiles no page of one is a page of the next. A sampled 3-D texture keeps
/// XG's size.
#[test]
fn volume_targets_xg_does_not_lay_out_keep_to_their_texels() {
    let volume = |flags: u32, mips: u16| {
        let mut x = [0u8; 0x38];
        x[0..4].copy_from_slice(&4u32.to_le_bytes()); // texture 3D
        x[0x10..0x18].copy_from_slice(&33u64.to_le_bytes());
        x[0x18..0x1C].copy_from_slice(&33u32.to_le_bytes());
        x[0x1C..0x1E].copy_from_slice(&33u16.to_le_bytes());
        x[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
        x[0x20..0x24].copy_from_slice(&10u32.to_le_bytes()); // R16G16B16A16_FLOAT
        x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        x
    };
    let lut = volume(0x5, 1);
    assert!(crate::hle::xg::Texture::new(&lut).is_err());
    assert_eq!(console_bytes(&lut), Some(33 * 33 * 33 * 8));
    let (a, b) = (0x15_1c8a_0000usize, 0x15_1c92_0000usize);
    let (first_a, n_a) = super::super::vram::owned_pages(a, console_bytes(&lut), 18).unwrap();
    let (first_b, _) = super::super::vram::owned_pages(b, console_bytes(&lut), 18).unwrap();
    assert!(first_a + n_a * 0x1_0000 <= first_b, "{first_a:#x} + {n_a} pages reach {first_b:#x}");
    // every level: 33^3, 16^3, ... 1 texels
    assert_eq!(console_bytes(&volume(0x5, 0)), Some((33 * 33 * 33 + 16 * 16 * 16 + 8 * 8 * 8 + 4 * 4 * 4 + 2 * 2 * 2 + 1) * 8));
    let sampled = volume(0, 1);
    assert_eq!(console_bytes(&sampled), Some(crate::hle::xg::Texture::new(&sampled).unwrap().size()));
}

/// GPU: a 256x256 D16 depth buffer the console creates for unordered access too, in
/// UNORDERED_ACCESS, is placed on the PC as its description and initial state say; the state
/// with only the console's bits dropped is refused (the depth buffer has no UAV flag there).
#[test]
fn gpu_depth_buffer_created_for_unordered_access_is_placed() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let mut x = [0u8; 0x38];
        x[0..4].copy_from_slice(&3u32.to_le_bytes()); // texture 2D
        x[0x10..0x18].copy_from_slice(&256u64.to_le_bytes());
        x[0x18..0x1C].copy_from_slice(&256u32.to_le_bytes());
        x[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        x[0x20..0x24].copy_from_slice(&55u32.to_le_bytes()); // D16_UNORM
        x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        x[0x30..0x34].copy_from_slice(&6u32.to_le_bytes()); // DEPTH_STENCIL | UNORDERED_ACCESS
        let d: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(pc_resource_desc(&x).as_ptr() as *const _);
        let info = dev.GetResourceAllocationInfo(0, &[d]);
        assert_ne!(info.SizeInBytes, u64::MAX);
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: info.SizeInBytes.next_multiple_of(info.Alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: info.Alignment,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&heap_desc, &mut heap).expect("heap");
        let heap = heap.unwrap();
        let place = |state: u32| {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATES(state as i32), None, &mut r).map(|_| r)
        };
        // Microsoft's runtime refuses this state for a resource without the UAV flag. vkd3d-proton
        // (under Wine) does not check it and creates the resource, so the refusal is asserted on
        // Windows only; the state UCL asks for is checked on both below.
        if !crate::util::under_wine() {
            assert!(place(0x8 & real::PC_RESOURCE_STATES).is_err(), "UNORDERED_ACCESS without the UAV flag");
        }
        let state = pc_initial_state(6, 0x8);
        assert_eq!(state, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
        let r = place(state).unwrap_or_else(|e| panic!("placed in {state:#x}: {e}"));
        assert!(r.is_some());
    }
}

/// Console depth buffers become PC ones a shader can view: typeless, the D16S8 family as
/// D24S8, no UAV flag; views get the family's readable formats (stencil from plane 1).
#[test]
fn console_depth_buffers_and_their_views_are_the_pcs() {
    let mut x = [0u8; 0x38];
    x[0] = 3; // texture 2D
    let desc = |x: &[u8; 0x38]| {
        let d = pc_resource_desc(x);
        (u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()), u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()))
    };
    x[0x20] = 118; // D16_UNORM_S8_UINT, depth + UAV + console bits
    x[0x30..0x34].copy_from_slice(&0x8030_0006u32.to_le_bytes());
    assert_eq!(desc(&x), (44, 0x2));
    x[0x20] = 40; // D32_FLOAT depth buffer: typeless
    x[0x30..0x34].copy_from_slice(&0x2u32.to_le_bytes());
    assert_eq!(desc(&x), (39, 0x2));
    x[0x30..0x34].copy_from_slice(&0x0u32.to_le_bytes()); // not a depth buffer: as it is
    assert_eq!(desc(&x), (40, 0));
    x[0x20] = 86; // B5G5R5A1 target that is also a UAV
    x[0x30..0x34].copy_from_slice(&0x5u32.to_le_bytes());
    assert_eq!(desc(&x), (28, 0x5));
    x[0x20] = 67; // R9G9B9E5_SHAREDEXP target + UAV
    x[0x30..0x34].copy_from_slice(&0x30_0005u32.to_le_bytes());
    assert_eq!(desc(&x), (26, 0x5));
    x[0x30..0x34].copy_from_slice(&0x0u32.to_le_bytes()); // sampled-only R9G9B9E5 stays format 67
    assert_eq!(desc(&x), (67, 0));
    // views: a D24S8 format or R16_UNORM of the D16S8 buffer read depth; stencil formats plane 1
    assert_eq!(pc_shader_view_format(44, 45), 46);
    assert_eq!(pc_shader_view_format(44, 56), 46);
    assert_eq!(pc_shader_view_format(44, 118), 46);
    assert_eq!(pc_shader_view_format(44, 120), 47);
    assert!(stencil_view(44, 47) && !stencil_view(44, 46));
    assert_eq!(pc_shader_view_format(39, 0), 41);
    assert_eq!(pc_shader_view_format(19, 62), 22);
    assert_eq!(pc_shader_view_format(28, 86), 28);
    assert_eq!(pc_shader_view_format(86, 86), 86, "a B5G5R5A1 texture that stayed one");
    assert_eq!(pc_shader_view_format(26, 67), 26);
    assert_eq!(pc_shader_view_format(67, 67), 67, "a sampled-only R9G9B9E5 texture that stayed one");
    assert_eq!((pc_target_format(86), pc_target_format(67), pc_target_format(118), pc_view_format(117)), (28, 26, 45, 10));
}

#[test]
fn pc_resource_desc_strips_uav_on_unsupported_formats_and_msaa() {
    let make = |dim: u32, fmt: u32, samples: u32, flags: u32| {
        let mut x = [0u8; 0x38];
        x[0..4].copy_from_slice(&dim.to_le_bytes());
        x[0x20..0x24].copy_from_slice(&fmt.to_le_bytes());
        x[0x24..0x28].copy_from_slice(&samples.to_le_bytes());
        x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        let d = pc_resource_desc(&x);
        (
            u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()),
            u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()),
        )
    };
    // Formats lacking typed UAV support on PC D3D12 must lose ALLOW_UNORDERED_ACCESS (0x4):
    for fmt in [
        5, 6, 7, 8,    // R32G32B32_* (96-bit)
        19, 20, 21, 22, // R32G8X24 / D32S8
        29, 91, 93,    // *_SRGB (29/91 promote to 27/90 typeless; 93 X8_SRGB strips UAV)
        40, 44, 45, 55, // D32 / R24G8 / D24S8 / D16
        65, 66, 68, 69, // A8, R1, R8G8_B8G8, G8R8_G8B8
        70, 71, 72, 74, 77, 80, 83, 95, 98, 99, // BC1..BC7
        85, 88, 89, 92, // B5G6R5, B8G8R8X8, XR_BIAS
        103, 107,      // YUV (NV12, YUY2)
    ] {
        let (out_fmt, out_flags) = make(3, fmt, 1, 0x4);
        if matches!((fmt, out_fmt), (29, 27) | (85, 28) | (88, 87) | (91, 90)) {
            // promoted to a format (or *_TYPELESS family head for sRGB) a PC driver takes as a UAV:
            // ALLOW_UNORDERED_ACCESS stays enabled
            assert_eq!(out_flags & 0x4, 0x4, "format {fmt} promoted to {out_fmt} keeps ALLOW_UNORDERED_ACCESS");
        } else {
            assert_eq!(out_fmt, fmt, "format {fmt} kept");
            assert_eq!(out_flags & 0x4, 0, "format {fmt} must strip ALLOW_UNORDERED_ACCESS");
        }
    }
    // Single-sampled sRGB without UAV stays concrete sRGB; MSAA sRGB strips UAV and stays sRGB:
    assert_eq!(make(3, 29, 1, 0x1), (29, 0x1));
    assert_eq!(make(3, 91, 1, 0x0), (91, 0x0));
    assert_eq!(make(3, 29, 4, 0x5), (29, 0x1));
    assert_eq!(make(3, 91, 4, 0x5), (91, 0x1));
    // Promoted typeless heads map to linear UAV formats for NULL/UNKNOWN UAV descriptors:
    assert_eq!((pc_uav_linear_format(27), pc_uav_linear_format(90)), (28, 87));
    // Multisampled textures never support UAV even on UAV-capable formats:
    assert_eq!(make(3, 28, 4, 0x5), (28, 0x1));
    assert_eq!(make(3, 27, 2, 0x4), (27, 0x0));

    // Valid UAV-capable single-sampled formats and typeless family heads keep ALLOW_UNORDERED_ACCESS:
    for fmt in [1, 2, 10, 16, 24, 26, 27, 28, 30, 34, 39, 41, 42, 49, 53, 56, 60, 61, 87, 90] {
        let (_, out_flags) = make(3, fmt, 1, 0x4);
        assert_eq!(out_flags & 0x4, 0x4, "format {fmt} must retain ALLOW_UNORDERED_ACCESS");
    }
    // Buffers (dim == 1, format == 0) always retain ALLOW_UNORDERED_ACCESS:
    assert_eq!(make(1, 0, 1, 0x4), (0, 0x4));

    // Capability-bit check honors Support1 + Support2 (UAV_TYPED_LOAD | UAV_TYPED_STORE):
    let s1 = D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 as u32;
    let load = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 as u32;
    let store = D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 as u32;
    assert!(!uav_format_supported_by_caps(28, 0, load | store));
    assert!(!uav_format_supported_by_caps(28, s1, 0));
    assert!(uav_format_supported_by_caps(28, s1, store));
    assert!(uav_format_supported_by_caps(28, s1, load | store));
    assert!(uav_format_supported_by_caps(27, s1, 0), "typeless family head allows UAV");
    assert!(uav_format_supported_by_caps(27, 0, 0), "real D3D12 drivers report Support1 = 0 for *_TYPELESS");
    assert!(uav_format_supported_by_caps(39, 0, 0), "R32_TYPELESS allows UAV even with Support1 = 0");

    // Initial state drops UNORDERED_ACCESS (0x8) when pc_resource_desc stripped UAV on a non-depth texture:
    assert_eq!(pc_initial_state_for_desc(0x4, 0x0, 0x8), 0x0);
    assert_eq!(pc_initial_state_for_desc(0x4, 0x4, 0x8), 0x8);
    assert_eq!(pc_initial_state_for_desc(0x6, 0x2, 0x8), 0x10);
    // Native Agility 1.621.0 depth+UAV keeps ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS (0x6),
    // so an initial state of UNORDERED_ACCESS (0x8) is preserved instead of forced to DEPTH_WRITE.
    assert_eq!(pc_initial_state_for_desc(0x6, 0x6, 0x8), 0x8);
    assert_eq!(pc_initial_state_for_desc(0x8030_0006, 0x6, 0x10_0008), 0x8);
    assert_eq!(pc_initial_state_for_desc(0x6, 0x6, 0x10), 0x10);

    // Native depth+UAV opt-in (`UCL_NATIVE_DEPTH_UAV=1` + Agility `uav_of_depth_stencil=true`)
    // preserves ALLOW_UNORDERED_ACCESS only on single-sample single-plane R32/R16 depth buffers
    // (keeping D32S8, D24S8, widened D16S8, and MSAA on the twin fallback path).
    {
        let _off = super::super::depth_uav::TestNativeDepthUavGuard::set(false, true, true);
        assert_eq!(make(3, 40, 1, 0x8030_0006), (39, 0x2));
        assert_eq!(make(3, 55, 1, 0x6), (53, 0x2));
    }
    {
        let _no_cap = super::super::depth_uav::TestNativeDepthUavGuard::set(true, false, false);
        assert_eq!(make(3, 40, 1, 0x8030_0006), (39, 0x2));
        assert_eq!(make(3, 55, 1, 0x6), (53, 0x2));
    }
    {
        let _on = super::super::depth_uav::TestNativeDepthUavGuard::set(true, true, true);
        assert_eq!(make(3, 40, 1, 0x8030_0006), (39, 0x6), "D32_FLOAT -> R32_TYPELESS keeps DS|UAV");
        assert_eq!(make(3, 39, 1, 0x6), (39, 0x6), "R32_TYPELESS keeps DS|UAV");
        assert_eq!(make(3, 55, 1, 0x8030_0006), (53, 0x6), "D16_UNORM -> R16_TYPELESS keeps DS|UAV");
        assert_eq!(make(3, 53, 1, 0x6), (53, 0x6), "R16_TYPELESS keeps DS|UAV");
        assert_eq!(make(2, 40, 1, 0x6), (39, 0x6), "1D D32_FLOAT keeps DS|UAV");
        assert_eq!(make(3, 40, 4, 0x6), (39, 0x2), "MSAA D32_FLOAT strips UAV");
        assert_eq!(make(3, 20, 1, 0x6), (19, 0x2), "D32S8 stays on twin fallback");
        assert_eq!(make(3, 19, 1, 0x6), (19, 0x2), "R32G8X24_TYPELESS stays on twin fallback");
        assert_eq!(make(3, 45, 1, 0x6), (44, 0x2), "D24S8 stays on twin fallback");
        assert_eq!(make(3, 118, 1, 0x6), (44, 0x2), "console D16S8 stays on twin fallback");
    }

    // Promoted sRGB tracking records only (29 -> 27) and (91 -> 90) and cleans up on forget:
    let mut x29 = [0u8; 0x38];
    x29[0..4].copy_from_slice(&3u32.to_le_bytes());
    x29[0x20..0x24].copy_from_slice(&29u32.to_le_bytes());
    x29[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    x29[0x30..0x34].copy_from_slice(&0x5u32.to_le_bytes());
    let d27 = pc_resource_desc(&x29);
    let key_a = 0xDEAD_0029usize;
    let key_b = 0xDEAD_0028usize;
    note_promoted_srgb_from_descs(key_a, &x29, &d27);
    note_promoted_srgb_from_descs(key_b, &d27, &d27);
    assert_eq!(promoted_srgb_format(key_a), Some(29));
    assert_eq!(promoted_srgb_format(key_b), None);
    forget_promoted_srgb(key_a);
    assert_eq!(promoted_srgb_format(key_a), None);
}

#[test]
fn derived_pipeline_patches_land_on_the_desc_parts() {
    use std::mem::{offset_of, size_of};
    type G = D3D12_GRAPHICS_PIPELINE_STATE_DESC;
    assert_eq!(size_of::<G>(), GFX_DESC);
    assert_eq!(STAGES, [offset_of!(G, VS), offset_of!(G, PS), offset_of!(G, DS), offset_of!(G, HS), offset_of!(G, GS)]);
    assert_eq!(SO_ENTRIES, offset_of!(G, StreamOutput) + offset_of!(D3D12_STREAM_OUTPUT_DESC, NumEntries));
    assert_eq!((INPUT_LAYOUT, CACHED_PSO), (offset_of!(G, InputLayout), offset_of!(G, CachedPSO)));
    let parts = [
        (0, offset_of!(G, DepthStencilState), size_of::<D3D12_DEPTH_STENCIL_DESC>()),
        (1, offset_of!(G, RasterizerState), size_of::<D3D12_RASTERIZER_DESC>()),
        (2, offset_of!(G, BlendState), size_of::<D3D12_BLEND_DESC>()),
        (3, offset_of!(G, SampleMask), 4),
    ];
    for (tag, at, n) in parts {
        let mut d = [0u8; GFX_DESC];
        let mut patch = [0xAAu8; PATCH];
        patch[0..4].copy_from_slice(&(tag as u32).to_le_bytes());
        assert_eq!(apply_patch(&mut d, &patch), Ok(true));
        assert!(d[at..at + n].iter().all(|&b| b == 0xAA), "part {tag}");
        assert_eq!(d.iter().filter(|&&b| b == 0xAA).count(), n, "part {tag} writes only its {n} bytes");
    }
    let mut d = [0u8; GFX_DESC];
    let mut patch = [0u8; PATCH];
    patch[0] = 5;
    assert_eq!(apply_patch(&mut d, &patch), Ok(false));
    patch[0] = 4;
    assert_eq!(apply_patch(&mut d, &patch), Err(4));
}

#[test]
fn depth_bias_patches_rasterizer_fields() {
    use std::mem::offset_of;
    type G = D3D12_GRAPHICS_PIPELINE_STATE_DESC;
    let rast = offset_of!(G, RasterizerState);
    assert_eq!(RASTERIZER_DEPTH_BIAS, rast + offset_of!(D3D12_RASTERIZER_DESC, DepthBias));
    assert_eq!(RASTERIZER_DEPTH_BIAS_CLAMP, rast + offset_of!(D3D12_RASTERIZER_DESC, DepthBiasClamp));
    assert_eq!(RASTERIZER_SLOPE_SCALED_DEPTH_BIAS, rast + offset_of!(D3D12_RASTERIZER_DESC, SlopeScaledDepthBias));
    assert_eq!(PSO_FLAGS, offset_of!(G, Flags));
    assert_eq!(FLAG_DYNAMIC_DEPTH_BIAS, 4);

    // -0.0 canonicalizes to +0.0 so zero checks and cache keys agree
    let z = DepthBias::new(-0.0, 0.0, -0.0);
    assert!(z.is_zero());
    assert_eq!(z, DepthBias::new(0.0, 0.0, 0.0));

    let b = DepthBias::new(-125.6, 0.05, 1.5);
    assert!(!b.is_zero());
    assert_eq!(b.depth_bias(), -125.6);
    assert_eq!(b.depth_bias_clamp(), 0.05);
    assert_eq!(b.slope_scaled_depth_bias(), 1.5);
    let mut d = [0x55u8; GFX_DESC];
    b.patch_desc(&mut d);
    assert_eq!(i32::from_le_bytes(d[RASTERIZER_DEPTH_BIAS..RASTERIZER_DEPTH_BIAS + 4].try_into().unwrap()), -126);
    assert_eq!(f32::from_le_bytes(d[RASTERIZER_DEPTH_BIAS_CLAMP..RASTERIZER_DEPTH_BIAS_CLAMP + 4].try_into().unwrap()), 0.05);
    assert_eq!(f32::from_le_bytes(d[RASTERIZER_SLOPE_SCALED_DEPTH_BIAS..RASTERIZER_SLOPE_SCALED_DEPTH_BIAS + 4].try_into().unwrap()), 1.5);
    // from_desc recovers the baked rasterizer fields
    assert_eq!(DepthBias::from_desc(&d), DepthBias::new(-126.0, 0.05, 1.5));
    // untouched bytes before and after the 12-byte depth-bias slice
    assert!(d[..RASTERIZER_DEPTH_BIAS].iter().all(|&x| x == 0x55));
    assert!(d[RASTERIZER_SLOPE_SCALED_DEPTH_BIAS + 4..].iter().all(|&x| x == 0x55));

    // enable / clear D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS touches only bit 2 of Flags
    let mut f = [0u8; GFX_DESC];
    f[PSO_FLAGS..PSO_FLAGS + 4].copy_from_slice(&1u32.to_le_bytes());
    enable_dynamic_depth_bias(&mut f);
    assert_eq!(rd32(&f, PSO_FLAGS), 1 | FLAG_DYNAMIC_DEPTH_BIAS);
    clear_dynamic_depth_bias(&mut f);
    assert_eq!(rd32(&f, PSO_FLAGS), 1);
}

#[test]
fn page_pools_register_once_and_unregister() {
    unsafe {
        let mut i = u32::MAX;
        assert_eq!(register_page_pool_x(std::ptr::null_mut(), 0x1_0000_0000, 16, &mut i), S_OK);
        let mut j = u32::MAX;
        assert_eq!(register_page_pool_x(std::ptr::null_mut(), 0x1_0000_0000, 16, &mut j), S_OK);
        assert_eq!(i, j);
        assert_eq!(register_page_pool_x(std::ptr::null_mut(), 0, 16, &mut j), E_INVALIDARG);
        assert_eq!(unregister_page_pool_x(std::ptr::null_mut(), i as u64), S_OK);
        assert_eq!(unregister_page_pool_x(std::ptr::null_mut(), i as u64), E_FAIL);
    }
}

/// Several resources' allocation info: each at its alignment, the total padded to the largest
/// (the PC's docs: the 4 MiB-aligned one in the middle takes 12 MiB, first 8 MiB).
#[test]
fn allocation_info_of_several_is_padded_to_the_largest_alignment() {
    const K64: u64 = 0x1_0000;
    const M4: u64 = 0x40_0000;
    let mut offsets = Vec::new();
    assert_eq!(allocation_of([(K64, K64), (M4, M4), (K64, K64)], |k, o, s, a| offsets.push((k, o, s, a))), (3 * M4, M4));
    assert_eq!(offsets, [(0, 0, K64, K64), (1, M4, M4, M4), (2, 2 * M4, K64, K64)]);
    assert_eq!(allocation_of([(M4, M4), (K64, K64), (K64, K64)], |_, _, _, _| {}), (2 * M4, M4));
    assert_eq!(allocation_of([(K64, K64), (K64, K64), (M4, M4)], |_, _, _, _| {}), (2 * M4, M4));
    // one resource: its own info, as the PC driver or XG gives it
    assert_eq!(allocation_of([(0x1000, K64)], |_, _, _, _| {}), (0x1000, K64));
    assert_eq!(allocation_of([(M4, M4)], |_, _, _, _| {}), (M4, M4));
    // one that fails: u64::MAX, nothing after it placed
    let mut placed = 0;
    assert_eq!(allocation_of([(K64, K64), (u64::MAX, 0), (M4, M4)], |_, _, _, _| placed += 1), (u64::MAX, K64));
    assert_eq!(placed, 1);
    assert_eq!(allocation_of(std::iter::empty(), |_, _, _, _| {}), (0, 0));
}

#[test]
fn uav_format_promotion_and_linearization() {
    let mut x = [0u8; 0x38];
    x[0] = 3; // texture 2D
    let desc = |x: &[u8; 0x38]| {
        let d = pc_resource_desc(x);
        (u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()), u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()))
    };
    x[0x20] = 85; // B5G6R5_UNORM + ALLOW_UNORDERED_ACCESS
    x[0x30..0x34].copy_from_slice(&0x4u32.to_le_bytes());
    assert_eq!(desc(&x), (28, 4), "B5G6R5 UAV promotes to R8G8B8A8_UNORM");
    x[0x20] = 88; // B8G8R8X8_UNORM + ALLOW_UNORDERED_ACCESS
    assert_eq!(desc(&x), (87, 4), "B8G8R8X8 UAV promotes to B8G8R8A8_UNORM");
    x[0x30..0x34].copy_from_slice(&0x0u32.to_le_bytes()); // sampled-only B8G8R8X8 keeps its native format
    assert_eq!(desc(&x), (88, 0));
    assert_eq!(pc_shader_view_format(28, 85), 28);
    assert_eq!(pc_shader_view_format(28, 115), 28);
    assert_eq!(pc_shader_view_format(87, 88), 87);
    assert_eq!(pc_uav_linear_format(29), 28);
    assert_eq!(pc_uav_linear_format(91), 87);
    assert_eq!(pc_uav_linear_format(93), 87);
    assert_eq!(pc_uav_linear_format(28), 28);
}

#[test]
fn pc_clear_for_desc_aligns_promoted_uav_targets_only() {
    let desc_fmt = |fmt: u32, flags: u32| {
        let mut x = [0u8; 0x38];
        x[0] = 3;
        x[0x20..0x24].copy_from_slice(&fmt.to_le_bytes());
        x[0x24] = 1;
        x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        u32::from_le_bytes(pc_resource_desc(&x)[0x20..0x24].try_into().unwrap())
    };
    // Promoted RT+UAV resources align clear.Format; RT-only preserves native 85/88.
    assert_eq!((pc_clear_format(desc_fmt(85, 5), 85), pc_clear_format(desc_fmt(88, 5), 88)), (28, 87));
    assert_eq!((pc_clear_format(desc_fmt(85, 1), 85), pc_clear_format(desc_fmt(88, 1), 88)), (85, 88));
    assert_eq!((pc_clear_format(28, 86), pc_clear_format(28, 115), pc_clear_format(26, 67), pc_clear_format(44, 118)), (28, 28, 26, 45));
    let (mut raw, mut buf) = ([0u8; 24], [0u8; 24]);
    raw[0..4].copy_from_slice(&85u32.to_le_bytes());
    raw[4..8].copy_from_slice(&0.5f32.to_le_bytes());
    unsafe {
        assert_eq!(pc_clear_for_desc(raw.as_ptr() as *const c_void, 28, &mut buf), buf.as_ptr() as *const c_void);
        assert_eq!((u32::from_le_bytes(buf[0..4].try_into().unwrap()), &buf[4..24]), (28, &raw[4..24]));
        assert!(pc_clear_for_desc(std::ptr::null(), 28, &mut buf).is_null());
    }
}

#[test]
fn gpu_promoted_uav_clear_values_pass_create_committed_resource() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let dev = unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let Ok(f) = CreateDXGIFactory1::<IDXGIFactory4>() else { return crate::gpu::recomp::runner::skip_test("no GPU or WARP"); };
            let Ok(w) = f.EnumWarpAdapter::<IDXGIAdapter>() else { return crate::gpu::recomp::runner::skip_test("no GPU or WARP"); };
            if D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() { return crate::gpu::recomp::runner::skip_test("no GPU or WARP"); }
        }
        dev.unwrap()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    for (orig_fmt, promoted_fmt) in [(85u32, 28u32), (88u32, 87u32)] {
        let mut x = [0u8; 0x38];
        x[0] = 3;
        x[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        x[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        x[0x1C] = 1;
        x[0x1E] = 1;
        x[0x20..0x24].copy_from_slice(&orig_fmt.to_le_bytes());
        x[0x24] = 1;
        x[0x30] = 5; // RT | UAV
        unsafe {
            let d_bytes = pc_resource_desc_for_device(dev.as_raw(), &x);
            let pc_fmt = u32::from_le_bytes(d_bytes[0x20..0x24].try_into().unwrap());
            assert_eq!(pc_fmt, promoted_fmt);
            let d: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(d_bytes.as_ptr() as *const _);
            let clear = D3D12_CLEAR_VALUE {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(orig_fmt as i32),
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0, 0.0, 0.0, 1.0] },
            };
            let (mut old_buf, mut new_buf) = ([0u8; 24], [0u8; 24]);
            let old_cv: D3D12_CLEAR_VALUE = std::ptr::read_unaligned(pc_clear(&clear as *const _ as *const c_void, &mut old_buf) as *const _);
            let new_cv: D3D12_CLEAR_VALUE = std::ptr::read_unaligned(pc_clear_for_desc(&clear as *const _ as *const c_void, pc_fmt, &mut new_buf) as *const _);
            let mut r: Option<ID3D12Resource> = None;
            assert!(dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, Some(&old_cv), &mut r).is_err());
            assert_eq!(new_cv.Format.0 as u32, promoted_fmt);
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, Some(&new_cv), &mut r)
                .unwrap_or_else(|e| panic!("promoted {orig_fmt}->{promoted_fmt} CreateCommittedResource failed: {e}"));
            assert!(r.is_some());
        }
    }
}

#[test]
fn device_format_supports_uav_keys_cache_by_adapter_luid() {
    use windows::Win32::Foundation::LUID;
    #[repr(C)]
    struct FakeDev { vt: *const usize, luid: LUID, support_uav: bool, checks: u32 }
    unsafe extern "system" fn check_feature(this: *mut c_void, feature: D3D12_FEATURE, data: *mut c_void, size: u32) -> HRESULT {
        let d = &mut *(this as *mut FakeDev);
        d.checks += 1;
        if feature == D3D12_FEATURE_FORMAT_SUPPORT && size as usize >= std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() {
            let fs = &mut *(data as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT);
            fs.Support1 = if d.support_uav { D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW } else { D3D12_FORMAT_SUPPORT1(0) };
            fs.Support2 = if d.support_uav { D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE } else { D3D12_FORMAT_SUPPORT2(0) };
        }
        S_OK
    }
    unsafe extern "system" fn adapter_luid(this: *mut c_void, out: *mut LUID) { *out = (*(this as *const FakeDev)).luid; }
    let mut vt = [0usize; 44];
    (vt[13], vt[43]) = (check_feature as usize, adapter_luid as usize);
    let luid_a = LUID { LowPart: 0xD120_0001, HighPart: 0x5A17_0001 };
    let luid_b = LUID { LowPart: 0xD120_0002, HighPart: 0x5A17_0001 };
    let mut dev = FakeDev { vt: vt.as_ptr(), luid: luid_a, support_uav: false, checks: 0 };
    let ptr = &mut dev as *mut FakeDev as *mut c_void;
    unsafe {
        assert!(!device_format_supports_uav(ptr, 24) && dev.checks == 1);
        // Reuse exact same pointer for a different adapter LUID (pointer ABA).
        (dev.luid, dev.support_uav) = (luid_b, true);
        assert!(device_format_supports_uav(ptr, 24) && dev.checks == 2);
        assert!(device_format_supports_uav(ptr, 24) && dev.checks == 2);
    }
    if let Some(m) = UAV_FORMAT_SUPPORT.lock().unwrap().as_mut() {
        m.remove(&((luid_a.LowPart, luid_a.HighPart), 24));
        m.remove(&((luid_b.LowPart, luid_b.HighPart), 24));
    };
}

#[test]
fn get_copyable_footprints_x_strips_device_unsupported_uav_on_retry() {
    use windows::Win32::Foundation::LUID;
    #[repr(C)]
    struct FakeAdoptedDev { vt: *const usize, luid: LUID, calls: u32, last_flags: u32 }
    unsafe extern "system" fn check_feature(_this: *mut c_void, feature: D3D12_FEATURE, data: *mut c_void, size: u32) -> HRESULT {
        if feature == D3D12_FEATURE_FORMAT_SUPPORT && size as usize >= std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() {
            let fs = &mut *(data as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT);
            (fs.Support1, fs.Support2) = (D3D12_FORMAT_SUPPORT1(0), D3D12_FORMAT_SUPPORT2(0));
        }
        S_OK
    }
    unsafe extern "system" fn adapter_luid(this: *mut c_void, out: *mut LUID) { *out = (*(this as *const FakeAdoptedDev)).luid; }
    unsafe extern "system" fn footprints(this: *mut c_void, desc: *const u8, _: u32, _: u32, _: u64, _: *mut c_void, _: *mut u32, _: *mut u64, total: *mut u64) {
        let d = &mut *(this as *mut FakeAdoptedDev);
        d.calls += 1;
        d.last_flags = u32::from_le_bytes(*(desc.add(0x30) as *const [u8; 4]));
        if !total.is_null() { *total = if d.last_flags & 4 != 0 { u64::MAX } else { 65536 }; }
    }
    let mut orig_vt = [0usize; 44];
    (orig_vt[13], orig_vt[38], orig_vt[43]) = (check_feature as usize, footprints as usize, adapter_luid as usize);
    let mut ext_buf = [0usize; 45];
    ext_buf[0] = orig_vt.as_ptr() as usize;
    ext_buf[1..].copy_from_slice(&orig_vt);
    let luid = LUID { LowPart: 0xD120_0003, HighPart: 0x5A17_0001 };
    let mut dev = FakeAdoptedDev { vt: unsafe { ext_buf.as_ptr().add(1) }, luid, calls: 0, last_flags: u32::MAX };
    let mut x = [0u8; 0x38];
    (x[0], x[0x10], x[0x18], x[0x1C], x[0x1E], x[0x20], x[0x24], x[0x30]) = (3, 64, 64, 1, 1, 24, 1, 4);
    let mut total = 0u64;
    unsafe {
        get_copyable_footprints_x(&mut dev as *mut FakeAdoptedDev as *mut c_void, x.as_ptr(), 0, 1, 0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut total);
    }
    assert_eq!((dev.calls, dev.last_flags & 4, total), (2, 0, 65536));
    if let Some(m) = UAV_FORMAT_SUPPORT.lock().unwrap().as_mut() {
        m.remove(&((luid.LowPart, luid.HighPart), 24));
    };
}

#[test]
fn realign_xbox_one_footprints_uses_1024_byte_row_pitch() {
    let mut layouts = [
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28),
                Width: 96,
                Height: 96,
                Depth: 1,
                RowPitch: 512,
            },
        },
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 49_152,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28),
                Width: 48,
                Height: 48,
                Depth: 1,
                RowPitch: 256,
            },
        },
    ];
    let rows = [96u32, 48u32];
    let row_sizes = [384u64, 192u64];
    let total = realign_xbox_one_footprints(0, &mut layouts, &rows, &row_sizes);
    assert_eq!(layouts[0].Offset, 0);
    assert_eq!(layouts[0].Footprint.RowPitch, 1024);
    assert_eq!(layouts[1].Offset, 96 * 1024);
    assert_eq!(layouts[1].Footprint.RowPitch, 1024);
    assert_eq!(total, 96 * 1024 + 47 * 1024 + 192);
}

#[test]
fn xbox_one_footprints_exclude_base_offset_and_pad_intermediate_slices() {
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    fp.Footprint.RowPitch = 1280;
    fp.Footprint.Depth = 2;
    let mut layouts = [fp];
    let size = realign_xbox_one_footprints(4096, &mut layouts, &[3], &[1100]);
    assert_eq!(layouts[0].Offset, 4096);
    assert_eq!(layouts[0].Footprint.RowPitch, 2048);
    assert_eq!(size, 5 * 2048 + 1100);
    assert_eq!(realign_xbox_one_footprints(u64::MAX - 512, &mut layouts, &[3], &[1100]), u64::MAX);
}

fn placed_desc(dim: u32, width: u64, height: u32, format: u32, flags: u32) -> [u8; 0x38] {
    let mut x = [0u8; 0x38];
    x[0..4].copy_from_slice(&dim.to_le_bytes());
    x[0x10..0x18].copy_from_slice(&width.to_le_bytes());
    x[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
    x[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
    x
}

#[test]
fn note_alias_logs_first_16_and_drops_table_after_cap() {
    let first = PlacedDescSummary::from_desc(&placed_desc(3, 1920, 1080, 28, 0x5));
    assert_eq!(first.to_string(), "dimension 3 1920x1080 format 28 flags 0x5");

    let mut seen = None;
    let logged = AtomicU64::new(0);
    assert_eq!(record_alias_in(&mut seen, &logged, 0x1000, first, MAX_ALIAS_TRACKED), None);
    let mut expected_prev = first;
    for i in 1..=MAX_ALIAS_LOGS {
        let next = PlacedDescSummary::from_desc(&placed_desc(3, 1920 + i, 1080, 28, i as u32));
        assert_eq!(record_alias_in(&mut seen, &logged, 0x1000, next, MAX_ALIAS_TRACKED), Some(expected_prev), "alias #{i}");
        expected_prev = next;
        if i < MAX_ALIAS_LOGS {
            assert!(seen.is_some(), "table stays active before cap (alias #{i})");
        }
    }
    assert!(seen.is_none(), "16th alias must drop the tracking table");
    let after = PlacedDescSummary::from_desc(&placed_desc(1, 4096, 1, 0, 0));
    assert_eq!(record_alias_in(&mut seen, &logged, 0x1000, after, MAX_ALIAS_TRACKED), None);
    assert_eq!(record_alias_in(&mut seen, &logged, 0x2000, after, MAX_ALIAS_TRACKED), None);
    assert!(seen.is_none(), "calls after cap must not reallocate the tracking table");
}

#[test]
fn note_alias_bounds_tracked_entries_without_aliases() {
    let mut seen = None;
    let logged = AtomicU64::new(0);
    let max_tracked = 8;
    let d0 = PlacedDescSummary::from_desc(&placed_desc(3, 64, 64, 28, 1));
    for i in 0..(max_tracked + 5) {
        assert_eq!(record_alias_in(&mut seen, &logged, 0x10000 + i * 0x1000, d0, max_tracked), None);
    }
    assert_eq!(seen.as_ref().unwrap().len(), max_tracked, "tracked VA count must stay bounded");
    let d1 = PlacedDescSummary::from_desc(&placed_desc(3, 128, 128, 28, 2));
    assert_eq!(record_alias_in(&mut seen, &logged, 0x10000, d1, max_tracked), Some(d0), "aliasing a tracked entry still fires");
    assert_eq!(logged.load(Ordering::Relaxed), 1);
}

#[test]
fn note_alias_short_circuits_when_cap_already_reached() {
    let d0 = PlacedDescSummary::from_desc(&placed_desc(3, 32, 32, 28, 0));
    let mut seen = Some(std::collections::HashMap::from([(0x5000usize, d0)]));
    let logged = AtomicU64::new(MAX_ALIAS_LOGS);
    let d1 = PlacedDescSummary::from_desc(&placed_desc(3, 64, 64, 28, 4));
    assert_eq!(record_alias_in(&mut seen, &logged, 0x5000, d1, MAX_ALIAS_TRACKED), None);
    assert!(seen.is_none(), "residual map must be freed once cap is reached");
    assert_eq!(logged.load(Ordering::Relaxed), MAX_ALIAS_LOGS);
}

#[test]
fn base_pso_retains_shader_bytecode_after_title_buffer_changes() {
    let mut vs = vec![0x44u8, 0x58, 0x42, 0x43, 1, 2, 3, 4];
    let mut ps = vec![0x44u8, 0x58, 0x42, 0x43, 9, 8, 7, 6, 5];
    let orig_vs = vs.clone();
    let orig_ps = ps.clone();
    let mut raw = GfxDesc([0u8; GFX_DESC]);
    raw.0[STAGES[0]..STAGES[0] + 8].copy_from_slice(&(vs.as_ptr() as u64).to_le_bytes());
    raw.0[STAGES[0] + 8..STAGES[0] + 16].copy_from_slice(&(vs.len() as u64).to_le_bytes());
    raw.0[STAGES[1]..STAGES[1] + 8].copy_from_slice(&(ps.as_ptr() as u64).to_le_bytes());
    raw.0[STAGES[1] + 8..STAGES[1] + 16].copy_from_slice(&(ps.len() as u64).to_le_bytes());
    let pso_key = 0xDEAD_BEEF_0001usize;
    let pso_key2 = 0xDEAD_BEEF_0002usize;
    unsafe {
        note_base(pso_key as *mut c_void, raw.0.as_ptr() as *const c_void, false);
        note_base(pso_key2 as *mut c_void, raw.0.as_ptr() as *const c_void, false);
    }
    // Overwrite and drop the title's original shader buffers.
    vs.fill(0xAA);
    ps.fill(0xBB);
    drop(vs);
    drop(ps);
    let base = BASES.get(pso_key).expect("base PSO recorded");
    let base2 = BASES.get(pso_key2).expect("second base PSO recorded");
    assert!(Arc::ptr_eq(base.shader_blobs[0].as_ref().unwrap(), base2.shader_blobs[0].as_ref().unwrap()));
    assert!(Arc::ptr_eq(base.shader_blobs[1].as_ref().unwrap(), base2.shader_blobs[1].as_ref().unwrap()));
    let (derived, shaders) = base.desc_with_owned_shaders().unwrap();
    let (vp, vn) = (rd64(&derived.0, STAGES[0]) as *const u8, rd64(&derived.0, STAGES[0] + 8) as usize);
    let (pp, pn) = (rd64(&derived.0, STAGES[1]) as *const u8, rd64(&derived.0, STAGES[1] + 8) as usize);
    assert_eq!(unsafe { std::slice::from_raw_parts(vp, vn) }, orig_vs.as_slice());
    assert_eq!(unsafe { std::slice::from_raw_parts(pp, pn) }, orig_ps.as_slice());
    assert_eq!(rd64(&derived.0, STAGES[2]), 0);
    let weak_vs = Arc::downgrade(base.shader_blobs[0].as_ref().unwrap());
    drop(shaders);
    drop(base);
    drop(base2);
    forget_base(pso_key);
    assert!(weak_vs.upgrade().is_some(), "shared blob stays alive while second PSO holds it");
    forget_base(pso_key2);
    assert!(weak_vs.upgrade().is_none(), "shared blob drops once all owning PSOs are released");
}

#[test]
fn argument_layout_marks_address_fields() {
    let vb_mesh = argument_layout(&[[3, 0, 0, 0], [10, 0, 0, 0]]);
    assert_eq!(
        vb_mesh,
        vec![
            ArgSlot { ty: 3, offset: 0, address: true },
            ArgSlot { ty: 10, offset: 16, address: false },
        ]
    );
    assert_eq!(address_field_offsets(&vb_mesh), vec![0]);

    let rays = argument_layout(&[[9, 0, 0, 0]]);
    assert_eq!(rays, vec![ArgSlot { ty: 9, offset: 0, address: true }]);
    assert_eq!(address_field_offsets(&rays), vec![0, 16, 40, 64]);

    let cbv_rays = argument_layout(&[[6, 0, 0, 0], [9, 0, 0, 0]]);
    assert_eq!(address_field_offsets(&cbv_rays), vec![0, 8, 24, 48, 72]);

    let const_disp = argument_layout(&[[5, 0, 0, 3], [2, 0, 0, 0]]);
    assert_eq!(
        const_disp,
        vec![
            ArgSlot { ty: 5, offset: 0, address: false },
            ArgSlot { ty: 2, offset: 12, address: false },
        ]
    );
    assert!(address_field_offsets(&const_disp).is_empty());
}

#[test]
fn signature_info_keeps_types() {
    let info = super::super::bind::IndirectSignatureInfo::new(false, false, None).with_arg_types(1 << 9);
    assert!(info.address_args(), "DispatchRays carries GPU shader-table addresses");
    assert!(!info.raw_records(), "raw_records excludes DispatchRays");
    assert_eq!(info.arg_types(), 1 << 9);
    assert_eq!(arg_types_mask(&[[3, 0, 0, 0], [10, 0, 0, 0]]), (1 << 3) | (1 << 10));
    assert_eq!(arg_types_mask(&[[105, 0, 0, 0]]), 1 << 15);
}

#[test]
fn strip_native_depth_uav_for_retry_clears_uav_flag_and_maps_uav_state_to_depth_write() {
    let _on = super::super::depth_uav::TestNativeDepthUavGuard::set(true, true, true);
    let mut x = [0u8; 0x38];
    x[0..4].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
    x[0x10..0x18].copy_from_slice(&128u64.to_le_bytes());
    x[0x18..0x1C].copy_from_slice(&128u32.to_le_bytes());
    x[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    x[0x20..0x24].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
    x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    x[0x30..0x34].copy_from_slice(&6u32.to_le_bytes()); // ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS

    // Normal creation keeps ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS and preserves UNORDERED_ACCESS (0x8).
    let mut d = pc_resource_desc(&x);
    let pc_flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    assert_eq!(pc_flags, 6);
    assert_eq!(pc_initial_state_for_desc(6, pc_flags, 0x8), 0x8);

    // Placement/heap retry strips ALLOW_UNORDERED_ACCESS (6 -> 2) and remaps UNORDERED_ACCESS (0x8) -> DEPTH_WRITE (0x10).
    let (retry_flags, retry_state) = strip_native_depth_uav_for_retry(&mut d, 6, 0x8);
    assert_eq!(retry_flags, 2);
    assert_eq!(u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()), 2);
    assert_eq!(retry_state, 0x10);
    assert_eq!(strip_native_depth_uav_for_retry(&mut d, 6, 0x10).1, 0x10);

    // Inside `depth_uav::by_address`, `pc_resource_desc` itself strips ALLOW_UNORDERED_ACCESS.
    let d_ba = super::super::depth_uav::by_address(|| pc_resource_desc(&x));
    assert_eq!(u32::from_le_bytes(d_ba[0x30..0x34].try_into().unwrap()), 2);
}

#[test]
fn sharded_bases_support_insert_read_and_forget() {
    let p0 = 0xDEAD_C300usize;
    let p1 = (p0 + 1..)
        .find(|&k| super::super::sharded::part(k, 64) != super::super::sharded::part(p0, 64))
        .expect("distinct shard key");
    register_test_base(p0, true, DepthBias::new(1.0, 0.0, 2.0));
    register_test_base(p1, false, DepthBias::ZERO);

    assert_eq!(base_depth_bias_info(p0), Some((true, DepthBias::new(1.0, 0.0, 2.0))));
    assert_eq!(base_depth_bias_info(p1), Some((false, DepthBias::ZERO)));
    assert!(take_base_for_forget(p0).is_empty());
    assert_eq!(base_depth_bias_info(p0), None);
    assert_eq!(base_depth_bias_info(p1), Some((false, DepthBias::ZERO)));
    assert!(take_base_for_forget(p1).is_empty());
    assert_eq!(base_depth_bias_info(p1), None);
}

#[test]
fn commit_depth_bias_pso_rejects_forgotten_base_without_leaking_entry() {
    let base = 0xDEAD_C400usize;
    let bias = DepthBias::new(-12.0, 0.0, 1.5);
    let derived = 0xDEAD_D400usize;

    register_test_base(base, false, DepthBias::ZERO);
    // Simulate `take_base_for_forget` having removed `base` from `BASES` before commit acquires
    // `DEPTH_BIAS_PSOS`: `commit_depth_bias_pso` checks `BASES.contains` under `DEPTH_BIAS_PSOS`
    // and rejects `derived` instead of inserting an unreachable orphan entry.
    drop(BASES.remove(base));
    let (res, extra) = commit_depth_bias_pso(base, bias, derived);
    assert_eq!(res, None);
    assert_eq!(extra, derived);
    assert_eq!(
        DEPTH_BIAS_PSOS.lock().unwrap().as_ref().and_then(|m| m.get(&(base, bias)).copied()),
        None,
        "stale commit after BASES removal must never leave an orphan derived PSO in DEPTH_BIAS_PSOS"
    );

    // Racing commit vs `take_base_for_forget`: `derived` must be returned for release exactly once
    // (either as `extra` from `commit_depth_bias_pso` or drained by `take_base_for_forget`), and
    // zero entries for `base` may remain in `DEPTH_BIAS_PSOS`.
    for round in 0..32usize {
        let b = base + round * 0x10;
        let d = derived + round * 0x10;
        register_test_base(b, false, DepthBias::ZERO);
        let ready = std::sync::Arc::new(std::sync::Barrier::new(2));
        let ready_t = ready.clone();
        let h = std::thread::spawn(move || {
            ready_t.wait();
            commit_depth_bias_pso(b, bias, d)
        });
        ready.wait();
        let drained = take_base_for_forget(b);
        let (committed, extra) = h.join().unwrap();
        match committed {
            None => {
                assert_eq!(extra, d);
                assert!(drained.is_empty());
            }
            Some(v) => {
                assert_eq!(v, d);
                assert_eq!(extra, 0);
                assert_eq!(drained, vec![d]);
            }
        }
        assert_eq!(
            DEPTH_BIAS_PSOS.lock().unwrap().as_ref().and_then(|m| m.get(&(b, bias)).copied()),
            None
        );
    }
}

#[test]
fn shared_shader_blob_base_owns_bytes_after_title_and_worker_release() {
    // Capture the same stage from two independent source buffers.
    let mut guest = b"DXBC/base-and-worker/\x00\x01\xff".to_vec();
    let worker_input = guest.clone();
    let worker = real::shader_blob_for_base(&worker_input);
    let weak = Arc::downgrade(&worker);
    let mut raw = GfxDesc([0u8; GFX_DESC]);
    for o in [STAGES[0], STAGES[1]] {
        raw.0[o..o + 8].copy_from_slice(&(guest.as_ptr() as u64).to_le_bytes());
        raw.0[o + 8..o + 16].copy_from_slice(&(guest.len() as u64).to_le_bytes());
    }
    let mut tag = 0u8;
    let handle = std::ptr::addr_of_mut!(tag).cast::<c_void>();
    unsafe { note_base(handle, raw.0.as_ptr().cast(), false) };
    let base = BASES.get(handle as usize).expect("tracked base");
    forget_base(handle as usize);
    assert!(!BASES.contains(handle as usize));
    for blob in &base.shader_blobs[..2] {
        assert!(Arc::ptr_eq(blob.as_ref().unwrap(), &worker));
    }
    assert!(base.shader_blobs[2..].iter().all(Option::is_none));
    guest.fill(0x33);
    drop(guest);
    drop(worker);
    assert!(weak.upgrade().is_some());
    let (derived, shaders) = base.desc_with_owned_shaders().unwrap();
    for o in [STAGES[0], STAGES[1]] {
        let p = rd64(&derived.0, o) as *const u8;
        let n = rd64(&derived.0, o + 8) as usize;
        assert_eq!(p, weak.as_ptr() as *const u8);
        assert_eq!(n, worker_input.len());
        assert_eq!(unsafe { std::slice::from_raw_parts(p, n) }, worker_input.as_slice());
    }
    drop(shaders);
    drop(base);
    assert!(weak.upgrade().is_none());
}

#[test]
fn a_base_gives_its_shaders_back_from_the_heap_or_the_shelf() {
    // (`UCL_SHADER_SHELF=1` in the environment tests the shelf)
    let mut code = b"DXBC/base-on-the-shelf/".repeat(400);
    let expected = code.clone();
    let mut raw = GfxDesc([0u8; GFX_DESC]);
    raw.0[STAGES[1]..STAGES[1] + 8].copy_from_slice(&(code.as_ptr() as u64).to_le_bytes());
    raw.0[STAGES[1] + 8..STAGES[1] + 16].copy_from_slice(&(code.len() as u64).to_le_bytes());
    let mut tag = 0u8;
    let handle = std::ptr::addr_of_mut!(tag).cast::<c_void>();
    unsafe { note_base(handle, raw.0.as_ptr().cast(), false) };
    code.fill(0);
    let base = BASES.get(handle as usize).expect("tracked base");
    forget_base(handle as usize);
    let on = std::env::var("UCL_SHADER_SHELF").is_ok_and(|v| v == "1");
    assert_eq!((base.shelved[1].is_some(), base.shader_blobs[1].is_some()), (on, !on));
    let (derived, _shaders) = base.desc_with_owned_shaders().unwrap();
    let (p, n) = (rd64(&derived.0, STAGES[1]) as *const u8, rd64(&derived.0, STAGES[1] + 8) as usize);
    assert_eq!(unsafe { std::slice::from_raw_parts(p, n) }, expected.as_slice());
    assert_eq!((rd64(&derived.0, STAGES[0]), rd64(&derived.0, STAGES[0] + 8)), (0, 0));
}
