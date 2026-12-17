#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn env_mode_parsing_and_amd_auto_enable() {
    assert_eq!(parse_mode(None), Mode::Auto);
    assert_eq!(parse_mode(Some("")), Mode::Auto);
    assert_eq!(parse_mode(Some("auto")), Mode::Auto);
    assert_eq!(parse_mode(Some("unknown")), Mode::Auto);

    for off in ["0", "off", "OFF", "false", "False", " 0 "] {
        assert_eq!(parse_mode(Some(off)), Mode::Off, "expected Off for {off:?}");
    }
    for on in ["1", "on", "ON", "true", "True", " 1 "] {
        assert_eq!(parse_mode(Some(on)), Mode::On, "expected On for {on:?}");
    }

    // Auto enables only for AMD (0x1002); On/Off override regardless of vendor.
    assert!(should_enable(Mode::Auto, AMD_VENDOR_ID, false));
    assert!(!should_enable(Mode::Auto, 0x10DE, false)); // NVIDIA
    assert!(!should_enable(Mode::Auto, 0x8086, false)); // Intel
    assert!(!should_enable(Mode::Off, AMD_VENDOR_ID, false));
    assert!(should_enable(Mode::On, 0x10DE, false));
    assert!(should_enable(Mode::On, 0x8086, false));
    // The PS5's RADV reports AMD, but Auto leaves the heartbeat off there; On still forces it.
    assert!(!should_enable(Mode::Auto, AMD_VENDOR_ID, true));
    assert!(should_enable(Mode::On, AMD_VENDOR_ID, true));
    assert!(!should_enable(Mode::Off, AMD_VENDOR_ID, true));
}

#[test]
fn heartbeat_hlsl_compiles_with_d3dcompile() {
    let fxc = heartbeat_cs_with(false).expect("HEARTBEAT_HLSL failed dynamic D3DCompile(cs_5_0)");
    assert!(fxc.len() >= 32, "expected valid FXC DXBC container, got {} bytes", fxc.len());
    assert_eq!(&fxc[..4], b"DXBC", "expected DXBC magic header from FXC");

    let builtin = heartbeat_cs_with(true).expect("built-in gpu_awake_cs failed");
    assert!(builtin.len() >= 36, "expected valid DXIL container, got {} bytes", builtin.len());
    assert_eq!(&builtin[..4], b"DXBC", "expected DXBC magic header from built-in DXIL");
    assert_eq!(&builtin[4..20], &crate::gpu::dxil::container::hash(&builtin[20..])[..]);

    let default_bc = compile_heartbeat_cs().expect("default heartbeat CS compilation failed");
    assert!(default_bc.len() >= 32 && &default_bc[..4] == b"DXBC");
}

#[test]
fn compile_fxc_dynamic_valid_and_invalid_hlsl() {
    use super::super::builtin_shaders::compile_fxc_dynamic;

    let ok = compile_fxc_dynamic("[numthreads(1, 1, 1)] void main() {}", "cs_5_0")
        .expect("valid minimal CS should compile through dynamic d3dcompiler_47.dll");
    assert!(ok.len() >= 32 && &ok[..4] == b"DXBC");

    assert!(
        compile_fxc_dynamic("this is not valid HLSL !!!", "cs_5_0").is_none(),
        "invalid HLSL must fail dynamic D3DCompile"
    );
}

#[test]
fn heartbeat_builtin_cs_builds_compute_pso_on_sm66_device() {
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        return;
    };
    unsafe {
        assert!(super::super::builtin_shaders::device_supports_sm66(&dev));
        let bc = heartbeat_cs_with(true).expect("built-in gpu_awake_cs");
        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &param,
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut rs_blob = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)
            .expect("serialize heartbeat RS");
        let rs_blob = rs_blob.expect("RS blob");
        let rs_bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer() as *const u8, rs_blob.GetBufferSize());
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, rs_bytes).expect("CreateRootSignature");
        let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(rs)),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bc.as_ptr() as *const c_void,
                BytecodeLength: bc.len(),
            },
            ..Default::default()
        };
        let pso_res: windows::core::Result<ID3D12PipelineState> = dev.CreateComputePipelineState(&pso_desc);
        ManuallyDrop::drop(&mut pso_desc.pRootSignature);
        pso_res.expect("CreateComputePipelineState must accept built-in gpu_awake_cs");
    }
}
