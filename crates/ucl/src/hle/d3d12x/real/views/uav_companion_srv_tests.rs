#![cfg(feature = "t-d3d12x-real")]
use super::*;
use windows::Win32::Graphics::Dxgi::Common::*;

fn tex_desc(dim: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, d: u16, mips: u16, fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: dim,
        Width: w,
        Height: h,
        DepthOrArraySize: d,
        MipLevels: mips,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
        ..Default::default()
    }
}

#[test]
fn uav_companion_srv_covers_all_image_dimensions_and_wildcards() {
    let uav_flag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    // Texture1D
    let rd1d = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 16, 1, 1, 4, DXGI_FORMAT_R32_UINT, uav_flag);
    let u1d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_UAV { MipSlice: 2 } },
    };
    let s1d = uav_companion_srv(Some(&rd1d), Some(&u1d), false).expect("1D companion SRV");
    assert_eq!((s1d.ViewDimension, s1d.Format), (D3D12_SRV_DIMENSION_TEXTURE1D, DXGI_FORMAT_R32_UINT));
    assert_eq!(unsafe { (s1d.Anonymous.Texture1D.MostDetailedMip, s1d.Anonymous.Texture1D.MipLevels) }, (2, 1));

    // Texture1DArray with ArraySize = u32::MAX wildcard
    let rd1da = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 16, 1, 5, 2, DXGI_FORMAT_R32_UINT, uav_flag);
    let u1da = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture1DArray: D3D12_TEX1D_ARRAY_UAV { MipSlice: 1, FirstArraySlice: 2, ArraySize: u32::MAX },
        },
    };
    let s1da = uav_companion_srv(Some(&rd1da), Some(&u1da), false).expect("1DArray companion SRV");
    assert_eq!((s1da.ViewDimension, s1da.Format), (D3D12_SRV_DIMENSION_TEXTURE1DARRAY, DXGI_FORMAT_R32_UINT));
    assert_eq!(
        unsafe { (s1da.Anonymous.Texture1DArray.MostDetailedMip, s1da.Anonymous.Texture1DArray.MipLevels, s1da.Anonymous.Texture1DArray.FirstArraySlice, s1da.Anonymous.Texture1DArray.ArraySize) },
        (1, 1, 2, 3)
    );

    // Texture2D with PlaneSlice
    let rd2d = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 32, 32, 1, 3, DXGI_FORMAT_R16G16B16A16_FLOAT, uav_flag);
    let u2d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 1, PlaneSlice: 1 } },
    };
    let s2d = uav_companion_srv(Some(&rd2d), Some(&u2d), false).expect("2D companion SRV");
    assert_eq!(s2d.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
    assert_eq!(unsafe { (s2d.Anonymous.Texture2D.MostDetailedMip, s2d.Anonymous.Texture2D.MipLevels, s2d.Anonymous.Texture2D.PlaneSlice) }, (1, 1, 1));

    // Texture2DArray with ArraySize = u32::MAX wildcard
    let rd2da = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 32, 32, 6, 2, DXGI_FORMAT_R32_FLOAT, uav_flag);
    let u2da = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 2, ArraySize: u32::MAX, PlaneSlice: 0 },
        },
    };
    let s2da = uav_companion_srv(Some(&rd2da), Some(&u2da), false).expect("2DArray companion SRV");
    assert_eq!(s2da.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
    assert_eq!(
        unsafe { (s2da.Anonymous.Texture2DArray.MostDetailedMip, s2da.Anonymous.Texture2DArray.MipLevels, s2da.Anonymous.Texture2DArray.FirstArraySlice, s2da.Anonymous.Texture2DArray.ArraySize) },
        (0, 1, 2, 4)
    );

    // Texture3D
    let rd3d = tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 8, 8, 8, 3, DXGI_FORMAT_R16G16B16A16_FLOAT, uav_flag);
    let u3d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 1, FirstWSlice: 0, WSize: 4 } },
    };
    let s3d = uav_companion_srv(Some(&rd3d), Some(&u3d), false).expect("3D companion SRV");
    assert_eq!((s3d.ViewDimension, s3d.Format), (D3D12_SRV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16G16B16A16_FLOAT));
    assert_eq!(unsafe { (s3d.Anonymous.Texture3D.MostDetailedMip, s3d.Anonymous.Texture3D.MipLevels) }, (1, 1));

    // Default UAV (desc = None) on 3D and 2DArray
    let def3d = uav_companion_srv(Some(&rd3d), None, false).expect("default 3D companion SRV");
    assert_eq!((def3d.ViewDimension, def3d.Format), (D3D12_SRV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16G16B16A16_FLOAT));
    assert_eq!(unsafe { (def3d.Anonymous.Texture3D.MostDetailedMip, def3d.Anonymous.Texture3D.MipLevels) }, (0, 1));
    let def2da = uav_companion_srv(Some(&rd2da), None, false).expect("default 2DArray companion SRV");
    assert_eq!(def2da.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
    assert_eq!(unsafe { def2da.Anonymous.Texture2DArray.ArraySize }, 6);

    // Null resource / DENY_SHADER_RESOURCE normalizes UNKNOWN and clamps ranges
    let null_u3d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 3, FirstWSlice: 1, WSize: u32::MAX } },
    };
    let ns3d = uav_companion_srv(None, Some(&null_u3d), true).expect("null 3D companion SRV");
    assert_eq!((ns3d.ViewDimension, ns3d.Format), (D3D12_SRV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_FLOAT));
    assert_eq!(unsafe { (ns3d.Anonymous.Texture3D.MostDetailedMip, ns3d.Anonymous.Texture3D.MipLevels) }, (0, 1));

    let deny_typeless = tex_desc(
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R32_TYPELESS,
        uav_flag | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    );
    let ns_deny = uav_companion_srv(Some(&deny_typeless), None, true).expect("DENY_SHADER_RESOURCE null SRV");
    assert_eq!((ns_deny.ViewDimension, ns_deny.Format), (D3D12_SRV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_FLOAT));

    // Buffer UAV has no image companion SRV
    let ubuf = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    assert!(uav_companion_srv(None, Some(&ubuf), false).is_none());

    // null_uav_desc matches dimension
    assert_eq!(null_uav_desc(Some(&u1d), None).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE1D);
    assert_eq!(null_uav_desc(Some(&u1da), None).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE1DARRAY);
    assert_eq!(null_uav_desc(Some(&u2da), None).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
    assert_eq!(null_uav_desc(Some(&u3d), None).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
    assert_eq!(null_uav_desc(None, Some(&rd3d)).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
}

/// GPU: verify on real SM 6.6 `ResourceDescriptorHeap` execution that:
/// 1. `dev_create_uav_x` populates companion SRVs at `ResourceDescriptorHeap[t[0]]` for all
///    image UAV dimensions (`Texture1D`, `Texture1DArray`, `Texture2D`, `Texture2DArray`,
///    `Texture3D`, including `ArraySize = u32::MAX` and `Texture3D` mip > 0).
/// 2. `dev_create_srv_x` and `dev_create_uav_x` with `pResource == NULL` write valid T#
///    descriptors referencing `slot.index` (never `[0; 8]` -> `ResourceDescriptorHeap[0]`),
///    so reading them on the GPU returns `0` instead of aliasing slot 0 or faulting.
#[test]
fn gpu_uav_companion_srv_and_null_image_views() {
    const CHILD: &str = "UCL_TEST_UAV_COMPANION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "hle::d3d12x::real::views::uav_companion_srv_tests::gpu_uav_companion_srv_and_null_image_views", "--nocapture"])
            .env(CHILD, "1")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    unsafe {
        let mut dev_opt: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev_opt).is_err() {
            crate::gpu::recomp::runner::skip_test("no D3D12 hardware GPU");
            return;
        }
        let dev = dev_opt.unwrap();
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
        if dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as *mut c_void, std::mem::size_of_val(&sm) as u32).is_err()
            || sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0
        {
            crate::gpu::recomp::runner::skip_test("GPU lacks SM 6.6 ResourceDescriptorHeap");
            return;
        }

        assert!(crate::gpu::uma::get().is_some(), "UMA init failed in test subprocess");
        adopt(dev.as_raw(), Kind::Device);

        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&heap_desc).expect("shader-visible heap");
        let pc_cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        let pc_gpu = heap.GetGPUDescriptorHandleForHeapStart().ptr;
        let heap_key = heap.as_raw() as usize;
        assert!(super::super::super::console_heap::register(heap_key, 16, pc_cpu, pc_gpu, inc, false, false, true));
        let base_cpu = super::super::super::console_heap::start(heap_key).expect("console heap start");
        let slot_cpu = |k: u64| base_cpu + k * super::super::super::console_heap::SLOT as u64;
        let read_t = |k: u64| -> [u32; 8] {
            let mut w = [0u32; 8];
            std::ptr::copy_nonoverlapping(slot_cpu(k) as *const u32, w.as_mut_ptr(), 8);
            w
        };

        let default_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let make_tex = |desc: &D3D12_RESOURCE_DESC| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut r)
                .expect("CreateCommittedResource texture");
            r.unwrap()
        };

        let uav_flag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        // Slot 0: poison texture (written with 0xBAD0_BAD0) so any null view that wrongly
        // indexes ResourceDescriptorHeap[0] reads 0xBAD0_BAD0 instead of 0.
        let t0 = make_tex(&tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 4, 4, 4, 1, DXGI_FORMAT_R32_UINT, uav_flag));
        let t1d = make_tex(&tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 4, 1, 1, 1, DXGI_FORMAT_R32_UINT, uav_flag));
        let t1da = make_tex(&tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 4, 1, 3, 1, DXGI_FORMAT_R32_UINT, uav_flag));
        let t2d = make_tex(&tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 4, 1, 1, DXGI_FORMAT_R32_UINT, uav_flag));
        let t2da = make_tex(&tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 4, 3, 1, DXGI_FORMAT_R32_UINT, uav_flag));
        let t3d = make_tex(&tex_desc(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 4, 4, 4, 2, DXGI_FORMAT_R32_UINT, uav_flag));

        let u0 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: 4 } },
        };
        let u1d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture1D: D3D12_TEX1D_UAV { MipSlice: 0 } },
        };
        let u1da = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 1, ArraySize: u32::MAX },
            },
        };
        let u2d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
        };
        let u2da = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 1, ArraySize: u32::MAX, PlaneSlice: 0 },
            },
        };
        let u3d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 1, FirstWSlice: 0, WSize: 2 } },
        };
        let null_srv_3d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 } },
        };
        let null_uav_3d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: 1 } },
        };
        let null_srv_2da = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MostDetailedMip: 0, MipLevels: 1, FirstArraySlice: 0, ArraySize: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
            },
        };

        dev_create_uav_x(dev.as_raw(), t0.as_raw(), std::ptr::null_mut(), &u0, slot_cpu(0));
        dev_create_uav_x(dev.as_raw(), t1d.as_raw(), std::ptr::null_mut(), &u1d, slot_cpu(1));
        dev_create_uav_x(dev.as_raw(), t1da.as_raw(), std::ptr::null_mut(), &u1da, slot_cpu(2));
        dev_create_uav_x(dev.as_raw(), t2d.as_raw(), std::ptr::null_mut(), &u2d, slot_cpu(3));
        dev_create_uav_x(dev.as_raw(), t2da.as_raw(), std::ptr::null_mut(), &u2da, slot_cpu(4));
        dev_create_uav_x(dev.as_raw(), t3d.as_raw(), std::ptr::null_mut(), &u3d, slot_cpu(5));
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv_3d, slot_cpu(6));
        dev_create_uav_x(dev.as_raw(), std::ptr::null_mut(), std::ptr::null_mut(), &null_uav_3d, slot_cpu(7));
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv_2da, slot_cpu(8));

        // Also exercise CPU-only staging heap -> shader-visible CopyDescriptorsSimple:
        // slot 9 receives a copy of the Texture3D UAV (slot 5) and slot 10 receives a copy
        // of the null Texture3D SRV (slot 6), verifying both PC descriptors and T# renumbering.
        let cpu_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        let cpu_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&cpu_heap_desc).expect("CPU-only heap");
        let cpu_heap_key = cpu_heap.as_raw() as usize;
        assert!(super::super::super::console_heap::register(
            cpu_heap_key,
            4,
            cpu_heap.GetCPUDescriptorHandleForHeapStart().ptr as u64,
            0,
            inc,
            false,
            false,
            false,
        ));
        let stage_base = super::super::super::console_heap::start(cpu_heap_key).expect("staging console heap start");
        let stage_cpu = |k: u64| stage_base + k * super::super::super::console_heap::SLOT as u64;
        dev_create_uav_x(dev.as_raw(), t3d.as_raw(), std::ptr::null_mut(), &u3d, stage_cpu(0));
        dev_create_srv_x(dev.as_raw(), std::ptr::null_mut(), &null_srv_3d, stage_cpu(1));
        dev_copy_descriptors_simple_x(dev.as_raw(), 2, slot_cpu(9), stage_cpu(0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32);

        let w0 = read_t(0);
        let w1d = read_t(1);
        let w1da = read_t(2);
        let w2d = read_t(3);
        let w2da = read_t(4);
        let w3d = read_t(5);
        let wn_srv3d = read_t(6);
        let wn_uav3d = read_t(7);
        let wn_srv2da = read_t(8);
        let w_copy_3d = read_t(9);
        let w_copy_null = read_t(10);

        // Verify Texture3D mip 1 depth is scaled (4 >> 1 = 2 -> depth - 1 = 1 in word 4 [12:0]).
        assert_eq!((w3d[0], w3d[3] >> 28, w3d[4] & 0x1FFF), (10, 10, 1), "3D mip 1 T# descriptor");
        // Verify null image SRVs/UAVs carry their real non-zero slot index and image type.
        assert_eq!((wn_srv3d[0], wn_srv3d[3] >> 28), (12, 10), "null 3D SRV must reference slot 6 (index 12)");
        assert_eq!((wn_uav3d[0], wn_uav3d[3] >> 28), (14, 10), "null 3D UAV must reference slot 7 (index 14)");
        assert_eq!((wn_srv2da[0], wn_srv2da[3] >> 28), (16, 13), "null 2DArray SRV must reference slot 8 (index 16)");
        // Verify copied descriptors were renumbered to their destination heap indices.
        assert_eq!((w_copy_3d[0], w_copy_3d[3] >> 28), (18, 10), "copied 3D UAV must renumber to slot 9 (index 18)");
        assert_eq!((w_copy_null[0], w_copy_null[3] >> 28), (20, 10), "copied null 3D SRV must renumber to slot 10 (index 20)");

        // Output buffer (10 uints) + readback buffer.
        let buf_desc = |flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE, &buf_desc(uav_flag), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut out_buf)
            .expect("output buffer");
        let out_buf = out_buf.unwrap();
        let rb_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut rb_buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&rb_heap, D3D12_HEAP_FLAG_NONE, &buf_desc(D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb_buf)
            .expect("readback buffer");
        let rb_buf = rb_buf.unwrap();

        // Root signature: 12 root constants at b0 + 1 root UAV at u0 + direct ResourceDescriptorHeap access.
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 12 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            ..Default::default()
        };
        let mut ser = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).expect("serialize RS");
        let ser = ser.unwrap();
        let rs: ID3D12RootSignature = dev
            .CreateRootSignature(0, std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()))
            .expect("create RS");

        let write_hlsl = r#"
cbuffer Idx : register(b0) {
    uint i0, i1d, i1da, i2d, i2da, i3d, in_srv3d, in_uav3d, in_srv2da, icopy_3d, icopy_null, pad;
};
[numthreads(1, 1, 1)]
void main() {
    RWTexture3D<uint> u0 = ResourceDescriptorHeap[i0 + 1];
    u0[uint3(0, 0, 0)] = 0xBAD0BAD0u;
    RWTexture1D<uint> u1d = ResourceDescriptorHeap[i1d + 1];
    u1d[2] = 0x11110001u;
    RWTexture1DArray<uint> u1da = ResourceDescriptorHeap[i1da + 1];
    u1da[uint2(2, 1)] = 0x22220002u;
    RWTexture2D<uint> u2d = ResourceDescriptorHeap[i2d + 1];
    u2d[uint2(1, 2)] = 0x33330003u;
    RWTexture2DArray<uint> u2da = ResourceDescriptorHeap[i2da + 1];
    u2da[uint3(1, 2, 1)] = 0x44440004u;
    RWTexture3D<uint> u3d = ResourceDescriptorHeap[i3d + 1];
    u3d[uint3(1, 0, 1)] = 0x55550005u;
    RWTexture3D<uint> unull = ResourceDescriptorHeap[in_uav3d + 1];
    unull[uint3(0, 0, 0)] = 0xDEADCAFEu;
}
"#;
        let read_hlsl = r#"
cbuffer Idx : register(b0) {
    uint i0, i1d, i1da, i2d, i2da, i3d, in_srv3d, in_uav3d, in_srv2da, icopy_3d, icopy_null, pad;
};
RWByteAddressBuffer out_buf : register(u0);
[numthreads(1, 1, 1)]
void main() {
    Texture1D<uint> s1d = ResourceDescriptorHeap[i1d];
    Texture1DArray<uint> s1da = ResourceDescriptorHeap[i1da];
    Texture2D<uint> s2d = ResourceDescriptorHeap[i2d];
    Texture2DArray<uint> s2da = ResourceDescriptorHeap[i2da];
    Texture3D<uint> s3d = ResourceDescriptorHeap[i3d];
    Texture3D<float> ns3d = ResourceDescriptorHeap[in_srv3d];
    Texture3D<uint> nu3d = ResourceDescriptorHeap[in_uav3d];
    Texture2DArray<uint> ns2da = ResourceDescriptorHeap[in_srv2da];
    Texture3D<uint> scopy3d = ResourceDescriptorHeap[icopy_3d];
    Texture3D<float> scopynull = ResourceDescriptorHeap[icopy_null];
    out_buf.Store(0,  s1d.Load(int2(2, 0)));
    out_buf.Store(4,  s1da.Load(int3(2, 1, 0)));
    out_buf.Store(8,  s2d.Load(int3(1, 2, 0)));
    out_buf.Store(12, s2da.Load(int4(1, 2, 1, 0)));
    out_buf.Store(16, s3d.Load(int4(1, 0, 1, 0)));
    out_buf.Store(20, asuint(ns3d.Load(int4(0, 0, 0, 0))));
    out_buf.Store(24, nu3d.Load(int4(0, 0, 0, 0)));
    out_buf.Store(28, ns2da.Load(int4(0, 0, 0, 0)));
    out_buf.Store(32, scopy3d.Load(int4(1, 0, 1, 0)));
    out_buf.Store(36, asuint(scopynull.Load(int4(0, 0, 0, 0))));
}
"#;
        let write_dxil = crate::gpu::recomp::dxc::compile(write_hlsl, "main", "cs_6_6", &[]).expect("compile write CS");
        let read_dxil = crate::gpu::recomp::dxc::compile(read_hlsl, "main", "cs_6_6", &[]).expect("compile read CS");

        let make_pso = |dxil: &[u8]| -> ID3D12PipelineState {
            let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: bytecode(dxil),
                ..Default::default()
            };
            let pso = dev.CreateComputePipelineState(&d).expect("create compute PSO");
            let _ = std::mem::ManuallyDrop::into_inner(d.pRootSignature);
            pso
        };
        let write_pso = make_pso(&write_dxil);
        let read_pso = make_pso(&read_dxil);

        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("queue");
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&write_pso)).expect("list");

        let idx_consts: [u32; 12] = [w0[0], w1d[0], w1da[0], w2d[0], w2da[0], w3d[0], wn_srv3d[0], wn_uav3d[0], wn_srv2da[0], w_copy_3d[0], w_copy_null[0], 0];
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&rs);
        list.SetComputeRoot32BitConstants(0, 12, idx_consts.as_ptr() as *const c_void, 0);
        list.SetComputeRootUnorderedAccessView(1, out_buf.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);

        let transition = |r: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
        };
        let barriers = [transition(&t0), transition(&t1d), transition(&t1da), transition(&t2d), transition(&t2da), transition(&t3d)];
        list.ResourceBarrier(&barriers);
        for b in barriers {
            let tr = std::mem::ManuallyDrop::into_inner(b.Anonymous.Transition);
            let _ = std::mem::ManuallyDrop::into_inner(tr.pResource);
        }

        list.SetPipelineState(&read_pso);
        list.Dispatch(1, 1, 1);

        let out_tr = [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(out_buf.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }];
        list.ResourceBarrier(&out_tr);
        for b in out_tr {
            let tr = std::mem::ManuallyDrop::into_inner(b.Anonymous.Transition);
            let _ = std::mem::ManuallyDrop::into_inner(tr.pResource);
        }
        list.CopyBufferRegion(&rb_buf, 0, &out_buf, 0, 40);
        list.Close().expect("close list");

        let cmd: ID3D12CommandList = list.cast().unwrap();
        q.ExecuteCommandLists(&[Some(cmd)]);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        q.Signal(&fence, 1).expect("signal");
        while fence.GetCompletedValue() < 1 {
            assert!(dev.GetDeviceRemovedReason().is_ok(), "device removed during GPU test: {:?}", dev.GetDeviceRemovedReason());
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(dev.GetDeviceRemovedReason().is_ok(), "device removed: {:?}", dev.GetDeviceRemovedReason());

        let mut mapped = std::ptr::null_mut();
        rb_buf.Map(0, None, Some(&mut mapped)).expect("map readback");
        let got = std::slice::from_raw_parts(mapped as *const u32, 10).to_vec();
        rb_buf.Unmap(0, None);

        super::super::super::console_heap::unregister(cpu_heap_key);
        super::super::super::console_heap::unregister(heap_key);

        assert_eq!(
            got,
            vec![0x1111_0001, 0x2222_0002, 0x3333_0003, 0x4444_0004, 0x5555_0005, 0, 0, 0, 0x5555_0005, 0],
            "companion SRVs (1D, 1DArray, 2D, 2DArray, 3D), null image views, and copied staging slots must all read back accurately"
        );
    }
}
