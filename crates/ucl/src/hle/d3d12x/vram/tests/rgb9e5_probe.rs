use super::*;
use crate::gpu::desc::{ucl_image_for_uav_view, ImageType};
use crate::gpu::dxil::{kernel, validate};
use crate::gpu::rdna2;
use crate::gpu::recomp::{dxc, runner, CsInterface};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventA, WaitForSingleObject, INFINITE};

/// Encode `(1.0, 0.5, 0.25)` in DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
/// shared exponent biased by 15, N=9 -> E=16 (scale 2^(16-15-9) = 2^-8):
/// R = 256 (1.0), G = 128 (0.5), B = 64 (0.25).
const PACKED_RGB9E5_1_05_025: u32 = (16 << 27) | (64 << 18) | (128 << 9) | 256;

/// Fetch native PC `ID3D12Device` vtable entry `slot` (always bypassing UCL console hooks
/// whether `dev` has been adopted or not, including when another test adopted the process
/// singleton `ID3D12Device` for this adapter).
unsafe fn raw_dev_slot(dev: &ID3D12Device, slot: usize, _adopted: bool) -> usize {
    super::super::super::real::native_fn(dev.as_raw(), slot)
}

unsafe fn raw_create_queue(dev: &ID3D12Device, desc: &D3D12_COMMAND_QUEUE_DESC, adopted: bool) -> ID3D12CommandQueue {
    type F = unsafe extern "system" fn(*mut c_void, *const D3D12_COMMAND_QUEUE_DESC, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 8, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), desc, &ID3D12CommandQueue::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateCommandQueue failed: {hr:#x}");
    ID3D12CommandQueue::from_raw(out)
}

unsafe fn raw_create_allocator(dev: &ID3D12Device, ty: D3D12_COMMAND_LIST_TYPE, adopted: bool) -> ID3D12CommandAllocator {
    type F = unsafe extern "system" fn(*mut c_void, D3D12_COMMAND_LIST_TYPE, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 9, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), ty, &ID3D12CommandAllocator::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateCommandAllocator failed: {hr:#x}");
    ID3D12CommandAllocator::from_raw(out)
}

unsafe fn raw_create_list(dev: &ID3D12Device, ty: D3D12_COMMAND_LIST_TYPE, alloc: &ID3D12CommandAllocator, adopted: bool) -> ID3D12GraphicsCommandList {
    type F = unsafe extern "system" fn(*mut c_void, u32, D3D12_COMMAND_LIST_TYPE, *mut c_void, *mut c_void, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 12, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), 0, ty, alloc.as_raw(), std::ptr::null_mut(), &ID3D12GraphicsCommandList::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateCommandList failed: {hr:#x}");
    ID3D12GraphicsCommandList::from_raw(out)
}

unsafe fn raw_create_heap(dev: &ID3D12Device, desc: &D3D12_DESCRIPTOR_HEAP_DESC, adopted: bool) -> ID3D12DescriptorHeap {
    type F = unsafe extern "system" fn(*mut c_void, *const D3D12_DESCRIPTOR_HEAP_DESC, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 14, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), desc, &ID3D12DescriptorHeap::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateDescriptorHeap failed: {hr:#x}");
    ID3D12DescriptorHeap::from_raw(out)
}

unsafe fn raw_desc_stride(dev: &ID3D12Device, ty: D3D12_DESCRIPTOR_HEAP_TYPE, adopted: bool) -> usize {
    type F = unsafe extern "system" fn(*mut c_void, D3D12_DESCRIPTOR_HEAP_TYPE) -> u32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 15, adopted));
    f(dev.as_raw(), ty) as usize
}

unsafe fn raw_create_root_sig(dev: &ID3D12Device, bytes: &[u8], adopted: bool) -> ID3D12RootSignature {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const c_void, usize, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 16, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), 0, bytes.as_ptr() as *const c_void, bytes.len(), &ID3D12RootSignature::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateRootSignature failed: {hr:#x}");
    ID3D12RootSignature::from_raw(out)
}

unsafe fn raw_create_compute_pso(dev: &ID3D12Device, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC, adopted: bool) -> ID3D12PipelineState {
    type F = unsafe extern "system" fn(*mut c_void, *const D3D12_COMPUTE_PIPELINE_STATE_DESC, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 11, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), desc, &ID3D12PipelineState::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateComputePipelineState failed: {hr:#x}");
    ID3D12PipelineState::from_raw(out)
}

unsafe fn raw_create_committed(
    dev: &ID3D12Device,
    props: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    adopted: bool,
) -> ID3D12Resource {
    type F = unsafe extern "system" fn(*mut c_void, *const D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS, *const D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, *const D3D12_CLEAR_VALUE, *const windows::core::GUID, *mut *mut c_void) -> i32;
    let f: F = std::mem::transmute(raw_dev_slot(dev, 27, adopted));
    let mut out = std::ptr::null_mut();
    let hr = f(dev.as_raw(), props, D3D12_HEAP_FLAG_NONE, desc, state, std::ptr::null(), &ID3D12Resource::IID, &mut out);
    assert!(hr >= 0 && !out.is_null(), "CreateCommittedResource failed: {hr:#x}");
    ID3D12Resource::from_raw(out)
}

unsafe fn raw_create_srv(dev: &ID3D12Device, res: &ID3D12Resource, desc: &D3D12_SHADER_RESOURCE_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE, adopted: bool) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE);
    let f: F = std::mem::transmute(raw_dev_slot(dev, 18, adopted));
    f(dev.as_raw(), res.as_raw(), desc, h);
}

unsafe fn raw_create_uav(dev: &ID3D12Device, res: &ID3D12Resource, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC, h: D3D12_CPU_DESCRIPTOR_HANDLE, adopted: bool) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE);
    let f: F = std::mem::transmute(raw_dev_slot(dev, 19, adopted));
    f(dev.as_raw(), res.as_raw(), std::ptr::null_mut(), desc, h);
}

unsafe fn run_and_wait(dev: &ID3D12Device, q: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList) {
    list.Close().expect("close list");
    let cl: ID3D12CommandList = list.cast().unwrap();
    q.ExecuteCommandLists(&[Some(cl)]);
    let fence: ID3D12Fence = super::super::super::title_textures::own_work(|| dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)).expect("fence");
    let ev = CreateEventA(None, false, false, None).expect("event");
    q.Signal(&fence, 1).expect("signal");
    fence.SetEventOnCompletion(1, ev).expect("set event");
    WaitForSingleObject(ev, INFINITE);
    let _ = windows::Win32::Foundation::CloseHandle(ev);
}

unsafe fn make_root_sig_2_table(dev: &ID3D12Device, adopted: bool) -> ID3D12RootSignature {
    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 2,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 2,
        },
    ];
    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: ranges.len() as u32,
                pDescriptorRanges: ranges.as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: &param,
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob = None;
    let mut err = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut err))
        .expect("serialize root sig");
    let blob = blob.unwrap();
    let bytes = std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
    raw_create_root_sig(dev, bytes, adopted)
}

unsafe fn make_pso(dev: &ID3D12Device, rs: &ID3D12RootSignature, dxil: &[u8], adopted: bool) -> ID3D12PipelineState {
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr() as *const c_void,
            BytecodeLength: dxil.len(),
        },
        ..Default::default()
    };
    let pso = raw_create_compute_pso(dev, &pso_desc, adopted);
    std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    pso
}

unsafe fn probe_alias_pair(
    dev: &ID3D12Device,
    label: &str,
    is_3d: bool,
    w: u64,
    h: u32,
    d: u16,
    uav_res: &ID3D12Resource,
    srv_res: &ID3D12Resource,
    adopted: bool,
) -> [f32; 8] {
    let rs = make_root_sig_2_table(dev, adopted);
    let hlsl_write = if is_3d {
        format!(
            "RWTexture3D<uint> dst : register(u0);
             [numthreads(4,4,4)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {w} && id.y < {h} && id.z < {d}) dst[id] = {PACKED_RGB9E5_1_05_025}u;
             }}"
        )
    } else {
        format!(
            "RWTexture2D<uint> dst : register(u0);
             [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {w} && id.y < {h}) dst[id.xy] = {PACKED_RGB9E5_1_05_025}u;
             }}"
        )
    };
    let hlsl_read = if is_3d {
        format!(
            "Texture3D<float4> src : register(t0);
             RWStructuredBuffer<float> outbuf : register(u1);
             [numthreads(1,1,1)] void main() {{
                 float4 a = src.Load(int4(0, 0, 0, 0));
                 float4 b = src.Load(int4({}, {}, {}, 0));
                 outbuf[0]=a.x; outbuf[1]=a.y; outbuf[2]=a.z; outbuf[3]=a.w;
                 outbuf[4]=b.x; outbuf[5]=b.y; outbuf[6]=b.z; outbuf[7]=b.w;
             }}",
            w / 2,
            h / 2,
            d / 2
        )
    } else {
        format!(
            "Texture2D<float4> src : register(t0);
             RWStructuredBuffer<float> outbuf : register(u1);
             [numthreads(1,1,1)] void main() {{
                 float4 a = src.Load(int3(0, 0, 0));
                 float4 b = src.Load(int3({}, {}, 0));
                 outbuf[0]=a.x; outbuf[1]=a.y; outbuf[2]=a.z; outbuf[3]=a.w;
                 outbuf[4]=b.x; outbuf[5]=b.y; outbuf[6]=b.z; outbuf[7]=b.w;
             }}",
            w / 2,
            h / 2
        )
    };
    let dxil_w = dxc::compile(&hlsl_write, "main", "cs_6_0", &[]).expect("compile write");
    let dxil_r = dxc::compile(&hlsl_read, "main", "cs_6_0", &[]).expect("compile read");
    let pso_w = make_pso(dev, &rs, &dxil_w, adopted);
    let pso_r = make_pso(dev, &rs, &dxil_r, adopted);

    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 32,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let out_gpu = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        &buf_desc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        adopted,
    );

    let rb_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..buf_desc };
    let out_rb = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        &rb_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        adopted,
    );

    let heap = raw_create_heap(
        dev,
        &D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        },
        adopted,
    );
    let step = raw_desc_stride(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, adopted);
    let h0 = heap.GetCPUDescriptorHandleForHeapStart();
    let h1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0.ptr + step };
    let h2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0.ptr + 2 * step };

    let mut uav0 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: if is_3d { D3D12_UAV_DIMENSION_TEXTURE3D } else { D3D12_UAV_DIMENSION_TEXTURE2D },
        ..Default::default()
    };
    if is_3d {
        uav0.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: d as u32 };
    }
    raw_create_uav(dev, uav_res, &uav0, h0, adopted);

    let mut uav1 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    uav1.Anonymous.Buffer = D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 8, StructureByteStride: 4, ..Default::default() };
    raw_create_uav(dev, &out_gpu, &uav1, h1, adopted);

    let mut srv0 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: if is_3d { D3D12_SRV_DIMENSION_TEXTURE3D } else { D3D12_SRV_DIMENSION_TEXTURE2D },
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    if is_3d {
        srv0.Anonymous.Texture3D = D3D12_TEX3D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 };
    } else {
        srv0.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 };
    }
    raw_create_srv(dev, srv_res, &srv0, h2, adopted);

    let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, adopted);
    let alloc = raw_create_allocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, adopted);
    let list = raw_create_list(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, adopted);

    list.SetDescriptorHeaps(&[Some(heap.clone())]);
    list.SetComputeRootSignature(&rs);
    list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());

    let tr_uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(uav_res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_COMMON,
                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            }),
        },
    };
    list.ResourceBarrier(&[tr_uav]);
    list.SetPipelineState(&pso_w);
    if is_3d {
        list.Dispatch((w as u32).div_ceil(4), h.div_ceil(4), (d as u32).div_ceil(4));
    } else {
        list.Dispatch((w as u32).div_ceil(8), h.div_ceil(8), 1);
    }

    let same_res = uav_res.as_raw() == srv_res.as_raw();
    let uav_bar = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(uav_res.clone())),
            }),
        },
    };
    if same_res {
        let tr_srv = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(srv_res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
        };
        list.ResourceBarrier(&[uav_bar, tr_srv]);
    } else {
        let alias_bar = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(Some(uav_res.clone())),
                    pResourceAfter: std::mem::ManuallyDrop::new(Some(srv_res.clone())),
                }),
            },
        };
        let tr_srv = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(srv_res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COMMON,
                    StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
        };
        list.ResourceBarrier(&[uav_bar, alias_bar, tr_srv]);
    }

    list.SetPipelineState(&pso_r);
    list.Dispatch(1, 1, 1);

    let tr_out = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(out_gpu.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
            }),
        },
    };
    list.ResourceBarrier(&[tr_out]);
    list.CopyResource(&out_rb, &out_gpu);

    run_and_wait(dev, &q, &list);

    let mut ptr: *mut c_void = std::ptr::null_mut();
    out_rb.Map(0, None, Some(&mut ptr)).expect("map");
    let mut vals = [0.0f32; 8];
    std::ptr::copy_nonoverlapping(ptr as *const f32, vals.as_mut_ptr(), 8);
    out_rb.Unmap(0, None);
    eprintln!("PROBE [{label}]: texel0={:?}, mid={:?}", &vals[0..4], &vals[4..8]);
    vals
}

fn assert_rgb9e5_expected(label: &str, vals: [f32; 8]) {
    let expected = [1.0f32, 0.5, 0.25, 1.0, 1.0, 0.5, 0.25, 1.0];
    for i in 0..8 {
        assert!(
            (vals[i] - expected[i]).abs() < 1e-4,
            "{label}: lane {i} expected {}, got {} (full={vals:?})",
            expected[i],
            vals[i]
        );
    }
}

#[test]
fn gpu_probe_rgb9e5_aliasing_r32_uint_store_and_srgb_typeless() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if runner::adapter().is_err() || dxc::location().is_err() {
        runner::skip_test("no GPU or DXC");
        return;
    }
    let dev = runner::device().expect("device");
    unsafe {
        // 0. Check D3D12_OPTIONS12::RelaxedFormatCastingSupported
        let mut opt12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        let opt12_ok = dev
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                &mut opt12 as *mut _ as *mut c_void,
                std::mem::size_of_val(&opt12) as u32,
            )
            .is_ok();
        eprintln!(
            "PROBE [OPTIONS12]: ok={opt12_ok} RelaxedFormatCastingSupported={}",
            opt12.RelaxedFormatCastingSupported.as_bool()
        );

        // 1. Direct DXIL IMAGE_STORE dmask:0xf into R32_UINT (2D & 3D), R8_UINT (2D), R8_UNORM (2D)
        let enc = |n: &str, e: &str, f: &[(&str, u64)]| rdna2::encode(n, e, f, None).unwrap();
        let enc_lit = |n: &str, e: &str, f: &[(&str, u64)], lit: u32| rdna2::encode(n, e, f, Some(lit)).unwrap();
        let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 12, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
        let kopts = kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let wave32 = runner::wave32_supported() == Ok(true);
        if !wave32 {
            runner::skip_test("no wave32 GPU");
        }
        for (tag, dim_code, tex_dim, fmt, gfx_fmt, bpp, val) in [
            ("R32_UINT_2D", 1u64, runner::TexDim::D2, DXGI_FORMAT_R32_UINT, 20u32, 4u32, PACKED_RGB9E5_1_05_025),
            ("R32_UINT_3D", 2u64, runner::TexDim::D3, DXGI_FORMAT_R32_UINT, 20u32, 4u32, PACKED_RGB9E5_1_05_025),
            ("R8_UINT_2D", 1u64, runner::TexDim::D2, DXGI_FORMAT_R8_UINT, 5u32, 1u32, 0xABu32),
            ("R8_UNORM_2D", 1u64, runner::TexDim::D2, DXGI_FORMAT_R8_UNORM, 1u32, 1u32, 0x3F00_0000u32),
        ] {
            let mut code = Vec::new();
            code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)]));
            code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)])); // x=0
            code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)])); // y=0
            code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)])); // z=0
            code.extend(enc_lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], val));
            code.extend(enc_lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 255)], val));
            code.extend(enc_lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 255)], val));
            code.extend(enc_lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 255)], val));
            code.extend(enc("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 1), ("DMASK", 0xF), ("DIM", dim_code), ("UNORM", 1)]));
            code.extend(enc("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]));
            code.extend(enc("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 1), ("DMASK", 0x1), ("DIM", dim_code), ("UNORM", 1)]));
            code.extend(enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 10), ("SADDR", 0x7D), ("OFFSET", 0)]));
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
            let k = kernel::translate_compute(&code, kopts, &cs).expect(tag);
            validate::validate(&k.dxil).expect(tag);
            if wave32 {
                let mut sgprs = vec![0u32; 12];
                let ity = if dim_code == 2 { ImageType::D3 } else { ImageType::D2 };
                sgprs[4..12].copy_from_slice(&ucl_image_for_uav_view(0, gfx_fmt, ity, 4, 4, if dim_code == 2 { 4 } else { 1 }, 1));
                let depth = if dim_code == 2 { 4 } else { 1 };
                let tex = [runner::TestTexture {
                    dim: tex_dim,
                    format: fmt,
                    width: 4,
                    height: 4,
                    depth,
                    texel_bytes: bpp,
                    data: vec![0u8; (4 * 4 * depth * bpp) as usize],
                    uav: true,
                }];
                let out = runner::dispatch_with_textures(&k.dxil, [1, 1, 1], &sgprs, &[0u32; 4], &tex).expect(tag);
                eprintln!("PROBE [DXIL IMAGE_STORE dmask:0xf {tag}]: wrote={val:#x} readback={:#x}", out[0]);
                if tag == "R8_UNORM_2D" {
                    // 0.5f quantized to UNORM8 = 128/255 ≈ 0.5019608 (0x3f008081) or 127/255 ≈ 0.4980392 (0x3efefeff)
                    let f = f32::from_bits(out[0]);
                    assert!((f - 0.5).abs() < 0.01, "{tag}: expected ~0.5, got {f} ({:#x})", out[0]);
                } else {
                    assert_eq!(out[0], val, "{tag}: IMAGE_STORE dmask:0xf must write bit-exact value");
                }
            }
        }

        // 2a. Reserved 2D 32x32 R32_UINT (UAV) <-> R9G9B9E5_SHAREDEXP (SRV) on same 64 KiB pool tile
        let map_pair = |is_3d: bool, w: u64, h: u32, d: u16| -> (ID3D12Heap, ID3D12Resource, ID3D12Resource) {
            let dim = if is_3d { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D };
            let desc_uav = D3D12_RESOURCE_DESC {
                Dimension: dim,
                Width: w,
                Height: h,
                DepthOrArraySize: d,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let desc_srv = D3D12_RESOURCE_DESC {
                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..desc_uav
            };
            let mut r_uav: Option<ID3D12Resource> = None;
            let mut r_srv: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc_uav, D3D12_RESOURCE_STATE_COMMON, None, &mut r_uav).expect("reserved uav");
            dev.CreateReservedResource(&desc_srv, D3D12_RESOURCE_STATE_COMMON, None, &mut r_srv).expect("reserved srv");
            let (r_uav, r_srv) = (r_uav.unwrap(), r_srv.unwrap());
            let (mut n_uav, mut n_srv) = (0u32, 0u32);
            dev.GetResourceTiling(&r_uav, Some(&mut n_uav), None, None, None, 0, std::ptr::null_mut());
            dev.GetResourceTiling(&r_srv, Some(&mut n_srv), None, None, None, 0, std::ptr::null_mut());
            eprintln!("PROBE [TILING {}x{}x{}]: r32_uav={n_uav} tiles, rgb9e5_srv={n_srv} tiles", w, h, d);
            let tiles = n_uav.max(n_srv);
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: tiles as u64 * 65536,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 65536,
                    Flags: D3D12_HEAP_FLAG_NONE,
                },
                &mut heap,
            )
            .expect("tile heap");
            let heap = heap.unwrap();
            let q: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .expect("q");
            let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            let off = 0u32;
            for (r, nt) in [(&r_uav, n_uav), (&r_srv, n_srv)] {
                let reg = D3D12_TILE_REGION_SIZE { NumTiles: nt, UseBox: false.into(), ..Default::default() };
                q.UpdateTileMappings(r, 1, Some(&coord), Some(&reg), &heap, 1, Some(&flag), Some(&off), Some(&nt), D3D12_TILE_MAPPING_FLAG_NONE);
            }
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let ev = CreateEventA(None, false, false, None).expect("ev");
            q.Signal(&fence, 1).expect("sig");
            fence.SetEventOnCompletion(1, ev).expect("evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            (heap, r_uav, r_srv)
        };
        let (_h2, u2, s2) = map_pair(false, 32, 32, 1);
        assert_rgb9e5_expected("RESERVED_2D_32x32", probe_alias_pair(&dev, "RESERVED_2D_32x32", false, 32, 32, 1, &u2, &s2, false));
        let (_h3, u3, s3) = map_pair(true, 40, 23, 64);
        assert_rgb9e5_expected("RESERVED_3D_40x23x64", probe_alias_pair(&dev, "RESERVED_3D_40x23x64", true, 40, 23, 64, &u3, &s3, false));

        // 2b. Arena Placed 2D 640x360 R32_UINT (UAV) <-> R9G9B9E5_SHAREDEXP (SRV) on same ID3D12Heap offset 0
        let desc_p_uav = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 640,
            Height: 360,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let desc_p_srv = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..desc_p_uav
        };
        let ai_uav = dev.GetResourceAllocationInfo(0, &[desc_p_uav]);
        let ai_srv = dev.GetResourceAllocationInfo(0, &[desc_p_srv]);
        eprintln!(
            "PROBE [ARENA 640x360]: uav_size={} align={}, srv_size={} align={}",
            ai_uav.SizeInBytes, ai_uav.Alignment, ai_srv.SizeInBytes, ai_srv.Alignment
        );
        let mut aheap: Option<ID3D12Heap> = None;
        dev.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: ai_uav.SizeInBytes.max(ai_srv.SizeInBytes),
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: ai_uav.Alignment.max(ai_srv.Alignment),
                Flags: D3D12_HEAP_FLAG_NONE,
            },
            &mut aheap,
        )
        .expect("arena heap");
        let aheap = aheap.unwrap();
        let mut p_uav: Option<ID3D12Resource> = None;
        let mut p_srv: Option<ID3D12Resource> = None;
        dev.CreatePlacedResource(&aheap, 0, &desc_p_uav, D3D12_RESOURCE_STATE_COMMON, None, &mut p_uav).expect("placed uav");
        dev.CreatePlacedResource(&aheap, 0, &desc_p_srv, D3D12_RESOURCE_STATE_COMMON, None, &mut p_srv).expect("placed srv");
        assert_rgb9e5_expected(
            "ARENA_PLACED_2D_640x360",
            probe_alias_pair(&dev, "ARENA_PLACED_2D_640x360", false, 640, 360, 1, &p_uav.unwrap(), &p_srv.unwrap(), false),
        );

        // 2c. ID3D12Device10 castable formats [R32_UINT, R9G9B9E5_SHAREDEXP] on ONE resource (2D 32x32 & 3D 40x23x64)
        if let Ok(dev10) = dev.cast::<ID3D12Device10>() {
            let castable = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
            for (tag, is_3d, w, h, d) in [
                ("CASTABLE_COMMITTED_2D_32x32", false, 32u64, 32u32, 1u16),
                ("CASTABLE_COMMITTED_3D_40x23x64", true, 40u64, 23u32, 64u16),
            ] {
                let d1 = D3D12_RESOURCE_DESC1 {
                    Dimension: if is_3d { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
                    Width: w,
                    Height: h,
                    DepthOrArraySize: d,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                let mut res: Option<ID3D12Resource> = None;
                let hr = dev10.CreateCommittedResource3(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &d1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    None,
                    None,
                    Some(&castable),
                    &mut res,
                );
                match hr {
                    Ok(()) => {
                        let r = res.unwrap();
                        assert_rgb9e5_expected(tag, probe_alias_pair(&dev, tag, is_3d, w, h, d, &r, &r, false));
                    }
                    Err(e) => eprintln!("PROBE [{tag}]: CreateCommittedResource3 FAILED: {e}"),
                }
            }
            // Also test CreateReservedResource2 with castable formats!
            for (tag, is_3d, w, h, d) in [
                ("CASTABLE_RESERVED_2D_32x32", false, 32u64, 32u32, 1u16),
                ("CASTABLE_RESERVED_3D_40x23x64", true, 40u64, 23u32, 64u16),
            ] {
                let d0 = D3D12_RESOURCE_DESC {
                    Dimension: if is_3d { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D },
                    Width: w,
                    Height: h,
                    DepthOrArraySize: d,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                let mut res: Option<ID3D12Resource> = None;
                let hr = dev10.CreateReservedResource2(
                    &d0,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    None,
                    None,
                    Some(&castable),
                    &mut res,
                );
                match hr {
                    Ok(()) => {
                        let r = res.unwrap();
                        let mut nt = 0u32;
                        dev.GetResourceTiling(&r, Some(&mut nt), None, None, None, 0, std::ptr::null_mut());
                        let mut heap: Option<ID3D12Heap> = None;
                        dev.CreateHeap(
                            &D3D12_HEAP_DESC {
                                SizeInBytes: nt as u64 * 65536,
                                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                                Alignment: 65536,
                                Flags: D3D12_HEAP_FLAG_NONE,
                            },
                            &mut heap,
                        )
                        .expect("heap");
                        let heap = heap.unwrap();
                        let q: ID3D12CommandQueue = dev
                            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                            .expect("q");
                        let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                        let reg = D3D12_TILE_REGION_SIZE { NumTiles: nt, UseBox: false.into(), ..Default::default() };
                        let flag = D3D12_TILE_RANGE_FLAG_NONE;
                        let off = 0u32;
                        q.UpdateTileMappings(&r, 1, Some(&coord), Some(&reg), &heap, 1, Some(&flag), Some(&off), Some(&nt), D3D12_TILE_MAPPING_FLAG_NONE);
                        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                        let ev = CreateEventA(None, false, false, None).expect("ev");
                        q.Signal(&fence, 1).expect("sig");
                        fence.SetEventOnCompletion(1, ev).expect("evc");
                        WaitForSingleObject(ev, INFINITE);
                        let _ = windows::Win32::Foundation::CloseHandle(ev);
                        assert_rgb9e5_expected(tag, probe_alias_pair(&dev, tag, is_3d, w, h, d, &r, &r, false));
                    }
                    Err(e) => eprintln!("PROBE [{tag}]: CreateReservedResource2 FAILED: {e}"),
                }
            }
        } else {
            eprintln!("PROBE [DEVICE10]: ID3D12Device10 QueryInterface FAILED");
        }

        // 3. R8G8B8A8_TYPELESS (27) with ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS -> RTV(29) + SRV(29) + UAV(28)
        let desc_srgb = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1280,
            Height: 720,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let cv = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
        };
        let mut srgb_res: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &desc_srgb,
            D3D12_RESOURCE_STATE_COMMON,
            Some(&cv),
            &mut srgb_res,
        )
        .expect("srgb typeless RT+UAV");
        let srgb_res = srgb_res.unwrap();
        let rtv_h: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        let srv_uav_h: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        let rtv_d = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
        let srv_d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        let uav_d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() };
        dev.CreateRenderTargetView(&srgb_res, Some(&rtv_d), rtv_h.GetCPUDescriptorHandleForHeapStart());
        let st = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let b0 = srv_uav_h.GetCPUDescriptorHandleForHeapStart();
        dev.CreateShaderResourceView(&srgb_res, Some(&srv_d), b0);
        dev.CreateUnorderedAccessView(&srgb_res, None, Some(&uav_d), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: b0.ptr + st });
        assert!(
            dev.GetDeviceRemovedReason().is_ok(),
            "R8G8B8A8_TYPELESS RT+UAV with RTV(29)+SRV(29)+UAV(28) must not remove device"
        );
    }
}

/// Production-path GPU regression test for BUG #1A (forward, reverse-lazy, and reverse-deferred
/// aliasing on `vram::Pages`) and BUG #1B (misaligned `vram::place` -> `vram::place_in_existing_arena`
/// sharing one `ID3D12Heap`), plus BUG #2 (promoted `R8G8B8A8_UNORM_SRGB + UAV` -> `TYPELESS`
/// keeping NULL/UNKNOWN RTV & SRV as sRGB and NULL/explicit UAV as linear).
#[test]
fn gpu_vram_rgb9e5_aliasing_and_promoted_srgb_uav_end_to_end() {
    if runner::adapter().is_err() || dxc::location().is_err() {
        runner::skip_test("no GPU or DXC");
        return;
    }
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Create a fresh adoptable device on the same high-performance adapter `runner` uses
    // (avoiding `D3D12CreateDevice(None)` opening an Optimus iGPU instead of the RTX GPU).
    let runner_luid = unsafe { runner::device().expect("runner device").GetAdapterLuid() };
    let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory4 =
        unsafe { windows::Win32::Graphics::Dxgi::CreateDXGIFactory1() }.expect("dxgi factory");
    let adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter =
        unsafe { factory.EnumAdapterByLuid(runner_luid) }.expect("enum adapter by luid");
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        return;
    }
    let dev = dev.unwrap();
    if !tier2(&dev) {
        return;
    }
    unsafe {
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
    }

    let prev_lazy = LEVEL_PAGES_FOR_TEST.swap(true, std::sync::atomic::Ordering::SeqCst);
    let prev_deferred = DEFERRED_LAZY_FOR_TEST.swap(true, std::sync::atomic::Ordering::SeqCst);
    struct RestoreFlags(bool, bool);
    impl Drop for RestoreFlags {
        fn drop(&mut self) {
            LEVEL_PAGES_FOR_TEST.store(self.0, std::sync::atomic::Ordering::SeqCst);
            DEFERRED_LAZY_FOR_TEST.store(self.1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let _restore = RestoreFlags(prev_lazy, prev_deferred);

    let dev_raw = dev.as_raw();
    let iid = &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID;
    let desc_uav_32 = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 32,
        Height: 32,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let desc_srv_32 = D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..desc_uav_32
    };

    unsafe {
        let sync_pages = |dev: &ID3D12Device| {
            let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, true);
            before_execute(&q);
            let fence: ID3D12Fence = super::super::super::title_textures::own_work(|| dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)).expect("sync fence");
            let ev = CreateEventA(None, false, false, None).expect("sync ev");
            q.Signal(&fence, 1).expect("sync sig");
            fence.SetEventOnCompletion(1, ev).expect("sync evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
        };

        // --- Scenario 1 (BUG #1A forward): R32_UINT UAV placed first, R9G9B9E5 SRV placed second
        //     with LEVEL_PAGES=1 & DEFERRED_LAZY=1 -> SRV must bind eagerly onto shared Pages.
        {
            let va = 0x7100_0000usize;
            let (mut raw_uav, mut raw_srv) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_u = place(dev_raw, va, &desc_uav_32, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(65536), iid, &mut raw_uav)
                .expect("forward UAV place");
            assert!(hr_u >= 0 && !raw_uav.is_null());
            let uav = ID3D12Resource::from_raw(raw_uav);

            let hr_s = place_pages_with_reason(dev_raw, va, &desc_srv_32, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(65536), iid, &mut raw_srv)
                .expect("forward SRV place_pages");
            assert!(hr_s >= 0 && !raw_srv.is_null());
            let srv = ID3D12Resource::from_raw(raw_srv);
            let skey = srv.as_raw() as usize;
            assert!(!is_deferred(skey), "forward aliasing SRV must not stay deferred");
            assert!(!has_lazy_levels(skey), "forward aliasing SRV must bind eagerly, not lazy");
            assert_eq!(
                tile_mappings_for(dev_raw as usize, uav.as_raw() as usize),
                tile_mappings_for(dev_raw as usize, skey),
                "forward aliasing SRV must share exact pool tile with GPU UAV"
            );
            sync_pages(&dev);
            assert_rgb9e5_expected("VRAM_FORWARD_32x32", probe_alias_pair(&dev, "VRAM_FORWARD_32x32", false, 32, 32, 1, &uav, &srv, true));
            forget_castable_primary(uav.as_raw() as usize);
            let _ = forget_for_recycle(skey, false);
            let _ = forget_for_recycle(uav.as_raw() as usize, false);
            super::super::super::placements::gone(skey);
            super::super::super::placements::gone(uav.as_raw() as usize);
        }

        // --- Scenario 2 (BUG #1A reverse lazy): R9G9B9E5 SRV placed FIRST (lazy, 0 mapped tiles),
        //     then R32_UINT UAV placed on the same VA -> SRV must eagerly bind all tiles onto shared Pages.
        {
            DEFERRED_LAZY_FOR_TEST.store(false, std::sync::atomic::Ordering::SeqCst);
            let va = 0x7110_0000usize;
            let (mut raw_srv, mut raw_uav) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_s = place_pages_with_reason(dev_raw, va, &desc_srv_32, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(65536), iid, &mut raw_srv)
                .expect("reverse-lazy SRV place_pages");
            assert!(hr_s >= 0 && !raw_srv.is_null());
            let srv = ID3D12Resource::from_raw(raw_srv);
            let skey = srv.as_raw() as usize;
            assert!(has_lazy_levels(skey), "unaliased SRV starts lazy");
            assert_eq!(mapped_level_tiles(skey), Some(0), "unaliased lazy SRV starts with 0 mapped tiles");

            let hr_u = place(dev_raw, va, &desc_uav_32, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(65536), iid, &mut raw_uav)
                .expect("reverse-lazy UAV place");
            assert!(hr_u >= 0 && !raw_uav.is_null());
            let uav = ID3D12Resource::from_raw(raw_uav);
            assert!(
                mapped_level_tiles(skey).unwrap_or(0) >= 1,
                "GPU target placement must eagerly bind overlapping lazy SRV tiles"
            );
            sync_pages(&dev);
            assert_rgb9e5_expected("VRAM_REVERSE_LAZY_32x32", probe_alias_pair(&dev, "VRAM_REVERSE_LAZY_32x32", false, 32, 32, 1, &uav, &srv, true));
            forget_castable_primary(uav.as_raw() as usize);
            let _ = forget_for_recycle(skey, false);
            let _ = forget_for_recycle(uav.as_raw() as usize, false);
            super::super::super::placements::gone(skey);
            super::super::super::placements::gone(uav.as_raw() as usize);
        }

        // --- Scenario 3 (BUG #1A reverse deferred): R9G9B9E5 SRV placed FIRST (deferred placeholder),
        //     then R32_UINT UAV placed on same VA -> deferred SRV must materialize as reserved on shared Pages.
        {
            DEFERRED_LAZY_FOR_TEST.store(true, std::sync::atomic::Ordering::SeqCst);
            let va = 0x7120_0000usize;
            let (mut raw_srv, mut raw_uav) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_s = place_pages_with_reason(dev_raw, va, &desc_srv_32, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(65536), iid, &mut raw_srv)
                .expect("reverse-deferred SRV place_pages");
            assert!(hr_s >= 0 && !raw_srv.is_null());
            let srv_placeholder = ID3D12Resource::from_raw(raw_srv);
            let pkey = srv_placeholder.as_raw() as usize;
            assert!(is_deferred(pkey), "unaliased SRV starts deferred");
            assert!(materialized_resource(pkey).is_none());

            let hr_u = place(dev_raw, va, &desc_uav_32, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(65536), iid, &mut raw_uav)
                .expect("reverse-deferred UAV place");
            assert!(hr_u >= 0 && !raw_uav.is_null());
            let uav = ID3D12Resource::from_raw(raw_uav);
            let real_srv = materialized_resource(pkey).expect("GPU target placement must materialize overlapping deferred SRV");
            if relaxed_format_casting_supported(&dev) {
                assert_eq!(real_srv.as_raw(), uav.as_raw(), "castable reverse-deferred SRV must attach directly onto the single primary");
            } else {
                assert_eq!(materialized_is_reserved(pkey), Some(true), "aliasing deferred SRV must materialize onto shared Pages");
            }
            sync_pages(&dev);
            assert_rgb9e5_expected("VRAM_REVERSE_DEFERRED_32x32", probe_alias_pair(&dev, "VRAM_REVERSE_DEFERRED_32x32", false, 32, 32, 1, &uav, &real_srv, true));
            let _ = forget_deferred(pkey);
            forget_castable_primary(uav.as_raw() as usize);
            let _ = forget_for_recycle(uav.as_raw() as usize, false);
            super::super::super::placements::gone(pkey);
            super::super::super::placements::gone(uav.as_raw() as usize);
        }

        // --- Scenario 4 (BUG #1B misaligned VRAM reclaim + castable alias):
        //     Misaligned 640x360 R32_UINT UAV stays out of arenas (`place` returns `None`,
        //     preventing arena bloat), goes through `CreatePlacedResourceX` -> `CreateCommittedResource3`,
        //     and the same-VA R9G9B9E5 SRV attaches as a 0-VRAM castable alias with 0/230400 mismatches.
        {
            let va = 0x7130_7400usize;
            let desc_uav_640 = D3D12_RESOURCE_DESC { Width: 640, Height: 360, ..desc_uav_32 };
            let mut raw_probe = std::ptr::null_mut();
            assert!(
                place(dev_raw, va, &desc_uav_640, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), Some(921_600), iid, &mut raw_probe).is_none(),
                "misaligned GPU-owned UAV must not bloat arenas"
            );
            let mut x_uav = [0u8; 0x38];
            x_uav[0..4].copy_from_slice(&(D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32).to_le_bytes());
            x_uav[0x10..0x18].copy_from_slice(&640u64.to_le_bytes());
            x_uav[0x18..0x1C].copy_from_slice(&360u32.to_le_bytes());
            x_uav[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
            x_uav[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
            x_uav[0x20..0x24].copy_from_slice(&(DXGI_FORMAT_R32_UINT.0 as u32).to_le_bytes());
            x_uav[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            x_uav[0x30..0x34].copy_from_slice(&(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32).to_le_bytes());
            let mut x_srv = x_uav;
            x_srv[0x20..0x24].copy_from_slice(&(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32).to_le_bytes());
            x_srv[0x30..0x34].copy_from_slice(&0u32.to_le_bytes());
            let (mut raw_uav, mut raw_srv) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_u = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_uav.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_uav,
            );
            assert!(hr_u >= 0 && !raw_uav.is_null());
            let uav = ID3D12Resource::from_raw(raw_uav);
            let hr_s = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_srv.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_srv,
            );
            assert!(hr_s >= 0 && !raw_srv.is_null());
            let srv = ID3D12Resource::from_raw(raw_srv);
            let skey = srv.as_raw() as usize;
            assert_eq!(srv.GetDesc().Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, "alias GetDesc must report R9G9B9E5");
            assert_eq!(srv.GetDesc().Width, 640);
            assert_eq!(srv.GetDesc().Height, 360);
            let real_srv = materialized_resource(skey).expect("castable alias must resolve to primary");
            assert_eq!(real_srv.as_raw(), uav.as_raw(), "misaligned castable alias must share exact single primary");
            let (mismatches, _) = probe_alias_pair_gradient(&dev, "VRAM_CASTABLE_MISALIGNED_640x360", false, 640, 360, 1, &uav, &real_srv);
            assert_eq!(mismatches, 0, "misaligned castable alias must have 0 per-pixel mismatches");
            let _ = forget_deferred(skey);
            forget_castable_primary(uav.as_raw() as usize);
        }

        // --- Scenario 5 (BUG #2 promoted sRGB + UAV): R8G8B8A8_UNORM_SRGB (29) + RT | UAV promotes
        //     to R8G8B8A8_TYPELESS (27) keeping UAV; NULL RTV/SRV/UAV descriptors on the adopted
        //     device resolve to concrete sRGB (29) / linear (28) without device removal.
        {
            let mut console_x = [0u8; 0x38];
            console_x[0..4].copy_from_slice(&(D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32).to_le_bytes());
            console_x[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
            console_x[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
            console_x[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
            console_x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
            console_x[0x20..0x24].copy_from_slice(&29u32.to_le_bytes()); // R8G8B8A8_UNORM_SRGB
            console_x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            console_x[0x30..0x34].copy_from_slice(&0x5u32.to_le_bytes()); // ALLOW_RT | ALLOW_UAV
            let pc_d = super::super::super::device_x::pc_resource_desc_for_device(dev_raw, &console_x);
            let pc_desc: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(pc_d.as_ptr() as *const _);
            assert_eq!(pc_desc.Format, DXGI_FORMAT_R8G8B8A8_TYPELESS);
            assert_eq!(pc_desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0);
            let cv = D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            };
            let mut srgb_res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &pc_desc,
                D3D12_RESOURCE_STATE_COMMON,
                Some(&cv),
                &mut srgb_res,
            )
            .expect("promoted sRGB+UAV committed resource");
            let srgb_res = srgb_res.unwrap();
            let raw_key = srgb_res.as_raw() as usize;
            super::super::super::device_x::note_promoted_srgb_from_descs(raw_key, &console_x, &pc_d);
            assert_eq!(super::super::super::device_x::promoted_srgb_format(raw_key), Some(29));

            let rtv_h: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .unwrap();
            let view_h = raw_create_heap(
                &dev,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                },
                true,
            );
            let rtv_inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let rtv0 = rtv_h.GetCPUDescriptorHandleForHeapStart();
            // NULL desc and UNKNOWN-format desc on adopted device must synthesize concrete sRGB (29)
            dev.CreateRenderTargetView(&srgb_res, None, rtv0);
            let unk_rtv = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_UNKNOWN, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
            dev.CreateRenderTargetView(&srgb_res, Some(&unk_rtv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv0.ptr + rtv_inc });
            assert!(dev.GetDeviceRemovedReason().is_ok(), "promoted sRGB+UAV RTVs must succeed on real GPU");

            let inc = raw_desc_stride(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, true);
            let b0 = view_h.GetCPUDescriptorHandleForHeapStart();
            // Console device slots 18/19 (`dev_create_srv_x`, `dev_create_uav_checked_x`):
            // NULL and UNKNOWN-format SRVs synthesize concrete sRGB (29); NULL and explicit UNORM (28)
            // UAVs resolve to linear R8G8B8A8_UNORM (28) without removing the device.
            super::super::super::real::dev_create_srv_x(dev_raw, srgb_res.as_raw(), std::ptr::null(), b0.ptr as u64);
            let unk_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            };
            super::super::super::real::dev_create_srv_x(dev_raw, srgb_res.as_raw(), &unk_srv, (b0.ptr + inc) as u64);
            assert!(dev.GetDeviceRemovedReason().is_ok(), "promoted sRGB+UAV SRVs must succeed on real GPU");

            super::super::super::real::dev_create_uav_checked_x(dev_raw, srgb_res.as_raw(), std::ptr::null_mut(), std::ptr::null(), (b0.ptr + 2 * inc) as u64);
            let uav_28 = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, ..Default::default() };
            super::super::super::real::dev_create_uav_checked_x(dev_raw, srgb_res.as_raw(), std::ptr::null_mut(), &uav_28, (b0.ptr + 3 * inc) as u64);
            assert!(dev.GetDeviceRemovedReason().is_ok(), "promoted sRGB+UAV UAVs must succeed on real GPU");
            super::super::super::device_x::forget_promoted_srgb(raw_key);
            assert_eq!(super::super::super::device_x::promoted_srgb_format(raw_key), None);
        }
    }
}

/// Per-pixel `(x, y, z)` coordinate-gradient probe verifying that EVERY texel written via
/// `R32_UINT` UAV reads back at the EXACT same `(x, y, z)` via `R9G9B9E5_SHAREDEXP` SRV
/// (catching NVIDIA block-linear GOB swizzle or compression mismatches that constant fills hide).
unsafe fn probe_alias_pair_gradient(
    dev: &ID3D12Device,
    label: &str,
    is_3d: bool,
    w: u64,
    h: u32,
    d: u16,
    uav_res: &ID3D12Resource,
    srv_res: &ID3D12Resource,
) -> (u32, Vec<(u32, u32, u32, u32, u32, u32)>) {
    let rs = make_root_sig_2_table(dev, false);
    let hlsl_write = if is_3d {
        format!(
            "RWTexture3D<uint> dst : register(u0);
             [numthreads(4,4,4)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {w} && id.y < {h} && id.z < {d}) {{
                     uint r = (id.x & 255u) + 1u;
                     uint g = (id.y & 255u) + 1u;
                     uint b = ((id.z & 63u) * 4u) + ((id.x >> 8) & 3u) + 1u;
                     dst[id] = (16u << 27) | (b << 18) | (g << 9) | r;
                 }}
             }}"
        )
    } else {
        format!(
            "RWTexture2D<uint> dst : register(u0);
             [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {w} && id.y < {h}) {{
                     uint r = (id.x & 255u) + 1u;
                     uint g = (id.y & 255u) + 1u;
                     uint b = ((id.x >> 8) & 15u) + (((id.y >> 8) & 15u) << 4) + 1u;
                     dst[id.xy] = (16u << 27) | (b << 18) | (g << 9) | r;
                 }}
             }}"
        )
    };
    // outbuf[0] = mismatch count; outbuf[1 + slot*6 .. +6] = (x, y, z, got_r, got_g, got_b)
    let hlsl_read = if is_3d {
        format!(
            "Texture3D<float4> src : register(t0);
             RWStructuredBuffer<uint> outbuf : register(u1);
             [numthreads(4,4,4)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {w} && id.y < {h} && id.z < {d}) {{
                     float4 v = src.Load(int4(id.x, id.y, id.z, 0));
                     uint gr = (uint)round(v.x * 256.0f);
                     uint gg = (uint)round(v.y * 256.0f);
                     uint gb = (uint)round(v.z * 256.0f);
                     uint er = (id.x & 255u) + 1u;
                     uint eg = (id.y & 255u) + 1u;
                     uint eb = ((id.z & 63u) * 4u) + ((id.x >> 8) & 3u) + 1u;
                     if (gr != er || gg != eg || gb != eb) {{
                         uint idx;
                         InterlockedAdd(outbuf[0], 1u, idx);
                         if (idx < 8u) {{
                             uint base = 1u + idx * 6u;
                             outbuf[base + 0] = id.x; outbuf[base + 1] = id.y; outbuf[base + 2] = id.z;
                             outbuf[base + 3] = gr;   outbuf[base + 4] = gg;   outbuf[base + 5] = gb;
                         }}
                     }}
                 }}
             }}"
        )
    } else {
        format!(
            "Texture2D<float4> src : register(t0);
             RWStructuredBuffer<uint> outbuf : register(u1);
             [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {w} && id.y < {h}) {{
                     float4 v = src.Load(int3(id.x, id.y, 0));
                     uint gr = (uint)round(v.x * 256.0f);
                     uint gg = (uint)round(v.y * 256.0f);
                     uint gb = (uint)round(v.z * 256.0f);
                     uint er = (id.x & 255u) + 1u;
                     uint eg = (id.y & 255u) + 1u;
                     uint eb = ((id.x >> 8) & 15u) + (((id.y >> 8) & 15u) << 4) + 1u;
                     if (gr != er || gg != eg || gb != eb) {{
                         uint idx;
                         InterlockedAdd(outbuf[0], 1u, idx);
                         if (idx < 8u) {{
                             uint base = 1u + idx * 6u;
                             outbuf[base + 0] = id.x; outbuf[base + 1] = id.y; outbuf[base + 2] = 0u;
                             outbuf[base + 3] = gr;   outbuf[base + 4] = gg;   outbuf[base + 5] = gb;
                         }}
                     }}
                 }}
             }}"
        )
    };
    let dxil_w = dxc::compile(&hlsl_write, "main", "cs_6_0", &[]).expect("compile grad write");
    let dxil_r = dxc::compile(&hlsl_read, "main", "cs_6_0", &[]).expect("compile grad read");
    let pso_w = make_pso(dev, &rs, &dxil_w, false);
    let pso_r = make_pso(dev, &rs, &dxil_r, false);

    let out_words = 1 + 8 * 6;
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (out_words * 4) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let out_gpu = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        &buf_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );
    let up_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..buf_desc };
    let zero_up = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        &up_desc,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        false,
    );
    let mut zptr: *mut c_void = std::ptr::null_mut();
    zero_up.Map(0, None, Some(&mut zptr)).expect("map zero");
    std::ptr::write_bytes(zptr as *mut u8, 0, out_words * 4);
    zero_up.Unmap(0, None);

    let out_rb = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        &up_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );

    let heap = raw_create_heap(
        dev,
        &D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        },
        false,
    );
    let step = raw_desc_stride(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, false);
    let h0 = heap.GetCPUDescriptorHandleForHeapStart();
    let h1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0.ptr + step };
    let h2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0.ptr + 2 * step };

    let mut uav0 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: if is_3d { D3D12_UAV_DIMENSION_TEXTURE3D } else { D3D12_UAV_DIMENSION_TEXTURE2D },
        ..Default::default()
    };
    if is_3d {
        uav0.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: d as u32 };
    }
    raw_create_uav(dev, uav_res, &uav0, h0, false);

    let mut uav1 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    uav1.Anonymous.Buffer = D3D12_BUFFER_UAV { FirstElement: 0, NumElements: out_words as u32, StructureByteStride: 4, ..Default::default() };
    raw_create_uav(dev, &out_gpu, &uav1, h1, false);

    let mut srv0 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: if is_3d { D3D12_SRV_DIMENSION_TEXTURE3D } else { D3D12_SRV_DIMENSION_TEXTURE2D },
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    if is_3d {
        srv0.Anonymous.Texture3D = D3D12_TEX3D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 };
    } else {
        srv0.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 };
    }
    raw_create_srv(dev, srv_res, &srv0, h2, false);

    let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, false);
    let alloc = raw_create_allocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let list = raw_create_list(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, false);

    list.CopyResource(&out_gpu, &zero_up);
    let tr_zero_uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(out_gpu.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            }),
        },
    };
    let tr_uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(uav_res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_COMMON,
                StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            }),
        },
    };
    list.ResourceBarrier(&[tr_zero_uav, tr_uav]);

    list.SetDescriptorHeaps(&[Some(heap.clone())]);
    list.SetComputeRootSignature(&rs);
    list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
    list.SetPipelineState(&pso_w);
    if is_3d {
        list.Dispatch((w as u32).div_ceil(4), h.div_ceil(4), (d as u32).div_ceil(4));
    } else {
        list.Dispatch((w as u32).div_ceil(8), h.div_ceil(8), 1);
    }

    let same_res = uav_res.as_raw() == srv_res.as_raw();
    let uav_bar = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(uav_res.clone())),
            }),
        },
    };
    if same_res {
        let tr_srv = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(srv_res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
        };
        list.ResourceBarrier(&[uav_bar, tr_srv]);
    } else {
        let alias_bar = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(Some(uav_res.clone())),
                    pResourceAfter: std::mem::ManuallyDrop::new(Some(srv_res.clone())),
                }),
            },
        };
        let tr_srv = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(srv_res.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COMMON,
                    StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
        };
        list.ResourceBarrier(&[uav_bar, alias_bar, tr_srv]);
    }

    list.SetPipelineState(&pso_r);
    if is_3d {
        list.Dispatch((w as u32).div_ceil(4), h.div_ceil(4), (d as u32).div_ceil(4));
    } else {
        list.Dispatch((w as u32).div_ceil(8), h.div_ceil(8), 1);
    }

    let tr_out = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(out_gpu.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
            }),
        },
    };
    list.ResourceBarrier(&[tr_out]);
    list.CopyResource(&out_rb, &out_gpu);
    run_and_wait(dev, &q, &list);

    let mut ptr: *mut c_void = std::ptr::null_mut();
    out_rb.Map(0, None, Some(&mut ptr)).expect("map out");
    let mut raw = vec![0u32; out_words];
    std::ptr::copy_nonoverlapping(ptr as *const u32, raw.as_mut_ptr(), out_words);
    out_rb.Unmap(0, None);
    let mismatches = raw[0];
    let mut samples = Vec::new();
    for i in 0..mismatches.min(8) as usize {
        let b = 1 + i * 6;
        samples.push((raw[b], raw[b + 1], raw[b + 2], raw[b + 3], raw[b + 4], raw[b + 5]));
    }
    eprintln!(
        "GRADIENT [{label}] ({w}x{h}x{d}): mismatches={mismatches}/{} samples={samples:?}",
        w * h as u64 * d as u64
    );
    (mismatches, samples)
}

#[test]
fn gpu_probe_rgb9e5_per_pixel_swizzle_layout() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if runner::adapter().is_err() || dxc::location().is_err() {
        runner::skip_test("no GPU or DXC");
        return;
    }
    let dev = runner::device().expect("device");
    unsafe {
        let make_placed = |w: u64, h: u32, extra_uav: D3D12_RESOURCE_FLAGS, extra_srv: D3D12_RESOURCE_FLAGS| -> (ID3D12Heap, ID3D12Resource, ID3D12Resource) {
            let desc_uav = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | extra_uav,
                ..Default::default()
            };
            let desc_srv = D3D12_RESOURCE_DESC {
                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                Flags: extra_srv,
                ..desc_uav
            };
            let ai_u = dev.GetResourceAllocationInfo(0, &[desc_uav]);
            let ai_s = dev.GetResourceAllocationInfo(0, &[desc_srv]);
            eprintln!("  alloc {w}x{h} (extra uav={:#x}, srv={:#x}): uav={}B align={}, srv={}B align={}", extra_uav.0, extra_srv.0, ai_u.SizeInBytes, ai_u.Alignment, ai_s.SizeInBytes, ai_s.Alignment);
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: ai_u.SizeInBytes.max(ai_s.SizeInBytes),
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: ai_u.Alignment.max(ai_s.Alignment),
                    Flags: D3D12_HEAP_FLAG_NONE,
                },
                &mut heap,
            ).expect("heap");
            let heap = heap.unwrap();
            let (mut r_u, mut r_s) = (None, None);
            dev.CreatePlacedResource(&heap, 0, &desc_uav, D3D12_RESOURCE_STATE_COMMON, None, &mut r_u).expect("placed uav");
            dev.CreatePlacedResource(&heap, 0, &desc_srv, D3D12_RESOURCE_STATE_COMMON, None, &mut r_s).expect("placed srv");
            (heap, r_u.unwrap(), r_s.unwrap())
        };

        // 1. Plain CreatePlacedResource 640x360 and 2048x512 (exact run13 behavior!)
        let (_h1, u1, s1) = make_placed(640, 360, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE);
        let (m_plain_640, _) = probe_alias_pair_gradient(&dev, "PLACED_PLAIN_640x360", false, 640, 360, 1, &u1, &s1);
        let (_h2, u2, s2) = make_placed(2048, 512, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE);
        let (m_plain_2048, _) = probe_alias_pair_gradient(&dev, "PLACED_PLAIN_2048x512", false, 2048, 512, 1, &u2, &s2);

        // 2. CreatePlacedResource with ALLOW_SIMULTANEOUS_ACCESS on both
        let (_h3, u3, s3) = make_placed(640, 360, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS);
        let (m_sim_640, _) = probe_alias_pair_gradient(&dev, "PLACED_SIMULTANEOUS_640x360", false, 640, 360, 1, &u3, &s3);

        // 3. CreateReservedResource (64KB_UNDEFINED_SWIZZLE) 640x360, 32x32, and 3D 40x23x64
        let make_reserved = |is_3d: bool, w: u64, h: u32, d: u16, extra: D3D12_RESOURCE_FLAGS| -> (ID3D12Heap, ID3D12Resource, ID3D12Resource) {
            let dim = if is_3d { D3D12_RESOURCE_DIMENSION_TEXTURE3D } else { D3D12_RESOURCE_DIMENSION_TEXTURE2D };
            let desc_uav = D3D12_RESOURCE_DESC {
                Dimension: dim,
                Width: w,
                Height: h,
                DepthOrArraySize: d,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | extra,
                ..Default::default()
            };
            let desc_srv = D3D12_RESOURCE_DESC {
                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                Flags: extra,
                ..desc_uav
            };
            let (mut r_u, mut r_s) = (None, None);
            dev.CreateReservedResource(&desc_uav, D3D12_RESOURCE_STATE_COMMON, None, &mut r_u).expect("res uav");
            dev.CreateReservedResource(&desc_srv, D3D12_RESOURCE_STATE_COMMON, None, &mut r_s).expect("res srv");
            let (r_u, r_s) = (r_u.unwrap(), r_s.unwrap());
            let (mut nu, mut ns) = (0u32, 0u32);
            dev.GetResourceTiling(&r_u, Some(&mut nu), None, None, None, 0, std::ptr::null_mut());
            dev.GetResourceTiling(&r_s, Some(&mut ns), None, None, None, 0, std::ptr::null_mut());
            let nt = nu.max(ns);
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: nt as u64 * 65536,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 65536,
                    Flags: D3D12_HEAP_FLAG_NONE,
                },
                &mut heap,
            ).expect("tile heap");
            let heap = heap.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("q");
            let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            let off = 0u32;
            for (r, cnt) in [(&r_u, nu), (&r_s, ns)] {
                let reg = D3D12_TILE_REGION_SIZE { NumTiles: cnt, UseBox: false.into(), ..Default::default() };
                q.UpdateTileMappings(r, 1, Some(&coord), Some(&reg), &heap, 1, Some(&flag), Some(&off), Some(&cnt), D3D12_TILE_MAPPING_FLAG_NONE);
            }
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let ev = CreateEventA(None, false, false, None).expect("ev");
            q.Signal(&fence, 1).expect("sig");
            fence.SetEventOnCompletion(1, ev).expect("evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            (heap, r_u, r_s)
        };
        let (_hr1, ur1, sr1) = make_reserved(false, 640, 360, 1, D3D12_RESOURCE_FLAG_NONE);
        let (m_res_640, _) = probe_alias_pair_gradient(&dev, "RESERVED_PLAIN_640x360", false, 640, 360, 1, &ur1, &sr1);
        let (_hr2, ur2, sr2) = make_reserved(false, 32, 32, 1, D3D12_RESOURCE_FLAG_NONE);
        let (m_res_32, _) = probe_alias_pair_gradient(&dev, "RESERVED_PLAIN_32x32", false, 32, 32, 1, &ur2, &sr2);
        let (_hr3, ur3, sr3) = make_reserved(true, 40, 23, 64, D3D12_RESOURCE_FLAG_NONE);
        let (m_res_3d, _) = probe_alias_pair_gradient(&dev, "RESERVED_PLAIN_3D_40x23x64", true, 40, 23, 64, &ur3, &sr3);

        // 4. ID3D12Device10::CreatePlacedResource2 with pCastableFormats = [R32_UINT, R9G9B9E5_SHAREDEXP]
        if let Ok(dev10) = dev.cast::<ID3D12Device10>() {
            let castable = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
            let d1_u = D3D12_RESOURCE_DESC1 {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 640,
                Height: 360,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let d1_s = D3D12_RESOURCE_DESC1 {
                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..d1_u
            };
            let ai = dev10.GetResourceAllocationInfo2(0, 1, &d1_u, None);
            let mut heap10: Option<ID3D12Heap> = None;
            dev.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: ai.SizeInBytes.max(1024 * 1024),
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: ai.Alignment.max(65536),
                    Flags: D3D12_HEAP_FLAG_NONE,
                },
                &mut heap10,
            ).expect("heap10");
            let heap10 = heap10.unwrap();
            let mut p2_u: Option<ID3D12Resource> = None;
            let mut p2_s: Option<ID3D12Resource> = None;
            let hru = dev10.CreatePlacedResource2(&heap10, 0, &d1_u, D3D12_BARRIER_LAYOUT_COMMON, None, Some(&castable), &mut p2_u);
            let hrs = dev10.CreatePlacedResource2(&heap10, 0, &d1_s, D3D12_BARRIER_LAYOUT_COMMON, None, Some(&castable), &mut p2_s);
            eprintln!("  CreatePlacedResource2 2D: uav={hru:?}, srv={hrs:?}");
            if let (Ok(()), Some(ru)) = (hru, p2_u) {
                let _ = probe_alias_pair_gradient(&dev, "PLACED2_SINGLE_CASTABLE_640x360", false, 640, 360, 1, &ru, &ru);
                if let (Ok(()), Some(rs)) = (hrs, p2_s) {
                    let _ = probe_alias_pair_gradient(&dev, "PLACED2_PAIR_CASTABLE_640x360", false, 640, 360, 1, &ru, &rs);
                }
            }

            // 5. 3D 40x23x64 and 128x128x8: Reserved plain tiling shapes, Placed plain, Placed2 castable, Reserved2 castable!
            for (tag, w, h, d) in [("3D_40x23x64", 40u64, 23u32, 64u16), ("3D_128x128x8", 128u64, 128u32, 8u16)] {
                let (_hr, ur, sr) = make_reserved(true, w, h, d, D3D12_RESOURCE_FLAG_NONE);
                let (mut nu, mut ns) = (0u32, 0u32);
                let (mut tsu, mut tss) = (D3D12_TILE_SHAPE::default(), D3D12_TILE_SHAPE::default());
                dev.GetResourceTiling(&ur, Some(&mut nu), None, Some(&mut tsu), None, 0, std::ptr::null_mut());
                dev.GetResourceTiling(&sr, Some(&mut ns), None, Some(&mut tss), None, 0, std::ptr::null_mut());
                eprintln!(
                    "  TILING [{tag}]: uav={nu} tiles shape={}x{}x{}, srv={ns} tiles shape={}x{}x{}",
                    tsu.WidthInTexels, tsu.HeightInTexels, tsu.DepthInTexels,
                    tss.WidthInTexels, tss.HeightInTexels, tss.DepthInTexels
                );
                let _ = probe_alias_pair_gradient(&dev, &format!("RES_PLAIN_{tag}"), true, w, h, d, &ur, &sr);

                // 5b. CreatePlacedResource (Arena) 3D plain
                let dp_u = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                    Width: w, Height: h, DepthOrArraySize: d, MipLevels: 1,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                let dp_s = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP, Flags: D3D12_RESOURCE_FLAG_NONE, ..dp_u };
                let aiu = dev.GetResourceAllocationInfo(0, &[dp_u]);
                let ais = dev.GetResourceAllocationInfo(0, &[dp_s]);
                eprintln!("  PLACED3D [{tag}]: uav={}B align={}, srv={}B align={}", aiu.SizeInBytes, aiu.Alignment, ais.SizeInBytes, ais.Alignment);
                let mut h3: Option<ID3D12Heap> = None;
                dev.CreateHeap(&D3D12_HEAP_DESC {
                    SizeInBytes: aiu.SizeInBytes.max(ais.SizeInBytes),
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: aiu.Alignment.max(ais.Alignment),
                    Flags: D3D12_HEAP_FLAG_NONE,
                }, &mut h3).expect("h3");
                let h3 = h3.unwrap();
                let (mut pu, mut ps) = (None, None);
                dev.CreatePlacedResource(&h3, 0, &dp_u, D3D12_RESOURCE_STATE_COMMON, None, &mut pu).expect("pu3");
                dev.CreatePlacedResource(&h3, 0, &dp_s, D3D12_RESOURCE_STATE_COMMON, None, &mut ps).expect("ps3");
                let _ = probe_alias_pair_gradient(&dev, &format!("PLACED_PLAIN_{tag}"), true, w, h, d, &pu.unwrap(), &ps.unwrap());

                // 5c. CreateReservedResource2 with castable formats (SINGLE resource AND PAIR!)
                let d0_u = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..dp_u };
                let d0_s = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..dp_s };
                let (mut cr_u, mut cr_s) = (None, None);
                let hcu = dev10.CreateReservedResource2(&d0_u, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(&castable), &mut cr_u);
                let hcs = dev10.CreateReservedResource2(&d0_s, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(&castable), &mut cr_s);
                eprintln!("  CreateReservedResource2 [{tag}]: uav={hcu:?} srv={hcs:?}");
                if let (Ok(()), Some(ru)) = (hcu, cr_u) {
                    let mut nt = 0u32;
                    dev.GetResourceTiling(&ru, Some(&mut nt), None, None, None, 0, std::ptr::null_mut());
                    let mut hc: Option<ID3D12Heap> = None;
                    dev.CreateHeap(&D3D12_HEAP_DESC {
                        SizeInBytes: nt.max(1) as u64 * 65536,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Alignment: 65536, Flags: D3D12_HEAP_FLAG_NONE,
                    }, &mut hc).expect("hc");
                    let hc = hc.unwrap();
                    let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("q");
                    let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                    let reg = D3D12_TILE_REGION_SIZE { NumTiles: nt, UseBox: false.into(), ..Default::default() };
                    let flag = D3D12_TILE_RANGE_FLAG_NONE;
                    let off = 0u32;
                    q.UpdateTileMappings(&ru, 1, Some(&coord), Some(&reg), &hc, 1, Some(&flag), Some(&off), Some(&nt), D3D12_TILE_MAPPING_FLAG_NONE);
                    if let Some(ref rs) = cr_s {
                        q.UpdateTileMappings(rs, 1, Some(&coord), Some(&reg), &hc, 1, Some(&flag), Some(&off), Some(&nt), D3D12_TILE_MAPPING_FLAG_NONE);
                    }
                    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                    let ev = CreateEventA(None, false, false, None).expect("ev");
                    q.Signal(&fence, 1).expect("sig");
                    fence.SetEventOnCompletion(1, ev).expect("evc");
                    WaitForSingleObject(ev, INFINITE);
                    let _ = windows::Win32::Foundation::CloseHandle(ev);
                    let _ = probe_alias_pair_gradient(&dev, &format!("RES2_SINGLE_{tag}"), true, w, h, d, &ru, &ru);
                    if let Some(rs) = cr_s {
                        let _ = probe_alias_pair_gradient(&dev, &format!("RES2_PAIR_{tag}"), true, w, h, d, &ru, &rs);
                    }
                }
            }

            // 6. 2D 1280x720 RT|UAV (0x5) vs SRV (0x0) on both Reserved and Placed, and 2D 2304x576, 1280x320, 768x192!
            let (_hrt_p, urt_p, srt_p) = make_placed(1280, 720, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_NONE);
            let _ = probe_alias_pair_gradient(&dev, "PLACED_RT_UAV_1280x720", false, 1280, 720, 1, &urt_p, &srt_p);
            let d_ru = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 1280, Height: 720, DepthOrArraySize: 1, MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
            };
            let d_rs = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP, Flags: D3D12_RESOURCE_FLAG_NONE, ..d_ru };
            let (mut ru_res, mut rs_res) = (None, None);
            dev.CreateReservedResource(&d_ru, D3D12_RESOURCE_STATE_COMMON, None, &mut ru_res).expect("ru_res");
            dev.CreateReservedResource(&d_rs, D3D12_RESOURCE_STATE_COMMON, None, &mut rs_res).expect("rs_res");
            let (ru_res, rs_res) = (ru_res.unwrap(), rs_res.unwrap());
            let (mut n1, mut n2) = (0u32, 0u32);
            dev.GetResourceTiling(&ru_res, Some(&mut n1), None, None, None, 0, std::ptr::null_mut());
            dev.GetResourceTiling(&rs_res, Some(&mut n2), None, None, None, 0, std::ptr::null_mut());
            let mut hrt: Option<ID3D12Heap> = None;
            dev.CreateHeap(&D3D12_HEAP_DESC {
                SizeInBytes: n1.max(n2) as u64 * 65536,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 65536, Flags: D3D12_HEAP_FLAG_NONE,
            }, &mut hrt).expect("hrt");
            let hrt = hrt.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("q");
            let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            let off = 0u32;
            for (r, cnt) in [(&ru_res, n1), (&rs_res, n2)] {
                let reg = D3D12_TILE_REGION_SIZE { NumTiles: cnt, UseBox: false.into(), ..Default::default() };
                q.UpdateTileMappings(r, 1, Some(&coord), Some(&reg), &hrt, 1, Some(&flag), Some(&off), Some(&cnt), D3D12_TILE_MAPPING_FLAG_NONE);
            }
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let ev = CreateEventA(None, false, false, None).expect("ev");
            q.Signal(&fence, 1).expect("sig");
            fence.SetEventOnCompletion(1, ev).expect("evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            let _ = probe_alias_pair_gradient(&dev, "RESERVED_RT_UAV_1280x720", false, 1280, 720, 1, &ru_res, &rs_res);
            for (tag, w, h) in [("2304x576", 2304u64, 576u32), ("1280x320", 1280u64, 320u32), ("768x192", 768u64, 192u32)] {
                let (_hx, ux, sx) = make_placed(w, h, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_NONE);
                let _ = probe_alias_pair_gradient(&dev, &format!("PLACED_PLAIN_{tag}"), false, w, h, 1, &ux, &sx);
            }
        }
        eprintln!("SUMMARY: plain640={m_plain_640} plain2048={m_plain_2048} sim640={m_sim_640} res640={m_res_640} res32={m_res_32} res3d={m_res_3d}");
    }
}

#[test]
fn gpu_probe_castable_families_and_modes() {
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if runner::adapter().is_err() || dxc::location().is_err() {
        runner::skip_test("no GPU or DXC");
        return;
    }
    let dev = runner::device().expect("device");
    unsafe {
        let dev10: ID3D12Device10 = dev.cast().expect("ID3D12Device10");
        let list_32 = [
            DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R32_SINT,
            DXGI_FORMAT_R32_FLOAT,
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            DXGI_FORMAT_R11G11B10_FLOAT,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_UINT,
            DXGI_FORMAT_R8G8B8A8_SNORM,
            DXGI_FORMAT_R8G8B8A8_SINT,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R16G16_UNORM,
            DXGI_FORMAT_R16G16_UINT,
            DXGI_FORMAT_R16G16_SNORM,
            DXGI_FORMAT_R16G16_SINT,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R10G10B10A2_UINT,
        ];
        let list_16 = [
            DXGI_FORMAT_R16_FLOAT,
            DXGI_FORMAT_R16_UNORM,
            DXGI_FORMAT_R16_UINT,
            DXGI_FORMAT_R16_SNORM,
            DXGI_FORMAT_R16_SINT,
            DXGI_FORMAT_R8G8_UNORM,
            DXGI_FORMAT_R8G8_UINT,
            DXGI_FORMAT_R8G8_SNORM,
            DXGI_FORMAT_R8G8_SINT,
        ];
        let list_64 = [
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R16G16B16A16_UNORM,
            DXGI_FORMAT_R16G16B16A16_UINT,
            DXGI_FORMAT_R16G16B16A16_SNORM,
            DXGI_FORMAT_R16G16B16A16_SINT,
            DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R32G32_UINT,
            DXGI_FORMAT_R32G32_SINT,
        ];
        let list_128 = [
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_UINT,
            DXGI_FORMAT_R32G32B32A32_SINT,
        ];
        let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };

        // A. CommittedResource3 2304x576 R32_UINT UAV with full 32-bit list -> gradient probe!
        let d_2304 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2304,
            Height: 576,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut c2304: Option<ID3D12Resource> = None;
        let hr_c2304 = dev10.CreateCommittedResource3(
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &d_2304,
            D3D12_BARRIER_LAYOUT_COMMON,
            None,
            None,
            Some(&list_32),
            &mut c2304,
        );
        eprintln!("CreateCommittedResource3 2304x576 full32: {hr_c2304:?}");
        if let Some(r) = c2304 {
            let (m, _) = probe_alias_pair_gradient(&dev, "COMMITTED3_SINGLE_2304x576", false, 2304, 576, 1, &r, &r);
            assert_eq!(m, 0, "COMMITTED3_SINGLE_2304x576 must have 0 mismatches");
        }

        // B. ReservedResource2 1280x720 R32_UINT RT|UAV with full 32-bit list -> gradient probe!
        let d_1280 = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1280,
            Height: 720,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut r1280: Option<ID3D12Resource> = None;
        let hr_r1280 = dev10.CreateReservedResource2(
            &d_1280,
            D3D12_BARRIER_LAYOUT_COMMON,
            None,
            None,
            Some(&list_32),
            &mut r1280,
        );
        eprintln!("CreateReservedResource2 1280x720 RT|UAV full32: {hr_r1280:?}");
        if let Some(r) = r1280 {
            let mut nt = 0u32;
            dev.GetResourceTiling(&r, Some(&mut nt), None, None, None, 0, std::ptr::null_mut());
            let mut h: Option<ID3D12Heap> = None;
            dev.CreateHeap(&D3D12_HEAP_DESC {
                SizeInBytes: nt.max(1) as u64 * 65536,
                Properties: hp,
                Alignment: 65536,
                Flags: D3D12_HEAP_FLAG_NONE,
            }, &mut h).expect("h");
            let h = h.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).expect("q");
            let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
            let reg = D3D12_TILE_REGION_SIZE { NumTiles: nt, UseBox: false.into(), ..Default::default() };
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            let off = 0u32;
            q.UpdateTileMappings(&r, 1, Some(&coord), Some(&reg), &h, 1, Some(&flag), Some(&off), Some(&nt), D3D12_TILE_MAPPING_FLAG_NONE);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f");
            let ev = CreateEventA(None, false, false, None).expect("ev");
            q.Signal(&fence, 1).expect("sig");
            fence.SetEventOnCompletion(1, ev).expect("evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            let (m, _) = probe_alias_pair_gradient(&dev, "RES2_SINGLE_RT_UAV_1280x720", false, 1280, 720, 1, &r, &r);
            assert_eq!(m, 0, "RES2_SINGLE_RT_UAV_1280x720 must have 0 mismatches");
        }

        // C. ReservedResource2 3D 40x23x64 and 80x46x68 with full 32-bit list, plus 16/64/128-bit families!
        for (name, dim, w, h, d, fmt, flags, list) in [
            ("3D_40x23x64_f32", D3D12_RESOURCE_DIMENSION_TEXTURE3D, 40u64, 23u32, 64u16, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &list_32[..]),
            ("3D_80x46x68_f32", D3D12_RESOURCE_DIMENSION_TEXTURE3D, 80, 46, 68, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &list_32[..]),
            ("2D_64x64_f16", D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1, DXGI_FORMAT_R16_UINT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &list_16[..]),
            ("2D_64x64_f64", D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &list_64[..]),
            ("2D_64x64_f128", D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &list_128[..]),
            ("2D_64x64_typeless27_f32", D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &list_32[..]),
        ] {
            let rd = D3D12_RESOURCE_DESC {
                Dimension: dim, Width: w, Height: h, DepthOrArraySize: d, MipLevels: 1,
                Format: fmt, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, Flags: flags, ..Default::default()
            };
            let mut rr: Option<ID3D12Resource> = None;
            let hr_rr = dev10.CreateReservedResource2(&rd, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(list), &mut rr);
            let rd1 = D3D12_RESOURCE_DESC1 {
                Dimension: dim, Width: w, Height: h, DepthOrArraySize: d, MipLevels: 1,
                Format: fmt, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, Flags: flags, ..Default::default()
            };
            let mut cr: Option<ID3D12Resource> = None;
            let hr_cr = dev10.CreateCommittedResource3(&hp, D3D12_HEAP_FLAG_NONE, &rd1, D3D12_BARRIER_LAYOUT_COMMON, None, None, Some(list), &mut cr);
            eprintln!("FAMILY [{name}]: Reserved2={hr_rr:?}, Committed3={hr_cr:?}");
            // Test creating R11G11B10_FLOAT SRV on 80x46x68 R32_UINT!
            if name == "3D_80x46x68_f32" {
                if let Some(ref r) = cr {
                    let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0,
                    }).expect("dh");
                    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R11G11B10_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture3D: D3D12_TEX3D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 },
                        },
                    };
                    dev.CreateShaderResourceView(r, Some(&srv), heap.GetCPUDescriptorHandleForHeapStart());
                    eprintln!("FAMILY [3D_80x46x68_f32]: R11G11B10_FLOAT SRV created OK");
                }
            }
        }
    }
}

/// Full production end-to-end GPU test of `CreatePlacedResourceX` single-resource castable
/// aliasing across all four previously-corrupted shapes (2D misaligned 2304x576, 2D 1280x720
/// RT|UAV, 3D 40x23x64, 3D 128x128x8), plus NULL/UNKNOWN SRV synthesis, lifetime survival when
/// primary is released before alias, VA-reuse generation isolation, and barrier reconciliation.
#[test]
fn gpu_vram_castable_single_resource_end_to_end() {
    if runner::adapter().is_err() || dxc::location().is_err() {
        runner::skip_test("no GPU or DXC");
        return;
    }
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runner_luid = unsafe { runner::device().expect("runner device").GetAdapterLuid() };
    let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory4 =
        unsafe { windows::Win32::Graphics::Dxgi::CreateDXGIFactory1() }.expect("dxgi factory");
    let adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter =
        unsafe { factory.EnumAdapterByLuid(runner_luid) }.expect("enum adapter by luid");
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        return;
    }
    let dev = dev.unwrap();
    if !tier2(&dev) || !unsafe { relaxed_format_casting_supported(&dev) } {
        return;
    }
    unsafe {
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
    }
    let dev_raw = dev.as_raw();
    let iid = &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID;

    let make_x_desc = |dim: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, d: u16, fmt: DXGI_FORMAT, flags: u32| -> [u8; 0x38] {
        let mut x = [0u8; 0x38];
        x[0..4].copy_from_slice(&(dim.0 as u32).to_le_bytes());
        x[0x10..0x18].copy_from_slice(&w.to_le_bytes());
        x[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
        x[0x1C..0x1E].copy_from_slice(&d.to_le_bytes());
        x[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        x[0x20..0x24].copy_from_slice(&(fmt.0 as u32).to_le_bytes());
        x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        x
    };

    unsafe {
        let sync_pages = |dev: &ID3D12Device| {
            let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, true);
            before_execute(&q);
            let fence: ID3D12Fence = super::super::super::title_textures::own_work(|| dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)).expect("sync fence");
            let ev = CreateEventA(None, false, false, None).expect("sync ev");
            q.Signal(&fence, 1).expect("sync sig");
            fence.SetEventOnCompletion(1, ev).expect("sync evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
        };

        let cases = [
            ("PROD_2D_MISALIGNED_2304x576", 0x7200_7e00usize, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 2304u64, 576u32, 1u16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32, false),
            ("PROD_2D_RT_UAV_1280x720", 0x7240_0000usize, D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1280, 720, 1, (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32, false),
            ("PROD_3D_40x23x64", 0x7280_0000usize, D3D12_RESOURCE_DIMENSION_TEXTURE3D, 40, 23, 64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32, true),
            ("PROD_3D_128x128x8", 0x72a0_0000usize, D3D12_RESOURCE_DIMENSION_TEXTURE3D, 128, 128, 8, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32, true),
        ];

        for (label, va, dim, w, h, d, flags, is_3d) in cases {
            let x_uav = make_x_desc(dim, w, h, d, DXGI_FORMAT_R32_UINT, flags);
            let x_srv = make_x_desc(dim, w, h, d, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 0);
            let (mut raw_uav, mut raw_srv) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_u = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_uav.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_uav,
            );
            assert!(hr_u >= 0 && !raw_uav.is_null(), "{label}: UAV create failed {hr_u:#x}");
            let uav = ID3D12Resource::from_raw(raw_uav);

            let hr_s = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_srv.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_srv,
            );
            assert!(hr_s >= 0 && !raw_srv.is_null(), "{label}: alias create failed {hr_s:#x}");
            let srv_alias = ID3D12Resource::from_raw(raw_srv);
            let skey = srv_alias.as_raw() as usize;

            let got = srv_alias.GetDesc();
            assert_eq!(got.Dimension, dim, "{label}: alias dim");
            assert_eq!((got.Width, got.Height, got.DepthOrArraySize), (w, h, d), "{label}: alias extents");
            assert_eq!(got.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, "{label}: alias format");
            assert_eq!(castable_alias_format(skey), Some(DXGI_FORMAT_R9G9B9E5_SHAREDEXP.0 as u32));
            assert_eq!(castable_alias_primary_format(skey), Some(DXGI_FORMAT_R32_UINT));
            assert_eq!(castable_primary_raw_or_self(skey), uav.as_raw() as usize);

            let view_h = raw_create_heap(
                &dev,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                },
                true,
            );
            let inc = raw_desc_stride(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, true);
            let b0 = view_h.GetCPUDescriptorHandleForHeapStart();
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), std::ptr::null(), b0.ptr as u64);
            let unk_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: if is_3d { D3D12_SRV_DIMENSION_TEXTURE3D } else { D3D12_SRV_DIMENSION_TEXTURE2D },
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: if is_3d {
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } }
                } else {
                    D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } }
                },
            };
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), &unk_srv, (b0.ptr + inc) as u64);
            assert!(dev.GetDeviceRemovedReason().is_ok(), "{label}: NULL/UNKNOWN alias SRV must succeed");

            let mut list_state = HashMap::new();
            let mut pending_splits = HashMap::new();
            let mut list_tr = Vec::new();
            let ukey = uav.as_raw() as usize;
            assert!(is_castable_alias_or_primary(skey) && is_castable_alias_or_primary(ukey));
            assert!(!is_multisub_castable_alias(skey) && !is_multisub_castable_alias(ukey));
            let a1 = reconcile_castable_transition(
                ukey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, 0, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(a1, CastableBarrierAction::Emit { primary_raw, before: 0, after: 8, need_uav_flush: true } if primary_raw == ukey));
            let a2 = reconcile_castable_transition(
                skey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32, 0, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(a2, CastableBarrierAction::Emit { primary_raw, before: 8, after: 0x80, need_uav_flush: true } if primary_raw == ukey));
            let a3 = reconcile_castable_transition(
                skey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32, 0, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(a3, CastableBarrierAction::Skip { need_uav_flush: false }));

            // Split barrier pairing check: BEGIN_ONLY must not cause END_ONLY to be skipped,
            // and a no-op BEGIN_ONLY must skip both halves.
            let b_begin = reconcile_castable_transition(
                skey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0x80, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 as u32, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(b_begin, CastableBarrierAction::Emit { primary_raw, before: 0x80, after: 8, need_uav_flush: true } if primary_raw == ukey));
            assert_eq!(list_state.get(&ukey).copied(), Some(0x80), "BEGIN_ONLY must not advance list_state before END_ONLY");
            let b_end = reconcile_castable_transition(
                skey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                0x80, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                D3D12_RESOURCE_BARRIER_FLAG_END_ONLY.0 as u32, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(b_end, CastableBarrierAction::Emit { primary_raw, before: 0x80, after: 8, need_uav_flush: true } if primary_raw == ukey));
            assert_eq!(list_state.get(&ukey).copied(), Some(8), "END_ONLY must close split and advance list_state");
            let noop_begin = reconcile_castable_transition(
                ukey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                8, 8, D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY.0 as u32, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(noop_begin, CastableBarrierAction::Skip { need_uav_flush: true }));
            let noop_end = reconcile_castable_transition(
                ukey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                8, 8, D3D12_RESOURCE_BARRIER_FLAG_END_ONLY.0 as u32, true,
                &mut list_state, &mut pending_splits, &mut list_tr,
            );
            assert!(matches!(noop_end, CastableBarrierAction::Skip { need_uav_flush: true }));

            sync_pages(&dev);
            let real_srv = materialized_resource(skey).expect("alias materialized primary");
            assert_eq!(real_srv.as_raw(), uav.as_raw());
            let (mismatches, _) = probe_alias_pair_gradient(&dev, label, is_3d, w, h, d, &uav, &real_srv);
            assert_eq!(mismatches, 0, "{label}: single-resource castable alias must have 0 mismatches");

            if label == "PROD_2D_MISALIGNED_2304x576" {
                // Verify intra-chunk submit fixup (Finding #4/#5): List A moves COMMON->UAV, List B
                // was recorded in parallel expecting COMMON->SRV; prepare_castable_submit_batch must
                // interleave a fixup list BETWEEN A and B and execute cleanly on the real GPU.
                let q_desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
                let q: ID3D12CommandQueue = dev.CreateCommandQueue(&q_desc).expect("direct queue");
                let alloc_a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let alloc_b: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list_a: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_a, None).unwrap();
                let list_b: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_b, None).unwrap();
                let barrier_a = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(uav.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COMMON,
                            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        }),
                    },
                };
                let barrier_b = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(uav.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COMMON,
                            StateAfter: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                list_a.ResourceBarrier(&[barrier_a]);
                list_a.Close().unwrap();
                list_b.ResourceBarrier(&[barrier_b]);
                list_b.Close().unwrap();
                let mut tr_a = Vec::new();
                let mut tr_b = Vec::new();
                let mut st_a = HashMap::new();
                let mut sp_a = HashMap::new();
                let mut st_b = HashMap::new();
                let mut sp_b = HashMap::new();
                // Seed primary exec_state and record_state back to COMMON for the parallel test.
                let (prim_arc, _, _) = castable_barrier_target(ukey).unwrap();
                prim_arc.record_state.store(0, std::sync::atomic::Ordering::Release);
                prim_arc.exec_state.store(0, std::sync::atomic::Ordering::Release);
                let _ = reconcile_castable_transition(ukey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 8, 0, true, &mut st_a, &mut sp_a, &mut tr_a);
                prim_arc.record_state.store(0, std::sync::atomic::Ordering::Release);
                let _ = reconcile_castable_transition(skey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x80, 0, true, &mut st_b, &mut sp_b, &mut tr_b);
                let orig = [list_a.as_raw(), list_b.as_raw()];
                let batch = prepare_castable_submit_batch(q.as_raw(), &orig, &[tr_a.clone(), tr_b.clone()]);
                let exec_slice = batch.lists_to_execute(&orig);
                assert_eq!(exec_slice.len(), 3, "intra-chunk fixup must be inserted between list A and list B");
                assert_eq!(exec_slice[0], orig[0]);
                assert_eq!(exec_slice[2], orig[1]);
                let cmd_lists: Vec<Option<ID3D12CommandList>> = exec_slice
                    .iter()
                    .map(|p| ID3D12CommandList::from_raw_borrowed(p).cloned())
                    .collect();
                q.ExecuteCommandLists(&cmd_lists);
                batch.commit_and_retire(q.as_raw());
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                q.Signal(&fence, 1).unwrap();
                while fence.GetCompletedValue() < 1 {
                    std::thread::yield_now();
                }
                assert!(dev.GetDeviceRemovedReason().is_ok(), "interleaved fixup batch must succeed on GPU");
                assert_eq!(prim_arc.exec_state.load(std::sync::atomic::Ordering::Acquire), 0x80);

                // Verify COPY-queue transition still updates exec_state (Finding #6).
                let copy_q: ID3D12CommandQueue = dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .unwrap();
                let copy_batch = prepare_castable_submit_batch(copy_q.as_raw(), &[orig[0]], &[tr_a]);
                copy_batch.commit_and_retire(copy_q.as_raw());
                assert_eq!(prim_arc.exec_state.load(std::sync::atomic::Ordering::Acquire), 8, "COPY queue must update exec_state");

                // Primary released while alias still lives -> alias retains primary, then VA reuse
                // binds subsequent aliases to the NEW primary (generation isolation).
                let old_ukey = uav.as_raw() as usize;
                drop(uav);
                assert_eq!(materialized_resource(skey).unwrap().as_raw() as usize, old_ukey);

                let (mut raw_uav2, mut raw_srv2) = (std::ptr::null_mut(), std::ptr::null_mut());
                let hr_u2 = super::super::super::device_x::create_placed_resource_x(
                    dev_raw, va as u64, x_uav.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_uav2,
                );
                assert!(hr_u2 >= 0 && !raw_uav2.is_null());
                let uav2 = ID3D12Resource::from_raw(raw_uav2);
                let hr_s2 = super::super::super::device_x::create_placed_resource_x(
                    dev_raw, va as u64, x_srv.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_srv2,
                );
                assert!(hr_s2 >= 0 && !raw_srv2.is_null());
                let srv2 = ID3D12Resource::from_raw(raw_srv2);
                assert_eq!(
                    castable_primary_raw_or_self(srv2.as_raw() as usize),
                    uav2.as_raw() as usize,
                    "new alias after VA reuse must bind to the new primary, never the released one"
                );
                drop(srv2);
                drop(uav2);
                drop(srv_alias);

                // Zero-AddRef primary leak check (Finding #1): an unaliased castable primary must
                // hit COM refcount 0 on its sole drop (calling `forget_castable_primary` via
                // `res_release` WITHOUT any manual forget call!).
                let solo_va = 0x72f0_7e00usize;
                let mut raw_solo = std::ptr::null_mut();
                let hr_solo = super::super::super::device_x::create_placed_resource_x(
                    dev_raw, solo_va as u64, x_uav.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_solo,
                );
                assert!(hr_solo >= 0 && !raw_solo.is_null());
                let solo_key = raw_solo as usize;
                assert!(
                    is_castable_primary_registered(solo_key),
                    "newly created unaliased primary must be registered"
                );
                let solo = ID3D12Resource::from_raw(raw_solo);
                drop(solo);
                assert!(
                    !is_castable_primary_registered(solo_key),
                    "unaliased castable primary must release cleanly (0 AddRef in registry) and self-unregister in res_release"
                );
                // A subsequent sampled texture at `solo_va` must NOT bind as a castable alias
                // (even if the OS allocator reuses `solo_key`'s exact heap address for `after`).
                let mut raw_after = std::ptr::null_mut();
                let hr_after = super::super::super::device_x::create_placed_resource_x(
                    dev_raw, solo_va as u64, x_srv.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_after,
                );
                assert!(hr_after >= 0 && !raw_after.is_null());
                let after = ID3D12Resource::from_raw(raw_after);
                assert!(
                    castable_alias_format(after.as_raw() as usize).is_none(),
                    "sampled texture created after primary release must not attach as a stale castable alias"
                );
                drop(after);

                // Multi-subresource eligibility & MipLevels==0 normalization (capped at MAX_CASTABLE_SUBRESOURCES).
                let desc_m0 = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 64,
                    Height: 64,
                    DepthOrArraySize: 1,
                    MipLevels: 0,
                    Format: DXGI_FORMAT_R32_UINT,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                assert!(castable_primary_eligible(&dev, &desc_m0), "MipLevels==0 on 64x64 has 7 mips (<= cap) and must be eligible");
                let mut desc_over = desc_m0;
                desc_over.DepthOrArraySize = 64; // 7 mips * 64 slices = 448 > MAX_CASTABLE_SUBRESOURCES (256)
                assert!(!castable_primary_eligible(&dev, &desc_over), "448 subresources exceeds cap and must be excluded");
                let mut desc_m1 = desc_m0;
                desc_m1.MipLevels = 1;
                assert!(castable_primary_eligible(&dev, &desc_m1), "single-subresource 64x64 must be eligible");

                // Direct->Compute castable state induction test (run16 Close -> 0x80070057 fix):
                // 1) Create a castable RT+UAV primary whose title initial state is non-compute-legal
                //    RENDER_TARGET (0x4): must promote to COMMON (0) at creation so first use on a
                //    COMPUTE (type 2) list succeeds with legal COMMON -> UAV.
                // 2) Direct list leaves primary in RENDER_TARGET (0x4) or 0xC0 (PSR|NPSR) ->
                //    finalize_castable_direct_close appends -> COMMON (0) -> COMPUTE list #146
                //    UAV->SRV emits legal COMMON -> NON_PIXEL_SHADER_RESOURCE and Close() succeeds.
                // 3) Parallel-recording compute list seeing unclosed direct record_state=0xC0 never
                //    emits 0xC0 on the compute list (expects COMMON instead).
                let rt_va = 0x72f8_7e00usize;
                let mut x_rt = [0u8; 0x38];
                x_rt[0x00..0x04].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
                x_rt[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
                x_rt[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
                x_rt[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
                x_rt[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
                x_rt[0x20..0x24].copy_from_slice(&(DXGI_FORMAT_R32_UINT.0 as u32).to_le_bytes());
                x_rt[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
                x_rt[0x30..0x34].copy_from_slice(&(0x1u32 | 0x4u32).to_le_bytes()); // ALLOW_RT | ALLOW_UAV
                let mut raw_rt = std::ptr::null_mut();
                let hr_rt = super::super::super::device_x::create_placed_resource_x(
                    dev_raw,
                    rt_va as u64,
                    x_rt.as_ptr(),
                    D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
                    std::ptr::null(),
                    iid,
                    &mut raw_rt,
                );
                assert!(hr_rt >= 0 && !raw_rt.is_null(), "castable RT+UAV primary creation must succeed");
                let rt_res = ID3D12Resource::from_raw(raw_rt);
                let rt_key = rt_res.as_raw() as usize;
                let (rt_prim, _, _) = castable_barrier_target(rt_key)
                    .expect("non-compute-legal initial state primary must be tracked immediately");
                assert_eq!(rt_prim.initial_state, 0, "non-compute-legal RENDER_TARGET initial state must promote to COMMON");
                assert_eq!(rt_prim.record_state.load(std::sync::atomic::Ordering::Acquire), 0);
                assert_eq!(rt_prim.exec_state.load(std::sync::atomic::Ordering::Acquire), 0);

                // First use on a COMPUTE list: COMMON -> UNORDERED_ACCESS must Close() cleanly.
                let cq: ID3D12CommandQueue = dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
                    .unwrap();
                let c_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
                let c_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &c_alloc, None).unwrap();
                let (mut c_st, mut c_sp, mut c_tr) = (HashMap::new(), HashMap::new(), Vec::new());
                let c_act = reconcile_castable_transition(
                    rt_key,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    0,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                    0,
                    false,
                    &mut c_st,
                    &mut c_sp,
                    &mut c_tr,
                );
                assert!(matches!(c_act, CastableBarrierAction::Emit { before: 0, after: 8, .. }));
                let b_c0 = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(rt_res.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COMMON,
                            StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        }),
                    },
                };
                c_list.ResourceBarrier(&[b_c0]);
                assert!(c_list.Close().is_ok(), "compute list first transition COMMON->UAV must Close without E_INVALIDARG");
                let c_batch = prepare_castable_submit_batch(cq.as_raw(), &[c_list.as_raw()], &[c_tr]);
                c_batch.commit_and_retire(cq.as_raw());
                assert_eq!(rt_prim.exec_state.load(std::sync::atomic::Ordering::Acquire), 8);

                // Direct list transitions UAV -> RENDER_TARGET (0x4), then Close appends RT -> COMMON.
                let (mut d_st, mut d_sp, mut d_tr) = (HashMap::new(), HashMap::new(), Vec::new());
                let d_act = reconcile_castable_transition(
                    rt_key,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    8,
                    D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
                    0,
                    true,
                    &mut d_st,
                    &mut d_sp,
                    &mut d_tr,
                );
                assert!(matches!(d_act, CastableBarrierAction::Emit { before: 8, after: 4, .. }));
                let close_barriers = finalize_castable_direct_close(&mut d_st, &d_sp, &mut d_tr);
                assert_eq!(close_barriers.len(), 1, "direct Close must emit RT -> COMMON rest transition");
                assert_eq!(close_barriers[0].2, 4, "rest transition must start from RENDER_TARGET");
                assert_eq!(rt_prim.record_state.load(std::sync::atomic::Ordering::Acquire), 0);
                assert_eq!(d_tr[0].final_after, 0, "direct Close must update castable_transitions final_after to COMMON");

                // Subsequent compute list #146 UAV -> NON_PIXEL_SHADER_RESOURCE sees COMMON -> 0x40.
                let c_alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
                let c_list2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &c_alloc2, None).unwrap();
                let (mut c2_st, mut c2_sp, mut c2_tr) = (HashMap::new(), HashMap::new(), Vec::new());
                let c2_act = reconcile_castable_transition(
                    rt_key,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    8,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32,
                    0,
                    false,
                    &mut c2_st,
                    &mut c2_sp,
                    &mut c2_tr,
                );
                assert!(matches!(c2_act, CastableBarrierAction::Emit { before: 0, after: 0x40, .. }));
                let b_c2 = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(rt_res.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_COMMON,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                c_list2.ResourceBarrier(&[b_c2]);
                assert!(c_list2.Close().is_ok(), "compute list COMMON->NON_PIXEL_SHADER_RESOURCE must Close cleanly");

                // Parallel-recording guard: if a direct list hasn't closed yet and record_state is
                // 0xC0 (NON_PIXEL | PIXEL_SHADER_RESOURCE), a compute list must NEVER emit 0xC0.
                rt_prim.record_state.store(0xC0, std::sync::atomic::Ordering::Release);
                let (mut p_st, mut p_sp, mut p_tr) = (HashMap::new(), HashMap::new(), Vec::new());
                let p_act = reconcile_castable_transition(
                    rt_key,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    0x40,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32,
                    0,
                    false,
                    &mut p_st,
                    &mut p_sp,
                    &mut p_tr,
                );
                assert!(
                    matches!(p_act, CastableBarrierAction::Emit { before: 0, after: 8, .. }),
                    "compute list must expect COMMON instead of emitting illegal PIXEL_SHADER_RESOURCE 0xC0"
                );
                drop(rt_res);
            } else {
                drop(srv_alias);
                drop(uav);
            }
        }
    }
}

#[test]
fn castable_initial_state_promotes_non_compute_legal_to_common() {
    let rt_uav = (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).0 as u32;
    assert_eq!(
        castable_initial_state_and_layout(0, rt_uav),
        Some((0, D3D12_BARRIER_LAYOUT_COMMON, false))
    );
    assert_eq!(
        castable_initial_state_and_layout(0x8, rt_uav),
        Some((0x8, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, false))
    );
    assert_eq!(
        castable_initial_state_and_layout(0x40, rt_uav),
        Some((0x40, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, false))
    );
    assert_eq!(
        castable_initial_state_and_layout(0x4, rt_uav),
        Some((0, D3D12_BARRIER_LAYOUT_COMMON, true))
    );
    assert_eq!(
        castable_initial_state_and_layout(0xC0, rt_uav),
        Some((0, D3D12_BARRIER_LAYOUT_COMMON, true))
    );
    assert_eq!(
        castable_initial_state_and_layout(0x8C0, rt_uav),
        Some((0, D3D12_BARRIER_LAYOUT_COMMON, true))
    );
}

fn make_transition_barrier(
    res: &ID3D12Resource,
    sub: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: sub,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn make_uav_barrier(res: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
            }),
        },
    }
}

unsafe fn release_barriers(barriers: &mut [D3D12_RESOURCE_BARRIER]) {
    for b in barriers {
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
            }
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
            }
            _ => {}
        }
    }
}

/// Per-pixel multi-mip coordinate-gradient probe verifying EVERY texel across ALL `mips` levels
/// written via per-mip `R32_UINT` UAV reads back bit-exact via a full-chain `R9G9B9E5_SHAREDEXP`
/// `Texture2D` SRV (`src.Load(int3(x, y, mip))`).
unsafe fn probe_alias_multimip_gradient(
    dev: &ID3D12Device,
    label: &str,
    w: u64,
    h: u32,
    mips: u16,
    uav_res: &ID3D12Resource,
    srv_res: &ID3D12Resource,
) -> (u32, Vec<(u32, u32, u32, u32, u32, u32)>) {
    let rs = make_root_sig_2_table(dev, false);
    let mut pso_writes = Vec::with_capacity(mips as usize);
    let mut pso_reads = Vec::with_capacity(mips as usize);
    let mut total_texels = 0u64;
    for m in 0..mips as u32 {
        let mw = ((w >> m).max(1)) as u32;
        let mh = (h >> m).max(1);
        total_texels += mw as u64 * mh as u64;
        let hlsl_write = format!(
            "RWTexture2D<uint> dst : register(u0);
             [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {mw}u && id.y < {mh}u) {{
                     uint r = ((id.x + {m}u * 37u) & 255u) + 1u;
                     uint g = ((id.y + {m}u * 53u) & 255u) + 1u;
                     uint b = (((id.x >> 8) & 15u) + (({m}u & 3u) << 4)) + 1u;
                     dst[id.xy] = (16u << 27) | (b << 18) | (g << 9) | r;
                 }}
             }}"
        );
        let hlsl_read = format!(
            "Texture2D<float4> src : register(t0);
             RWStructuredBuffer<uint> outbuf : register(u1);
             [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
                 if (id.x < {mw}u && id.y < {mh}u) {{
                     float4 v = src.Load(int3(id.x, id.y, {m}));
                     uint gr = (uint)round(v.x * 256.0f);
                     uint gg = (uint)round(v.y * 256.0f);
                     uint gb = (uint)round(v.z * 256.0f);
                     uint er = ((id.x + {m}u * 37u) & 255u) + 1u;
                     uint eg = ((id.y + {m}u * 53u) & 255u) + 1u;
                     uint eb = (((id.x >> 8) & 15u) + (({m}u & 3u) << 4)) + 1u;
                     if (gr != er || gg != eg || gb != eb) {{
                         uint idx;
                         InterlockedAdd(outbuf[0], 1u, idx);
                         if (idx < 8u) {{
                             uint base = 1u + idx * 6u;
                             outbuf[base + 0] = id.x; outbuf[base + 1] = id.y; outbuf[base + 2] = {m}u;
                             outbuf[base + 3] = gr;   outbuf[base + 4] = gg;   outbuf[base + 5] = gb;
                         }}
                     }}
                 }}
             }}"
        );
        let dxil_w = dxc::compile(&hlsl_write, "main", "cs_6_0", &[]).expect("compile mip write");
        let dxil_r = dxc::compile(&hlsl_read, "main", "cs_6_0", &[]).expect("compile mip read");
        pso_writes.push(make_pso(dev, &rs, &dxil_w, false));
        pso_reads.push(make_pso(dev, &rs, &dxil_r, false));
    }

    let out_words = 1 + 8 * 6;
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (out_words * 4) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let out_gpu = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        &buf_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );
    let up_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..buf_desc };
    let zero_up = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        &up_desc,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        false,
    );
    let mut zptr: *mut c_void = std::ptr::null_mut();
    zero_up.Map(0, None, Some(&mut zptr)).expect("map zero");
    std::ptr::write_bytes(zptr as *mut u8, 0, out_words * 4);
    zero_up.Unmap(0, None);
    let out_rb = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        &up_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );

    let heap = raw_create_heap(
        dev,
        &D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 3 * mips as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        },
        false,
    );
    let step = raw_desc_stride(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, false);
    let h0 = heap.GetCPUDescriptorHandleForHeapStart();
    let g0 = heap.GetGPUDescriptorHandleForHeapStart();

    let mut uav_out = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    uav_out.Anonymous.Buffer = D3D12_BUFFER_UAV {
        FirstElement: 0,
        NumElements: out_words as u32,
        StructureByteStride: 4,
        ..Default::default()
    };
    let srv_full = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: mips as u32,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    for m in 0..mips as usize {
        let base = h0.ptr + (3 * m) * step;
        let uav_mip = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: m as u32, PlaneSlice: 0 },
            },
        };
        raw_create_uav(dev, uav_res, &uav_mip, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base }, false);
        raw_create_uav(dev, &out_gpu, &uav_out, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + step }, false);
        raw_create_srv(dev, srv_res, &srv_full, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base + 2 * step }, false);
    }

    let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, false);
    let alloc = raw_create_allocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let list = raw_create_list(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, false);

    list.CopyResource(&out_gpu, &zero_up);
    let mut b_zero = [make_transition_barrier(
        &out_gpu,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )];
    list.ResourceBarrier(&b_zero);
    release_barriers(&mut b_zero);

    list.SetDescriptorHeaps(&[Some(heap.clone())]);
    list.SetComputeRootSignature(&rs);

    // Per-mip UAV write -> per-mip transition UAV -> NON_PIXEL_SHADER_RESOURCE.
    for m in 0..mips as u32 {
        let mw = ((w >> m).max(1)) as u32;
        let mh = (h >> m).max(1);
        let mut to_uav = [make_transition_barrier(
            uav_res,
            m,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )];
        list.ResourceBarrier(&to_uav);
        release_barriers(&mut to_uav);

        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: g0.ptr + (3 * m as u64) * step as u64 });
        list.SetPipelineState(&pso_writes[m as usize]);
        list.Dispatch(mw.div_ceil(8), mh.div_ceil(8), 1);

        let mut to_srv = [
            make_uav_barrier(uav_res),
            make_transition_barrier(
                srv_res,
                m,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
        ];
        list.ResourceBarrier(&to_srv);
        release_barriers(&mut to_srv);
    }

    // Read every pixel of every mip through the single full-chain R9G9B9E5_SHAREDEXP SRV.
    for m in 0..mips as u32 {
        let mw = ((w >> m).max(1)) as u32;
        let mh = (h >> m).max(1);
        list.SetComputeRootDescriptorTable(0, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: g0.ptr + (3 * m as u64) * step as u64 });
        list.SetPipelineState(&pso_reads[m as usize]);
        list.Dispatch(mw.div_ceil(8), mh.div_ceil(8), 1);
    }

    let mut b_out = [
        make_transition_barrier(
            &out_gpu,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        make_transition_barrier(
            srv_res,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];
    list.ResourceBarrier(&b_out);
    release_barriers(&mut b_out);
    list.CopyResource(&out_rb, &out_gpu);
    run_and_wait(dev, &q, &list);

    let mut ptr: *mut c_void = std::ptr::null_mut();
    out_rb.Map(0, None, Some(&mut ptr)).expect("map out");
    let mut raw = vec![0u32; out_words];
    std::ptr::copy_nonoverlapping(ptr as *const u32, raw.as_mut_ptr(), out_words);
    out_rb.Unmap(0, None);
    let mismatches = raw[0];
    let mut samples = Vec::new();
    for i in 0..mismatches.min(8) as usize {
        let b = 1 + i * 6;
        samples.push((raw[b], raw[b + 1], raw[b + 2], raw[b + 3], raw[b + 4], raw[b + 5]));
    }
    eprintln!("GRADIENT_MIP [{label}] ({w}x{h} mips={mips}): mismatches={mismatches}/{total_texels} samples={samples:?}");
    (mismatches, samples)
}

/// Per-pixel cubemap/2D-array coordinate-gradient probe verifying EVERY texel across ALL `faces`
/// slices written via `RWTexture2DArray<uint>` (`R32_UINT` UAV) reads back bit-exact via
/// `Texture2DArray<float4>` (`R9G9B9E5_SHAREDEXP` SRV).
unsafe fn probe_alias_cubemap_gradient(
    dev: &ID3D12Device,
    label: &str,
    w: u64,
    h: u32,
    faces: u16,
    uav_res: &ID3D12Resource,
    srv_res: &ID3D12Resource,
) -> (u32, Vec<(u32, u32, u32, u32, u32, u32)>) {
    let rs = make_root_sig_2_table(dev, false);
    let hlsl_write = format!(
        "RWTexture2DArray<uint> dst : register(u0);
         [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
             if (id.x < {w}u && id.y < {h}u && id.z < {faces}u) {{
                 uint r = ((id.x + id.z * 29u) & 255u) + 1u;
                 uint g = ((id.y + id.z * 43u) & 255u) + 1u;
                 uint b = ((id.z & 7u) * 32u + ((id.x ^ id.y) & 31u)) + 1u;
                 dst[id] = (16u << 27) | (b << 18) | (g << 9) | r;
             }}
         }}"
    );
    let hlsl_read = format!(
        "Texture2DArray<float4> src : register(t0);
         RWStructuredBuffer<uint> outbuf : register(u1);
         [numthreads(8,8,1)] void main(uint3 id : SV_DispatchThreadID) {{
             if (id.x < {w}u && id.y < {h}u && id.z < {faces}u) {{
                 float4 v = src.Load(int4(id.x, id.y, id.z, 0));
                 uint gr = (uint)round(v.x * 256.0f);
                 uint gg = (uint)round(v.y * 256.0f);
                 uint gb = (uint)round(v.z * 256.0f);
                 uint er = ((id.x + id.z * 29u) & 255u) + 1u;
                 uint eg = ((id.y + id.z * 43u) & 255u) + 1u;
                 uint eb = ((id.z & 7u) * 32u + ((id.x ^ id.y) & 31u)) + 1u;
                 if (gr != er || gg != eg || gb != eb) {{
                     uint idx;
                     InterlockedAdd(outbuf[0], 1u, idx);
                     if (idx < 8u) {{
                         uint base = 1u + idx * 6u;
                         outbuf[base + 0] = id.x; outbuf[base + 1] = id.y; outbuf[base + 2] = id.z;
                         outbuf[base + 3] = gr;   outbuf[base + 4] = gg;   outbuf[base + 5] = gb;
                     }}
                 }}
             }}
         }}"
    );
    let dxil_w = dxc::compile(&hlsl_write, "main", "cs_6_0", &[]).expect("compile cube write");
    let dxil_r = dxc::compile(&hlsl_read, "main", "cs_6_0", &[]).expect("compile cube read");
    let pso_w = make_pso(dev, &rs, &dxil_w, false);
    let pso_r = make_pso(dev, &rs, &dxil_r, false);

    let out_words = 1 + 8 * 6;
    let buf_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (out_words * 4) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let out_gpu = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        &buf_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );
    let up_desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..buf_desc };
    let zero_up = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        &up_desc,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        false,
    );
    let mut zptr: *mut c_void = std::ptr::null_mut();
    zero_up.Map(0, None, Some(&mut zptr)).expect("map zero");
    std::ptr::write_bytes(zptr as *mut u8, 0, out_words * 4);
    zero_up.Unmap(0, None);
    let out_rb = raw_create_committed(
        dev,
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        &up_desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        false,
    );

    let heap = raw_create_heap(
        dev,
        &D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        },
        false,
    );
    let step = raw_desc_stride(dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, false);
    let h0 = heap.GetCPUDescriptorHandleForHeapStart();
    let h1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0.ptr + step };
    let h2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h0.ptr + 2 * step };

    let uav0 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                MipSlice: 0,
                FirstArraySlice: 0,
                ArraySize: faces as u32,
                PlaneSlice: 0,
            },
        },
    };
    raw_create_uav(dev, uav_res, &uav0, h0, false);

    let mut uav1 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    uav1.Anonymous.Buffer = D3D12_BUFFER_UAV {
        FirstElement: 0,
        NumElements: out_words as u32,
        StructureByteStride: 4,
        ..Default::default()
    };
    raw_create_uav(dev, &out_gpu, &uav1, h1, false);

    let srv0 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                FirstArraySlice: 0,
                ArraySize: faces as u32,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    raw_create_srv(dev, srv_res, &srv0, h2, false);

    let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, false);
    let alloc = raw_create_allocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let list = raw_create_list(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, false);

    list.CopyResource(&out_gpu, &zero_up);
    let mut pre: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(1 + faces as usize);
    pre.push(make_transition_barrier(
        &out_gpu,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ));
    for f in 0..faces as u32 {
        pre.push(make_transition_barrier(
            uav_res,
            f,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }
    list.ResourceBarrier(&pre);
    release_barriers(&mut pre);

    list.SetDescriptorHeaps(&[Some(heap.clone())]);
    list.SetComputeRootSignature(&rs);
    list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
    list.SetPipelineState(&pso_w);
    list.Dispatch((w as u32).div_ceil(8), h.div_ceil(8), faces as u32);

    let mut mid: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(1 + faces as usize);
    mid.push(make_uav_barrier(uav_res));
    for f in 0..faces as u32 {
        mid.push(make_transition_barrier(
            srv_res,
            f,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));
    }
    list.ResourceBarrier(&mid);
    release_barriers(&mut mid);

    list.SetPipelineState(&pso_r);
    list.Dispatch((w as u32).div_ceil(8), h.div_ceil(8), faces as u32);

    let mut post = [
        make_transition_barrier(
            &out_gpu,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ),
        make_transition_barrier(
            srv_res,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        ),
    ];
    list.ResourceBarrier(&post);
    release_barriers(&mut post);
    list.CopyResource(&out_rb, &out_gpu);
    run_and_wait(dev, &q, &list);

    let mut ptr: *mut c_void = std::ptr::null_mut();
    out_rb.Map(0, None, Some(&mut ptr)).expect("map out");
    let mut raw = vec![0u32; out_words];
    std::ptr::copy_nonoverlapping(ptr as *const u32, raw.as_mut_ptr(), out_words);
    out_rb.Unmap(0, None);
    let mismatches = raw[0];
    let mut samples = Vec::new();
    for i in 0..mismatches.min(8) as usize {
        let b = 1 + i * 6;
        samples.push((raw[b], raw[b + 1], raw[b + 2], raw[b + 3], raw[b + 4], raw[b + 5]));
    }
    eprintln!(
        "GRADIENT_CUBE [{label}] ({w}x{h}x{faces}): mismatches={mismatches}/{} samples={samples:?}",
        w * h as u64 * faces as u64
    );
    (mismatches, samples)
}

/// Live GPU regression test for multi-subresource single-resource castable aliasing:
/// - 2D 2048x120x1 mips=4 `R32_UINT` UAV -> `R9G9B9E5_SHAREDEXP` SRV across ALL 4 mips;
/// - 2D 128x128x6 and 64x64x6 cubemaps `R32_UINT` UAV -> `R9G9B9E5_SHAREDEXP` SRV across ALL 6 faces;
/// - Per-subresource + `ALL_SUBRESOURCES` barrier reconciliation, split-subresource Direct `Close()`
///   compute-legality normalization on a real COMPUTE command list, and real GPU execution of a
///   per-subresource submit-time fixup batch.
#[test]
fn gpu_vram_castable_multisub_mip4_and_cubemap_end_to_end() {
    if runner::adapter().is_err() || dxc::location().is_err() {
        runner::skip_test("no GPU or DXC");
        return;
    }
    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runner_luid = unsafe { runner::device().expect("runner device").GetAdapterLuid() };
    let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory4 =
        unsafe { windows::Win32::Graphics::Dxgi::CreateDXGIFactory1() }.expect("dxgi factory");
    let adapter: windows::Win32::Graphics::Dxgi::IDXGIAdapter =
        unsafe { factory.EnumAdapterByLuid(runner_luid) }.expect("enum adapter by luid");
    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
        return;
    }
    let dev = dev.unwrap();
    if !tier2(&dev) || !unsafe { relaxed_format_casting_supported(&dev) } {
        return;
    }
    unsafe {
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
    }
    let dev_raw = dev.as_raw();
    let iid = &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID;

    let make_x_desc = |w: u64, h: u32, array: u16, mips: u16, fmt: DXGI_FORMAT, flags: u32| -> [u8; 0x38] {
        let mut x = [0u8; 0x38];
        x[0..4].copy_from_slice(&(D3D12_RESOURCE_DIMENSION_TEXTURE2D.0 as u32).to_le_bytes());
        x[0x10..0x18].copy_from_slice(&w.to_le_bytes());
        x[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
        x[0x1C..0x1E].copy_from_slice(&array.to_le_bytes());
        x[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
        x[0x20..0x24].copy_from_slice(&(fmt.0 as u32).to_le_bytes());
        x[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        x[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
        x
    };

    unsafe {
        let sync_pages = |dev: &ID3D12Device| {
            let q = raw_create_queue(dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, true);
            before_execute(&q);
            let fence: ID3D12Fence = super::super::super::title_textures::own_work(|| dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)).expect("sync fence");
            let ev = CreateEventA(None, false, false, None).expect("sync ev");
            q.Signal(&fence, 1).expect("sync sig");
            fence.SetEventOnCompletion(1, ev).expect("sync evc");
            WaitForSingleObject(ev, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
        };

        // 1. Multi-mip 2048x120x1 mips=4 radiance/GI atlas (R32_UINT UAV -> R9G9B9E5_SHAREDEXP SRV).
        {
            let va = 0x7300_0000usize;
            let x_uav = make_x_desc(2048, 120, 1, 4, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32);
            let x_srv = make_x_desc(2048, 120, 1, 4, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 0);
            let (mut raw_uav, mut raw_srv) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_u = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_uav.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_uav,
            );
            assert!(hr_u >= 0 && !raw_uav.is_null(), "2048x120 mips=4 UAV create failed {hr_u:#x}");
            let uav = ID3D12Resource::from_raw(raw_uav);

            let hr_s = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_srv.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_srv,
            );
            assert!(hr_s >= 0 && !raw_srv.is_null(), "2048x120 mips=4 SRV alias create failed {hr_s:#x}");
            let srv_alias = ID3D12Resource::from_raw(raw_srv);
            let ukey = uav.as_raw() as usize;
            let skey = srv_alias.as_raw() as usize;

            let got = srv_alias.GetDesc();
            assert_eq!((got.Width, got.Height, got.DepthOrArraySize, got.MipLevels), (2048, 120, 1, 4));
            assert_eq!(got.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP);
            assert_eq!(castable_primary_raw_or_self(skey), ukey);
            assert!(is_multisub_castable_alias(skey) && is_multisub_castable_alias(ukey));
            assert!(is_castable_alias_or_primary(skey) && is_castable_alias_or_primary(ukey));
            let real_srv = materialized_resource(skey).expect("4-mip alias must resolve to primary");
            assert_eq!(real_srv.as_raw(), uav.as_raw());

            // Verify NULL & UNKNOWN-format SRV descriptors succeed on the 4-mip castable alias.
            let view_h = raw_create_heap(
                &dev,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                },
                true,
            );
            let inc = raw_desc_stride(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, true);
            let b0 = view_h.GetCPUDescriptorHandleForHeapStart();
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), std::ptr::null(), b0.ptr as u64);
            let unk_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 4, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                },
            };
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), &unk_srv, (b0.ptr + inc) as u64);
            assert!(dev.GetDeviceRemovedReason().is_ok(), "4-mip alias SRVs must succeed");

            sync_pages(&dev);
            let (mismatches, _) = probe_alias_multimip_gradient(&dev, "PROD_2D_2048x120_MIP4", 2048, 120, 4, &uav, &real_srv);
            assert_eq!(mismatches, 0, "2048x120 mips=4 single-resource castable alias must have 0 mismatches across all 4 mips");

            // Real GPU submit-time per-subresource fixup test:
            // List A transitions mip 0: COMMON -> UAV (leaving mips 1..3 in COMMON);
            // List B was recorded in parallel expecting ALL_SUBRESOURCES: COMMON -> NPSR.
            // `prepare_castable_submit_batch` must interleave a fixup transitioning mip 0: UAV -> COMMON
            // right between List A and List B, executing cleanly on the real GPU.
            let q = raw_create_queue(&dev, &D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }, true);
            let alloc_a = raw_create_allocator(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
            let alloc_b = raw_create_allocator(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
            let list_a = raw_create_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_a, true);
            let list_b = raw_create_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_b, true);
            let mut ba = [make_transition_barrier(&uav, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
            list_a.ResourceBarrier(&ba);
            release_barriers(&mut ba);
            list_a.Close().unwrap();
            let mut bb = [make_transition_barrier(
                &uav,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )];
            list_b.ResourceBarrier(&bb);
            release_barriers(&mut bb);
            list_b.Close().unwrap();

            let (prim_arc, _, _) = castable_barrier_target(ukey).expect("4-mip primary tracked");
            prim_arc.store_record_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0);
            prim_arc.store_exec_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0);
            let (mut st_a, mut sp_a, mut tr_a) = (HashMap::new(), HashMap::new(), Vec::new());
            let (mut st_b, mut sp_b, mut tr_b) = (HashMap::new(), HashMap::new(), Vec::new());
            let _ = reconcile_castable_transition(ukey, 0, 0, 8, 0, true, &mut st_a, &mut sp_a, &mut tr_a);
            prim_arc.store_record_state(D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0);
            let _ = reconcile_castable_transition(skey, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0x40, 0, true, &mut st_b, &mut sp_b, &mut tr_b);
            let orig = [list_a.as_raw(), list_b.as_raw()];
            let batch = prepare_castable_submit_batch(q.as_raw(), &orig, &[tr_a, tr_b]);
            let exec_slice = batch.lists_to_execute(&orig);
            assert_eq!(exec_slice.len(), 3, "split-subresource fixup must be inserted between list A and list B");
            assert_eq!(exec_slice[0], orig[0]);
            assert_eq!(exec_slice[2], orig[1]);
            let cmd_lists: Vec<Option<ID3D12CommandList>> = exec_slice
                .iter()
                .map(|p| ID3D12CommandList::from_raw_borrowed(p).cloned())
                .collect();
            q.ExecuteCommandLists(&cmd_lists);
            batch.commit_and_retire(q.as_raw());
            let fence: ID3D12Fence = super::super::super::title_textures::own_work(|| dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)).unwrap();
            q.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            assert!(dev.GetDeviceRemovedReason().is_ok(), "multi-mip fixup batch must succeed on GPU");
            for m in 0..4u32 {
                assert_eq!(prim_arc.load_exec_state(m), 0x40, "mip {m} exec_state must reach NPSR");
            }
            drop(real_srv);
            drop(srv_alias);
            drop(uav);
        }

        // 2. Cubemaps 128x128x6 and 64x64x6 (R32_UINT UAV -> R9G9B9E5_SHAREDEXP SRV across all 6 faces).
        for (label, va, side, flags) in [
            (
                "PROD_CUBE_128x128x6",
                0x7340_0000usize,
                128u64,
                (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) as u32,
            ),
            (
                "PROD_CUBE_64x64x6",
                0x7360_0000usize,
                64u64,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32,
            ),
        ] {
            let x_uav = make_x_desc(side, side as u32, 6, 1, DXGI_FORMAT_R32_UINT, flags);
            let x_srv = make_x_desc(side, side as u32, 6, 1, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, 0);
            let (mut raw_uav, mut raw_srv) = (std::ptr::null_mut(), std::ptr::null_mut());
            let hr_u = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_uav.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_uav,
            );
            assert!(hr_u >= 0 && !raw_uav.is_null(), "{label}: UAV create failed {hr_u:#x}");
            let uav = ID3D12Resource::from_raw(raw_uav);

            let hr_s = super::super::super::device_x::create_placed_resource_x(
                dev_raw, va as u64, x_srv.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), iid, &mut raw_srv,
            );
            assert!(hr_s >= 0 && !raw_srv.is_null(), "{label}: alias create failed {hr_s:#x}");
            let srv_alias = ID3D12Resource::from_raw(raw_srv);
            let ukey = uav.as_raw() as usize;
            let skey = srv_alias.as_raw() as usize;

            let got = srv_alias.GetDesc();
            assert_eq!((got.Width, got.Height, got.DepthOrArraySize, got.MipLevels), (side, side as u32, 6, 1), "{label}: alias desc");
            assert_eq!(got.Format, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, "{label}: alias format");
            assert_eq!(castable_primary_raw_or_self(skey), ukey);
            assert!(is_multisub_castable_alias(skey) && is_multisub_castable_alias(ukey));
            assert!(is_castable_alias_or_primary(skey) && is_castable_alias_or_primary(ukey));
            let real_srv = materialized_resource(skey).expect("cubemap alias must resolve to primary");
            assert_eq!(real_srv.as_raw(), uav.as_raw());

            // Verify NULL, TEXTURE2DARRAY, and TEXTURECUBE SRV views on the alias handle.
            let view_h = raw_create_heap(
                &dev,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 3,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                },
                true,
            );
            let inc = raw_desc_stride(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, true);
            let b0 = view_h.GetCPUDescriptorHandleForHeapStart();
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), std::ptr::null(), b0.ptr as u64);
            let arr_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        FirstArraySlice: 0,
                        ArraySize: 6,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), &arr_srv, (b0.ptr + inc) as u64);
            let cube_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 },
                },
            };
            super::super::super::real::dev_create_srv_x(dev_raw, srv_alias.as_raw(), &cube_srv, (b0.ptr + 2 * inc) as u64);
            assert!(dev.GetDeviceRemovedReason().is_ok(), "{label}: cubemap alias SRVs must succeed");

            sync_pages(&dev);
            let (mismatches, _) = probe_alias_cubemap_gradient(&dev, label, side, side as u32, 6, &uav, &real_srv);
            assert_eq!(mismatches, 0, "{label}: cubemap single-resource castable alias must have 0 mismatches across all 6 faces");

            // On the RT|UAV 128x128x6 cubemap, verify split Direct Close -> expanded per-face Compute Close() succeeds on real GPU!
            if side == 128 {
                let (mut d_st, mut d_sp, mut d_tr) = (HashMap::new(), HashMap::new(), Vec::new());
                let _ = reconcile_castable_transition_expanded(ukey, 0, 0, D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32, 0, true, &mut d_st, &mut d_sp, &mut d_tr);
                let _ = reconcile_castable_transition_expanded(skey, 1, 0, 0xC0, 0, true, &mut d_st, &mut d_sp, &mut d_tr);
                let _ = reconcile_castable_transition_expanded(ukey, 2, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, 0, true, &mut d_st, &mut d_sp, &mut d_tr);
                let close_barriers = finalize_castable_direct_close(&mut d_st, &d_sp, &mut d_tr);
                assert_eq!(close_barriers.len(), 2, "split cubemap Direct Close must emit 2 per-face rest barriers");

                let c_alloc = raw_create_allocator(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
                let c_list = raw_create_list(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE, &c_alloc, true);
                let (mut c_st, mut c_sp, mut c_tr) = (HashMap::new(), HashMap::new(), Vec::new());
                let c_act = reconcile_castable_transition_expanded(
                    skey,
                    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    0x8,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32,
                    0,
                    false,
                    &mut c_st,
                    &mut c_sp,
                    &mut c_tr,
                );
                let CastableBarrierExpandedAction::EmitMany { transitions, need_uav_flush, .. } = c_act else {
                    panic!("expected expanded EmitMany on heterogeneous cubemap compute transition, got {c_act:?}");
                };
                assert!(need_uav_flush, "transitioning face 2 out of UAV must request UAV flush");
                assert_eq!(
                    transitions,
                    vec![
                        (0, 0, 0x40),
                        (1, 0, 0x40),
                        (2, 8, 0x40),
                        (3, 0, 0x40),
                        (4, 0, 0x40),
                        (5, 0, 0x40),
                    ]
                );
                let mut cb: Vec<D3D12_RESOURCE_BARRIER> = transitions
                    .into_iter()
                    .map(|(sub_idx, before, after)| {
                        make_transition_barrier(
                            &uav,
                            sub_idx,
                            D3D12_RESOURCE_STATES(before as i32),
                            D3D12_RESOURCE_STATES(after as i32),
                        )
                    })
                    .collect();
                c_list.ResourceBarrier(&cb);
                release_barriers(&mut cb);
                assert!(c_list.Close().is_ok(), "cubemap compute list Close() must succeed without E_INVALIDARG");
            }

            drop(real_srv);
            drop(srv_alias);
            drop(uav);
        }
    }
}
