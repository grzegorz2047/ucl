//! Opt-in native GPU witness for the two placed-buffer descriptor paths.
//! The registration models a title prefix. All clears, SRV reads and dispatches are real.
use super::*;
use crate::gpu::recomp::{dxc, pso};

const POSITIVE: usize = START + 0x200;
const GROUPS: usize = 19 * 7;
const STRIDE: usize = 160;
const WORDS: usize = 4 * STRIDE;
const MARK: usize = 8;
const SHADER: &str = r#"
cbuffer Select : register(b0) { uint row; };
RWByteAddressBuffer result : register(u0);
ByteAddressBuffer source : register(t0);
[RootSignature("RootConstants(num32BitConstants=1,b0), UAV(u0), DescriptorTable(SRV(t0))")]
[numthreads(1,1,1)]
void main(uint3 gid : SV_GroupID) {
    if (row == 0) {
        result.Store4(32, source.Load4(0));
        result.Store4(48, source.Load4(16));
        return;
    }
    uint addr = 4 * (160 * row + 8);
    uint old;
    result.InterlockedAdd(addr, 1, old);
    if (gid.x >= 19 || gid.y >= 7 || gid.z != 0) {
        result.InterlockedAdd(addr + 4, 1, old);
        return;
    }
    result.InterlockedAdd(addr + 8 + 4 * (gid.y * 19 + gid.x), 1, old);
}
"#;

fn switch(key: &str) -> bool {
    match std::env::var(key).as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => panic!("missing explicit 0 or 1 for {key}"),
    }
}

struct Data {
    up: ID3D12Resource,
    gpu: ID3D12Resource,
    readback: ID3D12Resource,
    expected: Vec<u32>,
}

impl Data {
    unsafe fn new(dev: &ID3D12Device, expected: Vec<u32>) -> Self {
        let n = 4 * expected.len();
        let up = buffer(dev, n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let gpu = buffer(dev, n, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        let readback = buffer(dev, n, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(expected.as_ptr(), p.cast(), expected.len());
        up.Unmap(0, None);
        Self {
            up,
            gpu,
            readback,
            expected,
        }
    }

    unsafe fn prepare(&self, list: &ID3D12GraphicsCommandList) {
        list.CopyResource(&self.gpu, &self.up);
        transition(
            list,
            &self.gpu,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
    }

    unsafe fn finish(&self, list: &ID3D12GraphicsCommandList, state: D3D12_RESOURCE_STATES) {
        transition(list, &self.gpu, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.CopyResource(&self.readback, &self.gpu);
    }

    unsafe fn read(&self) -> Vec<u32> {
        let mut p = std::ptr::null_mut();
        self.readback.Map(0, None, Some(&mut p)).unwrap();
        let v = std::slice::from_raw_parts(p.cast::<u32>(), self.expected.len()).to_vec();
        self.readback.Unmap(0, None);
        v
    }
}

struct Case {
    typed: bool,
    delta: usize,
    args: Data,
    result: Data,
}

impl Drop for Case {
    fn drop(&mut self) {
        let raw = self.args.gpu.as_raw() as usize;
        real::set_test_console_buffer(raw, None);
        real::set_test_buffer_delta(raw, None);
    }
}

fn addresses(delta: usize) -> [usize; 3] {
    [START + delta, START, POSITIVE + delta]
}

unsafe fn setup_case(dev: &ID3D12Device, typed: bool, delta: usize) -> Case {
    let mut args = vec![PATTERN; (delta + GUEST) / 4];
    // Distinct guard words identify the actual SRV even when the triples coincide.
    for at in addresses(delta) {
        assert_eq!(at % 16, 0);
        let i = at / 4;
        args[i - 4] = 0x1000_0000 | at as u32;
        args[i..i + N].copy_from_slice(&[19, 7, 1]);
        args[i + N] = 0x2000_0000 | at as u32;
    }
    let mut result = vec![PATTERN; WORDS];
    for row in 1..=3 {
        let p = row * STRIDE + MARK;
        result[p..p + 2 + GROUPS].fill(0);
    }
    let case = Case {
        typed,
        delta,
        args: Data::new(dev, args),
        result: Data::new(dev, result),
    };
    let raw = case.args.gpu.as_raw() as usize;
    real::set_test_console_buffer(raw, Some((0x13_7d15_0000 + delta, GUEST)));
    real::set_test_buffer_delta(raw, Some(delta as u64));
    case
}

fn check(got: &[u32], want: &[u32], name: &str) {
    assert_eq!(got.len(), want.len());
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!("{name} mismatch at byte {:#x} got {:#x} expected {:#x}", 4 * i, got[i], want[i]);
    }
}

#[test]
#[ignore = "native ExecuteIndirect and UAV/SRV readback, one dedicated process per flag pair"]
fn gpu_execute_indirect_after_buffer_clear() {
    assert!(switch("UCL_SAMPLE_BUFFER_WITNESS"));
    let uav = switch("UCL_BUFFER_UAV_DELTA");
    let srv = switch("UCL_BUFFER_SRV_DELTA");
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let card = adapter::create_device(&factory, &adapter::hardware(&factory)).unwrap();
        assert!(!card.warp);
        let dev = card.device;
        let luid = dev.GetAdapterLuid();
        let dxil = dxc::compile(SHADER, "main", "cs_6_0", &[]).unwrap();
        let root: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).unwrap();
        let pipeline: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            })
            .unwrap();
        // Production dispatch-only signature: one DISPATCH, stride 12, no count buffer.
        let sig = pso::dispatch_command_signature(&dev).unwrap();
        let q: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let make_heap = |flags| -> ID3D12DescriptorHeap {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: (4 * OFFSETS.len()) as u32,
                Flags: flags,
                NodeMask: 0,
            })
            .unwrap()
        };
        let cpu = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE);
        let visible = make_heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
        let step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let mut cases = Vec::new();
        for typed in [false, true] {
            for delta in OFFSETS {
                cases.push(setup_case(&dev, typed, delta));
            }
        }
        let device = real::PreparedDevice::new(dev.clone());
        list.SetDescriptorHeaps(&[Some(visible.clone())]);
        let read_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        for (i, c) in cases.iter().enumerate() {
            let buffer = &c.args.gpu;
            let raw = buffer.as_raw();
            assert_eq!(real::buffer_delta(raw as usize), c.delta as u64);
            assert_eq!(buffer.GetDesc().Width, (GUEST + c.delta) as u64);
            let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Format: if c.typed { DXGI_FORMAT_R32_UINT } else { DXGI_FORMAT_R32_TYPELESS },
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: (START / 4) as u64,
                        NumElements: N as u32,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: if c.typed {
                            D3D12_BUFFER_UAV_FLAG_NONE
                        } else {
                            D3D12_BUFFER_UAV_FLAG_RAW
                        },
                    },
                },
            };
            let s = D3D12_SHADER_RESOURCE_VIEW_DESC {
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Format: DXGI_FORMAT_R32_TYPELESS,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: (START / 4 - 4) as u64,
                        NumElements: 8,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let offset = 2 * i * step;
            let ch = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.GetCPUDescriptorHandleForHeapStart().ptr + offset,
            };
            let vh = visible.GetCPUDescriptorHandleForHeapStart().ptr + offset;
            let gh = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: visible.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
            };
            for at in [ch.ptr, vh] {
                dev_create_uav_checked_x(device.raw() as *mut _, raw, std::ptr::null_mut(), &d, at as u64);
            }
            real::dev_create_srv_x(device.raw() as *mut _, raw, &s, (vh + step) as u64);
            assert_eq!(d.Anonymous.Buffer.FirstElement, (START / 4) as u64);
            assert_eq!(s.Anonymous.Buffer.FirstElement, (START / 4 - 4) as u64);
            c.args.prepare(&list);
            c.result.prepare(&list);
            list.ClearUnorderedAccessViewUint(gh, ch, buffer, &[0; 4], &[]);
            transition(&list, buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read_state);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pipeline);
            list.SetComputeRootUnorderedAccessView(1, c.result.gpu.GetGPUVirtualAddress());
            list.SetComputeRootDescriptorTable(2, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gh.ptr + step as u64 });
            list.SetComputeRoot32BitConstant(0, 0, 0);
            list.Dispatch(1, 1, 1);
            // The dispatches write disjoint rows. Each reads only one explicitly
            // initialized triple, either the original bounded grid or zeros.
            for (slot, at) in addresses(c.delta).into_iter().enumerate() {
                assert_eq!(&c.args.expected[at / 4..at / 4 + N], &[19, 7, 1]);
                list.SetComputeRoot32BitConstant(0, (slot + 1) as u32, 0);
                list.ExecuteIndirect(&sig, 1, buffer, at as u64, None::<&ID3D12Resource>, 0);
            }
            c.args.finish(&list, read_state);
            c.result.finish(&list, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        list.Close().unwrap();
        q.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        q.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, &dev, None, 10000).unwrap();
        dev.GetDeviceRemovedReason().unwrap();
        for c in &mut cases {
            let args = c.args.read();
            let result = c.result.read();
            let cleared = (START + if uav { c.delta } else { 0 }) / 4;
            c.args.expected[cleared..cleared + N].fill(0);
            let first = (START + if srv { c.delta } else { 0 }) / 4 - 4;
            c.result.expected[MARK..MARK + 8].copy_from_slice(&c.args.expected[first..first + 8]);
            for (i, at) in addresses(c.delta).into_iter().enumerate() {
                let row = (i + 1) * STRIDE + MARK;
                if at / 4 != cleared {
                    c.result.expected[row] = GROUPS as u32;
                    c.result.expected[row + 2..row + 2 + GROUPS].fill(1);
                }
            }
            eprintln!("buffer-witness uav={uav} srv={srv} luid={:08x}{:08x} typed={} delta={} target={} low={} positive={} srv_x={} srv_y={} srv_z={} srv_cookie={:#x}",
                luid.HighPart as u32,luid.LowPart,c.typed,c.delta,result[STRIDE+MARK],result[2*STRIDE+MARK],result[3*STRIDE+MARK],
                result[MARK+4], result[MARK+5],result[MARK+6],result[MARK]);
            check(&args, &c.args.expected, "arguments and guards");
            check(&result, &c.result.expected, "SRV, per-group counts and guards");
        }
        dev.GetDeviceRemovedReason().unwrap();
        drop(cases);
        drop(device);
    }
}
