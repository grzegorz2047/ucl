#![cfg(feature = "t-recomp")]
use std::ffi::c_void;
use std::sync::Mutex;

use super::{
    chain_commands_bytes, chain_r0_count_offset, chain_slab_parameter, chain_tail_offset,
    chain_whole_count_offset, dispatch_slabs, record_dispatch_chain,
    record_dispatch_chain_indirect, record_dispatch_chain_indirect_r1,
    record_dispatch_chain_slabs, record_indirect_slicer, record_indirect_slicer_bound,
    record_indirect_slicer_count_with, record_indirect_slicer_with, ChainSlabBinding,
    CHAIN_COMMAND_BYTES, CHAIN_COUNT_TAIL_BYTES, CHAIN_DISPATCH_AT, CHAIN_R0_COUNT_OFFSET,
    CHAIN_ROUND_COUNT_AT, CHAIN_TAIL_DISPATCH_BYTES, CHAIN_WHOLE_COUNT_OFFSET,
};
use windows::core::Interface;
use windows::Win32::Foundation::E_NOINTERFACE;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
    D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_CBV, ID3D12CommandSignature, ID3D12GraphicsCommandList,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

#[test]
fn each_stage_s_static_samplers_start_at_register_zero() {
    use super::stage_static_samplers;
    use windows::Win32::Graphics::Direct3D12::{D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_PIXEL, D3D12_SHADER_VISIBILITY_VERTEX};
    let s = |k: u32| ([k, 0, 0, 0], false);
    let layout = |samplers: &[_], vs| stage_static_samplers(samplers, vs).iter().map(|d| (d.ShaderRegister, d.RegisterSpace, d.ShaderVisibility)).collect::<Vec<_>>();
    let (all, vertex, pixel) = (D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL);
    // one stage's only (a compute pipeline, a PS or VS alone): as before, seen by all stages
    assert_eq!(layout(&[s(1), s(2)], 0), [(0, 1, all), (1, 1, all)]);
    assert_eq!(layout(&[s(1), s(2)], 2), [(0, 1, all), (1, 1, all)]);
    // both stages': the PS's at the registers it was translated for with `sampler_base` 0
    assert_eq!(layout(&[s(1), s(2), s(3)], 2), [(0, 1, vertex), (1, 1, vertex), (0, 1, pixel)]);
    assert_eq!(layout(&[s(1), s(2), s(3)], 1), [(0, 1, vertex), (0, 1, pixel), (1, 1, pixel)]);
}

#[test]
fn direct_mesh_static_samplers_split_between_mesh_and_pixel_visibility() {
    use super::stage_mesh_static_samplers;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let s = |k: u32| ([k, 0, 0, 0], false);
    let layout = |samplers: &[_], ms| {
        stage_mesh_static_samplers(samplers, ms)
            .iter()
            .map(|d| (d.ShaderRegister, d.RegisterSpace, d.ShaderVisibility))
            .collect::<Vec<_>>()
    };
    let (all, mesh, pixel) = (
        D3D12_SHADER_VISIBILITY_ALL,
        D3D12_SHADER_VISIBILITY_MESH,
        D3D12_SHADER_VISIBILITY_PIXEL,
    );
    assert_eq!(layout(&[s(1), s(2)], 0), [(0, 1, all), (1, 1, all)]);
    assert_eq!(layout(&[s(1), s(2)], 2), [(0, 1, all), (1, 1, all)]);
    assert_eq!(
        layout(&[s(1), s(2), s(3)], 2),
        [(0, 1, mesh), (1, 1, mesh), (0, 1, pixel)]
    );
}

#[test]
fn direct_and_indirect_chain_slab_parameters_have_distinct_abis() {
    let direct = chain_slab_parameter(ChainSlabBinding::RootConstants);
    let indirect = chain_slab_parameter(ChainSlabBinding::RootCbv);
    assert_eq!(direct.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
    assert_eq!(indirect.ParameterType, D3D12_ROOT_PARAMETER_TYPE_CBV);
    unsafe {
        assert_eq!(direct.Anonymous.Constants.ShaderRegister, 0);
        assert_eq!(direct.Anonymous.Constants.RegisterSpace, 2);
        assert_eq!(direct.Anonymous.Constants.Num32BitValues, 8);
        assert_eq!(indirect.Anonymous.Descriptor.ShaderRegister, 0);
        assert_eq!(indirect.Anonymous.Descriptor.RegisterSpace, 2);
        assert_eq!(indirect.Anonymous.Descriptor.Flags, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE);
    }
}

#[test]
fn indirect_whole_arguments_follow_aligned_piece_commands() {
    for rounds in [1, 16, 1024] {
        let tail = chain_tail_offset(rounds);
        assert_eq!(tail, u64::from(rounds * CHAIN_COMMAND_BYTES));
        assert_eq!(tail % 256, 0);
        assert_eq!(CHAIN_DISPATCH_AT, 32);
        assert_eq!(CHAIN_ROUND_COUNT_AT, 48);
    }
}

#[test]
fn slabs_cover_a_dispatch_once_within_their_size() {
    for grid in [[1, 1, 1], [2, 3, 2], [240, 135, 1], [65_535, 2, 1], [5, 1, 7]] {
        for most in [0, 1, 3, 239, 240, 1000, u64::MAX] {
            let slabs = dispatch_slabs(grid, most);
            let groups = |s: [u32; 3]| s.into_iter().map(u64::from).product::<u64>();
            assert_eq!(slabs.iter().map(|s| groups(s.1)).sum::<u64>(), groups(grid), "{grid:?} {most}");
            assert!(slabs.iter().all(|s| groups(s.1) <= most.max(1)), "{grid:?} {most}");
            for (o, n) in &slabs {
                assert!((0..3).all(|k| n[k] > 0 && o[k] + n[k] <= grid[k]), "{grid:?} {most}");
            }
            let mut firsts: Vec<_> = slabs.iter().map(|s| s.0).collect();
            firsts.sort();
            firsts.dedup();
            assert_eq!(firsts.len(), slabs.len());
            // the first is the largest: the scratch is made for it
            assert!(slabs.iter().all(|s| groups(s.1) <= groups(slabs[0].1)));
        }
    }
    assert_eq!(dispatch_slabs([240, 135, 1], 1400).len(), 27, "five rows of 240 at once");
    assert!(dispatch_slabs([0, 4, 4], 8).is_empty());
}

#[test]
fn split_axes_preserve_single_input_load_and_commands_in_both_slicers() {
    for (plain, stats) in [
        (super::INDIRECT_SLICER, super::INDIRECT_SLICER_STATS),
        (
            super::INDIRECT_SLICER_COUNT,
            super::INDIRECT_SLICER_COUNT_STATS,
        ),
    ] {
        for src in [plain, stats] {
            assert_eq!(src.matches("args.Load").count(), 1);
            assert!(src.contains("uint3 g = min(args.Load3(0), 65535);"));
        }
        let writes = |src: &str| {
            src.lines()
                .filter(|l| l.contains("cmds.Store"))
                .collect::<String>()
        };
        assert_eq!(writes(plain), writes(stats));
        assert!(!plain.contains("zero_mask"));
        assert!(!plain.contains("stats."));
        let probe = "stats.InterlockedAdd(96u + zero_mask * 4u, 1u, prev);";
        assert_eq!(stats.matches(probe).count(), 1);
        assert!(stats.find(probe).unwrap() > stats.rfind("cmds.Store").unwrap());
        for (axis, bit) in [('x', 1), ('y', 2), ('z', 4)] {
            let selector = format!("(g.{axis} == 0u ? {bit}u : 0u)");
            assert!(stats.contains(selector.as_str()));
        }
    }
}

#[test]
fn indirect_slicer_stats_hlsl_compiles_to_valid_dxil() {
    for src in [
        super::INDIRECT_SLICER,
        super::INDIRECT_SLICER_STATS,
        super::INDIRECT_SLICER_COUNT,
        super::INDIRECT_SLICER_COUNT_STATS,
    ] {
        assert!(src.contains("cmds.Store(at + 48, all(n != 0) ? 1u : 0u);"));
        assert!(src.contains("s = max(s, 1u);\n    uint3 c = (g + s - 1) / s;"));
    }
    if super::dxc::location().is_err() {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    }
    let base = super::dxc::compile(super::INDIRECT_SLICER, "main", "cs_6_0", &[])
        .expect("base indirect slicer HLSL compiles");
    let stats = super::dxc::compile(super::INDIRECT_SLICER_STATS, "main", "cs_6_0", &[])
        .expect("stats indirect slicer HLSL compiles");
    assert!(super::dxc::valid_dxil_container(&base));
    assert!(super::dxc::valid_dxil_container(&stats));
    for src in [super::INDIRECT_SLICER_COUNT, super::INDIRECT_SLICER_COUNT_STATS] {
        let bytes = super::dxc::compile(src, "main", "cs_6_0", &[]).expect("count variant");
        assert!(super::dxc::valid_dxil_container(&bytes));
    }
    assert_ne!(base, stats, "stats variant must carry distinct bytecode/root signature");
}

#[test]
fn chain_count_offsets_and_command_bytes_are_aligned_and_disjoint() {
    assert_eq!(CHAIN_TAIL_DISPATCH_BYTES, 12);
    assert_eq!(CHAIN_R0_COUNT_OFFSET, 16);
    assert_eq!(CHAIN_WHOLE_COUNT_OFFSET, 20);
    assert_eq!(CHAIN_COUNT_TAIL_BYTES, 24);
    for rounds in [1u32, 2, 16] {
        let tail = chain_tail_offset(rounds);
        let r0_cnt = chain_r0_count_offset(rounds);
        let whole_cnt = chain_whole_count_offset(rounds);
        assert_eq!(r0_cnt, tail + 16);
        assert_eq!(whole_cnt, tail + 20);
        assert_eq!(r0_cnt % 4, 0);
        assert_eq!(whole_cnt % 4, 0);
        assert!(r0_cnt >= tail + CHAIN_TAIL_DISPATCH_BYTES);
        assert!(whole_cnt >= r0_cnt + 4);
        assert_eq!(chain_commands_bytes(rounds, false), tail + 12);
        assert_eq!(chain_commands_bytes(rounds, true), tail + 24);
        assert!(chain_commands_bytes(rounds, true) >= whole_cnt + 4);
    }
}

#[test]
fn indirect_slicer_count_hlsl_compiles_to_valid_dxil() {
    assert!(super::INDIRECT_SLICER_COUNT.contains("cmds.Store(at + 16, used != 0u ? 1u : 0u);"));
    assert!(super::INDIRECT_SLICER_COUNT.contains("cmds.Store(at + 20, partial ? 1u : 0u);"));
    assert!(super::INDIRECT_SLICER_COUNT_STATS.contains("cmds.Store(at + 16, used != 0u ? 1u : 0u);"));
    assert!(super::INDIRECT_SLICER_COUNT_STATS.contains("cmds.Store(at + 20, partial ? 1u : 0u);"));
    assert!(super::INDIRECT_SLICER_COUNT_STATS.contains("stats.InterlockedAdd(has_whole != 0u ? 8u : 12u, 1u, prev);"));
    if super::dxc::location().is_err() {
        crate::gpu::recomp::runner::skip_test("no DXC");
        return;
    }
    let base = super::dxc::compile(super::INDIRECT_SLICER, "main", "cs_6_0", &[])
        .expect("base indirect slicer HLSL compiles");
    let stats = super::dxc::compile(super::INDIRECT_SLICER_STATS, "main", "cs_6_0", &[])
        .expect("stats indirect slicer HLSL compiles");
    let count = super::dxc::compile(super::INDIRECT_SLICER_COUNT, "main", "cs_6_0", &[])
        .expect("count indirect slicer HLSL compiles");
    let count_stats = super::dxc::compile(super::INDIRECT_SLICER_COUNT_STATS, "main", "cs_6_0", &[])
        .expect("count+stats indirect slicer HLSL compiles");
    assert!(super::dxc::valid_dxil_container(&count));
    assert!(super::dxc::valid_dxil_container(&count_stats));
    assert_ne!(count, base, "count slicer must emit count stores distinct from base slicer");
    assert_ne!(count_stats, stats, "count+stats slicer must differ from base stats slicer");
    assert_ne!(count, count_stats, "count+stats slicer must carry stats root signature/atomics");
}

#[derive(Debug, PartialEq, Eq)]
enum ChainOp {
    RootSig(usize),
    Srv(u32, u64),
    Uav(u32, u64),
    UavNullBarrier,
    TransitionBarrier {
        resource: usize,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
    },
    OtherBarrier,
    Constants(u32, Vec<u32>),
    Bind(usize),
    Dispatch([u32; 3]),
    ExecuteIndirect {
        sig: usize,
        max: u32,
        cmds: usize,
        offset: u64,
        count_buf: usize,
        count_off: u64,
    },
}

#[repr(C)]
struct FakeCom {
    _vt: *const usize,
}

#[repr(C)]
struct FakeResource {
    _vt: *const usize,
    va: u64,
}

#[repr(C)]
struct FakeCommandList {
    _vt: *const usize,
    ops: Mutex<Vec<ChainOp>>,
}

unsafe extern "system" fn fake_qi_nointerface(
    _this: *mut c_void,
    _iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE.0
}

unsafe extern "system" fn fake_get_type_direct(_this: *mut c_void) -> i32 {
    D3D12_COMMAND_LIST_TYPE_DIRECT.0
}

unsafe extern "system" fn fake_ref(_this: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn fake_get_device_fail(
    _this: *mut c_void,
    _iid: *const c_void,
    out: *mut *mut c_void,
) -> i32 {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    crate::util::E_FAIL
}

unsafe extern "system" fn fake_gpu_va(this: *mut c_void) -> u64 {
    (*(this as *const FakeResource)).va
}

unsafe extern "system" fn fake_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    (*(this as *const FakeCommandList))
        .ops
        .lock()
        .unwrap()
        .push(ChainOp::Dispatch([x, y, z]));
}

unsafe extern "system" fn fake_barrier(this: *mut c_void, n: u32, barriers: *const D3D12_RESOURCE_BARRIER) {
    let mut ops = (*(this as *const FakeCommandList)).ops.lock().unwrap();
    for k in 0..n as usize {
        let b = &*barriers.add(k);
        if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV && (*b.Anonymous.UAV).pResource.is_none() {
            ops.push(ChainOp::UavNullBarrier);
        } else if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            let tr = &*b.Anonymous.Transition;
            let resource = tr.pResource.as_ref().map_or(0, |r| r.as_raw() as usize);
            ops.push(ChainOp::TransitionBarrier {
                resource,
                before: tr.StateBefore,
                after: tr.StateAfter,
            });
        } else {
            ops.push(ChainOp::OtherBarrier);
        }
    }
}

unsafe extern "system" fn fake_set_root_sig(this: *mut c_void, rs: *mut c_void) {
    (*(this as *const FakeCommandList))
        .ops
        .lock()
        .unwrap()
        .push(ChainOp::RootSig(rs as usize));
}

unsafe extern "system" fn fake_set_constants(
    this: *mut c_void,
    slot: u32,
    n: u32,
    data: *const u32,
    dest_offset: u32,
) {
    assert_eq!(dest_offset, 0);
    let words = std::slice::from_raw_parts(data, n as usize).to_vec();
    (*(this as *const FakeCommandList))
        .ops
        .lock()
        .unwrap()
        .push(ChainOp::Constants(slot, words));
}

unsafe extern "system" fn fake_set_srv(this: *mut c_void, slot: u32, va: u64) {
    (*(this as *const FakeCommandList))
        .ops
        .lock()
        .unwrap()
        .push(ChainOp::Srv(slot, va));
}

unsafe extern "system" fn fake_set_uav(this: *mut c_void, slot: u32, va: u64) {
    (*(this as *const FakeCommandList))
        .ops
        .lock()
        .unwrap()
        .push(ChainOp::Uav(slot, va));
}

unsafe extern "system" fn fake_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max: u32,
    cmds: *mut c_void,
    offset: u64,
    count_buf: *mut c_void,
    count_off: u64,
) {
    (*(this as *const FakeCommandList))
        .ops
        .lock()
        .unwrap()
        .push(ChainOp::ExecuteIndirect {
            sig: sig as usize,
            max,
            cmds: cmds as usize,
            offset,
            count_buf: count_buf as usize,
            count_off,
        });
}

fn fake_list_vtable() -> [usize; 64] {
    let mut vt = [0usize; 64];
    vt[0] = fake_qi_nointerface as usize;
    vt[1] = fake_ref as usize;
    vt[2] = fake_ref as usize;
    vt[7] = fake_get_device_fail as usize;
    vt[8] = fake_get_type_direct as usize;
    vt[14] = fake_dispatch as usize;
    vt[26] = fake_barrier as usize;
    vt[29] = fake_set_root_sig as usize;
    vt[35] = fake_set_constants as usize;
    vt[39] = fake_set_srv as usize;
    vt[41] = fake_set_uav as usize;
    vt[59] = fake_execute_indirect as usize;
    vt
}

fn fake_res_vtable() -> [usize; 12] {
    let mut vt = [0usize; 12];
    vt[1] = fake_ref as usize;
    vt[2] = fake_ref as usize;
    vt[11] = fake_gpu_va as usize;
    vt
}

#[test]
fn record_dispatch_chain_slabs_matches_wrapper_and_respects_used_flag() {
    let list_vt = fake_list_vtable();
    let res_vt = fake_res_vtable();
    let com_vt = [0usize, fake_ref as usize, fake_ref as usize];

    let fake_list = Box::new(FakeCommandList { _vt: list_vt.as_ptr(), ops: Mutex::new(Vec::new()) });
    let fake_scratch = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000A_BC00 });
    let fake_p0 = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p1 = Box::new(FakeCom { _vt: com_vt.as_ptr() });

    let list_raw = &*fake_list as *const FakeCommandList as *mut c_void;
    let scratch_raw = &*fake_scratch as *const FakeResource as *mut c_void;
    let p0_raw = &*fake_p0 as *const FakeCom as *mut c_void;
    let p1_raw = &*fake_p1 as *const FakeCom as *mut c_void;

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let scratch = ID3D12Resource::from_raw_borrowed(&scratch_raw).unwrap();
        let p0 = ID3D12PipelineState::from_raw_borrowed(&p0_raw).unwrap();
        let p1 = ID3D12PipelineState::from_raw_borrowed(&p1_raw).unwrap();
        let slabs = dispatch_slabs([4, 2, 1], 4);
        assert_eq!(slabs, vec![([0, 0, 0], [4, 1, 1]), ([0, 1, 0], [4, 1, 1])]);

        record_dispatch_chain_slabs(list, &slabs, scratch, false, [p0, p1], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        let from_slabs = std::mem::take(&mut *fake_list.ops.lock().unwrap());

        record_dispatch_chain(list, [4, 2, 1], 4, scratch, false, [p0, p1], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        let from_wrapper = std::mem::take(&mut *fake_list.ops.lock().unwrap());
        assert_eq!(from_slabs, from_wrapper);
        assert_eq!(
            from_slabs,
            vec![
                ChainOp::Uav(6, 0x000A_BC00),
                ChainOp::Constants(7, vec![4, 1, 1, 0, 0, 0, 0, 0]),
                ChainOp::Bind(p0_raw as usize),
                ChainOp::Dispatch([4, 1, 1]),
                ChainOp::UavNullBarrier,
                ChainOp::Constants(7, vec![4, 1, 1, 1, 0, 0, 0, 0]),
                ChainOp::Bind(p1_raw as usize),
                ChainOp::Dispatch([4, 1, 1]),
                ChainOp::UavNullBarrier,
                ChainOp::Constants(7, vec![4, 1, 1, 0, 0, 1, 0, 0]),
                ChainOp::Bind(p0_raw as usize),
                ChainOp::Dispatch([4, 1, 1]),
                ChainOp::UavNullBarrier,
                ChainOp::Constants(7, vec![4, 1, 1, 1, 0, 1, 0, 0]),
                ChainOp::Bind(p1_raw as usize),
                ChainOp::Dispatch([4, 1, 1]),
                ChainOp::UavNullBarrier,
            ]
        );

        // When `used == true`, slab 0 piece 0 also gets a leading UAV(NULL) barrier.
        record_dispatch_chain_slabs(list, &slabs[..1], scratch, true, [p0, p1], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        let used_ops = std::mem::take(&mut *fake_list.ops.lock().unwrap());
        assert_eq!(used_ops[0], ChainOp::Uav(6, 0x000A_BC00));
        assert_eq!(used_ops[1], ChainOp::UavNullBarrier);
        assert_eq!(used_ops.last(), Some(&ChainOp::UavNullBarrier));

        // Empty slabs or empty pieces emit no barriers.
        record_dispatch_chain_slabs(list, &[], scratch, true, [p0, p1], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        assert_eq!(std::mem::take(&mut *fake_list.ops.lock().unwrap()), vec![ChainOp::Uav(6, 0x000A_BC00)]);
    }
}

#[test]
fn record_dispatch_chain_indirect_omits_only_leading_barrier() {
    let list_vt = fake_list_vtable();
    let res_vt = fake_res_vtable();
    let com_vt = [0usize, fake_ref as usize, fake_ref as usize];

    let fake_list = Box::new(FakeCommandList { _vt: list_vt.as_ptr(), ops: Mutex::new(Vec::new()) });
    let fake_scratch = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000D_EF00 });
    let fake_cmds = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000E_0000 });
    let fake_sig = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p0 = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p1 = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p2 = Box::new(FakeCom { _vt: com_vt.as_ptr() });

    let list_raw = &*fake_list as *const FakeCommandList as *mut c_void;
    let scratch_raw = &*fake_scratch as *const FakeResource as *mut c_void;
    let cmds_raw = &*fake_cmds as *const FakeResource as *mut c_void;
    let sig_raw = &*fake_sig as *const FakeCom as *mut c_void;
    let p0_raw = &*fake_p0 as *const FakeCom as *mut c_void;
    let p1_raw = &*fake_p1 as *const FakeCom as *mut c_void;
    let p2_raw = &*fake_p2 as *const FakeCom as *mut c_void;

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let scratch = ID3D12Resource::from_raw_borrowed(&scratch_raw).unwrap();
        let cmds = ID3D12Resource::from_raw_borrowed(&cmds_raw).unwrap();
        let sig = ID3D12CommandSignature::from_raw_borrowed(&sig_raw).unwrap();
        let p0 = ID3D12PipelineState::from_raw_borrowed(&p0_raw).unwrap();
        let p1 = ID3D12PipelineState::from_raw_borrowed(&p1_raw).unwrap();
        let p2 = ID3D12PipelineState::from_raw_borrowed(&p2_raw).unwrap();

        let ei = |offset: u64| ChainOp::ExecuteIndirect {
            sig: sig_raw as usize,
            max: 1,
            cmds: cmds_raw as usize,
            offset,
            count_buf: cmds_raw as usize,
            count_off: offset + CHAIN_ROUND_COUNT_AT,
        };

        record_dispatch_chain_indirect(list, sig, cmds, 2, scratch, [p0, p1, p2], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        let ops = std::mem::take(&mut *fake_list.ops.lock().unwrap());
        let step = u64::from(CHAIN_COMMAND_BYTES);
        assert_eq!(
            ops,
            vec![
                ChainOp::Uav(6, 0x000D_EF00),
                // (r = 0, piece = 0): no redundant leading UAV(NULL) barrier
                ChainOp::Bind(p0_raw as usize),
                ei(0),
                // (r = 0, piece = 1)
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p1_raw as usize),
                ei(0),
                // (r = 0, piece = 2)
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p2_raw as usize),
                ei(0),
                // (r = 1, piece = 0): barrier still separates round 0 from round 1
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p0_raw as usize),
                ei(step),
                // (r = 1, piece = 1)
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p1_raw as usize),
                ei(step),
                // (r = 1, piece = 2)
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p2_raw as usize),
                ei(step),
                // trailing UAV(NULL) drains final piece writes when used == rounds
                ChainOp::UavNullBarrier,
            ]
        );
        let barriers = ops.iter().filter(|op| **op == ChainOp::UavNullBarrier).count();
        assert_eq!(barriers, 2 * 3);

        // Zero rounds or empty pieces still set root UAV 6 and emit no barriers or EIs.
        record_dispatch_chain_indirect(list, sig, cmds, 0, scratch, [p0, p1], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        assert_eq!(std::mem::take(&mut *fake_list.ops.lock().unwrap()), vec![ChainOp::Uav(6, 0x000D_EF00)]);
        let empty: [&ID3D12PipelineState; 0] = [];
        record_dispatch_chain_indirect(list, sig, cmds, 2, scratch, empty, |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        assert_eq!(std::mem::take(&mut *fake_list.ops.lock().unwrap()), vec![ChainOp::Uav(6, 0x000D_EF00)]);
    }
}

#[test]
fn record_indirect_slicer_always_emits_leading_uav_barrier_before_chain() {
    let list_vt = fake_list_vtable();
    let res_vt = fake_res_vtable();
    let com_vt = [0usize, fake_ref as usize, fake_ref as usize];

    let fake_list = Box::new(FakeCommandList { _vt: list_vt.as_ptr(), ops: Mutex::new(Vec::new()) });
    let fake_scratch = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000D_EF00 });
    let fake_cmds = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000E_0000 });
    let fake_rs = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_slicer = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_sig = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p0 = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p1 = Box::new(FakeCom { _vt: com_vt.as_ptr() });

    let list_raw = &*fake_list as *const FakeCommandList as *mut c_void;
    let scratch_raw = &*fake_scratch as *const FakeResource as *mut c_void;
    let cmds_raw = &*fake_cmds as *const FakeResource as *mut c_void;
    let rs_raw = &*fake_rs as *const FakeCom as *mut c_void;
    let slicer_raw = &*fake_slicer as *const FakeCom as *mut c_void;
    let sig_raw = &*fake_sig as *const FakeCom as *mut c_void;
    let p0_raw = &*fake_p0 as *const FakeCom as *mut c_void;
    let p1_raw = &*fake_p1 as *const FakeCom as *mut c_void;

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let scratch = ID3D12Resource::from_raw_borrowed(&scratch_raw).unwrap();
        let cmds = ID3D12Resource::from_raw_borrowed(&cmds_raw).unwrap();
        let rs = ID3D12RootSignature::from_raw_borrowed(&rs_raw).unwrap();
        let slicer = ID3D12PipelineState::from_raw_borrowed(&slicer_raw).unwrap();
        let sig = ID3D12CommandSignature::from_raw_borrowed(&sig_raw).unwrap();
        let p0 = ID3D12PipelineState::from_raw_borrowed(&p0_raw).unwrap();
        let p1 = ID3D12PipelineState::from_raw_borrowed(&p1_raw).unwrap();

        // Failing GetDevice returns Err without recording any partial commands on both
        // `stats = None` (`record_indirect_slicer`) and `stats = Some(..)` (`record_indirect_slicer_with`).
        assert!(record_indirect_slicer(list, 0x000F_0000, 16, 64, cmds, |_| {}).is_err());
        assert!(fake_list.ops.lock().unwrap().is_empty());
        assert!(
            record_indirect_slicer_with(
                list,
                0x000F_0000,
                16,
                64,
                cmds,
                Some((0x000F_9000, true)),
                |_| {},
            )
            .is_err()
        );
        assert!(fake_list.ops.lock().unwrap().is_empty());

        // Every recorded slicer invocation (`stats = None` and `stats = Some(..)`) emits a
        // leading UAV(NULL) barrier before Dispatch(1,1,1) and transitions `cmds` to
        // INDIRECT_ARGUMENT|VERTEX_AND_CONSTANT_BUFFER afterwards.
        let after_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
        for (rounds, most, expected_most) in [(1, 1, 1), (16, u64::MAX, u32::MAX), (0, 1, 1)] {
            record_indirect_slicer_bound(
                list,
                rs,
                slicer,
                0x000F_1234,
                rounds,
                most,
                cmds,
                None,
                |p| {
                    fake_list.ops.lock().unwrap().push(ChainOp::Bind(p.as_raw() as usize));
                },
            );
            let ops = std::mem::take(&mut *fake_list.ops.lock().unwrap());
            assert_eq!(
                ops,
                vec![
                    ChainOp::RootSig(rs_raw as usize),
                    ChainOp::Bind(slicer_raw as usize),
                    ChainOp::Constants(0, vec![rounds, expected_most]),
                    ChainOp::Srv(1, 0x000F_1234),
                    ChainOp::Uav(2, 0x000E_0000),
                    ChainOp::UavNullBarrier,
                    ChainOp::Dispatch([1, 1, 1]),
                    ChainOp::TransitionBarrier {
                        resource: cmds_raw as usize,
                        before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        after: after_state,
                    },
                ],
                "slicer stats=None shape ({rounds}, {most})"
            );

            for has_whole in [false, true] {
                let stats_va = 0x000F_9000u64;
                record_indirect_slicer_bound(
                    list,
                    rs,
                    slicer,
                    0x000F_1234,
                    rounds,
                    most,
                    cmds,
                    Some((stats_va, has_whole)),
                    |p| {
                        fake_list.ops.lock().unwrap().push(ChainOp::Bind(p.as_raw() as usize));
                    },
                );
                let ops = std::mem::take(&mut *fake_list.ops.lock().unwrap());
                assert_eq!(
                    ops,
                    vec![
                        ChainOp::RootSig(rs_raw as usize),
                        ChainOp::Bind(slicer_raw as usize),
                        ChainOp::Constants(0, vec![rounds, expected_most, u32::from(has_whole)]),
                        ChainOp::Srv(1, 0x000F_1234),
                        ChainOp::Uav(2, 0x000E_0000),
                        ChainOp::Uav(3, stats_va),
                        ChainOp::UavNullBarrier,
                        ChainOp::Dispatch([1, 1, 1]),
                        ChainOp::TransitionBarrier {
                            resource: cmds_raw as usize,
                            before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            after: after_state,
                        },
                    ],
                    "slicer stats=Some({has_whole}) shape ({rounds}, {most})"
                );
            }
        }

        // Combined slicer + indirect chain stream on BOTH `stats = None` and `stats = Some(..)`:
        // the slicer's UAV(NULL) and transition barriers always wrap Dispatch(1,1,1) before the
        // barrierless (r = 0, piece = 0) ExecuteIndirect, and (r = 0, piece = 1) restores UAV(NULL).
        for stats in [None, Some((0x000F_9000, false)), Some((0x000F_9000, true))] {
            record_indirect_slicer_bound(
                list,
                rs,
                slicer,
                0x000F_5678,
                1,
                64,
                cmds,
                stats,
                |p| {
                    fake_list.ops.lock().unwrap().push(ChainOp::Bind(p.as_raw() as usize));
                },
            );
            record_dispatch_chain_indirect(list, sig, cmds, 1, scratch, [p0, p1], |piece| {
                fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
            });
            let combined = std::mem::take(&mut *fake_list.ops.lock().unwrap());
            let uav_pos = combined
                .iter()
                .position(|op| *op == ChainOp::UavNullBarrier)
                .expect("slicer UAV(NULL) barrier");
            let dispatch_pos = combined
                .iter()
                .position(|op| *op == ChainOp::Dispatch([1, 1, 1]))
                .expect("slicer Dispatch(1,1,1)");
            let transition_pos = combined
                .iter()
                .position(|op| {
                    matches!(
                        op,
                        ChainOp::TransitionBarrier { resource, before, after }
                            if *resource == cmds_raw as usize
                                && *before == D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                                && *after == after_state
                    )
                })
                .expect("slicer commands transition barrier");
            let first_ei_pos = combined
                .iter()
                .position(|op| matches!(op, ChainOp::ExecuteIndirect { .. }))
                .expect("first ExecuteIndirect");
            assert!(
                uav_pos < dispatch_pos && dispatch_pos < transition_pos && transition_pos < first_ei_pos,
                "slicer stats={stats:?} must emit UAV(NULL) -> Dispatch(1,1,1) -> Transition(cmds) before barrierless (r=0, p=0) ExecuteIndirect"
            );
            assert_eq!(
                combined[first_ei_pos + 1],
                ChainOp::UavNullBarrier,
                "slicer stats={stats:?}: (r=0, p=1) must restore UAV(NULL)"
            );
        }
    }
}

#[test]
fn record_dispatch_chain_indirect_r1_emits_piece_barriers_and_count_buffer() {
    let list_vt = fake_list_vtable();
    let res_vt = fake_res_vtable();
    let com_vt = [0usize, fake_ref as usize, fake_ref as usize];

    let fake_list = Box::new(FakeCommandList { _vt: list_vt.as_ptr(), ops: Mutex::new(Vec::new()) });
    let fake_scratch = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000D_EF00 });
    let fake_cmds = Box::new(FakeResource { _vt: res_vt.as_ptr(), va: 0x000E_0000 });
    let fake_rs = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_slicer = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_sig = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p0 = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p1 = Box::new(FakeCom { _vt: com_vt.as_ptr() });
    let fake_p2 = Box::new(FakeCom { _vt: com_vt.as_ptr() });

    let list_raw = &*fake_list as *const FakeCommandList as *mut c_void;
    let scratch_raw = &*fake_scratch as *const FakeResource as *mut c_void;
    let cmds_raw = &*fake_cmds as *const FakeResource as *mut c_void;
    let rs_raw = &*fake_rs as *const FakeCom as *mut c_void;
    let slicer_raw = &*fake_slicer as *const FakeCom as *mut c_void;
    let sig_raw = &*fake_sig as *const FakeCom as *mut c_void;
    let p0_raw = &*fake_p0 as *const FakeCom as *mut c_void;
    let p1_raw = &*fake_p1 as *const FakeCom as *mut c_void;
    let p2_raw = &*fake_p2 as *const FakeCom as *mut c_void;

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let scratch = ID3D12Resource::from_raw_borrowed(&scratch_raw).unwrap();
        let cmds = ID3D12Resource::from_raw_borrowed(&cmds_raw).unwrap();
        let rs = ID3D12RootSignature::from_raw_borrowed(&rs_raw).unwrap();
        let slicer = ID3D12PipelineState::from_raw_borrowed(&slicer_raw).unwrap();
        let sig = ID3D12CommandSignature::from_raw_borrowed(&sig_raw).unwrap();
        let p0 = ID3D12PipelineState::from_raw_borrowed(&p0_raw).unwrap();
        let p1 = ID3D12PipelineState::from_raw_borrowed(&p1_raw).unwrap();
        let p2 = ID3D12PipelineState::from_raw_borrowed(&p2_raw).unwrap();
        let r0_cnt = chain_r0_count_offset(1);
        let after_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;

        // Failing GetDevice on `record_indirect_slicer_count_with` returns Err with zero ops
        // for both `stats = None` and `stats = Some(..)`.
        assert!(record_indirect_slicer_count_with(list, 0x000F_0000, 1, 64, cmds, None, |_| {}).is_err());
        assert!(fake_list.ops.lock().unwrap().is_empty());
        assert!(
            record_indirect_slicer_count_with(
                list,
                0x000F_0000,
                1,
                64,
                cmds,
                Some((0x000F_9000, true)),
                |_| {},
            )
            .is_err()
        );
        assert!(fake_list.ops.lock().unwrap().is_empty());

        let ei = || ChainOp::ExecuteIndirect {
            sig: sig_raw as usize,
            max: 1,
            cmds: cmds_raw as usize,
            offset: 0,
            count_buf: cmds_raw as usize,
            count_off: r0_cnt,
        };

        // Piece 0 has NO extra barrier (covered by slicer's leading UAV(NULL)); pieces 1..P emit
        // P - 1 inter-piece UAV(NULL) barriers plus 1 trailing UAV(NULL) barrier after the last
        // piece (P total), each ExecuteIndirect using `cmds` as count buffer.
        record_dispatch_chain_indirect_r1(list, sig, cmds, r0_cnt, scratch, [p0, p1, p2], |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        assert_eq!(
            std::mem::take(&mut *fake_list.ops.lock().unwrap()),
            vec![
                ChainOp::Uav(6, 0x000D_EF00),
                ChainOp::Bind(p0_raw as usize),
                ei(),
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p1_raw as usize),
                ei(),
                ChainOp::UavNullBarrier,
                ChainOp::Bind(p2_raw as usize),
                ei(),
                ChainOp::UavNullBarrier,
            ],
            "r1 count-buffer must omit piece-0 barrier and emit P-1 inter-piece + 1 trailing UAV(NULL) barriers"
        );

        // Combined slicer + r1 chain on BOTH `stats = None` and `stats = Some(..)`: the slicer's
        // leading UAV(NULL) and transition barriers precede the barrierless piece-0 ExecuteIndirect.
        for stats in [None, Some((0x000F_9000, true))] {
            record_indirect_slicer_bound(list, rs, slicer, 0x000F_5678, 1, 64, cmds, stats, |p| {
                fake_list.ops.lock().unwrap().push(ChainOp::Bind(p.as_raw() as usize));
            });
            record_dispatch_chain_indirect_r1(list, sig, cmds, r0_cnt, scratch, [p0, p1], |piece| {
                fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
            });
            let combined = std::mem::take(&mut *fake_list.ops.lock().unwrap());
            let uav_pos = combined.iter().position(|op| *op == ChainOp::UavNullBarrier).expect("slicer UAV(NULL)");
            let dispatch_pos = combined.iter().position(|op| *op == ChainOp::Dispatch([1, 1, 1])).expect("slicer Dispatch");
            let transition_pos = combined
                .iter()
                .position(|op| {
                    matches!(
                        op,
                        ChainOp::TransitionBarrier { resource, before, after }
                            if *resource == cmds_raw as usize
                                && *before == D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                                && *after == after_state
                    )
                })
                .expect("slicer Transition(cmds)");
            let first_ei_pos = combined
                .iter()
                .position(|op| matches!(op, ChainOp::ExecuteIndirect { .. }))
                .expect("first r1 ExecuteIndirect");
            assert!(
                uav_pos < dispatch_pos && dispatch_pos < transition_pos && transition_pos < first_ei_pos,
                "slicer stats={stats:?} must drain prior scratch/UAV writes before barrierless r1 piece 0"
            );
            assert_eq!(combined[first_ei_pos + 1], ChainOp::UavNullBarrier);
            assert_eq!(combined.last(), Some(&ChainOp::UavNullBarrier));
        }

        // Empty piece list emits no barriers.
        let empty: [&ID3D12PipelineState; 0] = [];
        record_dispatch_chain_indirect_r1(list, sig, cmds, r0_cnt, scratch, empty, |piece| {
            fake_list.ops.lock().unwrap().push(ChainOp::Bind(piece.as_raw() as usize));
        });
        assert_eq!(
            std::mem::take(&mut *fake_list.ops.lock().unwrap()),
            vec![ChainOp::Uav(6, 0x000D_EF00)]
        );
    }
}

fn build_split_loop_program() -> (Vec<u8>, crate::gpu::dxil::kernel::DispatchChain) {
    build_split_loop_with_prefix(0)
}

fn build_split_loop_with_prefix(prefix: u32) -> (Vec<u8>, crate::gpu::dxil::kernel::DispatchChain) {
    use crate::gpu::dxil::kernel::{Entry, KernelOptions};
    use crate::gpu::dxil::lower::Lw;
    use crate::gpu::dxil::module::{BinOp, CastOp, Pred};
    use crate::gpu::recomp::CsInterface;

    let geometry = [32, 1, 1];
    let cs = CsInterface { threads: geometry, ..Default::default() };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(geometry, false);
    let mem = lw.mems[0];
    let gx = lw.s.group_id(0);
    let gy = lw.s.group_id(1);
    let three = lw.c(3);
    let group = lw.mul(gy, three);
    let group = lw.add(group, gx);
    let count = lw.c(32);
    let base = lw.mul(group, count);
    let index = lw.add(base, tid);
    let address_index = if prefix == 0 { index } else { lw.addc(index, prefix) };
    let offset = lw.shlc(address_index, 2);
    let original = lw.s.raw_load(mem, offset, 1)[0];

    let i64_ty = lw.s.m.i64();
    let lo = lw.s.m.cast(CastOp::ZExt, original, i64_ty);
    let hi = lw.s.m.cast(CastOp::ZExt, index, i64_ty);
    let shift = lw.s.m.const_int(i64_ty, 32);
    let hi = lw.s.m.bin(BinOp::Shl, hi, shift);
    let pair = lw.s.m.bin(BinOp::Or, lo, hi);

    let trips = lw.andc(tid, 3);
    let trips = lw.addc(trips, 1);
    let zero = lw.c(0);
    let i32_ty = lw.s.m.i32();
    let mut value = original;

    for round in 1..=12u32 {
        let pred = lw.cur();
        let body = lw.s.m.new_block();
        let exit = lw.s.m.new_block();
        lw.s.m.br(body);
        lw.s.m.set_block(body);
        let counter = lw.s.m.phi(i32_ty);
        let acc = lw.s.m.phi(i32_ty);
        lw.s.m.add_incoming(counter, zero, pred);
        lw.s.m.add_incoming(acc, value, pred);
        let next = lw.addc(counter, 1);
        value = lw.add(acc, original);
        value = lw.addc(value, round * 7);
        lw.s.m.add_incoming(counter, next, body);
        lw.s.m.add_incoming(acc, value, body);
        let again = lw.cmp(Pred::ULt, next, trips);
        lw.s.m.cond_br(again, body, exit);
        lw.s.m.set_block(exit);
    }
    let pair_lo = lw.s.m.cast(CastOp::Trunc, pair, i32_ty);
    let high = lw.s.m.bin(BinOp::LShr, pair, shift);
    let pair_hi = lw.s.m.cast(CastOp::Trunc, high, i32_ty);
    let tag = lw.xor(pair_lo, pair_hi);
    value = lw.add(value, tag);
    lw.s.raw_store(mem, offset, &[value]);
    lw.s.m.ret();
    lw.s.m.optimize();

    let chain = lw.s.split_compute(geometry, None, 40).expect("split loop program");
    assert!(chain.pieces.len() >= 3, "expected at least 3 pieces, got {}", chain.pieces.len());
    let whole = lw.finish(geometry, 32).expect("whole loop program").dxil;
    (whole, chain)
}

fn build_split_branch_program() -> (Vec<u8>, crate::gpu::dxil::kernel::DispatchChain) {
    use crate::gpu::dxil::kernel::{Entry, KernelOptions};
    use crate::gpu::dxil::lower::Lw;
    use crate::gpu::dxil::module::Pred;
    use crate::gpu::recomp::CsInterface;

    let geometry = [32, 1, 1];
    let cs = CsInterface { threads: geometry, ..Default::default() };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(geometry, false);
    let mem = lw.mems[0];
    let [gx, gy, gz] = [0, 1, 2].map(|axis| lw.s.group_id(axis));
    let three = lw.c(3);
    let row = lw.mul(gz, three);
    let row = lw.add(row, gy);
    let row = lw.shlc(row, 1);
    let group = lw.add(row, gx);
    let count = lw.c(32);
    let base = lw.mul(group, count);
    let index = lw.add(base, tid);
    let offset = lw.shlc(index, 2);
    let original = lw.s.raw_load(mem, offset, 1)[0];
    let mode = lw.andc(tid, 3);
    let trips = lw.addc(mode, 1);
    let zero = lw.c(0);
    let one = lw.c(1);
    let i32_ty = lw.s.m.i32();
    let early = lw.s.m.new_block();
    let choose = lw.s.m.new_block();
    let first = lw.s.m.new_block();
    let middle = lw.s.m.new_block();
    let second = lw.s.m.new_block();
    let done = lw.s.m.new_block();
    let exits = lw.cmp(Pred::Eq, mode, zero);
    lw.s.m.cond_br(exits, early, choose);
    lw.s.m.set_block(early);
    let marker = lw.addc(index, 100_000);
    lw.s.raw_store(mem, offset, &[marker]);
    lw.s.m.ret();
    lw.s.m.set_block(choose);
    let skips = lw.cmp(Pred::Eq, mode, one);
    lw.s.m.cond_br(skips, middle, first);
    lw.s.m.set_block(first);
    let mut value = original;
    let mut middle_value = None;
    for round in 1..=16u32 {
        if round == 9 {
            let previous = lw.cur();
            lw.s.m.br(middle);
            lw.s.m.set_block(middle);
            let joined = lw.s.m.phi(i32_ty);
            lw.s.m.add_incoming(joined, original, choose);
            lw.s.m.add_incoming(joined, value, previous);
            value = joined;
            middle_value = Some(joined);
            let stops = lw.cmp(Pred::Eq, mode, three);
            lw.s.m.cond_br(stops, done, second);
            lw.s.m.set_block(second);
        }
        let pred = lw.cur();
        let body = lw.s.m.new_block();
        let exit = lw.s.m.new_block();
        lw.s.m.br(body);
        lw.s.m.set_block(body);
        let counter = lw.s.m.phi(i32_ty);
        let acc = lw.s.m.phi(i32_ty);
        lw.s.m.add_incoming(counter, zero, pred);
        lw.s.m.add_incoming(acc, value, pred);
        let next = lw.addc(counter, 1);
        value = lw.add(acc, original);
        value = lw.addc(value, round);
        lw.s.m.add_incoming(counter, next, body);
        lw.s.m.add_incoming(acc, value, body);
        let again = lw.cmp(Pred::ULt, next, trips);
        lw.s.m.cond_br(again, body, exit);
        lw.s.m.set_block(exit);
    }
    let last = lw.cur();
    lw.s.m.br(done);
    lw.s.m.set_block(done);
    let final_value = lw.s.m.phi(i32_ty);
    lw.s.m.add_incoming(final_value, middle_value.unwrap(), middle);
    lw.s.m.add_incoming(final_value, value, last);
    lw.s.raw_store(mem, offset, &[final_value]);
    lw.s.m.ret();
    lw.s.m.optimize();

    let chain = lw.s.split_compute(geometry, None, 64).expect("split branch program");
    assert!(chain.pieces.len() >= 3, "expected at least 3 pieces, got {}", chain.pieces.len());
    let whole = lw.finish(geometry, 32).expect("whole branch program").dxil;
    (whole, chain)
}

#[test]
fn whole_and_split_chain_produce_bit_identical_uav_outputs() {
    use crate::gpu::recomp::{dxc, runner};

    let (loop_whole, loop_chain) = build_split_loop_program();
    let (branch_whole, branch_chain) = build_split_branch_program();

    if !runner::wave32_supported().unwrap_or(false) {
        runner::skip_test("no wave32 GPU");
        return;
    }
    let has_dxc = dxc::location().is_ok();

    // Program A: multi-stage looped arithmetic + 64-bit live value across piece cuts on 2D grid.
    let loop_groups = [3, 2, 1];
    let loop_words = 32 * 6;
    let loop_initial: Vec<u32> = (0..loop_words + 16)
        .map(|i| if i < loop_words { (i as u32).wrapping_mul(13).wrapping_add(7) } else { 0xDEAD_BEEF })
        .collect();
    let loop_expected: Vec<u32> = loop_initial
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if i >= loop_words {
                return v;
            }
            let trips = (i as u32 % 4) + 1;
            let sum = trips.wrapping_mul(12u32.wrapping_mul(v).wrapping_add(546));
            v.wrapping_add(sum).wrapping_add(v ^ i as u32)
        })
        .collect();
    let loop_whole_out = runner::dispatch(&loop_whole, loop_groups, &[], &loop_initial).unwrap();
    assert_ne!(loop_whole_out, loop_initial);
    assert_eq!(loop_whole_out, loop_expected, "loop whole output");
    assert_eq!(
        runner::dispatch_split(&loop_chain, loop_groups, &loop_initial).unwrap(),
        loop_whole_out,
        "loop direct chain vs whole"
    );
    for most in [1, 2, 3, 6] {
        assert_eq!(
            runner::dispatch_split_by(&loop_chain, loop_groups, &loop_initial, most).unwrap(),
            loop_whole_out,
            "loop direct slabs (most={most}) vs whole"
        );
    }
    if has_dxc {
        for most in [1, 2, 3, 6, u64::MAX] {
            assert_eq!(
                runner::dispatch_split_indirect_by(&loop_chain, loop_groups, &loop_initial, most).unwrap(),
                loop_whole_out,
                "loop indirect slicer+chain (most={most}) vs whole"
            );
        }
        // Per-round GPU count buffer (`CHAIN_ROUND_COUNT_AT`):
        // 1. Trailing inactive rounds (`rounds > used`) are skipped without corrupting output.
        assert_eq!(
            runner::dispatch_split_indirect_with_rounds(&loop_chain, loop_groups, &loop_initial, 3, 8).unwrap(),
            loop_whole_out,
            "loop indirect slicer+chain with trailing inactive rounds (used=2, rounds=8)"
        );
        // 2. Zero-grid inputs skip every round on the GPU and leave UAV memory untouched.
        for zero_grid in [[0, 2, 1], [3, 0, 1], [3, 2, 0]] {
            assert_eq!(
                runner::dispatch_split_indirect_with_rounds(&loop_chain, zero_grid, &loop_initial, 3, 4).unwrap(),
                loop_initial,
                "loop indirect zero_grid={zero_grid:?} must skip every round via count buffer"
            );
        }
        // 3. Partial-overflow inputs (`needed > rounds`) mark all piece rounds inactive (`count=0`)
        //    so the piece chain alone leaves UAV memory untouched (whole-tail handles the grid).
        assert_eq!(
            runner::dispatch_split_indirect_with_rounds(&loop_chain, loop_groups, &loop_initial, 1, 2).unwrap(),
            loop_initial,
            "loop indirect partial overflow (needed=6 > rounds=2) must skip all piece rounds"
        );
    }

    // Program B: divergent early-exit, forward skip across intermediate piece, and 3D grid.
    let branch_groups = [2, 3, 2];
    let branch_words = 32 * 12;
    let branch_initial: Vec<u32> = (0..branch_words + 16)
        .map(|i| if i < branch_words { i as u32 + 17 } else { 0xDEAD_BEEF })
        .collect();
    let branch_expected: Vec<u32> = branch_initial
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if i >= branch_words {
                return v;
            }
            match i as u32 % 4 {
                0 => 100_000 + i as u32,
                1 => v + 2 * (8 * v + 100),
                2 => v + 3 * (16 * v + 136),
                _ => v + 4 * (8 * v + 36),
            }
        })
        .collect();
    let branch_whole_out = runner::dispatch(&branch_whole, branch_groups, &[], &branch_initial).unwrap();
    assert_ne!(branch_whole_out, branch_initial);
    assert_eq!(branch_whole_out, branch_expected, "branch whole output");
    assert_eq!(
        runner::dispatch_split(&branch_chain, branch_groups, &branch_initial).unwrap(),
        branch_whole_out,
        "branch direct chain vs whole"
    );
    for most in [1, 2, 3, 6, 7, 12] {
        assert_eq!(
            runner::dispatch_split_by(&branch_chain, branch_groups, &branch_initial, most).unwrap(),
            branch_whole_out,
            "branch direct slabs (most={most}) vs whole"
        );
    }
    if has_dxc {
        for most in [1, 2, 3, 6, 7, 12, u64::MAX] {
            assert_eq!(
                runner::dispatch_split_indirect_by(&branch_chain, branch_groups, &branch_initial, most).unwrap(),
                branch_whole_out,
                "branch indirect slicer+chain (most={most}) vs whole"
            );
        }
    }
}

const CHECK_PAD: usize = 32;
const CHECK_ROUNDS: u32 = 16;
const CHECK_MOST: u64 = 3;

fn ei_reference(groups: [u32; 3]) -> (Vec<u32>, Vec<u32>) {
    // Program has row pitch 3 groups, 32 lanes and only one Z layer.
    assert!(groups[0] <= 3 && groups[1] <= 17 && groups[2] <= 1);
    let extent = 3 * 17 * 32;
    let mut input: Vec<_> = (0..extent + 2 * CHECK_PAD)
        .map(|i| 0xfbad_0000u32 ^ i as u32)
        .collect();
    for i in 0..extent {
        input[CHECK_PAD + i] = 7 + 13 * i as u32;
    }
    let mut expected = input.clone();
    for _ in 0..groups[2] {
        for y in 0..groups[1] {
            for x in 0..groups[0] {
                for lane in 0..32 {
                    let i = (3*y + x) * 32 + lane;
                    let p = CHECK_PAD + i as usize;
                    let v = input[p];
                    // Sum 12 rounds times 1..4 trips, then consume the live 64-bit tag.
                    expected[p] = v + ((lane & 3) + 1) * (12 * v + 546) + (v ^ i);
                    assert_ne!(expected[p], v);
                }
            }
        }
    }
    (input, expected)
}

const EI_CASES: [[u32; 3]; 8] = [
    [0,16,1], [3,0,1], [3,16,0], [1,1,1],
    [3,1,1], [3,15,1], [3,16,1], [3,17,1],
];

#[test]
fn guarded_ei_reference_counts_full_and_partial_rows() {
    for groups in EI_CASES {
        let (input, expected) = ei_reference(groups);
        let changes = input.iter().zip(&expected).filter(|(a,b)| a != b).count();
        assert_eq!(changes, groups.iter().product::<u32>() as usize * 32);
        assert_eq!(input[..CHECK_PAD], expected[..CHECK_PAD]);
        assert_eq!(input[input.len()-CHECK_PAD..], expected[expected.len()-CHECK_PAD..]);
    }
}

#[test]
#[ignore = "hardware Wave32 and DXC required, isolated synthetic readback"]
fn guarded_whole_vs_split_execute_indirect() {
    use crate::gpu::recomp::{dxc, runner};
    assert!(dxc::location().is_ok(), "DXC missing, refusing a partial pass");
    let adapter = runner::adapter().unwrap();
    assert!(!adapter.to_ascii_lowercase().contains("warp"));
    assert!(runner::wave32_supported().unwrap());
    let (whole, chain) = build_split_loop_with_prefix(CHECK_PAD as u32);
    assert!(chain.pieces.len() >= 3);
    eprintln!("checked-ei adapter={adapter} pieces={} words_per_group={}",chain.pieces.len(),chain.dwords_per_group);
    for groups in EI_CASES {
        let (input, expected) = ei_reference(groups);
        let slabs = dispatch_slabs(groups, CHECK_MOST).len();
        let overflow = slabs > CHECK_ROUNDS as usize;
        assert_eq!(overflow, groups == [3,17,1]);
        let check = |arm: &str, data: Vec<u32>, want: &[u32]| {
            assert_eq!(data.len(), want.len());
            if let Some(pos) = data.iter().zip(want).position(|(a,b)| a != b) {
                panic!("{arm} {groups:?} word {pos}: got {} expected {}",data[pos],want[pos]);
            }
        };
        check("whole-ei", runner::checked_whole_ei(&whole,groups,&input,None).unwrap(), &expected);
        // Pieces alone must be inactive on overflow. They are never accepted as a
        // complete result on this input. The next check requires a full tail output.
        check("pieces-ei", runner::dispatch_split_indirect_with_rounds(
            &chain,groups,&input,CHECK_MOST,CHECK_ROUNDS).unwrap(),
            if overflow { &input } else { &expected });
        check("tail+pieces-ei", runner::checked_whole_ei(
            &whole,groups,&input,Some((&chain,CHECK_MOST,CHECK_ROUNDS))).unwrap(), &expected);
        eprintln!("checked-ei grid={groups:?} slabs={slabs} overflow={overflow} words={} paths=3 ok",expected.len());
    }
    eprintln!("checked-ei cases=8 readbacks=24 guards=32 ok");
}
