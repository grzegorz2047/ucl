#![cfg(feature = "t-d3d12x-misc")]
use super::super::list_x;
use super::*;
use crate::gpu::{fence, recomp::runner::{self, skip_test}};

type Close = unsafe extern "system" fn(*mut c_void) -> windows::core::HRESULT;

/// the guard (and its count of what was out of range) is the device's: one test at a time
static ONE: Mutex<()> = Mutex::new(());

/// The device on the adapter UCL runs on (`UCL_ADAPTER`, else the first in high-performance
/// order). `D3D12CreateDevice(None)` takes the default adapter instead: on a laptop with two
/// GPUs its integrated one, where the dispatch read the counts the slot held before the
/// program's write (Intel UHD: 0 groups alone, 42 after the draw test).
unsafe fn device() -> Option<ID3D12Device> {
    match runner::device() {
        Ok(dev) => Some(dev),
        Err(_) => {
            skip_test("no GPU");
            None
        }
    }
}

/// A buffer the CPU and the GPU see, and its mapping.
unsafe fn cpu_buffer(dev: &ID3D12Device, width: u64) -> (ID3D12Resource, *mut u32) {
    let cpu = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&cpu, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
    let r = r.unwrap();
    let mut p = std::ptr::null_mut();
    r.Map(0, None, Some(&mut p)).unwrap();
    (r, p as *mut u32)
}

unsafe fn signature(dev: &ID3D12Device, ty: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32) -> ID3D12CommandSignature {
    let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: ty, ..Default::default() };
    let mut sig: Option<ID3D12CommandSignature> = None;
    dev.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 }, None, &mut sig).unwrap();
    let sig = sig.unwrap();
    note_signature(sig.as_raw() as usize, &[ty.0]);
    sig
}

/// A list of `ty` as UCL has a title's.
unsafe fn title_list(dev: &ID3D12Device, ty: D3D12_COMMAND_LIST_TYPE) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
    real::adopt(list.as_raw(), real::Kind::CommandList);
    list_x::on_create(list.as_raw(), alloc.as_raw() as usize, 0, ty);
    (alloc, list)
}

unsafe fn run(dev: &ID3D12Device, queue: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList) {
    let close: Close = std::mem::transmute(real::orig_fn(list.as_raw(), 9));
    close(list.as_raw()).unwrap();
    let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
    queue.Signal(&done, 1).unwrap();
    fence::wait(&done, 1, dev, None, 10_000).unwrap();
}

/// The program reads the arguments through their memory window only when the whole record is
/// in that window: one across a window's end is read through the title's buffer instead.
#[test]
fn arguments_across_a_window_end_are_not_read_through_the_window() {
    // windows of 0x1000 bytes from 0x1_0000, each at its own GPU address (separate buffers)
    let in_one_window = |p: usize, n: usize| p >= 0x1_0000 && (p - 0x1_0000) % 0x1000 + n <= 0x1000;
    let va_of = |p: usize| (p >= 0x1_0000).then(|| 0x7000_0000 + ((p - 0x1_0000) / 0x1000) as u64 * 0x10_0000 + ((p - 0x1_0000) % 0x1000) as u64);
    assert_eq!(counts_va_in(0x1_0100, in_one_window, va_of), Some(0x7000_0100));
    assert_eq!(counts_va_in(0x1_1000 - COUNT_BYTES, in_one_window, va_of), Some(0x7000_1000 - COUNT_BYTES as u64), "the last record in a window");
    assert_eq!(counts_va_in(0x1_1000 - 8, in_one_window, va_of), None, "a record across the window's end");
    assert_eq!(counts_va_in(0x100, in_one_window, va_of), None, "not in a window");
}

#[test]
fn guard_vas_uses_native_pc_va_and_checks_widths_and_alignment() {
    let native_base = Some(0xABCD_0000u64);
    let window_va = Some(0x9000_1040u64);
    // Window hit (non-compare): uses window VA for both slots without requiring native width.
    assert_eq!(guard_vas(native_base, 0xC0, || None, Counts::Dispatch.read_bytes(), window_va, false), Some((0x9000_1040, 0x9000_1040)));
    // Fallback (counts_va == None): uses native PC VA + args_off and enforces read width.
    assert_eq!(guard_vas(native_base, 0xC0, || Some(0x200), Counts::Dispatch.read_bytes(), None, false), Some((0xABCD_00C0, 0xABCD_00C0)));
    assert_eq!(guard_vas(native_base, 0x200 - 12, || Some(0x200), Counts::Dispatch.read_bytes(), None, false), Some((0xABCD_01F4, 0xABCD_01F4)));
    assert_eq!(guard_vas(native_base, 0x200 - 8, || Some(0x200), Counts::Dispatch.read_bytes(), None, false), None, "dispatch needs 12 bytes");
    assert_eq!(guard_vas(native_base, 0x200 - 16, || Some(0x200), Counts::Draw.read_bytes(), None, false), Some((0xABCD_01F0, 0xABCD_01F0)));
    assert_eq!(guard_vas(native_base, 0x200 - 12, || Some(0x200), Counts::Draw.read_bytes(), None, false), None, "draw needs 16 bytes");
    assert_eq!(guard_vas(native_base, 0x200 - 20, || Some(0x200), Counts::DrawIndexed.read_bytes(), None, false), Some((0xABCD_01EC, 0xABCD_01EC)));
    assert_eq!(guard_vas(native_base, 0x200 - 16, || Some(0x200), Counts::DrawIndexed.read_bytes(), None, false), None, "draw indexed needs 20 bytes");
    // Compare mode: slot 1 uses window VA, slot 4 uses native PC VA + args_off and enforces width.
    assert_eq!(guard_vas(native_base, 0xC0, || Some(0x200), Counts::DrawIndexed.read_bytes(), window_va, true), Some((0x9000_1040, 0xABCD_00C0)));
    assert_eq!(guard_vas(native_base, 0x200 - 16, || Some(0x200), Counts::DrawIndexed.read_bytes(), window_va, true), None, "compare slot 4 past width");
    // Missing/zero/overflowing/unaligned native VA returns None (never binds a console VA).
    assert_eq!(guard_vas(None, 0xC0, || Some(0x200), 12, None, false), None);
    assert_eq!(guard_vas(Some(0), 0xC0, || Some(0x200), 12, None, false), None);
    assert_eq!(guard_vas(Some(u64::MAX - 7), 16, || Some(0x200), 12, None, false), None);
    assert_eq!(guard_vas(native_base, 2, || Some(0x200), 12, None, false), None);
    // Clamp helper shares the same native VA, alignment, and 12-byte width rules.
    assert_eq!(super::super::indirect_clamp::clamp_arg_va(native_base, 0xC0, 0x200), Some(0xABCD_00C0));
    assert_eq!(super::super::indirect_clamp::clamp_arg_va(native_base, 0x200 - 12, 0x200), Some(0xABCD_01F4));
    assert_eq!(super::super::indirect_clamp::clamp_arg_va(native_base, 0x200 - 8, 0x200), None);
    assert_eq!(super::super::indirect_clamp::clamp_arg_va(None, 0xC0, 0x200), None);
    assert_eq!(super::super::indirect_clamp::clamp_arg_va(Some(0), 0xC0, 0x200), None);
    assert_eq!(super::super::indirect_clamp::clamp_arg_va(Some(u64::MAX - 7), 16, u64::MAX), None);
}

/// `indirect_guard::check` must reject zero base VA with nonzero offset, VA overflow, and reads
/// running past buffer width BEFORE reaching `guard_of` (verified via a mock `ID3D12GraphicsCommandList`
/// whose `GetDevice` slot traps any call that slips past validation, plus a positive control).
#[test]
fn check_rejects_zero_va_overflow_and_past_width_before_guard_setup() {
    const CHILD: &str = "UCL_TEST_INDIRECT_GUARD_VALIDATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        runner::run_child_test(
            "hle::d3d12x::indirect_guard::tests::check_rejects_zero_va_overflow_and_past_width_before_guard_setup",
            CHILD,
            "indirect_guard check() rejects zero VA, overflow, and past-width before guard_of",
        );
        return;
    }

    const NATIVE_PC_VA: u64 = 0xABCD_0000;
    const SIG_ID: usize = 0x5160_1000;

    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        va: u64,
        width: u64,
    }
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        reached_device: std::sync::atomic::AtomicBool,
    }
    unsafe extern "system" fn stub_get_desc(this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        let width = (*this.cast::<FakeRes>()).width;
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            ..Default::default()
        });
        out
    }
    unsafe extern "system" fn stub_gpu_va(this: *mut c_void) -> u64 {
        (*this.cast::<FakeRes>()).va
    }
    unsafe extern "system" fn stub_list_get_device(this: *mut c_void, _riid: *const windows::core::GUID, out: *mut *mut c_void) -> i32 {
        (*this.cast::<FakeList>()).reached_device.store(true, Ordering::SeqCst);
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        0x8000_4005u32 as i32 // E_FAIL
    }

    let mut res_vt = [0usize; 16];
    res_vt[10] = stub_get_desc as usize;
    res_vt[11] = stub_gpu_va as usize;

    let mut list_vt = [0usize; 16];
    list_vt[7] = stub_list_get_device as usize;

    let mut valid_buf = FakeRes { vt: res_vt.as_ptr(), va: NATIVE_PC_VA, width: 0x200 };
    let mut zero_buf = FakeRes { vt: res_vt.as_ptr(), va: 0, width: 0x200 };
    let mut overflow_buf = FakeRes { vt: res_vt.as_ptr(), va: u64::MAX - 7, width: 0x200 };
    let mut fake_list = FakeList { vt: list_vt.as_ptr(), reached_device: std::sync::atomic::AtomicBool::new(false) };

    unsafe {
        let list_raw = (&mut fake_list as *mut FakeList).cast::<c_void>();
        let valid_raw = (&mut valid_buf as *mut FakeRes).cast::<c_void>();
        let zero_raw = (&mut zero_buf as *mut FakeRes).cast::<c_void>();
        let overflow_raw = (&mut overflow_buf as *mut FakeRes).cast::<c_void>();
        list_x::on_create(list_raw, 0, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        note_signature(SIG_ID, &[D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED.0]);

        // 1. Zero base VA with nonzero `args_off`: preserved rejection (prior code already rejected
        // `base_va == 0`); steps 2 (overflow) and 3 (past-width) fail without this validation.
        assert!(check(list_raw, 0, SIG_ID, 1, zero_raw as usize, 0x40, 0).is_none());
        assert!(!fake_list.reached_device.load(Ordering::SeqCst), "zero base VA + nonzero offset must not reach guard_of");

        // 2. Overflowing `base_va + args_off`: must be rejected before `guard_of`.
        assert!(check(list_raw, 0, SIG_ID, 1, overflow_raw as usize, 16, 0).is_none());
        assert!(!fake_list.reached_device.load(Ordering::SeqCst), "VA overflow must not reach guard_of");

        // 3. `DrawIndexed` reads 20 bytes; at `0x200 - 12` only 12 bytes remain -> rejected before `guard_of`.
        assert!(check(list_raw, 0, SIG_ID, 1, valid_raw as usize, 0x200 - 12, 0).is_none());
        assert!(!fake_list.reached_device.load(Ordering::SeqCst), "past-width fallback read must not reach guard_of");

        // 4. Compare-mode slot 4 also enforces width on `args` even when `counts` window VA is valid.
        let window_va = Some(0x9000_0040);
        let mut past_end_hit = false;
        assert_eq!(
            resolve_guard_vas(valid_raw, 0x200 - 12, Counts::DrawIndexed.read_bytes(), window_va, true, |pc, w| {
                past_end_hit = pc == NATIVE_PC_VA + (0x200 - 12) && w == 0x200;
            }),
            None,
            "compare-mode slot 4 read past buffer width must be rejected",
        );
        assert!(past_end_hit, "past-end callback must report PC VA and buffer width");
        assert_eq!(
            resolve_guard_vas(valid_raw, 0xC0, Counts::DrawIndexed.read_bytes(), window_va, true, |_, _| {}),
            Some((window_va.unwrap(), NATIVE_PC_VA + 0xC0)),
        );

        // 5. Positive control: valid VA + offset within width proceeds into `guard_of` (hits `GetDevice` trap).
        assert!(check(list_raw, 0, SIG_ID, 1, valid_raw as usize, 0x40, 0).is_none());
        assert!(fake_list.reached_device.load(Ordering::SeqCst), "valid arguments must pass validation and reach guard_of");

        list_x::on_release(list_raw as usize);
    }
}

#[test]
fn indirect_guard_barrier_plan_falls_back_to_global_for_placed_or_aliased_buffers() {
    // Clean UMA-only range with UAV-capable args -> scoped to window + args.
    assert_eq!(
        plan_indirect_guard_barrier(true, false, Some(0x9000_0000), Some(0x1111), 0x2222, true, false, false),
        IndirectGuardBarrier::Scoped { win: 0x1111, extra_args: Some(0x2222) }
    );
    // Clean UMA-only range with non-UAV args -> scoped strictly to window.
    assert_eq!(
        plan_indirect_guard_barrier(true, false, Some(0x9000_0000), Some(0x1111), 0x2222, false, false, false),
        IndirectGuardBarrier::Scoped { win: 0x1111, extra_args: None }
    );
    // Placed VRAM resource overlapping the range -> must stay global UAV(NULL).
    assert_eq!(
        plan_indirect_guard_barrier(true, false, Some(0x9000_0000), Some(0x1111), 0x2222, true, true, false),
        IndirectGuardBarrier::Global
    );
    // Another console buffer aliasing the range -> must stay global UAV(NULL).
    assert_eq!(
        plan_indirect_guard_barrier(true, false, Some(0x9000_0000), Some(0x1111), 0x2222, true, false, true),
        IndirectGuardBarrier::Global
    );
    // Non-UMA placed VRAM buffer (`counts_va = None`, or crosses window end) -> global UAV(NULL).
    assert_eq!(
        plan_indirect_guard_barrier(true, false, None, Some(0x1111), 0x2222, true, false, false),
        IndirectGuardBarrier::Global
    );
    // Compare mode or switch disabled -> global UAV(NULL).
    assert_eq!(
        plan_indirect_guard_barrier(true, true, Some(0x9000_0000), Some(0x1111), 0x2222, true, false, false),
        IndirectGuardBarrier::Global
    );
    assert_eq!(
        plan_indirect_guard_barrier(false, false, Some(0x9000_0000), Some(0x1111), 0x2222, true, false, false),
        IndirectGuardBarrier::Global
    );
}

#[test]
fn a_counter_is_logged_at_its_first_values_and_at_each_doubling_however_it_jumps() {
    assert!(logged_again(0, 1) && logged_again(0, 7) && logged_again(3, 5));
    assert!(logged_again(7, 8) && logged_again(7, 100) && logged_again(64, 129));
    assert!(!logged_again(7, 7) && !logged_again(8, 15) && !logged_again(100, 127));
}

/// Garbage counts run 0 groups and are kept for the log; counts in range run as they are. Each
/// case takes the slot the one before it ran from, so that a guard that writes nothing would
/// run that one's counts.
#[test]
fn an_execute_indirect_with_garbage_counts_runs_no_groups() {
    // the counts the memory holds, and the groups that may run
    let cases: [([u32; 3], u32); 8] = [
        ([7, 1, 1], 7),
        ([3, 4, 5], 60),
        ([0, 1, 1], 0),
        ([7, 1, 1], 7),
        // (garbage beside a 0 runs nothing as it is)
        ([0x3F80_0000, 0, 1], 0),
        // the bits of 1.0f, a count below 2^32 that is none, and a product too large
        ([0x3F80_0000, 1, 1], 0),
        ([1, 0xFFFF_FFFF, 1], 0),
        ([60_000, 60_000, 2], 0),
    ];
    let src = r#"
RWByteAddressBuffer c : register(u0);
[numthreads(1, 1, 1)]
void main() { c.InterlockedAdd(0, 1u); }
"#;
    unsafe {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dev) = device() else { return };
        let cs = real::compile(src, "cs_5_0");
        assert!(!cs.is_empty());
        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &param, ..Default::default() };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).unwrap();
        let code = D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() };
        let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: code, ..Default::default() }).unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let sig = signature(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12);
        let ((args, args_at), (groups, groups_at)) = (cpu_buffer(&dev, 256), cpu_buffer(&dev, 256));
        let s = sig.as_raw() as usize;
        let a = args.as_raw() as usize;
        for (k, (want, runs)) in cases.iter().enumerate() {
            // (at an offset: the title's arguments are anywhere in its buffer)
            let off = 4 * k as u64;
            for (i, w) in want.iter().enumerate() {
                *args_at.add(k + i) = *w;
            }
            *groups_at = 0;
            let (_alloc, list) = title_list(&dev, ty);
            let raw = list.as_raw();
            type Ei = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);
            let ei: Ei = std::mem::transmute(real::orig_fn(raw, 59));
            let before = GUARD.lock().unwrap().as_ref().map_or(0, |g| bad_so_far(g));
            if let Some(g) = GUARD.lock().unwrap().as_ref() {
                g.next.store(0, Ordering::Relaxed);
            }
            let checked = check(raw, 0, s, 1, a, off, 0).expect("checked");
            assert!(k == 0 || checked.slot == 0);
            list.SetComputeRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, groups.GetGPUVirtualAddress());
            checked.run(raw, |b, o| ei(raw, s, 1, b, o, 0, 0));
            run(&dev, &queue, &list);
            assert_eq!(std::ptr::read_volatile(groups_at), *runs, "{want:x?}: groups run");
            assert_eq!(counts(checked.slot), Some(*want), "{want:x?}: what the CPU sees");
            let bad = bad_so_far(&checked.guard) - before;
            assert_eq!(bad, (*runs == 0 && !want.contains(&0)) as u32, "{want:x?}: counted as out of range");
        }
        // a count buffer or several commands: not checked; nor a signature with more arguments
        let (_alloc, list) = title_list(&dev, ty);
        let raw = list.as_raw();
        assert!(check(raw, 0, s, 2, a, 0, 0).is_none());
        assert!(check(raw, 0, s, 1, a, 0, a).is_none());
        note_signature(s, &[D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT.0, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0]);
        assert!(check(raw, 0, s, 1, a, 0, 0).is_none());
    }
}

/// The arguments a draw gets: all of them as they are, or zeros where a count is garbage.
#[test]
fn an_execute_indirect_with_garbage_counts_draws_nothing() {
    let cases: [(bool, [u32; 5], bool); 6] = [
        (false, [3, 2, 7, 9, 0xDEAD], true),
        (true, [36, 100_000, 5, 0xFFFF_FFF0, 3], true),
        (true, [0, 0, 0, 0, 0], true),
        (true, [0x3F80_0000, 1, 0, 0, 0], false),
        (false, [3, 0xFFFF_FFFF, 0, 0, 0], false),
        (true, [1 << 20, 1 << 20, 0, 0, 0], false),
    ];
    unsafe {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dev) = device() else { return };
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let plain = signature(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16);
        let indexed = signature(&dev, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, 20);
        let ((args, args_at), (got, got_at)) = (cpu_buffer(&dev, 256), cpu_buffer(&dev, 256));
        for (is_indexed, want, ok) in cases {
            let words = if is_indexed { 5 } else { 4 };
            for (i, w) in want.iter().enumerate() {
                *args_at.add(i) = *w;
                *got_at.add(i) = 0xAAAA_AAAA;
            }
            let (_alloc, list) = title_list(&dev, ty);
            let raw = list.as_raw();
            let sig = if is_indexed { &indexed } else { &plain };
            let checked = check(raw, 0, sig.as_raw() as usize, 1, args.as_raw() as usize, 0, 0).expect("checked");
            // (the arguments, copied out instead of drawn)
            checked.run(raw, |b, o| {
                list_x::transition(raw, b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
                let b_raw = b as *mut c_void;
                let buf = ID3D12Resource::from_raw_borrowed(&b_raw).unwrap();
                list.CopyBufferRegion(&got, 0, buf, o, 20);
                list_x::transition(raw, b, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            });
            run(&dev, &queue, &list);
            let drawn: Vec<u32> = (0..5).map(|i| std::ptr::read_volatile(got_at.add(i))).collect();
            let mut expect = if ok { want } else { [0; 5] };
            if words == 4 {
                expect[4] = 0;
            }
            assert_eq!(drawn, expect, "{want:x?}");
            assert_eq!(counts(checked.slot), Some([want[0], want[1], want[2]]), "{want:x?}: what the CPU sees");
        }
        // `DrawIndexed` reads 20 bytes: at offset 256 - 12 on a 256-byte buffer, `check()` must refuse to guard.
        let (_alloc, list) = title_list(&dev, ty);
        assert!(
            check(list.as_raw(), 0, indexed.as_raw() as usize, 1, args.as_raw() as usize, 256 - 12, 0).is_none(),
            "DrawIndexed read running past real 256-byte buffer width must return None",
        );
    }
}

#[test]
fn indirect_diag_one_shot_gate_caps_at_limit_and_skips_ok_records() {
    let counter = AtomicU32::new(0);
    // `ok` records (flags=0 clean, flags=1 differs-only) must never claim a diagnostic slot.
    assert_eq!(claim_indirect_diag_slot(&counter, INDIRECT_DIAG_MAX, 0), None);
    assert_eq!(claim_indirect_diag_slot(&counter, INDIRECT_DIAG_MAX, 1), None);
    assert_eq!(counter.load(Ordering::Relaxed), 0);

    // `!ok` records (flags bit 1 set) claim slots `1..=INDIRECT_DIAG_MAX`, then stop.
    for expected in 1..=INDIRECT_DIAG_MAX {
        let flags = if expected % 2 == 0 { 3 } else { 2 };
        assert_eq!(claim_indirect_diag_slot(&counter, INDIRECT_DIAG_MAX, flags), Some(expected));
    }
    assert_eq!(claim_indirect_diag_slot(&counter, INDIRECT_DIAG_MAX, 2), None);
    assert_eq!(claim_indirect_diag_slot(&counter, INDIRECT_DIAG_MAX, 3), None);
    assert_eq!(counter.load(Ordering::Relaxed), INDIRECT_DIAG_MAX);
}

#[test]
fn indirect_diag_captures_va_offset_rejected_values_cpu_words_window_and_gpu_written() {
    use super::super::sparse::{
        TILE_FLAG_CPU_WRITTEN, TILE_FLAG_GPU_WRITTEN, TILE_FLAG_MIRRORED, TILE_FLAG_PINNED,
    };

    // Tightest console buffer lookup & offset calculation.
    let ranges = [(0x1020_0000usize, 0x10000usize), (0x1020_0000usize, 0x1000usize), (0x1030_0000usize, 0usize)];
    assert_eq!(find_console_buffer_at(&ranges, 0x1020_0100), Some((0x1020_0000, 0x100, 0x1000)));
    assert_eq!(find_console_buffer_at(&ranges, 0x1020_2000), Some((0x1020_0000, 0x2000, 0x10000)));
    assert_eq!(find_console_buffer_at(&ranges, 0x1030_0000), None);
    assert_eq!(find_console_buffer_at(&ranges, 0x1040_0000), None);

    // Read-only CPU snapshot reads valid committed memory and safely rejects invalid addresses.
    let backing: [u32; 8] = [0xFFFF_0001, 0xFFFF_0002, 0xFFFF_0003, 0x1122_3344, 5, 6, 7, 8];
    assert_eq!(read_cpu_words_readonly(backing.as_ptr() as usize), Some(backing));
    assert_eq!(read_cpu_words_readonly(0), None);
    assert_eq!(read_cpu_words_readonly(usize::MAX - 4), None);

    // Window classification covers sparse, coherent, view, uma-other, and non-uma.
    let win_sparse = classify_window_from_flags(Some((0, 0x2000_0100)), false, true, false, false, 0);
    assert_eq!(win_sparse, IndirectWindowClass::Sparse { window: 0, win_off: 0x2000_0100 });
    assert!(win_sparse.is_sparse_or_view());
    assert_eq!(win_sparse.cpu_addr(0x1020_0100), 0x1020_0100);

    let win_coherent = classify_window_from_flags(Some((3, 0x400)), false, false, true, true, 0);
    assert_eq!(win_coherent, IndirectWindowClass::Coherent { window: 3, win_off: 0x400, driver: true });
    assert!(!win_coherent.is_sparse_or_view());

    let win_view = classify_window_from_flags(Some((8, 0x80)), true, false, false, false, 0x7000_0080);
    assert_eq!(win_view, IndirectWindowClass::View { window: 8, win_off: 0x80, cpu_addr: 0x7000_0080 });
    assert!(win_view.is_sparse_or_view());
    assert_eq!(win_view.cpu_addr(0x1800_0080), 0x7000_0080);

    assert_eq!(classify_window_from_flags(Some((12, 0x10)), false, false, false, false, 0), IndirectWindowClass::UmaOther { window: 12, win_off: 0x10 });
    assert_eq!(classify_window_from_flags(None, false, false, false, false, 0), IndirectWindowClass::NonUma);

    // Sparse tile flags decoding for unmapped, gpu_written, and mirrored states.
    let unmapped = decode_sparse_tile_flags(None, true, 77);
    assert!(!unmapped.mapped && !unmapped.gpu_written && unmapped.mapped_gen == 77);
    let gpu_tile = decode_sparse_tile_flags(
        Some(TILE_FLAG_GPU_WRITTEN | TILE_FLAG_CPU_WRITTEN | TILE_FLAG_PINNED),
        true,
        88,
    );
    assert!(gpu_tile.mapped && gpu_tile.gpu_written && gpu_tile.cpu_written && gpu_tile.pinned);
    assert!(!gpu_tile.aliased && !gpu_tile.lazy && !gpu_tile.mirrored);
    let mirror_tile = decode_sparse_tile_flags(Some(TILE_FLAG_MIRRORED), false, 99);
    assert!(mirror_tile.mapped && mirror_tile.mirrored && !mirror_tile.gpu_written);

    // Format line captures all diagnostic fields cleanly.
    let diag = IndirectDiag {
        seq: 1,
        kind: "Dispatch",
        shader_id: 0x0123_4567_89AB_CDEF,
        slot: 42,
        va: 0x1020_0100,
        buf: Some((0x1020_0000, 0x100, 0x1000)),
        rejected: [0xFFFF_0001, 0xFFFF_0002, 0xFFFF_0003, 0],
        shown: [0xFFFF_0001, 0xFFFF_0002, 0xFFFF_0003],
        differs: false,
        window: win_sparse,
        sparse_tile: Some(gpu_tile),
        placement_overlap: Some(false),
        counts_gpu_va: Some(0x9020_0100),
        cpu_addr: backing.as_ptr() as u64,
        cpu_words: Some(backing),
    };
    let line = diag.format_line();
    assert!(line.contains("[INDIRECT-DIAG #1/8]"), "{line}");
    assert!(line.contains("Dispatch shader=0123456789abcdef slot=42"), "{line}");
    assert!(line.contains("va=0x10200100 (tile=0x10200000+0x100 page_off=0x100 chunk64=4)"), "{line}");
    assert!(line.contains("buf=0x10200000+0x100(len=0x1000)"), "{line}");
    assert!(line.contains("rejected=[0xffff0001, 0xffff0002, 0xffff0003, 0x0]"), "{line}");
    assert!(line.contains("win=sparse(win=0,+0x20000100)"), "{line}");
    assert!(line.contains("mapped=true gpu_written=true cpu_written=true pinned=true"), "{line}");
    assert!(line.contains("cpu_words=[0xffff0001, 0xffff0002, 0xffff0003, 0x11223344"), "{line}");

    let coherent_diag = IndirectDiag {
        seq: 2,
        kind: "DrawIndexed",
        shader_id: 0xAA,
        slot: 7,
        va: 0x1300_0400,
        buf: None,
        rejected: [0xFFFF_1000, 1, 0, 0],
        shown: [1, 1, 0],
        differs: true,
        window: win_coherent,
        sparse_tile: None,
        placement_overlap: None,
        counts_gpu_va: None,
        cpu_addr: 0x1300_0400,
        cpu_words: None,
    };
    let cline = coherent_diag.format_line();
    assert!(cline.contains("win=coherent(win=3,+0x400,driver=true)"), "{cline}");
    assert!(cline.contains("tile=(n/a)"), "{cline}");
    assert!(cline.contains("cpu_words=<unreadable>"), "{cline}");
}
