#![cfg(feature = "t-d3d12x-bind-pso")]
use super::*;

/// GPU addresses far above user-mode space (UMA is reserved below 1 TiB): used with a live PC
/// buffer registration when replaying through `list_x::pc_va_of`.
const VA: u64 = 0x00AB_0022_0000_0000;

/// A graphics root call, as recorded in `pc_gfx_ops` or as made on the PC list.
#[derive(Debug, Clone, PartialEq)]
enum PcCall {
    Rs(usize),
    Table(u32, u64),
    Constant(u32, u32, u32),
    Constants(u32, Vec<u32>, u32),
    Cbv(u32, u64),
    Srv(u32, u64),
    Uav(u32, u64),
}

fn recorded(list: *mut c_void) -> Vec<PcCall> {
    with(list, |s| {
        s.pc_gfx_ops
            .iter()
            .map(|op| match op {
                PcGfxOp::Table(i, h) => PcCall::Table(*i, *h),
                PcGfxOp::Constant(i, v, o) => PcCall::Constant(*i, *v, *o),
                PcGfxOp::Constants(i, w, o) => PcCall::Constants(*i, w.as_slice().to_vec(), *o),
                PcGfxOp::Cbv(i, va) => PcCall::Cbv(*i, *va),
                PcGfxOp::Srv(i, va) => PcCall::Srv(*i, *va),
                PcGfxOp::Uav(i, va) => PcCall::Uav(*i, *va),
            })
            .collect()
    })
}

/// A unique state key (a live heap address, so no other test's list shares it); its bind
/// state is forgotten on drop (no UMA blocks, so `forget` hands nothing to console_list).
struct TestList(Box<u64>);

impl TestList {
    fn new() -> Self {
        let l = TestList(Box::new(0));
        // a list object freed elsewhere without `forget` may have left state at this address
        remove_state_for_test(l.ptr());
        l
    }
    fn ptr(&self) -> *mut c_void {
        &*self.0 as *const u64 as *mut c_void
    }
}

impl Drop for TestList {
    fn drop(&mut self) {
        forget(self.ptr());
    }
}

/// A PC graphics command list whose root-argument methods (PC vtable #30, #34…#42) record
/// their calls. Its address is also the console list's state key in these tests.
#[repr(C)]
struct FakePcList {
    #[allow(dead_code)] // read through the COM pointer
    vt: *const usize,
    calls: Mutex<Vec<PcCall>>,
}

unsafe fn push_call(this: *mut c_void, c: PcCall) {
    (*(this as *const FakePcList)).calls.lock().unwrap().push(c);
}
unsafe extern "system" fn pc_ref(_this: *mut c_void) -> u32 {
    1
}
unsafe extern "system" fn pc_set_rs(this: *mut c_void, rs: *mut c_void) {
    push_call(this, PcCall::Rs(rs as usize));
}
unsafe extern "system" fn pc_set_constant(this: *mut c_void, i: u32, v: u32, o: u32) {
    push_call(this, PcCall::Constant(i, v, o));
}
unsafe extern "system" fn pc_set_constants(this: *mut c_void, i: u32, n: u32, data: *const c_void, o: u32) {
    let words = std::slice::from_raw_parts(data as *const u32, n as usize).to_vec();
    push_call(this, PcCall::Constants(i, words, o));
}
unsafe extern "system" fn pc_set_cbv(this: *mut c_void, i: u32, va: u64) {
    push_call(this, PcCall::Cbv(i, va));
}
unsafe extern "system" fn pc_set_srv(this: *mut c_void, i: u32, va: u64) {
    push_call(this, PcCall::Srv(i, va));
}
unsafe extern "system" fn pc_set_uav(this: *mut c_void, i: u32, va: u64) {
    push_call(this, PcCall::Uav(i, va));
}

struct PcList {
    _vt: Box<[usize; 64]>,
    obj: Box<FakePcList>,
}

impl PcList {
    fn new() -> Self {
        let mut vt = Box::new([0usize; 64]);
        vt[1] = pc_ref as usize;
        vt[2] = pc_ref as usize;
        vt[30] = pc_set_rs as usize;
        vt[34] = pc_set_constant as usize;
        vt[36] = pc_set_constants as usize;
        vt[38] = pc_set_cbv as usize;
        vt[40] = pc_set_srv as usize;
        vt[42] = pc_set_uav as usize;
        let obj = Box::new(FakePcList { vt: vt.as_ptr(), calls: Mutex::new(Vec::new()) });
        let pc = PcList { _vt: vt, obj };
        // a list object freed elsewhere without `forget` may have left state at this address
        remove_state_for_test(pc.ptr());
        pc
    }
    fn ptr(&self) -> *mut c_void {
        &*self.obj as *const FakePcList as *mut c_void
    }
    fn calls(&self) -> Vec<PcCall> {
        self.obj.calls.lock().unwrap().clone()
    }
    /// What a draw with an untranslated PC pipeline does before drawing (`graphics_bound`).
    unsafe fn replay(&self) -> bool {
        let p = self.ptr();
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&p).unwrap();
        bind_title_root_signature(p, list).is_ok()
    }
}

impl Drop for PcList {
    fn drop(&mut self) {
        forget(self.ptr());
    }
}

#[test]
fn root_tables_and_views_keep_only_the_latest_per_index_and_kind() {
    let l = TestList::new();
    let list = l.ptr();
    unsafe {
        set_graphics_root_table(list, 0, 0x100);
        set_graphics_root_table(list, 1, 0x200);
        set_graphics_root_table(list, 0, 0x300);
        set_graphics_root_cbv(list, 2, VA + 0x10);
        set_graphics_root_srv(list, 2, VA + 0x20);
        set_graphics_root_uav(list, 2, VA + 0x30);
        set_graphics_root_cbv(list, 2, VA + 0x40);
        set_graphics_root_srv(list, 3, VA + 0x50);
        set_graphics_root_srv(list, 3, VA + 0x60);
    }
    // a re-set parameter moves to the end; a CBV does not replace the SRV / UAV of its index
    assert_eq!(
        recorded(list),
        vec![
            PcCall::Table(1, 0x200),
            PcCall::Table(0, 0x300),
            PcCall::Srv(2, VA + 0x20),
            PcCall::Uav(2, VA + 0x30),
            PcCall::Cbv(2, VA + 0x40),
            PcCall::Srv(3, VA + 0x60),
        ]
    );
}

#[test]
fn root_constants_are_recorded_in_call_order_without_replacing_earlier_ones() {
    let l = TestList::new();
    let list = l.ptr();
    let words = [7u32, 8, 9];
    unsafe {
        set_graphics_root_constant(list, 0, 1, 0);
        set_graphics_root_constants(list, 1, 3, words.as_ptr(), 2);
        set_graphics_root_constant(list, 0, 5, 0);
        // a null source is ignored
        set_graphics_root_constants(list, 1, 3, std::ptr::null(), 0);
    }
    assert_eq!(
        recorded(list),
        vec![PcCall::Constant(0, 1, 0), PcCall::Constants(1, vec![7, 8, 9], 2), PcCall::Constant(0, 5, 0)]
    );
}

#[test]
fn root_signature_clear_state_and_reset_drop_recorded_root_arguments() {
    let l = TestList::new();
    let list = l.ptr();
    // never noted with console_list: no layout
    let rs = 0x00AB_0022_0000_0F00usize;
    let record = || unsafe {
        set_graphics_root_constant(list, 0, 1, 0);
        set_graphics_root_cbv(list, 1, VA);
    };
    record();
    assert_eq!(recorded(list).len(), 2);
    unsafe { set_graphics_root_signature(list, rs as *mut c_void) };
    assert!(recorded(list).is_empty());
    assert_eq!(with(list, |s| s.rs_gfx), rs);
    record();
    clear_state(list, 0);
    assert!(recorded(list).is_empty());
    record();
    reset(list, 0, 0);
    assert!(recorded(list).is_empty());
}

#[test]
fn a_split_list_inherits_a_copy_of_the_recorded_root_arguments() {
    let (a, b) = (TestList::new(), TestList::new());
    let rs = 0x00AB_0022_0000_0F10usize;
    let words = [3u32, 4];
    unsafe {
        set_graphics_root_signature(a.ptr(), rs as *mut c_void);
        set_graphics_root_srv(a.ptr(), 0, VA);
        set_graphics_root_constants(a.ptr(), 1, 2, words.as_ptr(), 0);
    }
    let before = recorded(a.ptr());
    assert_eq!(before.len(), 2);
    inherit_for_split(a.ptr(), b.ptr(), 0);
    assert_eq!(recorded(b.ptr()), before);
    assert_eq!(with(b.ptr(), |s| s.rs_gfx), rs);
    assert_eq!(recorded(a.ptr()), before, "the source keeps its own");
    unsafe { set_graphics_root_srv(b.ptr(), 0, VA + 8) };
    assert_eq!(recorded(a.ptr()), before, "a later call on the new list does not reach the old one");
}

#[test]
fn root_views_and_tables_still_write_the_console_root_arguments() {
    let l = TestList::new();
    let list = l.ptr();
    let layout = Layout {
        params: vec![Param::Descriptor { at: 0 }, Param::Descriptor { at: 8 }, Param::Descriptor { at: 16 }, Param::Table { at: 24 }],
        size: 28,
        ..Default::default()
    };
    with(list, |s| {
        s.layout_gfx = Some(Arc::new(layout));
        s.args_gfx = vec![0; 28];
    });
    unsafe {
        set_graphics_root_cbv(list, 0, VA + 0x100);
        set_graphics_root_srv(list, 1, VA + 0x200);
        set_graphics_root_uav(list, 2, VA + 0x300);
        set_graphics_root_table(list, 3, 0x1_2345_6780);
    }
    let args = with(list, |s| s.args_gfx.clone());
    assert_eq!(&args[0..8], &(VA + 0x100).to_le_bytes()[..]);
    assert_eq!(&args[8..16], &(VA + 0x200).to_le_bytes()[..]);
    assert_eq!(&args[16..24], &(VA + 0x300).to_le_bytes()[..]);
    // a table argument is a 32-bit console address: the handle's low half
    assert_eq!(&args[24..28], &0x2345_6780u32.to_le_bytes()[..]);
}

#[test]
fn a_pc_pipeline_draw_binds_the_root_signature_then_replays_the_arguments_in_order() {
    let pc = PcList::new();
    let list = pc.ptr();
    let rs = 0x00AB_0022_0000_0F20usize;
    let words = [1u32, 2, 3];
    let live_buf = super::super::real::TestPcBufferVaGuard::new(VA, 0x1000);
    unsafe {
        set_graphics_root_signature(list, rs as *mut c_void);
        set_graphics_root_cbv(list, 1, VA + 0x100);
        set_graphics_root_constant(list, 0, 42, 3);
        set_graphics_root_constants(list, 2, 3, words.as_ptr(), 4);
        set_graphics_root_srv(list, 3, VA + 0x200);
        set_graphics_root_uav(list, 4, VA + 0x300);
        set_graphics_root_cbv(list, 1, VA + 0x400);
        assert!(pc.replay());
    }
    // live PC buffer GPU addresses pass through unchanged
    assert_eq!(
        pc.calls(),
        vec![
            PcCall::Rs(rs),
            PcCall::Constant(0, 42, 3),
            PcCall::Constants(2, vec![1, 2, 3], 4),
            PcCall::Srv(3, VA + 0x200),
            PcCall::Uav(4, VA + 0x300),
            PcCall::Cbv(1, VA + 0x400),
        ]
    );
    // replaying does not consume the recording: the next draw binds the same again
    assert!(unsafe { pc.replay() });
    assert_eq!(pc.calls().len(), 12);
    assert_eq!(pc.calls()[6..], pc.calls()[..6]);
    // once the PC buffer is released, replay rejects the draw before mutating the native list
    // instead of handing VA 0 to a shader that expects a live root descriptor or keeping a stale VA
    drop(live_buf);
    pc.obj.calls.lock().unwrap().clear();
    assert!(!unsafe { pc.replay() });
    assert!(pc.calls().is_empty());
}

#[test]
fn without_a_graphics_root_signature_nothing_is_replayed() {
    let pc = PcList::new();
    unsafe {
        set_graphics_root_cbv(pc.ptr(), 0, VA);
        set_graphics_root_constant(pc.ptr(), 1, 2, 0);
        assert!(!pc.replay());
    }
    assert!(pc.calls().is_empty());
}

#[test]
fn replay_binds_null_root_views_and_skips_empty_constant_runs() {
    let pc = PcList::new();
    let rs = 0x00AB_0022_0000_0F30usize;
    let words = [9u32];
    unsafe {
        set_graphics_root_signature(pc.ptr(), rs as *mut c_void);
        set_graphics_root_cbv(pc.ptr(), 0, 0);
        set_graphics_root_srv(pc.ptr(), 1, 0);
        set_graphics_root_uav(pc.ptr(), 2, 0);
        set_graphics_root_constants(pc.ptr(), 3, 0, words.as_ptr(), 0);
    }
    assert_eq!(recorded(pc.ptr()).len(), 4, "recorded before replay");
    assert!(unsafe { pc.replay() });
    assert_eq!(
        pc.calls(),
        vec![PcCall::Rs(rs), PcCall::Cbv(0, 0), PcCall::Srv(1, 0), PcCall::Uav(2, 0)]
    );
}

#[test]
fn replay_rejects_unbacked_nonzero_root_cbv_srv_and_uav_individually() {
    // Disjoint from `VA` so parallel tests holding `TestPcBufferVaGuard::new(VA, ...)` never
    // overlap with this test's release checks under multi-threaded execution.
    const REJECT_VA: u64 = 0x5678_9abc_def0_0000;
    let rs = 0x00AB_0022_0000_0F40usize;
    for kind in 0..3 {
        let pc = PcList::new();
        let live_buf = super::super::real::TestPcBufferVaGuard::new(REJECT_VA, 0x1000);
        unsafe {
            set_graphics_root_signature(pc.ptr(), rs as *mut c_void);
            match kind {
                0 => set_graphics_root_cbv(pc.ptr(), 0, REJECT_VA + 0x100),
                1 => set_graphics_root_srv(pc.ptr(), 1, REJECT_VA + 0x200),
                _ => set_graphics_root_uav(pc.ptr(), 2, REJECT_VA + 0x300),
            }
            assert!(pc.replay(), "kind {kind}: live PC buffer must replay");
        }
        drop(live_buf);
        pc.obj.calls.lock().unwrap().clear();
        assert!(!unsafe { pc.replay() }, "kind {kind}: unbacked non-zero root view must skip the draw");
        assert!(pc.calls().is_empty(), "kind {kind}: skipped draw must not mutate the native list");
    }
}

#[test]
fn root_words_stays_inline_up_to_16_and_spills_to_heap_preserving_single_lock_ops() {
    let rs = 0x00AB_0022_0000_0F50usize;
    let pc = PcList::new();
    let inline_words: Vec<u32> = (1..=INLINE_ROOT_CONSTANTS as u32).collect();
    let spilled_words: Vec<u32> = (100..100 + INLINE_ROOT_CONSTANTS as u32 + 4).collect();
    let layout = Layout {
        params: vec![
            Param::Constants { at: 0, count: 24 },
            Param::Table { at: 96 },
            Param::Descriptor { at: 100 },
        ],
        size: 108,
        inline: 48,
        inline_gfx: 32,
        heaps: [false; 2],
        inline_ms: 32,
        remap_tables: None,
        uav_tables: None,
    };
    let table_list = TestList::new();
    with(table_list.ptr(), |s| {
        s.layout_gfx = Some(Arc::new(Layout {
            params: vec![Param::Table { at: 0 }],
            size: 4,
            inline: 4,
            inline_gfx: 4,
            heaps: [false; 2],
            inline_ms: 4,
            remap_tables: None,
        uav_tables: None,
        }));
        s.args_gfx = vec![0u8; 4];
    });
    unsafe {
        set_graphics_root_table(table_list.ptr(), 0, 0x1234_5678);
    }
    with(table_list.ptr(), |s| {
        assert_eq!(u32::from_le_bytes(s.args_gfx[0..4].try_into().unwrap()), 0x1234_5678);
        assert_eq!(s.pc_gfx_ops.len(), 1);
    });

    unsafe {
        set_graphics_root_signature(pc.ptr(), rs as *mut c_void);
    }
    with(pc.ptr(), |s| {
        s.layout_gfx = Some(Arc::new(layout));
        s.args_gfx = vec![0u8; 108];
    });
    unsafe {
        set_graphics_root_constants(pc.ptr(), 0, inline_words.len() as u32, inline_words.as_ptr(), 0);
        set_graphics_root_constants(pc.ptr(), 0, spilled_words.len() as u32, spilled_words.as_ptr(), 4);
        set_graphics_root_cbv(pc.ptr(), 2, 0);
    }
    with(pc.ptr(), |s| {
        assert_eq!(s.pc_gfx_ops.len(), 3);
        match &s.pc_gfx_ops[0] {
            PcGfxOp::Constants(0, w, 0) => {
                assert!(w.is_inline(), "16 constants must stay inline");
                assert_eq!(w.as_slice(), inline_words.as_slice());
            }
            _ => panic!("expected inline Constants op at index 0"),
        }
        match &s.pc_gfx_ops[1] {
            PcGfxOp::Constants(0, w, 4) => {
                assert!(!w.is_inline(), "20 constants must spill to heap");
                assert_eq!(w.as_slice(), spilled_words.as_slice());
            }
            _ => panic!("expected spilled Constants op at index 1"),
        }
        // Verify single-lock put_arg_words / put_arg_bytes wrote exact little-endian args_gfx.
        for (k, &expected) in inline_words[..4].iter().enumerate() {
            let got = u32::from_le_bytes(s.args_gfx[k * 4..k * 4 + 4].try_into().unwrap());
            assert_eq!(got, expected);
        }
        for (k, &expected) in spilled_words.iter().enumerate() {
            let at = (4 + k) * 4;
            let got = u32::from_le_bytes(s.args_gfx[at..at + 4].try_into().unwrap());
            assert_eq!(got, expected);
        }
    });
    assert!(unsafe { pc.replay() });
    assert_eq!(
        pc.calls(),
        vec![
            PcCall::Rs(rs),
            PcCall::Constants(0, inline_words, 0),
            PcCall::Constants(0, spilled_words, 4),
            PcCall::Cbv(2, 0),
        ]
    );
}

#[test]
fn ensure_view_heap_cached_retries_after_sampler_only_until_global_view_heap_exists() {
    #[repr(C)]
    struct HeapFakeList {
        #[allow(dead_code)] // read through COM vtable pointer
        vt: *const usize,
        set_heaps_calls: Mutex<Vec<Vec<usize>>>,
    }
    unsafe extern "system" fn fake_set_heaps(this: *mut c_void, n: u32, heaps: *const usize) {
        let v = if heaps.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(heaps, n as usize).to_vec()
        };
        (*(this as *const HeapFakeList)).set_heaps_calls.lock().unwrap().push(v);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[28] = fake_set_heaps as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(HeapFakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        set_heaps_calls: Mutex::new(Vec::new()),
    });
    let list = &*fake as *const HeapFakeList as *mut c_void;
    remove_state_for_test(list);

    const TITLE_SAMPLER: usize = 0x7E57_5A01;
    const GLOBAL_SAMPLER: usize = 0x7E57_5A02;
    const GLOBAL_VIEW: usize = 0x7E57_5B01;

    // 1. Title binds sampler-only before the global view heap exists (`want_view == true`).
    super::super::list_x::set_bound_heaps_for_test(list, vec![TITLE_SAMPLER], true, false);
    heaps_changed(list);

    let shared_before = unsafe {
        ensure_view_heap_cached_with(list, |l| {
            super::super::list_x::ensure_view_heap_with(l, true, None, Some(GLOBAL_SAMPLER))
        })
    };
    assert!(!shared_before, "global view heap does not exist yet");
    assert!(
        fake.set_heaps_calls.lock().unwrap().is_empty(),
        "sampler-only bind before global view heap must not emit SetDescriptorHeaps"
    );
    assert!(
        !with(list, |s| s.heap_bound),
        "heap_bound must stay false while global view heap is still missing"
    );

    // 2. Global view heap is created later; next bind without SetDescriptorHeaps MUST bind it.
    let shared_after = unsafe {
        ensure_view_heap_cached_with(list, |l| {
            super::super::list_x::ensure_view_heap_with(l, true, Some(GLOBAL_VIEW), Some(GLOBAL_SAMPLER))
        })
    };
    assert!(shared_after, "late global view heap must be bound on the next bind");
    assert_eq!(
        *fake.set_heaps_calls.lock().unwrap(),
        vec![vec![GLOBAL_VIEW, TITLE_SAMPLER]]
    );
    assert!(with(list, |s| s.heap_bound && s.shared_view_bound));

    // 3. Subsequent bind without SetDescriptorHeaps hits the settled cache without re-running ensure.
    let mut called = false;
    let shared_cached = unsafe {
        ensure_view_heap_cached_with(list, |_| {
            called = true;
            super::super::list_x::EnsureViewHeapResult { shared_view_bound: false, cacheable: false }
        })
    };
    assert!(!called, "settled heap_bound must skip ensure_view_heap on subsequent binds");
    assert!(shared_cached);

    // 4. Starting with 0 heaps before global view heap exists: binds global sampler, stays
    //    uncached until global view heap appears, then upgrades to [GLOBAL_VIEW, GLOBAL_SAMPLER].
    super::super::list_x::set_bound_heaps_for_test(list, Vec::new(), false, false);
    heaps_changed(list);
    fake.set_heaps_calls.lock().unwrap().clear();

    let s1 = unsafe {
        ensure_view_heap_cached_with(list, |l| {
            super::super::list_x::ensure_view_heap_with(l, true, None, Some(GLOBAL_SAMPLER))
        })
    };
    assert!(!s1);
    assert_eq!(*fake.set_heaps_calls.lock().unwrap(), vec![vec![GLOBAL_SAMPLER]]);
    assert!(!with(list, |s| s.heap_bound), "missing global view heap must remain uncached");

    let s2 = unsafe {
        ensure_view_heap_cached_with(list, |l| {
            super::super::list_x::ensure_view_heap_with(l, true, Some(GLOBAL_VIEW), Some(GLOBAL_SAMPLER))
        })
    };
    assert!(s2);
    assert_eq!(
        *fake.set_heaps_calls.lock().unwrap(),
        vec![vec![GLOBAL_SAMPLER], vec![GLOBAL_VIEW, GLOBAL_SAMPLER]]
    );
    assert!(with(list, |s| s.heap_bound && s.shared_view_bound));

    forget(list);
    super::super::list_x::on_release(list as usize);
}
