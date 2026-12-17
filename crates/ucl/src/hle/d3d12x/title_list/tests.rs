#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// A stand-in PC object: slot 5 returns `this`, slots 0 / 2 count.
#[repr(C)]
struct Fake {
    vt: *const usize,
    refs: u32,
}

unsafe extern "system" fn fake_qi(this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    (*(this as *mut Fake)).refs += 1;
    *ppv = this;
    0
}
unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut Fake)).refs += 1;
    (*(this as *mut Fake)).refs
}
unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
    (*(this as *mut Fake)).refs -= 1;
    (*(this as *mut Fake)).refs
}
unsafe extern "system" fn fake_this(this: *mut c_void, a: u64, b: u64, c: u64, d: u64) -> u64 {
    this as u64 + a + 10 * b + 100 * c + 1000 * d
}

const REUSED_PSO: usize = 0x7E57_D102;

unsafe extern "system" fn reuse_release(this: *mut c_void) -> u32 {
    let fake = &mut *(this as *mut Fake);
    fake.refs -= 1;
    if fake.refs == 0 {
        // The adopted list forgets before the native runtime frees it. Model an allocator
        // immediately handing the same address to a new list before Release returns.
        super::super::bind::forget(this);
        super::super::bind::reset(this, 0, REUSED_PSO);
    }
    fake.refs
}

#[test]
fn wrapper_release_does_not_forget_a_new_list_at_the_reused_primary_address() {
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = fake_qi as usize;
    vt[1] = fake_add_ref as usize;
    vt[2] = reuse_release as usize;
    let primary = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    unsafe {
        let wrapper = wrap(primary as *mut c_void);
        super::super::bind::reset(primary as *mut c_void, 0, REUSED_PSO + 1);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*(*(wrapper as *const *const usize)).add(2));
        assert_eq!(rel(wrapper), 0);
        assert_eq!(super::super::bind::tracked_pso(primary as *mut c_void), REUSED_PSO);
        super::super::bind::forget(primary as *mut c_void);
        drop(Box::from_raw(primary));
    }
}

#[test]
fn split_limit_counts_every_physical_extra_segment() {
    let wrapper = 0x7ffe_3001usize as *mut c_void;
    {
        let mut sg = SEGMENTS.lock().unwrap();
        sg.get_or_insert_with(HashMap::new).insert(
            wrapper as usize,
            SegmentBook { extra_active: (0..MAX_EXTRA_SEGMENTS - 1).map(|i| 0x8000 + i).collect(), ..Default::default() },
        );
    }
    assert!(can_split(wrapper, 1));
    assert!(!can_split(wrapper, 2), "a deferred dispatch needs two physical segments");
    assert!(!prepare_split(wrapper, 2));
    assert_eq!(SEGMENTS.lock().unwrap().as_ref().unwrap()[&(wrapper as usize)].extra_active.len(), MAX_EXTRA_SEGMENTS - 1);
    assert!(prepare_split(wrapper, 1));
    push_segment(wrapper, 0x9000usize as *mut c_void);
    assert!(!can_split(wrapper, 1));
    assert!(can_split(wrapper, 0));
    assert!(prepare_fail_closed(wrapper), "Kickoff standby does not consume segment capacity");
    SEGMENTS.lock().unwrap().as_mut().unwrap().get_mut(&(wrapper as usize)).unwrap().failed = Some(0x9100);
    assert!(!prepare_fail_closed(wrapper), "an already failed recording cannot preflight again");
    SEGMENTS.lock().unwrap().as_mut().unwrap().remove(&(wrapper as usize));
}

/// A list whose Close failed leaves the recording for the closed list in its place (the
/// primary as the recording's first list too), a quarantined list is not submitted, and all
/// of them are released once, with the wrapper.
#[test]
fn a_list_whose_close_failed_gives_its_place_and_goes_with_the_wrapper() {
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = fake_qi as usize;
    vt[1] = fake_add_ref as usize;
    vt[2] = fake_release as usize;
    let fake = || Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    let [primary, seg, stand, stand2, odd] = [fake(), fake(), fake(), fake(), fake()];
    let p = |f: *mut Fake| f as *mut c_void;
    unsafe {
        let o = wrap(p(primary));
        let segs = |o| {
            let mut s = Vec::new();
            assert!(push_segments(o, &mut s));
            s
        };
        replace_failed(o, p(primary), p(stand));
        assert_eq!(segs(o), vec![p(stand)]);
        activate_segment(o, p(primary), p(seg));
        assert_eq!(segs(o), vec![p(stand), p(seg)]);
        replace_failed(o, p(seg), p(stand2));
        assert_eq!(segs(o), vec![p(stand), p(stand2)]);
        quarantine(o, p(odd));
        assert_eq!(segs(o), vec![p(stand), p(stand2)], "a quarantined list is not submitted");
        {
            let books = SEGMENTS.lock().unwrap();
            let b = &books.as_ref().unwrap()[&(o as usize)];
            assert!(b.primary_broken);
            assert_eq!(b.unresettable, vec![seg as usize, odd as usize]);
        }
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(o as *const *const usize)).add(2));
        assert_eq!(rel(o), 0);
        for f in [primary, seg, stand, stand2, odd] {
            assert_eq!((*f).refs, 0, "released once");
            drop(Box::from_raw(f));
        }
    }
}

#[test]
fn failed_primary_routes_submission_and_calls_to_closed_standby() {
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = fake_qi as usize;
    vt[1] = fake_add_ref as usize;
    vt[2] = fake_release as usize;
    let primary = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    let standby = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    unsafe {
        let wrapper = wrap(primary as *mut c_void);
        fail_closed(wrapper, primary as *mut c_void, standby as *mut c_void, true);
        assert_eq!(*((wrapper as usize + F_BACKING) as *const usize), standby as usize);
        assert!(!can_split(wrapper, 1));
        let mut submitted = Vec::new();
        assert!(push_segments(wrapper, &mut submitted));
        assert_eq!(submitted, vec![standby as *mut c_void]);
        {
            let books = SEGMENTS.lock().unwrap();
            let book = &books.as_ref().unwrap()[&(wrapper as usize)];
            assert!(book.primary_broken);
            assert_eq!(book.failed, Some(standby as usize));
        }

        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(wrapper as *const *const usize)).add(2));
        assert_eq!(rel(wrapper), 0);
        drop(Box::from_raw(primary));
        drop(Box::from_raw(standby));
    }
}

#[test]
fn failed_continuation_reset_keeps_the_closed_producer_reusable() {
    let producer = 0x7ffe_4002usize as *mut c_void;
    let standby = 0x7ffe_4003usize as *mut c_void;
    let mut object = vec![0usize; OBJECT_BYTES / std::mem::size_of::<usize>()];
    let wrapper = object.as_mut_ptr() as *mut c_void;
    unsafe {
        *((wrapper as usize + F_PRIMARY) as *mut usize) = producer as usize;
        fail_closed(wrapper, producer, standby, false);
    }
    let books = SEGMENTS.lock().unwrap();
    let book = &books.as_ref().unwrap()[&(wrapper as usize)];
    assert_eq!(book.failed, Some(standby as usize));
    assert!(!book.primary_broken);
    assert!(book.unresettable.is_empty());
    drop(books);
    SEGMENTS.lock().unwrap().as_mut().unwrap().remove(&(wrapper as usize));
    WRAPPER_OF.lock().unwrap().as_mut().unwrap().remove(&(standby as usize));
}

#[test]
fn in_flight_failed_standby_is_replaced_instead_of_reused() {
    use std::cell::Cell;
    let reused = Cell::new(false);
    let replaced = Cell::new(false);
    let selected = recover_failed_with(
        0x7100,
        true,
        |_| {
            reused.set(true);
            Some(0x7100)
        },
        || {
            replaced.set(true);
            Some(0x7200)
        },
    );
    assert_eq!(selected, Some(0x7200));
    assert!(!reused.get() && replaced.get());
}

/// The SDK's inline writers check `write < end` (or `write + n <= end`): never room here.
#[test]
fn console_list_objects_have_no_room_and_forward_to_the_pc_list() {
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = fake_qi as usize;
    vt[1] = fake_add_ref as usize;
    vt[2] = fake_release as usize;
    vt[20] = fake_this as usize;
    let fake = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    unsafe {
        let o = wrap(fake as *mut c_void);
        assert_eq!(backing(o), Some(fake as *mut c_void));
        assert_eq!(backing(fake as *mut c_void), None);
        let (w, e) = (*((o as usize + F_WRITE) as *const usize), *((o as usize + F_END) as *const usize));
        assert!(w >= e && *((o as usize + F_DISPATCH_END) as *const usize) == w);
        let slot = |i: usize| *(*(o as *const *const usize)).add(i);
        // a method: the PC list's, with the PC list as `this` and the arguments kept
        let m: unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64) -> u64 = std::mem::transmute(slot(20));
        assert_eq!(m(o, 1, 2, 3, 4), fake as u64 + 4321);
        // QueryInterface hands out the console object – also for the console-only list IIDs
        let q: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(slot(0));
        let mut out = std::ptr::null_mut();
        assert_eq!(q(o, std::ptr::null(), &mut out), 0);
        assert_eq!(out, o);
        let (d1, d2, d3, d4) = CONSOLE_LIST_IIDS[0];
        let gcl5 = GUID { data1: d1, data2: d2, data3: d3, data4: d4 };
        let mut out = std::ptr::null_mut();
        assert_eq!(q(o, &gcl5, &mut out), 0);
        assert_eq!(out, o);
        let r: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(2));
        assert_eq!(r(o), 2);
        assert_eq!(r(o), 1);
        assert_eq!(r(o), 0); // the object is freed with it
        drop(Box::from_raw(fake));
    }
}

#[test]
fn reset_releases_retired_split_segment_from_alloc_pool() {
    unsafe extern "system" fn fake_reset(_this: *mut c_void, _alloc: usize, _pso: usize) -> HRESULT {
        0
    }
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = fake_qi as usize;
    vt[1] = fake_add_ref as usize;
    vt[2] = fake_release as usize;
    vt[10] = fake_reset as usize;
    let primary = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    let seg = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    let alloc1 = 0x7E57_A110usize;
    let alloc2 = 0x7E57_A120usize;
    unsafe {
        let w = wrap(primary as *mut c_void);
        super::super::alloc_pool::created_on(seg as usize, alloc1, 0);
        assert_eq!(super::super::alloc_pool::recording_backing_for_test(seg as usize), Some(alloc1));
        activate_segment(w, primary as *mut c_void, seg as *mut c_void);
        assert_eq!(reset(w, alloc2, 0), 0);
        assert_eq!(
            super::super::alloc_pool::recording_backing_for_test(seg as usize),
            None,
            "retired split segment must be forgotten by alloc_pool so its allocator can be reused"
        );
        assert_eq!(release(w), 0);
        drop(Box::from_raw(primary));
        drop(Box::from_raw(seg));
    }
}

#[test]
fn release_does_not_remove_reused_pc_from_wrapper_map() {
    static REUSED_WRAPPER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    unsafe extern "system" fn fake_release_reusing_pc(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut Fake);
        f.refs -= 1;
        if f.refs == 0 {
            // Simulate another thread immediately creating a new wrapper on the same PC address.
            f.refs = 1;
            let w2 = wrap(this);
            REUSED_WRAPPER.store(w2 as usize, std::sync::atomic::Ordering::Release);
            return 0;
        }
        f.refs
    }
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = fake_qi as usize;
    vt[1] = fake_add_ref as usize;
    vt[2] = fake_release_reusing_pc as usize;
    let fake = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    REUSED_WRAPPER.store(0, std::sync::atomic::Ordering::Release);
    unsafe {
        let w1 = wrap(fake as *mut c_void);
        assert_eq!(release(w1), 0);
        let w2 = REUSED_WRAPPER.load(std::sync::atomic::Ordering::Acquire) as *mut c_void;
        assert!(!w2.is_null());
        assert_eq!(
            wrapper_of(fake as *mut c_void),
            Some(w2),
            "old wrapper release must not erase the new wrapper registered for a reused pc address"
        );
        // Switch vtable to normal fake_release so w2 cleans up without recursing.
        let mut vt2 = vt.clone();
        vt2[2] = fake_release as usize;
        (*fake).vt = vt2.as_ptr();
        assert_eq!(release(w2), 0);
        drop(Box::from_raw(fake));
    }
}

#[repr(C)]
struct ResetFake {
    vt: *const usize,
    refs: u32,
    reset_calls: u32,
    slot139_calls: u32,
    last_alloc: usize,
    last_pso: usize,
    last_arg3: usize,
}

unsafe extern "system" fn rfake_reset(this: *mut c_void, alloc: usize, pso: usize) -> HRESULT {
    let f = &mut *(this as *mut ResetFake);
    f.reset_calls += 1;
    f.last_alloc = alloc;
    f.last_pso = pso;
    0
}
unsafe extern "system" fn rfake_slot139(this: *mut c_void, a1: usize, a2: usize, a3: usize) -> HRESULT {
    let f = &mut *(this as *mut ResetFake);
    f.slot139_calls += 1;
    f.last_alloc = a1;
    f.last_pso = a2;
    f.last_arg3 = a3;
    0
}
unsafe extern "system" fn rfake_release(this: *mut c_void) -> u32 {
    let f = &mut *(this as *mut ResetFake);
    f.refs -= 1;
    f.refs
}

/// Newer-layout slot #139 after a mid-list split resets `F_PRIMARY`, restores `F_BACKING`,
/// and moves split segments to `spares` so stale primary lists are never resubmitted; on the
/// older layout slot #139 still forwards unchanged to `F_BACKING`.
#[test]
fn newer_layout_slot_139_resets_primary_and_reclaims_split_segments() {
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[2] = rfake_release as usize;
    vt[10] = rfake_reset as usize;
    vt[139] = rfake_slot139 as usize;
    let primary = Box::into_raw(Box::new(ResetFake { vt: vt.as_ptr(), refs: 1, reset_calls: 0, slot139_calls: 0, last_alloc: 0, last_pso: 0, last_arg3: 0 }));
    let seg1 = Box::into_raw(Box::new(ResetFake { vt: vt.as_ptr(), refs: 1, reset_calls: 0, slot139_calls: 0, last_alloc: 0, last_pso: 0, last_arg3: 0 }));
    unsafe {
        let o = wrap(primary as *mut c_void);
        activate_segment(o, primary as *mut c_void, seg1 as *mut c_void);
        assert_eq!(*((o as usize + F_BACKING) as *const usize), seg1 as usize);

        // Not a title caller: forwards slot #139 to the active backing segment without resetting.
        static NEWER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        let s: unsafe extern "system" fn(*mut c_void, usize, usize, usize) -> HRESULT = std::mem::transmute(slot_139(forward(139), &NEWER));
        assert_eq!(s(o, 11, 22, 33), 0);
        assert_eq!((*seg1).slot139_calls, 1);
        assert_eq!(((*seg1).last_alloc, (*seg1).last_pso, (*seg1).last_arg3), (11, 22, 33));
        assert_eq!((*primary).reset_calls, 0);

        // Newer layout: runs wrapper Reset on F_PRIMARY and reclaims split segments.
        assert_eq!(reset_139(o, 0xA110_C002, 0x5555, 0), 0);
        assert_eq!((*primary).reset_calls, 1, "primary must receive Reset");
        assert_eq!((*primary).last_alloc, 0xA110_C002);
        assert_eq!((*primary).last_pso, 0x5555);
        assert_eq!((*seg1).reset_calls, 0, "split continuation must not receive #139 Reset");
        assert_eq!(*((o as usize + F_BACKING) as *const usize), primary as usize);
        assert_eq!(wrapper_of(primary as *mut c_void), Some(o));
        assert_eq!(wrapper_of(seg1 as *mut c_void), None);
        let mut segs = Vec::new();
        assert!(push_segments(o, &mut segs));
        assert_eq!(segs, vec![primary as *mut c_void]);
        assert_eq!(pop_spare(o), Some(seg1 as *mut c_void));

        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(o as *const *const usize)).add(2));
        assert_eq!(rel(o), 0);
        drop(Box::from_raw(primary));
        drop(Box::from_raw(seg1));
    }
}

unsafe extern "system" fn older_139(this: *mut c_void, a1: usize, a2: usize, a3: usize) -> HRESULT {
    rfake_slot139(this, a1, a2, a3);
    1
}
unsafe extern "system" fn newer_139(_: *mut c_void, _: usize, _: usize, _: usize) -> HRESULT {
    2
}
unsafe extern "system" fn pc_139(_: *mut c_void, _: usize, _: usize, _: usize) -> HRESULT {
    3
}

/// A title calling #139 reaches the backing list's layout guard (as `real.rs` installs it)
/// with its own return address: on the older layout the older handler runs with the title's
/// arguments, not the PC method; on the newer layout the primary is reset. The layout flag is
/// the test's own, so no other test sees it change.
#[test]
fn slot_139_keeps_the_title_caller_for_the_backing_layout_guard() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
    static NEWER: AtomicBool = AtomicBool::new(false);
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[2] = rfake_release as usize;
    vt[10] = rfake_reset as usize;
    vt[139] = super::super::guard::make_layout_split(super::super::guard::LayoutTargets {
        older: older_139 as usize,
        newer: newer_139 as usize,
        pc: pc_139 as usize,
        newer_layout: &NEWER,
    });
    let primary = Box::into_raw(Box::new(ResetFake { vt: vt.as_ptr(), refs: 1, reset_calls: 0, slot139_calls: 0, last_alloc: 0, last_pso: 0, last_arg3: 0 }));
    let seg1 = Box::into_raw(Box::new(ResetFake { vt: vt.as_ptr(), refs: 1, reset_calls: 0, slot139_calls: 0, last_alloc: 0, last_pso: 0, last_arg3: 0 }));
    let s = slot_139(forward(139), &NEWER);
    // the title: `sub rsp, 0x28; mov rax, s; call rax; add rsp, 0x28; ret` in a mapped image
    let code = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize };
    assert_ne!(code, 0);
    let mut c = vec![0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8];
    c.extend_from_slice(&(s as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    crate::modules::register_mapped(Arc::new(crate::modules::MappedModule {
        name: "title_list_139.exe".into(), path: "title_list_139.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
        exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true), stack_reserve: 0,
    }));
    unsafe {
        std::ptr::copy_nonoverlapping(c.as_ptr(), code as *mut u8, c.len());
        let title: unsafe extern "system" fn(*mut c_void, usize, usize, usize) -> HRESULT = std::mem::transmute(code);
        let runtime: unsafe extern "system" fn(*mut c_void, usize, usize, usize) -> HRESULT = std::mem::transmute(s);
        let o = wrap(primary as *mut c_void);
        activate_segment(o, primary as *mut c_void, seg1 as *mut c_void);

        // older layout: the title's call reaches the older handler on the active segment
        assert_eq!(title(o, 11, 22, 33), 1, "older layout: the older handler, not the PC method");
        assert_eq!(((*seg1).slot139_calls, (*seg1).last_alloc, (*seg1).last_pso, (*seg1).last_arg3), (1, 11, 22, 33));
        assert_eq!((*primary).reset_calls, 0);
        // the runtime still reaches the PC method
        assert_eq!(runtime(o, 0, 0, 0), 3);

        // newer layout: the title's call resets the primary and reclaims the split segment
        NEWER.store(true, Ordering::Release);
        assert_eq!(title(o, 0xA110_C002, 0x5555, 0), 0);
        assert_eq!(((*primary).reset_calls, (*primary).last_alloc, (*primary).last_pso), (1, 0xA110_C002, 0x5555));
        assert_eq!((*seg1).slot139_calls, 1);
        assert_eq!(*((o as usize + F_BACKING) as *const usize), primary as usize);
        assert_eq!(pop_spare(o), Some(seg1 as *mut c_void));

        crate::modules::unregister_mapped(code);
        VirtualFree(code as *mut _, 0, MEM_RELEASE);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(o as *const *const usize)).add(2));
        assert_eq!(rel(o), 0);
        drop(Box::from_raw(primary));
        drop(Box::from_raw(seg1));
    }
}

/// End-to-end `title_list` lifecycle for `title_textures::CLOSED`:
/// failed Close does not record, successful Close records the wrapper pointer, failed Reset
/// keeps it, successful Reset clears it, non-final Release keeps it, and final Release clears
/// it before freeing the wrapper address.
#[test]
fn title_list_close_reset_and_release_maintain_closed_tracking() {
    #[repr(C)]
    struct LifecycleFake {
        vt: *const usize,
        refs: u32,
        close_hr: HRESULT,
        reset_hr: HRESULT,
    }
    unsafe extern "system" fn lf_add_ref(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut LifecycleFake);
        f.refs += 1;
        f.refs
    }
    unsafe extern "system" fn lf_release(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut LifecycleFake);
        f.refs -= 1;
        f.refs
    }
    unsafe extern "system" fn lf_close(this: *mut c_void) -> HRESULT {
        (*(this as *mut LifecycleFake)).close_hr
    }
    unsafe extern "system" fn lf_reset(this: *mut c_void, _alloc: usize, _pso: usize) -> HRESULT {
        (*(this as *mut LifecycleFake)).reset_hr
    }
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[1] = lf_add_ref as usize;
    vt[2] = lf_release as usize;
    vt[9] = lf_close as usize;
    vt[10] = lf_reset as usize;
    let fake = Box::into_raw(Box::new(LifecycleFake { vt: vt.as_ptr(), refs: 1, close_hr: -1, reset_hr: -1 }));
    unsafe {
        let w = wrap(fake as *mut c_void);
        assert!(!super::super::title_textures::is_list_closed_for_test(w as usize));
        // Failed Close must not mark the list closed.
        assert_eq!(close(w), -1);
        assert!(!super::super::title_textures::is_list_closed_for_test(w as usize));
        // Successful Close marks the wrapper pointer closed.
        (*fake).close_hr = 0;
        assert_eq!(close(w), 0);
        assert!(super::super::title_textures::is_list_closed_for_test(w as usize));
        // Failed Reset leaves the old closed recording intact.
        assert_eq!(reset(w, 0, 0), -1);
        assert!(super::super::title_textures::is_list_closed_for_test(w as usize));
        // Successful Reset clears CLOSED so the reopened list does not keep a stale timestamp.
        (*fake).reset_hr = 0;
        assert_eq!(reset(w, 0, 0), 0);
        assert!(!super::super::title_textures::is_list_closed_for_test(w as usize));
        // Re-close, AddRef, non-final Release keeps CLOSED; final Release clears it.
        assert_eq!(close(w), 0);
        assert!(super::super::title_textures::is_list_closed_for_test(w as usize));
        assert_eq!(add_ref(w), 2);
        assert_eq!(release(w), 1);
        assert!(super::super::title_textures::is_list_closed_for_test(w as usize));
        assert_eq!(release(w), 0);
        assert!(!super::super::title_textures::is_list_closed_for_test(w as usize));
        drop(Box::from_raw(fake));
    }
}

/// After `fail_closed`, recording slots (e.g. #12 DrawInstanced, #25 SetPipelineState) no-op
/// safely without touching the closed standby's vtable, metadata slots (`0..=8`) still forward,
/// `Close` (#9) returns `E_FAIL` without touching the standby, and a successful `Reset` (#10)
/// restores `vtable()` so subsequent recording calls forward again.
#[test]
fn fail_closed_installs_noop_vtable_and_reset_restores_forwarding() {
    #[repr(C)]
    struct GuardFake {
        vt: *const usize,
        refs: u32,
        list_type: u32,
        get_type_calls: u32,
        close_calls: u32,
        reset_calls: u32,
        reset_hr: HRESULT,
        draw_calls: u32,
        set_pso_calls: u32,
        last_pso: usize,
    }
    unsafe extern "system" fn gf_qi(this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
        (*(this as *mut GuardFake)).refs += 1;
        *ppv = this;
        0
    }
    unsafe extern "system" fn gf_add_ref(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut GuardFake);
        f.refs += 1;
        f.refs
    }
    unsafe extern "system" fn gf_release(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut GuardFake);
        f.refs -= 1;
        f.refs
    }
    unsafe extern "system" fn gf_get_type(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut GuardFake);
        f.get_type_calls += 1;
        f.list_type
    }
    unsafe extern "system" fn gf_close(this: *mut c_void) -> HRESULT {
        (*(this as *mut GuardFake)).close_calls += 1;
        0
    }
    unsafe extern "system" fn gf_reset(this: *mut c_void, _alloc: usize, _pso: usize) -> HRESULT {
        let f = &mut *(this as *mut GuardFake);
        f.reset_calls += 1;
        f.reset_hr
    }
    unsafe extern "system" fn gf_draw(this: *mut c_void, _v: u32, _i: u32, _sv: u32, _si: u32) {
        (*(this as *mut GuardFake)).draw_calls += 1;
    }
    unsafe extern "system" fn gf_set_pso(this: *mut c_void, pso: usize) {
        let f = &mut *(this as *mut GuardFake);
        f.set_pso_calls += 1;
        f.last_pso = pso;
    }

    let mut vt = vec![0usize; LIST_SLOTS];
    vt[0] = gf_qi as usize;
    vt[1] = gf_add_ref as usize;
    vt[2] = gf_release as usize;
    vt[8] = gf_get_type as usize;
    vt[9] = gf_close as usize;
    vt[10] = gf_reset as usize;
    vt[12] = gf_draw as usize;
    vt[25] = gf_set_pso as usize;

    let make = |list_type: u32| {
        Box::into_raw(Box::new(GuardFake {
            vt: vt.as_ptr(),
            refs: 1,
            list_type,
            get_type_calls: 0,
            close_calls: 0,
            reset_calls: 0,
            reset_hr: 0,
            draw_calls: 0,
            set_pso_calls: 0,
            last_pso: 0,
        }))
    };
    let primary = make(2);
    let standby = make(2);
    unsafe {
        let w = wrap(primary as *mut c_void);
        let slot = |i: usize| *(*(w as *const *const usize)).add(i);

        // Normal wrapper forwards recording slots (#12, #25) to primary.
        let set_pso: unsafe extern "system" fn(*mut c_void, usize) = std::mem::transmute(slot(25));
        let draw: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) = std::mem::transmute(slot(12));
        set_pso(w, 0x1111);
        draw(w, 3, 1, 0, 0);
        assert_eq!(((*primary).set_pso_calls, (*primary).draw_calls), (1, 1));

        // Transition to fail_closed: swaps wrapper vtable onto failed_vtable().
        fail_closed(w, primary as *mut c_void, standby as *mut c_void, true);
        assert_eq!(*(w as *const usize), failed_vtable());
        assert_eq!(backing(w), Some(primary as *mut c_void), "backing must recognize failed_vtable");
        let mut segs = Vec::new();
        assert!(push_segments(w, &mut segs));
        assert_eq!(segs, vec![standby as *mut c_void]);

        // Recording slots through the live vtable no-op and never touch standby or primary.
        let set_pso_failed: unsafe extern "system" fn(*mut c_void, usize) = std::mem::transmute(slot(25));
        let draw_failed: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) = std::mem::transmute(slot(12));
        set_pso_failed(w, 0x2222);
        draw_failed(w, 6, 1, 0, 0);
        assert_eq!(((*primary).set_pso_calls, (*primary).draw_calls), (1, 1));
        assert_eq!(((*standby).set_pso_calls, (*standby).draw_calls), (0, 0));

        // Metadata slot #8 (GetType) still forwards; Close (#9) returns E_FAIL without hitting standby.
        let get_type: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(8));
        assert_eq!(get_type(w), 2);
        assert_eq!((*standby).get_type_calls, 1);
        let close_fn: unsafe extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(slot(9));
        assert_eq!(close_fn(w), crate::util::E_FAIL);
        assert_eq!((*standby).close_calls, 0);
        assert!(!super::super::title_textures::is_list_closed_for_test(w as usize));

        // A failing Reset keeps failed_vtable installed so recording remains guarded.
        (*standby).reset_hr = crate::util::E_FAIL;
        let reset_fn: unsafe extern "system" fn(*mut c_void, usize, usize) -> HRESULT = std::mem::transmute(slot(10));
        assert_eq!(reset_fn(w, 0xA110, 0x3333), crate::util::E_FAIL);
        assert_eq!((*standby).reset_calls, 1);
        assert_eq!(*(w as *const usize), failed_vtable());
        let set_pso_still_failed: unsafe extern "system" fn(*mut c_void, usize) = std::mem::transmute(slot(25));
        set_pso_still_failed(w, 0x4444);
        assert_eq!((*standby).set_pso_calls, 0);

        // A succeeding Reset restores vtable(), so subsequent recording calls forward again.
        (*standby).reset_hr = 0;
        assert_eq!(reset_fn(w, 0xA110, 0x5555), 0);
        assert_eq!((*standby).reset_calls, 2);
        assert_eq!(*(w as *const usize), vtable());
        let set_pso_ok: unsafe extern "system" fn(*mut c_void, usize) = std::mem::transmute(slot(25));
        let draw_ok: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32) = std::mem::transmute(slot(12));
        set_pso_ok(w, 0x6666);
        draw_ok(w, 9, 1, 0, 0);
        assert_eq!(((*standby).set_pso_calls, (*standby).last_pso, (*standby).draw_calls), (1, 0x6666, 1));

        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(2));
        assert_eq!(rel(w), 0);
        assert_eq!(((*primary).refs, (*standby).refs), (0, 0));
        drop(Box::from_raw(primary));
        drop(Box::from_raw(standby));
    }
}

/// On a `fail_closed` wrapper, slot #139 no-ops when the older console layout is active (never
/// forwarding to the closed standby) and still routes to `reset` when the newer layout is active,
/// restoring `vtable()`.
#[test]
fn fail_closed_slot_139_noops_on_older_layout_and_resets_on_newer_layout() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};

    static NEWER: AtomicBool = AtomicBool::new(false);
    let mut vt = vec![0usize; LIST_SLOTS];
    vt[2] = rfake_release as usize;
    vt[10] = rfake_reset as usize;
    vt[139] = rfake_slot139 as usize;

    let make = || {
        Box::into_raw(Box::new(ResetFake {
            vt: vt.as_ptr(),
            refs: 1,
            reset_calls: 0,
            slot139_calls: 0,
            last_alloc: 0,
            last_pso: 0,
            last_arg3: 0,
        }))
    };
    let primary = make();
    let standby = make();
    let custom_failed = build_failed_vtable(&NEWER);
    let s139 = custom_failed[139];

    let code = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize };
    assert_ne!(code, 0);
    let mut c = vec![0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8];
    c.extend_from_slice(&(s139 as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    crate::modules::register_mapped(Arc::new(crate::modules::MappedModule {
        name: "title_list_failed_139.exe".into(),
        path: "title_list_failed_139.exe".into(),
        base: code,
        size: 0x1000,
        entry_rva: 0,
        is_dll: false,
        exports: Default::default(),
        tls_callbacks: Mutex::new(Vec::new()),
        no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true),
        stack_reserve: 0,
    }));

    unsafe {
        std::ptr::copy_nonoverlapping(c.as_ptr(), code as *mut u8, c.len());
        let title: unsafe extern "system" fn(*mut c_void, usize, usize, usize) -> HRESULT = std::mem::transmute(code);
        let runtime: unsafe extern "system" fn(*mut c_void, usize, usize, usize) -> HRESULT = std::mem::transmute(s139);
        let w = wrap(primary as *mut c_void);
        fail_closed(w, primary as *mut c_void, standby as *mut c_void, true);
        assert_eq!(*(w as *const usize), failed_vtable());

        // Older layout: slot #139 is a safe no-op for both title and runtime callers.
        assert_eq!(title(w, 11, 22, 33), 0);
        assert_eq!(runtime(w, 44, 55, 66), 0);
        assert_eq!(((*standby).slot139_calls, (*standby).reset_calls, (*primary).reset_calls), (0, 0, 0));
        assert_eq!(*(w as *const usize), failed_vtable());

        // Newer layout: title slot #139 reaches reset_139 -> reset and restores vtable().
        NEWER.store(true, Ordering::Release);
        assert_eq!(title(w, 0xA110_C009, 0x7777, 0), 0);
        assert_eq!((*standby).slot139_calls, 0);
        assert_eq!(((*standby).reset_calls, (*standby).last_alloc, (*standby).last_pso), (1, 0xA110_C009, 0x7777));
        assert_eq!(*(w as *const usize), vtable());

        crate::modules::unregister_mapped(code);
        VirtualFree(code as *mut _, 0, MEM_RELEASE);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(w as *const *const usize)).add(2));
        assert_eq!(rel(w), 0);
        assert_eq!(((*primary).refs, (*standby).refs), (0, 0));
        drop(Box::from_raw(primary));
        drop(Box::from_raw(standby));
    }
}

/// Audit invariant on `failed_vtable()`: slot #148 (`AllocateUploadMemory -> *mut u8`) routes
/// straight to `failed_allocate_upload_memory` (never touching the closed standby's COM vtable),
/// and every other slot in `11..LIST_SLOTS` except `#139` is `noop_ret0` and safely returns 0
/// without reaching the closed standby.
#[test]
fn fail_closed_slot_148_and_all_recording_slots_never_touch_closed_standby() {
    use std::sync::atomic::AtomicBool;
    static NEWER: AtomicBool = AtomicBool::new(false);
    static STANDBY_HIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    unsafe extern "system" fn boom_slot(_this: *mut c_void) -> usize {
        STANDBY_HIT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        0xDEAD_BEEF
    }

    let built = build_failed_vtable(&NEWER);
    assert_eq!(built[148], failed_allocate_upload_memory as usize);
    for slot in 11..LIST_SLOTS {
        if slot == 139 || slot == 148 {
            continue;
        }
        assert_eq!(built[slot], noop_ret0 as usize, "slot #{slot} should be noop_ret0 on failed_vtable");
    }

    let mut vt = vec![boom_slot as usize; LIST_SLOTS];
    vt[2] = fake_release as usize;
    let make = || Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
    let primary = make();
    let standby = make();
    let before = STANDBY_HIT.load(std::sync::atomic::Ordering::SeqCst);
    unsafe {
        let w = wrap(primary as *mut c_void);
        fail_closed(w, primary as *mut c_void, standby as *mut c_void, true);
        let slot = |i: usize| *(*(w as *const *const usize)).add(i);

        // Call every recording slot (11..LIST_SLOTS except #139/#148) on the failed wrapper.
        for i in 11..LIST_SLOTS {
            if i == 139 || i == 148 {
                continue;
            }
            let f: unsafe extern "system" fn(*mut c_void, usize, usize, usize) -> usize = std::mem::transmute(slot(i));
            assert_eq!(f(w, 1, 2, 3), 0, "recording slot #{i} must return 0");
        }
        // Call #148 (`AllocateUploadMemory`): bypasses standby COM vtable completely (returns null
        // in unit tests without UMA, or valid UMA pointer when UMA is initialized).
        let alloc148: unsafe extern "system" fn(*mut c_void, usize, usize) -> *mut u8 = std::mem::transmute(slot(148));
        let _ptr = alloc148(w, 64, 16);
        assert_eq!(STANDBY_HIT.load(std::sync::atomic::Ordering::SeqCst), before);

        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(2));
        assert_eq!(rel(w), 0);
        drop(Box::from_raw(primary));
        drop(Box::from_raw(standby));
    }
}

#[test]
fn sharded_live_wrappers_and_primary_map_teardown_respects_generation_across_shards() {
    let vt = vec![fake_release as usize; 4];
    let mut primaries = Vec::new();
    let mut wrappers = Vec::new();
    for _ in 0..80 {
        let p = Box::into_raw(Box::new(Fake { vt: vt.as_ptr(), refs: 1 }));
        let tracked_gen = next_wrapper_gen();
        let layout = std::alloc::Layout::from_size_align(OBJECT_BYTES, 64).unwrap();
        let w = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!w.is_null());
        unsafe {
            *(w as *mut usize) = vtable();
            *(w.add(F_TRACKED) as *mut u64) = tracked_gen;
            *(w.add(F_PRIMARY) as *mut usize) = p as usize;
            *(w.add(F_BACKING) as *mut usize) = p as usize;
        }
        LIVE_WRAPPERS.insert(w as usize, tracked_gen);
        PRIMARY_TO_WRAPPER.insert(p as usize, (w as usize, tracked_gen));
        assert!(is_live_wrapper_for_test(w as usize));
        assert!(is_live_wrapper_gen_for_test(w as usize, tracked_gen));
        assert!(has_primary_mapping_for_test(p as usize));
        assert_eq!(peek_primary_wrapper(p as usize), Some((w as usize, tracked_gen)));
        primaries.push(p);
        wrappers.push((w as usize, tracked_gen));
    }

    for (&p, &(w, g)) in primaries.iter().zip(wrappers.iter()) {
        // Stale generation must not tear down or remove the live entry.
        teardown_wrapper_if_live(p as usize, w, g.wrapping_add(1));
        assert!(is_live_wrapper_gen_for_test(w, g));
        assert_eq!(peek_primary_wrapper(p as usize), Some((w, g)));

        // Exact generation tears down cleanly across both sharded tables.
        teardown_wrapper_if_live(p as usize, w, g);
        assert!(!is_live_wrapper_for_test(w));
        assert!(!has_primary_mapping_for_test(p as usize));
        assert_eq!(peek_primary_wrapper(p as usize), None);
        unsafe { drop(Box::from_raw(p)) };
    }
}
