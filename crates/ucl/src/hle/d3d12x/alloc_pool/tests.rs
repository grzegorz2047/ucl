#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// Whether this thread can take STATE, waiting up to 2 s while another thread holds it: other
/// tests and the late-release worker take STATE for a moment at any time. A guard held by this
/// thread never lets go, so a callback run under the submit path's own guard still fails.
fn state_free_on_this_thread() -> bool {
    let started = std::time::Instant::now();
    loop {
        match STATE.try_lock() {
            Ok(_) => return true,
            Err(std::sync::TryLockError::WouldBlock) if started.elapsed() < std::time::Duration::from_secs(2) => std::thread::yield_now(),
            Err(_) => return false,
        }
    }
}

/// When a title list goes, the segments that recorded its put-off dispatches on its own
/// allocator hold neither the PC allocator it stands for now nor the ones put aside: `forget`
/// then releases those the GPU is done with (they were left behind, with what was held on them).
#[test]
fn the_own_allocator_of_a_list_that_goes_is_held_by_none_of_its_segments() {
    let (own, now, aside, other) = (0x1000usize, 0x2000usize, 0x3000usize, 0x4000usize);
    let (seg, old_seg, elsewhere) = (0x5000usize, 0x6000usize, 0x7000usize);
    let mut s = State::default();
    s.cur.insert(own, now);
    s.aside.insert(own, vec![aside]);
    move_list(&mut s, seg, now);
    move_list(&mut s, old_seg, aside);
    move_list(&mut s, elsewhere, other);
    assert!(!unsafe { backing_free_for_test(&s.backings[&now]) });
    unpin_users_in(&mut s, own);
    assert!(unsafe { backing_free_for_test(&s.backings[&now]) && backing_free_for_test(&s.backings[&aside]) }, "nothing holds them");
    assert!(!s.of_list.contains_key(&seg) && !s.of_list.contains_key(&old_seg));
    assert_eq!(s.of_list.get(&elsewhere), Some(&other), "a list on another allocator keeps its hold");
    assert!(s.backings[&other].users.contains(&elsewhere));
}

#[test]
fn retiring_own_allocator_waits_for_the_entire_namespace_and_drops_once() {
    use super::super::real::{self, dispatch_chain};
    use std::sync::atomic::{AtomicBool, AtomicU32};

    #[repr(C)]
    struct Mock {
        vt: *const usize,
        refs: AtomicU32,
        final_drops: AtomicU32,
        dropped_unlocked: AtomicBool,
        saw_removed: AtomicBool,
        completed: AtomicU64,
        poll_outside_state: AtomicBool,
        pin_on_poll: AtomicUsize,
    }
    unsafe extern "system" fn qi(_: *mut c_void, _: *const c_void, out: *mut *mut c_void) -> i32 {
        *out = std::ptr::null_mut();
        0x80004002u32 as i32
    }
    unsafe extern "system" fn add_ref(p: *mut c_void) -> u32 {
        (*p.cast::<Mock>()).refs.fetch_add(1, Ordering::AcqRel) + 1
    }
    unsafe extern "system" fn release(p: *mut c_void) -> u32 {
        let m = &*p.cast::<Mock>();
        let n = m.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if n == 0 {
            m.dropped_unlocked.store(state_free_on_this_thread(), Ordering::Release);
            m.final_drops.fetch_add(1, Ordering::AcqRel);
        }
        n
    }
    unsafe extern "system" fn completed(p: *mut c_void) -> u64 {
        let m = &*p.cast::<Mock>();
        let value = m.completed.load(Ordering::Acquire);
        if value == u64::MAX { m.saw_removed.store(true, Ordering::Release); }
        if state_free_on_this_thread() {
            sweep_own_allocators(); // a nested sweep cannot own the same batch
            let key = if value == 7 { m.pin_on_poll.swap(0, Ordering::AcqRel) } else { 0 };
            if key != 0 {
                let mut g = STATE.lock().unwrap();
                backing_mut(g.as_mut().unwrap(), key).submit_pins += 1;
            }
            m.poll_outside_state.store(true, Ordering::Release);
        }
        value
    }
    extern "system" fn unexpected() { std::process::abort(); }
    fn mock() -> &'static mut Mock {
        let mut vt = [unexpected as usize; 16];
        vt[0] = qi as usize;
        vt[1] = add_ref as usize;
        vt[2] = release as usize;
        vt[8] = completed as usize;
        vt[9] = 0; // stop the adoption scan at the last public allocator method
        Box::leak(Box::new(Mock {
            vt: Box::leak(Box::new(vt)).as_ptr(),
            refs: AtomicU32::new(1),
            final_drops: AtomicU32::new(0),
            dropped_unlocked: AtomicBool::new(false),
            saw_removed: AtomicBool::new(false),
            completed: AtomicU64::new(0),
            poll_outside_state: AtomicBool::new(false),
            pin_on_poll: AtomicUsize::new(0),
        }))
    }

    for swapped in [false, true] {
        let owner = mock();
        let key = std::ptr::from_mut(&mut *owner) as usize;
        let other = swapped.then(mock);
        let raw = other.as_deref().map_or(key, |m| std::ptr::from_ref(m) as usize);
        let progress = mock();
        let fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut *progress).cast()) };
        let a = unsafe {
            real::adopt(key as *mut c_void, real::Kind::CommandAllocator);
            ID3D12CommandAllocator::from_raw(key as *mut c_void)
        };
        {
            let mut g = STATE.lock().unwrap();
            let s = global_state(&mut g);
            if swapped {
                s.cur_insert(key, raw);
                s.aside.insert(key, vec![key]);
            }
            move_list(s, key + 1, key);
            move_list(s, key + 2, raw);
            backing_mut(s, raw).marks.insert(key, (fence, 7));
        }
        dispatch_chain::insert_empty_recordings_for_test(key);
        retire_own_allocator(a);
        progress.completed.store(u64::MAX, Ordering::Release);
        let start = std::time::Instant::now();
        while !progress.saw_removed.load(Ordering::Acquire) {
            sweep_own_allocators();
            assert!(start.elapsed().as_secs() < 3);
            std::thread::yield_now();
        }
        assert_eq!(owner.refs.load(Ordering::Acquire), 1);
        assert!(dispatch_chain::has_recordings_entry_for_test(key));
        // A queue reserves the same backing during the unlocked completion query.
        progress.pin_on_poll.store(raw, Ordering::Release);
        progress.completed.store(7, Ordering::Release);
        let start = std::time::Instant::now();
        let mut confirmed_pin = false;
        loop {
            sweep_own_allocators();
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            if s.backings.get(&raw).is_some_and(|b| b.submit_pins == 1)
                && s.retiring_own.iter().any(|a| a.as_raw() as usize == key) {
                if confirmed_pin {
                    let detached = !s.of_list.contains_key(&(key + 1)) && !s.of_list.contains_key(&(key + 2))
                        && s.backings[&key].users.is_empty() && s.backings[&raw].users.is_empty();
                    let drops = owner.final_drops.load(Ordering::Acquire);
                    s.backings.get_mut(&raw).unwrap().submit_pins = 0;
                    drop(g);
                    assert!(detached);
                    assert_eq!(drops, 0);
                    break;
                }
                confirmed_pin = true;
            }
            drop(g);
            assert!(start.elapsed().as_secs() < 3);
            std::thread::yield_now();
        }
        let start = std::time::Instant::now();
        while owner.final_drops.load(Ordering::Acquire) == 0 {
            sweep_own_allocators();
            assert!(start.elapsed().as_secs() < 3);
            std::thread::yield_now();
        }
        sweep_own_allocators();
        assert_eq!(owner.final_drops.load(Ordering::Acquire), 1);
        assert!(owner.dropped_unlocked.load(Ordering::Acquire));
        assert!(progress.poll_outside_state.load(Ordering::Acquire));
        if let Some(other) = other { assert_eq!(other.final_drops.load(Ordering::Acquire), 1); }
        assert!(!dispatch_chain::has_recordings_entry_for_test(key));
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert!(!s.backings.contains_key(&key) && !s.backings.contains_key(&raw));
        assert!(!s.cur.contains_key(&key) && !s.aside.contains_key(&key));
    }
}

#[test]
fn release_probe_transfers_only_the_logical_final_reference() {
    use std::cell::Cell;
    let refs = Cell::new(1u32);
    let retained = Cell::new(0u32);
    let (remaining, transferred) = release_with_probe(
        || refs.set(refs.get() + 1),
        || {
            refs.set(refs.get() - 1);
            refs.get()
        },
        || {
            retained.set(retained.get() + 1);
            true
        },
    );
    assert_eq!((remaining, transferred, refs.get(), retained.get()), (0, true, 1, 1));
    refs.set(refs.get() - 1); // the out-of-lock sweep releases the transferred probe
    assert_eq!(refs.get(), 0);

    refs.set(2);
    retained.set(0);
    let (remaining, transferred) = release_with_probe(
        || refs.set(refs.get() + 1),
        || {
            refs.set(refs.get() - 1);
            refs.get()
        },
        || {
            retained.set(retained.get() + 1);
            true
        },
    );
    assert_eq!((remaining, transferred, refs.get(), retained.get()), (1, false, 1, 0));
}

#[test]
fn release_probe_retries_a_same_address_backing_replacement() {
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    static REPLACE: AtomicBool = AtomicBool::new(false);
    static KEY: AtomicUsize = AtomicUsize::new(0);
    #[repr(C)]
    struct Object { vtable: *const usize, value: AtomicU64, refs: AtomicU32 }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        if REPLACE.swap(false, Ordering::Relaxed) {
            let gone = {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                let key = KEY.load(Ordering::Relaxed);
                let gone = s.backings.remove(&key).unwrap();
                backing_mut(s, key);
                gone
            };
            drop(gone);
        }
        (*this.cast::<Object>()).value.load(Ordering::Acquire)
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let o = &*this.cast::<Object>();
        o.refs.fetch_add(1, Ordering::AcqRel) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let o = &*this.cast::<Object>();
        o.refs.fetch_sub(1, Ordering::AcqRel) - 1
    }
    extern "system" fn unexpected_call() { std::process::abort(); }
    const SLOT: usize = size_of::<usize>();
    let fence_vtable = Box::leak(Box::new([unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT]));
    fence_vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
    fence_vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    fence_vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let allocator_vtable = Box::leak(Box::new([unexpected_call as usize, add_ref as usize, release as usize]));
    let fence_object = Box::leak(Box::new(Object {
        vtable: fence_vtable.as_ptr(), value: AtomicU64::new(1), refs: AtomicU32::new(1),
    }));
    let allocator_object = Box::leak(Box::new(Object {
        vtable: allocator_vtable.as_ptr(), value: AtomicU64::new(0), refs: AtomicU32::new(2),
    }));
    let fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut *fence_object).cast()) };
    let root = unsafe { ID3D12CommandAllocator::from_raw(std::ptr::from_mut(&mut *allocator_object).cast()) };
    let caller_probe = unsafe { ID3D12CommandAllocator::from_raw(root.as_raw()) };
    let key = root.as_raw() as usize;
    let first_generation = {
        let mut g = STATE.lock().unwrap();
        let backing = backing_mut(global_state(&mut g), key);
        backing.marks.insert(7, (fence.clone(), 2));
        backing.generation
    };
    KEY.store(key, Ordering::Relaxed);
    REPLACE.store(true, Ordering::Relaxed);
    let retained = unsafe { retain_release_probe(caller_probe.as_raw()) };
    if retained { std::mem::forget(caller_probe) } else { drop(caller_probe) }
    let replacement = {
        let mut g = STATE.lock().unwrap();
        g.as_mut().unwrap().backings.remove(&key).unwrap()
    };
    assert!(!replacement.release_owner.is_some());
    assert_ne!(replacement.generation, first_generation);
    drop(replacement);
    drop(root);
    drop(fence);
    assert!(!retained, "the replacement must be probed before accepting the caller's reference");
    assert_eq!(
        (allocator_object.refs.load(Ordering::Acquire), fence_object.refs.load(Ordering::Acquire)),
        (0, 0),
    );
}

#[test]
fn completion_queries_run_outside_allocator_state() {
    use std::cell::Cell;
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static OUTSIDE: AtomicBool = AtomicBool::new(false);
    static MUTATE: AtomicBool = AtomicBool::new(false);
    static MUTATE_BACKING: AtomicUsize = AtomicUsize::new(0);
    #[repr(C)]
    struct Fence {
        vtable: *const usize,
        value: Cell<u64>,
        refs: Cell<u32>,
    }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        let outside = state_free_on_this_thread();
        OUTSIDE.store(outside, Ordering::Relaxed);
        if outside && MUTATE.swap(false, Ordering::Relaxed) {
            let mut g = STATE.lock().unwrap();
            if let Some(backing) = g
                .as_mut()
                .and_then(|s| s.backings.get_mut(&MUTATE_BACKING.load(Ordering::Relaxed)))
            {
                backing.submit_pins += 1;
            }
        }
        (*this.cast::<Fence>()).value.get()
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() + 1);
        f.refs.get()
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() - 1);
        f.refs.get()
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    const SLOT: usize = size_of::<usize>();
    let mut vtable = [unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
    vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let mut object = Fence { vtable: vtable.as_ptr(), value: Cell::new(0), refs: Cell::new(1) };
    let fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut object).cast()) };
    let (list, lifetime) = (0x7ffe_6a01usize, 17u64);
    {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        s.list_lifetimes.insert(list, lifetime);
        s.recordings.insert(list, 3);
        s.last_submit.insert(list, LastSubmit { queue: 0x81, fence: fence.clone(), value: 1, recording: 3 });
    }

    OUTSIDE.store(false, Ordering::Relaxed);
    assert_eq!(unsafe { note_resubmits(0x81usize as *mut c_void, &[list as *mut c_void]) }, 1);
    assert!(OUTSIDE.load(Ordering::Relaxed), "resubmit polling must not hold STATE");
    OUTSIDE.store(false, Ordering::Relaxed);
    assert!(in_flight(list));
    assert!(OUTSIDE.load(Ordering::Relaxed), "in-flight polling must not hold STATE");
    object.value.set(1);
    OUTSIDE.store(false, Ordering::Relaxed);
    assert!(!in_flight(list));
    assert!(OUTSIDE.load(Ordering::Relaxed), "completed polling must not hold STATE");

    let alloc = 0x7ffe_6a02usize;
    {
        let mut g = STATE.lock().unwrap();
        backing_mut(g.as_mut().unwrap(), alloc).marks.insert(0x81, (fence.clone(), 2));
    }
    OUTSIDE.store(false, Ordering::Relaxed);
    assert!(unsafe { allocator_in_flight(alloc) });
    assert!(OUTSIDE.load(Ordering::Relaxed), "allocator polling must not hold STATE");

    object.value.set(2);
    MUTATE_BACKING.store(alloc, Ordering::Relaxed);
    MUTATE.store(true, Ordering::Relaxed);
    OUTSIDE.store(false, Ordering::Relaxed);
    assert!(
        unsafe { allocator_in_flight(alloc) },
        "a state change during the unlocked probe must fail closed",
    );
    assert!(OUTSIDE.load(Ordering::Relaxed), "allocator callback must be able to reenter STATE");

    let backing = {
        let mut g = STATE.lock().unwrap();
        g.as_mut().unwrap().backings.remove(&alloc).unwrap()
    };
    drop(backing);
    {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.last_submit.remove(&list);
        s.recordings.remove(&list);
        s.list_lifetimes.remove(&list);
    }
    drop(fence);
    assert_eq!(object.refs.get(), 0);
}

#[test]
fn submit_marking_calls_out_unlocked_and_revalidates_the_queue_marker() {
    use std::cell::Cell;
    use std::mem::{offset_of, size_of};

    #[repr(C)]
    struct Fence {
        vtable: *const usize,
        refs: Cell<u32>,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() + 1);
        f.refs.get()
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() - 1);
        f.refs.get()
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    const SLOT: usize = size_of::<usize>();
    let mut vtable = [unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let mut first_object = Fence { vtable: vtable.as_ptr(), refs: Cell::new(1) };
    let mut old_object = Fence { vtable: vtable.as_ptr(), refs: Cell::new(1) };
    let mut new_object = Fence { vtable: vtable.as_ptr(), refs: Cell::new(1) };
    let first_fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut first_object).cast()) };
    let old_fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut old_object).cast()) };
    let new_fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut new_object).cast()) };

    let (first_list, first_queue) = (0x7ffe_6b01usize, 0x7ffe_6b02usize);
    let pending = begin_submit(&[first_list as *mut c_void]).unwrap().execution_possible();
    assert!(pending.finish_with_queue_ops(
        first_queue,
        || {
            assert!(state_free_on_this_thread(), "fence creation must run outside STATE");
            Some(first_fence.clone())
        },
        |_, value| {
            assert!(state_free_on_this_thread(), "queue Signal must run outside STATE");
            assert_eq!(value, 1);
            true
        },
    ));
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.last_submit[&first_list].value, 1);
        assert!(!s.submit_pins.contains_key(&(first_list, s.list_lifetimes[&first_list])));
    }

    let failed_list = 0x7ffe_6b05usize;
    let failed = begin_submit(&[failed_list as *mut c_void]).unwrap().execution_possible();
    assert!(!failed.finish_with_queue_ops(first_queue, || unreachable!(), |_, value| {
        assert_eq!(value, 2);
        false
    }));
    let retried = begin_submit(&[failed_list as *mut c_void]).unwrap().execution_possible();
    assert!(retried.finish_with_queue_ops(first_queue, || unreachable!(), |_, value| {
        assert_eq!(value, 3, "a failed Signal leaves a gap instead of colliding with a retry");
        true
    }));
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        let lifetime = s.list_lifetimes[&failed_list];
        assert_eq!(s.submit_pins.get(&(failed_list, lifetime)), Some(&1), "the failed submit stays pinned");
        assert_eq!(s.last_submit[&failed_list].value, 3);
    }

    let (outer_list, inner_list) = (0x7ffe_6b06usize, 0x7ffe_6b07usize);
    let outer = begin_submit(&[outer_list as *mut c_void]).unwrap().execution_possible();
    let inner = begin_submit(&[inner_list as *mut c_void]).unwrap().execution_possible();
    assert!(super::super::queue_submit::with(first_queue, || {
        outer.finish_with_queue_ops(first_queue, || unreachable!(), |_, outer_value| {
            assert_eq!(outer_value, 4);
            assert!(super::super::queue_submit::with(first_queue, || {
                inner.finish_with_queue_ops(first_queue, || unreachable!(), |_, inner_value| {
                    assert_eq!(inner_value, 5, "same-thread re-entry reserves a distinct value");
                    true
                })
            }));
            true
        })
    }));
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!((s.last_submit[&outer_list].value, s.last_submit[&inner_list].value), (4, 5));
    }

    let (reused_list, reused_queue) = (0x7ffe_6b03usize, 0x7ffe_6b04usize);
    let pending = begin_submit(&[reused_list as *mut c_void]).unwrap().execution_possible();
    assert!(!pending.finish_with_queue_ops(
        reused_queue,
        || Some(old_fence.clone()),
        |_, value| {
            assert!(state_free_on_this_thread(), "queue invalidation can run while Signal is outside STATE");
            assert_eq!(value, 1);
            STATE.lock().unwrap().as_mut().unwrap().fences.insert(
                reused_queue,
                Arc::new(QueueFence::new(new_fence.clone())),
            );
            true
        },
    ), "a replacement raw-address generation must not receive the old submit's mark");
    let (markers, submits) = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        assert!(!s.last_submit.contains_key(&reused_list));
        let lifetime = s.list_lifetimes[&reused_list];
        assert_eq!(s.submit_pins.get(&(reused_list, lifetime)), Some(&1));
        assert_eq!(s.fences[&reused_queue].fence.as_raw(), new_fence.as_raw());
        s.submit_pins.remove(&(reused_list, lifetime));
        s.list_lifetimes.remove(&reused_list);
        let markers = [s.fences.remove(&first_queue), s.fences.remove(&reused_queue)];
        let submits = [
            s.last_submit.remove(&first_list),
            s.last_submit.remove(&failed_list),
            s.last_submit.remove(&outer_list),
            s.last_submit.remove(&inner_list),
        ];
        let failed_lifetime = s.list_lifetimes.remove(&failed_list).unwrap();
        s.submit_pins.remove(&(failed_list, failed_lifetime));
        s.list_lifetimes.remove(&first_list);
        s.list_lifetimes.remove(&outer_list);
        s.list_lifetimes.remove(&inner_list);
        (markers, submits)
    };
    drop(markers);
    drop(submits);
    drop(first_fence);
    drop(old_fence);
    drop(new_fence);
    assert_eq!((first_object.refs.get(), old_object.refs.get(), new_object.refs.get()), (0, 0, 0));
}

#[test]
fn submission_receipt_keeps_exact_marker_and_failure_is_untracked() {
    use std::cell::Cell;
    use std::mem::{offset_of, size_of};

    #[repr(C)]
    struct Fence {
        vtable: *const usize,
        value: Cell<u64>,
        refs: Cell<u32>,
    }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        (*this.cast::<Fence>()).value.get()
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() + 1);
        f.refs.get()
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() - 1);
        f.refs.get()
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    const SLOT: usize = size_of::<usize>();
    let mut vtable = [unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
    vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let mut old_object = Fence { vtable: vtable.as_ptr(), value: Cell::new(0), refs: Cell::new(1) };
    let mut new_object = Fence { vtable: vtable.as_ptr(), value: Cell::new(1), refs: Cell::new(1) };
    let old_fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut old_object).cast()) };
    let new_fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut new_object).cast()) };
    let (list, second_list, failed_list, queue) =
        (0x7ffe_6c01usize, 0x7ffe_6c02usize, 0x7ffe_6c03usize, 0x7ffe_6c04usize);

    let receipt = begin_submit(&[list as *mut c_void])
        .unwrap()
        .execution_possible()
        .finish_with_queue_ops_receipted(queue, || Some(old_fence.clone()), |_, value| value == 1)
        .expect("the successful Signal has an exact receipt");
    assert!(!receipt.is_complete());
    let receipt_refs = old_object.refs.get();
    let receipt_clone = receipt.clone();
    assert_eq!(old_object.refs.get(), receipt_refs, "receipt clone called COM AddRef");
    drop(receipt_clone);
    assert_eq!(old_object.refs.get(), receipt_refs, "receipt clone called COM Release");
    let second_receipt = begin_submit(&[second_list as *mut c_void])
        .unwrap()
        .execution_possible()
        .finish_with_queue_ops_receipted(queue, || unreachable!(), |_, value| value == 2)
        .expect("the same queue marker makes another receipt");
    assert_eq!(receipt.fence_identity(), second_receipt.fence_identity());

    let old_marker = STATE.lock().unwrap().as_mut().unwrap().fences.insert(
        queue,
        Arc::new(QueueFence::new(new_fence.clone())),
    );
    drop(old_marker);
    assert!(!receipt.is_complete(), "a complete replacement marker cannot satisfy an old receipt");
    assert!(!second_receipt.is_complete());
    old_object.value.set(2);
    assert!(receipt.is_complete());
    assert!(second_receipt.is_complete());

    let failed = begin_submit(&[failed_list as *mut c_void]).unwrap().execution_possible();
    assert!(failed
        .finish_with_queue_ops_receipted(queue, || unreachable!(), |_, value| {
            assert_eq!(value, 1);
            false
        })
        .is_none());
    let (marker, submit, second_submit) = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        let lifetime = s.list_lifetimes[&failed_list];
        assert_eq!(s.submit_pins.get(&(failed_list, lifetime)), Some(&1), "untracked execution remains pinned");
        s.submit_pins.remove(&(failed_list, lifetime));
        s.list_lifetimes.remove(&failed_list);
        s.list_lifetimes.remove(&list);
        s.list_lifetimes.remove(&second_list);
        (s.fences.remove(&queue), s.last_submit.remove(&list), s.last_submit.remove(&second_list))
    };
    drop(marker);
    drop(submit);
    drop(second_submit);
    drop(receipt);
    drop(second_receipt);
    drop(old_fence);
    drop(new_fence);
    assert_eq!((old_object.refs.get(), new_object.refs.get()), (0, 0));
}

#[test]
fn released_namespace_keeps_busy_made_backing_until_retirement() {
    let (alloc, made) = (0x7ffe_6100usize, 0x7ffe_6200usize);
    {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        s.cur_insert(alloc, made);
        s.backings.insert(made, Backing { submit_pins: 1, ..Default::default() });
    }
    assert!(unsafe { allocator_in_flight(alloc) });
    unsafe { forget(alloc) };
    {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        assert!(s.backings[&made].retire_when_free);
        assert_eq!(s.backings[&made].submit_pins, 1);
        assert!(!s.cur.contains_key(&alloc));
        s.backings.remove(&made); // synthetic raw has no COM reference to sweep
    }
}

#[test]
fn absent_free_made_backing_is_scheduled_for_release_once() {
    let (alloc, made) = (0x7ffe_6300usize, 0x7ffe_6400usize);
    let mut state = State::default();
    state.cur.insert(alloc, made);
    state.aside.insert(alloc, vec![made, alloc, made]);
    let (release, owners) = unsafe { forget_in(&mut state, alloc, &HashSet::new()) };
    assert_eq!(release, vec![made]);
    assert!(owners.is_empty());
    assert!(!state.cur.contains_key(&alloc) && !state.aside.contains_key(&alloc));
}

#[test]
fn transferred_owner_is_released_once_outside_state_after_logical_forget() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    #[repr(C)]
    struct FakeAllocator {
        vtable: *const usize,
        refs: AtomicU32,
        releases: AtomicU32,
        release_outside_state: AtomicBool,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let object = &*this.cast::<FakeAllocator>();
        object.refs.fetch_add(1, Ordering::AcqRel) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let object = &*this.cast::<FakeAllocator>();
        if state_free_on_this_thread() {
            object.release_outside_state.store(true, Ordering::Release);
        }
        object.releases.fetch_add(1, Ordering::AcqRel);
        object.refs.fetch_sub(1, Ordering::AcqRel) - 1
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    let vtable = Box::leak(Box::new([unexpected_call as usize, add_ref as usize, release as usize]));
    let object = Box::leak(Box::new(FakeAllocator {
        vtable: vtable.as_ptr(),
        refs: AtomicU32::new(1),
        releases: AtomicU32::new(0),
        release_outside_state: AtomicBool::new(false),
    }));
    let raw = std::ptr::from_mut(&mut *object).cast::<c_void>();
    let owner = unsafe { ID3D12CommandAllocator::from_raw(raw) };
    {
        let mut g = STATE.lock().unwrap();
        global_state(&mut g).backings.insert(
            raw as usize,
            Backing { submit_pins: 1, release_owner: Some(owner), ..Default::default() },
        );
    }
    unsafe { forget(raw as usize) };
    // Simulate a split-dispatch recording added on the retained backing while it still waited
    // to retire; release_retained_allocator skips forget_allocator, so the sweep must clear it.
    super::super::real::dispatch_chain::insert_empty_recordings_for_test(raw as usize);
    assert!(super::super::real::dispatch_chain::has_recordings_entry_for_test(raw as usize));
    {
        let mut g = STATE.lock().unwrap();
        let backing = g.as_mut().unwrap().backings.get_mut(&(raw as usize)).unwrap();
        assert!(backing.retire_when_free);
        backing.submit_pins = 0;
    }
    sweep_release_owners_with(drop, drop);
    // Another test's sweep can take this retired backing first; it resets the recordings and
    // then releases the owner, so wait for that release before looking.
    let started = std::time::Instant::now();
    while object.releases.load(Ordering::Acquire) == 0 && started.elapsed() < std::time::Duration::from_secs(5) {
        std::thread::yield_now();
    }
    assert!(
        !super::super::real::dispatch_chain::has_recordings_entry_for_test(raw as usize),
        "sweep_release_owners_with must clear dispatch_chain recordings for retired backings"
    );
    assert_eq!(
        (object.refs.load(Ordering::Acquire), object.releases.load(Ordering::Acquire)),
        (0, 1),
    );
    assert!(object.release_outside_state.load(Ordering::Acquire));
    assert!(!STATE.lock().unwrap().as_ref().unwrap().backings.contains_key(&(raw as usize)));
}

#[test]
fn forget_of_an_idle_owned_backing_clears_its_split_recordings() {
    use std::sync::atomic::{AtomicU32, Ordering};

    #[repr(C)]
    struct FakeAllocator {
        vtable: *const usize,
        refs: AtomicU32,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*this.cast::<FakeAllocator>()).refs.fetch_add(1, Ordering::AcqRel) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*this.cast::<FakeAllocator>()).refs.fetch_sub(1, Ordering::AcqRel) - 1
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    let vtable = Box::leak(Box::new([unexpected_call as usize, add_ref as usize, release as usize]));
    let object = Box::leak(Box::new(FakeAllocator { vtable: vtable.as_ptr(), refs: AtomicU32::new(1) }));
    let raw = std::ptr::from_mut(&mut *object).cast::<c_void>();
    let owner = unsafe { ID3D12CommandAllocator::from_raw(raw) };
    {
        let mut g = STATE.lock().unwrap();
        global_state(&mut g)
            .backings
            .insert(raw as usize, Backing { release_owner: Some(owner), ..Default::default() });
    }
    // A split-dispatch recording on a backing that is idle when it is forgotten: it goes at once
    // through release_retained_allocator, which skips forget_allocator, so forget clears it.
    super::super::real::dispatch_chain::insert_empty_recordings_for_test(raw as usize);
    unsafe { forget(raw as usize) };
    assert!(
        !super::super::real::dispatch_chain::has_recordings_entry_for_test(raw as usize),
        "forget must clear dispatch_chain recordings of a backing it frees"
    );
    assert_eq!(object.refs.load(Ordering::Acquire), 0);
    assert!(!STATE.lock().unwrap().as_ref().unwrap().backings.contains_key(&(raw as usize)));
}

#[test]
fn execute_topology_counts_only_split_boundaries() {
    assert_eq!(execute_topology(1), (0, 0));
    assert_eq!(execute_topology(4), (1, 3));
}

#[test]
fn reserved_submit_orders_prepare_arm_execute_and_finish() {
    use std::cell::RefCell;
    let calls = RefCell::new(Vec::new());
    let mut failed = false;
    let outcome = reserve_and_execute_with(
        &mut failed,
        || {
            calls.borrow_mut().push("begin");
            Some(1)
        },
        || {
            calls.borrow_mut().push("prepare");
            ResubmitWaitOutcome::Ready
        },
        |begin| {
            calls.borrow_mut().push("arm");
            begin + 1
        },
        || calls.borrow_mut().push("execute"),
        |pending| {
            calls.borrow_mut().push("finish-failed");
            assert_eq!(pending, 2);
            false
        },
        |run| {
            calls.borrow_mut().push("hook");
            let _ = run();
        },
    );
    assert_eq!(outcome, ResubmitWaitOutcome::Ready);
    assert!(!failed, "marker failure cannot undo a native execution");
    assert_eq!(*calls.borrow(), ["begin", "prepare", "hook", "arm", "execute", "finish-failed"]);
}

#[test]
fn begin_failure_stops_later_chunks_and_publication() {
    use std::cell::Cell;
    let mut failed = false;
    let executed = Cell::new(0);
    let published = Cell::new(0);
    for begin_succeeds in [true, false, true] {
        let outcome = reserve_and_execute_with(
            &mut failed,
            || begin_succeeds.then_some(()),
            || ResubmitWaitOutcome::Ready,
            |()| (),
            || executed.set(executed.get() + 1),
            |_| true,
            |run| {
                let _ = run();
            },
        );
        if outcome == ResubmitWaitOutcome::Ready {
            published.set(published.get() + 1);
        }
    }
    assert!(failed);
    assert_eq!((executed.get(), published.get()), (1, 1));
}

#[test]
fn submit_reservation_keeps_pre_reset_attribution_across_queues() {
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    #[repr(C)]
    struct Fence {
        vtable: *const usize,
        value: AtomicU64,
        refs: AtomicU32,
    }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        (*this.cast::<Fence>()).value.load(Ordering::Acquire)
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let fence = &*this.cast::<Fence>();
        fence.refs.fetch_add(1, Ordering::AcqRel) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let fence = &*this.cast::<Fence>();
        fence.refs.fetch_sub(1, Ordering::AcqRel) - 1
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    const SLOT: usize = size_of::<usize>();
    let vtable = Box::leak(Box::new([unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT]));
    vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let fence_object = Box::leak(Box::new(Fence {
        vtable: vtable.as_ptr(),
        value: AtomicU64::new(0),
        refs: AtomicU32::new(1),
    }));
    let fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut *fence_object).cast()) };

    let (alloc, next, list) = (0x7ffe_5100usize, 0x7ffe_5200usize, 0x7ffe_5300usize);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void, list as *mut c_void]).unwrap().execution_possible();
    let cross_queue = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    assert!(in_flight(list));
    let reset = std::thread::spawn(move || {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.aside.insert(alloc, vec![next]);
        s.backings.insert(next, Backing::default());
        let (mine, probes) = namespace_probes(s, alloc);
        let token = reserve_reset(s, alloc).unwrap();
        let mut retired = Vec::new();
        commit_reset(s, alloc, alloc, next, token, &mine, &probes, true, false, &mut retired)
    })
    .join()
    .unwrap();
    assert!(reset, "the reserved backing is put aside instead of Reset");
    assert_eq!(reset_list(list, alloc, -1, |backing| {
        assert_eq!(backing, next);
        assert!(crate::hle::d3d12x::late_release::in_list_reset(), "the native Reset runs with the guard set");
        0
    }), 0);
    assert!(!crate::hle::d3d12x::late_release::in_list_reset(), "and it is cleared after");
    let second = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();

    first.finish_with_mark(0x71, &fence, 3);
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.backings[&alloc].marks.get(&0x71).unwrap().1, 3);
        assert!(!s.backings[&next].marks.contains_key(&0x71));
        assert_eq!(s.submit_pins.get(&(list, s.list_lifetimes[&list])), Some(&2));
        assert_eq!(s.last_submit[&list].recording, 1);
    }
    cross_queue.finish_with_mark(0x72, &fence, 4);
    second.finish_with_mark(0x73, &fence, 5);
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.backings[&alloc].marks.get(&0x71).unwrap().1, 3);
        assert_eq!(s.backings[&alloc].marks.get(&0x72).unwrap().1, 4);
        assert_eq!(s.backings[&next].marks.get(&0x73).unwrap().1, 5);
        assert!(!s.submit_pins.contains_key(&(list, s.list_lifetimes[&list])));
        assert_eq!(s.last_submit[&list].recording, 2);
    }
    let released = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    forget_list(list);
    created_on(list, next, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let reused_address = begin_submit(&[list as *mut c_void]).unwrap();
    released.finish_with_mark(0x74, &fence, 6);
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.backings[&next].marks.get(&0x74).unwrap().1, 6);
        assert!(!s.last_submit.contains_key(&list), "a late mark cannot resurrect a released list address");
        assert_eq!(s.submit_pins.get(&(list, s.list_lifetimes[&list])), Some(&1));
    }
    drop(reused_address);
    forget_list(list);
    fence_object.value.store(6, Ordering::Release);
    let retired = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.cur_remove(alloc);
        s.aside.remove(&alloc);
        s.types.remove(&alloc);
        [s.backings.remove(&alloc), s.backings.remove(&next)]
    };
    drop(retired);
    drop(fence);
    assert_eq!(fence_object.refs.load(Ordering::Acquire), 0);
}

#[test]
fn submit_reservation_drop_and_failure_are_fail_closed() {
    let (alloc, list) = (0x7ffe_5400usize, 0x7ffe_5500usize);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);

    let before_execute = begin_submit(&[list as *mut c_void, list as *mut c_void]).unwrap();
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.submit_pins.get(&(list, s.list_lifetimes[&list])), Some(&1), "duplicates reserve once");
        assert_eq!(s.backings[&alloc].submit_pins, 1);
    }
    drop(before_execute);
    assert!(!in_flight(list), "a reservation abandoned before Execute is released");

    let armed_for_execute = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    drop(armed_for_execute);
    assert!(in_flight(list), "an armed execution stays pinned without a completion mark");
    let failed_finish = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    assert!(!unsafe { failed_finish.finish(std::ptr::null_mut()) });
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        assert_eq!(s.submit_pins.get(&(list, s.list_lifetimes[&list])), Some(&2));
        assert_eq!(s.backings[&alloc].submit_pins, 2);
    }

    // Final list cleanup removes its recording hold but cannot make the backing reusable
    // after execution became possible without a completion mark.
    forget_list(list);
    {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        assert!(!s.backings[&alloc].users.contains(&list));
        assert!(!s.submit_pins.keys().any(|&(p, _)| p == list), "a released address is not pinned against a later object");
        assert!(!unsafe { backing_free_for_test(&s.backings[&alloc]) });
        s.backings.get_mut(&alloc).unwrap().submit_pins = 0;
    }
    unsafe { forget(alloc) };
}

#[test]
fn reset_reservation_runs_unlocked_and_failed_attempt_keeps_the_spare() {
    let (alloc, spare, list) = (0x1000usize, 0x2000usize, 0x3000usize);
    let mut s = State::default();
    s.types.insert(alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    move_list(&mut s, list, alloc);
    s.aside.insert(alloc, vec![spare]);
    s.backings.insert(spare, Backing::default());
    let (mine, probes) = namespace_probes(&s, alloc);
    let token = reserve_reset(&mut s, alloc).unwrap();
    let hr = run_reset(spare as *mut c_void, |raw| {
        assert_eq!(raw as usize, spare);
        crate::util::E_FAIL
    });
    assert_eq!(hr, crate::util::E_FAIL);
    cancel_reset(&mut s, alloc, token);
    assert_eq!(s.aside.get(&alloc), Some(&vec![spare]), "the failed candidate is still owned and reusable");
    assert!(!s.cur.contains_key(&alloc), "the current backing did not change");

    let token = reserve_reset(&mut s, alloc).unwrap();
    let mut retired = Vec::new();
    assert!(commit_reset(&mut s, alloc, alloc, spare, token, &mine, &probes, true, false, &mut retired));
    assert_eq!(s.cur.get(&alloc), Some(&spare));
    assert_eq!(s.aside.get(&alloc), Some(&vec![alloc]), "only the successful reset switches backings");
    assert_eq!(s.of_list.get(&list), Some(&alloc), "the earlier recording stays on its original backing");
    assert_eq!((s.made, s.swaps), (0, 1));
}

#[test]
fn a_free_spare_from_another_allocator_is_transferred_safely() {
    let (requester, donor, busy_owner, other_owner) = (0x1100usize, 0x2200usize, 0x3300usize, 0x4400usize);
    let (spare, busy, other, list) = (0x2210usize, 0x3310usize, 0x4410usize, 0x9900usize);
    let mut s = State::default();
    for alloc in [requester, donor, busy_owner] {
        s.types.insert(alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    }
    s.types.insert(other_owner, D3D12_COMMAND_LIST_TYPE_COMPUTE.0);
    s.aside.insert(donor, vec![donor, spare]);
    s.aside.insert(busy_owner, vec![busy]);
    s.aside.insert(other_owner, vec![other]);
    backing_mut(&mut s, spare);
    move_list(&mut s, list, busy);

    let candidates = shared_aside_probes(&s, requester, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    assert!(candidates.iter().any(|&(owner, raw, _)| owner == donor && raw == spare));
    assert!(!candidates.iter().any(|&(_, raw, _)| raw == donor || raw == other));
    let free = candidates.iter().filter_map(|(_, raw, probe)| {
        probe.as_ref().is_none_or(|probe| unsafe { probe.free() }).then_some(*raw)
    }).collect();
    assert!(take_shared_aside(&mut s, requester, D3D12_COMMAND_LIST_TYPE_DIRECT.0, &candidates, &free));
    assert_eq!(s.aside.get(&donor), Some(&vec![donor]), "the donor's own allocator stays in its namespace");
    assert_eq!(s.aside.get(&requester), Some(&vec![spare]));

    // A snapshot that was free cannot transfer a backing after a recording starts using it.
    let raced = 0x2220usize;
    s.aside.get_mut(&donor).unwrap().push(raced);
    backing_mut(&mut s, raced);
    let candidates = shared_aside_probes(&s, requester, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let free = HashSet::from([raced]);
    move_list(&mut s, list + 1, raced);
    assert!(!take_shared_aside(&mut s, requester, D3D12_COMMAND_LIST_TYPE_DIRECT.0, &candidates, &free));
    assert!(s.aside[&donor].contains(&raced));

    // Nor can a candidate be taken while its donor may already be resetting it unlocked.
    let token = reserve_reset(&mut s, donor).unwrap();
    assert!(shared_aside_probes(&s, requester, D3D12_COMMAND_LIST_TYPE_DIRECT.0)
        .iter().all(|(owner, _, _)| *owner != donor));
    cancel_reset(&mut s, donor, token);
}

#[test]
fn retired_recording_keeps_lifetime_and_submit_pin_until_exact_reuse() {
    let (list, old, next) = (0x7ffe_7601usize, 0x7ffe_7602usize, 0x7ffe_7603usize);
    let mut s = State::default();
    move_list(&mut s, list, old);
    s.recordings.insert(list, 4);
    s.list_lifetimes.insert(list, 9);
    s.submit_pins.insert((list, 9), 1);
    s.backings.get_mut(&old).unwrap().submit_pins = 1;
    let old_generation = s.backings[&old].generation;

    retire_recording_in(&mut s, list);
    assert!(!s.of_list.contains_key(&list));
    assert!(!s.backings[&old].users.contains(&list));
    assert_eq!(s.recordings.get(&list), Some(&4));
    assert_eq!(s.list_lifetimes.get(&list), Some(&9));
    assert_eq!(s.submit_pins.get(&(list, 9)), Some(&1));
    assert_eq!(s.backings[&old].submit_pins, 1, "an in-flight submit still owns the old backing");

    move_list(&mut s, list, next);
    *s.recordings.get_mut(&list).unwrap() += 1;
    assert_eq!(s.of_list.get(&list), Some(&next));
    assert!(s.backings[&next].users.contains(&list));
    assert_eq!(s.backings[&old].generation, old_generation, "reuse cannot replace the old backing generation");
    assert_eq!(s.recordings.get(&list), Some(&5));
}

#[test]
fn retired_list_stays_in_flight_and_old_token_cannot_unpin_reused_address() {
    let (list, old, next) = (0x7ffe_7681usize, 0x7ffe_7682usize, 0x7ffe_7683usize);
    created_on(list, old, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let old_submit = begin_submit(&[list as *mut c_void]).unwrap();
    retire_recording(list);
    assert!(in_flight(list), "retirement keeps the exact pending submit alive");

    forget_list(list);
    created_on(list, next, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let reused_submit = begin_submit(&[list as *mut c_void]).unwrap();
    drop(old_submit);
    assert!(in_flight(list), "an old lifetime token cannot unpin the reused raw address");
    drop(reused_submit);
    assert!(!in_flight(list));
    forget_list(list);
    let mut g = STATE.lock().unwrap();
    let s = g.as_mut().unwrap();
    s.backings.remove(&old);
    s.backings.remove(&next);
    s.types.remove(&old);
    s.types.remove(&next);
}

#[test]
fn idle_reset_commit_is_once_only_and_rejects_concurrent_recording() {
    let (alloc, spare, failed, list) = (0x7ffe_7701usize, 0x7ffe_7702usize, 0x7ffe_7703usize, 0x7ffe_7704usize);
    let mut s = State::default();
    s.types.insert(alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    s.aside.insert(alloc, vec![spare]);
    backing_mut(&mut s, spare);

    let (mine, probes) = namespace_probes(&s, alloc);
    let successful = vec![probes.iter().find(|probe| probe.raw == spare).unwrap().clone()];
    let token = reserve_reset(&mut s, alloc).unwrap();
    assert!(commit_idle_resets(&mut s, alloc, token, &mine, &probes, &successful, &mut Vec::new()));
    assert!(s.backings[&spare].already_reset);
    assert!(namespace_probes(&s, alloc).1.iter().find(|probe| probe.raw == spare).unwrap().already_reset,
        "the next reclaim pass skips an unchanged backing");

    s.aside.get_mut(&alloc).unwrap().push(failed);
    backing_mut(&mut s, failed);
    let (mine, probes) = namespace_probes(&s, alloc);
    let token = reserve_reset(&mut s, alloc).unwrap();
    assert!(commit_idle_resets(&mut s, alloc, token, &mine, &probes, &[], &mut Vec::new()));
    assert!(!s.backings[&failed].already_reset, "a failed driver Reset remains retryable");
    assert!(!s.resetting.contains_key(&alloc), "a failed idle batch releases its token");

    let (mine, probes) = namespace_probes(&s, alloc);
    let token = reserve_reset(&mut s, alloc).unwrap();
    move_list(&mut s, list, spare);
    assert!(!commit_idle_resets(&mut s, alloc, token, &mine, &probes, &successful, &mut Vec::new()),
        "a recording created during the unlocked Reset invalidates its exact claim");
    assert!(!s.backings[&spare].already_reset);
    assert!(!s.resetting.contains_key(&alloc));
}

#[test]
fn reset_commit_rejects_reentrant_backing_mutation() {
    let (alloc, spare, list) = (0x7ffe_7a10usize, 0x7ffe_7a20usize, 0x7ffe_7a30usize);
    let (mine, probes, token) = {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        s.types.insert(alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
        move_list(s, list, alloc);
        s.aside.insert(alloc, vec![spare]);
        backing_mut(s, spare);
        let (mine, probes) = namespace_probes(s, alloc);
        let token = reserve_reset(s, alloc).unwrap();
        (mine, probes, token)
    };
    assert_eq!(run_reset(spare as *mut c_void, |_| {
        let started = std::time::Instant::now();
        let mut state = loop {
            if let Ok(state) = STATE.try_lock() { break state; }
            assert!(started.elapsed() < std::time::Duration::from_secs(1), "driver Reset callback could not reenter allocator state");
            std::thread::yield_now();
        };
        state.as_mut().unwrap().backings.get_mut(&spare).unwrap().submit_pins += 1;
        0
    }), 0);
    let (committed, token_released) = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        let committed = commit_reset(s, alloc, alloc, spare, token, &mine, &probes, true, false, &mut Vec::new());
        let token_released = !s.resetting.contains_key(&alloc);
        s.of_list.remove(&list);
        s.backings.remove(&alloc);
        s.backings.remove(&spare);
        s.aside.remove(&alloc);
        s.types.remove(&alloc);
        (committed, token_released)
    };
    assert!(!committed, "state changed during the unlocked driver call must fail closed");
    assert!(token_released, "a rejected reset commit must release its operation token");
}

#[test]
fn final_release_cancels_reset_before_raw_namespace_reuse() {
    let (alloc, spare, list) = (0x7ffe_7b10usize, 0x7ffe_7b20usize, 0x7ffe_7b30usize);
    let mut s = State::default();
    s.types.insert(alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    move_list(&mut s, list, alloc);
    s.aside.insert(alloc, vec![spare]);
    backing_mut(&mut s, spare);
    let (mine, probes) = namespace_probes(&s, alloc);
    let old_token = reserve_reset(&mut s, alloc).unwrap();

    let _ = unsafe { forget_in(&mut s, alloc, &HashSet::new()) };
    s.types.insert(alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    s.aside.insert(alloc, vec![spare]);
    let new_token = reserve_reset(&mut s, alloc).unwrap();
    assert_ne!(old_token, new_token);
    assert!(!commit_reset(&mut s, alloc, alloc, spare, old_token, &mine, &probes, true, false, &mut Vec::new()));
    assert_eq!(s.resetting.get(&alloc), Some(&new_token), "a stale completion cannot cancel the replacement's claim");
}

/// An allocator that goes without `forget` leaves its type at its address. The next one there made
/// its stand-in of that type when the title reset it, and the list's Reset on it was refused
/// (0x80070057): the type of the list just made on an allocator counts, not the one left behind.
#[test]
fn a_new_allocator_at_an_old_address_has_its_own_type() {
    let mut ids = Box::new([0u8; 3]);
    let alloc = ids.as_mut_ptr() as usize;
    let (old, new) = (alloc + 1, alloc + 2);
    created_on(old, alloc, D3D12_COMMAND_LIST_TYPE_COMPUTE.0);
    forget_list(old);
    created_on(new, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let ty = type_for_test(alloc);
    forget_list(new);
    remove_for_test(alloc);
    assert_eq!(ty, Some(D3D12_COMMAND_LIST_TYPE_DIRECT.0));
}

/// Final-release cleanup drops only the recording's hold: another live list and a pending
/// GPU fence each still prevent reuse, then completion makes the backing reusable.
#[test]
fn released_lists_leave_only_live_recordings_and_gpu_work_holding_the_backing() {
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    #[repr(C)]
    struct Fence {
        vtable: *const usize,
        value: AtomicU64,
        refs: AtomicU32,
        final_releases: AtomicU32,
    }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        (*this.cast::<Fence>()).value.load(Ordering::Acquire)
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.fetch_add(1, Ordering::AcqRel) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        let refs = f.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if refs == 0 {
            f.final_releases.fetch_add(1, Ordering::AcqRel);
        }
        refs
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    const SLOT: usize = size_of::<usize>();
    let vtable = Box::leak(Box::new([unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT]));
    vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let fence = Box::leak(Box::new(Fence {
        vtable: vtable.as_ptr(),
        value: AtomicU64::new(0),
        refs: AtomicU32::new(1),
        final_releases: AtomicU32::new(0),
    }));
    let mut ids = Box::new([0u8; 3]);
    let alloc = ids.as_mut_ptr() as usize;
    let (first, second) = (alloc + 1, alloc + 2);
    created_on(first, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    created_on(second, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    {
        let mut g = STATE.lock().unwrap();
        let b = g.as_mut().unwrap().backings.get_mut(&alloc).unwrap();
        // The map owns one synthetic fence reference, dropped by forget below.
        let f = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut *fence).cast()) };
        b.marks.insert(1, (f, 7));
    }

    super::super::list_x::on_release(first);
    let first_removed = {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        !s.of_list.contains_key(&first) && s.of_list.get(&second) == Some(&alloc)
            && s.backings[&alloc].users == HashSet::from([second])
            && !unsafe { backing_free_for_test(&s.backings[&alloc]) }
    };
    super::super::list_x::on_release(second);
    super::super::list_x::on_release(first); // duplicate cleanup is harmless
    let pending_still_held = {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        !s.of_list.contains_key(&second) && s.backings[&alloc].users.is_empty()
            && s.backings[&alloc].marks.len() == 1 && !unsafe { backing_free_for_test(&s.backings[&alloc]) }
    };
    fence.value.store(7, Ordering::Release);
    let reusable = unsafe { backing_free_for_test(&STATE.lock().unwrap().as_ref().unwrap().backings[&alloc]) };
    // Clean up the synthetic COM pointer before assertions, including on the old code.
    unsafe { forget(alloc) };
    assert!(first_removed, "another live recording must remain while the released list goes");
    assert!(pending_still_held, "final list Release must retain the submitted-work fence");
    assert!(reusable, "a released list cannot keep a completed backing busy");
    assert_eq!(
        (fence.refs.load(Ordering::Acquire), fence.final_releases.load(Ordering::Acquire)),
        (0, 1),
    );
}

/// The title's Reset (through `real::alloc_reset`) while the GPU has not run a submit of a
/// recording on its allocator: the allocator is put aside, and what the recording left in
/// unified memory stays until the GPU has passed it (#1358).
#[test]
fn a_reset_that_puts_the_allocator_aside_keeps_what_the_gpu_still_reads() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        struct ForgetQueueGuard(usize);
        impl Drop for ForgetQueueGuard {
            fn drop(&mut self) {
                forget_queue(super::super::present::QueueId::for_test(self.0));
            }
        }
        let _forget_q = ForgetQueueGuard(queue.as_raw() as usize);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let a = alloc.as_raw();
        if !super::super::real::is_adopted(a) {
            super::super::real::adopt(a, super::super::real::Kind::CommandAllocator);
        }
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let l = list.as_raw() as usize;
        created_on(l, a as usize, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
        list.Close().unwrap();
        // the queue runs the list only once `gate` is signalled
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&gate, 1).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        executed(queue.as_raw(), &[l as *mut c_void]);
        // the list's recording ends; what it put in unified memory is held for the allocator
        forget_list(l);
        let block = l + 1;
        super::super::console_list::hold_until_reset(a as usize, vec![block]);

        alloc.Reset().unwrap();
        let stand_in = current(a as usize);
        let held = super::super::console_list::take_pending_for_test(a as usize);
        super::super::console_list::hold_until_reset(a as usize, held.clone());

        gate.Signal(1).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&done, 1).unwrap();
        let start = std::time::Instant::now();
        while done.GetCompletedValue() < 1 && start.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let ran = done.GetCompletedValue() >= 1;
        alloc.Reset().unwrap();
        let after = super::super::console_list::take_pending_for_test(a as usize);
        drop(list);
        drop(alloc);

        assert_ne!(stand_in, a as usize, "the GPU had not run the submit: another PC allocator took the place");
        assert_eq!(held, vec![block], "the memory of a recording the GPU had not run is held over the Reset");
        assert!(ran, "the queue finishes");
        assert!(after.is_empty(), "the GPU passed the submit: the next Reset gives the memory back");
    }
}

/// A list recorded once and submitted again after the title reset its allocator: the
/// recording is still there (the device is not removed), the title's allocator goes on with
/// another PC allocator, and the first one is used again once the list has moved on.
#[test]
fn a_recording_outlives_the_reset_of_the_titles_allocator() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        struct ForgetQueueGuard(usize);
        impl Drop for ForgetQueueGuard {
            fn drop(&mut self) {
                forget_queue(super::super::present::QueueId::for_test(self.0));
            }
        }
        let _forget_q = ForgetQueueGuard(queue.as_raw() as usize);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let a = alloc.as_raw();
        if !super::super::real::is_adopted(a) {
            super::super::real::adopt(a, super::super::real::Kind::CommandAllocator);
        }
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let l = list.as_raw();
        created_on(l as usize, a as usize, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
        list.Close().unwrap();
        let lists = [Some(list.cast::<ID3D12CommandList>().unwrap())];
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done = |v: u64| {
            queue.Signal(&fence, v).unwrap();
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < v && start.elapsed().as_secs() < 10 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(fence.GetCompletedValue() >= v, "the queue finishes");
        };

        queue.ExecuteCommandLists(&lists);
        executed(queue.as_raw(), &[l]);
        done(1);

        // the title resets its allocator (through the hook: `real::alloc_reset`) …
        alloc.Reset().unwrap();
        let second = current(a as usize);
        assert_ne!(second, a as usize, "the list still holds its recording: another PC allocator takes the place");
        // … and submits the recording again
        queue.ExecuteCommandLists(&lists);
        executed(queue.as_raw(), &[l]);
        done(2);
        assert!(dev.GetDeviceRemovedReason().is_ok(), "the recording was still there");

        // the list is reset on the title's allocator: it records on the PC allocator in use
        let second_alloc = ID3D12CommandAllocator::from_raw_borrowed(&(second as *mut c_void)).unwrap().clone();
        assert_eq!(reset_list(l as usize, a as usize, D3D12_COMMAND_LIST_TYPE_DIRECT.0, |pc| {
            assert_eq!(pc, second);
            list.Reset(&second_alloc, None).map_or_else(|e| e.code().0, |_| 0)
        }), 0);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&lists);
        executed(queue.as_raw(), &[l]);
        done(3);

        // the next reset: the first PC allocator holds nothing now and is used again
        alloc.Reset().unwrap();
        assert_eq!(current(a as usize), a as usize, "the allocator put aside is free again");
        assert!(dev.GetDeviceRemovedReason().is_ok());

        // the title's allocator goes while another PC allocator stands for it: nothing of
        // it stays (the next allocator at its address is its own)
        assert_eq!(reset_list(l as usize, a as usize, D3D12_COMMAND_LIST_TYPE_DIRECT.0, |pc| {
            assert_eq!(pc, a as usize);
            list.Reset(&alloc, None).map_or_else(|e| e.code().0, |_| 0)
        }), 0);
        list.Close().unwrap();
        alloc.Reset().unwrap();
        assert_ne!(current(a as usize), a as usize);
        drop(lists);
        drop(list);
        drop(alloc);
        assert_eq!(current(a as usize), a as usize, "a released allocator leaves nothing behind");
        assert!(!STATE.lock().unwrap().as_ref().unwrap().types.contains_key(&(a as usize)));
    }
}

/// A list submitted again while its previous submit is still on the GPU is counted (and
/// logged); once that submit is done, or after the list is forgotten, it is not.
#[test]
fn a_resubmit_while_the_previous_submit_runs_is_noticed() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        // a fence the GPU has not reached stands for a submit still running
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut ids = Box::new([0u8; 2]);
        let (alloc, list) = (ids.as_mut_ptr() as usize, ids.as_mut_ptr() as usize + 1);
        let queue = 0x10usize as *mut c_void;
        created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
        // A real first submission captures the list's exact address lifetime before it
        // publishes LastSubmit. Seed that identity before constructing the synthetic submit.
        drop(begin_submit(&[list as *mut c_void]).unwrap());
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let recording = s.recordings[&list];
            s.last_submit.insert(list, LastSubmit { queue: queue as usize, fence: fence.clone(), value: 1, recording });
        }
        let while_running = note_resubmits(queue, &[list as *mut c_void]);
        fence.Signal(1).unwrap();
        let after_done = note_resubmits(queue, &[list as *mut c_void]);
        {
            // running again, then the list goes: nothing is left to compare with
            let mut g = STATE.lock().unwrap();
            g.as_mut().unwrap().last_submit.get_mut(&list).unwrap().value = 2;
        }
        forget_list(list);
        let after_forget = note_resubmits(queue, &[list as *mut c_void]);
        forget(alloc);
        assert_eq!(while_running, 1, "a submit while the previous one runs must be noticed");
        assert_eq!(after_done, 0, "a finished previous submit is not a resubmit");
        assert_eq!(after_forget, 0, "a forgotten list has no previous submit");
    }
}

/// A list whose previous submit still runs is waited for before it is submitted again: until
/// that submit is done, or the limit; a list with nothing running is not waited for.
#[test]
fn a_resubmit_waits_for_the_previous_submit() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        // a fence the GPU has not reached stands for a submit still running
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut ids = Box::new([0u8; 2]);
        let (alloc, list) = (ids.as_mut_ptr() as usize, ids.as_mut_ptr() as usize + 1);
        created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let recording = s.recordings[&list];
            s.last_submit.insert(list, LastSubmit { queue: 0x10, fence: fence.clone(), value: 1, recording });
        }
        let lists = [list as *mut c_void];
        // it never finishes: the limit ends the slice and reports Pending (never Ready!)
        let t = std::time::Instant::now();
        assert_eq!(
            wait_for_previous_submits_within(&lists, std::time::Duration::from_millis(30)),
            ResubmitWaitReport { outcome: ResubmitWaitOutcome::Pending, waited: 1, late: 1 },
        );
        assert!(t.elapsed() >= std::time::Duration::from_millis(30));
        // zero limit: non-blocking probe still reports Pending when previous submit is in flight
        assert_eq!(
            wait_for_previous_submits_within(&lists, std::time::Duration::ZERO),
            ResubmitWaitReport { outcome: ResubmitWaitOutcome::Pending, waited: 1, late: 1 },
        );
        // it finishes meanwhile: the wait ends then, far before the limit, and reports Ready
        let signal = fence.clone();
        let done = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            signal.Signal(1).unwrap();
        });
        let t = std::time::Instant::now();
        assert_eq!(
            wait_for_previous_submits_within(&lists, std::time::Duration::from_secs(20)),
            ResubmitWaitReport { outcome: ResubmitWaitOutcome::Ready, waited: 1, late: 0 },
        );
        assert!(t.elapsed() < std::time::Duration::from_secs(10), "the wait ends when the submit is done");
        done.join().unwrap();
        // nothing runs now: Ready immediately with nothing waited for
        assert_eq!(
            wait_for_previous_submits_within(&lists, std::time::Duration::from_secs(20)),
            ResubmitWaitReport { outcome: ResubmitWaitOutcome::Ready, waited: 0, late: 0 },
        );
        forget_list(list);
        forget(alloc);
    }
}

/// The late list indices come from the same deadline observation as the late count, so a fence
/// that completes right after its deadline check cannot make the logged list disagree with `late`.
#[test]
fn resubmit_wait_late_list_matches_late_count_from_one_observation() {
    use std::cell::Cell;

    let pending_lists = [0x1000usize, 0x2000usize, 0x3000usize];
    // Fake fences: entry 0 is already done; entry 1 is incomplete on its wait check and advances
    // to done afterwards (so a second poll after the wait would falsely omit it); entry 2 stays
    // incomplete.
    let flips = [Cell::new(1u64), Cell::new(0u64), Cell::new(0u64)];
    let pending = [(0usize, 1u64), (1usize, 1u64), (2usize, 1u64)];
    let deadline = std::time::Instant::now();
    let mut late_indices = Vec::new();
    let late = poll_until_with(
        &pending,
        deadline,
        |&slot| {
            let v = flips[slot].get();
            if slot == 1 {
                flips[slot].set(1);
            }
            v
        },
        Some(&mut late_indices),
    );
    assert_eq!(late, 2);
    assert_eq!(late_indices, vec![1, 2]);
    assert_eq!(late_indices.len(), late);
    assert_eq!(flips[1].get(), 1, "entry 1 would now look done on a second poll");
    assert_eq!(format_late_lists(&pending_lists, &late_indices), " (late lists: [0x2000, 0x3000])");

    // Passing None (UCL_DRED_EI off) reports the same count without recording indices.
    let late_plain = poll_until_with(&pending, deadline, |&slot| if slot == 0 { 1 } else { 0 }, None);
    assert_eq!(late_plain, 2);
}

#[test]
fn removed_device_fence_u64_max_is_treated_as_in_flight() {
    use std::cell::Cell;
    use std::mem::{offset_of, size_of};

    assert!(fence_is_in_flight(0, 1));
    assert!(!fence_is_in_flight(1, 1));
    assert!(!fence_is_in_flight(5, 1));
    assert!(fence_is_in_flight(u64::MAX, 1));
    assert!(fence_is_in_flight(u64::MAX, 0));

    #[repr(C)]
    struct Fence {
        vtable: *const usize,
        value: Cell<u64>,
        refs: Cell<u32>,
    }
    unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
        (*this.cast::<Fence>()).value.get()
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() + 1);
        f.refs.get()
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*this.cast::<Fence>();
        f.refs.set(f.refs.get() - 1);
        f.refs.get()
    }
    extern "system" fn unexpected_call() { std::process::abort(); }

    const SLOT: usize = size_of::<usize>();
    let mut vtable = [unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
    vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
    vtable[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
    let mut object = Fence { vtable: vtable.as_ptr(), value: Cell::new(1), refs: Cell::new(1) };
    let fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut object).cast()) };
    let (list, alloc, lifetime) = (0x7ffe_6f01usize, 0x7ffe_6f02usize, 99u64);
    {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        s.list_lifetimes.insert(list, lifetime);
        s.recordings.insert(list, 1);
        s.last_submit.insert(list, LastSubmit { queue: 0x91, fence: fence.clone(), value: 1, recording: 1 });
        backing_mut(s, alloc).marks.insert(0x91, (fence.clone(), 1));
    }

    let free_unlocked = || {
        let probe = {
            let g = STATE.lock().unwrap();
            BackingProbe::new(alloc, &g.as_ref().unwrap().backings[&alloc])
        };
        unsafe { probe.free() }
    };

    assert!(!in_flight(list), "reached fence value 1 is not in flight");
    assert!(!unsafe { allocator_in_flight(alloc) });
    assert!(free_unlocked());

    // D3D12 returns u64::MAX after device removal: list and backing must stay in flight so
    // post-removal title threads never reset the faulting list in place.
    object.value.set(u64::MAX);
    assert!(in_flight(list), "u64::MAX after device removal must be treated as in flight");
    assert!(unsafe { allocator_in_flight(alloc) });
    assert!(!free_unlocked());

    let backing = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.last_submit.remove(&list);
        s.recordings.remove(&list);
        s.list_lifetimes.remove(&list);
        s.backings.remove(&alloc).unwrap()
    };
    drop(backing);
    drop(fence);
    assert_eq!(object.refs.get(), 0);
}

#[test]
fn idle_aside_trim_policy_env_parsers_and_oldest_first_selection() {
    use std::time::{Duration, Instant};

    // Default-ON switch with explicit opt-out (`0`/`false`/`off`) & explicit opt-in (`1`/`true`/`on`).
    assert!(parse_reclaim_enabled(None));
    assert!(parse_reclaim_enabled(Some("")));
    assert!(parse_reclaim_enabled(Some("   ")));
    assert!(parse_reclaim_enabled(Some("yes")));
    assert!(parse_reclaim_enabled(Some("1")));
    assert!(parse_reclaim_enabled(Some(" 1 ")));
    assert!(parse_reclaim_enabled(Some("true")));
    assert!(parse_reclaim_enabled(Some(" TRUE ")));
    assert!(parse_reclaim_enabled(Some("on")));
    assert!(parse_reclaim_enabled(Some(" ON ")));
    assert!(!parse_reclaim_enabled(Some("0")));
    assert!(!parse_reclaim_enabled(Some(" 0 ")));
    assert!(!parse_reclaim_enabled(Some("false")));
    assert!(!parse_reclaim_enabled(Some(" FALSE ")));
    assert!(!parse_reclaim_enabled(Some("off")));
    assert!(!parse_reclaim_enabled(Some(" OFF ")));
    if std::env::var_os("UCL_ALLOC_POOL_RECLAIM").is_none() {
        assert!(reclaim_aside_enabled(), "UCL_ALLOC_POOL_RECLAIM must default ON when unset");
    }

    // Tunable idle-age and warm-keep parsers.
    assert_eq!(parse_idle_secs(None), DEFAULT_IDLE_SECS);
    assert_eq!(parse_idle_secs(None), 15);
    assert_eq!(parse_idle_secs(Some("0")), 1);
    assert_eq!(parse_idle_secs(Some("999")), 300);
    assert_eq!(parse_keep_idle_per_type(None), DEFAULT_KEEP_IDLE_PER_TYPE);
    assert_eq!(parse_keep_idle_per_type(None), 8);
    assert_eq!(parse_keep_idle_per_type(Some("0")), 0);
    assert_eq!(parse_keep_idle_per_type(Some("500")), 256);

    assert_eq!(HARD_KEEP_IDLE_PER_TYPE, 1);
    assert_eq!(aside_trim_policy(false, 8, 15), (8, Duration::from_secs(15), MAX_TRIM_PER_PASS));
    assert_eq!(
        aside_trim_policy(true, 8, 15),
        (HARD_KEEP_IDLE_PER_TYPE, HARD_IDLE_AGE, MAX_TRIM_PER_PASS)
    );
    assert_eq!(aside_trim_policy(true, 2, 15), (1, HARD_IDLE_AGE, MAX_TRIM_PER_PASS));
    assert_eq!(aside_trim_policy(true, 1, 15), (1, HARD_IDLE_AGE, MAX_TRIM_PER_PASS));
    assert_eq!(aside_trim_policy(true, 0, 15), (0, HARD_IDLE_AGE, MAX_TRIM_PER_PASS));
    assert_eq!(aside_trim_policy(true, 8, 1), (HARD_KEEP_IDLE_PER_TYPE, Duration::from_secs(1), MAX_TRIM_PER_PASS));

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    let t2 = t0 + Duration::from_secs(2);
    let t3 = t0 + Duration::from_secs(8);
    let t4 = t0 + Duration::from_secs(9);
    let now = t0 + Duration::from_secs(10);
    let cands = vec![
        // Direct (ty=0): 4 spares -> keep 2 newest (0x14, 0x13); oldest 2 (0x11 age 10s, 0x12 age 9s) eligible.
        TrimCandidate { owner: 0x100, raw: 0x11, ty: 0, idle_since: t0 },
        TrimCandidate { owner: 0x100, raw: 0x12, ty: 0, idle_since: t1 },
        TrimCandidate { owner: 0x100, raw: 0x13, ty: 0, idle_since: t2 },
        TrimCandidate { owner: 0x100, raw: 0x14, ty: 0, idle_since: t3 },
        // Compute (ty=2): 4 spares -> keep 2 newest (0x24, 0x23); 0x21 (age 2s) and 0x22 (age 1s) < 5s -> NOT trimmed!
        TrimCandidate { owner: 0x200, raw: 0x21, ty: 2, idle_since: t3 },
        TrimCandidate { owner: 0x200, raw: 0x22, ty: 2, idle_since: t4 },
        TrimCandidate { owner: 0x200, raw: 0x23, ty: 2, idle_since: now },
        TrimCandidate { owner: 0x200, raw: 0x24, ty: 2, idle_since: now },
    ];
    let picked = select_idle_aside_to_trim(&cands, now, 2, Duration::from_secs(5), 16);
    assert_eq!(picked, vec![(0x100, 0x11), (0x100, 0x12)], "oldest excess past min_idle released; compute spares too young");

    // Hard pressure (`keep=1`, `HARD_IDLE_AGE=2s`) releases 0x11..0x13 and 0x21 (age 2s) while
    // protecting 0x22 (age 1s < HARD_IDLE_AGE) against frame-to-frame churn.
    let picked_cap = select_idle_aside_to_trim(&cands, now, 1, HARD_IDLE_AGE, 2);
    assert_eq!(picked_cap, vec![(0x100, 0x11), (0x100, 0x12)], "max_release caps oldest-first");
    let picked_hard = select_idle_aside_to_trim(&cands, now, 1, HARD_IDLE_AGE, 16);
    assert_eq!(picked_hard, vec![(0x100, 0x11), (0x100, 0x12), (0x100, 0x13), (0x200, 0x21)]);
}

#[test]
fn idle_aside_state_collection_and_detach_respect_ownership_pins_resetting_and_generation() {
    use std::time::{Duration, Instant};

    let mut s = State::default();
    let owner_a = 0x1000usize;
    let owner_resetting = 0x2000usize;
    let cur_a = 0x1001usize;
    let idle_1 = 0x1002usize;
    let idle_2 = 0x1003usize;
    let busy_user = 0x1004usize;
    let busy_pin = 0x1005usize;
    let retiring = 0x1006usize;
    let reset_spare = 0x2002usize;

    s.types.insert(owner_a, 0);
    s.types.insert(owner_resetting, 0);
    s.cur.insert(owner_a, cur_a);
    // Include title's own `owner_a`, active `cur_a`, busy, retiring, and 2 eligible spares in `aside`.
    s.aside.insert(owner_a, vec![owner_a, cur_a, idle_1, idle_2, busy_user, busy_pin, retiring]);
    s.aside.insert(owner_resetting, vec![reset_spare]);
    s.resetting.insert(owner_resetting, 7);

    for raw in [owner_a, cur_a, idle_1, idle_2, busy_user, busy_pin, retiring, reset_spare] {
        backing_mut(&mut s, raw);
    }
    s.backings.get_mut(&busy_user).unwrap().users.insert(0x9000);
    s.backings.get_mut(&busy_pin).unwrap().submit_pins = 1;
    s.backings.get_mut(&retiring).unwrap().retire_when_free = true;

    // Collect skips owner_a (title's own), cur_a (active), busy_user, busy_pin, retiring, and resetting namespace.
    let probes = collect_trim_probes_in(&s);
    let probed_raws: Vec<usize> = probes.iter().map(|(_, r, _, _)| *r).collect();
    assert_eq!(probed_raws, vec![idle_1, idle_2]);

    // First detach pass stamps `idle_since = t0`; with `min_idle = 5 s` nothing is released yet.
    let t0 = Instant::now();
    let d0 = detach_trimmed_aside_in(&mut s, &probes, t0, 0, Duration::from_secs(5), 16);
    assert!(d0.is_empty(), "first observation only stamps idle_since when min_idle > 0");
    assert_eq!(s.backings[&idle_1].idle_since, Some(t0));
    assert_eq!(s.backings[&idle_2].idle_since, Some(t0));

    // Mutate `idle_2` before the second pass (e.g. reused by a list): stale probe must NOT detach
    // it and must NOT re-stamp `idle_since`.
    move_list(&mut s, 0x9001, idle_2);
    assert_eq!(s.backings[&idle_2].idle_since, None, "move_list clears idle_since");
    // Also add a spare that kept its aged `idle_since = Some(t0)` but gained a submit pin after
    // probes were captured (concurrent submission race): `!probe.matches` must block detaching it.
    let pinned_after_probe = 0x1007usize;
    s.aside.get_mut(&owner_a).unwrap().push(pinned_after_probe);
    backing_mut(&mut s, pinned_after_probe).idle_since = Some(t0);
    let mut probes_with_pin = probes.clone();
    probes_with_pin.push((
        owner_a,
        pinned_after_probe,
        0,
        BackingProbe::new(pinned_after_probe, &s.backings[&pinned_after_probe]),
    ));
    s.backings.get_mut(&pinned_after_probe).unwrap().submit_pins = 1;

    let t1 = t0 + Duration::from_secs(6);
    let d1 = detach_trimmed_aside_in(&mut s, &probes_with_pin, t1, 0, Duration::from_secs(5), 16);
    let detached_raws: Vec<usize> = d1.iter().map(|(raw, _)| *raw).collect();
    assert_eq!(
        detached_raws,
        vec![idle_1],
        "only unchanged idle_1 is detached; reused idle_2 and newly pinned spare are protected"
    );
    assert!(!s.backings.contains_key(&idle_1));
    assert!(s.backings.contains_key(&idle_2));
    assert_eq!(
        s.backings[&idle_2].idle_since, None,
        "stale probe must not re-stamp idle_since on busy backing"
    );
    assert!(
        s.backings.contains_key(&pinned_after_probe),
        "newly pinned spare with aged idle_since must not be detached"
    );
    assert!(!s.aside[&owner_a].contains(&idle_1));
    assert!(s.aside[&owner_a].contains(&owner_a), "title's own allocator stays in aside");
    assert!(s.aside[&owner_resetting].contains(&reset_spare), "resetting namespace untouched");
}

#[test]
fn reclaim_idle_aside_still_trims_when_no_unreset_spares_need_reset() {
    let owner = 0x7ffe_8a01usize;
    let spare = 0x7ffe_8a02usize;
    struct Cleanup(usize, usize);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let mut g = STATE.lock().unwrap();
            if let Some(s) = g.as_mut() {
                s.aside.remove(&self.0);
                s.cur_remove(self.0);
                s.types.remove(&self.0);
                s.backings.remove(&self.1);
            }
        }
    }
    let _cleanup = Cleanup(owner, spare);
    {
        let mut g = STATE.lock().unwrap();
        let s = global_state(&mut g);
        s.types.insert(owner, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
        s.cur_insert(owner, owner);
        s.aside.insert(owner, vec![spare]);
        let backing = backing_mut(s, spare);
        backing.already_reset = true;
    }
    // `spare` is already reset, so `reset_idle_aside_for` finds `work.is_empty()` and returns
    // early; `reclaim_idle_aside_with` must still reach the trim callback.
    let mut trimmed = false;
    unsafe {
        reclaim_idle_aside_with(owner, || {
            trimmed = true;
        });
    }
    assert!(trimmed, "trim pass must still run when all aside spares are already reset");
}

#[test]
fn deferred_queue_pending_list_prevents_idle_aside_trim_until_flushed() {
    use std::time::{Duration, Instant};
    use windows::Win32::Graphics::Direct3D12::{
        ID3D12CommandList, ID3D12CommandQueue, ID3D12GraphicsCommandList,
        D3D12_COMMAND_QUEUE_DESC,
    };

    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(
            None,
            windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0,
        ) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let _defer_on = crate::hle::d3d12x::deferred_queue::test_hooks::ThreadEnableGuard::enable();

        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("CreateCommandQueue");
        let block_fence: ID3D12Fence = dev
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("CreateFence");
        let owner_alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("CreateCommandAllocator(owner)");
        let spare_alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("CreateCommandAllocator(spare)");
        let list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &spare_alloc, None)
            .expect("CreateCommandList");
        list.Close().expect("Close");
        let _cl_keep: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");

        let queue_raw = queue.as_raw() as usize;
        let owner_raw = owner_alloc.as_raw() as usize;
        let spare_raw = spare_alloc.as_raw() as usize;
        let list_raw = list.as_raw() as usize;
        let fence_raw = block_fence.as_raw() as usize;

        struct Cleanup {
            queue_raw: usize,
            owner_raw: usize,
            spare_raw: usize,
            list_raw: usize,
            fence_raw: usize,
            block_fence: ID3D12Fence,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = unsafe { self.block_fence.Signal(1) };
                crate::hle::d3d12x::deferred_queue::note_cpu_signal(self.fence_raw, 1);
                let _ = crate::hle::d3d12x::deferred_queue::wait_queue_unheld(
                    self.queue_raw,
                    Duration::from_secs(5),
                );
                forget_list(self.list_raw);
                forget_queue(crate::hle::d3d12x::present::QueueId::for_test(self.queue_raw));
                let dropped_backings = {
                    let mut g = STATE.lock().unwrap();
                    if let Some(s) = g.as_mut() {
                        s.aside.remove(&self.owner_raw);
                        s.cur_remove(self.owner_raw);
                        s.types.remove(&self.owner_raw);
                        vec![
                            s.backings.remove(&self.owner_raw),
                            s.backings.remove(&self.spare_raw),
                        ]
                    } else {
                        Vec::new()
                    }
                };
                drop(dropped_backings);
                crate::hle::d3d12x::deferred_queue::test_hooks::forget_queue(self.queue_raw);
                crate::hle::d3d12x::deferred_queue::forget_fence(self.fence_raw);
            }
        }
        let _cleanup = Cleanup {
            queue_raw,
            owner_raw,
            spare_raw,
            list_raw,
            fence_raw,
            block_fence: block_fence.clone(),
        };

        {
            let mut g = STATE.lock().unwrap();
            let s = global_state(&mut g);
            s.types.insert(owner_raw, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
            s.cur_insert(owner_raw, owner_raw);
            s.aside.insert(owner_raw, vec![spare_raw]);
            move_list(s, list_raw, spare_raw);
        }

        // Hold `queue` behind an unsatisfied wait so the subsequent execute and retirement signal
        // stay queued inside `deferred_queue` (not yet submitted to D3D12).
        crate::hle::d3d12x::deferred_queue::submit_wait(&queue, &block_fence, 1, || Ok(()))
            .expect("submit_wait");
        assert!(crate::hle::d3d12x::deferred_queue::is_queue_held(queue_raw));

        let mut gate = SubmissionGate::default();
        let submitted = gate.submit(
            queue.as_raw(),
            &[list.as_raw()],
            || {},
            || {
                crate::hle::d3d12x::deferred_queue::submit_execute_raw(queue.as_raw(), &[list.as_raw()], || {
                    panic!("held queue must defer ExecuteCommandLists");
                });
            },
        );
        assert!(submitted, "SubmissionGate::submit must succeed on a held deferred queue");
        assert!(
            crate::hle::d3d12x::deferred_queue::is_list_deferred(list_raw),
            "command list must sit deferred while its wait is unsatisfied"
        );

        // Even if the title list retires its recording onto a stand-in (draining `backing.users`),
        // the queued retirement fence behind `DeferredOp::Execute` keeps `spare_alloc` pinned.
        retire_recording(list_raw);
        let now = Instant::now();
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let backing = s.backings.get_mut(&spare_raw).expect("spare backing present");
            assert!(backing.users.is_empty(), "retire_recording drained users");
            backing.idle_since = Some(now - Duration::from_secs(60));
        }

        let mut released = Vec::new();
        trim_idle_aside_with(
            now,
            0,
            Duration::from_secs(30),
            16,
            |probe| probe.free(),
            |raw| released.push(raw),
        );
        assert!(
            !released.contains(&spare_raw),
            "allocator with a list still queued in deferred_queue must survive trim_idle_aside"
        );
        {
            let g = STATE.lock().unwrap();
            let s = g.as_ref().unwrap();
            assert!(s.backings.contains_key(&spare_raw));
            assert!(s.aside.get(&owner_raw).is_some_and(|a| a.contains(&spare_raw)));
        }

        // Release the deferred wait so the list and its trailing retirement signal flush to the GPU.
        block_fence.Signal(1).expect("Signal(1)");
        crate::hle::d3d12x::deferred_queue::note_cpu_signal(fence_raw, 1);
        assert!(
            crate::hle::d3d12x::deferred_queue::wait_queue_unheld(queue_raw, Duration::from_secs(5)),
            "deferred queue must drain after its wait is satisfied"
        );
        let wait_start = Instant::now();
        while wait_start.elapsed() < Duration::from_secs(5) {
            let done = {
                let g = STATE.lock().unwrap();
                let s = g.as_ref().unwrap();
                BackingProbe::new(spare_raw, &s.backings[&spare_raw]).free()
            };
            if done {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        let after_flush = Instant::now();
        trim_idle_aside_with(
            after_flush,
            0,
            Duration::from_secs(30),
            16,
            |probe| probe.free(),
            |raw| released.push(raw),
        );
        assert!(
            released.contains(&spare_raw),
            "allocator must become trimmable once its deferred list has flushed and completed"
        );
    }
}

/// Thread-safe mock `ID3D12Fence` for resubmit gating tests. Verifies on every `GetCompletedValue`
/// call that `alloc_pool::STATE` is NOT held on the calling thread and supports an optional
/// one-shot mutation hook invoked during the unlocked poll.
#[repr(C)]
struct MockResubmitFence {
    vtable: *const usize,
    value: AtomicU64,
    refs: std::sync::atomic::AtomicU32,
    polls: std::sync::atomic::AtomicUsize,
    called_under_state: std::sync::atomic::AtomicBool,
    on_poll: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl MockResubmitFence {
    fn new(initial: u64) -> (ID3D12Fence, *const Self) {
        use std::mem::{offset_of, size_of};
        use std::sync::OnceLock;

        unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
            let f = &*this.cast::<MockResubmitFence>();
            f.polls.fetch_add(1, Ordering::AcqRel);
            if !state_free_on_this_thread() {
                f.called_under_state.store(true, Ordering::Release);
            }
            let hook = f.on_poll.lock().unwrap().take();
            if let Some(hook) = hook {
                hook();
            }
            f.value.load(Ordering::Acquire)
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*this.cast::<MockResubmitFence>()).refs.fetch_add(1, Ordering::AcqRel) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            (*this.cast::<MockResubmitFence>()).refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        extern "system" fn unexpected_call() {
            std::process::abort();
        }

        static VTABLE: OnceLock<usize> = OnceLock::new();
        let vt_ptr = *VTABLE.get_or_init(|| {
            const SLOT: usize = size_of::<usize>();
            let mut vt = vec![unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT].into_boxed_slice();
            vt[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
            vt[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] = add_ref as usize;
            vt[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] = release as usize;
            Box::leak(vt).as_ptr() as usize
        });

        let raw = Box::into_raw(Box::new(Self {
            vtable: vt_ptr as *const usize,
            value: AtomicU64::new(initial),
            refs: std::sync::atomic::AtomicU32::new(1),
            polls: std::sync::atomic::AtomicUsize::new(0),
            called_under_state: std::sync::atomic::AtomicBool::new(false),
            on_poll: Mutex::new(None),
        }));
        let fence = unsafe { ID3D12Fence::from_raw(raw.cast()) };
        (fence, raw)
    }

    unsafe fn destroy(raw: *const Self) {
        let obj = Box::from_raw(raw as *mut Self);
        assert_eq!(obj.refs.load(Ordering::Acquire), 0, "all COM fence references must be dropped before destroy");
    }
}

fn cleanup_resubmit_test_entries(lists: &[usize], allocs: &[usize]) {
    let mut dropped_submits = Vec::new();
    let mut dropped_backings = Vec::new();
    {
        let mut g = STATE.lock().unwrap();
        if let Some(s) = g.as_mut() {
            for &list in lists {
                if let Some(sub) = s.last_submit.remove(&list) {
                    dropped_submits.push(sub);
                }
                s.recordings.remove(&list);
                if let Some(lt) = s.list_lifetimes.remove(&list) {
                    s.submit_pins.remove(&(list, lt));
                }
                if let Some(backing) = s.of_list.remove(&list) {
                    if let Some(b) = s.backings.get_mut(&backing) {
                        b.users.remove(&list);
                    }
                }
            }
            for &alloc in allocs {
                s.cur_remove(alloc);
                s.aside.remove(&alloc);
                s.types.remove(&alloc);
                if let Some(b) = s.backings.remove(&alloc) {
                    dropped_backings.push(b);
                }
            }
        }
    }
    drop(dropped_submits);
    drop(dropped_backings);
}

#[test]
fn resubmit_gate_timeout_pending_never_executes_or_retires_and_resumes_in_strict_order() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::Duration;

    let (alloc_a, list_a, alloc_b, list_b, queue_id) =
        (0x7ffe_9101usize, 0x7ffe_9102usize, 0x7ffe_9103usize, 0x7ffe_9104usize, 0x7ffe_9105usize);
    let (fence, fence_raw) = MockResubmitFence::new(0);
    created_on(list_a, alloc_a, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    created_on(list_b, alloc_b, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list_a as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    // Part 1: Bounded wait timeout -> Pending: 0 arm, 0 execute, 0 retire, pins released, gate usable.
    let (waits_before, timeouts_before) = resubmit_wait_counters_for_test();
    let mut failed = false;
    let mut armed = 0usize;
    let mut executed = 0usize;
    let mut retired = 0usize;
    let outcome = reserve_and_execute_with(
        &mut failed,
        || begin_submit(&[list_a as *mut c_void]),
        || unsafe {
            wait_for_previous_submits_with(
                None,
                &[list_a as *mut c_void],
                None,
                1,
                Duration::from_millis(20),
                |f| super::super::real::fence_completed(f),
                || false,
            )
            .outcome
        },
        |begin| {
            armed += 1;
            begin.execution_possible()
        },
        || executed += 1,
        |pending| {
            retired += 1;
            pending.finish_with_mark(queue_id, &fence, 2);
            true
        },
        |run| {
            let _ = run();
        },
    );
    assert_eq!(outcome, ResubmitWaitOutcome::Pending);
    assert_eq!((armed, executed, retired), (0, 0, 0), "timed-out resubmit must never arm, execute, or retire");
    assert!(!failed, "Pending must leave gate usable for retry");
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        let lt = s.list_lifetimes[&list_a];
        assert_eq!(s.submit_pins.get(&(list_a, lt)).copied().unwrap_or(0), 0, "unexecuted Pending attempt must release submit pins");
    }
    let (waits_after_timeout, timeouts_after_timeout) = resubmit_wait_counters_for_test();
    assert!(waits_after_timeout > waits_before, "timeout slice must count as a wait");
    assert!(timeouts_after_timeout > timeouts_before, "timeout slice must count as a timeout");

    // Part 2: Full gated chunk loop releases queue lease while waiting, executes 0 times while
    // Pending across a timeout slice, and once the fence signals executes A then B strictly once in order.
    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let retire_order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let slice_timeouts = Arc::new(AtomicUsize::new(0));
    let wait_slices = Arc::new(AtomicUsize::new(0));
    let entered_wait = Arc::new(AtomicBool::new(false));
    let lease_available_during_wait = Arc::new(AtomicBool::new(false));
    let seen_zero_exec_after_timeout = Arc::new(AtomicBool::new(false));

    let order_bg = Arc::clone(&order);
    let retire_bg = Arc::clone(&retire_order);
    let timeouts_bg = Arc::clone(&slice_timeouts);
    let slices_bg = Arc::clone(&wait_slices);
    let entered_bg = Arc::clone(&entered_wait);
    let lease_ok_bg = Arc::clone(&lease_available_during_wait);
    let zero_exec_bg = Arc::clone(&seen_zero_exec_after_timeout);
    let fence_ptr_usize = fence_raw as usize;
    let signaler = std::thread::spawn(move || {
        while !entered_bg.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Queue lease MUST be free while the submitter waits for the prior GPU submit.
        if super::super::queue_submit::try_with(queue_id, || ()).is_some() {
            lease_ok_bg.store(true, Ordering::Release);
        }
        // Let at least one bounded wait slice time out and the second slice begin before signaling.
        while timeouts_bg.load(Ordering::Acquire) == 0 || slices_bg.load(Ordering::Acquire) < 2 {
            std::thread::sleep(Duration::from_millis(2));
        }
        if order_bg.lock().unwrap().is_empty() && retire_bg.lock().unwrap().is_empty() {
            zero_exec_bg.store(true, Ordering::Release);
        }
        unsafe { &*(fence_ptr_usize as *const MockResubmitFence) }
            .value
            .store(1, Ordering::Release);
    });

    let mut gate = SubmissionGate::default();
    let lists_a = [list_a as *mut c_void];
    let (ok_a, tag_a) = run_resubmit_gated_chunk(
        &mut gate,
        Duration::from_secs(5),
        |gate, session| {
            super::super::queue_submit::with(queue_id, || {
                let mut ran_tag = None;
                let outcome = reserve_and_execute_with(
                    &mut gate.failed,
                    || begin_submit(&lists_a),
                    || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists_a, session) },
                    BeginSubmit::execution_possible,
                    || {
                        order.lock().unwrap().push("A");
                        ran_tag = Some("A");
                    },
                    |pending| {
                        pending.finish_with_mark(queue_id, &fence, 2);
                        retire_order.lock().unwrap().push("A");
                        true
                    },
                    |run| {
                        let _ = run();
                    },
                );
                (outcome, ran_tag)
            })
        },
        |session, remaining| {
            wait_slices.fetch_add(1, Ordering::AcqRel);
            entered_wait.store(true, Ordering::Release);
            let report = unsafe {
                wait_for_previous_submits_with(
                    None,
                    &lists_a,
                    Some(session),
                    0,
                    Duration::from_millis(25).min(remaining),
                    |f| super::super::real::fence_completed(f),
                    || false,
                )
            };
            if report.outcome == ResubmitWaitOutcome::Pending {
                slice_timeouts.fetch_add(1, Ordering::AcqRel);
            }
            report.outcome
        },
        std::thread::yield_now,
        |_| panic!("chunk A should resume before max_wait"),
    );

    let lists_b = [list_b as *mut c_void];
    let (ok_b, tag_b) = run_resubmit_gated_chunk(
        &mut gate,
        Duration::from_secs(5),
        |gate, session| {
            super::super::queue_submit::with(queue_id, || {
                let mut ran_tag = None;
                let outcome = reserve_and_execute_with(
                    &mut gate.failed,
                    || begin_submit(&lists_b),
                    || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists_b, session) },
                    BeginSubmit::execution_possible,
                    || {
                        order.lock().unwrap().push("B");
                        ran_tag = Some("B");
                    },
                    |pending| {
                        pending.finish_with_mark(queue_id, &fence, 3);
                        retire_order.lock().unwrap().push("B");
                        true
                    },
                    |run| {
                        let _ = run();
                    },
                );
                (outcome, ran_tag)
            })
        },
        |_, _| unreachable!("chunk B has no prior submit and must not enter unlocked wait"),
        std::thread::yield_now,
        |_| unreachable!("chunk B has no prior submit"),
    );

    signaler.join().unwrap();

    assert!(ok_a && ok_b);
    assert_eq!((tag_a, tag_b), (Some("A"), Some("B")));
    assert!(lease_available_during_wait.load(Ordering::Acquire), "queue lease must not be held during resubmit wait");
    assert!(seen_zero_exec_after_timeout.load(Ordering::Acquire), "0 executions and 0 retirements allowed after timeout");
    assert_eq!(*order.lock().unwrap(), vec!["A", "B"], "pending chunk must resume and execute exactly once in strict order");
    assert_eq!(*retire_order.lock().unwrap(), vec!["A", "B"], "retirements must match execution order exactly once");
    assert!(!unsafe { (*fence_raw).called_under_state.load(Ordering::Acquire) }, "fence_completed must never run under STATE");

    // Verify timeout counts and total wait counts are strictly separated (isolated from parallel tests).
    let local_waits = AtomicU64::new(0);
    let local_timeouts = AtomicU64::new(0);
    assert_eq!(record_resubmit_wait_counters(&local_waits, &local_timeouts, false), (1, 0));
    assert_eq!(record_resubmit_wait_counters(&local_waits, &local_timeouts, false), (2, 0));
    assert_eq!(record_resubmit_wait_counters(&local_waits, &local_timeouts, true), (3, 1));
    assert_eq!(record_resubmit_wait_counters(&local_waits, &local_timeouts, false), (4, 1));
    assert_eq!(record_resubmit_wait_counters(&local_waits, &local_timeouts, true), (5, 2));

    cleanup_resubmit_test_entries(&[list_a, list_b], &[alloc_a, alloc_b]);
    drop(fence);
    unsafe { MockResubmitFence::destroy(fence_raw) };
}

#[test]
fn resubmit_gate_lifetime_and_recording_change_invalidates_stale_pending_attempt() {
    use std::time::{Duration, Instant};

    let (alloc, list, queue_id) = (0x7ffe_9201usize, 0x7ffe_9202usize, 0x7ffe_9203usize);
    let (fence, fence_raw) = MockResubmitFence::new(0);

    // Case A: recording change via reset_list invalidates a stale Pending attempt (0 execute).
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    let lists = [list as *mut c_void];
    let mut gate = SubmissionGate::default();
    let mut executed = 0usize;
    let mut retired = 0usize;
    let mut mutated = false;
    let (ok, _) = run_resubmit_gated_chunk(
        &mut gate,
        Duration::from_secs(5),
        |gate, session| {
            let outcome = reserve_and_execute_with(
                &mut gate.failed,
                || begin_submit(&lists),
                || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, session) },
                BeginSubmit::execution_possible,
                || executed += 1,
                |pending| {
                    retired += 1;
                    pending.finish_with_mark(queue_id, &fence, 2);
                    true
                },
                |run| {
                    let _ = run();
                },
            );
            (outcome, Some(()))
        },
        |session, remaining| {
            if !mutated {
                mutated = true;
                // Title resets/re-records the list while the stale submit attempt was Pending.
                assert_eq!(reset_list(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0, |_| 0), 0);
                unsafe { (*fence_raw).value.store(1, Ordering::Release) };
            }
            unsafe {
                wait_for_previous_submits_with(
                    None,
                    &lists,
                    Some(session),
                    0,
                    Duration::from_millis(50).min(remaining),
                    |f| super::super::real::fence_completed(f),
                    || false,
                )
                .outcome
            }
        },
        std::thread::yield_now,
        |_| panic!("recording invalidation should abort before max_wait"),
    );
    assert!(!ok, "recording change must invalidate stale pending submission");
    assert!(gate.failed(), "aborted submission must mark gate failed");
    assert_eq!((executed, retired), (0, 0), "invalidated recording must never execute or retire");

    // Case B: object lifetime change (forget_list + same-address reuse with same recording=1).
    cleanup_resubmit_test_entries(&[list], &[alloc]);
    unsafe { (*fence_raw).value.store(0, Ordering::Release) };
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    let mut session = ResubmitSession::default();
    assert_eq!(
        unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, &mut session) },
        ResubmitWaitOutcome::Pending,
    );
    // Destroy the old list and allocate a new list at the exact same address (`recording == 1`, new lifetime).
    forget_list(list);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    drop(begin_submit(&lists).unwrap());

    let mut gate2 = SubmissionGate::default();
    let mut executed2 = 0usize;
    let outcome = reserve_and_execute_with(
        &mut gate2.failed,
        || begin_submit(&lists),
        || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, &mut session) },
        BeginSubmit::execution_possible,
        || executed2 += 1,
        |pending| {
            pending.finish_with_mark(queue_id, &fence, 2);
            true
        },
        |run| {
            let _ = run();
        },
    );
    assert_eq!(outcome, ResubmitWaitOutcome::Removed, "same-address lifetime reuse must invalidate stale session");
    assert!(gate2.failed());
    assert_eq!(executed2, 0);

    // Case C: mid-wait forget_list aborts a long bounded slice promptly (without waiting full 5 s).
    cleanup_resubmit_test_entries(&[list], &[alloc]);
    unsafe { (*fence_raw).value.store(0, Ordering::Release) };
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&lists).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    let mut session3 = ResubmitSession::default();
    assert_eq!(
        unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, &mut session3) },
        ResubmitWaitOutcome::Pending,
    );
    let killer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        forget_list(list);
    });
    let t0 = Instant::now();
    let report = unsafe {
        wait_for_previous_submits_with(
            None,
            &lists,
            Some(&mut session3),
            0,
            Duration::from_secs(5),
            |f| super::super::real::fence_completed(f),
            || false,
        )
    };
    killer.join().unwrap();
    assert_eq!(report.outcome, ResubmitWaitOutcome::Removed);
    assert!(t0.elapsed() < Duration::from_secs(1), "mid-wait lifetime invalidation must abort promptly");
    assert!(!unsafe { (*fence_raw).called_under_state.load(Ordering::Acquire) });

    cleanup_resubmit_test_entries(&[list], &[alloc]);
    drop(fence);
    unsafe { MockResubmitFence::destroy(fence_raw) };
}

#[test]
fn resubmit_gate_device_removal_aborts_cleanly_without_hanging_or_dual_submitting() {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let (alloc, list, queue_id) = (0x7ffe_9301usize, 0x7ffe_9302usize, 0x7ffe_9303usize);
    let (fence, fence_raw) = MockResubmitFence::new(u64::MAX);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);
    let lists = [list as *mut c_void];

    // Case A: fence already returns u64::MAX -> immediate Removed, 0 arm/execute/retire.
    let mut gate = SubmissionGate::default();
    let mut executed = 0usize;
    let mut retired = 0usize;
    let t0 = Instant::now();
    let (ok, _) = run_resubmit_gated_chunk(
        &mut gate,
        Duration::from_secs(5),
        |gate, session| {
            let outcome = reserve_and_execute_with(
                &mut gate.failed,
                || begin_submit(&lists),
                || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, session) },
                BeginSubmit::execution_possible,
                || executed += 1,
                |pending| {
                    retired += 1;
                    pending.finish_with_mark(queue_id, &fence, 2);
                    true
                },
                |run| {
                    let _ = run();
                },
            );
            (outcome, Some(()))
        },
        |_, _| unreachable!("u64::MAX must abort immediately without entering wait"),
        std::thread::yield_now,
        |_| unreachable!("u64::MAX must abort immediately"),
    );
    assert!(!ok);
    assert!(gate.failed());
    assert_eq!((executed, retired), (0, 0));
    assert!(t0.elapsed() < Duration::from_secs(1));

    // Case B: fence flips to u64::MAX mid-wait -> aborts immediately without hanging or executing.
    unsafe { (*fence_raw).value.store(0, Ordering::Release) };
    let fence_ptr_usize = fence_raw as usize;
    let remover = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        unsafe { &*(fence_ptr_usize as *const MockResubmitFence) }
            .value
            .store(u64::MAX, Ordering::Release);
    });
    let mut gate_b = SubmissionGate::default();
    let mut executed_b = 0usize;
    let t1 = Instant::now();
    let (ok_b, _) = run_resubmit_gated_chunk(
        &mut gate_b,
        Duration::from_secs(5),
        |gate, session| {
            let outcome = reserve_and_execute_with(
                &mut gate.failed,
                || begin_submit(&lists),
                || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, session) },
                BeginSubmit::execution_possible,
                || executed_b += 1,
                |pending| {
                    pending.finish_with_mark(queue_id, &fence, 2);
                    true
                },
                |run| {
                    let _ = run();
                },
            );
            (outcome, Some(()))
        },
        |session, remaining| unsafe {
            wait_for_previous_submits_with(
                None,
                &lists,
                Some(session),
                0,
                Duration::from_secs(5).min(remaining),
                |f| super::super::real::fence_completed(f),
                || false,
            )
            .outcome
        },
        std::thread::yield_now,
        |_| panic!("mid-wait u64::MAX should abort before max_wait"),
    );
    remover.join().unwrap();
    assert!(!ok_b);
    assert!(gate_b.failed());
    assert_eq!(executed_b, 0);
    assert!(t1.elapsed() < Duration::from_secs(1), "mid-wait u64::MAX must abort promptly");

    // Case C: device removed reason flips non-zero mid-wait while fence still reads 0 -> aborts promptly.
    unsafe { (*fence_raw).value.store(0, Ordering::Release) };
    let dev_removed = Arc::new(AtomicBool::new(false));
    let dev_removed_bg = Arc::clone(&dev_removed);
    let remover_c = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        dev_removed_bg.store(true, Ordering::Release);
    });
    let mut session_c = ResubmitSession::default();
    let t2 = Instant::now();
    let report_c = unsafe {
        wait_for_previous_submits_with(
            None,
            &lists,
            Some(&mut session_c),
            0,
            Duration::from_secs(5),
            |f| super::super::real::fence_completed(f),
            || dev_removed.load(Ordering::Acquire),
        )
    };
    remover_c.join().unwrap();
    assert_eq!(report_c.outcome, ResubmitWaitOutcome::Removed);
    assert!(t2.elapsed() < Duration::from_secs(1), "device-removed reason must abort wait promptly");

    // Case D: even if fence already reads >= value, device_removed == true returns Removed.
    unsafe { (*fence_raw).value.store(1, Ordering::Release) };
    let report_d = unsafe {
        wait_for_previous_submits_with(
            None,
            &lists,
            None,
            0,
            Duration::ZERO,
            |f| super::super::real::fence_completed(f),
            || true,
        )
    };
    assert_eq!(report_d.outcome, ResubmitWaitOutcome::Removed);
    assert!(!unsafe { (*fence_raw).called_under_state.load(Ordering::Acquire) });

    cleanup_resubmit_test_entries(&[list], &[alloc]);
    drop(fence);
    unsafe { MockResubmitFence::destroy(fence_raw) };
}

#[test]
fn resubmit_wait_never_calls_fence_completed_while_holding_state_lock() {
    use std::time::Duration;

    let (alloc, list, queue_id) = (0x7ffe_9401usize, 0x7ffe_9402usize, 0x7ffe_9403usize);
    let (fence, fence_raw) = MockResubmitFence::new(0);
    let (newer_fence, newer_raw) = MockResubmitFence::new(0);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);
    let lists = [list as *mut c_void];

    // 1. Non-blocking probe while in flight -> Pending, fence queried strictly outside STATE.
    let mut session = ResubmitSession::default();
    assert_eq!(
        unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, &mut session) },
        ResubmitWaitOutcome::Pending,
    );
    // 2. Bounded timeout wait -> Pending, fence queried strictly outside STATE.
    assert_eq!(
        unsafe { wait_for_previous_submits_within(&lists, Duration::from_millis(15)) }.outcome,
        ResubmitWaitOutcome::Pending,
    );
    // 3. Revalidation catches a concurrent newer submit published while fence_completed ran unlocked.
    unsafe { (*fence_raw).value.store(1, Ordering::Release) };
    let newer_clone = newer_fence.clone();
    *unsafe { (*fence_raw).on_poll.lock().unwrap() } = Some(Box::new(move || {
        // Because STATE is unlocked during GetCompletedValue, re-entering STATE succeeds without
        // deadlocking and simulates another thread publishing a newer in-flight submit.
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        let recording = s.recordings[&list];
        s.last_submit.insert(
            list,
            LastSubmit { queue: queue_id + 1, fence: newer_clone, value: 2, recording },
        );
    }));
    assert_eq!(
        unsafe { wait_for_previous_submits_within(&lists, Duration::ZERO) }.outcome,
        ResubmitWaitOutcome::Pending,
        "a newer last_submit published during unlocked fence_completed must not be declared Ready",
    );
    // 4. Signal the newer fence and re-check -> Ready, strictly outside STATE.
    unsafe { (*newer_raw).value.store(2, Ordering::Release) };
    assert_eq!(
        unsafe { wait_for_previous_submits_within(&lists, Duration::from_millis(50)) }.outcome,
        ResubmitWaitOutcome::Ready,
    );
    // 5. Revalidation catches a recording reset happening during unlocked fence_completed -> Removed.
    *unsafe { (*newer_raw).on_poll.lock().unwrap() } = Some(Box::new(move || {
        let mut g = STATE.lock().unwrap();
        *g.as_mut().unwrap().recordings.entry(list).or_default() += 1;
    }));
    assert_eq!(
        unsafe { wait_for_previous_submits_within(&lists, Duration::ZERO) }.outcome,
        ResubmitWaitOutcome::Removed,
        "a recording change during unlocked fence_completed must return Removed",
    );

    assert!(unsafe { (*fence_raw).polls.load(Ordering::Acquire) } > 0);
    assert!(unsafe { (*newer_raw).polls.load(Ordering::Acquire) } > 0);
    assert!(
        !unsafe { (*fence_raw).called_under_state.load(Ordering::Acquire) },
        "fence_completed must never be called while holding STATE.lock()",
    );
    assert!(
        !unsafe { (*newer_raw).called_under_state.load(Ordering::Acquire) },
        "newer fence_completed must never be called while holding STATE.lock()",
    );

    cleanup_resubmit_test_entries(&[list], &[alloc]);
    drop(fence);
    drop(newer_fence);
    unsafe {
        MockResubmitFence::destroy(fence_raw);
        MockResubmitFence::destroy(newer_raw);
    }
}

#[test]
fn submission_gate_gated_methods_preserve_gate_on_pending_and_abort_on_removed() {
    let list = 0x7ffe_9501usize;
    let lists = [list as *mut c_void];

    // submit_gated: Pending -> 0 execute, pins released, gate stays reusable; then Ready -> executes once.
    let mut gate = SubmissionGate::default();
    let mut exec_count = 0usize;
    let pending = unsafe {
        gate.submit_gated(
            std::ptr::null_mut(),
            &lists,
            || ResubmitWaitOutcome::Pending,
            || exec_count += 1,
        )
    };
    assert_eq!(pending, ResubmitWaitOutcome::Pending);
    assert_eq!(exec_count, 0);
    assert!(!gate.failed(), "Pending must not fail SubmissionGate");
    {
        let g = STATE.lock().unwrap();
        let s = g.as_ref().unwrap();
        let lt = s.list_lifetimes[&list];
        assert_eq!(s.submit_pins.get(&(list, lt)).copied().unwrap_or(0), 0);
    }

    // submit_receipted_gated: Pending -> ReceiptedSubmission::Pending, 0 execute, gate stays reusable.
    let rec_pending = unsafe {
        gate.submit_receipted_gated(
            std::ptr::null_mut(),
            &lists,
            || ResubmitWaitOutcome::Pending,
            || exec_count += 1,
        )
    };
    assert!(matches!(rec_pending, ReceiptedSubmission::Pending));
    assert_eq!(exec_count, 0);
    assert!(!gate.failed());

    // submit_receipted_gated: Removed -> NotExecuted, 0 execute, gate becomes failed.
    let rec_removed = unsafe {
        gate.submit_receipted_gated(
            std::ptr::null_mut(),
            &lists,
            || ResubmitWaitOutcome::Removed,
            || exec_count += 1,
        )
    };
    assert!(matches!(rec_removed, ReceiptedSubmission::NotExecuted));
    assert_eq!(exec_count, 0);
    assert!(gate.failed());

    // Subsequent chunk on the failed gate returns Removed without even invoking prepare or execute.
    let mut prepare_ran = false;
    let after_fail = unsafe {
        gate.submit_gated(
            std::ptr::null_mut(),
            &lists,
            || {
                prepare_ran = true;
                ResubmitWaitOutcome::Ready
            },
            || exec_count += 1,
        )
    };
    assert_eq!(after_fail, ResubmitWaitOutcome::Removed);
    assert!(!prepare_ran);
    assert_eq!(exec_count, 0);

    cleanup_resubmit_test_entries(&[list], &[]);
}

#[test]
fn resubmit_gate_cross_queue_submit_pins_blocks_dual_submit() {
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    let (alloc, list, q1, q2) = (0x7ffe_9601usize, 0x7ffe_9602usize, 0x7ffe_9603usize, 0x7ffe_9604usize);
    let (fence, fence_raw) = MockResubmitFence::new(0);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let lists = [list as *mut c_void];

    // Thread B on Q2 has armed PendingSubmit (`submit_pins == 1`, BEFORE `record_submit`!).
    // `last_submit` is still None — ONLY `submit_pins` marks the list in flight.
    let armed_on_q2 = begin_submit(&lists).unwrap().execution_possible();

    // Thread A on Q1 enters `reserve_and_execute_with` (its own `BeginSubmit` brings pins to 2;
    // `check_resubmit_ready` passes `self_pins = 1`): MUST see `2 > 1` -> Pending with 0 execute!
    let mut failed = false;
    let mut executed = 0usize;
    let mut session = ResubmitSession::default();
    let outcome = reserve_and_execute_with(
        &mut failed,
        || begin_submit(&lists),
        || unsafe { check_resubmit_ready(q1 as *mut c_void, &lists, &mut session) },
        BeginSubmit::execution_possible,
        || executed += 1,
        |pending| {
            pending.finish_with_mark(q1, &fence, 99);
            true
        },
        |run| {
            let _ = run();
        },
    );
    assert_eq!(outcome, ResubmitWaitOutcome::Pending, "cross-queue armed submit_pins > self_pins must block dual-submit");
    assert_eq!(executed, 0);
    assert!(!failed);
    assert!(session.identities.is_some(), "Pending from submit_pins must capture session identities");

    // Unlocked wait (`self_pins = 0`) while Q2 still holds PendingSubmit (`pins == 1 > 0`): times out -> Pending.
    let report = unsafe {
        wait_for_previous_submits_with(
            None,
            &lists,
            Some(&mut session),
            0,
            Duration::from_millis(20),
            |f| super::super::real::fence_completed(f),
            || false,
        )
    };
    assert_eq!(report.outcome, ResubmitWaitOutcome::Pending);

    // Background thread finishes Q2's PendingSubmit (releasing its pin and publishing `last_submit`
    // at fence value 1), then signals fence = 1 after a short delay. Q1's gated loop must wait
    // through BOTH the pin release AND the newly published fence before executing once.
    let q2_published = Arc::new(AtomicBool::new(false));
    let q2_pub_bg = Arc::clone(&q2_published);
    let fence_bg = fence.clone();
    let fence_ptr_usize = fence_raw as usize;
    let q2_worker = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        armed_on_q2.finish_with_mark(q2, &fence_bg, 1);
        q2_pub_bg.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(25));
        unsafe { &*(fence_ptr_usize as *const MockResubmitFence) }
            .value
            .store(1, Ordering::Release);
    });

    let mut gate = SubmissionGate::default();
    let mut exec_count = 0usize;
    let mut exec_saw_fence_done = false;
    let (ok, _) = run_resubmit_gated_chunk_with(
        &mut gate,
        &mut session,
        Duration::from_secs(5),
        |gate, session| {
            let outcome = reserve_and_execute_with(
                &mut gate.failed,
                || begin_submit(&lists),
                || unsafe { check_resubmit_ready(q1 as *mut c_void, &lists, session) },
                BeginSubmit::execution_possible,
                || {
                    exec_count += 1;
                    exec_saw_fence_done =
                        q2_published.load(Ordering::Acquire) && unsafe { (*fence_raw).value.load(Ordering::Acquire) >= 1 };
                },
                |pending| {
                    pending.finish_with_mark(q1, &fence, 2);
                    true
                },
                |run| {
                    let _ = run();
                },
            );
            (outcome, Some(()))
        },
        |session, remaining| unsafe {
            wait_for_previous_submits_with(
                None,
                &lists,
                Some(session),
                0,
                Duration::from_millis(20).min(remaining),
                |f| super::super::real::fence_completed(f),
                || false,
            )
            .outcome
        },
        std::thread::yield_now,
        |_| panic!("Q1 should resume after Q2's pin and fence complete"),
    );
    q2_worker.join().unwrap();
    assert!(ok);
    assert_eq!(exec_count, 1);
    assert!(exec_saw_fence_done, "Q1 must not execute until Q2's armed pin AND published GPU fence complete");

    // A permanently leaked pin (as after a failed native_queue_signal) must hit finite max_wait and
    // abort with Removed (0 execute, no infinite hang).
    let leaked_pin = begin_submit(&lists).unwrap().execution_possible();
    let mut gate_leaked = SubmissionGate::default();
    let mut exec_leaked = 0usize;
    let mut max_wait_hit = false;
    let t0 = Instant::now();
    let (ok_leaked, _) = run_resubmit_gated_chunk(
        &mut gate_leaked,
        Duration::from_millis(50),
        |gate, session| {
            let outcome = reserve_and_execute_with(
                &mut gate.failed,
                || begin_submit(&lists),
                || unsafe { check_resubmit_ready(q1 as *mut c_void, &lists, session) },
                BeginSubmit::execution_possible,
                || exec_leaked += 1,
                |pending| {
                    pending.finish_with_mark(q1, &fence, 3);
                    true
                },
                |run| {
                    let _ = run();
                },
            );
            (outcome, Some(()))
        },
        |session, remaining| unsafe {
            wait_for_previous_submits_with(
                None,
                &lists,
                Some(session),
                0,
                Duration::from_millis(20).min(remaining),
                |f| super::super::real::fence_completed(f),
                || false,
            )
            .outcome
        },
        std::thread::yield_now,
        |waited| {
            max_wait_hit = true;
            unsafe { log_resubmit_max_wait_abort(q1 as *mut c_void, &lists, waited, Duration::from_millis(50)) };
        },
    );
    drop(leaked_pin);
    assert!(!ok_leaked);
    assert!(gate_leaked.failed());
    assert!(max_wait_hit);
    assert_eq!(exec_leaked, 0);
    assert!(t0.elapsed() < Duration::from_secs(1));
    assert!(!unsafe { (*fence_raw).called_under_state.load(Ordering::Acquire) });

    cleanup_resubmit_test_entries(&[list], &[alloc]);
    drop(fence);
    unsafe { MockResubmitFence::destroy(fence_raw) };
}

#[test]
fn resubmit_gate_finite_max_wait_aborts_cleanly_without_dual_submitting() {
    use std::time::{Duration, Instant};

    let (alloc, list, queue_id) = (0x7ffe_9701usize, 0x7ffe_9702usize, 0x7ffe_9703usize);
    let (fence, fence_raw) = MockResubmitFence::new(0);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    let lists = [list as *mut c_void];
    let max_wait = Duration::from_millis(60);
    let mut gate = SubmissionGate::default();
    let mut armed = 0usize;
    let mut executed = 0usize;
    let mut retired = 0usize;
    let mut max_wait_logged = false;

    let t0 = Instant::now();
    let (ok, res) = run_resubmit_gated_chunk(
        &mut gate,
        max_wait,
        |gate, session| {
            let outcome = reserve_and_execute_with(
                &mut gate.failed,
                || begin_submit(&lists),
                || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, session) },
                |begin| {
                    armed += 1;
                    begin.execution_possible()
                },
                || executed += 1,
                |pending| {
                    retired += 1;
                    pending.finish_with_mark(queue_id, &fence, 2);
                    true
                },
                |run| {
                    let _ = run();
                },
            );
            (outcome, Some(()))
        },
        |session, remaining| unsafe {
            wait_for_previous_submits_with(
                None,
                &lists,
                Some(session),
                0,
                Duration::from_millis(20).min(remaining),
                |f| super::super::real::fence_completed(f),
                || false,
            )
            .outcome
        },
        std::thread::yield_now,
        |waited| {
            max_wait_logged = true;
            unsafe { log_resubmit_max_wait_abort(queue_id as *mut c_void, &lists, waited, max_wait) };
        },
    );
    let elapsed = t0.elapsed();

    assert!(!ok && res.is_none(), "exhausting max_wait must abort cleanly as Removed");
    assert!(gate.failed(), "max_wait abort must fail SubmissionGate so later chunks do not run");
    assert!(max_wait_logged, "max_wait abort callback must run");
    assert_eq!((armed, executed, retired), (0, 0, 0), "max_wait abort must never dual-submit or retire");
    assert!(elapsed >= Duration::from_millis(50) && elapsed < Duration::from_secs(1));
    assert!(!unsafe { (*fence_raw).called_under_state.load(Ordering::Acquire) });

    cleanup_resubmit_test_entries(&[list], &[alloc]);
    drop(fence);
    unsafe { MockResubmitFence::destroy(fence_raw) };
}

#[test]
fn resubmit_gate_title_fifo_preserves_same_queue_order_without_blocking_internal_queue_ops() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    let (alloc_a, list_a, alloc_b, list_b, queue_id) =
        (0x7ffe_9801usize, 0x7ffe_9802usize, 0x7ffe_9803usize, 0x7ffe_9804usize, 0x7ffe_9805usize);
    let (fence, fence_raw) = MockResubmitFence::new(0);
    created_on(list_a, alloc_a, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    created_on(list_b, alloc_b, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list_a as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
    let t1_in_wait = Arc::new(AtomicBool::new(false));
    let t2_started = Arc::new(AtomicBool::new(false));

    // Title Thread 1 submits [list_a] (in flight) holding the per-queue title FIFO lock across
    // its unlocked resubmit wait (while releasing `queue_submit(queue_id)`).
    let order_1 = Arc::clone(&order);
    let t1_wait_flag = Arc::clone(&t1_in_wait);
    let fence_1 = fence.clone();
    let t1 = std::thread::spawn(move || {
        let lists_a = [list_a as *mut c_void];
        let mut gate = SubmissionGate::default();
        let (ok, _) = with_title_queue_fifo(queue_id, || {
            run_resubmit_gated_chunk(
                &mut gate,
                Duration::from_secs(5),
                |gate, session| {
                    super::super::queue_submit::with(queue_id, || {
                        let outcome = reserve_and_execute_with(
                            &mut gate.failed,
                            || begin_submit(&lists_a),
                            || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists_a, session) },
                            BeginSubmit::execution_possible,
                            || order_1.lock().unwrap().push("A"),
                            |pending| {
                                pending.finish_with_mark(queue_id, &fence_1, 2);
                                true
                            },
                            |run| {
                                let _ = run();
                            },
                        );
                        (outcome, Some(()))
                    })
                },
                |session, remaining| {
                    t1_wait_flag.store(true, Ordering::Release);
                    unsafe {
                        wait_for_previous_submits_with(
                            None,
                            &lists_a,
                            Some(session),
                            0,
                            Duration::from_millis(20).min(remaining),
                            |f| super::super::real::fence_completed(f),
                            || false,
                        )
                        .outcome
                    }
                },
                std::thread::yield_now,
                |_| panic!("thread 1 should resume once fence signals"),
            )
        });
        assert!(ok);
    });

    while !t1_in_wait.load(Ordering::Acquire) {
        std::thread::yield_now();
    }

    // While Thread 1 is waiting on [list_a]:
    // 1. An internal `queue_submit` caller (e.g. `q_signal_x` / `sparse` / `present`) MUST NOT block.
    assert!(
        super::super::queue_submit::try_with(queue_id, || ()).is_some(),
        "internal queue_submit callers must remain unblocked while title FIFO waits on a resubmit",
    );

    // 2. Title Thread 2 submits ready [list_b] on the same queue: MUST wait behind Thread 1 in FIFO order.
    let order_2 = Arc::clone(&order);
    let t2_flag = Arc::clone(&t2_started);
    let fence_2 = fence.clone();
    let t2 = std::thread::spawn(move || {
        let lists_b = [list_b as *mut c_void];
        let mut gate = SubmissionGate::default();
        t2_flag.store(true, Ordering::Release);
        let (ok, _) = with_title_queue_fifo(queue_id, || {
            run_resubmit_gated_chunk(
                &mut gate,
                Duration::from_secs(5),
                |gate, session| {
                    super::super::queue_submit::with(queue_id, || {
                        let outcome = reserve_and_execute_with(
                            &mut gate.failed,
                            || begin_submit(&lists_b),
                            || unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists_b, session) },
                            BeginSubmit::execution_possible,
                            || order_2.lock().unwrap().push("B"),
                            |pending| {
                                pending.finish_with_mark(queue_id, &fence_2, 3);
                                true
                            },
                            |run| {
                                let _ = run();
                            },
                        );
                        (outcome, Some(()))
                    })
                },
                |_, _| unreachable!("list_b has no prior submit"),
                std::thread::yield_now,
                |_| unreachable!("list_b has no prior submit"),
            )
        });
        assert!(ok);
    });

    while !t2_started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(25));
    assert!(
        order.lock().unwrap().is_empty(),
        "same-queue title Thread 2 must not jump ahead of waiting Thread 1",
    );

    // Signal [list_a]'s prior fence: Thread 1 executes "A", then Thread 2 executes "B".
    unsafe { (*fence_raw).value.store(1, Ordering::Release) };
    t1.join().unwrap();
    t2.join().unwrap();

    assert_eq!(*order.lock().unwrap(), vec!["A", "B"], "same-queue title submits must stay strictly FIFO");

    forget_queue(super::super::present::QueueId::for_test(queue_id));
    cleanup_resubmit_test_entries(&[list_a, list_b], &[alloc_a, alloc_b]);
    drop(fence);
    unsafe { MockResubmitFence::destroy(fence_raw) };
}

#[test]
fn resubmit_check_pins_session_identities_even_when_revalidation_returns_pending() {
    let (alloc, list, queue_id) = (0x7ffe_9901usize, 0x7ffe_9902usize, 0x7ffe_9903usize);
    let (fence, fence_raw) = MockResubmitFence::new(1);
    let (newer_fence, newer_raw) = MockResubmitFence::new(0);
    created_on(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let first = begin_submit(&[list as *mut c_void]).unwrap().execution_possible();
    first.finish_with_mark(queue_id, &fence, 1);

    // Initial fence is already complete (1 >= 1), so `pending` is empty; during the unlocked poll,
    // another thread publishes a newer `last_submit`, causing `revalidate_probes_in` to return Pending.
    let newer_clone = newer_fence.clone();
    *unsafe { (*fence_raw).on_poll.lock().unwrap() } = Some(Box::new(move || {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        let recording = s.recordings[&list];
        s.last_submit.insert(
            list,
            LastSubmit { queue: queue_id + 1, fence: newer_clone, value: 2, recording },
        );
    }));

    let lists = [list as *mut c_void];
    let mut session = ResubmitSession::default();
    let _own_pin = begin_submit(&lists).unwrap();
    let outcome = unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, &mut session) };
    drop(_own_pin);
    assert_eq!(outcome, ResubmitWaitOutcome::Pending);
    assert!(
        session.identities.is_some(),
        "session.identities must be pinned even when Pending originates from revalidation",
    );

    // If the list is reset/re-recorded before retry (and the newer fence completes), the pinned
    // session identities must reject the stale attempt as Removed!
    assert_eq!(reset_list(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0, |_| 0), 0);
    unsafe { (*newer_raw).value.store(2, Ordering::Release) };
    let _own_pin2 = begin_submit(&lists).unwrap();
    let retry_outcome = unsafe { check_resubmit_ready(queue_id as *mut c_void, &lists, &mut session) };
    drop(_own_pin2);
    assert_eq!(retry_outcome, ResubmitWaitOutcome::Removed);

    cleanup_resubmit_test_entries(&[list], &[alloc]);
    drop(fence);
    drop(newer_fence);
    unsafe {
        MockResubmitFence::destroy(fence_raw);
        MockResubmitFence::destroy(newer_raw);
    }
}

#[test]
fn eager_idle_since_stamped_on_unused_and_cleared_on_reuse() {
    let mut s = State::default();
    let owner = 0x7ffe_a100usize;
    let spare_a = 0x7ffe_a101usize;
    let spare_b = 0x7ffe_a102usize;
    let list_1 = 0x7ffe_a201usize;
    let list_2 = 0x7ffe_a202usize;

    // Recording on `spare_a` leaves `idle_since == None`.
    move_list(&mut s, list_1, spare_a);
    move_list(&mut s, list_2, spare_a);
    assert_eq!(s.backings[&spare_a].idle_since, None);

    // Moving only one of two users leaves `spare_a` still busy (`idle_since == None`).
    move_list(&mut s, list_1, spare_b);
    assert_eq!(s.backings[&spare_a].idle_since, None);
    assert_eq!(s.backings[&spare_b].idle_since, None);

    // Moving the last user off `spare_a` eagerly stamps `idle_since = Some(...)`.
    move_list(&mut s, list_2, spare_b);
    let first_stamp = s.backings[&spare_a].idle_since;
    assert!(first_stamp.is_some(), "draining last user via move_list must eagerly stamp idle_since");

    // Reusing `spare_a` clears `idle_since` immediately.
    move_list(&mut s, list_2, spare_a);
    assert_eq!(s.backings[&spare_a].idle_since, None, "reusing backing via move_list must clear idle_since");

    // A backing with active `submit_pins` must NOT be stamped idle when its last user retires,
    // and MUST be stamped once `release_submit_pins` drops `submit_pins` to 0.
    s.list_lifetimes.insert(list_2, 1);
    s.submit_pins.insert((list_2, 1), 1);
    s.backings.get_mut(&spare_a).unwrap().submit_pins = 1;
    retire_recording_in(&mut s, list_2);
    assert!(s.backings[&spare_a].users.is_empty());
    assert_eq!(s.backings[&spare_a].idle_since, None, "submit_pins > 0 must prevent idle_since stamping");

    release_submit_pins(&mut s, &[SubmitEntry { list: list_2, backing: Some(spare_a), recording: 1, lifetime: 1 }]);
    assert_eq!(s.backings[&spare_a].submit_pins, 0);
    assert!(
        s.backings[&spare_a].idle_since.is_some(),
        "releasing last submit_pin on userless backing must eagerly stamp idle_since"
    );

    // `commit_reset` clears `idle_since` on the promoted candidate and stamps the displaced current
    // backing if unused.
    s.types.insert(owner, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    s.cur.insert(owner, spare_b);
    s.aside.insert(owner, vec![spare_a]);
    unpin_users_in(&mut s, owner);
    assert!(s.backings[&spare_b].idle_since.is_some(), "unpin_users_in must eagerly stamp idle_since");
    s.backings.get_mut(&spare_b).unwrap().idle_since = None; // simulate freshly cleared before swap
    let (mine, probes) = namespace_probes(&s, owner);
    let token = reserve_reset(&mut s, owner).unwrap();
    let mut retired = Vec::new();
    assert!(commit_reset(&mut s, owner, spare_b, spare_a, token, &mine, &probes, true, false, &mut retired));
    assert_eq!(s.backings[&spare_a].idle_since, None, "promoted candidate must clear idle_since");
    assert!(
        s.backings[&spare_b].idle_since.is_some(),
        "displaced unused current backing pushed to aside must eagerly stamp idle_since"
    );
}

#[test]
fn aside_selection_prefers_own_and_mru_to_avoid_fifo_carousel_starvation() {
    use std::time::{Duration, Instant};

    let mut s = State::default();
    let owner = 0x7ffe_b100usize;
    let donor = 0x7ffe_b200usize;
    let old_spare = 0x7ffe_b101usize;
    let mid_spare = 0x7ffe_b102usize;
    let new_spare = 0x7ffe_b103usize;
    let donor_old = 0x7ffe_b201usize;
    let donor_new = 0x7ffe_b202usize;

    s.types.insert(owner, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    s.types.insert(donor, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    s.cur.insert(owner, 0x7ffe_b1ff);
    s.aside.insert(owner, vec![old_spare, mid_spare, new_spare]);
    for raw in [old_spare, mid_spare, new_spare, owner, donor_old, donor_new] {
        backing_mut(&mut s, raw);
    }

    let free_all: HashSet<usize> = [old_spare, mid_spare, new_spare, owner].into_iter().collect();
    // Without `owner` in aside, MRU (back of `aside`) is chosen so `old_spare` stays untouched.
    assert_eq!(pick_aside_candidate(&s, owner, &free_all), Some(new_spare));

    // When `owner` (the title's own allocator) is free in `aside`, prefer it first so pool-created
    // spares move into `aside` and become trimmable.
    s.aside.get_mut(&owner).unwrap().insert(0, owner);
    assert_eq!(pick_aside_candidate(&s, owner, &free_all), Some(owner));

    // Shared spares across allocators of the same type are also ordered newest-idle first so older
    // excess spares age out cleanly instead of rotating FIFO.
    let now = Instant::now();
    s.backings.get_mut(&donor_old).unwrap().idle_since = Some(now - Duration::from_secs(30));
    s.backings.get_mut(&donor_new).unwrap().idle_since = Some(now - Duration::from_secs(1));
    s.aside.insert(donor, vec![donor_old, donor_new]);
    let shared = shared_aside_probes(&s, owner, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let shared_raws: Vec<usize> = shared.iter().map(|(_, raw, _)| *raw).collect();
    assert_eq!(shared_raws, vec![donor_new, donor_old], "shared spares must prefer newest-idle first");
}

#[test]
fn max_trim_per_pass_64_drains_large_backlog_safely() {
    use std::time::{Duration, Instant};

    assert_eq!(MAX_TRIM_PER_PASS, 64, "MAX_TRIM_PER_PASS must be 64 to drain large backlogs promptly");
    let mut s = State::default();
    let owner = 0x7ffe_c000usize;
    let cur = 0x7ffe_c001usize;
    s.types.insert(owner, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    s.cur.insert(owner, cur);

    let now = Instant::now();
    let mut aside_list = vec![owner];
    for i in 0..100usize {
        let raw = 0x7ffe_c100 + i;
        aside_list.push(raw);
        let b = backing_mut(&mut s, raw);
        // Distinct timestamps so oldest-first selection order is deterministic.
        b.idle_since = Some(now - Duration::from_secs(120 - i as u64));
    }
    s.aside.insert(owner, aside_list);

    // First pass with `keep_per_type = 4` drains 64 oldest excess spares (leaving 36 + owner).
    let probes_1 = collect_trim_probes_in(&s);
    assert_eq!(probes_1.len(), 100);
    let d1 = detach_trimmed_aside_in(&mut s, &probes_1, now, 4, Duration::from_secs(15), MAX_TRIM_PER_PASS);
    assert_eq!(d1.len(), 64, "first pass must release MAX_TRIM_PER_PASS=64 excess spares");
    assert_eq!(s.aside[&owner].len(), 1 + 36, "title owner + 36 remaining spares after first pass");

    // Second pass drains the remaining 32 excess spares down to the warm keep ring (4 spares + owner).
    let probes_2 = collect_trim_probes_in(&s);
    let d2 = detach_trimmed_aside_in(&mut s, &probes_2, now, 4, Duration::from_secs(15), MAX_TRIM_PER_PASS);
    assert_eq!(d2.len(), 32, "second pass must drain remaining 32 excess spares down to keep=4");
    assert_eq!(s.aside[&owner].len(), 1 + 4, "title owner + 4 kept warm spares");
    assert!(s.aside[&owner].contains(&owner), "title's own allocator must never be trimmed");
}

#[test]
fn aside_count_excludes_title_owners_and_free_reset_repatriates_to_hard_trim_one_per_type() {
    use std::time::{Duration, Instant};

    let mut s = State::default();
    let owner_a = 0x7ffe_d100usize;
    let owner_b = 0x7ffe_d200usize;
    let owner_c = 0x7ffe_d300usize;
    let spare_a = 0x7ffe_d101usize;
    let spare_b = 0x7ffe_d201usize;
    let spare_b2 = 0x7ffe_d202usize;
    let spare_c = 0x7ffe_d301usize;
    let now = Instant::now();

    for owner in [owner_a, owner_b, owner_c] {
        s.types.insert(owner, D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    }
    // Simulate post-load state: owners A, B, C were swapped onto spares and now sit in `aside`.
    s.cur.insert(owner_a, spare_a);
    s.cur.insert(owner_b, spare_b);
    s.cur.insert(owner_c, spare_c);
    s.aside.insert(owner_a, vec![owner_a]);
    s.aside.insert(owner_b, vec![owner_b, spare_b2]);
    s.aside.insert(owner_c, vec![owner_c]);

    for raw in [owner_a, owner_b, owner_c, spare_a, spare_b, spare_b2, spare_c] {
        let b = backing_mut(&mut s, raw);
        b.idle_since = Some(now - Duration::from_secs(30));
    }

    // 1. `aside_spare_count_in` counts ONLY UCL-owned spares (`raw != owner`: just `spare_b2`),
    //    never inflating by the 3 title-owned allocators (`owner_a`, `owner_b`, `owner_c`).
    assert_eq!(aside_spare_count_in(&s), 1);

    // 2. `should_repatriate_owner_on_free_reset` triggers for swapped free owners (even if not
    //    `already_reset`, because `title_reset` resets the owner synchronously before committing).
    let free_all: HashSet<usize> = [owner_a, owner_b, owner_c, spare_a, spare_b, spare_b2, spare_c]
        .into_iter()
        .collect();
    assert!(should_repatriate_owner_on_free_reset(&s, owner_a, spare_a, &free_all));
    assert!(should_repatriate_owner_on_free_reset(&s, owner_b, spare_b, &free_all));
    assert!(should_repatriate_owner_on_free_reset(&s, owner_c, spare_c, &free_all));
    assert!(!should_repatriate_owner_on_free_reset(&s, owner_c, owner_c, &free_all));
    let free_without_c: HashSet<usize> = [spare_c].into_iter().collect();
    assert!(!should_repatriate_owner_on_free_reset(&s, owner_c, spare_c, &free_without_c));

    // 3. Synchronous `title_reset` repatriation (`commit_reset` with `candidate == owner` and
    //    `swap = true`) moves `owner_a` & `owner_b` back to active (`s.cur` entry removed) while
    //    moving `spare_a` & `spare_b` into `s.aside` where hard trim (`HARD_KEEP_IDLE_PER_TYPE=1`)
    //    can reclaim them safely without racing any title thread's active `s.cur`.
    for (owner, cur) in [(owner_a, spare_a), (owner_b, spare_b)] {
        let (mine, probes) = namespace_probes(&s, owner);
        let token = reserve_reset(&mut s, owner).expect("reserve reset");
        let mut retired = Vec::new();
        assert!(commit_reset(&mut s, owner, cur, owner, token, &mine, &probes, true, false, &mut retired));
        s.backings.get_mut(&cur).unwrap().idle_since = Some(now - Duration::from_secs(30));
    }
    assert!(!s.cur.contains_key(&owner_a) && !s.cur.contains_key(&owner_b));
    assert_eq!(s.cur.get(&owner_c), Some(&spare_c), "un-reset owner_c stays on spare_c untouched");
    assert_eq!(aside_spare_count_in(&s), 3, "spare_a, spare_b, spare_b2 are now all reclaimable spares");

    // 4. Hard trim (`HARD_KEEP_IDLE_PER_TYPE = 1`) trims 3 idle spares down to strictly 1 spare
    //    while never touching active `s.cur[owner_c]` (`spare_c`) or title-owned `owner_c`.
    let (hard_keep, hard_idle, max_rel) = aside_trim_policy(true, DEFAULT_KEEP_IDLE_PER_TYPE, DEFAULT_IDLE_SECS);
    assert_eq!(hard_keep, 1);
    let trim_probes = collect_trim_probes_in(&s);
    assert_eq!(trim_probes.len(), 3);
    assert!(trim_probes.iter().all(|(_, raw, _, _)| *raw != spare_c && *raw != owner_c));
    let detached = detach_trimmed_aside_in(&mut s, &trim_probes, now, hard_keep, hard_idle, max_rel);
    assert_eq!(detached.len(), 2, "HARD_KEEP_IDLE_PER_TYPE=1 must trim 3 idle spares down to 1");
    assert_eq!(aside_spare_count_in(&s), 1);
    assert_eq!(s.cur.get(&owner_c), Some(&spare_c));
    assert!(s.aside[&owner_c].contains(&owner_c), "title's own owner_c is never trimmed");
}

#[test]
fn current_resolves_swaps_without_locking_state_and_reset_list_commits_once() {
    if !enabled() {
        return;
    }
    let (alloc, spare, list) = (0x7ffe_e100usize, 0x7ffe_e200usize, 0x7ffe_e300usize);
    struct Cleanup(usize, usize, usize);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let mut g = STATE.lock().unwrap();
            if let Some(s) = g.as_mut() {
                s.cur_remove(self.0);
                s.types.remove(&self.0);
                s.of_list.remove(&self.2);
                s.recordings.remove(&self.2);
                s.backings.remove(&self.0);
                s.backings.remove(&self.1);
            }
        }
    }
    let _cleanup = Cleanup(alloc, spare, list);

    // Unswapped and swapped `current(alloc)` must never acquire `STATE.lock()`.
    {
        let _state_guard = STATE.lock().unwrap();
        assert_eq!(current(alloc), alloc);
    }
    stand_in_for_test(alloc, spare);
    {
        let _state_guard = STATE.lock().unwrap();
        assert_eq!(current(alloc), spare, "swapped allocator must resolve outside STATE.lock()");
    }

    // Failed native reset does not commit `of_list` / `recordings`.
    let hr_fail = reset_list(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0, |backing| {
        assert_eq!(backing, spare);
        crate::util::E_FAIL
    });
    assert_eq!(hr_fail, crate::util::E_FAIL);
    assert_eq!(recording_backing(list), None);

    // Successful native reset commits `of_list`, `types`, and `recordings` under one STATE lock
    // (holding STATE on this thread is forbidden during the driver reset callback).
    let hr_ok = reset_list(list, alloc, D3D12_COMMAND_LIST_TYPE_DIRECT.0, |backing| {
        assert_eq!(backing, spare);
        assert!(state_free_on_this_thread(), "STATE must not be held during reset callback");
        0
    });
    assert_eq!(hr_ok, 0);
    assert_eq!(recording_backing(list), Some(spare));
    assert_eq!(type_for_test(alloc), Some(D3D12_COMMAND_LIST_TYPE_DIRECT.0));

    // Removing the stand-in falls back cleanly to `alloc`.
    {
        let mut g = STATE.lock().unwrap();
        global_state(&mut g).cur_remove(alloc);
        assert_eq!(current(alloc), alloc);
    }
}

#[test]
fn wine_defaults_and_pressure_escalation_tighten_alloc_pool_retention() {
    use super::super::governor::Level;

    assert_eq!(parse_idle_secs_for(None, false), DEFAULT_IDLE_SECS);
    assert_eq!(parse_idle_secs_for(None, true), WINE_IDLE_SECS);
    assert_eq!(parse_idle_secs_for(Some("12"), true), 12);
    assert_eq!(parse_idle_secs_for(Some("0"), true), 1);
    assert_eq!(parse_idle_secs_for(Some("999"), true), 300);

    assert_eq!(parse_keep_idle_per_type_for(None, false), DEFAULT_KEEP_IDLE_PER_TYPE);
    assert_eq!(parse_keep_idle_per_type_for(None, true), WINE_KEEP_IDLE_PER_TYPE);
    assert_eq!(parse_keep_idle_per_type_for(Some("6"), true), 6);
    assert_eq!(parse_keep_idle_per_type_for(Some("0"), true), 0);
    assert_eq!(parse_keep_idle_per_type_for(Some("500"), true), 256);

    assert!(!effective_hard_trim(false, false, Level::Green));
    assert!(effective_hard_trim(true, false, Level::Green));
    assert!(effective_hard_trim(false, true, Level::Green));
    assert!(effective_hard_trim(false, false, Level::Soft));
    assert!(effective_hard_trim(false, false, Level::Hard));
    assert!(effective_hard_trim(false, false, Level::Critical));
}
