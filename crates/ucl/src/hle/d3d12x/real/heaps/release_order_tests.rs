#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[repr(C)]
struct FakeHeap {
    vtable: *const usize,
    refs: u32,
    scripted: bool,
    releases: u32,
    freed: fn(usize),
    ext_vtable: [usize; 4],
    orig_vtable: [usize; 3],
}

std::thread_local! {
    static EVENTS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn event(name: &'static str) {
    EVENTS.with(|events| events.borrow_mut().push(name));
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    let heap = &mut *(this as *mut FakeHeap);
    if heap.scripted {
        3 // Make the helper take its compatibility path deterministically.
    } else {
        heap.refs += 1;
        heap.refs
    }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    let heap = &mut *(this as *mut FakeHeap);
    if heap.scripted {
        heap.releases += 1;
        if heap.releases == 2 {
            (heap.freed)(this as usize);
            0
        } else {
            2
        }
    } else {
        heap.refs -= 1;
        if heap.refs == 0 {
            (heap.freed)(this as usize);
        }
        heap.refs
    }
}

fn fake(refs: u32, scripted: bool, freed: fn(usize)) -> *mut FakeHeap {
    let heap = Box::into_raw(Box::new(FakeHeap {
        vtable: std::ptr::null(),
        refs,
        scripted,
        releases: 0,
        freed,
        ext_vtable: [0; 4],
        orig_vtable: [0; 3],
    }));
    unsafe {
        (*heap).orig_vtable[1] = add_ref as usize;
        (*heap).orig_vtable[2] = release as usize;
        (*heap).ext_vtable[0] = (*heap).orig_vtable.as_ptr() as usize;
        (*heap).ext_vtable[2] = add_ref as usize;
        (*heap).ext_vtable[3] = release as usize;
        (*heap).vtable = (*heap).ext_vtable.as_ptr().add(1);
    }
    heap
}

fn note_freed(_: usize) {
    event("freed");
}

#[test]
fn last_release_takes_before_free_and_frees_afterward() {
    EVENTS.with(|events| events.borrow_mut().clear());
    let heap = fake(2, false, note_freed);
    unsafe {
        assert_eq!(release_taking_first(heap.cast(), || event("take"), |()| event("after")), 1);
        assert!(EVENTS.with(|events| events.borrow().is_empty()), "a non-final release keeps the state");
        assert_eq!(release_taking_first(heap.cast(), || event("take"), |()| event("after")), 0);
        drop(Box::from_raw(heap));
    }
    assert_eq!(EVENTS.with(|events| events.borrow().clone()), ["take", "freed", "after"]);
}

#[test]
fn missed_probe_takes_once_after_final_release() {
    EVENTS.with(|events| events.borrow_mut().clear());
    let heap = fake(0, true, note_freed);
    unsafe {
        assert_eq!(release_taking_first(heap.cast(), || event("take"), |()| event("after")), 0);
        drop(Box::from_raw(heap));
    }
    assert_eq!(
        EVENTS.with(|events| events.borrow().clone()),
        ["freed", "take", "after"],
        "the compatibility fallback cannot close the post-free address-reuse window"
    );
}

#[test]
fn memory_heap_release_keeps_replacement_at_reused_address() {
    fn replace(addr: usize) {
        let replacement = HeapUma { size: 0x2_0000, align: 0x1_0000, prefer_coherent: false, prefer_coherent_upload: false, cpu_readback: false, block: None };
        HEAP_UMA.lock().unwrap().get_or_insert_with(HashMap::new).insert(addr, replacement);
    }

    let heap = fake(1, false, replace);
    let addr = heap as usize;
    let old = HeapUma { size: 0x1_0000, align: 0x1_0000, prefer_coherent: false, prefer_coherent_upload: false, cpu_readback: false, block: None };
    HEAP_UMA.lock().unwrap().get_or_insert_with(HashMap::new).insert(addr, old);
    unsafe {
        assert_eq!(mem_heap_release(heap.cast()), 0);
        drop(Box::from_raw(heap));
    }
    let kept = HEAP_UMA.lock().unwrap().as_mut().and_then(|heaps| heaps.remove(&addr));
    assert_eq!(kept.map(|heap| heap.size), Some(0x2_0000), "the final Release must not remove replacement bookkeeping");
}

#[test]
fn evict_abi_rs_for_device_clears_only_target_device_entries() {
    let dev_a = 0xDEAD_BEEF_1000usize;
    let dev_b = 0xDEAD_BEEF_2000usize;
    let rs_a_by_dev = 0xAAA1usize;
    let rs_b_by_dev = 0xBBB1usize;
    let rs_a_sampler = 0xAAA2usize;
    let rs_b_sampler = 0xBBB2usize;

    {
        let mut roots = ABI_RS_BY_DEV.lock().unwrap();
        let map = roots.get_or_insert_with(HashMap::new);
        map.insert(dev_a, rs_a_by_dev);
        map.insert(dev_b, rs_b_by_dev);
    }
    {
        let mut samplers = ABI_RS_SAMPLERS.lock().unwrap();
        let map = samplers.get_or_insert_with(HashMap::new);
        map.insert((dev_a, vec![1, 2]), rs_a_sampler);
        map.insert((dev_b, vec![1, 2]), rs_b_sampler);
    }

    let evicted = evict_abi_rs_for_device(dev_a);
    assert!(evicted.contains(&rs_a_by_dev));
    assert!(evicted.contains(&rs_a_sampler));
    assert!(!evicted.contains(&rs_b_by_dev));
    assert!(!evicted.contains(&rs_b_sampler));

    // Clean up `dev_b` synthetic entries so global state stays pristine for other tests.
    let evicted_b = evict_abi_rs_for_device(dev_b);
    assert!(evicted_b.contains(&rs_b_by_dev));
    assert!(evicted_b.contains(&rs_b_sampler));
}
