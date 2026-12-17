#![cfg(feature = "t-d3d12x-misc")]
use super::*;

fn object(ptr: usize, va: u64, size: u64, heap: u64, offset: u64) -> Object {
    Object { id: 0, ptr, what: format!("thing {ptr:#x}"), va: AtomicU64::new(va), size, heap, offset, at: 1.0, thread: 7, by: [0x11].into() }
}

fn near(h: &History, va: u64) -> Vec<String> {
    h.near(va, 10.0, &mut |by| format!("{by:x?}"))
}

#[test]
fn a_tile_goes_where_the_regions_and_ranges_say() {
    let m = |heap, regions: &[(u32, u32, u32)], ranges: &[(i32, u32, u32)]| Mapping { queue: 1, res: 1, heap, heap_ptr: heap as usize, regions: regions.into(), ranges: ranges.into() };
    // tiles 10..14 and 30..32, of which: two mapped, one left alone, one unmapped, two on one tile
    let a = m(9, &[(0, 10, 4), (0, 30, 2)], &[(0, 100, 2), (2, 0, 1), (1, 0, 1), (4, 500, 2)]);
    let got: Vec<_> = [9, 10, 11, 12, 13, 14, 30, 31, 32].map(|t| a.target(t)).into();
    let t = |n| Some(Target::Tile(n));
    assert_eq!(got, [None, t(100), t(101), None, Some(Target::Unmapped), None, t(500), t(500), None]);
    // the whole resource, no heap
    assert_eq!(m(0, &[(0, 0, u32::MAX)], &[(0, 0, u32::MAX)]).target(77), Some(Target::Unmapped));
}

#[test]
fn an_address_names_what_is_there_and_what_was() {
    let mut h = History::default();
    let old = h.made(object(0xa0, 0x10_0000, 0x2_0000, 0, 0));
    h.gone(old, 4.0, 8, &[0x22]);
    // another object at the freed one's pointer, elsewhere: the late end of the first must not
    // take it away
    let new = h.made(object(0xa0, 0x90_0000, 0x1_0000, 0, 0));
    h.gone(old, 5.0, 8, &[]);
    assert_eq!(h.by_ptr.get(&0xa0), Some(&new));
    let lines = near(&h, 0x10_0010);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("was there: #1 thing 0xa0 at GPU 0x100000..0x120000, gone for 6.000 s, byte 0x10 of it; made by [11]; released on thread 8 by [22]"), "{lines:?}");
    assert!(near(&h, 0x90_ffff)[0].starts_with("there now: #2"));
    assert!(near(&h, 0x91_0000)[0].starts_with("nothing known there; before it: #2"));
    assert!(near(&h, 0x8f_ffff)[0].contains("after it: #2 thing 0xa0 at GPU 0x900000..0x910000 (begins 0x1 bytes after)"));
}

#[test]
fn a_tile_mapped_to_a_heap_that_is_gone_is_said() {
    let mut h = History::default();
    let buffer = h.made(object(0xb0, 0x100_0000, 64 * TILE, 0, 0));
    let heap = h.made(object(0xc0, 0, 16 * TILE, 0, 0));
    h.add(2.0, 7, What::Mapped(Arc::new(Mapping { queue: 5, res: buffer, heap, heap_ptr: 0xc0, regions: [(0, 8, 4)].into(), ranges: [(0, 2, 4)].into() })));
    h.add(3.0, 7, What::Mapped(Arc::new(Mapping { queue: 5, res: buffer, heap: 0, heap_ptr: 0, regions: [(0, 20, 1)].into(), ranges: [(1, 0, 1)].into() })));
    // a heap made where nothing is followed is a heap all the same
    h.add(3.0, 7, What::Mapped(Arc::new(Mapping { queue: 5, res: buffer, heap: 0, heap_ptr: 0xf0, regions: [(0, 30, 1)].into(), ranges: [(0, 6, 1)].into() })));
    h.gone(heap, 6.0, 7, &[]);
    let lines = near(&h, 0x100_0000 + 9 * TILE);
    assert_eq!(lines[1..], ["tile 9 of #1: tile 3 of heap #2 (which is gone), 8.000 s ago on queue 0x5, thread 7"], "{lines:?}");
    assert!(near(&h, 0x100_0000 + 20 * TILE)[1].starts_with("tile 20 of #1: unmapped"));
    assert!(near(&h, 0x100_0000 + 30 * TILE)[1].starts_with("tile 30 of #1: tile 6 of a heap not in the list (at 0xf0)"));
}

#[test]
fn a_placed_buffer_gives_its_heap_an_address() {
    let mut h = History::default();
    let heap = h.made(object(0xc0, 0, 0x10_0000, 0, 0));
    h.made(object(0xd0, 0x730_0000, 0x1000, heap, 0x30_000));
    assert!(near(&h, 0x72f_0000)[0].starts_with("there now: #1 thing 0xc0 at GPU 0x72d0000..0x73d0000"), "{:?}", near(&h, 0x72f_0000));
}

/// Code is named without the loader (whose lock a thread in the driver can have).
#[test]
fn code_is_named_by_the_file_mapped_there() {
    let f = windows_sys::Win32::System::Threading::GetCurrentProcessId as *const () as usize;
    for a in [code_is_named_by_the_file_mapped_there as *const () as usize, f] {
        assert_eq!(code_name(a).to_lowercase(), crate::modules::describe_address(a).to_lowercase());
    }
    let heap = Box::new(1u8);
    let a = &*heap as *const u8 as usize;
    assert_eq!(code_name(a), format!("{a:#x}"));
}

#[test]
fn the_list_is_bounded() {
    let mut h = History::default();
    for i in 0..EVENTS + 10 {
        h.submit(1, &[i], i as f64, 7);
    }
    assert_eq!(h.events.len(), EVENTS);
    assert_eq!(h.events[0].at, 10.0);
    // a few large mappings push out as much as they weigh
    let regions: Box<[(u32, u32, u32)]> = vec![(0, 0, 1); PARTS / 4].into();
    for _ in 0..8 {
        h.add(0.0, 7, What::Mapped(Arc::new(Mapping { queue: 1, res: 1, heap: 0, heap_ptr: 0, regions: regions.clone(), ranges: [].into() })));
    }
    assert_eq!((h.parts, h.events.len()), (PARTS, 4));
}

#[test]
fn an_evicted_heap_and_copied_mappings_are_said() {
    let mut h = History::default();
    let heap = h.made(object(0xc0, 0, 0x10_0000, 0, 0));
    let buffer = h.made(object(0xd0, 0x730_0000, 0x1000, heap, 0));
    h.add(2.0, 7, What::Resident(false, [heap].into()));
    h.add(3.0, 7, What::Copied(5, buffer, 99, 1));
    let said = |h: &History, what: &str| near(h, 0x730_0010).iter().any(|l| l.contains(what));
    assert!(said(&h, "#2 or its heap was evicted 8.000 s ago on thread 7") && said(&h, "mappings of #2 were copied over 7.000 s ago"), "{:?}", near(&h, 0x730_0010));
    h.add(4.0, 7, What::Resident(true, [heap].into()));
    assert!(!said(&h, "evicted"));
}

/// What ends the process waits for a report that is to come, and first for one answer of the device
/// to a question asked after it.
#[test]
fn an_end_waits_for_the_report() {
    let (ms, long) = (Duration::from_millis, Duration::from_secs(60));
    let took = |limit, pending: &dyn Fn(Instant) -> bool, age: &dyn Fn(Instant) -> Option<u64>| {
        let start = Instant::now();
        wait_until_settled(start, limit, || pending(start), || age(start));
        start.elapsed()
    };
    let never = |_: Instant| false;
    assert!(took(long, &never, &|_| None) < ms(1000), "nobody asks the device: nothing to wait for");
    // the last answer came before the wait, and none after it
    assert!(took(ms(400), &never, &|start| Some(start.elapsed().as_millis() as u64 + 50)) >= ms(400));
    // answers come
    let t = took(long, &never, &|_| Some(0));
    assert!(t >= ms(200) && t < long, "{t:?}");
    // a report is to come for half a second
    let t = took(long, &|start| start.elapsed() < ms(500), &|_| Some(0));
    assert!(t >= ms(500) && t < long, "{t:?}");
    assert!(took(ms(300), &|_| true, &|_| Some(0)) >= ms(300), "not for ever");
}

#[test]
fn the_end_history_is_written_before_report_completion() {
    let over = AtomicBool::new(false);
    finish_report(&over, || assert!(!over.load(Ordering::Acquire)));
    assert!(over.load(Ordering::Acquire));
}

#[test]
fn the_first_device_removal_is_recorded_in_history() {
    const CHILD: &str = "UCL_TEST_GPU_HISTORY_FIRST_REMOVAL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::the_first_device_removal_is_recorded_in_history",
            CHILD,
            "GPU history first removal",
        );
    }

    let removed = 0x887a_0005_u32 as i32;
    let hung = 0x887a_0006_u32 as i32;
    note_result(windows_sys::Win32::Foundation::E_OUTOFMEMORY, "an allocation");
    hooks::note_fence_result(removed, "the first signal");
    hooks::note_fence_result(hung, "a later signal");
    note_result(hung, "a later wait");

    let first = LOST.get().unwrap();
    assert_eq!((first.hr, first.call), (removed, "the first signal"));
    let history = history();
    let failures: Vec<_> = history.events.iter().filter_map(|event| match event.what {
        What::Failed(call, code) => Some((call, code)),
        _ => None,
    }).collect();
    assert_eq!(failures, [("the first signal", removed), ("a later signal", hung)]);
}

#[test]
fn a_device_poll_includes_context_from_the_last_void_queue_call() {
    let mut history = History::default();
    let removed = 0x887a_0005_u32 as i32;
    assert!(history.removal(removed, DEVICE_QUERY).recent_queue_call.is_none());
    history.submit(1, &[10], 2.0, 3);
    history.add(4.0, 5, What::Copied(6, 0, 0, 1));
    history.add(6.0, 7, What::Fence(0, true, 8, 9));

    let description = history.removal(removed, DEVICE_QUERY).description();
    assert!(description.starts_with("GetDeviceRemovedReason says the device is gone"), "{description}");
    assert!(description.contains("last recorded queue call was CopyTileMappings on queue 0x6 at 4.000 s (thread 5)"), "{description}");
    let direct = history.removal(removed, "Signal").description();
    assert_eq!(direct, "Signal says the device is gone (0x887a0005)");
}

#[test]
fn signals_are_recorded_while_a_fence_sample_is_parked() {
    use std::{ffi::c_void, sync::mpsc};
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

    const CHILD: &str = "UCL_TEST_GPU_HISTORY_FENCE_SAMPLE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::signals_are_recorded_while_a_fence_sample_is_parked",
            CHILD,
            "GPU history fence sampling",
        );
    }

    // This object outlives both workers. Only AddRef and Release are needed because the completion
    // read is injected while the test parks the sampler.
    unsafe extern "system" fn keep_alive(_: *mut c_void) -> u32 { 1 }
    let vtable = Box::leak(Box::new([0usize, keep_alive as usize, keep_alive as usize]));
    let object = Box::into_raw(Box::new(vtable.as_ptr()));
    let fence = unsafe { ID3D12Fence::from_raw(object.cast()) };
    let raw = fence.as_raw() as usize;
    fences::note_signal(1, fence.as_raw(), 3, 0.0);

    let (parked_tx, parked_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let sample = std::thread::spawn(move || fences::sample_with(1.0, |_| {
        let _ = parked_tx.send(());
        let _ = resume_rx.recv_timeout(Duration::from_secs(8));
        3
    }));
    let parked = parked_rx.recv_timeout(Duration::from_secs(2));
    let (signal_tx, signal_rx) = mpsc::channel();
    let signal = std::thread::spawn(move || {
        fences::note_signal(2, raw as *mut c_void, 5, 2.0);
        let _ = signal_tx.send(());
    });
    let recorded = signal_rx.recv_timeout(Duration::from_secs(2));
    let _ = resume_tx.send(());
    sample.join().unwrap();
    signal.join().unwrap();

    assert!(parked.is_ok(), "expected a fence query to start");
    assert!(recorded.is_ok(), "recording a signal waited for the parked fence query");
    let report = fences::text();
    assert!(report.contains(&format!("fence {raw:#x}: reached 3")), "{report}");
    assert!(report.contains("signalled to 5 at 2.000 s on queue 0x2"), "{report}");

    fences::note_signal(3, fence.as_raw(), 4, 3.0);
    let rewound = fences::text();
    assert!(rewound.contains("signalled to 4 at 3.000 s on queue 0x3"), "{rewound}");
    fences::sample_with(4.0, |_| 4);
    assert!(!fences::text().contains(&format!("fence {raw:#x}:")));
}

#[test]
fn fence_history_samples_the_native_value_without_the_title_wrapper() {
    use std::{ffi::c_void, mem::{offset_of, size_of}};
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Fence_Vtbl};

    const CHILD: &str = "UCL_TEST_GPU_HISTORY_NATIVE_FENCE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::fence_history_samples_the_native_value_without_the_title_wrapper",
            CHILD,
            "GPU history native fence value",
        );
    }

    #[repr(C)]
    struct MockFence {
        vtable: *const usize,
        completed: AtomicU64,
        wrapper_calls: AtomicU64,
    }
    unsafe extern "system" fn keep_alive(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn native(this: *mut c_void) -> u64 {
        (*this.cast::<MockFence>()).completed.load(Ordering::Relaxed)
    }
    unsafe extern "system" fn wrapped(this: *mut c_void) -> u64 {
        (*this.cast::<MockFence>()).wrapper_calls.fetch_add(1, Ordering::Relaxed);
        0
    }

    const SLOT: usize = offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / size_of::<usize>();
    // The test runs alone in the child and the table retains each fence for the process lifetime.
    let original = Box::leak(Box::new([0usize; SLOT + 1]));
    original[SLOT] = native as usize;
    let extended = Box::leak(Box::new([0usize; SLOT + 2]));
    extended[0] = original.as_ptr() as usize;
    extended[2] = keep_alive as usize;
    extended[3] = keep_alive as usize;
    extended[SLOT + 1] = wrapped as usize;
    let vtable = unsafe { extended.as_ptr().add(1) };
    super::super::real::register_test_ext_vtable(vtable as usize);
    let object = Box::leak(Box::new(MockFence { vtable, completed: AtomicU64::new(3), wrapper_calls: AtomicU64::new(0) }));
    let fence = unsafe { ID3D12Fence::from_raw(std::ptr::from_mut(&mut *object).cast()) };
    fences::note_signal(1, fence.as_raw(), 5, 0.0);

    fences::sample(1.0);
    let expected = format!("fence {:#x}: reached 3 (since 1.000 s)", fence.as_raw() as usize);
    let report = fences::text();
    assert!(report.contains(&expected), "{report}");
    object.completed.store(u64::MAX, Ordering::Relaxed);
    fences::sample(2.0);
    let report = fences::text();
    assert!(report.contains(&expected), "{report}");
    assert_eq!(object.wrapper_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn a_full_fence_table_evicts_its_oldest_completed_fence() {
    use std::ffi::c_void;

    const CHILD: &str = "UCL_TEST_GPU_HISTORY_FENCE_EVICTION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::a_full_fence_table_evicts_its_oldest_completed_fence",
            CHILD,
            "GPU history fence eviction",
        );
    }

    static RELEASED: AtomicU64 = AtomicU64::new(0);
    static RELEASED_UNLOCKED: AtomicBool = AtomicBool::new(false);
    unsafe extern "system" fn add_ref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        RELEASED.store(this as u64, Ordering::Relaxed);
        RELEASED_UNLOCKED.store(!fences::text().contains("the table was busy"), Ordering::Relaxed);
        1
    }

    // The test child owns the mock objects for as long as the diagnostic table can see them.
    let vtable = Box::leak(Box::new([0usize, add_ref as usize, release as usize]));
    let make_fence = || Box::into_raw(Box::new(vtable.as_ptr())).cast::<c_void>();
    let oldest = make_fence();
    fences::note_signal(1, oldest, 1, 0.0);
    for i in 1..fences::MOST {
        fences::note_signal(1, make_fence(), 1, i as f64);
    }
    let now = fences::MOST as f64;
    fences::sample_with(now, |_| 1);
    let incoming = make_fence();
    fences::note_signal(2, incoming, 5, now + 1.0);

    let report = fences::text();
    assert!(report.contains(&format!("fence {:#x}: reached 0", incoming as usize)), "{report}");
    assert_eq!(RELEASED.load(Ordering::Relaxed), oldest as u64);
    assert!(RELEASED_UNLOCKED.load(Ordering::Relaxed));
}

#[test]
fn the_fence_report_retries_a_busy_table() {
    use std::sync::mpsc;

    const CHILD: &str = "UCL_TEST_GPU_HISTORY_FENCE_REPORT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::the_fence_report_retries_a_busy_table",
            CHILD,
            "GPU history fence report retry",
        );
    }

    let (ready_tx, ready_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let mut holder = Some(std::thread::spawn(move || fences::with_table_locked(|| {
        let _ = ready_tx.send(());
        let _ = resume_rx.recv_timeout(Duration::from_secs(8));
    })));
    let ready = ready_rx.recv_timeout(Duration::from_secs(2));
    let mut retried = false;
    let report = fences::text_with_retry(Duration::from_secs(2), || {
        retried = true;
        let _ = resume_tx.send(());
        if let Some(holder) = holder.take() {
            holder.join().unwrap();
        }
    });
    if let Some(holder) = holder {
        let _ = resume_tx.send(());
        holder.join().unwrap();
    }
    assert!(ready.is_ok());
    assert!(retried);
    assert_eq!(report, "\nfences: none followed\n");
}

#[test]
fn shutdown_signals_bypass_locked_diagnostics() {
    use std::{ffi::c_void, sync::mpsc};

    const CHILD: &str = "UCL_TEST_GPU_HISTORY_SHUTDOWN_SIGNALS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::shutdown_signals_bypass_locked_diagnostics",
            CHILD,
            "GPU history shutdown signals",
        );
    }

    std::env::set_var("UCL_DRED", "1");
    begin_end();
    unsafe extern "system" fn keep_alive(_: *mut c_void) -> u32 { 1 }
    let vtable = Box::leak(Box::new([0usize, keep_alive as usize, keep_alive as usize]));
    let fence = Box::into_raw(Box::new(vtable.as_ptr())) as usize;
    let (ready_tx, ready_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || fences::with_table_locked(|| {
        let _history = history();
        let _ = ready_tx.send(());
        let _ = resume_rx.recv_timeout(Duration::from_secs(8));
    }));
    let ready = ready_rx.recv_timeout(Duration::from_secs(2));
    let (result_tx, result_rx) = mpsc::channel();
    let signalling = std::thread::spawn(move || {
        let result = unsafe { hooks::signal_from_queue_and_cpu_for_test(fence as *mut c_void) };
        let _ = result_tx.send(result);
    });
    let result = result_rx.recv_timeout(Duration::from_secs(2));
    let _ = resume_tx.send(());
    holder.join().unwrap();
    signalling.join().unwrap();
    assert!(ready.is_ok());
    assert_eq!(result, Ok((41, 42)), "shutdown waited for a diagnostic lock");
    assert!(history().events.is_empty());
}

#[test]
fn a_late_poll_pauses_fence_sampling_and_removal_stops_it() {
    const CHILD: &str = "UCL_TEST_GPU_HISTORY_FENCE_SAMPLER_HEALTH_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::gpu_history::tests::a_late_poll_pauses_fence_sampling_and_removal_stops_it",
            CHILD,
            "GPU history fence sampling health gate",
        );
    }

    let mut samples = 0;
    assert!(sample_while_healthy(false, || samples += 1));
    assert!(sample_while_healthy(true, || samples += 1));
    assert!(sample_while_healthy(false, || samples += 1));
    note_result(0x887a_0005_u32 as i32, DEVICE_QUERY);
    assert!(!sample_while_healthy(false, || samples += 1));
    assert_eq!(samples, 2);
}

/// With breadcrumbs the runtime makes a buffer for each list, from inside the list's creation, and
/// one that is still being made must not be asked anything (in a process of its own).
#[test]
fn a_lists_breadcrumb_buffer_is_left_alone() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    use crate::gpu::recomp::runner::{child_skip, run_child_test};
    const CHILD: &str = "UCL_TEST_GPU_HISTORY_LISTS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return run_child_test("hle::d3d12x::gpu_history::tests::a_lists_breadcrumb_buffer_is_left_alone", CHILD, "GPU history child with breadcrumbs failed");
    }
    std::env::set_var("UCL_DRED", "1");
    if super::super::real::init().is_err() {
        child_skip("no D3D12 device");
    }
    unsafe {
        let raw = super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        for _ in 0..4 {
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            super::super::real::drain_gpu();
            alloc.Reset().unwrap();
            list.Reset(&alloc, None).unwrap();
            list.Close().unwrap();
        }
    }
    let submits = history().events.iter().filter(|e| matches!(e.what, What::Submit(..))).count();
    assert!(submits >= 4, "{submits}");
}

/// On the PC's device: what UCL and a title make, map, submit and let go of is in the list.
/// (In a process of its own: the switch is read once, and the vtables are the process's.)
#[test]
fn the_devices_objects_are_followed() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;
    use crate::gpu::recomp::runner::{child_skip, run_child_test};
    const CHILD: &str = "UCL_TEST_GPU_HISTORY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return run_child_test("hle::d3d12x::gpu_history::tests::the_devices_objects_are_followed", CHILD, "GPU history child failed");
    }
    std::env::set_var("UCL_DRED", "pagefault");
    if super::super::real::init().is_err() {
        child_skip("no D3D12 device");
    }
    unsafe {
        // the memory windows are made with the device, before anyone has seen it
        for &va in super::super::real::uma_window_vas().iter().filter(|&&va| va != 0) {
            assert!(super::near(va)[0].starts_with("there now: #"), "{:?}", super::near(va));
        }
        let raw = super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw).unwrap();
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = |size| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: size, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let of = |p: usize| number(p).and_then(|id| history().live.get(&id).cloned()).expect("in the list");
        let here = |by: &[usize]| by.first().is_some_and(|&a| super::super::real::module_of(a) == super::super::real::module_of(the_devices_objects_are_followed as usize));

        let mut buffer: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc(0x3_0000), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer).unwrap();
        let buffer = buffer.unwrap();
        let va = buffer.GetGPUVirtualAddress();
        let o = of(buffer.as_raw() as usize);
        assert_eq!((o.va.load(Ordering::Relaxed), o.size), (va, 0x3_0000));
        assert!(here(&o.by), "{:x?}", o.by);
        assert!(super::near(va + 0x2_0000)[0].contains("there now: "));
        drop(buffer);
        assert!(super::near(va + 0x2_0000).iter().any(|l| l.starts_with(&format!("was there: #{}", o.id))), "{:?}", super::near(va));
        let ends = history().events.iter().filter(|e| matches!(&e.what, What::Gone(g, by) if g.id == o.id && here(by))).count();
        assert_eq!(ends, 1);

        // made past UCL's own hooks, as UCL does for some of its objects
        let own = super::super::real::native_create_committed_resource(dev, &desc(0x1_0000), 0).unwrap();
        assert_eq!(of(own.as_raw() as usize).size, 0x1_0000);

        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: 4 * TILE, Properties: props, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS }, &mut heap).unwrap();
        let heap = heap.unwrap();
        let heap_id = of(heap.as_raw() as usize).id;
        let mut placed: Option<ID3D12Resource> = None;
        dev.CreatePlacedResource(&heap, TILE, &desc(0x1000), D3D12_RESOURCE_STATE_COMMON, None, &mut placed).unwrap();
        let placed = of(placed.unwrap().as_raw() as usize);
        assert_eq!((placed.heap, placed.offset), (heap_id, TILE));

        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let mut tiled: Option<ID3D12Resource> = None;
        if dev.CreateReservedResource(&desc(16 * TILE), D3D12_RESOURCE_STATE_COMMON, None, &mut tiled).is_err() {
            child_skip("no reserved resources");
        }
        let tiled = tiled.unwrap();
        let coord = D3D12_TILED_RESOURCE_COORDINATE { X: 5, ..Default::default() };
        let size = D3D12_TILE_REGION_SIZE { NumTiles: 2, ..Default::default() };
        queue.UpdateTileMappings(&tiled, 1, Some(&coord), Some(&size), &heap, 1, None, Some(&1), Some(&2), D3D12_TILE_MAPPING_FLAG_NONE);
        let lines = super::near(tiled.GetGPUVirtualAddress() + 6 * TILE);
        assert!(lines.iter().any(|l| l.starts_with(&format!("tile 6 of #{}: tile 2 of heap #{heap_id}, ", of(tiled.as_raw() as usize).id))), "{lines:?}");

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 7).unwrap();
        queue.Wait(&fence, 7).unwrap();
        // CPU and queue signals use separate fences, so the queue cannot rewind the CPU's value.
        let cpu_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        cpu_fence.Signal(9).unwrap();
        // a Signal behind a Wait that is not met yet: the fence is shown behind its signal
        // (bypass deferred_queue on this thread so the unmet Wait + Signal reach the native D3D12 hook)
        let (gate, after): (ID3D12Fence, ID3D12Fence) = (dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(), dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap());
        let behind = {
            let _defer_off = super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
            queue.Wait(&gate, 1).unwrap();
            queue.Signal(&after, 5).unwrap();
            fences::sample(crate::log::uptime());
            let text = fences::text();
            gate.Signal(1).unwrap();
            text
        };
        let (a, q) = (fences::raw(&after) as usize, queue.as_raw() as usize);
        assert!(behind.contains(&format!("fence {a:#x}: reached 0 (since ")) && behind.contains(&format!("signalled to 5 at ")) && behind.contains(&format!("on queue {q:#x}")), "{behind}");
        assert!(!behind.contains(&format!("fence {:#x}:", fences::raw(&cpu_fence) as usize)), "{behind}");
        super::super::real::drain_gpu();
        let (events, live): (Vec<_>, Vec<_>) = {
            let h = history();
            (h.events.iter().cloned().collect(), h.live.values().cloned().collect())
        };
        let all = text("a test", 0.0, &events, &live, &mut describer());
        assert!(all.contains("native submit 1 on queue ") && all.contains(&format!("made #{heap_id} heap 0x40000 B")), "{all}");
        let (f, q) = (fence.as_raw() as usize, queue.as_raw() as usize);
        assert!(all.contains(&format!("signal fence {f:#x} to 7 on queue {q:#x}")) && all.contains(&format!("wait for fence {f:#x} to reach 7 on queue {q:#x}")), "{all}");
        assert!(all.contains(&format!("signal fence {:#x} to 9 on the CPU", cpu_fence.as_raw() as usize)), "{all}");

        // a call that fails for another reason is no sign of a removal; one that gives its code is
        assert!(!report_pending());
        note_result(windows_sys::Win32::Foundation::E_OUTOFMEMORY, "a call");
        assert!(!report_pending());
        note_result(0x887a_0005_u32 as i32, "a call");
        assert!(report_pending());
    }
}

#[test]
fn let_go_then_gone_reads_as_gone_after_let_go() {
    let mut h = History::default();
    let id = h.made(object(0xa0, 0x10_0000, 0x4_0000, 0, 0));
    assert_eq!(h.fate(id), Fate::Live { va: 0x10_0000, size: 0x4_0000 });
    h.let_go(id, 3.5, 9, "vram drain", [0x33].into());
    assert_eq!(h.fate(id), Fate::LetGo { at: 3.5, path: "vram drain" });
    let events: Vec<_> = h.events.iter().cloned().collect();
    let live: Vec<_> = h.live.values().cloned().collect();
    let dump = text("test", 4.0, &events, &live, &mut |by| format!("{by:x?}"));
    assert!(dump.contains("let go #1 by vram drain | [33]"), "{dump}");
    h.gone(id, 5.25, 10, &[0x44]);
    assert_eq!(h.fate(id), Fate::Gone { at: 5.25, after_let_go: GoneLetGo::By { at: 3.5, path: "vram drain" } });
}

#[test]
fn fate_of_a_dropped_event_is_not_kept() {
    let mut h = History::default();
    let old = h.made(object(0xb0, 0x20_0000, 0x4_0000, 0, 0));
    h.gone(old, 2.0, 7, &[0x22]);
    // A newer object reuses the same pointer at t=5.0: fate_by_ptr at t=1.5 must still find `old`.
    let mut newer_obj = object(0xb0, 0x80_0000, 0x1_0000, 0, 0);
    newer_obj.at = 5.0;
    let newer = h.made(newer_obj);
    assert_eq!(h.fate_by_ptr(0xb0, 1.5), (old, Fate::Gone { at: 2.0, after_let_go: GoneLetGo::None }));
    assert_eq!(h.fate_by_ptr(0xb0, 6.0), (newer, Fate::Live { va: 0x80_0000, size: 0x1_0000 }));
    // Push more than EVENTS entries so `old`'s Gone event scrolls out of the ring.
    for i in 0..EVENTS + 16 {
        h.submit(1, &[i], 10.0 + i as f64, 7);
    }
    assert_eq!(h.fate(old), Fate::NotKept, "evicted Gone event must never read as Live");
    assert_eq!(h.fate(0), Fate::NotKept);
}

#[test]
fn gone_without_made_in_ring_reports_let_go_unknown() {
    let mut h = History::default();
    let aged = h.made(object(0xc0, 0x30_0000, 0x4_0000, 0, 0));
    let aged_with_lg = h.made(object(0xc1, 0x34_0000, 0x4_0000, 0, 0));
    // Scroll both `Made` events out of the ring while both objects remain live.
    for i in 0..EVENTS + 4 {
        h.submit(1, &[i], 1.0 + i as f64, 7);
    }
    h.gone(aged, 500_000.0, 7, &[0x55]);
    assert_eq!(
        h.fate(aged),
        Fate::Gone { at: 500_000.0, after_let_go: GoneLetGo::UnknownOlderThanRing },
        "without Made or LetGo in the ring, an earlier LetGo may have scrolled out",
    );
    // If a LetGo IS still in the ring even after Made scrolled out, report it.
    h.let_go(aged_with_lg, 500_001.0, 7, "VRAM drain", [0x66].into());
    h.gone(aged_with_lg, 500_002.0, 7, &[0x77]);
    assert_eq!(
        h.fate(aged_with_lg),
        Fate::Gone { at: 500_002.0, after_let_go: GoneLetGo::By { at: 500_001.0, path: "VRAM drain" } },
    );
    // When Made and Gone are both in the ring with no LetGo, report None.
    let fresh = h.made(object(0xc2, 0x38_0000, 0x4_0000, 0, 0));
    h.gone(fresh, 500_003.0, 7, &[0x88]);
    assert_eq!(h.fate(fresh), Fate::Gone { at: 500_003.0, after_let_go: GoneLetGo::None });
}

#[test]
fn event_size_stays_within_56_bytes() {
    assert!(std::mem::size_of::<Event>() <= 56, "Event grew to {} B", std::mem::size_of::<Event>());
}

#[test]
fn submit_text_includes_serials_when_present() {
    let mut h = History::default();
    h.submit(0x10, &[0x100, 0x200], 1.0, 1);
    h.submit_with_serials(0x10, &[0x100, 0x200], &[42, 0], 2.0, 1);
    let events: Vec<Event> = h.events.iter().cloned().collect();
    let s = text("test", 3.0, &events, &[], &mut |_| String::new());
    assert!(s.contains("native submit 1 on queue 0x10: lists [100, 200]"), "{s}");
    assert!(s.contains("native submit 2 on queue 0x10: lists [0x100 (#42), 0x200]"), "{s}");
}

#[test]
fn memory_samples_are_lines_of_the_history() {
    let mut h = History::default();
    let m = super::super::memory_trace::Sample { available: 28, commit: 30_514, commit_limit: 40_000, private: 9_000, working_set: 6_500 };
    h.add(138.412, 7, What::Memory(Arc::new(m)));
    let events: Vec<Event> = h.events.iter().cloned().collect();
    let s = text("test", 139.0, &events, &[], &mut |_| String::new());
    assert!(s.contains("[  138.412][    7] memory: RAM available 28 MB, system commit 30514 of 40000 MB, process private 9000 MB, working set 6500 MB\n"), "{s}");
}

#[test]
fn marker_progress_tracker_records_on_in_and_ei_changes_only() {
    use super::super::submit_markers::QueueProgressSample;
    let mut tr = MarkerProgressTracker::default();
    let q = 0x5565_50e0usize;

    // Before IN is seen: emit nothing.
    let e0 = tr.update(
        466.770,
        &[QueueProgressSample {
            queue: q,
            submit_seq: 24073,
            serial: 73746,
            in_seen: false,
            ei_stamped: 0,
            ei_total: 85,
            ei_seen_total: 85,
            ei_ambiguous: false,
        }],
    );
    assert!(e0.is_empty(), "{e0:?}");

    // IN seen at 466.825 with 0/85 stamps -> emit initial observation.
    let e1 = tr.update(
        466.825,
        &[QueueProgressSample {
            queue: q,
            submit_seq: 24073,
            serial: 73746,
            in_seen: true,
            ei_stamped: 0,
            ei_total: 85,
            ei_seen_total: 85,
            ei_ambiguous: false,
        }],
    );
    assert_eq!(e1.len(), 1);
    assert_eq!((e1[0].in_seen_at, e1[0].ei_stamped, e1[0].ei_at), (466.825, 0, 466.825));

    // Unchanged on next 50 ms tick -> emit nothing.
    let e2 = tr.update(
        466.875,
        &[QueueProgressSample {
            queue: q,
            submit_seq: 24073,
            serial: 73746,
            in_seen: true,
            ei_stamped: 0,
            ei_total: 85,
            ei_seen_total: 85,
            ei_ambiguous: false,
        }],
    );
    assert!(e2.is_empty());

    // EI stamps advance -> keep original in_seen_at, update ei_at.
    let e3 = tr.update(
        466.925,
        &[QueueProgressSample {
            queue: q,
            submit_seq: 24073,
            serial: 73746,
            in_seen: true,
            ei_stamped: 42,
            ei_total: 85,
            ei_seen_total: 85,
            ei_ambiguous: false,
        }],
    );
    assert_eq!(e3.len(), 1);
    assert_eq!((e3[0].in_seen_at, e3[0].ei_stamped, e3[0].ei_at), (466.825, 42, 466.925));

    // Next list starts on same queue (with truncated probe tail: 256 of 270) -> fresh in_seen_at.
    let e4 = tr.update(
        467.000,
        &[QueueProgressSample {
            queue: q,
            submit_seq: 24073,
            serial: 73747,
            in_seen: true,
            ei_stamped: 256,
            ei_total: 256,
            ei_seen_total: 270,
            ei_ambiguous: false,
        }],
    );
    assert_eq!(e4.len(), 1);
    assert_eq!((e4[0].serial, e4[0].in_seen_at, e4[0].ei_stamped), (73747, 467.000, 256));

    // Verify rendered gpu-history text includes the expected format and tail-dropped annotation.
    let mut h = History::default();
    for ev in e1.into_iter().chain(e3).chain(e4) {
        h.add(ev.ei_at, 7, What::MarkerProgress(Arc::new(ev)));
    }
    let events: Vec<Event> = h.events.iter().cloned().collect();
    let rendered = text("test", 468.0, &events, &[], &mut |_| String::new());
    assert!(
        rendered.contains(
            "queue 0x556550e0 submit #24073: serial #73746 IN seen at 466.825 s, EI stamps 0/85 at 466.825 s"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "queue 0x556550e0 submit #24073: serial #73746 IN seen at 466.825 s, EI stamps 42/85 at 466.925 s"
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(
            "queue 0x556550e0 submit #24073: serial #73747 IN seen at 467.000 s, EI stamps 256/256 at 467.000 s (256 of 270 EIs probed (tail dropped))"
        ),
        "{rendered}"
    );
}

#[test]
fn report_wait_respects_done_short_no_writer_cap_and_self_wait_guard() {
    let ms = Duration::from_millis;

    // Self-wait guard: watch thread or active report writer must abort wait immediately.
    assert!(!should_abort_self_wait(false, false));
    assert!(should_abort_self_wait(true, false));
    assert!(should_abort_self_wait(false, true));
    assert!(should_abort_self_wait(true, true));

    // Constant ordering: no-writer cap is strictly shorter than active-writer cap.
    assert!(REPORT_WAIT_NO_WRITER < REPORT_WAIT);
    assert_eq!(REPORT_WAIT_NO_WRITER, Duration::from_secs(120));

    // When `done()` becomes true, waiters exit promptly even if `poll_age` never resets (because
    // `ucl-gpu-watch` terminated/crashed and never updated BEAT again) and `pending()` stays true.
    let start = Instant::now();
    wait_until_settled_bounded(
        start,
        Duration::from_secs(2),
        Duration::from_secs(2),
        || start.elapsed() >= ms(60),
        || true,
        || true,
        || Some(start.elapsed().as_millis() as u64 + 500),
    );
    let elapsed = start.elapsed();
    assert!(elapsed >= ms(50) && elapsed < ms(500), "done() must unblock stuck poll_age: {elapsed:?}");

    // When `poll_age` never resets and NO writer is active, stop at `no_writer_limit`, not `writer_limit`.
    let start = Instant::now();
    wait_until_settled_bounded(
        start,
        ms(120),
        Duration::from_secs(2),
        || false,
        || true,
        || false,
        || Some(start.elapsed().as_millis() as u64 + 500),
    );
    let elapsed = start.elapsed();
    assert!(
        elapsed >= ms(120) && elapsed < ms(1000),
        "stuck poll_age without active writer must cap at no_writer_limit: {elapsed:?}"
    );

    // When a report writer IS active, wait past `no_writer_limit` until `done()` or `writer_limit`.
    let start = Instant::now();
    wait_until_settled_bounded(
        start,
        ms(60),
        ms(260),
        || start.elapsed() >= ms(160),
        || true,
        || true,
        || Some(start.elapsed().as_millis() as u64 + 500),
    );
    let elapsed = start.elapsed();
    assert!(
        elapsed >= ms(150) && elapsed < ms(500),
        "active writer must use writer_limit rather than no_writer_limit: {elapsed:?}"
    );
}
