#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn the_dsp_connects_and_takes_commands() {
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(0, 0, 0, 0x80, 1, &mut h), S_OK);
        assert!(!h.is_null());
        assert_eq!(XDspActivate(h, 0, 0, 0), S_OK);
        assert_eq!(XDspSubmitCommand(h, 1, 2, 3), S_OK);
        assert_eq!(XDspDeactivate(h, 0, 0, 0), S_OK);
        assert_eq!(XDspDisconnect(h), S_OK);
        assert_eq!(XDspSubmitCommand(std::ptr::null_mut(), 0, 0, 0), E_INVALIDARG);
    }
}

#[test]
fn apu_memory_maps_both_ways() {
    unsafe {
        let (mut va, mut apu) = (std::ptr::null_mut(), 0u32);
        assert_eq!(ApuAlloc(&mut va, &mut apu, 0x3000, 0x2_0000, 0), S_OK);
        assert_eq!(va as usize % 0x2_0000, 0, "alignment above 64 KiB");
        assert_eq!(ApuMapApuAddress(apu + 0x10) as usize, va as usize + 0x10);
        let mut again = 0u32;
        assert_eq!(ApuMapVirtualAddress(&mut again, (va as usize + 0x20) as *mut c_void, 4), S_OK);
        assert_eq!(again, apu + 0x20);
        assert_eq!(ApuFree(va), S_OK);
        assert!(ApuMapApuAddress(apu).is_null());
    }
}

#[test]
fn era_maps_decoder_addresses_without_overwriting_the_buffer() {
    unsafe {
        let (mut va, mut apu) = (std::ptr::null_mut(), 0u32);
        assert_eq!(ApuAlloc(&mut va, &mut apu, 4096, 2048, 1), S_OK);
        let sample = va.cast::<u32>().add(512);
        sample.write(0x1234_5678);
        assert_eq!(map_virtual_address_era(sample.cast()), apu + 2048);
        assert_eq!(sample.read(), 0x1234_5678);
        assert_eq!(map_virtual_address_era(std::ptr::null()), 0);
        assert_eq!(ApuFree(va), S_OK);
    }
}

#[test]
fn hal_vtable_keeps_xma_registers_private_to_each_connection() {
    use std::{mem::transmute, ptr};

    unsafe {
        let mut a = ptr::null_mut();
        let mut b = ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut a), S_OK);
        assert_eq!(AcpHalCreate(&mut b), S_OK);
        assert!(!a.is_null() && !b.is_null());
        let (a, b) = (a.cast::<Hal>(), b.cast::<Hal>());
        let vt = *a.cast::<*const usize>();
        let connect: unsafe extern "system" fn(*mut Hal, u32, u32) -> HRESULT = transmute(*vt);
        let disconnect: unsafe extern "system" fn(*mut Hal) -> HRESULT = transmute(*vt.add(1));
        let submit: unsafe extern "system" fn(*mut Hal, u32, u64, u32, *const c_void, u32) -> HRESULT =
            transmute(*vt.add(2));
        let pop: unsafe extern "system" fn(*mut Hal, *mut Message) -> bool = transmute(*vt.add(3));
        let count: unsafe extern "system" fn(*mut Hal) -> u32 = transmute(*vt.add(4));
        let release: unsafe extern "system" fn(*mut Hal) = transmute(*vt.add(5));
        let registers: unsafe extern "system" fn(*mut Hal, *mut *mut u32) -> HRESULT = transmute(*vt.add(10));

        let mut sentinel = 0u32;
        let mut base = ptr::addr_of_mut!(sentinel);
        assert_eq!(registers(a, &mut base), E_UNEXPECTED);
        assert!(base.is_null());
        assert_eq!(registers(ptr::null_mut(), &mut base), E_INVALIDARG);
        assert_eq!(connect(a, 16, 16), S_OK);
        assert_eq!(registers(a, ptr::null_mut()), E_INVALIDARG);
        assert_eq!(registers(a, &mut base), S_OK);
        assert!(!base.is_null());
        assert_eq!(base as usize % 4096, 0);
        assert_eq!(base.add(0x18 / 4).read_volatile(), 0);
        base.add(0x20 / 4).write_volatile(0x1234);
        base.add(0x2a4 / 4).write_volatile(1 << 31);
        let mut again = ptr::null_mut();
        assert_eq!(registers(a, &mut again), S_OK);
        assert_eq!(again, base);
        assert_eq!(again.add(0x20 / 4).read_volatile(), 0x1234);
        assert_eq!(again.add(0x2a4 / 4).read_volatile(), 1 << 31);

        assert_eq!(connect(b, 16, 16), S_OK);
        let mut other = ptr::null_mut();
        assert_eq!(registers(b, &mut other), S_OK);
        assert!(!other.is_null() && other != base);
        assert_eq!(other.add(0x20 / 4).read_volatile(), 0);
        assert_eq!(disconnect(b), S_OK);
        release(b);

        assert_eq!(submit(a, 7, 42, 0, ptr::null(), 0), S_OK);
        assert_eq!(disconnect(a), S_OK);
        assert_eq!(count(a), 2);
        let mut msg = Message::default();
        assert!(pop(a, &mut msg));
        assert_eq!((msg.kind, msg.id), (MSG_COMMAND_DONE, 42));
        assert!(pop(a, &mut msg));
        assert_eq!(msg.kind, MSG_DISCONNECTED);
        release(a);
    }
}

#[test]
fn channel_acknowledges_and_ticks() {
    let t0 = Instant::now();
    let mut c = Channel::default();
    assert!(!c.submit(7), "not connected yet");
    c.connect(t0);
    assert!(c.submit(7));
    assert!(c.submit(0), "id 0: no message");
    assert_eq!(c.count(t0), 1);
    assert_eq!(c.pop(t0), Some(Message { kind: MSG_COMMAND_DONE, id: 7, ..Default::default() }));
    assert_eq!(c.pop(t0), None, "no frame due yet");
    let later = t0 + FRAME * 3;
    assert_eq!(c.pop(later).map(|m| m.kind), Some(MSG_AUDIO_FRAME));
    c.disconnect();
    assert_eq!(c.pop(later).map(|m| m.kind), Some(MSG_DISCONNECTED));
}

#[test]
fn completed_shape_frames_release_the_batch_without_waiting_for_audio_playback() {
    let start = Instant::now();
    let mut channel = Channel::default();
    channel.connect(start);
    let done = start + FRAME / 2;
    for _ in 0..4 {
        assert!(channel.submit(0));
        channel.shape_frame_done(done);
    }
    assert_eq!(channel.count(done), 4);
    for _ in 0..4 {
        assert_eq!(channel.pop(done), Some(Message { kind: MSG_AUDIO_FRAME, ..Default::default() }));
    }
    assert_eq!(channel.pop(start + FRAME), None, "the old idle tick was superseded");
    assert_eq!(channel.pop(done + FRAME).unwrap().kind, MSG_AUDIO_FRAME);
    assert_eq!(channel.pop(done + FRAME), None);
}

#[test]
fn shape_control_commands_and_bad_graphs_do_not_signal_an_audio_frame() {
    let mut engine = shape::Engine::default();
    let args = [1u32, 0];
    assert!(!engine.submit(7, args.as_ptr().cast()));
    assert!(!engine.submit(1, args.as_ptr().cast()));
    assert!(!engine.submit(1, std::ptr::null()));
}

#[test]
fn reconnect_drops_messages_queued_for_the_old_channel() {
    let t0 = Instant::now();
    let mut c = Channel::default();
    c.connect(t0);
    c.disconnect(); // queues MSG_DISCONNECTED; the title never pops it
    c.connect(t0);
    assert_eq!(c.pop(t0), None, "the stale disconnect must not surface on the new channel");
    let later = t0 + FRAME * 3;
    assert_eq!(c.pop(later).map(|m| m.kind), Some(MSG_AUDIO_FRAME));
}

#[test]
fn decoder_returns_silence() {
    unsafe {
        let input = XApuConnectInput { process: 1, streams: 2, commands_per_stream: 4, data_bytes: 0, frames_per_output: 256, options: 0 };
        let mut out = XApuConnectOutput { data: std::ptr::null_mut(), ready: std::ptr::null_mut() };
        let mut h = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut out, &mut h), S_OK);
        let mut buf = vec![0xAAu8; 4096];
        let p = XApuProcess {
            id: XApuCommand { kind: XAPU_PROCESS, stream: 1, sequence: 1, options: 0, context: std::ptr::null_mut() },
            ramp: 0.0,
            pitch: 1.0,
            first_frame: 0,
            frames: 0,
            input_bytes: 0,
            input: std::ptr::null_mut(),
            output_bytes: buf.len() as u32,
            output: buf.as_mut_ptr() as *mut c_void,
        };
        let mut n = 0;
        assert_eq!(XApuEnqueueCommand(h, &p as *const _ as *const XApuCommand, &mut n), S_OK);
        assert_eq!(n, 1);
        assert_eq!(XApuGetResultCount(h, std::ptr::null_mut()), 1);
        let mut r: XApuResult = std::mem::zeroed();
        assert_eq!(XApuDequeueResult(h, &mut r), S_OK);
        let frames = r.frames;
        assert_eq!(frames, 256, "frames_per_output, stereo floats");
        assert!(buf[..256 * 8].iter().all(|&b| b == 0) && buf[256 * 8] == 0xAA);
        assert_eq!(XApuDequeueResult(h, &mut r), XAPU_NO_RESULTS);
        assert_eq!(XApuDisconnect(h), S_OK);
    }
}

#[test]
fn apu_address_prevents_overflow_overlap_and_rejects_null_va() {
    // u32::MAX cannot fit within [APU_BASE, 4 GiB) without wrapping.
    let mut apu = Apu { regions: Vec::new(), next: 0x1000_0000 };
    assert_eq!(apu.address(0x1_0000_0000, u32::MAX, false), None);

    // Near the 4 GiB boundary: a region that would cross u32::MAX wraps to APU_BASE without
    // overlapping an existing live region at APU_BASE.
    let first = apu.address(0x2_0000_0000, 0x2000, false).unwrap();
    assert_eq!(first, 0x1000_0000);
    apu.next = 0xFFFF_F000;
    let second = apu.address(0x3_0000_0000, 0x2000, false).unwrap();
    assert_eq!(second, 0x1000_2000, "wrapped range must skip past live region at APU_BASE");

    // Owned allocation must register its own entry even if an unowned mapping covers the VA.
    let owned = apu.address(0x2_0000_0000, 0x1000, true).unwrap();
    assert_ne!(owned, first);
    assert!(apu.regions.iter().any(|r| r.apu == owned && r.owned));

    unsafe {
        let mut out = 0xDEAD_BEEFu32;
        assert_eq!(ApuMapVirtualAddress(&mut out, std::ptr::null_mut(), 16), E_INVALIDARG);
        assert_eq!(out, 0xDEAD_BEEF);
    }
}

#[test]
fn shape_contexts_overflow_and_partial_failure_roll_back() {
    unsafe {
        // Overflow on counts[1] * CONTEXT_BYTES fails cleanly without allocating slot 0.
        let mut c = ShapeContexts {
            counts: [4, u32::MAX / CONTEXT_BYTES + 1, 0, 0, 0],
            reserved: 0,
            contexts: [0x1234 as *mut c_void; 5],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut c), E_OUTOFMEMORY);
        assert!(c.contexts.iter().all(|p| p.is_null()));

        // Partial failure after slot 0 allocated via real ApuAlloc rolls back slot 0.
        let mut first_apu = 0u32;
        let mut c2 = ShapeContexts {
            counts: [4, 4, 0, 0, 0],
            reserved: 0,
            contexts: [0x1234 as *mut c_void; 5],
        };
        let hr = allocate_shape_contexts_with(&mut c2, |idx, bytes| {
            if idx == 0 {
                let mut va = std::ptr::null_mut();
                let hr = ApuAlloc(&mut va, &mut first_apu, bytes, 256, 0);
                assert_eq!(hr, S_OK);
                Ok(va)
            } else {
                Err(E_OUTOFMEMORY)
            }
        });
        assert_eq!(hr, E_OUTOFMEMORY);
        assert!(c2.contexts.iter().all(|p| p.is_null()));
        assert!(ApuMapApuAddress(first_apu).is_null(), "slot 0 must be freed on rollback");

        // Success followed by a failed replacement preserves the live allocation;
        // a subsequent successful replacement frees the prior allocation cleanly.
        let mut c3 = ShapeContexts { counts: [2, 0, 0, 0, 0], reserved: 0, contexts: [std::ptr::null_mut(); 5] };
        assert_eq!(AcpHalAllocateShapeContexts(&mut c3), S_OK);
        let old_va = c3.contexts[0];
        assert!(!old_va.is_null());
        let mut old_apu = 0u32;
        assert_eq!(ApuMapVirtualAddress(&mut old_apu, old_va, 128), S_OK);

        let mut failed_replace = ShapeContexts { counts: [4, 0, 0, 0, 0], reserved: 0, contexts: [std::ptr::null_mut(); 5] };
        let generation = SHAPE.lock().unwrap().generation;
        assert_eq!(allocate_shape_contexts_with(&mut failed_replace, |_, _| Err(E_OUTOFMEMORY)), E_OUTOFMEMORY);
        assert_eq!(SHAPE.lock().unwrap().generation, generation, "failed replacement must preserve voices");
        assert_eq!(ApuMapApuAddress(old_apu), old_va, "failed replacement must preserve prior live allocation");

        let mut c4 = ShapeContexts { counts: [3, 0, 0, 0, 0], reserved: 0, contexts: [std::ptr::null_mut(); 5] };
        assert_eq!(AcpHalAllocateShapeContexts(&mut c4), S_OK);
        let next = SHAPE.lock().unwrap().generation;
        assert_ne!(next, generation);
        assert!(!c4.contexts[0].is_null());
        assert!(ApuMapApuAddress(old_apu).is_null(), "prior SHAPE context allocation must be freed on replace");
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert_ne!(SHAPE.lock().unwrap().generation, next);
    }
}

#[test]
fn xapu_connect_returns_oom_and_cleans_up_on_failure() {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
    unsafe {
        let input = XApuConnectInput { process: 1, streams: 2, commands_per_stream: 4, data_bytes: 0x1000, frames_per_output: 256, options: 8 };
        let sentinel = 0x1234 as *mut c_void;

        // Data allocation failure returns E_OUTOFMEMORY and clears output + handle.
        let mut out = XApuConnectOutput { data: sentinel, ready: sentinel };
        let mut h = sentinel;
        let hr = xapu_connect_with(&input, &mut out, &mut h, |_, _| None, || unreachable!());
        assert_eq!(hr, E_OUTOFMEMORY);
        assert!(h.is_null());
        assert!({ out.data }.is_null() && { out.ready }.is_null());

        // Event creation failure frees the allocated data buffer and returns E_OUTOFMEMORY.
        let mut out2 = XApuConnectOutput { data: sentinel, ready: sentinel };
        let mut h2 = sentinel;
        let mut allocated_ptr = 0usize;
        let mut event_attempted = false;
        let hr2 = xapu_connect_with(
            &input,
            &mut out2,
            &mut h2,
            |sz, al| {
                let p = alloc_aligned(sz, al);
                allocated_ptr = p.unwrap_or(0);
                p
            },
            || {
                event_attempted = true;
                0
            },
        );
        assert_eq!(hr2, E_OUTOFMEMORY);
        assert!(allocated_ptr != 0 && event_attempted);
        assert!(h2.is_null());
        assert!({ out2.data }.is_null() && { out2.ready }.is_null());
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(allocated_ptr as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        assert_eq!(mbi.State, MEM_FREE, "data buffer must be released when event creation fails");
    }
}

#[test]
fn xapu_process_registers_audio_mmcss_only_after_exclusive_streak() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    const FAKE_HANDLE: usize = 0x5A00;
    const STREAK: u32 = crate::hle::thread_priority::XAPU_MMCSS_EXCLUSIVE_STREAK;
    static SET_CALLS: AtomicUsize = AtomicUsize::new(0);
    static REVERT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_REVERT: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn fake_set(_task: *const u16, _idx: *mut u32) -> *mut c_void {
        SET_CALLS.fetch_add(1, Ordering::Relaxed);
        FAKE_HANDLE as *mut c_void
    }
    unsafe extern "system" fn fake_revert(handle: *mut c_void) -> i32 {
        LAST_REVERT.store(handle as usize, Ordering::Relaxed);
        REVERT_CALLS.fetch_add(1, Ordering::Relaxed);
        1
    }

    fn connect_input() -> XApuConnectInput {
        XApuConnectInput {
            process: 1,
            streams: 2,
            commands_per_stream: 4,
            data_bytes: 0,
            frames_per_output: 256,
            options: 0,
        }
    }

    fn process_cmd(seq: u32) -> XApuProcess {
        XApuProcess {
            id: XApuCommand { kind: XAPU_PROCESS, stream: 0, sequence: seq, options: 0, context: std::ptr::null_mut() },
            ramp: 0.0,
            pitch: 1.0,
            first_frame: 0,
            frames: 0,
            input_bytes: 0,
            input: std::ptr::null_mut(),
            output_bytes: 0,
            output: std::ptr::null_mut(),
        }
    }

    SET_CALLS.store(0, Ordering::Relaxed);
    REVERT_CALLS.store(0, Ordering::Relaxed);
    LAST_REVERT.store(0, Ordering::Relaxed);

    // 1. Disabled default: full streak of XAPU_PROCESS calls must not register MMCSS.
    std::thread::spawn(move || unsafe {
        let _g = crate::hle::thread_priority::TestAudioMmcssGuard::enter(
            false,
            Some(Some((fake_set, fake_revert))),
        );
        let input = connect_input();
        let mut out = XApuConnectOutput { data: std::ptr::null_mut(), ready: std::ptr::null_mut() };
        let mut h = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut out, &mut h), S_OK);
        let mut n = 0;
        for seq in 1..=STREAK {
            let p = process_cmd(seq);
            assert_eq!(XApuEnqueueCommand(h, &p as *const _ as *const XApuCommand, &mut n), S_OK);
        }
        assert_eq!(XApuDisconnect(h), S_OK);
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 0);
        assert_eq!(REVERT_CALLS.load(Ordering::Relaxed), 0);
    })
    .join()
    .unwrap();

    // 2. Enabled single-caller: Connect/Activate and calls 1..64 do NOT register; call 64 registers
    //    once; call 65 does not re-register; Disconnect reverts.
    std::thread::spawn(move || unsafe {
        let _g = crate::hle::thread_priority::TestAudioMmcssGuard::enter(
            true,
            Some(Some((fake_set, fake_revert))),
        );
        let input = connect_input();
        let mut out = XApuConnectOutput { data: std::ptr::null_mut(), ready: std::ptr::null_mut() };
        let mut h = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut out, &mut h), S_OK);
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 0, "XApuConnect must not register MMCSS");

        let act = XApuActivate {
            id: XApuCommand { kind: XAPU_ACTIVATE, stream: 0, sequence: 1, options: 0, context: std::ptr::null_mut() },
            channels: 2,
        };
        let mut n = 0;
        assert_eq!(XApuEnqueueCommand(h, &act as *const _ as *const XApuCommand, &mut n), S_OK);
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 0, "XAPU_ACTIVATE must not register MMCSS");

        for seq in 1..STREAK {
            let p = process_cmd(seq);
            assert_eq!(XApuEnqueueCommand(h, &p as *const _ as *const XApuCommand, &mut n), S_OK);
        }
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 0, "must not register before 64 exclusive calls");

        let p64 = process_cmd(STREAK);
        assert_eq!(XApuEnqueueCommand(h, &p64 as *const _ as *const XApuCommand, &mut n), S_OK);
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 1, "64th exclusive XAPU_PROCESS must register once");
        assert_eq!(REVERT_CALLS.load(Ordering::Relaxed), 0);

        let p65 = process_cmd(STREAK + 1);
        assert_eq!(XApuEnqueueCommand(h, &p65 as *const _ as *const XApuCommand, &mut n), S_OK);
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 1, "subsequent XAPU_PROCESS must not re-register");

        assert_eq!(XApuDisconnect(h), S_OK);
        assert_eq!(REVERT_CALLS.load(Ordering::Relaxed), 1, "XApuDisconnect must revert MMCSS");
        assert_eq!(LAST_REVERT.load(Ordering::Relaxed), FAKE_HANDLE);
    })
    .join()
    .unwrap();

    // 3. Enabled multi-caller: once a second thread invokes XAPU_PROCESS, the promoted thread
    //    reverts cleanly on its very next XAPU_PROCESS call.
    SET_CALLS.store(0, Ordering::Relaxed);
    REVERT_CALLS.store(0, Ordering::Relaxed);
    LAST_REVERT.store(0, Ordering::Relaxed);
    let shared_tracker = Arc::new(Mutex::new(crate::hle::thread_priority::XapuCallerTracker::new()));
    let (tx_promoted, rx_promoted) = std::sync::mpsc::channel::<()>();
    let (tx_second_done, rx_second_done) = std::sync::mpsc::channel::<()>();

    let input = connect_input();
    let mut out = XApuConnectOutput { data: std::ptr::null_mut(), ready: std::ptr::null_mut() };
    let mut h_ptr = std::ptr::null_mut();
    assert_eq!(unsafe { XApuConnect(&input, &mut out, &mut h_ptr) }, S_OK);
    let h_raw = h_ptr as usize;

    let t1_tracker = Arc::clone(&shared_tracker);
    let t1 = std::thread::spawn(move || unsafe {
        let _g = crate::hle::thread_priority::TestAudioMmcssGuard::enter_with_tracker(
            true,
            Some(Some((fake_set, fake_revert))),
            t1_tracker,
        );
        let h = h_raw as *mut c_void;
        let mut n = 0;
        for seq in 1..=STREAK {
            let p = process_cmd(seq);
            assert_eq!(XApuEnqueueCommand(h, &p as *const _ as *const XApuCommand, &mut n), S_OK);
        }
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(REVERT_CALLS.load(Ordering::Relaxed), 0);
        tx_promoted.send(()).unwrap();
        rx_second_done.recv().unwrap();

        let p_after = process_cmd(STREAK + 1);
        assert_eq!(XApuEnqueueCommand(h, &p_after as *const _ as *const XApuCommand, &mut n), S_OK);
        assert_eq!(REVERT_CALLS.load(Ordering::Relaxed), 1, "promoted thread must revert on next call");
        assert_eq!(LAST_REVERT.load(Ordering::Relaxed), FAKE_HANDLE);
    });

    let t2_tracker = Arc::clone(&shared_tracker);
    let t2 = std::thread::spawn(move || unsafe {
        let _g = crate::hle::thread_priority::TestAudioMmcssGuard::enter_with_tracker(
            true,
            Some(Some((fake_set, fake_revert))),
            t2_tracker,
        );
        let h = h_raw as *mut c_void;
        let mut n = 0;
        rx_promoted.recv().unwrap();
        let p = process_cmd(999);
        assert_eq!(XApuEnqueueCommand(h, &p as *const _ as *const XApuCommand, &mut n), S_OK);
        assert_eq!(SET_CALLS.load(Ordering::Relaxed), 1, "second thread must never register");
        tx_second_done.send(()).unwrap();
    });

    t1.join().unwrap();
    t2.join().unwrap();
    assert_eq!(unsafe { XApuDisconnect(h_raw as *mut c_void) }, S_OK);
    assert_eq!(REVERT_CALLS.load(Ordering::Relaxed), 1);
}

#[test]
fn a_kick_through_the_register_page_is_decoded_before_the_next_instruction() {
    use crate::hle::xma2::tests::{pad_packet, MONO_48K_PREFIX};
    unsafe {
        let alloc = |bytes: u32, alignment: u32| {
            let (mut va, mut apu) = (std::ptr::null_mut(), 0u32);
            assert_eq!(ApuAlloc(&mut va, &mut apu, bytes, alignment, 0), S_OK);
            (va, apu)
        };
        let (contexts, _) = alloc(XMA_CONTEXTS as u32 * CONTEXT_BYTES, 256);
        let (input, input_apu) = alloc(2048, 2048);
        let (ring, ring_apu) = alloc(8 * 256 + 512, 64);
        assert!(kicks_its_own_contexts(&ShapeTables { arrays: [0, 0, 0, 0, contexts as usize], generation: 0 }));
        assert!(!kicks_its_own_contexts(&ShapeTables { arrays: [1, 0, 0, 1, 1], generation: 0 }));
        assert!(!kicks_its_own_contexts(&ShapeTables { arrays: [0; 5], generation: 0 }));
        let voices: Vec<Mutex<xma_voice::Voice>> = (0..XMA_CONTEXTS).map(|_| Default::default()).collect();
        let table = contexts as usize;
        // Not through the process's tables, which another test replaces.
        let page = xma_page::Page::new(Box::new(move |regs, offset, value| {
            serve_xma_store(table, &voices, regs, offset, value);
        }))
        .unwrap();
        let base = page.registers().title_address() as *mut u32;

        // The last two contexts share a word: both must play although the second kick follows at once.
        std::ptr::copy_nonoverlapping(pad_packet(MONO_48K_PREFIX).as_ptr(), input.cast(), 2048);
        let word = |slot: usize, i: usize| contexts.cast::<u32>().add(slot * 16 + i);
        for slot in [318, 319] {
            for (i, v) in [(0, 1 | 1 << 20 | 8 << 22), (1, 1 << 31 | 3 << 27 | 4 << 20), (2, 32), (5, input_apu), (7, ring_apu), (8, ring_apu + 2048)] {
                word(slot, i).write_volatile(v);
            }
        }
        base.add(XMA_BYTE_ORDER / 4).write_volatile(0x60);
        assert_eq!(base.add(XMA_BYTE_ORDER / 4).read_volatile(), 0x60);
        for slot in [318, 319] {
            base.add(XMA_KICK / 4 + 9).write_volatile(1 << (slot - 288));
            // Two frames of 512 samples fill the eight blocks: a full ring, so no output buffer.
            assert_eq!(word(slot, 1).read_volatile() >> 31, 0, "context {slot}");
            assert!(word(slot, 2).read_volatile() > 32);
        }
        assert_eq!(word(317, 1).read_volatile(), 0);
        assert_eq!(base.add(0x18 / 4).read_volatile(), 0, "never busy");
        let pcm = std::slice::from_raw_parts(ring.cast::<[u8; 2]>(), 1024);
        assert!(pcm[600..].iter().any(|&s| i16::from_be_bytes(s).abs() > 100));
        assert!(pcm.iter().all(|&s| i16::from_be_bytes(s).abs() < 3000), "the byte order is the 360's");

        base.add(XMA_LOCK / 4 + 9).write_volatile(1 << 31);
        base.add(XMA_CLEAR / 4 + 9).write_volatile(1 << 31);
        assert_eq!((word(319, 0).read_volatile(), word(319, 2).read_volatile()), (1 | 8 << 22, 32));
        assert_ne!(word(318, 2).read_volatile(), 32);
        drop(page);
        for va in [contexts, input, ring] {
            assert_eq!(ApuFree(va), S_OK);
        }
    }
}
