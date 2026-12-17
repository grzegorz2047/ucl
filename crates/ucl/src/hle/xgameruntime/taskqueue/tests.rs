#![cfg(feature = "t-core-host")]
use super::*;
use std::sync::atomic::AtomicU32;

static HITS: AtomicU32 = AtomicU32::new(0);
static CANCELED: AtomicU32 = AtomicU32::new(0);
static MONITOR_PORTS: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn bump(ctx: *mut c_void, canceled: bool) {
    HITS.fetch_add(ctx as usize as u32, Ordering::SeqCst);
    if canceled {
        CANCELED.fetch_add(1, Ordering::SeqCst);
    }
}

unsafe extern "system" fn on_monitor(ctx: *mut c_void, _q: *mut c_void, port: u32) {
    let bit = 1u32 << port;
    if !ctx.is_null() {
        let slot = &*(ctx as *const AtomicU32);
        slot.fetch_or(bit, Ordering::SeqCst);
    } else {
        MONITOR_PORTS.fetch_or(bit, Ordering::SeqCst);
    }
}

#[test]
fn closed_and_stray_handles_are_not_read() {
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(0, 0, &mut h), 0);
        assert!(queue_from(h).is_some());
        XTaskQueueCloseHandle(h);
        assert!(queue_from(h).is_none(), "a closed handle");
        XTaskQueueCloseHandle(h); // twice: nothing to free
        assert!(queue_from(0x1235 as *mut c_void).is_none(), "a stray (misaligned) value is not dereferenced");
    }
}

#[test]
fn process_queue_state_distinguishes_default_disabled_and_replacement() {
    let mut state = ProcessQueueState { initialized: false, queue: None };
    let default = state.current().expect("default process queue was not materialized");
    assert_eq!(default.ports[PORT_WORK as usize].mode, MODE_THREAD_POOL);
    assert_eq!(default.ports[PORT_COMPLETION as usize].mode, MODE_THREAD_POOL);

    state.set(None);
    assert!(state.current().is_none(), "disabled process queue was silently recreated");

    let replacement = Queue::new(MODE_MANUAL, MODE_IMMEDIATE);
    state.set(Some(replacement.clone()));
    let current = state.current().expect("replacement process queue was lost");
    assert!(Arc::ptr_eq(&current, &replacement));
    drop(replacement);
    assert!(state.current().is_some(), "process queue did not retain its own reference");
}

#[test]
fn manual_threadpool_immediate_delayed_and_terminate() {
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_IMMEDIATE, &mut h), S_OK);
        let before = HITS.load(Ordering::SeqCst);
        assert_eq!(XTaskQueueSubmitCallback(h, PORT_WORK, 1 as _, bump as usize), S_OK);
        assert_eq!(HITS.load(Ordering::SeqCst), before, "manual port must wait for dispatch");
        assert!(XTaskQueueDispatch(h, PORT_WORK, 0));
        assert_eq!(HITS.load(Ordering::SeqCst), before + 1);
        assert!(!XTaskQueueDispatch(h, PORT_WORK, 0));
        // immediate completion port runs inline
        XTaskQueueSubmitCallback(h, PORT_COMPLETION, 10 as _, bump as usize);
        assert_eq!(HITS.load(Ordering::SeqCst), before + 11);
        // delayed on manual port: dispatch with timeout waits for it
        XTaskQueueSubmitDelayedCallback(h, PORT_WORK, 30, 100 as _, bump as usize);
        assert!(XTaskQueueDispatch(h, PORT_WORK, 2000));
        assert_eq!(HITS.load(Ordering::SeqCst), before + 111);
        // terminate cancels pending manual work
        XTaskQueueSubmitCallback(h, PORT_WORK, 1000 as _, bump as usize);
        let c0 = CANCELED.load(Ordering::SeqCst);
        assert_eq!(XTaskQueueTerminate(h, true, std::ptr::null_mut(), 0), S_OK);
        assert_eq!(CANCELED.load(Ordering::SeqCst), c0 + 1);
        XTaskQueueCloseHandle(h);

        // thread pool + serialized
        for mode in [MODE_THREAD_POOL, MODE_SERIALIZED_THREAD_POOL] {
            let mut t = std::ptr::null_mut();
            XTaskQueueCreate(mode, mode, &mut t);
            let b = HITS.load(Ordering::SeqCst);
            for _ in 0..50 {
                XTaskQueueSubmitCallback(t, PORT_WORK, 1 as _, bump as usize);
            }
            XTaskQueueTerminate(t, true, std::ptr::null_mut(), 0);
            assert_eq!(HITS.load(Ordering::SeqCst), b + 50);
            XTaskQueueCloseHandle(t);
        }
    }
}

#[test]
fn terminate_cancels_delayed_callbacks_before_its_own_callback() {
    static ORDER: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    unsafe extern "system" fn delayed(_ctx: *mut c_void, canceled: bool) {
        ORDER.lock().unwrap().push(if canceled { "delayed, canceled" } else { "delayed, ran" });
    }
    unsafe extern "system" fn terminated(_ctx: *mut c_void) {
        ORDER.lock().unwrap().push("terminated");
    }
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_THREAD_POOL, MODE_THREAD_POOL, &mut h), S_OK);
        assert_eq!(XTaskQueueSubmitDelayedCallback(h, PORT_WORK, 60_000, std::ptr::null_mut(), delayed as usize), S_OK);
        assert_eq!(XTaskQueueTerminate(h, true, std::ptr::null_mut(), terminated as usize), S_OK);
        assert_eq!(*ORDER.lock().unwrap(), ["delayed, canceled", "terminated"]);
        XTaskQueueCloseHandle(h);
    }
}

#[test]
fn termination_callback_runs_from_a_manual_completion_port_dispatch() {
    unsafe extern "system" fn terminated(ctx: *mut c_void) {
        *(*(ctx as *const Mutex<Option<std::thread::ThreadId>>)).lock().unwrap() = Some(std::thread::current().id());
    }
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_THREAD_POOL, MODE_MANUAL, &mut h), S_OK);
        let ran_on: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);
        let ctx = &ran_on as *const _ as *mut c_void;
        assert_eq!(XTaskQueueTerminate(h, false, ctx, terminated as usize), S_OK);
        // Wait until the callback is queued (or, wrongly, has already run elsewhere).
        let deadline = Instant::now() + Duration::from_secs(2);
        while XTaskQueueIsEmpty(h, PORT_COMPLETION) && ran_on.lock().unwrap().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*ran_on.lock().unwrap(), None, "the termination callback ran before the completion port was dispatched");
        assert!(XTaskQueueDispatch(h, PORT_COMPLETION, 0));
        assert_eq!(*ran_on.lock().unwrap(), Some(std::thread::current().id()));
        XTaskQueueCloseHandle(h);
    }
}

#[test]
fn infinite_completion_pump_receives_termination_callback() {
    unsafe extern "system" fn terminated(ctx: *mut c_void) {
        (*(ctx as *const AtomicBool)).store(true, Ordering::SeqCst);
    }
    let mut missed = 0u32;
    for _ in 0..50 {
        unsafe {
            let mut h = std::ptr::null_mut();
            assert_eq!(XTaskQueueCreate(MODE_THREAD_POOL, MODE_MANUAL, &mut h), S_OK);
            let ran = AtomicBool::new(false);
            let hp = h as usize;
            let pump = std::thread::spawn(move || {
                while XTaskQueueDispatch(hp as *mut c_void, PORT_COMPLETION, u32::MAX) {}
            });
            std::thread::sleep(Duration::from_millis(2));
            assert_eq!(XTaskQueueTerminate(h, false, &ran as *const _ as *mut c_void, terminated as usize), S_OK);
            pump.join().unwrap();
            if !ran.load(Ordering::SeqCst) {
                missed += 1;
                // Drain so `ran` outlives the queued callback if the pump exited early.
                let deadline = Instant::now() + Duration::from_secs(2);
                while !ran.load(Ordering::SeqCst) && Instant::now() < deadline {
                    XTaskQueueDispatch(h, PORT_COMPLETION, 1);
                }
            }
            XTaskQueueCloseHandle(h);
        }
    }
    assert_eq!(missed, 0, "pump exited before termination callback in {missed} of 50 runs");
}

#[test]
fn composite_queue_termination_preserves_shared_parent_port_work() {
    struct Rec {
        hits: AtomicU32,
        canceled: AtomicU32,
        val: u32,
    }
    unsafe extern "system" fn record(ctx: *mut c_void, canceled: bool) {
        let r = &*(ctx as *const Rec);
        r.hits.fetch_add(r.val, Ordering::SeqCst);
        if canceled {
            r.canceled.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe {
        let mut base = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut base), S_OK);
        let mut work_port = std::ptr::null_mut();
        let mut comp_port = std::ptr::null_mut();
        assert_eq!(XTaskQueueGetPort(base, PORT_WORK, &mut work_port), S_OK);
        assert_eq!(XTaskQueueGetPort(base, PORT_COMPLETION, &mut comp_port), S_OK);
        let mut comp = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreateComposite(work_port, comp_port, &mut comp), S_OK);

        // Submit one item on base and one on the composite queue sharing the same manual work port.
        let base_rec = Rec { hits: AtomicU32::new(0), canceled: AtomicU32::new(0), val: 1 };
        let comp_rec = Rec { hits: AtomicU32::new(0), canceled: AtomicU32::new(0), val: 2 };
        assert_eq!(XTaskQueueSubmitCallback(base, PORT_WORK, &base_rec as *const Rec as *mut c_void, record as usize), S_OK);
        assert_eq!(XTaskQueueSubmitCallback(comp, PORT_WORK, &comp_rec as *const Rec as *mut c_void, record as usize), S_OK);

        // Terminating the composite queue cancels ONLY the composite queue's item.
        assert_eq!(XTaskQueueTerminate(comp, true, std::ptr::null_mut(), 0), S_OK);
        assert_eq!(comp_rec.canceled.load(Ordering::SeqCst), 1);
        assert_eq!(comp_rec.hits.load(Ordering::SeqCst), 2);
        assert_eq!(base_rec.hits.load(Ordering::SeqCst), 0);
        assert!(!XTaskQueueIsEmpty(base, PORT_WORK));

        // Base queue's item still dispatches normally (canceled == false).
        assert!(XTaskQueueDispatch(base, PORT_WORK, 0));
        assert_eq!(base_rec.canceled.load(Ordering::SeqCst), 0);
        assert_eq!(base_rec.hits.load(Ordering::SeqCst), 1);
        assert!(XTaskQueueIsEmpty(base, PORT_WORK));

        XTaskQueueCloseHandle(comp);
        XTaskQueueCloseHandle(base);

        // Once all queues owning the port are closed, stale port handles are rejected.
        let mut stale = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreateComposite(work_port, comp_port, &mut stale), E_INVALIDARG);
    }
}

#[test]
fn composite_submissions_notify_all_shared_port_monitors() {
    struct Seen {
        handle: usize,
        calls: Mutex<Vec<(usize, u32)>>,
    }
    unsafe extern "system" fn monitor(ctx: *mut c_void, queue: *mut c_void, port: u32) {
        let seen = &*(ctx as *const Seen);
        seen.calls.lock().unwrap().push((queue as usize, port));
    }
    unsafe extern "system" fn noop(_ctx: *mut c_void, _canceled: bool) {}
    unsafe {
        let mut base = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut base), S_OK);
        let mut work = std::ptr::null_mut();
        let mut completion = std::ptr::null_mut();
        assert_eq!(XTaskQueueGetPort(base, PORT_WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(base, PORT_COMPLETION, &mut completion), S_OK);
        let mut comp = std::ptr::null_mut();
        // Reverse the ports so each monitor must receive its own queue's port number.
        assert_eq!(XTaskQueueCreateComposite(completion, work, &mut comp), S_OK);
        let base_seen = Seen { handle: base as usize, calls: Mutex::new(Vec::new()) };
        let comp_seen = Seen { handle: comp as usize, calls: Mutex::new(Vec::new()) };
        let mut base_token = RegistrationToken { token: 0 };
        let mut comp_token = RegistrationToken { token: 0 };
        assert_eq!(XTaskQueueRegisterMonitor(base, &base_seen as *const Seen as *mut c_void, monitor as usize, &mut base_token), S_OK);
        assert_eq!(XTaskQueueRegisterMonitor(comp, &comp_seen as *const Seen as *mut c_void, monitor as usize, &mut comp_token), S_OK);

        assert_eq!(XTaskQueueSubmitCallback(comp, PORT_WORK, std::ptr::null_mut(), noop as usize), S_OK);
        assert_eq!(*base_seen.calls.lock().unwrap(), [(base_seen.handle, PORT_COMPLETION)]);
        assert_eq!(*comp_seen.calls.lock().unwrap(), [(comp_seen.handle, PORT_WORK)]);
        assert!(XTaskQueueDispatch(base, PORT_COMPLETION, 0));
        assert_eq!(XTaskQueueSubmitCallback(base, PORT_WORK, std::ptr::null_mut(), noop as usize), S_OK);
        assert_eq!(*base_seen.calls.lock().unwrap(), [(base_seen.handle, PORT_COMPLETION), (base_seen.handle, PORT_WORK)]);
        assert_eq!(*comp_seen.calls.lock().unwrap(), [(comp_seen.handle, PORT_WORK), (comp_seen.handle, PORT_COMPLETION)]);
        assert!(XTaskQueueDispatch(comp, PORT_COMPLETION, 0));

        XTaskQueueUnregisterMonitor(base, base_token);
        assert_eq!(XTaskQueueSubmitCallback(comp, PORT_WORK, std::ptr::null_mut(), noop as usize), S_OK);
        assert_eq!(base_seen.calls.lock().unwrap().len(), 2);
        assert_eq!(comp_seen.calls.lock().unwrap().len(), 3);
        assert!(XTaskQueueDispatch(comp, PORT_WORK, 0));
        XTaskQueueUnregisterMonitor(comp, comp_token);
        XTaskQueueCloseHandle(comp);
        XTaskQueueCloseHandle(base);
    }
}

#[test]
fn monitor_fires_on_submit_and_stops_after_unregister() {
    unsafe extern "system" fn noop(_ctx: *mut c_void, _canceled: bool) {}
    unsafe {
        let mut q = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_IMMEDIATE, &mut q), S_OK);
        let seen = AtomicU32::new(0);
        let mut tok = RegistrationToken { token: 0 };
        assert_eq!(
            XTaskQueueRegisterMonitor(q, &seen as *const AtomicU32 as *mut c_void, on_monitor as usize, &mut tok),
            S_OK
        );
        assert_ne!(tok.token, 0);
        assert_eq!(XTaskQueueSubmitCallback(q, PORT_WORK, std::ptr::null_mut(), noop as usize), S_OK);
        assert_eq!(seen.load(Ordering::SeqCst), 1 << PORT_WORK);
        assert_eq!(XTaskQueueSubmitCallback(q, PORT_COMPLETION, std::ptr::null_mut(), noop as usize), S_OK);
        assert_eq!(seen.load(Ordering::SeqCst), (1 << PORT_WORK) | (1 << PORT_COMPLETION));

        XTaskQueueUnregisterMonitor(q, tok);
        seen.store(0, Ordering::SeqCst);
        assert_eq!(XTaskQueueSubmitCallback(q, PORT_WORK, std::ptr::null_mut(), noop as usize), S_OK);
        assert_eq!(seen.load(Ordering::SeqCst), 0);

        XTaskQueueTerminate(q, true, std::ptr::null_mut(), 0);
        XTaskQueueCloseHandle(q);
    }
}

#[test]
fn a_terminated_queue_takes_no_new_work() {
    static RAN: AtomicU32 = AtomicU32::new(0);
    unsafe extern "system" fn never(_ctx: *mut c_void, _canceled: bool) {
        RAN.fetch_add(1, Ordering::SeqCst);
    }
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_THREAD_POOL, MODE_THREAD_POOL, &mut h), S_OK);
        assert_eq!(XTaskQueueTerminate(h, true, std::ptr::null_mut(), 0), S_OK);
        assert_eq!(XTaskQueueSubmitCallback(h, PORT_WORK, std::ptr::null_mut(), never as usize), crate::util::E_ABORT);
        assert_eq!(XTaskQueueSubmitDelayedCallback(h, PORT_WORK, 10, std::ptr::null_mut(), never as usize), crate::util::E_ABORT);
        let mut token = RegistrationToken { token: 0 };
        let event = windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 1, 1, std::ptr::null());
        assert_eq!(XTaskQueueRegisterWaiter(h, PORT_WORK, event, std::ptr::null_mut(), never as usize, &mut token), crate::util::E_ABORT);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(RAN.load(Ordering::SeqCst), 0, "work submitted after Terminate ran");
        windows_sys::Win32::Foundation::CloseHandle(event);
        XTaskQueueCloseHandle(h);
    }
}

#[test]
fn dispatch_infinite_wakes_and_returns_false_on_terminate() {
    use std::sync::Barrier;
    // 50-iteration stress test covering both ports and both racing / already-blocked dispatchers.
    for iter in 0..50 {
        let port = (iter % 2) as u32;
        unsafe {
            let mut h = std::ptr::null_mut();
            assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut h), S_OK);
            let h_addr = h as usize;
            let barrier = Arc::new(Barrier::new(2));
            let bar_d = barrier.clone();
            let (tx, rx) = mpsc::channel();
            let dispatcher = std::thread::spawn(move || {
                bar_d.wait();
                let ran = XTaskQueueDispatch(h_addr as *mut c_void, port, u32::MAX);
                let _ = tx.send(ran);
            });
            barrier.wait();
            if iter % 2 == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(XTaskQueueTerminate(h, true, std::ptr::null_mut(), 0), S_OK);
            let ran = rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap_or_else(|_| panic!("XTaskQueueDispatch(INFINITE) hung after Terminate on iter {iter}"));
            dispatcher.join().unwrap();
            assert!(!ran);
            // Dispatching INFINITE on an already-terminated queue must return false immediately.
            let (tx2, rx2) = mpsc::channel();
            let post = std::thread::spawn(move || {
                let _ = tx2.send(XTaskQueueDispatch(h_addr as *mut c_void, port, u32::MAX));
            });
            let ran2 = rx2.recv_timeout(Duration::from_secs(2)).expect("post-terminate Dispatch(INFINITE) hung");
            post.join().unwrap();
            assert!(!ran2);
            XTaskQueueCloseHandle(h);
        }
    }
}

#[test]
fn is_empty_tracks_work_and_completion_ports_independently() {
    unsafe extern "system" fn noop(_ctx: *mut c_void, _canceled: bool) {}
    struct Gate {
        started: (Mutex<bool>, Condvar),
        release: (Mutex<bool>, Condvar),
    }
    unsafe extern "system" fn gated_work(ctx: *mut c_void, _canceled: bool) {
        let g = &*(ctx as *const Gate);
        {
            let mut s = g.started.0.lock().unwrap();
            *s = true;
            g.started.1.notify_all();
        }
        let mut r = g.release.0.lock().unwrap();
        while !*r {
            r = g.release.1.wait(r).unwrap();
        }
    }

    unsafe {
        // (a) Manual work + manual completion ports: queued items are tracked per port.
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut h), S_OK);
        assert!(XTaskQueueIsEmpty(h, PORT_WORK));
        assert!(XTaskQueueIsEmpty(h, PORT_COMPLETION));

        assert_eq!(XTaskQueueSubmitCallback(h, PORT_WORK, std::ptr::null_mut(), noop as usize), S_OK);
        assert!(!XTaskQueueIsEmpty(h, PORT_WORK));
        assert!(XTaskQueueIsEmpty(h, PORT_COMPLETION), "work item must not mark completion port non-empty");

        assert_eq!(XTaskQueueSubmitCallback(h, PORT_COMPLETION, std::ptr::null_mut(), noop as usize), S_OK);
        assert!(!XTaskQueueIsEmpty(h, PORT_WORK));
        assert!(!XTaskQueueIsEmpty(h, PORT_COMPLETION));

        assert!(XTaskQueueDispatch(h, PORT_WORK, 0));
        assert!(XTaskQueueIsEmpty(h, PORT_WORK), "completion item must not mark work port non-empty");
        assert!(!XTaskQueueIsEmpty(h, PORT_COMPLETION));

        assert!(XTaskQueueDispatch(h, PORT_COMPLETION, 0));
        assert!(XTaskQueueIsEmpty(h, PORT_WORK));
        assert!(XTaskQueueIsEmpty(h, PORT_COMPLETION));
        XTaskQueueCloseHandle(h);

        // (b) ThreadPool work + Manual completion: in-flight work on PORT_WORK leaves PORT_COMPLETION empty.
        let mut h2 = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_THREAD_POOL, MODE_MANUAL, &mut h2), S_OK);
        let gate = Gate {
            started: (Mutex::new(false), Condvar::new()),
            release: (Mutex::new(false), Condvar::new()),
        };
        assert_eq!(XTaskQueueSubmitCallback(h2, PORT_WORK, &gate as *const Gate as *mut c_void, gated_work as usize), S_OK);
        {
            let mut s = gate.started.0.lock().unwrap();
            while !*s {
                s = gate.started.1.wait(s).unwrap();
            }
        }
        assert!(!XTaskQueueIsEmpty(h2, PORT_WORK));
        assert!(XTaskQueueIsEmpty(h2, PORT_COMPLETION), "in-flight work must not make completion port non-empty");
        {
            let mut r = gate.release.0.lock().unwrap();
            *r = true;
            gate.release.1.notify_all();
        }
        assert_eq!(XTaskQueueTerminate(h2, true, std::ptr::null_mut(), 0), S_OK);
        assert!(XTaskQueueIsEmpty(h2, PORT_WORK));
        assert!(XTaskQueueIsEmpty(h2, PORT_COMPLETION));
        XTaskQueueCloseHandle(h2);
    }
}

#[test]
fn is_empty_counts_delayed_callbacks_not_yet_due() {
    unsafe extern "system" fn noop(_ctx: *mut c_void, _canceled: bool) {}
    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_MANUAL, MODE_MANUAL, &mut h), S_OK);
        assert!(XTaskQueueIsEmpty(h, PORT_WORK));
        assert_eq!(XTaskQueueSubmitDelayedCallback(h, PORT_WORK, 60_000, std::ptr::null_mut(), noop as usize), S_OK);
        assert!(!XTaskQueueIsEmpty(h, PORT_WORK), "a delayed callback not yet due is still queued");
        assert!(XTaskQueueIsEmpty(h, PORT_COMPLETION), "it is queued on the work port only");
        // termination cancels it: nothing is left
        assert_eq!(XTaskQueueTerminate(h, true, std::ptr::null_mut(), 0), S_OK);
        assert!(XTaskQueueIsEmpty(h, PORT_WORK));
        XTaskQueueCloseHandle(h);
    }
}

#[test]
fn register_waiter_validates_port_and_ignores_terminated_queue() {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

    unsafe extern "system" fn count_hit(ctx: *mut c_void, _canceled: bool) {
        let hits = &*(ctx as *const AtomicU32);
        hits.fetch_add(1, Ordering::SeqCst);
    }

    unsafe {
        let mut h = std::ptr::null_mut();
        assert_eq!(XTaskQueueCreate(MODE_THREAD_POOL, MODE_THREAD_POOL, &mut h), S_OK);
        let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
        assert!(!event.is_null());

        // Out-of-bounds port must be rejected with E_INVALIDARG instead of panicking in waiter_fired.
        let mut bad_tok = RegistrationToken { token: 0 };
        assert_eq!(XTaskQueueRegisterWaiter(h, 2, event, std::ptr::null_mut(), count_hit as usize, &mut bad_tok), E_INVALIDARG);
        assert_eq!(XTaskQueueRegisterWaiter(h, 99, event, std::ptr::null_mut(), count_hit as usize, &mut bad_tok), E_INVALIDARG);

        // Register a live waiter, terminate the queue, then signal the handle: callback must not run.
        let hits = AtomicU32::new(0);
        let mut tok = RegistrationToken { token: 0 };
        assert_eq!(
            XTaskQueueRegisterWaiter(h, PORT_WORK, event, &hits as *const AtomicU32 as *mut c_void, count_hit as usize, &mut tok),
            S_OK
        );
        assert_eq!(XTaskQueueTerminate(h, true, std::ptr::null_mut(), 0), S_OK);
        assert_ne!(SetEvent(event), 0);
        std::thread::sleep(Duration::from_millis(50));
        XTaskQueueUnregisterWaiter(h, tok);
        assert_eq!(hits.load(Ordering::SeqCst), 0, "waiter submitted work to a terminated queue");
        assert!(XTaskQueueIsEmpty(h, PORT_WORK));

        CloseHandle(event);
        XTaskQueueCloseHandle(h);
    }
}
