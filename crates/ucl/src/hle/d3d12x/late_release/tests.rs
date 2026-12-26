#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

fn open_deads(held: &Held) -> Vec<Dead> {
    held.open.iter().map(|e| e.dead).collect()
}

/// A held resource stays while a queue has not got past the work submitted before it was
/// released, and goes once the queue has.
#[test]
fn a_held_resource_goes_when_the_queue_is_past_its_batch() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        // the queue stands still, as with work in flight: it waits for a fence nobody has signalled
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&gate, 1).unwrap();
        let mut res: Option<ID3D12Resource> = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
        let raw = res.unwrap().into_raw() as usize;

        let mut held = Held::default();
        held.push_open(Dead::resource(raw));
        let queues = [queue.clone()];
        assert!(held.drain(&queues, false).is_empty(), "the queue has not passed the batch's fence value");
        std::thread::sleep(Duration::from_millis(100));
        assert!(held.drain(&queues, false).is_empty(), "still in flight: still held");
        assert!(!held.is_empty());

        gate.Signal(1).unwrap();
        let start = Instant::now();
        let mut gone = Vec::new();
        while gone.is_empty() && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
            gone = held.drain(&queues, false);
        }
        assert_eq!(gone, vec![Dead::resource(raw)], "released once the queue is past the batch");
        assert!(held.is_empty());
        drop(ID3D12Resource::from_raw(raw as *mut c_void));
    }
}

/// Queues found busy are taken to be for a moment, and looked at again after it.
#[test]
fn busy_queues_are_looked_at_again_after_a_moment() {
    let busy = Busy::default();
    let t = Instant::now();
    assert!(!busy.is(t), "never looked at");
    busy.found(t);
    assert!(busy.is(t) && busy.is(t + BUSY_FOR / 2));
    assert!(!busy.is(t + BUSY_FOR));
    busy.found(t + BUSY_FOR);
    assert!(busy.is(t + BUSY_FOR + BUSY_FOR / 2));
}

/// A release made inside a native list Reset is left to the thread: a look at the queues there
/// takes a submit lease that a thread waiting on the Reset's lock may hold.
#[test]
fn a_release_inside_a_list_reset_is_left_to_the_thread() {
    assert!(!leaves_to_thread(true, false, false), "pinned, idle queues, outside a Reset: looked at");
    assert!(leaves_to_thread(true, false, true), "inside a Reset: left to the thread");
    assert!(leaves_to_thread(false, false, false) && leaves_to_thread(true, true, false));
    assert!(!in_list_reset());
    {
        let _outer = InListReset::enter();
        assert!(in_list_reset());
        drop(InListReset::enter());
        assert!(in_list_reset(), "a nested guard restores the outer state");
    }
    assert!(!in_list_reset());
    let r = std::panic::catch_unwind(|| {
        let _g = InListReset::enter();
        panic!("inside");
    });
    assert!(r.is_err() && !in_list_reset(), "a panic does not leave it set");
}

/// With no queue at all nothing can be in flight: the next drain lets the batch go.
#[test]
fn without_queues_a_batch_goes_at_once() {
    let mut held = Held::default();
    held.push_open(Dead::resource(0x1000));
    held.push_open(Dead::Pipeline(0x2000));
    assert_eq!(unsafe { held.drain(&[], false) }, vec![Dead::resource(0x1000), Dead::Pipeline(0x2000)]);
    assert!(held.is_empty());
}

/// A pipeline state UCL lets go goes into a batch (a list in flight may bind it), and the
/// thread here releases it once the queues are past – through its COM Release. (That a batch
/// waits for a busy queue is `a_held_resource_goes_when_the_queue_is_past_its_batch`.)
#[test]
fn a_pipeline_ucl_lets_go_is_released_by_the_thread() {
    use std::sync::atomic::AtomicU32;
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: AtomicU32,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_sub(1, Ordering::SeqCst) - 1
    }
    let vt = [0usize, add_ref as usize, release as usize];
    let fake = Box::new(Fake { vt: vt.as_ptr(), refs: AtomicU32::new(1) });
    let p = &*fake as *const Fake as usize;
    hold_pipeline(p);
    assert!(enabled());
    // (a queue UCL knows of may still be busy: the batch waits for its fence)
    let start = Instant::now();
    while fake.refs.load(Ordering::SeqCst) != 0 && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(fake.refs.load(Ordering::SeqCst), 0, "released once the queues are past");
    hold_pipeline(0);
}

/// Inside a native list Reset `hold` makes no look at the queues: the last release is not made on
/// the calling thread (the late-release thread lets it go, at its own time).
#[test]
fn hold_inside_a_list_reset_leaves_the_release_to_the_thread() {
    use std::sync::atomic::AtomicU32;
    use std::thread::ThreadId;
    #[repr(C)]
    struct Fake {
        vt: *const usize,
        refs: AtomicU32,
        released_on: Mutex<Option<ThreadId>>,
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let f = &*(this as *const Fake);
        *f.released_on.lock().unwrap() = Some(std::thread::current().id());
        f.refs.fetch_sub(1, Ordering::SeqCst) - 1
    }
    // (an adopted object: the original table sits before the one the object points at)
    let orig = [0usize, add_ref as usize, release as usize];
    let mut ext = [0usize; 12];
    (ext[0], ext[11]) = (orig.as_ptr() as usize, fake_desc as usize);
    let fake = Box::new(Fake { vt: unsafe { ext.as_ptr().add(1) }, refs: AtomicU32::new(1), released_on: Mutex::new(None) });
    let p = &*fake as *const Fake as usize;
    {
        let _in_reset = InListReset::enter();
        unsafe { hold(p, true) };
    }
    assert_ne!(*fake.released_on.lock().unwrap(), Some(std::thread::current().id()), "not released by the caller");
    let start = Instant::now();
    while fake.refs.load(Ordering::SeqCst) != 0 && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(fake.refs.load(Ordering::SeqCst), 0, "the thread lets it go");
    assert_ne!(*fake.released_on.lock().unwrap(), Some(std::thread::current().id()));
}

/// `ID3D12Resource::GetDesc` of a fake: a buffer of 64 KiB.
unsafe extern "system" fn fake_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
    out.write(D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 65536, ..Default::default() });
    out
}

/// `ID3D12Heap::GetDesc` of a fake: a heap of 64 KiB.
unsafe extern "system" fn fake_heap_desc(_: *mut c_void, out: *mut D3D12_HEAP_DESC) -> *mut D3D12_HEAP_DESC {
    out.write(D3D12_HEAP_DESC { SizeInBytes: 65536, ..Default::default() });
    out
}

/// An adopted object that notes its release, and may stand in it until it is let on.
#[repr(C)]
struct Slow {
    vt: *const usize,
    refs: std::sync::atomic::AtomicU32,
    released: Mutex<Option<(ThreadId, Instant)>>,
    stands: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    entered: std::sync::atomic::AtomicBool,
    log: Option<(&'static str, std::sync::Arc<Mutex<Vec<&'static str>>>)>,
    /// where `hooked_release` holds it
    late: *const Late,
    ext: [usize; 12],
    orig: [usize; 11],
}

impl Slow {
    fn new(stands: Option<std::sync::mpsc::Receiver<()>>) -> Box<Self> {
        Self::new_inner(stands, None)
    }

    fn tagged(tag: &'static str, log: std::sync::Arc<Mutex<Vec<&'static str>>>) -> Box<Self> {
        Self::new_inner(None, Some((tag, log)))
    }

    fn new_inner(
        stands: Option<std::sync::mpsc::Receiver<()>>,
        log: Option<(&'static str, std::sync::Arc<Mutex<Vec<&'static str>>>)>,
    ) -> Box<Self> {
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const Slow)).refs.fetch_add(1, Ordering::SeqCst) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let s = &*(this as *const Slow);
            s.entered.store(true, Ordering::SeqCst);
            if let Some(go) = s.stands.lock().unwrap().take() {
                let _ = go.recv_timeout(Duration::from_secs(20));
            }
            let left = s.refs.fetch_sub(1, Ordering::SeqCst) - 1;
            if let Some((tag, log)) = &s.log {
                log.lock().unwrap().push(tag);
            }
            // (last: a test that sees this ends the object)
            *s.released.lock().unwrap() = Some((std::thread::current().id(), Instant::now()));
            left
        }
        let mut s = Box::new(Slow {
            vt: std::ptr::null(),
            refs: std::sync::atomic::AtomicU32::new(1),
            released: Mutex::new(None),
            stands: Mutex::new(stands),
            entered: Default::default(),
            log,
            late: std::ptr::null(),
            ext: [0; 12],
            orig: [0; 11],
        });
        s.orig[1..3].copy_from_slice(&[add_ref as usize, release as usize]);
        s.orig[8] = fake_heap_desc as usize;
        s.orig[10] = fake_desc as usize;
        // (the original table sits before the one the object points at)
        s.ext[0] = s.orig.as_ptr() as usize;
        s.ext[1..].copy_from_slice(&s.orig);
        s.vt = unsafe { s.ext.as_ptr().add(1) };
        s
    }
    /// One whose last Release comes back through `hold`, as that of an adopted resource does.
    fn hooked(late: &Late) -> Box<Self> {
        unsafe extern "system" fn hooked_release(this: *mut c_void) -> u32 {
            (*(*(this as *const Slow)).late).hold(this as usize, true, Vec::new);
            0
        }
        let mut s = Self::new(None);
        (s.late, s.ext[3]) = (late, hooked_release as usize);
        s
    }
    fn at(&self) -> usize {
        self as *const Slow as usize
    }
    fn released(&self) -> Option<(ThreadId, Instant)> {
        *self.released.lock().unwrap()
    }
}

/// A title's pinned Release lets go of its own object only: what else is finished waits for the
/// thread, which releases it in the order it was held. Before, the title's thread released all of it.
#[test]
fn a_titles_release_lets_go_of_its_own_object_only() {
    let late = Late::default();
    let others = [Slow::new(None), Slow::new(None), Slow::new(None)];
    let own = Slow::new(None);
    late.push(Dead::resource(others[0].at()));
    late.push(Dead::resource(others[1].at()));
    late.push(Dead::resource(others[2].at()));
    // (no queue: all of it is finished as soon as it is looked at)
    assert_eq!(unsafe { late.hold(own.at(), true, Vec::new) }, None);
    assert_eq!(own.released().expect("gone before the Release returns").0, std::thread::current().id());
    assert!(others.iter().all(|o| o.released().is_none()), "the others wait for the thread");
    assert!(!late.held.lock().unwrap().is_empty());
    let thread = std::thread::scope(|s| s.spawn(|| unsafe { late.release_finished(None); std::thread::current().id() }).join().unwrap());
    let gone: Vec<_> = others.iter().map(|o| o.released().expect("the thread lets them go")).collect();
    assert!(gone.iter().all(|g| g.0 == thread));
    assert!(gone.windows(2).all(|w| w[0].1 <= w[1].1), "in the order they were held");
    assert!(late.held.lock().unwrap().is_empty());
}

/// A title's Release does not wait for a queue another thread submits on: that one may wait for a
/// lock the releasing thread holds. The object is left to the thread, and goes when the queue is free.
#[test]
fn a_release_does_not_wait_for_a_queue_another_thread_submits_on() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queues: Vec<ID3D12CommandQueue> = (0..2).map(|_| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap()).collect();
        let late = Late::default();
        let own = Slow::new(None);
        // what the submitting thread wants while it holds the queue's lease
        let lock = Mutex::new(());
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let submitted = std::thread::scope(|s| {
            let mine = lock.lock().unwrap();
            let (queues, lock) = (&queues, &lock);
            let submit = s.spawn(move || {
                super::super::queue_submit::with(queues[1].as_raw() as usize, || {
                    held_tx.send(()).unwrap();
                    // (a Release that waits for the queue would wait for this for good: given up on)
                    let in_time = done_rx.recv_timeout(Duration::from_secs(10)).is_ok();
                    if in_time {
                        drop(lock.lock());
                    }
                    in_time
                })
            });
            held_rx.recv().unwrap();
            let looked = late.hold(own.at(), true, || queues.clone());
            let _ = done_tx.send(());
            assert_eq!(looked, Some(true), "left to the thread");
            assert!(own.released().is_none());
            drop(mine);
            submit.join().unwrap()
        });
        assert!(submitted, "the Release returned while the other thread had the queue");
        late.flush(|| queues.clone(), Instant::now() + Duration::from_secs(10));
        assert!(own.released().is_some(), "and the thread lets it go");
        assert!(late.held.lock().unwrap().is_empty());
        for q in &queues {
            super::super::queue_submit::release(q.as_raw() as usize, || 0);
        }
    }
}

/// A title's submit releases nothing either.
#[test]
fn a_submit_releases_nothing() {
    start_thread();
    for _ in 0..20 {
        let finished = Slow::new(None);
        LATE.held.lock().unwrap().push_finished(Dead::resource(finished.at()));
        unsafe { crate::hle::d3d12x::present::note_execute(std::ptr::null_mut(), &[]) };
        let start = Instant::now();
        while finished.released().is_none() {
            assert!(start.elapsed() < Duration::from_secs(10), "the thread lets it go");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_ne!(finished.released().unwrap().0, std::thread::current().id());
    }
}

/// While a submit thread holds a queue's submit lease:
/// - `ucl-late-seal` must NOT block on the busy lease (it gets `Busy`, keeps `sealing == false`,
///   and keeps running `drain_recycled()` on every tick);
/// - `ucl-late-release` still releases already-finished objects;
/// - once the submit drops the lease, `ucl-late-seal` retries on the next tick and seals the batch.
#[test]
fn what_is_finished_goes_while_a_batch_waits_for_a_submit() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let raw = queue.as_raw() as usize;
        // (its threads stay for the rest of the test run)
        let late: &'static Late = Box::leak(Box::default());
        let recycled_ticks = Arc::new(AtomicUsize::new(0));
        let recycled_cb = Arc::clone(&recycled_ticks);
        late.run_with(
            move || vec![queue.clone()],
            move || {
                recycled_cb.fetch_add(1, Ordering::AcqRel);
            },
        );
        let (held, finished) = (Slow::new(None), Slow::new(None));
        let until = |what: &dyn Fn() -> bool| {
            let start = Instant::now();
            while !what() && start.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(1));
            }
            what()
        };
        let (go, submit) = std::sync::mpsc::channel::<()>();
        let (entered_tx, entered) = std::sync::mpsc::channel();
        let submitter = std::thread::spawn(move || {
            super::super::queue_submit::with(raw, || {
                entered_tx.send(()).unwrap();
                let _ = submit.recv_timeout(Duration::from_secs(60));
            })
        });
        entered.recv().unwrap();
        late.push(Dead::resource(held.at()));
        let ticks_before = recycled_ticks.load(Ordering::Acquire);
        // ucl-late-seal must keep advancing (draining recycled resources) across multiple ticks
        // while the submit lease is held and `open` is non-empty, and never stay stuck in `sealing`.
        let kept_draining = until(&|| recycled_ticks.load(Ordering::Acquire) >= ticks_before + 3);
        let cleared_sealing = until(&|| !late.held.lock().unwrap().sealing);
        late.held.lock().unwrap().push_finished(Dead::resource(finished.at()));
        let went = until(&|| finished.released().is_some());
        let early = held.released().is_some();
        go.send(()).unwrap();
        submitter.join().unwrap();
        assert!(
            kept_draining && cleared_sealing && went && !early,
            "kept_draining={kept_draining}, cleared_sealing={cleared_sealing}, went={went}, early={early}"
        );
        assert!(until(&|| held.released().is_some()), "the batch goes after the submit");
    }
}

/// Direct regression test for `Late::seal_tick_with`: while another thread holds one queue's
/// submit lease across a blocking driver call, `seal_tick_with` returns `SealOutcome::Busy`
/// immediately without blocking, leaves `sealing == false` and `open` intact, still invokes
/// `drain_recycled`, and seals cleanly once the lease is released.
#[test]
fn seal_tick_does_not_block_on_busy_lease_and_always_drains_recycled() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let q0: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let q_upload: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let raw_upload = q_upload.as_raw() as usize;

        let late = Late::default();
        let held = Slow::new(None);
        late.push(Dead::resource(held.at()));

        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let blocker = std::thread::spawn(move || {
            super::super::queue_submit::with(raw_upload, || {
                entered_tx.send(()).unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(30));
            });
        });
        struct BlockerGuard {
            release_tx: Option<std::sync::mpsc::Sender<()>>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl BlockerGuard {
            fn release_and_join(&mut self) {
                if let Some(tx) = self.release_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }
        impl Drop for BlockerGuard {
            fn drop(&mut self) {
                self.release_and_join();
            }
        }
        let mut blocker_guard = BlockerGuard { release_tx: Some(release_tx), handle: Some(blocker) };
        entered_rx.recv().unwrap();

        let mut drained = 0usize;
        let t0 = Instant::now();
        let outcome = late.seal_tick_with(&|| vec![q0.clone(), q_upload.clone()], || {
            drained += 1;
        });
        let elapsed = t0.elapsed();
        assert_eq!(outcome, SealOutcome::Busy, "busy upload-queue lease must yield Busy, never block");
        assert!(elapsed < Duration::from_secs(1), "seal_tick_with must return promptly (took {elapsed:?})");
        assert_eq!(drained, 1, "drain_recycled must still run when sealing returns Busy");
        {
            let h = late.held.lock().unwrap();
            assert!(!h.sealing, "Busy abort must clear sealing flag");
            assert_eq!(h.open.len(), 1, "open batch must remain queued for retry on next tick");
        }

        // Release the submit lease: next tick seals cleanly and drains again.
        blocker_guard.release_and_join();
        let outcome2 = late.seal_tick_with(&|| vec![q0.clone(), q_upload.clone()], || {
            drained += 1;
        });
        assert_eq!(outcome2, SealOutcome::Sealed, "next tick after lease release must seal");
        assert_eq!(drained, 2);

        let status = late
            .take_seal_busy_status_line(Instant::now())
            .expect("busy + sealed ticks must produce status line");
        assert!(status.contains("1 busy ticks, 1 sealed; longest busy streak 1 ticks"), "got: {status}");
        assert!(status.contains("current 0 ticks (0 ms)"), "got: {status}");
        assert_eq!(late.take_seal_busy_status_line(Instant::now()), None, "idle follow-up window stays quiet");

        let deadline = Instant::now() + Duration::from_secs(5);
        while held.released().is_none() && Instant::now() < deadline {
            late.release_finished(None);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(held.released().is_some(), "sealed object must release once queues pass its fence");
        super::super::queue_submit::release(q0.as_raw() as usize, || 0);
        super::super::queue_submit::release(raw_upload, || 0);
    }
}

#[test]
fn seal_busy_stats_tracks_consecutive_streaks_duration_and_window_resets() {
    let mut stats = SealBusyStats::default();
    let t0 = Instant::now();

    // Idle window with no seal / busy ticks emits nothing.
    assert_eq!(stats.take_status_line(t0), None);

    // Three consecutive Busy ticks resolved by Sealed at +12 ms, followed by a shorter 1-tick
    // Busy streak (+20 ms -> +24 ms): max streak must preserve the longer 3-tick / 12 ms streak.
    stats.record(SealOutcome::Busy, t0);
    stats.record(SealOutcome::Busy, t0 + Duration::from_millis(4));
    stats.record(SealOutcome::Busy, t0 + Duration::from_millis(8));
    stats.record(SealOutcome::Sealed, t0 + Duration::from_millis(12));
    stats.record(SealOutcome::Busy, t0 + Duration::from_millis(20));
    stats.record(SealOutcome::Sealed, t0 + Duration::from_millis(24));

    let line1 = stats.take_status_line(t0 + Duration::from_millis(30)).expect("window 1 line");
    assert_eq!(
        line1,
        "D3D12.X: late-seal (2 s): 4 busy ticks, 2 sealed; longest busy streak 3 ticks (12 ms), current 0 ticks (0 ms)"
    );
    assert_eq!(stats.take_status_line(t0 + Duration::from_millis(40)), None);

    // Ongoing Busy streak spanning two 2 s windows preserves unbroken count & elapsed duration.
    let s0 = t0 + Duration::from_millis(100);
    stats.record(SealOutcome::Busy, s0);
    stats.record(SealOutcome::Busy, s0 + Duration::from_millis(4));
    let line2 = stats.take_status_line(s0 + Duration::from_millis(50)).expect("ongoing window 1");
    assert_eq!(
        line2,
        "D3D12.X: late-seal (2 s): 2 busy ticks, 0 sealed; longest busy streak 2 ticks (50 ms), current 2 ticks (50 ms)"
    );
    stats.record(SealOutcome::Busy, s0 + Duration::from_millis(54));
    let line3 = stats.take_status_line(s0 + Duration::from_millis(120)).expect("ongoing window 2");
    assert_eq!(
        line3,
        "D3D12.X: late-seal (2 s): 1 busy ticks, 0 sealed; longest busy streak 3 ticks (120 ms), current 3 ticks (120 ms)"
    );

    // Non-Busy (`NotDue`) breaks the ongoing streak and records its final count & elapsed duration.
    stats.record(SealOutcome::NotDue, s0 + Duration::from_millis(130));
    let line4 = stats.take_status_line(s0 + Duration::from_millis(200)).expect("final streak window");
    assert_eq!(
        line4,
        "D3D12.X: late-seal (2 s): 0 busy ticks, 0 sealed; longest busy streak 3 ticks (130 ms), current 0 ticks (0 ms)"
    );
    assert_eq!(stats.take_status_line(s0 + Duration::from_millis(210)), None);
}

/// What ends inside a release and comes back through `hold` is gone after a drain or a flush too:
/// before, it went into the open batch after that had been closed.
#[test]
fn what_a_finished_object_ends_is_gone_after_a_drain() {
    for flush in [false, true] {
        let late = Late::default();
        let inner = Slow::hooked(&late);
        late.held.lock().unwrap().push_finished(Dead::OwnedResource(inner.at()));
        unsafe {
            if flush {
                late.flush(Vec::new, Instant::now() + Duration::from_secs(10));
            } else {
                late.drain(Vec::new, true);
            }
        }
        assert!(inner.released().is_some(), "flush: {flush}");
        assert!(late.held.lock().unwrap().is_empty());
    }
}

/// A caller that is short of memory waits its own time for a release that stands on another
/// thread, and then has what was held after it.
#[test]
fn a_flush_waits_its_own_time_for_a_release_that_stands() {
    let late = Late::default();
    let (go, stands) = std::sync::mpsc::channel();
    let (first, second) = (Slow::new(Some(stands)), Slow::new(None));
    late.push(Dead::resource(first.at()));
    late.push(Dead::resource(second.at()));
    std::thread::scope(|s| {
        s.spawn(|| unsafe { late.drain(Vec::new, true) });
        while !first.entered.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        std::thread::sleep(STANDS);
        s.spawn(move || {
            std::thread::sleep(2 * STANDS);
            go.send(()).unwrap();
        });
        unsafe { late.flush(Vec::new, Instant::now() + Duration::from_secs(15)) };
        assert!(second.released().is_some());
    });
}

/// While a release stands on one thread, the others neither pass what was held after it nor wait
/// for it without bound, and a title's Release is left to the thread at once.
#[test]
fn nobody_waits_long_for_a_release_that_stands() {
    let late = Late::default();
    let (go, stands) = std::sync::mpsc::channel();
    let (first, second) = (Slow::new(Some(stands)), Slow::new(None));
    let first_seq = late.push(Dead::resource(first.at()));
    late.push(Dead::resource(second.at()));
    std::thread::scope(|s| {
        s.spawn(|| unsafe {
            late.seal(&Vec::new, true);
            late.release_finished(None);
        });
        while !first.entered.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let me = std::thread::current().id();
        let start = Instant::now();
        unsafe { late.release_finished(None) };
        let waited = start.elapsed();
        let passed = second.released().is_some();
        // (the title's Release of the very object: it returns as well)
        let own = unsafe { late.release_own(first_seq, Vec::new) };
        let in_the_way = late.held.lock().unwrap().in_the_way(me).is_some();
        let what = late.held.lock().unwrap().releasing[0].what();
        let all = start.elapsed();
        go.send(()).unwrap();
        assert!(waited >= STANDS / 2 && all < Duration::from_secs(5), "{waited:?}, {all:?}");
        assert!(!passed, "the second one keeps its turn");
        assert!(!own && in_the_way);
        assert!(what.contains(", 64 KiB, on thread "), "{what}");
    });
    assert!(first.released().unwrap().1 <= second.released().expect("then it goes").1);
    assert!(late.held.lock().unwrap().is_empty());
}

/// A release from inside another on the same thread is left to the thread, and a drain from there
/// returns at once.
#[test]
fn a_release_inside_a_release_waits_for_its_turn() {
    let late = Late::default();
    let me = std::thread::current().id();
    assert!(late.held.lock().unwrap().in_the_way(me).is_none());
    late.held.lock().unwrap().releasing.push(Releasing::new(Entry { seq: 1, dead: Dead::Heap(0x1000) }, true));
    assert!(late.held.lock().unwrap().in_the_way(me).is_some());
    let inner = Slow::new(None);
    late.held.lock().unwrap().push_finished(Dead::resource(inner.at()));
    let start = Instant::now();
    unsafe { late.release_finished(None) };
    assert!(start.elapsed() < STANDS && inner.released().is_none());
    late.held.lock().unwrap().releasing.clear();
    unsafe { late.release_finished(None) };
    assert!(inner.released().is_some());
}

/// Closing a batch takes the open one out (what is released meanwhile is behind later signals),
/// and a batch whose signals failed goes back, in order.
#[test]
fn a_batch_whose_signals_failed_goes_back_in_order() {
    let mut held = Held::default();
    held.push_open(Dead::resource(0x1000));
    let seal = unsafe { held.begin_seal(&[], true) }.expect("a batch to close");
    assert!(held.open.is_empty() && held.sealed.is_empty());
    held.push_open(Dead::resource(0x2000));
    held.end_seal(seal, false);
    assert_eq!(open_deads(&held), vec![Dead::resource(0x1000), Dead::resource(0x2000)], "back, in order");
    assert!(held.sealed.is_empty());
    let seal = unsafe { held.begin_seal(&[], true) }.unwrap();
    held.end_seal(seal, true);
    assert!(held.open.is_empty() && held.sealed.len() == 1);
    assert!(unsafe { held.begin_seal(&[], true) }.is_none(), "nothing open");
}

/// A batch in the middle of its seal still counts as held (a pinned `hold` waits for it), and
/// only one seal runs at a time: the open batch waits for the next one.
#[test]
fn a_seal_in_flight_counts_as_held_and_is_the_only_one() {
    let mut held = Held::default();
    held.push_open(Dead::resource(0x1000));
    let seal = unsafe { held.begin_seal(&[], true) }.unwrap();
    assert!(held.open.is_empty() && held.sealed.is_empty());
    assert!(!held.is_empty(), "the batch in the seal is not lost to is_empty");
    held.push_open(Dead::resource(0x2000));
    assert!(unsafe { held.begin_seal(&[], true) }.is_none(), "no second seal at once");
    assert_eq!(open_deads(&held), vec![Dead::resource(0x2000)], "left open for the next one");
    held.end_seal(seal, true);
    assert!(!held.is_empty());
    let seal = unsafe { held.begin_seal(&[], true) }.expect("free again");
    held.end_seal(seal, true);
    assert!(!seal_due(true, false, true, None) && !seal_due(false, true, true, None));
    assert!(seal_due(false, false, true, Some(Duration::ZERO)));
    assert!(!seal_due(false, false, false, Some(Duration::ZERO)) && seal_due(false, false, false, Some(SEAL_EVERY)));
}

/// An object released while its only queue is preparing to retire stays unsealed while `Pending`,
/// carries the retiring queue's completion mark once installed, stays held while that mark is
/// unreached, and is freed after the mark completes. A failed retirement keeps the batch open, and
/// active snapshot queue references are released via `present::drop_later`.
#[test]
fn retiring_queue_preparing_and_mark_hold_released_object_until_complete() {
    use super::super::present::{self, QueueCompletionTry};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let retiring_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let late = Late::default();
        let obj = Slow::new(None);
        enum Phase {
            Preparing,
            Marked,
        }
        let phase = Mutex::new(Phase::Preparing);
        let snap = || match *phase.lock().unwrap() {
            Phase::Preparing => QueueCompletionTry::Pending,
            Phase::Marked => QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: vec![(retiring_fence.clone(), 1)],
            },
        };

        // Preparing -> Pending: pinned hold gives up after IDLE_WAIT and leaves the batch open.
        let looked = late.hold(obj.at(), true, &snap);
        assert_eq!(looked, Some(true), "Pending snapshot defers pinned release to thread");
        assert!(obj.released().is_none(), "object must not be freed while queue is Preparing");
        {
            let held = late.held.lock().unwrap();
            assert_eq!(open_deads(&held), vec![Dead::resource(obj.at())]);
            assert!(held.sealed.is_empty());
        }
        late.drain(&snap, true);
        assert!(obj.released().is_none(), "drain must leave batch open on Pending");
        assert!(late.held.lock().unwrap().sealed.is_empty());

        // Transition to Mark(1), not yet reached: batch seals with the retiring mark, stays held.
        *phase.lock().unwrap() = Phase::Marked;
        late.drain(&snap, true);
        assert!(obj.released().is_none(), "object must stay held until retiring mark is reached");
        {
            let held = late.held.lock().unwrap();
            assert!(held.open.is_empty());
            assert_eq!(held.sealed.len(), 1);
            assert_eq!(held.sealed[0].marks.len(), 1);
        }
        late.release_finished(None);
        assert!(obj.released().is_none(), "still held before retiring fence completes");

        // Reach the retiring mark: object is freed.
        retiring_fence.Signal(1).unwrap();
        late.release_finished(None);
        assert!(obj.released().is_some(), "object freed once retiring mark completes");
        assert!(late.held.lock().unwrap().is_empty());

        // Failed retirement keeps a new batch open without freeing it.
        let obj2 = Slow::new(None);
        late.push(Dead::resource(obj2.at()));
        late.drain(|| QueueCompletionTry::Failed, true);
        assert!(obj2.released().is_none(), "Failed snapshot must keep batch open");
        assert_eq!(open_deads(&late.held.lock().unwrap()), vec![Dead::resource(obj2.at())]);
        late.drain(|| QueueCompletionTry::Ready { active: Vec::new(), retiring: Vec::new() }, true);
        assert!(obj2.released().is_some());
        assert!(late.held.lock().unwrap().is_empty());

        // Active snapshot queue references go to present::drop_later rather than dropping inline.
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let qraw = queue.as_raw() as usize;
        let _watch = present::watch_test_queue(qraw);
        let obj3 = Slow::new(None);
        late.push(Dead::resource(obj3.at()));
        late.flush(
            || QueueCompletionTry::Ready { active: vec![queue.clone()], retiring: Vec::new() },
            Instant::now() + Duration::from_secs(10),
        );
        assert!(obj3.released().is_some());
        let start = Instant::now();
        while !present::test_was_dropped_by_drop_later(qraw) && start.elapsed() < Duration::from_secs(5) {
            std::thread::yield_now();
        }
        assert!(present::test_was_dropped_by_drop_later(qraw), "snapshot queue ref must drop via drop_later");
        super::super::queue_submit::release(qraw, || 0);
    }
}

/// Detaching the open batch before taking the queue snapshot prevents a queue registered and used
/// concurrently from being omitted from the batch that contains its object; `drain` also takes its
/// snapshot after `release_finished` rather than carrying a stale list across it.
#[test]
fn queue_registered_and_object_pushed_after_batch_start_waits_for_new_queue() {
    use std::sync::atomic::AtomicUsize;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&desc).unwrap();
        let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&desc).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q2.Wait(&gate, 1).unwrap();

        let late = Late::default();
        let r1 = Slow::new(None);
        let r2 = Slow::new(None);
        struct SendQueue(ID3D12CommandQueue);
        unsafe impl Send for SendQueue {}
        struct SendQueues(Mutex<Vec<ID3D12CommandQueue>>);
        unsafe impl Sync for SendQueues {}
        let live_queues = SendQueues(Mutex::new(vec![q1.clone()]));
        late.push(Dead::resource(r1.at()));

        let calls = AtomicUsize::new(0);
        let (in_snap_tx, in_snap_rx) = std::sync::mpsc::channel();
        let (pushed_tx, pushed_rx) = std::sync::mpsc::channel();
        let r2_ptr = r2.at();
        let q2_for_pusher = SendQueue(q2.clone());
        std::thread::scope(|s| {
            let live_ref = &live_queues;
            let late_ref = &late;
            let pusher = s.spawn(move || {
                let q2_owned = q2_for_pusher;
                in_snap_rx.recv().unwrap();
                live_ref.0.lock().unwrap().push(q2_owned.0);
                late_ref.push(Dead::resource(r2_ptr));
                pushed_tx.send(()).unwrap();
            });
            let snap = || {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                let qs = live_queues.0.lock().unwrap().clone();
                if n == 0 {
                    in_snap_tx.send(()).unwrap();
                    pushed_rx.recv().unwrap();
                }
                qs
            };
            // First drain detaches [r1] before snapshot call 0, so r2 (pushed while snap runs)
            // stays in `open` instead of being sealed with only q1.
            late.drain(&snap, true);
            pusher.join().unwrap();

            // Wait for idle q1 to finish r1's batch.
            let q1_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q1.Signal(&q1_done, 1).unwrap();
            let start = Instant::now();
            while q1_done.GetCompletedValue() < 1 && start.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            // Second drain frees r1 and seals r2 against [q1, q2].
            late.drain(&snap, true);
            assert!(r1.released().is_some(), "r1 should complete on idle q1");
            assert!(r2.released().is_none(), "r2 must stay held while q2 is gated");
            // Wait for q1 again to prove r2 is gated on q2, not merely unpolled on q1.
            q1.Signal(&q1_done, 2).unwrap();
            let start = Instant::now();
            while q1_done.GetCompletedValue() < 2 && start.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            late.release_finished(None);
            assert!(r2.released().is_none(), "r2 must remain held after q1 passes while q2 is gated");

            // Release q2's gate: r2 can now finish.
            gate.Signal(1).unwrap();
            let q2_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q2.Signal(&q2_done, 1).unwrap();
            let start = Instant::now();
            while q2_done.GetCompletedValue() < 1 && start.elapsed() < Duration::from_secs(10) {
                std::thread::yield_now();
            }
            late.release_finished(None);
            assert!(r2.released().is_some(), "r2 freed once q2 passes its gate");
            assert!(late.held.lock().unwrap().is_empty());
        });

        // Also verify drain does not carry a pre-release_finished snapshot across an object pushed
        // during release_finished alongside a newly registered gated queue.
        let gate2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q2.Wait(&gate2, 1).unwrap();
        let live2 = std::sync::Arc::new(SendQueues(Mutex::new(vec![q1.clone()])));
        let r3 = Slow::new(None);
        let r3_ptr = r3.at();
        struct OnDrop(Option<Box<dyn FnOnce() + Send>>);
        impl Drop for OnDrop {
            fn drop(&mut self) {
                if let Some(f) = self.0.take() {
                    f();
                }
            }
        }
        let late2 = Late::default();
        let late2_ptr = &late2 as *const Late as usize;
        let q2_send = SendQueue(q2.clone());
        let live2_cb = std::sync::Arc::clone(&live2);
        let trigger: Box<Box<dyn Send>> = Box::new(Box::new(OnDrop(Some(Box::new(move || {
            let q = q2_send;
            live2_cb.0.lock().unwrap().push(q.0);
            (&*(late2_ptr as *const Late)).push(Dead::resource(r3_ptr));
        })))));
        late2.held.lock().unwrap().push_finished(Dead::Object(Box::into_raw(trigger) as usize, "test trigger"));
        late2.drain(|| live2.0.lock().unwrap().clone(), true);
        let q1_done2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q1.Signal(&q1_done2, 1).unwrap();
        let start = Instant::now();
        while q1_done2.GetCompletedValue() < 1 && start.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        late2.release_finished(None);
        assert!(r3.released().is_none(), "object pushed during release_finished must wait for newly registered q2");
        gate2.Signal(1).unwrap();
        let q2_done2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q2.Signal(&q2_done2, 1).unwrap();
        let start = Instant::now();
        while q2_done2.GetCompletedValue() < 1 && start.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        late2.release_finished(None);
        assert!(r3.released().is_some(), "r3 freed once q2 passes gate2");
        assert!(late2.held.lock().unwrap().is_empty());

        for q in [&q1, &q2] {
            super::super::queue_submit::release(q.as_raw() as usize, || 0);
        }
    }
}

/// `Late::flush` respects its deadline when another thread holds a queue's submit lease, still
/// releases anything already sealed and complete, and seals the open batch once the lease clears.
#[test]
fn flush_returns_at_deadline_when_queue_lease_is_held() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let qraw = queue.as_raw() as usize;
        let done_fence: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
        let late = Late::default();
        let already_sealed = Slow::new(None);
        let open_obj = Slow::new(None);
        {
            let mut held = late.held.lock().unwrap();
            let seq = held.alloc_seq();
            held.sealed.push_back(Batch {
                dead: vec![Entry { seq, dead: Dead::resource(already_sealed.at()) }],
                marks: vec![(done_fence, 1)],
            });
        }
        late.push(Dead::resource(open_obj.at()));

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let limit = Duration::from_millis(80);
        let elapsed = std::thread::scope(|s| {
            let holder = s.spawn(move || {
                super::super::queue_submit::with(qraw, || {
                    entered_tx.send(()).unwrap();
                    let _ = release_rx.recv_timeout(Duration::from_secs(5));
                });
            });
            entered_rx.recv().unwrap();
            let start = Instant::now();
            late.flush(|| vec![queue.clone()], start + limit);
            let elapsed = start.elapsed();
            let _ = release_tx.send(());
            holder.join().unwrap();
            elapsed
        });

        assert!(
            elapsed >= limit / 2 && elapsed < Duration::from_secs(2),
            "flush must respect its deadline when a queue lease is busy (elapsed={elapsed:?})"
        );
        assert!(already_sealed.released().is_some(), "already-sealed completed batch must still be freed");
        assert!(open_obj.released().is_none(), "open batch stays held while lease prevented sealing");

        late.flush(|| vec![queue.clone()], Instant::now() + Duration::from_secs(10));
        assert!(open_obj.released().is_some(), "open batch frees once the lease is released");
        assert!(late.held.lock().unwrap().is_empty());
        super::super::queue_submit::release(qraw, || 0);
    }
}

/// If `Late::flush` observes `SealOutcome::InProgress` and the other seal finishes before `flush`
/// re-locks `held`, `flush` must retry sealing instead of leaving the open batch unsealed.
#[test]
fn flush_retries_when_in_progress_seal_finishes_before_relock() {
    let late = Late::default();
    let r1 = Slow::new(None);
    let r2 = Slow::new(None);
    late.push(Dead::resource(r1.at()));
    let TakeForSeal::Taken(taken) = late.held.lock().unwrap().take_for_seal(true) else {
        panic!("expected first batch to be taken for seal");
    };
    late.push(Dead::resource(r2.at()));

    let mut pending_taken = Some(taken);
    let mut saw_in_progress = false;
    unsafe {
        late.flush_with_hook(Vec::new, Instant::now() + Duration::from_secs(5), |outcome| {
            if outcome == SealOutcome::InProgress {
                saw_in_progress = true;
                if let Some(t) = pending_taken.take() {
                    late.held.lock().unwrap().commit_seal(t, Vec::new());
                    late.ended.notify_all();
                }
            }
        });
    }

    assert!(saw_in_progress, "test must exercise the InProgress -> unlocked finish race");
    assert!(r1.released().is_some(), "already-sealing batch must finish");
    assert!(r2.released().is_some(), "open batch must be sealed and released after retry");
    assert!(late.held.lock().unwrap().is_empty());

    // Also cover the case with NO second open batch: A detaches the sole batch (`open` is now
    // empty while `sealing = true`), `flush` must see `InProgress` (not `NotDue`), and if A aborts
    // and restores the batch before `flush` re-locks `held`, `flush` retries and seals it.
    let r3 = Slow::new(None);
    late.push(Dead::resource(r3.at()));
    let TakeForSeal::Taken(sole_taken) = late.held.lock().unwrap().take_for_seal(true) else {
        panic!("expected sole batch to be taken for seal");
    };
    assert!(late.held.lock().unwrap().open.is_empty());
    let mut pending_abort = Some(sole_taken);
    let mut saw_in_progress_on_empty_open = false;
    unsafe {
        late.flush_with_hook(Vec::new, Instant::now() + Duration::from_secs(5), |outcome| {
            if outcome == SealOutcome::InProgress {
                saw_in_progress_on_empty_open = true;
                if let Some(t) = pending_abort.take() {
                    late.held.lock().unwrap().abort_seal(t);
                    late.ended.notify_all();
                }
            }
        });
    }
    assert!(saw_in_progress_on_empty_open, "sealing must take priority over empty open in take_for_seal");
    assert!(r3.released().is_some(), "aborted sole batch must be retried, sealed, and released by flush");
    assert!(late.held.lock().unwrap().is_empty());
}

/// A caller that needs everything gone (`drain` with `seal_now`) comes while another thread closes the
/// batch: what that thread took out goes before `drain` returns, and so does what it puts back. The other
/// thread ends its seal before `drain` waits, or while it does.
#[test]
fn a_drain_waits_for_the_batch_another_thread_is_closing() {
    for (commit, while_it_waits) in [(true, false), (false, false), (true, true), (false, true)] {
        let late = Late::default();
        let (taken_out, open) = (Slow::new(None), Slow::new(None));
        late.push(Dead::resource(taken_out.at()));
        let TakeForSeal::Taken(taken) = late.held.lock().unwrap().take_for_seal(true) else {
            panic!("the batch is there to be taken");
        };
        late.push(Dead::resource(open.at()));
        let end_seal = move |held: &mut Held, taken| if commit { held.commit_seal(taken, Vec::new()) } else { held.abort_seal(taken) };
        let mut seen = 0;
        std::thread::scope(|s| {
            let mut taken = Some(taken);
            let late = &late;
            let hook = || {
                seen += 1;
                let Some(taken) = taken.take() else { return };
                if while_it_waits {
                    s.spawn(move || {
                        end_seal(&mut late.held.lock().unwrap(), taken);
                        late.ended.notify_all();
                    });
                } else {
                    end_seal(&mut late.held.lock().unwrap(), taken);
                    late.ended.notify_all();
                }
            };
            unsafe { late.drain_with_hook(Vec::new, true, Duration::from_secs(60), hook) };
        });
        assert!(seen > 0, "drain came while the batch was being closed");
        assert!(taken_out.released().is_some(), "the batch in the seal (committed: {commit}, while it waits: {while_it_waits})");
        assert!(open.released().is_some(), "the open batch behind it (committed: {commit}, while it waits: {while_it_waits})");
        assert!(late.held.lock().unwrap().is_empty());
    }
}

/// ... but a seal that never ends (its thread waits for the caller's submit lease) does not hold it for ever,
/// and a look without `seal_now` does not wait at all.
#[test]
fn a_drain_does_not_wait_for_ever_for_a_batch_being_closed() {
    let late = Late::default();
    let obj = Slow::new(None);
    late.push(Dead::resource(obj.at()));
    let TakeForSeal::Taken(taken) = late.held.lock().unwrap().take_for_seal(true) else {
        panic!("the batch is there to be taken");
    };
    let mut waits = 0;
    unsafe { late.drain_with_hook(Vec::new, false, Duration::from_secs(60), || waits += 1) };
    assert_eq!(waits, 0, "no wait without seal_now");
    let (start, limit) = (Instant::now(), Duration::from_millis(20));
    unsafe { late.drain_with_hook(Vec::new, true, limit, || waits += 1) };
    assert!(waits > 0 && start.elapsed() >= limit, "it waited for the seal");
    assert!(obj.released().is_none(), "not before the seal says what it waits for");
    late.held.lock().unwrap().commit_seal(taken, Vec::new());
    unsafe { late.drain(Vec::new, true) };
    assert!(obj.released().is_some());
}

/// Allocating the first fence for a newly seen queue in `Late::seal_inner` must run with `held`
/// unlocked under the `sealing` token; a fence creation failure restores the detached batch cleanly.
#[test]
fn seal_creates_new_queue_fence_with_held_unlocked() {
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let late = Late::default();
        let r = Slow::new(None);
        late.push(Dead::resource(r.at()));

        let mut held_free_on_fail = false;
        let outcome = late.seal_inner_with(&|| vec![queue.clone()], true, true, |_| {
            held_free_on_fail = late.held.try_lock().is_ok();
            None
        });
        assert_eq!(outcome, SealOutcome::Failed);
        assert!(held_free_on_fail, "Late::held must be unlocked while allocating a new queue fence");
        assert!(!late.held.lock().unwrap().sealing);
        assert_eq!(open_deads(&late.held.lock().unwrap()), vec![Dead::resource(r.at())]);

        let mut held_free_on_ok = false;
        let outcome = late.seal_inner_with(&|| vec![queue.clone()], true, true, |q| {
            held_free_on_ok = late.held.try_lock().is_ok();
            make_queue_fence(q)
        });
        assert_eq!(outcome, SealOutcome::Sealed);
        assert!(held_free_on_ok, "Late::held must be unlocked on successful new queue fence creation");

        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        late.drain(|| vec![queue.clone()], true);
        assert!(r.released().is_some());
        assert!(late.held.lock().unwrap().is_empty());

        super::super::queue_submit::release(queue.as_raw() as usize, || 0);
    }
}

/// Signal a gated test fence and release queue_submit state on every exit path (including panic).
struct TestGateGuard {
    gate: ID3D12Fence,
    qraw: usize,
}

impl Drop for TestGateGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = self.gate.Signal(1);
            super::super::queue_submit::release(self.qraw, || 0);
        }
    }
}

/// A resource with shared-heap views moves through Stage 1 (null views) into Stage 2 (fresh
/// snapshot + marks on all queues) together with its backing resource as one retirement item, and
/// any heap enqueued behind it waits until Stage 2 finishes so release order is strictly
/// null views -> placeholder -> backing -> heap with bytes accounted throughout.
#[test]
fn nulled_resource_backing_and_heap_wait_for_stage2_in_order() {
    use std::sync::Arc;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let _guard = TestGateGuard { gate: gate.clone(), qraw: queue.as_raw() as usize };

        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let placeholder = Slow::tagged("placeholder", Arc::clone(&log));
        let backing = Slow::tagged("backing", Arc::clone(&log));
        let heap = Slow::tagged("heap", Arc::clone(&log));
        let p_addr = placeholder.at();
        let b_addr = backing.at();
        let h_addr = heap.at();
        let dev_key = dev.as_raw() as usize;

        let nulled_once = std::sync::atomic::AtomicBool::new(false);
        let null_log = Arc::clone(&log);
        let late = Late::with_null_views(move |res| {
            if res == p_addr && !nulled_once.swap(true, Ordering::SeqCst) {
                null_log.lock().unwrap().push("null_views");
                1
            } else {
                0
            }
        });

        // Hold placeholder + backing as one retirement item, followed by a backing heap.
        let p_bytes = 4096u64;
        let b_bytes = 1u64 << 20;
        let h_bytes = 2u64 << 20;
        let _ = late.hold_entry(p_addr, Some(b_addr), false, [(dev_key, p_bytes), (dev_key, b_bytes)], || vec![queue.clone()]);
        late.push_bytes(Dead::Heap(h_addr), dev_key, h_bytes);
        assert_eq!(late.held.lock().unwrap().bytes_by_dev.get(&dev_key).copied(), Some(p_bytes + b_bytes + h_bytes));

        // 1. Seal Stage 1 on `queue` and let Stage 1 marks pass.
        assert_eq!(late.seal(&|| vec![queue.clone()], true), SealOutcome::Sealed);
        let s1_drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&s1_drain, 1).unwrap();
        s1_drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();

        // 2. Submit gated work on `queue` AFTER Seal 1 (before Stage 1 nulls views).
        queue.Wait(&gate, 1).unwrap();

        // 3. Stage 1 runs: views are nulled, item moves to Stage 2 in `open`, and placeholder,
        //    backing, and heap all remain alive with full byte accounting intact.
        assert!(late.release_finished(None), "Stage 1 must defer nulled item to Stage 2");
        assert_eq!(*log.lock().unwrap(), vec!["null_views"]);
        assert!(placeholder.released().is_none(), "placeholder must survive until Stage 2 completes");
        assert!(backing.released().is_none(), "backing must stay paired with placeholder through Stage 2");
        assert!(heap.released().is_none(), "heap enqueued after placeholder must wait for Stage 2");
        {
            let held = late.held.lock().unwrap();
            assert!(!held.is_empty());
            assert!(held.waits_resource(p_addr));
            assert_eq!(
                open_deads(&held),
                vec![Dead::Resource { res: p_addr, backing: Some(b_addr), stage: ResourceStage::AfterNull }]
            );
            assert_eq!(held.bytes_by_dev.get(&dev_key).copied(), Some(p_bytes + b_bytes + h_bytes));
        }

        // 4. Seal Stage 2 behind the gated queue and flush with a short deadline: nothing frees early.
        late.drain(|| vec![queue.clone()], true);
        late.flush(|| vec![queue.clone()], Instant::now() + Duration::from_millis(25));
        assert!(placeholder.released().is_none());
        assert!(backing.released().is_none());
        assert!(heap.released().is_none());
        assert!(late.held.lock().unwrap().waits_resource(p_addr));
        assert_eq!(late.held.lock().unwrap().bytes_by_dev.get(&dev_key).copied(), Some(p_bytes + b_bytes + h_bytes));

        // 5. Unblock the post-seal work and drain `queue`: Stage 2 frees placeholder -> backing -> heap.
        gate.Signal(1).unwrap();
        let s2_drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&s2_drain, 1).unwrap();
        s2_drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        late.release_finished(None);

        assert!(placeholder.released().is_some());
        assert!(backing.released().is_some());
        assert!(heap.released().is_some());
        assert_eq!(*log.lock().unwrap(), vec!["null_views", "placeholder", "backing", "heap"]);
        assert!(late.held.lock().unwrap().is_empty());
        assert!(!late.held.lock().unwrap().waits_resource(p_addr));
        assert_eq!(late.held.lock().unwrap().bytes_by_dev.get(&dev_key).copied(), None);
    }
}

/// `release_own` fast path (`hold_entry` with `pinned = true`) releases objects without views at
/// once, reports released for nulled objects only after Stage 2 completes, and defers to the
/// thread when Stage 2 hits a busy/gated queue.
#[test]
fn stage2_counts_in_release_own_fast_path_until_real_release() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let _guard = TestGateGuard { gate: gate.clone(), qraw: queue.as_raw() as usize };

        // A. No views nulled -> goes at once in Stage 1 (placeholder then backing).
        let log_a = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let pa = Slow::tagged("p_a", Arc::clone(&log_a));
        let ba = Slow::tagged("b_a", Arc::clone(&log_a));
        let late_a = Late::with_null_views(|_| 0);
        assert_eq!(late_a.hold_entry(pa.at(), Some(ba.at()), true, [(0, 0), (0, 0)], Vec::new), None);
        assert_eq!(*log_a.lock().unwrap(), vec!["p_a", "b_a"]);
        assert!(late_a.held.lock().unwrap().is_empty());

        // B. Views nulled + idle/empty queues -> completes Stage 1 and Stage 2 before returning None.
        let log_b = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let pb = Slow::tagged("p_b", Arc::clone(&log_b));
        let bb = Slow::tagged("b_b", Arc::clone(&log_b));
        let pb_addr = pb.at();
        let nulled_b = std::sync::atomic::AtomicBool::new(false);
        let log_b_cb = Arc::clone(&log_b);
        let late_b = Late::with_null_views(move |r| {
            if r == pb_addr && !nulled_b.swap(true, Ordering::SeqCst) {
                log_b_cb.lock().unwrap().push("null_b");
                1
            } else {
                0
            }
        });
        assert_eq!(late_b.hold_entry(pb_addr, Some(bb.at()), true, [(0, 0), (0, 0)], Vec::new), None);
        assert_eq!(*log_b.lock().unwrap(), vec!["null_b", "p_b", "b_b"]);
        assert!(late_b.held.lock().unwrap().is_empty());

        // C. Views nulled + queue becomes gated before Stage 2 snapshot -> `hold_entry` must NOT
        //    claim release; it leaves Stage 2 held until the queue passes the gate.
        queue.Wait(&gate, 1).unwrap();
        let log_c = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let pc = Slow::tagged("p_c", Arc::clone(&log_c));
        let bc = Slow::tagged("b_c", Arc::clone(&log_c));
        let pc_addr = pc.at();
        let nulled_c = std::sync::atomic::AtomicBool::new(false);
        let log_c_cb = Arc::clone(&log_c);
        let late_c = Late::with_null_views(move |r| {
            if r == pc_addr && !nulled_c.swap(true, Ordering::SeqCst) {
                log_c_cb.lock().unwrap().push("null_c");
                1
            } else {
                0
            }
        });
        let snap_calls = AtomicUsize::new(0);
        let looked = late_c.hold_entry(pc_addr, Some(bc.at()), true, [(0x1234, 8192), (0, 0)], || {
            if snap_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Vec::new()
            } else {
                vec![queue.clone()]
            }
        });
        assert_eq!(looked, Some(true), "gated Stage 2 must defer to thread rather than claiming release");
        assert_eq!(*log_c.lock().unwrap(), vec!["null_c"]);
        assert!(pc.released().is_none() && bc.released().is_none());
        assert!(late_c.held.lock().unwrap().waits_resource(pc_addr));
        assert_eq!(late_c.held.lock().unwrap().bytes_by_dev.get(&0x1234).copied(), Some(8192));

        gate.Signal(1).unwrap();
        late_c.flush(|| vec![queue.clone()], Instant::now() + Duration::from_secs(5));
        assert_eq!(*log_c.lock().unwrap(), vec!["null_c", "p_c", "b_c"]);
        assert!(late_c.held.lock().unwrap().is_empty());
        assert_eq!(late_c.held.lock().unwrap().bytes_by_dev.get(&0x1234).copied(), None);
    }
}

/// Stage 2 respects retiring-queue transitions (`Preparing` -> `Failed` -> `Mark` -> swept) with
/// no timeout releasing unproven items, and formats stall diagnostics with stage, bytes, and queue.
#[test]
fn stage2_respects_retiring_queue_states_and_logs_stall_without_timeout() {
    use super::super::present::QueueId;
    use std::sync::Arc;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let retiring_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let placeholder = Slow::tagged("placeholder", Arc::clone(&log));
        let backing = Slow::tagged("backing", Arc::clone(&log));
        let heap = Slow::tagged("heap", Arc::clone(&log));
        let p_addr = placeholder.at();
        let b_addr = backing.at();
        let h_addr = heap.at();
        let dev_key = dev.as_raw() as usize;

        let nulled_once = std::sync::atomic::AtomicBool::new(false);
        let null_log = Arc::clone(&log);
        let late = Late::with_null_views(move |r| {
            if r == p_addr && !nulled_once.swap(true, Ordering::SeqCst) {
                null_log.lock().unwrap().push("null_views");
                1
            } else {
                0
            }
        });

        let _ = late.hold_entry(p_addr, Some(b_addr), false, [(dev_key, 4096), (dev_key, 65536)], Vec::new);
        late.push_bytes(Dead::Heap(h_addr), dev_key, 131072);

        // Stage 1 completes on an initially ready snapshot and queues Stage 2 into `open`.
        assert_eq!(late.seal(&Vec::new, true), SealOutcome::Sealed);
        assert!(late.release_finished(None));
        assert_eq!(*log.lock().unwrap(), vec!["null_views"]);
        assert!(placeholder.released().is_none() && backing.released().is_none() && heap.released().is_none());

        let qid = QueueId::for_test(0xBEEF);

        // 1. Retiring queue in Preparing: flush/drain never release without completion proof.
        late.flush(|| QueueSnapshot::Pending(Some(qid)), Instant::now() + Duration::from_millis(25));
        assert!(placeholder.released().is_none() && backing.released().is_none() && heap.released().is_none());
        assert!(late.held.lock().unwrap().waits_resource(p_addr));
        {
            let mut held = late.held.lock().unwrap();
            let note = held.note_stall(false, Some(qid), Instant::now() + STALL_LOG_AFTER + Duration::from_millis(10));
            let msg = note.expect("stall diagnostic after STALL_LOG_AFTER");
            assert!(msg.contains("stage1+stage2") || msg.contains("stage2"), "{msg}");
            assert!(msg.contains("196 KiB"), "expected total held KiB in {msg}");
            assert!(msg.contains("0xbeef"), "expected blocking queue id in {msg}");
            assert!(msg.contains("Preparing"), "{msg}");
        }

        // 2. Retiring queue Failed: stays held and logs failure with stage, bytes, and queue.
        late.flush(|| QueueSnapshot::Failed(Some(qid)), Instant::now() + Duration::from_millis(25));
        assert!(placeholder.released().is_none() && backing.released().is_none() && heap.released().is_none());
        {
            let held = late.held.lock().unwrap();
            assert!(held.stall.as_ref().is_some_and(|s| s.failed && s.logged && s.queue == Some(qid)));
        }

        // 3. Retiring queue installs Mark(1): Stage 2 seals with it and waits until signalled.
        late.drain(|| QueueSnapshot::Ready { active: Vec::new(), retiring: vec![(retiring_fence.clone(), 1)] }, true);
        assert!(placeholder.released().is_none() && backing.released().is_none() && heap.released().is_none());
        assert!(late.held.lock().unwrap().stall.is_none(), "successful seal clears stall state");
        retiring_fence.Signal(1).unwrap();
        late.release_finished(None);
        assert_eq!(*log.lock().unwrap(), vec!["null_views", "placeholder", "backing", "heap"]);
        assert!(late.held.lock().unwrap().is_empty());

        // 4. Swept retiring queue (absent from snapshot): a subsequent Stage 2 completes cleanly.
        let p2 = Slow::new(None);
        let p2_addr = p2.at();
        let n2 = std::sync::atomic::AtomicBool::new(false);
        let late2 = Late::with_null_views(move |r| usize::from(r == p2_addr && !n2.swap(true, Ordering::SeqCst)));
        late2.push(Dead::resource(p2_addr));
        late2.drain(|| QueueSnapshot::Ready { active: Vec::new(), retiring: Vec::new() }, true);
        assert!(p2.released().is_some());
        assert!(late2.held.lock().unwrap().is_empty());
    }
}

/// End-to-end check on the real `console_heap::resource_gone` / `real::resource_ending` wiring
/// (isolated child process so `console_heap::GLOBAL` is untouched in the main test runner):
/// a resource noted in the shared view heap nulls its view in Stage 1 and keeps both placeholder
/// and backing alive until work submitted after Seal 1 finishes on the GPU.
#[test]
fn real_shared_heap_view_holds_resource_and_backing_through_stage2() {
    const CHILD: &str = "UCL_TEST_LATE_STAGE2_REAL_VIEW_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::real_shared_heap_view_holds_resource_and_backing_through_stage2",
            CHILD,
            "real shared-heap Stage 2 child test failed",
        );
        return;
    }
    use std::sync::Arc;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let _guard = TestGateGuard { gate: gate.clone(), qraw: queue.as_raw() as usize };

        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let placeholder = Slow::tagged("placeholder", Arc::clone(&log));
        let backing = Slow::tagged("backing", Arc::clone(&log));
        let p_addr = placeholder.at();
        let b_addr = backing.at();
        let Some(slot_idx) = super::super::console_heap::note_test_shared_view(&dev, p_addr) else {
            crate::gpu::recomp::runner::child_skip("shared descriptor heap unavailable");
        };
        assert_eq!(super::super::console_heap::test_shared_view_name(slot_idx), p_addr);

        let late = Late::default();
        let _ = late.hold_entry(p_addr, Some(b_addr), false, [(0, 0), (0, 0)], || vec![queue.clone()]);
        assert_eq!(late.seal(&|| vec![queue.clone()], true), SealOutcome::Sealed);
        let s1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&s1, 1).unwrap();
        s1.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();

        // Work submitted after Seal 1 stays behind `gate`.
        queue.Wait(&gate, 1).unwrap();

        // Stage 1 runs real `resource_ending` -> `console_heap::resource_gone` -> `fill_nulls`.
        assert!(late.release_finished(None));
        assert_eq!(super::super::console_heap::test_shared_view_name(slot_idx), super::super::console_heap::GONE);
        assert!(placeholder.released().is_none(), "real nulled view must hold placeholder for Stage 2");
        assert!(backing.released().is_none(), "real nulled view must hold backing for Stage 2");

        // Seal Stage 2 on the gated queue: still alive while gated.
        late.drain(|| vec![queue.clone()], true);
        assert!(placeholder.released().is_none() && backing.released().is_none());

        gate.Signal(1).unwrap();
        let s2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&s2, 1).unwrap();
        s2.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        late.release_finished(None);
        assert_eq!(*log.lock().unwrap(), vec!["placeholder", "backing"]);
        assert!(late.held.lock().unwrap().is_empty());
    }
}

/// If a delayed copy publishes another live shared-heap view after Stage 2 is queued and a later
/// GPU list can read it, the `AfterNull` sweep nulling that view must keep the same retirement
/// item (placeholder + backing), its tracked bytes, and any dependent heap alive behind fresh
/// queue marks until that later list completes.
#[test]
fn late_published_view_after_stage2_seal_defers_final_release_until_later_mark() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let _guard = TestGateGuard { gate: gate.clone(), qraw: queue.as_raw() as usize };

        let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let placeholder = Slow::tagged("placeholder", Arc::clone(&log));
        let backing = Slow::tagged("backing", Arc::clone(&log));
        let heap = Slow::tagged("heap", Arc::clone(&log));
        let p_addr = placeholder.at();
        let b_addr = backing.at();
        let h_addr = heap.at();
        let dev_key = dev.as_raw() as usize;

        // First call nulls the original view; after Stage 2 is queued, a delayed copy publishes a
        // second view that the AfterNull sweep finds and nulls; third call sees 0 views.
        let published_late = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sweep_count = Arc::new(AtomicUsize::new(0));
        let null_log = Arc::clone(&log);
        let pub_cb = Arc::clone(&published_late);
        let sweep_cb = Arc::clone(&sweep_count);
        let late = Late::with_null_views(move |res| {
            if res != p_addr {
                return 0;
            }
            match sweep_cb.fetch_add(1, Ordering::SeqCst) {
                0 => {
                    null_log.lock().unwrap().push("null_initial");
                    1
                }
                1 if pub_cb.swap(false, Ordering::SeqCst) => {
                    null_log.lock().unwrap().push("null_late_copy");
                    1
                }
                _ => 0,
            }
        });

        let total_bytes = 4096u64 + (1 << 20) + (2 << 20);
        let _ = late.hold_entry(p_addr, Some(b_addr), false, [(dev_key, 4096), (dev_key, 1 << 20)], || vec![queue.clone()]);
        late.push_bytes(Dead::Heap(h_addr), dev_key, 2 << 20);

        // 1. Seal Stage 1 and complete it -> nulls initial view, queues Stage 2 in `open`.
        assert_eq!(late.seal(&|| vec![queue.clone()], true), SealOutcome::Sealed);
        let f1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&f1, 1).unwrap();
        f1.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(late.release_finished(None));
        assert_eq!(*log.lock().unwrap(), vec!["null_initial"]);

        // 2. Seal Stage 2 on `queue` and let Stage 2's mark complete; meanwhile a delayed copy
        //    publishes the pre-null source view and a later list is submitted behind `gate`.
        assert_eq!(late.seal(&|| vec![queue.clone()], true), SealOutcome::Sealed);
        published_late.store(true, Ordering::SeqCst);
        let f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&f2, 1).unwrap();
        f2.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        queue.Wait(&gate, 1).unwrap();

        // 3. Stage 2 sweep finds and nulls the late-published view: it MUST re-defer behind fresh
        //    marks rather than freeing placeholder/backing/heap while the gated list is in flight.
        assert!(late.release_finished(None), "positive AfterNull sweep must defer again behind fresh marks");
        assert_eq!(*log.lock().unwrap(), vec!["null_initial", "null_late_copy"]);
        assert!(placeholder.released().is_none(), "placeholder must survive positive AfterNull sweep");
        assert!(backing.released().is_none(), "backing must survive positive AfterNull sweep");
        assert!(heap.released().is_none(), "dependent heap must survive positive AfterNull sweep");
        {
            let held = late.held.lock().unwrap();
            assert!(held.waits_resource(p_addr));
            assert_eq!(held.bytes_by_dev.get(&dev_key).copied(), Some(total_bytes));
            assert_eq!(
                open_deads(&held),
                vec![Dead::Resource { res: p_addr, backing: Some(b_addr), stage: ResourceStage::AfterNull }]
            );
        }

        // 4. Seal fresh marks on the gated queue: still alive while gated.
        late.drain(|| vec![queue.clone()], true);
        late.flush(|| vec![queue.clone()], Instant::now() + Duration::from_millis(25));
        assert!(placeholder.released().is_none() && backing.released().is_none() && heap.released().is_none());

        // 5. Release the gate and drain: sweep sees 0 remaining views and disposes in strict order.
        gate.Signal(1).unwrap();
        let f3: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&f3, 1).unwrap();
        f3.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        late.release_finished(None);
        assert_eq!(*log.lock().unwrap(), vec!["null_initial", "null_late_copy", "placeholder", "backing", "heap"]);
        assert!(late.held.lock().unwrap().is_empty());
        assert_eq!(late.held.lock().unwrap().bytes_by_dev.get(&dev_key).copied(), None);
    }
}

#[test]
fn hold_pipeline_forgets_dred_name_when_late_release_is_disabled() {
    use std::sync::atomic::AtomicU32;

    const CHILD: &str = "UCL_TEST_LATE_RELEASE_FORGET_PSO_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::hold_pipeline_forgets_dred_name_when_late_release_is_disabled",
            CHILD,
            "late_release forget_pso child failed",
        );
    }

    #[repr(C)]
    struct FakePso {
        _vt: *const usize,
        released: AtomicU32,
    }
    unsafe extern "system" fn add_ref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        (*(this as *const FakePso)).released.fetch_add(1, Ordering::AcqRel);
        0
    }
    let vt = [0usize, add_ref as usize, release as usize];

    std::env::set_var("UCL_LATE_RELEASE", "0");
    std::env::set_var("UCL_DRED", "1");
    std::env::set_var("UCL_DRED_EI", "1");
    assert!(!enabled(), "UCL_LATE_RELEASE=0 must disable deferred release");

    let fake = FakePso { _vt: vt.as_ptr(), released: AtomicU32::new(0) };
    let p = (&fake as *const FakePso) as usize;
    super::super::dred::name(p, "ucl two-pass compute of ms test");
    assert_eq!(super::super::dred::label_of(p).as_deref(), Some("ucl two-pass compute of ms test"));
    hold_pipeline(p);
    assert_eq!(fake.released.load(Ordering::Acquire), 1, "UCL_LATE_RELEASE=0 must release immediately");
    assert_eq!(super::super::dred::label_of(p), None, "DRED label must be forgotten before reuse of p");
}

/// `release_pipeline_now` clears `LIVE_NATIVE_PSOS` before calling native `Release` for
/// un-adopted UCL-owned pipelines (such as `TwoPassPso.compute`), while leaving adopted
/// pipelines to `pso_release` so a non-final `Release` does not drop their live entry early.
#[test]
fn release_pipeline_now_clears_live_pso_for_unadopted_but_not_adopted_non_final() {
    use std::sync::atomic::{AtomicBool, AtomicU32};
    use super::super::real::NativePsoKind;

    #[repr(C)]
    struct FakePso {
        vt: *const usize,
        refs: AtomicU32,
        saw_cleared_at_release: AtomicBool,
    }
    unsafe extern "system" fn qi(_: *mut c_void, _: *const windows::core::GUID, ppv: *mut *mut c_void) -> windows::core::HRESULT {
        if !ppv.is_null() {
            *ppv = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakePso)).refs.fetch_add(1, Ordering::SeqCst) + 1
    }
    unsafe extern "system" fn release_unadopted(this: *mut c_void) -> u32 {
        let f = &*(this as *const FakePso);
        let addr = this as usize;
        f.saw_cleared_at_release.store(super::super::real::live_pso_entry_for_test(addr).is_none(), Ordering::SeqCst);
        let n = f.refs.fetch_sub(1, Ordering::SeqCst) - 1;
        if n == 0 {
            // Simulate immediate address reuse right as the native object dies.
            super::super::real::note_live_pso_for_test(addr, NativePsoKind::Compute, 777);
        }
        n
    }
    unsafe extern "system" fn release_adopted(this: *mut c_void) -> u32 {
        (*(this as *const FakePso)).refs.fetch_sub(1, Ordering::SeqCst) - 1
    }

    // 1. Un-adopted pipeline (TwoPassPso.compute): release_pipeline_now forgets before Release.
    let unadopted_vt = [qi as usize, add_ref as usize, release_unadopted as usize];
    let unadopted = Box::new(FakePso {
        vt: unadopted_vt.as_ptr(),
        refs: AtomicU32::new(1),
        saw_cleared_at_release: AtomicBool::new(false),
    });
    let up = &*unadopted as *const FakePso as usize;
    assert!(!unsafe { super::super::real::is_adopted(up as *mut c_void) });
    super::super::real::note_live_pso_for_test(up, NativePsoKind::TwoPassCompute, 4321);
    release_pipeline_now(up);
    assert_eq!(unadopted.refs.load(Ordering::SeqCst), 0);
    assert!(
        unadopted.saw_cleared_at_release.load(Ordering::SeqCst),
        "un-adopted pipeline must clear LIVE_NATIVE_PSOS before native Release"
    );
    assert_eq!(
        super::super::real::live_pso_entry_for_test(up),
        Some((NativePsoKind::Compute, 777)),
        "address reused during Release must keep its new entry"
    );
    super::super::real::forget_live_pso(up);

    // 2. Adopted pipeline with 2 refs: non-final release_pipeline_now keeps LIVE_NATIVE_PSOS;
    // final release_pipeline_now clears it via pso_release.
    let mut orig = [0usize; 12];
    orig[0] = qi as usize;
    orig[1] = add_ref as usize;
    orig[2] = release_adopted as usize;
    let adopted = Box::new(FakePso {
        vt: orig.as_ptr(),
        refs: AtomicU32::new(2),
        saw_cleared_at_release: AtomicBool::new(false),
    });
    let ap = &*adopted as *const FakePso as usize;
    unsafe { super::super::real::adopt_pipeline_for_test(ap as *mut c_void) };
    assert!(unsafe { super::super::real::is_adopted(ap as *mut c_void) });
    super::super::real::note_live_pso_for_test(ap, NativePsoKind::TwoPassMesh, 2048);

    release_pipeline_now(ap);
    assert_eq!(adopted.refs.load(Ordering::SeqCst), 1);
    assert_eq!(
        super::super::real::live_pso_entry_for_test(ap),
        Some((NativePsoKind::TwoPassMesh, 2048)),
        "adopted non-final Release must not clear LIVE_NATIVE_PSOS prematurely"
    );

    release_pipeline_now(ap);
    assert_eq!(adopted.refs.load(Ordering::SeqCst), 0);
    assert_eq!(
        super::super::real::live_pso_entry_for_test(ap),
        None,
        "adopted final Release must clear LIVE_NATIVE_PSOS through pso_release"
    );
}

/// `release_wait_cap` and `Late::flush_bounded` honor `hard_deadline` and `until` even when
/// another thread is standing inside an active `listed` release (`STANDS = 100 ms`), so
/// latency-capped `local-only` VRAM pressure reclaim cannot bypass its 45 ms cap.
#[test]
fn flush_bounded_never_waits_for_stands_past_hard_deadline() {
    let t0 = Instant::now();
    let stands = t0 + STANDS;
    let dl = t0 + Duration::from_millis(20);
    let zero_until = t0;
    let short_until = t0 + Duration::from_millis(5);
    let long_until = t0 + Duration::from_millis(50);

    // With a hard deadline: never extend to `stands` (100 ms) or past `dl` / `until`.
    assert_eq!(release_wait_cap(stands, Some(zero_until), Some(dl)), zero_until);
    assert_eq!(release_wait_cap(stands, Some(short_until), Some(dl)), short_until);
    assert_eq!(release_wait_cap(stands, Some(long_until), Some(dl)), dl);
    assert_eq!(release_wait_cap(stands, None, Some(dl)), dl);

    // Without a hard deadline (normal OOM/drain): preserve existing `STANDS` semantics.
    assert_eq!(release_wait_cap(stands, Some(short_until), None), stands);
    assert_eq!(release_wait_cap(stands, Some(t0 + 2 * STANDS), None), t0 + 2 * STANDS);
    assert_eq!(release_wait_cap(stands, None, None), stands);

    // End-to-end: while another thread stands inside a listed release, a zero-wait bounded flush
    // under a 15 ms hard deadline returns immediately (< STANDS/2) without bypassing `second`.
    let late = Late::default();
    let (go, block_first) = std::sync::mpsc::channel();
    let (first, second) = (Slow::new(Some(block_first)), Slow::new(None));
    late.push(Dead::resource(first.at()));
    late.push(Dead::resource(second.at()));
    std::thread::scope(|s| {
        s.spawn(|| unsafe { late.drain(Vec::new, true) });
        while !first.entered.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        let start = Instant::now();
        let hard_dl = start + Duration::from_millis(15);
        unsafe { late.flush_bounded(Vec::new, start, hard_dl) };
        let elapsed = start.elapsed();
        let bypassed = second.released().is_some();
        go.send(()).unwrap();
        assert!(
            elapsed < STANDS / 2,
            "flush_bounded(0ms, +15ms) must not stall for STANDS (100 ms); took {elapsed:?}"
        );
        assert!(!bypassed, "second must stay ordered behind the standing first release");
    });
    assert!(first.released().is_some());
    assert!(second.released().is_some());
    assert!(late.held.lock().unwrap().is_empty());
}

/// Claude #4165 (a): BOTH `Dead::OwnedResource(raw)` and `Dead::Resource { res, backing: Some(raw), .. }`
/// MUST call `small_tex::gone(raw)` strictly BEFORE dropping the COM object, so a concurrent thread
/// reusing the freed address immediately during native `Release` never has its new slot freed.
#[test]
fn small_tex_gone_runs_before_release_under_concurrent_address_reuse() {
    const CHILD: &str = "UCL_TEST_SMALL_TEX_GONE_ORDER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::small_tex_gone_runs_before_release_under_concurrent_address_reuse",
            CHILD,
            "small_tex gone order before COM release",
        );
        return;
    }

    use std::sync::atomic::AtomicU32;
    use std::sync::mpsc;

    std::env::set_var("UCL_SMALL_TEXTURES", "1");
    std::env::set_var("UCL_LATE_RELEASE", "1");

    #[repr(C)]
    struct MockHeap {
        vt: *const usize,
    }
    unsafe extern "system" fn heap_release(this: *mut c_void) -> u32 {
        drop(Box::from_raw(this.cast::<MockHeap>()));
        0
    }
    fn make_mock_heap() -> ID3D12Heap {
        static VT: std::sync::OnceLock<[usize; 3]> = std::sync::OnceLock::new();
        let vt = VT.get_or_init(|| [0, 0, heap_release as usize]).as_ptr();
        let p = Box::into_raw(Box::new(MockHeap { vt }));
        unsafe { ID3D12Heap::from_raw(p.cast()) }
    }

    struct HookState {
        raw: usize,
        saw_gone_before_release: bool,
        reused_tx: Option<mpsc::Sender<()>>,
        resume_rx: Option<mpsc::Receiver<()>>,
    }
    static HOOK: Mutex<Option<HookState>> = Mutex::new(None);

    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        refs: AtomicU32,
    }
    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeRes)).refs.fetch_add(1, Ordering::SeqCst) + 1
    }
    unsafe extern "system" fn fake_res_release(this: *mut c_void) -> u32 {
        let f = &*(this as *const FakeRes);
        let r = f.refs.fetch_sub(1, Ordering::SeqCst) - 1;
        let (tx, rx) = {
            let mut g = HOOK.lock().unwrap();
            if let Some(st) = g.as_mut().filter(|s| s.raw == this as usize) {
                st.saw_gone_before_release = !super::super::small_tex::is_placed(st.raw);
                (st.reused_tx.take(), st.resume_rx.take())
            } else {
                (None, None)
            }
        };
        if let Some(tx) = tx {
            tx.send(()).unwrap();
        }
        if let Some(rx) = rx {
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        r
    }
    unsafe extern "system" fn fake_res_desc(_this: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        *out = D3D12_RESOURCE_DESC::default();
        out
    }

    let orig_vt = [0usize, fake_add_ref as usize, fake_res_release as usize];
    let mut ext_vt = [0usize; 12];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[11] = fake_res_desc as usize;

    for case in ["owned", "backing"] {
        let fake_backing = Box::new(FakeRes { vt: orig_vt.as_ptr(), refs: AtomicU32::new(1) });
        let backing_raw = &*fake_backing as *const FakeRes as usize;
        let fake_adopted = Box::new(FakeRes { vt: unsafe { ext_vt.as_ptr().add(1) }, refs: AtomicU32::new(1) });
        let adopted_raw = &*fake_adopted as *const FakeRes as usize;

        super::super::small_tex::register_test_placement(0xD00D, make_mock_heap(), backing_raw, 0, 2);
        assert_eq!(super::super::small_tex::slot_of(backing_raw), Some((0, 0, 2)));

        let (entered_tx, entered_rx) = mpsc::channel();
        let (resume_tx, resume_rx) = mpsc::channel();
        *HOOK.lock().unwrap() = Some(HookState {
            raw: backing_raw,
            saw_gone_before_release: false,
            reused_tx: Some(entered_tx),
            resume_rx: Some(resume_rx),
        });

        let late = Late::default();
        let dead = if case == "owned" {
            Dead::OwnedResource(backing_raw)
        } else {
            Dead::Resource { res: adopted_raw, backing: Some(backing_raw), stage: ResourceStage::Initial }
        };
        let worker = std::thread::spawn(move || unsafe {
            let _ = late.dispose_step(dead);
        });

        entered_rx.recv_timeout(Duration::from_secs(5)).expect("Release callback did not fire");
        // Simulate allocator immediately reusing the exact same raw pointer address on Thread B.
        super::super::small_tex::register_test_placement(0xD00D, make_mock_heap(), backing_raw, 4, 3);
        resume_tx.send(()).unwrap();
        worker.join().unwrap();

        let saw_gone = HOOK.lock().unwrap().take().unwrap().saw_gone_before_release;
        assert!(saw_gone, "{case}: small_tex::gone(raw) must execute strictly BEFORE COM Release");
        assert_eq!(
            super::super::small_tex::slot_of(backing_raw),
            Some((0, 4, 3)),
            "{case}: concurrently reused placement at the same raw address must stay intact"
        );
        super::super::small_tex::gone(backing_raw);
        drop(fake_adopted);
        drop(fake_backing);
    }
}

/// Shared harness for Commit C real-GPU unsubmitted command-list hold tests.
unsafe fn setup_list_hold_gpu() -> Option<(
    ID3D12Device,
    ID3D12CommandQueue,
    ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
    ID3D12DescriptorHeap,
)> {
    std::env::set_var("UCL_LATE_RELEASE", "1");
    let dev = crate::gpu::agility::create_device(
        None,
        windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0,
    )
    .ok()?;
    super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
    let queue: ID3D12CommandQueue = dev
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
        .unwrap();
    super::super::real::adopt(queue.as_raw(), super::super::real::Kind::CommandQueue);
    super::super::list_x::on_queue_create(
        queue.as_raw() as usize,
        dev.as_raw() as usize,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
    );
    super::super::present::track_queue(queue.as_raw() as usize);
    let alloc: ID3D12CommandAllocator = dev
        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        .unwrap();
    super::super::real::adopt(alloc.as_raw(), super::super::real::Kind::CommandAllocator);
    let list: ID3D12GraphicsCommandList = dev
        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        .unwrap();
    super::super::real::adopt(list.as_raw(), super::super::real::Kind::CommandList);
    super::super::list_x::on_create(
        list.as_raw(),
        alloc.as_raw() as usize,
        0,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
    );
    let rtv_heap: ID3D12DescriptorHeap = dev
        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 8,
            ..Default::default()
        })
        .unwrap();
    Some((dev, queue, alloc, list, rtv_heap))
}

unsafe fn create_rt_tex(dev: &ID3D12Device, w: u64, h: u32, adopt: bool) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        None,
        &mut res,
    )
    .unwrap();
    let res = res.unwrap();
    if adopt {
        super::super::real::adopt(res.as_raw(), super::super::real::Kind::Resource);
    }
    res
}

unsafe fn wait_queue_idle(dev: &ID3D12Device, queue: &ID3D12CommandQueue) {
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
    queue.Signal(&fence, 1).unwrap();
    fence
        .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
        .unwrap();
}

unsafe fn wait_until_gone(raw: usize, dev: &ID3D12Device, queue: &ID3D12CommandQueue) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        wait_queue_idle(dev, queue);
        drain_known(true);
        if !is_waited_by_late_release(raw) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

/// Commit C test 1: RTV clear on an unsubmitted list holds the resource through late_release
/// drains and queue idles; submitting + fence completion releases it.
#[test]
fn list_hold_rtv_clear_lives_until_submit_and_fence() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_RTV_CLEAR_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_rtv_clear_lives_until_submit_and_fence",
            CHILD,
            "list_hold RTV clear child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, _alloc, list, rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let rt = create_rt_tex(&dev, 64, 64, true);
        let dummy = create_rt_tex(&dev, 4, 4, true);
        let rt_raw = rt.as_raw() as usize;
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);
        list.ClearRenderTargetView(rtv, &[0.2, 0.4, 0.6, 1.0], None);
        // Overwrite RTV slot so `present::RTVS` drops its strong ref (matches real slot reuse).
        dev.CreateRenderTargetView(&dummy, None, rtv);

        // Title's last Release while the list is still unsubmitted.
        drop(rt);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(rt_raw),
            "RTV-cleared resource must stay held in late_release while its list is unsubmitted"
        );
        assert!(
            is_waited_by_late_release(rt_raw),
            "RTV-cleared resource must still be tracked in late_release"
        );

        // Now submit the list and wait for GPU fence completion.
        list.Close().unwrap();
        let exec: [Option<ID3D12CommandList>; 1] = [Some(list.cast().unwrap())];
        queue.ExecuteCommandLists(&exec);
        assert!(
            wait_until_gone(rt_raw, &dev, &queue),
            "RTV-cleared resource must be released once its list is submitted and GPU completes"
        );
    }
}

/// Commit C test 2: Copy destination, materialized deferred backing, and superseded target
/// (`Unmap`) all stay held while named by an unsubmitted list and release after submit + fence.
#[test]
fn list_hold_copy_dst_deferred_and_superseded_target() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_MULTI_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_copy_dst_deferred_and_superseded_target",
            CHILD,
            "list_hold copy/deferred/unmap child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, _alloc, list, rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let src = create_rt_tex(&dev, 64, 64, true);
        let dst = create_rt_tex(&dev, 64, 64, true);
        let dst_raw = dst.as_raw() as usize;

        // (a) Copy destination (invoke console vtable slot handler directly)
        super::super::list_x::copy_resource_x(list.as_raw(), dst_raw, src.as_raw() as usize);
        drop(dst);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(dst_raw),
            "copy destination must stay held while its list is unsubmitted"
        );

        // (b) Materialized deferred texture backing (placeholder + backing via hold_resource_with_backing)
        let placeholder = create_rt_tex(&dev, 64, 64, true);
        let p_raw = placeholder.as_raw() as usize;
        let backing = create_rt_tex(&dev, 64, 64, false);
        let b_raw = backing.as_raw() as usize;
        // Record a transition barrier naming the materialized backing handle through console slot handler.
        let raw_barrier: [[u32; 8]; 1] = [[
            0,
            0,
            b_raw as u32,
            (b_raw as u64 >> 32) as u32,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
            D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32,
            0,
        ]];
        super::super::list_x::resource_barrier_x(list.as_raw(), 1, raw_barrier.as_ptr());
        std::mem::forget(placeholder);
        hold_resource_with_backing(p_raw, false, None, Some((backing, dev.as_raw() as usize, 64 * 64 * 4)));
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(b_raw),
            "materialized deferred backing must stay held while its list is unsubmitted"
        );

        // (c) Superseded target (`Unmap`)
        let target = create_rt_tex(&dev, 64, 64, true);
        let t_raw = target.as_raw() as usize;
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&target, None, rtv);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        hold_unmap(target.clone());
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(t_raw),
            "superseded target Unmap must stay held while its list is unsubmitted"
        );

        // Submit list and confirm all three release after GPU completion.
        list.Close().unwrap();
        let exec: [Option<ID3D12CommandList>; 1] = [Some(list.cast().unwrap())];
        queue.ExecuteCommandLists(&exec);
        assert!(wait_until_gone(dst_raw, &dev, &queue), "copy dst must release after submit + fence");
        assert!(wait_until_gone(b_raw, &dev, &queue), "deferred backing must release after submit + fence");
        assert!(wait_until_gone(t_raw, &dev, &queue), "superseded target Unmap must release after submit + fence");
        // Drop `target` after its `Unmap` finished so its final release doesn't leak.
        drop(target);
        let _ = wait_until_gone(t_raw, &dev, &queue);
        drop(src);
    }
}

/// Commit C test 3: Resetting a list without submitting releases the resources it named.
#[test]
fn list_hold_reset_without_submit_releases_resource() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_RESET_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_reset_without_submit_releases_resource",
            CHILD,
            "list_hold reset without submit child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, alloc, list, rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let rt = create_rt_tex(&dev, 64, 64, true);
        let dummy = create_rt_tex(&dev, 4, 4, true);
        let rt_raw = rt.as_raw() as usize;
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);
        list.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None);
        // Overwrite RTV slot so `present::RTVS` drops its strong ref.
        dev.CreateRenderTargetView(&dummy, None, rtv);

        drop(rt);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(is_held_for_lists(rt_raw), "resource must stay held before list Reset");

        list.Close().unwrap();
        list.Reset(&alloc, None).unwrap();
        assert!(
            wait_until_gone(rt_raw, &dev, &queue),
            "resource must be released after list Reset without submission"
        );
    }
}

/// Commit C test 4: A never-submitted list holds only its own resources and never blocks unrelated releases.
#[test]
fn list_hold_never_submitted_does_not_block_unrelated_releases() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_ISOLATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_never_submitted_does_not_block_unrelated_releases",
            CHILD,
            "list_hold isolation child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, alloc, list, rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let r1 = create_rt_tex(&dev, 64, 64, true);
        let dummy = create_rt_tex(&dev, 4, 4, true);
        let r1_raw = r1.as_raw() as usize;
        let r2 = create_rt_tex(&dev, 64, 64, true);
        let r2_raw = r2.as_raw() as usize;

        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&r1, None, rtv);
        list.ClearRenderTargetView(rtv, &[0.0, 1.0, 0.0, 1.0], None);
        // Overwrite RTV slot so `present::RTVS` drops its strong ref on r1.
        dev.CreateRenderTargetView(&dummy, None, rtv);

        // Release both: r1 is named by the never-submitted list; r2 is unrelated.
        drop(r1);
        drop(r2);

        assert!(
            wait_until_gone(r2_raw, &dev, &queue),
            "unrelated resource r2 must release promptly even while r1 is held by a never-submitted list"
        );
        assert!(
            is_held_for_lists(r1_raw),
            "r1 must remain held while its list is neither submitted nor reset"
        );

        // Clean up the unsubmitted list so no leak remains.
        list.Close().unwrap();
        list.Reset(&alloc, None).unwrap();
        assert!(wait_until_gone(r1_raw, &dev, &queue));
    }
}

/// Test 5 (`rev#4244` 3a): Stage 2 entry with a nulled shared-heap view while a list names it;
/// name cleared at the exact boundary before Stage 2 enqueue -> entry must release cleanly and
/// the seal-tick safety sweep must stay at 0.
#[test]
fn list_hold_stage2_nulled_view_clears_during_race_window() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_STAGE2_RACE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_stage2_nulled_view_clears_during_race_window",
            CHILD,
            "list_hold stage2 race child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, _alloc, _list, _rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let rt = create_rt_tex(&dev, 64, 64, true);
        let rt_raw = rt.as_raw() as usize;
        let Some(slot_idx) = super::super::console_heap::note_test_shared_view(&dev, rt_raw) else {
            crate::gpu::recomp::runner::child_skip("shared descriptor heap unavailable");
        };
        assert_eq!(super::super::console_heap::test_shared_view_name(slot_idx), rt_raw);

        // Simulate a list naming `rt_raw` while Stage 1 runs and nulls the shared-heap view.
        let fake_list = 0x57A6_E201usize;
        list_named_add(fake_list, rt_raw, Instant::now(), list_use::BARRIER);
        let sweep_before = list_hold_sweep_moved();
        set_test_before_stage2_enqueue(move |raw| {
            let t = std::thread::spawn(move || list_named_clear(fake_list, &[raw]));
            t.join().unwrap();
        });

        // Push the resource directly into `open` (already past title Release, heading into Stage 1).
        std::mem::forget(rt);
        {
            let mut held = LATE.held.lock().unwrap();
            held.push_open(Dead::resource(rt_raw));
        }
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert_eq!(
            super::super::console_heap::test_shared_view_name(slot_idx),
            super::super::console_heap::GONE,
            "Stage 1 must have nulled the shared-heap view"
        );
        assert!(
            wait_until_gone(rt_raw, &dev, &queue),
            "Stage 2 entry cleared during the race window must not stay held forever"
        );
        assert_eq!(
            list_hold_sweep_moved(),
            sweep_before,
            "safety-net sweep must not be needed (no lost wake-up)"
        );
    }
}

/// Test 6 (`rev#4244` 3b): A heap retired after a resource held for an unsubmitted list waits
/// behind it, is counted in `heaps_wait`, and both release once the list submits and completes.
#[test]
fn list_hold_heap_retired_after_held_resource_waits_and_reports_metric() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_HEAP_WAIT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_heap_retired_after_held_resource_waits_and_reports_metric",
            CHILD,
            "list_hold heap wait child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, _alloc, list, rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let rt = create_rt_tex(&dev, 64, 64, true);
        let dummy = create_rt_tex(&dev, 4, 4, true);
        let rt_raw = rt.as_raw() as usize;
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);
        list.ClearRenderTargetView(rtv, &[0.1, 0.2, 0.3, 1.0], None);
        dev.CreateRenderTargetView(&dummy, None, rtv);

        drop(rt);
        assert!(is_held_for_lists(rt_raw), "rt must be held for unsubmitted list");

        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: 64 * 1024,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            },
            &mut heap,
        )
        .unwrap();
        let heap = heap.unwrap();
        hold_heap_with_bytes(heap, dev.as_raw() as usize, 64 * 1024);

        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(!held_empty_for_test(), "heap retired after held resource must wait behind it");
        assert!(is_waited_by_late_release(rt_raw));
        let line = list_holds_status_line().unwrap();
        assert!(
            line.contains("heaps_wait=1/"),
            "expected heaps_wait=1/ in status line, got: {line}"
        );

        list.Close().unwrap();
        let exec: [Option<ID3D12CommandList>; 1] = [Some(list.cast().unwrap())];
        queue.ExecuteCommandLists(&exec);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            wait_queue_idle(&dev, &queue);
            drain_known(true);
            if held_empty_for_test() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(held_empty_for_test(), "both rt and heap must release after submit + fence");
        let after = list_holds_status_line().unwrap();
        assert!(
            after.contains("heaps_wait=0/"),
            "expected heaps_wait=0/ after release, got: {after}"
        );
        assert!(
            after.contains("live(names_add="),
            "expected live(...) liveness counters in status line, got: {after}"
        );
        assert!(
            !after.contains("live(names_add=0 "),
            "expected names_add > 0 after RTV clear, got: {after}"
        );
        assert!(
            !after.contains("sub_named=0 "),
            "expected sub_named > 0 after submit, got: {after}"
        );
        assert!(
            !after.contains("chk=res:0/"),
            "expected chk=res > 0 after resource release, got: {after}"
        );
    }
}

/// Test 7 (`rev#4244` 3c): A bundle executed on a parent list keeps its named resources held
/// even after the parent is submitted and finishes, until the bundle itself is reset.
#[test]
fn list_hold_bundle_parent_submitted_bundle_not_reset() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_BUNDLE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_bundle_parent_submitted_bundle_not_reset",
            CHILD,
            "list_hold bundle child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, _alloc, parent, _rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let b_alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_BUNDLE)
            .unwrap();
        super::super::real::adopt(b_alloc.as_raw(), super::super::real::Kind::CommandAllocator);
        let bundle: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &b_alloc, None)
            .unwrap();
        super::super::real::adopt(bundle.as_raw(), super::super::real::Kind::CommandList);
        super::super::list_x::on_create(
            bundle.as_raw(),
            b_alloc.as_raw() as usize,
            0,
            D3D12_COMMAND_LIST_TYPE_BUNDLE,
        );

        let rt = create_rt_tex(&dev, 64, 64, true);
        let rt_raw = rt.as_raw() as usize;
        // D3D12 bundles forbid CopyResource/ClearRTV; record the bundle's list-named hold directly
        // to test bundle->parent propagation, survival after parent submit, and release on bundle Reset.
        super::super::list_x::note_list_named_use(bundle.as_raw() as usize, rt_raw, list_use::COPY);
        bundle.Close().unwrap();

        super::super::list_x::execute_bundle(parent.as_raw(), bundle.as_raw());
        drop(rt);

        parent.Close().unwrap();
        let exec: [Option<ID3D12CommandList>; 1] = [Some(parent.cast().unwrap())];
        queue.ExecuteCommandLists(&exec);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(rt_raw),
            "resource named by bundle must stay held even after parent submission while bundle is not reset"
        );

        bundle.Reset(&b_alloc, None).unwrap();
        assert!(
            wait_until_gone(rt_raw, &dev, &queue),
            "resource named by bundle must release after bundle Reset"
        );
    }
}

/// Test 8 (`rev#4245` Point 1): On `KickoffX`'s `else { this }` same-list branch, the common tail
/// re-seeds bound render targets after `restore_bindings` AND clears `submitted_since_reset`.
#[test]
fn list_hold_kickoff_same_list_reseeds_bound_rt() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_KICKOFF_SAME_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_kickoff_same_list_reseeds_bound_rt",
            CHILD,
            "list_hold kickoff same-list child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, alloc, list, rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let list_raw = list.as_raw();
        let alloc_raw = alloc.as_raw() as usize;
        let q_raw = queue.as_raw() as usize;
        super::super::bind::reset(list_raw, alloc_raw, 0);
        super::super::list_x::note_queue_for_lists(q_raw, &[list_raw]);

        let rt = create_rt_tex(&dev, 64, 64, true);
        let dummy = create_rt_tex(&dev, 4, 4, true);
        let rt_raw = rt.as_raw() as usize;
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        dev.CreateRenderTargetView(&rt, None, rtv);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);

        let same_before = kickoff_branch_counts()[kickoff_branch::SAME];
        let resub_before = list_resubmit_without_reset_count();
        let sweep_before = list_hold_sweep_moved();

        super::super::list_x::kickoff_x(list_raw);
        assert!(
            kickoff_branch_counts()[kickoff_branch::SAME] > same_before,
            "KickoffX must take and count the same-list branch"
        );

        // Overwrite RTV slot with dummy so `present::RTVS` drops its strong ref, then release `rt`
        // WITHOUT issuing a new OMSetRenderTargets or ClearRenderTargetView after KickoffX.
        dev.CreateRenderTargetView(&dummy, None, rtv);
        drop(rt);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(rt_raw),
            "bound RT must stay held after KickoffX same-list branch without a new OMSetRenderTargets"
        );

        list.Close().unwrap();
        let exec: [Option<ID3D12CommandList>; 1] = [Some(list.cast().unwrap())];
        queue.ExecuteCommandLists(&exec);
        assert_eq!(
            list_resubmit_without_reset_count(),
            resub_before,
            "KickoffX same-list branch must clear submitted_since_reset"
        );
        assert!(
            wait_until_gone(rt_raw, &dev, &queue),
            "bound RT must release after post-KickoffX list submission and fence completion"
        );
        assert_eq!(list_hold_sweep_moved(), sweep_before, "safety-net sweep must stay untouched");
        drop(dummy);
    }
}

/// Test 9 (`rev#4245` Point 2): `move_list_state(from, to)` clears `dropped_old.list_named` under
/// `to` (via `LISTS.replace`) and re-keys `from`'s named resources to `to`, so they release cleanly
/// when `to` is submitted.
#[test]
fn list_hold_move_list_state_rekeys_and_releases_on_new_list_submit() {
    const CHILD: &str = "UCL_TEST_LIST_HOLD_MOVE_STATE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::late_release::tests::list_hold_move_list_state_rekeys_and_releases_on_new_list_submit",
            CHILD,
            "list_hold move_list_state child test failed",
        );
        return;
    }
    unsafe {
        let Some((dev, queue, _alloc_from, from_list, _rtv_heap)) = setup_list_hold_gpu() else {
            crate::gpu::recomp::runner::child_skip("no GPU");
        };
        let alloc_to: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        super::super::real::adopt(alloc_to.as_raw(), super::super::real::Kind::CommandAllocator);
        let to_list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_to, None)
            .unwrap();
        super::super::real::adopt(to_list.as_raw(), super::super::real::Kind::CommandList);
        super::super::list_x::on_create(
            to_list.as_raw(),
            alloc_to.as_raw() as usize,
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
        );

        let rt_moved = create_rt_tex(&dev, 64, 64, true);
        let rt_replaced = create_rt_tex(&dev, 64, 64, true);
        let moved_raw = rt_moved.as_raw() as usize;
        let replaced_raw = rt_replaced.as_raw() as usize;
        let sweep_before = list_hold_sweep_moved();

        super::super::list_x::note_list_named_use(from_list.as_raw() as usize, moved_raw, list_use::COPY);
        super::super::list_x::note_list_named_use(to_list.as_raw() as usize, replaced_raw, list_use::COPY);

        super::super::list_x::move_list_state_for_test(
            from_list.as_raw() as usize,
            to_list.as_raw() as usize,
        );

        drop(rt_replaced);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            !is_held_for_lists(replaced_raw),
            "replaced list's old named resource must be cleared by LISTS.replace"
        );
        assert!(
            wait_until_gone(replaced_raw, &dev, &queue),
            "replaced list's old named resource must release cleanly"
        );

        drop(rt_moved);
        wait_queue_idle(&dev, &queue);
        drain_known(true);
        assert!(
            is_held_for_lists(moved_raw),
            "moved list's named resource must stay held under `to`"
        );

        to_list.Close().unwrap();
        let exec: [Option<ID3D12CommandList>; 1] = [Some(to_list.cast().unwrap())];
        queue.ExecuteCommandLists(&exec);
        assert!(
            wait_until_gone(moved_raw, &dev, &queue),
            "moved named resource must release when `to` is submitted"
        );
        assert_eq!(list_hold_sweep_moved(), sweep_before, "safety-net sweep must stay untouched");
        let _ = from_list.Close();
    }
}
