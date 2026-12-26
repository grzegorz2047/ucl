#![cfg(feature = "t-core-host")]
use super::super::*;
use super::*;
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{FromRawHandle, OwnedHandle};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr::null_mut;
use std::thread;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::WaitForSingleObject;

const TIMEOUT: Duration = Duration::from_secs(5);
const TEST_BUDGET: usize = 1024 * 1024;

fn with_deadline(test: impl FnOnce() + Send + 'static) {
    // Leave a deadlocked fixture's resources alive so a failing test cannot free
    // a destination still owned by a worker or hang libtest while closing it.
    let (done, result) = mpsc::sync_channel(1);
    let thread = thread::spawn(move || {
        let _ = done.send(panic::catch_unwind(AssertUnwindSafe(test)));
    });
    let result = result
        .recv_timeout(TIMEOUT * 3)
        .expect("DirectStorage fixture did not quiesce");
    thread.join().unwrap();
    if let Err(error) = result {
        panic::resume_unwind(error);
    }
}

struct TestFile {
    raw: *mut c_void,
    path: PathBuf,
    chunks: Vec<(u64, u32, u32)>,
}

impl TestFile {
    fn new(chunks: impl IntoIterator<Item = (Vec<u8>, usize)>) -> Self {
        static NEXT_FILE: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "ucl-dstorage-parallel-{}-{}.zlib",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut test_file = Self {
            raw: null_mut(),
            path,
            chunks: Vec::new(),
        };
        let mut file = std::fs::File::create(&test_file.path).unwrap();
        let mut offset = 0;
        for (bytes, decoded) in chunks {
            assert!(bytes.len() < decoded);
            file.write_all(&bytes).unwrap();
            test_file
                .chunks
                .push((offset, bytes.len() as u32, decoded as u32));
            offset += bytes.len() as u64;
        }
        drop(file);
        let path: Vec<_> = test_file
            .path
            .as_os_str()
            .encode_wide()
            .chain([0])
            .collect();
        assert_eq!(
            unsafe { factory_open_file(null_mut(), path.as_ptr(), &IID_FILE, &mut test_file.raw) },
            S_OK
        );
        test_file
    }

    fn compressed(payloads: &[&[u8]]) -> Self {
        Self::new(payloads.iter().map(|bytes| {
            (
                miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6),
                bytes.len(),
            )
        }))
    }

    fn request(&self, chunk: usize, destination: usize, tag: u64) -> [u8; REQUEST_BYTES] {
        let (offset, compressed, size) = self.chunks[chunk];
        let mut bytes = [0; REQUEST_BYTES];
        bytes[0..8].copy_from_slice(&ZLIB_BIT.to_le_bytes());
        bytes[8..16].copy_from_slice(&(destination as u64).to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&size.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&(self.raw as u64).to_le_bytes());
        bytes[0x28..0x30].copy_from_slice(&offset.to_le_bytes());
        bytes[0x30..0x34].copy_from_slice(&compressed.to_le_bytes());
        bytes[0x38..0x40].copy_from_slice(&tag.to_le_bytes());
        bytes
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                file_close(self.raw);
                file_release(self.raw);
            }
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TestQueue(*mut c_void);

impl TestQueue {
    fn new(pool: Option<Arc<DecompressPool>>, hook: Option<TestHook>) -> Self {
        Self::with_desc(64, &IID_QUEUE, pool, hook)
    }

    fn with_desc(capacity: u16, iid: &GUID, pool: Option<Arc<DecompressPool>>, hook: Option<TestHook>) -> Self {
        let mut desc = [0; 0x18];
        desc[8..10].copy_from_slice(&capacity.to_le_bytes());
        let mut raw = null_mut();
        assert_eq!(
            unsafe { factory_create_queue(null_mut(), desc.as_ptr(), iid, &mut raw) },
            S_OK
        );
        let queue = Self(raw);
        assert!(queue.inner().pool_override.set(pool).is_ok());
        if let Some(hook) = hook {
            assert!(queue.inner().test_hook.set(hook).is_ok());
        }
        queue
    }

    fn inner(&self) -> &Arc<QueueInner> {
        unsafe { queue(self.0) }
    }

    /// The destination must remain live until the request retires or the queue closes.
    unsafe fn enqueue(&self, request: &[u8; REQUEST_BYTES]) {
        unsafe { queue_enqueue_request(self.0, request.as_ptr()) };
    }

    fn status(&self, status: &TestStatus, slot: u32) {
        unsafe { queue_enqueue_status(self.0, status.0, slot) };
    }

    fn enqueue_set_event(&self, event: &OwnedHandle) {
        unsafe {
            let vtable = *(self.0 as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, HANDLE) = std::mem::transmute(*vtable.add(12));
            enqueue(self.0, event.as_raw_handle());
        }
    }

    fn submit(&self) {
        unsafe { queue_submit(self.0) };
    }

    fn cancel(&self, tag: u64) {
        unsafe { queue_cancel(self.0, u64::MAX, tag) };
    }
}

impl Drop for TestQueue {
    fn drop(&mut self) {
        unsafe {
            queue_close(self.0);
            queue_release(self.0);
        }
    }
}

struct TestStatus(*mut c_void);

impl TestStatus {
    fn new(slots: u32) -> Self {
        let mut raw = null_mut();
        assert_eq!(
            unsafe {
                factory_create_status_array(
                    null_mut(),
                    slots,
                    std::ptr::null(),
                    &IID_STATUS_ARRAY,
                    &mut raw,
                )
            },
            S_OK
        );
        Self(raw)
    }

    fn result(&self, slot: u32) -> HRESULT {
        unsafe { status_get_hresult(self.0, slot) }
    }

    fn wait(&self, slot: u32) -> HRESULT {
        wait_until(|| unsafe { status_is_complete(self.0, slot) });
        self.result(slot)
    }
}

impl Drop for TestStatus {
    fn drop(&mut self) {
        unsafe { status_release(self.0) };
    }
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "DirectStorage milestone timed out"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn test_pool(workers: usize, budget: usize) -> Arc<DecompressPool> {
    DecompressPool::new(workers, budget).expect("test decompression workers failed to start")
}

fn receive<T>(channel: &mpsc::Receiver<T>) -> T {
    channel
        .recv_timeout(TIMEOUT)
        .expect("DirectStorage event timed out")
}

fn next_event(
    events: &mpsc::Receiver<TestEvent>,
    mut wanted: impl FnMut(&TestEvent) -> bool,
) -> TestEvent {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let event = events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("expected DirectStorage event did not arrive");
        if wanted(&event) {
            return event;
        }
    }
}

fn event_hook() -> (TestHook, mpsc::Receiver<TestEvent>) {
    let (tx, rx) = mpsc::channel();
    (
        Arc::new(move |event| {
            let _ = tx.send(event);
        }),
        rx,
    )
}

fn gated_hook(milestone: TestEvent) -> (TestHook, mpsc::Receiver<TestEvent>, mpsc::Sender<()>) {
    let (tx, rx) = mpsc::channel();
    let (release, blocked) = mpsc::channel();
    let blocked = Mutex::new(blocked);
    let hook = Arc::new(move |event| {
        let _ = tx.send(event);
        if event == milestone {
            let _ = blocked.lock().unwrap().recv_timeout(TIMEOUT);
        }
    });
    (hook, rx, release)
}

fn await_later_preparation(events: &mpsc::Receiver<TestEvent>) {
    loop {
        match receive(events) {
            TestEvent::Prepared(2) => return,
            TestEvent::BeforeRetire(_) | TestEvent::Retired(_) => {
                panic!("a request retired while the FIFO head was still blocked");
            }
            _ => {}
        }
    }
}

fn completion_event() -> OwnedHandle {
    let event = unsafe { CreateEventW(null_mut(), 1, 0, null_mut()) };
    assert!(!event.is_null());
    unsafe { OwnedHandle::from_raw_handle(event) }
}

#[test]
fn completion_event_auto_submits_a_half_full_sequential_queue() {
    with_deadline(|| {
        let payload = vec![0x7b; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0x5d; payload.len()];
        let queue = TestQueue::with_desc(6, &IID_QUEUE_X1, None, None);
        let status = TestStatus::new(1);
        let event = completion_event();
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1)) };
        queue.status(&status, 0);
        assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 0) }, WAIT_TIMEOUT);
        queue.enqueue_set_event(&event);

        assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 2_000) }, WAIT_OBJECT_0);
        assert_eq!(status.result(0), S_OK);
        assert_eq!(output, payload);
    });
}

#[test]
fn completion_event_waits_for_parallel_retirement_and_keeps_its_handle() {
    with_deadline(|| {
        let payload = vec![0x4d; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let mut failed = vec![0x72; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (gate, milestones, release) = gated_hook(TestEvent::BeforeDecode(1));
        let last_retired = Arc::new(AtomicU64::new(0));
        let retired = Arc::clone(&last_retired);
        let hook = Arc::new(move |event| {
            if let TestEvent::Retired(seq) = event {
                retired.store(seq, Ordering::Release);
            }
            gate(event);
        });
        let queue = TestQueue::with_desc(64, &IID_QUEUE_X1, Some(pool), Some(hook));
        let status = TestStatus::new(1);
        let event = completion_event();
        let observer = event.try_clone().unwrap();

        let mut short = file.request(0, failed.as_mut_ptr() as usize, 2);
        short[0x30..0x34].copy_from_slice(&(file.chunks[0].1 + 1).to_le_bytes());
        unsafe {
            queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1));
            queue.enqueue(&short);
        }
        queue.enqueue_set_event(&event);
        queue.status(&status, 0);
        queue.submit();

        assert_eq!(receive(&milestones), TestEvent::BeforeDecode(1));
        let early_wait = unsafe { WaitForSingleObject(observer.as_raw_handle(), 0) };
        drop(event);
        release.send(()).unwrap();
        assert_eq!(early_wait, WAIT_TIMEOUT);
        assert_eq!(unsafe { WaitForSingleObject(observer.as_raw_handle(), 2_000) }, WAIT_OBJECT_0);
        assert_eq!(last_retired.load(Ordering::Acquire), 2);
        assert_eq!(status.wait(0), E_END_OF_FILE);
        assert_eq!(output, payload);
        assert!(failed.iter().all(|&byte| byte == 0x72));
    });
}

#[test]
fn completion_event_close_discards_the_pending_marker() {
    let queue = TestQueue::with_desc(64, &IID_QUEUE_X1, None, None);
    let event = completion_event();
    queue.enqueue_set_event(&event);
    assert_eq!(queue.inner().pending.lock().unwrap().entries.len(), 1);
    unsafe { queue_close(queue.0) };

    assert!(queue.inner().pending.lock().unwrap().entries.is_empty());
    assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 0) }, WAIT_TIMEOUT);
}

#[test]
fn parallel_out_of_order_completion_retires_fifo() {
    with_deadline(|| {
        let first = vec![0x15; 48 * 1024];
        let second = vec![0x67; 48 * 1024];
        let file = TestFile::compressed(&[&first, &second]);
        let (mut out_first, mut out_second) = (vec![0; first.len()], vec![0; second.len()]);
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        unsafe {
            queue.enqueue(&file.request(0, out_first.as_mut_ptr() as usize, 7));
            queue.enqueue(&file.request(1, out_second.as_mut_ptr() as usize, 8));
        }
        queue.status(&status, 0);
        queue.submit();

        await_later_preparation(&events);
        assert_eq!(status.result(0), E_PENDING);
        release.send(()).unwrap();
        for seq in 1..=2 {
            assert_eq!(
                next_event(&events, |e| matches!(e, TestEvent::Retired(_))),
                TestEvent::Retired(seq)
            );
        }
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(out_first, first);
        assert_eq!(out_second, second);
        let metrics = pool.metrics();
        assert_eq!((metrics.jobs_started, metrics.jobs_completed), (2, 2));
        assert_eq!(metrics.current_staging_bytes, 0);
    });
}

#[test]
fn submitted_batch_retires_without_notifications_or_followup_submits() {
    with_deadline(|| {
        let payload = vec![0x81; 64 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 9)) };
        queue.submit();

        assert_eq!(
            next_event(&events, |e| matches!(e, TestEvent::Retired(_))),
            TestEvent::Retired(1)
        );
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_completed, 1);
    });
}

#[test]
fn budget_retires_ready_error_and_payload_without_worker_notification() {
    with_deadline(|| {
        let cap = 96 * 1024;
        let payload = vec![0x2a; cap];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; cap];
        let pool = test_pool(2, cap);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let mut pipeline = Pipeline::new(queue.inner(), pool.clone());
        let request = Request::parse(&file.request(0, output.as_mut_ptr() as usize, 1));
        let reservation = pool.shared.budget.try_reserve(cap).unwrap();
        let mut staged = StagingBuffer::new(reservation).unwrap();
        staged.bytes.copy_from_slice(&payload);
        pipeline.in_flight.extend([
            InFlightTask {
                seq: 0,
                req: request,
                file: None,
                dest_pages: None,
                dest_on_stack: false,
            },
            InFlightTask {
                seq: 1,
                req: request,
                file: None,
                dest_pages: None,
                dest_on_stack: false,
            },
        ]);
        pipeline.completed.insert(0, Err(E_FILE_HANDLE));
        pipeline.completed.insert(1, Ok(staged));
        assert_eq!(pipeline.outstanding_workers, 0);
        assert_eq!(pool.metrics().current_staging_bytes, cap);

        let mut first_error = S_OK;
        let next_reservation = pipeline.reserve(cap, &mut first_error).unwrap();
        assert_eq!(first_error, E_FILE_HANDLE);
        assert!(pipeline.in_flight.is_empty());
        assert!(pipeline.completed.is_empty());
        assert_eq!(pool.metrics().current_staging_bytes, 0);
        for seq in 0..2 {
            assert_eq!(
                next_event(&events, |e| matches!(e, TestEvent::Retired(_))),
                TestEvent::Retired(seq)
            );
        }
        assert_eq!(output, payload);
        drop(next_reservation);
        assert_eq!(pool.metrics().peak_staging_bytes, cap);
    });
}

#[test]
fn tight_budget_makes_progress_after_immediate_file_failure() {
    with_deadline(|| {
        let payload = vec![0x37; 96 * 1024];
        let broken = TestFile::compressed(&[&payload]);
        let available = TestFile::compressed(&[&payload]);
        let (mut discarded, mut output) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(2, 144 * 1024);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        unsafe {
            file_close(broken.raw);
            queue.enqueue(&broken.request(0, discarded.as_mut_ptr() as usize, 22));
            queue.enqueue(&available.request(0, output.as_mut_ptr() as usize, 23));
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), E_FILE_HANDLE);
        assert_eq!(
            next_event(&events, |e| matches!(e, TestEvent::BeforeDecode(_))),
            TestEvent::BeforeDecode(2)
        );
        assert!(discarded.iter().all(|b| *b == 0));
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_started, 1);
    });
}

#[test]
fn cancellation_of_started_or_prepared_work_keeps_existing_results() {
    with_deadline(|| {
        let payload = vec![0x52; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut first, mut second, mut later) = (
            vec![0; payload.len()],
            vec![0; payload.len()],
            vec![0; payload.len()],
        );
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(2);
        let tag = 0x42;
        unsafe {
            queue.enqueue(&file.request(0, first.as_mut_ptr() as usize, tag));
            queue.enqueue(&file.request(0, second.as_mut_ptr() as usize, tag));
        }
        queue.status(&status, 0);
        queue.submit();
        await_later_preparation(&events);
        queue.cancel(tag);
        assert_eq!(status.result(0), E_PENDING);
        unsafe { queue.enqueue(&file.request(0, later.as_mut_ptr() as usize, tag)) };
        queue.status(&status, 1);
        queue.submit();

        release.send(()).unwrap();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(status.wait(1), S_OK);
        assert_eq!(first, payload);
        assert_eq!(second, payload);
        assert_eq!(later, payload);
        assert_eq!(pool.metrics().jobs_completed, 3);
    });
}

#[test]
fn staging_stays_charged_until_the_other_queue_finishes_retirement() {
    with_deadline(|| {
        let payload = vec![0x91; 96 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut first, mut second) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(2, 144 * 1024);
        let (hook1, events1, release) = gated_hook(TestEvent::BeforeRetire(1));
        let (hook2, events2) = event_hook();
        let q1 = TestQueue::new(Some(pool.clone()), Some(hook1));
        let q2 = TestQueue::new(Some(pool.clone()), Some(hook2));
        let status = TestStatus::new(2);
        unsafe { q1.enqueue(&file.request(0, first.as_mut_ptr() as usize, 1)) };
        q1.status(&status, 0);
        q1.submit();
        next_event(&events1, |e| *e == TestEvent::BeforeRetire(1));
        assert_eq!(pool.metrics().current_staging_bytes, payload.len());
        unsafe { q2.enqueue(&file.request(0, second.as_mut_ptr() as usize, 2)) };
        q2.status(&status, 1);
        q2.submit();
        assert_eq!(receive(&events2), TestEvent::BudgetWait);
        assert_eq!((status.result(0), status.result(1)), (E_PENDING, E_PENDING));

        release.send(()).unwrap();
        assert_eq!((status.wait(0), status.wait(1)), (S_OK, S_OK));
        assert_eq!(first, payload);
        assert_eq!(second, payload);
        let stats = pool.metrics();
        assert_eq!(stats.current_staging_bytes, 0);
        assert!(stats.peak_staging_bytes <= stats.budget_bytes);
        assert!(stats.budget_waits > 0);
    });
}

#[test]
fn failed_worker_task_reports_error_and_preserves_the_next_result() {
    with_deadline(|| {
        let payload = vec![0x46; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut discarded, mut output) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(1, TEST_BUDGET);
        let hook = Arc::new(|event| {
            if event == TestEvent::BeforeDecode(1) {
                panic!("test decoder task failure");
            }
        });
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        unsafe {
            queue.enqueue(&file.request(0, discarded.as_mut_ptr() as usize, 1));
            queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 2));
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), E_ABORT);
        assert!(discarded.iter().all(|b| *b == 0));
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

#[test]
fn parallel_decode_reports_corruption_and_zero_pads_the_next_request() {
    with_deadline(|| {
        let payload = vec![0x2b; 48 * 1024];
        let file = TestFile::new([
            (vec![0; 64], payload.len()),
            (
                miniz_oxide::deflate::compress_to_vec_zlib(&payload, 6),
                payload.len(),
            ),
        ]);
        let mut failed = vec![0x1d; payload.len()];
        let mut padded = vec![0x1d; payload.len() + 4096];
        let pool = test_pool(2, TEST_BUDGET);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);
        let mut request = file.request(1, padded.as_mut_ptr() as usize, 2);
        request[0x18..0x1c].copy_from_slice(&(padded.len() as u32).to_le_bytes());
        request[0x34..0x38].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        unsafe {
            queue.enqueue(&file.request(0, failed.as_mut_ptr() as usize, 1));
            queue.enqueue(&request);
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), E_ZLIB_DATA);
        assert!(failed.iter().all(|byte| *byte == 0x1d));
        assert_eq!(&padded[..payload.len()], payload);
        assert!(padded[payload.len()..].iter().all(|byte| *byte == 0));
        assert_eq!(pool.metrics().jobs_completed, 2);
    });
}

#[test]
fn sequential_file_input_reuses_its_high_water_allocation() {
    const SMALL_PAYLOAD: [u8; 4096] = [0x41; 4096];
    const LARGE_PAYLOAD: [u8; 16 * 1024] = [0x12; 16 * 1024];
    let file = TestFile::compressed(&[&SMALL_PAYLOAD, &LARGE_PAYLOAD]);
    let file_inner = unsafe { inner::<FileInner>(file.raw) };
    let mut output = vec![0u8; LARGE_PAYLOAD.len()];
    let dest = output.as_mut_ptr() as usize;
    let large_request = Request::parse(&file.request(1, dest, 1));
    let small_request = Request::parse(&file.request(0, dest, 2));
    assert!(large_request.source_size > small_request.source_size);
    let mut scratch = Vec::new();

    let result = unsafe { execute(&large_request, Some(file_inner), None, false, None, Some(&mut scratch)) };
    assert_eq!(result, Ok(()));
    assert_eq!(output, LARGE_PAYLOAD);
    assert!(scratch.len() >= large_request.source_size as usize);
    let high_water = (scratch.as_ptr(), scratch.len(), scratch.capacity());

    for (request, payload) in [(&small_request, SMALL_PAYLOAD.as_slice()), (&large_request, LARGE_PAYLOAD.as_slice())] {
        output.fill(0x5a);
        let result = unsafe { execute(request, Some(file_inner), None, false, None, Some(&mut scratch)) };
        assert_eq!(result, Ok(()));
        assert_eq!(&output[..payload.len()], payload);
        assert!(output[payload.len()..].iter().all(|&byte| byte == 0x5a));
        assert_eq!((scratch.as_ptr(), scratch.len(), scratch.capacity()), high_water);
    }
}

#[test]
fn an_oversized_sequential_file_input_does_not_grow_the_cache() {
    let payload = vec![0x8a; MAX_CACHED_FILE_INPUT + 1];
    let file = TestFile::new([(payload.clone(), payload.len() + 1)]);
    let file_inner = unsafe { inner::<FileInner>(file.raw) };
    let mut output = vec![0u8; payload.len()];
    let mut request = Request::parse(&file.request(0, output.as_mut_ptr() as usize, 1));
    request.options = 0;
    request.destination_size = request.source_size;
    let mut cached = vec![0u8; MAX_CACHED_FILE_INPUT];
    let capacity = cached.capacity();

    let result = unsafe { execute(&request, Some(file_inner), None, false, None, Some(&mut cached)) };
    assert_eq!(result, Ok(()));
    assert_eq!(output, payload);
    assert_eq!(cached.capacity(), capacity);
    assert!(cached.iter().all(|&byte| byte == 0));
}

#[test]
fn sequential_short_read_preserves_destination_and_the_next_request_completes() {
    with_deadline(|| {
        let payload = vec![0x47; 4096];
        let file = TestFile::compressed(&[&payload]);
        let mut warm = vec![0x3b; payload.len()];
        let mut output = vec![0x1d; payload.len()];
        let mut failed = vec![0x5a; payload.len()];
        let queue = TestQueue::new(None, None);
        let status = TestStatus::new(3);

        let warm_request = file.request(0, warm.as_mut_ptr() as usize, 1);
        let valid = file.request(0, output.as_mut_ptr() as usize, 3);
        let mut short = file.request(0, failed.as_mut_ptr() as usize, 2);
        short[0x30..0x34].copy_from_slice(&(file.chunks[0].1 + 1).to_le_bytes());
        unsafe { queue.enqueue(&warm_request) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&short) };
        queue.status(&status, 1);
        unsafe { queue.enqueue(&valid) };
        queue.status(&status, 2);
        queue.submit();

        assert_eq!(status.wait(0), S_OK);
        assert_eq!(status.wait(1), E_END_OF_FILE);
        assert_eq!(status.wait(2), S_OK);
        assert!(failed.iter().all(|&byte| byte == 0x5a));
        assert_eq!(warm, payload);
        assert_eq!(output, payload);
    });
}

#[test]
fn request_larger_than_staging_budget_uses_sequential_fallback() {
    with_deadline(|| {
        let payload = vec![0x54; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let pool = test_pool(2, 1024);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1)) };
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_started, 0);
        assert_eq!(pool.metrics().peak_staging_bytes, 0);
    });
}

#[test]
fn queue_close_waits_for_started_preparation() {
    with_deadline(|| {
        let payload = vec![0x3a; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 13)) };
        queue.submit();
        assert_eq!(receive(&events), TestEvent::BeforeDecode(1));

        let raw_queue = queue.0 as usize;
        thread::scope(|scope| {
            let (send_closed, closed) = mpsc::channel();
            let close_worker = scope.spawn(move || {
                unsafe { queue_close(raw_queue as *mut c_void) };
                send_closed.send(()).unwrap();
            });
            wait_until(|| queue.inner().closed.load(Ordering::Acquire));
            assert!(matches!(closed.try_recv(), Err(mpsc::TryRecvError::Empty)));
            release.send(()).unwrap();
            receive(&closed);
            close_worker.join().unwrap();
        });

        assert!(events
            .try_iter()
            .all(|e| !matches!(e, TestEvent::Retired(_))));
        assert!(output.iter().all(|b| *b == 0));
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

#[test]
fn a_cancelled_refusal_after_parallel_work_keeps_status_successful() {
    with_deadline(|| {
        let payload = vec![0x36; 64 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let mut refused_output = vec![0xCD; payload.len()];
        let status = TestStatus::new(1);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(test_pool(2, TEST_BUDGET)), Some(hook));
        let mut refused = file.request(0, refused_output.as_mut_ptr() as usize, 2);
        // BC2 is refused by the upstream decoder.
        refused[..8].copy_from_slice(&(2_u64 << BCPACK_SHIFT).to_le_bytes());
        unsafe {
            queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1));
            queue.enqueue(&refused);
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(receive(&events), TestEvent::BeforeDecode(1));
        queue.cancel(2);
        release.send(()).unwrap();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(queue.inner().errors.lock().unwrap().0, 0);
        assert_eq!(output, payload);
        assert!(refused_output.iter().all(|&byte| byte == 0xCD));
    });
}

#[test]
fn a_destination_decommitted_during_decode_fails_in_fifo_order() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };

    with_deadline(|| {
        let payload = vec![0x51; 64 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let destination = unsafe {
            VirtualAlloc(std::ptr::null(), payload.len(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!destination.is_null());
        let mut next = vec![0; payload.len()];
        let status = TestStatus::new(2);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(test_pool(2, TEST_BUDGET)), Some(hook));
        unsafe { queue.enqueue(&file.request(0, destination as usize, 1)) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&file.request(0, next.as_mut_ptr() as usize, 2)) };
        queue.status(&status, 1);
        queue.submit();
        assert_eq!(receive(&events), TestEvent::BeforeDecode(1));
        let decommitted = unsafe { VirtualFree(destination, payload.len(), MEM_DECOMMIT) };
        release.send(()).unwrap();
        assert_ne!(decommitted, 0);
        assert_eq!(status.wait(0), E_ACCESS_VIOLATION);
        assert_eq!(status.wait(1), S_OK);
        assert_eq!(next, payload);
        assert_ne!(unsafe { VirtualFree(destination, 0, MEM_RELEASE) }, 0);
    });
}

#[test]
fn parallel_decompress_defaults_on_and_gates_on_ram_headroom() {
    assert_eq!(PARALLEL_MIN_AVAIL_PHYS, 128 << 20);
    assert!(parse_parallel_enabled(None));
    assert!(parse_parallel_enabled(Some("")));
    assert!(parse_parallel_enabled(Some("1")));
    assert!(parse_parallel_enabled(Some(" true ")));
    assert!(parse_parallel_enabled(Some("ON")));
    assert!(!parse_parallel_enabled(Some("0")));
    assert!(!parse_parallel_enabled(Some(" 0 ")));
    assert!(!parse_parallel_enabled(Some("false")));
    assert!(!parse_parallel_enabled(Some("FALSE")));
    assert!(!parse_parallel_enabled(Some("off")));
    assert!(!parse_parallel_enabled(Some(" OFF ")));
    // Wine/PS5 defaults off until console-measured, while still honoring explicit opt-in/out.
    assert!(!parse_parallel_enabled_for(None, true));
    assert!(!parse_parallel_enabled_for(Some(""), true));
    assert!(parse_parallel_enabled_for(Some("1"), true));
    assert!(parse_parallel_enabled_for(Some("true"), true));
    assert!(!parse_parallel_enabled_for(Some("0"), true));
    assert!(parallel_ram_headroom_ok(Some(PARALLEL_MIN_AVAIL_PHYS)));
    assert!(!parallel_ram_headroom_ok(Some(PARALLEL_MIN_AVAIL_PHYS - 1)));
    assert!(parallel_ram_headroom_ok(None));

    // Lock-free 250 ms TTL cache avoids redundant GlobalMemoryStatusEx syscalls within the window
    // and refreshes promptly once >= 250 ms elapse.
    let at_slot = AtomicU64::new(0);
    let val_slot = AtomicU64::new(u64::MAX);
    let mut queries = 0usize;
    let first = cached_avail_phys_with(1_000, &at_slot, &val_slot, || {
        queries += 1;
        Some(256 << 20)
    });
    assert_eq!(first, Some(256 << 20));
    assert_eq!(queries, 1);
    let cached = cached_avail_phys_with(1_249, &at_slot, &val_slot, || {
        queries += 1;
        Some(64 << 20)
    });
    assert_eq!(cached, Some(256 << 20), "within 250 ms TTL must reuse cached value");
    assert_eq!(queries, 1);
    let refreshed = cached_avail_phys_with(1_250, &at_slot, &val_slot, || {
        queries += 1;
        Some(64 << 20)
    });
    assert_eq!(refreshed, Some(64 << 20), "at >= 250 ms TTL must refresh");
    assert_eq!(queries, 2);
}

#[test]
fn default_pool_sizing_scales_workers_and_staging_budget_by_ram_and_cpus() {
    assert_eq!(default_pool_sizing(8, 12), (2, 16));
    assert_eq!(default_pool_sizing(16, 16), (4, 32));
    assert_eq!(default_pool_sizing(16, 4), (2, 32));
    assert_eq!(default_pool_sizing(24, 16), (6, 48));
    assert_eq!(default_pool_sizing(32, 24), (8, 64));
    assert_eq!(default_pool_sizing(16, 1), (1, 32));
}

fn bcpack_fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/data/bcpack")
            .join(name),
    )
    .expect("read bcpack test fixture")
}

impl TestFile {
    fn from_raw_chunks(chunks: impl IntoIterator<Item = Vec<u8>>) -> Self {
        static NEXT_RAW_FILE: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "ucl-dstorage-raw-{}-{}.bin",
            std::process::id(),
            NEXT_RAW_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut test_file = Self {
            raw: null_mut(),
            path,
            chunks: Vec::new(),
        };
        let mut file = std::fs::File::create(&test_file.path).unwrap();
        let mut offset = 0u64;
        for bytes in chunks {
            file.write_all(&bytes).unwrap();
            let len = bytes.len() as u32;
            test_file.chunks.push((offset, len, len));
            offset += u64::from(len);
        }
        drop(file);
        let wide: Vec<_> = test_file
            .path
            .as_os_str()
            .encode_wide()
            .chain([0])
            .collect();
        assert_eq!(
            unsafe { factory_open_file(null_mut(), wide.as_ptr(), &IID_FILE, &mut test_file.raw) },
            S_OK
        );
        test_file
    }

    fn custom_request(
        &self,
        chunk: usize,
        options: u64,
        destination: usize,
        dest_size: u32,
        intermediate_size: u32,
        tag: u64,
    ) -> [u8; REQUEST_BYTES] {
        let (offset, src_len, _) = self.chunks[chunk];
        let mut bytes = [0u8; REQUEST_BYTES];
        bytes[0..8].copy_from_slice(&options.to_le_bytes());
        bytes[8..16].copy_from_slice(&(destination as u64).to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&dest_size.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&(self.raw as u64).to_le_bytes());
        bytes[0x28..0x30].copy_from_slice(&offset.to_le_bytes());
        bytes[0x30..0x34].copy_from_slice(&src_len.to_le_bytes());
        bytes[0x34..0x38].copy_from_slice(&intermediate_size.to_le_bytes());
        bytes[0x38..0x40].copy_from_slice(&tag.to_le_bytes());
        bytes
    }
}

#[test]
fn parallel_bcpack_worker_pool_dispatch_below_normal_priority_and_two_stage_correctness() {
    with_deadline(|| {
        // Use BC4 (8-byte blocks) and BC7 (16-byte blocks) so parallel test execution never
        // perturbs `stats().bcpack_unpacked["BC1"]` asserted by `bcpack_bc1_requests_through_the_queue`.
        let bc4_src = bcpack_fixture("bc4-16-1.bin");
        let bc7_src = bcpack_fixture("bc7-8192-3.bin");
        let bc4_len = 16 * 8;
        let bc7_len = 8192 * 8;
        let expected_bc4 = crate::hle::bcpack::decode(4, &bc4_src, bc4_len).unwrap();
        let expected_bc7 = crate::hle::bcpack::decode(7, &bc7_src, bc7_len).unwrap();

        // Pad BC7 stream with ignored trailing zeroes so zlib compresses strictly smaller than
        // intermediate_size, exercising exact two-stage (intermediate_size != 0) as well as 0.
        let mut bc7_padded = bc7_src.clone();
        bc7_padded.resize(bc7_src.len() + 2048, 0);
        let bc7_zipped_exact = miniz_oxide::deflate::compress_to_vec_zlib(&bc7_padded, 6);
        assert!(bc7_zipped_exact.len() < bc7_padded.len());
        let bc7_zipped_lenient = miniz_oxide::deflate::compress_to_vec_zlib(&bc7_src, 6);

        let file = TestFile::from_raw_chunks([bc4_src, bc7_src, bc7_zipped_exact, bc7_zipped_lenient]);
        let mut out_bc4 = vec![0u8; bc4_len];
        let mut out_bc7 = vec![0u8; bc7_len];
        let mut out_zlib_exact = vec![0u8; bc7_len];
        let mut out_zlib_lenient = vec![0u8; bc7_len];

        let pool = test_pool(2, TEST_BUDGET);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);

        let bc4_opt = 4u64 << BCPACK_SHIFT;
        let bc7_opt = 7u64 << BCPACK_SHIFT;
        unsafe {
            queue.enqueue(&file.custom_request(0, bc4_opt, out_bc4.as_mut_ptr() as usize, bc4_len as u32, 0, 1));
            queue.enqueue(&file.custom_request(1, bc7_opt, out_bc7.as_mut_ptr() as usize, bc7_len as u32, 0, 2));
            queue.enqueue(&file.custom_request(
                2,
                ZLIB_BIT | bc7_opt,
                out_zlib_exact.as_mut_ptr() as usize,
                bc7_len as u32,
                bc7_padded.len() as u32,
                3,
            ));
            queue.enqueue(&file.custom_request(
                3,
                ZLIB_BIT | bc7_opt,
                out_zlib_lenient.as_mut_ptr() as usize,
                bc7_len as u32,
                0,
                4,
            ));
        }
        queue.status(&status, 0);
        queue.submit();

        assert_eq!(status.wait(0), S_OK);
        assert_eq!(out_bc4, expected_bc4);
        assert_eq!(out_bc7, expected_bc7);
        assert_eq!(out_zlib_exact, expected_bc7);
        assert_eq!(out_zlib_lenient, expected_bc7);

        let metrics = pool.metrics();
        assert_eq!(metrics.bcpack_jobs, 4);
        assert_eq!(metrics.jobs_completed, 4);
        assert_eq!(metrics.current_staging_bytes, 0);
        assert_eq!(
            metrics.worker_priority,
            windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
            "DirectStorage decompression workers must run at THREAD_PRIORITY_BELOW_NORMAL"
        );

        // On a 1-worker pool, back-to-back BCPack tasks reuse the worker's scratch allocation.
        let single_pool = test_pool(1, TEST_BUDGET);
        let single_queue = TestQueue::new(Some(single_pool.clone()), None);
        let single_status = TestStatus::new(1);
        let mut r1 = vec![0u8; bc7_len];
        let mut r2 = vec![0u8; bc7_len];
        unsafe {
            single_queue.enqueue(&file.custom_request(1, bc7_opt, r1.as_mut_ptr() as usize, bc7_len as u32, 0, 10));
            single_queue.enqueue(&file.custom_request(1, bc7_opt, r2.as_mut_ptr() as usize, bc7_len as u32, 0, 11));
        }
        single_queue.status(&single_status, 0);
        single_queue.submit();
        assert_eq!(single_status.wait(0), S_OK);
        assert_eq!(r1, expected_bc7);
        assert_eq!(r2, expected_bc7);
        assert_eq!(single_pool.metrics().bcpack_jobs, 2);
        assert!(
            single_pool.metrics().scratch_reuses >= 1,
            "single worker must reuse bcpack scratch across consecutive requests"
        );
    });
}

#[test]
fn worker_scratch_reuses_below_cap_and_shrinks_above_4mib_cap() {
    let bc7_src = bcpack_fixture("bc7-8192-3.bin");
    let out_len = 8192 * 8;
    let expected = crate::hle::bcpack::decode(7, &bc7_src, out_len).unwrap();
    let mut dst = vec![0u8; out_len];
    let mut scratch = WorkerScratch::default();

    // First decode populates scratch below MAX_RETAINED_SCRATCH_BYTES.
    crate::hle::bcpack::decode_into(7, &bc7_src, &mut dst, &mut scratch.bcpack_records).unwrap();
    assert_eq!(dst, expected);
    scratch.trim_to(MAX_RETAINED_SCRATCH_BYTES);
    assert_eq!(scratch.bcpack_records.len(), 0);
    let retained_ptr = scratch.bcpack_records.as_ptr();
    let retained_cap = scratch.bcpack_records.capacity();
    assert!(retained_cap > 0 && retained_cap <= MAX_RETAINED_SCRATCH_BYTES);

    // Second decode reuses the exact same allocation with zero reallocation.
    dst.fill(0);
    crate::hle::bcpack::decode_into(7, &bc7_src, &mut dst, &mut scratch.bcpack_records).unwrap();
    assert_eq!(dst, expected);
    assert_eq!(scratch.bcpack_records.as_ptr(), retained_ptr);
    assert_eq!(scratch.bcpack_records.capacity(), retained_cap);

    // A transient spike above MAX_RETAINED_SCRATCH_BYTES (4 MiB) is shrunk back to the cap.
    let spike = MAX_RETAINED_SCRATCH_BYTES + 1024 * 1024;
    WorkerScratch::prepare_zeroed(&mut scratch.stage1, spike);
    WorkerScratch::prepare_zeroed(&mut scratch.bcpack_records, spike);
    WorkerScratch::prepare_zeroed(&mut scratch.output, spike);
    assert!(scratch.stage1.capacity() > MAX_RETAINED_SCRATCH_BYTES);
    assert!(scratch.bcpack_records.capacity() > MAX_RETAINED_SCRATCH_BYTES);
    assert!(scratch.output.capacity() > MAX_RETAINED_SCRATCH_BYTES);

    scratch.trim_to(MAX_RETAINED_SCRATCH_BYTES);
    assert_eq!((scratch.stage1.len(), scratch.bcpack_records.len(), scratch.output.len()), (0, 0, 0));
    assert!(scratch.stage1.capacity() <= MAX_RETAINED_SCRATCH_BYTES);
    assert!(scratch.bcpack_records.capacity() <= MAX_RETAINED_SCRATCH_BYTES);
    assert!(scratch.output.capacity() <= MAX_RETAINED_SCRATCH_BYTES);
}

#[test]
fn bounded_hol_bypass_allows_four_disjoint_reads_and_blocks_fifth_and_barriers() {
    with_deadline(|| {
        let bc7_src = bcpack_fixture("bc7-8192-3.bin");
        let bc_len = 8192 * 8;
        let expected_bc7 = crate::hle::bcpack::decode(7, &bc7_src, bc_len).unwrap();
        let small_payloads: [Vec<u8>; 5] = std::array::from_fn(|i| vec![0x30 + i as u8; 1024]);

        let mut chunks = Vec::with_capacity(6);
        chunks.push(bc7_src);
        chunks.extend(small_payloads.iter().cloned());
        let file = TestFile::from_raw_chunks(chunks);

        let mut bc_out = vec![0u8; bc_len];
        let mut small_outs: [Vec<u8>; 5] = std::array::from_fn(|_| vec![0xCC; 1024]);

        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::with_desc(64, &IID_QUEUE_X1, Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        let event = completion_event();

        let bc7_opt = 7u64 << BCPACK_SHIFT;
        unsafe {
            queue.enqueue(&file.custom_request(0, bc7_opt, bc_out.as_mut_ptr() as usize, bc_len as u32, 0, 1));
            for i in 0..5 {
                queue.enqueue(&file.custom_request(
                    i + 1,
                    0,
                    small_outs[i].as_mut_ptr() as usize,
                    1024,
                    0,
                    (i + 2) as u64,
                ));
            }
        }
        queue.enqueue_set_event(&event);
        queue.status(&status, 0);
        queue.submit();

        // Hold heavy BCPack seq=1 inside the worker: worker emits BeforeDecode(1) concurrently
        // with the queue thread bypassing the first 4 disjoint direct reads.
        let mut saw_before_decode = false;
        let mut bypassed = Vec::with_capacity(MAX_HOL_BYPASS);
        for _ in 0..(1 + MAX_HOL_BYPASS) {
            match receive(&events) {
                TestEvent::BeforeDecode(1) => {
                    assert!(!saw_before_decode);
                    saw_before_decode = true;
                }
                TestEvent::Bypassed(seq) => bypassed.push(seq),
                other => panic!("unexpected event before release: {other:?}"),
            }
        }
        assert!(saw_before_decode);
        assert_eq!(bypassed, (2..=(1 + MAX_HOL_BYPASS as u64)).collect::<Vec<_>>());
        for i in 0..MAX_HOL_BYPASS {
            assert_eq!(small_outs[i], small_payloads[i], "bypassed read #{i} must complete ahead of BCPack");
        }
        // The 5th read exceeds MAX_HOL_BYPASS (4) and must wait for seq=1 to drain, as must Event/Status.
        assert!(
            matches!(events.recv_timeout(Duration::from_millis(50)), Err(mpsc::RecvTimeoutError::Timeout)),
            "5th consecutive read must not bypass past MAX_HOL_BYPASS={MAX_HOL_BYPASS}"
        );
        assert!(small_outs[4].iter().all(|&b| b == 0xCC), "5th read must not write before drain");
        assert_eq!(status.result(0), E_PENDING);
        assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 0) }, WAIT_TIMEOUT);

        // Release seq=1: BCPack retires, then 5th read runs, then Event and Status complete.
        release.send(()).unwrap();
        assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), TIMEOUT.as_millis() as u32) }, WAIT_OBJECT_0);
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(bc_out, expected_bc7);
        assert_eq!(small_outs[4], small_payloads[4]);
        assert_eq!(pool.metrics().bcpack_jobs, 1);
    });
}

#[test]
fn hol_bypass_respects_overlapping_dest_raw_source_and_fifo_error_order() {
    // 1. Pure conflict predicate unit checks (WAW, RAW, adjacency, physical pages, zero-len).
    let make_req = |options: u64, dst: u64, dst_size: u32, src: u64, src_size: u32| Request {
        options,
        destination: dst,
        destination_size: dst_size,
        source: src,
        source_size: src_size,
        ..Default::default()
    };
    let flight = make_req(7u64 << BCPACK_SHIFT, 0x10_0000, 4096, 0, 256);
    assert!(!requests_may_conflict(&make_req(0, 0x10_1000, 1024, 0, 1024), &flight), "adjacent disjoint");
    assert!(requests_may_conflict(&make_req(0, 0x10_0FFF, 16, 0, 16), &flight), "1-byte tail WAW overlap");
    assert!(requests_may_conflict(&make_req(0, 0x10_0000, 4096, 0, 4096), &flight), "exact WAW overlap");
    assert!(
        requests_may_conflict(&make_req(SOURCE_MEMORY_BIT, 0x20_0000, 64, 0x10_0800, 64), &flight),
        "memory-source RAW overlap against in-flight destination"
    );
    assert!(
        !requests_may_conflict(&make_req(SOURCE_MEMORY_BIT, 0x20_0000, 64, 0x30_0000, 64), &flight),
        "disjoint memory source and destination"
    );
    assert!(
        requests_may_conflict(&make_req(DEST_PHYS_PAGES_BIT, 0x20_0000, 64, 0, 64), &flight),
        "physical-page candidate must not bypass"
    );
    assert!(
        requests_may_conflict(
            &make_req(0, 0x20_0000, 64, 0, 64),
            &make_req(DEST_PHYS_PAGES_BIT | (7u64 << BCPACK_SHIFT), 0x10_0000, 4096, 0, 256),
        ),
        "physical-page in-flight must not be bypassed"
    );
    assert!(!requests_may_conflict(&make_req(0, 0x10_0000, 0, 0, 0), &flight), "zero-len never overlaps");

    // 2. Live overlapping WAW test: small read targeting seq=1's destination MUST drain FIFO.
    with_deadline(|| {
        let bc7_src = bcpack_fixture("bc7-8192-3.bin");
        let bc_len = 8192 * 8;
        let expected_bc7 = crate::hle::bcpack::decode(7, &bc7_src, bc_len).unwrap();
        let overwrite = vec![0xA5u8; 1024];
        let file = TestFile::from_raw_chunks([bc7_src, overwrite.clone()]);
        let mut shared_buf = vec![0u8; bc_len];

        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool), Some(hook));
        let status = TestStatus::new(1);

        unsafe {
            queue.enqueue(&file.custom_request(0, 7u64 << BCPACK_SHIFT, shared_buf.as_mut_ptr() as usize, bc_len as u32, 0, 1));
            queue.enqueue(&file.custom_request(1, 0, shared_buf.as_mut_ptr() as usize, 1024, 0, 2));
        }
        queue.status(&status, 0);
        queue.submit();

        assert_eq!(receive(&events), TestEvent::BeforeDecode(1));
        assert!(
            matches!(events.recv_timeout(Duration::from_millis(50)), Err(mpsc::RecvTimeoutError::Timeout)),
            "overlapping destination read must not bypass in-flight BCPack"
        );
        assert!(shared_buf.iter().all(|&b| b == 0), "overlapping read must wait until BCPack retires");

        release.send(()).unwrap();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(&shared_buf[..1024], overwrite.as_slice(), "later overlapping read must win FIFO");
        assert_eq!(&shared_buf[1024..], &expected_bc7[1024..], "earlier BCPack tail must remain intact");
    });

    // 3. Live FIFO error-order test: bypassed small read failure must not overtake seq=1's error,
    //    and both failures must be accounted for once FIFO retirement completes.
    with_deadline(|| {
        let corrupt_bc7 = vec![0xFFu8; 16];
        let small = vec![0x11u8; 64];
        let file = TestFile::from_raw_chunks([corrupt_bc7, small]);
        let mut bc_out = vec![0u8; 64];
        let mut small_out = vec![0x55u8; 128];

        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool), Some(hook));
        let status = TestStatus::new(1);

        // Request 2 asks for 128 bytes starting at chunk 1 (which only has 64 bytes -> E_END_OF_FILE).
        let mut short_read = file.custom_request(1, 0, small_out.as_mut_ptr() as usize, 128, 0, 2);
        short_read[0x30..0x34].copy_from_slice(&128u32.to_le_bytes());

        unsafe {
            queue.enqueue(&file.custom_request(0, 7u64 << BCPACK_SHIFT, bc_out.as_mut_ptr() as usize, 64, 0, 1));
            queue.enqueue(&short_read);
        }
        queue.status(&status, 0);
        queue.submit();

        let first_two = [receive(&events), receive(&events)];
        assert!(first_two.contains(&TestEvent::BeforeDecode(1)));
        assert!(first_two.contains(&TestEvent::Bypassed(2)));
        release.send(()).unwrap();
        assert_eq!(
            status.wait(0),
            E_DECOMPRESSION,
            "FIFO first error must come from seq=1 (E_DECOMPRESSION), not bypassed seq=2 (E_END_OF_FILE)"
        );
        let errors = queue.inner().errors.lock().unwrap();
        assert_eq!(errors.0, 2, "both seq=1 and deferred bypassed seq=2 failures must be recorded");
        assert_eq!(errors.1.as_ref().unwrap().hr, E_DECOMPRESSION);
    });
}

#[test]
fn parallel_bcpack_kill_switch_env_and_queue_override_disables_pool_and_hol_bypass() {
    assert!(parse_parallel_bcpack_env(None));
    assert!(parse_parallel_bcpack_env(Some("")));
    assert!(parse_parallel_bcpack_env(Some("1")));
    assert!(parse_parallel_bcpack_env(Some("true")));
    assert!(parse_parallel_bcpack_env(Some("auto")));
    assert!(!parse_parallel_bcpack_env(Some("0")));
    assert!(!parse_parallel_bcpack_env(Some(" 0 ")));
    assert!(!parse_parallel_bcpack_env(Some("false")));
    assert!(!parse_parallel_bcpack_env(Some("FALSE")));
    assert!(!parse_parallel_bcpack_env(Some("off")));
    assert!(!parse_parallel_bcpack_env(Some("Off")));

    with_deadline(|| {
        let bc7_src = bcpack_fixture("bc7-8192-3.bin");
        let bc_len = 8192 * 8;
        let expected_bc7 = crate::hle::bcpack::decode(7, &bc7_src, bc_len).unwrap();
        let small_payload = vec![0x77u8; 512];
        let file = TestFile::from_raw_chunks([bc7_src, small_payload.clone()]);

        let mut bc_out = vec![0u8; bc_len];
        let mut small_out = vec![0u8; 512];

        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        assert!(queue.inner().parallel_bcpack_override.set(false).is_ok());
        let status = TestStatus::new(1);

        unsafe {
            queue.enqueue(&file.custom_request(0, 7u64 << BCPACK_SHIFT, bc_out.as_mut_ptr() as usize, bc_len as u32, 0, 1));
            queue.enqueue(&file.custom_request(1, 0, small_out.as_mut_ptr() as usize, 512, 0, 2));
        }
        queue.status(&status, 0);
        queue.submit();

        assert_eq!(status.wait(0), S_OK);
        assert_eq!(bc_out, expected_bc7);
        assert_eq!(small_out, small_payload);
        assert_eq!(pool.metrics().bcpack_jobs, 0, "kill switch must keep BCPack off the worker pool");
        assert_eq!(pool.metrics().jobs_started, 0);
        assert!(
            events.try_iter().all(|e| !matches!(e, TestEvent::Bypassed(_))),
            "kill switch must disable HoL bypass"
        );
    });
}

#[test]
fn bcpack_and_two_stage_charge_accounts_for_scratch_and_runs_single_large_request_without_deadlock() {
    let budget = 512 * 1024;
    let pool = test_pool(2, budget);
    let queue = TestQueue::new(Some(pool.clone()), None);
    let pipeline = Pipeline::new(queue.inner(), pool.clone());

    let req = Request {
        source_size: 16 * 1024,
        destination_size: 64 * 1024,
        ..Default::default()
    };
    let zlib_charge = pipeline.charge(&req, DecodeKind::Zlib { target_size: 64 * 1024 }).unwrap();
    assert_eq!(zlib_charge.scratch, 0);
    assert_eq!(zlib_charge.total, 16 * 1024 + 64 * 1024 + CODEC_STATE_BYTES);

    let bc_charge = pipeline.charge(&req, DecodeKind::Bcpack { mode: 7 }).unwrap();
    assert_eq!(bc_charge.scratch, 2 * 64 * 1024);
    assert_eq!(bc_charge.total, 16 * 1024 + 64 * 1024 + 2 * 64 * 1024);

    let two_stage_charge = pipeline
        .charge(&req, DecodeKind::ZlibThenBcpack { mode: 7, stage1_limit: 48 * 1024, exact_stage1: true })
        .unwrap();
    assert_eq!(two_stage_charge.scratch, 2 * 64 * 1024 + 48 * 1024);
    assert_eq!(
        two_stage_charge.total,
        16 * 1024 + 64 * 1024 + CODEC_STATE_BYTES + 2 * 64 * 1024 + 48 * 1024
    );

    // Base staging (16 + 256 = 272 KiB) fits inside 512 KiB budget, while base + 512 KiB scratch
    // exceeds it: charge clamps cleanly to budget.max so a single large request runs exclusively
    // without deadlocking.
    let large_req = Request {
        source_size: 16 * 1024,
        destination_size: 256 * 1024,
        ..Default::default()
    };
    let clamped = pipeline.charge(&large_req, DecodeKind::Bcpack { mode: 7 }).unwrap();
    assert_eq!(clamped.total, budget);
    assert_eq!(clamped.scratch, budget - (16 * 1024 + 256 * 1024));

    // Base staging larger than budget.max still falls back to sequential execution.
    let oversized_req = Request {
        source_size: 16 * 1024,
        destination_size: 512 * 1024,
        ..Default::default()
    };
    assert!(pipeline.charge(&oversized_req, DecodeKind::Bcpack { mode: 7 }).is_none());
    drop(pipeline);
    drop(queue);
    drop(pool);

    // Live execution under a tight budget where `base < budget < base + 2*output`: seq=1 clamps to
    // the full budget, runs without deadlock, and forces seq=2 to wait until seq=1 finishes.
    with_deadline(|| {
        let bc7_src = bcpack_fixture("bc7-8192-3.bin");
        let bc_len = 8192 * 8;
        let expected_bc7 = crate::hle::bcpack::decode(7, &bc7_src, bc_len).unwrap();
        let tight_budget = bc7_src.len() + bc_len + 16 * 1024;
        assert!(tight_budget < bc7_src.len() + bc_len + 2 * bc_len);

        let file = TestFile::from_raw_chunks([bc7_src]);
        let mut out1 = vec![0u8; bc_len];
        let mut out2 = vec![0u8; bc_len];
        let tight_pool = test_pool(2, tight_budget);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let tight_queue = TestQueue::new(Some(tight_pool.clone()), Some(hook));
        assert!(tight_queue.inner().parallel_bcpack_override.set(true).is_ok());
        let status = TestStatus::new(1);

        let bc7_opt = 7u64 << BCPACK_SHIFT;
        unsafe {
            tight_queue.enqueue(&file.custom_request(0, bc7_opt, out1.as_mut_ptr() as usize, bc_len as u32, 0, 1));
            tight_queue.enqueue(&file.custom_request(0, bc7_opt, out2.as_mut_ptr() as usize, bc_len as u32, 0, 2));
        }
        tight_queue.status(&status, 0);
        tight_queue.submit();

        let first_two = [receive(&events), receive(&events)];
        assert!(first_two.contains(&TestEvent::BeforeDecode(1)));
        assert!(first_two.contains(&TestEvent::BudgetWait));
        release.send(()).unwrap();

        assert_eq!(status.wait(0), S_OK);
        assert_eq!(out1, expected_bc7);
        assert_eq!(out2, expected_bc7);
        let metrics = tight_pool.metrics();
        assert_eq!(metrics.bcpack_jobs, 2);
        assert_eq!(metrics.current_staging_bytes, 0);
        assert!(metrics.budget_waits >= 1);
    });
}

#[test]
fn batch_needs_parallel_decompress_filters_plain_memory_and_bcpack_batches() {
    let make_entry = |options: u64| Entry::Request {
        seq: 1,
        req: Request { options, source_size: 256, destination_size: 1024, ..Default::default() },
        file: None,
        dest_pages: None,
        dest_on_stack: false,
        src_pages: None,
    };

    let file_queue = TestQueue::new(None, None);
    assert!(file_queue.inner().parallel_bcpack_override.set(true).is_ok());

    let mut mem_desc = [0u8; 0x18];
    mem_desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory source
    mem_desc[8..10].copy_from_slice(&64u16.to_le_bytes());
    mem_desc[10] = 2; // DSTORAGE_PRIORITY_REALTIME required for memory-source queues
    let mut mem_raw = null_mut();
    assert_eq!(
        unsafe { factory_create_queue(null_mut(), mem_desc.as_ptr(), &IID_QUEUE, &mut mem_raw) },
        S_OK
    );
    let mem_queue = TestQueue(mem_raw);
    assert!(mem_queue.inner().pool_override.set(None).is_ok());
    assert!(mem_queue.inner().parallel_bcpack_override.set(true).is_ok());

    let disabled_queue = TestQueue::new(None, None);
    assert!(disabled_queue.inner().parallel_bcpack_override.set(false).is_ok());

    // Plain file reads, plain memory copies, memory-source zlib, swizzled, and unsupported BC2 stay inline.
    assert!(!batch_needs_parallel_decompress(file_queue.inner(), &[]));
    assert!(!batch_needs_parallel_decompress(file_queue.inner(), &[make_entry(0)]));
    assert!(!batch_needs_parallel_decompress(file_queue.inner(), &[make_entry(SOURCE_MEMORY_BIT)]));
    assert!(!batch_needs_parallel_decompress(mem_queue.inner(), &[make_entry(SOURCE_MEMORY_BIT)]));
    assert!(!batch_needs_parallel_decompress(file_queue.inner(), &[make_entry(SOURCE_MEMORY_BIT | ZLIB_BIT)]));
    assert!(!batch_needs_parallel_decompress(mem_queue.inner(), &[make_entry(SOURCE_MEMORY_BIT | ZLIB_BIT)]));
    assert!(!batch_needs_parallel_decompress(
        file_queue.inner(),
        &[make_entry((1u64 << SWIZZLE_SHIFT) | (7u64 << BCPACK_SHIFT))],
    ));
    assert!(!batch_needs_parallel_decompress(file_queue.inner(), &[make_entry(2u64 << BCPACK_SHIFT)]));

    // Supported BCPack, two-stage Zlib+BCPack, and file-backed Zlib (including physical-page
    // destinations) activate parallel decompression.
    assert!(batch_needs_parallel_decompress(file_queue.inner(), &[make_entry(ZLIB_BIT)]));
    assert!(batch_needs_parallel_decompress(
        file_queue.inner(),
        &[make_entry(ZLIB_BIT | DEST_PHYS_PAGES_BIT)],
    ));
    assert!(batch_needs_parallel_decompress(file_queue.inner(), &[make_entry(7u64 << BCPACK_SHIFT)]));
    assert!(batch_needs_parallel_decompress(mem_queue.inner(), &[make_entry(7u64 << BCPACK_SHIFT)]));
    assert!(batch_needs_parallel_decompress(
        file_queue.inner(),
        &[make_entry(0), make_entry(ZLIB_BIT | (7u64 << BCPACK_SHIFT))],
    ));
    assert!(!batch_needs_parallel_decompress(disabled_queue.inner(), &[make_entry(7u64 << BCPACK_SHIFT)]));
}

#[test]
fn parallel_zlib_into_physical_pages_decodes_on_workers_and_delivers_fifo() {
    with_deadline(|| {
        // Two 128 KiB (2 x 64 KiB physical pages) compressed payloads plus one 65-page (> 64
        // stack cap) test verifying both stack-backed and heap-fallback `deliver_physical_pages`.
        let p1: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        let p2: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 53 + 19) & 0xFF) as u8).collect();
        let p3: Vec<u8> = (0..(65 * 64 * 1024)).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        let file = TestFile::compressed(&[&p1, &p2, &p3]);

        let alloc_pages = |count: usize| -> Vec<usize> {
            let mut n = count;
            let mut pages = vec![0usize; count];
            let ok = unsafe {
                crate::hle::kernelx::AllocateTitlePhysicalPages(
                    null_mut(),
                    0,
                    &mut n,
                    pages.as_mut_ptr(),
                )
            };
            assert_ne!(ok, 0, "AllocateTitlePhysicalPages({count}) failed");
            assert_eq!(n, count);
            pages
        };
        struct PhysGuard(Vec<usize>);
        impl Drop for PhysGuard {
            fn drop(&mut self) {
                if !self.0.is_empty() {
                    unsafe {
                        let _ = crate::hle::kernelx::FreeTitlePhysicalPages(
                            null_mut(),
                            self.0.len(),
                            self.0.as_mut_ptr(),
                        );
                    }
                }
            }
        }

        let pages1 = PhysGuard(alloc_pages(2));
        let pages2 = PhysGuard(alloc_pages(2));
        let pages3 = PhysGuard(alloc_pages(65));

        // 8 MiB budget so the 4.16 MiB 65-page payload also decodes on the worker pool.
        let pool = test_pool(2, 8 * 1024 * 1024);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);

        let phys_zlib = ZLIB_BIT | DEST_PHYS_PAGES_BIT;
        unsafe {
            queue.enqueue(&file.custom_request(
                0,
                phys_zlib,
                pages1.0.as_ptr() as usize,
                p1.len() as u32,
                0,
                1,
            ));
            queue.enqueue(&file.custom_request(
                1,
                phys_zlib,
                pages2.0.as_ptr() as usize,
                p2.len() as u32,
                0,
                2,
            ));
            queue.enqueue(&file.custom_request(
                2,
                phys_zlib,
                pages3.0.as_ptr() as usize,
                p3.len() as u32,
                0,
                3,
            ));
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), S_OK);

        let metrics = pool.metrics();
        assert_eq!(
            metrics.jobs_started, 3,
            "all 3 DestinationIsPhysicalPages zlib requests must decode on parallel workers"
        );
        assert_eq!(metrics.jobs_completed, 3);
        assert_eq!(metrics.current_staging_bytes, 0);

        let mut got1 = vec![0u8; p1.len()];
        let mut got2 = vec![0u8; p2.len()];
        let mut got3 = vec![0u8; p3.len()];
        assert!(unsafe { crate::hle::kernelx::read_physical_pages(&pages1.0, 0, &mut got1) });
        assert!(unsafe { crate::hle::kernelx::read_physical_pages(&pages2.0, 0, &mut got2) });
        assert!(unsafe { crate::hle::kernelx::read_physical_pages(&pages3.0, 0, &mut got3) });
        assert_eq!(got1, p1);
        assert_eq!(got2, p2);
        assert_eq!(got3, p3);
    });
}

#[test]
fn parallel_zlib_into_physical_pages_drains_before_memory_source_read() {
    with_deadline(|| {
        let p1: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 29 + 11) & 0xFF) as u8).collect();
        let file = TestFile::compressed(&[&p1]);
        let mut n = 2usize;
        let mut pages = vec![0usize; 2];
        assert_ne!(
            unsafe { crate::hle::kernelx::AllocateTitlePhysicalPages(null_mut(), 0, &mut n, pages.as_mut_ptr()) },
            0
        );
        struct PhysGuard(Vec<usize>);
        impl Drop for PhysGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = crate::hle::kernelx::FreeTitlePhysicalPages(null_mut(), self.0.len(), self.0.as_mut_ptr());
                }
            }
        }
        let pages = PhysGuard(pages);
        let mut read_out = vec![0u8; p1.len()];

        let pool = test_pool(2, TEST_BUDGET);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let phys_zlib = ZLIB_BIT | DEST_PHYS_PAGES_BIT;
        let file_req = Request {
            options: phys_zlib,
            source: file.raw as u64,
            source_size: file.chunks[0].1,
            offset: file.chunks[0].0,
            destination: pages.0.as_ptr() as u64,
            destination_size: p1.len() as u32,
            ..Default::default()
        };
        let mem_read_req = Request {
            options: SOURCE_MEMORY_BIT | SOURCE_PHYS_PAGES_BIT,
            source: pages.0.as_ptr() as u64,
            source_size: p1.len() as u32,
            destination: read_out.as_mut_ptr() as u64,
            destination_size: p1.len() as u32,
            ..Default::default()
        };
        let batch = vec![
            Entry::Request {
                seq: 1,
                req: file_req,
                file: Some(Arc::clone(unsafe { inner::<FileInner>(file.raw) })),
                dest_pages: Some(pages.0.clone()),
                dest_on_stack: false,
                src_pages: None,
            },
            Entry::Request {
                seq: 2,
                req: mem_read_req,
                file: None,
                dest_pages: None,
                dest_on_stack: false,
                src_pages: Some(pages.0.clone()),
            },
        ];
        let mut since_status = S_OK;
        let mut file_input = Vec::new();
        let mut seq_scratch = WorkerScratch::default();
        run_batch(queue.inner(), pool.clone(), batch, &mut since_status, &mut file_input, &mut seq_scratch);
        assert_eq!(since_status, S_OK);
        assert_eq!(pool.metrics().jobs_completed, 1, "first physical-page zlib request must run on worker pool");
        assert_eq!(read_out, p1, "memory-source read of same physical pages must drain parallel zlib before reading");
    });
}
