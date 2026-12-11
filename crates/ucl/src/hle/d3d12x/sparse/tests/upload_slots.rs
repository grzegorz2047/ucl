use super::*;

unsafe fn add_upload_slot(s: &mut State, fence_val: u64, close: bool) {
    let alloc = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("upload allocator");
    let list: ID3D12GraphicsCommandList = s.dev
        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
        .expect("upload list");
    if close {
        list.Close().expect("upload list close");
    }
    s.slots.push(UploadSlot { alloc, list, fence_val, tally: Default::default() });
}

/// A submit on a queue of another device (another adapter of a machine with two GPUs) does not
/// wait on the windows' fence: that wait fails, and the title was stopped for it.
#[test]
fn a_queue_of_another_device_is_not_served() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        let dev = dev.expect("WARP D3D12 device");
        let s = new_state(&dev, Vec::new()).expect("state");
        assert!(s.serves_queue(&s.queue), "the state's own queue");
        let same: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        assert!(s.serves_queue(&same), "another queue of the state's device");

        let mut other: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut other).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let other = other.expect("D3D12 device");
        let identity = |d: &ID3D12Device| d.cast::<windows::core::IUnknown>().expect("IUnknown").as_raw();
        if identity(&other) == identity(&dev) {
            crate::gpu::recomp::runner::skip_test("no D3D12 device apart from WARP");
            return;
        }
        let foreign: ID3D12CommandQueue = other.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        assert!(!s.serves_queue(&foreign), "a queue of another device");
        // (what the submit would do without the check: the wait the title was stopped for)
        assert!(super::super::super::real::native_queue_wait(&foreign, &s.fence, s.value + 1).is_err(), "a wait on another device's fence fails");
    }
}

#[test]
fn begin_slot_skips_a_busy_head_for_a_ready_slot() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        // (`new_state` makes `UPLOAD_SLOTS` ready slots: these tests lay out their own)
        s.slots.clear();
        add_upload_slot(&mut s, 9, true);
        add_upload_slot(&mut s, 0, true);

        assert!(matches!(s.begin_slot(), BeginSlot::Ready(1)));
        assert_eq!(s.next_slot, 0);
        s.slots[1].list.Close().expect("selected list close");

        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn begin_slot_waits_for_the_earliest_busy_slot_without_advancing() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        // (`new_state` makes `UPLOAD_SLOTS` ready slots: these tests lay out their own)
        s.slots.clear();
        add_upload_slot(&mut s, 9, true);
        add_upload_slot(&mut s, 7, true);
        add_upload_slot(&mut s, 8, true);
        let ticket = match s.begin_slot() {
            BeginSlot::Wait(ticket) => ticket,
            _ => panic!("all busy slots did not return a retirement ticket"),
        };

        assert_eq!(s.next_slot, 0);
        assert_eq!(ticket.target, 7);
        assert!(matches!(ticket.kind, WaitKind::Slot { index: 1, next_slot: 0, fence: 7 }));
        assert!(s.wait_ticket_owns_upload(&ticket));
        s.slots[1].fence_val = 10;
        assert!(!s.wait_ticket_owns_upload(&ticket), "a changed selected slot accepted its old ticket");

        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn begin_slot_reset_failure_does_not_open_or_advance_a_slot() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        // (`new_state` makes `UPLOAD_SLOTS` ready slots: these tests lay out their own)
        s.slots.clear();
        add_upload_slot(&mut s, 0, false);

        assert!(matches!(s.begin_slot(), BeginSlot::RetryRequired));
        assert_eq!(s.next_slot, 0);

        s.slots[0].list.Close().expect("failed selected list close");
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn upload_wait_releases_and_reacquires_its_ownership_gate() {
    let (acquired_tx, acquired_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (mut guard, mut timing) = UploadGateTiming::acquire(false);
    let worker = std::thread::spawn(move || {
        let _crossing_uploader = UPLOAD_GATE.lock().unwrap();
        acquired_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    let released = timing.with_released(&mut guard, || {
        let acquired = acquired_rx.recv_timeout(std::time::Duration::from_secs(1)).is_ok();
        release_tx.send(()).unwrap();
        worker.join().unwrap();
        acquired
    });
    assert!(released, "another uploader could not cross the fence wait");
    assert!(UPLOAD_GATE.try_lock().is_err(), "the process upload gate was not reacquired");
    let times = timing.finish();
    assert_eq!((times.wait_us, times.hold_us, times.released_us), (0, 0, 0), "disabled timing read the clock");
    drop(guard);
}

/// Thread A holds a title queue's submit lease and takes `UPLOAD_GATE` once thread B is
/// waiting on that lease inside `before_execute_locked`'s native queue wait. Without releasing
/// `UPLOAD_GATE` before `native_queue_wait`, A and B deadlock (here bounded by a 2 s limit).
#[test]
fn before_execute_releases_upload_gate_before_waiting_on_queue_lease() {
    unsafe {
        let dev = test_device();
        let mut s = new_state(&dev, Vec::new()).expect("state");
        super::super::super::real::native_queue_signal(&s.queue, &s.fence, 1).expect("signal");
        s.value = 1;
        let state_lock = Arc::new(Mutex::new(Some(s)));
        let state_for_b = Arc::clone(&state_lock);

        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("test queue");
        let q_raw = queue.as_raw() as usize;
        let q_for_b = SendQueue(queue.clone());

        let (reserved_ok, got_upload_gate, b_outcome) = super::super::super::queue_submit::with(q_raw, || {
            let b = std::thread::spawn(move || {
                let q = q_for_b;
                let t_entry = std::time::Instant::now();
                let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
                let mut look = None;
                let outcome = before_execute_locked(
                    &state_for_b,
                    &q.0,
                    &[],
                    PAGE,
                    q_raw,
                    t_entry,
                    None,
                    &mut look,
                    &mut uploads,
                    &mut timing,
                );
                let _ = timing.finish();
                drop(uploads.take());
                outcome
            });
            // Wait until B has reserved `s.waited[q_raw]` (which happens inside
            // `before_execute_locked` while B holds `UPLOAD_GATE`, right before leaving
            // `state_lock` and waiting on `q`'s submit lease).
            let reserve_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut reserved = false;
            while std::time::Instant::now() < reserve_deadline {
                if let Ok(g) = state_lock.try_lock() {
                    if g.as_ref().is_some_and(|s| s.waited.contains_key(&q_raw)) {
                        reserved = true;
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // Try to acquire `UPLOAD_GATE` within a 2 s bound while still holding `q`'s lease.
            let gate_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let mut got_gate = false;
            while std::time::Instant::now() < gate_deadline {
                if let Ok(ug) = UPLOAD_GATE.try_lock() {
                    got_gate = true;
                    drop(ug);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            (reserved, got_gate, b)
        });
        // Lease is now released so B always completes cleanly even if the test is about to fail.
        let outcome = b_outcome.join().expect("before_execute_locked thread panicked");
        RAN_BEHIND.lock().unwrap().remove(&q_raw);
        super::super::super::queue_submit::release(q_raw, || 0);
        drop(state_lock);

        assert!(reserved_ok, "before_execute_locked did not reach the queue wait");
        assert_eq!(outcome, PreparationOutcome::Ready);
        assert!(
            got_upload_gate,
            "UPLOAD_GATE stayed held for 2 s while before_execute_locked waited on the queue lease"
        );
    }
}

#[test]
fn replacement_waits_for_every_upload_generation_reader() {
    let _placement = PLACEMENT.lock().unwrap();
    let lower_target = UPLOAD_STATE_LIFETIME.read().unwrap();
    let higher_target = UPLOAD_STATE_LIFETIME.read().unwrap();
    let (acquired_tx, acquired_rx) = std::sync::mpsc::channel();
    let replacement = std::thread::spawn(move || {
        let _exclusive = UPLOAD_STATE_LIFETIME.write().unwrap();
        acquired_tx.send(()).unwrap();
    });

    assert!(acquired_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err());
    drop(lower_target);
    assert!(acquired_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
        "replacement passed the lower target while a higher upload was still in flight");
    drop(higher_target);
    acquired_rx.recv_timeout(std::time::Duration::from_secs(1)).expect("replacement stayed blocked after every upload reader retired");
    replacement.join().unwrap();
}

#[test]
fn a_stalled_upload_ring_yields_without_publishing_hashes() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE};

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        assert_eq!(VirtualAlloc(base as *mut c_void, TILE, MEM_COMMIT, PAGE_READWRITE) as usize, base);
        std::ptr::write_bytes(base as *mut u8, 0x5a, PAGE);
        s.commit_range(base, TILE);
        s.wait_for(s.value);
        let page = std::slice::from_raw_parts(base as *const u8, PAGE);
        let mut sent = Box::new(ZERO_HASHES);
        changed_chunks(page, &mut sent);
        s.mapped.get_mut(&base).unwrap().sent[0] = Some(sent);
        let before = *s.mapped[&base].sent[0].as_ref().unwrap().clone();

        s.ring_write = STAGING as u64;
        s.ring_submitted = STAGING as u64;
        s.ring_free = 0;
        s.inflight.push_back((s.value + 1, STAGING as u64));
        let ticket = match s.upload_dirty_with_timeout(&[(base + CHUNK, 2 * CHUNK)], 20) {
            UploadStep::Wait(ticket) => ticket,
            UploadStep::Done(_) => panic!("a full ring did not return its retirement ticket"),
        };
        assert_eq!(ticket.target, s.value + 1);
        assert!(s.wait_ticket_valid(&ticket));
        s.mapping_epoch += 1;
        assert!(!s.wait_ticket_valid(&ticket), "a remapped destination accepted an old upload ticket");
        assert!(s.wait_ticket_generation(&ticket), "a remap invalidated the live state generation");
        let after = s.mapped[&base].sent[0].as_ref().unwrap();
        assert_eq!(after.as_ref(), &before, "a failed upload changed the published hash state");

        let alloc = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.Close().unwrap();
        // (only this busy slot: `new_state` made `UPLOAD_SLOTS` ready ones)
        s.slots.clear();
        s.slots.push(UploadSlot { alloc, list, fence_val: s.value + 1, tally: Default::default() });
        s.next_slot = 0;
        let before_slot = s.next_slot;
        let ticket = match s.begin_slot() {
            BeginSlot::Wait(ticket) => ticket,
            _ => panic!("a busy slot did not return its retirement ticket"),
        };
        assert_eq!(s.next_slot, before_slot, "a busy slot advanced before its fence completed");
        assert!(matches!(ticket.kind, WaitKind::Slot { index: 0, next_slot: 0, .. }));
        assert!(s.wait_ticket_owns_upload(&ticket));
        s.slots[0].fence_val += 1;
        assert!(!s.wait_ticket_owns_upload(&ticket), "a reused slot accepted its predecessor ticket");
        assert!(s.wait_ticket_generation(&ticket), "safe slot reuse invalidated the live generation");
        s.generation += 1;
        assert!(!s.wait_ticket_owns_upload(&ticket), "a replacement state accepted an old upload ticket");
        s.uploads_ordered = false;
        assert!(matches!(
            s.upload_dirty_with_timeout(&[(base + CHUNK, CHUNK)], 20),
            UploadStep::Done(PreparationOutcome::ExecutedUntracked)
        ));

        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn placement_create_is_unlocked_drains_releases_and_rejects_a_new_generation() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE};

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        assert_eq!(VirtualAlloc(base as *mut c_void, 2 * TILE, MEM_COMMIT, PAGE_READWRITE) as usize, base);
        s.commit_range(base, 2 * TILE);
        s.wait_for(s.value);
        let old_tile = s.mapped[&base].pool;
        let new_tile = s.mapped[&(base + TILE)].pool;

        let mut placed: Option<ID3D12Resource> = None;
        s.dev.CreateReservedResource(&buffer_desc(TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)
            .expect("placed resource");
        let placed = placed.unwrap();
        let ptr = placed.as_raw() as usize;
        s.buffers.insert(ptr, vec![(base, old_tile)]);
        s.pinned.insert(old_tile, 1);

        let state = Mutex::new(Some(s));
        let forgotten = Mutex::new(Vec::new());
        let desc = buffer_desc(TILE as u64);
        let returned = placed.clone().into_raw();
        let mut unlocked = false;
        let result = place_buffer_in(
            &state,
            &forgotten,
            base + TILE,
            &desc,
            0,
            |_| {
                unlocked = state.try_lock().is_ok();
                forget_buffer_in(&state, &forgotten, ptr);
                forgotten.lock().unwrap().push(ptr);
                Some((0, returned))
            },
            |_| panic!("same-generation placement aborted"),
        );
        assert_eq!(result, Some((0, 0)));
        assert!(unlocked, "resource creation held sparse STATE");
        {
            let g = lock_state_in(&state, &forgotten);
            let s = g.as_ref().unwrap();
            assert_eq!(s.buffers.get(&ptr), Some(&vec![(base + TILE, new_tile)]));
            assert!(!s.pinned.contains_key(&old_tile));
            assert_eq!(s.pinned.get(&new_tile), Some(&1));
        }

        let original_fence = state.lock().unwrap().as_ref().unwrap().fence.clone();
        let replacement = state.lock().unwrap().as_ref().unwrap().dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let returned2 = placed.clone().into_raw();
        let mut aborted = false;
        let result = place_buffer_in(
            &state,
            &forgotten,
            base + TILE,
            &desc,
            0,
            |_| {
                state.lock().unwrap().as_mut().unwrap().fence = replacement;
                Some((0, returned2))
            },
            |raw| {
                aborted = true;
                drop(ID3D12Resource::from_raw(raw));
            },
        );
        assert!(result.is_none() && aborted, "a replacement state accepted the old generation's resource");
        state.lock().unwrap().as_mut().unwrap().fence = original_fence;

        drop(ID3D12Resource::from_raw(returned));
        let s = state.lock().unwrap().take().unwrap();
        s.wait_for(s.value);
        drop(s);
        assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
    }
}
