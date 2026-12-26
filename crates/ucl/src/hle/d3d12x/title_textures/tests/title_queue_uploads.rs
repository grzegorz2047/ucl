use super::*;

/// A 64x64 R8 texture's upload from memory full of `value`, with that memory.
fn r8_item(texture: &ID3D12Resource, value: u8) -> (texture_upload::Item, Vec<u8>) {
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 61, 1)).unwrap());
    let mem = vec![value; tex.size() as usize];
    (texture_upload::Item { res: texture.clone(), src: mem.as_ptr() as usize, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], changed: None, known: None, pages: None, mapped_levels: None, subresource_filter: None }, mem)
}

#[test]
fn gpu_uploads_on_the_title_queue_run_before_its_later_work_and_are_released() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let compute: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        assert!(title_queue_for(dev, Some(&queue)).is_some());
        assert!(title_queue_for(dev, Some(&compute)).is_none());
        assert!(title_queue_for(dev, None).is_none());
        let mut texture = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
        ).unwrap();
        let texture: ID3D12Resource = texture.unwrap();
        let key = queue.as_raw() as usize;
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let upload = |value: u8| {
            let (item, _mem) = r8_item(&texture, value);
            own_work(|| submit_on(dev, &queue, &[item])).unwrap();
        };
        for value in [0x21, 0xC4] {
            upload(value);
            assert_eq!(read_r8(dev, &queue, &texture), vec![value; 64 * 64], "the title queue's next work sees the upload");
        }
        upload(0x5E);
        {
            let state = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
            let mut slot = state.lock().unwrap();
            let q = slot.as_mut().unwrap();
            assert_eq!(q.value, 3);
            let retired = reclaim(q, 0, 10_000);
            assert!(q.in_flight.is_empty() && q.bytes == 0, "over the cap the oldest uploads are waited for and released");
            assert!(q.fence.GetCompletedValue() >= 3);
            drop(slot);
            retired.into_iter().for_each(texture_upload::give_back);
        }
        assert_eq!(read_r8(dev, &queue, &texture), vec![0x5E; 64 * 64]);
    }
}

/// An upload on UCL's own queue (for a compute queue's submit) is waited for by the next submit
/// on each queue, on the GPU and once; the thread that submits does not wait.
#[test]
fn gpu_every_queue_waits_once_for_the_uploads_on_the_own_queue() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Injects an unsubmitted synthetic `gate` fence into `OWN_UPLOADS` and calls raw unadopted
    // `q.Signal` directly (bypassing `deferred_queue`); disable wait deferral on this thread so
    // `wait_for_own_uploads` emits the native GPU wait directly as in the real already-signalled path.
    let _defer_off = super::super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let was = OWN_UPLOADS.lock().unwrap().replace((gate.clone(), 1));
        struct OwnUploadsGuard(Option<(ID3D12Fence, u64)>);
        impl Drop for OwnUploadsGuard {
            fn drop(&mut self) {
                *OWN_UPLOADS.lock().unwrap() = self.0.take();
            }
        }
        let _own_uploads_guard = OwnUploadsGuard(was);
        let types = [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY];
        let queues: Vec<ID3D12CommandQueue> = types.iter().map(|&t| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: t, ..Default::default() }).unwrap()).collect();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        struct GateDrainGuard<'a> {
            gate: ID3D12Fence,
            dev: &'a ID3D12Device,
            queues: &'a [ID3D12CommandQueue],
        }
        impl Drop for GateDrainGuard<'_> {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.gate.Signal(1);
                    if let Ok(f) = self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
                        for (i, q) in self.queues.iter().enumerate() {
                            let target = i as u64 + 1;
                            if q.Signal(&f, target).is_ok() {
                                let _ = crate::gpu::fence::wait(&f, target, self.dev, None, 5_000);
                            }
                        }
                    }
                }
            }
        }
        let _gate_drain = GateDrainGuard { gate: gate.clone(), dev, queues: &queues };
        let t0 = std::time::Instant::now();
        for (k, q) in queues.iter().enumerate() {
            OWN_WAITED.lock().unwrap().remove(&(q.as_raw() as usize));
            wait_for_own_uploads(q);
            // (a second time: nothing more to wait for)
            wait_for_own_uploads(q);
            let own: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&own, 1).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(own.GetCompletedValue(), 0, "queue {k} went on without the upload");
            q.Signal(&done, k as u64 + 1).unwrap();
        }
        assert!(t0.elapsed().as_millis() < 2_000, "the submitting thread waited");
        gate.Signal(1).unwrap();
        for (k, q) in queues.iter().enumerate() {
            let own: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q.Signal(&own, 1).unwrap();
            crate::gpu::fence::wait(&own, 1, dev, None, 5_000).unwrap_or_else(|e| panic!("queue {k}: {e:?}"));
            OWN_WAITED.lock().unwrap().remove(&(q.as_raw() as usize));
        }
    }
}

/// Uploads of one texture that go to different queues end in the order they were made, whichever
/// queue stands still: an older one on UCL's own queue behind a newer one of a direct queue's
/// submit, and an older one on a direct queue behind a newer one of a compute queue's.
#[test]
fn gpu_uploads_of_a_texture_on_two_queues_keep_their_order() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

    // An unrelated parallel test's `ExecuteCommandLists` enters `refresh_for_with_writes` ->
    // `refresh_parts` without holding `TEST_LOCK`, which can drain `KNOWN` between
    // `note_known_write` and `refresh(direct)` or `std::mem::take(&mut *AGAIN)` right before the
    // `AGAIN.contains(&key)` check. Run in an isolated child process like the sibling tests below.
    const CHILD: &str = "UCL_TEST_TWO_QUEUE_UPLOAD_ORDER_CHILD";
    if std::env::var(CHILD).is_err() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::title_textures::tests::title_queue_uploads::gpu_uploads_of_a_texture_on_two_queues_keep_their_order",
            CHILD,
            "two-queue texture upload order",
        );
    }

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::child_skip("no GPU");
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let Some(mem) = crate::gpu::uma::get().and_then(|u| u.alloc(0x1_0000, 0x1_0000)) else {
            crate::gpu::recomp::runner::child_skip("no unified memory");
        };
        let direct: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let compute: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let own = upload_queue(dev, raw_device as usize).unwrap();
        let _queue_uploads = DirectQueueUploads::new(&direct);
        let mut texture = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
        ).unwrap();
        let texture: ID3D12Resource = texture.unwrap();
        let key = texture.as_raw() as usize;
        std::ptr::write_bytes(mem, 0, 0x1_0000);
        register(raw_device, texture.as_raw(), mem as usize, &console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R8_UNORM.0 as u32, 1), D3D12_RESOURCE_STATE_COMMON).unwrap();
        let write = |value: u8, q: &ID3D12CommandQueue| {
            std::ptr::write_bytes(mem, value, 0x1_0000);
            note_known_write(mem as usize, 0x1_0000);
            refresh(q.as_raw());
        };
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut gate_guard = GateGuard::new(gate.clone(), 2);
        write(0x11, &direct);
        assert_eq!(read_r8(dev, &direct, &texture), vec![0x11; 64 * 64]);

        // UCL's own queue stands; an upload for the compute queue is behind that, then one for
        // the direct queue, which has to wait for it
        own.Wait(&gate, 1).unwrap();
        write(0x22, &compute);
        write(0x33, &direct);
        let after: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        direct.Signal(&after, 1).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(super::super::super::real::fence_completed(&after), 0, "the direct queue did not wait for the older upload");
        gate.Signal(1).unwrap();
        assert_eq!(read_r8(dev, &direct, &texture), vec![0x33; 64 * 64], "the newer upload is the one that stays");

        // the direct queue stands with an upload on it; one for the compute queue runs at once on
        // UCL's own queue, and goes up again behind the older one with the direct queue's next
        direct.Wait(&gate, 2).unwrap();
        write(0x44, &direct);
        write(0x55, &compute);
        assert!(AGAIN.lock().unwrap().contains(&key), "it can be overtaken");
        refresh(compute.as_raw());
        assert!(AGAIN.lock().unwrap().contains(&key), "not behind the older one yet");
        refresh(direct.as_raw());
        assert!(!AGAIN.lock().unwrap().contains(&key), "went up again on the direct queue");
        gate_guard.signal_now();
        assert_eq!(read_r8(dev, &direct, &texture), vec![0x55; 64 * 64], "the newer upload is the one that stays");
        // with nothing pending nothing goes up again
        write(0x66, &compute);
        texture::wait(dev, &own).unwrap();
        assert!(!AGAIN.lock().unwrap().contains(&key));
        refresh(direct.as_raw());
        assert_eq!(read_r8(dev, &direct, &texture), vec![0x66; 64 * 64]);
        forget(key);
        crate::gpu::uma::get().unwrap().free(mem as usize);
        dev.GetDeviceRemovedReason().unwrap();
    }
}

/// An upload on the title's queue waits there for the texture page mappings made before it,
/// as one on UCL's upload queue does: without the wait its copy can run into tiles whose
/// mapping has not run yet (a copy-engine write page fault on NVIDIA).
#[test]
fn gpu_a_title_queue_upload_waits_for_the_page_mappings_before_it() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let Some(mapped) = super::super::super::vram::note_mapping_for_test(dev) else {
            crate::gpu::recomp::runner::skip_test("no texture pages on this device");
            return;
        };
        let key = queue.as_raw() as usize;
        assert!(super::super::super::vram::waited_for_test(raw_device as usize, key) < mapped);
        let mut texture = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
        ).unwrap();
        let texture: ID3D12Resource = texture.unwrap();
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let (item, _mem) = r8_item(&texture, 0x3C);
        own_work(|| submit_on(dev, &queue, &[item])).unwrap();
        // Other tests and late releases map and unmap pages on the same device meanwhile, so
        // the upload waits for the value at its submit: at least the mapping made above, and
        // no more than the device has reached.
        let waited = super::super::super::vram::waited_for_test(raw_device as usize, key);
        let now = super::super::super::vram::mapping_value_for_test(raw_device as usize);
        assert!(
            mapped <= waited && waited <= now,
            "the title queue's upload must wait for the page mappings made before it (made {mapped}, waited for {waited}, device at {now})"
        );
        assert_eq!(read_r8(dev, &queue, &texture), vec![0x3C; 64 * 64]);
    }
}

#[test]
fn gpu_an_upload_still_running_is_kept_when_its_wait_times_out() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&gate, 1).unwrap();
        let mut texture = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
        ).unwrap();
        let texture: ID3D12Resource = texture.unwrap();
        let key = queue.as_raw() as usize;
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let (item, _mem) = r8_item(&texture, 0x77);
        own_work(|| submit_on(dev, &queue, &[item])).unwrap();
        {
            let state = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
            let mut slot = state.lock().unwrap();
            let q = slot.as_mut().unwrap();
            let retired = reclaim(q, 0, 50);
            assert_eq!(q.in_flight.len(), 1, "a batch the GPU has not run stays in flight when its wait times out");
            assert!(q.bytes > 0 && retired.is_empty());
        }
        gate.Signal(1).unwrap();
        {
            let state = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
            let mut slot = state.lock().unwrap();
            let q = slot.as_mut().unwrap();
            let retired = reclaim(q, 0, 10_000);
            assert!(q.in_flight.is_empty() && q.bytes == 0);
            drop(slot);
            retired.into_iter().for_each(texture_upload::give_back);
        }
        assert_eq!(read_r8(dev, &queue, &texture), vec![0x77; 64 * 64]);
    }
}

/// Regression for varoff-a: an in-flight upload `Job` must retain its destination `ID3D12Resource`
/// until the upload queue's fence completes (even for unadopted resources that bypass
/// `late_release`), and `give_back` must drop the retained reference outside `FREE`, `ON_QUEUE`,
/// and the per-queue `slot` lock so idle cached jobs never pin textures.
/// Fails on e343b0ad (`probe.destroyed` jumps to 1 immediately on `drop(texture)` while `gate` is
/// still unsignaled).
#[test]
fn gpu_in_flight_upload_job_retains_target_until_fence_and_drops_outside_locks() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

    // Reclaim drains every queue. A completed job left by a previous test would
    // change the global IN_FLIGHT_JOBS baseline even with TEST_LOCK held.
    const CHILD: &str = "UCL_TEST_UPLOAD_TARGET_LIFETIME_CHILD";
    if std::env::var(CHILD).is_err() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::title_textures::tests::title_queue_uploads::gpu_in_flight_upload_job_retains_target_until_fence_and_drops_outside_locks",
            CHILD,
            "in-flight upload target lifetime",
        );
    }

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::child_skip("no GPU");
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let key = queue.as_raw() as usize;
        // Declare `_queue_uploads` before `gate_guard` so panic unwind always signals `gate`
        // before dropping the queue's upload state.
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut gate_guard = GateGuard::new(gate.clone(), 1);
        queue.Wait(&gate, 1).unwrap();

        // Create an unadopted resource inside `own_work` (matching materialized deferred textures)
        // so `late_release` cannot mask premature `ID3D12Resource::Release`.
        let texture: ID3D12Resource = own_work(|| {
            let mut res = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 64,
                    Height: 64,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )
            .unwrap();
            res.unwrap()
        });
        assert!(
            !super::super::super::real::is_adopted(texture.as_raw()),
            "test target must be unadopted so late_release does not mask Job target lifetime"
        );
        let in_flight_before = in_flight_jobs_for_test();

        let (item, _mem) = r8_item(&texture, 0xA5);
        let (_, _, sent) = own_work(|| submit_on(dev, &queue, &[item])).unwrap();
        let sent = sent.expect("upload batch must submit a GPU copy job");
        let slot_arc = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
        let Some(probe) = DestroyProbe::attach(&texture, Some(slot_arc.clone()), Some(sent.fence.clone())) else {
            gate_guard.signal_now();
            let _ = crate::gpu::fence::wait(&sent.fence, sent.value, dev, None, 5_000);
            crate::gpu::recomp::runner::child_skip("ID3DDestructionNotifier unavailable");
        };

        // Drop the caller's last handle while `queue` is still blocked behind `gate`.
        drop(texture);
        let destroyed_while_in_flight = probe.destroyed.load(Ordering::SeqCst);

        // Unblock and drain `queue` before asserting so a failing assertion never unwinds and
        // drops the queue's in-flight command allocator while the GPU is still executing.
        gate_guard.signal_now();
        let wait_res = crate::gpu::fence::wait(&sent.fence, sent.value, dev, None, 5_000);
        assert_eq!(
            destroyed_while_in_flight,
            0,
            "destination resource must stay alive in Job.targets until upload fence completes"
        );
        wait_res.unwrap();
        dev.GetDeviceRemovedReason().unwrap();

        reclaim_completed_to_free();
        assert_eq!(
            probe.destroyed.load(Ordering::SeqCst),
            1,
            "give_back must release retained target once upload fence completes (no FREE pin)"
        );
        assert!(probe.free_unlocked.load(Ordering::SeqCst), "target must drop outside texture_upload::FREE");
        assert!(probe.on_queue_unlocked.load(Ordering::SeqCst), "target must drop outside ON_QUEUE");
        assert!(probe.slot_unlocked.load(Ordering::SeqCst), "target must drop outside per-queue slot lock");
        assert!(
            probe.fence_at_destroy.load(Ordering::SeqCst) >= sent.value,
            "target must not be destroyed before upload fence reaches {}",
            sent.value
        );
        assert!(slot_arc.lock().unwrap().as_ref().unwrap().in_flight.is_empty());
        assert_eq!(in_flight_jobs_for_test(), in_flight_before);
    }
}

/// `reclaim_completed_to_free` releases completed upload jobs before the next `refresh` pass so
/// adopted textures released by the title while an upload was in flight are forgotten from
/// `TEXTURES` immediately, and `forget_queue` drops remaining jobs outside locks while keeping
/// `IN_FLIGHT_JOBS` accurate.
#[test]
fn gpu_reclaim_completed_to_free_unblocks_forget_and_forget_queue_tracks_in_flight() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

    // refresh() also reclaims completed jobs on unrelated queues. Isolate
    // the global job count checked across both refresh() and forget_queue().
    const CHILD: &str = "UCL_TEST_UPLOAD_RECLAIM_CHILD";
    if std::env::var(CHILD).is_err() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::title_textures::tests::title_queue_uploads::gpu_reclaim_completed_to_free_unblocks_forget_and_forget_queue_tracks_in_flight",
            CHILD,
            "texture upload reclamation and queue release",
        );
    }

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::child_skip("no GPU");
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let mut tex_opt = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut tex_opt,
        )
        .unwrap();
        let texture: ID3D12Resource = tex_opt.unwrap();
        assert!(
            super::super::super::real::is_adopted(texture.as_raw()),
            "test target must be adopted so res_release triggers title_textures::forget"
        );
        let tex_key = texture.as_raw() as usize;
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let gate1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut gate1_guard = GateGuard::new(gate1.clone(), 1);
        queue.Wait(&gate1, 1).unwrap();
        let in_flight_before = in_flight_jobs_for_test();

        let (item, mem) = r8_item(&texture, 0x33);
        register(raw_device, texture.as_raw(), mem.as_ptr() as usize, &console_desc(3, 64, 64, 1, 1, 61, 1), D3D12_RESOURCE_STATE_COMMON).unwrap();
        let (_, _, sent) = own_work(|| submit_on(dev, &queue, &[item])).unwrap();
        let sent = sent.expect("submitted");
        assert_eq!(in_flight_jobs_for_test(), in_flight_before + 1);

        // Title drops its reference while the gated upload job is still in `ON_QUEUE`.
        drop(texture);
        assert!(
            TEXTURES.lock().unwrap().by_res.contains_key(&tex_key),
            "in-flight job must keep adopted texture registered until upload fence completes"
        );
        gate1_guard.signal_now();
        crate::gpu::fence::wait(&sent.fence, sent.value, dev, None, 5_000).unwrap();

        // Exercise the real `refresh()` -> `refresh_once()` -> `refresh_parts()` entry point
        // (while holding `REFRESH`) so `reclaim_completed_to_free()` runs before `TEXTURES` is
        // inspected, drops completed targets outside `ON_QUEUE`/`slot`/`FREE`, and forgets them.
        let _ = refresh(queue.as_raw());
        assert!(
            !TEXTURES.lock().unwrap().by_res.contains_key(&tex_key),
            "refresh() must reclaim completed upload targets so res_release forgets them"
        );
        assert_eq!(in_flight_jobs_for_test(), in_flight_before);
        drop(mem);

        // Also verify `forget_queue` drops jobs outside `ON_QUEUE`/`slot` and updates `IN_FLIGHT_JOBS`.
        let queue2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let key2 = queue2.as_raw() as usize;
        let gate2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut gate2_guard = GateGuard::new(gate2.clone(), 1);
        queue2.Wait(&gate2, 1).unwrap();
        let tex2: ID3D12Resource = own_work(|| {
            let mut r = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 64,
                    Height: 64,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .unwrap();
            r.unwrap()
        });
        let (item2, _mem2) = r8_item(&tex2, 0x44);
        let (_, _, sent2) = own_work(|| submit_on(dev, &queue2, &[item2])).unwrap();
        let sent2 = sent2.expect("submitted on queue2");
        let slot2 = ON_QUEUE.lock().unwrap().get(&key2).unwrap().clone();
        let probe2 = DestroyProbe::attach(&tex2, Some(slot2), Some(sent2.fence.clone()));
        assert_eq!(in_flight_jobs_for_test(), in_flight_before + 1);
        gate2_guard.signal_now();
        crate::gpu::fence::wait(&sent2.fence, sent2.value, dev, None, 5_000).unwrap();
        drop(tex2);
        if let Some(p) = &probe2 {
            assert_eq!(p.destroyed.load(Ordering::SeqCst), 0, "job2 still holds tex2 until forget_queue");
        }
        forget_queue(super::super::super::present::QueueId::for_test(key2));
        assert_eq!(in_flight_jobs_for_test(), in_flight_before);
        if let Some(p) = probe2 {
            assert_eq!(p.destroyed.load(Ordering::SeqCst), 1);
            assert!(p.on_queue_unlocked.load(Ordering::SeqCst), "forget_queue must drop targets outside ON_QUEUE");
            assert!(p.slot_unlocked.load(Ordering::SeqCst), "forget_queue must drop targets outside slot lock");
        }
    }
}
