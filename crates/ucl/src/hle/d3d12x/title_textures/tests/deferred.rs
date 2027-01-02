use super::*;

/// Publishes the downloads tied to `fence` up to `value`. The thread that follows the fences may
/// have hold of this one for a moment (its value is out already): then it is asked again.
fn publish_through(fence: &ID3D12Fence, value: u64) {
    let start = std::time::Instant::now();
    while !complete_fence_downloads(fence.as_raw() as usize, value) {
        assert!(start.elapsed() < std::time::Duration::from_secs(10), "the value is out once the bytes are");
        std::thread::yield_now();
    }
}

#[test]
fn committed_histogram_classifies_size_buckets_and_reasons() {
    let mut h = CommittedHistogram::default();
    // Console 16 KiB padded to 64 KiB on PC must land in <64K bucket while summing PC bytes.
    h.record(64 << 10, 16 << 10, CommittedReason::BelowThreshold, None);
    h.record(128 << 10, 96 << 10, CommittedReason::BelowThreshold, None);
    h.record(256 << 10, 192 << 10, CommittedReason::Non2dArray, None);
    h.record(512 << 10, 384 << 10, CommittedReason::TargetFlags, None);
    h.record(1 << 20, 1 << 20, CommittedReason::LazyNotAllowed, None);
    h.record(2 << 20, 2 << 20, CommittedReason::NoZeroHeap, None);
    h.record(2 << 20, 2 << 20, CommittedReason::LazyCap, None);
    h.record(
        1 << 20,
        1 << 20,
        CommittedReason::NotReservable,
        Some(FallbackUploadStats { generation: 1, array_mip_tail: false, uploaded: false, uploaded_nonzero: false, uploaded_bytes: 0 }),
    );
    h.record(
        3 << 20,
        3 << 20,
        CommittedReason::CreateReservedFailed,
        Some(FallbackUploadStats { generation: 2, array_mip_tail: true, uploaded: true, uploaded_nonzero: true, uploaded_bytes: 6 << 20 }),
    );
    h.record(
        2 << 20,
        2 << 20,
        CommittedReason::BindFailed,
        Some(FallbackUploadStats { generation: 3, array_mip_tail: true, uploaded: true, uploaded_nonzero: false, uploaded_bytes: 2 << 20 }),
    );
    h.record(1 << 20, 1 << 20, CommittedReason::Packed3dMips, None);
    h.record(1 << 20, 1 << 20, CommittedReason::Misaligned, None);
    h.record(1 << 20, 1 << 20, CommittedReason::NoTier2OrArenas, None);
    h.record(5 << 20, 5 << 20, CommittedReason::None, None);

    assert_eq!(h.live_count, 14);
    assert_eq!(h.sizes[0], (1, 64 << 10));
    assert_eq!(h.sizes[1], (1, 128 << 10));
    assert_eq!(h.sizes[2], (1, 256 << 10));
    assert_eq!(h.sizes[3], (1, 512 << 10));
    assert_eq!(h.sizes[4], (10, 19 << 20));
    assert_eq!(h.reasons[0], (2, 192 << 10)); // below-threshold
    assert_eq!(h.reasons[1], (1, 256 << 10)); // non-2d-array
    assert_eq!(h.reasons[2], (1, 512 << 10)); // target-flags
    assert_eq!(h.reasons[3], (1, 1 << 20)); // lazy-not-allowed
    assert_eq!(h.reasons[4], (1, 2 << 20)); // no-zero-heap
    assert_eq!(h.reasons[5], (1, 2 << 20)); // lazy-cap
    assert_eq!(h.reasons[6], (1, 1 << 20)); // not-reservable
    assert_eq!(h.reasons[7], (1, 3 << 20)); // create-reserved-failed
    assert_eq!(h.reasons[8], (1, 2 << 20)); // bind-failed
    assert_eq!(h.reasons[9], (1, 1 << 20)); // packed-3d-mips
    assert_eq!(h.reasons[10], (1, 1 << 20)); // misaligned
    assert_eq!(h.reasons[11], (1, 1 << 20)); // no-tier2
    assert_eq!(h.reasons[12], (1, 5 << 20)); // other (None)
    assert_eq!(h.fallback_array_mip, (2, 5 << 20));
    assert_eq!(h.fallback_other, (4, 4 << 20));
    assert_eq!(h.fallback_uploaded, (2, 5 << 20, 8 << 20));
    assert_eq!(h.fallback_nonzero, (1, 3 << 20));

    assert_eq!(CommittedReason::NotReservable.fallback_log_slot(), Some(0));
    assert_eq!(CommittedReason::CreateReservedFailed.fallback_log_slot(), Some(1));
    assert_eq!(CommittedReason::BindFailed.fallback_log_slot(), Some(2));
    assert_eq!(CommittedReason::Packed3dMips.fallback_log_slot(), Some(3));
    assert_eq!(CommittedReason::Misaligned.fallback_log_slot(), Some(4));
    assert_eq!(CommittedReason::NoTier2OrArenas.fallback_log_slot(), Some(5));
    assert_eq!(CommittedReason::BelowThreshold.fallback_log_slot(), None);

    let line = h.format_line();
    assert!(line.contains("live 14 (pc 19 MB, console 19 MB)"), "{line}");
    assert!(line.contains("below-threshold 2 (0 MB)"), "{line}");
    assert!(line.contains("non-2d-array 1 (0 MB)"), "{line}");
    assert!(line.contains("target-flags 1 (0 MB)"), "{line}");
    assert!(line.contains("lazy-not-allowed 1 (1 MB)"), "{line}");
    assert!(line.contains("no-zero-heap 1 (2 MB)"), "{line}");
    assert!(line.contains("lazy-cap 1 (2 MB)"), "{line}");
    assert!(line.contains("not-reservable 1 (1 MB)"), "{line}");
    assert!(line.contains("create-reserved-failed 1 (3 MB)"), "{line}");
    assert!(line.contains("bind-failed 1 (2 MB)"), "{line}");
    assert!(line.contains("packed-3d-mips 1 (1 MB)"), "{line}");
    assert!(line.contains("misaligned 1 (1 MB)"), "{line}");
    assert!(line.contains("no-tier2 1 (1 MB)"), "{line}");
    assert!(line.contains("other 1 (5 MB)"), "{line}");
    assert!(line.contains("fallback-detail: array+mips 2 (5 MB), other 4 (4 MB); uploaded 2/6 (pc 5 MB, sent 8 MB), nonzero 1/6 (pc 3 MB)"), "{line}");
}

/// Real GPU, `UCL_VRAM_DEFERRED_LAZY=1`: a sampled 2D texture placed over zeroed title memory
/// stays on its shared 4x4 placeholder (reporting full dimensions through hooked `GetDesc`),
/// skips uploading while all levels are zero, materializes its real lazy reserved resource on
/// first non-zero texels, uploads those texels accurately, and cleans up on final release.
#[test]
fn deferred_lazy_texture_stays_on_placeholder_while_zero_and_materializes_on_first_texels() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const NAME: &str = "deferred_lazy_texture_stays_on_placeholder_while_zero_and_materializes_on_first_texels";

    let prev_level = super::super::super::vram::LEVEL_PAGES_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_deferred = super::super::super::vram::DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    struct Reset(bool, bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            super::super::super::vram::LEVEL_PAGES_FOR_TEST.store(self.0, Ordering::SeqCst);
            super::super::super::vram::DEFERRED_LAZY_FOR_TEST.store(self.1, Ordering::SeqCst);
        }
    }
    let _reset = Reset(prev_level, prev_deferred);

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Ok(adapter) = factory.EnumAdapters1(0) else { return println!("SKIPPED {NAME}: no adapter") };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            return println!("SKIPPED {NAME}: software adapter");
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev else { return println!("SKIPPED {NAME}: no D3D12 device") };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return println!("SKIPPED {NAME}: tiled tier < 2");
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

        // 512x512 RGBA8, 10 mips, 64 KiB tiled blocks (~1.33 MiB)
        let d = console_desc(3, 512, 512, 1, 10, 28, 0x109);
        let tex = xg::Texture::new(&d).unwrap();
        let surface = tex.texels().unwrap();
        let size = tex.size() as usize;
        let mem = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(mem != 0);
        // (pages an earlier test's texture left idle at this address would keep it from being deferred)
        super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);

        let mut raw = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw,
        );
        assert!(hr >= 0 && !raw.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
        let res = ID3D12Resource::from_raw(raw);
        let key = res.as_raw() as usize;

        // 1. Created deferred on the shared placeholder heap; GetDesc still reports full 512x512x10.
        assert!(super::super::super::vram::is_deferred(key), "texture must start deferred");
        assert!(super::super::super::vram::materialized_resource(key).is_none(), "must not materialize while zero");
        let rd = res.GetDesc();
        assert_eq!((rd.Width, rd.Height, rd.MipLevels), (512, 512, 10), "hooked GetDesc must return real desc");

        // 2. First upload over all-zero memory keeps the texture deferred.
        let due_zero = Due {
            res: res.clone(),
            device: dev.as_raw() as usize,
            src: mem,
            tex: Arc::new(xg::Texture::new(&d).unwrap()),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due_zero], &[], 0x1000, Some(&queue));
        assert!(super::super::super::vram::materialized_resource(key).is_none(), "all-zero upload must keep texture deferred");

        // 3. Write non-zero pattern into mip 0 and upload -> materializes real reserved resource + uploads mip 0.
        let level0 = &surface.chain.levels[0];
        let pat: Vec<u8> = (0..level0.width * level0.height * surface.bpe as usize).map(|k| 1 + ((k * 17) % 251) as u8).collect();
        let slice = std::slice::from_raw_parts_mut(mem as *mut u8, size);
        surface.chain.tile_level(&mut slice[..surface.chain.slice_bytes], 0, 0, &pat);

        let due_nonzero = Due {
            res: res.clone(),
            device: dev.as_raw() as usize,
            src: mem,
            tex: Arc::new(xg::Texture::new(&d).unwrap()),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due_nonzero], &[], 0x1000, Some(&queue));
        let real_res = super::super::super::vram::materialized_resource(key).expect("non-zero upload must materialize");
        assert_ne!(real_res.as_raw() as usize, key, "materialized resource is distinct from placeholder");
        assert!(super::super::super::vram::has_lazy_levels(key), "materialized resource uses lazy levels");

        // Read back mip 0 from the materialized resource and verify texels match `pat`.
        let real_desc = real_res.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        dev.GetCopyableFootprints(&real_desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        let mut rb: Option<ID3D12Resource> = None;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&real_res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().unwrap();
        own_work(|| {
            super::super::super::vram::before_execute(&queue);
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            texture::wait(&dev, &queue).unwrap();
        });
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let mut got = Vec::with_capacity(rows as usize * row_bytes as usize);
        for y in 0..rows as usize {
            got.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
        }
        rb.Unmap(0, None);
        assert_eq!(got, pat, "materialized texture mip 0 must contain uploaded texels");

        // 4. Final release clears deferred state cleanly. (No submit of another test looks at the
        // textures meanwhile: it holds a reference of each that was written, this one then not the last.)
        drop(real_res);
        let look = hold_refresh_for_test();
        drop(res);
        drop(look);
        assert!(!super::super::super::vram::is_deferred(key), "release must remove deferred entry");
        super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);
        VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Exact varoff-a (`#74678`) race regression: a title thread releases a materialized deferred
/// placeholder during `upload_all` (after resolving `materialized_resource` and before
/// `has_lazy_levels`/`map_levels_found`/`submit_on`) while the upload queue is gated behind an
/// unsignaled fence.
///
/// Proves both invariants (both fail on e343b0ad):
/// 1. `upload_all` holds the deferred placeholder through `submit_on`, so `forget_deferred_with_bytes`
///    and `forget_pages` cannot run before `map_levels_found` or `ExecuteCommandLists`.
/// 2. `texture_upload::Job.targets` retains the unadopted materialized backing resource until the
///    upload fence completes, then drops it outside `FREE`, `ON_QUEUE`, and per-queue `slot`.
#[test]
fn deferred_texture_released_during_upload_keeps_backing_and_pages_until_fence() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const NAME: &str = "deferred_texture_released_during_upload_keeps_backing_and_pages_until_fence";

    let prev_level = super::super::super::vram::LEVEL_PAGES_FOR_TEST.swap(true, Ordering::SeqCst);
    let prev_deferred = super::super::super::vram::DEFERRED_LAZY_FOR_TEST.swap(true, Ordering::SeqCst);
    struct Reset(bool, bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_AFTER_DEFERRED_RESOLVE.with(|c| {
                let _ = c.borrow_mut().take();
            });
            super::super::super::vram::LEVEL_PAGES_FOR_TEST.store(self.0, Ordering::SeqCst);
            super::super::super::vram::DEFERRED_LAZY_FOR_TEST.store(self.1, Ordering::SeqCst);
        }
    }
    let _reset = Reset(prev_level, prev_deferred);

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Ok(adapter) = factory.EnumAdapters1(0) else {
            crate::gpu::recomp::runner::skip_test(&format!("{NAME}: no adapter"));
            return;
        };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            crate::gpu::recomp::runner::skip_test(&format!("{NAME}: software adapter"));
            return;
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev else {
            crate::gpu::recomp::runner::skip_test(&format!("{NAME}: no D3D12 device"));
            return;
        };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            crate::gpu::recomp::runner::skip_test(&format!("{NAME}: tiled tier < 2"));
            return;
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let queue_key = queue.as_raw() as usize;
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

        // 512x512 RGBA8, 10 mips, 64 KiB tiled blocks (~1.33 MiB).
        let d = console_desc(3, 512, 512, 1, 10, 28, 0x109);
        let tex = Arc::new(xg::Texture::new(&d).unwrap());
        let surface = tex.texels().unwrap();
        let size = tex.size() as usize;
        let mem = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(mem != 0);
        struct MemGuard(usize);
        impl Drop for MemGuard {
            fn drop(&mut self) {
                unsafe { VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE); }
            }
        }
        let _mem_guard = MemGuard(mem);
        super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);

        let mut raw = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw,
        );
        assert!(hr >= 0 && !raw.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
        let res = ID3D12Resource::from_raw(raw);
        let placeholder_key = res.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(placeholder_key));

        // 1. First upload materializes the unadopted reserved backing texture.
        let level0 = &surface.chain.levels[0];
        let pat1: Vec<u8> = (0..level0.width * level0.height * surface.bpe as usize).map(|k| 1 + ((k * 13) % 251) as u8).collect();
        let slice = std::slice::from_raw_parts_mut(mem as *mut u8, size);
        surface.chain.tile_level(&mut slice[..surface.chain.slice_bytes], 0, 0, &pat1);
        let due1 = Due {
            res: res.clone(),
            device: dev.as_raw() as usize,
            src: mem,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due1], &[], 0x1000, Some(&queue));
        texture::wait(&dev, &queue).unwrap();
        reclaim_completed_to_free();

        let real_res = super::super::super::vram::materialized_resource(placeholder_key).expect("first upload must materialize");
        let real_key = real_res.as_raw() as usize;
        assert!(super::super::super::vram::has_lazy_levels(real_key));
        let slot_arc = ON_QUEUE.lock().unwrap().get(&queue_key).unwrap().clone();
        let q_fence = slot_arc.lock().unwrap().as_ref().unwrap().fence.clone();
        let Some(probe) = DestroyProbe::attach(&real_res, Some(slot_arc.clone()), Some(q_fence.clone())) else {
            drop(real_res);
            drop(res);
            crate::gpu::recomp::runner::skip_test(&format!("{NAME}: ID3DDestructionNotifier unavailable"));
            return;
        };
        // Drop test's handle to the materialized backing so only `DEFERRED` holds it.
        drop(real_res);

        // 2. Gate `queue` behind an unsignaled fence and race a title thread releasing `res`
        //    right after `upload_all` resolves `materialized_resource` and before `map_levels_found`
        //    and `submit_on`.
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut gate_guard = GateGuard::new(gate.clone(), 1);
        queue.Wait(&gate, 1).unwrap();

        let pat2: Vec<u8> = (0..level0.width * level0.height * surface.bpe as usize).map(|k| 1 + ((k * 29) % 251) as u8).collect();
        let slice = std::slice::from_raw_parts_mut(mem as *mut u8, size);
        surface.chain.tile_level(&mut slice[..surface.chain.slice_bytes], 0, 0, &pat2);
        let due2 = Due {
            res: res.clone(),
            device: dev.as_raw() as usize,
            src: mem,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };

        let (go_tx, go_rx) = std::sync::mpsc::sync_channel::<()>(0);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(0);
        let res_for_title = SendResource(res);
        struct ThreadGuard(Option<std::thread::JoinHandle<()>>);
        impl ThreadGuard {
            fn join_now(&mut self) {
                if let Some(h) = self.0.take() {
                    h.join().unwrap();
                }
            }
        }
        impl Drop for ThreadGuard {
            fn drop(&mut self) {
                if let Some(h) = self.0.take() {
                    let _ = h.join();
                }
            }
        }
        let mut title_thread = ThreadGuard(Some(std::thread::spawn(move || {
            if go_rx.recv().is_ok() {
                drop(res_for_title);
                let _ = done_tx.send(());
            }
        })));
        // Declared after `title_thread` (and `gate_guard`) so on panic unwind the hook drops
        // `go_tx` first, unblocking `title_thread` before `ThreadGuard::drop` joins it and before
        // `gate_guard` unblocks `queue`.
        struct HookGuard;
        impl Drop for HookGuard {
            fn drop(&mut self) {
                TEST_AFTER_DEFERRED_RESOLVE.with(|c| {
                    let _ = c.borrow_mut().take();
                });
            }
        }
        let _hook_guard = HookGuard;

        let hook_ran = Arc::new(AtomicBool::new(false));
        let deferred_during_upload = Arc::new(AtomicBool::new(false));
        let lazy_during_upload = Arc::new(AtomicBool::new(false));
        {
            let hook_ran = Arc::clone(&hook_ran);
            let deferred_during_upload = Arc::clone(&deferred_during_upload);
            let lazy_during_upload = Arc::clone(&lazy_during_upload);
            TEST_AFTER_DEFERRED_RESOLVE.with(|c| {
                *c.borrow_mut() = Some(Box::new(move |p_key, r_key| {
                    assert_eq!(p_key, placeholder_key);
                    assert_eq!(r_key, real_key);
                    // Trigger the title thread's final `Release()` on the placeholder and wait for it.
                    go_tx.send(()).unwrap();
                    done_rx.recv().unwrap();
                    deferred_during_upload.store(super::super::super::vram::is_deferred(placeholder_key), Ordering::SeqCst);
                    lazy_during_upload.store(super::super::super::vram::has_lazy_levels(real_key), Ordering::SeqCst);
                    hook_ran.store(true, Ordering::SeqCst);
                }));
            });
        }

        // Hold REFRESH across `upload_all` (as `deferred_lazy_texture_stays_on_placeholder_...`
        // does on its final release) so an unrelated parallel test's `ExecuteCommandLists` cannot
        // momentarily borrow a clone of `res` from `TEXTURES` and delay `res_release` past line 485.
        let look = hold_refresh_for_test();
        upload_all(vec![due2], &[], 0x1000, Some(&queue));
        drop(look);
        drop(_hook_guard);
        title_thread.join_now();

        assert!(hook_ran.load(Ordering::SeqCst), "interleaving hook must have fired inside upload_all");
        assert!(
            deferred_during_upload.load(Ordering::SeqCst),
            "placeholder must remain live through map_levels_found and submit_on so forget_deferred_with_bytes cannot race"
        );
        assert!(
            lazy_during_upload.load(Ordering::SeqCst),
            "materialized backing must keep its vram::Pages entry through map_levels_found and submit_on"
        );
        // Once `upload_all` returns (after ExecuteCommandLists), the placeholder has been dropped
        // and forgotten cleanly (never pinned by `Job.targets`), while `Job.targets` still retains
        // the unadopted materialized backing resource until the upload fence completes.
        assert!(
            !super::super::super::vram::is_deferred(placeholder_key),
            "deferred placeholder must be forgotten after ExecuteCommandLists once title released it"
        );
        let (sent_val, retained_in_job) = {
            let slot = slot_arc.lock().unwrap();
            let q = slot.as_ref().unwrap();
            (q.value, q.in_flight.iter().any(|(_, j)| j.has_target_for_test(real_key)))
        };
        assert!(retained_in_job, "in-flight upload Job must retain materialized backing resource");
        super::super::super::late_release::drain_known(true);
        assert_eq!(
            probe.destroyed.load(Ordering::SeqCst),
            0,
            "materialized backing must not be destroyed while upload list is still gated on the GPU"
        );

        // Unblock GPU, verify upload completes cleanly without device removal, then reclaim.
        gate_guard.signal_now();
        crate::gpu::fence::wait(&q_fence, sent_val, &dev, None, 5_000).unwrap();
        dev.GetDeviceRemovedReason().unwrap();

        reclaim_completed_to_free();
        super::super::super::late_release::flush_wait(std::time::Duration::from_secs(2));
        assert_eq!(
            probe.destroyed.load(Ordering::SeqCst),
            1,
            "materialized backing must be destroyed once upload fence and late_release complete"
        );
        assert!(probe.free_unlocked.load(Ordering::SeqCst), "backing must drop outside texture_upload::FREE");
        assert!(probe.on_queue_unlocked.load(Ordering::SeqCst), "backing must drop outside ON_QUEUE");
        assert!(probe.slot_unlocked.load(Ordering::SeqCst), "backing must drop outside per-queue slot lock");
        assert!(
            probe.fence_at_destroy.load(Ordering::SeqCst) >= sent_val,
            "backing must not be destroyed before upload fence reaches {sent_val}"
        );
        super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);
    }
}

/// Real GPU, `UCL_VRAM_DEFERRED_LAZY=1` + `UCL_VRAM_DEFERRED_SMALL_MIN_KB=64` with a 512 KiB
/// reserved threshold: a small below-threshold 2D texture (256x128 RGBA8, ~128 KiB) stays on
/// its 4x4 placeholder while zeroed, never increments `LEVEL_STATS[0]`, materializes directly
/// as a committed resource on first non-zero texels, and uploads those texels accurately.
#[test]
fn deferred_small_texture_stays_on_placeholder_while_zero_and_materializes_committed_on_upload() {
    const CHILD: &str = "UCL_TEST_DEFERRED_SMALL_UPLOAD_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::deferred_small_texture_stays_on_placeholder_while_zero_and_materializes_committed_on_upload",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_SMALL_MIN_KB", "64")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const NAME: &str = "deferred_small_texture_stays_on_placeholder_while_zero_and_materializes_committed_on_upload";

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Ok(adapter) = factory.EnumAdapters1(0) else { return println!("SKIPPED {NAME}: no adapter") };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            return println!("SKIPPED {NAME}: software adapter");
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev else { return println!("SKIPPED {NAME}: no D3D12 device") };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return println!("SKIPPED {NAME}: tiled tier < 2");
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

        // 256x128 RGBA8, 1 mip, 64 KiB tiled blocks (128 KiB: >= 64 KiB small min, < 512 KiB lazy min).
        let d = console_desc(3, 256, 128, 1, 1, 28, 0x109);
        let tex = xg::Texture::new(&d).unwrap();
        let surface = tex.texels().unwrap();
        let size = tex.size() as usize;
        assert!(size >= 64 * 1024 && size < 512 * 1024, "test texture size {size} must sit between 64 KiB and 512 KiB");
        let mem = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(mem != 0);

        let lazy_before = super::super::super::vram::lazy_level_live_count();
        let mut raw = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw,
        );
        assert!(hr >= 0 && !raw.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
        let res = ID3D12Resource::from_raw(raw);
        let key = res.as_raw() as usize;

        assert!(super::super::super::vram::is_deferred(key), "small texture must start deferred on placeholder");
        assert!(super::super::super::vram::materialized_resource(key).is_none());
        assert_eq!(super::super::super::vram::lazy_level_live_count(), lazy_before);
        let rd = res.GetDesc();
        assert_eq!((rd.Width, rd.Height, rd.MipLevels), (256, 128, 1));

        // A format alias over exactly the same memory (an sRGB view of the same texels) is
        // small and deferred too. Neither is a texture on the title's pages, so both stay in
        // step with the memory: registering the second must not shadow the first.
        let d_srgb = console_desc(3, 256, 128, 1, 1, 29, 0x109);
        let mut raw_srgb = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d_srgb.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_srgb,
        );
        assert!(hr >= 0 && !raw_srgb.is_null(), "CreatePlacedResourceX (sRGB alias) failed: {hr:#x}");
        let alias = ID3D12Resource::from_raw(raw_srgb);
        let alias_key = alias.as_raw() as usize;
        assert!(super::super::super::vram::is_small_deferred(alias_key), "the alias must be a small deferred texture too");
        {
            let t = TEXTURES.lock().unwrap();
            assert!(t.by_res.contains_key(&key) && !t.shadowed.contains_key(&key), "the first alias must stay in step with the memory");
            assert!(t.by_res.contains_key(&alias_key), "the second alias must be in step with the memory");
        }
        drop(alias);
        assert!(TEXTURES.lock().unwrap().by_res.contains_key(&key));

        // 1. All-zero upload keeps the small texture on its placeholder.
        let zero_known: texture_upload::Known = Default::default();
        let due_zero = Due {
            res: res.clone(),
            device: dev.as_raw() as usize,
            src: mem,
            tex: Arc::new(xg::Texture::new(&d).unwrap()),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Arc::clone(&zero_known),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due_zero], &[], 0x1000, Some(&queue));
        assert!(super::super::super::vram::materialized_resource(key).is_none(), "all-zero small upload must stay deferred");
        // ... and its pages are known as zeros: a later write of zeros anywhere on it is no
        // change (no new scan of all of it), a non-zero byte is a change of its page only
        let pages: Vec<usize> = (0..size.div_ceil(0x1000)).map(|k| mem + k * 0x1000).collect();
        let look = || texture_upload::changed(&[texture_upload::Written { src: mem, size, dirty: &pages, known: &zero_known, pages: None }], true).0.remove(0);
        assert_eq!(look(), texture_upload::Change::None, "known as zeros after the all-zero scan");

        // 2. Non-zero write materializes directly as a committed resource and uploads accurately.
        let level0 = &surface.chain.levels[0];
        let pat: Vec<u8> = (0..level0.width * level0.height * surface.bpe as usize).map(|k| 1 + ((k * 29) % 251) as u8).collect();
        let slice = std::slice::from_raw_parts_mut(mem as *mut u8, size);
        surface.chain.tile_level(&mut slice[..surface.chain.slice_bytes], 0, 0, &pat);

        let due_nonzero = Due {
            res: res.clone(),
            device: dev.as_raw() as usize,
            src: mem,
            tex: Arc::new(xg::Texture::new(&d).unwrap()),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due_nonzero], &[], 0x1000, Some(&queue));
        let real_res = super::super::super::vram::materialized_resource(key).expect("non-zero upload must materialize small texture");
        assert_ne!(real_res.as_raw() as usize, key);
        assert_eq!(super::super::super::vram::materialized_is_reserved(key), Some(false), "small texture must materialize directly as committed");
        assert!(!super::super::super::vram::has_lazy_levels(key), "committed small texture must not enter lazy Pages");
        assert_eq!(super::super::super::vram::lazy_level_live_count(), lazy_before, "LEVEL_STATS[0] must remain unchanged");

        let real_desc = real_res.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        dev.GetCopyableFootprints(&real_desc, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
        let mut rb: Option<ID3D12Resource> = None;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buf_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
        let rb = rb.unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&real_res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().unwrap();
        own_work(|| {
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            texture::wait(&dev, &queue).unwrap();
        });
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let mut got = Vec::with_capacity(rows as usize * row_bytes as usize);
        for y in 0..rows as usize {
            got.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
        }
        rb.Unmap(0, None);
        assert_eq!(got, pat, "materialized small committed texture must contain uploaded texels");

        drop(real_res);
        drop(res);
        assert!(!super::super::super::vram::is_deferred(key));
        VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
    }
}

/// `gpu_wrote` records GPU writes through page views in `KNOWN` without resetting write-watch
/// and drains via `take_known` even when `UCL_DS_KNOWN_WRITES=0`.
#[test]
fn gpu_wrote_records_known_without_resetting_write_watch_even_when_ds_known_writes_off() {
    const CHILD: &str = "UCL_TEST_GPU_WROTE_CHILD";
    if std::env::var(CHILD).is_err() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_wrote_records_known_without_resetting_write_watch_even_when_ds_known_writes_off",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_DS_KNOWN_WRITES", "0")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.code() == Some(0) && stdout.contains("1 passed"),
            "gpu_wrote child failed (status={:?}): {stdout}\n{stderr}",
            out.status.code()
        );
        return;
    }
    unsafe {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        assert!(!known_writes(), "child must run with UCL_DS_KNOWN_WRITES=0");
        let len = 2 * 4096usize;
        let base = VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize;
        assert_ne!(base, 0);
        // Dirty page 0 on the CPU and verify `gpu_wrote` does NOT clear write-watch.
        std::ptr::write_volatile(base as *mut u8, 0xAB);
        gpu_wrote(base + 0x100, 0x1200);
        assert_eq!(known_in(base, len), vec![(base + 0x100, 0x1200)]);

        let mut addrs = [std::ptr::null_mut::<c_void>(); 4];
        let mut count = addrs.len();
        let mut gran = 0u32;
        let rc = GetWriteWatch(0, base as *const c_void, len, addrs.as_mut_ptr(), &mut count, &mut gran);
        assert_eq!(rc, 0);
        assert_eq!(count, 1, "gpu_wrote must NOT reset write-watch on page 0");
        assert_eq!(addrs[0] as usize, base);

        let mut dirty = Vec::new();
        take_known(&mut dirty);
        assert!(dirty.contains(&base) && dirty.contains(&(base + 4096)), "take_known must drain gpu_wrote pages even with UCL_DS_KNOWN_WRITES=0");
        assert!(known_in(base, len).is_empty());

        // Zero-length call is a no-op.
        gpu_wrote(base, 0);
        assert!(known_in(base, len).is_empty());

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn requeue_materialized_marks_cpu_backed_pending_once_and_invalidates_known() {
    let _refresh = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let make_entry = |cpu_backed, gpu_written, pending| Entry {
        device: 1,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va: 0x7000_0000,
        src: 0x7000_0000,
        in_gpu_view: false,
        in_view: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending,
        gpu_written,
        gpu_writers: Vec::new(),
        cpu_backed,
        placed: true,
        unmapped: false,
        generation: 1,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };

    let cpu_key = 0xDEAD_1001usize;
    let gpu_key = 0xDEAD_1002usize;
    let non_cpu_key = 0xDEAD_1003usize;
    let base_pending = PENDING.load(Ordering::Relaxed);

    {
        let mut t = TEXTURES.lock().unwrap();
        let e_cpu = make_entry(true, false, false);
        texture_upload::all_zero(&e_cpu.known, e_cpu.src, tex.size() as usize);
        t.by_res.insert(cpu_key, e_cpu);
        t.by_res.insert(gpu_key, make_entry(true, true, false));
        t.by_res.insert(non_cpu_key, make_entry(false, false, false));
    }

    requeue_materialized(cpu_key);
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending + 1);
    // Calling twice must be idempotent on PENDING (no double increment).
    requeue_materialized(cpu_key);
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending + 1);
    // GPU-written and !cpu_backed entries must NOT be requeued.
    requeue_materialized(gpu_key);
    requeue_materialized(non_cpu_key);
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending + 1);

    {
        let mut t = TEXTURES.lock().unwrap();
        let e_cpu = t.by_res.get(&cpu_key).unwrap();
        assert!(e_cpu.pending);
        assert!(t.pending_res.contains(&cpu_key));
        assert!(!t.by_res.get(&gpu_key).unwrap().pending);
        assert!(!t.by_res.get(&non_cpu_key).unwrap().pending);

        // Clean up test entries and restore PENDING accurately.
        t.by_res.remove(&cpu_key);
        t.by_res.remove(&gpu_key);
        t.by_res.remove(&non_cpu_key);
        t.pending_res.remove(&cpu_key);
        adjust_pending(-1);
    }
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending);
}

#[test]
fn should_requeue_materialized_gates_reasons_backing_and_aliases() {
    use super::super::super::vram::{should_requeue_materialized, MaterializeWhy};

    for why in [
        MaterializeWhy::View,
        MaterializeWhy::Copy,
        MaterializeWhy::Barrier,
        MaterializeWhy::BarrierReadOnly,
        MaterializeWhy::DescriptorCopy,
    ] {
        // Committed or L0 fallback (!is_reserved): recycled VRAM pages need whole upload + requeue.
        assert!(should_requeue_materialized(why, false, false, false, false), "{why:?} committed");
        // Eagerly bound reserved (reserved_lazy_levels == false) or map_all: pages are mapped & uninitialized.
        assert!(should_requeue_materialized(why, true, false, false, false), "{why:?} eager reserved");
        assert!(should_requeue_materialized(why, true, true, true, false), "{why:?} reserved map_all");
        // Lazy zero-mapped reserved (!map_all): NULL/zero tiles read as zero; fresh levels upload in full.
        assert!(!should_requeue_materialized(why, true, true, false, false), "{why:?} lazy reserved");
        // Aliased backing: never overwrite shared GPU-written tiles.
        assert!(!should_requeue_materialized(why, false, false, false, true), "{why:?} aliased committed");
        assert!(!should_requeue_materialized(why, true, false, true, true), "{why:?} aliased reserved");
    }

    // Upload, CpuWrite (WriteToSubresource), and GpuWrite MUST NEVER set whole_upload_due or requeue,
    // even on committed / map_all backing (otherwise a subsequent partial dirty event overwrites
    // WriteToSubresource or GPU-written texels with stale title memory).
    for why in [MaterializeWhy::Upload, MaterializeWhy::CpuWrite, MaterializeWhy::GpuWrite] {
        for (is_reserved, lazy, map_all, aliases) in [
            (false, false, false, false),
            (false, false, true, false),
            (true, false, true, false),
            (true, true, true, false),
            (true, true, false, false),
        ] {
            assert!(
                !should_requeue_materialized(why, is_reserved, lazy, map_all, aliases),
                "{why:?} ({is_reserved},{lazy},{map_all},{aliases}) must never requeue or set whole_upload_due"
            );
        }
    }
}

static SHADOWED_REVIVED_TEST_LOCK: Mutex<()> = Mutex::new(());

fn mk_shadow_test_entry(va: usize, tex: &Arc<xg::Texture>, placed: bool, generation: u64) -> Entry {
    Entry {
        device: 1,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        tex: Arc::clone(tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: false,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed,
        unmapped: false,
        generation,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
        dead_ended: true,
        revival_gen: 0,
        revived_while_shadowed: false,
        ever_written: false,
        active_order: 0, ever_covered: false, revive_track: None,
    }
}

#[test]
fn requeue_generations_ignores_unrevived_and_tile_sharing_shadowed_entries() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _refresh = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let base_pending = PENDING.load(Ordering::Relaxed);
    let (unrevived_key, revived_key, shared_dead_key, shared_active_key) =
        (0xDEAD_2001usize, 0xDEAD_2002usize, 0xDEAD_2003usize, 0xDEAD_2004usize);
    let shared_va = 0x7200_0000usize;
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_unrevived = mk_shadow_test_entry(0x7100_0000, &tex, false, 11);
        let mut e_revived = mk_shadow_test_entry(0x7110_0000, &tex, false, 12);
        let e_shared_dead = mk_shadow_test_entry(shared_va, &tex, true, 13);
        let e_shared_active = mk_shadow_test_entry(shared_va, &tex, true, 14);
        texture_upload::all_zero(&e_unrevived.known, e_unrevived.src, tex.size() as usize);
        texture_upload::all_zero(&e_revived.known, e_revived.src, tex.size() as usize);
        texture_upload::all_zero(&e_shared_dead.known, e_shared_dead.src, tex.size() as usize);
        e_unrevived.revived_while_shadowed = false;
        e_revived.revived_while_shadowed = false;
        t.put_shadowed(unrevived_key, e_unrevived);
        t.put_shadowed(revived_key, e_revived);
        // Shadow `shared_dead_key` through `Table::insert` so `shadowed_by_va` and
        // `max_shadowed_size` are populated just like production.
        let (_, _) = t.insert(shared_dead_key, e_shared_dead);
        let (_, _) = t.insert(shared_active_key, e_shared_active);
        assert!(t.shadowed.contains_key(&shared_dead_key));
    }

    // 1. Non-revived shadowed entry must NOT be requeued by `requeue_generations`.
    {
        let mut t = TEXTURES.lock().unwrap();
        let added = requeue_generations(&mut t, &[(unrevived_key, 11)]);
        assert!(added.is_empty());
        assert!(!t.shadowed.get(&unrevived_key).unwrap().pending);
        assert!(!t.revived_shadowed_res.contains(&unrevived_key));
    }

    // 2. Same-range placed shadowed entry sharing tiles with an active placed entry must NOT be
    //    added to `revived_shadowed_res` or retried while shadowed, but MUST keep `pending=true`
    //    so it uploads whole once uncovered.
    requeue_materialized(shared_dead_key);
    {
        let mut t = TEXTURES.lock().unwrap();
        assert!(t.shadowed.get(&shared_dead_key).unwrap().pending);
        assert!(!t.shadowed.get(&shared_dead_key).unwrap().revived_while_shadowed);
        assert!(!t.revived_shadowed_res.contains(&shared_dead_key));
        let added = requeue_generations(&mut t, &[(shared_dead_key, 13)]);
        assert!(added.is_empty());
        assert!(!t.revived_shadowed_res.contains(&shared_dead_key));
        let (_, _, delta, _, _) = t.remove_with_pending(shared_active_key);
        assert_eq!(delta, 1, "uncovered tile-sharing entry must contribute pending_delta = 1");
        let uncovered = t.by_res.get(&shared_dead_key).expect("uncovered into by_res");
        assert!(uncovered.pending);
        assert!(t.pending_res.contains(&shared_dead_key));
        let _ = t.remove_with_pending(shared_dead_key);
        t.insert(shared_active_key, mk_shadow_test_entry(shared_va, &tex, true, 14));
    }

    // 3. Revived non-tile-sharing shadowed entry IS tracked by `requeue_materialized` and
    //    retried by `requeue_generations`, without touching `PENDING`.
    requeue_materialized(revived_key);
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending, "shadowed revival must not touch PENDING");
    assert!(SHADOWED_REVIVED.load(Ordering::Acquire) >= 1);
    {
        let mut t = TEXTURES.lock().unwrap();
        assert!(t.shadowed.get(&revived_key).unwrap().revived_while_shadowed);
        assert!(t.revived_shadowed_res.contains(&revived_key));
        t.revived_shadowed_res.remove(&revived_key);
        t.shadowed.get_mut(&revived_key).unwrap().pending = false;
        let _ = requeue_generations(&mut t, &[(revived_key, 12)]);
        assert!(t.shadowed.get(&revived_key).unwrap().pending);
        assert!(t.revived_shadowed_res.contains(&revived_key));
        // Clean up all synthetic entries.
        for k in [unrevived_key, revived_key, shared_dead_key, shared_active_key] {
            let _ = t.remove_with_pending(k);
        }
        update_lengths(&t);
    }
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending);
    assert_eq!(SHADOWED_REVIVED.load(Ordering::Acquire), 0);
}

/// Real GPU test on the DEFAULT command list path (NO `UCL_CONSOLE_LISTS`):
/// Proves the exact Error #858 root cause and fix on a `1x1 R32G32_TYPELESS` deferred `small_tex`:
/// 1. Raw adopted placeholder reports `1x1` via hooked `res_get_desc` while native `GetDesc` is `4x4`,
///    and passing it directly to `prepare_texture_download` fails `Close` (`E_INVALIDARG` / #858).
/// 2. GPU-writing `PAT` via default `list_x::copy_texture_region_x` and draining through
///    `fence_downloads` resolves the materialized backing (`download_deferred_stats().0` +1),
///    succeeds, and writes exact `PAT` bytes into title CPU memory.
/// 3. `check_covered_for_dead_texture` refuses to end an entry with pending `gpu_writers`.
/// 4. `prepare_downloads` on an unmaterialized deferred source counts `not_mat` and drops stale
///    `gpu_writers` so later `Signal`s do not spin retrying.
#[test]
fn gpu_default_list_fence_download_deferred_1x1_small_tex() {
    const CHILD: &str = "UCL_TEST_DEFAULT_FENCE_DL_DEFERRED_1X1_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_default_list_fence_download_deferred_1x1_small_tex",
                "--nocapture",
                "--color=never",
            ])
            .env(CHILD, "1")
            .env_remove("UCL_CONSOLE_LISTS")
            .env("UCL_DEFER_SMALL_TEX", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_DEFERRED_SMALL_MIN_KB", "16")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_RELEASE_DEAD_TEXTURES", "1")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .env("UCL_D3D12_DEBUG", "1");
        crate::gpu::recomp::runner::run_required_child_test(&mut cmd, "default list deferred 1x1 fence download");
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32_TYPELESS, DXGI_SAMPLE_DESC};
    const PAT: [u8; 8] = [0xEF, 0xBE, 0xAD, 0xDE, 0xBE, 0xBA, 0xFE, 0xCA];

    // The parent prints these breadcrumbs only on failure, including process teardown stalls.
    eprintln!("deferred 1x1: acquiring test guards and initializing the device");
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        super::super::super::backend(),
        super::super::super::Backend::Real,
        "GPU backend is required for gpu_default_list_fence_download_deferred_1x1_small_tex (must not silently skip)"
    );
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        assert!(
            dev.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut opts as *mut _ as *mut c_void,
                std::mem::size_of_val(&opts) as u32,
            )
            .is_ok()
                && opts.ResourceHeapTier.0 >= 2
                && opts.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0,
            "tiled resources tier >= 2 required for GPU test"
        );
        let queue: ID3D12CommandQueue =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(
            q_raw as usize,
            dev.as_raw() as usize,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
        );
        let _q_uploads = DirectQueueUploads::new(&queue);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

        let d_dst = console_desc(3, 1, 1, 1, 1, DXGI_FORMAT_R32G32_TYPELESS.0 as u32, 0x105);
        let tex_dst = Arc::new(xg::Texture::new(&d_dst).unwrap());
        let dst_size = tex_dst.size() as usize;
        let alloc_bytes = (dst_size.max(256 * 1024)).next_multiple_of(0x1_0000);
        let uma = crate::gpu::uma::get().expect("unified memory");
        let mem_ptr = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA alloc");
        let mem = mem_ptr as usize;
        std::ptr::write_bytes(mem_ptr, 0, alloc_bytes);

        let mut raw_dst = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d_dst.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_dst,
        );
        assert!(hr >= 0 && !raw_dst.is_null(), "CreatePlacedResourceX(dst) failed: {hr:#x}");
        let dst_res = ID3D12Resource::from_raw(raw_dst);
        let dst_key = dst_res.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(dst_key));
        assert!(super::super::super::vram::is_small_tex_deferred(dst_key));
        assert!(super::super::super::vram::materialized_resource(dst_key).is_none());

        // Confirm hooked GetDesc reports 1x1 while native PC GetDesc is 4x4.
        let hooked_desc = dst_res.GetDesc();
        assert_eq!((hooked_desc.Width, hooked_desc.Height), (1, 1), "res_get_desc must report true 1x1");
        let native_get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC =
            std::mem::transmute(super::super::super::real::orig_fn(dst_res.as_raw(), 10));
        let mut native_desc = D3D12_RESOURCE_DESC::default();
        native_get_desc(dst_res.as_raw(), &mut native_desc);
        assert_eq!((native_desc.Width, native_desc.Height), (4, 4), "underlying PC placeholder must remain 4x4");

        // --- Subcase 1: raw 4x4 placeholder directly to prepare_texture_download fails (Error #858) ---
        eprintln!("deferred 1x1: checking placeholder and stale writer");
        let raw_err = prepare_texture_download(
            dev,
            &dst_res,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            Arc::clone(&tex_dst),
            DXGI_FORMAT_R32G32_TYPELESS.0 as u32,
            &[(0, D3D12_RESOURCE_STATE_COMMON)],
        );
        assert!(
            raw_err.is_err(),
            "prepare_texture_download on raw adopted 4x4 placeholder MUST fail Close (Error #858 / E_INVALIDARG)"
        );

        // --- Subcase 4 (unmaterialized deferred source drops stale writer & counts not-mat) ---
        // Construct `GpuWrite` directly so `capture_gpu_write`'s `map_levels` does not materialize `dst_key`.
        let qid = super::super::super::list_x::queue_identity(q_raw as usize)
            .unwrap_or(WriterQueueId { raw: q_raw as usize, generation: 0 });
        let stale_gen = TEXTURES.lock().unwrap().by_res.get(&dst_key).unwrap().generation;
        let stale_w = GpuWrite { res: dst_key, generation: stale_gen, subresource: 0, level_pages_only: false, overwrites_whole: false };
        publish_submission_effects(Some(qid), &[stale_w], &[]);
        let (_, not_mat_before) = download_deferred_stats();
        let prep_unmat = prepare_downloads(q_raw);
        assert_eq!(prep_unmat.snapshot_len(), 0);
        assert!(
            download_deferred_stats().1 >= not_mat_before + 1,
            "unmaterialized deferred source must increment DOWNLOAD_DEFERRED_NOT_MAT"
        );
        assert!(
            TEXTURES.lock().unwrap().by_res.get(&dst_key).unwrap().gpu_writers.is_empty(),
            "unmaterialized deferred source must drop stale gpu_writers"
        );
        // Reset `gpu_written` so Subcase 2 exercises the normal GPU-write flow cleanly.
        TEXTURES.lock().unwrap().by_res.get_mut(&dst_key).unwrap().gpu_written = false;

        // --- Subcase 2: GPU write PAT via default list_x::copy_texture_region_x -> fence_downloads ---
        eprintln!("deferred 1x1: materializing and recording copy");
        let mut up: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up,
        )
        .unwrap();
        let up = up.unwrap();
        let mut mapped = std::ptr::null_mut();
        up.Map(0, None, Some(&mut mapped)).unwrap();
        std::ptr::copy_nonoverlapping(PAT.as_ptr(), mapped as *mut u8, 8);
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw_list = pc_list.as_raw();
        super::super::super::real::adopt(raw_list, super::super::super::real::Kind::CommandList);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32G32_TYPELESS,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (gw_whole_before, gw_partial_before) = super::super::super::vram::deferred_gpu_write_copy_stats();
        super::super::super::list_x::copy_texture_region_x(raw_list, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        std::mem::forget((dst_loc, src_loc));
        assert!(super::super::super::vram::materialized_resource(dst_key).is_some());
        assert_eq!(
            super::super::super::vram::deferred_gpu_write_copy_stats(),
            (gw_whole_before + 1, gw_partial_before),
            "full 1x1 copy materialization must count as whole GPU write"
        );
        pc_list.Close().unwrap();
        let cmd: ID3D12CommandList = pc_list.cast().unwrap();
        // Submit through the real queue hook (NO own_work) so q_execute_command_lists publishes
        // the GPU write recorded by list_x::copy_texture_region_x itself.
        eprintln!("deferred 1x1: executing copy");
        queue.ExecuteCommandLists(&[Some(cmd)]);
        eprintln!("deferred 1x1: waiting for copy");
        own_work(|| {
            texture::wait(dev, &queue).unwrap();
        });
        assert!(
            !TEXTURES.lock().unwrap().by_res.get(&dst_key).unwrap().gpu_writers.is_empty(),
            "real ExecuteCommandLists must publish the GPU write recorded by copy_texture_region_x"
        );

        // Prepare & schedule fence download BEFORE moving to shadowed (where real shadowing clears gpu_writers).
        eprintln!("deferred 1x1: preparing and scheduling readback");
        let (res_before, _) = download_deferred_stats();
        let prepared = prepare_downloads(q_raw);
        assert_eq!(prepared.snapshot_len(), 1, "expected 1 prepared download snapshot");
        assert_eq!(download_deferred_stats().0, res_before + 1);
        let ready = submit_prepared_downloads(q_raw, prepared).expect("submit_prepared_downloads");
        assert_eq!(ready.len(), 1);

        // --- Subcase 3: dead_textures check refuses to end while a download is scheduled (even with gpu_writers empty) ---
        // Test right after `submit_prepared_downloads` (before `queue.Signal`/`tie_downloads`) so the
        // GPU cannot complete fence 1 and drain `SCHEDULED_DOWNLOADS` underneath this assertion.
        let (gen, rgen, saved_writers) = {
            let mut t = TEXTURES.lock().unwrap();
            let mut e = t.by_res.remove(&dst_key).unwrap();
            let (gen, rgen) = (e.generation, e.revival_gen);
            let saved_writers = std::mem::take(&mut e.gpu_writers);
            e.placed = false;
            t.shadowed_since.insert(dst_key, std::time::Instant::now());
            t.put_shadowed(dst_key, e);
            (gen, rgen, saved_writers)
        };
        // As a small texture it is refused for what the GPU wrote, before downloads are looked at.
        assert!(TEXTURES.lock().unwrap().shadowed[&dst_key].gpu_written);
        assert_eq!(
            check_covered_for_dead_texture(dst_key, gen, Some(rgen), true),
            CoveredCheck::GpuWritten,
            "a small entry the GPU wrote must not be ended by dead_textures"
        );
        // As a placed one whose tiles are off, it is the scheduled download alone that keeps it.
        {
            let mut t = TEXTURES.lock().unwrap();
            let e = t.shadowed.get_mut(&dst_key).unwrap();
            (e.placed, e.unmapped) = (true, true);
            assert!(e.gpu_writers.is_empty() && e.states.len() == 1);
            assert_eq!(e.states[0].0 as u32 & super::super::super::vram::DEFERRED_WRITE_STATES, 0);
        }
        assert_eq!(
            check_covered_for_dead_texture(dst_key, gen, Some(rgen), false),
            CoveredCheck::StateNotIdle,
            "entry with a scheduled fence download must not be ended by dead_textures"
        );
        {
            let mut t = TEXTURES.lock().unwrap();
            let mut e = t.take_shadowed(dst_key).unwrap();
            t.shadowed_since.remove(&dst_key);
            e.gpu_writers = saved_writers;
            e.unmapped = false;
            e.placed = true;
            t.by_res.insert(dst_key, e);
        }

        eprintln!("deferred 1x1: signaling and tying readback");
        queue.Signal(&fence, 1).unwrap();
        tie_downloads(fence.as_raw(), 1, ready);

        // Complete fence download and verify exact PAT bytes land in title CPU memory.
        eprintln!("deferred 1x1: waiting for readback");
        own_work(|| {
            texture::wait(dev, &queue).unwrap();
        });
        eprintln!("deferred 1x1: publishing readback");
        publish_through(&fence, 1);
        let mut got = [0u8; 8];
        std::ptr::copy_nonoverlapping(mem as *const u8, got.as_mut_ptr(), 8);
        assert_eq!(got, PAT, "fence_downloads must deliver exact GPU-written PAT into title memory");

        eprintln!("deferred 1x1: bytes verified, dropping list and resources");
        drop(pc_list);
        drop(up);
        drop(dst_res);
        eprintln!("deferred 1x1: releasing queue and memory");
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem);
    }
    eprintln!("deferred 1x1: test body complete");
}

/// Real GPU (`rev#4180` (e) / `rev#4193` 5F): a `console_list` records `CopyTextureRegion` from a
/// deferred `1x1 R32G32_TYPELESS` texture with known non-zero CPU bytes into a `1x1` target,
/// covering both never-materialized and ended-while-shadowed states. Panics if GPU is unavailable.
#[test]
fn gpu_console_list_copies_deferred_1x1_texture_and_revives_ended() {
    const CHILD: &str = "UCL_TEST_CONSOLE_LIST_DEFERRED_1X1_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_console_list_copies_deferred_1x1_texture_and_revives_ended",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_DEFER_SMALL_TEX", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_RELEASE_DEAD_TEXTURES", "1")
            .env("UCL_CONSOLE_LISTS", "1")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32_TYPELESS, DXGI_SAMPLE_DESC};
    const PAT1: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    const PAT2: [u8; 8] = [0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE];

    unsafe fn vt<F: Copy>(obj: *mut c_void, slot: usize) -> F {
        let table = *(obj as *const *const usize);
        std::mem::transmute_copy(&*table.add(slot))
    }

    unsafe fn make_transition(res: usize, before: u32, after: u32) -> [u32; 8] {
        [
            0,
            0,
            res as u32,
            (res as u64 >> 32) as u32,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            before,
            after,
            0,
        ]
    }

    unsafe fn make_sub_loc(res: usize, sub: u32) -> [u32; 12] {
        let mut loc = [0u32; 12];
        loc[0] = res as u32;
        loc[1] = (res as u64 >> 32) as u32;
        loc[2] = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX.0 as u32;
        loc[4] = sub;
        loc
    }

    unsafe fn read_1x1_r32g32(
        dev: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        tex: &ID3D12Resource,
    ) -> [u8; 8] {
        let desc = tex.GetDesc();
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        dev.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total));
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .unwrap();
        let rb = rb.unwrap();
        let alloc: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let b1 = [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(tex),
                    Subresource: 0,
                    StateBefore: D3D12_RESOURCE_STATE_COMMON,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }];
        list.ResourceBarrier(&b1);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(tex),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        let mut b2 = [D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::transmute_copy(&b1[0].Anonymous.Transition),
            },
        }];
        (*b2[0].Anonymous.Transition).StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        (*b2[0].Anonymous.Transition).StateAfter = D3D12_RESOURCE_STATE_COMMON;
        list.ResourceBarrier(&b2);
        list.Close().unwrap();
        own_work(|| {
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            texture::wait(dev, queue).unwrap();
        });
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let mut got = [0u8; 8];
        std::ptr::copy_nonoverlapping(p as *const u8, got.as_mut_ptr(), 8);
        rb.Unmap(0, None);
        got
    }

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        super::super::super::backend(),
        super::super::super::Backend::Real,
        "GPU backend is required for gpu_console_list_copies_deferred_1x1_texture_and_revives_ended"
    );
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        assert!(
            dev.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut opts as *mut _ as *mut c_void,
                std::mem::size_of_val(&opts) as u32,
            )
            .is_ok()
                && opts.ResourceHeapTier.0 >= 2
                && opts.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0,
            "tiled resources tier >= 2 required for GPU test"
        );
        let queue: ID3D12CommandQueue =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

        let d_src = console_desc(3, 1, 1, 1, 1, DXGI_FORMAT_R32G32_TYPELESS.0 as u32, 0x105);
        let tex_src = xg::Texture::new(&d_src).unwrap();
        let surf_src = tex_src.texels().unwrap();
        let src_size = tex_src.size() as usize;
        let alloc_bytes = (src_size.max(256 * 1024)).next_multiple_of(0x1_0000);
        let uma = crate::gpu::uma::get().expect("unified memory");
        let mem_ptr = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA alloc");
        let mem = mem_ptr as usize;
        std::ptr::write_bytes(mem_ptr, 0, alloc_bytes);

        let mut raw_src = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d_src.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_src,
        );
        assert!(hr >= 0 && !raw_src.is_null(), "CreatePlacedResourceX(src) failed: {hr:#x}");
        let src_res = ID3D12Resource::from_raw(raw_src);
        let src_key = src_res.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(src_key));
        assert!(super::super::super::vram::is_small_tex_deferred(src_key));
        assert!(super::super::super::vram::materialized_resource(src_key).is_none());

        let mk_dst = || -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32_TYPELESS,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .unwrap();
            r.unwrap()
        };
        let dst1 = mk_dst();
        let dst2 = mk_dst();

        let alloc: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let cl = super::super::super::console_list::create_with_allocator(
            pc_list.into_raw(),
            alloc.as_raw(),
        );
        let record_copy = |dst: &ID3D12Resource| {
            let barrier_fn: unsafe extern "system" fn(*mut c_void, u32, *const [u32; 8]) =
                vt(cl, 26);
            let copy_fn: unsafe extern "system" fn(
                *mut c_void,
                *const [u32; 12],
                u32,
                u32,
                u32,
                *const [u32; 12],
                *const [u32; 6],
            ) = vt(cl, 85);
            let pre = [
                make_transition(src_key, D3D12_RESOURCE_STATE_COMMON.0 as u32, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
                make_transition(dst.as_raw() as usize, D3D12_RESOURCE_STATE_COMMON.0 as u32, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
            ];
            barrier_fn(cl, pre.len() as u32, pre.as_ptr());
            let d_loc = make_sub_loc(dst.as_raw() as usize, 0);
            let s_loc = make_sub_loc(src_key, 0);
            copy_fn(cl, &d_loc, 0, 0, 0, &s_loc, std::ptr::null());
            let post = [
                make_transition(src_key, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32),
                make_transition(dst.as_raw() as usize, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32, D3D12_RESOURCE_STATE_COMMON.0 as u32),
            ];
            barrier_fn(cl, post.len() as u32, post.as_ptr());
        };

        // --- Subcase 1: never materialized before console_list playback ---
        let slice = std::slice::from_raw_parts_mut(mem as *mut u8, src_size);
        surf_src.chain.tile_level(&mut slice[..surf_src.chain.slice_bytes], 0, 0, &PAT1);
        record_copy(&dst1);
        let tr1 = super::super::super::console_list::close(cl).expect("subcase 1 close");
        assert_eq!((tr1.copies, tr1.skipped), (1, 0), "subcase 1 translation: {tr1:?}");
        assert!(super::super::super::vram::materialized_resource(src_key).is_some());
        let stats1 = super::super::super::console_list::copy_stats();
        assert!(stats1.total >= 1);
        assert!(stats1.deferred_barriers >= 2 || stats1.deferred_src >= 1);

        let (out1, _) = refresh_for_with_writes(queue.as_raw(), &[cl], &[], &[]);
        assert_eq!(out1, super::super::super::sparse::PreparationOutcome::Ready);
        let pc_raw = super::super::super::console_list::pc_list(cl).expect("pc_list");
        let cmd1 = ID3D12CommandList::from_raw_borrowed(&pc_raw).unwrap().clone();
        own_work(|| {
            queue.ExecuteCommandLists(&[Some(cmd1)]);
            texture::wait(&dev, &queue).unwrap();
        });
        assert_eq!(read_1x1_r32g32(&dev, &queue, &dst1), PAT1);

        // --- Subcase 2: ended via dead_textures while shadowed in TEXTURES.shadowed ---
        let d_cover = console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R32G32_TYPELESS.0 as u32, 0x105);
        let mut raw_cover = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d_cover.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_cover,
        );
        assert!(hr >= 0 && !raw_cover.is_null(), "CreatePlacedResourceX(cover) failed: {hr:#x}");
        let cover_res = ID3D12Resource::from_raw(raw_cover);
        assert!(TEXTURES.lock().unwrap().shadowed.contains_key(&src_key));

        let slice = std::slice::from_raw_parts_mut(mem as *mut u8, src_size);
        surf_src.chain.tile_level(&mut slice[..surf_src.chain.slice_bytes], 0, 0, &PAT2);
        let ended = super::super::super::vram::dead_textures::end_for_test(
            src_key,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
        );
        assert!(ended.is_some());
        assert!(super::super::super::vram::materialized_resource(src_key).is_none());

        own_work(|| texture::wait(&dev, &queue).unwrap());
        alloc.Reset().unwrap();
        let reset_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> crate::util::HRESULT =
            vt(cl, 10);
        assert!(reset_fn(cl, alloc.as_raw(), std::ptr::null_mut()) >= 0);

        record_copy(&dst2);
        let tr2 = super::super::super::console_list::close(cl).expect("subcase 2 close");
        assert_eq!((tr2.copies, tr2.skipped), (1, 0));
        assert!(super::super::super::vram::materialized_resource(src_key).is_some());
        assert!(SHADOWED_REVIVED.load(Ordering::Acquire) >= 1);

        let (out2, _) = refresh_for_with_writes(queue.as_raw(), &[cl], &[], &[]);
        assert_eq!(out2, super::super::super::sparse::PreparationOutcome::Ready);
        assert_eq!(SHADOWED_REVIVED.load(Ordering::Acquire), 0);
        let pc_raw = super::super::super::console_list::pc_list(cl).expect("pc_list 2");
        let cmd2 = ID3D12CommandList::from_raw_borrowed(&pc_raw).unwrap().clone();
        own_work(|| {
            queue.ExecuteCommandLists(&[Some(cmd2)]);
            texture::wait(&dev, &queue).unwrap();
        });
        assert_eq!(read_1x1_r32g32(&dev, &queue, &dst2), PAT2);

        let release_fn: unsafe extern "system" fn(*mut c_void) -> u32 = vt(cl, 2);
        release_fn(cl);
        drop(cover_res);
        drop(src_res);
        drop(dst1);
        drop(dst2);
        uma.free(mem);
    }
}

/// Fix B (`rev#4195` §2B / §3): a shadowed texture revived via `requeue_materialized` whose
/// shadow-time refresh cleared `pending = false` must be re-marked `pending = true` with `known`
/// forgotten when uncovered by releasing the overlapping texture.
#[test]
fn revived_while_shadowed_requeues_pending_after_uncover() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _refresh = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let base_pending = PENDING.load(Ordering::Relaxed);
    let (old_key, cover_key) = (0xDEAD_3001usize, 0xDEAD_3002usize);
    let va = 0x7300_0000usize;
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, true, 21);
        old_e.dead_ended = false;
        texture_upload::all_zero(&old_e.known, old_e.src, tex.size() as usize);
        let _ = t.insert(old_key, old_e);
        let mut cover_e = mk_shadow_test_entry(va, &tex, true, 22);
        cover_e.pending = false;
        let _ = t.insert(cover_key, cover_e);
        assert!(t.shadowed.contains_key(&old_key));
        // Mark `old_key` non-placed so `requeue_materialized` takes the non-tile-sharing branch
        // and sets `revived_while_shadowed = true`.
        t.shadowed.get_mut(&old_key).unwrap().placed = false;
    }

    requeue_materialized(old_key);
    {
        let mut t = TEXTURES.lock().unwrap();
        {
            let e = t.shadowed.get(&old_key).unwrap();
            assert!(e.pending);
            assert!(e.revived_while_shadowed);
        }
        assert!(t.revived_shadowed_res.contains(&old_key));
        // Simulate shadow-time refresh drain (which may have read covering bytes).
        t.revived_shadowed_res.remove(&old_key);
        SHADOWED_REVIVED.store(t.revived_shadowed_res.len(), Ordering::Release);
        {
            let e = t.shadowed.get_mut(&old_key).unwrap();
            e.pending = false;
            texture_upload::all_zero(&e.known, e.src, tex.size() as usize);
        }
        // Now release cover_key to uncover old_key.
        let (present, _, delta, _, _) = t.remove_with_pending(cover_key);
        assert!(present);
        assert_eq!(delta, 1, "uncovering revived-while-shadowed entry must set pending_delta = 1");
        let uncovered = t.by_res.get(&old_key).expect("old_key uncovered into by_res");
        assert!(uncovered.pending, "uncovered entry must re-upload whole");
        assert!(!uncovered.revived_while_shadowed, "flag cleared on uncover");
        assert!(t.pending_res.contains(&old_key), "uncovered entry must be in pending_res");
        let _ = t.remove_with_pending(old_key);
        update_lengths(&t);
    }
    assert_eq!(PENDING.load(Ordering::Relaxed), base_pending);
    assert_eq!(SHADOWED_REVIVED.load(Ordering::Acquire), 0);
}

/// Fix A (`rev#4195` §2A / §3): `list_x::copy_texture_region_x` must call `note_copy_source_read`
/// even for NON-deferred lazy-level textures with `UCL_VRAM_DEFERRED_LAZY=0`.
#[test]
fn gpu_copy_texture_region_protects_non_deferred_lazy_level_source_mips() {
    const CHILD: &str = "UCL_TEST_NON_DEFERRED_COPY_SRC_MIP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_copy_texture_region_protects_non_deferred_lazy_level_source_mips",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "0")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_MIP_TRIM_PRESSURE", "1")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_src = console_desc(3, 256, 256, 1, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex_src = xg::Texture::new(&d_src).unwrap();
        let bytes = (tex_src.size() as usize).next_multiple_of(0x1_0000);
        let mem_src = uma.alloc(bytes, 0x1_0000).expect("UMA src") as usize;
        let mem_dst = uma.alloc(bytes, 0x1_0000).expect("UMA dst") as usize;
        std::ptr::write_bytes(mem_src as *mut u8, 0, bytes);
        std::ptr::write_bytes(mem_dst as *mut u8, 0, bytes);

        let mut raw_src = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem_src as u64,
            d_src.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_src,
        );
        assert!(hr >= 0 && !raw_src.is_null(), "CreatePlacedResourceX(src) failed: {hr:#x}");
        let src_res = ID3D12Resource::from_raw(raw_src);
        let src_key = src_res.as_raw() as usize;
        assert!(!super::super::super::vram::is_deferred(src_key), "expected non-deferred src");
        assert!(super::super::super::vram::has_lazy_levels(src_key), "expected lazy-level reserved src");
        assert_eq!(super::super::super::vram::target_min_srv_mip_for_test(src_key), None);

        let mut raw_dst = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem_dst as u64,
            d_src.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_dst,
        );
        assert!(hr >= 0 && !raw_dst.is_null(), "CreatePlacedResourceX(dst) failed: {hr:#x}");
        let dst_res = ID3D12Resource::from_raw(raw_dst);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw_list = pc_list.as_raw();
        super::super::super::real::adopt(raw_list, super::super::super::real::Kind::CommandList);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(src_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        super::super::super::list_x::copy_texture_region_x(raw_list, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        std::mem::forget((dst_loc, src_loc));
        assert_eq!(
            super::super::super::vram::target_min_srv_mip_for_test(src_key),
            Some(0),
            "copy_texture_region_x must protect mip 0 of a non-deferred lazy-level source"
        );
        let _ = pc_list.Close();
        drop(pc_list);
        drop(dst_res);
        drop(src_res);
        uma.free(mem_dst);
        uma.free(mem_src);
    }
}

/// Fix C (`rev#4195` §2C / §3): a partial sub-box `CopyTextureRegion` into a deferred all-zero
/// reserved texture must upload the title's zero bytes BEFORE the copy runs so recycled pool
/// tiles (`0x5A`) never leak outside the written `4x4` box on readback.
#[test]
fn gpu_partial_copy_into_deferred_reserved_preserves_title_bytes_outside_box() {
    const CHILD: &str = "UCL_TEST_PARTIAL_COPY_DEFERRED_RESERVED_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_partial_copy_into_deferred_reserved_preserves_title_bytes_outside_box",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_POOL_MB", "16")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0");
        if let Some(v) = std::env::var_os("UCL_TEST_SKIP_OWED_INIT") {
            cmd.env("UCL_TEST_SKIP_OWED_INIT", v);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(
            q_raw as usize,
            dev.as_raw() as usize,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
        );
        let _q_uploads = DirectQueueUploads::new(&queue);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let tex_bytes = tex.size() as usize;
        let alloc_bytes = tex_bytes.next_multiple_of(0x1_0000);

        // 1. Poison recycled VRAM pool tiles with 0x5A via a temporary texture, wait, and release.
        // Allocate `mem_dst` while `mem_poison` is still held so they live at disjoint VAs and
        // `dst_res` does not alias `poison_res` (forcing deferred creation + recycled pool reuse).
        let mem_poison = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA poison") as usize;
        let mem_dst = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA dst") as usize;
        assert_ne!(mem_poison, mem_dst);
        std::ptr::write_bytes(mem_poison as *mut u8, 0x5A, alloc_bytes);
        std::ptr::write_bytes(mem_dst as *mut u8, 0, alloc_bytes);
        let mut raw_poison = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem_poison as u64,
            d_tex.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_poison,
        );
        assert!(hr >= 0 && !raw_poison.is_null(), "CreatePlacedResourceX(poison) failed: {hr:#x}");
        let poison_res = ID3D12Resource::from_raw(raw_poison);
        let _ = super::super::super::vram::materialize_deferred(
            poison_res.as_raw() as usize,
            true,
            super::super::super::vram::MaterializeWhy::Upload,
        );
        let (out_p, _) = refresh_for_with_writes(q_raw, &[], &[], &[]);
        assert_eq!(out_p, super::super::super::sparse::PreparationOutcome::Ready);
        own_work(|| {
            texture::wait(dev, &queue).unwrap();
        });
        drop(poison_res);
        super::super::super::late_release::drain_known(true);
        own_work(|| {
            texture::wait(dev, &queue).unwrap();
        });
        super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);
        assert!(
            super::super::super::vram::flush_cooling_tiles_for_test() > 0,
            "poison texture release must return tiles to cooling queue so pool reuse is exercised"
        );
        uma.free(mem_poison);

        // 2. Create deferred all-zero 256x256 destination and scan it so pending=false & known=all_zero,
        //    then write non-zero title bytes (0x3C) into CPU memory so a bug that leaves stale zeros
        //    or leaked 0x5A poison tiles is immediately caught.
        let mut raw_dst = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem_dst as u64,
            d_tex.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_dst,
        );
        assert!(hr >= 0 && !raw_dst.is_null(), "CreatePlacedResourceX(dst) failed: {hr:#x}");
        let dst_res = ID3D12Resource::from_raw(raw_dst);
        let dst_key = dst_res.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(dst_key));
        let (out_z, _) = refresh_for_with_writes(q_raw, &[], &[], &[]);
        assert_eq!(out_z, super::super::super::sparse::PreparationOutcome::Ready);
        assert!(super::super::super::vram::materialized_resource(dst_key).is_none());
        assert!(!TEXTURES.lock().unwrap().by_res.get(&dst_key).unwrap().pending);
        let _skip_guard = SkipOwedInitEnvGuard::from_env();
        write_clean_unwatched_bytes(q_raw, dst_key, mem_dst, alloc_bytes, || {
            std::ptr::write_bytes(mem_dst as *mut u8, 0x3C, tex_bytes);
        });

        // 3. Record a partial 4x4 sub-box copy of 0xAA at (0, 0, 0) into dst_res.
        let mut up: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256 * 4,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up,
        )
        .unwrap();
        let up = up.unwrap();
        let mut mapped = std::ptr::null_mut();
        up.Map(0, None, Some(&mut mapped)).unwrap();
        std::ptr::write_bytes(mapped as *mut u8, 0xAA, 256 * 4);
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw_list = pc_list.as_raw();
        super::super::super::real::adopt(raw_list, super::super::super::real::Kind::CommandList);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        let (gw_w0, gw_p0) = super::super::super::vram::deferred_gpu_write_copy_stats();
        let reused_before = super::super::super::vram::pool_reused_tile_count_for_test();
        super::super::super::list_x::copy_texture_region_x(raw_list, &dst_loc, 0, 0, 0, &src_loc, &bx);
        std::mem::forget((dst_loc, src_loc));
        assert!(
            super::super::super::vram::pool_reused_tile_count_for_test() > reused_before,
            "destination materialization must reuse poisoned pool tiles"
        );
        assert_eq!(
            super::super::super::vram::deferred_gpu_write_copy_stats(),
            (gw_w0, gw_p0 + 1),
            "sub-box copy materialization must count as partial"
        );
        assert!(
            super::super::super::vram::has_owed_init(dst_key),
            "partial copy must record OWED_INIT debt before the list executes"
        );
        pc_list.Close().unwrap();
        let cmd: ID3D12CommandList = pc_list.cast().unwrap();
        // Submit through real ExecuteCommandLists so flush_owed_inits uploads 0x3C first.
        queue.ExecuteCommandLists(&[Some(cmd)]);
        own_work(|| {
            texture::wait(dev, &queue).unwrap();
        });

        let prepared = prepare_downloads(q_raw);
        assert_eq!(prepared.snapshot_len(), 1);
        let ready = submit_prepared_downloads(q_raw, prepared).expect("submit_prepared_downloads");
        queue.Signal(&fence, 1).unwrap();
        tie_downloads(fence.as_raw(), 1, ready);
        own_work(|| {
            texture::wait(dev, &queue).unwrap();
        });
        publish_through(&fence, 1);

        let got = std::slice::from_raw_parts(mem_dst as *const u8, tex_bytes);
        let aa_count = got.iter().filter(|&&b| b == 0xAA).count();
        let poison_count = got.iter().filter(|&&b| b == 0x5A).count();
        let title_count = got.iter().filter(|&&b| b == 0x3C).count();
        assert_eq!(aa_count, 4 * 4 * 4, "expected exact 4x4 RGBA box bytes (64x 0xAA)");
        assert_eq!(poison_count, 0, "recycled tile poison (0x5A) must not leak outside the box");
        assert_eq!(title_count, tex_bytes - 64, "all bytes outside the 4x4 box must stay title's 0x3C");

        drop(pc_list);
        drop(up);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem_dst);
    }
}

/// §3 (`rev#4195`): when `materialize_deferred` fails (simulated via `small_tex` OOM backoff),
/// `list_x::copy_texture_region_x` and `list_x::resource_barrier_x` skip cleanly, increment
/// `deferred_skip_counts()`, do not record a texture write, and leave the list valid to Close().
#[test]
fn gpu_failed_materialize_deferred_skips_copy_and_barrier() {
    const CHILD: &str = "UCL_TEST_FAILED_MAT_SKIPS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_failed_materialize_deferred_skips_copy_and_barrier",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_DEFER_SMALL_TEX", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "512")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_DEFERRED_SMALL_MIN_KB", "16")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_RELEASE_DEAD_TEXTURES", "1")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32_TYPELESS, DXGI_SAMPLE_DESC};
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_dst = console_desc(3, 1, 1, 1, 1, DXGI_FORMAT_R32G32_TYPELESS.0 as u32, 0x105);
        let mem = uma.alloc(0x4_0000, 0x1_0000).expect("UMA alloc") as usize;
        std::ptr::write_bytes(mem as *mut u8, 0, 0x4_0000);
        let mut raw_dst = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(),
            mem as u64,
            d_dst.as_ptr(),
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            std::ptr::null(),
            riid,
            &mut raw_dst,
        );
        assert!(hr >= 0 && !raw_dst.is_null(), "CreatePlacedResourceX(dst) failed: {hr:#x}");
        let dst_res = ID3D12Resource::from_raw(raw_dst);
        let dst_key = dst_res.as_raw() as usize;
        assert!(super::super::super::vram::is_small_tex_deferred(dst_key));
        super::super::super::vram::force_small_tex_oom_backoff_for_test(dst_key);

        let mut up: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up,
        )
        .unwrap();
        let up = up.unwrap();

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw_list = pc_list.as_raw();
        super::super::super::real::adopt(raw_list, super::super::super::real::Kind::CommandList);

        let (copy_before, bar_before) = super::super::super::list_x::deferred_skip_counts();
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32G32_TYPELESS,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        super::super::super::list_x::copy_texture_region_x(raw_list, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        std::mem::forget((dst_loc, src_loc));
        let bar: [u32; 8] = [
            0,
            0,
            dst_key as u32,
            (dst_key as u64 >> 32) as u32,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
            0,
        ];
        super::super::super::list_x::resource_barrier_x(raw_list, 1, &bar);

        assert_eq!(
            super::super::super::list_x::deferred_skip_counts(),
            (copy_before + 1, bar_before + 1),
            "failed materialization must increment both copy and barrier skip counters"
        );
        assert!(super::super::super::vram::materialized_resource(dst_key).is_none());
        let plan = super::super::super::list_x::submission_plan(&[raw_list]);
        let has_dst_write = plan.has_texture_write_for(dst_key);
        assert!(!has_dst_write, "skipped copy must not record a texture write");
        assert!(pc_list.Close().is_ok(), "list must close cleanly after skipped copy and barrier");

        super::super::super::vram::clear_small_tex_oom_backoff_for_test(dst_key);
        drop(pc_list);
        drop(up);
        drop(dst_res);
        uma.free(mem);
    }
}

unsafe fn make_upload_buf(dev: &ID3D12Device, size: u64, fill: u8) -> ID3D12Resource {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let mut up: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
        &mut up,
    )
    .unwrap();
    let up = up.unwrap();
    let mut mapped = std::ptr::null_mut();
    up.Map(0, None, Some(&mut mapped)).unwrap();
    std::ptr::write_bytes(mapped as *mut u8, fill, size as usize);
    up.Unmap(0, None);
    up
}

unsafe fn poison_and_flush_pool(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    uma: &crate::gpu::uma::Uma,
    d_tex: &[u8; 56],
    alloc_bytes: usize,
) -> usize {
    let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
    let mem_poison = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA poison") as usize;
    std::ptr::write_bytes(mem_poison as *mut u8, 0x5A, alloc_bytes);
    let mut raw_poison = std::ptr::null_mut();
    let hr = super::super::super::device_x::create_placed_resource_x(
        dev.as_raw(),
        mem_poison as u64,
        d_tex.as_ptr(),
        D3D12_RESOURCE_STATE_COMMON.0 as u32,
        std::ptr::null(),
        riid,
        &mut raw_poison,
    );
    assert!(hr >= 0 && !raw_poison.is_null(), "CreatePlacedResourceX(poison) failed: {hr:#x}");
    let poison_res = ID3D12Resource::from_raw(raw_poison);
    let _ = super::super::super::vram::materialize_deferred(
        poison_res.as_raw() as usize,
        true,
        super::super::super::vram::MaterializeWhy::Upload,
    );
    let (out_p, _) = refresh_for_with_writes(queue.as_raw(), &[], &[], &[]);
    assert_eq!(out_p, super::super::super::sparse::PreparationOutcome::Ready);
    own_work(|| {
        texture::wait(dev, queue).unwrap();
    });
    drop(poison_res);
    super::super::super::late_release::drain_known(true);
    own_work(|| {
        texture::wait(dev, queue).unwrap();
    });
    super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);
    assert!(
        super::super::super::vram::flush_cooling_tiles_for_test() > 0,
        "poison release must yield cooling tiles"
    );
    mem_poison
}

unsafe fn read_subresource_rgba(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    res: &ID3D12Resource,
    sub: u32,
) -> (Vec<u8>, u32, u32) {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let desc = res.GetDesc();
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
    dev.GetCopyableFootprints(&desc, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
    let mut rb: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: total,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
        &mut rb,
    )
    .unwrap();
    let rb = rb.unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::transmute_copy(&rb),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::transmute_copy(res),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
    list.Close().unwrap();
    own_work(|| {
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        texture::wait(dev, queue).unwrap();
    });
    let mut p = std::ptr::null_mut();
    rb.Map(0, None, Some(&mut p)).unwrap();
    let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
    for y in 0..rows as usize {
        out.extend_from_slice(std::slice::from_raw_parts(
            (p as *const u8).add(y * fp.Footprint.RowPitch as usize),
            row_bytes as usize,
        ));
    }
    rb.Unmap(0, None);
    (out, fp.Footprint.Width, fp.Footprint.Height)
}

unsafe fn tile_2mip_rgba(tex: &xg::Texture, mem: usize, m0_fill: u8, m1_fill: u8) {
    let surf = tex.texels().unwrap();
    let slice = std::slice::from_raw_parts_mut(mem as *mut u8, tex.size() as usize);
    let l0 = &surf.chain.levels[0];
    let l1 = &surf.chain.levels[1];
    let b0 = vec![m0_fill; l0.width * l0.height * surf.bpe as usize];
    let b1 = vec![m1_fill; l1.width * l1.height * surf.bpe as usize];
    surf.chain.tile_level(&mut slice[..surf.chain.slice_bytes], 0, 0, &b0);
    surf.chain.tile_level(&mut slice[..surf.chain.slice_bytes], 1, 0, &b1);
}

struct SkipOwedInitEnvGuard;
impl SkipOwedInitEnvGuard {
    fn from_env() -> Self {
        if std::env::var_os("UCL_TEST_SKIP_OWED_INIT").is_some_and(|v| v == "1") {
            set_skip_owed_init_for_test(true);
        }
        Self
    }
}
impl Drop for SkipOwedInitEnvGuard {
    fn drop(&mut self) {
        set_skip_owed_init_for_test(false);
    }
}

/// Write non-zero title bytes into `mem_dst` AFTER the initial zero-scan and clear write-watch
/// so `refresh_for_with_writes` sees a clean, non-pending deferred texture — proving that ONLY
/// `flush_owed_inits_for_submission` initializes the backing tiles (`rev#4207` #5).
unsafe fn write_clean_unwatched_bytes(
    q_raw: *mut c_void,
    dst_key: usize,
    mem_dst: usize,
    alloc_bytes: usize,
    write: impl FnOnce(),
) {
    use windows_sys::Win32::System::Memory::ResetWriteWatch;
    write();
    let rc = ResetWriteWatch(mem_dst as *mut c_void, alloc_bytes);
    assert_eq!(rc, 0, "ResetWriteWatch must succeed on UMA memory");
    let (out, _) = refresh_for_with_writes(q_raw, &[], &[], &[]);
    assert_eq!(out, super::super::super::sparse::PreparationOutcome::Ready);
    assert!(
        super::super::super::vram::materialized_resource(dst_key).is_none(),
        "refresh must leave clean unwatched texture unmaterialized on its placeholder"
    );
    assert!(!TEXTURES.lock().unwrap().by_res.get(&dst_key).unwrap().pending);
}

/// Test 1 (`rev#4200` §3 / `rev#4204`): whole copy `0xAA` to mip 0 of a 2-mip deferred texture
/// initializes mip 1 from title memory (`0x7E`) so recycled `0x5A` poison never leaks into mip 1.
#[test]
fn gpu_multi_mip_whole_copy_mip0_preserves_mip1_title_bytes() {
    const CHILD: &str = "UCL_TEST_MULTI_MIP_WHOLE_MIP0_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_multi_mip_whole_copy_mip0_preserves_mip1_title_bytes",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_POOL_MB", "16")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0");
        if let Some(v) = std::env::var_os("UCL_TEST_SKIP_OWED_INIT") {
            cmd.env("UCL_TEST_SKIP_OWED_INIT", v);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);

        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem_dst = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA dst") as usize;
        std::ptr::write_bytes(mem_dst as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);

        let mut raw_dst = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(), mem_dst as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw_dst,
        );
        assert!(hr >= 0 && !raw_dst.is_null());
        let dst_res = ID3D12Resource::from_raw(raw_dst);
        let dst_key = dst_res.as_raw() as usize;
        let (out_z, _) = refresh_for_with_writes(q_raw, &[], &[], &[]);
        assert_eq!(out_z, super::super::super::sparse::PreparationOutcome::Ready);
        assert!(super::super::super::vram::materialized_resource(dst_key).is_none());
        let _skip_guard = SkipOwedInitEnvGuard::from_env();
        write_clean_unwatched_bytes(q_raw, dst_key, mem_dst, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem_dst, 0x3C, 0x7E);
        });

        let up = make_upload_buf(dev, 256 * 4 * 256, 0xAA);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw_list = pc_list.as_raw();
        super::super::super::real::adopt(raw_list, super::super::super::real::Kind::CommandList);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 256, Height: 256, Depth: 1, RowPitch: 256 * 4 },
                },
            },
        };
        let reused0 = super::super::super::vram::pool_reused_tile_count_for_test();
        super::super::super::list_x::copy_texture_region_x(raw_list, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        std::mem::forget((dst_loc, src_loc));
        assert!(super::super::super::vram::pool_reused_tile_count_for_test() > reused0);
        pc_list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(pc_list.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        let real = super::super::super::vram::materialized_resource(dst_key).unwrap();
        let (m0, _, _) = read_subresource_rgba(dev, &queue, &real, 0);
        let (m1, _, _) = read_subresource_rgba(dev, &queue, &real, 1);
        assert!(m0.iter().all(|&b| b == 0xAA), "mip 0 must be all 0xAA");
        assert!(m1.iter().all(|&b| b == 0x7E), "mip 1 must keep title's 0x7E (zero 0x5A leak)");
        assert!(!m1.iter().any(|&b| b == 0x5A));

        drop(real);
        drop(up);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem_dst);
    }
}

/// Test 2 (`rev#4204`): whole copy `0xAA` to mip 0 sets `gpu_written=true`, then partial `4x4`
/// `0xBB` box to (lazy-unmapped) mip 1 MUST initialize mip 1 from title bytes (`0x7E`) bypassing
/// `gpu_written` suppression for owed subresource 1 only, keeping mip 0 as `0xAA`.
#[test]
fn gpu_multi_mip_whole_mip0_then_partial_box_mip1_preserves_both() {
    const CHILD: &str = "UCL_TEST_MULTI_MIP_WHOLE_THEN_PARTIAL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_multi_mip_whole_mip0_then_partial_box_mip1_preserves_both",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_POOL_MB", "16")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0");
        if let Some(v) = std::env::var_os("UCL_TEST_SKIP_OWED_INIT") {
            cmd.env("UCL_TEST_SKIP_OWED_INIT", v);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);

        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem_dst = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA dst") as usize;
        std::ptr::write_bytes(mem_dst as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);

        let mut raw_dst = std::ptr::null_mut();
        let hr = super::super::super::device_x::create_placed_resource_x(
            dev.as_raw(), mem_dst as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw_dst,
        );
        assert!(hr >= 0 && !raw_dst.is_null());
        let dst_res = ID3D12Resource::from_raw(raw_dst);
        let dst_key = dst_res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        let _skip_guard = SkipOwedInitEnvGuard::from_env();
        write_clean_unwatched_bytes(q_raw, dst_key, mem_dst, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem_dst, 0x3C, 0x7E);
        });

        // Submit 1: whole copy 0xAA to mip 0 -> sets gpu_written=true.
        let up_a = make_upload_buf(dev, 256 * 4 * 256, 0xAA);
        let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None).unwrap();
        let rlist1 = list1.as_raw();
        super::super::super::real::adopt(rlist1, super::super::super::real::Kind::CommandList);
        let dl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let sl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_a.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 256, Height: 256, Depth: 1, RowPitch: 256 * 4 },
                },
            },
        };
        super::super::super::list_x::copy_texture_region_x(rlist1, &dl1, 0, 0, 0, &sl1, std::ptr::null());
        std::mem::forget((dl1, sl1));
        list1.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list1.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());
        assert!(TEXTURES.lock().unwrap().by_res.get(&dst_key).unwrap().gpu_written);

        // Mark mip 1 owed explicitly (simulates lazy-unmapped mip 1 freshly mapped after mip 0 was gpu_written).
        super::super::super::vram::mark_owed_levels(dst_key, 2, 1, &[1]);

        // Submit 2: partial 4x4 0xBB box to mip 1.
        let up_b = make_upload_buf(dev, 256 * 4, 0xBB);
        let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).unwrap();
        let rlist2 = list2.as_raw();
        super::super::super::real::adopt(rlist2, super::super::super::real::Kind::CommandList);
        let dl2 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl2 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_b.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(rlist2, &dl2, 0, 0, 0, &sl2, &bx);
        std::mem::forget((dl2, sl2));
        list2.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list2.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        let real = super::super::super::vram::materialized_resource(dst_key).unwrap();
        let (m0, _, _) = read_subresource_rgba(dev, &queue, &real, 0);
        let (m1, _, _) = read_subresource_rgba(dev, &queue, &real, 1);
        assert!(m0.iter().all(|&b| b == 0xAA), "mip 0 must remain 0xAA (not overwritten by mip 1 owed-init)");
        assert_eq!(m1.iter().filter(|&&b| b == 0xBB).count(), 64, "mip 1 box must contain 0xBB");
        assert_eq!(m1.iter().filter(|&&b| b == 0x7E).count(), m1.len() - 64, "mip 1 outside box must contain title's 0x7E");
        assert_eq!(m1.iter().filter(|&&b| b == 0x5A).count(), 0);

        drop(real);
        drop(up_a);
        drop(up_b);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem_dst);
    }
}

/// Test 3 (`rev#4204`): out-of-order submit (record A partial box mip 1, record B whole mip 1,
/// submit B first then A) and discarded-list subcase (debt persists if A is never submitted).
#[test]
fn gpu_owed_init_out_of_order_submit_and_discarded_list() {
    const CHILD: &str = "UCL_TEST_OWED_OOO_AND_DISCARD_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_owed_init_out_of_order_submit_and_discarded_list",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_POOL_MB", "16")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0");
        if let Some(v) = std::env::var_os("UCL_TEST_SKIP_OWED_INIT") {
            cmd.env("UCL_TEST_SKIP_OWED_INIT", v);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);

        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem1 = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA 1") as usize;
        let mem2 = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA 2") as usize;
        std::ptr::write_bytes(mem1 as *mut u8, 0, alloc_bytes);
        std::ptr::write_bytes(mem2 as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);
        let mut raw1 = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem1 as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw1) >= 0);
        let dst1 = ID3D12Resource::from_raw(raw1);
        let key1 = dst1.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        let _skip_guard = SkipOwedInitEnvGuard::from_env();
        write_clean_unwatched_bytes(q_raw, key1, mem1, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem1, 0x3C, 0x7E);
        });

        let up_bb = make_upload_buf(dev, 256 * 4, 0xBB);
        let up_cc = make_upload_buf(dev, 128 * 4 * 128, 0xCC);
        let alloc_a: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list_a: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_a, None).unwrap();
        super::super::super::real::adopt(list_a.as_raw(), super::super::super::real::Kind::CommandList);
        let dl_a = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst1.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl_a = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_bb.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list_a.as_raw(), &dl_a, 0, 0, 0, &sl_a, &bx);
        std::mem::forget((dl_a, sl_a));
        list_a.Close().unwrap();

        let alloc_b: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list_b: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_b, None).unwrap();
        super::super::super::real::adopt(list_b.as_raw(), super::super::super::real::Kind::CommandList);
        let dl_b = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst1.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl_b = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_cc.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 128, Height: 128, Depth: 1, RowPitch: 128 * 4 },
                },
            },
        };
        super::super::super::list_x::copy_texture_region_x(list_b.as_raw(), &dl_b, 0, 0, 0, &sl_b, std::ptr::null());
        std::mem::forget((dl_b, sl_b));
        list_b.Close().unwrap();

        // Submit B first, then A.
        queue.ExecuteCommandLists(&[Some(list_b.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());
        queue.ExecuteCommandLists(&[Some(list_a.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        let real1 = super::super::super::vram::materialized_resource(key1).unwrap();
        let (m0, _, _) = read_subresource_rgba(dev, &queue, &real1, 0);
        let (m1, _, _) = read_subresource_rgba(dev, &queue, &real1, 1);
        assert!(m0.iter().all(|&b| b == 0x3C), "mip 0 must be initialized to title's 0x3C (zero 0x5A leak)");
        assert_eq!(m1.iter().filter(|&&b| b == 0xBB).count(), 64, "A's 4x4 box must overwrite B");
        assert_eq!(m1.iter().filter(|&&b| b == 0xCC).count(), m1.len() - 64, "outside box must stay B's 0xCC");

        // Subcase: discarded list keeps OWED_INIT debt.
        let mut raw2 = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem2 as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw2) >= 0);
        let dst2 = ID3D12Resource::from_raw(raw2);
        let key2 = dst2.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        let alloc_c: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list_c: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc_c, None).unwrap();
        super::super::super::real::adopt(list_c.as_raw(), super::super::super::real::Kind::CommandList);
        let dl_c = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst2.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl_c = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_bb.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        super::super::super::list_x::copy_texture_region_x(list_c.as_raw(), &dl_c, 0, 0, 0, &sl_c, &bx);
        std::mem::forget((dl_c, sl_c));
        drop(list_c); // never submitted
        assert!(super::super::super::vram::has_owed_init(key2), "discarded list must leave OWED_INIT debt intact");

        drop(real1);
        drop(up_bb);
        drop(up_cc);
        drop(dst1);
        drop(dst2);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem2);
        uma.free(mem1);
    }
}

/// Test 4 (`rev#4204`): self-copy `mip 0 -> mip 1` on a single deferred 2-mip texture materializes
/// `src` before `dst`, initializes both before the copy, so mip 1 receives title's `0x3C`.
#[test]
fn gpu_same_deferred_texture_mip0_to_mip1_copy_initializes_src_and_dst() {
    const CHILD: &str = "UCL_TEST_SELF_COPY_MIP0_TO_MIP1_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_same_deferred_texture_mip0_to_mip1_copy_initializes_src_and_dst",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_POOL_MB", "16")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0");
        if let Some(v) = std::env::var_os("UCL_TEST_SKIP_OWED_INIT") {
            cmd.env("UCL_TEST_SKIP_OWED_INIT", v);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);

        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA self") as usize;
        std::ptr::write_bytes(mem as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);

        let mut raw = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw) >= 0);
        let res = ID3D12Resource::from_raw(raw);
        let key = res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        let _skip_guard = SkipOwedInitEnvGuard::from_env();
        write_clean_unwatched_bytes(q_raw, key, mem, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem, 0x3C, 0x7E);
        });

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        super::super::super::real::adopt(list.as_raw(), super::super::super::real::Kind::CommandList);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let src_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 128, bottom: 128, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list.as_raw(), &dst_loc, 0, 0, 0, &src_loc, &bx);
        std::mem::forget((dst_loc, src_loc));
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        let real = super::super::super::vram::materialized_resource(key).unwrap();
        let (m1, _, _) = read_subresource_rgba(dev, &queue, &real, 1);
        assert!(m1.iter().all(|&b| b == 0x3C), "self-copy mip 0 -> mip 1 must deliver title's 0x3C");

        drop(real);
        drop(res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem);
    }
}

/// Test 5 (`rev#4207` #2): forced staging failure during owed-init does not stop or panic the
/// title, increments `owed_init_stats().1`, DROPS the submitted partial write's debt (counted under
/// `OWED_DROPPED_UNPAID`), and ensures a second partial write does NOT overwrite the first box.
#[test]
fn gpu_owed_init_forced_staging_failure_drops_written_debt_and_preserves_first_box() {
    const CHILD: &str = "UCL_TEST_OWED_FORCED_FAIL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_owed_init_forced_staging_failure_drops_written_debt_and_preserves_first_box",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    struct ResetFail;
    impl Drop for ResetFail {
        fn drop(&mut self) {
            set_force_owed_init_staging_fail_for_test(false);
        }
    }
    let _reset = ResetFail;
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);
        let mem = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA fail") as usize;
        std::ptr::write_bytes(mem as *mut u8, 0, alloc_bytes);

        let mut raw = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw) >= 0);
        let dst_res = ID3D12Resource::from_raw(raw);
        let dst_key = dst_res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        write_clean_unwatched_bytes(q_raw, dst_key, mem, alloc_bytes, || {
            std::ptr::write_bytes(mem as *mut u8, 0x3C, tex.size() as usize);
        });

        // Submit 1: forced failure on partial 4x4 0xAA box at (0, 0).
        let up_a = make_upload_buf(dev, 256 * 4, 0xAA);
        let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None).unwrap();
        super::super::super::real::adopt(list1.as_raw(), super::super::super::real::Kind::CommandList);
        let dl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let sl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_a.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list1.as_raw(), &dl1, 0, 0, 0, &sl1, &bx);
        std::mem::forget((dl1, sl1));
        list1.Close().unwrap();

        let (_, fail_before) = super::super::super::vram::owed_init_stats();
        let unpaid_before = super::super::super::vram::owed_dropped_unpaid_for_test();
        set_force_owed_init_staging_fail_for_test(true);
        queue.ExecuteCommandLists(&[Some(list1.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());
        set_force_owed_init_staging_fail_for_test(false);

        assert!(
            super::super::super::vram::owed_init_stats().1 >= fail_before + 1,
            "forced owed-init failure must increment OWED_INIT_FAILED without stopping title"
        );
        assert!(
            !super::super::super::vram::has_owed_init(dst_key),
            "submitted partial write must drop owed debt even when init failed (rev#4207 #2)"
        );
        assert!(
            super::super::super::vram::owed_dropped_unpaid_for_test() >= unpaid_before + 1,
            "dropped unpaid debt must increment OWED_DROPPED_UNPAID"
        );

        // Submit 2: partial 4x4 0xBB box at (8, 0) must NOT overwrite Submit 1's 0xAA box with 0x3C.
        let up_b = make_upload_buf(dev, 256 * 4, 0xBB);
        let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).unwrap();
        super::super::super::real::adopt(list2.as_raw(), super::super::super::real::Kind::CommandList);
        let dl2 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let sl2 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_b.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        super::super::super::list_x::copy_texture_region_x(list2.as_raw(), &dl2, 8, 0, 0, &sl2, &bx);
        std::mem::forget((dl2, sl2));
        list2.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list2.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        let real = super::super::super::vram::materialized_resource(dst_key).unwrap();
        let (got, _, _) = read_subresource_rgba(dev, &queue, &real, 0);
        assert_eq!(got.iter().filter(|&&b| b == 0xAA).count(), 64, "first box (0xAA) must survive second partial submit");
        assert_eq!(got.iter().filter(|&&b| b == 0xBB).count(), 64, "second box (0xBB) must land cleanly");

        drop(real);
        drop(up_a);
        drop(up_b);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem);
    }
}

/// Test 7 (`rev#4207` #1): `list_x::kickoff_x` flushes `OWED_INIT` for its own segment (using the
/// local `texture_writes` vec taken by `take_kickoff_effects`, NOT emptied `LISTS[this]`).
#[test]
fn gpu_kickoff_x_flushes_owed_init_for_own_segment() {
    const CHILD: &str = "UCL_TEST_KICKOFF_OWED_INIT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_kickoff_x_flushes_owed_init_for_own_segment",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_VRAM_POOL_MB", "16")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0");
        if let Some(v) = std::env::var_os("UCL_TEST_SKIP_OWED_INIT") {
            cmd.env("UCL_TEST_SKIP_OWED_INIT", v);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let tex_bytes = tex.size() as usize;
        let alloc_bytes = tex_bytes.next_multiple_of(0x1_0000);

        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem_dst = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA kickoff") as usize;
        std::ptr::write_bytes(mem_dst as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);

        let mut raw_dst = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem_dst as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw_dst) >= 0);
        let dst_res = ID3D12Resource::from_raw(raw_dst);
        let dst_key = dst_res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        let _skip_guard = SkipOwedInitEnvGuard::from_env();
        write_clean_unwatched_bytes(q_raw, dst_key, mem_dst, alloc_bytes, || {
            std::ptr::write_bytes(mem_dst as *mut u8, 0x3C, tex_bytes);
        });

        let up = make_upload_buf(dev, 256 * 4, 0xAA);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let pc_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let list_raw = pc_list.as_raw();
        super::super::super::real::adopt(list_raw, super::super::super::real::Kind::CommandList);
        super::super::super::list_x::on_create(list_raw, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        super::super::super::bind::reset(list_raw, alloc.as_raw() as usize, 0);
        super::super::super::list_x::note_queue_for_lists(q_raw as usize, &[list_raw]);

        let dl = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let sl = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list_raw, &dl, 0, 0, 0, &sl, &bx);
        std::mem::forget((dl, sl));

        let kw0 = super::super::super::list_x::kickoff_texture_write_count();
        super::super::super::list_x::kickoff_x(list_raw);
        own_work(|| texture::wait(dev, &queue).unwrap());
        assert!(
            super::super::super::list_x::kickoff_texture_write_count() > kw0,
            "kickoff_x must count texture_writes from its own segment"
        );

        let real = super::super::super::vram::materialized_resource(dst_key).unwrap();
        let (got, _, _) = read_subresource_rgba(dev, &queue, &real, 0);
        assert_eq!(got.iter().filter(|&&b| b == 0xAA).count(), 64, "kickoff_x box must be 0xAA");
        assert_eq!(got.iter().filter(|&&b| b == 0x5A).count(), 0, "poison 0x5A must not leak");
        assert_eq!(got.iter().filter(|&&b| b == 0x3C).count(), got.len() - 64, "outside box must be title's 0x3C");

        drop(real);
        drop(pc_list);
        drop(up);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem_dst);
    }
}

/// Test 6 (`rev#4204`): normal streaming first upload (never-materialized deferred texture) stays
/// on the title's DIRECT queue, while a materialized `whole_upload_due` deferred texture routes to
/// `OWN_UPLOADS`.
#[test]
fn gpu_streaming_first_upload_stays_on_title_direct_queue() {
    const CHILD: &str = "UCL_TEST_STREAMING_TITLE_QUEUE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_streaming_first_upload_stays_on_title_direct_queue",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = Arc::new(xg::Texture::new(&d_tex).unwrap());
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);
        let mem1 = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA 1") as usize;
        let mem2 = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA 2") as usize;
        std::ptr::write_bytes(mem1 as *mut u8, 0x3C, alloc_bytes);
        std::ptr::write_bytes(mem2 as *mut u8, 0x4D, alloc_bytes);

        // 1. Never-materialized deferred texture -> must stay on title DIRECT queue.
        let mut raw1 = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem1 as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw1) >= 0);
        let res1 = ID3D12Resource::from_raw(raw1);
        let key1 = res1.as_raw() as usize;
        assert!(super::super::super::vram::is_deferred(key1));
        assert!(super::super::super::vram::materialized_resource(key1).is_none());
        assert!(!super::super::super::vram::deferred_needs_own_queue_upload(key1));

        reset_upload_queue_counts_for_test();
        let due1 = Due {
            res: res1.clone(),
            device: dev.as_raw() as usize,
            src: mem1,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due1], &[], 0x1000, Some(&queue));
        own_work(|| texture::wait(dev, &queue).unwrap());
        let (title_n, own_n) = upload_queue_counts_for_test();
        assert!(title_n >= 1 && own_n == 0, "streaming first upload must use title queue (got title={title_n}, own={own_n})");

        // 2. Materialized whole_upload_due deferred texture -> must route to OWN_UPLOADS.
        let mut raw2 = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem2 as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw2) >= 0);
        let res2 = ID3D12Resource::from_raw(raw2);
        let key2 = res2.as_raw() as usize;
        let _ = super::super::super::vram::materialize_deferred(key2, true, super::super::super::vram::MaterializeWhy::View);
        super::super::super::vram::mark_owed_all(key2, 1);
        assert!(super::super::super::vram::deferred_needs_own_queue_upload(key2));

        reset_upload_queue_counts_for_test();
        let due2 = Due {
            res: res2.clone(),
            device: dev.as_raw() as usize,
            src: mem2,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            whole: true,
            again: texture_upload::Change::None,
            known: Default::default(),
            target: false,
            pages: None,
            generation: 1,
            fallback_upload_diag: None,
        };
        upload_all(vec![due2], &[], 0x1000, Some(&queue));
        own_work(|| texture::wait(dev, &queue).unwrap());
        let (_, own_n2) = upload_queue_counts_for_test();
        assert!(own_n2 >= 1, "materialized owed/whole_upload_due texture must route to OWN_UPLOADS (got own={own_n2})");

        drop(res1);
        drop(res2);
        uma.free(mem2);
        uma.free(mem1);
    }
}

/// `rev#4223` Commit A: A, B, A by address revives A to active (covering B); skips upload when
/// bytes are unchanged since A's last upload, and marks A pending when bytes changed.
#[test]
fn view_at_aba_revives_covered_and_uploads_only_when_bytes_changed() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _refresh = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf_a = vec![0x33u8; 0x1_0000];
    let va_a = buf_a.as_mut_ptr() as usize;
    let desc_a = console_desc(3, 64, 64, 1, 1, 28, 0x105);
    let tex = Arc::new(xg::Texture::new(&desc_a).unwrap());
    let size = tex.size() as usize;
    assert!(size <= buf_a.len());
    let (key_a, key_b) = (0xABA0_0001usize, 0xABA0_0002usize);

    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_a = mk_shadow_test_entry(va_a, &tex, false, 1);
        e_a.dead_ended = false;
        e_a.pending = false;
        unsafe { texture_upload::populate_hashes_for_test(&e_a.known, va_a, size) };
        let _ = t.insert(key_a, e_a);
        let mut e_b = mk_shadow_test_entry(va_a + 0x1000, &tex, false, 2);
        e_b.dead_ended = false;
        e_b.pending = false;
        let _ = t.insert(key_b, e_b);
        assert!(t.shadowed.contains_key(&key_a));
        assert!(t.by_res.contains_key(&key_b));
        update_lengths(&t);
    }

    let before = view_at_revive_stats();
    // Case 1: bytes unchanged -> A revived to active, B shadowed, A NOT marked pending.
    unsafe { revive_on_view_at_hit(key_a, &desc_a) };
    let after_same = view_at_revive_stats();
    {
        let t = TEXTURES.lock().unwrap();
        assert!(t.by_res.contains_key(&key_a), "A must be active after view_at hit");
        assert!(t.shadowed.contains_key(&key_b), "B must be shadowed after A revived");
        assert!(!t.by_res[&key_a].pending, "unchanged A must not re-upload");
    }
    assert_eq!(after_same[0], before[0] + 1);
    assert_eq!(after_same[3], before[3] + 1);

    // Case 2: B re-inserted (covers A), bytes change -> A revived and marked pending for upload.
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_b = mk_shadow_test_entry(va_a + 0x1000, &tex, false, 3);
        e_b.dead_ended = false;
        e_b.pending = false;
        let _ = t.insert(key_b, e_b);
        assert!(t.shadowed.contains_key(&key_a));
    }
    buf_a[0] = 0xCC;
    unsafe { revive_on_view_at_hit(key_a, &desc_a) };
    let after_changed = view_at_revive_stats();
    let base_pending = {
        let mut t = TEXTURES.lock().unwrap();
        assert!(t.by_res.contains_key(&key_a), "A must be active after second view_at hit");
        assert!(t.shadowed.contains_key(&key_b), "B must be shadowed after second A revive");
        assert!(t.by_res[&key_a].pending, "changed A must be marked pending");
        let (_, _, d1, _, _) = t.remove_with_pending(key_a);
        let (_, _, d2, _, _) = t.remove_with_pending(key_b);
        update_lengths(&t);
        d1 + d2
    };
    adjust_pending(base_pending);
    assert_eq!(after_changed[0], after_same[0] + 1);
    assert_eq!(after_changed[2], after_same[2] + 1);
}

#[test]
fn small_end_evidence_coverer_never_written_kept() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x44u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let (old_k, cov_k) = (0xE100_0001usize, 0xE100_0002usize);
    let (old_gen, old_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, false, 1);
        old_e.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&old_e.known, va, size) };
        let _ = t.insert(old_k, old_e);
        let mut cov_e = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        cov_e.dead_ended = false;
        let _ = t.insert(cov_k, cov_e);
        let o = &t.shadowed[&old_k];
        (o.generation, o.revival_gen)
    };
    let snap = match prepare_small_end_check(old_k, old_gen, Some(old_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready"),
    };
    let (ev, _) = unsafe { evaluate_small_end_evidence(&snap) };
    let mut t = TEXTURES.lock().unwrap();
    let _ = t.remove_with_pending(old_k);
    let _ = t.remove_with_pending(cov_k);
    update_lengths(&t);
    assert_eq!(ev, SmallEndEvidence::Same);
}

#[test]
fn small_end_evidence_one_of_two_pages_overwritten_kept() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    // 64x64 RGBA8 is 16 KiB (4 pages): fill page 0 and page 1 non-zero, overwrite only page 0.
    let mut buf = vec![0x55u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let (old_k, cov_k) = (0xE200_0001usize, 0xE200_0002usize);
    let (old_gen, old_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, false, 1);
        old_e.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&old_e.known, va, size) };
        let _ = t.insert(old_k, old_e);
        let mut cov_e = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        cov_e.dead_ended = false;
        let _ = t.insert(cov_k, cov_e);
        let o = &t.shadowed[&old_k];
        (o.generation, o.revival_gen)
    };
    buf[0] = 0xAA; // modify only first page
    let snap = match prepare_small_end_check(old_k, old_gen, Some(old_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready"),
    };
    let (ev, _) = unsafe { evaluate_small_end_evidence(&snap) };
    let mut t = TEXTURES.lock().unwrap();
    let _ = t.remove_with_pending(old_k);
    let _ = t.remove_with_pending(cov_k);
    update_lengths(&t);
    assert_eq!(ev, SmallEndEvidence::Partly);
}

#[test]
fn small_end_evidence_all_pages_overwritten_ended() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x55u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let (old_k, cov_k) = (0xE300_0001usize, 0xE300_0002usize);
    let (old_gen, old_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, false, 1);
        old_e.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&old_e.known, va, size) };
        let _ = t.insert(old_k, old_e);
        let mut cov_e = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        cov_e.dead_ended = false;
        let _ = t.insert(cov_k, cov_e);
        let o = &t.shadowed[&old_k];
        (o.generation, o.revival_gen)
    };
    buf[..size].fill(0xEE); // overwrite every page
    let snap = match prepare_small_end_check(old_k, old_gen, Some(old_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready"),
    };
    let (ev, _) = unsafe { evaluate_small_end_evidence(&snap) };
    let mut t = TEXTURES.lock().unwrap();
    let _ = t.remove_with_pending(old_k);
    let _ = t.remove_with_pending(cov_k);
    update_lengths(&t);
    assert_eq!(ev, SmallEndEvidence::Changed);
}

#[test]
fn small_end_evidence_unknown_hash_and_partial_zero_hash_kept() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x77u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let (old_k, cov_k) = (0xE400_0001usize, 0xE400_0002usize);

    // Case 1: empty hashes -> UnkNoHashes.
    let (old_gen, old_rgen, known) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, false, 1);
        old_e.dead_ended = false;
        let k = Arc::clone(&old_e.known);
        let _ = t.insert(old_k, old_e);
        let mut cov_e = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        cov_e.dead_ended = false;
        let _ = t.insert(cov_k, cov_e);
        let o = &t.shadowed[&old_k];
        (o.generation, o.revival_gen, k)
    };
    let snap = match prepare_small_end_check(old_k, old_gen, Some(old_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready"),
    };
    let (ev_empty, _) = unsafe { evaluate_small_end_evidence(&snap) };

    // Case 2: partial zero hash (`all_sent` initializes all slots to 0) -> UnkPartlyKnown.
    texture_upload::all_sent(&known, va, size);
    let (ev_zero, _) = unsafe { evaluate_small_end_evidence(&snap) };

    let mut t = TEXTURES.lock().unwrap();
    let _ = t.remove_with_pending(old_k);
    let _ = t.remove_with_pending(cov_k);
    update_lengths(&t);
    assert_eq!(ev_empty, SmallEndEvidence::UnkNoHashes);
    assert_eq!(ev_zero, SmallEndEvidence::UnkPartlyKnown);
}

#[test]
fn small_end_generation_changed_between_compare_and_lock_not_ended() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x11u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let (old_k, cov_k) = (0xE500_0001usize, 0xE500_0002usize);
    let (old_gen, old_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, false, 1);
        old_e.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&old_e.known, va, size) };
        let _ = t.insert(old_k, old_e);
        let mut cov_e = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        cov_e.dead_ended = false;
        let _ = t.insert(cov_k, cov_e);
        let o = &t.shadowed[&old_k];
        (o.generation, o.revival_gen)
    };
    let snap = match prepare_small_end_check(old_k, old_gen, Some(old_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready"),
    };
    buf[..size].fill(0x99);
    let (ev, _) = unsafe { evaluate_small_end_evidence(&snap) };
    assert_eq!(ev, SmallEndEvidence::Changed);

    // Simulate revival_gen advancing between unlocked compare and Phase 3 lock.
    {
        let mut t = TEXTURES.lock().unwrap();
        t.shadowed.get_mut(&old_k).unwrap().revival_gen += 1;
    }
    let chk_rev = check_covered_for_dead_texture(old_k, old_gen, Some(old_rgen), true);
    let chk_gen = check_covered_for_dead_texture(old_k, old_gen + 99, Some(old_rgen), true);
    let mut t = TEXTURES.lock().unwrap();
    let _ = t.remove_with_pending(old_k);
    let _ = t.remove_with_pending(cov_k);
    update_lengths(&t);
    assert_eq!(chk_rev, CoveredCheck::Revived);
    assert_eq!(chk_gen, CoveredCheck::GoneOrUncovered);
}

#[test]
fn small_revive_under_live_target_keeps_target_tiles_and_writers() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x22u8; 0x2_0000];
    let va = buf.as_mut_ptr() as usize;
    let desc_small = console_desc(3, 64, 64, 1, 1, 28, 0x105);
    let tex_small = Arc::new(xg::Texture::new(&desc_small).unwrap());
    let tex_big = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
    let (a_key, tgt_key) = (0xA100_0001usize, 0xA100_0002usize);
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_a = mk_shadow_test_entry(va + 0x2000, &tex_small, false, 1);
        e_a.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&e_a.known, va + 0x2000, tex_small.size() as usize) };
        let _ = t.insert(a_key, e_a);
        let mut e_tgt = mk_shadow_test_entry(va, &tex_big, true, 2);
        e_tgt.dead_ended = false;
        e_tgt.cpu_backed = false;
        e_tgt.target = true;
        e_tgt.gpu_writers = vec![Some(GpuWriter { epoch: 42, queue: WriterQueueId { raw: 7, generation: 1 } })];
        let _ = t.insert(tgt_key, e_tgt);
        assert!(t.shadowed.contains_key(&a_key));
    }
    let before = view_at_revive_stats();
    unsafe { revive_on_view_at_hit(a_key, &desc_small) };
    let after = view_at_revive_stats();
    let mut t = TEXTURES.lock().unwrap();
    assert!(t.by_res.contains_key(&a_key), "small A must be active and not ended");
    assert!(t.by_res.contains_key(&tgt_key), "live target must stay active");
    assert!(!t.by_res[&tgt_key].unmapped, "target tiles must never be unmapped");
    assert_eq!(t.by_res[&tgt_key].gpu_writers.len(), 1, "target gpu_writers must stay intact");
    assert!(
        t.active_overlaps(va + 0x1000, va + 0x2000).iter().any(|&(_, r, _)| r == tgt_key),
        "coexisting overlap query must still find larger target"
    );
    let _ = t.remove_with_pending(a_key);
    let _ = t.remove_with_pending(tgt_key);
    update_lengths(&t);
    assert_eq!(after[5], before[5] + 1, "cov_target counter must increment");
}

#[test]
fn small_revive_under_large_sampled_keeps_large_active_and_uploadable() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x33u8; 0x2_0000];
    let va = buf.as_mut_ptr() as usize;
    let desc_small = console_desc(3, 64, 64, 1, 1, 28, 0x105);
    let tex_small = Arc::new(xg::Texture::new(&desc_small).unwrap());
    let tex_big = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
    let (a_key, big_key, placed_a, cov_p) = (0xA200_0001usize, 0xA200_0002usize, 0xA200_0003usize, 0xA200_0004usize);
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_a = mk_shadow_test_entry(va + 0x2000, &tex_small, false, 1);
        e_a.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&e_a.known, va + 0x2000, tex_small.size() as usize) };
        let _ = t.insert(a_key, e_a);
        let mut e_big = mk_shadow_test_entry(va, &tex_big, true, 2);
        e_big.dead_ended = false;
        let _ = t.insert(big_key, e_big);
        assert!(t.shadowed.contains_key(&a_key));
    }
    let before = view_at_revive_stats();
    unsafe { revive_on_view_at_hit(a_key, &desc_small) };
    let after = view_at_revive_stats();
    {
        let t = TEXTURES.lock().unwrap();
        assert!(t.by_res.contains_key(&a_key));
        assert!(t.by_res.contains_key(&big_key));
        assert!(!t.by_res[&big_key].unmapped);
        let mut hits = Vec::new();
        t.touched_by_into(&[va & !0xfff], 0x1000, &mut hits);
        assert!(hits.contains(&big_key), "large sampled B must remain in src_pieces for CPU uploads");
    }
    assert_eq!(after[6], before[6] + 1, "cov_large counter must increment");

    // Placed A hit is refused and counted only.
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_pa = mk_shadow_test_entry(va + 0x1_0000, &tex_small, true, 3);
        e_pa.dead_ended = false;
        let _ = t.insert(placed_a, e_pa);
        let mut e_cov = mk_shadow_test_entry(va + 0x1_1000, &tex_small, true, 4);
        e_cov.dead_ended = false;
        let _ = t.insert(cov_p, e_cov);
        assert!(t.shadowed.contains_key(&placed_a));
    }
    let before_ref = view_at_revive_stats();
    unsafe { revive_on_view_at_hit(placed_a, &desc_small) };
    let after_ref = view_at_revive_stats();
    let mut t = TEXTURES.lock().unwrap();
    assert!(t.shadowed.contains_key(&placed_a), "placed A must not be promoted");
    assert_eq!(after_ref[4], before_ref[4] + 1, "refused_placed_a counter must increment");
    for k in [a_key, big_key, placed_a, cov_p] {
        let _ = t.remove_with_pending(k);
    }
    update_lengths(&t);
}

#[test]
fn small_revive_preserves_gpu_written_unless_cpu_page_changed() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x66u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let desc_small = console_desc(3, 64, 64, 1, 1, 28, 0x105);
    let tex_small = Arc::new(xg::Texture::new(&desc_small).unwrap());
    let size = tex_small.size() as usize;
    let (a_key, b_key) = (0xA300_0001usize, 0xA300_0002usize);

    // Case 1: unchanged -> keeps gpu_written=true and pending=false.
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_a = mk_shadow_test_entry(va, &tex_small, false, 1);
        e_a.dead_ended = false;
        e_a.gpu_written = true;
        unsafe { texture_upload::populate_hashes_for_test(&e_a.known, va, size) };
        let _ = t.insert(a_key, e_a);
        let mut e_b = mk_shadow_test_entry(va + 0x1000, &tex_small, false, 2);
        e_b.dead_ended = false;
        let _ = t.insert(b_key, e_b);
    }
    let b1 = view_at_revive_stats();
    unsafe { revive_on_view_at_hit(a_key, &desc_small) };
    let a1 = view_at_revive_stats();
    {
        let t = TEXTURES.lock().unwrap();
        assert!(t.by_res[&a_key].gpu_written, "unchanged revive must keep gpu_written");
        assert!(!t.by_res[&a_key].pending, "unchanged gpu_written revive must skip upload");
    }
    assert_eq!(a1[8], b1[8] + 1);

    // Case 2: CPU page changed -> clears gpu_written and marks pending.
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut e_b = mk_shadow_test_entry(va + 0x1000, &tex_small, false, 3);
        e_b.dead_ended = false;
        let _ = t.insert(b_key, e_b);
    }
    buf[0] = 0xDD;
    unsafe { revive_on_view_at_hit(a_key, &desc_small) };
    let a2 = view_at_revive_stats();
    let mut t = TEXTURES.lock().unwrap();
    assert!(!t.by_res[&a_key].gpu_written, "changed CPU page must clear gpu_written");
    assert!(t.by_res[&a_key].pending, "changed CPU page must upload");
    assert_eq!(a2[9], a1[9] + 1);
    let (_, _, d1, _, _) = t.remove_with_pending(a_key);
    let (_, _, d2, _, _) = t.remove_with_pending(b_key);
    adjust_pending(d1 + d2);
    update_lengths(&t);
}

#[test]
fn small_end_evidence_all_zero_is_endable_and_gpu_written_is_unknown() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let (old_k, cov_k, gw_k, gw_cov) = (0xE600_0001usize, 0xE600_0002usize, 0xE600_0003usize, 0xE600_0004usize);
    let (old_gen, old_rgen, gw_gen, gw_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut old_e = mk_shadow_test_entry(va, &tex, false, 1);
        old_e.dead_ended = false;
        texture_upload::all_zero(&old_e.known, va, size);
        let _ = t.insert(old_k, old_e);
        let mut cov_e = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        cov_e.dead_ended = false;
        let _ = t.insert(cov_k, cov_e);

        let mut gw_e = mk_shadow_test_entry(va + 0x8000, &tex, false, 3);
        gw_e.dead_ended = false;
        gw_e.gpu_written = true;
        let _ = t.insert(gw_k, gw_e);
        let mut cov2 = mk_shadow_test_entry(va + 0x9000, &tex, false, 4);
        cov2.dead_ended = false;
        let _ = t.insert(gw_cov, cov2);

        let o = &t.shadowed[&old_k];
        let g = &t.shadowed[&gw_k];
        (o.generation, o.revival_gen, g.generation, g.revival_gen)
    };
    let snap = match prepare_small_end_check(old_k, old_gen, Some(old_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready for all-zero"),
    };
    let (ev, _) = unsafe { evaluate_small_end_evidence(&snap) };
    let gw_prep = prepare_small_end_check(gw_k, gw_gen, Some(gw_rgen));
    let gw_chk = check_covered_for_dead_texture(gw_k, gw_gen, Some(gw_rgen), true);

    let mut t = TEXTURES.lock().unwrap();
    for k in [old_k, cov_k, gw_k, gw_cov] {
        let _ = t.remove_with_pending(k);
    }
    update_lengths(&t);
    assert_eq!(ev, SmallEndEvidence::AllZero);
    assert!(matches!(gw_prep, SmallEndPrep::GpuWritten));
    assert_eq!(gw_chk, CoveredCheck::GpuWritten);
}

#[test]
fn compare_known_pages_stops_at_first_unchanged_nonzero_page() {
    // 4 MiB aligned? No, allocate a 4-page (16 KiB) buffer aligned to 4 KiB via page-aligned slice inside Vec.
    let mut backing = vec![0x77u8; 0x6000];
    let raw = backing.as_mut_ptr() as usize;
    let va = (raw + 0xfff) & !0xfff;
    let size = 4 * 0x1000;
    let known: texture_upload::Known = Default::default();
    unsafe { texture_upload::populate_hashes_for_test(&known, va, size) };

    let cmp_early = unsafe { texture_upload::compare_known_pages(&known, va, size, None, true) };
    let cmp_full = unsafe { texture_upload::compare_known_pages(&known, va, size, None, false) };
    assert_eq!(cmp_early.nonzero_same, 1);
    assert_eq!(cmp_early.bytes_hashed, 0x1000, "early exit must stop after first unchanged non-zero page");
    assert_eq!(cmp_full.nonzero_same, 4);
    assert_eq!(cmp_full.bytes_hashed, size as u64);
}

/// Leftover (a) (`rev#4215`): `flush_owed_inits_for_submission` removes overwritten subresources
/// from `OWED_INIT` while still holding `OWED_INIT_FLUSH_LOCK`, BEFORE `publish_submission_effects`.
#[test]
fn flush_owed_inits_clears_overwritten_subresources_under_flush_lock() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let k = 0x51A0_0001usize;
    let va = 0x3300_0000usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x105)).unwrap());
    let generation = {
        let mut t = TEXTURES.lock().unwrap();
        let mut e = mk_shadow_test_entry(va, &tex, false, 1);
        e.dead_ended = false;
        let _ = t.insert(k, e);
        t.by_res[&k].generation
    };
    super::super::super::vram::mark_owed_all(k, 2);
    assert_eq!(super::super::super::vram::owed_subresources(k), vec![0, 1]);
    let writes = [GpuWrite {
        res: k,
        generation,
        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        level_pages_only: false,
        overwrites_whole: true,
    }];
    let out = unsafe { flush_owed_inits_for_submission(std::ptr::null_mut(), &writes, false) };
    assert_eq!(out, super::super::super::sparse::PreparationOutcome::Ready);
    // Immediately upon return (without calling `publish_submission_effects`), overwritten debt
    // must already be cleared under `OWED_INIT_FLUSH_LOCK`.
    assert!(
        !super::super::super::vram::has_owed_init(k),
        "overwritten debt must be cleared under flush lock before publish"
    );
    super::super::super::vram::clear_owed_all(k);
    let mut t = TEXTURES.lock().unwrap();
    let _ = t.remove_with_pending(k);
    update_lengths(&t);
}

/// Leftover (b) (`rev#4215`): when a partial write to mip 1 fails owed-init and sets `gpu_written`,
/// mip 1 is dropped unpaid while mip 0 stays owed and is initialized on the next unrelated submit.
#[test]
fn gpu_owed_init_partial_failure_retries_remaining_subresource_after_gpu_written() {
    const CHILD: &str = "UCL_TEST_OWED_PARTIAL_FAIL_RETRY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_owed_init_partial_failure_retries_remaining_subresource_after_gpu_written",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    struct ResetFail;
    impl Drop for ResetFail {
        fn drop(&mut self) {
            set_force_owed_init_staging_fail_for_test(false);
        }
    }
    let _reset = ResetFail;
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);
        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA b") as usize;
        std::ptr::write_bytes(mem as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);

        let mut raw = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw) >= 0);
        let dst_res = ID3D12Resource::from_raw(raw);
        let dst_key = dst_res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        write_clean_unwatched_bytes(q_raw, dst_key, mem, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem, 0x3C, 0x7E);
        });

        let up_a = make_upload_buf(dev, 256 * 4, 0xAA);
        let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None).unwrap();
        super::super::super::real::adopt(list1.as_raw(), super::super::super::real::Kind::CommandList);
        let dl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_a.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list1.as_raw(), &dl1, 0, 0, 0, &sl1, &bx);
        std::mem::forget((dl1, sl1));
        list1.Close().unwrap();

        set_force_owed_init_staging_fail_for_test(true);
        queue.ExecuteCommandLists(&[Some(list1.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());
        set_force_owed_init_staging_fail_for_test(false);

        assert!(TEXTURES.lock().unwrap().by_res[&dst_key].gpu_written, "dst must be marked gpu_written after submit 1");
        assert_eq!(super::super::super::vram::owed_subresources(dst_key), vec![0], "mip 1 dropped unpaid; mip 0 must stay owed");

        // Unrelated empty submit must retry residual owed mip 0 even though gpu_written is set.
        let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).unwrap();
        super::super::super::real::adopt(list2.as_raw(), super::super::super::real::Kind::CommandList);
        list2.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list2.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        assert!(!super::super::super::vram::has_owed_init(dst_key), "residual mip 0 debt must be cleared after retry");
        let real = super::super::super::vram::materialized_resource(dst_key).unwrap();
        let (m0, _, _) = read_subresource_rgba(dev, &queue, &real, 0);
        let (m1, _, _) = read_subresource_rgba(dev, &queue, &real, 1);
        assert!(m0.iter().all(|&b| b == 0x3C), "mip 0 must be initialized to 0x3C after retry");
        assert_eq!(m1.iter().filter(|&&b| b == 0xAA).count(), 64, "mip 1 GPU box (0xAA) must survive");

        drop(real);
        drop(up_a);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem);
    }
}

/// Leftover (c) (`rev#4215`): a deferred texture recorded for write on list 1 (not yet submitted)
/// is initialized before an unrelated list 2 submits, preventing recycled tiles from being sampled.
#[test]
fn gpu_owed_init_sampled_before_first_write_flushes_on_unrelated_submit() {
    const CHILD: &str = "UCL_TEST_OWED_SAMPLE_BEFORE_WRITE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_owed_init_sampled_before_first_write_flushes_on_unrelated_submit",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);
        let mem_poison = poison_and_flush_pool(dev, &queue, uma, &d_tex, alloc_bytes);
        let mem = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA c") as usize;
        std::ptr::write_bytes(mem as *mut u8, 0, alloc_bytes);
        uma.free(mem_poison);

        let mut raw = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw) >= 0);
        let dst_res = ID3D12Resource::from_raw(raw);
        let dst_key = dst_res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        write_clean_unwatched_bytes(q_raw, dst_key, mem, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem, 0x3C, 0x7E);
        });

        // List 1 records a partial GPU write (materializing with OWED_INIT) without submitting.
        let up_a = make_upload_buf(dev, 256 * 4, 0xAA);
        let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None).unwrap();
        super::super::super::real::adopt(list1.as_raw(), super::super::super::real::Kind::CommandList);
        let dl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_a.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list1.as_raw(), &dl1, 0, 0, 0, &sl1, &bx);
        std::mem::forget((dl1, sl1));
        list1.Close().unwrap();
        assert!(super::super::super::vram::has_owed_init(dst_key));

        // Unrelated list 2 submits before list 1.
        let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).unwrap();
        super::super::super::real::adopt(list2.as_raw(), super::super::super::real::Kind::CommandList);
        list2.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list2.cast().unwrap())]);
        own_work(|| texture::wait(dev, &queue).unwrap());

        assert!(!super::super::super::vram::has_owed_init(dst_key));
        let real = super::super::super::vram::materialized_resource(dst_key).unwrap();
        let (m0, _, _) = read_subresource_rgba(dev, &queue, &real, 0);
        let (m1, _, _) = read_subresource_rgba(dev, &queue, &real, 1);
        assert!(m0.iter().all(|&b| b == 0x3C), "mip 0 must hold title's 0x3C before list 1 submits");
        assert!(m1.iter().all(|&b| b == 0x7E), "mip 1 must hold title's 0x7E before list 1 submits");

        drop(real);
        drop(list1);
        drop(up_a);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem);
    }
}

/// Items 1-2 (`rev#4230`): log-only `small->committed` gauge splits all 5 buckets + `uncov`,
/// classifies age since last `view_at` hit (`<20s`, `20-120s`, `>120s`), counts refresh uploads
/// since last hit (`0`, `1`, `2+`, `tot_up`), and resets uploads-since-hit on a new `view_at` hit.
#[test]
fn small_committed_gauge_splits_buckets_ages_and_refresh_uploads_since_hit() {
    let mut t = Table::new();
    let tex_small = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x105)).unwrap());
    let tex_large = Arc::new(xg::Texture::new(&console_desc(3, 512, 512, 1, 1, 28, 0x105)).unwrap());
    let mb = 1u64 << 20;
    let now_ms = 200_000u64;

    let k_never = 0x7100_0001usize;
    let k_uncov = 0x7100_0002usize;
    let k_uncov_cov = 0x7100_0003usize;
    let k_alone = 0x7100_0004usize;
    let k_alone_cov = 0x7100_0005usize;
    let k_large_a = 0x7100_0006usize;
    let k_large_cov = 0x7100_0007usize;
    let k_same_a = 0x7100_0008usize;
    let k_same_cov = 0x7100_0009usize;
    let k_held = 0x7100_000ausize;
    let k_held_cov = 0x7100_000busize;
    let k_large_a2 = 0x7100_000cusize;
    let k_large_cov2 = 0x7100_000dusize;
    let k_large_a3 = 0x7100_000eusize;
    let k_large_cov3 = 0x7100_000fusize;

    let mk = |va: usize, tex: &Arc<xg::Texture>, placed: bool, gen: u64| {
        let mut e = mk_shadow_test_entry(va, tex, placed, gen);
        e.dead_ended = false;
        e
    };

    // (a) never covered
    let _ = t.insert(k_never, mk(0x4000_0000, &tex_small, false, 1));

    // uncov (covered then coverer removed)
    let _ = t.insert(k_uncov, mk(0x4100_0000, &tex_small, false, 2));
    let _ = t.insert(k_uncov_cov, mk(0x4100_1000, &tex_small, false, 3));
    let _ = t.remove_with_pending(k_uncov_cov);
    assert!(t.by_res.contains_key(&k_uncov));

    // (b) active after revive, alone (<20s)
    let _ = t.insert(k_alone, mk(0x4200_0000, &tex_small, false, 4));
    let _ = t.insert(k_alone_cov, mk(0x4200_1000, &tex_small, false, 5));
    assert!(matches!(t.promote_shadowed_to_active(k_alone, std::time::Instant::now()), PromoteOutcome::Promoted(_)));
    t.by_res[&k_alone].revive_track.as_ref().unwrap().last_hit_ms.store(now_ms - 5_000, Ordering::Release);

    // (c1) active beside large placed coverer, >120s, 0 uploads
    let _ = t.insert(k_large_a, mk(0x4300_0000, &tex_small, false, 6));
    let _ = t.insert(k_large_cov, mk(0x4300_0000, &tex_large, true, 7));
    assert!(matches!(t.promote_shadowed_to_active(k_large_a, std::time::Instant::now()), PromoteOutcome::Promoted(_)));
    t.by_res[&k_large_a].revive_track.as_ref().unwrap().last_hit_ms.store(now_ms - 130_000, Ordering::Release);

    // (c2) active beside large placed coverer, >120s, 1 upload
    let _ = t.insert(k_large_a2, mk(0x4310_0000, &tex_small, false, 8));
    let _ = t.insert(k_large_cov2, mk(0x4310_0000, &tex_large, true, 9));
    assert!(matches!(t.promote_shadowed_to_active(k_large_a2, std::time::Instant::now()), PromoteOutcome::Promoted(_)));
    let tr2 = t.by_res[&k_large_a2].revive_track.as_ref().unwrap();
    tr2.last_hit_ms.store(now_ms - 150_000, Ordering::Release);
    tr2.note_refresh_upload();

    // (c3) active beside target coverer, >120s, 3 uploads (counted in 2+), and reset test later
    let _ = t.insert(k_large_a3, mk(0x4320_0000, &tex_small, false, 10));
    let mut tgt = mk(0x4320_1000, &tex_small, false, 11);
    tgt.target = true;
    let _ = t.insert(k_large_cov3, tgt);
    assert!(matches!(t.promote_shadowed_to_active(k_large_a3, std::time::Instant::now()), PromoteOutcome::Promoted(_)));
    let tr3 = t.by_res[&k_large_a3].revive_track.as_ref().unwrap();
    tr3.last_hit_ms.store(now_ms - 160_000, Ordering::Release);
    tr3.note_refresh_upload();
    tr3.note_refresh_upload();
    tr3.note_refresh_upload();

    // (d) active beside exact same-range non-placed coverer, 20-120s bucket
    let k_same_tmp = 0x7100_0010usize;
    let _ = t.insert(k_same_a, mk(0x4400_0000, &tex_small, false, 12));
    let _ = t.insert(k_same_tmp, mk(0x4400_1000, &tex_small, false, 16));
    let _ = t.insert(k_same_cov, mk(0x4400_0000, &tex_small, false, 13));
    assert!(matches!(t.promote_shadowed_to_active(k_same_a, std::time::Instant::now()), PromoteOutcome::Promoted(_)));
    t.by_res[&k_same_a].revive_track.as_ref().unwrap().last_hit_ms.store(now_ms - 60_000, Ordering::Release);

    // (e) covered and held back
    let _ = t.insert(k_held, mk(0x4500_0000, &tex_small, false, 14));
    let _ = t.insert(k_held_cov, mk(0x4500_1000, &tex_small, false, 15));

    let entries = vec![
        (k_never, 1 * mb),
        (k_uncov, 2 * mb),
        (k_alone, 3 * mb),
        (k_large_a, 4 * mb),
        (k_large_a2, 5 * mb),
        (k_large_a3, 6 * mb),
        (k_same_a, 7 * mb),
        (k_held, 8 * mb),
    ];
    let g = t.small_committed_gauge_snapshot(&entries, now_ms);
    assert_eq!(g.total, GaugeBucket { count: 8, bytes: 36 * mb });
    assert_eq!(g.never_cov, GaugeBucket { count: 1, bytes: 1 * mb });
    assert_eq!(g.uncov, GaugeBucket { count: 1, bytes: 2 * mb });
    assert_eq!(g.rev_alone.total, GaugeBucket { count: 1, bytes: 3 * mb });
    assert_eq!(g.rev_alone.ages[0], GaugeBucket { count: 1, bytes: 3 * mb });
    assert_eq!(g.rev_large_tgt.total, GaugeBucket { count: 3, bytes: 15 * mb });
    assert_eq!(g.rev_large_tgt.ages[2], GaugeBucket { count: 3, bytes: 15 * mb });
    assert_eq!(g.rev_large_tgt_old_up.up0, GaugeBucket { count: 1, bytes: 4 * mb });
    assert_eq!(g.rev_large_tgt_old_up.up1, GaugeBucket { count: 1, bytes: 5 * mb });
    assert_eq!(g.rev_large_tgt_old_up.up2p, GaugeBucket { count: 1, bytes: 6 * mb });
    assert_eq!(g.rev_large_tgt_old_up.tot_up, 4);
    assert_eq!(g.rev_same_rng.total, GaugeBucket { count: 1, bytes: 7 * mb });
    assert_eq!(g.rev_same_rng.ages[1], GaugeBucket { count: 1, bytes: 7 * mb });
    assert_eq!(g.cov_held, GaugeBucket { count: 1, bytes: 8 * mb });

    // A new view_at hit resets uploads_since_last_hit to 0 and moves age to <20s.
    t.by_res[&k_large_a3].revive_track.as_ref().unwrap().note_hit(now_ms - 1_000);
    let g2 = t.small_committed_gauge_snapshot(&[(k_large_a3, 6 * mb)], now_ms);
    assert_eq!(g2.rev_large_tgt.ages[0], GaugeBucket { count: 1, bytes: 6 * mb });
    assert_eq!(g2.rev_large_tgt_old_up.tot_up, 0);

    // Formatting sanity check.
    let line = g.format_line();
    assert!(line.contains("small->committed materialized gauge (total 8/36M):"));
    assert!(line.contains("[>120s_up: 0=1/4M 1=1/5M 2+=1/6M tot_up=4]"));

    // Unregister cleans up Bloom/map.
    for k in [k_never, k_uncov, k_alone, k_large_a, k_large_cov, k_large_a2, k_large_cov2, k_large_a3, k_large_cov3, k_same_a, k_same_tmp, k_same_cov, k_held, k_held_cov] {
        let _ = t.remove_with_pending(k);
    }
    assert!(!maybe_revived_fast(k_alone));
}

/// `rev#4232` item 3: a residual owed-init debt that fails for memory backs off after 1 attempt
/// across 3 unrelated submissions (all returning `Ready`), while a submission writing that texture
/// still returns `NoMemory`.
#[test]
fn gpu_owed_init_residual_memory_failure_backs_off_while_written_returns_no_memory() {
    const CHILD: &str = "UCL_TEST_OWED_RESIDUAL_BACKOFF_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::title_textures::tests::deferred::gpu_owed_init_residual_memory_failure_backs_off_while_written_returns_no_memory",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_VRAM_DEFERRED_LAZY", "1")
            .env("UCL_VRAM_SAMPLED_PAGES_MIN_KB", "64")
            .env("UCL_TEXTURE_LEVEL_PAGES", "1")
            .env("UCL_SMALL_TEXTURES", "1")
            .env("UCL_DEFER_SMALL_TEX", "0")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .env("UCL_UMA_CHECK", "0")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(super::super::super::backend(), super::super::super::Backend::Real);
    struct ResetState;
    impl Drop for ResetState {
        fn drop(&mut self) {
            set_force_owed_init_staging_fail_for_test(false);
            reset_owed_residual_backoff_for_test();
        }
    }
    reset_owed_residual_backoff_for_test();
    let _reset = ResetState;
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).expect("real device");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_raw = queue.as_raw();
        super::super::super::real::adopt(q_raw, super::super::super::real::Kind::CommandQueue);
        super::super::super::list_x::on_queue_create(q_raw as usize, dev.as_raw() as usize, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let _q_uploads = DirectQueueUploads::new(&queue);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let uma = crate::gpu::uma::get().expect("unified memory");
        let d_tex = console_desc(3, 256, 256, 1, 2, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 0x105);
        let tex = xg::Texture::new(&d_tex).unwrap();
        let alloc_bytes = (tex.size() as usize).next_multiple_of(0x1_0000);
        let mem = uma.alloc(alloc_bytes, 0x1_0000).expect("UMA residual") as usize;
        std::ptr::write_bytes(mem as *mut u8, 0, alloc_bytes);

        let mut raw = std::ptr::null_mut();
        assert!(super::super::super::device_x::create_placed_resource_x(dev.as_raw(), mem as u64, d_tex.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut raw) >= 0);
        let dst_res = ID3D12Resource::from_raw(raw);
        let dst_key = dst_res.as_raw() as usize;
        let _ = refresh_for_with_writes(q_raw, &[], &[], &[]);
        write_clean_unwatched_bytes(q_raw, dst_key, mem, alloc_bytes, || {
            tile_2mip_rgba(&tex, mem, 0x3C, 0x7E);
        });

        // Materialize with OWED_INIT debt via unsubmitted partial write.
        let up_a = make_upload_buf(dev, 256 * 4, 0xAA);
        let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None).unwrap();
        super::super::super::real::adopt(list1.as_raw(), super::super::super::real::Kind::CommandList);
        let dl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(dst_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 1 },
        };
        let sl1 = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(up_a.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: 4, Height: 4, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 4, back: 1 };
        super::super::super::list_x::copy_texture_region_x(list1.as_raw(), &dl1, 0, 0, 0, &sl1, &bx);
        std::mem::forget((dl1, sl1));
        list1.Close().unwrap();
        assert!(super::super::super::vram::has_owed_init(dst_key));

        let (_, res_fail_before, res_put_off_before) = super::super::super::vram::owed_residual_stats_for_test();
        set_force_owed_init_staging_fail_for_test(true);

        // 3 submissions that do NOT write dst_key: all return Ready; 1 attempt total, 2 put-offs.
        for i in 0..3 {
            let out = flush_owed_inits_for_submission(q_raw, &[], true);
            assert_eq!(out, super::super::super::sparse::PreparationOutcome::Ready, "residual failure must not hold submit #{i}");
        }
        let (_, res_fail_after, res_put_off_after) = super::super::super::vram::owed_residual_stats_for_test();
        assert_eq!(res_fail_after, res_fail_before + 1, "expected exactly 1 residual attempt across 3 submits");
        assert_eq!(res_put_off_after, res_put_off_before + 2, "expected 2 residual put-offs during backoff");

        // A submission that DOES write dst_key still tries immediately and returns NoMemory.
        let generation = TEXTURES.lock().unwrap().by_res[&dst_key].generation;
        let wr = [GpuWrite {
            res: dst_key,
            generation,
            subresource: 1,
            level_pages_only: false,
            overwrites_whole: false,
        }];
        let out_wr = flush_owed_inits_for_submission(q_raw, &wr, true);
        assert_eq!(out_wr, super::super::super::sparse::PreparationOutcome::NoMemory, "written texture memory failure must still return NoMemory");

        set_force_owed_init_staging_fail_for_test(false);
        super::super::super::vram::clear_owed_all(dst_key);
        drop(list1);
        drop(up_a);
        drop(dst_res);
        super::super::super::list_x::on_queue_release(q_raw as usize);
        uma.free(mem);
    }
}

#[test]
fn nolc_classifies_twin_shadowed_only_nothing_and_shadowed_writers() {
    let _test_guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _lock = SHADOWED_REVIVED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _small_on = crate::hle::d3d12x::small_tex::enable_defer_for_test();
    let mut buf = vec![0x42u8; 0x1_0000];
    let va = buf.as_mut_ptr() as usize;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let tex_big = Arc::new(xg::Texture::new(&console_desc(3, 128, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    assert_eq!(size, 0x4000, "4x 4 KiB pages");

    let (a1, b1, c1) = (0xE900_0001usize, 0xE900_0002usize, 0xE900_0003usize);
    let (a2, c2, d2) = (0xE900_0011usize, 0xE900_0012usize, 0xE900_0013usize);
    let (a3, b3, c3, d3) = (0xE900_0021usize, 0xE900_0022usize, 0xE900_0023usize, 0xE900_0024usize);
    let (s_old, s_cov) = (0xE900_0031usize, 0xE900_0032usize);
    let all_keys = [a1, b1, c1, a2, c2, d2, a3, b3, c3, d3, s_old, s_cov];

    struct CleanupGuard([usize; 12]);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            let mut t = TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            for k in self.0 {
                let _ = t.remove_with_pending(k);
            }
            update_lengths(&t);
        }
    }
    let _cleanup = CleanupGuard(all_keys);

    // 1. Twin (SameRangeLive): A and B share [va, va+0x4000), C covers both, C is removed -> B active, A twin nolc.
    let (a1_gen, a1_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut ea = mk_shadow_test_entry(va, &tex, false, 1);
        ea.dead_ended = false;
        let _ = t.insert(a1, ea);
        let mut eb = mk_shadow_test_entry(va, &tex, false, 2);
        eb.dead_ended = false;
        let _ = t.insert(b1, eb);
        let mut ec = mk_shadow_test_entry(va, &tex_big, false, 3);
        ec.dead_ended = false;
        let _ = t.insert(c1, ec);
        let _ = t.remove_with_pending(c1);
        assert!(t.by_res.contains_key(&b1), "twin B must become active when C is removed");
        let o = &t.shadowed[&a1];
        (o.generation, o.revival_gen)
    };
    assert!(matches!(
        prepare_small_end_check(a1, a1_gen, Some(a1_rgen)),
        SmallEndPrep::NoLiveCover(SmallNolcDiag {
            kind: SmallNolcKind::SameRangeLive,
            in_shadowed_writers: false,
        })
    ));
    assert_eq!(
        check_covered_for_dead_texture(a1, a1_gen, Some(a1_rgen), true),
        CoveredCheck::NoLiveCover
    );

    // 2. Chain -> NothingOverlaps + shadowed_writers bit.
    let va2 = 0xE910_0000usize;
    let (a2_gen, a2_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let _ = t.insert(a2, mk_shadow_test_entry(va2, &tex, false, 1));
        let _ = t.insert(c2, mk_shadow_test_entry(va2 + 0x1000, &tex, false, 2));
        let _ = t.insert(d2, mk_shadow_test_entry(va2 + 0x4000, &tex, false, 3));
        let _ = t.remove_with_pending(c2);
        let o = &t.shadowed[&a2];
        (o.generation, o.revival_gen)
    };
    assert!(matches!(
        prepare_small_end_check(a2, a2_gen, Some(a2_rgen)),
        SmallEndPrep::NoLiveCover(SmallNolcDiag {
            kind: SmallNolcKind::NothingOverlaps,
            in_shadowed_writers: false,
        })
    ));
    {
        let mut t = TEXTURES.lock().unwrap();
        t.note_shadowed_write_dropped(a2);
    }
    assert!(matches!(
        prepare_small_end_check(a2, a2_gen, Some(a2_rgen)),
        SmallEndPrep::NoLiveCover(SmallNolcDiag {
            kind: SmallNolcKind::NothingOverlaps,
            in_shadowed_writers: true,
        })
    ));

    // 3. Chain -> ShadowedOnly: B3 shadows A3, C3 shadows B3 (overlapping A3), D3 shadows C3 (disjoint from A3/B3).
    let va3 = 0xE920_0000usize;
    let (a3_gen, a3_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let _ = t.insert(a3, mk_shadow_test_entry(va3, &tex, false, 1));
        let _ = t.insert(b3, mk_shadow_test_entry(va3 + 0x2000, &tex, false, 2));
        let _ = t.insert(c3, mk_shadow_test_entry(va3 + 0x3000, &tex, false, 3));
        let _ = t.insert(d3, mk_shadow_test_entry(va3 + 0x6000, &tex, false, 4));
        let _ = t.remove_with_pending(c3);
        assert!(t.shadowed.contains_key(&b3), "B3 must remain shadowed");
        let o = &t.shadowed[&a3];
        (o.generation, o.revival_gen)
    };
    assert!(matches!(
        prepare_small_end_check(a3, a3_gen, Some(a3_rgen)),
        SmallEndPrep::NoLiveCover(SmallNolcDiag {
            kind: SmallNolcKind::ShadowedOnly,
            in_shadowed_writers: false,
        })
    ));

    // 4. Early stop (`full_part_scan = false`) returns `part_share = None`, while diagnostic full scan returns `Mid25To75`.
    let (s_gen, s_rgen) = {
        let mut t = TEXTURES.lock().unwrap();
        let mut eo = mk_shadow_test_entry(va, &tex, false, 1);
        eo.dead_ended = false;
        unsafe { texture_upload::populate_hashes_for_test(&eo.known, va, size) };
        let _ = t.insert(s_old, eo);
        let mut ec = mk_shadow_test_entry(va + 0x1000, &tex, false, 2);
        ec.dead_ended = false;
        let _ = t.insert(s_cov, ec);
        let o = &t.shadowed[&s_old];
        (o.generation, o.revival_gen)
    };
    buf[0..0x1000].fill(0xAA);
    let snap = match prepare_small_end_check(s_old, s_gen, Some(s_rgen)) {
        SmallEndPrep::Ready(s) => s,
        _ => panic!("expected Ready(snap)"),
    };
    let (ev_fast, share_fast, _) = unsafe { evaluate_small_end_evidence_detailed(&snap, false) };
    assert_eq!(ev_fast, SmallEndEvidence::Partly);
    assert_eq!(share_fast, None);
    let (ev_full, share_full, _) = unsafe { evaluate_small_end_evidence_detailed(&snap, true) };
    assert_eq!(ev_full, SmallEndEvidence::Partly);
    assert_eq!(share_full, Some(SmallPartShare::Mid25To75));
}
