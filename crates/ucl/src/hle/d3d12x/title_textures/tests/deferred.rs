use super::*;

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
