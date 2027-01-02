use super::*;

/// Real GPU, `vram::level_pages` (`UCL_TEXTURE_LEVEL_PAGES=1`): a sampled texture placed on the
/// shared pages gets the pages of a level when an upload has texels for it. Its memory has
/// every level but the largest at first, as a title streams a texture: no page before the
/// first upload, then pages for those levels only and their texels right, zeros where there
/// are none. With memory under the largest level too, a texture placed there again (as a
/// title does) takes that level's pages - the others are shared - and holds all of it. A
/// texture the GPU writes gets the pages of all its levels. When the title takes the memory
/// from under the largest level again, that level gives its pages back at the next upload
/// (the other texture on them keeps them), and gets them again with its texels. A small level
/// that shares its pages with levels that keep texels clears with the next upload.
#[test]
fn a_placed_texture_gets_the_pages_of_a_level_with_its_texels() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const NAME: &str = "a_placed_texture_gets_the_pages_of_a_level_with_its_texels";
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Some(adapter) = crate::gpu::adapter::for_test(&factory) else { return println!("SKIPPED {NAME}: no adapter") };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || (d.VendorId, d.DeviceId) == (0x1414, 0x8c)) {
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
        // 1024x1024 RGBA8, 11 levels, 64 KiB blocks: 5.4 MiB on the console
        let d = console_desc(3, 1024, 1024, 1, 11, 28, 0x109);
        let place_tex = |va: usize| -> ID3D12Resource {
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
            ID3D12Resource::from_raw(p)
        };
        let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
            let rd = r.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            let buffer = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            own_work(|| {
                super::super::super::vram::before_execute(&queue);
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&dev, &queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
            }
            rb.Unmap(0, None);
            out
        };
        let tex = xg::Texture::new(&d).unwrap();
        let surface = tex.texels().unwrap();
        let (size, chain) = (tex.size() as usize, &surface.chain);
        // the whole texture as the title will have it (no byte of a level zero), and what its
        // levels then hold
        let mut whole = vec![0u8; size];
        for (m, l) in chain.levels.iter().enumerate() {
            let pat: Vec<u8> = (0..l.width * l.height * surface.bpe as usize).map(|k| 1 + ((m * 7 + k * 13) % 251) as u8).collect();
            chain.tile_level(&mut whole[..chain.slice_bytes], m, 0, &pat);
        }
        let want = subresources(whole.as_ptr() as usize, &tex);
        assert_eq!(want.len(), 11);
        // its place in the title's memory: everything below mip 0 is there (the levels follow
        // each other from the smallest to mip 0, `tiling::Chain`)
        let at = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(at, 0);
        let dev_key = dev.as_raw() as usize;
        struct LevelPagesCleanup {
            dev_key: usize,
            at: usize,
            prev_level_pages: bool,
        }
        impl Drop for LevelPagesCleanup {
            fn drop(&mut self) {
                REPORTED_FOR_TEST.store(0, Ordering::SeqCst);
                super::super::super::vram::LEVEL_PAGES_FOR_TEST.store(self.prev_level_pages, Ordering::SeqCst);
                super::super::super::vram::sweep_idle_pages_for_test(self.dev_key);
                unsafe {
                    VirtualFree(self.at as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let prev_level_pages = super::super::super::vram::LEVEL_PAGES_FOR_TEST.swap(true, Ordering::SeqCst);
        let _cleanup = LevelPagesCleanup { dev_key, at, prev_level_pages };
        let top = chain.levels[0].offset;
        assert!(top > 0 && top % 0x1000 == 0 && top < size, "mip 0 is the last part of the slice: from {top:#x} of {size:#x}");
        assert!(!VirtualAlloc(at as *const c_void, top, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::copy_nonoverlapping(whole.as_ptr(), at as *mut u8, top);

        super::super::super::vram::sweep_idle_pages_for_test(dev_key);
        let unique_pages = |resources: &[usize]| {
            super::super::super::vram::unique_mapped_tiles_for(dev_key, resources) << 16
        };
        let small = place_tex(at);
        let small_key = small.as_raw() as usize;
        if !super::super::super::vram::has_lazy_levels(small_key) {
            // (not reserved, or a tiling that does not add up: it has its pages as before)
            drop(small);
            return println!("SKIPPED {NAME}: this adapter's texture was not placed with lazy levels");
        }
        assert_eq!(unique_pages(&[small_key]), 0, "no pages before the first upload");
        // the tiles of mip 0 and of all of it, as this driver lays them out
        let (mut all, mut n, mut mip0) = (0u32, 1u32, D3D12_SUBRESOURCE_TILING::default());
        dev.GetResourceTiling(&small, Some(&mut all), None, None, Some(&mut n), 0, &mut mip0);
        let top_tiles = mip0.WidthInTiles * mip0.HeightInTiles as u32 * mip0.DepthInTiles as u32;
        assert!(n == 1 && top_tiles > 0 && top_tiles < all, "mip 0 has tiles of its own: {top_tiles} of {all}");
        REPORTED_FOR_TEST.store(at, Ordering::Relaxed);
        refresh(queue.as_raw());
        assert_eq!(
            unique_pages(&[small_key]),
            ((all - top_tiles) as usize) << 16,
            "pages for the levels with texels, none for mip 0",
        );
        for sub in 1..11u32 {
            assert!(read_sub(&small, sub) == want[sub as usize].data, "level {sub} after the first upload");
        }
        assert!(read_sub(&small, 0).iter().all(|&b| b == 0), "a level without pages reads as zeros");
        assert!(super::super::super::vram::has_unmapped_levels(small.as_raw() as usize));
        // The title writes the bytes (from, length) of the texture: what goes up then, in bytes.
        let write_to = |small: &ID3D12Resource, from: usize, len: usize, f: &dyn Fn(&mut [u8])| -> u64 {
            f(std::slice::from_raw_parts_mut((at + from) as *mut u8, len));
            let due = {
                let t = TEXTURES.lock().unwrap();
                let e = &t.by_res[&(small.as_raw() as usize)];
                assert!(!e.pending);
                Due {
                    res: small.clone(),
                    device: e.device,
                    src: e.src,
                    tex: Arc::clone(&e.tex),
                    states: e.states.clone(),
                    known: Arc::clone(&e.known),
                    whole: false,
                    again: texture_upload::Change::None,
                    target: e.target,
                    pages: None,
                    generation: e.generation,
                    fallback_upload_diag: None,
                }
            };
            let dirty: Vec<usize> = ((at + from) / 0x1000 * 0x1000..at + from + len).step_by(0x1000).collect();
            let before = SENT_BYTES.with(|n| n.get());
            upload_all(vec![due], &dirty, 0x1000, Some(&queue));
            SENT_BYTES.with(|n| n.get()) - before
        };
        let write = |from: usize, len: usize, f: &dyn Fn(&mut [u8])| write_to(&small, from, len, f);
        let known = |r: &ID3D12Resource| Arc::clone(&TEXTURES.lock().unwrap().by_res[&(r.as_raw() as usize)].known);
        assert!(texture_upload::held_zeros(&known(&small), at, size, (top, size)), "mip 0 is known as zeros, and not read again");
        // (as the title calls it)
        let decommit = |of: &std::ops::Range<usize>| assert_ne!(crate::hle::kernelx::VirtualFree((at + of.start) as *mut c_void, of.len(), MEM_DECOMMIT), 0);
        let commit = |of: &std::ops::Range<usize>| assert!(!VirtualAlloc((at + of.start) as *const c_void, of.len(), MEM_COMMIT, PAGE_READWRITE).is_null());
        // a write to one level sends the blocks written, with mip 0 still without memory
        let l1 = chain.level_bytes(1);
        let page = l1.start + 0x3000;
        let sent = write(page, 16, &|b| b.fill(0xEE));
        assert!((1..=0x2_0000).contains(&sent), "a page of level 1: {sent} bytes went up");
        assert!(read_sub(&small, 1) == subresources(at, &tex)[1].data && read_sub(&small, 1) != want[1].data, "level 1 as written");
        assert_eq!(write(page, 16, &|b| b.fill(0xEE)), 0, "the same bytes again");
        let sent = write(page, 16, &|b| b.copy_from_slice(&whole[page..page + 16]));
        assert!((1..=0x2_0000).contains(&sent) && read_sub(&small, 1) == want[1].data, "and as it was: {sent} bytes");
        // The title takes the memory from under level 1: found at a write to level 2, and level
        // 1 gives its pages back. The same texels written there again are new to it.
        let l2 = chain.level_bytes(2);
        decommit(&l1);
        write(l2.start, 16, &|b| b.fill(0xEE));
        assert_eq!(super::super::super::vram::mapped_level_mask(small.as_raw() as usize).unwrap() & 7, 4, "level 1 gave its pages back");
        assert!(read_sub(&small, 1).iter().all(|&b| b == 0), "and reads as zeros");
        commit(&l1);
        let sent = write(l1.start, l1.len(), &|b| b.copy_from_slice(&whole[l1.clone()]));
        assert!(read_sub(&small, 1) == want[1].data, "level 1 has the same texels again");
        assert!(sent < l1.len() as u64 + 0x2_0000, "and went up alone: {sent} bytes for {} of it", l1.len());
        // Once more, and only its first block is written: the rest of it is zeros, not the texels
        // its pages had before.
        decommit(&l1);
        write(l2.start, 16, &|b| b.copy_from_slice(&whole[l2.start..l2.start + 16]));
        assert_eq!(super::super::super::vram::mapped_level_mask(small.as_raw() as usize).unwrap() & 7, 4, "level 1 gave its pages back again");
        commit(&l1);
        write(l1.start, 0x1_0000, &|b| b.copy_from_slice(&whole[l1.start..l1.start + 0x1_0000]));
        let now = &subresources(at, &tex)[1].data;
        assert!(*now != want[1].data && read_sub(&small, 1) == *now, "a block of texels, and zeros");
        write(l1.start, l1.len(), &|b| b.copy_from_slice(&whole[l1.clone()]));
        // The memory of level 1 goes and comes back with no look in between: a page with the texels
        // it had is written, and the rest of the level is zeros.
        decommit(&l1);
        commit(&l1);
        write(l1.start, 0x1000, &|b| b.copy_from_slice(&whole[l1.start..l1.start + 0x1000]));
        let now = &subresources(at, &tex)[1].data;
        assert!(*now != want[1].data && read_sub(&small, 1) == *now, "a page of texels, and zeros");
        write(l1.start, l1.len(), &|b| b.copy_from_slice(&whole[l1.clone()]));
        let unseen = |of: std::ops::Range<usize>| std::ptr::copy_nonoverlapping(whole.as_ptr().add(of.start), (at + of.start) as *mut u8, of.len());
        // Level 1 is known as zeros while every write is seen. Then its memory stops being watched,
        // and it gets texels nobody saw written: a write to level 2 finds them.
        decommit(&l1);
        write(l2.start, 16, &|b| b.fill(0xEE));
        assert!(texture_upload::held_zeros(&known(&small), at, size, (l1.start, l1.end)), "level 1 is known as zeros");
        commit(&l1);
        unseen(l1.clone());
        REPORTED_FOR_TEST.store(0, Ordering::Relaxed);
        write(l2.start, 16, &|b| b.copy_from_slice(&whole[l2.start..l2.start + 16]));
        assert!(read_sub(&small, 1) == want[1].data, "level 1 has the texels nobody saw written");
        // The same where an upload before is not done when level 1 is found to be zeros: it keeps
        // its pages until then. Its texels come after that upload is done, or before.
        for done in [true, false] {
            REPORTED_FOR_TEST.store(at, Ordering::Relaxed);
            write(l2.start, 16, &|b| b.fill(0x55));
            let before = super::super::super::vram::pin_upload(small_key);
            decommit(&l1);
            write(l2.start, 16, &|b| b.fill(0xEE));
            assert_eq!(super::super::super::vram::mapped_level_mask(small_key).unwrap() & 7, 6, "level 1 keeps its pages for now");
            assert!(texture_upload::held_zeros(&known(&small), at, size, (l1.start, l1.end)), "level 1 is known as zeros");
            assert!(read_sub(&small, 1).iter().all(|&b| b == 0), "and its pages hold zeros");
            commit(&l1);
            unseen(l1.clone());
            REPORTED_FOR_TEST.store(0, Ordering::Relaxed);
            let before = (!done).then_some(before);
            write(l2.start, 16, &|b| b.copy_from_slice(&whole[l2.start..l2.start + 16]));
            assert!(read_sub(&small, 1) == want[1].data, "level 1 has its texels again, the upload before done: {done}");
            drop(before);
        }
        // Where a write may go unseen, a level found to be zeros is looked at again, and all of the
        // texture goes up, also what nobody saw written to a level with pages.
        decommit(&l1);
        write(l2.start, 16, &|b| b.fill(0xEE));
        assert!(read_sub(&small, 1).iter().all(|&b| b == 0));
        commit(&l1);
        unseen(l1.clone());
        unseen(l2.clone());
        let l3 = chain.level_bytes(3);
        write(l3.start, 16, &|b| b.fill(0xEE));
        write(l3.start, 16, &|b| b.copy_from_slice(&whole[l3.start..l3.start + 16]));
        for sub in 1..11u32 {
            assert!(read_sub(&small, sub) == want[sub as usize].data, "level {sub} after the writes");
        }
        // the title maps memory under mip 0 and fills it
        assert!(!VirtualAlloc((at + top) as *const c_void, size - top, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::copy_nonoverlapping(whole.as_ptr().add(top), (at + top) as *mut u8, size - top);
        let full = place_tex(at);
        let full_key = full.as_raw() as usize;
        refresh(queue.as_raw());
        assert_eq!(
            super::super::super::vram::mapped_level_tiles(full_key),
            Some(all as u64),
            "full has pages for every level",
        );
        assert_eq!(
            unique_pages(&[small_key, full_key]),
            (all as usize) << 16,
            "mip 0's pages come with its texels; the other levels' are shared",
        );
        assert!(!super::super::super::vram::has_unmapped_levels(full_key));
        for sub in 0..11u32 {
            assert!(read_sub(&full, sub) == want[sub as usize].data, "level {sub} once all of it is there");
        }
        // With pages under all its levels, memory that went and came back with the same texels is
        // compared like any write: nothing goes up.
        write_to(&full, l1.start, l1.len(), &|b| b.copy_from_slice(&whole[l1.clone()]));
        decommit(&l1);
        commit(&l1);
        assert_eq!(write_to(&full, l1.start, l1.len(), &|b| b.copy_from_slice(&whole[l1.clone()])), 0, "the same texels in new memory");
        // what the GPU writes needs pages under all of the texture: the first one's mip 0 gets
        // the pages of its address, which hold what the second one's upload put there
        let write = capture_gpu_write(small_key, ALL).unwrap();
        publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
        assert_eq!(
            super::super::super::vram::mapped_level_tiles(small_key),
            Some(all as u64),
            "a GPU-written texture maps every level",
        );
        assert_eq!(unique_pages(&[small_key, full_key]), (all as usize) << 16, "the same pages");
        assert!(read_sub(&small, 0) == want[0].data, "a GPU-written texture has pages under all its levels");
        // the title takes the memory from under mip 0 again (a streamed level it let go): the
        // second texture's next upload finds mip 0 all zeros, and mip 0 gives back its pages;
        // the first one, on the same pages, keeps them
        assert_eq!(super::super::super::vram::mapped_level_tiles(full_key), Some(all as u64));
        assert_ne!(VirtualFree((at + top) as *mut c_void, size - top, MEM_DECOMMIT), 0);
        assert!(map_levels_with_texels(&full, &subresources(at, &tex)).is_empty(), "no level got pages");
        assert_eq!(super::super::super::vram::mapped_level_tiles(full_key), Some((all - top_tiles) as u64), "mip 0 gave its pages back");
        assert!(super::super::super::vram::has_unmapped_levels(full_key));
        assert!(read_sub(&full, 0).iter().all(|&b| b == 0), "a level that gave its pages back reads as zeros");
        for sub in 1..11u32 {
            assert!(read_sub(&full, sub) == want[sub as usize].data, "level {sub} keeps its pages and texels");
        }
        assert!(read_sub(&small, 0) == want[0].data, "the other texture on those pages keeps them");
        // mip 0's texels come back: its pages too, the ones the other texture holds
        assert!(!VirtualAlloc((at + top) as *const c_void, size - top, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::copy_nonoverlapping(whole.as_ptr().add(top), (at + top) as *mut u8, size - top);
        assert_eq!(map_levels_with_texels(&full, &subresources(at, &tex)), vec![0], "mip 0 got its pages again");
        assert_eq!(super::super::super::vram::mapped_level_tiles(full_key), Some(all as u64));
        assert!(read_sub(&full, 0) == want[0].data, "mip 0 on the pages the other texture kept");
        // a small level whose pages hold levels that keep texels: zeros there clear it at the
        // next upload, and its neighbours keep their texels
        let cpu = std::slice::from_raw_parts_mut(at as *mut u8, chain.slice_bytes);
        chain.tile_level(cpu, 10, 0, &vec![0u8; want[10].data.len()]);
        // The synthetic allocation here is not write-watched. Queue the normal batch update.
        {
            let mut t = TEXTURES.lock().unwrap();
            let key = full.as_raw() as usize;
            let e = t.by_res.get_mut(&key).unwrap();
            assert!(!e.pending, "the preceding refresh uploaded this texture");
            e.pending = true;
            t.pending_res.insert(key);
            adjust_pending(1);
        }
        refresh(queue.as_raw());
        assert!(read_sub(&full, 10).iter().all(|&b| b == 0), "a small level sharing the zero span was cleared");
        assert!(read_sub(&full, 0) == want[0].data, "mip 0 kept its texels");
        assert!(read_sub(&full, 1) == want[1].data, "a nonzero mip kept its texels");
        assert!(read_sub(&full, 9) == want[9].data, "the small level's neighbour kept its texels");
        // A texture whose mip 0 the title has no memory for gets pages under it for a GPU write that
        // never comes: they hold the texels of the textures before it at this address, and the next
        // upload, of something else, clears them.
        super::super::super::vram::forget(small_key);
        super::super::super::vram::forget(full_key);
        drop((small, full));
        decommit(&(top..size));
        let third = place_tex(at);
        let third_key = third.as_raw() as usize;
        REPORTED_FOR_TEST.store(at, Ordering::Relaxed);
        refresh(queue.as_raw());
        assert!(read_sub(&third, 0).iter().all(|&b| b == 0) && super::super::super::vram::has_unmapped_levels(third_key));
        assert_eq!(super::super::super::vram::map_levels(&third, None), vec![0]);
        assert!(read_sub(&third, 0) == want[0].data, "pages with what was there");
        write_to(&third, l2.start, 16, &|b| b.fill(0xEE));
        assert!(read_sub(&third, 0).iter().all(|&b| b == 0), "mip 0 is zeros in the title's memory");
        assert!(read_sub(&third, 2) == subresources(at, &tex)[2].data);
        assert!((1..=0x2_0000).contains(&write_to(&third, l2.start, 16, &|b| b.copy_from_slice(&whole[l2.start..l2.start + 16]))), "cleared once");
        // A fourth gets its pages the same way, and the GPU write comes. They are the GPU's: an
        // upload of a part once the texture is the memory's again leaves them alone, and the
        // title's next write sends all of it.
        super::super::super::vram::forget(third_key);
        drop(third);
        commit(&(top..size));
        std::ptr::copy_nonoverlapping(whole.as_ptr().add(top), (at + top) as *mut u8, size - top);
        drop({
            let texels = place_tex(at);
            let texels_key = texels.as_raw() as usize;
            refresh(queue.as_raw());
            super::super::super::vram::forget(texels_key);
            texels
        });
        decommit(&(top..size));
        let fourth = place_tex(at);
        refresh(queue.as_raw());
        let key = fourth.as_raw() as usize;
        let write = capture_gpu_write(key, ALL).unwrap();
        assert!(texture_upload::held_zeros(&known(&fourth), at, size, (top, size)));
        publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
        assert!(!texture_upload::held_zeros(&known(&fourth), at, size, (top, size)), "nothing is known of it");
        assert_eq!(super::super::super::vram::levels_for_upload(key).map(|l| l.1), Some(vec![]), "no level is owed its texels");
        assert!(read_sub(&fourth, 0) == want[0].data, "what the GPU left there");
        from_memory_again(TEXTURES.lock().unwrap().get_mut(key).unwrap());
        write_to(&fourth, l2.start, 16, &|b| b.fill(0xEE));
        assert!(read_sub(&fourth, 0).iter().all(|&b| b == 0) && read_sub(&fourth, 2) == subresources(at, &tex)[2].data, "all of it went up");
        super::super::super::vram::forget(key);
        drop(fourth);
        let _ = super::super::super::vram::drain_empty_pools_for_test(dev.as_raw() as usize);
        drop(_cleanup);
    }
}

/// Real GPU, `vram::level_pages`: a placed texture the title fills with a GPU copy (a 2D one
/// and a cube) keeps the pages of all its levels. The title's memory under it stays zeros,
/// and the upload of the new texture runs before its GPU write is published: it must not give
/// back the pages `capture_gpu_write` gave it, or the copy goes to tiles without memory (on
/// the PS5's Tier 1 the driver's shared zero block, which a retail title's menu background then
/// sampled as another texture's texels).
#[test]
fn a_gpu_written_texture_keeps_its_level_pages_over_zero_memory() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const NAME: &str = "a_gpu_written_texture_keeps_its_level_pages_over_zero_memory";
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Some(adapter) = crate::gpu::adapter::for_test(&factory) else { return println!("SKIPPED {NAME}: no adapter") };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || (d.VendorId, d.DeviceId) == (0x1414, 0x8c)) {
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
        // lazy level pages while this test runs (its placement, GPU write and refresh), and back
        // to what they were after it, also when an assertion fails
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                super::super::super::vram::LEVEL_PAGES_FOR_TEST.store(self.0, Ordering::SeqCst);
            }
        }
        let _reset = Reset(super::super::super::vram::LEVEL_PAGES_FOR_TEST.swap(true, Ordering::SeqCst));
        // 256x256 RGBA8: one slice, and six (a cube's faces, one group of pages for all)
        for (what, d) in [("2D", console_desc(3, 256, 256, 1, 1, 28, 0x109)), ("cube", console_desc(3, 256, 256, 6, 1, 28, 0x109))] {
            let size = xg::Texture::new(&d).unwrap().size() as usize;
            // the title's memory under it: all zeros (the GPU copy fills the texture)
            let at = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::device_x::create_placed_resource_x(dev.as_raw(), at as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            if hr < 0 || p.is_null() {
                VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
                panic!("{what}: CreatePlacedResourceX failed: {hr:#x}");
            }
            let tex = ID3D12Resource::from_raw(p);
            let key = tex.as_raw() as usize;
            if !super::super::super::vram::has_lazy_levels(key) {
                drop(tex);
                VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
                println!("SKIPPED {NAME}: this adapter's {what} texture was not placed with lazy levels");
                continue;
            }
            let mut all = 0u32;
            dev.GetResourceTiling(&tex, Some(&mut all), None, None, None, 0, std::ptr::null_mut());
            // the title records its copy into it: all of it gets pages before the copy runs
            let write = capture_gpu_write(key, ALL);
            let before = super::super::super::vram::mapped_level_tiles(key);
            // the new texture's upload at the submit of that copy finds its memory all zeros
            refresh(queue.as_raw());
            let (after, unmapped) = (super::super::super::vram::mapped_level_tiles(key), super::super::super::vram::has_unmapped_levels(key));
            // publish the write and let the texture, its pages and its memory go before
            // checking, so a failure leaves no pending write, texture or page to the tests
            // after it (one placed at this address again would alias the idle pages)
            if let Some(write) = write {
                publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
            }
            super::super::super::vram::forget(key);
            drop(tex);
            super::super::super::vram::sweep_idle_pages_for_test(dev.as_raw() as usize);
            let _ = super::super::super::vram::drain_empty_pools_for_test(dev.as_raw() as usize);
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
            assert!(all > 0, "{what}: tiles");
            assert_eq!(before, Some(all as u64), "{what}: pages before the GPU write");
            assert_eq!(after, Some(all as u64), "{what}: a texture the GPU writes keeps its pages over zero memory");
            assert!(!unmapped, "{what}: no level without pages");
        }
    }
}

#[test]
fn level_pages_retry_switch_defaults_on_and_gates_queuing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(level_pages_retry_on(None));
    assert!(level_pages_retry_on(Some("")));
    assert!(level_pages_retry_on(Some("1")));
    assert!(level_pages_retry_on(Some(" 1 ")));
    assert!(!level_pages_retry_on(Some("0")));
    assert!(!level_pages_retry_on(Some(" 0 ")));
    assert!(!level_pages_retry_on(Some("false")));
    assert!(!level_pages_retry_on(Some("FALSE")));
    assert!(!level_pages_retry_on(Some("off")));
    assert!(!level_pages_retry_on(Some("OFF")));

    clear_pending_level_retries_for_test();
    let _off = TestLevelPagesRetryGuard::disable();
    assert!(!level_pages_retry_enabled());
    let (q_before, _) = level_retry_counts_for_test();
    note_level_map_refused(0xDEAD_BEEF, 7, 65_536, 0);
    assert!(!is_level_retry_pending_for_test(0xDEAD_BEEF));
    assert_eq!(pending_level_retries_len_for_test(), 0);
    assert_eq!(level_retry_counts_for_test().0, q_before);
}

#[test]
fn level_pages_retry_queues_requeues_prunes_and_closes_dekker_race() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_pending_level_retries_for_test();
    let _on = TestLevelPagesRetryGuard::enable();

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let warp: IDXGIAdapter1 = factory.EnumWarpAdapter().expect("WARP adapter");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.unwrap();
        let d = console_desc(3, 64, 64, 1, 1, 28, 0x109);
        let tex = xg::Texture::new(&d).unwrap();
        let size = (tex.size() as usize).next_multiple_of(0x1000);
        let va = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(va, 0);

        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &rd,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut res,
        )
        .expect("CreateCommittedResource");
        let res = res.unwrap();
        let key = res.as_raw() as usize;

        struct Cleanup {
            key: usize,
            va: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                forget(self.key);
                clear_pending_level_retries_for_test();
                unsafe {
                    VirtualFree(self.va as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup { key, va };

        register(dev.as_raw(), res.as_raw(), va, &d, D3D12_RESOURCE_STATE_COMMON).expect("register");
        let gen = {
            let mut guard = TEXTURES.lock().unwrap();
            let t = &mut *guard;
            let e = t.by_res.get_mut(&key).expect("registered texture");
            if e.pending {
                e.pending = false;
                t.pending_res.remove(&key);
                adjust_pending(-1);
            }
            e.generation
        };

        // 1. Queue refusal -> has_pending_remaps() sees it, retry_pending_remaps() requeues it.
        let epoch0 = super::super::super::vram::local_budget_reclaim_open_epoch();
        let (_, req_before) = level_retry_counts_for_test();
        let pending_before = pending_upload_count_for_test();
        note_level_map_refused(key, gen, size, epoch0);
        assert!(is_level_retry_pending_for_test(key));
        assert!(has_pending_remaps());

        retry_pending_remaps();
        assert!(!is_level_retry_pending_for_test(key));
        assert_eq!(pending_level_retries_len_for_test(), 0);
        assert_eq!(level_retry_counts_for_test().1, req_before + 1);
        assert_eq!(pending_upload_count_for_test(), pending_before + 1);
        {
            let mut guard = TEXTURES.lock().unwrap();
            let t = &mut *guard;
            let e = t.by_res.get_mut(&key).unwrap();
            assert!(e.pending, "retry_pending_remaps must mark texture pending again");
            assert!(t.pending_res.contains(&key));
            e.pending = false;
            t.pending_res.remove(&key);
            adjust_pending(-1);
        }

        // 2. Dekker race: if RECLAIM_OPEN_EPOCH advanced between capture and note_level_map_refused,
        //    note_level_map_refused immediately requeues without missing the open edge.
        let epoch_before = super::super::super::vram::local_budget_reclaim_open_epoch();
        let _ = super::super::super::vram::test_local_budget_bump_reclaim_open_epoch();
        note_level_map_refused(key, gen, size, epoch_before);
        assert!(!is_level_retry_pending_for_test(key), "Dekker check must drain immediately");
        {
            let mut guard = TEXTURES.lock().unwrap();
            let t = &mut *guard;
            let e = t.by_res.get_mut(&key).unwrap();
            assert!(e.pending, "Dekker drain must requeue texture immediately");
            e.pending = false;
            t.pending_res.remove(&key);
            adjust_pending(-1);
        }

        // 3. Stale generation is pruned by prune_stale_pending_remaps() and never requeued.
        let epoch1 = super::super::super::vram::local_budget_reclaim_open_epoch();
        note_level_map_refused(key, gen.wrapping_add(99), size, epoch1);
        assert!(is_level_retry_pending_for_test(key));
        prune_stale_pending_remaps();
        assert!(!is_level_retry_pending_for_test(key));
        assert_eq!(pending_level_retries_len_for_test(), 0);

        // 4. GPU-written texture is pruned and never requeued.
        {
            let mut t = TEXTURES.lock().unwrap();
            t.by_res.get_mut(&key).unwrap().gpu_written = true;
        }
        note_level_map_refused(key, gen, size, epoch1);
        assert!(is_level_retry_pending_for_test(key));
        prune_stale_pending_remaps();
        assert!(!is_level_retry_pending_for_test(key));

        // 5. forget(key) immediately clears any queued level retry for `key`.
        {
            let mut t = TEXTURES.lock().unwrap();
            t.by_res.get_mut(&key).unwrap().gpu_written = false;
        }
        note_level_map_refused(key, gen, size, epoch1);
        assert!(is_level_retry_pending_for_test(key));
        forget(key);
        assert!(!is_level_retry_pending_for_test(key));
        assert_eq!(pending_level_retries_len_for_test(), 0);
    }
}

#[test]
fn map_levels_checked_distinguishes_budget_refusal_from_mip_clamp_and_retries_upload() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    const NAME: &str = "map_levels_checked_distinguishes_budget_refusal_from_mip_clamp_and_retries_upload";

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_pending_level_retries_for_test();

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Some(adapter) = crate::gpu::adapter::for_test(&factory) else { return println!("SKIPPED {NAME}: no adapter") };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || (d.VendorId, d.DeviceId) == (0x1414, 0x8c)) {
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
        let d = console_desc(3, 1024, 1024, 1, 11, 28, 0x109);
        let tex = xg::Texture::new(&d).unwrap();
        let surface = tex.texels().unwrap();
        let (size, chain) = (tex.size() as usize, &surface.chain);

        let mut whole = vec![0u8; size];
        for (m, l) in chain.levels.iter().enumerate() {
            let pat: Vec<u8> = (0..l.width * l.height * surface.bpe as usize).map(|k| 1 + ((m * 11 + k * 17) % 251) as u8).collect();
            chain.tile_level(&mut whole[..chain.slice_bytes], m, 0, &pat);
        }
        let want = subresources(whole.as_ptr() as usize, &tex);

        let at_a = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        let at_b = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(at_a != 0 && at_b != 0);
        std::ptr::copy_nonoverlapping(whole.as_ptr(), at_a as *mut u8, size);
        std::ptr::copy_nonoverlapping(whole.as_ptr(), at_b as *mut u8, size);

        let dev_key = dev.as_raw() as usize;
        struct EndToEndCleanup {
            dev_key: usize,
            at_a: usize,
            at_b: usize,
            prev_level_pages: bool,
        }
        impl Drop for EndToEndCleanup {
            fn drop(&mut self) {
                REPORTED_FOR_TEST.store(0, Ordering::SeqCst);
                clear_pending_level_retries_for_test();
                super::super::super::vram::LEVEL_PAGES_FOR_TEST.store(self.prev_level_pages, Ordering::SeqCst);
                super::super::super::vram::sweep_idle_pages_for_test(self.dev_key);
                unsafe {
                    VirtualFree(self.at_a as *mut c_void, 0, MEM_RELEASE);
                    VirtualFree(self.at_b as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let prev_level_pages = super::super::super::vram::LEVEL_PAGES_FOR_TEST.swap(true, Ordering::SeqCst);
        let _cleanup = EndToEndCleanup { dev_key, at_a, at_b, prev_level_pages };
        let _retry_on = TestLevelPagesRetryGuard::enable();
        super::super::super::vram::sweep_idle_pages_for_test(dev_key);

        let place_tex = |va: usize| -> ID3D12Resource {
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
            ID3D12Resource::from_raw(p)
        };
        let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
            let rd = r.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            let buffer = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            own_work(|| {
                super::super::super::vram::before_execute(&queue);
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&dev, &queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
            }
            rb.Unmap(0, None);
            out
        };

        // Part A: Intentional `UCL_PRESSURE_MIP_CLAMP=1` skip under hard pressure must NOT set
        // `refused_budget` and must NOT queue a level retry.
        let tex_clamped = place_tex(at_a);
        let key_clamped = tex_clamped.as_raw() as usize;
        if !super::super::super::vram::has_lazy_levels(key_clamped) {
            drop(tex_clamped);
            return println!("SKIPPED {NAME}: adapter did not place texture with lazy levels");
        }
        {
            let _trim = super::super::super::vram::set_test_mip_trim_pressure_enabled(true);
            let _clamp = super::super::super::vram::set_test_pressure_mip_clamp(1);
            let _hard = super::super::super::vram::set_test_hard_pressure_level(super::super::super::vram::HardPressureLevel::LocalOverOsBudget);
            let _reclaim = super::super::super::vram::set_test_hard_reclaim_enabled(true);
            // Observe an SRV created under hard pressure (clamped to mip 1) so `min_srv_mip == Some(1)`
            // authorizes skipping mip 0 cleanly (whereas `min_srv_mip == None` conservatively keeps mip 0).
            let rd = tex_clamped.GetDesc();
            let clamped_srv = super::super::super::vram::prepare_and_note_srv_for_mip_trim(key_clamped, None, || Some(rd));
            assert!(clamped_srv.is_some(), "new SRV under hard pressure must clamp to mip 1");
            let out = super::super::super::vram::map_levels_checked(&tex_clamped, Some(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]));
            assert!(!out.refused_budget, "intentional mip clamp skip must not report refused_budget");
            assert!(!out.fresh.contains(&0), "mip 0 should be clamped under hard pressure");
            assert!(out.fresh.contains(&1), "mip 1 should map normally");
        }
        super::super::super::vram::forget(key_clamped);
        drop(tex_clamped);
        let _empty_pool = super::super::super::vram::drain_empty_pools_for_test(dev_key);

        // Part B: Genuine `UCL_LOCAL_BUDGET` refusal queues a level retry; once budget opens and
        // `retry_pending_remaps` runs, the next `refresh` maps the refused levels and uploads them.
        // Force refusal strictly via a thread-local override (no process-global tracker/worker
        // races with parallel `local_budget` tests), while keeping `TilePool` and idle pages
        // drained so binding enters `alloc_pool_heap`.
        let force_refusal = super::super::super::vram::set_test_force_pool_refusal(true);

        let tex_refused = place_tex(at_b);
        let key_refused = tex_refused.as_raw() as usize;
        refresh(queue.as_raw());
        assert_eq!(super::super::super::vram::mapped_level_tiles(key_refused), Some(0), "over-budget refresh must leave levels unmapped");
        assert!(is_level_retry_pending_for_test(key_refused), "budget refusal must queue texture for level retry");
        assert!(has_pending_remaps(), "has_pending_remaps must reflect queued level retries");
        assert!(read_sub(&tex_refused, 0).iter().all(|&b| b == 0), "unmapped mip 0 reads as zeros");

        // Open budget on this thread, trigger reclaim open edge retry, and run next submit refresh.
        drop(force_refusal);
        retry_pending_remaps();
        assert!(!is_level_retry_pending_for_test(key_refused), "retry_pending_remaps must drain queued level retries");

        refresh(queue.as_raw());
        assert!(!super::super::super::vram::has_unmapped_levels(key_refused), "retried upload must map all non-zero levels");
        for sub in 0..11u32 {
            assert!(read_sub(&tex_refused, sub) == want[sub as usize].data, "level {sub} must match after budget-open retry");
        }
        super::super::super::vram::forget(key_refused);
        drop(tex_refused);
        let _ = super::super::super::vram::drain_empty_pools_for_test(dev_key);
    }
}

#[test]
fn small_retry_drains_only_small_textures_while_large_wait_for_reclaim_open() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _retry = TestLevelPagesRetryGuard::enable();
    clear_pending_level_retries_for_test();
    let epoch = super::super::super::vram::local_budget_reclaim_open_epoch();

    // Queue one small (<= 256 KiB) and one large (> 256 KiB) refused level-paged texture.
    let small_res = 0xDEAD_0001usize;
    let large_res = 0xDEAD_0002usize;
    note_level_map_refused(small_res, 1, 256 << 10, epoch);
    note_level_map_refused(large_res, 2, (256 << 10) + 1, epoch);

    assert!(has_small_pending_level_retries());
    assert_eq!(pending_level_retries_len_for_test(), 2);
    assert!(is_level_retry_pending_for_test(small_res));
    assert!(is_level_retry_pending_for_test(large_res));

    // Small retry drains only the small entry without touching the large entry.
    let _ = retry_small_pending_level_retries(4);
    assert!(!has_small_pending_level_retries());
    assert_eq!(pending_level_retries_len_for_test(), 1);
    assert!(!is_level_retry_pending_for_test(small_res));
    assert!(is_level_retry_pending_for_test(large_res));

    // Full reclaim-open retry drains the remaining large entry.
    retry_pending_remaps();
    assert_eq!(pending_level_retries_len_for_test(), 0);
    assert!(!is_level_retry_pending_for_test(large_res));
}

#[test]
fn small_retry_drains_oldest_entries_bounded_by_free_tile_budget() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _retry = TestLevelPagesRetryGuard::enable();
    clear_pending_level_retries_for_test();
    let epoch = super::super::super::vram::local_budget_reclaim_open_epoch();

    // Queue 10 small 1-tile (64 KiB) textures in descending pointer order so FIFO order differs
    // from BTreeMap key order.
    let keys: Vec<usize> = (0..10).map(|i| 0xDEAD_1000usize - i * 0x10).collect();
    for (i, &k) in keys.iter().enumerate() {
        note_level_map_refused(k, i as u64 + 1, 64 << 10, epoch);
    }
    assert_eq!(pending_level_retries_len_for_test(), 10);
    assert!(has_small_pending_level_retries());

    // With 4 free tiles, drain ONLY the 4 oldest entries; the remaining 6 stay queued untouched.
    let _ = retry_small_pending_level_retries(4);
    assert_eq!(pending_level_retries_len_for_test(), 6);
    assert!(has_small_pending_level_retries());
    for &k in &keys[..4] {
        assert!(!is_level_retry_pending_for_test(k), "oldest entry {k:#x} must have been drained");
    }
    for &k in &keys[4..] {
        assert!(is_level_retry_pending_for_test(k), "newer entry {k:#x} beyond tile budget must stay queued");
    }

    clear_pending_level_retries_for_test();
}

#[test]
fn level_retry_depth_counts_resources_not_refusal_events() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _retry = TestLevelPagesRetryGuard::enable();
    clear_pending_level_retries_for_test();
    let epoch = super::super::super::vram::local_budget_reclaim_open_epoch();
    for _ in 0..3 {
        note_level_map_refused_with_priority(0x2200, 1, 4 << 20, epoch, true, 1);
    }
    note_level_map_refused_with_priority(0x3300, 2, 4 << 20, epoch, true, 6);
    assert_eq!(level_retry_depth(), (2, 2));
    note_level_map_refused_with_priority(0x2200, 1, 4 << 20, epoch, false, 0);
    assert_eq!(level_retry_depth(), (2, 1));
    assert!(!has_small_pending_level_retries_fitting(1));
    assert!(has_small_pending_level_retries_fitting(6));
    clear_pending_level_retries_for_test();
    assert_eq!(level_retry_depth(), (0, 0));
}

#[test]
fn unmapped_coarse_texture_drains_on_single_free_tile_ahead_of_large_partial() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _retry = TestLevelPagesRetryGuard::enable();
    clear_pending_level_retries_for_test();
    let epoch = super::super::super::vram::local_budget_reclaim_open_epoch();

    // Queue a large partial texture (coarse already resident), a 6-tile whole-resource cubemap
    // (`unmapped_coarse == true, coarsest_tiles == 6`), and a 1-tile packed-tail mipmapped texture.
    let partial_res = 0xFACE_0001usize;
    let cube_res = 0xFACE_0002usize;
    let black_res = 0xFACE_0003usize;
    note_level_map_refused_with_priority(partial_res, 1, 4 << 20, epoch, false, 0);
    assert!(!has_small_pending_level_retries());
    assert!(!has_small_pending_level_retries_fitting(1));

    // 6-tile cubemap requires 6 free tiles: fitting check must reject 1..5 free tiles so
    // ucl-local-reclaim never loops on too-few free tiles.
    note_level_map_refused_with_priority(cube_res, 2, 384 << 10, epoch, true, 6);
    assert!(has_small_pending_level_retries());
    assert!(!has_small_pending_level_retries_fitting(1));
    assert!(!has_small_pending_level_retries_fitting(5));
    assert!(has_small_pending_level_retries_fitting(6));
    assert_eq!(retry_small_pending_level_retries(1), 0);
    assert!(is_level_retry_pending_for_test(cube_res));

    // Adding a 1-tile packed-tail black texture lowers the lock-free min cost to 1 so a single
    // free tile recovers `black_res` without touching `cube_res` or `partial_res`.
    note_level_map_refused_with_priority(black_res, 3, 4 << 20, epoch, true, 1);
    assert!(has_small_pending_level_retries_fitting(1));
    assert_eq!(pending_level_retries_len_for_test(), 3);

    let _ = retry_small_pending_level_retries(1);
    assert!(!is_level_retry_pending_for_test(black_res));
    assert!(is_level_retry_pending_for_test(cube_res));
    assert!(is_level_retry_pending_for_test(partial_res));
    assert!(!has_small_pending_level_retries_fitting(1));
    assert!(has_small_pending_level_retries_fitting(6));

    // Once 6 free tiles exist, `cube_res` drains cleanly while `partial_res` stays queued.
    let _ = retry_small_pending_level_retries(6);
    assert!(!has_small_pending_level_retries());
    assert!(!is_level_retry_pending_for_test(cube_res));
    assert!(is_level_retry_pending_for_test(partial_res));
    assert_eq!(pending_level_retries_len_for_test(), 1);

    clear_pending_level_retries_for_test();
}
