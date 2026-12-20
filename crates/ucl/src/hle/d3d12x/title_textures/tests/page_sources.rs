use super::*;

/// Real uploads, dirty-page detection and a source changing after registration:
/// bookkeeping alone cannot show that the bytes the GPU sees follow the mirror.
#[test]
fn gpu_mirror_upload_follows_cpu_writes_and_later_mapping_changes() {
    use crate::hle::kernelx;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
    use windows_sys::Win32::System::Memory as mem;

    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if super::super::super::backend() != super::super::super::Backend::Real {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    // Larger than all four UMA windows together. These public allocations
    // must use the watched Windows fallback, reserving space rather than RAM.
    const SIZE: usize = 24usize << 30;
    const OFFSET: usize = 0x2_0000;
    const PAGE: usize = 0x1_0000;
    struct Reservation(usize);
    impl Drop for Reservation {
        fn drop(&mut self) {
            unsafe { kernelx::VirtualFree(self.0 as *mut c_void, 0, mem::MEM_RELEASE); }
        }
    }
    struct RegisteredTexture(usize);
    impl Drop for RegisteredTexture {
        fn drop(&mut self) { forget(self.0); }
    }
    struct PhysicalPage { id: usize, at: usize }
    impl Drop for PhysicalPage {
        fn drop(&mut self) {
            unsafe {
                if kernelx::physical_page_at(self.at) {
                    kernelx::MapTitlePhysicalPages(self.at as *mut c_void, 1, 0, 4, std::ptr::null_mut());
                }
                kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut self.id);
            }
        }
    }
    unsafe fn reserve(protect: u32) -> Reservation {
        let at = kernelx::VirtualAlloc(std::ptr::null(), SIZE, 0x2040_2000, protect) as usize;
        assert_ne!(at, 0, "reserve-only fallback must succeed");
        let reservation = Reservation(at);
        assert!(!crate::gpu::uma::get().unwrap().contains(at), "exercise the Windows fallback");
        assert!(kernelx::in_graphics_reservation(at), "fallback must be write-watched");
        reservation
    }
    unsafe {
        let raw_device = super::super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let _queue_uploads = DirectQueueUploads::new(&queue);
        let cpu = reserve(mem::PAGE_READWRITE);
        let gpu = reserve(0x801);
        let (src, va) = (cpu.0 + OFFSET, gpu.0 + OFFSET);
        assert_eq!(kernelx::mirrors::source(va), Some(src));
        assert_eq!(kernelx::VirtualAlloc(src as *const c_void, PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, src);
        let console = console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R8_UNORM.0 as u32, 1);
        assert!(xg::Texture::new(&console).unwrap().size() <= PAGE as u64);
        let mut texture = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
        ).unwrap();
        let texture: ID3D12Resource = texture.unwrap();
        let key = texture.as_raw() as usize;
        register(raw_device, texture.as_raw(), va, &console, D3D12_RESOURCE_STATE_COMMON).unwrap();
        let _registered = RegisteredTexture(key);
        for value in [0x3D, 0x9A] {
            std::ptr::write_bytes(src as *mut u8, value, PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![value; 64 * 64], "GPU contents follow CPU writes");
            assert_eq!(address(key), Some(va), "the title address stays in the GPU view");
        }
        let (mut count, mut id) = (1usize, 0usize);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, &mut id), 1);
        let mut mapped = PhysicalPage { id, at: va };
        assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, &mut mapped.id) as usize, va);
        assert!(kernelx::physical_page_at(va));
        let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(mem::VirtualQuery(va as *const c_void, &mut info, std::mem::size_of_val(&info)), 0);
        assert_eq!(info.State, mem::MEM_RESERVE, "exercise the lazy mapping before its first touch");
        assert_eq!(mirror_source(va), va, "a mapped lazy page overrides the CPU mirror");
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &texture), vec![0; 64 * 64], "the untouched physical page supplies zeros");
        std::ptr::write_bytes(va as *mut u8, 0xC7, PAGE);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &texture), vec![0xC7; 64 * 64]);
        assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, va);
        assert!(!kernelx::physical_page_at(va));
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &texture), vec![0x9A; 64 * 64], "unmapping restores the earlier CPU view");
        assert_eq!(address(key), Some(va));

        // Whole-page MEM_DECOMMIT of a physical page mapped directly inside a GPU view must
        // advance `gpu_view_map_gen` after the OS decommit so existing textures recheck back
        // to the paired CPU view.
        assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, &mut mapped.id) as usize, va);
        std::ptr::write_bytes(va as *mut u8, 0xD4, PAGE);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &texture), vec![0xD4; 64 * 64]);
        assert_eq!(kernelx::VirtualFree(va as *mut c_void, PAGE, mem::MEM_DECOMMIT), 1);
        assert!(!kernelx::physical_page_at(va));
        assert_eq!(mirror_source(va), src);
        std::ptr::write_bytes(src as *mut u8, 0x5E, PAGE);
        refresh(queue.as_raw());
        assert_eq!(
            read_r8(dev, &queue, &texture),
            vec![0x5E; 64 * 64],
            "MEM_DECOMMIT in GPU view must notify texture source recheck back to CPU view"
        );

        // the queue's page mappings: a texture registered over a page mapped into the GPU
        // view reads the pool page, where it is kept
        struct Pool(Vec<usize>);
        impl Drop for Pool {
            fn drop(&mut self) {
                unsafe { kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), self.0.len(), self.0.as_mut_ptr()) };
            }
        }
        let (mut n, mut ids) = (2usize, vec![0usize; 2]);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, ids.as_mut_ptr()), 1);
        let mut pool = Pool(ids);
        let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, pool.0.as_mut_ptr()) as usize;
        assert_ne!(home, 0);
        std::ptr::write_bytes(home as *mut u8, 0x51, PAGE);
        std::ptr::write_bytes((home + PAGE) as *mut u8, 0x62, PAGE);
        let g = va + 4 * PAGE;
        map_pages(g, &[[0, 0, 1]], home, 2);
        let mut paged = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
            D3D12_RESOURCE_STATE_COMMON, None, &mut paged,
        ).unwrap();
        let paged: ID3D12Resource = paged.unwrap();
        register(raw_device, paged.as_raw(), g, &console, D3D12_RESOURCE_STATE_COMMON).unwrap();
        let _paged = RegisteredTexture(paged.as_raw() as usize);
        assert!(TEXTURES.lock().unwrap().by_res.get(&(paged.as_raw() as usize)).is_some_and(|e| e.paged && e.src == g));
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x51; 64 * 64], "the pool page mapped there");
        // a mapping that changes under it: a pool page written and looked at before it was
        // mapped, with no write since; the same bytes in another page; an unmap
        map_pages(g, &[[0, 1, 1]], home, 2);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64], "a clean pool page newly mapped");
        std::ptr::write_bytes(home as *mut u8, 0x62, PAGE);
        let reread = rereads();
        map_pages(g, &[[0, 0, 1]], home, 2);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64], "equal bytes in the old and the new page");
        assert!(rereads() > reread, "read again for the mapping, equal bytes or not");
        map_pages(g, &[[2, 0, 1]], home, 2);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0; 64 * 64], "unmapped: nothing");
        map_pages(g, &[[0, 1, 1]], home, 2);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64]);
        // writes where the page is kept: in the pool; just before the page moves into the CPU
        // view, with no look in between; where it is kept after that; by its page number
        // (`mark_hot`: the looks take those blocks now, not once the walk finds them)
        std::ptr::write_bytes((home + PAGE) as *mut u8, 0x73, PAGE);
        mark_hot(home, 2 * PAGE);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x73; 64 * 64], "a write to the pool page");
        std::ptr::write_bytes((home + PAGE) as *mut u8, 0x84, PAGE);
        let kept = src + 6 * PAGE;
        let mut one = [pool.0[1]];
        assert_eq!(kernelx::MapTitlePhysicalPages(kept as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, kept);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x84; 64 * 64], "a write made just before the page moved");
        std::ptr::write_bytes(kept as *mut u8, 0x95, PAGE);
        mark_hot(kept, PAGE);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x95; 64 * 64], "a write where the page is kept now");
        assert!(kernelx::write_physical_pages(&[pool.0[1]], 0, &[0xA6; PAGE]));
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0xA6; 64 * 64], "a write by page number");
        // the GPU's write of a submitted list stays over a CPU write, and gives way to a later
        // mapping; a CPU write after that goes up
        let write = capture_gpu_write(paged.as_raw() as usize, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES).unwrap();
        publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
        std::ptr::write_bytes(kept as *mut u8, 0xB7, PAGE);
        mark_hot(kept, PAGE);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0xA6; 64 * 64], "the GPU's");
        map_pages(g, &[[0, 0, 1]], home, 2);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64], "a later mapping takes it back");
        std::ptr::write_bytes(home as *mut u8, 0xC8, PAGE);
        mark_hot(home, PAGE);
        refresh(queue.as_raw());
        assert_eq!(read_r8(dev, &queue, &paged), vec![0xC8; 64 * 64], "and a CPU write after it goes up");
        assert_eq!(kernelx::MapTitlePhysicalPages(kept as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, kept);
        dev.GetDeviceRemovedReason().unwrap();
    }
}

/// A change of the pages of a shadowed texture leaves `PENDING` with the textures of `by_res` to
/// upload and no others, whether the texture is uncovered or released under the one over it.
#[test]
fn a_shadowed_texture_whose_pages_change_is_counted_once_it_is_uncovered() {
    const VA: usize = 0x7E00_0000_0000;
    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&3u32.to_le_bytes());
    d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
    let tex = Arc::new(xg::Texture::new(&d).unwrap());
    let entry = |va: usize| Entry { device: 0, committed_bytes: 0, committed_reason: CommittedReason::None, va, src: va, in_gpu_view: false, in_view: false, paged: true, tex: tex.clone(), states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, gpu_writers: Vec::new(), cpu_backed: true, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false };
    let change = || Some((1, vec![(0, 4096)]));
    for uncovered in [true, false] {
        let (mut t, mut count) = (Table::new(), 0);
        let due = |t: &Table| t.by_res.values().filter(|e| e.pending).count() as isize;
        count += t.insert(1, entry(VA)).0;
        count += t.insert(2, entry(VA + 4096)).0;
        assert!(t.by_res.contains_key(&2) && t.shadowed.contains_key(&1), "the second lies over the first");
        let l = look_again(t.shadowed.get_mut(&1).unwrap(), change(), false);
        assert!(!l.moved && !l.again && t.shadowed[&1].pending, "it goes up whole once it is uncovered");
        count += l.added;
        assert_eq!((count, due(&t)), (0, 0));
        // a second look adds nothing
        count += look_again(t.shadowed.get_mut(&1).unwrap(), change(), false).added;
        for res in if uncovered { [2, 1] } else { [1, 2] } {
            count += t.remove(res).1;
            assert_eq!((count, due(&t)), (isize::from(uncovered && res == 2), isize::from(uncovered && res == 2)));
        }
    }
}

/// A render target or UAV without a CPU side is never uploaded: uncovered after a read-back it
/// gets its tiles again, but no place in `PENDING`, which it would never leave.
#[test]
fn an_uncovered_texture_without_a_cpu_side_is_not_pending() {
    const VA: usize = 0x7E10_0000_0000;
    let mut d = [0u8; 0x38];
    d[0..4].copy_from_slice(&3u32.to_le_bytes());
    d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
    d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
    d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
    d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
    d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
    d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
    let tex = Arc::new(xg::Texture::new(&d).unwrap());
    let entry = |va: usize, cpu_backed: bool| Entry { device: 0, committed_bytes: 0, committed_reason: CommittedReason::None, va, src: va, in_gpu_view: false, in_view: false, paged: false, tex: tex.clone(), states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, gpu_writers: Vec::new(), cpu_backed, placed: true, unmapped: false, generation: 0, known: Default::default(), target: false };
    for cpu_backed in [true, false] {
        let mut t = Table::new();
        assert_eq!(t.insert(1, entry(VA, cpu_backed)), (0, vec![]));
        assert_eq!(t.insert(2, entry(VA + 4096, true)), (0, vec![1]));
        let (_, count, remap, _) = t.remove(2);
        assert_eq!((count, remap), (isize::from(cpu_backed), vec![1]));
        assert_eq!((t.by_res[&1].pending, t.pending_res.contains(&1)), (cpu_backed, cpu_backed));
    }
}

/// A physical page mapped into a GPU view but not used yet (reserved until its first
/// access, `kernelx::lazy`) is that address's own source, not the CPU view behind it.
/// (Test by Kalmarv, review of PR #283.)
#[test]
fn a_lazily_mapped_page_in_a_gpu_view_is_its_own_source() {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const VIEW: usize = 16 << 20;
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let cpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
        let gpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
        kernelx::mirrors::reserved(cpu, VIEW, 0x2040_2000, 0x04);
        kernelx::mirrors::reserved(gpu, VIEW, 0x2040_2000, 0x801);
        assert_eq!(mirror_source(gpu + 0x2_0000), cpu + 0x2_0000); // nothing mapped: the CPU view
        let (mut n, mut pages) = (1usize, [0usize; 1]);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let at = gpu + 0x2_0000;
        // a texture placed there before the page is mapped reads the CPU view …
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = Arc::new(xg::Texture::new(&d).unwrap());
        let mut e = Entry { device: 0, committed_bytes: 0, committed_reason: CommittedReason::None, va: at, src: mirror_source(at), in_gpu_view: true, in_view: false, paged: false, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, written_call: 0, gpu_writers: Vec::new(), cpu_backed: true, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false };
        assert_eq!(e.src, cpu + 0x2_0000);
        assert!(!recheck_source(&mut e), "nothing changed yet");
        assert_eq!(kernelx::MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, at);
        // … and the page mapped under it later, uploaded again
        assert!(recheck_source(&mut e));
        assert_eq!(e.src, at);
        assert!(e.pending);
        let before = mirror_source(at);
        (at as *mut u32).write_volatile(7); // its first use commits it
        let after = mirror_source(at);
        let mut none = [0usize; 1];
        kernelx::MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, none.as_mut_ptr());
        kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
        kernelx::mirrors::released(cpu);
        VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
        assert_eq!(after, at);
        assert_eq!(before, at, "a page mapped at the address but not used yet is its source too");
    }
}

/// A texture over GPU-view pages the queue's page mappings named is read at its own address
/// through a table of where each page is kept, found with no VirtualQuery; one over pages
/// never named takes the CPU view, as before. The table counts its pages by kind.
#[test]
fn a_texture_over_mapped_pages_is_read_where_they_are_kept() {
    use crate::hle::kernelx::mirrors::PAGE;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (cpu, gpu, pages, home) = paged_views(179 * PAGE, 2);
        std::ptr::write_bytes(home as *mut u8, 0x5A, PAGE);
        assert_eq!(VirtualAlloc(cpu as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu);
        std::ptr::write_bytes(cpu as *mut u8, 0x77, PAGE);
        // pool page 0 at view page 1, view page 2 unmapped
        map_pages(gpu + PAGE, &[[0, 0, 1], [2, 0, 1]], home, 2);
        let queries = || QUERIES.with(|n| n.get());
        let q = queries();
        assert_eq!(source_of(gpu + PAGE + 0x100, 0x4000), (gpu + PAGE + 0x100, true), "over a mapped page: its own address");
        assert_eq!(source_of(gpu + 2 * PAGE, 0x4000), (gpu + 2 * PAGE, true), "over an unmapped one too");
        assert_eq!(queries(), q, "no VirtualQuery");
        assert_eq!(source_of(gpu + 5 * PAGE, 0x4000), (cpu + 5 * PAGE, false), "never named: the CPU view, as before");
        assert_eq!(queries(), q + 1);
        // a texture over view pages 0 to 3: never named, kept at the pool, nothing, never named
        let before = page_counts();
        let m = page_map(gpu + PAGE - 0x2000, 2 * PAGE + 0x4000, true).expect("a table");
        let after = page_counts();
        assert_eq!(std::array::from_fn::<u64, 4, _>(|k| after[k] - before[k]), [1, 0, 2, 1]);
        assert!(page_map(gpu + PAGE, 0x4000, false).is_some() && page_counts() == after, "a table of its own is not counted");
        assert!(page_map(gpu + 10 * PAGE, PAGE, true).is_none(), "no page named");
        let mut b = vec![0xEEu8; 3 * PAGE];
        m.copy(gpu, &mut b);
        assert!(b[..PAGE].iter().all(|&x| x == 0x77), "the CPU view under a page never named");
        assert!(b[PAGE..2 * PAGE].iter().all(|&x| x == 0x5A), "the pool page where it is kept");
        assert!(b[2 * PAGE..].iter().all(|&x| x == 0), "nothing");
        drop_paged_views(cpu, gpu, pages);
    }
}

#[test]
fn canonical_va_scope_reuses_lookup_and_clears_on_drop() {
    use crate::hle::kernelx::mirrors::PAGE;
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (cpu, gpu, pages, _home) = paged_views(191 * PAGE, 2);
        let queries = || QUERIES.with(|n| n.get());
        let va = gpu + 5 * PAGE;
        let expected = cpu + 5 * PAGE;
        let other = gpu + 6 * PAGE;
        let other_expected = cpu + 6 * PAGE;

        // 1. Inside one scope, canonical_va caches for subsequent mirror_source and canonical_va calls.
        let q = queries();
        {
            let _outer = super::super::super::vram::CanonicalVaScope::new(va);
            assert_eq!(super::super::super::vram::canonical_va(va), expected);
            assert_eq!(mirror_source(va), expected);
            assert_eq!(super::super::super::vram::canonical_va(va), expected);
            assert_eq!(queries(), q, "mirror_source reuses canonical_va result without VirtualQuery");

            // 2. A different VA inside the scope is not served from va's slot.
            assert_eq!(mirror_source(other), other_expected);
            assert_eq!(queries(), q + 1, "unrelated VA must still query");

            // 3. A nested scope isolates its own VA and restores the outer scope on drop.
            {
                let _inner = super::super::super::vram::CanonicalVaScope::new(other);
                assert_eq!(mirror_source(other), other_expected);
                assert_eq!(queries(), q + 2, "inner scope starts empty");
                assert_eq!(mirror_source(other), other_expected);
                assert_eq!(queries(), q + 2, "inner scope caches its own VA");
            }
            assert_eq!(mirror_source(va), expected);
            assert_eq!(queries(), q + 2, "outer scope restored after inner drop");
        }

        // 4. After outer drop, calls re-query (no stale state left on the thread).
        assert_eq!(mirror_source(va), expected);
        assert_eq!(queries(), q + 3, "after drop mirror_source re-queries");

        drop_paged_views(cpu, gpu, pages);
    }
}
