use super::*;

/// A tile of a GPU view holds what its CPU view holds once it is asked for (the CPU wrote it
/// before), and follows the CPU's writes, the many small ones too (dispatches) – far into the
/// window and across the 1 GiB a dispatch reaches on a GPU. Before, the GPU read zeros there.
#[test]
fn a_gpu_view_tile_is_filled_from_its_cpu_view_and_follows_its_writes() {
    unsafe {
        let soft = software(&test_device());
        // (the software device takes small reserved buffers only)
        let tiles = if soft { 53 } else { (3 << 30) / TILE };
        let ks: [usize; 5] = if soft { [0, 1, 2, 3, 52] } else { [0, 1, (1 << 30) / TILE - 1, (1 << 30) / TILE, tiles - 1] };
        let Some(mut v) = Views::new(tiles) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        for &k in &ks {
            v.commit(k, 1);
            v.write(k, 1, 7 + k as u64);
        }
        v.s.asks.extend(ks.iter().map(|&k| v.w + k * TILE));
        v.submit(&[]);
        let buf = v.buf.clone();
        for &k in &ks {
            assert!(v.gpu_bytes(&buf, k * TILE, TILE) == v.cpu_tile(k), "tile {k} is filled from its CPU view");
        }
        // the CPU writes runs of each again
        let mut x = 0x1234_5678_9ABC_DEF1u64;
        let (mut dirty, mut small) = (Vec::new(), 0usize);
        for &k in &ks {
            let t = v.c + k * TILE;
            let mut o = 0;
            loop {
                o += CHUNK * (1 + next(&mut x) as usize % 9);
                let n = if next(&mut x) % 23 == 0 { SCATTER_RUN + CHUNK * (next(&mut x) as usize % 40) } else { CHUNK * (1 + next(&mut x) as usize % 12) };
                if o + n > TILE {
                    break;
                }
                small += (n < SCATTER_RUN) as usize;
                for i in 0..n / 8 {
                    *((t + o) as *mut u64).add(i) = next(&mut x);
                }
                dirty.extend(((t + o) & !(PAGE - 1)..t + o + n).step_by(PAGE));
                o += n;
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        assert!(small > SCATTER_FROM * 4, "{small} small runs");
        let before = SCATTERED[1].load(Ordering::Relaxed);
        v.submit(&dirty);
        if !soft {
            assert!(SCATTERED[1].load(Ordering::Relaxed) - before >= SCATTER_FROM as u64, "the small runs went up in dispatches");
        }
        for &k in &ks {
            assert!(v.gpu_bytes(&buf, k * TILE, TILE) == v.cpu_tile(k), "tile {k} follows its CPU view");
        }
    }
}

/// What the title's lists write into a GPU view (a copy, an immediate) lands in the CPU view
/// behind it, where the title's CPU reads it. Before, it was copied to the view's own
/// addresses, which fault.
#[test]
fn a_gpu_write_into_a_gpu_view_lands_in_its_cpu_view() {
    unsafe {
        let Some(mut v) = Views::new(59) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        v.s.asks.push(w);
        v.submit(&[]);
        assert!(v.s.mapped.contains_key(&w));
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(256);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        v.dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up).expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        for i in 0..64u32 {
            *(p as *mut u32).add(i as usize) = 0xC0DE_0000 | i;
        }
        let alloc: ID3D12CommandAllocator = v.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = v.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&v.buf, 0x100, &up, 0, 256);
        list.Close().expect("close");
        let title = v.title.clone();
        title.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        v.s.after_execute(&title, &[(w + 0x100, 256)], &[(w + 0x800, 0x0123_4567_89AB_CDEF, 8)]);
        let t = std::time::Instant::now();
        while *((c + 0x100) as *const u32) != 0xC0DE_0000 || *((c + 0x800) as *const u64) == 0 {
            v.s.drain_readbacks(Drain::TitleDone);
            assert!(t.elapsed() < std::time::Duration::from_secs(5), "the copy back did not land");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        for i in 0..64u32 {
            assert_eq!(*((c + 0x100) as *const u32).add(i as usize), 0xC0DE_0000 | i, "dword {i}");
        }
        assert_eq!(*((c + 0x800) as *const u64), 0x0123_4567_89AB_CDEF, "the immediate");
    }
}

/// A buffer the title places in a GPU view shows the CPU view behind it: its tiles are the
/// window's, filled from the CPU view (one with no committed page yet too, which the buffer
/// needs: it shows the CPU's writes once they come). Before, its tiles were the view's own
/// uncommitted pages, zeros for good.
#[test]
fn a_buffer_placed_in_a_gpu_view_shows_its_cpu_view() {
    unsafe {
        let Some(mut v) = Views::new(61) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        v.write(0, 1, 11);
        let mut res: Option<ID3D12Resource> = None;
        v.dev.CreateReservedResource(&buffer_desc(2 * TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut res).expect("CreateReservedResource");
        let res = res.expect("reserved buffer");
        let tiles = v.s.buffer_tiles(w, 2 * TILE);
        assert_eq!(tiles.iter().map(|t| t.0).collect::<Vec<_>>(), vec![w, w + TILE], "both tiles, the one with no committed page too");
        assert_eq!((v.s.mapped[&w].src, v.s.mapped[&(w + TILE)].src), (c, c + TILE));
        assert_eq!(v.s.mapped[&(w + TILE)].holes, 0xFFFF);
        v.s.map_tiles(&res, w, &tiles);
        for &(_, tile) in &tiles {
            *v.s.pinned.entry(tile).or_default() += 1;
        }
        v.submit(&[]);
        assert!(v.gpu_bytes(&res, 0, TILE) == v.cpu_tile(0), "the buffer shows the CPU view");
        assert!(v.gpu_bytes(&res, TILE, TILE) == vec![0u8; TILE]);
        v.commit(1, 1);
        v.write(1, 1, 12);
        let dirty: Vec<usize> = (0..PAGES_PER_TILE).map(|i| c + TILE + i * PAGE).collect();
        v.submit(&dirty);
        assert!(v.gpu_bytes(&res, TILE, TILE) == v.cpu_tile(1), "and the CPU's writes to it");
    }
}

/// The 64 KiB at `at` written with bytes made from `seed`; returns them.
unsafe fn fill_tile(at: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for i in 0..TILE / 8 {
        *(at as *mut u64).add(i) = next(&mut x);
    }
    std::slice::from_raw_parts(at as *const u8, TILE).to_vec()
}

/// A tile of a GPU view shows the page the queue's page mappings put there, from the submit
/// after the call: a mapped page, nothing for an unmapped one (no video memory, still asked
/// for), the CPU view for one never named; the page's later writes, a remap, a page mapped
/// where nothing was (with no new ask) and an unmap. No ask is forgotten on the way, and a
/// range over two pages kept apart is not one piece on the CPU.
#[test]
fn a_tile_of_a_gpu_view_shows_the_page_mapped_there() {
    unsafe {
        let Some(mut v) = Views::new(163) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let Some((mut pages, h)) = home_pages(3) else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (w, buf) = (v.w, v.buf.clone());
        let mut pool: Vec<Vec<u8>> = (0..3).map(|k| fill_tile(h + k * TILE, 40 + k as u64)).collect();
        // three tiles over their CPU view, asked for and filled
        v.commit(0, 3);
        v.write(0, 3, 44);
        v.ask(3);
        v.submit(&[]);
        assert!(v.s.mapped.contains_key(&(w + TILE)));
        let forgotten = ASKS_FORGOTTEN.with(|n| n.get());
        let shown = page_tiles()[0];

        // pool page 0 at view page 0, view page 1 unmapped, view page 2 left as it is
        map_pages_at(w, &[[0, 0, 1], [2, 0, 1]], h, 3);
        v.take_remaps(3);
        assert_eq!(v.s.remaps, vec![w, w + TILE], "the asked tiles of the changed pages");
        v.submit(&[]);
        assert!(v.gpu_bytes(&buf, 0, TILE) == pool[0], "the pool page");
        assert!(!v.s.mapped.contains_key(&(w + TILE)) && !v.s.mirror_src.contains_key(&(w + TILE)), "unmapped: no video memory");
        assert!(MIRROR_ASKED.contains(w + TILE), "and still asked for");
        assert!(v.gpu_bytes(&buf, 2 * TILE, TILE) == v.cpu_tile(2), "never named: its CPU tile");
        assert!(page_tiles()[0] >= shown + 2);
        // a write to the pool page goes up
        pool[0] = fill_tile(h, 50);
        v.submit(&(0..PAGES_PER_TILE).map(|i| h + i * PAGE).collect::<Vec<_>>());
        assert!(v.gpu_bytes(&buf, 0, TILE) == pool[0], "the pool page's write");

        // view page 0 remapped to pool page 2, pool page 1 mapped at view page 1 (asked for
        // while unmapped: no new ask)
        assert_eq!(map_mirror(w + TILE, 0x100), 0, "still asked for");
        map_pages_at(w, &[[0, 2, 1], [0, 1, 1]], h, 3);
        assert_eq!(super::super::super::gpu_view_demand::cpu_run((w + TILE - 8) as u64, 16), None, "two pages kept apart");
        v.take_remaps(3);
        v.submit(&[]);
        assert!(v.gpu_bytes(&buf, 0, TILE) == pool[2], "the new page");
        assert!(v.gpu_bytes(&buf, TILE, TILE) == pool[1], "the page mapped where nothing was");
        // an unmap takes the video memory
        map_pages_at(w, &[[2, 0, 1]], h, 3);
        v.take_remaps(3);
        v.submit(&[]);
        assert!(!v.s.mapped.contains_key(&w) && MIRROR_ASKED.contains(w));
        assert_eq!(ASKS_FORGOTTEN.with(|n| n.get()), forgotten, "no ask forgotten on the way");

        // freed: the tile over a freed page shows nothing
        assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
        v.take_remaps(3);
        v.submit(&[]);
        assert!(!v.s.mapped.contains_key(&(w + TILE)));
    }
}

/// A buffer placed over GPU-view tiles keeps its video memory while the pages under it
/// change: a remap shows the new page on the same pool tile, an unmap zeros, and a buffer
/// placed over an unmapped page shows the page once it is mapped there.
#[test]
fn a_buffer_over_a_remapped_tile_reads_the_new_page() {
    unsafe {
        let Some(mut v) = Views::new(167) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let Some((mut pages, h)) = home_pages(2) else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let w = v.w;
        let pool: Vec<Vec<u8>> = (0..2).map(|k| fill_tile(h + k * TILE, 60 + k as u64)).collect();
        // pool page 0 at view page 0, view page 1 unmapped; the buffer's tiles are asked for
        // (as a placed buffer's are, `gpu_view_demand`)
        map_pages_at(w, &[[0, 0, 1], [2, 0, 1]], h, 2);
        v.ask(2);
        let mut res: Option<ID3D12Resource> = None;
        v.dev.CreateReservedResource(&buffer_desc(2 * TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut res).expect("CreateReservedResource");
        let res = res.expect("reserved buffer");
        let tiles = v.s.buffer_tiles(w, 2 * TILE);
        assert_eq!(tiles.len(), 2);
        assert_eq!((v.s.mapped[&w].src, v.s.mapped[&(w + TILE)].src), (h, no_source()), "the unmapped one over nothing");
        v.s.map_tiles(&res, w, &tiles);
        for &(_, tile) in &tiles {
            *v.s.pinned.entry(tile).or_default() += 1;
        }
        v.submit(&[]);
        assert!(v.gpu_bytes(&res, 0, TILE) == pool[0], "the buffer shows the pool page");
        assert!(v.gpu_bytes(&res, TILE, TILE) == vec![0u8; TILE]);
        let (p0, p1) = (v.s.mapped[&w].pool, v.s.mapped[&(w + TILE)].pool);

        // remapped: the new page on the same pool tile
        map_pages_at(w, &[[0, 1, 1]], h, 2);
        v.take_remaps(2);
        v.submit(&[]);
        assert!(v.gpu_bytes(&res, 0, TILE) == pool[1], "the buffer reads the new page");
        assert_eq!(v.s.mapped[&w].pool, p0, "on the same pool tile");
        // unmapped: zeros, the pool tile kept
        map_pages_at(w, &[[2, 0, 1]], h, 2);
        v.take_remaps(2);
        v.submit(&[]);
        assert!(v.gpu_bytes(&res, 0, TILE) == vec![0u8; TILE], "unmapped: zeros");
        assert_eq!((v.s.mapped[&w].src, v.s.mapped[&w].pool), (no_source(), p0));
        // the page mapped under the buffer's second tile, placed while it was unmapped
        map_pages_at(w + TILE, &[[0, 0, 1]], h, 2);
        v.take_remaps(2);
        v.submit(&[]);
        assert!(v.gpu_bytes(&res, TILE, TILE) == pool[0], "shown once mapped");
        assert_eq!((v.s.mapped[&(w + TILE)].src, v.s.mapped[&(w + TILE)].pool), (h, p1));

        assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        v.take_remaps(2);
        v.submit(&[]);
    }
}

/// A tile follows its page when the page moves (`retarget`): the link moves, and its pool
/// tile, gen and sent hashes stay, with nothing cleared or filled; a scan of the new place
/// sends nothing when its bytes are the same and the chunk written when they differ; a copy
/// back recorded before the move lands at the new place; a page never used, not committed at
/// its new place, gives the video memory up.
#[test]
fn a_tile_follows_its_page_without_being_filled_again() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    unsafe {
        let Some(mut v) = Views::new(173) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let Some((mut pages, h)) = home_pages(1) else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (w, buf) = (v.w, v.buf.clone());
        let bytes = fill_tile(h, 70);
        map_pages_at(w, &[[0, 0, 1]], h, 1);
        v.ask(1);
        v.submit(&[]);
        assert!(v.gpu_bytes(&buf, 0, TILE) == bytes, "the page at its home");
        // its bytes copied to another place (as kernelx moves a page), and the tile follows
        let r = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(r != 0 && r % TILE == 0 && !VirtualAlloc(r as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::copy_nonoverlapping(h as *const u8, r as *mut u8, TILE);
        let e = &v.s.mapped[&w];
        let (pool, gen, sent) = (e.pool, e.gen, e.sent.clone());
        let (fills, followed) = (v.s.counts.fills, page_tiles()[1]);
        v.s.retarget(w, h, r, true);
        let e = &v.s.mapped[&w];
        assert_eq!((e.src, e.holes, e.pool, e.gen), (r, 0, pool, gen), "the link moves, the video memory stays");
        assert!(e.sent == sent, "and what was sent");
        assert_eq!(v.s.mirror_src[&w], r);
        assert!(!v.s.mirrors.contains_key(&h) && v.s.mirrors[&r] == vec![w]);
        assert!(v.s.fill.is_empty() && v.s.later.is_empty() && v.s.to_zero.range((w, 0)..(w + TILE, 0)).next().is_none(), "nothing cleared or filled");
        assert!(page_tiles()[1] > followed);
        v.s.retarget(w, h, r + TILE, true);
        assert_eq!(v.s.mirror_src[&w], r, "a tile linked elsewhere stays");

        // the new place's pages written (kernelx's known write): the same bytes, nothing sent
        let dirty: Vec<usize> = (0..PAGES_PER_TILE).map(|i| r + i * PAGE).collect();
        v.submit(&dirty);
        assert_eq!(v.s.counts.fills, fills, "no fill");
        assert!(v.s.mapped[&w].sent == sent, "nothing sent");
        // a chunk that differs goes up
        *((r + 3 * PAGE + 0x40) as *mut u64) ^= 0xFFFF;
        v.submit(&[r + 3 * PAGE]);
        assert!(v.s.mapped[&w].sent != sent);
        assert!(v.gpu_bytes(&buf, 0, TILE) == std::slice::from_raw_parts(r as *const u8, TILE), "the chunk written");
        // a copy back recorded before the move lands at the new place
        let back = [0x5Au8; 256];
        v.s.copy_back(back.as_ptr() as *mut u8, w + 0x200, 0, 256, gen, true);
        assert_eq!(std::slice::from_raw_parts((r + 0x200) as *const u8, 256), &back[..]);

        // a page never used: not committed at its new place, no video memory for it
        v.s.retarget(w, r, r + TILE, false);
        assert!(!v.s.mapped.contains_key(&w) && v.s.parked.contains_key(&w) && v.s.later.contains(&(w, r + TILE)));
        v.submit(&[]);
        assert!(!v.s.mapped.contains_key(&w) && v.s.mirror_src[&w] == r + TILE, "linked, with no video memory until its page is written");

        assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        v.take_remaps(1);
        assert_ne!(VirtualFree(r as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// A decommit of the CPU view under way – the state told, Windows not done yet – when a submit
/// asks Windows again about pages of it written before (the look reports them): they stay
/// holes and are not read, and a tile with no page left gets no video memory back. Before,
/// Windows still had them: the submit read them while they were freed, and kept them as
/// committed for good.
#[test]
fn pages_being_decommitted_stay_holes_for_a_submit() {
    unsafe {
        let Some(mut v) = Views::new(67) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(0, 2, 13);
        v.s.asks.extend([w, w + TILE]);
        v.submit(&[]);
        assert_eq!((v.s.mapped[&w].holes, v.s.mapped[&(w + TILE)].holes), (0, 0));
        // a page of the first tile and the whole second: the decommitter tells the state …
        let p = c + 3 * PAGE;
        let (one, shown) = freeing_begins(v.s.sources, p, PAGE);
        assert!(shown, "tiles show it");
        v.s.source_decommitted_in(p, PAGE);
        let (two, _) = freeing_begins(v.s.sources, c + TILE, TILE);
        v.s.source_decommitted_in(c + TILE, TILE);
        assert!(!v.s.mapped.contains_key(&(w + TILE)));
        // … a submit, with pages of both written before …
        v.submit(&[p, c + TILE + 2 * PAGE]);
        assert_eq!(v.s.mapped[&w].holes, 1 << 3, "Windows has the page still: a hole all the same");
        assert!(v.s.mapped[&w].sent[3].is_none(), "and not read");
        assert!(!v.s.mapped.contains_key(&(w + TILE)), "no page left: no video memory");
        // … then Windows
        assert_ne!(VirtualFree(p as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        freeing_ends(v.s.sources, one);
        assert_ne!(VirtualFree((c + TILE) as *mut c_void, TILE, MEM_DECOMMIT), 0);
        freeing_ends(v.s.sources, two);
        assert!(lock_sources(v.s.sources).freeing.is_empty());
        v.submit(&[p, c + TILE + 2 * PAGE]);
        assert_eq!(v.s.mapped[&w].holes, 1 << 3);
        assert!(!v.s.mapped.contains_key(&(w + TILE)));
    }
}

/// A tile asked for while a decommit of its CPU view is under way (nothing showed that memory
/// when the decommit began, so the state was not told): the pages being decommitted are holes
/// in it and are not read, and a decommit that begins once it is linked finds it. Before,
/// Windows had them still, and the submit filled the tile from them while they were freed.
#[test]
fn a_tile_linked_during_a_decommit_of_its_cpu_view_takes_those_pages_as_holes() {
    unsafe {
        let Some(mut v) = Views::new(71) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        v.write(0, 1, 17);
        let (span, shown) = freeing_begins(v.s.sources, c + 2 * PAGE, 2 * PAGE);
        assert!(!shown, "nothing shows it yet: the decommit does not wait for the state");
        v.s.asks.push(w);
        v.submit(&[]);
        assert_eq!(v.s.mapped[&w].holes, 0b1100);
        assert!(v.s.mapped[&w].sent[2].is_none() && v.s.mapped[&w].sent[3].is_none(), "not read");
        assert!(v.s.mapped[&w].sent[4].is_some(), "the rest went up");
        assert_ne!(VirtualFree((c + 2 * PAGE) as *mut c_void, 2 * PAGE, MEM_DECOMMIT), 0);
        freeing_ends(v.s.sources, span);
        let (span, shown) = freeing_begins(v.s.sources, c + 8 * PAGE, PAGE);
        assert!(shown, "linked: a decommit from here on tells the state");
        freeing_ends(v.s.sources, span);
    }
}

/// The pair of a tile asked for goes between its look up and its link (the CPU view released,
/// and its `forget_mirrors` found nothing linked): the tile is not linked, and decommits of
/// that memory do not wait for the state. Before, it stayed linked over memory that may be
/// given out anew.
#[test]
fn a_tile_whose_pair_went_before_its_link_is_left_out() {
    unsafe {
        let Some(mut v) = Views::new(73) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        v.write(0, 1, 19);
        v.s.asks.push(w);
        BEFORE_LINK.with(|f| f.set(Some(Box::new(move || crate::hle::kernelx::mirrors::released(c)))));
        v.s.map_mirrors();
        assert!(v.s.mirror_src.is_empty() && v.s.mirrors.is_empty() && !v.s.mapped.contains_key(&w));
        assert!(lock_sources(v.s.sources).runs.is_empty());
        assert_eq!(v.s.mirrored, 0);
    }
}

/// `source_decommit` and `source_release` hold the pages as being freed while Windows frees
/// them (the caller's call, whose result they return), and not after.
#[test]
fn a_decommit_of_cpu_memory_is_under_way_while_windows_does_it() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    unsafe {
        let a = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(a != 0);
        let under_way = |s: (usize, usize)| lock_sources(&SOURCES).freeing.contains(&s);
        let r = source_decommit(a + PAGE + 0x10, PAGE, || {
            assert!(under_way((a + PAGE, a + 3 * PAGE)), "the pages it touches");
            VirtualFree((a + PAGE) as *mut c_void, 2 * PAGE, MEM_DECOMMIT)
        });
        assert_ne!(r, 0);
        assert!(!under_way((a + PAGE, a + 3 * PAGE)));
        let r = source_release(a, TILE, || {
            assert!(under_way((a, a + TILE)));
            VirtualFree(a as *mut c_void, 0, MEM_RELEASE)
        });
        assert_ne!(r, 0);
        assert!(!under_way((a, a + TILE)));
    }
}

/// A CPU view that lies in a sparse window itself (a title's reservation of 64 KiB pages)
/// decommitted there: the tiles over it get the holes too, and a tile with no page left gives
/// its video memory back; the pages are held as being freed while Windows frees them
/// (`decommit`). Before, only the view's own tiles got them, and copies back, immediates and
/// scans through the tiles over it touched the decommitted pages.
#[test]
fn a_decommit_of_a_cpu_view_in_a_window_makes_holes_in_the_tiles_over_it() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    unsafe {
        let Some(mut v) = Views::new(79) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        let mut own: Option<ID3D12Resource> = None;
        v.dev.CreateReservedResource(&buffer_desc((79 * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut own).expect("CreateReservedResource");
        // (after the GPU view's window: a tile in both is the view's)
        v.s.windows.push((c, own.expect("reserved buffer")));
        v.commit(0, 1);
        v.s.commit_range(c, TILE);
        v.write(0, 1, 23);
        v.s.asks.push(w);
        v.submit(&[]);
        assert_eq!((v.s.mapped[&c].src, v.s.mapped[&w].src, v.s.mapped[&w].holes), (0, c, 0));
        v.s.decommit_range(c + 3 * PAGE, PAGE);
        assert_ne!(VirtualFree((c + 3 * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        assert_eq!(v.s.mapped[&c].holes, 1 << 3);
        assert_eq!(v.s.mapped[&w].holes, 1 << 3, "the tile over it has the hole too");
        assert!(v.s.mapped[&w].sent[3].is_none() && v.s.to_zero.contains(&(w + 3 * PAGE, PAGE)));
        v.s.decommit_range(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        assert!(!v.s.mapped.contains_key(&w) && v.s.parked.contains_key(&w), "no page left: its video memory goes back");
        assert_eq!(v.s.mirrored, 0);
        // (written before: the look reports it, and nothing reads it)
        v.submit(&[c + 5 * PAGE]);
        assert!(!v.s.mapped.contains_key(&w));

        let a = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(a != 0);
        let r = decommit(a, PAGE, || {
            assert!(lock_sources(&SOURCES).freeing.contains(&(a, a + PAGE)), "being freed while Windows does it");
            VirtualFree(a as *mut c_void, PAGE, MEM_DECOMMIT)
        });
        assert_ne!(r, 0);
        assert!(!lock_sources(&SOURCES).freeing.contains(&(a, a + PAGE)));
        assert_ne!(VirtualFree(a as *mut c_void, 0, MEM_RELEASE), 0);
    }
}

/// A copy back or an immediate recorded before the CPU memory a tile shows changed – a page
/// decommitted and committed again, or the tile shown over another CPU tile – lands nowhere:
/// the GPU's bytes were of the memory before. What is recorded now lands. Before, a copy
/// back compared only the CPU address and an immediate nothing, and the old bytes went into
/// the zero chunks of the new memory.
#[test]
fn a_copy_back_or_immediate_of_memory_since_changed_lands_nowhere() {
    unsafe {
        let Some(mut v) = Views::new(83) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.s.asks.extend([w, w + TILE]);
        v.submit(&[]);
        let (g0, g1) = (v.s.mapped[&w].gen, v.s.mapped[&(w + TILE)].gen);
        // a page of the first CPU tile decommitted, committed again and written in part: asked
        // again at the submit, it is no hole
        let p = c + 3 * PAGE;
        v.s.source_decommitted_in(p, PAGE);
        assert_ne!(VirtualFree(p as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        assert!(!VirtualAlloc(p as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        *(p as *mut u64) = 0x600D;
        v.submit(&[p]);
        assert_eq!(v.s.mapped[&w].holes, 0);
        let back = vec![0xABu8; 256];
        v.s.copy_back(back.as_ptr() as *mut u8, w + 3 * PAGE, 0, 256, g0, true);
        assert_eq!(*(p as *const u64), 0x600D);
        assert!(std::slice::from_raw_parts((p + 8) as *const u8, 248).iter().all(|&b| b == 0), "the GPU's old bytes do not land in the new memory");
        // the second tile shown over the first CPU tile: an immediate of before lands nowhere …
        v.s.drop_mirror(w + TILE);
        v.s.link_mirror(w + TILE, c);
        assert!(v.s.new_mirror(w + TILE, c, 0, MirrorForce::Asked));
        v.s.store_imm(w + TILE + 0x80, 0x1234_5678, 8, g1, c + TILE, true, 0);
        assert_eq!(*((c + 0x80) as *const u64), 0);
        // … one of now does
        v.s.store_imm(w + TILE + 0x80, 0x1234_5678, 8, v.s.mapped[&(w + TILE)].gen, c, true, 0);
        assert_eq!(*((c + 0x80) as *const u64), 0x1234_5678);
        // (a submission's immediates are recorded with the memory they are for)
        if v.s.rbq.is_some() {
            let title = v.title.clone();
            v.s.after_execute(&title, &[], &[(w + 0x100, 0x77, 8)]);
            assert_eq!(v.s.readbacks.lock().unwrap().imm_jobs.back().map(|j| j.writes[0].3), Some(v.s.mapped[&w].gen));
            let t = std::time::Instant::now();
            while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
                v.s.drain_readbacks(Drain::TitleDone);
                assert!(t.elapsed() < std::time::Duration::from_secs(5), "the immediate did not land");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(*((c + 0x100) as *const u64), 0x77);
        }
    }
}

/// A buffer placed over a tile of a GPU view at `mirror_cap` gets the tile all the same: it
/// maps its tiles once, and the window tile could get video memory later that the buffer
/// would not have. Before, it was left out of the buffer for good.
#[test]
fn a_buffer_placed_at_the_cap_gets_its_tiles() {
    unsafe {
        let Some(mut v) = Views::new(97) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(0, 2, 31);
        v.s.mirror_cap = 1;
        v.s.asks.push(w);
        v.s.map_mirrors();
        assert_eq!(v.s.mirrored, 1);
        let tiles = v.s.buffer_tiles(w + TILE, TILE);
        assert_eq!(tiles.iter().map(|t| t.0).collect::<Vec<_>>(), vec![w + TILE], "the buffer has its tile");
        assert_eq!(v.s.mapped[&(w + TILE)].src, c + TILE);
        assert_eq!((v.s.mirrored, v.s.counts.refused), (2, 0), "it counts");
        v.submit(&[]);
    }
}

/// A tile kept mapped for a placed buffer while its CPU tile was decommitted whole takes its
/// video memory back once the CPU tile is committed and written again, at `mirror_cap` too:
/// the memory is held already. Before, it was refused, and stayed mapped in the window and the
/// buffer with the old bytes while the new ones never went up.
#[test]
fn a_kept_tile_is_taken_back_at_the_cap() {
    unsafe {
        let Some(mut v) = Views::new(101) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(0, 2, 37);
        v.s.asks.extend([w, w + TILE]);
        v.submit(&[]);
        let pool = v.s.mapped[&w].pool;
        // (a placed buffer uses it)
        *v.s.pinned.entry(pool).or_default() += 1;
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        v.s.flush_parked();
        assert_eq!((v.s.kept.get(&w), v.s.mirrored), (Some(&pool), 1));
        v.s.mirror_cap = 1;
        v.commit(0, 1);
        v.write(0, 1, 41);
        v.s.mirror_writes(&[c + PAGE], PAGE);
        assert_eq!(v.s.mapped.get(&w).map(|e| e.pool), Some(pool), "taken back");
        assert_eq!((v.s.mirrored, v.s.counts.refused), (2, 0));
        assert!(v.s.fill.contains(&w));
        v.submit(&[c + PAGE]);
    }
}

/// A tile refused at `mirror_cap` gets video memory at a submit once there is room again,
/// filled with what its CPU view held (written once before, maybe never again); while there
/// is none, a write to its CPU tile does not ask Windows about it. Before, it waited for a
/// write after the room came back, and asked Windows at every write meanwhile.
#[test]
fn a_tile_refused_at_the_cap_gets_video_memory_when_there_is_room() {
    unsafe {
        let Some(mut v) = Views::new(103) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(0, 2, 43);
        // (the third CPU tile half committed: asked about, the rest takes a VirtualQuery)
        assert!(!VirtualAlloc((c + 2 * TILE) as *const c_void, 8 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_bytes((c + 2 * TILE) as *mut u8, 0x5A, 8 * PAGE);
        v.s.mirror_cap = 2;
        v.s.asks.extend([w, w + TILE, w + 2 * TILE]);
        v.submit(&[]);
        assert!(!v.s.mapped.contains_key(&(w + 2 * TILE)) && v.s.refused.contains(&(w + 2 * TILE)));
        let q0 = VIRTUAL_QUERIES.with(|n| n.get());
        v.submit(&[c + 2 * TILE]);
        assert_eq!(VIRTUAL_QUERIES.with(|n| n.get()), q0, "at the cap, Windows is not asked about it");
        assert!(!v.s.mapped.contains_key(&(w + 2 * TILE)));
        // room again (a CPU tile decommitted whole), and no write: it gets its video memory
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        assert_eq!(v.s.mirrored, 1);
        v.submit(&[]);
        assert_eq!(v.s.mapped.get(&(w + 2 * TILE)).map(|e| e.holes), Some(0xFF00));
        assert!(v.s.refused.is_empty() && v.s.mirrored == 2 && v.s.counts.refused == 1);
        assert!((0..8).all(|i| v.s.mapped[&(w + 2 * TILE)].sent[i].is_some()), "what the CPU view held went up");
    }
}

/// A tile that found no video memory is refused like one at the cap (not asked for again at
/// every ask), and gets it at a submit once there is some. Before, it was not even recorded:
/// it read zeros until its CPU tile was written again.
#[test]
fn a_tile_refused_for_want_of_video_memory_gets_it_later() {
    unsafe {
        let Some(mut v) = Views::new(107) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let w = v.w;
        v.commit(0, 1);
        v.write(0, 1, 47);
        // (as after a heap that could not be made)
        v.s.no_memory = Some(std::time::Instant::now());
        v.s.asks.push(w);
        v.submit(&[]);
        assert!(!v.s.mapped.contains_key(&w) && v.s.refused.contains(&w));
        assert_eq!(v.s.counts.refused, 1);
        v.s.no_memory = None;
        v.submit(&[]);
        assert!(v.s.mapped.contains_key(&w) && v.s.refused.is_empty());
        assert!(v.s.mapped[&w].sent.iter().all(|p| p.is_some()), "what the CPU view held went up");
    }
}
