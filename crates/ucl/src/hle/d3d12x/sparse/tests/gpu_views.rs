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
pub(super) unsafe fn fill_tile(at: usize, seed: u64) -> Vec<u8> {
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

/// Standalone D3D12 reserved-resource test: creates a 128 KiB reserved buffer with tile 0 mapped
/// and tile 1 unmapped (`NULL`), executes a minimal compute UAV write to both tile 0 and tile 1,
/// then maps tile 1 to a fresh zeroed heap tile and reads back both tiles to verify tile 0 keeps
/// the written pattern while tile 1 silently dropped the unmapped UAV write.
#[test]
fn reserved_buffer_unmapped_tile_drops_compute_uav_write_while_mapped_tile_keeps_it() {
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    };
    const HLSL: &str = "\
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store(0, 0x13572468u);
    dst.Store(4, 0xCAFEBABEu);
    dst.Store(65536, 0x13572468u);
    dst.Store(65540, 0xCAFEBABEu);
}
";
    let Ok(dxil) = crate::gpu::recomp::dxc::compile(HLSL, "main", "cs_6_6", &[]) else {
        return crate::gpu::recomp::runner::skip_test("DXC unavailable");
    };

    unsafe {
        let mut reserved: Option<ID3D12Resource> = None;
        if dev
            .CreateReservedResource(
                &buffer_desc(2 * TILE as u64),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
            .is_err()
        {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        }
        let reserved = reserved.expect("reserved buffer");

        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 2 * TILE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&heap_desc, &mut heap).expect("default heap");
        let heap = heap.expect("heap");

        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("queue");
        let alloc: ID3D12CommandAllocator =
            dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
            .expect("list");
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");

        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &param,
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut ser = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None)
            .expect("serialize RS");
        let ser = ser.expect("serialized RS");
        let rs: ID3D12RootSignature = dev
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(ser.GetBufferPointer() as *const u8, ser.GetBufferSize()),
            )
            .expect("CreateRootSignature");

        let mut cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr() as *const c_void,
                BytecodeLength: dxil.len(),
            },
            ..Default::default()
        };
        let pso_res: Result<ID3D12PipelineState, _> = dev.CreateComputePipelineState(&cdesc);
        std::mem::ManuallyDrop::drop(&mut cdesc.pRootSignature);
        let pso = pso_res.expect("CreateComputePipelineState");

        // Map tile 0 -> heap tile 0; leave tile 1 explicitly unmapped (`NULL`).
        let coord0 = D3D12_TILED_RESOURCE_COORDINATE { X: 0, ..Default::default() };
        let coord1 = D3D12_TILED_RESOURCE_COORDINATE { X: 1, ..Default::default() };
        let one_tile = D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() };
        let count1 = 1u32;
        let off0 = 0u32;
        let off1 = 1u32;
        let flag_none = D3D12_TILE_RANGE_FLAG_NONE;
        let flag_null = D3D12_TILE_RANGE_FLAG_NULL;
        queue.UpdateTileMappings(
            &reserved,
            1,
            Some(&coord0),
            Some(&one_tile),
            &heap,
            1,
            Some(&flag_none),
            Some(&off0),
            Some(&count1),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
        queue.UpdateTileMappings(
            &reserved,
            1,
            Some(&coord1),
            Some(&one_tile),
            None::<&ID3D12Heap>,
            1,
            Some(&flag_null),
            None,
            Some(&count1),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );

        // Execute compute shader writing both tile 0 (offset 0) and tile 1 (offset 65536).
        list.SetComputeRootSignature(&rs);
        list.SetPipelineState(&pso);
        list.SetComputeRootUnorderedAccessView(0, reserved.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);
        list.Close().expect("close dispatch list");
        let cmd: ID3D12CommandList = list.cast().expect("cast list");
        queue.ExecuteCommandLists(&[Some(cmd)]);
        queue.Signal(&fence, 1).expect("signal 1");
        crate::gpu::fence::wait(&fence, 1, &dev, None, 5000).expect("wait dispatch");

        // Now map tile 1 to fresh zeroed heap tile 1 and read back both tiles.
        queue.UpdateTileMappings(
            &reserved,
            1,
            Some(&coord1),
            Some(&one_tile),
            &heap,
            1,
            Some(&flag_none),
            Some(&off1),
            Some(&count1),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );

        let mut rb_desc = buffer_desc(2 * TILE as u64);
        rb_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        let mut readback: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &rb_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut readback,
        )
        .expect("readback buffer");
        let readback = readback.expect("readback");

        alloc.Reset().expect("reset alloc");
        list.Reset(&alloc, None::<&ID3D12PipelineState>).expect("reset list");
        list.CopyBufferRegion(&readback, 0, &reserved, 0, 2 * TILE as u64);
        list.Close().expect("close readback list");
        let cmd2: ID3D12CommandList = list.cast().expect("cast list 2");
        queue.ExecuteCommandLists(&[Some(cmd2)]);
        queue.Signal(&fence, 2).expect("signal 2");
        crate::gpu::fence::wait(&fence, 2, &dev, None, 5000).expect("wait readback");

        let mut ptr: *mut c_void = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut ptr)).expect("map readback");
        let words = std::slice::from_raw_parts(ptr as *const u32, (2 * TILE) / 4);
        let tile1_base = TILE / 4;
        assert_eq!(words[0], 0x1357_2468, "mapped tile 0 must retain written pattern dword 0");
        assert_eq!(words[1], 0xCAFE_BABE, "mapped tile 0 must retain written pattern dword 1");
        assert_eq!(words[tile1_base], 0, "unmapped tile 1 must drop compute UAV write dword 0");
        assert_eq!(words[tile1_base + 1], 0, "unmapped tile 1 must drop compute UAV write dword 1");
        readback.Unmap(0, None);
    }
}

/// Verifies always-on `gpu_written_refills` telemetry (first-map after unmapped write, cap-evict
/// reload, and mirror fill) and opt-in `UCL_GPU_WRITTEN_MIRROR_PIN=1` behavior (pin before submit,
/// commit on success, rollback on failure, eviction protection, partial-tile neighbor preservation,
/// stale CPU refill prevention, and clean generation retirement).
#[test]
fn gpu_written_mirror_refill_telemetry_pin_eviction_rollback_and_retirement() {
    struct PinEnvGuard(Option<bool>);
    impl Drop for PinEnvGuard {
        fn drop(&mut self) {
            TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.set(self.0));
        }
    }

    assert!(!parse_gpu_written_mirror_pin_enabled(None));
    assert!(!parse_gpu_written_mirror_pin_enabled(Some("0")));
    assert!(parse_gpu_written_mirror_pin_enabled(Some("1")));

    unsafe {
        let _guard = PinEnvGuard(TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.replace(Some(false))));
        assert!(!gpu_written_mirror_pin_enabled());

        let Some(mut v) = Views::new(109) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let (w, c) = (v.w, v.c);
        v.commit(0, 3);
        v.write(0, 3, 71);

        // 1. Default-OFF: Submit #1 maps tile 0 and records UAV write over tiles 0 and 1 (tile 1
        //    is unmapped on submit #1). First-map on writing submit #1 does NOT count as a refill.
        v.s.asks.push(w);
        let title = v.title.clone();
        let (out1, _) = v.s.before_execute_on_uma_with_writes(&title, &[], PAGE, None, &[(w, 2 * TILE)], &[]);
        assert_eq!(out1, PreparationOutcome::Ready);
        assert_eq!(v.s.free.mirror_gpu_writes.gpu_written_refills, 0);
        assert!(v.s.free.mirror_gpu_writes.seen_gpu_written.contains(&w));
        assert!(v.s.free.mirror_gpu_writes.seen_gpu_written.contains(&(w + TILE)));
        assert!(v.s.free.mirror_gpu_writes.pinned_committed.is_empty(), "default OFF must not pin");
        assert_eq!(v.s.free.mirror_gpu_writes.uav_tiles_requested, 2);
        assert_eq!(v.s.free.mirror_gpu_writes.uav_tiles_mapped, 1);
        assert_eq!(v.s.free.mirror_gpu_writes.uav_tiles_filled, 1);
        assert_eq!(v.s.free.mirror_gpu_writes.uav_tiles_ordered, 1);

        // First-map of previously GPU-written unmapped tile 1 increments `gpu_written_refills`.
        v.s.asks.push(w + TILE);
        let (out2, _) = v.s.before_execute_on_uma_with_writes(&title, &[], PAGE, None, &[], &[]);
        assert_eq!(out2, PreparationOutcome::Ready);
        assert_eq!(v.s.free.mirror_gpu_writes.gpu_written_refills, 1, "first-map after unmapped write must count");

        // Cap eviction under default-OFF evicts cold tile 0; reloading it counts `gpu_written_refills`.
        v.s.wait_for(v.s.value);
        v.s.diag.submits += 4;
        v.s.view_mirror_cap = 1;
        v.s.asks.push(w + 2 * TILE);
        let _ = v.s.before_execute_on_uma_with_writes(&title, &[], PAGE, None, &[], &[]);
        assert!(!v.s.mapped.contains_key(&w), "default-OFF must allow cold cap eviction of tile 0");
        v.s.view_mirror_cap = 0;
        v.s.asks.push(w);
        let _ = v.s.before_execute_on_uma_with_writes(&title, &[], PAGE, None, &[], &[]);
        assert_eq!(v.s.free.mirror_gpu_writes.gpu_written_refills, 2, "cap-evict reload must count");

        // 2. Opt-in `UCL_GPU_WRITTEN_MIRROR_PIN=1`:
        TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.set(Some(true)));
        assert!(gpu_written_mirror_pin_enabled());

        // Rollback on submit failure (`uploads_ordered = false` -> `ExecutedUntracked`):
        v.s.free.mirror_gpu_writes.retire_tile(w + 2 * TILE);
        v.s.mapped.get_mut(&(w + 2 * TILE)).unwrap().gpu_written = false;
        v.s.uploads_ordered = false;
        let (fail_out, _) = v.s.before_execute_on_uma_with_writes(
            &title,
            &[],
            PAGE,
            None,
            &[(w + 2 * TILE, TILE)],
            &[],
        );
        assert_eq!(fail_out, PreparationOutcome::ExecutedUntracked);
        assert!(
            !v.s.free.mirror_gpu_writes.is_pinned(w + 2 * TILE),
            "failed submit must roll back staged GPU-written pin"
        );
        assert!(
            !v.s.free.mirror_gpu_writes.seen_gpu_written.contains(&(w + 2 * TILE)),
            "failed submit must roll back seen_gpu_written"
        );
        assert!(
            !v.s.mapped[&(w + 2 * TILE)].gpu_written,
            "failed submit must roll back TileEntry::gpu_written"
        );
        v.s.uploads_ordered = true;

        // Commit pin on Ready submit for tile 0 and verify cold-cap eviction skips it.
        let (pin_out, _) = v.s.before_execute_on_uma_with_writes(&title, &[], PAGE, None, &[(w, TILE)], &[]);
        assert_eq!(pin_out, PreparationOutcome::Ready);
        assert!(v.s.free.mirror_gpu_writes.pinned_committed.contains_key(&w));
        assert!(v.s.free.mirror_gpu_writes.pinned_staged.is_empty());

        v.s.wait_for(v.s.value);
        v.s.diag.submits += 4;
        v.s.view_mirror_cap = 1;
        let _ = v.s.evict_cold_mirrors_to_cap(v.s.value);
        assert!(v.s.mapped.contains_key(&w), "pinned GPU-written mirror tile must resist cold cap eviction");
        assert!(!v.s.mapped.contains_key(&(w + 2 * TILE)), "unpinned cold mirror tile must still evict");
        v.s.view_mirror_cap = 0;

        // Stale whole-tile CPU refill prevention + partial-tile neighbor preservation:
        // Simulate GPU modifying dword 0 of tile 0 directly on the GPU, then CPU mutating a
        // partial-tile neighbor at page 2 (`c + 2 * PAGE`) while stale bytes remain at page 0.
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(256);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        v.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload");
        let up = up.expect("upload");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        *(p as *mut u32) = 0x55AA_9966;
        let alloc: ID3D12CommandAllocator = v.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            v.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&v.buf, 0, &up, 0, 256);
        list.Close().expect("close");
        title.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        let f: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        title.Signal(&f, 1).expect("signal");
        crate::gpu::fence::wait(&f, 1, &v.dev, None, 5000).expect("wait gpu write");

        // CPU updates neighbor page 2 while stale CPU bytes remain at page 0; clear `sent[0]` and
        // push `w` into `v.s.fill` so an unguarded refill WOULD clobber page 0 with stale CPU bytes.
        *((c + 2 * PAGE) as *mut u32) = 0x7788_1122;
        v.s.mapped.get_mut(&w).unwrap().sent[0] = None;
        v.s.fill.push(w);
        let prevented_before = v.s.free.mirror_gpu_writes.gpu_written_refills_prevented;
        let (out_keep, _) = v.s.before_execute_on_uma_with_writes(&title, &[c + 2 * PAGE], PAGE, None, &[], &[]);
        assert_eq!(out_keep, PreparationOutcome::Ready);
        assert_eq!(
            v.s.free.mirror_gpu_writes.gpu_written_refills_prevented,
            prevented_before + 1,
            "pinned GPU-written mirror tile must suppress stale whole-tile CPU refill"
        );
        v.s.wait_for(v.s.value);
        let buf = v.buf.clone();
        let gpu_tile0 = v.gpu_bytes(&buf, 0, TILE);
        let gpu_word0 = u32::from_le_bytes(gpu_tile0[0..4].try_into().unwrap());
        let gpu_neighbor = u32::from_le_bytes(gpu_tile0[2 * PAGE..2 * PAGE + 4].try_into().unwrap());
        assert_eq!(gpu_word0, 0x55AA_9966, "GPU-written data at page 0 must survive without stale CPU overwrite");
        assert_eq!(gpu_neighbor, 0x7788_1122, "partial-tile neighbor CPU write at page 2 must still reach GPU");

        // Generation retirement (`source_decommitted_in` whole tile) cleanly clears pin and seen mark.
        v.s.source_decommitted_in(c, TILE);
        assert!(!v.s.free.mirror_gpu_writes.is_pinned(w), "whole-tile decommit must unpin");
        assert!(!v.s.free.mirror_gpu_writes.seen_gpu_written.contains(&w), "whole-tile decommit must clear seen mark");
    }
}

/// Verifies Direct-L0 mirror allocation (`UCL_SPARSE_L0_MIGRATE=1`, default OFF): allocates cold
/// non-GPU-written `MirrorForce::Asked` tiles in `L0` under local pressure + host headroom while
/// keeping default-OFF, `MirrorForce::Buffer`, and GPU-written tiles strictly in `L1`.
#[test]
fn direct_l0_mirror_allocation_gated_and_excludes_buffers_and_gpu_written() {
    struct L0EnvGuard {
        prev_l0: Option<bool>,
        prev_allow: bool,
    }
    impl Drop for L0EnvGuard {
        fn drop(&mut self) {
            TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(self.prev_l0));
            TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.set(self.prev_allow));
        }
    }

    unsafe {
        let _guard = L0EnvGuard {
            prev_l0: TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.replace(Some(false))),
            prev_allow: TEST_ALLOW_L0_MIGRATE_HEAP.with(|c| c.replace(true)),
        };
        let _pressure = crate::hle::d3d12x::vram::set_test_local_pressure(true);

        let Some(mut v) = Views::new(113) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let w = v.w;
        v.commit(0, 4);
        v.write(0, 4, 83);

        // 1. Default-OFF (`UCL_SPARSE_L0_MIGRATE=0`): `MirrorForce::Asked` allocates in L1.
        v.s.asks.push(w);
        v.submit(&[]);
        let p0 = v.s.mapped[&w].pool.0 as usize;
        assert!(v.s.free.is_l1(p0), "default-OFF must allocate mirror tile in L1");
        assert_eq!(v.s.free.direct_l0_mirror_tiles, 0);

        // 2. Opt-in ON (`UCL_SPARSE_L0_MIGRATE=1`) under pressure: cold `MirrorForce::Asked`
        //    allocates directly in L0.
        TEST_SPARSE_L0_MIGRATE_OVERRIDE.with(|c| c.set(Some(true)));
        v.s.asks.push(w + TILE);
        v.submit(&[]);
        let p1 = v.s.mapped[&(w + TILE)].pool.0 as usize;
        assert!(v.s.free.is_l0(p1), "opt-in Direct-L0 must place cold MirrorForce::Asked tile in L0");
        assert_eq!(v.s.free.direct_l0_mirror_tiles, 1);

        // 3. `MirrorForce::Buffer` (`buffer_tiles`) stays strictly in L1.
        let buf_tiles = v.s.buffer_tiles(w + 2 * TILE, TILE);
        assert_eq!(buf_tiles.len(), 1);
        let p2 = buf_tiles[0].1 .0 as usize;
        assert!(v.s.free.is_l1(p2), "placed buffer mirror tile must stay in L1");

        // 4. Previously GPU-written mirror tile stays strictly in L1 even for `MirrorForce::Asked`.
        v.s.free.mirror_gpu_writes.seen_gpu_written.insert(w + 3 * TILE);
        v.s.asks.push(w + 3 * TILE);
        v.submit(&[]);
        let p3 = v.s.mapped[&(w + 3 * TILE)].pool.0 as usize;
        assert!(v.s.free.is_l1(p3), "GPU-written mirror tile must stay in L1");
    }
}
