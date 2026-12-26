use super::*;

/// The tiles of a GPU view are read and written at the CPU view they show, never at their own
/// addresses (reserved with no access, as the title's are: a touch faults): the uploads'
/// sources are in one piece only as far as the CPU view is, and immediates and copies back
/// land in the CPU view. Before, the scan and the copies read the window's own addresses.
#[test]
fn a_mirrored_tile_is_read_and_written_at_its_cpu_view() {
    unsafe {
        let Some(mut v) = Views::new(37) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 5);
        v.write(0, 5, 1);
        v.s.asks.extend((0..4).map(|k| w + k * TILE));
        v.s.map_mirrors();
        for k in 0..4 {
            let e = &v.s.mapped[&(w + k * TILE)];
            assert_eq!((e.src, e.holes), (c + k * TILE, 0), "tile {k} shows its CPU tile");
        }
        assert_eq!(v.s.mirrored, 4);
        assert!(v.s.runs.is_empty() && runs_of(&v.s).is_empty(), "the view's own addresses are no CPU memory");
        // the CPU bytes of a run over the tiles are in one piece …
        assert_eq!(v.s.cpu_span(w + 0x100, 3 * TILE), (c + 0x100, 3 * TILE));
        // … up to a tile shown over another part of the CPU view …
        v.s.mapped.get_mut(&(w + 2 * TILE)).unwrap().src = c + 4 * TILE;
        assert_eq!(v.s.cpu_span(w + 0x100, 3 * TILE), (c + 0x100, 2 * TILE - 0x100));
        assert_eq!(v.s.cpu_span(w + 2 * TILE + 0x40, 0x80), (c + 4 * TILE + 0x40, 0x80));
        v.s.mapped.get_mut(&(w + 2 * TILE)).unwrap().src = c + 2 * TILE;
        // … or to one of the window's own (the one after the 4th has nothing: its address is
        // its own)
        assert_eq!(v.s.cpu_span(w + 3 * TILE, 2 * TILE), (c + 3 * TILE, TILE));

        // filled whole from the CPU view at the next submit
        v.submit(&[]);
        assert!(v.s.fill.is_empty());
        assert!(v.s.mapped[&w].sent.iter().all(|p| p.is_some()), "every page written went up");
        // an immediate of the GPU lands in the CPU view, and stays sent
        let gen = |s: &State, t: usize| s.mapped[&t].gen;
        v.s.store_imm(w + 2 * TILE + 0x40, 0x1122_3344_5566_7788, 8, gen(&v.s, w + 2 * TILE), c + 2 * TILE, true, 0);
        assert_eq!(*((c + 2 * TILE + 0x40) as *const u64), 0x1122_3344_5566_7788);
        v.s.store_imm(w + 2 * TILE + 0x48, 0xAABB_CCDD, 4, gen(&v.s, w + 2 * TILE), c + 2 * TILE, true, 0);
        assert_eq!(*((c + 2 * TILE + 0x48) as *const u32), 0xAABB_CCDD);
        assert!(v.s.chunk_clean(w + 2 * TILE + 0x40), "what landed is what the GPU has: not sent again");
        // so does a copy back …
        let back: Vec<u8> = (0..256u32).map(|i| i as u8 ^ 0x5A).collect();
        v.s.copy_back(back.as_ptr() as *mut u8, w + 3 * TILE + 0x200, 0, 256, gen(&v.s, w + 3 * TILE), true);
        assert_eq!(std::slice::from_raw_parts((c + 3 * TILE + 0x200) as *const u8, 256), &back[..]);
        // … but one recorded while the tile showed another part of the CPU view
        let before = gen(&v.s, w + TILE);
        v.s.drop_mirror(w + TILE);
        v.s.link_mirror(w + TILE, c + 4 * TILE);
        assert!(v.s.new_mirror(w + TILE, c + 4 * TILE, 0, MirrorForce::Asked));
        let tile = v.cpu_tile(4);
        v.s.copy_back(back.as_ptr() as *mut u8, w + TILE, 0, 256, before, true);
        assert_eq!(v.cpu_tile(4), tile, "a copy back of what the tile showed before is left out");
    }
}

/// What the title's CPU writes has to reach the tiles over it: the watched ranges are the CPU
/// tiles (one with no committed page yet too: a write there gives its tile video memory),
/// never the GPU view's own addresses. Forgotten, the tiles give their video memory back.
#[test]
fn the_watch_ranges_of_mirrored_tiles_are_their_cpu_views() {
    unsafe {
        let Some(mut v) = Views::new(41) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(0, 2, 2);
        v.s.asks.extend((0..3).map(|k| w + k * TILE));
        let gen = mapped_gen();
        v.s.map_mirrors();
        assert!(mapped_gen() > gen, "readers of the ranges see them changed");
        assert_eq!(v.s.watched_ranges(), vec![(c, c + 3 * TILE)]);
        assert!(!v.s.mapped.contains_key(&(w + 2 * TILE)), "no committed page: no video memory yet");
        assert_eq!(v.s.mirrors[&(c + 2 * TILE)], vec![w + 2 * TILE]);
        assert_eq!(v.s.mirrored, 2);
        let gen = mapped_gen();
        v.s.forget_mirrors_in(c, c + 41 * TILE);
        assert!(mapped_gen() > gen);
        assert!(v.s.watched_ranges().is_empty() && v.s.mirrors.is_empty() && v.s.mirror_src.is_empty());
        assert_eq!(v.s.mirrored, 0);
        assert!(v.s.parked.contains_key(&w) && v.s.parked.contains_key(&(w + TILE)), "their video memory goes back");
        v.submit(&[]);
    }
}

/// The CPU view decommitted under a tile (told before Windows does it): its pages are holes,
/// cleared on the GPU and not read again (a read would fault); a page written once committed
/// again is one no more (a lazily committed page of the view). A tile with no committed page
/// left gives its video memory back, and gets it again when its CPU tile is written.
#[test]
fn a_decommit_of_the_cpu_view_makes_holes_and_parks_the_tile() {
    unsafe {
        let Some(mut v) = Views::new(43) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        v.write(0, 1, 3);
        // the second tile: its first 8 pages committed, the rest not yet
        assert!(!VirtualAlloc((c + TILE) as *const c_void, 8 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_bytes((c + TILE) as *mut u8, 0x3C, 8 * PAGE);
        v.s.asks.extend([w, w + TILE]);
        v.s.map_mirrors();
        assert_eq!(v.s.mapped[&(w + TILE)].holes, 0xFF00);
        v.submit(&[]);
        assert!(v.s.mapped[&w].sent[3].is_some());

        v.s.source_decommitted_in(c + 3 * PAGE, PAGE);
        assert_ne!(VirtualFree((c + 3 * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        assert_eq!(v.s.mapped[&w].holes, 1 << 3);
        assert!(v.s.mapped[&w].sent[3].is_none(), "the GPU holds zeros there");
        assert!(v.s.to_zero.contains(&(w + 3 * PAGE, PAGE)));
        // written before the decommit (the look reports it): asked again, still a hole, not read
        v.submit(&[c + 3 * PAGE]);
        assert_eq!((v.s.mapped[&w].holes, v.s.counts.rechecks), (1 << 3, 1));
        // a page of the second tile committed on its first write: no hole from that submit on
        assert!(!VirtualAlloc((c + TILE + 9 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        *((c + TILE + 9 * PAGE + 0x80) as *mut u32) = 0x600D_F00D;
        v.submit(&[c + TILE + 9 * PAGE]);
        assert_eq!(v.s.mapped[&(w + TILE)].holes, 0xFF00 & !(1 << 9));
        assert!(v.s.mapped[&(w + TILE)].sent[9].is_some(), "and it went up");

        // the first tile decommitted whole: parked, still wanted over its CPU tile
        let pool = v.s.mapped[&w].pool;
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        assert!(!v.s.mapped.contains_key(&w));
        assert_eq!(v.s.parked.get(&w), Some(&pool));
        assert_eq!((v.s.mirrored, v.s.counts.given_back), (1, 1));
        assert_eq!(v.s.mirrors[&c], vec![w]);
        // committed and written again: back from parked, filled whole at the submit
        v.commit(0, 1);
        *((c + 5 * PAGE) as *mut u8) = 1;
        v.s.mirror_writes(&[c + 5 * PAGE], PAGE);
        assert_eq!((v.s.mapped[&w].pool, v.s.mapped[&w].holes), (pool, 0));
        assert!(v.s.fill.contains(&w) && v.s.to_zero.contains(&(w, TILE)));
        assert_eq!(v.s.mirrored, 2);
        v.submit(&[c + 5 * PAGE]);
        assert!(v.s.fill.is_empty() && v.s.mapped[&w].sent[5].is_some());
    }
}

/// `map_mirror` is called while the title records, on any thread: it does not wait for the
/// state (held by a submit around its D3D12 calls), and asks for each tile once.
#[test]
fn map_mirror_does_not_wait_for_the_state() {
    // (an address nothing reserves: only the asking is looked at)
    const AT: usize = 0x7ff3_0000_0000;
    let asked = returns_while_the_state_is_held(|| {
        assert_eq!(map_mirror(AT + 0x10, 2 * TILE), 3, "three tiles queued");
        assert_eq!(map_mirror(AT + TILE, 3 * TILE), 1, "the fourth alone is new");
        assert_eq!(map_mirror(AT + 0x20, 0x100), 0, "a range in tiles asked for queues none");
        // (with the state held no submit takes them)
        let asks = MIRROR_ASKS.lock().unwrap();
        for k in 0..4 {
            assert_eq!(asks.iter().filter(|&&t| t == AT + k * TILE).count(), 1, "tile {k} is asked for once");
        }
    });
    assert!(asked, "map_mirror waited for the sparse state's lock");
    // (other tests forget tiles too: the count only goes up)
    let before = mirror_asks_forgotten();
    forget_mirrors(AT, 4 * TILE);
    assert!(!MIRROR_ASKED.contains(AT) && !MIRROR_ASKS.lock().unwrap().contains(&AT), "forgotten tiles may be asked for again");
    assert!(mirror_asks_forgotten() >= before + 4, "whoever remembers having asked for them is told");
}

/// A thread asks for a tile while `forget_mirrors` forgets it: once the forget is done the
/// tile is queued or may be asked for again, and the thread is told to. Before, the asked set
/// lost the tile first, the ask in between queued it anew and the queue lost it after: asked
/// for, in no queue, never mapped (the GPU read zeros there).
#[test]
fn a_tile_asked_for_while_it_is_forgotten_is_not_lost() {
    // (an address nothing reserves: only the asking is looked at)
    const AT: usize = 0x7ff3_0010_0000;
    assert_eq!(map_mirror(AT, TILE), 1);
    let between = std::rc::Rc::new(std::cell::Cell::new(None));
    let b = between.clone();
    BETWEEN_FORGETS.with(|f| f.set(Some(Box::new(move || b.set(Some(map_mirror(AT, TILE)))))));
    let (counted, before) = (ASKS_FORGOTTEN.with(|n| n.get()), mirror_asks_forgotten());
    forget_mirrors(AT, TILE);
    assert_eq!(between.get(), Some(0), "asked for in between: still asked for, not queued anew");
    assert_eq!(ASKS_FORGOTTEN.with(|n| n.get()), counted + 1, "the forget after it is counted");
    assert!(mirror_asks_forgotten() > before);
    let queued = MIRROR_ASKS.lock().unwrap().contains(&AT);
    assert!(!MIRROR_ASKED.contains(AT) || queued, "asked for and in no queue: never mapped");
    assert_eq!(map_mirror(AT, TILE), 1, "asked for again: queued");
    forget_mirrors(AT, TILE);
}

/// An asked tile that `take_asks` leaves out (no pair: here past the GPU view's span) leaves
/// the asked set uncounted, and may be asked for again. Counted, an address bound at every
/// draw emptied every thread's memory of its asks at every submit, and every thread asked
/// again.
#[test]
fn an_ask_left_out_is_not_counted_and_may_be_asked_for_again() {
    unsafe {
        let Some(mut v) = Views::new(127) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let g = v.w + 127 * TILE;
        assert_eq!(cpu_of(g), g, "no pair past the views");
        assert_eq!(map_mirror(g + 0x40, 0x100), 1);
        // (taken by the test's state as a submit takes them; other tests' asks stay queued)
        MIRROR_ASKS.lock().unwrap().retain(|&t| t != g);
        v.s.asks.push(g);
        let counted = ASKS_FORGOTTEN.with(|n| n.get());
        v.s.map_mirrors();
        assert!(v.s.asks.is_empty() && v.s.mirror_src.is_empty() && !v.s.mapped.contains_key(&g), "left out");
        assert_eq!(ASKS_FORGOTTEN.with(|n| n.get()), counted, "not counted");
        assert_eq!(map_mirror(g, TILE), 1, "asked for again");
        MIRROR_ASKS.lock().unwrap().retain(|&t| t != g);
        MIRROR_ASKED.remove(g);
    }
}

/// The log's view demand keeps the furthest tile asked for in each window, also past the
/// window's buffer, and counts the asks past it. The tile that ends at the cap is not past it.
#[test]
fn view_demand_counts_asks_past_a_windows_buffer() {
    let d = super::super::mirrors::ViewDemand::new();
    assert_eq!(d.line(|_| 0), None, "nothing asked for");
    let cap = 2048usize << 20;
    d.note(5, cap - TILE, cap);
    d.note(4, 100 << 20, 4096 << 20);
    assert_eq!(
        d.line(|k| if k == 5 { cap } else { 4096 << 20 }).as_deref(),
        Some("sparse view demand: v4 asked_end=101M/4096M past_cap=0 blocks_2M=1 parts_64M=1, v5 asked_end=2048M/2048M past_cap=0 blocks_2M=1 parts_64M=1")
    );
    d.note(5, cap, cap);
    d.note(5, 3000 << 20, cap);
    d.note(5, 0, cap);
    let line = d.line(|_| cap).unwrap();
    assert!(line.contains("v5 asked_end=3001M/2048M past_cap=2 blocks_2M=4 parts_64M=4"), "{line}");
    // the same block again, the next one, and one in the other half of the same 128 MiB
    for off in [TILE, 2 << 20, 64 << 20] {
        d.note(5, off, cap);
    }
    let line = d.line(|_| cap).unwrap();
    assert!(line.contains("blocks_2M=6 parts_64M=5"), "{line}");
}

/// An ask a submit took that `forget_mirrors_in` drops (its CPU view forgotten) may be asked
/// for again, and the threads that remember asking for it are told. Before, it stayed in the
/// asked set: asked for again, it was not queued.
#[test]
fn an_ask_dropped_by_a_forget_may_be_asked_for_again() {
    unsafe {
        let Some(mut v) = Views::new(131) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        assert_eq!(map_mirror(w + 0x40, 0x100), 1);
        MIRROR_ASKS.lock().unwrap().retain(|&t| t != w);
        v.s.asks.push(w);
        let (counted, before) = (ASKS_FORGOTTEN.with(|n| n.get()), mirror_asks_forgotten());
        v.s.forget_mirrors_in(c, c + TILE);
        assert!(v.s.asks.is_empty(), "the ask over the CPU tile forgotten goes");
        assert_eq!(ASKS_FORGOTTEN.with(|n| n.get()), counted + 1, "and is counted");
        assert!(mirror_asks_forgotten() > before);
        assert_eq!(map_mirror(w, TILE), 1, "asked for again");
        MIRROR_ASKS.lock().unwrap().retain(|&t| t != w);
        MIRROR_ASKED.remove(w);
    }
}

/// Past `mirror_cap` tiles over CPU views get no video memory (counted once each); room
/// comes back when a CPU tile is decommitted whole, and a refused tile gets it when its CPU
/// tile is written.
#[test]
fn mirrored_tiles_stop_at_the_cap() {
    unsafe {
        let Some(mut v) = Views::new(47) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 4);
        v.write(0, 4, 5);
        v.s.mirror_cap = 2;
        v.s.asks.extend((0..4).map(|k| w + k * TILE));
        v.s.map_mirrors();
        assert_eq!(v.s.mirrored, 2);
        assert!(v.s.mapped.contains_key(&w) && v.s.mapped.contains_key(&(w + TILE)));
        assert!(!v.s.mapped.contains_key(&(w + 2 * TILE)) && !v.s.mapped.contains_key(&(w + 3 * TILE)));
        assert_eq!(v.s.counts.refused, 2);
        assert_eq!(v.s.mirror_src.len(), 4, "the refused ones are still wanted");
        v.s.mirror_writes(&[c + 2 * TILE], PAGE);
        assert_eq!((v.s.mirrored, v.s.counts.refused), (2, 2), "refused again, counted once");
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        assert_eq!(v.s.mirrored, 1);
        v.s.mirror_writes(&[c + 2 * TILE + PAGE], PAGE);
        assert!(v.s.mapped.contains_key(&(w + 2 * TILE)), "room again: written, it gets video memory");
        assert_eq!((v.s.mirrored, v.s.counts.refused, v.s.refused.len()), (2, 2, 1));
        v.submit(&[c + 2 * TILE + PAGE]);
    }
}

/// The holes of a CPU view's tiles are asked of Windows once for each region of pages in one
/// state, not once a tile: VirtualQuery walks a region to its end, and a call a tile over a
/// long committed range took the square of its length. They are what `query_tile_holes` says.
#[test]
fn the_holes_of_a_cpu_view_take_a_query_a_region() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    const TILES: usize = 64;
    unsafe {
        let c = VirtualAlloc(std::ptr::null(), TILES * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(c != 0 && !VirtualAlloc(c as *const c_void, TILES * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        // (pages never touched are not in the working set: VirtualQuery answers for them)
        assert_ne!(VirtualFree((c + 10 * TILE + 5 * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
        *((c + 20 * TILE) as *mut u8) = 1;
        let tiles: Vec<usize> = (0..TILES).map(|k| c + k * TILE).collect();
        let q0 = VIRTUAL_QUERIES.with(|n| n.get());
        let holes = source_holes(&tiles);
        let queries = VIRTUAL_QUERIES.with(|n| n.get()) - q0;
        for (k, &t) in tiles.iter().enumerate() {
            assert_eq!(holes[k], query_tile_holes(t), "tile {k}");
        }
        assert_eq!(holes[10], 1 << 5);
        assert!(queries <= 3, "{queries} VirtualQuery calls for {TILES} tiles in 3 regions");
        assert_ne!(VirtualFree(c as *mut c_void, 0, MEM_RELEASE), 0);
    }
}
