use super::*;

/// The title's bytes outside the coherent window are read as `read_committed` reads them (the
/// pages that are not committed as zeros, never what an earlier read on the thread left);
/// inside it they are used where they are.
#[test]
fn title_bytes_are_copied_outside_the_coherent_window() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        assert!(!VirtualAlloc(base as *const c_void, 3 << 12, MEM_COMMIT, PAGE_READWRITE).is_null());
        for page in 0..3usize {
            std::ptr::write_bytes((base + (page << 12)) as *mut u8, 0xA0 + page as u8, 1 << 12);
        }
        with_title_bytes(base, 3 << 12, |b| {
            assert_ne!(b.as_ptr() as usize, base, "memory outside the coherent window is not read in place");
            assert_eq!(b, &read_committed(base, 3 << 12)[..]);
            assert!((0..3usize).all(|p| b[p << 12..(p + 1) << 12].iter().all(|&x| x == 0xA0 + p as u8)));
        });
        VirtualFree((base + (1 << 12)) as *mut c_void, 1 << 12, MEM_DECOMMIT);
        // the hole reads as zeros, not as the page the last (as large) read copied
        with_title_bytes(base, 3 << 12, |b| {
            assert_eq!(b, &read_committed(base, 3 << 12)[..]);
            assert!(b[..1 << 12].iter().all(|&x| x == 0xA0) && b[1 << 12..2 << 12].iter().all(|&x| x == 0) && b[2 << 12..].iter().all(|&x| x == 0xA2));
        });
        // a shorter read after a longer one: its hole too, and only its length
        with_title_bytes(base + (1 << 12), 1 << 12, |b| assert!(b.len() == 1 << 12 && b.iter().all(|&x| x == 0)));
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        // a read of more than `TITLE_BYTES_KEPT` does not stay with the thread
        let big = (65 << 20) + 1;
        let at = VirtualAlloc(std::ptr::null(), big, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        if at != 0 {
            std::ptr::write_bytes(at as *mut u8, 0x6D, big);
            with_title_bytes(at, big, |b| assert!(b.len() == big && b.iter().all(|&x| x == 0x6D)));
            assert!(TITLE_BYTES.with(|b| b.borrow().capacity()) <= TITLE_BYTES_KEPT, "the buffer of a large read is let go");
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
        }
    }
    let Some(u) = crate::gpu::uma::get() else { return println!("title_bytes_are_copied_outside_the_coherent_window: no UMA, in-place read not checked") };
    let Some(p) = u.committed_window().and_then(|k| u.alloc_in(k, 1 << 16, 1 << 16)) else {
        return println!("title_bytes_are_copied_outside_the_coherent_window: no coherent window, in-place read not checked");
    };
    unsafe {
        std::ptr::write_bytes(p, 0x5C, 1 << 16);
        with_title_bytes(p as usize, 1 << 16, |b| {
            assert_eq!(b.as_ptr(), p as *const u8, "the coherent window is read in place");
            assert!(b.len() == 1 << 16 && b.iter().all(|&x| x == 0x5C));
        });
    }
    u.free(p as usize);
}

/// Only the wanted parts of the watched regions are scanned, merged, one region each.
#[test]
fn watch_ranges_clip_and_merge() {
    let regions = [(0x10000, 0x10000), (0x40000, 0x10000), (0x1000_0000, 0x1000_0000)];
    let wanted = vec![(0x12000, 0x13000), (0x11000, 0x12800), (0x1F000, 0x41000), (0x60000, 0x61000)];
    assert_eq!(watch_ranges(&regions, wanted), vec![(0x11000, 0xF000), (0x40000, 0x10000)]);
    // ranges a gap of under WATCH_GAP apart: one scan; further apart: two
    let wanted = vec![(0x1000_0000, 0x1000_1000), (0x1008_0000, 0x1008_1000), (0x1100_0000, 0x1100_1000), (0x1800_0000, 0x1800_1000)];
    assert_eq!(watch_ranges(&regions, wanted), vec![(0x1000_0000, 0x8_1000), (0x1100_0000, 0x1000), (0x1800_0000, 0x1000)]);
    // a merged range over two regions: a piece in each, whatever order the regions come in
    let regions = [(0x40000, 0x10000), (0x10000, 0x10000)];
    assert_eq!(watch_ranges(&regions, vec![(0x18000, 0x48000)]), vec![(0x18000, 0x8000), (0x40000, 0x8000)]);
    // a region between two merged ranges, and one past them all
    let regions = [(0x2000_0000, 0x10_0000), (0x9000_0000, 0x1000)];
    assert_eq!(watch_ranges(&regions, vec![(0x1000_0000, 0x1000_1000), (0x2008_0000, 0x2009_0000)]), vec![(0x2008_0000, 0x1_0000)]);
}

#[test]
fn watch_ranges_merge_at_the_gap_limit_and_split_past_it() {
    let base = 0x1000_0000usize;
    let regions = [(base, 4 * WATCH_GAP)];
    let first = (base, base + 0x1000);
    let at_limit = (first.1 + WATCH_GAP, first.1 + WATCH_GAP + 0x1000);
    assert_eq!(watch_ranges(&regions, vec![at_limit, first]), vec![(base, 2 * 0x1000 + WATCH_GAP)]);

    let past_limit = (first.1 + WATCH_GAP + 1, first.1 + WATCH_GAP + 0x1001);
    assert_eq!(watch_ranges(&regions, vec![past_limit, first]), vec![(base, 0x1000), (past_limit.0, 0x1000)]);
}

#[test]
fn watch_ranges_are_sorted_disjoint_in_region_and_cover_every_wanted_part() {
    let regions = [(0x4000_0000usize, 0x100_0000usize), (0x1000_0000, 0x200_0000), (0x8000_0000, 0x20_0000)];
    let wanted = vec![
        (0x0FFF_F000, 0x1000_2000),
        (0x1008_0000, 0x1008_1000),
        (0x11FF_F000, 0x1200_1000),
        (0x4000_8000, 0x4000_A000),
        (0x40FF_F000, 0x4100_1000),
        (0x8008_0000, 0x8008_1000),
        (0xA000_0000, 0xA000_1000),
    ];
    let ranges = watch_ranges(&regions, wanted.clone());

    assert!(ranges.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "ranges must be sorted and disjoint: {ranges:x?}");
    for &(base, size) in &ranges {
        let end = base + size;
        assert!(size > 0 && regions.iter().any(|&(rbase, rsize)| rbase <= base && end <= rbase + rsize), "range {base:#x}..{end:#x} is outside one allocation");
    }
    for &(start, end) in &wanted {
        for &(rbase, rsize) in &regions {
            let (lo, hi) = (start.max(rbase), end.min(rbase + rsize));
            if lo < hi {
                assert!(ranges.iter().any(|&(base, size)| base <= lo && hi <= base + size), "wanted part {lo:#x}..{hi:#x} is not covered");
            }
        }
    }
}

#[test]
fn budgeted_watch_ranges_merge_exact_spans_by_smallest_gap() {
    let regions = [(100, 100)];
    let wanted = vec![(165, 175), (150, 160), (120, 130), (100, 110), (135, 145), (108, 120)];
    assert_eq!(plan_watch_ranges(&regions, wanted.clone(), usize::MAX), vec![(100, 30), (135, 10), (150, 10), (165, 10)]);
    assert_eq!(plan_watch_ranges(&regions, wanted.clone(), 3), vec![(100, 45), (150, 10), (165, 10)], "equal gaps choose the lower address");
    assert_eq!(plan_watch_ranges(&regions, wanted.into_iter().rev().collect(), 2), vec![(100, 60), (165, 10)], "input order does not change the selected gaps");
}

#[test]
fn budgeted_watch_ranges_do_not_bridge_allocations_or_invalid_regions() {
    let regions = [(100, 20), (120, 20), (usize::MAX - 4, 8), (200, 0)];
    let wanted = vec![(105, 135), (usize::MAX - 3, usize::MAX), (200, 210)];
    assert_eq!(plan_watch_ranges(&regions, wanted, 0), vec![(105, 15), (120, 15)], "zero target cannot merge two allocations");
}

#[test]
fn watched_texture_span_rejects_size_and_rounding_overflow() {
    assert_eq!(watched_texture_span(0x1234, 1), Some((0x1000, 0x2000)));
    assert_eq!(watched_texture_span(0x1234, 0), None);
    assert_eq!(watched_texture_span(usize::MAX - 0xFFF, 0x1000), None);
    assert_eq!(watched_texture_span(usize::MAX - 0x800, 1), None);
}

#[test]
fn texture_upload_selection_preserves_flag_and_page_boundaries() {
    const PAGE: usize = 0x1000;
    let dirty = [0x1000usize, 0x4000];
    for cpu_backed in [false, true] {
        for pending in [false, true] {
            for gpu_written in [false, true] {
                let selected = texture_needs_upload(cpu_backed, pending, gpu_written, || {
                    let i = dirty.partition_point(|&p| p + PAGE <= 0x1800);
                    dirty.get(i).is_some_and(|&p| p < 0x1800 + PAGE)
                });
                assert_eq!(selected, cpu_backed && (pending || !gpu_written), "cpu {cpu_backed}, pending {pending}, GPU-written {gpu_written}");
            }
        }
    }
    let overlap = |src: usize, dirty: &[usize]| {
        let i = dirty.partition_point(|&p| p + PAGE <= src);
        dirty.get(i).is_some_and(|&p| p < src + PAGE)
    };
    assert!(!texture_needs_upload(true, false, false, || overlap(0x2000, &[0x1000])), "page end equals texture start");
    assert!(!texture_needs_upload(true, false, false, || overlap(0x1000, &[0x2000])), "page start equals texture end");
    assert!(texture_needs_upload(true, false, false, || overlap(0x1800, &[0x1000])), "half-open ranges overlap");
}

#[test]
fn texture_upload_selection_reads_dirty_overlap_only_when_needed() {
    let calls = std::cell::Cell::new(0);
    let selected = |cpu_backed, pending, gpu_written| {
        texture_needs_upload(cpu_backed, pending, gpu_written, || {
            calls.set(calls.get() + 1);
            true
        })
    };
    assert!(!selected(false, true, false));
    assert!(selected(true, true, true));
    assert!(!selected(true, false, true));
    assert_eq!(calls.get(), 0, "an excluded or pending entry evaluated its dirty range");
    assert!(selected(true, false, false));
    assert_eq!(calls.get(), 1);
}

#[cfg(feature = "texture-selection-bench")]
#[test]
fn texture_selection_fixture_keeps_empty_gate_and_exact_aliases() {
    assert_eq!(TextureSelectionBench::new(128, TextureSelectionScenario::Empty).scan(), (0, 0));
    assert_eq!(TextureSelectionBench::new(128, TextureSelectionScenario::AllPending).scan().0, 128);
    assert_eq!(TextureSelectionBench::new(128, TextureSelectionScenario::AllGpuWritten).scan().0, 0);
    let mixed = TextureSelectionBench::new(32, TextureSelectionScenario::MixedAliases);
    {
        let entries = mixed.entries.lock().unwrap();
        assert_eq!((entries[&1].src, entries[&1].size), (entries[&2].src, entries[&2].size), "alias fixture ranges differ");
    }
    let entry = |src| TextureSelectionBenchEntry {
        src,
        size: TextureSelectionBench::PAGE,
        cpu_backed: true,
        pending: false,
        gpu_written: false,
    };
    let aliases = TextureSelectionBench {
        entries: Mutex::new(BTreeMap::from([(1, entry(0x1000)), (2, entry(0x1000))])),
        dirty: vec![0x1000],
        pending: std::sync::atomic::AtomicUsize::new(0),
    };
    assert_eq!(aliases.scan(), (2, 3), "exact-range aliases remain distinct candidates");
}

#[test]
fn budgeted_watch_ranges_cover_every_wanted_byte() {
    let regions = [(20, 20), (80, 30), (45, 10)];
    let wanted = vec![(10, 25), (24, 29), (35, 50), (52, 54), (70, 87), (90, 120)];
    for budget in [usize::MAX, 4, 1] {
        let planned = plan_watch_ranges(&regions, wanted.clone(), budget);
        for &(base, size) in &regions {
            for at in base..base + size {
                let wanted_here = wanted.iter().any(|&(a, b)| a <= at && at < b);
                let covered = planned.iter().any(|&(a, n)| a <= at && at < a + n);
                assert!(!wanted_here || covered, "{at} is missing with budget {budget}");
            }
        }
    }
}

/// The levels of `tex` with texels at `mem`, and the others.
unsafe fn levels_at(mem: usize, tex: &xg::Texture) -> (Vec<u32>, Vec<u32>) {
    let known = texture_upload::Known::default();
    let found = texture_upload::present_levels(&[texture_upload::Looked { src: mem, tex, pages: None, known: &known, changed: None }]);
    let f = found.into_iter().next().flatten().unwrap();
    (f.present, f.zero)
}

/// Inside a `region_scope`, reads of one texture's pieces ask `VirtualQuery` once per region,
/// as one read of all of it would (under Wine every read takes the region walk); outside one,
/// once per piece. A scope does not carry a region past its end.
#[test]
fn region_scope_reuses_the_region_of_one_textures_reads() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const PIECE: usize = 0x1_0000;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 16 * PIECE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(base != 0);
        for k in 0..16 {
            std::ptr::write_bytes((base + k * PIECE) as *mut u8, k as u8 + 1, PIECE);
        }
        REGION_WALK_FOR_TEST.store(true, Ordering::Relaxed);
        let queries = || REGION_QUERIES.with(|q| q.get());
        let read_all = || {
            let mut buf = vec![0u8; PIECE];
            (0..16).all(|k| {
                read_committed_into(base + k * PIECE, &mut buf);
                buf.iter().all(|&b| b == k as u8 + 1)
            })
        };
        let before = queries();
        assert!(read_all());
        assert_eq!(queries() - before, 16, "outside a scope each piece asks");
        let before = queries();
        {
            let _scope = region_scope();
            assert!(read_all());
        }
        assert_eq!(queries() - before, 1, "inside a scope the region is asked once");
        // the region changes between scopes (the title decommits half of it): asked again
        assert!(VirtualFree((base + 8 * PIECE) as *mut c_void, 8 * PIECE, MEM_DECOMMIT) != 0);
        {
            let _scope = region_scope();
            let mut buf = vec![0xAAu8; PIECE];
            read_committed_into(base + 3 * PIECE, &mut buf);
            assert!(buf.iter().all(|&b| b == 4));
            read_committed_into(base + 12 * PIECE, &mut buf);
            assert!(buf.iter().all(|&b| b == 0), "decommitted: zeros");
        }
        // all the levels of a texture in one region: one query for the scan of all of them
        // (they are read from the lowest address up; level 0 lies last)
        let d = console_desc(3, 256, 256, 1, 9, 28, 0x109);
        let tex = xg::Texture::new(&d).unwrap();
        let mem = VirtualAlloc(std::ptr::null(), (tex.size() as usize).next_multiple_of(PIECE), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert!(mem != 0);
        let before = queries();
        let (present, zero) = levels_at(mem, &tex);
        assert!(present.is_empty() && zero.windows(2).all(|w| w[0] < w[1]), "{present:?} {zero:?}");
        assert_eq!(queries() - before, 1, "one region, one query, for all {} levels", zero.len());
        let surface = tex.texels().unwrap();
        let l1 = surface.chain.level_bytes(1);
        std::ptr::write_bytes((mem + l1.start) as *mut u8, 7, 16);
        let (present, _) = levels_at(mem, &tex);
        assert_eq!(present, vec![1], "only the level written to");
        REGION_WALK_FOR_TEST.store(false, Ordering::Relaxed);
        VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn failed_upload_requeues_only_the_exact_cpu_generation() {
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 4, 4, 1, 1, 28, 0x105)).unwrap());
    let entry = |generation, gpu_written| Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va: 0x1000,
        src: 0x1000,
        in_gpu_view: false,
        in_view: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed: false,
        unmapped: false,
        generation,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let mut table = Table::new();
    table.by_res.insert(1, entry(7, false));
    table.by_res.insert(2, entry(8, false));
    table.by_res.insert(3, entry(9, true));

    assert_eq!(requeue_generations(&mut table, &[(1, 7), (2, 7), (3, 9), (4, 1)]), [1]);
    assert!(table.by_res[&1].pending);
    assert!(table.pending_res.contains(&1) && table.pending_res.len() == 1, "nv's pending set follows");
    assert!(!table.by_res[&2].pending, "a replacement generation owns its own pending state");
    assert!(!table.by_res[&3].pending, "GPU-written content must not be overwritten by a retry");
}

/// Paged GPU-view textures inside UMA view windows stay out of `Table::coarse` (view windows are
/// not write-watched directly) yet MUST stay tracked in `Table::view_coarse` so
/// `mirrors::shown_blocks_for_gpu_blocks` keeps their backing CPU pool blocks watched.
#[test]
fn view_window_texture_keeps_mirror_place_block_watched() {
    use crate::hle::kernelx::mirrors;

    const PAGE: usize = mirrors::PAGE;
    const BLOCK: usize = mirrors::WATCH_BLOCK;
    // Unique view size so no parallel test can pair with this CPU/GPU view pair.
    const SIZE: usize = 37 * PAGE;

    unsafe {
        let (cpu, gpu, pages, home) = paged_views(SIZE, 1);
        map_pages(gpu + PAGE, &[[0, 0, 1]], home, 1);

        let home_blk = (home & !(BLOCK - 1), (home & !(BLOCK - 1)) + BLOCK);
        let mut table = Table::new();
        let gen0 = COARSE_GEN.load(Ordering::Acquire);
        table.link_src_with(0xBEEF, gpu + PAGE, PAGE, true);
        assert!(COARSE_GEN.load(Ordering::Acquire) > gen0, "view_coarse insertion must bump COARSE_GEN");
        assert!(table.coarse.is_empty(), "view-window texture must stay out of direct tex_wanted coarse map");
        assert!(
            table.view_coarse.contains_key(&((gpu + PAGE) >> SRC_COARSE_SHIFT)),
            "view-window texture must populate view_coarse"
        );

        let (matched, all_bytes) = mirrors::shown_blocks_for_gpu_blocks(&table.mirror_gpu_blocks());
        assert!(all_bytes >= BLOCK, "expected at least one mirror block, got {all_bytes}");
        assert!(
            matched.contains(&home_blk),
            "backing mirror pool block {home_blk:x?} must stay watched for view-window texture: {matched:x?}"
        );

        let gen1 = COARSE_GEN.load(Ordering::Acquire);
        table.unlink_src(0xBEEF, gpu + PAGE, PAGE, true);
        assert!(COARSE_GEN.load(Ordering::Acquire) > gen1, "view_coarse removal must bump COARSE_GEN");
        assert!(table.view_coarse.is_empty());
        let (after, _) = mirrors::shown_blocks_for_gpu_blocks(&table.mirror_gpu_blocks());
        assert!(
            !after.contains(&home_blk),
            "pool block should drop once no live view-window texture covers it: {after:x?}"
        );

        drop_paged_views(cpu, gpu, pages);
    }
}

/// Unlinking a texture (on remove, shadow, or range retirement) must decrement whichever coarse
/// map (`view_coarse` vs `coarse`) it was linked into via `Entry::in_view`, even if
/// `in_view_window(src)` changes before unlink.
#[test]
fn unlink_uses_recorded_in_view_map_even_if_view_window_state_changes() {
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let size = tex.size() as usize;
    let mk = |va: usize| Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: true,
        in_view: false,
        paged: true,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: false,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed: false,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };

    let mut table = Table::new();
    let va = 0x6000_0000usize;
    let blk = va >> SRC_COARSE_SHIFT;

    // 1. Linked while `in_view_window` is true -> `view_coarse`; removed after it flips to false.
    {
        let _in_view = set_test_in_view_window(true);
        let _ = table.insert(1, mk(va));
    }
    assert!(table.by_res[&1].in_view);
    assert_eq!(table.view_coarse.get(&blk).copied(), Some(1));
    assert!(table.coarse.is_empty());
    {
        let _not_in_view = set_test_in_view_window(false);
        let gen0 = COARSE_GEN.load(Ordering::Acquire);
        let (present, _, _, _) = table.remove(1);
        assert!(present);
        assert!(COARSE_GEN.load(Ordering::Acquire) > gen0);
    }
    assert!(table.view_coarse.is_empty(), "remove must decrement view_coarse using recorded Entry::in_view");
    assert!(table.coarse.is_empty());

    // 2. Linked while `in_view_window` is false -> `coarse`; shadowed after it flips to true ->
    //    old entry unlinks from `coarse` while new entry links into `view_coarse`, then retired
    //    after it flips back to false -> unlinks from `view_coarse`.
    {
        let _not_in_view = set_test_in_view_window(false);
        let _ = table.insert(2, mk(va));
    }
    assert!(!table.by_res[&2].in_view);
    assert_eq!(table.coarse.get(&blk).copied(), Some(1));
    assert!(table.view_coarse.is_empty());
    {
        let _in_view = set_test_in_view_window(true);
        let _ = table.insert(3, mk(va + 0x1000));
    }
    assert!(table.shadowed.contains_key(&2));
    assert!(table.by_res[&3].in_view);
    assert!(table.coarse.is_empty(), "shadowing must unlink old entry from coarse");
    assert_eq!(table.view_coarse.get(&blk).copied(), Some(1));
    {
        let _not_in_view = set_test_in_view_window(false);
        let (_, retired, _) = table.retire_range(va, va + 0x1000 + size);
        assert_eq!(retired, 2);
    }
    assert!(table.view_coarse.is_empty(), "retire_range must unlink active entry from view_coarse");
    assert!(table.coarse.is_empty());
}

#[test]
fn watch_cache_sub_generations_reuse_unchanged_parts_and_match_full_rebuild() {
    use std::cell::Cell;

    const BLK: usize = 1 << SRC_COARSE_SHIFT;
    let cache = Mutex::new(WatchCache::new());
    let uma_regions = vec![(0x1_0000_0000usize, 512 << 20)];
    let mut res_list = vec![(0x4_0000_0000usize, 64 << 20)];
    let mut tex_blocks = vec![
        0x1_0000_0000 >> SRC_COARSE_SHIFT,
        (0x1_0000_0000 + BLK) >> SRC_COARSE_SHIFT,
        (0x1_0000_0000 + 20 * BLK) >> SRC_COARSE_SHIFT,
    ];
    let mut mirror_raw = vec![(0x4_0000_0000, 0x4_0000_0000 + BLK)];
    let mut sparse_list = vec![(0x1_0000_0000 + 40 * BLK, 0x1_0000_0000 + 40 * BLK + 0x1_0000)];

    let (res_calls, tex_calls, mirror_calls, sparse_calls) =
        (Cell::new(0usize), Cell::new(0usize), Cell::new(0usize), Cell::new(0usize));

    let full_expected = |uma: &[(usize, usize)],
                         res: &[(usize, usize)],
                         t_blks: &[usize],
                         m_raw: &[(usize, usize)],
                         sp: &[(usize, usize)]| {
        let mut regions = uma.to_vec();
        regions.extend_from_slice(res);
        let mut wanted = Vec::new();
        for &b in t_blks {
            wanted.push((b << SRC_COARSE_SHIFT, (b + 1) << SRC_COARSE_SHIFT));
        }
        wanted.extend_from_slice(sp);
        wanted.extend_from_slice(m_raw);
        watch_ranges(&regions, wanted)
    };

    let run = |key: WatchKey,
               res_list: &[(usize, usize)],
               tex_blocks: &[usize],
               mirror_raw: &[(usize, usize)],
               sparse_list: &[(usize, usize)]| {
        resolve_watch_ranges(
            &cache,
            key,
            false,
            || uma_regions.clone(),
            || {
                res_calls.set(res_calls.get() + 1);
                res_list.to_vec()
            },
            || {
                tex_calls.set(tex_calls.get() + 1);
                let wanted = merge_touching_spans(
                    tex_blocks.iter().map(|&b| (b << SRC_COARSE_SHIFT, (b + 1) << SRC_COARSE_SHIFT)),
                );
                let bytes = wanted.iter().fold(0usize, |acc, &(a, b)| acc.saturating_add(b - a));
                TexWatchPart {
                    wanted,
                    bytes,
                    mirror_gpu_blocks: tex_blocks.to_vec(),
                    view_block_count: 0,
                }
            },
            |_, _| {
                mirror_calls.set(mirror_calls.get() + 1);
                let wanted = merge_touching_spans(mirror_raw.iter().copied());
                let bytes = wanted.iter().fold(0usize, |acc, &(a, b)| acc.saturating_add(b - a));
                MirrorWatchPart { wanted, bytes, all_bytes: bytes }
            },
            || {
                sparse_calls.set(sparse_calls.get() + 1);
                let wanted = sparse_list.to_vec();
                let bytes = wanted.iter().fold(0usize, |acc, &(a, b)| acc.saturating_add(b - a));
                SparseWatchPart { wanted, bytes }
            },
        )
    };

    let mut key = WatchKey { sparse_gen: 1, tex_gen: 1, res_gen: 1, mirror_gen: 1 };
    let (r1, p1) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert!(p1.is_some());
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (1, 1, 1, 1));
    assert_eq!(*r1, full_expected(&uma_regions, &res_list, &tex_blocks, &mirror_raw, &sparse_list));

    // Exact hit reuses cached Arc with zero sub-part fetches.
    let (r2, p2) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert!(p2.is_none());
    assert!(Arc::ptr_eq(&r1, &r2));
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (1, 1, 1, 1));

    // Bumping only sparse_gen reuses cached tex, mirror, and reservation parts.
    key.sparse_gen = 2;
    sparse_list.push((0x1_0000_0000 + 80 * BLK, 0x1_0000_0000 + 80 * BLK + 0x1_0000));
    let (r3, p3) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert!(p3.is_some());
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (1, 1, 1, 2));
    assert_eq!(*r3, full_expected(&uma_regions, &res_list, &tex_blocks, &mirror_raw, &sparse_list));

    // A sparse-only bump whose merged output is unchanged preserves the Arc pointer for `hot_runs`.
    key.sparse_gen = 3;
    sparse_list.push((0x1_0000_0000 + 0x1_0000, 0x1_0000_0000 + 0x2_0000));
    let (r4, _) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert!(Arc::ptr_eq(&r3, &r4));
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (1, 1, 1, 3));
    assert_eq!(*r4, full_expected(&uma_regions, &res_list, &tex_blocks, &mirror_raw, &sparse_list));

    // Bumping only mirror_gen refreshes mirror only (reusing tex, sparse, res).
    key.mirror_gen = 2;
    mirror_raw.push((0x4_0000_0000 + 16 * BLK, 0x4_0000_0000 + 17 * BLK));
    let (r5, _) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (1, 1, 2, 3));
    assert_eq!(*r5, full_expected(&uma_regions, &res_list, &tex_blocks, &mirror_raw, &sparse_list));

    // Bumping only tex_gen refreshes tex AND mirror (mirror depends on tex's GPU block set),
    // while reusing sparse and res.
    key.tex_gen = 2;
    tex_blocks.push((0x1_0000_0000 + 120 * BLK) >> SRC_COARSE_SHIFT);
    let (r6, _) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (1, 2, 3, 3));
    assert_eq!(*r6, full_expected(&uma_regions, &res_list, &tex_blocks, &mirror_raw, &sparse_list));

    // Bumping only res_gen refreshes reservations only.
    key.res_gen = 2;
    res_list.push((0x5_0000_0000, 16 << 20));
    let (r7, _) = run(key, &res_list, &tex_blocks, &mirror_raw, &sparse_list);
    assert_eq!((res_calls.get(), tex_calls.get(), mirror_calls.get(), sparse_calls.get()), (2, 2, 3, 3));
    assert_eq!(*r7, full_expected(&uma_regions, &res_list, &tex_blocks, &mirror_raw, &sparse_list));
}

#[test]
fn watch_cache_exact_plan_runs_only_on_diagnostic_tick() {
    use std::cell::Cell;

    let cache = Mutex::new(WatchCache::new());
    let base = 0x2_0000_0000usize;
    let uma_regions = vec![(base, 64 << 20)];
    // Two 1 MiB spans separated by a 4 MiB gap (<= WATCH_GAP = 8 MiB): merged scan is 6 MiB,
    // exact wanted is 2 MiB, excess gap is 4 MiB.
    let sparse_wanted = vec![(base, base + (1 << 20)), (base + (5 << 20), base + (6 << 20))];
    let fetches = Cell::new(0usize);
    let key = WatchKey { sparse_gen: 1, tex_gen: 1, res_gen: 1, mirror_gen: 1 };

    let call = |k: WatchKey, exact_diag: bool, sparse: &[(usize, usize)]| {
        let sparse_bytes = sparse.iter().fold(0usize, |acc, &(a, b)| acc.saturating_add(b - a));
        resolve_watch_ranges(
            &cache,
            k,
            exact_diag,
            || uma_regions.clone(),
            Vec::new,
            || {
                fetches.set(fetches.get() + 1);
                TexWatchPart { wanted: Vec::new(), bytes: 0, mirror_gpu_blocks: Vec::new(), view_block_count: 0 }
            },
            |_, _| MirrorWatchPart { wanted: Vec::new(), bytes: 0, all_bytes: 0 },
            || SparseWatchPart { wanted: sparse.to_vec(), bytes: sparse_bytes },
        )
    };

    let mut watch_plan = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);

    // Initial non-diagnostic cache miss skips exact zero-gap planning (exact == None).
    let (r1, plan1) = call(key, false, &sparse_wanted);
    assert_eq!(*r1, vec![(base, 6 << 20)]);
    let plan1 = plan1.expect("initial miss returns a plan update");
    assert_eq!(plan1.scanned_bytes, 6 << 20);
    assert_eq!(plan1.exact, None);
    apply_watch_plan_update(&mut watch_plan, plan1);
    assert_eq!((watch_plan.0, watch_plan.1), (6 << 20, 0));
    assert_eq!(fetches.get(), 1);

    // Non-diagnostic hit does not rebuild or modify WATCH_PLAN.
    let (r2, plan2) = call(key, false, &sparse_wanted);
    assert!(plan2.is_none() && Arc::ptr_eq(&r1, &r2));

    // Diagnostic log tick computes exact wanted + excess gap without re-fetching sub-parts.
    let (r3, plan3) = call(key, true, &sparse_wanted);
    assert!(Arc::ptr_eq(&r1, &r3));
    assert_eq!(fetches.get(), 1);
    let plan3 = plan3.expect("diagnostic tick must compute exact plan once");
    assert_eq!(plan3.scanned_bytes, 6 << 20);
    assert_eq!(plan3.exact, Some((2 << 20, 4 << 20)));
    apply_watch_plan_update(&mut watch_plan, plan3);
    assert_eq!((watch_plan.0, watch_plan.1), (2 << 20, 4 << 20));

    // Subsequent diagnostic tick on the same already-measured key is a fast hit.
    let (r4, plan4) = call(key, true, &sparse_wanted);
    assert!(plan4.is_none() && Arc::ptr_eq(&r1, &r4));

    // A later non-diagnostic cache miss must NOT zero the previously measured excess_bytes.
    let key2 = WatchKey { sparse_gen: 2, ..key };
    let sparse_wanted2 = vec![
        (base, base + (1 << 20)),
        (base + (5 << 20), base + (6 << 20)),
        (base + (15 << 20), base + (16 << 20)),
    ];
    let (r5, plan5) = call(key2, false, &sparse_wanted2);
    assert_eq!(*r5, vec![(base, 6 << 20), (base + (15 << 20), 1 << 20)]);
    let plan5 = plan5.expect("non-diagnostic miss on newer key returns plan update");
    assert_eq!(plan5.scanned_bytes, 7 << 20);
    assert_eq!(plan5.exact, None);
    apply_watch_plan_update(&mut watch_plan, plan5);
    assert_eq!(watch_plan.1, 4 << 20, "non-diagnostic miss must preserve prior excess_bytes");
    assert_eq!(watch_plan.0, 3 << 20, "wanted + preserved excess must equal scanned_bytes");
    assert_eq!(watch_plan.3, 3 << 20, "sparse_bytes must refresh on non-diagnostic miss");

    // If scanned_bytes shrinks below prior excess_bytes on a non-diagnostic miss, excess clamps cleanly.
    let key3 = WatchKey { sparse_gen: 3, ..key };
    let sparse_wanted3 = vec![(base, base + (1 << 20))];
    let (r6, plan6) = call(key3, false, &sparse_wanted3);
    assert_eq!(*r6, vec![(base, 1 << 20)]);
    apply_watch_plan_update(&mut watch_plan, plan6.expect("newer key returns plan update"));
    assert_eq!((watch_plan.0, watch_plan.1), (0, 1 << 20));

    // A stale-key rebuild must not return a plan update that could overwrite newer WATCH_PLAN state.
    let (_, stale_plan) = call(key, false, &sparse_wanted);
    assert!(stale_plan.is_none());
}

#[test]
fn hot_gap_default_and_override_cover_all_hot_blocks() {
    assert_eq!(DEFAULT_HOT_GAP_MB, 2);
    assert_eq!(DEFAULT_WATCH_EXTRA_CALLS, 48);
    assert_eq!(WINDOWS_WATCH_COALESCE_GAP_MB, 8);
    assert_eq!(watch_coalesce_gap_for(None, false), 8 << 20);
    assert_eq!(hot_gap_for(None), 2 << 20);
    assert_eq!(hot_gap_for(Some("")), 2 << 20);
    assert_eq!(hot_gap_for(Some("8")), 8 << 20);
    assert_eq!(hot_gap_for(Some("64")), 64 << 20);
    assert_eq!(hot_gap_for(Some("256")), 256 << 20);
    assert_eq!(hot_gap_for(Some("0")), 0);
    assert_eq!(watch_cut_budget_for(None), 48);
    assert_eq!(watch_cut_budget_for(Some("")), 48);
    assert_eq!(watch_cut_budget_for(Some("16")), 16);
    assert_eq!(watch_cut_budget_for(Some("0")), 0);
    assert_eq!(watch_cut_budget_for(Some("128")), 64);

    const MB: usize = 1 << 20;
    let base = 0x1_0000_0000usize;
    let ranges = Arc::new(vec![(base, 512 * MB), (base + 512 * MB, 16 * MB)]);
    let keep = std::time::Duration::from_millis(1500);
    let t0 = std::time::Instant::now();
    let mut hb = HotBlocks::default();
    // Seed `known` at `t0`, then advance past `keep` so only explicitly hot blocks remain.
    let _ = hot_runs_in(&mut hb, &ranges, t0, keep, hot_gap_for(None));
    let t1 = t0 + std::time::Duration::from_millis(2000);
    // Block offsets chosen relative to `HOT_BLOCK` (256 KiB) to test exact gap boundaries:
    // - 0 and 1 MiB: 0.75 MiB gap (<= 2 MiB) -> merged at default 2 MiB
    // - 1 MiB and 4 MiB: 2.75 MiB gap (> 2 MiB) -> unmerged at default 2 MiB, merged at 8 MiB
    // - 44 MiB and 46 MiB + HOT_BLOCK: exact 2 MiB gap -> merged at default 2 MiB
    // - 46 MiB + HOT_BLOCK and 52 MiB + HOT_BLOCK: < 6 MiB gap (> 2 MiB) -> unmerged at 2 MiB, merged at 8 MiB
    // - 512 MiB - HOT_BLOCK and 512 MiB: 0-byte gap across allocation boundary -> never merged
    let hot_offsets = [
        0usize,
        1 * MB,
        4 * MB,
        44 * MB,
        46 * MB + HOT_BLOCK,
        52 * MB + HOT_BLOCK,
        240 * MB,
        512 * MB - HOT_BLOCK,
        512 * MB,
    ];
    for off in hot_offsets {
        hb.hot.insert(base + off, t1);
    }

    // Default 2 MiB gap merges 0+1 MiB (0.75 MiB gap) and 44+(46M+HOT_BLOCK) (exact 2 MiB gap)
    // without bridging wider cold gaps (2.75 MiB / 5.75 MiB / 39.75 MiB), and never crosses the
    // allocation boundary at 512 MiB.
    let (default_runs, count) = hot_runs_in(&mut hb, &ranges, t1, keep, hot_gap_for(None));
    assert_eq!(count, hot_offsets.len());
    assert_eq!(
        default_runs,
        vec![
            (base, 1 * MB + HOT_BLOCK),
            (base + 4 * MB, HOT_BLOCK),
            (base + 44 * MB, 2 * MB + 2 * HOT_BLOCK),
            (base + 52 * MB + HOT_BLOCK, HOT_BLOCK),
            (base + 240 * MB, HOT_BLOCK),
            (base + 512 * MB - HOT_BLOCK, HOT_BLOCK),
            (base + 512 * MB, HOT_BLOCK),
        ]
    );
    let cold_2m_miss = base + 2 * MB;
    assert!(!default_runs.iter().any(|&(r_base, r_len)| r_base <= cold_2m_miss && cold_2m_miss < r_base + r_len));
    let cold_mid = base + 24 * MB;
    assert!(!default_runs.iter().any(|&(r_base, r_len)| r_base <= cold_mid && cold_mid < r_base + r_len));
    let cold_far = base + 120 * MB;
    assert!(!default_runs.iter().any(|&(r_base, r_len)| r_base <= cold_far && cold_far < r_base + r_len));

    // Opt-in `UCL_WATCH_GAP_MB=8` restores 8 MiB merging while leaving wide gaps split.
    let (eight_runs, eight_count) = hot_runs_in(&mut hb, &ranges, t1, keep, hot_gap_for(Some("8")));
    assert_eq!(eight_count, hot_offsets.len());
    assert_eq!(
        eight_runs,
        vec![
            (base, 4 * MB + HOT_BLOCK),
            (base + 44 * MB, 8 * MB + 2 * HOT_BLOCK),
            (base + 240 * MB, HOT_BLOCK),
            (base + 512 * MB - HOT_BLOCK, HOT_BLOCK),
            (base + 512 * MB, HOT_BLOCK),
        ]
    );

    // Opt-in `UCL_WATCH_GAP_MB=64` bridges [4M+HOT_BLOCK, 44M) (~39.75M) while splitting [52M+2*HOT_BLOCK, 240M).
    let (mid_runs, mid_count) = hot_runs_in(&mut hb, &ranges, t1, keep, hot_gap_for(Some("64")));
    assert_eq!(mid_count, hot_offsets.len());
    assert_eq!(
        mid_runs,
        vec![
            (base, 52 * MB + 2 * HOT_BLOCK),
            (base + 240 * MB, HOT_BLOCK),
            (base + 512 * MB - HOT_BLOCK, HOT_BLOCK),
            (base + 512 * MB, HOT_BLOCK),
        ]
    );

    // Opt-in `UCL_WATCH_GAP_MB=256` bridges gaps up to 256 MiB while still respecting the
    // ~271.5 MiB gap [240M+HOT_BLOCK, 512M-HOT_BLOCK) and the allocation boundary at 512 MiB.
    let (wide_runs, wide_count) = hot_runs_in(&mut hb, &ranges, t1, keep, hot_gap_for(Some("256")));
    assert_eq!(wide_count, hot_offsets.len());
    assert_eq!(
        wide_runs,
        vec![
            (base, 240 * MB + HOT_BLOCK),
            (base + 512 * MB - HOT_BLOCK, HOT_BLOCK),
            (base + 512 * MB, HOT_BLOCK),
        ]
    );

    for runs in [&default_runs, &eight_runs, &mid_runs, &wide_runs] {
        for off in hot_offsets {
            let lo = base + off;
            let hi = lo + HOT_BLOCK;
            assert!(
                runs.iter().any(|&(r_base, r_len)| r_base <= lo && hi <= r_base + r_len),
                "hot block at +{off:#x} was missed: {runs:x?}"
            );
        }
    }
}

#[test]
fn hot_block_granularity_env_and_cold_walk_union_invariant() {
    assert_eq!(HOT_BLOCK, 256 << 10);
    assert_eq!(hot_block_bytes_for(None), 256 << 10);
    assert_eq!(hot_block_bytes_for(Some("")), 256 << 10);
    assert_eq!(hot_block_bytes_for(Some("0")), 256 << 10);
    assert_eq!(hot_block_bytes_for(Some("64")), 256 << 10);
    assert_eq!(hot_block_bytes_for(Some("256")), 256 << 10);
    assert_eq!(hot_block_bytes_for(Some("300")), 512 << 10);
    assert_eq!(hot_block_bytes_for(Some("512")), 512 << 10);
    assert_eq!(hot_block_bytes_for(Some("1024")), 1024 << 10);
    assert_eq!(hot_block_bytes_for(Some("2048")), 2048 << 10);
    assert_eq!(hot_block_bytes_for(Some("4096")), 2048 << 10);

    const MB: usize = 1 << 20;
    const STEP: usize = 0x1_0000;
    let base = 0x2_0000_0000usize;
    let ranges = Arc::new(vec![
        (base + 0x1_0000, 12 * MB - 0x2_0000),
        (base + 24 * MB, 8 * MB),
    ]);
    let allocs = [(base, 64 * MB)];
    let keep = std::time::Duration::from_millis(1500);
    let t0 = std::time::Instant::now();
    let t1 = t0 + std::time::Duration::from_millis(2000);
    // Two sparse 4 KiB dirty pages far apart (> 8 MiB gap).
    let dirty_pages = [base + 2 * MB + 0x3000, base + 26 * MB + 0x5000];

    let mut covered_by_size = Vec::new();
    for block_size in [256 << 10, 512 << 10, 1024 << 10, 2048 << 10] {
        let mut hb = HotBlocks::default();
        let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0, keep, hot_gap_for(None));
        // Expire seeded blocks and promote only the sparse dirty pages at `block_size`.
        let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t1, keep, hot_gap_for(None));
        mark_pages_hot_in(&mut hb, &dirty_pages, t1, block_size);

        let (hot_runs, hot_units) = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t1, keep, 0);
        assert_eq!(hot_units, dirty_pages.len() * (block_size / HOT_BLOCK));
        let fresh_hot = fresh_hot_blocks_in(&hb, t1, keep).expect("keep = 1500 ms enables hot skip");
        assert_eq!(fresh_hot.len(), hot_units);

        let mut cold_into = Vec::new();
        cold_walk_ranges_into(&ranges, &fresh_hot, &mut cold_into);
        // Exact coverage invariant: `cold_walk_ranges(ranges, fresh_hot) ∪ (fresh_hot ∩ ranges) == ranges`,
        // with zero blind spots and zero overlap.
        for &(r_base, r_len) in ranges.iter() {
            let mut at = r_base;
            while at < r_base + r_len {
                let in_hot = hot_runs.iter().any(|&(hb_base, hb_len)| hb_base <= at && at < hb_base + hb_len);
                let in_cold = cold_into.iter().any(|&(c_base, c_len)| c_base <= at && at < c_base + c_len);
                assert!(
                    in_hot ^ in_cold,
                    "coverage mismatch at {at:#x} for block_size={block_size}: hot={in_hot}, cold={in_cold}"
                );
                at += STEP;
            }
        }
        // Every dirty page must be covered by the hot runs.
        for &p in &dirty_pages {
            assert!(hot_runs.iter().any(|&(hb_base, hb_len)| hb_base <= p && p < hb_base + hb_len));
        }
        let covered_bytes: usize = hot_runs.iter().map(|r| r.1).sum();
        assert_eq!(covered_bytes, dirty_pages.len() * block_size);
        covered_by_size.push(covered_bytes);
    }
    // 256 KiB scans 8x less memory than 2048 KiB on isolated dirty pages!
    assert_eq!(covered_by_size, vec![512 << 10, 1024 << 10, 2048 << 10, 4096 << 10]);

    // Verify `cold_walk_ranges_into` handles unsorted/overlapping ranges identically to `partition_point`.
    let unsorted = vec![(base + 4 * MB, 2 * MB), (base, 2 * MB), (base + 1 * MB, 2 * MB)];
    let hot = vec![base + HOT_BLOCK, base + 4 * MB + 2 * HOT_BLOCK];
    let mut out = Vec::new();
    cold_walk_ranges_into(&unsorted, &hot, &mut out);
    for &(r_base, r_len) in &unsorted {
        let mut at = r_base;
        while at < r_base + r_len {
            let in_hot = hot.iter().any(|&b| b <= at && at < b + HOT_BLOCK);
            let in_cold = out.iter().any(|&(c_base, c_len)| c_base <= at && at < c_base + c_len);
            assert!(in_hot ^ in_cold, "unsorted range coverage mismatch at {at:#x}");
            at += STEP;
        }
    }
}

/// Regression test for torn-texture prevention under coarse `UCL_WATCH_HOT_BLOCK_KB` overrides
/// (`512 KiB` / `2048 KiB`): if `b0` is hot (e.g., via `mark_hot`) while sibling `b1` in the
/// same coarse group is cold and unscanned by `take_hot`, `keep_hot` MUST refresh only `b0`
/// (`HOT_BLOCK = 256 KiB`) and NEVER mark unscanned `b1` hot, so `all_hot` across `[b0, b1 + 256 KiB)`
/// stays `false` and `upload_all` falls back to `written_pages`.
#[test]
fn keep_hot_refreshes_only_scanned_hot_block_and_keeps_all_hot_false_for_cold_sibling() {
    let all_hot_in = |h: &HotBlocks, src: usize, size: usize| -> bool {
        (src & !(HOT_BLOCK - 1)..src + size)
            .step_by(HOT_BLOCK)
            .all(|b| h.hot.contains_key(&b))
    };

    let t0 = std::time::Instant::now();
    let t1 = t0 + std::time::Duration::from_millis(100);
    let t2 = t0 + std::time::Duration::from_millis(2000);
    let keep = std::time::Duration::from_millis(1500);

    for (k, block_size) in [512usize << 10, 2048usize << 10].into_iter().enumerate() {
        // Pick a `block_size`-aligned base so `b0` and `b1 = b0 + HOT_BLOCK` share one coarse group.
        let b0 = 0x6_0000_0000usize + (k + 1) * (4 << 20);
        assert_eq!(b0 % block_size, 0);
        let b1 = b0 + HOT_BLOCK;
        let p0 = b0 + 0x1000;
        let ranges = Arc::new(vec![(b0, block_size)]);
        let allocs = [(b0, 4 << 20)];

        let mut hb = HotBlocks::default();
        // Seed `known` at `t0`, then expire everything at `t2` before marking only `b0` hot.
        let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0, keep, hot_gap_for(None));
        let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t2, keep, hot_gap_for(None));
        hb.hot.insert(b0, t2);
        assert!(hb.hot.contains_key(&b0));
        assert!(!hb.hot.contains_key(&b1));

        // Submit `take_hot` scanned only `b0` and calls `keep_hot_in` on dirty page `p0`.
        let t3 = t2 + std::time::Duration::from_millis(50);
        keep_hot_in(&mut hb, &[p0], t3);
        assert_eq!(hb.hot.get(&b0).copied(), Some(t3), "scanned block b0 must refresh");
        for sub in 1..(block_size / HOT_BLOCK) {
            let sibling = b0 + sub * HOT_BLOCK;
            assert!(
                !hb.hot.contains_key(&sibling),
                "keep_hot must never promote unscanned sibling {sibling:#x} (block_size={block_size})"
            );
        }
        assert!(
            !all_hot_in(&hb, b0, 2 * HOT_BLOCK),
            "all_hot across [b0, b1 + 256 KiB) must remain false when b1 was unscanned"
        );
        assert!(
            !all_hot_in(&hb, b0, block_size),
            "all_hot across full coarse group must remain false when siblings were unscanned"
        );
        assert!(all_hot_in(&hb, b0, HOT_BLOCK), "texture contained strictly in scanned b0 is all_hot");

        // Also verify staggered expiry after a full coarse walk promotion is safe: once `b0`
        // stays written while `b1` cools past `keep`, `b1` drops out and `all_hot` flips to false.
        mark_pages_hot_in(&mut hb, &[p0], t3, block_size);
        assert!(all_hot_in(&hb, b0, block_size));
        let t4 = t3 + std::time::Duration::from_millis(1000);
        keep_hot_in(&mut hb, &[p0], t4);
        let t5 = t3 + std::time::Duration::from_millis(1600); // b1 expired (1600ms >= 1500ms), b0 fresh (600ms)
        let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t5, keep, hot_gap_for(None));
        assert!(hb.hot.contains_key(&b0));
        assert!(!hb.hot.contains_key(&b1));
        assert!(!all_hot_in(&hb, b0, 2 * HOT_BLOCK));
    }

    // Exercise the global `keep_hot` entry point directly under `TEST_LOCK` as well.
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let b0 = 0x7E57_4000_0000usize;
    let b1 = b0 + HOT_BLOCK;
    let had_hot = {
        let mut g = HOT.lock().unwrap();
        let existed = g.is_some();
        let h = g.get_or_insert_with(HotBlocks::default);
        h.hot.insert(b0, t0);
        h.hot.remove(&b1);
        existed
    };
    keep_hot(&[b0 + 0x2000], t1);
    {
        let mut g = HOT.lock().unwrap();
        let h = g.as_mut().unwrap();
        assert_eq!(h.hot.get(&b0).copied(), Some(t1));
        assert!(!h.hot.contains_key(&b1), "global keep_hot must not mark unscanned sibling b1 hot");
        assert!(!all_hot_in(h, b0, 2 * HOT_BLOCK));
        h.hot.remove(&b0);
        if !had_hot && h.hot.is_empty() {
            *g = None;
        }
    }
}

#[test]
fn frame_aware_hot_ttl_protects_low_fps_tightens_high_fps_respects_cap_and_walk_union() {
    use std::time::Duration;

    // 1. Env parsing & constants.
    assert_eq!(DEFAULT_HOT_MS, 1500);
    assert_eq!(DEFAULT_HOT_FRAMES, 16);
    assert_eq!(MAX_HOT_MS, 10_000);
    assert_eq!(hot_frames_for(None), 16);
    assert_eq!(hot_frames_for(Some("")), 16);
    assert_eq!(hot_frames_for(Some("bad")), 16);
    assert_eq!(hot_frames_for(Some("0")), 0);
    assert_eq!(hot_frames_for(Some("24")), 24);
    assert_eq!(hot_frames_for(Some("9999")), MAX_HOT_FRAMES);
    assert_eq!(walk_hot_frame_margin(0), None);
    assert_eq!(walk_hot_frame_margin(2), None);
    assert_eq!(walk_hot_frame_margin(16), Some(4));

    let keep = Duration::from_millis(DEFAULT_HOT_MS);
    let max_keep = max_hot_for(keep);
    assert_eq!(max_keep, Duration::from_millis(MAX_HOT_MS));
    assert_eq!(max_hot_for(Duration::from_millis(15_000)), Duration::from_millis(15_000));

    let base = 0x8_0000_0000usize;
    let ranges = Arc::new(vec![(base, 4 * HOT_BLOCK)]);
    let allocs = [(base, 16 << 20)];
    let b0 = base;
    let b1 = base + HOT_BLOCK;
    let b2 = base + 2 * HOT_BLOCK;
    let t0 = std::time::Instant::now();

    // 2. Two-tier TTL at low FPS (2 FPS = 500 ms/frame):
    //    - A one-shot streaming upload (`write_frames == 1`) expires strictly at 1,500 ms even
    //      when only 2–3 frames (< 16) have elapsed.
    //    - A repeated/dynamic block (`write_frames >= 2`, written in 2 distinct frames 99 & 100)
    //      stays hot past 1,500 ms all the way through frame 115 (7,500 ms), and cools at frame 116.
    let mut hb = HotBlocks::default();
    let _ = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t0, 99, keep, 16, max_keep, 0);
    // Advance past HOT_MS (1,500 ms) so seeded blocks cool cleanly without waiting 10 s.
    let t_prev = t0 + Duration::from_millis(2000);
    let _ = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_prev, 99, keep, 16, max_keep, 0);
    assert!(hb.hot.is_empty());

    let t_start = t_prev + Duration::from_millis(500);
    // `b0` is written across 2 distinct frames (99 -> 100): Tier 2 repeated/dynamic.
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_prev, 99);
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_start, 100);
    // `b2` is written in only 1 frame (100): Tier 1 one-shot streaming upload.
    keep_hot_in_at(&mut hb, &[b2 + 0x1000], t_start, 100);

    // Frame 103 (+1,500 ms, 3 frames at 2 FPS):
    // - One-shot `b2` MUST already be expired!
    // - Repeated `b0` MUST still be hot AND still fresh for walk (3 < 12).
    let t_f3 = t_start + Duration::from_millis(1500);
    let (runs_f3, n_f3) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_f3, 103, keep, 16, max_keep, 0);
    assert_eq!(n_f3, 1, "one-shot b2 must cool at 1,500 ms while repeated b0 stays hot");
    assert_eq!(runs_f3, vec![(b0, HOT_BLOCK)]);
    let mut fresh = Vec::new();
    assert!(fresh_hot_blocks_into_in_framed(&hb, t_f3, 103, keep, 16, max_keep, &mut fresh));
    assert_eq!(fresh, vec![b0], "3 frames elapsed (< 16 - 4) must remain fresh for walk");

    // Frame 112 (+6,000 ms, 12 frames = 16 - 4 margin edge): still hot in submit looks,
    // BUT enters walk cooling margin so ucl-watch-walk scans it with zero blind window!
    let t_f12 = t_start + Duration::from_millis(6000);
    let (runs_f12, n_f12) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_f12, 112, keep, 16, max_keep, 0);
    assert_eq!(n_f12, 1);
    assert_eq!(runs_f12, vec![(b0, HOT_BLOCK)]);
    assert!(fresh_hot_blocks_into_in_framed(&hb, t_f12, 112, keep, 16, max_keep, &mut fresh));
    assert!(fresh.is_empty(), "at 12 frames (margin edge) walk must resume scanning b0");

    // Frame 115 (+7,500 ms, 15 frames): still hot!
    let t_f15 = t_start + Duration::from_millis(7500);
    let (_, n_f15) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_f15, 115, keep, 16, max_keep, 0);
    assert_eq!(n_f15, 1);

    // Frame 116 (+8,000 ms, 16 frames >= 16 AND >= 1,500 ms): cools cleanly!
    let t_f16 = t_start + Duration::from_millis(8000);
    let (runs_f16, n_f16) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_f16, 116, keep, 16, max_keep, 0);
    assert_eq!(n_f16, 0);
    assert!(runs_f16.is_empty());

    // 3. High FPS (20 FPS = 50 ms/frame): 16 frames = 800 ms < 1,500 ms, so repeated block stays
    //    hot until 1,500 ms (frame 30), automatically tightening back to the wall-time floor.
    keep_hot_in_at(&mut hb, &[b1 + 0x1000], t_prev, 199);
    keep_hot_in_at(&mut hb, &[b1 + 0x1000], t_start, 200);
    let t_hi_16 = t_start + Duration::from_millis(800);
    let (_, n_hi_16) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_hi_16, 216, keep, 16, max_keep, 0);
    assert_eq!(n_hi_16, 1, "at 20 FPS, 16 frames (800 ms) must still stay hot for 1,500 ms");
    assert!(fresh_hot_blocks_into_in_framed(&hb, t_hi_16, 216, keep, 16, max_keep, &mut fresh));
    assert_eq!(fresh, vec![b1], "800 ms < 1000 ms wall fresh limit stays fresh for walk");

    let t_hi_29 = t_start + Duration::from_millis(1450);
    let (_, n_hi_29) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_hi_29, 229, keep, 16, max_keep, 0);
    assert_eq!(n_hi_29, 1);
    let t_hi_30 = t_start + Duration::from_millis(1500);
    let (_, n_hi_30) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_hi_30, 230, keep, 16, max_keep, 0);
    assert_eq!(n_hi_30, 0, "at 20 FPS, 1,500 ms (>= 16 frames) must cool");

    // 4. Stalled / paused menu (0 FPS, frame counter frozen at 300): safety cap MAX_HOT_MS = 10 s
    //    keeps repeated block hot at 9.4 s (fresh), enters walk margin at 9.6 s (still hot), and cools at 10 s.
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_prev, 299);
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_start, 300);
    let t_9400 = t_start + Duration::from_millis(9400);
    assert!(fresh_hot_blocks_into_in_framed(&hb, t_9400, 300, keep, 16, max_keep, &mut fresh));
    assert_eq!(fresh, vec![b0]);
    let t_9600 = t_start + Duration::from_millis(9600);
    let (_, n_9600) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_9600, 300, keep, 16, max_keep, 0);
    assert_eq!(n_9600, 1);
    assert!(fresh_hot_blocks_into_in_framed(&hb, t_9600, 300, keep, 16, max_keep, &mut fresh));
    assert!(fresh.is_empty(), "within 500 ms of 10 s safety ceiling, walk must scan b0");
    let t_10000 = t_start + Duration::from_millis(10_000);
    let (_, n_10000) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_10000, 300, keep, 16, max_keep, 0);
    assert_eq!(n_10000, 0, "stalled menu must cool at MAX_HOT_MS = 10 s safety cap");

    // 5. Override `UCL_WATCH_HOT_FRAMES=0` reverts even repeated blocks strictly to wall-clock `keep`.
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_prev, 399);
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_start, 400);
    let (_, n_zero_frames) = hot_runs_in_allocs_framed(
        &mut hb,
        &ranges,
        &allocs,
        t_start + Duration::from_millis(1500),
        401, // only 1 frame elapsed, but keep_frames == 0!
        keep,
        hot_frames_for(Some("0")),
        max_keep,
        0,
    );
    assert_eq!(n_zero_frames, 0, "UCL_WATCH_HOT_FRAMES=0 must expire at wall-clock keep");

    // 6. Exact `cold_walk_ranges(ranges, fresh_hot) ∪ (fresh_hot ∩ ranges) == ranges` invariant
    //    AND `fresh_hot ⊆ hot_runs` across mixed repeated-fresh (`b0`), repeated-frame-cooling
    //    (`b1`), cold evicted one-shot (`b2`), and brand-new one-shot wall-cooling (`b3`)!
    let b3 = base + 3 * HOT_BLOCK;
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_start + Duration::from_millis(4500), 509);
    keep_hot_in_at(&mut hb, &[b0 + 0x1000], t_start + Duration::from_millis(5000), 510); // repeated, 2 frames old -> fresh
    keep_hot_in_at(&mut hb, &[b1 + 0x1000], t_prev, 499);
    keep_hot_in_at(&mut hb, &[b1 + 0x1000], t_start, 500); // repeated, 12 frames old -> cooling margin (hot, not fresh)
    keep_hot_in_at(&mut hb, &[b3 + 0x1000], t_start + Duration::from_millis(4900), 511); // brand-new 1-shot, 1100 ms old -> wall cooling margin (hot, not fresh)
    let t_check = t_start + Duration::from_millis(6000);
    let (hot_runs, hot_n) = hot_runs_in_allocs_framed(&mut hb, &ranges, &allocs, t_check, 512, keep, 16, max_keep, 0);
    assert_eq!(hot_n, 3);
    assert!(fresh_hot_blocks_into_in_framed(&hb, t_check, 512, keep, 16, max_keep, &mut fresh));
    assert_eq!(fresh, vec![b0]);
    let mut cold = Vec::new();
    cold_walk_ranges_into(&ranges, &fresh, &mut cold);
    for blk_idx in 0..4usize {
        let addr = base + blk_idx * HOT_BLOCK;
        let in_fresh = fresh.contains(&addr);
        let in_cold = cold.iter().any(|&(cb, cl)| cb <= addr && addr + HOT_BLOCK <= cb + cl);
        let in_hot = hot_runs.iter().any(|&(hb_b, hb_l)| hb_b <= addr && addr + HOT_BLOCK <= hb_b + hb_l);
        assert!(in_fresh ^ in_cold, "exact partition failed at block {blk_idx}");
        assert!(!in_fresh || in_hot, "fresh_hot must be a subset of hot_runs at block {blk_idx}");
        assert!(in_hot || in_cold, "zero blind spot invariant failed at block {blk_idx}");
    }
}

#[test]
fn console_heap_write_seeds_hot_block() {
    if !hot_looks() {
        return;
    }
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut backing = [0u32; 8];
    let at = backing.as_mut_ptr() as usize;
    let blk = at & !(HOT_BLOCK - 1);
    let had_hot = {
        let mut g = HOT.lock().unwrap();
        let existed = g.is_some();
        let h = g.get_or_insert_with(HotBlocks::default);
        h.hot.remove(&blk);
        existed
    };
    let slot = super::super::super::console_heap::Slot {
        generation: 1,
        at,
        index: 0,
        pc_srv: 0,
        pc_uav: 0,
        pc_gpu_uav: 0,
        sampler: false,
        shared_srv: 0,
        k: 0,
        remaining: 1,
    };
    let words = [0x1122_3344u32, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
    super::super::super::console_heap::write(&slot, &words);
    assert_eq!(&backing[..4], &words);
    {
        let mut g = HOT.lock().unwrap();
        let h = g.as_mut().unwrap();
        assert!(
            h.hot.contains_key(&blk),
            "console_heap::write must seed the written slot's hot block for UCL_WATCH_HOT=1"
        );
        h.hot.remove(&blk);
        if !had_hot && h.hot.is_empty() {
            *g = None;
        }
    }
}

#[test]
fn title_bytes_kept_cap_scales_with_host_wine_and_pressure() {
    use crate::hle::d3d12x::governor::Level;
    let healthy_win = title_bytes_kept_cap_for(false, Some(32 << 30), false, Level::Green);
    let tight_win = title_bytes_kept_cap_for(false, Some(16 << 30), false, Level::Green);
    let unknown_win = title_bytes_kept_cap_for(false, None, false, Level::Green);
    let wine = title_bytes_kept_cap_for(true, Some(32 << 30), false, Level::Green);
    let low_phys = title_bytes_kept_cap_for(false, Some(32 << 30), true, Level::Green);
    let soft = title_bytes_kept_cap_for(false, Some(32 << 30), false, Level::Soft);
    let hard = title_bytes_kept_cap_for(false, Some(32 << 30), false, Level::Hard);
    let critical = title_bytes_kept_cap_for(true, Some(32 << 30), false, Level::Critical);

    assert_eq!(healthy_win, TITLE_BYTES_KEPT);
    assert_eq!(unknown_win, TITLE_BYTES_KEPT);
    assert_eq!(tight_win, 16 << 20);
    assert_eq!(wine, 8 << 20);
    assert_eq!(low_phys, 4 << 20);
    assert_eq!(soft, 4 << 20);
    assert_eq!(hard, 4 << 20);
    assert_eq!(critical, 4 << 20);
    for cap in [healthy_win, tight_win, unknown_win, wine, low_phys, soft, hard, critical] {
        assert!(cap <= TITLE_BYTES_KEPT);
    }
}
