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
