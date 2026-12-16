use super::*;

/// A pool tile freed is used again `COOL` after at the earliest, the oldest first and before
/// a tile of `free`. Before, it went to `free` and was the next one taken.
#[test]
fn a_freed_pool_tile_cools_before_it_is_used_again() {
    let t0 = std::time::Instant::now();
    let ms = |n: u64| t0 + std::time::Duration::from_millis(n);
    let mut free = FreePools::new();
    let mut cooling: VecDeque<((u32, u32), std::time::Instant)> = VecDeque::new();
    cooling.push_back(((0, 5), ms(0)));
    cooling.push_back(((0, 6), ms(10)));
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(1999)), None, "freed 1999 ms ago: still cooling");
    assert!(!cooled(&cooling, ms(1999)));
    free.push((1, 9));
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(1999)), Some((1, 9)), "a free tile meanwhile");
    assert!(cooled(&cooling, ms(2000)));
    free.push((1, 8));
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(2005)), Some((0, 5)), "cooled: before a free tile");
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(2005)), Some((1, 8)), "the next one freed 10 ms later is not");
    cooling.push_back(((2, 1), ms(20)));
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(5000)), Some((0, 6)), "the oldest first");
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(5000)), Some((2, 1)));
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(5000)), None);
}

/// The tile mapping line gives the calls and tiles since the counts before, by kind of window.
#[test]
fn the_tile_mapping_line_counts_since_the_last() {
    let before = [1, 10, 2, 20, 3, 30, 4, 40];
    assert_eq!(tile_calls_line(&before, &before), None, "no call: no line");
    let now = [2, 74, 2, 20, 3, 30, 7, 41];
    assert_eq!(
        tile_calls_line(&now, &before).as_deref(),
        Some("sparse windows 1 calls mapping 64 tiles, 0 calls unmapping 0 tiles; GPU views 0 calls mapping 0 tiles, 3 calls unmapping 1 tiles")
    );
}

/// The GPU-view diagnostics: the poison pattern a switch names, the keep decision within the
/// cap, the buckets of the submits a tile was away, and the line of the counts since the last.
#[test]
fn view_diag_switches_buckets_and_line() {
    assert_eq!(poison_pattern(None), None);
    assert_eq!(poison_pattern(Some("1")), Some(0x7FC0_DEAD));
    assert_eq!(poison_pattern(Some("0x0000BEEF")), Some(0xBEEF));
    assert_eq!(poison_pattern(Some("0x0")), None, "a zero pattern is no poison");
    assert_eq!(poison_pattern(Some("0xnope")), None);
    assert!(!keep_view_tile(false, 1, 10), "off: given back");
    assert!(keep_view_tile(true, 10, 10), "at the cap with this tile: kept");
    assert!(!keep_view_tile(true, 11, 10), "past it (a placed buffer's tiles): given back");
    let buckets: Vec<usize> = [0, 1, 2, 8, 9, 64, 65, u64::MAX].into_iter().map(back_bucket).collect();
    assert_eq!(buckets, vec![0, 0, 1, 1, 2, 2, 3, 3]);
    let mut before = [0u64; VS];
    before[VS_NOW] = 5;
    assert_eq!(view_stats_line(&before, &before), None, "nothing counted: no line");
    let mut now = [7, 3, 2, 1, 4, 0, 1, 0, 3 << 19, 20, 6, 9, 1, 12, 0];
    for (n, b) in now.iter_mut().zip(before.iter_mut()).take(VS_NOW) {
        *b = 1;
        *n += 1;
    }
    assert_eq!(
        view_stats_line(&now, &before).as_deref(),
        Some("GPU-view tiles (2 s): 7 asked for, 3 filled, 2 given back, 1 kept; back after 0-1 / 2-8 / 9-64 / more submits: 4 / 0 / 1 / 0 (1.5 MB filled again); 6 of 20 submits left asked tiles waiting; now 9 with video memory, 1 kept, 12 waiting, 0 refused")
    );
}

/// `UCL_VIEW_KEEP`: a tile whose CPU view is decommitted stays mapped where it is (kept, not
/// parked, so no submit unmaps it), and is taken back from there once its CPU tile is written
/// again, counted in the bucket of the submits it was away.
#[test]
fn a_kept_tile_stays_mapped_and_comes_back() {
    unsafe {
        let Some(mut v) = Views::new(191) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        (v.s.diag.keep, v.s.diag.stats) = (true, true);
        v.commit(0, 1);
        v.write(0, 1, 9);
        v.s.asks.push(w);
        v.s.map_mirrors();
        v.submit(&[]);
        let pool = v.s.mapped[&w].pool;
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        assert_eq!((v.s.kept.get(&w), v.s.parked.get(&w)), (Some(&pool), None));
        assert_eq!((v.s.mirrored, v.s.counts.given_back, v.s.diag.kept), (0, 0, 1));
        v.submit(&[]);
        assert_eq!(v.s.kept.get(&w), Some(&pool), "no submit unmaps it");
        v.commit(0, 1);
        *((c + 5 * PAGE) as *mut u8) = 1;
        v.s.mirror_writes(&[c + 5 * PAGE], PAGE);
        assert_eq!((v.s.mapped[&w].pool, v.s.kept.get(&w)), (pool, None), "back from kept");
        assert_eq!((v.s.diag.back, v.s.diag.back_bytes), ([1, 0, 0, 0], TILE as u64), "away one submit");
        v.submit(&[c + 5 * PAGE]);
    }
}

/// `UCL_VIEW_POISON`: a tile of the window without video memory reads the pattern, one with
/// it what was filled there, and one given back the pattern again once a submit unmaps it.
#[test]
fn a_tile_without_video_memory_reads_the_poison() {
    unsafe {
        let Some(mut v) = Views::new(193) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.s.poison_windows(0x7FC0_DEAD);
        assert!(v.s.poison.is_some(), "a poison tile");
        let buf = v.buf.clone();
        let poison: Vec<u8> = std::iter::repeat_n(0x7FC0_DEADu32.to_le_bytes(), 8).flatten().collect();
        assert_eq!(v.gpu_bytes(&buf, 0, 32), poison);
        assert_eq!(v.gpu_bytes(&buf, 192 * TILE + 0x40, 32), poison, "every tile");
        v.commit(0, 1);
        v.write(0, 1, 11);
        v.s.asks.push(w);
        v.s.map_mirrors();
        v.submit(&[]);
        assert_eq!(v.gpu_bytes(&buf, 0, 32), v.cpu_tile(0)[..32].to_vec(), "filled");
        assert_eq!(v.gpu_bytes(&buf, TILE, 32), poison, "the next tile still has none");
        v.s.source_decommitted_in(c, TILE);
        assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
        v.submit(&[]);
        assert_eq!(v.gpu_bytes(&buf, 0, 32), poison, "given back");
    }
}

/// A pool goes when all its tiles are free or cooled: one with a tile still cooling stays.
#[test]
fn a_pool_with_a_tile_still_cooling_is_not_retired() {
    let t0 = std::time::Instant::now();
    let ms = |n: u64| t0 + std::time::Duration::from_millis(n);
    // pool 1 free but its last tile, freed at 0 ms; pool 0 free but its first, freed at 1500 ms
    let mut free = FreePools::new();
    for t in 0..POOL_TILES - 1 {
        free.push((1, t));
    }
    for t in 1..POOL_TILES {
        free.push((0, t));
    }
    let cooling = VecDeque::from([((1, POOL_TILES - 1), ms(0)), ((0, 0), ms(1500))]);
    assert!(free_heaps(&free, &cooling, 2, ms(1999)).is_empty(), "their last tiles are cooling");
    assert_eq!(free_heaps(&free, &cooling, 2, ms(2000)), vec![1], "pool 1's cooled");
    assert_eq!(free_heaps(&free, &cooling, 2, ms(3500)), vec![0, 1]);
    let mut partial = FreePools::new();
    for t in 1..POOL_TILES - 1 {
        partial.push((1, t));
    }
    for t in 1..POOL_TILES {
        partial.push((0, t));
    }
    assert_eq!(free_heaps(&partial, &cooling, 2, ms(3500)), vec![0], "a tile of pool 1 in use");
}

/// `reuse_tile` packs the fullest partially-used pool heap rather than handing out the oldest
/// cooled tile from a nearly-empty heap, so draining heaps become completely empty and retire.
/// Before, FIFO `cooling.pop_front()` re-pinned the nearly-empty heap with new allocations.
#[test]
fn reuse_tile_packs_fuller_heaps_so_nearly_empty_pools_retire() {
    let t0 = std::time::Instant::now();
    let ms = |n: u64| t0 + std::time::Duration::from_millis(n);
    let mut free = FreePools::new();
    let mut cooling: VecDeque<((u32, u32), std::time::Instant)> = VecDeque::new();
    // Pool 1 is almost empty (1000 tiles freed earlier at 0 ms, only 24 still live).
    for t in 24..POOL_TILES {
        cooling.push_back(((1, t), ms(0)));
    }
    // Pool 0 is mostly full (only 24 tiles freed later at 10 ms, 1000 still live).
    for t in 0..24 {
        cooling.push_back(((0, t), ms(10)));
    }
    // Allocate 24 new tiles once both have cooled: all 24 must pack into fuller pool 0,
    // leaving draining pool 1 untouched.
    for _ in 0..24 {
        let (h, _) = reuse_tile(&mut free, &mut cooling, ms(2010)).expect("a packed tile");
        assert_eq!(h, 0, "must pack into fuller pool 0 instead of re-pinning draining pool 1");
    }
    assert_eq!(free.heap_len(0), 0, "pool 0 is completely packed");
    assert_eq!(free.heap_len(1), (POOL_TILES - 24) as usize, "pool 1 stayed untouched");

    // When pool 1's remaining 24 tiles free and cool, all of pool 1 is free and ready to retire.
    for t in 0..24 {
        cooling.push_back(((1, t), ms(2100)));
    }
    assert_eq!(free_heaps(&free, &cooling, 2, ms(4100)), vec![1]);

    // An all-free heap is skipped while a partially-used heap has space, and `has_empty_heap`
    // reports it so `retire_due` retires it even after `cooling` has been drained.
    free.push((0, 0));
    free.drain_cooling(&mut cooling, ms(4100));
    assert!(cooling.is_empty());
    assert!(free.has_empty_heap());
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(4100)), Some((0, 0)), "partial pool 0 before all-free pool 1");
    assert_eq!(free.heap_len(1), POOL_TILES as usize, "all-free pool 1 left intact for retirement");
    assert!(retire_due(&cooling, free.has_empty_heap(), ms(0), ms(4100)));
    // When no partial pool remains, the all-free pool is reused instead of creating a new heap.
    assert_eq!(reuse_tile(&mut free, &mut cooling, ms(4100)).map(|(h, _)| h), Some(1));
}

/// A GPU-view tile given back and unmapped at a submit is not the video memory of the next
/// tile asked for: that gets another, and the tile is used again once it cooled. Before, it
/// was the next tile taken, mapped, cleared and filled on the sparse queue while the title's
/// work submitted before could still read it.
#[test]
fn a_tile_given_back_is_not_used_again_before_it_cooled() {
    let _pressure_off = super::super::super::vram::set_test_local_pressure(false);
    unsafe {
        let Some(mut v) = Views::new(113) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 3);
        v.write(0, 3, 59);
        v.s.asks.push(w);
        v.submit(&[]);
        let pool = v.s.mapped[&w].pool;
        v.s.forget_mirrors_in(c, c + TILE);
        assert_eq!(v.s.parked.get(&w), Some(&pool));
        v.submit(&[]);
        // (unmapped at the submit, and quarantined until the GPU is past it)
        settle_quarantined(&mut v.s);
        assert_eq!(v.s.cooling.iter().map(|t| t.0).collect::<Vec<_>>(), vec![pool], "unmapped, cooling");
        v.s.asks.push(w + TILE);
        v.submit(&[]);
        assert_ne!(v.s.mapped[&(w + TILE)].pool, pool, "another tile");
        // (as 2 s later)
        for t in v.s.cooling.iter_mut() {
            t.1 = t.1.checked_sub(COOL).expect("an earlier instant");
        }
        v.s.asks.push(w + 2 * TILE);
        v.submit(&[]);
        assert_eq!(v.s.mapped[&(w + 2 * TILE)].pool, pool, "cooled: used again");
        assert!(v.s.cooling.is_empty());
    }
}

/// A submit that frees no tile tries to retire pools once a tile cooled or a heap waits to
/// go, `COOL` after the last try at the earliest.
#[test]
fn a_submit_with_nothing_freed_retires_pools_once_tiles_cooled() {
    let t0 = std::time::Instant::now();
    let ms = |n: u64| t0 + std::time::Duration::from_millis(n);
    // the last tile of a pool freed at 0 ms, by a flush that tried at 0 ms
    let cooling = VecDeque::from([((0, 0), ms(0))]);
    assert!(!retire_due(&cooling, false, ms(0), ms(1999)), "still cooling");
    assert!(retire_due(&cooling, false, ms(0), ms(2000)), "cooled");
    assert!(!retire_due(&cooling, false, ms(1000), ms(2000)), "tried 1 s ago");
    assert!(!retire_due(&VecDeque::new(), false, ms(0), ms(5000)), "nothing freed, nothing retired");
    assert!(retire_due(&VecDeque::new(), true, ms(0), ms(2000)), "a retired heap to drop");
    assert!(!retire_due(&VecDeque::new(), true, ms(500), ms(2000)));
}

/// A pool whose last tile a submit freed goes at a submit `COOL` later that frees none.
/// Before, only a submit that freed tiles retired pools, while those it freed still cooled:
/// the pool's 64 MB stayed until the title gave back another tile.
#[test]
fn a_pool_goes_once_its_last_tile_cooled_with_nothing_parked() {
    let _pressure_off = super::super::super::vram::set_test_local_pressure(false);
    unsafe {
        let Some(mut v) = Views::new(113) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 3);
        v.write(0, 3, 61);
        v.s.asks.push(w);
        v.submit(&[]);
        let pool = v.s.mapped[&w].pool;
        v.s.forget_mirrors_in(c, c + TILE);
        v.submit(&[]);
        // (unmapped at the submit, and quarantined until the GPU is past it)
        settle_quarantined(&mut v.s);
        assert_eq!(v.s.cooling.iter().map(|t| t.0).collect::<Vec<_>>(), vec![pool], "unmapped, cooling");
        assert!(v.s.pools[pool.0 as usize].is_some(), "its last tile is cooling");
        v.submit(&[]);
        assert!(v.s.pools[pool.0 as usize].is_some(), "less than COOL later");
        // (as 2 s later)
        for t in v.s.cooling.iter_mut() {
            t.1 = t.1.checked_sub(COOL).expect("an earlier instant");
        }
        v.s.retire_tried = v.s.retire_tried.checked_sub(COOL).expect("an earlier instant");
        assert!(v.s.parked.is_empty());
        v.submit(&[]);
        assert!(v.s.pools[pool.0 as usize].is_none(), "retired with nothing parked");
        assert!(v.s.cooling.is_empty() && !v.s.free.has_pool(pool.0));
        assert_eq!(v.s.retired.len(), 1);
    }
}

/// A submit fills tiles from their CPU views up to `fill_pages` committed pages (not tiles):
/// the rest wait for the next submits in their order, and tiles asked for later wait behind
/// them. Before, a submit took 4096 tiles at once (256 MiB hashed and uploaded on the title's
/// thread with the state's lock held).
#[test]
fn a_submit_fills_a_bounded_amount_of_committed_memory_in_order() {
    unsafe {
        let Some(mut v) = Views::new(109) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 6);
        v.write(0, 6, 53);
        // four CPU tiles with one committed page each
        for k in 6..10 {
            assert!(!VirtualAlloc((c + k * TILE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            *((c + k * TILE) as *mut u64) = k as u64;
        }
        v.s.fill_pages = 2 * PAGES_PER_TILE;
        let shown = |s: &State| (0..10).filter(|&k| s.mapped.contains_key(&(w + k * TILE))).collect::<Vec<_>>();
        v.s.asks.extend((0..6).map(|k| w + k * TILE));
        v.submit(&[]);
        assert_eq!(shown(&v.s), vec![0, 1], "two whole tiles a submit");
        assert_eq!(v.s.mirror_src.len(), 6, "the rest are linked: their CPU tiles' writes are watched");
        // asked for after: behind the first ones
        v.s.asks.extend((6..10).map(|k| w + k * TILE));
        v.submit(&[]);
        assert_eq!(shown(&v.s), vec![0, 1, 2, 3]);
        v.submit(&[]);
        assert_eq!(shown(&v.s), vec![0, 1, 2, 3, 4, 5]);
        v.submit(&[]);
        assert_eq!(shown(&v.s), (0..10).collect::<Vec<_>>(), "four pages: in one submit");
        assert!(v.s.later.is_empty() && v.s.asks.is_empty());
        assert_eq!(v.s.counts.fill_bytes, (6 * PAGES_PER_TILE + 4) as u64 * PAGE as u64);
    }
}

/// A copy back the GPU is done with lands before a submit's tiles change: a page that was a
/// hole when it was recorded, committed and written in part since, does not take what the GPU
/// had there. Before, the submit cleared the hole first, and the copy put the GPU's bytes into
/// the page's zero chunks.
#[test]
fn copies_back_done_land_before_the_tiles_change() {
    unsafe {
        let Some(mut v) = Views::new(89) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        assert!(!VirtualAlloc(c as *const c_void, 8 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        v.s.asks.push(w);
        v.submit(&[]);
        assert_eq!(v.s.mapped[&w].holes, 0xFF00);
        // a copy back of the whole tile, done on the GPU
        let mut job = v.s.rb_job(TILE, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("readback job");
        std::ptr::write_bytes(job.ptr, 0xAB, TILE);
        job.copies.push((w, 0, TILE, v.s.mapped[&w].gen));
        let fence = || v.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        job.fences = Some((fence(), fence()));
        {
            let mut rq = v.s.readbacks.lock().unwrap();
            rq.job_seq += 1;
            job.seq = rq.job_seq;
            rq.rb_jobs.push_back(job);
        }
        RB_PENDING.fetch_add(1, Ordering::Release);
        // a page committed and written in part since
        let p = c + 9 * PAGE;
        assert!(!VirtualAlloc(p as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        *(p as *mut u64) = 0x600D;
        v.submit(&[p]);
        assert!(v.s.readbacks.lock().unwrap().rb_jobs.is_empty(), "the copy landed");
        assert_eq!(*((c + 0x40) as *const u8), 0xAB, "in the pages committed then");
        assert_eq!(v.s.mapped[&w].holes, 0xFF00 & !(1 << 9));
        assert_eq!(*(p as *const u64), 0x600D);
        assert!(std::slice::from_raw_parts((p + 8) as *const u8, PAGE - 8).iter().all(|&b| b == 0), "not in the page committed since");
    }
}

/// Real call-site test of `State::take_tile` under `UCL_LOCAL_BUDGET` while `STATE` is held:
/// - over soft local budget with healthy `CreateHeap`, wakes `ucl-local-reclaim` asynchronously on
///   a separate thread (`worker_tid != caller_tid`, `!state_held_by_current_thread()`), preventing
///   the `STATE -> Lease` deadlock, AND still returns `Some(...)` (never refusing sparse window
///   tiles to `None` solely due to soft local budget);
/// - on genuine `CreateHeap` OOM (`FAIL_HEAPS`), retries after `reclaim_local_sparse()`, returns
///   `None`, and increments `tile_none_count()`.
#[test]
fn take_tile_budget_refusal_wakes_reclaim_off_state_thread() {
    use std::sync::mpsc;
    const MB: u64 = 1 << 20;

    let Some(mut v) = (unsafe { Views::new(197) }) else {
        return crate::gpu::recomp::runner::skip_test("no reserved buffers");
    };
    let _vram = crate::hle::d3d12x::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = crate::hle::d3d12x::vram::test_local_budget_global_lock();
    crate::hle::d3d12x::vram::reset_global_local_budget_for_test();

    let caller_tid = std::thread::current().id();
    let done_before = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
    let none_before = tile_none_count();
    let (tx, rx) = mpsc::channel();
    let _hook = crate::hle::d3d12x::vram::set_test_local_reclaim_hook(move |worker_tid, before, alloc| {
        let _ = tx.send((worker_tid, state_held_by_current_thread(), before, alloc));
        Some(7420 * MB)
    });
    let _budget = crate::hle::d3d12x::vram::set_test_local_budget(Some(7400 * MB), Some(Box::new(|| Some(7450 * MB))));

    // 1. Over soft local budget with healthy CreateHeap -> wakes async reclaim off STATE thread
    //    AND still succeeds (never leaves sparse window tiles NULL solely due to local budget).
    let got = {
        let _state_lock = STATE.lock().unwrap();
        let _held = holding(Holder::Other);
        assert!(state_held_by_current_thread());
        unsafe { v.s.take_tile() }
    };
    assert!(got.is_some(), "over-budget take_tile with healthy GPU must still return Some");
    assert_eq!(tile_none_count(), none_before, "soft local budget must not increment sparse_tile_none");

    let (worker_tid, worker_held_state, before, alloc) = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("ucl-local-reclaim worker must run asynchronously");
    assert_ne!(worker_tid, caller_tid, "reclaim must never run inline on the STATE-holding thread");
    assert!(!worker_held_state, "reclaim worker must not hold sparse STATE");
    assert_eq!(before, 7450 * MB);
    assert_eq!(alloc, POOL_TILES as u64 * TILE as u64);

    // Wait for `finish_reclaim_sample` to complete on `ucl-local-reclaim` before releasing
    // `_global`, so a late write cannot overwrite the next serialized test's reset tracker.
    crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(
        done_before,
        std::time::Duration::from_secs(5),
    );

    // 2. Genuine CreateHeap OOM (after draining free tiles) -> retries after reclaim_local_sparse,
    //    returns None, and increments sparse_tile_none.
    v.s.free.clear();
    v.s.retired.clear();
    let oom_got = {
        let _state_lock = STATE.lock().unwrap();
        let _held = holding(Holder::Other);
        FAIL_HEAPS.with(|f| f.set(10));
        let res = unsafe { v.s.take_tile() };
        let remaining = FAIL_HEAPS.with(|f| f.get());
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(remaining, 8, "genuine OOM must attempt CreateHeap, run reclaim_local_sparse, and retry once");
        res
    };
    assert!(oom_got.is_none(), "genuine CreateHeap OOM must return None");
    assert_eq!(tile_none_count(), none_before + 1, "genuine OOM must increment sparse_tile_none");
    drop(_budget);
    crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
}

/// Real call-site tests of `buffer_tiles`, `ensure_mapped`, and `remap_mirrors` under both
/// `UCL_LOCAL_BUDGET` unset (exact legacy behaviour) and `UCL_LOCAL_BUDGET` active (bounded
/// retries + `short_of_memory()` on `ensure_mapped`).
#[test]
fn budget_gated_batch_mirror_and_ensure_mapped_preserve_legacy_when_unset() {
    const MB: u64 = 1 << 20;

    // Helper: set up 3 pinned aliased mirror tiles in `v` and unmap them in `kernelx::mirrors`
    // so `remap_mirrors` takes the `Under::Nothing` + `pinned && no_source() != 0` path and must
    // call `take_tile()` for each tile (since `alias_has_other_holder` blocks reusing `parked`).
    unsafe fn run_pinned_remap_case(v: &mut Views, budget: Option<u64>) -> u32 {
        let (w, c) = (v.w, v.c);
        v.commit(0, 3);
        let dummy_other_base = w + 10 * TILE;
        for i in 0..3usize {
            let wi = w + i * TILE;
            let ci = c + i * TILE;
            let tile = (0u32, i as u32);
            v.s.link_mirror(wi, ci);
            v.s.insert_tile(wi, TileEntry { src: ci, gen: next_gen(), not_before: 1, ..TileEntry::with_holes(tile, 0) });
            v.s.mirrored += 1;
            *v.s.pinned.entry(tile).or_default() += 1;
            let holders = v.s.aliased_tiles.entry(tile).or_default();
            holders.insert(wi);
            holders.insert(dummy_other_base + i * TILE);
            v.s.remaps.push(wi);
        }
        // Unmap the 3 view tiles in `kernelx::mirrors` so `tile_shows(wi)` returns `Under::Nothing`
        // (kind=2 unmap does not depend on UMA or physical pool pages).
        map_pages_at(w, &[[2, 0, 3]], 0, 0);
        assert!(matches!(tile_shows(w), Under::Nothing), "unmapped view tile must show Under::Nothing");
        let query = budget.map(|_| Box::new(|| Some(1000 * MB)) as Box<dyn FnMut() -> Option<u64>>);
        let _guard = crate::hle::d3d12x::vram::set_test_local_budget(budget, query);
        FAIL_HEAPS.with(|f| f.set(10));
        v.s.remap_mirrors();
        let used = 10 - FAIL_HEAPS.with(|f| f.get());
        FAIL_HEAPS.with(|f| f.set(0));
        used
    }

    unsafe {
        // --- Case 1: UCL_LOCAL_BUDGET UNSET (legacy PS5 / default behaviour must be exact) ---
        let Some(mut v_off) = Views::new(199) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let (w, c) = (v_off.w, v_off.c);
        v_off.commit(0, 3);
        for i in 0..3usize {
            v_off.s.link_mirror(w + i * TILE, c + i * TILE);
        }
        {
            let _off = crate::hle::d3d12x::vram::set_test_local_budget(None, None);
            FAIL_HEAPS.with(|f| f.set(10));
            let tiles = v_off.s.buffer_tiles(w, 3 * TILE);
            let used = 10 - FAIL_HEAPS.with(|f| f.get());
            FAIL_HEAPS.with(|f| f.set(0));
            assert!(tiles.is_empty());
            assert_eq!(used, 6, "with UCL_LOCAL_BUDGET unset, buffer_tiles must keep exact MirrorForce::Always behaviour (6 CreateHeap calls)");

            v_off.s.no_memory = None;
            FAIL_HEAPS.with(|f| f.set(10));
            v_off.s.ensure_mapped(w + 4 * TILE, 3 * TILE, |_| (0xFFFF, 0));
            let used_em = 10 - FAIL_HEAPS.with(|f| f.get());
            FAIL_HEAPS.with(|f| f.set(0));
            assert_eq!(used_em, 2);
            assert!(!v_off.s.short_of_memory(), "with UCL_LOCAL_BUDGET unset, ensure_mapped must not set no_memory");
        }
        let Some(mut v_remap_off) = Views::new(211) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let remap_used_off = run_pinned_remap_case(&mut v_remap_off, None);
        assert_eq!(remap_used_off, 6, "with UCL_LOCAL_BUDGET unset, remap_mirrors must keep exact MirrorForce::Always behaviour");

        // --- Case 2: UCL_LOCAL_BUDGET ACTIVE (bounded retries + no_memory in ensure_mapped) ---
        let _vram = crate::hle::d3d12x::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = crate::hle::d3d12x::vram::test_local_budget_global_lock();
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
        let Some(mut v_on) = Views::new(223) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let (w2, c2) = (v_on.w, v_on.c);
        v_on.commit(0, 3);
        for i in 0..3usize {
            v_on.s.link_mirror(w2 + i * TILE, c2 + i * TILE);
        }
        {
            let _on = crate::hle::d3d12x::vram::set_test_local_budget(Some(7400 * MB), Some(Box::new(|| Some(1000 * MB))));
            FAIL_HEAPS.with(|f| f.set(10));
            let tiles = v_on.s.buffer_tiles(w2, 3 * TILE);
            let used = 10 - FAIL_HEAPS.with(|f| f.get());
            FAIL_HEAPS.with(|f| f.set(0));
            assert!(tiles.is_empty());
            assert_eq!(used, 2, "with UCL_LOCAL_BUDGET active, 3-tile buffer_tiles must stop after 1 failure (2 CreateHeap calls), got {used}");
            assert!(v_on.s.short_of_memory());

            v_on.s.no_memory = None;
            FAIL_HEAPS.with(|f| f.set(10));
            v_on.s.ensure_mapped(w2 + 4 * TILE, 3 * TILE, |_| (0xFFFF, 0));
            let used_em = 10 - FAIL_HEAPS.with(|f| f.get());
            FAIL_HEAPS.with(|f| f.set(0));
            assert_eq!(used_em, 2);
            assert!(v_on.s.short_of_memory(), "with UCL_LOCAL_BUDGET active, ensure_mapped None path must set short_of_memory()");
        }
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
        let Some(mut v_remap_on) = Views::new(227) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let remap_used_on = run_pinned_remap_case(&mut v_remap_on, Some(7400 * MB));
        assert_eq!(remap_used_on, 2, "with UCL_LOCAL_BUDGET active, 3-tile remap_mirrors must stop after 1 failure (2 CreateHeap calls), got {remap_used_on}");
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
    }
}

/// Real call-site test of placed buffers under `UCL_LOCAL_BUDGET`:
/// - over soft local budget with healthy `CreateHeap`, `place_buffer_in_with_owed` maps all 3
///   buffer tiles immediately (never leaves placed buffers with NULL tiles due to soft budget)
///   while waking `ucl-local-reclaim`;
/// - on genuine `CreateHeap` OOM (`FAIL_HEAPS`) under `UCL_LOCAL_BUDGET`, missing tiles are
///   recorded in `owed`, counted as `buffer tiles 3` on the 2 s local-budget line, and mapped +
///   pinned on retry once memory is available again;
/// - with `UCL_LOCAL_BUDGET` unset, simulated OOM leaves tiles out without queuing owed buffers.
#[test]
fn placed_buffer_refused_tiles_are_owed_counted_and_mapped_on_retry() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::MEM_RELEASE;
    const MB: u64 = 1 << 20;

    let _vram = crate::hle::d3d12x::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = crate::hle::d3d12x::vram::test_local_budget_global_lock();
    crate::hle::d3d12x::vram::reset_global_local_budget_for_test();

    unsafe {
        let (base, s) = test_state_with_reserved(9);
        let dev = s.dev.clone();
        let state_lock = Mutex::new(Some(s));
        let forgotten = Mutex::new(Vec::<usize>::new());
        let owed = Mutex::new(FxHashMap::<usize, OwedBuffer>::default());
        let owed_cnt = AtomicUsize::new(0);

        let desc = buffer_desc((3 * TILE) as u64);
        let make_reserved_buf = |d: &D3D12_RESOURCE_DESC| -> Option<(crate::util::HRESULT, *mut c_void)> {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).ok()?;
            Some((0, r?.into_raw()))
        };

        // 0. Over soft local budget with healthy CreateHeap -> all 3 tiles map immediately (0 owed).
        let usage = Arc::new(AtomicU64::new(7450 * MB));
        let _hook = crate::hle::d3d12x::vram::set_test_local_reclaim_hook(|_, _, _| Some(7420 * MB));
        let usage_q = Arc::clone(&usage);
        let _budget = crate::hle::d3d12x::vram::set_test_local_budget(
            Some(7400 * MB),
            Some(Box::new(move || Some(usage_q.load(Ordering::Acquire)))),
        );

        let done0 = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
        let mut buf0_raw = std::ptr::null_mut();
        let placed0 = place_buffer_in_with_owed(
            &state_lock,
            &forgotten,
            Some((&owed, &owed_cnt)),
            base + 6 * TILE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf0_raw = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        assert_eq!(placed0, Some((0, 0)));
        assert!(!buf0_raw.is_null());
        crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(
            done0,
            std::time::Duration::from_secs(5),
        );
        assert_eq!(owed_cnt.load(Ordering::Acquire), 0, "soft local budget must not refuse placed buffer tiles");
        assert_eq!(state_lock.lock().unwrap().as_ref().unwrap().buffers[&(buf0_raw as usize)].len(), 3);

        // 1. Genuine CreateHeap OOM (FAIL_HEAPS) under UCL_LOCAL_BUDGET -> all 3 buffer tiles are
        //    recorded as owed and counted on the 2 s line.
        {
            let mut g = state_lock.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.retired.clear();
        }
        let mut buf_raw = std::ptr::null_mut();
        FAIL_HEAPS.with(|f| f.set(10));
        let placed = place_buffer_in_with_owed(
            &state_lock,
            &forgotten,
            Some((&owed, &owed_cnt)),
            base,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf_raw = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed, Some((0, 0)));
        assert!(!buf_raw.is_null());

        assert_eq!(owed_cnt.load(Ordering::Acquire), 1, "placed buffer with OOM-refused tiles must be queued as owed");
        assert_eq!(owed.lock().unwrap()[&(buf_raw as usize)].missing, vec![base, base + TILE, base + 2 * TILE]);
        assert!(state_lock.lock().unwrap().as_ref().unwrap().buffers[&(buf_raw as usize)].is_empty());
        let line = crate::hle::d3d12x::vram::local_budget_status_line(
            Some(crate::hle::d3d12x::memory_report::Segment { usage: 7420 * MB, budget: 0 }),
            None,
        )
        .expect("status line");
        assert!(line.contains("buffer tiles 3"), "2 s line must count refused buffer tiles: {line}");

        // 2. Non-forced retry while still inside `short_of_memory()` maps 0 new tiles and keeps owed entry.
        assert_eq!(retry_owed_buffers_in(&state_lock, &forgotten, &owed, Some(&owed_cnt), false), 0);
        assert_eq!(owed_cnt.load(Ordering::Acquire), 1);

        // 3. Usage drops under budget -> forced retry maps & pins all 3 tiles and clears owed queue.
        usage.store(7000 * MB, Ordering::Release);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
        let mapped_now = retry_owed_buffers_in(&state_lock, &forgotten, &owed, Some(&owed_cnt), true);
        assert_eq!(mapped_now, 3, "retry_owed_buffers must map all 3 refused buffer tiles");
        assert_eq!(owed_cnt.load(Ordering::Acquire), 0);
        assert!(owed.lock().unwrap().is_empty());
        {
            let g = state_lock.lock().unwrap();
            let s = g.as_ref().unwrap();
            let mapped_tiles = &s.buffers[&(buf_raw as usize)];
            assert_eq!(mapped_tiles.len(), 3);
            for &(t, tile) in mapped_tiles {
                assert_eq!(s.pinned.get(&tile).copied(), Some(1), "mapped buffer tile must be pinned");
                assert_eq!(s.pinned_at.get(&(t, tile)).copied(), Some(1));
            }
        }

        // 4. With UCL_LOCAL_BUDGET unset, simulated OOM leaves tiles out without queuing owed buffers.
        drop(_budget);
        let _off = crate::hle::d3d12x::vram::set_test_local_budget(None, None);
        let mut buf2_raw = std::ptr::null_mut();
        // Drain free pool tiles so the next 3 tiles must attempt CreateHeap (which FAIL_HEAPS fails).
        {
            let mut g = state_lock.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
        }
        FAIL_HEAPS.with(|f| f.set(10));
        let placed2 = place_buffer_in_with_owed(
            &state_lock,
            &forgotten,
            Some((&owed, &owed_cnt)),
            base + 3 * TILE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf2_raw = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed2, Some((0, 0)));
        assert_eq!(owed_cnt.load(Ordering::Acquire), 0, "unset UCL_LOCAL_BUDGET must not queue owed buffers");

        // Cleanup buffers and isolated state cleanly.
        if let Some(s) = state_lock.lock().unwrap().as_mut() {
            forget_in(s, buf0_raw as usize);
            forget_in(s, buf_raw as usize);
            forget_in(s, buf2_raw as usize);
            assert!(s.pinned.is_empty() && s.pinned_at.is_empty());
            s.wait_for(s.value);
        }
        drop(ID3D12Resource::from_raw(buf0_raw));
        drop(ID3D12Resource::from_raw(buf_raw));
        drop(ID3D12Resource::from_raw(buf2_raw));
        drop(state_lock.lock().unwrap().take());
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        drop(_off);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
    }
}

#[test]
fn retain_sorted_intersection_is_exact_and_linear() {
    let mut a = vec![10, 20, 30, 40, 50];
    retain_sorted_intersection(&mut a, &[20, 35, 40, 60]);
    assert_eq!(a, vec![20, 40]);

    let mut b = vec![1, 2, 3];
    retain_sorted_intersection(&mut b, &[]);
    assert!(b.is_empty());

    let mut c = vec![1, 2, 3];
    retain_sorted_intersection(&mut c, &[1, 2, 3]);
    assert_eq!(c, vec![1, 2, 3]);

    let mut d = vec![1, 3, 5];
    retain_sorted_intersection(&mut d, &[2, 4, 6]);
    assert!(d.is_empty());
}

/// Review findings #3 & #5: end-to-end production-wiring test in an isolated child process driving
/// global `STATE` + global `OWED_BUFFERS`:
/// A. Steady-state `before_execute_with_writes` skips `retry_owed_buffers(false)` with zero passes
///    while `RECLAIM_OPEN_EPOCH` has not moved; once epoch/budget open, `before_execute_with_writes`
///    itself maps all owed tiles;
/// B. `ucl-local-reclaim` worker's `sparse::retry_owed_buffers(true)` maps owed tiles after
///    `place_buffer_in` publishes `OWED_BUFFERS_COUNT`;
/// C. `place_buffer_in_with_owed`'s Dekker `RECLAIM_OPEN_EPOCH` inline retry catches the worker
///    finishing before `OWED_BUFFERS` insertion;
/// D. `real::resource_calls::res_release` lifetime gate (`lock_owed_buffer_lifetime` /
///    `forget_owed_buffer_locked`) removes an adopted owed buffer immediately on final Release
///    even while `late_release` holds the buffer (and blocks while `OWED_BUFFERS` is locked);
/// E. When reclaim ends still over budget and usage later drops with zero new refusals/submits,
///    `ucl-local-reclaim`'s periodic timer poll bumps `RECLAIM_OPEN_EPOCH` and maps owed tiles.
#[test]
fn global_owed_buffers_production_wiring_submit_worker_dekker_and_res_release() {
    const CHILD: &str = "UCL_TEST_CHILD_GLOBAL_OWED_BUFFERS";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::sparse::tests::tile_reuse::global_owed_buffers_production_wiring_submit_worker_dekker_and_res_release",
            CHILD,
            "global OWED_BUFFERS production wiring (submit, worker, dekker, res_release, timer)",
        );
        return;
    }

    use crate::hle::d3d12x::{late_release, real};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::MEM_RELEASE;
    const MB: u64 = 1 << 20;

    unsafe {
        let (base, s) = test_state_with_reserved(18);
        let dev = s.dev.clone();
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("CreateCommandQueue");
        *STATE.lock().unwrap() = Some(s);

        let desc = buffer_desc((3 * TILE) as u64);
        let make_reserved_buf = |d: &D3D12_RESOURCE_DESC| -> Option<(crate::util::HRESULT, *mut c_void)> {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).ok()?;
            Some((0, r?.into_raw()))
        };

        struct HookGateGuard(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
        impl HookGateGuard {
            fn close(&self) {
                *self.0 .0.lock().unwrap_or_else(|e| e.into_inner()) = false;
            }
            fn open(&self) {
                let (m, cv) = &*self.0;
                *m.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
        impl Drop for HookGateGuard {
            fn drop(&mut self) {
                self.open();
            }
        }

        let usage = Arc::new(AtomicU64::new(7450 * MB));
        let hook_after = Arc::new(AtomicU64::new(7420 * MB));
        let gate = Arc::new((std::sync::Mutex::new(true), std::sync::Condvar::new()));
        let usage_hook = Arc::clone(&usage);
        let hook_after_clone = Arc::clone(&hook_after);
        let hook_gate_clone = Arc::clone(&gate);
        let _hook = crate::hle::d3d12x::vram::set_test_local_reclaim_hook(move |_, _, _| {
            let (m, cv) = &*hook_gate_clone;
            let mut open = m.lock().unwrap_or_else(|e| e.into_inner());
            while !*open {
                open = cv.wait(open).unwrap_or_else(|e| e.into_inner());
            }
            let after = hook_after_clone.load(Ordering::Acquire);
            usage_hook.store(after, Ordering::Release);
            Some(after)
        });
        // Declared strictly AFTER `_hook` so unwinding opens the gate before `_hook` drops.
        let hook_gate = HookGateGuard(gate);
        let usage_q = Arc::clone(&usage);
        let _budget = crate::hle::d3d12x::vram::set_test_local_budget(
            Some(7400 * MB),
            Some(Box::new(move || Some(usage_q.load(Ordering::Acquire)))),
        );

        // --- Path A: global OWED_BUFFERS + steady-state zero-work gate + before_execute_with_writes retry ---
        let done0 = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
        let mut buf_a = std::ptr::null_mut();
        FAIL_HEAPS.with(|f| f.set(10));
        let placed_a = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            base,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf_a = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed_a, Some((0, 0)));
        crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(done0, std::time::Duration::from_secs(5));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 1);

        // Steady-state over-budget submits must skip retry_owed_buffers(false) with zero passes.
        let passes_before = TEST_OWED_RETRY_PASSES.load(Ordering::Relaxed);
        for _ in 0..5 {
            let _ = before_execute_with_writes(&queue, &[], 0, None, &[]);
        }
        assert_eq!(
            TEST_OWED_RETRY_PASSES.load(Ordering::Relaxed),
            passes_before,
            "steady-state submits while over budget must not run retry_owed_buffers_in"
        );
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 1);

        // Open budget and advance reclaim epoch (leaving `State::no_memory` set!) ->
        // `before_execute_with_writes` itself retries via `retry_owed_buffers(false)` and clears
        // `no_memory` on `reclaim_moved`, mapping all 3 tiles.
        usage.store(7000 * MB, Ordering::Release);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
        let _ = crate::hle::d3d12x::vram::test_local_budget_bump_sparse_reclaim_open_epoch();
        let _ = before_execute_with_writes(&queue, &[], 0, None, &[]);
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 0, "before_execute_with_writes must retry owed buffers");
        assert_eq!(STATE.lock().unwrap().as_ref().unwrap().buffers[&(buf_a as usize)].len(), 3);

        // --- Path B: `ucl-local-reclaim` worker's `sparse::retry_owed_buffers(true)` ---
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.no_memory = None;
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7000 * MB, Ordering::Release);
        hook_gate.close();
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();

        let done1 = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
        let mut buf_b = std::ptr::null_mut();
        FAIL_HEAPS.with(|f| f.set(10));
        let placed_b = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            base + 3 * TILE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf_b = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed_b, Some((0, 0)));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 1, "buf_b must be queued before worker runs");
        hook_gate.open();
        crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(done1, std::time::Duration::from_secs(5));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 0, "worker must call sparse::retry_owed_buffers(true)");
        assert_eq!(STATE.lock().unwrap().as_ref().unwrap().buffers[&(buf_b as usize)].len(), 3);

        // --- Path C: Dekker inline retry in `place_buffer_in_with_owed` ---
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.no_memory = None;
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7000 * MB, Ordering::Release);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();

        let done2 = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
        TEST_BEFORE_OWED_INSERT.with(|c| {
            *c.borrow_mut() = Some(Box::new(move |_| {
                // Wait for worker to finish completely BEFORE inserting into `OWED_BUFFERS`:
                // worker sees `OWED_BUFFERS_COUNT == 0`; ONLY the Dekker inline retry maps buf_c.
                FAIL_HEAPS.with(|f| f.set(0));
                crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(
                    done2,
                    std::time::Duration::from_secs(5),
                );
            }));
        });
        let mut buf_c = std::ptr::null_mut();
        FAIL_HEAPS.with(|f| f.set(10));
        let placed_c = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            base + 6 * TILE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf_c = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed_c, Some((0, 0)));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 0, "Dekker inline retry must clear OWED_BUFFERS");
        assert_eq!(STATE.lock().unwrap().as_ref().unwrap().buffers[&(buf_c as usize)].len(), 3);

        // --- Path D: `res_release` lifetime gate removes owed buffer immediately even with late_release ---
        assert!(late_release::enabled(), "test expects late_release enabled so forget_buffer is deferred");
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.no_memory = None;
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();

        let done3 = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
        let mut buf_d = std::ptr::null_mut();
        FAIL_HEAPS.with(|f| f.set(10));
        let placed_d = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            base + 9 * TILE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                real::adopt(raw, real::Kind::Resource);
                buf_d = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed_d, Some((0, 0)));
        crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(done3, std::time::Duration::from_secs(5));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 1);

        // Final Release through adopted `res_release`:
        // 1. Block `sparse::queue()` behind a fence so `late_release` genuinely holds `buf_d`
        //    (does NOT call `sparse::forget_buffer(buf_d)` until `gate.Signal(1)`).
        // 2. Hold `OWED_BUFFERS` across a spawned thread dropping `buf_d` -> proves
        //    `lock_owed_buffer_lifetime` serializes `res_release` against `OWED_BUFFERS` snapshots.
        // 3. Once `OWED_BUFFERS` unlocks, `res_release` finishes and `forget_owed_buffer_locked`
        //    clears `OWED_BUFFERS_COUNT` from 1 -> 0 IMMEDIATELY while `gate` is still blocked.
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
        {
            let q = STATE.lock().unwrap().as_ref().unwrap().queue.clone();
            q.Wait(&gate, 1).expect("queue.Wait");
            *QUEUE.lock().unwrap() = Some(q);
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let buf_d_addr = buf_d as usize;
        let owed_guard = OWED_BUFFERS.lock().unwrap();
        let releaser = std::thread::spawn(move || {
            let _ = entered_tx.send(());
            drop(ID3D12Resource::from_raw(buf_d_addr as *mut c_void));
            let _ = done_tx.send(());
        });
        entered_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("releaser entered");
        assert!(
            done_rx.recv_timeout(std::time::Duration::from_millis(80)).is_err(),
            "lock_owed_buffer_lifetime must serialize res_release while OWED_BUFFERS is locked"
        );
        drop(owed_guard);
        done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("releaser finished");
        releaser.join().unwrap();

        assert_eq!(
            OWED_BUFFERS_COUNT.load(Ordering::Acquire),
            0,
            "forget_owed_buffer_locked must clear OWED_BUFFERS immediately even while late_release holds resource"
        );
        assert!(OWED_BUFFERS.lock().unwrap().is_empty());

        // Unblock `sparse::queue()`, drain `late_release`.
        gate.Signal(1).expect("gate.Signal");
        late_release::drain_known(true);
        *QUEUE.lock().unwrap() = None;

        // --- Path E: Worker timer recovery for OWED_BUFFERS without any new refusal or submit ---
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.no_memory = None;
        }
        usage.store(7450 * MB, Ordering::Release);
        hook_after.store(7420 * MB, Ordering::Release);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
        let usage_poll = Arc::clone(&usage);
        let _poll_guard = crate::hle::d3d12x::vram::set_test_local_poll_usage(20, move || {
            Some(usage_poll.load(Ordering::Acquire))
        });
        let done4 = crate::hle::d3d12x::vram::test_local_reclaim_finished_count();
        let mut buf_e = std::ptr::null_mut();
        FAIL_HEAPS.with(|f| f.set(10));
        let placed_e = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            base + 12 * TILE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let (hr, raw) = make_reserved_buf(d)?;
                buf_e = raw;
                Some((hr, raw))
            },
            |raw| drop(ID3D12Resource::from_raw(raw)),
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(placed_e, Some((0, 0)));
        crate::hle::d3d12x::vram::wait_for_test_local_reclaim_finish(done4, std::time::Duration::from_secs(5));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 1);

        // Drop usage into the sparse-only gap `(budget - pages_pool_heap, budget - sparse_pool_heap]`
        // with ZERO new refusals / submits -> sparse-only timer poll must map buf_e AND bump the
        // sparse open epoch without moving the pages open epoch (review round-4 item A).
        // Pin pages pool heap to 16 MiB (256 pages) so the gap exists even on < 6.5 GiB GPUs
        // whose native tight-VRAM default is 4 MiB (same as sparse_heap).
        let _pool_override = crate::hle::d3d12x::vram::set_test_pool_pages_override(256);
        let pages_heap = crate::hle::d3d12x::vram::pages_pool_heap_bytes();
        let sparse_heap = super::pool_heap_bytes();
        let gap_usage = 7400 * MB - sparse_heap - 4 * MB;
        assert!(gap_usage + sparse_heap <= 7400 * MB && gap_usage + pages_heap > 7400 * MB);
        let pages_epoch_before = crate::hle::d3d12x::vram::local_budget_reclaim_open_epoch();
        let sparse_epoch_before = crate::hle::d3d12x::vram::local_budget_sparse_reclaim_open_epoch();
        usage.store(gap_usage, Ordering::Release);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while OWED_BUFFERS_COUNT.load(Ordering::Acquire) != 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            OWED_BUFFERS_COUNT.load(Ordering::Acquire),
            0,
            "worker timer poll must map owed buffer tiles once usage drops under sparse ceiling"
        );
        assert_eq!(STATE.lock().unwrap().as_ref().unwrap().buffers[&(buf_e as usize)].len(), 3);
        assert!(
            crate::hle::d3d12x::vram::local_budget_sparse_reclaim_open_epoch() > sparse_epoch_before,
            "sparse-only poll tick must bump SPARSE_RECLAIM_OPEN_EPOCH"
        );
        assert_eq!(
            crate::hle::d3d12x::vram::local_budget_reclaim_open_epoch(),
            pages_epoch_before,
            "sparse-only poll tick must NOT move pages RECLAIM_OPEN_EPOCH"
        );
        drop(_pool_override);

        // --- Path F: Real CreateHeap OOM while UNDER budget (zero budget refusal) still arms
        //     the worker timer poll via `note_local_budget_buffer_tiles_refused` and recovers ---
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.free.clear();
            s.no_memory = None;
        }
        usage.store(7000 * MB, Ordering::Release);
        crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
        FAIL_HEAPS.with(|f| f.set(4));
        let mut buf_f = std::ptr::null_mut();
        assert_eq!(
            place_buffer_in(
                &STATE,
                &FORGOTTEN,
                base + 15 * TILE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |d| {
                    let (hr, raw) = make_reserved_buf(d)?;
                    buf_f = raw;
                    Some((hr, raw))
                },
                |raw| drop(ID3D12Resource::from_raw(raw)),
            ),
            Some((0, 0))
        );
        FAIL_HEAPS.with(|f| f.set(0));
        assert_eq!(OWED_BUFFERS_COUNT.load(Ordering::Acquire), 1, "real CreateHeap OOM must record owed buffer");
        let deadline_f = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while OWED_BUFFERS_COUNT.load(Ordering::Acquire) != 0 && std::time::Instant::now() < deadline_f {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(
            OWED_BUFFERS_COUNT.load(Ordering::Acquire),
            0,
            "note_local_budget_buffer_tiles_refused must arm poll so non-budget-refusal owed tiles recover"
        );
        assert_eq!(STATE.lock().unwrap().as_ref().unwrap().buffers[&(buf_f as usize)].len(), 3);
        drop(_poll_guard);

        // Clean up all test resources cleanly.
        if let Some(s) = STATE.lock().unwrap().as_mut() {
            forget_in(s, buf_a as usize);
            forget_in(s, buf_b as usize);
            forget_in(s, buf_c as usize);
            forget_in(s, buf_e as usize);
            forget_in(s, buf_f as usize);
            s.wait_for(s.value);
        }
        drop(ID3D12Resource::from_raw(buf_a));
        drop(ID3D12Resource::from_raw(buf_b));
        drop(ID3D12Resource::from_raw(buf_c));
        drop(ID3D12Resource::from_raw(buf_e));
        drop(ID3D12Resource::from_raw(buf_f));
        drop(STATE.lock().unwrap().take());
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Regression test (#2163): `reclaim_under_pressure_deadline` with a stalled fence and an
/// already-elapsed caller deadline must NOT block for `FENCE_WAIT` (50 ms) or `LOCK_WAIT` (10 ms),
/// and must keep the unfenced retired heap deferred in `s.retired` until the fence completes.
#[test]
fn reclaim_under_pressure_deadline_skips_stalled_fence_wait_when_elapsed() {
    const CHILD: &str = "UCL_TEST_SPARSE_RECLAIM_DEADLINE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::sparse::tests::tile_reuse::reclaim_under_pressure_deadline_skips_stalled_fence_wait_when_elapsed",
            CHILD,
            "sparse reclaim_under_pressure_deadline elapsed deadline + stalled fence",
        );
        return;
    }

    use windows_sys::Win32::System::Memory::MEM_RELEASE;
    unsafe {
        let (base, mut s) = test_state_with_reserved(4);
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: (POOL_TILES as usize * TILE) as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        s.dev.CreateHeap(&heap_desc, &mut heap).expect("CreateHeap");
        let heap = heap.expect("heap");
        let stalled_val = s.value + 99;
        s.retired.push((heap, stalled_val, std::time::Instant::now()));
        *STATE.lock().unwrap() = Some(s);

        let elapsed_deadline = std::time::Instant::now().checked_sub(std::time::Duration::from_millis(1));
        let t0 = std::time::Instant::now();
        let stats = reclaim_under_pressure_deadline(None, true, elapsed_deadline);
        let took = t0.elapsed();
        assert!(
            took < std::time::Duration::from_millis(25),
            "expired deadline must skip 50 ms fence wait (took {took:?})"
        );
        assert_eq!(stats.pools_freed_bytes, 0, "stalled-fence retired heap must NOT be dropped");
        assert_eq!(
            STATE.lock().unwrap().as_ref().unwrap().retired.len(),
            1,
            "unfenced retired heap must stay deferred in s.retired"
        );

        // Once the fence reaches `stalled_val`, a subsequent non-blocking check frees it cleanly.
        {
            let g = STATE.lock().unwrap();
            let s = g.as_ref().unwrap();
            s.fence.Signal(stalled_val).expect("Signal");
        }
        let stats2 = reclaim_under_pressure_deadline(None, true, elapsed_deadline);
        assert_eq!(stats2.pools_freed_bytes, POOL_TILES as usize * TILE);
        assert!(STATE.lock().unwrap().as_ref().unwrap().retired.is_empty());

        drop(STATE.lock().unwrap().take());
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Item 2.1: `UCL_VIEW_MIRROR_CAP_MB` parsing/defaulting (tight <= 6 GiB native Windows vs
/// large > 6 GiB VRAM vs Wine/PS5 vs explicit env overrides).
#[test]
fn view_mirror_cap_defaults_and_env_parsing() {
    const GIB: u64 = 1 << 30;
    const MIB_TILES: usize = (1 << 20) / TILE;

    // Native Windows tight VRAM (<= 6 GiB, e.g. 5226 MiB or exact 6144 MiB) -> default 512 MiB.
    assert_eq!(parse_view_mirror_cap_tiles(None, false, Some(5226 << 20)), 512 * MIB_TILES);
    assert_eq!(parse_view_mirror_cap_tiles(None, false, Some(6 * GIB)), 512 * MIB_TILES);
    // Large VRAM (> 6 GiB) or unknown budget -> unbounded (0).
    assert_eq!(parse_view_mirror_cap_tiles(None, false, Some(8 * GIB)), 0);
    assert_eq!(parse_view_mirror_cap_tiles(None, false, None), 0);
    assert_eq!(parse_view_mirror_cap_tiles(None, false, Some(0)), 0);
    // Wine / PS5 -> unbounded (0) even on <= 6 GiB budget.
    assert_eq!(parse_view_mirror_cap_tiles(None, true, Some(5226 << 20)), 0);
    // Explicit env overrides work across all environments.
    assert_eq!(parse_view_mirror_cap_tiles(Some("0"), false, Some(5226 << 20)), 0);
    assert_eq!(parse_view_mirror_cap_tiles(Some("off"), false, Some(5226 << 20)), 0);
    assert_eq!(parse_view_mirror_cap_tiles(Some("256"), true, Some(16 * GIB)), 256 * MIB_TILES);
    assert_eq!(view_mirror_evict_target(512 * MIB_TILES), 448 * MIB_TILES);
}

/// Item 2.1: Cold LRU mirror eviction trims cold unpinned/GPU-idle mirrors down to ~87.5% of cap
/// while strictly protecting pinned, aliased, in-flight (`not_before > sparse_done`), current-submit,
/// and non-mirror (`src == 0`) sparse tiles.
#[test]
fn cold_mirror_eviction_respects_lru_pinned_aliased_and_inflight_tiles() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;
    unsafe {
        let (base, mut s) = test_state_with_reserved(16);
        // Set cap = 8 tiles -> evict target = 7 tiles (7/8).
        s.view_mirror_cap = 8;
        s.diag.submits = 20;
        let sparse_done = 10u64;

        // 1. Non-mirror title sparse tile (`src == 0`) -> must NEVER be touched.
        let title_w = base;
        s.insert_tile(title_w, TileEntry { last_used_submit: 1, not_before: 1, ..TileEntry::with_holes((0, 0), 0) });

        // Insert 12 mirror tiles (`mirrored == 12 > cap == 8`, need to evict 5 down to 7):
        let mk_mirror = |s: &mut State, idx: usize, last_used: u64, not_before: u64| -> (usize, (u32, u32)) {
            let w = base + idx * TILE;
            let c = 0x5000_0000 + idx * TILE;
            let pool = (1u32, idx as u32);
            s.link_mirror(w, c);
            s.insert_tile(
                w,
                TileEntry {
                    src: c,
                    gen: next_gen(),
                    not_before,
                    last_used_submit: last_used,
                    ..TileEntry::with_holes(pool, 0)
                },
            );
            s.mirrored += 1;
            (w, pool)
        };

        // Protected tiles despite old `last_used_submit`:
        let (w_pinned, p_pinned) = mk_mirror(&mut s, 1, 1, 1);
        *s.pinned.entry(p_pinned).or_default() += 1;

        let (w_aliased, p_aliased) = mk_mirror(&mut s, 2, 2, 1);
        s.aliased_tiles.entry(p_aliased).or_default().insert(w_aliased);

        let (w_inflight, _) = mk_mirror(&mut s, 3, 3, sparse_done + 1); // not_before > sparse_done
        let (w_recent, _) = mk_mirror(&mut s, 4, 19, 1); // last_used >= submits - 1
        let (w_filling, _) = mk_mirror(&mut s, 5, 4, 1);
        s.fill.push(w_filling);

        // Cold eligible mirror tiles with distinct LRU ages:
        let (w_cold_oldest1, _) = mk_mirror(&mut s, 6, 2, 1);
        let (w_cold_oldest2, _) = mk_mirror(&mut s, 7, 3, 1);
        let (w_cold_oldest3, _) = mk_mirror(&mut s, 8, 5, 1);
        let (w_cold_oldest4, _) = mk_mirror(&mut s, 9, 6, 1);
        let (w_cold_oldest5, _) = mk_mirror(&mut s, 10, 7, 1);
        let (w_cold_newer1, _) = mk_mirror(&mut s, 11, 12, 1);
        let (w_cold_newer2, _) = mk_mirror(&mut s, 12, 15, 1);

        assert_eq!(s.mirrored, 12);
        let evicted = s.evict_cold_mirrors_to_cap(sparse_done);
        assert_eq!(evicted, 5, "12 mirrored tiles with cap=8 (target=7) must evict 5 coldest eligible tiles");
        assert_eq!(s.mirrored, 7);

        // All 5 oldest eligible tiles were unlinked and moved to `parked` (for fence-safe quarantine).
        for w in [w_cold_oldest1, w_cold_oldest2, w_cold_oldest3, w_cold_oldest4, w_cold_oldest5] {
            assert!(!s.mapped.contains_key(&w), "cold tile {w:#x} must leave mapped");
            assert!(!s.mirror_src.contains_key(&w), "cold tile {w:#x} must be unlinked");
            assert!(s.parked.contains_key(&w), "cold tile {w:#x} must enter parked for GPU quarantine");
        }
        // Protected & newer tiles MUST remain mapped and untouched.
        for w in [title_w, w_pinned, w_aliased, w_inflight, w_recent, w_filling, w_cold_newer1, w_cold_newer2] {
            assert!(s.mapped.contains_key(&w), "protected/newer tile {w:#x} must remain mapped");
            assert!(!s.parked.contains_key(&w), "protected/newer tile {w:#x} must not be parked");
        }

        drop(s);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}
