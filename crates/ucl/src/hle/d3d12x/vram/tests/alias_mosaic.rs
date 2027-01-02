use super::*;
use crate::hle::d3d12x::memory_report::Segment;
use crate::hle::d3d12x::title_textures::{PlannedUploadItem, apply_rebound_delta_to_plan};

#[test]
fn private_cpu_levels_isolated_from_shared_pages_and_tail_rebind() {
    let now = Instant::now();
    let va_a = 0x2000_0000usize;
    let va_b = 0x2100_0000usize;

    // 1. Private CPU-level keys use the high-bit tag in `extra_pages`: distinct from regular
    //    `extra_pages` `(va, i)` keys and disjoint across distinct `raw_va`s (while preserving
    //    same-`raw_va` format-alias sharing).
    let key_a0 = Pages::private_level_extra_key(va_a, 0);
    let key_b0 = Pages::private_level_extra_key(va_b, 0);
    assert_ne!(key_a0, (va_a, 0), "private level keys must not collide with non-level extra_pages");
    assert_ne!(key_a0, key_b0, "distinct raw_va CPU textures must never share private level tiles");
    assert_eq!(
        key_a0,
        Pages::private_level_extra_key(va_a, 0),
        "identical raw_va format aliases share private level keys"
    );

    // 2. Fresh `Levels` starts isolated (`private_cpu_levels == true`, `rebind_gen == 0`).
    let mut lv = Levels::new(&[(0, 4), (4, 1)], Some((5, 1)), 6, 4).unwrap();
    assert!(lv.private_cpu_levels);
    assert_eq!(lv.rebind_gen, 0);
    assert_eq!(lv.owed, 0);

    // Populate mip 0 (tiles 0..4) and packed tail (tile 5) strictly in private `extra_pages`.
    lv.groups[0].3 = true;
    lv.group_tiles[0].1 = (0..4).map(|i| Pages::private_level_extra_key(va_a, i)).collect();
    lv.groups[2].3 = true;
    lv.group_tiles[2].1 = vec![Pages::private_level_extra_key(va_a, 5)];
    let mip0_keys_before = lv.group_tiles[0].1.clone();
    let tail_keys_before = lv.group_tiles[2].1.clone();

    let mut pages: HashMap<usize, Page> = HashMap::new();
    let mut gpu_pages: HashSet<usize> = HashSet::new();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 8, true);
    let free_before = pool.free_total;

    // 3. `rebind_levels_groups` completely skips private CPU levels on a tail-only (or full)
    //    guest-page remap: PC mip 0 tile 0..3 stay 100% untouched, zero pool tiles consumed.
    let remapped_homes = vec![
        0x9000_0000usize, // foreign page mapped at guest offset 0 (packed tail on console!)
        va_a + PAGE,
        va_a + 2 * PAGE,
        va_a + 3 * PAGE,
        va_a + 4 * PAGE,
        0x9100_0000usize,
    ];
    let out = rebind_levels_groups(
        &mut lv,
        &remapped_homes,
        &mut pages,
        &mut pool,
        8,
        true,
        now,
        || Err(false),
    );
    assert!(out.pending_maps.is_empty());
    assert!(out.changed_levels.is_empty());
    assert_eq!(out.total_changed_tiles, 0);
    assert_eq!(out.new_rebind_gen, None);
    assert!(!out.any_failed && !out.any_refused_budget);
    assert_eq!(lv.group_tiles[0].1, mip0_keys_before, "PC mip 0 private tiles must remain untouched");
    assert_eq!(lv.group_tiles[2].1, tail_keys_before);
    assert_eq!(lv.owed, 0);
    assert_eq!(lv.rebind_gen, 0);
    assert_eq!(pool.free_total, free_before);

    // 4. `should_skip_private_cpu_levels_remap` skips the target while it does not alias GPU pages
    //    (even when unrelated GPU pages exist), and stops skipping once a GPU page overlaps `va_a`.
    let target = Target {
        va: va_a,
        console_bytes: Some((6 * PAGE) as u64),
        total: 6,
        mapped: true,
        used: Vec::new(),
        used_extra: Vec::new(),
        levels: Some(lv),
        texels: None,
        recycle: None,
        touch_mask: 0,
        upload_skipped_while_unmapped: false,
    };
    assert!(target.is_private_cpu_levels());
    let mut scratch = crate::hle::kernelx::PageHomeScratch::default();
    let meta = TargetAliasMeta {
        raw_va: va_a,
        placement_key: 0x1000,
        adopted: true,
        phys_dirty: false,
        rebind_gen: 0,
    };
    assert!(should_skip_private_cpu_levels_remap(&target, meta, &pages, &gpu_pages, &mut scratch));

    // Unrelated GPU page must NOT trigger remap scanning of `target`.
    pages.insert(va_b, Page { tile: (0, 0), users: 1, idle_since: None });
    gpu_pages.insert(va_b);
    assert!(should_skip_private_cpu_levels_remap(&target, meta, &pages, &gpu_pages, &mut scratch));

    // Overlapping GPU page at `va_a` MUST allow `collect_remap_candidates` to visit and promote.
    pages.insert(va_a, Page { tile: (0, 1), users: 1, idle_since: None });
    gpu_pages.insert(va_a);
    assert!(!should_skip_private_cpu_levels_remap(&target, meta, &pages, &gpu_pages, &mut scratch));
}

#[test]
fn remap_scratch_rechecks_first_alias_and_keeps_each_key_paired() {
    use crate::hle::kernelx::{mirrors, PageHomeScratch};
    let (gpu, cpu) = (0x9000_3500_0000usize, 0x9000_3600_0000usize);
    let mut scratch = PageHomeScratch::default();
    let mut pages = HashMap::new();
    let mut marks = HashSet::new();
    let mut probe = |pages: &HashMap<usize, Page>, marks: &HashSet<usize>, n: usize| {
        aliases_gpu_pages_with_scratch(gpu, cpu, Some((n * PAGE) as u64), pages, marks, &mut scratch)
    };
    let page = || Page { tile: (0, 0), users: 1, idle_since: None };
    pages.insert(gpu + PAGE, page());
    marks.insert(gpu + PAGE);
    assert!(!probe(&pages, &marks, 2));
    // A named unmap resolves to the GPU address, including on the very next query.
    mirrors::set_for_watch_test(gpu + PAGE, 0, 0);
    let first_alias = probe(&pages, &marks, 2);
    let smaller = probe(&pages, &marks, 1);
    // A mark on the CPU address cannot be combined with a different GPU key.
    marks.clear();
    marks.insert(cpu + PAGE);
    let crossed = probe(&pages, &marks, 2);
    pages.insert(cpu + PAGE, page());
    let cpu_alias = probe(&pages, &marks, 2);
    pages.remove(&(cpu + PAGE));
    marks.clear();
    marks.insert(gpu + PAGE);
    mirrors::unset_for_watch_test(gpu + PAGE);
    assert_eq!((first_alias, smaller, crossed, cpu_alias), (true, false, false, true));
    assert!(!probe(&pages, &marks, 2), "a released view must not keep its prior alias");
}

#[test]
fn gpu_aliased_levels_rebind_partial_budget_refusal_evictable_and_gpu_written() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    // Heap 0: non-evictable (8 tiles; 4 used by initial mapping, 4 left free).
    // Heap 1: evictable (exactly 2 free tiles — enough for group 0, forcing budget refusal on group 1).
    pool.add_heap_at(0, 8, false);
    pool.add_heap_at(1, 2, true);

    let init = pool.take_batch(4, None, false, now, 8, || None).unwrap();
    let (h0, h1, h2, h3) = (0x10_0000usize, 0x11_0000, 0x12_0000, 0x13_0000);
    let (n0, n1, n2, n3) = (0x20_0000usize, 0x21_0000, 0x22_0000, 0x23_0000);
    let mut pages = HashMap::new();
    for (&k, &tile) in [h0, h1, h2, h3].iter().zip(&init) {
        pages.insert(k, Page { tile, users: 1, idle_since: None });
    }

    // GPU-aliased `Levels` (`private_cpu_levels = false`): group 0 = mip 0 (2 tiles), group 1 = mip 1 (2 tiles).
    let mut lv = Levels::new(&[(0, 2), (2, 2)], None, 4, 2).unwrap();
    lv.private_cpu_levels = false;
    lv.groups[0].3 = true;
    lv.group_tiles[0].0 = vec![h0, h1];
    lv.groups[1].3 = true;
    lv.group_tiles[1].0 = vec![h2, h3];

    let gen_before = current_rebind_gen();
    let out = rebind_levels_groups(
        &mut lv,
        &[n0, n1, n2, n3],
        &mut pages,
        &mut pool,
        8,
        true, // evictable = true: MUST draw from Heap 1, not Heap 0!
        now,
        || Err(true), // RefusedBudget when Heap 1 runs dry on group 1
    );

    // Group 0 rebound from evictable Heap 1 while Group 1 refused budget: partial progress MUST be recorded!
    assert!(out.any_refused_budget, "group 1 must report RefusedBudget");
    assert!(out.any_failed, "partial refusal must mark target failed/dirty for retry");
    assert_eq!(out.pending_maps.len(), 1, "group 0 tile map must still be emitted");
    assert_eq!(out.pending_maps[0].sub, 0);
    assert!(
        out.pending_maps[0].tiles.iter().all(|&(heap, _)| heap == 1),
        "evictable=true rebind must allocate from evictable Heap 1, got {:?}",
        out.pending_maps[0].tiles,
    );
    assert_eq!(out.total_changed_tiles, 2);
    let gen_after_part_a = out.new_rebind_gen.expect("rebind_gen must advance for group 0");
    assert!(gen_after_part_a > gen_before);
    assert_eq!(lv.rebind_gen, gen_after_part_a);
    assert!(current_rebind_gen() >= gen_after_part_a);
    assert_eq!(
        lv.owed,
        1u64 << 0,
        "group 0 must be marked owed even when group 1 hits RefusedBudget"
    );
    assert_eq!(out.changed_levels, vec![0], "group 0 mip must be reported for re-upload");
    assert_eq!(lv.group_tiles[0].0, vec![n0, n1]);
    assert_eq!(lv.group_tiles[1].0, vec![h2, h3], "refused group 1 must remain intact");

    // Newer GPU write (`gpu_written = true`): rebinding group 1 with `evictable = false` must
    // allocate from non-evictable Heap 0, advance `rebind_gen`, and NEVER set `owed` or emit
    // CPU re-upload levels (preserving newer GPU contents).
    lv.gpu_written = true;
    lv.owed = 0;
    let out2 = rebind_levels_groups(
        &mut lv,
        &[n0, n1, n2, n3],
        &mut pages,
        &mut pool,
        8,
        false, // non-evictable GPU-written target draws from Heap 0
        now,
        || Err(true),
    );
    assert!(!out2.any_refused_budget && !out2.any_failed);
    assert_eq!(out2.pending_maps.len(), 1);
    assert_eq!(out2.pending_maps[0].sub, 1);
    assert!(
        out2.pending_maps[0].tiles.iter().all(|&(heap, _)| heap == 0),
        "evictable=false rebind must allocate from non-evictable Heap 0, got {:?}",
        out2.pending_maps[0].tiles,
    );
    assert!(out2.new_rebind_gen.unwrap() > gen_after_part_a);
    assert_eq!(lv.rebind_gen, out2.new_rebind_gen.unwrap());
    assert_eq!(lv.owed, 0, "newer GPU write must never gain CPU upload debt on rebind");
    assert!(out2.changed_levels.is_empty(), "newer GPU write must not schedule stale CPU overwrite");
    assert_eq!(lv.group_tiles[1].0, vec![n2, n3]);
}

#[test]
fn codex_2304_rebind_between_planning_and_submit_replans_and_retains_retry_debt() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 12, false);
    let init = pool.take_batch(4, None, false, now, 12, || None).unwrap();
    let (h0, h1, h2, h3) = (0x30_0000usize, 0x31_0000, 0x32_0000, 0x33_0000);
    let (n0, n1, n3) = (0x40_0000usize, 0x41_0000, 0x43_0000);
    let mut pages = HashMap::new();
    for (&k, &tile) in [h0, h1, h2, h3].iter().zip(&init) {
        pages.insert(k, Page { tile, users: 1, idle_since: None });
    }

    // 3 mapped groups: group 0 = mip 0 (tiles 0..2), group 1 = mip 1 (tile 2), group 2 = packed mips 2..4 (tile 3).
    let mut lv = Levels::new(&[(0, 2), (2, 1)], Some((3, 1)), 4, 4).unwrap();
    lv.private_cpu_levels = false;
    lv.groups[0].3 = true;
    lv.group_tiles[0].0 = vec![h0, h1];
    lv.groups[1].3 = true;
    lv.group_tiles[1].0 = vec![h2];
    lv.groups[2].3 = true;
    lv.group_tiles[2].0 = vec![h3];
    // Initial owed debt on mip 1 before upload planning.
    lv.owed = 1u64 << 1;

    // 1. Upload planning snapshots `batch_rebind_gen` and consumes `lv.owed` (mip 1).
    let batch_rebind_gen = current_rebind_gen();
    let consumed_initial = std::mem::take(&mut lv.owed);
    assert_eq!(consumed_initial, 1u64 << 1);
    let mut meta = PlannedUploadItem {
        title_key: 0x5000,
        real_key: 0x6000,
        planned_rebind_gen: lv.rebind_gen,
        consumed_owed_levels: vec![1],
        suppressed_gpu_written: false,
    };
    let mut changed: Option<Vec<(usize, usize)>> = Some(vec![(0x100, 0x200)]);
    let mut mapped_levels = Some(0b1111u64);

    // 2. Forced `rebind_levels_groups` between planning and `submit_prepared` (simulating
    //    `vram::before_execute_for_upload`) swaps group 0 (mip 0).
    let rebind_out = rebind_levels_groups(
        &mut lv,
        &[n0, n1, h2, h3],
        &mut pages,
        &mut pool,
        12,
        false,
        now,
        || Err(false),
    );
    assert_eq!(rebind_out.changed_levels, vec![0]);
    assert!(current_rebind_gen() > batch_rebind_gen);
    assert!(lv.rebind_gen > meta.planned_rebind_gen);
    assert_eq!(lv.owed, 1u64 << 0);

    // 3. Post-`before_execute_for_upload` reconciliation detects the rebind, consumes group 0's
    //    newly set `owed`, and merges mip 0 into `changed` BEFORE `submit_prepared`.
    let delta = take_rebound_levels_in(&mut lv, meta.planned_rebind_gen);
    assert_eq!(
        delta,
        ReboundUploadDelta::Levels {
            mapped_mask: 0b1111,
            owed_levels: vec![0],
            rebind_gen: lv.rebind_gen,
        }
    );
    assert_eq!(lv.owed, 0, "replan consumes newly owed group 0");
    let replanned = apply_rebound_delta_to_plan(
        &mut changed,
        &mut mapped_levels,
        &mut meta,
        false,
        delta,
        |cur, owed| {
            let mut spans = cur?;
            for &l in owed {
                if l == 0 {
                    spans.push((0x000, 0x100));
                }
            }
            spans.sort_unstable();
            Some(spans)
        },
    );
    assert!(replanned, "batch must replan before submit_prepared");
    assert_eq!(changed, Some(vec![(0x000, 0x100), (0x100, 0x200)]));
    assert_eq!(mapped_levels, Some(0b1111));
    assert_eq!(meta.planned_rebind_gen, lv.rebind_gen);
    assert_eq!(meta.consumed_owed_levels, vec![0, 1]);

    // 4. Simulated failed `submit_prepared` restores retry debt for BOTH initially planned mip 1
    //    and post-rebind replanned mip 0.
    restore_owed_levels_in(&mut lv, &meta.consumed_owed_levels);
    assert_eq!(
        lv.owed,
        (1u64 << 0) | (1u64 << 1),
        "failed submit must retain retry debt for both planned and replanned mip groups"
    );

    // 5. Newer GPU write (`gpu_written = true`) must block BOTH failed-submit debt restoration
    //    and any subsequent replan overwrite.
    lv.gpu_written = true;
    lv.owed = 0;
    restore_owed_levels_in(&mut lv, &meta.consumed_owed_levels);
    assert_eq!(lv.owed, 0, "newer GPU write must not be overwritten by restored CPU retry debt");

    let rebind_gpu = rebind_levels_groups(
        &mut lv,
        &[n0, n1, h2, n3],
        &mut pages,
        &mut pool,
        12,
        false,
        now,
        || Err(false),
    );
    assert!(rebind_gpu.new_rebind_gen.unwrap() > meta.planned_rebind_gen);
    assert_eq!(
        take_rebound_levels_in(&mut lv, meta.planned_rebind_gen),
        ReboundUploadDelta::Unchanged,
        "GPU-written target must skip CPU replan after rebind"
    );
    assert!(
        apply_rebound_delta_to_plan(
            &mut changed,
            &mut mapped_levels,
            &mut meta,
            true,
            ReboundUploadDelta::Whole { rebind_gen: u64::MAX },
            |cur, _| cur,
        ),
        "GPU-written item must actively suppress previously planned stale CPU copy ranges"
    );
    assert!(meta.suppressed_gpu_written);
    assert!(meta.consumed_owed_levels.is_empty());
    assert_eq!(changed, Some(Vec::new()));
    assert_eq!(mapped_levels, Some(0));
    assert!(
        !apply_rebound_delta_to_plan(
            &mut changed,
            &mut mapped_levels,
            &mut meta,
            true,
            ReboundUploadDelta::Whole { rebind_gen: u64::MAX },
            |cur, _| cur,
        ),
        "already-suppressed GPU-written item is idempotent"
    );
}

fn make_aliased_levels_for_upload_test(
    pool: &mut TilePool,
    pages: &mut HashMap<usize, Page>,
    homes: [usize; 4],
    pool_cap: usize,
    now: Instant,
) -> Levels {
    let init = pool.take_batch(4, None, false, now, pool_cap as u32, || None).unwrap();
    for (&k, &tile) in homes.iter().zip(&init) {
        pages.insert(k, Page { tile, users: 1, idle_since: None });
    }
    let mut lv = Levels::new(&[(0, 2), (2, 1)], Some((3, 1)), 4, 4).unwrap();
    lv.private_cpu_levels = false;
    lv.groups[0].3 = true;
    lv.group_tiles[0].0 = vec![homes[0], homes[1]];
    lv.groups[1].3 = true;
    lv.group_tiles[1].0 = vec![homes[2]];
    lv.groups[2].3 = true;
    lv.group_tiles[2].0 = vec![homes[3]];
    lv
}

#[test]
fn codex_2322_mixed_batch_suppresses_gpu_written_copies_and_catches_second_remap() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 32, false);
    let mut pages = HashMap::new();
    let lv0 = make_aliased_levels_for_upload_test(
        &mut pool,
        &mut pages,
        [0x100_0000, 0x101_0000, 0x102_0000, 0x103_0000],
        32,
        now,
    );
    let lv1 = make_aliased_levels_for_upload_test(
        &mut pool,
        &mut pages,
        [0x110_0000, 0x111_0000, 0x112_0000, 0x113_0000],
        32,
        now,
    );
    let lv2 = make_aliased_levels_for_upload_test(
        &mut pool,
        &mut pages,
        [0x120_0000, 0x121_0000, 0x122_0000, 0x123_0000],
        32,
        now,
    );

    struct SimState {
        pool: TilePool,
        pages: HashMap<usize, Page>,
        levels: [Levels; 3],
        gpu_written: [bool; 3],
        rebind_gen: u64,
        before_execute_calls: usize,
    }

    let state = std::cell::RefCell::new(SimState {
        pool,
        pages,
        levels: [lv0, lv1, lv2],
        gpu_written: [false, false, false],
        rebind_gen: 0,
        before_execute_calls: 0,
    });

    // Mixed batch: [Item 0: CPU, Item 1: becomes GPU-written in Round 1, Item 2: CPU + 2nd remap in Round 2].
    let mut item_plans: Vec<(Option<Vec<(usize, usize)>>, Option<u64>)> = vec![
        (Some(vec![(0x200, 0x300)]), Some(0b1111)),
        (Some(vec![(0x400, 0x500)]), Some(0b1111)),
        (Some(vec![(0x600, 0x700)]), Some(0b1111)),
    ];
    let mut planned = vec![
        PlannedUploadItem {
            title_key: 0x7000,
            real_key: 0x8000,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
        PlannedUploadItem {
            title_key: 0x7001,
            real_key: 0x8001,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
        PlannedUploadItem {
            title_key: 0x7002,
            real_key: 0x8002,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
    ];

    let recorded_batches: std::cell::RefCell<
        Vec<Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)>>,
    > = std::cell::RefCell::new(Vec::new());

    let result = PlannedUploadItem::plan_and_converge_upload_batch_with(
        &mut item_plans,
        &mut planned,
        0,
        |attempt| {
            let s = &mut *state.borrow_mut();
            s.before_execute_calls += 1;
            match attempt {
                0 => {
                    // Round 1: remap Item 0 (mip 0) AND mark Item 1 GPU-written before submit.
                    let out0 = rebind_levels_groups(
                        &mut s.levels[0],
                        &[0x200_0000, 0x201_0000, 0x102_0000, 0x103_0000],
                        &mut s.pages,
                        &mut s.pool,
                        32,
                        false,
                        now,
                        || Err(false),
                    );
                    assert_eq!(out0.changed_levels, vec![0]);
                    s.rebind_gen = out0.new_rebind_gen.expect("round 1 must advance rebind_gen");
                    s.gpu_written[1] = true;
                    s.levels[1].gpu_written = true;
                    s.levels[1].owed = 0;
                }
                1 => {
                    // Round 2: inject a SECOND remap on Item 2 (mip 0) during the second before_execute.
                    let out2 = rebind_levels_groups(
                        &mut s.levels[2],
                        &[0x220_0000, 0x221_0000, 0x122_0000, 0x123_0000],
                        &mut s.pages,
                        &mut s.pool,
                        32,
                        false,
                        now,
                        || Err(false),
                    );
                    assert_eq!(out2.changed_levels, vec![0]);
                    s.rebind_gen = out2.new_rebind_gen.expect("round 2 must advance rebind_gen");
                }
                2 => {
                    // Round 3: converges cleanly with no further remap.
                }
                other => panic!("unexpected extra before_execute round {other}"),
            }
        },
        || state.borrow().rebind_gen,
        |real_key, planned_gen| {
            let s = &mut *state.borrow_mut();
            let idx = real_key - 0x8000;
            take_rebound_levels_in(&mut s.levels[idx], planned_gen)
        },
        |title_key| {
            let s = state.borrow();
            s.gpu_written[title_key - 0x7000]
        },
        |orig_idx, cur, owed| {
            let mut spans = cur?;
            for &l in owed {
                if l == 0 {
                    let mip0 = match orig_idx {
                        0 => (0x000, 0x100),
                        1 => (0x010, 0x110),
                        _ => (0x020, 0x120),
                    };
                    spans.push(mip0);
                }
            }
            spans.sort_unstable();
            spans.dedup();
            Some(spans)
        },
        |active| {
            recorded_batches.borrow_mut().push(active.to_vec());
            Ok(active.iter().map(|(orig_idx, _, _)| *orig_idx).collect::<Vec<usize>>())
        },
    );

    assert_eq!(
        result,
        Ok(Some(vec![0, 2])),
        "final submit must preserve original batch indices 0 and 2 while omitting suppressed Item 1"
    );
    let s = state.borrow();
    assert_eq!(s.before_execute_calls, 3, "must converge after round 1 remap, round 2 remap, and round 3 check");
    let batches = recorded_batches.borrow();
    assert_eq!(batches.len(), 1, "copies must only be recorded once after full generation convergence");
    let final_copies = &batches[0];
    assert_eq!(final_copies.len(), 2, "only the 2 CPU-owned items may emit final copy destinations");
    assert_eq!(
        final_copies[0],
        (0, Some(vec![(0x000, 0x100), (0x200, 0x300)]), Some(0b1111)),
        "Item 0 must record its rebound mip 0 copy at original index 0"
    );
    assert!(
        !final_copies.iter().any(|(idx, _, _)| *idx == 1),
        "GPU-written Item 1 must have 0 recorded copy destinations even though it started with stale ranges"
    );
    assert_eq!(
        final_copies[1],
        (2, Some(vec![(0x020, 0x120), (0x600, 0x700)]), Some(0b1111)),
        "Item 2 must record its second-remap mip 0 copy at original index 2"
    );

    assert!(!planned[0].suppressed_gpu_written);
    assert_eq!(planned[0].planned_rebind_gen, s.levels[0].rebind_gen);
    assert_eq!(planned[0].consumed_owed_levels, vec![0, 1]);
    assert!(planned[1].suppressed_gpu_written);
    assert!(planned[1].consumed_owed_levels.is_empty());
    assert_eq!(item_plans[1], (Some(Vec::new()), Some(0)));
    assert!(!planned[2].suppressed_gpu_written);
    assert_eq!(planned[2].planned_rebind_gen, s.levels[2].rebind_gen);
    assert_eq!(planned[2].consumed_owed_levels, vec![0, 1]);
    assert_eq!(s.levels[0].owed, 0);
    assert_eq!(s.levels[1].owed, 0);
    assert_eq!(s.levels[2].owed, 0);
}

#[test]
fn codex_2322_late_gpu_write_at_queue_handoff_suppresses_without_rebind() {
    let mut item_plans: Vec<(Option<Vec<(usize, usize)>>, Option<u64>)> = vec![
        (Some(vec![(0x100, 0x200)]), Some(0b1111)),
        (Some(vec![(0x300, 0x400)]), Some(0b1111)),
        (Some(vec![(0x500, 0x600)]), Some(0b1111)),
    ];
    let mut planned = vec![
        PlannedUploadItem {
            title_key: 0x9000,
            real_key: 0xA000,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
        PlannedUploadItem {
            title_key: 0x9001,
            real_key: 0xA001,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
        PlannedUploadItem {
            title_key: 0x9002,
            real_key: 0xA002,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
    ];

    // Item 1 flips GPU-written only on its second live check (during prepare/queue-handoff), with
    // zero `rebind_gen` change: the handoff check must abort stale submit, suppress Item 1, and
    // submit only original indices 0 and 2.
    let item1_checks = std::cell::Cell::new(0usize);
    let before_execute_calls = std::cell::Cell::new(0usize);
    let recorded: std::cell::RefCell<Vec<Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)>>> =
        std::cell::RefCell::new(Vec::new());

    let res = PlannedUploadItem::plan_and_converge_upload_batch_with(
        &mut item_plans,
        &mut planned,
        0,
        |_| before_execute_calls.set(before_execute_calls.get() + 1),
        || 0,
        |_, _| ReboundUploadDelta::Unchanged,
        |title_key| {
            if title_key == 0x9001 {
                let n = item1_checks.get() + 1;
                item1_checks.set(n);
                n >= 2
            } else {
                false
            }
        },
        |_, cur, _| cur,
        |active| {
            recorded.borrow_mut().push(active.to_vec());
            Ok(active.iter().map(|(idx, _, _)| *idx).collect::<Vec<usize>>())
        },
    );

    assert_eq!(res, Ok(Some(vec![0, 2])));
    assert_eq!(before_execute_calls.get(), 2);
    let batches = recorded.borrow();
    assert_eq!(batches.len(), 1);
    assert_eq!(
        batches[0],
        vec![
            (0, Some(vec![(0x100, 0x200)]), Some(0b1111)),
            (2, Some(vec![(0x500, 0x600)]), Some(0b1111)),
        ]
    );
    assert!(planned[1].suppressed_gpu_written);
    assert!(planned[1].consumed_owed_levels.is_empty());
    assert_eq!(item_plans[1], (Some(Vec::new()), Some(0)));
}

#[test]
fn codex_2322_rebind_churn_fails_closed_and_retains_debt_only_for_cpu_items() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 64, false);
    let mut pages = HashMap::new();
    let lv0 = make_aliased_levels_for_upload_test(
        &mut pool,
        &mut pages,
        [0x100_0000, 0x101_0000, 0x102_0000, 0x103_0000],
        64,
        now,
    );
    let lv1 = make_aliased_levels_for_upload_test(
        &mut pool,
        &mut pages,
        [0x110_0000, 0x111_0000, 0x112_0000, 0x113_0000],
        64,
        now,
    );
    let lv2 = make_aliased_levels_for_upload_test(
        &mut pool,
        &mut pages,
        [0x120_0000, 0x121_0000, 0x122_0000, 0x123_0000],
        64,
        now,
    );

    struct ChurnState {
        pool: TilePool,
        pages: HashMap<usize, Page>,
        levels: [Levels; 3],
        gpu_written: [bool; 3],
        rebind_gen: u64,
        before_execute_calls: usize,
    }

    let state = std::cell::RefCell::new(ChurnState {
        pool,
        pages,
        levels: [lv0, lv1, lv2],
        gpu_written: [false, false, false],
        rebind_gen: 0,
        before_execute_calls: 0,
    });

    let mut item_plans: Vec<(Option<Vec<(usize, usize)>>, Option<u64>)> = vec![
        (Some(vec![(0x200, 0x300)]), Some(0b1111)),
        (Some(vec![(0x400, 0x500)]), Some(0b1111)),
        (Some(vec![(0x600, 0x700)]), Some(0b1111)),
    ];
    let mut planned = vec![
        PlannedUploadItem {
            title_key: 0x7000,
            real_key: 0x8000,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
        PlannedUploadItem {
            title_key: 0x7001,
            real_key: 0x8001,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
        PlannedUploadItem {
            title_key: 0x7002,
            real_key: 0x8002,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        },
    ];

    let recorded_batches: std::cell::RefCell<
        Vec<Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)>>,
    > = std::cell::RefCell::new(Vec::new());

    let result = PlannedUploadItem::plan_and_converge_upload_batch_with(
        &mut item_plans,
        &mut planned,
        0,
        |attempt| {
            let s = &mut *state.borrow_mut();
            s.before_execute_calls += 1;
            if attempt == 0 {
                // Item 1 becomes GPU-written during round 1 and must never regain retry debt.
                s.gpu_written[1] = true;
                s.levels[1].gpu_written = true;
                s.levels[1].owed = 0;
            }
            let out0 = rebind_levels_groups(
                &mut s.levels[0],
                &[
                    0x300_0000 + attempt * 0x2_0000,
                    0x301_0000 + attempt * 0x2_0000,
                    0x102_0000,
                    0x103_0000,
                ],
                &mut s.pages,
                &mut s.pool,
                64,
                false,
                now,
                || Err(false),
            );
            s.rebind_gen = out0.new_rebind_gen.expect("churn round must advance rebind_gen");
            if attempt == 1 {
                let out2 = rebind_levels_groups(
                    &mut s.levels[2],
                    &[0x420_0000, 0x421_0000, 0x122_0000, 0x123_0000],
                    &mut s.pages,
                    &mut s.pool,
                    64,
                    false,
                    now,
                    || Err(false),
                );
                s.rebind_gen = out2.new_rebind_gen.expect("item 2 remap must advance rebind_gen");
            }
        },
        || state.borrow().rebind_gen,
        |real_key, planned_gen| {
            let s = &mut *state.borrow_mut();
            let idx = real_key - 0x8000;
            take_rebound_levels_in(&mut s.levels[idx], planned_gen)
        },
        |title_key| {
            let s = state.borrow();
            s.gpu_written[title_key - 0x7000]
        },
        |_, cur, owed| {
            let mut spans = cur?;
            for &l in owed {
                if l == 0 {
                    spans.push((0x000, 0x100));
                }
            }
            spans.sort_unstable();
            spans.dedup();
            Some(spans)
        },
        |active| {
            recorded_batches.borrow_mut().push(active.to_vec());
            Ok(())
        },
    );

    assert!(
        result.is_err(),
        "sustained churn past MAX_REBIND_REPLAN_ROUNDS must fail closed"
    );
    assert!(
        recorded_batches.borrow().is_empty(),
        "failed-closed churn must submit 0 stale copies"
    );
    assert_eq!(
        state.borrow().before_execute_calls,
        PlannedUploadItem::MAX_REBIND_REPLAN_ROUNDS + 1,
        "loop must stop after 1 initial check + MAX_REBIND_REPLAN_ROUNDS replans"
    );
    assert!(!planned[0].suppressed_gpu_written);
    assert_eq!(planned[0].consumed_owed_levels, vec![0, 1]);
    assert!(planned[1].suppressed_gpu_written);
    assert!(planned[1].consumed_owed_levels.is_empty());
    assert!(!planned[2].suppressed_gpu_written);
    assert_eq!(planned[2].consumed_owed_levels, vec![0, 1]);

    // Mirror `upload_rounds.rs`'s `Err` recovery: restore `Levels::owed` and queue retry ONLY
    // for non-GPU-written items (never for suppressed Item 1).
    let mut retried_indices = Vec::new();
    {
        let s = &mut *state.borrow_mut();
        for (idx, meta) in planned.iter().enumerate() {
            if meta.suppressed_gpu_written {
                continue;
            }
            restore_owed_levels_in(&mut s.levels[idx], &meta.consumed_owed_levels);
            retried_indices.push(idx);
        }
    }
    assert_eq!(retried_indices, vec![0, 2], "only CPU-owned items 0 and 2 retain retry debt");
    let s = state.borrow();
    assert_eq!(s.levels[0].owed, (1u64 << 0) | (1u64 << 1));
    assert_eq!(s.levels[1].owed, 0, "GPU-written Item 1 must have zero restored retry debt");
    assert_eq!(s.levels[2].owed, (1u64 << 0) | (1u64 << 1));
}

#[test]
fn local_budget_status_line_reports_zero_mapped_refusals_total_and_delta() {
    const MB: u64 = 1 << 20;
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = test_local_budget_global_lock();
    reset_global_local_budget_for_test();

    let saved = ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed);
    let _budget = set_test_local_budget(Some(7400 * MB), None);
    let seg = Some(Segment { usage: 7300 * MB, budget: 0 });

    // Establish clean snapshot baseline == `saved`.
    let _ = local_budget_status_line(seg, None).expect("active status line");

    ZERO_MAPPED_REFUSALS.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
    let line1 = local_budget_status_line(seg, None).expect("status line after refusals");
    let want1 = format!("zero_mapped={} (+3)", saved + 3);
    assert!(line1.contains(&want1), "expected `{want1}` in status line, got: {line1}");

    let line2 = local_budget_status_line(seg, None).expect("status line with zero delta");
    let want2 = format!("zero_mapped={} (+0)", saved + 3);
    assert!(line2.contains(&want2), "expected `{want2}` in status line, got: {line2}");

    // Restore counter and snapshot baseline cleanly.
    ZERO_MAPPED_REFUSALS.store(saved, std::sync::atomic::Ordering::Relaxed);
    let _ = zero_mapped_refusals_snapshot();
}

#[test]
fn codex_2326_late_gpu_write_and_rebind_between_record_and_queue_turn_aborts_execute_and_reconverges() {
    // Part 1: Late cross-queue GPU write lands AFTER slot prepare/record and RIGHT BEFORE the
    // final `queue_submit::with` ExecuteCommandLists turn. Must abort ExecuteCommandLists for the
    // stale recorded batch, suppress Item 1 (dropping its `consumed_owed_levels`), preserve
    // original batch indices `[0, 2]`, and execute only the clean retry batch.
    {
        let mut item_plans: Vec<(Option<Vec<(usize, usize)>>, Option<u64>)> = vec![
            (Some(vec![(0x100, 0x200)]), Some(0b1111)),
            (Some(vec![(0x300, 0x400)]), Some(0b1111)),
            (Some(vec![(0x500, 0x600)]), Some(0b1111)),
        ];
        let mut planned = vec![
            PlannedUploadItem {
                title_key: 0xA000,
                real_key: 0xB000,
                planned_rebind_gen: 0,
                consumed_owed_levels: vec![1],
                suppressed_gpu_written: false,
            },
            PlannedUploadItem {
                title_key: 0xA001,
                real_key: 0xB001,
                planned_rebind_gen: 0,
                consumed_owed_levels: vec![0, 2],
                suppressed_gpu_written: false,
            },
            PlannedUploadItem {
                title_key: 0xA002,
                real_key: 0xB002,
                planned_rebind_gen: 0,
                consumed_owed_levels: vec![1],
                suppressed_gpu_written: false,
            },
        ];

        let item1_gpu_written = std::cell::Cell::new(false);
        let record_attempts = std::cell::Cell::new(0usize);
        let executed_batches: std::cell::RefCell<
            Vec<Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)>>,
        > = std::cell::RefCell::new(Vec::new());

        let res = PlannedUploadItem::plan_and_converge_upload_batch_with_turn_handoff(
            &mut item_plans,
            &mut planned,
            0,
            |_| {},
            || 0,
            |_, _| ReboundUploadDelta::Unchanged,
            |title_key| title_key == 0xA001 && item1_gpu_written.get(),
            |_, cur, _| cur,
            |attempt, active| {
                record_attempts.set(record_attempts.get() + 1);
                if attempt == 0 {
                    // Slot validation passed with all 3 items; inject a late GPU write on Item 1
                    // AFTER fill/record and right BEFORE the queue-turn ExecuteCommandLists lock.
                    assert_eq!(active.len(), 3);
                    item1_gpu_written.set(true);
                }
            },
            |active| {
                executed_batches.borrow_mut().push(active.to_vec());
                Ok(active.iter().map(|(idx, _, _)| *idx).collect::<Vec<usize>>())
            },
        );

        assert_eq!(res, Ok(Some(vec![0, 2])));
        assert_eq!(
            record_attempts.get(),
            2,
            "stale recorded batch must abort at queue turn and re-record without Item 1"
        );
        let batches = executed_batches.borrow();
        assert_eq!(batches.len(), 1, "ExecuteCommandLists must run ONLY once for the clean batch");
        assert_eq!(
            batches[0],
            vec![
                (0, Some(vec![(0x100, 0x200)]), Some(0b1111)),
                (2, Some(vec![(0x500, 0x600)]), Some(0b1111)),
            ]
        );
        assert!(planned[1].suppressed_gpu_written);
        assert!(
            planned[1].consumed_owed_levels.is_empty(),
            "suppressed GPU-written item must never retain consumed_owed_levels for retry debt"
        );
        assert_eq!(item_plans[1], (Some(Vec::new()), Some(0)));
        assert_eq!(planned[0].consumed_owed_levels, vec![1]);
        assert_eq!(planned[2].consumed_owed_levels, vec![1]);
    }

    // Part 2: Late physical rebind lands AFTER slot prepare/record and RIGHT BEFORE the final
    // queue-turn ExecuteCommandLists lock. Must abort ExecuteCommandLists, replan the affected CPU
    // item with its rebound delta, and execute cleanly on convergence.
    {
        let now = Instant::now();
        let mut pool = TilePool::new();
        pool.add_heap_at(0, 64, false);
        let mut pages = HashMap::new();
        let lv0 = make_aliased_levels_for_upload_test(
            &mut pool,
            &mut pages,
            [0x500_0000, 0x501_0000, 0x502_0000, 0x503_0000],
            64,
            now,
        );

        struct LateRebindState {
            pool: TilePool,
            pages: HashMap<usize, Page>,
            lv0: Levels,
            rebind_gen: u64,
            record_attempts: usize,
        }

        let state = std::cell::RefCell::new(LateRebindState {
            pool,
            pages,
            lv0,
            rebind_gen: 0,
            record_attempts: 0,
        });

        let mut item_plans: Vec<(Option<Vec<(usize, usize)>>, Option<u64>)> = vec![
            (Some(vec![(0x200, 0x300)]), Some(0b1111)),
        ];
        let mut planned = vec![PlannedUploadItem {
            title_key: 0xC000,
            real_key: 0xD000,
            planned_rebind_gen: 0,
            consumed_owed_levels: vec![1],
            suppressed_gpu_written: false,
        }];
        let executed: std::cell::RefCell<
            Vec<Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)>>,
        > = std::cell::RefCell::new(Vec::new());

        let res = PlannedUploadItem::plan_and_converge_upload_batch_with_turn_handoff(
            &mut item_plans,
            &mut planned,
            0,
            |_| {},
            || state.borrow().rebind_gen,
            |_real_key, planned_gen| {
                let s = &mut *state.borrow_mut();
                take_rebound_levels_in(&mut s.lv0, planned_gen)
            },
            |_| false,
            |_, cur, owed| {
                let mut spans = cur?;
                for &l in owed {
                    if l == 0 {
                        spans.push((0x000, 0x100));
                    }
                }
                spans.sort_unstable();
                spans.dedup();
                Some(spans)
            },
            |attempt, _| {
                let s = &mut *state.borrow_mut();
                s.record_attempts += 1;
                if attempt == 0 {
                    // Inject physical rebind of mip 0 AFTER fill/record and BEFORE queue turn.
                    let out = rebind_levels_groups(
                        &mut s.lv0,
                        &[0x600_0000, 0x601_0000, 0x502_0000, 0x503_0000],
                        &mut s.pages,
                        &mut s.pool,
                        64,
                        false,
                        now,
                        || Err(false),
                    );
                    s.rebind_gen = out.new_rebind_gen.expect("late rebind must advance rebind_gen");
                }
            },
            |active| {
                executed.borrow_mut().push(active.to_vec());
                Ok(())
            },
        );

        assert_eq!(res, Ok(Some(())));
        assert_eq!(state.borrow().record_attempts, 2);
        let batches = executed.borrow();
        assert_eq!(batches.len(), 1, "stale pre-rebind recorded batch must not execute");
        assert_eq!(
            batches[0],
            vec![(0, Some(vec![(0x000, 0x100), (0x200, 0x300)]), Some(0b1111))],
            "converged batch must include freshly rebound mip 0 range"
        );
        assert_eq!(planned[0].consumed_owed_levels, vec![0, 1]);
    }

    // Part 3: Sustained late rebind churn between record and queue turn fails closed with zero
    // executed command lists, keeping retry debt ONLY for non-GPU-written items.
    {
        let mut item_plans: Vec<(Option<Vec<(usize, usize)>>, Option<u64>)> = vec![
            (Some(vec![(0x100, 0x200)]), Some(0b1111)),
            (Some(vec![(0x300, 0x400)]), Some(0b1111)),
        ];
        let mut planned = vec![
            PlannedUploadItem {
                title_key: 0xE000,
                real_key: 0xF000,
                planned_rebind_gen: 0,
                consumed_owed_levels: vec![1],
                suppressed_gpu_written: false,
            },
            PlannedUploadItem {
                title_key: 0xE001,
                real_key: 0xF001,
                planned_rebind_gen: 0,
                consumed_owed_levels: vec![2],
                suppressed_gpu_written: false,
            },
        ];
        let rebind_gen = std::cell::Cell::new(0u64);
        let item1_gpu = std::cell::Cell::new(false);
        let exec_calls = std::cell::Cell::new(0usize);

        let res = PlannedUploadItem::plan_and_converge_upload_batch_with_turn_handoff(
            &mut item_plans,
            &mut planned,
            0,
            |_| {},
            || rebind_gen.get(),
            |_, _| ReboundUploadDelta::Unchanged,
            |title_key| title_key == 0xE001 && item1_gpu.get(),
            |_, cur, _| cur,
            |attempt, _| {
                if attempt == 0 {
                    item1_gpu.set(true);
                }
                rebind_gen.set(rebind_gen.get() + 1);
            },
            |_| {
                exec_calls.set(exec_calls.get() + 1);
                Ok(())
            },
        );

        assert!(res.is_err(), "sustained late rebind churn at queue turn must fail closed");
        assert_eq!(exec_calls.get(), 0, "failed-closed late churn must execute 0 stale batches");
        assert!(!planned[0].suppressed_gpu_written);
        assert_eq!(planned[0].consumed_owed_levels, vec![1]);
        assert!(planned[1].suppressed_gpu_written);
        assert!(planned[1].consumed_owed_levels.is_empty());
    }
}

#[test]
fn refused_unclamp_keys_preserved_across_batch_and_item_upload_failures() {
    // Scenario 1: Whole-batch `Err` failure on round 1 after `map_levels_checked` already lowered
    // `refused_min_mip = 0` (so retry round 2 receives `fresh_key = None`). Round 1 must retain
    // the placement key for non-suppressed Item 0 while immediately unclamping GPU-written Item 1,
    // and round 2 must carry Item 0's unclamp forward and enqueue it once upload succeeds.
    let (enqueued1, rem1) = PlannedUploadItem::simulate_refused_unclamp_rounds_for_test(&[
        (
            vec![
                (0x1000, 1, Some(0xAA00), Some(0b1111), false),
                (0x1001, 1, Some(0xAA01), Some(0b1111), true),
            ],
            true, // whole-batch Err
            vec![],
        ),
        (
            vec![(0x1000, 1, None, Some(0b1111), false)],
            false, // retry succeeds
            vec![],
        ),
    ]);
    assert_eq!(
        enqueued1[0],
        vec![0xAA01],
        "on batch Err, GPU-written item unclamps immediately while CPU item retains key for retry"
    );
    assert_eq!(
        enqueued1[1],
        vec![0xAA00],
        "retry pass must carry deferred unclamp forward even though fresh_key is None"
    );
    assert_eq!(rem1, 0);

    // Scenario 2: Per-item failure + `mapped_levels == Some(0)` in an `Ok` batch, followed by a
    // second consecutive failure and then success on round 3.
    let (enqueued2, rem2) = PlannedUploadItem::simulate_refused_unclamp_rounds_for_test(&[
        (
            vec![
                (0x2000, 7, Some(0xBB00), Some(0b1111), false), // succeeds on round 1
                (0x2001, 7, Some(0xBB01), Some(0b1111), false), // per-item failure on round 1
                (0x2002, 7, Some(0xBB02), Some(0), false),      // zero mapped_levels on round 1
            ],
            false,
            vec![1],
        ),
        (
            vec![
                (0x2001, 7, None, Some(0b1111), false),
                (0x2002, 7, None, Some(0b1111), false),
            ],
            true, // second failure: must NOT drop carried unclamps
            vec![],
        ),
        (
            vec![
                (0x2001, 7, None, Some(0b1111), false),
                (0x2002, 7, None, Some(0b1111), false),
            ],
            false, // round 3 succeeds
            vec![],
        ),
    ]);
    assert_eq!(enqueued2[0], vec![0xBB00]);
    assert!(enqueued2[1].is_empty());
    assert_eq!(enqueued2[2], vec![0xBB01, 0xBB02]);
    assert_eq!(rem2, 0);

    // Scenario 3: Stale generation after address reuse must discard old pending unclamp instead of
    // attaching it to a replacement texture at the same raw COM address.
    let (enqueued3, rem3) = PlannedUploadItem::simulate_refused_unclamp_rounds_for_test(&[
        (
            vec![(0x3000, 10, Some(0xCC00), Some(0b1111), false)],
            true,
            vec![],
        ),
        (
            vec![(0x3000, 11, None, Some(0b1111), false)],
            false,
            vec![],
        ),
    ]);
    assert!(enqueued3[0].is_empty());
    assert!(
        enqueued3[1].is_empty(),
        "generation mismatch after resource address reuse must discard stale pending unclamp"
    );
    assert_eq!(rem3, 0);
}
