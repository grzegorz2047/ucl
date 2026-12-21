#![cfg(feature = "t-d3d12x-bind-pso")]
use std::cell::Cell;
use super::*;

/// A graphics pipeline for the backlog (`warm`: with its translation on its own), never built;
/// `key` is its `record` (what `drain` returns).
fn pending(key: u64, warm: bool) -> Arc<Build> {
    Arc::new(Build::new_keyed_kind(Box::new(|| 0), false, None, None, PipelineKind::Graphics)
        .with_submit(true, key, warm.then(|| Box::new(|| {}) as Warm)))
}

/// A compute pipeline for the backlog, never built.
fn pending_compute(key: u64) -> Arc<Build> {
    Arc::new(Build::new_keyed_kind(Box::new(|| 0), false, None, None, PipelineKind::Compute)
        .with_submit(true, key, None))
}

/// A backlog worker's build nobody waits for builds the pieces of its dispatch chain on its
/// own thread and helpers of its own, which build for its pipeline: none of them goes to the
/// workers whose builds binds wait for.
#[test]
fn a_build_ahead_keeps_its_pieces_on_threads_of_its_own() {
    let p = pending_compute(0x5EED_C1A1);
    p.demand.lock().unwrap().preload_thread = 1;
    let before = BUILDING.with(|b| b.replace(Some(p.clone())));
    let here = std::thread::current().id();
    let key = Arc::as_ptr(&p) as usize;
    let jobs: Vec<Job> = (0..6)
        .map(|_| {
            Box::new(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                let current = std::thread::current();
                let own = current.id() == here || current.name() == Some("ucl-pso-piece");
                let parent = BUILDING.with(|b| b.borrow().as_ref().is_some_and(|b| Arc::as_ptr(b) as usize == key));
                usize::from(own && parent)
            }) as Job
        })
        .collect();
    let on_own = build_pieces(jobs, 0);
    BUILDING.with(|b| *b.borrow_mut() = before);
    assert_eq!(on_own, vec![1; 6], "every piece on the backlog worker's thread or its own helpers");
}

/// `build_scoped` gives every index once, in order, on as many threads as it may.
#[test]
fn scoped_piece_builds_return_every_result_in_order() {
    let threads = Mutex::new(HashSet::new());
    let built = build_scoped(16, 4, |i| {
        threads.lock().unwrap().insert(std::thread::current().id());
        std::thread::sleep(std::time::Duration::from_millis(5));
        i * 3
    });
    assert_eq!(built, (0..16).map(|i| i * 3).collect::<Vec<_>>());
    assert!(threads.lock().unwrap().len() <= 4);
    assert_eq!(build_scoped(3, 1, |i| i), [0, 1, 2]);
    assert!(build_scoped(0, 8, |i| i).is_empty());
}

/// A piece whose build panics fails (0), on the caller's thread or a helper's, and the
/// caller still gets every other piece.
#[test]
fn a_piece_that_panics_fails_and_the_others_are_built() {
    let jobs: Vec<Job> = (0..8usize)
        .map(|i| {
            Box::new(move || {
                std::thread::sleep(std::time::Duration::from_millis(10));
                if i % 2 == 1 {
                    panic!("piece {i}");
                }
                i + 1
            }) as Job
        })
        .collect();
    assert_eq!(build_pieces(jobs, 0), [1, 0, 3, 0, 5, 0, 7, 0]);
}

#[test]
fn blocking_workers_and_piece_order_favor_latency() {
    // Keep 2 dedicated blocking workers on native Windows (1 under Wine) to preserve 16 GiB RAM
    // stack/compile-slot headroom while verifying front-first LPT piece pop order.
    assert_eq!(workers::blocking_workers(false), 2);
    assert_eq!(workers::blocking_workers(true), 1);

    // Passing `largest = 1 << 40` forces single-worker execution (`width == 1`) so
    // `Pieces::build_one` deterministically pops index `0` first (honoring LPT order).
    let order = Arc::new(Mutex::new(Vec::new()));
    let jobs: Vec<Job> = (0..5usize)
        .map(|i| {
            let order = order.clone();
            Box::new(move || {
                order.lock().unwrap().push(i);
                i + 10
            }) as Job
        })
        .collect();
    assert_eq!(build_pieces(jobs, 1usize << 40), [10, 11, 12, 13, 14]);
    assert_eq!(*order.lock().unwrap(), [0, 1, 2, 3, 4]);
}

/// Work from the backlog as its workers do (a translated one goes back for its build): the
/// record and step of each piece, in order.
fn drain(b: &mut Backlog, ahead: bool, builds: bool) -> Vec<(u64, &'static str)> {
    let mut done = Vec::new();
    while let Some((p, step)) = b.next(ahead, builds) {
        match step {
            Step::Warm(w, rank) => {
                w();
                done.push((p.record, "warm"));
                b.warm_finished(rank, p);
            }
            Step::Build { ahead, new_compute } => {
                p.job.lock().unwrap().take();
                done.push((p.record, if ahead { "build ahead" } else { "build" }));
                b.built(ahead, new_compute);
            }
        }
    }
    done
}

/// Every pipeline is translated before the driver builds any of them; one a bind wants is
/// left to the workers.
#[test]
fn the_backlog_translates_every_new_pipeline_before_building_it() {
    let mut b = Backlog::default();
    let wanted = pending(4, true);
    wanted.sent.store(true, Ordering::Release);
    b.push(pending(2, true));
    b.push(wanted);
    b.push(pending(5, false));
    b.push(pending(3, true));
    assert_eq!(drain(&mut b, true, true), [(2, "warm"), (3, "warm"), (5, "build ahead"), (2, "build ahead"), (3, "build ahead")]);
    assert_eq!(b.len(), 0);
}

/// Switched off or short of commit (`ahead` false), nothing is worked on; past the cap
/// (`builds` false) the pipelines are translated but not built. They wait.
#[test]
fn nothing_is_built_ahead_when_switched_off_or_short_of_commit() {
    let mut b = Backlog::default();
    b.push(pending(1, true));
    b.push(pending(2, false));
    assert!(drain(&mut b, false, true).is_empty());
    assert_eq!(b.len(), 2, "they wait");
    assert_eq!(drain(&mut b, true, false), [(1, "warm")]);
    assert_eq!(b.len(), 2);
    assert_eq!(drain(&mut b, true, true), [(2, "build ahead"), (1, "build ahead")]);
    assert_eq!(ahead_cap_of(None), 0, "Windows default off until PSO eviction bounds the shader heap");
    assert_eq!(ahead_cap_of(Some(" 0 ")), 0, "UCL_PSO_AHEAD=0: off");
    assert_eq!(ahead_cap_of(Some("100")), 100);
    assert_eq!(ahead_cap_of(Some("lots")), 0, "Windows: unparseable value keeps 0 default");
    assert_eq!(ahead_cap_for(None, true), 0, "under Wine: default off to conserve unified memory");
    assert_eq!(ahead_cap_for(Some("256"), true), 256, "under Wine: explicit UCL_PSO_AHEAD overrides default");
    assert_eq!(ahead_cap_for(Some("lots"), true), 0, "under Wine: unparseable value keeps 0 default");
}

/// When `UCL_PSO_AHEAD > 0`, rank-skipped earlier-used pipelines build ahead in strict priority
/// order before unused pipelines: used compute (rank order), then used graphics (warm + build in
/// rank order), then unused compute, then unused graphics.
#[test]
fn rank_skipped_used_keys_build_ahead_before_unused_keys() {
    let mut b = Backlog::default();
    b.push(pending_compute(10));
    b.push(pending(20, true));
    b.push(pending(21, false));
    b.push_ranked(900, pending_compute(12));
    b.push_ranked(600, pending_compute(11));
    b.push_ranked(800, pending(23, false));
    b.push_ranked(700, pending(22, true));
    assert_eq!(
        drain(&mut b, true, true),
        [
            (11, "build ahead"),
            (12, "build ahead"),
            (22, "warm"),
            (22, "build ahead"),
            (23, "build ahead"),
            (10, "build ahead"),
            (20, "warm"),
            (21, "build ahead"),
            (20, "build ahead"),
        ]
    );
    assert_eq!(b.len(), 0);

    // Past the build cap (`builds = false`): used graphics still warm before unused graphics,
    // and neither compute nor graphics builds run.
    b.push(pending_compute(30));
    b.push(pending(31, true));
    b.push_ranked(700, pending(32, true));
    assert_eq!(drain(&mut b, true, false), [(32, "warm"), (31, "warm")]);
}

/// While a worker is warming a rank-skipped earlier-used graphics pipeline (`Step::Warm`),
/// unused compute and graphics lanes wait so another worker cannot spend `AHEAD_BUILDS` slots on
/// unused pipelines before the used one enters `used_cold`. Bound `spared` pipelines still proceed,
/// and claiming a warming pipeline still decrements `used_warms_in_flight`.
#[test]
fn used_warm_in_flight_holds_back_unused_lanes() {
    let mut b = Backlog::default();
    let used_gfx = pending(40, true);
    b.push_ranked(700, used_gfx);
    b.push(pending_compute(41));
    b.push(pending(42, true));
    b.push(pending(43, false));

    let (warming, step) = b.next(true, true).expect("used graphics warm starts first");
    assert_eq!(warming.record, 40);
    let Step::Warm(w, Some(700)) = step else { panic!("expected ranked Step::Warm") };
    assert_eq!(b.used_warms_in_flight, 1);

    // Another worker polling while the used graphics pipeline is warming gets nothing from the
    // unused compute/warm/cold lanes.
    assert!(b.next(true, true).is_none(), "unused lanes must wait while a used warm is in flight");

    // Bound `spared` pipelines are never held back by speculative warm-up.
    let spared = pending_compute(44);
    spared.sent.store(true, Ordering::Release);
    b.spared.push_back(spared);
    let (sp, sp_step) = b.next(true, true).expect("spared pipeline still runs immediately");
    assert_eq!(sp.record, 44);
    assert!(matches!(sp_step, Step::Build { ahead: false, new_compute: true }));
    b.built(false, true);

    // Finishing the warm moves the used pipeline to `used_cold` and builds it before unused work.
    w();
    b.warm_finished(Some(700), warming);
    assert_eq!(b.used_warms_in_flight, 0);
    assert_eq!(
        drain(&mut b, true, true),
        [
            (40, "build ahead"),
            (41, "build ahead"),
            (42, "warm"),
            (43, "build ahead"),
            (42, "build ahead"),
        ]
    );

    // If a warming ranked pipeline is claimed by a bind before warm finishes, `warm_finished`
    // must still decrement `used_warms_in_flight` so unused lanes unblock.
    let claimed_mid_warm = pending(50, true);
    b.push_ranked(701, claimed_mid_warm.clone());
    b.push(pending_compute(51));
    let (p50, step50) = b.next(true, true).expect("ranked warm starts");
    assert!(matches!(step50, Step::Warm(_, Some(701))));
    assert_eq!(b.used_warms_in_flight, 1);
    assert!(b.next(true, true).is_none());
    claimed_mid_warm.sent.store(true, Ordering::Release);
    b.warm_finished(Some(701), p50);
    assert_eq!(b.used_warms_in_flight, 0);
    assert_eq!(drain(&mut b, true, true), [(51, "build ahead")]);
}

#[test]
fn ranked_preloads_defer_unknown_build_ahead() {
    let commit_calls = Cell::new(0);
    let ranked_calls = Cell::new(0);
    let probe = |enabled, free, ranked| ahead_room_for(
        enabled,
        || { commit_calls.set(commit_calls.get() + 1); free },
        || { ranked_calls.set(ranked_calls.get() + 1); ranked },
    );
    assert!(!probe(false, true, false));
    assert_eq!((commit_calls.get(), ranked_calls.get()), (0, 0), "disabled build-ahead does no probing");
    assert!(!probe(true, false, false));
    assert_eq!((commit_calls.get(), ranked_calls.get()), (1, 0), "low commit does not scan the queue");
    assert!(probe(true, true, false));
    assert!(!probe(true, true, true), "proven earlier-use work takes priority");

    let mut b = Backlog::default();
    let spared = pending_compute(3);
    spared.sent.store(true, Ordering::Release);
    b.spared.push_back(spared);
    b.push(pending_compute(4));
    let (build, step) = b.next(false, true).expect("a bound spared pipeline is still built");
    assert_eq!(build.record, 3);
    assert!(matches!(step, Step::Build { ahead: false, new_compute: true }));
    b.built(false, true);
    assert!(b.next(false, true).is_none(), "unknown speculative work stays deferred");
}

#[test]
fn preload_matches_exact_recipes_and_bounds_variants_on_windows_and_wine() {
    assert_eq!(used_pipelines::preload_cap_for(None, false), used_pipelines::WINDOWS_PRELOAD_CAP);
    assert!(used_pipelines::preload_headroom_ok_for(Some(3 << 30), 20 << 30, 48 << 30));
    assert!(used_pipelines::preload_headroom_ok_for(Some(used_pipelines::PRELOAD_MIN_AVAIL_PHYS), 40 << 30, 48 << 30));
    assert!(!used_pipelines::preload_headroom_ok_for(Some(used_pipelines::PRELOAD_MIN_AVAIL_PHYS - 1), 20 << 30, 48 << 30));
    assert!(!used_pipelines::preload_headroom_ok_for(Some(4 << 30), 41 << 30, 48 << 30));
    assert!(used_pipelines::preload_headroom_ok_for(None, 20 << 30, 48 << 30));
    assert_eq!(used_pipelines::preload_cap_for(None, true), used_pipelines::WINE_PRELOAD_CAP);
    assert_eq!(used_pipelines::preload_cap_for(Some("64"), false), 64);
    assert_eq!(used_pipelines::preload_cap_for(Some("64"), true), 64);
    assert_eq!(used_pipelines::preload_cap_for(Some("all"), false), usize::MAX);
    assert_eq!(used_pipelines::preload_cap_for(Some("unlimited"), false), usize::MAX);
    assert_eq!(used_pipelines::preload_cap_for(Some("all"), true), usize::MAX);
    assert_eq!(used_pipelines::preload_cap_for(Some("0"), false), 0);
    assert_eq!(used_pipelines::preload_cap_for(Some("0"), true), 0);

    // Windows two-pass rank-ordered admission (cap = 4 over 4 keys):
    //   rank 0 (boot/menu gfx key 0x10): 3 recorded recipes (0xbb, 0xcc, 0xcd)
    //   rank 1 (boot compute key 0x20):  compute key
    //   rank 2 (PS-before-MS mesh key 0x55): no entry under 0x55 in recipes_by_key (record used MS-then-PS)
    //   rank 3 (world gfx key 0x30):     2 recorded recipes (0xd1, 0xd2)
    //   rank 4 (late compute key 0x40):  past cap
    // Pass 1 gives every key in ranks 0..3 its first slot so rank 0's extra variants (0xcc, 0xcd)
    // cannot starve ranks 1..3; rank 4 (0x40) and secondary variants (0xcc, 0xcd, 0xd2) get SkippedRank.
    let earlier: HashMap<u64, usize> = [(0x10, 0), (0x20, 1), (0x55, 2), (0x30, 3), (0x40, 4)].into_iter().collect();
    let recipes_by_key: HashMap<u64, Vec<u64>> = [
        (0x10, vec![0xbb, 0xcc, 0xcd]),
        (0x30, vec![0xd1, 0xd2]),
    ].into_iter().collect();
    let budget = used_pipelines::RankedPreloadBudget::build(&earlier, &recipes_by_key, 4);

    let keys = Mutex::new(HashSet::new());
    let recipes = Mutex::new(HashSet::new());
    let total = AtomicUsize::new(0);

    // Even when higher-ranked world pipelines arrive FIRST in asset order, they cannot steal
    // slots from rank 0-2 boot/menu recipes.
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, true, 0x40, 0, true, false, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedRank
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x30, 0xd2, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedRank
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x30, 0xd1, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::Admitted
    );
    // Mesh stream with PS-before-MS runtime key 0x55 (not in recipes_by_key, admitted as a key in
    // Pass 1): first exact matching recipe (0xfa) is admitted into 0x55's key slot; duplicate is
    // SkippedDuplicate; a second distinct recipe (0xfb) on 0x55 gets SkippedRank (staying <= cap);
    // an unmatched variant (0xfc) gets SkippedRecipe.
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x55, 0xfc, true, false, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedRecipe
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x55, 0xfa, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::Admitted
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x55, 0xfa, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedDuplicate
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x55, 0xfb, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedRank
    );
    // Rank 0 arriving LAST: unmatched variant is SkippedRecipe, first recorded recipe (0xbb) is
    // guaranteed Admitted, duplicate is SkippedDuplicate, extra variant (0xcc) gets SkippedRank
    // because cap=4 was spent giving ranks 0..3 one slot each; rank 1 compute is guaranteed Admitted.
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x10, 0xaa, true, false, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedRecipe
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x10, 0xbb, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::Admitted
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x10, 0xbb, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedDuplicate
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x10, 0xcc, true, true, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedRank
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, true, 0x20, 0, true, false, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::Admitted
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, true, 0x20, 0, true, false, 4, Some(&budget), &keys, &recipes, &total),
        used_pipelines::PreloadDecision::SkippedDuplicate
    );

    // Pass 2 fills remaining slots in rank order when cap > number of keys (cap = 6 over 5 keys:
    // Pass 1 reserves 5 slots for ranks 0..4, Pass 2 gives the 6th slot to rank 0's 2nd recipe 0xcc).
    let budget6 = used_pipelines::RankedPreloadBudget::build(&earlier, &recipes_by_key, 6);
    let keys6 = Mutex::new(HashSet::new());
    let recipes6 = Mutex::new(HashSet::new());
    let total6 = AtomicUsize::new(0);
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x10, 0xcc, true, true, 6, Some(&budget6), &keys6, &recipes6, &total6),
        used_pipelines::PreloadDecision::Admitted
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x10, 0xcd, true, true, 6, Some(&budget6), &keys6, &recipes6, &total6),
        used_pipelines::PreloadDecision::SkippedRank
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, true, 0x40, 0, true, false, 6, Some(&budget6), &keys6, &recipes6, &total6),
        used_pipelines::PreloadDecision::Admitted
    );

    // Cap 0 disables preloading outright (while still filtering unmatched graphics recipes).
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x50, 0xee, true, false, 0, None, &Mutex::new(HashSet::new()), &Mutex::new(HashSet::new()), &AtomicUsize::new(0)),
        used_pipelines::PreloadDecision::SkippedRecipe
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, true, 0x50, 0, false, false, 0, None, &Mutex::new(HashSet::new()), &Mutex::new(HashSet::new()), &AtomicUsize::new(0)),
        used_pipelines::PreloadDecision::SkippedCap
    );

    // `UCL_PSO_PRELOAD_CAP=all` (usize::MAX) still filters unmatched recipes on Windows unless
    // `UCL_PSO_PRELOAD=all` opts back into all variants.
    let uncapped_total = AtomicUsize::new(0);
    assert_eq!(
        used_pipelines::decide_preload_for(false, false, false, 0x60, 0xee, true, false, usize::MAX, None, &keys, &recipes, &uncapped_total),
        used_pipelines::PreloadDecision::SkippedRecipe
    );
    assert_eq!(
        used_pipelines::decide_preload_for(false, true, false, 0x60, 0xee, true, false, usize::MAX, None, &keys, &recipes, &uncapped_total),
        used_pipelines::PreloadDecision::Admitted
    );

    // Under Wine (`under_wine = true`), the rank cutoff does NOT apply so the PS5/Wine path stays
    // unchanged: even a high-ranked key is admitted up to the creation-order cap.
    let wine_keys = Mutex::new(HashSet::new());
    let wine_recipes = Mutex::new(HashSet::new());
    let wine_total = AtomicUsize::new(0);
    assert_eq!(
        used_pipelines::decide_preload_for(true, false, true, 0x999, 0, true, false, 2, None, &wine_keys, &wine_recipes, &wine_total),
        used_pipelines::PreloadDecision::Admitted
    );
    assert_eq!(
        used_pipelines::decide_preload_for(true, false, false, 0x888, 0xf1, true, true, 2, None, &wine_keys, &wine_recipes, &wine_total),
        used_pipelines::PreloadDecision::Admitted
    );
    assert_eq!(
        used_pipelines::decide_preload_for(true, false, true, 0x777, 0, true, false, 2, None, &wine_keys, &wine_recipes, &wine_total),
        used_pipelines::PreloadDecision::SkippedCap
    );

    // `gfx_records::payload_shader_set_key` extracts the shader-set key from pipeline records
    // (tags 1, 3, 4) and ignores shader entries (tag 2) or truncated/zero payloads.
    let mut pipe_rec = vec![1u8];
    pipe_rec.extend_from_slice(&0x1234_5678_9ABC_DEF0u64.to_le_bytes());
    assert_eq!(super::super::gfx_records::payload_shader_set_key(&pipe_rec), Some(0x1234_5678_9ABC_DEF0));
    pipe_rec[0] = 3;
    assert_eq!(super::super::gfx_records::payload_shader_set_key(&pipe_rec), Some(0x1234_5678_9ABC_DEF0));
    pipe_rec[0] = 4;
    assert_eq!(super::super::gfx_records::payload_shader_set_key(&pipe_rec), Some(0x1234_5678_9ABC_DEF0));
    pipe_rec[0] = 2;
    assert_eq!(super::super::gfx_records::payload_shader_set_key(&pipe_rec), None);
    assert_eq!(super::super::gfx_records::payload_shader_set_key(&[1u8; 4]), None);
    assert_eq!(super::super::gfx_records::payload_shader_set_key(&[1, 0, 0, 0, 0, 0, 0, 0, 0]), None);
}

#[test]
fn preload_admission_line_reports_preloaded_and_skipped_counts() {
    let empty = used_pipelines::PreloadAdmissionStats { cap: 512, ..Default::default() };
    assert!(preload_admission_line(&empty, &empty).is_none());

    let now = used_pipelines::PreloadAdmissionStats {
        admitted: 512,
        skipped_rank: 1500,
        skipped_recipe: 2800,
        skipped_duplicate: 200,
        skipped_cap: 18,
        cap: 512,
    };
    let line = preload_admission_line(&now, &empty).expect("changed stats emit a line");
    assert!(line.contains("512 preloaded (cap 512)"), "{line}");
    assert!(line.contains("4518 skipped (1500 past rank, 2800 unmatched recipe, 200 duplicate, 18 past cap)"), "{line}");
    assert!(preload_admission_line(&now, &now).is_none(), "unchanged stats are quiet");
}

/// Compute pipelines have a lane of their own, before the graphics ones; they are built only
/// with room (`ahead`) and under the cap (`builds`), and one a bind wants is left to the
/// workers.
#[test]
fn new_compute_pipelines_are_built_before_graphics_ones() {
    let mut b = Backlog::default();
    let wanted = pending_compute(6);
    wanted.sent.store(true, Ordering::Release);
    b.push(pending(1, true));
    b.push(pending_compute(3));
    b.push(wanted);
    b.push(pending_compute(5));
    assert_eq!(drain(&mut b, true, true), [(3, "build ahead"), (5, "build ahead"), (1, "warm"), (1, "build ahead")]);
    assert_eq!(b.len(), 0);
    b.push(pending_compute(3));
    b.push(pending(2, false));
    assert!(drain(&mut b, false, true).is_empty());
    assert_eq!(b.len(), 2, "short of commit: they wait");
    assert!(drain(&mut b, true, false).is_empty());
    assert_eq!(b.len(), 2, "past the cap: they wait");
    assert_eq!(drain(&mut b, true, true), [(3, "build ahead"), (2, "build ahead")]);
}

/// While a worker builds a new compute pipeline, the other workers get the graphics ones, not
/// the next new compute one.
#[test]
fn one_worker_at_a_time_builds_new_compute_pipelines() {
    let mut b = Backlog::default();
    b.push(pending_compute(3));
    b.push(pending_compute(4));
    b.push(pending(1, false));
    let take = |b: &mut Backlog| b.next(true, true).map(|(p, step)| (p.record, matches!(step, Step::Build { new_compute: true, .. })));
    assert_eq!(take(&mut b), Some((3, true)));
    assert_eq!(take(&mut b), Some((1, false)), "a graphics one while the new compute one is built");
    assert_eq!(take(&mut b), None, "the next new compute one waits for the one being built");
    b.built(true, false);
    assert_eq!(take(&mut b), None);
    b.built(true, true);
    assert_eq!(take(&mut b), Some((4, true)));
}

/// A pipeline binds go on without (`image_only`) goes to the backlog at its first bind, not to
/// the workers builds a bind waits for go to, and is built in the lane of new compute ones:
/// before them and one at a time with them, also short of commit and past the cap. Its place
/// in a lane from when it was made is passed over.
#[test]
fn a_pipeline_binds_go_on_without_is_built_by_the_backlog_one_at_a_time() {
    let q = Preload { list: Mutex::new(Backlog::default()), cv: Condvar::new() };
    let spared = pending_compute(7);
    {
        let mut b = q.list.lock().unwrap();
        b.push(pending_compute(3));
        b.push(spared.clone());
        b.push(pending(2, false));
    }
    // (as `resolve_spared` does)
    spared.sent.store(true, Ordering::Release);
    send_spared(&spared, Some(&q));
    let mut b = q.list.lock().unwrap();
    let mut take = |ahead: bool| {
        b.next(ahead, ahead).map(|(p, step)| {
            p.job.lock().unwrap().take();
            let Step::Build { ahead, new_compute } = step else { panic!("{} was not built", p.record) };
            (p.record, ahead, new_compute)
        })
    };
    assert_eq!(take(false), Some((7, false, true)), "short of commit and past the cap it is built, in the new compute lane");
    assert_eq!(take(true), Some((2, true, false)), "a graphics one while it is built");
    assert_eq!(take(true), None, "the next new compute one waits for it");
    b.built(false, true);
    assert_eq!(b.next(true, true).map(|(p, _)| p.record), Some(3));
    b.built(true, true);
    assert!(b.next(true, true).is_none(), "its place from when it was made is passed over");
    assert_eq!(b.len(), 0);
}

/// Bound under a wait budget, a pipeline binds go on without is built by a backlog worker,
/// not by the workers builds a bind waits for go to.
#[test]
fn a_pipeline_binds_go_on_without_is_not_built_by_the_workers_binds_wait_for() {
    if preload_backlog().is_none() {
        crate::gpu::recomp::runner::skip_test("no backlog (UCL_PSO_PRELOAD=0)");
        return;
    }
    let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
    let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
    let standin = 0x7E57_B0A3usize;
    let (tx, rx) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    submit_lazy(standin, true, Box::new(move || {
        let _ = tx.send(std::thread::current().name().map(str::to_owned));
        let _ = gate_rx.recv_timeout(std::time::Duration::from_secs(10));
        0x5C5C
    }), 0);
    image_only(standin);
    assert_eq!(resolve_wait_for(standin, Some(std::time::Duration::from_millis(30))), standin, "still being built: the stand-in");
    let _ = gate_tx.send(());
    let on = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker builds it");
    assert!(on.as_deref().is_some_and(|n| n.starts_with("ucl-pso-ahead-")), "built on {on:?}");
    let start = std::time::Instant::now();
    while is_pending(standin) && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(resolve_wait_for(standin, None), 0x5C5C);
    let _ = released(standin);
}

/// A lazy compute pipeline of shaders no run used yet stays pending under default `UCL_PSO_AHEAD=0`
/// and is built ahead with no bind when `UCL_PSO_AHEAD > 0` and commit is free.
#[test]
fn a_lazy_compute_pipeline_of_new_shaders_is_built_ahead_of_its_first_use() {
    const CHILD: &str = "UCL_TEST_BUILD_AHEAD_ENABLED_CHILD";
    if std::env::var_os(CHILD).is_none() && std::env::var_os("UCL_PSO_AHEAD").is_none() {
        // Default (`UCL_PSO_AHEAD=0`): unknown pipeline must not be built ahead.
        let standin = 0x7E57_C0F0usize;
        submit_lazy(standin, true, Box::new(|| 0x6868), 0x5EED_C0F0);
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(is_pending(standin), "default UCL_PSO_AHEAD=0 must not build unknown pipelines ahead");
        released(standin);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::pso_async::backlog_tests::a_lazy_compute_pipeline_of_new_shaders_is_built_ahead_of_its_first_use",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_PSO_AHEAD", "16")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    let standin = 0x7E57_C011usize;
    let room = ahead_room() && preload_backlog().is_some();
    submit_lazy(standin, true, Box::new(|| 0x6969), 0x5EED_C011);
    let start = std::time::Instant::now();
    let limit = std::time::Duration::from_secs(if room { 10 } else { 1 });
    while is_pending(standin) && start.elapsed() < limit {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    if room {
        assert!(!is_pending(standin), "built with no bind");
        assert_eq!(resolve(standin), 0x6969);
    } else {
        assert!(is_pending(standin), "short of commit: not built ahead");
    }
    released(standin);
}

/// The names of the backlog's workers alive now (`spawn_backlog_worker`).
fn preload_workers() -> Vec<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    let mut names = Vec::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        assert_ne!(snap, INVALID_HANDLE_VALUE, "no thread snapshot");
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            let h = if te.th32OwnerProcessID == GetCurrentProcessId() { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, te.th32ThreadID) } else { std::ptr::null_mut() };
            if !h.is_null() {
                let mut p: *mut u16 = std::ptr::null_mut();
                if GetThreadDescription(h, &mut p) >= 0 && !p.is_null() {
                    let n = (0..).take_while(|&i| *p.add(i) != 0).count();
                    let name = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
                    LocalFree(p.cast());
                    if name.starts_with("ucl-pso-ahead-") {
                        names.push(name);
                    }
                }
                CloseHandle(h);
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
    }
    names
}

/// A giant build ahead on a backlog worker waits for its pipeline's first use
/// (`real::huge_compile_turn`) and does not stop the lane of new compute pipelines meanwhile:
/// the next one is built while it waits, by the worker that took the waiting one's place
/// (`build_parks`). Once a bind waits for it, it gets the giant slot and is built; its thread
/// then ends without giving the lane back a second time (it holds another worker's build), and
/// as many workers are left as before. Without that a pipeline the title never uses held the
/// lane for good.
#[test]
fn a_parked_giant_build_ahead_leaves_the_lane_of_new_compute_pipelines_to_the_next() {
    const CHILD: &str = "UCL_TEST_PARKED_GIANT_AHEAD_CHILD";
    if std::env::var_os(CHILD).is_none() && std::env::var_os("UCL_PSO_AHEAD").is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::pso_async::backlog_tests::a_parked_giant_build_ahead_leaves_the_lane_of_new_compute_pipelines_to_the_next",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_PSO_AHEAD", "16")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    use std::time::{Duration, Instant};
    let until = |done: &dyn Fn() -> bool, limit: Duration| {
        let start = Instant::now();
        while !done() && start.elapsed() < limit {
            std::thread::sleep(Duration::from_millis(5));
        }
        done()
    };
    if preload_backlog().is_none() || !ahead_room() {
        crate::gpu::recomp::runner::skip_test("no build ahead (UCL_PSO_PRELOAD=0, UCL_PSO_AHEAD=0 or short of commit)");
        return;
    }
    // (as `preload_backlog` starts them; a thread names itself once it runs)
    let workers = (crate::gpu::recomp::dxc::compile_threads() / 4).clamp(2, 4);
    assert!(until(&|| preload_workers().len() == workers, Duration::from_secs(10)), "the backlog's workers: {:?}", preload_workers());
    let (giant, next, holder, last) = (0x7E57_C030usize, 0x7E57_C031usize, 0x7E57_C032usize, 0x7E57_C033usize);
    // the giant build: its worker's name, then its turn at the giant slot
    let (on_tx, on) = mpsc::channel();
    let (through_tx, through) = mpsc::channel();
    submit_lazy(giant, true, Box::new(move || {
        let _ = on_tx.send(std::thread::current().name().map(str::to_owned));
        let slot = super::super::real::huge_compile_turn(super::super::real::GIANT_DRIVER_COMPILE);
        let _ = through_tx.send(());
        drop(slot);
        0x6B6B
    }), 0x5EED_C030);
    let parked = on.recv_timeout(Duration::from_secs(10)).expect("a backlog worker builds it ahead").unwrap_or_default();
    assert!(parked.starts_with("ucl-pso-ahead-"), "built on {parked:?}");
    submit_lazy(next, true, Box::new(|| 0x6C6C), 0x5EED_C031);
    assert!(until(&|| !is_pending(next), Duration::from_secs(10)), "the next new compute pipeline is not built while the giant one waits");
    assert!(is_pending(giant), "nobody used the giant one: it is not built");
    assert!(through.try_recv().is_err(), "a giant build ahead took its turn");
    assert!(until(&|| preload_workers().len() == workers + 1, Duration::from_secs(10)), "another worker took the waiting one's place: {:?}", preload_workers());
    // a new compute build the lane holds when the giant build ends
    let (held_tx, held) = mpsc::channel();
    let (go, finish) = mpsc::channel::<()>();
    submit_lazy(holder, true, Box::new(move || {
        let _ = held_tx.send(());
        let _ = finish.recv_timeout(Duration::from_secs(20));
        0x6D6D
    }), 0x5EED_C032);
    held.recv_timeout(Duration::from_secs(10)).expect("the lane's next build starts");
    assert_eq!(resolve_wait_for(giant, None), 0x6B6B, "wanted, the giant build is made");
    assert!(through.try_recv().is_ok(), "it went through the giant slot");
    assert!(until(&|| !preload_workers().contains(&parked), Duration::from_secs(10)), "the waiting worker's thread did not end");
    assert_eq!(preload_workers().len(), workers, "as many workers as before: {:?}", preload_workers());
    // the lane is still the holder's: the giant build's end did not give it back again
    submit_lazy(last, true, Box::new(|| 0x6E6E), 0x5EED_C033);
    std::thread::sleep(Duration::from_millis(300));
    assert!(is_pending(last), "a second new compute build went while one was out");
    go.send(()).unwrap();
    assert!(until(&|| !is_pending(last), Duration::from_secs(10)), "the lane went back after the holder's build");
    assert_eq!(resolve(next), 0x6C6C);
    assert_eq!(resolve(holder), 0x6D6D);
    assert_eq!(resolve(last), 0x6E6E);
    for standin in [giant, next, holder, last] {
        released(standin);
    }
}

#[test]
fn unused_ahead_backlog_is_capped_and_paused_during_foreground_work() {
    assert_eq!(parse_ahead_backlog_max(None), DEFAULT_AHEAD_BACKLOG_MAX);
    assert_eq!(parse_ahead_backlog_max(Some("")), DEFAULT_AHEAD_BACKLOG_MAX);
    assert_eq!(parse_ahead_backlog_max(Some("bad")), DEFAULT_AHEAD_BACKLOG_MAX);
    assert_eq!(parse_ahead_backlog_max(Some("0")), 0);
    assert_eq!(parse_ahead_backlog_max(Some(" 512 ")), 512);

    assert!(unused_ahead_allowed_for(false, false));
    assert!(!unused_ahead_allowed_for(true, false), "title_held pauses speculative unused ahead");
    assert!(!unused_ahead_allowed_for(false, true), "foreground builds pause speculative unused ahead");
    assert!(!unused_ahead_allowed_for(true, true));

    let mut b = Backlog::default();
    assert!(b.push_capped(pending_compute(1), 3));
    assert!(b.push_capped(pending(2, true), 3));
    assert!(b.push_capped(pending(3, false), 3));
    assert_eq!(b.unused_len(), 3);
    // 4th unused entry is rejected by the cap.
    assert!(!b.push_capped(pending_compute(4), 3));
    assert!(!b.push_capped(pending(5, true), 3));
    assert_eq!(b.unused_len(), 3);

    // Ranked earlier-used and spared entries are NOT capped and stay prioritized ahead of unused.
    b.push_ranked(100, pending_compute(10));
    b.push_ranked(200, pending(11, false));
    let spared_unwanted = pending_compute(12);
    spared_unwanted.sent.store(true, Ordering::Release);
    b.spared.push_back(spared_unwanted);
    let spared_wanted = pending_compute(13);
    spared_wanted.sent.store(true, Ordering::Release);
    spared_wanted.wanted.store(true, Ordering::Release);
    b.spared.push_back(spared_wanted);
    assert_eq!(b.unused_len(), 3);
    assert_eq!(b.len(), 7);

    // When `unused_allowed == false` (title_held or foreground busy), actively bound spared builds
    // always drain (wanted first, then FIFO) alongside ranked earlier-used entries, while
    // speculative unused entries remain paused.
    let (p, step) = b.next_with_unused(true, true, false).expect("wanted spared runs first while foreground busy");
    assert_eq!(p.record, 13);
    assert!(matches!(step, Step::Build { ahead: false, new_compute: true }));
    b.built(false, true);

    let (p, step) = b.next_with_unused(true, true, false).expect("actively bound spared drains FIFO even while unused paused");
    assert_eq!(p.record, 12);
    assert!(matches!(step, Step::Build { ahead: false, new_compute: true }));
    b.built(false, true);

    let (p, _) = b.next_with_unused(true, true, false).expect("ranked compute runs while unused paused");
    assert_eq!(p.record, 10);
    b.built(true, true);

    let (p, _) = b.next_with_unused(true, true, false).expect("ranked graphics runs while unused paused");
    assert_eq!(p.record, 11);

    assert!(
        b.next_with_unused(true, true, false).is_none(),
        "speculative unused entries must pause when unused_allowed is false"
    );
    assert_eq!(b.spared.len(), 0, "actively bound spared entries drained without starving");
    assert_eq!(b.unused_len(), 3, "paused unused entries stay queued for later");

    // Once idle (`unused_allowed == true`), the remaining capped unused entries drain in order.
    assert_eq!(
        drain(&mut b, true, true),
        [(1, "build ahead"), (2, "warm"), (3, "build ahead"), (2, "build ahead")]
    );
    assert_eq!(b.len(), 0);
}

#[test]
fn spared_drains_without_unused_allowed_wanted_first_and_allows_two_concurrent() {
    let mut b = Backlog::default();
    b.push(pending_compute(99)); // speculative unused compute

    let s1 = pending_compute(1);
    let s2 = pending_compute(2);
    let s3_wanted = pending_compute(3);
    for s in [&s1, &s2, &s3_wanted] {
        s.sent.store(true, Ordering::Release);
    }
    s3_wanted.wanted.store(true, Ordering::Release);
    b.spared.push_back(s1);
    b.spared.push_back(s2);
    b.spared.push_back(s3_wanted);

    // Even with `ahead = false, builds = false, unused_allowed = false`, wanted spared runs first.
    let (first, step1) = b.next_with_unused(false, false, false).expect("wanted spared runs first");
    assert_eq!(first.record, 3);
    assert!(matches!(step1, Step::Build { ahead: false, new_compute: true }));

    // A second concurrent non-wanted spared build is allowed (`MAX_SPARED_IN_FLIGHT = 2`).
    let (second, step2) = b.next_with_unused(false, false, false).expect("second concurrent spared runs FIFO");
    assert_eq!(second.record, 1);
    assert!(matches!(step2, Step::Build { ahead: false, new_compute: true }));

    // A 3rd spared build waits while 2 are in flight, AND speculative `self.compute` also waits
    // while `spared_out > 0`.
    assert!(b.next_with_unused(false, false, false).is_none(), "capped at MAX_SPARED_IN_FLIGHT = 2");
    assert!(b.next_with_unused(true, true, true).is_none(), "speculative self.compute waits while spared_out > 0");

    // Finishing one spared build lets the 3rd spared build start immediately, while speculative
    // `self.compute` still waits until `spared_out == 0`.
    b.built(false, true);
    let (third, step3) = b.next_with_unused(false, false, false).expect("third spared starts when slot frees");
    assert_eq!(third.record, 2);
    assert!(matches!(step3, Step::Build { ahead: false, new_compute: true }));
    assert!(b.next_with_unused(true, true, true).is_none(), "speculative compute still waits on spared_out == 2");

    b.built(false, true);
    assert!(b.next_with_unused(true, true, true).is_none(), "speculative compute still waits on spared_out == 1");
    b.built(false, true);

    // Once `spared_out == 0`, speculative `self.compute` proceeds cleanly.
    let (spec, step_spec) = b.next_with_unused(true, true, true).expect("speculative compute unblocks at spared_out == 0");
    assert_eq!(spec.record, 99);
    assert!(matches!(step_spec, Step::Build { ahead: true, new_compute: true }));
    b.built(true, true);
    assert_eq!(b.len(), 0);
}

#[test]
fn skip_promotion_slot_releases_when_build_starts_and_skip_frames_dedup_per_frame() {
    let b = pending_compute(0x7777);
    let base_slots = SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire);
    // Simulate queued promotion: acquires a slot and marks wanted.
    SKIP_PROMOTED_ACTIVE.fetch_add(1, Ordering::AcqRel);
    b.skip_promoted.store(SKIP_PROMO_QUEUED, Ordering::Release);
    b.add_waiter(&mut b.demand.lock().unwrap());
    assert!(b.wanted.load(Ordering::Acquire));

    // When a worker begins `run_build`, the queued slot frees immediately while `wanted` remains.
    b.release_skip_promotion_slot();
    assert_eq!(b.skip_promoted.load(Ordering::Acquire), SKIP_PROMO_RUNNING);
    assert_eq!(SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire), base_slots);
    assert!(b.wanted.load(Ordering::Acquire));

    // On completion/drop, `wanted` clears without double-decrementing `SKIP_PROMOTED_ACTIVE`.
    b.release_skip_promotion();
    assert_eq!(b.skip_promoted.load(Ordering::Acquire), SKIP_PROMO_NONE);
    assert_eq!(SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire), base_slots);
    assert!(!b.wanted.load(Ordering::Acquire));

    // Distinct-frame skip counter increments at most once per present frame.
    assert_eq!(b.record_cs_skip_frame(10), 1);
    assert_eq!(b.record_cs_skip_frame(10), 1);
    assert_eq!(b.record_cs_skip_frame(11), 2);
    assert_eq!(b.record_cs_skip_frame(12), 3);
}

#[test]
fn preload_headroom_allows_large_menu_private_when_commit_healthy_and_enforces_ceilings() {
    const MB: u64 = 1 << 20;
    const GB: u64 = 1 << 30;
    let min_avail = used_pipelines::PRELOAD_MIN_AVAIL_PHYS;
    assert_eq!(min_avail, 768 * MB);

    // Aligned with `CACHED_BLOB_COMPILES` `768/1024 MiB` phys + `4/5 GiB` commit hysteresis:
    // - Unthrottled (`ram_throttled=false`) with `>= 768 MiB` phys, `< 85%` commit, `>= 4 GiB` free
    //   commit continues preloading.
    assert_eq!(used_pipelines::PRELOAD_MIN_AVAIL_PHYS, 768 * MB);
    assert_eq!(used_pipelines::AHEAD_MIN_AVAIL_PHYS, 768 * MB);
    assert!(
        used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(768 * MB), 28 * GB, 48 * GB, min_avail),
        "768 MiB avail_phys with 20 GiB free commit (<85%) and unthrottled latch continues preloading"
    );
    assert!(
        used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(1024 * MB), 39 * GB, 48 * GB, min_avail),
        "1024 MiB avail_phys with 9 GiB free commit (<85%) and unthrottled latch continues preloading"
    );

    // Below 768 MiB physical floor pauses preloads unconditionally (no stale 256/384 MiB bypass).
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(767 * MB), 26 * GB, 48 * GB, min_avail),
        "avail_phys below 768 MiB must pause preloads"
    );
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(403 * MB), 26 * GB, 48 * GB, min_avail),
        "403 MiB avail_phys must pause preloads under 768 MiB alignment"
    );

    // Active RAM/VRAM hysteresis latch (`ram_throttled=true`) keeps preloads paused at 900 MiB
    // until physical RAM recovers to >= 1024 MiB and free commit to >= 5 GiB.
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(true, Some(900 * MB), 26 * GB, 48 * GB, min_avail),
        "active RAM/VRAM hysteresis latch must hold preloads paused at 900 MiB"
    );
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(true, Some(2 * GB), 26 * GB, 48 * GB, min_avail),
        "active hard-reclaim / RAM hysteresis latch must pause preloads even above 1024 MiB"
    );

    // Explicit `UCL_PRELOAD_MIN_AVAIL_MB` override (e.g. 1536 MiB) is still honored.
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(1024 * MB), 26 * GB, 48 * GB, 1536 * MB),
        "explicit min_avail_phys override must still be respected"
    );

    // Free commit below 4 GiB or >= 85% sys_commit pauses preloads even when avail_phys is high.
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(4 * GB), 13 * GB, 16 * GB, min_avail),
        "avail_commit < 4 GiB must pause preloads to prevent commit exhaustion"
    );
    assert!(
        !used_pipelines::preload_headroom_ok_with_hysteresis(false, Some(4 * GB), 85 * GB, 100 * GB, min_avail),
        "hard >=85% sys_commit cap always pauses preloads"
    );

    // Speculative `UCL_PSO_AHEAD` headroom uses the exact same 768/1024 MiB hysteresis + commit gates.
    assert!(used_pipelines::ahead_headroom_ok_for(Some(768 * MB), 28 * GB, 48 * GB));
    assert!(!used_pipelines::ahead_headroom_ok_for(Some(767 * MB), 28 * GB, 48 * GB));
    assert!(!used_pipelines::ahead_headroom_ok_with_hysteresis(true, Some(900 * MB), 28 * GB, 48 * GB));
    assert!(!used_pipelines::ahead_headroom_ok_for(Some(4 * GB), 13 * GB, 16 * GB));
    assert!(!used_pipelines::ahead_headroom_ok_for(Some(4 * GB), 85 * GB, 100 * GB));
    assert!(used_pipelines::ahead_headroom_ok_for(None, 28 * GB, 48 * GB));
    assert!(!used_pipelines::ahead_headroom_ok_with_hysteresis(true, None, 28 * GB, 48 * GB));
}

#[test]
fn dmem_governor_throttles_speculative_pso_and_normal_workers() {
    use super::super::governor::Level;

    assert!(used_pipelines::dmem_allows_speculative_pso(Level::Green));
    assert!(!used_pipelines::dmem_allows_speculative_pso(Level::Soft));
    assert!(!used_pipelines::dmem_allows_speculative_pso(Level::Hard));
    assert!(!used_pipelines::dmem_allows_speculative_pso(Level::Critical));

    assert_eq!(workers::dmem_throttled_normal_target(6, Level::Green, false), 6);
    assert_eq!(workers::dmem_throttled_normal_target(6, Level::Soft, false), 6);
    assert_eq!(workers::dmem_throttled_normal_target(6, Level::Hard, false), 1);
    assert_eq!(workers::dmem_throttled_normal_target(6, Level::Hard, true), 2);
    assert_eq!(workers::dmem_throttled_normal_target(1, Level::Hard, true), 1);
    assert_eq!(workers::dmem_throttled_normal_target(6, Level::Critical, true), 1);
    assert_eq!(workers::dmem_throttled_normal_target(0, Level::Critical, true), 0);
}
