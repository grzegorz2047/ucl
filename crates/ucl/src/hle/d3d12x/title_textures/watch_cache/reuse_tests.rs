//! CPU-only unit tests. The ignored timing case uses the real mirror map in an isolated process.
use super::*;
use crate::hle::kernelx::mirrors;
use std::cell::Cell;
use std::sync::Barrier;
use std::time::Instant;

const M: usize = 1 << 20;
const PAGE: usize = mirrors::PAGE;
type ResultPlan = (
    Arc<Vec<(usize, usize)>>,
    Arc<Vec<(usize, usize)>>,
    Option<WatchPlanUpdate>,
);

fn key(tex_gen: u64, mirror_gen: u64) -> WatchKey {
    WatchKey {
        sparse_gen: 1,
        tex_gen,
        res_gen: 1,
        mirror_gen,
    }
}

fn on() -> reuse::Policy<'static> {
    reuse::Policy {
        enable: true,
        meter: None,
        current: |_| true,
    }
}

fn mirror(at: usize) -> MirrorWatchPart {
    MirrorWatchPart {
        wanted: vec![(at, at + PAGE)],
        bytes: PAGE,
        all_bytes: 2 * M,
    }
}

fn simple(
    cache: &Mutex<WatchCache>,
    policy: reuse::Policy<'_>,
    k: WatchKey,
    blocks: &[usize],
    before_tex: impl FnOnce(),
    fetch: impl FnOnce(&[usize], usize) -> MirrorWatchPart,
    exact_diag: bool,
) -> ResultPlan {
    resolve_watch_ranges_with_coalesce(
        cache,
        policy,
        k,
        exact_diag,
        0,
        || vec![(M, 127 * M)],
        Vec::new,
        || {
            before_tex();
            let at = k.tex_gen as usize * 2 * M;
            TexWatchPart {
                wanted: vec![(at, at + M)],
                bytes: M,
                mirror_gpu_blocks: blocks.to_vec(),
                view_block_count: blocks.len(),
            }
        },
        fetch,
        || {
            let at = 96 * M + k.sparse_gen as usize * PAGE;
            SparseWatchPart {
                wanted: vec![(at, at + PAGE)],
                bytes: PAGE,
            }
        },
    )
}

#[test]
fn mirror_reuse_must_match_all_blocks_and_versions() {
    for exact_diag in [true, false] {
        let control = Mutex::new(WatchCache::new());
        let candidate = Mutex::new(WatchCache::new());
        let mut count = 0;
        let mut reference = 0;
        let rows = [
            (key(1, 1), [8, 10], 40, 1),
            (key(2, 1), [8, 10], 40, 1), // Only ordinary texture changed.
            (key(2, 1), [8, 10], 40, 1), // Exact hit.
            (key(3, 1), [8, 11], 60, 2), // Equal number of blocks is insufficient.
            (key(4, 2), [8, 11], 61, 3), // New location, same GPU blocks.
            (key(4, 3), [8, 11], 62, 4), // Mirror-only generation.
            (
                WatchKey {
                    sparse_gen: 2,
                    res_gen: 2,
                    ..key(5, 3)
                },
                [8, 11],
                62,
                4,
            ),
            (
                WatchKey {
                    sparse_gen: 3,
                    res_gen: 3,
                    ..key(5, 3)
                },
                [8, 11],
                62,
                4,
            ),
        ];
        for (k, blocks, at, expected) in rows {
            let a = simple(
                &control,
                reuse::Policy::off(),
                k,
                &blocks,
                || {},
                |_, _| {
                    reference += 1;
                    mirror(at * M)
                },
                exact_diag,
            );
            let b = simple(
                &candidate,
                on(),
                k,
                &blocks,
                || {},
                |b, n| {
                    assert_eq!(b, &blocks);
                    assert_eq!(n, b.len());
                    count += 1;
                    mirror(at * M)
                },
                exact_diag,
            );
            assert_eq!(a, b);
            assert_eq!(count, expected);
        }
        assert_eq!(reference, 6);
    }
}

#[test]
fn mirror_reuse_revalidates_current_generation_outside_the_cache() {
    let c = Mutex::new(WatchCache::new());
    let meter = Mutex::new(reuse::Stats::default());
    let policy = reuse::Policy {
        meter: Some(&meter),
        current: |_| false,
        ..on()
    };
    simple(
        &c,
        policy,
        key(1, 1),
        &[7],
        || {},
        |_, _| mirror(40 * M),
        true,
    );
    let r = simple(
        &c,
        policy,
        key(2, 1),
        &[7],
        || {
            assert!(c.try_lock().is_ok());
        },
        |_, _| {
            assert!(c.try_lock().is_ok());
            mirror(40 * M + PAGE)
        },
        true,
    );
    assert!(r.0.contains(&(40 * M + PAGE, PAGE)));
    let s = meter.lock().unwrap();
    assert_eq!((s.candidates, s.stale, s.reused, s.fetched), (1, 1, 0, 2));
}

#[test]
fn mirror_reuse_trace_only_checks_and_publishes_fresh_result() {
    let c = Mutex::new(WatchCache::new());
    let meter = Mutex::new(reuse::Stats::default());
    let policy = reuse::Policy {
        enable: false,
        meter: Some(&meter),
        ..on()
    };
    for (gen, at) in [(1, 40 * M), (2, 40 * M), (3, 40 * M + PAGE)] {
        let r = simple(
            &c,
            policy,
            key(gen, 1),
            &[7],
            || {},
            |_, _| mirror(at),
            true,
        );
        assert!(r.0.contains(&(at, PAGE)));
    }
    let s = meter.lock().unwrap();
    // Fault injected deliberately on the third fetch, without signalling a generation change.
    assert_eq!(
        (s.candidates, s.checked, s.mismatch, s.reused, s.fetched),
        (2, 2, 1, 0, 3)
    );
}

#[test]
fn mirror_reuse_late_worker_does_not_replace_newer_bindings() {
    let c = Mutex::new(WatchCache::new());
    let gate = Barrier::new(2);
    simple(
        &c,
        on(),
        key(1, 1),
        &[7],
        || {},
        |_, _| mirror(40 * M),
        true,
    );
    std::thread::scope(|scope| {
        let late = scope.spawn(|| {
            simple(
                &c,
                on(),
                key(2, 1),
                &[7],
                || {
                    gate.wait();
                    gate.wait();
                },
                |_, _| panic!("worker lost immutable candidate"),
                true,
            )
        });
        gate.wait();
        let latest = simple(
            &c,
            on(),
            key(3, 2),
            &[8],
            || {},
            |_, _| mirror(56 * M),
            true,
        );
        gate.wait();
        let previous = late.join().unwrap();
        assert!(previous.2.is_none());
        assert!(previous.0.contains(&(40 * M, PAGE)));
        let current = simple(
            &c,
            on(),
            key(3, 2),
            &[8],
            || panic!(),
            |_, _| panic!(),
            true,
        );
        assert!(Arc::ptr_eq(&latest.0, &current.0));
    });
    let r = simple(&c, on(), key(4, 2), &[8], || {}, |_, _| panic!(), true);
    assert!(r.0.contains(&(56 * M, PAGE)));
}

#[test]
fn mirror_reuse_incomparable_keys_never_pair_unrelated_subparts() {
    let c = Mutex::new(WatchCache::new());
    simple(
        &c,
        on(),
        key(1, 3),
        &[7],
        || {},
        |_, _| mirror(40 * M),
        true,
    );
    // Newer tex but a stale mirror. The individually cached tex slot can move ahead.
    let mixed = simple(
        &c,
        on(),
        key(2, 2),
        &[8],
        || {},
        |_, _| mirror(56 * M),
        true,
    );
    assert!(mixed.2.is_none());
    let r = simple(
        &c,
        on(),
        key(3, 3),
        &[8],
        || {},
        |_, _| mirror(68 * M),
        true,
    );
    assert!(r.0.contains(&(68 * M, PAGE)));
    assert!(!r.0.contains(&(40 * M, PAGE)));
    let stable = simple(&c, on(), key(4, 3), &[8], || {}, |_, _| panic!(), true);
    assert!(stable.0.contains(&(68 * M, PAGE)));
}

// The ignored benchmark creates metadata only. No allocation of the described GPU or CPU buffers.
const GPU: usize = 0x59_0000_0000;
const POOL: usize = 0x68_0000_0000;
const N: usize = 1546 * M / PAGE;
struct Fixture(usize);

impl Drop for Fixture {
    fn drop(&mut self) {
        for id in 0..self.0 {
            mirrors::unset_for_watch_test(GPU + id * PAGE);
        }
    }
}

fn gpu_blocks(first: usize) -> Vec<usize> {
    let first = (GPU >> mirrors::WATCH_BLOCK_SHIFT) + first;
    (first..first + N / 32).collect()
}

// Exercise the real read lock and the 0↔1 membership of (GPU block, CPU page).
// A remap happens after the lookup and before the additional candidate validation.
fn alias_check() {
    let c = Mutex::new(WatchCache::new());
    let meter = Mutex::new(reuse::Stats::default());
    let policy = reuse::Policy {
        enable: true,
        meter: Some(&meter),
        current: |k| mirrors::watch_generation_matches(k.mirror_gen),
    };
    let block = [GPU >> mirrors::WATCH_BLOCK_SHIFT];
    let fetch = |blocks: &[usize], _: usize| {
        let (wanted, all_bytes) = mirrors::shown_ranges_for_gpu_blocks(blocks);
        MirrorWatchPart {
            bytes: span_bytes(&wanted),
            wanted,
            all_bytes,
        }
    };
    mirrors::set_for_watch_test(GPU, 101, 40 * M);
    let _fixture = Fixture(2);
    let initial = mirrors::shown_gen();
    let first = simple(&c, policy, key(1, initial), &block, || {}, fetch, true);
    assert!(first.0.contains(&(40 * M, PAGE)));
    mirrors::set_for_watch_test(GPU + PAGE, 102, 40 * M);
    assert_eq!(mirrors::shown_gen(), initial);
    let unchanged = simple(&c, policy, key(2, initial), &block, || {}, fetch, true);
    assert!(unchanged.0.contains(&(40 * M, PAGE)));
    let moved = simple(
        &c,
        policy,
        key(3, initial),
        &block,
        || {
            mirrors::set_for_watch_test(GPU, 103, 40 * M + PAGE);
        },
        fetch,
        true,
    );
    assert!(moved.0.contains(&(40 * M, 2 * PAGE)));
    assert_ne!(mirrors::shown_gen(), initial);
    mirrors::unset_for_watch_test(GPU + PAGE);
    let current = simple(
        &c,
        policy,
        key(4, mirrors::shown_gen()),
        &block,
        || {},
        fetch,
        true,
    );
    assert!(current.0.contains(&(40 * M + PAGE, PAGE)));
    let s = meter.lock().unwrap();
    assert_eq!((s.candidates, s.reused, s.stale, s.fetched), (2, 1, 1, 3));
}

fn run_batch(enabled: bool, change_every: u64, rounds: u64) -> (Vec<ResultPlan>, usize, u128) {
    let c = Mutex::new(WatchCache::new());
    let fetches = Cell::new(0);
    let mut plans = Vec::with_capacity(rounds as usize);
    let policy = reuse::Policy {
        enable: enabled,
        meter: None,
        current: |k| mirrors::watch_generation_matches(k.mirror_gen),
    };
    let mut elapsed = 0;
    for i in 0..=rounds {
        let which = if change_every == 0 {
            0
        } else {
            (i / change_every) as usize & 1
        };
        let k = key(i + 1, mirrors::shown_gen());
        let t = Instant::now();
        let plan = resolve_watch_ranges_with_coalesce(
            &c,
            policy,
            k,
            true,
            8 * M,
            || vec![(POOL, 2048 * M), (POOL + 2048 * M, 2048 * M)],
            Vec::new,
            || {
                let at = POOL + (1700 + 2 * (i as usize & 1)) * M;
                let blocks = gpu_blocks(which);
                TexWatchPart {
                    wanted: vec![(at, at + 264 * M)],
                    bytes: 264 * M,
                    view_block_count: blocks.len(),
                    mirror_gpu_blocks: blocks,
                }
            },
            |blocks, _| {
                fetches.set(fetches.get() + 1);
                let (raw, all_bytes) = mirrors::shown_ranges_for_gpu_blocks(blocks);
                let wanted = merge_touching_spans(raw);
                MirrorWatchPart {
                    bytes: span_bytes(&wanted),
                    wanted,
                    all_bytes,
                }
            },
            || SparseWatchPart {
                wanted: vec![(POOL + 2048 * M, POOL + 3678 * M)],
                bytes: 1630 * M,
            },
        );
        let ns = t.elapsed().as_nanos();
        let metrics = plan.2.expect("new regular texture generation");
        assert_eq!(metrics.mirror_bytes, 1546 * M);
        if i > 0 {
            elapsed += ns;
            plans.push(plan);
        }
    }
    let n = fetches.get() - 1; // Exclude the seeding call.
    let expected = if !enabled {
        rounds
    } else {
        rounds.checked_div(change_every).unwrap_or(0)
    };
    assert_eq!(n, expected as usize);
    (plans, n, elapsed)
}

#[test]
#[ignore = "isolated CPU-only mirror metadata timing"]
fn mirror_reuse_abba() {
    assert_eq!(std::env::var("UCL_TEST_WATCH_MIRROR").as_deref(), Ok("1"));
    alias_check();
    assert_eq!(N % 32, 0);
    let mut fixture = Fixture(0);
    // A permutation to exercise the real sort/dedup path and a second block window for misses.
    for i in 0..N + 32 {
        let off = (i * 7919) % (N + 32);
        mirrors::set_for_watch_test(GPU + i * PAGE, 0x5100000 + i, POOL + off * PAGE);
        fixture.0 += 1;
    }
    assert_eq!(
        mirrors::shown_ranges_for_gpu_blocks(&gpu_blocks(0))
            .0
            .iter()
            .map(|(a, b)| b - a)
            .sum::<usize>(),
        1546 * M
    );
    for change in [0, 4, 1] {
        for rep in 0..=4 {
            let mut reference = None;
            for (slot, enabled) in [false, true, true, false].into_iter().enumerate() {
                let (plans, fetches, ns) = run_batch(enabled, change, 8);
                if let Some(first) = &reference {
                    assert_eq!(&plans, first);
                } else {
                    reference = Some(plans);
                }
                if rep > 0 {
                    println!("watch-mirror-abba change_every={change} rep={rep} slot={slot} enabled={enabled} rounds=8 fetches={fetches} resolve_ns={ns} parity=true");
                }
            }
        }
    }
}
