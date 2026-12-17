//! Shard frequently written counters. Readers still see active, unclosed command lists.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const N: usize = 32;
const KINDS: usize = 5;

#[repr(align(64))]
struct Shard([AtomicU64; KINDS]);

pub(super) struct ActivityCounts {
    shards: [Shard; N],
    logged: [AtomicU64; KINDS],
}

static NEXT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static INDEX: usize = NEXT.fetch_add(1, Relaxed) % N;
}

impl ActivityCounts {
    pub(super) const fn new() -> Self {
        Self {
            shards: [const { Shard([const { AtomicU64::new(0) }; KINDS]) }; N],
            logged: [const { AtomicU64::new(0) }; KINDS],
        }
    }

    pub(super) fn total(&self, k: usize) -> u64 {
        self.shards.iter().fold(0u64, |sum, s| sum.wrapping_add(s.0[k].load(Relaxed)))
    }

    pub(super) fn snapshot(&self) -> [u64; KINDS] {
        std::array::from_fn(|k| self.total(k))
    }

    // Sample the log threshold occasionally. The totals themselves are never batched.
    #[inline]
    pub(super) fn increment(&self, k: usize) -> bool {
        let n = INDEX.with(|&i| self.shards[i].0[k].fetch_add(1, Relaxed)).wrapping_add(1);
        if n < 64 || (!n.is_power_of_two() && n % 4096 != 0) { return false; }
        let bin = self.total(k).checked_ilog2().unwrap_or(0) as u64;
        bin >= 6 && self.logged[k].fetch_max(bin, Relaxed) < bin
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[test]
    fn activity_visible_before_close_and_survives_shard_reuse() {
        let counts = ActivityCounts::new();
        let ready = std::sync::Barrier::new(9);
        for wave in 1..=5 {
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        for k in 0..KINDS {
                            for _ in 0..100 { counts.increment(k); }
                        }
                        ready.wait();
                        ready.wait();
                    });
                }
                ready.wait();
                let during = counts.snapshot();
                ready.wait();
                assert_eq!(during, [wave * 800; KINDS]);
            });
        }
        assert_eq!(counts.snapshot(), [4000; KINDS]);
    }
}
