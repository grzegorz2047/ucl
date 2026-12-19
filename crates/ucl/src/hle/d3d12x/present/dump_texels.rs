//! Exact counts for the raw-texel diagnostic line. Keys are still made by
//! write_frame from the first (up to) four bytes, before RGB conversion.
use std::cmp::Reverse;
use std::collections::HashMap;

const LIMIT: usize = 6;
const SMALL_KEYS: usize = 32;

pub(super) enum RawTexels {
    Legacy(HashMap<u32, usize>),
    Small { counts: Vec<(u32, usize)>, samples: usize },
    Sparse { counts: HashMap<u32, usize>, samples: usize },
    Packed(Vec<u32>),
}

impl RawTexels {
    pub(super) fn new(samples: usize, packed: bool) -> Self {
        if packed {
            // Do not allocate a whole frame of keys for a clear or a flat menu.
            Self::Small { counts: Vec::with_capacity(LIMIT), samples }
        } else {
            Self::Legacy(HashMap::new())
        }
    }

    #[inline]
    pub(super) fn record(&mut self, key: u32) {
        match self {
            Self::Legacy(counts) => *counts.entry(key).or_default() += 1,
            Self::Packed(keys) => keys.push(key),
            Self::Small { counts, samples } => {
                if let Some((_, n)) = counts.iter_mut().find(|e| e.0 == key) {
                    *n += 1;
                } else if counts.len() < SMALL_KEYS {
                    counts.push((key, 1));
                } else {
                    let mut map: HashMap<_, _> = counts.drain(..).collect();
                    map.insert(key, 1);
                    *self = Self::Sparse { counts: map, samples: *samples };
                }
            }
            Self::Sparse { counts, samples } => {
                *counts.entry(key).or_default() += 1;
                // Preserve palette-sized histograms. Convert only on a dense
                // frame and cap the transient map even for large captures.
                if counts.len() > (*samples / 64).clamp(64, 8192) {
                    let mut keys = Vec::with_capacity(*samples);
                    for (&value, &n) in counts.iter() {
                        keys.resize(keys.len() + n, value);
                    }
                    *self = Self::Packed(keys);
                }
            }
        }
    }

    pub(super) fn top(self) -> Vec<(u32, usize)> {
        match self {
            Self::Legacy(counts) => {
                let mut top: Vec<_> = counts.into_iter().collect();
                top.sort_by_key(|x| Reverse(x.1));
                top.truncate(LIMIT);
                top
            }
            Self::Small { mut counts, .. } => {
                counts.sort_unstable_by_key(|&(key, n)| (Reverse(n), key));
                counts.truncate(LIMIT);
                counts
            }
            Self::Sparse { counts, .. } => {
                let mut counts: Vec<_> = counts.into_iter().collect();
                counts.sort_unstable_by_key(|&(key, n)| (Reverse(n), key));
                counts.truncate(LIMIT);
                counts
            }
            Self::Packed(mut keys) => {
                keys.sort_unstable();
                let mut top: Vec<(u32, usize)> = Vec::with_capacity(LIMIT);
                // Runs arrive in ascending key order. Earlier keys win ties.
                for run in keys.chunk_by(|a, b| a == b) {
                    let n = run.len();
                    if top.len() == LIMIT {
                        if n <= top[LIMIT - 1].1 {
                            continue;
                        }
                        top.pop();
                    }
                    let pos = top.partition_point(|&(_, count)| count >= n);
                    top.insert(pos, (run[0], n));
                }
                top
            }
        }
    }
}

#[cfg(all(test, feature = "t-d3d12x-misc"))]
mod tests {
    use super::*;

    fn summarize(input: &[u32], packed: bool) -> Vec<(u32, usize)> {
        let mut raw = RawTexels::new(input.len(), packed);
        for &key in input {
            raw.record(key);
        }
        raw.top()
    }

    #[test]
    fn flat_and_small_counts_stay_compact() {
        assert!(summarize(&[], true).is_empty());
        let mut raw = RawTexels::new(4101, true);
        for _ in 0..4096 {
            raw.record(u32::MAX);
        }
        for key in [7, 6, 3, 5, 0] {
            raw.record(key);
        }
        assert!(matches!(raw, RawTexels::Small { .. }));
        assert_eq!(raw.top(), [(u32::MAX, 4096), (0, 1), (3, 1), (5, 1), (6, 1), (7, 1)]);
    }

    #[test]
    fn late_seventh_key_keeps_prefix_counts_and_breaks_ties_by_unsigned_key() {
        let mut input = [9, 8, 7, 6, 5, 4].repeat(64);
        input.extend([u32::MAX; 65]);
        input.extend([0; 64]);
        input.extend([8, 7, 7]);
        let expected = [(7, 66), (8, 65), (u32::MAX, 65), (0, 64), (4, 64), (5, 64)];
        assert_eq!(summarize(&input, true), expected);
        input.reverse();
        assert_eq!(summarize(&input, true), expected);
    }

    #[test]
    fn late_transitions_preserve_tied_counts_and_common_prefix() {
        let mut raw = RawTexels::new(4159, true);
        for _ in 0..4095 {
            raw.record(u32::MAX);
        }
        for key in 0..31 { raw.record(key); }
        assert!(matches!(raw, RawTexels::Small { .. }));
        for key in 31..63 { raw.record(key); }
        assert!(matches!(raw, RawTexels::Sparse { .. }));
        raw.record(63);
        assert!(matches!(raw, RawTexels::Packed(_)));
        assert_eq!(raw.top(), [(u32::MAX, 4095), (0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]);
        let palette: Vec<_> = (0..4096).rev().cycle().take(518400).collect();
        assert_eq!(summarize(&palette, true), [(1792,127), (1793,127), (1794,127), (1795,127), (1796,127), (1797,127)]);
    }

    #[test]
    fn packed_matches_full_histogram_across_distributions() {
        for mask in [0, 1, 7, 255, 0xffff, u32::MAX] {
            let mut input = Vec::new();
            let mut seed = 99u32;
            for i in 0..8192 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                input.push(if i % 7 == 0 { 0 } else { (seed ^ (seed >> 16)) & mask });
            }
            let mut reference = std::collections::BTreeMap::new();
            for &key in &input {
                *reference.entry(key).or_insert(0usize) += 1;
            }
            let mut expected: Vec<_> = reference.into_iter().collect();
            expected.sort_by_key(|x| Reverse(x.1));
            expected.truncate(6);
            assert_eq!(summarize(&input, true), expected);
            // The old randomly seeded map did not specify the order of ties.
            let old = summarize(&input, false);
            assert!(old.iter().map(|x| x.1).eq(expected.iter().map(|x| x.1)));
        }
    }
}
