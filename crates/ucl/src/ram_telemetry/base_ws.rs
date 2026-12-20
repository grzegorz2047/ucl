//! Attribute the existing working-set probes to the largest unclaimed private
//! allocations. AllocationBase is a grouping key, not the start of a dense span.
use super::ledger::OtherAllocBase;
use super::win32::PAGE_BYTES;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct BaseSample {
    pub tick: u64,
    pub uptime_ms: u64,
    pub sampled_pages: u64,
    pub valid_pages: u64,
    pub failed_pages: u64,
    pub unsampled_bytes: u64,
    /// VA estimate, not physical ownership. Missing if any query failed or an
    /// entire disjoint fragment had no successful sample in this rotation.
    pub resident_est_bytes: Option<u64>,
}

#[derive(Default)]
struct Span {
    start: usize,
    end: usize,
    base: usize,
    sampled: u64,
    valid: u64,
    failed: u64,
    weighted: u64,
}

#[derive(Default)]
pub(crate) struct Collector {
    spans: Vec<Span>,
    cursor: usize,
}

impl Collector {
    pub(super) fn span(&mut self, base: usize, start: usize, end: usize) {
        self.spans.push(Span { start, end, base, ..Span::default() });
    }

    pub(super) fn select(&mut self, top: &[OtherAllocBase]) {
        self.spans.retain(|s| top.iter().any(|b| b.alloc_base == s.base));
        self.spans.sort_unstable_by_key(|s| s.start);
        // Merge touching regions of the same allocation even if protection
        // changes. Never cross a hole, a known-owner slice or a base change.
        self.spans.dedup_by(|next, prev| {
            if prev.end == next.start && prev.base == next.base {
                prev.end = next.end;
                true
            } else {
                false
            }
        });
    }

    // OwnerIntervalMap::ranges_for and the sampled VAs are ascending. The
    // containing owner range may start inside a page after masking known bytes.
    #[cfg_attr(not(any(windows, test)), allow(dead_code))]
    pub(crate) fn observe(&mut self, start: usize, end: usize, va: usize, weight: u64, valid: Option<bool>) {
        let lo = va.max(start);
        let hi = va.saturating_add(PAGE_BYTES).min(end);
        while self.cursor < self.spans.len() && self.spans[self.cursor].end <= lo {
            self.cursor += 1;
        }
        for span in &mut self.spans[self.cursor..] {
            if span.start >= hi {
                break;
            }
            if let Some(resident) = valid {
                span.sampled += 1;
                if resident {
                    span.valid += 1;
                    span.weighted = span.weighted.saturating_add(weight);
                }
            } else {
                span.failed += 1;
            }
        }
    }

    pub(super) fn finish(self, tick: u64) -> std::collections::BTreeMap<usize, BaseSample> {
        let mut out = std::collections::BTreeMap::new();
        for s in self.spans {
            let item = out.entry(s.base).or_insert_with(|| BaseSample {
                tick,
                resident_est_bytes: Some(0),
                ..BaseSample::default()
            });
            item.sampled_pages += s.sampled;
            item.valid_pages += s.valid;
            item.failed_pages += s.failed;
            let cap = (s.end - s.start) as u64;
            if s.sampled == 0 {
                item.unsampled_bytes += cap;
            }
            if s.failed != 0 || s.sampled == 0 {
                item.resident_est_bytes = None;
            } else if let Some(total) = &mut item.resident_est_bytes {
                *total = total.saturating_add(s.weighted.min(cap));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::ledger::{partition_va_regions, KnownOwnerRanges, OwnerId, VaKind, VaRegionInput};
    use super::super::win32::{sample_page_addresses, WS_SAMPLE_STRIDE};
    use super::*;
    use std::collections::{BTreeMap, HashSet};

    const P: usize = PAGE_BYTES;
    fn region(first: usize, len: usize, id: usize) -> VaRegionInput {
        VaRegionInput {
            base: first * P,
            alloc_base: id * P,
            size: len * P,
            is_commit: true,
            kind: VaKind::Private,
            protect: 4,
        }
    }

    fn probe(
        regions: &[VaRegionInput],
        known: &KnownOwnerRanges,
        phase: usize,
        mut valid: impl FnMut(usize) -> Option<bool>,
    ) -> BTreeMap<usize, BaseSample> {
        let mut c = Collector::default();
        let part = partition_va_regions(regions, known, &HashSet::new(), Some(&mut c));
        let plain = partition_va_regions(regions, known, &HashSet::new(), None);
        assert_eq!(plain.top_other_bases, part.top_other_bases);
        assert_eq!(plain.committed_by_owner, part.committed_by_owner);
        for o in OwnerId::ALL {
            assert_eq!(plain.intervals.ranges_for(o), part.intervals.ranges_for(o));
        }
        for (start, len) in part.intervals.ranges_for(OwnerId::DriverOrHeapOther) {
            let (addrs, stride) = sample_page_addresses(start, len, phase, WS_SAMPLE_STRIDE);
            for va in addrs {
                c.observe(start, start + len, va, (stride * P) as u64, valid(va / P));
            }
        }
        c.finish(80)
    }

    #[test]
    fn excludes_known_owners_holes_wc_and_nonprivate_memory() {
        let regions = [
            region(38, 2, 16),
            region(16, 8, 16),
            VaRegionInput { protect: 0x404, ..region(24, 1, 16) },
            VaRegionInput { is_commit: false, ..region(25, 1, 16) },
            VaRegionInput { kind: VaKind::Other, ..region(26, 1, 26) },
            VaRegionInput { kind: VaKind::Image, ..region(27, 1, 27) },
        ];
        let known = KnownOwnerRanges { sparse_cpu_copy: vec![(17 * P, 2 * P)], ..Default::default() };
        let m = probe(&regions, &known, 11, |i| Some(i != 39));
        assert_eq!(m.len(), 1);
        let r = m[&(16 * P)];
        assert_eq!((r.tick, r.sampled_pages, r.valid_pages), (80, 8, 7));
        assert_eq!(r.resident_est_bytes, Some((7 * P) as u64));
    }

    #[test]
    fn handles_holes_within_one_page_exactly() {
        let known = KnownOwnerRanges { title_xmem_hook: vec![(P + 27, 55)], ..Default::default() };
        let m = probe(&[region(1, 1, 1)], &known, 15, |_| Some(true));
        assert_eq!(m[&P].resident_est_bytes, Some((P - 55) as u64));
        assert_eq!(m[&P].sampled_pages, 2);
    }

    #[test]
    fn failed_batch_invalidates_only_intersecting_bases() {
        let m = probe(&[region(2, 6, 2), region(8, 5, 8)], &Default::default(), 0, |i| {
            if i < 4 { None } else { Some(i < 8) }
        });
        let r = m[&(2 * P)];
        assert_eq!((r.sampled_pages, r.valid_pages, r.failed_pages), (4, 4, 2));
        assert_eq!(r.resident_est_bytes, None);
        assert_eq!(m[&(8 * P)].resident_est_bytes, Some(0));
        let all_failed = probe(&[region(1, 3, 1)], &Default::default(), 0, |_| None);
        assert_eq!(all_failed[&P].resident_est_bytes, None);
        assert_eq!(all_failed[&P].failed_pages, 3);
    }

    #[test]
    fn rotating_phase_misses_are_not_zero_and_weight_does_not_spill() {
        let regions = [region(1, 15, 1), region(16, 1, 16)];
        for phase in 0..16 {
            let m = probe(&regions, &Default::default(), phase, |_| Some(true));
            let (hit, miss, n) = if phase == 15 { (16, 1, 1) } else { (1, 16, 15) };
            assert_eq!(m[&(hit * P)].resident_est_bytes, Some((n * P) as u64));
            assert_eq!(m[&(miss * P)].resident_est_bytes, None);
            assert_eq!(m[&(miss * P)].unsampled_bytes, ((16 - n) * P) as u64);
        }
    }

    #[test]
    fn effective_stride_and_fragment_local_caps() {
        let regions = [region(1, 8, 1), region(9, 9, 1), region(31, 3, 1)];
        let known = KnownOwnerRanges::default();
        let m = probe(&regions, &known, 0, |i| Some(i < 31));
        assert_eq!(m[&P].resident_est_bytes, Some((17 * P) as u64));
        let m = probe(&regions, &known, 0, |i| Some(i == 1 || i == 31));
        assert_eq!(m[&P].resident_est_bytes, Some((17 * P) as u64));
        assert_eq!(m[&P].sampled_pages, 5);
    }

    #[test]
    fn top_sixteen_only_against_independent_dense_reference() {
        let regions: Vec<_> = (1..=48).map(|id| region(id * 256, id, id * 256)).collect();
        for phase in 0..16 {
            let m = probe(&regions, &Default::default(), phase, |i| Some(i % 7 != 3));
            assert_eq!(m.len(), 16);
            for id in 33..=48 {
                let yes = (phase..id).step_by(16).filter(|k| (id * 256 + k) % 7 != 3).count();
                let estimated = (yes * 16).min(id) * P;
                assert_eq!(m[&(id * 256 * P)].resident_est_bytes, Some(estimated as u64));
            }
        }
    }
}
