//! Which ranges of a texture are watched, with small gaps closed.

/// Ranges closer than this are scanned as one. A write-watch call costs ~3.5 µs however little it
/// covers, while 2 GiB of committed pages took 0.8–1.3 ms on Windows 11: an extra call breaks even
/// with scanning roughly 5–9 MiB of gap. Eight MiB still joins the 1 MiB-spaced sparse ranges that
/// otherwise made thousands of calls per submit, without scanning up to 64 MiB of unrelated pages
/// between ranges. Gap pages may be reported too; uploads still keep to the ranges they track.
pub(super) const WATCH_GAP: usize = 8 << 20;

#[derive(Clone, Copy)]
struct WatchSpan {
    region: usize,
    start: usize,
    end: usize,
}

/// Clip `wanted` to exact overlap/adjacent spans in the disjoint allocations `regions`, then bridge
/// the smallest gaps toward `target_calls`. This is best effort: allocations are never bridged, so
/// the result has at least one call per touched allocation. Invalid or overflowing allocations are
/// ignored. Production keeps using `watch_ranges` until a Windows measurement establishes a target.
pub(super) fn plan_watch_ranges(regions: &[(usize, usize)], mut wanted: Vec<(usize, usize)>, target_calls: usize) -> Vec<(usize, usize)> {
    wanted.sort_unstable();
    let mut normalized = Vec::<(usize, usize)>::new();
    for (start, end) in wanted {
        if start >= end {
            continue;
        }
        match normalized.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => normalized.push((start, end)),
        }
    }
    let mut exact = Vec::<WatchSpan>::new();
    for (region, &(base, size)) in regions.iter().enumerate() {
        let Some(end) = base.checked_add(size).filter(|&end| end > base) else { continue };
        let first = normalized.partition_point(|&(_, b)| b <= base);
        for &(a, b) in normalized[first..].iter().take_while(|&&(a, _)| a < end) {
            let (start, stop) = (a.max(base), b.min(end));
            if start >= stop {
                continue;
            }
            match exact.last_mut() {
                Some(last) if last.region == region && start <= last.end => last.end = last.end.max(stop),
                _ => exact.push(WatchSpan { region, start, end: stop }),
            }
        }
    }
    if exact.len() > target_calls {
        let mut gaps: Vec<(usize, usize, usize)> = exact
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0].region == pair[1].region)
            .map(|(i, pair)| (pair[1].start - pair[0].end, pair[0].start, i))
            .collect();
        gaps.sort_unstable();
        let bridge_count = gaps.len().min(exact.len() - target_calls);
        let mut bridge = vec![false; exact.len().saturating_sub(1)];
        for &(_, _, i) in &gaps[..bridge_count] {
            bridge[i] = true;
        }
        let mut coalesced = Vec::<WatchSpan>::new();
        for (i, span) in exact.into_iter().enumerate() {
            match coalesced.last_mut() {
                Some(last) if bridge[i - 1] => last.end = span.end,
                _ => coalesced.push(span),
            }
        }
        exact = coalesced;
    }
    exact.sort_unstable_by_key(|s| (s.start, s.end));
    exact.into_iter().map(|s| (s.start, s.end - s.start)).collect()
}

/// The parts of `wanted` (start, end) inside `regions` (base, size), merged (gaps up to `gap`
/// too) and sorted, as (base, size) – each strictly within one region (a write-watch call covers
/// one OS allocation).
pub(super) fn watch_ranges_with_gap(
    regions: &[(usize, usize)],
    mut wanted: Vec<(usize, usize)>,
    gap: usize,
) -> Vec<(usize, usize)> {
    wanted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in wanted {
        if a >= b {
            continue;
        }
        match merged.last_mut() {
            Some(last) if a <= last.1.saturating_add(gap) => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    // each region against the merged ranges it meets (sorted and disjoint: a binary search, not
    // a pass over all of them – both lists run to thousands while a game streams)
    let mut out = Vec::new();
    for &(base, size) in regions {
        let Some(end) = base.checked_add(size).filter(|&end| end > base) else { continue };
        let first = merged.partition_point(|&(_, b)| b <= base);
        for &(a, b) in merged[first..].iter().take_while(|&&(a, _)| a < end) {
            let (lo, hi) = (a.max(base), b.min(end));
            if lo < hi {
                out.push((lo, hi - lo));
            }
        }
    }
    out.sort_unstable();
    out
}

/// The parts of `wanted` (start, end) inside `regions` (base, size), merged (gaps under
/// `WATCH_GAP` too) and sorted, as (base, size) – each within one region (a write-watch call
/// covers one allocation).
pub(super) fn watch_ranges(regions: &[(usize, usize)], wanted: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    watch_ranges_with_gap(regions, wanted, WATCH_GAP)
}

#[cfg(test)]
mod watch_gap_tests {
    use super::*;

    #[test]
    fn watch_ranges_with_gap_ignores_empty_and_overflow_spans_and_clips_to_regions() {
        let m = 1usize << 20;
        // Include an empty region and an overflowing region alongside two valid allocations.
        let regions = [
            (0x100 * m, 0),
            (usize::MAX - 0x1000, 0x4000),
            (100 * m, 64 * m),
            (164 * m, 64 * m),
        ];
        // Include empty/inverted wanted spans plus two spans 12 MiB apart inside region 1 and one
        // span just 2 MiB away inside region 2 (must NEVER cross the allocation boundary!).
        let wanted = vec![
            (110 * m, 110 * m),
            (120 * m, 115 * m),
            (100 * m, 102 * m),
            (114 * m, 116 * m),
            (162 * m, 164 * m),
            (166 * m, 168 * m),
        ];
        // With 8 MiB gap: 100..102 and 114..116 stay split (12 MiB > 8 MiB); 162..164 and 166..168
        // merge into 162..168 in `merged` and then clip cleanly at the 164M allocation boundary!
        let r8 = watch_ranges_with_gap(&regions, wanted.clone(), 8 * m);
        assert_eq!(r8, vec![(100 * m, 2 * m), (114 * m, 2 * m), (162 * m, 2 * m), (164 * m, 4 * m)]);

        // With 16 MiB gap: 100..102 and 114..116 merge inside region 1 while region boundary stays intact.
        let r16 = watch_ranges_with_gap(&regions, wanted, 16 * m);
        assert_eq!(r16, vec![(100 * m, 16 * m), (162 * m, 2 * m), (164 * m, 4 * m)]);
    }
}
