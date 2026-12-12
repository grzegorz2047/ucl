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

/// Default intra-allocation coalescing gap (MiB) when building the Windows `GetWriteWatch` call
/// list from `WATCH_GAP`-split watched ranges. Bridging adjacent ranges inside the SAME OS
/// `MEM_WRITE_WATCH` allocation (`Uma::watch_regions()` / `kernelx::graphics_reservations()`)
/// collapses hundreds of separate kernel transitions and multi-core TLB shootdown IPIs into a
/// handful of calls while still avoiding multi-GiB empty gaps between distant sparse regions.
/// Overridable via `UCL_WATCH_COALESCE_GAP_MB` (`0` disables extra coalescing beyond `WATCH_GAP`).
pub(super) const WINDOWS_WATCH_COALESCE_GAP_MB: usize = 256;

pub(super) fn watch_coalesce_gap_for(env: Option<&str>, under_wine: bool) -> usize {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) => v
            .parse::<usize>()
            .ok()
            .unwrap_or(if under_wine { 0 } else { WINDOWS_WATCH_COALESCE_GAP_MB })
            .saturating_mul(1 << 20),
        None => {
            if under_wine {
                0
            } else {
                WINDOWS_WATCH_COALESCE_GAP_MB << 20
            }
        }
    }
}

pub(super) fn watch_coalesce_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        watch_coalesce_gap_for(
            std::env::var("UCL_WATCH_COALESCE_GAP_MB").ok().as_deref(),
            crate::util::under_wine(),
        )
    })
}

/// Coalesce watched `ranges` (`(base, size)`) that lie inside the SAME OS `MEM_WRITE_WATCH`
/// allocation in `alloc_regions` (`(base, size)`) when separated by at most `max_gap` bytes.
///
/// Guarantees:
/// - Never crosses a distinct `VirtualAlloc` allocation boundary (each coalesced span stays
///   strictly inside one valid entry of `alloc_regions`).
/// - Strict superset of all non-empty input `ranges` (ZERO dropped ranges / ZERO missed writes).
/// - Unmatched ranges (not covered by `alloc_regions`) are preserved unmerged.
pub(super) fn coalesce_ranges_in_allocs(
    ranges: &[(usize, usize)],
    alloc_regions: &[(usize, usize)],
    max_gap: usize,
) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    if max_gap == 0 || alloc_regions.is_empty() {
        return ranges.iter().copied().filter(|&(_, s)| s > 0).collect();
    }
    let mut allocs: Vec<(usize, usize)> = alloc_regions
        .iter()
        .filter_map(|&(base, size)| base.checked_add(size).filter(|&end| end > base).map(|end| (base, end)))
        .collect();
    if allocs.is_empty() {
        return ranges.iter().copied().filter(|&(_, s)| s > 0).collect();
    }
    allocs.sort_unstable();
    let sorted_ranges: std::borrow::Cow<'_, [(usize, usize)]> =
        if ranges.windows(2).all(|w| w[0].0 <= w[1].0) {
            std::borrow::Cow::Borrowed(ranges)
        } else {
            let mut v = ranges.to_vec();
            v.sort_unstable();
            std::borrow::Cow::Owned(v)
        };
    let mut merged: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(sorted_ranges.len());
    for &(base, size) in sorted_ranges.iter() {
        if size == 0 {
            continue;
        }
        let Some(end) = base.checked_add(size).filter(|&e| e > base) else {
            continue;
        };
        let idx = allocs.partition_point(|&(_, a_end)| a_end <= base);
        let alloc = allocs
            .get(idx)
            .and_then(|&(a_base, a_end)| (a_base <= base && end <= a_end).then_some(idx));
        match merged.last_mut() {
            Some((last_base, last_size, last_alloc))
                if alloc.is_some()
                    && *last_alloc == alloc
                    && base >= *last_base
                    && base.saturating_sub(last_base.saturating_add(*last_size)) <= max_gap =>
            {
                *last_size = (*last_size).max(end - *last_base);
            }
            _ => merged.push((base, size, alloc)),
        }
    }
    merged.into_iter().map(|(base, size, _)| (base, size)).collect()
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

    #[test]
    fn watch_coalesce_gap_defaults_to_256m_on_windows_and_zero_under_wine() {
        assert_eq!(watch_coalesce_gap_for(None, false), WINDOWS_WATCH_COALESCE_GAP_MB << 20);
        assert_eq!(watch_coalesce_gap_for(None, true), 0);
        assert_eq!(watch_coalesce_gap_for(Some("0"), false), 0);
        assert_eq!(watch_coalesce_gap_for(Some("512"), false), 512 << 20);
        assert_eq!(watch_coalesce_gap_for(Some("128"), true), 128 << 20);
    }

    #[test]
    fn coalesce_ranges_in_allocs_merges_within_alloc_never_crosses_alloc_and_preserves_unmatched() {
        let m = 1usize << 20;
        // Two adjacent 1 GiB allocations (A = [1000M, 2024M), B = [2024M, 3048M)) plus invalid entries.
        let allocs = [
            (2024 * m, 1024 * m), // intentionally unsorted
            (1000 * m, 1024 * m),
            (500 * m, 0),
            (usize::MAX - 0x1000, 0x4000),
        ];
        // Ranges inside A separated by 12M, 200M, and 400M; range inside B 2M after A's end;
        // plus one range outside all known allocations (must be preserved unmerged!).
        let ranges = [
            (1000 * m, 2 * m),  // A0
            (1014 * m, 2 * m),  // A1 (12M gap from A0)
            (1216 * m, 4 * m),  // A2 (200M gap from A1)
            (1620 * m, 2 * m),  // A3 (400M gap from A2 -> splits at 256M, merges at usize::MAX)
            (2020 * m, 4 * m),  // A4 (398M gap from A3 -> splits at 256M)
            (2026 * m, 4 * m),  // B0 (2M past A4, distinct alloc B -> MUST NEVER merge with A4!)
            (4000 * m, 2 * m),  // unmatched -> MUST NEVER be dropped!
        ];

        // 256 MiB intra-alloc coalescing: A0..A2 collapse into 1 span; A3, A4 stay split; B0 never
        // bridges across alloc boundary; unmatched 4000M is preserved.
        let c256 = coalesce_ranges_in_allocs(&ranges, &allocs, 256 * m);
        assert_eq!(
            c256,
            vec![
                (1000 * m, 220 * m),
                (1620 * m, 2 * m),
                (2020 * m, 4 * m),
                (2026 * m, 4 * m),
                (4000 * m, 2 * m),
            ]
        );

        // Full per-allocation bounding span (`usize::MAX`): A0..A4 collapse to ONE span inside A,
        // B0 stays in B, unmatched 4000M stays separate.
        let cfull = coalesce_ranges_in_allocs(&ranges, &allocs, usize::MAX);
        assert_eq!(
            cfull,
            vec![
                (1000 * m, 1024 * m),
                (2026 * m, 4 * m),
                (4000 * m, 2 * m),
            ]
        );

        // Strict superset invariant: every original range is wholly covered by both coalesced plans.
        for plan in [&c256, &cfull] {
            for &(rb, rs) in &ranges {
                assert!(
                    plan.iter().any(|&(pb, ps)| pb <= rb && rb + rs <= pb + ps),
                    "range [{rb:#x}, {:#x}) missed by coalesced plan",
                    rb + rs
                );
            }
        }

        // Disabled gap (0) preserves original ranges verbatim.
        assert_eq!(coalesce_ranges_in_allocs(&ranges, &allocs, 0), ranges.to_vec());
    }
}
