//! Fresh CPU backing ranges for GPU view blocks. Only derived from the caller's
//! existing read-locked snapshot. No cached page addresses and no writer changes.
use super::{BTreeMap, Shown, PAGE, WATCH_BLOCK, WATCH_BLOCK_SHIFT};
use std::sync::OnceLock;

pub(super) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("UCL_WATCH_MIRROR_RUNS").as_deref() {
        Ok("1") => 1,
        Ok("verify") => 2,
        _ => 0,
    })
}

type Span = (usize, usize);

fn gather(shown: &BTreeMap<usize, Shown>, blocks: &[usize], fast: bool) -> Vec<usize> {
    let mut pages = Vec::new();
    let mut i = 0;
    while i < blocks.len() {
        // Preserve the original per-block shift and saturating high end even for
        // unsorted, repeated, or invalid block IDs. Fuse only touching ranges.
        let lo = blocks[i] << WATCH_BLOCK_SHIFT;
        let mut hi = lo.saturating_add(WATCH_BLOCK);
        i += 1;
        if fast {
            while i < blocks.len() && (blocks[i] << WATCH_BLOCK_SHIFT) == hi {
                hi = hi.saturating_add(WATCH_BLOCK);
                i += 1;
            }
        }
        for (_, e) in shown.range(lo..hi) {
            if e.at != 0 {
                pages.push(e.at);
            }
        }
    }
    pages
}

fn sorted(mut pages: Vec<usize>) -> Vec<Span> {
    pages.sort_unstable();
    pages.dedup();
    let mut ranges: Vec<Span> = Vec::new();
    for at in pages {
        let end = at.saturating_add(PAGE);
        match ranges.last_mut() {
            Some(last) if at <= last.1 => last.1 = last.1.max(end),
            _ => ranges.push((at, end)),
        }
    }
    ranges
}

// One bit per physical 64 KiB place. The extent limit is 64 GiB on x64.
// Also cap the temporary bytes to the input length in bytes. No retention.
const MAX_WORDS: usize = 16 * 1024;
const MIN_PAGES: usize = 1024;
fn masked(pages: &[usize]) -> Option<Vec<Span>> {
    if pages.len() < MIN_PAGES {
        return None;
    }
    let mut lo = usize::MAX;
    let mut hi = 0;
    let mut low_bits = 0;
    for &at in pages {
        lo = lo.min(at);
        hi = hi.max(at);
        low_bits |= at;
    }
    if low_bits & (PAGE - 1) != 0 || hi.checked_add(PAGE).is_none() {
        return None;
    }
    let count = (hi - lo) / (64 * PAGE) + 1;
    if count > MAX_WORDS || count > pages.len() {
        return None;
    }
    let mut bits = Vec::new();
    bits.try_reserve_exact(count).ok()?;
    bits.resize(count, 0u64);
    for &at in pages {
        let index = (at - lo) / PAGE;
        bits[index / 64] |= 1u64 << (index % 64);
    }
    let mut ranges: Vec<Span> = Vec::new();
    for (i, &word) in bits.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let from = rest.trailing_zeros() as usize;
            let to = from + (rest >> from).trailing_ones() as usize;
            // Each end is bounded by the largest set bit plus a page.
            let start = lo + (i * 64 + from) * PAGE;
            let end = lo + (i * 64 + to) * PAGE;
            match ranges.last_mut() {
                Some(last) if last.1 == start => last.1 = end,
                _ => ranges.push((start, end)),
            }
            rest = if to == 64 { 0 } else { rest & (u64::MAX << to) };
        }
    }
    Some(ranges)
}

// Return the chosen ranges, whether the bitmap applied and whether the shadow
// disagreed. In verify mode the authoritative path is always the original one.
pub(super) fn build(
    shown: &BTreeMap<usize, Shown>,
    blocks: &[usize],
    mode: u8,
) -> (Vec<Span>, bool, bool) {
    let pages = gather(shown, blocks, mode != 0);
    if mode == 0 {
        return (sorted(pages), false, false);
    }
    let fast = masked(&pages);
    let used = fast.is_some();
    let value = fast.unwrap_or_else(|| sorted(pages));
    if mode == 2 {
        let reference = sorted(gather(shown, blocks, false));
        let differs = value != reference;
        return (reference, used, differs);
    }
    (value, used, false)
}

pub(super) fn note_verify(used: bool, differs: bool) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: AtomicU64 = AtomicU64::new(0);
    static FAST: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Relaxed) + 1;
    let m = FAST.fetch_add(u64::from(used), Relaxed) + u64::from(used);
    let b = BAD.fetch_add(u64::from(differs), Relaxed) + u64::from(differs);
    if differs || n.is_power_of_two() || n % 256 == 0 {
        crate::xlog_info!("watch ranges shadow: fresh={n} masked={m} mismatch={b}");
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;
    use std::hint::black_box;

    fn entry(at: usize) -> Shown {
        Shown {
            at,
            page: 1,
            tile: true,
            call: 0,
            seq: 0,
        }
    }

    fn legacy(shown: &BTreeMap<usize, Shown>, blocks: &[usize]) -> Vec<Span> {
        let mut pages = Vec::new();
        for &gb in blocks {
            let Some(lo) = gb.checked_shl(WATCH_BLOCK_SHIFT as u32) else {
                continue;
            };
            let hi = lo.saturating_add(WATCH_BLOCK);
            for (_, e) in shown.range(lo..hi) {
                if e.at != 0 {
                    pages.push(e.at);
                }
            }
        }
        sorted(pages)
    }

    #[test]
    fn watch_runs_disjoint_holes_cross_word_and_fallback() {
        let mut pages = vec![PAGE; MIN_PAGES];
        assert_eq!(masked(&pages), Some(vec![(PAGE, 2 * PAGE)]));
        for n in 2..=141 {
            if n != 65 && n != 81 {
                pages.push(n * PAGE);
            }
        }
        pages.reverse();
        assert_eq!(
            masked(&pages),
            Some(vec![
                (PAGE, 65 * PAGE),
                (66 * PAGE, 81 * PAGE),
                (82 * PAGE, 142 * PAGE)
            ])
        );
        assert_eq!(masked(&pages[..100]), None);
        for bad in [
            PAGE + 1,
            usize::MAX & !(PAGE - 1),
            (64 * MAX_WORDS + 1) * PAGE,
        ] {
            pages.push(bad);
            assert!(masked(&pages).is_none());
            pages.pop();
        }
        let mut full = vec![PAGE; MAX_WORDS];
        full[2] = 64 * MAX_WORDS * PAGE;
        assert_eq!(masked(&full), Some(sorted(full.clone())));
        full[2] += PAGE;
        assert!(masked(&full).is_none());
    }

    #[test]
    fn watch_runs_permutations_aliases_and_remap_snapshots() {
        let mut shown = BTreeMap::new();
        for i in 0..8192 {
            let at = if i % 17 == 0 {
                0
            } else {
                (1 + ((i * 4567) % 5039)) * PAGE
            };
            shown.insert(i * PAGE, entry(at));
        }
        let mut blocks: Vec<usize> = (0..256).filter(|b| b % 9 != 4).collect();
        for round in 0..12 {
            let expected = legacy(&shown, &blocks);
            for mode in 0..=2 {
                let (got, used, diff) = build(&shown, &blocks, mode);
                assert_eq!(got, expected);
                assert_eq!(used, mode != 0);
                assert!(!diff);
            }
            blocks.rotate_left(13);
            if round % 2 == 0 {
                blocks.reverse();
            }
            blocks.push(blocks[0]);
            for i in 0..10 {
                shown.remove(&((round * 89 + i) * PAGE));
                shown.insert((round * 101 + i) * PAGE, entry((i + 1) * PAGE));
            }
        }
        shown.insert(usize::MAX - 1, entry(usize::MAX - 3));
        shown.insert(usize::MAX, entry(PAGE));
        shown.insert(0, entry(123));
        blocks.extend([usize::MAX, 0, 1, 1, 2, usize::MAX >> WATCH_BLOCK_SHIFT]);
        let expected = legacy(&shown, &blocks);
        let (got, used, diff) = build(&shown, &blocks, 2);
        assert_eq!(got, expected);
        assert_eq!(build(&shown, &blocks, 1).0, expected);
        assert!(!diff && !used);
        assert!(build(&shown, &[], 1).0.is_empty());
    }

    const N: usize = 24736;
    fn fixture(shape: usize) -> (BTreeMap<usize, Shown>, Vec<usize>) {
        let mut shown = BTreeMap::new();
        let mut blocks = Vec::new();
        for i in 0..N {
            let b = i / 32;
            let block = if shape == 1 { b * 2 } else { b };
            if i % 32 == 0 {
                blocks.push(block);
            }
            let page = match shape {
                0 => i * 7919 % N,
                1 => (i * 7919 % N) * 2,
                2 => i,
                3 => i * 7919 % N + if i % 2 == 1 { 64 * MAX_WORDS } else { 0 },
                _ => unreachable!(),
            };
            shown.insert(
                block * WATCH_BLOCK + (i % 32) * PAGE,
                entry((page + 1) * PAGE),
            );
        }
        (shown, blocks)
    }

    #[test]
    #[ignore = "CPU-only synthetic snapshot timings, use isolated release host"]
    fn watch_runs_abba() {
        assert_eq!(std::env::var("UCL_TEST_WATCH_RUNS").as_deref(), Ok("1"));
        for shape in 0..4 {
            let (mut shown, blocks) = fixture(shape);
            for repeat in 0..=5 {
                // A new complete snapshot each repetition. Both modes see the
                // same remap and the same fresh tree, without touching globals.
                shown.insert(0, entry((N + repeat + 1) * PAGE));
                let reference = legacy(&shown, &blocks);
                for (slot, mode) in [0, 1, 1, 0].into_iter().enumerate() {
                    let mut ns = 0u128;
                    let mut masks = 0;
                    for _ in 0..8 {
                        let time = std::time::Instant::now();
                        let (out, used, bad) =
                            black_box(build(black_box(&shown), black_box(&blocks), mode));
                        ns += time.elapsed().as_nanos();
                        assert!(!bad);
                        assert_eq!(used, mode == 1 && shape != 3);
                        assert_eq!(out, reference);
                        masks += usize::from(used);
                    }
                    if repeat != 0 {
                        println!("watch-runs-abba shape={shape} repeat={repeat} slot={slot} mode={mode} rounds=8 masks={masks} ns={ns} parity=true");
                    }
                }
            }
        }
    }
}
