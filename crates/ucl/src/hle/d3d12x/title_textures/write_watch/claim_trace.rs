//! Opt-in R4 Step 0 telemetry (`UCL_WATCH_CLAIM_TRACE=1`): classifies dirty pages and coalesced
//! split-reset runs against the exact consumer claim set (non-paged CPU textures, sparse mapped
//! CPU ranges, mirror CPU-backing spans, and BVH watched tile spans) at both 4 KiB guest and
//! 16 KiB PS5 host-page rounding. Strictly read-only: zero behavior change to scanning, resets,
//! or uploads.
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const HOST_PAGE_ALIGN: usize = 16 * 1024;

pub(in super::super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_WATCH_CLAIM_TRACE").as_deref() == Ok("1"))
}

fn merge_spans(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    spans.retain(|&(a, b)| a < b);
    if spans.len() <= 1 {
        return spans;
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged
}

fn round_out_spans(spans: &[(usize, usize)], align: usize) -> Vec<(usize, usize)> {
    if spans.is_empty() || align == 0 || !align.is_power_of_two() {
        return merge_spans(spans.to_vec());
    }
    let mask = align - 1;
    let rounded: Vec<(usize, usize)> = spans
        .iter()
        .filter_map(|&(a, b)| {
            if a >= b {
                return None;
            }
            let lo = a & !mask;
            let hi = b.saturating_add(mask) & !mask;
            let hi = if hi < b { usize::MAX } else { hi };
            (lo < hi).then_some((lo, hi))
        })
        .collect();
    merge_spans(rounded)
}

fn span_bytes(spans: &[(usize, usize)]) -> u64 {
    spans
        .iter()
        .fold(0u64, |acc, &(a, b)| acc.saturating_add(b.saturating_sub(a) as u64))
}

/// Count sorted dirty pages `[p, p + page_bytes)` overlapping any interval in sorted disjoint `spans`.
fn count_pages_in_spans(dirty: &[usize], page_bytes: usize, spans: &[(usize, usize)]) -> u64 {
    if dirty.is_empty() || spans.is_empty() || page_bytes == 0 {
        return 0;
    }
    let mut count = 0u64;
    let mut di = 0usize;
    let mut si = 0usize;
    while di < dirty.len() && si < spans.len() {
        let p = dirty[di];
        let p_end = p.saturating_add(page_bytes);
        let (s_start, s_end) = spans[si];
        if p_end <= s_start {
            di += 1;
        } else if s_end <= p {
            si += 1;
        } else {
            count += 1;
            di += 1;
        }
    }
    count
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct RunClaimStats {
    total_runs: u64,
    claimed_subruns: u64,
    fully_unclaimed_runs: u64,
    claimed_bytes: u64,
    unclaimed_bytes: u64,
}

/// Coalesce sorted `dirty` pages into contiguous `[r_start, r_end)` reset runs and intersect each
/// run with sorted disjoint `claims`. Guarantees `claimed_bytes + unclaimed_bytes == total_dirty_bytes`.
fn classify_reset_runs(dirty: &[usize], page_bytes: usize, claims: &[(usize, usize)]) -> RunClaimStats {
    let mut out = RunClaimStats::default();
    if dirty.is_empty() || page_bytes == 0 {
        return out;
    }
    let mut si = 0usize;
    let mut visit_run = |r_start: usize, r_end: usize| {
        if r_start >= r_end {
            return;
        }
        let run_len = (r_end - r_start) as u64;
        out.total_runs += 1;
        while si < claims.len() && claims[si].1 <= r_start {
            si += 1;
        }
        let mut idx = si;
        let mut claimed = 0u64;
        let mut subruns = 0u64;
        while idx < claims.len() && claims[idx].0 < r_end {
            let lo = r_start.max(claims[idx].0);
            let hi = r_end.min(claims[idx].1);
            if lo < hi {
                claimed = claimed.saturating_add((hi - lo) as u64);
                subruns += 1;
            }
            if claims[idx].1 <= r_end {
                idx += 1;
            } else {
                break;
            }
        }
        si = idx;
        if subruns == 0 {
            out.fully_unclaimed_runs += 1;
        } else {
            out.claimed_subruns = out.claimed_subruns.saturating_add(subruns);
        }
        out.claimed_bytes = out.claimed_bytes.saturating_add(claimed);
        out.unclaimed_bytes = out.unclaimed_bytes.saturating_add(run_len.saturating_sub(claimed));
    };

    let mut cur_start = dirty[0];
    let mut cur_end = dirty[0].saturating_add(page_bytes);
    for &p in &dirty[1..] {
        let p_end = p.saturating_add(page_bytes);
        if p <= cur_end {
            cur_end = cur_end.max(p_end);
        } else {
            visit_run(cur_start, cur_end);
            cur_start = p;
            cur_end = p_end;
        }
    }
    visit_run(cur_start, cur_end);
    out
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct WindowCounts {
    coherent: u64,
    sparse: u64,
    fallback: u64,
}

fn classify_windows(
    dirty: &[usize],
    coherent_wins: &[(usize, usize)],
    sparse_wins: &[(usize, usize)],
) -> WindowCounts {
    let mut out = WindowCounts::default();
    for &p in dirty {
        if coherent_wins.iter().any(|&(base, size)| p >= base && p < base.saturating_add(size)) {
            out.coherent += 1;
        } else if sparse_wins.iter().any(|&(base, size)| p >= base && p < base.saturating_add(size)) {
            out.sparse += 1;
        } else {
            out.fallback += 1;
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClaimKey {
    exact_tex_gen: u64,
    sparse_gen: u64,
    mirror_gen: u64,
    bvh_gen: u64,
}

struct ClaimSnapshot {
    tex: Vec<(usize, usize)>,
    sparse: Vec<(usize, usize)>,
    mirror: Vec<(usize, usize)>,
    bvh: Vec<(usize, usize)>,
    union_4k: Vec<(usize, usize)>,
    union_16k: Vec<(usize, usize)>,
    claim_bytes_16k: u64,
}

fn claim_snapshot() -> Arc<ClaimSnapshot> {
    static CLAIM_CACHE: OnceLock<Mutex<Option<(ClaimKey, Arc<ClaimSnapshot>)>>> = OnceLock::new();
    let key = ClaimKey {
        exact_tex_gen: super::super::EXACT_TEX_GEN.load(Ordering::Acquire),
        sparse_gen: super::super::super::sparse::mapped_gen(),
        mirror_gen: crate::hle::kernelx::mirrors::shown_gen(),
        bvh_gen: super::super::super::bvh_tile_demand::watched_gen(),
    };
    let cache = CLAIM_CACHE.get_or_init(|| Mutex::new(None));
    if let Some(hit) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|(k, _)| *k == key)
        .map(|(_, s)| Arc::clone(s))
    {
        return hit;
    }

    let (tex, mirror_gpu_blocks) = {
        let t = super::super::TEXTURES.lock().unwrap();
        (t.exact_cpu_spans(), t.mirror_gpu_blocks())
    };
    let mirror = merge_spans(
        crate::hle::kernelx::mirrors::shown_ranges_for_gpu_blocks(&mirror_gpu_blocks).0,
    );
    let sparse = merge_spans(super::super::super::sparse::mapped_ranges());
    let bvh = super::super::super::bvh_tile_demand::watched_ranges();

    let mut all = Vec::with_capacity(tex.len() + sparse.len() + mirror.len() + bvh.len());
    all.extend_from_slice(&tex);
    all.extend_from_slice(&sparse);
    all.extend_from_slice(&mirror);
    all.extend_from_slice(&bvh);
    let union_4k = merge_spans(all);
    let union_16k = round_out_spans(&union_4k, HOST_PAGE_ALIGN);
    let claim_bytes_16k = span_bytes(&union_16k);
    let snap = Arc::new(ClaimSnapshot {
        tex,
        sparse,
        mirror,
        bvh,
        union_4k,
        union_16k,
        claim_bytes_16k,
    });
    *cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, Arc::clone(&snap)));
    snap
}

#[derive(Default)]
struct Sample {
    dirty_pages: u64,
    claimed_4k: u64,
    claimed_16k: u64,
    src_tex_4k: u64,
    src_sparse_4k: u64,
    src_mirror_4k: u64,
    src_bvh_4k: u64,
    wins: WindowCounts,
    runs: RunClaimStats,
    claim_spans_16k: u64,
    claim_bytes_16k: u64,
}

#[derive(Default)]
struct Window {
    start: Option<Instant>,
    first: u64,
    looks: u64,
    dirty_pages: u64,
    claimed_4k: u64,
    claimed_16k: u64,
    src_tex_4k: u64,
    src_sparse_4k: u64,
    src_mirror_4k: u64,
    src_bvh_4k: u64,
    wins: WindowCounts,
    runs: RunClaimStats,
    last_claim_spans_16k: u64,
    last_claim_bytes_16k: u64,
}

impl Window {
    fn push(&mut self, now: Instant, frame: u64, sample: Sample) -> Option<Self> {
        if self.looks == 0 {
            self.first = frame;
            self.start = Some(now);
        }
        self.looks += 1;
        self.dirty_pages = self.dirty_pages.saturating_add(sample.dirty_pages);
        self.claimed_4k = self.claimed_4k.saturating_add(sample.claimed_4k);
        self.claimed_16k = self.claimed_16k.saturating_add(sample.claimed_16k);
        self.src_tex_4k = self.src_tex_4k.saturating_add(sample.src_tex_4k);
        self.src_sparse_4k = self.src_sparse_4k.saturating_add(sample.src_sparse_4k);
        self.src_mirror_4k = self.src_mirror_4k.saturating_add(sample.src_mirror_4k);
        self.src_bvh_4k = self.src_bvh_4k.saturating_add(sample.src_bvh_4k);
        self.wins.coherent = self.wins.coherent.saturating_add(sample.wins.coherent);
        self.wins.sparse = self.wins.sparse.saturating_add(sample.wins.sparse);
        self.wins.fallback = self.wins.fallback.saturating_add(sample.wins.fallback);
        self.runs.total_runs = self.runs.total_runs.saturating_add(sample.runs.total_runs);
        self.runs.claimed_subruns = self.runs.claimed_subruns.saturating_add(sample.runs.claimed_subruns);
        self.runs.fully_unclaimed_runs = self.runs.fully_unclaimed_runs.saturating_add(sample.runs.fully_unclaimed_runs);
        self.runs.claimed_bytes = self.runs.claimed_bytes.saturating_add(sample.runs.claimed_bytes);
        self.runs.unclaimed_bytes = self.runs.unclaimed_bytes.saturating_add(sample.runs.unclaimed_bytes);
        self.last_claim_spans_16k = sample.claim_spans_16k;
        self.last_claim_bytes_16k = sample.claim_bytes_16k;
        (now.saturating_duration_since(self.start.unwrap()) >= Duration::from_secs(2))
            .then(|| std::mem::take(self))
    }
}

pub(in super::super) fn record(
    u: &crate::gpu::uma::Uma,
    dirty: &[usize],
    page_bytes: usize,
    frame: u64,
) {
    static TOTALS: OnceLock<Mutex<Window>> = OnceLock::new();
    let page_bytes = page_bytes.max(0x1000);
    let snap = claim_snapshot();

    let mut coherent_wins = Vec::new();
    let mut sparse_wins = Vec::new();
    for k in 0..u.shader_windows() {
        if u.is_committed_window(k) {
            coherent_wins.push(u.window(k));
        } else if u.is_sparse_window(k) {
            sparse_wins.push(u.window(k));
        }
    }

    let sample = Sample {
        dirty_pages: dirty.len() as u64,
        claimed_4k: count_pages_in_spans(dirty, page_bytes, &snap.union_4k),
        claimed_16k: count_pages_in_spans(dirty, page_bytes, &snap.union_16k),
        src_tex_4k: count_pages_in_spans(dirty, page_bytes, &snap.tex),
        src_sparse_4k: count_pages_in_spans(dirty, page_bytes, &snap.sparse),
        src_mirror_4k: count_pages_in_spans(dirty, page_bytes, &snap.mirror),
        src_bvh_4k: count_pages_in_spans(dirty, page_bytes, &snap.bvh),
        wins: classify_windows(dirty, &coherent_wins, &sparse_wins),
        runs: classify_reset_runs(dirty, page_bytes, &snap.union_16k),
        claim_spans_16k: snap.union_16k.len() as u64,
        claim_bytes_16k: snap.claim_bytes_16k,
    };

    let now = Instant::now();
    let row = TOTALS
        .get_or_init(|| Mutex::new(Window::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(now, frame, sample);
    if let Some(w) = row {
        let unclaimed_4k = w.dirty_pages.saturating_sub(w.claimed_4k);
        let unclaimed_16k = w.dirty_pages.saturating_sub(w.claimed_16k);
        crate::xlog_info!(
            "watch claim trace: frames={}..{} elapsed_ms={} looks={} dirty_pages={} claimed_4k={} unclaimed_4k={} claimed_16k={} unclaimed_16k={} src_4k(tex={} sparse={} mirror={} bvh={}) win(coherent={} sparse={} fallback={}) runs={} claimed_subruns_16k={} fully_unclaimed_runs_16k={} claimed_bytes_16k={} unclaimed_bytes_16k={} claim_spans_16k={} claim_bytes_16k={}",
            w.first,
            frame,
            now.saturating_duration_since(w.start.unwrap()).as_millis(),
            w.looks,
            w.dirty_pages,
            w.claimed_4k,
            unclaimed_4k,
            w.claimed_16k,
            unclaimed_16k,
            w.src_tex_4k,
            w.src_sparse_4k,
            w.src_mirror_4k,
            w.src_bvh_4k,
            w.wins.coherent,
            w.wins.sparse,
            w.wins.fallback,
            w.runs.total_runs,
            w.runs.claimed_subruns,
            w.runs.fully_unclaimed_runs,
            w.runs.claimed_bytes,
            w.runs.unclaimed_bytes,
            w.last_claim_spans_16k,
            w.last_claim_bytes_16k,
        );
    }
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests {
    use super::*;

    #[test]
    fn round_out_spans_aligns_to_16k_and_merges_adjacent() {
        let input = [(0x1000, 0x2000), (0x5000, 0x6000), (0x10000, 0x11000)];
        assert_eq!(round_out_spans(&input, HOST_PAGE_ALIGN), vec![(0x0, 0x8000), (0x10000, 0x14000)]);
        // Adjacent 4K spans inside the same 16K host page collapse into one.
        let same_hp = [(0x11000, 0x12000), (0x13000, 0x14000)];
        assert_eq!(round_out_spans(&same_hp, HOST_PAGE_ALIGN), vec![(0x10000, 0x14000)]);
    }

    #[test]
    fn count_pages_and_classify_reset_runs_cover_gap_full_partial_and_split() {
        const P: usize = 0x1000;
        // Dirty runs:
        //   [0x0000, 0x2000) -> completely unclaimed (8 KiB)
        //   [0x4000, 0x8000) -> split by claim hole: claimed [0x4000, 0x5000) + [0x7000, 0x8000)
        //   [0xA000, 0xC000) -> partial trim: claimed [0xA000, 0xB000)
        //   [0xF000, 0x11000) -> fully claimed (8 KiB)
        let dirty = [
            0x0000, 0x1000,
            0x4000, 0x5000, 0x6000, 0x7000,
            0xA000, 0xB000,
            0xF000, 0x10000,
        ];
        let claims = [
            (0x4000, 0x5000),
            (0x7000, 0x8000),
            (0x9000, 0xB000),
            (0xE000, 0x12000),
        ];
        assert_eq!(count_pages_in_spans(&dirty, P, &claims), 5);
        let stats = classify_reset_runs(&dirty, P, &claims);
        assert_eq!(
            stats,
            RunClaimStats {
                total_runs: 4,
                claimed_subruns: 4,
                fully_unclaimed_runs: 1,
                claimed_bytes: 5 * P as u64,
                unclaimed_bytes: 5 * P as u64,
            }
        );
        assert_eq!(stats.claimed_bytes + stats.unclaimed_bytes, (dirty.len() * P) as u64);
    }

    #[test]
    fn classify_windows_partitions_coherent_sparse_and_fallback() {
        let coherent = [(0x10000, 0x10000)];
        let sparse = [(0x30000, 0x10000)];
        let dirty = [0x11000, 0x12000, 0x31000, 0x50000];
        assert_eq!(
            classify_windows(&dirty, &coherent, &sparse),
            WindowCounts { coherent: 2, sparse: 1, fallback: 1 }
        );
    }

    #[test]
    fn window_aggregates_and_emits_after_two_seconds() {
        let mut w = Window::default();
        let now = Instant::now();
        let s1 = Sample {
            dirty_pages: 10,
            claimed_4k: 3,
            claimed_16k: 4,
            src_tex_4k: 2,
            src_sparse_4k: 1,
            wins: WindowCounts { coherent: 6, sparse: 3, fallback: 1 },
            runs: RunClaimStats {
                total_runs: 3,
                claimed_subruns: 2,
                fully_unclaimed_runs: 1,
                claimed_bytes: 4 * 4096,
                unclaimed_bytes: 6 * 4096,
            },
            claim_spans_16k: 2,
            claim_bytes_16k: 32768,
            ..Sample::default()
        };
        assert!(w.push(now, 10, s1).is_none());
        let s2 = Sample {
            dirty_pages: 5,
            claimed_4k: 2,
            claimed_16k: 2,
            src_mirror_4k: 1,
            src_bvh_4k: 1,
            wins: WindowCounts { coherent: 2, sparse: 2, fallback: 1 },
            runs: RunClaimStats {
                total_runs: 2,
                claimed_subruns: 1,
                fully_unclaimed_runs: 1,
                claimed_bytes: 2 * 4096,
                unclaimed_bytes: 3 * 4096,
            },
            claim_spans_16k: 3,
            claim_bytes_16k: 49152,
            ..Sample::default()
        };
        let row = w.push(now + Duration::from_secs(2), 20, s2).unwrap();
        assert_eq!((row.first, row.looks, row.dirty_pages), (10, 2, 15));
        assert_eq!((row.claimed_4k, row.claimed_16k), (5, 6));
        assert_eq!((row.src_tex_4k, row.src_sparse_4k, row.src_mirror_4k, row.src_bvh_4k), (2, 1, 1, 1));
        assert_eq!(row.wins, WindowCounts { coherent: 8, sparse: 5, fallback: 2 });
        assert_eq!(row.runs.total_runs, 5);
        assert_eq!(row.runs.fully_unclaimed_runs, 2);
        assert_eq!((row.last_claim_spans_16k, row.last_claim_bytes_16k), (3, 49152));
        assert_eq!((w.looks, w.dirty_pages), (0, 0));
    }
}
