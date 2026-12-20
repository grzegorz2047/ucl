//! Optional timings for split write-watch scans. Only inspect the returned
//! addresses after the existing calls. No additional queries, resets or copies.
use super::{c_void, for_each_coalesced_page_run};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_WATCH_RESET_TRACE").as_deref() == Ok("1"))
}

#[derive(Default)]
struct Shape {
    runs: u64,
    groups: u64,
    grouped_runs: u64,
    gap_pages: u64,
}

impl Shape {
    fn close(&mut self, runs: u64, gaps: usize) {
        if runs >= 3 {
            self.groups += 1;
            self.grouped_runs += runs;
            self.gap_pages += (gaps / 4096) as u64;
        }
    }
}

// Count disjoint clusters within ONE returned prefix. The gaps were not
// reported dirty. They must never be passed blindly to ResetWriteWatch.
fn shape(pages: &[*mut c_void], page: usize) -> Shape {
    let mut out = Shape::default();
    let eligible = page == 4096
        && pages.iter().all(|&p| p as usize % 4096 == 0)
        && pages.windows(2).all(|p| (p[0] as usize) < p[1] as usize);
    let (mut begin, mut end, mut count, mut gaps) = (0, 0, 0, 0);
    for_each_coalesced_page_run(pages, page.max(4096), |at, bytes| {
        out.runs += 1;
        if !eligible {
            return;
        }
        let stop = at.saturating_add(bytes);
        if count == 0 || at - end > 16 * 4096 || stop - begin > 64 * 4096 {
            out.close(count, gaps);
            begin = at;
            count = 0;
            gaps = 0;
        } else {
            gaps += at - end;
        }
        end = stop;
        count += 1;
    });
    out.close(count, gaps);
    out
}

#[derive(Default)]
struct Window {
    start: Option<Instant>,
    first: u64,
    queries: u64,
    query_ns: u64,
    query_max_ns: u64,
    query_failed: u64,
    empty: u64,
    empty_ns: u64,
    bytes: u64,
    pages: u64,
    reset_ns: u64,
    reset_max_ns: u64,
    reset_failed: u64,
    shape: Shape,
}

impl Window {
    fn push(&mut self, now: Instant, frame: u64, sample: Sample) -> Option<Self> {
        if self.queries == 0 {
            self.first = frame;
            self.start = Some(now);
        }
        let q = sample.get.as_nanos() as u64;
        let r = sample.total.saturating_sub(sample.get).as_nanos() as u64;
        self.queries += 1;
        self.bytes += sample.bytes as u64;
        self.query_ns += q;
        self.query_max_ns = self.query_max_ns.max(q);
        if sample.failed {
            self.query_failed += 1;
        } else if sample.pages == 0 {
            self.empty += 1;
            self.empty_ns += q;
        } else {
            self.pages += sample.pages as u64;
            self.reset_ns += r;
            self.reset_max_ns = self.reset_max_ns.max(r);
            self.reset_failed += sample.reset_failed;
            self.shape.runs += sample.shape.runs;
            self.shape.groups += sample.shape.groups;
            self.shape.grouped_runs += sample.shape.grouped_runs;
            self.shape.gap_pages += sample.shape.gap_pages;
        }
        (now.saturating_duration_since(self.start.unwrap()) >= Duration::from_secs(2))
            .then(|| std::mem::take(self))
    }
}

#[derive(Default)]
struct Sample {
    bytes: usize,
    pages: usize,
    get: Duration,
    total: Duration,
    failed: bool,
    reset_failed: u64,
    shape: Shape,
}

pub(super) fn record(
    bytes: usize, pages: &[*mut c_void], page: u32, failed: bool,
    reset_failed: u64, get: Duration, total: Duration,
) {
    static TOTALS: OnceLock<Mutex<Window>> = OnceLock::new();
    let sample = Sample {
        bytes, pages: pages.len(), get, total, failed, reset_failed,
        shape: shape(pages, page as usize),
    };
    let frame = super::super::super::present::activity().0;
    let now = Instant::now();
    let row = TOTALS
        .get_or_init(|| Mutex::new(Window::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(now, frame, sample);
    if let Some(w) = row {
        crate::xlog_info!(
            "watch reset trace: frames={}..{} elapsed_ms={} queries={} requested_bytes={} query_ns={} query_max_ns={} query_failed={} empty={} empty_ns={} pages={} reset_runs={} reset_ns={} reset_batch_max_ns={} reset_failed={} clusters={} clustered_runs={} gap_pages={}",
            w.first, frame, now.saturating_duration_since(w.start.unwrap()).as_millis(),
            w.queries, w.bytes, w.query_ns, w.query_max_ns, w.query_failed, w.empty, w.empty_ns,
            w.pages, w.shape.runs, w.reset_ns, w.reset_max_ns, w.reset_failed,
            w.shape.groups, w.shape.grouped_runs, w.shape.gap_pages
        );
    }
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests {
    use super::*;
    fn pages(indices: &[usize]) -> Vec<*mut c_void> {
        indices.iter().map(|&i| (4096 * i) as *mut c_void).collect()
    }

    #[test]
    fn reset_trace_counts_clusters_without_crossing_query_boundaries() {
        let p = pages(&[1, 2, 4, 21, 22, 40, 42, 44, 46, 64, 65]);
        let g = shape(&p, 4096);
        assert_eq!((g.runs, g.groups, g.grouped_runs, g.gap_pages), (8, 2, 7, 20));
        assert_eq!(shape(&p[..3], 4096).groups, 0);
        assert_eq!(shape(&p[3..5], 4096).groups, 0);
        assert_eq!(shape(&pages(&[1, 3, 5, 7, 9]), 16384).groups, 0);
        assert_eq!(shape(&pages(&[1, 3, 5, 3]), 4096).groups, 0);
        assert_eq!(shape(&pages(&[1, 3, 3, 5]), 4096).groups, 0);
    }

    #[test]
    fn reset_trace_never_splits_long_contiguous_runs() {
        let mut p = pages(&[1, 3]);
        p.extend(pages(&(5..70).collect::<Vec<_>>()));
        let g = shape(&p, 4096);
        assert_eq!((g.runs, g.groups, g.grouped_runs), (3, 0, 0));
        let g = shape(&pages(&[1, 18, 35, 52, 64, 66]), 4096);
        assert_eq!((g.runs, g.groups, g.grouped_runs, g.gap_pages), (6, 1, 5, 59));
    }

    #[test]
    fn reset_trace_separates_failed_empty_and_nonempty_calls() {
        let mut w = Window::default();
        let now = Instant::now();
        let sample = || Sample {
            bytes: 4096, get: Duration::from_nanos(10), total: Duration::from_nanos(35),
            ..Sample::default()
        };
        assert!(w.push(now, 71, Sample { failed: true, ..sample() }).is_none());
        assert!(w.push(now, 71, sample()).is_none());
        let dirty = Sample {
            pages: 3, reset_failed: 1, shape: shape(&pages(&[1, 3, 5]), 4096), ..sample()
        };
        let row = w.push(now + Duration::from_secs(2), 80, dirty).unwrap();
        assert_eq!((row.queries, row.query_failed, row.empty, row.pages), (3, 1, 1, 3));
        assert_eq!((row.query_ns, row.empty_ns, row.reset_ns, row.reset_failed), (30, 10, 25, 1));
        assert_eq!((row.first, row.shape.runs, row.shape.groups), (71, 3, 1));
        assert_eq!((w.queries, w.pages, w.shape.runs, w.reset_failed), (0, 0, 0, 0));
    }
}
