//! UCL_DS_DEST_TRACE=1 checks sequential virtual destinations resolved before I/O.
//! The two checkpoints share the same starting cursor. Their totals overlap. A clean
//! sample cannot exclude an in-progress remap or a transient GPU view change.
//! Never inspect payload bytes, log addresses or hold a lock across I/O or the copy.

use super::{cpu_range, Request};
use crate::hle::kernelx::memory_changes;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_DS_DEST_TRACE").is_ok_and(|v| v.trim() == "1"))
}

pub(super) struct Probe {
    cursor: u64,
    request_va: usize,
    len: usize,
}

impl Probe {
    pub(super) fn begin(r: &Request) -> Option<Self> {
        (enabled() && r.destination_size != 0 && !r.dest_physical_pages()).then(|| Self {
            cursor: memory_changes::now(),
            request_va: r.destination as usize,
            len: r.destination_size as usize,
        })
    }

    fn observe(&self, dest: usize, totals: &Totals, phase: &str) {
        let latest = cpu_range(self.request_va, self.len);
        // Follow changes to the original CPU destination even if a GPU view moved.
        let overlap = dest.checked_add(self.len)
            .and_then(|end| memory_changes::after(self.cursor, dest, end))
            .map(|ranges| !ranges.is_empty());
        if let Some(kind) = totals.record(dest, latest, overlap) {
            // First occurrence and powers of two survive even a short run ending
            // between activity samples. Do not log request identifiers or contents.
            crate::xlog_warn!("DirectStorage: destination check {phase} {kind}");
        }
    }

    pub(super) fn before_copy(&self, dest: usize) {
        self.observe(dest, &BEFORE, "before");
    }

    pub(super) fn after_copy(&self, dest: usize, copied: bool) {
        if !copied {
            FAILED_COPY.fetch_add(1, Relaxed);
        }
        self.observe(dest, &AFTER, "after");
    }
}

struct Totals {
    checked: AtomicU64,
    moved: AtomicU64,
    unresolved: AtomicU64,
    overlap: AtomicU64,
    unknown: AtomicU64,
}

impl Totals {
    const fn new() -> Self {
        Self {
            checked: AtomicU64::new(0),
            moved: AtomicU64::new(0),
            unresolved: AtomicU64::new(0),
            overlap: AtomicU64::new(0),
            unknown: AtomicU64::new(0),
        }
    }

    // Route and history are independent. None in either is never counted as stable.
    fn record(&self, dest: usize, latest: Option<usize>, overlap: Option<bool>) -> Option<&'static str> {
        let bump = |c: &AtomicU64| c.fetch_add(1, Relaxed).wrapping_add(1).is_power_of_two();
        self.checked.fetch_add(1, Relaxed);
        let route = match latest {
            None if bump(&self.unresolved) => Some("unresolved"),
            Some(p) if p != dest && bump(&self.moved) => Some("moved"),
            _ => None,
        };
        let history = match overlap {
            None if bump(&self.unknown) => Some("history_unknown"),
            Some(true) if bump(&self.overlap) => Some("overlap"),
            _ => None,
        };
        route.or(history)
    }

    fn line(&self) -> String {
        format!("checked={} moved={} unresolved={} overlap={} unknown={}",
            self.checked.load(Relaxed), self.moved.load(Relaxed), self.unresolved.load(Relaxed),
            self.overlap.load(Relaxed), self.unknown.load(Relaxed))
    }
}

static BEFORE: Totals = Totals::new();
static AFTER: Totals = Totals::new();
static FAILED_COPY: AtomicU64 = AtomicU64::new(0);

/// Cumulative, sampled by UCL_ACTIVITY. A copy can still be in progress at sample time.
pub(crate) fn log_totals() {
    if enabled() {
        crate::xlog_info!(
            "DirectStorage: sequential destinations total before({}) after({}) copy_failed={}",
            BEFORE.line(), AFTER.line(), FAILED_COPY.load(Relaxed)
        );
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;
    use crate::hle::dstorage::{execute, DEST_PHYS_PAGES_BIT, SOURCE_MEMORY_BIT, ZLIB_BIT};

    #[test]
    fn ds_dest_trace_counts_independent_route_and_mapping_changes() {
        let t = Totals::new();
        assert_eq!(t.record(42, Some(42), Some(false)), None);
        assert_eq!(t.record(42, Some(42), Some(true)), Some("overlap"));
        assert_eq!(t.record(42, Some(43), Some(true)), Some("moved"));
        assert_eq!(t.record(42, None, None), Some("unresolved"));
        assert_eq!(t.record(42, Some(42), None), Some("history_unknown"));
        assert_eq!(t.line(), "checked=5 moved=1 unresolved=1 overlap=2 unknown=2");
    }

    #[test]
    fn ds_dest_trace_throttling_keeps_counting() {
        let t = Totals::new();
        let notices = (0..9).filter(|_| t.record(1, Some(2), Some(false)).is_some()).count();
        assert_eq!(notices, 4);
        assert_eq!(t.moved.load(Relaxed), 9);
        assert_eq!(t.unknown.load(Relaxed), 0);
    }

    #[test]
    fn ds_dest_trace_sequential_delivery() {
        // Fresh process for each setting. Do not change the process-wide switch of
        // another test or assert on counters that its queue workers can update.
        let Ok(mode) = std::env::var("UCL_TEST_DS_DEST_TRACE") else {
            for mode in ["0", "1"] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "hle::dstorage::destination_trace::tests::ds_dest_trace_sequential_delivery", "--nocapture"])
                    .env("UCL_TEST_DS_DEST_TRACE", mode)
                    .env("UCL_DS_DEST_TRACE", mode)
                    .output().unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                    "child {mode} failed: {} {}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            }
            return;
        };
        let input = [0x5au8; 256];
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&input, 6);
        let mut dst = [0xccu8; 258];
        let r = Request {
            options: SOURCE_MEMORY_BIT | ZLIB_BIT,
            source: packed.as_ptr() as u64,
            source_size: packed.len() as u32,
            destination: dst[1..].as_mut_ptr() as u64,
            destination_size: input.len() as u32,
            ..Default::default()
        };
        assert!(Probe::begin(&Request { destination_size: 0, ..r }).is_none());
        assert!(Probe::begin(&Request { options: r.options | DEST_PHYS_PAGES_BIT, ..r }).is_none());
        unsafe { execute(&r, None, None, false, None, None).unwrap() };
        assert_eq!(&dst[1..257], &input[..]);
        assert_eq!((dst[0], dst[257]), (0xcc, 0xcc));
        let expected = u64::from(mode == "1");
        assert_eq!(BEFORE.checked.load(Relaxed), expected);
        assert_eq!(AFTER.checked.load(Relaxed), expected);
        assert_eq!(FAILED_COPY.load(Relaxed), 0);
        assert_eq!(BEFORE.overlap.load(Relaxed) + AFTER.overlap.load(Relaxed), 0);
    }
}
