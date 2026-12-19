//! Optional reuse of the immutable mirror plan across otherwise unrelated texture changes.
//! Never caches dirty pages, readback results, hot membership or queue state.
use super::{MirrorWatchPart, TexWatchPart, WatchKey, COARSE_GEN};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) struct Policy<'a> {
    pub(super) enable: bool,
    pub(super) meter: Option<&'a Mutex<Stats>>,
    pub(super) current: fn(WatchKey) -> bool,
}

#[derive(Default, Debug)]
pub(super) struct Stats {
    pub(super) calls: u64,
    pub(super) full: u64,
    pub(super) exact: u64,
    pub(super) candidates: u64,
    pub(super) eligible: u64,
    pub(super) stale: u64,
    pub(super) reused: u64,
    pub(super) fetched: u64,
    pub(super) checked: u64,
    pub(super) mismatch: u64,
    pub(super) selected_bytes: u64,
    pub(super) fetch_ns: u64,
    pub(super) eligible_fetch_ns: u64,
    pub(super) resolve_ns: u64,
}

fn current(key: WatchKey) -> bool {
    crate::hle::kernelx::mirrors::watch_generation_matches(key.mirror_gen)
        && COARSE_GEN.load(Ordering::Acquire) == key.tex_gen
}

pub(super) fn configured() -> Policy<'static> {
    static POLICY: OnceLock<Policy<'static>> = OnceLock::new();
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let on = |key| std::env::var(key).is_ok_and(|v| v.trim() == "1");
        Policy {
            enable: on("UCL_WATCH_MIRROR_REUSE"),
            meter: on("UCL_WATCH_MIRROR_TRACE").then(|| STATS.get_or_init(Default::default)),
            current,
        }
    })
}

pub(super) type Candidate = (Arc<TexWatchPart>, Arc<MirrorWatchPart>);

fn ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

impl Policy<'_> {
    #[cfg(test)]
    pub(super) fn off() -> Self {
        Self {
            enable: false,
            meter: None,
            current,
        }
    }

    pub(super) fn active(self) -> bool {
        self.enable || self.meter.is_some()
    }

    pub(super) fn finish(self, begin: Option<Instant>, full_hit: bool) {
        let (Some(meter), Some(begin)) = (self.meter, begin) else {
            return;
        };
        let row = {
            let mut s = meter.lock().unwrap();
            s.calls += 1;
            s.full += u64::from(full_hit);
            s.resolve_ns += ns(begin);
            if s.calls % 256 != 0 {
                return;
            }
            format!("watch mirror cumulative: enabled={} calls={} full={} exact={} candidates={} eligible={} stale={} reused={} fetched={} checked={} mismatch={} selected_bytes={} fetch_ns={} eligible_fetch_ns={} resolve_ns={}", self.enable, s.calls, s.full, s.exact, s.candidates, s.eligible, s.stale, s.reused, s.fetched, s.checked, s.mismatch, s.selected_bytes, s.fetch_ns, s.eligible_fetch_ns, s.resolve_ns)
        };
        crate::xlog_info!("{row}");
    }

    // Only called outside WATCH_CACHE. 'current' serializes with modifications to PAGES.
    pub(super) fn resolve(
        self,
        key: WatchKey,
        tex: &TexWatchPart,
        exact: Option<Arc<MirrorWatchPart>>,
        candidate: Option<Candidate>,
        fetch: impl FnOnce(&[usize], usize) -> MirrorWatchPart,
    ) -> Arc<MirrorWatchPart> {
        if let Some(part) = exact {
            if let Some(stats) = self.meter {
                stats.lock().unwrap().exact += 1;
            }
            return part;
        }
        let offered = candidate.is_some();
        let same = candidate.filter(|(previous, _)| {
            previous.view_block_count == tex.view_block_count
                && tex.view_block_count == tex.mirror_gpu_blocks.len()
                && previous.mirror_gpu_blocks == tex.mirror_gpu_blocks
        });
        let eligible = same.is_some() && (self.current)(key);
        let mut fetched_ns = 0;
        let mut checked = false;
        let mut mismatch = false;
        let value = match &same {
            Some((_, old)) if eligible && self.enable => Arc::clone(old),
            _ => {
                let t = self.meter.map(|_| Instant::now());
                let fresh = Arc::new(fetch(&tex.mirror_gpu_blocks, tex.view_block_count));
                if let Some(t) = t {
                    fetched_ns = ns(t);
                    // Trace-only is a shadow comparison. Always publish the original rebuild here.
                    if let Some((_, old)) = &same {
                        if eligible && (self.current)(key) {
                            checked = true;
                            mismatch = fresh.wanted != old.wanted
                                || fresh.bytes != old.bytes
                                || fresh.all_bytes != old.all_bytes;
                        }
                    }
                }
                fresh
            }
        };
        if let Some(meter) = self.meter {
            let mut s = meter.lock().unwrap();
            let reused = self.enable && eligible;
            s.candidates += u64::from(offered);
            s.eligible += u64::from(eligible);
            s.stale += u64::from(same.is_some() && !eligible);
            s.reused += u64::from(reused);
            s.fetched += u64::from(!reused);
            s.fetch_ns += fetched_ns;
            s.checked += u64::from(checked);
            s.mismatch += u64::from(mismatch);
            if eligible {
                s.selected_bytes += value.bytes as u64;
                s.eligible_fetch_ns += fetched_ns;
            }
        }
        value
    }
}
