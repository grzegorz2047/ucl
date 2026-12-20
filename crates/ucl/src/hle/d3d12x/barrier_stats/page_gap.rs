//! Disaggregate page lookups on the presenting thread between outer submits/presents.
//! No address cache. No changes to the lock order or number of memory queries.
use std::cell::Cell;
use std::sync::OnceLock;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum Op {
    Mirror,
    Physical,
    Region,
    Touched,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Window {
    calls: [u64; 4],
    ns: [u64; 4],
    busy: bool,
    overlap: bool,
}

thread_local! {
    static OPEN: Cell<Option<Window>> = const { Cell::new(None) };
    static GENERATION: Cell<u64> = const { Cell::new(0) };
}

fn arm(enable: bool) {
    GENERATION.set(GENERATION.get().wrapping_add(1));
    OPEN.set(enable.then(Window::default));
}

pub(super) fn begin(valid: bool) {
    static ENABLE: OnceLock<bool> = OnceLock::new();
    if *ENABLE.get_or_init(|| std::env::var("UCL_PAGE_GAP_TRACE").as_deref() == Ok("1")) {
        arm(valid);
    }
}

#[inline]
pub(in crate::hle::d3d12x) fn timed<T>(op: Op, f: impl FnOnce() -> T) -> T {
    let _detail = super::super::texture_cost::page_part(op);
    let Some(mut w) = OPEN.get() else { return f() };
    if w.busy {
        w.overlap = true;
        OPEN.set(Some(w));
        return f();
    }
    let generation = GENERATION.get();
    w.busy = true;
    OPEN.set(Some(w));
    let now = Instant::now();
    let result = f();
    let ns = now.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    if let Some(mut current) = OPEN.get().filter(|_| generation == GENERATION.get()) {
        let i = op as usize;
        current.ns[i] = current.ns[i].saturating_add(ns);
        current.calls[i] = current.calls[i].saturating_add(1);
        current.busy = false;
        OPEN.set(Some(current));
    }
    result
}

pub(super) fn take() -> Option<Window> {
    OPEN.take()
}

impl Window {
    pub(super) fn line(self, gap_us: u64) -> Option<String> {
        if gap_us < 100_000 {
            return None;
        }
        let ns = self.ns.into_iter().fold(0u64, u64::saturating_add);
        if self.busy || self.overlap || ns > gap_us.saturating_add(1).saturating_mul(1000) {
            return Some(format!("page lookup gap: wall_us={gap_us} incomplete"));
        }
        let [m, p, v, t] = self.ns.map(|n| n / 1000);
        let [cm, cp, cv, ct] = self.calls;
        Some(format!("page lookup gap: wall_us={gap_us} lookup_us={} mirror_us={m} physical_us={p} query_us={v} touched_us={t} calls={cm}/{cp}/{cv}/{ct}",ns/1000))
    }
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests {
    use super::*;
    #[test]
    fn page_gap_isolated_on_present_thread() {
        arm(true);
        assert_eq!(timed(Op::Mirror, || 47), 47);
        std::thread::spawn(|| {
            timed(Op::Physical, || ());
            assert!(take().is_none())
        })
        .join()
        .unwrap();
        timed(Op::Region, || ());
        let w = take().unwrap();
        assert_eq!(w.calls, [1, 0, 1, 0]);
        assert!(w.line(99_999).is_none());
        assert!(w.line(1_000_000).unwrap().ends_with("calls=1/0/1/0"));
        assert!(take().is_none());
    }
    #[test]
    fn page_gap_reentrant_or_spanning_is_never_double_counted() {
        arm(true);
        timed(Op::Mirror, || timed(Op::Touched, || ()));
        assert!(take()
            .unwrap()
            .line(200_000)
            .unwrap()
            .ends_with("incomplete"));
        arm(true);
        timed(Op::Physical, || {
            assert!(take()
                .unwrap()
                .line(200_000)
                .unwrap()
                .ends_with("incomplete"));
            arm(true);
        });
        assert_eq!(take(), Some(Window::default()));
    }
    #[test]
    fn page_gap_disabled_or_no_lookup_is_visible() {
        arm(false);
        let mut calls = 0;
        timed(Op::Region, || calls += 1);
        assert_eq!(calls, 1);
        assert!(take().is_none());
        arm(true);
        let text = take().unwrap().line(100_000).unwrap();
        assert!(text.contains("lookup_us=0 ") && text.ends_with("calls=0/0/0/0"));
    }
}
