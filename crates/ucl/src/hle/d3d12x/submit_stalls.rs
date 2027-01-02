//! How long the driver's own ExecuteCommandLists takes, by who submits: a line for each that took
//! `SLOW` or longer, and a summary about every `EVERY`.
//!
//! vkd3d clears new committed memory with a submit of its own in front of the next
//! ExecuteCommandLists, and waits there when 16 of those are not done yet. So what it had to
//! clear is in the lines too: buffers and heaps in video memory under 2 MiB (larger ones the
//! kernel clears). Of the buffers, those of two-pass draws are told apart.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

const SLOW: Duration = Duration::from_millis(300);
const EVERY: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// the title's lists
    Title,
    /// lists of UCL's that go through the title's hook
    Own,
    /// sparse uploads, copies back
    Copies,
    /// (`native_queue_execute`)
    Other,
    /// lists that were held back for a fence
    Held,
}
const KINDS: [(Kind, &str); 5] =
    [(Kind::Title, "title"), (Kind::Own, "own"), (Kind::Copies, "copies"), (Kind::Other, "other"), (Kind::Held, "held")];

static SMALL_BUFFERS: AtomicU64 = AtomicU64::new(0);
static SMALL_HEAPS: AtomicU64 = AtomicU64::new(0);

/// Does vkd3d clear `bytes` of new memory of heap type `heap` itself?
fn cleared_by_submit(heap: i32, bytes: u64) -> bool {
    const PART_OF_A_BLOCK: u64 = 2 << 20;
    heap == D3D12_HEAP_TYPE_DEFAULT.0 && bytes < PART_OF_A_BLOCK
}

/// A committed resource was made (`props`: D3D12_HEAP_PROPERTIES, `desc`: D3D12_RESOURCE_DESC or
/// the longer one, which begins the same).
pub(super) unsafe fn committed_made(props: usize, desc: usize) {
    if !crate::gpu::shader::readable(props, 4) || !crate::gpu::shader::readable(desc, 24) {
        return;
    }
    let dimension = (desc as *const i32).read_unaligned();
    if dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0
        && cleared_by_submit((props as *const i32).read_unaligned(), ((desc + 16) as *const u64).read_unaligned())
    {
        SMALL_BUFFERS.fetch_add(1, Ordering::Relaxed);
    }
}

/// A heap was made (`desc`: D3D12_HEAP_DESC).
pub(super) unsafe fn heap_made(desc: usize) {
    if !crate::gpu::shader::readable(desc, std::mem::size_of::<D3D12_HEAP_DESC>()) {
        return;
    }
    let d = (desc as *const D3D12_HEAP_DESC).read_unaligned();
    if cleared_by_submit(d.Properties.Type.0, d.SizeInBytes) {
        SMALL_HEAPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Two-pass buffers made, taken again and let go, small buffers and small heaps made so far.
type Counts = [u64; 5];
fn counts() -> Counts {
    let [made, again, gone] = super::bind::two_pass_counts();
    [made, again, gone, SMALL_BUFFERS.load(Ordering::Relaxed), SMALL_HEAPS.load(Ordering::Relaxed)]
}

#[derive(Default)]
struct Stalls {
    since: Option<Instant>,
    /// submits, slow ones, the longest, all together
    of: [(u64, u64, Duration, Duration); KINDS.len()],
    /// when the summary's time began
    before: Counts,
}

impl Stalls {
    /// A submit of `kind` took `took` and ended at `now`: the summary, when it is time.
    fn note(&mut self, kind: Kind, took: Duration, now: Instant, counts: impl FnOnce() -> Counts) -> Option<String> {
        let since = *self.since.get_or_insert(now);
        let (n, slow, most, all) = &mut self.of[kind as usize];
        *n += 1;
        *slow += u64::from(took >= SLOW);
        *most = took.max(*most);
        *all += took;
        let time = now.saturating_duration_since(since);
        if time < EVERY {
            return None;
        }
        let have = counts();
        let [made, again, gone, buffers, heaps] = std::array::from_fn(|k| have[k].saturating_sub(self.before[k]));
        let kinds = KINDS.map(|(k, name)| {
            let (n, slow, most, all) = self.of[k as usize];
            format!("{name} {n} in {:.1} ms ({slow} slow, longest {:.1} ms)", all.as_secs_f64() * 1e3, most.as_secs_f64() * 1e3)
        });
        *self = Stalls { since: Some(now), before: have, ..Default::default() };
        Some(format!(
            "submits to the driver in {:.0} s, slow from {} ms: {}; small new memory: {buffers} buffers, {heaps} heaps; two-pass buffers: {made} made, {again} taken again, {gone} let go",
            time.as_secs_f64(),
            SLOW.as_millis(),
            kinds.join(", ")
        ))
    }
}

/// `call`, the driver's ExecuteCommandLists, timed.
pub(super) fn timed(kind: Kind, call: impl FnOnce()) {
    static STALLS: Mutex<Option<Stalls>> = Mutex::new(None);
    static BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let [made, _, _, buffers, heaps] = counts();
    let have = [buffers, heaps, made];
    let [buffers, heaps, two_pass] = std::array::from_fn(|k| have[k].saturating_sub(BEFORE[k].swap(have[k], Ordering::Relaxed)));
    let start = Instant::now();
    call();
    let now = Instant::now();
    let took = now.saturating_duration_since(start);
    if took >= SLOW {
        let name = KINDS[kind as usize].1;
        crate::xlog_info!("D3D12.X: slow submit to the driver: {name}, {:.1} ms, small new memory since the one before: {buffers} buffers ({two_pass} two-pass), {heaps} heaps", took.as_secs_f64() * 1e3);
    }
    let line = {
        let mut g = STALLS.lock().unwrap_or_else(|e| e.into_inner());
        g.get_or_insert_with(Stalls::default).note(kind, took, now, counts)
    };
    if let Some(line) = line {
        crate::xlog_info!("D3D12.X: {line}");
    }
}

#[cfg(all(test, feature = "t-d3d12x-misc"))]
mod tests {
    use super::*;

    #[test]
    fn only_small_video_memory_is_cleared_by_a_submit() {
        assert!(cleared_by_submit(D3D12_HEAP_TYPE_DEFAULT.0, 256 << 10));
        assert!(!cleared_by_submit(D3D12_HEAP_TYPE_DEFAULT.0, 2 << 20));
        assert!(!cleared_by_submit(D3D12_HEAP_TYPE_UPLOAD.0, 256 << 10));
    }

    #[test]
    fn a_minute_is_summed_by_kind_and_begins_anew() {
        assert!(KINDS.iter().enumerate().all(|(i, k)| k.0 as usize == i));
        let ms = Duration::from_millis;
        let t = Instant::now();
        let mut s = Stalls::default();
        let none = || -> Counts { panic!("not time yet") };
        assert_eq!(s.note(Kind::Title, ms(2), t, none), None);
        assert_eq!(s.note(Kind::Copies, ms(950), t + ms(30_000), none), None);
        assert_eq!(s.note(Kind::Copies, ms(299), t + ms(59_999), none), None);
        let line = s.note(Kind::Copies, ms(300), t + ms(60_000), || [12, 900, 20, 30, 2]).unwrap();
        for part in ["in 60 s, slow from 300 ms", "title 1 in 2.0 ms (0 slow, longest 2.0 ms)", "copies 3 in 1549.0 ms (2 slow, longest 950.0 ms)", "held 0 in 0.0 ms (0 slow", "small new memory: 30 buffers, 2 heaps", "12 made, 900 taken again, 20 let go"] {
            assert!(line.contains(part), "{part:?} in {line}");
        }
        assert_eq!(s.note(Kind::Title, ms(1), t + ms(90_000), none), None);
        let line = s.note(Kind::Title, ms(1), t + ms(120_000), || [13, 950, 20, 34, 2]).unwrap();
        assert!(line.contains("copies 0 in 0.0 ms (0 slow, longest 0.0 ms)") && line.contains("4 buffers, 0 heaps; two-pass buffers: 1 made, 50 taken again, 0 let go"), "{line}");
    }
}
