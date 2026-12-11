//! When the last look for CPU writes was, and which closed lists it covers.
use super::*;

/// microseconds since the first call, never 0
pub(super) fn now_us() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1
}

/// `(began_us, frame)` of the last look for CPU writes (`began_us == 0`: none yet; `frame` is
/// `present::activity().0` when the look began so every new frame takes at least one fresh look).
static LAST_LOOK: Mutex<(u64, u64)> = Mutex::new((0, u64::MAX));
/// title list -> when the title closed it (`now_us`)
static CLOSED: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);

pub(super) fn last_look() -> (u64, u64) {
    *LAST_LOOK.lock().unwrap()
}

pub(super) fn advance_look(state: &mut (u64, u64), began: u64, frame: u64) {
    if state.0 == 0 || frame > state.1 {
        state.0 = began;
        state.1 = frame;
    } else if frame == state.1 {
        state.0 = state.0.max(began);
    }
}

/// Record that a write-watch look began at `began` (`now_us`) during `frame`.
/// Monotonic in `(frame, began)` so an older `UCL_LOOK_AHEAD` round never rewinds a newer frame.
pub(super) fn note_look_began(began: u64, frame: u64) {
    let mut g = LAST_LOOK.lock().unwrap();
    advance_look(&mut g, began, frame);
}

/// The title closed `list` (its own pointer): what the list's GPU work reads was written by now.
pub(in crate::hle::d3d12x) fn note_list_closed(list: usize) {
    CLOSED.lock().unwrap().get_or_insert_with(Default::default).insert(list, now_us());
}

/// Clear any recorded close time for `list` (reset, reopened via `KickoffX`, or released) so a
/// reopened or pointer-reused list never retains a stale `t < LOOK_BEGAN` timestamp.
pub(in crate::hle::d3d12x) fn forget_list_closed(list: usize) {
    let mut g = CLOSED.lock().unwrap();
    if let Some(m) = g.as_mut() {
        if !m.is_empty() {
            m.remove(&list);
        }
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn is_list_closed_for_test(list: usize) -> bool {
    CLOSED.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&list))
}

/// `UCL_LOOK_SKIP=1`: a submit in the same frame as the last look whose lists were all closed
/// before that look began goes without a look of its own (that look took what the lists read).
/// Every new frame still guarantees at least one fresh look.
///
/// MUST remain off by default: retail titles mutate CPU-visible vertex/constant/skinning buffers
/// read by already-closed command lists right up to submit time, and enabling `UCL_LOOK_SKIP=1`
/// leaves stale GPU copies causing stretched/exploded triangles and stale-buffer stipple.
pub(super) fn look_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_LOOK_SKIP").is_ok_and(|v| v.trim() == "1"))
}

/// when the walk last made a block hot (`now_us`): no look before that took the block
pub(super) static WALK_FOUND: AtomicU64 = AtomicU64::new(0);

pub(super) fn closed_before_last_look_in(lists: &[*mut c_void], began: u64, look_frame: u64, current_frame: u64, walk_found: u64) -> bool {
    if began == 0 || lists.is_empty() {
        return false;
    }
    // Every new frame guarantees at least one fresh write-watch look.
    if look_frame != current_frame {
        return false;
    }
    // (a block the walk found written since: the look that began then did not take it)
    if walk_found >= began {
        return false;
    }
    let g = CLOSED.lock().unwrap();
    let Some(m) = g.as_ref() else { return false };
    lists.iter().all(|&l| m.get(&(l as usize)).is_some_and(|&t| t < began))
}

pub(super) fn closed_before_last_look(lists: &[*mut c_void]) -> bool {
    let (began, look_frame) = last_look();
    let current_frame = super::super::present::activity().0;
    let walk_found = WALK_FOUND.load(Ordering::Acquire);
    closed_before_last_look_in(lists, began, look_frame, current_frame, walk_found)
}

#[inline]
pub(super) fn should_look(all_closed_before_last_look: bool, skip_enabled: bool, presenting: bool) -> bool {
    !(all_closed_before_last_look && skip_enabled) && !presenting
}

/// When the youngest of `lists` was closed (None: one was not seen closing).
pub(super) fn youngest_closed(lists: &[*mut c_void]) -> Option<u64> {
    let g = CLOSED.lock().unwrap();
    let m = g.as_ref()?;
    lists.iter().map(|&l| m.get(&(l as usize)).copied()).try_fold(0, |a, t| Some(t?.max(a)))
}
