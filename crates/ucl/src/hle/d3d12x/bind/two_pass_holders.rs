//! Ownership and lifetime checks for two-pass scratch and record buffers (`UCL_DRED_EI=1`).
//!
//! `HOLDERS` is a strict leaf lock: no other lock is ever acquired while it is held, no driver or
//! COM call is made under it, and replaced or removed `Holder` values (which may carry
//! `ID3D12Fence` clones) are always dropped outside it.
use super::*;

static NEXT_SERIAL: AtomicU64 = AtomicU64::new(0);

pub(super) fn next_recording_serial() -> u64 {
    NEXT_SERIAL.fetch_add(1, Ordering::Relaxed) + 1
}

/// Run-wide counters printed in the removal report (even when all zero).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct CheckCounts {
    pub(in crate::hle::d3d12x) let_go_while_held: u64,
    pub(in crate::hle::d3d12x) let_go_before_submit_done: u64,
    pub(in crate::hle::d3d12x) taken_while_in_use: u64,
    pub(in crate::hle::d3d12x) submit_not_held: u64,
    pub(in crate::hle::d3d12x) retired_in_flight: u64,
    pub(in crate::hle::d3d12x) kickoff_kept_state: u64,
}

static LET_GO_WHILE_HELD: AtomicU64 = AtomicU64::new(0);
static LET_GO_BEFORE_SUBMIT_DONE: AtomicU64 = AtomicU64::new(0);
static TAKEN_WHILE_IN_USE: AtomicU64 = AtomicU64::new(0);
static SUBMIT_NOT_HELD: AtomicU64 = AtomicU64::new(0);
static RETIRED_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
static KICKOFF_KEPT_STATE: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn check_counts() -> CheckCounts {
    CheckCounts {
        let_go_while_held: LET_GO_WHILE_HELD.load(Ordering::Relaxed),
        let_go_before_submit_done: LET_GO_BEFORE_SUBMIT_DONE.load(Ordering::Relaxed),
        taken_while_in_use: TAKEN_WHILE_IN_USE.load(Ordering::Relaxed),
        submit_not_held: SUBMIT_NOT_HELD.load(Ordering::Relaxed),
        retired_in_flight: RETIRED_IN_FLIGHT.load(Ordering::Relaxed),
        kickoff_kept_state: KICKOFF_KEPT_STATE.load(Ordering::Relaxed),
    }
}

pub(in crate::hle::d3d12x) fn note_kickoff_kept_state() -> u64 {
    KICKOFF_KEPT_STATE.fetch_add(1, Ordering::Relaxed) + 1
}

fn should_log_capped(counter: &AtomicU64) -> Option<u64> {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    (n <= 16 || n.is_power_of_two()).then_some(n)
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct MarkProbe {
    pub(super) queue_id: usize,
    pub(super) fence_raw: usize,
    pub(super) value: u64,
    pub(super) completed: u64,
    pub(super) state: FenceState,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum PureHolderState {
    InState,
    Retired {
        rule: &'static str,
        allocator: usize,
        at: f64,
        in_flight_at_retire: bool,
    },
    Free {
        at: f64,
        retired_rule: &'static str,
        allocator: usize,
        in_flight_at_retire: bool,
    },
    LetGo {
        at: f64,
        path: &'static str,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct PureHolder {
    pub(super) id: u64,
    pub(super) bytes: u64,
    pub(super) va: u64,
    pub(super) list: usize,
    pub(super) serial: u64,
    pub(super) state: PureHolderState,
}

fn format_rule(rule: &'static str, allocator: usize) -> String {
    if rule == "allocator" && allocator != 0 {
        format!("allocator {allocator:#x}")
    } else {
        rule.to_string()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LetGoVerdict {
    WhileHeld(String),
    BeforeDone(String),
}

/// Pure verdict when a tracked buffer is let go on `path`, given its previous holder entry and
/// fence states evaluated outside all locks. `FenceState::Removed` is never treated as pending.
pub(super) fn verdict_on_let_go(prev: &PureHolder, path: &'static str, marks: &[MarkProbe]) -> Option<LetGoVerdict> {
    let kib = prev.bytes >> 10;
    let end = prev.va.saturating_add(prev.bytes);
    if matches!(prev.state, PureHolderState::InState) {
        return Some(LetGoVerdict::WhileHeld(format!(
            "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) let go ({path}) while list {:#x} recording {} still holds it",
            prev.id, prev.va, prev.list, prev.serial,
        )));
    }
    if let Some(m) = marks.iter().find(|m| m.state == FenceState::Pending) {
        return Some(LetGoVerdict::BeforeDone(format!(
            "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) let go ({path}) while list {:#x}'s submit on q{} is not done (fence {:#x} at {} of {})",
            prev.id, prev.va, prev.list, m.queue_id, m.fence_raw, m.completed, m.value,
        )));
    }
    match prev.state {
        PureHolderState::Retired { rule, allocator, at, in_flight_at_retire: true }
        | PureHolderState::Free { retired_rule: rule, allocator, at, in_flight_at_retire: true } => {
            let rule_s = format_rule(rule, allocator);
            Some(LetGoVerdict::BeforeDone(format!(
                "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) let go ({path}) after list {:#x} recording {} retired it by '{rule_s}' at {at:.3} while in_flight (submit pin, address generation or fence)",
                prev.id, prev.va, prev.list, prev.serial,
            )))
        }
        PureHolderState::Retired { rule: "no allocator", at, .. }
        | PureHolderState::Free { retired_rule: "no allocator", at, .. }
            if path == "dropped in place" =>
        {
            Some(LetGoVerdict::BeforeDone(format!(
                "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) let go ({path}) from 'no allocator' pool (retired at {at:.3} by list {:#x} recording {})",
                prev.id, prev.va, prev.list, prev.serial,
            )))
        }
        _ => None,
    }
}

/// Pure verdict when a buffer is taken into `(new_list, new_serial)` given its previous holder
/// entry and fence states evaluated outside all locks.
pub(super) fn verdict_on_take(prev: &PureHolder, new_list: usize, new_serial: u64, marks: &[MarkProbe]) -> Option<String> {
    let kib = prev.bytes >> 10;
    let end = prev.va.saturating_add(prev.bytes);
    match prev.state {
        PureHolderState::InState if prev.list != new_list || prev.serial != new_serial => Some(format!(
            "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) taken by list {new_list:#x} recording {new_serial} while list {:#x} recording {} still holds it",
            prev.id, prev.va, prev.list, prev.serial,
        )),
        PureHolderState::Free { at, retired_rule, allocator, in_flight_at_retire } => {
            if let Some(m) = marks.iter().find(|m| m.state == FenceState::Pending) {
                return Some(format!(
                    "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) taken by list {new_list:#x} recording {new_serial} while list {:#x}'s submit on q{} is not done (fence {:#x} at {} of {})",
                    prev.id, prev.va, prev.list, m.queue_id, m.fence_raw, m.completed, m.value,
                ));
            }
            if in_flight_at_retire {
                let rule_s = format_rule(retired_rule, allocator);
                return Some(format!(
                    "D3D12.X: DRED check: two-pass buffer #{} ({kib} KiB at GPU {:#x}..{end:#x}) taken by list {new_list:#x} recording {new_serial} after list {:#x} recording {} retired it by '{rule_s}' at {at:.3} while in_flight (submit pin, address generation or fence)",
                    prev.id, prev.va, prev.list, prev.serial,
                ));
            }
            None
        }
        _ => None,
    }
}

/// Pure verdict when `(list, serial)` is submitted on `queue_id` (fence `fence_value`) using
/// buffer `raw` whose `HOLDERS` entry is `holder` (`None` is quiet, e.g. shared record buffer).
pub(super) fn verdict_on_submit(list: usize, serial: u64, queue_id: usize, fence_value: u64, holder: Option<&PureHolder>) -> Option<String> {
    let h = holder?;
    if matches!(h.state, PureHolderState::InState) && h.list == list && h.serial == serial {
        return None;
    }
    let state_text = match h.state {
        PureHolderState::InState => format!("held by list {:#x} recording {}", h.list, h.serial),
        PureHolderState::Retired { rule, allocator, at, .. } => {
            format!("retired by '{}' at {at:.3}", format_rule(rule, allocator))
        }
        PureHolderState::Free { at, .. } => format!("free since {at:.3}"),
        PureHolderState::LetGo { at, path } => format!("let go by {path} at {at:.3}"),
    };
    Some(format!(
        "D3D12.X: DRED check: list {list:#x} recording {serial} submitted on q{queue_id} (fence value {fence_value}) uses two-pass buffer #{} that is {state_text}",
        h.id,
    ))
}

enum HolderState {
    InState,
    Retired {
        rule: &'static str,
        allocator: usize,
        at: f64,
        marks: Arc<[(usize, ID3D12Fence, u64)]>,
        in_flight_at_retire: bool,
    },
    Free {
        at: f64,
        retired_rule: &'static str,
        allocator: usize,
        marks: Arc<[(usize, ID3D12Fence, u64)]>,
        in_flight_at_retire: bool,
    },
    LetGo {
        at: f64,
        path: &'static str,
    },
}

pub(super) struct Holder {
    id: u64,
    bytes: u64,
    va: u64,
    list: usize,
    serial: u64,
    state: HolderState,
}

impl Holder {
    fn to_pure(&self) -> PureHolder {
        let state = match &self.state {
            HolderState::InState => PureHolderState::InState,
            HolderState::Retired { rule, allocator, at, in_flight_at_retire, .. } => PureHolderState::Retired {
                rule,
                allocator: *allocator,
                at: *at,
                in_flight_at_retire: *in_flight_at_retire,
            },
            HolderState::Free { at, retired_rule, allocator, in_flight_at_retire, .. } => PureHolderState::Free {
                at: *at,
                retired_rule,
                allocator: *allocator,
                in_flight_at_retire: *in_flight_at_retire,
            },
            HolderState::LetGo { at, path } => PureHolderState::LetGo { at: *at, path },
        };
        PureHolder { id: self.id, bytes: self.bytes, va: self.va, list: self.list, serial: self.serial, state }
    }

    fn marks(&self) -> &[(usize, ID3D12Fence, u64)] {
        match &self.state {
            HolderState::Retired { marks, .. } | HolderState::Free { marks, .. } => marks,
            HolderState::InState | HolderState::LetGo { .. } => &[],
        }
    }
}

/// Read-only snapshot of a buffer's holder state for the DRED removal report (no fence clones).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::hle::d3d12x) enum HolderReport {
    InState { list: usize, serial: u64 },
    Retired { list: usize, serial: u64, rule: String, at: f64, in_flight_at_retire: bool },
    Free { at: f64 },
    LetGo { at: f64, path: &'static str },
}

static HOLDERS: Mutex<Option<HashMap<usize, Holder>>> = Mutex::new(None);
static RETIRED_IN_FLIGHT_LISTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(in crate::hle::d3d12x) fn report_for(raw: usize) -> Option<HolderReport> {
    if raw == 0 {
        return None;
    }
    let g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
    let h = g.as_ref()?.get(&raw)?;
    Some(match &h.state {
        HolderState::InState => HolderReport::InState { list: h.list, serial: h.serial },
        HolderState::Retired { rule, allocator, at, in_flight_at_retire, .. } => HolderReport::Retired {
            list: h.list,
            serial: h.serial,
            rule: format_rule(rule, *allocator),
            at: *at,
            in_flight_at_retire: *in_flight_at_retire,
        },
        HolderState::Free { at, .. } => HolderReport::Free { at: *at },
        HolderState::LetGo { at, path } => HolderReport::LetGo { at: *at, path },
    })
}

/// Swap `HOLDERS[raw]` to `InState` under the leaf lock only; caller MUST call `finish_take`
/// outside any `STATES` or `HOLDERS` lock so `fence_state` and old fence drops happen unlocked.
pub(super) fn swap_hold(raw: usize, id: u64, bytes: u64, va: u64, list: usize, serial: u64) -> Option<Holder> {
    let mut g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(HashMap::new).insert(
        raw,
        Holder { id, bytes, va, list, serial, state: HolderState::InState },
    )
}

unsafe fn probe_marks(marks: &[(usize, ID3D12Fence, u64)]) -> Vec<MarkProbe> {
    marks
        .iter()
        .map(|(q, f, v)| {
            let completed = super::super::real::fence_completed(f);
            let state = if completed == u64::MAX {
                FenceState::Removed
            } else if completed >= *v {
                FenceState::Completed
            } else {
                FenceState::Pending
            };
            MarkProbe {
                queue_id: super::super::list_x::queue_id(*q),
                fence_raw: f.as_raw() as usize,
                value: *v,
                completed,
                state,
            }
        })
        .collect()
}

/// Evaluate the previous holder returned by `swap_hold` outside all locks, then drop it.
pub(super) unsafe fn finish_take(prev: Option<Holder>, new_list: usize, new_serial: u64) {
    let Some(prev) = prev else { return };
    let pure = prev.to_pure();
    let probes = probe_marks(prev.marks());
    drop(prev);
    if let Some(msg) = verdict_on_take(&pure, new_list, new_serial, &probes) {
        if let Some(n) = should_log_capped(&TAKEN_WHILE_IN_USE) {
            crate::xlog_warn!("{msg} (#{n} so far)");
        }
    }
}

/// Record that `bufs` retired from `(list, serial)` under `rule`. Replaces previous fence clones
/// outside the `HOLDERS` lock. Also flags `"marks complete"` when `in_flight_at_retire` is true.
pub(super) fn note_retired(
    bufs: &[TwoPassBuf],
    list: usize,
    serial: u64,
    rule: &'static str,
    allocator: usize,
    marks: &[(usize, ID3D12Fence, u64)],
    in_flight_at_retire: bool,
) {
    if bufs.is_empty() {
        return;
    }
    let at = crate::log::uptime();
    // Clone fence handles once outside `HOLDERS` so the mutex body only bumps an `Arc` refcount
    // and swaps entries (zero COM `AddRef`/`Release` under the lock).
    let shared_marks: Arc<[(usize, ID3D12Fence, u64)]> = Arc::from(marks.to_vec());
    let mut dropped_states: Vec<HolderState> = Vec::with_capacity(bufs.len());
    {
        let mut g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        for b in bufs {
            let raw = b.res.as_raw() as usize;
            let new_state = HolderState::Retired {
                rule,
                allocator,
                at,
                marks: Arc::clone(&shared_marks),
                in_flight_at_retire,
            };
            if let Some(h) = map.get_mut(&raw) {
                h.list = list;
                h.serial = serial;
                dropped_states.push(std::mem::replace(&mut h.state, new_state));
            } else {
                map.insert(
                    raw,
                    Holder { id: b.id, bytes: b.bytes, va: 0, list, serial, state: new_state },
                );
            }
        }
    }
    drop(dropped_states);
    drop(shared_marks);
    if in_flight_at_retire && rule == "marks complete" {
        let total = RETIRED_IN_FLIGHT.fetch_add(1, Ordering::Relaxed) + 1;
        let first_for_list = RETIRED_IN_FLIGHT_LISTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(list);
        if first_for_list || total.is_power_of_two() {
            crate::xlog_warn!(
                "D3D12.X: DRED check: list {list:#x} recording {serial} retired {} two-pass buffers by '{rule}' while in_flight (submit pin, address generation or fence) (#{total} so far)",
                bufs.len(),
            );
        }
    }
}

/// Record that `bufs` entered `FREE_RES`, carrying their retire marks and `in_flight_at_retire`.
pub(super) fn note_freed(bufs: &[TwoPassBuf]) {
    if bufs.is_empty() {
        return;
    }
    let at = crate::log::uptime();
    let empty_marks: Arc<[(usize, ID3D12Fence, u64)]> = Arc::from([]);
    let mut dropped_states: Vec<HolderState> = Vec::new();
    {
        let mut g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = g.as_mut() else { return };
        for b in bufs {
            let raw = b.res.as_raw() as usize;
            if let Some(h) = map.get_mut(&raw) {
                let prev = std::mem::replace(&mut h.state, HolderState::LetGo { at, path: "" });
                let (retired_rule, allocator, marks, in_flight_at_retire) = match prev {
                    HolderState::Retired { rule, allocator, marks, in_flight_at_retire, .. } => {
                        (rule, allocator, marks, in_flight_at_retire)
                    }
                    HolderState::Free { retired_rule, allocator, marks, in_flight_at_retire, .. } => {
                        (retired_rule, allocator, marks, in_flight_at_retire)
                    }
                    other => {
                        dropped_states.push(other);
                        ("unknown", 0, Arc::clone(&empty_marks), false)
                    }
                };
                h.state = HolderState::Free { at, retired_rule, allocator, marks, in_flight_at_retire };
            }
        }
    }
    drop(dropped_states);
    drop(empty_marks);
}

/// Record that `raw` was let go (`TwoPassBuf::drop`), inspect previous holder & marks outside
/// `HOLDERS`, log any violation, and drop any held fence clones outside `HOLDERS`.
/// Never calls `alloc_pool::in_flight`.
pub(super) unsafe fn on_let_go(raw: usize, path: &'static str) {
    let at = crate::log::uptime();
    let prev = {
        let mut g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = g.as_mut() else { return };
        let Some(h) = map.get_mut(&raw) else { return };
        let old_state = std::mem::replace(&mut h.state, HolderState::LetGo { at, path });
        Holder { id: h.id, bytes: h.bytes, va: h.va, list: h.list, serial: h.serial, state: old_state }
    };
    let pure = prev.to_pure();
    let probes = probe_marks(prev.marks());
    drop(prev);
    if let Some(verdict) = verdict_on_let_go(&pure, path, &probes) {
        match verdict {
            LetGoVerdict::WhileHeld(msg) => {
                if let Some(n) = should_log_capped(&LET_GO_WHILE_HELD) {
                    crate::xlog_warn!("{msg} (#{n} so far)");
                }
            }
            LetGoVerdict::BeforeDone(msg) => {
                if let Some(n) = should_log_capped(&LET_GO_BEFORE_SUBMIT_DONE) {
                    crate::xlog_warn!("{msg} (#{n} so far)");
                }
            }
        }
    }
}

/// Check every buffer referenced by submitted recordings `(list, serial, raw_ptrs)` against
/// `HOLDERS` in one lock per submit (outside all `STATES` locks). Missing entries are quiet.
pub(super) fn check_submitted(queue: usize, fence_value: u64, submitted: &[(usize, u64, Vec<usize>)]) {
    if submitted.is_empty() {
        return;
    }
    let queue_id = super::super::list_x::queue_id(queue);
    let mut messages = Vec::new();
    {
        let g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = g.as_ref() else { return };
        for (list, serial, refs) in submitted {
            let mut seen = HashSet::new();
            for &raw in refs {
                if raw == 0 || !seen.insert(raw) {
                    continue;
                }
                let pure = map.get(&raw).map(Holder::to_pure);
                if let Some(msg) = verdict_on_submit(*list, *serial, queue_id, fence_value, pure.as_ref()) {
                    messages.push(msg);
                }
            }
        }
    }
    for msg in messages {
        if let Some(n) = should_log_capped(&SUBMIT_NOT_HELD) {
            crate::xlog_warn!("{msg} (#{n} so far)");
        }
    }
}

/// History id recorded for a tracked two-pass buffer (`0` if not in `HOLDERS`).
pub(super) fn holder_id(raw: usize) -> u64 {
    if raw == 0 {
        return 0;
    }
    HOLDERS.lock().unwrap().as_ref().and_then(|m| m.get(&raw)).map_or(0, |h| h.id)
}

/// Append a two-pass buffer pointer to a recording's `ei_refs`, skipping consecutive repeats of
/// the same scratch block or alternating `(scratch, records)` pair.
pub(super) fn push_ei_ref(refs: &mut Vec<usize>, raw: usize) {
    if raw == 0 {
        return;
    }
    let tail = &refs[refs.len().saturating_sub(2)..];
    if !tail.contains(&raw) {
        refs.push(raw);
    }
}

#[cfg(test)]
pub(super) fn remove_holder_for_test(raw: usize) {
    let removed = {
        let mut g = HOLDERS.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut().and_then(|m| m.remove(&raw))
    };
    drop(removed);
}
