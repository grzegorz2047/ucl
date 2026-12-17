//! The device was removed: the reason and what DRED knows go to the log, and the title is stopped.
use super::*;

/// DRED gives us a linked list in driver order. Keep the diagnostic bounded even on a
/// long chain, with room in the log for work that the GPU had already started.
pub(super) unsafe fn report_dred_lists(head: *const D3D12_AUTO_BREADCRUMB_NODE, mut report: impl FnMut(&D3D12_AUTO_BREADCRUMB_NODE, usize)) {
    const SCAN_LIMIT: usize = 4096;
    const REPORT_LIMIT: usize = 64;
    let nodes = || std::iter::successors(head.as_ref(), |node| node.pNext.as_ref()).take(SCAN_LIMIT);
    let mut reported = 0;
    for started in [true, false] {
        for node in nodes() {
            let done = node.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
            if done < node.BreadcrumbCount && (done != 0) == started {
                report(node, done as usize);
                reported += 1;
                if reported == REPORT_LIMIT { return; }
            }
        }
    }
}

/// Upper sanity cap on `pCommandHistory` reads. Inbox `D3D12Core.dll` can back `pCommandHistory`
/// with as little as 64 KiB (`0x10000` bytes = 16,384 `D3D12_AUTO_BREADCRUMB_OP` entries) even
/// while `BreadcrumbCount` / `*pLastBreadcrumbValue` advance past 65,536 as 32-bit counters; the
/// live reader therefore probes committed readable bytes via `VirtualQuery` (`probed_history_len`)
/// in addition to capping at `DRED_HISTORY_CAP`.
pub(super) const DRED_HISTORY_CAP: usize = 65_536;

pub(super) fn bounded_history_len(raw_count: usize, has_ptr: bool) -> usize {
    if has_ptr {
        raw_count.min(DRED_HISTORY_CAP)
    } else {
        0
    }
}

/// Whether a `MEMORY_BASIC_INFORMATION` `(State, Protect)` pair represents committed, readable
/// memory (rejecting `MEM_RESERVE`/`MEM_FREE`, `PAGE_NOACCESS`, `PAGE_GUARD`, and execute-only).
pub(super) fn protect_is_readable(state: u32, protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    const READABLE: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;
    state == MEM_COMMIT
        && (protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0
        && (protect & READABLE) != 0
}

/// Count how many contiguous `D3D12_AUTO_BREADCRUMB_OP` entries starting at `base` are backed by
/// committed readable virtual-memory regions, capped at `min(want, DRED_HISTORY_CAP)`.
///
/// `query(addr)` returns `Some((region_end, is_readable))` for the VM region containing `addr`,
/// or `None` when `VirtualQuery` fails.
pub(super) fn readable_entries_from_regions(
    base: usize,
    want: usize,
    mut query: impl FnMut(usize) -> Option<(usize, bool)>,
) -> usize {
    let capped = want.min(DRED_HISTORY_CAP);
    if base == 0 || capped == 0 {
        return 0;
    }
    let entry_bytes = std::mem::size_of::<D3D12_AUTO_BREADCRUMB_OP>();
    let want_bytes = capped.saturating_mul(entry_bytes);
    let mut cur = base;
    let mut readable_bytes = 0usize;
    while readable_bytes < want_bytes {
        let Some((region_end, readable)) = query(cur) else { break };
        if !readable || region_end <= cur {
            break;
        }
        let step = (region_end - cur).min(want_bytes - readable_bytes);
        readable_bytes += step;
        cur = match cur.checked_add(step) {
            Some(next) => next,
            None => break,
        };
    }
    (readable_bytes / entry_bytes).min(capped)
}

/// Safely determine how many entries of `ptr` (`node.pCommandHistory`) are committed and readable
/// before constructing a slice, preventing access violations when inbox `D3D12Core.dll` allocates
/// fewer bytes (e.g. `0x10000` B = 16,384 ops) than `BreadcrumbCount * 4`.
pub(super) unsafe fn probed_history_len(
    ptr: *const D3D12_AUTO_BREADCRUMB_OP,
    raw_count: usize,
) -> usize {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    let want = bounded_history_len(raw_count, !ptr.is_null());
    readable_entries_from_regions(ptr as usize, want, |addr| {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(
            addr as *const c_void,
            &mut mbi,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        ) == 0
        {
            return None;
        }
        let end = (mbi.BaseAddress as usize).checked_add(mbi.RegionSize)?;
        Some((end, protect_is_readable(mbi.State, mbi.Protect)))
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BoundedDredView {
    pub(super) raw_done: usize,
    pub(super) raw_count: usize,
    pub(super) done_past_cap: bool,
    pub(super) clamped_done: usize,
    pub(super) around: String,
    pub(super) cap_note: String,
    pub(super) before_range: (usize, usize),
    pub(super) not_done_range: (usize, usize),
    pub(super) more_after_not_done: usize,
}

/// Bound DRED breadcrumb indexing to `min(history.len(), DRED_HISTORY_CAP)` while preserving the
/// raw `(BreadcrumbCount, *pLastBreadcrumbValue)` counters in the report whenever wrap-around or
/// truncation occurs.
///
/// Note: when inbox `D3D12Core.dll` allocates a smaller `pCommandHistory` buffer (e.g. 64 KiB =
/// 16,384 ops) than `raw_count`, that buffer may wrap as a ring rather than hold a prefix; this
/// helper prevents out-of-bounds reads and labels `<past N readable>` / `truncated at N` without
/// assuming ring layout until a dedicated GPU test confirms prefix vs. ring indexing.
pub(super) fn bound_dred_history(
    raw_done: usize,
    raw_count: usize,
    history: &[i32],
) -> BoundedDredView {
    let hist_len = history.len().min(DRED_HISTORY_CAP);
    let hist = &history[..hist_len];
    let capped = hist_len == DRED_HISTORY_CAP
        && (raw_count > DRED_HISTORY_CAP || raw_done > DRED_HISTORY_CAP);
    let truncated = raw_count > hist_len || raw_done > hist_len;
    let done_past_cap = raw_done > hist_len || (truncated && raw_done >= hist_len);
    let clamped_done = raw_done.min(hist_len);

    let around = if hist_len == 0 {
        String::new()
    } else if raw_done > hist_len {
        if capped {
            format!("<past {DRED_HISTORY_CAP} cap>")
        } else {
            format!("<past {hist_len} readable>")
        }
    } else {
        let lo = raw_done.saturating_sub(3).min(hist_len);
        let hi = raw_done.saturating_add(3).min(hist_len);
        let mut items: Vec<String> = (lo..hi)
            .map(|i| format!("{}{}", if i == raw_done { ">" } else { "" }, hist[i]))
            .collect();
        if truncated && raw_done == hist_len {
            items.push(">cap".to_string());
        }
        items.join(" ")
    };

    let cap_note = if capped {
        format!(
            " (pCommandHistory capped at {DRED_HISTORY_CAP}; raw done={raw_done}, raw count={raw_count})"
        )
    } else if truncated {
        format!(
            " (pCommandHistory truncated at {hist_len}; raw done={raw_done}, raw count={raw_count})"
        )
    } else {
        String::new()
    };

    let before_range = (clamped_done.saturating_sub(16), clamped_done);
    let not_done_end = clamped_done.saturating_add(160).min(hist_len);
    let not_done_range = (clamped_done, not_done_end);
    let more_after_not_done = if done_past_cap {
        raw_count.saturating_sub(raw_done)
    } else {
        raw_count.saturating_sub(not_done_end)
    };

    BoundedDredView {
        raw_done,
        raw_count,
        done_past_cap,
        clamped_done,
        around,
        cap_note,
        before_range,
        not_done_range,
        more_after_not_done,
    }
}

pub(super) fn format_split_chain_step(
    meta: &super::super::dred::SplitChainMeta,
    step: super::super::dred::SplitChainStep,
) -> String {
    match step {
        super::super::dred::SplitChainStep::Whole => "whole tail".to_string(),
        super::super::dred::SplitChainStep::Piece { round, piece } => {
            format!("round {round}/{} piece {piece}/{}", meta.rounds, meta.pieces)
        }
    }
}

pub(super) fn format_split_chain_at(
    meta: &super::super::dred::SplitChainMeta,
    at: super::super::dred::SplitChainAt,
) -> String {
    use super::super::dred::SplitChainAt;
    let step_s = match at {
        SplitChainAt::Slicer => "slicer".to_string(),
        SplitChainAt::Whole { on_barrier: false } => "whole tail".to_string(),
        SplitChainAt::Whole { on_barrier: true } => "barrier before whole tail".to_string(),
        SplitChainAt::Piece { round, piece, on_barrier: false } => {
            format!("round {round}/{} piece {piece}/{}", meta.rounds, meta.pieces)
        }
        SplitChainAt::Piece { round, piece, on_barrier: true } => {
            format!(
                "barrier before round {round}/{} piece {piece}/{}",
                meta.rounds, meta.pieces,
            )
        }
        SplitChainAt::TrailingBarrier => "trailing UAV barrier".to_string(),
        SplitChainAt::Restore => "restore barrier".to_string(),
    };
    let ord_s = if meta.ei_ord != 0 {
        format!("ei_ord={} ", meta.ei_ord)
    } else {
        String::new()
    };
    format!(
        "{ord_s}cs {:016x} pieces={} rounds={} has_whole={} step={step_s}",
        meta.cs_hash, meta.pieces, meta.rounds, meta.has_whole,
    )
}

/// Collapse repeated inner `ExecuteIndirect` breadcrumb matches belonging to the same outer
/// split-compute `Arc<EiNote>` into one focal entry nearest `done` (preferring `op == done`, then
/// smallest `op > done`, else largest `op < done`). Non-split matches are preserved in order.
pub(super) fn collapse_split_chain_notes(
    notes: Vec<super::super::dred::MatchedEi>,
    done: usize,
) -> Vec<super::super::dred::MatchedEi> {
    let mut out: Vec<super::super::dred::MatchedEi> = Vec::with_capacity(notes.len());
    let mut split_slot: HashMap<usize, usize> = HashMap::new();
    let prefer = |cand: usize, cur: usize| -> bool {
        match (cand >= done, cur >= done) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => cand < cur,
            (false, false) => cand > cur,
        }
    };
    for entry in notes {
        if let (Some(ref note), Some(_)) = (&entry.1, entry.2) {
            let ptr = Arc::as_ptr(note) as usize;
            if let Some(&idx) = split_slot.get(&ptr) {
                if prefer(entry.0, out[idx].0) {
                    out[idx] = entry;
                }
            } else {
                split_slot.insert(ptr, out.len());
                out.push(entry);
            }
        } else {
            out.push(entry);
        }
    }
    out
}

pub(super) fn fault_window(va: u64, windows: &[u64]) -> Option<(usize, u64)> {
    windows.iter().enumerate().find_map(|(k, &base)| {
        let offset = va.checked_sub(base)?;
        (base != 0 && offset < 0x1_0000_0000).then_some((k, offset))
    })
}

/// Resolved history fate and two-pass holder state for one buffer referenced by an `EiNote`.
#[derive(Clone, Debug)]
pub(super) struct ResolvedBuf {
    pub(super) id: u64,
    pub(super) fate: super::super::gpu_history::Fate,
    pub(super) holder: Option<super::super::bind::HolderReport>,
}

impl ResolvedBuf {
    pub(super) fn none() -> Self {
        Self { id: 0, fate: super::super::gpu_history::Fate::NotKept, holder: None }
    }
}

/// History objects covering one VA recorded in an `EiNote`.
#[derive(Clone, Debug)]
pub(super) struct VaCover {
    pub(super) label: &'static str,
    pub(super) va: u64,
    pub(super) hits: Vec<(u64, String, u64, u64, super::super::gpu_history::Fate)>,
}

/// Pre-resolved fates and VA coverages for formatting one `EI op` line (pure formatting input).
#[derive(Clone, Debug)]
pub(super) struct ResolvedEiNote {
    pub(super) list: usize,
    pub(super) args: ResolvedBuf,
    pub(super) count: ResolvedBuf,
    pub(super) scratch: ResolvedBuf,
    pub(super) records: ResolvedBuf,
    pub(super) va_covers: Vec<VaCover>,
}

fn resolve_buf(
    buf: &super::super::dred::BufRef,
    at: f64,
    snap: Option<&super::super::gpu_history::Snapshot>,
    check_holder: bool,
) -> ResolvedBuf {
    use super::super::gpu_history::Fate;
    if buf.ptr == 0 && buf.id == 0 && buf.va == 0 {
        return ResolvedBuf::none();
    }
    let (id, fate) = if buf.id != 0 {
        (buf.id, snap.map_or(Fate::NotKept, |s| s.fate(buf.id)))
    } else {
        snap.map_or((0, Fate::NotKept), |s| s.fate_by_ptr(buf.ptr, at))
    };
    let holder = if check_holder && !buf.shared && buf.ptr != 0 {
        super::super::bind::report_for(buf.ptr)
    } else {
        None
    };
    ResolvedBuf { id, fate, holder }
}

fn resolve_ei_note(
    list: usize,
    note: &super::super::dred::EiNote,
    snap: Option<&super::super::gpu_history::Snapshot>,
) -> ResolvedEiNote {
    let mut va_covers = Vec::new();
    if let Some(s) = snap {
        for (label, va) in [
            ("src", note.src_va),
            ("count_va", note.count_va),
            ("consts", note.consts_va),
            ("fb", note.fb_va),
            ("scratch", note.scratch.va),
            ("records", note.records.va),
        ] {
            if va != 0 {
                va_covers.push(VaCover { label, va, hits: s.covering_va(va) });
            }
        }
    }
    ResolvedEiNote {
        list,
        args: resolve_buf(&note.args, note.at, snap, false),
        count: resolve_buf(&note.count, note.at, snap, false),
        scratch: resolve_buf(&note.scratch, note.at, snap, true),
        records: resolve_buf(&note.records, note.at, snap, true),
        va_covers,
    }
}

fn format_buf_fate(
    shared: bool,
    fate: &super::super::gpu_history::Fate,
    holder: Option<&super::super::bind::HolderReport>,
    list: usize,
    serial: u64,
) -> String {
    use super::super::bind::HolderReport;
    use super::super::gpu_history::{Fate, GoneLetGo};
    match fate {
        Fate::Gone { at, after_let_go: GoneLetGo::By { at: lg_at, path } } => {
            format!("gone at {at:.3} (let go by {path} at {lg_at:.3})")
        }
        Fate::Gone { at, after_let_go: GoneLetGo::None } => format!("gone at {at:.3} (no let-go)"),
        Fate::Gone { at, after_let_go: GoneLetGo::UnknownOlderThanRing } => {
            format!("gone at {at:.3} (let-go unknown (older than the ring))")
        }
        Fate::LetGo { at, path } => format!("let go by {path} at {at:.3}, not yet released"),
        Fate::Live { .. } => {
            if shared {
                return "live, shared record buffer".to_string();
            }
            match holder {
                Some(HolderReport::InState { list: hl, serial: hs }) => {
                    if *hl == list && *hs == serial {
                        "live, held by this recording".to_string()
                    } else {
                        format!("live, held by list {hl:#x} recording {hs} (not this recording)")
                    }
                }
                Some(HolderReport::Free { at }) => format!("live, free since {at:.3}"),
                Some(HolderReport::Retired { list: hl, serial: hs, rule, at, in_flight_at_retire }) => {
                    let inflight = if *in_flight_at_retire { ", in_flight_at_retire" } else { "" };
                    format!("live, retired by '{rule}' at {at:.3} (list {hl:#x} recording {hs}{inflight})")
                }
                Some(HolderReport::LetGo { at, path }) => {
                    format!("let go by {path} at {at:.3}, not yet released")
                }
                None => "live".to_string(),
            }
        }
        Fate::NotKept => {
            if shared {
                "live, shared record buffer (not kept in the history)".to_string()
            } else {
                "not kept in the history".to_string()
            }
        }
    }
}

fn format_buf(
    buf: &super::super::dred::BufRef,
    res: &ResolvedBuf,
    list: usize,
    serial: u64,
) -> String {
    use super::super::gpu_history::Fate;
    if buf.ptr == 0 && buf.id == 0 && buf.va == 0 {
        return "none".to_string();
    }
    let (start, len) = if buf.va != 0 {
        (buf.va, buf.len)
    } else if let Fate::Live { va, size } = res.fate {
        (va, size)
    } else {
        (0, 0)
    };
    let end = start.saturating_add(len);
    let fate_str = format_buf_fate(buf.shared, &res.fate, res.holder.as_ref(), list, serial);
    format!("#{} {start:#x}..{end:#x} {fate_str}", res.id)
}

fn format_types(mask: u16) -> String {
    let mut v = Vec::new();
    for b in 0..=12u16 {
        if mask & (1 << b) != 0 {
            v.push(b.to_string());
        }
    }
    if mask & (1 << 15) != 0 {
        v.push(">12".to_string());
    }
    format!("[{}]", v.join(", "))
}

fn format_addr(addr: &[(u64, super::super::dred::AddrClass)]) -> String {
    use super::super::dred::AddrClass;
    let items: Vec<String> = addr
        .iter()
        .map(|(v, c)| match c {
            AddrClass::Zero => format!("({v:#x}, zero)"),
            AddrClass::TitleVa(Some(pc)) => format!("({v:#x}, title-va->{pc:#x})"),
            AddrClass::TitleVa(None) => format!("({v:#x}, title-va->unmapped)"),
            AddrClass::PcLive => format!("({v:#x}, pc-live)"),
            AddrClass::Unknown => format!("({v:#x}, unknown)"),
            AddrClass::Unread => "(unread)".to_string(),
        })
        .collect();
    format!("[{}]", items.join(", "))
}

fn format_short_fate(fate: &super::super::gpu_history::Fate) -> String {
    use super::super::gpu_history::{Fate, GoneLetGo};
    match fate {
        Fate::Live { .. } => "live".to_string(),
        Fate::LetGo { at, path } => format!("let go by {path} at {at:.3}"),
        Fate::Gone { at, after_let_go: GoneLetGo::By { at: lg_at, path } } => {
            format!("gone at {at:.3} (let go by {path} at {lg_at:.3})")
        }
        Fate::Gone { at, after_let_go: GoneLetGo::None } => format!("gone at {at:.3}"),
        Fate::Gone { at, after_let_go: GoneLetGo::UnknownOlderThanRing } => {
            format!("gone at {at:.3} (let-go unknown (older than the ring))")
        }
        Fate::NotKept => "not kept".to_string(),
    }
}

fn format_va_covers(covers: &[VaCover]) -> String {
    if covers.is_empty() {
        return String::new();
    }
    let entries: Vec<String> = covers
        .iter()
        .map(|c| {
            if c.hits.is_empty() {
                format!("{} {:#x}: none", c.label, c.va)
            } else {
                let objs: Vec<String> = c
                    .hits
                    .iter()
                    .map(|(id, what, start, size, fate)| {
                        format!(
                            "#{id} {what} {start:#x}..{:#x} {}",
                            start.saturating_add(*size),
                            format_short_fate(fate),
                        )
                    })
                    .collect();
                format!("{} {:#x}: [{}]", c.label, c.va, objs.join(", "))
            }
        })
        .collect();
    format!("; va_cover [{}]", entries.join("; "))
}

/// Format one `EI op` line for the device-removal DRED report (pure over `note` and `resolved`).
pub(super) fn ei_line(
    op: usize,
    done: usize,
    note: &super::super::dred::EiNote,
    resolved: &ResolvedEiNote,
) -> String {
    let pos = if op == done { " (at DRED's position)" } else { "" };
    let stale = if note.cpu_stale { " (CPU copy may be stale)" } else { "" };
    let split = match note.split_chain {
        Some(meta) => {
            let ord_s = if meta.ei_ord != 0 {
                format!(" ei_ord={}", meta.ei_ord)
            } else {
                String::new()
            };
            format!(
                "; split cs {:016x} pieces={} rounds={} has_whole={}{ord_s}",
                meta.cs_hash, meta.pieces, meta.rounds, meta.has_whole,
            )
        }
        None => String::new(),
    };
    format!(
        "DRED: … EI op {op}{pos}: {} recording {} sig {:#x} stride {} types {} max {} k {}; args {}; count {}; scratch {}; records {}; src {:#x} count_va {:#x} consts {:#x} fb {:#x}; addr {}{stale}{}{split}",
        note.kind,
        note.serial,
        note.sig,
        note.stride,
        format_types(note.types),
        note.max,
        note.k,
        format_buf(&note.args, &resolved.args, resolved.list, note.serial),
        format_buf(&note.count, &resolved.count, resolved.list, note.serial),
        format_buf(&note.scratch, &resolved.scratch, resolved.list, note.serial),
        format_buf(&note.records, &resolved.records, resolved.list, note.serial),
        note.src_va,
        note.count_va,
        note.consts_va,
        note.fb_va,
        format_addr(&note.addr),
        format_va_covers(&resolved.va_covers),
    )
}

/// Execution progress of a probe's arguments or records group relative to DRED's `done` count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GroupDone {
    Done,
    NotDone,
    Inside,
    Unknown,
}

fn classify_group(stamp: usize, ops: u8, done: usize) -> GroupDone {
    if ops == 0 {
        return GroupDone::Unknown;
    }
    let start = stamp.saturating_add(1).saturating_sub(ops as usize);
    if stamp < done {
        GroupDone::Done
    } else if done >= start {
        GroupDone::Inside
    } else {
        GroupDone::NotDone
    }
}

fn last_op_before_no_ei(history: &[i32], limit: usize, target: i32) -> Option<usize> {
    let ei = D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0;
    for i in (0..limit.min(history.len())).rev() {
        if history[i] == target {
            return Some(i);
        }
        if history[i] == ei {
            return None;
        }
    }
    None
}

fn first_op_after_no_ei(history: &[i32], start: usize, target: i32) -> Option<usize> {
    let ei = D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0;
    for (i, &op) in history.iter().enumerate().skip(start) {
        if op == target {
            return Some(i);
        }
        if op == ei {
            return None;
        }
    }
    None
}

fn last_ei_before(history: &[i32], limit: usize) -> Option<usize> {
    let ei = D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0;
    (0..limit.min(history.len())).rev().find(|&i| history[i] == ei)
}

/// Locate the arguments and records probe groups for `op` in `history` by their
/// `WriteBufferImmediate` (op 26) stamps and classify them against DRED's `done` count.
pub(super) fn probe_groups(
    history: &[i32],
    op: usize,
    compute: bool,
    k: u32,
    p: &super::super::dred::probe::Probe,
    done: usize,
) -> (GroupDone, GroupDone) {
    if k > 0 {
        let args = if op <= done { GroupDone::Done } else { GroupDone::Unknown };
        return (args, GroupDone::Unknown);
    }
    let stamp_op = D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE.0;
    let recs_stamp = if p.rec_ops > 0 {
        if compute {
            first_op_after_no_ei(history, op.saturating_add(1), stamp_op)
        } else {
            last_op_before_no_ei(history, op, stamp_op)
        }
    } else {
        None
    };
    let recs = recs_stamp.map_or(GroupDone::Unknown, |s| classify_group(s, p.rec_ops, done));
    let compute_op = if compute {
        Some(op)
    } else {
        recs_stamp.and_then(|s| last_ei_before(history, s))
    };
    let args_stamp = compute_op.and_then(|c| last_op_before_no_ei(history, c, stamp_op));
    let args = args_stamp.map_or(GroupDone::Unknown, |s| classify_group(s, p.arg_ops, done));
    (args, recs)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupJudge {
    Judged,
    Overwritten(u32),
    Predicated,
    NotWritten,
    NotRecorded,
    NotReached(GroupDone),
}

fn field_is_not_written<T>(f: super::super::dred::probe::Field<T>) -> Option<bool> {
    use super::super::dred::probe::Field;
    match f {
        Field::NotRecorded => None,
        Field::NotWritten => Some(true),
        Field::Partly(_) | Field::Value(_) => Some(false),
    }
}

fn all_recorded_not_written(fields: &[Option<bool>]) -> bool {
    let mut any = false;
    for f in fields.iter().copied().flatten() {
        any = true;
        if !f {
            return false;
        }
    }
    any
}

fn judge_group(
    group: GroupDone,
    recorded_mask: u32,
    stamp_bit: u32,
    stamp: super::super::dred::probe::Field<u32>,
    fields_all_not_written: bool,
    seq: u64,
    predicated: bool,
) -> GroupJudge {
    use super::super::dred::probe::Field;
    if group != GroupDone::Done {
        return GroupJudge::NotReached(group);
    }
    if recorded_mask & stamp_bit == 0 {
        return GroupJudge::NotRecorded;
    }
    match stamp {
        Field::NotRecorded => GroupJudge::NotRecorded,
        Field::Value(s) if s != seq as u32 => GroupJudge::Overwritten(s),
        Field::Value(_) => {
            if predicated && fields_all_not_written {
                GroupJudge::Predicated
            } else {
                GroupJudge::Judged
            }
        }
        Field::NotWritten | Field::Partly(_) => {
            if predicated && fields_all_not_written {
                GroupJudge::Predicated
            } else {
                GroupJudge::NotWritten
            }
        }
    }
}

fn judge_args(
    group: GroupDone,
    p: &super::super::dred::probe::Probe,
    d: &super::super::dred::probe::Decoded,
) -> GroupJudge {
    use super::super::dred::probe::{CMDS, R_ARGS_STAMP};
    let mut flags = [None; 1 + 3 * CMDS];
    flags[0] = field_is_not_written(d.count);
    for i in 0..CMDS {
        flags[1 + 3 * i] = field_is_not_written(d.title[i]);
        flags[2 + 3 * i] = field_is_not_written(d.compute[i]);
        flags[3 + 3 * i] = field_is_not_written(d.mesh[i]);
    }
    judge_group(
        group,
        d.recorded,
        R_ARGS_STAMP,
        d.args_stamp,
        all_recorded_not_written(&flags),
        p.seq,
        p.predicated,
    )
}

fn judge_recs(
    group: GroupDone,
    p: &super::super::dred::probe::Probe,
    d: &super::super::dred::probe::Decoded,
) -> GroupJudge {
    use super::super::dred::probe::R_RECS_STAMP;
    let flags = [
        field_is_not_written(d.rec0),
        field_is_not_written(d.prims),
        field_is_not_written(d.recl),
        field_is_not_written(d.reccap),
    ];
    judge_group(
        group,
        d.recorded,
        R_RECS_STAMP,
        d.recs_stamp,
        all_recorded_not_written(&flags),
        p.seq,
        p.predicated,
    )
}

fn group_word(g: GroupDone) -> &'static str {
    match g {
        GroupDone::Done => "done",
        GroupDone::NotDone => "not done",
        GroupDone::Inside => "inside",
        GroupDone::Unknown => "unknown",
    }
}

fn group_note(g: GroupDone, seq: u64, which: &str) -> String {
    match g {
        GroupDone::Done => String::new(),
        GroupDone::NotDone => " (not reached in this submit: may be an earlier submit's)".to_string(),
        GroupDone::Inside => format!(" (DRED's position is inside probe #{seq}'s {which} copies)"),
        GroupDone::Unknown => " (not located)".to_string(),
    }
}

/// Pure verdict over a decoded probe slot and its DRED group states.
pub(super) fn probe_verdict(
    p: &super::super::dred::probe::Probe,
    d: &super::super::dred::probe::Decoded,
    groups: (GroupDone, GroupDone),
    k: u32,
) -> String {
    use super::super::dred::probe::{self, Field, CMDS};

    let args_j = judge_args(groups.0, p, d);
    match args_j {
        GroupJudge::Overwritten(x) => {
            return format!("OVERWRITTEN (stamp {x:#x}: a resubmitted older recording wrote this slot)");
        }
        GroupJudge::Predicated => {
            return "PREDICATED (the copies and the EI were skipped)".to_string();
        }
        GroupJudge::NotWritten => {
            return "NOT WRITTEN (DRED counts the group done; the GPU's writes are not in memory)".to_string();
        }
        GroupJudge::NotReached(g) => {
            return format!("NO VERDICT (the arguments group is {} in this submit)", group_word(g));
        }
        GroupJudge::NotRecorded => {
            return "NO VERDICT (the arguments group is unknown in this submit)".to_string();
        }
        GroupJudge::Judged => {}
    }

    let recs_j = if k == 0 {
        judge_recs(groups.1, p, d)
    } else {
        GroupJudge::NotReached(GroupDone::Unknown)
    };

    let mut parts: Vec<String> = Vec::new();
    if k == 0 {
        match recs_j {
            GroupJudge::Overwritten(x) => {
                parts.push(format!("OVERWRITTEN (stamp {x:#x}: a resubmitted older recording wrote this slot)"));
            }
            GroupJudge::Predicated => {
                parts.push("PREDICATED (the copies and the EI were skipped)".to_string());
            }
            GroupJudge::NotWritten => {
                parts.push("NOT WRITTEN (DRED counts the group done; the GPU's writes are not in memory)".to_string());
            }
            GroupJudge::Judged | GroupJudge::NotRecorded | GroupJudge::NotReached(_) => {}
        }
    }

    let mut oob = false;
    for i in 0..CMDS {
        let cmd_k = p.cmds[i];
        if cmd_k == u32::MAX {
            continue;
        }
        if let Field::Value([cx, cy, cz]) = d.compute[i] {
            if cx > p.cap || cy != 1 || cz != 1 {
                oob = true;
                parts.push(format!("ARGS OUT OF BOUNDS (cmd {cmd_k}: compute ({cx},{cy},{cz}) vs cap {})", p.cap));
            }
            if let Field::Value(m) = d.mesh[i] {
                if p.vertices == 0 {
                    if cx.checked_mul(p.split) != Some(m[0]) || m[1] != 1 || m[2] != 1 {
                        oob = true;
                        parts.push(format!(
                            "ARGS OUT OF BOUNDS (cmd {cmd_k}: mesh ({},{},{}) != ({}*{},1,1))",
                            m[0], m[1], m[2], cx, p.split
                        ));
                    }
                } else if m != [p.vertices, cx, 0, 0] {
                    oob = true;
                    parts.push(format!(
                        "ARGS OUT OF BOUNDS (cmd {cmd_k}: draw ({},{},{},{}) != ({},{cx},0,0))",
                        m[0], m[1], m[2], m[3], p.vertices
                    ));
                }
            }
        }
    }

    let mut scale_mismatch = false;
    let count_live = if p.has_count {
        match d.count {
            Field::Value(c) => Some(Some(p.max.min(c))),
            _ => {
                parts.push("count not seen".to_string());
                None
            }
        }
    } else {
        Some(None)
    };
    if let Some(live_lim) = count_live {
        for i in 0..CMDS {
            let cmd_k = p.cmds[i];
            if cmd_k == u32::MAX {
                continue;
            }
            let live = live_lim.map_or(true, |lim| cmd_k < lim);
            if let (Field::Value(t), Field::Value([cx, _, _])) = (d.title[i], d.compute[i]) {
                let e = probe::expected_groups(t, p.cap, live);
                if e != cx {
                    scale_mismatch = true;
                    parts.push(format!("SCALE MISMATCH (scaled {cx}, the shader's formula gives {e})"));
                }
            }
        }
    }

    let live_lim = count_live.flatten();
    for i in 0..CMDS {
        let cmd_k = p.cmds[i];
        if cmd_k == u32::MAX {
            continue;
        }
        let live = live_lim.map_or(true, |lim| cmd_k < lim);
        if live {
            if let Field::Value([x, y, z]) = d.title[i] {
                let prod = (x as u128) * (y as u128) * (z as u128);
                if prod > p.cap as u128 {
                    parts.push(format!("CLAMPED (title asked for {prod} groups, {} kept)", p.cap));
                }
            }
        }
    }

    let n0 = if p.cmds[0] == 0 {
        if let Field::Value([cx, _, _]) = d.compute[0] { Some(cx) } else { None }
    } else {
        None
    };
    if let (Some(g), Some(n0)) = (p.cpu_groups, n0) {
        let nc = probe::expected_groups(g, p.cap, true);
        if nc != n0 {
            if p.last != u32::MAX {
                parts.push(format!("the CPU read {nc} groups, the GPU {n0}: record {} is not the last", p.last));
            } else {
                parts.push(format!("the CPU read {nc} groups, the GPU {n0}: no last record was copied"));
            }
        }
    }
    if n0 == Some(0) {
        parts.push("no groups".to_string());
    }

    if k == 0 && recs_j == GroupJudge::Judged {
        if let Some(n0) = n0 {
            let mut check_hdr = |idx: u32, hdr: Field<[u32; 4]>| {
                if idx < n0 {
                    if let Field::Value([v, pr, _, _]) = hdr {
                        if v > p.max_vertices || pr > p.max_primitives {
                            parts.push(format!(
                                "HEADER OVER DECLARED LIMITS (GS_ALLOC_REQ asked {v}/{pr}, declared {}/{}; exports are bounded, the mesh pass clamps)",
                                p.max_vertices, p.max_primitives
                            ));
                        }
                    }
                }
            };
            check_hdr(0, d.rec0);
            if p.last != u32::MAX && p.last != 0 {
                check_hdr(p.last, d.recl);
            }
            if p.cap > 0 {
                let cap_last = p.cap - 1;
                if cap_last != 0 && cap_last != p.last {
                    check_hdr(cap_last, d.reccap);
                }
            }
        }
    }

    let any_arg_value = (0..CMDS).any(|i| {
        p.cmds[i] != u32::MAX
            && (matches!(d.title[i], Field::Value(_))
                || matches!(d.compute[i], Field::Value(_))
                || matches!(d.mesh[i], Field::Value(_)))
    });

    if !oob && !scale_mismatch {
        if !any_arg_value {
            parts.push("NO VERDICT (arguments stamp written, no argument field seen)".to_string());
        } else if k == 0 && recs_j == GroupJudge::Judged && matches!(d.rec0, Field::Value(_)) {
            if n0 == Some(0) {
                parts.push("SANE (0 groups: compute and pass-through launched no work for command 0; record bytes are from an earlier draw)".to_string());
            } else {
                parts.push("SANE (groups within cap, records written by this draw: the pass-through reads only clamped records; look at the compute pass's and pixel shader's root arguments, descriptors and title memory, or residency)".to_string());
            }
        } else {
            let reason = if k > 0 {
                format!("records not probed for command {k}")
            } else {
                match recs_j {
                    GroupJudge::NotReached(GroupDone::NotDone) => "records group not done".to_string(),
                    GroupJudge::NotReached(GroupDone::Inside) => "DRED inside records group".to_string(),
                    GroupJudge::NotReached(GroupDone::Unknown) => "records group not located".to_string(),
                    GroupJudge::NotReached(GroupDone::Done) => "records group not judged".to_string(),
                    GroupJudge::Overwritten(_) => "records overwritten".to_string(),
                    GroupJudge::Predicated => "records predicated".to_string(),
                    GroupJudge::NotWritten => "records not written".to_string(),
                    GroupJudge::NotRecorded => "records not recorded".to_string(),
                    GroupJudge::Judged => match d.rec0 {
                        Field::NotRecorded => "record 0 not recorded".to_string(),
                        Field::NotWritten => "record 0 not written".to_string(),
                        Field::Partly(_) => "record 0 partly written".to_string(),
                        Field::Value(_) => "record 0 missing".to_string(),
                    },
                }
            };
            parts.push(format!("ARGS SANE, RECORDS NOT SEEN ({reason})"));
        }
    }

    parts.join("; ")
}

fn fmt_record_hdr(f: super::super::dred::probe::Field<[u32; 4]>, p: &super::super::dred::probe::Probe) -> String {
    use super::super::dred::probe::Field;
    match f {
        Field::NotRecorded => "none".to_string(),
        Field::NotWritten => "[not written]".to_string(),
        Field::Partly([v, pr, s2, s3]) => {
            format!("[partly vtx {v} of {}, prim {pr} of {}, {s2:#x}, {s3:#x}]", p.max_vertices, p.max_primitives)
        }
        Field::Value([v, pr, s2, s3]) => {
            format!("[vtx {v} of {}, prim {pr} of {}, {s2:#x}, {s3:#x}]", p.max_vertices, p.max_primitives)
        }
    }
}

fn fmt_prims(
    f: super::super::dred::probe::Field<[u32; 4]>,
    p: &super::super::dred::probe::Probe,
    nv_clamped: Option<u32>,
) -> String {
    use super::super::dred::probe::{Field, NOT_WRITTEN};
    let n = (p.max_primitives as usize).min(4);
    match f {
        Field::NotRecorded => "prims none".to_string(),
        Field::NotWritten => "prims [not written]".to_string(),
        Field::Value(words) | Field::Partly(words) => {
            let items: Vec<String> = words[..n]
                .iter()
                .map(|&w| {
                    if w == NOT_WRITTEN {
                        "not written".to_string()
                    } else {
                        let a = w & 0x1FF;
                        let b = (w >> 10) & 0x1FF;
                        let c = (w >> 20) & 0x1FF;
                        let null = (w >> 31) != 0;
                        let bad = nv_clamped.is_some_and(|nv| a >= nv || b >= nv || c >= nv);
                        format!(
                            "({a},{b},{c}){}{}",
                            if null { " null" } else { "" },
                            if bad { " bad" } else { "" },
                        )
                    }
                })
                .collect();
            let prefix = if matches!(f, Field::Partly(_)) { "partly " } else { "" };
            format!("prims [{prefix}{}]", items.join(" "))
        }
    }
}

/// Format one `EI probe` line for the device-removal DRED report (pure over `read`, `p`, `groups`).
pub(super) fn probe_line(
    op: usize,
    done: usize,
    note: &super::super::dred::EiNote,
    p: &super::super::dred::probe::Probe,
    read: &super::super::dred::probe::SlotRead,
    head: u64,
    groups: (GroupDone, GroupDone),
) -> String {
    let pos = if op == done { " (at DRED's position)" } else { "" };
    probe_line_with_label(&format!("for op {op}{pos}"), note, p, read, head, groups)
}

fn probe_line_with_label(
    label: &str,
    note: &super::super::dred::EiNote,
    p: &super::super::dred::probe::Probe,
    read: &super::super::dred::probe::SlotRead,
    head: u64,
    groups: (GroupDone, GroupDone),
) -> String {
    use super::super::dred::probe::{self, Field, SlotRead, CMDS};

    let slot = probe::slot_of(p.seq);
    let since = head.saturating_sub(p.seq);
    let pred = if p.predicated { "; predicated" } else { "" };
    let args_hdr = format!("args {}{}", group_word(groups.0), group_note(groups.0, p.seq, "arg"));
    let recs_hdr = if note.k == 0 {
        format!("records (of command 0) {}{}", group_word(groups.1), group_note(groups.1, p.seq, "record"))
    } else {
        format!("records not probed for command {}", note.k)
    };
    let prefix = format!(
        "DRED: … EI probe #{} {label} (k {}; slot {slot}, {since} probes since; {args_hdr}, {recs_hdr}{pred}):",
        p.seq, note.k,
    );

    let bytes = match read {
        SlotRead::Reused { seq_now } => return format!("{prefix} slot reused by probe #{seq_now}: data lost"),
        SlotRead::Rewriting => return format!("{prefix} slot being rewritten"),
        SlotRead::Lost { magic } => return format!("{prefix} ring pages lost after the removal (magic {magic:#x})"),
        SlotRead::Unreadable => return format!("{prefix} ring not readable after the removal"),
        SlotRead::NoRing => return format!("{prefix} no ring"),
        SlotRead::Bytes(b) => b,
    };

    let d = probe::decode(bytes, p);
    let args_j = judge_args(groups.0, p, &d);
    let n0 = if args_j == GroupJudge::Judged && p.cmds[0] == 0 {
        if let Field::Value([cx, _, _]) = d.compute[0] { Some(cx) } else { None }
    } else {
        None
    };

    let count_s = if !p.has_count {
        "count none".to_string()
    } else {
        match d.count {
            Field::NotRecorded => "count none".to_string(),
            Field::NotWritten => "count not written".to_string(),
            Field::Partly(v) => format!("count partly {v:#x}"),
            Field::Value(v) => format!("count {v} (live {})", p.max.min(v)),
        }
    };

    let mut cmd_parts: Vec<String> = Vec::new();
    for i in 0..CMDS {
        let cmd_k = p.cmds[i];
        if cmd_k == u32::MAX {
            continue;
        }
        let title_s = match d.title[i] {
            Field::NotRecorded => "none".to_string(),
            Field::NotWritten => "not written".to_string(),
            Field::Partly([x, y, z]) => format!("partly ({x},{y},{z})"),
            Field::Value([x, y, z]) => format!("({x},{y},{z}) = {}", (x as u128) * (y as u128) * (z as u128)),
        };
        let cpu_s = if cmd_k == 0 {
            match p.cpu_groups {
                Some([x, y, z]) => format!(" cpu ({x},{y},{z}){}", if p.cpu_stale { " stale" } else { "" }),
                None => " cpu unread".to_string(),
            }
        } else {
            String::new()
        };
        let comp_s = match d.compute[i] {
            Field::NotRecorded => "none".to_string(),
            Field::NotWritten => "not written".to_string(),
            Field::Partly([x, y, z]) => format!("partly ({x},{y},{z})"),
            Field::Value([x, y, z]) => format!("({x},{y},{z})"),
        };
        let mesh_s = if p.vertices == 0 {
            match d.mesh[i] {
                Field::NotRecorded => "mesh none".to_string(),
                Field::NotWritten => "mesh not written".to_string(),
                Field::Partly([x, y, z, _]) => format!("mesh partly ({x},{y},{z})"),
                Field::Value([x, y, z, _]) => format!("mesh ({x},{y},{z})"),
            }
        } else {
            match d.mesh[i] {
                Field::NotRecorded => "draw none".to_string(),
                Field::NotWritten => "draw not written".to_string(),
                Field::Partly([v, inst, s, si]) => format!("draw partly ({v},{inst},{s},{si})"),
                Field::Value([v, inst, s, si]) => format!("draw ({v},{inst},{s},{si})"),
            }
        };
        cmd_parts.push(format!("cmd {cmd_k}: title {title_s}{cpu_s} -> compute {comp_s} {mesh_s}"));
    }

    let not_this_draw = |idx: u32| -> &'static str {
        if n0.is_some_and(|n| idx >= n) { " (not this draw's)" } else { "" }
    };
    let nv_clamped = match d.rec0 {
        Field::Value([v, _, _, _]) => Some(v.min(p.max_vertices)),
        _ => None,
    };
    let rec0_s = format!(
        "record 0{} {} {}",
        not_this_draw(0),
        fmt_record_hdr(d.rec0, p),
        fmt_prims(d.prims, p, nv_clamped),
    );
    let recl_s = if p.last == u32::MAX {
        "record last none".to_string()
    } else {
        format!("record {}{} {}", p.last, not_this_draw(p.last), fmt_record_hdr(d.recl, p))
    };
    let reccap_s = if p.cap == 0 {
        "record cap-1 none".to_string()
    } else {
        let idx = p.cap - 1;
        format!("record {idx}{} {}", not_this_draw(idx), fmt_record_hdr(d.reccap, p))
    };
    let verdict = probe_verdict(p, &d, groups, note.k);
    let mesh_s = if d.recorded & probe::R_MESH_STAMP != 0 {
        if groups.0 == GroupDone::NotDone {
            "; mesh not done".to_string()
        } else {
            match d.mesh_stamp {
                Field::Value(s) if s == p.seq as u32 => "; mesh done".to_string(),
                Field::Value(s) => format!("; mesh OVERWRITTEN (stamp {s:#x})"),
                Field::NotWritten | Field::Partly(_) => "; mesh not done".to_string(),
                Field::NotRecorded => String::new(),
            }
        }
    } else {
        String::new()
    };

    format!(
        "{prefix} cap {} groups (region {} B / record {} B, split {}); {count_s}; {}; {rec0_s}; {recl_s}; {reccap_s}{mesh_s}; verdict: {verdict}",
        p.cap,
        p.region,
        p.record_bytes,
        p.split,
        cmd_parts.join("; "),
    )
}

fn marker_state_tag(state: super::super::submit_markers::MarkerState) -> String {
    use super::super::submit_markers::MarkerState;
    match state {
        MarkerState::Observed { in_seen, out_seen } => format!(
            "IN={} OUT={}",
            if in_seen { "yes" } else { "no" },
            if out_seen { "yes" } else { "no" },
        ),
        MarkerState::SlotReused { by } => format!("slot reused by #{by}"),
        MarkerState::RingUnavailable => "marker ring unreadable".to_string(),
        MarkerState::Ambiguous => "ambiguous".to_string(),
        MarkerState::Unmarked => "unmarked".to_string(),
    }
}

/// Infer `(args_done, recs_done)` for a single-execution recording when DRED has no breadcrumbs.
/// Never called for resubmitted/ambiguous recordings (`item.ambiguous.is_some()`).
fn no_breadcrumb_groups(
    marker_state: super::super::submit_markers::MarkerState,
    note_k: u32,
    p: &super::super::dred::probe::Probe,
    read: &super::super::dred::probe::SlotRead,
) -> (GroupDone, GroupDone) {
    use super::super::dred::probe::{self, Field, SlotRead};
    use super::super::submit_markers::MarkerState;

    let SlotRead::Bytes(bytes) = read else {
        return (GroupDone::Unknown, GroupDone::Unknown);
    };
    if matches!(marker_state, MarkerState::Observed { in_seen: false, out_seen: false }) {
        return (GroupDone::NotDone, GroupDone::NotDone);
    }
    let d = probe::decode(bytes, p);
    let out_seen = matches!(marker_state, MarkerState::Observed { out_seen: true, .. });
    let args = if matches!(d.args_stamp, Field::Value(_)) || out_seen {
        GroupDone::Done
    } else {
        GroupDone::NotDone
    };
    let recs = if note_k == 0 && p.rec_ops > 0 {
        if matches!(d.recs_stamp, Field::Value(_)) || out_seen {
            GroupDone::Done
        } else {
            GroupDone::NotDone
        }
    } else {
        GroupDone::Unknown
    };
    (args, recs)
}

/// Observed GPU completion stage of one probed two-pass EI from its readback slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProbeStage {
    MeshDone,
    MeshPending { mesh_stamp_recorded: bool },
    ComputePending,
    ArgsPending,
    Overwritten(u32),
    Unavailable(&'static str),
}

pub(super) fn classify_probe_stage(
    p: &super::super::dred::probe::Probe,
    read: &super::super::dred::probe::SlotRead,
) -> ProbeStage {
    use super::super::dred::probe::{self, Field, SlotRead, R_MESH_STAMP};

    let bytes = match read {
        SlotRead::Bytes(b) => b,
        SlotRead::Reused { .. } => return ProbeStage::Unavailable("slot reused"),
        SlotRead::Rewriting => return ProbeStage::Unavailable("slot rewriting"),
        SlotRead::Lost { .. } => return ProbeStage::Unavailable("ring lost"),
        SlotRead::Unreadable => return ProbeStage::Unavailable("ring unreadable"),
        SlotRead::NoRing => return ProbeStage::Unavailable("no ring"),
    };
    let d = probe::decode(bytes, p);
    let want = p.seq as u32;
    for stamp in [d.mesh_stamp, d.recs_stamp, d.args_stamp] {
        if let Field::Value(s) = stamp {
            if s != want {
                return ProbeStage::Overwritten(s);
            }
        }
    }
    if d.mesh_stamp == Field::Value(want) {
        return ProbeStage::MeshDone;
    }
    if d.recs_stamp == Field::Value(want) {
        return ProbeStage::MeshPending {
            mesh_stamp_recorded: (d.recorded & R_MESH_STAMP) != 0,
        };
    }
    if d.args_stamp == Field::Value(want) {
        return ProbeStage::ComputePending;
    }
    ProbeStage::ArgsPending
}

/// Pick `(last_stamped_idx, first_unstamped_idx)` over an `IN=yes OUT=no` list's ordered probes:
/// - `last_stamped`: highest index with `ProbeStage::MeshDone`
/// - `first_unstamped`: lowest index whose stage is not `ProbeStage::MeshDone`
pub(super) fn select_ei_boundary(stages: &[ProbeStage]) -> (Option<usize>, Option<usize>) {
    let last_stamped = stages.iter().rposition(|&s| s == ProbeStage::MeshDone);
    let first_unstamped = stages.iter().position(|&s| s != ProbeStage::MeshDone);
    (last_stamped, first_unstamped)
}

fn format_stage_pass(p: &super::super::dred::probe::Probe, stage: ProbeStage) -> String {
    let pass_kind = if p.vertices > 0 { "two-pass vertex" } else { "two-pass mesh" };
    match stage {
        ProbeStage::MeshDone => format!("{pass_kind} done"),
        ProbeStage::MeshPending { mesh_stamp_recorded } => {
            let tail = if mesh_stamp_recorded {
                "args done, recs done, mesh not done"
            } else {
                "args done, recs done, mesh stamp not recorded"
            };
            if p.max > 1 {
                format!("{pass_kind} (or cmd 1..{}) [{tail}]", p.max)
            } else {
                format!("{pass_kind} [{tail}]")
            }
        }
        ProbeStage::ComputePending => "two-pass compute [args done, recs not done]".to_string(),
        ProbeStage::ArgsPending => "before/in args probe [args not done]".to_string(),
        ProbeStage::Overwritten(s) => format!("overwritten (stamp {s:#x})"),
        ProbeStage::Unavailable(why) => format!("unknown ({why})"),
    }
}

fn format_boundary_entry(
    item: &super::super::submit_markers::UnfinishedEiProbe,
    p: &super::super::dred::probe::Probe,
    stage: ProbeStage,
) -> String {
    let pass = format_stage_pass(p, stage);
    let label = item.note.pso_label.as_deref().unwrap_or("unlabelled");
    let root = item.note.root_args.as_deref().unwrap_or("none");
    let heaps = if item.note.heaps != [0, 0] {
        format!("; heaps=[view={:#x}, sampler={:#x}]", item.note.heaps[0], item.note.heaps[1])
    } else {
        String::new()
    };
    format!(
        "EI {}/{} (probe #{}) pass={pass}; pso title={:#x} mesh={:#x} compute={:#x} ({label}); root_args=[{root}]{heaps}",
        item.ordinal,
        item.total_in_list,
        p.seq,
        item.note.title_pso,
        item.note.mesh_pso,
        item.note.compute_pso,
    )
}

type SuspectListKey = (usize, u64, usize, u32);

struct SuspectListTrack<'a> {
    key: SuspectListKey,
    ambiguous: Option<&'static str>,
    probes_seen: usize,
    entries: Vec<(&'a super::super::submit_markers::UnfinishedEiProbe, super::super::dred::probe::Probe, ProbeStage)>,
}

fn push_ambiguous_suspect<'a>(
    suspect_tracks: &mut Vec<SuspectListTrack<'a>>,
    item: &'a super::super::submit_markers::UnfinishedEiProbe,
    reason: &'static str,
) {
    let key = (item.queue, item.submit_seq, item.list, item.serial);
    if !suspect_tracks.iter().any(|t| t.key == key) {
        suspect_tracks.push(SuspectListTrack {
            key,
            ambiguous: Some(reason),
            probes_seen: item.probes_seen_in_list,
            entries: Vec::new(),
        });
    }
}

fn push_observed_suspect<'a>(
    suspect_tracks: &mut Vec<SuspectListTrack<'a>>,
    item: &'a super::super::submit_markers::UnfinishedEiProbe,
    p: super::super::dred::probe::Probe,
    stage: ProbeStage,
) {
    let key = (item.queue, item.submit_seq, item.list, item.serial);
    if let Some(track) = suspect_tracks.iter_mut().find(|t| t.key == key) {
        track.probes_seen = track.probes_seen.max(item.probes_seen_in_list);
        track.entries.push((item, p, stage));
    } else {
        suspect_tracks.push(SuspectListTrack {
            key,
            ambiguous: None,
            probes_seen: item.probes_seen_in_list,
            entries: vec![(item, p, stage)],
        });
    }
}

fn format_suspect_tracks(suspect_tracks: Vec<SuspectListTrack<'_>>) -> Vec<String> {
    let mut lines = Vec::with_capacity(suspect_tracks.len() * 3);
    for track in suspect_tracks {
        let (queue, submit_seq, list, serial) = track.key;
        if let Some(reason) = track.ambiguous {
            lines.push(format!(
                "DRED: … IN-without-OUT boundary on queue {queue:#x} submit #{submit_seq} list {list:#x} serial #{serial}: {reason}",
            ));
            continue;
        }
        let stages: Vec<ProbeStage> = track.entries.iter().map(|&(_, _, s)| s).collect();
        let stamped_count = stages.iter().filter(|&&s| s == ProbeStage::MeshDone).count();
        let total = track.entries.len();
        let probes_seen = track.probes_seen.max(total);
        let trunc = if probes_seen > total {
            format!(" ({total} of {probes_seen} EIs probed (tail dropped))")
        } else {
            String::new()
        };
        let (last_idx, first_idx) = select_ei_boundary(&stages);
        let non_mono = match (last_idx, first_idx) {
            (Some(l), Some(f)) if f < l => " (non-monotonic: unstamped before last stamped)",
            _ => "",
        };
        lines.push(format!(
            "DRED: … IN-without-OUT boundary on queue {queue:#x} submit #{submit_seq} list {list:#x} serial #{serial}: {stamped_count}/{total} mesh-stamped{trunc}{non_mono}",
        ));
        let last_s = match last_idx {
            Some(i) => {
                let (item, p, st) = &track.entries[i];
                format_boundary_entry(item, p, *st)
            }
            None => "none".to_string(),
        };
        let first_s = match first_idx {
            Some(i) => {
                let (item, p, st) = &track.entries[i];
                format_boundary_entry(item, p, *st)
            }
            None if probes_seen > total => format!(
                "unknown ({total} of {probes_seen} EIs probed (tail dropped): GPU may be in dropped EIs {}..={probes_seen})",
                total + 1,
            ),
            None => format!("none (all {total}/{total} probed EIs mesh-stamped)"),
        };
        lines.push(format!("DRED: …   last stamped: {last_s}"));
        lines.push(format!("DRED: …   first unstamped: {first_s}"));
    }
    lines
}

/// Format only the compact `IN-without-OUT` EI completion boundary summary (last mesh-stamped EI
/// and first unstamped EI, with pass, PSOs, root arguments, and console heaps) for unfinished
/// submits. Used when DRED already reported breadcrumbs so per-op lines are not duplicated.
pub(in super::super) fn format_ei_boundary_summary(
    probes: &[super::super::submit_markers::UnfinishedEiProbe],
    mut read_slot: impl FnMut(u64) -> super::super::dred::probe::SlotRead,
) -> Vec<String> {
    use super::super::submit_markers::MarkerState;

    if probes.is_empty() {
        return Vec::new();
    }
    let mut suspect_tracks: Vec<SuspectListTrack<'_>> = Vec::new();
    for item in probes {
        if !matches!(item.marker_state, MarkerState::Observed { in_seen: true, out_seen: false }) {
            continue;
        }
        let Some(p) = item.note.probe else { continue };
        if let Some(reason) = item.ambiguous {
            push_ambiguous_suspect(&mut suspect_tracks, item, reason);
            continue;
        }
        let read = read_slot(p.seq);
        let stage = classify_probe_stage(&p, &read);
        push_observed_suspect(&mut suspect_tracks, item, p, stage);
    }
    format_suspect_tracks(suspect_tracks)
}

/// Format EI probe verdicts for unfinished submits when DRED reported no breadcrumbs.
/// Recordings with an earlier execution or overlapped re-arm report `ambiguous (...)` and omit
/// verdicts so earlier-execution probe bytes are never attributed to a later execution.
/// For each `IN=yes OUT=no` list, also summarizes the completion boundary (last mesh-stamped EI
/// and first unstamped EI, with pass, pipeline IDs, and root arguments).
pub(in super::super) fn format_no_breadcrumb_ei_probes(
    probes: &[super::super::submit_markers::UnfinishedEiProbe],
    mut read_slot: impl FnMut(u64) -> super::super::dred::probe::SlotRead,
    head: u64,
) -> Vec<String> {
    use super::super::submit_markers::MarkerState;

    if probes.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::with_capacity(probes.len() + 4);
    lines.push(format!(
        "DRED: no breadcrumbs; checking {} probed EI(s) in unfinished submits (submit-markers):",
        probes.len(),
    ));

    let mut suspect_tracks: Vec<SuspectListTrack<'_>> = Vec::new();
    for item in probes {
        let Some(p) = item.note.probe else { continue };
        let loc = format!(
            "EI {}/{} on queue {:#x} submit #{} list {:#x} serial #{} [{}]",
            item.ordinal,
            item.total_in_list,
            item.queue,
            item.submit_seq,
            item.list,
            item.serial,
            marker_state_tag(item.marker_state),
        );
        let is_in_without_out = matches!(
            item.marker_state,
            MarkerState::Observed { in_seen: true, out_seen: false }
        );
        if let Some(reason) = item.ambiguous {
            lines.push(format!(
                "DRED: … EI probe #{} {loc} (k {}): {reason}",
                p.seq, item.note.k,
            ));
            if is_in_without_out {
                push_ambiguous_suspect(&mut suspect_tracks, item, reason);
            }
            continue;
        }
        let read = read_slot(p.seq);
        let groups = no_breadcrumb_groups(item.marker_state, item.note.k, &p, &read);
        lines.push(probe_line_with_label(&loc, &item.note, &p, &read, head, groups));
        if is_in_without_out {
            let stage = classify_probe_stage(&p, &read);
            push_observed_suspect(&mut suspect_tracks, item, p, stage);
        }
    }

    lines.extend(format_suspect_tracks(suspect_tracks));
    lines
}

/// Dispatch unfinished-submit EI reporting for both breadcrumb and no-breadcrumb removals:
/// - With breadcrumbs: emit only the compact `IN-without-OUT boundary` summary.
/// - Without breadcrumbs: emit per-probe verdicts plus the `IN-without-OUT boundary` summary.
pub(in super::super) fn format_unfinished_ei_report(
    probes: &[super::super::submit_markers::UnfinishedEiProbe],
    read_slot: impl FnMut(u64) -> super::super::dred::probe::SlotRead,
    head: u64,
    saw_breadcrumbs: bool,
) -> Vec<String> {
    if saw_breadcrumbs {
        format_ei_boundary_summary(probes, read_slot)
    } else {
        format_no_breadcrumb_ei_probes(probes, read_slot, head)
    }
}

fn format_compute_ei_entry(
    entry: &super::super::submit_markers::ComputeEiEntry,
    total: u32,
) -> String {
    format!(
        "EI #{}/{total}: kind={} pso={:#x} cs={:016x} pieces={} rounds={} has_whole={} max={} count_buf={} args_va={:#x}",
        entry.ord,
        entry.kind,
        entry.pso,
        entry.cs_hash,
        entry.pieces,
        entry.rounds,
        entry.has_whole,
        entry.max_count,
        entry.has_count_buf,
        entry.args_va,
    )
}

/// Format per-list compute / non-two-pass `ExecuteIndirect` WBI stamp progress for every
/// `IN=yes OUT=no` list (`UCL_DRED_EI=1` + `UCL_SUBMIT_MARKERS=1`), combining GPU `ei_ord`
/// stamps with decoded DRED breadcrumb `(round, piece)` attribution when available.
pub(super) fn format_unfinished_compute_ei_report(
    lists: &[super::super::submit_markers::UnfinishedComputeEiList],
    dred_splits: &HashMap<
        usize,
        (super::super::dred::SplitChainMeta, super::super::dred::SplitChainAt),
    >,
) -> Vec<String> {
    let mut lines = Vec::with_capacity(lists.len() * 3);
    for item in lists {
        let trunc = if (item.total_recorded as usize) > item.retained_count {
            format!(
                " ({} of {} EIs retained, cap {})",
                item.retained_count,
                item.total_recorded,
                super::super::submit_markers::MAX_COMPUTE_EIS_PER_LIST,
            )
        } else {
            String::new()
        };
        lines.push(format!(
            "DRED: … IN-without-OUT compute-EI stamp on queue {:#x} submit #{} list {:#x} serial #{}: last stamped ei_ord={}/{}{trunc}",
            item.queue,
            item.submit_seq,
            item.list,
            item.serial,
            item.stamped_ord,
            item.total_recorded,
        ));
        let dred_split = dred_splits.get(&item.list);
        let cur_line = if item.stamped_ord == 0 {
            "none (stopped before EI #1)".to_string()
        } else if let Some(ref e) = item.current {
            let mut s = format_compute_ei_entry(e, item.total_recorded);
            if let Some((meta, at)) = dred_split {
                if e.pieces > 0 && (meta.ei_ord == 0 || meta.ei_ord == e.ord) {
                    s.push_str(&format!("; DRED breadcrumb: {}", format_split_chain_at(meta, *at)));
                } else {
                    s.push_str(&format!(
                        "; DRED breadcrumb (different EI): {}",
                        format_split_chain_at(meta, *at),
                    ));
                }
            }
            s
        } else {
            format!(
                "EI #{}/{}: summary not retained (cap {})",
                item.stamped_ord,
                item.total_recorded,
                super::super::submit_markers::MAX_COMPUTE_EIS_PER_LIST,
            )
        };
        lines.push(format!("DRED: …   stamped: {cur_line}"));
        let next_line = if let Some(ref e) = item.next {
            format_compute_ei_entry(e, item.total_recorded)
        } else if item.stamped_ord >= item.total_recorded {
            format!("none (at/after last recorded compute EI #{})", item.total_recorded)
        } else {
            format!(
                "EI #{}/{}: summary not retained (cap {})",
                item.stamped_ord.saturating_add(1),
                item.total_recorded,
                super::super::submit_markers::MAX_COMPUTE_EIS_PER_LIST,
            )
        };
        lines.push(format!("DRED: …   next: {next_line}"));
    }
    lines
}

const MAX_ROOT_PARAMS_REPORT: usize = 16;
const MAX_TABLE_SLOTS_PEEK: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TableHeapInfo {
    pub(super) obj: usize,
    pub(super) generation: u64,
    pub(super) sampler: bool,
    pub(super) visible: bool,
    pub(super) shared: bool,
    pub(super) slot: u32,
    pub(super) total: u32,
    pub(super) unreadable: bool,
}

impl TableHeapInfo {
    fn from_peek(p: &super::super::console_heap::HeapTablePeek) -> Self {
        Self {
            obj: p.obj,
            generation: p.generation,
            sampler: p.sampler,
            visible: p.visible,
            shared: p.shared,
            slot: p.slot,
            total: p.total,
            unreadable: p.unreadable,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum HeapLookup {
    Found(TableHeapInfo),
    NotInHeap,
    Locked,
    Poisoned,
    NoUma,
}

impl HeapLookup {
    fn from_result(r: &super::super::console_heap::HeapPeekResult) -> Self {
        use super::super::console_heap::HeapPeekResult;
        match r {
            HeapPeekResult::Found(p) => Self::Found(TableHeapInfo::from_peek(p)),
            HeapPeekResult::NotInHeap => Self::NotInHeap,
            HeapPeekResult::Locked => Self::Locked,
            HeapPeekResult::Poisoned => Self::Poisoned,
            HeapPeekResult::NoUma => Self::NoUma,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum ResolvedDescriptorSlot {
    Empty,
    Image {
        slot_off: u32,
        pc_idx: u32,
        ty: u32,
        fmt: u32,
        width: u32,
        height: u32,
        res: usize,
        res_id: u64,
        fate: super::super::gpu_history::Fate,
    },
    Buffer {
        slot_off: u32,
        va: u64,
        stride: u32,
        num_records: u32,
        fmt: u32,
        class: super::super::dred::AddrClass,
        hits: Vec<(u64, String, u64, u64, super::super::gpu_history::Fate)>,
    },
    Bvh {
        slot_off: u32,
        va: u64,
        class: super::super::dred::AddrClass,
    },
    Sampler {
        slot_off: u32,
        pc_idx: u32,
    },
}

#[derive(Clone, Debug)]
pub(super) enum ResolvedRootParam {
    Descriptor {
        index: usize,
        va: Option<u64>,
        class: super::super::dred::AddrClass,
        hits: Vec<(u64, String, u64, u64, super::super::gpu_history::Fate)>,
    },
    Table {
        index: usize,
        addr32: Option<u32>,
        recorded_heap: Option<(usize, u64)>,
        heap: HeapLookup,
        slots: Vec<ResolvedDescriptorSlot>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct ResolvedEiRoots {
    pub(super) layout_heaps: [bool; 2],
    pub(super) heap_info: [Option<HeapLookup>; 2],
    pub(super) abi_covers: Vec<VaCover>,
    pub(super) params: Vec<ResolvedRootParam>,
    pub(super) omitted_params: usize,
}

pub(super) fn resolve_ei_roots_with(
    note: &super::super::dred::EiNote,
    snap: Option<&super::super::gpu_history::Snapshot>,
    mut classify_va: impl FnMut(u64) -> super::super::dred::AddrClass,
    mut peek_table: impl FnMut(u32, usize) -> super::super::console_heap::HeapPeekResult,
    mut named_by_index: impl FnMut(u32) -> usize,
) -> ResolvedEiRoots {
    use super::super::console_heap::HeapPeekResult;
    use super::super::console_list::Param;
    use super::super::dred::AddrClass;
    use super::super::gpu_history::Fate;

    if !note.roots_captured {
        return ResolvedEiRoots {
            layout_heaps: [false; 2],
            heap_info: [None, None],
            abi_covers: Vec::new(),
            params: Vec::new(),
            omitted_params: 0,
        };
    }

    let heap_info = [
        (note.heaps[0] != 0).then(|| HeapLookup::from_result(&peek_table(note.heaps[0], 0))),
        (note.heaps[1] != 0).then(|| HeapLookup::from_result(&peek_table(note.heaps[1], 0))),
    ];

    let mut abi_covers = Vec::new();
    if let Some(s) = snap {
        for (label, va) in [
            ("io", note.abi_views[0]),
            ("res", note.abi_views[1]),
            ("w0", note.abi_views[2]),
            ("w1", note.abi_views[3]),
            ("w2", note.abi_views[4]),
            ("w3", note.abi_views[5]),
        ] {
            if va != 0 {
                abi_covers.push(VaCover { label, va, hits: s.covering_va(va) });
            }
        }
    }

    let mut layout_heaps = [false; 2];
    let mut params = Vec::new();
    let mut omitted_params = 0usize;

    if let Some(layout) = note.root_layout.as_deref() {
        layout_heaps = layout.heaps;
        omitted_params = layout.params.len().saturating_sub(MAX_ROOT_PARAMS_REPORT);
        let bytes = &note.root_bytes;
        let u32_at = |off: usize| -> Option<u32> {
            bytes.get(off..off + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let u64_at = |off: usize| -> Option<u64> {
            bytes
                .get(off..off + 8)
                .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        };
        for (index, &param) in layout.params.iter().take(MAX_ROOT_PARAMS_REPORT).enumerate() {
            match param {
                Param::Constants { .. } => {}
                Param::Descriptor { at } => {
                    let va = u64_at(at as usize);
                    let (class, hits) = match va {
                        Some(v) => {
                            let c = classify_va(v);
                            let pc_va = match c {
                                AddrClass::TitleVa(Some(pc)) => Some(pc),
                                AddrClass::PcLive => Some(v),
                                _ => None,
                            };
                            let hits = pc_va
                                .and_then(|pc| snap.map(|s| s.covering_va(pc)))
                                .unwrap_or_default();
                            (c, hits)
                        }
                        None => (AddrClass::Unread, Vec::new()),
                    };
                    params.push(ResolvedRootParam::Descriptor { index, va, class, hits });
                }
                Param::Table { at } => {
                    let addr32 = u32_at(at as usize);
                    let recorded_heap = note
                        .table_heap_ids
                        .iter()
                        .find_map(|&(idx, id)| (idx == index).then_some(id))
                        .flatten();
                    let mut heap = HeapLookup::NotInHeap;
                    let mut slots = Vec::new();
                    if let Some(a) = addr32.filter(|&a| a != 0) {
                        let res = peek_table(a, MAX_TABLE_SLOTS_PEEK);
                        heap = HeapLookup::from_result(&res);
                        if let HeapPeekResult::Found(peek) = res {
                            for (slot_off, w) in peek.words {
                                if peek.sampler {
                                    if w[..4] == [0; 4] {
                                        slots.push(ResolvedDescriptorSlot::Empty);
                                    } else {
                                        slots.push(ResolvedDescriptorSlot::Sampler {
                                            slot_off,
                                            pc_idx: w[3] & 0xFFF,
                                        });
                                    }
                                } else if w == [0; 8] {
                                    slots.push(ResolvedDescriptorSlot::Empty);
                                } else if w[3] >> 28 >= 8 {
                                    let pc_idx = w[0];
                                    let ty = w[3] >> 28;
                                    let fmt = (w[1] >> 20) & 0x1FF;
                                    let width = (((w[1] >> 30) & 3) | ((w[2] & 0xFFF) << 2)) + 1;
                                    let height = ((w[2] >> 14) & 0x3FFF) + 1;
                                    let res = named_by_index(pc_idx);
                                    let (res_id, fate) = if res != 0 && res != super::super::console_heap::GONE {
                                        snap.map_or((0, Fate::NotKept), |s| s.fate_by_ptr(res, note.at))
                                    } else {
                                        (0, Fate::NotKept)
                                    };
                                    slots.push(ResolvedDescriptorSlot::Image {
                                        slot_off,
                                        pc_idx,
                                        ty,
                                        fmt,
                                        width,
                                        height,
                                        res,
                                        res_id,
                                        fate,
                                    });
                                } else if w[2] == u32::MAX && w[3] == (1 << 24) {
                                    let va = ((w[0] as u64) | ((w[1] as u64 & 0xFF) << 32)) << 8;
                                    let class = classify_va(va);
                                    slots.push(ResolvedDescriptorSlot::Bvh { slot_off, va, class });
                                } else {
                                    let b = crate::gpu::desc::buffer(&[w[0], w[1], w[2], w[3]]);
                                    let class = classify_va(b.address);
                                    let pc_va = match class {
                                        AddrClass::TitleVa(Some(pc)) => Some(pc),
                                        AddrClass::PcLive => Some(b.address),
                                        _ => None,
                                    };
                                    let hits = pc_va
                                        .and_then(|pc| snap.map(|s| s.covering_va(pc)))
                                        .unwrap_or_default();
                                    slots.push(ResolvedDescriptorSlot::Buffer {
                                        slot_off,
                                        va: b.address,
                                        stride: b.stride,
                                        num_records: b.num_records,
                                        fmt: b.format,
                                        class,
                                        hits,
                                    });
                                }
                            }
                        }
                    }
                    params.push(ResolvedRootParam::Table {
                        index,
                        addr32,
                        recorded_heap,
                        heap,
                        slots,
                    });
                }
            }
        }
    }

    ResolvedEiRoots {
        layout_heaps,
        heap_info,
        abi_covers,
        params,
        omitted_params,
    }
}

fn resolve_ei_roots(
    note: &super::super::dred::EiNote,
    snap: Option<&super::super::gpu_history::Snapshot>,
) -> ResolvedEiRoots {
    resolve_ei_roots_with(
        note,
        snap,
        super::super::bind::classify_indirect_address,
        super::super::console_heap::peek_at_console_addr,
        super::super::console_heap::named_by_index,
    )
}

fn format_addr_class(c: super::super::dred::AddrClass) -> String {
    use super::super::dred::AddrClass;
    match c {
        AddrClass::Zero => "zero".to_string(),
        AddrClass::TitleVa(Some(pc)) => format!("title-va->{pc:#x}"),
        AddrClass::TitleVa(None) => "title-va->unmapped".to_string(),
        AddrClass::PcLive => "pc-live".to_string(),
        AddrClass::Unknown => "unknown".to_string(),
        AddrClass::Unread => "unread".to_string(),
    }
}

fn format_va_hits(hits: &[(u64, String, u64, u64, super::super::gpu_history::Fate)]) -> String {
    if hits.is_empty() {
        return "none".to_string();
    }
    hits.iter()
        .map(|(id, what, start, size, fate)| {
            format!(
                "#{id} {what} {start:#x}..{:#x} {}",
                start.saturating_add(*size),
                format_short_fate(fate),
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_heap_info(info: &TableHeapInfo) -> String {
    let kind = if info.sampler { "sampler" } else { "view" };
    let placement = if info.shared { "shared" } else { "own" };
    let vis = if info.visible { "visible" } else { "cpu-only" };
    let unread = if info.unreadable { ", unreadable" } else { "" };
    format!(
        "{kind} heap {:#x} gen {} slot {}/{} ({placement}, {vis}{unread})",
        info.obj, info.generation, info.slot, info.total,
    )
}

fn format_heap_lookup(lookup: &HeapLookup, recorded: Option<(usize, u64)>) -> String {
    match lookup {
        HeapLookup::Locked => "heaps locked (not read)".to_string(),
        HeapLookup::Poisoned => "heaps locked (poisoned, not read)".to_string(),
        HeapLookup::NoUma => "UMA unavailable (not read)".to_string(),
        HeapLookup::NotInHeap => match recorded {
            Some((rec_obj, rec_gen)) => format!(
                "not in any console heap (heap replaced since the EI: was heap {rec_obj:#x} gen {rec_gen})",
            ),
            None => "not in any console heap".to_string(),
        },
        HeapLookup::Found(h) => {
            let base = format_heap_info(h);
            match recorded {
                Some((rec_obj, rec_gen)) if rec_obj != h.obj || rec_gen != h.generation => format!(
                    "{base}; heap replaced since the EI (was heap {rec_obj:#x} gen {rec_gen}, now heap {:#x} gen {})",
                    h.obj, h.generation,
                ),
                _ => base,
            }
        }
    }
}

fn format_descriptor_slot(slot: &ResolvedDescriptorSlot) -> Option<String> {
    use super::super::dred::AddrClass;
    match slot {
        ResolvedDescriptorSlot::Empty => None,
        ResolvedDescriptorSlot::Image {
            slot_off,
            pc_idx,
            ty,
            fmt,
            width,
            height,
            res,
            res_id,
            fate,
        } => {
            let res_s = if *res == super::super::console_heap::GONE {
                "GONE (destroyed)".to_string()
            } else if *res == 0 {
                "null".to_string()
            } else if *res_id != 0 {
                format!("{res:#x} (#{res_id} {})", format_short_fate(fate))
            } else {
                format!("{res:#x} ({})", format_short_fate(fate))
            };
            Some(format!("+{slot_off}:T# idx={pc_idx} ty={ty} {width}x{height} fmt={fmt} res={res_s}"))
        }
        ResolvedDescriptorSlot::Buffer {
            slot_off,
            va,
            stride,
            num_records,
            fmt,
            class,
            hits,
        } => {
            let cover_s = match class {
                AddrClass::TitleVa(Some(_)) | AddrClass::PcLive => {
                    format!(" cover=[{}]", format_va_hits(hits))
                }
                _ => String::new(),
            };
            Some(format!(
                "+{slot_off}:V# va={va:#x} ({}{cover_s}) stride={stride} n={num_records} fmt={fmt}",
                format_addr_class(*class),
            ))
        }
        ResolvedDescriptorSlot::Bvh { slot_off, va, class } => {
            Some(format!("+{slot_off}:BVH va={va:#x} ({})", format_addr_class(*class)))
        }
        ResolvedDescriptorSlot::Sampler { slot_off, pc_idx } => {
            Some(format!("+{slot_off}:S# idx={pc_idx}"))
        }
    }
}

/// Format root arguments, console heaps, ABI stage views, root descriptors, and descriptor-table
/// peeks for the EI at DRED's `'>'` op (`op == done`).
pub(super) fn format_ei_roots_lines(
    op: usize,
    note: &super::super::dred::EiNote,
    resolved: &ResolvedEiRoots,
) -> Vec<String> {
    use super::super::dred::AddrClass;

    if !note.roots_captured {
        return vec![format!(
            "DRED: … EI op {op} (at DRED's position) roots: roots not captured for {} EIs",
            note.kind,
        )];
    }

    let label = note.pso_label.as_deref().unwrap_or("unlabelled");
    let root_args = note.root_args.as_deref().unwrap_or("none");
    let fmt_bound_heap = |addr: u32, info: Option<&HeapLookup>, rec: Option<(usize, u64)>| -> String {
        if addr == 0 {
            "0x0 (none)".to_string()
        } else if let Some(lookup) = info {
            format!("{addr:#x} ({})", format_heap_lookup(lookup, rec))
        } else {
            format!("{addr:#x} (not read)")
        }
    };
    let view_s = fmt_bound_heap(note.heaps[0], resolved.heap_info[0].as_ref(), note.heap_ids[0]);
    let samp_s = fmt_bound_heap(note.heaps[1], resolved.heap_info[1].as_ref(), note.heap_ids[1]);
    let abi_s = if note.abi_views == [0; 6] {
        "none".to_string()
    } else {
        format!(
            "[io={:#x}, res={:#x}, w0={:#x}, w1={:#x}, w2={:#x}, w3={:#x}]",
            note.abi_views[0],
            note.abi_views[1],
            note.abi_views[2],
            note.abi_views[3],
            note.abi_views[4],
            note.abi_views[5],
        )
    };
    let abi_cover = format_va_covers(&resolved.abi_covers);

    let mut lines = Vec::with_capacity(1 + resolved.params.len());
    lines.push(format!(
        "DRED: … EI op {op} (at DRED's position) roots: pso title={:#x} mesh={:#x} compute={:#x} ({label}); heaps (contents at removal): view={view_s} sampler={samp_s} direct=[view={}, sampler={}]; abi_views={abi_s}{abi_cover}; root_args=[{root_args}]",
        note.title_pso,
        note.mesh_pso,
        note.compute_pso,
        resolved.layout_heaps[0],
        resolved.layout_heaps[1],
    ));

    for param in &resolved.params {
        match param {
            ResolvedRootParam::Descriptor { index, va, class, hits } => match va {
                Some(v) => {
                    let cover_s = match class {
                        AddrClass::TitleVa(Some(_)) | AddrClass::PcLive => {
                            format!("; cover=[{}]", format_va_hits(hits))
                        }
                        _ => String::new(),
                    };
                    lines.push(format!(
                        "DRED: …   p{index} root-desc: va={v:#x} ({}{cover_s})",
                        format_addr_class(*class),
                    ));
                }
                None => {
                    lines.push(format!("DRED: …   p{index} root-desc: va=<short>"));
                }
            },
            ResolvedRootParam::Table { index, addr32, recorded_heap, heap, slots } => match addr32 {
                None => {
                    lines.push(format!("DRED: …   p{index} table: addr32=<short>"));
                }
                Some(0) => {
                    lines.push(format!("DRED: …   p{index} table: addr32=0x0 (null)"));
                }
                Some(a) => {
                    let lookup_s = format_heap_lookup(heap, *recorded_heap);
                    let HeapLookup::Found(h) = heap else {
                        lines.push(format!(
                            "DRED: …   p{index} table (contents at removal): addr32={a:#x} -> {lookup_s}",
                        ));
                        continue;
                    };
                    let mut nonempty = Vec::new();
                    let mut empty_count = 0usize;
                    for s in slots {
                        if let Some(txt) = format_descriptor_slot(s) {
                            nonempty.push(txt);
                        } else {
                            empty_count += 1;
                        }
                    }
                    let slots_s = if nonempty.is_empty() && empty_count == 0 {
                        if h.unreadable {
                            "unreadable".to_string()
                        } else {
                            "none".to_string()
                        }
                    } else if nonempty.is_empty() {
                        format!("{empty_count} empty")
                    } else if empty_count > 0 {
                        format!("{}; {empty_count} empty", nonempty.join(", "))
                    } else {
                        nonempty.join(", ")
                    };
                    lines.push(format!(
                        "DRED: …   p{index} table (contents at removal): addr32={a:#x} -> {lookup_s}; slots=[{slots_s}]",
                    ));
                }
            },
        }
    }
    if resolved.omitted_params > 0 {
        lines.push(format!(
            "DRED: …   +{} more root param(s) omitted (cap {MAX_ROOT_PARAMS_REPORT})",
            resolved.omitted_params,
        ));
    }
    lines
}

/// DRED's page fault into the log, once: the address, the allocations around it, and what the
/// history of GPU objects knows of it. Whether it is there (or another thread has logged it).
/// `last`: the removal is complete, so there will be no other answer.
pub(in super::super) fn log_page_fault(last: bool) -> bool {
    // (held while it is logged, never over a call into the driver: who comes second ends the process)
    static DONE: Mutex<bool> = Mutex::new(false);
    let done = || DONE.lock().unwrap_or_else(|e| e.into_inner());
    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return false };
    if *done() {
        return true;
    }
    unsafe {
        let dred = match dev.cast::<ID3D12DeviceRemovedExtendedData>() {
            Ok(dred) => dred,
            Err(e) => {
                if !std::mem::replace(&mut *done(), true) {
                    crate::xlog_error!("DRED: not available ({:#x})", e.code().0 as u32);
                }
                return true;
            }
        };
        let pf = match dred.GetPageFaultAllocationOutput() {
            Ok(pf) if last || pf.PageFaultVA != 0 => pf,
            Ok(_) => return false,
            Err(e) => {
                if last && !std::mem::replace(&mut *done(), true) {
                    crate::xlog_error!("DRED: no page fault address ({:#x})", e.code().0 as u32);
                }
                return last;
            }
        };
        let mut done = done();
        if *done {
            return true;
        }
        let names = |mut n: *const D3D12_DRED_ALLOCATION_NODE| {
            let mut v = Vec::new();
            while !n.is_null() && v.len() < 8 {
                let a = &*n;
                let name = if a.ObjectNameA.is_null() { String::new() } else { std::ffi::CStr::from_ptr(a.ObjectNameA as *const std::ffi::c_char).to_string_lossy().into_owned() };
                v.push(format!("type {} {}", a.AllocationType.0, name));
                n = a.pNext;
            }
            v.join(", ")
        };
        let va = pf.PageFaultVA;
        let window = if va == 0 {
            " (DRED gave no address)".to_owned()
        } else {
            fault_window(va, &uma_window_vas()).map(|(k, offset)| format!(" = window {k} + {offset:#x}")).unwrap_or_default()
        };
        crate::xlog_error!("DRED page fault at GPU VA {va:#x}{window}; allocations there: [{}]; recently freed: [{}]", names(pf.pHeadExistingAllocationNode), names(pf.pHeadRecentFreedAllocationNode));
        for line in super::super::gpu_history::near(va) {
            crate::xlog_error!("GPU VA {va:#x}: {line}");
        }
        *done = true;
    }
    true
}

/// If the device was removed: the reason, DRED's page fault (address, the allocations around
/// it) and the operations each command list got to – into the log, once.
///
/// Whoever comes while another thread writes it waits until it is there: all threads that asked the
/// device come back from the driver at once, and each of them ends the process next.
pub fn log_device_removed() {
    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    if let Err(e) = unsafe { dev.GetDeviceRemovedReason() } {
        report_removed(dev, &e);
    }
}

/// Clears active report-writer state if `write_report` returns or unwinds, and aborts the pending
/// report flag on unwind so threads waiting in `hk_nt_terminate_process` never stall for 20 min.
pub(super) struct ReportWriterGuard<'a> {
    writer: &'a AtomicU32,
    set_history_writer: fn(u32),
    on_abort: fn(),
    finished: bool,
}

impl<'a> ReportWriterGuard<'a> {
    pub(super) fn enter(
        tid: u32,
        writer: &'a AtomicU32,
        set_history_writer: fn(u32),
        on_abort: fn(),
    ) -> Self {
        writer.store(tid, Ordering::Release);
        set_history_writer(tid);
        Self { writer, set_history_writer, on_abort, finished: false }
    }

    pub(super) fn finish(&mut self) {
        self.finished = true;
    }
}

impl Drop for ReportWriterGuard<'_> {
    fn drop(&mut self) {
        (self.set_history_writer)(0);
        self.writer.store(0, Ordering::Release);
        if !self.finished {
            (self.on_abort)();
        }
    }
}

/// `e` is why `dev` was removed: the device is not asked again.
fn report_removed(dev: &ID3D12Device, e: &windows::core::Error) {
    static DONE: Mutex<bool> = Mutex::new(false);
    static WRITER: AtomicU32 = AtomicU32::new(0);
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    if WRITER.load(Ordering::Acquire) == me {
        return; // (it crashed in the report)
    }
    super::super::dred::freeze_after_removal();
    super::super::gpu_history::removed(e.code().0);
    // (not for ever, should the report itself stand)
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut done = loop {
        match DONE.try_lock() {
            Ok(g) => break g,
            Err(std::sync::TryLockError::Poisoned(g)) => break g.into_inner(),
            Err(_) if std::time::Instant::now() >= until => return,
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(5)),
        }
    };
    if *done {
        return;
    }
    let mut guard = ReportWriterGuard::enter(
        me,
        &WRITER,
        super::super::gpu_history::set_report_writer,
        super::super::gpu_history::abort_report,
    );
    write_report(dev, e);
    *done = true;
    super::super::gpu_history::reported();
    guard.finish();
    drop(guard);
}

fn write_report(dev: &ID3D12Device, e: &windows::core::Error) {
    crate::xlog_error!("D3D12 device removed: {:#x} {}", e.code().0 as u32, e.message());
    // (first: neither asks the device, which after a removal can stand for minutes)
    super::super::memory_trace::log_least("the removal");
    crate::eh::driver_exceptions::log_report("the removal", false);
    super::super::sparse_submit_ring::log_report("the removal");
    crate::gpu::nv_shader_heap::log_now("the removal");
    // UCL's own state at the removal (none of it asks the device)
    let snapshot = || {
        crate::xlog_error!("queues at the removal: {}", super::super::list_x::progress_summary());
        super::super::submit_markers::log_removal_report();
        super::super::va_checks::summary("removal");
        // (to rule the system's memory in or out: a removal with no fault of the GPU's had 30 GB of
        // commit left)
        let (commit, limit) = crate::host::system_commit();
        if limit != 0 {
            crate::xlog_error!("system commit at the removal: {} of {} MB ({} MB left)", commit >> 20, limit >> 20, limit.saturating_sub(commit) >> 20);
        }
    };
    // `UCL_AFTERMATH=1`: the snapshot first (the title goes on submitting while the dump is waited
    // for), then the driver's dump (bounded), then DRED, which may stand in the device
    let aftermath = crate::gpu::aftermath::on();
    if aftermath {
        snapshot();
        crate::gpu::aftermath::wait_for_dump("the removal", true);
    }
    log_page_fault(true);
    if !aftermath {
        snapshot();
    }
    unsafe {
        // (DRED 1.2: 3 hung, 6 fault, 7 page fault; 0 when the removal did not come from work
        // the GPU was doing – then there is no page fault and there are no breadcrumbs either)
        match dev.cast::<ID3D12DeviceRemovedExtendedData2>() {
            Ok(d) => crate::xlog_error!("DRED device state: {}", d.GetDeviceState().0),
            Err(e) => crate::xlog_error!("DRED device state: not available ({:#x})", e.code().0 as u32),
        }
        let dred_ei = super::super::dred::dred_ei();
        let mut saw_breadcrumbs = false;
        let mut dred_split_by_list: HashMap<
            usize,
            (super::super::dred::SplitChainMeta, super::super::dred::SplitChainAt),
        > = HashMap::new();
        if let Ok(dred) = dev.cast::<ID3D12DeviceRemovedExtendedData>() {
            let breadcrumbs = dred.GetAutoBreadcrumbsOutput();
            match &breadcrumbs {
                Err(e) => crate::xlog_error!("DRED: no breadcrumbs ({:#x})", e.code().0 as u32),
                Ok(bc) if bc.pHeadAutoBreadcrumbNode.is_null() => crate::xlog_error!("DRED: no breadcrumbs (no list was in flight)"),
                Ok(_) => {}
            }
            if let Ok(bc) = breadcrumbs {
                let hist_snap = dred_ei.then(super::super::gpu_history::snapshot).flatten();
                report_dred_lists(bc.pHeadAutoBreadcrumbNode, |node, done| {
                    saw_breadcrumbs = true;
                    let count = node.BreadcrumbCount as usize;
                    let hist_len = probed_history_len(node.pCommandHistory, count);
                    let list = node.pCommandList.as_ref().map_or(std::ptr::null_mut(), |l| l.as_raw());
                    let history: Vec<i32> = if hist_len == 0 {
                        Vec::new()
                    } else {
                        std::slice::from_raw_parts(node.pCommandHistory, hist_len)
                            .iter()
                            .map(|o| o.0)
                            .collect()
                    };
                    let view = bound_dred_history(done, count, &history);
                    let name = if node.pCommandListDebugNameW.is_null() { None } else { node.pCommandListDebugNameW.to_string().ok() };
                    let key = super::super::dred::node_list(list as usize, name.as_deref());
                    let mut bound = super::super::dred::bound_at(key, &history, view.clamped_done)
                        .map(|l| format!("; pipeline bound there: {l}"))
                        .unwrap_or_default();
                    let after = super::super::dred::bound_after(key, &history, view.clamped_done);
                    if !after.is_empty() {
                        bound += &format!("; bound after it: {}", after.iter().take(4).cloned().collect::<Vec<_>>().join(", "));
                    }
                    crate::xlog_error!(
                        "DRED: list {:p} on queue {:p}: {} of {} operations done, around: {}{}{bound}",
                        list,
                        node.pCommandQueue.as_ref().map_or(std::ptr::null_mut(), |q| q.as_raw()),
                        view.raw_done,
                        view.raw_count,
                        view.around,
                        view.cap_note,
                    );
                    // a list the GPU was in: what it ran last and all it had left (at most 160
                    // operations), by name – the one that faulted is among those not done
                    if view.raw_done != 0 {
                        let (before_from, before_to) = view.before_range;
                        let (nd_from, nd_to) = view.not_done_range;
                        crate::xlog_error!(
                            "DRED: … that list, before: {}; not done: {}{}",
                            super::super::dred::ops(key, &history, before_from, before_to),
                            super::super::dred::ops(key, &history, nd_from, nd_to),
                            if view.more_after_not_done > 0 {
                                format!(" … {} more", view.more_after_not_done)
                            } else {
                                String::new()
                            }
                        );
                        if !view.done_past_cap {
                            if let Some((meta, at)) = super::super::dred::split_chain_at(key, &history, view.clamped_done) {
                                if key != 0 {
                                    dred_split_by_list.insert(key, (meta, at));
                                }
                                crate::xlog_error!(
                                    "DRED: … split-compute chain at DRED's position: {}",
                                    format_split_chain_at(&meta, at),
                                );
                            }
                            if dred_ei {
                                let notes = collapse_split_chain_notes(
                                    super::super::dred::indirect_notes_with_steps(key, &history, view.clamped_done),
                                    view.clamped_done,
                                );
                                let has_k0: HashSet<u64> = notes
                                    .iter()
                                    .filter_map(|(_, n, _)| n.as_ref().and_then(|n| (n.k == 0).then_some(n.probe?.seq)))
                                    .collect();
                                let mut printed_probes: HashSet<u64> = HashSet::new();
                                for (op, note, split_step) in notes {
                                    match note {
                                        Some(note) => {
                                            let resolved = resolve_ei_note(key, &note, hist_snap.as_ref());
                                            let step_tag = match (note.split_chain, split_step) {
                                                (Some(meta), Some(step)) => {
                                                    format!(" [{}]", format_split_chain_step(&meta, step))
                                                }
                                                _ => String::new(),
                                            };
                                            crate::xlog_error!("{}{step_tag}", ei_line(op, view.clamped_done, &note, &resolved));
                                            if op == view.clamped_done
                                                || (split_step.is_some() && op == view.clamped_done.saturating_add(1))
                                            {
                                                let roots = resolve_ei_roots(&note, hist_snap.as_ref());
                                                for line in format_ei_roots_lines(op, &note, &roots) {
                                                    crate::xlog_error!("{line}");
                                                }
                                            }
                                            if let Some(p) = note.probe {
                                                if (note.k == 0 || !has_k0.contains(&p.seq)) && printed_probes.insert(p.seq) {
                                                    let read = super::super::dred::probe::read_slot(p.seq);
                                                    let head = super::super::dred::probe::head();
                                                    let groups = probe_groups(
                                                        &history,
                                                        op,
                                                        note.kind == "two-pass compute",
                                                        note.k,
                                                        &p,
                                                        view.clamped_done,
                                                    );
                                                    crate::xlog_error!("{}", probe_line(op, view.clamped_done, &note, &p, &read, head, groups));
                                                }
                                            } else if note.kind.starts_with("two-pass") || note.kind == "deferred" {
                                                let why = if note.kind == "deferred" {
                                                    "deferred runs are not probed"
                                                } else {
                                                    "no ring slot, see the ring line"
                                                };
                                                crate::xlog_error!("DRED: … EI op {op}: no probe ({why})");
                                            }
                                        }
                                        None => {
                                            let pos = if op == view.clamped_done { " (at DRED's position)" } else { "" };
                                            crate::xlog_error!("DRED: … EI op {op}{pos}: no UCL note (not recorded through UCL)");
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
        }
        if dred_ei && super::super::submit_markers::on() {
            let probes = super::super::submit_markers::unfinished_ei_probes();
            let head = super::super::dred::probe::head();
            for line in format_unfinished_ei_report(
                &probes,
                super::super::dred::probe::read_slot,
                head,
                saw_breadcrumbs,
            ) {
                crate::xlog_error!("{line}");
            }
            let compute_eis = super::super::submit_markers::unfinished_compute_eis();
            for line in format_unfinished_compute_ei_report(&compute_eis, &dred_split_by_list) {
                crate::xlog_error!("{line}");
            }
        }
        if dred_ei {
            let c = super::super::bind::check_counts();
            crate::xlog_error!(
                "DRED: … two-pass checks this run: {} let go while held, {} let go before their submit was done, {} taken while in use, {} submits with a buffer not held, {} retired while in flight, {} KickoffX resets with state kept",
                c.let_go_while_held,
                c.let_go_before_submit_done,
                c.taken_while_in_use,
                c.submit_not_held,
                c.retired_in_flight,
                c.kickoff_kept_state,
            );
            let raw_rec = super::super::va_checks::raw_records_summary().unwrap_or_else(|| "none".to_string());
            crate::xlog_error!("DRED: … va-check raw_records totals this run: {raw_rec}");
            let head = super::super::dred::probe::head();
            let [s0, s1] = super::super::dred::probe::skips();
            crate::xlog_error!(
                "DRED: … EI probe ring: {head} probes taken, {} slots of {} B; not probed: {s0} other device, {s1} no ring",
                super::super::dred::probe::RING_SLOTS,
                super::super::dred::probe::SLOT_BYTES,
            );
        }
    }
}

/// The GPU hung or the device was removed: the title is stopped at once (a title that goes on
/// submitting work to a hung device can keep the driver from recovering), with the reason in
/// the log and the report.
pub fn stop_if_device_removed() {
    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    if let Err(e) = unsafe { dev.GetDeviceRemovedReason() } {
        report_removed(dev, &e);
        super::super::gpu_watchdog::report("the device was removed");
        let msg = format!("the D3D12 device was removed ({:#x}: {}) – the title is stopped", e.code().0 as u32, e.message());
        crate::xlog_error!("{msg}");
        crate::report::write_final(Some(msg));
        crate::log::flush();
        unsafe {
            windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), e.code().0 as u32);
        }
    }
}
