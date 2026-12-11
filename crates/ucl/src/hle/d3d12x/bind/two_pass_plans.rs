//! How a two-pass draw is cut into steps and batches that fit its record buffer.
use super::*;

/// Groups of a two-pass dispatch that have a record: one record a group in `cap_bytes` of
/// records of `record_bytes`, and every group in X, the mesh pass's `split` times as many (at most
/// 65 535 a dimension). The compute pass writes record `gid.x` with no bound of its own.
pub(super) fn record_groups(cap_bytes: u64, record_bytes: u64, split: u32) -> u32 {
    (cap_bytes / record_bytes.max(1)).min(65_535 / split.max(1) as u64) as u32
}

/// Whether a direct two-pass draw can slice across multiple compute+mesh passes reusing record 0
/// of a smaller record buffer without keeping fewer groups than a `RECORD_MAX` buffer.
pub(super) fn can_slice_two_pass_mesh(kind: &str, groups: u32, record_bytes: u64, split: u32) -> bool {
    kind == "MS" && groups <= record_groups(RECORD_MAX, record_bytes, split)
}

/// Whether a two-pass draw can use a device-shared `INDIRECT_RECORDS` (32 MiB) record buffer:
/// either its records fit in 32 MiB, or a single record fits in 32 MiB and the draw can slice.
pub(super) fn can_share_two_pass_records(need: u64, record_bytes: u64, can_slice: bool) -> bool {
    record_bytes <= INDIRECT_RECORDS && (need <= INDIRECT_RECORDS || can_slice)
}

/// The ExecuteIndirects of a two-pass ExecuteIndirect of `max` commands, each of one command and
/// followed by a UAV barrier on the records: (command, compute pass). Each command's compute pass
/// writes its records from record 0, so the next one goes only after the mesh pass drew them.
pub(super) fn two_pass_steps(max: u32) -> impl Iterator<Item = (u32, bool)> {
    (0..max).flat_map(|k| [(k, true), (k, false)])
}

/// `UCL_TWO_PASS_BATCH=1`: two-pass draws record fewer barriers (read once). Their records go
/// in the two halves of the record buffer in turn (`Records::Halves`), so a draw's mesh pass
/// needs no UAV barrier after it: the next compute pass writes the other half, and the barrier
/// after that one orders the mesh pass before the half is written again. An ExecuteIndirect's
/// rewritten arguments stay in INDIRECT_ARGUMENT until the next one rewrites into the block, with
/// the UAV barrier before the rewrite in the same ResourceBarrier call as that transition.
/// `UCL_TWO_PASS_BATCH=2` also defers runs of two-pass draws (`flush_two_pass`); the draws it
/// does not defer go as with 1.
pub(super) fn two_pass_batch() -> bool {
    two_pass_mode() >= 1
}

/// `UCL_TWO_PASS_BATCH=2`: runs of two-pass draws are deferred (`flush_two_pass`).
pub(in crate::hle::d3d12x) fn two_pass_defer() -> bool {
    two_pass_mode() == 2
}

/// `UCL_TWO_PASS_BATCH`: 0 (unset or anything else), 1 or 2 (read once).
fn two_pass_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("UCL_TWO_PASS_BATCH").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Record regions of a two-pass pass (`TwoPassStep::Pass`): the first half, the second half, or
/// the whole buffer (both).
pub(super) const HALF_0: u8 = 0b01;
pub(super) const HALF_1: u8 = 0b10;
pub(super) const WHOLE: u8 = HALF_0 | HALF_1;

/// How a two-pass draw lays out its records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Records {
    /// every command from the start of the buffer, a UAV barrier after each pass
    Whole,
    /// commands in the buffer's two halves in turn, no UAV barrier after a mesh pass
    Halves,
}

/// A step of a two-pass draw on the PC list (`two_pass_plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TwoPassStep {
    /// the compute pass (writes the records of `region`) or the mesh pass (reads them) of command `k`
    Pass { k: u32, compute: bool, region: u8 },
    /// a UAV barrier on the records
    Barrier,
}

/// The steps of a two-pass draw with `commands` indirect commands or direct mesh slices,
/// after draws that left a mesh pass reading `open` with no barrier since. `Whole` is the order
/// the draws had before `Halves`: `two_pass_steps`, a barrier after each.
pub(super) fn two_pass_plan(commands: u32, records: Records, open: Option<u8>) -> Vec<TwoPassStep> {
    let mut v = Vec::with_capacity(commands as usize * 4 + 1);
    let first = match (records, open) {
        (_, None) => HALF_0,
        (Records::Halves, Some(HALF_0)) => HALF_1,
        (Records::Halves, Some(HALF_1)) => HALF_0,
        _ => {
            v.push(TwoPassStep::Barrier);
            HALF_0
        }
    };
    for (k, compute) in two_pass_steps(commands) {
        match records {
            Records::Whole => {
                v.push(TwoPassStep::Pass { k, compute, region: WHOLE });
                v.push(TwoPassStep::Barrier);
            }
            Records::Halves => {
                let region = if k % 2 == 0 { first } else { first ^ WHOLE };
                v.push(TwoPassStep::Pass { k, compute, region });
                if compute {
                    v.push(TwoPassStep::Barrier);
                }
            }
        }
    }
    v
}

/// What a mesh pass may still be reading after `step`, with `open` before it.
pub(super) fn open_after(open: Option<u8>, step: TwoPassStep) -> Option<u8> {
    match step {
        TwoPassStep::Barrier => None,
        TwoPassStep::Pass { compute: false, region, .. } => Some(open.unwrap_or(0) | region),
        TwoPassStep::Pass { compute: true, .. } => open,
    }
}

/// `plan` on `list` with the records in `res` at `res_va`: `pass(k, compute, records)` records a
/// pass with its region at GPU address `records` (the second half `half` bytes in). What each
/// step leaves a mesh pass reading is kept for the next draw's plan (`State::record_open`).
pub(super) unsafe fn run_two_pass_plan(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    plan: &[TwoPassStep],
    res: &ID3D12Resource,
    res_va: u64,
    half: u64,
    mut pass: impl FnMut(u32, bool, u64) -> Result<(), String>,
) -> Result<(), String> {
    for &step in plan {
        match step {
            TwoPassStep::Barrier => emit_uav_barrier(list, Some(res)),
            TwoPassStep::Pass { k, compute, region } => pass(k, compute, res_va + if region == HALF_1 { half } else { 0 })?,
        }
        with(this, |s| s.record_open = open_after(s.record_open, step));
    }
    Ok(())
}

/// Record-buffer cap below `cap`, holding back `(cap / 16).clamp(SCRATCH_BLOCK, SCRATCH_CAP)`
/// (e.g. 240 of 256 MiB, 60 of 64 MiB, 30 of 32 MiB) so shared and private record buffers leave
/// room for rewritten indirect-argument scratch blocks. This is a reserve, not a guarantee:
/// concurrent scratch blocks or other two-pass buffers can still fill the remainder of `cap`.
pub(super) fn record_cap(cap: u64) -> u64 {
    cap.saturating_sub((cap / 16).clamp(SCRATCH_BLOCK, SCRATCH_CAP))
}

/// The record buffer of a two-pass draw that needs `need` bytes of records (shrinking down to
/// `min_fit` when cap-constrained): buffer, address, the bytes of a region and the layout.
/// `Halves` (with `two_pass_batch`) when twice the buffer the draw would have had whole fits
/// `RECORD_MAX` and the two-pass buffers without waiting, shrinking, or refusing: each half
/// holds what the whole one would.
pub(super) unsafe fn records_for(this: *mut c_void, need: u64, min_fit: u64, batch: bool) -> Result<(ID3D12Resource, u64, u64, Records), String> {
    let total_cap = two_pass_cap();
    records_for_with_caps(this, need, min_fit, batch, record_cap(total_cap), total_cap)
}

#[cfg(test)]
pub(super) unsafe fn records_for_with_cap(this: *mut c_void, need: u64, min_fit: u64, batch: bool, budget_cap: u64) -> Result<(ID3D12Resource, u64, u64, Records), String> {
    records_for_with_caps(this, need, min_fit, batch, budget_cap, budget_cap)
}

pub(super) unsafe fn records_for_with_caps(this: *mut c_void, need: u64, min_fit: u64, batch: bool, budget_cap: u64, total_cap: u64) -> Result<(ID3D12Resource, u64, u64, Records), String> {
    if let Some(both) = halves_bytes(need, batch) {
        if let Some((buf, va, cap)) = try_ensure_res_buffer_exact_with_cap(this, both, budget_cap)? {
            return Ok((buf, va, cap / 2, Records::Halves));
        }
    }
    let (buf, va, cap) = ensure_res_buffer_with_cap(this, need, min_fit, budget_cap, total_cap)?;
    Ok((buf, va, cap, Records::Whole))
}

/// The bytes of a record buffer in halves for `need` (`records_for`), if it can have them.
pub(super) fn halves_bytes(need: u64, batch: bool) -> Option<u64> {
    let both = record_buffer_bytes(need) * 2;
    (batch && both <= RECORD_MAX).then_some(both)
}

// ---------------------------------------------------------------------------------------
// deferred two-pass draws (`UCL_TWO_PASS_BATCH=2`)
//
// A two-pass draw on a direct list is not recorded at once: what both of its passes read is
// written to unified memory as the unbatched draw would write it (its io blocks with the title's
// root arguments of that moment, the argument rewrite's constants), and the draw waits in the
// list's `State::deferred` with a region of its own in the list's batch record buffer. The run
// goes out (`flush_two_pass`) before any title call on the list that is not a root-argument set
// or another such draw (`before_list_call`, in front of every slot of the list's vtable), at the
// list's Close, at `UCL_TWO_PASS_BATCH_MOST` draws and when the next draw's records do not fit:
// the argument rewrites, all compute passes, one barrier, the mesh passes in the title's order.
// Between the draws of a run nothing reaches the PC list, so each mesh pass draws with the PC
// state (render targets, viewports, …) its draw had.
// ---------------------------------------------------------------------------------------

/// Most draws in a run (`UCL_TWO_PASS_BATCH_MOST`, 64 by default; read once).
pub(super) fn batch_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("UCL_TWO_PASS_BATCH_MOST").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64).max(1))
}

/// Default batch record buffer size scaled from `two_pass_cap`: 32 MiB on low-cap budgets up to
/// 64 MiB (shared across all direct lists on a single direct queue, or bounded per-list fallback).
pub(super) fn default_batch_records_bytes(cap: u64) -> u64 {
    ((cap / 8) & !((1u64 << 20) - 1)).clamp(32 << 20, 64 << 20)
}

/// Bytes of a list's batch record buffer (`UCL_TWO_PASS_BATCH_MB`, else scaled from `two_pass_cap`:
/// 32 MiB on 6 GiB GPUs up to 128 MiB on high-VRAM GPUs). An ExecuteIndirect's region is what its
/// draw would have had alone, up to 32 MiB.
pub(super) fn batch_records_bytes() -> u64 {
    static ENV_BYTES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if let Some(bytes) = *ENV_BYTES.get_or_init(|| {
        std::env::var("UCL_TWO_PASS_BATCH_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(1, 1024) << 20)
    }) {
        return bytes;
    }
    default_batch_records_bytes(two_pass_cap())
}
