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
    let mut prev_was_compute = false;
    for &step in plan {
        match step {
            TwoPassStep::Barrier => {
                if super::super::list_x::enhanced_barriers::enabled()
                    && !super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
                    && is_safe_enhanced_two_pass_buffer(res)
                    && super::super::list_x::enhanced_barriers::emit_global_barrier(
                        list.as_raw(),
                        super::super::list_x::enhanced_barriers::two_pass_records_global_barrier(),
                    )
                {
                    // Counted in `enhanced_global` (not a scoped buffer barrier).
                } else {
                    let open_now = with(this, |s| s.record_open);
                    let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
                    let params = match (prev_was_compute, open_now.is_some()) {
                        (true, true) => {
                            super::super::list_x::enhanced_barriers::two_pass_records_halves_barrier(direct)
                        }
                        (true, false) => {
                            super::super::list_x::enhanced_barriers::two_pass_records_compute_to_mesh(direct)
                        }
                        (false, _) => {
                            super::super::list_x::enhanced_barriers::two_pass_records_mesh_to_compute(direct)
                        }
                    };
                    emit_uav_barrier_with_params(list, res, params);
                }
                prev_was_compute = false;
            }
            TwoPassStep::Pass { k, compute, region } => {
                pass(k, compute, res_va + if region == HALF_1 { half } else { 0 })?;
                prev_was_compute = compute;
            }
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

/// Explicit `UCL_TWO_PASS_BATCH_MOST` override when set, or `None` when unset/invalid.
pub(super) fn batch_most_override() -> Option<usize> {
    static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("UCL_TWO_PASS_BATCH_MOST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.max(1))
    })
}

/// Most draws in a run (`UCL_TWO_PASS_BATCH_MOST`, 64 by default; read once).
pub(super) fn batch_most() -> usize {
    batch_most_override().unwrap_or(64)
}

/// Auto-flush draw cap for a deferred run: `512` for pure-DirectMesh runs (zero record-buffer
/// footprint) when `UCL_TWO_PASS_BATCH_MOST` is unset; otherwise `batch_most()`.
#[inline]
pub(super) fn batch_most_for(has_two_pass: bool) -> usize {
    if has_two_pass {
        batch_most()
    } else {
        batch_most_override().unwrap_or(512)
    }
}

/// Default batch record buffer size scaled from `two_pass_cap`: 32 MiB on low-cap budgets up to
/// 64 MiB (shared across all direct lists on a single direct queue, or bounded per-list fallback).
pub(super) fn default_batch_records_bytes(cap: u64) -> u64 {
    ((cap / 8) & !((1u64 << 20) - 1)).clamp(32 << 20, 64 << 20)
}

/// Parse an explicit `UCL_TWO_PASS_BATCH_MB` override into bytes, clamped to `16..=256 MiB`.
/// Returns `None` when unset, empty, or non-numeric so callers keep the default `32..=64 MiB`
/// cap from [`default_batch_records_bytes`].
pub(super) fn parse_batch_records_bytes(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map(|mb| mb.clamp(16, 256) << 20)
}

/// Resolve the batch record buffer size from an optional `UCL_TWO_PASS_BATCH_MB` override and
/// `cap` (`two_pass_cap()`): explicit overrides are bounded by `record_cap(cap)` (aligned down to
/// MiB when at least 16 MiB) so an oversized override on a tight budget never fails every batch
/// allocation and silently falls back to unsliced 32 MiB buffers.
pub(super) fn effective_batch_records_bytes(env_bytes: Option<u64>, cap: u64) -> u64 {
    match env_bytes {
        Some(bytes) => {
            let max_fit = record_cap(cap) & !((1u64 << 20) - 1);
            if max_fit >= (16 << 20) {
                bytes.min(max_fit)
            } else {
                bytes
            }
        }
        None => default_batch_records_bytes(cap),
    }
}

/// Bytes of a list's batch record buffer (`UCL_TWO_PASS_BATCH_MB` clamped to `16..=256 MiB` and
/// bounded by `record_cap(two_pass_cap())`, else scaled from `two_pass_cap`: `32 MiB` on low-cap
/// budgets up to `64 MiB` default).
pub(super) fn batch_records_bytes() -> u64 {
    static ENV_BYTES: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    if let Some(bytes) = *ENV_BYTES.get_or_init(|| {
        let parsed = parse_batch_records_bytes(std::env::var("UCL_TWO_PASS_BATCH_MB").ok().as_deref())
            .map(|b| effective_batch_records_bytes(Some(b), two_pass_cap()));
        if let Some(b) = parsed {
            crate::xlog_info!(
                "D3D12.X: UCL_TWO_PASS_BATCH_MB={} MiB for two-pass batch record buffer",
                b >> 20
            );
        }
        parsed
    }) {
        return bytes;
    }
    default_batch_records_bytes(two_pass_cap())
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    #[test]
    fn run_two_pass_plan_selects_exact_scoped_buffer_barriers_for_whole_and_halves() {
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for two_pass_plans test");
            return;
        };

        #[repr(C)]
        struct FakeList {
            vt: *const usize,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        }
        unsafe extern "system" fn fake_rb(_: *mut c_void, _: u32, _: *const D3D12_RESOURCE_BARRIER) {}

        let mut vt = [0usize; 64];
        vt[1] = fake_addref as usize;
        vt[2] = fake_release as usize;
        vt[8] = fake_get_type as usize;
        vt[26] = fake_rb as usize;
        let fake_list = FakeList { vt: vt.as_ptr() };
        let list_raw = (&fake_list as *const FakeList) as *mut c_void;

        #[derive(Debug, Clone, PartialEq, Eq)]
        enum Ev {
            Global(D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
            Buffer(D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC),
        }
        let recorded: Arc<Mutex<Vec<Ev>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = super::super::super::list_x::enhanced_barriers::set_barrier_spy_for_test(
            move |_list, groups| {
                let mut out = rec_cb.lock().unwrap();
                for g in groups {
                    if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                        let gb = unsafe { &*g.Anonymous.pGlobalBarriers };
                        out.push(Ev::Global(gb.SyncBefore, gb.SyncAfter, gb.AccessBefore, gb.AccessAfter));
                    } else if g.Type == D3D12_BARRIER_TYPE_BUFFER && g.NumBarriers > 0 {
                        let b = unsafe { &*g.Anonymous.pBufferBarriers };
                        out.push(Ev::Buffer(b.SyncBefore, b.SyncAfter));
                    }
                }
                true
            },
        );
        let _on = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(
            Some(true),
        );

        unsafe {
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
            let bdesc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut rec: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &bdesc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut rec,
            )
            .expect("records buffer");
            let rec = rec.unwrap();

            // 1a. Default enhanced mode (`UCL_ENHANCED_TP_BUF_BARRIER` unset): `run_two_pass_plan`
            //     upgrades `records` barriers to `D3D12_GLOBAL_BARRIER` (`SYNC_ALL / ACCESS_COMMON`).
            reset(list_raw, 0x2001, 0);
            with(list_raw, |s| s.record_open = Some(WHOLE));
            let plan_whole = two_pass_plan(1, Records::Whole, Some(WHOLE));
            run_two_pass_plan(list_raw, list, &plan_whole, &rec, 0x10000, 2048, |_, _, _| Ok(()))
                .unwrap();
            let ev_global = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                ev_global,
                vec![
                    Ev::Global(
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_SYNC_ALL,
                        D3D12_BARRIER_ACCESS_COMMON,
                        D3D12_BARRIER_ACCESS_COMMON,
                    );
                    3
                ]
            );

            // 1b. With `UCL_ENHANCED_TP_BUF_BARRIER=1` (`Whole`): keeps exact `D3D12_BUFFER_BARRIER` syncs.
            {
                let _tp_buf =
                    super::super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                        Some(true),
                    );
                with(list_raw, |s| s.record_open = Some(WHOLE));
                run_two_pass_plan(list_raw, list, &plan_whole, &rec, 0x10000, 2048, |_, _, _| Ok(()))
                    .unwrap();
                let ev_whole = std::mem::take(&mut *recorded.lock().unwrap());
                assert_eq!(
                    ev_whole,
                    vec![
                        Ev::Buffer(D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING),
                        Ev::Buffer(D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_ALL_SHADING),
                        Ev::Buffer(D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING),
                    ]
                );

                // 2. Records::Halves with `UCL_ENHANCED_TP_BUF_BARRIER=1`: keeps exact Halves buffer barrier.
                with(list_raw, |s| s.record_open = None);
                let plan_halves = two_pass_plan(2, Records::Halves, None);
                run_two_pass_plan(list_raw, list, &plan_halves, &rec, 0x10000, 2048, |_, _, _| Ok(()))
                    .unwrap();
                let ev_halves = std::mem::take(&mut *recorded.lock().unwrap());
                let both = D3D12_BARRIER_SYNC(
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0,
                );
                assert_eq!(
                    ev_halves,
                    vec![
                        Ev::Buffer(D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_ALL_SHADING),
                        Ev::Buffer(both, both),
                    ]
                );
            }
            forget(list_raw);
        }
    }

    #[test]
    fn parse_batch_records_bytes_clamps_and_fits_large_batches() {
        const MIB: u64 = 1 << 20;
        // Unset / empty / non-numeric keep default (32..=64 MiB).
        assert_eq!(parse_batch_records_bytes(None), None);
        assert_eq!(parse_batch_records_bytes(Some("")), None);
        assert_eq!(parse_batch_records_bytes(Some("not-a-number")), None);
        assert_eq!(default_batch_records_bytes(512 * MIB), 64 * MIB);
        assert_eq!(default_batch_records_bytes(1024 * MIB), 64 * MIB);

        // Explicit env values clamp strictly to 16..=256 MiB.
        assert_eq!(parse_batch_records_bytes(Some("0")), Some(16 * MIB));
        assert_eq!(parse_batch_records_bytes(Some("8")), Some(16 * MIB));
        assert_eq!(parse_batch_records_bytes(Some("16")), Some(16 * MIB));
        assert_eq!(parse_batch_records_bytes(Some(" 128 ")), Some(128 * MIB));
        assert_eq!(parse_batch_records_bytes(Some("256")), Some(256 * MIB));
        assert_eq!(parse_batch_records_bytes(Some("512")), Some(256 * MIB));

        // At 128 MiB, 18 MiB per draw fits 7 draws/run (126 <= 128) instead of 3 at 64 MiB.
        let cap_128 = parse_batch_records_bytes(Some("128")).unwrap();
        let per_draw = 18 * MIB;
        assert_eq!(cap_128 / per_draw, 7);
        assert!(default_batch_records_bytes(1024 * MIB) / per_draw <= 3);

        // `effective_batch_records_bytes` keeps 128 MiB intact at a 256 MiB budget (record_cap=240 MiB)
        // while clamping 256 MiB down to 240 MiB so batch allocation never fails to unsliced 32 MiB.
        assert_eq!(effective_batch_records_bytes(Some(128 * MIB), 256 * MIB), 128 * MIB);
        assert_eq!(effective_batch_records_bytes(Some(256 * MIB), 256 * MIB), 240 * MIB);
        assert_eq!(effective_batch_records_bytes(Some(256 * MIB), 512 * MIB), 256 * MIB);
        assert_eq!(effective_batch_records_bytes(None, 512 * MIB), 64 * MIB);
    }
}
