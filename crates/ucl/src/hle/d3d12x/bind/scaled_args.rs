//! ExecuteIndirect arguments scaled on the GPU for two-pass draws, and the buffers they are written to.
use super::*;

/// The pass that rewrites a two-pass ExecuteIndirect's arguments, on UCL's ABI: u0 = `count`,
/// `stride`, `offset` (of the DispatchMesh argument), `split`, `cap` (groups per slice with a
/// record), and where the commands are (u2) and go (u3), in bytes. With dword 11 (`slices`,
/// defaulting to 1 when 0), each command goes out `slices` times (each slice at `2 · count ·
/// stride` bytes: compute commands then mesh commands), partitioning `raw_n` into contiguous
/// chunks of at most `cap` groups (`sl * cap .. min(raw_n, (sl + 1) * cap)`), all in X so both
/// passes find a slice's record by `gid.x` and pass 1 computes `console_gid = gid.x + group_base`
/// via `IO_MESH_GROUP_BASE`. With a count buffer (u0 dword 7 set: the count at dword 8's byte
/// offset in u4), the commands past its count get no groups. With dword 10 set, the vertices of a
/// record, a Draw of as many instances as the command has groups follows for each
/// (`TwoPassDraw::Vertices`), at 16 bytes each behind the mesh pass's commands.
pub(in crate::hle::d3d12x) const SCALE_ARGS_HLSL: &str = r#"RWByteAddressBuffer io : register(u0);
RWByteAddressBuffer fb : register(u1);
RWByteAddressBuffer src : register(u2);
RWByteAddressBuffer dst : register(u3);
RWByteAddressBuffer cnt : register(u4);
[numthreads(64, 1, 1)]
void main(uint tid : SV_DispatchThreadID) {
    uint count = io.Load(0), stride = io.Load(4), offset = io.Load(8), split = io.Load(12), cap = io.Load(16);
    if (tid >= count) return;
    uint slices = max(io.Load(44), 1u);
    uint live = io.Load(28) != 0u ? min(count, cnt.Load(io.Load(32))) : count;
    uint s = io.Load(20) + tid * stride;
    uint dst_base = io.Load(24);
    uint3 g = 0u;
    // An inactive command can have undefined dimensions. Keep all lanes in the feedback
    // reduction and preserve non-dispatch words such as root constants for the companion.
    [branch] if (tid < live) g = src.Load3(s + offset);
    uint raw_n = 0u;
    if (g.x != 0u && g.y != 0u && g.z != 0u) {
        uint lim = 0xFFFFFFFDu;
        raw_n = min(g.x, lim);
        raw_n = g.y > lim / raw_n ? lim : raw_n * g.y;
        raw_n = g.z > lim / raw_n ? lim : raw_n * g.z;
    }
    uint total_cap = cap != 0u && slices > 0xFFFFFFFDu / cap ? 0xFFFFFFFDu : cap * slices;
    uint n0 = min(raw_n, cap);
    uint fb_word = io.Load(36);
    uint fb_slot = fb_word & 65535u;
    uint stats_word = fb_word >> 16;
    if (fb_slot != 0u) {
        bool over = raw_n > total_cap;
        uint wave_over = WaveActiveCountBits(over);
        uint wave_excess = WaveActiveSum(over ? raw_n - total_cap : 0u);
        uint wave_max = WaveActiveMax(raw_n + 1u);
        // Count output command slots, including the inactive tail. No CPU readback
        // beyond the existing feedback copy and no additional atomics unless enabled.
        if (stats_word != 0u && slices > 1u) {
            uint used = (raw_n == 0u || cap == 0u) ? 0u : min(slices, 1u + (raw_n - 1u) / max(1u, cap));
            uint planned = WaveActiveSum(slices);
            uint active = WaveActiveSum(used);
            if (WaveIsFirstLane()) {
                fb.InterlockedAdd(stats_word * 4u, planned);
                fb.InterlockedAdd((stats_word + 1u) * 4u, active);
            }
        }
        if (WaveIsFirstLane()) {
            uint prev;
            if (wave_over != 0u) {
                fb.InterlockedAdd(0u, wave_over);
                fb.InterlockedAdd(4u, wave_excess);
            }
            fb.InterlockedMax((fb_slot + 1u) * 4u, wave_max, prev);
        }
    }
    uint slice_bytes = 2u * count * stride;
    for (uint sl = 0u; sl < slices; sl++) {
        uint base = dst_base + sl * slice_bytes;
        uint d = base + tid * stride;
        uint m = d + count * stride;
        for (uint i = 0u; i < stride; i += 4u) {
            if (i >= offset && i - offset < 12u) continue;
            uint w = src.Load(s + i);
            dst.Store(d + i, w);
            dst.Store(m + i, w);
        }
        uint start = sl * cap;
        uint sn = raw_n > start ? min(raw_n - start, cap) : 0u;
        dst.Store3(d + offset, uint3(sn, 1u, 1u));
        dst.Store3(m + offset, uint3(sn * split, 1u, 1u));
    }
    uint vertices = io.Load(40);
    if (vertices != 0u) dst.Store4(dst_base + slice_bytes * slices + tid * 16u, uint4(vertices, n0, 0u, 0u));
}
"#;

/// D3D12_DRAW_ARGUMENTS
pub(super) const DRAW_COMMAND_BYTES: u64 = 16;

/// Insert-once per-key cache: runs `make` outside `cache`'s lock, keeps the first entry inserted
/// for `key` (never overwriting or releasing a winning object already handed out to callers),
/// drops any racing duplicate outside the lock, and returns a clone of the winning cached value.
fn cache_get_or_try_insert<K, V, E>(
    cache: &Mutex<Option<HashMap<K, V>>>,
    key: K,
    make: impl FnOnce() -> Result<V, E>,
) -> Result<V, E>
where
    K: Eq + std::hash::Hash,
    V: Clone,
{
    if let Some(hit) = cache.lock().unwrap().as_ref().and_then(|m| m.get(&key).cloned()) {
        return Ok(hit);
    }
    let created = make()?;
    let (winner, loser) = {
        let mut g = cache.lock().unwrap();
        let map = g.get_or_insert_with(HashMap::new);
        match map.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => (e.get().clone(), Some(created)),
            std::collections::hash_map::Entry::Vacant(e) => {
                let winner = e.insert(created).clone();
                (winner, None)
            }
        }
    };
    drop(loser);
    Ok(winner)
}

/// The command signature of one Draw (`SCALE_ARGS_HLSL`'s last commands), made once a device.
pub(super) unsafe fn draw_signature(dev: &ID3D12Device) -> Result<ID3D12CommandSignature, String> {
    static CACHE: Mutex<Option<HashMap<usize, ID3D12CommandSignature>>> = Mutex::new(None);
    let key = dev.as_raw() as usize;
    cache_get_or_try_insert(&CACHE, key, || {
        let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, ..Default::default() };
        let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: DRAW_COMMAND_BYTES as u32, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 };
        let mut sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(&desc, None, &mut sig).map_err(|e| format!("draw command signature: {e}"))?;
        sig.ok_or_else(|| "draw command signature".to_owned())
    })
}

pub(super) unsafe fn scale_indirect_pipeline(dev: &ID3D12Device) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    static CACHE: Mutex<Option<HashMap<usize, (ID3D12RootSignature, ID3D12PipelineState)>>> = Mutex::new(None);
    let key = dev.as_raw() as usize;
    cache_get_or_try_insert(&CACHE, key, || {
        let dxil = crate::gpu::recomp::dxc::compile_cached(SCALE_ARGS_HLSL, "main", "cs_6_6")?.0;
        let rs = crate::gpu::recomp::pso::abi_root_signature(dev, false)?;
        let mut cdesc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const c_void, BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let res_pso: Result<ID3D12PipelineState, _> = dev.CreateComputePipelineState(&cdesc);
        std::mem::ManuallyDrop::drop(&mut cdesc.pRootSignature);
        let pso = res_pso.map_err(|e| format!("scale pso create: {e}"))?;
        super::super::dred::name(pso.as_raw() as usize, "ucl scale-args");
        Ok((rs, pso))
    })
}

/// Diagnostic addresses captured while preparing a two-pass argument rewrite (`UCL_DRED_EI=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ScaleInfo {
    pub(super) src_va: u64,
    pub(super) count_va: u64,
    pub(super) consts_va: u64,
    pub(super) dst_va: u64,
    pub(super) scratch_id: u64,
    pub(super) src_buf: (usize, u64),
    pub(super) count_buf: Option<(usize, u64)>,
}

/// `bytes` of this recording's scratch blocks (COMMON between uses): the block, the offset, and
/// its `gpu_history` id (`0` when `UCL_DRED_EI` is off). Past `SCRATCH_CAP` a recording gets no
/// more.
pub(super) unsafe fn scratch_args_with_id(this: *mut c_void, dev: &ID3D12Device, bytes: u64) -> Result<(ID3D12Resource, u64, u64), String> {
    let bytes = bytes.next_multiple_of(256);
    if let Some(r) = with(this, |s| {
        let (b, cap) = s.scratch.as_ref()?;
        (s.scratch_used + bytes <= *cap).then(|| {
            s.scratch_used += bytes;
            (b.clone(), s.scratch_used - bytes, s.scratch_id)
        })
    }) {
        return Ok(r);
    }
    let size = bytes.max(SCRATCH_BLOCK);
    let remaining = SCRATCH_CAP.saturating_sub(with(this, |s| s.scratch_taken));
    if size > remaining {
        return Err(format!("its rewritten arguments are past {} MiB this recording", SCRATCH_CAP >> 20));
    }
    let cap = two_pass_cap();
    let block = acquire_two_pass_buf_with_cap(dev, size, remaining, remaining, "two-pass argument scratch", cap, FENCE_WAIT_LIMIT)?
        .ok_or_else(|| refuse_two_pass("two-pass argument scratch", size, cap, cap))?;
    let b = block.res.clone();
    let block_id = block.id;
    let dred_ei = super::super::dred::dred_ei();
    let (raw, id, block_bytes, va) = if dred_ei {
        (block.res.as_raw() as usize, block_id, block.bytes, block.res.GetGPUVirtualAddress())
    } else {
        (0, 0, 0, 0)
    };
    let taken = with(this, |s| {
        mark_two_pass_tracking(this, &mut s.res_untracked);
        s.scratch_taken += block.bytes;
        s.scratch_used = bytes;
        s.scratch = Some((block.res.clone(), block.bytes));
        s.scratch_id = block_id;
        s.scratch_in_args = false;
        s.res_retired.push(block);
        dred_ei.then(|| (swap_hold(raw, id, block_bytes, va, this as usize, s.serial), s.serial))
    });
    if let Some((prev, serial)) = taken {
        finish_take(prev, this as usize, serial);
    }
    track_two_pass_list(this as usize);
    Ok((b, 0, block_id))
}

/// `bytes` of this recording's scratch blocks (COMMON between uses): the block and the offset.
/// Past `SCRATCH_CAP` a recording gets no more.
#[cfg(test)]
pub(super) unsafe fn scratch_args(this: *mut c_void, dev: &ID3D12Device, bytes: u64) -> Result<(ID3D12Resource, u64), String> {
    let (b, off, _) = scratch_args_with_id(this, dev, bytes)?;
    Ok((b, off))
}

/// The root UAVs of the pass that rewrites a two-pass ExecuteIndirect's arguments
/// (`SCALE_ARGS_HLSL`), as (root slot, GPU address): every view its program declares gets one.
///
/// u1 holds feedback (`IndirectFeedback::gpu`) and u4 holds the count (`SCALE_ARGS_HLSL` reads
/// them conditionally) – but the root signature was just set, so any left-out slot holds nothing
/// and a driver prefetch from GPU address 0 removes the device on NVIDIA (0x887A0006). When
/// absent, both name `consts`, which are always valid.
pub(super) fn scale_views(consts: u64, fb: Option<u64>, src: u64, dst: u64, count: Option<u64>) -> [(u32, u64); 5] {
    [(0, consts), (1, fb.unwrap_or(consts)), (2, src), (3, dst), (4, count.unwrap_or(consts))]
}

/// How many of the `max` commands of `stride` bytes an ExecuteIndirect may run lie in the `n` bytes
/// behind its arguments' offset. With a count buffer the GPU runs the smaller of the count and the
/// maximum: a title whose count fits its buffer gets the same draws from a maximum cut to the
/// buffer. (The PC's runtime refuses such a maximum; that the console takes it is not proven.)
pub(super) fn commands_in(n: usize, stride: u32, max: u32) -> u32 {
    (n / (stride as usize).max(1)).min(max as usize) as u32
}

/// An ExecuteIndirect with a count buffer asked for `max` commands at most and its arguments' `n`
/// bytes hold `fits`.
pub(super) fn note_clamped_indirect(max: u32, fits: u32, n: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed) + 1;
    if k <= 4 || k.is_power_of_two() {
        crate::xlog_info!("D3D12.X: two-pass ExecuteIndirect: a maximum of {max} commands cut to the {fits} its argument buffer holds ({n} B, {k} such calls so far)");
    }
}

/// Whether a skipped two-pass ExecuteIndirect is worth a line: the first 4 of a reason (`e` up to its
/// figures in parentheses) and then each power of two, with their number.
pub(super) fn indirect_skip_to_log(e: &str) -> Option<u64> {
    static SEEN: std::sync::Mutex<std::collections::BTreeMap<String, u64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
    let reason = e.split(" (").next().unwrap_or(e);
    let mut g = SEEN.lock().unwrap();
    let n = g.entry(reason.to_owned()).or_default();
    *n += 1;
    (*n <= 4 || n.is_power_of_two()).then_some(*n)
}

/// Pure planner for `make_scaled_args_buffer` scoped input UAV barriers: collects the unique
/// resource handles covering `src` (and optional `count`) ONLY when every range lies inside a UMA
/// window, has zero overlapping placed VRAM resources, and has at most one overlapping console
/// buffer (which is included alongside its window when UAV-capable). Returns `None` to fall back
/// to global `UAV(NULL)` on any ambiguity, aliasing, or missing UMA window.
pub(super) fn plan_scaled_args_barriers(
    enabled: bool,
    src_win: Option<usize>,
    src_placement_overlap: bool,
    src_buf: Option<Result<Option<(usize, bool)>, ()>>,
    has_count: bool,
    count_win: Option<usize>,
    count_placement_overlap: bool,
    count_buf: Option<Result<Option<(usize, bool)>, ()>>,
) -> Option<Vec<usize>> {
    if !enabled || src_placement_overlap {
        return None;
    }
    let w1 = src_win.filter(|&w| w != 0)?;
    let b1 = src_buf?.ok()?;
    let mut out = Vec::with_capacity(4);
    out.push(w1);
    match b1 {
        Some((b, true)) => {
            if b != 0 && !out.contains(&b) {
                out.push(b);
            }
        }
        Some((_, false)) => return None,
        None => {}
    }
    if has_count {
        if count_placement_overlap {
            return None;
        }
        let w2 = count_win.filter(|&w| w != 0)?;
        let b2 = count_buf?.ok()?;
        if !out.contains(&w2) {
            out.push(w2);
        }
        match b2 {
            Some((b, true)) => {
                if b != 0 && !out.contains(&b) {
                    out.push(b);
                }
            }
            Some((_, false)) => return None,
            None => {}
        }
    }
    Some(out)
}

/// Scoped input UAV barrier handles returned by [`probe_scaled_args_barriers`]:
/// - `barriers`: deduplicated UMA window + unique UAV console buffer handles to emit barriers on.
/// - `retain`: non-UMA-window console buffer handles inside `barriers` that MUST be retained on
///   the command list until GPU execution completes (`list_x::retain_depth_uav_resources`) so the
///   GPU never observes a destroyed `ID3D12Resource` if the title releases the buffer early.
pub(super) struct ScopedArgsBarriers {
    pub(super) barriers: Vec<ID3D12Resource>,
    pub(super) retain: Vec<ID3D12Resource>,
}

/// Probe scoped input UAV barrier resources for one `SCALE_ARGS_HLSL` dispatch reading
/// `[src, src + src_len)` (and optional 4-byte `count`). Callers are responsible for checking
/// their own feature switch (`scoped_indirect_barriers_enabled` or
/// `scoped_batch_indirect_barriers_enabled`). Returns `None` to fall back conservatively to
/// global `UAV(NULL)` whenever any range lacks a UMA window, overlaps a placed VRAM resource,
/// overlaps multiple aliased console buffers or a released buffer pending in `late_release`,
/// hits lock contention, or fails a COM borrow.
pub(super) unsafe fn probe_scaled_args_barriers(
    list: *mut c_void,
    src: usize,
    src_len: usize,
    count: Option<usize>,
) -> Option<ScopedArgsBarriers> {
    let src_len = src_len.max(4);
    let probe_buf = |va: usize, len: usize| -> Option<Result<Option<(ID3D12Resource, bool)>, ()>> {
        use super::super::real::UniqueConsoleBuffer;
        match super::super::real::try_unique_console_buffer_at_va(va, len)? {
            UniqueConsoleBuffer::None => Some(Ok(None)),
            UniqueConsoleBuffer::Ambiguous => Some(Err(())),
            UniqueConsoleBuffer::Unique(strong) => {
                // Fail closed whenever a direct console-buffer write (`CopyBufferRegion`,
                // `CopyResource`, `ResolveQueryData`, `CopyTiles`, etc.) is pending on `list` for
                // this handle: legacy `UAV(console_buf)` does not flush prior `COPY_DEST` writes.
                if super::super::list_x::has_pending_direct_console_buf_write_to(
                    list,
                    strong.as_raw() as usize,
                ) {
                    return Some(Err(()));
                }
                // `strong` owns a live COM ref cloned while holding `UMA_BUFFERS`, so `GetDesc()`
                // runs lock-free after releasing `UMA_BUFFERS` with zero UAF risk.
                let uav = (strong.GetDesc().Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0;
                Some(Ok(Some((strong, uav))))
            }
        }
    };
    let src_win = super::super::real::uma_window_buffer_gpu(src, src_len).map(|(r, _)| r);
    if src_win.is_some_and(|w| super::super::list_x::has_pending_direct_console_buf_write_to(list, w)) {
        return None;
    }
    let src_pl = super::super::placements::try_any_placement_overlaps_va(src, src_len).unwrap_or(true)
        || crate::hle::kernelx::mirrors::blocks_scoped_barrier(src, src_len);
    let src_buf = probe_buf(src, src_len);
    let (cnt_win, cnt_pl, cnt_buf) = match count {
        Some(c) => {
            let cw = super::super::real::uma_window_buffer_gpu(c, 4).map(|(r, _)| r);
            if cw.is_some_and(|w| super::super::list_x::has_pending_direct_console_buf_write_to(list, w)) {
                return None;
            }
            (
                cw,
                super::super::placements::try_any_placement_overlaps_va(c, 4).unwrap_or(true)
                    || crate::hle::kernelx::mirrors::blocks_scoped_barrier(c, 4),
                probe_buf(c, 4),
            )
        }
        None => (None, false, None),
    };
    let to_plan = |entry: &Option<Result<Option<(ID3D12Resource, bool)>, ()>>| -> Option<Result<Option<(usize, bool)>, ()>> {
        entry.as_ref().map(|r| match r {
            Ok(Some((res, uav))) => Ok(Some((res.as_raw() as usize, *uav))),
            Ok(None) => Ok(None),
            Err(()) => Err(()),
        })
    };
    let raws = plan_scaled_args_barriers(
        true,
        src_win,
        src_pl,
        to_plan(&src_buf),
        count.is_some(),
        cnt_win,
        cnt_pl,
        to_plan(&cnt_buf),
    )?;
    // Move already-owned strong console-buffer handles directly into `barriers` + `retain`, and
    // clone only process-lifetime UMA window handles (`UMA_BUFFER`). Never borrow an unlocked raw
    // console-buffer pointer.
    let mut console_refs: Vec<ID3D12Resource> = Vec::with_capacity(2);
    if let Some(Ok(Some((res, true)))) = src_buf {
        console_refs.push(res);
    }
    if let Some(Ok(Some((res, true)))) = cnt_buf {
        console_refs.push(res);
    }
    let mut barriers = Vec::with_capacity(raws.len());
    let mut retain = Vec::with_capacity(console_refs.len());
    for raw in raws {
        if let Some(pos) = console_refs.iter().position(|r| r.as_raw() as usize == raw) {
            let res = console_refs.swap_remove(pos);
            retain.push(res.clone());
            barriers.push(res);
        } else {
            let p = raw as *mut c_void;
            barriers.push(ID3D12Resource::from_raw_borrowed(&p).cloned()?);
        }
    }
    (!barriers.is_empty()).then_some(ScopedArgsBarriers { barriers, retain })
}

/// The arguments of `max` commands at UMA address `src`, rewritten for the two passes
/// (`SCALE_ARGS_HLSL`) into a scratch block: the block (INDIRECT_ARGUMENT until the caller puts
/// it back to COMMON; with `batch` it stays there until the next rewrite into it,
/// `State::scratch_in_args`) and where the compute pass's commands are; the mesh pass's follow them,
/// and Draws after those when `vertices` (of a record) is not 0.
///
/// They are read through the memory window over them, as translated shaders read memory, not
/// through the title's buffer: its state on the PC is the title's and not known here. So is the
/// count (`count`: its UMA address, when the title gave a count buffer).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn make_scaled_args_buffer(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    src: usize,
    count: Option<usize>,
    max: u32,
    stride: u32,
    mesh_offset: u32,
    split: u32,
    cap: u32,
    vertices: u32,
    batch: bool,
    fb_va: Option<u64>,
    fb_slot: u32,
) -> Result<(ID3D12Resource, u64, ScaleInfo), String> {
    let (rewrite, dst, dst_off, info) = prepare_scaled_args(this, src, count, max, stride, mesh_offset, split, cap, vertices, fb_va, fb_slot)?;
    // the title's writes of the arguments before this (`fresh_indirect_arguments`): when enabled
    // and all console inputs (`src` and optional `count`) lie inside UMA window buffer(s) with no
    // overlapping placed VRAM resource or multi-buffer alias, scope the UAV barrier(s) to those
    // window (and optional unique UAV-capable console buffer) resource(s) and combine with `&dst`.
    let before = if batch {
        scratch_state(with(this, |s| s.scratch_in_args))
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let scoped_handles = if super::super::barrier_stats::scoped_indirect_barriers_enabled() {
        probe_scaled_args_barriers(
            this,
            src,
            (max as usize).saturating_mul(stride as usize),
            count,
        )
    } else {
        None
    };
    if let Some(scoped) = scoped_handles {
        super::super::barrier_stats::note_uav_null_elided_scoped(1);
        emit_scoped_uavs_and_transition(list, &scoped.barriers, &dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if !scoped.retain.is_empty() {
            super::super::list_x::retain_depth_uav_resources(this as usize, scoped.retain);
        }
    } else if batch {
        emit_uav_and_transition(list, None, &dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    } else {
        emit_uav_barrier(list, None);
        emit_transition(list, &dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    let (rs_raw, pso_raw) = (rewrite.rs as *mut c_void, rewrite.pso as *mut c_void);
    invalidate_pc_root_cache(this, false);
    list.SetComputeRootSignature(ID3D12RootSignature::from_raw_borrowed(&rs_raw));
    list.SetPipelineState(ID3D12PipelineState::from_raw_borrowed(&pso_raw));
    for (slot, va) in rewrite.views {
        list.SetComputeRootUnorderedAccessView(slot, va);
    }
    // Internal `SCALE_ARGS_HLSL` dispatch writes only UCL-private `dst` (synced by the transition
    // right below); caller's title `ExecuteIndirect` marks `uav_dirty`.
    list.Dispatch(rewrite.groups, 1, 1);
    emit_transition(list, &dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    if batch {
        with(this, |s| s.scratch_in_args = true);
    }
    Ok((dst, dst_off, info))
}

/// The pass that rewrites an ExecuteIndirect's arguments as bound (`SCALE_ARGS_HLSL`): its root
/// signature and pipeline (made once a device, kept), root views and groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rewrite {
    pub(super) rs: usize,
    pub(super) pso: usize,
    pub(super) views: [(u32, u64); 5],
    pub(super) groups: u32,
}

/// `make_scaled_args_buffer` up to what it records: the rewrite's constants in unified memory,
/// its place in a scratch block, the block and the offset (single slice).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn prepare_scaled_args(
    this: *mut c_void,
    src: usize,
    count: Option<usize>,
    max: u32,
    stride: u32,
    mesh_offset: u32,
    split: u32,
    cap: u32,
    vertices: u32,
    fb_va: Option<u64>,
    fb_slot: u32,
) -> Result<(Rewrite, ID3D12Resource, u64, ScaleInfo), String> {
    prepare_scaled_args_sliced(this, src, count, max, stride, mesh_offset, split, cap, vertices, fb_va, fb_slot, 1)
}

/// Multi-slice variant of [`prepare_scaled_args`]: writes `slices` (`>= 1`) pairs of
/// `(compute, mesh)` indirect commands back-to-back into the scratch block, partitioning `raw_n`
/// across slices of at most `cap` groups each.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn prepare_scaled_args_sliced(
    this: *mut c_void,
    src: usize,
    count: Option<usize>,
    max: u32,
    stride: u32,
    mesh_offset: u32,
    split: u32,
    cap: u32,
    vertices: u32,
    fb_va: Option<u64>,
    fb_slot: u32,
    slices: u32,
) -> Result<(Rewrite, ID3D12Resource, u64, ScaleInfo), String> {
    let slices = slices.max(1);
    let dev = super::super::real::list_device(this).ok_or("no device")?;
    let (rs, pso) = scale_indirect_pipeline(&dev)?;
    let u = crate::gpu::uma::get().ok_or("no unified memory")?;
    let commands = (max as u64).saturating_mul(stride as u64);
    // only the GPU reads them: in a GPU view too, once its tiles are asked for
    want_view(super::super::view_want::Path::MemoryOp, src as u64, commands);
    let src_buf = super::super::real::uma_window_buffer_gpu(src, commands as usize).ok_or("the indirect arguments are not in one memory window")?;
    let src_va = super::super::real::uma_va_of(src).ok_or("unified memory is not open on the GPU")?;
    let (count_va, count_buf) = match count {
        Some(p) => {
            want_view(super::super::view_want::Path::MemoryOp, p as u64, 4);
            let cb = super::super::real::uma_window_buffer_gpu(p, 4).ok_or("the indirect count is not in a memory window")?;
            (Some(super::super::real::uma_va_of(p).ok_or("unified memory is not open on the GPU")?), Some(cb))
        }
        None => (None, None),
    };
    let draws = if vertices != 0 { max as u64 * DRAW_COMMAND_BYTES } else { 0 };
    let dst_bytes = commands.saturating_mul(2).saturating_mul(slices as u64).saturating_add(draws);
    let (dst, dst_off, scratch_id) = scratch_args_with_id(this, &dev, dst_bytes)?;
    let word = feedback_word(fb_slot, slices, slices > 1 && slice_stats_enabled());
    let const_words = [max, stride, mesh_offset, split, cap, 0, 0, count_va.is_some() as u32, 0, word, vertices, slices];
    let mut consts = [0u8; 12 * 4];
    for (k, w) in const_words.into_iter().enumerate() {
        consts[k * 4..k * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let p = with(this, |s| s.arena.take(u, consts.len(), 256, &mut s.uma)).ok_or("unified memory is full")?;
    std::ptr::copy_nonoverlapping(consts.as_ptr(), p, consts.len());
    let consts_va = super::super::real::uma_va_of(p as usize).ok_or("unified memory is not open on the GPU")?;
    let dst_va = dst.GetGPUVirtualAddress() + dst_off;
    let views = scale_views(consts_va, fb_va, src_va, dst_va, count_va);
    let info = if super::super::dred::dred_ei() {
        ScaleInfo { src_va, count_va: count_va.unwrap_or(0), consts_va, dst_va, scratch_id, src_buf, count_buf }
    } else {
        ScaleInfo::default()
    };
    // (the pair is the device's for good: `scale_indirect_pipeline` keeps it)
    Ok((Rewrite { rs: rs.as_raw() as usize, pso: pso.as_raw() as usize, views, groups: max.div_ceil(64) }, dst, dst_off, info))
}

/// The state the scratch block of a recording is in before a rewrite: INDIRECT_ARGUMENT when the
/// last two-pass ExecuteIndirect left it there (`two_pass_batch`), else COMMON. A block left in
/// INDIRECT_ARGUMENT when the recording moves on to another, or closes, is a buffer: it decays to
/// COMMON when its ExecuteCommandLists is done, before another recording can take it (`FREE_RES`
/// takes back a recording's blocks at its allocator's reset).
pub(super) fn scratch_state(in_args: bool) -> D3D12_RESOURCE_STATES {
    if in_args {
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
    } else {
        D3D12_RESOURCE_STATE_COMMON
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};

    struct Sentinel {
        dropped: Arc<AtomicBool>,
    }

    impl Drop for Sentinel {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn cache_get_or_try_insert_never_overwrites_winner_under_concurrent_race() {
        const THREADS: usize = 16;
        static TEST_CACHE: Mutex<Option<HashMap<usize, Arc<Sentinel>>>> = Mutex::new(None);
        let key = 0x5CA1_E001usize;
        let start = Arc::new(Barrier::new(THREADS));
        let created = Arc::new(Barrier::new(THREADS));

        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let start = start.clone();
            let created = created.clone();
            handles.push(std::thread::spawn(move || {
                start.wait();
                let val = cache_get_or_try_insert(&TEST_CACHE, key, || {
                    let s = Arc::new(Sentinel { dropped: Arc::new(AtomicBool::new(false)) });
                    // Force all racing threads to have constructed distinct candidates before any
                    // thread re-acquires the cache mutex.
                    created.wait();
                    Ok::<_, ()>(s)
                })
                .unwrap();
                let ptr = Arc::as_ptr(&val) as usize;
                let flag = val.dropped.clone();
                // Drop local clone right away: only the cache entry keeps the winner alive.
                drop(val);
                (ptr, flag)
            }));
        }

        let results: Vec<(usize, Arc<AtomicBool>)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let winner_ptr = results[0].0;
        for (idx, (ptr, flag)) in results.iter().enumerate() {
            assert_eq!(*ptr, winner_ptr, "thread {idx} received a non-winning candidate (potential UAF)");
            assert!(!flag.load(Ordering::SeqCst), "thread {idx} received a dropped winner");
        }
        // Clean up the test entry after assertions.
        TEST_CACHE.lock().unwrap().as_mut().unwrap().remove(&key);
    }

    #[test]
    fn draw_signature_and_scale_pipeline_return_identical_com_pointers_across_threads() {
        let _warp_guard = super::super::tests::lock_warp_tests();
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
            return;
        };
        const THREADS: usize = 8;
        let barrier = Arc::new(Barrier::new(THREADS));
        let dev_raw = dev.as_raw() as usize;
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                unsafe {
                    let raw = dev_raw as *mut c_void;
                    let d = ID3D12Device::from_raw_borrowed(&raw).unwrap();
                    let sig = draw_signature(d).unwrap();
                    let (rs, pso) = scale_indirect_pipeline(d).unwrap();
                    (sig.as_raw() as usize, rs.as_raw() as usize, pso.as_raw() as usize)
                }
            }));
        }
        let results: Vec<(usize, usize, usize)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let first = results[0];
        assert_ne!(first.0, 0);
        assert_ne!(first.1, 0);
        assert_ne!(first.2, 0);
        for (i, r) in results.iter().enumerate() {
            assert_eq!(*r, first, "thread {i} saw mismatched cached COM pointers");
        }
    }

    #[test]
    fn scaled_args_barrier_plan_falls_back_to_global_for_placed_or_aliased_ranges() {
        // Clean UMA src + count in different windows, unique UAV console buffers -> deduplicated list.
        assert_eq!(
            plan_scaled_args_barriers(
                true,
                Some(0x10),
                false,
                Some(Ok(Some((0xA0, true)))),
                true,
                Some(0x20),
                false,
                Some(Ok(Some((0xA0, true)))),
            ),
            Some(vec![0x10, 0xA0, 0x20]),
        );
        // Overlapping placed VRAM resource on src or count -> global fallback (None).
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), true, Some(Ok(None)), false, None, false, None),
            None
        );
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(None)), true, Some(0x20), true, Some(Ok(None))),
            None
        );
        // Multiple aliased console buffers (`Err(())`) or lock contention (`None`) -> global fallback.
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), false, Some(Err(())), false, None, false, None),
            None
        );
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), false, None, false, None, false, None),
            None
        );
        // Missing UMA window on src or count -> global fallback.
        assert_eq!(
            plan_scaled_args_barriers(true, None, false, Some(Ok(None)), false, None, false, None),
            None
        );
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(None)), true, None, false, Some(Ok(None))),
            None
        );
        // Non-UAV console buffer on src or count -> global fallback (could hold direct Copy/Resolve writes).
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(Some((0xB0, false)))), false, None, false, None),
            None
        );
        assert_eq!(
            plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(None)), true, Some(0x20), false, Some(Ok(Some((0xB0, false))))),
            None
        );
    }

    #[test]
    fn unique_console_buffer_clones_strong_ref_under_lock_and_fails_closed_on_late_release() {
        use std::sync::atomic::AtomicUsize;

        #[repr(C)]
        struct FakeComBuf {
            vtable: *const usize,
            refs: AtomicUsize,
        }
        unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
            (*(this as *mut FakeComBuf)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
        }
        unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
            ((*(this as *mut FakeComBuf)).refs.fetch_sub(1, Ordering::SeqCst) - 1) as u32
        }

        let vt = [0usize, fake_add_ref as usize, fake_release as usize];
        let buf1 = FakeComBuf { vtable: vt.as_ptr(), refs: AtomicUsize::new(1) };
        let buf2 = FakeComBuf { vtable: vt.as_ptr(), refs: AtomicUsize::new(1) };
        let raw1 = (&buf1 as *const FakeComBuf) as usize;
        let raw2 = (&buf2 as *const FakeComBuf) as usize;

        // Distinct high VA ranges isolated from other parallel tests.
        let va1 = 0x6E57_1000_0000usize;
        let va_other = 0x6E57_2000_0000usize;
        let dead_writer = 0x6E57_DEAD_0001usize;

        struct Cleanup(usize, usize, usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                crate::hle::d3d12x::real::set_test_console_buffer(self.0, None);
                crate::hle::d3d12x::real::set_test_console_buffer(self.1, None);
                crate::hle::d3d12x::real::forget_late_release_uma_buffer(self.2);
            }
        }
        let _cleanup = Cleanup(raw1, raw2, dead_writer);

        let probe_unique = |va: usize, len: usize| -> crate::hle::d3d12x::real::UniqueConsoleBuffer {
            for _ in 0..256 {
                if let Some(res) = unsafe { crate::hle::d3d12x::real::try_unique_console_buffer_at_va(va, len) } {
                    return res;
                }
                std::thread::yield_now();
            }
            panic!("UMA_BUFFERS remained contended");
        };

        // 1. Single live console buffer -> returns Unique(strong ID3D12Resource) cloned under lock.
        crate::hle::d3d12x::real::set_test_console_buffer(raw1, Some((va1, 4096)));
        assert_eq!(buf1.refs.load(Ordering::SeqCst), 1);
        match probe_unique(va1 + 64, 16) {
            crate::hle::d3d12x::real::UniqueConsoleBuffer::Unique(strong) => {
                assert_eq!(strong.as_raw() as usize, raw1);
                assert_eq!(buf1.refs.load(Ordering::SeqCst), 2, "must AddRef while holding UMA_BUFFERS");
                drop(strong);
                assert_eq!(buf1.refs.load(Ordering::SeqCst), 1, "dropping strong ref must Release cleanly");
            }
            other => panic!("expected Unique(buf1), got {other:?}"),
        }

        // 2. Second overlapping live console buffer -> Ambiguous (fail closed).
        crate::hle::d3d12x::real::set_test_console_buffer(raw2, Some((va1 + 32, 256)));
        assert!(matches!(
            probe_unique(va1 + 64, 16),
            crate::hle::d3d12x::real::UniqueConsoleBuffer::Ambiguous
        ));
        crate::hle::d3d12x::real::set_test_console_buffer(raw2, None);

        let probe_overlaps = |f: &dyn Fn() -> Option<bool>| -> bool {
            for _ in 0..256 {
                if let Some(v) = f() {
                    return v;
                }
                std::thread::yield_now();
            }
            panic!("UMA_BUFFERS remained contended");
        };

        // 3. Released writer still pending in `late_release` overlapping [va1, va1 + 4096) ->
        //    all overlap probes fail closed while unrelated ranges stay unaffected.
        crate::hle::d3d12x::real::note_test_late_release_uma_buffer(dead_writer, va1, 512);
        assert!(matches!(
            probe_unique(va1 + 64, 16),
            crate::hle::d3d12x::real::UniqueConsoleBuffer::Ambiguous
        ));
        assert!(probe_overlaps(&|| crate::hle::d3d12x::real::try_any_console_buffer_overlaps_va(va1 + 64, 16)));
        assert!(probe_overlaps(&|| crate::hle::d3d12x::real::try_any_other_console_buffer_overlaps_va(va1 + 64, 16, raw1)));
        assert!(matches!(
            probe_unique(va_other, 64),
            crate::hle::d3d12x::real::UniqueConsoleBuffer::None
        ));

        // 4. Once `late_release::dispose_resource_final` calls `forget_late_release_uma_buffer`,
        //    the range resolves back to `Unique(buf1)`.
        crate::hle::d3d12x::real::forget_late_release_uma_buffer(dead_writer);
        assert!(matches!(
            probe_unique(va1 + 64, 16),
            crate::hle::d3d12x::real::UniqueConsoleBuffer::Unique(strong) if strong.as_raw() as usize == raw1
        ));
        assert_eq!(buf1.refs.load(Ordering::SeqCst), 1);
    }
}
