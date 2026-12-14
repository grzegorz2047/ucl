//! How many records an indirect two-pass draw needs, read back from the GPU.
use super::*;

/// Smallest and largest record buffer. The smallest is an argument scratch block's size
/// (`SCRATCH_BLOCK`), so a freed one of either serves both.
pub(super) const RECORD_MIN: u64 = 256 << 10;
pub(super) const RECORD_MAX: u64 = 128 << 20;
/// Record bytes an ExecuteIndirect of two-pass commands asks for when cold (no GPU feedback yet):
/// a command's groups are known on the GPU only (`SCALE_ARGS_HLSL` keeps them to what fits).
pub(super) const INDIRECT_RECORDS: u64 = 32 << 20;

/// Bytes of a record buffer for `need` bytes of records: power-of-two / 1.5× half-step buckets
/// from `RECORD_MIN` (256 KiB) to `RECORD_MAX` (128 MiB). Cuts worst-case rounding waste from 2×
/// to 1.5× while keeping a small set of sizes for `FREE_RES` reuse.
pub(super) fn record_buffer_bytes(need: u64) -> u64 {
    let n = need.clamp(RECORD_MIN, RECORD_MAX);
    let p = n.next_power_of_two();
    let half = p >> 1;
    let mid = half + (half >> 1);
    if n <= mid && mid >= RECORD_MIN { mid } else { p }
}

/// Record bytes a two-pass ExecuteIndirect asks for: `INDIRECT_RECORDS`, or less when a command's
/// groups (at most 65 535 / `split` in X, `record_groups`) need less – the same groups fit.
pub(super) fn indirect_record_need(record_bytes: u64, split: u32) -> u64 {
    INDIRECT_RECORDS.min(record_bytes.saturating_mul(65_535 / split.max(1) as u64))
}

/// Minimum record-buffer slice reserved for a deferred `UCL_TWO_PASS_BATCH=2` indirect draw
/// with small records (`< 8 KiB`): 4 MiB fits 16 small indirect draws inside a 64 MiB batch
/// buffer (32 inside 128 MiB) while still giving 512–16,384+ group spike headroom.
pub(super) const BATCH_INDIRECT_MIN: u64 = 4 << 20;
/// Floor for previously frustum-culled (`hint = Some(0)`) indirect mesh draws whose record size
/// is `>= LARGE_RECORD_THRESHOLD` (8 KiB): 8 MiB covers 176+ groups at 47 KiB/record.
pub(super) const LARGE_RECORD_THRESHOLD: u64 = 8192;
pub(super) const LARGE_BATCH_INDIRECT_MIN: u64 = 8 << 20;

/// Record bytes sized from async GPU `SCALE_ARGS_HLSL` feedback (`hint_groups`): `None` (cold)
/// keeps the full `indirect_record_need` (no cold-start clamping); `Some(0)` takes
/// `RECORD_MIN.min(max_need)`; `Some(g)` reserves `2 × g` records up to `max_need`.
pub(super) fn indirect_record_need_hint(record_bytes: u64, split: u32, hint_groups: Option<u32>) -> u64 {
    let max_need = indirect_record_need(record_bytes, split);
    match hint_groups {
        None => max_need,
        Some(0) => RECORD_MIN.min(max_need),
        Some(g) => max_need.min(record_bytes.saturating_mul((g as u64).saturating_mul(2))),
    }
}

/// Maximum sequential compute+mesh slices a single multi-slice deferred `ExecuteIndirect` may
/// split into while reusing the existing batch record buffer (zero extra VRAM). Covers 32,768+
/// group spikes at both 32 MiB and 64 MiB batch buffer sizes while bounding corrupt indirect args.
pub(super) const MAX_INDIRECT_SLICES: u32 = 16;

/// Record bytes for a deferred `UCL_TWO_PASS_BATCH=2` ExecuteIndirect slice inside a `batch_cap`
/// batch record buffer: unlike unbatched `records_for_draw` (which hands out the full 32 MiB
/// shared buffer), a deferred slice caps `SCALE_ARGS_HLSL` strictly to its region size, so
/// shrinking to `RECORD_MIN` (256 KiB) on `Some(0)` or `2×` on small hints clamps and drops live
/// meshlet groups.
/// - `None` (cold): full `soft_cap = (batch_cap / 2).max(INDIRECT_RECORDS).min(batch_cap)` up to
///   the 65,535-group X limit.
/// - `Some(0)`: `BATCH_INDIRECT_MIN` (4 MiB) for small records (`< 8192 B`) so many small indirect
///   draws pack cleanly per batch, or `LARGE_BATCH_INDIRECT_MIN` (8 MiB) for `>= 8192 B` records.
/// - `Some(g)` (`g > 0`): for large-record draws (`record_bytes >= 8192`), reserve at least a full
///   `batch_cap` single slice (`single_cap` groups) so sudden 15×–72× camera-cut spikes above a
///   small prior hint never clamp below single-slice capacity; for small records (`< 8192 B`), keep
///   `4×` peak headroom bounded by `soft_cap` and floored at `BATCH_INDIRECT_MIN` (4 MiB).
pub(super) fn indirect_record_need_batch(record_bytes: u64, split: u32, hint_groups: Option<u32>, batch_cap: u64) -> u64 {
    let soft_cap = (batch_cap / 2).max(INDIRECT_RECORDS).min(batch_cap);
    let max_groups_bytes = record_bytes.saturating_mul(65_535 / split.max(1) as u64);
    let max = soft_cap.min(max_groups_bytes);
    let large_record = record_bytes >= LARGE_RECORD_THRESHOLD;
    let min_floor = if large_record {
        LARGE_BATCH_INDIRECT_MIN.min(max)
    } else {
        BATCH_INDIRECT_MIN.min(max)
    };
    match hint_groups {
        None => max,
        Some(0) => min_floor,
        Some(_) if large_record => {
            let single_cap_groups = record_groups(batch_cap, record_bytes, split);
            let single_cap_bytes = record_bytes
                .saturating_mul(single_cap_groups as u64)
                .min(batch_cap)
                .min(max_groups_bytes);
            single_cap_bytes.max(min_floor)
        }
        Some(g) => record_bytes
            .saturating_mul(g as u64)
            .saturating_mul(4)
            .max(min_floor)
            .min(max),
    }
}

/// Plan `(slice_region_bytes, slices)` for a deferred two-pass `ExecuteIndirect` (`max == 1`):
/// - When `can_slice` (`tp.kind == "MS"`) and warm feedback `hint = Some(g)` exceeds the single-pass
///   capacity of `batch_cap`, exceeds `single_cap / 2` with `proactive_presplit`, or is a large-record
///   active indirect draw (`proactive_presplit && record_bytes >= 8192 && single_cap < 32_768`),
///   splits across `2..=MAX_INDIRECT_SLICES` GPU-predicated slices reusing the existing batch
///   record buffer (covering `max(g, 32_768)` groups at zero extra VRAM; empty tail slices are GPU
///   no-ops when `raw_n` is smaller).
/// - When warm feedback `hint = Some(g)` exceeds a quarter of the floored single-slice capacity
///   while fitting in 1 slice of `batch_cap`, grows the single-slice region smoothly to `4×` peak
///   up to `batch_cap` at zero extra VRAM.
/// - Otherwise returns `(single_slice_region, 1)` preserving full single-pass batching and the
///   optional `UCL_BATCH_INDIRECT_MIN_MB` (`floor_mb`) slice floor.
fn plan_batch_indirect_slices_with(
    record_bytes: u64,
    split: u32,
    hint_groups: Option<u32>,
    batch_cap: u64,
    floor_mb: u64,
    can_slice: bool,
    proactive_presplit: bool,
) -> (u64, u32) {
    let single_cap = record_groups(batch_cap, record_bytes, split);
    let need = indirect_record_need_batch(record_bytes, split, hint_groups, batch_cap);
    let floored = indirect_slice_floor(need, record_bytes, split, batch_cap, floor_mb);
    if let Some(g) = hint_groups {
        if g > 0 {
            let over_single = g > single_cap;
            let pre_split = proactive_presplit && g.saturating_mul(2) > single_cap;
            let large_spike_presplit = proactive_presplit
                && record_bytes >= LARGE_RECORD_THRESHOLD
                && single_cap < 32_768;
            if can_slice && single_cap > 0 && (over_single || pre_split || large_spike_presplit) {
                let max_x_groups = (65_535 / split.max(1)).max(1);
                let spike_floor = if large_spike_presplit {
                    32_768u32.min(max_x_groups)
                } else {
                    0
                };
                let base_target = if over_single {
                    g.saturating_add(g / 9)
                } else if pre_split {
                    g.saturating_mul(2)
                } else {
                    g
                };
                let target = base_target.max(spike_floor);
                let slices = target.div_ceil(single_cap).clamp(2, MAX_INDIRECT_SLICES);
                let full_region = batch_region_bytes(
                    batch_cap.min(record_bytes.saturating_mul(single_cap as u64)),
                )
                .min(batch_cap);
                return (full_region, slices);
            }
            if g.saturating_mul(4) > record_groups(floored, record_bytes, split) {
                let max_groups_bytes = record_bytes.saturating_mul(65_535 / split.max(1) as u64);
                let hard_max = max_groups_bytes.min(batch_cap);
                let grown = record_bytes
                    .saturating_mul(g as u64)
                    .saturating_mul(4)
                    .min(hard_max)
                    .max(floored);
                return (batch_region_bytes(grown).min(batch_cap), 1);
            }
        }
    }
    (batch_region_bytes(floored).min(batch_cap), 1)
}

#[cfg(test)]
pub(super) fn plan_batch_indirect_slices(
    record_bytes: u64,
    split: u32,
    hint_groups: Option<u32>,
    batch_cap: u64,
    floor_mb: u64,
    can_slice: bool,
) -> (u64, u32) {
    plan_batch_indirect_slices_with(record_bytes, split, hint_groups, batch_cap, floor_mb, can_slice, false)
}

/// Like [`plan_batch_indirect_slices`], plus proactive `2`-slice pre-splitting once warm `hint`
/// exceeds `single_cap / 2` so sudden camera-cut spikes above `single_cap` avoid single-frame clamps.
pub(super) fn plan_batch_indirect_slices_proactive(
    record_bytes: u64,
    split: u32,
    hint_groups: Option<u32>,
    batch_cap: u64,
    floor_mb: u64,
    can_slice: bool,
) -> (u64, u32) {
    plan_batch_indirect_slices_with(record_bytes, split, hint_groups, batch_cap, floor_mb, can_slice, true)
}

const FEEDBACK_HEADER_U32S: usize = 2;
const FEEDBACK_SLOTS: usize = 4096;
// Append counters after the last possible slot, preserving the original header ABI.
pub(super) const SLICE_STATS_WORD: usize = FEEDBACK_HEADER_U32S + FEEDBACK_SLOTS;
const _: () = assert!(SLICE_STATS_WORD <= u16::MAX as usize);
const FEEDBACK_BYTES: u64 = (SLICE_STATS_WORD as u64 + 2) * 4;

pub(super) fn slice_stats_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_INDIRECT_SLICE_STATS").is_ok_and(|s| s.trim() == "1"))
}

pub(super) fn feedback_word(slot: u32, slices: u32, enabled: bool) -> u32 {
    if enabled && slices > 1 && slot != 0 {
        slot | ((SLICE_STATS_WORD as u32) << 16)
    } else {
        slot
    }
}
/// Warm async feedback readback cadence (64 ms ≈ 2–4 frames at 30–60 FPS): fast enough that a
/// sudden visibility spike learns its new `peak_ever` within a few frames instead of clamping
/// across 8–15 consecutive frames, while still throttling warm 16 KiB copybacks.
pub(super) const FEEDBACK_WINDOW_MS: u128 = 64;
/// Most time a due feedback copyback defers behind another direct queue before expiring stale
/// CPU hints on dirty slots; the GPU readback/clear still waits for all foreign queue marks
/// to complete so the copy list never races with an in-flight feedback writer.
pub(super) const FEEDBACK_DEFER_LIMIT: std::time::Duration = std::time::Duration::from_millis(500);
pub(super) const FEEDBACK_HISTORY: usize = 16;

static FEEDBACK_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) static FEEDBACK: Mutex<Option<HashMap<usize, IndirectFeedback>>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClampAttribution {
    None,
    Confirmed,
    MixedCapAmbiguous,
}

impl ClampAttribution {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Confirmed => "confirmed",
            Self::MixedCapAmbiguous => "mixed-cap-ambiguous",
        }
    }
}

/// Classify whether a window's observed `raw_n` vs `[cap_min..=cap_max]` proves clamping or is
/// ambiguous due to mixed caps within the same window (e.g. `(80, 100) + (160, 200)`).
pub(super) fn classify_window_clamp(raw_n: u32, cap_min: u32, cap_max: u32) -> ClampAttribution {
    if cap_min == u32::MAX || raw_n <= cap_min {
        return ClampAttribution::None;
    }
    let eff_max = cap_max.max(cap_min);
    if raw_n > eff_max || cap_min == eff_max {
        ClampAttribution::Confirmed
    } else {
        ClampAttribution::MixedCapAmbiguous
    }
}

pub(super) struct IndirectFeedbackSlot {
    // Both the pipeline and every recording which can replay this GPU index own the token.
    // Weak keeps the identity unique even after the last strong reference is gone.
    owner: Option<std::sync::Weak<()>>,
    unfenced: bool,
    quiet: u8,
    reduced: bool,
    recurrent: bool,
    history: [u32; FEEDBACK_HISTORY],
    hist_valid: u8,
    hist_idx: usize,
    /// Monotonic high-water mark across the lifetime of this PSO slot so sporadic or oscillating
    /// draws never decay past the 16-window (~4 s) ring and re-clamp in steady state.
    peak_ever: u32,
    pub(super) last_cap: u32,
    pub(super) last_cap_max: u32,
    pub(super) in_flight_cap: u32,
    pub(super) in_flight_cap_max: u32,
    pub(super) last_frame_min: u64,
    pub(super) last_frame_max: u64,
    pub(super) in_flight_frame_min: u64,
    pub(super) in_flight_frame_max: u64,
    pub(super) window_gen: u64,
    pub(super) pso: usize,
    pub(super) record_bytes: u64,
    pub(super) split: u32,
    pub(super) dirty: bool,
    ever_nonzero: bool,
}

impl IndirectFeedbackSlot {
    pub(super) fn new() -> Self {
        Self::for_pso(0, 0, 0)
    }

    pub(super) fn for_pso(pso: usize, record_bytes: u64, split: u32) -> Self {
        Self {
            owner: None,
            unfenced: false,
            quiet: 0,
            reduced: false,
            recurrent: false,
            history: [0; FEEDBACK_HISTORY],
            hist_valid: 0,
            hist_idx: 0,
            peak_ever: 0,
            last_cap: u32::MAX,
            last_cap_max: 0,
            in_flight_cap: u32::MAX,
            in_flight_cap_max: 0,
            last_frame_min: u64::MAX,
            last_frame_max: 0,
            in_flight_frame_min: u64::MAX,
            in_flight_frame_max: 0,
            window_gen: 0,
            pso,
            record_bytes,
            split,
            dirty: false,
            ever_nonzero: false,
        }
    }

    pub(super) fn note_use(&mut self, cap: u32, frame: u64) {
        self.last_cap = self.last_cap.min(cap);
        self.last_cap_max = self.last_cap_max.max(cap);
        self.last_frame_min = self.last_frame_min.min(frame);
        self.last_frame_max = self.last_frame_max.max(frame);
        self.dirty = true;
    }

    pub(super) fn snapshot_for_copy(&mut self) {
        self.in_flight_cap = self.last_cap;
        self.in_flight_cap_max = self.last_cap_max;
        self.in_flight_frame_min = self.last_frame_min;
        self.in_flight_frame_max = self.last_frame_max;
        self.last_cap = u32::MAX;
        self.last_cap_max = 0;
        self.last_frame_min = u64::MAX;
        self.last_frame_max = 0;
        self.window_gen = self.window_gen.wrapping_add(1);
        self.dirty = false;
    }

    pub(super) fn hint(&self) -> Option<u32> {
        (self.hist_valid > 0).then(|| {
            let win_max = self.history[..self.hist_valid as usize].iter().copied().max().unwrap_or(0);
            win_max.max(self.peak_ever)
        })
    }

    // Never decay `batch_hint` below `peak_ever` once `peak_ever > single` (tail slices are
    // GPU-predicated no-ops on the existing batch buffer with zero extra VRAM).
    fn batch_hint(&mut self, batch: u64, adaptive: bool) -> Option<u32> {
        let peak = self.hint()?;
        if adaptive && !self.recurrent && self.quiet >= QUIET_WINDOWS {
            let single = record_groups(batch, self.record_bytes, self.split);
            if single != 0 && peak > single && self.peak_ever <= single {
                self.reduced = true;
                return Some(single);
            }
        }
        Some(peak)
    }

    fn retire_after_clear(&mut self) -> Option<(usize, usize)> {
        let owner = self.owner.as_ref()?;
        if self.dirty || self.unfenced || owner.strong_count() != 0 {
            return None;
        }
        let key = (self.pso, owner.as_ptr() as usize);
        self.owner = None;
        Some(key)
    }

    fn clear_hint(&mut self) {
        self.quiet = 0;
        self.hist_valid = 0;
        self.hist_idx = 0;
    }

    pub(super) fn apply_window(&mut self, encoded: u32) -> ClampAttribution {
        let cap_min = std::mem::replace(&mut self.in_flight_cap, u32::MAX);
        let cap_max = std::mem::replace(&mut self.in_flight_cap_max, 0);
        self.in_flight_frame_min = u64::MAX;
        self.in_flight_frame_max = 0;
        if encoded == 0 {
            return ClampAttribution::None;
        }
        let raw = encoded - 1;
        if raw == 0 {
            if self.ever_nonzero {
                return ClampAttribution::None;
            }
            self.history[self.hist_idx] = 0;
            self.hist_idx = (self.hist_idx + 1) % FEEDBACK_HISTORY;
            self.hist_valid = (self.hist_valid + 1).min(FEEDBACK_HISTORY as u8);
            return ClampAttribution::None;
        }
        self.ever_nonzero = true;
        self.peak_ever = self.peak_ever.max(raw);
        let attribution = classify_window_clamp(raw, cap_min, cap_max);
        if attribution != ClampAttribution::None || cap_min == u32::MAX || raw > cap_min / 8 {
            if self.reduced {
                self.recurrent = true;
            }
            self.quiet = 0;
        } else {
            self.quiet = self.quiet.saturating_add(1);
        }
        if attribution == ClampAttribution::Confirmed {
            self.history = [raw; FEEDBACK_HISTORY];
            self.hist_valid = FEEDBACK_HISTORY as u8;
            self.hist_idx = 0;
        } else {
            self.history[self.hist_idx] = raw;
            self.hist_idx = (self.hist_idx + 1) % FEEDBACK_HISTORY;
            self.hist_valid = (self.hist_valid + 1).min(FEEDBACK_HISTORY as u8);
        }
        attribution
    }
}

const QUIET_WINDOWS: u8 = 64;

fn parse_adaptive_slices(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| v.trim().eq_ignore_ascii_case("force"))
}

// Disabled by default (even `UCL_INDIRECT_SLICE_DECAY=1` stays off); only `=force` enables.
fn adaptive_slices() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_adaptive_slices(std::env::var("UCL_INDIRECT_SLICE_DECAY").ok().as_deref()))
}

pub(super) struct IndirectFeedback {
    _gpu: ID3D12Resource,
    pub(super) gpu_va: u64,
    pub(super) readback: ID3D12Resource,
    _zero_upload: ID3D12Resource,
    _copy_alloc: ID3D12CommandAllocator,
    copy_list: ID3D12GraphicsCommandList,
    pub(super) copy_fence: ID3D12Fence,
    pub(super) copy_val: u64,
    pub(super) copy_in_flight: bool,
    pub(super) removed: bool,
    pub(super) dirty: bool,
    pub(super) last_copy: std::time::Instant,
    pub(super) deferred_since: Option<std::time::Instant>,
    pub(super) pending_fences: Vec<(usize, ID3D12Fence, u64)>,
    pub(super) slots: Vec<IndirectFeedbackSlot>,
    by_pso: HashMap<(usize, usize), usize>,
    reusable: Vec<usize>,
    slice_totals: [u64; 3],
}

impl Drop for IndirectFeedback {
    fn drop(&mut self) {
        super::super::submit_markers::forget_list(self.copy_list.as_raw());
    }
}

unsafe fn feedback_buffer(
    dev: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: FEEDBACK_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        state,
        None,
        &mut res,
    )
    .map_err(|e| format!("two-pass feedback ({heap:?}): {e}"))?;
    res.ok_or_else(|| "null two-pass feedback buffer".into())
}

impl IndirectFeedback {
    pub(super) unsafe fn new(dev: &ID3D12Device) -> Result<Self, String> {
        let gpu = feedback_buffer(dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
        let gpu_va = gpu.GetGPUVirtualAddress();
        let readback = feedback_buffer(dev, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE)?;
        let zero_upload = feedback_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE)?;
        let mut p = std::ptr::null_mut();
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        zero_upload.Map(0, Some(&empty), Some(&mut p)).map_err(|e| format!("two-pass feedback zero Map: {e}"))?;
        std::ptr::write_bytes(p, 0, FEEDBACK_BYTES as usize);
        zero_upload.Unmap(0, None);
        let copy_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| format!("two-pass feedback alloc: {e}"))?;
        let copy_list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &copy_alloc, None).map_err(|e| format!("two-pass feedback list: {e}"))?;
        let marker_guard = super::super::submit_markers::UclListGuard::new(copy_list.as_raw());
        super::super::submit_markers::begin_ucl_list(dev, &copy_list, "ei-feedback");
        // `gpu` stays in COMMON across concurrent recording lists (implicit COMMON->UAV promotion and
        // execute-boundary decay); the copy list reads from COMMON and restores COMMON after clearing.
        copy_list.CopyResource(&readback, &gpu);
        emit_transition(&copy_list, &gpu, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        copy_list.CopyResource(&gpu, &zero_upload);
        emit_transition(&copy_list, &gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        super::super::submit_markers::close_ucl_list(&copy_list, super::super::submit_markers::OpKind::Copy)
            .map_err(|e| format!("two-pass feedback Close: {e}"))?;
        let copy_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("two-pass feedback fence: {e}"))?;
        std::mem::forget(marker_guard);
        Ok(Self {
            _gpu: gpu,
            gpu_va,
            readback,
            _zero_upload: zero_upload,
            _copy_alloc: copy_alloc,
            copy_list,
            copy_fence,
            copy_val: 0,
            copy_in_flight: false,
            removed: false,
            dirty: false,
            last_copy: std::time::Instant::now(),
            deferred_since: None,
            pending_fences: Vec::new(),
            slots: Vec::new(),
            by_pso: HashMap::new(),
            reusable: Vec::new(),
            slice_totals: [0; 3],
        })
    }

    pub(super) unsafe fn consume_completed(&mut self) -> bool {
        if !self.copy_in_flight || self.removed {
            return false;
        }
        match fence_state(&self.copy_fence, self.copy_val) {
            FenceState::Pending => return false,
            FenceState::Removed => {
                self.removed = true;
                return false;
            }
            FenceState::Completed => {}
        }
        self.copy_in_flight = false;
        let len = self.slots.len();
        if len == 0 {
            return true;
        }
        let total = if slice_stats_enabled() { SLICE_STATS_WORD + 2 } else { FEEDBACK_HEADER_U32S + len };
        let range = D3D12_RANGE { Begin: 0, End: total * 4 };
        let mut ptr = std::ptr::null_mut();
        if self.readback.Map(0, Some(&range), Some(&mut ptr)).is_ok() {
            let vals = std::slice::from_raw_parts(ptr.cast::<u32>(), total);
            let (clamped_cmds, clamped_groups) = (vals[0] as u64, vals[1] as u64);
            if total > SLICE_STATS_WORD && vals[SLICE_STATS_WORD] != 0 {
                self.slice_totals[0] += 1;
                self.slice_totals[1] += vals[SLICE_STATS_WORD] as u64;
                self.slice_totals[2] += vals[SLICE_STATS_WORD + 1] as u64;
                let [windows, planned, used] = self.slice_totals;
                if windows.is_power_of_two() || windows % 64 == 0 {
                    crate::xlog_info!(
                        "D3D12.X: multi-slice GPU feedback windows={windows} planned={planned} active={used} empty={}",
                        planned.saturating_sub(used)
                    );
                }
            }
            if clamped_cmds > 0 {
                note_two_pass_add(TP_INDIRECT_CLAMPED, clamped_cmds);
            }
            if clamped_groups > 0 {
                note_two_pass_add(TP_INDIRECT_GROUPS_DROPPED, clamped_groups);
            }
            for (slot_idx, (slot, &encoded)) in self.slots.iter_mut().zip(&vals[FEEDBACK_HEADER_U32S..]).enumerate() {
                // This copy's fence covers the corresponding GPU zero-fill. Never reuse
                // an index when another write arrived after the snapshot, or without a fence.
                if let Some(key) = slot.retire_after_clear() {
                    self.by_pso.remove(&key);
                    self.reusable.push(slot_idx);
                    continue;
                }
                let cap_min = slot.in_flight_cap;
                let cap_max = slot.in_flight_cap_max.max(if cap_min == u32::MAX { 0 } else { cap_min });
                let f_min = slot.in_flight_frame_min;
                let f_max = slot.in_flight_frame_max;
                let gen = slot.window_gen;
                let pso = slot.pso;
                let record_bytes = slot.record_bytes;
                let split = slot.split;
                let attribution = slot.apply_window(encoded);
                if encoded > 1 && attribution != ClampAttribution::None {
                    static CLAMP_LOG: AtomicU64 = AtomicU64::new(0);
                    let k = CLAMP_LOG.fetch_add(1, Ordering::Relaxed) + 1;
                    if k <= 4 || k.is_power_of_two() {
                        crate::xlog_info!(
                            "D3D12.X: two-pass ExecuteIndirect clamped slot {} (pso={:#x}, gen={}, status={}): raw_n={} vs cap=[{}..{}] (record_bytes={}, split={}, frames=[{}..{}], window clamped_cmds={}, dropped_groups={}, {} clamp events so far)",
                            slot_idx + 1,
                            pso,
                            gen,
                            attribution.as_str(),
                            encoded - 1,
                            cap_min,
                            cap_max,
                            record_bytes,
                            split,
                            if f_min == u64::MAX { 0 } else { f_min },
                            f_max,
                            clamped_cmds,
                            clamped_groups,
                            k,
                        );
                    }
                }
            }
            let empty = D3D12_RANGE { Begin: 0, End: 0 };
            self.readback.Unmap(0, Some(&empty));
        }
        true
    }

    pub(super) unsafe fn schedule_copy(&mut self, queue: usize) -> Option<(ID3D12CommandList, ID3D12Fence, u64)> {
        if self.removed || self.copy_in_flight || !self.dirty {
            return None;
        }
        if fence_state(&self.copy_fence, self.copy_val) == FenceState::Removed
            || self.pending_fences.iter().any(|(_, f, v)| fence_state(f, *v) == FenceState::Removed)
        {
            self.removed = true;
            return None;
        }
        let cold_dirty = self.slots.iter().any(|s| s.dirty && s.hist_valid == 0);
        if !cold_dirty && self.last_copy.elapsed().as_millis() < FEEDBACK_WINDOW_MS {
            return None;
        }
        self.pending_fences.retain(|(_, f, v)| fence_state(f, *v) == FenceState::Pending);
        if self.pending_fences.iter().any(|(q, _, _)| *q != queue) {
            let since = *self.deferred_since.get_or_insert_with(std::time::Instant::now);
            if since.elapsed() >= FEEDBACK_DEFER_LIMIT {
                // Expire stale CPU hints so a slow foreign queue cannot pin an outdated cap,
                // while keeping foreign marks and dirty state intact until the GPU writer finishes.
                for s in &mut self.slots {
                    if s.dirty {
                        s.clear_hint();
                    }
                }
            }
            return None;
        }
        self.deferred_since = None;
        for s in &mut self.slots {
            if s.dirty {
                s.snapshot_for_copy();
            }
        }
        self.dirty = false;
        self.pending_fences.clear();
        self.copy_in_flight = true;
        self.copy_val += 1;
        self.last_copy = std::time::Instant::now();
        let cl: ID3D12CommandList = self.copy_list.cast().ok()?;
        Some((cl, self.copy_fence.clone(), self.copy_val))
    }

    #[cfg(test)]
    pub(super) fn slot_for(&mut self, pso: usize) -> Option<(u64, u32, Option<u32>)> {
        self.slot_for_generation(pso, None, 0, 0, false)
    }

    fn slot_for_generation(
        &mut self, pso: usize, generation: Option<&Arc<()>>, record_bytes: u64, split: u32, batch: bool,
    ) -> Option<(u64, u32, Option<u32>)> {
        if self.removed {
            return None;
        }
        let key = (pso, generation.map_or(0, |g| Arc::as_ptr(g) as usize));
        let idx = if let Some(&i) = self.by_pso.get(&key) {
            i
        } else {
            let mut slot = IndirectFeedbackSlot::for_pso(pso, record_bytes, split);
            slot.owner = generation.map(Arc::downgrade);
            let i = if let Some(i) = self.reusable.pop() {
                self.slots[i] = slot;
                i
            } else {
                if self.slots.len() >= FEEDBACK_SLOTS {
                    return None;
                }
                self.slots.push(slot);
                self.slots.len() - 1
            };
            self.by_pso.insert(key, i);
            i
        };
        let hint = if batch && adaptive_slices() {
            self.slots[idx].batch_hint(batch_records_bytes(), true)
        } else {
            self.slots[idx].hint()
        };
        Some((self.gpu_va, idx as u32 + 1, hint))
    }
}

#[cfg(test)]
pub(super) unsafe fn prepare_indirect_feedback(dev: &ID3D12Device, pso: usize) -> Option<(u64, u32, Option<u32>)> {
    feedback_for_pipeline(dev, pso, None, false)
}

pub(super) unsafe fn feedback_for_pipeline(
    dev: &ID3D12Device, pso: usize, tp: Option<&super::super::real::TwoPassPso>, batch: bool,
) -> Option<(u64, u32, Option<u32>)> {
    let lookup = |fb: &mut IndirectFeedback| {
        fb.slot_for_generation(pso, tp.map(|t| &t.feedback_generation),
            tp.map_or(0, |t| t.record.record_dwords() as u64 * 4),
            tp.map_or(0, |t| t.mesh_groups_per_record), batch)
    };
    let dev_key = dev.as_raw() as usize;
    {
        let mut g = FEEDBACK.lock().unwrap();
        if let Some(fb) = g.as_mut().and_then(|m| m.get_mut(&dev_key)) {
            return lookup(fb);
        }
    }
    let created = match IndirectFeedback::new(dev) {
        Ok(fb) => fb,
        Err(e) => {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                crate::xlog_warn!("D3D12.X: two-pass indirect feedback disabled: {e}");
            }
            return None;
        }
    };
    FEEDBACK_ACTIVE.store(true, Ordering::Release);
    let mut g = FEEDBACK.lock().unwrap();
    lookup(g.get_or_insert_with(HashMap::new).entry(dev_key).or_insert(created))
}

pub(super) fn mark_indirect_feedback_used(dev_key: usize, fb_slot: u32, cap: u32, queue: usize, fence: Option<(&ID3D12Fence, u64)>) {
    if fb_slot == 0 {
        return;
    }
    let mut g = FEEDBACK.lock().unwrap();
    if let Some(fb) = g.as_mut().and_then(|m| m.get_mut(&dev_key)) {
        if let Some(slot) = fb.slots.get_mut((fb_slot - 1) as usize) {
            let frame = super::super::present::activity().0;
            slot.note_use(cap, frame);
            fb.dirty = true;
            if let Some((f, v)) = fence {
                record_queue_fence(&mut fb.pending_fences, queue, f, v);
            } else {
                slot.unfenced = true;
            }
        }
    }
}

/// Consume completed async `IndirectFeedback` copies and trigger the next pre-recorded
/// readback+clear on `queue` when a cold slot finished or `FEEDBACK_WINDOW_MS` passed.
pub(in crate::hle::d3d12x) unsafe fn poll_two_pass_feedback(queue: *mut c_void) {
    if !FEEDBACK_ACTIVE.load(Ordering::Acquire) || queue.is_null() {
        return;
    }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return;
    }
    let mut dev: Option<ID3D12Device> = None;
    if q.GetDevice(&mut dev).is_err() {
        return;
    }
    let Some(dev_key) = dev.as_ref().map(|d| d.as_raw() as usize) else { return };
    let to_submit = {
        let mut g = FEEDBACK.lock().unwrap();
        let Some(fb) = g.as_mut().and_then(|m| m.get_mut(&dev_key)) else { return };
        fb.consume_completed();
        fb.schedule_copy(queue as usize)
    };
    if let Some((cl, fence, val)) = to_submit {
        super::super::real::native_queue_execute(q, &cl);
        if super::super::real::native_queue_signal(q, &fence, val).is_err() {
            let mut g = FEEDBACK.lock().unwrap();
            if let Some(fb) = g.as_mut().and_then(|m| m.get_mut(&dev_key)) {
                fb.removed = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_feedback_requires_no_recordings_no_dirty_writes_and_a_tracked_fence() {
        let owner = Arc::new(());
        let recording = owner.clone();
        let mut slot = IndirectFeedbackSlot::for_pso(17, 256, 1);
        slot.owner = Some(Arc::downgrade(&owner));
        drop(owner);
        assert!(slot.retire_after_clear().is_none());
        drop(recording);
        slot.dirty = true;
        assert!(slot.retire_after_clear().is_none());
        slot.dirty = false;
        slot.unfenced = true;
        assert!(slot.retire_after_clear().is_none());
        slot.unfenced = false;
        assert_eq!(slot.retire_after_clear().unwrap().0, 17);
        assert!(slot.retire_after_clear().is_none());
    }

    #[test]
    fn batch_hints_never_decay_below_peak_ever_above_single_and_require_force_flag() {
        assert!(!parse_adaptive_slices(None));
        assert!(!parse_adaptive_slices(Some("")));
        assert!(!parse_adaptive_slices(Some("0")));
        assert!(!parse_adaptive_slices(Some("1")));
        assert!(parse_adaptive_slices(Some("force")));
        assert!(parse_adaptive_slices(Some(" FORCE ")));

        let batch = 128 << 20;
        let record = 21_008;
        let single = record_groups(batch, record, 1);
        let mut s = IndirectFeedbackSlot::for_pso(1, record, 1);
        let sample = |s: &mut IndirectFeedbackSlot, n, cap| {
            s.note_use(cap, 1);
            s.snapshot_for_copy();
            s.apply_window(n + 1u32)
        };
        assert_eq!(sample(&mut s, 17_792, 1688), ClampAttribution::Confirmed);
        for _ in 0..128 {
            sample(&mut s, 0, single * 3);
        }
        assert_eq!(s.batch_hint(batch, true), Some(17_792));
        for _ in 0..QUIET_WINDOWS * 2 {
            sample(&mut s, 10, single * 3);
        }
        assert_eq!(s.batch_hint(batch, false), Some(17_792));
        // Even with adaptive enabled, `peak_ever > single` MUST NOT decay back to `single` (Window 2 fix).
        assert_eq!(s.batch_hint(batch, true), Some(17_792));
        assert_eq!(
            plan_batch_indirect_slices_proactive(record, 1, s.batch_hint(batch, true), batch, 4, true).1,
            6,
        );
    }

    #[test]
    fn same_address_new_pipeline_does_not_inherit_the_old_feedback_or_late_result() {
        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no device for feedback generation test");
            return;
        };
        let mut fb = unsafe { IndirectFeedback::new(&dev).unwrap() };
        let a = Arc::new(());
        let b = Arc::new(());
        let (_, i, _) = fb.slot_for_generation(17, Some(&a), 12816, 1, false).unwrap();
        fb.slots[i as usize - 1].apply_window(32769);
        assert_eq!(fb.slot_for_generation(17, Some(&a), 12816, 1, false).unwrap().2, Some(32768));
        drop(a);
        let (_, j, h) = fb.slot_for_generation(17, Some(&b), 21008, 1, false).unwrap();
        assert_ne!(i, j);
        assert_eq!(h, None);
        fb.slots[i as usize - 1].apply_window(65536);
        assert_eq!(fb.slots[j as usize - 1].record_bytes, 21008);
        assert_eq!(fb.slots[j as usize - 1].hint(), None);
        let owners: Vec<_> = (2..FEEDBACK_SLOTS).map(|_| Arc::new(())).collect();
        for owner in &owners {
            assert!(fb.slot_for_generation(17, Some(owner), 256, 1, false).is_some());
        }
        assert!(fb.slot_for_generation(17, Some(&Arc::new(())), 256, 1, false).is_none());
        assert_eq!(fb.slot_for_generation(17, Some(&b), 21008, 1, false).unwrap().1, j);
    }

    #[test]
    fn batch_indirect_min_floors_and_large_record_single_cap_headroom() {
        let mib = 1u64 << 20;
        assert_eq!(BATCH_INDIRECT_MIN, 4 * mib);
        assert_eq!(LARGE_BATCH_INDIRECT_MIN, 8 * mib);
        assert_eq!(FEEDBACK_WINDOW_MS, 64);

        // Large-record (`>= 8192 B`) culled (`Some(0)`) keeps 8 MiB (>= 176 groups at 47,632 B),
        // while any positive hint (`Some(g)`) jumps immediately to full `single_cap` in `batch_cap`.
        let rec = 47_632u64;
        let cap = 64 * mib;
        let culled = indirect_record_need_batch(rec, 1, Some(0), cap);
        assert_eq!(culled, 8 * mib);
        assert!(record_groups(culled, rec, 1) >= 176);
        let expected_single_bytes = record_groups(cap, rec, 1) as u64 * rec;
        assert_eq!(indirect_record_need_batch(rec, 1, Some(16), cap), expected_single_bytes);
        assert_eq!(indirect_record_need_batch(rec, 1, Some(80), cap), expected_single_bytes);
        assert_eq!(indirect_record_need_batch(rec, 1, Some(500), cap), expected_single_bytes);

        // Small-record (`< 8192 B`) indirect draws use the 4 MiB floor (fitting 16 draws/64 MiB batch).
        let small_rec = 2_048u64;
        assert_eq!(indirect_record_need_batch(small_rec, 1, Some(0), cap), 4 * mib);
        assert_eq!(indirect_record_need_batch(small_rec, 1, Some(16), cap), 4 * mib);
        assert_eq!(indirect_record_need_batch(small_rec, 1, Some(1_024), cap), 8 * mib);
    }

    #[test]
    fn batch_indirect_headroom_grows_to_batch_cap_and_plans_zero_dxil_slices() {
        let mib = 1u64 << 20;
        let cap64 = 64 * mib;
        let cap32 = 32 * mib;

        // 1. Single-slice spike above 32 MiB soft cap (`record_bytes=33296`, `raw_n=1126` -> ~35.75 MiB):
        //    `indirect_record_need_batch` gives full single-slice headroom (~64 MiB), and
        //    `plan_batch_indirect_slices` keeps 1 slice inside 64 MiB `batch_cap`.
        let single_33k = record_groups(cap64, 33_296, 1) as u64 * 33_296;
        assert_eq!(indirect_record_need_batch(33_296, 1, Some(1_126), cap64), single_33k);
        let (reg_33k, sl_33k) = plan_batch_indirect_slices(33_296, 1, Some(1_126), cap64, 0, true);
        assert_eq!(sl_33k, 1);
        assert!(reg_33k > 32 * mib && reg_33k <= cap64);
        assert!(record_groups(reg_33k, 33_296, 1) >= 1_126);

        // 2. Multi-slice case A (`record_bytes=12816`, `raw_n=12320`, `batch_cap=64 MiB`):
        //    single_cap = 5236 groups; 12320 + 10% = 13552 -> 3 slices x 5236 = 15708 total capacity (0 dropped).
        let (reg_a, sl_a) = plan_batch_indirect_slices(12_816, 1, Some(12_320), cap64, 0, true);
        assert!(reg_a <= cap64);
        assert_eq!(sl_a, 3);
        let single_a = record_groups(reg_a, 12_816, 1);
        assert_eq!(single_a, 5_236);
        assert!(single_a * sl_a >= 12_320);

        // 3. Multi-slice case B (`record_bytes=12816`, `raw_n=32768`):
        //    On 64 MiB batch_cap: 7 slices x 5236 = 36652 >= 32768 (0 dropped).
        let (reg_b64, sl_b64) = plan_batch_indirect_slices(12_816, 1, Some(32_768), cap64, 0, true);
        assert!(reg_b64 <= cap64);
        assert_eq!(sl_b64, 7);
        assert!(record_groups(reg_b64, 12_816, 1) * sl_b64 >= 32_768);
        //    On 32 MiB batch_cap: 14 slices x 2618 = 36652 >= 32768 (0 dropped).
        let (reg_b32, sl_b32) = plan_batch_indirect_slices(12_816, 1, Some(32_768), cap32, 0, true);
        assert!(reg_b32 <= cap32);
        assert_eq!(sl_b32, 14);
        assert!(record_groups(reg_b32, 12_816, 1) * sl_b32 >= 32_768);

        // 4. GS (`can_slice = false`) NEVER slices (GS shaders do not read IO_MESH_GROUP_BASE),
        //    still growing to full `batch_cap` (64 MiB) for maximum single-pass headroom.
        let (reg_gs, sl_gs) = plan_batch_indirect_slices(12_816, 1, Some(32_768), cap64, 0, false);
        assert_eq!(sl_gs, 1);
        assert_eq!(reg_gs, cap64);

        // 5. Corrupt huge raw_n is strictly bounded by MAX_INDIRECT_SLICES (16).
        let (_, sl_huge) = plan_batch_indirect_slices(12_816, 1, Some(10_000_000), cap64, 0, true);
        assert_eq!(sl_huge, MAX_INDIRECT_SLICES);

        // 6. `UCL_BATCH_INDIRECT_MIN_MB` (`floor_mb = 16`) raises culled/small single-slice PSOs
        //    while preserving full 32 MiB on cold (`None`) PSOs and full `batch_cap` on large-record active hints.
        let (reg_floor, sl_floor) = plan_batch_indirect_slices(4_096, 1, Some(16), cap64, 16, true);
        assert_eq!(sl_floor, 1);
        assert_eq!(reg_floor, 16 * mib);
        assert!(record_groups(reg_floor, 4_096, 1) >= 4_096);
        let (reg_cold, sl_cold) = plan_batch_indirect_slices(21_008, 1, None, cap64, 16, true);
        assert_eq!(sl_cold, 1);
        assert_eq!(reg_cold, 32 * mib);
    }

    #[test]
    fn batch_128mib_scales_cold_and_warm_headroom_and_slices_32768_groups() {
        let mib = 1u64 << 20;
        let cap128 = 128 * mib;
        let floor4 = 4;

        // 1. Small-record (`< 8192 B`) and culled (`Some(0)`) draws pack tightly at 4 MiB / 8 MiB.
        let (reg_tiny, sl_tiny) = plan_batch_indirect_slices(2_048, 1, Some(16), cap128, floor4, true);
        assert_eq!(sl_tiny, 1);
        assert_eq!(reg_tiny, 4 * mib);
        assert_eq!(cap128 / reg_tiny, 32);
        let (reg_culled, sl_culled) = plan_batch_indirect_slices(16_912, 1, Some(0), cap128, floor4, true);
        assert_eq!(sl_culled, 1);
        assert_eq!(reg_culled, 8 * mib);
        assert_eq!(cap128 / reg_culled, 16);
        // Active large-record draw (`>= 8192 B`) gets full `single_cap` headroom.
        let (reg_small, sl_small) = plan_batch_indirect_slices(16_912, 1, Some(16), cap128, floor4, true);
        assert_eq!(sl_small, 1);
        assert_eq!(record_groups(reg_small, 16_912, 1), 7_936);

        // 2. Cold draws on a 128 MiB batch buffer scale their soft cap to 64 MiB (batch_cap / 2),
        //    doubling cold headroom (3968 vs 1984 groups for 16912 B; 3194 vs 1597 for 21008 B)
        //    while still fitting 2 cold draws per 128 MiB batch.
        let (reg_cold_16k, sl_cold_16k) = plan_batch_indirect_slices(16_912, 1, None, cap128, floor4, true);
        assert_eq!(sl_cold_16k, 1);
        assert_eq!(reg_cold_16k, 64 * mib);
        assert_eq!(record_groups(reg_cold_16k, 16_912, 1), 3_968);

        let (reg_cold_21k, sl_cold_21k) = plan_batch_indirect_slices(21_008, 1, None, cap128, floor4, true);
        assert_eq!(sl_cold_21k, 1);
        assert_eq!(reg_cold_21k, 64 * mib);
        assert_eq!(record_groups(reg_cold_21k, 21_008, 1), 3_194);

        // 3. Large-record warm hints receive at least `single_cap` (`7936` groups at 128 MiB).
        let (reg_1984, sl_1984) = plan_batch_indirect_slices(16_912, 1, Some(1_984), cap128, floor4, true);
        assert_eq!(sl_1984, 1);
        assert_eq!(record_groups(reg_1984, 16_912, 1), 7_936);

        // 4. Exact observed spiky draws at UCL_TWO_PASS_BATCH_MB=128 slice cleanly with 0 dropped groups:
        //    - raw=32768, record_bytes=16912, split=1 -> 5 slices x 7936 = 39680 >= 32768
        //    - raw=17792, record_bytes=21008, split=1 -> 4 slices x 6388 = 25552 >= 17792
        //    - raw=12320, record_bytes=12816, split=1 -> 2 slices x 10472 = 20944 >= 12320
        for (record_bytes, raw_n, expected_slices) in [
            (16_912u64, 32_768u32, 5u32),
            (21_008, 17_792, 4),
            (12_816, 12_320, 2),
        ] {
            let (reg, sl) = plan_batch_indirect_slices(record_bytes, 1, Some(raw_n), cap128, floor4, true);
            assert!(reg <= cap128);
            assert_eq!(sl, expected_slices);
            let total_cap = record_groups(reg, record_bytes, 1).saturating_mul(sl);
            assert!(
                total_cap >= raw_n,
                "128 MiB multi-slice plan for record_bytes={record_bytes}, raw_n={raw_n} must cover all groups (total_cap={total_cap}, sl={sl})"
            );
        }
    }

    #[test]
    fn proactive_multi_slice_presplit_covers_cold_15x_to_72x_camera_cut_spikes() {
        let mib = 1u64 << 20;
        let cap64 = 64 * mib;
        let cap128 = 128 * mib;

        // 1. Small-record (`< 8192 B`) mid-range hints keep 1 slice while scaling to 4x up to batch_cap.
        let (reg_small_1k, sl_small_1k) =
            plan_batch_indirect_slices_proactive(4_096, 1, Some(1_000), cap128, 4, true);
        assert_eq!(sl_small_1k, 1);
        assert!(record_groups(reg_small_1k, 4_096, 1) >= 4_000);

        // 2. Window 1 reproducer (`frame 3556`, 15x–72x camera-cut spikes from hints < single_cap/2):
        //    - slot 57: record_bytes=12816, hint=813 -> cut spike raw_n=12320 (15x)
        //    - slot 66: record_bytes=21008, hint=682 -> cut spike raw_n=17792 (26x)
        //    - slot 72: record_bytes=16912, hint=451 -> cut spike raw_n=32768 (72x)
        //    On BOTH 64 MiB and 128 MiB batch buffers, `plan_batch_indirect_slices_proactive`
        //    plans GPU-predicated multi-slice covering `>= 32,768` groups (0 clamps on cut!).
        for batch_cap in [cap64, cap128] {
            for (record_bytes, pre_cut_hint, post_cut_raw_n) in [
                (12_816u64, 813u32, 12_320u32),
                (21_008, 682, 17_792),
                (16_912, 451, 32_768),
            ] {
                let (reg, sl) = plan_batch_indirect_slices_proactive(
                    record_bytes,
                    1,
                    Some(pre_cut_hint),
                    batch_cap,
                    4,
                    true,
                );
                assert!(sl >= 2, "large-record MS ExecuteIndirect must pre-slice for spike headroom");
                let cap = record_groups(reg, record_bytes, 1).saturating_mul(sl);
                assert!(
                    cap >= 32_768 && cap >= post_cut_raw_n,
                    "batch_cap={} MiB, record_bytes={record_bytes}, hint={pre_cut_hint}: total_cap={cap} must cover post_cut_raw_n={post_cut_raw_n} and 32768",
                    batch_cap >> 20
                );
            }
        }

        // 3. GS (`can_slice = false`) stays single-slice and still grows to full batch_cap.
        let (reg_gs, sl_gs) =
            plan_batch_indirect_slices_proactive(21_008, 1, Some(682), cap128, 4, false);
        assert_eq!(sl_gs, 1);
        assert_eq!(record_groups(reg_gs, 21_008, 1), record_groups(cap128, 21_008, 1));

        // 4. Huge `raw_n` above 32,768 scales past 32,768 cleanly with `g + g/9` margin (bounded by 16).
        let (reg_big, sl_big) =
            plan_batch_indirect_slices_proactive(16_912, 1, Some(40_000), cap128, 4, true);
        assert_eq!(sl_big, 6);
        assert!(record_groups(reg_big, 16_912, 1).saturating_mul(sl_big) >= 40_000);
    }
}
