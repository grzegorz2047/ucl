//! PSOs for a split compute entry. The first piece is the real PSO returned
//! to the caller. Other pieces and the lazily built whole form belong to it.
use super::*;
use super::super::used_journal::Journal;
use crate::gpu::{dxil::kernel::DispatchChain, recomp::pso};
use std::collections::HashSet;
use std::sync::{Arc, LazyLock, OnceLock, Weak};

mod scratch_pool;
pub(in crate::hle::d3d12x) use scratch_pool::{
    drain_free_scratch, forget_counted_queue, note_title_queue_created, note_title_queue_seen,
    resolve_shared_unknown_mark, submitted, with_shared_scratch_submit,
};
pub(crate) use scratch_pool::status_line;

static PROGRAMS: AtomicU64 = AtomicU64::new(0);
static PIECES: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
/// slabs dispatched (`pso::dispatch_slabs`)
static SLABS: AtomicU64 = AtomicU64::new(0);
/// split programs dispatched directly via their already-built whole form
static DIRECT_WHOLE: AtomicU64 = AtomicU64::new(0);
/// split programs dispatched indirectly via their already-built whole form
static INDIRECT_WHOLE: AtomicU64 = AtomicU64::new(0);
/// scratch alive now, the most there was, and the most a dispatch would have needed at once (bytes)
static LIVE: AtomicU64 = AtomicU64::new(0);
static LIVE_BUFFERS: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static WANTED: AtomicU64 = AtomicU64::new(0);
static RETIRED_PEAK: AtomicU64 = AtomicU64::new(0);
static SHRUNK: AtomicU64 = AtomicU64::new(0);
static SHRUNK_NO_WHOLE: AtomicU64 = AtomicU64::new(0);
static SHRUNK_ROUNDS_SCALED: AtomicU64 = AtomicU64::new(0);
/// split indirect dispatches whose shrunk-scratch scaled rounds exceeded the safe command-buffer
/// ceiling and were capped to avoid `ID3D12CommandAllocator` VRAM blowup
static SHRUNK_ROUNDS_CAPPED: AtomicU64 = AtomicU64::new(0);
/// maximum theoretical scaled rounds requested before applying the safe ceiling
static SHRUNK_ROUNDS_WANTED_MAX: AtomicU64 = AtomicU64::new(0);
/// last effective round cap applied when `SHRUNK_ROUNDS_CAPPED` incremented
static SHRUNK_ROUNDS_CAPPED_TO: AtomicU64 = AtomicU64::new(0);
/// split indirect dispatches that resolved via a bounded wait on `ucl-pso-whole` instead of
/// recording hundreds of shrunk-scratch piece rounds
static SHRUNK_WAITED_WHOLE: AtomicU64 = AtomicU64::new(0);
static INDIRECT_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static INDIRECT_PIECES: AtomicU64 = AtomicU64::new(0);
static INDIRECT_WITH_WHOLE: AtomicU64 = AtomicU64::new(0);
static INDIRECT_SHRUNK: AtomicU64 = AtomicU64::new(0);
/// split indirect dispatches recorded via `UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL=1`
static R1_WHOLE_TAIL_CALLS: AtomicU64 = AtomicU64::new(0);
/// tail piece PSOs retired once `whole` succeeded (`UCL_SPLIT_RELEASE_PIECES=1`)
static PIECES_RELEASED: AtomicU64 = AtomicU64::new(0);
/// retained `whole_code` DXIL heap bytes freed once `whole` settled (`UCL_SPLIT_RELEASE_PIECES=1`)
static WHOLE_CODE_FREED_BYTES: AtomicU64 = AtomicU64::new(0);
/// deferred whole-form/piece compiles cancelled pre-driver by warm-mode cutoff (`E_ABORT`, `0 ms`)
static WHOLE_CUTOFF_CANCELLED: AtomicU64 = AtomicU64::new(0);

pub(super) type TailPieces = Arc<Vec<ID3D12PipelineState>>;

/// Cumulative and per-2 s window counters for `scratch_buffer` `CreateCommittedResource` calls
/// (lock-free).
struct ScratchCreateMetrics {
    cum_creates: AtomicU64,
    cum_us: AtomicU64,
    cum_max_ms: AtomicU64,
    win_creates: AtomicU64,
    win_us: AtomicU64,
    win_max_ms: AtomicU64,
}

impl ScratchCreateMetrics {
    const fn new() -> Self {
        Self {
            cum_creates: AtomicU64::new(0),
            cum_us: AtomicU64::new(0),
            cum_max_ms: AtomicU64::new(0),
            win_creates: AtomicU64::new(0),
            win_us: AtomicU64::new(0),
            win_max_ms: AtomicU64::new(0),
        }
    }

    fn record(&self, elapsed: std::time::Duration) {
        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        let ms = elapsed.as_millis().min(u64::MAX as u128) as u64;
        self.cum_us.fetch_add(us, Ordering::Relaxed);
        self.cum_max_ms.fetch_max(ms, Ordering::Relaxed);
        self.cum_creates.fetch_add(1, Ordering::Relaxed);
        self.win_us.fetch_add(us, Ordering::Relaxed);
        self.win_max_ms.fetch_max(ms, Ordering::Relaxed);
        // Publish `win_creates` last with Release so `take_status_line` (`AcqRel` swap) observes
        // the matching `win_us`, `win_max_ms`, and cumulative updates.
        self.win_creates.fetch_add(1, Ordering::Release);
    }

    fn cumulative(&self) -> (u64, u64, u64) {
        (
            self.cum_creates.load(Ordering::Relaxed),
            self.cum_us.load(Ordering::Relaxed),
            self.cum_max_ms.load(Ordering::Relaxed),
        )
    }

    fn take_status_line(&self) -> Option<String> {
        if self.win_creates.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let win_creates = self.win_creates.swap(0, Ordering::AcqRel);
        if win_creates == 0 {
            return None;
        }
        let win_us = self.win_us.swap(0, Ordering::AcqRel);
        let win_max_ms = self.win_max_ms.swap(0, Ordering::AcqRel);
        let (cum_creates, cum_us, cum_max_ms) = self.cumulative();
        Some(format!(
            "split scratch creates (2 s): {} creates, {:.1} ms total, {} ms max (cum {} creates, {:.1} ms total, {} ms longest)",
            win_creates,
            win_us as f64 / 1000.0,
            win_max_ms,
            cum_creates,
            cum_us as f64 / 1000.0,
            cum_max_ms,
        ))
    }
}

static SCRATCH_CREATES: ScratchCreateMetrics = ScratchCreateMetrics::new();

/// Per-2 s split scratch-create status line (`None` when the window had zero creates).
pub(crate) fn scratch_creates_status_line() -> Option<String> {
    SCRATCH_CREATES.take_status_line()
}

struct IndirectUsed {
    now: Journal,
}

static INDIRECT_USED: OnceLock<IndirectUsed> = OnceLock::new();
static EARLIER_INDIRECT_USED: LazyLock<HashSet<u64>> = LazyLock::new(|| {
    if cfg!(test) {
        HashSet::new()
    } else {
        parse_used(&std::fs::read_to_string(indirect_used_path()).unwrap_or_default())
    }
});

fn parse_used(text: &str) -> HashSet<u64> {
    text.lines()
        .filter_map(|line| u64::from_str_radix(line.trim(), 16).ok())
        .filter(|&record| record != 0)
        .collect()
}

fn indirect_used_path() -> std::path::PathBuf {
    crate::gpu::recomp::dxc::cache_dir().join("used-indirect-split.txt")
}

fn indirect_used() -> &'static IndirectUsed {
    INDIRECT_USED.get_or_init(|| {
        if cfg!(test) {
            return IndirectUsed { now: Journal::memory(HashSet::new()) };
        }
        let path = indirect_used_path();
        let now = Journal::file(path, EARLIER_INDIRECT_USED.clone());
        IndirectUsed { now }
    })
}

fn note_indirect_use(chain: &Chain) {
    if !chain.indirect_noted.swap(true, Ordering::Relaxed) {
        indirect_used().now.note(chain.builder.record);
        if super::super::pso_recipes::enabled() {
            super::super::pso_recipes::note_variant_for(
                chain.recipe.as_deref(),
                super::super::pso_recipes::VariantKind::IndirectWhole,
            );
        }
    }
}

pub(crate) fn earlier_indirect_used() -> HashSet<u64> {
    EARLIER_INDIRECT_USED.clone()
}

pub(crate) fn shutdown_indirect_used(timeout: std::time::Duration) {
    if let Some(used) = INDIRECT_USED.get() {
        let _ = used.now.shutdown_bounded(timeout);
    }
}

pub(crate) fn flush_indirect_used(timeout: std::time::Duration) {
    if let Some(used) = INDIRECT_USED.get() {
        let _ = used.now.flush_bounded(timeout);
    }
}

fn counts_snapshot() -> [u64; 29] {
    let (creates, create_us, create_max_ms) = SCRATCH_CREATES.cumulative();
    [
        PROGRAMS.load(Ordering::Relaxed),
        PIECES.load(Ordering::Relaxed),
        DISPATCHES.load(Ordering::Relaxed),
        SLABS.load(Ordering::Relaxed),
        LIVE.load(Ordering::Relaxed),
        PEAK.load(Ordering::Relaxed),
        WANTED.load(Ordering::Relaxed),
        retired_bytes(),
        RETIRED_PEAK.load(Ordering::Relaxed),
        SHRUNK.load(Ordering::Relaxed),
        SHRUNK_NO_WHOLE.load(Ordering::Relaxed),
        create_max_ms,
        LIVE_BUFFERS.load(Ordering::Relaxed),
        INDIRECT_DISPATCHES.load(Ordering::Relaxed),
        INDIRECT_PIECES.load(Ordering::Relaxed),
        INDIRECT_WITH_WHOLE.load(Ordering::Relaxed),
        INDIRECT_SHRUNK.load(Ordering::Relaxed),
        creates,
        create_us,
        DIRECT_WHOLE.load(Ordering::Relaxed),
        INDIRECT_WHOLE.load(Ordering::Relaxed),
        R1_WHOLE_TAIL_CALLS.load(Ordering::Relaxed),
        SHRUNK_ROUNDS_SCALED.load(Ordering::Relaxed),
        PIECES_RELEASED.load(Ordering::Relaxed),
        WHOLE_CODE_FREED_BYTES.load(Ordering::Relaxed),
        SHRUNK_ROUNDS_CAPPED.load(Ordering::Relaxed),
        SHRUNK_ROUNDS_WANTED_MAX.load(Ordering::Relaxed),
        SHRUNK_ROUNDS_CAPPED_TO.load(Ordering::Relaxed),
        SHRUNK_WAITED_WHOLE.load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
fn format_counts_line(now: &[u64; 29]) -> String {
    format_counts_line_with_cancelled(now, 0)
}

fn format_counts_line_with_cancelled(now: &[u64; 29], cutoff_cancelled: u64) -> String {
    let mut line = format!(
        "compute split: {} programs split, {} pieces built, {} chained dispatches issued in {} slabs, {} whole fast-path ({} direct, {} indirect); indirect {} ({} pieces, {} with-whole, {} r1-whole-tail, {} shrunk, {} shrunk-scaled); scratch {} MiB ({} live bufs, most {}, largest dispatch {} in one slab), retired {} MiB (most {}), shrunk {}, shrunk-without-whole {}, {} creates ({:.1} ms total, longest {} ms)",
        now[0], now[1], now[2], now[3],
        now[19].saturating_add(now[20]), now[19], now[20],
        now[13], now[14], now[15], now[21], now[16], now[22],
        now[4] >> 20, now[12], now[5] >> 20, now[6] >> 20,
        now[7] >> 20, now[8] >> 20,
        now[9], now[10],
        now[17], now[18] as f64 / 1000.0, now[11],
    );
    if now[23] != 0 || now[24] != 0 {
        use std::fmt::Write;
        let _ = write!(&mut line, "; released {} pieces, {} MiB whole-dxil", now[23], now[24] >> 20);
    }
    if now[25] != 0 || now[28] != 0 {
        use std::fmt::Write;
        let _ = write!(
            &mut line,
            "; rounds_capped {} (wanted_max={}, capped_to={}, waited_whole={})",
            now[25], now[26], now[27], now[28],
        );
    }
    if cutoff_cancelled != 0 {
        use std::fmt::Write;
        let _ = write!(&mut line, "; cutoff_cancelled {cutoff_cancelled}");
    }
    line
}

/// (only when a count changed since the last line: called every 10 s in every run)
pub(crate) fn log_counts() {
    static LAST: Mutex<([u64; 29], u64)> = Mutex::new(([0; 29], 0));
    let now = counts_snapshot();
    let cancelled = WHOLE_CUTOFF_CANCELLED.load(Ordering::Relaxed);
    if std::mem::replace(&mut *LAST.lock().unwrap(), (now, cancelled)) != (now, cancelled) {
        crate::xlog_info!("{}", format_counts_line_with_cancelled(&now, cancelled));
    }
    log_indirect_stats();
    log_byte_store_check_stats();
}

fn log_byte_store_check_stats() {
    static LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let now = crate::gpu::dxil::kernel::byte_store_check_stats();
    if now != (0, 0) && std::mem::replace(&mut *LAST.lock().unwrap(), now) != now {
        crate::xlog_info!(
            "D3D12.X: byte_store_check: programs_checked={}, split_fallback={}",
            now.0,
            now.1
        );
    }
}

mod axes;
// Keep all original counters at their old offsets. The real UAV remains 256 bytes.
const INDIRECT_STATS_WORDS: usize = 32;
const INDIRECT_STATS_BUFFER_BYTES: u64 = 256;
const _: () = assert!(INDIRECT_STATS_WORDS * 4 <= INDIRECT_STATS_BUFFER_BYTES as usize);

fn indirect_stats_on(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

/// Opt-in GPU rounds histogram for split `ExecuteIndirect` (`UCL_SPLIT_INDIRECT_STATS=1`,
/// default off: zero extra root parameter, UAV, buffer, or GPU atomics when off).
pub(in crate::hle::d3d12x) fn indirect_stats_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| indirect_stats_on(std::env::var("UCL_SPLIT_INDIRECT_STATS").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct IndirectStats {
    calls: u32,
    zero_grid: u32,
    overflow_whole: u32,
    overflow_dropped: u32,
    max_needed: u32,
    /// `!partial` histogram for exact round counts `0..=16`
    rounds: [u32; 17],
    /// `!partial` calls using `17..=32` rounds
    rounds_17_32: u32,
    /// `!partial` calls using `> 32` rounds
    rounds_gt_32: u32,
}

impl IndirectStats {
    fn decode(raw: &[u32; INDIRECT_STATS_WORDS]) -> Self {
        let mut rounds = [0u32; 17];
        rounds.copy_from_slice(&raw[5..22]);
        Self {
            calls: raw[0],
            zero_grid: raw[1],
            overflow_whole: raw[2],
            overflow_dropped: raw[3],
            max_needed: raw[4],
            rounds,
            rounds_17_32: raw[22],
            rounds_gt_32: raw[23],
        }
    }

    fn is_empty(&self) -> bool {
        self.calls == 0
    }

    fn format_line(&self, configured_rounds: u32) -> String {
        let mut hist = Vec::new();
        for (r, &n) in self.rounds.iter().enumerate() {
            if n != 0 {
                hist.push(format!("{r}={n}"));
            }
        }
        if self.rounds_17_32 != 0 {
            hist.push(format!("17..32={}", self.rounds_17_32));
        }
        if self.rounds_gt_32 != 0 {
            hist.push(format!(">32={}", self.rounds_gt_32));
        }
        let hist_str = if hist.is_empty() { "none".to_string() } else { hist.join(" ") };
        format!(
            "compute split indirect stats: calls={} zero_grid={} overflow_whole={} overflow_no_whole={} max_needed={} (configured={}) rounds=[{}]",
            self.calls,
            self.zero_grid,
            self.overflow_whole,
            self.overflow_dropped,
            self.max_needed,
            configured_rounds,
            hist_str,
        )
    }
}

struct IndirectStatsBuf {
    dev: usize,
    buf: ID3D12Resource,
    gpu_va: u64,
    cpu: usize,
}

// SAFETY: `buf` stays mapped until `Drop` unmaps it; D3D12 resources are free-threaded.
unsafe impl Send for IndirectStatsBuf {}
unsafe impl Sync for IndirectStatsBuf {}

impl Drop for IndirectStatsBuf {
    fn drop(&mut self) {
        unsafe {
            self.buf.Unmap(0, None);
        }
    }
}

impl IndirectStatsBuf {
    fn snapshot(&self) -> [u32; INDIRECT_STATS_WORDS] {
        let base = self.cpu as *const AtomicU32;
        std::array::from_fn(|i| unsafe { (*base.add(i)).load(Ordering::Relaxed) })
    }
}

static INDIRECT_STATS: Mutex<Option<Arc<IndirectStatsBuf>>> = Mutex::new(None);

unsafe fn make_indirect_stats_buf(dev: &ID3D12Device) -> Result<IndirectStatsBuf, String> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: INDIRECT_STATS_BUFFER_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &heap,
        D3D12_HEAP_FLAG_NONE,
        &desc,
        D3D12_RESOURCE_STATE_COMMON,
        None,
        &mut buf,
    )
    .map_err(|e| format!("CreateCommittedResource: {e}"))?;
    let buf = buf.ok_or("CreateCommittedResource returned null")?;
    let mut p: *mut c_void = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
    if p.is_null() {
        buf.Unmap(0, None);
        return Err("Map returned null".into());
    }
    std::ptr::write_bytes(p.cast::<u8>(), 0, INDIRECT_STATS_BUFFER_BYTES as usize);
    let gpu_va = buf.GetGPUVirtualAddress();
    if gpu_va == 0 {
        buf.Unmap(0, None);
        return Err("stats buffer returned GPU virtual address 0".into());
    }
    Ok(IndirectStatsBuf {
        dev: dev.as_raw() as usize,
        buf,
        gpu_va,
        cpu: p as usize,
    })
}

unsafe fn indirect_stats_buf(dev: &ID3D12Device) -> Option<Arc<IndirectStatsBuf>> {
    static FAILED: AtomicBool = AtomicBool::new(false);
    if FAILED.load(Ordering::Relaxed) {
        return None;
    }
    let key = dev.as_raw() as usize;
    if let Some(buf) = INDIRECT_STATS.lock().unwrap().as_ref().filter(|b| b.dev == key) {
        return Some(buf.clone());
    }
    match super::super::title_textures::own_work(|| make_indirect_stats_buf(dev)) {
        Ok(made) => {
            let made = Arc::new(made);
            let mut g = INDIRECT_STATS.lock().unwrap();
            if let Some(existing) = g.as_ref().filter(|b| b.dev == key) {
                return Some(existing.clone());
            }
            *g = Some(made.clone());
            Some(made)
        }
        Err(e) => {
            FAILED.store(true, Ordering::Relaxed);
            crate::xlog_warn!("D3D12.X: UCL_SPLIT_INDIRECT_STATS: unavailable ({e}); continuing without GPU rounds stats");
            None
        }
    }
}

/// Whether a split program's indirect dispatches record only the rounds its earlier ones needed
/// (`UCL_SPLIT_INDIRECT_ADAPT=1`, default off). The grid is known only on the GPU, so every dispatch
/// records the most rounds, each with a barrier for each piece: in a retail title's world 17,000 of
/// 18,700 barriers of a frame, for grids that were all empty.
fn adapt_rounds_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| indirect_stats_on(std::env::var("UCL_SPLIT_INDIRECT_ADAPT").ok().as_deref()))
}

/// The GPU's dispatches of a program seen before fewer rounds are recorded.
const ADAPT_AFTER_CALLS: u32 = 16;

/// Rounds to record for a program whose dispatches so far gave `seen`. One until a grid needs more;
/// from then on `rounds` for good. A dispatch recorded with one round before the CPU saw the first
/// larger grid runs nothing (counted in `overflow_no_whole`): a frame or two, once a program.
/// `known`: earlier runs saw enough of its dispatches and none needed more (`RoundsLearned`).
fn adapted_rounds(rounds: u32, seen: &IndirectStats, known: bool) -> u32 {
    if (known || seen.calls >= ADAPT_AFTER_CALLS) && seen.max_needed <= 1 && seen.overflow_dropped == 0 {
        rounds.min(1)
    } else {
        rounds
    }
}

/// `(device, program)` → what the GPU counted for its dispatches.
static ADAPT_STATS: LazyLock<Mutex<HashMap<(usize, u64), Arc<IndirectStatsBuf>>>> = LazyLock::new(Mutex::default);
static ADAPT_ONE_ROUND: AtomicU64 = AtomicU64::new(0);

/// What the runs learned of the programs' grids, on disk by the console shader's record. Without it
/// every run begins with the most rounds for all: a world that appears whole has ~130 programs at
/// once, its frames then take 26 s and `ADAPT_AFTER_CALLS` of them many minutes.
struct RoundsLearned {
    /// at the start: one round is enough
    one: HashSet<u64>,
    one_now: Journal,
    /// a grid needed more, in any run
    more_now: Journal,
}

/// The programs to begin with one round: those that ever needed more are not among them.
fn known_one_round(one: &str, more: &str) -> HashSet<u64> {
    let more = parse_used(more);
    parse_used(one).into_iter().filter(|r| !more.contains(r)).collect()
}

fn rounds_learned() -> &'static RoundsLearned {
    static LEARNED: OnceLock<RoundsLearned> = OnceLock::new();
    LEARNED.get_or_init(|| {
        if cfg!(test) {
            return RoundsLearned { one: HashSet::new(), one_now: Journal::memory(HashSet::new()), more_now: Journal::memory(HashSet::new()) };
        }
        let at = |name: &str| crate::gpu::recomp::dxc::cache_dir().join(name);
        let (one_at, more_at) = (at("split-one-round.txt"), at("split-more-rounds.txt"));
        let read = |p: &std::path::Path| std::fs::read_to_string(p).unwrap_or_default();
        let (one_text, more_text) = (read(&one_at), read(&more_at));
        let one = known_one_round(&one_text, &more_text);
        crate::xlog_info!("compute split indirect adapted: {} programs begin with one round, as earlier runs saw", one.len());
        RoundsLearned { one, one_now: Journal::file(one_at, parse_used(&one_text)), more_now: Journal::file(more_at, parse_used(&more_text)) }
    })
}

/// The counts of program `record` alone. None: no memory for them, the dispatch is as without.
unsafe fn adapt_stats_buf(dev: &ID3D12Device, record: u64) -> Option<Arc<IndirectStatsBuf>> {
    let key = (dev.as_raw() as usize, record);
    if let Some(b) = ADAPT_STATS.lock().unwrap().get(&key) {
        return Some(b.clone());
    }
    let made = Arc::new(super::super::title_textures::own_work(|| make_indirect_stats_buf(dev)).ok()?);
    Some(ADAPT_STATS.lock().unwrap().entry(key).or_insert(made).clone())
}

fn log_adapted_rounds() {
    let (mut calls, mut zero, mut lost, mut more, mut programs) = (0u64, 0u64, 0u64, Vec::new(), 0usize);
    for ((_, record), b) in ADAPT_STATS.lock().unwrap().iter() {
        let s = IndirectStats::decode(&b.snapshot());
        programs += 1;
        calls += u64::from(s.calls);
        zero += u64::from(s.zero_grid);
        lost += u64::from(s.overflow_dropped);
        if s.max_needed > 1 || s.overflow_dropped != 0 {
            rounds_learned().more_now.note(*record);
        } else if s.calls >= ADAPT_AFTER_CALLS {
            rounds_learned().one_now.note(*record);
        }
        if s.max_needed > 1 {
            more.push(format!("{record:016x}:{}", s.max_needed));
        }
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    if calls != LAST.swap(calls, Ordering::Relaxed) {
        crate::xlog_info!(
            "compute split indirect adapted: {} dispatches recorded with one round; {programs} programs, GPU calls={calls} zero_grid={zero} overflow_no_whole={lost}; more than one round needed by {} [{}]",
            ADAPT_ONE_ROUND.load(Ordering::Relaxed), more.len(), more.iter().take(8).cloned().collect::<Vec<_>>().join(" "),
        );
    }
}

fn log_indirect_stats() {
    if adapt_rounds_enabled() {
        log_adapted_rounds();
    }
    if !indirect_stats_enabled() {
        return;
    }
    super::super::bind::log_slicer_va_summary(false);
    let Some(buf) = INDIRECT_STATS.lock().unwrap().clone() else {
        return;
    };
    let raw = buf.snapshot();
    let stats = IndirectStats::decode(&raw);
    if stats.is_empty() {
        return;
    }
    static LAST: Mutex<[u32; INDIRECT_STATS_WORDS]> = Mutex::new([0; INDIRECT_STATS_WORDS]);
    if std::mem::replace(&mut *LAST.lock().unwrap(), raw) == raw {
        return;
    }
    crate::xlog_info!("{}", stats.format_line(indirect_rounds()));
    crate::xlog_info!("{}", axes::format(&raw));
}

/// The scratch a dispatch uses at once, `UCL_SPLIT_SCRATCH_MB` (256): more groups than fit run in
/// slabs. A retail title's split programs need 190 KB for each group (median), 3 GB for 960x540
/// pixels in groups of 8x4.
fn scratch_budget() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| std::env::var("UCL_SPLIT_SCRATCH_MB").ok().and_then(|v| v.trim().parse().ok()).filter(|&m| m > 0).unwrap_or(256u64).min(4096) << 20)
}

struct PipelineBuilder {
    device: ID3D12Device,
    create: PsoFn,
    signature: ID3D12RootSignature,
    samplers: Vec<pso::StaticSampler>,
    flags: D3D12_PIPELINE_STATE_FLAGS,
    node: u32,
    record: u64,
    mode: ComputeBuild,
    scope: driver_cache::DriverCacheScope,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PipelineFailureKind {
    /// Cancelled before invoking the driver by warm-mode cutoff (`E_ABORT`, `0 ms` in driver).
    CutoffCancelled,
    /// Driver actually rejected pipeline creation.
    DriverRefused,
}

fn classify_pipeline_failure(
    hr: HRESULT,
    in_driver: std::time::Duration,
    cutoff_active: bool,
    bailing_before_driver: bool,
) -> Option<PipelineFailureKind> {
    if hr >= 0 {
        return None;
    }
    if hr == crate::util::E_ABORT
        && (bailing_before_driver || (cutoff_active && in_driver.is_zero()))
    {
        Some(PipelineFailureKind::CutoffCancelled)
    } else {
        Some(PipelineFailureKind::DriverRefused)
    }
}

impl PipelineBuilder {
    unsafe fn pipeline(&self, dxil: &[u8], iid: &GUID) -> Result<(ID3D12PipelineState, std::time::Duration, bool), HRESULT> {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC { NodeMask: self.node, Flags: self.flags, ..Default::default() };
        let mut raw = std::ptr::null_mut();
        let (hr, in_driver, reused) = compute_container_scoped(self.device.as_raw(), self.create, &desc, self.signature.as_raw(),
            dxil, &self.samplers, self.record, iid, &mut raw, self.mode, self.scope);
        // Mirror `compute_pso.rs:95`: pre-driver warm-cutoff `E_ABORT` cancellation (`0 ms` in
        // driver) must not be logged or attributed as a driver refusal.
        match classify_pipeline_failure(
            hr,
            in_driver,
            super::super::pso_async::is_warm_cutoff(),
            last_compile_cancelled_by_cutoff(),
        ) {
            Some(PipelineFailureKind::CutoffCancelled) => {
                let n = WHOLE_CUTOFF_CANCELLED.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    crate::xlog_info!(
                        "D3D12.X: cancelled deferred dispatch chain compute PSO build of record {:016x} ({} B DXIL) before driver (warm cutoff, #{n})",
                        self.record,
                        dxil.len()
                    );
                }
            }
            Some(PipelineFailureKind::DriverRefused) if dxil.len() >= huge_pso_bytes() => {
                let root = driver_cache::ChainRoot::DirectConstants;
                crate::xlog_warn!(
                    "D3D12.X: the driver refused a dispatch chain's compute PSO of record {:016x} ({} B DXIL, driver cache {}) with {hr:#x} after {} ms in the driver",
                    self.record,
                    dxil.len(),
                    driver_cache::scoped_name_for_chain_root_node(dxil, self.flags.0, root, &self.samplers, self.node, self.scope)
                        .unwrap_or_else(|| "<unscoped>".to_string()),
                    in_driver.as_millis()
                );
            }
            Some(PipelineFailureKind::DriverRefused) | None => {}
        }
        if hr >= 0 && !raw.is_null() {
            note_live_pso(raw as usize, NativePsoKind::SplitPiece, dxil.len());
            Ok((ID3D12PipelineState::from_raw(raw), in_driver, reused))
        } else {
            Err(hr)
        }
    }
}

/// One exact chain's whole-form outcome. The owning `Chain` fixes device, DXIL, root signature,
/// flags and node; releasing/recreating the pipeline gets a fresh outcome.
pub(super) struct WholeBuild<T> {
    result: OnceLock<Result<T, HRESULT>>,
    retry_at: Mutex<Option<std::time::Instant>>,
    /// True while a background `ucl-pso-whole` / `ucl-pso-whole-fast` worker owns an active job
    /// for this chain; cleared under `notify_waiters()` when the worker finishes or unwinds.
    queued: AtomicBool,
    /// Next `uptime_ms` when a title recording thread is allowed to perform a bounded wait on
    /// `wait_ready`, preventing repeated per-draw stalls during a multi-second cold compile.
    wait_next_ms: AtomicU64,
    notify_seq: Mutex<u64>,
    notify_cv: std::sync::Condvar,
}

impl<T> WholeBuild<T> {
    fn notify_waiters(&self) {
        let mut seq = self.notify_seq.lock().unwrap_or_else(|e| e.into_inner());
        *seq = seq.wrapping_add(1);
        self.notify_cv.notify_all();
    }

    fn set_queued(&self, queued: bool) {
        self.queued.store(queued, Ordering::Release);
        if !queued {
            self.notify_waiters();
        }
    }

    fn is_queued(&self) -> bool {
        self.queued.load(Ordering::Acquire)
    }

    /// Lock-free per-chain cooldown gate for bounded waits on `ucl-pso-whole`.
    fn claim_wait_budget(&self, now_ms: u64, cooldown_ms: u64) -> bool {
        let now = now_ms.max(1);
        let next_allowed = self.wait_next_ms.load(Ordering::Acquire);
        if now < next_allowed {
            return false;
        }
        self.wait_next_ms
            .compare_exchange(
                next_allowed,
                now.saturating_add(cooldown_ms),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }
}

impl<T: Clone> WholeBuild<T> {
    pub(super) fn new() -> Self {
        Self {
            result: OnceLock::new(),
            retry_at: Mutex::new(None),
            queued: AtomicBool::new(false),
            wait_next_ms: AtomicU64::new(0),
            notify_seq: Mutex::new(0),
            notify_cv: std::sync::Condvar::new(),
        }
    }

    pub(super) fn get_or_build(&self, now: std::time::Instant, build: impl FnOnce() -> Result<T, HRESULT>) -> Result<T, HRESULT> {
        if let Some(result) = self.result.get() {
            return result.clone();
        }
        struct NotifyOnExit<'a, U>(&'a WholeBuild<U>);
        impl<U> Drop for NotifyOnExit<'_, U> {
            fn drop(&mut self) {
                self.0.notify_waiters();
            }
        }
        let _notify = NotifyOnExit(self);
        let mut retry_at = self.retry_at.lock().unwrap();
        if let Some(result) = self.result.get() {
            return result.clone();
        }
        if retry_at.is_some_and(|at| now < at) {
            return Err(crate::util::E_OUTOFMEMORY);
        }
        match build() {
            Err(hr) if hr == crate::util::E_OUTOFMEMORY => {
                *retry_at = Some(now + WHOLE_RETRY);
                Err(hr)
            }
            result => {
                let _ = self.result.set(result.clone());
                result
            }
        }
    }

    fn ready(&self) -> Option<Result<T, HRESULT>> {
        self.result.get().cloned()
    }

    /// Wait up to `timeout` for a queued background worker build of this whole form to settle,
    /// returning immediately once `result` is published, the worker releases ownership (e.g.
    /// transient OOM / panic), or `timeout` elapses. Never compiles on the calling thread's stack.
    fn wait_ready(&self, timeout: std::time::Duration) -> Option<Result<T, HRESULT>> {
        if let Some(result) = self.result.get() {
            return Some(result.clone());
        }
        if timeout.is_zero() || !self.is_queued() {
            return self.result.get().cloned();
        }
        let deadline = std::time::Instant::now() + timeout;
        let mut seq = self.notify_seq.lock().unwrap_or_else(|e| e.into_inner());
        let start_seq = *seq;
        loop {
            if let Some(result) = self.result.get() {
                return Some(result.clone());
            }
            if *seq != start_seq || !self.is_queued() {
                return self.result.get().cloned();
            }
            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return self.result.get().cloned();
            };
            let (next_seq, wait_res) = self
                .notify_cv
                .wait_timeout(seq, rem)
                .unwrap_or_else(|e| e.into_inner());
            seq = next_seq;
            if wait_res.timed_out() {
                return self.result.get().cloned();
            }
        }
    }
}

/// A transient whole-form OOM is retried after memory has had time to drain.
const WHOLE_RETRY: std::time::Duration = std::time::Duration::from_secs(10);

struct Chain {
    builder: Arc<PipelineBuilder>,
    /// Piece PSOs after piece 0, shared with in-flight command lists via `Arc` so retiring
    /// `tail` after `whole` succeeds never drops a PSO still referenced by a GPU command list.
    tail: Mutex<Option<TailPieces>>,
    words: u32,
    /// Original byte length of `whole_code` for lock-free Tier-0 fast-lane classification.
    whole_code_bytes: usize,
    /// Retained whole-form DXIL bytes until `whole` permanently settles (`Ok` or non-OOM `Err`).
    whole_code: Mutex<Vec<u8>>,
    whole: WholeBuild<ID3D12PipelineState>,
    indirect_noted: AtomicBool,
    /// a thread of its own builds the whole form (`whole_ready`)
    whole_sent: AtomicBool,
    /// Indirect dispatches that shrank (or skipped) without a ready whole form; drives Tier-1 priority.
    shrunk_hits: Arc<AtomicU32>,
    /// Optional captured recipe snapshot (`None` unless `UCL_PSO_RECIPE_DUMP` is enabled).
    recipe: Option<Arc<super::super::pso_recipes::RecipeSnapshot>>,
}

/// A chain for the thread that builds its whole form (D3D12 objects are free-threaded).
struct ChainRef(Arc<Chain>);
unsafe impl Send for ChainRef {}

impl ChainRef {
    fn whole_blob_cached(&self) -> bool {
        self.0.whole_blob_cached()
    }
}

impl Chain {
    /// Read-only cache presence check for Tier-0 fast-lane scheduling; run on the worker thread,
    /// never on a title command-recording thread.
    fn whole_blob_cached(&self) -> bool {
        if self.whole.result.get().is_some() {
            return true;
        }
        let code = self.whole_code.lock().unwrap().clone();
        if code.is_empty() {
            return self.whole.result.get().is_some();
        }
        compute_blob_cached(
            self.builder.signature.as_raw() as usize,
            &code,
            self.builder.flags.0,
            self.builder.node,
            &self.builder.samplers,
            self.builder.mode,
            self.builder.scope,
        )
    }

    /// Under `UCL_SPLIT_RELEASE_PIECES=1`, drop retained `whole_code` DXIL bytes once `whole`
    /// has permanently settled (`Ok` or non-OOM `Err`), and retire `tail` piece PSOs once
    /// `whole` succeeded AND `prefer_whole_enabled()` guarantees neither direct nor indirect
    /// dispatches will run the pieces again. Never drops COM objects while holding any mutex.
    fn maybe_release_after_whole_settled(&self) {
        if !release_pieces_enabled() || self.whole.ready().is_none() {
            return;
        }
        let freed_bytes = {
            let mut code = self.whole_code.lock().unwrap();
            let cap = code.capacity();
            if cap > 0 {
                *code = Vec::new();
            }
            cap
        };
        if freed_bytes > 0 {
            WHOLE_CODE_FREED_BYTES.fetch_add(freed_bytes as u64, Ordering::Relaxed);
        }
        if prefer_whole_enabled() && matches!(self.whole.ready(), Some(Ok(_))) {
            let retired = self.tail.lock().unwrap().take();
            if let Some(tail) = retired {
                PIECES_RELEASED.fetch_add(tail.len() as u64, Ordering::Relaxed);
                drop(tail);
            }
        }
    }

    /// Build the whole form (or take the one built). `on_title_thread` is true only when a title
    /// thread is synchronously blocked waiting for this compile (registers a long PC call).
    unsafe fn whole(&self, on_title_thread: bool) -> Result<ID3D12PipelineState, String> {
        let result = match self.whole.ready() {
            Some(result) => result,
            None => {
                // (only when a title thread is held while this compile lasts, as in any other long PC call)
                let _call = on_title_thread.then(super::super::pso_async::pc_call);
                let built = self.whole.get_or_build(std::time::Instant::now(), || {
                    let _recipe = self
                        .recipe
                        .as_ref()
                        .map(|snap| super::super::pso_recipes::enter_active_recipe(Some(snap)));
                    let code = self.whole_code.lock().unwrap().clone();
                    let bytes = code.len();
                    let started = std::time::Instant::now();
                    let (pso, in_driver, reused) = self.builder.pipeline(&code, &pc_iid(Kind::PipelineState))?;
                    let wall_ms = started.elapsed().as_millis();
                    let drv_ms = in_driver.as_millis();
                    if wall_ms >= 200 || bytes >= huge_pso_bytes() {
                        crate::xlog_info!(
                            "D3D12.X: split whole form ready for cs {:016x} ({} KiB DXIL, {} ms wall / {} ms driver, {})",
                            self.builder.record,
                            bytes >> 10,
                            wall_ms,
                            drv_ms,
                            if reused { "cached" } else { "compiled" },
                        );
                    }
                    Ok(pso)
                });
                if self.whole.ready().is_some() {
                    self.maybe_release_after_whole_settled();
                }
                built
            }
        };
        result.map_err(|hr| {
            if hr == crate::util::E_OUTOFMEMORY {
                "whole compute pipeline: out of memory".into()
            } else if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff() {
                "whole compute pipeline: cancelled before driver (warm cutoff)".into()
            } else {
                format!("whole compute pipeline ({hr:#x})")
            }
        })
    }
}

mod whole_queue;
use whole_queue::{FastProbe, WholeEntry, WholeJob, WholeQueue, WholeTier};

fn tier_thread_priority(tier: WholeTier) -> i32 {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL};
    match tier {
        WholeTier::Fast | WholeTier::Shrunk => THREAD_PRIORITY_NORMAL,
        WholeTier::Speculative => THREAD_PRIORITY_LOWEST,
    }
}

fn ensure_worker_priority(cur_prio: &mut i32, want_prio: i32) {
    if *cur_prio != want_prio {
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            SetThreadPriority(GetCurrentThread(), want_prio);
        }
        *cur_prio = want_prio;
    }
}

fn run_whole_job(job: WholeJob) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::super::pso_async::with_late_build(job);
    }))
    .is_ok()
}

/// Persistent background workers for building split programs' whole forms off the title thread:
/// - `ucl-pso-whole-fast` (64 MiB stack, `THREAD_PRIORITY_NORMAL`): classifies incoming cache
///   probes outside the queue lock and serves only Tier-0 jobs (cached driver blobs and small
///   `< huge_pso_bytes()` programs), eliminating head-of-line blocking behind a cold compile in
///   flight without adding concurrent huge-compile commit pressure.
/// - `ucl-pso-whole` (64 MiB stack): runs at most one large uncached compile at a time — Tier-1
///   actively-shrinking chains (`shrunk_hits > 0`) at `THREAD_PRIORITY_NORMAL` (highest hits
///   first), then Tier-2 speculative chains (`shrunk_hits == 0`) at `THREAD_PRIORITY_LOWEST`.
///   Falls back to serving all tiers if `ucl-pso-whole-fast` could not be spawned.
/// Each job runs under `pso_async::with_late_build` and `catch_unwind` so a panic cannot kill
/// either worker and strand queued chains.
fn whole_worker() -> Option<&'static Arc<WholeQueue>> {
    static QUEUE: OnceLock<Option<Arc<WholeQueue>>> = OnceLock::new();
    QUEUE
        .get_or_init(|| {
            let queue = Arc::new(WholeQueue::new());
            let fast_queue = Arc::clone(&queue);
            let has_fast = std::thread::Builder::new()
                .name("ucl-pso-whole-fast".into())
                .stack_size(64 << 20)
                .spawn(move || {
                    super::super::pso_async::disable_ecoqos_for_worker_thread();
                    while let Some(job) = fast_queue.pop_fast() {
                        if !run_whole_job(job) {
                            crate::xlog_warn!(
                                "D3D12.X: fast whole split-PSO worker caught a panic; continuing queued builds"
                            );
                        }
                    }
                })
                .is_ok();
            let slow_queue = Arc::clone(&queue);
            let spawned_slow = std::thread::Builder::new()
                .name("ucl-pso-whole".into())
                .stack_size(64 << 20)
                .spawn(move || {
                    super::super::pso_async::disable_ecoqos_for_worker_thread();
                    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL;
                    let mut cur_prio = THREAD_PRIORITY_NORMAL;
                    while let Some((job, tier)) = if has_fast {
                        slow_queue.pop_slow()
                    } else {
                        slow_queue.pop()
                    } {
                        ensure_worker_priority(&mut cur_prio, tier_thread_priority(tier));
                        if !run_whole_job(job) {
                            crate::xlog_warn!(
                                "D3D12.X: whole split-PSO worker caught a panic; continuing queued builds"
                            );
                            ensure_worker_priority(&mut cur_prio, THREAD_PRIORITY_NORMAL);
                        }
                    }
                })
                .is_ok();
            if spawned_slow {
                Some(queue)
            } else {
                if has_fast {
                    queue.close();
                }
                None
            }
        })
        .as_ref()
}

/// Clears `whole_sent` if a queued whole-form job panics or is dropped before completing normally.
struct WholeSentGuard {
    job: ChainRef,
    finished: bool,
}

impl WholeSentGuard {
    fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for WholeSentGuard {
    fn drop(&mut self) {
        if !self.finished && self.job.0.whole.ready().is_none() {
            self.job.0.whole_sent.store(false, Ordering::Release);
        }
        self.job.0.whole.set_queued(false);
    }
}

fn enqueue_whole_entry(entry: WholeEntry) -> bool {
    whole_worker().is_some_and(|queue| queue.push(entry))
}

#[cfg(test)]
fn enqueue_whole(job: WholeJob) -> bool {
    enqueue_whole_entry(WholeEntry {
        fast: false,
        probe_fast: None,
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        job,
    })
}

static CHAINS_LEN: AtomicUsize = AtomicUsize::new(0);
static WHOLE_ONLY_LEN: AtomicUsize = AtomicUsize::new(0);

/// `CHAINS` map guarded by a `RwLock` whose write guard keeps `len` atomically synchronized on
/// drop so empty-table dispatch fast paths execute with zero locks.
struct TrackedMap<V> {
    inner: std::sync::RwLock<HashMap<usize, V>>,
    len: &'static AtomicUsize,
}

struct TrackedMapGuard<'a, V> {
    guard: std::sync::RwLockWriteGuard<'a, HashMap<usize, V>>,
    len: &'static AtomicUsize,
}

impl<V> std::ops::Deref for TrackedMapGuard<'_, V> {
    type Target = HashMap<usize, V>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<V> std::ops::DerefMut for TrackedMapGuard<'_, V> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl<V> Drop for TrackedMapGuard<'_, V> {
    fn drop(&mut self) {
        self.len.store(self.guard.len(), Ordering::Release);
    }
}

impl<V: Clone> TrackedMap<V> {
    fn new(len: &'static AtomicUsize) -> Self {
        Self { inner: std::sync::RwLock::new(HashMap::new()), len }
    }

    fn lock(&self) -> std::sync::LockResult<TrackedMapGuard<'_, V>> {
        match self.inner.write() {
            Ok(guard) => Ok(TrackedMapGuard { guard, len: self.len }),
            Err(poison) => Err(std::sync::PoisonError::new(TrackedMapGuard {
                guard: poison.into_inner(),
                len: self.len,
            })),
        }
    }

    #[inline]
    fn get_cloned(&self, key: usize) -> Option<V> {
        if self.len.load(Ordering::Acquire) == 0 {
            return None;
        }
        self.inner.read().unwrap().get(&key).cloned()
    }

    #[inline]
    fn contains_key(&self, key: usize) -> bool {
        if self.len.load(Ordering::Acquire) == 0 {
            return false;
        }
        self.inner.read().unwrap().contains_key(&key)
    }
}

static CHAINS: LazyLock<TrackedMap<Arc<Chain>>> = LazyLock::new(|| TrackedMap::new(&CHAINS_LEN));
/// Whole-only PSOs loaded directly from the `DirectChain` cache namespace (`build_cached_whole`)
/// without creating split pieces; still need `set_unused_roots` for root params 6 & 7.
static DIRECT_CHAIN_WHOLE_ONLY: super::super::sharded::Sharded<()> = super::super::sharded::Sharded::new();

#[inline]
fn insert_whole_only(pso: usize) {
    DIRECT_CHAIN_WHOLE_ONLY.insert_and(pso, (), |prev| {
        if prev.is_none() {
            WHOLE_ONLY_LEN.fetch_add(1, Ordering::Release);
        }
    });
}

#[inline]
fn remove_whole_only(pso: usize) {
    if WHOLE_ONLY_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    DIRECT_CHAIN_WHOLE_ONLY.remove_and(pso, |prev| {
        if prev.is_some() {
            WHOLE_ONLY_LEN.fetch_sub(1, Ordering::AcqRel);
        }
    });
}

#[inline]
fn contains_whole_only(pso: usize) -> bool {
    WHOLE_ONLY_LEN.load(Ordering::Acquire) != 0 && DIRECT_CHAIN_WHOLE_ONLY.contains(pso)
}
/// Shared for the process lifetime so chains with a common piece also share its driver blob.
static SIGNATURES: LazyLock<Mutex<HashMap<(usize, Vec<u32>), ID3D12RootSignature>>> = LazyLock::new(Default::default);

fn sampler_key(samplers: &[pso::StaticSampler]) -> Vec<u32> {
    samplers.iter().flat_map(|(words, comparison)| words.iter().copied().chain([*comparison as u32])).collect()
}

unsafe fn signature_for(dev: &ID3D12Device, samplers: &[pso::StaticSampler]) -> Option<ID3D12RootSignature> {
    let key = (dev.as_raw() as usize, sampler_key(samplers));
    if let Some(signature) = SIGNATURES.lock().unwrap().get(&key).cloned() {
        return Some(signature);
    }
    let created = match pso::dispatch_chain_root_signature(dev, samplers) {
        Ok(signature) => signature,
        Err(e) => {
            note_translation_error(format!("dispatch-chain root signature: {e}"));
            return None;
        }
    };
    Some(SIGNATURES.lock().unwrap().entry(key).or_insert(created).clone())
}

/// Evict cached dispatch-chain root signatures belonging to a recycled preparation device so the
/// temporary `ID3D12Device` is released cleanly.
pub(super) fn evict_signatures_for_device(dev_raw: usize) {
    let stale: Vec<ID3D12RootSignature> = {
        let mut map = SIGNATURES.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(usize, Vec<u32>)> =
            map.keys().filter(|(d, _)| *d == dev_raw).cloned().collect();
        keys.into_iter().filter_map(|k| map.remove(&k)).collect()
    };
    drop(stale);
}

/// Offline preparation helper: compile and persist every piece of a split compute dispatch chain
/// under `ComputeBuild::DirectChain` on the caller's thread, releasing each PSO immediately without
/// registering into live `CHAINS` or spawning `ucl-pso-whole` background threads.
pub(super) unsafe fn prepare_pieces(
    this: *mut c_void,
    create: PsoFn,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    record: u64,
    samplers: &[pso::StaticSampler],
    plan: &DispatchChain,
) -> Result<(), String> {
    if plan.pieces.len() < 2 {
        return Err("dispatch chain has fewer than 2 pieces".into());
    }
    let dev = ID3D12Device::from_raw_borrowed(&this).ok_or("null device")?;
    let signature = signature_for(dev, samplers).ok_or("dispatch-chain root signature failed")?;
    let scope = driver_cache_scope(this);
    let iid = pc_iid(Kind::PipelineState);
    let lengths: Vec<usize> = plan.pieces.iter().map(Vec::len).collect();
    for orig_i in lpt_piece_order(&lengths) {
        let piece = &plan.pieces[orig_i];
        let mut raw = std::ptr::null_mut();
        let (hr, _, _) = compute_container_scoped(
            this,
            create,
            desc,
            signature.as_raw(),
            piece,
            samplers,
            record,
            &iid,
            &mut raw,
            ComputeBuild::DirectChain,
            scope,
        );
        if !raw.is_null() {
            forget_pso(raw as usize);
            super::super::pso_async::release(raw as usize);
        }
        if hr < 0 {
            return Err(format!("dispatch chain piece {orig_i} failed ({hr:#x})"));
        }
    }
    Ok(())
}

/// Offline preparation helper: compile and persist the `DirectChain` whole form of a split compute
/// shader on the caller's thread and release it immediately.
pub(super) unsafe fn prepare_direct_chain_whole(
    this: *mut c_void,
    create: PsoFn,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    record: u64,
    whole: &[u8],
    samplers: &[pso::StaticSampler],
) -> Result<(), String> {
    let dev = ID3D12Device::from_raw_borrowed(&this).ok_or("null device")?;
    let signature = signature_for(dev, samplers).ok_or("dispatch-chain root signature failed")?;
    let scope = driver_cache_scope(this);
    let iid = pc_iid(Kind::PipelineState);
    let mut raw = std::ptr::null_mut();
    let (hr, _, _) = compute_container_scoped(
        this,
        create,
        desc,
        signature.as_raw(),
        whole,
        samplers,
        record,
        &iid,
        &mut raw,
        ComputeBuild::DirectChain,
        scope,
    );
    if !raw.is_null() {
        forget_pso(raw as usize);
        super::super::pso_async::release(raw as usize);
    }
    if hr < 0 {
        Err(format!("dispatch chain whole form failed ({hr:#x})"))
    } else {
        Ok(())
    }
}

/// Try loading a previously cached whole PSO saved under the `DirectChain` root signature
/// (`Chain::whole` -> `ChainRoot::DirectConstants`) so warm runs bypass split-piece builds and
/// split scratch entirely while keeping root params 6 & 7 bound via `set_unused_roots`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn build_cached_whole(
    this: *mut c_void,
    create: PsoFn,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    iid: *const GUID,
    result: *mut *mut c_void,
    record: u64,
    whole: &[u8],
    samplers: &[pso::StaticSampler],
) -> Option<(*mut c_void, (HRESULT, std::time::Duration, bool))> {
    if result.is_null() || iid.is_null() {
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let signature = signature_for(dev, samplers)?;
    let rs = signature.as_raw();
    let res = compute_container(
        this,
        create,
        desc,
        rs,
        whole,
        samplers,
        record,
        iid,
        result,
        ComputeBuild::CachedDirectChain,
    );
    if res.0 >= 0 && !(*result).is_null() {
        insert_whole_only(*result as usize);
        static LOADED: AtomicUsize = AtomicUsize::new(0);
        let n = LOADED.fetch_add(1, Ordering::Relaxed) + 1;
        crate::xlog_info!(
            "D3D12.X: split whole form loaded upfront from DirectChain cache (record {:016x}, {} KiB, {:.1} ms driver, {} total)",
            record,
            whole.len() / 1024,
            res.1.as_secs_f64() * 1000.0,
            n
        );
        Some((rs, res))
    } else {
        None
    }
}

/// Longest-Processing-Time-first (LPT) piece order: indices sorted by descending DXIL byte
/// length (ties broken by original index) so the heaviest driver compile starts first and
/// overlaps with smaller pieces instead of adding tail latency at the end.
pub(super) fn lpt_piece_order(lengths: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]).then_with(|| a.cmp(&b)));
    order
}

pub(super) unsafe fn build(this: *mut c_void, create: PsoFn, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    iid: *const GUID, result: *mut *mut c_void, record: u64, whole: &[u8], samplers: &[pso::StaticSampler],
    plan: Arc<DispatchChain>) -> Option<usize> {
    if result.is_null() || iid.is_null() || plan.pieces.len() < 2 { return None; }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let signature = signature_for(dev, samplers)?;
    let rs = signature.as_raw() as usize;
    let builder = Arc::new(PipelineBuilder { device: dev.clone(), create, signature, samplers: samplers.to_vec(),
        flags: desc.Flags, node: desc.NodeMask, record, mode: ComputeBuild::DirectChain, scope: driver_cache_scope(this) });
    let active_recipe = if super::super::pso_recipes::enabled() {
        super::super::pso_recipes::current_recipe()
    } else {
        None
    };
    let lengths: Vec<usize> = plan.pieces.iter().map(Vec::len).collect();
    let order = lpt_piece_order(&lengths);
    let jobs = order.iter().map(|&orig_i| {
        let plan = plan.clone();
        let builder = builder.clone();
        let piece_recipe = active_recipe.clone();
        let iid = if orig_i == 0 { *iid } else { pc_iid(Kind::PipelineState) };
        Box::new(move || {
            let _recipe = piece_recipe
                .as_ref()
                .map(|snap| super::super::pso_recipes::enter_active_recipe(Some(snap)));
            builder.pipeline(&plan.pieces[orig_i], &iid).map_or(0, |(p, _, _)| p.into_raw() as usize)
        }) as super::super::pso_async::Job
    }).collect();
    // Take ownership of every success (in original piece order), including when a different piece failed.
    let largest = lengths.iter().copied().max().unwrap_or(0);
    let raw_built = super::super::pso_async::build_pieces(jobs, largest);
    let mut built: Vec<Option<ID3D12PipelineState>> = (0..plan.pieces.len()).map(|_| None).collect();
    for (&orig_i, p) in order.iter().zip(raw_built) {
        if p != 0 {
            built[orig_i] = Some(ID3D12PipelineState::from_raw(p as *mut c_void));
        }
    }
    let mut pieces = built.into_iter().collect::<Option<Vec<_>>>()?.into_iter();
    let first = pieces.next()?;
    let chain = Arc::new(Chain {
        builder,
        tail: Mutex::new(Some(Arc::new(pieces.collect()))),
        words: plan.dwords_per_group,
        whole_code_bytes: whole.len(),
        whole_code: Mutex::new(whole.to_vec()),
        whole: WholeBuild::new(),
        indirect_noted: AtomicBool::new(false),
        whole_sent: AtomicBool::new(false),
        shrunk_hits: Arc::new(AtomicU32::new(0)),
        recipe: active_recipe,
    });
    // Initialize the journal on this preparation worker, never on the first recording call.
    let _ = indirect_used();
    PROGRAMS.fetch_add(1, Ordering::Relaxed);
    PIECES.fetch_add(plan.pieces.len() as u64, Ordering::Relaxed);
    *result = first.into_raw();
    CHAINS.lock().unwrap().insert(*result as usize, chain.clone());
    // Eagerly pre-queue whole forms for chains known from prior runs to run indirectly, so they
    // load/compile during loading screens instead of stalling the first world frames.
    if EARLIER_INDIRECT_USED.contains(&record) {
        let _ = queue_whole(&chain);
    }
    Some(rs)
}

pub(super) struct DeferredForget(#[allow(dead_code)] Option<Arc<Chain>>);

pub(super) fn take_for_forget(pso: usize) -> DeferredForget {
    remove_whole_only(pso);
    let gone = if CHAINS_LEN.load(Ordering::Acquire) != 0 {
        CHAINS.lock().unwrap().remove(&pso)
    } else {
        None
    };
    DeferredForget(gone)
}

#[cfg(test)]
pub(super) fn forget(pso: usize) {
    drop(take_for_forget(pso));
}

pub(in crate::hle::d3d12x) unsafe fn whole(pso: usize) -> Result<Option<ID3D12PipelineState>, String> {
    let chain = CHAINS.get_cloned(pso);
    chain.map(|c| c.whole(true)).transpose()
}

/// A chain's root signature has two parameters more than the ABI one: the scratch view and the
/// slab's constants. Its whole form reads neither and runs before any piece set them – but a root
/// view left out holds nothing, and a driver prefetch from GPU address 0 removes the device on
/// NVIDIA (0x887A0006, as in `bind::scale_views`). So with `pso` a split program's, they get
/// `view` (a valid GPU address) and zeros; the pieces set their own over them.
pub(in crate::hle::d3d12x) unsafe fn set_unused_roots(list: &ID3D12GraphicsCommandList, pso: usize, view: u64) {
    if CHAINS_LEN.load(Ordering::Acquire) == 0 && WHOLE_ONLY_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let needs_chain_roots = CHAINS.contains_key(pso) || contains_whole_only(pso);
    if needs_chain_roots {
        list.SetComputeRootUnorderedAccessView(6, view);
        list.SetComputeRoot32BitConstants(7, 8, [0u32; 8].as_ptr().cast(), 0);
    }
}

/// The whole form of a split program for an indirect dispatch, which runs no chain (its group
/// counts are the GPU's).
pub(in crate::hle::d3d12x) enum Whole {
    /// no split program: the pipeline as it is
    Plain,
    Ready(ID3D12PipelineState),
    /// still being built on the `ucl-pso-whole` worker: this dispatch goes without it
    Late,
}

/// `whole` where a compute pipeline's dispatches go on without it while it is built
/// (`pso_async::cs_goes_on`): the whole form, the largest program the driver compiles, is queued
/// onto the single `ucl-pso-whole` worker, once, and until it is there its dispatches are left out
/// as those of any late compute pipeline. Built in the call, a retail title's render thread stood
/// in the driver's compiler for it (1.1 MB of DXIL) and every other thread that dispatched it
/// stood behind its build: no frame for over two minutes after its first world frame.
pub(in crate::hle::d3d12x) unsafe fn whole_ready(pso: usize) -> Result<Whole, String> {
    if CHAINS_LEN.load(Ordering::Acquire) == 0 {
        return Ok(Whole::Plain);
    }
    let chain = CHAINS.get_cloned(pso);
    let Some(chain) = chain else { return Ok(Whole::Plain) };
    if chain.whole.ready().is_some() {
        return chain.whole(false).map(Whole::Ready);
    }
    if !super::super::pso_async::cs_goes_on() {
        return chain.whole(true).map(Whole::Ready);
    }
    chain.shrunk_hits.fetch_add(1, Ordering::Release);
    if !queue_whole(&chain) {
        return chain.whole(true).map(Whole::Ready);
    }
    Ok(Whole::Late)
}

/// Queue `chain`'s whole form onto the `ucl-pso-whole` worker, once; false: it could not be.
fn queue_whole(chain: &Arc<Chain>) -> bool {
    if chain.whole_sent.swap(true, Ordering::AcqRel) {
        return true;
    }
    chain.whole.set_queued(true);
    let fast = chain.whole_code_bytes < huge_pso_bytes();
    let probe_fast = (!fast).then(|| {
        let probe_chain = ChainRef(chain.clone());
        Box::new(move || probe_chain.whole_blob_cached()) as FastProbe
    });
    let shrunk_hits = chain.shrunk_hits.clone();
    let guard = WholeSentGuard { job: ChainRef(chain.clone()), finished: false };
    let queued = enqueue_whole_entry(WholeEntry {
        fast,
        probe_fast,
        shrunk_hits,
        job: Box::new(move || {
            match unsafe { guard.job.0.whole(false) } {
                Ok(_) => guard.finish(),
                // out of memory (`WholeBuild`): no result is kept, and the guard lets a later
                // dispatch queue it again after `WHOLE_RETRY`
                Err(_) if guard.job.0.whole.ready().is_none() => drop(guard),
                Err(_)
                    if matches!(
                        guard.job.0.whole.ready(),
                        Some(Err(hr)) if hr == crate::util::E_ABORT && super::super::pso_async::is_warm_cutoff()
                    ) =>
                {
                    guard.finish();
                }
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: the whole form of a split compute program was not built ({e}): its indirect dispatches stay left out");
                    guard.finish();
                }
            }
        }),
    });
    if !queued {
        chain.whole_sent.store(false, Ordering::Release);
        chain.whole.set_queued(false);
    }
    queued
}

struct Ledger {
    charged: AtomicU64,
    retired: AtomicU64,
    pending: Mutex<HashMap<usize, u64>>,
}

struct Reservation<'a> {
    ledger: &'a Ledger,
    bytes: u64,
    charged_after: u64,
    shrunk: bool,
    committed: bool,
}

impl Reservation<'_> {
    fn bytes(&self) -> u64 {
        self.bytes
    }

    fn shrunk(&self) -> bool {
        self.shrunk
    }

    fn commit(mut self) -> u64 {
        self.committed = true;
        self.charged_after
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.ledger.charged.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

impl Ledger {
    fn new() -> Self {
        Self {
            charged: AtomicU64::new(0),
            retired: AtomicU64::new(0),
            pending: Mutex::new(HashMap::new()),
        }
    }

    fn charged_bytes(&self) -> u64 {
        self.charged.load(Ordering::Acquire)
    }

    fn reserve_exact(&self, bytes: u64, total: u64) -> Option<Reservation<'_>> {
        loop {
            let cur = self.charged.load(Ordering::Acquire);
            let next = cur.checked_add(bytes)?;
            if next > total {
                return None;
            }
            if self
                .charged
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(Reservation {
                    ledger: self,
                    bytes,
                    charged_after: next,
                    shrunk: false,
                    committed: false,
                });
            }
        }
    }

    fn reserve_hook(
        &self,
        needed: u64,
        group: u64,
        budget: u64,
        had: Option<u64>,
        total: u64,
        mut after_plan: impl FnMut(u64),
    ) -> Option<Reservation<'_>> {
        loop {
            let cur = self.charged.load(Ordering::Acquire);
            let plan = scratch_plan(needed, group, budget, had, cur, total);
            if !plan.make {
                return None;
            }
            after_plan(plan.bytes);
            let next = cur.saturating_add(plan.bytes);
            if self
                .charged
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(Reservation {
                    ledger: self,
                    bytes: plan.bytes,
                    charged_after: next,
                    shrunk: plan.shrunk,
                    committed: false,
                });
            }
        }
    }

    fn reserve(
        &self,
        needed: u64,
        group: u64,
        budget: u64,
        had: Option<u64>,
        total: u64,
    ) -> Option<Reservation<'_>> {
        self.reserve_hook(needed, group, budget, had, total, |_| {})
    }

    fn create_with<T>(
        &self,
        needed: u64,
        group: u64,
        budget: u64,
        had: Option<u64>,
        total: u64,
        create: impl FnOnce(u64) -> Option<T>,
    ) -> Result<Option<(T, u64, u64, bool)>, ()> {
        let Some(res) = self.reserve(needed, group, budget, had, total) else {
            return Ok(None);
        };
        let bytes = res.bytes();
        let shrunk = res.shrunk();
        let Some(buf) = create(bytes) else {
            return Err(());
        };
        let charged = res.commit();
        Ok(Some((buf, bytes, charged, shrunk)))
    }

    fn retired_bytes(&self) -> u64 {
        self.retired.load(Ordering::Acquire)
    }

    fn retire(&self, raw: usize, bytes: u64, defer: bool) -> u64 {
        if defer {
            let mut pending = self.pending.lock().unwrap();
            let prev = pending.insert(raw, bytes);
            debug_assert!(prev.is_none(), "retired split scratch address {raw:#x} already pending");
            let retired = self.retired.fetch_add(bytes, Ordering::AcqRel) + bytes;
            drop(pending);
            retired
        } else {
            self.charged.fetch_sub(bytes, Ordering::AcqRel);
            self.retired.load(Ordering::Acquire)
        }
    }

    fn gone_before(&self, raw: usize) -> Option<u64> {
        if self.retired.load(Ordering::Acquire) == 0 {
            return None;
        }
        self.pending.lock().unwrap().remove(&raw)
    }

    fn gone_after(&self, bytes: u64) {
        self.retired.fetch_sub(bytes, Ordering::AcqRel);
        self.charged.fetch_sub(bytes, Ordering::AcqRel);
    }
}

static LEDGER: LazyLock<Ledger> = LazyLock::new(Ledger::new);

fn retired_on(val: Option<&str>) -> bool {
    !val.is_some_and(|v| v.trim() == "0")
}

/// Whether retired split scratch stays charged until `late_release` frees it
/// (`UCL_SPLIT_SCRATCH_RETIRED=0` restores immediate uncounting on `Scratch::drop`).
fn retired_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| retired_on(std::env::var("UCL_SPLIT_SCRATCH_RETIRED").ok().as_deref()))
}

fn prefer_whole_on(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static TEST_PREFER_WHOLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestPreferWholeGuard(Option<bool>);

#[cfg(test)]
impl TestPreferWholeGuard {
    fn set(on: bool) -> Self {
        let prev = TEST_PREFER_WHOLE.with(|cell| cell.replace(Some(on)));
        Self(prev)
    }

    fn enable() -> Self {
        Self::set(true)
    }

    fn disable() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for TestPreferWholeGuard {
    fn drop(&mut self) {
        TEST_PREFER_WHOLE.with(|cell| cell.set(self.0));
    }
}

/// Whether split compute dispatches short-circuit to their already-built whole form
/// (`UCL_SPLIT_PREFER_WHOLE=1`, default `0`: keep running pieces while whole is ready until A/B
/// GPU measurements confirm whole is faster on retail split programs).
fn prefer_whole_enabled() -> bool {
    #[cfg(test)]
    if let Some(overridden) = TEST_PREFER_WHOLE.with(|cell| cell.get()) {
        return overridden;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| prefer_whole_on(std::env::var("UCL_SPLIT_PREFER_WHOLE").ok().as_deref()))
}

fn direct_whole_on(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static TEST_DIRECT_WHOLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestDirectWholeGuard(Option<bool>);

#[cfg(test)]
impl TestDirectWholeGuard {
    fn set(on: bool) -> Self {
        Self(TEST_DIRECT_WHOLE.with(|cell| cell.replace(Some(on))))
    }

    fn enable() -> Self {
        Self::set(true)
    }

    fn disable() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for TestDirectWholeGuard {
    fn drop(&mut self) {
        TEST_DIRECT_WHOLE.with(|cell| cell.set(self.0));
    }
}

/// Whether direct split compute dispatches asynchronously queue the whole form onto
/// `ucl-pso-whole` and switch to `whole` once ready (`UCL_SPLIT_DIRECT_WHOLE=1`, default `0`).
fn direct_whole_enabled() -> bool {
    #[cfg(test)]
    if let Some(overridden) = TEST_DIRECT_WHOLE.with(|cell| cell.get()) {
        return overridden;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| direct_whole_on(std::env::var("UCL_SPLIT_DIRECT_WHOLE").ok().as_deref()))
}

fn release_pieces_on(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
thread_local! {
    static TEST_RELEASE_PIECES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct TestReleasePiecesGuard(Option<bool>);

#[cfg(test)]
impl TestReleasePiecesGuard {
    fn set(on: bool) -> Self {
        Self(TEST_RELEASE_PIECES.with(|cell| cell.replace(Some(on))))
    }

    fn enable() -> Self {
        Self::set(true)
    }

    fn disable() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for TestReleasePiecesGuard {
    fn drop(&mut self) {
        TEST_RELEASE_PIECES.with(|cell| cell.set(self.0));
    }
}

/// Whether settled chains release `whole_code` DXIL bytes and (when `UCL_SPLIT_PREFER_WHOLE=1`)
/// retire `tail` piece PSOs safely via `Arc` once `whole` succeeds (`UCL_SPLIT_RELEASE_PIECES=1`,
/// default `0`).
fn release_pieces_enabled() -> bool {
    #[cfg(test)]
    if let Some(overridden) = TEST_RELEASE_PIECES.with(|cell| cell.get()) {
        return overridden;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| release_pieces_on(std::env::var("UCL_SPLIT_RELEASE_PIECES").ok().as_deref()))
}

/// Kill switch parser for `UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL` (default ON; `0`/`false`/`off` disables).
fn r1_whole_tail_on(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        let s = v.trim();
        s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_R1_WHOLE_TAIL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct R1WholeTailGuard(Option<bool>);

#[cfg(test)]
impl R1WholeTailGuard {
    fn set(on: bool) -> Self {
        let prev = TEST_R1_WHOLE_TAIL.with(|cell| cell.replace(Some(on)));
        Self(prev)
    }

    fn enable() -> Self {
        Self::set(true)
    }

    fn disable() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for R1WholeTailGuard {
    fn drop(&mut self) {
        TEST_R1_WHOLE_TAIL.with(|cell| cell.set(self.0));
    }
}

/// Whether split indirect dispatches with a ready whole form use 1 round + GPU count-buffer
/// whole-tail (`UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL`, default ON; `0`/`false`/`off` disables).
/// Strictly gated by [`use_r1_whole_tail`] so it never blocks or engages unless `chain.whole` is
/// already ready.
fn r1_whole_tail_enabled() -> bool {
    #[cfg(test)]
    if let Some(overridden) = TEST_R1_WHOLE_TAIL.with(|cell| cell.get()) {
        return overridden;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| r1_whole_tail_on(std::env::var("UCL_SPLIT_INDIRECT_R1_WHOLE_TAIL").ok().as_deref()))
}

/// Strict rule: never engage `r=1` count-buffer whole-tail unless `chain.whole` is already built,
/// so multi-round indirect dispatches never drop work while the whole form is pending or failed.
fn use_r1_whole_tail(enabled: bool, has_whole: bool) -> bool {
    enabled && has_whole
}

const MAX_INDIRECT_ROUNDS: u32 = 1024;

/// Kill switch parser for `UCL_SPLIT_INDIRECT_SCALE_SHRUNK` (default ON; `0`/`false`/`off` disables).
fn parse_scale_shrunk_rounds_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        let s = v.trim();
        s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_SCALE_SHRUNK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
struct ScaleShrunkGuard(Option<bool>);

#[cfg(test)]
impl ScaleShrunkGuard {
    fn set(on: bool) -> Self {
        let prev = TEST_SCALE_SHRUNK.with(|cell| cell.replace(Some(on)));
        Self(prev)
    }

    fn enable() -> Self {
        Self::set(true)
    }

    fn disable() -> Self {
        Self::set(false)
    }
}

#[cfg(test)]
impl Drop for ScaleShrunkGuard {
    fn drop(&mut self) {
        TEST_SCALE_SHRUNK.with(|cell| cell.set(self.0));
    }
}

fn scale_shrunk_rounds_enabled() -> bool {
    #[cfg(test)]
    if let Some(overridden) = TEST_SCALE_SHRUNK.with(|cell| cell.get()) {
        return overridden;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_scale_shrunk_rounds_enabled(
            std::env::var("UCL_SPLIT_INDIRECT_SCALE_SHRUNK").ok().as_deref(),
        )
    })
}

/// Nominal per-recording scratch size an indirect split dispatch expects when not starved for
/// ledger room (matches the host's Tier 1 shared-scratch target when enabled, or the capped
/// budget/total ceiling otherwise).
fn nominal_indirect_scratch_bytes(
    budget: u64,
    total: u64,
    shared_bytes: Option<u64>,
    group_bytes: u64,
) -> u64 {
    shared_bytes
        .unwrap_or_else(|| budget.min(total).min(scratch_pool::SHARED_DEFAULT_CAP))
        .max(group_bytes)
}

/// Compute slicer round count for a split indirect dispatch.
///
/// When `whole` is ready (`has_whole`), any grid exceeding `base_rounds` runs on the whole tail
/// (`rounds = 1` if `r1_whole_tail`, else `base_rounds`).
/// When `whole` is NOT ready (`!has_whole`) and the scratch buffer was shrunk below `nominal_bytes`
/// (e.g. `room == 0` forced `LEAST = 2 MiB`), per-round group capacity drops from `full_most` to
/// `actual_most`. Scaling `rounds` by `ceil(full_most / max(actual_most / 2, 1))` (accounting for
/// 2D slab floor rounding `floor(actual_most / g.x)` and clamped to `[base_rounds, 1024]`) keeps
/// full-scratch grids from overflowing and being silently dropped (`overflow_no_whole`).
fn indirect_rounds_for_scratch(
    base_rounds: u32,
    r1_whole_tail: bool,
    has_whole: bool,
    scale_shrunk: bool,
    scratch_bytes: u64,
    nominal_bytes: u64,
    group_bytes: u64,
) -> u32 {
    if r1_whole_tail {
        return 1;
    }
    if has_whole || !scale_shrunk || scratch_bytes >= nominal_bytes {
        return base_rounds;
    }
    let g = group_bytes.max(1);
    let full_most = (nominal_bytes / g).max(1);
    let actual_most = (scratch_bytes / g).max(1);
    if actual_most >= full_most {
        return base_rounds;
    }
    let denom = (actual_most / 2).max(1);
    let factor = full_most.div_ceil(denom);
    u64::from(base_rounds)
        .saturating_mul(factor)
        .clamp(u64::from(base_rounds), u64::from(MAX_INDIRECT_ROUNDS)) as u32
}

/// Safe command-buffer ceiling for scaled split-indirect piece rounds when `whole` is not yet
/// ready. Recording hundreds of piece rounds (528-1024 x pieces x barriers) bloats paired
/// local+non-local `ID3D12CommandAllocator` pages by 14-28 MB per dispatch; above this ceiling
/// we perform a strictly bounded wait on `ucl-pso-whole` and otherwise cap recorded rounds.
const MAX_SAFE_SCALED_INDIRECT_ROUNDS: u32 = 64;

/// Hard upper bound on a single title-thread wait for `ucl-pso-whole` when shrunk scratch would
/// otherwise scale past `MAX_SAFE_SCALED_INDIRECT_ROUNDS`, preventing multi-second cold-compile
/// stalls while allowing cached or nearly-finished whole builds to land cleanly.
const WHOLE_WAIT_FOR_SCALED_MAX: std::time::Duration = std::time::Duration::from_millis(250);

/// Per-chain cooldown between bounded whole-form waits so repeated dispatches of a chain whose
/// cold whole compile takes several seconds do not stall every draw or frame.
const WHOLE_WAIT_RETRY_COOLDOWN_MS: u64 = 2_000;

fn whole_wait_now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ScaledIndirectAction {
    /// Record piece chain directly with `rounds` (already bounded to safe command-buffer size).
    RunPieces(u32),
    /// Theoretical scaled rounds exceed the safe ceiling (or `hard_reclaim_active()` is engaged
    /// and rounds scaled above `base_rounds`): attempt a bounded wait for `ucl-pso-whole`,
    /// falling back to `fallback_rounds` if `whole` is still compiling or unavailable.
    WaitWholeOrCap { fallback_rounds: u32 },
}

fn plan_scaled_indirect_rounds(
    raw_rounds: u32,
    base_rounds: u32,
    has_whole: bool,
    hard_vram_pressure: bool,
    can_wait_whole: bool,
) -> ScaledIndirectAction {
    if has_whole {
        return ScaledIndirectAction::RunPieces(raw_rounds);
    }
    let safe_cap = if hard_vram_pressure {
        base_rounds
    } else {
        base_rounds.max(MAX_SAFE_SCALED_INDIRECT_ROUNDS)
    };
    if raw_rounds <= safe_cap {
        return ScaledIndirectAction::RunPieces(raw_rounds);
    }
    if can_wait_whole {
        ScaledIndirectAction::WaitWholeOrCap { fallback_rounds: safe_cap }
    } else {
        ScaledIndirectAction::RunPieces(safe_cap)
    }
}

pub(in crate::hle::d3d12x) fn scratch_gone_before(raw: usize) -> Option<u64> {
    LEDGER.gone_before(raw)
}

pub(in crate::hle::d3d12x) fn scratch_gone_after(bytes: u64) {
    LEDGER.gone_after(bytes);
}

pub(in crate::hle::d3d12x) fn retired_bytes() -> u64 {
    LEDGER.retired_bytes()
}

struct Scratch {
    buffer: ID3D12Resource,
    bytes: u64,
    dev: usize,
}

impl Drop for Scratch {
    fn drop(&mut self) {
        LIVE.fetch_sub(self.bytes, Ordering::Relaxed);
        LIVE_BUFFERS.fetch_sub(1, Ordering::Relaxed);
        let raw = self.buffer.as_raw() as usize;
        let defer = retired_enabled()
            && super::super::late_release::enabled()
            && unsafe { super::is_adopted(raw as *mut c_void) };
        let retired = LEDGER.retire(raw, self.bytes, defer);
        RETIRED_PEAK.fetch_max(retired, Ordering::Relaxed);
    }
}

/// list → the allocator it records on and the scratch its chains share: they are dispatched one
/// after another, with a barrier between them (the recordings keep it alive)
static SHARED: LazyLock<Mutex<HashMap<usize, (usize, std::sync::Weak<Scratch>)>>> = LazyLock::new(Default::default);
/// One recording list reuses indirect commands at offset zero. Buffer state transitions are
/// resource-wide, so storage is deliberately never shared across lists.
static COMMANDS: LazyLock<Mutex<HashMap<usize, (usize, Weak<CommandStorage>)>>> = LazyLock::new(Default::default);

struct CommandStorage {
    buffer: ID3D12Resource,
    bytes: u64,
    dev: usize,
}

const COMMAND_STORAGE_BYTES: u64 = 64 << 10;

fn command_storage_bytes(bytes: u64) -> u64 {
    bytes.max(COMMAND_STORAGE_BYTES).next_multiple_of(COMMAND_STORAGE_BYTES)
}

unsafe fn commands_for(
    dev: &ID3D12Device, list: usize, allocator: usize, bytes: u64,
) -> Option<Arc<CommandStorage>> {
    scratch_pool::commands_for_list(dev, list, allocator, bytes)
}

/// `list` begins another recording, which the GPU may run beside the last one.
pub(in crate::hle::d3d12x) fn list_reset(list: usize) {
    scratch_pool::list_reset_pool(list);
}

/// `to` records right after `from` on the same allocator: its chains go on in `from`'s scratch.
pub(in crate::hle::d3d12x) fn list_follows(from: usize, to: usize) {
    let mut shared = SHARED.lock().unwrap();
    if let Some(e) = shared.get(&from).cloned() {
        shared.insert(to, e);
    }
}

const SCRATCH_TOTAL_DEFAULT_BYTES: u64 = 384 << 20;
/// Tighter default total split-scratch ceiling on <= 16 GiB native Windows hosts
/// (covers 15.73-16 GiB systems, keeping room for 2 shared 64 MiB scratch buffers + headroom).
const SCRATCH_TOTAL_TIGHT_RAM_BYTES: u64 = 192 << 20;
const SCRATCH_TOTAL_TIGHT_RAM_THRESHOLD: u64 = 17 << 30;
/// Tighter default total split-scratch ceiling on unified-memory Wine hosts.
const SCRATCH_TOTAL_WINE_BYTES: u64 = 128 << 20;

pub(super) fn resolve_scratch_total_bytes(
    env: Option<&str>,
    under_wine: bool,
    total_phys: Option<u64>,
) -> u64 {
    if let Some(mb) = env.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&m| m > 0) {
        return mb.min(4096) << 20;
    }
    if under_wine {
        return SCRATCH_TOTAL_WINE_BYTES;
    }
    if total_phys.is_some_and(|ram| ram > 0 && ram <= SCRATCH_TOTAL_TIGHT_RAM_THRESHOLD) {
        return SCRATCH_TOTAL_TIGHT_RAM_BYTES;
    }
    SCRATCH_TOTAL_DEFAULT_BYTES
}

/// The scratch of all recordings alive together, `UCL_SPLIT_SCRATCH_TOTAL_MB` (384 MiB on >16 GiB
/// Windows, 192 MiB on <=16 GiB Windows, 128 MiB under Wine). A recording keeps its scratch until
/// its allocator is reset, and a title that records ahead of the GPU has many: with a bound on one
/// dispatch alone a retail title's world took 1.2 GB and went on growing.
fn scratch_total() -> u64 {
    static B: OnceLock<u64> = OnceLock::new();
    *B.get_or_init(|| {
        resolve_scratch_total_bytes(
            std::env::var("UCL_SPLIT_SCRATCH_TOTAL_MB").ok().as_deref(),
            crate::util::under_wine(),
            crate::ram_budget::total_physical(),
        )
    })
}

/// A recording gets at least this much (or one group's worth) however much the others hold.
const LEAST: u64 = 2 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ScratchPlan {
    bytes: u64,
    make: bool,
    shrunk: bool,
}

/// How much scratch a dispatch of `needed` bytes (`group` for one group) runs with at once: the
/// list's own buffer (`had` bytes) when that is enough or no more may be made (still enforcing
/// the `LEAST` floor whenever `want >= LEAST` so a tiny direct-dispatch buffer on the same list
/// cannot trap a later indirect dispatch below `LEAST`), else a new one of the bytes given
/// (`make` = make one, `shrunk` = `bytes < want`).
fn scratch_plan(needed: u64, group: u64, budget: u64, had: Option<u64>, live: u64, total: u64) -> ScratchPlan {
    let want = needed.min(budget).max(group);
    let room = total.saturating_sub(live);
    let min_reuse = if want >= LEAST { LEAST.max(group) } else { group };
    match had {
        Some(h) if h >= want || (room < want && h >= min_reuse) => ScratchPlan {
            bytes: h,
            make: false,
            shrunk: h < want,
        },
        _ => {
            let bytes = want.min(room.max(LEAST)).max(group);
            ScratchPlan {
                bytes,
                make: true,
                shrunk: bytes < want,
            }
        }
    }
}

#[cfg(test)]
fn scratch_bytes(needed: u64, group: u64, budget: u64, had: Option<u64>, live: u64, total: u64) -> (u64, bool) {
    let p = scratch_plan(needed, group, budget, had, live, total);
    (p.bytes, p.make)
}

/// A scratch for a chain of `needed` bytes recorded on `list` with `allocator`, whether a chain
/// before it on the list used it, and whether its size is less than `want`.
#[cfg(test)]
unsafe fn scratch_for(dev: &ID3D12Device, list: usize, allocator: usize, needed: u64, group: u64) -> Option<(Arc<Scratch>, bool, bool)> {
    let choice = scratch_pool::scratch_for_list(dev, list, allocator, needed, group)?;
    Some((choice.scratch, choice.used, choice.shrunk))
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn make_and_drop_scratch_for_test(
    dev: &ID3D12Device,
    bytes: u64,
    while_alive: impl FnOnce(),
) -> Option<()> {
    let list = 0x7600_5555usize;
    let alloc = 0x7600_5556usize;
    let (s, _, _) = scratch_for(dev, list, alloc, bytes, bytes)?;
    while_alive();
    list_reset(list);
    drop(s);
    Some(())
}

pub(in crate::hle::d3d12x) fn allocator_reset(allocator: usize) {
    scratch_pool::allocator_reset_pool(allocator);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn insert_empty_recordings_for_test(allocator: usize) {
    scratch_pool::insert_empty_recordings_for_test(allocator);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn has_recordings_entry_for_test(allocator: usize) -> bool {
    scratch_pool::has_recordings_entry_for_test(allocator)
}

/// Charge `bytes` and retire them under `raw` as a deferred split scratch would (`Scratch::drop`
/// of an adopted buffer), so a test can check that its Release clears them.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn retire_for_test(raw: usize, bytes: u64) {
    LEDGER.charged.fetch_add(bytes, Ordering::AcqRel);
    LEDGER.retire(raw, bytes, true);
}

/// Whether the retired split scratch at `raw` still waits for its Release.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn retired_pending_for_test(raw: usize) -> bool {
    LEDGER.pending.lock().unwrap().contains_key(&raw)
}

unsafe fn scratch_buffer(dev: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..Default::default()
    };
    let mut resource: Option<ID3D12Resource> = None;
    let started = std::time::Instant::now();
    let created = dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() },
        D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut resource);
    SCRATCH_CREATES.record(started.elapsed());
    created.ok()?;
    if let Some(r) = &resource {
        super::claim_committed_default(r.as_raw() as usize, super::CommittedOwner::SplitScratch);
        super::super::vram::note_local_budget_default_alloc(dev, bytes);
    }
    resource
}

fn remapped_grid(mut grid: [u32; 3], remap: Option<(u32, u32)>) -> Option<[u32; 3]> {
    if grid.into_iter().any(|n| n > 65_535) {
        return None;
    }
    if let Some((ratio, dim)) = remap {
        let count = grid.get_mut(dim as usize)?;
        let scaled = count.checked_mul(ratio)?;
        // D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION (an SDK macro, not in windows-rs).
        if scaled > 65_535 {
            return None;
        }
        *count = scaled;
    }
    Some(grid)
}

/// Called with the original six ABI views bound. The extended signature is
/// common to every piece and the whole fallback. Choose before recording any
/// part of the dispatch, including when scratch allocation fails.
pub(in crate::hle::d3d12x) unsafe fn dispatch(
    list: &ID3D12GraphicsCommandList, original: usize, pso: usize, allocator: usize, grid: [u32; 3],
) -> Result<(), String> {
    if grid.into_iter().any(|n| n > 65_535) {
        return Err("dispatch group count exceeds 65535 on one axis".into());
    }
    let [x, y, z] = grid;
    let chain = CHAINS.get_cloned(pso);
    let Some(chain) = chain else {
        match remapped_grid(grid, super::pso_dispatch_remap_exact(pso)) {
            Some([x, y, z]) => list.Dispatch(x, y, z),
            None => {
                let whole = super::remap_fallback::whole_exact(pso)?;
                let whole_raw = whole.as_raw() as usize;
                super::bind_pipeline_exact(list.as_raw(), original, whole_raw);
                super::super::bind::set_pc_bound_pso_if_present(list.as_raw(), whole_raw);
                list.Dispatch(x, y, z);
            }
        }
        return Ok(())
    };
    if grid.contains(&0) { return Ok(()); }
    let use_direct_whole = prefer_whole_enabled() || direct_whole_enabled();
    if use_direct_whole {
        match chain.whole.ready() {
            Some(Ok(whole)) => {
                let whole_raw = whole.as_raw() as usize;
                super::bind_pipeline_exact(list.as_raw(), original, whole_raw);
                super::super::bind::set_pc_bound_pso_if_present(list.as_raw(), whole_raw);
                list.Dispatch(x, y, z);
                DIRECT_WHOLE.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            None if direct_whole_enabled() => {
                queue_whole(&chain);
            }
            _ => {}
        }
    }
    let Some(tail) = chain.tail.lock().unwrap().clone() else {
        // `tail` is retired strictly after `chain.whole` settles `Ok` under `prefer_whole_enabled()`.
        let whole = chain.whole(false)?;
        let whole_raw = whole.as_raw() as usize;
        super::bind_pipeline_exact(list.as_raw(), original, whole_raw);
        super::super::bind::set_pc_bound_pso_if_present(list.as_raw(), whole_raw);
        list.Dispatch(x, y, z);
        DIRECT_WHOLE.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    };
    // A title Reset can switch to a different PC allocator while this
    // recording is still submitted on the old one. Retain by backing.
    let allocator = if super::super::alloc_pool::enabled() {
        super::super::alloc_pool::recording_backing(list.as_raw() as usize).unwrap_or(0)
    } else { allocator };
    let group = u64::from(chain.words) * 4;
    let needed = grid.into_iter().fold(group, |s, n| s.saturating_mul(n as u64));
    WANTED.fetch_max(needed, Ordering::Relaxed);
    let list_raw = list.as_raw() as usize;
    let choice = (allocator != 0 && list.GetType() != D3D12_COMMAND_LIST_TYPE_BUNDLE)
        .then(|| scratch_pool::scratch_for_list(&chain.builder.device, list_raw, allocator, needed, group))
        .flatten();
    let Some(choice) = choice else {
        let whole = chain.whole(true)?;
        let whole_raw = whole.as_raw() as usize;
        super::bind_pipeline_exact(list.as_raw(), original, whole_raw);
        super::super::bind::set_pc_bound_pso_if_present(list.as_raw(), whole_raw);
        list.Dispatch(x, y, z);
        return Ok(());
    };
    let most = (choice.scratch.bytes / group).max(1);
    let slabs = pso::dispatch_slabs(grid, most);
    let first = ID3D12PipelineState::from_raw_borrowed(&(pso as *mut c_void)).ok_or("first compute piece")?.clone();
    DISPATCHES.fetch_add(1, Ordering::Relaxed);
    SLABS.fetch_add(slabs.len() as u64, Ordering::Relaxed);
    pso::record_dispatch_chain_slabs(
        list, &slabs, &choice.scratch.buffer, choice.used,
        std::iter::once(&first).chain(tail.iter()),
        |piece| super::bind_pipeline_exact(list.as_raw(), original, piece.as_raw() as usize),
    );
    super::super::bind::set_pc_bound_pso_if_present(list.as_raw(), 0);
    let dev_raw = chain.builder.device.as_raw() as usize;
    scratch_pool::record_list_use(
        list_raw,
        allocator,
        dev_raw,
        choice.list_type,
        choice.shared,
        choice.shared_refused,
        choice.scratch,
        first,
        chain,
        Some(tail),
        None,
        None,
    );
    Ok(())
}

/// Whether `pso` is a split compute program's first piece.
pub(in crate::hle::d3d12x) fn is_split(pso: usize) -> bool {
    CHAINS.contains_key(pso)
}

/// Whether `dispatch()` would currently route split program `pso` directly to its `whole` form.
pub(in crate::hle::d3d12x) fn direct_uses_whole(pso: usize) -> bool {
    prefer_whole_enabled()
        && CHAINS
            .get_cloned(pso)
            .is_some_and(|c| matches!(c.whole.ready(), Some(Ok(_))))
}

pub(super) fn indirect_rounds() -> u32 {
    static ROUNDS: OnceLock<u32> = OnceLock::new();
    *ROUNDS.get_or_init(|| std::env::var("UCL_SPLIT_INDIRECT_ROUNDS").ok().and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0).unwrap_or(16u32).min(MAX_INDIRECT_ROUNDS))
}

/// What `execute_indirect` did with a split program's indirect dispatch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::hle::d3d12x) enum Indirect {
    /// its chain ran
    Ran,
    /// not a split program, its whole form is preferred and already built (`UCL_SPLIT_PREFER_WHOLE=1`),
    /// or its chain cannot run here: the whole form (`whole_ready`)
    Whole,
}

#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn execute_indirect(
    list: &ID3D12GraphicsCommandList, original: usize, pso: usize, allocator: usize, args: u64,
    bind: impl FnOnce(usize) -> Result<(), String>,
) -> Result<Indirect, String> {
    execute_indirect_with(list, original, pso, allocator, args, || {}, bind)
}

/// Pair the final Whole selection with its dispatch-only signature before recording.
/// Piece-only chains use a different signature and never need this cache lookup.
fn prepare_indirect_tail<P, S>(
    whole: Option<P>,
    lookup: impl FnOnce() -> Result<S, String>,
) -> Result<Option<(P, S)>, String> {
    match whole {
        Some(pso) => Ok(Some((pso, lookup()?))),
        None => Ok(None),
    }
}

/// Run one Dispatch-only indirect command through an existing split chain: the pieces a direct
/// dispatch runs, each round's root constants and groups from the slicer's commands
/// (`pso::chain_command_signature`), so it waits for no other build. The slicer writes either
/// bounded piece commands or the whole-form command, never a partial chain; the latter is left out
/// while the whole form is not there (queued as for `whole_ready`, never waited for). With
/// `UCL_SPLIT_PREFER_WHOLE=1`, once the whole form is ready this returns `Indirect::Whole`
/// immediately so the caller runs one indirect dispatch against the whole PSO with no scratch,
/// slicer, or piece loop.
/// `on_record` runs once immediately before any GPU commands/markers are recorded on `list` (never
/// on `Ok(Indirect::Whole)` or pre-recording setup errors).
pub(in crate::hle::d3d12x) unsafe fn execute_indirect_with(
    list: &ID3D12GraphicsCommandList, original: usize, pso: usize, allocator: usize, args: u64,
    on_record: impl FnOnce(),
    bind: impl FnOnce(usize) -> Result<(), String>,
) -> Result<Indirect, String> {
    let Some(chain) = CHAINS.get_cloned(pso) else { return Ok(Indirect::Whole) };
    note_indirect_use(&chain);
    if prefer_whole_enabled() && matches!(chain.whole.ready(), Some(Ok(_))) {
        INDIRECT_WHOLE.fetch_add(1, Ordering::Relaxed);
        return Ok(Indirect::Whole);
    }
    let Some(tail) = chain.tail.lock().unwrap().clone() else {
        INDIRECT_WHOLE.fetch_add(1, Ordering::Relaxed);
        return Ok(Indirect::Whole);
    };
    let allocator = if super::super::alloc_pool::enabled() {
        super::super::alloc_pool::recording_backing(list.as_raw() as usize).unwrap_or(0)
    } else { allocator };
    if allocator == 0 || list.GetType() == D3D12_COMMAND_LIST_TYPE_BUNDLE { return Ok(Indirect::Whole); }
    let group = u64::from(chain.words) * 4;
    let list_raw = list.as_raw() as usize;
    let Some(choice) = scratch_pool::scratch_for_list(
        &chain.builder.device, list_raw, allocator, scratch_budget(), group,
    ) else {
        return Ok(Indirect::Whole);
    };
    let scratch = choice.scratch;
    let shrunk = choice.shrunk;
    let shared_scratch = choice.shared;
    let shared_refused = choice.shared_refused;
    let list_type = choice.list_type;
    let signature = pso::chain_command_signature(&chain.builder.device, &chain.builder.signature)?;
    // for a dispatch whose groups do not fit the slicer's rounds
    let mut whole = match chain.whole.ready() {
        Some(result) => result.ok(),
        None => {
            chain.shrunk_hits.fetch_add(if shrunk { 4 } else { 1 }, Ordering::Release);
            queue_whole(&chain);
            None
        }
    };
    let mut has_whole = whole.is_some();
    let mut r1_whole_tail = use_r1_whole_tail(r1_whole_tail_enabled(), has_whole);
    let base_rounds = indirect_rounds();
    let nominal_bytes = nominal_indirect_scratch_bytes(
        scratch_budget(),
        scratch_total(),
        scratch_pool::shared_scratch_bytes_for_device(chain.builder.device.as_raw()),
        group,
    );
    let raw_rounds = indirect_rounds_for_scratch(
        base_rounds,
        r1_whole_tail,
        has_whole,
        scale_shrunk_rounds_enabled(),
        scratch.bytes,
        nominal_bytes,
        group,
    );
    let hard_vram_pressure = super::super::vram::hard_reclaim_active();
    let can_wait_whole = !has_whole && chain.whole.ready().is_none() && chain.whole_code_bytes > 0;
    let rounds = match plan_scaled_indirect_rounds(
        raw_rounds,
        base_rounds,
        has_whole,
        hard_vram_pressure,
        can_wait_whole,
    ) {
        ScaledIndirectAction::RunPieces(r) => r,
        ScaledIndirectAction::WaitWholeOrCap { fallback_rounds } => {
            chain.shrunk_hits.fetch_add(1024, Ordering::Release);
            let _ = queue_whole(&chain);
            let now_ms = whole_wait_now_ms();
            let waited = if let Some(Ok(w)) = chain.whole.ready() {
                Some((Some(Ok(w)), std::time::Duration::ZERO))
            } else if chain.whole.is_queued()
                && chain.whole.claim_wait_budget(now_ms, WHOLE_WAIT_RETRY_COOLDOWN_MS)
            {
                let started = std::time::Instant::now();
                let _call = super::super::pso_async::pc_call();
                let res = chain.whole.wait_ready(WHOLE_WAIT_FOR_SCALED_MAX);
                Some((res, started.elapsed()))
            } else {
                None
            };
            match waited {
                Some((Some(Ok(w)), elapsed)) => {
                    let n = SHRUNK_WAITED_WHOLE.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 8 || n.is_power_of_two() {
                        crate::xlog_info!(
                            "D3D12.X: split indirect waited {} ms for whole form instead of {} shrunk rounds (cs {:016x}, {} so far)",
                            elapsed.as_millis(),
                            raw_rounds,
                            chain.builder.record,
                            n,
                        );
                    }
                    if prefer_whole_enabled() {
                        INDIRECT_WHOLE.fetch_add(1, Ordering::Relaxed);
                        return Ok(Indirect::Whole);
                    }
                    whole = Some(w);
                    has_whole = true;
                    r1_whole_tail = use_r1_whole_tail(r1_whole_tail_enabled(), true);
                    if r1_whole_tail { 1 } else { base_rounds }
                }
                _ => fallback_rounds,
            }
        }
    };
    // The bounded wait above can supply a Whole even when the initial lookup missed.
    // Keep creation fallible before commands_for, on_record and any list mutation.
    let whole_tail = prepare_indirect_tail(whole, || pso::dispatch_command_signature(&chain.builder.device))?;
    if shrunk && whole_tail.is_none() {
        SHRUNK_NO_WHOLE.fetch_add(1, Ordering::Relaxed);
    }
    let capped = !has_whole && rounds < raw_rounds;
    if capped {
        SHRUNK_ROUNDS_WANTED_MAX.fetch_max(u64::from(raw_rounds), Ordering::Relaxed);
        SHRUNK_ROUNDS_CAPPED_TO.store(u64::from(rounds), Ordering::Relaxed);
        let capped_n = SHRUNK_ROUNDS_CAPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if capped_n <= 8 || capped_n.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: split indirect capped scaled rounds {} -> {} (raw wanted {}, scratch {} KiB < {} KiB nominal, hard_vram={}, cs {:016x}, {} capped so far)",
                base_rounds,
                rounds,
                raw_rounds,
                scratch.bytes >> 10,
                nominal_bytes >> 10,
                hard_vram_pressure,
                chain.builder.record,
                capped_n,
            );
        }
    }
    if rounds > base_rounds {
        let scaled_n = SHRUNK_ROUNDS_SCALED.fetch_add(1, Ordering::Relaxed) + 1;
        if !capped && (scaled_n <= 8 || scaled_n.is_power_of_two()) {
            crate::xlog_info!(
                "D3D12.X: split indirect scaled rounds {} -> {} for shrunk scratch ({} KiB < {} KiB nominal) without ready whole (cs {:016x}, {} so far)",
                base_rounds,
                rounds,
                scratch.bytes >> 10,
                nominal_bytes >> 10,
                chain.builder.record,
                scaled_n,
            );
        }
    }
    let stats_buf = if adapt_rounds_enabled() {
        adapt_stats_buf(&chain.builder.device, chain.builder.record)
    } else {
        indirect_stats_enabled().then(|| indirect_stats_buf(&chain.builder.device)).flatten()
    };
    let rounds = match &stats_buf {
        Some(b) if adapt_rounds_enabled() && !has_whole => {
            let known = rounds_learned().one.contains(&chain.builder.record);
            let fewer = adapted_rounds(rounds, &IndirectStats::decode(&b.snapshot()), known);
            if fewer < rounds {
                ADAPT_ONE_ROUND.fetch_add(1, Ordering::Relaxed);
            }
            fewer
        }
        _ => rounds,
    };
    let command_bytes = pso::chain_commands_bytes(rounds, r1_whole_tail);
    let commands = commands_for(
        &chain.builder.device, list.as_raw() as usize, allocator, command_bytes,
    ).ok_or("no command buffer for split ExecuteIndirect")?;
    let first = ID3D12PipelineState::from_raw_borrowed(&(pso as *mut c_void)).ok_or("first compute piece")?.clone();
    let pieces = (1usize + tail.len()) as u32;
    let cs_hash = chain.builder.record;
    let stats_arg = stats_buf.as_ref().map(|b| (b.gpu_va, has_whole));
    // Strictly before `stamp_compute_ei` / `mark_split_pipeline` so `gpu_profile::begin`
    // stays outside DRED's `SplitPipeline`..`Restore` breadcrumb window.
    on_record();
    let ei_ord = super::super::submit_markers::stamp_compute_ei(
        list.as_raw(),
        super::super::submit_markers::ComputeEiMeta {
            kind: "dispatch chain",
            pso,
            cs_hash,
            pieces,
            rounds,
            has_whole,
            max_count: 1,
            has_count_buf: r1_whole_tail,
            args_va: args,
        },
    );
    let split_meta = super::super::dred::SplitChainMeta {
        cs_hash,
        pieces,
        rounds,
        has_whole,
        ei_ord,
    };
    super::super::dred::mark_split_pipeline(list.as_raw(), original, pso, split_meta);
    let slicer_res = super::super::dred::without_pipeline_markers(|| {
        if r1_whole_tail {
            pso::record_indirect_slicer_count_with(
                list, args, rounds, (scratch.bytes / group).max(1), &commands.buffer, stats_arg,
                |slicer| super::bind_pipeline_exact(list.as_raw(), original, slicer.as_raw() as usize),
            )
        } else {
            pso::record_indirect_slicer_with(
                list, args, rounds, (scratch.bytes / group).max(1), &commands.buffer, stats_arg,
                |slicer| super::bind_pipeline_exact(list.as_raw(), original, slicer.as_raw() as usize),
            )
        }
    });
    super::super::bind::invalidate_pc_root_cache(list.as_raw(), false);
    if let Err(e) = slicer_res {
        super::super::dred::clear_last_split_meta(list.as_raw());
        return Err(e);
    }
    let bound = bind(chain.builder.signature.as_raw() as usize);
    if bound.is_ok() {
        if super::super::dred::dred_ei() {
            let scratch_buf = super::super::dred::BufRef {
                ptr: scratch.buffer.as_raw() as usize,
                id: 0,
                va: scratch.buffer.GetGPUVirtualAddress(),
                len: scratch.bytes,
                shared: shared_scratch.is_some(),
            };
            let cmds_buf = super::super::dred::BufRef {
                ptr: commands.buffer.as_raw() as usize,
                id: 0,
                va: commands.buffer.GetGPUVirtualAddress(),
                len: commands.bytes,
                shared: false,
            };
            super::super::bind::note_dispatch_chain_indirect(
                list.as_raw(),
                signature.as_raw() as usize,
                original,
                pso,
                args,
                scratch_buf,
                cmds_buf,
                split_meta,
            );
        }
        super::super::dred::without_pipeline_markers(|| {
            super::with_ei_note_kind("dispatch chain", || {
                if r1_whole_tail {
                    if let Some((whole, tail_signature)) = &whole_tail {
                        super::bind_pipeline_exact(list.as_raw(), original, whole.as_raw() as usize);
                        list.ExecuteIndirect(
                            tail_signature,
                            1,
                            &commands.buffer,
                            pso::chain_tail_offset(rounds),
                            &commands.buffer,
                            pso::chain_whole_count_offset(rounds),
                        );
                    }
                    pso::record_dispatch_chain_indirect_r1(
                        list,
                        &signature,
                        &commands.buffer,
                        pso::chain_r0_count_offset(rounds),
                        &scratch.buffer,
                        std::iter::once(&first).chain(tail.iter()),
                        |piece| super::bind_pipeline_exact(list.as_raw(), original, piece.as_raw() as usize),
                    );
                } else {
                    if let Some((whole, tail_signature)) = &whole_tail {
                        super::bind_pipeline_exact(list.as_raw(), original, whole.as_raw() as usize);
                        list.ExecuteIndirect(tail_signature, 1, &commands.buffer,
                            pso::chain_tail_offset(rounds), None::<&ID3D12Resource>, 0);
                    }
                    pso::record_dispatch_chain_indirect(
                        list, &signature, &commands.buffer, rounds, &scratch.buffer, std::iter::once(&first).chain(tail.iter()),
                        |piece| super::bind_pipeline_exact(list.as_raw(), original, piece.as_raw() as usize),
                    );
                }
            });
        });
        super::super::bind::set_pc_bound_pso_if_present(list.as_raw(), 0);
    } else {
        super::super::dred::clear_last_split_meta(list.as_raw());
    }
    pso::restore_indirect_commands(list, &commands.buffer);
    let dev_raw = chain.builder.device.as_raw() as usize;
    scratch_pool::record_list_use(
        list_raw,
        allocator,
        dev_raw,
        list_type,
        shared_scratch,
        shared_refused,
        scratch,
        first,
        chain,
        Some(tail),
        Some(commands),
        stats_buf,
    );
    bound?;
    INDIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    INDIRECT_PIECES.fetch_add(u64::from(pieces), Ordering::Relaxed);
    if has_whole {
        INDIRECT_WITH_WHOLE.fetch_add(1, Ordering::Relaxed);
    }
    if r1_whole_tail {
        R1_WHOLE_TAIL_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    if shrunk {
        INDIRECT_SHRUNK.fetch_add(1, Ordering::Relaxed);
    }
    Ok(Indirect::Ran)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) mod tests;

#[cfg(test)]
mod tests_hotpath {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn late_signature_piece_only_avoids_even_a_failing_lookup() {
        let mut calls = 0;
        let tail = prepare_indirect_tail(None::<u32>, || {
            calls += 1;
            Err::<u32, _>("unused signature".to_owned())
        });
        assert_eq!(calls, 0);
        assert_eq!(tail, Ok(None));
    }

    #[test]
    fn late_signature_selected_tail_pairs_once_and_keeps_both_objects_alive() {
        use std::rc::Rc;

        let pso = Rc::new(17);
        let sig = Rc::new(29);
        let mut calls = 0;
        let pair = prepare_indirect_tail(Some(pso.clone()), || {
            calls += 1;
            Ok(sig.clone())
        })
        .unwrap()
        .unwrap();
        assert_eq!(calls, 1);
        assert!(Rc::ptr_eq(&pair.0, &pso));
        assert!(Rc::ptr_eq(&pair.1, &sig));
        drop(pair);
        assert_eq!(Rc::strong_count(&pso), 1);
        assert_eq!(Rc::strong_count(&sig), 1);
    }

    #[test]
    fn late_signature_required_lookup_error_never_becomes_a_piece_only_fallback() {
        let pso = std::rc::Rc::new(17);
        let error = prepare_indirect_tail(Some(pso.clone()), || {
            Err::<u32, _>("CreateCommandSignature".to_owned())
        })
        .unwrap_err();
        assert_eq!(error, "CreateCommandSignature");
        assert_eq!(std::rc::Rc::strong_count(&pso), 1);
    }

    #[test]
    fn one_round_only_while_no_grid_needed_more() {
        let seen = |calls, max_needed, overflow_dropped| IndirectStats { calls, max_needed, overflow_dropped, ..Default::default() };
        assert_eq!(adapted_rounds(16, &seen(ADAPT_AFTER_CALLS - 1, 0, 0), false), 16, "too few seen");
        assert_eq!(adapted_rounds(16, &seen(ADAPT_AFTER_CALLS, 0, 0), false), 1);
        assert_eq!(adapted_rounds(16, &seen(5000, 1, 0), false), 1);
        assert_eq!(adapted_rounds(16, &seen(5000, 2, 0), false), 16);
        assert_eq!(adapted_rounds(16, &seen(5000, 1, 1), false), 16);
        assert_eq!(adapted_rounds(1, &seen(5000, 0, 0), false), 1);
        assert_eq!(adapted_rounds(16, &seen(0, 0, 0), true), 1, "known from an earlier run");
        assert_eq!(adapted_rounds(16, &seen(1, 2, 0), true), 16, "and wrong this time");
        assert_eq!(adapted_rounds(16, &seen(1, 1, 1), true), 16);
        let known = known_one_round("00000000000000a1\n00000000000000a2\nnot a record\n", "00000000000000a2\n00000000000000a3\n");
        assert_eq!(known, HashSet::from([0xa1]), "what needed more in any run begins with all");
    }

    #[test]
    fn tracked_map_keeps_atomic_len_synced_across_insert_remove_and_clear() {
        static TEST_LEN: AtomicUsize = AtomicUsize::new(0);
        let map = TrackedMap::<u32>::new(&TEST_LEN);
        assert_eq!(TEST_LEN.load(Ordering::Acquire), 0);
        assert!(!map.contains_key(0x1111));
        assert_eq!(map.get_cloned(0x1111), None);

        {
            let mut g = map.lock().unwrap();
            g.insert(0x1111, 10);
            g.insert(0x2222, 20);
        }
        assert_eq!(TEST_LEN.load(Ordering::Acquire), 2);
        assert!(map.contains_key(0x1111));
        assert_eq!(map.get_cloned(0x2222), Some(20));

        // Duplicate insert must not inflate len.
        map.lock().unwrap().insert(0x1111, 11);
        assert_eq!(TEST_LEN.load(Ordering::Acquire), 2);
        assert_eq!(map.get_cloned(0x1111), Some(11));

        map.lock().unwrap().remove(&0x1111);
        assert_eq!(TEST_LEN.load(Ordering::Acquire), 1);
        assert!(!map.contains_key(0x1111));
        assert!(map.contains_key(0x2222));

        map.lock().unwrap().clear();
        assert_eq!(TEST_LEN.load(Ordering::Acquire), 0);
        assert!(!map.contains_key(0x2222));
    }

    #[test]
    fn whole_only_len_syncs_with_insert_duplicate_and_forget() {
        let pso_a = 0x7E57_C001usize;
        let pso_b = 0x7E57_C002usize;
        forget(pso_a);
        forget(pso_b);

        let base = WHOLE_ONLY_LEN.load(Ordering::Acquire);
        assert!(!contains_whole_only(pso_a));

        insert_whole_only(pso_a);
        assert_eq!(WHOLE_ONLY_LEN.load(Ordering::Acquire), base + 1);
        assert!(contains_whole_only(pso_a));

        // Duplicate insert must not double-count.
        insert_whole_only(pso_a);
        assert_eq!(WHOLE_ONLY_LEN.load(Ordering::Acquire), base + 1);

        insert_whole_only(pso_b);
        assert_eq!(WHOLE_ONLY_LEN.load(Ordering::Acquire), base + 2);
        assert!(contains_whole_only(pso_b));

        // Forgetting removes cleanly and never underflows on repeated forget.
        forget(pso_a);
        assert_eq!(WHOLE_ONLY_LEN.load(Ordering::Acquire), base + 1);
        assert!(!contains_whole_only(pso_a));
        forget(pso_a);
        assert_eq!(WHOLE_ONLY_LEN.load(Ordering::Acquire), base + 1);

        forget(pso_b);
        assert_eq!(WHOLE_ONLY_LEN.load(Ordering::Acquire), base);
        assert!(!contains_whole_only(pso_b));
    }

    #[test]
    fn set_unused_roots_and_whole_ready_fast_path_respect_whole_only_entries() {
        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            uav_calls: AtomicU32,
            const_calls: AtomicU32,
        }
        unsafe extern "system" fn set_cs_consts(
            this: *mut c_void,
            slot: u32,
            count: u32,
            _data: *const c_void,
            _offset: u32,
        ) {
            assert_eq!(slot, 7);
            assert_eq!(count, 8);
            (*this.cast::<FakeList>()).const_calls.fetch_add(1, Ordering::SeqCst);
        }
        unsafe extern "system" fn set_cs_uav(this: *mut c_void, slot: u32, _va: u64) {
            assert_eq!(slot, 6);
            (*this.cast::<FakeList>()).uav_calls.fetch_add(1, Ordering::SeqCst);
        }

        let mut vt = [0usize; 64];
        vt[35] = set_cs_consts as usize;
        vt[41] = set_cs_uav as usize;
        let fake = FakeList {
            vt: vt.as_ptr(),
            uav_calls: AtomicU32::new(0),
            const_calls: AtomicU32::new(0),
        };
        let raw = (&fake as *const FakeList) as *mut c_void;
        let pso = 0x7E57_C100usize;
        forget(pso);

        unsafe {
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&raw).unwrap();
            // Absent PSO skips both root calls (and takes zero-lock path when empty).
            set_unused_roots(list, pso, 0xABCD_0000);
            assert_eq!(fake.uav_calls.load(Ordering::SeqCst), 0);
            assert_eq!(fake.const_calls.load(Ordering::SeqCst), 0);
            assert!(matches!(whole_ready(pso), Ok(Whole::Plain)));

            // Registering in WHOLE_ONLY activates root params 6 & 7.
            insert_whole_only(pso);
            set_unused_roots(list, pso, 0xABCD_0000);
            assert_eq!(fake.uav_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fake.const_calls.load(Ordering::SeqCst), 1);

            // Forgetting deactivates them again.
            forget(pso);
            set_unused_roots(list, pso, 0xABCD_0000);
            assert_eq!(fake.uav_calls.load(Ordering::SeqCst), 1);
            assert_eq!(fake.const_calls.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn classify_pipeline_failure_distinguishes_pre_driver_cutoff_cancel_from_driver_refusal() {
        use std::time::Duration;
        assert_eq!(classify_pipeline_failure(S_OK, Duration::ZERO, true, true), None);
        assert_eq!(
            classify_pipeline_failure(crate::util::E_ABORT, Duration::ZERO, true, true),
            Some(PipelineFailureKind::CutoffCancelled)
        );
        assert_eq!(
            classify_pipeline_failure(crate::util::E_ABORT, Duration::ZERO, true, false),
            Some(PipelineFailureKind::CutoffCancelled)
        );
        assert_eq!(
            classify_pipeline_failure(crate::util::E_ABORT, Duration::ZERO, false, true),
            Some(PipelineFailureKind::CutoffCancelled)
        );
        // Real driver failure with non-zero driver time or non-cutoff E_ABORT stays DriverRefused.
        assert_eq!(
            classify_pipeline_failure(crate::util::E_ABORT, Duration::from_millis(5), true, false),
            Some(PipelineFailureKind::DriverRefused)
        );
        assert_eq!(
            classify_pipeline_failure(crate::util::E_ABORT, Duration::ZERO, false, false),
            Some(PipelineFailureKind::DriverRefused)
        );
        assert_eq!(
            classify_pipeline_failure(crate::util::E_OUTOFMEMORY, Duration::ZERO, true, false),
            Some(PipelineFailureKind::DriverRefused)
        );
        let snap = [0u64; 29];
        assert!(!format_counts_line_with_cancelled(&snap, 0).contains("cutoff_cancelled"));
        assert!(format_counts_line_with_cancelled(&snap, 3).ends_with("; cutoff_cancelled 3"));
    }
}
