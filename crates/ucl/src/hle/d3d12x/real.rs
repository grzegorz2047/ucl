//! Real D3D12.X backend: the title gets genuine D3D12 objects from the PC driver.
//!
//! Every object handed to the title is "adopted": its vtable pointer is replaced with
//! an extended copy:
//!
//! ```text
//! ext[-1]                 original vtable (for calling originals)
//! ext[0 .. public)        original PC methods (a few overridden, see below)
//! ext[public .. internal) guard thunks: runtime/DXGI calls → original internal virtual,
//!                         calls from the game image → logged as console-only method
//! ext[internal .. +64)    logging stubs (console-only methods past the end)
//! ```
//!
//! Overrides: QueryInterface (logs unknown IIDs), every Create* on the device (adopts
//! the new object, retries with the PC IID when the console one is unknown, captures
//! shaders, builds fallback pipeline states when console shaders are rejected),
//! CreateRenderTargetView / OMSetRenderTargets / ExecuteCommandLists (presentation).

#![allow(non_snake_case)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use serde::Serialize;
use windows::core::{Interface, PCSTR};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows_sys::core::GUID;

use super::layout::{self, Iface};
use super::sharded::Sharded;
use crate::gpu::recomp::pso::TwoPassDraw;
use crate::stubs;
use crate::util::{HRESULT, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, S_FALSE, S_OK};

const DLL: &str = "d3d12_xs.dll";
const EXTRA_SLOTS: usize = 64;
const MAX_SCAN: usize = 512;

/// Where `$method` is in the PC interface `$iface` and every later version of it, looked up once
/// (`slot_of` asks for an object's class, by name, under one lock: a title records thousands of
/// these calls a frame on many threads).
macro_rules! pc_slot {
    ($iface:literal, $method:literal) => {{
        static SLOT: OnceLock<usize> = OnceLock::new();
        *SLOT.get_or_init(|| layout::find($iface).and_then(|i| layout::slot(i, $method)).expect("method in layout"))
    }};
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    Device,
    CommandQueue,
    CommandAllocator,
    CommandList,
    /// the console's DMA (copy) list, ID3D12XboxDmaCommandList: a PC list with the console's
    /// shorter vtable (`console_remap`)
    DmaList,
    Fence,
    DescriptorHeap,
    Resource,
    Heap,
    PipelineState,
    RootSignature,
    QueryHeap,
    CommandSignature,
    PipelineLibrary,
    StateObject,
}

#[cfg(test)]
mod slot_cache_tests;

impl Kind {
    pub fn base(self) -> &'static str {
        match self {
            Kind::Device => "ID3D12Device",
            Kind::CommandQueue => "ID3D12CommandQueue",
            Kind::CommandAllocator => "ID3D12CommandAllocator",
            Kind::CommandList | Kind::DmaList => "ID3D12GraphicsCommandList",
            Kind::Fence => "ID3D12Fence",
            Kind::DescriptorHeap => "ID3D12DescriptorHeap",
            Kind::Resource => "ID3D12Resource",
            Kind::Heap => "ID3D12Heap",
            Kind::PipelineState => "ID3D12PipelineState",
            Kind::RootSignature => "ID3D12RootSignature",
            Kind::QueryHeap => "ID3D12QueryHeap",
            Kind::CommandSignature => "ID3D12CommandSignature",
            Kind::PipelineLibrary => "ID3D12PipelineLibrary",
            Kind::StateObject => "ID3D12StateObject",
        }
    }
}

// ---------------------------------------------------------------------------------------
// statistics for the report
// ---------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize)]
pub struct ClassStat {
    pub interface: String,
    pub public_methods: usize,
    pub internal_slots: usize,
}

#[derive(Debug, Default, Clone, Serialize, serde::Deserialize)]
pub struct D3d12Stats {
    pub backend: String,
    pub adapter: String,
    pub classes: Vec<ClassStat>,
    pub unknown_iids: Vec<String>,
    pub fallback_pipelines: u64,
    pub failed_pipelines: u64,
    pub fallback_root_signatures: u64,
    pub presents: u64,
    pub frame_boundaries: u64,
    /// Optional content evidence from the existing frame-dump readback; no new GPU readback.
    #[serde(default)]
    pub last_frame_dump: Option<super::present::FrameDumpSample>,
    /// unified memory region opened as a GPU heap (`gpu::uma`): size, bytes in use, buffer VA
    #[serde(default)]
    pub uma_mb: u64,
    #[serde(default)]
    pub uma_used_kb: u64,
    #[serde(default)]
    pub uma_gpu_va: String,
    #[serde(default)]
    pub uma_error: String,
    /// whether the GPU sees CPU writes to the coherent windows (`check_uma_import`)
    #[serde(default)]
    pub uma_import_check: String,
    /// graphics pipelines built from recompiled console shaders (UCL shader ABI root signature)
    #[serde(default)]
    pub translated_pipelines: u64,
    /// why console shaders could not be used (first messages)
    #[serde(default)]
    pub translation_errors: Vec<String>,
    /// pipelines built in the background behind a stand-in: built, failed, still building
    #[serde(default)]
    pub background_pipelines: (usize, usize, usize),
    /// Opt-in compute-pipeline pressure lifecycle totals.
    #[serde(default)]
    pub pipeline_pressure: super::pso_async::PipelinePressureStats,
    /// DXIL cache and compiler statistics.
    #[serde(default)]
    pub dxil_cache: crate::gpu::recomp::dxc::CacheStats,
    /// Native title `ExecuteCommandLists` chunks timed while `UCL_GPU_TIMING=1`. These are CPU
    /// durations inside the native call, not GPU execution or completion time.
    #[serde(default)]
    pub submissions: u64,
    #[serde(default)]
    pub slowest_submission_ms: f64,
    #[serde(default)]
    pub slowest_submission_lists: usize,
    #[serde(default)]
    pub submission_total_ns: u64,
    #[serde(default)]
    pub submission_mean_ms: f64,
    #[serde(default)]
    pub submission_p95_upper_ms: f64,
    #[serde(default)]
    pub submission_p99_upper_ms: f64,
    /// Counts in base-2 nanosecond buckets. Bucket zero includes zero and one nanosecond.
    #[serde(default)]
    pub submission_histogram_log2_ns: Vec<u64>,
    /// Opt-in title submissions correlated with an exact queue-generation fence receipt. These
    /// are completion observations, not GPU timestamp durations.
    #[serde(default)]
    pub gpu_completion_receipts_tracked: u64,
    #[serde(default)]
    pub gpu_completion_completed: u64,
    /// Receipts retired because their fence reported the D3D12 device-removed sentinel.
    #[serde(default)]
    pub gpu_completion_device_lost: u64,
    #[serde(default)]
    pub gpu_completion_pending: usize,
    /// Tracked receipts evicted because the bounded pending queue was full.
    #[serde(default)]
    pub gpu_completion_capacity_evictions: u64,
    /// Submitted chunks for which an exact queue marker could not be created.
    #[serde(default)]
    pub gpu_completion_receipt_failures: u64,
    /// Exact receipts discarded rather than blocking a submitter on report collection.
    #[serde(default)]
    pub gpu_completion_tracker_contentions: u64,
    /// Total command-list `Close()` failures across title, DMA, split, console, and kickoff lists.
    #[serde(default)]
    pub close_failures: u64,
    /// First observed command-list `Close()` failure detail (`site`, list ptr, type, HRESULT).
    #[serde(default)]
    pub first_close_failure: Option<String>,
    /// Deferred-resource resolution counts for `console_list::close()` copies and barriers.
    #[serde(default)]
    pub console_list_copies: super::console_list::ConsoleListCopyStats,
}

static ADAPTER: Mutex<String> = Mutex::new(String::new());
static ADAPTER_VENDOR: AtomicU32 = AtomicU32::new(0x1414);

/// The name of the adapter the process-wide device was made on (`adapter::Device::name`), or
/// empty before it exists.
pub(super) fn adapter_name() -> String {
    ADAPTER.lock().map(|a| a.clone()).unwrap_or_default()
}
static UNKNOWN_IIDS: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
static FALLBACK_PSO: AtomicU64 = AtomicU64::new(0);
static FAILED_PSO: AtomicU64 = AtomicU64::new(0);
static FALLBACK_RS: AtomicU64 = AtomicU64::new(0);
static TRANSLATED_PSO: AtomicU64 = AtomicU64::new(0);
/// console MS containers moved from the AS slot and translated (logged sparsely: a title
/// creates tens of thousands of these pipelines during boot)
static AS_SLOT_MS: AtomicU64 = AtomicU64::new(0);
static TRANSLATE_ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());

mod submission_timing;
use submission_timing::*;
pub(super) use submission_timing::{gpu_timing_on, note_gpu_completion_receipt, note_gpu_completion_receipt_failure};

mod abi_roots;
use abi_roots::*;
pub use abi_roots::{abi_root_signature, abi_rs_cached};
pub(crate) use abi_roots::canonical_preprime_samplers;

mod compute_pso;
use compute_pso::*;

mod uma_windows;
use uma_windows::*;
pub use uma_windows::{console_buffer, console_buffers, uma_gpu_va, uma_va_of, uma_window_vas};
pub(super) use uma_windows::{UniqueConsoleBuffer, console_buffer_room_at_va, forget_late_release_uma_buffer, set_uma_window, try_any_console_buffer_overlaps_va, try_any_other_console_buffer_overlaps_va, try_unique_console_buffer_at_va, uma_window_buffer_gpu, uma_window_raws, uma_window_va};
pub(crate) use uma_windows::uma_dxgi_bytes_for;
#[cfg(test)]
pub(super) use uma_windows::note_test_late_release_uma_buffer;
pub(crate) use uma_windows::console_buffer_ranges;

pub fn stats() -> D3d12Stats {
    let classes = CLASSES
        .read()
        .map(|g| {
            g.iter()
                .map(|c| ClassStat { interface: c.iface.name.to_string(), public_methods: c.public, internal_slots: c.scanned - c.public })
                .collect()
        })
        .unwrap_or_default();
    let (presents, boundaries) = super::present::counters();
    let submission_timing = SUBMISSION_TIMING.lock().map(|timing| *timing).unwrap_or_default();
    let (gpu_completion_receipts_tracked, gpu_completion_completed, gpu_completion_device_lost, gpu_completion_pending, gpu_completion_capacity_evictions) =
        GPU_COMPLETION_TIMING.lock().map(|mut timing| {
            if gpu_timing_on() {
                timing.retire_completed();
            }
            (timing.tracked, timing.completed, timing.device_lost, timing.pending.len(), timing.capacity_evictions)
        }).unwrap_or_default();
    D3d12Stats {
        backend: format!("{:?}", super::backend()).to_lowercase(),
        adapter: ADAPTER.lock().map(|a| a.clone()).unwrap_or_default(),
        classes,
        unknown_iids: UNKNOWN_IIDS.lock().map(|s| s.iter().cloned().collect()).unwrap_or_default(),
        fallback_pipelines: FALLBACK_PSO.load(Ordering::Relaxed),
        failed_pipelines: FAILED_PSO.load(Ordering::Relaxed),
        fallback_root_signatures: FALLBACK_RS.load(Ordering::Relaxed),
        presents,
        frame_boundaries: boundaries,
        last_frame_dump: super::present::last_frame_dump(),
        uma_mb: crate::gpu::uma::get().map(|u| (u.size() >> 20) as u64).unwrap_or(0),
        uma_used_kb: crate::gpu::uma::get().map(|u| (u.used() >> 10) as u64).unwrap_or(0),
        uma_gpu_va: match uma_gpu_va() {
            0 => String::new(),
            v => format!("{v:#x}"),
        },
        uma_error: UMA_ERROR.lock().map(|e| e.clone()).unwrap_or_default(),
        uma_import_check: UMA_IMPORT_CHECK.lock().map(|e| e.clone()).unwrap_or_default(),
        translated_pipelines: TRANSLATED_PSO.load(Ordering::Relaxed),
        translation_errors: TRANSLATE_ERRORS.lock().map(|e| e.clone()).unwrap_or_default(),
        background_pipelines: super::pso_async::counts(),
        pipeline_pressure: super::pso_async::pipeline_pressure_stats(),
        dxil_cache: crate::gpu::recomp::dxc::cache_stats(),
        submissions: submission_timing.submissions,
        slowest_submission_ms: submission_timing.slowest_ns as f64 / 1_000_000.0,
        slowest_submission_lists: submission_timing.slowest_lists,
        submission_total_ns: submission_timing.total_ns,
        submission_mean_ms: if submission_timing.submissions == 0 { 0.0 } else {
            submission_timing.total_ns as f64 / submission_timing.submissions as f64 / 1_000_000.0
        },
        submission_p95_upper_ms: submission_timing.percentile_upper_ns(95) as f64 / 1_000_000.0,
        submission_p99_upper_ms: submission_timing.percentile_upper_ns(99) as f64 / 1_000_000.0,
        submission_histogram_log2_ns: submission_timing.histogram.into(),
        gpu_completion_receipts_tracked,
        gpu_completion_completed,
        gpu_completion_device_lost,
        gpu_completion_pending,
        gpu_completion_capacity_evictions,
        gpu_completion_receipt_failures: GPU_COMPLETION_RECEIPT_FAILURES.load(Ordering::Relaxed),
        gpu_completion_tracker_contentions: GPU_COMPLETION_TRACKER_CONTENTIONS.load(Ordering::Relaxed),
        close_failures: super::list_x::close_failures(),
        first_close_failure: super::list_x::first_close_failure(),
        console_list_copies: super::console_list::copy_stats(),
    }
}

// ---------------------------------------------------------------------------------------
// device creation
// ---------------------------------------------------------------------------------------

static DEVICE: AtomicUsize = AtomicUsize::new(0);

pub fn device_raw() -> *mut c_void {
    DEVICE.load(Ordering::Acquire) as *mut c_void
}

/// The process's video memory on the device's adapter: (local, non-local) bytes in use, and
/// the local budget – what Windows lets the process have of the card now, with what the other
/// programs hold taken off. Past it Windows moves the process's memory off the card.
pub fn video_memory() -> Option<(u64, u64, u64)> {
    use windows::Win32::Graphics::Dxgi::*;
    let raw = device_raw();
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&raw) }?;
    unsafe {
        let luid = dev.GetAdapterLuid();
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(luid).ok()?;
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local).ok()?;
        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local).ok()?;
        Some((local.CurrentUsage, non_local.CurrentUsage, local.Budget))
    }
}

/// How far `used` is past `budget` (bytes; None: within it, or no budget known).
pub fn over_video_budget(used: u64, budget: u64) -> Option<u64> {
    (budget != 0 && used > budget).then(|| used - budget)
}

/// The device runs only 32-lane waves: wave64 compute, mesh and geometry programs need the
/// split form (`Options::split_wave64`). Unknown device: assume so.
fn wave32_only(device: *mut c_void) -> bool {
    if device.is_null() {
        return true;
    }
    unsafe {
        let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else { return true };
        crate::gpu::recomp::pso::wave32_only_for_device(dev)
    }
}

/// A wave64 VS / PS may run in 32-lane waves here (`pso::graphics_wave32`: the driver picks
/// the wave size of graphics shaders): the split flag for VS / PS translation. Unknown
/// device: assume so.
fn graphics_wave32(device: *mut c_void) -> bool {
    if device.is_null() {
        return true;
    }
    unsafe {
        let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else { return true };
        crate::gpu::recomp::pso::graphics_wave32_for_device(dev)
    }
}

/// The name of the adapter `device` is on, from DXGI. `adapter_name` is the process-wide device's
/// and empty before it exists, and a launch's preparation makes pipelines on a device of its own
/// before that.
fn device_adapter_name(device: *mut c_void) -> Option<String> {
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&device) }?;
    let luid = unsafe { dev.GetAdapterLuid() };
    static NAMES: Mutex<BTreeMap<(i32, u32), Option<String>>> = Mutex::new(BTreeMap::new());
    NAMES
        .lock()
        .unwrap()
        .entry((luid.HighPart, luid.LowPart))
        .or_insert_with(|| unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
            let desc = factory.EnumAdapterByLuid::<IDXGIAdapter>(luid).ok()?.GetDesc().ok()?;
            let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
            Some(String::from_utf16_lossy(&desc.Description[..end]))
        })
        .clone()
}

/// `pso::two_pass_draw` for a pipeline made on `device`.
fn two_pass_draw(device: *mut c_void) -> TwoPassDraw {
    let ps5 = crate::util::under_wine() && super::vram::adapter_is_ps5(&device_adapter_name(device).unwrap_or_else(adapter_name));
    crate::gpu::recomp::pso::two_pass_draw(ps5)
}

#[cfg(test)]
#[test]
fn the_adapter_of_a_device_is_known_without_the_titles_device() {
    let (Ok(dev), Ok(name)) = (crate::gpu::recomp::runner::device(), crate::gpu::recomp::runner::adapter()) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let got = device_adapter_name(dev.as_raw()).expect("the adapter of a live device");
    assert!(!got.is_empty() && (name.starts_with(&got) || name.starts_with("WARP")), "{got:?} of {name:?}");
    assert_eq!(device_adapter_name(std::ptr::null_mut()), None);
}

/// Create the process-wide D3D12 device (the adapter `d3d12_adapter` / `UCL_ADAPTER` chooses,
/// by default the high-performance GPU → WARP); once – later calls
/// return the existing device's adapter.
pub fn init() -> Result<String, String> {
    init_with_remap(false)
}

/// `init`; `allow_driver_remap`: the coherent windows may be remade as driver heaps
/// (`uma_driver`), only for the backend made before the title's code runs (`backend_before_guest`).
pub(super) fn init_with_remap(allow_driver_remap: bool) -> Result<String, String> {
    // one at a time: two threads that both found no device made one each and opened the memory
    // windows for it, and GPU work on the one device with window addresses of the other hung the
    // GPU (unit tests; a title comes in through `backend`, which asks once)
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    if !device_raw().is_null() {
        return Ok(ADAPTER.lock().map(|a| a.clone()).unwrap_or_default());
    }
    #[cfg(test)]
    OPENED.fetch_add(1, Ordering::Relaxed);
    unsafe {
        let cfg = crate::state::config();
        match crate::gpu::agility::state() {
            crate::gpu::agility::State::Loaded { version, dir, .. } => {
                crate::xlog_info!("D3D12: Agility SDK v{version} ({})", dir.display());
            }
            crate::gpu::agility::State::Unavailable(reason) => {
                crate::xlog_warn!("D3D12: Agility SDK unavailable ({reason}) – using inbox D3D12");
            }
            crate::gpu::agility::State::NotFound => {}
        }
        let debug = cfg.d3d12_debug || std::env::var_os("UCL_D3D12_DEBUG").is_some();
        if debug {
            match crate::gpu::agility::enable_debug_layer() {
                Ok(()) => {
                    crate::xlog_info!("D3D12: debug layer enabled");
                }
                Err(e) => {
                    crate::xlog_warn!("D3D12: debug layer requested but unavailable: {e}");
                }
            }
        }
        // `UCL_PIX_CAPTURE`: load WinPixGpuCapturer.dll before DXGI/D3D12 creation (default off)
        crate::gpu::pix_capture::load_before_device();
        // `UCL_DRED=1` (`create_device` does it too; this call only puts the log line before the device)
        crate::gpu::agility::enable_dred_once();
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| format!("DXGI: {e}"))?;
        let sel = crate::gpu::adapter::Selector::from_env_or(&cfg.d3d12_adapter);
        let mut list = Vec::new();
        if sel != crate::gpu::adapter::Selector::Warp {
            list = crate::gpu::adapter::candidates(&factory, &sel);
            if list.is_empty() {
                crate::xlog_warn!("D3D12: {} – using auto", crate::gpu::adapter::no_match(&factory, &sel));
                list = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
            }
        }
        let crate::gpu::adapter::Device { device, name, warp, level, vendor } =
            crate::gpu::adapter::create_device(&factory, &list)?;
        // `UCL_AFTERMATH=1`: before the device's first list or resource
        crate::gpu::aftermath::initialize_device(&device);
        super::deferred_queue::init_for_adapter(&name);
        let ps5 = !warp && crate::util::under_wine() && super::vram::adapter_is_ps5(&name);
        super::vram::init_deferred_textures(ps5);
        if !warp {
            super::gpu_awake::start(&device, vendor, &name);
            super::governor::start(&device, &name);
            if level != D3D_FEATURE_LEVEL_12_0 {
                crate::xlog_warn!("D3D12: no adapter gives feature level 12_0 – {name}");
            }
        }
        driver_cache::note_vendor(vendor);
        crate::gpu::dxil::kernel::note_target_vendor(vendor);
        ADAPTER_VENDOR.store(vendor, Ordering::Release);
        if debug {
            // the debug layer's messages into UCL's log (they otherwise go to a debugger only)
            if let Ok(q) = device.cast::<ID3D12InfoQueue1>() {
                let mut cookie = 0u32;
                let _ = q.RegisterMessageCallback(Some(debug_message), D3D12_MESSAGE_CALLBACK_FLAG_NONE, std::ptr::null_mut(), &mut cookie);
            }
        }
        // (before the memory windows, whose addresses it is for most of all)
        super::gpu_history::install(&device);
        open_uma(&device, allow_driver_remap);
        super::device_x::probe_dynamic_depth_bias(&device);
        probe_native_16bit_ops(&device);
        probe_stream_caps(&device);
        crate::shaders::pipeline_library::activate(&device)?;
        probe_logic_op(&device);
        super::agility_features::init_for_device(&device);
        // (`UCL_TRACE_DRIVER_EXCEPTIONS`, `UCL_DRIVER_REMOVAL_DUMP`: ahead of a vectored handler the driver added with the device)
        crate::eh::driver_exceptions::front();
        // (`UCL_NV_SHADER_HEAP`: a thread that finds the NVIDIA driver's shader code heaps now)
        crate::gpu::nv_shader_heap::start(vendor, warp);
        // Read-only startup log of the active NVIDIA DRS shader-heap quota (0x001ABC0F).
        crate::gpu::nv_drs::log_shader_heap_quota_once(vendor, warp);
        crate::hle::kernelx::lazy::init_sparse_cpu(ps5);
        let raw = device.into_raw(); // one reference kept for the process lifetime
        adopt(raw, Kind::Device);
        DEVICE.store(raw as usize, Ordering::Release);
        abi_roots::preprime_abi_roots(raw);
        // a thread looks for the removal too: a title whose threads all wait (for pipelines
        // being built, for a fence) submits and presents nothing, and the report of the faulting
        // address would never be written. It also times the calls into the driver; a thread of
        // its own takes a stop asked for from outside, from here on (`watch`).
        super::gpu_watchdog::start();
        *ADAPTER.lock().unwrap() = name.clone();
        Ok(name)
    }
}

/// A debug layer message: errors and warnings into the log – the first 8 of each message id
/// (3 000 in all). One cap for all of them (200) was used up in seconds by two per-frame state
/// errors of a retail game, long before the message that came with its device removal.
unsafe extern "system" fn debug_message(_category: D3D12_MESSAGE_CATEGORY, severity: D3D12_MESSAGE_SEVERITY, id: D3D12_MESSAGE_ID, text: windows::core::PCSTR, _context: *mut c_void) {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static PER_ID: Mutex<Option<HashMap<i32, u32>>> = Mutex::new(None);
    if severity.0 > D3D12_MESSAGE_SEVERITY_WARNING.0 {
        return;
    }
    {
        let mut g = PER_ID.lock().unwrap();
        let n = g.get_or_insert_with(HashMap::new).entry(id.0).or_insert(0);
        *n += 1;
        if *n > 8 {
            return;
        }
    }
    if N.fetch_add(1, Ordering::Relaxed) >= 3000 {
        return;
    }
    let t = if text.is_null() { String::new() } else { String::from_utf8_lossy(text.as_bytes()).into_owned() };
    crate::xlog_warn!("D3D12 debug layer ({}, id {}): {t}", if severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 { "error" } else { "warning" }, id.0);
    if id.0 == 858 {
        static BT858: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let k = BT858.fetch_add(1, Ordering::Relaxed) + 1;
        if k <= 4 {
            let bt = std::backtrace::Backtrace::force_capture();
            crate::xlog_warn!("D3D12 debug layer id 858 backtrace #{k} (tid {:?}):\n{bt}", std::thread::current().id());
        }
    }
}

type QiFn = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
type RefFn = unsafe extern "system" fn(*mut c_void) -> u32;

pub unsafe fn create_device(riid: *const c_void, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return S_FALSE;
    }
    let dev = device_raw();
    if dev.is_null() {
        return E_INVALIDARG;
    }
    // (settled here: the driver is loaded, and the title has no list yet)
    let _ = super::view_parts::global();
    if !riid.is_null() {
        let qi: QiFn = std::mem::transmute(*vt(dev));
        let hr = qi(dev, riid as *const GUID, ppv);
        if hr >= 0 {
            crate::xlog_info!("D3D12.X: device {:p} for the title", *ppv);
            if std::env::var_os("UCL_WATCH_DEVICE").is_some() {
                crate::eh::watch_writes(*ppv as usize);
            }
            return hr;
        }
    }
    let add: RefFn = std::mem::transmute(*vt(dev).add(1));
    add(dev);
    *ppv = dev;
    S_OK
}

// ---------------------------------------------------------------------------------------
// vtable adoption
// ---------------------------------------------------------------------------------------

struct Class {
    orig: usize,
    /// True when `orig` resides inside a loaded PE image (`module_of(orig) != 0`), so matching by
    /// `(orig, kind)` address alone is immutable and ABA-safe. Non-module (per-instance/heap)
    /// vtables must match by slot contents so freed/reused or mutated addresses are never aliased.
    orig_in_module: bool,
    /// Loaded module base (`HMODULE`) of `*orig` (slot 0), or `0` if slot 0 is outside loaded modules.
    slot0_module: usize,
    /// Contiguous `[base, end)` PE image span for `slot0_module`, or `None` to fall back to `module_of`.
    slot0_span: Option<(usize, usize)>,
    /// True when the original scan walked all `0..scanned` slots inside `slot0_module` and stopped at
    /// a non-`slot0_module` boundary word at `orig[scanned]` (below `public + MAX_SCAN`).
    scan_at_boundary: bool,
    /// Immutable static snapshot of the `scanned` original vtable entries (`&[]` for synthetic
    /// test-only classes inserted outside `class_for`, which never participate in content dedup).
    orig_slots: &'static [usize],
    kind: Kind,
    ext: usize,
    iface: &'static Iface,
    public: usize,
    scanned: usize,
}

#[cfg(test)]
impl Class {
    fn synthetic(orig: usize, kind: Kind, ext: usize, iface: &'static Iface) -> Self {
        Self {
            orig,
            orig_in_module: false,
            slot0_module: 0,
            slot0_span: None,
            scan_at_boundary: false,
            orig_slots: &[],
            kind,
            ext,
            iface,
            public: iface.methods.len(),
            scanned: iface.methods.len(),
        }
    }
}

const EXT_INITIAL_CAP: usize = 256;
const EXT_TOMBSTONE: usize = usize::MAX;

#[inline]
fn hash_vtable(v: usize) -> usize {
    let mut x = v as u64;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as usize
}

struct ExtBucketTable {
    mask: usize,
    slots: Box<[AtomicUsize]>,
}

impl ExtBucketTable {
    fn new(cap: usize) -> *mut Self {
        debug_assert!(cap.is_power_of_two() && cap >= EXT_INITIAL_CAP);
        let slots = (0..cap).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>().into_boxed_slice();
        Box::into_raw(Box::new(Self { mask: cap - 1, slots }))
    }

    #[inline]
    fn cap(&self) -> usize {
        self.mask + 1
    }
}

struct OwnedBucketTable(*mut ExtBucketTable);
// SAFETY: `OwnedBucketTable` owns the allocation exclusively for deallocation on `ExtTable::drop`,
// while concurrent lock-free readers only read immutable `mask` and `AtomicUsize` slots.
unsafe impl Send for OwnedBucketTable {}

struct ExtState {
    set: Option<HashSet<usize>>,
    current: *mut ExtBucketTable,
    live: usize,
    tombstones: usize,
    retired: Vec<OwnedBucketTable>,
}

// SAFETY: `ExtState` is only accessed while holding `ExtTable::write_lock`.
unsafe impl Send for ExtState {}

/// Lock-free dynamic open-addressed hash set of extended vtable pointers.
///
/// `contains` is unconditionally lock-free (O(1) atomic probe) at any cardinality, with no
/// fixed-size fast cap and no global mutex fallback. Writers serialize under `write_lock`,
/// mutating slots in place (`EXT_TOMBSTONE` preserves concurrent probe chains on removal, and
/// tombstone slots are reused on insert) and publishing a freshly rehashed power-of-two table
/// via `AtomicPtr::store(..., Ordering::Release)` whenever `live + tombstones` would exceed
/// 50% load. Retired tables remain live until `Drop` so lock-free readers never observe freed
/// memory.
struct ExtTable {
    write_lock: Mutex<ExtState>,
    table: AtomicPtr<ExtBucketTable>,
    has_max: AtomicBool,
}

impl Drop for ExtTable {
    fn drop(&mut self) {
        let state = self.write_lock.get_mut().unwrap_or_else(|e| e.into_inner());
        if !state.current.is_null() {
            // SAFETY: `&mut self` guarantees no concurrent readers exist.
            unsafe { drop(Box::from_raw(state.current)) };
            state.current = std::ptr::null_mut();
        }
        for old in state.retired.drain(..) {
            // SAFETY: `&mut self` guarantees no concurrent readers exist.
            unsafe { drop(Box::from_raw(old.0)) };
        }
    }
}

impl ExtTable {
    const fn new() -> Self {
        Self {
            write_lock: Mutex::new(ExtState {
                set: None,
                current: std::ptr::null_mut(),
                live: 0,
                tombstones: 0,
                retired: Vec::new(),
            }),
            table: AtomicPtr::new(std::ptr::null_mut()),
            has_max: AtomicBool::new(false),
        }
    }

    fn rehash_locked(&self, state: &mut ExtState) {
        let table_items = state
            .set
            .as_ref()
            .map_or(0, |s| s.len() - usize::from(s.contains(&EXT_TOMBSTONE)));
        let new_cap = table_items
            .saturating_mul(3)
            .next_power_of_two()
            .max(EXT_INITIAL_CAP);
        let new_ptr = ExtBucketTable::new(new_cap);
        // SAFETY: `new_ptr` was just allocated exclusively and has not been published yet.
        let new_buf = unsafe { &*new_ptr };
        let mask = new_buf.mask;
        let mut inserted = 0usize;
        if let Some(set) = state.set.as_ref() {
            for &v in set {
                if v == 0 || v == EXT_TOMBSTONE {
                    continue;
                }
                let mut idx = hash_vtable(v) & mask;
                while new_buf.slots[idx].load(Ordering::Relaxed) != 0 {
                    idx = (idx + 1) & mask;
                }
                new_buf.slots[idx].store(v, Ordering::Relaxed);
                inserted += 1;
            }
        }
        self.table.store(new_ptr, Ordering::Release);
        if !state.current.is_null() {
            state.retired.push(OwnedBucketTable(state.current));
        }
        state.current = new_ptr;
        state.live = inserted;
        state.tombstones = 0;
    }

    fn insert(&self, v: usize) {
        if v == 0 {
            return;
        }
        let mut state = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let set = state.set.get_or_insert_with(HashSet::new);
        if !set.insert(v) {
            return;
        }
        if v == EXT_TOMBSTONE {
            self.has_max.store(true, Ordering::Release);
            return;
        }
        if state.current.is_null() {
            self.rehash_locked(&mut state);
            return;
        }
        // SAFETY: `state.current` is non-null and owned by `state` under `write_lock`.
        let buf = unsafe { &*state.current };
        let mask = buf.mask;
        let mut idx = hash_vtable(v) & mask;
        let mut first_tombstone = None;
        loop {
            let cur = buf.slots[idx].load(Ordering::Relaxed);
            if cur == v {
                return;
            }
            if cur == EXT_TOMBSTONE && first_tombstone.is_none() {
                first_tombstone = Some(idx);
            }
            if cur == 0 {
                break;
            }
            idx = (idx + 1) & mask;
        }
        if let Some(tomb) = first_tombstone {
            buf.slots[tomb].store(v, Ordering::Release);
            state.live += 1;
            state.tombstones -= 1;
        } else if (state.live + state.tombstones + 1) * 2 <= buf.cap() {
            buf.slots[idx].store(v, Ordering::Release);
            state.live += 1;
        } else {
            self.rehash_locked(&mut state);
        }
    }

    #[cfg(test)]
    fn remove(&self, v: usize) {
        if v == 0 {
            return;
        }
        let mut state = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(set) = state.set.as_mut() else { return };
        if !set.remove(&v) {
            return;
        }
        if v == EXT_TOMBSTONE {
            self.has_max.store(false, Ordering::Release);
            return;
        }
        if state.current.is_null() {
            return;
        }
        // SAFETY: `state.current` is non-null and owned by `state` under `write_lock`.
        let buf = unsafe { &*state.current };
        let mask = buf.mask;
        let mut idx = hash_vtable(v) & mask;
        loop {
            let cur = buf.slots[idx].load(Ordering::Relaxed);
            if cur == v {
                buf.slots[idx].store(EXT_TOMBSTONE, Ordering::Release);
                state.live -= 1;
                state.tombstones += 1;
                return;
            }
            if cur == 0 {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn contains(&self, v: usize) -> bool {
        if v == 0 {
            return false;
        }
        if v == EXT_TOMBSTONE {
            return self.has_max.load(Ordering::Acquire);
        }
        let ptr = self.table.load(Ordering::Acquire);
        if ptr.is_null() {
            return false;
        }
        // SAFETY: Any non-null pointer published to `self.table` stays alive (in `current` or
        // `retired`) for the entire lifetime of `&self`, and at least half of its slots are `0`
        // so the probe loop always terminates.
        let buf = unsafe { &*ptr };
        let mask = buf.mask;
        let slots = &buf.slots;
        let mut idx = hash_vtable(v) & mask;
        loop {
            let cur = slots[idx].load(Ordering::Acquire);
            if cur == v {
                return true;
            }
            if cur == 0 {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.write_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set
            .as_ref()
            .map_or(0, HashSet::len)
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        let ptr = self.table.load(Ordering::Acquire);
        if ptr.is_null() {
            0
        } else {
            // SAFETY: Published table remains alive for `&self`.
            unsafe { (*ptr).cap() }
        }
    }
}

static CLASSES: RwLock<Vec<Class>> = RwLock::new(Vec::new());
static CLASS_BUILD_LOCK: Mutex<()> = Mutex::new(());
static EXTS: ExtTable = ExtTable::new();

#[cfg(test)]
pub(super) struct TestCommandListClass {
    ext: usize,
    in_exts: bool,
}

#[cfg(test)]
impl Drop for TestCommandListClass {
    fn drop(&mut self) {
        CLASSES.write().unwrap_or_else(|e| e.into_inner()).retain(|c| c.ext != self.ext);
        if self.in_exts {
            EXTS.remove(self.ext);
        }
        CL_VTABLE_CACHE.retain(|_, entry| {
            for slot in &mut entry.slots {
                if slot.is_some_and(|s| s.ext == self.ext) {
                    *slot = None;
                }
            }
            entry.slots.iter().any(Option::is_some)
        });
    }
}

struct ResolvedClass {
    ext: usize,
    orig_slots: &'static [usize],
    static_addr: bool,
}

#[derive(Clone, Copy)]
struct ClVtableSlot {
    orig: usize,
    ext: usize,
    orig_slots: &'static [usize],
    static_addr: bool,
}

struct ClVtableEntry {
    kind: Kind,
    slots: [Option<ClVtableSlot>; 2],
}

impl Default for ClVtableEntry {
    fn default() -> Self {
        Self { kind: Kind::CommandList, slots: [None, None] }
    }
}

enum CachedClVtable {
    Hit(usize),
    Miss(Option<Kind>),
}

/// Per-list open/closed vtable cache so Agility 1.621 heap-allocated command-list vtable swaps
/// on `Close`/`Reset` resolve in a shard lock + slice check without `QueryInterface` or
/// `VirtualQuery`. Evicted on `cl_release` (before native `Release`) and `readopt`.
static CL_VTABLE_CACHE: Sharded<ClVtableEntry> = Sharded::new();

/// Sharded probe locks serializing `cl_release` AddRef/Release refcount checks so concurrent
/// releases of the last 2 refs still run `forget_command_list` (including `CL_VTABLE_CACHE`
/// eviction) strictly before native `Release` frees the object or its heap vtable.
static CL_RELEASE_PROBE_LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

#[inline]
fn is_list_vtable_kind(kind: Kind) -> bool {
    matches!(kind, Kind::CommandList | Kind::DmaList)
}

#[inline]
unsafe fn vtable_slots_match_cached(orig: usize, orig_slots: &[usize]) -> bool {
    let word = std::mem::size_of::<usize>();
    let ptr = orig as *const usize;
    if orig & (word - 1) == 0 {
        std::slice::from_raw_parts(ptr, orig_slots.len()) == orig_slots
    } else {
        orig_slots
            .iter()
            .enumerate()
            .all(|(i, &expected)| std::ptr::read_unaligned(ptr.add(i)) == expected)
    }
}

unsafe fn try_cached_cl_vtable(list: usize, cur: usize, prev_ext: usize) -> CachedClVtable {
    if cur == 0 {
        return CachedClVtable::Miss(None);
    }
    let mut out = CachedClVtable::Miss(None);
    CL_VTABLE_CACHE.modify_if_present(list, |entry| {
        let mut kind_hint = None;
        for idx in 0..entry.slots.len() {
            if let Some(slot) = entry.slots[idx] {
                if prev_ext != 0 && slot.ext == prev_ext {
                    kind_hint = Some(entry.kind);
                }
                if slot.orig == cur {
                    if slot.static_addr || vtable_slots_match_cached(cur, slot.orig_slots) {
                        if idx == 1 {
                            entry.slots.swap(0, 1);
                        }
                        out = CachedClVtable::Hit(slot.ext);
                        return false;
                    }
                    // Heap vtable mutated in-place at the same address: drop stale slot so
                    // `adopt_inner` re-resolves by content.
                    entry.slots[idx] = None;
                    out = CachedClVtable::Miss(Some(entry.kind));
                    return false;
                }
            }
        }
        out = CachedClVtable::Miss(kind_hint);
        false
    });
    out
}

fn record_cl_vtable(list: usize, kind: Kind, orig: usize, resolved: ResolvedClass) {
    if !is_list_vtable_kind(kind) || orig == 0 || (!resolved.static_addr && resolved.orig_slots.is_empty()) {
        return;
    }
    let new_slot = ClVtableSlot {
        orig,
        ext: resolved.ext,
        orig_slots: resolved.orig_slots,
        static_addr: resolved.static_addr,
    };
    CL_VTABLE_CACHE.with(list, |entry| {
        entry.kind = kind;
        if let Some(idx) = entry.slots.iter().position(|s| s.is_some_and(|s| s.orig == orig)) {
            entry.slots[idx] = Some(new_slot);
            if idx == 1 {
                entry.slots.swap(0, 1);
            }
        } else {
            entry.slots[1] = entry.slots[0];
            entry.slots[0] = Some(new_slot);
        }
    });
}

pub(super) fn evict_cl_vtable_cache(list: usize) {
    if list != 0 {
        CL_VTABLE_CACHE.remove(list);
    }
}

/// Register the synthetic adopted command-list vtable used by unit tests that call helpers whose
/// method slots are normally populated by `adopt`.
#[cfg(test)]
pub(super) fn test_command_list_class(orig: usize, ext: usize) -> TestCommandListClass {
    let iface = layout::find("ID3D12GraphicsCommandList").expect("command-list layout");
    CLASSES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .push(Class::synthetic(orig, Kind::CommandList, ext, iface));
    TestCommandListClass { ext, in_exts: false }
}

/// Register a synthetic adopted command-list vtable in both `CLASSES` and `EXTS` so tests can
/// verify `native_fn` / `is_adopted` skip wrapper slots on extended vtables.
#[cfg(test)]
pub(super) fn test_adopted_command_list_class(orig: usize, ext: usize) -> TestCommandListClass {
    let iface = layout::find("ID3D12GraphicsCommandList").expect("command-list layout");
    CLASSES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .push(Class::synthetic(orig, Kind::CommandList, ext, iface));
    EXTS.insert(ext);
    TestCommandListClass { ext, in_exts: true }
}

#[cfg(test)]
pub(super) struct TestDeviceClass {
    ext: usize,
}

#[cfg(test)]
impl Drop for TestDeviceClass {
    fn drop(&mut self) {
        CLASSES.write().unwrap_or_else(|e| e.into_inner()).retain(|c| c.ext != self.ext);
        EXTS.remove(self.ext);
    }
}

/// Register a synthetic adopted `ID3D12Device` vtable in both `CLASSES` and `EXTS` for unit tests
/// that invoke device hooks relying on `slot_of` and `is_adopted`.
#[cfg(test)]
pub(super) fn test_device_class(orig: usize, ext: usize) -> TestDeviceClass {
    let iface = layout::find("ID3D12Device").expect("device layout");
    CLASSES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .push(Class::synthetic(orig, Kind::Device, ext, iface));
    EXTS.insert(ext);
    TestDeviceClass { ext }
}

unsafe fn vt(obj: *mut c_void) -> *const usize {
    *(obj as *const *const usize)
}

/// Original function of `slot` for an adopted object.
pub unsafe fn orig_fn(this: *mut c_void, slot: usize) -> usize {
    let ext = vt(this);
    let orig = *ext.sub(1) as *const usize;
    *orig.add(slot)
}

/// `slot_of(this, method)`, looked up once for this call site. COM interface versions append
/// methods, so one method keeps its slot throughout the interface family served by a hook.
macro_rules! slot {
    ($this:expr, $method:literal) => {{
        static SLOT: AtomicUsize = AtomicUsize::new(0);
        cached_slot(&SLOT, $this, $method)
    }};
}

unsafe fn cached_slot(cache: &AtomicUsize, this: *mut c_void, method: &str) -> usize {
    match cache.load(Ordering::Relaxed) {
        0 => {
            let slot = slot_of(this, method);
            cache.store(slot, Ordering::Relaxed);
            slot
        }
        slot => slot,
    }
}

unsafe fn native_queue_fn(queue: *mut c_void, slot: usize) -> usize {
    native_fn(queue, slot)
}

/// Native COM vtable entry for `slot`, whether `obj` is an adopted (hooked) object or raw PC COM.
pub(super) unsafe fn native_fn(obj: *mut c_void, slot: usize) -> usize {
    let table = vt(obj);
    if is_ext(table as usize) { orig_fn(obj, slot) } else { *table.add(slot) }
}

/// Direct native PC `ExecuteCommandLists` without acquiring `queue_submit`. Used exclusively by
/// `deferred_queue` while draining a held queue whose caller-side turns are serialized by
/// `QueueBacklog::flushing`.
pub(super) unsafe fn raw_native_queue_execute_unlocked(queue: &ID3D12CommandQueue, lists: &[*mut c_void]) {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    let f: F = std::mem::transmute(native_queue_fn(raw, 10));
    super::submit_stalls::timed(super::submit_stalls::Kind::Held, || f(raw, lists.len() as u32, lists.as_ptr()));
}

/// Direct native PC `Signal` without acquiring `queue_submit` (for `deferred_queue` flushing).
pub(super) unsafe fn raw_native_queue_signal_unlocked(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
) -> windows::core::Result<()> {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT;
    let f: F = std::mem::transmute(native_queue_fn(raw, 14));
    windows::core::HRESULT(f(raw, fence.as_raw(), value)).ok()
}

/// Direct native PC `Wait` without acquiring `queue_submit` (for `deferred_queue` flushing).
pub(super) unsafe fn raw_native_queue_wait_unlocked(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
) -> windows::core::Result<()> {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT;
    let f: F = std::mem::transmute(native_queue_fn(raw, 15));
    windows::core::HRESULT(f(raw, fence.as_raw(), value)).ok()
}

/// Submit UCL's own list through the PC queue slot, never through the title-facing wrapper.
/// The queue lease makes this one ordered operation, and is re-entrant when a title submit is
/// already publishing its effects.
pub(crate) unsafe fn native_queue_execute(queue: &ID3D12CommandQueue, list: &ID3D12CommandList) {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    let f = native_queue_fn(raw, 10);
    super::queue_submit::with(raw as usize, || {
        super::deferred_queue::submit_execute(queue, list, || {
            let f: F = std::mem::transmute(f);
            let list = list.as_raw();
            super::submit_stalls::timed(super::submit_stalls::Kind::Other, || f(raw, 1, &list));
        });
    });
}

/// Signal through the PC queue slot. Console queue layouts remap public slots 14+, so an
/// internal COM call on an adopted queue is not a reliable way to reach native Signal.
pub(crate) unsafe fn native_queue_signal(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT;
    let f = native_queue_fn(raw, 14);
    super::queue_submit::with(raw as usize, || {
        super::deferred_queue::submit_signal(queue, fence, value, || {
            let f: F = std::mem::transmute(f);
            windows::core::HRESULT(f(raw, fence.as_raw(), value)).ok()
        })
    })
}

/// Non-blocking `native_queue_signal`: returns `None` immediately when another thread holds
/// `queue`'s submit lease, otherwise acquires the lease and signals the fence.
pub(crate) unsafe fn try_native_queue_signal(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
) -> Option<windows::core::Result<()>> {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT;
    let f = native_queue_fn(raw, 14);
    super::queue_submit::try_with(raw as usize, || {
        super::deferred_queue::submit_signal(queue, fence, value, || {
            let f: F = std::mem::transmute(f);
            windows::core::HRESULT(f(raw, fence.as_raw(), value)).ok()
        })
    })
}

/// Wait through the PC queue slot, bypassing the title's shifted queue layout.
pub(crate) unsafe fn native_queue_wait(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    let raw = queue.as_raw();
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT;
    let f = native_queue_fn(raw, 15);
    super::queue_submit::with(raw as usize, || {
        super::deferred_queue::submit_wait(queue, fence, value, || {
            let f: F = std::mem::transmute(f);
            windows::core::HRESULT(f(raw, fence.as_raw(), value)).ok()
        })
    })
}

/// `send`, which is UpdateTileMappings on `queue`, one of UCL's own. Intel's driver (UHD Graphics,
/// 31.0.101.4255) now and then loses a mapping when the GPU runs those of two queues at the same
/// time: the tile reads zeros and drops writes for good. There each waits on the GPU for the one
/// before it on the device, whatever queue that was sent on. Other drivers get the call alone.
pub(crate) unsafe fn send_tile_mapping(queue: &ID3D12CommandQueue, send: impl Fn()) {
    /// device → (fence, its value after the last mapping)
    static LAST: Mutex<BTreeMap<usize, (ID3D12Fence, u64)>> = Mutex::new(BTreeMap::new());
    let Some(dev) = intel_device_of(queue) else { return send() };
    super::queue_submit::with(queue.as_raw() as usize, || {
        // Ensure UCL's own tile-mapping queue is never mid-flush before invoking UpdateTileMappings.
        let _ = super::deferred_queue::wait_queue_unheld(queue.as_raw() as usize, std::time::Duration::from_secs(5));
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let key = dev.as_raw() as usize; // (the fence keeps the device, so its address is not used again)
        if !last.contains_key(&key) {
            let Ok(fence) = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) else { return send() };
            last.insert(key, (fence, 0));
        }
        let (fence, value) = last.get_mut(&key).unwrap();
        if *value != 0 {
            let _ = native_queue_wait(queue, fence, *value);
        }
        send();
        if native_queue_signal(queue, fence, *value + 1).is_ok() {
            *value += 1;
        }
    })
}

/// `queue`'s device, if it is an Intel GPU's.
unsafe fn intel_device_of(queue: &ID3D12CommandQueue) -> Option<ID3D12Device> {
    static INTEL: Mutex<BTreeMap<(i32, u32), bool>> = Mutex::new(BTreeMap::new());
    let mut dev: Option<ID3D12Device> = None;
    let dev = queue.GetDevice(&mut dev).ok().and(dev)?;
    let luid = dev.GetAdapterLuid();
    let intel = *INTEL.lock().unwrap().entry((luid.HighPart, luid.LowPart)).or_insert_with(|| {
        let desc = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter>(luid)).and_then(|a| a.GetDesc());
        desc.is_ok_and(|d| d.VendorId == 0x8086)
    });
    intel.then_some(dev)
}

pub(crate) unsafe fn native_fence_completed(fence: &ID3D12Fence) -> u64 {
    let raw = fence.as_raw();
    let slot = std::mem::offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / std::mem::size_of::<usize>();
    type F = unsafe extern "system" fn(*mut c_void) -> u64;
    let f: F = std::mem::transmute(if is_ext(vt(raw) as usize) { orig_fn(raw, slot) } else { *vt(raw).add(slot) });
    f(raw)
}

#[cfg(test)]
pub(super) fn register_test_queue_vtable(ext: usize, add: bool) {
    if add {
        EXTS.insert(ext);
    } else {
        EXTS.remove(ext);
    }
}

pub(super) fn module_of(addr: usize) -> usize {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    };
    let mut h = std::ptr::null_mut();
    unsafe {
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, addr as *const u16, &mut h);
    }
    h as usize
}

/// Contiguous `[base, base + SizeOfImage)` range of a loaded PE64 module (`HMODULE`), or `None`
/// when `base` is null, overflows, or its PE64 headers cannot be validated.
unsafe fn module_span(base: usize) -> Option<(usize, usize)> {
    if base == 0 || !crate::gpu::shader::readable(base, 0x40) {
        return None;
    }
    if std::ptr::read_unaligned(base as *const u16) != 0x5A4D {
        return None;
    }
    let lfanew = std::ptr::read_unaligned((base + 0x3C) as *const u32) as usize;
    if !(0x40..0x10000).contains(&lfanew) {
        return None;
    }
    let nt = base.checked_add(lfanew)?;
    if !crate::gpu::shader::readable(nt, 0x54) {
        return None;
    }
    if std::ptr::read_unaligned(nt as *const u32) != 0x0000_4550
        || std::ptr::read_unaligned((nt + 0x18) as *const u16) != 0x020B
    {
        return None;
    }
    let size = std::ptr::read_unaligned((nt + 0x50) as *const u32) as usize;
    if !(0x1000..=0x8000_0000).contains(&size) {
        return None;
    }
    let end = base.checked_add(size)?;
    Some((base, end))
}

#[inline]
fn in_slot0_module(addr: usize, slot0_module: usize, slot0_span: Option<(usize, usize)>) -> bool {
    if slot0_module == 0 {
        return false;
    }
    let raw = super::gpu_history::runtimes_own(addr);
    if let Some((base, end)) = slot0_span {
        raw >= base && raw < end
    } else {
        module_of(raw) == slot0_module
    }
}

/// Return true if canonical class `c` matches incoming native vtable `orig` for `(kind, iface)`.
unsafe fn class_matches_orig(c: &Class, orig: usize, kind: Kind, iface: &'static Iface) -> bool {
    if c.kind != kind {
        return false;
    }
    if c.orig_in_module && c.orig == orig {
        return true;
    }
    if !std::ptr::eq(c.iface, iface) || c.orig_slots.is_empty() {
        return false;
    }
    let word = std::mem::size_of::<usize>();
    let Some(bytes) = c.orig_slots.len().checked_mul(word) else {
        return false;
    };
    if !crate::gpu::shader::readable(orig, bytes) {
        return false;
    }
    let ot = orig as *const usize;
    for (i, &expected) in c.orig_slots.iter().enumerate() {
        if std::ptr::read_unaligned(ot.add(i)) != expected {
            return false;
        }
    }
    if c.scan_at_boundary {
        if let Some(boundary_addr) = orig.checked_add(bytes) {
            if crate::gpu::shader::readable(boundary_addr, word)
                && in_slot0_module(
                    std::ptr::read_unaligned(boundary_addr as *const usize),
                    c.slot0_module,
                    c.slot0_span,
                )
            {
                return false;
            }
        }
    }
    true
}

/// Whether `obj` is an object UCL adopted (its vtable is one of UCL's).
pub(super) unsafe fn is_adopted(obj: *mut c_void) -> bool {
    !obj.is_null() && crate::gpu::shader::readable(obj as usize, 8) && is_ext(*(obj as *const usize))
}

/// Whether `obj` is an object UCL adopted (its vtable is one of UCL's), skipping the
/// `VirtualQuery` readability probe for callers that already hold a live COM interface pointer.
///
/// # Safety
/// When non-null, `obj` must point to at least 8 readable bytes.
#[inline]
pub(super) unsafe fn is_adopted_known_readable(obj: *mut c_void) -> bool {
    !obj.is_null() && is_ext(*(obj as *const usize))
}

/// A struct-returning method's first two arguments: true when `a` is the object (the C++ way:
/// this, return buffer, …), false when `b` is (the C way: return buffer, this, …). A return
/// buffer on the stack can hold a stale copy of an object's vtable pointer and look adopted
/// itself: a retail game's call of GetResourceAllocationInfo the C way then had its result
/// written over the device's vtable pointer (the next call read slot 25 of "vtable" 0x1000). So
/// when both look adopted, the one on this thread's stack – or the one that is not the device –
/// is the buffer.
pub(super) unsafe fn this_first(a: *mut c_void, b: *mut c_void) -> bool {
    match (is_adopted(a), is_adopted(b)) {
        (true, false) => true,
        (false, true) => false,
        (true, true) => {
            let (mut lo, mut hi) = (0usize, 0usize);
            windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi);
            let on_stack = |p: *mut c_void| (lo..hi).contains(&(p as usize));
            let dev = device_raw();
            if on_stack(a) != on_stack(b) {
                on_stack(b)
            } else if a == dev || b == dev {
                a == dev
            } else {
                true
            }
        }
        (false, false) => false,
    }
}

#[inline]
fn is_ext(v: usize) -> bool {
    EXTS.contains(v)
}

#[cfg(test)]
pub(super) fn register_test_ext_vtable(ext: usize) {
    EXTS.insert(ext);
}

#[cfg(test)]
pub(super) fn unregister_test_ext_vtable(ext: usize) {
    EXTS.remove(ext);
}

#[cfg(test)]
pub(super) unsafe fn dev_create_descriptor_heap_x_for_test(
    this: *mut c_void,
    desc: *const [u32; 4],
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    dev_create_descriptor_heap_x(this, desc, riid, ppv)
}

fn kind_of(ext: usize) -> Option<Kind> {
    CLASSES.read().unwrap_or_else(|e| e.into_inner()).iter().find(|c| c.ext == ext).map(|c| c.kind)
}

/// If a native D3D12 method (such as `Close` or `Reset` on Agility SDK 1.620+, or copy-list
/// `Reset`) replaced `this`'s vtable pointer with another native runtime table, adopt the
/// new table under the same `Kind` so UCL's hooks stay installed while forwarding to the
/// runtime's current state table.
pub(super) unsafe fn preserve_vtable(this: *mut c_void, prev_ext: usize) {
    let cur = *(this as *const usize);
    if cur == prev_ext || is_ext(cur) {
        return;
    }
    let kind = match try_cached_cl_vtable(this as usize, cur, prev_ext) {
        CachedClVtable::Hit(ext) => {
            *(this as *mut usize) = ext;
            return;
        }
        CachedClVtable::Miss(hint) => hint.or_else(|| kind_of(prev_ext)),
    };
    if let Some(kind) = kind {
        adopt_inner(this, kind, true);
    } else {
        *(this as *mut usize) = prev_ext;
    }
}

/// An adopted object gets the extended vtable of another kind (a DMA list: created as a PC
/// list, it needs the console's DMA layout).
pub(super) unsafe fn readopt(obj: *mut c_void, kind: Kind) {
    if obj.is_null() {
        return;
    }
    evict_cl_vtable_cache(obj as usize);
    if !is_ext(vt(obj) as usize) {
        return adopt(obj, kind);
    }
    let orig = *vt(obj).sub(1);
    let resolved = class_for_info(obj, orig, kind);
    *(obj as *mut usize) = resolved.ext;
    if resolved.static_addr {
        record_cl_vtable(obj as usize, kind, orig, resolved);
    }
}

/// Give a genuine D3D12 object the extended vtable for `kind`.
pub unsafe fn adopt(obj: *mut c_void, kind: Kind) {
    adopt_inner(obj, kind, false);
}

unsafe fn adopt_inner(obj: *mut c_void, kind: Kind, from_preserve: bool) {
    if obj.is_null() {
        return;
    }
    let v = vt(obj) as usize;
    if is_ext(v) {
        return;
    }
    if dred_on() {
        name_for_report(obj, kind);
    }
    if !from_preserve {
        if is_list_vtable_kind(kind) {
            evict_cl_vtable_cache(obj as usize);
        }
        if kind == Kind::CommandList {
            super::indirect_guard::forget_list(obj as usize);
        }
    }
    if kind == Kind::Resource {
        // Evict any residual barrier-group layout/desc metadata (and any stale `late_release` UMA
        // buffer range / tracked live-L0 entry) from a prior resource lifetime at this address
        // before the newly adopted pointer becomes visible to the title.
        super::barrier_groups::forget(obj as usize);
        super::depth_uav::forget(obj as usize);
        super::vram::forget_committed_texture(obj as usize);
        super::vram::untrack_live_l0_resource(obj as usize);
        forget_late_release_uma_buffer(obj as usize);
        if !PLACING_UMA_BUFFER.with(|c| c.get()) {
            note_adopted_pc_buffer(obj);
        }
    }
    let resolved = class_for_info(obj, v, kind);
    *(obj as *mut usize) = resolved.ext;
    record_cl_vtable(obj as usize, kind, v, resolved);
}

/// `UCL_DRED` is set (`init` turns the report on with it).
fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("UCL_DRED").is_some())
}

/// With `UCL_DRED`: a resource, heap or pipeline the PC device made gets a name that says what
/// it is, for what a device removal reports about an address (`log_device_removed` lists the
/// allocations at the faulting address and those freed there lately by name). Later, more
/// telling names replace it (a memory window's buffer, a title's buffer placed over tiles).
unsafe fn name_for_report(obj: *mut c_void, kind: Kind) {
    if super::gpu_history::number(obj as usize).is_some() {
        return; // (it has one with its number there)
    }
    let name = match kind {
        Kind::Resource => {
            let Some(r) = ID3D12Resource::from_raw_borrowed(&obj) else { return };
            resource_text(&r.GetDesc())
        }
        Kind::Heap => {
            let Some(h) = ID3D12Heap::from_raw_borrowed(&obj) else { return };
            heap_text(&h.GetDesc())
        }
        Kind::PipelineState => "pipeline state".to_string(),
        _ => return,
    };
    if let Some(o) = ID3D12Object::from_raw_borrowed(&obj) {
        let _ = o.SetName(&windows::core::HSTRING::from(name));
    }
}

/// What a resource is, in a few words for a report.
pub(super) fn resource_text(d: &D3D12_RESOURCE_DESC) -> String {
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        format!("buffer {:#x} B flags {:#x}", d.Width, d.Flags.0)
    } else {
        format!("texture dim {} {}x{}x{} mips {} format {} samples {} flags {:#x}", d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.SampleDesc.Count, d.Flags.0)
    }
}

pub(super) fn heap_text(d: &D3D12_HEAP_DESC) -> String {
    format!("heap {:#x} B type {} flags {:#x}", d.SizeInBytes, d.Properties.Type.0, d.Flags.0)
}

/// `Release` of the COM interface pointer `p`, called through the vtable `p` itself has.
unsafe fn release_through_its_own_vtable(p: *mut c_void) -> u32 {
    let vt = *(p as *const *const usize);
    let release: RefFn = std::mem::transmute(*vt.add(2));
    release(p)
}

/// The most derived PC interface that `obj`, not adopted, implements.
pub(super) unsafe fn interface_of(obj: *mut c_void, kind: Kind) -> &'static Iface {
    let chain = layout::chain(kind.base());
    let qi: QiFn = std::mem::transmute(*vt(obj));
    for i in &chain {
        let iid = layout::parse_guid(i.iid);
        let mut out = std::ptr::null_mut();
        if qi(obj, &iid, &mut out) >= 0 && !out.is_null() {
            // (through the result's own vtable: under the debug layer QueryInterface gives
            // another object than `obj`, and `obj`'s Release on it read a null pointer in
            // D3D12Core 1.5 s into a retail title's start)
            release_through_its_own_vtable(out);
            return i;
        }
    }
    chain.last().expect("layout chain")
}

unsafe fn class_for_info(obj: *mut c_void, orig: usize, kind: Kind) -> ResolvedClass {
    // Fast path for static PE-backed vtables: exact `(orig, kind)` match without COM calls.
    {
        let classes = CLASSES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = classes.iter().find(|c| c.kind == kind && c.orig_in_module && c.orig == orig) {
            return ResolvedClass { ext: c.ext, orig_slots: c.orig_slots, static_addr: true };
        }
    }
    // Content-dedup path: resolve `iface` once so `this`-inspecting `QueryInterface` objects
    // sharing identical slot addresses can never alias different derived interfaces.
    let iface = interface_of(obj, kind);
    {
        let classes = CLASSES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = classes.iter().find(|c| class_matches_orig(c, orig, kind, iface)) {
            return ResolvedClass {
                ext: c.ext,
                orig_slots: c.orig_slots,
                static_addr: c.orig_in_module && c.orig == orig,
            };
        }
    }
    let ot = orig as *const usize;
    let public = iface.methods.len();
    let word = std::mem::size_of::<usize>();
    let raw0 = super::gpu_history::runtimes_own(std::ptr::read_unaligned(ot));
    let m0 = module_of(raw0);
    let slot0_span = module_span(m0).filter(|&(base, end)| raw0 >= base && raw0 < end);
    let mut raw_scanned = 0;
    if m0 != 0 {
        while raw_scanned < public + MAX_SCAN {
            let Some(slot_addr) = orig.checked_add(raw_scanned * word) else {
                break;
            };
            if !crate::gpu::shader::readable(slot_addr, word) {
                break;
            }
            if !in_slot0_module(std::ptr::read_unaligned(slot_addr as *const usize), m0, slot0_span) {
                break;
            }
            raw_scanned += 1;
        }
    }
    let scanned = raw_scanned.max(public);
    let scan_at_boundary = m0 != 0 && raw_scanned == scanned && scanned < public + MAX_SCAN;
    let orig_slots_vec: Vec<usize> = (0..scanned).map(|i| std::ptr::read_unaligned(ot.add(i))).collect();

    let _build = CLASS_BUILD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    {
        let classes = CLASSES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = classes.iter().find(|c| {
            c.kind == kind
                && std::ptr::eq(c.iface, iface)
                && c.scanned == scanned
                && c.orig_slots == orig_slots_vec.as_slice()
        }) {
            return ResolvedClass {
                ext: c.ext,
                orig_slots: c.orig_slots,
                static_addr: c.orig_in_module && c.orig == orig,
            };
        }
    }

    let orig_in_module = module_of(orig) != 0;
    // Persist an immutable snapshot `[orig[0..scanned], 0]` once per unique canonical class.
    // Non-module (per-instance/heap) vtables store this snapshot in `ext[-1]` rather than the first
    // instance's ephemeral heap buffer so `orig_fn` stays safe even after that instance is freed or
    // mutated; the trailing `0` sentinel terminates `readopt` scanning cleanly at `scanned`.
    let mut snap = Vec::with_capacity(scanned + 1);
    snap.extend_from_slice(&orig_slots_vec);
    snap.push(0);
    let orig_snapshot: &'static [usize] = Box::leak(snap.into_boxed_slice());
    let orig_slots: &'static [usize] = &orig_snapshot[..scanned];
    let orig_table_ptr = if orig_in_module { orig } else { orig_snapshot.as_ptr() as usize };

    let max_console = console_slots(kind)
        .iter()
        .map(|e| e.0 + 1)
        .chain(console_remap(kind).iter().map(|e| e.0 + 1))
        .max()
        .unwrap_or(0);
    let total = (scanned + EXTRA_SLOTS).max(max_console);
    let mut v: Vec<usize> = Vec::with_capacity(total + 1);
    v.push(orig_table_ptr);
    v.extend_from_slice(orig_slots);
    let hook = if kind == Kind::CommandQueue { super::present::on_queue_console_method as usize } else { 0 };
    for i in public..scanned {
        let info = stubs::guard_info(DLL, &format!("{}::#{i} (not on PC)", iface.name), 0);
        info.hook.store(hook, Ordering::Release);
        v[1 + i] = super::guard::make_guard(v[1 + i], info);
    }
    for i in scanned..total {
        let (addr, info) = stubs::make_stub_info(DLL, &format!("{}::#{i} (not on PC)", iface.name), 0);
        info.hook.store(hook, Ordering::Release);
        v.push(addr);
    }
    for (method, f) in overrides(kind) {
        if let Some(s) = layout::slot(iface, method) {
            if s < public {
                v[1 + s] = f;
            }
        }
    }
    // the console's layout of the same PC methods (title calls only; the runtime keeps PC's)
    let pc = v.clone();
    for (x, p) in console_remap(kind) {
        if x < public {
            v[1 + x] = super::guard::make_split(pc[1 + p], pc[1 + x]);
        } else if x < scanned {
            v[1 + x] = super::guard::make_split(pc[1 + p], orig_slots[x]);
        } else if x < total {
            v[1 + x] = pc[1 + p];
        }
    }
    // slots where the console's method differs from the PC one at the same index
    for (slot, f) in console_slots(kind) {
        if slot < public {
            v[1 + slot] = super::guard::make_split(f, v[1 + slot]);
        } else if slot < scanned {
            // an internal method of the runtime there (e.g. queue #30 = PresentX): the title
            // gets the console method, the runtime keeps its own
            v[1 + slot] = super::guard::make_split(f, orig_slots[slot]);
        } else if slot < total {
            v[1 + slot] = f;
        }
    }
    // the other console extensions (device, command list): a title call is logged and answered
    // S_OK, not run as the PC method at that index
    if let Some(first) = console_extensions(kind) {
        let own: HashSet<usize> = console_slots(kind).iter().map(|e| e.0).chain(console_remap(kind).iter().map(|e| e.0)).collect();
        for i in (first..public).filter(|i| !own.contains(i)) {
            let (stub, _) = stubs::make_stub_info(DLL, &format!("{}::#{i} (console extension)", iface.name), 0);
            v[1 + i] = super::guard::make_split(stub, v[1 + i]);
        }
    }
    // methods the newer console layout keeps at other slots: picked at each call
    if kind == Kind::CommandList {
        let older_handlers = console_slots(kind);
        for (newer, older) in NEWER_LIST_SLOTS {
            let Some(&(_, f)) = older_handlers.iter().find(|e| e.0 == older) else { continue };
            if newer >= total {
                continue;
            }
            let pc = if newer < scanned { orig_slots[newer] } else { v[1 + newer] };
            v[1 + newer] = super::guard::make_layout_split(super::guard::LayoutTargets { older: v[1 + newer], newer: f, pc, newer_layout: &QUEUE_SHIFTED });
        }
    }
    if kind == Kind::Resource {
        title_width::install(iface, &mut v);
    }
    // UCL_D3D12_TRACE: every public method called from console code is logged
    if std::env::var_os("UCL_D3D12_TRACE").is_some() {
        for i in 0..public {
            let name = format!("{}::{} (#{i})", iface.name, iface.methods.get(i).copied().unwrap_or("?"));
            v[1 + i] = super::guard::make_tracer(v[1 + i], name);
        }
    }
    // UCL_TWO_PASS_BATCH=2: a title call on a list with deferred two-pass draws records them
    // first, unless it is one that cannot change what they draw (`bind::before_list_call`)
    if kind == Kind::CommandList && super::bind::two_pass_defer() {
        for (i, e) in v.iter_mut().enumerate().skip(1) {
            let slot = i - 1;
            if !super::bind::keeps_two_pass_batch_layout_invariant(slot) {
                *e = super::guard::make_before(*e, slot as u64, super::bind::before_list_call);
            }
        }
    }
    let leaked: &'static [usize] = Box::leak(v.into_boxed_slice());
    let ext = leaked.as_ptr() as usize + 8;
    EXTS.insert(ext);
    CLASSES.write().unwrap_or_else(|e| e.into_inner()).push(Class {
        orig,
        orig_in_module,
        slot0_module: m0,
        slot0_span,
        scan_at_boundary,
        orig_slots,
        kind,
        ext,
        iface,
        public,
        scanned,
    });
    drop(_build);
    crate::xlog_info!(
        "D3D12.X: {} – {public} PC methods, {} internal slots under the guard, +{EXTRA_SLOTS} stubs ({kind:?}, PC vtable {})",
        iface.name,
        scanned - public,
        crate::modules::describe_address(orig)
    );
    ResolvedClass { ext, orig_slots, static_addr: orig_in_module }
}

/// (console slot, PC slot) of PC methods that sit elsewhere in the console's vtable.
/// ID3D12GraphicsCommandList (from game B's RHI call sites, matching UCL's own evidence
/// – FSR4 calls ClearUnorderedAccessViewUint at #53): 0–27 and 56–59 as on PC; the query
/// methods come right after ExecuteBundle (28–31 = PC 52–55: BeginQuery, EndQuery,
/// ResolveQueryData, SetPredication), so SetDescriptorHeaps … DiscardResource move up by 4
/// (32–55 = PC 28–51); ID3D12GraphicsCommandList1 is at 104–109 (PC 60–65), the shading-rate
/// methods at 124 / 125 (PC 77 / 78). The console-only methods in between: `list_x`.
fn console_remap(kind: Kind) -> Vec<(usize, usize)> {
    match kind {
        Kind::CommandList => (28..=31).map(|x| (x, x + 24)).chain((32..=55).map(|x| (x, x - 4))).chain((104..=109).map(|x| (x, x - 44))).chain([(124, 77), (125, 78)]).collect(),
        // the DMA list: Close / Reset, then the copy methods (game C calls #12 with
        // CopyTextureRegion's arguments): 11–14 = PC 15–18 (CopyBufferRegion, CopyTextureRegion,
        // CopyResource, CopyTiles); what follows is not known yet (`console_extensions`)
        Kind::DmaList => (11..=14).map(|x| (x, x + 4)).collect(),
        _ => Vec::new(),
    }
}

/// The PC method a title call through console command list slot `slot` (the older layout) runs,
/// by name (`console_remap`); the console's own methods by slot.
pub(super) fn list_slot_name(slot: usize) -> String {
    let pc = console_remap(Kind::CommandList).into_iter().find(|e| e.0 == slot).map(|e| e.1).or((slot < 60).then_some(slot));
    let iface = layout::chain(Kind::CommandList.base()).first().copied();
    match (pc, iface) {
        (Some(p), Some(i)) if p < i.methods.len() => i.methods[p].to_string(),
        _ => format!("console list method #{slot}"),
    }
}

/// console D3D12_DESCRIPTOR_HEAP_TYPE also used for CBV / SRV / UAV heaps
const XBOX_EXTRA_CBV_SRV_UAV: u32 = 4;

/// Map a console `D3D12_DESCRIPTOR_HEAP_TYPE` to its PC equivalent.
#[inline]
fn pc_heap_type(ty: u32) -> u32 {
    if ty == XBOX_EXTRA_CBV_SRV_UAV {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV.0 as u32
    } else {
        ty
    }
}

/// Where a class's console extensions start: the device's from #44 (`device_x`), the command
/// list's from #60 (`list_x`).
fn console_extensions(kind: Kind) -> Option<usize> {
    match kind {
        Kind::Device => Some(44),
        Kind::CommandList => Some(60),
        Kind::DmaList => Some(15),
        _ => None,
    }
}

/// Console vtable slots that differ from the PC layout (found on console code calling them):
/// * device #62: `CreateComputePipelineState` with two extra arguments (XboxBvhBuilder.dll
///   passes a D3D12_COMPUTE_PIPELINE_STATE_DESC, NULL, NULL, riid, ppv); PC #62 = CreateStateObject.
/// * device #76: `CreateCommittedResource` (heap properties, flags, desc, state, clear value,
///   riid, ppv) as on PC #27 (PC #76 = CreateCommittedResource3); the console resource desc
///   carries more after the 52 PC bytes (amd_fidelityfx_upscaler_xbox.dll writes 3 at +52).
/// * descriptor heap #8 GetDesc: a console heap's description as the title made it.
/// * descriptor heap #9 / #10: the heap start handles come back in rax on the console.
/// * resource #11 GetGPUVirtualAddress: console buffers live in unified memory; their console
///   address (= CPU address, low 32 bits = offset in `mem`) is what console code gets.
/// * device #14 / #15 / #17 / #18 / #19 / #22 / #23 / #24 (CreateDescriptorHeap,
///   GetDescriptorHandleIncrementSize, CreateConstantBufferView, CreateShaderResourceView,
///   CreateUnorderedAccessView, CreateSampler, CopyDescriptors, CopyDescriptorsSimple):
///   CBV/SRV/UAV and sampler heaps of console code get 32 / 16-byte slots in unified memory
///   (`console_heap`). #14–#19 seen from console code with the PC layout; #17 and #22–#24
///   assumed to follow it (each checks its arguments and otherwise goes to the PC method).
/// * device #12 `CreateCommandList`: console list types; with console lists on, console code
///   gets a console-shaped list (D3D12.X inline code writes into it), UCL's own code a PC one.
/// * the device's own methods (`device_x`, `frame`), the command list's (`list_x`), queue #30
///   PresentX (`present`).
fn console_slots(kind: Kind) -> Vec<(usize, usize)> {
    use super::device_x as x;
    match kind {
        Kind::Device => {
            vec![
                (0, dev_qi_x as usize),
                (8, x::create_command_queue_x as usize),
                (25, x::get_resource_allocation_info_x as usize),
                (26, x::get_custom_heap_properties_x as usize),
                (29, dev_create_placed_resource_x as usize),
                // CreateCommittedResource at its PC index too (game C): console code uses the
                // buffer's GPU address as a CPU pointer – it goes into unified memory
                (27, dev_create_committed_resource_x as usize),
                (9, x::create_command_allocator_x as usize),
                (10, x::create_graphics_pso_pc as usize),
                (12, x::create_command_list_pc as usize),
                (14, dev_create_descriptor_heap_x as usize),
                (15, dev_increment_size_x as usize),
                (17, dev_create_cbv_x as usize),
                (18, dev_create_srv_x as usize),
                (21, dev_create_dsv_x as usize),
                (19, dev_create_uav_checked_x as usize),
                (22, dev_create_sampler_x as usize),
                (23, dev_copy_descriptors_x as usize),
                (24, dev_copy_descriptors_simple_x as usize),
                (38, x::get_copyable_footprints_x as usize),
                (41, x::create_command_signature_x as usize),
                (44, x::create_placed_resource_x as usize),
                (48, x::create_command_queue_x as usize),
                (52, x::set_debug_flags_x as usize),
                (55, x::create_derived_pso_x as usize),
                (56, x::serialize_pso_x as usize),
                (57, x::deserialize_pso_x as usize),
                (60, x::create_graphics_pso_x as usize),
                (61, x::create_sampler_x as usize),
                (62, dev_create_compute_pso_x as usize),
                (66, x::serialize_pso_x as usize),
                (67, x::deserialize_pso_x as usize),
                (70, dev_create_srv_at_x as usize),
                (71, dev_create_uav_at_x as usize),
                (73, x::create_command_list_x as usize),
                (74, x::register_page_pool_x as usize),
                (75, x::unregister_page_pool_x as usize),
                (76, dev_create_committed_resource_x as usize),
                // frame pacing (SetFrameIntervalX, ScheduleFrameEventX, WaitFrameEventX,
                // GetFrameStatisticsX)
                (78, super::frame::set_frame_interval_x as usize),
                (79, super::frame::schedule_frame_event_x as usize),
                (80, super::frame::wait_frame_event_x as usize),
                (81, super::frame::frame_statistics_x as usize),
                (86, x::create_pipeline_state_x as usize),
                (108, x::get_resource_allocation_info2_x as usize),
                (127, dev_create_committed_resource_layout_x as usize),
                (133, x::create_placed_resource_layout_x as usize),
            ]
        }
        Kind::DescriptorHeap => vec![(8, heap_get_desc_x as usize), (9, heap_cpu_start_x as usize), (10, heap_gpu_start_x as usize)],
        Kind::Resource => vec![(11, res_gpu_va_x as usize)],
        Kind::Fence => vec![(12, super::fence_x::completed_value_address as usize)],
        // the title's calls from #14 on: Signal / Wait / … / SignalX / PresentX at the slots of
        // its runtime's layout (`queue_dispatch`)
        Kind::CommandQueue => QUEUE_SLOTS.iter().enumerate().map(|(k, &f)| (QUEUE_FIRST + k, f as usize)).collect(),
        Kind::DmaList => {
            use super::list_x as l;
            vec![(9, l::dma_close_x as usize), (10, l::reset_x as usize), (11, l::copy_buffer_region_x as usize), (12, l::copy_texture_region_x as usize), (13, l::copy_resource_x as usize)]
        }
        Kind::CommandList => {
            use super::bind as b;
            use super::list_x as l;
            vec![
                // compute root arguments of console code: kept for translated dispatches
                (12, b::draw_instanced as usize),
                (15, l::copy_buffer_region_x as usize),
                (16, l::copy_texture_region_x as usize),
                (17, l::copy_resource_x as usize),
                (19, l::resolve_subresource_x as usize),
                (51, l::clear_depth_stencil_x as usize),
                (53, l::clear_uav_uint_x as usize),
                (54, l::clear_uav_float_x as usize),
                (106, l::set_depth_bounds_x as usize),
                (108, l::resolve_subresource_region_x as usize),
                (13, b::draw_indexed_instanced as usize),
                (14, b::dispatch as usize),
                (48, l::ia_set_vertex_buffers_x as usize),
                // state a PC Reset clears, kept for KickoffX
                (20, l::ia_set_topology_x as usize),
                (21, l::rs_set_viewports_x as usize),
                (22, l::rs_set_scissors_x as usize),
                (23, l::om_set_blend_factor_x as usize),
                (24, l::om_set_stencil_ref_x as usize),
                (32, l::set_descriptor_heaps_x as usize),
                (59, b::execute_indirect as usize),
                (83, l::copy_texture_region_flags_x as usize),
                (34, b::set_graphics_root_signature as usize),
                (36, b::set_graphics_root_table as usize),
                (38, b::set_graphics_root_constant as usize),
                (40, b::set_graphics_root_constants as usize),
                (42, b::set_graphics_root_cbv as usize),
                (44, b::set_graphics_root_srv as usize),
                (46, b::set_graphics_root_uav as usize),
                (26, l::resource_barrier_x as usize),
                (27, l::execute_bundle as usize),
                (25, b::set_pipeline_state as usize),
                (33, b::set_compute_root_signature as usize),
                (35, b::set_compute_root_table as usize),
                (37, b::set_compute_root_constant as usize),
                (39, b::set_compute_root_constants as usize),
                (41, b::set_compute_root_descriptor as usize),
                (43, b::set_compute_root_descriptor as usize),
                (45, b::set_compute_root_uav as usize),
                (10, l::reset_x as usize),
                (28, l::begin_query_x as usize),
                (29, l::end_query_x as usize),
                (30, l::resolve_query_data_x as usize),
                (47, l::ia_set_index_buffer_x as usize),
                (60, l::copy_memory_x as usize),
                (61, l::fill32_x as usize),
                (62, l::fill64_x as usize),
                (63, l::fill128_x as usize),
                (67, l::flush_pipeline_x as usize),
                (68, l::set_depth_bounds_x as usize),
                (69, l::write32_bottom_x as usize),
                (70, l::write64_bottom_x as usize),
                (71, l::wait32_x as usize),
                (72, l::wait64_x as usize),
                (78, l::dispatch_x as usize),
                (81, l::draw_indexed_x as usize),
                (84, l::copy_resource_flags_x as usize),
                (85, l::set_predication_buffer_x as usize),
                (88, l::write32_top_x as usize),
                (89, l::write64_top_x as usize),
                (90, l::write32_bottom_of_shader_x as usize),
                (93, l::kickoff_x as usize),
                (94, l::set_depth_bias_x as usize),
                (127, b::dispatch_mesh as usize),
                // the newer layout's (called before anything tells the layouts apart)
                (131, l::flush_cache_range_x as usize),
                (132, l::flush_cache_range_x as usize),
                // console quad sample mask (#142) & compute/BVH builder extensions (`XboxBvhBuilder.dll`)
                (142, l::set_quad_sample_mask_x as usize),
                (146, l::uav_barrier_x as usize),
                (148, b::allocate_upload_memory as usize),
            ]
        }
        _ => vec![],
    }
}

mod descriptor_heaps;
use descriptor_heaps::*;

mod views;
use views::*;
pub(super) use views::{aligned_cbv_ring_stats_for, dev_create_sampler_x, stage_aligned_cbv, trace_buffer_uav_clear};
pub(super) use views::view_at::{
    HARD_PRESSURE_SWEEP_BATCH_LIMIT as VIEW_AT_HARD_SWEEP_BATCH,
    PinFlags as ViewAtPinFlags, active as view_at_release_active,
    apply_named_deltas as view_at_apply_named_deltas,
    apply_srv_effects as view_at_apply_srv_effects,
    apply_srv_effects_and_lease as view_at_apply_srv_effects_and_lease,
    live_bytes_for as view_at_live_bytes_for, note_materialized as note_view_at_materialized,
    note_pages_bytes as note_view_at_pages_bytes,
    sweep_under_pressure_bounded as sweep_view_at_under_pressure_bounded,
    tracks_resource as view_at_tracks_srvs,
};
#[cfg(test)]
pub(super) use views::view_at::{
    TestViewAtGuard, sweep_at_with as view_at_sweep_at_with,
    test_entry_named_descs as view_at_test_entry_named_descs,
    test_entry_snapshot as view_at_test_entry_snapshot,
    test_insert_synthetic as view_at_test_insert_synthetic,
    test_remove_synthetic as view_at_test_remove_synthetic,
};
pub use views::view_at::{
    sampler_enabled as view_at_sampler_enabled, status_line as view_at_status_line,
    sweep_now as sweep_view_at_now,
};

mod placement;
use placement::*;
pub use placement::buffer_delta;
pub(super) use placement::place_at_title_address;
#[cfg(test)]
pub(super) use placement::{insert_uma_buffer, set_test_buffer_delta, set_test_console_buffer};

mod resource_calls;
mod title_width;
use resource_calls::*;
pub(super) use resource_calls::{CommittedOwner, claim_committed_default, committed_default_bytes_for, committed_default_bytes_of, committed_default_entries_pair, committed_default_stats_for, committed_non_default_stats_for, exclude_committed_non_default, live_pc_buffer_room, live_pc_buffer_room_in_mirror, live_pc_buffer_room_in_uma, note_mirror_va_range, note_title_address, resource_ending, title_address};
#[cfg(test)]
pub(super) use resource_calls::{ForceCommittedTrackingGuard, TestPcBufferVaGuard, depth_twin_bytes_for, note_committed_default_for_test, note_committed_non_default_for_test, other_committed_default_bytes_for, pc_buffer_va_count_for_test, pc_buffer_va_in_mirror_count_for_test, pc_buffer_va_in_uma_count_for_test, pc_buffer_va_mirror_range_count_for_test, pc_buffer_va_test_replace_and_forget_stale, set_test_res_release_after_pending_gate, set_test_res_release_before_pending_gate, take_committed_default_for_test, take_committed_non_default_for_test, test_res_release_concurrent_last_leaves_scratch_pending, test_res_release_non_last_removes, test_res_release_stale_ticket};

#[cfg(test)]
pub(super) fn placing_uma_buffer_for_test<R>(f: impl FnOnce() -> R) -> R {
    placing_uma_buffer(f)
}

/// A stand-in that is no driver object (`standin`) was released for good.
pub(super) fn standin_released(pso: usize) {
    forget_pso(pso);
    // (lists in flight may bind the real one: `late_release` lets it go, as `pso_release` does)
    super::late_release::hold_pipeline(super::pso_async::released(pso));
}

/// Serializes the AddRef/probe/non-final-Release step of `pso_release` per PSO address, so two
/// concurrent releases of the last two references to the same PSO cannot both observe
/// `last == false` and clean up after the native object has already been freed (and its address
/// reused). One lock of 64 chosen by the address (`sharded::part`): every draw and dispatch drops
/// a clone of its pipeline, and one lock for all of them would have the recording threads wait
/// for each other. Released BEFORE `forget_pso` so recursive `pso_release` calls (e.g.
/// `dispatch_chain::forget` dropping tail PSOs) cannot deadlock.
static PSO_RELEASE_LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

/// A stand-in pipeline released for good takes its background-built real pipeline with it.
unsafe extern "system" fn pso_release(this: *mut c_void) -> u32 {
    let add: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 1));
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 2));
    let pso = this as usize;
    // Probe whether this is the last reference under its `PSO_RELEASE_LOCKS` lock while our temporary
    // AddRef keeps the native object alive. When `last == true`, no other reference exists, so we
    // drop the lock before running `forget_pso` (avoiding re-entrancy deadlock on split-chain tail
    // PSOs) and drop our temporary AddRef only after all UCL side tables (including
    // `LIVE_NATIVE_PSOS` and `PENDING`) are cleared.
    let generation = if super::pso_manifest::enabled() {
        super::pso_manifest::ready_compute_generation(pso)
    } else {
        None
    };
    let (last, n) = {
        let _guard = PSO_RELEASE_LOCKS[super::sharded::part(pso, PSO_RELEASE_LOCKS.len())].lock().unwrap_or_else(|e| e.into_inner());
        add(this);
        if f(this) == 1 {
            (true, 0)
        } else {
            (false, f(this))
        }
    };
    if last {
        // Block concurrent `ID3D12PipelineLibrary1::Load*` calls across side-table teardown and
        // the final COM `Release`: while our temporary AddRef keeps refcount == 1, a concurrent
        // library load could otherwise resurrect `this` (`1 -> 2`) and have our `forget_pso`
        // wipe the live caller's metadata.
        let lib_gate = crate::shaders::pipeline_library::block_loads();
        if lib_gate.is_some() {
            add(this);
            if f(this) != 1 {
                // A concurrent library load resurrected `this` (`1 -> 2`) before `lib_gate` was
                // acquired. Release our temporary AddRef through `pso_release` (re-acquiring
                // `PSO_RELEASE_LOCKS`) so if the other holder already dropped its ref in between,
                // teardown still runs cleanly.
                drop(lib_gate);
                return pso_release(this);
            }
        }
        if let Some(generation) = generation {
            super::pso_manifest::forget_ready_compute(pso, generation);
        }
        let deferred = forget_pso_deferred(pso);
        let async_real = super::pso_async::released(pso);
        let rc = f(this);
        drop(lib_gate);
        drop(deferred);
        // (lists in flight may bind the real one: `late_release` lets it go)
        super::late_release::hold_pipeline(async_real);
        return rc;
    }
    if n == 0 {
        static FALLBACK_RELEASES: AtomicU64 = AtomicU64::new(0);
        let count = FALLBACK_RELEASES.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 4 || count.is_power_of_two() {
            crate::xlog_warn!("D3D12.X: pso_release fallback after final Release (#{count}, pso {pso:#x})");
        }
        if let Some(generation) = generation {
            super::pso_manifest::forget_ready_compute(pso, generation);
        }
        forget_pso(pso);
        super::late_release::hold_pipeline(super::pso_async::released(pso));
    }
    n
}

mod pso_registry;
use pso_registry::*;
pub use pso_registry::{
    LivePsoKindStats, LivePsoStats, NativePsoKind, has_rect_list_gs, is_console_compute, is_direct_mesh,
    is_translated_compute, is_translated_graphics, live_native_pso_stats, pso_dispatch_remap, pso_layout,
    pso_root_signature, pso_shaders, pso_threads, pso_user_sgprs, skip_named_cs,
};
pub(super) use pso_registry::{forget_live_pso, is_direct_mesh_exact, pso_dispatch_remap_exact, pso_root_signature_exact, pso_threads_exact, pso_user_sgprs_exact};
#[cfg(test)]
pub(crate) use pso_registry::register_threads_for_test;
#[cfg(test)]
pub(super) use pso_registry::{forget_pso_for_test, live_pso_entry_for_test, note_live_pso_for_test, register_compute_metadata_for_test, register_console_compute_for_test, register_direct_mesh_for_test, register_rect_list_gs_for_test, register_translated_compute_for_test, register_translated_graphics_for_test};

#[cfg(test)]
pub(super) unsafe fn adopt_pipeline_for_test(raw: *mut c_void) {
    adopt(raw, Kind::PipelineState);
}

/// resource #11 GetGPUVirtualAddress for console code
unsafe extern "system" fn res_gpu_va_x(this: *mut c_void) -> u64 {
    if let Some((p, _)) = console_buffer(this as usize) {
        return p as u64;
    }
    let f: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(orig_fn(this, 11));
    // a texture has no GPU address on the PC (0) – on the console every resource has one, and
    // titles use a texture's as the CPU's pointer to it (a retail game clears a 256x256 R32F one
    // through it: with 0 it wrote 256 KB at address 0): the title's address it was placed at
    match f(this) {
        0 => {
            let placed = TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(this as usize)).copied());
            placed.or_else(|| texture_memory(this)).unwrap_or(0) as u64
        }
        va => va,
    }
}

/// Memory for a texture the title did not place itself (a committed one) asking for its
/// address – on the console every texture has one (see `res_gpu_va_x`). Address space for the
/// texels of the PC description (+ a third for mips and 64 KiB of padding), its pages committed
/// as the title writes them (`kernelx::lazy`): the clears of GPU-written targets seen so far
/// cost nothing until done. What the title writes there is not uploaded to the texture, and the
/// memory stays with the address (not freed with the resource).
unsafe fn texture_memory(res: *mut c_void) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_READWRITE};
    static LOCK: Mutex<()> = Mutex::new(());
    let _g = LOCK.lock().unwrap();
    if let Some(p) = TITLE_ADDRESS.lock().unwrap().as_ref().and_then(|m| m.get(&(res as usize)).copied()) {
        return Some(p);
    }
    let d = ID3D12Resource::from_raw_borrowed(&res)?.GetDesc();
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    let bits = crate::gpu::desc::gfx10_format(d.Format).map_or(128, |f| crate::gpu::desc::format_bytes(f).max(1) as u64 * 8);
    let texels = d.Width.checked_mul(d.Height as u64)?.checked_mul(d.DepthOrArraySize.max(1) as u64)?;
    let bytes = (texels.checked_mul(bits)? / 8 * 4 / 3 + 0x1_0000).next_multiple_of(0x1_0000);
    if bytes > 1 << 30 {
        return None;
    }
    let p = VirtualAlloc(std::ptr::null(), bytes as usize, MEM_RESERVE, PAGE_READWRITE) as usize;
    if p == 0 {
        return None;
    }
    for page in (p..p + bytes as usize).step_by(0x1_0000) {
        crate::hle::kernelx::lazy::mark(page);
    }
    note_title_address(res as usize, p);
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_info!(
            "D3D12.X: GetGPUVirtualAddress of a committed {}x{} texture (format {}, flags {:#x}): {bytes:#x} bytes at {p:#x} for the title to write through (not uploaded)",
            d.Width,
            d.Height,
            d.Format.0,
            d.Flags.0
        );
    }
    Some(p)
}

/// Remove address-keyed state before a last native Release can expose that address for reuse.
/// A simultaneous Release can make the probe miss the last reference; the post-free `take`
/// prevents stale state from leaking but cannot protect a replacement already at the address.
unsafe fn release_taking_first<T>(this: *mut c_void, mut take: impl FnMut() -> T, after: impl FnOnce(T)) -> u32 {
    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 1));
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 2));
    let take_first = add_ref(this) == 2;
    let taken = take_first.then(&mut take);
    // Drop the temporary probe reference, then the caller's reference.
    f(this);
    let n = f(this);
    if n == 0 {
        after(match taken {
            Some(taken) => taken,
            None => take(),
        });
    }
    n
}

/// device #127 (a retail game): CreateCommittedResource with a barrier layout in the initial state's place
/// – the arguments of the PC's CreateCommittedResource3 (heap properties, flags, desc, layout,
/// clear value, protected session, castable formats, riid, resource).
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn dev_create_committed_resource_layout_x(
    this: *mut c_void,
    props: usize,
    flags: u32,
    desc: usize,
    layout: u32,
    clear: usize,
    _protected: usize,
    _castable: u32,
    _formats: usize,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    note_newer_device_method(127);
    let state = super::device_x::layout_state(layout) as usize;
    if flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY.0 as u32 != 0 && desc != 0 && crate::gpu::shader::readable(desc, 0x38) {
        return create_display_target(this, props, desc, state, clear, riid, ppv);
    }
    dev_create_committed_resource_x(this, props, flags as usize, desc, state, clear, riid, ppv)
}

/// A display target: its console memory comes from the title's allocation hook, as the console
/// runtime's does (a retail game gives its back buffers one block and asserts that it is used up); on the
/// PC it is a resource of its own.
unsafe fn create_display_target(this: *mut c_void, props: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    let mut d = super::device_x::pc_resource_desc(&x);
    // Promote concrete sRGB display targets to their *_TYPELESS family head and drop
    // DENY_SHADER_RESOURCE (0x8) so `present::Compositor` can legally sample them as linear
    // `*_UNORM` while `PROMOTED_SRGB` restores concrete `*_SRGB` RTVs and the title's concrete
    // `*_SRGB` optimized clear value stays intact.
    match u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()) {
        29 => d[0x20..0x24].copy_from_slice(&27u32.to_le_bytes()),
        91 => d[0x20..0x24].copy_from_slice(&90u32.to_le_bytes()),
        _ => {}
    }
    let flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap()) & !0x8;
    d[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
    let hr = dev_create_committed_resource(this, props, 0, d.as_ptr() as usize, state, clear, riid, ppv);
    if hr < 0 || ppv.is_null() || (*ppv).is_null() {
        crate::xlog_warn!("D3D12.X: display target: {hr:#x}; desc {x:02x?}");
        return hr;
    }
    let size = crate::hle::xg::Texture::new(&x).map_or(0, |t| t.size()) as usize;
    let at = if size > 0 { crate::hle::kernelx::runtime_alloc(size, crate::hle::kernelx::D3D_DISPLAY_TARGET) } else { None };
    if let Some(p) = at {
        note_title_address(*ppv as usize, p);
        if size > 0 {
            super::vram::note_committed_texture(*ppv as usize, p, size);
        }
    }
    super::device_x::note_promoted_srgb_from_descs(*ppv as usize, &x, &d);
    crate::xlog_info!(
        "D3D12.X: display target {}x{} format {}: {size:#x} bytes of the title's memory at {:#x}",
        u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()),
        u32::from_le_bytes(x[0x18..0x1C].try_into().unwrap()),
        u32::from_le_bytes(x[0x20..0x24].try_into().unwrap()),
        at.unwrap_or(0)
    );
    hr
}

unsafe extern "system" fn dev_create_committed_resource_x(this: *mut c_void, props: usize, flags: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if desc != 0 && std::env::var_os("UCL_D3D12_TRACE").is_some() && SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
        let w = |o: usize| *((desc + o) as *const u32);
        crate::xlog_info!(
            "CreateCommittedResource (console, slot 76): dimension {} {}x{} format {} flags {:#x}; console fields after the PC desc: +52 {:#x} +56 {:#x}",
            w(0),
            *((desc + 16) as *const u64),
            w(24),
            w(32),
            w(48),
            w(52),
            w(56)
        );
        crate::xlog_info!("  desc (dwords): {:x?}", (0..16).map(|k| w(4 * k)).collect::<Vec<_>>());
    }
    // console texture layouts (seen: 0x101, with 3 at +52) are not PC ones: the driver picks
    // its own (UNKNOWN); the console layout matters only where console code reads the memory
    let mut pc_desc = [0u8; 56];
    let console_desc = desc;
    let mut desc = desc;
    if desc != 0 {
        std::ptr::copy_nonoverlapping(desc as *const u8, pc_desc.as_mut_ptr(), 56);
        let layout = u32::from_le_bytes(pc_desc[44..48].try_into().unwrap());
        if layout > 3 {
            pc_desc[44..48].copy_from_slice(&0u32.to_le_bytes());
            pc_desc[52..56].copy_from_slice(&0u32.to_le_bytes());
            desc = pc_desc.as_ptr() as usize;
        }
    }
    if desc != 0 {
        if let Some(hr) = place_console_buffer(this, props, desc, state, clear, riid, ppv) {
            return hr;
        }
        if let Some(hr) = place_console_texture(this, console_desc, state, clear, riid, ppv) {
            return hr;
        }
    }
    // not placed in unified memory (e.g. its coherent window kept for readback heaps): a PC
    // resource of the PC's description – the console's flag bits (0x1000000, 0x300000 …) and
    // alignments made the PC refuse some scene targets (E_INVALIDARG)
    let orig_x = (console_desc != 0 && crate::gpu::shader::readable(console_desc, 0x38))
        .then(|| (console_desc as *const [u8; 0x38]).read_unaligned());
    let mut pc_full = orig_x.as_ref().map(|x| super::device_x::pc_resource_desc_for_device(this, x));
    let desc = pc_full.as_ref().map_or(desc, |d| d.as_ptr() as usize);
    let mut clear_buf = [0u8; 24];
    let clear = match pc_full.as_ref() {
        Some(d) => super::device_x::pc_clear_for_desc(clear as *const c_void, u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()), &mut clear_buf),
        None => super::device_x::pc_clear(clear as *const c_void, &mut clear_buf),
    } as usize;
    // console-only state bits (e.g. 0x100000 on a display target) are not the PC's; a resource
    // the PC description took ALLOW_UNORDERED_ACCESS from does not start as a UAV
    let mut st = match (&orig_x, &pc_full) {
        (Some(x), Some(d)) => {
            let orig_flags = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
            let pc_flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
            super::device_x::pc_initial_state_for_desc(orig_flags, pc_flags, state as u32)
        }
        _ => state as u32 & PC_RESOURCE_STATES,
    };
    let mut hr = match pc_full.as_ref() {
        Some(d) => dev_create_committed_resource_maybe_tight(this, props, flags, d, st as usize, clear, riid, ppv),
        None => dev_create_committed_resource(this, props, flags, desc, st as usize, clear, riid, ppv),
    };
    if !ppv.is_null() && (hr < 0 || (*ppv).is_null()) {
        if let (Some(x), Some(d)) = (orig_x.as_ref(), pc_full.as_mut()) {
            let pc_flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
            if (pc_flags & 6) == 6 {
                super::depth_uav::record_native_fallback_retry();
                let fb_flags = pc_flags & !4;
                d[0x30..0x34].copy_from_slice(&fb_flags.to_le_bytes());
                let orig_flags = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
                st = super::device_x::pc_initial_state_for_desc(orig_flags, fb_flags, state as u32);
                hr = dev_create_committed_resource_maybe_tight(this, props, flags, d, st as usize, clear, riid, ppv);
            }
        }
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        if let (Some(x), Some(d)) = (orig_x.as_ref(), pc_full.as_ref()) {
            super::device_x::note_promoted_srgb_from_descs(*ppv as usize, x, d);
            super::depth_uav::note_created_with_pc(*ppv, x, d, None, st);
            super::lut3d::created("CreateCommittedResource (a PC resource: not in the title's memory)", *ppv, Some(x), None, false, st);
        }
    }
    if hr < 0 {
        let pw = |o: usize| if props == 0 { 0 } else { *((props + o) as *const u32) };
        crate::xlog_warn!(
            "CreateCommittedResource (console): {hr:#x}; heap type {} cpu {} pool {}, heap flags {flags:#x}, state {state:#x}",
            pw(0),
            pw(4),
            pw(8)
        );
    }
    hr
}

pub(super) unsafe extern "system" fn dev_create_command_list_x(this: *mut c_void, mask: usize, ty: usize, alloc: usize, pso: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let (pc_pso, generation) = super::pso_async::resolve_and_pin_if_enabled_identity(super::console_list::pc_pso(pso as *mut c_void) as usize);
    let hr = dev_create_command_list(this, mask, ty, alloc, pc_pso, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        super::list_x::on_console_list_create(*ppv, alloc, pc_pso, D3D12_COMMAND_LIST_TYPE(ty as i32));
        super::list_x::record_native_generation(*ppv as usize, generation);
        *ppv = super::console_list::create_with_allocator(*ppv, alloc as *mut c_void);
    }
    hr
}

unsafe extern "system" fn dev_create_compute_pso_x(this: *mut c_void, desc: *const c_void, a: usize, b: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if a != 0 || b != 0 {
        crate::xlog_warn!("CreateComputePipelineState (console, slot 62): unknown parameters {a:#x} {b:#x} ignored");
    }
    let hr = dev_create_compute_pso(this, desc, riid, ppv);
    // console code writes into pipeline objects (D3D12.X inline code): give it a console-shaped one
    if hr >= 0 && super::console_list::enabled() && !ppv.is_null() && !(*ppv).is_null() {
        *ppv = super::console_list::wrap_pso(*ppv, LAST_COMPUTE_TRANSLATED.with(|c| c.get()), LAST_COMPUTE_RS.with(|c| c.replace(0)));
    }
    hr
}

unsafe extern "system" fn dev_make_resident(this: *mut c_void, n: u32, objects: *const *mut c_void) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "MakeResident")));
    let _stall = crate::stall::span(crate::stall::StallKind::Residency);
    f(this, n, objects)
}

unsafe extern "system" fn dev_evict(this: *mut c_void, n: u32, objects: *const *mut c_void) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "Evict")));
    let _stall = crate::stall::span(crate::stall::StallKind::Residency);
    f(this, n, objects)
}

unsafe extern "system" fn dev_set_residency_priority(this: *mut c_void, n: u32, objects: *const *mut c_void, priorities: *const D3D12_RESIDENCY_PRIORITY) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *const D3D12_RESIDENCY_PRIORITY) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "SetResidencyPriority")));
    let _stall = crate::stall::span(crate::stall::StallKind::Residency);
    f(this, n, objects, priorities)
}

unsafe extern "system" fn dev_enqueue_make_resident(
    this: *mut c_void,
    flags: D3D12_RESIDENCY_FLAGS,
    n: u32,
    objects: *const *mut c_void,
    fence: *mut c_void,
    value: u64,
) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, D3D12_RESIDENCY_FLAGS, u32, *const *mut c_void, *mut c_void, u64) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "EnqueueMakeResident")));
    let _stall = crate::stall::span(crate::stall::StallKind::Residency);
    f(this, flags, n, objects, fence, value)
}

fn overrides(kind: Kind) -> Vec<(&'static str, usize)> {
    let mut v: Vec<(&'static str, usize)> = vec![(
        "QueryInterface",
        if kind == Kind::Resource {
            res_qi_override as usize
        } else {
            qi_override as usize
        },
    )];
    match kind {
        Kind::Device => v.extend_from_slice(&[
            ("CreateCommandQueue", dev_create_command_queue as usize),
            ("CheckFeatureSupport", dev_check_feature_support as usize),
            ("CreateCommandAllocator", dev_create_command_allocator as usize),
            ("CreateGraphicsPipelineState", dev_create_graphics_pso as usize),
            ("CreateComputePipelineState", dev_create_compute_pso as usize),
            ("CreateCommandList", dev_create_command_list as usize),
            ("CreateDescriptorHeap", dev_create_descriptor_heap as usize),
            ("CreateRootSignature", dev_create_root_signature as usize),
            ("CreateRenderTargetView", dev_create_rtv as usize),
            ("CreateCommittedResource", dev_create_committed_resource as usize),
            ("CreateHeap", dev_create_heap as usize),
            ("CreatePlacedResource", dev_create_placed_resource as usize),
            ("CreateReservedResource", dev_create_reserved_resource as usize),
            ("OpenSharedHandle", dev_open_shared_handle as usize),
            ("MakeResident", dev_make_resident as usize),
            ("Evict", dev_evict as usize),
            ("CreateFence", dev_create_fence as usize),
            ("CreateQueryHeap", dev_create_query_heap as usize),
            ("CreateCommandSignature", dev_create_command_signature as usize),
            ("CreatePipelineLibrary", dev_create_pipeline_library as usize),
            ("SetResidencyPriority", dev_set_residency_priority as usize),
            ("CreatePipelineState", dev_create_pipeline_state as usize),
            ("EnqueueMakeResident", dev_enqueue_make_resident as usize),
            ("CreateCommandList1", dev_create_command_list1 as usize),
            ("CreateCommittedResource1", dev_create_committed_resource1 as usize),
            ("CreateHeap1", dev_create_heap1 as usize),
            ("CreateReservedResource1", dev_create_reserved_resource1 as usize),
            ("CreateStateObject", dev_create_state_object as usize),
            ("CreateCommittedResource2", dev_create_committed_resource2 as usize),
            ("CreatePlacedResource1", dev_create_placed_resource1 as usize),
            ("CreateShaderCacheSession", dev_create_shader_cache_session as usize),
            ("CreateCommandQueue1", dev_create_command_queue1 as usize),
            ("CreateCommittedResource3", dev_create_committed_resource3 as usize),
            ("CreatePlacedResource2", dev_create_placed_resource2 as usize),
            ("CreateReservedResource2", dev_create_reserved_resource2 as usize),
        ]),
        Kind::CommandList => v.extend_from_slice(&[
            ("Release", cl_release as usize),
            ("Close", cl_close as usize),
            ("Reset", cl_reset as usize),
            ("ClearState", cl_clear_state as usize),
            ("DrawInstanced", cl_draw_instanced as usize),
            ("DrawIndexedInstanced", cl_draw_indexed_instanced as usize),
            ("CopyTiles", cl_copy_tiles as usize),
            ("SetPipelineState", cl_set_pipeline_state as usize),
            ("ExecuteBundle", cl_execute_bundle as usize),
            ("SetMarker", cl_set_marker as usize),
            ("OMSetRenderTargets", cl_om_set_render_targets as usize),
            ("ClearRenderTargetView", cl_clear_rtv as usize),
            ("DiscardResource", cl_discard_resource as usize),
            ("ExecuteIndirect", cl_execute_indirect as usize),
            ("SOSetTargets", cl_so_set_targets as usize),
            ("BuildRaytracingAccelerationStructure", cl_build_structure as usize),
            ("AtomicCopyBufferUINT", cl_atomic_copy_buffer_uint as usize),
            ("AtomicCopyBufferUINT64", cl_atomic_copy_buffer_uint64 as usize),
        ]),
        Kind::DmaList => v.extend_from_slice(&[
            ("Release", cl_release as usize),
            ("Close", cl_close as usize),
            ("Reset", cl_reset as usize),
            ("CopyTiles", cl_copy_tiles as usize),
        ]),
        Kind::CommandQueue => v.extend_from_slice(&[("Release", q_release as usize), ("ExecuteCommandLists", q_execute_command_lists as usize)]),
        Kind::CommandAllocator => v.extend_from_slice(&[("Release", alloc_release as usize), ("Reset", alloc_reset as usize)]),
        Kind::Resource => v.extend_from_slice(&[
            ("Release", res_release as usize),
            ("SetPrivateData", res_set_private_data as usize),
            ("SetPrivateDataInterface", res_set_private_data_interface as usize),
            ("SetName", res_set_name as usize),
            ("Map", res_map as usize),
            ("Unmap", res_unmap as usize),
            ("GetDesc", res_get_desc as usize),
            ("GetDesc1", res_get_desc1 as usize),
            ("WriteToSubresource", res_write_to_subresource as usize),
        ]),
        Kind::PipelineState => v.push(("Release", pso_release as usize)),
        Kind::DescriptorHeap => v.push(("Release", heap_release as usize)),
        Kind::Heap => v.push(("Release", mem_heap_release as usize)),
        Kind::Fence => v.extend_from_slice(&[
            ("Signal", fence_signal as usize),
            ("GetCompletedValue", fence_get_completed_value as usize),
            ("SetEventOnCompletion", fence_set_event_on_completion as usize),
        ]),
        _ => {}
    }
    v
}

/// Slot of `method` in the class of an adopted object.
unsafe fn slot_of(this: *mut c_void, method: &str) -> usize {
    let ext = vt(this) as usize;
    let g = CLASSES.read().unwrap_or_else(|e| e.into_inner());
    let c = g.iter().find(|c| c.ext == ext).expect("adopted class");
    layout::slot(c.iface, method).expect("method in layout")
}

/// Non-panicking check for whether an adopted object's interface exposes `method`.
unsafe fn has_slot(this: *mut c_void, method: &str) -> bool {
    let ext = vt(this) as usize;
    let g = CLASSES.read().unwrap_or_else(|e| e.into_inner());
    g.iter()
        .find(|c| c.ext == ext)
        .and_then(|c| layout::slot(c.iface, method))
        .is_some()
}

unsafe extern "system" fn qi_override(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let f: QiFn = std::mem::transmute(orig_fn(this, 0));
    let hr = f(this, riid, ppv);
    if hr == E_NOINTERFACE && !riid.is_null() {
        let s = layout::guid_string(&*riid);
        if UNKNOWN_IIDS.lock().unwrap().insert(s.clone()) {
            crate::xlog_warn!("D3D12.X: QueryInterface({s}) – interface unknown on the PC (console-only?)");
        }
    }
    hr
}

/// `Kind::Resource` `QueryInterface` hook: if the runtime or debug layer returns a distinct
/// secondary/tear-off COM pointer (`*ppv != this`), its final `Release` may bypass
/// `res_release(this)`, so mark `this` uncacheable in `barrier_groups::DESC_CACHE` immediately.
unsafe extern "system" fn res_qi_override(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = qi_override(this, riid, ppv);
    if hr >= 0 && !ppv.is_null() {
        let out = *ppv;
        if !out.is_null() && out != this {
            super::barrier_groups::mark_uncacheable(this as usize);
        }
    }
    hr
}

/// device #0 QueryInterface for console code: the console device is also an IDXGIDevice
/// (`dxgi_device`). Only the title gets it – DXGI asks a D3D12 device the same while creating
/// a swap chain and must keep getting the PC answer.
unsafe extern "system" fn dev_qi_x(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if !riid.is_null() && !ppv.is_null() && super::dxgi_device::answers(&std::mem::transmute::<GUID, windows::core::GUID>(*riid)) {
        *ppv = super::dxgi_device::create(this);
        return S_OK;
    }
    qi_override(this, riid, ppv)
}

fn pc_iid(kind: Kind) -> GUID {
    layout::parse_guid(layout::find(kind.base()).map(|i| i.iid).unwrap_or(""))
}

macro_rules! as_usize {
    ($x:ident) => {
        usize
    };
}

/// Close: a failure is logged with what was recorded (titles stop on it; the PC runtime
/// refuses some calls only here). Newer D3D12 runtimes (e.g. Agility SDK 1.620+) swap the
/// command list's vtable pointer on Close; adopt the runtime's new state vtable so
/// subsequent Reset and console calls dispatch through the current native table.
unsafe extern "system" fn cl_close(this: *mut c_void) -> HRESULT {
    let _detail = crate::stall::detail_span_if(!super::title_textures::is_own_work(), crate::stall::StallKind::DetailListLifecycle);
    let poisoned = super::list_x::recording_poisoned(this as usize);
    let _t = crate::hle::api_cost::time_if(
        super::write_watch_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting(),
        crate::hle::api_cost::Call::ListLifecycle,
    );
    super::bind::flush_two_pass(this, super::bind::RunEnd::Close);
    super::hdr_target_scan::before_close(this);
    super::list_x::before_close(this);
    super::gpu_times::before_close(this);
    if super::submit_markers::on()
        && !super::title_textures::is_own_work()
        && !super::present::presenting()
        && !super::console_list::is_backing(this)
        && !super::submit_markers::in_ucl_lifecycle()
    {
        super::submit_markers::end_list(this);
    }
    let ext = *(this as *const usize);
    let f: RefFn = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "Close")));
    let hr = f(this) as HRESULT;
    preserve_vtable(this, ext);
    if hr >= 0 {
        super::bind::invalidate_root_caches_if_present(this);
    }
    if hr >= 0
        && !super::title_textures::is_own_work()
        && !super::present::presenting()
        && super::title_list::wrapper_of(this).is_none()
        && !super::console_list::is_backing(this)
    {
        super::title_textures::note_list_closed(this as usize);
    }
    if hr < 0 {
        let ty: RefFn = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "GetType")));
        let list_ty = ty(this);
        let site = if super::console_list::is_backing(this) {
            "console_list"
        } else if super::submit_markers::in_ucl_lifecycle()
            || super::title_textures::is_own_work()
            || super::present::presenting()
        {
            "ucl_list"
        } else {
            "title_list"
        };
        super::list_x::note_close_failure_detail(site, this as usize, list_ty as i32, hr);
        let (enh_global, enh_buf, sc_tex_alias, sc_fb_alias) =
            super::barrier_stats::close_failure_counts();
        crate::xlog_warn!(
            "D3D12.X: command list {this:p} ({site}, type {list_ty}) Close → {:#x} (enh_global={enh_global} enh_buf={enh_buf} sc_tex_alias={sc_tex_alias} sc_fb_alias={sc_fb_alias})",
            hr as u32
        );
    }
    if poisoned {
        crate::xlog_warn!("D3D12.X: command list {this:p} poisoned by an unavailable pipeline bind");
        crate::util::E_FAIL
    } else {
        hr
    }
}

#[cfg(test)]
pub(super) unsafe fn close_for_test(list: *mut c_void) -> HRESULT { cl_close(list) }

#[cfg(test)]
pub(super) fn submission_rejected_for_test(lists: &[*mut c_void]) -> bool {
    super::list_x::any_recording_poisoned(lists)
}

/// Reset (PC path): re-adopt the runtime's new open-state vtable if Reset replaced it.
unsafe extern "system" fn cl_reset(this: *mut c_void, allocator: *mut c_void, initial_state: *mut c_void) -> HRESULT {
    let _detail = crate::stall::detail_span_if(!super::title_textures::is_own_work(), crate::stall::StallKind::DetailListLifecycle);
    let _t = crate::hle::api_cost::time_if(
        super::write_watch_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting(),
        crate::hle::api_cost::Call::ListLifecycle,
    );
    let ext = *(this as *const usize);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT =
        std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "Reset")));
    let prepared = super::bind::PreparedNativePipeline::new(initial_state as usize);
    let resolved = prepared.raw();
    if super::deferred_queue::wait_list_executed(this as usize, std::time::Duration::from_secs(5))
        == super::deferred_queue::WaitOutcome::Timeout
    {
        crate::xlog_warn!(
            "D3D12.X: ID3D12GraphicsCommandList::Reset refused – list {:#x} is still queued in deferred_queue after 5 s",
            this as usize
        );
        return crate::util::E_FAIL;
    }
    let hr = {
        let _in_reset = super::late_release::InListReset::enter();
        f(this, allocator, resolved as *mut c_void)
    };
    preserve_vtable(this, ext);
    if hr >= 0 {
        if !super::title_textures::is_own_work() && !super::present::presenting() {
            super::title_textures::forget_list_closed(this as usize);
        }
        super::sparse::forget_buffer_uses(this as usize);
        note_native_pso_bind(this);
        super::list_x::on_pc_reset(this, initial_state as usize);
        prepared.record_generation(this as usize);
        super::dred::reset(this);
        if super::submit_markers::on()
            && !super::title_textures::is_own_work()
            && !super::present::presenting()
            && !super::console_list::is_backing(this)
            && !super::submit_markers::in_ucl_lifecycle()
        {
            let ty = super::list_x::tracked_list_type(this).unwrap_or_else(|| {
                let get_ty: unsafe extern "system" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE =
                    std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "GetType")));
                get_ty(this)
            });
            super::submit_markers::begin_list(this, ty, super::submit_markers::Origin::Title);
        }
        if !initial_state.is_null() && resolved != 0 {
            super::dred::mark_pipeline(this, initial_state as usize, resolved);
        }
    }
    hr
}

#[cfg(test)]
pub(super) unsafe fn reset_for_test(
    list: *mut c_void, allocator: *mut c_void, initial_state: *mut c_void,
) -> HRESULT {
    cl_reset(list, allocator, initial_state)
}

mod features;
use features::*;

thread_local! {
    /// A `creator!` method is inside the runtime's own call: what it creates through the device
    /// (D3D12Core's DRED breadcrumb buffers, made with the debug layer on) is the runtime's, not
    /// the title's
    static IN_CREATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Inside UMA console-buffer placement: the created PC buffer enters `UMA_BUFFERS` and hands
    /// out its console UMA address rather than its native PC GPU VA.
    static PLACING_UMA_BUFFER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn placing_uma_buffer<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            PLACING_UMA_BUFFER.with(|c| c.set(self.0));
        }
    }
    let prev = PLACING_UMA_BUFFER.with(|c| c.replace(true));
    let _reset = Reset(prev);
    f()
}

macro_rules! first_arg {
    ($a:ident $(, $rest:ident)*) => { $a };
    () => { 0usize };
}

/// Device creation methods ending in (REFIID riid, void** ppv).
macro_rules! creator {
    ($name:ident, $method:literal, $kind:expr, [$($a:ident),*]) => {
        pub(super) unsafe extern "system" fn $name(this: *mut c_void, $($a: usize,)* riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
            type F = unsafe extern "system" fn(*mut c_void, $(as_usize!($a),)* *const GUID, *mut *mut c_void) -> HRESULT;
            let f: F = std::mem::transmute(orig_fn(this, slot_of(this, $method)));
            // the runtime calls the device's public methods from inside another one (a command
            // list's DRED breadcrumb buffer, made through CreatePlacedResource): that object
            // is still being made – asking it for interfaces to adopt it crashes D3D12Core
            if IN_CREATOR.with(|c| c.replace(true)) {
                return super::gpu_history::not_followed(|| f(this, $($a,)* riid, ppv));
            }
            let mut hr = f(this, $($a,)* riid, ppv);
            IN_CREATOR.with(|c| c.set(false));
            if hr == E_NOINTERFACE {
                let iid = pc_iid($kind);
                hr = f(this, $($a,)* &iid, ppv);
                // an interface the PC does not have (a console one): which, once per method
                static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
                let asked = riid.as_ref().map(super::layout::guid_string).unwrap_or_default();
                let new = { let mut g = SEEN.lock().unwrap(); let n = !g.contains(&asked); if n { g.push(asked.clone()); } n };
                if new {
                    crate::xlog_info!("D3D12.X: {} for interface {asked} (not on the PC) – made as {}", $method, super::layout::guid_string(&iid));
                }
            }
            if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !is_own_object($kind) {
                adopt(*ppv, $kind);
                if $kind == Kind::CommandQueue {
                    super::queue_submit::created(*ppv as usize);
                    if !super::title_textures::is_own_work() {
                        let desc = first_arg!($($a),*) as *const D3D12_COMMAND_QUEUE_DESC;
                        if let Some(d) = desc.as_ref() {
                            super::bind::note_title_direct_queue_created(*ppv as usize, d.Type);
                            dispatch_chain::note_title_queue_created(*ppv as usize, d.Type);
                        }
                    }
                }
            }
            hr
        }
    };
}

/// UCL's own lists, allocators, buffers and fences (made in `title_textures::own_work`) stay the
/// PC's: the title never sees them, and what a hook does for a title's object is paid on its submit.
fn is_own_object(kind: Kind) -> bool {
    matches!(kind, Kind::CommandList | Kind::CommandAllocator | Kind::Resource | Kind::Fence) && super::title_textures::is_own_work()
}

creator!(dev_create_command_queue, "CreateCommandQueue", Kind::CommandQueue, [a1]);
creator!(dev_create_command_queue1, "CreateCommandQueue1", Kind::CommandQueue, [a1, a2]);
creator!(dev_create_command_allocator, "CreateCommandAllocator", Kind::CommandAllocator, [a1]);
creator!(dev_create_command_list, "CreateCommandList", Kind::CommandList, [a1, a2, a3, a4]);
creator!(dev_create_command_list1, "CreateCommandList1", Kind::CommandList, [a1, a2, a3]);

/// Create a raw adopted PC `ID3D12GraphicsCommandList` without wrapping it in `title_list`
/// (used for deferred mid-list split segments on the same allocator).
pub(super) unsafe fn create_raw_pc_command_list(
    dev: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    alloc: usize,
    init_pso: usize,
) -> Option<*mut c_void> {
    if dev.is_null() || alloc == 0 {
        return None;
    }
    let iid = layout::parse_guid(layout::find("ID3D12GraphicsCommandList")?.iid);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = if is_ext(vt(dev) as usize) {
        dev_create_command_list(dev, 0, ty.0 as usize, alloc, init_pso, &iid, &mut out)
    } else {
        type F = unsafe extern "system" fn(*mut c_void, u32, D3D12_COMMAND_LIST_TYPE, usize, usize, *const GUID, *mut *mut c_void) -> HRESULT;
        let slot = layout::slot(layout::find("ID3D12Device")?, "CreateCommandList")?;
        let f: F = std::mem::transmute(*vt(dev).add(slot));
        let hr = f(dev, 0, ty, alloc, init_pso, &iid, &mut out);
        if hr >= 0 && !out.is_null() {
            adopt(out, Kind::CommandList);
        }
        hr
    };
    (hr >= 0 && !out.is_null()).then_some(out)
}

/// Create a raw adopted PC command list already closed and without an allocator. Split
/// preparation can reserve this while the producer still records; it is Reset onto the title's
/// allocator only after that producer has closed.
pub(super) unsafe fn create_closed_pc_command_list(dev: *mut c_void, ty: D3D12_COMMAND_LIST_TYPE) -> Option<*mut c_void> {
    if dev.is_null() {
        return None;
    }
    let iid = layout::parse_guid(layout::find("ID3D12GraphicsCommandList")?.iid);
    let mut out = std::ptr::null_mut();
    let hr = if is_ext(vt(dev) as usize) {
        dev_create_command_list1(dev, 0, ty.0 as usize, D3D12_COMMAND_LIST_FLAG_NONE.0 as usize, &iid, &mut out)
    } else {
        let dev4 = ID3D12Device::from_raw_borrowed(&dev)?.cast::<ID3D12Device4>().ok()?;
        match dev4.CreateCommandList1::<ID3D12GraphicsCommandList>(0, ty, D3D12_COMMAND_LIST_FLAG_NONE) {
            Ok(list) => {
                out = list.into_raw();
                adopt(out, Kind::CommandList);
                0
            }
            Err(e) => e.code().0,
        }
    };
    (hr >= 0 && !out.is_null()).then_some(out)
}
creator!(dev_create_descriptor_heap, "CreateDescriptorHeap", Kind::DescriptorHeap, [a1]);
creator!(dev_create_committed_resource_inner, "CreateCommittedResource", Kind::Resource, [a1, a2, a3, a4, a5]);
creator!(dev_create_committed_resource1_inner, "CreateCommittedResource1", Kind::Resource, [a1, a2, a3, a4, a5, a6]);
creator!(dev_create_committed_resource2_inner, "CreateCommittedResource2", Kind::Resource, [a1, a2, a3, a4, a5, a6]);
creator!(dev_create_committed_resource3_inner, "CreateCommittedResource3", Kind::Resource, [a1, a2, a3, a4, a5, a6, a7, a8]);

/// Adopt `obj` as `Kind::Resource` if it implements `ID3D12Resource` (used by `OpenSharedHandle`,
/// which can also return a heap or fence).
unsafe fn adopt_if_resource(obj: *mut c_void) {
    if obj.is_null() || is_ext(vt(obj) as usize) {
        return;
    }
    let qi: QiFn = std::mem::transmute(*vt(obj));
    let iid = pc_iid(Kind::Resource);
    let mut res = std::ptr::null_mut();
    if qi(obj, &iid, &mut res) >= 0 && !res.is_null() {
        let release: RefFn = std::mem::transmute(*vt(res).add(2));
        release(res);
        adopt(res, Kind::Resource);
        if res != obj {
            super::barrier_groups::mark_uncacheable(res as usize);
        }
    }
}

unsafe extern "system" fn dev_open_shared_handle(
    this: *mut c_void,
    handle: usize,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, usize, *const GUID, *mut *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "OpenSharedHandle")));
    if IN_CREATOR.with(|c| c.replace(true)) {
        return f(this, handle, riid, ppv);
    }
    let hr = f(this, handle, riid, ppv);
    IN_CREATOR.with(|c| c.set(false));
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !is_own_object(Kind::Resource) {
        adopt_if_resource(*ppv);
    }
    hr
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn dev_create_committed_resource3(
    this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize, a7: usize, a8: usize, riid: *const GUID, ppv: *mut *mut c_void,
) -> HRESULT {
    let hr = dev_create_committed_resource3_inner(this, a1, a2, a3, a4, a5, a6, a7, a8, riid, ppv);
    if hr >= 0 {
        super::submit_stalls::committed_made(a1, a3);
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !is_own_object(Kind::Resource) {
        note_adopted_committed_resource(this, *ppv);
    }
    hr
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn dev_create_committed_resource(
    this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, riid: *const GUID, ppv: *mut *mut c_void,
) -> HRESULT {
    let hr = dev_create_committed_resource_inner(this, a1, a2, a3, a4, a5, riid, ppv);
    if hr >= 0 {
        super::submit_stalls::committed_made(a1, a3);
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !is_own_object(Kind::Resource) {
        note_adopted_committed_resource(this, *ppv);
    }
    hr
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn dev_create_committed_resource1(
    this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize, riid: *const GUID, ppv: *mut *mut c_void,
) -> HRESULT {
    let hr = dev_create_committed_resource1_inner(this, a1, a2, a3, a4, a5, a6, riid, ppv);
    if hr >= 0 {
        super::submit_stalls::committed_made(a1, a3);
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !is_own_object(Kind::Resource) {
        note_adopted_committed_resource(this, *ppv);
    }
    hr
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn dev_create_committed_resource2(
    this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize, riid: *const GUID, ppv: *mut *mut c_void,
) -> HRESULT {
    let hr = dev_create_committed_resource2_inner(this, a1, a2, a3, a4, a5, a6, riid, ppv);
    if hr >= 0 {
        super::submit_stalls::committed_made(a1, a3);
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && !is_own_object(Kind::Resource) {
        note_adopted_committed_resource(this, *ppv);
    }
    hr
}
creator!(dev_create_placed_resource, "CreatePlacedResource", Kind::Resource, [a1, a2, a3, a4, a5]);

/// D3D12_RESOURCE_STATES the PC knows (as `list_x::PC_STATES`)
pub(super) const PC_RESOURCE_STATES: u32 = 0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0xF_0000 | 0x20_0000 | 0x40_0000 | 0x80_0000 | 0x100_0000;

/// device #29 CreatePlacedResource(heap, offset, desc, state, clear, riid, resource) for console
/// code: a description the PC refuses (console layouts and flags – game B's buffer in a
/// buffers-only heap) is made the PC's way (`device_x::pc_resource_desc`, the console's state
/// bits dropped). Logged with the console's values.
pub(super) unsafe extern "system" fn dev_create_placed_resource_x(this: *mut c_void, heap: usize, offset: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let hr = placed_in_heap_x(this, heap, offset, desc, state, clear, riid, ppv);
    if hr >= 0 && super::lut3d::created_on() && !ppv.is_null() && desc != 0 && crate::gpu::shader::readable(desc, 0x38) {
        let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
        super::lut3d::created(&format!("CreatePlacedResource (heap {heap:#x} at {offset:#x}: the PC's memory, not kept in step)"), *ppv, Some(&x), None, false, state as u32 & PC_RESOURCE_STATES);
    }
    hr
}

#[allow(clippy::too_many_arguments)]
unsafe fn placed_in_heap_x(this: *mut c_void, heap: usize, offset: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    // the clear value in the PC's format of the resource (D3D12 wants the two to match)
    let mut clear_buf = [0u8; 24];
    let clear = super::device_x::pc_clear(clear as *const c_void, &mut clear_buf) as usize;
    // a buffer in a heap that has unified memory (`note_heap_uma`): that memory at its offset
    if desc != 0 && crate::gpu::shader::readable(desc, 0x38) {
        let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
        let is_buffer = u32::from_le_bytes(x[0..4].try_into().unwrap()) == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
        if let Some((block, cpu_readback)) = is_buffer.then(|| heap_block(heap)).flatten() {
            let d = super::device_x::pc_resource_desc(&x);
            let st = state as u32 & PC_RESOURCE_STATES;
            if let Some(hr) = place_at_title_address(this, block + offset, &d, st, clear as *const c_void, riid, ppv) {
                if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() && cpu_readback && crate::gpu::uma::get().is_some_and(|u| u.is_gpu_copy(block + offset)) {
                    let flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
                    if st == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32 && (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32) == 0 {
                        note_sparse_readback(*ppv as usize);
                    }
                }
                return hr;
            }
            // Note: place_at_title_address already logged xlog_error! once for coherent-window failures.
        }
    }
    if let Some(hr) = own_memory_if_larger_on_the_pc(this, heap, offset, desc, state, clear, riid, ppv) {
        return hr;
    }
    // Depth+UAV textures always route through `pc_resource_desc_for_device` so Agility 1.621.0
    // never accepts a raw typed or dual-plane `ALLOW_DEPTH_STENCIL | ALLOW_UNORDERED_ACCESS`
    // texture bypassing typeless conversion, `UCL_NATIVE_DEPTH_UAV` gating, or `depth_uav` tracking.
    let raw_is_depth_uav_tex = desc != 0
        && crate::gpu::shader::readable(desc, 0x38)
        && {
            let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
            let dim = u32::from_le_bytes(x[0..4].try_into().unwrap());
            let flags = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
            dim != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 && (flags & 6) == 6
        };
    let hr = if raw_is_depth_uav_tex {
        E_INVALIDARG
    } else {
        let hr = dev_create_placed_resource(this, heap, offset, desc, state, clear, riid, ppv);
        if hr >= 0 || desc == 0 || !crate::gpu::shader::readable(desc, 0x38) {
            return hr;
        }
        hr
    };
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    let orig_flags = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
    let mut d = super::device_x::pc_resource_desc_for_device(this, &x);
    let pc_flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    let mut st = super::device_x::pc_initial_state_for_desc(orig_flags, pc_flags, state as u32);
    let mut clear_buf2 = [0u8; 24];
    let clear_d = super::device_x::pc_clear_for_desc(clear as *const c_void, u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()), &mut clear_buf2) as usize;
    let is_texture = u32::from_le_bytes(x[0..4].try_into().unwrap()) != D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
    let heap_desc = pc_heap_desc(heap);
    let mut hr2 = dev_create_placed_resource(this, heap, offset, d.as_ptr() as usize, st as usize, clear_d, riid, ppv);
    if is_texture && (pc_flags & 6) == 6 && !ppv.is_null() && (hr2 < 0 || (*ppv).is_null()) {
        // Retry `CreatePlacedResource` in the title's heap with `ALLOW_UNORDERED_ACCESS` stripped
        // BEFORE falling back to standalone committed memory so heap aliasing is preserved.
        super::depth_uav::record_native_fallback_retry();
        let (_, retry_st) = super::device_x::strip_native_depth_uav_for_retry(&mut d, orig_flags, state as u32);
        st = retry_st;
        hr2 = dev_create_placed_resource(this, heap, offset, d.as_ptr() as usize, st as usize, clear_d, riid, ppv);
    }
    // A texture the title placed by the console's size (`get_resource_allocation_info_x`
    // answers with XG's) can be larger on the PC and run past the end of its heap, which the
    // PC refuses. It gets memory of its own, of the heap's kind; the console's aliasing of
    // that one placement is lost.
    let hr3 = match heap_desc {
        Some(h) if hr2 < 0 && is_texture => Some(dev_create_committed_resource_maybe_tight(this, &h.Properties as *const _ as usize, 0, &d, st as usize, clear_d, riid, ppv)),
        _ => None,
    };
    let pc_size = pc_allocation_size(this, &d);
    static N: AtomicU64 = AtomicU64::new(0);
    if !raw_is_depth_uav_tex && N.fetch_add(1, Ordering::Relaxed) < 8 {
        let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
        let sizes = format!(
            "heap {:#x} bytes, PC size {:#x}{}",
            heap_desc.map_or(0, |h| h.SizeInBytes),
            pc_size,
            if heap_desc.is_some_and(|h| offset as u64 + pc_size > h.SizeInBytes) { " – past the heap's end" } else { "" }
        );
        let own = hr3.map_or(String::new(), |h| format!("; memory of its own: {h:#x}"));
        crate::xlog_info!(
            "D3D12.X: CreatePlacedResource(dimension {}, {}x{}, format {}, layout {:#x}, flags {:#x}, state {state:#x}) at {offset:#x} refused ({hr:#x}); the PC's way: {hr2:#x} ({sizes}){own}",
            u(0), u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()), u(0x18), u(0x20), u(0x2C), u(0x30)
        );
    }
    let hr = hr3.unwrap_or(hr2);
    if hr >= 0 && is_texture && !ppv.is_null() && !(*ppv).is_null() {
        super::device_x::note_promoted_srgb_from_descs(*ppv as usize, &x, &d);
        super::depth_uav::note_created_with_pc(*ppv, &x, &d, None, st);
    }
    hr
}

/// A texture the title placed in a heap by the console's size (`get_resource_allocation_info_x`
/// answers with XG's), when the PC's is larger: placed at the console's offset it would cover
/// the start of whatever the title placed after it, and each would write over the other.
/// Game A's logo (1937x333, 0x2A0000 bytes on the console, 0x2E0000 on the PC) ran into the
/// text and 16x16 textures packed after it – magenta / black squares and a white speck along
/// its bottom edge. Such a texture gets memory of its own, of the heap's kind; the console's
/// aliasing of that one placement is lost. None: placed as the title asked.
#[allow(clippy::too_many_arguments)]
unsafe fn own_memory_if_larger_on_the_pc(this: *mut c_void, heap: usize, offset: usize, desc: usize, state: usize, clear: usize, riid: *const GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    if desc == 0 || !crate::gpu::shader::readable(desc, 0x38) {
        return None;
    }
    let x: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    if u32::from_le_bytes(x[0..4].try_into().unwrap()) == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 {
        return None;
    }
    let console = crate::hle::xg::Texture::new(&x).ok()?.size();
    let mut d = super::device_x::pc_resource_desc_for_device(this, &x);
    let mut pc = pc_allocation_size(this, &d);
    let mut retried_native_fallback = false;
    if pc == u64::MAX {
        let f = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
        if (f & 6) == 6 {
            d[0x30..0x34].copy_from_slice(&(f & !4).to_le_bytes());
            pc = pc_allocation_size(this, &d);
            retried_native_fallback = true;
        }
    }
    if console == u64::MAX || pc == u64::MAX || pc <= console {
        return None;
    }
    let h = pc_heap_desc(heap)?;
    let orig_flags = u32::from_le_bytes(x[0x30..0x34].try_into().unwrap());
    let pc_flags = u32::from_le_bytes(d[0x30..0x34].try_into().unwrap());
    let mut st = super::device_x::pc_initial_state_for_desc(orig_flags, pc_flags, state as u32);
    let mut clear_buf = [0u8; 24];
    let clear = super::device_x::pc_clear_for_desc(clear as *const c_void, u32::from_le_bytes(d[0x20..0x24].try_into().unwrap()), &mut clear_buf) as usize;
    let mut hr = dev_create_committed_resource_maybe_tight(this, &h.Properties as *const _ as usize, 0, &d, st as usize, clear, riid, ppv);
    let mut made_in = st;
    if hr < 0 && st != 0 {
        // as in the past-the-end fallback: a state the PC refuses for this desc (e.g. UAV
        // without the UAV flag) – COMMON rather than falling back to the overlapping placement
        hr = dev_create_committed_resource_maybe_tight(this, &h.Properties as *const _ as usize, 0, &d, 0, clear, riid, ppv);
        made_in = 0;
    }
    if !ppv.is_null() && (hr < 0 || (*ppv).is_null()) && (pc_flags & 6) == 6 {
        retried_native_fallback = true;
        let (_, retry_st) = super::device_x::strip_native_depth_uav_for_retry(&mut d, orig_flags, state as u32);
        st = retry_st;
        hr = dev_create_committed_resource_maybe_tight(this, &h.Properties as *const _ as usize, 0, &d, st as usize, clear, riid, ppv);
        made_in = st;
        if hr < 0 && st != 0 {
            hr = dev_create_committed_resource_maybe_tight(this, &h.Properties as *const _ as usize, 0, &d, 0, clear, riid, ppv);
            made_in = 0;
        }
    }
    if hr >= 0 {
        if retried_native_fallback {
            super::depth_uav::record_native_fallback_retry();
        }
        if !ppv.is_null() && !(*ppv).is_null() {
            super::device_x::note_promoted_srgb_from_descs(*ppv as usize, &x, &d);
            super::depth_uav::note_created_with_pc(*ppv, &x, &d, None, made_in);
        }
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        let u = |o: usize| u32::from_le_bytes(x[o..o + 4].try_into().unwrap());
        crate::xlog_info!(
            "D3D12.X: CreatePlacedResource({}x{}, format {}, flags {:#x}) at {offset:#x}: {pc:#x} bytes on the PC, {console:#x} on the console – memory of its own ({hr:#x})",
            u64::from_le_bytes(x[0x10..0x18].try_into().unwrap()), u(0x18), u(0x20), u(0x30)
        );
    }
    (hr >= 0).then_some(hr)
}

/// `UCL_DEBUG_NO_STENCIL` / `UCL_DEBUG_NO_CULL` `=hash,…` (pixel shader dump hashes, hex):
/// pipelines with those pixel shaders draw without their stencil test / culling – diagnostics
/// for draws the fixed-function stages reject.
fn debug_pso_switch(var: &str, ps: u64) -> bool {
    ps != 0 && std::env::var(var).is_ok_and(|v| v.split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).any(|h| h == ps))
}

/// The PC description of a heap UCL adopted (ID3D12Heap::GetDesc, slot 8).
unsafe fn pc_heap_desc(heap: usize) -> Option<D3D12_HEAP_DESC> {
    if !is_adopted(heap as *mut c_void) {
        return None;
    }
    type F = unsafe extern "system" fn(*mut c_void, *mut D3D12_HEAP_DESC) -> *mut D3D12_HEAP_DESC;
    let f: F = std::mem::transmute(orig_fn(heap as *mut c_void, 8));
    let mut h = D3D12_HEAP_DESC::default();
    f(heap as *mut c_void, &mut h);
    Some(h)
}

/// The PC driver's size for a (PC) resource description (GetResourceAllocationInfo, slot 25).
unsafe fn pc_allocation_size(device: *mut c_void, d: &[u8; 0x38]) -> u64 {
    type F = unsafe extern "system" fn(*mut c_void, *mut [u64; 2], u32, u32, *const [u8; 0x38]) -> *mut [u64; 2];
    let f: F = std::mem::transmute(orig_fn(device, 25));
    let safe = super::device_x::strip_unsupported_uav_for_device(device, *d);
    let mut r = [0u64; 2];
    f(device, &mut r, 0, 1, &safe);
    r[0]
}
creator!(dev_create_placed_resource1, "CreatePlacedResource1", Kind::Resource, [a1, a2, a3, a4, a5]);
creator!(dev_create_placed_resource2, "CreatePlacedResource2", Kind::Resource, [a1, a2, a3, a4, a5, a6, a7]);
creator!(pc_create_reserved_resource, "CreateReservedResource", Kind::Resource, [a1, a2, a3]);
creator!(pc_create_reserved_resource1, "CreateReservedResource1", Kind::Resource, [a1, a2, a3, a4]);
creator!(pc_create_reserved_resource2, "CreateReservedResource2", Kind::Resource, [a1, a2, a3, a4, a5, a6]);

/// Resources made with CreateReservedResource(1), with their description: they have no heap, so
/// `res_map` asks none of them (GetHeapProperties on one is an invalid call too, debug layer
/// 901). The description guards against an address a later resource reuses without the last
/// Release having been seen.
static RESERVED: Mutex<Option<HashMap<usize, D3D12_RESOURCE_DESC>>> = Mutex::new(None);

unsafe fn desc_of(res: *mut c_void) -> Option<D3D12_RESOURCE_DESC> {
    ID3D12Resource::from_raw_borrowed(&res).map(|r| r.GetDesc())
}

pub(super) unsafe fn note_reserved(hr: HRESULT, ppv: *mut *mut c_void) -> HRESULT {
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        if let Some(d) = desc_of(*ppv) {
            RESERVED.lock().unwrap().get_or_insert_with(HashMap::new).insert(*ppv as usize, d);
        }
    }
    hr
}

unsafe fn is_reserved(res: *mut c_void) -> bool {
    let kept = RESERVED.lock().unwrap().as_ref().and_then(|m| m.get(&(res as usize)).copied());
    kept.is_some_and(|k| desc_of(res) == Some(k))
}

/// CreateReservedResource
pub(super) unsafe extern "system" fn dev_create_reserved_resource(this: *mut c_void, a1: usize, a2: usize, a3: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    reserved_3d(note_reserved(pc_create_reserved_resource(this, a1, a2, a3, riid, ppv), ppv), ppv, a2)
}

/// Unadopted native `ID3D12Device::CreateReservedResource` bypassing UCL adoption and title hooks
/// (used for hidden backing textures owned exclusively by UCL behind deferred placeholders).
pub(super) unsafe fn native_create_reserved_resource(
    dev: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
) -> Result<ID3D12Resource, HRESULT> {
    let raw = dev.as_raw();
    let mut out: *mut c_void = std::ptr::null_mut();
    let iid = &ID3D12Resource::IID as *const _ as *const GUID;
    if is_adopted_known_readable(raw) {
        type F = unsafe extern "system" fn(
            *mut c_void,
            *const D3D12_RESOURCE_DESC,
            u32,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT;
        let f: F = std::mem::transmute(orig_fn(raw, pc_slot!("ID3D12Device", "CreateReservedResource")));
        let hr = f(raw, desc, state, std::ptr::null(), iid, &mut out);
        if hr >= 0 && !out.is_null() {
            return Ok(ID3D12Resource::from_raw(out));
        }
        return Err(if hr < 0 { hr } else { windows_sys::Win32::Foundation::E_FAIL });
    }
    let mut res: Option<ID3D12Resource> = None;
    match dev.CreateReservedResource(desc, D3D12_RESOURCE_STATES(state as i32), None, &mut res) {
        Ok(()) => res.ok_or(windows_sys::Win32::Foundation::E_FAIL),
        Err(e) => Err(e.code().0),
    }
}

/// Create an adopted committed resource, opting into `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`
/// (`0x400`) when supported and eligible under Agility SDK 1.618+ / 1.621.0, and falling back
/// seamlessly without the flag if the runtime/driver returns `E_INVALIDARG`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dev_create_committed_resource_maybe_tight(
    this: *mut c_void,
    props: usize,
    heap_flags: usize,
    desc: &[u8; 0x38],
    state: usize,
    clear: usize,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if (heap_flags & (D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0 as usize)) == 0 {
        let pc_desc: D3D12_RESOURCE_DESC =
            std::ptr::read_unaligned(desc.as_ptr() as *const D3D12_RESOURCE_DESC);
        if let Some(tight_desc) = super::agility_features::tight_aligned_desc_if_eligible(&pc_desc) {
            let hr = dev_create_committed_resource(
                this,
                props,
                heap_flags,
                &tight_desc as *const _ as usize,
                state,
                clear,
                riid,
                ppv,
            );
            if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
                super::agility_features::record_tight_aligned_committed(&pc_desc);
                return hr;
            }
            if hr != E_INVALIDARG {
                return hr;
            }
            super::agility_features::record_tight_aligned_fallback();
        }
    }
    dev_create_committed_resource(this, props, heap_flags, desc.as_ptr() as usize, state, clear, riid, ppv)
}

unsafe fn native_create_committed_resource_raw(
    dev: &ID3D12Device,
    heap: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
) -> Result<ID3D12Resource, HRESULT> {
    let raw = dev.as_raw();
    let mut out: *mut c_void = std::ptr::null_mut();
    let iid = &ID3D12Resource::IID as *const _ as *const GUID;
    if is_adopted_known_readable(raw) {
        type F = unsafe extern "system" fn(
            *mut c_void,
            *const D3D12_HEAP_PROPERTIES,
            i32,
            *const D3D12_RESOURCE_DESC,
            u32,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT;
        let f: F = std::mem::transmute(orig_fn(raw, pc_slot!("ID3D12Device", "CreateCommittedResource")));
        let hr = f(raw, heap, 0, desc, state, std::ptr::null(), iid, &mut out);
        if hr >= 0 && !out.is_null() {
            super::submit_stalls::committed_made(heap as *const _ as usize, desc as *const _ as usize);
            return Ok(ID3D12Resource::from_raw(out));
        }
        return Err(if hr < 0 { hr } else { windows_sys::Win32::Foundation::E_FAIL });
    }
    let mut res: Option<ID3D12Resource> = None;
    match dev.CreateCommittedResource(heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATES(state as i32), None, &mut res) {
        Ok(()) => res.ok_or(windows_sys::Win32::Foundation::E_FAIL),
        Err(e) => Err(e.code().0),
    }
}

/// Unadopted native `ID3D12Device::CreatePlacedResource` (never runs UCL's title placement hook).
pub(super) unsafe fn native_create_placed_resource(
    dev: &ID3D12Device,
    heap_raw: usize,
    heap_offset: u64,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
) -> Result<ID3D12Resource, HRESULT> {
    let raw = dev.as_raw();
    let mut out: *mut c_void = std::ptr::null_mut();
    let iid = &ID3D12Resource::IID as *const _ as *const GUID;
    if is_adopted_known_readable(raw) {
        type F = unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const D3D12_RESOURCE_DESC,
            u32,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT;
        let f: F = std::mem::transmute(orig_fn(raw, pc_slot!("ID3D12Device", "CreatePlacedResource")));
        let hr = f(raw, heap_raw as *mut c_void, heap_offset, desc, state, std::ptr::null(), iid, &mut out);
        if hr >= 0 && !out.is_null() {
            return Ok(ID3D12Resource::from_raw(out));
        }
        return Err(if hr < 0 { hr } else { windows_sys::Win32::Foundation::E_FAIL });
    }
    let heap_ptr = heap_raw as *mut c_void;
    let Some(heap) = ID3D12Heap::from_raw_borrowed(&heap_ptr) else {
        return Err(windows_sys::Win32::Foundation::E_INVALIDARG);
    };
    let mut res: Option<ID3D12Resource> = None;
    match dev.CreatePlacedResource(heap, heap_offset, desc, D3D12_RESOURCE_STATES(state as i32), None, &mut res) {
        Ok(()) => res.ok_or(windows_sys::Win32::Foundation::E_FAIL),
        Err(e) => Err(e.code().0),
    }
}

/// Unadopted native `ID3D12Device::CreateCommittedResource` on an explicit heap (e.g. `DEFAULT`
/// or `CUSTOM(L0)` fallback when `local_budget` refuses local VRAM), applying
/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` when supported and eligible with seamless
/// `E_INVALIDARG` fallback.
pub(super) unsafe fn native_create_committed_resource_in(
    dev: &ID3D12Device,
    heap: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
) -> Result<ID3D12Resource, HRESULT> {
    if let Some(tight_desc) = super::agility_features::tight_aligned_desc_if_eligible(desc) {
        match native_create_committed_resource_raw(dev, heap, &tight_desc, state) {
            Ok(res) => {
                super::agility_features::record_tight_aligned_committed(desc);
                return Ok(res);
            }
            Err(hr) if hr == E_INVALIDARG => {
                super::agility_features::record_tight_aligned_fallback();
            }
            Err(hr) => return Err(hr),
        }
    }
    native_create_committed_resource_raw(dev, heap, desc, state)
}

/// Unadopted native `ID3D12Device::CreateCommittedResource` on `DEFAULT` heap.
#[allow(dead_code)]
pub(super) unsafe fn native_create_committed_resource(
    dev: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
) -> Result<ID3D12Resource, HRESULT> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    native_create_committed_resource_in(dev, &heap, desc, state)
}

/// Unhooked native `ID3D12Device::CreateShaderResourceView` directly into a PC CPU descriptor
/// handle (safe to call while holding `TRACKED_SRV_WRITES`).
pub(super) unsafe fn native_create_srv(
    dev: &ID3D12Device,
    res: *mut c_void,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    cpu: u64,
) {
    let desc_ptr = desc.map_or(std::ptr::null(), |d| d as *const _);
    let raw = dev.as_raw();
    if is_adopted_known_readable(raw) {
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) =
            std::mem::transmute(orig_fn(raw, 18));
        f(raw, res, desc_ptr, cpu);
        return;
    }
    let r = ID3D12Resource::from_raw_borrowed(&res);
    dev.CreateShaderResourceView(r, desc.map(|d| d as *const _), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu as usize });
}

/// CreateReservedResource1
pub(super) unsafe extern "system" fn dev_create_reserved_resource1(this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    reserved_3d(note_reserved(pc_create_reserved_resource1(this, a1, a2, a3, a4, riid, ppv), ppv), ppv, a2)
}

/// CreateReservedResource2
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn dev_create_reserved_resource2(this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize, a6: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    note_reserved(pc_create_reserved_resource2(this, a1, a2, a3, a4, a5, a6, riid, ppv), ppv)
}

fn desc_to_desc1(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    }
}

/// Try creating an adopted castable reserved resource via `ID3D12Device10::CreateReservedResource2`.
/// Returns `None` if `this` does not expose `CreateReservedResource2` (caller falls back to legacy).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dev_create_reserved_resource2_castable(
    this: *mut c_void,
    desc: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
    state: u32,
    clear: *const c_void,
    castable: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT],
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if !is_adopted(this) || !has_slot(this, "CreateReservedResource2") {
        return None;
    }
    let hr = dev_create_reserved_resource2(
        this,
        desc as *const _ as usize,
        layout.0 as u32 as usize,
        clear as usize,
        0,
        castable.len(),
        castable.as_ptr() as usize,
        riid,
        ppv,
    );
    Some(reserved_3d(hr, ppv, state as usize))
}

/// Try creating an adopted castable placed resource via `ID3D12Device10::CreatePlacedResource2`.
/// Returns `None` if `this` does not expose `CreatePlacedResource2`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dev_create_placed_resource2_castable(
    this: *mut c_void,
    heap: usize,
    offset: usize,
    desc: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
    clear: *const c_void,
    castable: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT],
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if !is_adopted(this) || !has_slot(this, "CreatePlacedResource2") {
        return None;
    }
    let desc1 = desc_to_desc1(desc);
    Some(dev_create_placed_resource2(
        this,
        heap,
        offset,
        &desc1 as *const _ as usize,
        layout.0 as u32 as usize,
        clear as usize,
        castable.len(),
        castable.as_ptr() as usize,
        riid,
        ppv,
    ))
}

/// Try creating an adopted castable committed resource via `ID3D12Device10::CreateCommittedResource3`.
/// Returns `None` if `this` does not expose `CreateCommittedResource3`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn dev_create_committed_resource3_castable(
    this: *mut c_void,
    props: &D3D12_HEAP_PROPERTIES,
    heap_flags: usize,
    desc: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
    clear: *const c_void,
    castable: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT],
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    if !is_adopted(this) || !has_slot(this, "CreateCommittedResource3") {
        return None;
    }
    let desc1 = desc_to_desc1(desc);
    Some(dev_create_committed_resource3(
        this,
        props as *const _ as usize,
        heap_flags,
        &desc1 as *const _ as usize,
        layout.0 as u32 as usize,
        clear as usize,
        0,
        castable.len(),
        castable.as_ptr() as usize,
        riid,
        ppv,
    ))
}

/// `UCL_DUMP_TARGETS`: a reserved 3D texture (UCL's own for a placed one too: that placement's
/// line follows)
unsafe fn reserved_3d(hr: HRESULT, ppv: *mut *mut c_void, state: usize) -> HRESULT {
    if hr >= 0 && super::lut3d::created_on() && !ppv.is_null() {
        super::lut3d::created("CreateReservedResource (tiles mapped by whoever made it)", *ppv, None, None, false, state as u32);
    }
    hr
}
creator!(dev_create_heap_pc, "CreateHeap", Kind::Heap, [a1]);

mod heaps;
use heaps::*;
pub(super) use heaps::title_heap_stats_for;
#[cfg(test)]
pub(super) use heaps::{forget_tracked_heap_for_test, note_tracked_heap_for_test};
creator!(dev_create_heap1_pc, "CreateHeap1", Kind::Heap, [a1, a2]);

creator!(dev_create_fence_pc, "CreateFence", Kind::Fence, [a1, a2]);

mod fences;
use fences::*;
pub(super) use fences::fence_completed;

/// End the title on purpose without leaving the process stuck in the driver: every fence it
/// created is signalled to the largest value (GPU waits on values the title would have signalled
/// later complete), the queues drain, and the process ends without running DLL detach code.
pub fn end_title(code: u32) -> ! {
    // (with every other thread suspended below, nobody could write it any more)
    super::gpu_history::wait_for_report();
    crate::shaders::pipeline_library::log_telemetry_summary();
    crate::ram_telemetry::flush_final("end_title");
    unsafe {
        // a last resort: the process ends within 15 s whatever happens below (a suspended
        // thread may hold a lock the drain needs)
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("ucl-end-watchdog".into()).spawn(move || {
            let _ = tx.send(windows_sys::Win32::System::Threading::GetCurrentThreadId());
            std::thread::sleep(std::time::Duration::from_secs(15));
            crate::eh::end_process_now(code as i32);
        });
        let watchdog = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap_or(0);
        super::depth_uav::log_native_shutdown_summary();
        super::sparse::log_shutdown_telemetry();
        super::console_list::log_shutdown_summary();
        super::list_x::log_close_failure_summary();
        super::title_textures::log_fence_wait_telemetry();
        super::bind::log_slicer_va_summary(true);
        super::pso_recipes::log_capture_failures_if_any();
        let now_ms = ordering_now_ms();
        SUBMIT_ORDER_COUNTERS.maybe_log("submit_order", now_ms, true);
        REFRESH_ORDER_COUNTERS.maybe_log("refresh_order", now_ms, true);
        crate::stall_watch::log_frame_times_summary();
        crate::log::flush();
        // the title's threads stop first: with its fences at the maximum a running title thinks
        // the GPU is done and resets command allocators the GPU still runs (game B: a device
        // hang at the end of a run)
        super::gpu_history::begin_end();
        super::deferred_queue::begin_shutdown();
        super::title_textures::begin_fence_wait_shutdown();
        suspend_other_threads(watchdog);
        for &f in FENCES.read().unwrap_or_else(|e| e.into_inner()).iter() {
            let fr = f as *mut c_void;
            if let Some(f) = ID3D12Fence::from_raw_borrowed(&fr) {
                let _ = f.Signal(u64::MAX);
            }
        }
        drain_gpu();
        let _ = super::vram::drain_fixup_pool();
        crate::log::flush();
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    std::process::abort()
}

/// Every thread of the process but this one and `keep` (UCL's end watchdog), suspended – twice
/// over: the title may start threads meanwhile.
unsafe fn suspend_other_threads(keep: u32) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, SuspendThread, THREAD_SUSPEND_RESUME};
    let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
    let mut done: Vec<u32> = Vec::with_capacity(1024);
    for _ in 0..2 {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            let tid = te.th32ThreadID;
            if te.th32OwnerProcessID == pid && tid != me && tid != keep && !done.contains(&tid) {
                let h = OpenThread(THREAD_SUSPEND_RESUME, 0, tid);
                if !h.is_null() {
                    SuspendThread(h);
                    CloseHandle(h);
                }
                if done.len() < done.capacity() {
                    done.push(tid);
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
    }
}
creator!(dev_create_query_heap, "CreateQueryHeap", Kind::QueryHeap, [a1]);
creator!(dev_create_command_signature, "CreateCommandSignature", Kind::CommandSignature, [a1, a2]);
creator!(dev_create_pipeline_library, "CreatePipelineLibrary", Kind::PipelineLibrary, [a1, a2]);
creator!(dev_create_state_object, "CreateStateObject", Kind::StateObject, [a1]);

unsafe extern "system" fn dev_create_shader_cache_session(
    this: *mut c_void,
    desc: *const D3D12_SHADER_CACHE_SESSION_DESC,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void, *const D3D12_SHADER_CACHE_SESSION_DESC, *const GUID, *mut *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "CreateShaderCacheSession")));
    let hr = f(this, desc, riid, ppv);
    if hr >= 0 {
        return hr;
    }
    let fb = super::shader_cache_session::create_fallback(this, desc, riid as *const windows::core::GUID, ppv);
    if fb >= 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::xlog_info!("D3D12.X: CreateShaderCacheSession failed on the PC runtime ({hr:#x}) – using an in-memory session");
        });
        fb
    } else {
        hr
    }
}

// ---------------------------------------------------------------------------------------
// pipeline states: capture + fallback
// ---------------------------------------------------------------------------------------

mod fallback_shaders;
use fallback_shaders::*;
pub(super) use fallback_shaders::compile;
#[cfg(test)]
pub(super) use fallback_shaders::dummy_cs_bytecode;

mod pso_builds;
use pso_builds::*;
pub use pso_builds::{driver_blob_building_count, driver_build_counts, inject_heap_window_oom, switch_form_retries};

unsafe fn shader_bytes<'a>(b: &D3D12_SHADER_BYTECODE) -> Option<&'a [u8]> {
    let (p, n) = (b.pShaderBytecode as usize, b.BytecodeLength);
    (p != 0 && n > 0 && crate::gpu::shader::readable(p, n)).then(|| std::slice::from_raw_parts(p as *const u8, n))
}

mod compile_slots;
use compile_slots::*;
pub(super) use compile_slots::{
    active_driver_compiles_summary, active_driver_cpu_progress_snapshot,
    active_fresh_driver_compile_count, big_compile_commit_free,
    cached_blob_ram_throttled, huge_pso_bytes,
    longest_active_driver_compile_ms, notify_compile_gate_priority,
    sample_active_driver_cpu_progress, thread_cpu_time_100ns,
};
#[cfg(test)]
pub(super) use compile_slots::{
    GIANT_DRIVER_COMPILE, Slots, big_compile_turn_with_priority, huge_compile_turn,
};
pub(crate) use compile_slots::piece_builds_at_once;

pub(super) mod dispatch_chain;
pub(crate) use dispatch_chain::log_counts as log_dispatch_chain_counts;
pub(crate) use dispatch_chain::scratch_creates_status_line;
pub(crate) use dispatch_chain::status_line as split_scratch_status_line;
pub(crate) use dispatch_chain::earlier_indirect_used as earlier_indirect_split_records;
pub(crate) use dispatch_chain::flush_indirect_used as flush_indirect_split_records;
pub(crate) use dispatch_chain::shutdown_indirect_used as shutdown_indirect_split_records;

/// Active `UCL_SPLIT_INDIRECT_ROUNDS` value (default `16`) for pre-run dispatch-chain screens.
#[doc(hidden)]
pub fn configured_indirect_rounds() -> u32 {
    dispatch_chain::indirect_rounds()
}

pub(super) mod remap_fallback;
pub(in crate::hle::d3d12x) mod quad_mask_variant;

/// The blobs of `COMPUTE_BLOBS`, kept on disk between runs.
///
/// `COMPUTE_BLOBS` saves the second build of a program in one run; the first build of every
/// run still goes through the driver's compiler. On an NVIDIA GPU that is 5 – 27 s for each of
/// a retail title's larger compute programs when its world loads: the title dispatches without
/// them meanwhile and is ended before all are built, so the next run starts the same compiles
/// again. A blob whose build took `KEEP` (a compute pipeline's: `COMPUTE_KEEP`) or longer is
/// written under the hash of its DXIL and its flags (`<DXIL cache>\driver\`) and read when a
/// later run has none in memory; the
/// driver refuses the blob of another driver, adapter or root signature (the file is dropped
/// and the program compiled as before). A translated graphics pipeline's blob goes under
/// `graphics_file_hash`, the passes of a two-pass one under `TwoPassBlob`'s names.
/// Off by default on AMD; `UCL_PSO_DISK_CACHE=1` forces it on, and `UCL_PSO_DISK_CACHE=0`
/// turns it off everywhere.
pub(crate) mod driver_cache;

mod driver_blobs;
use driver_blobs::*;
pub(super) use driver_blobs::reclaim_idle_driver_blobs;
pub(crate) use driver_blobs::ram_telemetry_stats as driver_blobs_ram_telemetry_stats;
pub(crate) use super::pso_standin::ram_telemetry_stats as standin_ram_telemetry_stats;
#[cfg(test)]
pub(super) use driver_blobs::graphics_blob_key;

mod graphics_pso;
use graphics_pso::*;
pub(super) use graphics_pso::{dev_create_graphics_pso, embedded_dxil_active};

mod gfx_export_audit;

// ---------------------------------------------------------------------------------------
// non-blocking pipeline creation (see `pso_async`)
// ---------------------------------------------------------------------------------------

pub(in crate::hle::d3d12x) mod compute_build_key;

mod owned_desc;
use owned_desc::*;
pub(crate) use owned_desc::{shader_key, shader_key_of_hash, shader_set_key, shaders_key};

/// A tracked graphics base and its asynchronous build can own the same stage
/// independently. The shared lookup stores only weak references. Its sweep
/// can release dead inline allocations after the final strong owner goes away.
pub(super) fn shader_blob_for_base(bytes: &[u8]) -> Arc<[u8]> {
    owned_desc::intern_shader_blob(bytes)
}

mod shader_shelf;
use shader_shelf::KeptDesc;
pub(super) use shader_shelf::{shelve_shader, unshelve_shader, ShelfRef};

mod background_builds;
use background_builds::*;

mod preparation;
use preparation::*;
pub(crate) use preparation::{
    PreparedDevice, preparation_driver_cache_scope, preparation_driver_cache_scope_for_adapter,
    prepare_device, prepare_graphics, probe_preparation_device_caps,
};
#[cfg(test)]
pub(crate) use preparation::{preparation_driver_identity, preparation_driver_identity_for_adapter};

// ---------------------------------------------------------------------------------------
// console geometry stages in two passes (MS / NGG, legacy GS): see `pso::TwoPass`
// ---------------------------------------------------------------------------------------

mod two_pass;
use two_pass::*;
pub use two_pass::{TwoPassPso, two_pass_count, two_pass_of, two_pass_of_exact};
pub(super) use two_pass::{two_pass_no_view_instancing, two_pass_views};
#[cfg(test)]
pub(super) use two_pass::register_two_pass_for_test;

/// Lets an isolated integration-test process seed the disk cache with small fixtures.
#[doc(hidden)]
pub fn force_driver_cache_fixture_retention() {
    driver_cache::force_fixture_retention();
}

/// Disk hits, rejected blobs, and successful writes in this process.
#[doc(hidden)]
pub fn driver_cache_stats() -> (u64, u64, u64) {
    driver_cache::counts()
}

/// Cumulative cached-blob load latency buckets, slow-blob hash verification, and RAM-hysteresis
/// vs hard-reclaim throttle attribution summary.
pub(super) fn driver_blob_build_summary() -> (u64, String) {
    let (blob_total, summary) = driver_cache::blob_build_summary_with_total();
    let (plib_total, plib_summary) = crate::shaders::pipeline_library::telemetry_summary();
    let total = blob_total.saturating_add(plib_total);
    let throttle = compile_slots::cached_blob_throttle_summary();
    match plib_summary {
        Some(plib) => (total, format!("{summary}; {throttle}; {plib}")),
        None => (total, format!("{summary}; {throttle}")),
    }
}

/// Cumulative driver-blob accepted / per-HRESULT refused / cold-miss telemetry summary.
pub(super) fn driver_blob_outcome_summary() -> (u64, Option<String>) {
    driver_cache::blob_outcome_summary_with_total()
}

mod streams;
use streams::*;

mod mesh_stream;
use mesh_stream::*;
pub(crate) use mesh_stream::replay_mesh_record;

mod two_pass_identity;
use two_pass_identity::Fnv64;

mod pso_fixups;
use pso_fixups::*;

#[cfg(test)]
mod pso_blend_and_tsharp_tests;

mod graphics_stream;
use graphics_stream::*;
pub(super) use graphics_stream::dev_create_pipeline_state;
pub(crate) use graphics_stream::replay_graphics_stream_record;

unsafe extern "system" fn dev_create_root_signature(this: *mut c_void, mask: u32, blob: *const c_void, len: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    crate::gpu::shader::capture("rootsig", blob as usize, len);
    type F = unsafe extern "system" fn(*mut c_void, u32, *const c_void, usize, *const GUID, *mut *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "CreateRootSignature")));
    let sanitized = if !blob.is_null() {
        super::console_list::pc_root_signature_blob(std::slice::from_raw_parts(blob as *const u8, len))
    } else {
        None
    };
    let (pc_blob, pc_len) = match sanitized.as_ref() {
        Some(b) => (b.as_ptr() as *const c_void, b.len()),
        None => (blob, len),
    };
    let mut hr = f(this, mask, pc_blob, pc_len, riid, ppv);
    if hr == E_NOINTERFACE {
        let iid = pc_iid(Kind::RootSignature);
        hr = f(this, mask, pc_blob, pc_len, &iid, ppv);
    }
    if hr < 0 && !super::title_textures::is_own_work() {
        // console root signature rejected → empty one so the title keeps going
        let desc = D3D12_ROOT_SIGNATURE_DESC { Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, ..Default::default() };
        let mut ser = None;
        if D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut ser, None).is_ok() {
            if let Some(b) = ser {
                let iid = pc_iid(Kind::RootSignature);
                let hr2 = f(this, mask, b.GetBufferPointer(), b.GetBufferSize(), &iid, ppv);
                if hr2 >= 0 {
                    let n = FALLBACK_RS.fetch_add(1, Ordering::Relaxed);
                    if n < 5 {
                        crate::xlog_warn!("D3D12.X: root signature rejected ({hr:#x}) – empty fallback (#{})", n + 1);
                    }
                    hr = hr2;
                }
            }
        }
    }
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        adopt(*ppv, Kind::RootSignature);
        if !blob.is_null() {
            super::console_list::note_root_signature(*ppv as usize, std::slice::from_raw_parts(blob as *const u8, len));
        }
    }
    hr
}

#[cfg(test)]
pub(in crate::hle::d3d12x) use views::{dev_create_srv_x, dev_create_uav_checked_x};

#[cfg(test)]
mod root_signature_tests;

// ---------------------------------------------------------------------------------------
// presentation tracking
// ---------------------------------------------------------------------------------------

/// Default RTV description for a promoted sRGB texture (`29 -> 27`, `91 -> 90`) when the title
/// passes a NULL desc or `DXGI_FORMAT_UNKNOWN`.
fn default_rtv_desc_with_format(rd: &D3D12_RESOURCE_DESC, fmt: u32) -> Option<D3D12_RENDER_TARGET_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let mut v = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT(fmt as i32), ..Default::default() };
    let slices = u32::from(rd.DepthOrArraySize);
    match rd.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if slices > 1 {
                v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                v.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices };
            } else {
                v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            match (rd.SampleDesc.Count > 1, slices > 1) {
                (true, true) => {
                    v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                    v.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV { FirstArraySlice: 0, ArraySize: slices };
                }
                (true, false) => v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS,
                (false, true) => {
                    v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                    v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_RTV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices, PlaneSlice: 0 };
                }
                (false, false) => v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D,
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
            v.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: 0, FirstWSlice: 0, WSize: slices };
        }
        _ => return None,
    }
    Some(v)
}

unsafe extern "system" fn dev_create_rtv(this: *mut c_void, res: *mut c_void, desc: *const c_void, handle: usize) {
    let _detail = crate::stall::detail_span_if(!super::title_textures::is_own_work(), crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(
        super::write_watch_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting(),
        crate::hle::api_cost::Call::ViewDescriptor,
    );
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, usize);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "CreateRenderTargetView")));
    // a view in a console-only format, of a target made R8G8B8A8, of an sRGB+UAV target
    // promoted to *_TYPELESS (`device_x::pc_resource_desc`), or of a castable alias handle
    let castable_fmt = super::vram::castable_alias_format(res as usize);
    let format_override = super::device_x::promoted_srgb_format(res as usize).or(castable_fmt);
    let held_real = super::vram::materialize_deferred(res as usize, true, super::vram::MaterializeWhy::View);
    let pc_res = held_real.as_ref().map_or(res, |r| r.as_raw());
    let rdesc_opt = ID3D12Resource::from_raw_borrowed(&pc_res).map(|r| {
        let mut d = r.GetDesc();
        if let Some(afmt) = castable_fmt {
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(afmt as i32);
        }
        d
    });
    let mut copy = (!desc.is_null()).then(|| (desc as *const D3D12_RENDER_TARGET_VIEW_DESC).read_unaligned());
    if copy.is_none() {
        if let Some(fmt) = format_override {
            copy = rdesc_opt.as_ref().and_then(|rd| default_rtv_desc_with_format(rd, fmt));
        }
    }
    if let Some(c) = copy.as_mut() {
        if c.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
            if let Some(fmt) = format_override {
                c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(fmt as i32);
            }
        }
        let rf = rdesc_opt.as_ref().map_or(0, |d| d.Format.0 as u32);
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::device_x::pc_shader_view_format(rf, c.Format.0 as u32) as i32);
    }
    let desc = copy.as_ref().map_or(desc, |c| c as *const _ as *const c_void);
    f(this, pc_res, desc, handle);
    super::target_uses::note_rtv_view(handle, res as usize, pc_res as usize);
    super::present::note_rtv(handle, res);
    if super::memory_report::tile_telemetry_enabled() && !res.is_null() {
        super::vram::note_touch(res as usize, super::vram::TOUCH_WRITE);
        if let Some((p, bytes)) = super::vram::target_va_bytes(res as usize) {
            super::sparse::note_tile_write_range(p, bytes);
        } else if let Some(p) = title_address(res as usize) {
            super::sparse::note_tile_write_range(p, 0x1_0000);
        }
    }
    if super::capture::enabled() {
        super::capture::note_view(handle, res as usize, false, (!desc.is_null()).then(|| (desc as *const [u32; 6]).read_unaligned()));
    }
    super::lut3d::wrote(res as usize, false, || {
        let v = copy.filter(|c| c.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE3D).map(|c| (c.Format.0, c.Anonymous.Texture3D));
        format!("a render target view made ({handle:#x}): {}", v.map_or("the default view".into(), |(f, t)| format!("format {f}, mip {}, depth slices {} (+{})", t.MipSlice, t.FirstWSlice, t.WSize as i32)))
    });
    if super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            let d = rdesc_opt.map(|d| (d.Width, d.Height, d.Format.0));
            crate::xlog_info!("frame trace: CreateRenderTargetView {handle:#x} → {res:p} {d:?}");
        }
    }
}

/// ClearRenderTargetView: as on the PC (`UCL_TRACE_FRAME`: the colours logged)
unsafe extern "system" fn cl_clear_rtv(this: *mut c_void, rtv: usize, color: *const [f32; 4], n: u32, rects: *const c_void) {
    super::bind::mark_rt_ds_dirty(this);
    super::submit_markers::note_op(this, super::submit_markers::OpKind::Clear);
    let _detail = crate::stall::detail_span_if(!super::title_textures::is_own_work(), crate::stall::StallKind::DetailCopy);
    let _t = crate::hle::api_cost::time_if(
        super::write_watch_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting(),
        crate::hle::api_cost::Call::ListCopy,
    );
    type F = unsafe extern "system" fn(*mut c_void, usize, *const [f32; 4], u32, *const c_void);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "ClearRenderTargetView")));
    let _c = super::capture::op(this, || Some(super::capture::clear("rtv", rtv as u64, None, color.as_ref().map_or([0; 4], |c| c.map(f32::to_bits)), 0, n)));
    if super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::xlog_info!("frame trace: ClearRenderTargetView {rtv:#x} → {:?} colour {:?}, {n} rects", super::present::rtv_resource(rtv), color.as_ref());
        }
        if let Some(r) = super::present::rtv_resource(rtv) {
            super::present::note_use(r, super::present::USE_CLEAR);
        }
    }
    if super::lut3d::on() {
        if let Some(r) = super::present::rtv_resource(rtv) {
            super::lut3d::wrote(r, false, || format!("ClearRenderTargetView {rtv:#x} to {:?}, {n} rects", color.as_ref()));
        }
    }
    super::target_uses::note_rtv_on(this, rtv, super::target_uses::By::Clear);
    f(this, rtv, color, n, rects)
}

unsafe extern "system" fn cl_om_set_render_targets(this: *mut c_void, n: u32, rtvs: *const usize, single: i32, dsv: *const usize) {
    let _detail = crate::stall::detail_span_if(!super::title_textures::is_own_work(), crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(
        super::write_watch_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting(),
        crate::hle::api_cost::Call::BindState,
    );
    type F = unsafe extern "system" fn(*mut c_void, u32, *const usize, i32, *const usize);
    super::hdr_target_scan::before_om_set_render_targets(this, n, rtvs, single);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "OMSetRenderTargets")));
    f(this, n, rtvs, single, dsv);
    super::list_x::note_render_targets(this, n, rtvs, single, dsv);
    super::target_uses::note_bound(this);
    let _ = super::capture::op(this, || Some(super::capture::targets_op(this)));
    if super::present::trace_frame() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 12 {
            let first = if n > 0 && !rtvs.is_null() { *rtvs } else { 0 };
            crate::xlog_info!("frame trace: OMSetRenderTargets({n}, first {first:#x} → {:?}, single {single}, dsv {:?})", super::present::rtv_resource(first), dsv.as_ref().copied());
        }
    }
    if n > 0 && !rtvs.is_null() {
        super::present::note_rt0(this as usize, *rtvs);
        if super::present::trace_frame() {
            for k in 0..n as usize {
                let h = if single != 0 { *rtvs + k * 32 } else { *rtvs.add(k) };
                if let Some(r) = super::present::rtv_resource(h) {
                    super::present::note_use(r, super::present::USE_RT);
                }
            }
        }
    }
}

/// Sharded lock-free epoch counters bumped whenever a native PC `SetPipelineState` executes
/// (via `bind_pipeline_exact`, `native_set_pipeline_state`, or `indirect_guard`), allowing
/// `list_x::graphics_state` to detect that hardware dynamic depth bias was reset by D3D12
/// back to the newly bound PSO's rasterizer state.
const NATIVE_PSO_EPOCH_SHARDS: usize = 1024;
static NATIVE_PSO_BIND_EPOCHS: [AtomicU64; NATIVE_PSO_EPOCH_SHARDS] =
    [const { AtomicU64::new(0) }; NATIVE_PSO_EPOCH_SHARDS];

#[inline]
fn native_pso_epoch_slot(list: *mut c_void) -> &'static AtomicU64 {
    let idx = ((list as usize).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) & (NATIVE_PSO_EPOCH_SHARDS - 1);
    &NATIVE_PSO_BIND_EPOCHS[idx]
}

#[inline]
pub(super) fn native_pso_bind_epoch(list: *mut c_void) -> u64 {
    native_pso_epoch_slot(list).load(Ordering::Acquire)
}

#[inline]
pub(super) fn note_native_pso_bind(list: *mut c_void) {
    if !list.is_null() {
        native_pso_epoch_slot(list).fetch_add(1, Ordering::Release);
    }
}

/// Bind an already-selected exact native generation without sending its raw pointer back through
/// the title-address resolver. Used by direct Dispatch after its retained bind is consumed.
pub(super) unsafe fn bind_pipeline_exact(this: *mut c_void, original: usize, raw: usize) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(orig_fn(this, slot!(this, "SetPipelineState")));
    f(this, raw as *mut c_void);
    note_native_pso_bind(this);
    super::dred::mark_pipeline(this, original, raw);
}

/// Clear native pipeline state with an already-selected raw pointer. `raw == 0` is the
/// API-specific fail-closed action for an unavailable retained identity.
pub(super) unsafe fn clear_pipeline_exact(this: *mut c_void, original: usize, raw: usize) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(orig_fn(this, slot!(this, "ClearState")));
    f(this, raw as *mut c_void);
    if original != 0 && raw != 0 {
        super::dred::mark_pipeline(this, original, raw);
    }
}

/// Native `ID3D12GraphicsCommandList::DrawInstanced` bypassing `cl_draw_instanced` re-entry
/// once `bind` has already marked UAV dirty, noted the draw op, and prepared draw state.
pub(super) unsafe fn native_draw_instanced(
    this: *mut c_void,
    vcount: u32,
    icount: u32,
    sv: u32,
    si: u32,
) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "DrawInstanced")));
    f(this, vcount, icount, sv, si);
}

/// Native `ID3D12GraphicsCommandList::DrawIndexedInstanced` bypassing `cl_draw_indexed_instanced`.
pub(super) unsafe fn native_draw_indexed_instanced(
    this: *mut c_void,
    icount: u32,
    inst: u32,
    si: u32,
    bv: i32,
    sinst: u32,
) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "DrawIndexedInstanced")));
    f(this, icount, inst, si, bv, sinst);
}

/// Native `ID3D12GraphicsCommandList::SetPipelineState` bypassing `cl_set_pipeline_state` so
/// internal helper/two-pass pipeline switches never mutate title `BindState` or `ListState`.
pub(super) unsafe fn native_set_pipeline_state(this: *mut c_void, pso: usize) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "SetPipelineState")));
    f(this, pso as *mut c_void);
    note_native_pso_bind(this);
}

/// Native `ID3D12GraphicsCommandList::ResourceBarrier` bypassing any wrapper hooks.
pub(super) unsafe fn native_resource_barrier(this: *mut c_void, barriers: &[D3D12_RESOURCE_BARRIER]) {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "ResourceBarrier")));
    f(this, barriers.len() as u32, barriers.as_ptr());
}

/// Native `ID3D12GraphicsCommandList::Dispatch` bypassing any wrapper hooks.
pub(super) unsafe fn native_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "Dispatch")));
    f(this, x, y, z);
}

/// Native `ID3D12GraphicsCommandList::SetComputeRootSignature` bypassing any wrapper hooks.
pub(super) unsafe fn native_set_compute_root_signature(this: *mut c_void, rs: usize) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "SetComputeRootSignature")));
    f(this, rs as *mut c_void);
}

/// Native `ID3D12GraphicsCommandList::SetGraphicsRootSignature` bypassing any wrapper hooks.
pub(super) unsafe fn native_set_graphics_root_signature(this: *mut c_void, rs: usize) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "SetGraphicsRootSignature")));
    f(this, rs as *mut c_void);
}

/// Native `ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView` bypassing any wrapper hooks.
pub(super) unsafe fn native_set_compute_root_uav(this: *mut c_void, slot: u32, va: u64) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u64);
    let f: F = std::mem::transmute(native_fn(
        this,
        pc_slot!("ID3D12GraphicsCommandList", "SetComputeRootUnorderedAccessView"),
    ));
    f(this, slot, va);
}

/// Native `ID3D12GraphicsCommandList::SetComputeRootShaderResourceView` bypassing any wrapper hooks.
pub(super) unsafe fn native_set_compute_root_srv(this: *mut c_void, slot: u32, va: u64) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u64);
    let f: F = std::mem::transmute(native_fn(
        this,
        pc_slot!("ID3D12GraphicsCommandList", "SetComputeRootShaderResourceView"),
    ));
    f(this, slot, va);
}

/// Native `ID3D12GraphicsCommandList::SetComputeRoot32BitConstants` bypassing any wrapper hooks.
pub(super) unsafe fn native_set_compute_root_32bit_constants(
    this: *mut c_void,
    slot: u32,
    num_values: u32,
    src_data: *const c_void,
    dest_offset: u32,
) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, *const c_void, u32);
    let f: F = std::mem::transmute(native_fn(
        this,
        pc_slot!("ID3D12GraphicsCommandList", "SetComputeRoot32BitConstants"),
    ));
    f(this, slot, num_values, src_data, dest_offset);
}

/// Native `ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView` bypassing any wrapper hooks.
pub(super) unsafe fn native_set_graphics_root_uav(this: *mut c_void, slot: u32, va: u64) {
    type F = unsafe extern "system" fn(*mut c_void, u32, u64);
    let f: F = std::mem::transmute(native_fn(
        this,
        pc_slot!("ID3D12GraphicsCommandList", "SetGraphicsRootUnorderedAccessView"),
    ));
    f(this, slot, va);
}

/// Native `ID3D12GraphicsCommandList::ExecuteIndirect` bypassing `cl_execute_indirect`.
pub(super) unsafe fn native_execute_indirect(
    this: *mut c_void,
    sig: usize,
    max_count: u32,
    args: usize,
    args_off: u64,
    count: usize,
    count_off: u64,
) {
    const INDIRECT_GRAPHICS_MASK: u16 =
        (1 << (D3D12_INDIRECT_ARGUMENT_TYPE_DRAW.0 as u16))
        | (1 << (D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED.0 as u16))
        | (1 << (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH.0 as u16));
    if (super::bind::indirect_signature(sig).arg_types() & INDIRECT_GRAPHICS_MASK) != 0 {
        super::list_x::prepare_draw(this);
    }
    type F = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList", "ExecuteIndirect")));
    f(this, sig, max_count, args, args_off, count, count_off);
}

/// Native `ID3D12GraphicsCommandList6::DispatchMesh` bypassing any wrapper hooks.
pub(super) unsafe fn native_dispatch_mesh(this: *mut c_void, x: u32, y: u32, z: u32) {
    super::list_x::prepare_draw(this);
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
    let f: F = std::mem::transmute(native_fn(this, pc_slot!("ID3D12GraphicsCommandList6", "DispatchMesh")));
    f(this, x, y, z);
}

unsafe extern "system" fn cl_set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
    super::bind::set_pipeline_state(this, pso)
}

unsafe extern "system" fn cl_execute_bundle(this: *mut c_void, bundle: *mut c_void) {
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void);
    super::list_x::on_execute_bundle(this as usize, bundle as usize);
    let f: F = std::mem::transmute(orig_fn(this, slot!(this, "ExecuteBundle")));
    f(this, bundle);
}

/// The title's markers are counted for `UCL_DRED=1`'s pipeline labels (`dred`).
unsafe extern "system" fn cl_set_marker(this: *mut c_void, metadata: u32, data: *const c_void, size: u32) {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32);
    let f: F = std::mem::transmute(orig_fn(this, slot_of(this, "SetMarker")));
    f(this, metadata, data, size);
    super::dred::title_marker(this);
}

unsafe extern "system" fn cl_clear_state(this: *mut c_void, pso: *mut c_void) {
    super::bind::clear_pipeline_state(this, pso as usize)
}

unsafe extern "system" fn cl_draw_instanced(this: *mut c_void, vcount: u32, icount: u32, sv: u32, si: u32) {
    super::bind::mark_rt_ds_dirty(this);
    super::submit_markers::note_op(this, super::submit_markers::OpKind::Draw);
    super::list_x::prepare_draw(this);
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "DrawInstanced")));
    f(this, vcount, icount, sv, si);
}

unsafe extern "system" fn cl_draw_indexed_instanced(this: *mut c_void, icount: u32, inst: u32, si: u32, bv: i32, sinst: u32) {
    super::bind::mark_rt_ds_dirty(this);
    super::submit_markers::note_op(this, super::submit_markers::OpKind::Draw);
    super::list_x::prepare_draw(this);
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "DrawIndexedInstanced")));
    f(this, icount, inst, si, bv, sinst);
}

unsafe extern "system" fn cl_copy_tiles(
    this: *mut c_void,
    tiled_resource: *mut c_void,
    tile_region_start_coordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
    tile_region_size: *const D3D12_TILE_REGION_SIZE,
    buffer: *mut c_void,
    buffer_start_offset_in_bytes: u64,
    flags: D3D12_TILE_COPY_FLAGS,
) {
    super::list_x::note_pending_direct_console_buf_write(this, buffer as usize);
    super::list_x::note_pending_direct_console_buf_write(this, tiled_resource as usize);
    super::bind::mark_uav_dirty(this);
    type F = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *const D3D12_TILED_RESOURCE_COORDINATE,
        *const D3D12_TILE_REGION_SIZE,
        *mut c_void,
        u64,
        D3D12_TILE_COPY_FLAGS,
    );
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "CopyTiles")));
    super::list_x::note_list_named_use(this as usize, buffer as usize, super::late_release::list_use::COPY);
    super::target_uses::note_on(this, tiled_resource as usize, super::target_uses::By::Tiles);
    f(this, tiled_resource, tile_region_start_coordinate, tile_region_size, buffer, buffer_start_offset_in_bytes, flags);
}

unsafe extern "system" fn cl_discard_resource(
    this: *mut c_void,
    resource: *mut c_void,
    region: *const D3D12_DISCARD_REGION,
) {
    super::bind::mark_rt_ds_dirty(this);
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_DISCARD_REGION);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "DiscardResource")));
    super::target_uses::note_on(this, resource as usize, super::target_uses::By::Discard);
    f(this, resource, region);
}

/// SOSetTargets: only noted for the zero scan (`kernelx::window_use`)
unsafe extern "system" fn cl_so_set_targets(this: *mut c_void, first: u32, n: u32, views: *const D3D12_STREAM_OUTPUT_BUFFER_VIEW) {
    if !views.is_null() && crate::hle::kernelx::window_use::on() {
        for v in std::slice::from_raw_parts(views, n as usize) {
            crate::hle::kernelx::window_use::stream_out(v.BufferLocation as usize, v.SizeInBytes as usize, v.BufferFilledSizeLocation as usize);
        }
    }
    type F = unsafe extern "system" fn(*mut c_void, u32, u32, *const D3D12_STREAM_OUTPUT_BUFFER_VIEW);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "SOSetTargets")));
    f(this, first, n, views)
}

/// BuildRaytracingAccelerationStructure: only noted for the zero scan (`kernelx::window_use`)
unsafe extern "system" fn cl_build_structure(this: *mut c_void, d: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, n: u32, info: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC) {
    if crate::hle::kernelx::window_use::on() {
        if let Some(d) = d.as_ref() {
            crate::hle::kernelx::window_use::structure(d.DestAccelerationStructureData as usize);
            crate::hle::kernelx::window_use::structure(d.ScratchAccelerationStructureData as usize);
        }
        if !info.is_null() {
            std::slice::from_raw_parts(info, n as usize).iter().for_each(|i| crate::hle::kernelx::window_use::structure(i.DestBuffer as usize));
        }
    }
    type F = unsafe extern "system" fn(*mut c_void, *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, u32, *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList4", "BuildRaytracingAccelerationStructure")));
    f(this, d, n, info)
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cl_atomic_copy_buffer_uint(
    this: *mut c_void,
    dst_buffer: *mut c_void,
    dst_offset: u64,
    src_buffer: *mut c_void,
    src_offset: u64,
    dependencies: u32,
    dependent_resources: *const *mut c_void,
    dependent_subresource_ranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
) {
    super::list_x::note_pending_direct_console_buf_write(this, dst_buffer as usize);
    super::sparse::note_buffer_use(this as usize, src_buffer as usize);
    super::bind::mark_uav_dirty(this);
    type F = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u64,
        *mut c_void,
        u64,
        u32,
        *const *mut c_void,
        *const D3D12_SUBRESOURCE_RANGE_UINT64,
    );
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList1", "AtomicCopyBufferUINT")));
    f(
        this,
        dst_buffer,
        dst_offset,
        src_buffer,
        src_offset,
        dependencies,
        dependent_resources,
        dependent_subresource_ranges,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cl_atomic_copy_buffer_uint64(
    this: *mut c_void,
    dst_buffer: *mut c_void,
    dst_offset: u64,
    src_buffer: *mut c_void,
    src_offset: u64,
    dependencies: u32,
    dependent_resources: *const *mut c_void,
    dependent_subresource_ranges: *const D3D12_SUBRESOURCE_RANGE_UINT64,
) {
    super::list_x::note_pending_direct_console_buf_write(this, dst_buffer as usize);
    super::sparse::note_buffer_use(this as usize, src_buffer as usize);
    super::bind::mark_uav_dirty(this);
    type F = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u64,
        *mut c_void,
        u64,
        u32,
        *const *mut c_void,
        *const D3D12_SUBRESOURCE_RANGE_UINT64,
    );
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList1", "AtomicCopyBufferUINT64")));
    f(
        this,
        dst_buffer,
        dst_offset,
        src_buffer,
        src_offset,
        dependencies,
        dependent_resources,
        dependent_subresource_ranges,
    );
}

thread_local! {
    static EI_NOTE_KIND: std::cell::Cell<&'static str> = const { std::cell::Cell::new("title PC call") };
}

/// Temporarily set the DRED `ExecuteIndirect` note kind used by `cl_execute_indirect` on this thread.
pub(super) fn with_ei_note_kind<R>(kind: &'static str, f: impl FnOnce() -> R) -> R {
    struct Guard(&'static str);
    impl Drop for Guard {
        fn drop(&mut self) {
            EI_NOTE_KIND.with(|k| k.set(self.0));
        }
    }
    let prev = EI_NOTE_KIND.with(|k| k.replace(kind));
    let _guard = Guard(prev);
    f()
}

/// Inner `dispatch_chain::execute_indirect` loops emit one outer `Mark::SplitPipeline` and one
/// outer `EiNote` per title EI rather than per-`(round, piece)` notes.
fn suppresses_pc_ei_note(kind: &str) -> bool {
    kind == "dispatch chain"
}

/// The slicer emits compute commands only. Avoid taking the shared signature
/// table lock for every piece of every round in an internal dispatch chain.
#[inline]
fn pc_indirect_is_compute(chain: bool, arg_types: impl FnOnce() -> u16) -> bool {
    chain || (arg_types() & (1 << (D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u16))) != 0
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn cl_execute_indirect(
    this: *mut c_void,
    sig: *mut c_void,
    max_count: u32,
    arg_buf: *mut c_void,
    arg_off: u64,
    cnt_buf: *mut c_void,
    cnt_off: u64,
) {
    let kind = EI_NOTE_KIND.with(|k| k.get());
    let chain = suppresses_pc_ei_note(kind);
    // (the title may hold the PC list and call it past `bind::execute_indirect`)
    if super::view_parts::global().is_some() && super::bind::left_out_for_parts(super::bind::indirect_signature(sig as usize), chain) {
        return;
    }
    let is_compute = pc_indirect_is_compute(chain, || super::bind::indirect_signature(sig as usize).arg_types());
    if chain {
        super::bind::mark_uav_dirty(this);
    } else {
        super::bind::mark_rt_ds_dirty(this);
    }
    if !is_compute {
        super::list_x::prepare_draw(this);
    }
    if super::submit_markers::on() && kind == "title PC call" {
        super::submit_markers::note_op(this, super::submit_markers::OpKind::ExecuteIndirect);
    }
    if super::dred::dred_ei() && !chain {
        if super::submit_markers::on() && kind == "title PC call" {
            let args_va = super::bind::buf_ref_of(arg_buf as usize, arg_off).va;
            let _ = super::submit_markers::stamp_compute_ei(
                this,
                super::submit_markers::ComputeEiMeta {
                    kind,
                    pso: 0,
                    cs_hash: 0,
                    pieces: 0,
                    rounds: 0,
                    has_whole: false,
                    max_count,
                    has_count_buf: !cnt_buf.is_null(),
                    args_va,
                },
            );
        }
        super::bind::note_pc_execute_indirect(
            this,
            kind,
            sig as usize,
            max_count,
            arg_buf as usize,
            arg_off,
            cnt_buf as usize,
            cnt_off,
        );
    }
    type F = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut c_void, u64, *mut c_void, u64);
    super::sparse::note_buffer_use(this as usize, arg_buf as usize);
    super::sparse::note_buffer_use(this as usize, cnt_buf as usize);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12GraphicsCommandList", "ExecuteIndirect")));
    f(this, sig, max_count, arg_buf, arg_off, cnt_buf, cnt_off);
}

/// The last reference: what UCL keeps by the list's address goes before the runtime frees it,
/// as a list created on another thread can get the address at once. A sharded probe lock serializes
/// concurrent Release probes on the same list so two last-but-one releases still evict and clean up
/// before native `Release` frees the heap vtable.
unsafe extern "system" fn cl_release(this: *mut c_void) -> u32 {
    // Off-path (`UCL_DEFER_UNSATISFIED_WAITS=0`): skip `title_list` tracking completely so every
    // PC list Release (including UCL's own lists) pays zero extra mutex locks.
    // Enabled path: capture the owning `(wrapper, generation)` while `this` still has refcount >= 1
    // so a concurrent post-free teardown (`n == 0 && !last`) can never touch a newer wrapper if
    // `this`'s or the wrapper's address is immediately recycled on another thread.
    let expected_wrapper = if super::deferred_queue::wrapper_teardown_on_cl_release() {
        super::title_list::peek_primary_wrapper(this as usize)
    } else {
        None
    };
    let add: RefFn = std::mem::transmute(orig_fn(this, 1));
    let f: RefFn = std::mem::transmute(orig_fn(this, 2));
    {
        let probe = CL_RELEASE_PROBE_LOCKS[super::sharded::part(this as usize, 64)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let last = add(this) == 2;
        f(this);
        if !last {
            let n = f(this);
            drop(probe);
            if n == 0 {
                if let Some((w, wrapper_gen)) = expected_wrapper {
                    super::title_list::teardown_wrapper_if_live(this as usize, w, wrapper_gen);
                }
                forget_command_list(this);
            }
            return n;
        }
        drop(probe);
    }
    // `last == true`: caller holds the sole remaining COM reference (`probe` was released before
    // `teardown_wrapper_if_live` so spare-segment Release calls cannot re-enter the same shard).
    if let Some((w, wrapper_gen)) = expected_wrapper {
        super::title_list::teardown_wrapper_if_live(this as usize, w, wrapper_gen);
    }
    forget_command_list(this);
    f(this)
}

#[cfg(test)]
pub(super) fn cl_release_ptr_for_test() -> usize {
    cl_release as usize
}

pub(super) fn forget_command_list(list: *mut c_void) {
    evict_cl_vtable_cache(list as usize);
    super::indirect_guard::forget_list(list as usize);
    super::list_x::on_release(list as usize);
    super::bind::forget(list);
    super::dred::forget_list(list);
    super::submit_markers::forget_list(list);
    crate::gpu::aftermath::forget_list(list);
}

unsafe extern "system" fn q_release(this: *mut c_void) -> u32 {
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 2));
    let n = super::queue_submit::release(this as usize, || f(this));
    #[cfg(test)]
    super::present::note_test_queue_release(this as usize);
    if n == 0 {
        super::list_x::on_queue_release(this as usize);
    } else if n == 1 {
        super::present::retire_released_queue(this as usize);
    }
    n
}

thread_local! {
    static RETAINED_ALLOC_RELEASE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn release_retained_allocator(owner: ID3D12CommandAllocator) {
    let raw = owner.as_raw() as usize;
    RETAINED_ALLOC_RELEASE.with(|active| {
        let old = active.replace(raw);
        debug_assert_eq!(old, 0);
        drop(owner);
        active.set(old);
    });
}

/// The last reference: what UCL keeps by the allocator's address goes before the runtime frees it,
/// as an allocator made on another thread can get the address at once, and the removals would hit
/// that one: without its type its Reset fails for good while a list holds it, and once the list lets
/// go, the pool gives back a reference it never had. One the pool keeps (`retain_release_probe`)
/// stays alive past this. (Two last-but-one releases at once miss each other here; the state then
/// goes after the object, as before.)
unsafe extern "system" fn alloc_release(this: *mut c_void) -> u32 {
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 2));
    if RETAINED_ALLOC_RELEASE.with(|active| active.get() == this as usize) {
        return f(this);
    }
    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(orig_fn(this, 1));
    let mut forgotten = false;
    let (n, _) = super::alloc_pool::release_with_probe(
        || { add_ref(this); },
        || f(this),
        || {
            if super::alloc_pool::retain_release_probe(this) {
                return true;
            }
            forget_allocator(this);
            forgotten = true;
            false
        },
    );
    if n == 0 && !forgotten {
        forget_allocator(this);
    }
    n
}

unsafe fn forget_allocator(this: *mut c_void) {
    dispatch_chain::allocator_reset(this as usize);
    super::alloc_pool::forget(this as usize);
    super::list_x::on_allocator_release(this as usize);
}

/// Reset the (adopted) PC allocator `raw` itself.
pub(super) unsafe fn reset_pc_allocator(raw: *mut c_void) -> HRESULT {
    type F = unsafe extern "system" fn(*mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(raw, slot!(raw, "Reset")));
    let hr = f(raw);
    if hr >= 0 {
        dispatch_chain::allocator_reset(raw as usize);
        // The GPU is done with allocations owned by this exact native backing.
        super::console_list::allocator_reset(raw);
    }
    hr
}

unsafe extern "system" fn alloc_reset(this: *mut c_void) -> HRESULT {
    let _detail = crate::stall::detail_span_if(!super::title_textures::is_own_work(), crate::stall::StallKind::DetailListLifecycle);
    let _t = crate::hle::api_cost::time_if(
        super::write_watch_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting(),
        crate::hle::api_cost::Call::ListLifecycle,
    );
    // Lists may still hold recordings on it that the title submits again (`alloc_pool`). UMA
    // follows each native backing and is released only when reset_pc_allocator resets that one.
    match super::alloc_pool::title_reset(this) {
        Some(hr) => hr,
        None => reset_pc_allocator(this),
    }
}

// ---------------------------------------------------------------------------------------
// command queue layouts
// ---------------------------------------------------------------------------------------
//
// Each console title runs on the game OS it ships with, and the D3D12 runtime there sets the
// queue's vtable. Two layouts are known, with the same D3D12 SDK version (0x20004) and the
// same slots up to ExecuteCommandLists (#10):
// * the older (game C, game A, game B): the PC's #11–#18 (SetMarker … Signal #14, Wait
//   #15, GetTimestampFrequency #16, GetClockCalibration #17, GetDesc #18), SignalX #23,
//   PresentX #30;
// * a newer one (game D): two more methods before Signal – Signal #16, Wait #17,
//   GetTimestampFrequency #18, GetClockCalibration #19, GetDesc #20, SignalX #25, PresentX #32.
// Nothing the title passes at device creation tells them apart, but its calls do: Signal and
// Wait take a fence, the older layout's #16 / #17 (GetTimestampFrequency / GetClockCalibration)
// never do. A title calling #16 / #17 with one of its fences uses the newer layout, and the
// slots that differ follow that from then on.
//
// The same runtime moves the command list's console methods too: game D records its
// texture uploads with CopyTextureRegionX at #85 (the older layout's #83; its #85 is
// SetPredicationBufferX, which dropped them – every texture stayed zero). From #85 on the
// list's console methods sit two slots later (`NEWER_LIST_SLOTS`), and from #72 on as well: a retail game
// calls Write64BitValueBottomOfPipeX at #72 and Wait64BitValueX at #74, Write32BitValueBottomOfPipeX
// at #71 (address, value, 0, 0) and ExecuteIndirect at #61 (signature, 1, argument buffer, offset,
// NULL, 0) – sent to FillMemoryWith32BitValueX, the title's indirect draws and dispatches never ran.
// So the shift starts at #59 or below; where is not known. The newer layout's #139 is a Reset with one argument more (the same
// title: (allocator, NULL, 0) on each list it takes from its pool before recording – as a stub
// the list stayed closed, the debug layer saw every call on it refused, and Close failed).

/// the title's runtime has the newer layouts (queue: two methods before Signal; command list:
/// console methods from CopyTextureRegionX on two slots later)
pub(super) static QUEUE_SHIFTED: AtomicBool = AtomicBool::new(false);

/// the title's runtime has the older queue layout: it signalled / waited on a fence at #14 / #15
/// (on the newer layout those slots are other methods)
static QUEUE_OLDER: AtomicBool = AtomicBool::new(false);

/// command list slots of the newer layout → the older layout's slot of the same method
/// (`DispatchMesh` sits at newer #129 after #126 RSSetShadingRate, #127 RSSetShadingRateImage,
/// and #128 Scarlett-only shading-rate/color struct: the older layout's #124 … #127, two slots
/// on as the other methods are).
const NEWER_LIST_SLOTS: [(usize, usize); 23] = [(61, 59), (62, 60), (63, 61), (64, 62), (65, 63), (69, 67), (70, 68), (71, 69), (72, 70), (73, 71), (74, 72), (80, 78), (83, 81), (85, 83), (86, 84), (87, 85), (90, 88), (91, 89), (92, 90), (95, 93), (96, 94), (129, 127), (139, 10)];

pub(super) unsafe fn list_device(list: *mut c_void) -> Option<ID3D12Device> {
    type F = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
    let f: F = std::mem::transmute(orig_fn(list, 7));
    let iid = pc_iid(Kind::Device);
    let mut raw: *mut c_void = std::ptr::null_mut();
    if f(list, &iid, &mut raw) >= 0 && !raw.is_null() {
        Some(ID3D12Device::from_raw(raw))
    } else {
        None
    }
}

/// The title called device method `slot`, which only runtimes with the newer layouts have (a retail game
/// records its first lists before any queue call could tell).
pub(super) fn note_newer_device_method(slot: usize) {
    if !QUEUE_OLDER.load(Ordering::Acquire) && !QUEUE_SHIFTED.swap(true, Ordering::AcqRel) {
        crate::xlog_info!("D3D12.X: the title's runtime has the newer console layouts (device method #{slot} called)");
    }
}

/// first queue slot `queue_dispatch` handles
const QUEUE_FIRST: usize = 14;

/// A title's call of queue slot `slot` (arguments as integers; Signal / Wait / SignalX /
/// PresentX / GetTimestampFrequency / GetClockCalibration / GetDesc all fit).
unsafe fn queue_dispatch(slot: usize, this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
    const PC_SIGNAL: usize = 14;
    const PC_WAIT: usize = 15;
    const PC_TIMESTAMP_FREQUENCY: usize = 16;
    const PC_CLOCK_CALIBRATION: usize = 17;
    const PC_GET_DESC: usize = 18;
    if (slot == 16 || slot == 17) && is_fence(a1) && !QUEUE_SHIFTED.swap(true, Ordering::AcqRel) {
        crate::xlog_info!("D3D12.X: the title's runtime has the newer console layouts (queue: Signal #16, PresentX #32; command list: CopyTextureRegionX #85 – a fence passed to queue #{slot})");
    }
    let shifted = QUEUE_SHIFTED.load(Ordering::Acquire);
    if (slot == 14 || slot == 15) && !shifted && is_fence(a1) {
        QUEUE_OLDER.store(true, Ordering::Release);
    }
    // the method in the older layout's numbering
    let older = if shifted && slot >= 16 { slot - 2 } else if shifted { usize::MAX } else { slot };
    let pc = |s: usize| orig_fn(this, s);
    match older {
        // Signal takes a fence: prepare outside the turn, then validate/insert atomically with it.
        14 if is_fence(a1) => loop {
            let prepared = super::title_textures::prepare_downloads(this);
            let attempt = super::queue_submit::with(this as usize, || {
                let downloads = match super::title_textures::submit_prepared_downloads(this, prepared) {
                    Ok(downloads) => downloads,
                    Err(super::title_textures::SubmitDownloadsError::Stale) => return Err(None),
                    Err(super::title_textures::SubmitDownloadsError::Failed(error)) => return Err(Some(error)),
                };
                super::list_x::break_cycles_before_title_signal(this as usize, a1, a2 as u64);
                super::title_textures::tie_downloads(a1 as *mut c_void, a2 as u64, downloads);
                // (work that waits for it may use memory committed since it was submitted)
                super::sparse::send_pending();
                let f: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(pc(PC_SIGNAL));
                let hr = super::deferred_queue::submit_signal_raw(this, a1 as *mut c_void, a2 as u64, || f(this, a1, a2));
                if hr >= 0 {
                    super::fence_x::note_queue_signal(a1, a2 as u64);
                    super::list_x::note_title_queue_signal(this as usize, a1, a2 as u64);
                }
                Ok(hr as u32 as usize)
            });
            match attempt {
                Ok(hr) => break hr,
                Err(None) => continue,
                Err(Some(error)) => {
                    crate::xlog_warn!("D3D12.X: {error}; title queue Signal not submitted");
                    break crate::util::E_FAIL as u32 as usize;
                }
            }
        },
        15 if is_fence(a1) => super::queue_submit::with(this as usize, || {
            let f: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(pc(PC_WAIT));
            let hr = super::deferred_queue::submit_wait_raw(this, a1 as *mut c_void, a2 as u64, || f(this, a1, a2));
            if hr >= 0 {
                super::fence_x::note_queue_wait(a1, a2 as u64);
                super::list_x::note_title_queue_wait(this as usize, a1, a2 as u64);
            }
            hr as u32 as usize
        }),
        16 => {
            let f: unsafe extern "system" fn(*mut c_void, usize) -> i32 = std::mem::transmute(pc(PC_TIMESTAMP_FREQUENCY));
            f(this, a1) as u32 as usize
        }
        17 => {
            let f: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(pc(PC_CLOCK_CALIBRATION));
            f(this, a1, a2) as u32 as usize
        }
        // #18 before either layout is known: the older layout's GetDesc (a 16-byte structure) or
        // the newer one's GetTimestampFrequency (a UINT64). Only the first 8 bytes of the
        // description are written (type and priority), so an 8-byte out-param is not overrun.
        18 if !shifted && !QUEUE_OLDER.load(Ordering::Acquire) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::xlog_warn!("D3D12.X: queue #18 before the title's first Signal / Wait: the queue layout is not known yet, GetDesc writes only its first 8 bytes"));
            let f: unsafe extern "system" fn(*mut c_void, usize) -> usize = std::mem::transmute(pc(PC_GET_DESC));
            let mut desc = [0u8; 16];
            f(this, desc.as_mut_ptr() as usize);
            if a1 != 0 {
                std::ptr::copy_nonoverlapping(desc.as_ptr(), a1 as *mut u8, 8);
            }
            a1
        }
        // GetDesc returns its structure through the hidden pointer, and that pointer
        18 => {
            let f: unsafe extern "system" fn(*mut c_void, usize) -> usize = std::mem::transmute(pc(PC_GET_DESC));
            f(this, a1)
        }
        23 => q_signal_x(this, a1 as *mut c_void, a2 as u64, a3 as u32) as u32 as usize,
        29 if crate::hle::kernelx::mirrors::page_mappings() => q_copy_page_mappings(a1 as u32, a2, a3, a4 as u32) as u32 as usize,
        30 => super::present::present_x(this, a1 as u32, a2 as *const u8, a3 as *const u8) as u32 as usize,
        // the newer layout's #35: ExecuteCommandListsX(count, lists, a value, flags) – a retail
        // game submits all its command lists this way (flags 3; 0 for the one it recorded at
        // start); as a stub nothing the title recorded ran on the GPU but its first two frames
        33 if shifted => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::xlog_info!("D3D12.X: queue #35 ExecuteCommandListsX ({} lists, value {a3:#x}, flags {a4:#x})", a1));
            q_execute_command_lists(this, a1 as u32, a2 as *const *mut c_void);
            0
        }
        _ => {
            // a console method not modelled: logged once, S_OK (as the stubs it replaces; frame
            // pacing on queue methods keeps working for titles without PresentX)
            static INFOS: Mutex<Vec<(usize, &'static stubs::StubInfo)>> = Mutex::new(Vec::new());
            let info = {
                let mut g = INFOS.lock().unwrap();
                match g.iter().find(|e| e.0 == slot) {
                    Some(e) => e.1,
                    None => {
                        let i = stubs::new_info(DLL, &format!("ID3D12CommandQueue::#{slot} ({} layout)", if shifted { "newer" } else { "older" }), 0);
                        i.hook.store(super::present::on_queue_console_method as usize, Ordering::Release);
                        g.push((slot, i));
                        i
                    }
                }
            };
            let _ = a4;
            stubs::record_call(info, 0);
            0
        }
    }
}

macro_rules! queue_slots {
    ($($slot:literal),*) => {
        /// the title's entry for each queue slot from `QUEUE_FIRST`
        static QUEUE_SLOTS: &[unsafe extern "system" fn(*mut c_void, usize, usize, usize, usize) -> usize] = &[$({
            unsafe extern "system" fn f(this: *mut c_void, a1: usize, a2: usize, a3: usize, a4: usize) -> usize {
                queue_dispatch($slot, this, a1, a2, a3, a4)
            }
            f
        }),*];
    };
}
queue_slots!(14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35);

/// The calls of the queue's page-mapping method recorded so far and what they did, summed, and
/// when their line was logged last.
static PAGE_MAPPINGS: Mutex<(u64, crate::hle::kernelx::mirrors::Mapped, Option<std::time::Instant>)> =
    Mutex::new((0, crate::hle::kernelx::mirrors::Mapped { mapped: 0, unmapped: 0, empty: 0, elsewhere: 0 }, None));

/// What the queue's page mappings did so far: `n` calls with the totals `t`, the last one's
/// pool, then the view pages that followed their physical page (`moved`), the textures read
/// again for a mapping changed under them (`reread`), the pages of their uploads by where they
/// were read (`pages`: `title_textures::page_counts`) and the GPU-view tiles linked again
/// (`tiles`: `sparse::page_tiles`).
fn page_mapping_line(n: u64, t: crate::hle::kernelx::mirrors::Mapped, pool: usize, pool_pages: u32, moved: u64, reread: u64, pages: [u64; 4], tiles: [u64; 2]) -> String {
    let [a, b, c, z] = pages;
    format!(
        "D3D12.X: queue CopyPageMappingsBatchX: {n} calls; GPU-view pages so far: {} mapped, {} unmapped, {} named a pool page with no page mapped there, {} elsewhere ignored (pool {pool:#x}, {pool_pages} pages of 64 KiB); {moved} moved with their physical page; textures: {reread} read again for a mapping changed under them, pages of their uploads: {a} where the mapping put the page, {b} at the CPU view's same offset, {c} at that offset never mapped, {z} unmapped; tiles: {} shown anew, {} followed their page",
        t.mapped, t.unmapped, t.empty, t.elsewhere, tiles[0], tiles[1]
    )
}

/// command queue #29 (#31 in the newer layout) `CopyPageMappingsBatchX(count, batches, pool,
/// pool pages, flags)`: the title maps pages of its memory into GPU views – a retail game the
/// pages its texture streaming fills into the GPU views its textures are in. Each GPU-view page
/// it names shows the physical page mapped at its pool page from here on
/// (`kernelx::mirrors::apply_batches`); as a stub every mapping was dropped and the view showed
/// its CPU view (#1031). S_OK always, as the stub (what the title does with it is not known);
/// the fifth argument does not reach `queue_dispatch`.
unsafe fn q_copy_page_mappings(count: u32, batches: usize, pool: usize, pool_pages: u32) -> HRESULT {
    match crate::hle::kernelx::mirrors::apply_batches(count, batches, pool, pool_pages) {
        Some(d) => {
            let mut t = PAGE_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
            t.0 += 1;
            t.1.mapped += d.mapped;
            t.1.unmapped += d.unmapped;
            t.1.empty += d.empty;
            t.1.elsewhere += d.elsewhere;
            // at the first call, at powers of two and when 10 s have passed since the last line
            let now = std::time::Instant::now();
            if t.0 == 1 || t.0.is_power_of_two() || t.2.map_or(true, |l| now.duration_since(l).as_secs() >= 10) {
                t.2 = Some(now);
                let (n, total) = (t.0, t.1);
                drop(t);
                use crate::hle::kernelx::mirrors;
                let line = page_mapping_line(n, total, pool, pool_pages, mirrors::moved_pages(), super::title_textures::rereads(), super::title_textures::page_counts(), super::sparse::page_tiles());
                crate::xlog_info!("{line}");
            }
        }
        None => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::xlog_warn!("D3D12.X: queue CopyPageMappingsBatchX({count}, {batches:#x}, {pool:#x}, {pool_pages}): a batch or range is unreadable or leaves the pool – the call is ignored"));
        }
    }
    S_OK
}

/// command queue #23 SignalX(fence, value, flush flags): Signal with the console's cache flush
/// options – the PC's Signal makes the queue's writes visible itself. (A stub that signalled
/// nothing left game B's render fences pending: its render thread waited, textures were
/// never released, and the garbage collector ended the game after 10 s.)
unsafe extern "system" fn q_signal_x(this: *mut c_void, fence: *mut c_void, value: u64, _flags: u32) -> HRESULT {
    loop {
        let prepared = super::title_textures::prepare_downloads(this);
        match super::queue_submit::with(this as usize, || q_signal_x_serialized(this, fence, value, prepared)) {
            Ok(hr) => return hr,
            Err(super::title_textures::SubmitDownloadsError::Stale) => continue,
            Err(super::title_textures::SubmitDownloadsError::Failed(error)) => {
                crate::xlog_warn!("D3D12.X: {error}; title queue SignalX not submitted");
                return crate::util::E_FAIL;
            }
        }
    }
}

unsafe fn q_signal_x_serialized(this: *mut c_void, fence: *mut c_void, value: u64, prepared: super::title_textures::PreparedDownloads) -> Result<HRESULT, super::title_textures::SubmitDownloadsError> {
    const PC_SIGNAL: usize = 14;
    let downloads = super::title_textures::submit_prepared_downloads(this, prepared)?;
    super::list_x::break_cycles_before_title_signal(this as usize, fence as usize, value);
    super::title_textures::tie_downloads(fence, value, downloads);
    // (work that waits for it may use memory committed since it was submitted)
    super::sparse::send_pending();
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> HRESULT = std::mem::transmute(orig_fn(this, PC_SIGNAL));
    let hr = super::deferred_queue::submit_signal_raw(this, fence, value, || f(this, fence, value));
    if hr >= 0 {
        super::fence_x::note_queue_signal(fence as usize, value);
        super::list_x::note_title_queue_signal(this as usize, fence as usize, value);
    }
    Ok(hr)
}

/// Shared submission handoff gate coordinating pool compaction/migration against consumers
/// between `before_execute` and native `ExecuteCommandLists`.
///
/// - `epoch` advances on every `before_execute` pass and on every consumer handoff enter/exit.
/// - `active_consumers` counts consumers currently inside a post-preparation ->
///   pre-`ExecuteCommandLists` submission handoff window.
pub(super) struct CompactionHandoffGate {
    epoch: AtomicU64,
    active_consumers: AtomicUsize,
    snapshot_ok: AtomicU64,
    snapshot_busy: AtomicU64,
}

pub(super) struct CompactionConsumerHandoffGuard<'a> {
    gate: &'a CompactionHandoffGate,
}

impl Drop for CompactionConsumerHandoffGuard<'_> {
    fn drop(&mut self) {
        self.gate.exit_raw();
    }
}

impl CompactionHandoffGate {
    pub(super) const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(1),
            active_consumers: AtomicUsize::new(0),
            snapshot_ok: AtomicU64::new(0),
            snapshot_busy: AtomicU64::new(0),
        }
    }

    /// Record that a consumer crossed `before_execute`, invalidating any earlier pre-copy
    /// drain snapshot so compaction aborts fail-closed before swapping live mappings.
    #[inline]
    pub(super) fn note_before_execute(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    #[inline]
    fn enter_raw(&self) {
        self.active_consumers.fetch_add(1, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    #[inline]
    fn exit_raw(&self) {
        self.active_consumers.fetch_sub(1, Ordering::SeqCst);
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Enter a preparation -> final `ExecuteCommandLists` consumer handoff window; holds
    /// `active_consumers > 0` and advances `epoch` on both enter and drop.
    pub(super) fn begin_consumer_handoff(&self) -> CompactionConsumerHandoffGuard<'_> {
        self.enter_raw();
        CompactionConsumerHandoffGuard { gate: self }
    }

    /// Snapshot `epoch` only when zero consumers hold an active handoff window (Dekker-ordered).
    #[inline]
    pub(super) fn try_snapshot(&self) -> Option<u64> {
        let e1 = self.epoch.load(Ordering::SeqCst);
        if self.active_consumers.load(Ordering::SeqCst) != 0 {
            self.snapshot_busy.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let e2 = self.epoch.load(Ordering::SeqCst);
        if e1 == e2 {
            self.snapshot_ok.fetch_add(1, Ordering::Relaxed);
            Some(e1)
        } else {
            self.snapshot_busy.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Diagnostic counters `(snapshot_ok, snapshot_busy)` recorded by [`try_snapshot`].
    #[inline]
    pub(super) fn snapshot_counts(&self) -> (u64, u64) {
        (
            self.snapshot_ok.load(Ordering::Relaxed),
            self.snapshot_busy.load(Ordering::Relaxed),
        )
    }

    /// Verify zero consumers crossed `before_execute` or entered a handoff window since `snap`.
    #[inline]
    pub(super) fn is_still_clean(&self, snap: u64) -> bool {
        self.active_consumers.load(Ordering::SeqCst) == 0
            && self.epoch.load(Ordering::SeqCst) == snap
    }
}

/// Production VRAM draining-pool compaction handoff gate entered across every title submission's
/// preparation -> final queue-turn `ExecuteCommandLists` window.
pub(super) static VRAM_COMPACTION_HANDOFF_GATE: CompactionHandoffGate = CompactionHandoffGate::new();

/// Number of live `vram::Pages` instances whose post-swap compaction `pages.fence` `Signal` (or
/// active-queue `Wait` + drain) failed and have not yet completed verified `Signal` + `Wait` or
/// synchronous GPU-drain recovery.
pub(super) static VRAM_COMPACTION_SYNC_UNORDERED_COUNT: AtomicUsize = AtomicUsize::new(0);

static VRAM_VERIFY_SUBMIT_FN: AtomicUsize = AtomicUsize::new(0);
static VRAM_FAILED_WAIT_COUNT: AtomicUsize = AtomicUsize::new(0);
static VRAM_FAILED_WAIT_QUEUES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

pub(super) fn register_vram_submit_verifier(f: unsafe fn(*mut c_void) -> bool) {
    VRAM_VERIFY_SUBMIT_FN.store(f as usize, Ordering::Release);
}

pub(super) fn note_vram_wait_failed(queue_key: usize) {
    let mut g = VRAM_FAILED_WAIT_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let set = g.get_or_insert_with(HashSet::new);
    if set.insert(queue_key) {
        VRAM_FAILED_WAIT_COUNT.store(set.len(), Ordering::Release);
    }
}

pub(super) fn clear_vram_wait_failed(queue_key: usize) {
    if VRAM_FAILED_WAIT_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = VRAM_FAILED_WAIT_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = g.as_mut() {
        if set.remove(&queue_key) {
            VRAM_FAILED_WAIT_COUNT.store(set.len(), Ordering::Release);
        }
    }
}

pub(super) fn has_vram_wait_failed(queue_key: usize) -> bool {
    if VRAM_FAILED_WAIT_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let g = VRAM_FAILED_WAIT_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().is_some_and(|set| set.contains(&queue_key))
}

pub(super) unsafe fn verify_vram_ordered_for_submit_in_turn(queue: *mut c_void) -> bool {
    if !super::small_tex::wait_zero_copies_raw(queue) {
        return false;
    }
    let queue_key = queue as usize;
    if VRAM_COMPACTION_SYNC_UNORDERED_COUNT.load(Ordering::Acquire) == 0
        && !has_vram_wait_failed(queue_key)
    {
        return true;
    }
    let fn_ptr = VRAM_VERIFY_SUBMIT_FN.load(Ordering::Acquire);
    if fn_ptr == 0 {
        return false;
    }
    let verify: unsafe fn(*mut c_void) -> bool = std::mem::transmute(fn_ptr);
    verify(queue)
}

static SPARSE_HANDOFF_GATES: Mutex<Option<HashMap<u64, Arc<CompactionHandoffGate>>>> = Mutex::new(None);
static SPARSE_REMAP_GEN: AtomicU64 = AtomicU64::new(1);
static SPARSE_UPLOADS_UNORDERED: AtomicBool = AtomicBool::new(false);
static SPARSE_VERIFY_SUBMIT_FN: AtomicUsize = AtomicUsize::new(0);

struct SparsePreparedHandoff {
    queue_key: usize,
    prepared_remap_gen: u64,
    prepared_val: u64,
    armed_gate: Option<Arc<CompactionHandoffGate>>,
}

thread_local! {
    static SPARSE_SUBMIT_HANDOFF_CTX: std::cell::RefCell<Option<SparsePreparedHandoff>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn sparse_handoff_gate_for(generation: u64) -> Arc<CompactionHandoffGate> {
    let mut g = SPARSE_HANDOFF_GATES.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(HashMap::new)
        .entry(generation)
        .or_insert_with(|| Arc::new(CompactionHandoffGate::new()))
        .clone()
}

pub(super) fn forget_sparse_handoff_gate(generation: u64) {
    let mut g = SPARSE_HANDOFF_GATES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = g.as_mut() {
        map.remove(&generation);
    }
}

pub(super) fn note_sparse_remap_committed() -> u64 {
    SPARSE_REMAP_GEN.fetch_add(1, Ordering::SeqCst) + 1
}

#[inline]
pub(super) fn current_sparse_remap_gen() -> u64 {
    SPARSE_REMAP_GEN.load(Ordering::SeqCst)
}

#[inline]
pub(super) fn set_sparse_uploads_unordered(unordered: bool) {
    SPARSE_UPLOADS_UNORDERED.store(unordered, Ordering::SeqCst);
}

#[inline]
pub(super) fn sparse_uploads_unordered() -> bool {
    SPARSE_UPLOADS_UNORDERED.load(Ordering::SeqCst)
}

static SPARSE_POST_HANDOFF_WAKE_FN: AtomicUsize = AtomicUsize::new(0);

pub(super) fn register_sparse_submit_verifier(f: unsafe fn(*mut c_void, u64, u64) -> bool) {
    SPARSE_VERIFY_SUBMIT_FN.store(f as usize, Ordering::Release);
}

pub(super) fn register_sparse_post_handoff_wake(f: fn()) {
    SPARSE_POST_HANDOFF_WAKE_FN.store(f as usize, Ordering::Release);
}

/// Whether the current thread is inside an active [`SparseSubmitHandoffGuard`] submission scope.
#[inline]
pub(super) fn in_sparse_submit_handoff() -> bool {
    SPARSE_SUBMIT_HANDOFF_CTX.with(|c| c.borrow().is_some())
}

#[cfg(test)]
thread_local! {
    static TEST_POST_HANDOFF_FLUSH_OBSERVER: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[inline]
fn flush_sparse_post_handoff_wake() {
    #[cfg(test)]
    {
        let handled = TEST_POST_HANDOFF_FLUSH_OBSERVER.with(|slot| {
            if let Some(f) = slot.borrow_mut().as_mut() {
                f();
                true
            } else {
                false
            }
        });
        if handled {
            return;
        }
    }
    let fn_ptr = SPARSE_POST_HANDOFF_WAKE_FN.load(Ordering::Acquire);
    if fn_ptr != 0 {
        let flush: fn() = unsafe { std::mem::transmute(fn_ptr) };
        flush();
    }
}

/// Production RAII guard covering a title submission from `sparse::before_execute` (capturing `V`)
/// through final `queue_submit::with(q)` / native `ExecuteCommandLists`.
///
/// The gate arms strictly when `sparse::before_execute` captures `V = s.value` (still under
/// `sparse::STATE`), so inline compaction during this thread's own preparation is not self-blocked,
/// while any concurrent parked migration poll is aborted fail-closed for the entire post-prepare ->
/// pre-`Execute` window and any remap that commits before final enqueue forces a covering
/// `Wait(Vnew)` (or fail-closed abort if unordered or `Wait` fails).
pub(super) struct SparseSubmitHandoffGuard {
    prev: Option<SparsePreparedHandoff>,
}

impl SparseSubmitHandoffGuard {
    pub(super) fn begin(queue_key: usize) -> Self {
        let remap_gen = SPARSE_REMAP_GEN.load(Ordering::SeqCst);
        let prev = SPARSE_SUBMIT_HANDOFF_CTX.with(|c| {
            c.borrow_mut().replace(SparsePreparedHandoff {
                queue_key,
                prepared_remap_gen: remap_gen,
                prepared_val: 0,
                armed_gate: None,
            })
        });
        Self { prev }
    }
}

impl Drop for SparseSubmitHandoffGuard {
    fn drop(&mut self) {
        let is_outermost = self.prev.is_none();
        let cur = SPARSE_SUBMIT_HANDOFF_CTX.with(|c| {
            std::mem::replace(&mut *c.borrow_mut(), self.prev.take())
        });
        if let Some(gate) = cur.and_then(|h| h.armed_gate) {
            gate.exit_raw();
        }
        if is_outermost {
            flush_sparse_post_handoff_wake();
        }
    }
}

pub(super) fn note_sparse_prepared_for_submit(
    queue_key: usize,
    gate: Arc<CompactionHandoffGate>,
    remap_gen: u64,
    val: u64,
) {
    let mut old_gate: Option<Arc<CompactionHandoffGate>> = None;
    let mut standalone_gate: Option<Arc<CompactionHandoffGate>> = None;
    SPARSE_SUBMIT_HANDOFF_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        match borrow.as_mut() {
            Some(h) if h.queue_key == queue_key => {
                h.prepared_remap_gen = remap_gen;
                h.prepared_val = val;
                match h.armed_gate.as_ref() {
                    None => {
                        gate.enter_raw();
                        h.armed_gate = Some(gate);
                    }
                    Some(existing) if Arc::ptr_eq(existing, &gate) => {
                        existing.note_before_execute();
                    }
                    Some(_) => {
                        gate.enter_raw();
                        old_gate = h.armed_gate.replace(gate);
                    }
                }
            }
            _ => {
                standalone_gate = Some(gate);
            }
        }
    });
    if let Some(old) = old_gate {
        old.exit_raw();
    }
    if let Some(gate) = standalone_gate {
        gate.note_before_execute();
    }
}

pub(super) fn disarm_sparse_prepared_for_submit(queue_key: usize) {
    let old_gate = SPARSE_SUBMIT_HANDOFF_CTX.with(|c| {
        let mut borrow = c.borrow_mut();
        match borrow.as_mut() {
            Some(h) if h.queue_key == queue_key => h.armed_gate.take(),
            _ => None,
        }
    });
    if let Some(gate) = old_gate {
        gate.exit_raw();
    }
}

pub(super) fn update_sparse_prepared_for_submit(queue_key: usize, remap_gen: u64, val: u64) {
    SPARSE_SUBMIT_HANDOFF_CTX.with(|c| {
        if let Some(h) = c.borrow_mut().as_mut().filter(|h| h.queue_key == queue_key) {
            h.prepared_remap_gen = remap_gen;
            h.prepared_val = val;
        }
    });
}

pub(super) unsafe fn verify_sparse_ordered_for_submit_in_turn(queue: *mut c_void) -> bool {
    let queue_key = queue as usize;
    let unordered = SPARSE_UPLOADS_UNORDERED.load(Ordering::SeqCst);
    let (prepared_remap_gen, prepared_val, needs_check) = SPARSE_SUBMIT_HANDOFF_CTX.with(|c| {
        match c.borrow().as_ref() {
            Some(h) if h.queue_key == queue_key && h.armed_gate.is_some() => {
                let gen_changed = SPARSE_REMAP_GEN.load(Ordering::SeqCst) != h.prepared_remap_gen;
                (h.prepared_remap_gen, h.prepared_val, unordered || gen_changed)
            }
            _ => (0, 0, unordered),
        }
    });
    if !needs_check {
        return true;
    }
    let fn_ptr = SPARSE_VERIFY_SUBMIT_FN.load(Ordering::Acquire);
    if fn_ptr == 0 {
        return false;
    }
    let verify: unsafe fn(*mut c_void, u64, u64) -> bool = std::mem::transmute(fn_ptr);
    verify(queue, prepared_remap_gen, prepared_val)
}

/// Production RAII bundle entered around `prepare_title_submission_with_writes` and held across
/// every chunk's final `queue_submit::with` -> native `ExecuteCommandLists` turn (shared by both
/// `q_execute_command_lists` and `list_x::kickoff_x`).
///
/// Field declaration order matches reverse-enter drop order: `_tracked_write_guard` drops first,
/// then the two handoff gates are left (`TitleHandoff`).
pub(super) struct GuardedTitleSubmission {
    _tracked_write_guard: Option<super::sparse::TrackedWriteGuard>,
    handoff: Option<TitleHandoff>,
}

/// Both handoff gates, entered. The VRAM one is left first; the sparse one then flushes any latched
/// post-handoff maintenance wake, strictly AFTER both gates have been released.
struct TitleHandoff {
    _vram: CompactionConsumerHandoffGuard<'static>,
    _sparse: SparseSubmitHandoffGuard,
}

impl TitleHandoff {
    fn enter(queue_key: usize) -> Self {
        // (in this order: should the second fail, the first is left after it)
        let sparse = SparseSubmitHandoffGuard::begin(queue_key);
        let vram = VRAM_COMPACTION_HANDOFF_GATE.begin_consumer_handoff();
        Self { _vram: vram, _sparse: sparse }
    }
}

impl GuardedTitleSubmission {
    /// `wait` with both handoff gates left, between two pieces of the submit: the memory it waits
    /// for may come from compaction, which stands still while a submit is inside them. The tracked
    /// writes stay guarded. What was prepared before does not hold any more: the pieces that are
    /// left have to be prepared again before they go out.
    pub(super) fn outside_handoff<R>(&mut self, queue_key: usize, wait: impl FnOnce() -> R) -> R {
        drop(self.handoff.take());
        let r = wait();
        self.handoff = Some(TitleHandoff::enter(queue_key));
        r
    }
}

#[cfg(test)]
impl GuardedTitleSubmission {
    pub(super) fn track(&mut self, writes: Option<super::sparse::TrackedWriteGuard>) {
        self._tracked_write_guard = writes;
    }
}

/// Whether compaction could start now: no submit is between its preparation and its lists.
#[cfg(test)]
pub(super) fn handoffs_free() -> bool {
    let sparse: Vec<_> = SPARSE_HANDOFF_GATES.lock().unwrap().iter().flat_map(|m| m.values().cloned()).collect();
    VRAM_COMPACTION_HANDOFF_GATE.try_snapshot().is_some() && sparse.iter().all(|g| g.try_snapshot().is_some())
}

/// Enter BOTH production compaction/migration handoff guards (`SparseSubmitHandoffGuard` and
/// `VRAM_COMPACTION_HANDOFF_GATE`) strictly BEFORE `prepare_title_submission_with_writes`,
/// returning a [`GuardedTitleSubmission`] to hold across every chunk submission of the call.
///
/// Should preparation unwind before `GuardedTitleSubmission` is constructed, `TitleHandoff` still
/// releases `VRAM_COMPACTION_HANDOFF_GATE` before `SparseSubmitHandoffGuard::drop` flushes the
/// wake latch.
pub(super) unsafe fn begin_guarded_title_submission(
    queue: *mut c_void,
    lists: &[*mut c_void],
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
) -> GuardedTitleSubmission {
    begin_guarded_title_submission_with_texture_writes(queue, lists, tracked_writes, tracked_reads, &[])
}

pub(super) unsafe fn begin_guarded_title_submission_with_texture_writes(
    queue: *mut c_void,
    lists: &[*mut c_void],
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
    texture_writes: &[super::title_textures::GpuWrite],
) -> GuardedTitleSubmission {
    let mut owed_allow_no_memory = true;
    loop {
        let handoff = TitleHandoff::enter(queue as usize);
        let mut owed_no_memory = false;
        if let Some(tracked_write_guard) = prepare_title_submission_with_writes_and_owed(
            queue,
            lists,
            tracked_writes,
            tracked_reads,
            texture_writes,
            owed_allow_no_memory,
            &mut owed_no_memory,
        ) {
            return GuardedTitleSubmission { _tracked_write_guard: tracked_write_guard, handoff: Some(handoff) };
        }
        // (memory may come from what others do meanwhile: neither gate is held for the wait)
        drop(handoff);
        if owed_no_memory {
            owed_allow_no_memory = false;
            super::late_release::drain_known(true);
            continue;
        }
        if !super::sparse::wait_for_due() {
            stop_if_device_removed();
            stop_before_submission(NO_TILE_MEMORY);
        }
    }
}

pub(super) const NO_TILE_MEMORY: &str = "no memory for a buffer or a tile that the submitted lists write";

/// Injectable test wrapper sharing the exact [`GuardedTitleSubmission`] RAII guard setup (both
/// `SparseSubmitHandoffGuard` and `VRAM_COMPACTION_HANDOFF_GATE`) around a custom prepare step.
#[cfg(test)]
pub(super) fn begin_guarded_title_submission_with<R>(
    queue_key: usize,
    prepare: impl FnOnce() -> R,
) -> (GuardedTitleSubmission, R) {
    let handoff = TitleHandoff::enter(queue_key);
    let prepared = prepare();
    (GuardedTitleSubmission { _tracked_write_guard: None, handoff: Some(handoff) }, prepared)
}

/// Which final queue-turn ordering verifier failed before executing a title submission chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SubmitOrderingFailure {
    Vram,
    Sparse,
}

/// Bounded retries attempted for a single unexecuted title chunk when final queue-turn VRAM or
/// sparse ordering verification fails on a live device before failing closed.
pub(super) const SUBMIT_ORDERING_MAX_RETRIES: usize = 3;

/// Per-interval snapshot of bounded ordering-verification retry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OrderRetrySnapshot {
    pub(super) initial_ok: u64,
    pub(super) retry_1: u64,
    pub(super) retry_2: u64,
    pub(super) retry_3: u64,
    pub(super) stops: u64,
}

impl OrderRetrySnapshot {
    #[inline]
    pub(super) fn any_retry_or_stop(self) -> bool {
        self.retry_1 != 0 || self.retry_2 != 0 || self.retry_3 != 0 || self.stops != 0
    }
}

/// Lock-free per-interval counters (`AtomicU64` + `swap(0, Ordering::Relaxed)`) tracking bounded
/// ordering-verification retries separately for `submit_order` (`real.rs`) and `refresh_order`
/// (`title_textures/refresh_passes.rs`).
pub(super) struct OrderRetryCounters {
    initial_ok: AtomicU64,
    retry_1: AtomicU64,
    retry_2: AtomicU64,
    retry_3: AtomicU64,
    stops: AtomicU64,
    calls_since_log: AtomicU64,
    last_log_ms: AtomicU64,
}

impl OrderRetryCounters {
    const INTERVAL_CALLS: u64 = 1024;
    const INTERVAL_MS: u64 = 10_000;

    pub(super) const fn new() -> Self {
        Self {
            initial_ok: AtomicU64::new(0),
            retry_1: AtomicU64::new(0),
            retry_2: AtomicU64::new(0),
            retry_3: AtomicU64::new(0),
            stops: AtomicU64::new(0),
            calls_since_log: AtomicU64::new(0),
            last_log_ms: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(super) fn record_ok(&self, retries: usize) {
        match retries {
            0 => self.initial_ok.fetch_add(1, Ordering::Relaxed),
            1 => self.retry_1.fetch_add(1, Ordering::Relaxed),
            2 => self.retry_2.fetch_add(1, Ordering::Relaxed),
            _ => self.retry_3.fetch_add(1, Ordering::Relaxed),
        };
    }

    #[inline]
    pub(super) fn record_stop(&self) {
        self.stops.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn take_interval(&self) -> OrderRetrySnapshot {
        OrderRetrySnapshot {
            initial_ok: self.initial_ok.swap(0, Ordering::Relaxed),
            retry_1: self.retry_1.swap(0, Ordering::Relaxed),
            retry_2: self.retry_2.swap(0, Ordering::Relaxed),
            retry_3: self.retry_3.swap(0, Ordering::Relaxed),
            stops: self.stops.swap(0, Ordering::Relaxed),
        }
    }

    pub(super) fn poll_interval(&self, now_ms: u64, force: bool) -> Option<OrderRetrySnapshot> {
        let calls = self.calls_since_log.fetch_add(1, Ordering::Relaxed) + 1;
        let last = self.last_log_ms.load(Ordering::Relaxed);
        if last == 0 {
            let _ = self.last_log_ms.compare_exchange(0, now_ms, Ordering::Relaxed, Ordering::Relaxed);
        }
        let due = force
            || calls >= Self::INTERVAL_CALLS
            || (last != 0 && now_ms.saturating_sub(last) >= Self::INTERVAL_MS);
        if !due {
            return None;
        }
        if force {
            self.last_log_ms.store(now_ms, Ordering::Relaxed);
            self.calls_since_log.store(0, Ordering::Relaxed);
        } else {
            let cur_last = self.last_log_ms.load(Ordering::Relaxed);
            if cur_last != now_ms
                && self
                    .last_log_ms
                    .compare_exchange(cur_last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                return None;
            }
            if calls >= Self::INTERVAL_CALLS {
                if self.calls_since_log.swap(0, Ordering::Relaxed) < Self::INTERVAL_CALLS {
                    return None;
                }
            } else {
                self.calls_since_log.store(0, Ordering::Relaxed);
            }
        }
        let snap = self.take_interval();
        snap.any_retry_or_stop().then_some(snap)
    }

    pub(super) fn maybe_log(&self, label: &str, now_ms: u64, force: bool) {
        if let Some(snap) = self.poll_interval(now_ms, force) {
            crate::xlog_info!(
                "D3D12.X: {label} ordering retries (interval): initial_ok={} retry_1={} retry_2={} retry_3={} stops={}",
                snap.initial_ok,
                snap.retry_1,
                snap.retry_2,
                snap.retry_3,
                snap.stops,
            );
        }
    }
}

static SUBMIT_ORDER_COUNTERS: OrderRetryCounters = OrderRetryCounters::new();
pub(super) static REFRESH_ORDER_COUNTERS: OrderRetryCounters = OrderRetryCounters::new();

fn ordering_now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Bounded retry driver for one unexecuted submission chunk.
///
/// `try_in_turn` runs VRAM + sparse ordering verification strictly inside `queue_submit::with`
/// BEFORE executing the chunk. When verification returns `Err(kind)`, `queue_submit` has already
/// been released and the chunk has NOT executed; on a live device (`!is_device_removed()`), this
/// helper yields and retries this exact unexecuted chunk up to `max_retries` times without ever
/// double-executing any already-submitted chunk.
pub(super) fn run_ordered_chunk_with_retries<T>(
    max_retries: usize,
    mut try_in_turn: impl FnMut() -> Result<T, SubmitOrderingFailure>,
    mut is_device_removed: impl FnMut() -> bool,
    mut on_retry_yield: impl FnMut(),
) -> Result<T, SubmitOrderingFailure> {
    let mut retries = 0usize;
    loop {
        match try_in_turn() {
            Ok(v) => return Ok(v),
            Err(kind) => {
                if is_device_removed() || retries >= max_retries {
                    return Err(kind);
                }
                retries += 1;
                on_retry_yield();
            }
        }
    }
}

/// Shared final queue-turn verification + bounded retry helper used by `q_execute_command_lists`,
/// `list_x::kickoff_x` (both prior-split and current chunks), and unit tests.
#[allow(clippy::too_many_arguments)]
pub(super) fn submit_ordered_in_queue_turn_with<T>(
    queue_key: usize,
    max_retries: usize,
    mut verify_vram: impl FnMut() -> bool,
    mut verify_sparse: impl FnMut() -> bool,
    is_device_removed: impl FnMut() -> bool,
    mut on_retry_yield: impl FnMut(),
    mut submit_in_turn: impl FnMut() -> T,
) -> Result<T, SubmitOrderingFailure> {
    let mut retries = 0usize;
    let res = run_ordered_chunk_with_retries(
        max_retries,
        || {
            super::queue_submit::with(queue_key, || {
                if !verify_vram() {
                    return Err(SubmitOrderingFailure::Vram);
                }
                if !verify_sparse() {
                    return Err(SubmitOrderingFailure::Sparse);
                }
                Ok(submit_in_turn())
            })
        },
        is_device_removed,
        || {
            retries += 1;
            on_retry_yield();
        },
    );
    match &res {
        Ok(_) => SUBMIT_ORDER_COUNTERS.record_ok(retries),
        Err(_) => SUBMIT_ORDER_COUNTERS.record_stop(),
    }
    SUBMIT_ORDER_COUNTERS.maybe_log("submit_order", ordering_now_ms(), res.is_err());
    res
}

/// Non-stopping check for device removal (safe inside bounded submission retry loops before outer
/// locks and handoff guards are dropped).
pub(super) unsafe fn device_is_removed_nonstopping() -> bool {
    let raw = device_raw();
    ID3D12Device::from_raw_borrowed(&raw).is_some_and(|dev| dev.GetDeviceRemovedReason().is_err())
}

/// Explicit fail-closed stop when a chunk's final queue-turn VRAM or sparse ordering verification
/// still fails after bounded retries. MUST be called strictly AFTER releasing `queue_submit`,
/// `with_title_queue_fifo`, and [`GuardedTitleSubmission`].
pub(super) unsafe fn stop_on_submit_ordering_failure(
    queue: *mut c_void,
    failure: SubmitOrderingFailure,
) -> ! {
    stop_if_device_removed();
    let what = match failure {
        SubmitOrderingFailure::Vram => "VRAM tile mapping sync",
        SubmitOrderingFailure::Sparse => "sparse tile remap sync",
    };
    let message = format!(
        "D3D12.X: {what} remained unordered or covering queue Wait failed after {} bounded retries on queue {:#x} – the title is stopped before executing an unordered chunk",
        SUBMIT_ORDERING_MAX_RETRIES,
        queue as usize,
    );
    crate::xlog_error!("{message}");
    crate::report::write_final(Some(message));
    end_title(0x8000_4005);
}

unsafe extern "system" fn q_execute_command_lists(this: *mut c_void, n: u32, lists: *const *mut c_void) {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    let f: F = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12CommandQueue", "ExecuteCommandLists")));
    // Internal UCL submits (`sparse` uploads/readbacks, `title_textures` uploads, tile zeroing)
    // run inside `own_work()` — sometimes while holding internal locks (`sparse::STATE`,
    // `vram::PAGES`). Forwarding them through the native slot, in the queue's ordered turn, skips
    // `present::note_execute`, keeping internal queues out of `present::QUEUES`.
    if n == 0 || lists.is_null() || super::title_textures::is_own_work() {
        super::queue_submit::with(this as usize, || {
            if n > 0 && !lists.is_null() {
                let slice = std::slice::from_raw_parts(lists, n as usize);
                super::deferred_queue::submit_execute_raw(this, slice, || {
                    super::submit_stalls::timed(super::submit_stalls::Kind::Own, || f(this, n, lists));
                });
            } else if !super::deferred_queue::is_queue_held(this as usize) {
                f(this, n, lists);
            }
        });
        stop_if_device_removed();
        return;
    }
    // Track queues made through adopted native CreateCommandQueue before lists are prepared, so
    // any completion snapshot taken before note_execute already covers this submission's queue.
    super::present::track_queue(this as usize);
    super::gpu_awake::note_activity();
    super::capture::submit(this, std::slice::from_raw_parts(lists, n as usize));
    crate::stall::note_submitter();
    crate::hle::thread_priority::boost_title_record_thread();
    // from here to the end: UCL's uploads and tile mappings before the lists, then the driver's
    // own work in the submission. Where that takes long, it is not the title's time
    // (`pso_async::title_held`)
    let _in_pc = super::pso_async::pc_call();
    // (not while a stop for a driver error is being handled: `watch`)
    super::gpu_watchdog::wait_while_held();
    let submit_span = super::barrier_stats::begin_submit_span();
    let submit_t0 = submit_span.started();
    let mut preparation_stall = crate::stall::span(crate::stall::StallKind::SubmitPreparation);
    // (the dispatches title lists put off to the submit are recorded in the loop below, before
    // `prepare_title_submission`: the GPU-view tiles they ask for are mapped by its refresh)
    let title_lists = std::slice::from_raw_parts(lists, n as usize);
    // console-shaped lists run as the PC lists they were translated into (split title lists expand
    // into all of their recorded PC segments in exact chronological order)
    let mut mapped: Vec<*mut c_void> = Vec::with_capacity(n as usize);
    for &l in title_lists {
        if let Some(pc) = super::console_list::pc_list(l) {
            mapped.push(pc);
        } else {
            // Deferred recording can wait for a pipeline. Keep that time solely in PipelineWait.
            drop(preparation_stall);
            let t_defer = std::time::Instant::now();
            super::list_x::record_deferred(l);
            super::barrier_stats::note_submit_defer_pso(t_defer.elapsed());
            preparation_stall = crate::stall::span(crate::stall::StallKind::SubmitPreparation);
            if !super::title_list::push_segments(l, &mut mapped) {
                mapped.push(l);
            }
        }
    }
    if super::list_x::any_recording_poisoned(&mapped) {
        crate::xlog_warn!("D3D12.X: ExecuteCommandLists rejected a poisoned physical recording");
        return;
    }
    let plan = super::list_x::submission_plan(&mapped);
    let tracked_writes = plan.sparse_write_ranges();
    let tracked_reads = plan.sparse_read_ranges();
    let max_resubmit_wait = super::alloc_pool::resubmit_max_wait();
    let mut chunks = 0usize;
    let mut gate = super::alloc_pool::SubmissionGate::default();
    let mut submitted = Vec::with_capacity(mapped.len());
    let mut fatal_ordering_failure: Option<SubmitOrderingFailure> = None;
    let track_shared_view_epochs = super::vram::srv_tracking_enabled();
    let t_exec_cell = std::cell::Cell::new(std::time::Instant::now());

    let mut run_submission = |preparation_stall: &mut Option<crate::stall::Span<'static>>| {
        let mut pre_session = super::alloc_pool::ResubmitSession::default();
        let mut pre_wait_remaining = max_resubmit_wait;
        let pre_wait_time = std::cell::Cell::new(std::time::Duration::ZERO);
        // For unsplit submissions with tracked sparse writes, drain any in-flight prior submission
        // BEFORE `prepare_title_submission_with_writes` acquires `_tracked_write_guard`, so
        // `_tracked_write_guard` is never held across multi-second resubmit waits.
        if !plan.has_waits() && !tracked_writes.is_empty() {
            let (pre_outcome, rem) = super::alloc_pool::prewait_resubmit_unlocked(
                this,
                &mapped,
                &mut pre_session,
                max_resubmit_wait,
                &pre_wait_time,
            );
            pre_wait_remaining = rem;
            if pre_outcome == super::alloc_pool::ResubmitWaitOutcome::Removed {
                let pw = pre_wait_time.get();
                super::submit_cost::previous(pw);
                super::barrier_stats::note_submit_prev_wait(pw);
                drop(preparation_stall.take());
                return;
            }
        }
        // Enter production compaction/migration handoff guards across the entire preparation ->
        // final queue-turn `ExecuteCommandLists` window so neither VRAM draining-pool compaction
        // nor sparse parked pool migration can swap live mappings out from under an in-flight
        // prepared submission (textures in title memory the CPU wrote since are uploaded first).
        let _due = wait_for_memory_or_stop(title_lists.iter().chain(&mapped));
        super::target_uses::recheck_lists_before_submit(mapped.iter().copied());
        let tex_writes = plan.all_texture_writes();
        let mut guarded_submit = begin_guarded_title_submission_with_texture_writes(
            this,
            title_lists,
            &tracked_writes,
            &tracked_reads,
            &tex_writes,
        );
        super::unbound_write_check::check_submission(&mapped);
        super::list_x::note_queue_for_lists(this as usize, &mapped);
        super::gpu_profile::note_queue(this);
        let t_exec = std::time::Instant::now();
        t_exec_cell.set(t_exec);
        super::submit_cost::call(t_exec - submit_t0);
        drop(preparation_stall.take());
        let mut first_chunk = true;
        let again = |done: &[*mut c_void], left: &[*mut c_void], writes: &[(usize, usize)]| super::list_x::mapped_after_wait(this, done, left, writes, Some(&mut guarded_submit));
        let _ = super::list_x::execute_submission_plan_until_failure_on(this, &plan, again, |chunk| {
            let lists = chunk.lists();
            let prev_wait = std::cell::Cell::new(if first_chunk {
                pre_wait_time.replace(std::time::Duration::ZERO)
            } else {
                std::time::Duration::ZERO
            });
            let chunk_max_wait = if first_chunk { pre_wait_remaining } else { max_resubmit_wait };
            let mut local_session = if first_chunk {
                std::mem::take(&mut pre_session)
            } else {
                super::alloc_pool::ResubmitSession::default()
            };
            first_chunk = false;
            let res = super::alloc_pool::with_title_queue_fifo(this as usize, || {
                super::alloc_pool::run_resubmit_gated_chunk_with(
                    &mut gate,
                    &mut local_session,
                    chunk_max_wait,
                    |gate, resubmit| {
                        match submit_ordered_in_queue_turn_with(
                            this as usize,
                            SUBMIT_ORDERING_MAX_RETRIES,
                            || verify_vram_ordered_for_submit_in_turn(this),
                            || verify_sparse_ordered_for_submit_in_turn(this),
                            || device_is_removed_nonstopping(),
                            std::thread::yield_now,
                            || {
                                match super::list_x::submit_title_chunk_gated(
                                    gate,
                                    this,
                                    lists,
                                    track_shared_view_epochs && chunk.uses_shared_view_heap(),
                                    chunk.has_native_generations(),
                                    chunk.native_generations(),
                                    chunk.has_depth_uav_retained(),
                                    chunk.depth_uav_retained(),
                                    || {
                                        // Non-blocking check inside the queue lease: never sleep or wait on a
                                        // GPU fence while holding `queue_submit(this)` or `alloc_pool::STATE`.
                                        let t = std::time::Instant::now();
                                        let outcome = super::alloc_pool::check_resubmit_ready(this, lists, resubmit);
                                        prev_wait.set(prev_wait.get() + t.elapsed());
                                        outcome
                                    },
                                    |exec_lists| {
                                        let started = std::time::Instant::now();
                                        {
                                            let _in_driver = super::gpu_watchdog::in_driver(super::gpu_watchdog::Call::Execute);
                                            super::deferred_queue::submit_execute_raw(this, exec_lists, || {
                                                super::submit_stalls::timed(super::submit_stalls::Kind::Title, || {
                                                    f(this, exec_lists.len() as u32, exec_lists.as_ptr());
                                                });
                                            });
                                        }
                                        let took = started.elapsed();
                                        super::submit_cost::driver(took);
                                        super::barrier_stats::note_submit_exec(took);
                                        if gpu_timing_on() {
                                            note_submission_timing(took, lists.len(), this);
                                        }
                                    },
                                ) {
                                    super::alloc_pool::ResubmitWaitOutcome::Ready => {
                                        super::gpu_times::executed(this, lists);
                                        super::tiny_uav_probe::executed(this, lists);
                                        super::hdr_target_scan::executed(this, lists);
                                        chunks += 1;
                                        submitted.extend_from_slice(lists);
                                        super::list_x::copy_scratch_submitted(this, lists);
                                        super::list_x::on_lists_submitted(lists);
                                        let effects = chunk.submit_effects(this);
                                        super::list_x::note_submitted(this);
                                        (super::alloc_pool::ResubmitWaitOutcome::Ready, effects)
                                    }
                                    other => (other, None),
                                }
                            },
                        ) {
                            Ok(res) => res,
                            Err(kind) => {
                                fatal_ordering_failure = Some(kind);
                                (super::alloc_pool::ResubmitWaitOutcome::Removed, None)
                            }
                        }
                    },
                    |resubmit, remaining| {
                        // Strictly outside `queue_submit(this)` and `alloc_pool::STATE`: wait in bounded
                        // slices up to `remaining` until prior GPU work and armed submit pins finish.
                        let t = std::time::Instant::now();
                        let outcome = super::alloc_pool::wait_for_previous_submits_capped(lists, resubmit, remaining);
                        prev_wait.set(prev_wait.get() + t.elapsed());
                        outcome
                    },
                    std::thread::yield_now,
                    |waited| {
                        super::alloc_pool::log_resubmit_max_wait_abort(this, lists, waited, chunk_max_wait);
                    },
                )
            });
            let pw = prev_wait.get();
            super::submit_cost::previous(pw);
            super::barrier_stats::note_submit_prev_wait(pw);
            res
        });
    };

    if !plan.has_waits() {
        // Hold the per-queue title-only FIFO mutex across pre-wait + prepare + single chunk so
        // concurrent same-queue title submits cannot jump ahead during unlocked resubmit waits
        // while internal `queue_submit` callers remain completely unblocked.
        super::alloc_pool::with_title_queue_fifo(this as usize, || {
            run_submission(&mut preparation_stall);
        });
    } else {
        run_submission(&mut preparation_stall);
    }
    let t_exec = t_exec_cell.get();
    let t_end = std::time::Instant::now();
    super::submit_cost::exec(t_end - t_exec);
    super::alloc_pool::note_execute_call(chunks);
    #[cfg(test)]
    queue_tests::pause_before_note_execute(this as usize);
    super::present::note_execute(this, &submitted);
    super::gpu_times::after_submit_sync(this, &submitted);
    if let Some(failure) = fatal_ordering_failure {
        stop_on_submit_ordering_failure(this, failure);
    }
    stop_if_device_removed();
    super::submit_cost::end(t_end.elapsed());
    submit_span.finish();
    super::submit_cost::done(submit_t0);
}

/// Complete correctness-critical uploads before any native title list executes. The D3D12
/// submission API is void, so returning after preparation failure would silently lose the
/// title's exact submission; an unorderable failure must end the title instead. `lists`: the
/// title's own list pointers of this submission (`title_textures::refresh_for` leaves the look
/// for CPU writes out when they were all closed before the last one began). None: a tile lacks
/// memory, nothing was submitted, and what the look found is kept for the next try.
pub(super) unsafe fn prepare_title_submission_with_writes(
    queue: *mut c_void,
    lists: &[*mut c_void],
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
) -> Option<Option<super::sparse::TrackedWriteGuard>> {
    let mut unused_owed_no_memory = false;
    prepare_title_submission_with_writes_and_owed(queue, lists, tracked_writes, tracked_reads, &[], false, &mut unused_owed_no_memory)
}

pub(super) unsafe fn prepare_title_submission_with_writes_and_owed(
    queue: *mut c_void,
    lists: &[*mut c_void],
    tracked_writes: &[(usize, usize)],
    tracked_reads: &[(usize, usize)],
    texture_writes: &[super::title_textures::GpuWrite],
    owed_allow_no_memory: bool,
    owed_no_memory: &mut bool,
) -> Option<Option<super::sparse::TrackedWriteGuard>> {
    use super::sparse::PreparationOutcome;
    let t_ref = std::time::Instant::now();
    let (outcome, tracked_guard) = super::title_textures::refresh_for_with_writes(queue, lists, tracked_writes, tracked_reads);
    super::barrier_stats::note_submit_refresh(t_ref.elapsed());
    if outcome == PreparationOutcome::Ready {
        let owed_outcome = super::title_textures::flush_owed_inits_for_submission(
            queue,
            texture_writes,
            owed_allow_no_memory,
        );
        if owed_outcome == PreparationOutcome::NoMemory {
            *owed_no_memory = true;
            return None;
        }
        let t_rw = std::time::Instant::now();
        super::vram::flush_deferred_srv_rewrites();
        let _ = super::small_tex::wait_zero_copies_raw(queue);
        super::vram::dead_textures::tick();
        super::barrier_stats::note_submit_srv_rewrite(t_rw.elapsed());
        return Some(tracked_guard);
    }
    if outcome == PreparationOutcome::NoMemory {
        return None;
    }
    stop_if_device_removed();
    let reason = match outcome {
        PreparationOutcome::RetryRequired => "sparse or VRAM tile ordering preparation still failed after bounded retries",
        PreparationOutcome::ExecutedUntracked => "a sparse upload executed without a retirement signal",
        PreparationOutcome::Ready | PreparationOutcome::NoMemory => unreachable!(),
    };
    stop_before_submission(reason);
}

pub(super) fn stop_before_submission(reason: &str) -> ! {
    let message = format!("{reason} – the title is stopped before its GPU submission");
    crate::xlog_error!("{message}");
    crate::report::write_final(Some(message));
    end_title(0x8000_4005);
}

/// Hold a submit back until the buffers its lists name have all their memory
/// (`sparse::wait_for_memory`), and the tiles the GPU writes single values into; a title for which
/// there is none is stopped. What it returns is to be held until the submit is prepared.
pub(super) fn wait_for_memory_or_stop<'a>(lists: impl IntoIterator<Item = &'a *mut c_void>) -> super::sparse::Due {
    super::sparse::wait_for_memory(lists.into_iter().map(|&l| l as usize)).unwrap_or_else(|| {
        stop_if_device_removed();
        stop_before_submission(NO_TILE_MEMORY)
    })
}

/// Wait (up to 10 s) until the GPU has finished the work submitted to the queues console code
/// used (before the process ends on purpose).
pub fn drain_gpu() {
    use crate::gpu::fence::{self, FenceError};

    let raw = device_raw();
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    unsafe {
        // a fence per queue (they finish in any order)
        let mut fences = Vec::new();
        for q in super::present::active_queues_held() {
            let submit = || {
                let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
                    .map_err(|e| fence::api_error(dev, "CreateFence", e))?;
                native_queue_signal(&q, &f, 1).map_err(|e| fence::api_error(dev, "Signal", e))?;
                Ok(f)
            };
            match submit() {
                Ok(f) => fences.push(f),
                Err(e) => {
                    crate::xlog_error!("D3D12 queue drain: {e}");
                    if matches!(e, FenceError::Removed(_)) {
                        return;
                    }
                }
            }
        }
        let start = std::time::Instant::now();
        loop {
            let mut pending = false;
            for f in &fences {
                match fence::completed_value(f, dev) {
                    Ok(value) => pending |= value < 1,
                    Err(e) => {
                        crate::xlog_error!("D3D12 queue drain: {e}");
                        return;
                    }
                }
            }
            if !pending {
                return;
            }
            if start.elapsed().as_secs() >= 10 {
                crate::xlog_warn!("D3D12 queue drain: GPU fences still pending after 10 s");
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

mod device_removed;
pub use device_removed::{log_device_removed, stop_if_device_removed};
pub(super) use device_removed::log_page_fault;
#[cfg(test)]
pub(super) use device_removed::format_no_breadcrumb_ei_probes;
#[cfg(test)]
use device_removed::report_dred_lists;

/// devices opened (one a process)
#[cfg(test)]
static OPENED: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
mod init_tests;

#[cfg(test)]
mod release_tests;

#[cfg(test)]
mod internal_pso_refusal_tests;

#[cfg(test)]
mod dred_tests;

#[cfg(test)]
mod rect_list_pso_tests;

#[cfg(test)]
mod fallback_stream_tests;

#[cfg(test)]
mod hidden_return_abi_tests;

#[cfg(test)]
mod cache_report_tests;

#[cfg(test)]
mod readback_routing_tests;

#[cfg(test)]
pub(in crate::hle::d3d12x) mod queue_tests;

#[cfg(test)]
mod gpu_view_tests;

#[cfg(test)]
mod map_tests;

#[cfg(test)]
mod pso_stream_tests;

#[cfg(test)]
mod list_release_tests;

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn is_ext_lockfree_insert_lookup_and_unregister_sync() {
        let v1 = 0x7E57_E001usize;
        let v2 = 0x7E57_E002usize;
        unregister_test_ext_vtable(v1);
        unregister_test_ext_vtable(v2);

        assert!(!is_ext(0), "zero vtable pointer is never extended");
        assert!(!is_ext(v1));
        assert!(!is_ext(v2));

        register_test_ext_vtable(v1);
        assert!(is_ext(v1));
        assert!(!is_ext(v2));

        // Duplicate insert must stay idempotent and visible.
        register_test_ext_vtable(v1);
        register_test_ext_vtable(v2);
        assert!(is_ext(v1));
        assert!(is_ext(v2));

        // Unregistering clears the fast slot immediately.
        unregister_test_ext_vtable(v1);
        assert!(!is_ext(v1));
        assert!(is_ext(v2));

        // `is_adopted_known_readable` matches live object vtables without VirtualQuery.
        let obj_live = v2;
        let obj_gone = v1;
        unsafe {
            assert!(!is_adopted_known_readable(std::ptr::null_mut()));
            assert!(is_adopted_known_readable((&obj_live as *const usize) as *mut c_void));
            assert!(!is_adopted_known_readable((&obj_gone as *const usize) as *mut c_void));
        }

        unregister_test_ext_vtable(v2);
        assert!(!is_ext(v2));
    }

    #[test]
    fn ext_table_lockfree_scales_beyond_64_without_mutex_fallback() {
        let table = ExtTable::new();
        assert!(!table.contains(0));
        assert_eq!(table.len(), 0);
        assert_eq!(table.capacity(), 0);

        // Insert 512 distinct entries (far beyond the old 64-slot cap and initial 256-slot table)
        // plus `usize::MAX` (which collides with `EXT_TOMBSTONE` if not special-cased).
        const COUNT: usize = 512;
        for i in 1..=COUNT {
            let v = 0x1000_0000 + i * 0x1810;
            table.insert(v);
            assert!(table.contains(v));
        }
        table.insert(usize::MAX);
        assert_eq!(table.len(), COUNT + 1);
        assert!(table.capacity() >= 1024, "expected dynamic growth, cap={}", table.capacity());

        // Proof of unconditional lock-free reads: `contains` must succeed for every live entry
        // (including entries well past #64 and `usize::MAX`) and absent keys EVEN WHILE
        // `write_lock` is held on the current thread (any mutex fallback would deadlock here).
        {
            let _held = table.write_lock.lock().unwrap();
            for i in 1..=COUNT {
                let v = 0x1000_0000 + i * 0x1810;
                assert!(table.contains(v), "entry {i} missing under held write_lock");
            }
            assert!(table.contains(usize::MAX));
            assert!(!table.contains(0));
            assert!(!table.contains(0x9999_9998));
        }

        // Removing half the entries leaves tombstones without breaking probe chains for live keys.
        for i in (1..=COUNT).step_by(2) {
            table.remove(0x1000_0000 + i * 0x1810);
        }
        table.remove(usize::MAX);
        assert!(!table.contains(usize::MAX));
        for i in 1..=COUNT {
            let v = 0x1000_0000 + i * 0x1810;
            assert_eq!(table.contains(v), i % 2 == 0, "wrong visibility after remove at i={i}");
        }

        // Re-inserting removed entries (reusing tombstones) plus 256 fresh entries works cleanly.
        for i in (1..=COUNT).step_by(2) {
            table.insert(0x1000_0000 + i * 0x1810);
        }
        for i in (COUNT + 1)..=(COUNT + 256) {
            table.insert(0x1000_0000 + i * 0x1810);
        }
        assert_eq!(table.len(), COUNT + 256);
        for i in 1..=(COUNT + 256) {
            assert!(table.contains(0x1000_0000 + i * 0x1810));
        }
        assert!(!table.contains(0xDEAD_BEE8));

        // Concurrent lock-free readers across multiple dynamic rehashes.
        let shared = Arc::new(ExtTable::new());
        let pinned: Vec<usize> = (1..=80).map(|i| 0x4000_0000 + i * 0x100).collect();
        for &v in &pinned {
            shared.insert(v);
        }
        let done = Arc::new(AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|tid| {
                let shared = Arc::clone(&shared);
                let pinned = pinned.clone();
                let done = Arc::clone(&done);
                std::thread::spawn(move || {
                    let absent = 0x7FFF_0000 + tid * 0x10;
                    while !done.load(Ordering::Acquire) {
                        for &v in &pinned {
                            assert!(shared.contains(v), "pinned key vanished during concurrent rehash");
                        }
                        assert!(!shared.contains(absent), "absent key falsely matched");
                    }
                })
            })
            .collect();
        for i in 1..=350usize {
            let v = 0x5000_0000 + i * 0x1810;
            shared.insert(v);
            assert!(shared.contains(v));
            if i % 3 == 0 {
                shared.remove(v);
                assert!(!shared.contains(v));
            }
        }
        done.store(true, Ordering::Release);
        for h in readers {
            h.join().unwrap();
        }
    }

    struct SyntheticClassCleanup(Vec<usize>);
    impl Drop for SyntheticClassCleanup {
        fn drop(&mut self) {
            CLASSES
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|c| !self.0.contains(&c.ext));
            for &ext in &self.0 {
                EXTS.remove(ext);
            }
            CL_VTABLE_CACHE.retain(|_, entry| {
                for slot in &mut entry.slots {
                    if slot.is_some_and(|s| self.0.contains(&s.ext)) {
                        *slot = None;
                    }
                }
                entry.slots.iter().any(Option::is_some)
            });
        }
    }

    fn guid_eq(a: &GUID, b: &GUID) -> bool {
        (a.data1, a.data2, a.data3, a.data4) == (b.data1, b.data2, b.data3, b.data4)
    }

    #[test]
    fn adopt_200_per_instance_0x1810_spaced_identical_vtables_deduplicates_to_one_class() {
        static CLOSE_CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn qi_dedup(
            this: *mut c_void,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT {
            let want = pc_iid(Kind::CommandList);
            if !riid.is_null() && guid_eq(&*riid, &want) {
                *ppv = this;
                S_OK
            } else {
                E_NOINTERFACE
            }
        }
        unsafe extern "system" fn ref_dedup(_this: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn close_dedup(_this: *mut c_void) -> HRESULT {
            CLOSE_CALLS.fetch_add(1, Ordering::Relaxed);
            S_OK
        }
        unsafe extern "system" fn noop_dedup(_this: *mut c_void) {}
        unsafe extern "system" fn internal_dedup(_this: *mut c_void) -> u64 { 0x1234 }

        let iface = layout::find("ID3D12GraphicsCommandList").expect("CL layout");
        let public = iface.methods.len();
        let close_slot = layout::slot(iface, "Close").expect("Close slot");
        let internal_slots = 4usize;
        let vtbl_words = public + internal_slots + 1;

        let mut template = vec![noop_dedup as usize; vtbl_words];
        template[0] = qi_dedup as usize;
        template[1] = ref_dedup as usize;
        template[2] = ref_dedup as usize;
        template[close_slot] = close_dedup as usize;
        for i in 0..internal_slots {
            template[public + i] = internal_dedup as usize;
        }
        template[public + internal_slots] = 0;

        // Adopt instance #0 from a heap Vec, then corrupt & drop its orig buffer to verify
        // `ext[-1]` uses the immutable snapshot and never dangles on freed per-instance vtables.
        let mut orig0 = template.clone();
        let mut obj0 = orig0.as_ptr() as usize;
        let obj0_ptr = &mut obj0 as *mut usize as *mut c_void;
        unsafe { adopt(obj0_ptr, Kind::CommandList) };
        let ext0 = obj0;
        let _cleanup = SyntheticClassCleanup(vec![ext0]);

        assert!(is_ext(ext0), "first per-instance CL vtable must be registered in EXTS");
        orig0.fill(0xDEAD_BEEF_DEAD_BEEFusize);
        drop(orig0);

        // Allocate 199 more distinct per-instance vtables spaced by 0x1810 bytes.
        const STRIDE_BYTES: usize = 0x1810;
        const STRIDE_WORDS: usize = STRIDE_BYTES / std::mem::size_of::<usize>();
        assert_eq!(STRIDE_WORDS * std::mem::size_of::<usize>(), STRIDE_BYTES);
        assert!(STRIDE_WORDS >= vtbl_words);
        const EXTRA: usize = 199;
        let mut slab = vec![0usize; EXTRA * STRIDE_WORDS];
        let mut orig_addrs = Vec::with_capacity(EXTRA);
        let mut objs = vec![0usize; EXTRA];
        for i in 0..EXTRA {
            let base = i * STRIDE_WORDS;
            slab[base..base + vtbl_words].copy_from_slice(&template);
            let addr = unsafe { slab.as_ptr().add(base) } as usize;
            if i > 0 {
                assert_eq!(addr - orig_addrs[i - 1], STRIDE_BYTES);
            }
            orig_addrs.push(addr);
            objs[i] = addr;
        }

        for obj in &mut objs {
            let ptr = obj as *mut usize as *mut c_void;
            unsafe { adopt(ptr, Kind::CommandList) };
            assert_eq!(*obj, ext0, "identical 0x1810-spaced per-instance vtable must reuse canonical ext");
        }

        // Only 1 canonical Class exists for all 200 distinct orig addresses.
        {
            let classes = CLASSES.read().unwrap();
            assert_eq!(classes.iter().filter(|c| c.ext == ext0).count(), 1);
            assert_eq!(classes.iter().filter(|c| orig_addrs.contains(&c.orig)).count(), 0);
        }
        assert!(is_ext(ext0));

        // Verify `orig_fn` on the 200th instance still dispatches to `close_dedup` even though
        // instance #0's orig buffer was overwritten with 0xDEAD_BEEF and freed.
        let before = CLOSE_CALLS.load(Ordering::Relaxed);
        unsafe {
            let last_ptr = &mut objs[EXTRA - 1] as *mut usize as *mut c_void;
            let orig_close = orig_fn(last_ptr, close_slot);
            assert_eq!(orig_close, close_dedup as usize);
            let f: unsafe extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(orig_close);
            assert_eq!(f(last_ptr), S_OK);
        }
        assert_eq!(CLOSE_CALLS.load(Ordering::Relaxed), before + 1);

        // Guard thunk & StubInfo caching: repeat calls with identical inputs reuse the same
        // thunk/info without allocating additional RWX code.
        let ginfo1 = stubs::guard_info("unit_dedup.dll", "IClDedup::#99", 0);
        let ginfo2 = stubs::guard_info("UNIT_DEDUP.dll", "IClDedup::#99", 0);
        assert!(std::ptr::eq(ginfo1, ginfo2));
        let g1 = super::super::guard::make_guard(internal_dedup as usize, ginfo1);
        let g2 = super::super::guard::make_guard(internal_dedup as usize, ginfo2);
        assert_eq!(g1, g2);
        let s1 = super::super::guard::make_split(close_dedup as usize, noop_dedup as usize);
        let s2 = super::super::guard::make_split(close_dedup as usize, noop_dedup as usize);
        assert_eq!(s1, s2);
        let s3 = super::super::guard::make_split(noop_dedup as usize, close_dedup as usize);
        assert_ne!(s1, s3);
        let ls1 = super::super::guard::make_layout_split(super::super::guard::LayoutTargets {
            older: close_dedup as usize,
            newer: noop_dedup as usize,
            pc: internal_dedup as usize,
            newer_layout: &QUEUE_SHIFTED,
        });
        let ls2 = super::super::guard::make_layout_split(super::super::guard::LayoutTargets {
            older: close_dedup as usize,
            newer: noop_dedup as usize,
            pc: internal_dedup as usize,
            newer_layout: &QUEUE_SHIFTED,
        });
        assert_eq!(ls1, ls2);
        let _ = stubs::allocated_code_bytes();
    }

    #[test]
    fn adopt_distinct_vtable_contents_dispatches_each_original_and_handles_inplace_swap() {
        unsafe extern "system" fn qi_diff(
            this: *mut c_void,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT {
            let want = pc_iid(Kind::CommandList);
            if !riid.is_null() && guid_eq(&*riid, &want) {
                *ppv = this;
                S_OK
            } else {
                E_NOINTERFACE
            }
        }
        unsafe extern "system" fn ref_diff(_this: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn noop_diff(_this: *mut c_void) {}
        unsafe extern "system" fn open_close(_this: *mut c_void) -> HRESULT { 0x101 }
        unsafe extern "system" fn closed_close(_this: *mut c_void) -> HRESULT { 0x202 }
        unsafe extern "system" fn internal_a(_this: *mut c_void) -> u64 { 0xAAAA }
        unsafe extern "system" fn internal_b(_this: *mut c_void) -> u64 { 0xBBBB }
        unsafe extern "system" fn internal_c(_this: *mut c_void) -> u64 { 0xCCCC }

        let iface = layout::find("ID3D12GraphicsCommandList").expect("CL layout");
        let public = iface.methods.len();
        let close_slot = layout::slot(iface, "Close").expect("Close slot");
        let len = public + 2; // 1 internal slot + trailing 0 sentinel

        let make_vtbl = |close_fn: usize, internal_fn: usize| -> Vec<usize> {
            let mut v = vec![noop_diff as usize; len];
            v[0] = qi_diff as usize;
            v[1] = ref_diff as usize;
            v[2] = ref_diff as usize;
            v[close_slot] = close_fn;
            v[public] = internal_fn;
            v[public + 1] = 0;
            v
        };

        let mut vtbl_open = make_vtbl(open_close as usize, internal_a as usize);
        let vtbl_closed = make_vtbl(closed_close as usize, internal_b as usize);
        let vtbl_internal_diff = make_vtbl(open_close as usize, internal_c as usize);

        let mut obj_open = vtbl_open.as_ptr() as usize;
        let mut obj_closed = vtbl_closed.as_ptr() as usize;
        let mut obj_internal = vtbl_internal_diff.as_ptr() as usize;
        let p_open = &mut obj_open as *mut usize as *mut c_void;
        let p_closed = &mut obj_closed as *mut usize as *mut c_void;
        let p_internal = &mut obj_internal as *mut usize as *mut c_void;

        unsafe {
            adopt(p_open, Kind::CommandList);
            adopt(p_closed, Kind::CommandList);
            adopt(p_internal, Kind::CommandList);
        }
        let (ext_open, ext_closed, ext_internal) = (obj_open, obj_closed, obj_internal);
        let _cleanup = SyntheticClassCleanup(vec![ext_open, ext_closed, ext_internal]);

        assert_ne!(ext_open, ext_closed, "open vs closed vtables must get distinct ext tables");
        assert_ne!(
            ext_open, ext_internal,
            "vtables differing only at an internal slot must get distinct ext tables"
        );
        assert_ne!(ext_closed, ext_internal);

        // Verify `orig_fn` dispatches to each vtable's exact original method, and guarded internal
        // slots forward non-game calls to each vtable's exact internal method.
        unsafe {
            let f_open: unsafe extern "system" fn(*mut c_void) -> HRESULT =
                std::mem::transmute(orig_fn(p_open, close_slot));
            let f_closed: unsafe extern "system" fn(*mut c_void) -> HRESULT =
                std::mem::transmute(orig_fn(p_closed, close_slot));
            assert_eq!(f_open(p_open), 0x101);
            assert_eq!(f_closed(p_closed), 0x202);

            let g_open: unsafe extern "system" fn(*mut c_void) -> u64 =
                std::mem::transmute(*(ext_open as *const usize).add(public));
            let g_internal: unsafe extern "system" fn(*mut c_void) -> u64 =
                std::mem::transmute(*(ext_internal as *const usize).add(public));
            assert_eq!(g_open(p_open), 0xAAAA);
            assert_eq!(g_internal(p_internal), 0xCCCC);

            // In-place heap vtable mutation + `preserve_vtable`: even when the runtime reuses the
            // exact same heap vtable address (`vtbl_open`) with new closed-state function pointers,
            // content-based lookup must re-adopt to `ext_closed` rather than stale `ext_open`.
            vtbl_open.copy_from_slice(&vtbl_closed);
            *(p_open as *mut usize) = vtbl_open.as_ptr() as usize;
            preserve_vtable(p_open, ext_open);
            assert_eq!(obj_open, ext_closed, "in-place mutated heap vtable must re-match by content");
            let f_after: unsafe extern "system" fn(*mut c_void) -> HRESULT =
                std::mem::transmute(orig_fn(p_open, close_slot));
            assert_eq!(f_after(p_open), 0x202);
        }
    }

    #[test]
    fn live_agility_1621_command_lists_adopt_close_reset_release_deduplicate() {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory6,
        };

        let agility_ver = match crate::gpu::agility::state() {
            crate::gpu::agility::State::Loaded { version, .. } => Some(*version),
            _ => None,
        };
        let factory: IDXGIFactory6 = match unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) } {
            Ok(f) => f,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no DXGI factory"),
        };
        let candidates = crate::gpu::adapter::candidates(&factory, &crate::gpu::adapter::Selector::Auto);
        let crate::gpu::adapter::Device { device, name, .. } =
            match crate::gpu::adapter::create_device(&factory, &candidates) {
                Ok(d) => d,
                Err(_) => return crate::gpu::recomp::runner::skip_test("no GPU"),
            };

        const N: usize = 32;
        let close_slot = pc_slot!("ID3D12GraphicsCommandList", "Close");
        let reset_slot = pc_slot!("ID3D12GraphicsCommandList", "Reset");

        unsafe {
            let mut allocs: Vec<ID3D12CommandAllocator> = Vec::with_capacity(N);
            let mut lists: Vec<*mut c_void> = Vec::with_capacity(N);
            let mut raw_open_origs: Vec<usize> = Vec::with_capacity(N);
            for _ in 0..N {
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("CreateCommandAllocator");
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .expect("CreateCommandList");
                let raw = list.into_raw();
                raw_open_origs.push(*(raw as *const usize));
                allocs.push(alloc);
                lists.push(raw);
            }

            let unique_raw_open: BTreeSet<usize> = raw_open_origs.iter().copied().collect();
            let first_stride = if raw_open_origs.len() >= 2 {
                raw_open_origs[1].abs_diff(raw_open_origs[0])
            } else {
                0
            };

            let mut open_exts: BTreeSet<usize> = BTreeSet::new();
            for &raw in &lists {
                adopt(raw, Kind::CommandList);
                let ext = *(raw as *const usize);
                assert!(is_ext(ext), "adopted open CL vtable must be in EXTS");
                open_exts.insert(ext);
            }
            assert_eq!(
                open_exts.len(),
                1,
                "all {N} live DIRECT open CLs must deduplicate to 1 canonical ext (raw unique={})",
                unique_raw_open.len()
            );
            let ext_open = *open_exts.iter().next().unwrap();

            // Close all 32 through adopted `cl_close` (triggers Agility 1.621 Close vtable swap + preserve_vtable).
            let mut closed_exts: BTreeSet<usize> = BTreeSet::new();
            for &raw in &lists {
                let vt_ptr = *(raw as *const *const usize);
                let close_fn: unsafe extern "system" fn(*mut c_void) -> HRESULT =
                    std::mem::transmute(*vt_ptr.add(close_slot));
                let hr = close_fn(raw);
                assert!(hr >= 0, "adopted Close failed: {hr:#x}");
                let ext = *(raw as *const usize);
                assert!(is_ext(ext), "closed CL must remain adopted via preserve_vtable");
                closed_exts.insert(ext);
            }
            assert_eq!(
                closed_exts.len(),
                1,
                "all {N} live DIRECT closed CLs must deduplicate to 1 canonical ext"
            );
            let ext_closed = *closed_exts.iter().next().unwrap();

            // Release list #0 completely (freeing its per-instance vtable) while lists #1..#31 remain live.
            {
                let vt_ptr = *(lists[0] as *const *const usize);
                let rel_fn: RefFn = std::mem::transmute(*vt_ptr.add(2));
                assert_eq!(rel_fn(lists[0]), 0, "final Release of list 0 must return 0");
                super::super::title_textures::forget_list_closed(lists[0] as usize);
            }

            // Reset lists #1..#31 through adopted `cl_reset` and confirm they return to `ext_open`
            // cleanly even after list #0 was freed, then Close and Release every remaining list.
            for i in 1..N {
                allocs[i].Reset().expect("allocator Reset");
                let raw = lists[i];
                let vt_ptr = *(raw as *const *const usize);
                let reset_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT =
                    std::mem::transmute(*vt_ptr.add(reset_slot));
                let hr = reset_fn(raw, allocs[i].as_raw(), std::ptr::null_mut());
                assert!(hr >= 0, "adopted Reset failed on list {i}: {hr:#x}");
                assert_eq!(
                    *(raw as *const usize),
                    ext_open,
                    "reset CL {i} must re-adopt to canonical ext_open"
                );
                let vt_ptr = *(raw as *const *const usize);
                let close_fn: unsafe extern "system" fn(*mut c_void) -> HRESULT =
                    std::mem::transmute(*vt_ptr.add(close_slot));
                assert!(close_fn(raw) >= 0, "second Close failed on list {i}");
                assert_eq!(*(raw as *const usize), ext_closed);
                let vt_ptr = *(raw as *const *const usize);
                let rel_fn: RefFn = std::mem::transmute(*vt_ptr.add(2));
                assert_eq!(rel_fn(raw), 0, "final Release of list {i} must return 0");
                super::super::title_textures::forget_list_closed(raw as usize);
            }

            // Also verify COMPUTE and COPY command lists deduplicate across instances.
            for list_ty in [D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY] {
                let mut ty_allocs = Vec::new();
                let mut ty_lists = Vec::new();
                let mut ty_open_exts = BTreeSet::new();
                let mut ty_closed_exts = BTreeSet::new();
                for _ in 0..4 {
                    let alloc: ID3D12CommandAllocator = device
                        .CreateCommandAllocator(list_ty)
                        .expect("CreateCommandAllocator");
                    let list: ID3D12GraphicsCommandList = device
                        .CreateCommandList(0, list_ty, &alloc, None)
                        .expect("CreateCommandList");
                    let raw = list.into_raw();
                    adopt(raw, Kind::CommandList);
                    ty_open_exts.insert(*(raw as *const usize));
                    ty_allocs.push(alloc);
                    ty_lists.push(raw);
                }
                assert_eq!(ty_open_exts.len(), 1, "list type {:?} open CLs must deduplicate", list_ty);
                for &raw in &ty_lists {
                    let vt_ptr = *(raw as *const *const usize);
                    let close_fn: unsafe extern "system" fn(*mut c_void) -> HRESULT =
                        std::mem::transmute(*vt_ptr.add(close_slot));
                    assert!(close_fn(raw) >= 0);
                    ty_closed_exts.insert(*(raw as *const usize));
                }
                assert_eq!(ty_closed_exts.len(), 1, "list type {:?} closed CLs must deduplicate", list_ty);
                for &raw in &ty_lists {
                    let vt_ptr = *(raw as *const *const usize);
                    let rel_fn: RefFn = std::mem::transmute(*vt_ptr.add(2));
                    assert_eq!(rel_fn(raw), 0);
                    super::super::title_textures::forget_list_closed(raw as usize);
                }
            }

            let cl_classes = CLASSES
                .read()
                .unwrap()
                .iter()
                .filter(|c| c.kind == Kind::CommandList && !c.orig_slots.is_empty())
                .count();
            eprintln!(
                "live_agility_1621_cl_dedup: adapter={name:?} agility={agility_ver:?} raw_open_unique={} stride={first_stride:#x} orig0_in_mod={} open_ext={ext_open:#x} closed_ext={ext_closed:#x} cl_classes={cl_classes} exts_len={}",
                unique_raw_open.len(),
                module_of(raw_open_origs[0]) != 0,
                EXTS.len()
            );
            assert!(
                cl_classes <= 12,
                "expected canonical CommandList classes <= 12, got {cl_classes}"
            );
        }
    }

    #[test]
    fn class_matches_orig_guards_page_boundary_and_distinguishes_iface() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READWRITE,
        };

        struct GuardedPages(*mut c_void);
        impl Drop for GuardedPages {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
                }
            }
        }

        unsafe extern "system" fn qi_page(
            this: *mut c_void,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT {
            let want = pc_iid(Kind::CommandList);
            if !riid.is_null() && guid_eq(&*riid, &want) {
                *ppv = this;
                S_OK
            } else {
                E_NOINTERFACE
            }
        }
        unsafe extern "system" fn ref_page(_this: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn noop_page(_this: *mut c_void) {}
        unsafe extern "system" fn internal_page(_this: *mut c_void) -> u64 { 0x55AA }

        let iface0 = layout::find("ID3D12GraphicsCommandList").expect("CL0 layout");
        let iface1 = layout::find("ID3D12GraphicsCommandList1").expect("CL1 layout");
        let public0 = iface0.methods.len();
        let word = std::mem::size_of::<usize>();

        // Reserve 2 pages and mark page 2 PAGE_NOACCESS so reading past page 1 would AV if unguarded.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        };
        assert!(!base.is_null(), "VirtualAlloc for page-bounded vtable test failed");
        let _pages = GuardedPages(base);
        let mut old_prot = 0u32;
        let ok = unsafe {
            VirtualProtect(
                (base as *const u8).add(0x1000) as *const c_void,
                0x1000,
                PAGE_NOACCESS,
                &mut old_prot,
            )
        };
        assert_ne!(ok, 0, "VirtualProtect(PAGE_NOACCESS) failed");

        // Place a 60-slot vtable right at the end of page 1 so slot 60 sits on PAGE_NOACCESS.
        let vtbl_bytes = public0 * word;
        assert!(vtbl_bytes < 0x1000);
        let page_end_vtbl = (base as usize) + 0x1000 - vtbl_bytes;
        let mut base_slots = vec![noop_page as usize; public0];
        base_slots[0] = qi_page as usize;
        base_slots[1] = ref_page as usize;
        base_slots[2] = ref_page as usize;
        unsafe {
            std::ptr::copy_nonoverlapping(base_slots.as_ptr(), page_end_vtbl as *mut usize, public0);
        }

        // First register a LONGER (public0 + 4) class whose prefix matches `base_slots`.
        let mut longer_vtbl = base_slots.clone();
        longer_vtbl.extend_from_slice(&[internal_page as usize; 4]);
        longer_vtbl.push(0);
        let mut obj_longer = longer_vtbl.as_ptr() as usize;
        let p_longer = &mut obj_longer as *mut usize as *mut c_void;
        unsafe { adopt(p_longer, Kind::CommandList) };
        let ext_longer = obj_longer;

        // Adopt the page-bounded 60-slot vtable: `class_matches_orig` against `ext_longer` must
        // fail closed via `shader::readable` without touching PAGE_NOACCESS, and `class_for`'s
        // scan loop must also stop cleanly at PAGE_NOACCESS.
        let mut obj_page1 = page_end_vtbl;
        let p_page1 = &mut obj_page1 as *mut usize as *mut c_void;
        unsafe { adopt(p_page1, Kind::CommandList) };
        let ext_page = obj_page1;
        assert_ne!(ext_page, ext_longer, "shorter page-bounded vtable must not match longer class");

        // Adopting a second object pointing at the page-bounded vtable must match `ext_page`
        // (boundary slot at PAGE_NOACCESS is unreadable -> treated as end-of-vtable).
        let mut obj_page2 = page_end_vtbl;
        let p_page2 = &mut obj_page2 as *mut usize as *mut c_void;
        unsafe { adopt(p_page2, Kind::CommandList) };
        assert_eq!(obj_page2, ext_page, "second page-bounded vtable must deduplicate to ext_page");

        // A readable 61-slot vtable (with slot 60 inside the test module) must NOT match `ext_page`
        // because `scan_at_boundary` sees the extra module slot.
        let mut vtbl_61 = base_slots.clone();
        vtbl_61.push(internal_page as usize);
        vtbl_61.push(0);
        let mut obj_61 = vtbl_61.as_ptr() as usize;
        let p_61 = &mut obj_61 as *mut usize as *mut c_void;
        unsafe { adopt(p_61, Kind::CommandList) };
        let ext_61 = obj_61;
        assert_ne!(ext_61, ext_page, "longer 61-slot vtable must not match 60-slot boundary class");
        assert_ne!(ext_61, ext_longer);

        // `this`-inspecting QueryInterface: two objects with identical heap vtable contents
        // exposing different derived interfaces (`CL` vs `CL1`) must NOT alias.
        #[repr(C)]
        struct VersionedObj {
            vtbl: usize,
            allow_v1: bool,
        }
        unsafe extern "system" fn qi_versioned(
            this: *mut c_void,
            riid: *const GUID,
            ppv: *mut *mut c_void,
        ) -> HRESULT {
            let obj = &*(this as *const VersionedObj);
            let iid0 = layout::parse_guid(layout::find("ID3D12GraphicsCommandList").unwrap().iid);
            let iid1 = layout::parse_guid(layout::find("ID3D12GraphicsCommandList1").unwrap().iid);
            if !riid.is_null() && (guid_eq(&*riid, &iid0) || (obj.allow_v1 && guid_eq(&*riid, &iid1))) {
                *ppv = this;
                S_OK
            } else {
                E_NOINTERFACE
            }
        }
        let mut shared_v1_slots = vec![noop_page as usize; iface1.methods.len() + 1];
        shared_v1_slots[0] = qi_versioned as usize;
        shared_v1_slots[1] = ref_page as usize;
        shared_v1_slots[2] = ref_page as usize;
        shared_v1_slots[iface1.methods.len()] = 0;
        let vtbl_copy_a = shared_v1_slots.clone();
        let vtbl_copy_b = shared_v1_slots.clone();
        let vtbl_copy_c = shared_v1_slots;

        let mut obj_v0 = VersionedObj { vtbl: vtbl_copy_a.as_ptr() as usize, allow_v1: false };
        let mut obj_v1 = VersionedObj { vtbl: vtbl_copy_b.as_ptr() as usize, allow_v1: true };
        let mut obj_v1_dup = VersionedObj { vtbl: vtbl_copy_c.as_ptr() as usize, allow_v1: true };
        let p_v0 = &mut obj_v0 as *mut VersionedObj as *mut c_void;
        let p_v1 = &mut obj_v1 as *mut VersionedObj as *mut c_void;
        let p_v1_dup = &mut obj_v1_dup as *mut VersionedObj as *mut c_void;

        unsafe {
            adopt(p_v0, Kind::CommandList);
            adopt(p_v1, Kind::CommandList);
            adopt(p_v1_dup, Kind::CommandList);
        }
        let _cleanup = SyntheticClassCleanup(vec![
            ext_longer,
            ext_page,
            ext_61,
            obj_v0.vtbl,
            obj_v1.vtbl,
        ]);

        assert_ne!(
            obj_v0.vtbl, obj_v1.vtbl,
            "identical slot contents with different derived interfaces must not alias"
        );
        assert_eq!(
            obj_v1_dup.vtbl, obj_v1.vtbl,
            "identical slot contents with matching derived interface must deduplicate"
        );
        unsafe {
            assert!(!has_slot(p_v0, "AtomicCopyBufferUINT"));
            assert!(has_slot(p_v1, "AtomicCopyBufferUINT"));
        }
    }

    #[test]
    fn module_span_validates_live_module_and_rejects_unaligned_invalid_or_overflowing_headers() {
        unsafe {
            // Live test executable module must resolve to a valid span covering our code address.
            let fn_addr = module_span as *const () as usize;
            let m = module_of(fn_addr);
            assert_ne!(m, 0);
            let (base, end) = module_span(m).expect("live PE64 module span");
            assert_eq!(base, m);
            assert!(end > base && fn_addr >= base && fn_addr < end);
            assert_eq!(module_span(0), None);

            // Synthetic PE64 header at a strictly unaligned (odd) base address.
            let mut buf = vec![0u8; 0x200];
            let write_pe = |buf: &mut [u8], lfanew: u32, sig: u32, magic: u16, size: u32| -> usize {
                buf.fill(0);
                let off = 1usize; // odd address -> unaligned u16/u32 reads
                buf[off..off + 2].copy_from_slice(&0x5A4Du16.to_le_bytes());
                buf[off + 0x3C..off + 0x40].copy_from_slice(&lfanew.to_le_bytes());
                if (lfanew as usize) + 0x54 + off <= buf.len() {
                    let nt = off + lfanew as usize;
                    buf[nt..nt + 4].copy_from_slice(&sig.to_le_bytes());
                    buf[nt + 0x18..nt + 0x1A].copy_from_slice(&magic.to_le_bytes());
                    buf[nt + 0x50..nt + 0x54].copy_from_slice(&size.to_le_bytes());
                }
                buf.as_ptr() as usize + off
            };

            let b = write_pe(&mut buf, 0x40, 0x0000_4550, 0x020B, 0x4000);
            assert_eq!(module_span(b), Some((b, b + 0x4000)));

            // Reject lfanew < 0x40 and lfanew >= 0x10000.
            let b = write_pe(&mut buf, 0x38, 0x0000_4550, 0x020B, 0x4000);
            assert_eq!(module_span(b), None);
            let b = write_pe(&mut buf, 0x10000, 0x0000_4550, 0x020B, 0x4000);
            assert_eq!(module_span(b), None);

            // Reject SizeOfImage < 0x1000 and SizeOfImage > 0x8000_0000.
            let b = write_pe(&mut buf, 0x40, 0x0000_4550, 0x020B, 0x0800);
            assert_eq!(module_span(b), None);
            let b = write_pe(&mut buf, 0x40, 0x0000_4550, 0x020B, 0x8000_1000);
            assert_eq!(module_span(b), None);

            // Reject bad PE signature and non-PE32+ optional magic.
            let b = write_pe(&mut buf, 0x40, 0x0000_4551, 0x020B, 0x4000);
            assert_eq!(module_span(b), None);
            let b = write_pe(&mut buf, 0x40, 0x0000_4550, 0x010B, 0x4000);
            assert_eq!(module_span(b), None);
        }
    }

    #[test]
    fn guard_info_keys_by_dll_name_and_ret_without_delimiter_collision() {
        let a = stubs::guard_info("review_guard_key.dll", "Slot#7", 0);
        let b = stubs::guard_info("review_guard_key.dll", "Slot#7", 1);
        let b_upper = stubs::guard_info("REVIEW_GUARD_KEY.DLL", "Slot#7", 1);
        assert!(!std::ptr::eq(a, b), "distinct ret values must return distinct StubInfo");
        assert_eq!(a.ret, 0);
        assert_eq!(b.ret, 1);
        assert!(std::ptr::eq(b, b_upper), "DLL comparison must remain ASCII case-insensitive");

        let c1 = stubs::guard_info("delim!left", "right", 0);
        let c2 = stubs::guard_info("delim", "left!right", 0);
        assert!(!std::ptr::eq(c1, c2), "'!' inside dll or name must not collide");
    }

    #[test]
    fn preserve_vtable_caches_heap_vtables_per_list_with_zero_repeat_qi() {
        static QI_CALLS: AtomicUsize = AtomicUsize::new(0);
        #[repr(C)]
        struct FakeCl {
            vtbl: usize,
            refs: AtomicU32,
        }
        unsafe extern "system" fn qi_fn(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
            QI_CALLS.fetch_add(1, Ordering::Relaxed);
            let want = pc_iid(Kind::CommandList);
            if !riid.is_null() && guid_eq(&*riid, &want) {
                add_ref(this);
                *ppv = this;
                S_OK
            } else {
                E_NOINTERFACE
            }
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*this.cast::<FakeCl>()).refs.fetch_add(1, Ordering::AcqRel) + 1
        }
        unsafe extern "system" fn rel_fn(this: *mut c_void) -> u32 {
            (*this.cast::<FakeCl>()).refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        unsafe extern "system" fn close_open(_this: *mut c_void) -> HRESULT { 0x301 }
        unsafe extern "system" fn close_closed(_this: *mut c_void) -> HRESULT { 0x302 }
        unsafe extern "system" fn noop_slot(_this: *mut c_void) {}
        unsafe extern "system" fn internal_open(_this: *mut c_void) -> u64 { 0x1111 }
        unsafe extern "system" fn internal_closed(_this: *mut c_void) -> u64 { 0x2222 }

        let iface = layout::find("ID3D12GraphicsCommandList").expect("CL layout");
        let public = iface.methods.len();
        let close_slot = layout::slot(iface, "Close").expect("Close slot");
        let len = public + 2;

        let make_vtbl = |close_fn: usize, internal_fn: usize| -> Vec<usize> {
            let mut v = vec![noop_slot as usize; len];
            v[0] = qi_fn as usize;
            v[1] = add_ref as usize;
            v[2] = rel_fn as usize;
            v[close_slot] = close_fn;
            v[public] = internal_fn;
            v[public + 1] = 0;
            v
        };

        let vtbl_open = make_vtbl(close_open as usize, internal_open as usize);
        let vtbl_closed = make_vtbl(close_closed as usize, internal_closed as usize);
        let mut cl = FakeCl { vtbl: vtbl_open.as_ptr() as usize, refs: AtomicU32::new(1) };
        let p = &mut cl as *mut FakeCl as *mut c_void;

        unsafe { adopt(p, Kind::CommandList) };
        let ext_open = cl.vtbl;
        assert!(CL_VTABLE_CACHE.contains(p as usize));

        // First swap to closed vtable: cold miss adopts `ext_closed` and caches slot 1.
        cl.vtbl = vtbl_closed.as_ptr() as usize;
        unsafe { preserve_vtable(p, ext_open) };
        let ext_closed = cl.vtbl;
        assert_ne!(ext_open, ext_closed);
        let _cleanup = SyntheticClassCleanup(vec![ext_open, ext_closed]);

        let qi_after_cold_close = QI_CALLS.load(Ordering::Relaxed);
        for _ in 0..8 {
            cl.vtbl = vtbl_open.as_ptr() as usize;
            unsafe { preserve_vtable(p, ext_closed) };
            assert_eq!(cl.vtbl, ext_open);

            cl.vtbl = vtbl_closed.as_ptr() as usize;
            unsafe { preserve_vtable(p, ext_open) };
            assert_eq!(cl.vtbl, ext_closed);
        }
        assert_eq!(
            QI_CALLS.load(Ordering::Relaxed),
            qi_after_cold_close,
            "warm open/closed Agility heap vtable swaps must hit cache with 0 QueryInterface calls"
        );
        evict_cl_vtable_cache(p as usize);
    }

    #[test]
    fn cl_release_and_readopt_evict_heap_vtable_cache_before_free_and_dma_switch() {
        static CACHE_LIVE_AT_FINAL_RELEASE: AtomicBool = AtomicBool::new(true);
        #[repr(C)]
        struct ReleaseFakeCl {
            vtbl: usize,
            refs: AtomicU32,
        }
        unsafe extern "system" fn qi_fn(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
            let want = pc_iid(Kind::CommandList);
            if !riid.is_null() && guid_eq(&*riid, &want) {
                add_ref(this);
                *ppv = this;
                S_OK
            } else {
                E_NOINTERFACE
            }
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*this.cast::<ReleaseFakeCl>()).refs.fetch_add(1, Ordering::AcqRel) + 1
        }
        unsafe extern "system" fn rel_check_evicted(this: *mut c_void) -> u32 {
            let prev = (*this.cast::<ReleaseFakeCl>()).refs.fetch_sub(1, Ordering::AcqRel);
            let rem = prev - 1;
            if rem == 0 {
                CACHE_LIVE_AT_FINAL_RELEASE.store(CL_VTABLE_CACHE.contains(this as usize), Ordering::Release);
            }
            rem
        }
        unsafe extern "system" fn rel_simple(this: *mut c_void) -> u32 {
            (*this.cast::<ReleaseFakeCl>()).refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        unsafe extern "system" fn noop_slot(_this: *mut c_void) {}
        unsafe extern "system" fn unique_open(_this: *mut c_void) -> u64 { 0x3333 }
        unsafe extern "system" fn unique_closed(_this: *mut c_void) -> u64 { 0x4444 }

        let iface = layout::find("ID3D12GraphicsCommandList").expect("CL layout");
        let public = iface.methods.len();
        let make_vtbl = |rel_ptr: usize, uniq: usize| -> Vec<usize> {
            let mut v = vec![noop_slot as usize; public + 2];
            v[0] = qi_fn as usize;
            v[1] = add_ref as usize;
            v[2] = rel_ptr;
            v[public] = uniq;
            v[public + 1] = 0;
            v
        };

        // 1. Two-ref release keeps cache on 2->1, then evicts strictly BEFORE native final Release (1->0).
        let vtbl_rel = make_vtbl(rel_check_evicted as usize, unique_open as usize);
        let mut obj_rel = ReleaseFakeCl { vtbl: vtbl_rel.as_ptr() as usize, refs: AtomicU32::new(2) };
        let p_rel = &mut obj_rel as *mut ReleaseFakeCl as *mut c_void;
        unsafe { adopt(p_rel, Kind::CommandList) };
        let ext_cl = obj_rel.vtbl;
        assert!(CL_VTABLE_CACHE.contains(p_rel as usize));

        CACHE_LIVE_AT_FINAL_RELEASE.store(true, Ordering::Release);
        assert_eq!(unsafe { cl_release(p_rel) }, 1);
        assert!(CL_VTABLE_CACHE.contains(p_rel as usize), "cache must stay populated while refs > 0");
        assert_eq!(unsafe { cl_release(p_rel) }, 0);
        assert!(
            !CACHE_LIVE_AT_FINAL_RELEASE.load(Ordering::Acquire),
            "CL_VTABLE_CACHE must be evicted strictly BEFORE native final Release runs"
        );
        assert!(!CL_VTABLE_CACHE.contains(p_rel as usize));

        // 2. readopt(DmaList) evicts stale CommandList cache entry and re-caches DmaList vtables cleanly.
        let vtbl_dma_open = make_vtbl(rel_simple as usize, unique_open as usize);
        let vtbl_dma_closed = make_vtbl(rel_simple as usize, unique_closed as usize);
        let mut obj_dma = ReleaseFakeCl { vtbl: vtbl_dma_open.as_ptr() as usize, refs: AtomicU32::new(1) };
        let p_dma = &mut obj_dma as *mut ReleaseFakeCl as *mut c_void;
        unsafe { adopt(p_dma, Kind::CommandList) };
        let ext_cl_open = obj_dma.vtbl;
        assert!(CL_VTABLE_CACHE.contains(p_dma as usize));

        unsafe { readopt(p_dma, Kind::DmaList) };
        let ext_dma_open = obj_dma.vtbl;
        assert_ne!(ext_dma_open, ext_cl_open);
        assert!(!CL_VTABLE_CACHE.contains(p_dma as usize), "readopt must evict prior Kind::CommandList vtable cache");

        obj_dma.vtbl = vtbl_dma_closed.as_ptr() as usize;
        unsafe { preserve_vtable(p_dma, ext_dma_open) };
        let ext_dma_closed = obj_dma.vtbl;
        assert_ne!(ext_dma_closed, ext_dma_open);
        assert_eq!(unsafe { cl_release(p_dma) }, 0);
        let _cleanup = SyntheticClassCleanup(vec![ext_cl, ext_cl_open, ext_dma_open, ext_dma_closed]);
    }

    #[test]
    fn order_retry_counters_drain_per_interval_and_report_only_when_retries_or_stops_occur() {
        let c = OrderRetryCounters::new();
        // Clean interval (only initial_ok): polls past 10 s reset counters to 0 without emitting a report.
        for _ in 0..5 {
            c.record_ok(0);
            assert_eq!(c.poll_interval(1, false), None);
        }
        assert_eq!(c.poll_interval(10_002, false), None, "clean interval with zero retries/stops must not emit");
        assert_eq!(
            c.take_interval(),
            OrderRetrySnapshot::default(),
            "draining a clean interval must still zero initial_ok so next interval starts fresh"
        );

        // Interval with retries + stop reports exact counts alongside `initial_ok` and resets atomically.
        c.record_ok(0);
        c.record_ok(0);
        c.record_ok(1);
        c.record_ok(2);
        c.record_ok(3);
        c.record_stop();
        let snap = c.poll_interval(20_005, false).expect("interval with retries/stops must emit");
        assert_eq!(
            snap,
            OrderRetrySnapshot { initial_ok: 2, retry_1: 1, retry_2: 1, retry_3: 1, stops: 1 }
        );
        assert_eq!(c.poll_interval(20_006, true), None, "subsequent forced poll after drain is empty");
    }

    #[test]
    fn guarded_title_submission_flushes_post_handoff_wake_after_both_vram_and_sparse_guards_drop() {
        struct FlushObserverGuard;
        impl Drop for FlushObserverGuard {
            fn drop(&mut self) {
                TEST_POST_HANDOFF_FLUSH_OBSERVER.with(|slot| *slot.borrow_mut() = None);
            }
        }

        // Part 1: Normal drop of `GuardedTitleSubmission` must exit BOTH the VRAM handoff gate
        // and the sparse handoff gate strictly before `flush_sparse_post_handoff_wake()` runs,
        // while keeping the two gates' snapshot counters strictly separate.
        static TEST_VRAM_GATE: CompactionHandoffGate = CompactionHandoffGate::new();
        const TEST_Q: usize = 0x7E57_9001;
        let sparse_gate = Arc::new(CompactionHandoffGate::new());

        let sparse_handoff_guard = SparseSubmitHandoffGuard::begin(TEST_Q);
        let vram_handoff_guard = TEST_VRAM_GATE.begin_consumer_handoff();
        note_sparse_prepared_for_submit(TEST_Q, Arc::clone(&sparse_gate), 1, 7);

        assert!(in_sparse_submit_handoff());
        assert_eq!(sparse_gate.active_consumers.load(Ordering::SeqCst), 1);
        assert_eq!(TEST_VRAM_GATE.active_consumers.load(Ordering::SeqCst), 1);
        assert!(sparse_gate.try_snapshot().is_none(), "held sparse gate must reject snapshot");
        assert_eq!(sparse_gate.snapshot_counts(), (0, 1));
        assert_eq!(TEST_VRAM_GATE.snapshot_counts(), (0, 0), "sparse snapshot must not touch VRAM gate counters");
        assert!(TEST_VRAM_GATE.try_snapshot().is_none(), "held VRAM gate must reject snapshot");
        assert_eq!(TEST_VRAM_GATE.snapshot_counts(), (0, 1));
        assert_eq!(sparse_gate.snapshot_counts(), (0, 1), "VRAM snapshot must not touch sparse gate counters");

        let guarded = GuardedTitleSubmission {
            _tracked_write_guard: None,
            handoff: Some(TitleHandoff { _vram: vram_handoff_guard, _sparse: sparse_handoff_guard }),
        };

        #[derive(Clone, Copy)]
        struct FlushSnapshot {
            in_handoff: bool,
            sparse_active: usize,
            vram_active: usize,
            sparse_snap_ok: bool,
            vram_after_sparse_snap: (u64, u64),
            vram_snap_ok: bool,
            sparse_after_vram_snap: (u64, u64),
        }

        let observed = Arc::new(Mutex::new(Vec::<FlushSnapshot>::new()));
        let _reset = FlushObserverGuard;
        {
            let obs = Arc::clone(&observed);
            let sg = Arc::clone(&sparse_gate);
            TEST_POST_HANDOFF_FLUSH_OBSERVER.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    let in_handoff = in_sparse_submit_handoff();
                    let sparse_active = sg.active_consumers.load(Ordering::SeqCst);
                    let vram_active = TEST_VRAM_GATE.active_consumers.load(Ordering::SeqCst);
                    let sparse_snap_ok = sg.try_snapshot().is_some();
                    let vram_after_sparse_snap = TEST_VRAM_GATE.snapshot_counts();
                    let vram_snap_ok = TEST_VRAM_GATE.try_snapshot().is_some();
                    let sparse_after_vram_snap = sg.snapshot_counts();
                    obs.lock().unwrap().push(FlushSnapshot {
                        in_handoff,
                        sparse_active,
                        vram_active,
                        sparse_snap_ok,
                        vram_after_sparse_snap,
                        vram_snap_ok,
                        sparse_after_vram_snap,
                    });
                }));
            });
        }

        drop(guarded);

        let records = observed.lock().unwrap().clone();
        assert_eq!(records.len(), 1, "outermost GuardedTitleSubmission drop must flush once");
        let rec = records[0];
        assert!(!rec.in_handoff, "flush must run after SparseSubmitHandoffGuard exits TLS scope");
        assert_eq!(rec.sparse_active, 0, "sparse handoff gate must already be exited at flush time");
        assert_eq!(rec.vram_active, 0, "VRAM handoff gate must already be exited BEFORE sparse flush");
        assert!(rec.sparse_snap_ok, "sparse handoff gate must accept try_snapshot() at flush time");
        assert_eq!(rec.vram_after_sparse_snap, (0, 1), "sparse try_snapshot must keep VRAM gate counters separate");
        assert!(rec.vram_snap_ok, "VRAM handoff gate must accept try_snapshot() at flush time");
        assert_eq!(rec.sparse_after_vram_snap, (1, 1), "VRAM try_snapshot must keep sparse gate counters separate");
        assert_eq!(TEST_VRAM_GATE.snapshot_counts(), (1, 1));

        // Part 2: Preparation unwind inside `begin_guarded_title_submission_with` must also drop
        // `vram_handoff_guard` before `sparse_handoff_guard` flushes.
        let sparse_gate2 = Arc::new(CompactionHandoffGate::new());
        let unwind_obs = Arc::new(Mutex::new(Vec::<(bool, usize, u64)>::new()));
        let vram_epoch_before_panic = Arc::new(AtomicU64::new(0));
        {
            let obs = Arc::clone(&unwind_obs);
            let sg = Arc::clone(&sparse_gate2);
            TEST_POST_HANDOFF_FLUSH_OBSERVER.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    obs.lock().unwrap().push((
                        in_sparse_submit_handoff(),
                        sg.active_consumers.load(Ordering::SeqCst),
                        VRAM_COMPACTION_HANDOFF_GATE.epoch.load(Ordering::SeqCst),
                    ));
                }));
            });
        }
        let sg_prep = Arc::clone(&sparse_gate2);
        let ep_prep = Arc::clone(&vram_epoch_before_panic);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _ = begin_guarded_title_submission_with(TEST_Q + 1, || {
                note_sparse_prepared_for_submit(TEST_Q + 1, sg_prep, 1, 9);
                ep_prep.store(
                    VRAM_COMPACTION_HANDOFF_GATE.epoch.load(Ordering::SeqCst),
                    Ordering::SeqCst,
                );
                panic!("simulated prepare unwind");
            });
        }));
        assert!(panicked.is_err());
        let urec = unwind_obs.lock().unwrap().clone();
        assert_eq!(urec.len(), 1, "unwind of begin_guarded_title_submission_with must flush once");
        let (u_in_handoff, u_sparse_active, u_vram_epoch) = urec[0];
        assert!(!u_in_handoff);
        assert_eq!(u_sparse_active, 0);
        assert!(
            u_vram_epoch > vram_epoch_before_panic.load(Ordering::SeqCst),
            "VRAM handoff gate must exit (advancing epoch) before sparse flush during unwind"
        );
    }
}


