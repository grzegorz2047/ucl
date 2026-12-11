//! Pre-run A/B screening micro-screens for:
//! - Driver baselines (`ucl-bench-ab.sh` suites `ram` and `gpu`, branch-independent):
//!   RAM/VRAM peak + cleanup and raw RTX D3D12 compute timestamp baseline.
//! - UCL-exercising GPU screen (`ucl-bench-ab.sh` suite `ucl_gpu`):
//!   drives UCL's real `INDIRECT_SLICER` + `pso::record_dispatch_chain_indirect` path
//!   with 7 distinct compute pieces and real null UAV barriers.
//!
//! Run directly with:
//!   `cargo test --release -p ucl --test pre_run_screen -- --ignored --nocapture`
//!
//! Pure helper/contract tests run by default with `cargo test -p ucl --test pre_run_screen`
//! without touching any GPU or allocating large buffers.
//!
//! Every emitted metric carries `SCREEN_JSON {...}` with a `PRE-RUN SCREEN` label
//! distinguishing `"driver baseline, branch-independent"` from `"exercises UCL path"`:
//! these are pre-run screens only — any real performance or memory improvement still
//! requires a full PC run.

use std::ffi::c_void;
use std::hint::black_box;
use std::mem::{size_of, transmute_copy, zeroed, ManuallyDrop};
use std::time::Duration;

use serde_json::{json, Value};
use windows::core::{Interface, IUnknown, PCSTR};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory4, DXGI_ADAPTER_FLAG_SOFTWARE,
    DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
    DXGI_QUERY_VIDEO_MEMORY_INFO,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SCOPE_DRIVER_BASELINE: &str = "driver_baseline";
const SCOPE_UCL_PATH: &str = "ucl_path";
const DRIVER_BASELINE_LABEL: &str = "PRE-RUN SCREEN (driver baseline, branch-independent)";
const DRIVER_BASELINE_CAVEAT: &str = "PRE-RUN SCREEN (driver baseline, branch-independent) — raw D3D12/OS driver baseline; does NOT exercise UCL paths and comes out the same for any UCL branch. Any real improvement still requires a PC run.";
const UCL_PATH_LABEL: &str = "PRE-RUN SCREEN (exercises UCL path)";
const UCL_PATH_CAVEAT: &str = "PRE-RUN SCREEN (exercises UCL path) — exercises UCL's real indirect dispatch-chain path on GPU; NOT a title performance or memory verdict. Any real improvement still requires a PC run.";
const NVIDIA_VENDOR_ID: u32 = 0x10DE;
const PAGE_BYTES: usize = 4096;
const MB: usize = 1024 * 1024;
const FENCE_WAIT_MS: u32 = 10_000;
const DISPATCH_CHAIN_PIECES: usize = 7;

fn screen_label_and_caveat(scope: &str) -> (&'static str, &'static str) {
    if scope == SCOPE_DRIVER_BASELINE {
        (DRIVER_BASELINE_LABEL, DRIVER_BASELINE_CAVEAT)
    } else {
        (UCL_PATH_LABEL, UCL_PATH_CAVEAT)
    }
}

/// Deterministic SM 6.6 piece compute shader matching `pso::dispatch_chain_root_signature`:
/// reads the 8 slab root constants at `b0, space2`, updates scratch `u0, space2`, and writes
/// one summary dword to `res` (`u1, space0`). Distinct `piece_id` produces distinct PSOs so
/// `SetPipelineState` transitions are not collapsed by the driver.
fn piece_cs_hlsl(piece_id: usize) -> String {
    format!(
        "cbuffer ChainSlab : register(b0, space2) {{\n\
         \tuint4 slab_size;\n\
         \tuint4 slab_origin;\n\
         }};\n\
         RWByteAddressBuffer scratch : register(u0, space2);\n\
         RWByteAddressBuffer res : register(u1, space0);\n\
         [numthreads(64, 1, 1)]\n\
         void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {{\n\
         \tuint idx = ((gid.x + slab_origin.x) * 64u + gtid.x) & 1023u;\n\
         \tuint v = scratch.Load(idx * 4u) + (slab_size.x ^ {piece_id}u);\n\
         \tscratch.Store(idx * 4u, v);\n\
         \tif (gid.x == 0u && gtid.x == 0u) {{\n\
         \t\tres.Store({piece_id}u * 4u, v);\n\
         \t}}\n\
         }}\n"
    )
}

/// Deterministic SM 5.0 compute shader: 64 threads per group running a fixed 2048-step integer
/// LCG and writing one dword per thread modulo 1024 to root UAV `u0` (4 KiB buffer).
const SCREEN_CS_HLSL: &str = r#"
RWByteAddressBuffer dst : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x ^ 0x9e3779b9u;
    [loop]
    for (uint i = 0u; i < 2048u; ++i) {
        x = x * 1664525u + 1013904223u;
    }
    dst.Store((tid.x & 1023u) * 4u, x);
}
"#;

#[derive(Clone, Debug, PartialEq, Eq)]
struct AdapterCandidate {
    index: usize,
    name: String,
    vendor_id: u32,
    dedicated_vram: u64,
    software: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SummaryStats {
    n: usize,
    median: f64,
    q1: f64,
    q3: f64,
    iqr: f64,
    min: f64,
    max: f64,
}

fn is_discrete_rtx_adapter(candidate: &AdapterCandidate) -> bool {
    if candidate.software || candidate.dedicated_vram == 0 {
        return false;
    }
    let upper = candidate.name.to_ascii_uppercase();
    upper.contains("RTX") || (candidate.vendor_id == NVIDIA_VENDOR_ID && upper.contains("NVIDIA"))
}

fn select_discrete_rtx_index(candidates: &[AdapterCandidate]) -> Option<usize> {
    candidates
        .iter()
        .filter(|c| is_discrete_rtx_adapter(c))
        .max_by_key(|c| (c.name.to_ascii_uppercase().contains("RTX"), c.dedicated_vram))
        .map(|c| c.index)
}

fn select_highest_vram_hardware_index(candidates: &[AdapterCandidate]) -> Option<usize> {
    candidates
        .iter()
        .filter(|c| !c.software && c.dedicated_vram > 0)
        .max_by_key(|c| c.dedicated_vram)
        .map(|c| c.index)
}

fn percentile_r7(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_f64(samples: &[f64]) -> Option<SummaryStats> {
    if samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let q1 = percentile_r7(&sorted, 0.25);
    let median = percentile_r7(&sorted, 0.50);
    let q3 = percentile_r7(&sorted, 0.75);
    Some(SummaryStats {
        n: sorted.len(),
        median,
        q1,
        q3,
        iqr: q3 - q1,
        min: sorted[0],
        max: sorted[sorted.len() - 1],
    })
}

fn format_screen_metric_line(
    scope: &str,
    suite: &str,
    metric: &str,
    unit: &str,
    value: f64,
    samples: Option<&[f64]>,
    adapter: Option<&str>,
    meta: Value,
) -> String {
    let (label, caveat) = screen_label_and_caveat(scope);
    let payload = json!({
        "schema": "ucl-screen-metric",
        "version": 1,
        "scope": scope,
        "label": label,
        "caveat": caveat,
        "suite": suite,
        "metric": metric,
        "unit": unit,
        "direction": "lower_is_better",
        "value": value,
        "samples": samples,
        "adapter": adapter,
        "meta": meta,
    });
    format!("SCREEN_JSON {payload}")
}

fn format_screen_skip_line(scope: &str, suite: &str, metric: &str, reason: &str) -> String {
    let (label, caveat) = screen_label_and_caveat(scope);
    let payload = json!({
        "schema": "ucl-screen-skip",
        "version": 1,
        "scope": scope,
        "label": label,
        "caveat": caveat,
        "suite": suite,
        "metric": metric,
        "reason": reason,
    });
    format!("SCREEN_JSON {payload}")
}

fn env_usize_clamped(name: &str, default: usize, min: usize, max: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(default, |v| v.clamp(min, max))
}

fn process_private_bytes() -> Option<u64> {
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX = zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        let ok = K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&mut c as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
            c.cb,
        );
        (ok != 0).then(|| u64::try_from(c.PrivateUsage).unwrap_or(u64::MAX))
    }
}

unsafe fn enumerate_adapters() -> Result<Vec<(AdapterCandidate, IDXGIAdapter3)>, String> {
    let factory = CreateDXGIFactory1::<IDXGIFactory4>()
        .map_err(|e| format!("CreateDXGIFactory1 failed: {e}"))?;
    let mut out = Vec::new();
    for idx in 0..16u32 {
        let Ok(a1) = factory.EnumAdapters1(idx) else {
            break;
        };
        let Ok(desc) = a1.GetDesc1() else {
            continue;
        };
        let Ok(a3) = a1.cast::<IDXGIAdapter3>() else {
            continue;
        };
        let candidate = AdapterCandidate {
            index: out.len(),
            name: ucl::gpu::adapter::name(&desc),
            vendor_id: desc.VendorId,
            dedicated_vram: desc.DedicatedVideoMemory as u64,
            software: (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0,
        };
        out.push((candidate, a3));
    }
    Ok(out)
}

unsafe fn query_video_memory(adapter: &IDXGIAdapter3) -> Option<(u64, u64, u64, u64)> {
    let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    adapter
        .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)
        .ok()?;
    let (nl_usage, nl_budget) = adapter
        .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local)
        .ok()
        .map_or((0, 0), |_| (non_local.CurrentUsage, non_local.Budget));
    Some((local.CurrentUsage, local.Budget, nl_usage, nl_budget))
}

unsafe fn create_buffer(
    dev: &ID3D12Device,
    size: u64,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    uav: bool,
) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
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
    .map_err(|e| format!("CreateCommittedResource({heap:?}, {size}): {e}"))?;
    res.ok_or_else(|| "CreateCommittedResource returned null".to_string())
}

fn transition_barrier(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

struct EventGuard(HANDLE);

impl EventGuard {
    fn new() -> Result<Self, String> {
        let h = unsafe { CreateEventW(None, false, false, None) }
            .map_err(|e| format!("CreateEventW failed: {e}"))?;
        Ok(Self(h))
    }
}

impl Drop for EventGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

unsafe fn signal_and_wait(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    event: &EventGuard,
    target: u64,
) -> Result<(), String> {
    queue
        .Signal(fence, target)
        .map_err(|e| format!("CommandQueue::Signal failed: {e}"))?;
    if fence.GetCompletedValue() >= target {
        return Ok(());
    }
    fence
        .SetEventOnCompletion(target, event.0)
        .map_err(|e| format!("Fence::SetEventOnCompletion failed: {e}"))?;
    let status = WaitForSingleObject(event.0, FENCE_WAIT_MS);
    if status != WAIT_OBJECT_0 || fence.GetCompletedValue() < target {
        if let Err(reason) = dev.GetDeviceRemovedReason() {
            return Err(format!("D3D12 device removed during screen wait: {reason}"));
        }
        return Err(format!(
            "GPU fence wait timed out or failed (status={:#x}, completed={}, target={target})",
            status.0,
            fence.GetCompletedValue()
        ));
    }
    Ok(())
}

unsafe fn compile_screen_cs() -> Result<Vec<u8>, String> {
    let mut blob = None;
    D3DCompile(
        SCREEN_CS_HLSL.as_ptr() as *const c_void,
        SCREEN_CS_HLSL.len(),
        PCSTR::null(),
        None,
        None,
        PCSTR(b"main\0".as_ptr()),
        PCSTR(b"cs_5_0\0".as_ptr()),
        0,
        0,
        &mut blob,
        None,
    )
    .map_err(|e| format!("D3DCompile(cs_5_0) failed: {e}"))?;
    let blob = blob.ok_or_else(|| "D3DCompile returned null blob".to_string())?;
    Ok(std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()).to_vec())
}

// -----------------------------------------------------------------------------
// #[ignore] RAM / VRAM peak & cleanup driver baseline (`ucl-bench-ab.sh ... ram`)
// Note: raw OS/D3D12 driver baseline (branch-independent); does NOT exercise UCL paths.
// -----------------------------------------------------------------------------

#[test]
#[ignore = "pre-run RAM/VRAM peak & cleanup driver baseline (branch-independent); run via ucl-bench-ab.sh or --ignored --nocapture"]
fn ram_vram_peak_and_cleanup_screen() {
    let chunks = env_usize_clamped("UCL_SCREEN_RAM_CHUNKS", 4, 1, 16);
    let chunk_bytes = 16 * MB;
    let cpu_target_bytes = (chunks * chunk_bytes) as u64;
    let upload_chunks = (chunks / 2).max(1);

    // Pick highest-VRAM discrete hardware adapter if present (safe on both NVIDIA and AMD).
    let hw_adapter = unsafe { enumerate_adapters().ok() }.and_then(|list| {
        let candidates: Vec<AdapterCandidate> = list.iter().map(|(c, _)| c.clone()).collect();
        let best_idx = select_highest_vram_hardware_index(&candidates)?;
        list.into_iter().nth(best_idx)
    });

    let adapter_label = hw_adapter.as_ref().map(|(c, _)| c.name.as_str());

    // Create the D3D12 device BEFORE `guard` and BEFORE baseline sampling so:
    //  1) one-time driver DLL load overhead does not pollute the allocation/cleanup delta, and
    //  2) on unwind, `guard` (child heaps) drops BEFORE `dev_opt` (LIFO local drop order).
    let mut dev_opt: Option<ID3D12Device> = hw_adapter.as_ref().and_then(|(_, adapter)| {
        let unk: IUnknown = adapter.cast().ok()?;
        ucl::gpu::agility::create_device(Some(&unk), D3D_FEATURE_LEVEL_12_0).ok()
    });

    // RAII guard ensures all CPU buffers and D3D12 heaps are freed even on early panic.
    struct AllocGuard {
        cpu_bufs: Vec<Vec<u8>>,
        default_heaps: Vec<ID3D12Heap>,
        upload_heaps: Vec<ID3D12Heap>,
    }
    impl Drop for AllocGuard {
        fn drop(&mut self) {
            self.default_heaps.clear();
            self.upload_heaps.clear();
            self.cpu_bufs.clear();
        }
    }

    let mut guard = AllocGuard {
        cpu_bufs: Vec::with_capacity(chunks),
        default_heaps: Vec::with_capacity(chunks),
        upload_heaps: Vec::with_capacity(upload_chunks),
    };

    let ram_before = process_private_bytes().expect("K32GetProcessMemoryInfo must succeed");
    let vram_before = hw_adapter
        .as_ref()
        .and_then(|(_, adapter)| unsafe { query_video_memory(adapter) });

    // Phase 1: Allocate & fault every CPU page + create bounded DEFAULT and UPLOAD D3D12 heaps.
    for i in 0..chunks {
        let mut buf = vec![0u8; chunk_bytes];
        for off in (0..chunk_bytes).step_by(PAGE_BYTES) {
            buf[off] = ((i + (off >> 12)) & 0xff) as u8;
        }
        black_box(buf.as_ptr());
        guard.cpu_bufs.push(buf);
    }

    if let Some(dev) = dev_opt.as_ref() {
        unsafe {
            for _ in 0..chunks {
                let mut h: Option<ID3D12Heap> = None;
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: chunk_bytes as u64,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_NONE,
                };
                if dev.CreateHeap(&desc, &mut h).is_ok() {
                    if let Some(heap) = h {
                        guard.default_heaps.push(heap);
                    }
                }
            }
            for _ in 0..upload_chunks {
                let mut h: Option<ID3D12Heap> = None;
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: chunk_bytes as u64,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_NONE,
                };
                if dev.CreateHeap(&desc, &mut h).is_ok() {
                    if let Some(heap) = h {
                        guard.upload_heaps.push(heap);
                    }
                }
            }
        }
    }

    let ram_peak = process_private_bytes().expect("K32GetProcessMemoryInfo peak");
    let vram_peak = hw_adapter
        .as_ref()
        .and_then(|(_, adapter)| unsafe { query_video_memory(adapter) });
    let default_heaps_allocated = guard.default_heaps.len();
    let upload_heaps_allocated = guard.upload_heaps.len();

    // Phase 2: Free every allocation and drop the test device so WDDM releases heaps cleanly.
    drop(guard);
    let vram_after_heaps = hw_adapter
        .as_ref()
        .and_then(|(_, adapter)| unsafe { query_video_memory(adapter) });
    drop(dev_opt.take());
    std::thread::sleep(Duration::from_millis(50));

    let ram_after = process_private_bytes().expect("K32GetProcessMemoryInfo after free");
    let vram_after = hw_adapter
        .as_ref()
        .and_then(|(_, adapter)| unsafe { query_video_memory(adapter) });

    let ram_peak_delta = ram_peak.saturating_sub(ram_before);
    let ram_retained = ram_after.saturating_sub(ram_before);

    let ram_meta = json!({
        "before_bytes": ram_before,
        "peak_bytes": ram_peak,
        "after_bytes": ram_after,
        "cpu_target_bytes": cpu_target_bytes,
    });
    println!(
        "{}",
        format_screen_metric_line(
            SCOPE_DRIVER_BASELINE,
            "ram",
            "ram/private_peak_delta_bytes",
            "bytes",
            ram_peak_delta as f64,
            None,
            adapter_label,
            ram_meta.clone(),
        )
    );
    println!(
        "{}",
        format_screen_metric_line(
            SCOPE_DRIVER_BASELINE,
            "ram",
            "ram/private_retained_after_free_bytes",
            "bytes",
            ram_retained as f64,
            None,
            adapter_label,
            ram_meta,
        )
    );

    if let (Some((lb0, lbud, nlb0, nlbud)), Some((lpk, _, nlpk, _)), Some((la, _, nla, _))) =
        (vram_before, vram_peak, vram_after)
    {
        let local_peak_delta = lpk.saturating_sub(lb0);
        let local_retained = la.saturating_sub(lb0);
        let non_local_peak_delta = nlpk.saturating_sub(nlb0);
        let non_local_retained = nla.saturating_sub(nlb0);
        let after_heaps_local = vram_after_heaps.map(|(l, _, _, _)| l);
        let vram_meta = json!({
            "local_before_bytes": lb0,
            "local_peak_bytes": lpk,
            "local_after_heaps_bytes": after_heaps_local,
            "local_after_device_drop_bytes": la,
            "local_budget_bytes": lbud,
            "non_local_before_bytes": nlb0,
            "non_local_peak_bytes": nlpk,
            "non_local_after_bytes": nla,
            "non_local_budget_bytes": nlbud,
            "default_heaps": default_heaps_allocated,
            "upload_heaps": upload_heaps_allocated,
        });
        for (metric, val) in [
            ("vram/local_peak_delta_bytes", local_peak_delta),
            ("vram/local_retained_after_free_bytes", local_retained),
            ("vram/non_local_peak_delta_bytes", non_local_peak_delta),
            ("vram/non_local_retained_after_free_bytes", non_local_retained),
        ] {
            println!(
                "{}",
                format_screen_metric_line(
                    SCOPE_DRIVER_BASELINE,
                    "ram",
                    metric,
                    "bytes",
                    val as f64,
                    None,
                    adapter_label,
                    vram_meta.clone(),
                )
            );
        }
        assert!(
            la <= lpk.saturating_add(16 * MB as u64),
            "post-free local VRAM ({la}) unexpectedly exceeded peak ({lpk}) by >16 MiB"
        );
    } else {
        println!(
            "{}",
            format_screen_skip_line(
                SCOPE_DRIVER_BASELINE,
                "ram",
                "vram/local_peak_delta_bytes",
                "no discrete hardware adapter or QueryVideoMemoryInfo unavailable",
            )
        );
    }

    assert!(
        ram_peak >= ram_before,
        "peak private bytes ({ram_peak}) must be >= baseline ({ram_before})"
    );
    assert!(
        ram_retained < cpu_target_bytes,
        "CPU RAM cleanup did not release allocated pages: retained {ram_retained} bytes vs allocated {cpu_target_bytes} bytes"
    );
}

// -----------------------------------------------------------------------------
// #[ignore] Discrete RTX GPU timestamp driver baseline (`ucl-bench-ab.sh ... gpu`)
// Note: raw D3D12 driver baseline (branch-independent); does NOT exercise UCL paths.
// -----------------------------------------------------------------------------

#[test]
#[ignore = "pre-run RTX GPU timestamp driver baseline (branch-independent); run via ucl-bench-ab.sh or --ignored --nocapture"]
fn rtx_gpu_timestamp_screen() {
    let skip_both = |reason: &str| {
        println!(
            "{}",
            format_screen_skip_line(SCOPE_DRIVER_BASELINE, "gpu", "gpu/rtx_compute_direct_us", reason)
        );
        println!(
            "{}",
            format_screen_skip_line(SCOPE_DRIVER_BASELINE, "gpu", "gpu/rtx_compute_indirect_us", reason)
        );
    };

    let adapters = match unsafe { enumerate_adapters() } {
        Ok(list) => list,
        Err(err) => {
            skip_both(&format!("DXGI enumeration unavailable: {err}"));
            return;
        }
    };
    let candidates: Vec<AdapterCandidate> = adapters.iter().map(|(c, _)| c.clone()).collect();
    let Some(rtx_idx) = select_discrete_rtx_index(&candidates) else {
        skip_both("no discrete NVIDIA/RTX adapter found");
        return;
    };
    let (chosen_info, chosen_adapter) = adapters.into_iter().nth(rtx_idx).unwrap();
    let adapter_unk: IUnknown = match chosen_adapter.cast() {
        Ok(u) => u,
        Err(e) => {
            skip_both(&format!("adapter cast failed: {e}"));
            return;
        }
    };
    let dev = match ucl::gpu::agility::create_device(Some(&adapter_unk), D3D_FEATURE_LEVEL_12_0) {
        Ok(d) => d,
        Err(e) => {
            skip_both(&format!("D3D12 device creation failed on {}: {e}", chosen_info.name));
            return;
        }
    };

    let warmup = env_usize_clamped("UCL_SCREEN_GPU_WARMUP", 2, 1, 32);
    let samples = env_usize_clamped("UCL_SCREEN_GPU_SAMPLES", 7, 5, 64);
    let groups_x: u32 = 256;

    unsafe {
        let bytecode = compile_screen_cs().expect("compile deterministic compute screen shader");

        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("CreateCommandQueue(DIRECT)");
        let freq_hz = queue
            .GetTimestampFrequency()
            .expect("CommandQueue::GetTimestampFrequency");
        assert!(freq_hz > 0, "GPU timestamp frequency must be > 0");

        let param = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &param,
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut rs_blob = None;
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)
            .expect("D3D12SerializeRootSignature");
        let rs_blob = rs_blob.expect("serialized root signature blob");
        let rs_bytes = std::slice::from_raw_parts(
            rs_blob.GetBufferPointer() as *const u8,
            rs_blob.GetBufferSize(),
        );
        let root_sig: ID3D12RootSignature =
            dev.CreateRootSignature(0, rs_bytes).expect("CreateRootSignature");

        let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root_sig.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytecode.as_ptr() as *const c_void,
                BytecodeLength: bytecode.len(),
            },
            ..Default::default()
        };
        let pso_res: windows::core::Result<ID3D12PipelineState> =
            dev.CreateComputePipelineState(&pso_desc);
        ManuallyDrop::drop(&mut pso_desc.pRootSignature);
        let pso = pso_res.expect("CreateComputePipelineState");

        let uav_buf = create_buffer(
            &dev,
            4096,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            true,
        )
        .expect("UAV buffer");
        let uav_va = uav_buf.GetGPUVirtualAddress();

        // Indirect dispatch arguments ([groups_x, 1, 1]) copied to a DEFAULT buffer.
        let indirect_upload = create_buffer(
            &dev,
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            false,
        )
        .expect("indirect upload buffer");
        {
            let mut ptr = std::ptr::null_mut();
            indirect_upload
                .Map(0, None, Some(&mut ptr))
                .expect("map indirect upload");
            let args = [groups_x, 1u32, 1u32];
            std::ptr::copy_nonoverlapping(args.as_ptr(), ptr.cast::<u32>(), 3);
            indirect_upload.Unmap(0, None);
        }
        let indirect_buf = create_buffer(
            &dev,
            256,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            false,
        )
        .expect("indirect default buffer");

        let arg_desc = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            ..Default::default()
        };
        let sig_desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg_desc,
            NodeMask: 0,
        };
        let mut sig_opt: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(&sig_desc, None, &mut sig_opt)
            .expect("CreateCommandSignature(DISPATCH)");
        let cmd_sig = sig_opt.expect("dispatch command signature");

        let mut qh_opt: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 2,
                NodeMask: 0,
            },
            &mut qh_opt,
        )
        .expect("CreateQueryHeap(TIMESTAMP)");
        let query_heap = qh_opt.expect("timestamp query heap");

        let ts_readback = create_buffer(
            &dev,
            256,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            false,
        )
        .expect("timestamp readback buffer");

        let alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("CreateCommandAllocator");
        let list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso))
            .expect("CreateCommandList");
        let fence: ID3D12Fence = dev
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("CreateFence");
        let event = EventGuard::new().expect("EventGuard");
        let mut fence_val = 0u64;

        // Upload indirect args once and transition into INDIRECT_ARGUMENT state.
        list.CopyBufferRegion(&indirect_buf, 0, &indirect_upload, 0, 12);
        list.ResourceBarrier(&[transition_barrier(
            &indirect_buf,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        )]);
        list.Close().expect("Close(init)");
        let init_cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
        queue.ExecuteCommandLists(&[Some(init_cl)]);
        fence_val += 1;
        signal_and_wait(&dev, &queue, &fence, &event, fence_val).expect("wait init upload");

        let mut run_workload = |metric_name: &str, indirect: bool| {
            let mut measured_us = Vec::with_capacity(samples);
            for iter in 0..(warmup + samples) {
                alloc.Reset().expect("CommandAllocator::Reset");
                list.Reset(&alloc, Some(&pso)).expect("CommandList::Reset");
                list.SetComputeRootSignature(&root_sig);
                list.SetPipelineState(&pso);
                list.SetComputeRootUnorderedAccessView(0, uav_va);
                list.EndQuery(&query_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                if indirect {
                    list.ExecuteIndirect(
                        &cmd_sig,
                        1,
                        &indirect_buf,
                        0,
                        None::<&ID3D12Resource>,
                        0,
                    );
                } else {
                    list.Dispatch(groups_x, 1, 1);
                }
                list.EndQuery(&query_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(
                    &query_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &ts_readback,
                    0,
                );
                list.Close().expect("CommandList::Close");
                let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
                queue.ExecuteCommandLists(&[Some(cl)]);
                fence_val += 1;
                signal_and_wait(&dev, &queue, &fence, &event, fence_val)
                    .expect("wait timestamp submission");

                if iter < warmup {
                    continue;
                }
                let mut ptr = std::ptr::null_mut();
                ts_readback
                    .Map(0, None, Some(&mut ptr))
                    .expect("map timestamp readback");
                let stamps = std::slice::from_raw_parts(ptr.cast::<u64>(), 2);
                let ticks = stamps[1].saturating_sub(stamps[0]);
                ts_readback.Unmap(0, None);
                let us = ticks as f64 * 1_000_000.0 / freq_hz as f64;
                measured_us.push(us);
            }

            let summary = summarize_f64(&measured_us).expect("finite GPU timestamp samples");
            assert!(
                summary.n >= 5,
                "GPU screen must record N >= 5 measured samples (got {})",
                summary.n
            );
            assert!(
                summary.median > 0.0,
                "GPU timestamp median must be > 0 us on discrete RTX adapter"
            );
            let meta = json!({
                "warmup_dropped": warmup,
                "samples_n": summary.n,
                "median_us": summary.median,
                "iqr_us": summary.iqr,
                "min_us": summary.min,
                "max_us": summary.max,
                "timestamp_hz": freq_hz,
                "groups": [groups_x, 1, 1],
                "indirect": indirect,
                "dedicated_vram_mb": chosen_info.dedicated_vram >> 20,
            });
            println!(
                "{}",
                format_screen_metric_line(
                    SCOPE_DRIVER_BASELINE,
                    "gpu",
                    metric_name,
                    "us",
                    summary.median,
                    Some(&measured_us),
                    Some(&chosen_info.name),
                    meta,
                )
            );
        };

        run_workload("gpu/rtx_compute_direct_us", false);
        run_workload("gpu/rtx_compute_indirect_us", true);
    }
}

// -----------------------------------------------------------------------------
// #[ignore] UCL-exercising indirect dispatch-chain GPU screen (`ucl-bench-ab.sh ... ucl_gpu`)
// Drives UCL's actual `INDIRECT_SLICER` + `pso::record_dispatch_chain_indirect` +
// `pso::restore_indirect_commands` path with P = 7 distinct compute pieces and real null UAV barriers.
// -----------------------------------------------------------------------------

#[test]
#[ignore = "pre-run UCL indirect dispatch-chain GPU screen (exercises UCL path); run via ucl-bench-ab.sh ... ucl_gpu"]
fn ucl_dispatch_chain_indirect_screen() {
    const METRICS: [&str; 4] = [
        "ucl_gpu/dispatch_chain_r16_p7_active1_us",
        "ucl_gpu/dispatch_chain_r8_p7_active1_us",
        "ucl_gpu/dispatch_chain_r16_p7_active4_us",
        "ucl_gpu/dispatch_chain_default_p7_active1_us",
    ];
    let skip_all = |reason: &str| {
        for metric in METRICS {
            println!("{}", format_screen_skip_line(SCOPE_UCL_PATH, "ucl_gpu", metric, reason));
        }
    };

    if let Err(err) = ucl::gpu::recomp::dxc::location() {
        skip_all(&format!("DXC unavailable: {err}"));
        return;
    }

    let adapters = match unsafe { enumerate_adapters() } {
        Ok(list) => list,
        Err(err) => {
            skip_all(&format!("DXGI enumeration unavailable: {err}"));
            return;
        }
    };
    let candidates: Vec<AdapterCandidate> = adapters.iter().map(|(c, _)| c.clone()).collect();
    let Some(rtx_idx) = select_discrete_rtx_index(&candidates) else {
        skip_all("no discrete NVIDIA/RTX adapter found");
        return;
    };
    let (chosen_info, chosen_adapter) = adapters.into_iter().nth(rtx_idx).unwrap();
    let adapter_unk: IUnknown = match chosen_adapter.cast() {
        Ok(u) => u,
        Err(e) => {
            skip_all(&format!("adapter cast failed: {e}"));
            return;
        }
    };
    let dev = match ucl::gpu::agility::create_device(Some(&adapter_unk), D3D_FEATURE_LEVEL_12_0) {
        Ok(d) => d,
        Err(e) => {
            skip_all(&format!("D3D12 device creation failed on {}: {e}", chosen_info.name));
            return;
        }
    };

    let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    let sm_ok = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            &mut sm as *mut _ as *mut c_void,
            size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() as u32,
        )
        .is_ok()
    } && sm.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    if !sm_ok {
        skip_all(&format!("{} lacks Shader Model 6.6 required by UCL dispatch-chain root signature", chosen_info.name));
        return;
    }

    let chain_screen = match ucl::gpu::recomp::pso::IndirectDispatchChainScreen::new(&dev) {
        Ok(s) => s,
        Err(e) => {
            skip_all(&format!("IndirectDispatchChainScreen setup failed: {e}"));
            return;
        }
    };

    let warmup = env_usize_clamped("UCL_SCREEN_GPU_WARMUP", 2, 1, 32);
    let samples = env_usize_clamped("UCL_SCREEN_GPU_SAMPLES", 7, 5, 64);
    let default_rounds = ucl::hle::d3d12x::real::configured_indirect_rounds();
    let most: u64 = 16;

    unsafe {
        // Build P = 7 distinct piece PSOs matching UCL's chain root signature.
        let mut pieces = Vec::with_capacity(DISPATCH_CHAIN_PIECES);
        for piece_id in 0..DISPATCH_CHAIN_PIECES {
            let hlsl = piece_cs_hlsl(piece_id);
            let dxil = ucl::gpu::recomp::dxc::compile(&hlsl, "main", "cs_6_6", &[])
                .expect("DXC compile dispatch-chain piece shader");
            let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(chain_screen.root_signature.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr() as *const c_void,
                    BytecodeLength: dxil.len(),
                },
                ..Default::default()
            };
            let pso_res: windows::core::Result<ID3D12PipelineState> =
                dev.CreateComputePipelineState(&pso_desc);
            ManuallyDrop::drop(&mut pso_desc.pRootSignature);
            pieces.push(pso_res.expect("CreateComputePipelineState(piece)"));
        }

        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("CreateCommandQueue(DIRECT)");
        let freq_hz = queue
            .GetTimestampFrequency()
            .expect("CommandQueue::GetTimestampFrequency");
        assert!(freq_hz > 0, "GPU timestamp frequency must be > 0");

        let cbv_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("CreateDescriptorHeap(CBV_SRV_UAV)");
        let smp_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("CreateDescriptorHeap(SAMPLER)");

        let scratch_buf = create_buffer(
            &dev,
            4096,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            true,
        )
        .expect("dispatch-chain scratch buffer");
        let res_buf = create_buffer(
            &dev,
            4096,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            true,
        )
        .expect("dispatch-chain res buffer");
        let scratch_va = scratch_buf.GetGPUVirtualAddress();
        let res_va = res_buf.GetGPUVirtualAddress();

        // Two indirect Dispatch arg triples in one GPU-local SRV buffer:
        //   offset   0 -> [16, 1, 1] (with most=16 => 1 active round)
        //   offset 256 -> [64, 1, 1] (with most=16 => 4 active rounds)
        let args_upload = create_buffer(
            &dev,
            512,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            false,
        )
        .expect("dispatch-chain args upload");
        {
            let mut ptr = std::ptr::null_mut();
            args_upload.Map(0, None, Some(&mut ptr)).expect("map args upload");
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 512);
            let active1 = [16u32, 1, 1];
            let active4 = [64u32, 1, 1];
            std::ptr::copy_nonoverlapping(active1.as_ptr(), ptr.cast::<u32>(), 3);
            std::ptr::copy_nonoverlapping(active4.as_ptr(), ptr.cast::<u32>().add(64), 3);
            args_upload.Unmap(0, None);
        }
        let args_buf = create_buffer(
            &dev,
            512,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            false,
        )
        .expect("dispatch-chain args buffer");

        let mut qh_opt: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: 2,
                NodeMask: 0,
            },
            &mut qh_opt,
        )
        .expect("CreateQueryHeap(TIMESTAMP)");
        let query_heap = qh_opt.expect("timestamp query heap");

        let ts_readback = create_buffer(
            &dev,
            256,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            false,
        )
        .expect("timestamp readback buffer");

        let alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("CreateCommandAllocator");
        let list: ID3D12GraphicsCommandList = dev
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .expect("CreateCommandList");
        let fence: ID3D12Fence = dev
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("CreateFence");
        let event = EventGuard::new().expect("EventGuard");
        let mut fence_val = 0u64;

        // Upload args once and transition into NON_PIXEL_SHADER_RESOURCE for INDIRECT_SLICER SRV.
        list.CopyBufferRegion(&args_buf, 0, &args_upload, 0, 512);
        list.ResourceBarrier(&[transition_barrier(
            &args_buf,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        list.Close().expect("Close(init)");
        let init_cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
        queue.ExecuteCommandLists(&[Some(init_cl)]);
        fence_val += 1;
        signal_and_wait(&dev, &queue, &fence, &event, fence_val).expect("wait init args");

        let mut run_case = |metric_name: &str, rounds: u32, active_rounds: u32, args_offset: u64| {
            let commands = ucl::gpu::recomp::pso::IndirectDispatchChainScreen::alloc_commands(&dev, rounds)
                .expect("alloc_commands for UCL dispatch chain");
            let args_va = args_buf.GetGPUVirtualAddress() + args_offset;
            let mut measured_us = Vec::with_capacity(samples);

            for iter in 0..(warmup + samples) {
                alloc.Reset().expect("CommandAllocator::Reset");
                list.Reset(&alloc, None).expect("CommandList::Reset");
                list.SetDescriptorHeaps(&[Some(cbv_heap.clone()), Some(smp_heap.clone())]);
                list.EndQuery(&query_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                chain_screen
                    .record(
                        &list,
                        args_va,
                        rounds,
                        most,
                        &commands,
                        &scratch_buf,
                        pieces.iter(),
                        |list, rs| {
                            list.SetComputeRootSignature(rs);
                            list.SetComputeRootUnorderedAccessView(0, scratch_va);
                            list.SetComputeRootUnorderedAccessView(1, res_va);
                            for slot in 2..6 {
                                list.SetComputeRootUnorderedAccessView(slot, scratch_va);
                            }
                        },
                    )
                    .expect("IndirectDispatchChainScreen::record");
                list.EndQuery(&query_heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.ResolveQueryData(
                    &query_heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    2,
                    &ts_readback,
                    0,
                );
                list.Close().expect("CommandList::Close");
                let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
                queue.ExecuteCommandLists(&[Some(cl)]);
                fence_val += 1;
                signal_and_wait(&dev, &queue, &fence, &event, fence_val)
                    .expect("wait UCL dispatch-chain submission");

                if iter < warmup {
                    continue;
                }
                let mut ptr = std::ptr::null_mut();
                ts_readback
                    .Map(0, None, Some(&mut ptr))
                    .expect("map timestamp readback");
                let stamps = std::slice::from_raw_parts(ptr.cast::<u64>(), 2);
                let ticks = stamps[1].saturating_sub(stamps[0]);
                ts_readback.Unmap(0, None);
                measured_us.push(ticks as f64 * 1_000_000.0 / freq_hz as f64);
            }

            let summary = summarize_f64(&measured_us).expect("finite UCL GPU timestamp samples");
            assert!(
                summary.n >= 5,
                "UCL GPU screen must record N >= 5 measured samples (got {})",
                summary.n
            );
            assert!(
                summary.median > 0.0,
                "UCL dispatch-chain GPU timestamp median must be > 0 us"
            );
            let meta = json!({
                "rounds": rounds,
                "pieces": DISPATCH_CHAIN_PIECES,
                "active_rounds": active_rounds,
                "empty_rounds": rounds.saturating_sub(active_rounds),
                "most_groups_per_round": most,
                "warmup_dropped": warmup,
                "samples_n": summary.n,
                "median_us": summary.median,
                "iqr_us": summary.iqr,
                "min_us": summary.min,
                "max_us": summary.max,
                "timestamp_hz": freq_hz,
                "dedicated_vram_mb": chosen_info.dedicated_vram >> 20,
            });
            println!(
                "{}",
                format_screen_metric_line(
                    SCOPE_UCL_PATH,
                    "ucl_gpu",
                    metric_name,
                    "us",
                    summary.median,
                    Some(&measured_us),
                    Some(&chosen_info.name),
                    meta,
                )
            );
        };

        run_case("ucl_gpu/dispatch_chain_r16_p7_active1_us", 16, 1, 0);
        run_case("ucl_gpu/dispatch_chain_r8_p7_active1_us", 8, 1, 0);
        run_case("ucl_gpu/dispatch_chain_r16_p7_active4_us", 16, 4, 256);
        run_case("ucl_gpu/dispatch_chain_default_p7_active1_us", default_rounds, 1, 0);
    }
}

// -----------------------------------------------------------------------------
// Pure unit tests (run without GPU, always executed by `cargo test --test pre_run_screen`)
// -----------------------------------------------------------------------------

#[test]
fn rtx_adapter_selection_prefers_highest_vram_rtx_and_skips_non_rtx() {
    let warp = AdapterCandidate {
        index: 0,
        name: "Microsoft Basic Render Driver".into(),
        vendor_id: 0x1414,
        dedicated_vram: 0,
        software: true,
    };
    let igpu = AdapterCandidate {
        index: 1,
        name: "AMD Radeon(TM) Graphics".into(),
        vendor_id: 0x1002,
        dedicated_vram: 512 * MB as u64,
        software: false,
    };
    let amd_dgpu = AdapterCandidate {
        index: 2,
        name: "AMD Radeon RX 9070 XT".into(),
        vendor_id: 0x1002,
        dedicated_vram: 16 * 1024 * MB as u64,
        software: false,
    };
    let rtx_small = AdapterCandidate {
        index: 3,
        name: "NVIDIA GeForce RTX 3060".into(),
        vendor_id: NVIDIA_VENDOR_ID,
        dedicated_vram: 12 * 1024 * MB as u64,
        software: false,
    };
    let rtx_big = AdapterCandidate {
        index: 4,
        name: "NVIDIA GeForce RTX 5070 Ti".into(),
        vendor_id: NVIDIA_VENDOR_ID,
        dedicated_vram: 16 * 1024 * MB as u64,
        software: false,
    };

    assert_eq!(select_discrete_rtx_index(&[warp.clone(), igpu.clone(), amd_dgpu.clone()]), None);
    assert_eq!(
        select_discrete_rtx_index(&[warp.clone(), igpu.clone(), amd_dgpu.clone(), rtx_small.clone(), rtx_big.clone()]),
        Some(4)
    );
    assert_eq!(
        select_highest_vram_hardware_index(&[warp, igpu, amd_dgpu]),
        Some(2)
    );
}

#[test]
fn quantile_summary_matches_r7_median_and_iqr() {
    let s = summarize_f64(&[10.0, 14.0, 12.0, 11.0, 13.0]).unwrap();
    assert_eq!(s.n, 5);
    assert!((s.median - 12.0).abs() < 1e-12);
    assert!((s.q1 - 11.0).abs() < 1e-12);
    assert!((s.q3 - 13.0).abs() < 1e-12);
    assert!((s.iqr - 2.0).abs() < 1e-12);
    assert!((s.min - 10.0).abs() < 1e-12);
    assert!((s.max - 14.0).abs() < 1e-12);
    assert!(summarize_f64(&[]).is_none());
    assert!(summarize_f64(&[1.0, f64::NAN]).is_none());
}

#[test]
fn screen_json_lines_carry_pre_run_screen_label_and_parse() {
    let baseline_line = format_screen_metric_line(
        SCOPE_DRIVER_BASELINE,
        "gpu",
        "gpu/rtx_compute_direct_us",
        "us",
        123.4,
        Some(&[120.0, 122.0, 123.4, 125.0, 126.0]),
        Some("NVIDIA GeForce RTX 5070 Ti"),
        json!({"warmup_dropped": 2}),
    );
    assert!(baseline_line.starts_with("SCREEN_JSON "));
    assert!(!baseline_line.to_ascii_lowercase().contains("fps gain"));
    let parsed: Value = serde_json::from_str(&baseline_line["SCREEN_JSON ".len()..]).unwrap();
    assert_eq!(parsed["schema"], "ucl-screen-metric");
    assert_eq!(parsed["version"], 1);
    assert_eq!(parsed["scope"], "driver_baseline");
    assert_eq!(parsed["label"], DRIVER_BASELINE_LABEL);
    assert!(parsed["label"].as_str().unwrap().contains("driver baseline, branch-independent"));
    assert_eq!(parsed["metric"], "gpu/rtx_compute_direct_us");
    assert_eq!(parsed["unit"], "us");

    let ucl_line = format_screen_metric_line(
        SCOPE_UCL_PATH,
        "ucl_gpu",
        "ucl_gpu/dispatch_chain_r16_p7_active1_us",
        "us",
        410.0,
        Some(&[400.0, 405.0, 410.0, 415.0, 420.0]),
        Some("NVIDIA GeForce RTX 3060"),
        json!({"rounds": 16, "pieces": 7, "active_rounds": 1}),
    );
    assert!(ucl_line.starts_with("SCREEN_JSON "));
    assert!(!ucl_line.to_ascii_lowercase().contains("fps gain"));
    let parsed_ucl: Value = serde_json::from_str(&ucl_line["SCREEN_JSON ".len()..]).unwrap();
    assert_eq!(parsed_ucl["scope"], "ucl_path");
    assert_eq!(parsed_ucl["label"], UCL_PATH_LABEL);
    assert!(parsed_ucl["label"].as_str().unwrap().contains("exercises UCL path"));

    let skip_line = format_screen_skip_line(
        SCOPE_DRIVER_BASELINE,
        "gpu",
        "gpu/rtx_compute_direct_us",
        "no discrete RTX adapter",
    );
    assert!(skip_line.starts_with("SCREEN_JSON "));
    assert!(!skip_line.to_ascii_lowercase().contains("fps gain"));
    let parsed_skip: Value = serde_json::from_str(&skip_line["SCREEN_JSON ".len()..]).unwrap();
    assert_eq!(parsed_skip["schema"], "ucl-screen-skip");
    assert_eq!(parsed_skip["scope"], "driver_baseline");
    assert_eq!(parsed_skip["label"], DRIVER_BASELINE_LABEL);
}

#[test]
fn dispatch_chain_piece_hlsl_binds_chain_abi_and_varies_by_piece() {
    let p0 = piece_cs_hlsl(0);
    let p6 = piece_cs_hlsl(6);
    assert_ne!(p0, p6);
    for src in [&p0, &p6] {
        assert!(src.contains("register(b0, space2)"));
        assert!(src.contains("register(u0, space2)"));
        assert!(src.contains("register(u1, space0)"));
    }
    assert!(p0.contains("0u"));
    assert!(p6.contains("6u"));
}
