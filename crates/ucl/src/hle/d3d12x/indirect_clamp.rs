//! Indirect compute dispatches with group counts D3D12 takes (`UCL_CLAMP_INDIRECT=1`: on).
//!
//! The console runs up to 2^32 − 1 groups a dimension; D3D12 takes 65 535, and past that the
//! dispatch is undefined – on an NVIDIA GPU it ran on until the driver reset the device
//! (0x887A0006). A retail game's world loading dispatches a compute program indirectly with
//! 72 512 × 1 × 1 and 75 072 × 1 × 1 groups, counts another dispatch wrote, so the CPU never sees
//! them.
//!
//! Before such a dispatch a one-thread pass reads its three counts and writes the ones to
//! dispatch into a slot of UCL's own buffer: more than 65 535 in X with 1 in Y folded into Y,
//! with the console's count written into the dispatch's io (`recomp::IO_GROUP_LIMIT`: the
//! program takes its group in X from both and leaves out the groups past the count), any other
//! count past 65 535 clamped. The dispatch then reads the slot. How many were folded and clamped,
//! and the latest counts, are kept in the buffer's first 32 bytes and logged now and then (the
//! buffer is CPU-visible memory, a custom heap).
//!
//! Counts that need folding or clamping and still give more groups in all than a dispatch may
//! have (`indirect_guard::max_groups`) are not counts: the bits of 1.0f in X are 16 257 rows of
//! 65 535 groups once folded. Such a dispatch gets no groups (`bind::fold` decides the same on
//! the CPU).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Slots of 16 bytes after the header; reused in turn (a slot is read by the dispatch recorded
/// right after it is written, long before 65 536 more indirect dispatches come).
const SLOTS: u64 = 1 << 16;
/// Counts clamped (count, the last x, y, z), folded (count, the last x) and left out (count,
/// the last x) – 32 bytes.
const HEADER: u64 = 32;

const HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1), UAV(u2)"
cbuffer C : register(b0) { uint slot; uint bound; };
RWByteAddressBuffer src : register(u0);
RWByteAddressBuffer dst : register(u1);
RWByteAddressBuffer io : register(u2);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint3 g = src.Load3(0);
    uint3 c;
    uint folded = 0u;
    // rows of 65 535 groups (a ceiling without an addition that could wrap near 2^32)
    uint rows = g.x / 65535u + (g.x % 65535u != 0u ? 1u : 0u);
    if (g.x > 65535u && g.y == 1u && g.z <= 65535u && rows <= 65535u) {
        // more groups in X than D3D12 takes: folded into Y, the program told the count
        // (as `bind::fold` does on the CPU)
        folded = g.x;
        c = uint3(65535u, rows, g.z);
    } else {
        c = min(g, 65535u);
    }
    // more groups in all than a dispatch may have (`bound`: the guard's, and the one row more a
    // fold can add): what lies where the counts should be is something else, and nothing runs.
    // (No count is over 65 535 here, so the product of two fits 32 bits.)
    bool left = any(c != g) && c.z != 0u && c.x * c.y > bound / c.z;
    if (left) {
        folded = 0u;
        c = uint3(0u, 0u, 0u);
    }
    io.Store(0, folded);
    if (left) {
        uint n;
        dst.InterlockedAdd(24, 1, n);
        dst.Store(28, g.x);
    } else if (folded != 0u) {
        uint n;
        dst.InterlockedAdd(16, 1, n);
        dst.Store(20, g.x);
    } else if (any(c != g)) {
        uint n;
        dst.InterlockedAdd(0, 1, n);
        dst.Store3(4, g);
    }
    dst.Store3(32 + slot * 16, c);
}
"#;

struct Clamp {
    rs: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    buf: ID3D12Resource,
    gpu: u64,
    cpu: *const u32,
}
// SAFETY: D3D12 objects are free-threaded; `cpu` is the persistent map of `buf`, only read
unsafe impl Send for Clamp {}
unsafe impl Sync for Clamp {}

/// `UCL_CLAMP_INDIRECT=1`. Off unless asked for: with the pass on, a retail title's first world
/// frames ended in a device removal on an NVIDIA GPU (0x887A0006 eight seconds after the pass
/// first ran, the driver's breadcrumbs inside a Dispatch; a run of the same build with the pass
/// off had none). Arguments that are not counts reach the pass there (0 x 1 065 353 216 x 16 was
/// logged), which is what the bound on the groups in all is for – until a run with the pass on
/// shows that this was all of it, the counts go to the PC as the title gave them.
pub fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var("UCL_CLAMP_INDIRECT").is_ok_and(|v| v.trim() == "1"))
}

fn get(list: &ID3D12GraphicsCommandList) -> Option<&'static Clamp> {
    static C: OnceLock<Option<Clamp>> = OnceLock::new();
    C.get_or_init(|| match unsafe { make(list) } {
        Ok(c) => {
            crate::xlog_info!("D3D12.X: indirect dispatches past 65535 groups a dimension are folded or clamped on the GPU");
            Some(c)
        }
        Err(e) => {
            crate::xlog_warn!("D3D12.X: indirect dispatches are not clamped: {e}");
            None
        }
    })
    .as_ref()
}

unsafe fn make(list: &ID3D12GraphicsCommandList) -> Result<Clamp, String> {
    let mut dev: Option<ID3D12Device> = None;
    list.GetDevice(&mut dev).map_err(|e| e.to_string())?;
    let dev = dev.ok_or("no device")?;
    let dxil = crate::gpu::recomp::dxc::compile(HLSL, "main", "cs_6_0", &[])?;
    let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).map_err(|e| format!("root signature: {e}"))?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const c_void, BytecodeLength: dxil.len() },
        ..Default::default()
    };
    let pso: Result<ID3D12PipelineState, _> = dev.CreateComputePipelineState(&desc);
    drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    let pso = pso.map_err(|e| format!("pipeline: {e}"))?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let bdesc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: HEADER + SLOTS * 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf).map_err(|e| format!("buffer: {e}"))?;
    let buf = buf.ok_or("buffer")?;
    let mut p: *mut c_void = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut p)).map_err(|e| format!("map: {e}"))?;
    std::ptr::write_bytes(p as *mut u8, 0, HEADER as usize);
    Ok(Clamp { rs, pso, gpu: buf.GetGPUVirtualAddress(), buf, cpu: p as *const u32 })
}

fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Before one indirect dispatch whose counts are at `args` + `off` (a buffer that takes UAV
/// access): the counts as D3D12 takes them – more than 65 535 in X (1 in Y) folded into Y with
/// the console's count written to `io_limit` (the dispatch's `recomp::IO_GROUP_LIMIT` word, 0
/// otherwise), any other count past 65 535 clamped – in a slot of UCL's buffer, which is
/// returned with the slot's offset, in INDIRECT_ARGUMENT state; `done` returns it to UAV after
/// the dispatch. None: left as it was (the caller dispatches from `args`). The list's compute
/// root signature, root arguments and pipeline are changed: the caller sets its own again.
pub unsafe fn before(list: &ID3D12GraphicsCommandList, args: usize, off: u64, io_limit: u64) -> Option<(usize, u64)> {
    if !enabled() {
        return None;
    }
    pass(list, args, off, io_limit, super::indirect_guard::max_groups())
}

/// Resolve the checked PC GPU VA of the 12-byte indirect dispatch record (`args` + `off`) for
/// `clamp`'s compute shader. Uses the resource's native PC GPU VA (never an adopted console
/// address), requires 4-byte alignment and `off + 12 <= width`, and checks VA addition overflow.
pub(super) fn clamp_arg_va(native_va: Option<u64>, off: u64, width: u64) -> Option<u64> {
    if off % 4 != 0 || off.checked_add(12).is_none_or(|end| end > width) {
        return None;
    }
    native_va
        .filter(|&v| v != 0)
        .and_then(|v| v.checked_add(off))
        .filter(|&v| v % 4 == 0)
}

/// Resolve the native PC GPU VA for `indirect_clamp::pass` (slot 11's `make_split` already routes UCL
/// callers to the PC arm), rejecting zero base VA, overflow, misalignment, and out-of-range reads.
pub(super) unsafe fn resolve_clamp_arg_va(res: &ID3D12Resource, off: u64, width: u64) -> Option<u64> {
    let base_va = res.GetGPUVirtualAddress();
    clamp_arg_va((base_va != 0).then_some(base_va), off, width)
}

/// `before` with the pass on and `most` groups in all for a dispatch it folds or clamps.
unsafe fn pass(list: &ID3D12GraphicsCommandList, args: usize, off: u64, io_limit: u64, most: u32) -> Option<(usize, u64)> {
    let raw = args as *mut c_void;
    let res = ID3D12Resource::from_raw_borrowed(&raw)?;
    let d = res.GetDesc();
    if super::va_checks::on() && d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && super::va_checks::args_past_width(off, 12, d.Width) {
        super::va_checks::note(
            super::va_checks::Site::IndirectClamp,
            super::va_checks::Reason::PastEnd,
            || super::va_checks::Detail {
                console: super::real::console_buffer(args).map_or(0, |(p, _)| p as u64),
                pc: 0,
                bytes: 12,
                cover: super::va_checks::Cover::PcBuffer { room: d.Width.saturating_sub(off) },
                list: list.as_raw() as usize,
                label: 0,
                cause: None,
            },
        );
    }
    if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || off % 4 != 0
        || off.checked_add(12).is_none_or(|end| end > d.Width)
    {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: an indirect dispatch's arguments ({:?}, flags {:#x}, offset {off:#x}) cannot be clamped", d.Dimension, d.Flags.0);
        }
        return None;
    }
    let arg_va = resolve_clamp_arg_va(res, off, d.Width)?;
    let c = get(list)?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let slot = NEXT.fetch_add(1, Ordering::Relaxed) % SLOTS;
    // Dedicated non-console PC buffer (e.g. `indirect_guard`'s `g.out`, already verified
    // ALLOW_UNORDERED_ACCESS above): scope the input UAV barrier to `res`. Console buffers alias
    // UMA memory windows across distinct ID3D12Resources, so keep global UAV(NULL) for those.
    let scoped_src = if super::barrier_stats::scoped_indirect_barriers_enabled()
        && super::real::console_buffer(args).is_none()
    {
        Some(res.clone())
    } else {
        None
    };
    // the counts were written as UAVs just before (by `indirect_guard`'s pass): read after that
    if let Some(res_src) = scoped_src {
        let mut uav_in = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(res_src)),
                }),
            },
        };
        super::barrier_stats::note_uav_scoped_two_pass();
        super::barrier_stats::note_uav_null_elided_scoped(1);
        super::barrier_stats::note_pc_barrier_batch(0, 0);
        list.ResourceBarrier(&[std::ptr::read(&uav_in)]);
        std::mem::ManuallyDrop::drop(&mut (*uav_in.Anonymous.UAV).pResource);
    } else if !super::list_x::enhanced_barriers::emit_pre_indirect_helper_barrier(list.as_raw()) {
        let uav_in = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        super::barrier_stats::note_uav_null(super::barrier_stats::UavNullOrigin::GuardClamp);
        super::barrier_stats::note_pc_barrier_batch(0, 0);
        list.ResourceBarrier(&[uav_in]);
    }
    // COMMON at the list's start: promoted to UAV by its first use
    list.SetComputeRootSignature(&c.rs);
    super::bind::invalidate_pc_root_cache(list.as_raw(), false);
    set_pipeline(list, &c.pso);
    list.SetComputeRoot32BitConstant(0, slot as u32, 0);
    // (as `bind::fold_counts_within` bounds the product)
    list.SetComputeRoot32BitConstant(0, most.saturating_add(crate::gpu::recomp::FOLD_X), 1);
    list.SetComputeRootUnorderedAccessView(1, arg_va);
    list.SetComputeRootUnorderedAccessView(2, c.gpu);
    list.SetComputeRootUnorderedAccessView(3, io_limit);
    super::bind::mark_uav_dirty(list.as_raw());
    list.Dispatch(1, 1, 1);
    // the slot for the dispatch's arguments (`c.buf` is private, COMMON-initial); emit
    // `D3D12_BUFFER_BARRIER` only when `UCL_ENHANCED_TP_BUF_BARRIER=1`, otherwise pair an
    // enhanced `D3D12_GLOBAL_BARRIER` (when Enhanced Barriers are on) with legacy transitions
    // on `c.buf` so `buf=0` holds strictly with zero enhanced/legacy mixing.
    emit_clamp_post_dispatch_barrier(list, &c.buf);
    report(c);
    Some((c.buf.as_raw() as usize, HEADER + slot * 16))
}

unsafe fn emit_clamp_post_dispatch_barrier(list: &ID3D12GraphicsCommandList, buf: &ID3D12Resource) {
    let tp_buf_enabled = super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled();
    if tp_buf_enabled
        && super::list_x::enhanced_barriers::emit_buffer_and_global_barrier(
            list.as_raw(),
            buf,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            super::list_x::enhanced_barriers::split_chain_inter_piece_barrier(),
        )
    {
        return;
    }
    if !tp_buf_enabled
        && super::list_x::enhanced_barriers::emit_global_barrier(
            list.as_raw(),
            super::list_x::enhanced_barriers::split_chain_inter_piece_barrier(),
        )
    {
        barrier(list, buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        return;
    }
    let uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    barrier(list, buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    super::barrier_stats::note_uav_null(super::barrier_stats::UavNullOrigin::GuardClamp);
    super::barrier_stats::note_pc_barrier_batch(0, 0);
    list.ResourceBarrier(std::slice::from_ref(&uav));
}

unsafe fn emit_clamp_done_barrier(list: &ID3D12GraphicsCommandList, buf: &ID3D12Resource) {
    if !(super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
        && super::list_x::enhanced_barriers::emit_buffer_barrier(
            list.as_raw(),
            buf,
            D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        ))
    {
        barrier(list, buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
}

/// After the dispatch `before` clamped: UCL's buffer back in UAV state.
pub unsafe fn done(list: &ID3D12GraphicsCommandList) {
    if let Some(c) = get(list) {
        emit_clamp_done_barrier(list, &c.buf);
    }
}

/// The pass's pipeline on `list`: on a list UCL adopted (a title's) past the hook of a title's
/// SetPipelineState, which would make it the list's bound pipeline (as `indirect_guard` and
/// `dispatch_chain` set theirs).
unsafe fn set_pipeline(list: &ID3D12GraphicsCommandList, pso: &ID3D12PipelineState) {
    if super::real::is_adopted(list.as_raw()) {
        super::list_x::set_compute_pipeline(list.as_raw(), pso.as_raw());
    } else {
        list.SetPipelineState(pso);
    }
}

/// A transition of UCL's buffer on `list`: on an adopted list past the hook of a title's
/// ResourceBarrier, which takes the console's barriers.
unsafe fn barrier(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    if super::real::is_adopted(list.as_raw()) {
        super::list_x::transition(list.as_raw(), res.as_raw() as usize, before, after);
    } else {
        list.ResourceBarrier(&[transition(res, before, after)]);
    }
}

/// The counts the GPU had to change so far: logged when more were changed (at most every 2 s).
fn report(c: &Clamp) {
    static SEEN: AtomicU32 = AtomicU32::new(0);
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut l = LAST.lock().unwrap();
    if l.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2)) {
        return;
    }
    *l = Some(std::time::Instant::now());
    // SAFETY: the mapped header of `buf` (16 bytes)
    let w = |k: usize| unsafe { std::ptr::read_volatile(c.cpu.add(k)) };
    let n = w(0);
    if n != SEEN.swap(n, Ordering::Relaxed) {
        crate::xlog_warn!("D3D12.X: {n} indirect dispatches had group counts clamped so far (the latest asked for {}x{}x{})", w(1), w(2), w(3));
    }
    static FOLDED: AtomicU32 = AtomicU32::new(0);
    let f = w(4);
    if f != FOLDED.swap(f, Ordering::Relaxed) {
        crate::xlog_info!("D3D12.X: {f} indirect dispatches folded so far (the latest of {} groups in X)", w(5));
    }
    static LEFT: AtomicU32 = AtomicU32::new(0);
    let l = w(6);
    if l != LEFT.swap(l, Ordering::Relaxed) {
        crate::xlog_warn!("D3D12.X: {l} indirect dispatches left out so far: more groups than a dispatch may have (UCL_INDIRECT_MAX_GROUPS; the latest with {:#x} in X)", w(7));
    }
}

#[cfg(test)]
mod tests;
