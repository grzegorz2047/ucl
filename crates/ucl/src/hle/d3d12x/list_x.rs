//! The console command list's own methods.
//!
//! The console's ID3D12GraphicsCommandList keeps the PC methods (some moved:
//! `real::console_remap`) and holds console extensions from #60 on (as observed on game B):
//! CopyMemoryToMemoryX #60, FillMemoryWith{32,64,128}BitValueX #61–#63, depth bounds #68,
//! Write{32,64}BitValueBottomOfPipeX #69 / #70, Wait{32,64}BitValueX #71 / #72,
//! DispatchX #78, DrawIndexedX #81, CopyResourceX #84, SetPredicationBufferX #85,
//! Write{32,64}BitValueTopOfPipeX #88 / #89, Write32BitValueBottomOfShaderX #90,
//! KickoffX #93, RSSetDepthBiasX #94. A title call of any other extension (GDS, hints…)
//! is logged and does nothing (`real::class_for`).
//!
//! Occlusion queries may nest on the console; the PC allows one active per list. When one
//! begins while another is active, the outer one ends there on the PC and resolves as visible;
//! the inner one is a real query (game B nests its per-object queries in a dummy outer one).
//!
//! Console GPU addresses in unified memory are the title's own addresses; memory operations
//! go to that window's buffer (`real::uma_window_buffer_gpu`), which is in COMMON between them.
//! An index buffer at such an address is given to the PC as the window buffer's GPU address.
//! An address in a GPU view of the title's memory (a view window) has its tiles asked for first
//! (`gpu_view_demand`); what the lists write there is read back to its CPU view, and the CPU reads its
//! values there (`cpu_at`): the CPU cannot touch the GPU view.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{transmute_copy, ManuallyDrop};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::device_x::{self, DepthBias};
use super::real;

const PC_GET_TYPE: usize = 8;
const PC_CLOSE: usize = 9;
const PC_RESET: usize = 10;
const PC_DRAW_INSTANCED: usize = 12;
const PC_DISPATCH: usize = 14;
const PC_COPY_BUFFER_REGION: usize = 15;
const PC_COPY_TEXTURE_REGION: usize = 16;
const PC_COPY_RESOURCE: usize = 17;
const PC_SET_PIPELINE_STATE: usize = 25;
const PC_RESOURCE_BARRIER: usize = 26;
const PC_SET_COMPUTE_ROOT_SIGNATURE: usize = 29;
const PC_SET_GRAPHICS_ROOT_SIGNATURE: usize = 30;
const PC_SET_COMPUTE_ROOT_32BIT_CONSTANTS: usize = 35;
const PC_SET_GRAPHICS_ROOT_32BIT_CONSTANTS: usize = 36;
const PC_SET_GRAPHICS_ROOT_SRV: usize = 40;
const PC_SET_COMPUTE_ROOT_UAV: usize = 41;
const PC_IA_SET_INDEX_BUFFER: usize = 43;
const PC_BEGIN_QUERY: usize = 52;
const PC_END_QUERY: usize = 53;
const PC_RESOLVE_QUERY_DATA: usize = 54;
const PC_SET_PREDICATION: usize = 55;
const PC_OM_SET_DEPTH_BOUNDS: usize = 62;
const PC_WRITE_BUFFER_IMMEDIATE: usize = 66;
const PC_QUEUE_EXECUTE_COMMAND_LISTS: usize = 10;

fn once(counter: &AtomicU64, n: u64) -> bool {
    counter.fetch_add(1, Ordering::Relaxed) < n
}

/// a PC method of the list (its runtime's own)
unsafe fn pc<F: Copy>(list: *mut c_void, slot: usize) -> F {
    transmute_copy(&real::orig_fn(list, slot))
}

unsafe fn list_type(list: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    pc::<unsafe extern "system" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE>(list, PC_GET_TYPE)(list)
}

/// The type of a list UCL keeps state for (`on_create`), without a call to the list; None for
/// any other
pub(super) fn tracked_list_type(list: *mut c_void) -> Option<D3D12_COMMAND_LIST_TYPE> {
    if list.is_null() {
        return None;
    }
    LISTS.tracked_type(list as usize)
}

/// A compute pipeline (a built one) on `list`, past the hook of a title's SetPipelineState.
pub(super) unsafe fn set_compute_pipeline(list: *mut c_void, pso: *mut c_void) {
    pc::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(list, PC_SET_PIPELINE_STATE)(list, pso);
}

pub(super) unsafe fn transition(list: *mut c_void, res: usize, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: transmute_copy(&res),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)>(list, PC_RESOURCE_BARRIER)(list, 1, &b);
}

pub(super) unsafe fn transitions_raw(list: *mut c_void, b: &[(usize, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)]) {
    debug_assert!(b.len() <= 3, "transitions_raw accepts at most 3 barriers, got {}", b.len());
    if b.is_empty() {
        return;
    }
    for i in 0..b.len() {
        for j in (i + 1)..b.len() {
            debug_assert_ne!(b[i].0, b[j].0, "duplicate resource {:#x} in transitions_raw", b[i].0);
        }
    }
    let mut raw = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() }; 3];
    for (dst, &(res, before, after)) in raw.iter_mut().zip(b.iter()) {
        dst.write(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: transmute_copy(&res),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
    }
    pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER)>(list, PC_RESOURCE_BARRIER)(
        list,
        b.len() as u32,
        raw.as_ptr() as *const D3D12_RESOURCE_BARRIER,
    );
}

/// `op` with the window buffer `res` as a copy destination (back to COMMON after it)
unsafe fn as_copy_dest(list: *mut c_void, res: usize, op: impl FnOnce()) {
    transition(list, res, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    op();
    transition(list, res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
}

pub(super) unsafe fn copy_buffer_region(list: *mut c_void, dst: usize, dst_off: u64, src: usize, src_off: u64, n: u64) {
    super::bind::mark_uav_dirty(list);
    pc::<unsafe extern "system" fn(*mut c_void, usize, u64, usize, u64, u64)>(list, PC_COPY_BUFFER_REGION)(list, dst, dst_off, src, src_off, n);
}

/// Raw `WriteBufferImmediate` of one 32-bit `value` with explicit `mode` to a resource ready for
/// `COPY_DEST` (no `as_copy_dest` transitions). Works for both adopted title lists and unadopted
/// UCL-internal lists.
pub(super) unsafe fn write_marker_mode(
    list: *mut c_void,
    va: u64,
    value: u32,
    mode: D3D12_WRITEBUFFERIMMEDIATE_MODE,
) -> bool {
    if list.is_null() {
        return false;
    }
    let param = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: va, Value: value };
    type F = unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    );
    if real::is_adopted(list) {
        pc::<F>(list, PC_WRITE_BUFFER_IMMEDIATE)(list, 1, &param, &mode);
        true
    } else if let Some(cl) = ID3D12GraphicsCommandList::from_raw_borrowed(&list) {
        if let Ok(cl2) = cl.cast::<ID3D12GraphicsCommandList2>() {
            let raw = cl2.as_raw();
            let f: F = transmute_copy(&*(*(raw as *const *const usize)).add(PC_WRITE_BUFFER_IMMEDIATE));
            f(raw, 1, &param, &mode);
            true
        } else {
            false
        }
    } else {
        false
    }
}

/// Raw `WriteBufferImmediate` `MARKER_OUT` of one 32-bit `value` to a resource already in
/// `COPY_DEST` (no `as_copy_dest` transitions).
pub(super) unsafe fn write_marker_raw(list: *mut c_void, va: u64, value: u32) {
    let _ = write_marker_mode(list, va, value, D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT);
}

/// Clear any active PC predication on an adopted list (used right before `Close` so a trailing
/// `MARKER_OUT` is never predicated off).
pub(super) unsafe fn clear_predication_raw(list: *mut c_void) {
    if list.is_null() || !real::is_adopted(list) {
        return;
    }
    type F = unsafe extern "system" fn(*mut c_void, usize, u64, D3D12_PREDICATION_OP);
    pc::<F>(list, PC_SET_PREDICATION)(list, 0, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
}

/// Whether `list` currently has an armed title predicate (fast path skips `LISTS` lock until any
/// predicate has been set).
pub(super) unsafe fn predicate_armed(list: *mut c_void) -> bool {
    if !PREDICATION_USED.load(Ordering::Acquire) || list.is_null() {
        return false;
    }
    LISTS.with_if_present(list as usize, |s| s.predication.is_some()).unwrap_or(false)
}

fn warn(counter: &AtomicU64, what: &str, why: std::fmt::Arguments) {
    if once(counter, 4) {
        crate::xlog_warn!("D3D12.X: {what}: {why} – not done");
    }
}

pub(crate) mod enhanced_barriers;
use enhanced_barriers::NativeBarrierCache;

mod state;
use state::*;
pub use state::{on_create, reset_x};
#[cfg(feature = "pipeline-resolution-bench")]
pub use state::EmissionBookkeepingBench;
pub(super) use barriers_and_copies::{copy_texture_region_is_partial, copy_texture_region_realigned, deferred_skip_counts};
pub(super) use state::{
    Deferred, any_recording_poisoned, clear_list_named_resources, clear_segment_state,
    clear_texture_transitions, clear_texture_writes, collect_target_uses_into, execute_bundle,
    note_list_named_many_use, note_list_named_use, note_shared_view_heap_use,
    note_texture_transitions, note_texture_write_with_whole, on_allocator_release,
    on_console_list_create, on_create_with_backing, on_execute_bundle, on_lists_submitted,
    on_release, poison_recording, record_native_generation, record_sparse_read, record_target_use,
    record_target_use_with_kind, record_target_uses, record_target_uses_with_kind,
    recording_poisoned, reset_pc, resolve_and_record_pipeline_wait, retain_depth_uav_resources,
    try_count_recorded_lists_referencing,
};
#[cfg(test)]
pub(super) use state::{
    bound_pipeline_for_test, clear_target_uses_for_test, has_list_state,
    native_generation_count_for_test,
};

mod sync_graph;
use sync_graph::*;
pub(super) use sync_graph::{
    break_cycles_before_title_signal, has_armed_gpu_waits, note_title_queue_signal,
    note_title_queue_wait, prune_and_count_armed_gpu_waits, stale_armed_waits_pruned,
};
#[cfg(test)]
pub(super) use sync_graph::{arm_test_gpu_wait, clear_test_gpu_wait, forget_title_fence_for_test, test_gpu_wait_armed};

mod sync_watchdog;
use sync_watchdog::*;
pub use sync_watchdog::{enable_sync_state_tracing, log_sync_state};
pub(super) use sync_watchdog::{
    note_internal_wait, note_submitted, progress_summary, queue_id, wake_sync_watchdog_for_deferred,
    watch_queues,
};

mod submission;
use submission::*;
pub use submission::on_queue_create;
pub(super) use submission::{
    execute_submission_plan_until_failure_on, forget_queue, note_queue_for_lists, on_queue_release,
    queue_identity, queue_type_str, stop_queue_submissions, submission_plan, submit_title_chunk,
    submit_title_chunk_gated,
};

#[cfg(test)]
pub(super) use submission::{RAN, WATCHED};
pub(super) use submission::mapped_after_wait;

mod kickoff;
use kickoff::*;
pub use kickoff::kickoff_x;
pub(super) use kickoff::kickoff_texture_write_count;
pub(super) use kickoff::{defer_retained, in_deferred_native_reset, record_deferred, reset_stand_in, wait32_x, wait64_x};
#[cfg(all(test, feature = "t-d3d12x-bind-pso"))]
pub(super) use kickoff::reset_deferred_segment;
#[cfg(test)]
pub(super) use kickoff::move_list_state_for_test;

mod memory_ops;
use memory_ops::*;
pub use memory_ops::write32_bottom_x;
#[cfg(test)]
pub(super) use memory_ops::BOTTOM_TIMESTAMPS;
pub(super) use memory_ops::{
    copy_memory_x, copy_scratch_submitted, fill128_x, fill32_x, fill64_x, write32_bottom_of_shader_x,
    write32_top_x, write64_bottom_x, write64_top_x,
};

mod barriers_and_copies;
use barriers_and_copies::*;
pub(super) use barriers_and_copies::{
    can_elide_subsumed_global_barrier, clear_depth_stencil_x,
    clear_pending_direct_console_buf_write, clear_uav_float_x,
    clear_uav_uint_x, copy_buffer_region_x, copy_resource_flags_x, copy_resource_x,
    copy_texture_region_flags_x, copy_texture_region_x, dma_close_x, flush_cache_range_x,
    flush_pipeline_x, has_pending_direct_console_buf_write, has_pending_direct_console_buf_write_to,
    note_pending_direct_console_buf_write, resolve_subresource_region_x, resolve_subresource_x,
    resource_barrier_x, uav_barrier_x, uav_clear_target, UavClearTarget,
};

mod va_bindings;
use va_bindings::*;
pub use va_bindings::{cpu_at, pc_va_of};
pub(super) use va_bindings::{
    draw_indexed_x, ensure_view_heap, ia_set_index_buffer_x, ia_set_vertex_buffers_x,
    pc_heaps_with_shared, set_descriptor_heaps_x, sync_title_buffers, EnsureViewHeapResult,
};
#[cfg(test)]
pub(super) use va_bindings::{ensure_view_heap_with, set_bound_heaps_for_test};

/// Count of PC command-list `Close()` failures across title lists, DMA lists, mid-list splits,
/// console lists, UCL-internal lists, and `KickoffX` (surfaced loudly in telemetry).
static CLOSE_FAILURES: AtomicU64 = AtomicU64::new(0);
static FIRST_CLOSE_FAILURE: Mutex<Option<String>> = Mutex::new(None);
#[cfg(test)]
pub(in crate::hle::d3d12x) static CLOSE_FAILURE_TEST_LOCK: Mutex<()> = Mutex::new(());

pub(in crate::hle::d3d12x) fn note_close_failure_detail(
    site: &str,
    list: usize,
    list_type: i32,
    hr: i32,
) -> u64 {
    let n = CLOSE_FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
    if let Ok(mut first) = FIRST_CLOSE_FAILURE.lock() {
        if first.is_none() {
            *first = Some(format!("{site} list={list:#x} type={list_type} hr={hr:#x}"));
        }
    }
    n
}

#[allow(dead_code)]
pub(in crate::hle::d3d12x) fn note_close_failure() -> u64 {
    note_close_failure_detail("unknown", 0, -1, 0)
}

pub(in crate::hle::d3d12x) fn close_failures() -> u64 {
    CLOSE_FAILURES.load(Ordering::Relaxed)
}

pub(in crate::hle::d3d12x) fn first_close_failure() -> Option<String> {
    FIRST_CLOSE_FAILURE.lock().ok().and_then(|g| g.clone())
}

pub(in crate::hle::d3d12x) fn log_close_failure_summary() {
    let n = close_failures();
    if n > 0 {
        let first = first_close_failure();
        crate::xlog_warn!(
            "D3D12.X: RUN SUMMARY WARNING: {n} command-list Close() failure(s) (first: {})",
            first.as_deref().unwrap_or("none")
        );
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn snapshot_close_failures_for_test() -> (u64, Option<String>) {
    (
        CLOSE_FAILURES.load(Ordering::Relaxed),
        FIRST_CLOSE_FAILURE.lock().unwrap().clone(),
    )
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn restore_close_failures_for_test(prev: (u64, Option<String>)) {
    *FIRST_CLOSE_FAILURE.lock().unwrap() = prev.1;
    CLOSE_FAILURES.store(prev.0, Ordering::Relaxed);
}

#[cfg(test)]
#[test]
fn close_failure_detail_records_first_and_counts_all() {
    let _guard = CLOSE_FAILURE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_n = CLOSE_FAILURES.load(Ordering::Relaxed);
    let prev_first = FIRST_CLOSE_FAILURE.lock().unwrap().take();
    assert_eq!(first_close_failure(), None);
    let n1 = note_close_failure_detail("ucl_list", 0x1111, 0, -0x7ff8_ffa9);
    let n2 = note_close_failure_detail("title_list", 0x2222, 2, -0x7fff_bffe);
    assert_eq!(n1, prev_n + 1);
    assert_eq!(n2, prev_n + 2);
    assert_eq!(
        first_close_failure().as_deref(),
        Some("ucl_list list=0x1111 type=0 hr=0x80070057")
    );
    *FIRST_CLOSE_FAILURE.lock().unwrap() = prev_first;
    CLOSE_FAILURES.store(prev_n, Ordering::Relaxed);
}

mod graphics_state;
use graphics_state::*;
pub use graphics_state::set_predication_buffer_x;
pub(super) use graphics_state::{
    apply_blend_factor, apply_depth_bias, apply_depth_bounds, apply_scissors, apply_stencil_ref,
    apply_topology, apply_viewports, before_close, begin_query_x, bound_dsv,
    bound_render_targets, close_castable_direct_primaries, dispatch_x, dump_pending_geometry,
    end_query_x, geometry_summary,
    ia_set_topology_x, note_dropped_draw, note_quad_mask_draw, note_render_targets, om_set_blend_factor_x,
    om_set_stencil_ref_x, on_clear_state, on_pc_reset, on_set_pipeline_state, prepare_draw,
    current_topology, rect_list_state, resolve_query_data_x, rs_set_scissors_x, rs_set_viewports_x, set_depth_bias_x,
    set_depth_bounds_x, set_quad_sample_mask_x, state_summary, watch_dsv, with_triangle_list,
};
#[cfg(test)]
pub(super) use graphics_state::bound_heaps;

#[cfg(test)]
mod footprint_plan_tests;

#[cfg(test)]
mod tests;
