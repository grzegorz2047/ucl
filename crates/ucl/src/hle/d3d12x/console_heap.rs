//! Console descriptor heaps (CBV/SRV/UAV and samplers).
//!
//! On the console a descriptor is GPU-readable memory: 32 bytes per CBV/SRV/UAV slot (T# /
//! V#), 16 per sampler (S#), and a descriptor table in a root argument is a 32-bit GPU address
//! (shaders load it with the high half 0 – amd_fidelityfx_upscaler_xbox.dll, HANDOFF "FSR4").
//! UCL gives console code heaps whose slots live in unified memory (so the table addresses
//! console code computes from the heap start work as they are in the recompiler's `mem`
//! model) and keeps PC descriptors beside each: view slot k → an SRV and, next to it, a UAV;
//! sampler slot k → PC sampler k. A slot holds the descriptor in the UCL shader ABI
//! (`desc::ucl_image_words`: T# word 0 = the SRV's index in the shader-visible PC heap;
//! `desc::ucl_sampler_words`: S# word 3 [11:0] = k; V# with its unified-memory address).
//!
//! View descriptors are values on the console: titles create them in a CPU-only heap and copy
//! them into the shader-visible one as memory (the console header's inline
//! CopyDescriptorsSimple; game C copies every texture that way), and a descriptor table may
//! be in any heap. So all console view heaps share one shader-visible PC heap (`Global`):
//! each gets a range there, T# word 0 is an index into it – a T# copied anywhere still names
//! its PC descriptor – and that heap is what lists bind. Beside it each heap has descriptors of
//! its own that only the CPU sees (where views are made, copies come from and UAV clears take
//! their CPU handle), also a page at a time (`own`).
//! A heap gets its place in the shared heap a page of `PAGE_SLOTS` slots at a time,
//! when a slot of that page is first used: titles make large heaps and fill few slots
//! (game A: eight view heaps of 73 727 slots – 147 454 PC descriptors each, more in all
//! than the 1 000 000 an NVIDIA shared heap holds – with a few hundred views in them). A heap
//! left out of the shared heap would be lost: lists bind only the shared heap for views.
//! Without the shared heap (it could not be made) a heap keeps its own PC heap: SRV at 2k,
//! UAV at 2k + 1.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{self, Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Mutex, RwLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

mod cpu_pages;

mod registry;
use registry::*;
pub use registry::{
    SAMPLER_SLOT, SLOT, Slot, Taken, base, copy_sampler_shadow_only, free, own_pages, own_run,
    pc_gpu_handle, pc_gpu_table_handle, pc_samplers,
    register, sampler_cmp_copy_span, sampler_cmp_range, sampler_cmp_remaining, sampler_cmp_stride,
    sampler_zero_split, slot, start, take, unregister,
};
#[cfg(test)]
pub use registry::own_counts;
pub(super) use registry::{
    HeapLifetimeGuard, ViewSlotLease, generation, lease_view_slot, lock_lifetime,
    take_after_release,
};

mod retire;
use retire::*;
pub(super) use retire::{
    inc_desc_sweep_enabled, prepare_device_queue_fences_with, retain_in_flight_fences,
    signal_prepared_queue_fences, sweep_retained_in_flight_fences,
};
#[cfg(test)]
pub(super) use retire::has_retained_in_flight_fence_for_test;

mod shared_views;
use shared_views::*;
pub use shared_views::{
    GLOBAL_MAX, PAGE_SLOTS, global_heap, in_global, release_global, set_window_view,
    set_window_views, shared_heap, window_views_failed,
};
pub(super) use shared_views::fill_null_descriptors;

mod slot_resources;
use slot_resources::*;
pub use slot_resources::{
    CopySources, GONE, PublishTicket, capture_copy_sources, capture_publish_ticket,
    capture_publish_ticket_for_slot, resource_gone, resource_gone_ended,
};
pub(super) use slot_resources::{is_named, live_name_count, name_at};
#[cfg(test)]
pub(super) use slot_resources::{
    in_flight_captures_for_test, note_test_shared_view, test_shared_view_name,
};

mod publishing;
#[cfg(test)]
use publishing::*;
pub use publishing::{
    names_of, publish, publish_range, publish_range_for_copy, publish_with_ticket,
    republish_copied_srv,
};
pub(super) use publishing::republish_leased_srv;
pub(in crate::hle::d3d12x) use publishing::gone_copy_count;
#[cfg(test)]
pub(super) use publishing::{clear_test_copy_heaps, install_test_copy_heaps};

mod inspect;
pub use inspect::{
    crash_report,
    census, copy_words, copy_words_captured, named_by_index, note_resource, resource_at, words_at,
    write,
};
pub(super) use inspect::{
    HeapPeekResult, HeapTablePeek, MAX_TABLE_SCAN_SLOTS, exact_view_slot_words,
    peek_at_console_addr, peek_heap_identities, table_buffer_ranges, view_slot_words,
    view_write_gen,
};
#[cfg(test)]
pub(super) use inspect::{MAX_TABLE_BUFFER_READ_BYTES, vsharp_buffer_range};

mod shared_sampler;
use shared_sampler::*;
pub use shared_sampler::{
    GLOBAL_SAMPLER_HALF, global_sampler_heap, in_global_sampler, note_sampler_desc,
    shared_sampler_heap,
};
pub(crate) use shared_sampler::comparison_sampler_desc;
pub(super) use shared_sampler::zero_sampler;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod gpu_handle_tests;
