//! Command lists of console code.
//!
//! The D3D12.X code compiled into a title (the SDK's inline functions) writes command records
//! straight into the list object when the list's buffer has room – +0x18 write pointer, +0x30
//! end, +0x28 the limit for dispatch records – and otherwise calls the list method the record
//! stands for, with the method's own arguments (HANDOFF: "inline writers"; e.g. 0xC000B600 +
//! a hardware topology, else #20 IASetPrimitiveTopology). A PC list object has other data at
//! those offsets. So console code gets a list object of the console's shape whose buffer never
//! has room: every inline write becomes the method call, and each method runs on the
//! (adopted) PC list behind it – with all of UCL's console slot handling.
//!
//! The object: the console fields, the PC list at `F_BACKING`; its vtable is a thunk per slot
//! (`mov rcx, [rcx + F_BACKING]` and on to the PC list's own vtable entry). QueryInterface
//! hands out the console object again, Release frees it with the PC list, and
//! ExecuteCommandLists runs the PC lists (`backing`).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use windows_sys::core::GUID;

use crate::util::HRESULT;

const LIST_SLOTS: usize = 600;
/// the object: console fields up to `ROOM`, no-room "buffer" at `ROOM` (with slack after it
/// for code that would write before checking), primary PC list at `F_PRIMARY` (identity /
/// refcount), currently active recording PC list at `F_BACKING` (swapped on mid-list sync split).
const OBJECT_BYTES: usize = 0x3000;
const ROOM: usize = 0x1000;
/// Non-zero monotonic `u64` generation token when this wrapper was registered in `LIVE_WRAPPERS`
/// and `PRIMARY_TO_WRAPPER` (`UCL_DEFER_UNSATISFIED_WAITS=1`); `0` on the off-path so `wrap` and
/// `release` pay zero atomic/mutex overhead.
const F_TRACKED: usize = 0x2FE8;
const F_PRIMARY: usize = 0x2FF0;
const F_BACKING: usize = 0x2FF8;
const F_WRITE: usize = 0x18;
const F_DISPATCH_END: usize = 0x28;
const F_END: usize = 0x30;
/// `UCL_LIST_TRACE`: the last `RING` slots called (u16 each) and a counter
const F_RING: usize = 0x2000;
const F_RING_AT: usize = 0x2100;
const RING: usize = 64;
/// Maximum number of mid-list split segments per command list recording.
const MAX_EXTRA_SEGMENTS: usize = 1024;

#[derive(Default)]
struct SegmentBook {
    /// Additional PC command lists recorded after `primary` in this recording (in order).
    extra_active: Vec<usize>,
    /// Closed extra PC command lists from earlier recordings, kept for reuse on future splits.
    spares: Vec<usize>,
    /// A PC command list recording in place of `primary`: at the title's Reset the GPU had not
    /// finished primary's last submit, and the PC does not let a list be submitted again before
    /// that (#1452, debug layer id 553). A console does.
    first: Option<usize>,
    /// Closed object that receives calls after an unrecoverable split failure, until Reset.
    failed: Option<usize>,
    /// The identity-bearing primary returned a failed Close and can never be Reset again.
    primary_broken: bool,
    /// Non-primary lists whose failed Close permanently forbids Reset/reuse.
    unresettable: Vec<usize>,
}

/// Wrapper address -> split segment book (populated lazily only for lists that split).
static SEGMENTS: Mutex<Option<HashMap<usize, SegmentBook>>> = Mutex::new(None);
/// Active recording PC command list address -> `title_list` wrapper address.
static WRAPPER_OF: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
/// Monotonic non-zero generation counter assigned to tracked `title_list` wrappers so teardown is
/// ABA-safe against wrapper-address reuse between `real::cl_release` and `title_list::release`.
static NEXT_WRAPPER_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_wrapper_gen() -> u64 {
    loop {
        let gen_id = NEXT_WRAPPER_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if gen_id != 0 {
            return gen_id;
        }
    }
}

/// Primary PC command list address -> owning `(wrapper, generation)` pair (peeked while `primary`
/// still has refcount >= 1 so teardown identifies the exact wrapper even across address reuse).
static PRIMARY_TO_WRAPPER: Mutex<Option<HashMap<usize, (usize, u64)>>> = Mutex::new(None);
/// Set of currently allocated `(wrapper, generation)` pairs, guaranteeing idempotent at-most-once
/// teardown that is ABA-safe against both `primary` address reuse and `wrapper` address reuse.
static LIVE_WRAPPERS: Mutex<Option<HashSet<(usize, u64)>>> = Mutex::new(None);

struct Vtable(usize);

/// The console list vtable: QueryInterface / AddRef / Release / Close / Reset of their own,
/// every other slot a thunk to the currently active PC list's entry (`F_BACKING`).
fn vtable() -> usize {
    static V: OnceLock<Vtable> = OnceLock::new();
    V.get_or_init(|| {
        let mut v = vec![0usize; LIST_SLOTS];
        let trace = std::env::var_os("UCL_LIST_TRACE").is_some();
        for (slot, e) in v.iter_mut().enumerate() {
            *e = if trace { forward_traced(slot) } else { forward(slot) };
        }
        v[0] = qi as usize;
        v[1] = add_ref as usize;
        v[2] = release as usize;
        v[9] = close as usize;
        v[10] = reset as usize;
        v[139] = slot_139(v[139], &super::real::QUEUE_SHIFTED);
        Vtable(Box::leak(v.into_boxed_slice()).as_ptr() as usize)
    })
    .0
}

static FAILED_VTABLE: OnceLock<Vtable> = OnceLock::new();

/// ABI-safe no-op stub for void/HRESULT recording slots on a `fail_closed` wrapper.
/// On Windows x64, caller cleans stack arguments and reads integer/HRESULT returns from `rax`
/// (void methods ignore `rax`), so returning 0 (`xor eax, eax; ret`) is safe for every void /
/// unimplemented extension slot (`11..LIST_SLOTS` excluding `#139` newer-layout `Reset` and
/// `#148` `AllocateUploadMemory`) without ever invoking a closed never-reset `CreateCommandList1`
/// list.
unsafe extern "system" fn noop_ret0() -> usize {
    0
}

/// #148 `AllocateUploadMemory(size, align) -> *mut u8` on a `fail_closed` wrapper: the sole
/// non-void, non-HRESULT command-list slot `>= 11` across all PC + console slots. Routes straight
/// to `bind::allocate_upload_memory(F_BACKING, ...)` which allocates from unified memory without
/// invoking any D3D12 COM method on the closed standby (and is reclaimed by `bind::reset` /
/// `bind::forget` on wrapper Reset or Release), preventing a null-pointer deref in callers.
unsafe extern "system" fn failed_allocate_upload_memory(this: *mut c_void, size: usize, align: usize) -> *mut u8 {
    let pc = *((this as usize + F_BACKING) as *const *mut c_void);
    super::bind::allocate_upload_memory(pc, size, align)
}

fn build_failed_vtable(newer_layout: &'static std::sync::atomic::AtomicBool) -> Vec<usize> {
    let mut v = vec![noop_ret0 as usize; LIST_SLOTS];
    let trace = std::env::var_os("UCL_LIST_TRACE").is_some();
    for slot in 3..=8 {
        v[slot] = if trace { forward_traced(slot) } else { forward(slot) };
    }
    v[0] = qi as usize;
    v[1] = add_ref as usize;
    v[2] = release as usize;
    v[9] = close as usize;
    v[10] = reset as usize;
    v[139] = slot_139(noop_ret0 as usize, newer_layout);
    v[148] = failed_allocate_upload_memory as usize;
    v
}

/// Guard vtable installed by `fail_closed`: COM identity/metadata slots (`0..=8`) still forward,
/// `Close` (#9) fails cleanly with `E_FAIL` without touching the closed standby, `Reset` (#10 and
/// newer-layout #139) recovers and restores `vtable()`, `#148` (`AllocateUploadMemory`) still
/// serves unified-memory upload scratch without touching COM, and all other recording slots
/// (`11..LIST_SLOTS`, plus older-layout #139) are safe no-ops (`noop_ret0`).
fn failed_vtable() -> usize {
    FAILED_VTABLE
        .get_or_init(|| {
            Vtable(Box::leak(build_failed_vtable(&super::real::QUEUE_SHIFTED).into_boxed_slice()).as_ptr() as usize)
        })
        .0
}

unsafe fn is_failed_wrapper(this: *mut c_void) -> bool {
    let vt = *(this as *const usize);
    FAILED_VTABLE.get().is_some_and(|v| vt == v.0)
}

fn is_title_vtable(vt: usize) -> bool {
    vt == vtable() || FAILED_VTABLE.get().is_some_and(|v| vt == v.0)
}

/// `mov rcx, [rcx + F_BACKING]; mov rax, [rcx]; jmp [rax + slot * 8]`
fn forward(slot: usize) -> usize {
    let mut c = vec![0x48, 0x8B, 0x89];
    c.extend_from_slice(&(F_BACKING as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x01, 0xFF, 0xA0]);
    c.extend_from_slice(&((slot * 8) as u32).to_le_bytes());
    let p = crate::stubs::alloc_code(c.len());
    unsafe {
        std::ptr::copy_nonoverlapping(c.as_ptr(), p, c.len());
    }
    p as usize
}

/// `forward` after `record(this, slot)` (argument registers, xmm0–3 kept)
fn forward_traced(slot: usize) -> usize {
    let mut c: Vec<u8> = vec![0x51, 0x52, 0x41, 0x50, 0x41, 0x51]; // push rcx, rdx, r8, r9
    c.extend_from_slice(&[0x48, 0x83, 0xEC, 0x68]); // sub rsp, 0x68
    for (reg, off) in [(0x44u8, 0x20u8), (0x4C, 0x30), (0x54, 0x40), (0x5C, 0x50)] {
        c.extend_from_slice(&[0xF3, 0x0F, 0x7F, reg, 0x24, off]); // movdqu [rsp+off], xmmN
    }
    c.push(0xBA); // mov edx, slot
    c.extend_from_slice(&(slot as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, record
    c.extend_from_slice(&(record as usize as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    for (reg, off) in [(0x44u8, 0x20u8), (0x4C, 0x30), (0x54, 0x40), (0x5C, 0x50)] {
        c.extend_from_slice(&[0xF3, 0x0F, 0x6F, reg, 0x24, off]); // movdqu xmmN, [rsp+off]
    }
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x68]); // add rsp, 0x68
    c.extend_from_slice(&[0x41, 0x59, 0x41, 0x58, 0x5A, 0x59]); // pop r9, r8, rdx, rcx
    c.extend_from_slice(&[0x48, 0x8B, 0x89]);
    c.extend_from_slice(&(F_BACKING as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x01, 0xFF, 0xA0]);
    c.extend_from_slice(&((slot * 8) as u32).to_le_bytes());
    let p = crate::stubs::alloc_code(c.len());
    unsafe {
        std::ptr::copy_nonoverlapping(c.as_ptr(), p, c.len());
    }
    p as usize
}

unsafe extern "system" fn record(this: *mut c_void, slot: u32) {
    let at = (this as usize + F_RING_AT) as *mut usize;
    let k = *at % RING;
    *((this as usize + F_RING + 2 * k) as *mut u16) = slot as u16;
    *at += 1;
}

/// #9 Close: closes the active recording segment (`F_BACKING`); a failure is logged with
/// the last methods called (`UCL_LIST_TRACE`). Prior split segments were closed on split.
/// A `fail_closed` wrapper returns `E_FAIL` without calling `Close` on its closed standby.
unsafe extern "system" fn close(this: *mut c_void) -> HRESULT {
    if is_failed_wrapper(this) {
        super::capture::list_end(this as usize);
        *((this as usize + F_RING_AT) as *mut usize) = 0;
        return crate::util::E_FAIL;
    }
    let pc = *((this as usize + F_BACKING) as *const *mut c_void);
    let f: unsafe extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(pc_slot(pc, 9));
    let hr = f(pc);
    super::capture::list_end(this as usize);
    if hr >= 0 {
        super::title_textures::note_list_closed(this as usize);
    }
    let n = *((this as usize + F_RING_AT) as *const usize);
    if hr < 0 && n > 0 {
        let first = n.saturating_sub(RING);
        let slots: Vec<String> = (first..n).map(|k| (*((this as usize + F_RING + 2 * (k % RING)) as *const u16)).to_string()).collect();
        crate::xlog_warn!("D3D12.X: console list Close → {:#x}; console slots called since Reset (last {}): {}", hr as u32, slots.len(), slots.join(" "));
    }
    // a new recording starts at Reset
    *((this as usize + F_RING_AT) as *mut usize) = 0;
    hr
}

fn recover_failed_with<T>(failed: usize, in_flight: bool, reuse: impl FnOnce(usize) -> Option<T>, replace: impl FnOnce() -> Option<T>) -> Option<T> {
    if in_flight { replace() } else { reuse(failed) }
}

/// #10 Reset(allocator, initial_pso): resets the primary PC list (`F_PRIMARY`) via `list_x::reset_pc`
/// (calling directly rather than through the dual-dispatch vtable thunk so console state always
/// resets even though this wrapper sits in `ucl.exe`), restores `F_BACKING = F_PRIMARY`, and moves
/// any extra split segments into the per-list spare pool. While the GPU has not finished
/// primary's last submit, the new recording goes onto a spare instead (`first`). The newer console
/// layout's Reset (#139) reaches it through `list_x::reset_x` on the active PC list.
pub(super) unsafe extern "system" fn reset(this: *mut c_void, alloc: usize, pso: usize) -> HRESULT {
    let primary = *((this as usize + F_PRIMARY) as *const *mut c_void);
    let adopted = super::real::is_adopted(primary);
    let (failed, primary_broken, first) = SEGMENTS
        .lock()
        .unwrap()
        .as_ref()
        .and_then(|m| m.get(&(this as usize)))
        .map_or((None, false, None), |b| (b.failed, b.primary_broken, b.first));
    let reset_list = |pc: *mut c_void| -> HRESULT {
        if super::real::is_adopted(pc) {
            super::list_x::reset_pc(pc, alloc, pso)
        } else {
            let f: unsafe extern "system" fn(*mut c_void, usize, usize) -> HRESULT = std::mem::transmute(pc_slot(pc, 10));
            f(pc, alloc, pso)
        }
    };
    let stand_in = if let Some(failed) = failed {
        recover_failed_with(
            failed,
            super::alloc_pool::in_flight(failed) || super::deferred_queue::is_list_deferred(failed),
            |failed| (reset_list(failed as *mut c_void) >= 0).then_some(failed),
            || super::list_x::reset_stand_in(this, primary, alloc, pso),
        )
    } else if primary_broken {
        match first.filter(|&p| !super::alloc_pool::in_flight(p) && !super::deferred_queue::is_list_deferred(p)) {
            Some(first) => (reset_list(first as *mut c_void) >= 0).then_some(first),
            None => super::list_x::reset_stand_in(this, primary, alloc, pso),
        }
    } else if adopted && (super::alloc_pool::in_flight(primary as usize) || super::deferred_queue::is_list_deferred(primary as usize)) {
        super::list_x::reset_stand_in(this, primary, alloc, pso)
    } else {
        None
    };
    let hr = if stand_in.is_some() {
        0
    } else if failed.is_some() || primary_broken {
        crate::util::E_FAIL
    } else {
        reset_list(primary)
    };
    if hr >= 0 {
        super::title_textures::forget_list_closed(this as usize);
        let active = stand_in.unwrap_or(primary as usize);
        *((this as usize + F_BACKING) as *mut usize) = active;
        let moved = {
            let mut sg = SEGMENTS.lock().unwrap();
            let m = sg.get_or_insert_with(HashMap::new);
            if stand_in.is_some() || m.contains_key(&(this as usize)) {
                let b = m.entry(this as usize).or_default();
                let mut old = std::mem::take(&mut b.extra_active);
                old.extend(std::mem::replace(&mut b.first, stand_in).filter(|first| Some(*first) != stand_in));
                old.extend(b.failed.take().filter(|failed| Some(*failed) != stand_in));
                b.spares.extend(old.iter().copied());
                old
            } else {
                Vec::new()
            }
        };
        if !moved.is_empty() || stand_in.is_some() {
            let mut wg = WRAPPER_OF.lock().unwrap();
            let m = wg.get_or_insert_with(HashMap::new);
            for &seg in moved.iter().chain([primary as usize].iter()) {
                m.remove(&seg);
            }
            m.insert(active, this as usize);
            drop(wg);
            for seg in moved {
                super::bind::reset(seg as *mut c_void, 0, 0);
                super::list_x::clear_segment_state(seg);
                // a spare records again only after its next Reset: it does not hold its
                // allocator meanwhile
                super::alloc_pool::retire_recording(seg);
            }
            // nor does the previous recording a stand-in now replaces: it is not reset here either
            if stand_in.is_some() {
                super::bind::reset(primary, 0, 0);
                super::real::dispatch_chain::list_reset(primary as usize);
                super::alloc_pool::retire_recording(primary as usize);
            }
        }
        *(this as *mut usize) = vtable();
        *((this as usize + F_RING_AT) as *mut usize) = 0;
        super::capture::list_begin(this as usize, pso);
    }
    hr
}

/// #139: a title on the newer console list layout (`newer_layout`) calls Reset(allocator,
/// initial_pso, flags) there, which goes through wrapper `reset` so `F_PRIMARY` is reset and any
/// mid-list split segments are reclaimed (forwarded, it reset only the last continuation segment
/// and left `F_PRIMARY` on an old recording/allocator). A title on the older layout and the
/// runtime keep `forwarder`, the tail jump to `F_BACKING`: the backing list's own layout guard at
/// #139 tells a title by its return address, which a call from here would hide.
fn slot_139(forwarder: usize, newer_layout: &'static std::sync::atomic::AtomicBool) -> usize {
    super::guard::make_layout_split(super::guard::LayoutTargets { older: forwarder, newer: reset_139 as usize, pc: forwarder, newer_layout })
}

unsafe extern "system" fn reset_139(this: *mut c_void, alloc: usize, pso: usize, _flags: usize) -> HRESULT {
    reset(this, alloc, pso)
}

/// The console object for the PC list `pc` (adopted; one reference moves to it).
pub unsafe fn wrap(pc: *mut c_void) -> *mut c_void {
    if pc.is_null() {
        return pc;
    }
    let layout = std::alloc::Layout::from_size_align(OBJECT_BYTES, 64).unwrap();
    let o = std::alloc::alloc_zeroed(layout);
    if o.is_null() {
        return pc;
    }
    *(o as *mut usize) = vtable();
    let room = o as usize + ROOM;
    for f in [F_WRITE, F_DISPATCH_END, F_END] {
        *(o.add(f) as *mut usize) = room;
    }
    let tracked_gen = if super::deferred_queue::enabled() { next_wrapper_gen() } else { 0 };
    *(o.add(F_TRACKED) as *mut u64) = tracked_gen;
    *(o.add(F_PRIMARY) as *mut usize) = pc as usize;
    *(o.add(F_BACKING) as *mut usize) = pc as usize;
    WRAPPER_OF.lock().unwrap().get_or_insert_with(HashMap::new).insert(pc as usize, o as usize);
    if tracked_gen != 0 {
        LIVE_WRAPPERS.lock().unwrap().get_or_insert_with(HashSet::new).insert((o as usize, tracked_gen));
        PRIMARY_TO_WRAPPER.lock().unwrap().get_or_insert_with(HashMap::new).insert(pc as usize, (o as usize, tracked_gen));
    }
    o as *mut c_void
}

/// The primary PC list behind a console list object (None: not one).
pub fn backing(list: *mut c_void) -> Option<*mut c_void> {
    if list.is_null() || !crate::gpu::shader::readable(list as usize, 8) {
        return None;
    }
    unsafe { is_title_vtable(*(list as *const usize)).then(|| *((list as usize + F_PRIMARY) as *const *mut c_void)) }
}

/// Expand a console list object into all of its recorded PC command list segments (in exact
/// recording order). Returns `false` if `list` is not a `title_list` wrapper.
pub fn push_segments(list: *mut c_void, out: &mut Vec<*mut c_void>) -> bool {
    let Some(primary) = backing(list) else {
        return false;
    };
    let sg = SEGMENTS.lock().unwrap();
    let book = sg.as_ref().and_then(|m| m.get(&(list as usize)));
    if let Some(failed) = book.and_then(|b| b.failed) {
        out.push(failed as *mut c_void);
        return true;
    }
    out.push(book.and_then(|b| b.first).map_or(primary, |f| f as *mut c_void));
    if let Some(book) = book {
        for &seg in &book.extra_active {
            out.push(seg as *mut c_void);
        }
    }
    true
}

/// Look up the `title_list` wrapper currently recording into `pc`.
pub(super) fn wrapper_of(pc: *mut c_void) -> Option<*mut c_void> {
    if pc.is_null() {
        return None;
    }
    WRAPPER_OF.lock().unwrap().as_ref()?.get(&(pc as usize)).map(|&w| w as *mut c_void)
}

/// Whether `wrapper` may allocate/activate `n` more split segments for this recording.
pub(super) fn can_split(wrapper: *mut c_void, n: usize) -> bool {
    let sg = SEGMENTS.lock().unwrap();
    sg.as_ref()
        .and_then(|m| m.get(&(wrapper as usize)))
        .is_none_or(|b| b.failed.is_none() && b.extra_active.len() + n <= MAX_EXTRA_SEGMENTS)
}

/// Reserve every bookkeeping slot a split will publish, before its producer is closed.
pub(super) fn prepare_split(wrapper: *mut c_void, n: usize) -> bool {
    let mut sg = SEGMENTS.lock().unwrap();
    let m = sg.get_or_insert_with(HashMap::new);
    if m.try_reserve(1).is_err() {
        return false;
    }
    let b = m.entry(wrapper as usize).or_default();
    if b.failed.is_some()
        || b.extra_active.len() + n > MAX_EXTRA_SEGMENTS
        || b.extra_active.try_reserve(n).is_err()
        || b.spares.try_reserve(n).is_err()
        // (the producer, and a stand-in for it whose empty recording failed: `replace_failed`)
        || b.unresettable.try_reserve(2).is_err()
    {
        return false;
    }
    let mut wg = WRAPPER_OF.lock().unwrap();
    wg.get_or_insert_with(HashMap::new).try_reserve(1).is_ok()
}

/// Reserve only the bookkeeping a fail-closed transition or successful standby return needs.
/// Unlike a recording split, this does not consume physical-segment capacity.
pub(super) fn prepare_fail_closed(wrapper: *mut c_void) -> bool {
    let mut sg = SEGMENTS.lock().unwrap();
    let m = sg.get_or_insert_with(HashMap::new);
    if m.try_reserve(1).is_err() {
        return false;
    }
    let b = m.entry(wrapper as usize).or_default();
    if b.failed.is_some() || b.spares.try_reserve(1).is_err() || b.unresettable.try_reserve(1).is_err() {
        return false;
    }
    let mut wg = WRAPPER_OF.lock().unwrap();
    wg.get_or_insert_with(HashMap::new).try_reserve(1).is_ok()
}

/// Pop a previously created closed extra PC command list from `wrapper`'s spare pool for reuse
/// (the last one whose submits the GPU has finished).
pub(super) fn pop_spare(wrapper: *mut c_void) -> Option<*mut c_void> {
    let mut sg = SEGMENTS.lock().unwrap();
    let spares = &mut sg.as_mut()?.get_mut(&(wrapper as usize))?.spares;
    let k = spares.iter().rposition(|&p| !super::alloc_pool::in_flight(p) && !super::deferred_queue::is_list_deferred(p))?;
    Some(spares.remove(k) as *mut c_void)
}

/// Swap `standby_pc` in as the active recording list (`F_BACKING` / `first`) of `wrapper` when
/// `old_pc` cannot be reset immediately because its `ExecuteCommandLists` is still deferred on a
/// held queue. `old_pc` stays untouched in `spares` (if non-primary) until its deferred execute
/// finishes.
pub(super) unsafe fn swap_in_standby(wrapper: *mut c_void, old_pc: *mut c_void, standby_pc: *mut c_void) {
    let primary = *((wrapper as usize + F_PRIMARY) as *const usize);
    let (old, standby) = (old_pc as usize, standby_pc as usize);
    *((wrapper as usize + F_BACKING) as *mut usize) = standby;
    {
        let mut sg = SEGMENTS.lock().unwrap();
        let b = sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default();
        b.first = Some(standby);
        if old != primary && !b.spares.contains(&old) {
            b.spares.push(old);
        }
    }
    {
        let mut wg = WRAPPER_OF.lock().unwrap();
        let m = wg.get_or_insert_with(HashMap::new);
        m.remove(&old);
        m.insert(standby, wrapper as usize);
    }
    super::alloc_pool::retire_recording(old);
}

/// Give back to `wrapper`'s spare pool a closed PC command list that did not become a segment.
pub(super) fn put_spare(wrapper: *mut c_void, pc: *mut c_void) {
    super::alloc_pool::retire_recording(pc as usize);
    let mut sg = SEGMENTS.lock().unwrap();
    sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default().spares.push(pc as usize);
}

/// Take segment `pc` out of `wrapper`'s recording, so it is not submitted. Its failed Close left
/// it open, so quarantine it until wrapper destruction rather than treating it as a closed spare.
pub(super) fn drop_segment(wrapper: *mut c_void, pc: *mut c_void) {
    let mut sg = SEGMENTS.lock().unwrap();
    if let Some(b) = sg.as_mut().and_then(|m| m.get_mut(&(wrapper as usize))) {
        b.extra_active.retain(|&p| p != pc as usize);
        b.unresettable.push(pc as usize);
    }
}

/// The closed PC command lists `wrapper` keeps for reuse.
#[cfg(test)]
pub(super) fn spares_for_test(wrapper: *mut c_void) -> Vec<usize> {
    SEGMENTS.lock().unwrap().as_ref().and_then(|m| m.get(&(wrapper as usize))).map_or(Vec::new(), |b| b.spares.clone())
}

/// The closed list `stand` takes the place of `failed`, a list of `wrapper`'s recording whose
/// Close failed: submitted, `failed` would remove the device, and no Reset opens it again. It is
/// kept only to be released with the wrapper (the primary is that anyway); a failed primary makes
/// the title's next Reset record on another list.
pub(super) fn replace_failed(wrapper: *mut c_void, failed: *mut c_void, stand: *mut c_void) {
    let primary = unsafe { *((wrapper as usize + F_PRIMARY) as *const usize) };
    let (failed, stand) = (failed as usize, stand as usize);
    let mut sg = SEGMENTS.lock().unwrap();
    let b = sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default();
    if b.first == Some(failed) || (b.first.is_none() && failed == primary) {
        b.first = Some(stand);
    } else if let Some(k) = b.extra_active.iter().position(|&p| p == failed) {
        b.extra_active[k] = stand;
    } else {
        return;
    }
    if failed == primary {
        b.primary_broken = true;
    } else {
        b.unresettable.push(failed);
    }
}

/// Keep `pc`, a list of `wrapper` in no known state, only to release it with the wrapper.
pub(super) fn quarantine(wrapper: *mut c_void, pc: *mut c_void) {
    let mut sg = SEGMENTS.lock().unwrap();
    sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default().unresettable.push(pc as usize);
}

/// Add the closed segment `pc` to `wrapper`'s recording, after the ones it has.
pub(super) fn push_segment(wrapper: *mut c_void, pc: *mut c_void) {
    let mut sg = SEGMENTS.lock().unwrap();
    let extra = &mut sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default().extra_active;
    extra.push(pc as usize);
    SEGMENTS_PEAK.fetch_max(extra.len(), std::sync::atomic::Ordering::Relaxed);
}

/// the most extra segments a recording has had (of `MAX_EXTRA_SEGMENTS`)
static SEGMENTS_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The most extra segments a title list's recording has had so far (the put-off dispatches'
/// line: `pso_async::put_off_line`).
pub(super) fn segments_peak() -> usize {
    SEGMENTS_PEAK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Switch `wrapper` from closed segment `old_pc` to newly opened segment `new_pc`.
pub(super) unsafe fn activate_segment(wrapper: *mut c_void, old_pc: *mut c_void, new_pc: *mut c_void) {
    *((wrapper as usize + F_BACKING) as *mut usize) = new_pc as usize;
    {
        let mut sg = SEGMENTS.lock().unwrap();
        let extra = &mut sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default().extra_active;
        extra.push(new_pc as usize);
        SEGMENTS_PEAK.fetch_max(extra.len(), std::sync::atomic::Ordering::Relaxed);
    }
    let mut wg = WRAPPER_OF.lock().unwrap();
    let m = wg.get_or_insert_with(HashMap::new);
    m.remove(&(old_pc as usize));
    m.insert(new_pc as usize, wrapper as usize);
}

/// Route a terminally failed recording to a known-closed object and swap the wrapper onto
/// `failed_vtable()` so subsequent recording calls no-op safely until the title Resets it.
pub(super) unsafe fn fail_closed(wrapper: *mut c_void, old_pc: *mut c_void, closed_pc: *mut c_void, producer_broken: bool) {
    *((wrapper as usize + F_BACKING) as *mut usize) = closed_pc as usize;
    let mut sg = SEGMENTS.lock().unwrap();
    let b = sg.get_or_insert_with(HashMap::new).entry(wrapper as usize).or_default();
    b.failed = Some(closed_pc as usize);
    if producer_broken {
        if old_pc as usize == *((wrapper as usize + F_PRIMARY) as *const usize) {
            b.primary_broken = true;
        } else {
            b.extra_active.retain(|&p| p != old_pc as usize);
            if b.first == Some(old_pc as usize) {
                b.first = None;
            }
            b.unresettable.push(old_pc as usize);
        }
    }
    drop(sg);
    let mut wg = WRAPPER_OF.lock().unwrap();
    let m = wg.get_or_insert_with(HashMap::new);
    m.remove(&(old_pc as usize));
    m.insert(closed_pc as usize, wrapper as usize);
    drop(wg);
    *(wrapper as *mut usize) = failed_vtable();
}

/// Read-only snapshot of earlier closed segments that `reclaim_for_kickoff` will submit before
/// `active_pc`, used to register their tracked sparse writes before `before_execute` releases `STATE`.
pub(super) unsafe fn peek_prior_for_kickoff(active_pc: *mut c_void) -> Vec<*mut c_void> {
    let Some(wrapper) = wrapper_of(active_pc) else { return Vec::new() };
    let sg = SEGMENTS.lock().unwrap();
    let Some(book) = sg.as_ref().and_then(|m| m.get(&(wrapper as usize))) else { return Vec::new() };
    if book.failed.is_some() {
        return Vec::new();
    }
    let primary = book.first.map_or_else(|| *((wrapper as usize + F_PRIMARY) as *const *mut c_void), |f| f as *mut c_void);
    if primary == active_pc {
        return Vec::new();
    }
    let mut prior = Vec::with_capacity(book.extra_active.len());
    prior.push(primary);
    for &seg in &book.extra_active {
        let p = seg as *mut c_void;
        if p != active_pc {
            prior.push(p);
        }
    }
    prior
}

/// For `KickoffX` on an already-split list: returns `(primary, prior_closed_segments, extra_to_reclaim)`
/// when `active_pc != primary`, switches `F_BACKING` back to `primary`, and moves all extra
/// segments (including `active_pc`) into `spares` so recording resumes cleanly on `primary`.
/// (`primary` here is the recording's first segment: `first` when one stands in.)
pub(super) unsafe fn reclaim_for_kickoff(active_pc: *mut c_void) -> Option<(*mut c_void, Vec<*mut c_void>, Vec<usize>)> {
    let wrapper = wrapper_of(active_pc)?;
    let mut sg = SEGMENTS.lock().unwrap();
    let book = sg.as_mut().and_then(|m| m.get_mut(&(wrapper as usize)))?;
    if book.failed.is_some() {
        return None;
    }
    let primary = book.first.map_or_else(|| *((wrapper as usize + F_PRIMARY) as *const *mut c_void), |f| f as *mut c_void);
    if primary == active_pc {
        return None;
    }
    let (prior, reclaimed) = {
        let extra = std::mem::take(&mut book.extra_active);
        let mut prior = Vec::with_capacity(extra.len());
        prior.push(primary);
        for &seg in &extra {
            if seg != active_pc as usize {
                prior.push(seg as *mut c_void);
            }
        }
        book.spares.extend(extra.iter().copied());
        (prior, extra)
    };
    drop(sg);
    *((wrapper as usize + F_BACKING) as *mut usize) = primary as usize;
    {
        let mut wg = WRAPPER_OF.lock().unwrap();
        if let Some(m) = wg.as_mut() {
            for &seg in &reclaimed {
                m.remove(&seg);
            }
            m.insert(primary as usize, wrapper as usize);
        }
    }
    Some((primary, prior, reclaimed))
}

unsafe fn pc_slot(pc: *mut c_void, slot: usize) -> usize {
    *(*(pc as *const *const usize)).add(slot)
}

/// QueryInterface: the primary PC list answers; where it hands out itself, the console object goes out.
/// Command list interfaces of the console's headers that the PC does not know: the console's
/// ID3D12GraphicsCommandList5 / 6 (the PC's data1–data3, another tail – titles ask for them
/// and use the answer without a check). The console object has the console's whole vtable,
/// so it is the answer.
const CONSOLE_LIST_IIDS: [(u32, u16, u16, [u8; 8]); 2] = [
    (0x5505_0859, 0x4024, 0x474c, [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74]),
    (0xc382_7890, 0x4024, 0x474c, [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74]),
];

unsafe extern "system" fn qi(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let pc = *((this as usize + F_PRIMARY) as *const *mut c_void);
    let f: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(pc_slot(pc, 0));
    if !riid.is_null() && !ppv.is_null() {
        let g = &*riid;
        if CONSOLE_LIST_IIDS.contains(&(g.data1, g.data2, g.data3, g.data4)) {
            let add_ref_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(pc, 1));
            add_ref_fn(pc);
            *ppv = this;
            return 0;
        }
    }
    let hr = f(pc, riid, ppv);
    if hr >= 0 && !ppv.is_null() && *ppv == pc {
        *ppv = this;
    }
    hr
}

/// AddRef: always references the primary PC list (`F_PRIMARY`).
unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    let pc = *((this as usize + F_PRIMARY) as *const *mut c_void);
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(pc, 1));
    f(pc)
}

#[cfg(test)]
thread_local! {
    static PEEK_PRIMARY_CALLS_ON_THREAD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn peek_primary_calls_on_this_thread() -> u64 {
    PEEK_PRIMARY_CALLS_ON_THREAD.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(super) fn is_live_wrapper_for_test(wrapper: usize) -> bool {
    LIVE_WRAPPERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.iter().any(|&(w, _)| w == wrapper))
}

#[cfg(test)]
pub(super) fn is_live_wrapper_gen_for_test(wrapper: usize, wrapper_gen: u64) -> bool {
    LIVE_WRAPPERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(wrapper, wrapper_gen)))
}

#[cfg(test)]
pub(super) fn has_primary_mapping_for_test(primary: usize) -> bool {
    PRIMARY_TO_WRAPPER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|m| m.contains_key(&primary))
}

/// Look up the `(wrapper, generation)` pair owning `primary` while `primary` still has COM
/// refcount >= 1 (before native `Release` can free and recycle `primary`'s address).
pub(super) fn peek_primary_wrapper(primary: usize) -> Option<(usize, u64)> {
    #[cfg(test)]
    PEEK_PRIMARY_CALLS_ON_THREAD.with(|c| c.set(c.get().wrapping_add(1)));
    if primary == 0 {
        return None;
    }
    PRIMARY_TO_WRAPPER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&primary).copied())
}

unsafe fn teardown_wrapper_body(primary: usize, wrapper: usize) {
    let this = wrapper as *mut c_void;
    super::capture::forget(wrapper);
    super::title_textures::forget_list_closed(wrapper);
    let book = SEGMENTS.lock().unwrap().as_mut().and_then(|m| m.remove(&wrapper));
    {
        let mut wg = WRAPPER_OF.lock().unwrap();
        if let Some(m) = wg.as_mut() {
            if m.get(&primary) == Some(&wrapper) {
                m.remove(&primary);
            }
            if let Some(ref b) = book {
                for &seg in b
                    .extra_active
                    .iter()
                    .chain(b.spares.iter())
                    .chain(b.first.iter())
                    .chain(b.failed.iter())
                    .chain(b.unresettable.iter())
                {
                    if m.get(&seg) == Some(&wrapper) {
                        m.remove(&seg);
                    }
                }
            }
        }
    }
    if let Some(b) = book {
        for seg in b
            .extra_active
            .into_iter()
            .chain(b.spares.into_iter())
            .chain(b.first)
            .chain(b.failed)
            .chain(b.unresettable)
        {
            let raw = seg as *mut c_void;
            super::alloc_pool::forget_list(seg);
            super::bind::forget(raw);
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(raw, 2));
            rel(raw);
        }
    }
    // no forget of `primary` here: the adopted primary forgot its state in its own final Release
    // (`real::cl_release`), and after `f(pc)` the address may already be a new list's
    std::alloc::dealloc(this as *mut u8, std::alloc::Layout::from_size_align(OBJECT_BYTES, 64).unwrap());
}

/// Idempotent, ABA-safe wrapper teardown keyed on `(expected_wrapper, expected_gen)` (captured
/// while `primary` still had refcount >= 1 or before `title_list::release` called `f(pc)`).
/// Removes `PRIMARY_TO_WRAPPER[primary]` and `WRAPPER_OF[..]` ONLY if they still name
/// `(expected_wrapper, expected_gen)` / `expected_wrapper`, so even if another thread already
/// reused `primary`'s or `expected_wrapper`'s exact address for a newer wrapper, the newer
/// wrapper is never touched and only the matching allocation is freed.
pub(super) fn teardown_wrapper_if_live(primary: usize, expected_wrapper: usize, expected_gen: u64) {
    if expected_wrapper == 0 || expected_gen == 0 {
        return;
    }
    let was_live = LIVE_WRAPPERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .is_some_and(|set| set.remove(&(expected_wrapper, expected_gen)));
    if !was_live {
        return;
    }
    {
        let mut pm = PRIMARY_TO_WRAPPER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = pm.as_mut() {
            if m.get(&primary) == Some(&(expected_wrapper, expected_gen)) {
                m.remove(&primary);
            }
        }
    }
    unsafe {
        teardown_wrapper_body(primary, expected_wrapper);
    }
}

/// Release: the console object (and any extra split segment PC lists) goes with the primary PC
/// list's last reference.
unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    let pc = *((this as usize + F_PRIMARY) as *const *mut c_void);
    let tracked_gen = *((this as usize + F_TRACKED) as *const u64);
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(pc, 2));
    let n = f(pc);
    if n == 0 {
        if tracked_gen != 0 {
            // For adopted primaries `real::cl_release` -> `teardown_wrapper_if_live` already ran
            // teardown and removed `(this, tracked_gen)` from `LIVE_WRAPPERS`; keying by
            // `tracked_gen` guarantees this trailing call cannot touch a newly wrapped object even
            // if another thread already reused `this`'s exact address.
            teardown_wrapper_if_live(pc as usize, this as usize, tracked_gen);
        } else {
            // Off-path (`UCL_DEFER_UNSATISFIED_WAITS=0`): run original teardown directly with zero
            // `LIVE_WRAPPERS` / `PRIMARY_TO_WRAPPER` lock overhead.
            teardown_wrapper_body(pc as usize, this as usize);
        }
    }
    n
}

#[cfg(test)]
mod tests;
