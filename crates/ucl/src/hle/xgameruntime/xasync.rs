//! XAsync / XAsyncProvider (contract: libHttpClient XAsync.h + XAsyncProvider.h, MIT).
//!
//! `XAsyncBlock` = { queue, context, callback, internal[32] }. While an operation is active
//! (or waiting for its non-empty result to be consumed), its `State` lives in `ACTIVE` keyed
//! by block address + a monotonic generation id stored in `internal`. Once completed with no
//! payload (or after `XAsyncGetResult` consumes the payload), the `State` is removed from
//! `ACTIVE` while a compact completion marker remains in `internal`, preventing leaks on
//! stack-allocated `XAsyncBlock`s.
//!
//! A title that reaches the runtime through the GDK thunks (`api.rs`) gets its task queues and
//! async blocks from the PC's XGameRuntime when Gaming Services is installed; then these
//! functions – and so every UCL async API (`begin_with`) – go to the PC runtime's XAsync
//! object (`use_pc`) instead.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::taskqueue::{self, Item, PORT_COMPLETION, PORT_WORK};
use crate::util::{E_ABORT, E_INVALIDARG, E_NOT_SUFFICIENT_BUFFER, E_PENDING, HRESULT, S_OK};

pub const OP_BEGIN: u32 = 0;
pub const OP_DO_WORK: u32 = 1;
pub const OP_GET_RESULT: u32 = 2;
pub const OP_CANCEL: u32 = 3;
pub const OP_CLEANUP: u32 = 4;

pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000Eu32 as i32;

const BLOCK_MAGIC: u32 = 0x5841_5359; // "XASY"
const FLAG_DONE: u8 = 1 << 0;
const FLAG_CONSUMED: u8 = 1 << 1;

fn trace_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    static LINES: AtomicU64 = AtomicU64::new(0);
    *ON.get_or_init(|| std::env::var("UCL_TRACE_ASYNC").is_ok_and(|v| v == "1"))
        && LINES.fetch_add(1, Ordering::Relaxed) < 1024
}

#[repr(C)]
pub struct XAsyncBlock {
    pub queue: *mut c_void,
    pub context: *mut c_void,
    pub callback: usize,
    pub internal: [u8; 32],
}

#[repr(C)]
pub struct XAsyncProviderData {
    pub async_: *mut XAsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

pub type XAsyncProvider = unsafe extern "system" fn(u32, *const XAsyncProviderData) -> HRESULT;

/// The PC runtime's XAsync / XTaskQueue object (0 = UCL's own queues). Its slots: 3 GetStatus,
/// 4 GetResultSize, 5 Cancel, 6 Run, 7 Begin, 9 Schedule, 10 Complete, 11 GetResult.
static PC_ASYNC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// tests that use UCL's queues and the one that switches to the PC runtime take turns
#[cfg(test)]
pub static ASYNC_TEST_LOCK: Mutex<()> = Mutex::new(());

pub fn use_pc(object: usize) {
    PC_ASYNC.store(object, Ordering::Release);
}

/// (object, slot function) of the PC XAsync object, when in use
unsafe fn pc(slot: usize) -> Option<(usize, usize)> {
    let o = PC_ASYNC.load(Ordering::Acquire);
    (o != 0).then(|| (o, *(*(o as *const *const usize)).add(slot)))
}

/// XTaskQueueSubmitCallback on whichever runtime owns the title's task queues (the PC's
/// XAsync object when in use – its queue handles mean nothing to UCL's – else UCL's).
pub unsafe fn submit_callback(queue: *mut c_void, port: u32, ctx: *mut c_void, cb: usize) -> HRESULT {
    if let Some((o, f)) = pc(18) {
        let f: unsafe extern "system" fn(usize, *mut c_void, u32, *mut c_void, usize) -> HRESULT = std::mem::transmute(f);
        return f(o, queue, port, ctx, cb);
    }
    super::taskqueue::XTaskQueueSubmitCallback(queue, port, ctx, cb)
}

pub type XAsyncWork = unsafe extern "system" fn(*mut XAsyncBlock) -> HRESULT;
type Completion = unsafe extern "system" fn(*mut XAsyncBlock);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Operation in progress; not yet completing.
    Pending,
    /// `XAsyncComplete` claimed completion and is running optional cleanup / finalizing header.
    Completing,
    /// Operation finished; if `result_size > 0`, result has not yet been claimed.
    Done,
    /// `XAsyncGetResult` claimed the result and is running `OP_GET_RESULT` + `OP_CLEANUP`.
    Consuming,
    /// Result has been consumed and cleaned up (or `result_size == 0` / error was cleaned up).
    Consumed,
}

struct Inner {
    status: HRESULT,
    result_size: usize,
    phase: Phase,
}

impl Inner {
    fn is_done(&self) -> bool {
        !matches!(self.phase, Phase::Pending | Phase::Completing)
    }
}

pub struct State {
    id: u64,
    provider: usize,
    context: usize,
    identity: usize,
    /// For XAsyncRun.
    work: usize,
    inner: Mutex<Inner>,
    cv: Condvar,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn active_map() -> &'static Mutex<HashMap<usize, Arc<State>>> {
    static ACTIVE: OnceLock<Mutex<HashMap<usize, Arc<State>>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Clone, Copy)]
struct BlockHeader {
    status: HRESULT,
    flags: u8,
    id: u64,
}

unsafe fn write_header(b: *mut XAsyncBlock, h: BlockHeader) {
    let dst = (*b).internal.as_mut_ptr();
    std::ptr::write_unaligned(dst as *mut u32, BLOCK_MAGIC);
    std::ptr::write_unaligned(dst.add(4) as *mut i32, h.status);
    *dst.add(8) = h.flags;
    std::ptr::write_unaligned(dst.add(12) as *mut u64, h.id);
}

unsafe fn read_header(b: *mut XAsyncBlock) -> Option<BlockHeader> {
    if b.is_null() {
        return None;
    }
    let src = (*b).internal.as_ptr();
    if std::ptr::read_unaligned(src as *const u32) != BLOCK_MAGIC {
        return None;
    }
    Some(BlockHeader {
        status: std::ptr::read_unaligned(src.add(4) as *const i32),
        flags: *src.add(8),
        id: std::ptr::read_unaligned(src.add(12) as *const u64),
    })
}

enum Lookup {
    Active(Arc<State>),
    Finished(BlockHeader),
    Invalid,
}

/// Atomically look up an `XAsyncBlock`'s live state or finalized completion header under the
/// `ACTIVE` mutex so completion/removal synchronizes cleanly with concurrent readers.
unsafe fn lookup(b: *mut XAsyncBlock) -> Lookup {
    let map = active_map().lock().unwrap();
    let Some(hdr) = read_header(b) else { return Lookup::Invalid };
    if let Some(s) = map.get(&(b as usize)) {
        if s.id == hdr.id {
            return Lookup::Active(s.clone());
        }
    }
    if hdr.flags & FLAG_DONE != 0 {
        Lookup::Finished(hdr)
    } else {
        Lookup::Invalid
    }
}

unsafe fn register_state(b: *mut XAsyncBlock, s: Arc<State>) {
    if trace_async() {
        crate::xlog_info!("[ASYNC] begin id={} block={b:p} queue={:p} modes={:?} callback={} provider={} identity={:#x}",
            s.id, (*b).queue, taskqueue::queue_modes((*b).queue),
            crate::modules::describe_address((*b).callback), crate::modules::describe_address(s.provider), s.identity);
    }
    let mut map = active_map().lock().unwrap();
    write_header(b, BlockHeader { status: E_PENDING, flags: 0, id: s.id });
    map.insert(b as usize, s);
}

unsafe fn call_provider(s: &State, op: u32, b: *mut XAsyncBlock, buffer: *mut c_void, size: usize) -> HRESULT {
    if s.provider == 0 {
        return S_OK;
    }
    let data = XAsyncProviderData { async_: b, buffer_size: size, buffer, context: s.context as *mut c_void };
    let f: XAsyncProvider = std::mem::transmute(s.provider);
    if trace_async() {
        crate::xlog_info!("[ASYNC] provider enter id={} block={b:p} op={op} size={size}", s.id);
    }
    let hr = f(op, &data);
    if trace_async() {
        crate::xlog_info!("[ASYNC] provider return id={} op={op} hr={:#x}", s.id, hr as u32);
    }
    hr
}

unsafe extern "system" fn do_work_cb(ctx: *mut c_void, canceled: bool) {
    let b = ctx as *mut XAsyncBlock;
    let Lookup::Active(s) = lookup(b) else { return };
    if canceled {
        XAsyncComplete(b, E_ABORT, 0);
        return;
    }
    let hr = if s.work != 0 {
        let f: XAsyncWork = std::mem::transmute(s.work);
        f(b)
    } else {
        call_provider(&s, OP_DO_WORK, b, std::ptr::null_mut(), 0)
    };
    if hr != E_PENDING {
        // providers that finish synchronously in DoWork may not call XAsyncComplete
        let pending = s.inner.lock().unwrap().phase == Phase::Pending;
        if pending {
            XAsyncComplete(b, hr, 0);
        }
    }
}

unsafe extern "system" fn completion_cb(ctx: *mut c_void, _canceled: bool) {
    let b = ctx as *mut XAsyncBlock;
    if trace_async() {
        crate::xlog_info!("[ASYNC] completion block={b:p} callback={}", crate::modules::describe_address((*b).callback));
    }
    if (*b).callback != 0 {
        let f: Completion = std::mem::transmute((*b).callback);
        f(b);
    }
}

pub unsafe extern "system" fn XAsyncBegin(
    b: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: usize,
) -> HRESULT {
    if let Some((o, f)) = pc(7) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, *mut c_void, *const c_void, *const u8, usize) -> HRESULT = std::mem::transmute(f);
        return f(o, b, context, identity, _identity_name, provider);
    }
    if b.is_null() || provider == 0 {
        return E_INVALIDARG;
    }
    let s = Arc::new(State {
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        provider,
        context: context as usize,
        identity: identity as usize,
        work: 0,
        inner: Mutex::new(Inner { status: E_PENDING, result_size: 0, phase: Phase::Pending }),
        cv: Condvar::new(),
    });
    register_state(b, s.clone());
    // A failing Begin fails the async call, not XAsyncBegin (libHttpClient): the caller gets
    // the error once, through the block, and not also as this return value.
    let hr = call_provider(&s, OP_BEGIN, b, std::ptr::null_mut(), 0);
    if hr < 0 {
        XAsyncComplete(b, hr, 0);
    }
    S_OK
}

pub unsafe extern "system" fn XAsyncSchedule(b: *mut XAsyncBlock, delay_ms: u32) -> HRESULT {
    if let Some((o, f)) = pc(9) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, u32) -> HRESULT = std::mem::transmute(f);
        return f(o, b, delay_ms);
    }
    if b.is_null() {
        return E_INVALIDARG;
    }
    let Some(q) = taskqueue::queue_from((*b).queue) else {
        return if (*b).queue.is_null() { taskqueue::E_NO_TASK_QUEUE } else { E_INVALIDARG };
    };
    // a terminated queue takes no new work (libHttpClient: XTaskQueueSubmitDelayedCallback)
    if !taskqueue::submit_delayed(&q, PORT_WORK, delay_ms, Item { cb: do_work_cb as usize, ctx: b as usize }) {
        return E_ABORT;
    }
    S_OK
}

pub unsafe extern "system" fn XAsyncComplete(b: *mut XAsyncBlock, result: HRESULT, required: usize) {
    if let Some((o, f)) = pc(10) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, HRESULT, usize) = std::mem::transmute(f);
        return f(o, b, result, required);
    }
    // E_PENDING is not a completion: the provider still has work to do (libHttpClient).
    if result == E_PENDING {
        return;
    }
    let Lookup::Active(s) = lookup(b) else { return };
    // Atomically claim completion while keeping `is_done() == false` until `OP_CLEANUP` and
    // `write_header` finish, so waiters/pollers cannot destroy `b` or race on `FLAG_CONSUMED`.
    let (status, cleanup_now);
    {
        let mut g = s.inner.lock().unwrap();
        if g.phase != Phase::Pending {
            return;
        }
        g.phase = Phase::Completing;
        status = result;
        g.status = status;
        g.result_size = if status >= 0 { required } else { 0 };
        cleanup_now = g.result_size == 0;
    }
    // Snapshot callback/queue before publishing completion so a waiter woken from
    // `XAsyncGetStatus(b, true)` can safely destroy a stack-allocated `XAsyncBlock`.
    let (cb, queue_ptr) = ((*b).callback, (*b).queue);
    if trace_async() {
        crate::xlog_info!("[ASYNC] complete id={} block={b:p} hr={:#x} size={required} callback={} queue={queue_ptr:p}",
            s.id, result as u32, crate::modules::describe_address(cb));
    }
    if cleanup_now {
        call_provider(&s, OP_CLEANUP, b, std::ptr::null_mut(), 0);
    }
    // Persist the finalized status into `b.internal` under `ACTIVE`, remove `s` if no payload
    // remains, and publish `Done`/`Consumed` (lock order: `ACTIVE` -> `s.inner`) before
    // submitting the completion callback or waking waiters.
    {
        let mut map = active_map().lock().unwrap();
        write_header(b, BlockHeader { status, flags: FLAG_DONE, id: s.id });
        if cleanup_now && map.get(&(b as usize)).is_some_and(|cur| cur.id == s.id) {
            map.remove(&(b as usize));
        }
        let mut g = s.inner.lock().unwrap();
        g.phase = if cleanup_now { Phase::Consumed } else { Phase::Done };
    }
    if cb != 0 {
        if let Some(q) = taskqueue::queue_from(queue_ptr) {
            let _ = taskqueue::submit_now(&q, PORT_COMPLETION, Item { cb: completion_cb as usize, ctx: b as usize });
        }
    }
    s.cv.notify_all();
}

pub unsafe extern "system" fn XAsyncGetStatus(b: *mut XAsyncBlock, wait: bool) -> HRESULT {
    if let Some((o, f)) = pc(3) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, bool) -> HRESULT = std::mem::transmute(f);
        return f(o, b, wait);
    }
    match lookup(b) {
        Lookup::Active(s) => {
            let mut g = s.inner.lock().unwrap();
            if wait {
                while !g.is_done() {
                    g = s.cv.wait(g).unwrap();
                }
            }
            if g.is_done() { g.status } else { E_PENDING }
        }
        Lookup::Finished(h) => h.status,
        Lookup::Invalid => {
            if trace_async() { crate::xlog_info!("[ASYNC] status invalid block={b:p} wait={wait}"); }
            E_INVALIDARG
        }
    }
}

pub unsafe extern "system" fn XAsyncGetResultSize(b: *mut XAsyncBlock, size: *mut usize) -> HRESULT {
    if let Some((o, f)) = pc(4) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, *mut usize) -> HRESULT = std::mem::transmute(f);
        return f(o, b, size);
    }
    match lookup(b) {
        Lookup::Active(s) => {
            let g = s.inner.lock().unwrap();
            if !g.is_done() {
                return E_PENDING;
            }
            if !size.is_null() {
                *size = g.result_size;
            }
            g.status
        }
        Lookup::Finished(h) => {
            if !size.is_null() && h.status >= 0 {
                *size = 0;
            }
            h.status
        }
        Lookup::Invalid => E_INVALIDARG,
    }
}

pub unsafe extern "system" fn XAsyncGetResult(
    b: *mut XAsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if let Some((o, f)) = pc(11) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, *const c_void, usize, *mut c_void, *mut usize) -> HRESULT = std::mem::transmute(f);
        return f(o, b, identity, size, buffer, used);
    }
    if trace_async() {
        crate::xlog_info!("[ASYNC] get-result block={b:p} identity={identity:p} size={size}");
    }
    match lookup(b) {
        Lookup::Invalid => E_INVALIDARG,
        Lookup::Finished(h) => {
            if h.status < 0 {
                return h.status;
            }
            if h.flags & FLAG_CONSUMED != 0 {
                return E_ILLEGAL_METHOD_CALL;
            }
            if !used.is_null() {
                *used = 0;
            }
            S_OK
        }
        Lookup::Active(s) => {
            let (status, need) = {
                let mut g = s.inner.lock().unwrap();
                if !g.is_done() {
                    return E_PENDING;
                }
                if !identity.is_null() && s.identity != 0 && identity as usize != s.identity {
                    return E_INVALIDARG;
                }
                if g.status < 0 {
                    return g.status;
                }
                if g.result_size > 0 {
                    if g.phase != Phase::Done {
                        return E_ILLEGAL_METHOD_CALL;
                    }
                    if size < g.result_size || buffer.is_null() {
                        return E_NOT_SUFFICIENT_BUFFER;
                    }
                    // Atomically claim the single result-consumption / OP_CLEANUP slot.
                    g.phase = Phase::Consuming;
                }
                (g.status, g.result_size)
            };
            if need > 0 {
                let hr = call_provider(&s, OP_GET_RESULT, b, buffer, size);
                if !used.is_null() {
                    *used = need;
                }
                call_provider(&s, OP_CLEANUP, b, std::ptr::null_mut(), 0);
                let mut map = active_map().lock().unwrap();
                write_header(b, BlockHeader { status, flags: FLAG_DONE | FLAG_CONSUMED, id: s.id });
                if map.get(&(b as usize)).is_some_and(|cur| cur.id == s.id) {
                    map.remove(&(b as usize));
                }
                s.inner.lock().unwrap().phase = Phase::Consumed;
                return hr;
            }
            if !used.is_null() {
                *used = 0;
            }
            S_OK
        }
    }
}

pub unsafe extern "system" fn XAsyncCancel(b: *mut XAsyncBlock) {
    if let Some((o, f)) = pc(5) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock) = std::mem::transmute(f);
        return f(o, b);
    }
    let Lookup::Active(s) = lookup(b) else { return };
    if s.inner.lock().unwrap().phase != Phase::Pending {
        return;
    }
    // Cancellation is the provider's to do, as in libHttpClient's XAsyncCancel: one that
    // supports it completes with E_ABORT (now or later), one that does not (XAsyncRun, UCL's
    // own `begin_with`) runs to its normal end. Completing here would run the provider's
    // cleanup while its DoWork may still be running.
    let _ = call_provider(&s, OP_CANCEL, b, std::ptr::null_mut(), 0);
}

pub unsafe extern "system" fn XAsyncRun(b: *mut XAsyncBlock, work: usize) -> HRESULT {
    if let Some((o, f)) = pc(6) {
        let f: unsafe extern "system" fn(usize, *mut XAsyncBlock, usize) -> HRESULT = std::mem::transmute(f);
        return f(o, b, work);
    }
    if b.is_null() || work == 0 {
        return E_INVALIDARG;
    }
    let s = Arc::new(State {
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        provider: 0,
        context: 0,
        identity: 0,
        work,
        inner: Mutex::new(Inner { status: E_PENDING, result_size: 0, phase: Phase::Pending }),
        cv: Condvar::new(),
    });
    register_state(b, s);
    let hr = XAsyncSchedule(b, 0);
    if hr < 0 {
        XAsyncComplete(b, hr, 0);
    }
    S_OK
}

// ---------------------------------------------------------------------------------------
// Helper for our own async APIs: run `work` on the queue, complete with a byte payload
// (with optional relative-to-buffer pointer fixups applied in OP_GET_RESULT).
// ---------------------------------------------------------------------------------------

/// Serialized async result bytes plus byte offsets within `bytes` holding relative `usize`
/// offsets that must be relocated by adding the destination buffer's base address.
pub struct PayloadBuf {
    pub bytes: Vec<u8>,
    pub fixups: Vec<usize>,
}

struct Payload {
    result: Mutex<Option<Result<PayloadBuf, HRESULT>>>,
    work: Mutex<Option<Box<dyn FnOnce() -> Result<PayloadBuf, HRESULT> + Send>>>,
}

unsafe extern "system" fn payload_provider(op: u32, data: *const XAsyncProviderData) -> HRESULT {
    let d = &*data;
    let p = &*(d.context as *const Payload);
    match op {
        OP_BEGIN => XAsyncSchedule(d.async_, 0),
        OP_DO_WORK => {
            let w = p.work.lock().unwrap().take();
            let r = w.map(|f| f()).unwrap_or(Err(crate::util::E_FAIL));
            let (hr, size) = match &r {
                Ok(pb) => (S_OK, pb.bytes.len()),
                Err(e) => (*e, 0),
            };
            *p.result.lock().unwrap() = Some(r);
            XAsyncComplete(d.async_, hr, size);
            S_OK
        }
        OP_GET_RESULT => {
            if let Some(Ok(pb)) = p.result.lock().unwrap().as_ref() {
                let n = pb.bytes.len().min(d.buffer_size);
                let dst = d.buffer as *mut u8;
                std::ptr::copy_nonoverlapping(pb.bytes.as_ptr(), dst, n);
                let base = dst as usize;
                for &off in &pb.fixups {
                    if off + std::mem::size_of::<usize>() <= n {
                        let slot = dst.add(off) as *mut usize;
                        let rel = std::ptr::read_unaligned(slot);
                        std::ptr::write_unaligned(slot, base.wrapping_add(rel));
                    }
                }
            }
            S_OK
        }
        OP_CLEANUP => {
            drop(Box::from_raw(d.context as *mut Payload));
            S_OK
        }
        _ => S_OK,
    }
}

/// Start an async op whose result is `work()`'s bytes; `identity` ties GetResult calls.
pub unsafe fn begin_with<F>(b: *mut XAsyncBlock, identity: usize, work: F) -> HRESULT
where
    F: FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
{
    begin_with_fixups(b, identity, move || work().map(|bytes| PayloadBuf { bytes, fixups: Vec::new() }))
}

/// Start an async op whose result buffer contains internal pointers relocated in `OP_GET_RESULT`.
pub unsafe fn begin_with_fixups<F>(b: *mut XAsyncBlock, identity: usize, work: F) -> HRESULT
where
    F: FnOnce() -> Result<PayloadBuf, HRESULT> + Send + 'static,
{
    let p = Box::into_raw(Box::new(Payload { result: Mutex::new(None), work: Mutex::new(Some(Box::new(work))) }));
    let hr = XAsyncBegin(b, p as *mut c_void, identity as *const c_void, std::ptr::null(), payload_provider as usize);
    if hr < 0 {
        // SAFETY: `XAsyncBegin` rejected the call before adopting `p`, so `OP_CLEANUP` will
        // never run; reclaim the `Box<Payload>` allocated above to avoid leaking it.
        drop(Box::from_raw(p));
    }
    hr
}

#[cfg(test)]
mod tests;
