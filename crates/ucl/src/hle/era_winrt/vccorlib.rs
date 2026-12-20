//! Clean-room HLE fallback for Microsoft C++/CX WinRT runtime (`vccorlib110.dll` /
//! `vccorlib120.dll` / `vccorlib140.dll`).
//!
//! Only consulted by `resolver::resolve_hle` when the matching system `vccorlib*.dll` is absent
//! (e.g. Wine on PS5). On Windows PCs where the native runtime is installed, the system DLL keeps
//! priority for every export other than `GetActivationFactoryByPCWSTR`.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Com::{CoTaskMemAlloc, CoTaskMemFree};
use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapAlloc, HeapFree, HEAP_ZERO_MEMORY};

use super::{
    combase_proc, delete_hstring, make_hstring, Guid, HString, E_FAIL, E_INVALIDARG,
    E_NOINTERFACE, E_OUTOFMEMORY, E_POINTER, IID_IAGILE_OBJECT, IID_IINSPECTABLE, IID_IUNKNOWN,
};
use crate::util::{HRESULT, S_OK};

const E_BOUNDS: HRESULT = 0x8000_000B_u32 as i32;
const E_CHANGED_STATE: HRESULT = 0x8000_000C_u32 as i32;
const E_ACCESSDENIED: HRESULT = 0x8007_0005_u32 as i32;
const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const RPC_E_DISCONNECTED: HRESULT = 0x8001_0108_u32 as i32;
const RPC_E_WRONG_THREAD: HRESULT = 0x8001_010E_u32 as i32;
const RO_E_CLOSED: HRESULT = 0x8000_0013_u32 as i32;
const REGDB_E_CLASSNOTREG: HRESULT = 0x8004_0154_u32 as i32;
const S_FALSE: HRESULT = 1;

const IID_IWEAK_REFERENCE: Guid =
    Guid::new(0x00000037, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
const IID_IWEAK_REFERENCE_SOURCE: Guid =
    Guid::new(0x00000038, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
const IID_IPROPERTY_VALUE: Guid =
    Guid::new(0x4bd682dd, 0x7554, 0x40e9, [0x9a, 0x9b, 0x82, 0x65, 0x4e, 0xde, 0x7e, 0x62]);

// ---------------------------------------------------------------------------------------
// Minimal COM helpers
// ---------------------------------------------------------------------------------------

unsafe fn com_qi(obj: *mut c_void, riid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if obj.is_null() || riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    let vtbl = *(obj as *const *const usize);
    if vtbl.is_null() {
        *out = ptr::null_mut();
        return E_NOINTERFACE;
    }
    let f: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(0));
    f(obj, riid, out)
}

unsafe fn com_add_ref(obj: *mut c_void) -> u32 {
    if obj.is_null() {
        return 0;
    }
    let vtbl = *(obj as *const *const usize);
    if vtbl.is_null() {
        return 0;
    }
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(1));
    f(obj)
}

unsafe fn com_release(obj: *mut c_void) -> u32 {
    if obj.is_null() {
        return 0;
    }
    let vtbl = *(obj as *const *const usize);
    if vtbl.is_null() {
        return 0;
    }
    let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
    f(obj)
}

unsafe fn com_get_runtime_class_name(obj: *mut c_void, out: *mut HString) -> HRESULT {
    let mut insp: *mut c_void = ptr::null_mut();
    let hr = com_qi(obj, &IID_IINSPECTABLE, &mut insp);
    if hr < 0 || insp.is_null() {
        return hr;
    }
    let vtbl = *(insp as *const *const usize);
    let f: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT =
        std::mem::transmute(*vtbl.add(4));
    let res = f(insp, out);
    com_release(insp);
    res
}

// ---------------------------------------------------------------------------------------
// Shared IInspectable methods for simple HLE objects
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn noop_get_iids(
    _: *mut c_void,
    iid_count: *mut u32,
    iids: *mut *mut Guid,
) -> HRESULT {
    if !iid_count.is_null() {
        *iid_count = 0;
    }
    if !iids.is_null() {
        *iids = ptr::null_mut();
    }
    S_OK
}

unsafe extern "system" fn noop_get_trust_level(_: *mut c_void, level: *mut i32) -> HRESULT {
    if !level.is_null() {
        *level = 0;
    }
    S_OK
}

unsafe extern "system" fn obj_class_name(_: *mut c_void, out: *mut HString) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = make_hstring("Platform.Object");
    S_OK
}

unsafe extern "system" fn type_class_name(_: *mut c_void, out: *mut HString) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = make_hstring("Platform.Type");
    S_OK
}

// ---------------------------------------------------------------------------------------
// Process initialization & command-line arguments
// ---------------------------------------------------------------------------------------

unsafe extern "C" fn initialize_data(_flags: i32) -> HRESULT {
    type RoInitializeFn = unsafe extern "system" fn(i32) -> HRESULT;
    if let Some(p) = combase_proc("RoInitialize") {
        let f: RoInitializeFn = std::mem::transmute(p);
        let hr = f(1); // RO_INIT_MULTITHREADED
        if hr < 0 && hr != S_FALSE {
            // RPC_E_CHANGED_MODE is fine if thread already initialized COM/WinRT.
            crate::xlog_info!("era/vccorlib: RoInitialize(MTA) returned {:#x}", hr as u32);
        }
    }
    S_OK
}

unsafe extern "C" fn uninitialize_data(_flags: i32) {}

fn parse_cmdline_utf16(cmd: &[u16]) -> Vec<Vec<u16>> {
    let mut args = Vec::new();
    let mut i = 0usize;
    let n = cmd.len();
    while i < n {
        while i < n && (cmd[i] == b' ' as u16 || cmd[i] == b'\t' as u16) {
            i += 1;
        }
        if i >= n {
            break;
        }
        let mut arg = Vec::new();
        let mut in_quotes = false;
        while i < n {
            let mut backslashes = 0usize;
            while i < n && cmd[i] == b'\\' as u16 {
                backslashes += 1;
                i += 1;
            }
            if i < n && cmd[i] == b'"' as u16 {
                for _ in 0..(backslashes / 2) {
                    arg.push(b'\\' as u16);
                }
                if backslashes % 2 == 1 {
                    arg.push(b'"' as u16);
                } else {
                    in_quotes = !in_quotes;
                }
                i += 1;
            } else {
                for _ in 0..backslashes {
                    arg.push(b'\\' as u16);
                }
                if i >= n {
                    break;
                }
                if !in_quotes && (cmd[i] == b' ' as u16 || cmd[i] == b'\t' as u16) {
                    break;
                }
                arg.push(cmd[i]);
                i += 1;
            }
        }
        arg.push(0);
        args.push(arg);
    }
    if args.is_empty() {
        let mut fallback: Vec<u16> = "title.exe".encode_utf16().collect();
        fallback.push(0);
        args.push(fallback);
    }
    args
}

struct CachedCmdArgs {
    _strings: Vec<Vec<u16>>,
    ptrs: Vec<usize>,
    argc: i32,
}

unsafe extern "C" fn get_cmd_arguments(argc: *mut i32) -> *mut *mut u16 {
    static ARGS: OnceLock<CachedCmdArgs> = OnceLock::new();
    let cached = ARGS.get_or_init(|| {
        let raw = crate::hle::kernelx::GetCommandLineW();
        let slice = if raw.is_null() {
            &[][..]
        } else {
            let mut len = 0usize;
            while len < 32768 && *raw.add(len) != 0 {
                len += 1;
            }
            std::slice::from_raw_parts(raw, len)
        };
        let mut strings = parse_cmdline_utf16(slice);
        let mut ptrs = Vec::with_capacity(strings.len() + 1);
        for s in &mut strings {
            ptrs.push(s.as_mut_ptr() as usize);
        }
        ptrs.push(0);
        let argc = strings.len().min(i32::MAX as usize) as i32;
        CachedCmdArgs { _strings: strings, ptrs, argc }
    });
    if !argc.is_null() {
        *argc = cached.argc;
    }
    cached.ptrs.as_ptr() as *mut *mut u16
}

// ---------------------------------------------------------------------------------------
// Platform::Details::Heap
// ---------------------------------------------------------------------------------------

unsafe extern "C" fn heap_allocate(bytes: usize) -> *mut c_void {
    let heap = GetProcessHeap();
    if heap.is_null() {
        return ptr::null_mut();
    }
    HeapAlloc(heap, HEAP_ZERO_MEMORY, bytes.max(1))
}

unsafe extern "C" fn heap_free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    let heap = GetProcessHeap();
    if !heap.is_null() {
        HeapFree(heap, 0, p);
    }
}

unsafe extern "C" fn heap_allocate_exception(bytes: usize) -> *mut c_void {
    heap_allocate(bytes)
}

unsafe extern "C" fn heap_free_exception(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    exception_table().lock().unwrap_or_else(|e| e.into_inner()).remove(&(p as usize));
    heap_free(p);
}

// ---------------------------------------------------------------------------------------
// EventSource (ref-counted COM EventTargetArray with COW snapshot safety)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct IUnknownVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct EventTargetArray {
    vtbl: *const IUnknownVtbl,
    refs: AtomicU32,
    entries: Vec<(i64, usize)>,
}

static EVENT_TARGET_ARRAY_VTBL: IUnknownVtbl = IUnknownVtbl {
    qi: eta_qi,
    add_ref: eta_add_ref,
    release: eta_release,
};

struct EventSourceState {
    live_arrays: HashSet<usize>,
}

static EVENT_SOURCE_STATE: OnceLock<Mutex<EventSourceState>> = OnceLock::new();
static NEXT_EVENT_TOKEN: AtomicI64 = AtomicI64::new(1);

fn event_state() -> &'static Mutex<EventSourceState> {
    EVENT_SOURCE_STATE.get_or_init(|| Mutex::new(EventSourceState { live_arrays: HashSet::new() }))
}

unsafe extern "system" fn eta_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IAGILE_OBJECT {
        eta_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn eta_add_ref(this: *mut c_void) -> u32 {
    (*(this as *const EventTargetArray)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn eta_release(this: *mut c_void) -> u32 {
    let arr = this as *mut EventTargetArray;
    let prev = (*arr).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let delegates = {
            let mut st = event_state().lock().unwrap_or_else(|e| e.into_inner());
            st.live_arrays.remove(&(this as usize));
            drop(st);
            let boxed = Box::from_raw(arr);
            boxed.entries
        };
        for (_, d) in delegates {
            if d != 0 {
                com_release(d as *mut c_void);
            }
        }
    }
    prev.saturating_sub(1)
}

unsafe extern "C" fn event_source_initialize(targets: *mut *mut c_void) {
    if !targets.is_null() {
        *targets = ptr::null_mut();
    }
}

unsafe extern "C" fn event_source_uninitialize(targets: *mut *mut c_void) {
    if targets.is_null() {
        return;
    }
    let (old, old_is_ours) = {
        let st = event_state().lock().unwrap_or_else(|e| e.into_inner());
        let old = *targets;
        *targets = ptr::null_mut();
        let is_ours = !old.is_null() && st.live_arrays.contains(&(old as usize));
        (old, is_ours)
    };
    if old_is_ours {
        eta_release(old);
    } else if !old.is_null() {
        com_release(old);
    }
}

unsafe extern "C" fn event_source_add(
    targets: *mut *mut c_void,
    _event_lock: *mut c_void,
    delegate: *mut c_void,
) -> i64 {
    if targets.is_null() || delegate.is_null() {
        return 0;
    }
    com_add_ref(delegate);
    let token = NEXT_EVENT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let (old, old_is_ours) = {
        let mut st = event_state().lock().unwrap_or_else(|e| e.into_inner());
        let old = *targets;
        let is_ours = !old.is_null() && st.live_arrays.contains(&(old as usize));
        let mut entries = if is_ours {
            (*(old as *const EventTargetArray)).entries.clone()
        } else {
            Vec::new()
        };
        for &(_, d) in &entries {
            if d != 0 {
                com_add_ref(d as *mut c_void);
            }
        }
        entries.push((token, delegate as usize));
        let arr = Box::into_raw(Box::new(EventTargetArray {
            vtbl: &EVENT_TARGET_ARRAY_VTBL,
            refs: AtomicU32::new(1),
            entries,
        }));
        st.live_arrays.insert(arr as usize);
        *targets = arr as *mut c_void;
        (old, is_ours)
    };
    if old_is_ours {
        eta_release(old);
    } else if !old.is_null() {
        com_release(old);
    }
    token
}

unsafe extern "C" fn event_source_remove(
    targets: *mut *mut c_void,
    _event_lock: *mut c_void,
    token: i64,
) {
    if targets.is_null() || token == 0 {
        return;
    }
    let old = {
        let mut st = event_state().lock().unwrap_or_else(|e| e.into_inner());
        let old = *targets;
        if old.is_null() || !st.live_arrays.contains(&(old as usize)) {
            return;
        }
        let src = &(*(old as *const EventTargetArray)).entries;
        if !src.iter().any(|&(t, _)| t == token) {
            return;
        }
        let mut entries = Vec::with_capacity(src.len().saturating_sub(1));
        for &(t, d) in src {
            if t != token {
                if d != 0 {
                    com_add_ref(d as *mut c_void);
                }
                entries.push((t, d));
            }
        }
        if entries.is_empty() {
            *targets = ptr::null_mut();
        } else {
            let arr = Box::into_raw(Box::new(EventTargetArray {
                vtbl: &EVENT_TARGET_ARRAY_VTBL,
                refs: AtomicU32::new(1),
                entries,
            }));
            st.live_arrays.insert(arr as usize);
            *targets = arr as *mut c_void;
        }
        old
    };
    eta_release(old);
}

unsafe extern "C" fn event_source_get_target_array(
    targets_val: *mut c_void,
    _event_lock: *mut c_void,
) -> *mut c_void {
    if targets_val.is_null() {
        return ptr::null_mut();
    }
    let st = event_state().lock().unwrap_or_else(|e| e.into_inner());
    if !st.live_arrays.contains(&(targets_val as usize)) {
        return ptr::null_mut();
    }
    let arr = &*(targets_val as *const EventTargetArray);
    if arr
        .refs
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| (c > 0).then_some(c + 1))
        .is_err()
    {
        return ptr::null_mut();
    }
    targets_val
}

unsafe extern "C" fn event_source_get_target_array_size(arr: *mut c_void) -> u32 {
    if arr.is_null() {
        return 0;
    }
    let st = event_state().lock().unwrap_or_else(|e| e.into_inner());
    if !st.live_arrays.contains(&(arr as usize)) {
        return 0;
    }
    (*(arr as *const EventTargetArray)).entries.len().min(u32::MAX as usize) as u32
}

unsafe extern "C" fn event_source_get_target_array_event(
    arr: *mut c_void,
    index: u32,
) -> *mut c_void {
    if arr.is_null() {
        return ptr::null_mut();
    }
    let st = event_state().lock().unwrap_or_else(|e| e.into_inner());
    if !st.live_arrays.contains(&(arr as usize)) {
        return ptr::null_mut();
    }
    let arr_ref = &*(arr as *const EventTargetArray);
    arr_ref
        .entries
        .get(index as usize)
        .map_or(ptr::null_mut(), |&(_, d)| d as *mut c_void)
}

// ---------------------------------------------------------------------------------------
// Object, Delegate, GetIidsFn, WeakReference, Apartment Context
// ---------------------------------------------------------------------------------------

unsafe extern "C" fn object_ctor(this: *mut c_void) -> *mut c_void {
    this
}

unsafe extern "C" fn delegate_ctor(this: *mut c_void) -> *mut c_void {
    this
}

unsafe extern "C" fn object_equals(this: *mut c_void, other: *mut c_void) -> bool {
    if this == other {
        return true;
    }
    if this.is_null() || other.is_null() {
        return false;
    }
    let mut a: *mut c_void = ptr::null_mut();
    let mut b: *mut c_void = ptr::null_mut();
    let hr_a = com_qi(this, &IID_IUNKNOWN, &mut a);
    let hr_b = com_qi(other, &IID_IUNKNOWN, &mut b);
    let eq = hr_a >= 0 && hr_b >= 0 && a == b;
    if !a.is_null() {
        com_release(a);
    }
    if !b.is_null() {
        com_release(b);
    }
    eq
}

unsafe extern "C" fn get_iids_fn(
    count: i32,
    iid_count: *mut u32,
    src_iids: *const Guid,
    out_iids: *mut *mut Guid,
) -> HRESULT {
    if iid_count.is_null() || out_iids.is_null() {
        return E_POINTER;
    }
    if count <= 0 || src_iids.is_null() {
        *iid_count = 0;
        *out_iids = ptr::null_mut();
        return S_OK;
    }
    let n = count as usize;
    let bytes = match n.checked_mul(std::mem::size_of::<Guid>()) {
        Some(b) => b,
        None => return E_OUTOFMEMORY,
    };
    let buf = CoTaskMemAlloc(bytes) as *mut Guid;
    if buf.is_null() {
        *iid_count = 0;
        *out_iids = ptr::null_mut();
        return E_OUTOFMEMORY;
    }
    ptr::copy_nonoverlapping(src_iids, buf, n);
    *iid_count = count as u32;
    *out_iids = buf;
    S_OK
}

#[repr(C)]
struct WeakRefVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    resolve: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct HleWeakReference {
    vtbl: *const WeakRefVtbl,
    refs: AtomicU32,
    target: *mut c_void,
}

static WEAK_REF_VTBL: WeakRefVtbl = WeakRefVtbl {
    qi: wr_qi,
    add_ref: wr_add_ref,
    release: wr_release,
    resolve: wr_resolve,
};

unsafe extern "system" fn wr_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IWEAK_REFERENCE || g == IID_IAGILE_OBJECT {
        wr_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn wr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *const HleWeakReference)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn wr_release(this: *mut c_void) -> u32 {
    let wr = this as *mut HleWeakReference;
    let prev = (*wr).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let target = (*wr).target;
        drop(Box::from_raw(wr));
        if !target.is_null() {
            com_release(target);
        }
    }
    prev.saturating_sub(1)
}

unsafe extern "system" fn wr_resolve(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> HRESULT {
    if out.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let target = (*(this as *const HleWeakReference)).target;
    if target.is_null() {
        *out = ptr::null_mut();
        return S_OK;
    }
    com_qi(target, riid, out)
}

unsafe extern "C" fn get_weak_reference(obj: *mut c_void) -> *mut c_void {
    if obj.is_null() {
        return ptr::null_mut();
    }
    let mut source: *mut c_void = ptr::null_mut();
    if com_qi(obj, &IID_IWEAK_REFERENCE_SOURCE, &mut source) >= 0 && !source.is_null() {
        let vtbl = *(source as *const *const usize);
        let get_wr: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(*vtbl.add(3));
        let mut wr: *mut c_void = ptr::null_mut();
        let hr = get_wr(source, &mut wr);
        com_release(source);
        if hr >= 0 && !wr.is_null() {
            return wr;
        }
    }
    com_add_ref(obj);
    Box::into_raw(Box::new(HleWeakReference {
        vtbl: &WEAK_REF_VTBL,
        refs: AtomicU32::new(1),
        target: obj,
    })) as *mut c_void
}

unsafe extern "C" fn resolve_weak_reference(
    riid: *const Guid,
    weak_ref: *mut *mut c_void,
) -> *mut c_void {
    if riid.is_null() || weak_ref.is_null() || (*weak_ref).is_null() {
        return ptr::null_mut();
    }
    let wr = *weak_ref;
    let vtbl = *(wr as *const *const usize);
    if vtbl.is_null() {
        return ptr::null_mut();
    }
    let resolve: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(3));
    let mut out: *mut c_void = ptr::null_mut();
    if resolve(wr, riid, &mut out) >= 0 {
        out
    } else {
        ptr::null_mut()
    }
}

#[repr(C)]
struct NeutralContext {
    vtbl: *const IUnknownVtbl,
}

unsafe extern "system" fn ctx_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IAGILE_OBJECT {
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn ctx_add_ref(_: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn ctx_release(_: *mut c_void) -> u32 {
    1
}

static NEUTRAL_CTX_VTBL: IUnknownVtbl = IUnknownVtbl {
    qi: ctx_qi,
    add_ref: ctx_add_ref,
    release: ctx_release,
};

static mut NEUTRAL_CTX: NeutralContext = NeutralContext { vtbl: &NEUTRAL_CTX_VTBL };

unsafe extern "C" fn get_object_context() -> *mut c_void {
    ptr::addr_of_mut!(NEUTRAL_CTX) as *mut c_void
}

unsafe extern "C" fn release_in_context_impl(obj: *mut c_void, _ctx: *mut c_void) -> HRESULT {
    if !obj.is_null() {
        com_release(obj);
    }
    S_OK
}

unsafe extern "C" fn get_proxy_impl(
    obj: *mut c_void,
    riid: *const Guid,
    _outer: *mut c_void,
    proxy: *mut *mut c_void,
) -> HRESULT {
    if proxy.is_null() || riid.is_null() {
        return E_POINTER;
    }
    if obj.is_null() {
        *proxy = ptr::null_mut();
        return E_POINTER;
    }
    com_qi(obj, riid, proxy)
}

// ---------------------------------------------------------------------------------------
// Boxing, Type ID, ToString
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct IBoxVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_value: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
}

#[repr(C)]
struct HleBoxedValue {
    vtbl: *const IBoxVtbl,
    refs: AtomicU32,
    size: usize,
    data: [u8; 16],
}

static IBOX_VTBL: IBoxVtbl = IBoxVtbl {
    qi: box_qi,
    add_ref: box_add_ref,
    release: box_release,
    get_iids: noop_get_iids,
    get_runtime_class_name: obj_class_name,
    get_trust_level: noop_get_trust_level,
    get_value: box_get_value,
};

unsafe extern "system" fn box_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT || g == IID_IPROPERTY_VALUE {
        box_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn box_add_ref(this: *mut c_void) -> u32 {
    (*(this as *const HleBoxedValue)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn box_release(this: *mut c_void) -> u32 {
    let b = this as *mut HleBoxedValue;
    let prev = (*b).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(b));
    }
    prev.saturating_sub(1)
}

unsafe extern "system" fn box_get_value(this: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let b = &*(this as *const HleBoxedValue);
    let n = b.size.min(b.data.len());
    ptr::copy_nonoverlapping(b.data.as_ptr(), out, n);
    S_OK
}

unsafe extern "C" fn get_ibox_vtable(_ptr: *mut c_void) -> *mut c_void {
    ptr::addr_of!(IBOX_VTBL) as *mut c_void
}

unsafe extern "C" fn get_ibox_array_vtable(_ptr: *mut c_void) -> *mut c_void {
    ptr::addr_of!(IBOX_VTBL) as *mut c_void
}

unsafe extern "C" fn create_value(_ty: *mut c_void, val: *const c_void) -> *mut c_void {
    let size = 8usize;
    let mut data = [0u8; 16];
    if !val.is_null() {
        ptr::copy_nonoverlapping(val as *const u8, data.as_mut_ptr(), size);
    }
    Box::into_raw(Box::new(HleBoxedValue {
        vtbl: &IBOX_VTBL,
        refs: AtomicU32::new(1),
        size,
        data,
    })) as *mut c_void
}

#[repr(C)]
struct IInspectableVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
}

#[repr(C)]
struct HlePlatformType {
    vtbl: *const IInspectableVtbl,
    refs: AtomicU32,
}

static TYPE_VTBL: IInspectableVtbl = IInspectableVtbl {
    qi: type_qi,
    add_ref: type_add_ref,
    release: type_release,
    get_iids: noop_get_iids,
    get_runtime_class_name: type_class_name,
    get_trust_level: noop_get_trust_level,
};

unsafe extern "system" fn type_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT {
        type_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn type_add_ref(this: *mut c_void) -> u32 {
    (*(this as *const HlePlatformType)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn type_release(this: *mut c_void) -> u32 {
    let t = this as *mut HlePlatformType;
    let prev = (*t).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(t));
    }
    prev.saturating_sub(1)
}

unsafe extern "C" fn abi_make_type_id(_desc: *const c_void) -> *mut c_void {
    Box::into_raw(Box::new(HlePlatformType {
        vtbl: &TYPE_VTBL,
        refs: AtomicU32::new(1),
    })) as *mut c_void
}

unsafe extern "C" fn abi_object_to_string(obj: *mut c_void, _use_type_name: bool) -> HString {
    if !obj.is_null() {
        let mut s: HString = ptr::null_mut();
        if com_get_runtime_class_name(obj, &mut s) >= 0 && !s.is_null() {
            return s;
        }
    }
    make_hstring("Platform.Object")
}

unsafe extern "C" fn uint64_to_string(this: *const u64) -> HString {
    let v = if this.is_null() { 0 } else { *this };
    make_hstring(&v.to_string())
}

// ---------------------------------------------------------------------------------------
// Platform::Exception (side-table tracked so in-place ctors assume only vtbl @ offset 0)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ExceptionMeta {
    refs: u32,
    hr: HRESULT,
    owned: bool,
}

static EXCEPTION_TABLE: OnceLock<Mutex<HashMap<usize, ExceptionMeta>>> = OnceLock::new();

fn exception_table() -> &'static Mutex<HashMap<usize, ExceptionMeta>> {
    EXCEPTION_TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[repr(C)]
struct ExceptionVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_hresult: unsafe extern "system" fn(*mut c_void, *mut HRESULT) -> HRESULT,
    get_message: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    reserved8: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    reserved9: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    reserved10: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    reserved11: unsafe extern "system" fn(*mut c_void) -> HRESULT,
}

#[repr(C)]
struct HleException {
    vtbl: *const ExceptionVtbl,
}

static EXCEPTION_VTBL: ExceptionVtbl = ExceptionVtbl {
    qi: exc_qi,
    add_ref: exc_add_ref,
    release: exc_release,
    get_iids: noop_get_iids,
    get_runtime_class_name: exc_class_name,
    get_trust_level: noop_get_trust_level,
    get_hresult: exc_get_hresult,
    get_message: exc_get_message_prop,
    reserved8: exc_not_impl,
    reserved9: exc_not_impl,
    reserved10: exc_not_impl,
    reserved11: exc_not_impl,
};

unsafe extern "system" fn exc_get_hresult(this: *mut c_void, out: *mut HRESULT) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = recreate_from_exception(this);
    S_OK
}

unsafe extern "system" fn exc_get_message_prop(this: *mut c_void, out: *mut HString) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = exception_get_message(this);
    S_OK
}

unsafe extern "system" fn exc_not_impl(_this: *mut c_void) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "system" fn exc_class_name(_: *mut c_void, out: *mut HString) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = make_hstring("Platform.Exception");
    S_OK
}

unsafe extern "system" fn exc_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || riid.is_null() {
        return E_POINTER;
    }
    let g = *riid;
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT {
        exc_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}

unsafe extern "system" fn exc_add_ref(this: *mut c_void) -> u32 {
    let mut tab = exception_table().lock().unwrap_or_else(|e| e.into_inner());
    let entry = tab.entry(this as usize).or_insert(ExceptionMeta {
        refs: 1,
        hr: E_FAIL,
        owned: false,
    });
    entry.refs = entry.refs.saturating_add(1);
    entry.refs
}

unsafe extern "system" fn exc_release(this: *mut c_void) -> u32 {
    let (remaining, owned) = {
        let mut tab = exception_table().lock().unwrap_or_else(|e| e.into_inner());
        match tab.get_mut(&(this as usize)) {
            Some(meta) if meta.refs > 1 => {
                meta.refs -= 1;
                (meta.refs, false)
            }
            Some(meta) => {
                let owned = meta.owned;
                tab.remove(&(this as usize));
                (0, owned)
            }
            None => (0, false),
        }
    };
    if remaining == 0 && owned {
        drop(Box::from_raw(this as *mut HleException));
    }
    remaining
}

unsafe fn init_exception_in_place(this: *mut c_void, hr: HRESULT) -> *mut c_void {
    if this.is_null() {
        return ptr::null_mut();
    }
    *(this as *mut *const ExceptionVtbl) = &EXCEPTION_VTBL;
    exception_table().lock().unwrap_or_else(|e| e.into_inner()).insert(
        this as usize,
        ExceptionMeta { refs: 1, hr, owned: false },
    );
    this
}

unsafe extern "C" fn ctor_invalid_arg_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, E_INVALIDARG)
}
unsafe extern "C" fn ctor_null_ref_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, E_POINTER)
}
unsafe extern "C" fn ctor_out_of_bounds_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, E_BOUNDS)
}
unsafe extern "C" fn ctor_changed_state_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, E_CHANGED_STATE)
}
unsafe extern "C" fn ctor_oom_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, E_OUTOFMEMORY)
}
unsafe extern "C" fn ctor_failure_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, E_FAIL)
}
unsafe extern "C" fn ctor_disconnected_exc(this: *mut c_void) -> *mut c_void {
    init_exception_in_place(this, RPC_E_DISCONNECTED)
}

unsafe extern "C" fn create_exception(hr: HRESULT) -> *mut c_void {
    let exc = Box::into_raw(Box::new(HleException { vtbl: &EXCEPTION_VTBL }));
    exception_table().lock().unwrap_or_else(|e| e.into_inner()).insert(
        exc as usize,
        ExceptionMeta { refs: 1, hr, owned: true },
    );
    exc as *mut c_void
}

unsafe extern "C" fn recreate_exception(hr: HRESULT) -> *mut c_void {
    create_exception(hr)
}

unsafe extern "C" fn recreate_from_exception(exc: *mut c_void) -> HRESULT {
    if exc.is_null() {
        return E_FAIL;
    }
    exception_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(exc as usize))
        .map_or(E_FAIL, |m| m.hr)
}

unsafe extern "C" fn exception_get_message(this: *mut c_void) -> HString {
    let hr = if this.is_null() {
        E_FAIL
    } else {
        exception_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(this as usize))
            .map_or(E_FAIL, |m| m.hr)
    };
    make_hstring(&format!("{:#010x}", hr as u32))
}

// ---------------------------------------------------------------------------------------
// WinRT raise helpers & FailFast (rate-limited warnings; no MSVC C++/CX throw frame)
// ---------------------------------------------------------------------------------------

fn log_raise(name: &str, hr: HRESULT) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let n = COUNT.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    if n.is_power_of_two() {
        crate::xlog_error!(
            "era/vccorlib: {name} (hr={:#010x}, event #{n}; raising non-continuable exception)",
            hr as u32
        );
    }
}

unsafe fn raise_noreturn(name: &str, hr: HRESULT) -> ! {
    log_raise(name, hr);
    const EXCEPTION_NONCONTINUABLE: u32 = 1;
    const CXX_EXCEPTION_CODE: u32 = 0xE06D_7363;
    windows_sys::Win32::System::Diagnostics::Debug::RaiseException(
        CXX_EXCEPTION_CODE,
        EXCEPTION_NONCONTINUABLE,
        0,
        ptr::null(),
    );
    std::process::abort();
}

unsafe extern "C" fn raise_invalid_arg() -> ! { raise_noreturn("InvalidArgumentException", E_INVALIDARG); }
unsafe extern "C" fn raise_failure() -> ! { raise_noreturn("FailureException", E_FAIL); }
unsafe extern "C" fn raise_changed_state() -> ! { raise_noreturn("ChangedStateException", E_CHANGED_STATE); }
unsafe extern "C" fn raise_op_canceled() -> ! { raise_noreturn("OperationCanceledException", E_ABORT); }
unsafe extern "C" fn raise_invalid_cast() -> ! { raise_noreturn("InvalidCastException", E_NOINTERFACE); }
unsafe extern "C" fn raise_obj_disposed() -> ! { raise_noreturn("ObjectDisposedException", RO_E_CLOSED); }
unsafe extern "C" fn raise_access_denied() -> ! { raise_noreturn("AccessDeniedException", E_ACCESSDENIED); }
unsafe extern "C" fn raise_oom() -> ! { raise_noreturn("OutOfMemoryException", E_OUTOFMEMORY); }
unsafe extern "C" fn raise_com(hr: HRESULT) -> ! { raise_noreturn("COMException", hr); }
unsafe extern "C" fn raise_null_ref() -> ! { raise_noreturn("NullReferenceException", E_POINTER); }
unsafe extern "C" fn raise_wrong_thread() -> ! { raise_noreturn("WrongThreadException", RPC_E_WRONG_THREAD); }
unsafe extern "C" fn raise_out_of_bounds() -> ! { raise_noreturn("OutOfBoundsException", E_BOUNDS); }
unsafe extern "C" fn raise_disconnected() -> ! { raise_noreturn("DisconnectedException", RPC_E_DISCONNECTED); }
unsafe extern "C" fn raise_not_impl() -> ! { raise_noreturn("NotImplementedException", E_NOTIMPL); }
unsafe extern "C" fn raise_class_not_reg() -> ! { raise_noreturn("ClassNotRegisteredException", REGDB_E_CLASSNOTREG); }
unsafe extern "C" fn abi_fail_fast() -> ! { raise_noreturn("__abi_FailFast", E_FAIL); }

// ---------------------------------------------------------------------------------------
// Export table (fallback_exports — only used when system vccorlib*.dll is absent)
// ---------------------------------------------------------------------------------------

pub fn vccorlib_fallback_exports() -> Vec<(&'static str, usize)> {
    vec![
        ("?InitializeData@Details@Platform@@YAJH@Z", initialize_data as usize),
        ("?UninitializeData@Details@Platform@@YAXH@Z", uninitialize_data as usize),
        ("?GetCmdArguments@Details@Platform@@YAPEAPEA_WPEAH@Z", get_cmd_arguments as usize),
        ("?Allocate@Heap@Details@Platform@@SAPEAX_K@Z", heap_allocate as usize),
        ("?Free@Heap@Details@Platform@@SAXPEAX@Z", heap_free as usize),
        ("?AllocateException@Heap@Details@Platform@@SAPEAX_K@Z", heap_allocate_exception as usize),
        ("?FreeException@Heap@Details@Platform@@SAXPEAX@Z", heap_free_exception as usize),
        ("?EventSourceInitialize@Details@Platform@@YAXPEAPEAX@Z", event_source_initialize as usize),
        ("?EventSourceUninitialize@Details@Platform@@YAXPEAPEAX@Z", event_source_uninitialize as usize),
        (
            "?EventSourceAdd@Details@Platform@@YA?AVEventRegistrationToken@Foundation@Windows@@PEAPEAXPEAUEventLock@12@PE$AAVDelegate@2@@Z",
            event_source_add as usize,
        ),
        (
            "?EventSourceRemove@Details@Platform@@YAXPEAPEAXPEAUEventLock@12@VEventRegistrationToken@Foundation@Windows@@@Z",
            event_source_remove as usize,
        ),
        (
            "?EventSourceGetTargetArray@Details@Platform@@YAPEAXPEAXPEAUEventLock@12@@Z",
            event_source_get_target_array as usize,
        ),
        (
            "?EventSourceGetTargetArraySize@Details@Platform@@YAIPEAX@Z",
            event_source_get_target_array_size as usize,
        ),
        (
            "?EventSourceGetTargetArrayEvent@Details@Platform@@YAPEAXPEAXI@Z",
            event_source_get_target_array_event as usize,
        ),
        ("??0Object@Platform@@QE$AAA@XZ", object_ctor as usize),
        ("??0Delegate@Platform@@QE$AAA@XZ", delegate_ctor as usize),
        ("?Equals@Object@Platform@@QE$AAA_NPE$AAV12@@Z", object_equals as usize),
        ("?GetIidsFn@@YAJHPEAKPEBU__s_GUID@@PEAPEAVGuid@Platform@@@Z", get_iids_fn as usize),
        (
            "?GetWeakReference@Details@Platform@@YAPEAU__abi_IUnknown@@QE$ADVObject@2@@Z",
            get_weak_reference as usize,
        ),
        (
            "?ResolveWeakReference@Details@Platform@@YAPE$AAVObject@2@AEBU_GUID@@PEAPEAU__abi_IUnknown@@@Z",
            resolve_weak_reference as usize,
        ),
        ("?GetObjectContext@Details@Platform@@YAPEAUIUnknown@@XZ", get_object_context as usize),
        (
            "?ReleaseInContextImpl@Details@Platform@@YAJPEAUIUnknown@@0@Z",
            release_in_context_impl as usize,
        ),
        (
            "?GetProxyImpl@Details@Platform@@YAJPEAUIUnknown@@AEBU_GUID@@0PEAPEAU3@@Z",
            get_proxy_impl as usize,
        ),
        ("?GetIBoxVtable@Details@Platform@@YAPEAXPEAX@Z", get_ibox_vtable as usize),
        ("?GetIBoxArrayVtable@Details@Platform@@YAPEAXPEAX@Z", get_ibox_array_vtable as usize),
        (
            "?CreateValue@Details@Platform@@YAPE$AAVObject@2@PE$AAVType@2@PEBX@Z",
            create_value as usize,
        ),
        (
            "?__abi_make_type_id@@YAPE$AAVType@Platform@@AEBU__abi_type_descriptor@@@Z",
            abi_make_type_id as usize,
        ),
        (
            "?__abi_ObjectToString@__abi_details@@YAPE$AAVString@Platform@@PE$AAVObject@3@_N@Z",
            abi_object_to_string as usize,
        ),
        ("?ToString@uint64@default@@QEAAPE$AAVString@Platform@@XZ", uint64_to_string as usize),
        ("??0InvalidArgumentException@Platform@@QE$AAA@XZ", ctor_invalid_arg_exc as usize),
        ("??0NullReferenceException@Platform@@QE$AAA@XZ", ctor_null_ref_exc as usize),
        ("??0OutOfBoundsException@Platform@@QE$AAA@XZ", ctor_out_of_bounds_exc as usize),
        ("??0ChangedStateException@Platform@@QE$AAA@XZ", ctor_changed_state_exc as usize),
        ("??0OutOfMemoryException@Platform@@QE$AAA@XZ", ctor_oom_exc as usize),
        ("??0FailureException@Platform@@QE$AAA@XZ", ctor_failure_exc as usize),
        ("??0DisconnectedException@Platform@@QE$AAA@XZ", ctor_disconnected_exc as usize),
        ("?CreateException@Exception@Platform@@SAPE$AAV12@H@Z", create_exception as usize),
        ("?ReCreateException@Exception@Platform@@SAPE$AAV12@H@Z", recreate_exception as usize),
        (
            "?ReCreateFromException@Details@Platform@@YAJPE$AAVException@2@@Z",
            recreate_from_exception as usize,
        ),
        ("?get@Message@Exception@Platform@@QE$AAAPE$AAVString@3@XZ", exception_get_message as usize),
        ("?__abi_WinRTraiseInvalidArgumentException@@YAXXZ", raise_invalid_arg as usize),
        ("?__abi_WinRTraiseFailureException@@YAXXZ", raise_failure as usize),
        ("?__abi_WinRTraiseChangedStateException@@YAXXZ", raise_changed_state as usize),
        ("?__abi_WinRTraiseOperationCanceledException@@YAXXZ", raise_op_canceled as usize),
        ("?__abi_WinRTraiseInvalidCastException@@YAXXZ", raise_invalid_cast as usize),
        ("?__abi_WinRTraiseObjectDisposedException@@YAXXZ", raise_obj_disposed as usize),
        ("?__abi_WinRTraiseAccessDeniedException@@YAXXZ", raise_access_denied as usize),
        ("?__abi_WinRTraiseOutOfMemoryException@@YAXXZ", raise_oom as usize),
        ("?__abi_WinRTraiseCOMException@@YAXJ@Z", raise_com as usize),
        ("?__abi_WinRTraiseNullReferenceException@@YAXXZ", raise_null_ref as usize),
        ("?__abi_WinRTraiseWrongThreadException@@YAXXZ", raise_wrong_thread as usize),
        ("?__abi_WinRTraiseOutOfBoundsException@@YAXXZ", raise_out_of_bounds as usize),
        ("?__abi_WinRTraiseDisconnectedException@@YAXXZ", raise_disconnected as usize),
        ("?__abi_WinRTraiseNotImplementedException@@YAXXZ", raise_not_impl as usize),
        ("?__abi_WinRTraiseClassNotRegisteredException@@YAXXZ", raise_class_not_reg as usize),
        ("?__abi_FailFast@@YAXXZ", abi_fail_fast as usize),
    ]
}

// ---------------------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::era_winrt::hstring_to_string;

    #[repr(C)]
    struct MockComObj {
        vtbl: *const IUnknownVtbl,
        add_refs: AtomicU32,
        releases: AtomicU32,
    }

    unsafe extern "system" fn mock_qi(
        this: *mut c_void,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if ppv.is_null() || riid.is_null() {
            return E_POINTER;
        }
        if *riid == IID_IUNKNOWN || *riid == IID_IAGILE_OBJECT {
            mock_add_ref(this);
            *ppv = this;
            return S_OK;
        }
        *ppv = ptr::null_mut();
        E_NOINTERFACE
    }

    unsafe extern "system" fn mock_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const MockComObj)).add_refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn mock_release(this: *mut c_void) -> u32 {
        (*(this as *const MockComObj)).releases.fetch_add(1, Ordering::Relaxed) + 1
    }

    static MOCK_VTBL: IUnknownVtbl = IUnknownVtbl {
        qi: mock_qi,
        add_ref: mock_add_ref,
        release: mock_release,
    };

    fn make_mock() -> MockComObj {
        MockComObj {
            vtbl: &MOCK_VTBL,
            add_refs: AtomicU32::new(0),
            releases: AtomicU32::new(0),
        }
    }

    #[test]
    fn fallback_export_table_has_56_unique_nonzero_entries() {
        let exports = vccorlib_fallback_exports();
        assert_eq!(exports.len(), 56);
        let mut seen = HashSet::new();
        for (name, addr) in exports {
            assert_ne!(addr, 0, "null export address for {name}");
            assert!(seen.insert(name), "duplicate export {name}");
        }
    }

    #[test]
    fn cmdline_parser_handles_quotes_whitespace_and_empty() {
        let to_u16 = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        let from_z = |v: &[u16]| {
            assert_eq!(v.last().copied(), Some(0));
            String::from_utf16_lossy(&v[..v.len() - 1])
        };
        let parsed = parse_cmdline_utf16(&to_u16(r#"  "C:\Program Files\app.exe" -arg1 "two words"  "#));
        let strs: Vec<String> = parsed.iter().map(|v| from_z(v)).collect();
        assert_eq!(strs, vec![r"C:\Program Files\app.exe", "-arg1", "two words"]);

        let empty = parse_cmdline_utf16(&[]);
        assert_eq!(empty.len(), 1);
        assert_eq!(from_z(&empty[0]), "title.exe");

        unsafe {
            let mut argc = 0i32;
            let argv = get_cmd_arguments(&mut argc);
            assert!(!argv.is_null());
            assert!(argc >= 1);
            assert!(!(*argv).is_null());
            assert!((*argv.add(argc as usize)).is_null());
        }
    }

    #[test]
    fn heap_alloc_and_free_zero_initializes_and_aligns() {
        unsafe {
            let p = heap_allocate(64) as *mut u8;
            assert!(!p.is_null());
            assert_eq!(p as usize % 8, 0);
            for i in 0..64 {
                assert_eq!(*p.add(i), 0);
            }
            heap_free(p as *mut c_void);

            let ex = heap_allocate_exception(32) as *mut u8;
            assert!(!ex.is_null());
            assert_eq!(*ex, 0);
            heap_free_exception(ex as *mut c_void);
        }
    }

    #[test]
    fn event_source_lifecycle_and_cow_snapshot_safety() {
        unsafe {
            let mut targets: *mut c_void = ptr::dangling_mut();
            event_source_initialize(&mut targets);
            assert!(targets.is_null());

            let mut d1 = make_mock();
            let mut d2 = make_mock();
            let p1 = &mut d1 as *mut MockComObj as *mut c_void;
            let p2 = &mut d2 as *mut MockComObj as *mut c_void;

            let tok1 = event_source_add(&mut targets, ptr::null_mut(), p1);
            let tok2 = event_source_add(&mut targets, ptr::null_mut(), p2);
            assert_ne!(tok1, 0);
            assert_ne!(tok2, 0);
            assert_ne!(tok1, tok2);

            let snap = event_source_get_target_array(targets, ptr::null_mut());
            assert!(!snap.is_null());
            assert_eq!(event_source_get_target_array_size(snap), 2);
            assert_eq!(event_source_get_target_array_event(snap, 0), p1);
            assert_eq!(event_source_get_target_array_event(snap, 1), p2);
            assert!(event_source_get_target_array_event(snap, 2).is_null());

            // Remove tok1 while snap is still held; snap must keep both delegates alive.
            event_source_remove(&mut targets, ptr::null_mut(), tok1);
            assert_eq!(event_source_get_target_array_size(snap), 2);
            assert_eq!(event_source_get_target_array_size(targets), 1);
            assert_eq!(event_source_get_target_array_event(targets, 0), p2);

            com_release(snap);
            // After releasing snap, d1 must have balanced AddRef/Release.
            assert_eq!(d1.add_refs.load(Ordering::Acquire), d1.releases.load(Ordering::Acquire));

            event_source_uninitialize(&mut targets);
            assert!(targets.is_null());
            assert_eq!(d2.add_refs.load(Ordering::Acquire), d2.releases.load(Ordering::Acquire));
        }
    }

    #[test]
    fn get_iids_context_proxy_and_weak_ref_work() {
        unsafe {
            let src = [IID_IUNKNOWN, IID_IINSPECTABLE];
            let mut count = 0u32;
            let mut out: *mut Guid = ptr::null_mut();
            assert_eq!(get_iids_fn(2, &mut count, src.as_ptr(), &mut out), S_OK);
            assert_eq!(count, 2);
            assert!(!out.is_null());
            assert!(std::slice::from_raw_parts(out, 2) == &src);
            CoTaskMemFree(out as *const c_void);

            let ctx = get_object_context();
            assert!(!ctx.is_null());
            let mut obj = make_mock();
            let p = &mut obj as *mut MockComObj as *mut c_void;
            let mut proxy: *mut c_void = ptr::null_mut();
            assert_eq!(get_proxy_impl(p, &IID_IUNKNOWN, ptr::null_mut(), &mut proxy), S_OK);
            assert_eq!(proxy, p);
            assert_eq!(release_in_context_impl(proxy, ctx), S_OK);

            let mut wr = get_weak_reference(p);
            assert!(!wr.is_null());
            let resolved = resolve_weak_reference(&IID_IUNKNOWN, &mut wr);
            assert_eq!(resolved, p);
            com_release(resolved);
            com_release(wr);
            assert_eq!(obj.add_refs.load(Ordering::Acquire), obj.releases.load(Ordering::Acquire));
        }
    }

    #[test]
    fn exceptions_boxing_type_id_and_uint64_tostring() {
        unsafe {
            let exc = create_exception(E_BOUNDS);
            assert!(!exc.is_null());
            assert_eq!(recreate_from_exception(exc), E_BOUNDS);
            let msg = exception_get_message(exc);
            assert!(!msg.is_null());
            assert_eq!(hstring_to_string(msg), "0x8000000b");
            delete_hstring(msg);
            assert_eq!(com_release(exc), 0);
            assert!(!exception_table().lock().unwrap().contains_key(&(exc as usize)));

            let mut storage = [0usize; 2];
            let p = ctor_invalid_arg_exc(storage.as_mut_ptr() as *mut c_void);
            assert_eq!(p, storage.as_mut_ptr() as *mut c_void);
            assert_eq!(recreate_from_exception(p), E_INVALIDARG);
            assert_eq!(com_release(p), 0);
            assert!(!exception_table().lock().unwrap().contains_key(&(p as usize)));

            let val = 12345u64;
            let s = uint64_to_string(&val);
            assert_eq!(hstring_to_string(s), "12345");
            delete_hstring(s);

            let boxed = create_value(ptr::null_mut(), &val as *const u64 as *const c_void);
            assert!(!boxed.is_null());
            assert_eq!(com_release(boxed), 0);

            let ty = abi_make_type_id(ptr::null());
            assert!(!ty.is_null());
            assert_eq!(com_release(ty), 0);
        }
    }

    #[test]
    fn zero_ref_event_array_is_not_resurrected_and_exception_vtbl_slots_work() {
        unsafe {
            let arr = Box::into_raw(Box::new(EventTargetArray {
                vtbl: &EVENT_TARGET_ARRAY_VTBL,
                refs: AtomicU32::new(0),
                entries: Vec::new(),
            }));
            event_state().lock().unwrap().live_arrays.insert(arr as usize);
            assert!(event_source_get_target_array(arr as *mut c_void, ptr::null_mut()).is_null());
            event_state().lock().unwrap().live_arrays.remove(&(arr as usize));
            drop(Box::from_raw(arr));

            let exc = create_exception(E_OUTOFMEMORY);
            let vtbl = *(exc as *const *const ExceptionVtbl);
            let mut hr = 0;
            assert_eq!(((*vtbl).get_hresult)(exc, &mut hr), S_OK);
            assert_eq!(hr, E_OUTOFMEMORY);
            let mut msg: HString = ptr::null_mut();
            assert_eq!(((*vtbl).get_message)(exc, &mut msg), S_OK);
            assert_eq!(hstring_to_string(msg), "0x8007000e");
            delete_hstring(msg);
            assert_eq!(com_release(exc), 0);
        }
    }
}
