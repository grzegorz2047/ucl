//! Offline Xbox One ERA WinRT services (`Windows.Xbox.*`).
//!
//! Provides completed `IAsyncAction` / `IAsyncOperation<T>`, offline `Windows.Xbox.System.User`,
//! `CoreApplicationContext`, `ApplicationClipCapture`, `ConnectedStorageSpace`,
//! `GameTransportControls`, `DownloadableContentPackageManager`, `Input`, and `Speech` stubs
//! so Xbox One ERA titles boot cleanly offline without throwing `REGDB_E_CLASSNOTREG`.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::hle::era_winrt::{
    delete_hstring, hstring_to_string, make_hstring, Guid, HString, IID_IACTIVATION_FACTORY,
    IID_IAGILE_OBJECT, IID_IINSPECTABLE, IID_IUNKNOWN,
};
use crate::util::{HRESULT, S_OK};

const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_BOUNDS: HRESULT = 0x8000_000B_u32 as i32;
const E_CONNECTED_STORAGE_PROVIDED_BUFFER_TOO_SMALL: HRESULT = 0x8083_0007_u32 as i32;
const E_CONNECTED_STORAGE_BLOB_NOT_FOUND: HRESULT = 0x8083_0008_u32 as i32;

const IID_IASYNC_INFO: Guid = Guid::new(0x00000036, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
const IID_IASYNC_ACTION: Guid = Guid::new(0x5A648006, 0x843A, 0x4DA9, [0x86, 0x5B, 0x9D, 0x26, 0xE5, 0xDF, 0xAD, 0x7B]);
const IID_IAPP_CLIP_CAPTURE_STATICS: Guid = Guid::new(0x82845B56, 0x3150, 0x4058, [0x94, 0x7A, 0xB5, 0x67, 0x53, 0x7D, 0xE0, 0xC2]);
const IID_IAPP_CLIP_CAPTURE_STATICS2: Guid = Guid::new(0x2AC83090, 0x107A, 0x4CD7, [0x83, 0x76, 0x51, 0x88, 0xD3, 0xFC, 0xFA, 0x4E]);
const IID_ICORE_APP_CONTEXT: Guid = Guid::new(0xD8D4C59F, 0xB9AC, 0x4D41, [0x84, 0x2D, 0xA0, 0x1C, 0x59, 0xB6, 0x17, 0xE7]);
const IID_IUSER_STATICS: Guid = Guid::new(0xB4F23A93, 0x7FC6, 0x4A50, [0xB1, 0x53, 0x95, 0x00, 0x16, 0x38, 0x9E, 0x50]);
const IID_IUSER: Guid = Guid::new(0xA2C2223E, 0x2F00, 0x44E2, [0x89, 0x7E, 0x01, 0x5B, 0xCE, 0xB8, 0x77, 0x17]);
const IID_IUSER_DISPLAY_INFO: Guid = Guid::new(0xB86DC0DC, 0xCAEF, 0x4A9B, [0x91, 0xC0, 0x2D, 0x1B, 0x67, 0xFC, 0xCD, 0xF1]);
const IID_ICONNECTED_STORAGE_STATICS: Guid = Guid::new(0x07020414, 0xB3E9, 0x47C8, [0xA3, 0x6F, 0xF2, 0x4E, 0x2D, 0xC6, 0x55, 0x73]);
const IID_ICONNECTED_STORAGE_STATICS2: Guid = Guid::new(0xDF3FE390, 0x13FA, 0x4814, [0x91, 0xC1, 0xFB, 0x92, 0xF9, 0x0F, 0x64, 0x1D]);
const IID_ICONNECTED_STORAGE_SPACE: Guid = Guid::new(0xB48EEA29, 0x8323, 0x41BC, [0xBB, 0xAD, 0x2C, 0x26, 0xE2, 0x7B, 0xDA, 0x22]);
const IID_ICONNECTED_STORAGE_CONTAINER: Guid = Guid::new(0x885C65FE, 0xE884, 0x4CFF, [0xBA, 0x58, 0xFB, 0x82, 0xCC, 0x32, 0xB5, 0x52]);
const IID_ICONTROLLER_STATICS: Guid = Guid::new(0x7400624F, 0x144B, 0x47FC, [0x9F, 0x3B, 0x1D, 0xCA, 0xFB, 0x48, 0x28, 0x73]);
const IID_ICONTROLLER: Guid = Guid::new(0x9776FF56, 0x9BFD, 0x4581, [0xAD, 0x45, 0xB6, 0x45, 0xBB, 0xA5, 0x26, 0xD6]);
const IID_IGAMEPAD_STATICS: Guid = Guid::new(0x8C4C1BCD, 0xFDAB, 0x4BF8, [0xBD, 0xE9, 0xAB, 0xB2, 0xB1, 0xD6, 0xFD, 0xD3]);
const IID_IGAMEPAD: Guid = Guid::new(0x082E402C, 0x07DF, 0x45E1, [0xA5, 0xAB, 0xA3, 0x12, 0x7A, 0xF1, 0x97, 0xB5]);
const IID_IINPUT_MANAGER_STATICS: Guid = Guid::new(0xCD686B5A, 0x4147, 0x47A1, [0x83, 0xA3, 0x69, 0x3B, 0xDC, 0x24, 0x63, 0xD4]);
const IID_INOMARSHAL: Guid = Guid::new(0xECC8691B, 0xC1DB, 0x4DC0, [0x85, 0x5E, 0x65, 0xF6, 0xC5, 0x51, 0xAF, 0x49]);
const IID_IEQUATABLE: Guid = Guid::new(0xDE0CBAEC, 0xE077, 0x4E92, [0x84, 0xBE, 0xC6, 0xD4, 0x8D, 0xCA, 0x30, 0x06]);
const IID_IPRINTABLE: Guid = Guid::new(0xDE0CBAEB, 0x8065, 0x4A45, [0x96, 0xB1, 0xC9, 0xD4, 0x43, 0xF9, 0xBA, 0xB3]);
const IID_IPROPERTY_VALUE: Guid = Guid::new(0x4BD682DD, 0x7554, 0x40E9, [0x9A, 0x9B, 0x82, 0x65, 0x4E, 0xDE, 0x7E, 0x62]);
const IID_ISTRINGABLE: Guid = Guid::new(0x96369F54, 0x8EB6, 0x48F0, [0xAB, 0xCE, 0xC1, 0xB2, 0x11, 0xE6, 0x27, 0xC3]);
pub(super) const IID_IWEAK_REFERENCE_SOURCE: Guid = Guid::new(0x00000038, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
const IID_IWEAK_REFERENCE: Guid = Guid::new(0x00000037, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);

const IID_IMARSHAL: Guid = Guid::new(0x00000003, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
const IID_IMARSHAL2: Guid = Guid::new(0x000001CF, 0x0000, 0x0000, [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46]);
const IID_ICONNECTED_STORAGE_SPACE2: Guid = Guid::new(0xBC5B91A7, 0x2AFC, 0x46FD, [0x81, 0xD4, 0x74, 0xB8, 0x18, 0x8D, 0x74, 0x8A]);
const IID_ICONNECTED_STORAGE_CONTAINER2: Guid = Guid::new(0xAF964B72, 0xEC65, 0x46DE, [0x93, 0x5C, 0x84, 0x5A, 0xD0, 0x19, 0x4F, 0x0D]);
const IID_ICONTAINER_INFO_QUERY_RESULT2: Guid = Guid::new(0xF8A8CDFE, 0x1D10, 0x42A5, [0xB0, 0x1E, 0x41, 0x71, 0x8E, 0x18, 0x3C, 0xA9]);
const IID_IITERABLE_MAP_STRING_BUFFER: Guid = Guid::new(0x3C9FFA92, 0x5123, 0x5AC4, [0xB1, 0x11, 0x03, 0xC2, 0x15, 0xF0, 0xC5, 0x1C]);
const IID_IITERABLE_HSTRING: Guid = Guid::new(0xE2FCC7C1, 0x3BFC, 0x5A0B, [0xB2, 0xB0, 0x72, 0xE7, 0x69, 0xD1, 0xCB, 0x7E]);
const IID_IITERABLE_CONTAINER_INFO: Guid = Guid::new(0xCD84DCCA, 0xB42A, 0x5D4F, [0xBF, 0xDC, 0x32, 0x4F, 0x2E, 0xC1, 0x42, 0xBB]);
const IID_IITERABLE_CONTAINER_INFO_U8: Guid = Guid::new(0xF0E21FA2, 0xF44A, 0x54D2, [0xBE, 0xE2, 0x0E, 0x84, 0xF1, 0x01, 0xC8, 0xE3]);
const IID_IITERABLE_CONTAINER_INFO2: Guid = Guid::new(0x53F0BB98, 0x9AEF, 0x5D69, [0x9C, 0xF4, 0xBA, 0x72, 0x2A, 0xF7, 0x80, 0xDE]);
const IID_IITERABLE_CONTAINER_INFO2_U4: Guid = Guid::new(0x95BE37E4, 0xBEC4, 0x540C, [0x88, 0x9D, 0x1E, 0xFE, 0x9A, 0xFD, 0x62, 0x9B]);
const IID_IITERABLE_BLOB_INFO: Guid = Guid::new(0x14CC6C4B, 0x2594, 0x55A4, [0xB0, 0xAE, 0x78, 0x1D, 0x25, 0x3A, 0xF0, 0x9F]);
const IID_IITERABLE_BLOB_INFO_U8: Guid = Guid::new(0x3C3EAB61, 0x54BD, 0x519E, [0xA3, 0x14, 0x57, 0x4F, 0x30, 0x0C, 0xAF, 0x34]);
const IID_IITERABLE_USER: Guid = Guid::new(0x1E1813FD, 0xF62E, 0x5198, [0xB2, 0x07, 0x9A, 0xA8, 0x77, 0x14, 0x7C, 0x08]);
const IID_IITERABLE_IUSER: Guid = Guid::new(0x2298A13C, 0x5E9B, 0x5CF2, [0xA4, 0xD6, 0xC9, 0x6A, 0x2C, 0xBA, 0x32, 0x89]);
const IID_IITERABLE_IGAMEPAD: Guid = Guid::new(0x757AA947, 0xAAEC, 0x535F, [0x84, 0x1A, 0x9B, 0x1B, 0x10, 0x35, 0x83, 0x56]);
const IID_IITERABLE_ICONTROLLER: Guid = Guid::new(0xCCE13A9A, 0xD2D6, 0x54C7, [0xB6, 0x5E, 0x6E, 0x07, 0xD7, 0xD8, 0x1D, 0xAA]);
const IID_IBUFFER: Guid = Guid::new(0x905A0FE0, 0xBC53, 0x11DF, [0x8C, 0x49, 0x00, 0x1E, 0x4F, 0xC6, 0x86, 0xDA]);
const IID_IBUFFER_BYTE_ACCESS: Guid = Guid::new(0x905A0FEF, 0xBC53, 0x11DF, [0x8C, 0x49, 0x00, 0x1E, 0x4F, 0xC6, 0x86, 0xDA]);
const IID_ISYSTEM_UI_STATICS: Guid = Guid::new(0x1A0DD80E, 0x3F9D, 0x4CFA, [0x8E, 0x50, 0x0E, 0x2E, 0xBD, 0x1A, 0xA7, 0x2F]);

#[link(name = "ole32")]
extern "system" {
    fn CoCreateFreeThreadedMarshaler(punk_outer: *mut c_void, ppunk_marshal: *mut *mut c_void) -> HRESULT;
}

/// Lazily creates and caches a COM Free-Threaded Marshaler aggregated on `outer` so PPL
/// cross-apartment marshaling (`CoMarshalInterThreadInterfaceInStream`) succeeds for custom
/// Xbox One ERA WinRT interfaces not registered in the Windows registry.
unsafe fn ftm_qi(
    outer: *mut c_void,
    slot: &std::sync::atomic::AtomicUsize,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    let mut ftm = slot.load(Ordering::Acquire) as *mut c_void;
    if ftm.is_null() {
        let mut created: *mut c_void = ptr::null_mut();
        if CoCreateFreeThreadedMarshaler(outer, &mut created) < 0 || created.is_null() {
            *ppv = ptr::null_mut();
            return E_NOINTERFACE;
        }
        match slot.compare_exchange(0, created as usize, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => ftm = created,
            Err(existing) => {
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*(*(created as *const *const usize)).add(2));
                rel(created);
                ftm = existing as *mut c_void;
            }
        }
    }
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*(*(ftm as *const *const usize)).add(0));
    qi(ftm, riid, ppv)
}

unsafe fn ftm_drop(slot: &std::sync::atomic::AtomicUsize) {
    let ftm = slot.swap(0, Ordering::AcqRel) as *mut c_void;
    if !ftm.is_null() {
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*(*(ftm as *const *const usize)).add(2));
        rel(ftm);
    }
}

// ---------------------------------------------------------------------------------------
// Completed IAsyncAction / IAsyncOperation<*mut c_void> (also implements IAsyncInfo)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct AsyncActionVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    put_completed: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    get_completed: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_results: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct AsyncInfoVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_status: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_error_code: unsafe extern "system" fn(*mut c_void, *mut HRESULT) -> HRESULT,
    cancel: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    close: unsafe extern "system" fn(*mut c_void) -> HRESULT,
}

enum AsyncResultKind {
    Action,
    Ptr(*mut c_void),
    U32(u32),
    I64(i64),
    Str(String),
}

#[repr(C)]
struct AsyncObj {
    vtbl_op: *const AsyncActionVtbl,
    vtbl_info: *const AsyncInfoVtbl,
    refs: AtomicU32,
    error_code: HRESULT,
    result: AsyncResultKind,
    ftm: AtomicUsize,
}

static ASYNC_ACTION_VTBL: AsyncActionVtbl = AsyncActionVtbl {
    qi: async_qi,
    add_ref: async_add_ref,
    release: async_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: async_class_name,
    get_trust_level: stub_get_trust,
    put_completed: async_put_completed,
    get_completed: async_get_completed,
    get_results: async_get_results,
};

static ASYNC_INFO_VTBL: AsyncInfoVtbl = AsyncInfoVtbl {
    qi: async_info_qi,
    add_ref: async_info_add_ref,
    release: async_info_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: async_class_name,
    get_trust_level: stub_get_trust,
    get_id: async_get_id,
    get_status: async_get_status,
    get_error_code: async_get_error,
    cancel: async_noop,
    close: async_noop,
};

fn new_async_obj(result: AsyncResultKind, error_code: HRESULT) -> *mut c_void {
    Box::into_raw(Box::new(AsyncObj {
        vtbl_op: &ASYNC_ACTION_VTBL,
        vtbl_info: &ASYNC_INFO_VTBL,
        refs: AtomicU32::new(1),
        error_code,
        result,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}

pub fn new_completed_async_action() -> *mut c_void {
    new_async_obj(AsyncResultKind::Action, S_OK)
}

pub fn new_completed_async_op_ptr(result: *mut c_void) -> *mut c_void {
    new_async_obj(AsyncResultKind::Ptr(result), S_OK)
}

pub fn new_completed_async_op_u32(val: u32) -> *mut c_void {
    new_async_obj(AsyncResultKind::U32(val), S_OK)
}

pub fn new_completed_async_op_i64(val: i64) -> *mut c_void {
    new_async_obj(AsyncResultKind::I64(val), S_OK)
}

pub fn new_completed_async_op_hstring(val: String) -> *mut c_void {
    new_async_obj(AsyncResultKind::Str(val), S_OK)
}

pub fn new_failed_async_action(hr: HRESULT) -> *mut c_void {
    new_async_obj(AsyncResultKind::Action, hr)
}

pub fn new_failed_async_op(hr: HRESULT) -> *mut c_void {
    new_async_obj(AsyncResultKind::Ptr(ptr::null_mut()), hr)
}

unsafe fn async_from_info(this: *mut c_void) -> *mut AsyncObj {
    (this as *mut u8).sub(std::mem::offset_of!(AsyncObj, vtbl_info)) as *mut AsyncObj
}

unsafe extern "system" fn async_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut AsyncObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    if g == IID_IASYNC_INFO {
        async_add_ref(this);
        *ppv = &mut (*obj).vtbl_info as *mut *const AsyncInfoVtbl as *mut c_void;
        return S_OK;
    }
    if g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IASYNC_ACTION || g == IID_IAGILE_OBJECT {
        async_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    // Parameterized IAsyncOperation<T> interfaces have distinct GUIDs per T — accept them!
    if !matches!((*obj).result, AsyncResultKind::Action) {
        async_add_ref(this);
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn async_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut AsyncObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn async_release(this: *mut c_void) -> u32 {
    let obj = this as *mut AsyncObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        ftm_drop(&(*obj).ftm);
        if let AsyncResultKind::Ptr(p) = (*obj).result {
            if !p.is_null() {
                let vtbl = *(p as *const *const usize);
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*vtbl.add(2));
                rel(p);
            }
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn async_info_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    async_qi(async_from_info(this) as *mut c_void, riid, ppv)
}
unsafe extern "system" fn async_info_add_ref(this: *mut c_void) -> u32 {
    async_add_ref(async_from_info(this) as *mut c_void)
}
unsafe extern "system" fn async_info_release(this: *mut c_void) -> u32 {
    async_release(async_from_info(this) as *mut c_void)
}
unsafe extern "system" fn async_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Foundation.IAsyncAction"); }
    S_OK
}
unsafe extern "system" fn async_put_completed(this: *mut c_void, handler: *mut c_void) -> HRESULT {
    async_add_ref(this);
    let status = if (*(this as *const AsyncObj)).error_code < 0 { 3 } else { 1 };
    if !handler.is_null() {
        let vtbl = *(handler as *const *const usize);
        let invoke: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) -> HRESULT =
            std::mem::transmute(*vtbl.add(3));
        // Status: 1 = AsyncStatus::Completed, 3 = AsyncStatus::Error
        let _ = invoke(handler, this, status);
    }
    async_release(this);
    S_OK
}
unsafe extern "system" fn async_get_completed(_this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
    S_OK
}
unsafe extern "system" fn async_get_results(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(this as *mut AsyncObj);
    if obj.error_code < 0 {
        if !out.is_null() {
            match obj.result {
                AsyncResultKind::Action => {}
                AsyncResultKind::U32(_) => *(out as *mut u32) = 0,
                AsyncResultKind::I64(_) => *(out as *mut i64) = 0,
                AsyncResultKind::Ptr(_) | AsyncResultKind::Str(_) => *out = ptr::null_mut(),
            }
        }
        return obj.error_code;
    }
    if !out.is_null() {
        match &obj.result {
            AsyncResultKind::Action => {}
            AsyncResultKind::U32(val) => {
                *(out as *mut u32) = *val;
            }
            AsyncResultKind::I64(val) => {
                *(out as *mut i64) = *val;
            }
            AsyncResultKind::Str(s) => {
                *(out as *mut HString) = make_hstring(s);
            }
            AsyncResultKind::Ptr(p) => {
                let p = *p;
                if !p.is_null() {
                    let vtbl = *(p as *const *const usize);
                    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*vtbl.add(1));
                    add_ref(p);
                }
                *out = p;
            }
        }
    }
    S_OK
}
unsafe extern "system" fn async_get_id(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn async_get_status(this: *mut c_void, out: *mut i32) -> HRESULT {
    let obj = &*(async_from_info(this));
    if !out.is_null() {
        *out = if obj.error_code < 0 { 3 } else { 1 }; // Error (3) or Completed (1)
    }
    S_OK
}
unsafe extern "system" fn async_get_error(this: *mut c_void, out: *mut HRESULT) -> HRESULT {
    let obj = &*(async_from_info(this));
    if !out.is_null() { *out = obj.error_code; }
    S_OK
}
unsafe extern "system" fn async_noop(_: *mut c_void) -> HRESULT { S_OK }

// ---------------------------------------------------------------------------------------
// Generic IVectorView<T> (0 or 1 COM pointer elements)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct VectorViewVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_at: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT,
    get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    index_of: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut u32, *mut u8) -> HRESULT,
    get_many: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void, *mut u32) -> HRESULT,
}

#[repr(C)]
struct VectorIterableVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    first: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct VectorIteratorVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_current: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_has_current: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    move_next: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_many: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut u32) -> HRESULT,
}

#[repr(C)]
struct VectorIteratorObj {
    vtbl: *const VectorIteratorVtbl,
    refs: AtomicU32,
    items: Vec<usize>,
    idx: AtomicUsize,
    ftm: std::sync::atomic::AtomicUsize,
}

#[repr(C)]
struct VectorViewObj {
    vtbl: *const VectorViewVtbl,
    vtbl_iter: *const VectorIterableVtbl,
    refs: AtomicU32,
    items: Vec<usize>,
    ftm: std::sync::atomic::AtomicUsize,
}

static VECTOR_VIEW_VTBL: VectorViewVtbl = VectorViewVtbl {
    qi: vv_qi,
    add_ref: vv_add_ref,
    release: vv_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: vv_class_name,
    get_trust_level: stub_get_trust,
    get_at: vv_get_at,
    get_size: vv_get_size,
    index_of: vv_index_of,
    get_many: vv_get_many,
};

static VECTOR_ITERABLE_VTBL: VectorIterableVtbl = VectorIterableVtbl {
    qi: vv_iter_qi,
    add_ref: vv_iter_add_ref,
    release: vv_iter_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: vv_class_name,
    get_trust_level: stub_get_trust,
    first: vv_first,
};

static VECTOR_ITERATOR_VTBL: VectorIteratorVtbl = VectorIteratorVtbl {
    qi: viter_qi,
    add_ref: viter_add_ref,
    release: viter_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: vv_class_name,
    get_trust_level: stub_get_trust,
    get_current: viter_current,
    get_has_current: viter_has_current,
    move_next: viter_move_next,
    get_many: viter_get_many,
};

pub fn new_empty_vector_view() -> *mut c_void {
    new_vector_view(vec![])
}

fn new_vector_view(items: Vec<*mut c_void>) -> *mut c_void {
    Box::into_raw(Box::new(VectorViewObj {
        vtbl: &VECTOR_VIEW_VTBL,
        vtbl_iter: &VECTOR_ITERABLE_VTBL,
        refs: AtomicU32::new(1),
        items: items.into_iter().map(|p| p as usize).collect(),
        ftm: std::sync::atomic::AtomicUsize::new(0),
    })) as *mut c_void
}

unsafe fn vv_from_iter(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(VectorViewObj, vtbl_iter)) as *mut c_void
}

unsafe fn new_vector_iterator(items: &[usize]) -> *mut c_void {
    for &p in items {
        let ptr_val = p as *mut c_void;
        if !ptr_val.is_null() {
            let vtbl = *(ptr_val as *const *const usize);
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(1));
            add_ref(ptr_val);
        }
    }
    Box::into_raw(Box::new(VectorIteratorObj {
        vtbl: &VECTOR_ITERATOR_VTBL,
        refs: AtomicU32::new(1),
        items: items.to_vec(),
        idx: AtomicUsize::new(0),
        ftm: std::sync::atomic::AtomicUsize::new(0),
    })) as *mut c_void
}

unsafe extern "system" fn viter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const VectorIteratorObj)).ftm, riid, ppv);
    }
    viter_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn viter_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut VectorIteratorObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn viter_release(this: *mut c_void) -> u32 {
    let obj = this as *mut VectorIteratorObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        for &p in &(*obj).items {
            com_release(p as *mut c_void);
        }
        ftm_drop(&(*obj).ftm);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn viter_current(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const VectorIteratorObj);
    let i = obj.idx.load(Ordering::Relaxed);
    let Some(&p) = obj.items.get(i) else {
        *out = ptr::null_mut();
        return E_BOUNDS;
    };
    let ptr_val = p as *mut c_void;
    if !ptr_val.is_null() {
        let vtbl = *(ptr_val as *const *const usize);
        let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(1));
        add_ref(ptr_val);
    }
    *out = ptr_val;
    S_OK
}
unsafe extern "system" fn viter_has_current(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const VectorIteratorObj);
    if !out.is_null() {
        *out = (obj.idx.load(Ordering::Relaxed) < obj.items.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn viter_move_next(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const VectorIteratorObj);
    let cur = obj.idx.load(Ordering::Relaxed);
    let next = (cur + 1).min(obj.items.len());
    obj.idx.store(next, Ordering::Relaxed);
    if !out.is_null() {
        *out = (next < obj.items.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn viter_get_many(
    this: *mut c_void,
    cap: u32,
    out: *mut *mut c_void,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const VectorIteratorObj);
    let mut cur = obj.idx.load(Ordering::Relaxed);
    let mut n = 0u32;
    if !out.is_null() {
        while n < cap && cur < obj.items.len() {
            let ptr_val = obj.items[cur] as *mut c_void;
            if !ptr_val.is_null() {
                let vtbl = *(ptr_val as *const *const usize);
                let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*vtbl.add(1));
                add_ref(ptr_val);
            }
            *out.add(n as usize) = ptr_val;
            cur += 1;
            n += 1;
        }
        obj.idx.store(cur, Ordering::Relaxed);
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}

unsafe extern "system" fn vv_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut VectorViewObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    vv_add_ref(this);
    if g == IID_IITERABLE_USER
        || g == IID_IITERABLE_IUSER
        || g == IID_IITERABLE_IGAMEPAD
        || g == IID_IITERABLE_ICONTROLLER
    {
        *ppv = &mut (*obj).vtbl_iter as *mut *const VectorIterableVtbl as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn vv_iter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    vv_qi(vv_from_iter(this), riid, ppv)
}
unsafe extern "system" fn vv_iter_add_ref(this: *mut c_void) -> u32 {
    vv_add_ref(vv_from_iter(this))
}
unsafe extern "system" fn vv_iter_release(this: *mut c_void) -> u32 {
    vv_release(vv_from_iter(this))
}
unsafe extern "system" fn vv_first(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(vv_from_iter(this) as *const VectorViewObj);
    *out = new_vector_iterator(&obj.items);
    S_OK
}
unsafe extern "system" fn vv_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut VectorViewObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn vv_release(this: *mut c_void) -> u32 {
    let obj = this as *mut VectorViewObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        ftm_drop(&(*obj).ftm);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn vv_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Foundation.Collections.IVectorView"); }
    S_OK
}
unsafe extern "system" fn vv_get_at(this: *mut c_void, idx: u32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *mut VectorViewObj);
    let Some(&p) = obj.items.get(idx as usize) else {
        *out = ptr::null_mut();
        return E_BOUNDS;
    };
    let ptr_val = p as *mut c_void;
    if !ptr_val.is_null() {
        let vtbl = *(ptr_val as *const *const usize);
        let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(1));
        add_ref(ptr_val);
    }
    *out = ptr_val;
    S_OK
}
unsafe extern "system" fn vv_get_size(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *mut VectorViewObj)).items.len() as u32; }
    S_OK
}
unsafe extern "system" fn vv_index_of(this: *mut c_void, item: *mut c_void, idx: *mut u32, found: *mut u8) -> HRESULT {
    let obj = &*(this as *mut VectorViewObj);
    if let Some(pos) = obj.items.iter().position(|&p| p == item as usize) {
        if !idx.is_null() { *idx = pos as u32; }
        if !found.is_null() { *found = 1; }
    } else {
        if !idx.is_null() { *idx = 0; }
        if !found.is_null() { *found = 0; }
    }
    S_OK
}
unsafe extern "system" fn vv_get_many(
    this: *mut c_void,
    start: u32,
    cap: u32,
    out: *mut *mut c_void,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *mut VectorViewObj);
    let mut n = 0u32;
    if !out.is_null() {
        for i in 0..cap {
            if let Some(&p) = obj.items.get((start + i) as usize) {
                let ptr_val = p as *mut c_void;
                if !ptr_val.is_null() {
                    let vtbl = *(ptr_val as *const *const usize);
                    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*vtbl.add(1));
                    add_ref(ptr_val);
                }
                *out.add(i as usize) = ptr_val;
                n += 1;
            } else {
                break;
            }
        }
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}

// ---------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------

// C++/CX probes optional interfaces before invoking their methods. Returning IUser
// for IEquatable, for example, calls get_Id with an object instead of a u32 output.
fn is_unimplemented_probe_iid(g: Guid) -> bool {
    g == IID_INOMARSHAL || g == IID_IEQUATABLE || g == IID_IPRINTABLE
        || g == IID_IPROPERTY_VALUE || g == IID_ISTRINGABLE
        || g == IID_IWEAK_REFERENCE || g == IID_IWEAK_REFERENCE_SOURCE
}

// Only process-lifetime objects use this QI. Their weak references can safely
// resolve through the original object after the source interface is released.
pub(super) unsafe extern "system" fn static_object_qi(
    this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IWEAK_REFERENCE_SOURCE {
        *ppv = new_static_weak(this, true);
    } else if is_unimplemented_probe_iid(g) || g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    } else {
        *ppv = this;
    }
    S_OK
}

#[repr(C)]
struct StaticWeak {
    vtbl: &'static [usize; 4],
    refs: AtomicU32,
    target: *mut c_void,
}

fn new_static_weak(target: *mut c_void, source: bool) -> *mut c_void {
    static SOURCE: OnceLock<[usize; 4]> = OnceLock::new();
    static WEAK: OnceLock<[usize; 4]> = OnceLock::new();
    let vtbl = if source {
        SOURCE.get_or_init(|| [weak_source_qi as usize, weak_add_ref as usize, weak_release as usize, weak_get as usize])
    } else {
        WEAK.get_or_init(|| [weak_qi as usize, weak_add_ref as usize, weak_release as usize, weak_resolve as usize])
    };
    Box::into_raw(Box::new(StaticWeak { vtbl, refs: AtomicU32::new(1), target })).cast()
}

unsafe extern "system" fn weak_add_ref(this: *mut c_void) -> u32 {
    (*this.cast::<StaticWeak>()).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn weak_release(this: *mut c_void) -> u32 {
    let obj = this.cast::<StaticWeak>();
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { drop(Box::from_raw(obj)); }
    prev - 1
}
unsafe extern "system" fn weak_source_qi(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    if *iid != IID_IWEAK_REFERENCE_SOURCE { return weak_resolve(this, iid, out); }
    weak_add_ref(this);
    *out = this;
    S_OK
}
unsafe extern "system" fn weak_get(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = new_static_weak((*this.cast::<StaticWeak>()).target, false);
    S_OK
}
unsafe extern "system" fn weak_qi(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    if *iid != IID_IUNKNOWN && *iid != IID_IWEAK_REFERENCE && *iid != IID_IAGILE_OBJECT {
        *out = ptr::null_mut();
        return E_NOINTERFACE;
    }
    weak_add_ref(this);
    *out = this;
    S_OK
}
unsafe extern "system" fn weak_resolve(this: *mut c_void, iid: *const Guid, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let target = (*this.cast::<StaticWeak>()).target;
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(**target.cast::<*const usize>());
    qi(target, iid, out)
}

unsafe extern "system" fn static_add_ref(_: *mut c_void) -> u32 { 2 }
unsafe extern "system" fn static_release(_: *mut c_void) -> u32 { 1 }
unsafe extern "system" fn stub_get_iids(_: *mut c_void, c: *mut u32, p: *mut *mut Guid) -> HRESULT {
    if !c.is_null() { *c = 0; }
    if !p.is_null() { *p = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn stub_get_trust(_: *mut c_void, t: *mut i32) -> HRESULT {
    if !t.is_null() { *t = 0; }
    S_OK
}
unsafe extern "system" fn stub_add_event(_: *mut c_void, _: *mut c_void, tok: *mut i64) -> HRESULT {
    if !tok.is_null() { *tok = 1; }
    S_OK
}
unsafe extern "system" fn stub_remove_event(_: *mut c_void, _: i64) -> HRESULT { S_OK }
unsafe extern "system" fn stub_async_action_0(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.Media.Capture.ApplicationClipCapture
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct AppClipCaptureStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    disable_record_async: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    enable_record_async: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct AppClipCaptureStaticsObj {
    vtbl: *const AppClipCaptureStaticsVtbl,
}
unsafe impl Sync for AppClipCaptureStaticsObj {}

static APP_CLIP_STATICS_VTBL: AppClipCaptureStaticsVtbl = AppClipCaptureStaticsVtbl {
    qi: acc_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: acc_class_name,
    get_trust_level: stub_get_trust,
    disable_record_async: stub_async_action_0,
    enable_record_async: stub_async_action_0,
};

static APP_CLIP_STATICS: AppClipCaptureStaticsObj = AppClipCaptureStaticsObj {
    vtbl: &APP_CLIP_STATICS_VTBL,
};

unsafe extern "system" fn acc_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_IUNKNOWN
        || g == IID_IINSPECTABLE
        || g == IID_IACTIVATION_FACTORY
        || g == IID_IAPP_CLIP_CAPTURE_STATICS
        || g == IID_IAPP_CLIP_CAPTURE_STATICS2
        || g == IID_IAGILE_OBJECT
    {
        *ppv = this;
        return S_OK;
    }
    *ppv = ptr::null_mut();
    E_NOINTERFACE
}
unsafe extern "system" fn acc_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.Media.Capture.ApplicationClipCapture"); }
    S_OK
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.System.User + UserDisplayInfo + CoreApplicationContext
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct UserDisplayInfoVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_gamertag: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_gamerscore: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_app_display_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_game_display_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_reputation: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_age_group: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_privileges: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_app_picture_async: unsafe extern "system" fn(*mut c_void, i32, *mut c_void, *mut *mut c_void) -> HRESULT,
    get_gamer_picture_async: unsafe extern "system" fn(*mut c_void, i32, *mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct UserDisplayInfoObj {
    vtbl: *const UserDisplayInfoVtbl,
}
unsafe impl Sync for UserDisplayInfoObj {}

static USER_DISPLAY_INFO_VTBL: UserDisplayInfoVtbl = UserDisplayInfoVtbl {
    qi: udi_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: udi_class_name,
    get_trust_level: stub_get_trust,
    get_gamertag: udi_gamertag,
    get_gamerscore: udi_gamerscore,
    get_app_display_name: udi_gamertag,
    get_game_display_name: udi_gamertag,
    get_reputation: udi_reputation,
    get_age_group: udi_age_group,
    get_privileges: udi_privileges,
    get_app_picture_async: udi_pic_async,
    get_gamer_picture_async: udi_pic_async,
};

static USER_DISPLAY_INFO: UserDisplayInfoObj = UserDisplayInfoObj { vtbl: &USER_DISPLAY_INFO_VTBL };

unsafe extern "system" fn udi_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) || g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    *ppv = this;
    S_OK
}
unsafe extern "system" fn udi_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.System.UserDisplayInfo"); }
    S_OK
}
unsafe extern "system" fn udi_gamertag(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Player1"); }
    S_OK
}
unsafe extern "system" fn udi_gamerscore(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 1000; }
    S_OK
}
unsafe extern "system" fn udi_reputation(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 5; }
    S_OK
}
unsafe extern "system" fn udi_age_group(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 3; } // Adult
    S_OK
}
unsafe extern "system" fn udi_privileges(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_vector_view(vec![]); }
    S_OK
}
unsafe extern "system" fn udi_pic_async(_: *mut c_void, _: i32, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_failed_async_op(0x8000_4005_u32 as i32); }
    S_OK
}

#[repr(C)]
struct UserVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    get_audio_devices: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_controllers: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_display_info: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_is_guest: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_is_signed_in: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_location: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_sponsor: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_xbox_user_hash: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_xbox_user_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_token_1: unsafe extern "system" fn(*mut c_void, HString, HString, HString, *mut *mut c_void) -> HRESULT,
    get_token_2: unsafe extern "system" fn(*mut c_void, HString, HString, HString, u32, *const u8, *mut *mut c_void) -> HRESULT,
    get_token_3: unsafe extern "system" fn(*mut c_void, HString, HString, HString, HString, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct UserObj {
    vtbl: *const UserVtbl,
}
unsafe impl Sync for UserObj {}

static USER_VTBL: UserVtbl = UserVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: user_class_name,
    get_trust_level: stub_get_trust,
    get_id: user_get_id,
    get_audio_devices: user_empty_vec,
    get_controllers: user_get_controllers,
    get_display_info: user_get_display_info,
    get_is_guest: user_is_guest,
    get_is_signed_in: user_is_signed_in,
    get_location: user_location,
    get_sponsor: user_sponsor,
    get_xbox_user_hash: user_hash,
    get_xbox_user_id: user_xuid,
    get_token_1: user_token_1,
    get_token_2: user_token_2,
    get_token_3: user_token_3,
};

static LOCAL_USER: UserObj = UserObj { vtbl: &USER_VTBL };

unsafe extern "system" fn user_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    if this == (&LOCAL_USER as *const _ as *mut c_void) && (*riid == IID_IMARSHAL || *riid == IID_IMARSHAL2) {
        static USER_FTM: AtomicUsize = AtomicUsize::new(0);
        return ftm_qi(this, &USER_FTM, riid, ppv);
    }
    static_object_qi(this, riid, ppv)
}
unsafe extern "system" fn user_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.System.User"); }
    S_OK
}
unsafe extern "system" fn user_get_id(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn user_empty_vec(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_vector_view(vec![]); }
    S_OK
}
unsafe extern "system" fn user_get_controllers(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_vector_view(vec![local_controller_ptr()]);
    }
    S_OK
}
unsafe extern "system" fn user_get_display_info(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &USER_DISPLAY_INFO as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn user_is_guest(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn user_is_signed_in(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn user_location(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 0; } // Local
    S_OK
}
unsafe extern "system" fn user_sponsor(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = ptr::null_mut(); }
    S_OK
}
unsafe extern "system" fn user_hash(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("1"); }
    S_OK
}
unsafe extern "system" fn user_xuid(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("2533274790395904"); }
    S_OK
}
unsafe extern "system" fn user_token_1(_: *mut c_void, _: HString, _: HString, _: HString, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_failed_async_op(0x8000_4005_u32 as i32); }
    S_OK
}
unsafe extern "system" fn user_token_2(_: *mut c_void, _: HString, _: HString, _: HString, _: u32, _: *const u8, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_failed_async_op(0x8000_4005_u32 as i32); }
    S_OK
}
unsafe extern "system" fn user_token_3(_: *mut c_void, _: HString, _: HString, _: HString, _: HString, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_failed_async_op(0x8000_4005_u32 as i32); }
    S_OK
}

// IUserStatics
#[repr(C)]
struct UserStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_online_state: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    add_online_state: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_online_state: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_users: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    add_user_added: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_user_added: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_user_removed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_user_removed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_user_by_id: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT,
    get_tok_1: unsafe extern "system" fn(*mut c_void, HString, HString, HString, *mut *mut c_void) -> HRESULT,
    get_tok_2: unsafe extern "system" fn(*mut c_void, HString, HString, HString, u32, *const u8, *mut *mut c_void) -> HRESULT,
    get_tok_3: unsafe extern "system" fn(*mut c_void, HString, HString, HString, HString, *mut *mut c_void) -> HRESULT,
    add_audio_added: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_audio_added: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_audio_removed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_audio_removed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_audio_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_audio_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_signin: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_signin: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_signout_start: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_signout_start: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_signout_done: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_signout_done: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_display_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_display_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    get_net_cache_id: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut Guid) -> HRESULT,
}

#[repr(C)]
struct UserStaticsObj {
    vtbl: *const UserStaticsVtbl,
}
unsafe impl Sync for UserStaticsObj {}

static USER_STATICS_VTBL: UserStaticsVtbl = UserStaticsVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: user_class_name,
    get_trust_level: stub_get_trust,
    get_online_state: us_online_state,
    add_online_state: stub_add_event,
    remove_online_state: stub_remove_event,
    get_users: us_get_users,
    add_user_added: stub_add_event,
    remove_user_added: stub_remove_event,
    add_user_removed: stub_add_event,
    remove_user_removed: stub_remove_event,
    get_user_by_id: us_get_user_by_id,
    get_tok_1: user_token_1,
    get_tok_2: user_token_2,
    get_tok_3: user_token_3,
    add_audio_added: stub_add_event,
    remove_audio_added: stub_remove_event,
    add_audio_removed: stub_add_event,
    remove_audio_removed: stub_remove_event,
    add_audio_changed: stub_add_event,
    remove_audio_changed: stub_remove_event,
    add_signin: stub_add_event,
    remove_signin: stub_remove_event,
    add_signout_start: stub_add_event,
    remove_signout_start: stub_remove_event,
    add_signout_done: stub_add_event,
    remove_signout_done: stub_remove_event,
    add_display_changed: stub_add_event,
    remove_display_changed: stub_remove_event,
    get_net_cache_id: us_net_cache_id,
};

static USER_STATICS: UserStaticsObj = UserStaticsObj { vtbl: &USER_STATICS_VTBL };

// Windows.Xbox.System.Internal.UserManager (`5b418c5b-52b0-4fe0-8703-c4340daf19c8`)
// Internal system statics used to bind input controllers to users and request
// MSA/RPS tickets. In offline mode, controller rebinding succeeds and RPS ticket
// requests fail cleanly instead of returning S_OK with a null async operation.
unsafe extern "system" fn user_manager_rebind_controller(
    _: *mut c_void,
    controller_id: u64,
    user_id: u32,
) -> HRESULT {
    crate::xlog_info!(
        "era_xbox: UserManager::RebindControllerToUser(controller={controller_id:#x}, user={user_id}) -> S_OK"
    );
    S_OK
}

unsafe extern "system" fn user_manager_get_rps_ticket_async(
    _: *mut c_void,
    _user_id: HString,
    _target: HString,
    _policy: HString,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
    0x8000_4005_u32 as i32 // E_FAIL (offline)
}

fn new_user_manager_statics() -> *mut c_void {
    static VTBL: OnceLock<GenericXboxVtbl> = OnceLock::new();
    let vtbl = VTBL.get_or_init(|| {
        let mut v = *generic_vtbl();
        v.slots[6] = user_manager_rebind_controller as usize;
        v.slots[8] = user_manager_get_rps_ticket_async as usize;
        v
    });
    Box::into_raw(Box::new(GenericXboxObj {
        vtbl,
        refs: AtomicU32::new(1),
        name: "Windows.Xbox.System.Internal.UserManager",
    })) as *mut c_void
}

unsafe extern "system" fn us_online_state(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 1; } // Offline
    S_OK
}
unsafe extern "system" fn us_get_users(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_vector_view(vec![&LOCAL_USER as *const _ as *mut c_void]);
    }
    S_OK
}
unsafe extern "system" fn us_get_user_by_id(_: *mut c_void, _: u32, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = &LOCAL_USER as *const _ as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn us_net_cache_id(_: *mut c_void, _: *mut c_void, out: *mut Guid) -> HRESULT {
    if !out.is_null() { *out = Guid::new(1, 0, 0, [0; 8]); }
    S_OK
}

// CoreApplicationContext
#[repr(C)]
struct CoreAppContextVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_current_user: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    add_current_user_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_current_user_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    set_current_user: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    get_current_system_user: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    add_current_sys_user_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_current_sys_user_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
}

#[repr(C)]
struct CoreAppContextObj {
    vtbl: *const CoreAppContextVtbl,
}
unsafe impl Sync for CoreAppContextObj {}

static CORE_APP_CTX_VTBL: CoreAppContextVtbl = CoreAppContextVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: cac_class_name,
    get_trust_level: stub_get_trust,
    get_current_user: cac_get_user,
    add_current_user_changed: stub_add_event,
    remove_current_user_changed: stub_remove_event,
    set_current_user: cac_set_user,
    get_current_system_user: cac_get_user,
    add_current_sys_user_changed: stub_add_event,
    remove_current_sys_user_changed: stub_remove_event,
};

static CORE_APP_CTX: CoreAppContextObj = CoreAppContextObj { vtbl: &CORE_APP_CTX_VTBL };

unsafe extern "system" fn cac_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.ApplicationModel.Core.CoreApplicationContext"); }
    S_OK
}
unsafe extern "system" fn cac_get_user(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &LOCAL_USER as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn cac_set_user(_: *mut c_void, _: *mut c_void) -> HRESULT { S_OK }

// ---------------------------------------------------------------------------------------
// Generic resilient Xbox WinRT COM stub (64 vtable slots) for optional services
// ---------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct GenericXboxVtbl {
    slots: [usize; 64],
}

#[repr(C)]
struct GenericXboxObj {
    vtbl: *const GenericXboxVtbl,
    refs: AtomicU32,
    name: &'static str,
}

unsafe extern "system" fn gx_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = &*(this as *mut GenericXboxObj);
    let g = *riid;
    if is_unimplemented_probe_iid(g) || g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IACTIVATION_FACTORY {
        *ppv = if obj.name == "Microsoft.Xbox.GameChat.ChatManager" {
            new_chat_manager_factory()
        } else {
            new_generic_xbox_factory(obj.name)
        };
        return S_OK;
    }
    if g != IID_IUNKNOWN && g != IID_IINSPECTABLE && g != IID_IAGILE_OBJECT {
        crate::xlog_info!("era_xbox: {}::QI({g}) -> self (stub)", obj.name);
    }
    gx_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn gx_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut GenericXboxObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn gx_release(this: *mut c_void) -> u32 {
    let obj = this as *mut GenericXboxObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn gx_class_name(this: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() {
        *s = make_hstring((*(this as *mut GenericXboxObj)).name);
    }
    S_OK
}
unsafe extern "system" fn gx_activate_instance(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let addr = out as usize;
    let name = (*(this as *mut GenericXboxObj)).name;
    if addr < 0x10000 || addr >= 0x0000_7FFF_FFFF_0000 || (addr & 7) != 0 {
        crate::xlog_warn!("era_xbox: {name}::vtable[6] called with non-pointer arg={addr:#x} -> S_OK");
        return S_OK;
    }
    // Distinguish out-pointer getters/factories (`*out == NULL`, e.g. ActivateInstance,
    // AchievementNotifier::GetInstance, CurrentApp::get_LicenseInformation, ChatManager::get_ChatSettings)
    // from methods taking an already-live COM input pointer (`*out != NULL`, e.g. event handlers).
    if !(*out).is_null() {
        crate::xlog_warn!("era_xbox: {name}::vtable[6] arg1={addr:#x} points to non-null ({:#x}), treating as input -> S_OK", (*out) as usize);
        return S_OK;
    }
    crate::xlog_info!("era_xbox: {name}::vtable[6]() -> generic instance stub");
    *out = new_generic_xbox(name);
    S_OK
}

macro_rules! gen_slot {
    ($fn_name:ident, $idx:expr) => {
        unsafe extern "system" fn $fn_name(
            this: *mut c_void,
            _a1: usize,
            _a2: usize,
            _a3: usize,
            _a4: usize,
        ) -> HRESULT {
            let name = (*(this as *mut GenericXboxObj)).name;
            crate::xlog_warn!("era_xbox: {name}::vtable[{}] stubbed -> S_OK", $idx);
            S_OK
        }
    };
}

gen_slot!(gx_s06, 6);
gen_slot!(gx_s07, 7); gen_slot!(gx_s08, 8); gen_slot!(gx_s09, 9); gen_slot!(gx_s10, 10);
gen_slot!(gx_s11, 11); gen_slot!(gx_s12, 12); gen_slot!(gx_s13, 13); gen_slot!(gx_s14, 14);
gen_slot!(gx_s15, 15); gen_slot!(gx_s16, 16); gen_slot!(gx_s17, 17); gen_slot!(gx_s18, 18);
gen_slot!(gx_s19, 19); gen_slot!(gx_s20, 20); gen_slot!(gx_s21, 21); gen_slot!(gx_s22, 22);
gen_slot!(gx_s23, 23); gen_slot!(gx_s24, 24); gen_slot!(gx_s25, 25); gen_slot!(gx_s26, 26);
gen_slot!(gx_s27, 27); gen_slot!(gx_s28, 28); gen_slot!(gx_s29, 29); gen_slot!(gx_s30, 30);
gen_slot!(gx_s31, 31); gen_slot!(gx_s32, 32);

fn generic_vtbl() -> &'static GenericXboxVtbl {
    static V: std::sync::OnceLock<GenericXboxVtbl> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [gx_s32 as usize; 64];
        s[0] = gx_qi as usize;
        s[1] = gx_add_ref as usize;
        s[2] = gx_release as usize;
        s[3] = stub_get_iids as usize;
        s[4] = gx_class_name as usize;
        s[5] = stub_get_trust as usize;
        s[6] = gx_activate_instance as usize;
        s[7] = gx_s07 as usize; s[8] = gx_s08 as usize; s[9] = gx_s09 as usize; s[10] = gx_s10 as usize;
        s[11] = gx_s11 as usize; s[12] = gx_s12 as usize; s[13] = gx_s13 as usize; s[14] = gx_s14 as usize;
        s[15] = gx_s15 as usize; s[16] = gx_s16 as usize; s[17] = gx_s17 as usize; s[18] = gx_s18 as usize;
        s[19] = gx_s19 as usize; s[20] = gx_s20 as usize; s[21] = gx_s21 as usize; s[22] = gx_s22 as usize;
        s[23] = gx_s23 as usize; s[24] = gx_s24 as usize; s[25] = gx_s25 as usize; s[26] = gx_s26 as usize;
        s[27] = gx_s27 as usize; s[28] = gx_s28 as usize; s[29] = gx_s29 as usize; s[30] = gx_s30 as usize;
        s[31] = gx_s31 as usize;
        GenericXboxVtbl { slots: s }
    })
}

fn generic_factory_vtbl() -> &'static GenericXboxVtbl {
    static V: std::sync::OnceLock<GenericXboxVtbl> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut v = *generic_vtbl();
        v.slots[6] = gx_activate_instance as usize;
        v
    })
}

fn new_generic_xbox(name: &'static str) -> *mut c_void {
    Box::into_raw(Box::new(GenericXboxObj {
        vtbl: generic_vtbl(),
        refs: AtomicU32::new(1),
        name,
    })) as *mut c_void
}

fn new_generic_xbox_factory(name: &'static str) -> *mut c_void {
    Box::into_raw(Box::new(GenericXboxObj {
        vtbl: generic_factory_vtbl(),
        refs: AtomicU32::new(1),
        name,
    })) as *mut c_void
}

// Offline GameChat has no users or microphone. Its performance getters still
// return objects since callers read the counters before any channel is joined.
fn chat_object(name: &'static str, vtbl: &'static GenericXboxVtbl) -> *mut c_void {
    Box::into_raw(Box::new(GenericXboxObj { vtbl, refs: AtomicU32::new(1), name })).cast()
}

unsafe extern "system" fn chat_get_zero(_: *mut c_void, out: *mut f64) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = 0.0;
    S_OK
}

unsafe extern "system" fn chat_get_time(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    static TIME: OnceLock<GenericXboxVtbl> = OnceLock::new();
    *out = chat_object("Microsoft.Xbox.GameChat.ChatPerformanceTime", TIME.get_or_init(|| {
        let mut v = *generic_vtbl();
        v.slots[6..=8].fill(chat_get_zero as usize); // minimum, average and maximum
        v
    }));
    S_OK
}

unsafe extern "system" fn chat_get_counters(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    static COUNTERS: OnceLock<GenericXboxVtbl> = OnceLock::new();
    *out = chat_object("Microsoft.Xbox.GameChat.ChatPerformanceCounters", COUNTERS.get_or_init(|| {
        let mut v = *generic_vtbl();
        v.slots[6..=10].fill(chat_get_time as usize); // capture, send, render, audio thread, period
        v.slots[11..=12].fill(chat_get_zero as usize); // incoming and outgoing bandwidth
        v
    }));
    S_OK
}

unsafe extern "system" fn chat_get_settings(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = new_generic_xbox("Microsoft.Xbox.GameChat.ChatManagerSettings");
    S_OK
}

unsafe extern "system" fn chat_local_user(this: *mut c_void, _: u8, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    stub_async_action_0(this, out)
}

unsafe extern "system" fn chat_remove_console(this: *mut c_void, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    stub_async_action_0(this, out)
}

unsafe extern "system" fn chat_has_mic_focus(_: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = 0;
    S_OK
}

unsafe extern "system" fn chat_activate(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    static MANAGER: OnceLock<GenericXboxVtbl> = OnceLock::new();
    *out = chat_object("Microsoft.Xbox.GameChat.ChatManager", MANAGER.get_or_init(|| {
        let mut v = *generic_vtbl();
        v.slots[6] = chat_get_settings as usize;
        v.slots[26] = chat_local_user as usize; // AddLocalUserToChatChannelAsync
        v.slots[27] = chat_local_user as usize; // RemoveLocalUserFromChatChannelAsync
        v.slots[29] = chat_remove_console as usize;
        v.slots[30] = user_empty_vec as usize; // GetChatUsers
        v.slots[31] = user_empty_vec as usize; // GetChatChannels
        v.slots[32] = chat_get_counters as usize;
        v.slots[33] = chat_has_mic_focus as usize;
        v
    }));
    S_OK
}

fn new_chat_manager_factory() -> *mut c_void {
    static FACTORY: OnceLock<GenericXboxVtbl> = OnceLock::new();
    chat_object("Microsoft.Xbox.GameChat.ChatManager", FACTORY.get_or_init(|| {
        let mut v = *generic_factory_vtbl();
        v.slots[6] = chat_activate as usize;
        v
    }))
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.Management.Deployment.PackageTransferManager & PackageTransferWatcher
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct PtmStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_current: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    create: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct PtmVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    update_install_order: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) -> HRESULT,
    is_chunk_installed: unsafe extern "system" fn(*mut c_void, u32, *mut u8) -> HRESULT,
    are_chunks_installed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut u8) -> HRESULT,
    find_chunk_from_file: unsafe extern "system" fn(*mut c_void, HString, *mut u32) -> HRESULT,
    get_transfer_status: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
}

#[repr(C)]
struct PtmStaticsObj { vtbl: *const PtmStaticsVtbl }
#[repr(C)]
struct PtmObj { vtbl: *const PtmVtbl }
unsafe impl Sync for PtmStaticsObj {}
unsafe impl Sync for PtmObj {}

static PTM_STATICS_VTBL: PtmStaticsVtbl = PtmStaticsVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: ptm_class_name,
    get_trust_level: stub_get_trust,
    get_current: ptm_get_current,
    create: ptm_create,
};
static PTM_VTBL: PtmVtbl = PtmVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: ptm_class_name,
    get_trust_level: stub_get_trust,
    update_install_order: ptm_update_order,
    is_chunk_installed: ptm_is_chunk_installed,
    are_chunks_installed: ptm_are_chunks_installed,
    find_chunk_from_file: ptm_find_chunk,
    get_transfer_status: ptm_transfer_status,
};

static PTM_STATICS: PtmStaticsObj = PtmStaticsObj { vtbl: &PTM_STATICS_VTBL };
static PTM_SINGLETON: PtmObj = PtmObj { vtbl: &PTM_VTBL };

unsafe extern "system" fn ptm_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.Management.Deployment.PackageTransferManager"); }
    S_OK
}
unsafe extern "system" fn ptm_get_current(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &PTM_SINGLETON as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn ptm_create(_: *mut c_void, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &PTM_SINGLETON as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn ptm_update_order(_: *mut c_void, _: *mut c_void, _: i32) -> HRESULT { S_OK }
unsafe extern "system" fn ptm_is_chunk_installed(_: *mut c_void, _: u32, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 1; } // all chunks installed!
    S_OK
}
unsafe extern "system" fn ptm_are_chunks_installed(_: *mut c_void, _: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn ptm_find_chunk(_: *mut c_void, _: HString, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn ptm_transfer_status(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 0; } // None (complete)
    S_OK
}

// PackageTransferWatcher
#[repr(C)]
struct PtwStaticsVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    create_with_chunks: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT,
    create: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct PtwVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_chunk_ids: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    add_chunk_completed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_chunk_completed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_progress_changed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_progress_changed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
    add_transfer_completed: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut i64) -> HRESULT,
    remove_transfer_completed: unsafe extern "system" fn(*mut c_void, i64) -> HRESULT,
}

#[repr(C)]
struct PtwStaticsObj { vtbl: *const PtwStaticsVtbl }
#[repr(C)]
struct PtwObj { vtbl: *const PtwVtbl }
unsafe impl Sync for PtwStaticsObj {}
unsafe impl Sync for PtwObj {}

static PTW_STATICS_VTBL: PtwStaticsVtbl = PtwStaticsVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: ptw_class_name,
    get_trust_level: stub_get_trust,
    create_with_chunks: ptw_create_chunks,
    create: ptw_create,
};
static PTW_VTBL: PtwVtbl = PtwVtbl {
    qi: user_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: ptw_class_name,
    get_trust_level: stub_get_trust,
    get_chunk_ids: user_empty_vec,
    add_chunk_completed: stub_add_event,
    remove_chunk_completed: stub_remove_event,
    add_progress_changed: stub_add_event,
    remove_progress_changed: stub_remove_event,
    add_transfer_completed: stub_add_event,
    remove_transfer_completed: stub_remove_event,
};

static PTW_STATICS: PtwStaticsObj = PtwStaticsObj { vtbl: &PTW_STATICS_VTBL };
static PTW_SINGLETON: PtwObj = PtwObj { vtbl: &PTW_VTBL };

unsafe extern "system" fn ptw_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.Management.Deployment.PackageTransferWatcher"); }
    S_OK
}
unsafe extern "system" fn ptw_create_chunks(_: *mut c_void, _: *mut c_void, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &PTW_SINGLETON as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn ptw_create(_: *mut c_void, _: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &PTW_SINGLETON as *const _ as *mut c_void; }
    S_OK
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.Speech.Recognition.* (offline en-US speech recognizer + grammar stubs)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct SpeechInfoVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_display_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_language: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_description: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
}
#[repr(C)]
struct SpeechInfoObj { vtbl: *const SpeechInfoVtbl }
unsafe impl Sync for SpeechInfoObj {}
unsafe extern "system" fn sr_info_display(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("English (United States)"); }
    S_OK
}
unsafe extern "system" fn sr_info_id(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("SR_en-US"); }
    S_OK
}
unsafe extern "system" fn sr_info_lang(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("en-US"); }
    S_OK
}
unsafe extern "system" fn sr_info_desc(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("Xbox One Speech Recognizer"); }
    S_OK
}
static SPEECH_INFO_VTBL: SpeechInfoVtbl = SpeechInfoVtbl {
    qi: user_qi, add_ref: static_add_ref, release: static_release,
    get_iids: stub_get_iids, get_runtime_class_name: sr_info_desc, get_trust_level: stub_get_trust,
    get_display_name: sr_info_display, get_id: sr_info_id, get_language: sr_info_lang, get_description: sr_info_desc,
};
static SPEECH_INFO: SpeechInfoObj = SpeechInfoObj { vtbl: &SPEECH_INFO_VTBL };

// InstalledSpeechRecognizers statics: 6=get_All, 7=get_Default
#[repr(C)]
struct InstalledSrVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_all: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_default: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}
#[repr(C)]
struct InstalledSrObj { vtbl: *const InstalledSrVtbl }
unsafe impl Sync for InstalledSrObj {}
unsafe extern "system" fn inst_sr_all(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_vector_view(vec![&SPEECH_INFO as *const _ as *mut c_void]); }
    S_OK
}
unsafe extern "system" fn inst_sr_default(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &SPEECH_INFO as *const _ as *mut c_void; }
    S_OK
}
static INSTALLED_SR_VTBL: InstalledSrVtbl = InstalledSrVtbl {
    qi: user_qi, add_ref: static_add_ref, release: static_release,
    get_iids: stub_get_iids, get_runtime_class_name: sr_info_desc, get_trust_level: stub_get_trust,
    get_all: inst_sr_all, get_default: inst_sr_default,
};
static INSTALLED_SR: InstalledSrObj = InstalledSrObj { vtbl: &INSTALLED_SR_VTBL };

// SpeechGrammarSet / SpeechGrammarBuilderRuleSet / SpeechGrammarBuilder / SpeechRecognizer
unsafe extern "system" fn sr_ret_generic_2(_: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_generic_xbox("Windows.Xbox.Speech.Recognition.SpeechGrammar"); }
    S_OK
}
unsafe extern "system" fn sr_ret_generic_1(_: *mut c_void, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_generic_xbox("Windows.Xbox.Speech.Recognition.SpeechRule"); }
    S_OK
}
unsafe extern "system" fn sr_ret_generic_0(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_generic_xbox("Windows.Xbox.Speech.Recognition.SpeechObject"); }
    S_OK
}
unsafe extern "system" fn sr_ret_async_op(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(ptr::null_mut()); }
    S_OK
}
unsafe extern "system" fn sr_ret_async_act(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn sr_noop(_: *mut c_void, _: usize, _: usize, _: usize) -> HRESULT { S_OK }
unsafe extern "system" fn sr_get_grammar_set(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_grammar_set_vtbl() })) as usize);
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sr_get_rule_set(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_rule_set_vtbl() })) as usize);
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sr_get_settings(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_settings_vtbl() })) as usize);
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sr_activate_recognizer(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        let p = Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_recognizer_vtbl() }));
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sr_activate_builder(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        let p = Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_builder_vtbl() }));
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sr_create_builder(_: *mut c_void, _: HString, out: *mut *mut c_void) -> HRESULT {
    sr_activate_builder(ptr::null_mut(), out)
}
unsafe extern "system" fn sr_create_for_locale(_: *mut c_void, _: u16, out: *mut *mut c_void) -> HRESULT {
    sr_activate_recognizer(ptr::null_mut(), out)
}

#[repr(C)]
struct SpeechDynObj { vtbl: *const [usize; 40] }

fn speech_grammar_set_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // ISpeechGrammarSet: 6=AddGrammarFromList(key,phrases,&out), 7=AddGrammarFromUri, 8=AddGrammarFromStream, 9=Clear, 10=Remove(key,&out), 11=AddGrammarFromBuilder
        s[6] = sr_ret_generic_2 as usize;
        s[7] = sr_ret_generic_2 as usize;
        s[8] = sr_ret_generic_2 as usize;
        s[9] = sr_noop as usize;
        s[10] = sr_ret_generic_1 as usize;
        s[11] = sr_ret_generic_2 as usize;
        s
    })
}
fn speech_rule_set_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // 6=AddChoiceRuleFromList(k,p,&o), 7=AddChoiceRule(k,&o), 8=AddSequenceRuleFromArray(k,i,&o), 9=AddSequenceRule(k,&o), 10=AddGraphRule(k,&o), 11=Clear, 12=Remove(k,&o)
        s[6] = sr_ret_generic_2 as usize;
        s[7] = sr_ret_generic_1 as usize;
        s[8] = sr_ret_generic_2 as usize;
        s[9] = sr_ret_generic_1 as usize;
        s[10] = sr_ret_generic_1 as usize;
        s[11] = sr_noop as usize;
        s[12] = sr_ret_generic_1 as usize;
        s
    })
}
fn speech_settings_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // 12 = get_SpeechRecognizerInputSetting
        s[12] = sr_ret_generic_0 as usize;
        s
    })
}
fn speech_builder_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // 6=get_Rules, 7=get_SemanticsFormat, 8=put_SemanticsFormat, 9=get_RootRule, 10=SetRootRule
        s[6] = sr_get_rule_set as usize;
        s[9] = sr_ret_generic_0 as usize;
        s
    })
}
fn speech_recognizer_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // ISpeechRecognizer: 6=RecognizeAsync, 7=PreloadGrammarsAsync, 8=get_Settings, 9=get_Grammars, 15=GetRecognizer
        s[6] = sr_ret_async_op as usize;
        s[7] = sr_ret_async_act as usize;
        s[8] = sr_get_settings as usize;
        s[9] = sr_get_grammar_set as usize;
        s[15] = inst_sr_default as usize;
        for ev in [17, 19, 21, 23, 25, 27, 29, 31] {
            s[ev] = stub_add_event as usize;
        }
        s
    })
}
fn speech_recognizer_factory_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = sr_activate_recognizer as usize; // IActivationFactory::ActivateInstance
        s
    })
}
fn speech_recognizer_locale_factory_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = sr_create_for_locale as usize;
        s
    })
}
fn speech_builder_factory_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = sr_activate_builder as usize; // IActivationFactory::ActivateInstance or CreateSpeechGrammarBuilder
        s
    })
}
fn speech_builder_ctor_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = sr_create_builder as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.Input.{Gamepad, Controller, InputManager, NavigationController, BodyController}
// Real XInput + PlayStation + keyboard/mouse input via `crate::hle::gameinput::poll()`
// ---------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RawGamepadReading {
    timestamp: u64,          // +0x00
    buttons: u32,            // +0x08 (Windows.Xbox.Input.GamepadButtons = gameinput.buttons << 2)
    left_trigger: f32,       // +0x0C
    right_trigger: f32,      // +0x10
    left_thumbstick_x: f32,  // +0x14
    left_thumbstick_y: f32,  // +0x18
    right_thumbstick_x: f32, // +0x1C
    right_thumbstick_y: f32, // +0x20
}

const _: () = assert!(std::mem::size_of::<RawGamepadReading>() == 40);
const _: () = assert!(std::mem::offset_of!(RawGamepadReading, buttons) == 8);

#[repr(C)]
struct GamepadVibration {
    left_motor: f32,
    right_motor: f32,
    left_trigger: f32,
    right_trigger: f32,
}

fn poll_era_raw_reading() -> RawGamepadReading {
    let s = crate::hle::gameinput::poll();
    // Monotonic microsecond timestamp (safe non-zero counter)
    let ts = (crate::log::uptime() * 1_000_000.0) as u64 + 1;
    // Exact 1:1 bit mapping from Xbox One ERA GamepadButtons to XInput:
    // gameinput: bit 0=MENU(0x1), 1=VIEW(0x2), 2=A(0x4) ... 13=RSTICK(0x2000)
    // ERA GamepadButtons: bit 2=Menu(0x4), 3=View(0x8), 4=A(0x10) ... 15=RightThumbstick(0x8000)
    RawGamepadReading {
        timestamp: ts,
        buttons: s.buttons << 2,
        left_trigger: s.left_trigger,
        right_trigger: s.right_trigger,
        left_thumbstick_x: s.left_x,
        left_thumbstick_y: s.left_y,
        right_thumbstick_x: s.right_x,
        right_thumbstick_y: s.right_y,
    }
}

// IGamepadReading (for ERA titles calling IGamepad::GetCurrentReading @ slot 7)
#[repr(C)]
struct GamepadReadingVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_timestamp: unsafe extern "system" fn(*mut c_void, *mut u64) -> HRESULT,
    get_buttons: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    is_dpad_up: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_dpad_down: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_dpad_left: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_dpad_right: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_menu: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_view: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_lstick: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_rstick: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_lb: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_rb: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_a: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_b: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_x: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    is_y: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT,
    get_lt: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_rt: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_lx: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_ly: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_rx: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
    get_ry: unsafe extern "system" fn(*mut c_void, *mut f32) -> HRESULT,
}

#[repr(C)]
struct GamepadReadingObj {
    vtbl: *const GamepadReadingVtbl,
    refs: AtomicU32,
    reading: RawGamepadReading,
}

unsafe extern "system" fn gr_qi(this: *mut c_void, _: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    gr_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn gr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut GamepadReadingObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn gr_release(this: *mut c_void) -> u32 {
    let obj = this as *mut GamepadReadingObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn gr_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.Input.GamepadReading"); }
    S_OK
}
unsafe extern "system" fn gr_ts(this: *mut c_void, out: *mut u64) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const GamepadReadingObj)).reading.timestamp; }
    S_OK
}
unsafe extern "system" fn gr_btns(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const GamepadReadingObj)).reading.buttons; }
    S_OK
}
macro_rules! gr_btn_fn {
    ($name:ident, $mask:expr) => {
        unsafe extern "system" fn $name(this: *mut c_void, out: *mut u8) -> HRESULT {
            if !out.is_null() {
                *out = (((*(this as *const GamepadReadingObj)).reading.buttons & $mask) != 0) as u8;
            }
            S_OK
        }
    };
}
gr_btn_fn!(gr_dpad_up, 0x0100);
gr_btn_fn!(gr_dpad_down, 0x0200);
gr_btn_fn!(gr_dpad_left, 0x0400);
gr_btn_fn!(gr_dpad_right, 0x0800);
gr_btn_fn!(gr_menu, 0x0004);
gr_btn_fn!(gr_view, 0x0008);
gr_btn_fn!(gr_lstick, 0x4000);
gr_btn_fn!(gr_rstick, 0x8000);
gr_btn_fn!(gr_lb, 0x1000);
gr_btn_fn!(gr_rb, 0x2000);
gr_btn_fn!(gr_a, 0x0010);
gr_btn_fn!(gr_b, 0x0020);
gr_btn_fn!(gr_x, 0x0040);
gr_btn_fn!(gr_y, 0x0080);

macro_rules! gr_f32_fn {
    ($name:ident, $field:ident) => {
        unsafe extern "system" fn $name(this: *mut c_void, out: *mut f32) -> HRESULT {
            if !out.is_null() { *out = (*(this as *const GamepadReadingObj)).reading.$field; }
            S_OK
        }
    };
}
gr_f32_fn!(gr_lt, left_trigger);
gr_f32_fn!(gr_rt, right_trigger);
gr_f32_fn!(gr_lx, left_thumbstick_x);
gr_f32_fn!(gr_ly, left_thumbstick_y);
gr_f32_fn!(gr_rx, right_thumbstick_x);
gr_f32_fn!(gr_ry, right_thumbstick_y);

static GAMEPAD_READING_VTBL: GamepadReadingVtbl = GamepadReadingVtbl {
    qi: gr_qi, add_ref: gr_add_ref, release: gr_release,
    get_iids: stub_get_iids, get_runtime_class_name: gr_class_name, get_trust_level: stub_get_trust,
    get_timestamp: gr_ts, get_buttons: gr_btns,
    is_dpad_up: gr_dpad_up, is_dpad_down: gr_dpad_down, is_dpad_left: gr_dpad_left, is_dpad_right: gr_dpad_right,
    is_menu: gr_menu, is_view: gr_view, is_lstick: gr_lstick, is_rstick: gr_rstick,
    is_lb: gr_lb, is_rb: gr_rb, is_a: gr_a, is_b: gr_b, is_x: gr_x, is_y: gr_y,
    get_lt: gr_lt, get_rt: gr_rt, get_lx: gr_lx, get_ly: gr_ly, get_rx: gr_rx, get_ry: gr_ry,
};

// Dual-interface Gamepad singleton implementing both IGamepad and IController (pointer identity preserved)
#[repr(C)]
struct GamepadVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    set_vibration: unsafe extern "system" fn(*mut c_void, *const GamepadVibration) -> HRESULT,
    get_current_reading: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_raw_current_reading: unsafe extern "system" fn(*mut c_void, *mut RawGamepadReading) -> HRESULT,
}

#[repr(C)]
struct ControllerVtbl {
    qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
    get_iids: unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut Guid) -> HRESULT,
    get_runtime_class_name: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_trust_level: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT,
    get_id: unsafe extern "system" fn(*mut c_void, *mut u64) -> HRESULT,
    get_type: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT,
    get_user: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
    get_audio_devices: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

#[repr(C)]
struct GamepadObj {
    vtbl_gamepad: *const GamepadVtbl,
    vtbl_controller: *const ControllerVtbl,
}
unsafe impl Sync for GamepadObj {}

static GAMEPAD_VTBL: GamepadVtbl = GamepadVtbl {
    qi: gp_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: gp_class_name,
    get_trust_level: stub_get_trust,
    set_vibration: gp_set_vibration,
    get_current_reading: gp_get_current_reading,
    get_raw_current_reading: gp_get_raw_current_reading,
};

static CONTROLLER_VTBL: ControllerVtbl = ControllerVtbl {
    qi: gp_qi,
    add_ref: static_add_ref,
    release: static_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: gp_class_name,
    get_trust_level: stub_get_trust,
    get_id: ctrl_get_id,
    get_type: ctrl_get_type,
    get_user: ctrl_get_user,
    get_audio_devices: user_empty_vec,
};

static LOCAL_GAMEPAD: GamepadObj = GamepadObj {
    vtbl_gamepad: &GAMEPAD_VTBL,
    vtbl_controller: &CONTROLLER_VTBL,
};

fn local_gamepad_ptr() -> *mut c_void {
    &LOCAL_GAMEPAD.vtbl_gamepad as *const _ as *mut c_void
}
fn local_controller_ptr() -> *mut c_void {
    &LOCAL_GAMEPAD.vtbl_controller as *const _ as *mut c_void
}

unsafe extern "system" fn gp_qi(_this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if g == IID_ICONTROLLER {
        *ppv = local_controller_ptr();
        S_OK
    } else if g == IID_IGAMEPAD || g == IID_IUNKNOWN || g == IID_IINSPECTABLE || g == IID_IAGILE_OBJECT {
        *ppv = local_gamepad_ptr();
        S_OK
    } else {
        *ppv = ptr::null_mut();
        E_NOINTERFACE
    }
}
unsafe extern "system" fn gp_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Xbox.Input.Gamepad"); }
    S_OK
}
unsafe extern "system" fn gp_set_vibration(_: *mut c_void, _: *const GamepadVibration) -> HRESULT {
    S_OK
}
unsafe extern "system" fn gp_get_current_reading(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = Box::into_raw(Box::new(GamepadReadingObj {
        vtbl: &GAMEPAD_READING_VTBL,
        refs: AtomicU32::new(1),
        reading: poll_era_raw_reading(),
    })) as *mut c_void;
    S_OK
}
unsafe extern "system" fn gp_get_raw_current_reading(_: *mut c_void, out: *mut RawGamepadReading) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    *out = poll_era_raw_reading();
    S_OK
}
unsafe extern "system" fn ctrl_get_id(_: *mut c_void, out: *mut u64) -> HRESULT {
    if !out.is_null() { *out = 1; }
    S_OK
}
unsafe extern "system" fn ctrl_get_type(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("Windows.Xbox.Input.Gamepad"); }
    S_OK
}
unsafe extern "system" fn ctrl_get_user(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &LOCAL_USER as *const _ as *mut c_void; }
    S_OK
}

unsafe extern "system" fn inp_get_gamepads(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_vector_view(vec![local_gamepad_ptr()]);
    }
    S_OK
}
unsafe extern "system" fn inp_get_controllers(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_vector_view(vec![local_controller_ptr()]);
    }
    S_OK
}
unsafe extern "system" fn inp_get_ordered(_: *mut c_void, _: u32, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_vector_view(vec![local_controller_ptr()]); }
    S_OK
}
unsafe extern "system" fn inp_get_by_id(_: *mut c_void, id: u64, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = if id == 1 { local_controller_ptr() } else { ptr::null_mut() };
    }
    S_OK
}
fn gamepad_statics_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = gp_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = inp_get_gamepads as usize; // get_Gamepads -> [LOCAL_GAMEPAD]
        for ev in [7, 9, 11, 13] {
            s[ev] = stub_add_event as usize;
        }
        s
    })
}
fn controller_statics_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = gp_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = inp_get_controllers as usize; // get_Controllers -> [LOCAL_CONTROLLER]
        for ev in [7, 9, 11, 13] {
            s[ev] = stub_add_event as usize;
        }
        s[15] = inp_get_by_id as usize;
        s[17] = inp_get_ordered as usize;
        s
    })
}
fn input_statics_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // NavigationController / BodyController: empty IVectorView
        s[6] = user_empty_vec as usize;
        for ev in [7, 9, 11, 13] {
            s[ev] = stub_add_event as usize;
        }
        s
    })
}
fn input_manager_statics_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // 6 = DeferSystemGestures() (0-arg S_OK)
        s
    })
}

// ---------------------------------------------------------------------------------------
// Disk-backed persistent Windows.Xbox.Storage.ConnectedStorageSpace
// ---------------------------------------------------------------------------------------

const USER_STORAGE_MAX_QUOTA: i64 = 256 * 1024 * 1024;
const MACHINE_STORAGE_MAX_QUOTA: i64 = 64 * 1024 * 1024;

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xF) as usize] as char);
    }
    out
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let bytes = s.as_bytes();
    if bytes.len() % 2 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Some(out)
}

fn now_filetime() -> i64 {
    const EPOCH_DIFF_100NS: i64 = 116_444_736_000_000_000;
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = (dur.as_secs() as i64)
        .saturating_mul(10_000_000)
        .saturating_add((dur.subsec_nanos() / 100) as i64);
    ticks.saturating_add(EPOCH_DIFF_100NS)
}

#[derive(Clone)]
struct StoredContainer {
    display_name: String,
    last_modified: i64,
    blobs: BTreeMap<String, Vec<u8>>,
}

struct ConnectedStorageStore {
    loaded: BTreeMap<&'static str, bool>,
    spaces: BTreeMap<&'static str, BTreeMap<String, StoredContainer>>,
}

impl ConnectedStorageStore {
    fn new() -> Self {
        Self {
            loaded: BTreeMap::new(),
            spaces: BTreeMap::new(),
        }
    }

    fn space_root(ns: &str) -> PathBuf {
        crate::state::data_dir().join("connected_storage").join(ns)
    }

    fn container_dir(ns: &str, container: &str) -> PathBuf {
        Self::space_root(ns).join(hex_encode(container.as_bytes()))
    }

    fn blob_path(dir: &std::path::Path, blob: &str) -> PathBuf {
        dir.join(format!("blob_{}.bin", hex_encode(blob.as_bytes())))
    }

    fn ensure_loaded(&mut self, ns: &'static str) {
        if self.loaded.get(ns).copied().unwrap_or(false) {
            return;
        }
        self.loaded.insert(ns, true);
        let root = Self::space_root(ns);
        let entry_map = self.spaces.entry(ns).or_default();
        let Ok(rd) = std::fs::read_dir(&root) else {
            return;
        };
        for ent in rd.flatten() {
            let path = ent.path();
            if !path.is_dir() {
                continue;
            }
            let dir_name = ent.file_name().to_string_lossy().into_owned();
            let mut container_name = hex_decode(&dir_name)
                .and_then(|b| String::from_utf8(b).ok())
                .unwrap_or_default();
            let mut display_name = String::new();
            let mut last_modified = now_filetime();
            if let Ok(meta) = std::fs::read_to_string(path.join("_meta.txt")) {
                let mut lines = meta.lines();
                if let Some(l0) = lines.next() {
                    if let Some(s) = hex_decode(l0).and_then(|b| String::from_utf8(b).ok()) {
                        container_name = s;
                    }
                }
                if let Some(l1) = lines.next() {
                    if let Some(s) = hex_decode(l1).and_then(|b| String::from_utf8(b).ok()) {
                        display_name = s;
                    }
                }
                if let Some(l2) = lines.next() {
                    if let Ok(ts) = l2.trim().parse::<i64>() {
                        last_modified = ts;
                    }
                }
            }
            if container_name.is_empty() {
                continue;
            }
            let mut blobs = BTreeMap::new();
            if let Ok(brd) = std::fs::read_dir(&path) {
                for bent in brd.flatten() {
                    let bpath = bent.path();
                    if !bpath.is_file() {
                        continue;
                    }
                    let fname = bent.file_name().to_string_lossy().into_owned();
                    let Some(hex_part) = fname.strip_prefix("blob_").and_then(|s| s.strip_suffix(".bin")) else {
                        continue;
                    };
                    let Some(blob_name) = hex_decode(hex_part).and_then(|b| String::from_utf8(b).ok()) else {
                        continue;
                    };
                    if let Ok(bytes) = std::fs::read(&bpath) {
                        blobs.insert(blob_name, bytes);
                    }
                }
            }
            if !blobs.is_empty() {
                entry_map.insert(
                    container_name,
                    StoredContainer {
                        display_name,
                        last_modified,
                        blobs,
                    },
                );
            }
        }
        if !entry_map.is_empty() {
            crate::xlog_info!(
                "era_xbox: ConnectedStorage[{ns}] loaded {} container(s) from {}",
                entry_map.len(),
                root.display()
            );
        }
    }

    fn persist_meta(ns: &str, container: &str, data: &StoredContainer) {
        let dir = Self::container_dir(ns, container);
        if std::fs::create_dir_all(&dir).is_ok() {
            let meta = format!(
                "{}\n{}\n{}\n",
                hex_encode(container.as_bytes()),
                hex_encode(data.display_name.as_bytes()),
                data.last_modified
            );
            let _ = std::fs::write(dir.join("_meta.txt"), meta);
        }
    }

    fn submit_updates(
        &mut self,
        ns: &'static str,
        container: &str,
        display_name: Option<String>,
        writes: Vec<(String, Vec<u8>)>,
        deletes: Vec<String>,
    ) {
        self.ensure_loaded(ns);
        let space = self.spaces.entry(ns).or_default();
        let dir = Self::container_dir(ns, container);
        let now = now_filetime();

        let total_write_bytes: usize = writes.iter().map(|(_, v)| v.len()).sum();
        let write_count = writes.len();
        let delete_count = deletes.len();

        let entry = space.entry(container.to_string()).or_insert_with(|| StoredContainer {
            display_name: String::new(),
            last_modified: now,
            blobs: BTreeMap::new(),
        });
        if let Some(dn) = display_name {
            if !dn.is_empty() {
                entry.display_name = dn;
            }
        }
        entry.last_modified = now;

        if !writes.is_empty() {
            let _ = std::fs::create_dir_all(&dir);
        }
        for (bname, bytes) in writes {
            let _ = std::fs::write(Self::blob_path(&dir, &bname), &bytes);
            entry.blobs.insert(bname, bytes);
        }
        for bname in deletes {
            let _ = std::fs::remove_file(Self::blob_path(&dir, &bname));
            entry.blobs.remove(&bname);
        }

        if entry.blobs.is_empty() {
            space.remove(container);
            let _ = std::fs::remove_dir_all(&dir);
        } else {
            Self::persist_meta(ns, container, entry);
        }

        crate::xlog_info!(
            "era_xbox: ConnectedStorage[{ns}] SubmitUpdates('{container}'): wrote {write_count} blob(s) ({total_write_bytes} B), deleted {delete_count}"
        );
    }

    fn delete_container(&mut self, ns: &'static str, container: &str) {
        self.ensure_loaded(ns);
        if let Some(space) = self.spaces.get_mut(ns) {
            space.remove(container);
        }
        let dir = Self::container_dir(ns, container);
        let _ = std::fs::remove_dir_all(&dir);
        crate::xlog_info!("era_xbox: ConnectedStorage[{ns}] DeleteContainer('{container}')");
    }

    fn get_blobs(
        &mut self,
        ns: &'static str,
        container: &str,
        requested: &[String],
    ) -> Result<BTreeMap<String, Vec<u8>>, HRESULT> {
        self.ensure_loaded(ns);
        let Some(c) = self.spaces.get(ns).and_then(|s| s.get(container)) else {
            return Err(E_CONNECTED_STORAGE_BLOB_NOT_FOUND);
        };
        if requested.is_empty() {
            return Ok(c.blobs.clone());
        }
        let mut out = BTreeMap::new();
        for name in requested {
            let Some(bytes) = c.blobs.get(name) else {
                return Err(E_CONNECTED_STORAGE_BLOB_NOT_FOUND);
            };
            out.insert(name.clone(), bytes.clone());
        }
        Ok(out)
    }

    fn get_blob(&mut self, ns: &'static str, container: &str, blob: &str) -> Option<Vec<u8>> {
        self.ensure_loaded(ns);
        self.spaces
            .get(ns)
            .and_then(|s| s.get(container))
            .and_then(|c| c.blobs.get(blob))
            .cloned()
    }

    fn list_containers(&mut self, ns: &'static str, prefix: &str) -> Vec<(String, u64, String, i64)> {
        self.ensure_loaded(ns);
        let Some(space) = self.spaces.get(ns) else {
            return Vec::new();
        };
        space
            .iter()
            .filter(|(name, _)| prefix.is_empty() || name.starts_with(prefix))
            .map(|(name, c)| {
                let total: u64 = c.blobs.values().map(|v| v.len() as u64).sum();
                (name.clone(), total, c.display_name.clone(), c.last_modified)
            })
            .collect()
    }

    fn list_blobs(&mut self, ns: &'static str, container: &str, prefix: &str) -> Vec<(String, u32)> {
        self.ensure_loaded(ns);
        let Some(c) = self.spaces.get(ns).and_then(|s| s.get(container)) else {
            return Vec::new();
        };
        c.blobs
            .iter()
            .filter(|(name, _)| prefix.is_empty() || name.starts_with(prefix))
            .map(|(name, v)| (name.clone(), v.len() as u32))
            .collect()
    }

    fn used_bytes(&mut self, ns: &'static str) -> i64 {
        self.ensure_loaded(ns);
        self.spaces
            .get(ns)
            .map(|space| {
                space
                    .values()
                    .flat_map(|c| c.blobs.values())
                    .map(|v| v.len() as i64)
                    .sum()
            })
            .unwrap_or(0)
    }
}

fn storage_store() -> &'static Mutex<ConnectedStorageStore> {
    static STORE: OnceLock<Mutex<ConnectedStorageStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(ConnectedStorageStore::new()))
}

unsafe fn com_release(p: *mut c_void) {
    if !p.is_null() {
        let vtbl = *(p as *const *const usize);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        rel(p);
    }
}

unsafe fn com_qi(p: *mut c_void, riid: &Guid) -> *mut c_void {
    if p.is_null() {
        return ptr::null_mut();
    }
    let mut out: *mut c_void = ptr::null_mut();
    let vtbl = *(p as *const *const usize);
    let qi: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(0));
    if qi(p, riid as *const Guid, &mut out) >= 0 {
        out
    } else {
        ptr::null_mut()
    }
}

// --- IBuffer + IBufferByteAccess dual-vtable COM object ---

#[repr(C)]
struct BufferObj {
    vtbl_buf: *const [usize; 16],
    vtbl_access: *const [usize; 8],
    refs: AtomicU32,
    data: Vec<u8>,
    len: AtomicU32,
    ftm: AtomicUsize,
}

unsafe fn new_buffer_obj(data: Vec<u8>) -> *mut c_void {
    let len = data.len() as u32;
    Box::into_raw(Box::new(BufferObj {
        vtbl_buf: buffer_vtbl(),
        vtbl_access: buffer_access_vtbl(),
        refs: AtomicU32::new(1),
        data,
        len: AtomicU32::new(len),
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}

unsafe fn buf_from_access(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(BufferObj, vtbl_access)) as *mut c_void
}

unsafe extern "system" fn buf_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut BufferObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    buf_add_ref(this);
    if g == IID_IBUFFER_BYTE_ACCESS {
        *ppv = &mut (*obj).vtbl_access as *mut *const [usize; 8] as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn buf_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut BufferObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn buf_release(this: *mut c_void) -> u32 {
    let obj = this as *mut BufferObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        ftm_drop(&(*obj).ftm);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn buf_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() { *s = make_hstring("Windows.Storage.Streams.Buffer"); }
    S_OK
}
unsafe extern "system" fn buf_get_capacity(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const BufferObj)).data.len() as u32; }
    S_OK
}
unsafe extern "system" fn buf_get_length(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const BufferObj)).len.load(Ordering::Relaxed); }
    S_OK
}
unsafe extern "system" fn buf_put_length(this: *mut c_void, val: u32) -> HRESULT {
    let obj = &*(this as *const BufferObj);
    let cap = obj.data.len() as u32;
    if val > cap {
        return E_BOUNDS;
    }
    obj.len.store(val, Ordering::Relaxed);
    S_OK
}
unsafe extern "system" fn buf_access_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    buf_qi(buf_from_access(this), riid, ppv)
}
unsafe extern "system" fn buf_access_add_ref(this: *mut c_void) -> u32 {
    buf_add_ref(buf_from_access(this))
}
unsafe extern "system" fn buf_access_release(this: *mut c_void) -> u32 {
    buf_release(buf_from_access(this))
}
unsafe extern "system" fn buf_access_buffer(this: *mut c_void, out: *mut *mut u8) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = buf_from_access(this) as *mut BufferObj;
    *out = (*obj).data.as_mut_ptr();
    S_OK
}

fn buffer_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = buf_qi as usize; s[1] = buf_add_ref as usize; s[2] = buf_release as usize;
        s[3] = stub_get_iids as usize; s[4] = buf_class_name as usize; s[5] = stub_get_trust as usize;
        // IBuffer: 6=get_Capacity, 7=get_Length, 8=put_Length
        s[6] = buf_get_capacity as usize;
        s[7] = buf_get_length as usize;
        s[8] = buf_put_length as usize;
        s
    })
}
fn buffer_access_vtbl() -> &'static [usize; 8] {
    static V: OnceLock<[usize; 8]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 8];
        // IBufferByteAccess inherits IUnknown (NOT IInspectable): slot 3 = Buffer(**uint8)
        s[0] = buf_access_qi as usize;
        s[1] = buf_access_add_ref as usize;
        s[2] = buf_access_release as usize;
        s[3] = buf_access_buffer as usize;
        s
    })
}

// --- IKeyValuePair<String, IBuffer>, IIterator, IMapView<String, IBuffer> ---

#[repr(C)]
struct KeyValuePairObj {
    vtbl: *const [usize; 16],
    refs: AtomicU32,
    key: String,
    data: Vec<u8>,
    ftm: AtomicUsize,
}

unsafe fn new_kvp_obj(key: String, data: Vec<u8>) -> *mut c_void {
    Box::into_raw(Box::new(KeyValuePairObj {
        vtbl: kvp_vtbl(),
        refs: AtomicU32::new(1),
        key,
        data,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe extern "system" fn kvp_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const KeyValuePairObj)).ftm, riid, ppv);
    }
    kvp_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn kvp_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut KeyValuePairObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn kvp_release(this: *mut c_void) -> u32 {
    let obj = this as *mut KeyValuePairObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn kvp_get_key(this: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring(&(*(this as *const KeyValuePairObj)).key); }
    S_OK
}
unsafe extern "system" fn kvp_get_value(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_buffer_obj((*(this as *const KeyValuePairObj)).data.clone());
    }
    S_OK
}
fn kvp_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = kvp_qi as usize; s[1] = kvp_add_ref as usize; s[2] = kvp_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = kvp_get_key as usize;
        s[7] = kvp_get_value as usize;
        s
    })
}

#[repr(C)]
struct MapIteratorObj {
    vtbl: *const [usize; 16],
    refs: AtomicU32,
    entries: Vec<(String, Vec<u8>)>,
    idx: AtomicUsize,
    ftm: AtomicUsize,
}

unsafe fn new_map_iterator(entries: Vec<(String, Vec<u8>)>) -> *mut c_void {
    Box::into_raw(Box::new(MapIteratorObj {
        vtbl: map_iterator_vtbl(),
        refs: AtomicU32::new(1),
        entries,
        idx: AtomicUsize::new(0),
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe extern "system" fn miter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const MapIteratorObj)).ftm, riid, ppv);
    }
    miter_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn miter_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut MapIteratorObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn miter_release(this: *mut c_void) -> u32 {
    let obj = this as *mut MapIteratorObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn miter_current(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const MapIteratorObj);
    let i = obj.idx.load(Ordering::Relaxed);
    let Some((k, v)) = obj.entries.get(i) else {
        *out = ptr::null_mut();
        return E_BOUNDS;
    };
    *out = new_kvp_obj(k.clone(), v.clone());
    S_OK
}
unsafe extern "system" fn miter_has_current(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const MapIteratorObj);
    if !out.is_null() {
        *out = (obj.idx.load(Ordering::Relaxed) < obj.entries.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn miter_move_next(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const MapIteratorObj);
    let cur = obj.idx.load(Ordering::Relaxed);
    let next = (cur + 1).min(obj.entries.len());
    obj.idx.store(next, Ordering::Relaxed);
    if !out.is_null() {
        *out = (next < obj.entries.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn miter_get_many(
    this: *mut c_void,
    cap: u32,
    out: *mut *mut c_void,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const MapIteratorObj);
    let mut cur = obj.idx.load(Ordering::Relaxed);
    let mut n = 0u32;
    if !out.is_null() {
        while n < cap && cur < obj.entries.len() {
            let (k, v) = &obj.entries[cur];
            *out.add(n as usize) = new_kvp_obj(k.clone(), v.clone());
            cur += 1;
            n += 1;
        }
        obj.idx.store(cur, Ordering::Relaxed);
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
fn map_iterator_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = miter_qi as usize; s[1] = miter_add_ref as usize; s[2] = miter_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = miter_current as usize;
        s[7] = miter_has_current as usize;
        s[8] = miter_move_next as usize;
        s[9] = miter_get_many as usize;
        s
    })
}

#[repr(C)]
struct MapViewObj {
    vtbl: *const [usize; 40],
    vtbl_iter: *const [usize; 40],
    refs: AtomicU32,
    entries: BTreeMap<String, Vec<u8>>,
    ftm: AtomicUsize,
}

unsafe fn new_map_view(entries: BTreeMap<String, Vec<u8>>) -> *mut c_void {
    Box::into_raw(Box::new(MapViewObj {
        vtbl: map_view_vtbl(),
        vtbl_iter: map_view_iter_vtbl(),
        refs: AtomicU32::new(1),
        entries,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe fn mv_from_iter(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(MapViewObj, vtbl_iter)) as *mut c_void
}
unsafe extern "system" fn mv_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut MapViewObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    mv_add_ref(this);
    if g == IID_IITERABLE_MAP_STRING_BUFFER {
        *ppv = &mut (*obj).vtbl_iter as *mut *const [usize; 40] as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn mv_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut MapViewObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn mv_release(this: *mut c_void) -> u32 {
    let obj = this as *mut MapViewObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn mv_iter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    mv_qi(mv_from_iter(this), riid, ppv)
}
unsafe extern "system" fn mv_iter_add_ref(this: *mut c_void) -> u32 {
    mv_add_ref(mv_from_iter(this))
}
unsafe extern "system" fn mv_iter_release(this: *mut c_void) -> u32 {
    mv_release(mv_from_iter(this))
}
unsafe extern "system" fn mv_first(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(mv_from_iter(this) as *const MapViewObj);
    if !out.is_null() {
        let items: Vec<(String, Vec<u8>)> = obj.entries.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        *out = new_map_iterator(items);
    }
    S_OK
}
unsafe extern "system" fn mv_lookup(this: *mut c_void, key: HString, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const MapViewObj);
    let k = hstring_to_string(key);
    if let Some(bytes) = obj.entries.get(&k) {
        *out = new_buffer_obj(bytes.clone());
    } else {
        // Xbox One ConnectedStorage IMapView::Lookup returns S_OK + NULL for missing blobs;
        // Storage.dll checks `if (buf == nullptr) return 0` without catching E_BOUNDS.
        *out = ptr::null_mut();
    }
    S_OK
}
unsafe extern "system" fn mv_size(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const MapViewObj)).entries.len() as u32; }
    S_OK
}
unsafe extern "system" fn mv_has_key(this: *mut c_void, key: HString, out: *mut u8) -> HRESULT {
    if !out.is_null() {
        let k = hstring_to_string(key);
        *out = (*(this as *const MapViewObj)).entries.contains_key(&k) as u8;
    }
    S_OK
}
unsafe extern "system" fn mv_split(_: *mut c_void, a: *mut *mut c_void, b: *mut *mut c_void) -> HRESULT {
    if !a.is_null() { *a = ptr::null_mut(); }
    if !b.is_null() { *b = ptr::null_mut(); }
    S_OK
}
fn map_view_iter_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = mv_iter_qi as usize; s[1] = mv_iter_add_ref as usize; s[2] = mv_iter_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = mv_first as usize;
        s
    })
}
fn map_view_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = mv_qi as usize; s[1] = mv_add_ref as usize; s[2] = mv_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IMapView: 6=Lookup, 7=get_Size, 8=HasKey, 9=Split
        s[6] = mv_lookup as usize;
        s[7] = mv_size as usize;
        s[8] = mv_has_key as usize;
        s[9] = mv_split as usize;
        s
    })
}

// --- Value-struct IVectorView<ContainerInfo>, IVectorView<ContainerInfo2>, IVectorView<BlobInfo> ---

#[repr(C)]
struct ContainerInfo {
    name: HString,
    total_size: u64,
}
const _: () = assert!(std::mem::size_of::<ContainerInfo>() == 16);

#[repr(C)]
struct ContainerInfo2 {
    name: HString,
    total_size: u64,
    display_name: HString,
    last_modified_time: i64,
    needs_sync: u8,
    _pad: [u8; 7],
}
const _: () = assert!(std::mem::size_of::<ContainerInfo2>() == 40);

#[repr(C)]
struct BlobInfo {
    name: HString,
    size: u32,
    _pad: u32,
}
const _: () = assert!(std::mem::size_of::<BlobInfo>() == 16);

#[repr(C)]
struct ContainerInfoIteratorObj {
    vtbl: *const [usize; 16],
    refs: AtomicU32,
    items: Vec<(String, u64, String, i64)>,
    idx: AtomicUsize,
    ftm: AtomicUsize,
}

unsafe fn new_container_info_iterator(
    items: Vec<(String, u64, String, i64)>,
    v2: bool,
) -> *mut c_void {
    Box::into_raw(Box::new(ContainerInfoIteratorObj {
        vtbl: if v2 {
            container_info2_iterator_vtbl()
        } else {
            container_info_iterator_vtbl()
        },
        refs: AtomicU32::new(1),
        items,
        idx: AtomicUsize::new(0),
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe extern "system" fn citer_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const ContainerInfoIteratorObj)).ftm, riid, ppv);
    }
    citer_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn citer_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut ContainerInfoIteratorObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn citer_release(this: *mut c_void) -> u32 {
    let obj = this as *mut ContainerInfoIteratorObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn citer_has_current(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const ContainerInfoIteratorObj);
    if !out.is_null() {
        *out = (obj.idx.load(Ordering::Relaxed) < obj.items.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn citer_move_next(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const ContainerInfoIteratorObj);
    let cur = obj.idx.load(Ordering::Relaxed);
    let next = (cur + 1).min(obj.items.len());
    obj.idx.store(next, Ordering::Relaxed);
    if !out.is_null() {
        *out = (next < obj.items.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn citer1_current(this: *mut c_void, out: *mut ContainerInfo) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const ContainerInfoIteratorObj);
    let i = obj.idx.load(Ordering::Relaxed);
    let Some((name, total, _, _)) = obj.items.get(i) else { return E_BOUNDS; };
    *out = ContainerInfo { name: make_hstring(name), total_size: *total };
    S_OK
}
unsafe extern "system" fn citer1_get_many(
    this: *mut c_void,
    cap: u32,
    out: *mut ContainerInfo,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const ContainerInfoIteratorObj);
    let mut cur = obj.idx.load(Ordering::Relaxed);
    let mut n = 0u32;
    if !out.is_null() {
        while n < cap && cur < obj.items.len() {
            let (name, total, _, _) = &obj.items[cur];
            *out.add(n as usize) = ContainerInfo { name: make_hstring(name), total_size: *total };
            cur += 1;
            n += 1;
        }
        obj.idx.store(cur, Ordering::Relaxed);
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
unsafe extern "system" fn citer2_current(this: *mut c_void, out: *mut ContainerInfo2) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const ContainerInfoIteratorObj);
    let i = obj.idx.load(Ordering::Relaxed);
    let Some((name, total, disp, mtime)) = obj.items.get(i) else { return E_BOUNDS; };
    *out = ContainerInfo2 {
        name: make_hstring(name),
        total_size: *total,
        display_name: make_hstring(disp),
        last_modified_time: *mtime,
        needs_sync: 0,
        _pad: [0; 7],
    };
    S_OK
}
unsafe extern "system" fn citer2_get_many(
    this: *mut c_void,
    cap: u32,
    out: *mut ContainerInfo2,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const ContainerInfoIteratorObj);
    let mut cur = obj.idx.load(Ordering::Relaxed);
    let mut n = 0u32;
    if !out.is_null() {
        while n < cap && cur < obj.items.len() {
            let (name, total, disp, mtime) = &obj.items[cur];
            *out.add(n as usize) = ContainerInfo2 {
                name: make_hstring(name),
                total_size: *total,
                display_name: make_hstring(disp),
                last_modified_time: *mtime,
                needs_sync: 0,
                _pad: [0; 7],
            };
            cur += 1;
            n += 1;
        }
        obj.idx.store(cur, Ordering::Relaxed);
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
fn container_info_iterator_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = citer_qi as usize; s[1] = citer_add_ref as usize; s[2] = citer_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = citer1_current as usize;
        s[7] = citer_has_current as usize;
        s[8] = citer_move_next as usize;
        s[9] = citer1_get_many as usize;
        s
    })
}
fn container_info2_iterator_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = citer_qi as usize; s[1] = citer_add_ref as usize; s[2] = citer_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = citer2_current as usize;
        s[7] = citer_has_current as usize;
        s[8] = citer_move_next as usize;
        s[9] = citer2_get_many as usize;
        s
    })
}

#[repr(C)]
struct ContainerInfoViewObj {
    vtbl: *const [usize; 16],
    vtbl_iter: *const [usize; 16],
    refs: AtomicU32,
    items: Vec<(String, u64, String, i64)>,
    ftm: AtomicUsize,
}

unsafe fn new_container_info_view(items: Vec<(String, u64, String, i64)>, v2: bool) -> *mut c_void {
    Box::into_raw(Box::new(ContainerInfoViewObj {
        vtbl: if v2 { container_info2_view_vtbl() } else { container_info_view_vtbl() },
        vtbl_iter: if v2 { container_info2_view_iter_vtbl() } else { container_info_view_iter_vtbl() },
        refs: AtomicU32::new(1),
        items,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe fn civ_from_iter(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(ContainerInfoViewObj, vtbl_iter)) as *mut c_void
}
unsafe extern "system" fn civ_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut ContainerInfoViewObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    civ_add_ref(this);
    if g == IID_IITERABLE_CONTAINER_INFO
        || g == IID_IITERABLE_CONTAINER_INFO_U8
        || g == IID_IITERABLE_CONTAINER_INFO2
        || g == IID_IITERABLE_CONTAINER_INFO2_U4
    {
        *ppv = &mut (*obj).vtbl_iter as *mut *const [usize; 16] as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn civ_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut ContainerInfoViewObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn civ_release(this: *mut c_void) -> u32 {
    let obj = this as *mut ContainerInfoViewObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn civ_iter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    civ_qi(civ_from_iter(this), riid, ppv)
}
unsafe extern "system" fn civ_iter_add_ref(this: *mut c_void) -> u32 {
    civ_add_ref(civ_from_iter(this))
}
unsafe extern "system" fn civ_iter_release(this: *mut c_void) -> u32 {
    civ_release(civ_from_iter(this))
}
unsafe extern "system" fn civ1_first(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(civ_from_iter(this) as *const ContainerInfoViewObj);
    *out = new_container_info_iterator(obj.items.clone(), false);
    S_OK
}
unsafe extern "system" fn civ2_first(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(civ_from_iter(this) as *const ContainerInfoViewObj);
    *out = new_container_info_iterator(obj.items.clone(), true);
    S_OK
}
fn container_info_view_iter_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = civ_iter_qi as usize; s[1] = civ_iter_add_ref as usize; s[2] = civ_iter_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = civ1_first as usize;
        s
    })
}
fn container_info2_view_iter_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = civ_iter_qi as usize; s[1] = civ_iter_add_ref as usize; s[2] = civ_iter_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = civ2_first as usize;
        s
    })
}
unsafe extern "system" fn civ_size(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const ContainerInfoViewObj)).items.len() as u32; }
    S_OK
}
unsafe extern "system" fn civ_index_of(_: *mut c_void, _: usize, idx: *mut u32, found: *mut u8) -> HRESULT {
    if !idx.is_null() { *idx = 0; }
    if !found.is_null() { *found = 0; }
    S_OK
}
unsafe extern "system" fn civ1_get_at(this: *mut c_void, idx: u32, out: *mut ContainerInfo) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const ContainerInfoViewObj);
    let Some((name, total, _, _)) = obj.items.get(idx as usize) else { return E_BOUNDS; };
    *out = ContainerInfo { name: make_hstring(name), total_size: *total };
    S_OK
}
unsafe extern "system" fn civ1_get_many(
    this: *mut c_void,
    start: u32,
    cap: u32,
    out: *mut ContainerInfo,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const ContainerInfoViewObj);
    let mut n = 0u32;
    if !out.is_null() {
        for i in 0..cap {
            let Some((name, total, _, _)) = obj.items.get((start + i) as usize) else { break; };
            *out.add(i as usize) = ContainerInfo { name: make_hstring(name), total_size: *total };
            n += 1;
        }
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
unsafe extern "system" fn civ2_get_at(this: *mut c_void, idx: u32, out: *mut ContainerInfo2) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const ContainerInfoViewObj);
    let Some((name, total, disp, mtime)) = obj.items.get(idx as usize) else { return E_BOUNDS; };
    *out = ContainerInfo2 {
        name: make_hstring(name),
        total_size: *total,
        display_name: make_hstring(disp),
        last_modified_time: *mtime,
        needs_sync: 0,
        _pad: [0; 7],
    };
    S_OK
}
unsafe extern "system" fn civ2_get_many(
    this: *mut c_void,
    start: u32,
    cap: u32,
    out: *mut ContainerInfo2,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const ContainerInfoViewObj);
    let mut n = 0u32;
    if !out.is_null() {
        for i in 0..cap {
            let Some((name, total, disp, mtime)) = obj.items.get((start + i) as usize) else { break; };
            *out.add(i as usize) = ContainerInfo2 {
                name: make_hstring(name),
                total_size: *total,
                display_name: make_hstring(disp),
                last_modified_time: *mtime,
                needs_sync: 0,
                _pad: [0; 7],
            };
            n += 1;
        }
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
fn container_info_view_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = civ_qi as usize; s[1] = civ_add_ref as usize; s[2] = civ_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = civ1_get_at as usize;
        s[7] = civ_size as usize;
        s[8] = civ_index_of as usize;
        s[9] = civ1_get_many as usize;
        s
    })
}
fn container_info2_view_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = civ_qi as usize; s[1] = civ_add_ref as usize; s[2] = civ_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = civ2_get_at as usize;
        s[7] = civ_size as usize;
        s[8] = civ_index_of as usize;
        s[9] = civ2_get_many as usize;
        s
    })
}

#[repr(C)]
struct BlobInfoIteratorObj {
    vtbl: *const [usize; 16],
    refs: AtomicU32,
    items: Vec<(String, u32)>,
    idx: AtomicUsize,
    ftm: AtomicUsize,
}

unsafe fn new_blob_info_iterator(items: Vec<(String, u32)>) -> *mut c_void {
    Box::into_raw(Box::new(BlobInfoIteratorObj {
        vtbl: blob_info_iterator_vtbl(),
        refs: AtomicU32::new(1),
        items,
        idx: AtomicUsize::new(0),
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe extern "system" fn biter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const BlobInfoIteratorObj)).ftm, riid, ppv);
    }
    biter_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn biter_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut BlobInfoIteratorObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn biter_release(this: *mut c_void) -> u32 {
    let obj = this as *mut BlobInfoIteratorObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn biter_current(this: *mut c_void, out: *mut BlobInfo) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const BlobInfoIteratorObj);
    let i = obj.idx.load(Ordering::Relaxed);
    let Some((name, size)) = obj.items.get(i) else { return E_BOUNDS; };
    *out = BlobInfo { name: make_hstring(name), size: *size, _pad: 0 };
    S_OK
}
unsafe extern "system" fn biter_has_current(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const BlobInfoIteratorObj);
    if !out.is_null() {
        *out = (obj.idx.load(Ordering::Relaxed) < obj.items.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn biter_move_next(this: *mut c_void, out: *mut u8) -> HRESULT {
    let obj = &*(this as *const BlobInfoIteratorObj);
    let cur = obj.idx.load(Ordering::Relaxed);
    let next = (cur + 1).min(obj.items.len());
    obj.idx.store(next, Ordering::Relaxed);
    if !out.is_null() {
        *out = (next < obj.items.len()) as u8;
    }
    S_OK
}
unsafe extern "system" fn biter_get_many(
    this: *mut c_void,
    cap: u32,
    out: *mut BlobInfo,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const BlobInfoIteratorObj);
    let mut cur = obj.idx.load(Ordering::Relaxed);
    let mut n = 0u32;
    if !out.is_null() {
        while n < cap && cur < obj.items.len() {
            let (name, size) = &obj.items[cur];
            *out.add(n as usize) = BlobInfo { name: make_hstring(name), size: *size, _pad: 0 };
            cur += 1;
            n += 1;
        }
        obj.idx.store(cur, Ordering::Relaxed);
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
fn blob_info_iterator_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = biter_qi as usize; s[1] = biter_add_ref as usize; s[2] = biter_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = biter_current as usize;
        s[7] = biter_has_current as usize;
        s[8] = biter_move_next as usize;
        s[9] = biter_get_many as usize;
        s
    })
}

#[repr(C)]
struct BlobInfoViewObj {
    vtbl: *const [usize; 16],
    vtbl_iter: *const [usize; 16],
    refs: AtomicU32,
    items: Vec<(String, u32)>,
    ftm: AtomicUsize,
}

unsafe fn new_blob_info_view(items: Vec<(String, u32)>) -> *mut c_void {
    Box::into_raw(Box::new(BlobInfoViewObj {
        vtbl: blob_info_view_vtbl(),
        vtbl_iter: blob_info_view_iter_vtbl(),
        refs: AtomicU32::new(1),
        items,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe fn biv_from_iter(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(BlobInfoViewObj, vtbl_iter)) as *mut c_void
}
unsafe extern "system" fn biv_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut BlobInfoViewObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    biv_add_ref(this);
    if g == IID_IITERABLE_BLOB_INFO || g == IID_IITERABLE_BLOB_INFO_U8 {
        *ppv = &mut (*obj).vtbl_iter as *mut *const [usize; 16] as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn biv_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut BlobInfoViewObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn biv_release(this: *mut c_void) -> u32 {
    let obj = this as *mut BlobInfoViewObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn biv_iter_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    biv_qi(biv_from_iter(this), riid, ppv)
}
unsafe extern "system" fn biv_iter_add_ref(this: *mut c_void) -> u32 {
    biv_add_ref(biv_from_iter(this))
}
unsafe extern "system" fn biv_iter_release(this: *mut c_void) -> u32 {
    biv_release(biv_from_iter(this))
}
unsafe extern "system" fn biv_first(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(biv_from_iter(this) as *const BlobInfoViewObj);
    *out = new_blob_info_iterator(obj.items.clone());
    S_OK
}
fn blob_info_view_iter_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = biv_iter_qi as usize; s[1] = biv_iter_add_ref as usize; s[2] = biv_iter_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = biv_first as usize;
        s
    })
}
unsafe extern "system" fn biv_size(this: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = (*(this as *const BlobInfoViewObj)).items.len() as u32; }
    S_OK
}
unsafe extern "system" fn biv_get_at(this: *mut c_void, idx: u32, out: *mut BlobInfo) -> HRESULT {
    if out.is_null() { return E_POINTER; }
    let obj = &*(this as *const BlobInfoViewObj);
    let Some((name, size)) = obj.items.get(idx as usize) else { return E_BOUNDS; };
    *out = BlobInfo { name: make_hstring(name), size: *size, _pad: 0 };
    S_OK
}
unsafe extern "system" fn biv_get_many(
    this: *mut c_void,
    start: u32,
    cap: u32,
    out: *mut BlobInfo,
    actual: *mut u32,
) -> HRESULT {
    let obj = &*(this as *const BlobInfoViewObj);
    let mut n = 0u32;
    if !out.is_null() {
        for i in 0..cap {
            let Some((name, size)) = obj.items.get((start + i) as usize) else { break; };
            *out.add(i as usize) = BlobInfo { name: make_hstring(name), size: *size, _pad: 0 };
            n += 1;
        }
    }
    if !actual.is_null() { *actual = n; }
    S_OK
}
fn blob_info_view_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = biv_qi as usize; s[1] = biv_add_ref as usize; s[2] = biv_release as usize;
        s[3] = stub_get_iids as usize; s[4] = vv_class_name as usize; s[5] = stub_get_trust as usize;
        s[6] = biv_get_at as usize;
        s[7] = biv_size as usize;
        s[8] = civ_index_of as usize;
        s[9] = biv_get_many as usize;
        s
    })
}

// --- Helpers to read caller's IIterable<String> and IMapView<String, IBuffer> ---

unsafe fn read_iterable_strings(ptr_in: *mut c_void) -> Vec<String> {
    let mut out = Vec::new();
    if ptr_in.is_null() {
        return out;
    }
    let qi_iter = com_qi(ptr_in, &IID_IITERABLE_HSTRING);
    let iterable = if !qi_iter.is_null() { qi_iter } else { ptr_in };
    let vtbl = *(iterable as *const *const usize);
    let first: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(6));
    let mut iter: *mut c_void = ptr::null_mut();
    if first(iterable, &mut iter) >= 0 && !iter.is_null() {
        let ivtbl = *(iter as *const *const usize);
        let get_current: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT =
            std::mem::transmute(*ivtbl.add(6));
        let get_has_current: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
            std::mem::transmute(*ivtbl.add(7));
        let move_next: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
            std::mem::transmute(*ivtbl.add(8));
        loop {
            let mut has: u8 = 0;
            if get_has_current(iter, &mut has) < 0 || has == 0 {
                break;
            }
            let mut hstr: HString = ptr::null_mut();
            if get_current(iter, &mut hstr) >= 0 {
                out.push(hstring_to_string(hstr));
                delete_hstring(hstr);
            }
            let mut moved: u8 = 0;
            if move_next(iter, &mut moved) < 0 || moved == 0 {
                break;
            }
        }
        com_release(iter);
    }
    if !qi_iter.is_null() {
        com_release(qi_iter);
    }
    out
}

unsafe fn read_ibuffer_bytes(ibuf: *mut c_void) -> Option<Vec<u8>> {
    if ibuf.is_null() {
        return None;
    }
    let vtbl = *(ibuf as *const *const usize);
    let get_length: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
        std::mem::transmute(*vtbl.add(7));
    let mut len: u32 = 0;
    if get_length(ibuf, &mut len) < 0 {
        return None;
    }
    if len == 0 {
        return Some(Vec::new());
    }
    let access = com_qi(ibuf, &IID_IBUFFER_BYTE_ACCESS);
    if access.is_null() {
        return None;
    }
    let avtbl = *(access as *const *const usize);
    let get_buf: unsafe extern "system" fn(*mut c_void, *mut *mut u8) -> HRESULT =
        std::mem::transmute(*avtbl.add(3));
    let mut data_ptr: *mut u8 = ptr::null_mut();
    let res = if get_buf(access, &mut data_ptr) >= 0 && !data_ptr.is_null() {
        Some(std::slice::from_raw_parts(data_ptr, len as usize).to_vec())
    } else {
        None
    };
    com_release(access);
    res
}

unsafe fn write_ibuffer_bytes(ibuf: *mut c_void, bytes: &[u8]) -> HRESULT {
    if ibuf.is_null() {
        return E_POINTER;
    }
    let vtbl = *(ibuf as *const *const usize);
    let get_capacity: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
        std::mem::transmute(*vtbl.add(6));
    let put_length: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT =
        std::mem::transmute(*vtbl.add(8));
    let mut cap: u32 = 0;
    let hr = get_capacity(ibuf, &mut cap);
    if hr < 0 {
        return hr;
    }
    if bytes.len() > cap as usize {
        return E_CONNECTED_STORAGE_PROVIDED_BUFFER_TOO_SMALL;
    }
    if !bytes.is_empty() {
        let access = com_qi(ibuf, &IID_IBUFFER_BYTE_ACCESS);
        if access.is_null() {
            return E_NOINTERFACE;
        }
        let avtbl = *(access as *const *const usize);
        let get_buf: unsafe extern "system" fn(*mut c_void, *mut *mut u8) -> HRESULT =
            std::mem::transmute(*avtbl.add(3));
        let mut dst: *mut u8 = ptr::null_mut();
        let hr = get_buf(access, &mut dst);
        if hr >= 0 && !dst.is_null() {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        com_release(access);
        if hr < 0 {
            return hr;
        }
    }
    put_length(ibuf, bytes.len() as u32)
}

unsafe fn read_map_view_buffers(map_ptr: *mut c_void) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    if map_ptr.is_null() {
        return out;
    }
    let iterable = com_qi(map_ptr, &IID_IITERABLE_MAP_STRING_BUFFER);
    if iterable.is_null() {
        return out;
    }
    let vtbl = *(iterable as *const *const usize);
    let first: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(6));
    let mut iter: *mut c_void = ptr::null_mut();
    if first(iterable, &mut iter) >= 0 && !iter.is_null() {
        let ivtbl = *(iter as *const *const usize);
        let get_current: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(*ivtbl.add(6));
        let get_has_current: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
            std::mem::transmute(*ivtbl.add(7));
        let move_next: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
            std::mem::transmute(*ivtbl.add(8));
        loop {
            let mut has: u8 = 0;
            if get_has_current(iter, &mut has) < 0 || has == 0 {
                break;
            }
            let mut kvp: *mut c_void = ptr::null_mut();
            if get_current(iter, &mut kvp) >= 0 && !kvp.is_null() {
                let kvtbl = *(kvp as *const *const usize);
                let get_key: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT =
                    std::mem::transmute(*kvtbl.add(6));
                let get_val: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
                    std::mem::transmute(*kvtbl.add(7));
                let mut hkey: HString = ptr::null_mut();
                let mut ibuf: *mut c_void = ptr::null_mut();
                if get_key(kvp, &mut hkey) >= 0 {
                    let key = hstring_to_string(hkey);
                    delete_hstring(hkey);
                    if get_val(kvp, &mut ibuf) >= 0 && !ibuf.is_null() {
                        if let Some(bytes) = read_ibuffer_bytes(ibuf) {
                            out.push((key, bytes));
                        }
                        com_release(ibuf);
                    }
                }
                com_release(kvp);
            }
            let mut moved: u8 = 0;
            if move_next(iter, &mut moved) < 0 || moved == 0 {
                break;
            }
        }
        com_release(iter);
    }
    com_release(iterable);
    out
}

unsafe fn fill_map_view_buffers(
    ns: &'static str,
    container: &str,
    map_ptr: *mut c_void,
) -> HRESULT {
    if map_ptr.is_null() {
        return S_OK;
    }
    let iterable = com_qi(map_ptr, &IID_IITERABLE_MAP_STRING_BUFFER);
    if iterable.is_null() {
        return E_NOINTERFACE;
    }
    let vtbl = *(iterable as *const *const usize);
    let first: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(*vtbl.add(6));
    let mut iter: *mut c_void = ptr::null_mut();
    let mut result_hr = S_OK;
    if first(iterable, &mut iter) >= 0 && !iter.is_null() {
        let ivtbl = *(iter as *const *const usize);
        let get_current: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(*ivtbl.add(6));
        let get_has_current: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
            std::mem::transmute(*ivtbl.add(7));
        let move_next: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
            std::mem::transmute(*ivtbl.add(8));
        let mut store = storage_store().lock().unwrap();
        loop {
            let mut has: u8 = 0;
            if get_has_current(iter, &mut has) < 0 || has == 0 {
                break;
            }
            let mut kvp: *mut c_void = ptr::null_mut();
            if get_current(iter, &mut kvp) >= 0 && !kvp.is_null() {
                let kvtbl = *(kvp as *const *const usize);
                let get_key: unsafe extern "system" fn(*mut c_void, *mut HString) -> HRESULT =
                    std::mem::transmute(*kvtbl.add(6));
                let get_val: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
                    std::mem::transmute(*kvtbl.add(7));
                let mut hkey: HString = ptr::null_mut();
                let mut ibuf: *mut c_void = ptr::null_mut();
                if get_key(kvp, &mut hkey) >= 0 {
                    let key = hstring_to_string(hkey);
                    delete_hstring(hkey);
                    if get_val(kvp, &mut ibuf) >= 0 && !ibuf.is_null() {
                        match store.get_blob(ns, container, &key) {
                            Some(bytes) => {
                                let hr = write_ibuffer_bytes(ibuf, &bytes);
                                if hr < 0 {
                                    result_hr = hr;
                                }
                            }
                            None => {
                                result_hr = E_CONNECTED_STORAGE_BLOB_NOT_FOUND;
                            }
                        }
                        com_release(ibuf);
                    }
                }
                com_release(kvp);
            }
            if result_hr < 0 {
                break;
            }
            let mut moved: u8 = 0;
            if move_next(iter, &mut moved) < 0 || moved == 0 {
                break;
            }
        }
        com_release(iter);
    }
    com_release(iterable);
    result_hr
}

// --- ConnectedStorageSpace, ConnectedStorageContainer, StorageQueryResult ---

#[repr(C)]
struct ConnectedStorageSpaceObj {
    vtbl: *const [usize; 40],
    vtbl2: *const [usize; 40],
    ns: &'static str,
    max_quota: i64,
    ftm: AtomicUsize,
}

#[repr(C)]
struct ConnectedStorageContainerObj {
    vtbl: *const [usize; 40],
    vtbl2: *const [usize; 40],
    refs: AtomicU32,
    space: *mut ConnectedStorageSpaceObj,
    ns: &'static str,
    name: String,
    ftm: AtomicUsize,
}

enum StorageQueryKind {
    Containers { ns: &'static str, prefix: String },
    Blobs { ns: &'static str, container: String, prefix: String },
}

#[repr(C)]
struct StorageQueryResultObj {
    vtbl: *const [usize; 40],
    vtbl2: *const [usize; 40],
    refs: AtomicU32,
    kind: StorageQueryKind,
    ftm: AtomicUsize,
}

unsafe fn user_storage_space() -> *mut c_void {
    static OBJ: OnceLock<usize> = OnceLock::new();
    *OBJ.get_or_init(|| {
        Box::into_raw(Box::new(ConnectedStorageSpaceObj {
            vtbl: connected_storage_space_vtbl(),
            vtbl2: connected_storage_space2_vtbl(),
            ns: "user",
            max_quota: USER_STORAGE_MAX_QUOTA,
            ftm: AtomicUsize::new(0),
        })) as usize
    }) as *mut c_void
}

unsafe fn machine_storage_space() -> *mut c_void {
    static OBJ: OnceLock<usize> = OnceLock::new();
    *OBJ.get_or_init(|| {
        Box::into_raw(Box::new(ConnectedStorageSpaceObj {
            vtbl: connected_storage_space_vtbl(),
            vtbl2: connected_storage_space2_vtbl(),
            ns: "machine",
            max_quota: MACHINE_STORAGE_MAX_QUOTA,
            ftm: AtomicUsize::new(0),
        })) as usize
    }) as *mut c_void
}

unsafe fn new_connected_storage_container(
    space: *mut ConnectedStorageSpaceObj,
    name: String,
) -> *mut c_void {
    let ns = (*space).ns;
    Box::into_raw(Box::new(ConnectedStorageContainerObj {
        vtbl: connected_storage_container_vtbl(),
        vtbl2: connected_storage_container2_vtbl(),
        refs: AtomicU32::new(1),
        space,
        ns,
        name,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}

unsafe fn new_storage_query_result(kind: StorageQueryKind) -> *mut c_void {
    Box::into_raw(Box::new(StorageQueryResultObj {
        vtbl: storage_query_result_vtbl(),
        vtbl2: storage_query_result2_vtbl(),
        refs: AtomicU32::new(1),
        kind,
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}

unsafe extern "system" fn css_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut ConnectedStorageSpaceObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    if g == IID_ICONNECTED_STORAGE_SPACE2 {
        *ppv = &mut (*obj).vtbl2 as *mut *const [usize; 40] as *mut c_void;
        return S_OK;
    }
    *ppv = this;
    S_OK
}
unsafe extern "system" fn css2_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    let base = (this as *mut u8).sub(std::mem::offset_of!(ConnectedStorageSpaceObj, vtbl2)) as *mut c_void;
    css_qi(base, riid, ppv)
}
unsafe extern "system" fn css_quota64_async(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let base = (this as *mut u8).sub(std::mem::offset_of!(ConnectedStorageSpaceObj, vtbl2)) as *const ConnectedStorageSpaceObj;
    let used = storage_store().lock().unwrap().used_bytes((*base).ns);
    let rem = ((*base).max_quota - used).max(0);
    if !out.is_null() { *out = new_completed_async_op_i64(rem); }
    S_OK
}
unsafe extern "system" fn csc_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut ConnectedStorageContainerObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    csc_add_ref(this);
    if g == IID_ICONNECTED_STORAGE_CONTAINER2 {
        *ppv = &mut (*obj).vtbl2 as *mut *const [usize; 40] as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn csc_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut ConnectedStorageContainerObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn csc_release(this: *mut c_void) -> u32 {
    let obj = this as *mut ConnectedStorageContainerObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        ftm_drop(&(*obj).ftm);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe fn csc_from_v2(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(ConnectedStorageContainerObj, vtbl2)) as *mut c_void
}
unsafe extern "system" fn csc2_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    csc_qi(csc_from_v2(this), riid, ppv)
}
unsafe extern "system" fn csc2_add_ref(this: *mut c_void) -> u32 {
    csc_add_ref(csc_from_v2(this))
}
unsafe extern "system" fn csc2_release(this: *mut c_void) -> u32 {
    csc_release(csc_from_v2(this))
}
unsafe extern "system" fn csc_submit_updates(
    this: *mut c_void,
    blobs_to_write: *mut c_void,
    blobs_to_delete: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const ConnectedStorageContainerObj);
    let writes = read_map_view_buffers(blobs_to_write);
    let deletes = read_iterable_strings(blobs_to_delete);
    storage_store()
        .lock()
        .unwrap()
        .submit_updates(obj.ns, &obj.name, None, writes, deletes);
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn csc2_submit_updates(
    this: *mut c_void,
    blobs_to_write: *mut c_void,
    blobs_to_delete: *mut c_void,
    display_name: HString,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(csc_from_v2(this) as *const ConnectedStorageContainerObj);
    let writes = read_map_view_buffers(blobs_to_write);
    let deletes = read_iterable_strings(blobs_to_delete);
    let dn = hstring_to_string(display_name);
    storage_store().lock().unwrap().submit_updates(
        obj.ns,
        &obj.name,
        if dn.is_empty() { None } else { Some(dn) },
        writes,
        deletes,
    );
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn csc2_submit_props(
    _: *mut c_void,
    _: usize,
    _: usize,
    _: usize,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn csc2_create_blob_query(
    this: *mut c_void,
    prefix: HString,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(csc_from_v2(this) as *const ConnectedStorageContainerObj);
    let pfx = hstring_to_string(prefix);
    if !out.is_null() {
        *out = new_storage_query_result(StorageQueryKind::Blobs {
            ns: obj.ns,
            container: obj.name.clone(),
            prefix: pfx,
        });
    }
    S_OK
}
unsafe fn sqr_from_v2(this: *mut c_void) -> *mut c_void {
    (this as *mut u8).sub(std::mem::offset_of!(StorageQueryResultObj, vtbl2)) as *mut c_void
}
unsafe extern "system" fn sqr_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let obj = this as *mut StorageQueryResultObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    sqr_add_ref(this);
    if g == IID_ICONTAINER_INFO_QUERY_RESULT2 {
        *ppv = &mut (*obj).vtbl2 as *mut *const [usize; 40] as *mut c_void;
    } else {
        *ppv = this;
    }
    S_OK
}
unsafe extern "system" fn sqr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut StorageQueryResultObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn sqr_release(this: *mut c_void) -> u32 {
    let obj = this as *mut StorageQueryResultObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        ftm_drop(&(*obj).ftm);
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}
unsafe extern "system" fn sqr2_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    sqr_qi(sqr_from_v2(this), riid, ppv)
}
unsafe extern "system" fn sqr2_add_ref(this: *mut c_void) -> u32 {
    sqr_add_ref(sqr_from_v2(this))
}
unsafe extern "system" fn sqr2_release(this: *mut c_void) -> u32 {
    sqr_release(sqr_from_v2(this))
}
unsafe fn sqr_build_view(obj: &StorageQueryResultObj, start: u32, max_items: Option<u32>, v2: bool) -> *mut c_void {
    let mut store = storage_store().lock().unwrap();
    match &obj.kind {
        StorageQueryKind::Containers { ns, prefix } => {
            let mut items = store.list_containers(ns, prefix);
            let s = (start as usize).min(items.len());
            items.drain(0..s);
            if let Some(m) = max_items {
                items.truncate(m as usize);
            }
            new_container_info_view(items, v2)
        }
        StorageQueryKind::Blobs { ns, container, prefix } => {
            let mut items = store.list_blobs(ns, container, prefix);
            let s = (start as usize).min(items.len());
            items.drain(0..s);
            if let Some(m) = max_items {
                items.truncate(m as usize);
            }
            new_blob_info_view(items)
        }
    }
}
unsafe extern "system" fn sqr_get_range(
    this: *mut c_void,
    start: u32,
    max_items: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const StorageQueryResultObj);
    if !out.is_null() {
        *out = new_completed_async_op_ptr(sqr_build_view(obj, start, Some(max_items), false));
    }
    S_OK
}
unsafe extern "system" fn sqr_get_all(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(this as *const StorageQueryResultObj);
    if !out.is_null() {
        *out = new_completed_async_op_ptr(sqr_build_view(obj, 0, None, false));
    }
    S_OK
}
unsafe extern "system" fn sqr2_get_range(
    this: *mut c_void,
    start: u32,
    max_items: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(sqr_from_v2(this) as *const StorageQueryResultObj);
    if !out.is_null() {
        *out = new_completed_async_op_ptr(sqr_build_view(obj, start, Some(max_items), true));
    }
    S_OK
}
unsafe extern "system" fn sqr2_get_all(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(sqr_from_v2(this) as *const StorageQueryResultObj);
    if !out.is_null() {
        *out = new_completed_async_op_ptr(sqr_build_view(obj, 0, None, true));
    }
    S_OK
}
unsafe extern "system" fn sqr_get_count(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(this as *const StorageQueryResultObj);
    let count = {
        let mut store = storage_store().lock().unwrap();
        match &obj.kind {
            StorageQueryKind::Containers { ns, prefix } => store.list_containers(ns, prefix).len() as u32,
            StorageQueryKind::Blobs { ns, container, prefix } => store.list_blobs(ns, container, prefix).len() as u32,
        }
    };
    if !out.is_null() { *out = new_completed_async_op_u32(count); }
    S_OK
}
unsafe extern "system" fn sqr2_get_count(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    sqr_get_count(sqr_from_v2(this), out)
}

unsafe extern "system" fn css_get_user_async_1(_: *mut c_void, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(user_storage_space()); }
    S_OK
}
unsafe extern "system" fn css_get_user_async_2(_: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(user_storage_space()); }
    S_OK
}
unsafe extern "system" fn css_get_machine_async_0(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(machine_storage_space()); }
    S_OK
}
unsafe extern "system" fn css_get_machine_async_1(_: *mut c_void, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(machine_storage_space()); }
    S_OK
}
unsafe extern "system" fn css_get_user(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &LOCAL_USER as *const _ as *mut c_void; }
    S_OK
}
unsafe extern "system" fn css_get_scid(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("00000000-0000-0000-0000-000000000000"); }
    S_OK
}
unsafe extern "system" fn css_is_readonly(_: *mut c_void, out: *mut u8) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn css_create_container(this: *mut c_void, name: HString, out: *mut *mut c_void) -> HRESULT {
    let space = this as *mut ConnectedStorageSpaceObj;
    let cname = hstring_to_string(name);
    if !out.is_null() {
        *out = new_connected_storage_container(space, cname);
    }
    S_OK
}
unsafe extern "system" fn css_delete_container(this: *mut c_void, name: HString, out: *mut *mut c_void) -> HRESULT {
    let space = &*(this as *const ConnectedStorageSpaceObj);
    let cname = hstring_to_string(name);
    storage_store().lock().unwrap().delete_container(space.ns, &cname);
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn css_create_query(this: *mut c_void, prefix: HString, out: *mut *mut c_void) -> HRESULT {
    let space = &*(this as *const ConnectedStorageSpaceObj);
    let pfx = hstring_to_string(prefix);
    if !out.is_null() {
        *out = new_storage_query_result(StorageQueryKind::Containers {
            ns: space.ns,
            prefix: pfx,
        });
    }
    S_OK
}
unsafe extern "system" fn css_quota_async(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let space = &*(this as *const ConnectedStorageSpaceObj);
    let used = storage_store().lock().unwrap().used_bytes(space.ns);
    let rem = (space.max_quota - used).clamp(0, i32::MAX as i64) as u32;
    if !out.is_null() { *out = new_completed_async_op_u32(rem); }
    S_OK
}
unsafe extern "system" fn csc_get_name(this: *mut c_void, out: *mut HString) -> HRESULT {
    let obj = &*(this as *const ConnectedStorageContainerObj);
    if !out.is_null() { *out = make_hstring(&obj.name); }
    S_OK
}
unsafe extern "system" fn csc_get_space(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    let obj = &*(this as *const ConnectedStorageContainerObj);
    if !out.is_null() { *out = obj.space as *mut c_void; }
    S_OK
}
unsafe extern "system" fn csc_action_2(_: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn csc_read_async(
    this: *mut c_void,
    blobs_to_read: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const ConnectedStorageContainerObj);
    let hr = fill_map_view_buffers(obj.ns, &obj.name, blobs_to_read);
    if !out.is_null() {
        *out = if hr < 0 {
            new_failed_async_action(hr)
        } else {
            new_completed_async_action()
        };
    }
    S_OK
}
unsafe extern "system" fn csc_get_async(
    this: *mut c_void,
    blobs_to_read: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const ConnectedStorageContainerObj);
    let requested = read_iterable_strings(blobs_to_read);
    let res = storage_store()
        .lock()
        .unwrap()
        .get_blobs(obj.ns, &obj.name, &requested);
    if !out.is_null() {
        *out = match res {
            Ok(found) => new_completed_async_op_ptr(new_map_view(found)),
            Err(hr) => new_failed_async_op(hr),
        };
    }
    S_OK
}

fn connected_storage_space_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = css_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IConnectedStorageSpace: 6=User, 7=SCID, 8=IsReadOnly, 9=CreateContainer, 10=DeleteContainerAsync, 11=CreateContainerInfoQuery, 12=GetRemainingBytesInQuotaAsync
        s[6] = css_get_user as usize;
        s[7] = css_get_scid as usize;
        s[8] = css_is_readonly as usize;
        s[9] = css_create_container as usize;
        s[10] = css_delete_container as usize;
        s[11] = css_create_query as usize;
        s[12] = css_quota_async as usize;
        s
    })
}
fn connected_storage_space2_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = css2_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IConnectedStorageSpace2: 6=GetRemainingBytesInQuota64Async -> IAsyncOperation<Int64>
        s[6] = css_quota64_async as usize;
        s
    })
}
fn connected_storage_container_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = csc_qi as usize; s[1] = csc_add_ref as usize; s[2] = csc_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IConnectedStorageContainer: 6=Name, 7=OwningSpace, 8=SubmitUpdatesAsync, 9=ReadAsync, 10=GetAsync, 11=SubmitPropertySetUpdatesAsync
        s[6] = csc_get_name as usize;
        s[7] = csc_get_space as usize;
        s[8] = csc_submit_updates as usize;
        s[9] = csc_read_async as usize;
        s[10] = csc_get_async as usize;
        s[11] = csc_action_2 as usize;
        s
    })
}
fn connected_storage_container2_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = csc2_qi as usize; s[1] = csc2_add_ref as usize; s[2] = csc2_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IConnectedStorageContainer2: 6=SubmitUpdatesAsync(3), 7=SubmitPropertySetUpdatesAsync(3), 8=CreateBlobInfoQuery(prefix, &out)
        s[6] = csc2_submit_updates as usize;
        s[7] = csc2_submit_props as usize;
        s[8] = csc2_create_blob_query as usize;
        s
    })
}
fn storage_query_result_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = sqr_qi as usize; s[1] = sqr_add_ref as usize; s[2] = sqr_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IContainerInfoQueryResult / IBlobInfoQueryResult: 6=GetAsync(start,max,&op), 7=GetAsync(&op), 8=GetItemCountAsync(&op)
        s[6] = sqr_get_range as usize;
        s[7] = sqr_get_all as usize;
        s[8] = sqr_get_count as usize;
        s
    })
}
fn storage_query_result2_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = sqr2_qi as usize; s[1] = sqr2_add_ref as usize; s[2] = sqr2_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IContainerInfoQueryResult2: 6=GetContainerInfo2Async(start,max,&op), 7=GetContainerInfo2Async(&op), 8=GetItemCountAsync(&op)
        s[6] = sqr2_get_range as usize;
        s[7] = sqr2_get_all as usize;
        s[8] = sqr2_get_count as usize;
        s
    })
}
fn connected_storage_statics_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IConnectedStorageSpaceStatics: 6=GetForUserAsync(u,&op), 7=GetForUserAsync(u,s,&op), 8=GetForMachineAsync(&op), 9=GetForMachineAsync(s,&op)
        s[6] = css_get_user_async_1 as usize;
        s[7] = css_get_user_async_2 as usize;
        s[8] = css_get_machine_async_0 as usize;
        s[9] = css_get_machine_async_1 as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.UI.SystemUI (virtual keyboard + account picker + profile dialogs)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct AccountPickerResultObj {
    vtbl: *const [usize; 16],
    refs: AtomicU32,
    ftm: AtomicUsize,
}

unsafe fn new_account_picker_result() -> *mut c_void {
    Box::into_raw(Box::new(AccountPickerResultObj {
        vtbl: account_picker_result_vtbl(),
        refs: AtomicU32::new(1),
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe extern "system" fn apr_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const AccountPickerResultObj)).ftm, riid, ppv);
    }
    apr_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn apr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut AccountPickerResultObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn apr_release(this: *mut c_void) -> u32 {
    let obj = this as *mut AccountPickerResultObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn apr_get_user(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = &LOCAL_USER as *const _ as *mut c_void; }
    S_OK
}
fn account_picker_result_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = apr_qi as usize; s[1] = apr_add_ref as usize; s[2] = apr_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IAccountPickerResult: 6=get_User
        s[6] = apr_get_user as usize;
        s
    })
}

fn next_virtual_keyboard_text(default_text: &str) -> String {
    static SEQ_LOCK: Mutex<u32> = Mutex::new(0);
    let mut seq = SEQ_LOCK.lock().unwrap();
    let seq_path = crate::state::data_dir()
        .join("connected_storage")
        .join("_vkbd_seq.txt");
    if *seq == 0 {
        if let Ok(raw) = std::fs::read_to_string(&seq_path) {
            if let Ok(v) = raw.trim().parse::<u32>() {
                *seq = v;
            }
        }
    }
    loop {
        *seq = (*seq % 999) + 1;
        let candidate = format!("World {}", *seq);
        if candidate != default_text {
            if let Some(parent) = seq_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&seq_path, format!("{}\n", *seq));
            return candidate;
        }
    }
}

unsafe extern "system" fn sysui_action_2(_: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn sysui_account_picker(
    _: *mut c_void,
    _controller: usize,
    _options: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        *out = new_completed_async_op_ptr(new_account_picker_result());
    }
    S_OK
}
unsafe extern "system" fn sysui_show_virtual_keyboard(
    _: *mut c_void,
    default_text: HString,
    title_text: HString,
    desc_text: HString,
    input_scope: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    let def = hstring_to_string(default_text);
    let title = hstring_to_string(title_text);
    let desc = hstring_to_string(desc_text);
    // VirtualKeyboardInputScope::Password == 31 in WinRT / ERA SDK.
    let is_password = input_scope == 31;
    let op = launch_virtual_keyboard(def, title, desc, is_password);
    if !out.is_null() {
        *out = op;
    } else if !op.is_null() {
        let vtbl = *(op as *const *const usize);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
        rel(op);
    }
    S_OK
}
unsafe extern "system" fn sysui_show_virtual_keyboard_opts(
    _: *mut c_void,
    _options: usize,
    out: *mut *mut c_void,
) -> HRESULT {
    let op = launch_virtual_keyboard(String::new(), String::new(), String::new(), false);
    if !out.is_null() {
        *out = op;
    } else if !op.is_null() {
        let vtbl = *(op as *const *const usize);
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vtbl.add(2));
        rel(op);
    }
    S_OK
}

struct PendingHStringState {
    /// 0 = Started, 1 = Completed, 2 = Canceled, 3 = Error
    status: i32,
    result: String,
    handler: usize,
    handler_invoked: bool,
    dialog_hwnd: isize,
}

#[repr(C)]
struct PendingAsyncHStringObj {
    vtbl_op: *const AsyncActionVtbl,
    vtbl_info: *const AsyncInfoVtbl,
    refs: AtomicU32,
    state: Mutex<PendingHStringState>,
    ftm: AtomicUsize,
}

static PENDING_HSTRING_OP_VTBL: AsyncActionVtbl = AsyncActionVtbl {
    qi: pending_hs_qi,
    add_ref: pending_hs_add_ref,
    release: pending_hs_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: pending_hs_class_name,
    get_trust_level: stub_get_trust,
    put_completed: pending_hs_put_completed,
    get_completed: pending_hs_get_completed,
    get_results: pending_hs_get_results,
};

static PENDING_HSTRING_INFO_VTBL: AsyncInfoVtbl = AsyncInfoVtbl {
    qi: pending_hs_info_qi,
    add_ref: pending_hs_info_add_ref,
    release: pending_hs_info_release,
    get_iids: stub_get_iids,
    get_runtime_class_name: pending_hs_class_name,
    get_trust_level: stub_get_trust,
    get_id: async_get_id,
    get_status: pending_hs_get_status,
    get_error_code: pending_hs_get_error,
    cancel: pending_hs_cancel,
    close: async_noop,
};

unsafe fn pending_hs_from_info(this: *mut c_void) -> *mut PendingAsyncHStringObj {
    (this as *mut u8).sub(std::mem::offset_of!(PendingAsyncHStringObj, vtbl_info))
        as *mut PendingAsyncHStringObj
}

fn new_pending_async_op_hstring(initial_status: i32) -> *mut PendingAsyncHStringObj {
    Box::into_raw(Box::new(PendingAsyncHStringObj {
        vtbl_op: &PENDING_HSTRING_OP_VTBL,
        vtbl_info: &PENDING_HSTRING_INFO_VTBL,
        refs: AtomicU32::new(1),
        state: Mutex::new(PendingHStringState {
            status: initial_status,
            result: String::new(),
            handler: 0,
            handler_invoked: false,
            dialog_hwnd: 0,
        }),
        ftm: AtomicUsize::new(0),
    }))
}

unsafe extern "system" fn pending_hs_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    let obj = this as *mut PendingAsyncHStringObj;
    let g = *riid;
    if is_unimplemented_probe_iid(g) {
        *ppv = ptr::null_mut();
        return E_NOINTERFACE;
    }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*obj).ftm, riid, ppv);
    }
    if g == IID_IASYNC_INFO {
        pending_hs_add_ref(this);
        *ppv = &mut (*obj).vtbl_info as *mut *const AsyncInfoVtbl as *mut c_void;
        return S_OK;
    }
    pending_hs_add_ref(this);
    *ppv = this;
    S_OK
}

unsafe extern "system" fn pending_hs_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut PendingAsyncHStringObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn pending_hs_release(this: *mut c_void) -> u32 {
    let obj = this as *mut PendingAsyncHStringObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        ftm_drop(&(*obj).ftm);
        let h = (*obj).state.lock().unwrap().handler;
        if h != 0 {
            let hp = h as *mut c_void;
            let vtbl = *(hp as *const *const usize);
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            rel(hp);
        }
        drop(Box::from_raw(obj));
        0
    } else {
        prev - 1
    }
}

unsafe extern "system" fn pending_hs_info_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    pending_hs_qi(pending_hs_from_info(this) as *mut c_void, riid, ppv)
}
unsafe extern "system" fn pending_hs_info_add_ref(this: *mut c_void) -> u32 {
    pending_hs_add_ref(pending_hs_from_info(this) as *mut c_void)
}
unsafe extern "system" fn pending_hs_info_release(this: *mut c_void) -> u32 {
    pending_hs_release(pending_hs_from_info(this) as *mut c_void)
}
unsafe extern "system" fn pending_hs_class_name(_: *mut c_void, s: *mut HString) -> HRESULT {
    if !s.is_null() {
        *s = make_hstring("Windows.Foundation.IAsyncOperation`1<String>");
    }
    S_OK
}

unsafe extern "system" fn pending_hs_put_completed(this: *mut c_void, handler: *mut c_void) -> HRESULT {
    if handler.is_null() {
        return S_OK;
    }
    let obj = &*(this as *const PendingAsyncHStringObj);
    let immediate_status = {
        let mut st = obj.state.lock().unwrap();
        if st.status != 0 {
            if st.handler_invoked {
                None
            } else {
                st.handler_invoked = true;
                Some(st.status)
            }
        } else {
            let old = st.handler;
            let vtbl = *(handler as *const *const usize);
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(1));
            add_ref(handler);
            st.handler = handler as usize;
            if old != 0 {
                let hp = old as *mut c_void;
                let ovtbl = *(hp as *const *const usize);
                let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*ovtbl.add(2));
                rel(hp);
            }
            None
        }
    };
    if let Some(status) = immediate_status {
        pending_hs_add_ref(this);
        let vtbl = *(handler as *const *const usize);
        let invoke: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) -> HRESULT =
            std::mem::transmute(*vtbl.add(3));
        let _ = invoke(handler, this, status);
        pending_hs_release(this);
    }
    S_OK
}

unsafe extern "system" fn pending_hs_get_completed(
    this: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        let obj = &*(this as *const PendingAsyncHStringObj);
        let h = obj.state.lock().unwrap().handler;
        if h != 0 {
            let hp = h as *mut c_void;
            let vtbl = *(hp as *const *const usize);
            let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(1));
            add_ref(hp);
            *out = hp;
        } else {
            *out = ptr::null_mut();
        }
    }
    S_OK
}

unsafe extern "system" fn pending_hs_get_results(
    this: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let obj = &*(this as *const PendingAsyncHStringObj);
    let st = obj.state.lock().unwrap();
    if st.status != 1 {
        if !out.is_null() {
            *out = ptr::null_mut();
        }
        return E_ABORT;
    }
    if !out.is_null() {
        *(out as *mut HString) = make_hstring(&st.result);
    }
    S_OK
}

unsafe extern "system" fn pending_hs_get_status(this: *mut c_void, out: *mut i32) -> HRESULT {
    let obj = &*(pending_hs_from_info(this));
    if !out.is_null() {
        *out = obj.state.lock().unwrap().status;
    }
    S_OK
}

unsafe extern "system" fn pending_hs_get_error(this: *mut c_void, out: *mut HRESULT) -> HRESULT {
    let obj = &*(pending_hs_from_info(this));
    if !out.is_null() {
        let st = obj.state.lock().unwrap();
        *out = if st.status == 1 || st.status == 0 { S_OK } else { E_ABORT };
    }
    S_OK
}

unsafe extern "system" fn pending_hs_cancel(this: *mut c_void) -> HRESULT {
    let obj = &*(pending_hs_from_info(this));
    let dlg = obj.state.lock().unwrap().dialog_hwnd;
    if dlg != 0 {
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
        PostMessageW(dlg as HWND, WM_CLOSE, 0, 0);
    }
    S_OK
}

unsafe fn pending_hs_complete(op: *mut PendingAsyncHStringObj, result: Option<String>) {
    let (status, handler) = {
        let mut st = (*op).state.lock().unwrap();
        st.dialog_hwnd = 0;
        let status = match result {
            Some(text) => {
                st.result = text;
                1 // AsyncStatus::Completed
            }
            None => 2, // AsyncStatus::Canceled
        };
        st.status = status;
        let h = if st.handler_invoked {
            0
        } else {
            let taken = st.handler;
            st.handler = 0;
            if taken != 0 {
                st.handler_invoked = true;
            }
            taken
        };
        (status, h)
    };
    if handler != 0 {
        let hp = handler as *mut c_void;
        let vtbl = *(hp as *const *const usize);
        let invoke: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) -> HRESULT =
            std::mem::transmute(*vtbl.add(3));
        let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtbl.add(2));
        let _ = invoke(hp, op as *mut c_void, status);
        rel(hp);
    }
}

static VKB_OPEN: AtomicBool = AtomicBool::new(false);
static VKB_ACTIVE_HWND: AtomicIsize = AtomicIsize::new(0);

unsafe fn launch_virtual_keyboard(
    def: String,
    title: String,
    desc: String,
    is_password: bool,
) -> *mut c_void {
    if let Ok(fixed) = std::env::var("UCL_VKB_TEXT") {
        crate::xlog_info!(
            "era_xbox: SystemUI::ShowVirtualKeyboardAsync(default='{def}', title='{title}') -> '{fixed}' (UCL_VKB_TEXT)"
        );
        return new_completed_async_op_hstring(fixed);
    }
    let auto_mode = std::env::var("UCL_VKB_AUTO").ok().as_deref() == Some("1")
        || std::env::var("UCL_PRESS_AT").is_ok_and(|v| !v.trim().is_empty());
    if auto_mode {
        let chosen = next_virtual_keyboard_text(&def);
        crate::xlog_info!(
            "era_xbox: SystemUI::ShowVirtualKeyboardAsync(default='{def}', title='{title}') -> '{chosen}' (auto)"
        );
        return new_completed_async_op_hstring(chosen);
    }
    if VKB_OPEN.swap(true, Ordering::AcqRel) {
        let existing = VKB_ACTIVE_HWND.load(Ordering::Acquire);
        if existing != 0 {
            use windows_sys::Win32::Foundation::HWND;
            use windows_sys::Win32::UI::WindowsAndMessaging::SetForegroundWindow;
            SetForegroundWindow(existing as HWND);
        }
        crate::xlog_info!(
            "era_xbox: SystemUI::ShowVirtualKeyboardAsync ignored duplicate while dialog is open"
        );
        return new_pending_async_op_hstring(2) as *mut c_void;
    }
    crate::hle::kbm::release();
    let op = new_pending_async_op_hstring(0);
    // Keep one ref for the dialog thread; caller holds the initial ref.
    pending_hs_add_ref(op as *mut c_void);
    let op_addr = op as usize;
    crate::xlog_info!(
        "era_xbox: SystemUI::ShowVirtualKeyboardAsync(default='{def}', title='{title}') -> opening native input dialog"
    );
    let fallback_def = def.clone();
    let spawned = std::thread::Builder::new()
        .name("ucl-vkbd".into())
        .spawn(move || unsafe {
            let op_ptr = op_addr as *mut PendingAsyncHStringObj;
            let res = show_native_text_input_dialog(&def, &title, &desc, is_password, op_ptr);
            VKB_ACTIVE_HWND.store(0, Ordering::Release);
            VKB_OPEN.store(false, Ordering::Release);
            match &res {
                Some(t) => crate::xlog_info!("era_xbox: virtual keyboard submitted '{t}'"),
                None => crate::xlog_info!("era_xbox: virtual keyboard canceled"),
            }
            pending_hs_complete(op_ptr, res);
            pending_hs_release(op_ptr as *mut c_void);
        });
    if spawned.is_err() {
        VKB_OPEN.store(false, Ordering::Release);
        let fallback = next_virtual_keyboard_text(&fallback_def);
        pending_hs_complete(op, Some(fallback));
        pending_hs_release(op as *mut c_void);
    }
    op as *mut c_void
}

struct VkbdDialogData {
    edit: isize,
    result: Option<String>,
}

#[link(name = "user32")]
extern "system" {
    fn SetFocus(hwnd: windows_sys::Win32::Foundation::HWND) -> windows_sys::Win32::Foundation::HWND;
}

unsafe extern "system" fn vkbd_wndproc(
    hwnd: windows_sys::Win32::Foundation::HWND,
    msg: u32,
    wparam: windows_sys::Win32::Foundation::WPARAM,
    lparam: windows_sys::Win32::Foundation::LPARAM,
) -> windows_sys::Win32::Foundation::LRESULT {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DefWindowProcW, DestroyWindow, GetWindowLongPtrW, GetWindowTextLengthW, GetWindowTextW,
        PostQuitMessage, GWLP_USERDATA, WM_CLOSE, WM_COMMAND, WM_DESTROY,
    };
    const IDOK_ID: usize = 1;
    const IDCANCEL_ID: usize = 2;

    match msg {
        WM_COMMAND => {
            let id = wparam & 0xFFFF;
            if id == IDOK_ID {
                let data = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut VkbdDialogData;
                if !data.is_null() {
                    let edit = (*data).edit as HWND;
                    let len = GetWindowTextLengthW(edit).max(0) as usize;
                    let mut buf = vec![0u16; len + 1];
                    let got = GetWindowTextW(edit, buf.as_mut_ptr(), (len + 1) as i32).max(0) as usize;
                    (*data).result = Some(String::from_utf16_lossy(&buf[..got]));
                }
                DestroyWindow(hwnd);
                return 0;
            }
            if id == IDCANCEL_ID {
                let data = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut VkbdDialogData;
                if !data.is_null() {
                    (*data).result = None;
                }
                DestroyWindow(hwnd);
                return 0;
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_CLOSE => {
            let data = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut VkbdDialogData;
            if !data.is_null() {
                (*data).result = None;
            }
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

unsafe fn show_native_text_input_dialog(
    default_text: &str,
    title: &str,
    description: &str,
    is_password: bool,
    op: *mut PendingAsyncHStringObj,
) -> Option<String> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::{GetStockObject, UpdateWindow, DEFAULT_GUI_FONT, HBRUSH};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DispatchMessageW, GetMessageW, GetSystemMetrics, GetWindowRect,
        IsDialogMessageW, LoadCursorW, RegisterClassExW, SendMessageW, SetForegroundWindow,
        SetWindowLongPtrW, ShowWindow, TranslateMessage, CS_HREDRAW, CS_VREDRAW, GWLP_USERDATA,
        IDC_ARROW, MSG, SM_CXSCREEN, SM_CYSCREEN, SW_SHOW, WM_SETFONT, WNDCLASSEXW, WS_BORDER,
        WS_CAPTION, WS_CHILD, WS_EX_DLGMODALFRAME, WS_EX_TOPMOST, WS_OVERLAPPED, WS_SYSMENU,
        WS_TABSTOP, WS_VISIBLE,
    };

    const ES_AUTOHSCROLL: u32 = 0x0080;
    const ES_PASSWORD: u32 = 0x0020;
    const BS_DEFPUSHBUTTON: u32 = 0x0001;
    const BS_PUSHBUTTON: u32 = 0x0000;
    const EM_SETSEL: u32 = 0x00B1;

    let hinst = GetModuleHandleW(ptr::null());
    let cls: Vec<u16> = "UclVirtualKeyboardDialog\0".encode_utf16().collect();
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(vkbd_wndproc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: ptr::null_mut(),
            hCursor: LoadCursorW(ptr::null_mut(), IDC_ARROW),
            hbrBackground: (15usize + 1) as HBRUSH, // COLOR_BTNFACE + 1
            lpszMenuName: ptr::null(),
            lpszClassName: cls.as_ptr(),
            hIconSm: ptr::null_mut(),
        };
        RegisterClassExW(&wc);
    });

    let dlg_w = 440i32;
    let dlg_h = 164i32;
    let mut x = (GetSystemMetrics(SM_CXSCREEN) - dlg_w) / 2;
    let mut y = (GetSystemMetrics(SM_CYSCREEN) - dlg_h) / 2;
    let game_hwnd = crate::hle::era_winrt::era_hwnd();
    if !game_hwnd.is_null() {
        let mut rc = RECT { left: 0, top: 0, right: 0, bottom: 0 };
        if GetWindowRect(game_hwnd, &mut rc) != 0 && rc.right > rc.left && rc.bottom > rc.top {
            x = rc.left + ((rc.right - rc.left) - dlg_w) / 2;
            y = rc.top + ((rc.bottom - rc.top) - dlg_h) / 2;
        }
    }

    let win_title_str = if title.trim().is_empty() { "Virtual Keyboard" } else { title };
    let win_title: Vec<u16> = win_title_str.encode_utf16().chain(std::iter::once(0)).collect();
    let dlg = CreateWindowExW(
        WS_EX_TOPMOST | WS_EX_DLGMODALFRAME,
        cls.as_ptr(),
        win_title.as_ptr(),
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
        x,
        y,
        dlg_w,
        dlg_h,
        ptr::null_mut(),
        ptr::null_mut(),
        hinst,
        ptr::null(),
    );
    if dlg.is_null() {
        return None;
    }

    let font = GetStockObject(DEFAULT_GUI_FONT) as usize;
    let static_cls: Vec<u16> = "STATIC\0".encode_utf16().collect();
    let edit_cls: Vec<u16> = "EDIT\0".encode_utf16().collect();
    let btn_cls: Vec<u16> = "BUTTON\0".encode_utf16().collect();

    let prompt_str = if description.trim().is_empty() {
        "Enter text (Enter = OK, Esc = Cancel):"
    } else {
        description
    };
    let prompt_w: Vec<u16> = prompt_str.encode_utf16().chain(std::iter::once(0)).collect();
    let lbl = CreateWindowExW(
        0,
        static_cls.as_ptr(),
        prompt_w.as_ptr(),
        WS_CHILD | WS_VISIBLE,
        16,
        12,
        396,
        20,
        dlg,
        ptr::null_mut(),
        hinst,
        ptr::null(),
    );
    if !lbl.is_null() {
        SendMessageW(lbl, WM_SETFONT, font, 1);
    }

    let def_w: Vec<u16> = default_text.encode_utf16().chain(std::iter::once(0)).collect();
    let mut edit_style = WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP | ES_AUTOHSCROLL;
    if is_password {
        edit_style |= ES_PASSWORD;
    }
    let edit = CreateWindowExW(
        0,
        edit_cls.as_ptr(),
        def_w.as_ptr(),
        edit_style,
        16,
        38,
        396,
        26,
        dlg,
        100usize as _,
        hinst,
        ptr::null(),
    );
    if !edit.is_null() {
        SendMessageW(edit, WM_SETFONT, font, 1);
        SendMessageW(edit, EM_SETSEL, 0, -1);
    }

    let ok_w: Vec<u16> = "OK\0".encode_utf16().collect();
    let ok_btn = CreateWindowExW(
        0,
        btn_cls.as_ptr(),
        ok_w.as_ptr(),
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON,
        236,
        78,
        84,
        28,
        dlg,
        1usize as _, // IDOK
        hinst,
        ptr::null(),
    );
    if !ok_btn.is_null() {
        SendMessageW(ok_btn, WM_SETFONT, font, 1);
    }

    let cancel_w: Vec<u16> = "Cancel\0".encode_utf16().collect();
    let cancel_btn = CreateWindowExW(
        0,
        btn_cls.as_ptr(),
        cancel_w.as_ptr(),
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON,
        328,
        78,
        84,
        28,
        dlg,
        2usize as _, // IDCANCEL
        hinst,
        ptr::null(),
    );
    if !cancel_btn.is_null() {
        SendMessageW(cancel_btn, WM_SETFONT, font, 1);
    }

    let mut data = VkbdDialogData {
        edit: edit as isize,
        result: None,
    };
    SetWindowLongPtrW(dlg, GWLP_USERDATA, (&mut data as *mut VkbdDialogData) as isize);
    VKB_ACTIVE_HWND.store(dlg as isize, Ordering::Release);
    (*op).state.lock().unwrap().dialog_hwnd = dlg as isize;

    ShowWindow(dlg, SW_SHOW);
    UpdateWindow(dlg);
    SetForegroundWindow(dlg);
    if !edit.is_null() {
        SetFocus(edit);
    }

    let mut msg: MSG = std::mem::zeroed();
    while GetMessageW(&mut msg, ptr::null_mut(), 0, 0) > 0 {
        if IsDialogMessageW(dlg, &msg) == 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    if !game_hwnd.is_null() {
        SetForegroundWindow(game_hwnd);
    }
    data.result
}
fn system_ui_statics_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // ISystemUIStatics (1a0dd80e-3f9d-4cfa-8e50-0e2ebd1aa72f):
        // 6=ShowGameInviteAsync, 7=ShowMessageDialogAsync, 8=ShowProfileCardAsync,
        // 9=ShowSendInvitesAsync, 10=ShowAccountPickerAsync, 11=ShowVirtualKeyboardAsync,
        // 12=ShowVirtualKeyboardWithOptionsAsync, 13=ShowAddRemoveFriendAsync
        s[6] = sysui_action_2 as usize;
        s[7] = sysui_action_2 as usize;
        s[8] = sysui_action_2 as usize;
        s[9] = sysui_action_2 as usize;
        s[10] = sysui_account_picker as usize;
        s[11] = sysui_show_virtual_keyboard as usize;
        s[12] = sysui_show_virtual_keyboard_opts as usize;
        s[13] = sysui_action_2 as usize;
        s
    })
}

// DownloadableContentPackageManager
unsafe extern "system" fn dlc_activate(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        let p = Box::into_raw(Box::new(SpeechDynObj { vtbl: dlc_mgr_vtbl() }));
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn dlc_find_packages(_: *mut c_void, _filter: u32, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_vector_view(Vec::new()); }
    S_OK
}
fn dlc_factory_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = dlc_activate as usize;
        s
    })
}
fn dlc_mgr_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // 6 = FindPackages(filter, &IVectorView), 7/8/9/10 = install completed events
        s[6] = dlc_find_packages as usize;
        s[7] = stub_add_event as usize;
        s[8] = stub_remove_event as usize;
        s[9] = stub_add_event as usize;
        s[10] = stub_remove_event as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// Windows.Xbox.ApplicationModel.Store.Product (privilege checks & store dialogs)
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn prod_action_2(_: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn prod_action_3(_: *mut c_void, _: usize, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn prod_action_4(
    _: *mut c_void,
    _: usize,
    _: usize,
    _: usize,
    _: usize,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn prod_check_priv(
    _: *mut c_void,
    _user: usize,
    _priv_arg: usize,
    _attempt_res: u8,
    _friendly: HString,
    out: *mut *mut c_void,
) -> HRESULT {
    // PrivilegeCheckResult::NoIssue = 0
    if !out.is_null() { *out = new_completed_async_op_u32(0); }
    S_OK
}
fn store_product_statics_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IProductStatics (76efb705-bdd4-4f6a-8d89-a9511d40afe7):
        // 6=ShowPurchaseAsync, 7=ShowDetailsAsync, 8=ShowMarketplaceAsync, 9=ShowRedeemCodeAsync,
        // 10=ShowSubscriptionAsync, 11=CheckPrivilegeAsync, 12=CheckPrivilegesAsync,
        // 13=add_ProductPurchased, 14=remove_ProductPurchased
        s[6] = prod_action_2 as usize;
        s[7] = prod_action_2 as usize;
        s[8] = prod_action_4 as usize;
        s[9] = prod_action_2 as usize;
        s[10] = prod_action_3 as usize;
        s[11] = prod_check_priv as usize;
        s[12] = prod_check_priv as usize;
        s[13] = stub_add_event as usize;
        s[14] = stub_remove_event as usize;
        s
    })
}

// ---------------------------------------------------------------------------------------
// Microsoft.Xbox.Services.{XboxLiveContext, Presence.PresenceData, System.StringService}
// & Windows.Xbox.Services.XboxLiveConfiguration (offline XSAPI shims)
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct VerifyStringResultObj {
    vtbl: *const [usize; 16],
    refs: AtomicU32,
    ftm: AtomicUsize,
}
unsafe fn new_verify_string_result() -> *mut c_void {
    Box::into_raw(Box::new(VerifyStringResultObj {
        vtbl: verify_string_result_vtbl(),
        refs: AtomicU32::new(1),
        ftm: AtomicUsize::new(0),
    })) as *mut c_void
}
unsafe extern "system" fn vsr_qi(this: *mut c_void, riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_POINTER; }
    let g = *riid;
    if is_unimplemented_probe_iid(g) { *ppv = ptr::null_mut(); return E_NOINTERFACE; }
    if g == IID_IMARSHAL || g == IID_IMARSHAL2 {
        return ftm_qi(this, &(*(this as *const VerifyStringResultObj)).ftm, riid, ppv);
    }
    vsr_add_ref(this);
    *ppv = this;
    S_OK
}
unsafe extern "system" fn vsr_add_ref(this: *mut c_void) -> u32 {
    (*(this as *mut VerifyStringResultObj)).refs.fetch_add(1, Ordering::Relaxed) + 1
}
unsafe extern "system" fn vsr_release(this: *mut c_void) -> u32 {
    let obj = this as *mut VerifyStringResultObj;
    let prev = (*obj).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 { ftm_drop(&(*obj).ftm); drop(Box::from_raw(obj)); 0 } else { prev - 1 }
}
unsafe extern "system" fn vsr_result_code(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() { *out = 0; } // VerifyStringResultCode::Success
    S_OK
}
unsafe extern "system" fn vsr_offending(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring(""); }
    S_OK
}
fn verify_string_result_vtbl() -> &'static [usize; 16] {
    static V: OnceLock<[usize; 16]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 16];
        s[0] = vsr_qi as usize; s[1] = vsr_add_ref as usize; s[2] = vsr_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = vsr_result_code as usize;
        s[7] = vsr_offending as usize;
        s
    })
}

unsafe extern "system" fn strsvc_verify_strings(
    _: *mut c_void,
    strings_vec: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    let mut count = 0u32;
    if !strings_vec.is_null() {
        let vtbl = *(strings_vec as *const *const usize);
        let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
            std::mem::transmute(*vtbl.add(7));
        let _ = get_size(strings_vec, &mut count);
    }
    let items: Vec<*mut c_void> = (0..count.min(256)).map(|_| new_verify_string_result()).collect();
    if !out.is_null() {
        *out = new_completed_async_op_ptr(new_vector_view(items));
    }
    S_OK
}
unsafe extern "system" fn strsvc_verify_string(
    _: *mut c_void,
    _s: HString,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        *out = new_completed_async_op_ptr(new_verify_string_result());
    }
    S_OK
}
fn string_service_vtbl() -> &'static [usize; 40] {
    static V: OnceLock<[usize; 40]> = OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IStringService: 6=VerifyStringsAsync, 7=VerifyStringAsync
        s[6] = strsvc_verify_strings as usize;
        s[7] = strsvc_verify_string as usize;
        s
    })
}

unsafe extern "system" fn xlc_get_string_service(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: OnceLock<usize> = OnceLock::new();
        let p = *OBJ.get_or_init(|| {
            Box::into_raw(Box::new(SpeechDynObj { vtbl: string_service_vtbl() })) as usize
        });
        *out = p as *mut c_void;
    }
    S_OK
}

unsafe extern "system" fn xlc_create_instance(
    _: *mut c_void,
    _user: *mut c_void,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        let p = Box::into_raw(Box::new(SpeechDynObj { vtbl: xbox_live_context_vtbl() }));
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn xlc_get_user(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = &LOCAL_USER as *const _ as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn xlc_get_presence_service(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| {
            Box::into_raw(Box::new(SpeechDynObj { vtbl: presence_service_vtbl() })) as usize
        });
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn xlc_svc_async_stub(
    _this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
    a7: usize,
    a8: usize,
    a9: usize,
    a10: usize,
    a11: usize,
    a12: usize,
    a13: usize,
    a14: usize,
) -> HRESULT {
    let sp_anchor: usize = 0;
    let sp = &sp_anchor as *const usize as usize;
    // Check common 1..6-argument out-slots first so stale stack values beyond the real
    // argument count cannot shadow the true out-parameter, then fall back to 7..14-arg calls.
    let candidates = [a6, a5, a4, a3, a2, a1, a7, a8, a9, a10, a11, a12, a13, a14];
    let mut filled = false;
    for &c in &candidates {
        // Caller's WinRT ComPtr<IAsyncOperation<T>> out-slot lives on the stack right above
        // our frame and is zero-initialized prior to the call.
        if c > sp && c < sp.saturating_add(0x4000) && (c & 7) == 0 {
            let slot = c as *mut *mut c_void;
            if (*slot).is_null() {
                *slot = new_failed_async_op(0x8000_4005_u32 as i32);
                filled = true;
                break;
            }
        }
    }
    static N: AtomicU32 = AtomicU32::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 12 {
        crate::xlog_info!(
            "era_xbox: Microsoft.Xbox.Services.Service async stub (filled_out={filled}, a1={a1:#x}, a2={a2:#x}, a3={a3:#x})"
        );
    }
    S_OK
}
unsafe extern "system" fn ach_update_5(
    _: *mut c_void,
    _xuid: usize,
    _title_id: u32,
    _ach_id: usize,
    _pct: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn ach_get_for_title_8(
    _: *mut c_void,
    _xuid: usize,
    _title_id: u32,
    _ach_type: u32,
    _unlocked_only: u8,
    _order_by: u32,
    _skip: u32,
    _max_items: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() { *out = new_failed_async_op(0x8000_4005_u32 as i32); }
    S_OK
}
unsafe extern "system" fn ach_get_4(
    _: *mut c_void,
    _xuid: usize,
    _scid: usize,
    _ach_id: usize,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() { *out = new_failed_async_op(0x8000_4005_u32 as i32); }
    S_OK
}
unsafe extern "system" fn ach_update_6(
    _: *mut c_void,
    _xuid: usize,
    _title_id: u32,
    _scid: usize,
    _ach_id: usize,
    _pct: u32,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
fn achievement_service_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [xlc_svc_async_stub as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IAchievementService: 6=UpdateAchievementAsync(5), 7=GetAchievementsForTitleIdAsync(8),
        // 8=GetAchievementAsync(4), 9=UpdateAchievementAsync(6)
        s[6] = ach_update_5 as usize;
        s[7] = ach_get_for_title_8 as usize;
        s[8] = ach_get_4 as usize;
        s[9] = ach_update_6 as usize;
        s
    })
}
unsafe extern "system" fn xlc_get_achievement_service(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| {
            Box::into_raw(Box::new(SpeechDynObj { vtbl: achievement_service_vtbl() })) as usize
        });
        *out = p as *mut c_void;
    }
    S_OK
}
fn xbox_live_service_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [xlc_svc_async_stub as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s
    })
}
unsafe extern "system" fn xlc_get_generic_service(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| {
            Box::into_raw(Box::new(SpeechDynObj { vtbl: xbox_live_service_vtbl() })) as usize
        });
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn xlc_get_settings(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_generic_xbox("Microsoft.Xbox.Services.XboxLiveContextSettings");
    }
    S_OK
}
fn xbox_live_context_factory_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = xlc_create_instance as usize; // CreateInstance(User*, IXboxLiveContext**)
        s
    })
}
fn xbox_live_context_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [xlc_get_generic_service as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = xlc_get_user as usize;                // User
        s[8] = xlc_get_achievement_service as usize; // AchievementService
        s[16] = xlc_get_presence_service as usize;   // PresenceService
        s[21] = xlc_get_settings as usize;        // Settings
        s[22] = xlc_get_string_service as usize;  // StringService
        s
    })
}

unsafe extern "system" fn pres_set_1(_: *mut c_void, _active: u8, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn pres_set_2(_: *mut c_void, _active: u8, _data: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_action(); }
    S_OK
}
unsafe extern "system" fn pres_get_1(_: *mut c_void, _xuid: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(new_generic_xbox("Microsoft.Xbox.Services.Presence.PresenceRecord")); }
    S_OK
}
unsafe extern "system" fn pres_get_vec_1(_: *mut c_void, _a1: usize, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() { *out = new_completed_async_op_ptr(new_vector_view(Vec::new())); }
    S_OK
}
fn presence_service_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // IPresenceService: 6=SetPresenceAsync(bool), 7=SetPresenceAsync(bool, PresenceData), 8=GetPresenceAsync(xuid), ...
        s[6] = pres_set_1 as usize;
        s[7] = pres_set_2 as usize;
        s[8] = pres_get_1 as usize;
        s[9] = pres_get_vec_1 as usize;
        s[10] = pres_get_vec_1 as usize;
        s
    })
}

unsafe extern "system" fn pdata_create_2(_: *mut c_void, _scid: HString, _id: HString, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        let p = Box::into_raw(Box::new(SpeechDynObj { vtbl: presence_data_vtbl() }));
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn pdata_create_3(_: *mut c_void, _scid: HString, _id: HString, _toks: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        let p = Box::into_raw(Box::new(SpeechDynObj { vtbl: presence_data_vtbl() }));
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn pdata_get_scid(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("00000000-0000-0000-0000-000000000000"); }
    S_OK
}
unsafe extern "system" fn pdata_get_id(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring(""); }
    S_OK
}
fn presence_data_factory_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = pdata_create_2 as usize;
        s[7] = pdata_create_3 as usize;
        s
    })
}
fn presence_data_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = pdata_get_scid as usize;
        s[7] = pdata_get_id as usize;
        s[8] = user_empty_vec as usize;
        s
    })
}

unsafe extern "system" fn xcfg_title_id(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() { *out = 0; }
    S_OK
}
unsafe extern "system" fn xcfg_sandbox(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() { *out = make_hstring("RETAIL"); }
    S_OK
}
fn xbox_live_config_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = pdata_get_scid as usize; // PrimaryServiceConfigId
        s[7] = xcfg_title_id as usize;  // TitleId
        s[8] = xcfg_sandbox as usize;   // SandboxId
        s
    })
}

// ---------------------------------------------------------------------------------------
// Dispatcher for all Windows.Xbox.* and Microsoft.Xbox.* classes
// ---------------------------------------------------------------------------------------

unsafe extern "system" fn sdat_get_by_name(_: *mut c_void, _name: HString, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| {
            Box::into_raw(Box::new(SpeechDynObj { vtbl: sdat_instance_vtbl() })) as usize
        });
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sdat_get_templates(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = new_empty_vector_view();
    }
    S_OK
}
unsafe extern "system" fn sdat_get_name(_: *mut c_void, out: *mut HString) -> HRESULT {
    if !out.is_null() {
        *out = make_hstring("Default");
    }
    S_OK
}
unsafe extern "system" fn sdat_sock_get_proto(_: *mut c_void, out: *mut i32) -> HRESULT {
    if !out.is_null() {
        *out = 1; // UDP
    }
    S_OK
}
unsafe extern "system" fn sdat_sock_get_port(_: *mut c_void, out: *mut u16) -> HRESULT {
    if !out.is_null() {
        *out = 1000;
    }
    S_OK
}
fn sdat_sock_desc_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = sdat_get_name as usize;      // get_Name
        s[7] = sdat_sock_get_proto as usize; // get_IpProtocol
        s[8] = sdat_sock_get_port as usize;  // get_BoundPortRangeLower
        s[9] = sdat_sock_get_port as usize;  // get_BoundPortRangeUpper
        s[10] = sdat_get_u32_zero as usize;  // get_AllowedUsages
        s
    })
}
unsafe extern "system" fn sdat_get_sock_desc(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let p = *OBJ.get_or_init(|| {
            Box::into_raw(Box::new(SpeechDynObj { vtbl: sdat_sock_desc_vtbl() })) as usize
        });
        *out = p as *mut c_void;
    }
    S_OK
}
unsafe extern "system" fn sdat_get_u32_zero(_: *mut c_void, out: *mut u32) -> HRESULT {
    if !out.is_null() {
        *out = 0;
    }
    S_OK
}
fn sdat_statics_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        s[6] = sdat_get_by_name as usize;   // GetTemplateByName(HSTRING, out)
        s[7] = sdat_get_templates as usize; // get_Templates(out)
        s
    })
}
fn sdat_instance_vtbl() -> &'static [usize; 40] {
    static V: std::sync::OnceLock<[usize; 40]> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let mut s = [sr_noop as usize; 40];
        s[0] = user_qi as usize; s[1] = static_add_ref as usize; s[2] = static_release as usize;
        s[3] = stub_get_iids as usize; s[4] = sr_info_desc as usize; s[5] = stub_get_trust as usize;
        // ISecureDeviceAssociationTemplate (Windows.Xbox.Networking) vtable layout:
        s[6] = stub_add_event as usize;      // add_AssociationIncoming
        s[7] = stub_remove_event as usize;   // remove_AssociationIncoming
        s[8] = xlc_svc_async_stub as usize;  // CreateAssociationAsync
        s[9] = xlc_svc_async_stub as usize;  // CreateAssociationForCreateUsingPeerIdAsync / NamedSocketAsync
        s[10] = xlc_svc_async_stub as usize; // CreateCertificateRequestAsync
        s[11] = xlc_svc_async_stub as usize; // InstallCertificateAsync
        s[12] = sdat_get_name as usize;      // get_Name
        s[13] = sdat_get_sock_desc as usize; // get_InitiatorSocketDescription
        s[14] = sdat_get_sock_desc as usize; // get_AcceptorSocketDescription
        s[15] = sdat_get_u32_zero as usize;  // get_AllowedUsages
        s[16] = sdat_get_templates as usize; // get_Associations -> IVectorView
        s[17] = sdat_get_u32_zero as usize;  // get_MultiplayerSessionRequirement
        s
    })
}

pub unsafe fn get_activation_factory(
    class_name: &str,
    riid: &Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    match class_name {
        "Microsoft.Xbox.Services.XboxLiveContext" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| {
                Box::into_raw(Box::new(SpeechDynObj { vtbl: xbox_live_context_factory_vtbl() })) as usize
            });
            *ppv = p as *mut c_void;
            S_OK
        }
        "Microsoft.Xbox.Services.Presence.PresenceData" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| {
                Box::into_raw(Box::new(SpeechDynObj { vtbl: presence_data_factory_vtbl() })) as usize
            });
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Services.XboxLiveConfiguration" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| {
                Box::into_raw(Box::new(SpeechDynObj { vtbl: xbox_live_config_vtbl() })) as usize
            });
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Media.Capture.ApplicationClipCapture" => {
            acc_qi(&APP_CLIP_STATICS as *const _ as *mut c_void, riid, ppv)
        }
        "Windows.Xbox.System.User" => {
            *ppv = &USER_STATICS as *const _ as *mut c_void;
            S_OK
        }
        "Windows.Xbox.ApplicationModel.Core.CoreApplicationContext" => {
            *ppv = &CORE_APP_CTX as *const _ as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Management.Deployment.PackageTransferManager" => {
            *ppv = &PTM_STATICS as *const _ as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Management.Deployment.PackageTransferWatcher" => {
            *ppv = &PTW_STATICS as *const _ as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Speech.Recognition.InstalledSpeechRecognizers" => {
            *ppv = &INSTALLED_SR as *const _ as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Speech.Recognition.SpeechRecognizer" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_recognizer_factory_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Speech.Recognition.SpeechRecognizerFactory" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_recognizer_locale_factory_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Speech.Recognition.SpeechGrammarBuilder" => {
            if *riid == IID_IACTIVATION_FACTORY {
                static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_builder_factory_vtbl() })) as usize);
                *ppv = p as *mut c_void;
            } else {
                static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: speech_builder_ctor_vtbl() })) as usize);
                *ppv = p as *mut c_void;
            }
            S_OK
        }
        "Windows.Xbox.Management.Deployment.DownloadableContentPackageManager" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: dlc_factory_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Input.Gamepad" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: gamepad_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Input.Controller" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: controller_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Input.InputManager" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: input_manager_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Input.NavigationController"
        | "Windows.Xbox.Input.BodyController" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: input_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Storage.ConnectedStorageSpace" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: connected_storage_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.UI.SystemUI" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: system_ui_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.Networking.SecureDeviceAssociationTemplate" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| {
                Box::into_raw(Box::new(SpeechDynObj { vtbl: sdat_statics_vtbl() })) as usize
            });
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.ApplicationModel.Store.Product" => {
            static OBJ: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let p = *OBJ.get_or_init(|| Box::into_raw(Box::new(SpeechDynObj { vtbl: store_product_statics_vtbl() })) as usize);
            *ppv = p as *mut c_void;
            S_OK
        }
        "Windows.Xbox.System.Internal.UserManager" => {
            *ppv = new_user_manager_statics();
            S_OK
        }
        "Microsoft.Xbox.GameChat.ChatManager" => {
            *ppv = new_chat_manager_factory();
            S_OK
        }
        _ => {
            let leaked: &'static str = Box::leak(class_name.to_string().into_boxed_str());
            crate::xlog_info!("era_xbox: providing generic WinRT factory for '{leaked}' ({riid})");
            *ppv = new_generic_xbox_factory(leaked);
            S_OK
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_and_blob_info_views_support_iiterable() {
        unsafe {
            let view = new_container_info_view(
                vec![
                    ("Slot0".to_string(), 4096, "Slot 0".to_string(), 12345),
                    ("Slot1".to_string(), 8192, "Slot 1".to_string(), 67890),
                ],
                false,
            );
            let iterable = com_qi(view, &IID_IITERABLE_CONTAINER_INFO);
            assert!(!iterable.is_null());
            assert_ne!(iterable, view);

            let vtbl = *(iterable as *const *const usize);
            let first: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(*vtbl.add(6));
            let mut iter: *mut c_void = ptr::null_mut();
            assert_eq!(first(iterable, &mut iter), S_OK);
            assert!(!iter.is_null());

            let ivtbl = *(iter as *const *const usize);
            let get_current: unsafe extern "system" fn(*mut c_void, *mut ContainerInfo) -> HRESULT =
                std::mem::transmute(*ivtbl.add(6));
            let get_has_current: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
                std::mem::transmute(*ivtbl.add(7));
            let move_next: unsafe extern "system" fn(*mut c_void, *mut u8) -> HRESULT =
                std::mem::transmute(*ivtbl.add(8));

            let mut collected = Vec::new();
            loop {
                let mut has = 0u8;
                assert_eq!(get_has_current(iter, &mut has), S_OK);
                if has == 0 {
                    break;
                }
                let mut info = ContainerInfo { name: ptr::null_mut(), total_size: 0 };
                assert_eq!(get_current(iter, &mut info), S_OK);
                collected.push((hstring_to_string(info.name), info.total_size));
                delete_hstring(info.name);
                let mut moved = 0u8;
                assert_eq!(move_next(iter, &mut moved), S_OK);
                if moved == 0 {
                    break;
                }
            }
            assert_eq!(collected, vec![("Slot0".to_string(), 4096), ("Slot1".to_string(), 8192)]);

            // Past-the-end get_Current must return E_BOUNDS.
            let mut past = ContainerInfo { name: ptr::null_mut(), total_size: 0 };
            assert_eq!(get_current(iter, &mut past), E_BOUNDS);

            com_release(iter);
            com_release(iterable);
            com_release(view);

            // BlobInfoView IIterable round-trip
            let bview = new_blob_info_view(vec![("Data".to_string(), 1024)]);
            let biter_iface = com_qi(bview, &IID_IITERABLE_BLOB_INFO);
            assert!(!biter_iface.is_null());
            assert_ne!(biter_iface, bview);
            let bvtbl = *(biter_iface as *const *const usize);
            let bfirst: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(*bvtbl.add(6));
            let mut biter: *mut c_void = ptr::null_mut();
            assert_eq!(bfirst(biter_iface, &mut biter), S_OK);
            let bivtbl = *(biter as *const *const usize);
            let bcurrent: unsafe extern "system" fn(*mut c_void, *mut BlobInfo) -> HRESULT =
                std::mem::transmute(*bivtbl.add(6));
            let mut binfo = BlobInfo { name: ptr::null_mut(), size: 0, _pad: 0 };
            assert_eq!(bcurrent(biter, &mut binfo), S_OK);
            assert_eq!(hstring_to_string(binfo.name), "Data");
            assert_eq!(binfo.size, 1024);
            delete_hstring(binfo.name);
            com_release(biter);
            com_release(biter_iface);
            com_release(bview);
        }
    }

    unsafe fn getter(obj: *mut c_void, slot: usize) -> *mut c_void {
        assert!(!obj.is_null());
        let vtbl = *(obj as *const *const usize);
        let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(*vtbl.add(slot));
        let mut out = ptr::null_mut();
        assert_eq!(get(obj, &mut out), S_OK);
        assert!(!out.is_null());
        out
    }

    #[test]
    fn user_rejects_unimplemented_probes_and_resolves_after_source_release() {
        unsafe {
            let user = &LOCAL_USER as *const _ as *mut c_void;
            for iid in [IID_INOMARSHAL, IID_IEQUATABLE, IID_IPRINTABLE, IID_IPROPERTY_VALUE, IID_ISTRINGABLE] {
                let mut out = user;
                assert_eq!(user_qi(user, &iid, &mut out), E_NOINTERFACE);
                assert!(out.is_null());
            }
            let source = com_qi(user, &IID_IWEAK_REFERENCE_SOURCE);
            assert!(!source.is_null());
            assert_ne!(source, user);
            assert_eq!(com_qi(source, &IID_IUNKNOWN), user);
            let weak = getter(source, 3);
            com_release(source);
            let vtbl = *(weak as *const *const usize);
            let resolve: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(*vtbl.add(3));
            let mut out = ptr::null_mut();
            assert_eq!(resolve(weak, &IID_IUSER, &mut out), S_OK);
            assert_eq!(out, user);
            assert_eq!(resolve(weak, &IID_IEQUATABLE, &mut out), E_NOINTERFACE);
            assert!(out.is_null());
            com_release(weak);
        }
    }

    #[test]
    fn offline_token_and_picture_operations_return_errors() {
        unsafe {
            let null = ptr::null_mut();
            let mut ops = [ptr::null_mut(); 4];
            assert_eq!(user_token_1(null, null, null, null, &mut ops[0]), S_OK);
            assert_eq!((USER_STATICS_VTBL.get_tok_2)(null, null, null, null, 0, ptr::null(), &mut ops[1]), S_OK);
            assert_eq!(user_token_3(null, null, null, null, null, &mut ops[2]), S_OK);
            assert_eq!(udi_pic_async(null, 0, null, &mut ops[3]), S_OK);
            for op in ops {
                assert!(!op.is_null());
                let info = com_qi(op, &IID_IASYNC_INFO);
                assert!(!info.is_null());
                let info_vtbl = *(info as *const *const usize);
                let get_status: unsafe extern "system" fn(*mut c_void, *mut i32) -> HRESULT =
                    std::mem::transmute(*info_vtbl.add(7));
                let get_error: unsafe extern "system" fn(*mut c_void, *mut HRESULT) -> HRESULT =
                    std::mem::transmute(*info_vtbl.add(8));
                let mut status = -1;
                assert_eq!(get_status(info, &mut status), S_OK);
                assert_eq!(status, 3);
                let mut error = S_OK;
                assert_eq!(get_error(info, &mut error), S_OK);
                assert_eq!(error, 0x8000_4005_u32 as i32);
                let op_vtbl = *(op as *const *const usize);
                let get_results: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT =
                    std::mem::transmute(*op_vtbl.add(8));
                let mut out = op;
                assert_eq!(get_results(op, &mut out), error);
                assert!(out.is_null());
                com_release(info);
                com_release(op);
            }
        }
    }

    #[test]
    fn internal_user_manager_rebinds_and_fails_rps_ticket_offline() {
        unsafe {
            let mgr = new_user_manager_statics();
            assert!(!mgr.is_null());
            let vtbl = *(mgr as *const *const usize);
            let rebind: unsafe extern "system" fn(*mut c_void, u64, u32) -> HRESULT =
                std::mem::transmute(*vtbl.add(6));
            assert_eq!(rebind(mgr, 0x1234, 1), S_OK);

            let get_rps: unsafe extern "system" fn(
                *mut c_void,
                HString,
                HString,
                HString,
                *mut *mut c_void,
            ) -> HRESULT = std::mem::transmute(*vtbl.add(8));
            let mut op: *mut c_void = mgr;
            assert_eq!(
                get_rps(mgr, ptr::null_mut(), ptr::null_mut(), ptr::null_mut(), &mut op),
                0x8000_4005_u32 as i32
            );
            assert!(op.is_null());
            com_release(mgr);
        }
    }

    #[test]
    fn association_template_exposes_name_and_initiator_socket() {
        unsafe {
            let mut factory = ptr::null_mut();
            assert_eq!(get_activation_factory("Windows.Xbox.Networking.SecureDeviceAssociationTemplate",
                &IID_IINSPECTABLE, &mut factory), S_OK);
            assert!(!factory.is_null());
            let factory_vtbl = *(factory as *const *const usize);
            let get_by_name: unsafe extern "system" fn(*mut c_void, HString, *mut *mut c_void) -> HRESULT =
                std::mem::transmute(*factory_vtbl.add(6));
            let requested = make_hstring("Default");
            let mut template = ptr::null_mut();
            assert_eq!(get_by_name(factory, requested, &mut template), S_OK);
            delete_hstring(requested);
            let name = getter(template, 12);
            assert_eq!(hstring_to_string(name), "Default");
            delete_hstring(name);
            let socket = getter(template, 13);
            let vtbl = *(socket as *const *const usize);
            let lower: unsafe extern "system" fn(*mut c_void, *mut u16) -> HRESULT =
                std::mem::transmute(*vtbl.add(8));
            let mut port = 0;
            assert_eq!(lower(socket, &mut port), S_OK);
            assert_eq!(port, 1000);
            for obj in [socket, template, factory] { com_release(obj); }
        }
    }

    #[test]
    fn offline_chat_exposes_performance_times_and_empty_users() {
        unsafe {
            let mut factory = ptr::null_mut();
            assert_eq!(get_activation_factory("Microsoft.Xbox.GameChat.ChatManager",
                &IID_IACTIVATION_FACTORY, &mut factory), S_OK);
            let manager = getter(factory, 6);
            let counters = getter(manager, 32);
            let time = getter(counters, 9);
            let vtbl = *(time as *const *const usize);
            let get_avg: unsafe extern "system" fn(*mut c_void, *mut f64) -> HRESULT =
                std::mem::transmute(*vtbl.add(7));
            let mut avg = 1.0;
            assert_eq!(get_avg(time, &mut avg), S_OK);
            assert_eq!(avg, 0.0);
            let users = getter(manager, 30);
            let users_vtbl = *(users as *const *const usize);
            let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*users_vtbl.add(7));
            let mut size = 1;
            assert_eq!(get_size(users, &mut size), S_OK);
            assert_eq!(size, 0);
            for obj in [users, time, counters, manager, factory] { com_release(obj); }
        }
    }

    #[test]
    fn offline_service_checks_the_eleventh_out_argument_before_the_fourteenth() {
        unsafe {
            let mut op: *mut c_void = ptr::null_mut();
            let out = &mut op as *mut *mut c_void as usize;
            let mut last: *mut c_void = ptr::null_mut();
            let fallback = &mut last as *mut *mut c_void as usize;
            assert_eq!(xlc_svc_async_stub(ptr::null_mut(), 1, 2, 3, 0, 1, 0, 1, 1, 1, 0x40, out, 0, 0, fallback), S_OK);
            assert!(!op.is_null());
            assert!(last.is_null());
            com_release(op);
            assert_eq!(xlc_svc_async_stub(ptr::null_mut(), 1, 2, 3, 0, 1, 0, 1, 1, 1, 0x40, 0, 0, 0, fallback), S_OK);
            assert!(!last.is_null());
            com_release(last);
        }
    }
}
