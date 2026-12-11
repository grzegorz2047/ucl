//! Fallback in-memory `ID3D12ShaderCacheSession` when the PC runtime refuses
//! `ID3D12Device9::CreateShaderCacheSession` (e.g. `E_INVALIDARG` / `E_NOTIMPL` under
//! vkd3d-proton or with unsupported flags, #1108).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::{Interface, GUID, IUnknown};
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::{E_INVALIDARG, E_NOINTERFACE, E_NOT_SUFFICIENT_BUFFER, E_POINTER, HRESULT, S_FALSE, S_OK};

const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002u32 as i32;
/// Cap per fallback session store so an unbounded stream of blobs cannot exhaust RAM.
const MAX_STORE_BYTES: usize = 32 << 20;

struct Store {
    entries: HashMap<Vec<u8>, Vec<u8>>,
    bytes: usize,
}

impl Store {
    fn new() -> Self {
        Self { entries: HashMap::new(), bytes: 0 }
    }

    fn insert(&mut self, key: Vec<u8>, val: Vec<u8>) {
        if let Some(old) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(key.len() + old.len());
        }
        let cost = key.len().saturating_add(val.len());
        if self.bytes.saturating_add(cost) > MAX_STORE_BYTES {
            return;
        }
        self.bytes += cost;
        self.entries.insert(key, val);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

fn disk_stores() -> &'static Mutex<HashMap<(u128, u64), Arc<Mutex<Store>>>> {
    static S: OnceLock<Mutex<HashMap<(u128, u64), Arc<Mutex<Store>>>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

#[repr(C)]
struct Session {
    vtbl: *const [usize; 12],
    refs: AtomicU32,
    device: *mut c_void,
    desc: D3D12_SHADER_CACHE_SESSION_DESC,
    store: Arc<Mutex<Store>>,
    shared_key: Option<(u128, u64)>,
    delete_on_destroy: AtomicBool,
}

fn vtbl() -> &'static [usize; 12] {
    static V: OnceLock<[usize; 12]> = OnceLock::new();
    V.get_or_init(|| [
        qi as usize,
        add_ref as usize,
        release as usize,
        get_private_data as usize,
        set_private_data as usize,
        set_private_data_interface as usize,
        set_name as usize,
        get_device as usize,
        find_value as usize,
        store_value as usize,
        set_delete_on_destroy as usize,
        get_desc as usize,
    ])
}

fn answers(iid: &GUID) -> bool {
    [IUnknown::IID, ID3D12Object::IID, ID3D12DeviceChild::IID, ID3D12ShaderCacheSession::IID].contains(iid)
}

/// Create an in-memory `ID3D12ShaderCacheSession` for `device` when the PC runtime rejected
/// `CreateShaderCacheSession(desc, riid, ppv)`.
pub(super) unsafe fn create_fallback(
    device: *mut c_void,
    desc: *const D3D12_SHADER_CACHE_SESSION_DESC,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if desc.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    let iid = &*riid;
    if !answers(iid) {
        return E_NOINTERFACE;
    }
    if ppv.is_null() {
        return S_FALSE;
    }
    let d = desc.read_unaligned();
    let (store, shared_key) = if d.Mode == D3D12_SHADER_CACHE_MODE_DISK {
        let key = (d.Identifier.to_u128(), d.Version);
        let mut g = disk_stores().lock().unwrap();
        let s = g.entry(key).or_insert_with(|| Arc::new(Mutex::new(Store::new()))).clone();
        (s, Some(key))
    } else {
        (Arc::new(Mutex::new(Store::new())), None)
    };
    if !device.is_null() {
        if let Some(dev) = ID3D12Device::from_raw_borrowed(&device) {
            std::mem::forget(dev.clone());
        }
    }
    let obj = Box::new(Session {
        vtbl: vtbl(),
        refs: AtomicU32::new(1),
        device,
        desc: d,
        store,
        shared_key,
        delete_on_destroy: AtomicBool::new(false),
    });
    *ppv = Box::into_raw(obj) as *mut c_void;
    S_OK
}

unsafe extern "system" fn qi(this: *mut Session, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = std::ptr::null_mut();
    if riid.is_null() {
        return E_INVALIDARG;
    }
    if answers(&*riid) {
        (*this).refs.fetch_add(1, Ordering::AcqRel);
        *ppv = this as *mut c_void;
        return S_OK;
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut Session) -> u32 {
    (*this).refs.fetch_add(1, Ordering::AcqRel) + 1
}

unsafe extern "system" fn release(this: *mut Session) -> u32 {
    let prev = (*this).refs.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let boxed = Box::from_raw(this);
        if boxed.delete_on_destroy.load(Ordering::Acquire) {
            boxed.store.lock().unwrap().clear();
            if let Some(k) = boxed.shared_key {
                disk_stores().lock().unwrap().remove(&k);
            }
        }
        if !boxed.device.is_null() {
            drop(ID3D12Device::from_raw(boxed.device));
        }
        return 0;
    }
    prev - 1
}

unsafe extern "system" fn get_private_data(_this: *mut Session, _guid: *const GUID, size: *mut u32, _data: *mut c_void) -> HRESULT {
    if !size.is_null() {
        *size = 0;
    }
    DXGI_ERROR_NOT_FOUND
}

unsafe extern "system" fn set_private_data(_this: *mut Session, _guid: *const GUID, _size: u32, _data: *const c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn set_private_data_interface(_this: *mut Session, _guid: *const GUID, _data: *const c_void) -> HRESULT {
    S_OK
}

unsafe extern "system" fn set_name(_this: *mut Session, _name: *const u16) -> HRESULT {
    S_OK
}

unsafe extern "system" fn get_device(this: *mut Session, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = std::ptr::null_mut();
    if riid.is_null() || (*this).device.is_null() {
        return E_INVALIDARG;
    }
    let dev_vt = *((*this).device as *const *const usize);
    let dev_qi: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*dev_vt);
    dev_qi((*this).device, riid, ppv)
}

unsafe extern "system" fn find_value(
    this: *mut Session,
    key: *const c_void,
    key_size: u32,
    val: *mut c_void,
    val_size: *mut u32,
) -> HRESULT {
    if key.is_null() || key_size == 0 || val_size.is_null() {
        return E_INVALIDARG;
    }
    let k = std::slice::from_raw_parts(key as *const u8, key_size as usize);
    let g = (*this).store.lock().unwrap();
    let Some(found) = g.entries.get(k) else {
        return DXGI_ERROR_NOT_FOUND;
    };
    let need = found.len() as u32;
    if val.is_null() {
        *val_size = need;
        return S_OK;
    }
    if *val_size < need {
        *val_size = need;
        return E_NOT_SUFFICIENT_BUFFER;
    }
    if need > 0 {
        std::ptr::copy_nonoverlapping(found.as_ptr(), val as *mut u8, found.len());
    }
    *val_size = need;
    S_OK
}

unsafe extern "system" fn store_value(
    this: *mut Session,
    key: *const c_void,
    key_size: u32,
    val: *const c_void,
    val_size: u32,
) -> HRESULT {
    if key.is_null() || key_size == 0 || (val.is_null() && val_size > 0) {
        return E_INVALIDARG;
    }
    let k = std::slice::from_raw_parts(key as *const u8, key_size as usize).to_vec();
    let v = if val_size == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(val as *const u8, val_size as usize).to_vec()
    };
    (*this).store.lock().unwrap().insert(k, v);
    S_OK
}

unsafe extern "system" fn set_delete_on_destroy(this: *mut Session) {
    (*this).delete_on_destroy.store(true, Ordering::Release);
}

unsafe extern "system" fn get_desc(
    this: *mut Session,
    out: *mut D3D12_SHADER_CACHE_SESSION_DESC,
) -> *mut D3D12_SHADER_CACHE_SESSION_DESC {
    if !out.is_null() {
        out.write((*this).desc);
    }
    out
}

#[cfg(test)]
mod tests;
