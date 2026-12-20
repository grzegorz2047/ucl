//! The stand-ins of pipelines not built yet (`pso_async`) share the driver's pipelines.
//!
//! A title gets an object of its own for each pipeline it makes, and a lazy one may never be
//! built. With a driver pipeline behind each of them a retail title's ~82 000 pipelines left
//! ~90 000 copies of the dummy shaders' programs on the process heap (4.8 GB in all). A stand-in
//! draws nothing whatever its state is, so those that differ only in what cannot matter (`Key`)
//! get one driver pipeline, and the title a small object (`Shell`) that is never given to the
//! driver: `pso_async::resolve` and its kin return the driver pipeline in its place.
//!
//! `UCL_SHARED_STANDINS=0`: off (a driver pipeline for each, as the title's own object).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::core::{Interface, IUnknown, GUID};
use windows::Win32::Graphics::Direct3D::WKPDID_D3DDebugObjectNameW;
use windows::Win32::Graphics::Direct3D12::{ID3D12DeviceChild, ID3D12Object, ID3D12Pageable, ID3D12PipelineState};

use crate::util::{HRESULT, E_INVALIDARG, E_NOINTERFACE, S_OK};

const DXGI_ERROR_NOT_FOUND: HRESULT = 0x887A_0002u32 as HRESULT;
const DXGI_ERROR_MORE_DATA: HRESULT = 0x887A_0003u32 as HRESULT;

pub fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    // (console-shaped lists give the PC list their pipelines' objects themselves)
    *E.get_or_init(|| std::env::var("UCL_SHARED_STANDINS").map_or(true, |v| v != "0") && !super::console_list::enabled())
}

/// What a driver pipeline must agree on with the pipelines it stands in for: the device, the
/// root signature and what the output merger checks.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    pub device: usize,
    pub root_signature: usize,
    pub kind: u8,
    pub state: Vec<u8>,
}

/// A driver pipeline and the root signature it was made with, held by the shells it stands for.
struct Shared {
    pipeline: usize,
    root_signature: usize,
}

impl Drop for Shared {
    fn drop(&mut self) {
        unsafe {
            // (lists in flight may bind it: it goes once the queues are past them, as UCL's other
            // pipelines do – `late_release::hold_pipeline`)
            let_go(self.pipeline);
            if self.root_signature != 0 {
                unref(self.root_signature);
            }
        }
    }
}

mod join;

static SHARED: Mutex<Option<HashMap<Key, Weak<Shared>>>> = Mutex::new(None);
static LIVE_SHELLS: AtomicUsize = AtomicUsize::new(0);
static PRIVATE_DATA_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_TOUCH_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn touch_telemetry() {
    LAST_TOUCH_MS.store(crate::ram_telemetry::now_ms().saturating_add(1), Ordering::Relaxed);
}

#[inline]
fn data_bytes(d: &Data) -> u64 {
    match d {
        Data::Bytes(b) => b.len() as u64,
        Data::Interface(_) => std::mem::size_of::<usize>() as u64,
    }
}

fn sub_private_data_bytes(bytes: u64) {
    if bytes == 0 {
        return;
    }
    let _ = PRIVATE_DATA_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

/// Cheap RAM telemetry snapshot: `(live_shells, estimated_bytes, last_touch_ms)`.
pub(crate) fn ram_telemetry_stats() -> (usize, u64, Option<u64>) {
    let shells = LIVE_SHELLS.load(Ordering::Relaxed);
    let base = (shells as u64).saturating_mul(std::mem::size_of::<Shell>() as u64);
    let priv_bytes = PRIVATE_DATA_BYTES.load(Ordering::Relaxed);
    let raw_touch = LAST_TOUCH_MS.load(Ordering::Relaxed);
    (shells, base.saturating_add(priv_bytes), (raw_touch > 0).then(|| raw_touch - 1))
}

/// A driver pipeline no shell stands on any more is let go (its reference is taken over).
fn let_go(pipeline: usize) {
    // (a test keeps what would be held, on its own thread)
    #[cfg(test)]
    if tests::LET_GO.with(|l| l.borrow_mut().as_mut().map(|v| v.push(pipeline)).is_some()) {
        return;
    }
    super::late_release::hold_pipeline(pipeline);
}

unsafe fn method(obj: usize, slot: usize) -> usize {
    *(*(obj as *const *const usize)).add(slot)
}

unsafe fn addref(obj: usize) {
    let f: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(method(obj, 1));
    f(obj);
}

unsafe fn unref(obj: usize) {
    let f: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(method(obj, 2));
    f(obj);
}

/// A title's object for a pipeline, and the driver pipeline that stands in for it. `make` makes
/// that one (its reference is taken over) when no other stand-in of `key` is alive.
///
/// # Safety
/// `key.root_signature` is 0 or a live object; `make` returns a live pipeline or an error.
pub unsafe fn shell(key: Key, make: impl FnOnce() -> Result<usize, HRESULT>) -> Result<(*mut c_void, usize), HRESULT> {
    let found = SHARED.lock().unwrap().as_ref().and_then(|m| m.get(&key)).and_then(Weak::upgrade);
    let (found, ticket) = if found.is_none() && join::enabled() {
        join::probe(&key, join::LIMIT)
    } else {
        (found, None)
    };
    let shared = match found {
        Some(s) => s,
        None => {
            // Outside the lock: the driver's call; if another thread filled `key` meanwhile,
            // reuse the winner and release the redundant driver pipeline outside the lock.
            let pipeline = make()?;
            let mut g = SHARED.lock().unwrap();
            let m = g.get_or_insert_with(HashMap::new);
            if let Some(existing) = m.get(&key).and_then(Weak::upgrade) {
                drop(g);
                unref(pipeline);
                existing
            } else {
                if key.root_signature != 0 { addref(key.root_signature); }
                let s = Arc::new(Shared { pipeline, root_signature: key.root_signature });
                if m.len() >= 64 && m.len().is_power_of_two() { m.retain(|_, w| w.strong_count() != 0); }
                let grew = m.insert(key, Arc::downgrade(&s)).is_none();
                let n = m.len();
                drop(g);
                if grew && n.is_power_of_two() {
                    crate::xlog_info!("D3D12.X: {n} driver pipelines stand in for the pipelines not built yet");
                }
                s
            }
        }
    };
    if let Some(ticket) = ticket {
        ticket.publish(&shared);
    }
    let pipeline = shared.pipeline;
    let p = Box::into_raw(Box::new(Shell { vtable: vtable() as *const usize, refs: AtomicU32::new(1), shared, data: Mutex::new(Vec::new()) }));
    if crate::ram_telemetry::enabled() {
        LIVE_SHELLS.fetch_add(1, Ordering::Relaxed);
        touch_telemetry();
    }
    Ok((p as *mut c_void, pipeline))
}

/// ID3D12PipelineState as the title sees it.
#[repr(C)]
struct Shell {
    vtable: *const usize,
    refs: AtomicU32,
    shared: Arc<Shared>,
    /// private data (an object's own: the driver pipeline is shared)
    data: Mutex<Vec<(u128, Data)>>,
}

enum Data {
    Bytes(Vec<u8>),
    /// an interface, with a reference
    Interface(usize),
}

impl Drop for Data {
    fn drop(&mut self) {
        if let Data::Interface(p) = self {
            unsafe { unref(*p) };
        }
    }
}

fn is_pipeline_iid(iid: &GUID) -> bool {
    [IUnknown::IID, ID3D12Object::IID, ID3D12DeviceChild::IID, ID3D12Pageable::IID, ID3D12PipelineState::IID].contains(iid)
}

unsafe extern "system" fn query_interface(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    if ppv.is_null() { return E_INVALIDARG; }
    *ppv = std::ptr::null_mut();
    if riid.is_null() { return E_INVALIDARG; }
    if !is_pipeline_iid(&*riid) { return E_NOINTERFACE; }
    // `Shell`'s vtable implements the five single-inheritance pipeline IIDs (`IUnknown` through
    // `ID3D12PipelineState`). Real `d3d12.dll` pipeline objects can return a subobject pointer
    // distinct from `pipeline` for base IIDs, so accept any non-null success from the driver,
    // release that driver reference, and return `this`.
    let pipeline = (&*(this as *const Shell)).shared.pipeline;
    let f: unsafe extern "system" fn(usize, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(method(pipeline, 0));
    let mut out = std::ptr::null_mut();
    let hr = f(pipeline, riid, &mut out);
    if hr < 0 { return hr; }
    if out.is_null() { return E_NOINTERFACE; }
    unref(out as usize);
    add_ref(this);
    *ppv = this;
    S_OK
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    (&*(this as *const Shell)).refs.fetch_add(1, Ordering::AcqRel) + 1
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    let n = (&*(this as *const Shell)).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        super::real::standin_released(this as usize);
        let mut boxed = Box::from_raw(this as *mut Shell);
        if crate::ram_telemetry::enabled() {
            let freed: u64 = boxed
                .data
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(_, d)| data_bytes(d))
                .sum();
            sub_private_data_bytes(freed);
            let _ = LIVE_SHELLS.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(1))
            });
            touch_telemetry();
        }
        drop(boxed);
    }
    n
}

unsafe extern "system" fn get_private_data(this: *mut c_void, guid: *const GUID, size: *mut u32, out: *mut u8) -> HRESULT {
    if guid.is_null() || size.is_null() {
        return E_INVALIDARG;
    }
    let data = (&*(this as *const Shell)).data.lock().unwrap();
    let Some((_, d)) = data.iter().find(|(g, _)| *g == (*guid).to_u128()) else {
        *size = 0;
        return DXGI_ERROR_NOT_FOUND;
    };
    let interface;
    let bytes: &[u8] = match d {
        Data::Bytes(b) => b,
        Data::Interface(p) => {
            interface = p.to_le_bytes();
            &interface
        }
    };
    let room = std::mem::replace(&mut *size, bytes.len() as u32) as usize;
    if out.is_null() {
        return S_OK;
    }
    if room < bytes.len() {
        return DXGI_ERROR_MORE_DATA;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
    if let Data::Interface(p) = d {
        addref(*p);
    }
    S_OK
}

unsafe fn put(this: *mut c_void, guid: *const GUID, d: Option<Data>) -> HRESULT {
    if guid.is_null() {
        return E_INVALIDARG;
    }
    let id = (*guid).to_u128();
    let track = crate::ram_telemetry::enabled();
    let new_bytes = if track { d.as_ref().map_or(0, data_bytes) } else { 0 };
    let old = {
        let mut data = (&*(this as *const Shell)).data.lock().unwrap();
        let old = data.iter().position(|(g, _)| *g == id).map(|i| data.swap_remove(i));
        if let Some(d) = d {
            data.push((id, d));
        }
        old
    };
    if track {
        let old_bytes = old.as_ref().map_or(0, |(_, od)| data_bytes(od));
        if new_bytes > old_bytes {
            PRIVATE_DATA_BYTES.fetch_add(new_bytes - old_bytes, Ordering::Relaxed);
        } else if old_bytes > new_bytes {
            sub_private_data_bytes(old_bytes - new_bytes);
        }
        touch_telemetry();
    }
    // (outside the lock: an interface's Release is the title's code)
    drop(old);
    S_OK
}

unsafe extern "system" fn set_private_data(this: *mut c_void, guid: *const GUID, size: u32, data: *const u8) -> HRESULT {
    if guid.is_null() || (size != 0 && data.is_null()) { return E_INVALIDARG; }
    put(this, guid, (size != 0).then(|| Data::Bytes(std::slice::from_raw_parts(data, size as usize).to_vec())))
}

unsafe extern "system" fn set_private_data_interface(this: *mut c_void, guid: *const GUID, obj: usize) -> HRESULT {
    if guid.is_null() { return E_INVALIDARG; }
    if obj != 0 {
        addref(obj);
    }
    put(this, guid, (obj != 0).then_some(Data::Interface(obj)))
}

unsafe extern "system" fn set_name(this: *mut c_void, name: *const u16) -> HRESULT {
    if name.is_null() { return E_INVALIDARG; }
    let mut len = 0usize;
    while *name.add(len) != 0 { len += 1; }
    let bytes = std::slice::from_raw_parts(name as *const u8, (len + 1) * std::mem::size_of::<u16>());
    put(this, &WKPDID_D3DDebugObjectNameW, Some(Data::Bytes(bytes.to_vec())))
}

unsafe extern "system" fn get_device(this: *mut c_void, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let pipeline = (&*(this as *const Shell)).shared.pipeline;
    let f: unsafe extern "system" fn(usize, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(method(pipeline, 7));
    f(pipeline, riid, ppv)
}

unsafe extern "system" fn get_cached_blob(this: *mut c_void, ppv: *mut *mut c_void) -> HRESULT {
    let pipeline = (&*(this as *const Shell)).shared.pipeline;
    let f: unsafe extern "system" fn(usize, *mut *mut c_void) -> HRESULT = std::mem::transmute(method(pipeline, 8));
    f(pipeline, ppv)
}

const SLOTS: usize = 64;

fn vtable() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        let known: [usize; 9] = [
            query_interface as usize,
            add_ref as usize,
            release as usize,
            get_private_data as usize,
            set_private_data as usize,
            set_private_data_interface as usize,
            set_name as usize,
            get_device as usize,
            get_cached_blob as usize,
        ];
        let v: Vec<usize> = (0..SLOTS)
            .map(|i| known.get(i).copied().unwrap_or_else(|| crate::stubs::make_stub_info("d3d12_xs.dll", &format!("ID3D12PipelineState(stand-in)::#{i}"), 0).0))
            .collect();
        Box::leak(v.into_boxed_slice()).as_ptr() as usize
    })
}

#[cfg(test)]
mod tests;
