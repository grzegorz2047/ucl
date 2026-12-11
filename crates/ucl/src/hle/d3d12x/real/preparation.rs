//! Pipelines made before the title asks for them: the device of a preparation worker, and the driver's identity.
use super::*;

/// This process is a shader preparation worker (`prepare_device`): it keeps the driver's blob of
/// every graphics pipeline it builds on disk, whatever its size and time, and none in memory.
pub(super) static PREPARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A shader preparation worker's device (`shaders::graphics_worker`), made on the title's adapter:
/// adopted as the title's is, so `prepare_graphics` takes the title's path. Raw, kept for the
/// process.
pub(crate) fn prepare_device(device: ID3D12Device) -> usize {
    PREPARING.store(true, Ordering::Relaxed);
    let raw = device.into_raw();
    unsafe { adopt(raw, Kind::Device) };
    raw as usize
}

/// Scoped preparation device for in-process graphics preparation: adopts `device` while building
/// cached graphics pipelines, then restores `PREPARING`, releases any cached ABI root signatures
/// belonging to `device`, restores its original COM vtable, and drops the device so the host
/// process does not retain an extra D3D12 device or stale `PREPARING` state.
pub(crate) struct PreparedDevice {
    raw: usize,
    prev_preparing: bool,
}

impl PreparedDevice {
    pub(crate) fn new(device: ID3D12Device) -> Self {
        let prev_preparing = PREPARING.swap(true, Ordering::AcqRel);
        let raw = device.into_raw();
        unsafe { adopt(raw, Kind::Device) };
        Self { raw: raw as usize, prev_preparing }
    }

    pub(crate) fn raw(&self) -> usize {
        self.raw
    }
}

impl Drop for PreparedDevice {
    fn drop(&mut self) {
        PREPARING.store(self.prev_preparing, Ordering::Release);
        unsafe { release_prepared_device(self.raw) };
    }
}

pub(super) fn evict_abi_rs_for_device(dev_raw: usize) -> Vec<usize> {
    let mut stale = Vec::new();
    {
        let mut roots = ABI_RS_BY_DEV.lock().unwrap();
        if ABI_RS_DEV.load(Ordering::Acquire) == dev_raw {
            let prev = ABI_RS.swap(0, Ordering::AcqRel);
            ABI_RS_DEV.store(0, Ordering::Release);
            if prev != 0 {
                stale.push(prev);
            }
        }
        if let Some(prev) = roots.as_mut().and_then(|m| m.remove(&dev_raw)) {
            if prev != 0 {
                stale.push(prev);
            }
        }
    }
    {
        let mut samplers = ABI_RS_SAMPLERS.lock().unwrap();
        if let Some(map) = samplers.as_mut() {
            map.retain(|(d, _), rs| {
                if *d == dev_raw {
                    if *rs != 0 {
                        stale.push(*rs);
                    }
                    false
                } else {
                    true
                }
            });
        }
    }
    stale
}

unsafe fn release_prepared_device(dev_raw: usize) {
    // Release any two-pass compute pipelines queued onto `late_release` before releasing the
    // temporary preparation device.
    super::super::late_release::drain_known(true);
    for rs in evict_abi_rs_for_device(dev_raw) {
        drop(ID3D12RootSignature::from_raw(rs as *mut c_void));
    }
    let obj = dev_raw as *mut c_void;
    if !obj.is_null() {
        let table = vt(obj);
        if is_ext(table as usize) {
            let orig = *table.sub(1);
            *(obj as *mut usize) = orig;
        }
        drop(ID3D12Device::from_raw(obj));
    }
}

/// A title's graphics pipeline `desc` (`gfx_records::Record::desc`) built on `device`
/// (`prepare_device`) as the title's background build makes it (`build_graphics`): the
/// translation, DXC and driver blob caches on disk get what the title will ask for. The pipeline
/// is released; false: not made (noted in the log as the title's would be).
pub(crate) unsafe fn prepare_graphics(device: usize, desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, depth_bounds: bool) -> bool {
    let this = device as *mut c_void;
    let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateGraphicsPipelineState")));
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = with_switch_fallback(|| translated_graphics_pso_once(this, f, desc as *const _ as _, &pc_iid(Kind::PipelineState), &mut out, true, depth_bounds));
    let made = matches!(hr, Some(hr) if hr >= 0) && !out.is_null();
    if !out.is_null() {
        forget_pso(out as usize);
    }
    super::super::pso_async::release(out as usize);
    made
}

/// The adapter of `device` and its driver (vendor, device, subsystem, revision, user-mode
/// driver version), for the names of the driver blobs kept on disk: the driver refuses another
/// one's blob (it is compiled again), and two adapters sharing the cache (a GPU and the
/// software one) would take turns overwriting each other's files. None: not known (no blob of
/// its pipelines is kept on disk).
pub(super) fn driver_identity(device: *mut c_void) -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::*;
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&device) }?;
    let luid = unsafe { dev.GetAdapterLuid() };
    let key = (luid.HighPart, luid.LowPart);
    static IDS: OnceLock<Mutex<HashMap<(i32, u32), Option<u64>>>> = OnceLock::new();
    let mut ids = IDS.get_or_init(Default::default).lock().unwrap();
    *ids.entry(key).or_insert_with(|| unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(luid).ok()?;
        preparation_adapter_identity(&adapter)
    })
}

fn preparation_adapter_identity(adapter: &windows::Win32::Graphics::Dxgi::IDXGIAdapter) -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::*;
    let desc = unsafe { adapter.GetDesc().ok()? };
    let version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID).ok()? };
    let mut h = Fnv64::new();
    h.u32(desc.VendorId);
    h.u32(desc.DeviceId);
    h.u32(desc.SubSysId);
    h.u32(desc.Revision);
    h.u64(version as u64);
    Some(h.finish())
}

pub(crate) fn preparation_driver_identity(dev: &ID3D12Device) -> Option<u64> {
    driver_identity(dev.as_raw())
}

pub(crate) fn preparation_driver_identity_for_adapter(configured: &str) -> Option<u64> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let selector = crate::gpu::adapter::Selector::from_env_or(configured);
        let adapter: IDXGIAdapter = if selector == crate::gpu::adapter::Selector::Warp {
            factory.EnumWarpAdapter().ok()?
        } else {
            crate::gpu::adapter::candidates(&factory, &selector).into_iter().next()?.0.cast().ok()?
        };
        preparation_adapter_identity(&adapter)
    }
}

fn wine_runtime_identity(agility_sdk: Option<u32>) -> u64 {
    static WINE_BASE: OnceLock<u64> = OnceLock::new();
    let base = *WINE_BASE.get_or_init(|| {
        let mut h = Fnv64::new();
        h.u32(1);
        let wine_ver: Option<String> = unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr() as *const u8);
            GetProcAddress(ntdll, c"wine_get_version".as_ptr() as *const u8).and_then(|sym| {
                let f: unsafe extern "C" fn() -> *const std::ffi::c_char = std::mem::transmute(sym);
                let ptr = f();
                (!ptr.is_null()).then(|| std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned())
            })
        };
        match wine_ver.as_deref() {
            Some(ver) => {
                h.u32(1);
                h.u64(ver.len() as u64);
                h.bytes(ver.as_bytes());
            }
            None => h.u32(0),
        }
        for var in [
            "VKD3D_FEATURE_LEVEL",
            "VKD3D_CONFIG",
            "RADV_PERFTEST",
            "RADV_DEBUG",
            "MESA_VK_VERSION_OVERRIDE",
        ] {
            match std::env::var(var) {
                Ok(val) => {
                    h.u32(1);
                    h.u64(val.len() as u64);
                    h.bytes(val.as_bytes());
                }
                Err(_) => h.u32(0),
            }
        }
        h.finish()
    });
    let mut h = Fnv64::new();
    h.u64(base);
    match agility_sdk {
        Some(ver) => {
            h.u32(1);
            h.u32(ver);
        }
        None => h.u32(0),
    }
    h.finish()
}

fn scope_from_adapter_identity(adapter_driver: Option<u64>) -> driver_cache::DriverCacheScope {
    let Some(adapter_driver) = adapter_driver else {
        return driver_cache::DriverCacheScope::Unknown;
    };
    let agility_sdk = crate::gpu::agility::loaded().map(|(version, _)| version);
    if crate::util::under_wine() {
        driver_cache::DriverCacheScope::WineVkd3d {
            adapter_driver,
            runtime_id: wine_runtime_identity(agility_sdk),
        }
    } else {
        driver_cache::DriverCacheScope::WindowsD3d12 {
            adapter_driver,
            agility_sdk,
        }
    }
}

/// Active driver-blob cache scope for `device` (backend, D3D12/Agility or Wine/vkd3d runtime,
/// adapter, and UMD driver version). Returns `DriverCacheScope::Unknown` when adapter/driver
/// identity cannot be reliably determined.
pub(super) fn driver_cache_scope(device: *mut c_void) -> driver_cache::DriverCacheScope {
    scope_from_adapter_identity(driver_identity(device))
}

pub(crate) fn preparation_driver_cache_scope(dev: &ID3D12Device) -> driver_cache::DriverCacheScope {
    scope_from_adapter_identity(preparation_driver_identity(dev))
}

pub(crate) fn preparation_driver_cache_scope_for_adapter(configured: &str) -> driver_cache::DriverCacheScope {
    scope_from_adapter_identity(preparation_driver_identity_for_adapter(configured))
}
