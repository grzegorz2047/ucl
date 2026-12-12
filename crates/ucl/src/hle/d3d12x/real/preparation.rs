//! Pipelines made before the title asks for them: the device of a preparation worker, and the driver's identity.
use super::*;

/// This process is a shader preparation worker (`prepare_device`): it keeps the driver's blob of
/// every graphics pipeline it builds on disk, whatever its size and time, and none in memory.
pub(super) static PREPARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Probe read-only D3D12 device capability flags that influence shader translation and PSO
/// descriptors (`OPTIONS4` native 16-bit ops, `OPTIONS` logic ops, `OPTIONS2/3/14` stream caps,
/// `OPTIONS16` dynamic depth bias) so offline preparation produces the exact same DXIL and PSO
/// cache keys as the live runtime device.
pub(crate) fn probe_preparation_device_caps(device: &ID3D12Device) {
    super::super::device_x::probe_dynamic_depth_bias(device);
    probe_native_16bit_ops(device);
    probe_stream_caps(device);
    probe_logic_op(device);
}

/// A shader preparation worker's device (`shaders::graphics_worker`), made on the title's adapter:
/// adopted as the title's is, so `prepare_graphics` takes the title's path. Raw, kept for the
/// process.
pub(crate) fn prepare_device(device: ID3D12Device) -> usize {
    probe_preparation_device_caps(&device);
    PREPARING.store(true, Ordering::Relaxed);
    let raw = device.into_raw();
    unsafe {
        adopt(raw, Kind::Device);
        preprime_abi_roots(raw);
    }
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
        probe_preparation_device_caps(&device);
        let prev_preparing = PREPARING.swap(true, Ordering::AcqRel);
        let raw = device.into_raw();
        unsafe {
            adopt(raw, Kind::Device);
            preprime_abi_roots(raw);
        }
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

/// File and PE-header identity for a loaded D3D12 runtime module (such as vkd3d-proton's
/// `d3d12.dll` and `d3d12core.dll`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Vkd3dModuleIdentity {
    file_size: u64,
    time_date_stamp: u32,
    size_of_image: u32,
    checksum: u32,
    content_hash: u64,
}

/// Probed runtime module identities for `d3d12.dll` and `d3d12core.dll`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Vkd3dModules {
    d3d12: Option<Vkd3dModuleIdentity>,
    d3d12core: Option<Vkd3dModuleIdentity>,
}

const WINE_ENV_VARS: [&str; 5] = [
    "VKD3D_FEATURE_LEVEL",
    "VKD3D_CONFIG",
    "RADV_PERFTEST",
    "RADV_DEBUG",
    "MESA_VK_VERSION_OVERRIDE",
];

/// Cap full-file content hashing at 64 MiB (well above real `d3d12.dll` / `d3d12core.dll`
/// binaries) while still including exact `file_size` and PE header fields.
const MAX_VKD3D_MODULE_HASH_BYTES: usize = 64 << 20;
const PE_HEADER_PROBE_BYTES: usize = 8192;

fn read_le_u16(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Extract `(TimeDateStamp, SizeOfImage, CheckSum)` from a PE32 or PE32+ image prefix.
/// Returns `(0, 0, 0)` when the prefix is truncated or not a PE image.
fn parse_pe_identity_fields(bytes: &[u8]) -> (u32, u32, u32) {
    let Some(mz) = read_le_u16(bytes, 0) else { return (0, 0, 0); };
    if mz != 0x5A4D {
        return (0, 0, 0);
    }
    let Some(nt) = read_le_u32(bytes, 0x3C).map(|v| v as usize) else { return (0, 0, 0); };
    let Some(pe_sig) = read_le_u32(bytes, nt) else { return (0, 0, 0); };
    if pe_sig != 0x0000_4550 {
        return (0, 0, 0);
    }
    let Some(coff) = nt.checked_add(4) else { return (0, 0, 0); };
    let Some(time_date_stamp) = read_le_u32(bytes, coff.saturating_add(4)) else { return (0, 0, 0); };
    let Some(opt_size) = read_le_u16(bytes, coff.saturating_add(16)).map(usize::from) else { return (0, 0, 0); };
    if opt_size < 68 {
        return (time_date_stamp, 0, 0);
    }
    let Some(opt) = coff.checked_add(20) else { return (time_date_stamp, 0, 0); };
    let Some(magic) = read_le_u16(bytes, opt) else { return (time_date_stamp, 0, 0); };
    if magic != 0x10B && magic != 0x20B {
        return (time_date_stamp, 0, 0);
    }
    let size_of_image = read_le_u32(bytes, opt.saturating_add(56)).unwrap_or(0);
    let checksum = read_le_u32(bytes, opt.saturating_add(64)).unwrap_or(0);
    (time_date_stamp, size_of_image, checksum)
}

fn probe_pe_module_reader(file_size: u64, reader: &mut impl std::io::Read) -> Option<Vkd3dModuleIdentity> {
    if file_size == 0 {
        return None;
    }
    let cap = usize::try_from(file_size).unwrap_or(PE_HEADER_PROBE_BYTES).min(PE_HEADER_PROBE_BYTES);
    let mut header = Vec::with_capacity(cap);
    let mut buf = [0u8; 16_384];
    let mut h = Fnv64::new();
    let mut hashed = 0usize;
    while hashed < MAX_VKD3D_MODULE_HASH_BYTES {
        let want = buf.len().min(MAX_VKD3D_MODULE_HASH_BYTES - hashed);
        let n = match reader.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        let chunk = &buf[..n];
        if header.len() < PE_HEADER_PROBE_BYTES {
            let take = (PE_HEADER_PROBE_BYTES - header.len()).min(chunk.len());
            header.extend_from_slice(&chunk[..take]);
        }
        h.bytes(chunk);
        hashed += n;
    }
    if hashed == 0 {
        return None;
    }
    let (time_date_stamp, size_of_image, checksum) = parse_pe_identity_fields(&header);
    Some(Vkd3dModuleIdentity {
        file_size,
        time_date_stamp,
        size_of_image,
        checksum,
        content_hash: h.finish(),
    })
}

fn probe_pe_module_file(path: &std::path::Path) -> Option<Vkd3dModuleIdentity> {
    crate::vfs_hooks::without_vfs(|| {
        let mut file = std::fs::File::open(path).ok()?;
        let file_size = file.metadata().ok()?.len();
        probe_pe_module_reader(file_size, &mut file)
    })
}

unsafe fn loaded_module_handle(name: *const u16) -> Option<usize> {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let h = GetModuleHandleW(name);
    (!h.is_null()).then_some(h as usize)
}

unsafe fn module_path_from_handle(handle: usize) -> Option<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    let mut buf = [0u16; 1024];
    let n = GetModuleFileNameW(handle as *mut c_void, buf.as_mut_ptr(), buf.len() as u32) as usize;
    if n > 0 && n < buf.len() {
        return Some(std::path::PathBuf::from(std::ffi::OsString::from_wide(&buf[..n])));
    }
    if n >= buf.len() {
        let mut big = vec![0u16; 32_768];
        let n2 = GetModuleFileNameW(handle as *mut c_void, big.as_mut_ptr(), big.len() as u32) as usize;
        if n2 > 0 && n2 < big.len() {
            return Some(std::path::PathBuf::from(std::ffi::OsString::from_wide(&big[..n2])));
        }
    }
    None
}

fn normalize_win_path(raw: &str) -> String {
    let mut s = raw.replace('/', "\\").to_ascii_lowercase();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        s = stripped.to_string();
    }
    s
}

/// Whether `path` points directly to a DLL inside Windows' `System32` directory.
fn is_windows_system32_path(path: &std::path::Path, system_root: Option<&str>) -> bool {
    let norm = normalize_win_path(&path.to_string_lossy());
    let Some((dir, file)) = norm.rsplit_once('\\') else {
        return false;
    };
    if file.is_empty() {
        return false;
    }
    if let Some(root) = system_root.map(str::trim).filter(|r| !r.is_empty()) {
        let root_norm = normalize_win_path(root);
        let root_norm = root_norm.trim_end_matches('\\');
        if dir == format!("{root_norm}\\system32") {
            return true;
        }
    }
    dir.ends_with("\\windows\\system32")
}

/// Whether loaded `d3d12.dll` / `d3d12core.dll` module paths indicate a non-System32 runtime
/// override (such as drop-in vkd3d-proton on Windows). Native Windows Agility SDK places
/// `D3D12Core.dll` outside `System32` while `d3d12.dll` stays in `System32`, so a non-System32
/// `d3d12core.dll` is only treated as a non-Windows runtime when `agility_sdk` is `None`.
fn is_non_system32_d3d12_runtime(
    d3d12_path: Option<&std::path::Path>,
    d3d12core_path: Option<&std::path::Path>,
    agility_sdk: Option<u32>,
    system_root: Option<&str>,
) -> bool {
    if d3d12_path.is_some_and(|p| !is_windows_system32_path(p, system_root)) {
        return true;
    }
    agility_sdk.is_none()
        && d3d12core_path.is_some_and(|p| !is_windows_system32_path(p, system_root))
}

fn is_non_system32_loaded_runtime(agility_sdk: Option<u32>) -> bool {
    let h_d3d12 = unsafe { loaded_module_handle(windows_sys::w!("d3d12.dll")) };
    let h_d3d12core = unsafe { loaded_module_handle(windows_sys::w!("d3d12core.dll")) };
    let key = (h_d3d12, h_d3d12core, agility_sdk.is_some());
    static CACHE: OnceLock<Mutex<Option<((Option<usize>, Option<usize>, bool), bool)>>> = OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some((cached_key, result)) = *cache {
        if cached_key == key {
            return result;
        }
    }
    let d3d12_path = h_d3d12.and_then(|h| unsafe { module_path_from_handle(h) });
    let d3d12core_path = h_d3d12core.and_then(|h| unsafe { module_path_from_handle(h) });
    let system_root = std::env::var("SystemRoot").ok();
    let result = is_non_system32_d3d12_runtime(
        d3d12_path.as_deref(),
        d3d12core_path.as_deref(),
        agility_sdk,
        system_root.as_deref(),
    );
    *cache = Some((key, result));
    result
}

fn probe_loaded_vkd3d_modules() -> Vkd3dModules {
    let h_d3d12 = unsafe { loaded_module_handle(windows_sys::w!("d3d12.dll")) };
    let h_d3d12core = unsafe { loaded_module_handle(windows_sys::w!("d3d12core.dll")) };
    let key = (h_d3d12, h_d3d12core);
    static CACHE: OnceLock<Mutex<Option<((Option<usize>, Option<usize>), Vkd3dModules)>>> = OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some((cached_key, modules)) = *cache {
        if cached_key == key {
            return modules;
        }
    }
    let d3d12_path = h_d3d12.and_then(|h| unsafe { module_path_from_handle(h) });
    let d3d12core_path = h_d3d12core
        .and_then(|h| unsafe { module_path_from_handle(h) })
        .or_else(|| {
            // Before the first `D3D12CreateDevice`, vkd3d-proton's `d3d12.dll` may be mapped
            // while sibling `d3d12core.dll` is not yet loaded. Probing the sibling read-only
            // keeps pre-device scope identical to post-device scope without loading extra DLLs.
            let sibling = d3d12_path.as_ref()?.parent()?.join("d3d12core.dll");
            crate::vfs_hooks::without_vfs(|| sibling.is_file()).then_some(sibling)
        });
    let modules = Vkd3dModules {
        d3d12: d3d12_path.as_deref().and_then(probe_pe_module_file),
        d3d12core: d3d12core_path.as_deref().and_then(probe_pe_module_file),
    };
    *cache = Some((key, modules));
    modules
}

/// Query `ID3D12DXVKInteropDevice` directly on the underlying COM vtable (bypassing `qi_override`
/// so native Windows devices never log or record an unknown-IID warning). Null pointers and fake
/// vtables with a zero slot 0 fail closed to `false`.
unsafe fn device_is_vkd3d_proton(device: *mut c_void) -> bool {
    if device.is_null() {
        return false;
    }
    let table = vt(device);
    if table.is_null() {
        return false;
    }
    let qi_addr = if is_ext(table as usize) {
        let orig = *table.sub(1) as *const usize;
        if orig.is_null() {
            return false;
        }
        *orig
    } else {
        *table
    };
    if qi_addr == 0 {
        return false;
    }
    let iid: GUID = std::mem::transmute(crate::hle::mfplat::IID_D3D12_DXVK_INTEROP_DEVICE);
    let qi: QiFn = std::mem::transmute(qi_addr);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = qi(device, &iid, &mut out);
    if hr >= 0 && !out.is_null() {
        drop(windows::core::IUnknown::from_raw(out));
        return true;
    }
    false
}

fn device_identity_and_vkd3d(device: *mut c_void) -> Option<(u64, bool)> {
    use windows::Win32::Graphics::Dxgi::*;
    let dev = unsafe { ID3D12Device::from_raw_borrowed(&device) }?;
    let luid = unsafe { dev.GetAdapterLuid() };
    let key = (luid.HighPart, luid.LowPart);
    static IDS: OnceLock<Mutex<HashMap<(i32, u32), Option<(u64, bool)>>>> = OnceLock::new();
    let mut ids = IDS.get_or_init(Default::default).lock().unwrap();
    *ids.entry(key).or_insert_with(|| unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(luid).ok()?;
        let adapter_driver = preparation_adapter_identity(&adapter)?;
        let is_vkd3d = device_is_vkd3d_proton(device);
        Some((adapter_driver, is_vkd3d))
    })
}

/// The adapter of `device` and its driver (vendor, device, subsystem, revision, user-mode
/// driver version), for the names of the driver blobs kept on disk: the driver refuses another
/// one's blob (it is compiled again), and two adapters sharing the cache (a GPU and the
/// software one) would take turns overwriting each other's files. None: not known (no blob of
/// its pipelines is kept on disk).
#[cfg(test)]
pub(super) fn driver_identity(device: *mut c_void) -> Option<u64> {
    device_identity_and_vkd3d(device).map(|(id, _)| id)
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

#[cfg(test)]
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

fn wine_env_snapshot() -> &'static (Option<String>, [Option<String>; 5]) {
    static SNAPSHOT: OnceLock<(Option<String>, [Option<String>; 5])> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        let wine_ver: Option<String> = unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr() as *const u8);
            GetProcAddress(ntdll, c"wine_get_version".as_ptr() as *const u8).and_then(|sym| {
                let f: unsafe extern "C" fn() -> *const std::ffi::c_char = std::mem::transmute(sym);
                let ptr = f();
                (!ptr.is_null()).then(|| std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned())
            })
        };
        let env_vars = WINE_ENV_VARS.map(|var| std::env::var(var).ok());
        (wine_ver, env_vars)
    })
}

fn hash_vkd3d_module(h: &mut Fnv64, module: Option<Vkd3dModuleIdentity>) {
    match module {
        Some(m) => {
            h.u32(1);
            h.u64(m.file_size);
            h.u32(m.time_date_stamp);
            h.u32(m.size_of_image);
            h.u32(m.checksum);
            h.u64(m.content_hash);
        }
        None => h.u32(0),
    }
}

fn wine_vkd3d_runtime_identity(
    wine_ver: Option<&str>,
    env_vars: &[Option<&str>; 5],
    agility_sdk: Option<u32>,
    vkd3d_modules: Vkd3dModules,
) -> u64 {
    let mut base = Fnv64::new();
    base.u32(2);
    match wine_ver {
        Some(ver) => {
            base.u32(1);
            base.u64(ver.len() as u64);
            base.bytes(ver.as_bytes());
        }
        None => base.u32(0),
    }
    for val in env_vars {
        match val {
            Some(v) => {
                base.u32(1);
                base.u64(v.len() as u64);
                base.bytes(v.as_bytes());
            }
            None => base.u32(0),
        }
    }
    let mut h = Fnv64::new();
    h.u64(base.finish());
    match agility_sdk {
        Some(ver) => {
            h.u32(1);
            h.u32(ver);
        }
        None => h.u32(0),
    }
    hash_vkd3d_module(&mut h, vkd3d_modules.d3d12);
    hash_vkd3d_module(&mut h, vkd3d_modules.d3d12core);
    h.finish()
}

fn scope_from_inputs(
    adapter_driver: Option<u64>,
    agility_sdk: Option<u32>,
    under_wine: bool,
    is_vkd3d_runtime: bool,
    wine_ver: Option<&str>,
    env_vars: &[Option<&str>; 5],
    vkd3d_modules: Vkd3dModules,
) -> driver_cache::DriverCacheScope {
    let Some(adapter_driver) = adapter_driver else {
        return driver_cache::DriverCacheScope::Unknown;
    };
    if under_wine || is_vkd3d_runtime {
        driver_cache::DriverCacheScope::WineVkd3d {
            adapter_driver,
            runtime_id: wine_vkd3d_runtime_identity(
                wine_ver,
                env_vars,
                agility_sdk,
                vkd3d_modules,
            ),
        }
    } else {
        driver_cache::DriverCacheScope::WindowsD3d12 {
            adapter_driver,
            agility_sdk,
        }
    }
}

fn scope_from_adapter_identity(adapter_driver: Option<u64>, device_vkd3d: bool) -> driver_cache::DriverCacheScope {
    let Some(adapter_driver) = adapter_driver else {
        return driver_cache::DriverCacheScope::Unknown;
    };
    let agility_sdk = crate::gpu::agility::loaded().map(|(version, _)| version);
    let under_wine = crate::util::under_wine();
    let is_vkd3d_runtime = device_vkd3d || (!under_wine && is_non_system32_loaded_runtime(agility_sdk));
    if !under_wine && !is_vkd3d_runtime {
        return driver_cache::DriverCacheScope::WindowsD3d12 {
            adapter_driver,
            agility_sdk,
        };
    }
    let (wine_ver, env_vars) = wine_env_snapshot();
    let env_refs = [
        env_vars[0].as_deref(),
        env_vars[1].as_deref(),
        env_vars[2].as_deref(),
        env_vars[3].as_deref(),
        env_vars[4].as_deref(),
    ];
    let vkd3d_modules = probe_loaded_vkd3d_modules();
    scope_from_inputs(
        Some(adapter_driver),
        agility_sdk,
        under_wine,
        is_vkd3d_runtime,
        wine_ver.as_deref(),
        &env_refs,
        vkd3d_modules,
    )
}

/// Active driver-blob cache scope for `device` (backend, D3D12/Agility or Wine/vkd3d runtime,
/// adapter, and UMD driver version). Returns `DriverCacheScope::Unknown` when adapter/driver
/// identity cannot be reliably determined.
pub(super) fn driver_cache_scope(device: *mut c_void) -> driver_cache::DriverCacheScope {
    let Some((adapter_driver, device_vkd3d)) = device_identity_and_vkd3d(device) else {
        return driver_cache::DriverCacheScope::Unknown;
    };
    scope_from_adapter_identity(Some(adapter_driver), device_vkd3d)
}

pub(crate) fn preparation_driver_cache_scope(dev: &ID3D12Device) -> driver_cache::DriverCacheScope {
    driver_cache_scope(dev.as_raw())
}

pub(crate) fn preparation_driver_cache_scope_for_adapter(configured: &str) -> driver_cache::DriverCacheScope {
    scope_from_adapter_identity(preparation_driver_identity_for_adapter(configured), false)
}

#[cfg(test)]
mod tests;
