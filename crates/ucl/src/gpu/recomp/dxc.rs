//! In-process HLSL → DXIL compilation with DXC.
//!
//! `dxcompiler.dll` is not part of Windows, so it is loaded at run time from
//! `%UCL_DXC_DIR%`, the folder of ucl.exe, or the Windows SDK with the newest DXC
//! (`Windows Kits\10\bin\<ver>\x64`). `dxil.dll` from the same folder is loaded first when
//! present; if it is absent (or skips signing), unsigned DXBC/DXIL containers are stamped in
//! pure Rust with [`crate::gpu::dxil::container::hash`] so D3D12 accepts them without needing
//! `dxil.dll`.
//!
//! Which DXC it is matters ([`Toolchain::outdated`]), so the one that was loaded is logged and
//! kept for `report.json` ([`toolchain`]).

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::core::{Interface, GUID, HRESULT, PCWSTR};
use windows::Win32::Graphics::Direct3D::Dxc::{
    CLSID_DxcCompiler, CLSID_DxcLinker, CLSID_DxcUtils, DxcBuffer, IDxcBlob, IDxcBlobEncoding, IDxcCompiler3, IDxcLinker, IDxcResult, IDxcUtils, DXC_CP, DXC_CP_UTF8,
};
use windows::Win32::System::Com::{IMalloc, IMalloc_Impl};

type CreateInstance = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;
type CreateInstance2 = unsafe extern "system" fn(*mut c_void, *const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

/// A dotted version, `10.0.26100.0` or `1.9.2602.17`, as four numbers (missing ones are 0).
fn parse_version(s: &str) -> Option<[u32; 4]> {
    let mut v = [0u32; 4];
    let mut parts = s.split('.');
    for x in v.iter_mut() {
        match parts.next() {
            Some(p) => *x = p.parse().ok()?,
            None => break,
        }
    }
    parts.next().is_none().then_some(v)
}

/// The version resource of a file.
fn file_version(path: &Path) -> Option<[u32; 4]> {
    use windows_sys::Win32::Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW, VS_FIXEDFILEINFO};
    let name = crate::util::wide(&path.to_string_lossy());
    unsafe {
        let n = GetFileVersionInfoSizeW(name.as_ptr(), std::ptr::null_mut());
        if n == 0 {
            return None;
        }
        let mut data = vec![0u8; n as usize];
        if GetFileVersionInfoW(name.as_ptr(), 0, n, data.as_mut_ptr() as *mut c_void) == 0 {
            return None;
        }
        let (mut p, mut len) = (std::ptr::null_mut::<c_void>(), 0u32);
        if VerQueryValueW(data.as_ptr() as *const c_void, crate::util::wide("\\").as_ptr(), &mut p, &mut len) == 0 || (len as usize) < std::mem::size_of::<VS_FIXEDFILEINFO>() {
            return None;
        }
        let f = std::ptr::read_unaligned(p as *const VS_FIXEDFILEINFO);
        Some([f.dwFileVersionMS >> 16, f.dwFileVersionMS & 0xFFFF, f.dwFileVersionLS >> 16, f.dwFileVersionLS & 0xFFFF])
    }
}

/// The DXC release a `dxcompiler.dll` with this version resource is, for comparing folders:
/// `1.7.2308.16` is itself; the old SDKs' compilers carry the number of their Windows build
/// (`10.0.19041.x`, DXC 1.5 and before), so those, and files that say nothing, come last.
fn dxc_release(file: Option<[u32; 4]>) -> [u32; 4] {
    match file {
        Some(v) if v[0] < 10 => v,
        _ => [0; 4],
    }
}

/// Windows SDK folders (name, version resource of the `dxcompiler.dll` in its `x64`), the one
/// to try first in front: the newest DXC, and between equal ones the newest SDK. The names are
/// compared as versions (`10.0.100000.0` is newer than `10.0.26100.0`), other names last.
fn order_sdk_folders(mut v: Vec<(String, Option<[u32; 4]>)>) -> Vec<String> {
    v.sort_by(|a, b| (dxc_release(b.1), parse_version(&b.0), &b.0).cmp(&(dxc_release(a.1), parse_version(&a.0), &a.0)));
    v.into_iter().map(|(name, _)| name).collect()
}

fn candidates() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Some(d) = std::env::var_os("UCL_DXC_DIR") {
        v.push(PathBuf::from(d));
    }
    if let Some(d) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        v.push(d);
    }
    for root in [r"C:\Program Files (x86)\Windows Kits\10\bin", r"C:\Program Files\Windows Kits\10\bin"] {
        if let Ok(rd) = std::fs::read_dir(root) {
            let vers = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir());
            let vers = vers.map(|p| (p.file_name().unwrap_or_default().to_string_lossy().into_owned(), file_version(&p.join("x64").join("dxcompiler.dll"))));
            for ver in order_sdk_folders(vers.collect()) {
                v.push(Path::new(root).join(ver).join("x64"));
            }
        }
    }
    v
}

/// One of DXC's two libraries, as it identifies itself.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Library {
    /// the file's version resource: `1.9.2602.17` is the GitHub release 1.9.2602. The Windows
    /// SDK's `dxil.dll` says `101.7.2308.24`, and SDKs before 10.0.22000 the number of their
    /// Windows build
    pub file_version: String,
    /// `IDxcVersionInfo::GetVersion`: the newest DXIL the library knows, which is not always
    /// its release (1.8.2505 says 1.9). 0 and 0: the library did not say
    pub major: u32,
    pub minor: u32,
    /// `IDxcVersionInfo2::GetCommitInfo`: the commit DXC was built from
    pub commit: String,
}

impl Library {
    /// The file's version when it is a DXC release number.
    fn release(&self) -> Option<[u32; 4]> {
        parse_version(&self.file_version).filter(|v| (1..10).contains(&v[0]))
    }

    /// The release, (1, 9) for 1.9.2602: from the file, else what the library said.
    pub fn version(&self) -> Option<(u32, u32)> {
        match self.release() {
            Some(v) => Some((v[0], v[1])),
            None => ((self.major, self.minor) != (0, 0)).then_some((self.major, self.minor)),
        }
    }
}

impl std::fmt::Display for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.release(), self.version(), self.file_version.is_empty()) {
            (Some(_), ..) => write!(f, "{}", self.file_version)?,
            (None, Some((major, minor)), true) => write!(f, "{major}.{minor}")?,
            (None, Some((major, minor)), false) => write!(f, "{major}.{minor} (file {})", self.file_version)?,
            (None, None, false) => write!(f, "(file {})", self.file_version)?,
            (None, None, true) => write!(f, "of unknown version")?,
        }
        if !self.commit.is_empty() {
            write!(f, " ({})", self.commit)?;
        }
        Ok(())
    }
}

/// The DXC this process compiles with (`dxc` in `report.json`).
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Toolchain {
    /// the folder the libraries came from; empty while DXC is not loaded
    pub dir: String,
    pub dxcompiler: Library,
    /// the signer from the same folder; empty when the folder has none
    pub dxil: Library,
}

/// The oldest DXC release UCL recommends (see [`Toolchain::outdated`]).
pub const RECOMMENDED: (u32, u32) = (1, 8);

impl Toolchain {
    /// Whether the compiler is older than [`RECOMMENDED`]. Measured with 1.7.2308 (what Windows
    /// SDK 10.0.26100.4654 installs; other revisions of that SDK have 1.8.2502) against
    /// 1.9.2602 on an RTX 5070 Ti, synthetic translated compute programs (issue #156): DXIL
    /// 2.1–2.7 times the size, pipeline creation in the driver 1.4–2.2 times as long. 1.7 also
    /// rejects `[WaveSize]` on the entries of a library, which 1.8 accepts; the sizes of 1.8's
    /// DXIL were not measured.
    pub fn outdated(&self) -> bool {
        self.dxcompiler.version().is_some_and(|v| v < RECOMMENDED)
    }
}

/// Why an outdated DXC is worth replacing, and how.
pub const OUTDATED_COST: &str = "DXC 1.7 made DXIL 2–2.7 times the size of DXC 1.9's from translated compute programs, and an NVIDIA driver took 1.4–2.2 times as long to build pipelines from it";
pub const OUTDATED_FIX: &str = r"download DXC 1.8 or newer from github.com/microsoft/DirectXShaderCompiler/releases and set UCL_DXC_DIR to its bin\x64 folder";

/// Ask a DXC library for its version. Nothing here fails the load: what the library does not
/// answer stays empty.
unsafe fn library(create: CreateInstance, class: &GUID, file: &Path) -> Library {
    use windows::Win32::Graphics::Direct3D::Dxc::{IDxcVersionInfo, IDxcVersionInfo2};
    let mut lib = Library { file_version: file_version(file).map(|v| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3])).unwrap_or_default(), ..Default::default() };
    let mut p = std::ptr::null_mut();
    if create(class, &IDxcVersionInfo::IID, &mut p).is_err() || p.is_null() {
        return lib;
    }
    let info = IDxcVersionInfo::from_raw(p);
    let _ = info.GetVersion(&mut lib.major, &mut lib.minor);
    if let Ok(info2) = info.cast::<IDxcVersionInfo2>() {
        let (mut count, mut hash) = (0u32, std::ptr::null_mut::<i8>());
        if info2.GetCommitInfo(&mut count, &mut hash).is_ok() && !hash.is_null() {
            lib.commit = std::ffi::CStr::from_ptr(hash).to_string_lossy().into_owned();
            windows::Win32::System::Com::CoTaskMemFree(Some(hash as *const c_void));
        }
    }
    lib
}

static LIB: OnceLock<Result<(PathBuf, usize, Option<usize>), String>> = OnceLock::new();
static TOOLCHAIN: OnceLock<Toolchain> = OnceLock::new();

/// The DXC in use; empty while none is loaded (asking does not load it).
pub fn toolchain() -> Toolchain {
    TOOLCHAIN.get().cloned().unwrap_or_default()
}

#[cfg(test)]
mod version_tests;

/// Folder with dxcompiler.dll (+ dxil.dll) that will be used.
pub fn location() -> Result<&'static Path, String> {
    load().map(|(p, ..)| p.as_path())
}

fn load() -> Result<&'static (PathBuf, usize, Option<usize>), String> {
    LIB.get_or_init(|| crate::vfs_hooks::without_vfs(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        for dir in candidates() {
            let dxc = dir.join("dxcompiler.dll");
            if !dxc.is_file() {
                continue;
            }
            unsafe {
                let dxil = dir.join("dxil.dll");
                let signer = if dxil.is_file() { LoadLibraryW(crate::util::wide(&dxil.to_string_lossy()).as_ptr()) } else { std::ptr::null_mut() };
                let h = LoadLibraryW(crate::util::wide(&dxc.to_string_lossy()).as_ptr());
                if h.is_null() {
                    continue;
                }
                if let Some(f) = GetProcAddress(h, b"DxcCreateInstance\0".as_ptr()) {
                    let f2 = GetProcAddress(h, b"DxcCreateInstance2\0".as_ptr()).map(|f| f as usize);
                    let mut t = Toolchain { dir: dir.display().to_string(), ..Default::default() };
                    t.dxcompiler = library(std::mem::transmute::<usize, CreateInstance>(f as usize), &CLSID_DxcCompiler, &dxc);
                    if let Some(g) = if signer.is_null() { None } else { GetProcAddress(signer, b"DxcCreateInstance\0".as_ptr()) } {
                        t.dxil = library(std::mem::transmute::<usize, CreateInstance>(g as usize), &windows::Win32::Graphics::Direct3D::Dxc::CLSID_DxcValidator, &dxil);
                    }
                    let signer = if signer.is_null() {
                        "no dxil.dll (pure-Rust DXIL digest fallback active)".to_string()
                    } else {
                        format!("dxil {}", t.dxil)
                    };
                    crate::xlog_info!("DXC: dxcompiler {}, {signer}, from {}", t.dxcompiler, t.dir);
                    if t.outdated() {
                        crate::xlog_warn!("DXC {} is older than {}.{}: {OUTDATED_COST}; {OUTDATED_FIX}", t.dxcompiler, RECOMMENDED.0, RECOMMENDED.1);
                    }
                    let _ = TOOLCHAIN.set(t);
                    return Ok((dir, f as usize, f2));
                }
            }
        }
        Err("dxcompiler.dll not found (set UCL_DXC_DIR or install the Windows SDK)".into())
    }))
    .as_ref()
    .map_err(|e| e.clone())
}

/// The PC compiler's DxcCreateInstance (for titles that use the console's `dxcompiler_xs.dll`).
pub fn create_instance() -> Option<usize> {
    load().ok().map(|&(_, f, _)| f)
}

fn create_fn() -> Result<CreateInstance, String> {
    let &(_, f, _) = load()?;
    Ok(unsafe { std::mem::transmute::<usize, CreateInstance>(f) })
}

fn create2_fn() -> Result<Option<CreateInstance2>, String> {
    let &(_, _, f) = load()?;
    Ok(f.map(|f| unsafe { std::mem::transmute::<usize, CreateInstance2>(f) }))
}

/// A serialized process heap for one DXC compiler. DXC allocates heavily through `IMalloc`;
/// one private heap per compiler keeps its workers off the process heap's global lock.
/// The heap is never destroyed: a block DXC keeps after its compiler and allocator are gone
/// (lazily made global state, freed later through another compiler) must stay valid.
/// Pool workers never exit, so their heaps live until the process ends anyway.
#[windows::core::implement(IMalloc)]
struct DxcMalloc {
    heap: windows_sys::Win32::Foundation::HANDLE,
}

// DXC may allocate and release through the interface on its own internal threads. The heap is
// serialized and the handle never changes, so sharing the COM object is safe.
unsafe impl Send for DxcMalloc {}
unsafe impl Sync for DxcMalloc {}

impl DxcMalloc {
    fn new() -> Result<Self, String> {
        let heap = unsafe { windows_sys::Win32::System::Memory::HeapCreate(0, 0, 0) };
        if heap.is_null() {
            Err(format!("HeapCreate for DXC: {}", std::io::Error::last_os_error()))
        } else {
            Ok(Self { heap })
        }
    }
}

impl IMalloc_Impl for DxcMalloc_Impl {
    fn Alloc(&self, cb: usize) -> *mut c_void {
        unsafe { windows_sys::Win32::System::Memory::HeapAlloc(self.heap, 0, cb) }
    }

    fn Realloc(&self, pv: *const c_void, cb: usize) -> *mut c_void {
        unsafe {
            if pv.is_null() {
                return windows_sys::Win32::System::Memory::HeapAlloc(self.heap, 0, cb);
            }
            if cb == 0 {
                let _ = windows_sys::Win32::System::Memory::HeapFree(self.heap, 0, pv);
                return std::ptr::null_mut();
            }
            windows_sys::Win32::System::Memory::HeapReAlloc(self.heap, 0, pv, cb)
        }
    }

    fn Free(&self, pv: *const c_void) {
        if !pv.is_null() {
            let _ = unsafe { windows_sys::Win32::System::Memory::HeapFree(self.heap, 0, pv) };
        }
    }

    fn GetSize(&self, pv: *const c_void) -> usize {
        if pv.is_null() {
            usize::MAX
        } else {
            unsafe { windows_sys::Win32::System::Memory::HeapSize(self.heap, 0, pv) }
        }
    }

    fn DidAlloc(&self, pv: *const c_void) -> i32 {
        if pv.is_null() {
            -1
        } else {
            (unsafe { windows_sys::Win32::System::Memory::HeapValidate(self.heap, 0, pv) } != 0) as i32
        }
    }

    fn HeapMinimize(&self) {
        unsafe { windows_sys::Win32::System::Memory::HeapCompact(self.heap, 0) };
    }
}

thread_local! {
    static COMPILER: RefCell<Option<IDxcCompiler3>> = const { RefCell::new(None) };
}

fn compiler() -> Result<IDxcCompiler3, String> {
    COMPILER.with(|c| {
        if let Some(x) = c.borrow().as_ref() {
            return Ok(x.clone());
        }
        let (x, _) = new_compiler(create2_fn()?, create_fn()?)?;
        *c.borrow_mut() = Some(x.clone());
        Ok(x)
    })
}

/// A compiler on a private heap through `create2` (true), or, when that path fails in any way
/// (no heap, an error HRESULT, no object), through `create` on the process heap (false).
fn new_compiler(create2: Option<CreateInstance2>, create: CreateInstance) -> Result<(IDxcCompiler3, bool), String> {
    let mut p = std::ptr::null_mut();
    if let Some(create2) = create2 {
        let private = DxcMalloc::new().and_then(|m| {
            let malloc: IMalloc = m.into();
            let hr = unsafe { create2(malloc.as_raw(), &CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut p) };
            if hr.is_ok() && !p.is_null() {
                Ok(())
            } else {
                Err(format!("DxcCreateInstance2: {hr:?}"))
            }
        });
        match private {
            Ok(()) => {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    crate::xlog_info!("DXC: compiler workers use private heaps");
                }
                return Ok((unsafe { IDxcCompiler3::from_raw(p) }, true));
            }
            Err(e) => {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!("DXC: no compiler on a private heap ({e}); using DxcCreateInstance");
                }
                p = std::ptr::null_mut();
            }
        }
    }
    let hr = unsafe { create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut p) };
    if hr.is_err() || p.is_null() {
        return Err(format!("DxcCreateInstance: {hr:?}"));
    }
    Ok((unsafe { IDxcCompiler3::from_raw(p) }, false))
}

#[cfg(test)]
mod private_heap_tests;

/// Stack of the thread DXC runs on: its LLVM passes recurse along long dependency chains of
/// big translated programs (2 MB overflowed on a 7 000-instruction retail PS); the caller may
/// be a game thread with a small stack. Reserved, committed only as used.
const DXC_STACK: usize = 64 << 20;

struct Job {
    src: String,
    entry: String,
    profile: String,
    extra: Vec<String>,
    reply: std::sync::mpsc::Sender<Result<Vec<u8>, String>>,
    /// one of the title's threads waits for it
    wanted: Wanted,
    /// time from submission until a worker admits this compile under the memory limit
    queue_stall: Option<crate::stall::Span<'static>>,
}

struct CompileQueue {
    jobs: Mutex<VecDeque<Job>>,
    changed: Condvar,
    workers: AtomicUsize,
}

impl CompileQueue {
    fn new() -> Self {
        Self { jobs: Mutex::new(VecDeque::new()), changed: Condvar::new(), workers: AtomicUsize::new(0) }
    }

    fn push(&self, job: Job) -> Result<(), Job> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if self.workers.load(Ordering::Acquire) == 0 {
            return Err(job);
        }
        jobs.push_back(job);
        drop(jobs);
        self.changed.notify_one();
        Ok(())
    }

    fn take(&self) -> Job {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = take_next_job(&mut jobs) {
                return job;
            }
            jobs = self.changed.wait(jobs).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct CompileWorker(Arc<CompileQueue>);

impl Drop for CompileWorker {
    fn drop(&mut self) {
        if self.0.workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.jobs.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

/// Wanted jobs overtake unwanted ones; both classes remain FIFO.
fn take_next_job(jobs: &mut VecDeque<Job>) -> Option<Job> {
    let position = jobs.iter().position(|job| (job.wanted)()).unwrap_or(0);
    jobs.remove(position)
}

/// Whether one of the title's threads waits for a compile (asked again while it is held back).
pub type Wanted = Box<dyn Fn() -> bool + Send>;

#[cfg(test)]
mod queue_tests;

/// Compiles the title waits for that go on at once however little commit is left (each takes
/// 0.1 – 0.7 GB).
const WANTED_AT_ONCE: usize = 6;

/// Compile threads (DXC workers, and the PSO workers of `pso_async` that feed them): every core
/// but one, `UCL_DXC_THREADS` to choose. Memory is what `wait_for_memory` watches: a retail
/// pack's biggest translations take ~0.7 GB in DXC (a typical one 0.1–0.3 GB). The cap used
/// to be 6, which left most of a 16-thread CPU idle while a title with ~24 000 shaders
/// compiled for half an hour. (Normal priority: a title thread can wait for a pipeline –
/// `resolve_wait`, a compute pipeline's first bind – and must not wait behind its own threads.)
fn default_compile_threads(cores: usize, wine: bool) -> usize {
    if wine {
        // Under Wine (notably single-process FreeBSD/PS5 hosts with tight per-process kqueue
        // limits), scaling DXC + PSO + precompile pools linearly with logical cores exhausts
        // alert kqueues and duplicates private LLVM heaps. Keep a compact default unless
        // `UCL_DXC_THREADS` overrides it.
        (cores / 3).clamp(2, 4)
    } else {
        cores.saturating_sub(1).clamp(1, 64)
    }
}

pub fn compile_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        std::env::var("UCL_DXC_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| default_compile_threads(cores, crate::util::under_wine()))
            .clamp(1, 64)
    })
}

/// GB of commit `wait_for_memory` keeps free besides the compiles: 6 for a running title (its
/// own allocations), less without one (`set_memory_reserve`: `ucl shaders --precompile`).
static RESERVE_GB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(6);

/// The commit `wait_for_memory` keeps free besides the compiles (no title running: less).
pub fn set_memory_reserve(gb: u64) {
    RESERVE_GB.store(gb, std::sync::atomic::Ordering::Relaxed);
}

/// The commit in bytes `wait_for_memory` keeps free besides the compiles.
pub fn memory_reserve() -> u64 {
    RESERVE_GB.load(Ordering::Relaxed) << 30
}

/// Available page-file commit bytes from Windows, or `None` if the query fails.
pub fn commit_free() -> Option<u64> {
    avail_page_file()
}

/// Compiles running on the DXC workers (`wait_for_memory` lets them in).
struct MemoryGate {
    gate: Mutex<()>,
    working: std::sync::atomic::AtomicUsize,
}

impl MemoryGate {
    const fn new() -> Self {
        Self { gate: Mutex::new(()), working: std::sync::atomic::AtomicUsize::new(0) }
    }

    /// Evaluates commit headroom and `WANTED_AT_ONCE` atomically with `working` admission so
    /// concurrent worker wakeups cannot admit a burst past either cap.
    fn try_admit(&self, reserve_bytes: u64, avail: impl FnOnce() -> Option<u64>, timed_out: bool, wanted: &Wanted) -> bool {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.working.load(Ordering::Acquire);
        let need = reserve_bytes.saturating_add((cur as u64) << 30);
        let plenty = avail().is_none_or(|a| a >= need);
        if plenty || timed_out || cur == 0 || (cur < WANTED_AT_ONCE && wanted()) {
            self.working.fetch_add(1, Ordering::AcqRel);
            return true;
        }
        false
    }

    /// Waits until [`Self::try_admit`] grants a slot, sleeping outside the gate mutex.
    fn wait_with(&self, reserve_bytes: u64, mut avail: impl FnMut() -> Option<u64>, timeout: std::time::Duration, wanted: &Wanted) {
        let start = std::time::Instant::now();
        while !self.try_admit(reserve_bytes, &mut avail, start.elapsed() >= timeout, wanted) {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    fn release(&self) {
        self.working.fetch_sub(1, Ordering::AcqRel);
    }
}

static MEMORY_GATE: MemoryGate = MemoryGate::new();

/// A compile let in by `wait_for_memory`, until it is dropped.
pub struct MemorySlot;

impl Drop for MemorySlot {
    fn drop(&mut self) {
        MEMORY_GATE.release();
    }
}

fn avail_memory_for(avail_phys: u64, avail_pagefile: u64, under_wine: bool) -> u64 {
    if under_wine { avail_phys.min(avail_pagefile) } else { avail_pagefile }
}

/// Available commit bytes from the OS, bounded by physical RAM under Wine (where a synthetic
/// multi-gigabyte pagefile otherwise masks low unified memory), or `None` if the query fails.
fn avail_page_file() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0)
        .then(|| avail_memory_for(m.ullAvailPhys, m.ullAvailPageFile, crate::util::under_wine()))
}

/// Before a compile: with 6 GB of commit left or more, plus 1 GB for every compile already
/// running (each can still grow to ~0.7 GB), at once; with less, one compile at a
/// time – it goes when no other is running (and after a minute in any case). Each compile used
/// to wait the minute while commit was short: with game C's own 10 GB committed, 4 GB were
/// left, and its last cold-cache shaders came a few a minute. One that the title waits for
/// (`wanted`) goes on at once too, up to `WANTED_AT_ONCE`: at a retail title's world loading five
/// of its threads waited for cold compiles, four of which stood in this queue, until its watchdog
/// ended it.
pub fn wait_for_memory(wanted: &Wanted) -> MemorySlot {
    MEMORY_GATE.wait_with(RESERVE_GB.load(Ordering::Relaxed) << 30, avail_page_file, std::time::Duration::from_secs(60), wanted);
    MemorySlot
}

/// DXC workers (`compile_threads`, each with its own compiler and a `DXC_STACK` stack), started
/// on first use; callers wait for their job.
fn pool() -> &'static Arc<CompileQueue> {
    static POOL: OnceLock<Arc<CompileQueue>> = OnceLock::new();
    POOL.get_or_init(|| {
        let queue = Arc::new(CompileQueue::new());
        for k in 0..compile_threads() {
            let worker_queue = queue.clone();
            queue.workers.fetch_add(1, Ordering::Release);
            if std::thread::Builder::new().name(format!("ucl-dxc-{k}")).stack_size(DXC_STACK).spawn(move || {
                let _worker = CompileWorker(worker_queue.clone());
                loop {
                    let job = worker_queue.take();
                    let Job { src, entry, profile, extra, reply, wanted, queue_stall } = job;
                    let _slot = wait_for_memory(&wanted);
                    drop(queue_stall);
                    let extra: Vec<&str> = extra.iter().map(|s| s.as_str()).collect();
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _stall = crate::stall::span(crate::stall::StallKind::DxcCompile);
                        compile_here(&src, &entry, &profile, &extra)
                    }))
                        .unwrap_or_else(|_| Err("DXC: panic in the compile thread".into()));
                    let _ = reply.send(r);
                }
            }).is_err() {
                queue.workers.fetch_sub(1, Ordering::AcqRel);
            }
        }
        queue
    })
}

/// Compile HLSL to signed DXIL. `profile` e.g. "cs_6_6"; `extra` are dxc arguments.
pub fn compile(src: &str, entry: &str, profile: &str, extra: &[&str]) -> Result<Vec<u8>, String> {
    let (reply, rx) = std::sync::mpsc::channel();
    let job = Job {
        src: src.into(),
        entry: entry.into(),
        profile: profile.into(),
        extra: extra.iter().map(|s| s.to_string()).collect(),
        reply,
        wanted: crate::hle::d3d12x::pso_async::wanted_here(),
        queue_stall: crate::stall::span(crate::stall::StallKind::DxcQueue),
    };
    pool().push(job).map_err(|_| "DXC: no compile threads".to_string())?;
    rx.recv().map_err(|_| "DXC: the compile thread exited".to_string())?
}

/// HLSL longer than this is compiled at -O0 (`compile_here`): a console compute program this big
/// takes the direct DXIL translator instead (`pso::compile_console_shader`).
pub const UNOPTIMISED_ABOVE: usize = 8 * 1024 * 1024;

fn compile_here(src: &str, entry: &str, profile: &str, extra: &[&str]) -> Result<Vec<u8>, String> {
    // compute (also what MS and GS programs run as): DXC's time for its memory accesses is
    // linear this way (`emit::linked_form`). Anything wrong with it: as one program, as before.
    if profile.starts_with("cs_") && linking() {
        if let Some((program, library)) = super::emit::linked_form(src, LINK_MIN_ACCESSES) {
            return compile_linked_or_fallback(
                &LINK_GATE,
                || compile_linked(&program, &library, entry, profile, extra),
                || compile_whole(src, entry, profile, extra),
            );
        }
    }
    compile_whole(src, entry, profile, extra)
}

/// Accesses a program needs to be linked with its accessors: with 100 both ways take DXC 0.3 s.
const LINK_MIN_ACCESSES: usize = 100;

/// Whether programs are still linked with their accessors: off for the whole process after the
/// first program that could not be linked (a DXC before 1.8 refuses `[WaveSize]` on a library
/// entry, and would otherwise pay a failed attempt for every program).
struct LinkGate(std::sync::atomic::AtomicBool);

impl LinkGate {
    const fn new() -> LinkGate {
        LinkGate(std::sync::atomic::AtomicBool::new(true))
    }

    fn open(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Close the gate; true for the call that closed it.
    fn close(&self) -> bool {
        self.0.swap(false, Ordering::Relaxed)
    }
}

static LINK_GATE: LinkGate = LinkGate::new();

pub(crate) fn is_oom_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("0x8007000e") || lower.contains("e_outofmemory")
}

/// Try `linked()` while `gate` is open; transient OOM propagates without closing `gate` or
/// falling back to the heavier `whole()`, while deterministic failures close `gate` and retry whole.
fn compile_linked_or_fallback(
    gate: &LinkGate,
    linked: impl FnOnce() -> Result<Vec<u8>, String>,
    whole: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    if !gate.open() {
        return whole();
    }
    match linked() {
        Ok(dxil) => Ok(dxil),
        Err(e) if is_oom_error(&e) => Err(e),
        Err(e) => {
            // the same DXC fails the same way for the next program: stop trying
            if gate.close() {
                crate::xlog_warn!("DXC: a program could not be linked with its memory accessors, compiled whole, and no more programs are linked: {e}");
            }
            whole()
        }
    }
}

fn link_opt_args<'a>(src_len: usize, extra: &'a [&'a str]) -> Vec<&'a str> {
    let mut args = Vec::with_capacity(extra.len() + 3);
    if !extra.iter().any(|a| a.starts_with("-O") || *a == "-Od") {
        if src_len > UNOPTIMISED_ABOVE {
            args.extend(["-O0", "-opt-disable", "debug-nops"]);
        } else if src_len > 1024 * 1024 {
            args.push("-O1");
        }
    }
    args.extend(extra.iter().copied());
    args
}

/// `UCL_LINK_MEM=0`: every program is compiled whole (into the same cache: compare with
/// another `UCL_DXIL_CACHE`).
fn linking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_LINK_MEM").map_or(true, |v| v != "0")) && LINK_GATE.open()
}

/// A value kept per key, made once: the first caller of a key makes it with `make`, outside the
/// map's lock (other keys go on meanwhile), and callers of the same key wait for that and get
/// its result. A failure is not kept: the next caller tries again.
fn kept_once<T: Clone>(map: &Mutex<Option<HashMap<String, Arc<Mutex<Option<T>>>>>>, key: &str, make: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let cell = map.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry(key.to_string()).or_default().clone();
    let mut slot = cell.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = &*slot {
        return Ok(v.clone());
    }
    let v = make()?;
    *slot = Some(v.clone());
    Ok(v)
}

/// Compile `program` and `library` (its memory accessors, kept once compiled) as libraries and
/// link them to `profile`.
fn compile_linked(program: &str, library: &str, entry: &str, profile: &str, extra: &[&str]) -> Result<Vec<u8>, String> {
    let program_src_len = program.len();
    let model = profile.split_once('_').map_or("6_6", |(_, m)| m);
    let lib = format!("lib_{model}");
    let accessors = {
        static KEPT: Mutex<Option<HashMap<String, Arc<Mutex<Option<Arc<Vec<u8>>>>>>>> = Mutex::new(None);
        let key = format!("{lib} {extra:?}\n{library}");
        kept_once(&KEPT, &key, || compile_whole(library, "", &lib, extra).map(Arc::new))?
    };
    let program = compile_whole(program, "", &lib, extra)?;
    let instance = |clsid: &GUID, iid: &GUID| -> Result<*mut c_void, String> {
        let mut p = std::ptr::null_mut();
        let hr = unsafe { create_fn()?(clsid, iid, &mut p) };
        if hr.is_err() || p.is_null() {
            return Err(format!("DxcCreateInstance: {hr:?}"));
        }
        Ok(p)
    };
    let link_args_w: Vec<Vec<u16>> = link_opt_args(program_src_len, extra).into_iter().map(crate::util::wide).collect();
    let link_ptrs: Vec<PCWSTR> = link_args_w.iter().map(|a| PCWSTR(a.as_ptr())).collect();
    unsafe {
        let linker = IDxcLinker::from_raw(instance(&CLSID_DxcLinker, &IDxcLinker::IID)?);
        let utils = IDxcUtils::from_raw(instance(&CLSID_DxcUtils, &IDxcUtils::IID)?);
        let names = [crate::util::wide("program"), crate::util::wide("accessors")];
        for (name, dxil) in names.iter().zip([&program, &*accessors]) {
            let len = u32::try_from(dxil.len()).map_err(|_| "DXIL library larger than 4 GiB".to_string())?;
            let blob = utils.CreateBlob(dxil.as_ptr() as *const c_void, len, DXC_CP(0)).map_err(|e| format!("CreateBlob: {e}"))?;
            linker.RegisterLibrary(PCWSTR(name.as_ptr()), &blob).map_err(|e| format!("RegisterLibrary: {e}"))?;
        }
        let (entry, profile) = (crate::util::wide(entry), crate::util::wide(profile));
        let r = linker
            .Link(PCWSTR(entry.as_ptr()), PCWSTR(profile.as_ptr()), &names.each_ref().map(|n| PCWSTR(n.as_ptr())), (!link_ptrs.is_empty()).then_some(link_ptrs.as_slice()))
            .map_err(|e| format!("Link: {e}"))?;
        let mut bytes = output(r.GetStatus(), r.GetErrorBuffer(), r.GetResult())?;
        stamp_compiled_dxil(&mut bytes);
        Ok(bytes)
    }
}

/// Stamp the retail DXBC container digest into an unsigned DXIL container in pure Rust.
///
/// When `dxcompiler.dll` runs without `dxil.dll` (or skips signing), it emits a valid
/// DXBC container whose 16-byte digest (`blob[4..20]`) is all zeros, which D3D12 rejects.
/// Filling `blob[4..20]` with [`crate::gpu::dxil::container::hash`] over `&blob[20..]`
/// produces the exact retail digest without requiring `dxil.dll`.
///
/// Returns `true` if `blob` was an unsigned DXBC container and its digest was stamped;
/// returns `false` (leaving `blob` untouched) if `blob` is shorter than 32 bytes, does not
/// start with `b"DXBC"`, or already carries a non-zero digest.
fn stamp_dxil_digest(blob: &mut [u8]) -> bool {
    if blob.len() < 32 {
        return false;
    }
    if !blob.starts_with(b"DXBC") {
        return false;
    }
    if blob[4..20] != [0u8; 16] {
        return false;
    }
    let digest = crate::gpu::dxil::container::hash(&blob[20..]);
    blob[4..20].copy_from_slice(&digest);
    true
}

fn stamp_compiled_dxil(blob: &mut [u8]) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if stamp_dxil_digest(blob) && !LOGGED.swap(true, Ordering::Relaxed) {
        crate::xlog_info!("DXC: stamped unsigned DXIL container digest in pure Rust");
    }
}

/// The bytes of a finished DXC operation, or its messages.
unsafe fn output(status: windows::core::Result<HRESULT>, errors: windows::core::Result<IDxcBlobEncoding>, result: windows::core::Result<IDxcBlob>) -> Result<Vec<u8>, String> {
    let status = status.map_err(|e| format!("{e}"))?;
    if status.is_err() {
        let msg = errors
            .ok()
            .map(|b| {
                let s = std::slice::from_raw_parts(b.GetBufferPointer() as *const u8, b.GetBufferSize());
                String::from_utf8_lossy(s).trim_end_matches('\0').to_string()
            })
            .unwrap_or_default();
        // an out-of-memory is the machine's, not the program's: not a deterministic rejection
        // (the error cache of `compile_cached_in_observed` keys on the "dxc: " prefix)
        if status == windows::Win32::Foundation::E_OUTOFMEMORY {
            return Err(format!("dxc (0x{:08X}): {msg}", status.0 as u32));
        }
        return Err(format!("dxc: {msg}"));
    }
    let blob = result.map_err(|e| format!("{e}"))?;
    Ok(std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()).to_vec())
}

fn compile_whole(src: &str, entry: &str, profile: &str, extra: &[&str]) -> Result<Vec<u8>, String> {
    compile_with(&compiler()?, src, entry, profile, extra)
}

/// `compile_whole` through the compiler `c`.
fn compile_with(c: &IDxcCompiler3, src: &str, entry: &str, profile: &str, extra: &[&str]) -> Result<Vec<u8>, String> {
    let mut args: Vec<Vec<u16>> = ["-E", entry, "-T", profile, "-HV", "2021"].iter().map(|a| crate::util::wide(a)).collect();
    // DXC's optimiser was superlinear on translated programs full of short-circuit `?:` /
    // `&&` / `if` per instruction (a 1589-instruction console CS: ~6 min and > 30 GB at -O3).
    // With branch-free emission (select / and / or) it is fast: that shader 0.3 s, a
    // 15 720-instruction one 6 s (585 KB DXIL vs 1.6 MB at -O0, which the driver could not
    // compile). -O0 only as a safety net for enormous sources.
    // -O1 from 1 MB on: the same DXIL size at a quarter less time (a retail game's 4.8 MB HLSL of
    // a 19 600-instruction CS: 13.5 s instead of 17.7 at -O3; -O0 10.6 s, but twice the DXIL)
    if !extra.iter().any(|a| a.starts_with("-O")) {
        if src.len() > UNOPTIMISED_ABOVE {
            args.extend(["-O0", "-opt-disable", "debug-nops"].map(crate::util::wide));
        } else if src.len() > 1024 * 1024 {
            args.push(crate::util::wide("-O1"));
        }
    }
    args.extend(extra.iter().map(|a| crate::util::wide(a)));
    let ptrs: Vec<PCWSTR> = args.iter().map(|a| PCWSTR(a.as_ptr())).collect();
    let buf = DxcBuffer { Ptr: src.as_ptr() as *const c_void, Size: src.len(), Encoding: DXC_CP_UTF8.0 };
    unsafe {
        let r: IDxcResult = c.Compile(&buf, Some(&ptrs), None).map_err(|e| format!("Compile: {e}"))?;
        let mut bytes = output(r.GetStatus(), r.GetErrorBuffer(), r.GetResult())?;
        stamp_compiled_dxil(&mut bytes);
        Ok(bytes)
    }
}

pub(super) fn toolchain_identity() -> &'static str {
    static IDENTITY: OnceLock<String> = OnceLock::new();
    IDENTITY.get_or_init(|| match location() {
        Ok(dir) => identity_of(dir),
        Err(_) => "unavailable".into(),
    })
}

/// Identity of the DXC in `dir`: the names, lengths and contents of `dxcompiler.dll` and `dxil.dll`.
/// The contents, not the modification times: a copy of the same DLLs (an installer, a runtime sync
/// on another machine, `cp` without `-p`) is the same compiler and must keep the caches valid, while
/// any rebuilt or swapped DLL, even one with the same version resource, gets a new identity. Read
/// once per process (about 24 MiB for DXC 1.9).
fn identity_of(dir: &Path) -> String {
    crate::vfs_hooks::without_vfs(|| {
        const PRIME: u64 = 0x100_0000_01b3;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |h: &mut u64, word: u64| {
            *h ^= word;
            *h = h.wrapping_mul(PRIME);
        };
        for name in ["dxcompiler.dll", "dxil.dll"] {
            for byte in name.bytes().chain([0]) {
                mix(&mut h, byte as u64);
            }
            let Ok(bytes) = std::fs::read(dir.join(name)) else {
                mix(&mut h, 0xff);
                continue;
            };
            mix(&mut h, bytes.len() as u64);
            // FNV-1a over little-endian 64-bit words, then the tail bytes: fast enough for the DLL sizes
            let (words, tail) = bytes.as_chunks::<8>();
            for word in words {
                mix(&mut h, u64::from_le_bytes(*word));
            }
            for &byte in tail {
                mix(&mut h, byte as u64);
            }
        }
        format!("{h:016x}")
    })
}

/// Generated sources shorter than this are keyed without comments and indentation. Above this
/// threshold source length also selects DXC optimization flags, so the exact text stays in the key.
const KEY_CODE_LINES_BELOW: usize = 1024 * 1024 - 64 * 1024;

/// FNV-1a 64 of the inputs that determine the DXIL.
fn cache_key_for_toolchain(src: &str, entry: &str, profile: &str, toolchain: &str) -> u64 {
    key_for_toolchain(src, entry, profile, toolchain, src.len() < KEY_CODE_LINES_BELOW && code_lines_keyable(src))
}

fn exact_key_for_toolchain(src: &str, entry: &str, profile: &str, toolchain: &str) -> u64 {
    key_for_toolchain(src, entry, profile, toolchain, false)
}

fn code_lines_keyable(src: &str) -> bool {
    if src.contains("__LINE__") || src.contains("??/") {
        return false;
    }
    if src.lines().any(|line| line.trim_start().strip_prefix('#').is_some_and(|rest| rest.trim_start().starts_with("line"))) {
        return false;
    }
    let bytes = src.as_bytes();
    !bytes.iter().enumerate().any(|(i, &byte)| {
        byte == b'\\' && {
            let next = bytes[i + 1..].iter().position(|&n| !matches!(n, b' ' | b'\t' | 0x0b | 0x0c));
            next.is_none_or(|n| matches!(bytes[i + 1 + n], b'\n' | b'\r'))
        }
    })
}

fn key_for_toolchain(src: &str, entry: &str, profile: &str, toolchain: &str, code_lines: bool) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in [env!("CARGO_PKG_VERSION"), toolchain, profile, entry] {
        h = fnv_bytes(h, part.bytes().chain([0]));
    }
    if code_lines {
        h = fnv_bytes(h, b"code lines\0".iter().copied());
        hash_code_lines(h, src)
    } else {
        fnv_bytes(h, src.bytes().chain([0]))
    }
}

fn fnv_bytes(mut h: u64, bytes: impl Iterator<Item = u8>) -> u64 {
    for byte in bytes {
        h ^= byte as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn hash_code_lines(mut h: u64, src: &str) -> u64 {
    let mut line = Vec::with_capacity(256);
    let (mut block, mut string) = (false, false);
    let flush = |h: &mut u64, line: &mut Vec<u8>| {
        if let (Some(start), Some(end)) = (
            line.iter().position(|b| !b.is_ascii_whitespace()),
            line.iter().rposition(|b| !b.is_ascii_whitespace()),
        ) {
            *h = fnv_bytes(*h, line[start..=end].iter().copied().chain([b'\n']));
        }
        line.clear();
    };
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let byte = bytes[i];
        if block {
            if byte == b'*' && bytes.get(i + 1) == Some(&b'/') {
                block = false;
                line.push(b' ');
                i += 2;
                continue;
            }
            if byte == b'\n' { flush(&mut h, &mut line); }
            i += 1;
            continue;
        }
        if string {
            line.push(byte);
            if byte == b'\\' {
                if let Some(&next) = bytes.get(i + 1) {
                    line.push(next);
                    i += 2;
                    continue;
                }
            } else if byte == b'"' || byte == b'\n' {
                string = false;
                if byte == b'\n' { line.pop(); flush(&mut h, &mut line); }
            }
            i += 1;
            continue;
        }
        match byte {
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
                line.push(b' ');
                continue;
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => { block = true; i += 2; continue; }
            b'"' => { string = true; line.push(byte); }
            b'\n' => flush(&mut h, &mut line),
            _ => line.push(byte),
        }
        i += 1;
    }
    flush(&mut h, &mut line);
    h
}

pub(crate) fn cache_key(src: &str, entry: &str, profile: &str) -> u64 {
    exact_key_for_toolchain(src, entry, profile, toolchain_identity())
}

pub(crate) fn generated_cache_key(src: &str, entry: &str, profile: &str) -> u64 {
    cache_key_for_toolchain(src, entry, profile, toolchain_identity())
}

/// Folder of the DXIL cache: `UCL_DXIL_CACHE`, else `%LOCALAPPDATA%\ucl\dxil`.
pub fn cache_dir() -> PathBuf {
    if let Ok(d) = std::env::var("UCL_DXIL_CACHE") {
        return PathBuf::from(d);
    }
    let base = std::env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    base.join("ucl").join("dxil")
}

/// DXIL cache statistics for this process.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct CacheStats {
    /// Immediate cache hits in memory or on disk, including cached-only requests.
    pub hits: u64,
    /// Initial misses, excluding cached-only requests.
    pub misses: u64,
    /// Misses filled by another caller; included in `misses`.
    pub coalesced_hits: u64,
    /// Cached-only misses; no compilation attempted.
    pub deferred_misses: u64,
    /// Compilation attempts, including failures.
    pub compilations: u64,
    pub compilation_failures: u64,
    /// First 20 distinct compiler errors.
    pub compilation_errors: Vec<String>,
}

#[derive(Default)]
struct CacheCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    coalesced_hits: AtomicU64,
    deferred_misses: AtomicU64,
    compilations: AtomicU64,
    compilation_failures: AtomicU64,
    compilation_errors: Mutex<Vec<String>>,
}

impl CacheCounters {
    fn snapshot(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            coalesced_hits: self.coalesced_hits.load(Ordering::Relaxed),
            deferred_misses: self.deferred_misses.load(Ordering::Relaxed),
            compilations: self.compilations.load(Ordering::Relaxed),
            compilation_failures: self.compilation_failures.load(Ordering::Relaxed),
            compilation_errors: self.compilation_errors.lock().unwrap().clone(),
        }
    }

    fn failure(&self, error: String) -> String {
        self.compilation_failures.fetch_add(1, Ordering::Relaxed);
        let mut errors = self.compilation_errors.lock().unwrap();
        if errors.len() < 20 && !errors.contains(&error) {
            errors.push(error.clone());
        }
        error
    }
}

fn cache_counters() -> &'static CacheCounters {
    static COUNTERS: OnceLock<CacheCounters> = OnceLock::new();
    COUNTERS.get_or_init(CacheCounters::default)
}

pub fn cache_stats() -> CacheStats {
    cache_counters().snapshot()
}

pub(super) fn note_memory_hit() {
    cache_counters().hits.fetch_add(1, Ordering::Relaxed);
}

/// `compile` through a disk cache in `dir` (big translated programs take seconds in DXC;
/// the same console shader comes back every run). Returns (DXIL, from cache).
pub fn compile_cached_in(dir: &Path, src: &str, entry: &str, profile: &str) -> Result<(Vec<u8>, bool), String> {
    compile_cached_in_with(dir, src, entry, profile, || compile(src, entry, profile, &[]))
}

type CacheFlight = (PathBuf, u64);

fn cache_flight(key: CacheFlight) -> Arc<Mutex<()>> {
    static FLIGHTS: OnceLock<Mutex<HashMap<CacheFlight, Weak<Mutex<()>>>>> = OnceLock::new();
    let mut flights = FLIGHTS.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    flights.retain(|_, v| v.strong_count() != 0);
    if let Some(flight) = flights.get(&key).and_then(Weak::upgrade) {
        return flight;
    }
    let flight = Arc::new(Mutex::new(()));
    flights.insert(key, Arc::downgrade(&flight));
    flight
}

struct ProcessCacheLock {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

impl Drop for ProcessCacheLock {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::System::Threading::ReleaseMutex(self.handle);
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

fn cache_mutex_name(file: &Path) -> String {
    let absolute = file
        .parent()
        .and_then(|parent| file.file_name().map(|name| normalized_cache_dir(parent).join(name)))
        .unwrap_or_else(|| std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf()));
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in absolute.to_string_lossy().to_lowercase().bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    format!(r"Local\UclDxilCache-{h:016x}")
}

fn normalized_cache_dir(dir: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(dir) {
        return canonical;
    }
    let absolute = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
    for ancestor in absolute.ancestors().skip(1) {
        if let Ok(canonical) = std::fs::canonicalize(ancestor) {
            if let Ok(remainder) = absolute.strip_prefix(ancestor) {
                return canonical.join(remainder);
            }
        }
    }
    absolute
}

fn process_cache_lock(file: &Path) -> Result<ProcessCacheLock, String> {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_ABANDONED, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateMutexW, WaitForSingleObject, INFINITE};
    let name = crate::util::wide(&cache_mutex_name(file));
    let handle = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    if handle.is_null() {
        return Err("DXIL cache: cannot create the cross-process mutex".into());
    }
    let wait_stall = crate::stall::span(crate::stall::StallKind::LockContention);
    let wait = unsafe { WaitForSingleObject(handle, INFINITE) };
    drop(wait_stall);
    if wait != WAIT_OBJECT_0 && wait != WAIT_ABANDONED {
        unsafe { CloseHandle(handle) };
        return Err(format!("DXIL cache: waiting for the cross-process mutex failed ({wait:#x})"));
    }
    Ok(ProcessCacheLock { handle })
}

fn cached_file(file: &Path) -> Option<Vec<u8>> {
    let read = {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        std::fs::read(file)
    };
    if let Ok(b) = read {
        if valid_dxil_container(&b) {
            return Some(b);
        }
    }
    None
}

/// Cheap validation before handing a cached blob to D3D12. DXIL uses the DXBC
/// container header: magic, hash, version, total size, chunk count and offsets.
pub(super) fn valid_dxil_container(blob: &[u8]) -> bool {
    let rd = |at: usize| {
        blob.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    if blob.len() < 36 || blob.get(..4) != Some(b"DXBC") || rd(20) != Some(1) || rd(24) != Some(blob.len()) {
        return false;
    }
    let Some(count) = rd(28) else { return false };
    if count == 0 || count > 64 {
        return false;
    }
    let Some(table_end) = 32usize.checked_add(count * 4) else { return false };
    if table_end > blob.len() {
        return false;
    }
    let mut ranges = Vec::with_capacity(count);
    let mut has_dxil = false;
    for i in 0..count {
        let Some(off) = rd(32 + i * 4) else { return false };
        if off < table_end || off & 3 != 0 {
            return false;
        }
        let Some(size) = rd(off + 4) else { return false };
        let Some(end) = off.checked_add(8).and_then(|v| v.checked_add(size)) else { return false };
        if end > blob.len() || ranges.iter().any(|&(a, b)| off < b && a < end) {
            return false;
        }
        if blob.get(off..off + 4) == Some(b"DXIL") {
            // DxilProgramHeader is six dwords before the bitcode payload.
            if size < 24 || blob.get(off + 16..off + 20) != Some(b"DXIL") {
                return false;
            }
            has_dxil = true;
        }
        ranges.push((off, end));
    }
    has_dxil
}

fn compile_cached_in_with<F>(dir: &Path, src: &str, entry: &str, profile: &str, compile_one: F) -> Result<(Vec<u8>, bool), String>
where
    F: FnOnce() -> Result<Vec<u8>, String>,
{
    compile_cached_keyed(dir, src, cache_key(src, entry, profile), entry, profile, cache_counters(), compile_one)
}

const ERR_MAGIC: &[u8; 8] = b"UCLDXCE1";
const MAX_CACHED_ERR_BYTES: usize = 64 * 1024;

/// Deterministic DXC compiler rejections start with `"dxc: "` (from `compile`).
/// Transient environment/loader/validation/internal-OOM errors are never negatively cached.
fn is_cacheable_dxc_error(raw: &str) -> bool {
    raw.starts_with("dxc: ") && !raw.contains("Internal Compiler error:")
}

fn cached_error_file(file: &Path, key: u64, src_len: usize) -> Option<String> {
    let b = {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        std::fs::read(file)
    }.ok()?;
    let rest = b.strip_prefix(ERR_MAGIC.as_slice())?;
    let (k_bytes, rest) = rest.split_first_chunk::<8>()?;
    let (len_bytes, rest) = rest.split_first_chunk::<8>()?;
    let (msg_len_bytes, msg_bytes) = rest.split_first_chunk::<4>()?;
    if u64::from_le_bytes(*k_bytes) != key || u64::from_le_bytes(*len_bytes) != src_len as u64 {
        return None;
    }
    let msg_len = u32::from_le_bytes(*msg_len_bytes) as usize;
    if msg_len == 0 || msg_len > MAX_CACHED_ERR_BYTES || msg_bytes.len() != msg_len {
        return None;
    }
    String::from_utf8(msg_bytes.to_vec()).ok()
}

fn store_error_file(file: &Path, key: u64, src_len: usize, reason: &str) {
    if reason.is_empty() || reason.len() > MAX_CACHED_ERR_BYTES {
        return;
    }
    let Some(dir) = file.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let mut b = Vec::with_capacity(8 + 8 + 8 + 4 + reason.len());
    b.extend_from_slice(ERR_MAGIC);
    b.extend_from_slice(&key.to_le_bytes());
    b.extend_from_slice(&(src_len as u64).to_le_bytes());
    b.extend_from_slice(&(reason.len() as u32).to_le_bytes());
    b.extend_from_slice(reason.as_bytes());
    let tmp = file.with_extension(format!("err.tmp{}", std::process::id()));
    let written = {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        std::fs::write(&tmp, &b).is_ok()
    };
    let renamed = written && {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        std::fs::rename(&tmp, file).is_ok()
    };
    if written && !renamed {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(test)]
fn compile_cached_in_observed<F>(
    dir: &Path,
    src: &str,
    entry: &str,
    profile: &str,
    counters: &CacheCounters,
    compile_one: F,
) -> Result<(Vec<u8>, bool), String>
where
    F: FnOnce() -> Result<Vec<u8>, String>,
{
    compile_cached_keyed(dir, src, cache_key(src, entry, profile), entry, profile, counters, compile_one)
}

fn compile_cached_keyed<F>(
    dir: &Path,
    src: &str,
    key: u64,
    entry: &str,
    profile: &str,
    counters: &CacheCounters,
    compile_one: F,
) -> Result<(Vec<u8>, bool), String>
where
    F: FnOnce() -> Result<Vec<u8>, String>,
{
    let dir = normalized_cache_dir(dir);
    let file = dir.join(format!("{key:016x}.dxil"));
    let err_file = dir.join(format!("{key:016x}.err"));
    if let Some(b) = cached_file(&file) {
        counters.hits.fetch_add(1, Ordering::Relaxed);
        return Ok((b, true));
    }
    if let Some(err) = cached_error_file(&err_file, key, src.len()) {
        return Err(err);
    }
    // before the locks: a cached-only attempt (non-blocking pipeline creation) must not wait
    // for a worker compiling the same shader
    if CACHED_ONLY.with(|c| c.get()) {
        counters.deferred_misses.fetch_add(1, Ordering::Relaxed);
        MISSED.with(|m| m.set(true));
        return Err("DXIL not compiled yet".into());
    }
    counters.misses.fetch_add(1, Ordering::Relaxed);
    let flight = cache_flight((dir.clone(), key));
    let _guard = flight.lock().unwrap_or_else(|e| e.into_inner());
    let _process_guard = process_cache_lock(&file)?;
    // Another caller may have populated the cache while this one waited.
    if let Some(b) = cached_file(&file) {
        counters.coalesced_hits.fetch_add(1, Ordering::Relaxed);
        return Ok((b, true));
    }
    if let Some(err) = cached_error_file(&err_file, key, src.len()) {
        return Err(err);
    }
    // A corrupt target must be removed before the atomic rename on Windows;
    // rename does not replace an existing file there.
    if file.is_file() {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        let _ = std::fs::remove_file(&file);
    }
    counters.compilations.fetch_add(1, Ordering::Relaxed);
    let raw_result = {
        let _active = Compiling::start();
        compile_one()
    };
    let cacheable_err = matches!(&raw_result, Err(e) if is_cacheable_dxc_error(e));
    let b = match raw_result.and_then(|b| {
        if valid_dxil_container(&b) {
            Ok(b)
        } else {
            Err("DXIL cache: compiler returned an invalid DXIL container".into())
        }
    }) {
        Ok(b) => b,
        Err(e) => {
            let formatted = counters.failure(format!(
                "DXIL cache {} ({profile}, entry {entry:?}, {} B HLSL): {e}",
                file.display(),
                src.len()
            ));
            if cacheable_err {
                store_error_file(&err_file, key, src.len(), &formatted);
            }
            return Err(formatted);
        }
    };
    if err_file.is_file() {
        let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
        let _ = std::fs::remove_file(&err_file);
    }
    if std::fs::create_dir_all(&dir).is_ok() {
        // write to a temporary name first: another thread / process may be reading
        let tmp = file.with_extension(format!("tmp{}", std::process::id()));
        let written = {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::write(&tmp, &b).is_ok()
        };
        let renamed = written && {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            std::fs::rename(&tmp, &file).is_ok()
        };
        if written && !renamed {
            let _stall = crate::stall::span(crate::stall::StallKind::CacheIo);
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok((b, false))
}

/// DXC compiles of programs the disk cache did not have: (running now, finished) – the UCL
/// window shows them (`present::show_compiling`), whatever path the pipeline took (built in
/// the background, or in the title's call when it could not get a stand-in).
static COMPILES: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

struct Compiling;

impl Compiling {
    fn start() -> Compiling {
        COMPILES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Compiling
    }
}

impl Drop for Compiling {
    fn drop(&mut self) {
        COMPILES[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        COMPILES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// (DXC compiles running now, finished so far) – cache misses only.
pub fn compile_counts() -> (usize, usize) {
    (COMPILES[0].load(std::sync::atomic::Ordering::Relaxed), COMPILES[1].load(std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    static CACHED_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static MISSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` without compiling: a program missing from the disk cache fails at once instead
/// (non-blocking pipeline creation). Returns `f`'s result and whether something was missing.
pub fn cached_only<R>(f: impl FnOnce() -> R) -> (R, bool) {
    CACHED_ONLY.with(|c| c.set(true));
    MISSED.with(|m| m.set(false));
    let r = f();
    CACHED_ONLY.with(|c| c.set(false));
    (r, MISSED.with(|m| m.replace(false)))
}

/// True when the current `cached_only` probe recorded a deferred cache miss.
pub(crate) fn cached_only_missed() -> bool {
    CACHED_ONLY.with(|c| c.get()) && MISSED.with(|m| m.get())
}

/// Inside `cached_only`: what is being made is deferred as if its DXIL were missing (the
/// driver's compile of a big program is the slow part then). False outside `cached_only`.
pub fn defer() -> bool {
    let inside = CACHED_ONLY.with(|c| c.get());
    if inside {
        MISSED.with(|m| m.set(true));
    }
    inside
}

/// Inside `cached_only`.
pub fn in_cached_only() -> bool {
    CACHED_ONLY.with(|c| c.get())
}

pub fn compile_cached(src: &str, entry: &str, profile: &str) -> Result<(Vec<u8>, bool), String> {
    compile_generated_in(&cache_dir(), src, entry, profile)
}

fn compile_generated_in(dir: &Path, src: &str, entry: &str, profile: &str) -> Result<(Vec<u8>, bool), String> {
    compile_generated_in_with(dir, src, entry, profile, || compile(src, entry, profile, &[]))
}

fn compile_generated_in_with<F>(dir: &Path, src: &str, entry: &str, profile: &str, compile_one: F) -> Result<(Vec<u8>, bool), String>
where
    F: FnOnce() -> Result<Vec<u8>, String>,
{
    let key = generated_cache_key(src, entry, profile);
    let legacy = cache_key(src, entry, profile);
    if key != legacy {
        let dir = normalized_cache_dir(dir);
        let file = dir.join(format!("{key:016x}.dxil"));
        let legacy_file = dir.join(format!("{legacy:016x}.dxil"));
        let flight = cache_flight((dir.clone(), key));
        let _guard = flight.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(_process_guard) = process_cache_lock(&file) {
            if let Some(bytes) = cached_file(&file).or_else(|| {
                let bytes = cached_file(&legacy_file)?;
                if std::fs::create_dir_all(&dir).is_ok() {
                    let temporary = file.with_extension(format!("promote.tmp{}", std::process::id()));
                    if std::fs::write(&temporary, &bytes).is_ok() {
                        let _ = std::fs::rename(&temporary, &file);
                    }
                    let _ = std::fs::remove_file(temporary);
                }
                Some(bytes)
            }) {
                cache_counters().hits.fetch_add(1, Ordering::Relaxed);
                return Ok((bytes, true));
            }
        }
    }
    compile_cached_keyed(dir, src, key, entry, profile, cache_counters(), compile_one)
}

#[cfg(test)]
mod cache_tests;

/// `src` compiled whole and linked with its memory accessors, whatever their number, with the
/// seconds each took.
#[cfg(test)]
pub(super) fn both_forms(src: &str, profile: &str) -> Result<[(Vec<u8>, f64); 2], String> {
    std::thread::scope(|s| {
        let t = std::thread::Builder::new().stack_size(DXC_STACK).spawn_scoped(s, || {
            let (program, library) = super::emit::linked_form(src, 0).ok_or("no linked form")?;
            let t0 = std::time::Instant::now();
            let linked = compile_linked(&program, &library, "main", profile, &[])?;
            let linked = (linked, t0.elapsed().as_secs_f64());
            let t0 = std::time::Instant::now();
            let whole = compile_whole(src, "main", profile, &[])?;
            Ok([(whole, t0.elapsed().as_secs_f64()), linked])
        });
        t.map_err(|e| e.to_string())?.join().map_err(|_| "DXC: panic".to_string())?
    })
}

/// The disassembly of a DXIL container.
#[cfg(test)]
pub(super) fn disassemble(dxil: &[u8]) -> Result<String, String> {
    let c = compiler()?;
    let buf = DxcBuffer { Ptr: dxil.as_ptr() as *const c_void, Size: dxil.len(), Encoding: 0 };
    unsafe {
        let r: IDxcResult = c.Disassemble(&buf).map_err(|e| format!("Disassemble: {e}"))?;
        output(r.GetStatus(), r.GetErrorBuffer(), r.GetResult()).map(|b| String::from_utf8_lossy(&b).into_owned())
    }
}

#[cfg(test)]
mod accessor_library_tests;

#[cfg(test)]
mod memory_gate_tests;

#[cfg(test)]
mod digest_tests {
    #![cfg(feature = "t-recomp")]
    use super::stamp_dxil_digest;

    fn unsigned_dxbc(len: usize) -> Vec<u8> {
        let mut blob = vec![0u8; len];
        blob[..4].copy_from_slice(b"DXBC");
        blob[20..24].copy_from_slice(&1u32.to_le_bytes());
        blob[24..28].copy_from_slice(&(len as u32).to_le_bytes());
        for (i, byte) in blob[28..].iter_mut().enumerate() {
            *byte = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        blob
    }

    #[test]
    fn unsigned_dxbc_container_is_stamped_with_retail_digest() {
        for len in [32usize, 68, 137] {
            let mut blob = unsigned_dxbc(len);
            let tail_before = blob[20..].to_vec();
            let expected = crate::gpu::dxil::container::hash(&blob[20..]);
            assert_ne!(expected, [0u8; 16]);

            assert!(stamp_dxil_digest(&mut blob), "len={len}");
            assert_eq!(&blob[..4], b"DXBC");
            assert_eq!(&blob[4..20], &expected[..], "len={len}");
            assert_eq!(&blob[20..], &tail_before[..], "len={len}");

            let stamped = blob.clone();
            assert!(!stamp_dxil_digest(&mut blob), "re-stamping must be a no-op (len={len})");
            assert_eq!(blob, stamped);
        }
    }

    #[test]
    fn already_signed_dxbc_container_is_left_untouched() {
        let presets: [[u8; 16]; 3] = [
            [0xAB; 16],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        ];
        for digest in presets {
            let mut blob = unsigned_dxbc(68);
            blob[4..20].copy_from_slice(&digest);
            let original = blob.clone();

            assert!(!stamp_dxil_digest(&mut blob));
            assert_eq!(blob, original);
        }
    }

    #[test]
    fn malformed_short_or_non_dxbc_buffers_are_untouched() {
        let mut empty = Vec::new();
        assert!(!stamp_dxil_digest(&mut empty));
        assert!(empty.is_empty());

        for len in [1usize, 3, 4, 20, 31] {
            let mut short = vec![0u8; len];
            let prefix = len.min(4);
            short[..prefix].copy_from_slice(&b"DXBC"[..prefix]);
            let original = short.clone();

            assert!(!stamp_dxil_digest(&mut short), "len={len}");
            assert_eq!(short, original);
        }

        for magic in [b"DXIL", b"DXB\0", b"; IR"] {
            let mut wrong = unsigned_dxbc(68);
            wrong[..4].copy_from_slice(magic);
            let original = wrong.clone();

            assert!(!stamp_dxil_digest(&mut wrong), "magic={magic:?}");
            assert_eq!(wrong, original);
        }
    }

    #[test]
    fn stamp_dxil_digest_matches_dxil_dll_signature() {
        // Checked-in DXC/dxil.dll-signed containers (covering both < 56 and == 56 mod 64 tails).
        let fixtures: [(&str, &[u8]); 2] = [
            ("dxc_cs_raw_uav", include_bytes!("../../../../../tests/data/dxil/dxc_cs_raw_uav.dxil")),
            ("dxc_ps_basic", include_bytes!("../../../../../tests/data/dxil/dxc_ps_basic.dxil")),
        ];
        for (name, signed) in fixtures {
            let expected: [u8; 16] = signed[4..20].try_into().unwrap();
            assert_ne!(expected, [0u8; 16], "{name}: fixture must carry a non-zero dxil.dll digest");
            let mut blob = signed.to_vec();
            blob[4..20].fill(0);
            assert!(stamp_dxil_digest(&mut blob), "{name}: zeroed digest must be stamped");
            assert_eq!(&blob[4..20], &expected[..], "{name}: stamped digest must match dxil.dll");
            assert_eq!(blob, signed, "{name}: stamping must only write blob[4..20]");
        }

        // Live DXC compile bypassing `stamp_compiled_dxil`: when `dxil.dll` is present alongside
        // `dxcompiler.dll`, zeroing `blob[4..20]` and stamping must reproduce `dxil.dll`'s exact
        // 16-byte signature.
        let Ok(c) = super::compiler() else {
            return;
        };
        let src = "RWByteAddressBuffer dst : register(u0);\n\
                   [numthreads(1, 1, 1)]\n\
                   void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4u, 0x12345678u); }\n";
        let args: Vec<Vec<u16>> = ["-E", "main", "-T", "cs_6_6", "-HV", "2021"]
            .iter()
            .map(|a| crate::util::wide(a))
            .collect();
        let ptrs: Vec<super::PCWSTR> = args.iter().map(|a| super::PCWSTR(a.as_ptr())).collect();
        let buf = super::DxcBuffer {
            Ptr: src.as_ptr() as *const super::c_void,
            Size: src.len(),
            Encoding: super::DXC_CP_UTF8.0,
        };
        let signed = unsafe {
            let r: super::IDxcResult = c.Compile(&buf, Some(&ptrs), None).expect("DXC Compile");
            super::output(r.GetStatus(), r.GetErrorBuffer(), r.GetResult()).expect("DXC output")
        };
        assert!(signed.len() >= 32 && signed.starts_with(b"DXBC"));
        let dxil_dll_digest: [u8; 16] = signed[4..20].try_into().unwrap();
        if dxil_dll_digest == [0u8; 16] {
            // `dxil.dll` is absent in this DXC directory; checked-in fixtures above already
            // verified `dxil.dll` digest parity.
            return;
        }
        let mut blob = signed.clone();
        blob[4..20].fill(0);
        assert!(stamp_dxil_digest(&mut blob));
        assert_eq!(
            &blob[4..20],
            &dxil_dll_digest[..],
            "stamped digest must match live dxil.dll signature",
        );
        assert_eq!(blob, signed);
    }
}
