//! Native D3D12 pipeline-library ownership and serialization.
//!
//! D3D12 retains the pointer passed to `CreatePipelineLibrary`, so a reopened library must own
//! its serialized bytes for at least as long as the COM object.

use std::sync::atomic::{AtomicU64, Ordering};
use windows::core::{HSTRING, Interface, Result};
use windows::Win32::Graphics::Direct3D12::*;

struct Builder {
    library: NativeLibrary,
    previous: Option<std::sync::Arc<Previous>>,
    names: std::collections::HashSet<String>,
    imported: std::collections::HashSet<String>,
}

struct Previous {
    library: NativeLibrary,
    names: [std::sync::Mutex<()>; 64],
}

static BUILD: std::sync::Mutex<Option<Builder>> = std::sync::Mutex::new(None);

struct Active {
    graphics: Option<NativeLibrary>,
    compute: Option<NativeLibrary>,
    names: [std::sync::Mutex<()>; 64],
}

static ACTIVE: std::sync::OnceLock<Active> = std::sync::OnceLock::new();

#[derive(Clone, Copy)]
enum LookupKind {
    Compute,
    Graphics,
    Stream,
}

struct Telemetry {
    total_hits: AtomicU64,
    compute_hits: AtomicU64,
    compute_misses: AtomicU64,
    graphics_hits: AtomicU64,
    graphics_misses: AtomicU64,
    stream_hits: AtomicU64,
    stream_misses: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TelemetrySnapshot {
    pub(super) compute_hits: u64,
    pub(super) compute_misses: u64,
    pub(super) graphics_hits: u64,
    pub(super) graphics_misses: u64,
    pub(super) stream_hits: u64,
    pub(super) stream_misses: u64,
}

impl TelemetrySnapshot {
    pub(super) const fn hits(self) -> u64 {
        self.compute_hits + self.graphics_hits + self.stream_hits
    }

    pub(super) const fn misses(self) -> u64 {
        self.compute_misses + self.graphics_misses + self.stream_misses
    }

    pub(super) const fn total(self) -> u64 {
        self.hits() + self.misses()
    }

    pub(super) fn format_line(self, loose_blob_loads: u64) -> String {
        format!(
            "pipeline-library: hits={} (compute={}, graphics={}, stream={}), misses={} (compute={}, graphics={}, stream={}), loose_blob_loads={loose_blob_loads}",
            self.hits(),
            self.compute_hits,
            self.graphics_hits,
            self.stream_hits,
            self.misses(),
            self.compute_misses,
            self.graphics_misses,
            self.stream_misses,
        )
    }
}

impl Telemetry {
    const fn new() -> Self {
        Self {
            total_hits: AtomicU64::new(0),
            compute_hits: AtomicU64::new(0),
            compute_misses: AtomicU64::new(0),
            graphics_hits: AtomicU64::new(0),
            graphics_misses: AtomicU64::new(0),
            stream_hits: AtomicU64::new(0),
            stream_misses: AtomicU64::new(0),
        }
    }

    fn record(&self, kind: LookupKind, hit: bool) {
        let counter = match (kind, hit) {
            (LookupKind::Compute, true) => &self.compute_hits,
            (LookupKind::Compute, false) => &self.compute_misses,
            (LookupKind::Graphics, true) => &self.graphics_hits,
            (LookupKind::Graphics, false) => &self.graphics_misses,
            (LookupKind::Stream, true) => &self.stream_hits,
            (LookupKind::Stream, false) => &self.stream_misses,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        if hit {
            let total_hits = self.total_hits.fetch_add(1, Ordering::Relaxed) + 1;
            if total_hits == 1 || (total_hits >= 64 && total_hits.is_power_of_two()) {
                let loose = crate::hle::d3d12x::real::driver_cache_stats().0;
                crate::xlog_info!("D3D12.X: {}", self.snapshot().format_line(loose));
            }
        }
    }

    fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            compute_hits: self.compute_hits.load(Ordering::Relaxed),
            compute_misses: self.compute_misses.load(Ordering::Relaxed),
            graphics_hits: self.graphics_hits.load(Ordering::Relaxed),
            graphics_misses: self.graphics_misses.load(Ordering::Relaxed),
            stream_hits: self.stream_hits.load(Ordering::Relaxed),
            stream_misses: self.stream_misses.load(Ordering::Relaxed),
        }
    }
}

static TELEMETRY: Telemetry = Telemetry::new();

pub(crate) fn telemetry_summary() -> (u64, Option<String>) {
    if ACTIVE.get().is_none() {
        return (0, None);
    }
    let snap = TELEMETRY.snapshot();
    let total = snap.total();
    if total == 0 {
        return (0, None);
    }
    let loose = crate::hle::d3d12x::real::driver_cache_stats().0;
    (total, Some(snap.format_line(loose)))
}

pub(crate) fn log_telemetry_summary() {
    if let (_, Some(line)) = telemetry_summary() {
        crate::xlog_info!("D3D12.X: final {line}");
    }
}

static LOAD_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());
static HAS_LIBRARY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Block concurrent `ID3D12PipelineLibrary1::Load*` calls while a native pipeline's final
/// `Release` clears UCL side tables and destroys the COM object, preventing a concurrent
/// library load from resurrecting the object across `forget_pso`.
pub(crate) fn block_loads() -> Option<std::sync::RwLockWriteGuard<'static, ()>> {
    if !HAS_LIBRARY.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    Some(LOAD_GATE.write().unwrap_or_else(|e| e.into_inner()))
}

pub(super) fn install_active(graphics: Option<NativeLibrary>, compute: Option<NativeLibrary>) -> bool {
    HAS_LIBRARY.store(true, std::sync::atomic::Ordering::Release);
    ACTIVE
        .set(Active {
            graphics,
            compute,
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
        })
        .is_ok()
}

pub(crate) fn activate(device: &ID3D12Device) -> std::result::Result<(), String> {
    let Some(ready) = super::warm_library::take_ready() else {
        super::local_pipeline_library::activate_best_effort(device);
        return Ok(());
    };
    let driver = crate::hle::d3d12x::real::preparation_driver_cache_scope(device)
        .digest()
        .ok_or("Pipeline library: runtime driver cache scope is unavailable")?;
    if driver != ready.driver { return Err("Pipeline library: runtime adapter or driver differs from the prepared cache".into()) }
    if !NativeLibrary::supported(device) { return Err("Pipeline library: runtime device does not support pipeline libraries".into()) }
    let open = |bytes| NativeLibrary::open_shared(device, bytes);
    let graphics = ready.graphics.map(open).transpose()
        .map_err(|e| format!("Pipeline library: runtime graphics activation failed ({e})"))?;
    let compute = ready.compute.map(open).transpose()
        .map_err(|e| format!("Pipeline library: runtime compute activation failed ({e})"))?;
    if let Some((path, bytes)) = ready.migration {
        write_atomic(&path, &bytes).map_err(|e| format!("Pipeline library: writing migrated receipt: {e}"))?;
    }
    if install_active(graphics, compute) {
        crate::xlog_info!("Pipeline library: activated prepared PSOs for lazy runtime loading");
    }
    Ok(())
}

fn with_name<T>(
    name: &str,
    kind: LookupKind,
    f: impl FnOnce(&Active) -> Option<T>,
) -> Option<T> {
    let active = ACTIVE.get()?;
    let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % active.names.len();
    let same_name = active.names[slot].lock().unwrap();
    let hit = {
        let _load = LOAD_GATE.read().unwrap_or_else(|e| e.into_inner());
        f(active)
    };
    drop(same_name);
    TELEMETRY.record(kind, hit.is_some());
    hit
}

fn from_previous<T>(name: &str, f: impl FnOnce(&NativeLibrary) -> windows::core::Result<T>) -> Option<T> {
    let previous = BUILD.lock().unwrap().as_ref()?.previous.clone()?;
    let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % previous.names.len();
    let _same_name = previous.names[slot].lock().unwrap();
    let result = {
        let _load = LOAD_GATE.read().unwrap_or_else(|e| e.into_inner());
        f(&previous.library).ok()?
    };
    if let Some(builder) = BUILD.lock().unwrap().as_mut() {
        builder.imported.insert(name.into());
    }
    Some(result)
}

pub(crate) fn load_compute(name: &str, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC) -> Option<ID3D12PipelineState> {
    from_previous(name, |library| library.load_compute(name, desc)).or_else(|| {
        with_name(name, LookupKind::Compute, |active| {
            active
                .compute
                .as_ref()
                .and_then(|library| library.load_compute(name, desc).ok())
        })
    })
}

pub(crate) fn load_graphics(name: &str, desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Option<ID3D12PipelineState> {
    from_previous(name, |library| library.load_graphics(name, desc)).or_else(|| {
        with_name(name, LookupKind::Graphics, |active| {
            active.graphics.as_ref().and_then(|library| library.load_graphics(name, desc).ok())
        })
    })
}

pub(crate) fn load_stream(name: &str, desc: &D3D12_PIPELINE_STATE_STREAM_DESC) -> Option<ID3D12PipelineState> {
    from_previous(name, |library| library.load_stream(name, desc)).or_else(|| {
        with_name(name, LookupKind::Stream, |active| {
            active.graphics.as_ref().and_then(|library| library.load_stream(name, desc).ok())
        })
    })
}

pub(crate) fn building() -> bool { BUILD.lock().unwrap().is_some() }

pub(crate) fn begin(device: &ID3D12Device, previous: Option<&std::path::Path>) -> std::result::Result<bool, String> {
    if !NativeLibrary::supported(device) { return Ok(false) }
    let library = NativeLibrary::empty(device).map_err(|e| format!("Creating pipeline library: {e}"))?;
    let previous = previous
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| NativeLibrary::open(device, bytes).ok())
        .map(|library| std::sync::Arc::new(Previous {
            library,
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
        }));
    let mut active = BUILD.lock().unwrap();
    if active.is_some() { return Err("A pipeline library build is already active".into()); }
    HAS_LIBRARY.store(true, std::sync::atomic::Ordering::Release);
    *active = Some(Builder { library, previous, names: Default::default(), imported: Default::default() });
    Ok(true)
}

pub(crate) fn store(name: String, pipeline: &ID3D12PipelineState) -> std::result::Result<(), String> {
    let mut active = BUILD.lock().unwrap();
    let Some(builder) = active.as_mut() else { return Ok(()) };
    if !builder.names.insert(name.clone()) { return Ok(()) }
    if let Err(e) = builder.library.store(&name, pipeline) {
        builder.names.remove(&name);
        return Err(format!("Storing pipeline {name}: {e}"));
    }
    Ok(())
}

pub(crate) fn abort() { *BUILD.lock().unwrap() = None; }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FinishStats {
    pub(super) count: usize,
    pub(super) imported: usize,
    pub(super) bytes: u64,
    pub(super) hash: u64,
}

pub(super) fn current_serialized_size() -> usize {
    BUILD.lock().unwrap().as_ref().map_or(0, |b| b.library.serialized_size())
}

pub(super) fn contains_building_name(name: &str) -> bool {
    BUILD.lock().unwrap().as_ref().is_some_and(|b| b.names.contains(name))
}

pub(super) fn finish_bounded(
    path: &std::path::Path,
    max_bytes: u64,
) -> std::result::Result<Option<FinishStats>, String> {
    let Builder { library, previous, names, imported } =
        BUILD.lock().unwrap().take().ok_or("No pipeline library build is active")?;
    let count = names.len();
    if count == 0 {
        return Ok(None);
    }
    let imported_count = imported.intersection(&names).count();
    drop(names);
    drop(imported);
    let estimated = library.serialized_size() as u64;
    if estimated == 0 {
        return Ok(None);
    }
    if estimated > max_bytes {
        return Err(format!(
            "Serialized pipeline library ({:.1} MiB) exceeds cap ({:.1} MiB)",
            estimated as f64 / (1024.0 * 1024.0),
            max_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    // Drop the previous library and its backing serialized buffer before allocating the new
    // serialization buffer so old and new `.plib` buffers do not coexist at 2x peak RAM.
    drop(previous);
    let bytes = library.serialize().map_err(|e| format!("Serializing pipeline library: {e}"))?;
    drop(library);
    if bytes.is_empty() {
        return Ok(None);
    }
    if bytes.len() as u64 > max_bytes {
        return Err(format!(
            "Serialized pipeline library ({:.1} MiB) exceeds cap ({:.1} MiB)",
            bytes.len() as f64 / (1024.0 * 1024.0),
            max_bytes as f64 / (1024.0 * 1024.0),
        ));
    }
    let hash = crate::gpu::shader::fnv64(&bytes);
    write_atomic(path, &bytes).map_err(|e| format!("Publishing {}: {e}", path.display()))?;
    Ok(Some(FinishStats {
        count,
        imported: imported_count,
        bytes: bytes.len() as u64,
        hash,
    }))
}

pub(crate) fn finish(path: &std::path::Path) -> std::result::Result<usize, String> {
    let builder = BUILD.lock().unwrap().take().ok_or("No pipeline library build is active")?;
    let count = builder.names.len();
    let imported = builder.imported.intersection(&builder.names).count();
    let bytes = builder.library.serialize().map_err(|e| format!("Serializing pipeline library: {e}"))?;
    write_atomic(path, &bytes).map_err(|e| format!("Publishing {}: {e}", path.display()))?;
    if imported != 0 { eprintln!("pipeline library: imported {imported} exact entries from the previous library"); }
    Ok(count)
}

fn is_transient_move_error(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

pub(super) fn retry_transient_move<F: FnMut() -> std::io::Result<()>>(
    mut op: F,
    mut sleep: impl FnMut(std::time::Duration),
) -> std::io::Result<()> {
    const MAX_ATTEMPTS: usize = 5;
    const RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(20);
    for attempt in 0..MAX_ATTEMPTS {
        match op() {
            Ok(()) => return Ok(()),
            Err(e) if attempt + 1 < MAX_ATTEMPTS && is_transient_move_error(&e) => {
                sleep(RETRY_DELAY);
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

pub(crate) fn move_atomic(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };
    if let Some(parent) = to.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let from_w: Vec<u16> = from.as_os_str().encode_wide().chain([0]).collect();
    let to_w: Vec<u16> = to.as_os_str().encode_wide().chain([0]).collect();
    retry_transient_move(
        || {
            if unsafe { MoveFileExW(from_w.as_ptr(), to_w.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } == 0 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        },
        std::thread::sleep,
    )
}

pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let (temporary, mut file) = loop {
        let candidate = path.with_extension(format!("tmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        move_atomic(&temporary, path)
    })();
    if result.is_err() { let _ = std::fs::remove_file(temporary); }
    result
}

#[cfg(test)]
pub(crate) static BUILD_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) struct NativeLibrary {
    library: ID3D12PipelineLibrary1,
    _serialized: std::sync::Arc<[u8]>,
}

impl NativeLibrary {
    pub(crate) fn supported(device: &ID3D12Device) -> bool {
        let mut feature = D3D12_FEATURE_DATA_SHADER_CACHE::default();
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_CACHE,
                (&mut feature as *mut D3D12_FEATURE_DATA_SHADER_CACHE).cast(),
                std::mem::size_of_val(&feature) as u32,
            )
        }
        .is_ok()
            && feature.SupportFlags.0 & D3D12_SHADER_CACHE_SUPPORT_LIBRARY.0 != 0
    }

    pub(crate) fn empty(device: &ID3D12Device) -> Result<Self> {
        Self::open_shared(device, std::sync::Arc::from([]))
    }

    pub(crate) fn open(device: &ID3D12Device, serialized: Vec<u8>) -> Result<Self> {
        Self::open_shared(device, serialized.into())
    }

    pub(crate) fn open_shared(device: &ID3D12Device, serialized: std::sync::Arc<[u8]>) -> Result<Self> {
        let device: ID3D12Device1 = device.cast()?;
        let library = if serialized.is_empty() {
            let mut library = std::ptr::null_mut();
            unsafe {
                (Interface::vtable(&device).CreatePipelineLibrary)(
                    Interface::as_raw(&device),
                    std::ptr::null(),
                    0,
                    &ID3D12PipelineLibrary1::IID,
                    &mut library,
                ).ok()?;
                ID3D12PipelineLibrary1::from_raw(library)
            }
        } else {
            unsafe { device.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&serialized)? }
        };
        Ok(Self { library, _serialized: serialized })
    }

    pub(crate) fn store(&self, name: &str, pipeline: &ID3D12PipelineState) -> Result<()> {
        unsafe { self.library.StorePipeline(&HSTRING::from(name), pipeline) }
    }

    pub(crate) fn load_compute(
        &self,
        name: &str,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> Result<ID3D12PipelineState> {
        unsafe { self.library.LoadComputePipeline(&HSTRING::from(name), desc) }
    }

    pub(crate) fn load_graphics(
        &self,
        name: &str,
        desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Result<ID3D12PipelineState> {
        unsafe { self.library.LoadGraphicsPipeline(&HSTRING::from(name), desc) }
    }

    pub(crate) fn load_stream(
        &self,
        name: &str,
        desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    ) -> Result<ID3D12PipelineState> {
        unsafe { self.library.LoadPipeline(&HSTRING::from(name), desc) }
    }

    pub(crate) fn serialized_size(&self) -> usize {
        unsafe { self.library.GetSerializedSize() }
    }

    pub(crate) fn serialize(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.serialized_size()];
        unsafe { self.library.Serialize(&mut bytes)? };
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests;
