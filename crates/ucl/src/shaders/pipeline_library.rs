//! Native D3D12 pipeline-library ownership and serialization.
//!
//! D3D12 retains the pointer passed to `CreatePipelineLibrary`, so a reopened library must own
//! its serialized bytes for at least as long as the COM object.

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

pub(crate) fn activate(device: &ID3D12Device) -> std::result::Result<(), String> {
    let Some(ready) = super::warm_library::take_ready() else { return Ok(()) };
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
    if ACTIVE.set(Active { graphics, compute, names: std::array::from_fn(|_| std::sync::Mutex::new(())) }).is_ok() {
        crate::xlog_info!("Pipeline library: activated prepared PSOs for lazy runtime loading");
    }
    Ok(())
}

fn with_name<T>(name: &str, f: impl FnOnce(&Active) -> Option<windows::core::Result<T>>) -> Option<T> {
    let active = ACTIVE.get()?;
    let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % active.names.len();
    let _same_name = active.names[slot].lock().unwrap();
    f(active)?.ok()
}

fn from_previous<T>(name: &str, f: impl FnOnce(&NativeLibrary) -> windows::core::Result<T>) -> Option<T> {
    let previous = BUILD.lock().unwrap().as_ref()?.previous.clone()?;
    let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % previous.names.len();
    let _same_name = previous.names[slot].lock().unwrap();
    let result = f(&previous.library).ok()?;
    if let Some(builder) = BUILD.lock().unwrap().as_mut() {
        builder.imported.insert(name.into());
    }
    Some(result)
}

pub(crate) fn load_compute(name: &str, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC) -> Option<ID3D12PipelineState> {
    from_previous(name, |library| library.load_compute(name, desc))
        .or_else(|| with_name(name, |active| active.compute.as_ref().map(|library| library.load_compute(name, desc))))
}

pub(crate) fn load_graphics(name: &str, desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Option<ID3D12PipelineState> {
    from_previous(name, |library| library.load_graphics(name, desc))
        .or_else(|| with_name(name, |active| active.graphics.as_ref().map(|library| library.load_graphics(name, desc))))
}

pub(crate) fn load_stream(name: &str, desc: &D3D12_PIPELINE_STATE_STREAM_DESC) -> Option<ID3D12PipelineState> {
    from_previous(name, |library| library.load_stream(name, desc))
        .or_else(|| with_name(name, |active| active.graphics.as_ref().map(|library| library.load_stream(name, desc))))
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

pub(crate) fn finish(path: &std::path::Path) -> std::result::Result<usize, String> {
    let builder = BUILD.lock().unwrap().take().ok_or("No pipeline library build is active")?;
    let count = builder.names.len();
    let imported = builder.imported.intersection(&builder.names).count();
    let bytes = builder.library.serialize().map_err(|e| format!("Serializing pipeline library: {e}"))?;
    write_atomic(path, &bytes).map_err(|e| format!("Publishing {}: {e}", path.display()))?;
    if imported != 0 { eprintln!("pipeline library: imported {imported} exact entries from the previous library"); }
    Ok(count)
}

pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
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
        let from: Vec<u16> = temporary.as_os_str().encode_wide().chain([0]).collect();
        let to: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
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

    pub(crate) fn serialize(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; unsafe { self.library.GetSerializedSize() }];
        unsafe { self.library.Serialize(&mut bytes)? };
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests;
