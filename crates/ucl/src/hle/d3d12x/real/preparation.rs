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
    #[cfg(all(test, feature = "t-core-host"))]
    pub(crate) fn preparing_for_test() -> bool {
        PREPARING.load(Ordering::Acquire)
    }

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

    /// Record the active preparation adapter's PCI vendor ID so vendor-gated compile paths
    /// (`medium_compute_compile`, etc.) match the live runtime device during offline replay.
    pub(crate) fn note_adapter_vendor(vendor: u32) {
        ADAPTER_VENDOR.store(vendor, Ordering::Release);
    }

    /// Replay a captured compute PSO recipe on `device` through the exact live translation and
    /// driver-cache persistence path: tries `ComputeBuild::Whole` first (so live gameplay gets
    /// single-blob `CachedWhole` hits), falls back to `dispatch_chain` pieces on failure (plus
    /// `DirectChain` whole when `prewarm_indirect_whole`), and optionally warms `remap_fallback`.
    /// Releases every created PSO immediately.
    pub(crate) unsafe fn prepare_compute(
        device: usize,
        cs: &[u8],
        flags: i32,
        node_mask: u32,
        prewarm_indirect_whole: bool,
        prewarm_remap_fallback: bool,
    ) -> Result<(), String> {
        use crate::gpu::recomp::pso::{console_to_dxil_for, is_console, Stage};
        if !is_console(cs) {
            return Err("compute shader is not a console container".into());
        }
        let this = device as *mut c_void;
        let split = wave32_only(this);
        let f: PsoFn = std::mem::transmute(orig_fn(this, slot_of(this, "CreateComputePipelineState")));
        let record = crate::gpu::shader::fnv64(cs);
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            NodeMask: node_mask,
            Flags: D3D12_PIPELINE_STATE_FLAGS(flags),
            ..Default::default()
        };
        with_switch_fallback(|| -> Result<(), String> {
            let compiled = console_to_dxil_for(cs, Stage::Compute, 0, split)
                .map_err(|e| format!("CS translation failed: {e}"))?;
            let rs = abi_rs_for(this, &compiled.samplers)
                .ok_or_else(|| "compute ABI root signature failed".to_string())?;
            let iid = pc_iid(Kind::PipelineState);
            let mut out: *mut c_void = std::ptr::null_mut();
            let (hr, _, _) = compute_container(
                this,
                f,
                &desc,
                rs,
                &compiled.dxil,
                &compiled.samplers,
                record,
                &iid,
                &mut out,
                ComputeBuild::Whole,
            );
            if !out.is_null() {
                forget_pso(out as usize);
                super::super::pso_async::release(out as usize);
            }
            super::super::late_release::drain_known(true);
            let mut primary = if hr >= 0 {
                Ok(())
            } else {
                Err(format!("compute Whole PSO failed ({hr:#x})"))
            };
            if primary.is_err() {
                if let Some(plan) = compiled.dispatch_chain.as_deref().filter(|p| p.pieces.len() >= 2) {
                    primary = dispatch_chain::prepare_pieces(
                        this,
                        f,
                        &desc,
                        record,
                        &compiled.samplers,
                        plan,
                    );
                    super::super::late_release::drain_known(true);
                    if primary.is_ok() && prewarm_indirect_whole {
                        let _ = dispatch_chain::prepare_direct_chain_whole(
                            this,
                            f,
                            &desc,
                            record,
                            &compiled.dxil,
                            &compiled.samplers,
                        );
                        super::super::late_release::drain_known(true);
                    }
                }
            }
            if primary.is_ok() && prewarm_remap_fallback && compiled.dispatch_remap.is_some() {
                let mem_windows = crate::gpu::recomp::pso::mem_windows();
                if let Ok(noremap_dxil) =
                    crate::gpu::recomp::pso::console_dxil_noremap(cs, split, mem_windows)
                {
                    let mut fb_out: *mut c_void = std::ptr::null_mut();
                    let _ = compute_container(
                        this,
                        f,
                        &desc,
                        rs,
                        &noremap_dxil,
                        &compiled.samplers,
                        record,
                        &iid,
                        &mut fb_out,
                        ComputeBuild::Whole,
                    );
                    if !fb_out.is_null() {
                        forget_pso(fb_out as usize);
                        super::super::pso_async::release(fb_out as usize);
                    }
                    super::super::late_release::drain_known(true);
                }
            }
            primary
        })
    }

    /// Replay a captured un-mutated legacy `D3D12_GRAPHICS_PIPELINE_STATE_DESC` recipe on `device`,
    /// applying the exact live `OPTIONS16` dynamic depth bias policy (with retry without the flag
    /// on failure), `with_switch_fallback`, optional `quad_sample_mask` variant, and immediate
    /// release/drain.
    pub(crate) unsafe fn prepare_legacy_graphics(
        device: usize,
        raw_desc: &[u8; super::super::pso_recipes::GFX_DESC_SIZE],
        inputs: &[super::super::pso_recipes::InputElementRecipe],
        stream_output: Option<&super::super::pso_recipes::StreamOutputRecipe>,
        stages: [Option<&[u8]>; 5],
        prewarm_quad_mask: bool,
    ) -> Result<(), String> {
        let mut input_names: Vec<std::ffi::CString> = Vec::with_capacity(inputs.len());
        let mut input_elems: Vec<D3D12_INPUT_ELEMENT_DESC> = Vec::with_capacity(inputs.len());
        for e in inputs {
            let semantic_ptr = match &e.semantic_name {
                Some(bytes) => {
                    let c = std::ffi::CString::new(bytes.as_slice())
                        .map_err(|_| "NUL byte in input semantic name".to_string())?;
                    let ptr = PCSTR(c.as_ptr().cast());
                    input_names.push(c);
                    ptr
                }
                None => PCSTR(std::ptr::null()),
            };
            input_elems.push(D3D12_INPUT_ELEMENT_DESC {
                SemanticName: semantic_ptr,
                SemanticIndex: e.semantic_index,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(e.format),
                InputSlot: e.input_slot,
                AlignedByteOffset: e.aligned_byte_offset,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.input_slot_class),
                InstanceDataStepRate: e.instance_data_step_rate,
            });
        }
        let mut so_names: Vec<std::ffi::CString> = Vec::new();
        let mut so_entries: Vec<D3D12_SO_DECLARATION_ENTRY> = Vec::new();
        let mut so_strides: Vec<u32> = Vec::new();
        let so_desc = if let Some(so) = stream_output {
            for e in &so.entries {
                let semantic_ptr = match &e.semantic_name {
                    Some(bytes) => {
                        let c = std::ffi::CString::new(bytes.as_slice())
                            .map_err(|_| "NUL byte in stream-output semantic name".to_string())?;
                        let ptr = PCSTR(c.as_ptr().cast());
                        so_names.push(c);
                        ptr
                    }
                    None => PCSTR(std::ptr::null()),
                };
                so_entries.push(D3D12_SO_DECLARATION_ENTRY {
                    Stream: e.stream,
                    SemanticName: semantic_ptr,
                    SemanticIndex: e.semantic_index,
                    StartComponent: e.start_component,
                    ComponentCount: e.component_count,
                    OutputSlot: e.output_slot,
                });
            }
            so_strides.extend_from_slice(&so.strides);
            D3D12_STREAM_OUTPUT_DESC {
                pSODeclaration: if so_entries.is_empty() {
                    std::ptr::null()
                } else {
                    so_entries.as_ptr()
                },
                NumEntries: so_entries.len() as u32,
                pBufferStrides: if so_strides.is_empty() {
                    std::ptr::null()
                } else {
                    so_strides.as_ptr()
                },
                NumStrides: so_strides.len() as u32,
                RasterizedStream: so.rasterized_stream,
            }
        } else {
            D3D12_STREAM_OUTPUT_DESC::default()
        };

        let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC =
            std::ptr::read_unaligned(raw_desc.as_ptr().cast());
        desc.pRootSignature = std::mem::ManuallyDrop::new(None);
        desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE::default();
        desc.VS = stages[0].map(bytecode).unwrap_or_default();
        desc.PS = stages[1].map(bytecode).unwrap_or_default();
        desc.DS = stages[2].map(bytecode).unwrap_or_default();
        desc.HS = stages[3].map(bytecode).unwrap_or_default();
        desc.GS = stages[4].map(bytecode).unwrap_or_default();
        desc.InputLayout = D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: if input_elems.is_empty() {
                std::ptr::null()
            } else {
                input_elems.as_ptr()
            },
            NumElements: input_elems.len() as u32,
        };
        desc.StreamOutput = so_desc;

        let this = device as *mut c_void;
        let f: PsoFn =
            std::mem::transmute(orig_fn(this, slot_of(this, "CreateGraphicsPipelineState")));
        let orig_flags = desc.Flags;
        let already_dynamic =
            (orig_flags.0 as u32 & super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS) != 0;
        let want_dynamic = !already_dynamic
            && desc.StreamOutput.NumEntries == 0
            && super::super::device_x::dynamic_depth_bias_supported(this);
        let has_console_ps = stages[1].is_some_and(crate::gpu::recomp::pso::is_console);

        let run_once =
            |d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, quad_mask: bool| -> Result<(), String> {
                let mut out: *mut c_void = std::ptr::null_mut();
                let hr = with_switch_fallback(|| {
                    translated_graphics_pso_once_with(
                        this,
                        f,
                        d as *const _ as *const c_void,
                        &pc_iid(Kind::PipelineState),
                        &mut out,
                        true,
                        false,
                        quad_mask,
                    )
                });
                let ok = matches!(hr, Some(h) if h >= 0) && !out.is_null();
                if !out.is_null() {
                    forget_pso(out as usize);
                    super::super::pso_async::release(out as usize);
                }
                super::super::late_release::drain_known(true);
                if ok {
                    Ok(())
                } else {
                    match hr {
                        Some(h) => Err(format!("legacy graphics PSO failed ({h:#x})")),
                        None => Err("legacy graphics PSO could not be translated".into()),
                    }
                }
            };

        if want_dynamic {
            desc.Flags = D3D12_PIPELINE_STATE_FLAGS(
                orig_flags.0 | super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS as i32,
            );
            if run_once(&desc, false).is_ok() {
                if prewarm_quad_mask && has_console_ps {
                    let _ = run_once(&desc, true);
                }
                drop((input_elems, input_names, so_entries, so_strides, so_names));
                return Ok(());
            }
            desc.Flags = orig_flags;
        }
        let res = run_once(&desc, false);
        if res.is_ok() && prewarm_quad_mask && has_console_ps {
            let _ = run_once(&desc, true);
        }
        drop((input_elems, input_names, so_entries, so_strides, so_names));
        res
    }

    /// Replay a captured un-mutated pipeline-state stream recipe on `device` through the exact
    /// live dispatch order (`translated_mesh_stream` -> `stream_pipeline_for` ->
    /// `StreamPipeline::Graphics` with `stream_dynamic_depth_bias_enabled()` / `GraphicsStream` /
    /// `Compute`), releasing and draining every created PSO immediately.
    pub(crate) unsafe fn prepare_stream<'a>(
        device: usize,
        subobjects: &[super::super::pso_recipes::StreamSubobjectRecipe],
        shader_lookup: &dyn Fn(u64) -> Option<&'a [u8]>,
        prewarm_indirect_whole: bool,
        prewarm_remap_fallback: bool,
        prewarm_quad_mask: bool,
    ) -> Result<(), String> {
        let built = ReconstructedStream::build(subobjects, shader_lookup)?;
        let desc = [built.stream.0.len(), built.stream.0.as_ptr() as usize];
        let desc_ptr = desc.as_ptr() as *const c_void;
        let this = device as *mut c_void;
        let iid = pc_iid(Kind::PipelineState);

        let mut out: *mut c_void = std::ptr::null_mut();
        if let Some(hr) = translated_mesh_stream(this, desc_ptr, &iid, &mut out) {
            if !out.is_null() {
                forget_pso(out as usize);
                super::super::pso_async::release(out as usize);
            }
            super::super::late_release::drain_known(true);
            if hr >= 0 && prewarm_quad_mask {
                let mut qout: *mut c_void = std::ptr::null_mut();
                if translated_direct_mesh_quad_mask_variant(this, desc_ptr, &iid, &mut qout)
                    .is_some()
                    && !qout.is_null()
                {
                    forget_pso(qout as usize);
                    super::super::pso_async::release(qout as usize);
                }
                super::super::late_release::drain_known(true);
            }
            drop(built);
            return if hr >= 0 {
                Ok(())
            } else {
                Err(format!("mesh stream PSO failed ({hr:#x})"))
            };
        }

        let res = match stream_pipeline_for(this, desc_ptr) {
            StreamPipeline::Graphics(mut d, cacheable) => {
                let gfx_f: PsoFn = std::mem::transmute(orig_fn(
                    this,
                    slot_of(this, "CreateGraphicsPipelineState"),
                ));
                let orig_flags = d.Flags;
                let already_dynamic =
                    (orig_flags.0 as u32 & super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS) != 0;
                let has_console_gs =
                    shader_bytes(&d.GS).is_some_and(crate::gpu::recomp::pso::is_console);
                let has_console_ps =
                    shader_bytes(&d.PS).is_some_and(crate::gpu::recomp::pso::is_console);
                let want_dynamic = !already_dynamic
                    && !has_console_gs
                    && d.StreamOutput.NumEntries == 0
                    && super::super::device_x::stream_dynamic_depth_bias_enabled()
                    && super::super::device_x::dynamic_depth_bias_supported(this);
                let run_gfx =
                    |gd: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, quad_mask: bool| -> Result<(), String> {
                        let mut g_out: *mut c_void = std::ptr::null_mut();
                        let hr = with_switch_fallback(|| {
                            translated_graphics_pso_once_with(
                                this,
                                gfx_f,
                                gd as *const _ as *const c_void,
                                &iid,
                                &mut g_out,
                                cacheable,
                                false,
                                quad_mask,
                            )
                        });
                        let ok = matches!(hr, Some(h) if h >= 0) && !g_out.is_null();
                        if !g_out.is_null() {
                            forget_pso(g_out as usize);
                            super::super::pso_async::release(g_out as usize);
                        }
                        super::super::late_release::drain_known(true);
                        if ok {
                            Ok(())
                        } else {
                            match hr {
                                Some(h) => Err(format!("stream-projected graphics PSO failed ({h:#x})")),
                                None => Err("stream-projected graphics PSO could not be translated".into()),
                            }
                        }
                    };
                if want_dynamic {
                    d.Flags = D3D12_PIPELINE_STATE_FLAGS(
                        orig_flags.0 | super::super::device_x::FLAG_DYNAMIC_DEPTH_BIAS as i32,
                    );
                    if run_gfx(&d, false).is_ok() {
                        if prewarm_quad_mask && has_console_ps {
                            let _ = run_gfx(&d, true);
                        }
                        Ok(())
                    } else {
                        d.Flags = orig_flags;
                        let res = run_gfx(&d, false);
                        if res.is_ok() && prewarm_quad_mask && has_console_ps {
                            let _ = run_gfx(&d, true);
                        }
                        res
                    }
                } else {
                    let res = run_gfx(&d, false);
                    if res.is_ok() && prewarm_quad_mask && has_console_ps {
                        let _ = run_gfx(&d, true);
                    }
                    res
                }
            }
            StreamPipeline::GraphicsStream => {
                let mut gs_out: *mut c_void = std::ptr::null_mut();
                let hr = translated_graphics_stream(this, desc_ptr, &iid, &mut gs_out);
                let ok = matches!(hr, Some(h) if h >= 0) && !gs_out.is_null();
                if !gs_out.is_null() {
                    forget_pso(gs_out as usize);
                    super::super::pso_async::release(gs_out as usize);
                }
                super::super::late_release::drain_known(true);
                if ok && prewarm_quad_mask {
                    let mut qout: *mut c_void = std::ptr::null_mut();
                    let _ = with_switch_fallback(|| {
                        translated_graphics_stream_once_with(this, desc_ptr, &iid, &mut qout, true)
                    });
                    if !qout.is_null() {
                        forget_pso(qout as usize);
                        super::super::pso_async::release(qout as usize);
                    }
                    super::super::late_release::drain_known(true);
                }
                if ok {
                    Ok(())
                } else {
                    match hr {
                        Some(h) => Err(format!("graphics stream PSO failed ({h:#x})")),
                        None => Err("graphics stream PSO could not be translated".into()),
                    }
                }
            }
            StreamPipeline::Compute(d) => {
                let cs = shader_bytes(&d.CS)
                    .ok_or_else(|| "compute stream missing shader bytecode".to_string())?;
                Self::prepare_compute(
                    device,
                    cs,
                    d.Flags.0,
                    d.NodeMask,
                    prewarm_indirect_whole,
                    prewarm_remap_fallback,
                )
            }
            StreamPipeline::Unknown => {
                Err("stream recipe does not contain a translatable console pipeline".into())
            }
        };
        drop(built);
        res
    }
}

struct ReconstructedStream {
    stream: StreamOut,
    _input_names: Vec<std::ffi::CString>,
    _input_elems: Vec<Box<[D3D12_INPUT_ELEMENT_DESC]>>,
    _so_names: Vec<std::ffi::CString>,
    _so_entries: Vec<Box<[D3D12_SO_DECLARATION_ENTRY]>>,
    _so_strides: Vec<Box<[u32]>>,
    _view_locs: Vec<Box<[D3D12_VIEW_INSTANCE_LOCATION]>>,
}

impl ReconstructedStream {
    fn build<'a>(
        subobjects: &[super::super::pso_recipes::StreamSubobjectRecipe],
        shader_lookup: &dyn Fn(u64) -> Option<&'a [u8]>,
    ) -> Result<Self, String> {
        use super::super::pso_recipes::StreamSubobjectRecipe;
        let mut stream = StreamOut::default();
        let mut input_names: Vec<std::ffi::CString> = Vec::new();
        let mut input_elems: Vec<Box<[D3D12_INPUT_ELEMENT_DESC]>> = Vec::new();
        let mut so_names: Vec<std::ffi::CString> = Vec::new();
        let mut so_entries: Vec<Box<[D3D12_SO_DECLARATION_ENTRY]>> = Vec::new();
        let mut so_strides: Vec<Box<[u32]>> = Vec::new();
        let mut view_locs: Vec<Box<[D3D12_VIEW_INSTANCE_LOCATION]>> = Vec::new();

        for sub in subobjects {
            match sub {
                StreamSubobjectRecipe::Shader { ty, shader_key } => {
                    let sub_ty = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(*ty as i32);
                    match shader_key {
                        Some(key) => {
                            let bytes = shader_lookup(*key)
                                .ok_or_else(|| format!("missing shader blob {key:016x}"))?;
                            stream.shader(sub_ty, bytes);
                        }
                        None => {
                            stream.put(sub_ty, &D3D12_SHADER_BYTECODE::default());
                        }
                    }
                }
                StreamSubobjectRecipe::StreamOutput(so) => {
                    let mut entries = Vec::with_capacity(so.entries.len());
                    for e in &so.entries {
                        let semantic_ptr = match &e.semantic_name {
                            Some(bytes) => {
                                let c = std::ffi::CString::new(bytes.as_slice()).map_err(|_| {
                                    "NUL byte in stream-output semantic name".to_string()
                                })?;
                                let ptr = PCSTR(c.as_ptr().cast());
                                so_names.push(c);
                                ptr
                            }
                            None => PCSTR(std::ptr::null()),
                        };
                        entries.push(D3D12_SO_DECLARATION_ENTRY {
                            Stream: e.stream,
                            SemanticName: semantic_ptr,
                            SemanticIndex: e.semantic_index,
                            StartComponent: e.start_component,
                            ComponentCount: e.component_count,
                            OutputSlot: e.output_slot,
                        });
                    }
                    let boxed_entries = entries.into_boxed_slice();
                    let boxed_strides = so.strides.clone().into_boxed_slice();
                    let desc = D3D12_STREAM_OUTPUT_DESC {
                        pSODeclaration: if boxed_entries.is_empty() {
                            std::ptr::null()
                        } else {
                            boxed_entries.as_ptr()
                        },
                        NumEntries: boxed_entries.len() as u32,
                        pBufferStrides: if boxed_strides.is_empty() {
                            std::ptr::null()
                        } else {
                            boxed_strides.as_ptr()
                        },
                        NumStrides: boxed_strides.len() as u32,
                        RasterizedStream: so.rasterized_stream,
                    };
                    so_entries.push(boxed_entries);
                    so_strides.push(boxed_strides);
                    stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, &desc);
                }
                StreamSubobjectRecipe::InputLayout(inputs) => {
                    let mut elems = Vec::with_capacity(inputs.len());
                    for e in inputs {
                        let semantic_ptr = match &e.semantic_name {
                            Some(bytes) => {
                                let c = std::ffi::CString::new(bytes.as_slice())
                                    .map_err(|_| "NUL byte in input semantic name".to_string())?;
                                let ptr = PCSTR(c.as_ptr().cast());
                                input_names.push(c);
                                ptr
                            }
                            None => PCSTR(std::ptr::null()),
                        };
                        elems.push(D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: semantic_ptr,
                            SemanticIndex: e.semantic_index,
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(e.format),
                            InputSlot: e.input_slot,
                            AlignedByteOffset: e.aligned_byte_offset,
                            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.input_slot_class),
                            InstanceDataStepRate: e.instance_data_step_rate,
                        });
                    }
                    let boxed = elems.into_boxed_slice();
                    let desc = D3D12_INPUT_LAYOUT_DESC {
                        pInputElementDescs: if boxed.is_empty() {
                            std::ptr::null()
                        } else {
                            boxed.as_ptr()
                        },
                        NumElements: boxed.len() as u32,
                    };
                    input_elems.push(boxed);
                    stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, &desc);
                }
                StreamSubobjectRecipe::ViewInstancing(vi) => {
                    let locs: Box<[D3D12_VIEW_INSTANCE_LOCATION]> = vi
                        .locations
                        .iter()
                        .map(|&(vp, rt)| D3D12_VIEW_INSTANCE_LOCATION {
                            ViewportArrayIndex: vp,
                            RenderTargetArrayIndex: rt,
                        })
                        .collect();
                    let desc = D3D12_VIEW_INSTANCING_DESC {
                        ViewInstanceCount: locs.len() as u32,
                        pViewInstanceLocations: if locs.is_empty() {
                            std::ptr::null()
                        } else {
                            locs.as_ptr()
                        },
                        Flags: D3D12_VIEW_INSTANCING_FLAGS(vi.flags),
                    };
                    view_locs.push(locs);
                    stream.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, &desc);
                }
                StreamSubobjectRecipe::Raw { ty, payload } => {
                    let Some((expected, palign)) = super::super::null::subobject_payload(*ty) else {
                        return Err(format!("unsupported stream subobject type {ty}"));
                    };
                    if payload.len() != expected {
                        return Err(format!(
                            "stream subobject {ty} length {} != expected {expected}",
                            payload.len()
                        ));
                    }
                    stream.raw(*ty, payload, palign == 8);
                }
            }
        }
        Ok(Self {
            stream,
            _input_names: input_names,
            _input_elems: input_elems,
            _so_names: so_names,
            _so_entries: so_entries,
            _so_strides: so_strides,
            _view_locs: view_locs,
        })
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
    dispatch_chain::evict_signatures_for_device(dev_raw);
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

#[cfg(test)]
mod recipe_replay_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use crate::hle::d3d12x::pso_recipes::{self, Recipe};
    use std::ffi::CString;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    #[test]
    fn stream_recipe_h2_0_vs_h2_1_key_identity_parity() {
        let vs = crate::gpu::xbox::tests::sample(
            1,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[])],
        );
        let ps = crate::gpu::xbox::tests::sample(
            0,
            &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[(5, 1)])],
        );
        let vs_key = crate::gpu::shader::fnv64(&vs);
        let ps_key = crate::gpu::shader::fnv64(&ps);
        let vs_dxil = [0x11u8; 48];
        let ps_dxil = [0x22u8; 36];
        let caps = StreamCaps {
            depth_bounds: true,
            independent_stencil_masks: true,
            view_instancing: true,
        };
        let sem = CString::new("POSITION").unwrap();
        let elems = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(sem.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let mut rt = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: 1,
            ..Default::default()
        };
        rt.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

        // 1) Native GraphicsStream (uses #28 RASTERIZER2 with fractional depth bias so it stays a stream).
        let r2 = D3D12_RASTERIZER_DESC2 {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_BACK,
            DepthBias: -1.5,
            LineRasterizationMode: D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW,
            ..Default::default()
        };
        let mut live_ext = StreamOut::default();
        live_ext.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        live_ext.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        live_ext.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            &D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: elems.as_ptr(),
                NumElements: 1,
            },
        );
        live_ext.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2, &r2);
        live_ext.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
        live_ext.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            &DXGI_FORMAT_D32_FLOAT,
        );
        live_ext.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        );

        let live_ext_desc = [live_ext.0.len(), live_ext.0.as_ptr() as usize];
        let snap = unsafe { pso_recipes::capture_stream_for_test(live_ext_desc.as_ptr().cast()) }
            .expect("capture native graphics stream");
        let encoded = snap.decode_recipe().unwrap().encode();
        let Recipe::Stream { subobjects } = Recipe::decode(&encoded).unwrap() else {
            panic!("expected Stream recipe");
        };
        let lookup = |k: u64| {
            if k == vs_key {
                Some(vs.as_slice())
            } else if k == ps_key {
                Some(ps.as_slice())
            } else {
                None
            }
        };
        let replayed = ReconstructedStream::build(&subobjects, &lookup).expect("reconstruct stream");

        let stream_key_for = |raw_buf: &[u8], h2_enabled: bool| -> (u64, usize) {
            let _h2 = crate::hle::d3d12x::device_x::set_stream_dynamic_depth_bias_for_test(h2_enabled);
            let (subs, ok) = known_subobjects_checked(raw_buf);
            assert!(ok);
            let base = unsafe {
                rewrite_graphics_stream_with_caps(
                    &subs,
                    std::ptr::null_mut(),
                    &vs_dxil,
                    Some(&ps_dxil),
                    None,
                    false,
                    false,
                    caps,
                )
            };
            let want_dynamic = !stream_has_dynamic_depth_bias(&subs)
                && !unsafe { stream_has_active_stream_output(&subs) }
                && crate::hle::d3d12x::device_x::stream_dynamic_depth_bias_enabled();
            let final_stream = if want_dynamic {
                stream_with_dynamic_depth_bias(&base).unwrap().0
            } else {
                base
            };
            unsafe {
                two_pass_identity::graphics_stream_key_for_stages(&final_stream.0, &[], 0, 4)
                    .expect("canonical graphics stream key")
            }
        };

        let live_h2_0 = stream_key_for(&live_ext.0, false);
        let replay_h2_0 = stream_key_for(&replayed.stream.0, false);
        assert_eq!(live_h2_0, replay_h2_0, "H2=0 stream key must match live identically");

        let live_h2_1 = stream_key_for(&live_ext.0, true);
        let replay_h2_1 = stream_key_for(&replayed.stream.0, true);
        assert_eq!(live_h2_1, replay_h2_1, "H2=1 stream key must match live identically");
        assert_ne!(
            replay_h2_0, replay_h2_1,
            "same captured un-mutated recipe must yield distinct keys under H2=0 vs H2=1"
        );

        // 2) Stream projected to StreamPipeline::Graphics (standard #10 RASTERIZER).
        let mut live_proj = StreamOut::default();
        live_proj.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, &vs);
        live_proj.shader(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, &ps);
        live_proj.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            &D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                ..Default::default()
            },
        );
        live_proj.put(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, &rt);
        live_proj.put(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            &D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        );
        let live_proj_desc = [live_proj.0.len(), live_proj.0.as_ptr() as usize];
        let snap_proj =
            unsafe { pso_recipes::capture_stream_for_test(live_proj_desc.as_ptr().cast()) }
                .expect("capture projected graphics stream");
        let Recipe::Stream { subobjects: proj_subs } =
            Recipe::decode(&snap_proj.decode_recipe().unwrap().encode()).unwrap()
        else {
            panic!("expected Stream recipe");
        };
        let replayed_proj = ReconstructedStream::build(&proj_subs, &lookup).unwrap();

        let proj_key_for = |raw_buf: &[u8], h2_enabled: bool| -> (u64, usize) {
            let _h2 = crate::hle::d3d12x::device_x::set_stream_dynamic_depth_bias_for_test(h2_enabled);
            let d = [raw_buf.len(), raw_buf.as_ptr() as usize];
            let StreamPipeline::Graphics(mut g, _) =
                (unsafe { stream_pipeline_for(std::ptr::null_mut(), d.as_ptr().cast()) })
            else {
                panic!("expected StreamPipeline::Graphics projection");
            };
            if crate::hle::d3d12x::device_x::stream_dynamic_depth_bias_enabled() {
                g.Flags = D3D12_PIPELINE_STATE_FLAGS(
                    g.Flags.0 | crate::hle::d3d12x::device_x::FLAG_DYNAMIC_DEPTH_BIAS as i32,
                );
            }
            unsafe { graphics_blob_key_for_stages(&g, &vs_dxil, Some(&ps_dxil), None, &[], 0) }
        };

        let live_p0 = proj_key_for(&live_proj.0, false);
        let replay_p0 = proj_key_for(&replayed_proj.stream.0, false);
        assert_eq!(live_p0, replay_p0, "H2=0 projected graphics key must match live");

        let live_p1 = proj_key_for(&live_proj.0, true);
        let replay_p1 = proj_key_for(&replayed_proj.stream.0, true);
        assert_eq!(live_p1, replay_p1, "H2=1 projected graphics key must match live");
        assert_ne!(replay_p0, replay_p1, "projected stream key must change between H2=0 and H2=1");
    }

    #[test]
    fn compute_recipe_flags_node_mask_and_windows_key_identity_parity() {
        let cs_dxil = [0x5Au8; 128];
        let scope = driver_cache::DriverCacheScope::WindowsD3d12 {
            adapter_driver: 0xABCD_1234,
            agility_sdk: Some(615),
        };
        let recipe = Recipe::Compute {
            cs_key: crate::gpu::shader::fnv64(&cs_dxil),
            flags: 0x01,
            node_mask: 1,
        };
        let decoded = Recipe::decode(&recipe.encode()).unwrap();
        let Recipe::Compute { flags, node_mask, .. } = decoded else {
            panic!("expected Compute recipe");
        };
        assert_eq!(canonical_node_mask(node_mask), 0);
        let live_name = driver_cache::scoped_name_for_root_node(
            &cs_dxil,
            0x01,
            false,
            &[],
            canonical_node_mask(1),
            scope,
        );
        let replay_name = driver_cache::scoped_name_for_root_node(
            &cs_dxil,
            flags,
            false,
            &[],
            canonical_node_mask(node_mask),
            scope,
        );
        assert_eq!(live_name, replay_name);
        assert_ne!(
            replay_name,
            driver_cache::scoped_name_for_root_node(&cs_dxil, 0, false, &[], 0, scope),
            "distinct Flags must not alias"
        );
        assert_ne!(
            replay_name,
            driver_cache::scoped_name_for_root_node(&cs_dxil, flags, false, &[], 2, scope),
            "distinct non-0/1 NodeMask must not alias"
        );
        let w1 = crate::gpu::recomp::pso::windows_for(1);
        let w4 = crate::gpu::recomp::pso::windows_for(4);
        assert_ne!(w1, w4);
        assert_ne!(
            driver_cache::graphics_file_hash_for_scope((0x1234, 64), scope, w1),
            driver_cache::graphics_file_hash_for_scope((0x1234, 64), scope, w4),
            "distinct mem_windows must not alias driver cache hashes"
        );
    }
}

// Run alone in a fresh process. PREPARING, capability flags and ABI roots are
// process-wide, and the WARP device must not be shared with another test.
#[cfg(all(test, feature = "t-core-host"))]
#[test]
#[ignore = "isolated D3D12 WARP device"]
fn history_graphics_scope_restores_host() {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory6};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::core::Interface;
    let factory: IDXGIFactory6 = unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.unwrap();
    let warp: IDXGIAdapter = unsafe { factory.EnumWarpAdapter() }.unwrap();
    let dev = crate::gpu::agility::create_device(&warp, D3D_FEATURE_LEVEL_11_0).unwrap();
    let methods = |d: &ID3D12Device| (d.vtable().CreateCommandQueue as *const (), d.vtable().GetAdapterLuid as *const ());
    let before = methods(&dev);
    let id = unsafe { dev.GetAdapterLuid() };
    let run = |fail: bool| -> Result<(), ()> {
        let prepared = PreparedDevice::new(dev.clone());
        assert_eq!(prepared.raw(), dev.as_raw() as usize);
        assert!(PREPARING.load(Ordering::Acquire));
        if fail { return Err(()) }
        Ok(())
    };
    assert!(!PREPARING.load(Ordering::Acquire));
    for fail in [true, false] {
        assert_eq!(run(fail).is_err(), fail);
        assert!(!PREPARING.load(Ordering::Acquire));
        assert_eq!(before, methods(&dev));
        let after = unsafe { dev.GetAdapterLuid() };
        assert_eq!((after.HighPart, after.LowPart), (id.HighPart, id.LowPart));
    }
}
