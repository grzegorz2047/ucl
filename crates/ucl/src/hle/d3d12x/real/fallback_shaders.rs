//! The shaders that stand for those UCL cannot translate: they draw and compute nothing.
use super::*;

pub(super) struct Dummy {
    pub(super) vs: Vec<u8>,
    pub(super) ps: Vec<u8>,
    pub(super) cs: Vec<u8>,
}

/// Stand-in mesh shader and pixel shader (DXIL, as mesh pipelines need): nothing drawn. The
/// counts are zero behind a test DXC cannot fold (it wants every output written, and a group ID
/// is always far below 2^31): on the PS5's RADV even one degenerate triangle hangs the GPU, and
/// the draws of a pipeline whose build failed keep the stand-in.
pub(super) fn dummy_mesh() -> Option<&'static (Vec<u8>, Vec<u8>)> {
    static D: OnceLock<Option<(Vec<u8>, Vec<u8>)>> = OnceLock::new();
    D.get_or_init(|| {
        use crate::hle::d3d12x::builtin_shaders;
        if builtin_shaders::enabled() {
            return match (builtin_shaders::dummy_ms(), builtin_shaders::dummy_ps()) {
                (Ok(m), Ok(p)) => Some((m, p)),
                (m, p) => {
                    crate::xlog_warn!("D3D12.X: built-in stand-in mesh shaders: {:?} {:?}", m.err(), p.err());
                    None
                }
            };
        }
        use crate::gpu::recomp::dxc::compile;
        let ms = "struct V { float4 p : SV_Position; };\n[outputtopology(\"triangle\")]\n[numthreads(1, 1, 1)]\nvoid main(uint3 g : SV_GroupID, out vertices V v[1], out indices uint3 t[1]) { uint n = g.x < 0x7FFFFFFFu ? 0u : 1u; SetMeshOutputCounts(n, n); v[0].p = float4(0, 0, 0, 1); t[0] = uint3(0, 0, 0); }\n";
        let ps = "float4 main() : SV_Target { return float4(1, 0, 1, 1); }\n";
        match (compile(ms, "main", "ms_6_5", &[]), compile(ps, "main", "ps_6_0", &[])) {
            (Ok(m), Ok(p)) => Some((m, p)),
            (m, p) => {
                crate::xlog_warn!("D3D12.X: stand-in mesh shaders: {:?} {:?}", m.err(), p.err());
                None
            }
        }
    })
    .as_ref()
}

pub(in crate::hle::d3d12x) fn compile(src: &str, target: &str) -> Vec<u8> {
    crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic(src, target).unwrap_or_default()
}

/// Stand-in shaders used when the PC driver rejects a console shader.
///
/// Because `dummy()` is cached once per process without a device handle (and shared with
/// device-free stream-rewrite helpers and tests), it uses pure-Rust SM 6.6 DXIL whenever
/// `UCL_BUILTIN_SHADERS` is enabled (UCL already requires SM 6.6 for all translated console
/// shaders). On legacy pre-SM-6.6 adapters, set `UCL_BUILTIN_SHADERS=0` to fall back to
/// SM 5.0 bytecode via dynamically loaded `d3dcompiler_47.dll`.
pub(super) fn dummy() -> &'static Dummy {
    static D: OnceLock<Dummy> = OnceLock::new();
    D.get_or_init(|| {
        use crate::hle::d3d12x::builtin_shaders;
        if builtin_shaders::enabled() {
            return Dummy {
                vs: builtin_shaders::dummy_vs().unwrap_or_default(),
                ps: builtin_shaders::dummy_ps().unwrap_or_default(),
                cs: builtin_shaders::dummy_cs().unwrap_or_default(),
            };
        }
        Dummy {
            vs: compile("float4 main(uint id : SV_VertexID) : SV_Position { return float4(0, 0, 0, 1); }", "vs_5_0"),
            ps: compile("float4 main() : SV_Target { return float4(1, 0, 1, 1); }", "ps_5_0"),
            cs: compile("[numthreads(1, 1, 1)] void main() {}", "cs_5_0"),
        }
    })
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn dummy_cs_bytecode() -> &'static [u8] {
    &dummy().cs
}

pub(super) fn bytecode(b: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr() as *const c_void, BytecodeLength: b.len() }
}

pub(super) fn note_fallback(what: &str, hr: HRESULT, ok: bool) {
    let n = if ok { FALLBACK_PSO.fetch_add(1, Ordering::Relaxed) } else { FAILED_PSO.fetch_add(1, Ordering::Relaxed) };
    if n < 5 || n % 1000 == 0 {
        if ok {
            crate::xlog_warn!("D3D12.X: {what} rejected by the driver ({hr:#x}) – fallback shaders used (#{})", n + 1);
        } else {
            crate::xlog_error!("D3D12.X: {what} rejected ({hr:#x}), the fallback version too (#{})", n + 1);
        }
    }
}

/// Rewrite a pipeline state stream with stand-in shaders. None if not possible.
pub(super) unsafe fn fallback_stream(desc: *const u8) -> Option<(Vec<u8>, [usize; 2])> {
    let size = *(desc as *const usize);
    let base = *(desc.add(8) as *const usize);
    if !crate::gpu::shader::readable(base, size) {
        return None;
    }
    let mut buf = std::slice::from_raw_parts(base as *const u8, size).to_vec();
    let d = dummy();
    // A console MS alone in the AS slot is the stream's mesh shader (`mesh_shader_slots`), so its
    // stand-in is a mesh pipeline too, with the dummy MS in that subobject as an MS. Left an AS
    // without a shader, the stream had a PS and neither an MS nor a VS: the driver refused it
    // (E_INVALIDARG) and every such pipeline was built in the title's call (NishantParajuli).
    let ms_in_as = stream_subobjects(&buf).is_some_and(|subs| console_ms_in_as_slot(&subs));
    let (mesh, rt_count, rt_formats) = {
        let mut mesh = ms_in_as;
        let mut rt_count = 0u32;
        let mut rt_formats = [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(0); 8];
        if let Some(subs) = stream_subobjects(&buf) {
            mesh = mesh || subs.iter().any(|s| s.0 == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32);
            if let Some((_, p)) = subs.iter().find(|(ty, p)| *ty == 15 && p.len() >= 36) {
                for k in 0..8 {
                    let f = super::super::device_x::pc_target_format(u32::from_le_bytes(p[4 * k..4 * k + 4].try_into().unwrap()));
                    rt_formats[k] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32);
                }
                rt_count = u32::from_le_bytes(p[32..36].try_into().unwrap());
            }
        }
        (mesh, rt_count, rt_formats)
    };
    let dm = if mesh { Some(dummy_mesh()?) } else { None };
    let mut off = 0usize;
    while off + 8 <= size {
        let ty = u32::from_le_bytes(buf[off..off + 4].try_into().ok()?);
        let (psize, palign) = super::super::null::subobject_payload(ty)?;
        let poff = if palign == 8 { 8 } else { 4 };
        let at = off + poff;
        if at.checked_add(psize)? > size {
            return None; // SizeInBytes ends inside the payload
        }
        let put = |buf: &mut Vec<u8>, b: &[u8]| {
            // no shader: a null pointer – an empty slice's is dangling (0x1), which the driver
            // refused (a retail game's mesh stand-ins, E_INVALIDARG)
            let ptr = if b.is_empty() { 0 } else { b.as_ptr() as u64 };
            buf[at..at + 8].copy_from_slice(&ptr.to_le_bytes());
            buf[at + 8..at + 16].copy_from_slice(&(b.len() as u64).to_le_bytes());
        };
        match ty {
            1 => put(&mut buf, &d.vs),
            2 => put(&mut buf, dm.map_or(&d.ps[..], |m| &m.1[..])),
            6 => put(&mut buf, &d.cs),
            24 if ms_in_as => {
                buf[off..off + 4].copy_from_slice(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32).to_le_bytes());
                put(&mut buf, &dm?.0)
            }
            3 | 4 | 5 | 24 => put(&mut buf, &[]),
            25 => put(&mut buf, &dm?.0),
            8 if psize >= std::mem::size_of::<D3D12_BLEND_DESC>() => {
                let mut blend: D3D12_BLEND_DESC = std::ptr::read_unaligned(buf[at..].as_ptr() as *const D3D12_BLEND_DESC);
                sanitize_integer_rt_blend(&mut blend, rt_count, &rt_formats, logic_op_supported());
                let bytes = std::slice::from_raw_parts(&blend as *const D3D12_BLEND_DESC as *const u8, std::mem::size_of::<D3D12_BLEND_DESC>());
                buf[at..at + bytes.len()].copy_from_slice(bytes);
            }
            14 if psize >= 4 => {
                let t = i32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
                // Line 146 clears HS (4), so PATCH (4) is also invalid on stand-ins and becomes TRIANGLE.
                if !(1..=3).contains(&t) {
                    buf[at..at + 4].copy_from_slice(&D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE.0.to_le_bytes());
                }
            }
            // RENDER_TARGET_FORMATS, DEPTH_STENCIL_FORMAT: the console's formats as the PC's, as
            // the real pipeline gets them (`translated_mesh_stream`) – with a console-only one
            // (a retail game's depth-only mesh pipelines: D16_UNORM_S8_UINT) the driver refuses
            // the stand-in (E_INVALIDARG) and the pipeline is built in the title's call
            15 if psize >= 32 => {
                for k in 0..8 {
                    let f = super::super::device_x::pc_target_format(u32::from_le_bytes(buf[at + 4 * k..at + 4 * k + 4].try_into().unwrap()));
                    buf[at + 4 * k..at + 4 * k + 4].copy_from_slice(&f.to_le_bytes());
                }
            }
            16 if psize >= 4 => {
                let f = super::super::device_x::pc_view_format(u32::from_le_bytes(buf[at..at + 4].try_into().unwrap()));
                buf[at..at + 4].copy_from_slice(&f.to_le_bytes());
            }
            12 | 19 => buf[at..at + 16].fill(0), // input layout, cached PSO
            7 => buf[at..at + 32].fill(0),        // stream output
            22 if psize >= 24 => buf[at..at + 24].fill(0), // view instancing (stand-in draws nothing)
            _ => {}
        }
        off += (poff + psize + 7) & !7;
    }
    Some((buf, [size, 0]))
}
