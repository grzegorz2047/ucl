//! What the console accepts in a pipeline's description and the PC does not: rect lists, blending on integer targets, formats.
use super::*;

/// The console's pipeline topology type of rect lists (draws of topology 17, `list_x::RECT_LIST`).
pub(super) const RECT_LIST_TYPE: i32 = 19;

/// `create(copy)`, and once more without the generated rect list GS (`rect_gs`) when the driver
/// refuses the pipeline with E_INVALIDARG: each rect is then drawn as the triangle of its three vertices,
/// as without the GS, rather than not at all (the untranslated fallback's dummy shaders).
pub(super) fn rejected_rect_list_gs(hr: HRESULT, rect_gs: bool) -> bool {
    rect_gs && hr == E_INVALIDARG
}

pub(super) fn retry_without_rect_gs(copy: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC, rect_gs: bool, mut create: impl FnMut(&D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> HRESULT) -> HRESULT {
    let hr = create(copy);
    if !rejected_rect_list_gs(hr, rect_gs) {
        return hr;
    }
    note_translation_error(format!("the driver rejected the PSO with the rect list GS ({hr:#x}): rect list drawn as triangles"));
    copy.GS = D3D12_SHADER_BYTECODE::default();
    create(copy)
}

/// What an untranslated pipeline from a stream is made from: a rect list's (type 19, which
/// `stream_pipeline` keeps for `translated_graphics_pso`) with the PC's topology type, as the
/// stream path made it before; None: `desc` as it is.
pub(super) unsafe fn untranslated_stream_desc(desc: *const c_void, stream: bool) -> Option<D3D12_GRAPHICS_PIPELINE_STATE_DESC> {
    if !stream || !crate::gpu::shader::readable(desc as usize, std::mem::size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>()) {
        return None;
    }
    let mut g = std::ptr::read(desc as *const D3D12_GRAPHICS_PIPELINE_STATE_DESC);
    if g.PrimitiveTopologyType.0 != RECT_LIST_TYPE {
        return None;
    }
    pc_topology_type(&mut g);
    Some(g)
}

/// The GS that completes a rect list's rects behind the console VS `vs` and the PS `ps`; refused
/// for a PS that is not a console one (its inputs' modes are not known).
pub(super) fn rect_list_gs(vs: &[u8], ps: Option<&[u8]>) -> Result<Vec<u8>, String> {
    use crate::gpu::recomp::pso;
    if ps.is_some_and(|p| !pso::is_console(p)) {
        return Err("a PC pixel shader".into());
    }
    pso::rect_list_gs(vs)
}

/// Whether `f` is an integer (`*_UINT` / `*_SINT`) DXGI render target format on which PC D3D12
/// forbids `BlendEnable = TRUE` (console hardware silently ignores blending on integer RTs).
pub(super) fn is_integer_dxgi_format(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// Clear `BlendEnable` and `LogicOpEnable` for every active integer (`*_UINT`/`*_SINT`) render
/// target slot so PC D3D12 accepts console PSOs that leave blending enabled on integer RTs.
/// When `IndependentBlendEnable` is false and a mix of integer and non-integer RTs has blending
/// enabled on slot 0, promote to `IndependentBlendEnable = TRUE` so non-integer slots keep
/// blending while integer slots have it cleared (clearing `LogicOpEnable` on all slots as D3D12
/// requires when independent blend is enabled). With `IndependentBlendEnable` false, slot 0's
/// logic op is kept only when every bound target is `*_UINT` and `logic_op_supported` (the
/// device's `OutputMergerLogicOp`), the only case PC D3D12 accepts; its `BlendEnable` is cleared.
pub(super) fn sanitize_integer_rt_blend(
    blend: &mut D3D12_BLEND_DESC,
    num_render_targets: u32,
    rt_formats: &[windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 8],
    logic_op_supported: bool,
) {
    let n = (num_render_targets as usize).min(8);
    if n == 0 {
        return;
    }
    if blend.IndependentBlendEnable.as_bool() {
        for i in 0..n {
            if is_integer_dxgi_format(rt_formats[i]) {
                blend.RenderTarget[i].BlendEnable = false.into();
                blend.RenderTarget[i].LogicOpEnable = false.into();
            }
        }
        return;
    }
    let all_uint = (0..n).all(|i| is_uint_dxgi_format(rt_formats[i]));
    if blend.RenderTarget[0].LogicOpEnable.as_bool() && !(all_uint && logic_op_supported) {
        blend.RenderTarget[0].LogicOpEnable = false.into();
        if all_uint {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                crate::xlog_warn!("D3D12.X: the device has no OutputMergerLogicOp; logic ops on UINT render targets are dropped");
            });
        }
    }
    let any_int = (0..n).any(|i| is_integer_dxgi_format(rt_formats[i]));
    if !any_int || !blend.RenderTarget[0].BlendEnable.as_bool() {
        return;
    }
    let any_non_int = (0..n).any(|i| !is_integer_dxgi_format(rt_formats[i]));
    if any_non_int {
        let mut base = blend.RenderTarget[0];
        base.LogicOpEnable = false.into();
        blend.IndependentBlendEnable = true.into();
        for i in 0..8 {
            blend.RenderTarget[i] = base;
        }
        for i in 0..n {
            if is_integer_dxgi_format(rt_formats[i]) {
                blend.RenderTarget[i].BlendEnable = false.into();
                blend.RenderTarget[i].LogicOpEnable = false.into();
            }
        }
    } else {
        blend.RenderTarget[0].BlendEnable = false.into();
    }
}

/// Cached `D3D12_FEATURE_DATA_D3D12_OPTIONS.OutputMergerLogicOp` of the device: -1 = not yet
/// probed, 0 = unsupported, 1 = supported.
static LOGIC_OP: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Cached result of `probe_native_16bit_ops` logging: -1 = not yet logged, 0/1 = last value.
static NATIVE_16BIT_LOGGED: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Query `D3D12_FEATURE_D3D12_OPTIONS4` for native 16-bit shader op support and cache it.
pub(super) fn probe_native_16bit_ops(dev: &ID3D12Device) {
    let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &mut o4 as *mut _ as *mut c_void, std::mem::size_of_val(&o4) as u32) }.is_ok()
        && o4.Native16BitShaderOpsSupported.as_bool();
    crate::gpu::recomp::emit::set_native_16bit_ops_supported(ok);
    let val = if ok { 1 } else { 0 };
    if NATIVE_16BIT_LOGGED.swap(val, Ordering::AcqRel) != val {
        crate::xlog_info!(
            "D3D12.X: native 16-bit shader ops (OPTIONS4): {}",
            if ok { "supported" } else { "unsupported" }
        );
    }
}

/// Query `D3D12_FEATURE_D3D12_OPTIONS` for output-merger logic op support and cache it.
pub(super) fn probe_logic_op(dev: &ID3D12Device) {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let ok = unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32) }.is_ok()
        && o.OutputMergerLogicOp.as_bool();
    LOGIC_OP.store(ok as i8, Ordering::Release);
}

/// Whether the device supports logic ops; false until the device is probed (logic ops cleared).
pub(super) fn logic_op_supported() -> bool {
    LOGIC_OP.load(Ordering::Acquire) == 1
}

/// Whether `f` is one of `is_integer_dxgi_format`'s `*_UINT` formats, the only render target
/// formats on which PC D3D12 accepts `LogicOpEnable = TRUE`.
fn is_uint_dxgi_format(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::*;
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R8_UINT
    )
}

/// A topology type the PC has: the console's for rect lists (19, with draws of topology 17 –
/// `list_x::RECT_LIST`) is TRIANGLE, as those draws become triangle lists (the rects' fourth
/// corners come from `pso::rect_list_gs`, added by `translated_graphics_pso`); UNDEFINED (a stream
/// without one) is TRIANGLE, or PATCH with a hull shader – the PC refuses both with a VS.
pub(super) fn pc_topology_type(g: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC) {
    // (and the console's D16S8 depth format the PC's: `device_x::pc_view_format`)
    g.DSVFormat = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_view_format(g.DSVFormat.0 as u32) as i32);
    for f in g.RTVFormats.iter_mut() {
        *f = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_target_format(f.0 as u32) as i32);
    }
    sanitize_integer_rt_blend(&mut g.BlendState, g.NumRenderTargets, &g.RTVFormats, logic_op_supported());
    if !(1..=4).contains(&g.PrimitiveTopologyType.0) {
        g.PrimitiveTopologyType = if g.HS.pShaderBytecode.is_null() { D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE } else { D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH };
    }
}
