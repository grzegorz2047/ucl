//! Which `XG_RESOURCE_LAYOUT` the module calling `xg_x.dll` was compiled for: the older one
//! (`0xD40` bytes, planes `0x460` apart) or the newer one (`0x1740` bytes, planes `0x5C8`
//! apart). The compiler indexes the planes with a multiplication by that distance, so the
//! module's own code tells them apart before it has made any other call.

use std::ffi::c_void;
use std::sync::{Arc, Mutex, Weak};

use super::{ERA_PLANE_BYTES, XB1_PLANE_BYTES};
use crate::modules::{self, MappedModule};
use crate::pe::{Layout, Pe, SCN_MEM_EXECUTE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum XgLayout {
    Era,
    Xb1,
}

/// `depth_10_arg`: the 10-argument `XGComputeOptimalDepthStencilTileModes` was called. Only the
/// newer library has it, so it outweighs the code. An unknown caller gets the smaller layout:
/// the larger one would overrun its buffer. For the same reason only the Xbox 360 emulator is
/// judged by its code: a title has far more of it and may multiply by the same number elsewhere.
pub(super) fn layout_for_caller(depth_10_arg: bool) -> XgLayout {
    if depth_10_arg {
        return XgLayout::Xb1;
    }
    if !crate::hle::kernelx::era32::active() {
        return XgLayout::Era;
    }
    caller_module().and_then(|m| module_layout(&m)).unwrap_or(XgLayout::Era)
}

/// Whether `code` multiplies by the older and by the newer plane distance.
pub(super) fn distances(code: &[u8]) -> (bool, bool) {
    // `imul r64, r64, imm32`: REX.W, 69, a register-only ModRM byte, the number.
    let multiplies_by = |bytes: usize| {
        let imm = (bytes as u32).to_le_bytes();
        code.windows(7).any(|w| (0x48..=0x4F).contains(&w[0]) && w[1] == 0x69 && w[2] >= 0xC0 && w[3..] == imm)
    };
    (multiplies_by(ERA_PLANE_BYTES), multiplies_by(XB1_PLANE_BYTES))
}

/// Neither or both distances prove nothing.
fn decide(old: bool, new: bool) -> Option<XgLayout> {
    match (old, new) {
        (true, false) => Some(XgLayout::Era),
        (false, true) => Some(XgLayout::Xb1),
        _ => None,
    }
}

/// The layout that the executable sections of the image mapped at `base` show.
pub(super) fn layout_in_image(base: usize, size: usize) -> Option<XgLayout> {
    let header = read(base, size.min(0x1000))?;
    let (mut old, mut new) = (false, false);
    for s in Pe::parse(&header, Layout::Mapped).ok()?.sections {
        if s.characteristics & SCN_MEM_EXECUTE != 0 {
            let len = (s.mapped_size() as usize).min(size.saturating_sub(s.va as usize));
            let (o, n) = distances(&read(base + s.va as usize, len)?);
            (old, new) = (old || o, new || n);
        }
    }
    decide(old, new)
}

fn read(at: usize, len: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let mut out = vec![0u8; len];
    let mut n = 0;
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const c_void, out.as_mut_ptr().cast(), len, &mut n) };
    (ok != 0 && n == len).then_some(out)
}

fn module_layout(m: &Arc<MappedModule>) -> Option<XgLayout> {
    static KNOWN: Mutex<Vec<(Weak<MappedModule>, Option<XgLayout>)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, layout)) = known.iter().find(|(k, _)| k.as_ptr() == Arc::as_ptr(m)) {
        return *layout;
    }
    let layout = layout_in_image(m.base, m.size);
    crate::xlog_info!("xg: resource layout of '{}' by its code: {:?}", m.name, layout);
    // The weak reference keeps the address from being used by another module.
    known.push((Arc::downgrade(m), layout));
    layout
}

/// The innermost title module on the call stack.
fn caller_module() -> Option<Arc<MappedModule>> {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let mut frames = [std::ptr::null_mut::<c_void>(); 16];
    let n = unsafe { RtlCaptureStackBackTrace(0, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) };
    // A return address may lie just past the end of the module.
    frames[..n as usize].iter().find_map(|&f| modules::find_mapped_by_addr((f as usize).saturating_sub(1)))
}
