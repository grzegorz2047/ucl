//! A DXIL module as LLVM IR text (or bitcode) to a signed container, through the PC DXC's
//! libraries: `dxcompiler.dll`'s assembler builds the container from the module's `dx.*`
//! metadata, `dxil.dll`'s validator checks and signs it. Neither DXC's HLSL front end nor its
//! optimiser runs: a retail compute program's module (8.6 MB of IR, 1 MB of DXIL) takes 0.75 s,
//! where its HLSL takes 25 s through `dxc::compile`.
//!
//! What a module needs on top of what the validator checks (RX 7800 XT, Windows driver):
//! an `!llvm.ident`. Without one the container validates and signs, but
//! `CreateComputePipelineState` faults inside the AMD driver.

use std::ffi::c_void;

use windows::core::{Interface, GUID, HRESULT};
use windows::Win32::Graphics::Direct3D::Dxc::{
    DxcValidatorFlags_InPlaceEdit, IDxcAssembler, IDxcOperationResult, IDxcUtils, IDxcValidator, CLSID_DxcAssembler, CLSID_DxcUtils, CLSID_DxcValidator, DXC_CP_UTF8,
};

type CreateInstance = unsafe extern "system" fn(*const GUID, *const GUID, *mut *mut c_void) -> HRESULT;

unsafe fn blob_bytes<'a>(ptr: *const c_void, len: usize) -> Result<&'a [u8], &'static str> {
    if len == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err("null DXC blob buffer")
    } else {
        Ok(std::slice::from_raw_parts(ptr.cast::<u8>(), len))
    }
}

fn blob_len(len: usize) -> Result<u32, String> {
    u32::try_from(len).map_err(|_| "assemble: IR larger than 4 GiB".to_string())
}

fn errors(r: &IDxcOperationResult, status: HRESULT) -> String {
    let fallback = || format!("{status:?}");
    let Ok(b) = (unsafe { r.GetErrorBuffer() }) else {
        return fallback();
    };
    match unsafe { blob_bytes(b.GetBufferPointer(), b.GetBufferSize()) } {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(bytes);
            let trimmed = text.trim_end_matches('\0').trim();
            if trimmed.is_empty() { fallback() } else { trimmed.to_string() }
        }
        Err(e) => format!("{e} ({status:?})"),
    }
}

unsafe fn make<T: Interface>(create: CreateInstance, clsid: &GUID) -> Result<T, String> {
    let mut p = std::ptr::null_mut();
    create(clsid, &T::IID, &mut p).ok().map_err(|e| format!("DxcCreateInstance: {e}"))?;
    if p.is_null() {
        return Err("DxcCreateInstance: returned null interface".into());
    }
    Ok(T::from_raw(p))
}

/// The module `ir` as a validated, signed DXIL container; the assembler's or the validator's
/// messages as the error.
pub fn assemble(ir: &str) -> Result<Vec<u8>, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    let create = super::super::dxc::create_instance().ok_or("dxcompiler.dll not found")?;
    unsafe {
        let create = std::mem::transmute::<usize, CreateInstance>(create);
        // (`dxc` loaded dxil.dll by its full path, before dxcompiler.dll)
        let signer = GetModuleHandleW(crate::util::wide("dxil.dll").as_ptr());
        let sign = (!signer.is_null()).then(|| GetProcAddress(signer, b"DxcCreateInstance\0".as_ptr())).flatten().ok_or("assemble: no dxil.dll to sign with")?;
        let utils: IDxcUtils = make(create, &CLSID_DxcUtils)?;
        let blob = utils.CreateBlob(ir.as_ptr() as *const c_void, blob_len(ir.len())?, DXC_CP_UTF8).map_err(|e| format!("assemble: {e}"))?;
        let asm: IDxcAssembler = make(create, &CLSID_DxcAssembler)?;
        let r = asm.AssembleToContainer(&blob).map_err(|e| format!("assemble: {e}"))?;
        let status = r.GetStatus().map_err(|e| format!("assemble: {e}"))?;
        if status.is_err() {
            return Err(format!("assemble: {}", errors(&r, status)));
        }
        let container = r.GetResult().map_err(|e| format!("assemble: {e}"))?;
        let v: IDxcValidator = make(std::mem::transmute::<usize, CreateInstance>(sign as usize), &CLSID_DxcValidator)?;
        let r = v.Validate(&container, DxcValidatorFlags_InPlaceEdit).map_err(|e| format!("validate: {e}"))?;
        let status = r.GetStatus().map_err(|e| format!("validate: {e}"))?;
        if status.is_err() {
            return Err(format!("validate: {}", errors(&r, status)));
        }
        let bytes = blob_bytes(container.GetBufferPointer(), container.GetBufferSize()).map_err(|e| format!("assemble: {e}"))?;
        if bytes.is_empty() {
            return Err("assemble: empty DXIL container".into());
        }
        Ok(bytes.to_vec())
    }
}

#[cfg(test)]
mod tests;
