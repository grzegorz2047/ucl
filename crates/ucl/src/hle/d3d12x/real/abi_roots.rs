//! The root signatures of translated shaders (UCL's shader ABI), by device and static samplers.
use super::*;

/// UCL shader ABI root signature on the primary backend device (raw, kept for the process lifetime)
pub(super) static ABI_RS: AtomicUsize = AtomicUsize::new(0);
pub(super) static ABI_RS_DEV: AtomicUsize = AtomicUsize::new(0);
pub(super) static ABI_RS_BY_DEV: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// UCL's shader ABI root signature, once a translated pipeline created it.
pub fn abi_rs_cached() -> Option<*mut c_void> {
    let dev = device_raw() as usize;
    let primary = ABI_RS.load(Ordering::Acquire);
    if primary != 0 && (dev == 0 || ABI_RS_DEV.load(Ordering::Acquire) == dev) {
        return Some(primary as *mut c_void);
    }
    ABI_RS_BY_DEV.lock().unwrap().as_ref()?.get(&dev).map(|&p| p as *mut c_void)
}

/// Root signature of the pipelines built from translated console shaders (bind it, then the
/// UCL ABI root UAVs io / res / mem, to draw with them).
pub fn abi_root_signature() -> Option<ID3D12RootSignature> {
    let raw = abi_rs_cached()?;
    unsafe { ID3D12RootSignature::from_raw_borrowed(&raw).cloned() }
}

/// ABI root signatures with static samplers, by device and sampler set (owned here, never released).
pub(super) static ABI_RS_SAMPLERS: Mutex<Option<HashMap<(usize, Vec<u32>), usize>>> = Mutex::new(None);

/// The UCL ABI root signature with a pipeline's static samplers (the plain one without).
pub(super) unsafe fn abi_rs_for(this: *mut c_void, samplers: &[crate::gpu::recomp::pso::StaticSampler]) -> Option<*mut c_void> {
    abi_rs_for_stages(this, samplers, 0)
}

/// `abi_rs_for` of a VS + PS pipeline: `samplers` are the VS's first `vs`, then the PS's, each
/// stage's from register 0 (`pso::stage_static_samplers`).
pub(super) unsafe fn abi_rs_for_stages(this: *mut c_void, samplers: &[crate::gpu::recomp::pso::StaticSampler], vs: usize) -> Option<*mut c_void> {
    if samplers.is_empty() {
        return abi_rs_raw(this);
    }
    let vs = if vs < samplers.len() { vs } else { 0 };
    // (a split set has one word more than five per sampler: its VS count)
    let mut key = (this as usize, samplers.iter().flat_map(|(w, c)| w.iter().copied().chain([*c as u32])).collect::<Vec<_>>());
    if vs > 0 {
        key.1.push(vs as u32);
    }
    let mut g = ABI_RS_SAMPLERS.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(&rs) = map.get(&key) {
        return Some(rs as *mut c_void);
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    match crate::gpu::recomp::pso::abi_graphics_root_signature_with(dev, samplers, vs) {
        Ok(rs) => {
            let raw = rs.into_raw();
            map.insert(key, raw as usize);
            Some(raw)
        }
        Err(e) => {
            note_translation_error(format!("UCL ABI root signature with static samplers: {e}"));
            None
        }
    }
}

/// UCL ABI root signature, created once per backend device.
unsafe fn abi_rs_raw(this: *mut c_void) -> Option<*mut c_void> {
    let dev_raw = this as usize;
    let cur = ABI_RS.load(Ordering::Acquire);
    if cur != 0 && ABI_RS_DEV.load(Ordering::Acquire) == dev_raw {
        return Some(cur as *mut c_void);
    }
    let mut roots = ABI_RS_BY_DEV.lock().unwrap();
    if let Some(&cached) = roots.as_ref().and_then(|m| m.get(&dev_raw)) {
        return Some(cached as *mut c_void);
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    match crate::gpu::recomp::pso::abi_root_signature(dev, true) {
        Ok(rs) => {
            let raw = rs.into_raw();
            if ABI_RS.load(Ordering::Acquire) == 0 {
                ABI_RS_DEV.store(dev_raw, Ordering::Release);
                ABI_RS.store(raw as usize, Ordering::Release);
            } else {
                roots.get_or_insert_with(HashMap::new).insert(dev_raw, raw as usize);
            }
            Some(raw)
        }
        Err(e) => {
            note_translation_error(format!("UCL ABI root signature: {e}"));
            None
        }
    }
}
