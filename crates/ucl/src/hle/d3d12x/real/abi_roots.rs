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

type SamplerKey = (usize, Vec<u32>);
type SamplerRoots = Mutex<Option<HashMap<SamplerKey, usize>>>;

/// The cache owns one COM reference per key. A temporary preparation device
/// joins its workers before release_prepared_device drains these entries.
pub(super) static ABI_RS_SAMPLERS: SamplerRoots = Mutex::new(None);
static SAMPLER_BUILDS: SamplerBuilds = SamplerBuilds::new();

// Only misses touch this list. Its length is bounded by the number of active
// creators, not the number of shaders or devices. No COM reference lives here.
struct SamplerBuilds {
    active: Mutex<Vec<(SamplerKey, std::thread::ThreadId)>>,
    changed: std::sync::Condvar,
}

struct SamplerBuild<'a> {
    builds: &'a SamplerBuilds,
    key: &'a SamplerKey,
}

impl SamplerBuilds {
    const fn new() -> Self {
        Self { active: Mutex::new(Vec::new()), changed: std::sync::Condvar::new() }
    }

    fn reserve<'a>(&'a self, key: &'a SamplerKey) -> Option<SamplerBuild<'a>> {
        let me = std::thread::current().id();
        let mut active = self.active.lock().unwrap();
        while let Some((_, owner)) = active.iter().find(|(k, _)| k == key) {
            // A reentrant request on the creating thread cannot wait on itself.
            if *owner == me {
                return None;
            }
            active = self.changed.wait(active).unwrap();
        }
        active.push((key.clone(), me));
        Some(SamplerBuild { builds: self, key })
    }
}

impl Drop for SamplerBuild<'_> {
    fn drop(&mut self) {
        {
            let mut active = self.builds.active.lock().unwrap();
            active.retain(|(k, _)| k != self.key);
        }
        self.builds.changed.notify_all();
    }
}

fn sampler_root<T>(
    roots: &SamplerRoots, builds: &SamplerBuilds, key: SamplerKey,
    create: impl FnOnce() -> Option<T>, into_raw: impl FnOnce(T) -> usize,
) -> Option<usize> {
    let lookup = || roots.lock().unwrap().as_ref()?.get(&key).copied();
    if let Some(raw) = lookup() {
        return Some(raw);
    }
    let ticket = builds.reserve(&key)?;
    // A previous creator might have finished after the first lookup.
    if let Some(raw) = lookup() {
        return Some(raw);
    }

    // Neither mutex spans root serialization, CreateRootSignature, vtable
    // adoption, error reporting or COM Release. A failed build (even unwind)
    // drops its ticket, allowing a retry. The device outlives all its builds.
    let mut created = Some({
        let _phase = super::super::pso_async::enter_root_signature();
        create()?
    });
    let raw = {
        let mut guard = roots.lock().unwrap();
        let map = guard.get_or_insert_with(HashMap::new);
        // into_raw only moves the existing reference. If a root was already
        // published, leave ours owned so it drops outside both locks.
        *map.entry(key.clone()).or_insert_with(|| into_raw(created.take().unwrap()))
    };
    drop(ticket);
    drop(created);
    Some(raw)
}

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
    sampler_root(&ABI_RS_SAMPLERS, &SAMPLER_BUILDS, key, || {
        let dev = ID3D12Device::from_raw_borrowed(&this)?;
        match crate::gpu::recomp::pso::abi_graphics_root_signature_with(dev, samplers, vs) {
            Ok(rs) => Some(rs),
            Err(e) => {
                note_translation_error(format!("UCL ABI root signature with static samplers: {e}"));
                None
            }
        }
    }, |rs| rs.into_raw() as usize).map(|p| p as *mut c_void)
}

/// `abi_rs_for` of a direct 1-pass MS + PS pipeline: `samplers` are the MS's first `ms`, then
/// the PS's, each stage's from register 0 (`pso::stage_mesh_static_samplers`).
pub(super) unsafe fn abi_rs_for_mesh_stages(
    this: *mut c_void,
    samplers: &[crate::gpu::recomp::pso::StaticSampler],
    ms: usize,
) -> Option<*mut c_void> {
    if samplers.is_empty() {
        return abi_rs_raw(this);
    }
    let ms = if ms < samplers.len() { ms } else { 0 };
    if ms == 0 {
        return abi_rs_for(this, samplers);
    }
    let mut key = (
        this as usize,
        samplers
            .iter()
            .flat_map(|(w, c)| w.iter().copied().chain([*c as u32]))
            .collect::<Vec<_>>(),
    );
    key.1.push(0x4D53_5053); // "MSPS": distinct from VS+PS split keys
    key.1.push(ms as u32);
    sampler_root(&ABI_RS_SAMPLERS, &SAMPLER_BUILDS, key, || {
        let dev = ID3D12Device::from_raw_borrowed(&this)?;
        match crate::gpu::recomp::pso::abi_mesh_graphics_root_signature_with(dev, samplers, ms) {
            Ok(rs) => Some(rs),
            Err(e) => {
                note_translation_error(format!("UCL ABI direct-mesh root signature with static samplers: {e}"));
                None
            }
        }
    }, |rs| rs.into_raw() as usize).map(|p| p as *mut c_void)
}

/// Build a canonical RDNA2 `S#` + comparison pair for deterministic static-sampler pre-priming.
/// Bit layout matches `crate::gpu::desc::sampler_d3d12`.
const fn canonical_rdna2_sampler(
    addr: u32,
    aniso_log2: u32,
    cmp_func: u32,
    mag: u32,
    min: u32,
    mip: u32,
    border: u32,
    comparison: bool,
) -> crate::gpu::recomp::pso::StaticSampler {
    let a = addr & 7;
    let w0 = a | (a << 3) | (a << 6) | ((aniso_log2 & 7) << 9) | ((cmp_func & 7) << 12);
    let w1 = 0x00FF_F000; // MinLOD = 0.0, MaxLOD = 4095/256
    let w2 = ((mag & 3) << 20) | ((min & 3) << 22) | ((mip & 3) << 26);
    let w3 = (border & 3) << 30;
    ([w0, w1, w2, w3], comparison)
}

/// Fixed deterministic table of canonical static samplers pre-primed at device init so the
/// driver assigns identical internal static-sampler slots across cold and warm-cache runs.
const CANONICAL_PREPRIME_SAMPLERS: [crate::gpu::recomp::pso::StaticSampler; 12] = [
    canonical_rdna2_sampler(2, 0, 0, 0, 0, 1, 0, false), // 0: Point Clamp
    canonical_rdna2_sampler(0, 0, 0, 0, 0, 1, 0, false), // 1: Point Wrap
    canonical_rdna2_sampler(6, 0, 0, 0, 0, 1, 0, false), // 2: Point Border Transparent Black
    canonical_rdna2_sampler(2, 0, 0, 1, 1, 2, 0, false), // 3: Linear Clamp
    canonical_rdna2_sampler(0, 0, 0, 1, 1, 2, 0, false), // 4: Linear Wrap
    canonical_rdna2_sampler(1, 0, 0, 1, 1, 2, 0, false), // 5: Linear Mirror
    canonical_rdna2_sampler(6, 0, 0, 1, 1, 2, 0, false), // 6: Linear Border Transparent Black
    canonical_rdna2_sampler(6, 0, 0, 1, 1, 2, 2, false), // 7: Linear Border Opaque White
    canonical_rdna2_sampler(2, 0, 0, 1, 1, 1, 0, false), // 8: Bilinear Point-Mip Clamp
    canonical_rdna2_sampler(2, 0, 3, 1, 1, 2, 0, true),  // 9: Comparison Linear Clamp <=
    canonical_rdna2_sampler(2, 0, 6, 1, 1, 2, 0, true),  // 10: Comparison Linear Clamp >=
    canonical_rdna2_sampler(0, 4, 0, 3, 3, 2, 0, false), // 11: Anisotropic 16x Wrap
];

/// Fixed deterministic order of canonical static samplers pre-primed on each backend device.
pub(crate) fn canonical_preprime_samplers() -> &'static [crate::gpu::recomp::pso::StaticSampler] {
    &CANONICAL_PREPRIME_SAMPLERS
}

/// Pre-prime the plain ABI root signature and every canonical static-sampler ABI root signature
/// in a fixed deterministic order on `this` before title or background PSO threads race.
/// Idempotent and non-fatal: returns the number of primed root signatures.
pub(super) unsafe fn preprime_abi_roots(this: *mut c_void) -> usize {
    if this.is_null() {
        return 0;
    }
    super::super::title_textures::own_work(|| {
        let mut primed = usize::from(abi_rs_raw(this).is_some());
        for &sampler in canonical_preprime_samplers() {
            if abi_rs_for(this, &[sampler]).is_some() {
                primed += 1;
            }
        }
        primed
    })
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

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn canonical_preprime_samplers_are_deterministic_distinct_and_valid_d3d12() {
        let a = canonical_preprime_samplers();
        let b = canonical_preprime_samplers();
        assert_eq!(a.len(), 12);
        assert_eq!(a, b, "pre-priming order must be fixed and deterministic");

        let mut raw_seen = std::collections::HashSet::new();
        let mut desc_seen = std::collections::HashSet::new();
        for (idx, sampler) in a.iter().enumerate() {
            assert!(raw_seen.insert(*sampler), "duplicate raw static sampler at index {idx}");
            let d = crate::gpu::recomp::pso::static_sampler_desc(idx as u32, sampler);
            assert_eq!(d.ShaderRegister, idx as u32);
            assert_eq!(d.RegisterSpace, 1);
            assert!((1..=16).contains(&d.MaxAnisotropy), "invalid anisotropy {} at {idx}", d.MaxAnisotropy);
            assert!(d.MinLOD <= d.MaxLOD, "MinLOD > MaxLOD at {idx}");
            assert!((1..=8).contains(&d.ComparisonFunc.0), "invalid ComparisonFunc {} at {idx}", d.ComparisonFunc.0);
            let key = (
                d.Filter.0,
                d.AddressU.0,
                d.AddressV.0,
                d.AddressW.0,
                d.MipLODBias.to_bits(),
                d.MaxAnisotropy,
                d.ComparisonFunc.0,
                d.BorderColor.0,
                d.MinLOD.to_bits(),
                d.MaxLOD.to_bits(),
            );
            assert!(desc_seen.insert(key), "duplicate D3D12 static sampler desc at index {idx}");
        }
    }

    #[test]
    fn preprime_abi_roots_ignores_null_device() {
        assert_eq!(unsafe { preprime_abi_roots(std::ptr::null_mut()) }, 0);
    }

    #[test]
    fn sampler_cache_builds_once_per_key_and_rebuilds_after_teardown() {
        let roots = SamplerRoots::new(None);
        let builds = SamplerBuilds::new();
        let calls = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(8);
        let key = (13, vec![1, 2]);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    let raw = sampler_root(&roots, &builds, key.clone(), || {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Some(91)
                    }, |x| x);
                    assert_eq!(raw, Some(91));
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(builds.active.lock().unwrap().is_empty());
        assert_eq!(roots.lock().unwrap().as_mut().unwrap().remove(&key), Some(91));
        assert_eq!(sampler_root(&roots, &builds, key, || Some(92), |x| x), Some(92));
    }

    #[test]
    fn sampler_cache_allows_unrelated_creation_while_driver_is_busy() {
        let roots = SamplerRoots::new(None);
        let builds = SamplerBuilds::new();
        let key = (11, vec![1, 2]);
        let raw = sampler_root(&roots, &builds, key.clone(), || {
            assert!(roots.try_lock().is_ok());
            assert!(builds.active.try_lock().is_ok());
            let get = |k| sampler_root(&roots, &builds, k, || Some(42), |x| x);
            assert_eq!(get((11, vec![1, 2, 0x4D53_5053, 1])), Some(42));
            assert_eq!(get((12, vec![1, 2])), Some(42));
            assert_eq!(get(key.clone()), None, "recursive creation must not wait on itself");
            Some(41)
        }, |x| x);
        assert_eq!(raw, Some(41));
        assert_eq!(roots.lock().unwrap().as_ref().unwrap().len(), 3);
    }

    #[test]
    fn sampler_cache_retries_after_error_and_unwind() {
        let roots = SamplerRoots::new(None);
        let builds = SamplerBuilds::new();
        let key = (5, vec![0]);
        assert_eq!(sampler_root(&roots, &builds, key.clone(), || None, |x| x), None);
        let bad = std::panic::catch_unwind(|| {
            sampler_root::<usize>(&roots, &builds, key.clone(), || panic!("build aborted"), |x| x)
        });
        assert!(bad.is_err());
        assert!(builds.active.lock().unwrap().is_empty());
        assert_eq!(sampler_root(&roots, &builds, key, || Some(96), |x| x), Some(96));
    }

    #[test]
    fn sampler_cache_drops_loser_without_lock_or_ticket() {
        struct Loser<'a>(&'a SamplerRoots, &'a SamplerBuilds, &'a AtomicBool);
        impl Drop for Loser<'_> {
            fn drop(&mut self) {
                assert!(self.0.try_lock().is_ok());
                assert!(self.1.active.try_lock().unwrap().is_empty());
                self.2.store(true, Ordering::Relaxed);
            }
        }
        let roots = SamplerRoots::new(None);
        let builds = SamplerBuilds::new();
        let key = (4, vec![2]);
        let dropped = AtomicBool::new(false);
        let raw = sampler_root(&roots, &builds, key.clone(), || {
            roots.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), 17);
            Some(Loser(&roots, &builds, &dropped))
        }, |_| panic!("cannot replace a published value"));
        assert_eq!(raw, Some(17));
        assert!(dropped.load(Ordering::Relaxed));
    }
}
