//! Shared shader-visible PC sampler descriptor heap and zero-sampler configuration.

use super::*;

// ---------------------------------------------------------------------------------------
// Shared shader-visible PC sampler heap (`GLOBAL_SAMPLER`, up to D3D12's 2048 limit):
// allows 16-byte S# descriptors copied via raw CPU `memcpy` between CPU-only and
// shader-visible sampler heaps to keep valid PC sampler indices without CopyDescriptors*.
// ---------------------------------------------------------------------------------------

/// D3D12 maximum shader-visible sampler heap size.
pub(super) const GLOBAL_SAMPLER_MAX: u32 = 2048;
/// Half of `GLOBAL_SAMPLER_MAX`: standard samplers live at `0..1024`, and their mirrored
/// comparison-filter equivalents (`image_sample_c*` / `image_gather4_c*`) live at `index + 1024`.
pub const GLOBAL_SAMPLER_HALF: u32 = GLOBAL_SAMPLER_MAX / 2;
/// Sampler slots allocated per page from `GLOBAL_SAMPLER` (small page size minimizes waste across
/// many small sampler heaps while staying within D3D12's 2048-sampler hardware limit).
pub(super) const SAMPLER_PAGE_SLOTS: u32 = 8;

/// Convert a D3D12 sampler description into its mirrored comparison-filter counterpart:
/// forces `D3D12_FILTER` reduction bits `[8:7]` to `D3D12_FILTER_REDUCTION_TYPE_COMPARISON` (`1 << 7`),
/// preserves filter mode, address modes, LOD settings, max anisotropy, and border color, and ensures
/// `ComparisonFunc` is valid (`1..=8`, defaulting to `D3D12_COMPARISON_FUNC_NEVER`).
pub(crate) fn comparison_sampler_desc(d: &D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    const REDUCTION_MASK: i32 = (D3D12_FILTER_REDUCTION_TYPE_MASK as i32) << D3D12_FILTER_REDUCTION_TYPE_SHIFT;
    const REDUCTION_CMP: i32 = D3D12_FILTER_REDUCTION_TYPE_COMPARISON.0 << D3D12_FILTER_REDUCTION_TYPE_SHIFT;
    let filter = (d.Filter.0 & !REDUCTION_MASK) | REDUCTION_CMP;
    let cmp_func = if (1..=8).contains(&d.ComparisonFunc.0) {
        d.ComparisonFunc
    } else {
        D3D12_COMPARISON_FUNC_NEVER
    };
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(filter),
        ComparisonFunc: cmp_func,
        ..*d
    }
}

/// Fallback index for a sampler slot when no `GLOBAL_SAMPLER` page is mapped:
/// hosted heaps (`hosted == true`, downgraded to CPU-only) use reserved slot `0` (immutable zero
/// sampler) so exhaustion never aliases another heap's sampler at `k`; unhosted heaps keep `k`.
pub(super) fn sampler_unmapped_index(hosted: bool, k: u32) -> u32 {
    if hosted { 0 } else { k }
}

/// Expected PC sampler index for slot `k` of a sampler heap with shared-page table `pages`.
pub(super) fn sampler_own_index(pages: &[u32], k: u32) -> u32 {
    match pages.get((k / SAMPLER_PAGE_SLOTS) as usize) {
        Some(&f) if f != UNMAPPED => f + (k % SAMPLER_PAGE_SLOTS),
        _ => sampler_unmapped_index(!pages.is_empty(), k),
    }
}

pub(super) struct GlobalSampler {
    pub(super) dev: ID3D12Device,
    pub(super) heap: ID3D12DescriptorHeap,
    pub(super) cpu: u64,
    pub(super) inc: u32,
    pub(super) cap: u32,
    pub(super) next: u32,
    pub(super) free: Vec<(u32, u32)>,
    pub(super) retired: VecDeque<RetiredRange<ID3D12Fence>>,
    pub(super) leases: PublishLeases,
}

/// Key by descriptor contents. A source slot can be reused while a previously recorded
/// draw still references the packed table. Preserve exact float bits, including NaNs.
fn sampler_key(d: &D3D12_SAMPLER_DESC) -> [u32; 13] {
    let [r, g, b, a] = d.BorderColor.map(f32::to_bits);
    [
        d.Filter.0 as u32, d.AddressU.0 as u32, d.AddressV.0 as u32, d.AddressW.0 as u32,
        d.MipLODBias.to_bits(), d.MaxAnisotropy, d.ComparisonFunc.0 as u32, r, g, b, a,
        d.MinLOD.to_bits(), d.MaxLOD.to_bits(),
    ]
}

struct PackedSamplerTable {
    first: u32,
    ready: std::sync::OnceLock<()>,
}

/// Packed tables own immutable ranges of the standard half for the lifetime of the heap.
/// The comparison half, including the mirror of slot zero, is never scratch space.
struct PackedSamplerCache {
    descs: Box<[D3D12_SAMPLER_DESC]>,
    packed_tables: std::collections::HashMap<Vec<[u32; 13]>, std::sync::Arc<PackedSamplerTable>>,
}

impl PackedSamplerCache {
    fn new() -> Self {
        Self {
            descs: vec![zero_sampler(); GLOBAL_SAMPLER_HALF as usize].into_boxed_slice(),
            packed_tables: std::collections::HashMap::new(),
        }
    }

    fn table(
        &mut self,
        descs: &[D3D12_SAMPLER_DESC],
        free: &mut Vec<(u32, u32)>,
        next: &mut u32,
        cap: u32,
    ) -> Option<std::sync::Arc<PackedSamplerTable>> {
        let mut words = [[0u32; 13]; PC_TABLE_MAX as usize];
        let key = words.get_mut(..descs.len())?;
        for (k, d) in key.iter_mut().zip(descs) {
            *k = sampler_key(d);
        }
        if let Some(table) = self.packed_tables.get(&*key) {
            return Some(table.clone());
        }
        let first = take_range(free, next, cap, descs.len() as u32)?;
        let table = std::sync::Arc::new(PackedSamplerTable { first, ready: std::sync::OnceLock::new() });
        self.packed_tables.insert(key.to_vec(), table.clone());
        Some(table)
    }
}

static PACKED_SAMPLER_CACHE: Mutex<Option<PackedSamplerCache>> = Mutex::new(None);

unsafe impl Send for GlobalSampler {}

pub(super) static GLOBAL_SAMPLER: Mutex<Option<GlobalSampler>> = Mutex::new(None);
static GLOBAL_SAMPLER_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn sampler_page_descriptors(n: u32, p: u32) -> u32 {
    n.saturating_sub(p * SAMPLER_PAGE_SLOTS).clamp(1, SAMPLER_PAGE_SLOTS)
}

/// Shared shader-visible PC sampler heap (2048 descriptors), created lazily on first sampler heap.
pub unsafe fn shared_sampler_heap(dev: &ID3D12Device) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if std::env::var("UCL_SHARED_SAMPLER_HEAP").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    let mut g = GLOBAL_SAMPLER.lock().unwrap();
    if g.is_none() {
        if GLOBAL_SAMPLER_FAILED.load(Relaxed) {
            return false;
        }
        let d = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: GLOBAL_SAMPLER_MAX,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let heap: ID3D12DescriptorHeap = match dev.CreateDescriptorHeap(&d) {
            Ok(h) => h,
            Err(e) => {
                GLOBAL_SAMPLER_FAILED.store(true, Relaxed);
                crate::xlog_warn!("console descriptor heaps: no shared shader-visible sampler heap ({e}) – each keeps its own");
                return false;
            }
        };
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
        let inc = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        let zero = zero_sampler();
        let zero_cmp = comparison_sampler_desc(&zero);
        for k in 0..GLOBAL_SAMPLER_HALF as u64 {
            dev.CreateSampler(&zero, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc as u64) as usize });
        }
        for k in GLOBAL_SAMPLER_HALF as u64..GLOBAL_SAMPLER_MAX as u64 {
            dev.CreateSampler(&zero_cmp, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: (cpu + k * inc as u64) as usize });
        }
        crate::xlog_info!("console descriptor heaps: one shader-visible PC sampler heap of {GLOBAL_SAMPLER_MAX} descriptors ({GLOBAL_SAMPLER_HALF} standard + {GLOBAL_SAMPLER_HALF} mirrored comparison) for all sampler heaps");
        let pack_tables = crate::hle::xg::is_xbox_one_mode();
        *g = Some(GlobalSampler {
            dev: dev.clone(),
            heap,
            cpu,
            inc,
            cap: GLOBAL_SAMPLER_HALF,
            // An exhausted PC root table needs a whole contiguous zero range. A single
            // zero followed by another heap's live samplers is unsafe for dynamic indexing.
            next: if pack_tables { PC_TABLE_MAX } else { 1 },
            free: Vec::new(),
            retired: VecDeque::new(),
            leases: PublishLeases::default(),
        });
        *PACKED_SAMPLER_CACHE.lock().unwrap() = pack_tables.then(PackedSamplerCache::new);
    }
    true
}

pub(super) fn reserve_global_sampler(count: u32) -> Option<u32> {
    let (r, retired_marks) = {
        let mut g = GLOBAL_SAMPLER.lock().unwrap();
        let Some(s) = g.as_mut() else { return None };
        let (ready, retired_marks) = pop_ready_ranges_extracting(&mut s.retired, None, |f| unsafe {
            super::super::real::fence_completed(f)
        });
        for (first, n) in ready {
            s.leases.release_range(&mut s.free, first, n);
        }
        let (cap, mut next) = (s.cap, s.next);
        let r = take_range(&mut s.free, &mut next, cap, count);
        s.next = next;
        if r.is_none() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                crate::xlog_warn!("console descriptor heaps: the shared sampler heap ({cap}) is full – overflowed sampler slots map to reserved slot 0");
            }
        }
        (r, retired_marks)
    };
    drop(retired_marks);
    r
}

pub(super) fn sampler_page_of(h: &mut Heap, k: u32) -> Option<(u32, u32)> {
    let p = (k / SAMPLER_PAGE_SLOTS) as usize;
    let mut first = *h.pages.get(p)?;
    if first == UNMAPPED {
        first = reserve_global_sampler(sampler_page_descriptors(h.n, p as u32))?;
        h.pages[p] = first;
    }
    Some((first, p as u32 * SAMPLER_PAGE_SLOTS))
}

pub(super) fn release_global_sampler(first: u32, count: u32) {
    if count == 0 {
        return;
    }
    let dev = GLOBAL_SAMPLER.lock().unwrap().as_ref().map(|s| s.dev.clone());
    let Some(dev) = dev else { return };
    let marks = unsafe { signal_live_queues_for(&dev) };
    let (retired_marks, deferred_marks) = {
        let mut g = GLOBAL_SAMPLER.lock().unwrap();
        if let Some(s) = g.as_mut() {
            if marks.as_ref().is_some_and(Vec::is_empty) {
                s.leases.release_range(&mut s.free, first, count);
            } else {
                s.retired.push_back(RetiredRange { first, count, marks });
            }
            let (ready, retired_marks) = pop_ready_ranges_extracting(&mut s.retired, None, |f| unsafe {
                super::super::real::fence_completed(f)
            });
            for (f, n) in ready {
                s.leases.release_range(&mut s.free, f, n);
            }
            (retired_marks, None)
        } else {
            (Vec::new(), marks)
        }
    };
    drop(deferred_marks);
    drop(retired_marks);
    drop(dev);
}

/// The shared shader-visible PC sampler heap lists bind (None: no shared sampler heap).
pub fn global_sampler_heap() -> Option<ID3D12DescriptorHeap> {
    GLOBAL_SAMPLER.lock().unwrap().as_ref().map(|s| s.heap.clone())
}

/// Record the D3D12 sampler description written to `GLOBAL_SAMPLER[index]` so native PC DXIL
/// packed sampler tables can materialize descriptors legally via `CreateSampler`.
pub fn note_sampler_desc(index: u32, desc: D3D12_SAMPLER_DESC) {
    let mut guard = PACKED_SAMPLER_CACHE.lock().unwrap();
    if let Some(slot) = guard.as_mut().and_then(|cache| cache.descs.get_mut(index as usize)) {
        *slot = desc;
    }
}

/// CPU staging copies rename the sampler index before it reaches a visible table.
pub(super) fn copy_sampler_desc(src: u32, dst: u32) {
    let mut guard = PACKED_SAMPLER_CACHE.lock().unwrap();
    let Some(cache) = guard.as_mut() else { return };
    if let Some(desc) = cache.descs.get(src as usize).copied() {
        if let Some(slot) = cache.descs.get_mut(dst as usize) {
            *slot = desc;
        }
    }
}

/// Reserve from the same allocator as ordinary pages. An exhausted heap uses the reserved
/// zero table rather than recycling an address still referenced by a command list.
pub(super) unsafe fn resolve_packed_sampler_table(idxs: &[u32]) -> Option<u64> {
    if idxs.is_empty() || idxs.len() > PC_TABLE_MAX as usize {
        return None;
    }
    let mut descs = [D3D12_SAMPLER_DESC::default(); PC_TABLE_MAX as usize];
    let descs = &mut descs[..idxs.len()];
    let (dev, g_cpu, g_gpu, g_inc, table) = {
        let mut global = GLOBAL_SAMPLER.lock().unwrap();
        let s = global.as_mut()?;
        let gpu = s.heap.GetGPUDescriptorHandleForHeapStart().ptr;
        let mut guard = PACKED_SAMPLER_CACHE.lock().unwrap();
        let cache = guard.as_mut()?;
        for (desc, &idx) in descs.iter_mut().zip(idxs) {
            *desc = *cache.descs.get(idx as usize)?;
        }
        let Some(table) = cache.table(descs, &mut s.free, &mut s.next, s.cap) else {
            return Some(gpu);
        };
        (s.dev.clone(), s.cpu, gpu, s.inc, table)
    };
    // Another recording thread can find this entry before the descriptors have been written.
    // Publish once, outside both heap locks, before returning its GPU handle to either caller.
    table.ready.get_or_init(|| {
        let raw_dev = dev.as_raw();
        let adopted = super::super::real::is_adopted(raw_dev);
        for (j, desc) in descs.iter().enumerate() {
            let dst = g_cpu + (table.first + j as u32) as u64 * g_inc as u64;
            if adopted {
                let f: unsafe extern "system" fn(*mut std::ffi::c_void, *const D3D12_SAMPLER_DESC, u64) =
                    std::mem::transmute(super::super::real::orig_fn(raw_dev, 22));
                f(raw_dev, desc, dst);
            } else {
                dev.CreateSampler(desc, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: dst as usize });
            }
        }
    });
    Some(g_gpu + table.first as u64 * g_inc as u64)
}

/// Whether `obj` (a title's sampler heap) has its descriptors in the shared sampler heap.
pub fn in_global_sampler(obj: usize) -> bool {
    HEAPS.read().unwrap().iter().any(|h| h.obj == obj && h.sampler && !h.pages.is_empty())
}

/// The zero sampler: what an S# of zeros is on the console (point filtering, wrap, mip 0 only),
/// and what a shader gets whose S# UCL takes for a heap entry it is not (entry 0).
/// `UCL_ZERO_SAMPLER_LINEAR=1` (a diagnostic): linear filtering, clamp, every mip instead; a
/// picture that changes with it samples through the zero sampler.
pub(in crate::hle::d3d12x) fn zero_sampler() -> D3D12_SAMPLER_DESC {
    static LINEAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let linear = *LINEAR.get_or_init(|| {
        let on = std::env::var("UCL_ZERO_SAMPLER_LINEAR").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: UCL_ZERO_SAMPLER_LINEAR=1 - the zero sampler is linear, clamp, all mips (a diagnostic)");
        }
        on
    });
    let address = if linear { D3D12_TEXTURE_ADDRESS_MODE_CLAMP } else { D3D12_TEXTURE_ADDRESS_MODE_WRAP };
    D3D12_SAMPLER_DESC {
        Filter: if linear { D3D12_FILTER_MIN_MAG_MIP_LINEAR } else { D3D12_FILTER_MIN_MAG_MIP_POINT },
        AddressU: address,
        AddressV: address,
        AddressW: address,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: [0.0; 4],
        MinLOD: 0.0,
        MaxLOD: if linear { 1000.0 } else { 0.0 },
    }
}

#[cfg(test)]
mod packed_tests {
    use super::*;

    #[test]
    fn packed_tables_share_the_standard_allocator_without_overwriting_mirrors_or_live_tables() {
        let mut cache = PackedSamplerCache::new();
        let mut next = PC_TABLE_MAX;
        let mut free = Vec::new();
        let cap = GLOBAL_SAMPLER_HALF;
        let page = take_range(&mut free, &mut next, cap, SAMPLER_PAGE_SLOTS).unwrap();
        assert_eq!(page, PC_TABLE_MAX);
        let a = zero_sampler();
        let b = D3D12_SAMPLER_DESC { MipLODBias: 1.0, ..a };
        let packed = cache.table(&[a, b], &mut free, &mut next, cap).unwrap();
        assert_eq!(packed.first, page + SAMPLER_PAGE_SLOTS);
        let remaining = cap - next;
        assert_eq!(take_range(&mut free, &mut next, cap, remaining), Some(packed.first + 2));
        assert_eq!(next, GLOBAL_SAMPLER_HALF);

        // A changed pair cannot wrap into the zero table, a live range or a comparison mirror.
        assert!(cache.table(&[b, a], &mut free, &mut next, cap).is_none());
        assert_eq!(next, cap);
        let hit = cache.table(&[a, b], &mut free, &mut next, cap).unwrap();
        assert!(std::sync::Arc::ptr_eq(&packed, &hit));

        // Only a range released by its previous owner may be used for a fresh pair.
        free.push((page, SAMPLER_PAGE_SLOTS));
        let fresh = cache.table(&[b, a], &mut free, &mut next, cap).unwrap();
        assert_eq!(fresh.first, page);
        assert!(fresh.first + 2 <= packed.first);
        assert_eq!(cache.packed_tables.len(), 2);
    }
}
