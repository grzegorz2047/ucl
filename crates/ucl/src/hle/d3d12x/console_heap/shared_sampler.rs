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
        *g = Some(GlobalSampler {
            dev: dev.clone(),
            heap,
            cpu,
            inc,
            cap: GLOBAL_SAMPLER_HALF,
            // Reserve slot 0 as the immutable point-wrap zero sampler for empty/zeroed S# entries
            // (and slot 1024 as its comparison-filter mirror).
            next: 1,
            free: Vec::new(),
            retired: VecDeque::new(),
            leases: PublishLeases::default(),
        });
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
