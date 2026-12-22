//! The PC descriptors a console view heap in the shared heap keeps for itself, a page of
//! `PAGE_SLOTS` slots at a time.
//!
//! Views are made there, copies come from there and a UAV clear takes its CPU handle there (a
//! shader-visible heap must not be read). A title makes large heaps and fills few slots of them,
//! and a PC heap is memory from its first day: a retail title's two view heaps took 170 MB for
//! 6 MB of views. So a page's descriptors come from chunks of `CHUNK_PAGES` pages when one of its
//! slots is first used, and go back with the heap.

use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::PAGE_SLOTS;
use crate::hle::d3d12x::real;

/// descriptors of a page: an SRV and a UAV a slot
const PAGE_DESCRIPTORS: u32 = 2 * PAGE_SLOTS;
const CHUNK_PAGES: u32 = 16;
/// Pages `prepare` leaves ready: `take` is called with the heaps' lock held, where no PC heap can
/// be made, and other threads take pages too.
const READY: usize = 4;
/// the process's exit status when a heap's slots find no memory
const NO_PAGE_STATUS: i32 = 0xE0DE_0C02u32 as i32;

struct Pages {
    dev: ID3D12Device,
    inc: u32,
    /// never given back to D3D12: the pages of all heaps lie in them
    chunks: Vec<ID3D12DescriptorHeap>,
    /// total pages provisioned across all chunks (mixed `CHUNK_PAGES` and 1-page emergency chunks)
    total_pages: usize,
    /// CPU handles of the pages nobody has: initialized with null views (fresh chunk or recycled)
    ready: Vec<u64>,
    /// given back and still holding a released heap's views
    used: Vec<u64>,
}

static PAGES: Mutex<Option<Pages>> = Mutex::new(None);

/// A page's descriptors; they go back when the last owner is done with them. Their memory stays a
/// PC heap's for good: a title that releases a heap while it copies from it reads null views or
/// another heap's, not freed memory.
pub(super) struct Page {
    cpu: u64,
}

impl Page {
    /// CPU handle of the page's first descriptor.
    pub(super) fn cpu(&self) -> u64 {
        self.cpu
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        if let Some(p) = PAGES.lock().unwrap().as_mut() {
            p.used.push(self.cpu);
        }
    }
}

/// Make some pages ready for `take`; without memory for them the process ends, as for a lazy page
/// of the title's: a heap that exists has all its slots. Not with the heaps' lock or `SLOT_WRITES` held.
pub(super) fn refill() {
    /// one at a time: a second thread out of pages finds those the ballast's memory was used for
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    if prepare_result().is_ok() {
        return;
    }
    real::stop_if_device_removed(); // (a removed device makes no heap either; it has its own report)
    // Reclaim idle staging upload buffers before spending the one-shot ballast.
    let freed = crate::hle::d3d12x::texture_upload::trim_free_under_hard_pressure();
    if freed > 0 && prepare_result().is_ok() {
        return;
    }
    // (asked again in any case: what the ballast gave may have gone free on another thread just now)
    crate::alloc_guard::release_ballast();
    if let Err(hr) = prepare_result() {
        crate::alloc_guard::say(format_args!(
            "ucl: no memory for a page of a descriptor heap (HRESULT {hr:#010x}) – ending the process\n"
        ));
        crate::xlog_error!(
            "console descriptor heaps: no PC heap for a page of a heap's own views (HRESULT {hr:#010x}): out of memory – ending the process"
        );
        crate::log::flush();
        unsafe { crate::eh::end_process_now(NO_PAGE_STATUS) };
    }
}

/// Populate `count` descriptors starting at `cpu` with null SRV/UAV pairs (copying from
/// `GLOBAL.nulls` when present, or writing null views directly past device hooks otherwise).
unsafe fn fill_page_nulls(dev: &ID3D12Device, cpu: u64, inc: u32, count: u32) {
    super::fill_null_descriptors(dev, cpu, inc, count);
}

fn allocate_chunk_with_fallback<T, E>(
    mut make: impl FnMut(u32) -> Result<T, E>,
) -> Result<(T, u32, bool), E> {
    match make(CHUNK_PAGES) {
        Ok(chunk) => Ok((chunk, CHUNK_PAGES, false)),
        Err(_) => make(1).map(|chunk| (chunk, 1, true)),
    }
}

/// Make some pages ready for `take`. False: there are none and none can be made.
pub(super) fn prepare() -> bool {
    prepare_result().is_ok()
}

fn prepare_result() -> Result<(), i32> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let Some((gdev, ginc)) = super::GLOBAL.lock().unwrap().as_ref().map(|g| (g.dev.clone(), g.inc)) else {
        return Err(windows::Win32::Foundation::E_FAIL.0);
    };
    loop {
        // (a page given back first; its old views become null views outside the lock)
        let old = {
            let mut g = PAGES.lock().unwrap();
            match g.as_mut() {
                Some(p) if p.ready.len() >= READY => return Ok(()),
                Some(p) => p.used.pop().map(|cpu| (p.dev.clone(), p.inc, cpu)),
                None => None,
            }
        };
        if let Some((dev, inc, cpu)) = old {
            unsafe { fill_page_nulls(&dev, cpu, inc, PAGE_DESCRIPTORS) };
            let mut g = PAGES.lock().unwrap();
            let p = g.as_mut().unwrap();
            p.ready.push(cpu);
            continue;
        }
        let ((heap, start), pages, emergency) = match allocate_chunk_with_fallback(|pages| unsafe { make_chunk(&gdev, pages) }) {
            Ok(res) => res,
            Err(hr) => {
                if PAGES.lock().unwrap().as_ref().is_some_and(|p| !p.ready.is_empty()) {
                    return Ok(());
                }
                return Err(hr);
            }
        };
        // D3D12 leaves a fresh CPU descriptor heap undefined; fill every SRV/UAV pair with null
        // views before exposing any page so partial writes (SRV-only or CBV-only) never copy an
        // undefined descriptor half into the shared shader-visible heap.
        unsafe { fill_page_nulls(&gdev, start, ginc, pages * PAGE_DESCRIPTORS) };
        let page = |k: u32| start + (k * PAGE_DESCRIPTORS) as u64 * ginc as u64;
        let mut g = PAGES.lock().unwrap();
        let p = g.get_or_insert_with(|| Pages {
            dev: gdev.clone(),
            inc: ginc,
            chunks: Vec::new(),
            total_pages: 0,
            ready: Vec::new(),
            used: Vec::new(),
        });
        p.chunks.push(heap);
        p.total_pages += pages as usize;
        p.ready.extend((0..pages).rev().map(page));
        if emergency {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                crate::xlog_warn!(
                    "console descriptor heaps: {CHUNK_PAGES}-page chunk allocation failed; fell back to 1-page emergency chunk"
                );
            }
            return Ok(());
        }
        if p.chunks.len().is_power_of_two() {
            crate::xlog_info!("console descriptor heaps: {} chunk(s) of {CHUNK_PAGES} pages for the heaps' own views", p.chunks.len());
        }
    }
}

/// A CPU-only PC heap of `pages` pages and its start, made past UCL's hook of an adopted
/// device (which would take it for a title's heap).
unsafe fn make_chunk(dev: &ID3D12Device, pages: u32) -> Result<(ID3D12DescriptorHeap, u64), i32> {
    let d = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: pages * PAGE_DESCRIPTORS,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        NodeMask: 0,
    };
    let raw = dev.as_raw();
    let heap: ID3D12DescriptorHeap = if real::is_adopted(raw) {
        type F = unsafe extern "system" fn(*mut std::ffi::c_void, *const D3D12_DESCRIPTOR_HEAP_DESC, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT;
        let f: F = std::mem::transmute(real::orig_fn(raw, 14));
        let mut p = std::ptr::null_mut();
        let hr = f(raw, &d, &ID3D12DescriptorHeap::IID, &mut p);
        if hr.is_err() || p.is_null() {
            return Err(if hr.is_err() { hr.0 } else { windows::Win32::Foundation::E_OUTOFMEMORY.0 });
        }
        ID3D12DescriptorHeap::from_raw(p)
    } else {
        dev.CreateDescriptorHeap(&d).map_err(|e| e.code().0)?
    };
    let start = heap.GetCPUDescriptorHandleForHeapStart().ptr as u64;
    Ok((heap, start))
}

/// A page nobody has; None: none is ready (`refill`).
pub(super) fn take() -> Option<Arc<Page>> {
    let cpu = PAGES.lock().unwrap().as_mut()?.ready.pop()?;
    Some(Arc::new(Page { cpu }))
}

/// Tests: pages in use by heaps, and chunks made.
#[cfg(test)]
pub(super) fn counts() -> (usize, usize) {
    PAGES.lock().unwrap().as_ref().map_or((0, 0), |p| (p.total_pages - p.ready.len() - p.used.len(), p.chunks.len()))
}

#[cfg(test)]
pub(super) const TEST_PAGE_DESCRIPTORS: u32 = PAGE_DESCRIPTORS;
#[cfg(test)]
pub(super) const TEST_CHUNK_PAGES: u32 = CHUNK_PAGES;
#[cfg(test)]
pub(super) const TEST_CHUNK_DESCRIPTORS: u32 = CHUNK_PAGES * PAGE_DESCRIPTORS;

#[cfg(test)]
pub(super) fn pages_unlocked_for_test() -> bool {
    PAGES.try_lock().is_ok()
}

#[cfg(test)]
pub(super) fn ready_contains_for_test(cpu: u64) -> Option<bool> {
    let g = PAGES.try_lock().ok()?;
    Some(g.as_ref().is_some_and(|p| p.ready.contains(&cpu)))
}

#[cfg(test)]
pub(super) fn reset_for_test() {
    *PAGES.lock().unwrap() = None;
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn allocate_chunk_uses_full_chunk_on_normal_path() {
        let mut seen = Vec::new();
        let res = allocate_chunk_with_fallback::<u32, i32>(|pages| {
            seen.push(pages);
            Ok(pages)
        });
        assert_eq!(res, Ok((CHUNK_PAGES, CHUNK_PAGES, false)));
        assert_eq!(seen, vec![CHUNK_PAGES]);
    }

    #[test]
    fn allocate_chunk_falls_back_to_single_emergency_page() {
        let mut seen = Vec::new();
        let res = allocate_chunk_with_fallback::<u32, i32>(|pages| {
            seen.push(pages);
            if pages == CHUNK_PAGES {
                Err(windows::Win32::Foundation::E_OUTOFMEMORY.0)
            } else {
                Ok(pages)
            }
        });
        assert_eq!(res, Ok((1, 1, true)));
        assert_eq!(seen, vec![CHUNK_PAGES, 1]);
    }

    #[test]
    fn allocate_chunk_propagates_final_hresult_when_both_fail() {
        let mut seen = Vec::new();
        let res = allocate_chunk_with_fallback::<u32, i32>(|pages| {
            seen.push(pages);
            if pages == CHUNK_PAGES {
                Err(windows::Win32::Foundation::E_OUTOFMEMORY.0)
            } else {
                Err(windows::Win32::Foundation::E_FAIL.0)
            }
        });
        assert_eq!(res, Err(windows::Win32::Foundation::E_FAIL.0));
        assert_eq!(seen, vec![CHUNK_PAGES, 1]);
    }
}
