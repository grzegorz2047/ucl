//! Placeholder reservations inside the title's GPU-visible sparse address space.
//! Splitting and replacing change the logical regions, never release their addresses to
//! Windows. The backing reservation returns to UMA after its last region is released.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use windows_sys::Win32::Foundation::{SetLastError, ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY};
use windows_sys::Win32::System::Memory as mem;

const RESERVE_PLACEHOLDER: u32 = 0x40000;
const REPLACE_PLACEHOLDER: u32 = 0x4000;
const PRESERVE: u32 = mem::MEM_RELEASE | 2;
const COALESCE: u32 = mem::MEM_RELEASE | 1;
const GRAIN: usize = crate::gpu::uma::GRAIN;

struct Backing(usize);

impl Drop for Backing {
    fn drop(&mut self) {
        if let Some(u) = crate::gpu::uma::get() {
            u.sparse_release(self.0);
        }
    }
}

#[derive(Clone)]
struct Region {
    end: usize,
    placeholder: bool,
    backing: Arc<Backing>,
}

static REGIONS: Mutex<BTreeMap<usize, Region>> = Mutex::new(BTreeMap::new());

#[cfg(test)]
pub(super) static AWAY_WAITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Up to 1 GiB in window 0 when it has room: titles put descriptor heaps there, and shaders
/// address descriptor tables with 32 bits (the retail game's first placeholder begins with its view heap).
fn place(u: &crate::gpu::uma::Uma, len: usize) -> Option<usize> {
    if len <= 1 << 30 {
        if let Some((at, _)) = u.sparse_alloc(len, GRAIN) {
            return Some(at);
        }
    }
    u.sparse_reserve(len)
}

unsafe fn fail(error: u32) -> *mut c_void {
    SetLastError(error);
    std::ptr::null_mut()
}

/// None means this is an ordinary allocation, to be handled by kernelx.
pub(super) unsafe fn alloc(addr: *const c_void, size: usize, flags: u32, protect: u32) -> Option<*mut c_void> {
    if flags & RESERVE_PLACEHOLDER != 0 {
        if flags & (mem::MEM_RESERVE | mem::MEM_COMMIT | REPLACE_PLACEHOLDER) != mem::MEM_RESERVE || protect != mem::PAGE_NOACCESS || size == 0 {
            return Some(fail(ERROR_INVALID_PARAMETER));
        }
        if !addr.is_null() {
            return Some(fail(ERROR_INVALID_ADDRESS));
        }
        let Some(len) = size.checked_next_multiple_of(GRAIN) else { return Some(fail(ERROR_NOT_ENOUGH_MEMORY)) };
        let Some(base) = crate::gpu::uma::get().and_then(|u| place(u, len)) else { return Some(fail(ERROR_NOT_ENOUGH_MEMORY)) };
        REGIONS.lock().unwrap().insert(base, Region { end: base + len, placeholder: true, backing: Arc::new(Backing(base)) });
        return Some(base as *mut c_void);
    }
    if flags & REPLACE_PLACEHOLDER != 0 {
        if flags & mem::MEM_RESERVE == 0 || size == 0 {
            return Some(fail(ERROR_INVALID_PARAMETER));
        }
        if addr.is_null() {
            return Some(fail(ERROR_INVALID_ADDRESS));
        }
        let base = addr as usize;
        let mut regions = REGIONS.lock().unwrap();
        let Some(r) = regions.get_mut(&base).filter(|r| r.placeholder && base.checked_add(size) == Some(r.end)) else {
            return Some(fail(ERROR_INVALID_ADDRESS));
        };
        if flags & mem::MEM_COMMIT != 0 && super::commit_sparse(base, size, protect).is_null() {
            return Some(std::ptr::null_mut());
        }
        r.placeholder = false;
        return Some(base as *mut c_void);
    }
    if addr.is_null() {
        return None;
    }
    let base = addr as usize;
    let region = {
        let regions = REGIONS.lock().unwrap();
        regions.range(..=base).next_back().filter(|(_, r)| base < r.end).map(|(_, r)| (r.placeholder, r.end))
    };
    let Some((placeholder, region_end)) = region else {
        return None;
    };
    if size == 0 || flags & (mem::MEM_COMMIT | mem::MEM_RESERVE | mem::MEM_RESET | mem::MEM_RESET_UNDO) == 0 {
        return Some(fail(ERROR_INVALID_PARAMETER));
    }
    let Some(end) = base.checked_add(size).filter(|&end| !placeholder && flags & mem::MEM_RESERVE == 0 && end <= region_end) else {
        return Some(fail(ERROR_INVALID_ADDRESS));
    };
    if flags & mem::MEM_COMMIT != 0 {
        let page_base = base & !0xFFF;
        return Some(super::commit_sparse(page_base, end - page_base, protect));
    }
    Some(mem::VirtualAlloc(addr, size, super::sanitize_alloc_type(flags), protect))
}

/// The bytes of the region that begins at `base`.
pub(super) fn region_len(base: usize) -> Option<usize> {
    REGIONS.lock().unwrap().get(&base).map(|r| r.end - base)
}

/// None means the address is not one of our placeholder regions or replacements.
pub(super) unsafe fn free(addr: *mut c_void, size: usize, flags: u32) -> Option<i32> {
    let base = addr as usize;
    let mut regions = REGIONS.lock().unwrap();
    let (&start, r) = regions.range(..=base).next_back().filter(|(_, r)| base < r.end)?;
    let r = r.clone();
    let fail = || { SetLastError(ERROR_INVALID_PARAMETER); Some(0) };
    let fail_addr = || { SetLastError(ERROR_INVALID_ADDRESS); Some(0) };
    if flags == PRESERVE && r.placeholder {
        let Some(end) = base.checked_add(size).filter(|&end| size > 0 && end <= r.end && end.is_multiple_of(GRAIN)) else { return fail() };
        if !base.is_multiple_of(GRAIN) {
            return fail();
        }
        if start == base && end == r.end {
            return fail_addr();
        }
        regions.remove(&start);
        if start < base {
            regions.insert(start, Region { end: base, ..r.clone() });
        }
        regions.insert(base, Region { end, ..r.clone() });
        if end < r.end {
            regions.insert(end, r);
        }
        return Some(1);
    }
    if flags == COALESCE {
        let Some(end) = base.checked_add(size).filter(|&end| end > base) else { return fail() };
        if start != base {
            return fail_addr();
        }
        let mut next = base;
        let mut keys = Vec::new();
        for (&at, region) in regions.range(base..end) {
            if at != next || !region.placeholder || !Arc::ptr_eq(&r.backing, &region.backing) || region.end > end {
                return fail_addr();
            }
            keys.push(at);
            next = region.end;
        }
        if next != end || keys.len() < 2 {
            return fail_addr();
        }
        for key in keys {
            regions.remove(&key);
        }
        regions.insert(base, Region { end, ..r });
        return Some(1);
    }
    if flags == mem::MEM_DECOMMIT {
        if r.placeholder || (size == 0 && start != base) || base.checked_add(size).is_none_or(|end| end > r.end) {
            return fail();
        }
        // Lock order: AWAY -> REGIONS -> STATE. Drop REGIONS before taking AWAY so a long
        // physical-page call never blocks unrelated VirtualAlloc/VirtualFree callers on REGIONS.
        let est_len = if size == 0 { r.end - base } else { size };
        drop(regions);
        #[cfg(test)]
        AWAY_WAITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut away = super::AWAY.lock().unwrap();
        if let Some((ps, pe)) = super::find_range_and_away_homes_pending_conflict(away.as_ref(), base, est_len) {
            drop(away);
            super::wait_for_pending_range(ps, pe);
            return free(addr, size, flags);
        }
        let regions = REGIONS.lock().unwrap();
        let (&start, r) = regions.range(..=base).next_back().filter(|(_, r)| base < r.end)?;
        if r.placeholder || (size == 0 && start != base) || base.checked_add(size).is_none_or(|end| end > r.end) {
            return fail();
        }
        let len = if size == 0 { r.end - base } else { size };
        if len > est_len {
            if let Some((ps, pe)) = super::find_range_and_away_homes_pending_conflict(away.as_ref(), base, len) {
                drop(regions);
                drop(away);
                super::wait_for_pending_range(ps, pe);
                return free(addr, size, flags);
            }
        }
        let (plan, view_gone) = super::prepare_away_decommit_locked(&mut away, base, len);
        drop(away);
        let Some((da, dn)) = plan.os_range else {
            drop(regions);
            if !view_gone.is_empty() {
                super::super::d3d12x::sparse::remapped(&view_gone);
            }
            return Some(1);
        };
        super::super::d3d12x::sparse::decommitted(da, dn);
        // (the place of a page a tile shows may lie here: `source_part`)
        let all_lazy = super::lazy::unmark_sparse_if_all(da, dn);
        let ok = super::source_going(da, dn, false, || {
            if all_lazy { 1 } else { mem::VirtualFree(da as *mut c_void, dn, mem::MEM_DECOMMIT) }
        });
        if ok != 0 {
            super::lazy::unmark_sparse(da, dn);
        }
        drop(regions);
        if !view_gone.is_empty() {
            super::super::d3d12x::sparse::remapped(&view_gone);
        }
        return Some(ok);
    }
    if start != base || (flags != PRESERVE && flags != mem::MEM_RELEASE) || (flags == mem::MEM_RELEASE && size != 0)
        || (flags == PRESERVE && size != 0 && size != r.end - base)
    {
        return fail();
    }
    if r.placeholder {
        let len = r.end - base;
        super::lazy::unmark_sparse_all(base, len);
        // `r` keeps `Arc<Backing>` alive until return, so it is released without `REGIONS`.
        regions.remove(&base);
        drop(regions);
        return Some(1);
    }
    // Replaced region release/preserve: drop REGIONS, acquire AWAY, then re-check under REGIONS.
    let est_len = r.end - base;
    drop(regions);
    #[cfg(test)]
    AWAY_WAITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let mut away = super::AWAY.lock().unwrap();
    if let Some((ps, pe)) = super::find_range_and_away_homes_pending_conflict(away.as_ref(), base, est_len) {
        drop(away);
        super::wait_for_pending_range(ps, pe);
        return free(addr, size, flags);
    }
    let mut regions = REGIONS.lock().unwrap();
    let (&start, r) = regions.range(..=base).next_back().filter(|(_, r)| base < r.end)?;
    let r = r.clone();
    if r.placeholder {
        // Region became a placeholder during the wait: no AWAY needed, restart from the top.
        drop(regions);
        drop(away);
        return free(addr, size, flags);
    }
    if start != base || (flags == mem::MEM_RELEASE && size != 0)
        || (flags == PRESERVE && size != 0 && size != r.end - base)
    {
        return fail();
    }
    let len = r.end - base;
    if len > est_len {
        if let Some((ps, pe)) = super::find_range_and_away_homes_pending_conflict(away.as_ref(), base, len) {
            drop(regions);
            drop(away);
            super::wait_for_pending_range(ps, pe);
            return free(addr, size, flags);
        }
    }
    // sparse first: once the lazy marks are gone nothing may land in these tiles under STATE
    super::super::d3d12x::sparse::decommitted(base, len);
    super::forget_title_mappings_locked(&mut away, base, len);
    let gone = super::mirrors::place_gone(base, len);
    drop(away);
    let all_lazy = super::lazy::unmark_sparse_if_all(base, len);
    if super::source_going(base, len, false, || if all_lazy { 1 } else { mem::VirtualFree(addr, len, mem::MEM_DECOMMIT) }) == 0 {
        drop(regions);
        if !gone.is_empty() {
            super::super::d3d12x::sparse::remapped(&gone);
        }
        return Some(0);
    }
    super::lazy::unmark_sparse_all(base, len);
    if flags == PRESERVE {
        regions.get_mut(&base).unwrap().placeholder = true;
    } else {
        // `r` keeps `Arc<Backing>` alive until return, so it is released without `REGIONS`.
        regions.remove(&base);
    }
    drop(regions);
    if !gone.is_empty() {
        super::super::d3d12x::sparse::remapped(&gone);
    }
    Some(1)
}

#[cfg(test)]
mod tests;
