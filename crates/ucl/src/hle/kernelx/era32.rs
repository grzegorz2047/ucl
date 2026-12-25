//! ERA's x64 compatibility runtime uses 32-bit byte offsets into a guest
//! window. Its physical pages can have several live CPU aliases, even with
//! UMA disabled. Keep page identifiers private to UCL and map shared views.
use super::{fnd, mem, thr, sanitize_protect, BOOL, HANDLE, PHYS_PAGE};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, OnceLock};

const BASE: usize = 1 << 32;
const RAM: usize = 512 << 20;
const COUNT: usize = RAM / PHYS_PAGE;
const SMALL: usize = 4096;
const INVALID: u32 = fnd::ERROR_INVALID_PARAMETER;
type Result<T> = std::result::Result<T, u32>;

static SPACE: OnceLock<Mutex<Space>> = OnceLock::new();
static MAP_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static ALIASES: Mutex<(u64, Option<AliasIndex>)> = Mutex::new((0, None));
/// `(section_handle, 64 KiB chunk) -> (offset_lo, offset_hi, part_start_va)`
type AliasIndex = std::collections::HashMap<(usize, usize), Vec<(usize, usize, usize)>>;
static DIRECT: Mutex<Option<Region>> = Mutex::new(None);
const DIRECT_BASE: usize = BASE * 2 - 3 * RAM;
const KERNEL_BASE: usize = BASE + 0x8000_0000;

// Reserve address space only. The guest commits individual pages on demand,
// sometimes spanning earlier commits. Leave already mapped images untouched.
unsafe fn reserve_window(base: usize, len: usize) -> *mut c_void {
    mem::VirtualAlloc(base as _, len, mem::MEM_RESERVE, mem::PAGE_NOACCESS)
}

unsafe fn reserve_free_ranges(mut start: usize, end: usize) -> bool {
    let mut complete = true;
    while start < end {
        let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if mem::VirtualQuery(start as _, &mut info, std::mem::size_of_val(&info)) == 0 {
            return false;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).min(end);
        if next <= start { return false; }
        if info.State == mem::MEM_FREE && reserve_window(start, next - start).is_null() {
            complete = false;
        }
        // Windows rounds reservation bases down to its allocation granularity.
        start = next.next_multiple_of(PHYS_PAGE);
    }
    complete
}

// Keep ordinary VirtualAlloc(NULL, ...) reservations from occupying the
// fixed direct segments between import resolution and the enable call.
pub(crate) fn prepare() {
    super::clock::use_processor_clock();
    let mut slot = DIRECT.lock().unwrap();
    if slot.is_none() && !active() {
        *slot = unsafe { Region::new(DIRECT_BASE, 3 * RAM).ok() };
        if !unsafe { reserve_free_ranges(BASE, KERNEL_BASE) } {
            crate::xlog_warn!("ERA: could not reserve all free 32-bit user ranges");
        }
        if unsafe { reserve_window(KERNEL_BASE, DIRECT_BASE - KERNEL_BASE) }.is_null() {
            crate::xlog_warn!("ERA: 32-bit kernel address range already occupied");
        }
    }
}

pub(crate) fn active() -> bool {
    SPACE.get().is_some()
}

pub(crate) fn guest_range(addr: usize, len: usize) -> bool {
    active() && addr >= BASE && addr.checked_add(len).is_some_and(|end| end <= BASE * 2)
}

pub(crate) fn map_epoch() -> u64 {
    MAP_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

fn aliases_of_range_in(
    space: &Space,
    index: &mut (u64, Option<AliasIndex>),
    epoch: u64,
    va: usize,
    len: usize,
) -> Option<Vec<((usize, usize), Vec<usize>)>> {
    if len == 0 {
        return None;
    }
    let end = va.checked_add(len)?;
    let p_lo = va & !(SMALL - 1);
    let p_hi = end.next_multiple_of(SMALL);
    let count = (p_hi - p_lo) / SMALL;
    if count == 0 || count > 1024 {
        return None;
    }
    if index.0 != epoch || index.1.is_none() {
        let mut map = AliasIndex::new();
        for region in space.regions.values() {
            for (&ps, &(_, ref mapped)) in &region.parts {
                let Some(ref r) = *mapped else { continue };
                for chunk in r.offset >> 16..(r.offset + r.len).div_ceil(1 << 16) {
                    map.entry((r.section.handle, chunk))
                        .or_default()
                        .push((r.offset, r.offset + r.len, ps));
                }
            }
        }
        *index = (epoch, Some(map));
    }
    let views = index.1.as_ref()?;
    let mut out = Vec::with_capacity(count);
    let mut seen = std::collections::HashSet::with_capacity(count);
    let mut p = p_lo;
    while p < p_hi {
        let (run, sa, _) = space.run_at(p)?;
        let bk = (run.section.handle, run.offset + (p - sa));
        if seen.insert(bk) {
            let mut aliases = Vec::with_capacity(4);
            for &(lo, hi, ps) in views.get(&(bk.0, bk.1 >> 16)).into_iter().flatten() {
                if lo <= bk.1 && bk.1 < hi {
                    aliases.push(ps + (bk.1 - lo));
                }
            }
            if aliases.is_empty() {
                return None;
            }
            out.push((bk, aliases));
        }
        p += SMALL;
    }
    Some(out)
}

/// Returns `(backing_id, all_mapped_4k_alias_vas)` for every unique 4 KiB page covering
/// `[va, va + len)`. Returns `None` if unmapped, non-era32, or larger than 4 MiB.
pub(crate) fn aliases_of_range(va: usize, len: usize) -> Option<Vec<((usize, usize), Vec<usize>)>> {
    if len == 0 {
        return None;
    }
    let space = SPACE.get()?.lock().unwrap();
    let mut index = ALIASES.lock().unwrap();
    aliases_of_range_in(&space, &mut index, map_epoch(), va, len)
}

/// True only when `[a, a + len)` and `[b, b + len)` are mapped to the exact same
/// backing section bytes across every byte in the range.
pub(crate) fn same_backing(a: usize, b: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    if a == b {
        return true;
    }
    let Some(space_lock) = SPACE.get() else {
        return false;
    };
    let (Some(a_end), Some(b_end)) = (a.checked_add(len), b.checked_add(len)) else {
        return false;
    };
    space_lock.lock().unwrap().same_backing_in(a, a_end, b, b_end)
}

struct Section {
    handle: usize,
    pages: usize,
}

impl Drop for Section {
    fn drop(&mut self) {
        unsafe { fnd::CloseHandle(self.handle as HANDLE); }
    }
}

// A placeholder belongs exclusively to this reservation. Split it before
// replacing it, so even 4 KiB subpages can refer to the same section bytes.
struct Region {
    base: usize,
    end: usize,
    // start -> (exclusive end, view or placeholder)
    parts: BTreeMap<usize, (usize, Option<Run>)>,
    mirror: bool,
}

fn view(addr: usize) -> mem::MEMORY_MAPPED_VIEW_ADDRESS {
    mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: addr as _ }
}

impl Drop for Region {
    fn drop(&mut self) {
        for (&addr, (_, mapped)) in &self.parts {
            unsafe {
                if mapped.is_some() {
                    mem::UnmapViewOfFile(view(addr));
                } else {
                    mem::VirtualFree(addr as _, 0, mem::MEM_RELEASE);
                }
            }
        }
    }
}

impl Region {
    unsafe fn new(addr: usize, len: usize) -> Result<Self> {
        if len == 0 || !len.is_multiple_of(SMALL) || !addr.is_multiple_of(PHYS_PAGE) || addr.checked_add(len).is_none() {
            return Err(INVALID);
        }
        let base = mem::VirtualAlloc2(thr::GetCurrentProcess(), addr as _, len,
            mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, null_mut(), 0) as usize;
        if base == 0 {
            return Err(fnd::GetLastError());
        }
        let end = base + len;
        Ok(Self { base, end, parts: BTreeMap::from([(base, (end, None))]), mirror: false })
    }

    unsafe fn split(&mut self, pos: usize) -> Result<()> {
        if pos == self.end || self.parts.contains_key(&pos) {
            return Ok(());
        }
        let (&start, &(end, ref mapped)) = self.parts.range(..pos).next_back().ok_or(INVALID)?;
        if mapped.is_some() || pos > end {
            return Err(fnd::ERROR_INVALID_ADDRESS);
        }
        if mem::VirtualFree(start as _, pos - start, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER) == 0 {
            return Err(fnd::GetLastError());
        }
        self.parts.insert(start, (pos, None));
        self.parts.insert(pos, (end, None));
        Ok(())
    }

    unsafe fn unmap_parts(&mut self, start: usize, end: usize) -> Result<()> {
        for (&addr, (_, mapped)) in self.parts.range_mut(start..end) {
            if mapped.is_some() {
                if mem::UnmapViewOfFile2(thr::GetCurrentProcess(), view(addr), mem::MEM_PRESERVE_PLACEHOLDER) == 0 {
                    return Err(fnd::GetLastError());
                }
                *mapped = None;
            }
        }
        Ok(())
    }

    // Windows can split a placeholder, but only unmap an entire section view.
    // On a partial unmap split the affected view at both boundaries while
    // keeping the reservation, backing section and current page rights.
    unsafe fn split_for_unmap(&mut self, pos: usize, end: usize) -> Result<()> {
        if pos == self.end || self.parts.contains_key(&pos) {
            return self.split(pos);
        }
        let Some((&start, &(limit, Some(ref run)))) = self.parts.range(..pos).next_back() else {
            return self.split(pos);
        };
        let run = run.clone();
        let mut rights = Vec::new();
        let mut at = start;
        while at < limit {
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if mem::VirtualQuery(at as _, &mut info, std::mem::size_of_val(&info)) == 0 {
                return Err(fnd::GetLastError());
            }
            let next = (info.BaseAddress as usize + info.RegionSize).min(limit);
            if info.AllocationBase as usize != start || next <= at {
                return Err(fnd::ERROR_INVALID_ADDRESS);
            }
            if info.Protect != mem::PAGE_READWRITE {
                rights.push((at, next, info.Protect));
            }
            at = next;
        }
        self.unmap_parts(start, limit)?;
        let split = self.split(pos).and_then(|_| self.split(end.min(limit)));
        // Even a failed placeholder split must restore the original view.
        self.map(start, &[run], mem::PAGE_READWRITE)?;
        for (from, to, p) in rights {
            self.protect(from, to, p, &mut 0)?;
        }
        split
    }

    unsafe fn unmap(&mut self, start: usize, end: usize) -> Result<()> {
        if !start.is_multiple_of(SMALL) || !end.is_multiple_of(SMALL) {
            return Err(INVALID);
        }
        self.split_for_unmap(start, end)?;
        self.split_for_unmap(end, end)?;
        self.unmap_parts(start, end)
    }

    unsafe fn protect(&self, addr: usize, end: usize, p: u32, old: *mut u32) -> Result<()> {
        let (&start, _) = self.parts.range(..=addr).next_back().ok_or(INVALID)?;
        if old.is_null() || self.parts.range(start..end).any(|(_, (_, view))| view.is_none()) {
            return Err(INVALID);
        }
        // VirtualProtect rounds each request to pages and cannot cross views.
        // Report only the first page's old protection, even for an unaligned end.
        let mut prev = 0;
        for (&at, &(limit, _)) in self.parts.range(start..end) {
            let from = at.max(addr);
            let dst = if at == start { old } else { &mut prev };
            if mem::VirtualProtect(from as _, limit.min(end) - from, p, dst) == 0 {
                return Err(fnd::GetLastError());
            }
        }
        Ok(())
    }

    unsafe fn map(&mut self, start: usize, runs: &[Run], protect: u32) -> Result<()> {
        let end = start + runs.iter().map(|r| r.len).sum::<usize>();
        self.split(start)?;
        if self.parts.range(start..end).any(|(_, (_, view))| view.is_some()) {
            return Err(fnd::ERROR_INVALID_ADDRESS);
        }
        let mut boundary = start;
        for run in runs {
            boundary += run.len;
            self.split(boundary)?;
        }
        let mut addr = start;
        for run in runs {
            for (&at, (end, mapped)) in self.parts.range_mut(addr..addr + run.len) {
                // A section view's initial protection caps future VirtualProtect
                // calls. Apply the guest's current rights before publishing it.
                let offset = run.offset + (at - addr);
                let p = mem::MapViewOfFile3(run.section.handle as _, thr::GetCurrentProcess(), at as _,
                    offset as u64, *end - at, mem::MEM_REPLACE_PLACEHOLDER,
                    mem::PAGE_READWRITE, null_mut(), 0);
                if p.Value.is_null() {
                    let err = fnd::GetLastError();
                    let _ = self.unmap_parts(start, at);
                    return Err(err);
                }
                *mapped = Some(Run { section: run.section.clone(), offset, len: *end - at });
                let mut old = 0;
                if protect != mem::PAGE_READWRITE && mem::VirtualProtect(p.Value, *end - at, protect, &mut old) == 0 {
                    let err = fnd::GetLastError();
                    let limit = *end;
                    let _ = self.unmap_parts(start, limit);
                    return Err(err);
                }
            }
            addr += run.len;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Run {
    // A mirror can outlive the guest page identifiers and still need splitting.
    section: Arc<Section>,
    offset: usize,
    len: usize,
}

#[derive(Default)]
struct Space {
    sections: BTreeMap<usize, Arc<Section>>,
    next: usize,
    regions: BTreeMap<usize, Region>,
}

impl Space {
    unsafe fn allocate(&mut self, pages: usize) -> Result<usize> {
        if pages == 0 || pages > BASE / PHYS_PAGE || self.next >= usize::MAX / PHYS_PAGE - pages {
            return Err(INVALID);
        }
        let size = pages * PHYS_PAGE;
        let h = mem::CreateFileMappingW(fnd::INVALID_HANDLE_VALUE, null(), mem::PAGE_READWRITE,
            (size >> 32) as u32, size as u32, null());
        if h.is_null() {
            return Err(fnd::GetLastError());
        }
        let first = self.next + 1;
        self.next += pages;
        self.sections.insert(first, Arc::new(Section { handle: h as usize, pages }));
        Ok(first)
    }

    fn runs(&self, pages: &[usize], unit: usize, coalesce: bool) -> Result<Vec<Run>> {
        let mut runs: Vec<Run> = Vec::new();
        for &page in pages {
            let byte = page.checked_mul(unit).ok_or(INVALID)?;
            let (&first, section) = self.sections.range(..=byte / PHYS_PAGE).next_back().ok_or(INVALID)?;
            let offset = byte - first * PHYS_PAGE;
            if offset >= section.pages * PHYS_PAGE {
                return Err(INVALID);
            }
            if let Some(last) = runs.last_mut().filter(|r| coalesce && Arc::ptr_eq(&r.section, section) && r.offset + r.len == offset) {
                last.len += unit;
            } else {
                runs.push(Run { section: section.clone(), offset, len: unit });
            }
        }
        Ok(runs)
    }

    fn region(&mut self, addr: usize, len: usize) -> Option<&mut Region> {
        let end = addr.checked_add(len)?;
        let (_, r) = self.regions.range_mut(..=addr).next_back()?;
        (len != 0 && end <= r.end).then_some(r)
    }

    fn run_at(&self, addr: usize) -> Option<(&Run, usize, usize)> {
        let (_, r) = self.regions.range(..=addr).next_back()?;
        if addr >= r.end {
            return None;
        }
        let (&start, &(end, ref mapped)) = r.parts.range(..=addr).next_back()?;
        let run = mapped.as_ref()?;
        (addr < end).then_some((run, start, end))
    }

    fn same_backing_in(&self, a: usize, a_end: usize, b: usize, b_end: usize) -> bool {
        let len = a_end - a;
        if b_end - b != len {
            return false;
        }
        let mut off = 0usize;
        while off < len {
            let (Some((ra, sa, ea)), Some((rb, sb, eb))) =
                (self.run_at(a + off), self.run_at(b + off))
            else {
                return false;
            };
            if !Arc::ptr_eq(&ra.section, &rb.section)
                || ra.offset + (a + off - sa) != rb.offset + (b + off - sb)
            {
                return false;
            }
            off += (ea - (a + off)).min(eb - (b + off));
        }
        true
    }

    unsafe fn map(&mut self, addr: usize, pages: &[usize], unit: usize, p: u32) -> Result<usize> {
        self.map_ex(addr, pages, unit, p, false)
    }

    unsafe fn map_ex(&mut self, addr: usize, pages: &[usize], unit: usize, p: u32, replace: bool) -> Result<usize> {
        let mirror = addr == 0 && pages.len() == COUNT && unit == PHYS_PAGE;
        let runs = self.runs(pages, unit, mirror)?;
        let len = pages.len() * unit;
        if addr != 0 {
            if let Some(region) = self.region(addr, len) {
                if replace {
                    region.unmap(addr, addr + len)?;
                }
                region.map(addr, &runs, p)?;
                return Ok(addr);
            }
        }
        let mut region = Region::new(addr, len)?;
        region.mirror = mirror;
        let base = region.base;
        region.map(base, &runs, p)?;
        self.regions.insert(base, region);
        Ok(base)
    }

    unsafe fn init() -> Result<Self> {
        let mut space = Self::default();
        let first = space.allocate(COUNT)?;
        // The upper three direct segments mirror the same 512 MiB physical RAM:
        // 0xA000_0000 and 0xC000_0000 start at physical 0, while 0xE000_0000
        // (the 4 KiB physical segment) is shifted forward by one 4 KiB page
        // (+0x1000), leaving the final 4 KiB page at 0xFFFF_F000 unmapped.
        // Leave the rest of the window alone: it may contain loaded images.
        let section = space.sections[&first].clone();
        let runs = [
            Run { section: section.clone(), offset: 0, len: RAM },
            Run { section: section.clone(), offset: 0, len: RAM },
            Run { section, offset: SMALL, len: RAM - SMALL },
        ];
        let mut region = match DIRECT.lock().unwrap().take() {
            Some(region) => region,
            None => Region::new(DIRECT_BASE, 3 * RAM)?,
        };
        region.map(DIRECT_BASE, &runs, mem::PAGE_READWRITE)?;
        space.regions.insert(DIRECT_BASE, region);
        Ok(space)
    }
}

unsafe fn output(out: *mut usize, first: usize, n: usize) {
    for i in 0..n {
        out.add(i).write_unaligned(first + i);
    }
}

pub(crate) unsafe extern "system" fn NtEnable32BitProcess(process: HANDLE, mode: u32, pages: *mut usize) -> i32 {
    if process != thr::GetCurrentProcess() || mode != 1 || pages.is_null() {
        return fnd::STATUS_INVALID_PARAMETER;
    }
    static INIT: Mutex<()> = Mutex::new(());
    let _guard = INIT.lock().unwrap();
    if !active() {
        prepare();
        match Space::init() {
            Ok(space) => {
                let _ = SPACE.set(Mutex::new(space));
                crate::xlog_info!("ERA: enabled 32-bit guest memory with {COUNT} shared 64 KiB pages");
            }
            Err(err) => {
                crate::xlog_warn!("ERA: cannot map 32-bit guest memory (Win32 {err})");
                return status(err);
            }
        }
    }
    output(pages, 1, COUNT);
    0
}

fn status(err: u32) -> i32 {
    match err {
        fnd::ERROR_INVALID_ADDRESS => fnd::STATUS_CONFLICTING_ADDRESSES,
        fnd::ERROR_NOT_ENOUGH_MEMORY | fnd::ERROR_COMMITMENT_LIMIT => fnd::STATUS_NO_MEMORY,
        _ => fnd::STATUS_INVALID_PARAMETER,
    }
}

unsafe fn boolean(result: Result<()>) -> BOOL {
    if let Err(err) = result {
        fnd::SetLastError(err);
        return 0;
    }
    1
}

pub(super) unsafe fn allocate(n: usize, arr: *mut usize) -> BOOL {
    let result = SPACE.get().unwrap().lock().unwrap().allocate(n);
    boolean(result.map(|first| output(arr, first, n)))
}

pub(super) unsafe fn free(n: usize, arr: *mut usize) -> BOOL {
    let mut space = SPACE.get().unwrap().lock().unwrap();
    if arr.is_null() || n == 0 {
        return boolean(Err(INVALID));
    }
    let first = *arr;
    if first == 1 || space.sections.get(&first).map(|s| s.pages) != Some(n) || (0..n).any(|i| *arr.add(i) != first + i) {
        return boolean(Err(INVALID));
    }
    space.sections.remove(&first);
    1
}

pub(super) unsafe fn map_title(addr: usize, n: usize, p: u32, arr: *mut usize) -> Result<*mut c_void> {
    if n == 0 || n > BASE / PHYS_PAGE {
        return Err(INVALID);
    }
    let mut space = SPACE.get().unwrap().lock().unwrap();
    if arr.is_null() {
        let len = n * PHYS_PAGE;
        let region = space.region(addr, len).ok_or(INVALID)?;
        MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        crate::hle::d3d11x::tex_watch::unprotect_all();
        let res = region.unmap(addr, addr + len);
        MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        res?;
        return Ok(addr as _);
    }
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    crate::hle::d3d11x::tex_watch::unprotect_all();
    let result = space.map(addr, std::slice::from_raw_parts(arr, n), PHYS_PAGE, p);
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    if let Err(err) = result {
        crate::xlog_warn!("ERA: cannot map {n} title pages at {addr:#x} (Win32 {err})");
    }
    result.map(|base| base as _)
}

// The ERA function takes an in/out address and console page identifiers.
// They must never be passed to the desktop function with the same name.
pub(crate) unsafe extern "system" fn NtMapUserPhysicalPages(
    addr: *mut usize, n: usize, flags: u32, p: u32, arr: *const usize, small: u8,
) -> i32 {
    let Some(space) = SPACE.get() else { return fnd::STATUS_NOT_SUPPORTED };
    if addr.is_null() || arr.is_null() || flags != 0 || small != 1 || n == 0 || n > BASE / SMALL || !(*addr).is_multiple_of(SMALL) {
        return fnd::STATUS_INVALID_PARAMETER;
    }
    let mut g = space.lock().unwrap();
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    crate::hle::d3d11x::tex_watch::unprotect_all();
    let result = g.map_ex(*addr, std::slice::from_raw_parts(arr, n), SMALL, sanitize_protect(p), true);
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    match result {
        Ok(base) => { *addr = base; 0 }
        Err(err) => {
            crate::xlog_warn!("ERA: cannot map {n} subpages at {:#x} with {p:#x} (Win32 {err})", *addr);
            status(err)
        }
    }
}

pub(super) unsafe fn reserve(addr: usize, len: usize) -> *mut c_void {
    match Region::new(addr, len) {
        Ok(region) => {
            let base = region.base;
            SPACE.get().unwrap().lock().unwrap().regions.insert(base, region);
            base as _
        }
        Err(err) => { fnd::SetLastError(err); null_mut() }
    }
}

pub(super) unsafe fn release(addr: usize, size: usize) -> Option<BOOL> {
    let mut space = SPACE.get()?.lock().unwrap();
    let r = space.region(addr, 1)?;
    if addr != r.base || size != 0 || addr == DIRECT_BASE {
        return Some(boolean(Err(fnd::ERROR_INVALID_ADDRESS)));
    }
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    crate::hle::d3d11x::tex_watch::unprotect_all();
    space.regions.remove(&addr);
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    Some(1)
}

pub(super) unsafe fn decommit(addr: usize, len: usize) -> Option<BOOL> {
    let mut space = SPACE.get()?.lock().unwrap();
    let region = space.region(addr, len)?;
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    crate::hle::d3d11x::tex_watch::unprotect_all();
    let res = region.unmap(addr, addr + len);
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    Some(boolean(res))
}

pub(super) unsafe fn protect(addr: usize, len: usize, p: u32, old: *mut u32) -> Option<BOOL> {
    let mut space = SPACE.get()?.lock().unwrap();
    let region = space.region(addr, len)?;
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    crate::hle::d3d11x::tex_watch::unprotect_all();
    let res = region.protect(addr, addr + len, p, old);
    MAP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    Some(boolean(res))
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;

    #[test]
    fn kernel_window_blocks_images_but_accepts_page_commits() {
        unsafe {
            let size = 4 * PHYS_PAGE;
            let base = reserve_window(0, size);
            assert!(!base.is_null());
            let flags = mem::MEM_RESERVE | mem::MEM_COMMIT;
            assert!(mem::VirtualAlloc(base, size, flags, mem::PAGE_READWRITE).is_null());
            let page = base.cast::<u8>().add(PHYS_PAGE + SMALL).cast::<c_void>();
            assert_eq!(mem::VirtualAlloc(page, SMALL, mem::MEM_COMMIT, mem::PAGE_READWRITE), page);
            assert_ne!(mem::VirtualFree(base, 0, mem::MEM_RELEASE), 0);
        }
    }

    #[test]
    fn reservations_do_not_replace_an_existing_image() {
        unsafe {
            // Hold the middle granule as a placeholder to stand in for the
            // main module, then make both surrounding ranges available. (At an address
            // Windows gives nobody who asks for none: other tests allocate meanwhile.)
            let mut r = Region::new(0x3000_0000_0000, 3 * PHYS_PAGE).unwrap();
            let middle = r.base + PHYS_PAGE;
            r.split(middle).unwrap();
            r.split(middle + PHYS_PAGE).unwrap();
            for address in [r.base, middle + PHYS_PAGE] {
                assert_ne!(mem::VirtualFree(address as _, 0, mem::MEM_RELEASE), 0);
                r.parts.remove(&address);
            }
            assert!(reserve_free_ranges(r.base, r.end));
            for address in [r.base, middle + PHYS_PAGE] {
                let page = mem::VirtualAlloc(address as _, SMALL, mem::MEM_COMMIT, mem::PAGE_READWRITE);
                assert_eq!(page as usize, address);
                assert_ne!(mem::VirtualFree(page, 0, mem::MEM_RELEASE), 0);
            }
            assert!(mem::VirtualAlloc(middle as _, SMALL, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        }
    }

    #[test]
    fn overlapping_guest_commits_keep_the_existing_page() {
        unsafe {
            let size = 4 * PHYS_PAGE;
            let base = reserve_window(0, size);
            assert!(!base.is_null());
            let start = base.cast::<u8>().add(size - 2 * PHYS_PAGE).cast::<c_void>();
            let commit = |size| mem::VirtualAlloc(start, size, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert_eq!(commit(PHYS_PAGE), start);
            start.cast::<u32>().write(123);
            assert_eq!(commit(2 * PHYS_PAGE), start);
            assert_eq!(start.cast::<u32>().read(), 123);
            assert_eq!(start.cast::<u8>().add(PHYS_PAGE).read(), 0);
            assert_ne!(mem::VirtualFree(base, 0, mem::MEM_RELEASE), 0);
        }
    }

    #[test]
    fn aliases_across_sections_and_small_pages_share_bytes() {
        unsafe {
            let mut s = Space::default();
            let a = s.allocate(3).unwrap();
            let b = s.allocate(1).unwrap();
            let rw = mem::PAGE_READWRITE;
            let x = s.map(0, &[b, a + 1, a + 2], PHYS_PAGE, rw).unwrap();
            let y = s.map(0, &[b, a + 1, a + 2], PHYS_PAGE, rw).unwrap();
            assert_ne!(x, y);
            for offset in [0, PHYS_PAGE - 1, PHYS_PAGE, 3 * PHYS_PAGE - 1] {
                ((x + offset) as *mut u8).write_volatile(37);
                assert_eq!(((y + offset) as *const u8).read_volatile(), 37);
            }
            let window = Region::new(0, PHYS_PAGE).unwrap();
            let at = window.base + SMALL;
            s.regions.insert(window.base, window);
            let frame = (a + 1) * (PHYS_PAGE / SMALL) + 2;
            assert_eq!(s.map(at, &[frame, frame + 1], SMALL, rw), Ok(at));
            (at as *mut u8).write_volatile(73);
            assert_eq!(((x + PHYS_PAGE + 2 * SMALL) as *const u8).read_volatile(), 73);
            s.region(at, 2 * SMALL).unwrap().unmap(at + SMALL, at + 2 * SMALL).unwrap();
            assert_eq!((at as *const u8).read_volatile(), 73);
            s.region(at, SMALL).unwrap().unmap(at, at + SMALL).unwrap();
            assert_eq!(s.map(at, &[frame], SMALL, mem::PAGE_READONLY), Ok(at));
            assert_eq!((at as *const u8).read_volatile(), 73);
            let mut old = 0;
            assert_ne!(mem::VirtualProtect(at as _, SMALL, rw, &mut old), 0);
            assert_eq!(old, mem::PAGE_READONLY);
            s.region(at, SMALL).unwrap().unmap(at, at + SMALL).unwrap();
            assert_eq!(s.map(at, &[frame], SMALL, mem::PAGE_NOACCESS), Ok(at));
            assert_ne!(mem::VirtualProtect(at as _, SMALL, rw, &mut old), 0);
            assert_eq!(old, mem::PAGE_NOACCESS);
            assert_eq!((at as *const u8).read_volatile(), 73);
        }
    }

    #[test]
    fn full_mirrors_use_one_view_per_contiguous_section_run() {
        unsafe {
            // Reserve without charging a full guest RAM image to the page file.
            let mut s = Space::default();
            let head = 64;
            for (first, pages) in [(1, COUNT), (COUNT + 1, head)] {
                let h = mem::CreateFileMappingW(fnd::INVALID_HANDLE_VALUE, null(),
                    mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, (pages * PHYS_PAGE) as u32, null());
                assert!(!h.is_null());
                s.sections.insert(first, Arc::new(Section { handle: h as usize, pages }));
            }
            let pages: Vec<_> = (COUNT + 1..=COUNT + head).chain(head + 1..=COUNT).collect();
            for _ in 0..4 {
                let base = s.map(0, &pages, PHYS_PAGE, mem::PAGE_READWRITE).unwrap();
                let region = &s.regions[&base];
                assert_eq!(region.parts.len(), 2);
                let boundary = base + head * PHYS_PAGE;
                assert_eq!(region.parts[&base].0, boundary);
                let tail = region.parts[&boundary].1.as_ref().unwrap();
                assert_eq!((tail.offset, tail.len), (head * PHYS_PAGE, (COUNT - head) * PHYS_PAGE));
            }
            assert_eq!(s.regions.len(), 4);
        }
    }

    #[test]
    fn partial_mirror_unmap_preserves_aliases_and_page_protections() {
        unsafe {
            // A smaller committed mirror exercises the same view splits.
            let mut s = Space::default();
            let a = s.allocate(5).unwrap();
            let b = s.allocate(1).unwrap();
            let pages = [b, a + 1, a + 2, a + 3, a + 4];
            let rw = mem::PAGE_READWRITE;
            let ro = mem::PAGE_READONLY;
            let alias = s.map(0, &pages, PHYS_PAGE, rw).unwrap();
            let mut r = Region::new(0, pages.len() * PHYS_PAGE).unwrap();
            r.mirror = true;
            r.map(r.base, &s.runs(&pages, PHYS_PAGE, true).unwrap(), rw).unwrap();
            let hole = r.base + 2 * PHYS_PAGE;
            let tail = r.end - SMALL;
            let mut old = 0;
            r.protect(r.base, r.base + PHYS_PAGE, ro, &mut old).unwrap();
            r.protect(r.base, tail - 1, ro, &mut old).unwrap();
            assert_eq!(old, ro);
            // The original section stays live through the views even after
            // the guest releases its identifiers.
            s.sections.remove(&a);
            r.unmap(hole, hole + PHYS_PAGE).unwrap();
            assert!(r.parts[&hole].1.is_none());
            assert!(r.protect(r.base, r.end, rw, &mut old).is_err());
            for offset in [PHYS_PAGE, 3 * PHYS_PAGE, tail - r.base - 1] {
                ((alias + offset) as *mut u8).write_volatile(37);
                assert_eq!(((r.base + offset) as *const u8).read_volatile(), 37);
                r.protect(r.base + offset, r.base + offset + 1, rw, &mut old).unwrap();
                assert_eq!(old, ro);
            }
            r.protect(tail, r.end, ro, &mut old).unwrap();
            assert_eq!(old, rw);
            r.map(hole, &s.runs(&[b], PHYS_PAGE, false).unwrap(), rw).unwrap();
            (hole as *mut u8).write_volatile(55);
            assert_eq!((alias as *const u8).read_volatile(), 55);
            assert_eq!(((alias + 2 * PHYS_PAGE) as *const u8).read_volatile(), 0);
        }
    }

    #[test]
    fn small_page_mapping_replaces_existing_subpages_and_preserves_neighbors() {
        unsafe {
            let mut s = Space::default();
            let a = s.allocate(1).unwrap();
            let b = s.allocate(1).unwrap();
            let rw = mem::PAGE_READWRITE;
            let ro = mem::PAGE_READONLY;
            let window = Region::new(0, 2 * PHYS_PAGE).unwrap();
            let base = window.base;
            s.regions.insert(base, window);
            assert_eq!(s.map(base, &[a], PHYS_PAGE, rw), Ok(base));
            (base as *mut u8).write_volatile(11);
            ((base + SMALL) as *mut u8).write_volatile(22);
            ((base + 3 * SMALL) as *mut u8).write_volatile(33);
            let frame_b = b * (PHYS_PAGE / SMALL);
            assert_eq!(s.map_ex(base + SMALL, &[frame_b, frame_b + 1], SMALL, rw, true), Ok(base + SMALL));
            ((base + SMALL) as *mut u8).write_volatile(44);
            assert_eq!((base as *const u8).read_volatile(), 11);
            assert_eq!(((base + SMALL) as *const u8).read_volatile(), 44);
            assert_eq!(((base + 3 * SMALL) as *const u8).read_volatile(), 33);
            // Remap again with read-only protection over the same subpage.
            assert_eq!(s.map_ex(base + SMALL, &[frame_b], SMALL, ro, true), Ok(base + SMALL));
            assert_eq!(((base + SMALL) as *const u8).read_volatile(), 44);
        }
    }

    #[test]
    fn third_direct_segment_offsets_by_one_small_page_and_leaves_tail_unmapped() {
        unsafe {
            let mut s = Space::default();
            let seg = 2 * PHYS_PAGE;
            let first = s.allocate(2).unwrap();
            let section = s.sections[&first].clone();
            let runs = [
                Run { section: section.clone(), offset: 0, len: seg },
                Run { section: section.clone(), offset: 0, len: seg },
                Run { section, offset: SMALL, len: seg - SMALL },
            ];
            let mut r = Region::new(0, 3 * seg).unwrap();
            let base = r.base;
            r.map(base, &runs, mem::PAGE_READWRITE).unwrap();
            // Writing to segment 2 at offset 0 aliases physical offset +SMALL in segments 0 and 1.
            ((base + 2 * seg) as *mut u32).write_volatile(0x1122_3344);
            assert_eq!(((base + SMALL) as *const u32).read_volatile(), 0x1122_3344);
            assert_eq!(((base + seg + SMALL) as *const u32).read_volatile(), 0x1122_3344);
            // Protecting up to the final unmapped 4 KiB page succeeds; including it fails.
            let mut old = 0;
            assert!(r.protect(base, base + 3 * seg - SMALL - 1, mem::PAGE_READWRITE, &mut old).is_ok());
            assert!(r.protect(base, base + 3 * seg, mem::PAGE_READWRITE, &mut old).is_err());
        }
    }

    #[test]
    fn invalid_pages_and_conflicts_do_not_replace_live_views() {
        unsafe {
            let mut s = Space::default();
            let first = s.allocate(1).unwrap();
            let rw = mem::PAGE_READWRITE;
            assert!(s.map(0, &[first, first + 1], PHYS_PAGE, rw).is_err());
            assert!(s.map(0, &[usize::MAX], SMALL, rw).is_err());
            let addr = s.map(0, &[first], PHYS_PAGE, rw).unwrap();
            (addr as *mut u8).write_volatile(19);
            assert!(Region::new(addr, PHYS_PAGE).is_err());
            assert!(s.map(addr, &[first], PHYS_PAGE, rw).is_err());
            assert_eq!((addr as *const u8).read_volatile(), 19);
        }
    }

    #[test]
    fn alias_index_finds_all_views_and_rejects_unmapped_or_oversized() {
        unsafe {
            let mut s = Space::default();
            let a = s.allocate(2).unwrap();
            let rw = mem::PAGE_READWRITE;
            let x = s.map(0, &[a, a + 1], PHYS_PAGE, rw).unwrap();
            let y = s.map(0, &[a, a + 1], PHYS_PAGE, rw).unwrap();
            let mut idx = (0, None);
            let res = aliases_of_range_in(&s, &mut idx, 1, x + 16, SMALL + 32).unwrap();
            assert_eq!(res.len(), 2);
            for (i, (_, mut aliases)) in res.into_iter().enumerate() {
                aliases.sort_unstable();
                let mut exp = [x + i * SMALL, y + i * SMALL];
                exp.sort_unstable();
                assert_eq!(aliases, exp);
            }
            assert!(aliases_of_range_in(&s, &mut idx, 1, x, 0).is_none());
            assert!(aliases_of_range_in(&s, &mut idx, 1, 0x1000, SMALL).is_none());
            assert!(aliases_of_range_in(&s, &mut idx, 1, x, 1025 * SMALL).is_none());
        }
    }

    #[test]
    fn alias_index_reuses_epoch_and_rebuilds_after_unmap() {
        unsafe {
            let mut s = Space::default();
            let a = s.allocate(1).unwrap();
            let rw = mem::PAGE_READWRITE;
            let x = s.map(0, &[a], PHYS_PAGE, rw).unwrap();
            let y = s.map(0, &[a], PHYS_PAGE, rw).unwrap();
            let mut idx = (0, None);
            let r1 = aliases_of_range_in(&s, &mut idx, 1, x, SMALL).unwrap();
            assert_eq!((idx.0, r1[0].1.len()), (1, 2));
            let r2 = aliases_of_range_in(&s, &mut idx, 1, x, SMALL).unwrap();
            assert_eq!((idx.0, r2[0].1.len()), (1, 2));
            s.region(y, PHYS_PAGE).unwrap().unmap(y, y + PHYS_PAGE).unwrap();
            let r3 = aliases_of_range_in(&s, &mut idx, 2, x, SMALL).unwrap();
            assert_eq!((idx.0, r3[0].1.as_slice()), (2, [x].as_slice()));
        }
    }

    #[test]
    fn same_backing_checks_section_and_offset() {
        unsafe {
            let mut s = Space::default();
            let first = s.allocate(2).unwrap();
            let rw = mem::PAGE_READWRITE;
            let a = s.map(0, &[first, first + 1], PHYS_PAGE, rw).unwrap();
            let b = s.map(0, &[first, first + 1], PHYS_PAGE, rw).unwrap();
            let c = s.map(0, &[first + 1, first], PHYS_PAGE, rw).unwrap();
            assert!(s.same_backing_in(a, a + 2 * PHYS_PAGE, b, b + 2 * PHYS_PAGE));
            assert!(s.same_backing_in(a + 0x100, a + PHYS_PAGE, b + 0x100, b + PHYS_PAGE));
            assert!(!s.same_backing_in(a, a + PHYS_PAGE, c, c + PHYS_PAGE));
            assert!(s.same_backing_in(a, a + PHYS_PAGE, c + PHYS_PAGE, c + 2 * PHYS_PAGE));
        }
    }
}
