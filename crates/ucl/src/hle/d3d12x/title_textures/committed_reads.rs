//! Reading the title's committed memory: zeros where nothing is mapped, the title's bytes kept.
use super::*;

/// Copy `[src, src + len)` into `dst` without faulting if another thread unmaps or
/// decommits a page concurrently: `ReadProcessMemory` catches the fault in kernel mode and returns
/// `0`. Because Windows may return `read == 0` when a fault occurs later in the span, binary-split
/// failed multi-page ranges at 4 KiB boundaries so all still-committed pages are copied in O(log N)
/// calls and only unreadable pages are zeroed. Returns `true` iff every byte was copied without
/// zero-filling any unreadable page.
unsafe fn copy_committed_region(src: usize, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PAGE: usize = 0x1000;

    unsafe fn copy_rec(proc: *mut c_void, src: usize, dst: *mut u8, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let mut read = 0usize;
        if ReadProcessMemory(proc, src as *const c_void, dst as *mut c_void, len, &mut read) != 0 && read >= len {
            return true;
        }
        let read = read.min(len);
        let src = src + read;
        let dst = dst.add(read);
        let len = len - read;
        let page_end = (src & !(PAGE - 1)).saturating_add(PAGE).min(src + len);
        if page_end == src + len {
            std::ptr::write_bytes(dst, 0, len);
            return false;
        }
        let mid = ((src + len / 2) & !(PAGE - 1)).max(page_end);
        let left = mid - src;
        let ok_l = copy_rec(proc, src, dst, left);
        let ok_r = copy_rec(proc, mid, dst.add(left), len - left);
        ok_l && ok_r
    }

    copy_rec(GetCurrentProcess(), src, dst, len)
}

/// The bytes at `at` into `to` in one read, all zeros when it fails: for memory committed whole
/// or not at all (a physical page where it is kept), with no question to Windows about it. Whether
/// it was there.
pub(in crate::hle::d3d12x) unsafe fn copy_or_zeros(at: usize, to: &mut [u8]) -> bool {
    use crate::hle::kernelx::lazy;
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if to.is_empty() {
        return true;
    }
    let page = at & !(lazy::PAGE - 1);
    let marked = lazy::uncommitted(page);
    let mut read = 0usize;
    if ReadProcessMemory(GetCurrentProcess(), at as *const c_void, to.as_mut_ptr() as *mut c_void, to.len(), &mut read) == 0 || read < to.len() {
        to.fill(0);
        return false;
    }
    if marked {
        // (a page still marked lazy is not committed, so it cannot be read: when it is, its mark
        // outlived its commit and anything that trusts the mark reads zeros for its bytes)
        stale_lazy_mark(page, to.iter().any(|&b| b != 0));
    }
    true
}

/// A page read as committed while `kernelx::lazy` still marks it (see `copy_or_zeros`).
#[cold]
fn stale_lazy_mark(page: usize, nonzero: bool) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    static NONZERO: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    let nz = NONZERO.fetch_add(nonzero as u64, Ordering::Relaxed) + nonzero as u64;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_warn!(
            "memory: page {page:#x} is committed but still marked lazy ({}; bytes {}); {n} such reads so far, {nz} of them not zero",
            crate::hle::kernelx::lazy::mark_kind(page),
            if nonzero { "not zero" } else { "zero" }
        );
    }
}

/// `len` bytes at `at`: the committed, readable pages copied, the rest zero (a streaming pool
/// has only some of its pages mapped).
pub(in crate::hle::d3d12x) unsafe fn read_committed(at: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    read_committed_into(at, &mut out);
    out
}

/// `read_committed` of `out.len()` bytes at `at` into `out` (every byte of it written).
/// Returns `true` (`all_committed`) iff every byte came from committed, readable memory without
/// zero-filling any unmapped, decommitted, or guarded page.
pub(in crate::hle::d3d12x) unsafe fn read_committed_into(at: usize, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let len = out.len();
    let Some(limit) = at.checked_add(len) else {
        out.fill(0);
        return false;
    };
    if len == 0 {
        return true;
    }
    // (the coherent window is committed as a whole: no `VirtualQuery`, which sizes a region by
    // walking it; `read_own` + `copy_committed_region` keeps 0 `VirtualQuery` calls on the fast
    // path while failing closed if a page was `VirtualProtect`ed)
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len)) {
        if crate::hle::dstorage::read_own(at, out.as_mut_ptr(), len) {
            return true;
        }
        return copy_committed_region(at, out.as_mut_ptr(), len);
    }
    // All of it readable (the usual case): one copy. `VirtualQuery` scans from the page asked
    // about to the end of its run of like pages, and the title's memory is a few runs of hundreds
    // of MiB – a 16 KiB texture cost ~120 µs at the start of a 64 MiB run, ~1.3 ms of 512 MiB.
    // `ReadProcessMemory` refuses a range with a page that is not committed, no-access or a guard
    // page (and leaves the guard in place: `title_bytes_leave_guard_pages_alone`). Under Wine
    // that test fails with it (#2844), so there it is region by region.
    let mut read = 0usize;
    if !region_walk_only()
        && ReadProcessMemory(GetCurrentProcess(), at as *const c_void, out.as_mut_ptr() as *mut c_void, len, &mut read) != 0
        && read >= len
    {
        return true;
    }
    // with holes: region by region (a refused `ReadProcessMemory` costs more than the walk; a
    // retail title makes its textures before it maps their memory: 13.6 GB of them went up at
    // 0.5 GB/s while its world loaded when every page was tried on its own). Inside a
    // `region_scope` the last region is reused: a texture read in 64 KiB pieces asked the same
    // run of hundreds of MiB once per piece.
    let mut p = at;
    let mut all_committed = true;
    while p < limit {
        let cached = REGION_SCOPE.with(|c| c.get() > 0).then(|| LAST_REGION.with(|r| r.get())).flatten().filter(|&(b, e, _)| b <= p && p < e);
        let (region_end, readable) = match cached {
            Some((_, e, readable)) => (e, readable),
            None => {
                let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                #[cfg(test)]
                REGION_QUERIES.with(|q| q.set(q.get() + 1));
                let asked = super::super::texture_cost::within(super::super::texture_cost::Part::Regions, || VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)));
                if asked == 0 || m.RegionSize == 0 {
                    break;
                }
                let base = m.BaseAddress as usize;
                let end = base.saturating_add(m.RegionSize);
                let readable = m.State == MEM_COMMIT && m.Protect & 0xEE != 0 && m.Protect & 0x100 == 0; // R / RW / WC / X-R…, no guard
                if REGION_SCOPE.with(|c| c.get() > 0) {
                    LAST_REGION.with(|r| r.set(Some((base, end, readable))));
                }
                (end, readable)
            }
        };
        let end = region_end.min(limit);
        if end <= p {
            break;
        }
        if readable {
            if !copy_committed_region(p, out.as_mut_ptr().add(p - at), end - p) {
                all_committed = false;
            }
        } else {
            out[p - at..end - at].fill(0);
            all_committed = false;
        }
        p = end;
    }
    if p < limit {
        out[p - at..].fill(0);
        all_committed = false;
    }
    all_committed
}

thread_local! {
    /// Open `region_scope`s on this thread.
    static REGION_SCOPE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The last region `read_committed_into` asked about in the open scope: (base, end, readable).
    static LAST_REGION: std::cell::Cell<Option<(usize, usize, bool)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// `VirtualQuery` calls made by `read_committed_into` on this thread (tests).
    pub(super) static REGION_QUERIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
thread_local! {
    /// The reads of `reads_as_zeros` on this thread (tests).
    static ZERO_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub(in crate::hle::d3d12x) fn reads_for_test() -> u64 {
    ZERO_READS.with(|r| r.get())
}
/// Tests: take `read_committed_into`'s region walk as under Wine.
#[cfg(test)]
pub(super) static REGION_WALK_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn region_walk_only() -> bool {
    #[cfg(test)]
    if REGION_WALK_FOR_TEST.load(Ordering::Relaxed) {
        return true;
    }
    crate::util::under_wine()
}

/// While it lives, `read_committed_into` on this thread reuses the region it last asked about:
/// for the reads of one texture (its levels in 64 KiB pieces), as one `read_committed_into` of
/// all of it would. Not across textures: the title commits and decommits its memory meanwhile.
pub(in crate::hle::d3d12x) struct RegionScope(());

pub(in crate::hle::d3d12x) fn region_scope() -> RegionScope {
    REGION_SCOPE.with(|c| c.set(c.get() + 1));
    RegionScope(())
}

impl Drop for RegionScope {
    fn drop(&mut self) {
        REGION_SCOPE.with(|c| {
            let n = c.get().saturating_sub(1);
            c.set(n);
            if n == 0 {
                LAST_REGION.with(|r| r.set(None));
            }
        });
    }
}

thread_local! {
    /// Reusable copy of title bytes for `with_title_bytes` (a fresh one per texture cost its
    /// allocation and page faults – as much as the detile of a video frame).
    pub(super) static TITLE_BYTES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A `TITLE_BYTES` buffer grown past this is let go after its read (a thread does not keep the
/// size of the largest texture it ever read)
pub(super) const TITLE_BYTES_KEPT: usize = 64 << 20;
const TITLE_BYTES_KEPT_PRESSURE: usize = 4 << 20;
const TITLE_BYTES_KEPT_WINE: usize = 8 << 20;
const TITLE_BYTES_KEPT_TIGHT_HOST: usize = 16 << 20;
const TITLE_BYTES_TIGHT_HOST_RAM: u64 = 17 << 30;

pub(super) const fn title_bytes_kept_cap_for(
    under_wine: bool,
    total_host_ram: Option<u64>,
    host_phys_low: bool,
    dmem: super::super::governor::Level,
) -> usize {
    if host_phys_low
        || matches!(
            dmem,
            super::super::governor::Level::Soft
                | super::super::governor::Level::Hard
                | super::super::governor::Level::Critical
        )
    {
        TITLE_BYTES_KEPT_PRESSURE
    } else if under_wine {
        TITLE_BYTES_KEPT_WINE
    } else if let Some(ram) = total_host_ram {
        if ram > 0 && ram <= TITLE_BYTES_TIGHT_HOST_RAM {
            TITLE_BYTES_KEPT_TIGHT_HOST
        } else {
            TITLE_BYTES_KEPT
        }
    } else {
        TITLE_BYTES_KEPT
    }
}

fn title_bytes_kept_cap() -> usize {
    title_bytes_kept_cap_for(
        crate::util::under_wine(),
        crate::ram_budget::total_physical(),
        super::super::vram::host_phys_low(),
        super::super::governor::level(),
    )
}

// The smallest cap cannot eject a buffer of this capacity. Avoid asking
// Windows for physical RAM and taking the residency lock on every small read.
#[inline]
fn drop_scratch(capacity: usize, cap: impl FnOnce() -> usize) -> bool {
    capacity > TITLE_BYTES_KEPT_PRESSURE && capacity > cap()
}

fn grow_scratch(buf: &mut Vec<u8>, len: usize) {
    // Sharing two read paths can alternate 3 and 4 MiB reads. A normal
    // doubling to 6 MiB would discard the buffer under pressure every time.
    let cap = buf.capacity();
    if len > cap {
        let next = cap.saturating_mul(2);
        for limit in [TITLE_BYTES_KEPT_PRESSURE, TITLE_BYTES_KEPT_WINE, TITLE_BYTES_KEPT_TIGHT_HOST, TITLE_BYTES_KEPT] {
            if len <= limit {
                if next > limit {
                    buf.reserve_exact(limit - buf.len());
                }
                break;
            }
        }
    }
    buf.resize(len, 0);
}

/// `f` of the title's `len` bytes at `at`: where they are in the coherent window (committed as a
/// whole, never decommitted), by the GPU's copy in a GPU_UPLOAD segment of a mixed driver window
/// (CPU reads of that video memory through the BAR are slow), else as `read_committed` reads
/// them, into a buffer reused on this thread – the title can decommit its other memory from
/// another thread at any moment, and a read in place then faults.
pub(in crate::hle::d3d12x) unsafe fn with_title_bytes<R>(at: usize, len: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_title_bytes_status(at, len, |b, _| f(b))
}

/// Reuse one per-thread copy for comparisons and uploads. Nested callbacks
/// get a separate temporary buffer, including the read status of that buffer.
pub(in crate::hle::d3d12x) unsafe fn with_title_bytes_status<R>(
    at: usize, len: usize, f: impl FnOnce(&[u8], bool) -> R,
) -> R {
    if let Some(bytes) = super::super::uma_driver::read_vram_bytes(at, len) {
        return f(&bytes, true);
    }
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len)) {
        return f(std::slice::from_raw_parts(at as *const u8, len), true);
    }
    TITLE_BYTES.with(|b| match b.try_borrow_mut() {
        Ok(mut buf) => {
            if buf.len() < len {
                grow_scratch(&mut buf, len);
            }
            // (`read_committed_into` writes every byte: what an earlier read left does not show
            // through a hole)
            let ok = read_committed_into(at, &mut buf[..len]);
            let r = f(&buf[..len], ok);
            if drop_scratch(buf.capacity(), title_bytes_kept_cap) {
                *buf = Vec::new();
            }
            r
        }
        Err(_) => {
            let mut buf = vec![0u8; len];
            let ok = read_committed_into(at, &mut buf);
            f(&buf, ok)
        }
    })
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod scratch_tests {
    use super::*;

    #[test]
    fn title_scratch_skips_only_irrelevant_pressure_queries() {
        use super::super::super::governor::Level::*;
        for wine in [false, true] {
            for ram in [None, Some(0), Some(16 << 30), Some(32 << 30)] {
                for low in [false, true] {
                    for level in [Green, Soft, Hard, Critical] {
                        let keep = title_bytes_kept_cap_for(wine, ram, low, level);
                        assert!(keep >= TITLE_BYTES_KEPT_PRESSURE);
                        for n in [0, 65536, 131072, TITLE_BYTES_KEPT_PRESSURE, keep, keep + 1] {
                            let mut calls = 0;
                            assert_eq!(drop_scratch(n, || { calls += 1; keep }), n > keep);
                            assert_eq!(calls, usize::from(n > TITLE_BYTES_KEPT_PRESSURE));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn title_scratch_growth_stays_inside_the_reuse_tier() {
        let mut buf = vec![0; 3 << 20];
        grow_scratch(&mut buf, 4 << 20);
        assert_eq!(buf.len(), TITLE_BYTES_KEPT_PRESSURE);
        assert!(!drop_scratch(buf.capacity(), || panic!("ordinary pressure cannot evict this buffer")));
    }

    #[test]
    fn title_scratch_reuses_storage_and_preserves_nested_status() {
        use super::super::super::texture_upload::read_with_status;
        let a = vec![0x51u8; 128 << 10];
        let b = vec![0xb8u8; 64 << 10];
        unsafe {
            let ptr = with_title_bytes(a.as_ptr() as usize, a.len(), |outer| {
                assert_eq!(outer, a.as_slice());
                assert_ne!(outer.as_ptr(), a.as_ptr());
                read_with_status(None, b.as_ptr() as usize, b.len(), |copy, ok| {
                    assert!(ok);
                    assert_ne!(copy.as_ptr(), outer.as_ptr());
                    assert_eq!(copy, b.as_slice());
                });
                // A wrapped extent is rejected before touching any source page.
                with_title_bytes_status(usize::MAX, 2, |copy, ok| {
                    assert!(!ok);
                    assert_eq!(copy, &[0, 0]);
                });
                assert_eq!(outer, a.as_slice());
                outer.as_ptr()
            });
            read_with_status(None, b.as_ptr() as usize, b.len(), |copy, ok| {
                assert!(ok);
                assert_eq!(copy.as_ptr(), ptr);
                assert_eq!(copy, b.as_slice());
                with_title_bytes(a.as_ptr() as usize, a.len(), |again| assert_eq!(again, a.as_slice()));
                assert_eq!(copy, b.as_slice());
            });
        }
    }
}

/// Whether the title's `len` bytes at `at`, as `with_title_bytes` reads them, are zeros: first a
/// page of them (what is not zero mostly shows at once), then 64 KiB at a time; from the first piece
/// that cannot be read on to the end of its region without a read. For a `region_scope`.
pub(in crate::hle::d3d12x) unsafe fn reads_as_zeros(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len) else { return true };
    let (mut p, mut piece) = (at, 0x1000);
    while p < end {
        let n = piece.min(end - p);
        #[cfg(test)]
        ZERO_READS.with(|r| r.set(r.get() + 1));
        if !with_title_bytes(p, n, texture_upload::bytes_all_zero) {
            return false;
        }
        p += n;
        piece = 0x1_0000;
        if let Some((from, to, false)) = LAST_REGION.with(|r| r.get()) {
            if (from..to).contains(&p) {
                p = to;
            }
        }
    }
    true
}

/// Every subresource (D3D12 order) of a texture from the title's memory at `va`.
#[cfg(test)]
pub(in crate::hle::d3d12x) unsafe fn subresources(va: usize, tex: &xg::Texture) -> Vec<Subresource> {
    subresources_in(va, tex, None)
}

/// Every subresource (D3D12 order) of a texture from the title's memory at `va`, read through
/// `pages` when it has a table of them.
pub(super) unsafe fn subresources_in(va: usize, tex: &xg::Texture, pages: Option<&texture_upload::PageMap>) -> Vec<Subresource> {
    let Some(tex) = tex.texels() else { return Vec::new() };
    let c = &tex.chain;
    let bpe = tex.bpe as usize;
    if tex.depth > 0 {
        return texture_upload::read(pages, va, tex.size() as usize, |mem| c.levels.iter().enumerate().map(|(i, l)| Subresource { depth: l.depth, rows: l.height, row_bytes: l.width * bpe, data: c.detile_volume(mem, i) }).collect());
    }
    let mut out = Vec::with_capacity(tex.array as usize * c.levels.len());
    for s in 0..tex.array as usize {
        texture_upload::read(pages, va + s * c.slice_bytes, c.slice_bytes, |slice| {
            for (i, l) in c.levels.iter().enumerate() {
                out.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * bpe, data: c.detile_level(slice, i, s) });
            }
        });
    }
    out
}
