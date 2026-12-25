//! Remembers which pages were readable, so that Windows isn't asked again for each constant buffer.
//!
//! A change that nobody reports isn't noticed, so a "yes" can be out of date. Use it only if the
//! bytes are read with `constant_ring::read_guest` then, which survives that. Never make a slice
//! from it.
use super::*;

const PAGE: usize = 4096;
const SLOTS: usize = 4096;

type Epoch = (u64, u64, u64);

thread_local! {
    /// By page number: the last page there and the epoch in which it was readable.
    static SEEN: std::cell::RefCell<Vec<(usize, Epoch)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Differs after each reported change of the memory map. A page watch leaves its pages readable.
fn epoch() -> Epoch {
    (
        crate::hle::kernelx::era32::map_epoch(),
        crate::hle::kernelx::memory_changes::now(),
        crate::hle::kernelx::residency_epoch(),
    )
}

/// As `readable_cpu_prefix`, but an answer of `len` can be one from before.
pub(super) unsafe fn readable(va: usize, len: usize) -> usize {
    let pages = match va.checked_add(len) {
        Some(end) if va >= 0x10000 && len != 0 => va / PAGE..end.div_ceil(PAGE),
        _ => 0..0,
    };
    let keep = (1..=SLOTS).contains(&pages.len());
    let now = epoch();
    if keep && SEEN.with_borrow(|s| !s.is_empty() && pages.clone().all(|p| s[p % SLOTS] == (p, now))) {
        memexport::before_cpu_read(va, len);
        return len;
    }
    let found = readable_cpu_prefix(va as *const c_void, len);
    if keep && found >= len && epoch() == now {
        SEEN.with_borrow_mut(|s| {
            s.resize(SLOTS, (0, now));
            for p in pages { s[p % SLOTS] = (p, now); }
        });
    }
    found
}

/// Copies `len` bytes of guest constants to the start of `out` and adds zeros up to a multiple of 16.
/// `out` only grows. False if not all of them can be read.
pub(super) unsafe fn read_constants(va: usize, len: usize, out: &mut Vec<u8>) -> bool {
    if readable(va, len) < len { return false; }
    let padded = len.next_multiple_of(16);
    if out.len() < padded { out.resize(padded, 0); }
    out[len..padded].fill(0);
    let out = &mut out[..len];
    // If the first copy fails, the answer was out of date.
    constant_ring::read_guest(va, out)
        || readable_cpu_prefix(va as *const c_void, len) >= len && constant_ring::read_guest(va, out)
}

/// Drops what an earlier test on this thread has seen, since tests free memory without a report.
#[cfg(test)]
pub(super) fn forget() {
    SEEN.with_borrow_mut(Vec::clear);
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS,
        PAGE_READONLY, PAGE_READWRITE,
    };

    /// `readable`, and whether Windows was asked.
    unsafe fn ask(va: usize, len: usize) -> (usize, bool) {
        PAGE_CHECKS.set(0);
        let found = readable(va, len).min(len);
        (found, PAGE_CHECKS.get() != 0)
    }

    /// Whether a second look finds the answer of the first one. Other tests change the epoch.
    unsafe fn remembers(va: usize, len: usize) -> bool {
        (0..1000).any(|_| {
            ask(va, len);
            ask(va, len) == (len, false)
        })
    }

    /// Without a report, as nobody else in the process would notice it.
    unsafe fn protect(va: usize, protection: u32) {
        let mut old = 0;
        assert_ne!(VirtualProtect(va as *const c_void, PAGE, protection, &mut old), 0);
    }

    #[test]
    fn asks_again_only_after_a_change_or_for_another_page() {
        let _watch = tex_watch::tests::lock();
        forget();
        unsafe {
            let base = VirtualAlloc(ptr::null(), (SLOTS + 2) * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert!(!VirtualAlloc(base as *const c_void, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            let second = base + PAGE;
            assert!(remembers(base, 2 * PAGE) && remembers(second - 16, 32) && remembers(second, 1));
            protect(base, PAGE_READONLY); // as a page watch does
            assert!(remembers(base, 2 * PAGE));

            // The title changes the memory map.
            for (protection, found) in [(PAGE_READWRITE, 32), (PAGE_NOACCESS, 16), (PAGE_READWRITE, 32)] {
                let mut old = 0;
                assert!(remembers(base, 16));
                assert_ne!(crate::hle::kernelx::VirtualProtect(second as *const c_void, PAGE, protection, &mut old), 0);
                assert_eq!(ask(second - 16, 32), (found, true));
            }

            // Only a full answer is kept.
            protect(second, PAGE_NOACCESS);
            assert_ne!(crate::hle::kernelx::VirtualProtect(base as *const c_void, PAGE, PAGE_READWRITE, &mut 0), 0);
            for _ in 0..3 { assert_eq!(ask(second - 16, 32), (16, true)); }
            protect(second, PAGE_READWRITE);
            assert_eq!(ask(second - 16, 32), (32, true));

            // Another page has the same place in the table.
            let far = base + SLOTS * PAGE;
            assert!(remembers(base, 16));
            assert_eq!(ask(far, 16), (0, true));
            assert!(!VirtualAlloc(far as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert_eq!(ask(far, 16), (16, true));
            assert_eq!(ask(base, 16), (16, true));
            assert_eq!(ask(0x1000, 16), (0, true));
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn an_answer_that_is_out_of_date_does_no_harm() {
        let _watch = tex_watch::tests::lock();
        forget();
        unsafe {
            let base = VirtualAlloc(ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let (second, va) = (base + PAGE, base + PAGE - 20);
            for i in 0..40 { *((va + i) as *mut u8) = i as u8 + 1; }
            let bytes: Vec<u8> = (1..=40).collect();
            let mut out = vec![0xEE; 64];
            assert!(read_constants(va, 40, &mut out));
            assert_eq!((&out[..40], &out[40..48], &out[48..]), (&bytes[..], &[0; 8][..], &[0xEE; 16][..]));
            assert!(read_constants(va, 3, &mut out) && out[..16] == [1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

            assert!(remembers(va, 40));
            protect(second, PAGE_NOACCESS);
            assert!(!read_constants(va, 40, &mut out) && read_constants(va, 20, &mut out));
            assert_eq!(out[..20], bytes[..20]);
            protect(second, PAGE_READWRITE);
            assert!(read_constants(va, 40, &mut out) && out[..40] == bytes);

            assert!(remembers(va, 40));
            assert_ne!(VirtualFree(second as *mut c_void, PAGE, MEM_DECOMMIT), 0);
            assert!(!read_constants(va, 40, &mut out));
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }
}
