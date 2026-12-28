//! Remembers which pages were readable, so that Windows isn't asked again for each constant buffer.
//!
//! A change that nobody reports isn't noticed, so a "yes" can be out of date. Use it only if the
//! bytes are read with `constant_ring::read_guest` then, which survives that. Never make a slice
//! from it.
use super::*;

const PAGE: usize = 4096;
const SLOTS: usize = 4096;
const LARGE_MIN_PAGES: usize = 257;
const LARGE_SLOTS: usize = 16;

type Epoch = (u64, u64, u64);

#[derive(Clone, Copy)]
struct LargeSpan {
    lo: usize,
    hi: usize,
    epoch: Epoch,
}

impl LargeSpan {
    const EMPTY: Self = Self { lo: 0, hi: 0, epoch: (0, 0, 0) };
}

struct LargeSpans {
    entries: [LargeSpan; LARGE_SLOTS],
    next: usize,
}

impl LargeSpans {
    const fn new() -> Self {
        Self { entries: [LargeSpan::EMPTY; LARGE_SLOTS], next: 0 }
    }

    fn contains(&self, lo: usize, hi: usize, now: Epoch) -> bool {
        self.entries.iter().any(|e| e.lo < e.hi && e.epoch == now && lo >= e.lo && hi <= e.hi)
    }

    fn insert(&mut self, lo: usize, hi: usize, now: Epoch) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.lo == lo && e.hi == hi) {
            e.epoch = now;
            return;
        }
        self.entries[self.next] = LargeSpan { lo, hi, epoch: now };
        self.next = (self.next + 1) % LARGE_SLOTS;
    }

    fn clear(&mut self) {
        self.entries = [LargeSpan::EMPTY; LARGE_SLOTS];
        self.next = 0;
    }
}

thread_local! {
    /// By page number: the last page there and the epoch in which it was readable.
    static SEEN: std::cell::RefCell<Vec<(usize, Epoch)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Separate round-robin cache for large full-positive spans so they do not alias or evict `SEEN`.
    static LARGE: std::cell::RefCell<LargeSpans> = const { std::cell::RefCell::new(LargeSpans::new()) };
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
    let large = keep && pages.len() >= LARGE_MIN_PAGES;
    let now = epoch();
    let hit = if large {
        LARGE.with_borrow(|l| l.contains(pages.start, pages.end, now))
    } else if keep {
        SEEN.with_borrow(|s| !s.is_empty() && pages.clone().all(|p| s[p % SLOTS] == (p, now)))
            || LARGE.with_borrow(|l| l.contains(pages.start, pages.end, now))
    } else {
        false
    };
    if hit {
        memexport::before_cpu_read(va, len);
        return len;
    }
    let found = readable_cpu_prefix(va as *const c_void, len);
    if keep && found >= len && epoch() == now {
        if large {
            LARGE.with_borrow_mut(|l| l.insert(pages.start, pages.end, now));
        } else {
            SEEN.with_borrow_mut(|s| {
                s.resize(SLOTS, (0, now));
                for p in pages { s[p % SLOTS] = (p, now); }
            });
        }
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
    LARGE.with_borrow_mut(LargeSpans::clear);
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

    #[test]
    fn large_span_cache_avoids_aliasing_and_preserves_small_slots() {
        let _watch = tex_watch::tests::lock();
        forget();
        unsafe {
            let span_pages = LARGE_MIN_PAGES;
            let span_len = span_pages * PAGE;
            let small_base = VirtualAlloc(ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(small_base, 0);
            let a = VirtualAlloc(ptr::null(), (span_pages + 1) * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            let b = VirtualAlloc(ptr::null(), span_pages * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert!(a != 0 && b != 0);
            assert!(!VirtualAlloc(a as *const c_void, span_len, MEM_COMMIT, PAGE_READWRITE).is_null());

            // Seed a small page in SEEN and verify large spans hit without evicting it.
            assert!(remembers(small_base, 16));
            assert!(remembers(a, span_len));
            assert!(remembers(b, span_len));
            assert_eq!(ask(small_base, 16), (16, false));
            assert_eq!(ask(a, span_len), (span_len, false));
            assert_eq!(ask(b, span_len), (span_len, false));

            // Small subranges inside a cached large span hit without re-checking Windows.
            assert_eq!(ask(a + PAGE, 64), (64, false));
            assert_eq!(ask(a + (span_pages - 1) * PAGE, PAGE), (PAGE, false));

            // Partial large prefix (trailing uncommitted page) is not admitted.
            let partial_len = (span_pages + 1) * PAGE;
            for _ in 0..3 { assert_eq!(ask(a, partial_len), (span_len, true)); }

            // Reported protection change invalidates cached large span.
            let mut old = 0;
            assert_ne!(crate::hle::kernelx::VirtualProtect(a as *const c_void, PAGE, PAGE_NOACCESS, &mut old), 0);
            assert_eq!(ask(a, span_len), (0, true));
            assert_ne!(crate::hle::kernelx::VirtualProtect(a as *const c_void, PAGE, PAGE_READWRITE, &mut old), 0);
            assert!(remembers(a, span_len));

            // Unreported decommit of a cached large span is still caught safely by read_constants.
            let mut out = vec![0xAAu8; 32];
            assert_ne!(VirtualFree((a + PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
            assert!(!read_constants(a + PAGE, 16, &mut out));

            assert_ne!(VirtualFree(small_base as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(a as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn large_span_round_robin_eviction_and_epoch_invalidation() {
        let mut cache = LargeSpans::new();
        let ep1 = (1, 1, 1);
        let ep2 = (1, 2, 1);
        for i in 0..LARGE_SLOTS {
            let lo = (i + 1) * 0x1_0000;
            cache.insert(lo, lo + 1024, ep1);
        }
        // All LARGE_SLOTS entries hit, including exact subranges, and boundaries miss.
        for i in 0..LARGE_SLOTS {
            let lo = (i + 1) * 0x1_0000;
            assert!(cache.contains(lo, lo + 1024, ep1));
            assert!(cache.contains(lo + 10, lo + 20, ep1));
            assert!(!cache.contains(lo - 1, lo + 10, ep1));
            assert!(!cache.contains(lo, lo + 1025, ep1));
            assert!(!cache.contains(lo, lo + 1024, ep2));
        }
        // Re-inserting an existing (lo, hi) refreshes epoch in place without evicting slot 0.
        let lo1 = 0x2_0000;
        cache.insert(lo1, lo1 + 1024, ep2);
        assert!(cache.contains(lo1, lo1 + 1024, ep2));
        assert!(cache.contains(0x1_0000, 0x1_0000 + 1024, ep1));
        // Inserting a new distinct span evicts slot 0 (round-robin).
        let extra = 0x99_0000;
        cache.insert(extra, extra + 512, ep1);
        assert!(!cache.contains(0x1_0000, 0x1_0000 + 1024, ep1));
        assert!(cache.contains(extra, extra + 512, ep1));
        cache.clear();
        assert!(!cache.contains(extra, extra + 512, ep1));
    }
}
