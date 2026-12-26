//! Who holds the memory of UCL's own allocator (`UCL_HEAP_SITES=1`, default off).
//!
//! Every allocation of 64 KiB or more is followed, and one in 64 of the smaller ones, chosen by
//! its address so that its release is recognised without looking anything up. A followed one is
//! charged to the return addresses it was made from. Nothing here allocates or takes a lock.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed};

const BIG: usize = 64 << 10;
/// One in this many smaller allocations is followed, for all of them.
const SAMPLE: usize = 64;
const FRAMES: usize = 14;
const SITES: usize = 4096;
const HELD: usize = 1 << 17;
/// A slot whose allocation is gone (0: never used, where a search ends).
const GONE: usize = 1;

struct Site {
    key: AtomicU64,
    bytes: AtomicI64,
    count: AtomicI64,
    frames: [AtomicUsize; FRAMES],
}

struct Held {
    at: AtomicUsize,
    /// site index << 40 | bytes charged
    what: AtomicU64,
}

static ON: AtomicBool = AtomicBool::new(false);
static TABLE: [Site; SITES] = [const {
    Site { key: AtomicU64::new(0), bytes: AtomicI64::new(0), count: AtomicI64::new(0), frames: [const { AtomicUsize::new(0) }; FRAMES] }
}; SITES];
static ALLOCATIONS: [Held; HELD] = [const { Held { at: AtomicUsize::new(0), what: AtomicU64::new(0) } }; HELD];
/// 64 cache-line-aligned stripes tracking live bytes in UCL's global allocator unconditionally
/// (even when `UCL_HEAP_SITES=1` backtrace sampling is off).
#[repr(align(64))]
struct LiveStripe(AtomicI64);

struct LiveCounter([LiveStripe; 64]);

impl LiveCounter {
    const fn new() -> Self {
        Self([const { LiveStripe(AtomicI64::new(0)) }; 64])
    }

    #[inline]
    fn stripe(&self, at: usize) -> &AtomicI64 {
        &self.0[(at >> 12) & 63].0
    }

    #[inline]
    fn add(&self, at: usize, bytes: usize) {
        self.stripe(at).fetch_add(bytes as i64, Relaxed);
    }

    #[inline]
    fn sub(&self, at: usize, bytes: usize) {
        self.stripe(at).fetch_sub(bytes as i64, Relaxed);
    }

    #[inline]
    fn live_bytes(&self) -> u64 {
        self.0.iter().map(|s| s.0.load(Relaxed)).sum::<i64>().max(0) as u64
    }
}

static LIVE_COUNTER: LiveCounter = LiveCounter::new();
static NOT_FOLLOWED: AtomicU64 = AtomicU64::new(0);

/// Approximate live bytes currently held in UCL's global allocator (lock-free, zero allocation).
#[inline]
pub fn live_bytes() -> u64 {
    LIVE_COUNTER.live_bytes()
}

pub fn start() {
    ON.store(true, Relaxed);
}

#[inline]
fn mix(x: usize) -> usize {
    let h = (x as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h ^ (h >> 29)) as usize
}

/// The bytes an allocation stands for, 0 when it is not followed.
#[inline]
fn weight(at: usize, bytes: usize) -> usize {
    if bytes >= BIG {
        bytes
    } else if (mix(at) >> 20) % SAMPLE == 0 {
        bytes * SAMPLE
    } else {
        0
    }
}

#[inline]
pub fn made(at: *mut u8, bytes: usize) {
    if at.is_null() {
        return;
    }
    LIVE_COUNTER.add(at as usize, bytes);
    if ON.load(Relaxed) {
        let w = weight(at as usize, bytes);
        if w != 0 {
            follow(at as usize, w);
        }
    }
}

/// Before the memory goes back: afterwards another thread may be given the same address.
#[inline]
pub fn gone(at: *mut u8, bytes: usize) {
    if at.is_null() {
        return;
    }
    LIVE_COUNTER.sub(at as usize, bytes);
    if ON.load(Relaxed) && weight(at as usize, bytes) != 0 {
        leave(at as usize);
    }
}

#[cold]
#[inline(never)]
fn follow(at: usize, w: usize) {
    let mut frames = [std::ptr::null_mut(); FRAMES];
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(2, FRAMES as u32, frames.as_mut_ptr(), std::ptr::null_mut())
    } as usize;
    let key = frames[..n].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &f| (h ^ f as u64).wrapping_mul(0x0100_0000_01b3)) | 1;
    let Some(site) = (0..64).map(|i| (key as usize ^ (key >> 32) as usize).wrapping_add(i) % SITES).find(|&i| {
        match TABLE[i].key.compare_exchange(0, key, Relaxed, Relaxed) {
            Ok(_) => {
                for (to, &f) in TABLE[i].frames.iter().zip(&frames[..n]) {
                    to.store(f as usize, Relaxed);
                }
                true
            }
            Err(k) => k == key,
        }
    }) else {
        NOT_FOLLOWED.fetch_add(w as u64, Relaxed);
        return;
    };
    for i in 0..256 {
        let slot = &ALLOCATIONS[mix(at).wrapping_add(i) % HELD];
        let was = slot.at.load(Relaxed);
        if was <= GONE && slot.at.compare_exchange(was, at, Relaxed, Relaxed).is_ok() {
            slot.what.store((site as u64) << 40 | w as u64 & ((1 << 40) - 1), Relaxed);
            TABLE[site].bytes.fetch_add(w as i64, Relaxed);
            TABLE[site].count.fetch_add(1, Relaxed);
            return;
        }
    }
    NOT_FOLLOWED.fetch_add(w as u64, Relaxed);
}

#[cold]
#[inline(never)]
fn leave(at: usize) {
    for i in 0..256 {
        let slot = &ALLOCATIONS[mix(at).wrapping_add(i) % HELD];
        let was = slot.at.load(Relaxed);
        if was == 0 {
            return;
        }
        if was == at {
            let what = slot.what.load(Relaxed);
            slot.at.store(GONE, Relaxed);
            let site = &TABLE[(what >> 40) as usize];
            site.bytes.fetch_sub((what & ((1 << 40) - 1)) as i64, Relaxed);
            site.count.fetch_sub(1, Relaxed);
            return;
        }
    }
}

/// The `most` places that hold the most, each with its return addresses as module+offset.
pub fn lines(most: usize) -> Vec<String> {
    if !ON.load(Relaxed) {
        return Vec::new();
    }
    let mut top: Vec<(i64, usize)> = (0..SITES).map(|i| (TABLE[i].bytes.load(Relaxed), i)).filter(|t| t.0 >= 1 << 20).collect();
    top.sort_unstable_by(|a, b| b.cmp(a));
    let mut out = vec![format!(
        "heap sites: {} MB live in UCL's allocator; {} places hold 1 MB or more, {} MB together; {} MB were not followed",
        live_bytes() >> 20,
        top.len(),
        top.iter().map(|t| t.0).sum::<i64>() >> 20,
        NOT_FOLLOWED.load(Relaxed) >> 20,
    )];
    for (n, &(bytes, i)) in top.iter().take(most).enumerate() {
        let mut line = format!("heap site #{}: {} MB in {} followed allocations, from", n + 1, bytes >> 20, TABLE[i].count.load(Relaxed));
        for f in TABLE[i].frames.iter().map(|f| f.load(Relaxed)).filter(|&f| f != 0) {
            let mut named = false;
            super::module_of(f, &mut |base, _| {
                line.push_str(&format!(" +{:x}", f - base));
                named = true;
            });
            if !named {
                line.push_str(&format!(" {f:#x}"));
            }
        }
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_followed_allocation_is_charged_to_its_place_until_it_goes() {
        let (a, b) = (0x7000_0000_1000usize, 0x7000_0900_0000usize);
        let sum = || TABLE.iter().map(|s| s.bytes.load(Relaxed)).sum::<i64>();
        let before = sum();
        follow(a, 5 << 20);
        follow(b, 3 << 20);
        assert_eq!(sum() - before, 8 << 20);
        leave(a);
        assert_eq!(sum() - before, 3 << 20);
        leave(a);
        assert_eq!(sum() - before, 3 << 20, "a second release changes nothing");
        follow(a, 1 << 20);
        leave(b);
        assert_eq!(sum() - before, 1 << 20, "a slot is used again");
        leave(a);
        assert_eq!(sum(), before);
    }

    #[test]
    fn small_allocations_stand_for_all_of_them() {
        assert_eq!(weight(0x1000, BIG), BIG);
        let n = 200_000usize;
        let seen: usize = (0..n).map(|i| weight(0x10_0000_0000 + i * 48, 48)).sum();
        let real = n * 48;
        assert!(seen > real * 8 / 10 && seen < real * 12 / 10, "{seen} for {real}");
    }

    #[test]
    fn live_bytes_tracks_unconditionally_even_when_sampling_off() {
        let counter = LiveCounter::new();
        let p1 = 0x2000_0000_1000usize;
        let p2 = 0x2000_0000_2000usize;
        assert_eq!(counter.live_bytes(), 0);
        counter.add(p1, 1024);
        counter.add(p2, 2048);
        assert_eq!(counter.live_bytes(), 3072);
        counter.sub(p1, 1024);
        assert_eq!(counter.live_bytes(), 2048);
        counter.sub(p2, 2048);
        assert_eq!(counter.live_bytes(), 0);
        // Saturates at zero on unmatched release across stripes.
        counter.sub(p1, 512);
        assert_eq!(counter.live_bytes(), 0);
    }
}
