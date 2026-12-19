//! Optional capture sink. The existing scalar and AVX2 scanners still decide exactly
//! which chunks changed, and pass their original volatile snapshots to the sink.
use super::*;
use std::mem::MaybeUninit;

const _: () = assert!(CHUNKS == 64 && CHUNK == 64 && CHUNKS * CHUNK == PAGE);

pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_SPARSE_SCAN_MASK").is_ok_and(|s| s.trim() == "1"))
}

struct Page<'a> {
    base: usize,
    mask: u64,
    count: usize,
    bytes: &'a mut [MaybeUninit<u8>],
    hashes: &'a mut [MaybeUninit<u64>],
}

impl Page<'_> {
    #[inline(always)]
    fn begin_chunk(&mut self, addr: usize, hash: u64) -> *mut u8 {
        let bit = (addr - self.base) / CHUNK;
        debug_assert!(bit < CHUNKS && self.mask >> bit == 0);
        self.mask |= 1u64 << bit;
        let i = self.count;
        self.hashes[i].write(hash);
        self.count += 1;
        self.bytes[i * CHUNK..(i + 1) * CHUNK].as_mut_ptr().cast()
    }
}

impl ChunkEmit for Page<'_> {
    #[inline(always)]
    fn emit_scalar_chunk(&mut self, addr: usize, _words: [u64; 8], chunk: &[u8], hash: u64) {
        assert_eq!(chunk.len(), CHUNK);
        let dst = self.begin_chunk(addr, hash);
        // SAFETY: the scalar scanner supplies its own immutable local snapshot. One
        // uninitialized chunk in the capture vector belongs to this emission.
        unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst, CHUNK) };
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn emit_avx2_chunk(
        &mut self,
        addr: usize,
        v0: std::arch::x86_64::__m256i,
        v1: std::arch::x86_64::__m256i,
        hash: u64,
    ) {
        use std::arch::x86_64::*;
        let dst = self.begin_chunk(addr, hash);
        // SAFETY: the scanner already performed both volatile loads. These two
        // unaligned stores initialize exactly the 64 bytes reserved above.
        _mm256_storeu_si256(dst.cast(), v0);
        _mm256_storeu_si256(dst.add(32).cast(), v1);
    }
}

#[inline]
fn append_runs(runs: &mut Vec<(usize, usize)>, base: usize, mut mask: u64) {
    while mask != 0 {
        let first = mask.trailing_zeros();
        let count = (mask >> first).trailing_ones() as usize;
        push_run(runs, base + first as usize * CHUNK, count * CHUNK);
        // Carry through just this streak, even for a run ending at bit 63.
        mask &= mask.wrapping_add(1u64 << first);
    }
}

#[inline(always)]
fn capture_page(out: &mut ScanCapture, base: usize, scan: impl FnOnce(&mut Page<'_>)) -> bool {
    let n = out.bytes.len();
    let h = out.hashes.len();
    if out.bytes.capacity() - n < PAGE || out.hashes.capacity() - h < CHUNKS {
        return false;
    }
    let mut dst = Page {
        base,
        count: 0,
        mask: 0,
        bytes: &mut out.bytes.spare_capacity_mut()[..PAGE],
        hashes: &mut out.hashes.spare_capacity_mut()[..CHUNKS],
    };
    scan(&mut dst);
    let (mask, count) = (dst.mask, dst.count);
    debug_assert_eq!(count, mask.count_ones() as usize);
    if mask != 0 {
        // SAFETY: the scanner emitted in ascending chunk order into the first
        // count entries, each fully initialized. Neither vector can grow while
        // the page is borrowed. No lengths are published on a scanner panic.
        unsafe {
            out.bytes.set_len(n + count * CHUNK);
            out.hashes.set_len(h + count);
        }
        append_runs(&mut out.runs, base, mask);
    }
    true
}

#[inline]
unsafe fn scalar(slice: &[PageSlot], out: &mut ScanCapture) {
    for p in slice {
        let bytes = std::slice::from_raw_parts(p.cpu as *const u8, PAGE);
        let slot = &*p.slot;
        if !capture_page(out, p.win, |dst| {
            scan_page_chunks_scalar_with(bytes, p.win, slot, 0, CHUNKS, dst)
        }) {
            scan_page_chunks_scalar_with(bytes, p.win, slot, 0, CHUNKS, out);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(slice: &[PageSlot], out: &mut ScanCapture) {
    let hc = Avx2HashConsts::new();
    for (idx, p) in slice.iter().enumerate() {
        if let Some(next) = slice.get(idx + 1) {
            let np = next.cpu as *const i8;
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(np);
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(np.add(64));
        }
        let bytes = std::slice::from_raw_parts(p.cpu as *const u8, PAGE);
        let slot = &*p.slot;
        if !capture_page(out, p.win, |dst| unsafe {
            scan_page_chunks_avx2_with_consts(&hc, bytes, p.win, slot, 0, CHUNKS, dst)
        }) {
            scan_page_chunks_avx2_with_consts(&hc, bytes, p.win, slot, 0, CHUNKS, out);
        }
    }
}

/// Same pointer and lifetime requirements as scan_pages_impl. Only the emitter differs.
pub(super) unsafe fn scan(
    pages: &[PageSlot],
    out: &mut ScanCapture,
    scratch: &mut Vec<ScanCapture>,
) -> Option<super::super::super::worker_pool::Shares> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return scan_pages_by(pages, out, scratch, |slice, dst| unsafe {
            avx2(slice, dst)
        });
    }
    scan_pages_by(pages, out, scratch, |slice, dst| unsafe {
        scalar(slice, dst)
    })
}

#[cfg(all(test, feature = "t-d3d12x-sparse"))]
mod tests;
