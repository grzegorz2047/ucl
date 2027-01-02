//! Chunk hashing, dirty-page scanning, upload staging ring/slots, zero clears, scatter uploads, and upload wait tickets.

use super::*;

pub(super) struct UploadSlot {
    pub(super) alloc: ID3D12CommandAllocator,
    pub(super) list: ID3D12GraphicsCommandList,
    pub(super) fence_val: u64,
    /// `UCL_DRIVER_REMOVAL_DUMP`: what the open list holds, for the submit ring (empty when off)
    pub(super) tally: super::super::sparse_submit_ring::Tally,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SubmitResult {
    Submitted,
    NotSubmitted,
    Unordered,
}

pub(super) enum UploadStep {
    Done(PreparationOutcome),
    Wait(WaitTicket),
}

pub(super) enum BeginSlot {
    Ready(usize),
    Wait(WaitTicket),
    RetryRequired,
}

#[derive(Clone, Copy)]
pub(super) enum WaitKind {
    Slot { index: usize, next_slot: usize, fence: u64 },
    Ring { front: (u64, u64), write: u64, submitted: u64, free: u64 },
}

pub(super) struct WaitTicket {
    pub(super) state_generation: u64,
    pub(super) mapping_epoch: u64,
    pub(super) dev: ID3D12Device,
    pub(super) fence: ID3D12Fence,
    pub(super) target: u64,
    pub(super) kind: WaitKind,
}

impl Drop for UploadSlot {
    fn drop(&mut self) {
        super::super::submit_markers::forget_list(self.list.as_raw());
    }
}

const K0: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_P: [u32; 4] = [0x9E37_79B1, 0x85EB_CA77, 0xC2B2_AE3D, 0x27D4_EB2F];
const HASH_S: [u32; 4] = [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];

#[inline(always)]
const fn hash_lane(a: u64, b: u64, i: usize) -> u64 {
    let m0 = (((a as u32) ^ HASH_S[i]) as u64).wrapping_mul(HASH_P[i] as u64);
    let m1 = ((((a >> 32) as u32) ^ HASH_S[(i + 1) & 3]) as u64).wrapping_mul(HASH_P[(i + 1) & 3] as u64);
    let m2 = (((b as u32) ^ HASH_S[(i + 2) & 3]) as u64).wrapping_mul(HASH_P[(i + 2) & 3] as u64);
    let m3 = ((((b >> 32) as u32) ^ HASH_S[(i + 3) & 3]) as u64).wrapping_mul(HASH_P[(i + 3) & 3] as u64);
    (m0 ^ m1.rotate_left(32)).wrapping_add(m2 ^ m3.rotate_left(32))
}

/// 4-lane 32×32→64 odd-prime hash over 8 `u64` words (64 bytes), bit-for-bit identical to
/// vectorized AVX2 `hash_m256_pair` (`_mm256_mul_epu32`).
#[inline(always)]
const fn hash_words(w: [u64; 8]) -> u64 {
    let acc0 = hash_lane(w[0], w[4], 0);
    let acc1 = hash_lane(w[1], w[5], 1);
    let acc2 = hash_lane(w[2], w[6], 2);
    let acc3 = hash_lane(w[3], w[7], 3);
    let a = acc0.wrapping_add(acc2.rotate_left(17));
    let b = acc1.wrapping_add(acc3.rotate_left(17));
    let h = (a ^ b.rotate_left(29)).wrapping_mul(K0);
    h ^ (h >> 32)
}

pub(super) const ZERO_HASH: u64 = hash_words([0; 8]);
pub(super) const ZERO_HASHES: [u64; CHUNKS] = [ZERO_HASH; CHUNKS];

#[inline(always)]
fn read_chunk_words(c: &[u8]) -> [u64; 8] {
    debug_assert_eq!(c.len(), CHUNK);
    let p = c.as_ptr() as *const [u8; 8];
    unsafe {
        [
            u64::from_le_bytes(p.add(0).read_unaligned()),
            u64::from_le_bytes(p.add(1).read_unaligned()),
            u64::from_le_bytes(p.add(2).read_unaligned()),
            u64::from_le_bytes(p.add(3).read_unaligned()),
            u64::from_le_bytes(p.add(4).read_unaligned()),
            u64::from_le_bytes(p.add(5).read_unaligned()),
            u64::from_le_bytes(p.add(6).read_unaligned()),
            u64::from_le_bytes(p.add(7).read_unaligned()),
        ]
    }
}

/// hash of 64 bytes
#[inline(always)]
pub(super) fn chunk_hash(c: &[u8]) -> u64 {
    hash_words(read_chunk_words(c))
}

#[inline(always)]
pub(super) fn push_run(out: &mut Vec<(usize, usize)>, addr: usize, len: usize) {
    match out.last_mut() {
        Some(last) if last.0 + last.1 == addr => last.1 += len,
        _ => out.push((addr, len)),
    }
}

/// Hoisted AVX2 `_mm256_mul_epu32` hash constants so tight per-chunk loops load `HASH_P`/`HASH_S`
/// into YMM registers once per page/span instead of rebuilding 8 vector constants on every chunk.
#[cfg(target_arch = "x86_64")]
struct Avx2HashConsts {
    p0: std::arch::x86_64::__m256i,
    p1: std::arch::x86_64::__m256i,
    p2: std::arch::x86_64::__m256i,
    p3: std::arch::x86_64::__m256i,
    s0: std::arch::x86_64::__m256i,
    s1: std::arch::x86_64::__m256i,
    s2: std::arch::x86_64::__m256i,
    s3: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl Avx2HashConsts {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn new() -> Self {
        use std::arch::x86_64::*;
        Self {
            p0: _mm256_setr_epi32(HASH_P[0] as i32, 0, HASH_P[1] as i32, 0, HASH_P[2] as i32, 0, HASH_P[3] as i32, 0),
            p1: _mm256_setr_epi32(HASH_P[1] as i32, 0, HASH_P[2] as i32, 0, HASH_P[3] as i32, 0, HASH_P[0] as i32, 0),
            p2: _mm256_setr_epi32(HASH_P[2] as i32, 0, HASH_P[3] as i32, 0, HASH_P[0] as i32, 0, HASH_P[1] as i32, 0),
            p3: _mm256_setr_epi32(HASH_P[3] as i32, 0, HASH_P[0] as i32, 0, HASH_P[1] as i32, 0, HASH_P[2] as i32, 0),
            s0: _mm256_setr_epi32(HASH_S[0] as i32, 0, HASH_S[1] as i32, 0, HASH_S[2] as i32, 0, HASH_S[3] as i32, 0),
            s1: _mm256_setr_epi32(HASH_S[1] as i32, 0, HASH_S[2] as i32, 0, HASH_S[3] as i32, 0, HASH_S[0] as i32, 0),
            s2: _mm256_setr_epi32(HASH_S[2] as i32, 0, HASH_S[3] as i32, 0, HASH_S[0] as i32, 0, HASH_S[1] as i32, 0),
            s3: _mm256_setr_epi32(HASH_S[3] as i32, 0, HASH_S[0] as i32, 0, HASH_S[1] as i32, 0, HASH_S[2] as i32, 0),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hash_pair(
        &self,
        v0: std::arch::x86_64::__m256i,
        v1: std::arch::x86_64::__m256i,
    ) -> u64 {
        use std::arch::x86_64::*;
        let m0 = _mm256_mul_epu32(_mm256_xor_si256(v0, self.s0), self.p0);
        let m1 = _mm256_mul_epu32(_mm256_xor_si256(_mm256_srli_epi64::<32>(v0), self.s1), self.p1);
        let m2 = _mm256_mul_epu32(_mm256_xor_si256(v1, self.s2), self.p2);
        let m3 = _mm256_mul_epu32(_mm256_xor_si256(_mm256_srli_epi64::<32>(v1), self.s3), self.p3);

        let acc = _mm256_add_epi64(
            _mm256_xor_si256(m0, _mm256_shuffle_epi32::<0xB1>(m1)),
            _mm256_xor_si256(m2, _mm256_shuffle_epi32::<0xB1>(m3)),
        );
        let lo128 = _mm256_castsi256_si128(acc);
        let hi128 = _mm256_extracti128_si256::<1>(acc);
        let hi_rot = _mm_xor_si128(_mm_slli_epi64::<17>(hi128), _mm_srli_epi64::<47>(hi128));
        let f128 = _mm_add_epi64(lo128, hi_rot);
        let a = _mm_cvtsi128_si64(f128) as u64;
        let b = _mm_extract_epi64::<1>(f128) as u64;
        let h = (a ^ b.rotate_left(29)).wrapping_mul(K0);
        h ^ (h >> 32)
    }
}

/// Vectorized 4-lane AVX2 `_mm256_mul_epu32` hash over two 256-bit registers (64 bytes),
/// keeping the entire mix in YMM registers with only 2 GPR extractions and bit-for-bit parity
/// with scalar `hash_words`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hash_m256_pair(v0: std::arch::x86_64::__m256i, v1: std::arch::x86_64::__m256i) -> u64 {
    Avx2HashConsts::new().hash_pair(v0, v1)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LandOutcome {
    pub(super) wrote_page: bool,
    pub(super) updated_sent: bool,
}

#[inline]
fn land_partial_chunk(
    slot: &mut Option<Box<[u64; CHUNKS]>>,
    page: &mut [u8],
    chunk: usize,
    offset: usize,
    copy_end: usize,
    src_slice: &[u8],
    gpu_written: bool,
) -> LandOutcome {
    if &page[offset..copy_end] == src_slice {
        return LandOutcome::default();
    }
    let chunk_start = chunk * CHUNK;
    let expected = slot.as_deref().map_or(ZERO_HASH, |s| s[chunk]);
    if chunk_hash(&page[chunk_start..chunk_start + CHUNK]) == expected {
        page[offset..copy_end].copy_from_slice(src_slice);
        let new_hash = chunk_hash(&page[chunk_start..chunk_start + CHUNK]);
        if new_hash != ZERO_HASH || slot.is_some() {
            slot.get_or_insert_with(|| Box::new(ZERO_HASHES))[chunk] = new_hash;
        }
        LandOutcome { wrote_page: true, updated_sent: true }
    } else if gpu_written {
        page[offset..copy_end].copy_from_slice(src_slice);
        LandOutcome { wrote_page: true, updated_sent: false }
    } else {
        LandOutcome::default()
    }
}

/// Scalar implementation of `land_page`: skips writing unchanged chunks (avoiding `MEM_WRITE_WATCH`
/// page dirtying, rehashing, and `Box<[u64; CHUNKS]>` allocation on unchanged zero pages). On a
/// full 64-byte chunk with `gpu_written == true`, both GPU and CPU end up holding `src`, so `sent`
/// is synced to `hash(src)` even when the write itself was equality-skipped (preserving A->B->A
/// coherence without re-dirtying `MEM_WRITE_WATCH`).
#[inline]
pub(super) fn land_page_scalar(
    slot: &mut Option<Box<[u64; CHUNKS]>>,
    page: &mut [u8],
    at: usize,
    src: &[u8],
    gpu_written: bool,
) -> LandOutcome {
    debug_assert_eq!(page.len(), PAGE);
    debug_assert!(at + src.len() <= page.len());
    let end = at + src.len();
    let mut offset = at;
    let mut outcome = LandOutcome::default();
    while offset < end {
        let chunk = offset / CHUNK;
        let chunk_start = chunk * CHUNK;
        let copy_end = ((chunk + 1) * CHUNK).min(end);
        let source = offset - at;
        let src_slice = &src[source..source + copy_end - offset];
        if offset == chunk_start && copy_end == chunk_start + CHUNK {
            let dst_chunk = &mut page[chunk_start..chunk_start + CHUNK];
            if dst_chunk == src_slice {
                if gpu_written {
                    let w = read_chunk_words(src_slice);
                    let is_zero = (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0;
                    if !(is_zero && slot.is_none()) {
                        let new_hash = if is_zero { ZERO_HASH } else { hash_words(w) };
                        let expected = slot.as_deref().map_or(ZERO_HASH, |s| s[chunk]);
                        if new_hash != expected {
                            slot.get_or_insert_with(|| Box::new(ZERO_HASHES))[chunk] = new_hash;
                            outcome.updated_sent = true;
                        }
                    }
                }
                offset = copy_end;
                continue;
            }
            let should_land = gpu_written || {
                let expected = slot.as_deref().map_or(ZERO_HASH, |s| s[chunk]);
                chunk_hash(dst_chunk) == expected
            };
            if should_land {
                dst_chunk.copy_from_slice(src_slice);
                let new_hash = chunk_hash(src_slice);
                if new_hash != ZERO_HASH || slot.is_some() {
                    slot.get_or_insert_with(|| Box::new(ZERO_HASHES))[chunk] = new_hash;
                }
                outcome.wrote_page = true;
                outcome.updated_sent = true;
            }
        } else {
            let part = land_partial_chunk(slot, page, chunk, offset, copy_end, src_slice, gpu_written);
            outcome.wrote_page |= part.wrote_page;
            outcome.updated_sent |= part.updated_sent;
        }
        offset = copy_end;
    }
    outcome
}

/// AVX2 fast path for `land_page`: compares full 64-byte chunks with `vpxor`+`vpor`+`vptest` and
/// skips unchanged chunks without touching `page` (preventing spurious `MEM_WRITE_WATCH` dirtying),
/// without hashing on `!gpu_written` / zero pages, and without allocating `sent` on all-zero pages.
/// On a full 64-byte chunk with `gpu_written == true`, `sent[chunk]` is synced to `hash(src)` in
/// both the equality-skip and overwrite branches to preserve A->B->A coherence.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn land_page_avx2(
    slot: &mut Option<Box<[u64; CHUNKS]>>,
    page: &mut [u8],
    at: usize,
    src: &[u8],
    gpu_written: bool,
) -> LandOutcome {
    use std::arch::x86_64::*;
    debug_assert_eq!(page.len(), PAGE);
    debug_assert!(at + src.len() <= page.len());
    let end = at + src.len();
    let mut offset = at;
    let mut outcome = LandOutcome::default();
    let page_ptr = page.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let hc = Avx2HashConsts::new();
    while offset < end {
        let chunk = offset / CHUNK;
        let chunk_start = chunk * CHUNK;
        let copy_end = ((chunk + 1) * CHUNK).min(end);
        let source = offset - at;
        if offset == chunk_start && copy_end == chunk_start + CHUNK {
            let pp = page_ptr.add(chunk_start);
            let sp = src_ptr.add(source);
            let p0 = _mm256_loadu_si256(pp.cast::<__m256i>());
            let p1 = _mm256_loadu_si256(pp.add(32).cast::<__m256i>());
            let s0 = _mm256_loadu_si256(sp.cast::<__m256i>());
            let s1 = _mm256_loadu_si256(sp.add(32).cast::<__m256i>());
            let diff = _mm256_or_si256(_mm256_xor_si256(p0, s0), _mm256_xor_si256(p1, s1));
            if _mm256_testz_si256(diff, diff) != 0 {
                if gpu_written {
                    let sz = _mm256_or_si256(s0, s1);
                    let is_zero = _mm256_testz_si256(sz, sz) != 0;
                    if !(is_zero && slot.is_none()) {
                        let new_hash = if is_zero { ZERO_HASH } else { hc.hash_pair(s0, s1) };
                        let expected = slot.as_deref().map_or(ZERO_HASH, |s| s[chunk]);
                        if new_hash != expected {
                            slot.get_or_insert_with(|| Box::new(ZERO_HASHES))[chunk] = new_hash;
                            outcome.updated_sent = true;
                        }
                    }
                }
                offset = copy_end;
                continue;
            }
            let should_land = gpu_written || {
                let expected = slot.as_deref().map_or(ZERO_HASH, |s| s[chunk]);
                if expected == ZERO_HASH {
                    let pz = _mm256_or_si256(p0, p1);
                    _mm256_testz_si256(pz, pz) != 0 || hc.hash_pair(p0, p1) == ZERO_HASH
                } else {
                    hc.hash_pair(p0, p1) == expected
                }
            };
            if should_land {
                _mm256_storeu_si256(pp.cast::<__m256i>(), s0);
                _mm256_storeu_si256(pp.add(32).cast::<__m256i>(), s1);
                let sz = _mm256_or_si256(s0, s1);
                let new_hash = if _mm256_testz_si256(sz, sz) != 0 { ZERO_HASH } else { hc.hash_pair(s0, s1) };
                if new_hash != ZERO_HASH || slot.is_some() {
                    slot.get_or_insert_with(|| Box::new(ZERO_HASHES))[chunk] = new_hash;
                }
                outcome.wrote_page = true;
                outcome.updated_sent = true;
            }
        } else {
            let part = land_partial_chunk(
                slot,
                page,
                chunk,
                offset,
                copy_end,
                &src[source..source + copy_end - offset],
                gpu_written,
            );
            outcome.wrote_page |= part.wrote_page;
            outcome.updated_sent |= part.updated_sent;
        }
        offset = copy_end;
    }
    outcome
}

/// Land GPU bytes in one CPU page with caller-hoisted AVX2 detection.
#[inline]
pub(super) fn land_page_fast(
    slot: &mut Option<Box<[u64; CHUNKS]>>,
    page: &mut [u8],
    at: usize,
    src: &[u8],
    gpu_written: bool,
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) -> LandOutcome {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: AVX2 support verified by caller.
        return unsafe { land_page_avx2(slot, page, at, src, gpu_written) };
    }
    land_page_scalar(slot, page, at, src, gpu_written)
}

/// Land GPU bytes in one CPU page, 64-byte chunk by chunk. A chunk still matching `sent` has
/// no newer CPU write and may be replaced; a changed chunk keeps its CPU bytes and its old hash,
/// so the next write-watch look uploads it. With `gpu_written`, `src` is bytes the GPU's own
/// commands wrote: they land in a changed chunk too (on a partial chunk the CPU wrote other bytes
/// of it, such as the cells a wait before the write watched, so its old hash still makes the next
/// look upload the merged chunk; on a full 64-byte chunk both GPU and CPU hold `src`, so `sent`
/// is synced to `hash(src)` even when the write is equality-skipped). Unchanged chunks where
/// `page` already equals `src` are skipped without writing to `page` so `MEM_WRITE_WATCH` is not
/// spuriously dirtied. The hash check and copy are not atomic against a concurrent CPU store:
/// callers rely on the title's fence discipline to exclude stores to the same bytes while its
/// synchronous copy-back lands. Whether it wrote any (`State::own_pages`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn land_page(slot: &mut Option<Box<[u64; CHUNKS]>>, page: &mut [u8], at: usize, src: &[u8], gpu_written: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    land_page_fast(
        slot,
        page,
        at,
        src,
        gpu_written,
        #[cfg(target_arch = "x86_64")]
        use_avx2,
    )
    .wrote_page
}

/// `State::own_pages` keeps this many pages at most (a look's worth)
pub(super) const OWN_PAGES_MAX: usize = 1 << 16;

thread_local! {
    /// `UCL_LOOK_STATS=2`: the next `before_execute` on this thread follows a look (`note_look`)
    pub(super) static LOOKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The submit about to call `before_execute` on this thread looked for CPU writes
/// (`UCL_LOOK_STATS=2`): UCL's own writes since the look before are counted against it.
pub(in crate::hle::d3d12x) fn note_look() {
    LOOKED.with(|l| l.set(true));
}

/// Contiguous chunk hash run generated by `copy_and_hash_job_runs_*`: covers
/// `count` consecutive 64-byte chunks starting at aligned `at`, stored contiguously at
/// `hashes[start..start + count]` (8 bytes per chunk, half the scratch bandwidth of `HashUpdate`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct HashRun {
    pub(super) at: usize,
    pub(super) start: usize,
    pub(super) count: usize,
}

/// Per-piece contiguous run + flat hash storage reused across submits inside `CopyHashScratch::outs`.
#[derive(Default)]
pub(super) struct PieceHashes {
    runs: Vec<HashRun>,
    hashes: Vec<u64>,
}

impl PieceHashes {
    fn clear(&mut self) {
        self.runs.clear();
        self.hashes.clear();
    }

    #[cfg(test)]
    fn push_updates(&self, out: &mut Vec<HashUpdate>) {
        out.reserve(self.hashes.len());
        for &r in &self.runs {
            for (i, &hash) in self.hashes[r.start..r.start + r.count].iter().enumerate() {
                out.push(HashUpdate { at: r.at + i * CHUNK, hash });
            }
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct HashUpdate {
    pub(super) at: usize,
    pub(super) hash: u64,
}

#[cfg(test)]
pub(super) const MAX_BATCH_HASH_UPDATES: usize = STAGING / CHUNK;

/// Lightweight open dirty batch cursor used on the hot upload path where unpublished chunk hashes
/// live directly inside reusable `CopyHashScratch::outs` slices (zero per-submit `Vec` alloc/copy).
#[derive(Clone, Copy)]
struct OpenDirtyBatch {
    slot: usize,
    ring_start: u64,
}

/// One synchronously-recorded dirty upload batch (test harness & rollback-point verifier).
#[cfg(test)]
pub(super) struct PreparedDirtyBatch {
    pub(super) slot: usize,
    pub(super) ring_start: u64,
    pub(super) updates: Vec<HashUpdate>,
}

#[cfg(test)]
impl PreparedDirtyBatch {
    pub(super) fn new(slot: usize, ring_start: u64) -> Self {
        Self { slot, ring_start, updates: Vec::new() }
    }

    pub(super) fn reopen(mut self, slot: usize, ring_start: u64) -> Self {
        debug_assert!(self.updates.is_empty());
        self.slot = slot;
        self.ring_start = ring_start;
        self
    }

    pub(super) fn hash_plan_would_overflow(&self, bytes: usize) -> bool {
        batch_hash_plan_would_overflow(self.updates.len(), bytes)
    }

    pub(super) fn append_hashes(&mut self, at: usize, bytes: &[u8]) {
        append_hash_updates(at, bytes, &mut self.updates);
    }

    pub(super) fn clear_after_submit(&mut self) {
        self.updates.clear();
    }
}

#[cfg(test)]
pub(super) fn batch_hash_plan_would_overflow(current: usize, bytes: usize) -> bool {
    bytes / CHUNK > MAX_BATCH_HASH_UPDATES.saturating_sub(current)
}

/// Chunk sink for `scan_page_chunks_*_with`: allows run-only collection (`Vec<(usize, usize)>`)
/// and single-pass volatile byte+hash snapshot (`ScanCapture`) to share the exact same scanner logic.
pub(super) trait ChunkEmit {
    fn emit_scalar_chunk(&mut self, addr: usize, words: [u64; 8], chunk: &[u8], hash: u64);
    #[cfg(target_arch = "x86_64")]
    unsafe fn emit_avx2_chunk(
        &mut self,
        addr: usize,
        v0: std::arch::x86_64::__m256i,
        v1: std::arch::x86_64::__m256i,
        hash: u64,
    );
}

impl ChunkEmit for Vec<(usize, usize)> {
    #[inline(always)]
    fn emit_scalar_chunk(&mut self, addr: usize, _words: [u64; 8], _chunk: &[u8], _hash: u64) {
        push_run(self, addr, CHUNK);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn emit_avx2_chunk(
        &mut self,
        addr: usize,
        _v0: std::arch::x86_64::__m256i,
        _v1: std::arch::x86_64::__m256i,
        _hash: u64,
    ) {
        push_run(self, addr, CHUNK);
    }
}

/// Maximum dirty pages per submit allowed on the single-pass `ScanCapture` path (2,048 × 4 KiB
/// = 8 MiB). Larger dense bursts fall back to the zero-copy non-capturing scan + `upload_dirty` so
/// dense 128 MiB bursts never allocate ~288 MiB of host capture snapshots.
pub(super) const SCAN_CAPTURE_MAX_PAGES: usize = 2048;
/// Hard ceiling on total persistent host capacity retained across `UploadScratch::scan_captured`
/// plus all `scan_cap_outs` worker scratch buffers between submits.
pub(super) const MAX_RETAINED_CAPTURE_BYTES: usize = 4 << 20;
const MAX_MAIN_CAPTURE_BYTES: usize = 2 << 20;
const KEEP_MAIN_CAPTURE_BYTES: usize = 1 << 20;
const MAX_RETAINED_CAPTURE_WORKERS: usize = 32;

/// Sentinel piece index indicating captured bytes and hashes reside in the serial
/// `ScanCapture::{bytes, hashes}` buffers rather than a parallel worker slice
/// `UploadScratch::scan_cap_outs[piece as usize]`.
pub(super) const CAPTURE_SERIAL_PIECE: u16 = u16::MAX;

/// One contiguous captured dirty span pointing directly into either serial `ScanCapture`
/// (`piece == CAPTURE_SERIAL_PIECE`) or parallel worker slice `scan_cap_outs[piece as usize]`,
/// avoiding any post-join merge copy of captured bytes or hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CapturedSpan {
    pub(super) at: usize,
    pub(super) len: usize,
    pub(super) piece: u16,
    pub(super) chunk: u32,
}

/// Single-pass volatile scan output: exact window-address runs `(at, len)` paired with
/// per-piece `spans` (serial `bytes`/`hashes` on `< 32`-page scans; zero-merge-copy worker slices
/// in `UploadScratch::scan_cap_outs[..active_pieces]` on parallel `>= 32`-page scans).
#[derive(Default)]
pub(super) struct ScanCapture {
    pub(super) runs: Vec<(usize, usize)>,
    pub(super) spans: Vec<CapturedSpan>,
    pub(super) active_pieces: usize,
    pub(super) bytes: Vec<u8>,
    pub(super) hashes: Vec<u64>,
}

impl ScanCapture {
    pub(super) fn clear(&mut self) {
        self.runs.clear();
        self.spans.clear();
        self.active_pieces = 0;
        self.bytes.clear();
        self.hashes.clear();
    }

    #[inline]
    pub(super) fn retained_bytes(&self) -> usize {
        self.bytes
            .capacity()
            .saturating_add(self.hashes.capacity().saturating_mul(16))
            .saturating_add(
                self.runs
                    .capacity()
                    .saturating_mul(std::mem::size_of::<(usize, usize)>()),
            )
            .saturating_add(
                self.spans
                    .capacity()
                    .saturating_mul(std::mem::size_of::<CapturedSpan>()),
            )
    }

    pub(super) fn shrink_to_budget(&mut self, max_bytes: usize, keep_bytes: usize) {
        self.clear();
        if self.retained_bytes() <= max_bytes {
            return;
        }
        let target_bytes = keep_bytes.min(max_bytes);
        if self.bytes.capacity() > target_bytes {
            self.bytes.shrink_to(target_bytes);
        }
        let target_hashes = target_bytes / CHUNK;
        if self.hashes.capacity() > target_hashes {
            self.hashes.shrink_to(target_hashes);
        }
        let target_runs = (target_bytes / PAGE).max(64);
        if self.runs.capacity() > target_runs {
            self.runs.shrink_to(target_runs);
        }
        if self.spans.capacity() > target_runs {
            self.spans.shrink_to(target_runs);
        }
        if self.retained_bytes() > max_bytes {
            *self = Self::default();
        }
    }

    /// Borrow the filtered or original span list for the entire upload. Only direct
    /// callers with no span metadata need to construct a serial list from runs.
    #[inline]
    fn upload_spans<'a>(&'a self, filtered: Option<&'a [CapturedSpan]>) -> std::borrow::Cow<'a, [CapturedSpan]> {
        use std::borrow::Cow;
        if let Some(spans) = filtered {
            return Cow::Borrowed(spans);
        }
        if !self.spans.is_empty() {
            return Cow::Borrowed(&self.spans);
        }
        let mut out = Vec::with_capacity(self.runs.len());
        let mut chunk = 0u32;
        for &(at, len) in &self.runs {
            out.push(CapturedSpan { at, len, piece: CAPTURE_SERIAL_PIECE, chunk });
            chunk += (len / CHUNK) as u32;
        }
        Cow::Owned(out)
    }
}

#[inline(always)]
fn capture_piece_bytes<'a>(cap: &'a ScanCapture, cap_outs: &'a [ScanCapture], piece: u16) -> &'a [u8] {
    if piece == CAPTURE_SERIAL_PIECE {
        &cap.bytes
    } else {
        &cap_outs[piece as usize].bytes
    }
}

#[inline(always)]
fn capture_piece_hashes<'a>(cap: &'a ScanCapture, cap_outs: &'a [ScanCapture], piece: u16) -> &'a [u64] {
    if piece == CAPTURE_SERIAL_PIECE {
        &cap.hashes
    } else {
        &cap_outs[piece as usize].hashes
    }
}

impl ChunkEmit for ScanCapture {
    #[inline(always)]
    fn emit_scalar_chunk(&mut self, addr: usize, words: [u64; 8], chunk: &[u8], hash: u64) {
        push_run(&mut self.runs, addr, CHUNK);
        let old_len = self.bytes.len();
        self.bytes.reserve(CHUNK);
        if (chunk.as_ptr() as usize) & (std::mem::align_of::<u64>() - 1) == 0 {
            // SAFETY: `bytes` just reserved `CHUNK` bytes and `words` holds the exact volatile u64 read.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    self.bytes.as_mut_ptr().add(old_len),
                    CHUNK,
                );
                self.bytes.set_len(old_len + CHUNK);
            }
        } else {
            self.bytes.extend_from_slice(chunk);
        }
        self.hashes.push(hash);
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
        push_run(&mut self.runs, addr, CHUNK);
        let old_len = self.bytes.len();
        self.bytes.reserve(CHUNK);
        let dst = self.bytes.as_mut_ptr().add(old_len);
        _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
        _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
        self.bytes.set_len(old_len + CHUNK);
        self.hashes.push(hash);
    }
}

#[inline(always)]
fn read_chunk_words_volatile(c: &[u8]) -> ([u64; 8], [u8; CHUNK]) {
    debug_assert_eq!(c.len(), CHUNK);
    let ptr = c.as_ptr();
    if (ptr as usize) & (std::mem::align_of::<u64>() - 1) == 0 {
        let p = ptr.cast::<u64>();
        // SAFETY: `p` is 8-byte aligned and valid for `CHUNK == 8 * size_of::<u64>()` bytes.
        let words = unsafe {
            [
                u64::from_le(std::ptr::read_volatile(p.add(0))),
                u64::from_le(std::ptr::read_volatile(p.add(1))),
                u64::from_le(std::ptr::read_volatile(p.add(2))),
                u64::from_le(std::ptr::read_volatile(p.add(3))),
                u64::from_le(std::ptr::read_volatile(p.add(4))),
                u64::from_le(std::ptr::read_volatile(p.add(5))),
                u64::from_le(std::ptr::read_volatile(p.add(6))),
                u64::from_le(std::ptr::read_volatile(p.add(7))),
            ]
        };
        let mut raw = [0u8; CHUNK];
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), raw.as_mut_ptr(), CHUNK);
        }
        (words, raw)
    } else {
        let mut raw = [0u8; CHUNK];
        for (i, slot) in raw.iter_mut().enumerate() {
            // SAFETY: `ptr` is valid for `CHUNK` bytes and `u8` has alignment 1.
            *slot = unsafe { std::ptr::read_volatile(ptr.add(i)) };
        }
        (read_chunk_words(&raw), raw)
    }
}

/// Scalar fallback for scanning `[chunk_lo, chunk_hi)` of a 4 KiB page into any `ChunkEmit` sink.
/// Clean 64-byte chunks are NEVER bridged because they may hold GPU-written bytes (counters,
/// indirect arguments, UAV outputs) that must not be overwritten with stale CPU bytes.
#[inline]
fn scan_page_chunks_scalar_with<E: ChunkEmit>(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    chunk_lo: usize,
    chunk_hi: usize,
    out: &mut E,
) {
    let hi = chunk_hi.min(page.len() / CHUNK).min(CHUNKS);
    let lo = chunk_lo.min(hi);
    if lo >= hi {
        return;
    }
    if let Some(sent) = slot.as_deref() {
        for k in lo..hi {
            let c = &page[k * CHUNK..(k + 1) * CHUNK];
            let (w, raw) = read_chunk_words_volatile(c);
            let expected = sent[k];
            if expected == ZERO_HASH {
                if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0 {
                    let h = hash_words(w);
                    if h != ZERO_HASH {
                        out.emit_scalar_chunk(pg + k * CHUNK, w, &raw, h);
                    }
                }
            } else {
                let h = hash_words(w);
                if h != expected {
                    out.emit_scalar_chunk(pg + k * CHUNK, w, &raw, h);
                }
            }
        }
        return;
    }
    // Page has never had non-zero data sent: skip EVERY zero chunk with a cheap OR-reduction
    // (avoiding `hash_words` on trailing zero chunks after the first non-zero chunk too).
    for k in lo..hi {
        let c = &page[k * CHUNK..(k + 1) * CHUNK];
        let (w, raw) = read_chunk_words_volatile(c);
        if (w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0 {
            let h = hash_words(w);
            if h != ZERO_HASH {
                out.emit_scalar_chunk(pg + k * CHUNK, w, &raw, h);
            }
        }
    }
}

/// Scalar fallback for scanning `[chunk_lo, chunk_hi)` of a 4 KiB page without publishing hashes.
/// Clean 64-byte chunks are NEVER bridged because they may hold GPU-written bytes (counters,
/// indirect arguments, UAV outputs) that must not be overwritten with stale CPU bytes.
#[inline]
pub(super) fn scan_page_chunks_scalar(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    chunk_lo: usize,
    chunk_hi: usize,
    out: &mut Vec<(usize, usize)>,
) {
    scan_page_chunks_scalar_with(page, pg, slot, chunk_lo, chunk_hi, out);
}

/// Scalar fallback for `scan_page` that also captures single-read bytes and hashes into
/// `ScanCapture`. Clean 64-byte chunks are NEVER bridged.
#[cfg(test)]
#[inline]
pub(super) fn scan_page_captured_scalar(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    out: &mut ScanCapture,
) {
    scan_page_chunks_scalar_with(page, pg, slot, 0, CHUNKS, out);
}

/// Scalar fallback for `scan_page`: plan exact changed 64-byte chunk runs in a 4 KiB page without
/// publishing hashes. Clean 64-byte chunks are NEVER bridged.
#[cfg(test)]
#[inline]
pub(super) fn scan_page_scalar(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    out: &mut Vec<(usize, usize)>,
) {
    scan_page_chunks_scalar(page, pg, slot, 0, CHUNKS, out);
}

/// AVX2 single-read volatile scanner for `[chunk_lo, chunk_hi)` of a 4 KiB page into `ChunkEmit`:
/// checks zero-expected chunks in 3 instructions (`vmovdqu` + `vpor` + `vptest`), hashes non-zero
/// chunks directly without stack store-to-load forwarding stalls, and guarantees `hashed === copied`
/// even under concurrent CPU stores without bridging clean gaps.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scan_page_chunks_avx2_with<E: ChunkEmit>(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    chunk_lo: usize,
    chunk_hi: usize,
    out: &mut E,
) {
    let hc = Avx2HashConsts::new();
    scan_page_chunks_avx2_with_consts(&hc, page, pg, slot, chunk_lo, chunk_hi, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn scan_page_chunks_avx2_with_consts<E: ChunkEmit>(
    hc: &Avx2HashConsts,
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    chunk_lo: usize,
    chunk_hi: usize,
    out: &mut E,
) {
    use std::arch::x86_64::*;
    let hi = chunk_hi.min(page.len() / CHUNK).min(CHUNKS);
    let lo = chunk_lo.min(hi);
    if lo >= hi {
        return;
    }
    let base = page.as_ptr();
    if let Some(sent) = slot.as_deref() {
        for k in lo..hi {
            let p = base.add(k * CHUNK);
            let expected = sent[k];
            let v0 = std::ptr::read_volatile(p.cast::<UnalignedM256>()).0;
            let v1 = std::ptr::read_volatile(p.add(32).cast::<UnalignedM256>()).0;
            if expected == ZERO_HASH {
                let combined = _mm256_or_si256(v0, v1);
                if _mm256_testz_si256(combined, combined) == 0 {
                    let h = hc.hash_pair(v0, v1);
                    if h != ZERO_HASH {
                        out.emit_avx2_chunk(pg + k * CHUNK, v0, v1, h);
                    }
                }
            } else {
                let h = hc.hash_pair(v0, v1);
                if h != expected {
                    out.emit_avx2_chunk(pg + k * CHUNK, v0, v1, h);
                }
            }
        }
        return;
    }
    // Check 2 chunks (128 B) at once while `slot == None`, falling back to per-chunk checks
    // whenever any byte is non-zero so clean 64-byte gaps are NEVER bridged.
    let mut k = lo;
    while k + 1 < hi {
        let p = base.add(k * CHUNK);
        let v0 = std::ptr::read_volatile(p.cast::<UnalignedM256>()).0;
        let v1 = std::ptr::read_volatile(p.add(32).cast::<UnalignedM256>()).0;
        let v2 = std::ptr::read_volatile(p.add(64).cast::<UnalignedM256>()).0;
        let v3 = std::ptr::read_volatile(p.add(96).cast::<UnalignedM256>()).0;
        let c0 = _mm256_or_si256(v0, v1);
        let c1 = _mm256_or_si256(v2, v3);
        let c_all = _mm256_or_si256(c0, c1);
        if _mm256_testz_si256(c_all, c_all) != 0 {
            k += 2;
            continue;
        }
        if _mm256_testz_si256(c0, c0) == 0 {
            let h0 = hc.hash_pair(v0, v1);
            if h0 != ZERO_HASH {
                out.emit_avx2_chunk(pg + k * CHUNK, v0, v1, h0);
            }
        }
        if _mm256_testz_si256(c1, c1) == 0 {
            let h1 = hc.hash_pair(v2, v3);
            if h1 != ZERO_HASH {
                out.emit_avx2_chunk(pg + (k + 1) * CHUNK, v2, v3, h1);
            }
        }
        k += 2;
    }
    if k < hi {
        let p = base.add(k * CHUNK);
        let v0 = std::ptr::read_volatile(p.cast::<UnalignedM256>()).0;
        let v1 = std::ptr::read_volatile(p.add(32).cast::<UnalignedM256>()).0;
        let combined = _mm256_or_si256(v0, v1);
        if _mm256_testz_si256(combined, combined) == 0 {
            let h = hc.hash_pair(v0, v1);
            if h != ZERO_HASH {
                out.emit_avx2_chunk(pg + k * CHUNK, v0, v1, h);
            }
        }
    }
}

/// AVX2 fast path for scanning `[chunk_lo, chunk_hi)` of a 4 KiB page: checks zero-expected chunks
/// in 3 instructions (`vmovdqu` + `vpor` + `vptest`), hashes non-zero chunks directly without
/// stack store-to-load forwarding stalls (100% bit-identical with `scan_page_chunks_scalar`, never
/// bridging clean gaps).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn scan_page_chunks_avx2(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    chunk_lo: usize,
    chunk_hi: usize,
    out: &mut Vec<(usize, usize)>,
) {
    scan_page_chunks_avx2_with(page, pg, slot, chunk_lo, chunk_hi, out);
}

/// AVX2 fast path for `scan_page` into `ScanCapture`.
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn scan_page_captured_avx2(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    out: &mut ScanCapture,
) {
    scan_page_chunks_avx2_with(page, pg, slot, 0, CHUNKS, out);
}

/// AVX2 fast path for `scan_page`.
#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2")]
#[inline]
pub(super) unsafe fn scan_page_avx2(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    out: &mut Vec<(usize, usize)>,
) {
    scan_page_chunks_avx2(page, pg, slot, 0, CHUNKS, out);
}

/// Scan `[chunk_lo, chunk_hi)` of a 4 KiB page using caller-hoisted AVX2 detection.
#[inline]
pub(super) fn scan_page_chunks_fast(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    chunk_lo: usize,
    chunk_hi: usize,
    out: &mut Vec<(usize, usize)>,
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: AVX2 support verified by caller.
        unsafe { scan_page_chunks_avx2(page, pg, slot, chunk_lo, chunk_hi, out) };
        return;
    }
    scan_page_chunks_scalar(page, pg, slot, chunk_lo, chunk_hi, out);
}

/// Plan exact changed 64-byte chunk runs in a 4 KiB page without publishing their hashes.
/// Runtime-dispatches to AVX2 when available on x86_64 with exact scalar fallback.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(super) fn scan_page(
    page: &[u8],
    pg: usize,
    slot: &Option<Box<[u64; CHUNKS]>>,
    out: &mut Vec<(usize, usize)>,
) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    scan_page_chunks_fast(
        page,
        pg,
        slot,
        0,
        CHUNKS,
        out,
        #[cfg(target_arch = "x86_64")]
        use_avx2,
    );
}

#[cfg(test)]
pub(super) fn append_hash_updates(at: usize, bytes: &[u8], updates: &mut Vec<HashUpdate>) {
    debug_assert_eq!(at % CHUNK, 0);
    debug_assert_eq!(bytes.len() % CHUNK, 0);
    debug_assert!(updates.len() + bytes.len() / CHUNK <= MAX_BATCH_HASH_UPDATES);
    updates.extend(bytes.chunks_exact(CHUNK).enumerate().map(|(i, chunk)| HashUpdate {
        at: at + i * CHUNK,
        hash: chunk_hash(chunk),
    }));
}

#[cfg(test)]
pub(super) fn publish_hash_updates(mapped: &mut FxHashMap<usize, TileEntry>, updates: &[HashUpdate]) {
    let mut i = 0;
    let len = updates.len();
    while i < len {
        let tile = updates[i].at & !(TILE - 1);
        let Some(entry) = mapped.get_mut(&tile) else {
            i += 1;
            while i < len && (updates[i].at & !(TILE - 1)) == tile {
                i += 1;
            }
            continue;
        };
        let mut changed = false;
        while i < len && (updates[i].at & !(TILE - 1)) == tile {
            let page = updates[i].at & !(PAGE - 1);
            let index = (page - tile) / PAGE;
            if entry.holes & (1u16 << index) != 0 {
                i += 1;
                while i < len && (updates[i].at & !(PAGE - 1)) == page {
                    i += 1;
                }
                continue;
            }
            changed = true;
            let slot = &mut entry.sent[index];
            if let Some(arr) = slot.as_deref_mut() {
                loop {
                    let u = updates[i];
                    arr[(u.at & (PAGE - 1)) / CHUNK] = u.hash;
                    i += 1;
                    if i >= len || (updates[i].at & !(PAGE - 1)) != page {
                        break;
                    }
                }
            } else {
                while i < len && (updates[i].at & !(PAGE - 1)) == page {
                    let u = updates[i];
                    if u.hash != ZERO_HASH {
                        let arr = slot.insert(Box::new(ZERO_HASHES));
                        arr[(u.at & (PAGE - 1)) / CHUNK] = u.hash;
                        i += 1;
                        while i < len && (updates[i].at & !(PAGE - 1)) == page {
                            let u2 = updates[i];
                            arr[(u2.at & (PAGE - 1)) / CHUNK] = u2.hash;
                            i += 1;
                        }
                        break;
                    }
                    i += 1;
                }
            }
        }
        if changed {
            entry.bump_sent_rev();
        }
    }
}

/// Publish contiguous `HashRun` slices in bulk per page sub-span, avoiding per-chunk `HashUpdate`
/// decoding and `mapped` lookups while preserving exact hole-skip, lazy zero-slot allocation, and
/// `sent_rev` invariants.
pub(super) fn publish_hash_runs(mapped: &mut FxHashMap<usize, TileEntry>, runs: &[HashRun], hashes: &[u64]) {
    let mut ri = 0usize;
    let mut off = 0usize;
    let rlen = runs.len();
    while ri < rlen {
        let r0 = &runs[ri];
        if r0.count == 0 || off >= r0.count {
            ri += 1;
            off = 0;
            continue;
        }
        let tile = (r0.at + off * CHUNK) & !(TILE - 1);
        let tile_end = tile.saturating_add(TILE);
        let Some(entry) = mapped.get_mut(&tile) else {
            while ri < rlen {
                let r = &runs[ri];
                if r.count == 0 || off >= r.count {
                    ri += 1;
                    off = 0;
                    continue;
                }
                let cur_at = r.at + off * CHUNK;
                if (cur_at & !(TILE - 1)) != tile {
                    break;
                }
                let take = (r.count - off).min((tile_end - cur_at) / CHUNK);
                off += take;
                if off >= r.count {
                    ri += 1;
                    off = 0;
                }
            }
            continue;
        };
        let mut changed = false;
        while ri < rlen {
            let r = &runs[ri];
            if r.count == 0 || off >= r.count {
                ri += 1;
                off = 0;
                continue;
            }
            let cur_at = r.at + off * CHUNK;
            if (cur_at & !(TILE - 1)) != tile {
                break;
            }
            let page = cur_at & !(PAGE - 1);
            let page_end = page + PAGE;
            let index = (page - tile) / PAGE;
            let take = (r.count - off).min((page_end - cur_at) / CHUNK);
            if entry.holes & (1u16 << index) == 0 {
                changed = true;
                let k_lo = (cur_at & (PAGE - 1)) / CHUNK;
                let src = &hashes[r.start + off..r.start + off + take];
                let slot = &mut entry.sent[index];
                if let Some(arr) = slot.as_deref_mut() {
                    arr[k_lo..k_lo + take].copy_from_slice(src);
                } else if let Some(nz) = src.iter().position(|&h| h != ZERO_HASH) {
                    let arr = slot.insert(Box::new(ZERO_HASHES));
                    arr[k_lo + nz..k_lo + take].copy_from_slice(&src[nz..]);
                }
            }
            off += take;
            if off >= r.count {
                ri += 1;
                off = 0;
            }
        }
        if changed {
            entry.bump_sent_rev();
        }
    }
}

/// Contiguous captured chunk hash run tagged with its backing capture buffer `piece`
/// (`CAPTURE_SERIAL_PIECE` for serial `cap.hashes`, or `0..active_pieces` for parallel worker
/// slice `scan_cap_outs[piece as usize].hashes`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PieceHashRun {
    piece: u16,
    at: usize,
    start: usize,
    count: usize,
}

/// Publish captured `PieceHashRun` slices directly from serial `cap.hashes` or per-piece
/// `cap_outs[hr.piece as usize].hashes` without merging hash buffers or allocating a temporary `Vec`.
fn publish_piece_hash_runs(
    mapped: &mut FxHashMap<usize, TileEntry>,
    runs: &[PieceHashRun],
    cap: &ScanCapture,
    cap_outs: &[ScanCapture],
) {
    let mut ri = 0usize;
    let mut off = 0usize;
    let rlen = runs.len();
    while ri < rlen {
        let r0 = &runs[ri];
        if r0.count == 0 || off >= r0.count {
            ri += 1;
            off = 0;
            continue;
        }
        let tile = (r0.at + off * CHUNK) & !(TILE - 1);
        let tile_end = tile.saturating_add(TILE);
        let Some(entry) = mapped.get_mut(&tile) else {
            while ri < rlen {
                let r = &runs[ri];
                if r.count == 0 || off >= r.count {
                    ri += 1;
                    off = 0;
                    continue;
                }
                let cur_at = r.at + off * CHUNK;
                if (cur_at & !(TILE - 1)) != tile {
                    break;
                }
                let take = (r.count - off).min((tile_end - cur_at) / CHUNK);
                off += take;
                if off >= r.count {
                    ri += 1;
                    off = 0;
                }
            }
            continue;
        };
        let mut changed = false;
        while ri < rlen {
            let r = &runs[ri];
            if r.count == 0 || off >= r.count {
                ri += 1;
                off = 0;
                continue;
            }
            let cur_at = r.at + off * CHUNK;
            if (cur_at & !(TILE - 1)) != tile {
                break;
            }
            let page = cur_at & !(PAGE - 1);
            let page_end = page + PAGE;
            let index = (page - tile) / PAGE;
            let take = (r.count - off).min((page_end - cur_at) / CHUNK);
            if entry.holes & (1u16 << index) == 0 {
                changed = true;
                let k_lo = (cur_at & (PAGE - 1)) / CHUNK;
                let hashes = capture_piece_hashes(cap, cap_outs, r.piece);
                let src = &hashes[r.start + off..r.start + off + take];
                let slot = &mut entry.sent[index];
                if let Some(arr) = slot.as_deref_mut() {
                    arr[k_lo..k_lo + take].copy_from_slice(src);
                } else if let Some(nz) = src.iter().position(|&h| h != ZERO_HASH) {
                    let arr = slot.insert(Box::new(ZERO_HASHES));
                    arr[k_lo + nz..k_lo + take].copy_from_slice(&src[nz..]);
                }
            }
            off += take;
            if off >= r.count {
                ri += 1;
                off = 0;
            }
        }
        if changed {
            entry.bump_sent_rev();
        }
    }
}

/// Publish chunk hashes directly from disjoint per-piece `PieceHashes` scratch buffers.
pub(super) fn publish_hash_run_pieces(mapped: &mut FxHashMap<usize, TileEntry>, pieces: &[PieceHashes]) {
    for piece in pieces {
        if !piece.runs.is_empty() {
            publish_hash_runs(mapped, &piece.runs, &piece.hashes);
        }
    }
}

#[cfg(test)]
pub(super) fn publish_hash_slices(mapped: &mut FxHashMap<usize, TileEntry>, slices: &[Vec<HashUpdate>]) {
    for slice in slices {
        if !slice.is_empty() {
            publish_hash_updates(mapped, slice);
        }
    }
}

/// The byte ranges (offset, length) of `page` whose 64-byte chunks differ from `sent`
/// (updated to the page's chunks).
pub fn changed_chunks(page: &[u8], sent: &mut [u64; CHUNKS]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (k, c) in page.chunks_exact(CHUNK).enumerate() {
        let h = chunk_hash(c);
        if h == sent[k] {
            continue;
        }
        sent[k] = h;
        push_run(&mut out, k * CHUNK, CHUNK);
    }
    out
}

/// Plan a contiguous sub-allocation `(aligned_pos, chunk_len)` inside a ring buffer of `cap`
/// bytes starting at monotonic cursor `ring_write`, keeping each chunk `<= cap / 2` and
/// avoiding mid-copy wrap-around without wasting large tail gaps.
#[inline]
pub(super) fn plan_ring_chunk(ring_write: u64, want: usize, cap: usize) -> (u64, usize) {
    let mut chunk = want.min(cap / 2);
    let mut aligned = (ring_write + (RING_ALIGN as u64 - 1)) & !(RING_ALIGN as u64 - 1);
    let off = (aligned as usize) % cap;
    if off + chunk > cap {
        let tail = cap - off;
        if tail >= PAGE {
            chunk = tail;
        } else {
            aligned += tail as u64;
        }
    }
    (aligned, chunk)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PreparedDirtyCopy {
    pub(super) ring_start: u64,
    pub(super) staging_offset: usize,
    pub(super) window_offset: usize,
    pub(super) bytes: usize,
}

// The CPU sources can be disjoint mirrors, while their *staged* bytes and GPU
// destination are contiguous. Never span a clean byte, overlap or reorder jobs.
fn adjacent_dirty_runs(runs: &[(usize, usize)], merge: bool) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut remaining = runs.iter().copied().filter(|&(_, n)| n != 0).peekable();
    std::iter::from_fn(move || {
        let (at, mut bytes) = remaining.next()?;
        if merge {
            while let Some(&(next, size)) = remaining.peek() {
                if at.checked_add(bytes) != Some(next) || next.checked_add(size).is_none() {
                    break;
                }
                bytes += size;
                remaining.next();
            }
        }
        Some((at, bytes))
    })
}

fn adjacent_captured_runs(
    runs: &[CapturedSpan],
    merge: bool,
) -> impl Iterator<Item = CapturedSpan> + '_ {
    let mut remaining = runs.iter().copied().filter(|s| s.len != 0).peekable();
    std::iter::from_fn(move || {
        let mut cur = remaining.next()?;
        if merge {
            while let Some(&next) = remaining.peek() {
                if cur.at.checked_add(cur.len) != Some(next.at) || next.at.checked_add(next.len).is_none() {
                    break;
                }
                if cur.piece != next.piece {
                    break;
                }
                if cur.chunk != u32::MAX
                    && (next.chunk == u32::MAX || cur.chunk as usize + cur.len / CHUNK != next.chunk as usize)
                {
                    break;
                }
                if cur.chunk == u32::MAX && next.chunk != u32::MAX {
                    break;
                }
                cur.len += next.len;
                remaining.next();
            }
        }
        Some(cur)
    })
}

fn push_filtered_run(
    out: &mut Vec<CapturedSpan>,
    span: CapturedSpan,
    keep: &mut impl FnMut(usize) -> bool,
) {
    let end = span.at.saturating_add(span.len);
    let mut at = span.at;
    while at < end {
        let t = at & !(TILE - 1);
        let stop = t.saturating_add(TILE).min(end);
        if keep(t) {
            let take = stop - at;
            let sub_chunk = if span.chunk == u32::MAX {
                u32::MAX
            } else {
                span.chunk + ((at - span.at) / CHUNK) as u32
            };
            match out.last_mut() {
                Some(last)
                    if last.at + last.len == at
                        && last.piece == span.piece
                        && ((last.chunk == u32::MAX && sub_chunk == u32::MAX)
                            || (last.chunk != u32::MAX
                                && sub_chunk != u32::MAX
                                && last.chunk as usize + last.len / CHUNK == sub_chunk as usize)) =>
                {
                    last.len += take;
                }
                _ => out.push(CapturedSpan { at, len: take, piece: span.piece, chunk: sub_chunk }),
            }
        }
        at = stop;
    }
}

fn merge_dirty_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("UCL_SPARSE_MERGE_COPIES").is_ok_and(|s| s.trim() == "0"))
}

fn push_staging_parts(
    jobs: &mut Vec<UploadCopyJob>, at: usize, copy: PreparedDirtyCopy,
    mut span: impl FnMut(usize, usize) -> (usize, usize),
) {
    let mut done = 0;
    while done < copy.bytes {
        let remaining = copy.bytes - done;
        let (src, n) = span(at + done, remaining);
        assert!(n > 0 && n <= remaining);
        jobs.push(UploadCopyJob::new(
            at + done, src, copy.staging_offset + done, n, CAPTURE_SERIAL_PIECE, usize::MAX,
        ));
        done += n;
    }
}

#[test]
fn adjacent_uploads_keep_mirror_sources_and_respect_holes_windows_and_wrap() {
    let runs = [(0, 4096), (4096, 4096), (8192, 0), (12288, 4096), (12288, 64)];
    assert_eq!(adjacent_dirty_runs(&runs, true).collect::<Vec<_>>(),
        [(0, 8192), (12288, 4096), (12288, 64)]);
    assert_eq!(adjacent_dirty_runs(&runs, false).count(), 4);
    let full = prepare_dirty_copy(0, 8192, 0, 16384, 0, 32768);
    let mut jobs = Vec::new();
    push_staging_parts(&mut jobs, 0, full, |at, n| (if at == 0 { 0x30000 } else { 0x70000 }, n.min(4096)));
    assert_eq!(jobs.iter().map(|j| (j.at, j.src, j.offset(), j.len())).collect::<Vec<_>>(),
        [(0, 0x30000, 0, 4096), (4096, 0x70000, 4096, 4096)]);
    assert_eq!(prepare_dirty_copy(0, 8192, 0, 4096, 0, 32768).bytes, 4096);
    assert_eq!(prepare_dirty_copy(0, 8192, 0, 16384, 28672, 32768).bytes, 4096);
    assert_eq!(adjacent_dirty_runs(&[(usize::MAX - 3, 3), (usize::MAX, 1)], true).count(), 2);
}

/// Bound one dirty copy to both its sparse window and its contiguous staging-ring allocation.
/// Keeping this arithmetic pure lets planning and recording use exactly the same split points.
pub(super) fn prepare_dirty_copy(
    at: usize,
    remaining: usize,
    window_base: usize,
    window_size: usize,
    ring_write: u64,
    staging_cap: usize,
) -> PreparedDirtyCopy {
    debug_assert!(at >= window_base && at < window_base + window_size);
    let to_window_end = window_base + window_size - at;
    let (ring_start, bytes) = plan_ring_chunk(ring_write, remaining.min(to_window_end), staging_cap);
    PreparedDirtyCopy {
        ring_start,
        staging_offset: ring_start as usize % staging_cap,
        window_offset: at - window_base,
        bytes,
    }
}

impl State {
    /// Capture every identity used by unlocked sparse planning while this State is authoritative.
    /// The returned value owns hashes and mapping metadata; it retains no title-memory borrow.
    /// (A tile over a CPU view, `TileEntry::src`, is read at its CPU address: its own is no memory.)
    pub(super) unsafe fn upload_page_observation(&self, page: usize) -> Option<UploadPageObservation> {
        let tile = page & !(TILE - 1);
        let entry = self.mapped.get(&tile)?;
        let index = (page - tile) / PAGE;
        if index >= PAGES_PER_TILE { return None }
        let hole = entry.holes & (1u16 << index) != 0;
        let sent = entry.sent[index].as_deref().copied();
        let source = if hole {
            ZERO_HASHES
        } else {
            let mut bytes = [0u8; PAGE];
            if !crate::hle::dstorage::read_own(entry.cpu(tile) + index * PAGE, bytes.as_mut_ptr(), bytes.len()) {
                return None;
            }
            std::array::from_fn(|chunk| {
                let start = chunk * CHUNK;
                chunk_hash(&bytes[start..start + CHUNK])
            })
        };
        Some(UploadPageObservation { page, pool: entry.pool, hole, sent, source })
    }
}

impl State {
    #[inline]
    pub(super) unsafe fn signal(&mut self) -> bool {
        self.value += 1;
        #[cfg(test)]
        let injected_fail = tests::FAIL_NEXT_SIGNALS.with(|c| {
            let n = c.get();
            if n > 0 {
                c.set(n - 1);
                true
            } else {
                false
            }
        });
        #[cfg(not(test))]
        let injected_fail = false;
        let ok = !injected_fail && super::super::real::native_queue_signal(&self.queue, &self.fence, self.value).is_ok();
        #[cfg(test)]
        {
            let sent = std::mem::take(&mut *self.sent_tiles.borrow_mut());
            if let Some(pv) = self.page_views.as_mut() {
                let val = self.value;
                for (at, unmap) in sent {
                    pv.maker.mapping_queued(at, unmap, &self.fence, val);
                }
            }
        }
        ok
    }

    /// Queue a monotonic fence signal on `self.queue` and advance `self.value` ONLY when
    /// `Signal()` succeeds (matching `submit_slot`'s confirmed-signal invariant). On failure,
    /// leaves `self.value` at the last confirmed signaled value and sets `self.uploads_ordered =
    /// false` so no caller can ever observe or `Wait(...)` on an unsignaled fence value.
    #[inline]
    pub(super) unsafe fn signal_ordered(&mut self) -> bool {
        let next = self.value + 1;
        #[cfg(test)]
        let injected_fail = tests::FAIL_NEXT_SIGNALS.with(|c| {
            let n = c.get();
            if n > 0 {
                c.set(n - 1);
                true
            } else {
                false
            }
        });
        #[cfg(not(test))]
        let injected_fail = false;
        let ok = !injected_fail && super::super::real::native_queue_signal(&self.queue, &self.fence, next).is_ok();
        if ok {
            self.value = next;
            #[cfg(test)]
            {
                let sent = std::mem::take(&mut *self.sent_tiles.borrow_mut());
                if let Some(pv) = self.page_views.as_mut() {
                    for (at, unmap) in sent {
                        pv.maker.mapping_queued(at, unmap, &self.fence, next);
                    }
                }
            }
        } else {
            self.uploads_ordered = false;
            #[cfg(test)]
            {
                self.sent_tiles.borrow_mut().clear();
            }
        }
        ok
    }

    #[inline]
    pub(super) unsafe fn wait_for(&self, target: u64) -> bool {
        self.wait_for_ms(target, 5000)
    }

    unsafe fn wait_for_ms(&self, target: u64, timeout_ms: u32) -> bool {
        if target == 0 || super::super::real::fence_completed(&self.fence) >= target {
            return true;
        }
        // The event is one for all waits here, and a wait that gave up leaves its registration
        // behind: that one sets the event later, and the next wait would return at once with the
        // queue not there (10 such "after 5 s" lines within 100 ms in one run, each followed by a
        // Reset of an allocator the GPU was still in). So: until the fence says so, or `timeout_ms`.
        let t0 = std::time::Instant::now();
        let wait_stall = crate::stall::span(crate::stall::StallKind::GpuWait);
        loop {
            let _ = self.fence.SetEventOnCompletion(target, self.event);
            let left = (timeout_ms as u64).saturating_sub(t0.elapsed().as_millis() as u64).max(1) as u32;
            windows::Win32::System::Threading::WaitForSingleObject(self.event, left);
            if super::super::real::fence_completed(&self.fence) >= target {
                return true;
            }
            if t0.elapsed().as_millis() >= timeout_ms as u128 {
                break;
            }
        }
        drop(wait_stall);
        crate::xlog_warn!("sparse: the queue has not reached fence value {target} after {timeout_ms} ms (at {})", super::super::real::fence_completed(&self.fence));
        false
    }

    /// Wait on `self.fence` for `target` up to `budget` without warning on expiry.
    /// Returns `(reached, elapsed)`. Immediately returns `(false, ZERO)` on device loss (`u64::MAX`).
    pub(super) unsafe fn wait_for_duration(&self, target: u64, budget: std::time::Duration) -> (bool, std::time::Duration) {
        if target == 0 {
            return (true, std::time::Duration::ZERO);
        }
        let done0 = super::super::real::fence_completed(&self.fence);
        if fence_reached(done0, target) {
            return (true, std::time::Duration::ZERO);
        }
        if done0 == u64::MAX || target == u64::MAX || budget.is_zero() {
            return (false, std::time::Duration::ZERO);
        }
        #[cfg(test)]
        tests::run_before_wait_for_duration_hook();
        let t0 = std::time::Instant::now();
        let wait_stall = crate::stall::span(crate::stall::StallKind::GpuWait);
        loop {
            let _ = self.fence.SetEventOnCompletion(target, self.event);
            let rem = budget.saturating_sub(t0.elapsed());
            if rem.is_zero() {
                break;
            }
            let left_ms = rem.as_millis().clamp(1, u32::MAX as u128) as u32;
            windows::Win32::System::Threading::WaitForSingleObject(self.event, left_ms);
            let done = super::super::real::fence_completed(&self.fence);
            if fence_reached(done, target) {
                drop(wait_stall);
                return (true, t0.elapsed());
            }
            if done == u64::MAX || t0.elapsed() >= budget {
                break;
            }
        }
        drop(wait_stall);
        (fence_reached(super::super::real::fence_completed(&self.fence), target), t0.elapsed())
    }

    #[inline]
    pub(super) unsafe fn reclaim_ring(&mut self) {
        if self.inflight.is_empty() {
            return;
        }
        let completed = super::super::real::fence_completed(&self.fence);
        while let Some(&(fv, end_pos)) = self.inflight.front() {
            if fv <= completed {
                self.ring_free = end_pos;
                self.inflight.pop_front();
            } else {
                break;
            }
        }
    }
}

/// Per-queue canonical `IUnknown` device-identity cache bound to the queue's live `WAIT_GATES`
/// `Arc<Mutex<()>>` token via `Weak`.
///
/// Zero-ABA invariant: `WAIT_GATES` holds the long-lived strong `Arc<Mutex<()>>` for queue `q`
/// until `forget_queue` removes `q` on queue destruction. Storing a `Weak<Mutex<()>>` keeps any
/// retired `ArcInner` address pinned until replaced or pruned, so a new queue reusing address `q`
/// gets a distinct `Arc::as_ptr` and always misses and re-queries `queue.GetDevice()`.
pub(super) struct QueueDeviceCache {
    entries: Mutex<FxHashMap<usize, (std::sync::Weak<Mutex<()>>, usize)>>,
}

impl QueueDeviceCache {
    pub(super) fn new() -> Self {
        Self { entries: Mutex::new(FxHashMap::default()) }
    }

    pub(super) fn lookup_or_query(
        &self,
        queue_raw: usize,
        gate: &Arc<Mutex<()>>,
        query: impl FnOnce() -> Option<usize>,
    ) -> Option<usize> {
        let gate_ptr = Arc::as_ptr(gate);
        {
            let g = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((weak, dev_raw)) = g.get(&queue_raw) {
                if std::ptr::eq(weak.as_ptr(), gate_ptr) {
                    return Some(*dev_raw);
                }
            }
        }
        let dev_raw = query().filter(|&r| r != 0)?;
        {
            let mut g = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            g.retain(|_, (w, _)| w.strong_count() > 0);
            g.insert(queue_raw, (Arc::downgrade(gate), dev_raw));
        }
        Some(dev_raw)
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

static QUEUE_DEVICE_CACHE: std::sync::LazyLock<QueueDeviceCache> =
    std::sync::LazyLock::new(QueueDeviceCache::new);

impl State {
    /// Whether `queue` was made by the device the windows live on. A queue of another device (a
    /// second adapter, or a library's device of its own) cannot reach the windows' resources, and a
    /// wait on `fence` there fails (E_INVALIDARG): its submits have nothing of the windows to wait
    /// for. (False only when both devices are known and differ.)
    pub(super) unsafe fn serves_queue(&self, queue: &ID3D12CommandQueue) -> bool {
        let mut dev: Option<windows::core::IUnknown> = None;
        if queue.GetDevice(&mut dev).is_err() {
            return true;
        }
        let (Some(dev), Ok(own)) = (dev, self.dev.cast::<windows::core::IUnknown>()) else { return true };
        dev.as_raw() == own.as_raw()
    }

    /// Cached fast-path for [`serves_queue`] using `queue`'s live `WAIT_GATES` token so steady-state
    /// submits avoid per-submit COM `queue.GetDevice()` / `QueryInterface` calls with zero ABA risk.
    pub(super) unsafe fn serves_queue_with_gate(
        &mut self,
        queue: &ID3D12CommandQueue,
        gate: Option<&Arc<Mutex<()>>>,
    ) -> bool {
        let Some(gate) = gate else {
            return self.serves_queue(queue);
        };
        let own_raw = if self.free.own_dev_iunknown != 0 {
            self.free.own_dev_iunknown
        } else if let Ok(own) = self.dev.cast::<windows::core::IUnknown>() {
            let raw = own.as_raw() as usize;
            self.free.own_dev_iunknown = raw;
            raw
        } else {
            return true;
        };
        let q_raw = queue.as_raw() as usize;
        let Some(dev_raw) = QUEUE_DEVICE_CACHE.lookup_or_query(q_raw, gate, || {
            let mut dev: Option<windows::core::IUnknown> = None;
            if queue.GetDevice(&mut dev).is_err() {
                return None;
            }
            dev.map(|d| d.as_raw() as usize)
        }) else {
            return true;
        };
        dev_raw == own_raw
    }

    /// Acquire the next upload command slot, or return a ticket to wait for without `STATE`.
    pub(super) unsafe fn begin_slot(&mut self) -> BeginSlot {
        let next_slot = self.next_slot;
        let completed = super::super::real::fence_completed(&self.fence);
        let mut waiting = None;
        let mut ready = None;
        for offset in 0..self.slots.len() {
            let idx = (next_slot + offset) % self.slots.len();
            let fv = self.slots[idx].fence_val;
            if fv == 0 || fv <= completed {
                ready = Some(idx);
                break;
            }
            if waiting.is_none_or(|(_, earliest)| fv < earliest) {
                waiting = Some((idx, fv));
            }
        }
        let Some(idx) = ready else {
            let (idx, fv) = waiting.expect("sparse upload slots are not empty");
            return BeginSlot::Wait(self.wait_ticket(fv, WaitKind::Slot { index: idx, next_slot, fence: fv }));
        };
        let slot = &self.slots[idx];
        if slot.alloc.Reset().is_err()
            || super::super::submit_markers::reset_ucl_list(&self.dev, &slot.list, &slot.alloc, "sparse-upload").is_err()
        {
            return BeginSlot::RetryRequired;
        }
        self.next_slot = (idx + 1) % self.slots.len();
        if super::super::sparse_submit_ring::on() {
            // (a list begun and never submitted leaves its counts here)
            self.slots[idx].tally.clear();
        }
        BeginSlot::Ready(idx)
    }

    fn wait_ticket(&self, target: u64, kind: WaitKind) -> WaitTicket {
        WaitTicket {
            state_generation: self.generation,
            mapping_epoch: self.mapping_epoch,
            dev: self.dev.clone(),
            fence: self.fence.clone(),
            target,
            kind,
        }
    }

    pub(super) fn wait_ticket_owns_upload(&self, ticket: &WaitTicket) -> bool {
        if !self.wait_ticket_generation(ticket) {
            return false;
        }
        match ticket.kind {
            WaitKind::Slot { index, next_slot, fence } => {
                self.next_slot == next_slot && self.slots.get(index).is_some_and(|slot| slot.fence_val == fence)
            }
            WaitKind::Ring { front, write, submitted, free } => {
                self.inflight.front().copied() == Some(front)
                    && self.ring_write == write && self.ring_submitted == submitted && self.ring_free == free
            }
        }
    }

    pub(super) fn wait_ticket_generation(&self, ticket: &WaitTicket) -> bool {
        self.generation == ticket.state_generation
            && self.fence.as_raw() == ticket.fence.as_raw()
            && self.uploads_ordered
    }

    pub(super) fn wait_ticket_valid(&self, ticket: &WaitTicket) -> bool {
        self.mapping_epoch == ticket.mapping_epoch && self.wait_ticket_owns_upload(ticket)
    }

    /// Close and submit upload slot `idx` asynchronously (NO CPU wait — callers order GPU work
    /// via `queue.Wait(&self.fence, self.value)`).
    pub(super) unsafe fn submit_slot(&mut self, idx: usize, kind: super::super::sparse_submit_ring::Kind) -> SubmitResult {
        // the copies on `queue` see every tile mapped (`pending` goes first on the same queue)
        self.flush_pending();
        if super::super::submit_markers::close_ucl_list(&self.slots[idx].list, super::super::submit_markers::OpKind::Copy).is_err() {
            return SubmitResult::NotSubmitted;
        }
        let Ok(l) = self.slots[idx].list.cast::<ID3D12CommandList>() else {
            return SubmitResult::NotSubmitted;
        };
        if super::super::sparse_submit_ring::on() {
            // (before the execute: the driver may remove the device inside it)
            self.note_submit(idx, kind, self.value + 1);
        }
        super::super::title_textures::own_work(|| {
            super::super::real::native_queue_execute(&self.queue, &l);
        });
        let value = self.value + 1;
        if super::super::real::native_queue_signal(&self.queue, &self.fence, value).is_err() {
            self.uploads_ordered = false;
            self.slots[idx].fence_val = u64::MAX;
            return SubmitResult::Unordered;
        }
        self.value = value;
        self.slots[idx].fence_val = value;
        if self.ring_write > self.ring_submitted {
            self.inflight.push_back((value, self.ring_write));
            self.ring_submitted = self.ring_write;
        }
        SubmitResult::Submitted
    }

    /// `UCL_DRIVER_REMOVAL_DUMP`: the submit ring's record of the list of slot `idx`, which
    /// signals `fence`; the slot's counts start again.
    unsafe fn note_submit(&mut self, idx: usize, kind: super::super::sparse_submit_ring::Kind, fence: u64) {
        let mut tally = std::mem::take(&mut self.slots[idx].tally);
        self.note_list(kind, idx as u16, &mut tally, fence);
        tally.clear();
        self.slots[idx].tally = tally;
    }

    /// `UCL_DRIVER_REMOVAL_DUMP`: the submit ring's record of a list on `self.queue` that holds
    /// `tally` and signals `fence`; the count of mappings since the last submit starts again.
    pub(super) unsafe fn note_list(&self, kind: super::super::sparse_submit_ring::Kind, slot: u16, tally: &mut super::super::sparse_submit_ring::Tally, fence: u64) {
        use super::super::sparse_submit_ring as ring;
        let completed = super::super::real::fence_completed(&self.fence);
        let mut remaps = self.ring_remaps.borrow_mut();
        // (first: it drops the tiles the fence covers from `changed`)
        let unfinished = if completed == u64::MAX { ring::UNKNOWN } else { remaps.unfinished(completed) };
        let sum = ring::summarize(&mut tally.dst, |t| remaps.changed.contains_key(&t));
        let remapped = remaps.all;
        remaps.restart();
        drop(remaps);
        ring::record(&ring::Record {
            serial: 0,
            at: crate::log::uptime(),
            thread: windows_sys::Win32::System::Threading::GetCurrentThreadId(),
            kind: kind as u8,
            slot,
            fence,
            copies: tally.copies,
            dispatches: tally.dispatches,
            bytes: tally.bytes,
            sum,
            remapped,
            unfinished,
        });
    }

    pub(super) unsafe fn staging_ptr(&mut self) -> Option<*mut u8> {
        if self.staging.is_none() {
            let r = create_internal_committed_buffer(
                &self.dev,
                D3D12_HEAP_TYPE_UPLOAD,
                staging_bytes() as u64,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
            .ok()?;
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).ok()?;
            self.staging = Some((r, p as *mut u8));
        }
        self.staging.as_ref().map(|&(_, p)| p)
    }

    pub(super) unsafe fn ensure_zero_buf(&mut self) -> bool {
        if self.zero_buf.is_none() {
            let Ok(r) = create_internal_committed_buffer(
                &self.dev,
                D3D12_HEAP_TYPE_UPLOAD,
                ZERO_BUF as u64,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            ) else {
                return false;
            };
            let mut p = std::ptr::null_mut();
            if r.Map(0, None, Some(&mut p)).is_err() {
                return false;
            }
            std::ptr::write_bytes(p as *mut u8, 0, ZERO_BUF);
            r.Unmap(0, None);
            self.zero_buf = Some(r);
        }
        true
    }

    /// Ensures unmapped/demoted tiles in sparse windows have a safe zero-reading backing.
    /// On Tiled Resources Tier 2+ (`null_tiles_read_zero`), `NULL` mappings natively read zero.
    /// On Tier 1 (e.g. PS5 RADV), allocate a shared contiguous zeroed `DEFAULT` buffer heap
    /// (up to 2 MiB = 32 tiles, falling back to 1 MiB or 64 KiB) once so `unmap_tiles` can bind
    /// contiguous runs via `D3D12_TILE_RANGE_FLAG_NONE` without shattering kernel VM map entries.
    /// The PS5's driver zero block is not used here: it is one writable block for the whole
    /// process, and the title writes to its own windows' tiles.
    pub(super) unsafe fn ensure_zero_heap(&mut self) -> bool {
        if null_tiles_read_zero(&self.dev) || self.poison.is_some() || self.zero_heap.is_some() {
            return true;
        }
        if !self.ensure_zero_buf() {
            return false;
        }
        let zero_buf = self.zero_buf.as_ref().unwrap().clone();
        let made = (|| -> windows::core::Result<(ID3D12Heap, u32)> {
            let mut chosen: Option<(ID3D12Heap, u32)> = None;
            let mut last_err = windows::core::Error::from(windows::Win32::Foundation::E_FAIL);
            for tiles in [32u32, 16, 1] {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: tiles as u64 * TILE as u64,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES | D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES,
                };
                let mut heap: Option<ID3D12Heap> = None;
                #[cfg(test)]
                let injected_fail = tests::FAIL_HEAPS.with(|c| {
                    let n = c.get();
                    if n > 0 {
                        c.set(n - 1);
                        true
                    } else {
                        false
                    }
                });
                #[cfg(not(test))]
                let injected_fail = false;
                let res = if injected_fail {
                    Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY))
                } else {
                    super::super::title_textures::own_work(|| self.dev.CreateHeap(&desc, &mut heap))
                };
                match res {
                    Ok(()) => {
                        if let Some(h) = heap {
                            chosen = Some((h, tiles));
                            break;
                        }
                    }
                    Err(e) => last_err = e,
                }
            }
            let (heap, tiles) = chosen.ok_or(last_err)?;
            let total_bytes = tiles as u64 * TILE as u64;
            let _ = heap.SetName(windows::core::w!("ucl sparse zero heap"));
            let mut d = buffer_desc(total_bytes);
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut dst: Option<ID3D12Resource> = None;
            super::super::title_textures::own_work(|| {
                self.dev.CreatePlacedResource(&heap, 0, &d, D3D12_RESOURCE_STATE_COMMON, None, &mut dst)
            })?;
            let dst = dst.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
            let alloc: ID3D12CommandAllocator = self.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                self.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            let _marker_guard = super::super::submit_markers::UclListGuard::new(list.as_raw());
            super::super::submit_markers::begin_ucl_list(&self.dev, &list, "sparse-zero");
            let mut done = 0u64;
            while done < total_bytes {
                let chunk = (total_bytes - done).min(ZERO_BUF as u64);
                list.CopyBufferRegion(&dst, done, &zero_buf, 0, chunk);
                done += chunk;
            }
            super::super::submit_markers::close_ucl_list(&list, super::super::submit_markers::OpKind::Copy)?;
            let cmd: ID3D12CommandList = list.cast()?;
            super::super::title_textures::own_work(|| {
                super::super::real::native_queue_execute(&self.queue, &cmd);
            });
            self.signal();
            if !self.wait_for(self.value) {
                return Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL));
            }
            Ok((heap, tiles))
        })();
        match made {
            Ok((heap, tiles)) => {
                self.zero_heap = Some((heap, tiles));
                crate::xlog_info!(
                    "sparse windows: allocated shared {} KiB contiguous zero heap ({tiles} tiles) for Tier-1 texture demotion",
                    (tiles as usize * TILE) >> 10
                );
                true
            }
            Err(e) => {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!("sparse windows: failed to allocate shared zero heap ({e})");
                }
                false
            }
        }
    }

    pub(super) unsafe fn readback_buf(&mut self) -> Option<(ID3D12Resource, *mut u8)> {
        if self.readback.is_none() {
            let r = create_internal_committed_buffer(
                &self.dev,
                D3D12_HEAP_TYPE_READBACK,
                READBACK_STAGING as u64,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
            .ok()?;
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).ok()?;
            self.readback = Some((r, p as *mut u8));
        }
        self.readback.clone()
    }

    /// Clear `sent` hashes for every page overlapping `[a, a + n)`.
    pub(super) fn clear_sent_range(&mut self, a: usize, n: usize) {
        let mut pg = a & !(PAGE - 1);
        let end = a + n;
        while pg < end {
            let t = pg & !(TILE - 1);
            let tile_end = (t + TILE).min(end);
            if let Some(entry) = self.mapped.get_mut(&t) {
                let mut p = pg;
                while p < tile_end {
                    entry.sent[(p - t) / PAGE] = None;
                    p += PAGE;
                }
                entry.bump_sent_rev();
            }
            pg = tile_end;
        }
    }

    /// Update `sent` hashes for all 64-byte chunks overlapping `[va, va + len)` so the CPU
    /// copy-back we just wrote to `va` is not re-uploaded by the next `before_execute`.
    pub(super) unsafe fn sync_sent_range(&mut self, va: usize, len: usize) {
        if len == 0 {
            return;
        }
        let mut pg = va & !(PAGE - 1);
        let end = va + len;
        while pg < end {
            let t = pg & !(TILE - 1);
            let tile_end = (t + TILE).min(end);
            if let Some(entry) = self.mapped.get_mut(&t) {
                let cpu = entry.cpu(t);
                let mut changed = false;
                let mut p = pg;
                while p < tile_end {
                    let idx = (p - t) / PAGE;
                    if entry.holes & (1u16 << idx) == 0 {
                        let bytes = std::slice::from_raw_parts((cpu + (p - t)) as *const u8, PAGE);
                        let sent = entry.sent[idx].get_or_insert_with(|| Box::new(ZERO_HASHES));
                        let lo = va.saturating_sub(p) / CHUNK;
                        let hi = (end.min(p + PAGE) - p).div_ceil(CHUNK).min(CHUNKS);
                        for k in lo..hi {
                            sent[k] = chunk_hash(&bytes[k * CHUNK..(k + 1) * CHUNK]);
                        }
                        if lo < hi {
                            changed = true;
                        }
                    }
                    p += PAGE;
                }
                if changed {
                    entry.bump_sent_rev();
                }
            }
            pg = tile_end;
        }
    }

    /// Submit one dirty upload batch using a caller-supplied hash publisher, keeping ring bytes and
    /// hashes provisional until `submit_slot` signals a fence (rolling back `ring_write` cleanly on
    /// `NotSubmitted`).
    unsafe fn submit_dirty_batch_with(
        &mut self,
        batch: OpenDirtyBatch,
        reclaim: bool,
        publish: impl FnOnce(&mut FxHashMap<usize, TileEntry>),
    ) -> Result<(), PreparationOutcome> {
        match self.submit_slot(batch.slot, super::super::sparse_submit_ring::Kind::Dirty) {
            SubmitResult::Submitted => {
                publish(&mut self.mapped);
                if reclaim {
                    self.reclaim_ring();
                }
                Ok(())
            }
            SubmitResult::NotSubmitted => {
                self.ring_write = batch.ring_start;
                Err(PreparationOutcome::RetryRequired)
            }
            SubmitResult::Unordered => Err(PreparationOutcome::ExecutedUntracked),
        }
    }

    /// Whether nobody wrote the 64-byte chunk holding `va` since it was last sent to the GPU (its
    /// page has video memory and its hash is the one known).
    pub(super) unsafe fn chunk_clean(&self, va: usize) -> bool {
        let pg = va & !(PAGE - 1);
        let t = pg & !(TILE - 1);
        let idx = (pg - t) / PAGE;
        let Some(entry) = self.mapped.get(&t).filter(|e| e.pool != LAZY) else { return false };
        if entry.holes & (1u16 << idx) != 0 {
            return false;
        }
        let k = (va - pg) / CHUNK;
        // (a page committed on first use that is still not: zeros, read without committing it)
        if crate::hle::kernelx::lazy::sparse_is_marked(entry.cpu(t)) {
            return entry.sent[idx].as_deref().map_or(true, |sent| sent[k] == ZERO_HASH);
        }
        let page = std::slice::from_raw_parts((entry.cpu(t) + (pg - t)) as *const u8, PAGE);
        let h = chunk_hash(&page[k * CHUNK..(k + 1) * CHUNK]);
        entry.sent[idx].as_deref().map_or(h == ZERO_HASH, |sent| h == sent[k])
    }
}

impl State {
    /// Whether any tile overlapping `runs` is currently a live or leaving page view.
    #[inline]
    fn any_run_hits_page_view(&self, runs: &[(usize, usize)]) -> bool {
        let Some(pv) = self.page_views.as_ref() else {
            return false;
        };
        if pv.live.is_empty() && pv.leaving.is_empty() {
            return false;
        }
        let mut last_tile = usize::MAX;
        for &(a, n) in runs {
            if n == 0 {
                continue;
            }
            let mut t = a & !(TILE - 1);
            let end = a.saturating_add(n);
            while t < end {
                if t != last_tile {
                    if pv.live.contains_key(&t) || pv.leaving.contains_key(&t) {
                        return true;
                    }
                    last_tile = t;
                }
                match t.checked_add(TILE) {
                    Some(next) => t = next,
                    None => break,
                }
            }
        }
        false
    }

    /// Asynchronously zero `runs` (address, bytes) in sparse VRAM using the pre-zeroed `zero_buf`
    /// (zero staging ring bytes consumed, zero CPU stall).
    pub(super) unsafe fn upload_zeros(&mut self, runs: &[(usize, usize)]) -> UploadStep {
        // Guard: never issue a zero copy into a live or leaving page view (that would zero the
        // title's CPU page directly). Skip allocating `view_kept` when no run overlaps a view.
        let view_kept: Vec<(usize, usize)>;
        let runs = if self.any_run_hits_page_view(runs) {
            let mut blocked = 0u64;
            let mut last_blocked = usize::MAX;
            view_kept = runs_where(runs, |t| {
                if self.is_view_live_or_leaving(t) {
                    if t != last_blocked {
                        blocked += 1;
                        last_blocked = t;
                    }
                    false
                } else {
                    true
                }
            });
            if blocked > 0 {
                self.page_views.as_mut().unwrap().counts.guard += blocked;
                crate::xlog_error!("sparse: upload_zeros guard blocked {blocked} page-view tile(s)");
            }
            &view_kept[..]
        } else {
            runs
        };
        // (a tile with no video memory reads zeros already; a run goes on into its neighbours)
        let kept: Vec<(usize, usize)>;
        let runs = if lazy_commits() || self.demoted_lazy > 0 {
            kept = runs_where(runs, |t| self.mapped.get(&t).is_none_or(|e| e.pool != LAZY));
            &kept[..]
        } else {
            runs
        };
        if runs.is_empty() {
            return UploadStep::Done(PreparationOutcome::Ready);
        }
        if !self.uploads_ordered {
            return UploadStep::Done(PreparationOutcome::ExecutedUntracked);
        }
        if !self.ensure_zero_buf() {
            return UploadStep::Done(PreparationOutcome::RetryRequired);
        }
        let slot_idx = match self.begin_slot() {
            BeginSlot::Ready(index) => index,
            BeginSlot::Wait(ticket) => return UploadStep::Wait(ticket),
            BeginSlot::RetryRequired => return UploadStep::Done(PreparationOutcome::RetryRequired),
        };
        let mut last_wi: Option<usize> = None;
        // (`UCL_DRIVER_REMOVAL_DUMP`: counted here, given back to the slot for its submit)
        let ring = super::super::sparse_submit_ring::on();
        let mut tally = if ring { std::mem::take(&mut self.slots[slot_idx].tally) } else { Default::default() };
        let zero_buf = self.zero_buf.as_ref().unwrap();
        let list = &self.slots[slot_idx].list;
        for &(a, n) in runs {
            let mut done = 0usize;
            while done < n {
                let cur = a + done;
                let wi = match last_wi {
                    Some(i) if cur >= self.windows[i].0 && cur < self.windows[i].0 + crate::gpu::uma::WINDOW => i,
                    _ => match self.window_index(cur) {
                        Some(i) => {
                            last_wi = Some(i);
                            i
                        }
                        None => break,
                    },
                };
                let b = self.windows[wi].0;
                let to_win_end = (b + crate::gpu::uma::WINDOW) - cur;
                let chunk = (n - done).min(ZERO_BUF).min(to_win_end);
                list.CopyBufferRegion(&self.windows[wi].1, (cur - b) as u64, zero_buf, 0, chunk as u64);
                if ring {
                    tally.copy(b, cur, chunk);
                }
                done += chunk;
            }
        }
        if ring {
            self.slots[slot_idx].tally = tally;
        }
        UploadStep::Done(self.submit_slot(slot_idx, super::super::sparse_submit_ring::Kind::Zeros).into())
    }

    /// Asynchronously copy `runs` (address, bytes) from the CPU view into sparse VRAM tiles via
    /// the 64 MiB ring staging buffer (zero CPU stall on the common path).
    pub(super) unsafe fn upload_dirty(&mut self, runs: &[(usize, usize)]) -> UploadStep {
        self.upload_dirty_with_timeout(runs, 5000)
    }

    pub(super) unsafe fn upload_dirty_with_timeout(&mut self, runs: &[(usize, usize)], wait_ms: u32) -> UploadStep {
        self.upload_dirty_inner(runs, None, wait_ms)
    }

    /// Asynchronously stage and submit single-pass captured dirty runs (`ScanCapture`), copying
    /// directly from captured host snapshots and publishing precomputed chunk hashes without
    /// re-reading or re-hashing title memory.
    pub(super) unsafe fn upload_dirty_captured(&mut self, captured: &ScanCapture) -> UploadStep {
        self.upload_dirty_inner(&captured.runs, Some(captured), 5000)
    }

    unsafe fn upload_dirty_inner(
        &mut self,
        plain_runs: &[(usize, usize)],
        captured: Option<&ScanCapture>,
        _wait_ms: u32,
    ) -> UploadStep {
        let is_captured = captured.is_some();
        if plain_runs.is_empty() {
            if is_captured {
                self.upload_scratch.trim_capture_retention();
            }
            return UploadStep::Done(PreparationOutcome::Ready);
        }
        // Guard: never upload CPU bytes into a live or leaving page view. Skip allocating filter
        // buffers when no run overlaps a live/leaving view.
        let mut cap_view_kept: Vec<CapturedSpan> = Vec::new();
        let live_view_kept: Vec<(usize, usize)>;
        let mut has_cap_filter = false;
        let mut active_plain = plain_runs;
        if self.any_run_hits_page_view(plain_runs) {
            let mut blocked = 0u64;
            let mut last_blocked = usize::MAX;
            let mut keep = |t: usize| {
                if self.is_view_live_or_leaving(t) {
                    if t != last_blocked {
                        blocked += 1;
                        last_blocked = t;
                    }
                    false
                } else {
                    true
                }
            };
            if let Some(cap) = captured {
                if !cap.spans.is_empty() {
                    for &sp in &cap.spans {
                        push_filtered_run(&mut cap_view_kept, sp, &mut keep);
                    }
                } else {
                    let mut chunk = 0u32;
                    for &(at, len) in &cap.runs {
                        push_filtered_run(
                            &mut cap_view_kept,
                            CapturedSpan { at, len, piece: CAPTURE_SERIAL_PIECE, chunk },
                            &mut keep,
                        );
                        chunk += (len / CHUNK) as u32;
                    }
                }
                has_cap_filter = true;
            } else {
                live_view_kept = runs_where(plain_runs, keep);
                active_plain = &live_view_kept[..];
            }
            if blocked > 0 {
                self.page_views.as_mut().unwrap().counts.guard += blocked;
                crate::xlog_error!("sparse: upload_dirty guard blocked {blocked} page-view tile(s)");
            }
            if (has_cap_filter && cap_view_kept.is_empty()) || (!has_cap_filter && active_plain.is_empty()) {
                if is_captured {
                    self.upload_scratch.trim_capture_retention();
                }
                return UploadStep::Done(PreparationOutcome::Ready);
            }
        }
        if !self.uploads_ordered {
            if is_captured {
                self.upload_scratch.trim_capture_retention();
            }
            return UploadStep::Done(PreparationOutcome::ExecutedUntracked);
        }
        // the CPU's first bytes for a tile listed with no video memory: it gets it now, and its
        // mapping is sent before the copies that fill it. One used before is cleared first, here
        // and not at the next submit (`to_zero`), which would clear these bytes with it
        let mut cap_lazy_kept: Vec<CapturedSpan> = Vec::new();
        let live_lazy_kept: Vec<(usize, usize)>;
        if lazy_commits() || self.demoted_lazy > 0 {
            let mut reused = Vec::new();
            let (mut got, mut left) = (0, 0);
            let mut last_tile = usize::MAX;
            let mut note_range = |a: usize, n: usize| {
                if n == 0 {
                    return;
                }
                let first_tile = a & !(TILE - 1);
                let end = a.saturating_add(n);
                if first_tile == last_tile && end <= first_tile.saturating_add(TILE) {
                    return;
                }
                let start = if first_tile == last_tile {
                    first_tile.saturating_add(TILE)
                } else {
                    a
                };
                if start < end {
                    let (g, l) = self.materialize(start, end - start, false, &mut reused);
                    got += g;
                    left += l;
                    last_tile = (end - 1) & !(TILE - 1);
                }
            };
            if has_cap_filter {
                for sp in &cap_view_kept {
                    note_range(sp.at, sp.len);
                }
            } else {
                for &(a, n) in active_plain {
                    note_range(a, n);
                }
            }
            if got > 0 {
                self.flush_pending();
                match self.upload_zeros(&reused) {
                    UploadStep::Done(PreparationOutcome::Ready) => {}
                    step => {
                        // not cleared now: cleared before anything else at the next try
                        // (`to_zero`), and all of their bytes go up after that (no hashes known)
                        for &(t, n) in &reused {
                            self.clear_sent_range(t, n);
                        }
                        self.to_zero.extend(reused.iter().copied());
                        if is_captured {
                            self.upload_scratch.trim_capture_retention();
                        }
                        return step;
                    }
                }
            }
            // none to be had: the bytes are not sent, whatever the scan noted, and all of the tile
            // goes up once there is some (`starved`)
            if left > 0 {
                let mut starved: Vec<usize> = Vec::new();
                let mut keep = |t: usize| {
                    let has = self.mapped.get(&t).is_none_or(|e| e.pool != LAZY);
                    if !has && starved.last() != Some(&t) {
                        starved.push(t);
                    }
                    has
                };
                if has_cap_filter {
                    for &sp in &cap_view_kept {
                        push_filtered_run(&mut cap_lazy_kept, sp, &mut keep);
                    }
                } else if let Some(cap) = captured {
                    if !cap.spans.is_empty() {
                        for &sp in &cap.spans {
                            push_filtered_run(&mut cap_lazy_kept, sp, &mut keep);
                        }
                    } else {
                        let mut chunk = 0u32;
                        for &(at, len) in &cap.runs {
                            push_filtered_run(
                                &mut cap_lazy_kept,
                                CapturedSpan { at, len, piece: CAPTURE_SERIAL_PIECE, chunk },
                                &mut keep,
                            );
                            chunk += (len / CHUNK) as u32;
                        }
                    }
                    has_cap_filter = true;
                } else {
                    live_lazy_kept = runs_where(active_plain, keep);
                    active_plain = &live_lazy_kept[..];
                }
                for &t in &starved {
                    self.clear_sent_range(t, TILE);
                }
                self.starved.extend(starved);
                if has_cap_filter {
                    cap_view_kept = cap_lazy_kept;
                    if cap_view_kept.is_empty() {
                        if is_captured {
                            self.upload_scratch.trim_capture_retention();
                        }
                        return UploadStep::Done(PreparationOutcome::Ready);
                    }
                } else if active_plain.is_empty() {
                    if is_captured {
                        self.upload_scratch.trim_capture_retention();
                    }
                    return UploadStep::Done(PreparationOutcome::Ready);
                }
            }
        }
        let Some(p) = self.staging_ptr() else {
            if is_captured {
                self.upload_scratch.trim_capture_retention();
            }
            return UploadStep::Done(PreparationOutcome::RetryRequired);
        };
        let mut scratch = std::mem::take(&mut self.upload_scratch);
        let filtered_cap = has_cap_filter.then_some(&cap_view_kept[..]);
        let step = self.upload_dirty_with_scratch(active_plain, captured, filtered_cap, p, &mut scratch);
        scratch.clear();
        self.upload_scratch = scratch;
        step
    }

    unsafe fn upload_dirty_with_scratch(
        &mut self,
        runs: &[(usize, usize)],
        captured: Option<&ScanCapture>,
        filtered_cap: Option<&[CapturedSpan]>,
        p: *mut u8,
        scratch: &mut UploadScratch,
    ) -> UploadStep {
        // The open upload slot and ring rollback cursor; unpublished hashes stay in
        // `scratch.copy_hash` so no per-submit `Vec<HashUpdate>` is allocated or copied.
        let mut batch: Option<OpenDirtyBatch> = None;
        let mut last_wi: Option<usize> = None;
        let mut last_cpu_tile: Option<(usize, usize)> = None;
        scratch.jobs.clear();
        scratch.uavs.clear();
        let spans = captured.map(|cap| cap.upload_spans(filtered_cap));
        let cap_runs = spans.as_deref().unwrap_or_default();
        let ring = super::super::sparse_submit_ring::on();
        let scattered = match self.scatter_small(runs, captured, cap_runs, p, &mut batch, scratch) {
            Ok(scattered) => scattered,
            Err(step) => return step,
        };
        let UploadScratch { single, cap_single, jobs, uavs, scan_cap_outs, copy_hash, .. } = scratch;
        let cap_outs: &[ScanCapture] = match captured {
            Some(cap) => &scan_cap_outs[..cap.active_pieces],
            None => &[],
        };
        let merge = merge_dirty_uploads();
        let mut plan_and_queue = |a: usize, n: usize, piece: u16, cs: usize| -> Result<(), UploadStep> {
            let mut done = 0usize;
            while done < n {
                let cur = a + done;
                let wi = match last_wi {
                    Some(i)
                        if cur >= self.windows[i].0
                            && cur < self.windows[i].0 + self.window_sizes.get(i).copied().unwrap_or(crate::gpu::uma::WINDOW) =>
                    {
                        i
                    }
                    _ => match self.window_index(cur) {
                        Some(i) => {
                            last_wi = Some(i);
                            i
                        }
                        None => {
                            if let Some(batch) = batch {
                                self.ring_write = batch.ring_start;
                            }
                            return Err(UploadStep::Done(PreparationOutcome::RetryRequired));
                        }
                    },
                };
                let b = self.windows[wi].0;
                let win_len = self.window_sizes.get(wi).copied().unwrap_or(crate::gpu::uma::WINDOW);
                let to_win_end = (b + win_len) - cur;
                let want = (n - done).min(to_win_end);
                let len = if captured.is_some() || merge {
                    want
                } else {
                    self.cpu_span_cached(cur, want, &mut last_cpu_tile).1
                };
                let copy = prepare_dirty_copy(cur, len, b, win_len, self.ring_write, staging_bytes());
                self.ring_room(copy.ring_start + copy.bytes as u64, p, &mut batch, jobs, copy_hash, captured, cap_outs)?;
                let slot_idx = match batch {
                    Some(open) => open.slot,
                    None => {
                        uavs.clear();
                        let idx = match self.begin_slot() {
                            BeginSlot::Ready(index) => index,
                            BeginSlot::Wait(ticket) => return Err(UploadStep::Wait(ticket)),
                            BeginSlot::RetryRequired => return Err(UploadStep::Done(PreparationOutcome::RetryRequired)),
                        };
                        batch = Some(OpenDirtyBatch { slot: idx, ring_start: self.ring_write });
                        idx
                    }
                };
                if let Some(k) = uavs.iter().position(|&w| w == wi) {
                    uavs.swap_remove(k);
                    self.slots[slot_idx].list.ResourceBarrier(&[uav_to_copy(&self.windows[wi].1)]);
                }
                if let Some(cap) = captured {
                    let cap_chunk = if cs != usize::MAX && cur % CHUNK == 0 && copy.bytes % CHUNK == 0 {
                        cs + done / CHUNK
                    } else {
                        usize::MAX
                    };
                    let piece_bytes = capture_piece_bytes(cap, cap_outs, piece);
                    // SAFETY: `cs * CHUNK + done + copy.bytes <= piece_bytes.len()` because every
                    // `CapturedSpan` corresponds 1-to-1 to contiguous chunks in its piece buffer.
                    let src = unsafe { piece_bytes.as_ptr().add(cs * CHUNK + done) as usize };
                    jobs.push(UploadCopyJob::new(cur, src, copy.staging_offset, copy.bytes, piece, cap_chunk));
                } else {
                    push_staging_parts(jobs, cur, copy, |at, n| self.cpu_span_cached(at, n, &mut last_cpu_tile));
                }
                let staging_res = &self.staging.as_ref().unwrap().0;
                self.slots[slot_idx].list.CopyBufferRegion(
                    &self.windows[wi].1,
                    copy.window_offset as u64,
                    staging_res,
                    copy.staging_offset as u64,
                    copy.bytes as u64,
                );
                if ring {
                    self.slots[slot_idx].tally.copy(b, cur, copy.bytes);
                }
                self.ring_write = copy.ring_start + copy.bytes as u64;
                done += copy.bytes;
            }
            Ok(())
        };
        if captured.is_some() {
            let rem_cap: &[CapturedSpan] = if scattered { &cap_single[..] } else { cap_runs };
            for sp in adjacent_captured_runs(rem_cap, merge) {
                let cs = if sp.chunk == u32::MAX { usize::MAX } else { sp.chunk as usize };
                if let Err(step) = plan_and_queue(sp.at, sp.len, sp.piece, cs) {
                    return step;
                }
            }
        } else {
            let rem: &[(usize, usize)] = if scattered { &single[..] } else { runs };
            for (a, n) in adjacent_dirty_runs(rem, merge) {
                if let Err(step) = plan_and_queue(a, n, CAPTURE_SERIAL_PIECE, usize::MAX) {
                    return step;
                }
            }
        }
        if let Some(batch) = batch {
            if let Err(outcome) = self.submit_upload(batch, jobs, copy_hash, p, false, captured, cap_outs) {
                return UploadStep::Done(outcome);
            }
        }
        UploadStep::Done(PreparationOutcome::Ready)
    }

    /// Room in the upload ring up to its position `end`: what the GPU is done with is taken back;
    /// when that is not enough, the open upload (`batch`) is submitted. Still not enough: a ticket
    /// for the oldest upload in the ring, which the caller waits for with the state's lock and the
    /// upload gate given up, then starts again.
    unsafe fn ring_room(
        &mut self,
        end: u64,
        p: *mut u8,
        batch: &mut Option<OpenDirtyBatch>,
        jobs: &mut Vec<UploadCopyJob>,
        copy_hash: &mut CopyHashScratch,
        captured: Option<&ScanCapture>,
        cap_outs: &[ScanCapture],
    ) -> Result<(), UploadStep> {
        let cap = staging_bytes() as u64;
        if end.saturating_sub(self.ring_free) <= cap {
            return Ok(());
        }
        self.reclaim_ring();
        if end.saturating_sub(self.ring_free) <= cap {
            return Ok(());
        }
        if let Some(ready) = batch.take() {
            if let Err(outcome) = self.submit_upload(ready, jobs, copy_hash, p, true, captured, cap_outs) {
                return Err(UploadStep::Done(outcome));
            }
            if end.saturating_sub(self.ring_free) <= cap {
                return Ok(());
            }
        }
        let Some(&front) = self.inflight.front() else {
            crate::xlog_warn!("sparse: the staging ring is full without a retirement fence; the unsubmitted CPU writes will be retried");
            return Err(UploadStep::Done(PreparationOutcome::RetryRequired));
        };
        Err(UploadStep::Wait(self.wait_ticket(
            front.0,
            WaitKind::Ring { front, write: self.ring_write, submitted: self.ring_submitted, free: self.ring_free },
        )))
    }

    /// Submit the open upload `batch`: either copy captured single-pass bytes directly from serial
    /// or parallel worker buffers and publish precomputed hashes (`run_captured_copies`), or
    /// copy+hash volatile chunks from title memory (`run_copies_and_hash_into_scratch`), then
    /// submit and publish hashes only once fenced.
    unsafe fn submit_upload(
        &mut self,
        batch: OpenDirtyBatch,
        jobs: &mut Vec<UploadCopyJob>,
        copy_hash: &mut CopyHashScratch,
        p: *mut u8,
        reclaim: bool,
        captured: Option<&ScanCapture>,
        cap_outs: &[ScanCapture],
    ) -> Result<(), PreparationOutcome> {
        if let Some(cap) = captured.filter(|_| jobs.iter().all(|j| j.cap_chunk != u32::MAX)) {
            if copy_hash.cap_hash_runs.is_empty() {
                run_captured_copies(jobs, p, copy_hash);
            } else {
                // Every run was scatter-eligible and already planned in this slot.
                debug_assert!(jobs.is_empty());
                stage_capture_plan(p, copy_hash);
            }
            let res = self.submit_dirty_batch_with(batch, reclaim, |mapped| {
                publish_piece_hash_runs(mapped, &copy_hash.cap_hash_runs, cap, cap_outs);
            });
            copy_hash.cap_hash_runs.clear();
            copy_hash.cap_copy_spans.clear();
            copy_hash.pieces.clear();
            return res;
        }
        let active_pieces = run_copies_and_hash_into_scratch(jobs, p, copy_hash);
        let res = self.submit_dirty_batch_with(batch, reclaim, |mapped| {
            publish_hash_run_pieces(mapped, &copy_hash.outs[..active_pieces]);
        });
        for out in &mut copy_hash.outs[..active_pieces] {
            out.clear();
        }
        res
    }

    #[cfg(test)]
    pub(super) fn cpu_span(&self, a: usize, n: usize) -> (usize, usize) {
        let mut last = None;
        self.cpu_span_cached(a, n, &mut last)
    }

    /// Where the CPU bytes of window addresses `[a, a + n)` are: (CPU address of `a`, bytes from
    /// `a` that lie in one piece there), caching the last tile lookup across consecutive runs.
    #[inline]
    pub(super) fn cpu_span_cached(&self, a: usize, n: usize, last_tile: &mut Option<(usize, usize)>) -> (usize, usize) {
        if self.mirrors.is_empty() {
            return (a, n);
        }
        let mut src = |t: usize| -> usize {
            if let Some((lt, ls)) = *last_tile {
                if lt == t {
                    return ls;
                }
            }
            let s = self.mapped.get(&t).map_or(t, |e| e.cpu(t));
            *last_tile = Some((t, s));
            s
        };
        let t0 = a & !(TILE - 1);
        let s0 = src(t0);
        let mut end = (t0 + TILE).min(a + n);
        while end < a + n && src(end) == s0 + (end - t0) {
            end = (end + TILE).min(a + n);
        }
        (s0 + (a - t0), end - a)
    }

    /// Record the small ones of `runs` (or `cap_runs` when `captured.is_some()`) as
    /// dispatches (`scatter`) that put many of them in their places at once, in the open upload
    /// (`batch`, opened here if none is). Returns `Ok(true)` if small runs were scattered (leaving
    /// remaining runs in `scratch.single` or `scratch.cap_single`) or `Ok(false)` when all runs
    /// stay on the copy path. `scratch.uavs` tracks windows written by the open slot's dispatches.
    unsafe fn scatter_small(
        &mut self,
        runs: &[(usize, usize)],
        captured: Option<&ScanCapture>,
        cap_runs: &[CapturedSpan],
        p: *mut u8,
        batch: &mut Option<OpenDirtyBatch>,
        scratch: &mut UploadScratch,
    ) -> Result<bool, UploadStep> {
        let len = if captured.is_some() { cap_runs.len() } else { runs.len() };
        if len < SCATTER_FROM || !super::super::scatter_upload::on() {
            return Ok(false);
        }
        // Resolve `(window, win_base, cpu_src)` once per run into reused scratch vectors instead of
        // repeating `window_index` and `cpu_span` across partition, piece planning, and emission.
        let UploadScratch {
            scatter,
            staging_va,
            window_vas,
            small,
            small_cap_chunks,
            single,
            cap_single,
            pieces,
            jobs,
            uavs,
            places,
            scan_cap_outs,
            copy_hash,
            ..
        } = scratch;
        let cap_outs: &[ScanCapture] = match captured {
            Some(cap) => &scan_cap_outs[..cap.active_pieces],
            None => &[],
        };
        if let Some(cap) = captured {
            partition_captured_small_runs(
                cap_runs,
                cap,
                cap_outs,
                self.windows.len(),
                |i| {
                    (
                        self.windows[i].0,
                        self.window_sizes.get(i).copied().unwrap_or(crate::gpu::uma::WINDOW),
                    )
                },
                small,
                small_cap_chunks,
                cap_single,
            );
        } else {
            partition_small_runs_with(
                runs,
                self.windows.len(),
                |i| {
                    (
                        self.windows[i].0,
                        self.window_sizes.get(i).copied().unwrap_or(crate::gpu::uma::WINDOW),
                    )
                },
                self.mirrors.is_empty(),
                |t| self.mapped.get(&t).map_or(t, |e| e.cpu(t)),
                small,
                single,
            );
        }
        if small.len() < SCATTER_FROM {
            return Ok(false);
        }
        let cap_mode = captured.is_some();
        let dev = &self.dev;
        let dev_raw = dev.as_raw() as usize;
        let Some(pass) = (match scatter {
            Some((cached_dev, pass)) if *cached_dev == dev_raw => pass.as_deref(),
            slot => slot.insert((dev_raw, super::super::scatter_upload::of(dev))).1.as_deref(),
        }) else {
            return Ok(false);
        };
        let Some(staging_res) = self.staging.as_ref().map(|s| &s.0) else {
            return Ok(false);
        };
        let staging_raw = staging_res.as_raw() as usize;
        let ring_va = if staging_va.0 == staging_raw {
            staging_va.1
        } else {
            let va = staging_res.GetGPUVirtualAddress();
            *staging_va = (staging_raw, va);
            va
        };
        super::super::scatter_upload::pieces_into(small, SCATTER_CHUNKS, pieces, |r| {
            Some((r.window, r.win_base, r.at, r.len))
        });
        // The partition checked every chunk and piece. A mixed batch can still
        // require the copy+hash fallback, so retain its complete job list.
        let direct_plan = cap_mode && cap_single.is_empty();
        let staging_cap = staging_bytes();
        if direct_plan {
            copy_hash.cap_hash_runs.reserve(small.len());
        } else {
            jobs.reserve(scatter_job_reserve(small.len(), staging_cap));
        }
        let mut bound = None;
        let ring = super::super::sparse_submit_ring::on();
        for piece in pieces.iter() {
            // the table of the piece and its chunks in one part of the ring
            let bytes = super::super::scatter_upload::Scatter::bytes(piece.chunks);
            let mut at = self.ring_write.next_multiple_of(RING_ALIGN as u64);
            let to_end = staging_cap - at as usize % staging_cap;
            if bytes > to_end {
                at += to_end as u64;
            }
            self.ring_room(at + bytes as u64, p, batch, jobs, copy_hash, captured, cap_outs)?;
            let slot_idx = match *batch {
                Some(open) => open.slot,
                None => {
                    uavs.clear();
                    let idx = match self.begin_slot() {
                        BeginSlot::Ready(index) => index,
                        BeginSlot::Wait(ticket) => return Err(UploadStep::Wait(ticket)),
                        BeginSlot::RetryRequired => return Err(UploadStep::Done(PreparationOutcome::RetryRequired)),
                    };
                    *batch = Some(OpenDirtyBatch { slot: idx, ring_start: self.ring_write });
                    idx
                }
            };
            if window_vas.len() <= piece.window {
                window_vas.resize(self.windows.len(), (0, 0));
            }
            let (base, ref buf) = self.windows[piece.window];
            let buf_raw = buf.as_raw() as usize;
            let win_gpu_va = if window_vas[piece.window].0 == buf_raw {
                window_vas[piece.window].1
            } else {
                let va = buf.GetGPUVirtualAddress();
                window_vas[piece.window] = (buf_raw, va);
                va
            };
            let slot = &mut self.slots[slot_idx];
            if bound != Some((slot_idx, slot.fence_val)) {
                bound = Some((slot_idx, slot.fence_val));
                pass.bind(&slot.list);
            }
            let off = at as usize % staging_cap;
            if ring {
                slot.tally.dispatch();
            }
            // Build the chunk offset table contiguously in L1-cached scratch via unchecked pointer
            // writes (auto-vectorizing multi-chunk progressions) and blast it into write-combined
            // staging memory in one `copy_nonoverlapping` burst.
            places.clear();
            places.reserve(piece.chunks);
            let mut place_ptr = places.as_mut_ptr();
            let mut data = off + super::super::scatter_upload::Scatter::data_at(piece.chunks);
            for (idx_in_piece, r) in small[piece.runs.clone()].iter().enumerate() {
                let mut cur_rel = (r.at - piece.base) as u32;
                let chunks = r.len / CHUNK;
                for _ in 0..chunks {
                    place_ptr.write(cur_rel);
                    place_ptr = place_ptr.add(1);
                    cur_rel = cur_rel.wrapping_add(CHUNK as u32);
                }
                let (cap_piece, cap_chunk) = if cap_mode {
                    small_cap_chunks[piece.runs.start + idx_in_piece]
                } else {
                    (CAPTURE_SERIAL_PIECE, usize::MAX)
                };
                let job = UploadCopyJob::new(r.at, r.cpu_src, data, r.len, cap_piece, cap_chunk);
                if direct_plan {
                    plan_capture_job(job, copy_hash);
                } else {
                    jobs.push(job);
                }
                if ring {
                    slot.tally.write(r.win_base, r.at, r.len);
                }
                data += r.len;
            }
            debug_assert_eq!(
                place_ptr as usize - places.as_ptr() as usize,
                piece.chunks * std::mem::size_of::<u32>()
            );
            places.set_len(piece.chunks);
            if !places.is_empty() {
                std::ptr::copy_nonoverlapping(
                    places.as_ptr().cast::<u8>(),
                    p.add(off),
                    places.len() * std::mem::size_of::<u32>(),
                );
            }
            pass.dispatch(&slot.list, piece.chunks, ring_va + off as u64, win_gpu_va + (piece.base - base) as u64);
            if !uavs.contains(&piece.window) {
                uavs.push(piece.window);
            }
            self.ring_write = at + bytes as u64;
            SCATTERED[0].fetch_add(1, Ordering::Relaxed);
        }
        SCATTERED[1].fetch_add(small.len() as u64, Ordering::Relaxed);
        Ok(true)
    }
}

/// dispatches of `scatter_small` so far, and the runs in them
pub(super) static SCATTERED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `r`, written by a dispatch of the list, becomes the destination of a copy.
fn uav_to_copy(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: the list keeps no reference and the window outlives it
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
            }),
        },
    }
}

pub(super) struct TlsWaitEvent(HANDLE);

impl Drop for TlsWaitEvent {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
}

thread_local! {
    static TLS_WAIT_EVENT: std::cell::Cell<Option<TlsWaitEvent>> = const { std::cell::Cell::new(None) };
}

/// Wait on `fence >= target` using a thread-local reusable auto-reset Win32 event to eliminate
/// per-wait kernel calls. A timeout does not cancel SetEventOnCompletion. The owner
/// of an outstanding copy must retain its event alongside the copy until completion.
pub(super) unsafe fn wait_fence_tls(
    fence: &ID3D12Fence,
    target: u64,
    dev: &ID3D12Device,
    timeout_ms: u32,
    pending_event: &mut Option<TlsWaitEvent>,
) -> Result<(), crate::gpu::fence::FenceError> {
    if crate::gpu::fence::completed_value(fence, dev)? >= target {
        return Ok(());
    }
    let ev = pending_event.take().or_else(|| TLS_WAIT_EVENT.with(|cell| {
        cell.take().or_else(|| {
            windows::Win32::System::Threading::CreateEventW(None, false, false, None)
                .ok()
                .map(TlsWaitEvent)
        })
    }));
    let handle = ev.as_ref().map(|e| e.0);
    let res = crate::gpu::fence::wait(fence, target, dev, handle, timeout_ms);
    if res.is_ok() {
        if let Some(ev) = ev {
            TLS_WAIT_EVENT.with(|cell| cell.set(Some(ev)));
        }
    } else if matches!(res, Err(crate::gpu::fence::FenceError::Timeout(_))) {
        *pending_event = ev;
    }
    res
}

/// Wait with both `STATE` and `UPLOAD_GATE` released. The caller's shared generation lease keeps
/// every old-state allocator, list, staging byte and destination alive. Only an exact ticket may
/// retire ring storage; a crossing uploader otherwise makes the caller rebuild from current state.
pub(super) unsafe fn wait_upload_released(ticket: WaitTicket) -> bool {
    let mut pending_event = None;
    loop {
        match wait_fence_tls(&ticket.fence, ticket.target, &ticket.dev, 5000, &mut pending_event) {
            Ok(()) => break,
            Err(crate::gpu::fence::FenceError::Timeout(_)) => {
                crate::xlog_warn!("sparse: upload retirement fence {} is still pending; STATE remains released", ticket.target);
            }
            Err(e) => {
                crate::xlog_warn!("sparse: upload retirement fence {} failed: {e}", ticket.target);
                return false;
            }
        }
    }
    let proceed = {
        let mut g = lock_state();
        let _held = holding(Holder::Other);
        match g.as_mut() {
            None => false,
            Some(s) if s.generation != ticket.state_generation || s.fence.as_raw() != ticket.fence.as_raw() => {
                // The caller's shared lifetime makes replacement impossible. Fail closed if a
                // future teardown path violates that protocol.
                false
            }
            Some(s) if !s.uploads_ordered => false,
            Some(s) => {
                // Another uploader can retire/reuse this slot or ring range after the waited
                // target completes. That invalidates exact ownership but not the completed fence;
                // loop on current state. Reclaim only if neither it nor a remap crossed this ticket.
                if s.wait_ticket_valid(&ticket) {
                    s.reclaim_ring();
                }
                true
            }
        }
    };
    drop(ticket);
    proceed
}

/// Snapshot strong fence owners under `STATE`, then query them without it. A batch or a higher
/// mark added while polling is checked against the same observation; a new fence has no
/// observation and therefore remains quarantined.
pub(super) unsafe fn poll_retirement_fences() -> Vec<(ID3D12Fence, u64)> {
    let fences = {
        let g = lock_state();
        let _held = holding(Holder::Other);
        let Some(s) = g.as_ref() else { return Vec::new() };
        std::iter::once(s.fence.clone())
            .chain(s.quarantined.iter().flat_map(|batch| batch.behind.marks.iter().map(|(fence, _)| fence.clone())))
            .collect()
    };
    // (UCL's own query: not through the title's GetCompletedValue hook and its settle)
    poll_unique(fences, |fence| fence.as_raw() as usize, |fence| super::super::real::fence_completed(fence))
}

/// One page to scan: the CPU address of its bytes, its address in its window, and the slot of its
/// hashes (disjoint for every page of one submit: the window pages are distinct and their tiles'
/// entries are only touched through these).
pub(super) struct PageSlot {
    pub(super) cpu: usize,
    pub(super) win: usize,
    pub(super) slot: *mut Option<Box<[u64; CHUNKS]>>,
}

/// Of the pages `found` (CPU addresses, sorted), how many slots of `pages` the scan went over and
/// how many of those it found unchanged: no run of `runs` (window addresses, sorted, as the scan
/// made them) in the slot's window page.
pub(super) fn own_scanned(found: &[usize], pages: &[PageSlot], runs: &[(usize, usize)]) -> (usize, usize) {
    if found.is_empty() {
        return (0, 0);
    }
    let (mut scanned, mut unchanged) = (0, 0);
    for p in pages.iter().filter(|p| found.binary_search(&p.cpu).is_ok()) {
        scanned += 1;
        let k = runs.partition_point(|r| r.0 + r.1 <= p.win);
        if !runs.get(k).is_some_and(|r| r.0 < p.win + PAGE) {
            unchanged += 1;
        }
    }
    (scanned, unchanged)
}

/// The pages of one submit, shared with the worker threads (`worker_pool`).
struct SharedPages<'a>(&'a [PageSlot]);
// SAFETY: the slots are disjoint, and the scan finishes before the state's lock is given up
unsafe impl Sync for SharedPages<'_> {}

/// Disjoint per-piece mutable access into an already-sized `&mut [T]` shared across
/// `worker_pool::run(pieces, ...)`, eliminating per-submit `Vec<Mutex<...>>` allocations and lock overhead.
struct DisjointSlots<T> {
    ptr: *mut T,
    #[cfg(debug_assertions)]
    len: usize,
}
// SAFETY: `worker_pool::run(pieces, ...)` hands out each `k in 0..pieces` at most once and joins
// every worker before returning, so each `slot_mut(k)` accesses a unique, disjoint `T`.
unsafe impl<T: Send> Sync for DisjointSlots<T> {}

impl<T> DisjointSlots<T> {
    #[inline]
    fn new(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            #[cfg(debug_assertions)]
            len: slice.len(),
        }
    }

    #[inline]
    unsafe fn slot_mut(&self, k: usize) -> &mut T {
        #[cfg(debug_assertions)]
        debug_assert!(k < self.len);
        &mut *self.ptr.add(k)
    }
}

trait ScanSink: ChunkEmit + Default + Send {
    fn clear_sink(&mut self);
    fn finish_serial(&mut self);
    fn finish_parallel(&mut self, slices: &mut [Self]);
}

impl ScanSink for Vec<(usize, usize)> {
    #[inline]
    fn clear_sink(&mut self) {
        self.clear();
    }

    #[inline]
    fn finish_serial(&mut self) {}

    #[inline]
    fn finish_parallel(&mut self, slices: &mut [Self]) {
        self.reserve(slices.iter().map(Vec::len).sum());
        for other in slices {
            if let Some((&first, rest)) = other.split_first() {
                push_run(self, first.0, first.1);
                self.extend_from_slice(rest);
            }
            other.clear();
        }
    }
}

impl ScanSink for ScanCapture {
    #[inline]
    fn clear_sink(&mut self) {
        self.clear();
    }

    #[inline]
    fn finish_serial(&mut self) {
        self.active_pieces = 0;
        self.spans.clear();
        self.spans.reserve(self.runs.len());
        let mut chunk = 0u32;
        for &(at, len) in &self.runs {
            self.spans.push(CapturedSpan { at, len, piece: CAPTURE_SERIAL_PIECE, chunk });
            chunk += (len / CHUNK) as u32;
        }
    }

    #[inline]
    fn finish_parallel(&mut self, slices: &mut [Self]) {
        debug_assert!(slices.len() < CAPTURE_SERIAL_PIECE as usize);
        let total_runs: usize = slices.iter().map(|s| s.runs.len()).sum();
        self.runs.reserve(total_runs);
        self.spans.clear();
        self.spans.reserve(total_runs);
        self.active_pieces = slices.len();
        // Zero-merge-copy: merge only tiny `runs` and record per-piece `CapturedSpan`s pointing
        // directly at worker slices `slices[piece_idx].{bytes, hashes}` without copying bytes or
        // hashes or shrinking workers before upload finishes.
        for (piece_idx, mine) in slices.iter().enumerate() {
            if let Some((&first, rest)) = mine.runs.split_first() {
                push_run(&mut self.runs, first.0, first.1);
                self.runs.extend_from_slice(rest);
                let piece = piece_idx as u16;
                let mut local_chunk = 0u32;
                for &(at, len) in &mine.runs {
                    self.spans.push(CapturedSpan { at, len, piece, chunk: local_chunk });
                    local_chunk += (len / CHUNK) as u32;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_page_slice_avx2_with<E: ChunkEmit>(slice: &[PageSlot], out: &mut E) {
    for (idx, p) in slice.iter().enumerate() {
        if let Some(next) = slice.get(idx + 1) {
            let np = next.cpu as *const i8;
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(np);
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(np.add(64));
        }
        let bytes = std::slice::from_raw_parts(p.cpu as *const u8, PAGE);
        scan_page_chunks_avx2_with(bytes, p.win, &*p.slot, 0, CHUNKS, out);
    }
}

unsafe fn scan_pages_impl<S: ScanSink>(
    pages: &[PageSlot],
    out: &mut S,
    scratch: &mut Vec<S>,
) -> Option<super::super::worker_pool::Shares> {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let scan_slice = |slice: &[PageSlot], dst: &mut S| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2 support verified above and caller guarantees valid page pointers and disjoint slots.
            unsafe { scan_page_slice_avx2_with(slice, dst) };
            return;
        }
        for p in slice {
            // SAFETY: caller guarantees `p.cpu` is readable for `PAGE` bytes and `p.slot` is valid.
            let (bytes, slot) = unsafe { (std::slice::from_raw_parts(p.cpu as *const u8, PAGE), &*p.slot) };
            scan_page_chunks_scalar_with(bytes, p.win, slot, 0, CHUNKS, dst);
        }
    };
    scan_pages_by(pages, out, scratch, scan_slice)
}

// Both capture policies share the existing split, worker pool, and ordered join.
#[inline]
unsafe fn scan_pages_by<S: ScanSink>(
    pages: &[PageSlot],
    out: &mut S,
    scratch: &mut Vec<S>,
    scan_slice: impl Fn(&[PageSlot], &mut S) + Sync,
) -> Option<super::super::worker_pool::Shares> {
    /// Minimum page count to engage the parallel worker pool (32 pages = 128 KiB).
    /// Adaptive slice sizing: 16 pages for 32..127-page submits, 32 pages for 128..383-page
    /// submits, and 64 pages for >= 384-page submits (keeping <= 32 pieces at 2048 pages).
    const SHARE_FROM: usize = 32;
    if pages.len() < SHARE_FROM {
        scan_slice(pages, out);
        out.finish_serial();
        return None;
    }
    let piece_len = if pages.len() < 128 {
        16usize
    } else if pages.len() < 384 {
        32usize
    } else {
        64usize
    };
    let pieces = pages.len().div_ceil(piece_len);
    if scratch.len() < pieces {
        scratch.resize_with(pieces, S::default);
    }
    let slots = DisjointSlots::new(&mut scratch[..pieces]);
    let shared = SharedPages(pages);
    let work = |k: usize| {
        // (the whole struct, not its field: that is what is Sync)
        let shared = &shared;
        let slots = &slots;
        let slice = &shared.0[k * piece_len..((k + 1) * piece_len).min(shared.0.len())];
        let mine = unsafe { slots.slot_mut(k) };
        mine.clear_sink();
        scan_slice(slice, mine);
    };
    let shares = super::super::worker_pool::run(pieces, &work);
    out.finish_parallel(&mut scratch[..pieces]);
    Some(shares)
}

/// Scan `pages` (`scan_page` on each, the bytes at their CPU address) reusing `scratch` per-piece
/// buffers with zero per-submit mutexes or heap allocations; the changed runs go to `out` as window
/// addresses, in their order.
pub(super) unsafe fn scan_pages_with_scratch(
    pages: &[PageSlot],
    out: &mut Vec<(usize, usize)>,
    scratch: &mut Vec<Vec<(usize, usize)>>,
) -> Option<super::super::worker_pool::Shares> {
    scan_pages_impl(pages, out, scratch)
}

mod scan_mask;

/// Single-pass volatile scan of `pages` into `ScanCapture`, producing sorted runs plus exact
/// 64-byte snapshot bytes and precomputed chunk hashes without a second title-memory read.
pub(super) unsafe fn scan_pages_captured_with_scratch(
    pages: &[PageSlot],
    out: &mut ScanCapture,
    scratch: &mut Vec<ScanCapture>,
) -> Option<super::super::worker_pool::Shares> {
    if scan_mask::enabled() {
        return scan_mask::scan(pages, out, scratch);
    }
    scan_pages_impl(pages, out, scratch)
}

/// Scan `pages` for a submit, choosing single-pass [`ScanCapture`] when `pages.len() <=
/// SCAN_CAPTURE_MAX_PAGES` and falling back cleanly to the non-capturing `scan_pages_with_scratch`
/// path on larger dense bursts so peak capture memory stays strictly bounded.
pub(super) unsafe fn scan_pages_for_submit(
    pages: &[PageSlot],
    scratch: &mut UploadScratch,
    out: &mut ScanCapture,
) -> (bool, Option<super::super::worker_pool::Shares>) {
    out.clear();
    if pages.is_empty() {
        return (false, None);
    }
    let use_capture = pages.len() <= SCAN_CAPTURE_MAX_PAGES;
    let shares = if use_capture {
        scan_pages_captured_with_scratch(pages, out, &mut scratch.scan_cap_outs)
    } else {
        scan_pages_with_scratch(pages, &mut out.runs, &mut scratch.scan_outs)
    };
    (use_capture, shares)
}

/// Standalone `scan_pages` wrapper for tests.
#[cfg(test)]
pub(super) unsafe fn scan_pages(pages: &[PageSlot], out: &mut Vec<(usize, usize)>) -> Option<super::super::worker_pool::Shares> {
    let mut scratch = Vec::new();
    scan_pages_with_scratch(pages, out, &mut scratch)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SmallRun {
    pub(super) at: usize,
    pub(super) len: usize,
    pub(super) window: usize,
    pub(super) win_base: usize,
    pub(super) cpu_src: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CapturedCopySpan {
    src_ptr: *const u8,
    dst_off: usize,
    len: usize,
}

#[derive(Default)]
pub(super) struct CopyHashScratch {
    /// `(from_job, to_job, piece_bytes)` ranges for parallel staging / copy+hash workers.
    pieces: Vec<(usize, usize, usize)>,
    outs: Vec<PieceHashes>,
    cap_hash_runs: Vec<PieceHashRun>,
    /// Coalesced contiguous `(src_ptr, dst_off, len)` staging-ring bursts built by
    /// `run_captured_copies` (merges adjacent small runs within the same capture piece without
    /// ever bridging clean 64B gaps in GPU destination memory).
    cap_copy_spans: Vec<CapturedCopySpan>,
}

#[derive(Default)]
pub(super) struct UploadScratch {
    /// Per-`State` cached scatter pipeline keyed by `ID3D12Device` raw pointer identity.
    scatter: Option<(usize, Option<Arc<super::super::scatter_upload::Scatter>>)>,
    staging_va: (usize, u64),
    window_vas: Vec<(usize, u64)>,
    small: Vec<SmallRun>,
    small_cap_chunks: Vec<(u16, usize)>,
    single: Vec<(usize, usize)>,
    cap_single: Vec<CapturedSpan>,
    pieces: Vec<super::super::scatter_upload::Piece>,
    jobs: Vec<UploadCopyJob>,
    uavs: Vec<usize>,
    places: Vec<u32>,
    pub(super) pages: Vec<PageSlot>,
    pub(super) scan_outs: Vec<Vec<(usize, usize)>>,
    pub(super) scan_captured: ScanCapture,
    pub(super) scan_cap_outs: Vec<ScanCapture>,
    copy_hash: CopyHashScratch,
}

impl UploadScratch {
    pub(super) fn capture_retained_bytes(&self) -> usize {
        self.scan_cap_outs.iter().fold(self.scan_captured.retained_bytes(), |acc, w| {
            acc.saturating_add(w.retained_bytes())
        })
    }

    /// Clear capture scratch and strictly bound total retained capacity across `scan_captured` +
    /// ALL `scan_cap_outs` entries (including inactive tail entries) to `<= MAX_RETAINED_CAPTURE_BYTES`.
    pub(super) fn trim_capture_retention(&mut self) {
        const WORKER_TRIM_MAX: usize = 256 << 10;
        const WORKER_TRIM_KEEP: usize = 128 << 10;
        self.scan_captured
            .shrink_to_budget(MAX_MAIN_CAPTURE_BYTES, KEEP_MAIN_CAPTURE_BYTES);
        for worker in &mut self.scan_cap_outs {
            worker.shrink_to_budget(WORKER_TRIM_MAX, WORKER_TRIM_KEEP);
        }
        if self.scan_cap_outs.len() > MAX_RETAINED_CAPTURE_WORKERS {
            self.scan_cap_outs.truncate(MAX_RETAINED_CAPTURE_WORKERS);
            self.scan_cap_outs.shrink_to(MAX_RETAINED_CAPTURE_WORKERS);
        }
        while self.capture_retained_bytes() > MAX_RETAINED_CAPTURE_BYTES {
            if self.scan_cap_outs.pop().is_none() {
                self.scan_captured = ScanCapture::default();
                break;
            }
        }
        if self.scan_outs.len() > 64 {
            self.scan_outs.truncate(64);
            self.scan_outs.shrink_to(64);
        }
        for out in &mut self.scan_outs {
            out.clear();
            if out.capacity() > 8_192 {
                out.shrink_to(2_048);
            }
        }
    }

    fn clear(&mut self) {
        self.small.clear();
        self.small_cap_chunks.clear();
        self.single.clear();
        self.cap_single.clear();
        self.pieces.clear();
        self.jobs.clear();
        self.uavs.clear();
        self.places.clear();
        self.pages.clear();
        self.copy_hash.pieces.clear();
        self.copy_hash.cap_hash_runs.clear();
        self.copy_hash.cap_copy_spans.clear();
        self.trim_capture_retention();
    }
}

#[inline]
fn find_window_cached(
    a: usize,
    window_count: usize,
    window_bounds: &impl Fn(usize) -> (usize, usize),
    last: &mut Option<(usize, usize, usize)>,
) -> Option<(usize, usize, usize)> {
    if let Some((i, b, end)) = *last {
        if a >= b && a < end {
            return Some((i, b, end));
        }
    }
    for i in 0..window_count {
        let (b, len) = window_bounds(i);
        let end = b.saturating_add(len);
        if a >= b && a < end {
            *last = Some((i, b, end));
            return Some((i, b, end));
        }
    }
    None
}

/// Partition `runs` into scatter-eligible `small` runs (with `(window, win_base, cpu_src)` resolved
/// in a single cached pass) and `single` copy runs, reusing both output buffers.
#[inline]
pub(super) fn partition_small_runs_with(
    runs: &[(usize, usize)],
    window_count: usize,
    window_bounds: impl Fn(usize) -> (usize, usize),
    mirrors_empty: bool,
    mut tile_cpu: impl FnMut(usize) -> usize,
    small: &mut Vec<SmallRun>,
    single: &mut Vec<(usize, usize)>,
) {
    small.clear();
    single.clear();
    let mut last_wi: Option<(usize, usize, usize)> = None;
    let mut last_tile: Option<(usize, usize)> = None;
    let mut lookup_tile = |t: usize| -> usize {
        if let Some((lt, ls)) = last_tile {
            if lt == t {
                return ls;
            }
        }
        let s = tile_cpu(t);
        last_tile = Some((t, s));
        s
    };
    for &(a, n) in runs {
        // (a run that ends in the next window is cut where the window ends, by the copies; one
        // whose CPU bytes are not in one piece is cut where they break, by the copies too)
        if n > 0 && n < SCATTER_RUN && a % CHUNK == 0 && n % CHUNK == 0 {
            if let Some((w, win_base, win_end)) = find_window_cached(a, window_count, &window_bounds, &mut last_wi) {
                if a.saturating_add(n) <= win_end {
                    if mirrors_empty {
                        small.push(SmallRun { at: a, len: n, window: w, win_base, cpu_src: a });
                        continue;
                    }
                    let t0 = a & !(TILE - 1);
                    let s0 = lookup_tile(t0);
                    let mut end = (t0 + TILE).min(a + n);
                    let mut contiguous = true;
                    while end < a + n {
                        if s0.checked_add(end - t0) != Some(lookup_tile(end)) {
                            contiguous = false;
                            break;
                        }
                        end = (end + TILE).min(a + n);
                    }
                    if contiguous {
                        small.push(SmallRun {
                            at: a,
                            len: n,
                            window: w,
                            win_base,
                            cpu_src: s0 + (a - t0),
                        });
                        continue;
                    }
                }
            }
        }
        single.push((a, n));
    }
}

/// Partition pre-captured `CapturedSpan` runs into scatter-eligible `small` runs and `single`
/// copy runs; because each piece buffer holds contiguous snapshot bytes, mirror boundaries never
/// fragment captured scatter runs.
#[inline]
fn partition_captured_small_runs(
    runs: &[CapturedSpan],
    cap: &ScanCapture,
    cap_outs: &[ScanCapture],
    window_count: usize,
    window_bounds: impl Fn(usize) -> (usize, usize),
    small: &mut Vec<SmallRun>,
    small_cap_chunks: &mut Vec<(u16, usize)>,
    single: &mut Vec<CapturedSpan>,
) {
    small.clear();
    small_cap_chunks.clear();
    single.clear();
    let mut last_wi: Option<(usize, usize, usize)> = None;
    for &sp in runs {
        let (a, n) = (sp.at, sp.len);
        if n > 0 && n < SCATTER_RUN && a % CHUNK == 0 && n % CHUNK == 0 && sp.chunk != u32::MAX {
            if let Some((w, win_base, win_end)) = find_window_cached(a, window_count, &window_bounds, &mut last_wi) {
                if a.saturating_add(n) <= win_end {
                    let piece_bytes = capture_piece_bytes(cap, cap_outs, sp.piece);
                    let chunk = sp.chunk as usize;
                    // SAFETY: `chunk * CHUNK + n <= piece_bytes.len()` by capture invariant.
                    let cpu_src = unsafe { piece_bytes.as_ptr().add(chunk * CHUNK) as usize };
                    small.push(SmallRun {
                        at: a,
                        len: n,
                        window: w,
                        win_base,
                        cpu_src,
                    });
                    small_cap_chunks.push((sp.piece, chunk));
                    continue;
                }
            }
        }
        single.push(sp);
    }
}

/// Each scatter job uses at least one chunk and one u32 table entry. Ring pressure
/// submits and drains the open batch before more pieces are added. This only bounds
/// the initial reservation, so ordinary copies can still append to a mixed batch.
#[inline]
fn scatter_job_reserve(runs: usize, staging_cap: usize) -> usize {
    runs.min(staging_cap / (CHUNK + std::mem::size_of::<u32>()))
}

#[derive(Clone, Copy)]
struct UploadCopyJob {
    at: usize,
    src: usize,
    off: u32,
    n: u32,
    /// Backing capture piece (`CAPTURE_SERIAL_PIECE` for serial `cap` or uncaptured copy+hash;
    /// `0..active_pieces` for parallel worker piece `scan_cap_outs[cap_piece as usize]`).
    cap_piece: u16,
    /// Chunk index into the backing piece's `{bytes, hashes}` (`u32::MAX` for copy+hash).
    cap_chunk: u32,
}

impl UploadCopyJob {
    /// Only ring-relative offsets, lengths and local capture indices are narrowed.
    /// Keep both guest and host addresses full width, including for mirrored tiles.
    #[inline]
    fn new(at: usize, src: usize, off: usize, n: usize, cap_piece: u16, cap_chunk: usize) -> Self {
        const _: () = assert!(STAGING <= u32::MAX as usize);
        assert!(off <= STAGING && n <= STAGING - off, "copy exceeds staging ring maximum");
        let cap_chunk = if cap_chunk == usize::MAX {
            u32::MAX
        } else {
            assert!(cap_chunk < u32::MAX as usize, "capture index collides with copy+hash marker");
            cap_chunk as u32
        };
        Self { at, src, off: off as u32, n: n as u32, cap_piece, cap_chunk }
    }

    #[inline]
    fn offset(&self) -> usize {
        self.off as usize
    }

    #[inline]
    fn len(&self) -> usize {
        self.n as usize
    }
}

const _: () = assert!(CHUNK == 8 * std::mem::size_of::<u64>());

/// Scalar single-read copy + hash of one `CHUNK` (64 bytes) from `src` to `dst` using volatile
/// loads so LLVM cannot reload `src` twice under concurrent CPU writes, guaranteeing
/// `hashed bytes === copied bytes` without reading back from write-combined memory.
///
/// # Safety
/// `src` must be valid for reading `CHUNK` bytes, `dst` must be valid for writing `CHUNK` bytes,
/// and `[src, src + CHUNK)` must not overlap `[dst, dst + CHUNK)`.
#[inline(always)]
unsafe fn copy_and_hash_chunk_scalar(src: *const u8, dst: *mut u8) -> u64 {
    if (src as usize) & (std::mem::align_of::<u64>() - 1) == 0 {
        // SAFETY: `src` is 8-byte aligned and valid for `CHUNK == 8 * size_of::<u64>()` bytes.
        let p = src.cast::<u64>();
        let words = [
            std::ptr::read_volatile(p.add(0)),
            std::ptr::read_volatile(p.add(1)),
            std::ptr::read_volatile(p.add(2)),
            std::ptr::read_volatile(p.add(3)),
            std::ptr::read_volatile(p.add(4)),
            std::ptr::read_volatile(p.add(5)),
            std::ptr::read_volatile(p.add(6)),
            std::ptr::read_volatile(p.add(7)),
        ];
        let hash = hash_words([
            u64::from_le(words[0]),
            u64::from_le(words[1]),
            u64::from_le(words[2]),
            u64::from_le(words[3]),
            u64::from_le(words[4]),
            u64::from_le(words[5]),
            u64::from_le(words[6]),
            u64::from_le(words[7]),
        ]);
        // SAFETY: `words` holds the exact `CHUNK` native-order bytes loaded from `src`, and `dst`
        // is valid for writing `CHUNK` non-overlapping bytes.
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), dst, CHUNK);
        hash
    } else {
        let mut raw = [0u8; CHUNK];
        for (i, slot) in raw.iter_mut().enumerate() {
            // SAFETY: `src` is valid for `CHUNK` bytes and `u8` has alignment 1.
            *slot = std::ptr::read_volatile(src.add(i));
        }
        let hash = chunk_hash(&raw);
        // SAFETY: `raw` holds `CHUNK` initialized bytes and `dst` is valid for writing `CHUNK`
        // non-overlapping bytes.
        std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, CHUNK);
        hash
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, packed)]
struct UnalignedM256(std::arch::x86_64::__m256i);

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(std::mem::align_of::<UnalignedM256>() == 1);
    assert!(std::mem::size_of::<UnalignedM256>() == 32);
};

/// AVX2 single-read 256-bit copy + hash of one `CHUNK` (64 bytes):
/// performs two volatile unaligned 256-bit loads (`vmovdqu`), emits two back-to-back 256-bit stores
/// into write-combined staging `dst` (filling a full 64-byte WC line), and hashes the exact same
/// register snapshot via `hash_m256_pair` (100% bit-identical with `copy_and_hash_chunk_scalar`,
/// zero stack STLF stall, never re-reading `src` or reading back from `dst`).
///
/// # Safety
/// Caller must guarantee AVX2 support, `src` valid for reading `CHUNK` bytes, `dst` valid for
/// writing `CHUNK` bytes, and `[src, src + CHUNK)` non-overlapping with `[dst, dst + CHUNK)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_and_hash_chunk_avx2(src: *const u8, dst: *mut u8) -> u64 {
    use std::arch::x86_64::*;
    // SAFETY: `UnalignedM256` has alignment 1 and size 32; volatile loads prevent LLVM from
    // rematerializing or duplicating the read under concurrent CPU stores.
    let v0 = std::ptr::read_volatile(src.cast::<UnalignedM256>()).0;
    let v1 = std::ptr::read_volatile(src.add(32).cast::<UnalignedM256>()).0;
    _mm256_storeu_si256(dst.cast::<__m256i>(), v0);
    _mm256_storeu_si256(dst.add(32).cast::<__m256i>(), v1);
    hash_m256_pair(v0, v1)
}

#[cfg(test)]
#[inline]
unsafe fn copy_and_hash_job_scalar(job: UploadCopyJob, staging: *mut u8, updates: &mut Vec<HashUpdate>) {
    let mut out = PieceHashes::default();
    copy_and_hash_job_runs_scalar(job, staging, &mut out);
    out.push_updates(updates);
}

#[inline]
unsafe fn copy_and_hash_job_runs_scalar(job: UploadCopyJob, staging: *mut u8, out: &mut PieceHashes) {
    if job.len() == 0 {
        return;
    }
    let first = job.at.next_multiple_of(CHUNK);
    let hi = (job.at + job.len()) & !(CHUNK - 1);
    if first >= hi {
        std::ptr::copy_nonoverlapping(job.src as *const u8, staging.add(job.offset()), job.len());
        return;
    }
    let head = first - job.at;
    if head > 0 {
        std::ptr::copy_nonoverlapping(job.src as *const u8, staging.add(job.offset()), head);
    }
    let count = (hi - first) / CHUNK;
    let start = out.hashes.len();
    out.hashes.reserve(count);
    let mut out_ptr = out.hashes.as_mut_ptr().add(start);
    let mut c = first;
    let mut off = head;
    while c < hi {
        let hash = copy_and_hash_chunk_scalar((job.src + off) as *const u8, staging.add(job.offset() + off));
        out_ptr.write(hash);
        out_ptr = out_ptr.add(1);
        c += CHUNK;
        off += CHUNK;
    }
    out.hashes.set_len(start + count);
    out.runs.push(HashRun { at: first, start, count });
    let tail = job.len() - off;
    if tail > 0 {
        std::ptr::copy_nonoverlapping((job.src + off) as *const u8, staging.add(job.offset() + off), tail);
    }
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_and_hash_job_avx2(job: UploadCopyJob, staging: *mut u8, updates: &mut Vec<HashUpdate>) {
    let mut out = PieceHashes::default();
    copy_and_hash_job_runs_avx2(job, staging, &mut out);
    out.push_updates(updates);
}

/// AVX2 single-read copy + hash of one `UploadCopyJob` emitting one `HashRun` plus contiguous
/// `u64` hashes, keeping the entire loop inside one `#[target_feature(enable = "avx2")]` body so
/// `vzeroupper` occurs once per batch instead of per 64-byte chunk.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn copy_and_hash_job_runs_avx2(job: UploadCopyJob, staging: *mut u8, out: &mut PieceHashes) {
    if job.len() == 0 {
        return;
    }
    let first = job.at.next_multiple_of(CHUNK);
    let hi = (job.at + job.len()) & !(CHUNK - 1);
    if first >= hi {
        std::ptr::copy_nonoverlapping(job.src as *const u8, staging.add(job.offset()), job.len());
        return;
    }
    let head = first - job.at;
    if head > 0 {
        std::ptr::copy_nonoverlapping(job.src as *const u8, staging.add(job.offset()), head);
    }
    let count = (hi - first) / CHUNK;
    let start = out.hashes.len();
    out.hashes.reserve(count);
    let mut out_ptr = out.hashes.as_mut_ptr().add(start);
    let mut c = first;
    let mut off = head;
    while c < hi {
        let hash = copy_and_hash_chunk_avx2((job.src + off) as *const u8, staging.add(job.offset() + off));
        out_ptr.write(hash);
        out_ptr = out_ptr.add(1);
        c += CHUNK;
        off += CHUNK;
    }
    out.hashes.set_len(start + count);
    out.runs.push(HashRun { at: first, start, count });
    let tail = job.len() - off;
    if tail > 0 {
        std::ptr::copy_nonoverlapping((job.src + off) as *const u8, staging.add(job.offset() + off), tail);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_and_hash_jobs_avx2(jobs: &[UploadCopyJob], staging: *mut u8, out: &mut PieceHashes) {
    for &job in jobs {
        copy_and_hash_job_runs_avx2(job, staging, out);
    }
}

/// Read each aligned `CHUNK` once via volatile loads, hash those exact bytes, and write the same
/// bytes into write-combined `staging` (guaranteeing `hashed bytes === copied bytes` even under a
/// concurrent title CPU store, without reading back from write-combined memory). Partial chunks at
/// either end are copied directly without publishing hashes.
#[cfg(test)]
#[inline]
unsafe fn copy_and_hash_job(job: UploadCopyJob, staging: *mut u8, updates: &mut Vec<HashUpdate>) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        copy_and_hash_job_avx2(job, staging, updates);
        return;
    }
    copy_and_hash_job_scalar(job, staging, updates);
}

fn partition_job_pieces(jobs: &[UploadCopyJob], total: usize, pieces: &mut Vec<(usize, usize, usize)>) -> usize {
    let target_bytes = (total / 8).max(64 << 10);
    let target_jobs = (jobs.len() / 8).max(64);
    pieces.clear();
    let (mut from, mut bytes, mut count) = (0usize, 0usize, 0usize);
    for (k, j) in jobs.iter().enumerate() {
        bytes += j.len();
        count += 1;
        if bytes >= target_bytes || count >= target_jobs {
            pieces.push((from, k + 1, bytes));
            from = k + 1;
            bytes = 0;
            count = 0;
        }
    }
    if from < jobs.len() {
        pieces.push((from, jobs.len(), bytes));
    }
    pieces.len()
}

/// Coalesce adjacent captured staging copies within the same capture piece whose source pointer
/// (`job.src as *const u8`) AND destination offset in write-combined `staging` (`job.off`) are
/// both strictly contiguous.
///
/// Safety: clean 64-byte gaps inside dirty 4 KiB pages are NEVER bridged or uploaded to GPU
/// memory (`places` still writes each run's exact GPU address), because GPU shaders can write
/// neighboring 64-byte chunks within the same 4 KiB page. Requiring matching `cap_piece` ensures
/// coalesced spans never cross between distinct worker heap allocations.
#[cfg(test)]
fn coalesce_captured_copy_spans(jobs: &[UploadCopyJob], out: &mut Vec<CapturedCopySpan>) {
    out.clear();
    let mut last_piece = 0u16;
    for &job in jobs {
        let src_ptr = job.src as *const u8;
        let dst_off = job.offset();
        let len = job.len();
        if let Some(last) = out.last_mut() {
            if last_piece == job.cap_piece
                && last.src_ptr.wrapping_add(last.len) == src_ptr
                && last.dst_off + last.len == dst_off
            {
                last.len += len;
                continue;
            }
        }
        last_piece = job.cap_piece;
        out.push(CapturedCopySpan { src_ptr, dst_off, len });
    }
}

/// Partition `spans` into balanced `(from_span, to_span, bytes)` slices for parallel WC staging.
/// When a single coalesced span is large (`>= 512 KiB`), splits it into 64 KiB-aligned sub-spans
/// in `spans` first so parallel workers still saturate write-combined staging bandwidth.
fn partition_captured_spans(
    spans: &mut Vec<CapturedCopySpan>,
    total: usize,
    pieces: &mut Vec<(usize, usize, usize)>,
) -> usize {
    const MIN_PIECE_BYTES: usize = 64 << 10;
    pieces.clear();
    if spans.is_empty() || total < MIN_PIECE_BYTES * 2 {
        return 1;
    }
    const MAX_PIECES: usize = 8;
    let want = (total / MIN_PIECE_BYTES).min(MAX_PIECES);
    if want <= 1 {
        return 1;
    }
    let target = total.div_ceil(want).max(MIN_PIECE_BYTES).next_multiple_of(CHUNK);
    if spans.iter().any(|s| s.len > target) {
        let orig = std::mem::take(spans);
        spans.reserve(orig.len() + want);
        for mut sp in orig {
            while sp.len > target {
                spans.push(CapturedCopySpan { src_ptr: sp.src_ptr, dst_off: sp.dst_off, len: target });
                sp.src_ptr = sp.src_ptr.wrapping_add(target);
                sp.dst_off += target;
                sp.len -= target;
            }
            if sp.len > 0 {
                spans.push(sp);
            }
        }
    }
    let mut from = 0usize;
    let mut bytes = 0usize;
    for (idx, sp) in spans.iter().enumerate() {
        bytes += sp.len;
        if bytes >= target && pieces.len() + 1 < want && idx + 1 < spans.len() {
            pieces.push((from, idx + 1, bytes));
            from = idx + 1;
            bytes = 0;
        }
    }
    if from < spans.len() {
        pieces.push((from, spans.len(), bytes));
    }
    pieces.len()
}

/// Fold a captured job into both plans in one pass. Staging can be packed
/// across clean GPU gaps. Published hashes must never bridge those gaps.
#[inline]
fn plan_capture_job(job: UploadCopyJob, scratch: &mut CopyHashScratch) {
    debug_assert!(job.cap_chunk != u32::MAX && job.at % CHUNK == 0 && job.len() % CHUNK == 0);
    let src_ptr = job.src as *const u8;
    let same_piece = scratch.cap_hash_runs.last().is_some_and(|last| last.piece == job.cap_piece);
    match scratch.cap_copy_spans.last_mut() {
        Some(last) if same_piece
            && last.src_ptr.wrapping_add(last.len) == src_ptr
            && last.dst_off + last.len == job.offset() => last.len += job.len(),
        _ => scratch.cap_copy_spans.push(CapturedCopySpan { src_ptr, dst_off: job.offset(), len: job.len() }),
    }
    let start = job.cap_chunk as usize;
    let count = job.len() / CHUNK;
    match scratch.cap_hash_runs.last_mut() {
        Some(last) if same_piece
            && last.at + last.count * CHUNK == job.at
            && last.start + last.count == start => last.count += count,
        _ => scratch.cap_hash_runs.push(PieceHashRun { piece: job.cap_piece, at: job.at, start, count }),
    }
}

unsafe fn run_captured_copies(
    jobs: &mut Vec<UploadCopyJob>,
    staging: *mut u8,
    scratch: &mut CopyHashScratch,
) {
    scratch.cap_hash_runs.clear();
    scratch.cap_copy_spans.clear();
    scratch.cap_hash_runs.reserve(jobs.len());
    for &job in jobs.iter() {
        plan_capture_job(job, scratch);
    }
    jobs.clear();
    stage_capture_plan(staging, scratch);
}

mod stage_slices;

/// Stage from owned capture buffers only after ring space is secured.
unsafe fn stage_capture_plan(staging: *mut u8, scratch: &mut CopyHashScratch) {
    if let Some(bytes) = stage_slices::threshold() {
        // The same lifetime and disjointness rules apply as for the original copy plan below.
        stage_slices::stage_capture_spans(staging, &scratch.cap_copy_spans, bytes);
        return;
    }
    const SHARE_FROM_BYTES: usize = 512 << 10;
    let total = scratch.cap_copy_spans.iter().map(|sp| sp.len).sum::<usize>();
    if total < SHARE_FROM_BYTES
        || partition_captured_spans(&mut scratch.cap_copy_spans, total, &mut scratch.pieces) <= 1
    {
        for &sp in scratch.cap_copy_spans.iter() {
            std::ptr::copy_nonoverlapping(sp.src_ptr, staging.add(sp.dst_off), sp.len);
        }
        return;
    }
    struct CopyWork<'a>(&'a [CapturedCopySpan], *mut u8);
    // SAFETY: Every `sp.src_ptr` points into immutable captured host snapshots (`cap.bytes` or
    // `scan_cap_outs[k].bytes`) alive for the call duration and `cap_copy_spans` write disjoint
    // intervals in `staging`.
    unsafe impl Sync for CopyWork<'_> {}
    let work = CopyWork(&scratch.cap_copy_spans, staging);
    let pieces: &[(usize, usize, usize)] = &scratch.pieces;
    super::super::worker_pool::run(pieces.len(), &|k| {
        let work = &work;
        let (start, end, _) = pieces[k];
        for &sp in &work.0[start..end] {
            std::ptr::copy_nonoverlapping(sp.src_ptr, work.1.add(sp.dst_off), sp.len);
        }
    });
}

/// Hash aligned chunks and copy them from the title's memory into the staging ring in one
/// single-read pass, writing contiguous `HashRun` + flat `u64` hashes directly into
/// `scratch.outs[..active_pieces]` so the caller publishes straight from reused buffers without
/// per-submit heap allocs or per-chunk `HashUpdate` decoding.
/// Returns `active_pieces` (`0` when `jobs` is empty, `1` on the serial fast path, `> 1` when
/// parallelized via `worker_pool::run`).
unsafe fn run_copies_and_hash_into_scratch(
    jobs: &mut Vec<UploadCopyJob>,
    staging: *mut u8,
    scratch: &mut CopyHashScratch,
) -> usize {
    /// Serial-vs-parallel copy+hash crossover (128 KiB of byte + per-job work) so medium fragmented
    /// sparse uploads fan out across worker cores instead of running single-threaded.
    const SHARE_FROM_WORK_BYTES: usize = 128 << 10;
    if jobs.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let run_slice = |piece_jobs: &[UploadCopyJob], st: *mut u8, dst: &mut PieceHashes| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2 support verified above and caller guarantees valid non-overlapping spans.
            unsafe { copy_and_hash_jobs_avx2(piece_jobs, st, dst) };
            return;
        }
        for &job in piece_jobs {
            // SAFETY: caller guarantees valid non-overlapping job spans into `st`.
            unsafe { copy_and_hash_job_runs_scalar(job, st, dst) };
        }
    };
    let total: usize = jobs.iter().map(UploadCopyJob::len).sum();
    let work_bytes = total.saturating_add(jobs.len().saturating_mul(CHUNK));
    if work_bytes < SHARE_FROM_WORK_BYTES || jobs.len() < 2 {
        if scratch.outs.is_empty() {
            scratch.outs.push(PieceHashes::default());
        }
        let out = &mut scratch.outs[0];
        out.clear();
        out.runs.reserve(jobs.len());
        out.hashes.reserve(total / CHUNK);
        run_slice(jobs, staging, out);
        jobs.clear();
        return 1;
    }
    // Balance pieces by byte volume (min 64 KiB/piece so every woken worker does real WC streaming).
    let piece_count = partition_job_pieces(jobs, total, &mut scratch.pieces);
    if piece_count <= 1 {
        if scratch.outs.is_empty() {
            scratch.outs.push(PieceHashes::default());
        }
        let out = &mut scratch.outs[0];
        out.clear();
        out.runs.reserve(jobs.len());
        out.hashes.reserve(total / CHUNK);
        run_slice(jobs, staging, out);
        jobs.clear();
        return 1;
    }
    if scratch.outs.len() < piece_count {
        scratch.outs.resize_with(piece_count, PieceHashes::default);
    }
    struct Staging(*mut u8);
    // SAFETY: the copies go to disjoint pieces of the ring, all from the caller's job list
    unsafe impl Sync for Staging {}
    let st = Staging(staging);
    let list: &[UploadCopyJob] = jobs;
    let pieces: &[(usize, usize, usize)] = &scratch.pieces;
    let slots = DisjointSlots::new(&mut scratch.outs[..piece_count]);
    super::super::worker_pool::run(piece_count, &|k| {
        let st = &st;
        let slots = &slots;
        let (start, end, piece_bytes) = pieces[k];
        let piece_jobs = &list[start..end];
        let mine = unsafe { slots.slot_mut(k) };
        mine.clear();
        mine.runs.reserve(piece_jobs.len());
        mine.hashes.reserve(piece_bytes / CHUNK);
        run_slice(piece_jobs, st.0, mine);
    });
    jobs.clear();
    piece_count
}

#[cfg(test)]
unsafe fn run_copies_and_hash_with_scratch(
    jobs: &mut Vec<UploadCopyJob>,
    staging: *mut u8,
    updates: &mut Vec<HashUpdate>,
    scratch: &mut CopyHashScratch,
) -> usize {
    let active_pieces = run_copies_and_hash_into_scratch(jobs, staging, scratch);
    let total_updates: usize = scratch.outs[..active_pieces].iter().map(|p| p.hashes.len()).sum();
    updates.reserve(total_updates);
    for mine in &mut scratch.outs[..active_pieces] {
        mine.push_updates(updates);
        mine.clear();
    }
    active_pieces
}

#[cfg(test)]
unsafe fn run_copies_and_hash(jobs: &mut Vec<UploadCopyJob>, staging: *mut u8, updates: &mut Vec<HashUpdate>) {
    let mut scratch = CopyHashScratch::default();
    let _ = run_copies_and_hash_with_scratch(jobs, staging, updates, &mut scratch);
}

#[cfg(test)]
mod upload_hash_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn compact_upload_job_preserves_addresses_capture_marker_and_ring_wrap() {
        assert_eq!(std::mem::size_of::<UploadCopyJob>(), 32);
        let at = 1usize << 36;
        let src = 1usize << 42;
        let last_chunk = SCAN_CAPTURE_MAX_PAGES * PAGE / CHUNK - 1;
        for mb in MIN_STAGING_MB..=MAX_STAGING_MB {
            let cap = mb << 20;
            let write = 1024 * cap as u64 - CHUNK as u64;
            let tail = prepare_dirty_copy(at, CHUNK, at, TILE, write, cap);
            let job = UploadCopyJob::new(at, src, tail.staging_offset, tail.bytes, CAPTURE_SERIAL_PIECE, last_chunk);
            assert_eq!((job.at, job.src), (at, src));
            assert_eq!((job.offset(), job.len()), (cap - CHUNK, CHUNK));
            assert_eq!((job.cap_piece, job.cap_chunk as usize), (CAPTURE_SERIAL_PIECE, last_chunk));
            let wrapped = prepare_dirty_copy(at, 2 * CHUNK, at, TILE, write, cap);
            let plain = UploadCopyJob::new(at, src, wrapped.staging_offset, wrapped.bytes, CAPTURE_SERIAL_PIECE, usize::MAX);
            assert_eq!((plain.offset(), plain.len(), plain.cap_chunk), (0, 2 * CHUNK, u32::MAX));
        }
    }

    #[test]
    #[should_panic(expected = "copy exceeds staging ring maximum")]
    fn compact_upload_job_rejects_range_past_ring_end() {
        UploadCopyJob::new(0, 0, STAGING - 1, 2, CAPTURE_SERIAL_PIECE, usize::MAX);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    #[should_panic(expected = "capture index collides with copy+hash marker")]
    fn compact_upload_job_rejects_capture_marker_collision() {
        UploadCopyJob::new(0, 0, 0, CHUNK, 0, u32::MAX as usize);
    }

    #[test]
    fn compact_upload_job_reservation_covers_one_ring_of_scatter_pieces() {
        use super::super::super::scatter_upload::Scatter;
        for mb in MIN_STAGING_MB..=MAX_STAGING_MB {
            let cap = mb << 20;
            let bound = scatter_job_reserve(usize::MAX, cap);
            assert_eq!(scatter_job_reserve(SCATTER_FROM, cap), SCATTER_FROM);
            // One chunk per run packs the most jobs. Full pieces have no table padding.
            let bytes = |n: usize| {
                (n / SCATTER_CHUNKS) * Scatter::bytes(SCATTER_CHUNKS) + Scatter::bytes(n % SCATTER_CHUNKS)
            };
            assert!(bytes(bound + 1) > cap);
            assert!(bytes(bound) < cap + CHUNK);
        }
    }

    #[test]
    fn run_copies_and_hash_matches_reference_serial_across_stripes_and_parallel_batches() {
        // Test unaligned start/end, multi-stripe (> 16 KiB) jobs, and >= 128 parallel jobs.
        let mut src = vec![0u8; 96 << 10];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131)) ^ (i >> 3)) as u8;
        }
        let mut staging = vec![0u8; 96 << 10];

        let mut specs: Vec<(usize, usize, usize, usize)> = vec![
            // (window_at, src_off, dst_off, len)
            (100, 100, 0, 20_000), // unaligned start/end + crosses 16 KiB STRIPE boundary
            (32_768, 32_768, 20_480, 40_960), // aligned multi-stripe
        ];
        // Add 140 small runs to cross `SHARE_FROM_JOBS = 128` parallel worker threshold.
        for k in 0..140usize {
            let at = 65_536 + k * 256;
            let src_off = (k * 256) % (32 << 10);
            let dst_off = 61_440 + k * 256;
            specs.push((at, src_off, dst_off, 256));
        }

        let mut expected_updates = Vec::new();
        let mut expected_staging = vec![0u8; staging.len()];
        let mut jobs = Vec::new();
        for &(at, src_off, dst_off, n) in &specs {
            let mut c = at.next_multiple_of(CHUNK);
            let hi = (at + n) & !(CHUNK - 1);
            while c < hi {
                let s = src_off + (c - at);
                expected_updates.push(HashUpdate { at: c, hash: chunk_hash(&src[s..s + CHUNK]) });
                c += CHUNK;
            }
            expected_staging[dst_off..dst_off + n].copy_from_slice(&src[src_off..src_off + n]);
            jobs.push(UploadCopyJob::new(
                at, unsafe { src.as_ptr().add(src_off) } as usize,
                dst_off, n, CAPTURE_SERIAL_PIECE, usize::MAX,
            ));
        }

        let mut actual_updates = Vec::new();
        unsafe {
            run_copies_and_hash(&mut jobs, staging.as_mut_ptr(), &mut actual_updates);
        }
        assert!(jobs.is_empty());
        assert_eq!(staging, expected_staging);
        assert_eq!(actual_updates.len(), expected_updates.len());
        for (a, e) in actual_updates.iter().zip(expected_updates.iter()) {
            assert_eq!((a.at, a.hash), (e.at, e.hash));
        }
    }

    #[test]
    fn copy_and_hash_job_handles_aligned_and_unaligned_src_identically() {
        let mut backing = vec![0u8; 4 * CHUNK + 16];
        for (i, b) in backing.iter_mut().enumerate() {
            *b = (i.wrapping_mul(73) ^ 0x5A) as u8;
        }
        // Exercise every alignment residue mod 8 (0 = aligned u64 volatile path, 1..8 = u8 fallback).
        for align_off in 0..8usize {
            let mut staging = vec![0xCCu8; 2 * CHUNK];
            let mut updates = Vec::new();
            let job = UploadCopyJob::new(
                0x10_0000, unsafe { backing.as_ptr().add(align_off) } as usize,
                0, 2 * CHUNK, CAPTURE_SERIAL_PIECE, usize::MAX,
            );
            unsafe {
                copy_and_hash_job(job, staging.as_mut_ptr(), &mut updates);
            }
            let expected = &backing[align_off..align_off + 2 * CHUNK];
            assert_eq!(staging.as_slice(), expected, "staging mismatch at alignment offset {align_off}");
            assert_eq!(updates.len(), 2);
            assert_eq!(updates[0], HashUpdate { at: 0x10_0000, hash: chunk_hash(&expected[..CHUNK]) });
            assert_eq!(
                updates[1],
                HashUpdate { at: 0x10_0000 + CHUNK, hash: chunk_hash(&expected[CHUNK..2 * CHUNK]) }
            );
        }
    }

    #[test]
    fn scan_page_preserves_exact_64b_coherence_never_bridging_clean_gaps() {
        let base = 0x40_0000usize;
        // Case 1: `slot == None` (never sent non-zero) with dirty chunks 0, 2, 3, 63 separated by
        // clean 64-byte and 128-byte zero chunks (which may hold GPU-written data!).
        let mut page = vec![0u8; PAGE];
        page[0] = 0x11;
        page[2 * CHUNK + 7] = 0x22;
        page[3 * CHUNK + 63] = 0x33;
        page[63 * CHUNK] = 0x44;

        let slot: Option<Box<[u64; CHUNKS]>> = None;
        let mut out = Vec::new();
        scan_page(&page, base, &slot, &mut out);
        assert!(slot.is_none(), "scan_page must not allocate sent hashes before submission");
        // Chunks 2 and 3 coalesce into 128 B; clean chunk 1 (64 B gap) and trailing zero chunks
        // 4..63 MUST NOT be bridged or uploaded!
        assert_eq!(
            out,
            vec![
                (base, CHUNK),
                (base + 2 * CHUNK, 2 * CHUNK),
                (base + 63 * CHUNK, CHUNK),
            ]
        );

        // Case 2: `slot == Some(sent)` matching `page`, then mutate chunks 1 and 3 (leaving
        // chunk 2 clean between them, e.g. GPU-written counter). Clean chunk 2 must NOT be bridged.
        let mut sent = Box::new(ZERO_HASHES);
        for (k, c) in page.chunks_exact(CHUNK).enumerate() {
            sent[k] = chunk_hash(c);
        }
        let slot = Some(sent);
        out.clear();
        scan_page(&page, base, &slot, &mut out);
        assert!(out.is_empty(), "unchanged page must emit zero runs");

        page[1 * CHUNK + 4] = 0xAA;
        page[3 * CHUNK + 8] = 0xBB;
        page[4 * CHUNK + 12] = 0xCC;
        scan_page(&page, base, &slot, &mut out);
        assert_eq!(
            out,
            vec![
                (base + 1 * CHUNK, CHUNK),
                (base + 3 * CHUNK, 2 * CHUNK),
            ]
        );
    }

    #[test]
    fn scan_pages_parallel_matches_serial_with_cross_piece_boundary_coalescing() {
        // 448 pages (> SHARE_FROM = 384) crossing multiple 64-page worker piece boundaries (63->64,
        // 127->128, 191->192, ...) with contiguous dirty tail+head chunks across piece boundaries.
        const NUM_PAGES: usize = 448;
        let mut mem = vec![0u8; NUM_PAGES * PAGE];
        for p in 0..NUM_PAGES {
            let off = p * PAGE;
            if p % 64 == 63 || p % 64 == 0 {
                // Make last chunk of page 63 and first chunk of page 64 both dirty so parallel
                // piece merge MUST coalesce them into one contiguous 128-byte run!
                mem[off + (CHUNKS - 1) * CHUNK] = (p + 1) as u8;
                mem[off] = (p + 7) as u8;
            } else if p % 5 == 0 {
                mem[off + 2 * CHUNK] = 0x55;
                mem[off + 4 * CHUNK] = 0x66; // 64 B clean gap at chunk 3 must stay unbridged
            }
        }
        let win_base = 0x8000_0000usize;
        let mut slots_par: Vec<Option<Box<[u64; CHUNKS]>>> = (0..NUM_PAGES).map(|_| None).collect();
        let mut slots_ser: Vec<Option<Box<[u64; CHUNKS]>>> = (0..NUM_PAGES).map(|_| None).collect();
        // Pre-populate half of the slots as `Some(ZERO_HASHES)` to exercise both `scan_page` arms.
        for p in (0..NUM_PAGES).step_by(2) {
            slots_par[p] = Some(Box::new(ZERO_HASHES));
            slots_ser[p] = Some(Box::new(ZERO_HASHES));
        }
        let page_slots: Vec<PageSlot> = (0..NUM_PAGES)
            .map(|p| PageSlot {
                cpu: unsafe { mem.as_ptr().add(p * PAGE) } as usize,
                win: win_base + p * PAGE,
                slot: &mut slots_par[p] as *mut _,
            })
            .collect();

        let mut par_runs = Vec::new();
        let shares = unsafe { scan_pages(&page_slots, &mut par_runs) };
        assert!(shares.is_some(), "448 pages must engage parallel scan_pages");

        let mut ser_runs = Vec::new();
        for p in 0..NUM_PAGES {
            scan_page(&mem[p * PAGE..(p + 1) * PAGE], win_base + p * PAGE, &slots_ser[p], &mut ser_runs);
        }
        assert_eq!(par_runs, ser_runs, "parallel scan_pages must be bit-identical to serial");
        // Verify cross-piece boundary (page 63 last chunk + page 64 first chunk) actually coalesced!
        let boundary = win_base + 64 * PAGE - CHUNK;
        assert!(
            par_runs.iter().any(|&(a, n)| a == boundary && n == 2 * CHUNK),
            "contiguous dirty chunks across piece boundary 63->64 must coalesce"
        );
    }

    #[test]
    fn publish_hash_updates_keeps_zero_slots_unallocated_and_publishes_mixed_and_existing_slots() {
        let tile = 0x100_0000usize;
        let mut mapped: FxHashMap<usize, TileEntry> = FxHashMap::default();
        mapped.insert(
            tile,
            TileEntry {
                pool: (0, 0),
                holes: 0,
                not_rw: 0,
                sent: std::array::from_fn(|_| None),
                src: 0,
                gen: 0,
                gpu_written: false,
                not_before: 0,
                sent_rev: 0,
                last_used_submit: 0,
            },
        );
        // Page 0: all ZERO_HASH updates on `None` slot -> must remain `None` (no Box allocation).
        // Page 1: leading ZERO_HASH followed by non-zero hash on `None` slot -> allocates & sets exact chunk.
        // Page 2: pre-allocated `Some` slot -> updates in place including writing ZERO_HASH back.
        let mut p2 = Box::new(ZERO_HASHES);
        p2[5] = 0x1234;
        mapped.get_mut(&tile).unwrap().sent[2] = Some(p2);

        let updates = [
            HashUpdate { at: tile, hash: ZERO_HASH },
            HashUpdate { at: tile + CHUNK, hash: ZERO_HASH },
            HashUpdate { at: tile + PAGE, hash: ZERO_HASH },
            HashUpdate { at: tile + PAGE + 3 * CHUNK, hash: 0xDEAD_BEEF },
            HashUpdate { at: tile + 2 * PAGE + 5 * CHUNK, hash: ZERO_HASH },
            HashUpdate { at: tile + 2 * PAGE + 6 * CHUNK, hash: 0xCAFE_BABE },
        ];
        publish_hash_updates(&mut mapped, &updates);

        let entry = &mapped[&tile];
        assert!(entry.sent[0].is_none(), "zero-only updates must not allocate sent array");
        let s1 = entry.sent[1].as_deref().expect("page 1 must allocate on non-zero hash");
        assert_eq!(s1[0], ZERO_HASH);
        assert_eq!(s1[3], 0xDEAD_BEEF);
        let s2 = entry.sent[2].as_deref().expect("page 2 stays allocated");
        assert_eq!(s2[5], ZERO_HASH);
        assert_eq!(s2[6], 0xCAFE_BABE);
    }

    #[test]
    fn publish_hash_updates_bumps_sent_rev_for_zero_only_none_slices_and_skips_holes() {
        let (tile_zero, tile_hole, tile_mixed) = (0x200_0000usize, 0x201_0000usize, 0x202_0000usize);
        let mut mapped: FxHashMap<usize, TileEntry> = FxHashMap::default();
        mapped.insert(tile_zero, TileEntry::with_holes((0, 0), 0));
        // Page 0 of tile_hole is a hole.
        mapped.insert(tile_hole, TileEntry::with_holes((0, 1), 1u16 << 0));
        mapped.insert(tile_mixed, TileEntry::with_holes((0, 2), 0));

        let rev_zero_0 = mapped[&tile_zero].sent_rev;
        let rev_hole_0 = mapped[&tile_hole].sent_rev;
        let rev_mixed_0 = mapped[&tile_mixed].sent_rev;

        let updates = [
            // Zero-only updates on a `None` slot: must NOT allocate Box, MUST still bump `sent_rev`.
            HashUpdate { at: tile_zero, hash: ZERO_HASH },
            HashUpdate { at: tile_zero + CHUNK, hash: ZERO_HASH },
            // Updates landing only on a hole page: must NOT bump `sent_rev`.
            HashUpdate { at: tile_hole, hash: 0x1111_2222 },
            HashUpdate { at: tile_hole + CHUNK, hash: 0x3333_4444 },
            // Non-zero update on tile_mixed: allocates and bumps `sent_rev`.
            HashUpdate { at: tile_mixed + 2 * PAGE + 63 * CHUNK, hash: 0xFACE_B00C },
        ];
        publish_hash_updates(&mut mapped, &updates);

        assert!(mapped[&tile_zero].sent[0].is_none(), "zero-only None slice must stay unallocated");
        assert!(
            mapped[&tile_zero].sent_rev > rev_zero_0,
            "zero-only None slice MUST still bump sent_rev so released-lock readback_now sees the upload"
        );
        assert_eq!(mapped[&tile_hole].sent_rev, rev_hole_0, "hole-only updates must not bump sent_rev");
        assert!(mapped[&tile_hole].sent[0].is_none());
        assert!(mapped[&tile_mixed].sent_rev > rev_mixed_0);
        assert_eq!(mapped[&tile_mixed].sent[2].as_deref().unwrap()[63], 0xFACE_B00C);
    }

    #[test]
    fn scatter_run_32k_partition_and_scatter_invariants() {
        assert_eq!(SCATTER_RUN, 32 << 10);
        assert!(SCATTER_CHUNKS <= super::super::super::scatter_upload::MAX_CHUNKS);
        assert!(SCATTER_RUN / CHUNK <= SCATTER_CHUNKS);
        assert!(super::super::super::scatter_upload::Scatter::bytes(SCATTER_CHUNKS) <= STAGING);
        assert_eq!(parse_staging_bytes_for(None, false), 64 << 20);
        assert_eq!(parse_staging_bytes_for(None, true), 32 << 20);
        assert_eq!(parse_staging_bytes_for(Some("24"), false), 24 << 20);
        assert_eq!(parse_staging_bytes_for(Some("1"), true), 16 << 20);
        assert_eq!(parse_staging_bytes_for(Some("256"), false), 64 << 20);
        assert!(super::super::super::scatter_upload::Scatter::bytes(SCATTER_CHUNKS) <= (MIN_STAGING_MB << 20));

        let w0 = 0x3_0000_0000usize;
        let windows = [(w0, crate::gpu::uma::WINDOW)];
        let runs = vec![
            (w0 + 0x00000, CHUNK),            // 64 B -> small
            (w0 + 0x01000, 4 << 10),          // 4 KiB (full dirty page!) -> small
            (w0 + 0x04000, 8 << 10),          // 8 KiB -> small
            (w0 + 0x08000, 16 << 10),         // 16 KiB -> small
            (w0 + 0x10000, 28 << 10),         // 28 KiB -> small
            (w0 + 0x20000, (32 << 10) - 64),  // 32 KiB - 64 B -> small
            (w0 + 0x30000, 32 << 10),         // 32 KiB (== SCATTER_RUN) -> single
            (w0 + 0x40000, 64 << 10),         // 64 KiB -> single
        ];
        let mut small = Vec::new();
        let mut single = Vec::new();
        partition_small_runs_with(&runs, windows.len(), |i| windows[i], true, |t| t, &mut small, &mut single);

        let small_lens: Vec<usize> = small.iter().map(|r| r.len).collect();
        assert_eq!(small_lens, vec![CHUNK, 4 << 10, 8 << 10, 16 << 10, 28 << 10, (32 << 10) - 64]);
        assert_eq!(single, vec![(w0 + 0x30000, 32 << 10), (w0 + 0x40000, 64 << 10)]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vs_scalar_scan_page_bit_for_bit_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let base = 0x5000_0000usize;
        let check = |page: &[u8], slot: &Option<Box<[u64; CHUNKS]>>, label: &str| {
            let mut s_out = Vec::new();
            let mut a_out = Vec::new();
            scan_page_scalar(page, base, slot, &mut s_out);
            unsafe { scan_page_avx2(page, base, slot, &mut a_out) };
            assert_eq!(a_out, s_out, "AVX2 vs scalar scan_page mismatch on {label}");
        };

        // 1. All-zero page under both `None` and `Some(ZERO_HASHES)`.
        let zero_page = vec![0u8; PAGE];
        check(&zero_page, &None, "all-zero None");
        check(&zero_page, &Some(Box::new(ZERO_HASHES)), "all-zero Some(ZERO_HASHES)");

        // 2. Single non-zero byte at EVERY byte offset 0..64 across chunks, for `None`,
        //    `Some(ZERO_HASHES)`, and `Some(non_zero_sent)`.
        let mut nonzero_sent = Box::new(ZERO_HASHES);
        for k in 0..CHUNKS {
            if k % 3 == 0 {
                nonzero_sent[k] = 0x1234_5678_9ABC_DEF0u64.wrapping_add(k as u64);
            }
        }
        let some_zero = Some(Box::new(ZERO_HASHES));
        let some_nz = Some(nonzero_sent);
        for byte_pos in 0..CHUNK {
            let mut page = vec![0u8; PAGE];
            // Put single-byte non-zero at `byte_pos` in chunks 0, 1, 7, 31, 32, and 63.
            for &k in &[0usize, 1, 7, 31, 32, 63] {
                page[k * CHUNK + byte_pos] = 0x01u8.wrapping_add((byte_pos ^ k) as u8).max(1);
            }
            check(&page, &None, &format!("single-byte pos={byte_pos} None"));
            check(&page, &some_zero, &format!("single-byte pos={byte_pos} Some(ZERO)"));
            check(&page, &some_nz, &format!("single-byte pos={byte_pos} Some(NZ)"));
        }

        // 3. Mixed pseudorandom page with matching + mutated chunks and clean 64 B gaps.
        let mut mixed = vec![0u8; PAGE];
        for (i, b) in mixed.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(97)) ^ (i >> 4)) as u8;
        }
        // Leave chunks 2, 10, 40 all zero.
        for &k in &[2usize, 10, 40] {
            mixed[k * CHUNK..(k + 1) * CHUNK].fill(0);
        }
        let mut matched_sent = Box::new(ZERO_HASHES);
        for (k, c) in mixed.chunks_exact(CHUNK).enumerate() {
            matched_sent[k] = chunk_hash(c);
        }
        let slot_matched = Some(matched_sent);
        check(&mixed, &None, "mixed None");
        check(&mixed, &slot_matched, "mixed matched Some");
        // Mutate chunks 0, 2 (was zero), 11, 12, 63 while keeping clean gaps between them.
        mixed[0] ^= 0xFF;
        mixed[2 * CHUNK + 63] = 0x80;
        mixed[11 * CHUNK + 31] ^= 0x01;
        mixed[12 * CHUNK + 32] ^= 0x01;
        mixed[63 * CHUNK + 17] ^= 0x42;
        check(&mixed, &slot_matched, "mixed mutated Some");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_vs_scalar_copy_and_hash_bit_for_bit_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // 1. Direct `copy_and_hash_chunk_avx2` vs `copy_and_hash_chunk_scalar` across EVERY
        //    alignment residue 0..64 and single-byte positions 0..64.
        let mut src_buf = vec![0u8; 4 * CHUNK + 64];
        for (i, b) in src_buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(173) ^ (i >> 2) ^ 0xA5) as u8;
        }
        for align in 0..CHUNK {
            let mut dst_s = [0xCCu8; CHUNK];
            let mut dst_a = [0xDDu8; CHUNK];
            let h_s = unsafe { copy_and_hash_chunk_scalar(src_buf.as_ptr().add(align), dst_s.as_mut_ptr()) };
            let h_a = unsafe { copy_and_hash_chunk_avx2(src_buf.as_ptr().add(align), dst_a.as_mut_ptr()) };
            assert_eq!(h_a, h_s, "hash mismatch at src alignment {align}");
            assert_eq!(dst_a, dst_s, "copied bytes mismatch at src alignment {align}");
            assert_eq!(h_a, chunk_hash(&dst_a), "hash must match copied staging bytes");
        }
        for byte_pos in 0..CHUNK {
            let mut single_src = [0u8; CHUNK];
            single_src[byte_pos] = 0x55;
            let mut dst_s = [0xEEu8; CHUNK];
            let mut dst_a = [0xFFu8; CHUNK];
            let h_s = unsafe { copy_and_hash_chunk_scalar(single_src.as_ptr(), dst_s.as_mut_ptr()) };
            let h_a = unsafe { copy_and_hash_chunk_avx2(single_src.as_ptr(), dst_a.as_mut_ptr()) };
            assert_eq!(h_a, h_s, "single-byte hash mismatch at pos {byte_pos}");
            assert_eq!(dst_a, dst_s, "single-byte copy mismatch at pos {byte_pos}");
        }
        // All-zero chunk must match ZERO_HASH identically.
        let zero_src = [0u8; CHUNK];
        let mut dst_z = [0x77u8; CHUNK];
        let h_z = unsafe { copy_and_hash_chunk_avx2(zero_src.as_ptr(), dst_z.as_mut_ptr()) };
        assert_eq!(h_z, ZERO_HASH);
        assert_eq!(dst_z, zero_src);

        // 2. Full `copy_and_hash_job_avx2` vs `copy_and_hash_job_scalar` with unaligned head/tail
        //    and multi-chunk body.
        let mut st_s = vec![0x11u8; 4096];
        let mut st_a = vec![0x11u8; 4096];
        let mut upd_s = Vec::new();
        let mut upd_a = Vec::new();
        let job = UploadCopyJob::new(
            0x40_0000 + 19, unsafe { src_buf.as_ptr().add(7) } as usize,
            33, 3 * CHUNK + 29, CAPTURE_SERIAL_PIECE, usize::MAX,
        );
        unsafe {
            copy_and_hash_job_scalar(job, st_s.as_mut_ptr(), &mut upd_s);
            copy_and_hash_job_avx2(job, st_a.as_mut_ptr(), &mut upd_a);
        }
        assert_eq!(st_a, st_s);
        assert_eq!(upd_a, upd_s);
    }

    #[test]
    fn parallel_scan_pages_and_copy_hash_crossover_and_disjoint_scratch_reuse() {
        // 1. Small page batches (< 32 pages = 128 KiB) stay on the fast serial AVX2 path
        //    without waking worker threads, while >= 32 pages engage parallel
        //    `scan_pages_with_scratch` with exact bit-for-bit parity and reused scratch buffers.
        const N_SMALL: usize = 24;
        const N_PAR32: usize = 32;
        const N_MED: usize = 128;
        const N_PAR: usize = 384;
        let mut mem = vec![0u8; N_PAR * PAGE];
        for p in 0..N_PAR {
            let off = p * PAGE;
            mem[off] = (p + 1) as u8;
            if p % 64 == 63 || p % 64 == 0 {
                // Cross 64-page piece boundaries cleanly!
                mem[off + (CHUNKS - 1) * CHUNK] = (p + 3) as u8;
            }
        }
        let win_base = 0x9000_0000usize;
        let mut slots: Vec<Option<Box<[u64; CHUNKS]>>> = (0..N_PAR).map(|_| None).collect();
        let page_slots: Vec<PageSlot> = (0..N_PAR)
            .map(|p| PageSlot {
                cpu: unsafe { mem.as_ptr().add(p * PAGE) } as usize,
                win: win_base + p * PAGE,
                slot: &mut slots[p] as *mut _,
            })
            .collect();

        let mut scratch = Vec::new();
        let mut small_out = Vec::new();
        let small_shares = unsafe { scan_pages_with_scratch(&page_slots[..N_SMALL], &mut small_out, &mut scratch) };
        assert!(small_shares.is_none(), "24 pages (< 32 threshold) must stay serial to avoid condvar stall");

        let mut par32_out = Vec::new();
        let par32_shares = unsafe { scan_pages_with_scratch(&page_slots[..N_PAR32], &mut par32_out, &mut scratch) };
        assert!(par32_shares.is_some(), "32 pages must engage parallel scan_pages_with_scratch");

        let mut med_out = Vec::new();
        let med_shares = unsafe { scan_pages_with_scratch(&page_slots[..N_MED], &mut med_out, &mut scratch) };
        assert!(med_shares.is_some(), "128 pages must engage parallel scan_pages_with_scratch");

        let mut par1 = Vec::new();
        let shares1 = unsafe { scan_pages_with_scratch(&page_slots, &mut par1, &mut scratch) };
        assert!(shares1.is_some(), "384 pages must engage parallel scan_pages_with_scratch");
        let scratch_ptr = scratch.as_ptr();
        let slot0_ptr = scratch[0].as_ptr();

        let mut par2 = Vec::new();
        let shares2 = unsafe { scan_pages_with_scratch(&page_slots, &mut par2, &mut scratch) };
        assert!(shares2.is_some());
        assert_eq!(scratch.as_ptr(), scratch_ptr, "outer scan scratch Vec must be reused");
        assert_eq!(scratch[0].as_ptr(), slot0_ptr, "per-piece scan scratch Vec must be reused without realloc");

        let mut ser = Vec::new();
        for p in 0..N_PAR {
            scan_page_scalar(&mem[p * PAGE..(p + 1) * PAGE], win_base + p * PAGE, &None, &mut ser);
        }
        assert_eq!(par1, ser);
        assert_eq!(par2, ser);

        // 2. Small copy+hash batches (< 128 KiB work, e.g. 128 x 512 B = 64 KiB + 8 KiB
        //    per-job work) must stay serial (1 piece), while >= 128 KiB engages parallel workers
        //    and reuses `CopyHashScratch` buffers.
        let mut copy_scratch = CopyHashScratch::default();
        let mut small_jobs: Vec<UploadCopyJob> = (0..128usize)
            .map(|k| UploadCopyJob::new(
                0xA000_0000 + k * 512, unsafe { mem.as_ptr().add(k * 512) } as usize,
                k * 512, 512, CAPTURE_SERIAL_PIECE, usize::MAX,
            ))
            .collect();
        let mut st_small = vec![0u8; 128 * 512];
        let mut u_small = Vec::new();
        let small_pieces = unsafe { run_copies_and_hash_with_scratch(&mut small_jobs, st_small.as_mut_ptr(), &mut u_small, &mut copy_scratch) };
        assert_eq!(small_pieces, 1, "64 KiB across 128 small jobs (< 128 KiB) must stay serial without waking workers");
        assert_eq!(u_small.len(), 128 * 8);

        let mut med_jobs: Vec<UploadCopyJob> = (0..256usize)
            .map(|k| UploadCopyJob::new(
                0xA000_0000 + k * 512, unsafe { mem.as_ptr().add(k * 512) } as usize,
                k * 512, 512, CAPTURE_SERIAL_PIECE, usize::MAX,
            ))
            .collect();
        let mut st_med = vec![0u8; 256 * 512];
        let mut u_med = Vec::new();
        let med_pieces = unsafe { run_copies_and_hash_with_scratch(&mut med_jobs, st_med.as_mut_ptr(), &mut u_med, &mut copy_scratch) };
        assert!(med_pieces > 1, "128 KiB across 256 jobs must engage parallel pieces (got {med_pieces})");

        // 512 KiB across 1024 jobs (512 B each) engages parallel fanout and reuses scratch.
        const PAR_JOBS: usize = 1024;
        const JOB_BYTES: usize = 512;
        let make_jobs = || -> Vec<UploadCopyJob> {
            (0..PAR_JOBS)
                .map(|k| UploadCopyJob::new(
                    0xA000_0000 + k * JOB_BYTES, unsafe { mem.as_ptr().add(k * JOB_BYTES) } as usize,
                    k * JOB_BYTES, JOB_BYTES, CAPTURE_SERIAL_PIECE, usize::MAX,
                ))
                .collect()
        };
        let mut st_par = vec![0u8; PAR_JOBS * JOB_BYTES];
        let mut st_ser = vec![0u8; PAR_JOBS * JOB_BYTES];
        let mut u_par1 = Vec::new();
        let mut u_ser = Vec::new();
        for &j in &make_jobs() {
            unsafe { copy_and_hash_job_scalar(j, st_ser.as_mut_ptr(), &mut u_ser) };
        }
        let mut j1 = make_jobs();
        let par_pieces1 = unsafe { run_copies_and_hash_with_scratch(&mut j1, st_par.as_mut_ptr(), &mut u_par1, &mut copy_scratch) };
        assert!(par_pieces1 > 1, "512 KiB copy+hash must engage parallel pieces (got {par_pieces1})");
        assert_eq!(st_par, st_ser);
        assert_eq!(u_par1, u_ser);
        let pieces_ptr = copy_scratch.pieces.as_ptr();
        let outs_ptr = copy_scratch.outs.as_ptr();

        let mut j2 = make_jobs();
        let mut u_par2 = Vec::new();
        let par_pieces2 = unsafe { run_copies_and_hash_with_scratch(&mut j2, st_par.as_mut_ptr(), &mut u_par2, &mut copy_scratch) };
        assert_eq!(par_pieces2, par_pieces1);
        assert_eq!(u_par2, u_ser);
        assert_eq!(copy_scratch.pieces.as_ptr(), pieces_ptr, "copy_pieces scratch must be reused");
        assert_eq!(copy_scratch.outs.as_ptr(), outs_ptr, "hash_outs scratch must be reused");
    }

    #[test]
    fn land_page_skips_unchanged_chunks_and_matches_scalar_on_mixed_and_partial_writes() {
        // 1. Unchanged all-zero page with `slot == None`: no write, no sent update, never allocates `Box`.
        let mut page = vec![0u8; PAGE];
        let zero_src = vec![0u8; PAGE];
        let mut slot: Option<Box<[u64; CHUNKS]>> = None;
        assert_eq!(land_page_scalar(&mut slot, &mut page, 0, &zero_src, false), LandOutcome::default());
        assert_eq!(land_page_scalar(&mut slot, &mut page, 0, &zero_src, true), LandOutcome::default());
        assert!(slot.is_none(), "unchanged all-zero page must not allocate sent Box");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(unsafe { land_page_avx2(&mut slot, &mut page, 0, &zero_src, false) }, LandOutcome::default());
            assert_eq!(unsafe { land_page_avx2(&mut slot, &mut page, 0, &zero_src, true) }, LandOutcome::default());
            assert!(slot.is_none(), "AVX2 unchanged all-zero page must not allocate sent Box");
        }

        // 2. Populated page with matching `sent` and identical `src`: no write, no sent update.
        let mut populated = vec![0u8; PAGE];
        for (i, b) in populated.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(53)) ^ (i >> 2)) as u8;
        }
        let mut sent = Box::new(ZERO_HASHES);
        for (k, c) in populated.chunks_exact(CHUNK).enumerate() {
            sent[k] = chunk_hash(c);
        }
        let same_src = populated.clone();
        let mut slot_s = Some(sent.clone());
        let mut page_s = populated.clone();
        assert_eq!(land_page_scalar(&mut slot_s, &mut page_s, 0, &same_src, false), LandOutcome::default());
        assert_eq!(land_page_scalar(&mut slot_s, &mut page_s, 0, &same_src, true), LandOutcome::default());
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut slot_a = Some(sent.clone());
            let mut page_a = populated.clone();
            assert_eq!(unsafe { land_page_avx2(&mut slot_a, &mut page_a, 0, &same_src, false) }, LandOutcome::default());
            assert_eq!(unsafe { land_page_avx2(&mut slot_a, &mut page_a, 0, &same_src, true) }, LandOutcome::default());
        }

        // 3. Mixed dirty + clean + partial + unchanged chunks: AVX2 must match scalar bit-for-bit
        //    under both `gpu_written = false` and `gpu_written = true`.
        for &gpu_written in &[false, true] {
            let mut p_s = populated.clone();
            let mut p_a = populated.clone();
            // Make chunk 2 dirty (CPU wrote it since last sent).
            p_s[2 * CHUNK + 5] ^= 0xFF;
            p_a[2 * CHUNK + 5] ^= 0xFF;
            let mut src = populated.clone();
            // Chunk 1: GPU changed whole chunk. Chunk 2: GPU changed dirty chunk.
            // Chunk 3: unchanged. Partial head/tail range starting at offset 12..300.
            src[1 * CHUNK..2 * CHUNK].fill(0x99);
            src[2 * CHUNK..3 * CHUNK].fill(0x77);
            src[4 * CHUNK + 10] ^= 0x33;

            let mut sl_s = Some(sent.clone());
            let mut sl_a = Some(sent.clone());
            let ws = land_page_scalar(&mut sl_s, &mut p_s, 12, &src[12..300], gpu_written);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let wa = unsafe { land_page_avx2(&mut sl_a, &mut p_a, 12, &src[12..300], gpu_written) };
                assert_eq!(wa, ws, "outcome mismatch for gpu_written={gpu_written}");
                assert_eq!(p_a, p_s, "page bytes mismatch for gpu_written={gpu_written}");
                assert_eq!(sl_a, sl_s, "sent hashes mismatch for gpu_written={gpu_written}");
            }
            assert!(ws.wrote_page);
            assert!(p_s[1 * CHUNK..2 * CHUNK].iter().all(|&b| b == 0x99));
            if gpu_written {
                assert!(p_s[2 * CHUNK..3 * CHUNK].iter().all(|&b| b == 0x77));
                assert_eq!(sl_s.as_ref().unwrap()[2], chunk_hash(&[0x77u8; CHUNK]));
            } else {
                assert_eq!(p_s[2 * CHUNK + 5], populated[2 * CHUNK + 5] ^ 0xFF);
            }
        }
    }

    #[test]
    fn land_page_full_chunk_gpu_written_preserves_aba_coherence_without_rewriting_page() {
        let base = 0x5000_0000usize;
        let a = [0x11u8; CHUNK];
        let b = [0x22u8; CHUNK];
        let c = [0x33u8; CHUNK];
        let hash_a = chunk_hash(&a);
        let hash_b = chunk_hash(&b);

        let check_case = |use_avx2: bool| {
            // Case 1: Full-chunk equality-skip A -> B -> A with `sent = Some(hash(A))`.
            // CPU writes B (unsent), GPU lands full-chunk B (`gpu_written = true`):
            // must skip writing `page` (no MEM_WRITE_WATCH bounce), MUST update `sent = hash(B)`,
            // so a subsequent CPU revert B -> A is detected as dirty by `scan_page`!
            let mut page = vec![0u8; PAGE];
            page[CHUNK..2 * CHUNK].copy_from_slice(&b);
            let mut sent = Box::new(ZERO_HASHES);
            sent[1] = hash_a;
            let mut slot = Some(sent);
            let out = land_page_fast(
                &mut slot,
                &mut page,
                CHUNK,
                &b,
                true,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(out, LandOutcome { wrote_page: false, updated_sent: true });
            assert_eq!(slot.as_ref().unwrap()[1], hash_b);
            // CPU now reverts B -> A: `scan_page` MUST see chunk 1 as dirty!
            page[CHUNK..2 * CHUNK].copy_from_slice(&a);
            let mut runs = Vec::new();
            scan_page_chunks_fast(
                &page,
                base,
                &slot,
                0,
                CHUNKS,
                &mut runs,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(runs, vec![(base + CHUNK, CHUNK)], "A->B->A revert was dropped after equality-skip");

            // Case 2: Full-chunk equality-skip 0 -> B -> 0 with `slot == None`.
            let mut page_none = vec![0u8; PAGE];
            page_none[2 * CHUNK..3 * CHUNK].copy_from_slice(&b);
            let mut slot_none: Option<Box<[u64; CHUNKS]>> = None;
            let out_none = land_page_fast(
                &mut slot_none,
                &mut page_none,
                2 * CHUNK,
                &b,
                true,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(out_none, LandOutcome { wrote_page: false, updated_sent: true });
            assert_eq!(slot_none.as_ref().unwrap()[2], hash_b);
            page_none[2 * CHUNK..3 * CHUNK].fill(0);
            runs.clear();
            scan_page_chunks_fast(
                &page_none,
                base,
                &slot_none,
                0,
                CHUNKS,
                &mut runs,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(runs, vec![(base + 2 * CHUNK, CHUNK)], "0->B->0 revert was dropped");

            // Case 3: Full-chunk overwrite A -> C (CPU) -> B (GPU) -> A (CPU) with `gpu_written = true`.
            let mut page_ow = vec![0u8; PAGE];
            page_ow[3 * CHUNK..4 * CHUNK].copy_from_slice(&c);
            let mut sent_ow = Box::new(ZERO_HASHES);
            sent_ow[3] = hash_a;
            let mut slot_ow = Some(sent_ow);
            let out_ow = land_page_fast(
                &mut slot_ow,
                &mut page_ow,
                3 * CHUNK,
                &b,
                true,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(out_ow, LandOutcome { wrote_page: true, updated_sent: true });
            assert_eq!(&page_ow[3 * CHUNK..4 * CHUNK], &b);
            assert_eq!(slot_ow.as_ref().unwrap()[3], hash_b);
            page_ow[3 * CHUNK..4 * CHUNK].copy_from_slice(&a);
            runs.clear();
            scan_page_chunks_fast(
                &page_ow,
                base,
                &slot_ow,
                0,
                CHUNKS,
                &mut runs,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(runs, vec![(base + 3 * CHUNK, CHUNK)], "A->C->B->A revert was dropped after overwrite");

            // Case 4: Partial-chunk `gpu_written = true` on a dirty chunk keeps old `sent` hash so
            // sibling CPU bytes in the same chunk still upload next.
            let mut page_part = vec![0u8; PAGE];
            page_part[4 * CHUNK..4 * CHUNK + 8].fill(0xAA);
            let mut sent_part = Box::new(ZERO_HASHES);
            sent_part[4] = hash_a;
            let mut slot_part = Some(sent_part);
            let out_part = land_page_fast(
                &mut slot_part,
                &mut page_part,
                4 * CHUNK + 16,
                &[0x55u8; 4],
                true,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
            assert_eq!(out_part, LandOutcome { wrote_page: true, updated_sent: false });
            assert_eq!(slot_part.as_ref().unwrap()[4], hash_a);
        };

        check_case(false);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            check_case(true);
        }
    }

    #[test]
    fn scan_page_chunks_partial_range_matches_full_scan_and_never_bridges_gpu_written_gap() {
        let base = 0x6000_0000usize;
        let mut page = vec![0u8; PAGE];
        // Dirty chunk 0, clean chunk 1 (simulating GPU-written counter!), dirty chunk 2, dirty chunk 60.
        page[0] = 0x11;
        page[2 * CHUNK] = 0x22;
        page[60 * CHUNK] = 0x33;
        let slot: Option<Box<[u64; CHUNKS]>> = None;
        let mut partial_s = Vec::new();
        scan_page_chunks_scalar(&page, base, &slot, 0, 3, &mut partial_s);
        // Must see chunks 0 and 2 ONLY — NEVER bridging clean chunk 1 and NEVER scanning chunk 60!
        assert_eq!(partial_s, vec![(base, CHUNK), (base + 2 * CHUNK, CHUNK)]);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut partial_a = Vec::new();
            unsafe { scan_page_chunks_avx2(&page, base, &slot, 0, 3, &mut partial_a) };
            assert_eq!(partial_a, partial_s);
        }
    }

    #[test]
    fn lazy_sparse_marks_guard_tracks_mark_and_unmark_transitions() {
        use crate::hle::kernelx::lazy;
        // Use a high, unique 64 KiB-aligned synthetic address far from live reservations.
        let addr = 0x7FFF_1234_0000usize;
        assert!(!lazy::sparse_is_marked(addr));
        lazy::mark_sparse(addr, lazy::PAGE);
        assert!(lazy::any_sparse_marked());
        {
            let marks = lazy::sparse_marks_if_any().expect("marked page must yield SparseMarks");
            assert!(marks.is_marked(addr));
            assert!(marks.is_marked(addr + 0x1000));
            assert!(!marks.is_marked(addr + lazy::PAGE));
        }
        lazy::unmark_sparse(addr, lazy::PAGE);
        assert!(!lazy::sparse_is_marked(addr));
    }

    #[test]
    fn publish_hash_runs_matches_publish_hash_updates_across_tiles_holes_and_backwards_jumps() {
        let tile_a = 0x300_0000usize;
        let tile_b = tile_a + TILE;
        let tile_hole = tile_a + 2 * TILE;
        let tile_unmapped = tile_a + 3 * TILE;
        let tile_next = tile_a + 4 * TILE;

        let make_map = || {
            let mut m: FxHashMap<usize, TileEntry> = FxHashMap::default();
            m.insert(tile_a, TileEntry::with_holes((0, 0), 0));
            m.insert(tile_b, TileEntry::with_holes((0, 1), 0));
            // Page 0 of tile_hole is a hole.
            m.insert(tile_hole, TileEntry::with_holes((0, 2), 1u16 << 0));
            m.insert(tile_next, TileEntry::with_holes((0, 3), 0));
            // Pre-populate tile_b page 0 with an active slot.
            let mut pre = Box::new(ZERO_HASHES);
            pre[2] = 0x9999;
            m.get_mut(&tile_b).unwrap().sent[0] = Some(pre);
            m
        };

        let mut via_updates = make_map();
        let mut via_runs = make_map();

        let base_revs_u: FxHashMap<usize, u64> = via_updates.iter().map(|(&k, e)| (k, e.sent_rev)).collect();
        let base_revs_r: FxHashMap<usize, u64> = via_runs.iter().map(|(&k, e)| (k, e.sent_rev)).collect();
        let rev_hole_0 = via_runs[&tile_hole].sent_rev;
        let rev_a_0 = via_runs[&tile_a].sent_rev;

        // Include:
        // 1) A multi-tile contiguous run from tile_a page 15 across page + tile boundary into tile_b page 0.
        // 2) Zero-only run on tile_a page 0 (None slot stays None, bumps sent_rev).
        // 3) Hole-only run on tile_hole page 0 + non-hole tail on tile_hole page 1.
        // 4) Run starting in unmapped `tile_unmapped` crossing into mapped `tile_next`.
        // 5) Backwards jump back into `tile_a` page 1 (like scatter followed by single).
        let specs: &[(usize, &[u64])] = &[
            (tile_a, &[ZERO_HASH, ZERO_HASH, ZERO_HASH]),
            (tile_a + 15 * PAGE + 62 * CHUNK, &[0x1111, 0x2222, 0x3333, 0x4444]),
            (tile_hole + (PAGE - CHUNK), &[0xDEAD, 0xCAFE, 0xBABE]),
            (tile_unmapped + TILE - 2 * CHUNK, &[0x7001, 0x7002, 0x7003, 0x7004]),
            (tile_a + PAGE + 5 * CHUNK, &[0x5555, ZERO_HASH, 0x6666]),
        ];

        let mut flat_updates = Vec::new();
        let mut flat_hashes = Vec::new();
        let mut runs = Vec::new();
        for &(at, hs) in specs {
            let start = flat_hashes.len();
            flat_hashes.extend_from_slice(hs);
            runs.push(HashRun { at, start, count: hs.len() });
            for (i, &h) in hs.iter().enumerate() {
                flat_updates.push(HashUpdate { at: at + i * CHUNK, hash: h });
            }
        }

        publish_hash_updates(&mut via_updates, &flat_updates);
        publish_hash_runs(&mut via_runs, &runs, &flat_hashes);

        assert!(via_runs[&tile_a].sent[0].is_none(), "zero-only None page must stay unallocated");
        assert!(via_runs[&tile_a].sent_rev > rev_a_0);
        assert!(via_runs[&tile_hole].sent_rev > rev_hole_0);
        assert!(via_runs[&tile_hole].sent[0].is_none(), "hole page must stay untouched");

        for k in via_updates.keys() {
            let e_u = &via_updates[k];
            let e_r = &via_runs[k];
            assert_eq!(e_u.sent, e_r.sent, "sent hash mismatch for tile {k:#x}");
            assert_eq!(
                e_u.sent_rev > base_revs_u[k],
                e_r.sent_rev > base_revs_r[k],
                "sent_rev delta mismatch for tile {k:#x}"
            );
        }
    }

    #[test]
    fn scan_pages_captured_matches_scalar_reference_and_never_bridges_clean_gaps() {
        const NUM_PAGES: usize = 448;
        let mut mem = vec![0u8; NUM_PAGES * PAGE];
        for p in 0..NUM_PAGES {
            let off = p * PAGE;
            if p % 64 == 63 || p % 64 == 0 {
                // Contiguous dirty tail of page 63 + head of page 64 across worker piece boundary.
                mem[off + (CHUNKS - 1) * CHUNK] = (p + 1) as u8;
                mem[off] = (p + 7) as u8;
                mem[off + CHUNK + 13] = (p ^ 0x5A) as u8;
            } else if p % 5 == 0 {
                // Dirty chunks 2 and 4 with a clean 64 B chunk 3 between them (simulating a GPU
                // counter/UAV chunk that MUST NOT be bridged!).
                mem[off + 2 * CHUNK + 3] = 0x55;
                mem[off + 4 * CHUNK + 9] = 0x66;
            }
        }
        let win_base = 0x8000_0000usize;
        let mut slots_par: Vec<Option<Box<[u64; CHUNKS]>>> = (0..NUM_PAGES).map(|_| None).collect();
        let mut slots_ref: Vec<Option<Box<[u64; CHUNKS]>>> = (0..NUM_PAGES).map(|_| None).collect();
        for p in (0..NUM_PAGES).step_by(2) {
            slots_par[p] = Some(Box::new(ZERO_HASHES));
            slots_ref[p] = Some(Box::new(ZERO_HASHES));
        }
        // Pre-populate page 5 chunk 3 in both slots with a matching non-zero hash so `sent != ZERO`
        // keeps that clean chunk skipped while chunks 2 & 4 are dirty.
        mem[5 * PAGE + 3 * CHUNK..5 * PAGE + 4 * CHUNK].fill(0x77);
        let mut s5 = Box::new(ZERO_HASHES);
        s5[3] = chunk_hash(&mem[5 * PAGE + 3 * CHUNK..5 * PAGE + 4 * CHUNK]);
        slots_par[5] = Some(s5.clone());
        slots_ref[5] = Some(s5);

        let page_slots: Vec<PageSlot> = (0..NUM_PAGES)
            .map(|p| PageSlot {
                cpu: unsafe { mem.as_ptr().add(p * PAGE) } as usize,
                win: win_base + p * PAGE,
                slot: &mut slots_par[p] as *mut _,
            })
            .collect();

        let mut cap_par = ScanCapture::default();
        let mut scratch = Vec::new();
        let shares = unsafe { scan_pages_captured_with_scratch(&page_slots, &mut cap_par, &mut scratch) };
        assert!(shares.is_some(), "448 pages must engage parallel captured scan");

        let mut cap_ref = ScanCapture::default();
        for p in 0..NUM_PAGES {
            scan_page_captured_scalar(
                &mem[p * PAGE..(p + 1) * PAGE],
                win_base + p * PAGE,
                &slots_ref[p],
                &mut cap_ref,
            );
        }
        assert_eq!(cap_par.runs, cap_ref.runs, "captured runs must match scalar reference");
        assert!(cap_par.bytes.is_empty(), "parallel ScanCapture must not merge-copy worker bytes");
        assert!(cap_par.hashes.is_empty(), "parallel ScanCapture must not merge-copy worker hashes");
        assert_eq!(cap_par.active_pieces, NUM_PAGES / 64);
        let cap_outs = &scratch[..cap_par.active_pieces];
        let mut par_flat_bytes = Vec::new();
        let mut par_flat_hashes = Vec::new();
        for &sp in &cap_par.spans {
            let pb = capture_piece_bytes(&cap_par, cap_outs, sp.piece);
            let ph = capture_piece_hashes(&cap_par, cap_outs, sp.piece);
            let start = sp.chunk as usize;
            let count = sp.len / CHUNK;
            par_flat_bytes.extend_from_slice(&pb[start * CHUNK..(start + count) * CHUNK]);
            par_flat_hashes.extend_from_slice(&ph[start..start + count]);
        }
        assert_eq!(par_flat_bytes, cap_ref.bytes, "captured piece bytes must match scalar reference");
        assert_eq!(par_flat_hashes, cap_ref.hashes, "captured piece hashes must match scalar reference");

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut cap_avx = ScanCapture::default();
            for p in 0..NUM_PAGES {
                unsafe {
                    scan_page_captured_avx2(
                        &mem[p * PAGE..(p + 1) * PAGE],
                        win_base + p * PAGE,
                        &slots_ref[p],
                        &mut cap_avx,
                    );
                }
            }
            assert_eq!(cap_avx.runs, cap_ref.runs);
            assert_eq!(cap_avx.bytes, cap_ref.bytes);
            assert_eq!(cap_avx.hashes, cap_ref.hashes);
        }

        // Verify page 5 chunk 3 (clean 64 B gap) was NOT bridged.
        let p5_at = win_base + 5 * PAGE;
        assert!(cap_par.runs.contains(&(p5_at + 2 * CHUNK, CHUNK)));
        assert!(cap_par.runs.contains(&(p5_at + 4 * CHUNK, CHUNK)));
        assert!(!cap_par.runs.iter().any(|&(a, n)| a <= p5_at + 3 * CHUNK && a + n > p5_at + 3 * CHUNK));

        // Verify zero-merge-copy staging copies + hash publishing directly from worker pieces
        // produce identical staging bytes and hashes as scalar reference!
        let total_bytes: usize = cap_par.runs.iter().map(|r| r.1).sum();
        assert_eq!(par_flat_bytes.len(), total_bytes);
        assert_eq!(par_flat_hashes.len() * CHUNK, total_bytes);
        let mut jobs = Vec::new();
        let mut dst_off = 0usize;
        let mut staging_cap = vec![0xAAu8; total_bytes];
        for &sp in &cap_par.spans {
            let pb = capture_piece_bytes(&cap_par, cap_outs, sp.piece);
            let chunk = sp.chunk as usize;
            jobs.push(UploadCopyJob::new(
                sp.at, unsafe { pb.as_ptr().add(chunk * CHUNK) } as usize,
                dst_off, sp.len, sp.piece, chunk,
            ));
            dst_off += sp.len;
        }
        let mut ch_scratch = CopyHashScratch::default();
        unsafe { run_captured_copies(&mut jobs, staging_cap.as_mut_ptr(), &mut ch_scratch) };
        assert!(jobs.is_empty());
        assert_eq!(staging_cap, cap_ref.bytes);
        let mut off = 0usize;
        for &hr in &ch_scratch.cap_hash_runs {
            let ph = capture_piece_hashes(&cap_par, cap_outs, hr.piece);
            for k in 0..hr.count {
                let st_chunk = &staging_cap[off..off + CHUNK];
                assert_eq!(ph[hr.start + k], chunk_hash(st_chunk));
                off += CHUNK;
            }
        }
        assert_eq!(off, total_bytes);
    }

    #[test]
    fn filter_runs_with_chunks_and_captured_partition_preserve_chunk_offsets_and_rollback() {
        let win0 = 0x5000_0000usize;
        // One multi-tile run crossing tile0 (keep), tile1 (drop: page view / lazy), tile2 (keep).
        let spans = vec![
            CapturedSpan { at: win0, len: TILE + 2 * CHUNK, piece: CAPTURE_SERIAL_PIECE, chunk: 0 },
            CapturedSpan { at: win0 + 2 * TILE, len: 3 * CHUNK, piece: CAPTURE_SERIAL_PIECE, chunk: 1026 },
        ];
        // Chunk counts: run0 = 1024 + 2 = 1026 chunks, run1 = 3 chunks.
        let mut out = Vec::new();
        let mut keep = |t: usize| t != win0 + TILE;
        for &sp in &spans {
            push_filtered_run(&mut out, sp, &mut keep);
        }
        assert_eq!(
            out,
            vec![
                CapturedSpan { at: win0, len: TILE, piece: CAPTURE_SERIAL_PIECE, chunk: 0 },
                CapturedSpan { at: win0 + 2 * TILE, len: 3 * CHUNK, piece: CAPTURE_SERIAL_PIECE, chunk: 1026 },
            ]
        );

        // Partition captured small runs without needing mirror map lookups.
        let mut cap = ScanCapture::default();
        cap.bytes = vec![0u8; 1029 * CHUNK];
        cap.bytes[1026 * CHUNK] = 0x42;
        let mut small = Vec::new();
        let mut small_chunks = Vec::new();
        let mut single = Vec::new();
        partition_captured_small_runs(
            &out,
            &cap,
            &[],
            1,
            |_| (win0, 4 * TILE),
            &mut small,
            &mut small_chunks,
            &mut single,
        );
        // TILE (64 KiB >= SCATTER_RUN) goes to `single`; 3*CHUNK goes to `small` with chunk 1026.
        assert_eq!(
            single,
            vec![CapturedSpan { at: win0, len: TILE, piece: CAPTURE_SERIAL_PIECE, chunk: 0 }]
        );
        assert_eq!(small.len(), 1);
        assert_eq!(small[0].at, win0 + 2 * TILE);
        assert_eq!(small_chunks, vec![(CAPTURE_SERIAL_PIECE, 1026)]);
        assert_eq!(unsafe { *(small[0].cpu_src as *const u8) }, 0x42);

        // Captured adjacent run merging only merges contiguous window, SAME piece, AND contiguous chunk spans.
        let split_same_tile = [
            CapturedSpan { at: win0 + 2 * TILE, len: CHUNK, piece: 0, chunk: 10 },
            CapturedSpan { at: win0 + 2 * TILE + CHUNK, len: CHUNK, piece: 0, chunk: 11 },
            CapturedSpan { at: win0 + 2 * TILE + 2 * CHUNK, len: CHUNK, piece: 1, chunk: 12 }, // different worker piece!
            CapturedSpan { at: win0 + 2 * TILE + 3 * CHUNK, len: CHUNK, piece: 1, chunk: 99 }, // non-contiguous chunk index!
        ];
        assert_eq!(
            adjacent_captured_runs(&split_same_tile, true).collect::<Vec<_>>(),
            vec![
                CapturedSpan { at: win0 + 2 * TILE, len: 2 * CHUNK, piece: 0, chunk: 10 },
                CapturedSpan { at: win0 + 2 * TILE + 2 * CHUNK, len: CHUNK, piece: 1, chunk: 12 },
                CapturedSpan { at: win0 + 2 * TILE + 3 * CHUNK, len: CHUNK, piece: 1, chunk: 99 },
            ]
        );
    }

    #[test]
    fn scan_capture_burst_threshold_and_retention_stay_strictly_bounded() {
        // 1. Dense bursts larger than `SCAN_CAPTURE_MAX_PAGES` (2048 pages = 8 MiB) must fall back
        //    to non-capturing scan so `ScanCapture::bytes` / `hashes` / `scan_cap_outs` allocate 0 bytes.
        const OVERSIZED_PAGES: usize = SCAN_CAPTURE_MAX_PAGES + 128;
        let mut burst_mem = vec![0u8; OVERSIZED_PAGES * PAGE];
        for p in 0..OVERSIZED_PAGES {
            burst_mem[p * PAGE + 7] = (p as u8) | 1;
        }
        let mut burst_slots: Vec<Option<Box<[u64; CHUNKS]>>> = vec![None; OVERSIZED_PAGES];
        let burst_page_slots: Vec<PageSlot> = (0..OVERSIZED_PAGES)
            .map(|p| PageSlot {
                cpu: unsafe { burst_mem.as_ptr().add(p * PAGE) } as usize,
                win: 0x9000_0000 + p * PAGE,
                slot: &mut burst_slots[p] as *mut _,
            })
            .collect();
        let mut scratch = UploadScratch::default();
        let mut out = ScanCapture::default();
        let (use_cap, shares) = unsafe { scan_pages_for_submit(&burst_page_slots, &mut scratch, &mut out) };
        assert!(!use_cap);
        assert!(shares.is_some());
        assert_eq!(out.bytes.capacity(), 0);
        assert_eq!(out.hashes.capacity(), 0);
        assert_eq!(scratch.capture_retained_bytes(), 0);
        assert!(scratch.scan_cap_outs.is_empty());
        assert_eq!(out.runs.len(), OVERSIZED_PAGES);

        // 2. Even if `scan_cap_outs` retains hundreds of inactive worker buffers from a large burst
        //    plus a multi-MiB main capture, a follow-up 1-page submit + idle `clear()`/`trim` MUST
        //    drop total retained capture capacity strictly <= `MAX_RETAINED_CAPTURE_BYTES` (4 MiB).
        scratch.scan_captured.bytes.reserve(8 << 20);
        scratch.scan_captured.hashes.reserve((8 << 20) / CHUNK);
        for _ in 0..512 {
            let mut w = ScanCapture::default();
            w.bytes.reserve(256 << 10);
            w.hashes.reserve((256 << 10) / CHUNK);
            scratch.scan_cap_outs.push(w);
        }
        assert!(scratch.capture_retained_bytes() > 128 << 20);

        let one_slot = &burst_page_slots[..1];
        let (use_one, _) = unsafe { scan_pages_for_submit(one_slot, &mut scratch, &mut out) };
        assert!(use_one);
        scratch.scan_captured = out;
        scratch.clear();
        assert!(
            scratch.capture_retained_bytes() <= MAX_RETAINED_CAPTURE_BYTES,
            "retained capture capacity after 1-page submit must be <= 4 MiB (got {})",
            scratch.capture_retained_bytes()
        );
        assert!(scratch.scan_cap_outs.len() <= MAX_RETAINED_CAPTURE_WORKERS);

        // 3. Max capture-eligible burst (`SCAN_CAPTURE_MAX_PAGES` = 2048 pages across 32 workers)
        //    followed by idle `0`-page submit also remains strictly bounded (`<= 4 MiB`).
        let mut max_out = std::mem::take(&mut scratch.scan_captured);
        let (use_max, _) = unsafe {
            scan_pages_for_submit(&burst_page_slots[..SCAN_CAPTURE_MAX_PAGES], &mut scratch, &mut max_out)
        };
        assert!(use_max);
        assert!(max_out.bytes.is_empty() && max_out.hashes.is_empty());
        assert_eq!(max_out.active_pieces, SCAN_CAPTURE_MAX_PAGES / 64);
        assert!(!max_out.spans.is_empty());
        assert!(scratch.capture_retained_bytes() > 0);
        scratch.scan_captured = max_out;
        scratch.trim_capture_retention();
        let mut idle_out = std::mem::take(&mut scratch.scan_captured);
        let (use_idle, _) = unsafe { scan_pages_for_submit(&[], &mut scratch, &mut idle_out) };
        assert!(!use_idle);
        scratch.scan_captured = idle_out;
        scratch.clear();
        assert!(
            scratch.capture_retained_bytes() <= MAX_RETAINED_CAPTURE_BYTES,
            "retained capture capacity after idle submit must be <= 4 MiB (got {})",
            scratch.capture_retained_bytes()
        );
    }

    /// Item 4.1: Coalescing contiguous captured staging copies merges hundreds of tiny scatter
    /// payloads into bulk linear copies while keeping disjoint staging ranges separate and NEVER
    /// bridging clean 64-byte gaps in GPU destination addresses.
    #[test]
    fn captured_plan_borrows_original_or_filtered_spans_and_rebuilds_serial_offsets() {
        let mut cap = ScanCapture::default();
        cap.runs = vec![(PAGE, 2 * CHUNK), (2 * PAGE, CHUNK)];
        let serial = cap.upload_spans(None).into_owned();
        assert_eq!(serial[0].piece, CAPTURE_SERIAL_PIECE);
        assert_eq!(serial[1].chunk, 2);
        cap.spans = serial;
        assert_eq!(cap.upload_spans(None).as_ptr(), cap.spans.as_ptr());
        let kept = &cap.spans[1..];
        assert_eq!(cap.upload_spans(Some(kept)).as_ptr(), kept.as_ptr());
        assert!(cap.upload_spans(Some(&[])).is_empty());
    }

    #[test]
    fn captured_plan_scatter_skips_job_storage_preserves_gpu_gaps_and_drops_aborted_work() {
        // The payload is dense in staging. Every other chunk is owned by the GPU.
        // A piece change must still split staging copies even for adjacent sources.
        let bytes: Vec<u8> = (0..32 * CHUNK).map(|i| (i / CHUNK) as u8).collect();
        let mut scratch = UploadScratch::default();
        let mut reference = Vec::new();
        for i in 0..32 {
            let job = UploadCopyJob::new(
                TILE + 2 * i * CHUNK, bytes[i * CHUNK..].as_ptr() as usize,
                (i + 1) * CHUNK, CHUNK, (i / 16) as u16, i % 16,
            );
            plan_capture_job(job, &mut scratch.copy_hash);
            reference.push(job);
        }
        let mut expected = Vec::new();
        coalesce_captured_copy_spans(&reference, &mut expected);
        assert_eq!(expected.len(), 2);
        assert_eq!(scratch.copy_hash.cap_copy_spans, expected);
        assert_eq!(scratch.jobs.capacity(), 0);
        assert_eq!(scratch.copy_hash.cap_hash_runs.len(), 32);
        for (i, run) in scratch.copy_hash.cap_hash_runs.iter().enumerate() {
            assert_eq!((run.at, run.count), (TILE + 2 * i * CHUNK, 1));
            assert_eq!((run.piece, run.start), ((i / 16) as u16, i % 16));
        }
        let mut staging = vec![0xA5; 34 * CHUNK];
        unsafe { stage_capture_plan(staging.as_mut_ptr(), &mut scratch.copy_hash) };
        assert_eq!(&staging[CHUNK..33 * CHUNK], bytes.as_slice());
        assert!(staging[..CHUNK].iter().chain(&staging[33 * CHUNK..]).all(|&b| b == 0xA5));
        scratch.clear();
        plan_capture_job(reference[0], &mut scratch.copy_hash);
        scratch.clear(); // early return before the slot could be submitted
        assert!(scratch.copy_hash.cap_hash_runs.is_empty());
        assert!(scratch.copy_hash.cap_copy_spans.is_empty());
    }

    #[test]
    fn captured_staging_copy_coalescing_merges_contiguous_payloads_without_bridging_gpu_gaps() {
        let mut cap = ScanCapture::default();
        // Pre-populate all 32 captured chunks so `cap.bytes` never reallocates after taking pointers.
        cap.bytes.reserve(32 * CHUNK);
        cap.hashes.reserve(32);
        for k in 0..24usize {
            let chunk_bytes: [u8; CHUNK] = std::array::from_fn(|j| ((k * 37 + j * 13) ^ 0x5C) as u8);
            cap.bytes.extend_from_slice(&chunk_bytes);
            cap.hashes.push(chunk_hash(&chunk_bytes));
        }
        for k in 0..8usize {
            let cap_idx = 24 + k;
            let chunk_bytes: [u8; CHUNK] = std::array::from_fn(|j| ((cap_idx * 41 + j * 7) ^ 0xA3) as u8);
            cap.bytes.extend_from_slice(&chunk_bytes);
            cap.hashes.push(chunk_hash(&chunk_bytes));
        }
        // 32 non-adjacent 64B dirty chunks in GPU memory (separated by clean 64B gaps, e.g.
        // GPU-written counters) packed contiguously into `cap.bytes` and `staging`.
        let mut jobs = Vec::new();
        let mut expected_staging = vec![0xAAu8; 4096];
        let mut staging = vec![0xAAu8; 4096];
        let base_ptr = cap.bytes.as_ptr();
        let piece0_dst_base = 128usize;
        for k in 0..24usize {
            let dst_off = piece0_dst_base + k * CHUNK;
            expected_staging[dst_off..dst_off + CHUNK].copy_from_slice(&cap.bytes[k * CHUNK..(k + 1) * CHUNK]);
            // GPU address skips every odd 64B chunk (`2 * CHUNK` stride) -> clean 64B gaps!
            jobs.push(UploadCopyJob::new(
                0x200_0000 + k * 2 * CHUNK, unsafe { base_ptr.add(k * CHUNK) } as usize,
                dst_off, CHUNK, CAPTURE_SERIAL_PIECE, k,
            ));
        }
        // Second scatter piece starts at a disjoint staging offset (leaving a gap at [1664..2048)).
        let piece1_dst_base = 2048usize;
        for k in 0..8usize {
            let cap_idx = 24 + k;
            let dst_off = piece1_dst_base + k * CHUNK;
            expected_staging[dst_off..dst_off + CHUNK].copy_from_slice(&cap.bytes[cap_idx * CHUNK..(cap_idx + 1) * CHUNK]);
            jobs.push(UploadCopyJob::new(
                0x201_0000 + k * 2 * CHUNK, unsafe { base_ptr.add(cap_idx * CHUNK) } as usize,
                dst_off, CHUNK, CAPTURE_SERIAL_PIECE, cap_idx,
            ));
        }

        let mut spans = Vec::new();
        coalesce_captured_copy_spans(&jobs, &mut spans);
        assert_eq!(
            spans,
            vec![
                CapturedCopySpan { src_ptr: base_ptr, dst_off: piece0_dst_base, len: 24 * CHUNK },
                CapturedCopySpan { src_ptr: unsafe { base_ptr.add(24 * CHUNK) }, dst_off: piece1_dst_base, len: 8 * CHUNK },
            ],
            "32 small jobs across 2 scatter pieces must coalesce into exactly 2 bulk staging copies"
        );

        let mut scratch = CopyHashScratch::default();
        unsafe {
            run_captured_copies(&mut jobs, staging.as_mut_ptr(), &mut scratch);
        }
        assert!(jobs.is_empty());
        assert_eq!(staging, expected_staging, "staging bytes and untouched gaps must match identically");
        // Hash runs stay exact per-chunk (`2 * CHUNK` stride means 32 distinct PieceHashRuns -> zero clean gaps bridged!).
        assert_eq!(scratch.cap_hash_runs.len(), 32);
        for (i, hr) in scratch.cap_hash_runs.iter().enumerate() {
            assert_eq!(hr.piece, CAPTURE_SERIAL_PIECE);
            assert_eq!(hr.count, 1);
            assert_eq!(hr.start, i);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn hash_chunk_avx2_for_test(chunk: &[u8; CHUNK]) -> u64 {
        use std::arch::x86_64::*;
        let v0 = _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>());
        let v1 = _mm256_loadu_si256(chunk.as_ptr().add(32).cast::<__m256i>());
        hash_m256_pair(v0, v1)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn hash_chunks_hoisted_avx2_for_test(chunks: &[[u8; CHUNK]]) -> Vec<u64> {
        use std::arch::x86_64::*;
        let hc = Avx2HashConsts::new();
        chunks
            .iter()
            .map(|c| {
                let v0 = _mm256_loadu_si256(c.as_ptr().cast::<__m256i>());
                let v1 = _mm256_loadu_si256(c.as_ptr().add(32).cast::<__m256i>());
                hc.hash_pair(v0, v1)
            })
            .collect()
    }

    #[test]
    fn hoisted_avx2_hash_consts_matches_scalar_across_multiple_chunks() {
        let chunks: Vec<[u8; CHUNK]> = (0..16u8)
            .map(|k| std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(k.wrapping_mul(19))))
            .collect();
        let expected: Vec<u64> = chunks.iter().map(|c| chunk_hash(c)).collect();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let got = unsafe { hash_chunks_hoisted_avx2_for_test(&chunks) };
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn vectorized_hash_m256_pair_single_bit_avalanche_and_lane_transposition_distinctness() {
        assert_eq!(hash_words([0; 8]), ZERO_HASH);
        let check_parity = |chunk: &[u8; CHUNK]| -> u64 {
            let h_scalar = chunk_hash(chunk);
            assert_eq!(h_scalar, hash_words(read_chunk_words(chunk)));
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let h_avx2 = unsafe { hash_chunk_avx2_for_test(chunk) };
                assert_eq!(h_avx2, h_scalar, "AVX2 hash_m256_pair must match scalar hash_words bit-for-bit");
            }
            h_scalar
        };

        // 1. Single-bit flip avalanche across ALL 512 bits on zero, mixed, and high-bit (>= 0x80) inputs.
        let bases: [[u8; CHUNK]; 3] = [
            [0u8; CHUNK],
            std::array::from_fn(|i| ((i.wrapping_mul(137)) ^ 0x5A) as u8),
            std::array::from_fn(|i| 0x80u8 | ((i.wrapping_mul(29) ^ 0x33) as u8)),
        ];
        for base in &bases {
            let h0 = check_parity(base);
            for bit in 0..(CHUNK * 8) {
                let mut flipped = *base;
                flipped[bit / 8] ^= 1u8 << (bit % 8);
                let h1 = check_parity(&flipped);
                assert_ne!(h1, h0, "flipping bit {bit} failed to change chunk_hash");
            }
        }

        // 2. Swapping ANY two distinct 32-bit lanes (16 choose 2 = 120 pairs) must change chunk_hash.
        let mut dwords = [0u32; 16];
        for (i, d) in dwords.iter_mut().enumerate() {
            *d = 0x8001_0001u32.wrapping_add((i as u32).wrapping_mul(0x0103_070Bu32));
        }
        let dwords_to_bytes = |ds: &[u32; 16]| -> [u8; CHUNK] {
            let mut out = [0u8; CHUNK];
            for (i, &d) in ds.iter().enumerate() {
                out[i * 4..(i + 1) * 4].copy_from_slice(&d.to_le_bytes());
            }
            out
        };
        let h_dw0 = check_parity(&dwords_to_bytes(&dwords));
        for i in 0..16 {
            for j in (i + 1)..16 {
                let mut swapped = dwords;
                swapped.swap(i, j);
                let h_sw = check_parity(&dwords_to_bytes(&swapped));
                assert_ne!(h_sw, h_dw0, "swapping 32-bit lanes ({i}, {j}) collided");
            }
        }

        // 3. Swapping ANY two distinct 64-bit lanes (8 choose 2 = 28 pairs) must change chunk_hash.
        let mut qwords = [0u64; 8];
        for (i, q) in qwords.iter_mut().enumerate() {
            *q = 0x9000_0001_8000_0003u64.wrapping_add((i as u64).wrapping_mul(0x1111_2222_3333_4445u64));
        }
        let qwords_to_bytes = |qs: &[u64; 8]| -> [u8; CHUNK] {
            let mut out = [0u8; CHUNK];
            for (i, &q) in qs.iter().enumerate() {
                out[i * 8..(i + 1) * 8].copy_from_slice(&q.to_le_bytes());
            }
            out
        };
        let h_qw0 = check_parity(&qwords_to_bytes(&qwords));
        for i in 0..8 {
            for j in (i + 1)..8 {
                let mut swapped = qwords;
                swapped.swap(i, j);
                let h_sw = check_parity(&qwords_to_bytes(&swapped));
                assert_ne!(h_sw, h_qw0, "swapping 64-bit lanes ({i}, {j}) collided");
            }
        }
    }

    #[test]
    fn zero_merge_copy_parallel_scan_capture_stages_directly_from_worker_pieces_at_32_pages() {
        for &(num_pages, expected_pieces) in &[(32usize, 2usize), (448usize, 7usize)] {
            let mut mem = vec![0u8; num_pages * PAGE];
            let piece_len = if num_pages < 128 { 16 } else { 64 };
            for p in 0..num_pages {
                let off = p * PAGE;
                if p % piece_len == piece_len - 1 || p % piece_len == 0 {
                    // Dirty tail + head straddling worker piece boundaries.
                    mem[off + (CHUNKS - 1) * CHUNK] = (p as u8).wrapping_add(11) | 1;
                    mem[off] = (p as u8).wrapping_add(23) | 1;
                    mem[off + CHUNK + 5] = (p as u8 ^ 0x5A) | 1;
                } else if p % 4 == 1 {
                    // Small scatter-eligible chunks separated by a clean 64B gap at chunk 3.
                    mem[off + 2 * CHUNK + 7] = (p as u8) | 0x40;
                    mem[off + 4 * CHUNK + 19] = (p as u8) | 0x80;
                }
            }
            // Make a contiguous 36 KiB (>= SCATTER_RUN) run on pages 4..13 so both scatter (`small`)
            // and direct copy (`single`) paths execute on parallel captured spans.
            for idx in (4 * PAGE)..(13 * PAGE) {
                mem[idx] = ((idx.wrapping_mul(31)) ^ 0x3C) as u8 | 1;
            }

            let win_base = 0x6000_0000usize;
            let mut slots: Vec<Option<Box<[u64; CHUNKS]>>> = (0..num_pages).map(|_| None).collect();
            let page_slots: Vec<PageSlot> = (0..num_pages)
                .map(|p| PageSlot {
                    cpu: unsafe { mem.as_ptr().add(p * PAGE) } as usize,
                    win: win_base + p * PAGE,
                    slot: &mut slots[p] as *mut _,
                })
                .collect();

            let mut scratch = UploadScratch::default();
            let mut cap = ScanCapture::default();
            let (use_cap, shares) = unsafe { scan_pages_for_submit(&page_slots, &mut scratch, &mut cap) };
            assert!(use_cap, "{num_pages} pages must stay on capture path");
            assert!(shares.is_some(), "{num_pages} pages must engage parallel scan");
            assert!(cap.bytes.is_empty(), "{num_pages} pages parallel capture must not merge-copy bytes");
            assert!(cap.hashes.is_empty(), "{num_pages} pages parallel capture must not merge-copy hashes");
            assert_eq!(cap.active_pieces, expected_pieces);

            let mut cap_ref = ScanCapture::default();
            for p in 0..num_pages {
                scan_page_captured_scalar(
                    &mem[p * PAGE..(p + 1) * PAGE],
                    win_base + p * PAGE,
                    &None,
                    &mut cap_ref,
                );
            }
            assert_eq!(cap.runs, cap_ref.runs);

            // Partition captured spans into scatter (`small`) + direct copy (`single`) directly from
            // worker pieces `scratch.scan_cap_outs[..cap.active_pieces]`.
            let cap_outs = &scratch.scan_cap_outs[..cap.active_pieces];
            let mut small = Vec::new();
            let mut small_chunks = Vec::new();
            let mut single = Vec::new();
            partition_captured_small_runs(
                &cap.spans,
                &cap,
                cap_outs,
                1,
                |_| (win_base, num_pages * PAGE + TILE),
                &mut small,
                &mut small_chunks,
                &mut single,
            );
            assert!(!small.is_empty(), "expected small scatter-eligible captured spans");
            assert!(!single.is_empty(), "expected >= SCATTER_RUN single-copy captured spans");

            let total_bytes: usize = cap_ref.bytes.len();
            let mut staging = vec![0xEEu8; total_bytes];
            let mut expected_by_at: FxHashMap<usize, [u8; CHUNK]> = FxHashMap::default();
            {
                let mut ref_off = 0usize;
                for &(a, n) in &cap_ref.runs {
                    for k in 0..(n / CHUNK) {
                        let mut c = [0u8; CHUNK];
                        c.copy_from_slice(&cap_ref.bytes[ref_off..ref_off + CHUNK]);
                        expected_by_at.insert(a + k * CHUNK, c);
                        ref_off += CHUNK;
                    }
                }
            }

            let mut jobs = Vec::new();
            let mut dst_off = 0usize;
            for (r, &(piece, chunk)) in small.iter().zip(small_chunks.iter()) {
                jobs.push(UploadCopyJob::new(r.at, r.cpu_src, dst_off, r.len, piece, chunk));
                dst_off += r.len;
            }
            for sp in adjacent_captured_runs(&single, true) {
                let pb = capture_piece_bytes(&cap, cap_outs, sp.piece);
                let chunk = sp.chunk as usize;
                jobs.push(UploadCopyJob::new(
                    sp.at, unsafe { pb.as_ptr().add(chunk * CHUNK) } as usize,
                    dst_off, sp.len, sp.piece, chunk,
                ));
                dst_off += sp.len;
            }
            assert_eq!(dst_off, total_bytes);

            let job_meta: Vec<(usize, usize, usize)> = jobs.iter().map(|j| (j.at, j.offset(), j.len())).collect();
            let mut ch_scratch = CopyHashScratch::default();
            unsafe { run_captured_copies(&mut jobs, staging.as_mut_ptr(), &mut ch_scratch) };
            assert!(jobs.is_empty());

            // Verify every staged byte matches scalar reference at its exact window address.
            for (at, off, n) in job_meta {
                for k in 0..(n / CHUNK) {
                    let got = &staging[off + k * CHUNK..off + (k + 1) * CHUNK];
                    let exp = expected_by_at.get(&(at + k * CHUNK)).expect("staged chunk must exist in ref");
                    assert_eq!(got, exp.as_slice(), "staged bytes mismatch at {:#x}", at + k * CHUNK);
                }
            }

            // Publish hashes directly from worker pieces into `mapped` and verify every tile's `sent`.
            let mut mapped: FxHashMap<usize, TileEntry> = FxHashMap::default();
            for t in (win_base..(win_base + num_pages * PAGE).next_multiple_of(TILE)).step_by(TILE) {
                mapped.insert(t, TileEntry::with_holes((0, 0), 0));
            }
            publish_piece_hash_runs(&mut mapped, &ch_scratch.cap_hash_runs, &cap, cap_outs);
            for (&at, exp_bytes) in &expected_by_at {
                let tile = at & !(TILE - 1);
                let page_idx = (at - tile) / PAGE;
                let chunk_idx = (at & (PAGE - 1)) / CHUNK;
                let sent_h = mapped[&tile].sent[page_idx]
                    .as_deref()
                    .map_or(ZERO_HASH, |arr| arr[chunk_idx]);
                assert_eq!(sent_h, chunk_hash(exp_bytes), "published hash mismatch at {at:#x}");
            }

            scratch.scan_captured = cap;
            scratch.trim_capture_retention();
            assert!(
                scratch.capture_retained_bytes() <= MAX_RETAINED_CAPTURE_BYTES,
                "retained capture bytes {} exceeded budget {}",
                scratch.capture_retained_bytes(),
                MAX_RETAINED_CAPTURE_BYTES
            );
        }
    }
}
