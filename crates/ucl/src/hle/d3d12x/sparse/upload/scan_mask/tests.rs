use super::*;

#[derive(Debug, Copy, Clone)]
enum Pattern {
    Zero,
    Full,
    Alternating,
    Mixed,
    Edges,
}

const PATTERNS: [Pattern; 5] = [
    Pattern::Zero,
    Pattern::Full,
    Pattern::Alternating,
    Pattern::Mixed,
    Pattern::Edges,
];

// Mixed alternates clean pages
// with about 49% dirty pages containing clean gaps and variable-length streaks.
fn bits(pattern: Pattern, p: usize) -> u64 {
    match pattern {
        Pattern::Zero => 0,
        Pattern::Full => !0,
        Pattern::Alternating => 0x5555_5555_5555_5555u64.rotate_left((p % 2) as u32),
        Pattern::Edges => (1u64 << 63) | 1,
        Pattern::Mixed if p * 37 % 100 < 49 => {
            let streak = |k: usize| (1u64 << k) - 1;
            (streak(1 + p % 10) << (p % 4))
                | (streak(13 + p % 5) << 20)
                | if p % 2 == 0 { streak(9) << 50 } else { 0 }
        }
        Pattern::Mixed => 0,
    }
}

struct Sample {
    // All pointers refer to disjoint, stable allocations held here until the scan joins.
    _cpu: Vec<u8>,
    _sent: Vec<Option<Box<[u64; CHUNKS]>>>,
    pages: Vec<PageSlot>,
}

impl Sample {
    fn new(n: usize, pattern: Pattern, skew: usize) -> Self {
        let mut cpu = vec![0u8; n * PAGE + skew];
        let mut sent = vec![None; n];
        for (i, dst) in sent.iter_mut().enumerate() {
            let mask = bits(pattern, i);
            let page = &mut cpu[skew + i * PAGE..][..PAGE];
            let mut hashes = ZERO_HASHES;
            for k in 0..CHUNKS {
                let bytes = &mut page[k * CHUNK..][..CHUNK];
                if mask & (1u64 << k) != 0 {
                    bytes[0] = 1 + k as u8;
                    bytes[CHUNK - 1] = (i ^ k) as u8;
                    if i % 2 != 0 && k % 5 == 0 {
                        // Changed nonzero to zero, including the last chunk of a run.
                        hashes[k] = chunk_hash(bytes);
                        bytes.fill(0);
                    }
                } else if i % 2 != 0 && !matches!(pattern, Pattern::Zero) {
                    bytes.fill(0x5D);
                    hashes[k] = chunk_hash(bytes);
                }
            }
            if i % 2 != 0 {
                *dst = Some(Box::new(hashes));
            }
        }
        let pages = sent
            .iter_mut()
            .enumerate()
            .map(|(i, slot)| PageSlot {
                cpu: cpu.as_ptr().wrapping_add(skew + i * PAGE) as usize,
                // Occasional window holes, independent of CPU contiguity.
                win: TILE + (i + i / 37) * PAGE,
                slot,
            })
            .collect();
        Self {
            _cpu: cpu,
            _sent: sent,
            pages,
        }
    }
}

#[derive(Default)]
struct Output {
    scratch: UploadScratch,
    cap: ScanCapture,
}

impl Output {
    fn run(&mut self, input: &Sample, masked: bool) -> bool {
        self.cap.clear();
        let pages = &input.pages;
        if pages.is_empty() {
            return false;
        }
        // Keep the 2048-page ceiling and worker partition identical in both arms.
        if pages.len() > SCAN_CAPTURE_MAX_PAGES {
            return unsafe { scan_pages_for_submit(pages, &mut self.scratch, &mut self.cap).0 };
        }
        let pieces = &mut self.scratch.scan_cap_outs;
        unsafe {
            if masked {
                super::scan(pages, &mut self.cap, pieces);
            } else {
                scan_pages_impl(pages, &mut self.cap, pieces);
            }
        }
        true
    }

    fn trim(&mut self) {
        self.scratch.scan_captured = std::mem::take(&mut self.cap);
        self.scratch.trim_capture_retention();
        assert!(self.scratch.capture_retained_bytes() <= MAX_RETAINED_CAPTURE_BYTES);
        self.cap = std::mem::take(&mut self.scratch.scan_captured);
    }

    fn compare(&self, reference: &Self) {
        fn compare_cap(a: &ScanCapture, b: &ScanCapture) {
            assert_eq!(a.active_pieces, b.active_pieces);
            assert!(a.runs == b.runs, "window runs");
            assert!(a.spans == b.spans, "span offsets or worker boundaries");
            assert!(a.bytes == b.bytes, "captured bytes");
            assert!(a.hashes == b.hashes, "captured hashes");
        }
        compare_cap(&self.cap, &reference.cap);
        for i in 0..self.cap.active_pieces {
            compare_cap(
                &self.scratch.scan_cap_outs[i],
                &reference.scratch.scan_cap_outs[i],
            );
        }
    }
}

#[test]
fn scan_mask_streaks_preserve_gpu_gaps_and_page_boundaries() {
    let base = TILE;
    for mask in [
        0u64,
        !0,
        1,
        1 << 63,
        (!0u64) << 4,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
    ] {
        let mut expected = vec![(base - CHUNK, CHUNK)];
        let mut actual = expected.clone();
        for k in 0..64 {
            if mask & (1u64 << k) != 0 {
                push_run(&mut expected, base + k * CHUNK, CHUNK);
            }
        }
        append_runs(&mut actual, base, mask);
        assert_eq!(actual, expected);
    }
    for first in 0..64 {
        for last in first..64 {
            let mut runs = Vec::new();
            append_runs(&mut runs, base, (!0u64 << first) & (!0u64 >> (63 - last)));
            assert_eq!(runs, [(base + first * CHUNK, (last - first + 1) * CHUNK)]);
        }
    }
}

#[test]
fn scan_mask_no_growth_before_fallback_and_exact_spare_space() {
    let mut dst = ScanCapture::default();
    let no_emit =
        |_: &mut Page<'_>| -> () { panic!("must fall back before the scanner reads the page") };
    assert!(!capture_page(&mut dst, TILE, no_emit));
    dst.bytes.reserve_exact(PAGE);
    assert!(!capture_page(&mut dst, TILE, no_emit));
    dst.hashes.reserve_exact(CHUNKS);
    dst.bytes.resize(dst.bytes.capacity() - PAGE + 1, 0x77);
    assert!(!capture_page(&mut dst, TILE, no_emit));
    dst.bytes.pop();
    dst.hashes.resize(dst.hashes.capacity() - CHUNKS + 1, 9);
    assert!(!capture_page(&mut dst, TILE, no_emit));
    dst.hashes.pop();
    let capacities = (dst.bytes.capacity(), dst.hashes.capacity());
    assert!(capture_page(&mut dst, TILE, |sink| {
        scan_page_chunks_scalar_with(&[7; PAGE], TILE, &None, 0, CHUNKS, sink);
    }));
    assert_eq!(dst.runs, [(TILE, PAGE)]);
    assert_eq!((dst.bytes.len(), dst.hashes.len()), capacities);
    assert_eq!((dst.bytes.capacity(), dst.hashes.capacity()), capacities);
}

#[test]
fn scan_mask_scalar_and_native_match_across_pages_and_holes() {
    for pattern in PATTERNS {
        for skew in [0, 3] {
            let input = Sample::new(9, pattern, skew);
            let mut expected = ScanCapture::default();
            for p in &input.pages {
                let page = unsafe { std::slice::from_raw_parts(p.cpu as *const u8, PAGE) };
                scan_page_chunks_scalar_with(
                    page,
                    p.win,
                    unsafe { &*p.slot },
                    0,
                    CHUNKS,
                    &mut expected,
                );
            }
            let mut result = ScanCapture::default();
            result.bytes.reserve(PAGE * input.pages.len());
            result.hashes.reserve(CHUNKS * input.pages.len());
            unsafe { scalar(&input.pages, &mut result) };
            assert_eq!(result.runs, expected.runs);
            assert!(result.bytes == expected.bytes && result.hashes == expected.hashes);
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                result.clear();
                unsafe { avx2(&input.pages, &mut result) };
                assert_eq!(result.runs, expected.runs);
                assert!(result.bytes == expected.bytes && result.hashes == expected.hashes);
            }
        }
    }
}

#[test]
fn scan_mask_serial_parallel_and_burst_capture_match() {
    for n in [0, 1, 31, 32, 127, 128, 383, 384, 730, 800, 2048, 2049] {
        let input = Sample::new(n, Pattern::Mixed, 0);
        let mut a = Output::default();
        let mut b = Output::default();
        for _ in 0..3 {
            let capture = n != 0 && n <= SCAN_CAPTURE_MAX_PAGES;
            assert_eq!(a.run(&input, false), capture);
            assert_eq!(b.run(&input, true), capture);
            b.compare(&a);
            a.trim();
            b.trim();
        }
    }
}
