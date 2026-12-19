use super::super::{
    plan_capture_job, stage_capture_plan, CopyHashScratch, UploadCopyJob, UploadScratch, TILE,
};
use super::*;

const SENTINEL: u8 = 0xa5;
const CUTS: [usize; 3] = [512, 1024, 2048];

struct Batch {
    // Each span belongs to exactly one separately allocated, immutable snapshot.
    _pieces: Vec<Vec<u8>>,
    spans: Vec<CapturedCopySpan>,
    expected: Vec<u8>,
}

fn batch(bytes: usize, layout: usize) -> Batch {
    let count = if layout == 0 { 1 } else { 4 };
    let mut pieces: Vec<Vec<u8>> = (0..count).map(|_| Vec::new()).collect();
    let mut offsets = Vec::new();
    let mut expected = vec![SENTINEL; CHUNK];
    let mut remaining = bytes;
    while remaining > 0 {
        let i = offsets.len();
        let k = i % count;
        let size = remaining.min(match layout {
            0 => bytes,
            // A long span with small neighbors. Several partitions share its indices.
            1 if i == 1 => bytes / 2,
            1 => (13 + (i * 37) % 57) * CHUNK,
            // Many disjoint compact copies with destination and source holes.
            _ => (1 + (i * 11) % 23) * CHUNK,
        });
        let src = &mut pieces[k];
        src.resize(src.len() + (1 + i % 3) * CHUNK, 0x37);
        let start = src.len();
        src.extend((0..size).map(|j| ((j * 31 + i * 131 + j / 257 + k * 71) % 251) as u8));
        let dst = expected.len();
        expected.extend_from_slice(&src[start..start + size]);
        offsets.push((k, start, dst, size));
        expected.resize(
            expected.len()
                + if layout == 0 {
                    CHUNK
                } else {
                    (i % 3 + 1) * CHUNK
                },
            SENTINEL,
        );
        remaining -= size;
    }
    let spans = offsets
        .into_iter()
        .map(|(k, start, dst_off, len)| CapturedCopySpan {
            src_ptr: pieces[k][start..].as_ptr(),
            dst_off,
            len,
        })
        .collect();
    Batch {
        _pieces: pieces,
        spans,
        expected,
    }
}

fn verify_shape(spans: &[CapturedCopySpan]) {
    let total = spans.iter().map(|s| s.len).sum::<usize>();
    let mut out = [CapturedSlice::default(); MAX_CAPTURE_SLICES];
    let n = partition_captured_spans(spans, total, &mut out);
    if total < 128 << 10 {
        assert_eq!(n, 0);
        return;
    }
    assert!((2..=8).contains(&n));
    let target = total
        .div_ceil((total / (64 << 10)).min(8))
        .next_multiple_of(CHUNK);
    let mut covered = vec![0usize; spans.len()];
    let mut bytes = 0;
    for (j, a) in out[..n].iter().enumerate() {
        assert!(a.first <= a.last && a.last < spans.len());
        let mut size = 0;
        for i in a.first..=a.last {
            let from = if i == a.first { a.start } else { 0 };
            let to = if i == a.last { a.end } else { spans[i].len };
            assert_eq!(covered[i], from);
            assert!(from <= to && to <= spans[i].len);
            size += to - from;
            covered[i] = to;
        }
        assert!(size > 0 && size <= target);
        if j + 1 < n {
            assert_eq!(size, target);
        }
        bytes += size;
    }
    assert_eq!(bytes, total);
    for (sp, n) in spans.iter().zip(covered) {
        assert_eq!(sp.len, n);
    }
}

#[test]
fn ranges_are_exact_even_across_piece_boundaries_holes_and_empty_spans() {
    verify_shape(&[]);
    for layout in 0..3 {
        for size in [
            1,
            64,
            131071,
            131072,
            131073,
            511 << 10,
            512 << 10,
            (513 << 10) + 1,
            (1 << 20) + 64,
            2 << 20,
            4 << 20,
        ] {
            let mut b = batch(size, layout);
            let empty = CapturedCopySpan {
                src_ptr: std::ptr::null(),
                dst_off: 0,
                len: 0,
            };
            b.spans.insert(0, empty);
            b.spans.insert(b.spans.len() / 2, empty);
            b.spans.push(empty);
            verify_shape(&b.spans);
            let before = b.spans.clone();
            let mut stage = vec![SENTINEL; b.expected.len()];
            for threshold in CUTS {
                stage.fill(SENTINEL);
                let shares =
                    unsafe { stage_capture_spans(stage.as_mut_ptr(), &b.spans, threshold << 10) };
                let n = shares.by_caller + shares.by_workers;
                assert_eq!(n, if size < (threshold << 10) { 1 } else { 8 });
                assert!(
                    stage == b.expected,
                    "layout {layout} size {size} threshold {threshold}"
                );
                assert_eq!(before, b.spans);
            }
        }
    }
}

#[test]
fn opt_in_is_explicit_and_dispatch_matches_reference() {
    for s in [
        None,
        Some(""),
        Some("0"),
        Some("1"),
        Some("513"),
        Some("1024kb"),
    ] {
        assert_eq!(parse_stage_slices_kib(s), None);
    }
    for k in CUTS {
        assert_eq!(parse_stage_slices_kib(Some(&k.to_string())), Some(k << 10));
    }
    for layout in 0..3 {
        for size in [513 << 10, 2 << 20] {
            let b = batch(size, layout);
            let mut scratch = CopyHashScratch::default();
            scratch.cap_copy_spans.clone_from(&b.spans);
            let mut stage = vec![SENTINEL; b.expected.len()];
            unsafe { stage_capture_plan(stage.as_mut_ptr(), &mut scratch) };
            assert!(stage == b.expected);
        }
    }
}

#[test]
fn packed_staging_keeps_piece_boundaries_and_disjoint_hash_runs() {
    // Pack many little jobs into two contiguous staging spans. Each GPU
    // destination is separated from the next by a GPU-owned chunk.
    let mut scratch = UploadScratch::default();
    const N: usize = (256 << 10) / CHUNK;
    let a = vec![0x31u8; N * CHUNK];
    let b = vec![0x82u8; N * CHUNK];
    for (piece, bytes) in [&a, &b].into_iter().enumerate() {
        for j in 0..N {
            let i = piece * N + j;
            plan_capture_job(
                UploadCopyJob {
                    at: TILE + 2 * i * CHUNK,
                    src: bytes[j * CHUNK..].as_ptr() as usize,
                    off: (i + 1) * CHUNK,
                    n: CHUNK,
                    cap_piece: piece as u16,
                    cap_chunk: j,
                },
                &mut scratch.copy_hash,
            );
        }
    }
    let plan = &scratch.copy_hash;
    assert_eq!(plan.cap_copy_spans.len(), 2);
    assert_eq!(plan.cap_hash_runs.len(), 2 * N);
    let mut dst = vec![SENTINEL; (2 * N + 2) * CHUNK];
    unsafe { stage_capture_spans(dst.as_mut_ptr(), &plan.cap_copy_spans, 512 << 10) };
    assert_eq!(&dst[CHUNK..(N + 1) * CHUNK], a.as_slice());
    assert_eq!(&dst[(N + 1) * CHUNK..(2 * N + 1) * CHUNK], b.as_slice());
    assert!(dst[..CHUNK]
        .iter()
        .chain(&dst[(2 * N + 1) * CHUNK..])
        .all(|&x| x == SENTINEL));
    for (i, run) in plan.cap_hash_runs.iter().enumerate() {
        assert_eq!((run.at, run.count), (TILE + 2 * i * CHUNK, 1));
        assert_eq!((run.piece, run.start), ((i / N) as u16, i % N));
    }
    scratch.clear();
    assert!(scratch.copy_hash.cap_hash_runs.is_empty());
    assert!(scratch.copy_hash.cap_copy_spans.is_empty());
}

#[test]
fn submit_scan_stages_original_bytes_and_preserves_gpu_gaps_until_publish() {
    use super::super::{
        capture_piece_bytes, chunk_hash, publish_piece_hash_runs, scan_pages_for_submit, FxHashMap,
        PageSlot, ScanCapture, TileEntry, CHUNKS, PAGE, ZERO_HASH,
    };
    // More than 2 MiB of payload, with one clean chunk at each page boundary.
    // Scan twice to exercise retained storage and both visitors in the opt-in matrix.
    const PAGES: usize = 544;
    let mut cpu = vec![0u8; PAGES * PAGE];
    let mut expected = vec![SENTINEL; cpu.len() + 2 * CHUNK];
    for (i, p) in cpu.chunks_exact_mut(PAGE).enumerate() {
        let n = PAGE - CHUNK;
        p[..n].fill((i % 247 + 1) as u8);
        expected[CHUNK + i * PAGE..CHUNK + i * PAGE + n].copy_from_slice(&p[..n]);
    }
    let mut slots = vec![None; PAGES];
    let pages: Vec<_> = slots
        .iter_mut()
        .enumerate()
        .map(|(i, slot)| PageSlot {
            cpu: cpu[i * PAGE..].as_ptr() as usize,
            win: TILE + i * PAGE,
            slot,
        })
        .collect();
    let mut scratch = UploadScratch::default();
    let mut cap = ScanCapture::default();
    for _ in 0..2 {
        assert!(unsafe { scan_pages_for_submit(&pages, &mut scratch, &mut cap).0 });
    }
    assert!(slots.iter().all(Option::is_none));
    assert_eq!(cap.spans.len(), PAGES);
    cpu.fill(0x5c);
    for (i, sp) in cap.spans.iter().enumerate() {
        assert_eq!((sp.at, sp.len), (TILE + i * PAGE, PAGE - CHUNK));
        let start = sp.chunk as usize;
        let src = &capture_piece_bytes(&cap, &scratch.scan_cap_outs, sp.piece)
            [start * CHUNK..start * CHUNK + sp.len];
        plan_capture_job(
            UploadCopyJob {
                at: sp.at,
                src: src.as_ptr() as usize,
                off: CHUNK + i * PAGE,
                n: sp.len,
                cap_piece: sp.piece,
                cap_chunk: start,
            },
            &mut scratch.copy_hash,
        );
    }
    let mut stage = vec![SENTINEL; expected.len()];
    unsafe { stage_capture_plan(stage.as_mut_ptr(), &mut scratch.copy_hash) };
    assert!(stage == expected);
    let mut mapped = FxHashMap::default();
    for tile in (TILE..TILE + PAGES * PAGE).step_by(TILE) {
        mapped.insert(tile, TileEntry::with_holes((0, 0), 0));
    }
    // Only the explicit publication below transfers the staged hashes.
    publish_piece_hash_runs(
        &mut mapped,
        &scratch.copy_hash.cap_hash_runs,
        &cap,
        &scratch.scan_cap_outs,
    );
    for i in 0..PAGES {
        let page = TILE + i * PAGE;
        let entry = &mapped[&(page & !(TILE - 1))];
        let sent = entry.sent[(page % TILE) / PAGE].as_ref().unwrap();
        let hash = chunk_hash(&expected[CHUNK + i * PAGE..2 * CHUNK + i * PAGE]);
        assert!(sent[..CHUNKS - 1].iter().all(|&h| h == hash));
        assert_eq!(sent[CHUNKS - 1], ZERO_HASH);
    }
}
