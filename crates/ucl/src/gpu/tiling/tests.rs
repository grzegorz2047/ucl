#![cfg(feature = "t-core-host")]
use super::*;

mod bc_compute;

const MODES: [u32; 14] = [1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27];

fn configs() -> Vec<PipeConfig> {
    let mut v = vec![];
    for (p, k) in [(0, 0), (1, 0), (2, 0), (3, 1), (2, 2), (3, 2), (4, 2), (3, 3), (4, 3), (5, 3)] {
        v.push(PipeConfig { pipes_log2: p, pkrs_log2: k });
    }
    v
}

/// Linear levels are copied a row at a time: the same bytes as element by element, for every
/// element size, padded rows, every mip and a source cut short (inside a row and inside an
/// element).
#[test]
fn linear_levels_detile_by_rows_as_by_elements() {
    let by_elements = |c: &Chain, src: &[u8], i: usize| {
        let l = c.levels[i];
        let e = 1usize << c.layout.elem_log2;
        let mut out = vec![0u8; l.width * l.height * e];
        for y in 0..l.height {
            for x in 0..l.width {
                let o = c.element_at(&l, x, y, 0);
                if let Some(s) = src.get(o..o + e) {
                    out[(y * l.width + x) * e..][..e].copy_from_slice(s);
                }
            }
        }
        out
    };
    for e in 0..5u32 {
        for (w, h, mips) in [(3840u32, 4u32, 1u32), (1920, 3, 1), (77, 13, 4), (1, 1, 1), (300, 200, 9)] {
            let c = Chain::new(Layout::new(0, e, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap(), w, h, 1, mips);
            let full: Vec<u8> = (0..c.slice_bytes).map(|k| (k * 7 + 3) as u8 | 1).collect();
            for cut in [full.len(), full.len() / 2 + 1, 5, 0] {
                let src = &full[..cut];
                for i in 0..c.levels.len() {
                    assert_eq!(c.detile_level(src, i, 0), by_elements(&c, src, i), "e{e} {w}x{h} level {i} src {cut} B");
                }
            }
        }
    }
}


/// `detile_level` (offsets split by row and column) gives the bytes element-by-element
/// `element_at` does: every mode, element size and pipe configuration, every level (mip
/// tails too), a base swizzle and a slice, and a source cut short (bytes past it read as 0).
#[test]
fn detile_level_matches_element_by_element() {
    for mode in MODES {
        for e in 0..5u32 {
            for cfg in configs() {
                let mut lay = Layout::new(mode, e, cfg).unwrap();
                lay.base_xor = (lay.block_bytes / 2) & !((1 << e) - 1);
                let c = Chain::new(lay, 77, 45, 1, 7);
                let mem: Vec<u8> = (0..c.slice_bytes * 2).map(|i| (i * 131 % 251) as u8).collect();
                let short = &mem[..mem.len() * 3 / 5];
                let es = 1usize << e;
                for (k, l) in c.levels.iter().enumerate() {
                    for (slice, src) in [(0, &mem[..]), (3, short)] {
                        let mut want = vec![0u8; l.width * l.height * es];
                        for y in 0..l.height {
                            for x in 0..l.width {
                                let o = c.element_at(l, x, y, slice);
                                if let Some(s) = src.get(o..o + es) {
                                    want[(y * l.width + x) * es..][..es].copy_from_slice(s);
                                }
                            }
                        }
                        assert!(c.detile_level(src, k, slice) == want, "mode {mode} e {e} {cfg:?} level {k} slice {slice}");
                    }
                }
            }
        }
    }
}

/// A level detiled block by block, in rectangles of it, is the level `detile_level` gives:
/// every mode (linear too), element size and level (mip tails too), a base swizzle, slices.
#[test]
fn blocks_of_a_level_detile_as_the_level_does() {
    let mut seed = 0x9E37_79B9u32;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n
    };
    for mode in MODES.into_iter().chain([0]) {
        for e in 0..5u32 {
            for (k, cfg) in configs().into_iter().enumerate() {
                let mut lay = Layout::new(mode, e, cfg).unwrap();
                if mode != 0 && k % 2 == 1 {
                    lay.base_xor = (lay.block_bytes / 2) & !((1 << e) - 1);
                }
                let es = 1usize << e;
                let (w, h) = [(77, 45), (300, 130), (64, 64)][random(3)];
                let c = Chain::new(lay, w, h, 1, 9);
                for slice in [0usize, 3] {
                    let mem: Vec<u8> = (0..c.slice_bytes).map(|i| ((i + slice * 7) * 131 % 251) as u8).collect();
                    for (i, l) in c.levels.iter().enumerate() {
                        let want = c.detile_level(&mem, i, slice);
                        // the level cut into rectangles at block borders, each with its own pitch
                        let mut got = vec![0xEEu8; l.width * l.height * es];
                        let (bw, bh) = if l.tail.is_some() { (l.width, l.height) } else { (c.layout.block_w, c.layout.block_h) };
                        let mut y0 = 0;
                        while y0 < l.height {
                            let y1 = (y0 + bh * (1 + random(3))).min(l.height);
                            let mut x0 = 0;
                            while x0 < l.width {
                                let r = Rect { x0, y0, x1: (x0 + bw * (1 + random(3))).min(l.width), y1 };
                                let pitch = (r.x1 - r.x0) * es + random(3) * 64;
                                let mut out = vec![0xEEu8; pitch * (r.y1 - r.y0) + 64];
                                let (rows, columns) = c.blocks_of(i, r);
                                for by in rows {
                                    let (from, n) = (c.block_at(i, columns.start, by), columns.len() * c.layout.block_bytes);
                                    unsafe { c.detile_blocks(&mem[from..from + n], i, slice, by, columns.clone(), r, out.as_mut_ptr(), pitch) };
                                }
                                for y in r.y0..r.y1 {
                                    let row = (r.x1 - r.x0) * es;
                                    got[(y * l.width + r.x0) * es..][..row].copy_from_slice(&out[(y - r.y0) * pitch..][..row]);
                                    assert!(out[(y - r.y0) * pitch + row..(y - r.y0 + 1) * pitch].iter().all(|&b| b == 0xEE), "mode {mode} e{e} level {i}: bytes past a row written");
                                }
                                x0 = r.x1;
                            }
                            y0 = y1;
                        }
                        assert!(got == want, "mode {mode} e{e} {cfg:?} {w}x{h} level {i} slice {slice}");
                    }
                }
            }
        }
    }
}

#[test]
fn dense_level_shortcut_matches_the_row_walk_and_reuses_scratch() {
    let cfg = PipeConfig { pipes_log2: 3, pkrs_log2: 2 };
    let mut spans = Vec::new();
    let mut out = Vec::new();
    for mode in [0, 1, 5, 9, 25, 27, MODE_GCN_1D_THIN] {
        let c = Chain::new(Layout::new(mode, 2, cfg).unwrap(), 511, 505, 1, 9);
        let b = c.layout.block_bytes;
        let level = c.level_bytes(0);
        let blocks = level.len() / b;
        assert!(blocks >= 4);
        let n = (blocks * 3).div_ceil(4) * b;
        for start in [level.start, level.end - n] {
            // Split the same interval in two so that the first piece alone is too short.
            let split = start + n / 2;
            let expected = c.parts(&[(start, split), (split, start + n)]);
            assert_eq!(expected, [(0, Rect { x0: 0, y0: 0, x1: 511, y1: 505 })]);
            c.parts_with_scratch(&[(start, start + n)], &mut spans, &mut out);
            assert_eq!(out, expected);
            assert!(spans.is_empty());
        }
        c.parts_with_scratch(&[(0, c.slice_bytes)], &mut spans, &mut out);
        assert_eq!(out.len(), c.levels.len());
        for (i, l) in c.levels.iter().enumerate() {
            assert!(out.contains(&(i, Rect { x0: 0, y0: 0, x1: l.width, y1: l.height })));
        }
        let start = level.start;
        c.parts_with_scratch(&[(start, start + 1)], &mut spans, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, 0);
        assert!(out[0].1.y1 < 505);
        c.parts_with_scratch(&[], &mut spans, &mut out);
        assert!(out.is_empty());
    }
}

/// `parts` of some bytes: the rectangles hold every element those bytes are part of, and none
/// that lies in no block of theirs (unless the level goes as a whole).
#[test]
fn parts_of_some_bytes_are_the_blocks_they_are_in() {
    let cfg = PipeConfig { pipes_log2: 5, pkrs_log2: 3 };
    let mut seed = 0x1234_5679u32;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n
    };
    for mode in [0u32, 1, 5, 9, 21, 25, 27] {
        for e in [0u32, 2, 3, 4] {
            for (w, h, mips) in [(700u32, 300u32, 1u32), (1030, 260, 11), (64, 64, 7), (33, 900, 4)] {
                let c = Chain::new(Layout::new(mode, e, cfg).unwrap(), w, h, 1, mips);
                for round in 0..6 {
                    // a few sorted ranges of whole 4 KiB pages (the last one may be a part)
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let mut at = random(c.slice_bytes.div_ceil(0x1000)) * 0x1000;
                    for _ in 0..1 + round {
                        let to = (at + 0x1000 * (1 + random(5))).min(c.slice_bytes);
                        if at >= to {
                            break;
                        }
                        ranges.push((at, to));
                        at = to + 0x1000 * (1 + random(60));
                    }
                    if ranges.is_empty() {
                        continue;
                    }
                    let parts = c.parts(&ranges);
                    let in_ranges = |a: usize, b: usize| ranges.iter().any(|r| a < r.1 && r.0 < b);
                    for (i, l) in c.levels.iter().enumerate() {
                        let mine: Vec<Rect> = parts.iter().filter(|p| p.0 == i).map(|p| p.1).collect();
                        assert!(mine.iter().all(|r| r.x0 < r.x1 && r.y0 < r.y1 && r.x1 <= l.width && r.y1 <= l.height), "{mine:?} of {l:?}");
                        let whole = mine.len() == 1 && mine[0] == (Rect { x0: 0, y0: 0, x1: l.width, y1: l.height });
                        for y in 0..l.height {
                            for x in 0..l.width {
                                let n = mine.iter().filter(|r| (r.x0..r.x1).contains(&x) && (r.y0..r.y1).contains(&y)).count();
                                let o = c.element_at(l, x, y, 0);
                                if in_ranges(o, o + (1 << e)) {
                                    assert_eq!(n, 1, "mode {mode} e{e} {w}x{h} level {i}: element ({x}, {y}) is in {n} parts of {mine:?}, {ranges:x?}");
                                } else if n > 0 && !whole {
                                    let block = l.offset + (o - l.offset) / c.layout.block_bytes * c.layout.block_bytes;
                                    // (linear: a row of 256-byte pieces goes as a whole)
                                    let row = if mode == 0 { l.pitch << e } else { c.layout.block_bytes };
                                    let block = if mode == 0 { l.offset + (o - l.offset) / row * row } else { block };
                                    assert!(in_ranges(block, block + row), "mode {mode} e{e} {w}x{h} level {i}: element ({x}, {y}) of no written block");
                                }
                                assert!(n <= 1);
                            }
                        }
                    }
                }
            }
        }
    }
    // all of a slice's bytes: every level as a whole
    let c = Chain::new(Layout::new(27, 2, cfg).unwrap(), 1030, 260, 1, 11);
    let parts = c.parts(&[(0, c.slice_bytes)]);
    assert_eq!(parts.len(), 11);
    assert!(parts.iter().all(|&(i, r)| r == Rect { x0: 0, y0: 0, x1: c.levels[i].width, y1: c.levels[i].height }));
    assert!(c.parts(&[]).is_empty());
}

/// every mode, element size and pipe configuration: the in-block mapping is a permutation
/// of the block's elements (catches a mis-parsed table or a wrong block shape)
#[test]
fn every_pattern_is_a_permutation_of_its_block() {
    for mode in MODES {
        for e in 0..5 {
            for cfg in configs() {
                let l = Layout::new(mode, e, cfg).unwrap();
                assert_eq!(l.block_w * l.block_h << e, l.block_bytes, "mode {mode} e {e}");
                let mut seen = vec![false; l.block_bytes >> e];
                for y in 0..l.block_h {
                    for x in 0..l.block_w {
                        let o = l.offset(x, y, l.block_w);
                        assert_eq!(o & ((1 << e) - 1), 0, "mode {mode} e {e} {cfg:?}: misaligned");
                        assert!(!std::mem::replace(&mut seen[o >> e], true), "mode {mode} e {e} {cfg:?}: ({x},{y}) collides");
                    }
                }
            }
        }
    }
}

#[test]
fn high_coordinate_tables_keep_their_offsets_at_one_period() {
    let full = |bits: &[u64; 20], blk: u32, l: u32, shift: u32| -> Vec<u32> {
        (0..1u32 << (16 - l.min(16)))
            .map(|c| {
                let mut off = 0u32;
                for (i, &b) in bits[..blk as usize].iter().enumerate() {
                    let mask = ((b >> shift) & 0xFFFF) as u32;
                    off |= ((mask & (c << l)).count_ones() & 1) << i;
                }
                off
            })
            .collect()
    };
    let check = |l: &Layout, bits: &[u64; 20], what: &str| {
        let blk = l.block_bytes.trailing_zeros();
        for (t, b, shift) in [(&l.hx, l.block_w, 0), (&l.hy, l.block_h, 16), (&l.hz, l.block_d, 32)] {
            let want = full(bits, blk, b.trailing_zeros(), shift);
            assert!(t.len().is_power_of_two() && t.len() <= want.len(), "{what}: table of {} for {}", t.len(), want.len());
            for c in (0..1usize << 18).step_by(3).chain([u32::MAX as usize, (1 << 40) + 5]) {
                assert_eq!(t[c % t.len()], want[c % want.len()], "{what}: shift {shift} coordinate block {c}");
            }
        }
        assert!(l.hz.len() <= 64, "{what}: {} z entries", l.hz.len());
    };
    for cfg in configs() {
        for e in 0..5 {
            for mode in MODES {
                let l = Layout::new(mode, e, cfg).unwrap();
                check(&l, &pattern_bits(PATTERNS, mode, e, cfg).unwrap(), &format!("2D mode {mode} e {e} {cfg:?}"));
            }
            for mode in [5u32, 9, 17, 21, 25, 26] {
                let l = Layout::new_3d(mode, e, cfg).unwrap();
                check(&l, &pattern_bits(PATTERNS_3D, mode, e, cfg).unwrap(), &format!("3D mode {mode} e {e} {cfg:?}"));
            }
        }
    }
}

/// Sizes of retail textures (TTPF): the space each takes in the archive.
#[test]
fn mip_chain_sizes_match_retail_textures() {
    let cfg = PipeConfig { pipes_log2: 0, pkrs_log2: 0 };
    // (mode, element log2, side, width, height, mips, bytes)
    for (mode, e, side, w, h, mips, bytes) in [
        (5, 4, 4, 128, 1024, 5, 192512), // BC7, 4 KB tiles
        (5, 2, 1, 128, 128, 7, 90112),   // BGRA8
        (5, 4, 4, 512, 64, 9, 65536),
        (5, 3, 4, 64, 512, 9, 61440), // BC1
        (10, 4, 4, 2048, 2048, 1, 4194304),
        (10, 4, 4, 512, 512, 8, 393216), // one slice of a 32-slice array
        (5, 4, 4, 16, 16, 5, 4096),      // all in the tail
    ] {
        let c = Chain::new(Layout::new(mode, e, cfg).unwrap(), w, h, side, mips);
        assert_eq!(c.slice_bytes, bytes, "{w}x{h} e{e} mode {mode} mips {mips}");
    }
}

/// Every level of a chain (with a mip tail) gets its own elements: tiling all levels with
/// distinct values and detiling them gives each back unchanged.
#[test]
fn mip_chain_levels_do_not_overlap() {
    for (mode, e, w, h, mips) in [(5u32, 2u32, 128u32, 96u32, 8u32), (10, 4, 64, 64, 7), (10, 0, 512, 128, 10), (1, 2, 40, 24, 6)] {
        let c = Chain::new(Layout::new(mode, e, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap(), w, h, 1, mips);
        let mut slice = vec![0u8; c.slice_bytes];
        let mut want = Vec::new();
        let mut n = 0u32;
        for (i, l) in c.levels.iter().enumerate() {
            let lin: Vec<u8> = (0..l.width * l.height << e)
                .map(|_| {
                    n = n.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (n >> 16) as u8 | 1
                })
                .collect();
            c.tile_level(&mut slice, i, 0, &lin);
            want.push(lin);
        }
        for (i, lin) in want.iter().enumerate() {
            assert_eq!(&c.detile_level(&slice, i, 0), lin, "mode {mode} e{e}: level {i} overwritten");
        }
    }
}

/// The 3D thick modes: every element size and pipe configuration maps a w × h × d block
/// onto its bytes one to one.
#[test]
fn every_thick_pattern_is_a_permutation_of_its_block() {
    for mode in [5u32, 9, 17, 21, 25, 26] {
        for e in 0..5 {
            for cfg in configs() {
                let l = Layout::new_3d(mode, e, cfg).unwrap();
                assert!(l.block_d > 1, "mode {mode}: thick");
                assert_eq!((l.block_w * l.block_h * l.block_d) << e, l.block_bytes, "mode {mode} e {e}");
                let mut seen = vec![false; l.block_bytes >> e];
                for z in 0..l.block_d {
                    for y in 0..l.block_h {
                        for x in 0..l.block_w {
                            let o = l.offset_z(x, y, z, l.block_w);
                            assert_eq!(o & ((1 << e) - 1), 0, "mode {mode} e {e} {cfg:?}: misaligned");
                            assert!(!std::mem::replace(&mut seen[o >> e], true), "mode {mode} e {e} {cfg:?}: ({x},{y},{z}) collides");
                        }
                    }
                }
            }
        }
    }
    // thin 3D modes are the 2D layout; 3D textures cannot use the D / 256 B modes
    let cfg = PipeConfig { pipes_log2: 0, pkrs_log2: 0 };
    assert_eq!(Layout::new_3d(24, 2, cfg).unwrap().block_d, 1);
    assert!(Layout::new_3d(10, 2, cfg).is_none() && Layout::new_3d(1, 2, cfg).is_none());

    // The 2D block-slab fast path must not change the legacy single-slice helpers on a
    // thick layout (volume callers normally use `tile_volume` / `detile_volume`).
    let chain = Chain::new_3d(Layout::new_3d(5, 2, cfg).unwrap(), 19, 13, 4, 1, 1);
    let level = chain.levels[0];
    let linear: Vec<u8> = (0..level.width * level.height * 4).map(|i| (i * 37) as u8).collect();
    let mut tiled = vec![0u8; chain.slice_bytes];
    chain.tile_level(&mut tiled, 0, 1, &linear);
    assert_eq!(chain.detile_level(&tiled, 0, 1), linear);
}

/// The three volume textures of the retail TTPF archive (4 KB tiles, thick): the space each
/// takes there. The 256×32×8 R16 one is 128 KB as 2D slices, 256 KB as thick blocks
/// 8×16×16 (its depth padded to a block).
#[test]
fn thick_sizes_match_retail_volume_textures() {
    let cfg = PipeConfig { pipes_log2: 0, pkrs_log2: 0 };
    for (e, w, h, d, bytes) in [(1u32, 256u32, 32u32, 8u32, 262144usize), (3, 32, 64, 32, 524288), (3, 32, 32, 32, 262144)] {
        let c = Chain::new_3d(Layout::new_3d(5, e, cfg).unwrap(), w, h, d, 1, 1);
        assert_eq!(c.slice_bytes * c.layers(), bytes, "{w}x{h}x{d} e{e}");
    }
    let l = Layout::new_3d(5, 1, cfg).unwrap();
    assert_eq!((l.block_w, l.block_h, l.block_d), (8, 16, 16));
}

/// Every level and depth slice of a mipped 3D texture gets its own elements (thick 4 KB /
/// 64 KB with a mip tail, thin, linear).
#[test]
fn volume_levels_do_not_overlap() {
    let cfg = PipeConfig { pipes_log2: 0, pkrs_log2: 0 };
    for (mode, e, w, h, d, mips) in [(5u32, 2u32, 64u32, 32u32, 16u32, 7u32), (9, 0, 128, 128, 64, 8), (9, 4, 32, 32, 32, 6), (24, 2, 64, 64, 4, 5), (0, 1, 40, 8, 3, 4)] {
        let c = Chain::new_3d(Layout::new_3d(mode, e, cfg).unwrap(), w, h, d, 1, mips);
        let mut mem = vec![0u8; c.slice_bytes * c.layers()];
        let mut want = Vec::new();
        let mut n = 7u32;
        for (i, l) in c.levels.iter().enumerate() {
            let lin: Vec<u8> = (0..(l.width * l.height * l.depth) << e)
                .map(|_| {
                    n = n.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (n >> 16) as u8 | 1
                })
                .collect();
            c.tile_volume(&mut mem, i, &lin);
            want.push(lin);
        }
        for (i, lin) in want.iter().enumerate() {
            assert_eq!(&c.detile_volume(&mem, i), lin, "mode {mode} e{e}: level {i} overwritten");
        }
    }
}

/// Linear: rows padded to 256 bytes, levels from the smallest (addrlib
/// HwlComputeSurfaceInfoLinear); a level is padded from mip 0 halved rounding up (as the
/// console's layout library lays it out).
#[test]
fn linear_rows_are_padded_to_256_bytes() {
    let l = Layout::new(0, 2, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap();
    assert_eq!((l.block_w, l.block_h, l.block_bytes), (64, 1, 256));
    assert_eq!(l.offset(3, 2, 100), (2 * 128 + 3) * 4); // 100 px → 128 px per row
    let c = Chain::new(l, 100, 30, 1, 3);
    // mip 2 (25×7, padded from 30 / 4 → 8 rows of 64 px), mip 1 (50×15), mip 0 (100×30)
    assert_eq!((c.levels[2].height, c.levels[2].offset, c.levels[1].offset, c.levels[0].offset), (7, 0, 8 * 256, 8 * 256 + 15 * 256));
    assert_eq!(c.slice_bytes, 8 * 256 + 15 * 256 + 30 * 512);
}

/// SW_256B_S with bytes: a 16×16 block stored row by row (addrlib's first nibble row)
#[test]
fn sw_256b_s_bytes_are_row_major() {
    let l = Layout::new(1, 0, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap();
    assert_eq!((l.block_w, l.block_h), (16, 16));
    assert_eq!(l.offset(5, 3, 16), 3 * 16 + 5);
    assert_eq!(l.offset(1, 16, 32), 2 * 256 + 1); // second block row of a 2-block-wide surface
}

#[test]
fn t_sharp_bc7_layout() {
    let t = crate::gpu::desc::Image {
        address: 0x1_2345_0000 | 0x300,
        format: 181,
        width: 256,
        height: 130,
        depth: 1,
        ty: crate::gpu::desc::ImageType::D2,
        base_level: 0,
        last_level: 0,
        max_mip: 0,
        base_array: 0,
        dst_sel: [4, 5, 6, 7],
        swizzle_mode: 10,
        min_lod: 0.0,
    };
    let (l, w, h) = image_layout(&t, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap();
    assert_eq!((w, h, l.block_w, l.block_h, l.base_xor), (64, 33, 64, 64, 0x300));
    assert_eq!(l.size(w, h), 65536); // 33 block rows fit one 64×64 tile
    assert_eq!(element(56), Some((2, 1)));
    assert_eq!(element(72), None);
}

#[test]
fn tile_then_detile_round_trips_with_partial_blocks() {
    let l = Layout::new(25, 2, PipeConfig { pipes_log2: 4, pkrs_log2: 2 }).unwrap();
    let (w, h) = (200, 130);
    let lin: Vec<u8> = (0..w * h * 4).map(|i| (i * 7 + i / 977) as u8).collect();
    let t = l.tile(&lin, w, h);
    assert_eq!(t.len(), 2 * 2 * 65536);
    assert_eq!(l.detile(&t, w, h), lin);
}

/// The patterns found by eye on retail console textures are addrlib's SW_64KB_D (64 KB
/// tiles) and SW_4KB_S (4 KB tiles), bit for bit.
#[test]
fn standard_swizzle_matches_the_retail_texture_patterns() {
    let retail: [(u32, u32, &str); 10] = [
        (10, 4, "xyxyyxyxyxyx"),
        (5, 4, "yyxxyxyx"),
        (10, 3, "xyxxyyxyxyxyx"),
        (5, 3, "xyyxxyxyx"),
        (10, 2, "xxyyxyyxyxyxyx"),
        (5, 2, "xxyyyxyxyx"),
        (10, 1, "xxxyyyxyxyxyxyx"),
        (5, 1, "xxxyyyxyxyx"),
        (10, 0, "xxxyyyxyyxyxyxyx"),
        (5, 0, "xxxxyyyyyxyx"),
    ];
    for (mode, e, want) in retail {
        let l = Layout::new(mode, e, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap();
        // bit i of the element index: which coordinate moves it
        let got: String = (0..want.len())
            .map(|i| {
                let bit = 1u32 << (i as u32 + e);
                if l.ox.iter().any(|&o| o == bit) {
                    'x'
                } else if l.oy.iter().any(|&o| o == bit) {
                    'y'
                } else {
                    '?'
                }
            })
            .collect();
        assert_eq!(got, want, "mode {mode}, {} B elements", 1 << e);
    }
}

#[test]
fn layout_cache_shares_tables_and_isolates_base_xor() {
    let cfg = PipeConfig { pipes_log2: 4, pkrs_log2: 3 };
    let mut a = Layout::new(25, 4, cfg).unwrap();
    let b = Layout::new(25, 4, cfg).unwrap();
    assert!(std::ptr::eq(a.ox, b.ox) && std::ptr::eq(a.oy, b.oy) && std::ptr::eq(a.hx, b.hx));
    a.base_xor = 0x1000;
    assert_eq!(a.base_xor, 0x1000);
    assert_eq!(Layout::new(25, 4, cfg).unwrap().base_xor, 0, "mutating base_xor must not taint cached Layout");

    // Non-XOR mode shares the same cached tables regardless of PipeConfig.
    let c1 = Layout::new(9, 4, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap();
    let c2 = Layout::new(9, 4, cfg).unwrap();
    assert!(std::ptr::eq(c1.ox, c2.ox) && std::ptr::eq(c1.oy, c2.oy));

    // 2D and 3D thick layouts of the same mode do not collide in the cache.
    let d2 = Layout::new(9, 2, cfg).unwrap();
    let d3 = Layout::new_3d(9, 2, cfg).unwrap();
    assert_eq!(d2.block_d, 1);
    assert!(d3.block_d > 1);
    assert!(!std::ptr::eq(d2.ox, d3.ox));
    let d3_again = Layout::new_3d(9, 2, cfg).unwrap();
    assert!(std::ptr::eq(d3.ox, d3_again.ox) && std::ptr::eq(d3.oz, d3_again.oz));

    // Invalid lookups return None without inserting entries into the cache.
    assert!(Layout::new(99, 2, cfg).is_none());
    assert!(Layout::new(9, 5, cfg).is_none());
    assert!(Layout::new_3d(10, 2, cfg).is_none());
    let g = LAYOUT_CACHE.get().unwrap().read().unwrap();
    assert!(!g.contains_key(&(false, 99, 2, cfg)));
    assert!(!g.contains_key(&(false, 9, 5, PipeConfig { pipes_log2: 0, pkrs_log2: 0 })));
    assert!(!g.contains_key(&(true, 10, 2, PipeConfig { pipes_log2: 0, pkrs_log2: 0 })));
}

#[test]
fn tile_level_matches_element_by_element_and_exploits_contiguous_runs() {
    // Standard 2D modes with 1..4B elements must detect multi-element contiguous runs.
    assert!(Layout::new(5, 0, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap().run_elems >= 4);
    assert!(Layout::new(10, 2, PipeConfig { pipes_log2: 0, pkrs_log2: 0 }).unwrap().run_elems >= 2);
    for mode in MODES {
        for e in 0..5u32 {
            for cfg in configs() {
                let mut lay = Layout::new(mode, e, cfg).unwrap();
                lay.base_xor = (lay.block_bytes / 2) & !((1 << e) - 1);
                let c = Chain::new(lay, 77, 45, 1, 7);
                let es = 1usize << e;
                for (k, l) in c.levels.iter().enumerate() {
                    let lin: Vec<u8> = (0..l.width * l.height * es).map(|i| ((i * 53 + k * 17) % 251) as u8 | 1).collect();
                    for slice in [0usize, 3] {
                        let mut got = vec![0u8; c.slice_bytes];
                        let mut want = vec![0u8; c.slice_bytes];
                        c.tile_level(&mut got, k, slice, &lin);
                        for y in 0..l.height {
                            for x in 0..l.width {
                                let o = c.element_at(l, x, y, slice);
                                want[o..o + es].copy_from_slice(&lin[(y * l.width + x) * es..][..es]);
                            }
                        }
                        assert!(got == want, "tile_level mismatch: mode {mode} e {e} {cfg:?} level {k} slice {slice}");
                    }
                }
            }
        }
    }
}

#[test]
fn low_base_xor_bits_bound_runs_without_changing_bytes() {
    for (mode, e) in [(5, 0u32), (10, 2)] {
        let es = 1usize << e;
        for cfg in configs() {
            let plain = Layout::new(mode, e, cfg).unwrap();
            for xor in [es, 3 * es, plain.block_bytes / 2] {
                let mut layout = plain;
                layout.base_xor = xor;
                if xor == es {
                    assert_eq!(layout.effective_run(), 1, "mode {mode} e {e} {cfg:?}");
                }
                let chain = Chain::new(layout, 77, 45, 1, 1);
                let level = chain.levels[0];
                let linear: Vec<u8> = (0..level.width * level.height * es).map(|i| (i * 53 % 251) as u8).collect();
                let mut tiled = vec![0u8; chain.slice_bytes];
                chain.tile_level(&mut tiled, 0, 0, &linear);
                let mut want = vec![0u8; chain.slice_bytes];
                for y in 0..level.height {
                    for x in 0..level.width {
                        let offset = chain.element_at(&level, x, y, 0);
                        want[offset..offset + es].copy_from_slice(&linear[(y * level.width + x) * es..][..es]);
                    }
                }
                assert_eq!(tiled, want, "mode {mode} e {e} {cfg:?} xor {xor:#x}");
                assert_eq!(chain.detile_level(&tiled, 0, 0), linear, "mode {mode} e {e} {cfg:?} xor {xor:#x}");
            }
        }
    }
}

#[test]
fn level_has_nonzero_matches_detile_across_mips_tails_and_padding() {
    let cfg = configs()[0];
    // Swizzled power-of-two mip chain with standalone levels and a shared mip tail.
    for (mode, e) in [(9u32, 4u32), (10, 2), (0, 2)] {
        let es = 1usize << e;
        let layout = Layout::new(mode, e, cfg).unwrap();
        let chain = Chain::new(layout, 256, 256, 1, 9);
        let mut tiled = vec![0u8; chain.slice_bytes];

        // All-zero texture: every level reports false.
        for i in 0..chain.levels.len() {
            assert!(!chain.level_has_nonzero(&tiled, i, 0));
            assert!(all_zero_bytes(&chain.detile_level(&tiled, i, 0)));
        }

        // Populate only mip 0 (full-block standalone level) and one mip-tail level.
        let tail = chain.first_tail();
        let mut active = vec![0usize];
        if tail < chain.levels.len() {
            active.push(tail);
        }
        for &lvl in &active {
            let l = chain.levels[lvl];
            let mut lin = vec![0u8; l.width * l.height * es];
            lin[(l.width * l.height - 1) * es] = 0x5A;
            chain.tile_level(&mut tiled, lvl, 0, &lin);
        }
        for i in 0..chain.levels.len() {
            let want = !all_zero_bytes(&chain.detile_level(&tiled, i, 0));
            assert_eq!(chain.level_has_nonzero(&tiled, i, 0), want, "mode {mode} e {e} level {i}");
            assert_eq!(want, active.contains(&i), "mode {mode} e {e} level {i}");
        }
    }

    // Odd-sized texture: non-zero bytes strictly in padding must NOT trigger a false positive.
    for (mode, e) in [(9u32, 2u32), (0, 2)] {
        let es = 1usize << e;
        let layout = Layout::new(mode, e, cfg).unwrap();
        let chain = Chain::new(layout, 77, 45, 1, 1);
        let l = chain.levels[0];
        let mut tiled = vec![0xFFu8; chain.slice_bytes];
        let zeros = vec![0u8; l.width * l.height * es];
        chain.tile_level(&mut tiled, 0, 0, &zeros);
        assert!(all_zero_bytes(&chain.detile_level(&tiled, 0, 0)));
        assert!(!chain.level_has_nonzero(&tiled, 0, 0), "padding-only bytes must report false (mode {mode})");

        let mut one = zeros;
        one[(l.width * l.height - 1) * es] = 0x7F;
        chain.tile_level(&mut tiled, 0, 0, &one);
        assert!(chain.level_has_nonzero(&tiled, 0, 0), "active texel must report true (mode {mode})");
    }
}

#[test]
fn volume_has_nonzero_matches_detile_volume() {
    let cfg = configs()[0];
    for (mode, e) in [(9u32, 2u32), (10, 2)] {
        let es = 1usize << e;
        let layout = Layout::new(mode, e, cfg).unwrap();
        let chain = Chain::new_3d(layout, 32, 32, 16, 1, 4);
        let layers = 16usize.div_ceil(layout.block_d);
        let mut tiled = vec![0u8; layers * chain.slice_bytes];

        for i in 0..chain.levels.len() {
            assert!(!chain.volume_has_nonzero(&tiled, i));
        }
        let l1 = chain.levels[1];
        let mut lin = vec![0u8; l1.width * l1.height * l1.depth * es];
        lin[(l1.width * l1.height * (l1.depth - 1)) * es] = 0xC3;
        chain.tile_volume(&mut tiled, 1, &lin);

        for i in 0..chain.levels.len() {
            let want = !all_zero_bytes(&chain.detile_volume(&tiled, i));
            assert_eq!(chain.volume_has_nonzero(&tiled, i), want, "3D mode {mode} level {i}");
            assert_eq!(want, i == 1);
        }
    }
}

/// Xbox One AMD GCN `1D_THIN`: 8×8 Morton Z-order micro-tiles, 256-byte slice-aligned pitch,
/// ascending mip offsets, and non-panicking `level_bytes` / `parts_with_scratch`.
#[test]
fn gcn_1d_thin_pitch_alignment_and_mip_chain_roundtrip() {
    let cfg = PipeConfig { pipes_log2: 0, pkrs_log2: 0 };
    // Pitch alignment must pad `tiles_x * tiles_y * block_bytes` to a multiple of 256 B.
    let cases = [
        // (elem_log2, w, h, expected_pitch)
        (0u32, 488u32, 120u32, 512usize), // 8bpp, ty=15 (odd) -> pitch align 32
        (0, 496, 120, 512),
        (0, 504, 140, 512),               // 8bpp, ty=18 (2 mod 4) -> pitch align 16
        (0, 496, 140, 496),
        (0, 488, 128, 488),               // 8bpp, ty=16 (0 mod 4) -> pitch align 8
        (1, 488, 120, 496),               // 16bpp, ty=15 (odd) -> pitch align 16
        (1, 488, 140, 488),               // 16bpp, ty=18 (even) -> pitch align 8
        (2, 500, 140, 504),               // 32bpp -> pitch align 8
    ];
    for (e, w, h, want_pitch) in cases {
        let lay = Layout::new(MODE_GCN_1D_THIN, e, cfg).unwrap();
        assert_eq!((lay.block_w, lay.block_h, lay.block_bytes), (8, 8, 64 << e));
        let chain = Chain::new(lay, w, h, 1, 1);
        assert_eq!(chain.levels[0].pitch, want_pitch, "e={e} {w}x{h}");
        assert_eq!(chain.slice_bytes % 256, 0, "e={e} {w}x{h} slice_bytes must be 256 B aligned");
    }

    // Multi-mip roundtrip + `level_bytes` + `parts_with_scratch` must not overlap or panic.
    let lay = Layout::new(MODE_GCN_1D_THIN, 0, cfg).unwrap();
    let chain = Chain::new(lay, 128, 128, 1, 8);
    let mut slice = vec![0u8; chain.slice_bytes];
    let mut expected = Vec::new();
    for (i, l) in chain.levels.iter().enumerate() {
        let r = chain.level_bytes(i);
        assert!(r.start < r.end && r.end <= chain.slice_bytes, "level {i} range {r:?}");
        let lin: Vec<u8> = (0..l.width * l.height).map(|k| ((k * 31 + i * 13) % 251) as u8 | 1).collect();
        chain.tile_level(&mut slice, i, 0, &lin);
        expected.push(lin);
    }
    for (i, lin) in expected.iter().enumerate() {
        assert_eq!(&chain.detile_level(&slice, i, 0), lin, "GCN 1D_THIN mip {i} mismatch");
    }
    let mut spans = Vec::new();
    let mut rects = Vec::new();
    chain.parts_with_scratch(&[(0, chain.slice_bytes)], &mut spans, &mut rects);
    assert_eq!(rects.len(), 8);
}

#[test]
fn upload_run_matches_table_scan_for_aligned_swizzles() {
    for cfg in configs() {
        for e in 0..=4 {
            let thin = MODES.into_iter().chain([0, MODE_GCN_1D_THIN]).map(|m| Layout::new(m, e, cfg));
            let volume = [0, 5, 9, 17, 21, 24, 25, 26, 27].map(|m| Layout::new_3d(m, e, cfg));
            for mut t in thin.chain(volume).map(Option::unwrap) {
                for high in [0, t.block_bytes / 2] {
                    for low in (0..16).step_by(1 << e) {
                        t.base_xor = high | low;
                        let run = t.upload_run();
                        assert!(run.is_power_of_two() && run << e <= 16);
                        assert_eq!(run, t.run(), "mode {} e{e} depth {} {cfg:?} xor {:#x}", t.mode, t.block_d, t.base_xor);
                    }
                }
            }
        }
    }
}

#[test]
fn split_upload_blocks_preserve_clipped_rows_and_guards() {
    let cfg = PipeConfig { pipes_log2: 3, pkrs_log2: 2 };
    for mut t in [
        Layout::new(0, 0, cfg).unwrap(),
        Layout::new(MODE_GCN_1D_THIN, 1, cfg).unwrap(),
        Layout::new(5, 2, cfg).unwrap(),
        Layout::new(25, 0, cfg).unwrap(),
        Layout::new(26, 3, cfg).unwrap(),
        Layout::new(27, 4, cfg).unwrap(),
        Layout::new_3d(21, 2, cfg).unwrap(),
        Layout::new_3d(26, 1, cfg).unwrap(),
    ] {
        let es = 1usize << t.elem_log2;
        let (w, h) = (4 * t.block_w - 1, 2 * t.block_h + 3);
        for xor in [0, es, t.block_bytes / 2] {
            t.base_xor = xor;
            let c = Chain::new_3d(t, w as u32, h as u32, t.block_d as u32, 1, 5);
            let mem: Vec<u8> = (0..c.slice_bytes).map(|k| (k * 131 % 251) as u8).collect();
            for (i, l) in c.levels.iter().enumerate() {
                let slice = if t.block_d == 1 { 3 } else { l.depth - 1 };
                let r = if i == 0 {
                    Rect { x0: t.block_w + 1, y0: 1, x1: w - 1, y1: h - 1 }
                } else {
                    Rect { x0: 0, y0: 0, x1: l.width, y1: l.height }
                };
                let pitch = ((r.x1 - r.x0) * es).next_multiple_of(16) + 16;
                let mut out = vec![0xff; pitch * (r.y1 - r.y0) + 64];
                let mut want = out.clone();
                let start = 17 + (out.as_ptr() as usize & 1); // every row starts on an odd address
                let (rows, cols) = c.blocks_of(i, r);
                let mid = cols.start + 1;
                for by in rows {
                    for bx in [mid..cols.end, cols.start..mid] {
                        if bx.is_empty() {
                            continue;
                        }
                        let from = c.block_at(i, bx.start, by);
                        let bytes = from..from + bx.len() * t.block_bytes;
                        // Only the elements in this call's source interval may change.
                        for y in r.y0..r.y1 {
                            for x in r.x0..r.x1 {
                                let at = c.element_at(l, x, y, slice);
                                if bytes.contains(&at) {
                                    let dst = start + (y - r.y0) * pitch + (x - r.x0) * es;
                                    want[dst..dst + es].copy_from_slice(&mem[at..at + es]);
                                }
                            }
                        }
                        // SAFETY: complete source blocks and space for every pitched row plus guards.
                        unsafe { c.detile_blocks(&mem[bytes], i, slice, by, bx, r, out.as_mut_ptr().add(start), pitch) };
                        assert!(out == want, "mode {} xor {xor:#x} mip {i} slice {slice} row {by} block offset {from}", t.mode);
                    }
                }
            }
        }
    }
}

#[test]
fn pitched_volume_upload_matches_each_element_and_leaves_padding_alone() {
    for mode in [0, 5, 9, 17, 21, 24, 25, 26, 27] {
        for e in 0..=4 {
            for cfg in [configs()[0], configs()[6], configs()[9]] {
                let mut t = Layout::new_3d(mode, e, cfg).unwrap();
                t.base_xor = if cfg.pipes_log2 == 0 { 0 } else { t.block_bytes / 2 | (1 << e) };
                let depth = t.block_d as u32 * 2 + 1;
                let c = Chain::new_3d(t, 35, 21, depth, 1, 6);
                let mem: Vec<u8> = (0..c.layers() * c.slice_bytes)
                    .map(|j| ((j * 73 ^ (j >> 9) ^ (j >> 15)) % 251) as u8).collect();
                for (i, l) in c.levels.iter().enumerate() {
                    let old = c.detile_volume(&mem, i);
                    let row = l.width << e;
                    let pitch = row.next_multiple_of(256) + 32;
                    let mut out = vec![0xFD; 19 + pitch * l.height * l.depth + 11];
                    let mut expected = out.clone();
                    for (n, src) in old.chunks_exact(row).enumerate() {
                        let j = 19 + n * pitch;
                        expected[j..j + row].copy_from_slice(src);
                    }
                    // SAFETY: disjoint storage for all rows, with canaries on both sides.
                    assert!(unsafe { c.try_upload_volume(&mem, i, out.as_mut_ptr().add(19), pitch) });
                    assert!(out == expected, "mode {mode} e{e} mip {i} {cfg:?}");
                }
            }
        }
    }
}

#[test]
fn pitched_volume_upload_rejects_short_last_block_before_writing() {
    let t = Layout::new_3d(21, 2, configs()[6]).unwrap();
    let mut c = Chain::new_3d(t, 97, 45, 17, 1, 5);
    let l = c.levels[0];
    let (rows, cols) = c.blocks_of(0, Rect { x0: 0, y0: 0, x1: l.width, y1: l.height });
    let end = (c.layers() - 1) * c.slice_bytes + c.block_at(0, cols.end - 1, rows.end - 1) + t.block_bytes;
    let mem = vec![0x54; end];
    let pitch = (l.width << 2) + 8;
    let mut out = vec![0xFF; pitch * l.height * l.depth];
    unsafe {
        assert!(!c.try_upload_volume(&mem[..end - 1], 0, out.as_mut_ptr(), pitch));
        assert!(!c.try_upload_volume(&mem, 0, out.as_mut_ptr(), (l.width << 2) - 1));
        c.layout.base_xor = 1;
        assert!(!c.try_upload_volume(&mem, 0, out.as_mut_ptr(), pitch));
    }
    assert!(out.iter().all(|&b| b == 0xFF));
}

#[test]
fn pitched_readback_matches_scalar_offsets_including_mip_tails_and_xor() {
    for slice in [None, Some(13)] {
        for mode in [0, 5, 9, 17, 21, 24, 25, 26, 27, MODE_GCN_1D_THIN] {
            for e in 0..=4 {
                for cfg in [configs()[0], configs()[9]] {
                    let layout = if slice.is_some() { Layout::new(mode, e, cfg) } else { Layout::new_3d(mode, e, cfg) };
                    let Some(mut t) = layout else { continue };
                    if cfg.pipes_log2 != 0 {
                        t.base_xor = (t.block_bytes / 2) | (1 << e);
                    }
                    let depth = if slice.is_none() { t.block_d as u32 * 2 + 1 } else { 1 };
                    let side = if slice.is_some() && e >= 3 { 4 } else { 1 };
                    let c = Chain::new_3d(t, 73, 55, depth, side, 5);
                    let elem = 1usize << e;
                    for (i, l) in c.levels.iter().enumerate() {
                        let row = l.width * elem;
                        for pitch in [row, row.next_multiple_of(256) + 256] {
                            let len = (l.depth * l.height - 1) * pitch + row;
                            let src: Vec<_> = (0..len).map(|j| ((j * 17 ^ (j >> 7) ^ (j >> 13)) % 251) as u8).collect();
                            let mut dst = vec![0xFD; c.slice_bytes * c.layers() + 41];
                            let mut want = dst.clone();
                            for z in 0..l.depth {
                                for y in 0..l.height {
                                    for x in 0..l.width {
                                        let off = match slice {
                                            Some(s) => c.element_at(l, x, y, s),
                                            None => c.element_at_z(l, x, y, z),
                                        };
                                        let from = (z * l.height + y) * pitch + x * elem;
                                        want[17 + off..17 + off + elem].copy_from_slice(&src[from..from + elem]);
                                    }
                                }
                            }
                            let out = &mut dst[17..17 + c.layers() * c.slice_bytes];
                            assert!(c.try_tile_readback(out, i, slice, &src, pitch), "mode {mode} e{e} mip {i} {slice:?}");
                            assert!(dst == want, "mode {mode} e{e} mip {i} {slice:?} pitch {pitch} {cfg:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn pitched_readback_rejects_bad_spans_without_writes() {
    let t = Layout::new_3d(21, 2, configs()[6]).unwrap();
    let mut c = Chain::new_3d(t, 97, 45, 17, 1, 5);
    let pitch = 512;
    let len = (45 * 17 - 1) * pitch + 97 * 4;
    let size = c.layers() * c.slice_bytes;
    let src = vec![0x54; len];
    let mut dst = vec![0xFF; size];
    assert!(!c.try_tile_readback(&mut dst, 0, None, &src[..len - 1], pitch));
    assert!(!c.try_tile_readback(&mut dst[..size - 1], 0, None, &src, pitch));
    assert!(!c.try_tile_readback(&mut dst, 0, None, &src, 97 * 4 - 1));
    assert!(!c.try_tile_readback(&mut dst, 0, None, &src, usize::MAX));
    assert!(!c.try_tile_readback(&mut dst, 5, None, &src, pitch));
    assert!(!c.try_tile_readback(&mut dst, 0, Some(1), &src, pitch));
    c.layout.base_xor = 1;
    assert!(!c.try_tile_readback(&mut dst, 0, None, &src, pitch));
    assert!(dst.iter().all(|&b| b == 0xFF));
}
