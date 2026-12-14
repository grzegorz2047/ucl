//! GPU parity gate for 2D BC blocks. Keep it outside the renderer until a frame
//! measurement covers the extra staging, dispatch and copy synchronization.
use super::super::{is_xor, Layout, PipeConfig};
use crate::gpu::recomp::{dxc, runner};

const LIMIT: usize = 16 << 20;
const HEADER: usize = 16;
const GUARD: u32 = 0xa5a5_a5a5;

// The runner launches a single group. Read UCL's immutable coordinate tables,
// never a precomputed CPU address per output element.
const SHADER: &str = r#"
RWByteAddressBuffer data : register(u2);
[numthreads(64, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint4 shape = data.Load4(0);
    uint4 block = data.Load4(16);
    uint4 base = data.Load4(32);
    uint w = shape.x, h = shape.y, layers = shape.z, bytes = shape.w;
    for (uint i = lane; i < w*h*layers; i += 64) {
        uint x = i % w, y = (i / w) % h, layer = i / (w*h);
        uint b = (y / block.y) * block.z + x / block.x;
        uint lx = data.Load(64 + 4*(x % block.x));
        uint ly = data.Load(64 + 4*(block.x + y % block.y));
        uint src = base.x + layer*base.y + b*block.w + (lx ^ ly);
        uint dst = base.z + (layer*h + y)*base.w + x*bytes;
        data.Store2(dst, data.Load2(src));
        if (bytes == 16) data.Store2(dst+8, data.Load2(src+8));
    }
}
"#;

fn sizes(l: &Layout, w: usize, h: usize, layers: usize) -> Option<(usize, usize, usize)> {
    if is_xor(l.mode) || l.mode == 0 || l.base_xor != 0 || l.block_d != 1
        || !matches!(l.elem_log2, 3 | 4) || w == 0 || h == 0 || layers == 0 {
        return None;
    }
    let pitch = w.checked_mul(1 << l.elem_log2)?.checked_next_multiple_of(256)?;
    let stride = w.div_ceil(l.block_w).checked_mul(h.div_ceil(l.block_h))?.checked_mul(l.block_bytes)?;
    let header = (HEADER + l.block_w + l.block_h) * 4;
    let total = pitch.checked_mul(h)?.checked_add(stride)?.checked_mul(layers)?.checked_add(header + 16)?;
    (total <= LIMIT).then_some((pitch, stride, total))
}

fn layout(mode: u32, elem: u32) -> Layout {
    Layout::new(mode, elem, PipeConfig { pipes_log2: 2, pkrs_log2: 1 }).unwrap()
}

#[test]
fn bc_compute_rejects_xor_linear_non_bc_and_oversize() {
    for l in [layout(21, 3), layout(0, 3), layout(9, 2), Layout { base_xor: 256, ..layout(9, 4) }] {
        assert!(sizes(&l, 32, 32, 1).is_none());
    }
    let l = layout(9, 3);
    for (w, h, n) in [(0, 1, 1), (64, 0, 1), (64, 64, 0), (usize::MAX, 1, 1), (2048, 1024, 1)] {
        assert!(sizes(&l, w, h, n).is_none());
    }
}

#[test]
fn gpu_bc_compute_matches_cpu_on_partial_blocks_padded_rows_and_arrays() {
    if runner::device().is_err() { return runner::skip_test("no D3D12 device"); }
    let dxil = dxc::compile(SHADER, "main", "cs_6_6", &[]).expect("BC compute shader");
    for (mode, elem, w, h, layers) in [(5, 3, 37, 19, 2), (9, 4, 131, 71, 3), (10, 4, 1, 1, 1)] {
        let l = layout(mode, elem);
        let (pitch, stride, total) = sizes(&l, w, h, layers).unwrap();
        let src = (HEADER + l.block_w + l.block_h) * 4;
        let dst = src + stride * layers;
        let mut mem = vec![GUARD; total / 4];
        let header = [w, h, layers, 1 << elem, l.block_w, l.block_h, w.div_ceil(l.block_w),
            l.block_bytes, src, stride, dst, pitch];
        mem[..12].copy_from_slice(&header.map(|n| n as u32));
        mem[HEADER..HEADER + l.block_w].copy_from_slice(&l.ox[..l.block_w]);
        mem[HEADER + l.block_w..src / 4].copy_from_slice(&l.oy[..l.block_h]);
        let mut want = vec![GUARD; (total - dst) / 4];
        for slice in 0..layers {
            let tiled: Vec<u8> = (0..stride).map(|i| {
                let v = (i + slice * stride) as u32;
                (v.wrapping_mul(0x9e3779b9) >> 24) as u8
            }).collect();
            let linear = l.detile(&tiled, w, h);
            for (i, b) in tiled.chunks_exact(4).enumerate() {
                mem[(src + slice * stride) / 4 + i] = u32::from_le_bytes(b.try_into().unwrap());
            }
            for (y, row) in linear.chunks_exact(w << elem).enumerate() {
                for (i, b) in row.chunks_exact(4).enumerate() {
                    want[(slice * h + y) * (pitch / 4) + i] = u32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        let got = runner::run(&dxil, &runner::KernelState::default(), &mem).expect("BC dispatch");
        assert!(got.mem[..dst / 4] == mem[..dst / 4], "modified source");
        assert!(got.mem[dst / 4..] == want, "mode={mode} elem={elem} {w}x{h} layers={layers}");
    }
}
