#![cfg(feature = "t-recomp")]
use super::*;

#[test]
#[ignore]
fn repeated_pso_shader_compile() {
    use crate::gpu::xbox::tests::{fssm, sample, CODE};
    let mut code = Vec::new();
    for _ in 0..256 {
        code.extend_from_slice(&CODE[..8]);
    }
    code.extend_from_slice(&CODE[8..]);
    let mut f = fssm(&code, &[(6, 0)]);
    for offset in [0x13C, 0x140, 0x144] {
        f[offset..offset + 4].copy_from_slice(&1u32.to_le_bytes());
    }
    let blob = sample(5, &[f]);
    let first = console_to_dxil(&blob, Stage::Compute, 0).unwrap();
    let mut batches = Vec::new();
    for _ in 0..5 {
        let start = std::time::Instant::now();
        for _ in 0..100 {
            let next = console_to_dxil(&blob, Stage::Compute, 0).unwrap();
            assert_eq!(next.dxil, first.dxil);
            assert_eq!(next.samplers, first.samplers);
        }
        batches.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    println!("100 repeated PSO shader requests, warm DXIL cache, ms: {batches:?}");
}
