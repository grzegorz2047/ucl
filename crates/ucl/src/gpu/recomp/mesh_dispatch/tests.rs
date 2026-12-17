#![cfg(feature = "t-recomp")]
use super::*;

#[test]
fn layout_is_external_aligned_and_bounded() {
    let stride = MIN_RECORD_BYTES.next_multiple_of(RECORD_ALIGNMENT);
    let layout = ScratchLayout::new(512, stride, 3).unwrap();
    assert_eq!(layout.total_bytes, 512 + stride * 3);
    assert_eq!(
        layout.state_offset(2, 1).unwrap(),
        512 + stride * 2 + STATE_WORDS * 4
    );
    assert!(layout.mailbox_offset(0, GROUP_THREADS).is_err());
    assert!(layout.result_offset(3, 0).is_err());
    assert!(ScratchLayout::new(1, stride, 1).is_err());
    assert!(ScratchLayout::new(0, MIN_RECORD_BYTES - 4, 1).is_err());
    assert!(ScratchLayout::new(0, u32::MAX - 255, 2).is_err());
}

#[test]
fn paired_halves_match_independent_native_wave64_references() {
    let input = std::array::from_fn(|lane| lane as u32 * 17 + 3);
    let fixed = model_fixed_wave32(&input);
    let native = model_native_wave64(&input);
    assert_eq!(fixed, native);
    assert_eq!([fixed.1[0].epoch, fixed.1[1].epoch], [2, 3]);
    assert_eq!([fixed.1[0].pc, fixed.1[1].pc], [0x10, 0x20]);
    assert_ne!(&fixed.0[..64], &fixed.0[64..]);
}

#[test]
fn validation_shader_has_only_unconditional_rendezvous() {
    let hlsl = validation_hlsl();
    assert_eq!(
        hlsl.matches("DeviceMemoryBarrierWithGroupSync();").count(),
        3
    );
    assert!(!hlsl.contains("groupshared") && !hlsl.contains("ucl_lds"));
    assert!(!hlsl.contains("if (epoch < wave + 2u) DeviceMemoryBarrier"));
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&hlsl, "main", "cs_6_6", &[])
            .unwrap_or_else(|error| panic!("{error}\n{hlsl}"));
    }
}

#[test]
fn native_wave64_translation_does_not_include_dispatcher_foundation() {
    let code =
        crate::gpu::rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None)
            .unwrap();
    let translated = super::super::translate(
        &code,
        &super::super::Options {
            mode: super::super::Mode::Mesh(super::super::MsInterface {
                threads: GROUP_THREADS,
                max_vertices: 1,
                max_primitives: 1,
                ..Default::default()
            }),
            wave64: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!translated.hlsl.contains("record_base"));
    assert!(!translated.hlsl.contains("DeviceMemoryBarrierWithGroupSync"));
}

#[test]
fn gpu_dispatch_matches_native_wave64_reference() {
    if let Err(reason) = super::super::runner::adapter() {
        println!("GPU unavailable – skipping ({reason})");
        super::super::runner::skip_test("no GPU");
        return;
    }
    if super::super::dxc::location().is_err() {
        super::super::runner::skip_test("no DXC");
        return;
    }
    let hlsl = validation_hlsl();
    let dxil = super::super::dxc::compile(&hlsl, "main", "cs_6_6", &[])
        .unwrap_or_else(|error| panic!("{error}\n{hlsl}"));
    let stride = MIN_RECORD_BYTES.next_multiple_of(RECORD_ALIGNMENT);
    let layout = ScratchLayout::new(0, stride, 1).unwrap();
    let memory = vec![0u32; layout.total_bytes as usize / 4];
    // The runner has a ten-second fence timeout, so divergent rendezvous
    // becomes a deterministic failure rather than an indefinite hang.
    let memory = super::super::runner::dispatch(&dxil, [1, 1, 1], &[0], &memory).unwrap();
    let input = std::array::from_fn(|lane| lane as u32 + 1);
    let (expected_values, expected_states) = model_native_wave64(&input);
    let actual_values: [u32; GROUP_THREADS as usize] = std::array::from_fn(|thread| {
        memory[layout.result_offset(0, thread as u32).unwrap() as usize / 4]
    });
    let actual_states: [LogicalWaveState; 2] = std::array::from_fn(|wave| {
        let word = layout.state_offset(0, wave as u32).unwrap() as usize / 4;
        LogicalWaveState {
            pc: memory[word],
            exec: [memory[word + 1], memory[word + 2]],
            vcc: [memory[word + 3], memory[word + 4]],
            scc: memory[word + 5],
            epoch: memory[word + 6],
            scalar: {
                let mut scalar = [0u32; SCALAR_REGISTERS as usize];
                scalar.copy_from_slice(
                    &memory[word + STATE_HEADER_WORDS as usize..word + STATE_WORDS as usize],
                );
                scalar
            },
        }
    });
    assert_eq!(actual_values, expected_values);
    assert_eq!(actual_states, expected_states);
}
