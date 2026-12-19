//! Test both paths with carried, invalid and descriptor-masked lanes. These
//! synthetic programs never ingest a title, an address or a guest descriptor.
#![cfg(all(feature = "t-recomp", feature = "t-dxil"))]
use super::{requested, supported, with_mode, BoundedFast, Stage};
use crate::gpu::dxil::{
    kernel::{self, KernelOptions},
    module::Value,
    validate,
};
use crate::gpu::rdna2::encode;
use crate::gpu::recomp::{emit, runner, CsInterface, HEAP_FLAT, HEAP_WINDOWS, KERNEL_SGPRS};

#[test]
fn single_window_exact_scope() {
    for raw in [None, Some("true"), Some(" 1"), Some("0"), Some("yes")] {
        assert!(!requested(raw));
    }
    assert!(requested(Some("1")));
    let v = Value::Inst(0);
    let wave = BoundedFast::WaveAllSame(v);
    assert!(supported(Stage::Compute, true, wave));
    assert!(!supported(Stage::Compute, true, BoundedFast::Uniform(v, v)));
    for stage in [
        Stage::Pixel,
        Stage::Vertex,
        Stage::Mesh,
        Stage::Geometry,
        Stage::Amplification,
    ] {
        assert!(!supported(stage, true, wave));
    }
    assert!(!supported(Stage::Compute, false, wave));
    // Both two-pass Mesh and Geometry also emit a Compute-stage container.
    // The guest entry kind must prevent applying this policy in those stages.
    use crate::gpu::dxil::{kernel::Entry, lower::Lw};
    let opts = KernelOptions {
        wave64: false,
        split: false,
        mem_windows: 2 | HEAP_WINDOWS,
        sampler_base: 0,
    };
    for entry in [
        Entry::Kernel,
        Entry::Mesh(Default::default()),
        Entry::Geometry(Default::default()),
        Entry::Compute(Default::default()),
    ] {
        let lw = Lw::new(&[], &Default::default(), opts, &entry);
        let allowed = matches!(entry, Entry::Compute(_));
        let (decision, count) = with_mode(true, || super::use_slow(&lw, wave));
        assert_eq!((decision, count), (allowed, allowed as usize));
    }
    let ((inside, n), outer) = with_mode(false, || {
        let result = with_mode(true, super::probe::intercept);
        assert_eq!(super::probe::intercept(), Some(false));
        result
    });
    assert_eq!((inside, n, outer), (Some(true), 1, 0));
    assert_eq!(super::probe::intercept(), None);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Move,
    Atomic,
    Format,
    Bounded,
    TrulyVarying,
}

fn program(op: Op) -> Vec<u8> {
    let mut body = Vec::new();
    let mut add = |n: &str, e: &str, f: &[(&str, u64)], lit: Option<u32>| {
        body.extend(encode(n, e, f, lit).unwrap())
    };
    if op == Op::TrulyVarying {
        // Full per-lane 64-bit GLOBAL. No uniform SGPR base to vote on.
        add("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256)], None);
        add("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 256)], None);
        add(
            "GLOBAL_LOAD_DWORD",
            "ENC_FLAT_GLBL",
            &[("VDST", 2), ("ADDR", 4), ("SADDR", 125)],
            None,
        );
        add(
            "GLOBAL_STORE_DWORD",
            "ENC_FLAT_GLBL",
            &[("ADDR", 4), ("DATA", 2), ("SADDR", 125)],
            None,
        );
    } else if op == Op::Bounded {
        // Stride-independent static upper bound. Keep BoundedFast::Uniform.
        add(
            "S_MOV_B32",
            "ENC_SOP1",
            &[("SDST", 2), ("SSRC0", 193)],
            None,
        );
        add(
            "V_AND_B32",
            "ENC_VOP2",
            &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)],
            Some(255),
        );
        add(
            "V_LSHLREV_B32",
            "ENC_VOP2",
            &[("VDST", 1), ("SRC0", 130), ("VSRC1", 1)],
            None,
        );
        add(
            "BUFFER_LOAD_DWORD",
            "ENC_MUBUF",
            &[
                ("VDATA", 2),
                ("VADDR", 1),
                ("SRSRC", 0),
                ("SOFFSET", 128),
                ("OFFEN", 1),
            ],
            None,
        );
        add(
            "BUFFER_STORE_DWORD",
            "ENC_MUBUF",
            &[
                ("VDATA", 2),
                ("VADDR", 1),
                ("SRSRC", 0),
                ("SOFFSET", 128),
                ("OFFEN", 1),
                ("OFFSET", 16),
            ],
            None,
        );
    } else {
        // v1 = tid | ((tid & 16) << 26). At stride=4, lanes 16..31 enter
        // the next 4 GiB window with low address 4*tid, unique in all lanes.
        add(
            "V_AND_B32",
            "ENC_VOP2",
            &[("VDST", 1), ("SRC0", 144), ("VSRC1", 0)],
            None,
        );
        add(
            "V_LSHLREV_B32",
            "ENC_VOP2",
            &[("VDST", 1), ("SRC0", 154), ("VSRC1", 1)],
            None,
        );
        add(
            "V_OR_B32",
            "ENC_VOP2",
            &[("VDST", 1), ("SRC0", 257), ("VSRC1", 0)],
            None,
        );
        add("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 135)], None);
        let target = [
            ("VDATA", 4),
            ("VADDR", 1),
            ("SRSRC", 0),
            ("SOFFSET", 128),
            ("IDXEN", 1),
        ];
        match op {
            Op::Move => add("BUFFER_LOAD_DWORD", "ENC_MUBUF", &target, None),
            Op::Atomic => {
                let mut fields = target.to_vec();
                fields.push(("GLC", 1));
                add("BUFFER_ATOMIC_ADD", "ENC_MUBUF", &fields, None);
            }
            Op::Format => add("BUFFER_STORE_FORMAT_X", "ENC_MUBUF", &target, None),
            _ => unreachable!(),
        }
        if op != Op::Format {
            add("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None);
            // Materialize the old value or zero for every lane, including OOB.
            add(
                "BUFFER_STORE_DWORD",
                "ENC_MUBUF",
                &[
                    ("VDATA", 4),
                    ("VADDR", 0),
                    ("SRSRC", 1),
                    ("SOFFSET", 128),
                    ("IDXEN", 1),
                ],
                None,
            );
        }
    }
    add("S_ENDPGM", "ENC_SOPP", &[], None);
    body
}

fn build(op: Op, windows: u32, on: bool) -> (Vec<u8>, usize) {
    let cs = CsInterface {
        threads: [32, 1, 1],
        user_sgprs: 8,
        tid_components: 1,
        ..Default::default()
    };
    let opts = KernelOptions {
        wave64: false,
        split: false,
        mem_windows: windows,
        sampler_base: 0,
    };
    let (result, count) = with_mode(on, || kernel::translate_compute(&program(op), opts, &cs));
    let kernel = result.unwrap();
    assert!(kernel.dispatch_chain.is_none());
    (kernel.dxil, count)
}

#[test]
fn single_window_scope_and_propagation() {
    let _uniform = emit::set_uniform_mem_handles_for_test(true);
    let _wave = emit::set_wave_uniform_handles_for_test(false);
    let windows = 2 | HEAP_WINDOWS | HEAP_FLAT;
    for (op, m) in [
        (Op::Bounded, windows),
        (Op::TrulyVarying, windows),
        (Op::Move, 2),
        (Op::Move, 1),
    ] {
        let (off, h) = build(op, m, false);
        let (on, h2) = build(op, m, true);
        assert_eq!((h, h2), (0, 0), "{op:?}");
        assert_eq!(off, on, "unexpected change for {op:?}");
    }
    for m in [2 | HEAP_WINDOWS, windows] {
        for op in [Op::Move, Op::Atomic, Op::Format] {
            let (off, h) = build(op, m, false);
            let (on, h2) = build(op, m, true);
            assert_eq!(h, 0);
            assert!(h2 > 0, "no checked path hit for {op:?} m={m}");
            assert_ne!(off, on, "toggle did not reach translator");
        }
    }
    let _uniform_off = emit::set_uniform_mem_handles_for_test(false);
    let (off, h) = build(Op::Move, windows, false);
    let (on, h2) = build(Op::Move, windows, true);
    assert_eq!((h, h2), (0, 0));
    assert_eq!(off, on);
}

#[test]
#[ignore = "requires D3D12 wave32 and DXIL validation"]
fn gpu_single_window_guarded_mixed_atomic() {
    assert_eq!(runner::wave32_supported(), Ok(true));
    let _uniform = emit::set_uniform_mem_handles_for_test(true);
    // A generic wave hoist must not replace the removed vote on this access.
    let _wave = emit::set_wave_uniform_handles_for_test(true);
    let mut pairs = 0;
    for windows in [2 | HEAP_WINDOWS, 2 | HEAP_WINDOWS | HEAP_FLAT] {
        for op in [Op::Move, Op::Atomic, Op::Format] {
            let (off, zero) = build(op, windows, false);
            let (on, hits) = build(op, windows, true);
            assert_eq!(zero, 0);
            assert!(hits > 0);
            for bytes in [&off, &on] {
                validate::validate(bytes).unwrap();
            }
            let a = validate::disassemble(&off).unwrap();
            let b = validate::disassemble(&on).unwrap();
            assert!(
                a.contains("call i1 @dx.op.waveAllTrue("),
                "{op:?} missing original vote"
            );
            assert!(!b.contains("call i1 @dx.op.waveAllTrue("));
            assert!(!b.contains("@dx.op.waveActiveAllEqual."));
            assert!(b
                .lines()
                .any(|l| l.contains("@dx.op.createHandleFromHeap(")
                    && l.contains("i1 false, i1 true)")));
            if op == Op::Atomic {
                assert_eq!(b.matches("call i32 @dx.op.atomicBinOp").count(), 1);
            }
            // The common test runner aliases valid views. Uniqueness of the
            // low offsets permits an independent all-word oracle. With hi=1,
            // carried lanes go out of range, distinguishing bad selection.
            for (hi, d2) in [
                (0, u32::MAX),
                (1, u32::MAX),
                (2, u32::MAX),
                (0, 7),
                (0, 0x40000017),
                (0, 0),
            ] {
                for fmt in if op == Op::Format {
                    &[5u32, 20][..]
                } else {
                    &[20u32][..]
                } {
                    let mut io = [0u32; KERNEL_SGPRS];
                    io[..8].copy_from_slice(&[
                        64,
                        (4 << 16) | hi,
                        d2,
                        4 | 5 << 3 | 6 << 6 | 7 << 9 | *fmt << 12,
                        256,
                        4 << 16,
                        32,
                        0,
                    ]);
                    let init: Vec<u32> = (0..128).map(|i| 0xa55ac300u32 + i).collect();
                    let mut want = init.clone();
                    for lane in 0..32usize {
                        let index = lane as u32 | (((lane as u32) & 16) << 26);
                        let address = (u64::from(hi) << 32) + 64 + u64::from(index) * 4;
                        let valid = index < d2 && (address >> 32) < 2;
                        let at = 16 + lane;
                        if valid {
                            if op == Op::Atomic {
                                want[at] += 7;
                            }
                            if op == Op::Format {
                                want[at] = if *fmt == 5 { (init[at] & !255) | 7 } else { 7 };
                            }
                        }
                        if op != Op::Format {
                            want[64 + lane] = if valid { init[at] } else { 0 };
                        }
                    }
                    let a = runner::dispatch(&off, [1; 3], &io, &init).unwrap();
                    let b = runner::dispatch(&on, [1; 3], &io, &init).unwrap();
                    assert_eq!(a, want, "OFF {op:?} {windows} {hi} {d2} {fmt}");
                    assert_eq!(b, a, "ON {op:?} {windows} {hi} {d2} {fmt}");
                    pairs += 1;
                }
            }
        }
    }
    assert_eq!(pairs, 48);
    eprintln!("single-window GPU pairs={pairs} dispatches=96 exact");
}
