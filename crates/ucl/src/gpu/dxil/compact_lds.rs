//! Optional compact TGSM for a single complete software wave64 on two hardware waves.
//! The architectural LDS allocation comes from COMPUTE_PGM_RSRC2.LDS_SIZE.
//! The opt-in also requires a whole-program address proof. Metadata alone is insufficient.
use super::{CsInterface, Entry, Lw, Partner, Stage};
use std::sync::OnceLock;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_X64_COMPACT_LDS").is_ok_and(|s| s.trim() == "1"))
        && super::enabled()
        && crate::gpu::recomp::emit::x64_partner_present_verified_wanted()
        && !crate::gpu::recomp::lower_dxil::enabled()
}

fn words(bytes: Option<u32>) -> Option<u32> {
    let n = bytes?;
    // Avoid unclear metadata and keep near-capacity layouts on the original code path.
    ((512..=16_384).contains(&n) && n % 512 == 0).then_some(n / 4)
}

pub(crate) fn candidate(cs: &CsInterface, wave64: bool, split: bool) -> bool {
    wave64
        && split
        && words(cs.lds_bytes).is_some()
        && cs.threads.into_iter().try_fold(1u32, u32::checked_mul) == Some(64)
        && (1..=3).contains(&cs.tid_components)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    guest: u32,
    counter: u32,
    total: u32,
}

fn layout(bytes: Option<u32>, slot: u32, waves: u32) -> Option<Layout> {
    if waves != 1 || !(1..=32).contains(&slot) {
        return None;
    }
    let guest = words(bytes)?;
    // Both halves and both parity slots stay live. The lane allocator has its own dword.
    let counter = guest.checked_add(slot.checked_mul(4)?)?;
    let total = counter.checked_add(1)?;
    (total < 8192).then_some(Layout {
        guest,
        counter,
        total,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn install(
    lw: &mut Lw,
    entry: &Entry,
    cfg: &super::Cfg,
    uses_lds: bool,
    storage_slot: u32,
    has_s_barrier: bool,
    mesh_spin: bool,
    uniform_barriers: bool,
    needs_dm_loop_any: bool,
) -> bool {
    let Entry::Compute(cs) = entry else {
        return false;
    };
    if !uses_lds
        || !candidate(cs, lw.wave64, lw.split)
        || lw.s.stage != Stage::Compute
        || lw.pure_lane_split
        || lw.partner != Partner::Present
        || lw.barrier_waves != Some(2)
        || (has_s_barrier && !uniform_barriers)
        || mesh_spin
        || needs_dm_loop_any
        || lw.lds.is_some()
        || lw.xs.is_some()
        || lw.xw.is_some()
        || lw.xc.is_some()
        || lw.safe_bar.is_some()
    {
        return false;
    }
    let Some(p) = layout(cs.lds_bytes, storage_slot, lw.waves) else {
        return false;
    };
    if !matches!(
        super::super::lanes::plan_present_double_buf(
            lw.s.stage,
            true,
            storage_slot,
            lw.waves,
            false,
            false,
            cs.lds_bytes,
        ),
        Ok(true)
    ) {
        // Leave single-buffer selection and any overflow error to the regular planner.
        return false;
    }

    let Some(certificate) = super::lds_proof::prove(cs, cfg) else {
        return false;
    };
    if certificate.accesses == 0 || certificate.last_byte >= p.guest * 4 {
        return false;
    }
    #[cfg(test)]
    if std::env::var_os("UCL_SAMPLE_COMPUTE_SOURCE").is_some() {
        eprintln!(
            "compute DS certified accesses={} last_byte={} guest_words={} total_words={}",
            certificate.accesses, certificate.last_byte, p.guest, p.total
        );
    }
    // Every guest DS load, store and RMW goes through lower_mem::lds_index.
    // Keep its architectural mask and unsigned clamp, tightening only the last guest dword.
    // setup_lanes_compute on this split path uses xw, never the nonsplit fixed word 8191.
    let i32 = lw.s.m.i32();
    let g = lw.s.groupshared("ucl_lds", i32, u64::from(p.total));
    lw.lds = Some(g);
    lw.lds_top = p.guest - 1;
    lw.xslot = storage_slot;
    lw.xs = Some((g, p.guest));
    lw.xw = Some((g, p.counter));
    lw.present_double_buf = true;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_lds_only_one_full_split_wave_with_reliable_metadata() {
        let cs = CsInterface {
            threads: [8, 8, 1],
            tid_components: 2,
            lds_bytes: Some(512),
            ..Default::default()
        };
        assert!(candidate(&cs, true, true));
        assert!(!candidate(&cs, true, false));
        assert!(!candidate(&cs, false, true));
        for dims in [
            [0, 1, 1],
            [32, 1, 1],
            [33, 1, 1],
            [63, 1, 1],
            [65, 1, 1],
            [64, 2, 1],
            [u32::MAX, 2, 8],
        ] {
            assert!(!candidate(
                &CsInterface {
                    threads: dims,
                    ..cs.clone()
                },
                true,
                true
            ));
        }
        for n in [
            None,
            Some(0),
            Some(4),
            Some(511),
            Some(513),
            Some(16896),
            Some(32768),
            Some(u32::MAX),
        ] {
            assert!(!candidate(
                &CsInterface {
                    lds_bytes: n,
                    ..cs.clone()
                },
                true,
                true
            ));
        }
        assert_eq!(
            layout(Some(512), 3, 1),
            Some(Layout {
                guest: 128,
                counter: 140,
                total: 141
            })
        );
        for (slot, waves) in [(0, 1), (33, 1), (1, 0), (1, 2), (u32::MAX, u32::MAX)] {
            assert_eq!(layout(Some(512), slot, waves), None);
        }
    }

    #[test]
    fn compact_lds_all_guest_dwords_disjoint_from_parity_slots_and_counter() {
        for blocks in 1..=32 {
            for slot in 1..=32 {
                let p = layout(Some(blocks * 512), slot, 1).unwrap();
                // Every possible masked byte address, including wrapped byte offsets from
                // paired DS, sub-dword, wide DS and atomic instructions, maps below scratch.
                for i in 0..8192u32 {
                    let mapped = i.min(p.guest - 1);
                    assert!(mapped < p.guest);
                    if i < p.guest {
                        let historical_top = 8192 - 4 * slot - 2;
                        assert_eq!(mapped, i.min(historical_top));
                    }
                }
                let mut next = p.guest;
                for half in 0..2 {
                    for parity in 0..2 {
                        for i in 0..slot {
                            assert_eq!(p.guest + (half * 2 + parity) * slot + i, next);
                            next += 1;
                        }
                    }
                }
                assert_eq!(next, p.counter);
                assert_eq!(p.counter + 1, p.total);
                assert!(p.total < 8192);
            }
        }
    }

    #[cfg(feature = "t-dxil")]
    #[test]
    #[ignore = "requires UCL_X64_COMPACT_LDS=1, direct DXIL, D3D12 wave32, DXC"]
    fn compact_lds_preserves_last_guest_word_and_double_exchange_on_device() {
        use crate::gpu::dxil::{kernel, validate};
        use crate::gpu::rdna2::encode;
        use crate::gpu::recomp::{runner, KERNEL_SGPRS};
        assert!(super::enabled(), "run the test under the explicit opt-in");
        assert_eq!(runner::wave32_supported(), Ok(true));
        let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
        let ins_lit =
            |n: &str, e: &str, f: &[(&str, u64)], lit: u32| encode(n, e, f, Some(lit)).unwrap();
        let code = [
            ins_lit(
                "V_ADD_NC_U32",
                "ENC_VOP2",
                &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)],
                64,
            ),
            ins(
                "V_LSHLREV_B32",
                "ENC_VOP2",
                &[("VDST", 2), ("SRC0", 130), ("VSRC1", 1)],
            ),
            ins_lit(
                "V_OR_B32",
                "ENC_VOP2",
                &[("VDST", 3), ("SRC0", 255), ("VSRC1", 1)],
                0xA500_0000,
            ),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 2), ("DATA0", 3)]),
            // 1st cross-half `DS_BPERMUTE_B32`: lane `l ^ 33` (inline const 161 = 33).
            ins(
                "V_XOR_B32",
                "ENC_VOP2",
                &[("VDST", 4), ("SRC0", 161), ("VSRC1", 0)],
            ),
            ins(
                "V_LSHLREV_B32",
                "ENC_VOP2",
                &[("VDST", 4), ("SRC0", 130), ("VSRC1", 4)],
            ),
            ins(
                "DS_BPERMUTE_B32",
                "ENC_DS",
                &[("VDST", 5), ("ADDR", 4), ("DATA0", 3)],
            ),
            // 2nd back-to-back cross-half `DS_BPERMUTE_B32`: lane `l ^ 37` (inline const 165 = 37).
            ins(
                "V_XOR_B32",
                "ENC_VOP2",
                &[("VDST", 6), ("SRC0", 165), ("VSRC1", 0)],
            ),
            ins(
                "V_LSHLREV_B32",
                "ENC_VOP2",
                &[("VDST", 6), ("SRC0", 130), ("VSRC1", 6)],
            ),
            ins(
                "DS_BPERMUTE_B32",
                "ENC_DS",
                &[("VDST", 7), ("ADDR", 6), ("DATA0", 5)],
            ),
            // Read back guest LDS dword `64 + tid` after both exchanges.
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 2)]),
            ins("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
            // Store LDS readback to `mem[tid]` and 2nd bpermute to `mem[64 + tid]`.
            ins(
                "V_LSHLREV_B32",
                "ENC_VOP2",
                &[("VDST", 10), ("SRC0", 130), ("VSRC1", 0)],
            ),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)]),
            ins(
                "GLOBAL_STORE_DWORD",
                "ENC_FLAT_GLBL",
                &[("ADDR", 10), ("DATA", 8), ("SADDR", 125)],
            ),
            ins_lit(
                "V_ADD_NC_U32",
                "ENC_VOP2",
                &[("VDST", 12), ("SRC0", 255), ("VSRC1", 10)],
                64 * 4,
            ),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 128)]),
            ins(
                "GLOBAL_STORE_DWORD",
                "ENC_FLAT_GLBL",
                &[("ADDR", 12), ("DATA", 7), ("SADDR", 125)],
            ),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]
        .concat();

        let build = |bytes| {
            let cs = CsInterface {
                threads: [64, 1, 1],
                tid_components: 1,
                lds_bytes: bytes,
                ..Default::default()
            };
            let opts = kernel::KernelOptions {
                wave64: true,
                split: true,
                mem_windows: 1,
                sampler_base: 0,
            };
            let k = kernel::translate_compute(&code, opts, &cs).unwrap();
            validate::validate(&k.dxil).unwrap();
            let dis = validate::disassemble(&k.dxil).unwrap();
            (k, dis)
        };
        // Same instructions and same valid addresses. The larger declaration takes
        // the untouched full TGSM path with the same double-buffer plan.
        let (large, baseline) = build(Some(16_896));
        let (small, active) = build(Some(512));
        let (_, unknown) = build(None);
        assert!(baseline
            .lines()
            .any(|s| s.starts_with("@ucl_lds =") && s.contains("[8192 x i32]")));
        assert!(unknown
            .lines()
            .any(|s| s.starts_with("@ucl_lds =") && s.contains("[8192 x i32]")));
        assert!(active
            .lines()
            .any(|s| s.starts_with("@ucl_lds =") && s.contains("[257 x i32]")));
        let syncs = |dis: &str| dis.matches("@dx.op.barrier(i32 80, i32 9)").count();
        assert_eq!(syncs(&baseline), 3);
        assert_eq!(syncs(&active), syncs(&baseline));
        let run =
            |dxil: &[u8]| runner::dispatch(dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[0; 128]).unwrap();
        let got = run(&small.dxil);
        assert_eq!(got, run(&large.dxil));
        for tid in 0..64usize {
            assert_eq!(got[tid], 0xA500_0000 | (64 + tid as u32));
            assert_eq!(got[64 + tid], 0xA500_0000 | (64 + (tid as u32 ^ 4)));
        }
    }
}
