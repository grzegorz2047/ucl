//! Address certificates for split-wave compute LDS allocation.
//! A fact is an exact u32 for each possible local (x,y) when that thread is active.
//! Unknown lanes, memory data, scalar inputs, loops and EXEC expansion never acquire
//! facts from metadata. Words are never remapped. No synchronization is elided.
use super::{Cfg, CsInterface, Lw};
use crate::gpu::dxil::lower::Dst;
use crate::gpu::rdna2::{self, Decoded, Variant};
use std::collections::{BTreeMap, BTreeSet};

type Lanes = [u32; 64];
type Facts = BTreeMap<u64, Lanes>;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Certificate {
    pub(super) accesses: usize,
    pub(super) last_byte: u32,
}

fn f(d: &Decoded, name: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, name)
}

// Any unknown class before the first use kills the original TID assumption.
// Multi-dword results, indirect VGPR destinations, GPR indexing and swaps are
// not inferred from a single destination. Masked writes count as clobbers.
fn may_clobber_tid(d: &Decoded, tid: u64) -> bool {
    let n = d.inst.name;
    if n.starts_with("S_") && !n.contains("GPR_IDX") {
        return false;
    }
    if n.starts_with("V_CMP_")
        || n.starts_with("V_CMPX_")
        || matches!(n, "V_NOP" | "V_READFIRSTLANE_B32" | "V_READLANE_B32")
    {
        return false;
    }
    if matches!(
        n,
        "IMAGE_STORE" | "BUFFER_STORE_FORMAT_XYZW" | "DS_WRITE_B32" | "DS_MIN_U32" | "DS_OR_B32"
    ) {
        return false;
    }
    if matches!(
        n,
        "IMAGE_SAMPLE_LZ" | "IMAGE_GATHER4_LZ" | "IMAGE_LOAD" | "IMAGE_ATOMIC_OR"
    ) {
        return !matches!(f(d,"VDATA"),Some(start) if start>tid && start<=247);
    }
    if !matches!(
        n,
        "V_ADD3_U32"
            | "V_ADD_F32"
            | "V_ADD_NC_U32"
            | "V_AND_B32"
            | "V_AND_OR_B32"
            | "V_BFE_U32"
            | "V_CNDMASK_B32"
            | "V_CVT_F16_F32"
            | "V_CVT_F32_I32"
            | "V_CVT_F32_U32"
            | "V_CVT_I32_F32"
            | "V_CVT_U32_F32"
            | "V_FMA_F32"
            | "V_FMA_LEGACY_F32"
            | "V_FMA_MIX_F32"
            | "V_FMAC_F32"
            | "V_LSHL_ADD_U32"
            | "V_LSHL_OR_B32"
            | "V_LSHLREV_B32"
            | "V_LSHRREV_B32"
            | "V_MAX3_F32"
            | "V_MAX3_U32"
            | "V_MAX_F32"
            | "V_MAX_U32"
            | "V_MED3_F32"
            | "V_MIN3_F32"
            | "V_MIN3_U32"
            | "V_MIN_F32"
            | "V_MIN_U32"
            | "V_MOV_B32"
            | "V_MUL_LEGACY_F32"
            | "V_MUL_LO_U32"
            | "V_OR3_B32"
            | "V_OR_B32"
            | "V_PERMLANEX16_B32"
            | "V_RCP_F32"
            | "V_RSQ_F32"
            | "V_SUB_F32"
            | "V_SUB_NC_U32"
            | "V_SUBREV_F32"
            | "V_SUBREV_NC_U32"
            | "V_XOR_B32"
            | "DS_READ_B32"
            | "DS_SWIZZLE_B32"
            | "DS_BPERMUTE_B32"
    ) {
        return true;
    }
    f(d, "VDST").is_none_or(|dst| dst == tid) || rdna2::vgpr_uses(d).1.contains(&tid)
}

fn source(d: &Decoded, known: &Facts) -> Option<Lanes> {
    Some(match f(d, "SRC0")? {
        n @ 128..=192 => [n as u32 - 128; 64],
        n @ 193..=208 => [(-(n as i32 - 192)) as u32; 64],
        255 => [d.literal?; 64],
        n @ 256..=511 => *known.get(&(n - 256))?,
        _ => return None,
    })
}

fn result(d: &Decoded, known: &Facts) -> Option<Lanes> {
    if d.variant != Variant::Plain {
        return None;
    }
    let x = source(d, known)?;
    if d.enc.name == "ENC_VOP1" && d.inst.name == "V_MOV_B32" {
        return Some(x);
    }
    if d.enc.name != "ENC_VOP2" {
        return None;
    }
    let y = known.get(&f(d, "VSRC1")?)?;
    let mut out = [0; 64];
    for i in 0..64 {
        out[i] = match d.inst.name {
            "V_ADD_NC_U32" => x[i].checked_add(y[i])?,
            "V_LSHLREV_B32" if x[i] < 32 && y[i] <= u32::MAX >> x[i] => y[i] << x[i],
            "V_LSHRREV_B32" if x[i] < 32 => y[i] >> x[i],
            "V_AND_B32" => x[i] & y[i],
            "V_OR_B32" => x[i] | y[i],
            "V_XOR_B32" => x[i] ^ y[i],
            _ => return None,
        };
    }
    Some(out)
}

fn end_byte(a: &Lanes, offset: u32, limit: u32) -> Option<u32> {
    let mut last = 0;
    for &base in a {
        let start = base.checked_add(offset)?;
        let end = start.checked_add(3)?;
        if start & 3 != 0 || end >= limit || end >= 32768 {
            return None;
        }
        last = last.max(end);
    }
    Some(last)
}

pub(super) fn prove(cs: &CsInterface, cfg: &Cfg) -> Option<Certificate> {
    let [x, y, z] = cs.threads;
    let limit = cs.lds_bytes?;
    if z != 1
        || x.checked_mul(y) != Some(64)
        || !(1..=3).contains(&cs.tid_components)
        || !(512..=16384).contains(&limit)
        || limit % 512 != 0
        || cfg.insts.is_empty()
        || cfg.insts.len() > 8192
    {
        return None;
    }
    let tid: [Lanes; 2] = [
        std::array::from_fn(|i| i as u32 % x),
        std::array::from_fn(|i| i as u32 / x),
    ];
    let mut stop = [u64::MAX; 2];
    let mut targets = BTreeSet::new();
    let mut edges = Vec::new();
    let mut next = 0u64;
    for d in &cfg.insts {
        if d.pc != next || d.far_target.is_some() || d.inst.flags & rdna2::F_INDIRECT != 0 {
            return None;
        }
        next = next.checked_add(d.len as u64)?;
        if d.inst.flags & rdna2::F_BRANCH != 0 {
            let at = rdna2::branch_target(d)?;
            targets.insert(at);
            edges.push((d.pc, at));
        }
        let n = d.inst.name;
        if n.contains("GPR_IDX")
            || n.contains("MOVREL")
            || n.contains("SWAPREL")
            || n.contains("WRITELANE")
        {
            return None;
        }
        if matches!(d.enc.name, "ENC_MUBUF" | "ENC_MTBUF") && f(d, "LDS") == Some(1) {
            return None;
        }
        if n.starts_with("IMAGE_") && (f(d, "TFE") == Some(1) || f(d, "LWE") == Some(1)) {
            return None;
        }
        for k in 0..2 {
            if stop[k] == u64::MAX && may_clobber_tid(d, k as u64) {
                stop[k] = d.pc;
            }
        }
    }
    // A branch back from the clobbered suffix may invalidate the entire seed.
    for &(from, to) in &edges {
        for cut in &mut stop {
            if from >= *cut && to < *cut {
                *cut = 0;
            }
        }
    }
    let mut active = Facts::new();
    let mut saved: Option<(u64, Facts)> = None;
    let mut cert = Certificate {
        accesses: 0,
        last_byte: 0,
    };
    for d in &cfg.insts {
        let n = d.inst.name;
        let plain = d.variant == Variant::Plain;
        if targets.contains(&d.pc) {
            active.clear();
            saved = None;
        }
        for k in 0..usize::min(2, cs.tid_components as usize) {
            if d.pc < stop[k] {
                active.insert(k as u64, tid[k]);
            }
        }
        let mut kill = |r: u64| {
            if let Some((_, facts)) = &mut saved {
                facts.remove(&r);
            }
        };
        if d.enc.name == "ENC_DS" {
            if !plain || f(d, "GDS")? != 0 {
                return None;
            }
            match n {
                "DS_SWIZZLE_B32" | "DS_BPERMUTE_B32" => {}
                "DS_WRITE_B32" | "DS_MIN_U32" | "DS_OR_B32" | "DS_READ_B32" => {
                    let addr = active.get(&f(d, "ADDR")?)?;
                    let offset = u32::try_from(f(d, "OFFSET0")? | f(d, "OFFSET1")? << 8).ok()?;
                    cert.last_byte = cert.last_byte.max(end_byte(addr, offset, limit)?);
                    cert.accesses += 1;
                }
                _ => return None,
            }
            if matches!(n, "DS_SWIZZLE_B32" | "DS_BPERMUTE_B32" | "DS_READ_B32") {
                let dst = f(d, "VDST")?;
                kill(dst);
                active.remove(&dst);
            }
            continue;
        }
        if n.starts_with("DS_") || super::real_lds_access(d) {
            return None;
        }
        if plain
            && matches!(
                n,
                "V_MOV_B32"
                    | "V_ADD_NC_U32"
                    | "V_LSHLREV_B32"
                    | "V_LSHRREV_B32"
                    | "V_AND_B32"
                    | "V_OR_B32"
                    | "V_XOR_B32"
                    | "V_CNDMASK_B32"
                    | "V_BFE_U32"
            )
        {
            let dst = f(d, "VDST")?;
            let value = result(d, &active);
            kill(dst);
            active.remove(&dst);
            if let Some(v) = value {
                active.insert(dst, v);
            }
            continue;
        }
        if plain && n == "S_AND_SAVEEXEC_B64" && d.enc.name == "ENC_SOP1" {
            let dst = f(d, "SDST")?;
            if dst > 102 || dst % 2 != 0 {
                return None;
            }
            saved = Some((dst, active.clone()));
            continue;
        }
        if plain && n == "S_MOV_B64" && d.enc.name == "ENC_SOP1" {
            let dst = f(d, "SDST")?;
            let restore = saved.take();
            if dst == 126 {
                let src = f(d, "SSRC0")?;
                active = restore
                    .filter(|(reg, _)| *reg == src)
                    .map(|(_, a)| a)
                    .unwrap_or_default();
            } else if dst >= 124 {
                active.clear();
            }
            continue;
        }
        // Never allow an unmodelled SGPR effect to preserve a saved EXEC.
        saved = None;
        if plain
            && (matches!(
                n,
                "S_WAITCNT"
                    | "S_CBRANCH_EXECZ"
                    | "V_CMPX_EQ_U32"
                    | "IMAGE_STORE"
                    | "V_READLANE_B32"
            ) || (n == "S_LOAD_DWORDX8" && f(d, "SDATA")? <= 116)
                || (n == "V_CMP_EQ_U32"
                    && Lw::ops(d)
                        .0
                        .iter()
                        .all(|o| matches!(Lw::dst_of(d, o), Dst::S(0..=123) | Dst::Null))))
        {
            if n == "V_READLANE_B32" {
                // readlane is scalar and could itself write EXEC.
                if f(d, "VDST")? > 123 {
                    active.clear();
                }
            }
            continue;
        }
        active.clear();
    }
    (cert.accesses > 0).then_some(cert)
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::*;
    use crate::gpu::rdna2::encode;

    fn op(name: &str, enc: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        encode(name, enc, fields, None).unwrap()
    }
    fn v2(n: &str, d: u64, a: u64, b: u64) -> Vec<u8> {
        op(n, "ENC_VOP2", &[("VDST", d), ("SRC0", a), ("VSRC1", b)])
    }
    fn mov(d: u64, a: u64) -> Vec<u8> {
        op("V_MOV_B32", "ENC_VOP1", &[("VDST", d), ("SRC0", a)])
    }
    fn read(addr: u64, off: u64) -> Vec<u8> {
        op(
            "DS_READ_B32",
            "ENC_DS",
            &[
                ("ADDR", addr),
                ("OFFSET0", off & 255),
                ("OFFSET1", off >> 8),
                ("VDST", 22),
            ],
        )
    }
    fn save() -> Vec<u8> {
        op(
            "S_AND_SAVEEXEC_B64",
            "ENC_SOP1",
            &[("SDST", 8), ("SSRC0", 8)],
        )
    }
    fn restore() -> Vec<u8> {
        op("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 8)])
    }
    fn cs() -> CsInterface {
        CsInterface {
            threads: [8, 8, 1],
            tid_components: 2,
            lds_bytes: Some(512),
            ..Default::default()
        }
    }
    fn run(ops: &[Vec<u8>]) -> Option<Certificate> {
        let mut code = ops.concat();
        code.extend(op("S_ENDPGM", "ENC_SOPP", &[]));
        prove(&cs(), &Cfg::build(&code).unwrap())
    }

    #[test]
    fn lds_proof_preserves_mixed_read_write_atomics() {
        let ops = [
            v2("V_LSHLREV_B32", 2, 129, 0),
            v2("V_LSHRREV_B32", 3, 129, 1),
            v2("V_AND_B32", 4, 196, 2),
            v2("V_ADD_NC_U32", 4, 259, 4),
            save(),
            v2("V_LSHLREV_B32", 5, 130, 4),
            op("DS_WRITE_B32", "ENC_DS", &[("ADDR", 5), ("DATA0", 6)]),
            restore(),
            v2("V_LSHLREV_B32", 4, 130, 4),
            op("DS_MIN_U32", "ENC_DS", &[("ADDR", 4), ("DATA0", 8)]),
            read(4, 0),
            mov(6, 128),
            op(
                "DS_WRITE_B32",
                "ENC_DS",
                &[("ADDR", 6), ("DATA0", 6), ("OFFSET0", 64)],
            ),
            op(
                "DS_OR_B32",
                "ENC_DS",
                &[("ADDR", 6), ("DATA0", 8), ("OFFSET0", 64)],
            ),
            read(6, 64),
        ];
        assert_eq!(
            run(&ops[..11]),
            Some(Certificate {
                accesses: 3,
                last_byte: 63
            })
        );
        assert_eq!(
            run(&ops),
            Some(Certificate {
                accesses: 6,
                last_byte: 67
            })
        );
    }

    #[test]
    fn lds_proof_requires_checked_whole_dwords() {
        assert_eq!(end_byte(&[508; 64], 0, 512), Some(511));
        assert_eq!(end_byte(&[509; 64], 0, 512), None);
        assert_eq!(end_byte(&[0; 64], 2, 512), None);
        assert_eq!(end_byte(&[u32::MAX - 3; 64], 4, 512), None);
        let mut late = [0u32; 64];
        late[63] = 512;
        assert_eq!(end_byte(&late, 0, 512), None);
        let sh = v2("V_LSHLREV_B32", 2, 130, 0);
        assert_eq!(run(&[sh.clone(), read(2, 480)]).unwrap().last_byte, 511);
        for off in [481, 484, 512, 32768, 65532] {
            assert_eq!(run(&[sh.clone(), read(2, off)]), None);
        }
        assert_eq!(
            run(&[mov(3, 193), v2("V_ADD_NC_U32", 3, 129, 3), read(3, 0)]),
            None
        );
        assert_eq!(
            run(&[mov(3, 193), v2("V_LSHLREV_B32", 3, 130, 3), read(3, 0)]),
            None
        );
    }

    #[test]
    fn lds_proof_rejects_stale_values_at_joins_and_restores() {
        assert_eq!(run(&[save(), mov(6, 128), restore(), read(6, 0)]), None);
        assert_eq!(
            run(&[mov(6, 128), save(), mov(6, 129), restore(), read(6, 0)]),
            None
        );
        assert_eq!(run(&[mov(6, 128), restore(), read(6, 0)]), None);
        assert_eq!(
            run(&[
                op("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)]),
                mov(6, 128),
                read(6, 0)
            ]),
            None
        );
        assert_eq!(
            run(&[
                v2("V_LSHLREV_B32", 2, 130, 0),
                read(2, 0),
                mov(0, 0),
                op("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 65531)])
            ]),
            None
        );
        assert_eq!(run(&[mov(6, 0), read(6, 0)]), None);
        assert_eq!(
            run(&[
                mov(6, 128),
                op("DS_READ_B32", "ENC_DS", &[("ADDR", 6), ("VDST", 6)]),
                read(6, 0)
            ]),
            None
        );
    }

    #[test]
    fn lds_proof_rejects_unsupported_forms() {
        assert_eq!(
            run(&[
                mov(6, 128),
                op("DS_READ_B64", "ENC_DS", &[("ADDR", 6), ("VDST", 2)])
            ]),
            None
        );
        assert_eq!(
            run(&[
                mov(6, 128),
                op(
                    "DS_READ_B32",
                    "ENC_DS",
                    &[("ADDR", 6), ("VDST", 2), ("GDS", 1)]
                )
            ]),
            None
        );
        let cfg = Cfg::build(
            &[
                v2("V_LSHLREV_B32", 3, 130, 1),
                read(3, 0),
                op("S_ENDPGM", "ENC_SOPP", &[]),
            ]
            .concat(),
        )
        .unwrap();
        assert_eq!(
            prove(
                &CsInterface {
                    tid_components: 1,
                    ..cs()
                },
                &cfg
            ),
            None
        );
        assert_eq!(
            prove(
                &CsInterface {
                    threads: [4, 8, 2],
                    ..cs()
                },
                &cfg
            ),
            None
        );
        assert_eq!(
            prove(
                &CsInterface {
                    lds_bytes: None,
                    ..cs()
                },
                &cfg
            ),
            None
        );
        assert_eq!(prove(&cs(), &cfg).unwrap().last_byte, 31);
    }
}
