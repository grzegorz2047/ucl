//! Whole-wave demand through scalar mask operations in a split compute shader.
//! A half-local pair has the right bits in its own dword. Aligned moves and bitwise
//! operations preserve that property, including at CFG joins. A scalar observer
//! needs both words, so it forces the contributing ballots to exchange.
use std::collections::BTreeMap;

use super::cfg::{Cfg, Term};
use crate::gpu::{rdna2::{self, Decoded, Variant}, recomp::x64_masks};

const EXEC: u128 = 3 << 126;
const SCC: u128 = 1 << 125; // NULL in the ISA operands, SCC in the lowering
const VCC: u128 = 3 << 106;

#[derive(Default)]
pub(super) struct Plan {
    pub demand: BTreeMap<u64, u128>,
    // A member queues its ballot word. The last member exchanges and writes all destinations.
    pub batch_end: BTreeMap<u64, bool>,
    pub words: u32,
}

#[derive(Clone, Copy)]
struct Uses {
    read: u128,
    written: u128,
    // Transfer inputs whose whole value is required only when these outputs are observed.
    if_live: u128,
    inputs: u128,
    save: u128,
}

impl Uses {
    fn before(self, live: u128) -> u128 {
        let mut before = self.read | (live & !self.written);
        if live & self.if_live != 0 { before |= self.inputs; }
        if live & self.save != 0 { before |= EXEC; }
        before
    }
}

fn uses_with(d: &Decoded, precise_lds_sopk: bool) -> Uses {
    let (mut read, regs) = x64_masks::uses(d);
    // A multiword SGPR destination can span NULL (125). write64 skips that
    // dword. Only a real SCC definition may kill demand for SCC here.
    let mut written = regs & !SCC;
    let name = d.inst.name;
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    // Relative operands, B32 EXEC updates and special control instructions do not
    // necessarily read/replace the registers described by the ordinary operand list.
    let opaque = || Uses { read: !0, written: 0, if_live: 0, inputs: 0, save: 0 };
    if name == "S_SETREG_IMM32_B32" {
        // Writes an immediate literal to a hardware register (e.g. MODE rounding/denorm);
        // does not read or write any SGPR, EXEC, VCC, or SCC.
        return Uses { read: 0, written: 0, if_live: 0, inputs: 0, save: 0 };
    }
    if name.contains("MOVREL") || name.contains("SETREG") || name.contains("WREXEC")
        || (name.contains("SAVEEXEC") && !matches!(name, "S_AND_SAVEEXEC_B64" | "S_OR_SAVEEXEC_B64"))
    {
        return opaque();
    }
    if name.starts_with("DS_") {
        if !precise_lds_sopk || field("GDS").unwrap_or(0) != 0 {
            return opaque();
        }
        return match name {
            "DS_BPERMUTE_B32" | "DS_PERMUTE_B32" => {
                // Cross-half lane lookup reads the whole 64-bit EXEC mask.
                Uses { read: EXEC, written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            "DS_WRITE_ADDTID_B32" | "DS_READ_ADDTID_B32" => {
                Uses { read: 1 << 124, written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            "DS_SWIZZLE_B32" | "DS_NOP" => {
                Uses { read: 0, written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            _ if name.starts_with("DS_READ")
                || name.starts_with("DS_WRITE")
                || name.starts_with("DS_ADD")
                || name.starts_with("DS_SUB")
                || name.starts_with("DS_RSUB")
                || name.starts_with("DS_INC")
                || name.starts_with("DS_DEC")
                || name.starts_with("DS_MIN")
                || name.starts_with("DS_MAX")
                || name.starts_with("DS_AND")
                || name.starts_with("DS_OR")
                || name.starts_with("DS_XOR")
                || name.starts_with("DS_CMPST")
                || name.starts_with("DS_MSKOR")
                || name.starts_with("DS_WRXCHG")
                || name.starts_with("DS_COND") =>
            {
                // Regular LDS ops read only each lane's own EXEC bit (`act()`) and VGPRs.
                Uses { read: 0, written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            _ => opaque(),
        };
    }
    if d.enc.name == "ENC_SOPK" {
        if !precise_lds_sopk {
            return opaque();
        }
        let sdst_mask = || {
            field("SDST")
                .filter(|&r| r <= 127 && r != 125)
                .map_or(0u128, |r| 1u128 << r)
        };
        const EVEN: u128 = u128::MAX / 3;
        return match name {
            "S_VERSION" => Uses { read: 0, written: 0, if_live: 0, inputs: 0, save: 0 },
            // SOPK waitcnt counts are `sdst + simm16`; read SDST unless it is `null` (125).
            "S_WAITCNT_VSCNT" | "S_WAITCNT_VMCNT" | "S_WAITCNT_EXPCNT" | "S_WAITCNT_LGKMCNT" => {
                Uses { read: sdst_mask(), written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            "S_MOVK_I32" => {
                let w = sdst_mask();
                let neighbors = ((w & EVEN) << 1) | ((w & !EVEN) >> 1);
                let r = neighbors & !w & !(SCC | (1 << 124));
                Uses { read: r, written: w, if_live: 0, inputs: 0, save: 0 }
            }
            "S_CMOVK_I32" => {
                Uses { read: SCC | sdst_mask(), written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            "S_ADDK_I32" => {
                Uses { read: sdst_mask(), written: SCC, if_live: 0, inputs: 0, save: 0 }
            }
            "S_MULK_I32" => {
                Uses { read: sdst_mask(), written: 0, if_live: 0, inputs: 0, save: 0 }
            }
            _ if name.starts_with("S_CMPK_") => {
                Uses { read: sdst_mask(), written: SCC, if_live: 0, inputs: 0, save: 0 }
            }
            _ => opaque(),
        };
    }
    // Keep the other word of a partially overwritten pair authoritative.
    const EVEN: u128 = u128::MAX / 3;
    let neighbors = ((written & EVEN) << 1) | ((written & !EVEN) >> 1);
    read |= neighbors & !written & !(SCC | (1 << 124));
    for o in d.ienc.operands {
        if o.ty == "OPR_SSRC_SPECIAL_SCC" {
            if o.input { read |= SCC; }
            // Only kill SCC for operations whose lowering unconditionally sets it.
            if o.output && (name.starts_with("S_CMP_") || matches!(name, "S_AND_SAVEEXEC_B64"
                | "S_OR_SAVEEXEC_B64"
                | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64" | "S_NAND_B64"
                | "S_NOR_B64" | "S_XNOR_B64" | "S_NOT_B64" | "S_AND_B32"
                | "S_XOR_B32" | "S_ADD_I32" | "S_SUB_I32" | "S_ADD_U32" | "S_ADDC_U32"
                | "S_LSHL_B32" | "S_LSHR_B32" | "S_ASHR_I32" | "S_LSHL_B64")) { written |= SCC; }
        }
        if o.input && o.field.and_then(field) == Some(253) { read |= SCC; }
    }
    match d.variant {
        Variant::Plain => {}
        Variant::Sdwa => {
            // SDWA is strictly per-lane (`act()`); `x64_masks::uses` already records any
            // scalar SGPR/VCC/EXEC source selected via `S0`/`S1`, so only `src_scc` (253)
            // needs an explicit SCC read here.
            if let Some(e) = crate::gpu::recomp::emit::ext_encoding(d) {
                let fv = |n: &str| rdna2::field_value(e, &d.words, n).unwrap_or(0);
                if (fv("S0") == 1 && fv("VSRC0") == 253)
                    || (e.field("VSRC1").is_some() && fv("S1") == 1 && fv("VSRC1") == 253)
                {
                    read |= SCC;
                }
            } else {
                read |= SCC | EXEC;
            }
        }
        Variant::Dpp8 | Variant::Dpp16 => {
            read |= EXEC;
        }
    }
    if name == "V_READFIRSTLANE_B32" { read |= EXEC; }
    if name.starts_with("S_CBRANCH_VCC") { read |= VCC; }
    if name.starts_with("S_CBRANCH_EXEC") { read |= EXEC; }
    if name.starts_with("S_CBRANCH_SCC") || name.starts_with("S_CMOV")
        || matches!(name, "S_CSELECT_B32" | "S_CSELECT_B64" | "S_ADDC_U32" | "S_SUBB_U32") { read |= SCC; }
    // A mask read in a shifted pair no longer lines up with a producer's native word.
    if matches!(name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32") {
        if let Some(r) = field("SRC2").filter(|&r| r < 127 && r % 2 != 0) { read |= 3 << r; }
    }

    let mut u = Uses { read, written, if_live: 0, inputs: 0, save: 0 };
    let save = matches!(name, "S_AND_SAVEEXEC_B64" | "S_OR_SAVEEXEC_B64");
    if save || matches!(name, "S_MOV_B64" | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64"
        | "S_NAND_B64" | "S_NOR_B64" | "S_XNOR_B64" | "S_NOT_B64" | "S_CSELECT_B64") {
        // Odd pairs change which half owns a bit. Pseudo-sources like EXECZ reduce both words.
        let aligned = |r: u64| (r <= 122 || r == 126) && r % 2 == 0;
        let safe_src = |r| aligned(r) || (128..=248).contains(&r) || r == 255;
        if field("SDST").is_some_and(aligned) && ["SSRC0", "SSRC1"].iter().filter_map(|&s| field(s)).all(safe_src) {
            u.read &= SCC; // CSELECT must see the same selector even for a lane-local result
            u.inputs = read & !SCC;
            u.if_live = written;
            if save {
                u.save = written & !(SCC | EXEC);
                u.if_live = SCC | EXEC;
                u.inputs |= EXEC;
            }
        }
    }
    u
}

fn cmp_dst(d: &Decoded, u: Uses) -> Option<u128> {
    if d.inst.name.starts_with("V_CMPX_") && d.variant == Variant::Plain && u.written == EXEC { return Some(EXEC); }
    let r = u.written.trailing_zeros();
    (d.inst.name.starts_with("V_CMP_") && d.variant == Variant::Plain &&
        r <= 122 && r % 2 == 0 && u.written == 3u128 << r).then_some(u.written)
}

#[cfg(test)]
pub(super) fn plan(cfg: &Cfg) -> Plan {
    plan_with(cfg, false, true)
}

pub(super) fn plan_with(cfg: &Cfg, precise_lds_sopk: bool, allow_batch: bool) -> Plan {
    let info: Vec<_> = cfg.insts.iter().map(|d| uses_with(d, precise_lds_sopk)).collect();
    let mut entry = vec![0; cfg.blocks.len()];
    let mut after = vec![0; cfg.insts.len()];
    loop {
        let mut changed = false;
        for &b in cfg.rpo.iter().rev() {
            let block = &cfg.blocks[b];
            let mut live = match block.term {
                Term::End => 0, // compute has no scalar-register return
                Term::Jump(t) => entry[t],
                Term::Cond(i, t, f) => info[i].before(entry[t] | entry[f]),
            };
            for &i in block.insts.iter().rev() {
                // Irreducible CFGs can contain several copies of one guest block.
                // The per-PC lowering must satisfy demand in every copy.
                after[i] |= live;
                live = info[i].before(live);
            }
            changed |= entry[b] != live;
            entry[b] = live;
        }
        if !changed { break; }
    }
    let mut p = Plan::default();
    for &b in &cfg.rpo {
        let mut group = Vec::with_capacity(3);
        let (mut read, mut written) = (0, 0);
        let finish = |p: &mut Plan, group: &mut Vec<u64>| {
            if group.len() > 1 {
                p.words = p.words.max(group.len() as u32);
                let last = group.last();
                for pc in group.iter() { p.batch_end.insert(*pc, Some(pc) == last); }
            }
            group.clear();
        };
        for &i in &cfg.blocks[b].insts {
            let d = &cfg.insts[i];
            let u = info[i];
            let dst = cmp_dst(d, u);
            if let Some(mask) = dst { p.demand.insert(d.pc, after[i] & mask); }
            if !allow_batch {
                continue;
            }
            let whole = dst.filter(|&mask| mask != EXEC && after[i] & mask != 0);
            if whole.is_none() || group.len() == 3 || written & (u.read | u.written) != 0 || read & u.written != 0 {
                finish(&mut p, &mut group);
                (read, written) = (0, 0);
            }
            if let Some(mask) = whole {
                group.push(d.pc);
                read |= u.read;
                written |= mask;
            }
        }
        finish(&mut p, &mut group);
    }
    p
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::*;
    fn ins(n: &str, enc: &str, operands: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(n, enc, operands, None).unwrap()
    }
    fn cmp(dst: u64, src: u64) -> Vec<u8> {
        ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", dst), ("SRC0", src), ("SRC1", 256)])
    }
    fn mov64(dst: u64, src: u64) -> Vec<u8> {
        ins("S_MOV_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }
    fn saveexec(dst: u64, src: u64) -> Vec<u8> {
        ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }
    fn program(body: &[Vec<u8>]) -> Cfg {
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        Cfg::build(&code).unwrap()
    }
    fn scalar(dst: u64, src: u64) -> Vec<u8> {
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }

    #[test]
    fn split_wave64_mask_demands_follow_saved_exec_and_scc() {
        // Save the exact old EXEC, use a local mask as EXEC and restore the saved pair.
        let masked = [cmp(2, 130), mov64(4, 2), saveexec(6, 4), mov64(126, 6)];
        assert!(plan(&program(&masked)).demand[&0] == 0);
        let observed = |op| {
            let mut body = masked.to_vec();
            body.insert(3, op);
            plan(&program(&body)).demand[&0] != 0
        };
        assert!(observed(scalar(8, 253))); // SCC from the new EXEC
        assert!(observed(scalar(8, 252))); // EXECZ before restoring the saved EXEC
        assert!(observed(ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)])));
        assert!(!observed(scalar(8, 6))); // the saved old EXEC is independent of the compare
        assert!(plan(&program(&[cmp(2, 130), scalar(2, 128)])).demand[&0] != 0);
        let across_null = [cmp(2, 130), saveexec(6, 2), mov64(124, 128), scalar(8, 253)];
        assert_ne!(plan(&program(&across_null)).demand[&0], 0);
    }

    #[test]
    fn split_wave64_compare_batch_requires_independent_operands_and_one_block() {
        let mut body = vec![cmp(2, 128), cmp(4, 132), cmp(6, 160), scalar(10, 2), scalar(10, 4), scalar(10, 7)];
        let p = plan(&program(&body));
        assert_eq!(p.batch_end.values().copied().collect::<Vec<_>>(), [false, false, true]);
        body[0] = cmp(2, 4); // the second compare overwrites the first compare's source
        assert_eq!(plan(&program(&body)).batch_end.len(), 2);
        body[0] = cmp(2, 128);
        body[1] = cmp(4, 2); // reads the first destination
        assert_eq!(plan(&program(&body)).batch_end.len(), 2);
        body.insert(2, ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]));
        assert!(plan(&program(&body)).batch_end.is_empty());
    }

    #[test]
    fn gpu_split_wave64_compare_batch_preserves_both_words() {
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let code = [
            cmp(2, 128), cmp(4, 132), cmp(6, 160), // masks of lanes 0, 4, 32
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 2), ("SSRC1", 4)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 7)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 10)]),
            cmp(2, 130), // lane 2 alone takes the following vector write
            mov64(4, 2), saveexec(6, 4),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 170)]),
            mov64(126, 6),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        for threads in [32, 64] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (lane, &v) in mem[..threads as usize].iter().enumerate() {
                let expected = if lane == 2 { 42 } else { 17 + u32::from(threads == 64) };
                assert_eq!(v, expected, "lane {lane} of {threads}");
            }
        }
    }

    #[test]
    fn precise_lds_sopk_eliminates_dead_vcmp_across_waitcnt_vscnt_and_ds_ops_while_keeping_hazards() {
        // Pure V_CMP -> V_CNDMASK followed by S_WAITCNT_VSCNT null, 0 and DS_WRITE_B32:
        // default plan marks SOPK/DS opaque (demand != 0); precise_lds_sopk sees demand == 0.
        let body = [
            cmp(106, 130),
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 128), ("VSRC1", 0)]),
            ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)]),
        ];
        let cfg = program(&body);
        assert_ne!(plan_with(&cfg, false, true).demand[&0], 0, "default keeps SOPK/DS opaque");
        let p = plan_with(&cfg, true, false);
        assert_eq!(p.demand[&0], 0, "precise mode sees dead VCC across S_WAITCNT_VSCNT null + DS_WRITE");
        assert_eq!(p.words, 0, "allow_batch=false keeps 0 extra exchange slot words");

        // S_WAITCNT_VSCNT with non-null SDST=s2 MUST treat s2 as read (demand != 0).
        let read_sdst = [
            cmp(2, 130),
            ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 2), ("SIMM16", 0)]),
        ];
        assert_ne!(
            plan_with(&program(&read_sdst), true, false).demand[&0],
            0,
            "non-null SDST on S_WAITCNT_VSCNT must stay whole-live"
        );

        // DS_BPERMUTE_B32 reads whole 64-bit EXEC, so a preceding V_CMPX/EXEC update stays whole-live.
        let bpermute = [
            cmp(2, 130),
            mov64(126, 2),
            ins("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 1), ("ADDR", 0), ("DATA0", 0)]),
        ];
        assert_ne!(
            plan_with(&program(&bpermute), true, false).demand[&0],
            0,
            "DS_BPERMUTE_B32 must keep EXEC whole-live"
        );
    }

    #[test]
    fn wave64_exchange_cannot_consume_a_pending_global_fence() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::{emit, CsInterface, dxc};
        if dxc::location().is_err() {
            return crate::gpu::recomp::runner::skip_test("no DXC");
        }
        let _gw = emit::set_x64_global_waitcnt_order_for_test(true);
        let wait = ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]);
        let code = [
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 3), ("SADDR", 125)]),
            ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 256), ("SRC1", 160)]),
            wait.clone(), wait,
            ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 5), ("ADDR", 8), ("SADDR", 125)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 4), ("DATA", 5), ("SADDR", 4)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        let cs = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };
        let o = kernel::KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let k = kernel::translate_compute(&code, o, &cs).unwrap();
        validate::validate(&k.dxil).unwrap();
        let dis = validate::disassemble(&k.dxil).unwrap();
        assert_eq!(dis.matches("call void @dx.op.barrier(i32 80, i32 2)").count(), 1);
    }

    #[test]
    fn wave64_group_barrier_publishes_workspace_across_waves() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::{self, CsInterface, emit, runner, KERNEL_SGPRS};
        if recomp::dxc::location().is_err() {
            return runner::skip_test("no DXC");
        }
        // Two guest waves write disjoint elements, then consume the other wave's data.
        let code = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 0), ("SADDR", 125)]),
            ins("S_BARRIER", "ENC_SOPP", &[]),
            ins("V_XOR_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 192), ("VSRC1", 0)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 4)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 128)]),
            ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 6), ("ADDR", 4), ("SADDR", 125)]),
            rdna2::encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 255), ("VSRC1", 2)], Some(512)).unwrap(),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 2), ("DATA", 6), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        let cs = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };
        let mut shaders = Vec::new();
        for (split, uniform) in [(true, true), (true, false), (false, false)] {
            let _pp = emit::set_x64_partner_present_verified_for_test(uniform);
            let _g = emit::set_x64_uniform_barrier_sync_for_test(uniform);
            let o = kernel::KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            validate::validate(&k.dxil).unwrap();
            let dis = validate::disassemble(&k.dxil).unwrap();
            if uniform {
                assert!(dis.contains("dx.op.barrier(i32 80, i32 13)"));
            } else {
                assert!(dis.contains("dx.op.barrier(i32 80, i32 12)"));
            }
            if split || runner::wave64_supported() == Ok(true) {
                shaders.push(k.dxil);
            }
        }
        let h = recomp::translate(&code, &recomp::Options {
            mode: recomp::Mode::Compute(cs), wave64: true, split_wave64: true, hw_wave: 32, ..Default::default()
        }).unwrap();
        assert!(h.complete(), "{:?}", h.unsupported_why);
        assert!(h.hlsl.contains("DeviceMemoryBarrier();") || h.hlsl.contains("AllMemoryBarrierWithGroupSync();"));
        shaders.push(recomp::dxc::compile(&h.hlsl, "main", "cs_6_6", &[]).unwrap());
        if runner::wave32_supported() != Ok(true) {
            return runner::skip_test("no wave32");
        }
        for (idx, dxil) in shaders.iter().enumerate() {
            let mem = runner::dispatch(dxil, [1; 3], &[0; KERNEL_SGPRS], &[u32::MAX; 256]).unwrap();
            for i in 0..128 {
                assert_eq!(mem[128 + i], (i ^ 64) as u32, "shader {idx} lane {i}");
            }
        }
    }

    #[test]
    fn gpu_x64_lds_mask_demand_passes_lds_waw_global_waitcnt_and_vcmp_chain() {
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{emit, runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }

        let run_both = |code: &[u8], threads: u32, init: &[u32], global_order_on: bool| -> (Vec<u32>, Vec<u32>, Vec<u8>, Vec<u8>) {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o_split = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k_off = {
                let _g = emit::set_x64_lds_mask_demand_for_test(false);
                let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
                kernel::translate_compute(code, o_split, &cs).unwrap()
            };
            let k_on = {
                let _g = emit::set_x64_lds_mask_demand_for_test(true);
                let _gw = emit::set_x64_global_waitcnt_order_for_test(global_order_on);
                kernel::translate_compute(code, o_split, &cs).unwrap()
            };
            super::super::validate::validate(&k_off.dxil).expect("off DXIL valid");
            super::super::validate::validate(&k_on.dxil).expect("on DXIL valid");
            let out_off = runner::dispatch(&k_off.dxil, [1; 3], &[0; KERNEL_SGPRS], init).unwrap();
            let out_on = runner::dispatch(&k_on.dxil, [1; 3], &[0; KERNEL_SGPRS], init).unwrap();
            (out_off, out_on, k_off.dxil, k_on.dxil)
        };

        // 1. Cross-half LDS WAW: in program order, inst 1 writes 111 to LDS[0] from lane 32 (half 1),
        // then inst 2 writes 222 to LDS[0] from lane 0 (half 0). Final value in LDS[0] MUST be 222
        // (and vice-versa in slot LDS[4]: half 0 writes 333 first, half 1 writes 444 second -> 444).
        let lds_waw = [
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]), // addr 0
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 132)]), // addr 4
            // First write: lane 32 -> LDS[0] = 111; lane 0 -> LDS[4] = 333
            cmp(2, 160), // lane == 32
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)]),
            // Use inline constants <= 64 to keep encoding simple: 11, 22, 33, 44.
        ];
        let _ = lds_waw;
        let lds_waw_code = [
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]), // v1 = 0 (LDS[0])
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 132)]), // v2 = 4 (LDS[4])
            // Step A: lane 32 writes 11 to LDS[0]
            cmp(2, 160), // v0 == 32
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 139)]), // 11
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 3)]),
            mov64(126, 4),
            // Step B: lane 0 writes 22 to LDS[0] (WAW over half 1!)
            cmp(2, 128), // v0 == 0
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 150)]), // 22
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 3)]),
            mov64(126, 4),
            // Step C: lane 0 writes 33 to LDS[4], then lane 32 writes 44 to LDS[4] (WAW over half 0!)
            cmp(2, 128),
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 161)]), // 33
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 2), ("DATA0", 3)]),
            mov64(126, 4),
            cmp(2, 160),
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 172)]), // 44
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 2), ("DATA0", 3)]),
            mov64(126, 4),
            // Read back LDS[0] and LDS[4], store to mem[0] and mem[1] from lane 0.
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 5), ("ADDR", 1)]),
            ins("DS_READ_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 2)]),
            cmp(2, 128),
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)]), // addr lo = 0
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]), // addr hi = 0
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 5), ("SADDR", 125)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 132)]), // addr lo = 4
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 6), ("SADDR", 125)]),
            mov64(126, 4),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        // Run with 128 threads (2 console waves -> Partner::Spin) so halves run asynchronously.
        let (ref1, on1, _, _) = run_both(&lds_waw_code, 128, &[0; 4], false);
        assert_eq!(&ref1[..2], &[22, 44]);
        assert_eq!(&on1[..2], &ref1[..2], "cross-half LDS WAW must match non-split");

        // 2. Cross-half global store -> S_WAITCNT_VSCNT null, 0 -> global load (NO s_barrier!):
        //    - Under UCL_X64_LDS_MASK_DEMAND=1 alone (`UCL_X64_GLOBAL_WAITCNT_ORDER` unset),
        //      defaults OFF and omits `UAV_FENCE_GLOBAL`.
        //    - Under explicit `UCL_X64_GLOBAL_WAITCNT_ORDER=0`, omits `UAV_FENCE_GLOBAL`.
        //    - Under explicit `UCL_X64_GLOBAL_WAITCNT_ORDER=1`, emits `UAV_FENCE_GLOBAL` + meet.
        let global_order_code = [
            // Half 1 (lane 32) stores 55 to mem[0]
            cmp(2, 160),
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 183)]), // 55
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 3), ("SADDR", 125)]),
            mov64(126, 4),
            ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]),
            // Half 0 (lane 0) loads mem[0] and stores it to mem[1]
            cmp(2, 128),
            saveexec(4, 2),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 128)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 5), ("ADDR", 8), ("SADDR", 125)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 132)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 5), ("SADDR", 125)]),
            mov64(126, 4),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        {
            let cs = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };
            let o_split = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            if std::env::var_os("UCL_X64_GLOBAL_WAITCNT_ORDER").is_none() {
                let k_lds_default = {
                    let _g = emit::set_x64_lds_mask_demand_for_test(true);
                    kernel::translate_compute(&global_order_code, o_split, &cs).unwrap()
                };
                super::super::validate::validate(&k_lds_default.dxil).expect("lds-default DXIL valid");
                if let Ok(dis) = super::super::validate::disassemble(&k_lds_default.dxil) {
                    assert!(
                        !dis.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                        "UCL_X64_LDS_MASK_DEMAND=1 default must NOT emit UAV_FENCE_GLOBAL:\n{dis}"
                    );
                }
            }
            let k_lds_only = {
                let _g = emit::set_x64_lds_mask_demand_for_test(true);
                let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
                kernel::translate_compute(&global_order_code, o_split, &cs).unwrap()
            };
            super::super::validate::validate(&k_lds_only.dxil).expect("lds-only DXIL valid");
            if let Ok(dis) = super::super::validate::disassemble(&k_lds_only.dxil) {
                assert!(
                    !dis.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                    "explicit UCL_X64_GLOBAL_WAITCNT_ORDER=0 must not emit UAV_FENCE_GLOBAL:\n{dis}"
                );
            }
        }
        let (_, on2, _, dxil_gw_on) = run_both(&global_order_code, 128, &[0; 4], true);
        assert_eq!(&on2[..2], &[55, 55], "cross-half global store->waitcnt->load must pass under UCL_X64_GLOBAL_WAITCNT_ORDER=1");
        if let Ok(dis_gw) = super::super::validate::disassemble(&dxil_gw_on) {
            assert!(
                dis_gw.contains("call void @dx.op.barrier(i32 80, i32 2)"),
                "UCL_X64_GLOBAL_WAITCNT_ORDER=1 must emit UAV_FENCE_GLOBAL on S_WAITCNT_VSCNT:\n{dis_gw}"
            );
        }

        // 3. Masked EXEC chain with LDS + S_WAITCNT_VSCNT: bit-exact AND fewer spin exchanges!
        // (`x64_masks::by_pc` keeps EXEC whole-live across `S_AND_SAVEEXEC_B64`; only
        // `mask_exchange::plan_with(..., precise_lds_sopk=true)` propagates half-local EXEC
        // through `DS_WRITE_B32` + `S_WAITCNT_VSCNT null, 0` and eliminates the spin exchanges.)
        let vcmp_chain_code = [
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]), // v1 = 0
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 135)]), // v2 = 7
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 129)]), // v5 = 1
            // 3 masked EXEC blocks around DS_WRITE_B32 and S_WAITCNT_VSCNT null, 0
            cmp(2, 128),
            saveexec(4, 2),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 130), ("VSRC1", 5)]),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 2)]),
            mov64(126, 4),
            ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]),
            cmp(2, 130),
            saveexec(4, 2),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 131), ("VSRC1", 5)]),
            ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 2)]),
            mov64(126, 4),
            ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]),
            cmp(2, 160),
            saveexec(4, 2),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 132), ("VSRC1", 5)]),
            mov64(126, 4),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 5), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        let (ref3, on3, dxil_off, dxil_on) = run_both(&vcmp_chain_code, 128, &vec![0; 128], false);
        assert_eq!(on3, ref3, "LDS + S_WAITCNT_VSCNT + masked EXEC chain must match non-split");
        assert_eq!(on3[0], 3);
        assert_eq!(on3[2], 4);
        assert_eq!(on3[32], 5);
        assert_eq!(on3[1], 1);
        if let (Ok(dis_off), Ok(dis_on)) = (
            super::super::validate::disassemble(&dxil_off),
            super::super::validate::disassemble(&dxil_on),
        ) {
            let off_bars = dis_off.matches("@dx.op.barrier(").count();
            let on_bars = dis_on.matches("@dx.op.barrier(").count();
            assert!(
                on_bars < off_bars,
                "precise mode under Partner::Present must eliminate dead V_CMP barrier exchanges (off={off_bars}, on={on_bars})"
            );
            let _pp_off = crate::gpu::recomp::emit::set_x64_partner_present_verified_for_test(false);
            let (_, _, dxil_off_s, dxil_on_s) = run_both(&vcmp_chain_code, 128, &vec![0; 128], false);
            let dis_off_s = super::super::validate::disassemble(&dxil_off_s).unwrap();
            let dis_on_s = super::super::validate::disassemble(&dxil_on_s).unwrap();
            let off_atomics = dis_off_s.matches("atomicrmw").count();
            let on_atomics = dis_on_s.matches("atomicrmw").count();
            assert!(
                on_atomics < off_atomics,
                "precise mode under Partner::Spin must eliminate dead V_CMP spin exchanges (off={off_atomics}, on={on_atomics})"
            );
        }
    }

    #[test]
    fn s_setreg_imm32_and_s_or_saveexec_model_exact_mask_dataflow() {
        // 1. `S_SETREG_IMM32_B32` does not touch EXEC/VCC/SGPR masks -> non-opaque;
        //    `S_SETREG_B32` reads an SGPR and remains opaque.
        let with_setreg_imm = [
            cmp(106, 130),
            ins("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 128), ("VSRC1", 0)]),
            rdna2::encode("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", 1)], Some(0)).unwrap(),
        ];
        assert_eq!(
            plan_with(&program(&with_setreg_imm), true, false).demand[&0],
            0,
            "S_SETREG_IMM32_B32 must not act as an opaque mask barrier"
        );
        let with_setreg_reg = [
            cmp(2, 130),
            ins("S_SETREG_B32", "ENC_SOPK", &[("SDST", 2), ("SIMM16", 1)]),
        ];
        assert_ne!(
            plan_with(&program(&with_setreg_reg), true, false).demand[&0],
            0,
            "S_SETREG_B32 reading SGPR must stay opaque / whole-live"
        );

        // 2. `S_OR_SAVEEXEC_B64` models exact EXEC + src/dst + SCC dataflow:
        //    - An unrelated dead compare across WWM `s_or_saveexec_b64 s[6:7], -1` -> restore EXEC
        //      must have demand == 0 (no opaque barrier).
        let or_wwm_dead = [
            cmp(2, 130),
            ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 128), ("SRC1", 256), ("SRC2", 2)]),
            ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 193)]), // -1
            mov64(126, 6),
        ];
        assert_eq!(
            plan_with(&program(&or_wwm_dead), true, false).demand[&0],
            0,
            "unrelated dead compare across S_OR_SAVEEXEC_B64 WWM must have demand == 0"
        );
        //    - When `S_OR_SAVEEXEC_B64` consumes `s[2:3]` and only lane-local ops run before
        //      restoring saved EXEC, demand == 0; if SCC or EXECZ or readfirstlane observes it,
        //      demand != 0.
        let or_masked = [
            cmp(2, 130),
            ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 2)]),
            mov64(126, 6),
        ];
        assert_eq!(
            plan_with(&program(&or_masked), true, false).demand[&0],
            0,
            "unobserved S_OR_SAVEEXEC_B64 mask update must have demand == 0"
        );
        for (label, obs) in [
            ("scc", scalar(8, 253)),
            ("execz", scalar(8, 252)),
            ("readfirstlane", ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)])),
        ] {
            let mut body = or_masked.to_vec();
            body.insert(2, obs);
            assert_ne!(
                plan_with(&program(&body), true, false).demand[&0],
                0,
                "S_OR_SAVEEXEC_B64 observed via {label} must keep compare whole-live"
            );
        }

        // 3. Default policy flags: LDS mask-demand ON, global waitcnt order & wave uniform handles OFF.
        if std::env::var_os("UCL_X64_LDS_MASK_DEMAND").is_none() {
            assert!(crate::gpu::recomp::emit::x64_lds_mask_demand_wanted());
        }
        if std::env::var_os("UCL_X64_GLOBAL_WAITCNT_ORDER").is_none() {
            assert!(!crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted());
        }
        if std::env::var_os("UCL_WAVE_UNIFORM_HANDLES").is_none() {
            assert!(!crate::gpu::recomp::emit::wave_uniform_handles_wanted());
        }
    }

    #[test]
    fn sdwa_does_not_taint_whole_exec_while_dpp16_does() {
        // v_mov_b32_sdwa v1, v2 (VGPR src0, strictly per-lane)
        let sdwa_vgpr = vec![0xf9, 0x02, 0x02, 0x7e, 0x02, 0x06, 0x06, 0x00];
        assert_eq!(rdna2::decode(&sdwa_vgpr, 0).unwrap().variant, Variant::Sdwa);
        // v_add_f32_sdwa v5, v1, v2 (VOP2 SDWA with VGPR sources)
        let sdwa_vop2: Vec<u8> = [0x060a_04f9u32, 0x0606_c601].iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(rdna2::decode(&sdwa_vop2, 0).unwrap().variant, Variant::Sdwa);
        // v_mov_b32_sdwa v1, scc (S0 = 1, VSRC0 = 253 -> explicitly reads SCC)
        let sdwa_scc = vec![0xf9, 0x02, 0x02, 0x7e, 0xfd, 0x06, 0x86, 0x00];
        assert_eq!(rdna2::decode(&sdwa_scc, 0).unwrap().variant, Variant::Sdwa);
        // v_mov_b32_dpp v1, v3 quad_perm:[3,2,1,0] (cross-lane DPP16 reads whole EXEC)
        let dpp16 = vec![0xfa, 0x02, 0x02, 0x7e, 0x03, 0x1b, 0x00, 0xff];
        assert_eq!(rdna2::decode(&dpp16, 0).unwrap().variant, Variant::Dpp16);

        let masked = |op: Vec<u8>| [cmp(2, 130), saveexec(6, 2), op, mov64(126, 6)];
        assert_eq!(
            plan(&program(&masked(sdwa_vgpr))).demand[&0],
            0,
            "VOP1 SDWA with VGPR operand must not force cross-half EXEC exchange"
        );
        assert_eq!(
            plan(&program(&masked(sdwa_vop2))).demand[&0],
            0,
            "VOP2 SDWA with VGPR operands must not force cross-half EXEC exchange"
        );
        assert_ne!(
            plan(&program(&masked(sdwa_scc))).demand[&0],
            0,
            "SDWA reading src_scc (253) must still keep SCC whole-live"
        );
        assert_ne!(
            plan(&program(&masked(dpp16))).demand[&0],
            0,
            "DPP16 reading neighbor lanes must still force cross-half EXEC exchange"
        );
    }
}
