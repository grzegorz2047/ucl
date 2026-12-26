//! Programs that turn lanes on themselves (whole-wave parts of a reduction or a prefix sum).
//!
//! `s_or_saveexec_b64 s[a:b], -1` gives every lane of the wave a neutral value, then DPP,
//! `v_permlanex16` and `v_readlane` add the lanes up. On the console a lane past a dispatch's
//! thread limit is only out of EXEC, so it takes part. Where a translation lets such a lane leave
//! at the start, its registers hold nothing: the total becomes garbage, and with it every offset
//! made from it. Those programs keep the lanes, out of EXEC, as the ones with a group barrier do.

use crate::gpu::rdna2::{field_value, Decoded, Variant};

/// Whether the program turns lanes on and reads vector registers across lanes. One that only
/// sets EXEC back to all ones after a branch never sees the registers of a lane that left.
pub(crate) fn turns_lanes_on(insts: &[Decoded]) -> bool {
    let across = |d: &Decoded| {
        matches!(d.variant, Variant::Dpp8 | Variant::Dpp16)
            || d.inst.name.starts_with("V_READLANE")
            || d.inst.name.starts_with("V_PERMLANE")
    };
    insts.iter().any(across) && widens_exec(insts)
}

/// Whether the program may set EXEC bits its launch EXEC does not have: an OR/XOR/NOT form into
/// EXEC, or a constant other than 0 (straight into EXEC, or a 64-bit all-ones put in a register
/// first). A mask that comes back from a register is one that was saved: no new lanes.
fn widens_exec(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| {
        let name = d.inst.name;
        if !name.starts_with("S_") {
            return false;
        }
        let field = |f| field_value(d.enc, &d.words, f);
        // 128: 0; 129..=208 and 240..=248: inline constants; 255: a literal
        let constant = |f| field(f).is_some_and(|v| matches!(v, 129..=208 | 240..=248 | 255));
        let constants = constant("SSRC0") || constant("SSRC1");
        if let Some(op) = name.find("_SAVEEXEC_") {
            return match &name[2..op] {
                "AND" | "ANDN1" => false,
                // the lanes of the source that are not on: new ones only from a constant
                "ANDN2" => constants,
                _ => true,
            };
        }
        if name == "S_MOV_B64" && field("SSRC0") == Some(193) {
            return true;
        }
        if !matches!(field("SDST"), Some(126 | 127)) {
            return false;
        }
        let inverts = ["S_NOT_", "S_NAND_", "S_NOR_", "S_XNOR_", "S_ORN2_", "S_WQM_", "S_QUADMASK_"];
        constants || name.starts_with("S_MOVK_") || inverts.iter().any(|p| name.starts_with(p))
    })
}

#[cfg(all(test, feature = "t-dxil"))]
mod tests {
    use super::turns_lanes_on;

    fn on(words: &[u32]) -> bool {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (mut at, mut insts) = (0usize, Vec::new());
        while at < code.len() {
            let d = crate::gpu::rdna2::decode(&code[at..], at as u64).expect("decodes");
            at += d.len;
            insts.push(d);
        }
        turns_lanes_on(&insts)
    }

    #[test]
    fn whole_wave_reductions_are_told_from_other_programs() {
        // v_readlane_b32 s14, v1, 32
        const READLANE: [u32; 2] = [0xd760_000e, 0x0001_4101];
        // s_or_saveexec_b64 s[12:13], -1
        assert!(on(&[0xbe8c25c1, READLANE[0], READLANE[1]]));
        // s_mov_b32 exec_lo, 0xffff0000
        assert!(on(&[0xbefe03ff, 0xffff0000, READLANE[0], READLANE[1]]));
        // s_mov_b32 exec_hi, -1; v_add_nc_u32_dpp8 v1, v1, v1
        assert!(on(&[0xbeff03c1, 0x4a0202e9, 0xde54c101]));
        // all lanes on, no register of another lane read
        assert!(!on(&[0xbe8c25c1]));
        // s_and_saveexec_b64 s[6:7], s[6:7]; s_mov_b64 exec, s[12:13]; s_mov_b32 exec_lo, 0;
        // s_mov_b64 s[12:13], exec
        assert!(!on(&[0xbe862406, 0xbefe040c, 0xbefe0380, 0xbe8c047e, READLANE[0], READLANE[1]]));
    }
}
