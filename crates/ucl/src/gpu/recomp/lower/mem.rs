//! Scalar and flat/global vector memory lowering (`s_load_*`, `global_*`, `flat_*`).

use super::*;

impl<I: Ir> Lower<'_, I> {
    /// `s_load_dword{,x2,x4,x8,x16}`: dwords of the flat memory into SGPRs, from
    /// `s[sbase] + offset + soffset` (one memory window, as `emit::smem` with `mem_windows` 1).
    pub(super) fn smem(&mut self, b: usize, d: &Decoded) -> R<()> {
        let name = d.inst.name;
        if self.ir.mem_windows() > 1 {
            return Err(format!("unsupported {name}: several memory windows"));
        }
        let count = match name.strip_prefix("S_LOAD_") {
            Some("DWORD") => 1,
            Some("DWORDX2") => 2,
            Some("DWORDX4") => 4,
            Some("DWORDX8") => 8,
            Some("DWORDX16") => 16,
            _ => return Err(format!("unsupported {name}")),
        };
        let fv = |f: &str| rdna2::field_value(d.enc, &d.words, f).unwrap_or(0) * rdna2::register_scale(f);
        let (sdata, sbase) = (fv("SDATA") as u8, fv("SBASE") as u8);
        let imm = (((fv("OFFSET") as u32) << 11) as i32 >> 11) as u32; // 21-bit signed
        let soff = rdna2::field_value(d.enc, &d.words, "SOFFSET").unwrap_or(125);
        let base = self.read_num(b, sbase)?;
        let imm = self.ir.int(imm);
        let mut a = self.ir.bin(Bin::Add, base, imm);
        if soff != 125 {
            let s = self.src(b, d, soff)?;
            a = self.ir.bin(Bin::Add, a, s);
        }
        let m = self.ir.int(!3);
        let a = self.ir.bin(Bin::And, a, m);
        let vals: Vec<I::V> = (0..count)
            .map(|i| {
                let o = self.ir.int(4 * i as u32);
                let ai = self.ir.bin(Bin::Add, a, o);
                self.ir.mem_load(ai)
            })
            .collect();
        for (i, v) in vals.into_iter().enumerate() {
            self.write_num(b, sdata + i as u8, v);
        }
        Ok(())
    }

    /// `global_` / `flat_` `load` / `store_dword{,x2,x3,x4}` on the flat memory. A standalone
    /// guarded load keeps the old register in lanes without their EXEC bit (`write_v`); guarded
    /// stores and coalesced runs are lowered unguarded in a block only those lanes enter (`splits`).
    pub(super) fn vmem(&mut self, b: usize, d: &Decoded) -> R<()> {
        let name = d.inst.name;
        if self.ir.mem_windows() > 1 {
            return Err(format!("unsupported {name}: several memory windows"));
        }
        let op = name.trim_start_matches("GLOBAL_").trim_start_matches("FLAT_");
        let (store, count) = match op {
            "LOAD_DWORD" => (false, 1),
            "LOAD_DWORDX2" => (false, 2),
            "LOAD_DWORDX3" => (false, 3),
            "LOAD_DWORDX4" => (false, 4),
            "STORE_DWORD" => (true, 1),
            "STORE_DWORDX2" => (true, 2),
            "STORE_DWORDX3" => (true, 3),
            "STORE_DWORDX4" => (true, 4),
            _ => return Err(format!("unsupported {name}")),
        };
        let global = d.enc.name == "ENC_FLAT_GLBL";
        if !global && d.enc.name != "ENC_FLAT" {
            return Err(format!("{name}: {}", d.enc.name));
        }
        let fv = |f: &str| rdna2::field_value(d.enc, &d.words, f).unwrap_or(0);
        let raw = fv("OFFSET") as u32;
        let off = if global { ((raw << 20) as i32 >> 20) as u32 } else { raw };
        let saddr = fv("SADDR");
        let mut a = self.read(b, Var::V(fv("ADDR") as u16));
        if global && saddr != 0x7D && saddr != 0x7F {
            let s = self.read_num(b, saddr as u8)?;
            a = self.ir.bin(Bin::Add, s, a);
        }
        let off = self.ir.int(off);
        let a = self.ir.bin(Bin::Add, a, off);
        for i in 0..count {
            let o = self.ir.int(4 * i as u32);
            let ai = self.ir.bin(Bin::Add, a, o);
            let m = self.ir.int(!3);
            let ai = self.ir.bin(Bin::And, ai, m);
            if store {
                let v = self.read(b, Var::V(fv("DATA") as u16 + i as u16));
                self.ir.mem_store(ai, v);
            } else {
                let v = self.ir.mem_load(ai);
                self.write_v(b, d, fv("VDST") as u16 + i as u16, v)?;
            }
        }
        Ok(())
    }
}
