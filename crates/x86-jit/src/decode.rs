//! Takes an instruction apart as far as putting it together again for 64-bit mode needs: prefixes,
//! opcode, ModRM and memory operand, immediate.

/// The longest instruction the processor accepts.
pub const MAX_LEN: usize = 15;

pub const EAX: u8 = 0;
pub const ECX: u8 = 1;
pub const EBX: u8 = 3;
pub const ESP: u8 = 4;
pub const EBP: u8 = 5;
pub const ESI: u8 = 6;
pub const EDI: u8 = 7;

/// A memory operand, without its segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mem {
    pub base: Option<u8>,
    /// Register and the power of two it is multiplied with.
    pub index: Option<(u8, u8)>,
    pub disp: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rm {
    Reg(u8),
    Mem(Mem),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inst {
    pub len: u8,
    /// The opcode; `0x0Fxx` for those of two bytes.
    pub op: u16,
    /// ModRM's middle field: a register or a part of the opcode.
    pub reg: u8,
    pub rm: Option<Rm>,
    pub imm: u32,
    pub imm_len: u8,
    /// The second immediate of ENTER and of the far pointers.
    pub imm2: u16,
    pub op16: bool,
    pub addr16: bool,
    pub lock: bool,
    /// 0xF2, 0xF3 or 0.
    pub rep: u8,
    /// The FS prefix. The other segments are flat.
    pub fs: bool,
}

impl Inst {
    pub fn mem(&self) -> Option<Mem> {
        match self.rm {
            Some(Rm::Mem(mem)) => Some(mem),
            _ => None,
        }
    }

    /// The target of a relative jump that lies at `eip`.
    pub fn target(&self, eip: u32) -> u32 {
        let next = eip.wrapping_add(self.len as u32);
        let to = next.wrapping_add(self.simm() as u32);
        if self.op16 {
            to & 0xFFFF
        } else {
            to
        }
    }

    /// The immediate with its sign.
    pub fn simm(&self) -> i32 {
        match self.imm_len {
            1 => self.imm as u8 as i8 as i32,
            2 => self.imm as u16 as i16 as i32,
            _ => self.imm as i32,
        }
    }
}

fn has_modrm(op: u16) -> bool {
    match op {
        0x00..=0x3F => op & 7 < 4,
        0x62 | 0x63 | 0x69 | 0x6B | 0x80..=0x8F => true,
        0xC0 | 0xC1 | 0xC4..=0xC7 | 0xD0..=0xD3 | 0xD8..=0xDF => true,
        0xF6 | 0xF7 | 0xFE | 0xFF => true,
        0x0F00..=0x0F03 | 0x0F0D | 0x0F10..=0x0F23 | 0x0F28..=0x0F2F => true,
        0x0F40..=0x0F76 | 0x0F7E | 0x0F7F | 0x0F90..=0x0F9F => true,
        0x0FA3..=0x0FA5 | 0x0FAB..=0x0FAF | 0x0FB0..=0x0FB7 | 0x0FBA..=0x0FC7 => true,
        0x0FD0..=0x0FFE => true,
        _ => false,
    }
}

/// Immediate bytes; `z` is 2 or 4 by operand size.
fn imm_len(op: u16, reg: u8, z: u8) -> u8 {
    match op {
        0x00..=0x3F if op & 7 == 4 => 1,
        0x00..=0x3F if op & 7 == 5 => z,
        0x68 | 0x69 | 0x81 | 0xA9 | 0xB8..=0xBF | 0xC7 | 0xE8 | 0xE9 => z,
        0x9A | 0xEA => z,
        0x6A | 0x6B | 0x70..=0x7F | 0x80 | 0x82 | 0x83 | 0xA8 | 0xB0..=0xB7 => 1,
        0xC0 | 0xC1 | 0xC6 | 0xCD | 0xD4 | 0xD5 | 0xE0..=0xE7 | 0xEB => 1,
        0xC2 | 0xC8 | 0xCA => 2,
        0xF6 if reg < 2 => 1,
        0xF7 if reg < 2 => z,
        0x0F80..=0x0F8F => z,
        0x0F70..=0x0F73 | 0x0FA4 | 0x0FAC | 0x0FBA | 0x0FC2 | 0x0FC4..=0x0FC6 => 1,
        _ => 0,
    }
}

struct Reader<'a> {
    code: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn byte(&mut self) -> Option<u8> {
        let byte = *self.code.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    fn uint(&mut self, len: u8) -> Option<u32> {
        let mut value = 0;
        for n in 0..len {
            value |= (self.byte()? as u32) << (8 * n);
        }
        Some(value)
    }

    fn disp(&mut self, len: u8) -> Option<u32> {
        let value = self.uint(len)?;
        Some(match len {
            1 => value as u8 as i8 as u32,
            2 => value as u16 as i16 as u32,
            _ => value,
        })
    }

    fn mem16(&mut self, mode: u8, rm: u8) -> Option<Mem> {
        let (base, index) = match rm {
            0 => (Some(EBX), Some((ESI, 0))),
            1 => (Some(EBX), Some((EDI, 0))),
            2 => (Some(EBP), Some((ESI, 0))),
            3 => (Some(EBP), Some((EDI, 0))),
            4 => (Some(ESI), None),
            5 => (Some(EDI), None),
            6 if mode == 0 => (None, None),
            6 => (Some(EBP), None),
            _ => (Some(EBX), None),
        };
        let disp = match (mode, rm) {
            (0, 6) | (2, _) => self.disp(2)?,
            (1, _) => self.disp(1)?,
            _ => 0,
        };
        Some(Mem { base, index, disp })
    }

    fn mem32(&mut self, mode: u8, rm: u8) -> Option<Mem> {
        let mut base = Some(rm);
        let mut index = None;
        if rm == 4 {
            let sib = self.byte()?;
            base = Some(sib & 7);
            if sib >> 3 & 7 != 4 {
                index = Some((sib >> 3 & 7, sib >> 6));
            }
        }
        let mut disp_len = [0, 1, 4][mode as usize];
        if mode == 0 && base == Some(EBP) {
            base = None;
            disp_len = 4;
        }
        let disp = self.disp(disp_len)?;
        Some(Mem { base, index, disp })
    }
}

/// `None`: `code` ends within the instruction, or it is longer than the processor allows.
pub fn decode(code: &[u8]) -> Option<Inst> {
    let mut inst = Inst::default();
    let mut read = Reader { code: &code[..code.len().min(MAX_LEN)], at: 0 };
    let first = loop {
        match read.byte()? {
            0x66 => inst.op16 = true,
            0x67 => inst.addr16 = true,
            0xF0 => inst.lock = true,
            rep @ (0xF2 | 0xF3) => inst.rep = rep,
            0x64 => inst.fs = true,
            0x26 | 0x2E | 0x36 | 0x3E | 0x65 => inst.fs = false,
            op => break op,
        }
    };
    inst.op = match first {
        0x0F => 0x0F00 | read.byte()? as u16,
        op => op as u16,
    };
    if has_modrm(inst.op) {
        let modrm = read.byte()?;
        let (mode, rm) = (modrm >> 6, modrm & 7);
        inst.reg = modrm >> 3 & 7;
        // The control and debug registers have no memory form.
        inst.rm = Some(if mode == 3 || matches!(inst.op, 0x0F20..=0x0F23) {
            Rm::Reg(rm)
        } else if inst.addr16 {
            Rm::Mem(read.mem16(mode, rm)?)
        } else {
            Rm::Mem(read.mem32(mode, rm)?)
        });
    }
    if matches!(inst.op, 0xA0..=0xA3) {
        let disp = read.uint(if inst.addr16 { 2 } else { 4 })?;
        inst.rm = Some(Rm::Mem(Mem { disp, ..Mem::default() }));
    }
    inst.imm_len = imm_len(inst.op, inst.reg, if inst.op16 { 2 } else { 4 });
    inst.imm = read.uint(inst.imm_len)?;
    match inst.op {
        0xC8 => inst.imm2 = read.uint(1)? as u16,
        0x9A | 0xEA => inst.imm2 = read.uint(2)? as u16,
        _ => {}
    }
    inst.len = read.at as u8;
    Some(inst)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem(base: Option<u8>, index: Option<(u8, u8)>, disp: u32) -> Option<Rm> {
        Some(Rm::Mem(Mem { base, index, disp }))
    }

    #[test]
    fn operands() {
        // mov eax,[ebp-8]
        let i = decode(&[0x8B, 0x45, 0xF8]).unwrap();
        assert_eq!((i.len, i.op, i.reg, i.rm), (3, 0x8B, EAX, mem(Some(EBP), None, -8i32 as u32)));
        // mov fs:[0],esp
        let i = decode(&[0x64, 0x89, 0x25, 0, 0, 0, 0]).unwrap();
        assert!(i.fs);
        assert_eq!((i.len, i.reg, i.rm), (7, ESP, mem(None, None, 0)));
        // lea ecx,[eax*4+0x12345678]
        let i = decode(&[0x8D, 0x0C, 0x85, 0x78, 0x56, 0x34, 0x12]).unwrap();
        assert_eq!((i.len, i.reg, i.rm), (7, ECX, mem(None, Some((EAX, 2)), 0x12345678)));
        // mov [esp],1
        let i = decode(&[0xC7, 0x04, 0x24, 1, 0, 0, 0]).unwrap();
        assert_eq!((i.len, i.rm, i.imm), (7, mem(Some(ESP), None, 0), 1));
        // mov ax,[bx+si-2]
        let i = decode(&[0x67, 0x66, 0x8B, 0x40, 0xFE]).unwrap();
        assert!(i.op16 && i.addr16);
        assert_eq!((i.len, i.rm), (5, mem(Some(EBX), Some((ESI, 0)), -2i32 as u32)));
        // mov al,[0x80010000]
        let i = decode(&[0xA0, 0, 0, 1, 0x80]).unwrap();
        assert_eq!((i.len, i.rm), (5, mem(None, None, 0x80010000)));
    }

    #[test]
    fn immediates() {
        // test byte [ecx],1 has one, not byte [ecx] has none.
        assert_eq!(decode(&[0xF6, 0x01, 1]).unwrap().len, 3);
        assert_eq!(decode(&[0xF6, 0x11, 1]).unwrap().len, 2);
        assert_eq!(decode(&[0x66, 0x81, 0xC1, 1, 2, 3, 4]).unwrap().len, 5);
        // jne -2, call +5
        assert_eq!(decode(&[0x75, 0xFE]).unwrap().target(0x1000), 0x1000);
        assert_eq!(decode(&[0xE8, 5, 0, 0, 0]).unwrap().target(0xFFFF_FFFE), 8);
        let i = decode(&[0xC8, 0x34, 0x12, 1]).unwrap();
        assert_eq!((i.len, i.imm, i.imm2), (4, 0x1234, 1));
    }

    #[test]
    fn cut_short_or_too_long() {
        let code = [0x81, 0x84, 0x88, 1, 2, 3, 4, 5, 6, 7, 8];
        for len in 0..code.len() {
            assert_eq!(decode(&code[..len]), None);
        }
        assert_eq!(decode(&code).unwrap().len, 11);
        assert_eq!(decode(&[0x66; 32]), None);
    }
}
