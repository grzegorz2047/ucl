//! Writes the instructions of 64-bit mode that a translation is made of.

pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RSP: u8 = 4;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMem {
    pub base: Option<u8>,
    pub index: Option<(u8, u8)>,
    pub disp: i32,
}

impl HostMem {
    pub fn at(base: u8, disp: i32) -> Self {
        Self { base: Some(base), index: None, disp }
    }

    pub fn indexed(base: u8, index: u8, disp: i32) -> Self {
        Self { base: Some(base), index: Some((index, 0)), disp }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum HostRm {
    Reg(u8),
    Mem(HostMem),
}

impl From<HostMem> for HostRm {
    fn from(mem: HostMem) -> Self {
        HostRm::Mem(mem)
    }
}

/// An opcode with what stands before it.
#[derive(Debug, Clone, Copy, Default)]
pub struct Op {
    /// `0x0Fxx` for two bytes.
    pub op: u16,
    pub op16: bool,
    pub wide: bool,
    pub lock: bool,
    pub rep: u8,
}

impl From<u16> for Op {
    fn from(op: u16) -> Self {
        Op { op, ..Op::default() }
    }
}

/// `op` on 64-bit registers.
pub fn wide(op: u16) -> Op {
    Op { op, wide: true, ..Op::default() }
}

/// Code for the address `base`.
pub struct Asm {
    pub base: usize,
    pub code: Vec<u8>,
}

impl Asm {
    pub fn new(base: usize) -> Self {
        Self { base, code: Vec::new() }
    }

    pub fn here(&self) -> usize {
        self.base + self.code.len()
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    pub fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    pub fn imm(&mut self, value: u32, len: u8) {
        self.bytes(&value.to_le_bytes()[..len as usize]);
    }

    fn opcode(&mut self, op: Op, rex: u8) {
        if op.lock {
            self.code.push(0xF0);
        }
        if op.op16 {
            self.code.push(0x66);
        }
        if op.rep != 0 {
            self.code.push(op.rep);
        }
        let rex = rex | (op.wide as u8) << 3;
        if rex != 0 {
            self.code.push(0x40 | rex);
        }
        if op.op > 0xFF {
            self.code.push(0x0F);
        }
        self.code.push(op.op as u8);
    }

    /// An instruction with a ModRM byte. Byte registers 4 to 7 are AH to BH as long as no register
    /// above 7 takes part.
    pub fn op(&mut self, op: impl Into<Op>, reg: u8, rm: impl Into<HostRm>) {
        let op = op.into();
        let reg_bits = (reg & 7) << 3;
        let rex_r = (reg >> 3) << 2;
        match rm.into() {
            HostRm::Reg(rm) => {
                self.opcode(op, rex_r | rm >> 3);
                self.code.push(0xC0 | reg_bits | rm & 7);
            }
            HostRm::Mem(HostMem { base, index, disp }) => {
                debug_assert!(index.is_none_or(|(index, _)| index != RSP));
                let rex_x = index.map_or(0, |(index, _)| (index >> 3) << 1);
                self.opcode(op, rex_r | rex_x | base.map_or(0, |base| base >> 3));
                let mode = match base {
                    None => 0,
                    Some(base) if disp == 0 && base & 7 != 5 => 0,
                    _ if disp as i8 as i32 == disp => 0x40,
                    _ => 0x80,
                };
                match (base, index) {
                    (Some(base), None) if base & 7 != 4 => self.code.push(mode | reg_bits | base & 7),
                    _ => {
                        self.code.push(mode | reg_bits | 4);
                        let (index, scale) = index.unwrap_or((RSP, 0));
                        self.code.push(scale << 6 | (index & 7) << 3 | base.map_or(5, |base| base & 7));
                    }
                }
                if base.is_none() || mode == 0x80 {
                    self.u32(disp as u32);
                } else if mode == 0x40 {
                    self.code.push(disp as u8);
                }
            }
        }
    }

    /// An instruction with the register in its opcode.
    pub fn op_reg(&mut self, op: impl Into<Op>, reg: u8) {
        let mut op = op.into();
        op.op += (reg & 7) as u16;
        self.opcode(op, reg >> 3);
    }

    pub fn mov(&mut self, to: u8, from: u8) {
        self.op(0x8B, to, HostRm::Reg(from));
    }

    pub fn mov_imm(&mut self, to: u8, value: u32) {
        self.op_reg(0xB8, to);
        self.u32(value);
    }

    pub fn load(&mut self, to: u8, from: HostMem) {
        self.op(0x8B, to, from);
    }

    pub fn store(&mut self, to: HostMem, from: u8) {
        self.op(0x89, from, to);
    }

    pub fn store_imm(&mut self, to: HostMem, value: u32) {
        self.op(0xC7, 0, to);
        self.u32(value);
    }

    /// The 32-bit sum, without a change of the flags.
    pub fn lea(&mut self, to: u8, from: HostMem) {
        self.op(0x8D, to, from);
    }

    fn rel32(&mut self, to: usize) {
        let distance = to as i64 - (self.here() as i64 + 4);
        self.u32(i32::try_from(distance).expect("the code buffer is under 2 GiB") as u32);
    }

    pub fn jmp(&mut self, to: usize) {
        self.code.push(0xE9);
        self.rel32(to);
    }

    /// A jump that gets its target later. Returns where its distance lies.
    pub fn jmp_later(&mut self) -> usize {
        self.code.push(0xE9);
        self.u32(0);
        self.code.len() - 4
    }

    pub fn jcc_later(&mut self, condition: u8) -> usize {
        self.bytes(&[0x0F, 0x80 | condition]);
        self.u32(0);
        self.code.len() - 4
    }

    /// Gives the jump at `at` the current place as its target.
    pub fn land(&mut self, at: usize) {
        let distance = (self.code.len() - at - 4) as u32;
        self.code[at..at + 4].copy_from_slice(&distance.to_le_bytes());
    }

    /// The same for a short jump, `at` being its only byte of distance.
    pub fn land_short(&mut self, at: usize) {
        self.code[at] = i8::try_from(self.code.len() - at - 1).expect("a short jump") as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(write: impl FnOnce(&mut Asm)) -> Vec<u8> {
        let mut asm = Asm::new(0x1000);
        write(&mut asm);
        asm.code
    }

    #[test]
    fn encodings() {
        // mov eax,[r15+r12-4]
        assert_eq!(code(|a| a.load(RAX, HostMem::indexed(R15, R12, -4))), [0x43, 0x8B, 0x44, 0x27, 0xFC]);
        // mov [r13],r14d needs a displacement, mov [r12],eax a SIB byte.
        assert_eq!(code(|a| a.store(HostMem::at(R13, 0), R14)), [0x45, 0x89, 0x75, 0]);
        assert_eq!(code(|a| a.store(HostMem::at(R12, 0), RAX)), [0x41, 0x89, 0x04, 0x24]);
        // lea r14d,[rcx*4+0x12345678]
        let mem = HostMem { base: None, index: Some((RCX, 2)), disp: 0x12345678 };
        assert_eq!(code(|a| a.lea(R14, mem)), [0x44, 0x8D, 0x34, 0x8D, 0x78, 0x56, 0x34, 0x12]);
        // lock cmpxchg [r15+rax],cx
        let op = Op { op: 0x0FB1, lock: true, op16: true, ..Op::default() };
        assert_eq!(code(|a| a.op(op, RCX, HostMem::indexed(R15, RAX, 0))), [0xF0, 0x66, 0x41, 0x0F, 0xB1, 0x0C, 0x07]);
        assert_eq!(code(|a| a.op_reg(wide(0x0FC8), R12)), [0x49, 0x0F, 0xCC]);
        assert_eq!(code(|a| a.jmp(0x1000)), [0xE9, 0xFB, 0xFF, 0xFF, 0xFF]);
    }
}
