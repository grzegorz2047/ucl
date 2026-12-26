//! Turns a run of guest instructions into host code.
//!
//! The guest's registers are the host's of the same name, but for ESP: signals and the operating
//! system need the host's stack, so it is R14. The flags are the host's flags all the time, which is
//! why nothing here uses an instruction that changes them besides the guest's own. R15 points to the
//! guest's address 0, R13 to the [`Frame`]. R9 to R12 are free between instructions.

use std::mem::offset_of;

use crate::decode::{decode, Inst, Mem, Rm, EAX, EBP, EBX, EDI, ESI, ESP, MAX_LEN};
use crate::emit::*;
use crate::frame::{Frame, Slot, HOST_FIXED, HOST_FLAGS, IF};
use crate::SysOp;

/// Instructions a block has at most.
const MAX_INSTS: usize = 128;
/// More code than any block needs.
pub const MAX_BLOCK_CODE: usize = 128 << 10;

/// An access this far from a register's value needs no wrap at 4 GiB, as the memory next to the
/// guest's is not accessible there (`Config::membase`).
const NEAR: i32 = 0x8000;

pub const REASON_LOOKUP: u32 = 0;
pub const REASON_LINK: u32 = 1;
/// With the operation in bits 8 to 15 and the instruction's length above.
pub const REASON_SYS_OP: u32 = 2;
/// The same with the opcode and the immediate.
pub const REASON_EMULATE: u32 = 3;
pub const REASON_RDTSC: u32 = 4;

/// What the host's registers need to be the guest's when an instruction faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fix {
    None,
    /// The register's low two bytes are exchanged.
    Swapped(u8),
    /// RSI and RDI are host addresses.
    Pointers { esi: bool, edi: bool },
}

/// From `code` on, the host code belongs to the instruction at `eip`.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub code: u32,
    pub eip: u32,
    pub fix: Fix,
}

#[derive(Debug, Clone, Copy)]
pub struct Block {
    pub start: u32,
    /// Bytes of guest code.
    pub len: u32,
    pub entry: u32,
    /// Behind the interrupt check and the hook.
    pub body: u32,
    /// Leaves to look the address up again. The entry jumps here once the block is out of date.
    pub stale: u32,
}

pub struct Translation {
    pub code: Vec<u8>,
    /// To be made anew each time.
    pub once: bool,
    pub block: Block,
    pub sites: Vec<Site>,
}

/// The parts all blocks share, as host addresses.
#[derive(Debug, Clone, Copy, Default)]
pub struct Common {
    /// Saves the guest's registers and goes back to the caller.
    pub exit: usize,
    /// Only goes back: the frame has the guest's registers already. Needs R13 and the host's RSP.
    pub back: usize,
}

pub struct Env<'a> {
    pub membase: *const u8,
    pub fs_base: u32,
    pub idt_base: u32,
    pub idt_limit: u16,
    /// The host address the code goes to, and the offset it has in the code buffer.
    pub at: usize,
    pub offset: u32,
    pub common: Common,
    pub hooked: &'a dyn Fn(u32) -> bool,
    pub readable: &'a dyn Fn(u32) -> bool,
    /// The host address of a translation that exists.
    pub known: &'a dyn Fn(u32) -> Option<usize>,
    /// Operands in memory are in [`Frame::operand`] instead.
    pub operand_in_frame: bool,
}

macro_rules! field {
    ($name:ident) => {
        HostMem::at(R13, offset_of!(Frame, $name) as i32)
    };
}

fn gpr(reg: u8) -> u8 {
    if reg == ESP {
        R14
    } else {
        reg
    }
}

/// Writes what every block uses and returns the entry, called with the frame and the host address to
/// run in RDI and RSI.
pub fn common(asm: &mut Asm) -> (usize, Common) {
    const SAVED: [u8; 6] = [3, 5, R12, R13, R14, R15];
    let enter = asm.here();
    for reg in SAVED {
        asm.op_reg(0x50, reg);
    }
    asm.op(wide(0x8B), R13, HostRm::Reg(RDI));
    asm.op(wide(0x8B), R11, HostRm::Reg(RSI));
    asm.op(wide(0x89), RSP, field!(host_rsp));
    asm.op(wide(0x8B), R15, field!(membase));
    asm.op(0x0FAE, 3, field!(host_mxcsr));
    asm.op(0xD9, 7, field!(host_fcw));
    asm.op(wide(0x0FAE), 1, field!(fx));
    asm.op(0xFF, 6, field!(eflags));
    asm.bytes(&[0x9D]);
    for n in 0..8 {
        asm.load(gpr(n), HostMem::at(R13, 8 * n as i32));
    }
    asm.op(0xFF, 4, HostRm::Reg(R11));

    let exit = asm.here();
    for n in 0..8 {
        asm.op(wide(0x89), gpr(n), HostMem::at(R13, 8 * n as i32));
    }
    asm.bytes(&[0x9C]);
    asm.op(0x8F, 0, field!(eflags));
    asm.op(wide(0x0FAE), 0, field!(fx));
    let back = asm.here();
    // CLD, FNINIT: what a called function may count on.
    asm.bytes(&[0xFC, 0xDB, 0xE3]);
    asm.op(0xD9, 5, field!(host_fcw));
    asm.op(0x0FAE, 2, field!(host_mxcsr));
    for reg in SAVED.into_iter().rev() {
        asm.op_reg(0x58, reg);
    }
    asm.bytes(&[0xC3]);
    (enter, Common { exit, back })
}

/// A place that leaves for `target` until the block there is linked.
struct Link {
    /// Where the jump's distance lies.
    at: usize,
    target: u32,
}

enum Next {
    Inst,
    End,
}

struct Translator<'a> {
    env: Env<'a>,
    asm: Asm,
    sites: Vec<Site>,
    links: Vec<Link>,
    eip: u32,
    once: bool,
}

/// The address that cannot be read.
pub struct Unreadable(u32);

/// Reads the instruction at `eip`, the next page only when the instruction goes on there. `None`: it
/// is longer than the processor allows.
pub fn fetch(membase: *const u8, readable: &dyn Fn(u32) -> bool, eip: u32) -> Result<Option<Inst>, Unreadable> {
    let read = |len: usize| {
        let mut code = [0; MAX_LEN];
        for (n, byte) in code[..len].iter_mut().enumerate() {
            *byte = unsafe { membase.add(eip.wrapping_add(n as u32) as usize).read_volatile() };
        }
        decode(&code[..len])
    };
    let check = |eip| if readable(eip) { Ok(()) } else { Err(Unreadable(eip)) };
    check(eip)?;
    let in_page = 0x1000 - (eip as usize & 0xFFF);
    if in_page >= MAX_LEN {
        return Ok(read(MAX_LEN));
    }
    if let Some(inst) = read(in_page) {
        return Ok(Some(inst));
    }
    check(eip.wrapping_add(in_page as u32))?;
    Ok(read(MAX_LEN))
}

pub fn translate(env: Env, start: u32) -> Translation {
    let mut t = Translator {
        asm: Asm::new(env.at),
        env,
        sites: Vec::new(),
        links: Vec::new(),
        eip: start,
        once: false,
    };
    t.site(Fix::None);

    // jecxz is the one test that leaves the flags alone.
    t.asm.op(wide(0x8B), R10, HostRm::Reg(RCX));
    t.asm.load(RCX, field!(interrupt));
    t.asm.bytes(&[0x67, 0xE3, 5]);
    let interrupted = t.asm.jmp_later();
    t.asm.op(wide(0x8B), RCX, HostRm::Reg(R10));

    if (t.env.hooked)(start) {
        t.sys_op(SysOp::Hook, 0);
    }
    let body = t.asm.code.len() as u32;
    let mut ended = false;
    for _ in 0..MAX_INSTS {
        if t.eip != start && (t.env.hooked)(t.eip) {
            break;
        }
        t.site(Fix::None);
        let inst = match fetch(t.env.membase, t.env.readable, t.eip) {
            Ok(Some(inst)) => inst,
            Ok(None) => {
                t.sys_op(SysOp::Other, 1);
                t.eip = t.eip.wrapping_add(1);
                ended = true;
                break;
            }
            // The guest faults here itself. Should it be readable by then, it tries again.
            Err(Unreadable(at)) => {
                t.asm.mov_imm(R12, at);
                t.asm.op(0x8A, R11, HostMem::indexed(R15, R12, 0));
                t.asm.store_imm(field!(eip), t.eip);
                t.leave(REASON_LOOKUP);
                t.once = true;
                ended = true;
                break;
            }
        };
        let next = t.inst(&inst);
        t.eip = t.eip.wrapping_add(inst.len as u32);
        if let Next::End = next {
            ended = true;
            break;
        }
    }
    if !ended {
        t.jump(t.eip);
    }

    t.asm.land(interrupted);
    t.asm.op(wide(0x8B), RCX, HostRm::Reg(R10));
    let stale = t.asm.code.len() as u32;
    t.asm.store_imm(field!(eip), start);
    t.leave(REASON_LOOKUP);
    for Link { at, target } in std::mem::take(&mut t.links) {
        t.asm.land(at);
        t.asm.store_imm(field!(eip), target);
        t.asm.store_imm(field!(link), t.env.offset + at as u32);
        t.leave(REASON_LINK);
    }
    assert!(t.asm.code.len() <= MAX_BLOCK_CODE);
    let offset = t.env.offset;
    Translation {
        block: Block {
            start,
            len: t.eip.wrapping_sub(start),
            entry: offset,
            body: offset + body,
            stale: offset + stale,
        },
        code: t.asm.code,
        once: t.once,
        sites: t.sites,
    }
}

/// The host code of `inst` and of nothing else, from the block's `entry` on. It must not be a jump.
pub fn translate_alone(env: Env, eip: u32, inst: &Inst) -> Translation {
    let entry = env.offset;
    let mut t = Translator {
        asm: Asm::new(env.at),
        env,
        sites: Vec::new(),
        links: Vec::new(),
        eip,
        once: true,
    };
    t.site(Fix::None);
    t.inst(inst);
    t.asm.store_imm(field!(eip), eip.wrapping_add(inst.len as u32));
    t.leave(REASON_LOOKUP);
    Translation {
        block: Block { start: eip, len: inst.len as u32, entry, body: entry, stale: entry },
        code: t.asm.code,
        once: true,
        sites: t.sites,
    }
}

impl Translator<'_> {
    fn site(&mut self, fix: Fix) {
        let code = self.env.offset + self.asm.code.len() as u32;
        self.sites.push(Site { code, eip: self.eip, fix });
    }

    /// EIP has to be in the frame already.
    fn leave(&mut self, reason: u32) {
        self.asm.store_imm(field!(reason), reason);
        self.asm.jmp(self.env.common.exit);
    }

    fn sys_op(&mut self, op: SysOp, len: u8) -> Next {
        self.asm.store_imm(field!(eip), self.eip);
        self.leave(REASON_SYS_OP | (op as u32) << 8 | (len as u32) << 16);
        Next::End
    }

    fn emulate(&mut self, inst: &Inst) -> Next {
        self.asm.store_imm(field!(eip), self.eip.wrapping_add(inst.len as u32));
        self.leave(REASON_EMULATE | (inst.op as u32) << 8 | (inst.imm & 0xFF) << 16);
        Next::End
    }

    /// Goes on at `target`.
    fn jump(&mut self, target: u32) {
        match (self.env.known)(target) {
            Some(code) => self.asm.jmp(code),
            None => {
                let at = self.asm.jmp_later();
                self.links.push(Link { at, target });
            }
        }
    }

    /// Goes on at the address in R11.
    fn jump_r11(&mut self) {
        let slots = offset_of!(Frame, slots) as i32;
        let slot = |field: usize| HostMem {
            base: Some(R13),
            index: Some((R12, 3)),
            disp: slots + field as i32,
        };
        let asm = &mut self.asm;
        asm.op(0x0FB7, R12, HostRm::Reg(R11));
        asm.op(wide(0x8B), R10, HostRm::Reg(RCX));
        asm.load(RCX, slot(offset_of!(Slot, not_tag)));
        // address + !tag + 1 is 0 when they are the same
        asm.lea(RCX, HostMem::indexed(RCX, R11, 1));
        asm.bytes(&[0x67, 0xE3, 0]);
        let found = asm.code.len() - 1;
        asm.op(wide(0x8B), RCX, HostRm::Reg(R10));
        asm.op(wide(0x89), R11, field!(eip));
        self.leave(REASON_LOOKUP);
        let asm = &mut self.asm;
        asm.land_short(found);
        asm.op(wide(0x8B), RCX, HostRm::Reg(R10));
        asm.load(R12, slot(offset_of!(Slot, code)));
        asm.op(wide(0x8B), R11, field!(code_base));
        asm.op(wide(0x8D), R12, HostMem::indexed(R12, R11, 0));
        asm.op(0xFF, 4, HostRm::Reg(R12));
    }

    /// The address of `mem` as a sum of host registers, not yet cut to 32 bits.
    fn sum(mem: Mem, disp: u32) -> HostMem {
        HostMem {
            base: mem.base.map(gpr),
            index: mem.index,
            disp: disp as i32,
        }
    }

    /// The operand in the guest's memory. May use R12.
    fn mem(&mut self, inst: &Inst, mem: Mem) -> HostMem {
        self.mem_or_r12(inst, mem, false)
    }

    fn mem_or_r12(&mut self, inst: &Inst, mem: Mem, always_r12: bool) -> HostMem {
        if self.env.operand_in_frame {
            return field!(operand);
        }
        if inst.addr16 {
            self.asm.lea(R12, Self::sum(mem, mem.disp));
            self.asm.op(0x0FB7, R12, HostRm::Reg(R12));
            if inst.fs {
                self.asm.lea(R12, HostMem::at(R12, self.env.fs_base as i32));
            }
            return HostMem::indexed(R15, R12, 0);
        }
        let disp = mem.disp.wrapping_add(if inst.fs { self.env.fs_base } else { 0 }) as i32;
        match mem {
            Mem { base: None, index: None, .. } if disp >= 0 => return HostMem::at(R15, disp),
            Mem { base: Some(base), index: None, .. }
                if (-NEAR..=NEAR).contains(&disp) && !always_r12 =>
            {
                return HostMem::indexed(R15, gpr(base), disp)
            }
            _ => {}
        }
        self.asm.lea(R12, Self::sum(mem, disp as u32));
        HostMem::indexed(R15, R12, 0)
    }

    /// A register that is no byte register, or memory.
    fn rm(&mut self, inst: &Inst) -> HostRm {
        match inst.rm {
            Some(Rm::Reg(reg)) => HostRm::Reg(gpr(reg)),
            Some(Rm::Mem(mem)) => self.mem(inst, mem).into(),
            None => unreachable!("{:x} has no operand", inst.op),
        }
    }

    /// The same for a register whose number stays: a byte register, or one of the x87, MMX or SSE.
    fn rm8(&mut self, inst: &Inst) -> HostRm {
        match inst.rm {
            Some(Rm::Reg(reg)) => HostRm::Reg(reg),
            _ => self.rm(inst),
        }
    }

    /// Exchanges the low two bytes of the register, which has no effect on the flags. No byte of
    /// AH, CH, DH or BH can be named beside a register above 7.
    fn swap_bytes(&mut self, reg: u8) {
        self.asm.op(0x86, reg + 4, HostRm::Reg(reg));
    }

    fn imm(&mut self, inst: &Inst) {
        self.asm.imm(inst.imm, inst.imm_len);
    }

    fn push(&mut self, from: u8, op16: bool) {
        let size = if op16 { 2 } else { 4 };
        self.asm.op(Op { op16, ..0x89.into() }, from, HostMem::indexed(R15, R14, -size));
        self.asm.lea(R14, HostMem::at(R14, -size));
    }

    fn push_imm(&mut self, value: u32) {
        self.asm.store_imm(HostMem::indexed(R15, R14, -4), value);
        self.asm.lea(R14, HostMem::at(R14, -4));
    }

    /// Takes from the stack to R11.
    fn pop_r11(&mut self, op16: bool, more: i32) {
        let size = if op16 { 2 } else { 4 };
        self.asm.op(if op16 { 0x0FB7 } else { 0x8B }, R11, HostMem::indexed(R15, R14, 0));
        self.asm.lea(R14, HostMem::at(R14, size + more));
    }

    fn mov(&mut self, to: u8, from: u8, op16: bool) {
        self.asm.op(Op { op16, ..0x8B.into() }, to, HostRm::Reg(from));
    }

    fn inst(&mut self, inst: &Inst) -> Next {
        let unknown = |t: &mut Self| t.sys_op(SysOp::Other, inst.len);
        let op = Op { op: inst.op, op16: inst.op16, lock: inst.lock, ..Op::default() };
        if inst.lock && !lockable(inst) {
            return unknown(self);
        }
        match inst.op {
            // Arithmetic with a ModRM byte, and with AL or EAX.
            0x00..=0x3F if inst.op & 7 < 4 => self.with_reg(inst, op),
            0x00..=0x3F if inst.op & 7 < 6 => self.plain(inst, op),
            0x06 | 0x0E | 0x16 | 0x1E | 0x0FA0 | 0x0FA8 => {
                let selector = match inst.op {
                    0x06 => 0,
                    0x0E => 1,
                    0x16 => 2,
                    0x1E => 3,
                    0x0FA0 => 4,
                    _ => 5,
                };
                self.asm.mov_imm(R11, SELECTORS[selector]);
                self.push(R11, inst.op16);
            }
            // ES, SS and DS are flat whatever is loaded.
            0x07 | 0x17 | 0x1F => {
                let size = if inst.op16 { 2 } else { 4 };
                self.asm.lea(R14, HostMem::at(R14, size));
            }
            0x27 | 0x2F | 0x37 | 0x3F | 0xD4 | 0xD5 | 0xD6 => return self.emulate(inst),
            // The one-byte INC and DEC are prefixes in 64-bit mode.
            0x40..=0x4F => {
                let reg = gpr(inst.op as u8 & 7);
                self.asm.op(Op { op: 0xFF, ..op }, (inst.op >> 3 & 1) as u8, HostRm::Reg(reg));
            }
            0x50..=0x57 => self.push(gpr(inst.op as u8 & 7), inst.op16),
            0x58..=0x5F => {
                let reg = inst.op as u8 & 7;
                if inst.op16 || reg == ESP {
                    self.pop_r11(inst.op16, 0);
                    self.mov(gpr(reg), R11, inst.op16);
                } else {
                    self.asm.load(reg, HostMem::indexed(R15, R14, 0));
                    self.asm.lea(R14, HostMem::at(R14, 4));
                }
            }
            0x60 if !inst.op16 => {
                for reg in 0..8 {
                    self.asm.store(HostMem::indexed(R15, R14, -4 * (reg as i32 + 1)), gpr(reg));
                }
                self.asm.lea(R14, HostMem::at(R14, -32));
            }
            0x61 if !inst.op16 => {
                // A fault has to come before the first register changes.
                for at in [28, 0] {
                    self.asm.load(R11, HostMem::indexed(R15, R14, at));
                }
                for reg in (0..8).filter(|&reg| reg != ESP) {
                    self.asm.load(reg, HostMem::indexed(R15, R14, 28 - 4 * reg as i32));
                }
                self.asm.lea(R14, HostMem::at(R14, 32));
            }
            0x68 | 0x6A => {
                if inst.op16 {
                    self.asm.mov_imm(R11, inst.simm() as u32);
                    self.push(R11, true);
                } else {
                    self.push_imm(inst.simm() as u32);
                }
            }
            0x69 | 0x6B => {
                let rm = self.rm(inst);
                self.asm.op(op, gpr(inst.reg), rm);
                self.imm(inst);
            }
            0x6C | 0x6D => return self.sys_op(SysOp::Ins, inst.len),
            0x6E | 0x6F => return self.sys_op(SysOp::Outs, inst.len),
            0x70..=0x7F | 0x0F80..=0x0F8F => {
                let target = inst.target(self.eip);
                self.jump_if(inst.op as u8 & 0xF, target);
            }
            // The first is the same as 0x80 and gone in 64-bit mode.
            0x82 => self.with_ext(inst, Op { op: 0x80, ..op }),
            0x80 | 0x81 | 0x83 | 0xC0 | 0xC1 | 0xD0..=0xD3 | 0xF6 | 0xF7 => self.with_ext(inst, op),
            0xC6 | 0xC7 if inst.reg == 0 => self.with_ext(inst, op),
            0xFE | 0xFF if inst.reg < 2 => self.with_ext(inst, op),
            0x84..=0x8B => self.with_reg(inst, op),
            0x8C if inst.reg < 6 => {
                self.asm.mov_imm(R11, SELECTORS[inst.reg as usize]);
                match inst.rm {
                    Some(Rm::Reg(reg)) => self.mov(gpr(reg), R11, inst.op16),
                    _ => {
                        let to = self.rm(inst);
                        self.asm.op(Op { op: 0x89, op16: true, ..op }, R11, to);
                    }
                }
            }
            0x8E if matches!(inst.reg, 0 | 2 | 3) => {}
            0x8D => match inst.rm {
                Some(Rm::Mem(mem)) if inst.addr16 => {
                    self.asm.lea(R12, Self::sum(mem, mem.disp));
                    self.asm.op(0x0FB7, R12, HostRm::Reg(R12));
                    self.mov(gpr(inst.reg), R12, inst.op16);
                }
                Some(Rm::Mem(mem)) => self.asm.op(op, gpr(inst.reg), Self::sum(mem, mem.disp)),
                _ => return unknown(self),
            },
            0x8F if inst.reg == 0 => {
                let size = if inst.op16 { 2 } else { 4 };
                match inst.rm {
                    Some(Rm::Reg(reg)) => {
                        self.pop_r11(inst.op16, 0);
                        self.mov(gpr(reg), R11, inst.op16);
                    }
                    Some(Rm::Mem(mut mem)) => {
                        // The address counts from ESP after the pop.
                        if mem.base == Some(ESP) {
                            mem.disp = mem.disp.wrapping_add(size as u32);
                        }
                        let to = self.mem(inst, mem);
                        self.asm.load(R11, HostMem::indexed(R15, R14, 0));
                        self.asm.op(Op { op: 0x89, ..op }, R11, to);
                        self.asm.lea(R14, HostMem::at(R14, size));
                    }
                    None => unreachable!(),
                }
            }
            0x90 => {}
            0x9B | 0x0F77 => self.asm.op_reg(Op::from(inst.op), 0),
            // The operand is memory or a register of the x87.
            0xD8..=0xDF => {
                let rm = self.rm8(inst);
                self.asm.op(op, inst.reg, rm);
            }
            0x91..=0x97 => {
                self.asm.op(Op { op: 0x87, ..op }, EAX, HostRm::Reg(gpr(inst.op as u8 & 7)))
            }
            0x98 | 0x99 | 0x9E | 0x9F | 0xA8 | 0xA9 => self.plain(inst, op),
            0xF5 | 0xF8 | 0xF9 | 0xFC | 0xFD => self.plain(inst, op),
            0x9C => {
                self.asm.bytes(&[0x9C]);
                self.asm.op_reg(0x58, R11);
                self.asm.load(R10, field!(if_bias));
                self.asm.lea(R11, HostMem::indexed(R11, R10, 0));
                self.push(R11, inst.op16);
            }
            0x9D if !inst.op16 => {
                self.pop_r11(false, 0);
                // The flags are about to be replaced, so these may change them.
                self.asm.mov(R10, R11);
                self.asm.op(0x81, 4, HostRm::Reg(R10));
                self.asm.u32(IF);
                self.asm.op(0x81, 5, HostRm::Reg(R10));
                self.asm.u32(IF);
                self.asm.store(field!(if_bias), R10);
                self.asm.op(0x81, 4, HostRm::Reg(R11));
                self.asm.u32(HOST_FLAGS);
                self.asm.op(0x81, 1, HostRm::Reg(R11));
                self.asm.u32(HOST_FIXED);
                self.asm.op_reg(0x50, R11);
                self.asm.bytes(&[0x9D]);
            }
            0xA0..=0xA3 => {
                let moved = [0x8A, 0x8B, 0x88, 0x89][inst.op as usize & 3];
                self.with_reg(inst, Op { op: moved, ..op });
            }
            0xA4..=0xA7 | 0xAA..=0xAF if !inst.addr16 => {
                let esi = matches!(inst.op, 0xA4..=0xA7 | 0xAC | 0xAD);
                let edi = !matches!(inst.op, 0xAC | 0xAD);
                if esi && inst.fs {
                    return unknown(self);
                }
                self.string(inst, op, esi, edi);
            }
            0xB0..=0xBF => {
                let reg = inst.op as u8 & 7;
                let to = if inst.op < 0xB8 { reg } else { gpr(reg) };
                self.asm.op_reg(Op { op: inst.op & 0xF8, ..op }, to);
                self.imm(inst);
            }
            0xC2 | 0xC3 if !inst.op16 => {
                self.pop_r11(false, inst.imm as i32);
                self.jump_r11();
                return Next::End;
            }
            // ENTER without the frames of outer procedures.
            0xC8 if inst.imm2 & 0x1F == 0 && !inst.op16 => {
                self.asm.store(HostMem::indexed(R15, R14, -4), EBP);
                self.asm.lea(EBP, HostMem::at(R14, -4));
                self.asm.lea(R14, HostMem::at(EBP, -(inst.imm as i32)));
            }
            0xC9 if !inst.op16 => {
                self.asm.load(R11, HostMem::indexed(R15, EBP, 0));
                self.asm.lea(R14, HostMem::at(EBP, 4));
                self.asm.mov(EBP, R11);
            }
            0xCC => return self.sys_op(SysOp::Int3, inst.len),
            0xCD => return self.sys_op(SysOp::Int, inst.len),
            0xCE => return self.sys_op(SysOp::Into, inst.len),
            0xF1 => return self.sys_op(SysOp::Int1, inst.len),
            0xD7 => {
                self.asm.op(0x0FB6, R12, HostRm::Reg(RAX));
                let table = Mem { base: Some(EBX), index: None, disp: 0 };
                if inst.fs || inst.addr16 {
                    return unknown(self);
                }
                self.asm.lea(R12, HostMem { index: Some((R12, 0)), ..Self::sum(table, 0) });
                self.asm.op(0x8A, EAX, HostMem::indexed(R15, R12, 0));
            }
            0xE0..=0xE3 if !inst.addr16 && !inst.op16 => {
                // Only with a short distance, so the way out is a jump right behind.
                self.asm.bytes(&[0x67, inst.op as u8, 2, 0xEB, 5]);
                self.jump(inst.target(self.eip));
            }
            0xE4 | 0xE5 | 0xEC | 0xED => return self.sys_op(SysOp::In, inst.len),
            0xE6 | 0xE7 | 0xEE | 0xEF => return self.sys_op(SysOp::Out, inst.len),
            0xE8 if !inst.op16 => {
                self.push_imm(self.eip.wrapping_add(inst.len as u32));
                self.jump(inst.target(self.eip));
                return Next::End;
            }
            0xE9 | 0xEB => {
                self.jump(inst.target(self.eip));
                return Next::End;
            }
            0xF4 => return self.sys_op(SysOp::Hlt, inst.len),
            0xFA => return self.sys_op(SysOp::Cli, inst.len),
            0xFB => return self.sys_op(SysOp::Sti, inst.len),
            0xFF if matches!(inst.reg, 2 | 4) && !inst.op16 => {
                let from = self.rm(inst);
                self.asm.op(0x8B, R11, from);
                if inst.reg == 2 {
                    self.push_imm(self.eip.wrapping_add(inst.len as u32));
                }
                self.jump_r11();
                return Next::End;
            }
            0xFF if inst.reg == 6 => {
                let from = self.rm(inst);
                self.asm.op(Op { op: 0x8B, ..op }, R11, from);
                self.push(R11, inst.op16);
            }
            0x0F00 if inst.reg == 2 => return self.sys_op(SysOp::Lldt, inst.len),
            0x0F00 if inst.reg == 3 => return self.sys_op(SysOp::Ltr, inst.len),
            0x0F01 if inst.reg == 6 => return self.sys_op(SysOp::Lmsw, inst.len),
            // SIDT
            0x0F01 if inst.reg == 1 && inst.mem().is_some() => {
                let HostRm::Mem(to) = self.rm(inst) else { unreachable!() };
                self.asm.op(Op { op16: true, ..0xC7.into() }, 0, to);
                self.asm.imm(self.env.idt_limit as u32, 2);
                self.asm.store_imm(HostMem { disp: to.disp + 2, ..to }, self.env.idt_base);
            }
            0x0F01 if inst.mem().is_some() => {
                let op = match inst.reg {
                    2 => SysOp::Lgdt,
                    3 => SysOp::Lidt,
                    7 => SysOp::Invlpg,
                    _ => SysOp::Other,
                };
                return self.sys_op(op, inst.len);
            }
            0x0F06 => return self.sys_op(SysOp::Clts, inst.len),
            0x0F08 => return self.sys_op(SysOp::Invd, inst.len),
            0x0F09 => return self.sys_op(SysOp::Wbinvd, inst.len),
            0x0F0B => return self.sys_op(SysOp::Ud2, inst.len),
            0x0F20 | 0x0F22 => return self.sys_op(SysOp::MovCr, inst.len),
            0x0F21 | 0x0F23 => return self.sys_op(SysOp::MovDr, inst.len),
            0x0F30 => return self.sys_op(SysOp::Wrmsr, inst.len),
            0x0F31 => {
                self.asm.store_imm(field!(eip), self.eip.wrapping_add(inst.len as u32));
                self.leave(REASON_RDTSC);
                return Next::End;
            }
            0x0F32 => return self.sys_op(SysOp::Rdmsr, inst.len),
            0x0F33 => return self.sys_op(SysOp::Rdpmc, inst.len),
            0x0FA2 => return self.sys_op(SysOp::Cpuid, inst.len),
            // Prefetches and the long no-operations.
            0x0F0D | 0x0F18..=0x0F1F => {}
            0x0F40..=0x0F4F | 0x0FA3..=0x0FA5 | 0x0FAB..=0x0FAD | 0x0FAF | 0x0FB3 | 0x0FBB => {
                self.with_reg(inst, op)
            }
            0x0FBC | 0x0FBD | 0x0FB0 | 0x0FB1 | 0x0FB6 | 0x0FB7 | 0x0FBE | 0x0FBF => self.with_reg(inst, op),
            0x0FC0 | 0x0FC1 => self.with_reg(inst, op),
            0x0F90..=0x0F9F => {
                let to = self.rm8(inst);
                self.asm.op(Op { op16: false, ..op }, 0, to);
            }
            0x0FBA if inst.reg >= 4 => self.with_ext(inst, op),
            0x0FC7 if inst.reg == 1 && inst.mem().is_some() => self.with_ext(inst, op),
            0x0FC8..=0x0FCF => {
                self.asm.op_reg(Op { op: 0x0FC8, ..op }, gpr(inst.op as u8 & 7))
            }
            0x0F10..=0x0FFF => return self.vector(inst, op),
            _ => return unknown(self),
        }
        Next::Inst
    }

    /// MMX and SSE. An operand size prefix or F2 makes them SSE2, which the Xbox does not have.
    fn vector(&mut self, inst: &Inst, op: Op) -> Next {
        let op = Op { rep: inst.rep, ..op };
        // Which of the two operands are general registers.
        let (reg, rm) = match (inst.op, inst.rep) {
            (0x0F10 | 0x0F11 | 0x0F51..=0x0F53 | 0x0F58 | 0x0F59 | 0x0F5C..=0x0F5F | 0x0FC2, 0xF3) => (false, false),
            (0x0F2A, 0xF3) => (false, true),
            (0x0F2C | 0x0F2D, 0xF3) => (true, false),
            (0x0F10..=0x0F17 | 0x0F28..=0x0F2F | 0x0F51..=0x0F59 | 0x0F5C..=0x0F5F, 0) => (false, false),
            (0x0F60..=0x0F6B | 0x0F6F..=0x0F76 | 0x0F7F | 0x0FC2 | 0x0FC6, 0) => (false, false),
            (0x0F6E | 0x0F7E | 0x0FC4, 0) => (false, true),
            (0x0F50 | 0x0FC5 | 0x0FD7, 0) => (true, false),
            (0x0FD1..=0x0FD3 | 0x0FD5 | 0x0FD8..=0x0FE5 | 0x0FE7..=0x0FEF, 0) => (false, false),
            (0x0FF1..=0x0FF3 | 0x0FF5 | 0x0FF6 | 0x0FF8..=0x0FFA | 0x0FFC..=0x0FFE, 0) => (false, false),
            // MASKMOVQ stores to where EDI points.
            (0x0FF7, 0) if !inst.addr16 && !inst.fs && !inst.op16 => {
                let Some(Rm::Reg(mask)) = inst.rm else { return self.sys_op(SysOp::Other, inst.len) };
                self.asm.op(wide(0x8D), EDI, HostMem::indexed(EDI, R15, 0));
                self.site(Fix::Pointers { esi: false, edi: true });
                self.asm.op(op, inst.reg, HostRm::Reg(mask));
                self.site(Fix::None);
                self.asm.op(wide(0x8B), R11, field!(minus_membase));
                self.asm.lea(EDI, HostMem::indexed(EDI, R11, 0));
                return Next::Inst;
            }
            // FXSAVE, FXRSTOR, LDMXCSR, STMXCSR, and SFENCE among the registers.
            (0x0FAE, 0) if (inst.reg < 4) == inst.mem().is_some() && matches!(inst.reg, 0..=3 | 7) => (false, false),
            _ => return self.sys_op(SysOp::Other, inst.len),
        };
        if inst.op16 {
            return self.sys_op(SysOp::Other, inst.len);
        }
        let from = if rm { self.rm(inst) } else { self.rm8(inst) };
        self.asm.op(op, if reg { gpr(inst.reg) } else { inst.reg }, from);
        self.imm(inst);
        Next::Inst
    }

    /// The opcode as it stands, with an immediate.
    fn plain(&mut self, inst: &Inst, op: Op) {
        self.asm.op_reg(op, 0);
        self.imm(inst);
    }

    /// ModRM's middle field belongs to the opcode.
    fn with_ext(&mut self, inst: &Inst, op: Op) {
        let byte = matches!(op.op, 0x80 | 0xC0 | 0xC6 | 0xD0 | 0xD2 | 0xF6 | 0xFE);
        let rm = if byte { self.rm8(inst) } else { self.rm(inst) };
        self.asm.op(op, inst.reg, rm);
        self.imm(inst);
    }

    /// ModRM's middle field is a register.
    fn with_reg(&mut self, inst: &Inst, op: Op) {
        // The operand of the ModRM byte is a byte, and the register too.
        let extends = matches!(op.op, 0x0FB6 | 0x0FBE);
        let bytes = matches!(op.op, 0x00..=0x3F | 0x84..=0x8B | 0x0FB0 | 0x0FC0) && op.op & 1 == 0;
        if extends {
            match inst.rm {
                Some(Rm::Reg(from)) if from >= 4 && inst.reg == ESP => {
                    self.swap_bytes(from - 4);
                    self.asm.op(op, R14, HostRm::Reg(from - 4));
                    self.swap_bytes(from - 4);
                }
                _ => {
                    let rm = self.rm8(inst);
                    self.asm.op(op, gpr(inst.reg), rm);
                }
            }
        } else if !bytes {
            let rm = self.rm(inst);
            self.asm.op(op, gpr(inst.reg), rm);
            self.imm(inst);
        } else if let (Some(Rm::Mem(mem)), 4..) = (inst.rm, inst.reg) {
            let low = inst.reg - 4;
            // The address comes first: it may use the register.
            let uses_it = mem.base == Some(low);
            let rm = self.mem_or_r12(inst, mem, uses_it);
            self.swap_bytes(low);
            if op.op == 0x0FB0 {
                // CMPXCHG also uses AL, which has to be itself.
                self.asm.mov(R11, low);
                self.swap_bytes(low);
                self.asm.op(op, R11, rm);
                return;
            }
            self.site(Fix::Swapped(low));
            self.asm.op(op, low, rm);
            self.site(Fix::None);
            self.swap_bytes(low);
        } else {
            let rm = self.rm8(inst);
            self.asm.op(op, inst.reg, rm);
        }
    }

    fn jump_if(&mut self, condition: u8, target: u32) {
        let at = self.asm.jcc_later(condition);
        match (self.env.known)(target) {
            Some(code) => {
                let distance = code as i64 - (self.asm.base + at + 4) as i64;
                self.asm.code[at..at + 4].copy_from_slice(&(distance as i32).to_le_bytes());
            }
            None => self.links.push(Link { at, target }),
        }
    }

    fn string(&mut self, inst: &Inst, op: Op, esi: bool, edi: bool) {
        for reg in [(esi, ESI), (edi, EDI)].into_iter().filter(|used| used.0).map(|used| used.1) {
            self.asm.op(wide(0x8D), reg, HostMem::indexed(reg, R15, 0));
        }
        self.site(Fix::Pointers { esi, edi });
        self.asm.op_reg(Op { rep: inst.rep, ..op }, 0);
        self.site(Fix::None);
        self.asm.op(wide(0x8B), R11, field!(minus_membase));
        for reg in [(esi, ESI), (edi, EDI)].into_iter().filter(|used| used.0).map(|used| used.1) {
            self.asm.lea(reg, HostMem::indexed(reg, R11, 0));
        }
    }
}

/// What the guest reads from ES, CS, SS, DS, FS and GS.
pub const SELECTORS: [u32; 6] = [0x10, 0x08, 0x10, 0x10, 0x20, 0];

fn lockable(inst: &Inst) -> bool {
    inst.mem().is_some()
        && match inst.op {
            0x00..=0x37 => inst.op & 7 < 2,
            0x80..=0x83 => inst.reg != 7,
            0x86 | 0x87 | 0x0FAB | 0x0FB3 | 0x0FBB | 0x0FB0 | 0x0FB1 | 0x0FC0 | 0x0FC1 | 0x0FC7 => true,
            0xF6 | 0xF7 => matches!(inst.reg, 2 | 3),
            0xFE | 0xFF => inst.reg < 2,
            0x0FBA => inst.reg > 4,
            _ => false,
        }
}
