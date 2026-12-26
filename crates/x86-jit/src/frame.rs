//! The guest's registers while it does not run, and what the translated code keeps beside them.

use crate::decode::{EAX, EBP, EBX, ECX, EDI, ESI, ESP};

pub const EDX: u8 = 2;

pub const CF: u32 = 1;
pub const PF: u32 = 1 << 2;
pub const AF: u32 = 1 << 4;
pub const ZF: u32 = 1 << 6;
pub const SF: u32 = 1 << 7;
pub const IF: u32 = 1 << 9;
pub const DF: u32 = 1 << 10;
pub const OF: u32 = 1 << 11;
pub const ID: u32 = 1 << 21;
/// The flags of the guest that are also the processor's while it runs. The others would act on this
/// process: AC and TF raise exceptions, and IF is only what the guest believes.
pub const HOST_FLAGS: u32 = CF | PF | AF | ZF | SF | DF | OF | ID;
/// Bit 1 is always set; so is IF in user mode.
pub const HOST_FIXED: u32 = 1 << 1 | IF;

/// Where an indirect jump finds its translation, by the low 16 bits of the address.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slot {
    /// The address, inverted: the translated code compares without a subtraction, which would change
    /// the guest's flags.
    pub not_tag: u32,
    pub code: u32,
}

pub const SLOTS: usize = 1 << 16;

/// The translated code addresses the fields by their offsets.
#[repr(C, align(16))]
pub struct Frame {
    pub(crate) regs: [u64; 8],
    pub(crate) eip: u64,
    /// `HOST_FLAGS` and `HOST_FIXED`.
    pub(crate) eflags: u64,
    /// Added to flags with IF set gives them with the guest's IF: 0, or -0x200 when it is clear.
    pub(crate) if_bias: u32,
    /// Set from any thread; the guest looks at it at the start of each block.
    pub(crate) interrupt: std::sync::atomic::AtomicU32,
    pub(crate) reason: u32,
    pub(crate) link: u32,
    pub(crate) mxcsr: u32,
    pub(crate) host_mxcsr: u32,
    pub(crate) host_rsp: u64,
    pub(crate) membase: u64,
    pub(crate) minus_membase: u64,
    pub(crate) code_base: u64,
    pub(crate) bypass: Option<u32>,
    pub(crate) xmm: [u128; 8],
    pub(crate) slots: [Slot; SLOTS],
}

impl Frame {
    pub(crate) fn new(membase: u64, code_base: u64) -> Box<Self> {
        // Not through the stack: the table is half a megabyte.
        let mut frame = unsafe { Box::<Self>::new_zeroed().assume_init() };
        frame.eflags = HOST_FIXED as u64;
        frame.mxcsr = 0x1F80;
        frame.membase = membase;
        frame.minus_membase = membase.wrapping_neg();
        frame.code_base = code_base;
        frame.bypass = None;
        frame.clear_slots();
        frame
    }

    pub(crate) fn clear_slots(&mut self) {
        for (n, slot) in self.slots.iter_mut().enumerate() {
            *slot = Self::empty_slot(n);
        }
    }

    /// Holds an address that belongs into another slot.
    pub(crate) fn empty_slot(n: usize) -> Slot {
        Slot { not_tag: !(n as u32 ^ 1), code: 0 }
    }

    pub fn gpr(&self, reg: u8) -> u32 {
        self.regs[reg as usize] as u32
    }

    pub fn set_gpr(&mut self, reg: u8, value: u32) {
        self.regs[reg as usize] = value as u64;
    }

    pub fn eip(&self) -> u32 {
        self.eip as u32
    }

    pub fn set_eip(&mut self, eip: u32) {
        self.eip = eip as u64;
    }

    pub fn eflags(&self) -> u32 {
        (self.eflags as u32).wrapping_add(self.if_bias)
    }

    pub fn set_eflags(&mut self, eflags: u32) {
        self.eflags = (eflags & HOST_FLAGS | HOST_FIXED) as u64;
        self.set_interrupts_enabled(eflags & IF != 0);
    }

    pub fn interrupts_enabled(&self) -> bool {
        self.if_bias == 0
    }

    pub fn set_interrupts_enabled(&mut self, on: bool) {
        self.if_bias = if on { 0 } else { IF.wrapping_neg() };
    }

    /// The request that led to [`SysOp::Interrupt`](crate::SysOp::Interrupt) was taken.
    pub fn clear_interrupt(&mut self) {
        *self.interrupt.get_mut() = 0;
    }

    /// Runs the hooked instruction at EIP this once.
    pub fn bypass_hook(&mut self) {
        self.bypass = Some(self.eip());
    }

    fn flag(&mut self, flag: u32, on: bool) {
        self.eflags = self.eflags & !(flag as u64) | if on { flag as u64 } else { 0 };
    }

    fn flags_of_al(&mut self) {
        let al = self.gpr(EAX) as u8;
        self.flag(SF, al & 0x80 != 0);
        self.flag(ZF, al == 0);
        self.flag(PF, al.count_ones().is_multiple_of(2));
    }

    fn set_ax(&mut self, al: u8, ah: u8) {
        let eax = self.gpr(EAX) & 0xFFFF_0000 | (ah as u32) << 8 | al as u32;
        self.set_gpr(EAX, eax);
    }

    /// The instructions on registers that 64-bit mode no longer has. `false`: a division by zero.
    pub(crate) fn emulate(&mut self, op: u8, imm: u8) -> bool {
        let [al, ah, ..] = self.gpr(EAX).to_le_bytes();
        let (cf, af) = (self.eflags as u32 & CF != 0, self.eflags as u32 & AF != 0);
        match op {
            // DAA, DAS
            0x27 | 0x2F => {
                let low = al & 0xF > 9 || af;
                let high = al > 0x99 || cf;
                let by = low as u8 * 6 + high as u8 * 0x60;
                let new = if op == 0x27 { al.wrapping_add(by) } else { al.wrapping_sub(by) };
                // DAS also borrows when only the low digit goes below zero.
                let borrow = op == 0x2F && low && al < 6;
                self.set_ax(new, ah);
                self.flags_of_al();
                self.flag(AF, low);
                self.flag(CF, high || borrow);
            }
            // AAA, AAS
            0x37 | 0x3F => {
                let adjust = al & 0xF > 9 || af;
                let ax = al as u16 | (ah as u16) << 8;
                let ax = match (adjust, op) {
                    (false, _) => ax,
                    (true, 0x37) => ax.wrapping_add(0x106),
                    (true, _) => ax.wrapping_sub(0x106),
                };
                self.set_ax(ax as u8 & 0xF, (ax >> 8) as u8);
                self.flag(AF, adjust);
                self.flag(CF, adjust);
            }
            // AAM, AAD
            0xD4 if imm == 0 => return false,
            0xD4 => {
                self.set_ax(al % imm, al / imm);
                self.flags_of_al();
            }
            0xD5 => {
                self.set_ax(al.wrapping_add(ah.wrapping_mul(imm)), 0);
                self.flags_of_al();
            }
            // SALC
            0xD6 => self.set_ax(if cf { 0xFF } else { 0 }, ah),
            _ => unreachable!("{op:02x} is not emulated"),
        }
        true
    }
}

impl std::fmt::Debug for Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (name, reg) in [
            ("eax", EAX), ("ebx", EBX), ("ecx", ECX), ("edx", EDX),
            ("esi", ESI), ("edi", EDI), ("ebp", EBP), ("esp", ESP),
        ] {
            write!(f, "{name}={:08x} ", self.gpr(reg))?;
        }
        write!(f, "eip={:08x} efl={:08x}", self.eip(), self.eflags())
    }
}
