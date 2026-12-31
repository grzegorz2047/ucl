//! Instructions whose operand is not memory but a register of a device.

use crate::decode::{Inst, EAX, ECX, EDI, ESI, ESP};
use crate::frame::{Frame, DF};

/// What became of an access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Done,
    /// No device is there.
    Memory,
    /// The device cannot take the value yet: the guest shall come back with the same instruction.
    Again,
}

/// Reads or writes `len` bytes, four at most, of the device at an address.
pub type Device<'a> = dyn FnMut(u32, u8, bool, &mut u32) -> Access + 'a;

/// How an instruction uses its operand in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Operand {
    pub len: u8,
    pub read: bool,
    pub written: bool,
}

/// `None`: not in memory, or nothing that a program does with a device.
pub fn operand(inst: &Inst) -> Option<Operand> {
    inst.mem()?;
    let full = if inst.op16 { 2 } else { 4 };
    let by_op = if inst.op & 1 == 0 { 1 } else { full };
    let read = |len| Some(Operand { len, read: true, written: false });
    let written = |len| Some(Operand { len, read: false, written: true });
    let both = |len| Some(Operand { len, read: true, written: true });
    match (inst.op, inst.reg) {
        (0x38 | 0x39, _) => read(by_op),
        (0x00..=0x3F, _) if inst.op & 7 < 2 => both(by_op),
        (0x00..=0x3F, _) if inst.op & 7 < 4 => read(by_op),
        (0x69 | 0x6B, _) => read(full),
        (0x80..=0x83, 7) => read(by_op),
        (0x80..=0x83, _) => both(by_op),
        (0x84 | 0x85 | 0x8A | 0x8B | 0xA0 | 0xA1, _) => read(by_op),
        (0x86 | 0x87, _) => both(by_op),
        (0x88 | 0x89 | 0xA2 | 0xA3, _) | (0xC6 | 0xC7, 0) => written(by_op),
        (0x8F, 0) => written(full),
        (0xC0 | 0xC1 | 0xD0..=0xD3, _) => both(by_op),
        (0xF6 | 0xF7, 2 | 3) | (0xFE | 0xFF, 0 | 1) => both(by_op),
        (0xF6 | 0xF7, _) => read(by_op),
        (0xFF, 6) => read(full),
        // The x87's.
        (0xD8 | 0xDA, _) | (0xD9 | 0xDB, 0) => read(4),
        (0xD9 | 0xDB, 2 | 3) => written(4),
        (0xDC, _) | (0xDD, 0) | (0xDF, 5) => read(8),
        (0xDD, 2 | 3) | (0xDF, 7) => written(8),
        (0xDE, _) | (0xDF, 0) | (0xD9, 5) => read(2),
        (0xDF, 2 | 3) | (0xD9 | 0xDD, 7) => written(2),
        (0xDB, 5) | (0xDF, 4) => read(10),
        (0xDB, 7) | (0xDF, 6) => written(10),
        (0x0F40..=0x0F4F | 0x0FAF | 0x0FBC | 0x0FBD, _) | (0x0FBA, 4) => read(full),
        (0x0F90..=0x0F9F, _) => written(1),
        (0x0FA4 | 0x0FA5 | 0x0FAC | 0x0FAD, _) | (0x0FBA, 5..) => both(full),
        (0x0FB0 | 0x0FB1 | 0x0FC0 | 0x0FC1, _) => both(by_op),
        (0x0FB6 | 0x0FBE, _) => read(1),
        (0x0FB7 | 0x0FBF, _) => read(2),
        (0x0FC7, 1) => both(8),
        _ if inst.op16 => None,
        // SSE on one number,
        (0x0F11, _) if inst.rep == 0xF3 => written(4),
        (0x0F10 | 0x0F2A | 0x0F2C | 0x0F2D | 0x0F51..=0x0F5F | 0x0FC2, _) if inst.rep == 0xF3 => read(4),
        _ if inst.rep != 0 => None,
        // on four or two,
        (0x0F11 | 0x0F29 | 0x0F2B, _) => written(16),
        (0x0F13 | 0x0F17, _) => written(8),
        (0x0F12 | 0x0F16 | 0x0F2A | 0x0F2C | 0x0F2D, _) => read(8),
        (0x0F2E | 0x0F2F, _) => read(4),
        (0x0F10 | 0x0F14 | 0x0F15 | 0x0F28 | 0x0F51..=0x0F5F | 0x0FC2 | 0x0FC6, _) => read(16),
        // and MMX.
        (0x0F7E, _) => written(4),
        (0x0F7F | 0x0FE7, _) => written(8),
        (0x0F60..=0x0F62 | 0x0F6E, _) => read(4),
        (0x0FC4, _) => read(2),
        (0x0F63..=0x0F6B | 0x0F6F | 0x0F74..=0x0F76 | 0x0FD1..=0x0FFE, _) => read(8),
        _ => None,
    }
}

/// Where the instruction's operand is.
pub fn address(frame: &Frame, inst: &Inst, fs_base: u32) -> Option<u32> {
    let mem = inst.mem()?;
    let mut address = mem.disp;
    if let Some(base) = mem.base {
        address = address.wrapping_add(frame.gpr(base));
        // POP counts from ESP as it is afterwards.
        if inst.op == 0x8F && base == ESP {
            address = address.wrapping_add(if inst.op16 { 2 } else { 4 });
        }
    }
    if let Some((index, shift)) = mem.index {
        address = address.wrapping_add(frame.gpr(index) << shift);
    }
    if inst.addr16 {
        address &= 0xFFFF;
    }
    Some(if inst.fs { address.wrapping_add(fs_base) } else { address })
}

/// All of `bytes`, up to the first access that is not done.
pub fn access(device: &mut Device, at: u32, bytes: &mut [u8], store: bool) -> Access {
    for (n, part) in bytes.chunks_mut(4).enumerate() {
        let mut value = [0; 4];
        if store {
            value[..part.len()].copy_from_slice(part);
        }
        let mut value = u32::from_le_bytes(value);
        match device(at.wrapping_add(4 * n as u32), part.len() as u8, store, &mut value) {
            Access::Done if store => {}
            Access::Done => part.copy_from_slice(&value.to_le_bytes()[..part.len()]),
            other => return other,
        }
    }
    Access::Done
}

/// MOVS, STOS or LODS, with a segment that is flat.
pub fn is_string(inst: &Inst) -> bool {
    matches!(inst.op, 0xA4 | 0xA5 | 0xAA..=0xAD) && !inst.addr16 && !(inst.fs && !matches!(inst.op, 0xAA | 0xAB))
}

/// Between two looks at the interrupts.
const MOST_ELEMENTS: usize = 256;

/// Carries out an instruction for which [`is_string`], as long as one side is the device. `false`:
/// not even once. EIP moves on when the count is through.
///
/// # Safety
/// What is not the device's has to be memory of the guest.
pub unsafe fn string(frame: &mut Frame, inst: &Inst, membase: *mut u8, device: &mut Device) -> bool {
    let len = match inst.op & 1 {
        0 => 1,
        _ if inst.op16 => 2,
        _ => 4usize,
    };
    let step = if frame.eflags() & DF != 0 { (len as u32).wrapping_neg() } else { len as u32 };
    let (loads, stores) = (!matches!(inst.op, 0xAA | 0xAB), !matches!(inst.op, 0xAC | 0xAD));
    let next = frame.eip().wrapping_add(inst.len as u32);
    let mut any = false;
    for _ in 0..MOST_ELEMENTS {
        if inst.rep != 0 && frame.gpr(ECX) == 0 {
            frame.set_eip(next);
            return true;
        }
        let mut value = frame.gpr(EAX).to_le_bytes();
        let value = &mut value[..len];
        let mut touched = false;
        if loads {
            let from = frame.gpr(ESI);
            match access(device, from, value, false) {
                Access::Done => touched = true,
                Access::Memory => {
                    value.copy_from_slice(std::slice::from_raw_parts(membase.add(from as usize), len));
                }
                Access::Again => return true,
            }
        }
        if stores {
            let to = frame.gpr(EDI);
            match access(device, to, value, true) {
                Access::Done => {}
                Access::Memory if touched => {
                    std::ptr::copy_nonoverlapping(value.as_ptr(), membase.add(to as usize), len);
                }
                Access::Memory => return any,
                Access::Again => return true,
            }
            frame.set_gpr(EDI, to.wrapping_add(step));
        } else if !touched {
            return any;
        } else {
            let mut eax = frame.gpr(EAX).to_le_bytes();
            eax[..len].copy_from_slice(value);
            frame.set_gpr(EAX, u32::from_le_bytes(eax));
        }
        if loads {
            frame.set_gpr(ESI, frame.gpr(ESI).wrapping_add(step));
        }
        if inst.rep == 0 {
            frame.set_eip(next);
            return true;
        }
        frame.set_gpr(ECX, frame.gpr(ECX).wrapping_sub(1));
        any = true;
    }
    true
}
