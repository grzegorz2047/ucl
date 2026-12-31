//! Runs the 32-bit code of the original Xbox on an x64 processor.
//!
//! Both know the same instructions, so a translation is mostly the same instruction with other
//! registers and with the guest's memory at another address. The code is translated block by block as
//! it is reached. What only the kernel may do comes back through [`Config::sys_op`], with the guest
//! stopped at the instruction.
//!
//! The interface follows `native/cpu/cpu.h` of hakuX (<https://github.com/ZiZc3/XPSemu>,
//! GPL-3.0-or-later), where the ARM64 translator FEX stands behind it.

#[cfg(not(target_arch = "x86_64"))]
compile_error!("the translation is x64 code");

mod decode;
mod device;
mod emit;
mod frame;
mod os;
mod run;
mod translate;

pub use decode::{EAX, EBP, EBX, ECX, EDI, ESI, ESP};
pub use device::Access;
pub use frame::{host_ticks, Context, Frame, Fx, EDX};
pub use run::{Config, Cpu, Interrupter, Unhandled};

/// What the guest cannot do on its own. The numbers are those of hakuX's `NcSysOp`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysOp {
    In = 1,
    Out,
    Ins,
    Outs,
    Cli,
    Sti,
    Hlt,
    Int,
    Into,
    Int1,
    Int3,
    Ud2,
    Rdmsr,
    Wrmsr,
    Rdpmc,
    Wbinvd,
    Invd,
    Invlpg,
    Clts,
    MovCr,
    MovDr,
    Lgdt,
    Lidt,
    Lldt,
    Ltr,
    Lmsw,
    Cpuid,
    /// Anything else that is not translated.
    Other,
    /// No instruction: an [`Interrupter`] asked for it. EIP is where the guest goes on.
    Interrupt,
    /// No instruction: EIP is an address that [`Config::hooked`] named. The guest goes on at EIP;
    /// to run what is there, call [`Frame::bypass_hook`].
    Hook,
}

impl SysOp {
    fn from_number(number: u8) -> Self {
        assert!((Self::In as u8..=Self::Hook as u8).contains(&number));
        // The numbers have no gap.
        unsafe { std::mem::transmute(number as u32) }
    }
}
