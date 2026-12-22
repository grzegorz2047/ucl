//! A register page whose writes are served one by one.
//!
//! Microsoft's emulator stores `1 << n` into the kick, lock and clear banks with plain moves,
//! several contexts of one bank word in a row. Read back from memory later, only the last of
//! them is left, and nothing tells a kick followed by a lock from the reverse. The title gets
//! a read-only view instead: each store faults, is decoded here and served before the title's
//! next instruction, as the hardware registers do. Reads do not fault.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};

use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, SetLastError, EXCEPTION_ACCESS_VIOLATION, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, VirtualProtect, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READONLY, PAGE_READWRITE,
};

pub(super) const PAGE: usize = 4096;

/// Called on the writing thread with the register's byte offset and the value.
pub(super) type Serve = Box<dyn Fn(&Registers, usize, u32) + Send + Sync>;

/// The page's two views: the title's, read-only, and the one the registers are updated through.
pub(super) struct Registers {
    title: usize,
    own: usize,
}

impl Registers {
    pub(super) fn word(&self, offset: usize) -> &AtomicU32 {
        assert!(offset < PAGE && offset % 4 == 0);
        // Both views stay mapped until the last owner is gone.
        unsafe { &*((self.own + offset) as *const AtomicU32) }
    }

    pub(super) fn title_address(&self) -> usize { self.title }
}

impl Drop for Registers {
    fn drop(&mut self) {
        for view in [self.title, self.own] {
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut c_void }) };
        }
    }
}

struct Live {
    registers: Registers,
    serve: Serve,
}

static LIVE: Mutex<Vec<Arc<Live>>> = Mutex::new(Vec::new());
/// Pages in `LIVE`. The handler sees every access fault of the process and leaves here if none.
static PAGES: AtomicUsize = AtomicUsize::new(0);

pub(super) struct Page(Arc<Live>);

impl Page {
    pub(super) fn new(serve: Serve) -> Option<Self> {
        static HANDLER: Once = Once::new();
        HANDLER.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(handler));
        });
        let registers = unsafe { map()? };
        let live = Arc::new(Live { registers, serve });
        LIVE.lock().unwrap().push(live.clone());
        PAGES.fetch_add(1, Ordering::Release);
        Some(Self(live))
    }

    pub(super) fn registers(&self) -> &Registers { &self.0.registers }
}

impl Drop for Page {
    fn drop(&mut self) {
        LIVE.lock().unwrap().retain(|l| !Arc::ptr_eq(l, &self.0));
        PAGES.fetch_sub(1, Ordering::Release);
    }
}

unsafe fn map() -> Option<Registers> {
    let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, PAGE as u32, std::ptr::null());
    if section.is_null() {
        return None;
    }
    let views = [(); 2].map(|_| MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE).Value as usize);
    CloseHandle(section);
    // From here on dropping the pair unmaps whatever was mapped.
    let registers = Registers { title: views[0], own: views[1] };
    let mut old = 0;
    (views.iter().all(|&v| v != 0) && VirtualProtect(views[0] as *const c_void, PAGE, PAGE_READONLY, &mut old) != 0).then_some(registers)
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const SEARCH: i32 = 0;
    const CONTINUE: i32 = -1;
    if PAGES.load(Ordering::Acquire) == 0 {
        return SEARCH;
    }
    let (record, context) = (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord);
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 || record.ExceptionInformation[0] != 1 {
        return SEARCH;
    }
    let address = record.ExceptionInformation[1];
    let Some(live) = LIVE.lock().unwrap().iter().find(|l| l.registers.title == address & !(PAGE - 1)).cloned() else {
        return SEARCH;
    };
    let error = GetLastError();
    match store(context.Rip as *const u8).filter(|_| address % 4 == 0) {
        Some((length, value)) => {
            let value = match value {
                Value::Register(n) => general(context, n) as u32,
                Value::Immediate(v) => v,
            };
            with_default_rounding(|| (live.serve)(&live.registers, address % PAGE, value));
            context.Rip += length as u64;
        }
        None => {
            // Better plain memory, as before, than a title that cannot go on.
            crate::xlog_warn!("acphal: unknown store at {:#x} into the XMA registers; they are not served any more", context.Rip);
            let mut old = 0;
            VirtualProtect(live.registers.title as *const c_void, PAGE, PAGE_READWRITE, &mut old);
        }
    }
    SetLastError(error);
    CONTINUE
}

/// The handler runs with the title's floating-point modes. The decoder expects the default ones.
fn with_default_rounding(f: impl FnOnce()) {
    let (mut title, default) = (0u32, 0x1f80u32);
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut title, options(nostack, preserves_flags));
        std::arch::asm!("ldmxcsr [{}]", in(reg) &default, options(nostack, preserves_flags, readonly));
    }
    f();
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &title, options(nostack, preserves_flags, readonly)) };
}

fn general(c: &CONTEXT, n: u8) -> u64 {
    [c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15][n as usize & 15]
}

#[derive(Debug, PartialEq, Eq)]
enum Value { Register(u8), Immediate(u32) }

/// A 32-bit store to memory, `mov [m], r32` or `mov [m], imm32`: its length and what it stores.
/// Reads no byte beyond the instruction, which the CPU has just fetched.
unsafe fn store(code: *const u8) -> Option<(usize, Value)> {
    let mut at = 0;
    let mut next = || {
        let b = code.add(at).read();
        at += 1;
        b
    };
    let mut opcode = next();
    let mut rex = 0;
    if opcode & 0xf0 == 0x40 {
        rex = opcode;
        opcode = next();
    }
    if rex & 8 != 0 || !matches!(opcode, 0x89 | 0xc7) {
        return None;
    }
    let modrm = next();
    let (mode, register, base) = (modrm >> 6, modrm >> 3 & 7, modrm & 7);
    if mode == 3 || opcode == 0xc7 && register != 0 {
        return None;
    }
    let base = if base == 4 { next() & 7 } else { base };
    let displacement = match mode {
        1 => 1,
        2 => 4,
        _ if base == 5 => 4,
        _ => 0,
    };
    for _ in 0..displacement {
        next();
    }
    let value = if opcode == 0x89 {
        Value::Register(register | (rex & 4) << 1)
    } else {
        Value::Immediate(u32::from_le_bytes([next(), next(), next(), next()]))
    };
    Some((at, value))
}

#[cfg(test)]
mod tests;
