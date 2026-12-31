//! Memory for the guest, and the same code run by the processor itself in its 32-bit mode.
#![allow(dead_code)]

use std::ffi::c_void;

use x86_jit::{Config, Context, Cpu, Frame, Fx, SysOp};

/// Where the guest's code and data lie. The processor's own run has them at the same address.
pub const CODE: u32 = 0x1000_0000;
pub const DATA: u32 = CODE + 0x1_0000;
pub const LEN: usize = 0x2_0000;
pub const STACK: u32 = DATA + 0x8000;
pub const FS: u32 = DATA + 0xC000;

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    }

    pub unsafe fn reserve(len: usize) -> *mut u8 {
        VirtualAlloc(std::ptr::null_mut(), len, 0x2000, 1).cast()
    }

    pub unsafe fn commit(at: *mut u8, len: usize) {
        assert!(!VirtualAlloc(at.cast(), len, 0x1000, 0x40).is_null());
    }

    pub unsafe fn low(at: usize, len: usize) -> bool {
        VirtualAlloc(at as *mut c_void, len, 0x3000, 0x40) as usize == at
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use std::ffi::c_void;

    extern "C" {
        fn mmap(address: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn mprotect(address: *mut c_void, len: usize, prot: i32) -> i32;
    }

    pub unsafe fn reserve(len: usize) -> *mut u8 {
        let at = mmap(std::ptr::null_mut(), len, 0, 0x4022, -1, 0);
        assert_ne!(at as isize, -1);
        at.cast()
    }

    pub unsafe fn commit(at: *mut u8, len: usize) {
        assert_eq!(mprotect(at.cast(), len, 3), 0);
    }

    pub unsafe fn low(at: usize, len: usize) -> bool {
        // MAP_FIXED_NOREPLACE
        mmap(at as *mut c_void, len, 7, 0x10_0022, -1, 0) as usize == at
    }
}

/// Calls `handler` with the context of each fault on this thread. `true`: go on.
#[cfg(windows)]
pub fn on_fault(handler: Box<OnFault>) {
    use std::sync::Once;

    #[link(name = "kernel32")]
    extern "system" {
        fn AddVectoredExceptionHandler(first: u32, handler: unsafe extern "system" fn(*const Pointers) -> i32) -> usize;
    }

    #[repr(C)]
    struct Pointers {
        record: *const u32,
        context: *mut c_void,
    }

    unsafe extern "system" fn on_exception(pointers: *const Pointers) -> i32 {
        const ACCESS_VIOLATION: u32 = 0xC000_0005;
        -((*(*pointers).record == ACCESS_VIOLATION && call_handler((*pointers).context)) as i32)
    }

    static ONCE: Once = Once::new();
    ONCE.call_once(|| assert_ne!(unsafe { AddVectoredExceptionHandler(1, on_exception) }, 0));
    HANDLER.set(Some(handler));
}

#[cfg(target_os = "linux")]
pub fn on_fault(handler: Box<OnFault>) {
    extern "C" {
        fn sigaction(signal: i32, new: *const Action, old: *mut Action) -> i32;
        fn abort() -> !;
    }

    #[repr(C)]
    struct Action {
        handler: unsafe extern "C" fn(i32, *mut c_void, *mut c_void),
        mask: [u64; 16],
        flags: i32,
        restorer: usize,
    }

    unsafe extern "C" fn on_signal(_: i32, _: *mut c_void, context: *mut c_void) {
        if !call_handler(context) {
            abort();
        }
    }

    // SA_SIGINFO | SA_ONSTACK, for SIGSEGV
    let action = Action { handler: on_signal, mask: [0; 16], flags: 0x0800_0004, restorer: 0 };
    assert_eq!(unsafe { sigaction(11, &action, std::ptr::null_mut()) }, 0);
    HANDLER.set(Some(handler));
}

type OnFault = dyn FnMut(*mut c_void) -> bool;

thread_local! {
    static HANDLER: std::cell::Cell<Option<Box<OnFault>>> = const { std::cell::Cell::new(None) };
}

fn call_handler(context: *mut c_void) -> bool {
    let Some(mut handler) = HANDLER.take() else { return false };
    let go_on = handler(context);
    HANDLER.set(Some(handler));
    go_on
}

/// Stops the run of a [`Guest`].
pub const HLT: u8 = 0xF4;

pub struct Guest {
    pub cpu: Cpu,
    pub base: *mut u8,
    /// What `sys_op` was called with.
    pub calls: Box<Calls>,
}

type OnCall = dyn FnMut(&mut Frame, SysOp, u32) -> bool;

#[derive(Default)]
pub struct Calls {
    pub seen: Vec<(SysOp, u32, u32)>,
    pub hooks: Vec<u32>,
    pub on_call: Option<Box<OnCall>>,
}

unsafe extern "C" fn sys_op(opaque: *mut c_void, frame: *mut Frame, op: SysOp, len: u32) -> bool {
    let calls = &mut *opaque.cast::<Calls>();
    let frame = &mut *frame;
    calls.seen.push((op, frame.eip(), len));
    match &mut calls.on_call {
        Some(on_call) => on_call(frame, op, len),
        None => {
            frame.set_eip(frame.eip() + len);
            false
        }
    }
}

unsafe extern "C" fn hooked(opaque: *mut c_void, eip: u32) -> bool {
    (*opaque.cast::<Calls>()).hooks.contains(&eip)
}

unsafe extern "C" fn readable(_: *mut c_void, va: u32) -> bool {
    (CODE..CODE + LEN as u32).contains(&va)
}

impl Guest {
    pub fn new() -> Self {
        const GUARD: usize = 0x1_0000;
        let mut calls = Box::<Calls>::default();
        let base = unsafe {
            let base = sys::reserve((1 << 32) + 2 * GUARD).add(GUARD);
            sys::commit(base.add(CODE as usize), LEN);
            base
        };
        let cpu = Cpu::new(Config {
            membase: base,
            fs_base: FS,
            idt_base: 0x8003_4567,
            idt_limit: 0x7FF,
            sys_op,
            hooked: Some(hooked),
            readable: Some(readable),
            opaque: (&raw mut *calls).cast(),
        })
        .unwrap();
        Self { cpu, base, calls }
    }

    pub fn frame(&mut self) -> &mut Frame {
        unsafe { &mut *self.cpu.frame() }
    }

    pub fn memory(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.base.add(CODE as usize), LEN) }
    }

    pub fn write(&mut self, at: u32, bytes: &[u8]) {
        let at = (at - CODE) as usize;
        self.memory()[at..at + bytes.len()].copy_from_slice(bytes);
        self.cpu.invalidate(CODE + at as u32, bytes.len() as u32);
    }

    pub fn read(&mut self, at: u32) -> u32 {
        let at = (at - CODE) as usize;
        u32::from_le_bytes(self.memory()[at..at + 4].try_into().unwrap())
    }

    /// Runs `code` from `CODE` on up to its end.
    pub fn run(&mut self, code: &[u8]) {
        self.frame().set_eip(CODE);
        self.run_on(code);
    }

    /// The same from EIP on.
    pub fn run_on(&mut self, code: &[u8]) {
        self.write(CODE, code);
        self.write(CODE + code.len() as u32, &[HLT]);
        unsafe { self.cpu.run() }.unwrap();
    }
}

/// The processor itself, in 32-bit mode. One at a time, as it has a fixed address.
pub struct Native;

/// In the last page of the code: the state, the host's stack pointer and the ways in and out.
const NATIVE_STATE: u32 = CODE + 0xF000;
const NATIVE_RSP: u32 = NATIVE_STATE + 0x40;
const NATIVE_TARGET: u32 = NATIVE_STATE + 0x48;
const NATIVE_FX: u32 = NATIVE_STATE + 0x400;
const NATIVE_HOST_FX: u32 = NATIVE_STATE + 0x600;
const NATIVE_ENTER: u32 = NATIVE_STATE + 0x100;
const NATIVE_LEAVE: u32 = NATIVE_STATE + 0x200;

impl Native {
    pub fn new() -> Self {
        assert!(unsafe { sys::low(CODE as usize, LEN) }, "the address is taken");
        let absolute = |op: &[u8], reg: u8, at: u32| {
            let mut code = op.to_vec();
            code.extend([reg << 3 | 4, 0x25]);
            code.extend(at.to_le_bytes());
            code
        };
        let mut enter = vec![0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57];
        enter.extend(absolute(&[0x48, 0x89], 4, NATIVE_RSP));
        enter.extend(absolute(&[0x48, 0x0F, 0xAE], 0, NATIVE_HOST_FX));
        enter.extend(absolute(&[0x0F, 0xAE], 1, NATIVE_FX));
        enter.extend(absolute(&[0xFF], 6, NATIVE_STATE + 32));
        enter.push(0x9D);
        // Linux leaves DS and ES empty, which only 64-bit mode allows. SYSRET on AMD can leave SS unusable
        // though it reads 2Bh, which only 32-bit mode notices; wow64cpu.dll loads it before its jumps too.
        // mov eax,2Bh; mov ds,eax; mov es,eax; mov ss,eax
        enter.extend([0xB8, 0x2B, 0, 0, 0, 0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0]);
        for reg in 0..8 {
            enter.extend(absolute(&[0x8B], reg, NATIVE_STATE + 4 * reg as u32));
        }
        enter.extend(absolute(&[0xFF], 5, NATIVE_TARGET));
        let mut leave = Vec::new();
        for reg in 0..8 {
            leave.extend(absolute(&[0x89], reg, NATIVE_STATE + 4 * reg as u32));
        }
        leave.extend(absolute(&[0x48, 0x8B], 4, NATIVE_RSP));
        leave.push(0x9C);
        leave.extend(absolute(&[0x8F], 0, NATIVE_STATE + 32));
        leave.extend(absolute(&[0x0F, 0xAE], 0, NATIVE_FX));
        leave.extend(absolute(&[0x48, 0x0F, 0xAE], 1, NATIVE_HOST_FX));
        leave.extend([0xFC, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

        let mut native = Self;
        native.write(NATIVE_ENTER, &enter);
        native.write(NATIVE_LEAVE, &leave);
        // The 32-bit code segment that Linux and Windows both have.
        native.write(NATIVE_TARGET, &CODE.to_le_bytes());
        native.write(NATIVE_TARGET + 4, &0x23u16.to_le_bytes());
        native
    }

    pub fn memory(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(CODE as usize as *mut u8, LEN) }
    }

    pub fn write(&mut self, at: u32, bytes: &[u8]) {
        let at = (at - CODE) as usize;
        self.memory()[at..at + bytes.len()].copy_from_slice(bytes);
    }

    /// Runs `code` from `CODE` on up to its end.
    pub fn run(&mut self, code: &[u8], state: &mut Context) {
        self.write(CODE, code);
        let mut back = vec![0xEA];
        back.extend(NATIVE_LEAVE.to_le_bytes());
        back.extend([0x33, 0]);
        self.write(CODE + code.len() as u32, &back);
        unsafe {
            let shared = NATIVE_STATE as usize as *mut [u32; 9];
            let fx = NATIVE_FX as usize as *mut Fx;
            // PUSH takes eight bytes; the four behind the flags are not used.
            let mut out = [0; 9];
            out[..8].copy_from_slice(&state.regs);
            out[8] = state.eflags;
            shared.write_volatile(out);
            fx.write_volatile(state.fx);
            let enter: unsafe extern "sysv64" fn() = std::mem::transmute(NATIVE_ENTER as usize);
            enter();
            let back = shared.read_volatile();
            state.regs.copy_from_slice(&back[..8]);
            state.eflags = back[8];
            state.fx = fx.read_volatile();
        }
    }
}
