//! A local profile for Xbox 360 titles. The emulator (`Emu.exe`) runs the console's own system, and
//! that system offers nothing but "Download Profile" when a title asks for a user: on an Xbox One the
//! profile comes with the Xbox Live account. Without one a title stays at its title screen.
//!
//! The system can still create a profile offline. So when a title opens the sign-in window and there
//! is no profile yet, the system's own functions create one and sign it in. A single profile is signed
//! in right away as well. With more of them, or when the title asks again (another player, another
//! profile), the window opens as always.
//!
//! The emulator translates the system ahead of time (`xeo3_*.dll`). In translated code rbx points to
//! the guest's registers and r15 to its memory. A translated function is called like any other, and
//! `[rbx - 0x10]` holds a table with the host address of every guest function.
//!
//! The function numbers and the layout of the account follow Xenia (BSD-3-Clause,
//! https://github.com/xenia-canary/xenia-canary, `kernel/xam`).
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use windows_sys::Win32::System::Diagnostics::Debug::{FlushInstructionCache, ReadProcessMemory};
use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, Sleep};

/// Where the guest's 32-bit memory starts.
const MEMORY: usize = 1 << 32;
/// Where the console loads its system modules.
const SYSTEM_MODULES: std::ops::Range<u32> = 0x8000_0000..0x8200_0000;
/// The kernel exports fewer functions than this, the module with the sign-in window (`xam`) more.
const XAM_EXPORTS: u32 = 0x5DA;

/// `XamShowSigninUI(users, flags)` up to its jump: it calls `XamShowSigninUIp(255, users, flags)`.
const SIGNIN_CODE: [u8; 12] = [0x7C, 0x85, 0x23, 0x78, 0x7C, 0x64, 0x1B, 0x78, 0x38, 0x60, 0x00, 0xFF];
const JUMP_LEN: usize = 14;

const PENDING: u32 = 0x8000_000A;
const NO_MORE_FILES: u32 = 18;
const HARD_DISK: u32 = 1;
/// `XamUserLogon`: sign the user in, without Xbox Live
const ADD_USER_OFFLINE: u64 = 4 | 1;

const ACCOUNT_LEN: usize = 0x17C;
const ACCOUNT_NAME: usize = 8;
const NAME_LEN: usize = 15;

/// Guest addresses of the functions used here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Xam {
    base: u32,
    signin: u32,
    signin_for: u32,
    list: u32,
    next: u32,
    create: u32,
    created: u32,
    logon: u32,
}

static XAM: OnceLock<Xam> = OnceLock::new();
/// The title's first request is over: from now on the system's window opens.
static ANSWERED: AtomicBool = AtomicBool::new(false);

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// The functions of `image`, a guest module at `base`, if it is `xam`: its export table holds the
/// upper half of `base`, the number of functions, the first one's number (1) and their offsets.
fn xam_in(image: &[u8], base: u32) -> Option<Xam> {
    (0..image.len().saturating_sub(12)).step_by(4).find_map(|at| {
        if be32(image, at)? != base >> 16 || be32(image, at + 8)? != 1 {
            return None;
        }
        let count = be32(image, at + 4)?;
        if !(XAM_EXPORTS..0x4000).contains(&count) {
            return None;
        }
        let function = |n: usize| {
            let offset = be32(image, at + 12 + 4 * (n - 1))?;
            (offset != 0 && (offset as usize) < image.len()).then_some(base + offset)
        };
        let xam = Xam {
            base,
            signin: function(0x2BC)?,
            signin_for: function(0x2BE)?,
            list: function(0x231)?,
            next: function(0x232)?,
            create: function(0x230)?,
            created: function(0x234)?,
            logon: function(0x20B)?,
        };
        let code = (xam.signin - base) as usize;
        (image.get(code..code + SIGNIN_CODE.len())? == SIGNIN_CODE).then_some(xam)
    })
}

/// Where a translated module holds the guest function at offset `function`. Its list is made of
/// pairs, sorted: guest offset, host offset. None: not this module's translation, or no room for
/// the jump before the next guest function (`next`).
fn host_offset(module: &[u8], function: u32, next: u32) -> Option<usize> {
    let pair = |at: usize| Some((le32(module, at)?, le32(module, at + 4)?));
    (8..module.len().saturating_sub(16)).step_by(4).find_map(|at| {
        let (guest, host) = pair(at)?;
        if guest != function || pair(at - 8)?.0 >= guest || guest - pair(at - 8)?.0 > 0x1000 {
            return None;
        }
        // (one variant lists every instruction, the other only what is jumped to)
        let following = (1..=8).find_map(|n| pair(at + 8 * n).filter(|p| p.0 >= next))?;
        let room = following.1.checked_sub(host)? as usize;
        (following.0 == next && room >= JUMP_LEN && (following.1 as usize) < module.len()).then_some(host as usize)
    })
}

/// The committed guest memory from `base` on.
fn guest_image(base: u32) -> Option<Vec<u8>> {
    let read = |at: usize, out: &mut [u8]| unsafe {
        let mut n = 0;
        ReadProcessMemory(GetCurrentProcess(), (MEMORY + at) as *const c_void, out.as_mut_ptr().cast(), out.len(), &mut n) != 0
    };
    let mut head = [0u8; 0x1000];
    if !read(base as usize, &mut head) || head[..2] != *b"MZ" {
        return None;
    }
    let pe = le32(&head, 0x3C)? as usize;
    if head.get(pe..pe + 6)? != b"PE\0\0\xF2\x01" {
        return None;
    }
    let len = (le32(&head, pe + 0x50)? as usize).min((SYSTEM_MODULES.end - base) as usize);
    let mut image = vec![0u8; len.next_multiple_of(0x1000)];
    // (a page that is not there stays zero)
    for (i, page) in image.chunks_mut(0x1000).enumerate() {
        read(base as usize + i * 0x1000, page);
    }
    Some(image)
}

fn find_xam() -> Option<Xam> {
    if let Some(xam) = XAM.get() {
        return Some(*xam);
    }
    let xam = SYSTEM_MODULES.step_by(0x1_0000).find_map(|base| xam_in(&guest_image(base)?, base))?;
    Some(*XAM.get_or_init(|| xam))
}

/// A DLL was mapped. The translation of `xam` gets a jump to `on_signin` at `XamShowSigninUI`.
///
/// # Safety
/// `base` is a mapped image of `size` bytes whose code does not run yet.
pub unsafe fn on_module(name: &str, base: usize, size: usize) {
    if !name.starts_with("xeo3_") {
        return;
    }
    let Some(xam) = find_xam() else { return };
    let module = std::slice::from_raw_parts(base as *const u8, size);
    let function = xam.signin - xam.base;
    let Some(at) = host_offset(module, function, function + SIGNIN_CODE.len() as u32 + 4) else { return };
    let mut code = [0u8; JUMP_LEN];
    code[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    code[6..].copy_from_slice(&(on_signin as usize as u64).to_le_bytes());
    let target = (base + at) as *mut u8;
    let mut old = 0;
    if VirtualProtect(target.cast(), JUMP_LEN, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
        crate::xlog_warn!("Xbox 360 profile: {name}: cannot change the sign-in function");
        return;
    }
    std::ptr::copy_nonoverlapping(code.as_ptr(), target, JUMP_LEN);
    VirtualProtect(target.cast(), JUMP_LEN, old, &mut old);
    FlushInstructionCache(GetCurrentProcess(), target.cast(), JUMP_LEN);
    crate::xlog_info!("Xbox 360 profile: {name}+{at:#x}: sign-in goes through UCL");
}

/// The host registers translated code expects, as `on_signin` pushes them.
#[repr(C)]
#[derive(Clone, Copy)]
struct Regs {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    rdi: u64,
    rsi: u64,
    rbp: u64,
    rbx: u64,
}

/// Entered from translated code in place of `XamShowSigninUI`.
#[unsafe(naked)]
unsafe extern "system" fn on_signin() {
    core::arch::naked_asm!(
        "push rbx", "push rbp", "push rsi", "push rdi", "push r12", "push r13", "push r14", "push r15",
        "lea rcx, [rsp]",
        "sub rsp, 0x28",
        "call {}",
        "add rsp, 0x28",
        "pop r15", "pop r14", "pop r13", "pop r12", "pop rdi", "pop rsi", "pop rbp", "pop rbx",
        "ret",
        sym signin,
    )
}

/// Call the translated function `_code` with the registers it expects.
#[unsafe(naked)]
unsafe extern "system" fn call_translated(_regs: *const Regs, _code: usize) {
    core::arch::naked_asm!(
        "push rbx", "push rbp", "push rsi", "push rdi", "push r12", "push r13", "push r14", "push r15",
        // translated code uses all of the vector registers
        "sub rsp, 0xC8",
        "movups [rsp + 0x20], xmm6", "movups [rsp + 0x30], xmm7", "movups [rsp + 0x40], xmm8", "movups [rsp + 0x50], xmm9",
        "movups [rsp + 0x60], xmm10", "movups [rsp + 0x70], xmm11", "movups [rsp + 0x80], xmm12", "movups [rsp + 0x90], xmm13",
        "movups [rsp + 0xA0], xmm14", "movups [rsp + 0xB0], xmm15",
        "mov rax, rdx",
        "mov r15, [rcx]", "mov r14, [rcx + 8]", "mov r13, [rcx + 16]", "mov r12, [rcx + 24]",
        "mov rdi, [rcx + 32]", "mov rsi, [rcx + 40]", "mov rbp, [rcx + 48]", "mov rbx, [rcx + 56]",
        "call rax",
        "movups xmm6, [rsp + 0x20]", "movups xmm7, [rsp + 0x30]", "movups xmm8, [rsp + 0x40]", "movups xmm9, [rsp + 0x50]",
        "movups xmm10, [rsp + 0x60]", "movups xmm11, [rsp + 0x70]", "movups xmm12, [rsp + 0x80]", "movups xmm13, [rsp + 0x90]",
        "movups xmm14, [rsp + 0xA0]", "movups xmm15, [rsp + 0xB0]",
        "add rsp, 0xC8",
        "pop r15", "pop r14", "pop r13", "pop r12", "pop rdi", "pop rsi", "pop rbp", "pop rbx",
        "ret",
    )
}

/// The guest thread that called: its registers and memory.
struct Guest<'a> {
    regs: &'a Regs,
}

impl Guest<'_> {
    /// Where the arguments r3 to r10 are, from rbx on; r3 is also the result.
    const ARGS: [usize; 8] = [0, 0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x48];

    fn reg(&self, offset: isize) -> *mut u64 {
        (self.regs.rbx as usize).wrapping_add_signed(offset) as *mut u64
    }
    fn stack(&self) -> *mut u64 {
        self.reg(8)
    }
    fn memory(&self, at: u32) -> *mut u8 {
        (self.regs.r15 as usize + at as usize) as *mut u8
    }
    unsafe fn read32(&self, at: u32) -> u32 {
        u32::from_be(self.memory(at).cast::<u32>().read_unaligned())
    }
    unsafe fn read64(&self, at: u32) -> u64 {
        u64::from_be(self.memory(at).cast::<u64>().read_unaligned())
    }
    unsafe fn call(&self, function: u32, args: &[u64]) -> u32 {
        for (offset, value) in Self::ARGS.iter().zip(args) {
            *self.reg(*offset as isize) = *value;
        }
        let table = *self.reg(-0x10) as usize;
        call_translated(self.regs, *((table + function as usize * 2) as *const usize));
        *self.reg(0) as u32
    }
}

unsafe extern "system" fn signin(regs: *const Regs) {
    let guest = Guest { regs: &*regs };
    let Some(xam) = XAM.get() else { return };
    let (users, flags) = (*guest.reg(0), *guest.reg(0x18));
    if !ANSWERED.load(Ordering::Acquire) && with_profile(&guest, xam) {
        *guest.reg(0) = 0;
        return;
    }
    guest.call(xam.signin_for, &[255, users, flags]);
}

/// Sign in the only profile, or a new one if there is none. True: that user is signed in now.
unsafe fn with_profile(guest: &Guest, xam: &Xam) -> bool {
    // a frame on the guest's stack for what the functions read and write
    const FRAME: u32 = 0x800;
    const RESULT: u32 = 0x60;
    const DEVICE: u32 = 0x64;
    const XUID: u32 = 0x68;
    const USERS: u32 = 0x70;
    const ACCOUNT: u32 = 0x100;
    const FOUND: u32 = 0x400;
    let (caller, link) = (*guest.stack(), *guest.reg(-0x20));
    let frame = (caller as u32).wrapping_sub(FRAME) & !15;
    std::ptr::write_bytes(guest.memory(frame), 0, FRAME as usize - 0x10);
    guest.memory(frame).cast::<u32>().write_unaligned((caller as u32).to_be());
    *guest.stack() = frame as u64;
    let at = |offset: u32| (frame + offset) as u64;

    let signed_in = 'done: {
        let listed = guest.call(xam.list, &[HARD_DISK as u64, at(RESULT)]);
        // (the list is not closed: this usually runs once)
        let list = guest.read32(frame + RESULT) as u64;
        let next = || if listed == 0 { guest.call(xam.next, &[list, 0, at(FOUND), 0]) } else { listed };
        let sign_in = |xuid: u64| {
            guest.memory(frame + USERS).cast::<u64>().write_unaligned(xuid.to_be());
            guest.call(xam.logon, &[at(USERS), ADD_USER_OFFLINE, 0])
        };
        let first = next();
        if first == 0 {
            ANSWERED.store(true, Ordering::Release);
            let xuid = guest.read64(frame + FOUND);
            if next() != NO_MORE_FILES {
                crate::xlog_info!("Xbox 360 profile: more than one, the system's sign-in window asks");
                break 'done false;
            }
            let status = sign_in(xuid);
            crate::xlog_info!("Xbox 360 profile: the only one ({xuid:016X}), sign-in {status:#x}");
            break 'done status == 0;
        }
        if first != NO_MORE_FILES {
            crate::xlog_warn!("Xbox 360 profile: the system could not list them ({first:#x})");
            break 'done false;
        }
        let name = profile_name(&crate::state::config().gamertag);
        std::ptr::copy_nonoverlapping(account(&name).as_ptr(), guest.memory(frame + ACCOUNT), ACCOUNT_LEN);
        guest.memory(frame + RESULT).cast::<u32>().write_unaligned(0);
        let mut status = guest.call(xam.create, &[1, at(DEVICE), 0, at(ACCOUNT), 0, 0, 0, at(RESULT)]);
        if status == 0 {
            let creation = guest.read32(frame + RESULT) as u64;
            // it takes about half a second; the creation uses this frame, so it has to end first
            loop {
                status = guest.call(xam.created, &[creation, at(XUID)]);
                if status != PENDING {
                    break;
                }
                Sleep(20);
            }
        }
        if status != 0 {
            crate::xlog_warn!("Xbox 360 profile: the system could not create one ({status:#x})");
            break 'done false;
        }
        ANSWERED.store(true, Ordering::Release);
        let xuid = guest.read64(frame + XUID);
        status = sign_in(xuid);
        crate::xlog_info!("Xbox 360 profile: created '{name}' ({xuid:016X}), sign-in {status:#x}");
        status == 0
    };
    *guest.stack() = caller;
    *guest.reg(-0x20) = link;
    signed_in
}

/// `gamertag` as the console takes it: up to 15 letters, digits and spaces, a letter first.
fn profile_name(gamertag: &str) -> String {
    let name: String = gamertag
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ')
        .skip_while(|c| !c.is_ascii_alphabetic())
        .take(NAME_LEN)
        .collect();
    let name = name.trim_end();
    if name.is_empty() { "Player1".into() } else { name.into() }
}

/// A local account: a name, no Xbox Live.
fn account(name: &str) -> [u8; ACCOUNT_LEN] {
    let mut out = [0; ACCOUNT_LEN];
    for (unit, to) in name.encode_utf16().take(NAME_LEN).zip(out[ACCOUNT_NAME..].chunks_exact_mut(2)) {
        to.copy_from_slice(&unit.to_be_bytes());
    }
    out
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests;
