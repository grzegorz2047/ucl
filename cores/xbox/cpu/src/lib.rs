//! `native/cpu/cpu.h` of hakuX (<https://github.com/ZiZc3/XPSemu>, GPL-3.0-or-later) over x86-jit, in
//! place of its `cpu.cpp`, which needs an ARM64 processor.
//!
//! The documentation of the functions is in that header. What a fault's handler gets as `context` is
//! what the system gave it: a `ucontext_t` on Linux, an `EXCEPTION_POINTERS` on Windows.

use std::ffi::{c_char, c_int, c_uint, c_void};

use x86_jit::{Access, Config, Context, Cpu, Frame, Fx, Interrupter, SysOp};

type SysOpFn = unsafe extern "C" fn(opaque: *mut c_void, frame: *mut Frame, op: SysOp, size: c_uint) -> bool;

#[repr(C)]
pub struct NcCpuConfig {
    membase: *mut u8,
    sysop: SysOpFn,
    opaque: *mut c_void,
    hook_query: Option<unsafe extern "C" fn(opaque: *mut c_void, eip: u32) -> bool>,
    idt_base: u32,
    idt_limit: u16,
}

pub struct NcCpu {
    cpu: Cpu,
    interrupter: Interrupter,
}

/// `NcCpuContext`: 2 KiB that hakuX does not look into.
#[repr(C, align(8))]
pub struct NcCpuContext([u8; 2048]);

const _: () = assert!(size_of::<Context>() <= size_of::<NcCpuContext>());

impl NcCpuContext {
    // The alignment is less than what Context asks for.
    unsafe fn read(this: *const Self) -> Context {
        this.cast::<Context>().read_unaligned()
    }

    unsafe fn write(this: *mut Self, context: Context) {
        this.cast::<Context>().write_unaligned(context);
    }

    unsafe fn change(this: *mut Self, change: impl FnOnce(&mut Context)) {
        let mut context = Self::read(this);
        change(&mut context);
        Self::write(this, context);
    }
}

/// How a saved state has the registers. `flags` has a byte for each bit of EFLAGS, and `mm` the
/// registers of the x87 with all their 80 bits.
#[repr(C)]
pub struct NcCpuState {
    rip: u64,
    gregs: [u64; 16],
    pf_raw: u32,
    af_raw: u32,
    flags: [u8; 48],
    xmm: [Halves; 16],
    mm: [Halves; 8],
    mxcsr: u32,
    fcw: u16,
    ftw: u8,
    segments: [u16; 6],
    segments_cached: [u32; 4],
    gs_cached: u64,
    fs_cached: u64,
}

type Halves = [u64; 2];

// The places in FXSAVE's image.
const FCW: usize = 0;
const FSW: usize = 2;
const FTW: usize = 4;
const ST0: usize = 32;

extern "C" {
    fn nc_log(tag: *const c_char, format: *const c_char, ...);
    /// Of the kernel's page tables, over `opaque` of the configuration.
    fn ucl_xbox_readable(opaque: *mut c_void, va: u32) -> bool;
}

fn log(text: &str) {
    let text = std::ffi::CString::new(text).unwrap_or_default();
    unsafe { nc_log(c"ucl-cpu".as_ptr(), c"%s".as_ptr(), text.as_ptr()) };
}

#[no_mangle]
unsafe extern "C" fn nc_context_export(context: *const NcCpuContext, state: *mut NcCpuState) {
    let context = NcCpuContext::read(context);
    let mut out: NcCpuState = std::mem::zeroed();
    out.rip = context.eip as u64;
    for (to, from) in out.gregs.iter_mut().zip(context.regs) {
        *to = from as u64;
    }
    for (bit, flag) in out.flags[..32].iter_mut().enumerate() {
        *flag = (context.eflags >> bit & 1) as u8;
    }
    let word = |at: usize| u16::from_le_bytes([context.fx.0[at], context.fx.0[at + 1]]);
    for n in 0..8 {
        let xmm = context.fx.xmm(n);
        out.xmm[n] = [xmm as u64, (xmm >> 64) as u64];
        let st = u128::from_le_bytes(context.fx.0[ST0 + 16 * n..][..16].try_into().unwrap());
        out.mm[n] = [st as u64, (st >> 64) as u64 & 0xFFFF];
    }
    // No place of its own.
    out.pf_raw = word(FSW) as u32;
    out.mxcsr = context.fx.mxcsr();
    out.fcw = word(FCW);
    out.ftw = context.fx.0[FTW];
    state.write(out);
}

#[no_mangle]
unsafe extern "C" fn nc_context_import(context: *mut NcCpuContext, state: *const NcCpuState) {
    let state = &*state;
    let mut out = Context::new(state.rip as u32, 0);
    for (to, from) in out.regs.iter_mut().zip(state.gregs) {
        *to = from as u32;
    }
    out.eflags = (0..32).fold(0, |flags, bit| flags | (state.flags[bit] as u32 & 1) << bit);
    let mut fx = Fx::RESET;
    fx.0[FCW..][..2].copy_from_slice(&state.fcw.to_le_bytes());
    fx.0[FSW..][..2].copy_from_slice(&(state.pf_raw as u16).to_le_bytes());
    fx.0[FTW] = state.ftw;
    fx.set_mxcsr(state.mxcsr & 0xFFFF);
    for n in 0..8 {
        fx.set_xmm(n, state.xmm[n][0] as u128 | (state.xmm[n][1] as u128) << 64);
        fx.0[ST0 + 16 * n..][..8].copy_from_slice(&state.mm[n][0].to_le_bytes());
        fx.0[ST0 + 16 * n + 8..][..2].copy_from_slice(&(state.mm[n][1] as u16).to_le_bytes());
    }
    out.fx = fx;
    NcCpuContext::write(context, out);
}

#[no_mangle]
unsafe extern "C" fn nc_frame_save(frame: *const Frame, context: *mut NcCpuContext) {
    NcCpuContext::write(context, (*frame).save());
}

#[no_mangle]
unsafe extern "C" fn nc_frame_load(frame: *mut Frame, context: *const NcCpuContext) {
    (*frame).load(&NcCpuContext::read(context));
}

#[no_mangle]
unsafe extern "C" fn nc_frame_gpr(frame: *const Frame, reg: c_int) -> u32 {
    (*frame).gpr(reg as u8)
}

#[no_mangle]
unsafe extern "C" fn nc_frame_set_gpr(frame: *mut Frame, reg: c_int, value: u32) {
    (*frame).set_gpr(reg as u8, value);
}

#[no_mangle]
unsafe extern "C" fn nc_frame_eip(frame: *const Frame) -> u32 {
    (*frame).eip()
}

#[no_mangle]
unsafe extern "C" fn nc_frame_set_eip(frame: *mut Frame, eip: u32) {
    (*frame).set_eip(eip);
}

#[no_mangle]
unsafe extern "C" fn nc_frame_if(frame: *const Frame) -> bool {
    (*frame).interrupts_enabled()
}

#[no_mangle]
unsafe extern "C" fn nc_frame_set_if(frame: *mut Frame, on: bool) {
    (*frame).set_interrupts_enabled(on);
}

#[no_mangle]
unsafe extern "C" fn nc_frame_cs(_frame: *const Frame) -> u16 {
    0x08
}

#[no_mangle]
unsafe extern "C" fn nc_frame_eflags(frame: *mut Frame) -> u32 {
    (*frame).eflags()
}

#[no_mangle]
unsafe extern "C" fn nc_frame_set_eflags(frame: *mut Frame, eflags: u32) {
    (*frame).set_eflags(eflags);
}

#[no_mangle]
unsafe extern "C" fn nc_frame_regs(frame: *mut Frame) -> *mut u64 {
    (*frame).gprs().as_mut_ptr()
}

#[no_mangle]
unsafe extern "C" fn nc_frame_rip(frame: *mut Frame) -> *mut u64 {
    (*frame).eip_mut()
}

#[no_mangle]
unsafe extern "C" fn nc_frame_clear_interrupt(frame: *mut Frame) {
    (*frame).clear_interrupt();
}

#[no_mangle]
unsafe extern "C" fn nc_frame_bypass_hook(frame: *mut Frame) {
    (*frame).bypass_hook();
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_create(config: *const NcCpuConfig, fs_base: u32) -> *mut NcCpu {
    let config = &*config;
    let made = Cpu::new(Config {
        membase: config.membase,
        fs_base,
        idt_base: config.idt_base,
        idt_limit: config.idt_limit,
        sys_op: config.sysop,
        hooked: config.hook_query,
        readable: Some(ucl_xbox_readable),
        opaque: config.opaque,
    });
    match made {
        Ok(cpu) => Box::into_raw(Box::new(NcCpu { interrupter: cpu.interrupter(), cpu })),
        Err(error) => {
            log(&format!("no memory for translated code: {error}"));
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
unsafe extern "C" fn nc_context_init(_cpu: *mut NcCpu, context: *mut NcCpuContext, eip: u32, esp: u32) {
    NcCpuContext::write(context, Context::new(eip, esp));
}

#[no_mangle]
unsafe extern "C" fn nc_context_set_gpr(context: *mut NcCpuContext, reg: c_int, value: u32) {
    NcCpuContext::change(context, |context| context.regs[reg as usize] = value);
}

#[no_mangle]
unsafe extern "C" fn nc_context_gpr(context: *const NcCpuContext, reg: c_int) -> u32 {
    NcCpuContext::read(context).regs[reg as usize]
}

#[no_mangle]
unsafe extern "C" fn nc_context_eip(context: *const NcCpuContext) -> u32 {
    NcCpuContext::read(context).eip
}

#[no_mangle]
unsafe extern "C" fn nc_context_set_eip(context: *mut NcCpuContext, eip: u32) {
    NcCpuContext::change(context, |context| context.eip = eip);
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_run(cpu: *mut NcCpu, context: *const NcCpuContext) {
    let cpu = &(*cpu).cpu;
    (*cpu.frame()).load(&NcCpuContext::read(context));
    if let Err(unhandled) = cpu.run() {
        log(&format!("nothing took {:?} at {:08x}", unhandled.op, unhandled.eip));
    }
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_invalidate(cpu: *mut NcCpu, va: u32, len: u32) {
    (*cpu).cpu.invalidate(va, len);
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_request_interrupt(cpu: *mut NcCpu) {
    (*cpu).interrupter.request();
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_cycle_offset_add(cpu: *mut NcCpu, ticks: u64) {
    (*(*cpu).cpu.frame()).leave_out_ticks(ticks);
}

#[no_mangle]
extern "C" fn nc_cpu_host_cycles() -> u64 {
    x86_jit::host_ticks()
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_guest_cycles(cpu: *mut NcCpu) -> u64 {
    (*(*cpu).cpu.frame()).guest_ticks()
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_guest_cycles_set(cpu: *mut NcCpu, ticks: u64) {
    (*(*cpu).cpu.frame()).set_guest_ticks(ticks);
}

// The x87 here is a real one, and rounds as the guest tells it to.

#[no_mangle]
extern "C" fn nc_cpu_x87_single_check(_cpu: *mut NcCpu) -> bool {
    false
}

#[no_mangle]
extern "C" fn nc_cpu_x87_single(_cpu: *mut NcCpu) -> bool {
    false
}

#[no_mangle]
extern "C" fn nc_cpu_x87_single_restore(_cpu: *mut NcCpu) {}

#[no_mangle]
unsafe extern "C" fn nc_cpu_guest_eip_at(cpu: *mut NcCpu, pc: usize) -> u32 {
    cpu.as_ref().and_then(|cpu| cpu.cpu.eip_at(pc)).unwrap_or(0)
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_sample_pc(cpu: *mut NcCpu, pc: usize, eip: *mut u32) -> bool {
    let Some(cpu) = cpu.as_ref() else {
        *eip = 0;
        return false;
    };
    let at = cpu.cpu.eip_at(pc);
    *eip = at.unwrap_or_else(|| (*cpu.cpu.frame()).eip());
    at.is_some()
}

#[cfg(windows)]
mod host {
    use super::*;

    pub unsafe fn registers(context: *const c_void) -> *mut c_void {
        *context.cast::<*mut c_void>().add(1)
    }

    pub unsafe fn pc(context: *const c_void) -> usize {
        registers(context).byte_add(0xF8).cast::<usize>().read()
    }

    /// The first parameter of an access violation: 0 a read, 1 a write, 8 running it.
    pub unsafe fn is_write(context: *const c_void) -> bool {
        let record = *context.cast::<*const c_void>();
        record.byte_add(32).cast::<usize>().read() == 1
    }
}

#[cfg(target_os = "linux")]
mod host {
    use super::*;

    unsafe fn greg(context: *const c_void, n: usize) -> u64 {
        context.byte_add(40 + 8 * n).cast::<u64>().read()
    }

    pub unsafe fn registers(context: *const c_void) -> *mut c_void {
        context.cast_mut()
    }

    pub unsafe fn pc(context: *const c_void) -> usize {
        greg(context, 16) as usize
    }

    /// By the processor's error code.
    pub unsafe fn is_write(context: *const c_void) -> bool {
        greg(context, 19) & 2 != 0
    }
}

/// Not in hakuX's header, as the two below: [`Cpu::can_use_device`].
#[no_mangle]
unsafe extern "C" fn ucl_xbox_cpu_can_use_device(cpu: *const NcCpu, eip: u32) -> bool {
    (*cpu).cpu.can_use_device(eip)
}

/// [`Cpu::use_device`]. `access` returns the number of an [`Access`].
#[no_mangle]
unsafe extern "C" fn ucl_xbox_cpu_use_device(
    cpu: *mut NcCpu,
    access: unsafe extern "C" fn(address: u32, len: c_uint, store: bool, value: *mut u32) -> c_int,
) -> bool {
    (*cpu).cpu.use_device(&mut |address, len, store, value| match access(address, len as c_uint, store, value) {
        0 => Access::Done,
        1 => Access::Memory,
        _ => Access::Again,
    })
}

/// Where the host was.
#[no_mangle]
unsafe extern "C" fn ucl_host_pc(context: *const c_void) -> usize {
    host::pc(context)
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_fault_is_write(context: *const c_void) -> bool {
    host::is_write(context)
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_fault_frame(cpu: *mut NcCpu, context: *mut c_void) -> *mut Frame {
    let frame = cpu.as_ref().and_then(|cpu| cpu.cpu.fault_frame(host::registers(context)));
    frame.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
unsafe extern "C" fn nc_cpu_fault_resume(cpu: *mut NcCpu, context: *mut c_void) {
    (*cpu).cpu.fault_resume(host::registers(context));
}

// Neither happens on this processor.

#[no_mangle]
extern "C" fn nc_cpu_unaligned_fault(_cpu: *mut NcCpu, _code: c_int, _context: *mut c_void) -> bool {
    false
}

#[no_mangle]
extern "C" fn nc_cpu_callret_fault(_cpu: *mut NcCpu, _address: usize, _context: *mut c_void) -> bool {
    false
}
