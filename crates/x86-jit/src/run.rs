//! Finds or makes the translation of each block and runs it.

use std::cell::{RefCell, UnsafeCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::io;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::decode::{Inst, EDI, ESI, ESP};
use crate::device::{access, address, is_string, operand, string, Access};
use crate::emit::Asm;
use crate::frame::{Frame, Fx, Slot, HOST_FIXED, HOST_FLAGS, SLOTS};
use crate::os::CodeBuffer;
use crate::translate::*;
use crate::SysOp;

/// The code of a game comes to a few MiB, and a translation is several times as long.
const CODE_LEN: usize = 64 << 20;
const PAGE: u32 = 0x1000;

#[derive(Clone, Copy)]
pub struct Config {
    /// The host address of the guest's address 0. 4 GiB from here on belong to the guest, and the
    /// 64 KiB before and after must not be accessible.
    pub membase: *mut u8,
    /// Where the FS prefix points to, the same for all threads of the guest.
    pub fs_base: u32,
    /// What SIDT gives.
    pub idt_base: u32,
    pub idt_limit: u16,
    /// Called with the guest stopped at an instruction of the given length. It has to move EIP on;
    /// `false` ends the run.
    pub sys_op: unsafe extern "C" fn(opaque: *mut c_void, frame: *mut Frame, op: SysOp, len: u32) -> bool,
    /// Whether the guest shall stop at an address. Asked while translating, so an address whose
    /// answer changes needs [`Cpu::invalidate`].
    pub hooked: Option<unsafe extern "C" fn(opaque: *mut c_void, eip: u32) -> bool>,
    /// Whether the guest's address can be read, so that running into nothing is the guest's fault
    /// and not one of the translator. Without it, all are taken to be.
    pub readable: Option<unsafe extern "C" fn(opaque: *mut c_void, va: u32) -> bool>,
    pub opaque: *mut c_void,
}

impl Config {
    fn readable(&self, va: u32) -> bool {
        self.readable.is_none_or(|readable| unsafe { readable(self.opaque, va) })
    }
}

/// An instruction that [`Config::sys_op`] did not take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unhandled {
    pub op: SysOp,
    pub eip: u32,
}

/// Makes the guest leave with [`SysOp::Interrupt`] at the start of a block soon, from any thread.
/// Only as long as the [`Cpu`] exists.
#[derive(Clone, Copy)]
pub struct Interrupter(*const AtomicU32);

unsafe impl Send for Interrupter {}

impl Interrupter {
    /// # Safety
    /// The [`Cpu`] must still exist.
    pub unsafe fn request(&self) {
        (*self.0).store(1, Ordering::Release);
    }
}

pub struct Cpu {
    config: Config,
    frame: Box<UnsafeCell<Frame>>,
    cache: RefCell<Cache>,
    enter: unsafe extern "sysv64" fn(frame: *mut Frame, code: *const u8),
}

struct Cache {
    buffer: CodeBuffer,
    common: Common,
    /// Up to where the buffer is used, and by the parts all blocks share.
    used: usize,
    common_len: usize,
    blocks: HashMap<u32, Block>,
    /// The blocks with code on each page.
    pages: HashMap<u32, Vec<u32>>,
    /// In the order of the host code.
    sites: Vec<Site>,
    /// Counts how often everything was thrown away.
    flushes: u64,
}

fn pages_of(start: u32, len: u32) -> std::ops::RangeInclusive<u32> {
    let last = start as u64 + len.max(1) as u64 - 1;
    start / PAGE..=(last / PAGE as u64) as u32
}

impl Cache {
    fn block(&mut self, frame: &mut Frame, config: &Config, eip: u32) -> Block {
        if let Some(&block) = self.blocks.get(&eip) {
            self.remember(frame, block);
            return block;
        }
        if self.buffer.len - self.used < MAX_BLOCK_CODE {
            self.flush(frame);
        }
        let base = self.buffer.base as usize;
        let made = translate(
            Env {
                membase: config.membase,
                fs_base: config.fs_base,
                idt_base: config.idt_base,
                idt_limit: config.idt_limit,
                at: base + self.used,
                offset: self.used as u32,
                common: self.common,
                hooked: &|eip| config.hooked.is_some_and(|hooked| unsafe { hooked(config.opaque, eip) }),
                readable: &|va| config.readable(va),
                known: &|eip| self.blocks.get(&eip).map(|block| base + block.entry as usize),
                operand_in_frame: false,
            },
            eip,
        );
        self.buffer.write(self.used, &made.code);
        self.used = (self.used + made.code.len()).next_multiple_of(16);
        self.sites.extend(made.sites);
        let block = made.block;
        if made.once {
            return block;
        }
        self.blocks.insert(eip, block);
        for page in pages_of(block.start, block.len) {
            self.pages.entry(page).or_default().push(eip);
        }
        self.remember(frame, block);
        block
    }

    /// The code of one instruction with its operand in the frame, and how many `sites` there were
    /// before. When it has run, only those shall stay, as the next block takes its place.
    fn alone(&mut self, frame: &mut Frame, config: &Config, eip: u32, inst: &Inst) -> (*const u8, usize) {
        if self.buffer.len - self.used < MAX_BLOCK_CODE {
            self.flush(frame);
        }
        let at = unsafe { self.buffer.base.add(self.used) };
        let env = Env {
            membase: config.membase,
            fs_base: config.fs_base,
            idt_base: config.idt_base,
            idt_limit: config.idt_limit,
            at: at as usize,
            offset: self.used as u32,
            common: self.common,
            hooked: &|_| false,
            readable: &|_| true,
            known: &|_| None,
            operand_in_frame: true,
        };
        let made = translate_alone(env, eip, inst);
        self.buffer.write(self.used, &made.code);
        let sites = self.sites.len();
        self.sites.extend(made.sites);
        (at, sites)
    }

    /// For the indirect jumps.
    fn remember(&self, frame: &mut Frame, block: Block) {
        let slot = &mut frame.slots[block.start as usize % SLOTS];
        *slot = Slot { not_tag: !block.start, code: block.entry };
    }

    fn flush(&mut self, frame: &mut Frame) {
        self.used = self.common_len;
        self.blocks.clear();
        self.pages.clear();
        self.sites.clear();
        self.flushes += 1;
        frame.clear_slots();
    }

    fn jump_at(&mut self, at: u32, to: u32) {
        self.buffer.write(at as usize, &to.wrapping_sub(at + 4).to_le_bytes());
    }

    fn drop_block(&mut self, frame: &mut Frame, eip: u32) {
        let Some(block) = self.blocks.remove(&eip) else { return };
        for page in pages_of(block.start, block.len) {
            if let Some(blocks) = self.pages.get_mut(&page) {
                blocks.retain(|&other| other != eip);
            }
        }
        let n = eip as usize % SLOTS;
        if frame.slots[n].not_tag == !eip {
            frame.slots[n] = Frame::empty_slot(n);
        }
        // Others may jump here still.
        self.buffer.write(block.entry as usize, &[0xE9]);
        self.jump_at(block.entry + 1, block.stale);
    }

    fn invalidate(&mut self, frame: &mut Frame, va: u32, len: u32) {
        if len == 0 {
            return;
        }
        let end = va as u64 + len as u64;
        let pages: Vec<u32> = if len / PAGE < 64 {
            pages_of(va, len).collect()
        } else {
            let pages = pages_of(va, len);
            let (first, last) = (pages.clone().next().unwrap(), pages.last().unwrap());
            self.pages.keys().copied().filter(|page| (first..=last).contains(page)).collect()
        };
        for page in pages {
            for eip in self.pages.get(&page).cloned().unwrap_or_default() {
                let Some(block) = self.blocks.get(&eip) else { continue };
                if (block.start as u64) < end && block.start as u64 + block.len as u64 > va as u64 {
                    self.drop_block(frame, eip);
                }
            }
        }
    }
}

impl Cpu {
    pub fn new(config: Config) -> io::Result<Self> {
        let mut buffer = CodeBuffer::new(CODE_LEN)?;
        let mut asm = Asm::new(buffer.base as usize);
        let (enter, common) = common(&mut asm);
        buffer.write(0, &asm.code);
        let common_len = asm.code.len().next_multiple_of(16);
        let frame = Frame::new(config.membase as u64, buffer.base as u64);
        Ok(Self {
            config,
            // UnsafeCell has the layout of what is in it.
            frame: unsafe { Box::from_raw(Box::into_raw(frame).cast()) },
            enter: unsafe { std::mem::transmute::<usize, unsafe extern "sysv64" fn(*mut Frame, *const u8)>(enter) },
            cache: RefCell::new(Cache {
                buffer,
                common,
                used: common_len,
                common_len,
                blocks: HashMap::new(),
                pages: HashMap::new(),
                sites: Vec::new(),
                flushes: 0,
            }),
        })
    }

    /// The guest's registers, to be used while it does not run.
    pub fn frame(&self) -> *mut Frame {
        self.frame.get()
    }

    pub fn interrupter(&self) -> Interrupter {
        Interrupter(unsafe { &raw const (*self.frame()).interrupt })
    }

    /// Runs the guest from the frame's EIP to a HLT, where EIP stays.
    ///
    /// # Safety
    /// The guest may do anything to its memory, and what it does wrong there arrives at this process
    /// as a fault.
    pub unsafe fn run(&self) -> Result<(), Unhandled> {
        let frame = self.frame();
        let config = &self.config;
        let sys_op = move |op: SysOp, len: u32| {
            let eip = (*frame).eip();
            match (config.sys_op)(config.opaque, frame, op, len) {
                true => Ok(()),
                false => Err(Unhandled { op, eip }),
            }
        };
        // A jump to link, and the count of flushes it is from.
        let mut link = None;
        loop {
            if (*frame).interrupt.load(Ordering::Acquire) != 0 {
                sys_op(SysOp::Interrupt, 0)?;
                link = None;
            }
            let eip = (*frame).eip();
            let code = {
                let mut cache = self.cache.borrow_mut();
                let block = cache.block(&mut *frame, config, eip);
                if let Some((at, flushes)) = link.take() {
                    if flushes == cache.flushes && cache.blocks.contains_key(&eip) {
                        cache.jump_at(at, block.entry);
                    }
                }
                let bypass = (*frame).bypass.take() == Some(eip);
                cache.buffer.base.add(if bypass { block.body } else { block.entry } as usize)
            };
            (self.enter)(frame, code);
            let reason = (*frame).reason;
            let (what, more) = ((reason >> 8) as u8, reason >> 16);
            match reason & 0xFF {
                REASON_LOOKUP => {}
                REASON_LINK => link = Some(((*frame).link, self.cache.borrow().flushes)),
                REASON_SYS_OP => match SysOp::from_number(what) {
                    SysOp::Hlt => return Ok(()),
                    op => sys_op(op, more)?,
                },
                REASON_EMULATE => {
                    if !(*frame).emulate(what, more as u8) {
                        // AAM by zero, two bytes long.
                        let eip = (*frame).eip().wrapping_sub(2);
                        (*frame).set_eip(eip);
                        sys_op(SysOp::Other, 2)?;
                    }
                }
                REASON_RDTSC => (*frame).read_time(),
                other => unreachable!("left for {other}"),
            }
        }
    }

    fn inst_at(&self, eip: u32) -> Option<Inst> {
        fetch(self.config.membase, &|va| self.config.readable(va), eip).ok()?
    }

    /// Whether [`Cpu::use_device`] can carry out the instruction at `eip`.
    pub fn can_use_device(&self, eip: u32) -> bool {
        self.inst_at(eip).is_some_and(|inst| is_string(&inst) || operand(&inst).is_some())
    }

    /// Carries out the instruction at EIP with `device` in place of the memory it names: called with
    /// the address, the length of four at most, whether it is a store, and the value. `false`: it
    /// said [`Access::Memory`], or [`Cpu::can_use_device`] is false, and nothing happened. With
    /// [`Access::Again`] EIP stays, and a repeated string instruction may be through in part.
    ///
    /// # Safety
    /// As for [`Cpu::run`]. Not while the guest runs, but [`Config::sys_op`] may call it.
    pub unsafe fn use_device(&self, device: &mut dyn FnMut(u32, u8, bool, &mut u32) -> Access) -> bool {
        let frame = self.frame();
        let eip = (*frame).eip();
        let Some(inst) = self.inst_at(eip) else { return false };
        if is_string(&inst) {
            return string(&mut *frame, &inst, self.config.membase, device);
        }
        let Some(operand) = operand(&inst) else { return false };
        let Some(at) = address(&*frame, &inst, self.config.fs_base) else { return false };
        if operand.read {
            let bytes = &mut (*frame).operand.0;
            let done = access(device, at, &mut bytes[..operand.len as usize], false);
            if done != Access::Done {
                return done != Access::Memory;
            }
        }
        let before = operand.written.then(|| (*frame).save());
        let (code, sites) = self.cache.borrow_mut().alone(&mut *frame, &self.config, eip, &inst);
        (self.enter)(frame, code);
        self.cache.borrow_mut().sites.truncate(sites);
        // Elsewhere, it faulted at the stack and the process sent the guest there.
        if (*frame).eip() == eip.wrapping_add(inst.len as u32) {
            if let Some(before) = before {
                let mut bytes = (*frame).operand.0;
                let done = access(device, at, &mut bytes[..operand.len as usize], true);
                if done != Access::Done {
                    (*frame).load(&before);
                }
                return done != Access::Memory;
            }
        }
        true
    }

    /// Drops the translations of the guest's code in `va..va + len`, because it changed. Not while
    /// the guest runs, but [`Config::sys_op`] may call it.
    pub fn invalidate(&self, va: u32, len: u32) {
        self.cache.borrow_mut().invalidate(unsafe { &mut *self.frame() }, va, len);
    }

    /// The guest's instruction that the host code at `pc` belongs to. Also from the handler of a
    /// signal on the thread that runs the guest, which may just be translating: `None` then.
    pub fn eip_at(&self, pc: usize) -> Option<u32> {
        self.cache.try_borrow().ok()?.site(pc).map(|site| site.eip)
    }
}

/// Faults of the guest, for the process's handler. `context` is what the system hands it: a `CONTEXT`
/// on Windows, a `ucontext_t` on Linux.
impl Cpu {
    /// Brings the frame to where the guest was when it faulted, EIP being that instruction.
    /// `None`: the fault was not in translated code.
    ///
    /// # Safety
    /// On the thread that runs the guest, in the handler of its fault.
    pub unsafe fn fault_frame(&self, context: *mut c_void) -> Option<*mut Frame> {
        let context = Context(context.cast());
        // Borrowed means that this very thread is translating.
        let site = self.cache.try_borrow().ok()?.site(context.rip().read() as usize)?;
        let frame = &mut *self.frame();
        for reg in 0..8 {
            let host = if reg == ESP { 14 } else { reg };
            frame.set_gpr(reg, context.gpr(host).read() as u32);
        }
        match site.fix {
            Fix::None => {}
            Fix::Swapped(reg) => {
                let [a, b, c, d] = frame.gpr(reg).to_le_bytes();
                frame.set_gpr(reg, u32::from_le_bytes([b, a, c, d]));
            }
            Fix::Pointers { esi, edi } => {
                for (reg, _) in [(ESI, esi), (EDI, edi)].into_iter().filter(|used| used.1) {
                    frame.set_gpr(reg, frame.gpr(reg).wrapping_sub(self.config.membase as u32));
                }
            }
        }
        frame.eflags = context.rflags() as u64 & HOST_FLAGS as u64 | HOST_FIXED as u64;
        frame.fx = context.fx().read_unaligned();
        frame.set_eip(site.eip);
        Some(frame)
    }

    /// Lets the guest go on from the frame when the handler returns.
    ///
    /// # Safety
    /// After [`Cpu::fault_frame`] gave a frame for the same `context`.
    pub unsafe fn fault_resume(&self, context: *mut c_void) {
        let context = Context(context.cast());
        let frame = self.frame();
        (*frame).reason = REASON_LOOKUP;
        context.gpr(4).write((*frame).host_rsp);
        context.gpr(13).write(frame as u64);
        context.rip().write(self.cache.borrow().common.back as u64);
    }
}

struct Context(*mut u8);

#[cfg(windows)]
impl Context {
    unsafe fn at<T>(&self, offset: usize) -> *mut T {
        self.0.add(offset).cast()
    }

    unsafe fn gpr(&self, reg: u8) -> *mut u64 {
        self.at(0x78 + 8 * reg as usize)
    }

    unsafe fn rip(&self) -> *mut u64 {
        self.at(0xF8)
    }

    unsafe fn rflags(&self) -> u32 {
        self.at::<u32>(0x44).read()
    }

    unsafe fn fx(&self) -> *const Fx {
        self.at(0x100)
    }
}

#[cfg(target_os = "linux")]
impl Context {
    /// By the order of `gregs`.
    unsafe fn greg(&self, n: usize) -> *mut u64 {
        self.0.add(40 + 8 * n).cast()
    }

    unsafe fn gpr(&self, reg: u8) -> *mut u64 {
        const ORDER: [u8; 16] = [13, 14, 12, 11, 15, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7];
        self.greg(ORDER[reg as usize] as usize)
    }

    unsafe fn rip(&self) -> *mut u64 {
        self.greg(16)
    }

    unsafe fn rflags(&self) -> u32 {
        self.greg(17).read() as u32
    }

    unsafe fn fx(&self) -> *const Fx {
        self.greg(23).read() as *const Fx
    }
}

impl Cache {
    fn site(&self, pc: usize) -> Option<Site> {
        let code = pc.wrapping_sub(self.buffer.base as usize);
        if !(self.common_len..self.used).contains(&code) {
            return None;
        }
        let after = self.sites.partition_point(|site| site.code as usize <= code);
        self.sites[..after].last().copied()
    }
}
