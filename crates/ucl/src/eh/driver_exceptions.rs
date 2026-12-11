//! `UCL_TRACE_DRIVER_EXCEPTIONS=1`: the first-chance exceptions of the graphics driver and the
//! runtime (nvwgf2umx.dll, nvwgf2um.dll, D3D12Core.dll, d3d12.dll, dxgi.dll, nvgpucomp64.dll), kept
//! for the removal report.
//!
//! Four PC runs lost the device (0x887A0005) to the NVIDIA user-mode driver, which marked it
//! faulted from the CPU side about 7 ms into a sparse ExecuteCommandLists, while the submit thread
//! walked the unwind tables of the driver, the runtime and ucl.exe: an exception being dispatched,
//! or a stack being captured. A record here names the exception. None at all speaks for a stack
//! the driver captured only within what is kept (below) and from when the front handler is in
//! place: a handler the driver adds later, ahead of it, could still take one unseen.
//!
//! The vectored handler sees every exception of the process, also inside the driver while that
//! holds its own locks or the loader's, and with RAM starved. So what runs there allocates
//! nothing, takes no lock and calls no loader function:
//! * the modules' ranges are a fixed table of atomics, filled outside the handler: at start for
//!   those already loaded (GetModuleHandleW, K32GetModuleInformation), then by a loader
//!   notification (LdrRegisterDllNotification: it runs under the loader lock and only stores
//!   atomics) for those loaded and unloaded later. The driver comes with the first device, so its
//!   range is there before it can raise anything. (UCL's own module list has the title's images
//!   only, and asking the loader from the handler can wait for a lock the faulting thread holds.)
//! * a match goes into a ring of `RING` slots of atomics. A writer claims its slot with a CAS of
//!   the slot's stamp, so two writers never mix one record; one that finds its slot being written,
//!   or holding a newer record, drops its own and counts it.
//! * the stack is unwound from the exception's context (RtlLookupFunctionEntry, RtlVirtualUnwind:
//!   what the dispatcher runs next anyway) into raw return addresses, inside the thread's stack;
//!   they are named later, outside the handler.
//! * a C++ throw's type name is read from its throw info inside the image that holds it only
//!   (bounds from the image's header, pages checked with VirtualQuery), into a fixed buffer.
//!
//! An exception at an address outside the modules counts when one of its first `CALLER_DEPTH`
//! callers is in one of them: RaiseException (KERNELBASE, ntdll: also a heap failure several
//! frames down), a fault in a CRT the runtime calls (ucrtbase memmove, msvcp_win), a throw through
//! vcruntime140. The exceptions UCL takes many of and the driver none (the console-only
//! instructions it emulates, the single steps of its watch, thread names) are not walked for that.
//!
//! The handler that records is at first the crash handler's, at the end of the vectored chain; a
//! handler ahead of it (one the driver adds with its device) could take an exception before it.
//! Once the device is made, `front` puts one at the front of the chain, which records from then
//! on in its stead. The report says since when.
//!
//! The logger takes a lock, which the faulting thread may hold (the exception can come from inside
//! a log call), so the handler logs nothing: a thread of its own writes the first `LIVE_CAP` per
//! module to the log every 50 ms. The removal report, a crash and the end of the process print the
//! whole ring (`log_report`).
//!
//! `UCL_DRIVER_REMOVAL_DUMP=1` (`removal_dump`, with or without this switch): the same handlers
//! match D3D12's "D3D12: Removing Device" debug print and, the first time, have a second ucl.exe
//! write a minidump while the thread waits. Either switch puts the front handler in place; records
//! are kept with this one only.

use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;

use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_POINTERS, EXCEPTION_RECORD};

/// The modules of the driver and the runtime; then two only named by the table (without the loader).
const NAMES: [&str; 8] = ["nvwgf2umx.dll", "nvwgf2um.dll", "D3D12Core.dll", "d3d12.dll", "dxgi.dll", "nvgpucomp64.dll", "KERNELBASE.dll", "ntdll.dll"];
/// `NAMES[..DRIVERS]` are recorded
const DRIVERS: usize = 6;
const TABLE_SLOTS: usize = 16;
/// records kept
pub(crate) const RING: usize = 64;
/// return addresses kept with a record
pub(crate) const FRAMES: usize = 16;
/// bytes of a C++ type name kept (with its terminating zero)
pub(crate) const NAME: usize = 64;
/// records logged as they come, per module
const LIVE_CAP: u32 = 16;
/// callers looked at for one in the modules, when the exception's address is not in one
const CALLER_DEPTH: usize = 8;
const CPP: u32 = 0xE06D_7363;
const STACK_OVERFLOW: u32 = 0xC000_00FD;
/// not walked for a caller in the modules: UCL's emulated instructions, its watch's single steps,
/// the debugger's thread names
const NOT_WALKED: [u32; 3] = [0xC000_001D, 0x8000_0004, 0x406D_1388];
/// `Record::via`: the exception's address is in the module; its C++ throw info is; else the
/// number of the caller that is (1..)
pub(crate) const VIA_ADDRESS: u8 = 0;
pub(crate) const VIA_THROW_INFO: u8 = 255;

/// `UCL_TRACE_DRIVER_EXCEPTIONS=1`. Read once in `start`; the handler only asks whether it was.
static ON: OnceLock<bool> = OnceLock::new();

fn on() -> bool {
    ON.get() == Some(&true)
}

pub mod removal_dump;

/// The switches that put the front handler in place, for its log lines.
fn switches() -> &'static str {
    match (on(), removal_dump::on()) {
        (true, true) => "UCL_TRACE_DRIVER_EXCEPTIONS, UCL_DRIVER_REMOVAL_DUMP",
        (false, true) => "UCL_DRIVER_REMOVAL_DUMP",
        _ => "UCL_TRACE_DRIVER_EXCEPTIONS",
    }
}

/// The kind (`NAMES` index) of a module by its file name (UTF-16, any case).
pub(crate) fn kind_of_name(name: &[u16]) -> Option<u8> {
    NAMES.iter().position(|n| n.len() == name.len() && n.bytes().zip(name).all(|(a, &b)| b < 0x80 && (b as u8).eq_ignore_ascii_case(&a))).map(|k| k as u8)
}

struct TableSlot {
    base: AtomicUsize,
    size: AtomicUsize,
    kind: AtomicU8,
}

/// The modules' ranges: atomics only, read by the handler without a lock.
pub(crate) struct Table {
    slots: [TableSlot; TABLE_SLOTS],
}

impl Table {
    pub(crate) const fn new() -> Self {
        Self { slots: [const { TableSlot { base: AtomicUsize::new(0), size: AtomicUsize::new(0), kind: AtomicU8::new(0) } }; TABLE_SLOTS] }
    }

    /// The module `kind` is at `[base, base + size)`. A base already there is not added twice.
    pub(crate) fn add(&self, kind: u8, base: usize, size: usize) {
        if base == 0 || size == 0 || self.slots.iter().any(|s| s.base.load(Ordering::Acquire) == base) {
            return;
        }
        for s in &self.slots {
            if s.base.compare_exchange(0, base, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                // (size last: a reader takes the slot once its size is not 0)
                s.kind.store(kind, Ordering::Relaxed);
                s.size.store(size, Ordering::Release);
                return;
            }
        }
    }

    /// The module at `base` is unloaded.
    pub(crate) fn remove(&self, base: usize) {
        for s in &self.slots {
            if base != 0 && s.base.load(Ordering::Acquire) == base {
                s.size.store(0, Ordering::Release);
                s.base.store(0, Ordering::Release);
            }
        }
    }

    /// (kind, base) of the module holding `addr`.
    pub(crate) fn at(&self, addr: usize) -> Option<(u8, usize)> {
        self.slots.iter().find_map(|s| {
            let b = s.base.load(Ordering::Acquire);
            if b == 0 || addr < b {
                return None;
            }
            let n = s.size.load(Ordering::Acquire);
            (addr - b < n).then(|| (s.kind.load(Ordering::Relaxed), b))
        })
    }

    /// The driver or runtime module holding `addr`.
    pub(crate) fn driver_at(&self, addr: usize) -> Option<u8> {
        self.at(addr).map(|(k, _)| k).filter(|&k| (k as usize) < DRIVERS)
    }

    /// The driver or runtime module whose image starts at `base`.
    pub(crate) fn driver_based(&self, base: usize) -> Option<u8> {
        self.at(base).filter(|&(k, b)| b == base && (k as usize) < DRIVERS).map(|(k, _)| k)
    }

    /// `module+offset` for an address in a module of the table.
    pub(crate) fn describe(&self, addr: usize) -> Option<String> {
        self.at(addr).map(|(k, b)| format!("{}+{:#x}", NAMES[k as usize], addr - b))
    }

    /// The modules as the table has them, for the report.
    fn summary(&self) -> String {
        let mut parts = Vec::new();
        for (k, name) in NAMES.iter().enumerate().take(DRIVERS) {
            let here: Vec<String> = self
                .slots
                .iter()
                .filter(|s| s.kind.load(Ordering::Relaxed) as usize == k && s.base.load(Ordering::Acquire) != 0 && s.size.load(Ordering::Acquire) != 0)
                .map(|s| format!("{:#x}+{:#x}", s.base.load(Ordering::Relaxed), s.size.load(Ordering::Relaxed)))
                .collect();
            parts.push(if here.is_empty() { format!("{name} not loaded") } else { format!("{name} at {}", here.join(", ")) });
        }
        parts.join("; ")
    }
}

/// One exception, as the ring keeps it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Record {
    /// `crate::log::uptime()`
    pub(crate) at: f64,
    pub(crate) thread: u32,
    pub(crate) code: u32,
    pub(crate) address: usize,
    pub(crate) params: u32,
    pub(crate) info: [usize; 4],
    /// `NAMES` index of the module it counts for
    pub(crate) module: u8,
    pub(crate) via: u8,
    /// the thrown C++ type's decorated name, zero-terminated (empty: none)
    pub(crate) name: [u8; NAME],
    pub(crate) frames: [usize; FRAMES],
    pub(crate) nframes: u8,
}

impl Record {
    pub(crate) const EMPTY: Record = Record { at: 0.0, thread: 0, code: 0, address: 0, params: 0, info: [0; 4], module: 0, via: 0, name: [0; NAME], frames: [0; FRAMES], nframes: 0 };

    pub(crate) fn type_name(&self) -> &str {
        let n = self.name.iter().position(|&b| b == 0).unwrap_or(NAME);
        std::str::from_utf8(&self.name[..n]).unwrap_or("?")
    }

    /// The record as a log line: code, where, parameters, type, callers (`describe`: an address
    /// as `module+offset`).
    pub(crate) fn line(&self, describe: &mut impl FnMut(usize) -> String) -> String {
        let via = match self.via {
            VIA_ADDRESS => String::new(),
            VIA_THROW_INFO => format!(" (thrown with {}'s type)", NAMES[self.module as usize]),
            n => format!(" (raised by caller {n}, in {})", NAMES[self.module as usize]),
        };
        let n = (self.params as usize).min(4);
        let params = self.info[..n].iter().map(|v| format!("{v:#x}")).collect::<Vec<_>>().join(", ");
        let ty = match self.type_name() {
            "" => String::new(),
            t => format!(", type {t}"),
        };
        let frames = self.frames[..self.nframes as usize].iter().map(|&a| describe(a)).collect::<Vec<_>>().join(" < ");
        format!(
            "exception {:#010x} at {}{via} on thread {}; {} parameters [{params}]{ty}; frames: {frames}",
            self.code,
            describe(self.address),
            self.thread,
            self.params
        )
    }
}

struct Slot {
    /// 0: empty; `BUSY`: being written; else the record's number + 1
    stamp: AtomicU64,
    at: AtomicU64,
    thread: AtomicU32,
    code: AtomicU32,
    address: AtomicUsize,
    params: AtomicU32,
    info: [AtomicUsize; 4],
    module: AtomicU8,
    via: AtomicU8,
    name: [AtomicU64; NAME / 8],
    frames: [AtomicUsize; FRAMES],
    nframes: AtomicU8,
}

const BUSY: u64 = u64::MAX;

/// The last `RING` records, written without a lock or an allocation.
pub(crate) struct Ring {
    head: AtomicU64,
    dropped: AtomicU64,
    slots: [Slot; RING],
}

impl Ring {
    pub(crate) const fn new() -> Self {
        const S: Slot = Slot {
            stamp: AtomicU64::new(0),
            at: AtomicU64::new(0),
            thread: AtomicU32::new(0),
            code: AtomicU32::new(0),
            address: AtomicUsize::new(0),
            params: AtomicU32::new(0),
            info: [const { AtomicUsize::new(0) }; 4],
            module: AtomicU8::new(0),
            via: AtomicU8::new(0),
            name: [const { AtomicU64::new(0) }; NAME / 8],
            frames: [const { AtomicUsize::new(0) }; FRAMES],
            nframes: AtomicU8::new(0),
        };
        Self { head: AtomicU64::new(0), dropped: AtomicU64::new(0), slots: [S; RING] }
    }

    /// Records numbered so far (kept, overwritten or dropped).
    pub(crate) fn head(&self) -> u64 {
        self.head.load(Ordering::Acquire)
    }

    pub(crate) fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Keeps `r` (the handler's side: atomics only). Its number, or None when dropped.
    pub(crate) fn push(&self, r: &Record) -> Option<u64> {
        let seq = self.head.fetch_add(1, Ordering::AcqRel);
        let s = &self.slots[(seq % RING as u64) as usize];
        let cur = s.stamp.load(Ordering::Acquire);
        // (a slot being written, or holding a newer record: this one goes)
        if cur == BUSY || cur > seq || s.stamp.compare_exchange(cur, BUSY, Ordering::Acquire, Ordering::Relaxed).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        s.at.store(r.at.to_bits(), Ordering::Relaxed);
        s.thread.store(r.thread, Ordering::Relaxed);
        s.code.store(r.code, Ordering::Relaxed);
        s.address.store(r.address, Ordering::Relaxed);
        s.params.store(r.params, Ordering::Relaxed);
        for (d, v) in s.info.iter().zip(r.info) {
            d.store(v, Ordering::Relaxed);
        }
        s.module.store(r.module, Ordering::Relaxed);
        s.via.store(r.via, Ordering::Relaxed);
        for (d, c) in s.name.iter().zip(r.name.chunks_exact(8)) {
            d.store(u64::from_le_bytes(c.try_into().unwrap_or([0; 8])), Ordering::Relaxed);
        }
        for (d, &v) in s.frames.iter().zip(&r.frames) {
            d.store(v, Ordering::Relaxed);
        }
        s.nframes.store(r.nframes.min(FRAMES as u8), Ordering::Relaxed);
        s.stamp.store(seq + 1, Ordering::Release);
        Some(seq)
    }

    /// The records there are, (number, record), oldest first. One being written is left out.
    pub(crate) fn snapshot(&self) -> Vec<(u64, Record)> {
        let mut out = Vec::with_capacity(RING);
        for s in &self.slots {
            let first = s.stamp.load(Ordering::Acquire);
            if first == 0 || first == BUSY {
                continue;
            }
            let mut r = Record::EMPTY;
            r.at = f64::from_bits(s.at.load(Ordering::Relaxed));
            r.thread = s.thread.load(Ordering::Relaxed);
            r.code = s.code.load(Ordering::Relaxed);
            r.address = s.address.load(Ordering::Relaxed);
            r.params = s.params.load(Ordering::Relaxed);
            for (d, v) in r.info.iter_mut().zip(&s.info) {
                *d = v.load(Ordering::Relaxed);
            }
            r.module = s.module.load(Ordering::Relaxed);
            r.via = s.via.load(Ordering::Relaxed);
            for (d, v) in r.name.chunks_exact_mut(8).zip(&s.name) {
                d.copy_from_slice(&v.load(Ordering::Relaxed).to_le_bytes());
            }
            for (d, v) in r.frames.iter_mut().zip(&s.frames) {
                *d = v.load(Ordering::Relaxed);
            }
            r.nframes = s.nframes.load(Ordering::Relaxed).min(FRAMES as u8);
            fence(Ordering::Acquire);
            // (written over meanwhile: left out)
            if s.stamp.load(Ordering::Relaxed) == first {
                out.push((first - 1, r));
            }
        }
        out.sort_by_key(|&(n, _)| n);
        out
    }
}

pub(crate) static TABLE: Table = Table::new();
pub(crate) static RECORDS: Ring = Ring::new();

/// Whether `[p, p + len)` is committed and readable (VirtualQuery: a system call, no lock).
unsafe fn pages_readable(p: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    let Some(end) = p.checked_add(len) else { return false };
    let mut cur = p;
    while cur < end {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(cur as *const _, &mut m, std::mem::size_of_val(&m)) == 0 {
            return false;
        }
        if m.State != MEM_COMMIT || m.Protect == 0 || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 {
            return false;
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= cur {
            return false;
        }
        cur = next;
    }
    true
}

/// `out.len()` bytes at `at`, when they lie inside `[base, base + size)` and are readable.
unsafe fn read_in(base: usize, size: usize, at: usize, out: &mut [u8]) -> bool {
    let Some(end) = at.checked_add(out.len()) else { return false };
    if at < base || end > base.saturating_add(size) || !pages_readable(at, out.len()) {
        return false;
    }
    std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len());
    true
}

unsafe fn read_u32(base: usize, size: usize, at: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    read_in(base, size, at, &mut b).then(|| u32::from_le_bytes(b))
}

/// SizeOfImage from the PE32+ header of the image at `base`.
pub(crate) unsafe fn image_size(base: usize) -> Option<usize> {
    // (the headers' page; e_lfanew points into it)
    const HEADERS: usize = 0x1000;
    let mut mz = [0u8; 2];
    if !read_in(base, HEADERS, base, &mut mz) || mz != *b"MZ" {
        return None;
    }
    let nt = base + read_u32(base, HEADERS, base + 0x3C)? as usize;
    // signature, file header (20 bytes), optional header: magic, …, SizeOfImage at +56
    if read_u32(base, HEADERS, nt)? != 0x4550 {
        return None;
    }
    let opt = nt + 4 + 20;
    let mut magic = [0u8; 2];
    if !read_in(base, HEADERS, opt, &mut magic) || u16::from_le_bytes(magic) != 0x20B {
        return None;
    }
    Some(read_u32(base, HEADERS, opt + 56)? as usize).filter(|&s| s >= HEADERS)
}

/// The decorated name of the first catchable type of an x64 C++ throw (`throw_info` and the
/// image `base` it is relative to: ExceptionInformation[2], [3]) into `out`, zero-terminated and
/// cut at `out.len() - 1` bytes. Every read stays inside the image. The name's length (0: none).
pub(crate) unsafe fn throw_type_name(base: usize, throw_info: usize, out: &mut [u8]) -> usize {
    out.fill(0);
    if base == 0 || throw_info == 0 || out.is_empty() {
        return 0;
    }
    let Some(size) = image_size(base) else { return 0 };
    let rva = |at: usize| read_u32(base, size, at).filter(|&r| r != 0 && (r as usize) < size).map(|r| base + r as usize);
    // ThrowInfo { attributes, unwind, forward compat, catchable type array }; the array { count,
    // types[] }; CatchableType { properties, type descriptor, … }; TypeDescriptor { vftable,
    // spare, name[] }
    let Some(array) = rva(throw_info + 12) else { return 0 };
    if read_u32(base, size, array).is_none_or(|n| n == 0) {
        return 0;
    }
    let Some(first) = rva(array + 4) else { return 0 };
    let Some(td) = rva(first + 4) else { return 0 };
    let name = td + 16;
    let end = base + size;
    let mut n = 0;
    let room = out.len() - 1;
    while n < room && name + n < end {
        // (a page at a time: the name may end at the image's end)
        let page_end = ((name + n) | 0xFFF) + 1;
        let take = (room - n).min(page_end - (name + n)).min(end - (name + n));
        if !read_in(base, size, name + n, &mut out[n..n + take]) {
            break;
        }
        if let Some(z) = out[n..n + take].iter().position(|&b| b == 0) {
            n += z;
            out[n..].fill(0);
            return n;
        }
        n += take;
    }
    out[n..].fill(0);
    n
}

/// The calls that led to `ctx`, raw return addresses, `ctx`'s own first, into `out` (at most
/// `limit`); how many. Stays inside the current thread's stack (the handler runs on the faulting
/// thread).
unsafe fn walk(ctx: &CONTEXT, out: &mut [usize; FRAMES], limit: usize) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    let (mut lo, mut hi) = (0usize, 0usize);
    windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi);
    let in_stack = |v: u64| (v as usize) >= lo && (v as usize).saturating_add(8) <= hi;
    // (a CONTEXT is 16-byte aligned: the unwinder moves XMM registers with aligned moves)
    #[repr(align(16))]
    struct Aligned(CONTEXT);
    let mut copy = Aligned(*ctx);
    let c = &mut copy.0;
    let mut n = 0;
    while n < limit.min(FRAMES) {
        let (rip, rsp) = (c.Rip, c.Rsp);
        if rip == 0 {
            break;
        }
        out[n] = rip as usize;
        n += 1;
        if !in_stack(rsp) {
            break;
        }
        let mut base = 0u64;
        let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
        if f.is_null() {
            // a leaf function: the return address is at RSP
            c.Rip = (rsp as *const u64).read_unaligned();
            c.Rsp = rsp + 8;
        } else {
            // a frame register (UNWIND_INFO byte 3, low nibble) has to point into the stack
            let info = (base + (*f).Anonymous.UnwindData as u64) as *const u8;
            let fp = (*info.add(3) & 0xF) as usize;
            let regs = [c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15];
            if fp != 0 && !in_stack(regs[fp]) {
                break;
            }
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, rip, f, c, &mut data, &mut frame, std::ptr::null_mut());
        }
        if c.Rsp <= rsp {
            break;
        }
    }
    n
}

thread_local! {
    /// The handler is in `note` on this thread (an exception inside it is not followed).
    static IN_NOTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `front`'s handler is in place: the crash handler's call leaves the exceptions to it.
static FRONT: AtomicBool = AtomicBool::new(false);
/// when `front` put it there (`crate::log::uptime()` bits)
static FRONT_AT: AtomicU64 = AtomicU64::new(0);

/// The crash handler's call (the end of the vectored chain): `rec` is kept when it comes from the
/// driver or the runtime, until `front` takes over. With the switch off, one load.
pub(crate) unsafe fn note(rec: &EXCEPTION_RECORD, ctx: &CONTEXT) {
    if !on() || FRONT.load(Ordering::Acquire) {
        return;
    }
    note_here(rec, ctx);
}

/// The crash handler's call for `UCL_DRIVER_REMOVAL_DUMP`, until `front` takes over. With the
/// switch off, one load.
pub(crate) unsafe fn note_removal(info: *mut EXCEPTION_POINTERS) {
    if !removal_dump::on() || FRONT.load(Ordering::Acquire) {
        return;
    }
    removal_dump::check(info);
}

unsafe fn note_here(rec: &EXCEPTION_RECORD, ctx: &CONTEXT) {
    if IN_NOTE.get() {
        return;
    }
    IN_NOTE.set(true);
    note_in(&TABLE, &RECORDS, rec, ctx, crate::log::uptime());
    IN_NOTE.set(false);
}

/// `front`'s vectored handler: records (the record first: the removal's report prints the ring),
/// looks for the removal, and leaves the exception to the next handler.
unsafe extern "system" fn front_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if !info.is_null() && !(*info).ExceptionRecord.is_null() && !(*info).ContextRecord.is_null() {
        if on() {
            note_here(&*(*info).ExceptionRecord, &*(*info).ContextRecord);
        }
        removal_dump::check(info);
    }
    0 // EXCEPTION_CONTINUE_SEARCH
}

/// With either switch on, once the device is made: a handler at the front of the vectored chain,
/// ahead of one the driver may have added with the device (that one could take an exception and
/// go on before the crash handler's saw it). It records from then on, the crash handler's no more.
pub fn front() {
    if !on() && !removal_dump::on() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        let now = crate::log::uptime();
        if windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(front_handler)).is_null() {
            crate::xlog_warn!("{}: no handler at the front of the vectored chain (the crash handler's records; a handler ahead of it may take exceptions unseen)", switches());
            return;
        }
        FRONT_AT.store(now.to_bits(), Ordering::Relaxed);
        FRONT.store(true, Ordering::Release);
        crate::xlog_info!("{}: a handler at the front of the vectored chain records from {now:.3} s (after the device was made); modules now: {}", switches(), TABLE.summary());
    });
}

/// Which handler records, for the report.
fn front_state() -> String {
    if FRONT.load(Ordering::Acquire) {
        format!("the front of the vectored chain since {:.3} s", f64::from_bits(FRONT_AT.load(Ordering::Relaxed)))
    } else {
        "the crash handler's, at the end of the vectored chain (one ahead may take exceptions unseen)".to_string()
    }
}

/// `note` with its table and ring. Whether it kept a record.
pub(crate) unsafe fn note_in(table: &Table, ring: &Ring, rec: &EXCEPTION_RECORD, ctx: &CONTEXT, now: f64) -> bool {
    let code = rec.ExceptionCode as u32;
    let addr = rec.ExceptionAddress as usize;
    let mut frames = [0usize; FRAMES];
    let mut nframes = 0;
    let mut hit = table.driver_at(addr).map(|k| (k, VIA_ADDRESS));
    if hit.is_none() && code == CPP && rec.NumberParameters >= 4 {
        hit = table.driver_based(rec.ExceptionInformation[3]).map(|k| (k, VIA_THROW_INFO));
    }
    // (an overflowed stack has no room for the walk)
    let walkable = code != STACK_OVERFLOW;
    if hit.is_none() {
        if !walkable || NOT_WALKED.contains(&code) {
            return false;
        }
        // the first callers only; the whole stack again for one that counts
        nframes = walk(ctx, &mut frames, CALLER_DEPTH + 1);
        hit = frames[1..nframes.max(1)].iter().enumerate().find_map(|(i, &a)| table.driver_at(a).map(|k| (k, i as u8 + 1)));
        if hit.is_some() {
            nframes = walk(ctx, &mut frames, FRAMES);
        }
    } else if walkable {
        nframes = walk(ctx, &mut frames, FRAMES);
    }
    let Some((module, via)) = hit else { return false };
    let mut r = Record::EMPTY;
    r.at = now;
    r.thread = windows_sys::Win32::System::Threading::GetCurrentThreadId();
    r.code = code;
    r.address = addr;
    r.params = rec.NumberParameters;
    r.info.copy_from_slice(&rec.ExceptionInformation[..4]);
    r.module = module;
    r.via = via;
    if code == CPP && rec.NumberParameters >= 4 {
        throw_type_name(rec.ExceptionInformation[3], rec.ExceptionInformation[2], &mut r.name);
    }
    r.frames = frames;
    r.nframes = nframes as u8;
    ring.push(&r).is_some()
}

/// An address as `module+offset`: the table's modules without asking the loader.
fn describe(addr: usize) -> String {
    TABLE.describe(addr).unwrap_or_else(|| crate::modules::describe_address(addr))
}

/// An address as the table has it, else bare: for a thread that may hold a lock the loader's
/// holder waits for (`removal_dump`).
pub(crate) fn describe_known(addr: usize) -> String {
    TABLE.describe(addr).unwrap_or_else(|| format!("{addr:#x}"))
}

/// What the live log has written: the next record's number, and how many per module.
pub(crate) struct Live {
    next: u64,
    per_module: [u32; DRIVERS],
}

impl Live {
    pub(crate) const fn new() -> Self {
        Self { next: 0, per_module: [0; DRIVERS] }
    }

    /// The lines for the records since the last call: the first `LIVE_CAP` per module, and how
    /// many the ring no longer had.
    pub(crate) fn drain(&mut self, ring: &Ring, describe: &mut impl FnMut(usize) -> String) -> Vec<String> {
        let head = ring.head();
        if head == self.next {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut seen = 0;
        for (n, r) in ring.snapshot().into_iter().filter(|&(n, _)| n >= self.next && n < head) {
            seen += 1;
            let k = (r.module as usize).min(DRIVERS - 1);
            self.per_module[k] += 1;
            if self.per_module[k] <= LIVE_CAP {
                let last = if self.per_module[k] == LIVE_CAP { format!(" (the last of {} logged as it comes; the ring keeps the rest for the report)", NAMES[k]) } else { String::new() };
                out.push(format!("driver exception #{n} at {:.3} s: {}{last}", r.at, r.line(describe)));
            }
        }
        let missed = (head - self.next).saturating_sub(seen);
        if missed != 0 {
            out.push(format!("driver exceptions: {missed} more not logged as they came (overwritten, dropped or still being written)"));
        }
        self.next = head;
        out
    }
}

/// The ring for a report, newest last, with each record's age at `now`.
pub(crate) fn report_lines(ring: &Ring, now: f64, describe: &mut impl FnMut(usize) -> String) -> Vec<String> {
    let records = ring.snapshot();
    let mut out = vec![format!("{} kept of {} seen ({} dropped while their slot was written), newest last", records.len(), ring.head(), ring.dropped())];
    for (n, r) in &records {
        out.push(format!("#{n} {:+.3} s: {}", r.at - now, r.line(describe)));
    }
    out
}

/// The record number the last report went up to (u64::MAX: none yet).
static REPORTED: AtomicU64 = AtomicU64::new(u64::MAX);

/// With the switch on: the whole ring into the log, for `why` ("the removal", "the crash", "the
/// end"). `only_new`: not again when a report has been printed and nothing came since.
pub fn log_report(why: &str, only_new: bool) {
    log_report_by(why, only_new, &mut describe);
}

/// `log_report` with the addresses named by `describe`.
pub(crate) fn log_report_by(why: &str, only_new: bool, describe: &mut impl FnMut(usize) -> String) {
    if !on() {
        return;
    }
    let head = RECORDS.head();
    let last = REPORTED.swap(head, Ordering::AcqRel);
    if only_new && last != u64::MAX && last == head {
        return;
    }
    let now = crate::log::uptime();
    crate::xlog_error!("driver exceptions at {why} ({now:.3} s; UCL_TRACE_DRIVER_EXCEPTIONS): modules {}", TABLE.summary());
    crate::xlog_error!(
        "driver exceptions: kept are those at an address in these modules, of a C++ type of theirs, or with one of them among their first {CALLER_DEPTH} callers; recorded by {}",
        front_state()
    );
    for line in report_lines(&RECORDS, now, describe) {
        crate::xlog_error!("driver exceptions: {line}");
    }
}

#[repr(C)]
struct UnicodeString {
    length: u16,
    maximum: u16,
    buffer: *const u16,
}

/// LDR_DLL_NOTIFICATION_DATA (the same for loads and unloads)
#[repr(C)]
struct DllNotification {
    flags: u32,
    full_name: *const UnicodeString,
    base_name: *const UnicodeString,
    base: usize,
    size: u32,
}

/// The loader's notification, under its lock: atomics only.
unsafe extern "system" fn on_dll(reason: u32, data: *const DllNotification, _context: *mut std::ffi::c_void) {
    if data.is_null() {
        return;
    }
    let d = &*data;
    match reason {
        // LDR_DLL_NOTIFICATION_REASON_LOADED
        1 if !d.base_name.is_null() && !(*d.base_name).buffer.is_null() => {
            let n = &*d.base_name;
            let name = std::slice::from_raw_parts(n.buffer, n.length as usize / 2);
            if let Some(k) = kind_of_name(name) {
                TABLE.add(k, d.base, d.size as usize);
            }
        }
        // …_UNLOADED
        2 => TABLE.remove(d.base),
        _ => {}
    }
}

/// From `install_crash_handler`: reads the switches; with this one on, the loader's notification,
/// the modules loaded already and the thread of the live log (`removal_dump::arm`: the other).
pub fn start() {
    let on = *ON.get_or_init(|| matches!(std::env::var("UCL_TRACE_DRIVER_EXCEPTIONS").ok().as_deref().map(str::trim), Some("1" | "true" | "on")));
    removal_dump::arm();
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !on || STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    unsafe {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        type Register = unsafe extern "system" fn(u32, unsafe extern "system" fn(u32, *const DllNotification, *mut std::ffi::c_void), *mut std::ffi::c_void, *mut *mut std::ffi::c_void) -> i32;
        let ntdll = GetModuleHandleW(windows_sys::w!("ntdll.dll"));
        let mut registered = false;
        if let Some(f) = (!ntdll.is_null()).then(|| GetProcAddress(ntdll, b"LdrRegisterDllNotification\0".as_ptr())).flatten() {
            // (never unregistered: the cookie is not kept)
            let mut cookie = std::ptr::null_mut();
            registered = std::mem::transmute::<_, Register>(f)(0, on_dll, std::ptr::null_mut(), &mut cookie) >= 0;
        }
        // (after the notification: a module loaded in between is in one of the two)
        for (k, name) in NAMES.iter().enumerate() {
            let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
            let h = GetModuleHandleW(wide.as_ptr());
            if !h.is_null() {
                if let Some(size) = image_size(h as usize) {
                    TABLE.add(k as u8, h as usize, size);
                }
            }
        }
        crate::xlog_info!(
            "UCL_TRACE_DRIVER_EXCEPTIONS: exceptions of the driver and the runtime are kept (the first {LIVE_CAP} per module logged); loader notification {}; modules now: {}",
            if registered { "on" } else { "NOT available (only modules loaded by now)" },
            TABLE.summary()
        );
    }
    let _ = std::thread::Builder::new().name("ucl-driver-exceptions".into()).spawn(|| {
        let mut live = Live::new();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            for line in live.drain(&RECORDS, &mut describe) {
                crate::xlog_warn!("{line}");
            }
        }
    });
}

#[cfg(test)]
mod tests;
