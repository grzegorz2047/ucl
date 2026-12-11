//! `UCL_NV_SHADER_HEAP=1` (Windows, NVIDIA): samples the NVIDIA user-mode driver's D3D12 shader
//! code heaps, read-only, to decide whether a quiet device removal is the heap passing its cap.
//!
//! A repro on the PC showed nvwgf2umx.dll removing the device (0x887A0005, "D3D12: Removing
//! Device.", inside ExecuteCommandLists) once a heap's high-water passes its 512 MiB cap: the
//! deferred growth path raises the high-water past the cap, and the next commit fails. Layout,
//! offsets and checks are from `.work/shader-heap/heap-sampler-spec.md` and hold for one driver
//! build only (`BUILD_*`): with any other build, or no nvwgf2umx.dll (the PS5), one line says why
//! and nothing else runs.
//!
//! * `start`, once UCL's device is made: the gate (the loaded module's PE header), then a thread
//!   that scans the process's committed private read-write memory once (`scan`, the title's
//!   memory left out) for the driver's device objects (key: the device vtable, accepted when
//!   `[dev+0x22e90] == dev`) and heap objects (the heap vtable, a cross-check), and from then on
//!   samples every `INTERVAL` (`Sampler::tick`): each heap re-found from the device, the seven
//!   hard checks (`check_heap`), one line per heap when a value changed or every `QUIET`.
//! * `removal_sample` from `removal_dump`'s first match, before its child starts: a sample onto
//!   the stack (no allocation, no lock; reads only through ReadProcessMemory), logged after the
//!   child with a verdict (`verdict`); `log_now` from the device-removed report.
//!
//! Every read goes through ReadProcessMemory on our own process, so a page that went away fails
//! softly. The driver's heap lock is never taken. Off by default: `on` is one load.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

/// The one driver build the offsets are for (the loaded module's PE header).
pub(crate) const BUILD_TIMESTAMP: u32 = 0x6b00_e51b;
pub(crate) const BUILD_SIZE: u32 = 0x058a_7000;
pub(crate) const BUILD_CHECKSUM: u32 = 0x0588_1b94;
const DLL: &str = "nvwgf2umx.dll";
/// PCI vendor of NVIDIA
const NVIDIA: u32 = 0x10DE;

/// RVAs in that build
pub(crate) const RVA_DEVICE_VTABLE: usize = 0x3d0_caa0;
pub(crate) const RVA_HEAP_VTABLE: usize = 0x3d1_7b70;
pub(crate) const RVA_NAME_SHARED: usize = 0x165_25d0;
pub(crate) const RVA_NAME_COMPUTE: usize = 0x165_25e0;
pub(crate) const RVA_NAME_GRAPHICS: usize = 0x165_25f0;
pub(crate) const RVA_FREE_CRT: usize = 0x1d_2980;
pub(crate) const RVA_FREE_POOL: usize = 0x1d_2970;

/// Heap object fields (spec 1.1).
pub(crate) mod heap {
    pub const DEV: usize = 0x08;
    pub const CAP: usize = 0x10;
    pub const GPU_BASE: usize = 0x18;
    pub const FLAG28: usize = 0x28;
    pub const BACKING: usize = 0x30;
    pub const HW: usize = 0x38;
    pub const LIST: usize = 0x40;
    pub const OPT_TOTAL: usize = 0x60;
    pub const OPT_LIMIT: usize = 0x68;
    pub const PCT: usize = 0x70;
    pub const DEV2: usize = 0x78;
    pub const SLOT: usize = 0x80;
    pub const DESC8: usize = 0x84;
    pub const COMPUTE: usize = 0x88;
    pub const NAME: usize = 0x90;
    pub const LOCK_COUNT: usize = 0xa0;
    pub const OWNING_THREAD: usize = 0xa8;
    pub const INIT_FLAGS: usize = 0xd1;
    /// before the object: the allocator's header size (u32) and free function
    pub const HEADER: usize = 0x10;
    pub const FREE_FN: usize = 0x08;
}

/// Device object fields (spec 1.5, 1.6, 3.3).
pub(crate) mod device {
    pub const SELF: usize = 0x2_2e90;
    pub const MGR: usize = 0x2_1e68;
    pub const E670: usize = 0xe670;
    pub const SETTINGS: usize = 0x11a0;
    pub const OVERRIDE_ON: usize = 0xa1;
    pub const OVERRIDE_CAP: usize = 0x280;
    pub const S284: usize = 0x284;
}

/// Backing allocation fields: A = [B] (spec 1.3).
pub(crate) mod backing {
    pub const BYTES: usize = 0x40;
    pub const DESC: usize = 0xe8;
    pub const FLAGS: usize = 0x230;
}

/// Between two samples.
const INTERVAL: Duration = Duration::from_secs(10);
/// A heap's line is written at least this often (seconds), else only when a value changed.
const QUIET: f64 = 60.0;
/// Devices kept, and heaps sampled at the removal.
pub(crate) const MAX_DEVICES: usize = 8;
pub(crate) const MAX_HEAPS: usize = 2 * MAX_DEVICES;
/// Scan reads (spec 2: at most 1 MiB).
const CHUNK: usize = 1 << 20;
/// Candidate addresses kept per key (all are counted).
const MAX_CANDIDATES: usize = 4096;
/// Rescans when no accepted device is live (devices are kept, and their heaps re-found on every
/// sample, so a rescan can only add a device): at most this many, this far apart (seconds).
const RESCANS: u32 = 10;
const RESCAN_EVERY: f64 = 60.0;
/// Bytes one scan reads at most (a later scan runs in a process of many GiB).
pub(crate) const SCAN_BUDGET: u64 = 4 << 30;
/// Steps of the block walk at the removal (spec 3.4), and its time per heap.
const WALK_LIMIT: u64 = 1_000_000;
const WALK_BUDGET: Duration = Duration::from_millis(100);
/// The driver's growth factor (the f32 at 0x3d418a4) and rounding (spec 1.2).
const GROWTH: f32 = 1.05;
const GROWTH_ROUND: u64 = 0x1_0000;

/// On: the gate passed and the thread runs.
static ON: AtomicBool = AtomicBool::new(false);
static KEYS: OnceLock<Keys> = OnceLock::new();
/// Accepted driver devices (only the sampler thread adds), labelled `dev#<index>`.
static DEVICES: [AtomicUsize; MAX_DEVICES] = [const { AtomicUsize::new(0) }; MAX_DEVICES];
static NDEVICES: AtomicUsize = AtomicUsize::new(0);
/// The peak high-water in bytes, per device and heap slot (0: [mgr+8], 1: [mgr+0x10]).
static PEAK: [AtomicU64; MAX_HEAPS] = [const { AtomicU64::new(0) }; MAX_HEAPS];

/// Whether the sampler runs (one load).
pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// `UCL_NV_SHADER_HEAP` read.
pub(crate) fn switch_on(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1" | "true" | "on"))
}

// ---------------------------------------------------------------------------------------------
// reading memory

/// Reads of the process's memory that fail softly.
pub(crate) trait Mem {
    /// All of `out` from `at`, or false.
    fn read(&self, at: usize, out: &mut [u8]) -> bool;
    fn u64(&self, at: usize) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read(at, &mut b).then(|| u64::from_le_bytes(b))
    }
    fn u32(&self, at: usize) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read(at, &mut b).then(|| u32::from_le_bytes(b))
    }
    fn u8(&self, at: usize) -> Option<u8> {
        let mut b = [0u8; 1];
        self.read(at, &mut b).then_some(b[0])
    }
    fn ptr(&self, at: usize) -> Option<usize> {
        self.u64(at).map(|v| v as usize)
    }
}

/// ReadProcessMemory on our own process: a page that is gone or not readable fails the read,
/// never faults.
pub(crate) struct Rpm;

impl Mem for Rpm {
    fn read(&self, at: usize, out: &mut [u8]) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        if at < 0x1_0000 || out.is_empty() || at.checked_add(out.len()).is_none() {
            return false;
        }
        let mut n = 0usize;
        // SAFETY: the kernel copies into `out` (ours, `out.len()` bytes) and checks the source.
        unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, out.as_mut_ptr() as *mut _, out.len(), &mut n) != 0 && n == out.len() }
    }
}

// ---------------------------------------------------------------------------------------------
// the gate

/// What the gate compares in the module's PE header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PeStamp {
    pub timestamp: u32,
    pub size: u32,
    pub checksum: u32,
}

/// The stamp from the first bytes of a mapped PE32+ image (DOS header, NT headers).
pub(crate) fn pe_stamp(head: &[u8]) -> Option<PeStamp> {
    let u16_at = |o: usize| head.get(o..o + 2).map(|b| u16::from_le_bytes([b[0], b[1]]));
    let u32_at = |o: usize| head.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    if head.get(..2)? != b"MZ" {
        return None;
    }
    let nt = u32_at(0x3c)? as usize;
    if head.get(nt..nt + 4)? != b"PE\0\0" {
        return None;
    }
    let opt = nt + 24;
    // (PE32+ only: SizeOfImage at +56, CheckSum at +64 of the optional header)
    if u16_at(opt)? != 0x20b {
        return None;
    }
    Some(PeStamp { timestamp: u32_at(nt + 8)?, size: u32_at(opt + 56)?, checksum: u32_at(opt + 64)? })
}

/// Ok when the stamp is the build the offsets are for; else the reason it is off.
pub(crate) fn gate(stamp: Option<PeStamp>) -> Result<(), String> {
    match stamp {
        None => Err(format!("{DLL}: no PE32+ header readable")),
        Some(s) if s.timestamp == BUILD_TIMESTAMP && s.size == BUILD_SIZE => Ok(()),
        Some(s) => Err(format!("unsupported driver build {:#x}/{:#x}", s.timestamp, s.size)),
    }
}

/// The driver module's base and stamp, when loaded.
fn driver_module() -> Result<(usize, Option<PeStamp>), String> {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    let name: Vec<u16> = DLL.encode_utf16().chain([0]).collect();
    // SAFETY: a zero-terminated name; no reference is taken.
    let base = unsafe { GetModuleHandleW(name.as_ptr()) } as usize;
    if base == 0 {
        return Err(format!("{DLL} is not loaded"));
    }
    let mut head = [0u8; 0x400];
    let stamp = Rpm.read(base, &mut head).then(|| pe_stamp(&head)).flatten();
    Ok((base, stamp))
}

// ---------------------------------------------------------------------------------------------
// keys and checks

/// The driver's base and the values derived from it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Keys {
    pub base: usize,
}

/// Which heap a name constant says.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Kind {
    #[default]
    Shared,
    Graphics,
    Compute,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Shared => "Shared",
            Kind::Graphics => "Graphics",
            Kind::Compute => "Compute",
        }
    }
}

impl Keys {
    pub(crate) fn device_vtable(&self) -> u64 {
        (self.base + RVA_DEVICE_VTABLE) as u64
    }
    pub(crate) fn heap_vtable(&self) -> u64 {
        (self.base + RVA_HEAP_VTABLE) as u64
    }
    pub(crate) fn kind_of(&self, name: usize) -> Option<Kind> {
        match name.checked_sub(self.base)? {
            RVA_NAME_SHARED => Some(Kind::Shared),
            RVA_NAME_COMPUTE => Some(Kind::Compute),
            RVA_NAME_GRAPHICS => Some(Kind::Graphics),
            _ => None,
        }
    }
    /// "crt", "pool" or the RVA of a free function
    pub(crate) fn free_fn(&self, f: usize) -> String {
        match f.wrapping_sub(self.base) {
            RVA_FREE_CRT => "crt".into(),
            RVA_FREE_POOL => "pool".into(),
            _ => format!("{f:#x} (neither)"),
        }
    }
}

/// A hard check that failed (`check` 1..=7, H1..H7), or a read it needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Failed {
    pub check: u8,
    pub unreadable: bool,
}

impl Failed {
    /// a bit per kind, for logging each once
    pub(crate) fn bit(self) -> u32 {
        1 << (self.check as u32 * 2 + self.unreadable as u32)
    }
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "H{}{}", self.check, if self.unreadable { " (unreadable)" } else { "" })
    }
}

/// A heap that passed H1..H7.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HeapRef {
    pub h: usize,
    pub dev: usize,
    pub mgr: usize,
    pub kind: Kind,
    /// [mgr+8] == [mgr+0x10]
    pub shared: bool,
}

/// `[h+0x68]` as the constructor sets it from the cap and the percentage (H7; the multiply wraps
/// in u64 as the driver's `imul` does).
pub(crate) fn opt_limit_for(cap: u64, pct: u32) -> u64 {
    ((pct.wrapping_add(100) as u64).wrapping_mul(cap) / 100).wrapping_sub(cap)
}

/// The hard checks H1..H7 of spec 3.1, in order.
pub(crate) fn check_heap(m: &impl Mem, k: &Keys, h: usize) -> Result<HeapRef, Failed> {
    let fail = |check: u8| Failed { check, unreadable: false };
    let unreadable = |check: u8| Failed { check, unreadable: true };
    let at = |o: usize| h.wrapping_add(o);
    // H1 the vtable
    if m.u64(h).ok_or(unreadable(1))? != k.heap_vtable() {
        return Err(fail(1));
    }
    // H2 the name
    let kind = k.kind_of(m.ptr(at(heap::NAME)).ok_or(unreadable(2))?).ok_or(fail(2))?;
    // H3 not torn down
    let cap = m.u64(at(heap::CAP)).ok_or(unreadable(3))?;
    if cap == 0 {
        return Err(fail(3));
    }
    // H4 the device, live
    let dev = m.ptr(at(heap::DEV)).ok_or(unreadable(4))?;
    if m.ptr(at(heap::DEV2)).ok_or(unreadable(4))? != dev {
        return Err(fail(4));
    }
    if m.u64(dev).ok_or(unreadable(4))? != k.device_vtable() || m.ptr(dev.wrapping_add(device::SELF)).ok_or(unreadable(4))? != dev {
        return Err(fail(4));
    }
    // H5 the manager holds it
    let mgr = m.ptr(dev.wrapping_add(device::MGR)).ok_or(unreadable(5))?;
    if mgr == 0 {
        return Err(fail(5));
    }
    let owner = m.ptr(mgr).ok_or(unreadable(5))?;
    let (a, b) = (m.ptr(mgr.wrapping_add(8)).ok_or(unreadable(5))?, m.ptr(mgr.wrapping_add(0x10)).ok_or(unreadable(5))?);
    if owner != dev || (a != h && b != h) {
        return Err(fail(5));
    }
    // H6 the name matches the slot
    let compute = m.u8(at(heap::COMPUTE)).ok_or(unreadable(6))?;
    let ok = match kind {
        Kind::Shared => a == h && b == h && compute == 0,
        Kind::Graphics => a == h && b != h && compute == 0,
        Kind::Compute => b == h && compute == 1 && m.u32(at(heap::DESC8)).ok_or(unreadable(6))? == 0,
    };
    if !ok {
        return Err(fail(6));
    }
    // H7 the optional limit from the cap
    let pct = m.u32(at(heap::PCT)).ok_or(unreadable(7))?;
    if m.u64(at(heap::OPT_LIMIT)).ok_or(unreadable(7))? != opt_limit_for(cap, pct) {
        return Err(fail(7));
    }
    Ok(HeapRef { h, dev, mgr, kind, shared: a == b })
}

/// The soft checks of spec 3.2 that failed, in words (empty: all hold).
pub(crate) fn soft_checks(m: &impl Mem, k: &Keys, h: usize) -> Vec<&'static str> {
    let mut out = Vec::new();
    if m.u32(h.wrapping_sub(heap::HEADER)) != Some(0x10) {
        out.push("header size");
    }
    let f = m.ptr(h.wrapping_sub(heap::FREE_FN)).unwrap_or(0);
    if f != k.base + RVA_FREE_CRT && f != k.base + RVA_FREE_POOL {
        out.push("free function");
    }
    if m.u8(h.wrapping_add(heap::INIT_FLAGS)).is_none_or(|v| v & 1 == 0) {
        out.push("lock not initialised");
    }
    let s = h.wrapping_add(heap::LIST);
    let (tail, head) = (m.ptr(s).unwrap_or(0), m.ptr(s + 8).unwrap_or(0));
    if m.ptr(tail.wrapping_add(8)) != Some(s) || m.ptr(head) != Some(s) {
        out.push("block list ends");
    }
    if m.u32(h.wrapping_add(heap::FLAG28)).is_none_or(|v| v > 1) {
        out.push("+0x28 not 0/1");
    }
    if m.u32(h.wrapping_add(heap::SLOT)) != Some(0) {
        out.push("+0x80 not 0");
    }
    out
}

/// Whether `dev` is a live driver device: its vtable and `[dev+0x22e90] == dev`.
pub(crate) fn device_live(m: &impl Mem, k: &Keys, dev: usize) -> bool {
    m.u64(dev) == Some(k.device_vtable()) && m.ptr(dev.wrapping_add(device::SELF)) == Some(dev)
}

/// The heap mode from the manager's raw slots `[mgr+8]`, `[mgr+0x10]` (spec 1.5): shared only
/// when both hold the same heap; one heap with the second slot 0 is `single`.
pub(crate) fn mode(a: usize, b: usize) -> &'static str {
    match (a, b) {
        (0, _) => "none",
        _ if a == b => "shared",
        (_, 0) => "single",
        _ => "split",
    }
}

/// The device's manager and its heaps ([mgr+8], [mgr+0x10]; 0 when none or the same as the
/// first), when it has a manager.
pub(crate) fn heaps_of(m: &impl Mem, dev: usize) -> Option<(usize, [usize; 2])> {
    let mgr = m.ptr(dev.wrapping_add(device::MGR))?;
    if mgr == 0 {
        return None;
    }
    let (a, b) = (m.ptr(mgr.wrapping_add(8))?, m.ptr(mgr.wrapping_add(0x10))?);
    Some((mgr, [a, if b == a { 0 } else { b }]))
}

// ---------------------------------------------------------------------------------------------
// one sample

/// What the backing allocation says (spec 1.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Backing {
    /// B = [h+0x30]
    pub b: usize,
    pub committed: u64,
    /// `[A+0x230] & 4`: the committed size is in pages of the descriptor
    pub pages: bool,
    /// its first 16 bytes; u32 [0] is the max pages
    pub desc_bytes: Option<[u8; 16]>,
}

impl Backing {
    pub(crate) fn max_pages(&self) -> Option<u32> {
        self.desc_bytes.map(|d| u32::from_le_bytes([d[0], d[1], d[2], d[3]]))
    }
    /// u32 [desc+8], u8 [desc+0xc]
    pub(crate) fn desc_hi(&self) -> Option<(u32, u8)> {
        self.desc_bytes.map(|d| (u32::from_le_bytes([d[8], d[9], d[10], d[11]]), d[12]))
    }
}

/// The committed size as slot 1 (0x5db370) computes it, from `[A+0x230]`, u32 `[[A+0xe8]+4]`
/// and u64 `[A+0x40]`.
pub(crate) fn committed_size(flags: u8, desc_pages: u32, a_bytes: u64) -> u64 {
    if flags & 4 != 0 {
        (desc_pages as u64) << 12
    } else {
        a_bytes
    }
}

/// The backing B (0: nothing committed yet); None when a read failed.
pub(crate) fn read_backing(m: &impl Mem, b: usize) -> Option<Backing> {
    if b == 0 {
        return Some(Backing::default());
    }
    let a = m.ptr(b)?;
    let flags = m.u8(a.wrapping_add(backing::FLAGS))?;
    let desc = m.ptr(a.wrapping_add(backing::DESC))?;
    let mut bytes = [0u8; 16];
    let desc_bytes = (desc != 0 && m.read(desc, &mut bytes)).then_some(bytes);
    let pages = flags & 4 != 0;
    let desc_pages = match desc_bytes {
        Some(d) => u32::from_le_bytes([d[4], d[5], d[6], d[7]]),
        None if pages => return None,
        None => 0,
    };
    let a_bytes = if pages { 0 } else { m.u64(a.wrapping_add(backing::BYTES))? };
    Some(Backing { b, committed: committed_size(flags, desc_pages, a_bytes), pages, desc_bytes })
}

/// One heap at one moment (spec 3.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sample {
    pub heap: HeapRef,
    pub cap: u64,
    /// the high-water in bytes (`[h+0x38]` is in 256-byte units)
    pub hw: u64,
    /// None: the backing could not be read
    pub backing: Option<Backing>,
    pub opt_total: u64,
    pub opt_limit: u64,
    pub gpu_base: u64,
}

/// A checked heap's fields.
pub(crate) fn sample(m: &impl Mem, r: HeapRef) -> Option<Sample> {
    let at = |o: usize| r.h.wrapping_add(o);
    Some(Sample {
        heap: r,
        cap: m.u64(at(heap::CAP))?,
        hw: (m.u32(at(heap::HW))? as u64) << 8,
        backing: read_backing(m, m.ptr(at(heap::BACKING))?),
        opt_total: m.u64(at(heap::OPT_TOTAL))?,
        opt_limit: m.u64(at(heap::OPT_LIMIT))?,
        gpu_base: m.u64(at(heap::GPU_BASE))?,
    })
}

/// The derived values (spec 3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Flags {
    /// hw > committed (None: committed unknown)
    pub pending: Option<bool>,
    /// hw > cap: the next commit fails
    pub over: bool,
    /// the next growth through the deferred path passes the cap
    pub armed: bool,
    pub next_grow_min: u64,
    pub headroom: i64,
}

/// The smallest size the next growth asks for: `roundup((u64)trunc((f32)hw * 1.05f), 64 KiB)`
/// (spec 3.3; the driver truncates to u32, the same below 4 GiB).
pub(crate) fn next_grow_min(hw: u64) -> u64 {
    let t = (hw as f32 * GROWTH) as u64;
    t.div_ceil(GROWTH_ROUND) * GROWTH_ROUND
}

pub(crate) fn flags(hw: u64, committed: Option<u64>, cap: u64) -> Flags {
    let next = next_grow_min(hw);
    Flags { pending: committed.map(|c| hw > c), over: hw > cap, armed: next > cap, next_grow_min: next, headroom: cap as i64 - hw as i64 }
}

impl Sample {
    pub(crate) fn flags(&self) -> Flags {
        flags(self.hw, self.backing.map(|b| b.committed), self.cap)
    }
}

/// What a sample at the removal says (spec 3.5).
pub(crate) fn verdict(s: &Sample) -> &'static str {
    let f = s.flags();
    let committed = s.backing.map(|b| b.committed);
    if f.over {
        // committed in (cap/1.05, cap] and the descriptor's max pages == cap >> 12
        let near = committed.is_some_and(|c| c <= s.cap && c as u128 * 105 > s.cap as u128 * 100);
        let desc = s.backing.and_then(|b| b.max_pages()) == Some((s.cap >> 12) as u32);
        return if near && desc {
            "over=1: the high-water passed the cap with committed in (cap/1.05, cap] and max_pages == cap>>12: cap overflow, the hypothesis holds for this loss"
        } else {
            "over=1: the high-water passed the cap (cap overflow), but committed or max_pages is not as expected: look closer"
        };
    }
    match f.pending {
        Some(true) => "pending=1 over=0: a commit was due and failed for another reason (the heap is involved, the cap is not the cause)",
        Some(false) => "pending=0: no commit was due: the heap was not the failing step, the hypothesis is refuted for this loss",
        None => "committed unreadable: no verdict",
    }
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

/// `dev#<i>` for an accepted device, else `dev#?`.
fn label(dev: usize) -> String {
    let n = NDEVICES.load(Ordering::Acquire).min(MAX_DEVICES);
    match DEVICES[..n].iter().position(|d| d.load(Ordering::Relaxed) == dev) {
        Some(i) => format!("dev#{i}"),
        None => "dev#?".to_string(),
    }
}

/// One heap's line (spec 3.3, with the fields the task asks for).
pub(crate) fn line(t: f64, label: &str, s: &Sample, peak: u64) -> String {
    let f = s.flags();
    let bit = |b: bool| if b { 1 } else { 0 };
    let committed = s.backing.map_or("?".to_string(), |b| format!("{:.3}", mib(b.committed)));
    let backing = match s.backing {
        None => "?",
        Some(b) if b.b == 0 => "none",
        Some(b) if b.pages => "pages",
        Some(_) => "bytes",
    };
    let max_pages = s.backing.and_then(|b| b.max_pages()).map_or("-".to_string(), |p| format!("{p}{}", if p as u64 == s.cap >> 12 { "(=cap)" } else { "(!=cap)" }));
    let desc_hi = s.backing.and_then(|b| b.desc_hi()).map_or("-".to_string(), |(a, b)| format!("{a:#x}/{b:#x}"));
    format!(
        "nv-shader-heap t={t:.1} {label}={:#x} heap={} h={:#x} cap={:.3} hw={:.3} committed={committed} opt={:.3}/{:.3} max_pages={max_pages} desc_hi={desc_hi} backing={backing} pending={} over={} armed={} shared={} headroom={:.3} next_grow={:.3} peak_hw={:.3} gpu_base={:#x} (MiB)",
        s.heap.dev,
        s.heap.kind.name(),
        s.heap.h,
        mib(s.cap),
        mib(s.hw),
        mib(s.opt_total),
        mib(s.opt_limit),
        f.pending.map_or("?".to_string(), |p| bit(p).to_string()),
        bit(f.over),
        bit(f.armed),
        bit(s.heap.shared),
        f.headroom as f64 / (1u64 << 20) as f64,
        mib(f.next_grow_min),
        mib(peak),
        s.gpu_base,
    )
}

/// The peak cell of a heap: its device's index and its slot in the manager.
fn peak_cell(s: &Sample) -> Option<&'static AtomicU64> {
    let n = NDEVICES.load(Ordering::Acquire).min(MAX_DEVICES);
    let i = DEVICES[..n].iter().position(|d| d.load(Ordering::Relaxed) == s.heap.dev)?;
    Some(&PEAK[peak_index(i, s.heap.kind)])
}

/// A device's index and a heap's kind as an index into `PEAK` (Compute: [mgr+0x10]).
pub(crate) fn peak_index(device: usize, kind: Kind) -> usize {
    device * 2 + usize::from(kind == Kind::Compute)
}

/// Notes the high-water in the peak; the peak.
fn note_peak(s: &Sample) -> u64 {
    peak_cell(s).map_or(s.hw, |p| p.fetch_max(s.hw, Ordering::Relaxed).max(s.hw))
}

// ---------------------------------------------------------------------------------------------
// the scan

/// `ranges` sorted, empty ones dropped, overlapping and touching ones joined.
pub(crate) fn merge(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(s, e)| s < e).collect();
    v.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
    for (s, e) in v {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Address ranges `[a, b)` of `region` that none of `skip` covers; `skip` as `merge` gives it.
pub(crate) fn subtract(region: (usize, usize), skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let (mut a, b) = region;
    let mut out = Vec::new();
    // (the first skip that ends after the region starts)
    for &(s, e) in &skip[skip.partition_point(|&(_, e)| e <= a)..] {
        if s >= b {
            break;
        }
        if s > a {
            out.push((a, s));
        }
        a = a.max(e);
        if a >= b {
            return out;
        }
    }
    if a < b {
        out.push((a, b));
    }
    out
}

/// The process's committed, private, PAGE_READWRITE regions as `[a, b)` (spec 2), less `skip`;
/// and how many regions `skip` took a part of.
fn regions(skip: &[(usize, usize)]) -> (Vec<(usize, usize)>, u64) {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE};
    let skip = merge(skip);
    let mut out = Vec::new();
    let mut skipped = 0u64;
    let mut at = 0usize;
    loop {
        // SAFETY: VirtualQuery only describes the address space.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of_val(&m)) } == 0 {
            break;
        }
        let (a, n) = (m.BaseAddress as usize, m.RegionSize);
        if n == 0 {
            break;
        }
        if m.State == MEM_COMMIT && m.Type == MEM_PRIVATE && m.Protect == PAGE_READWRITE {
            let parts = subtract((a, a + n), &skip);
            if parts != [(a, a + n)] {
                skipped += 1;
            }
            out.extend(parts);
        }
        let Some(next) = a.checked_add(n) else { break };
        at = next;
    }
    (out, skipped)
}

/// What a scan found.
#[derive(Debug, Default)]
pub(crate) struct Scan {
    pub bytes: u64,
    pub failed_chunks: u64,
    /// addresses holding the device vtable (KD) and the heap vtable (KH), up to `MAX_CANDIDATES`
    pub kd: Vec<usize>,
    pub kh: Vec<usize>,
    pub kd_count: u64,
    pub kh_count: u64,
    /// stopped at the byte budget
    pub truncated: bool,
}

/// The two keys in `buf` (read from `at`, 8-aligned) at an 8-byte stride.
pub(crate) fn scan_chunk(buf: &[u8], at: usize, k: &Keys, out: &mut Scan) {
    let (kd, kh) = (k.device_vtable(), k.heap_vtable());
    for (i, q) in buf.chunks_exact(8).enumerate() {
        let v = u64::from_le_bytes([q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]]);
        if v == kd {
            out.kd_count += 1;
            if out.kd.len() < MAX_CANDIDATES {
                out.kd.push(at + i * 8);
            }
        } else if v == kh {
            out.kh_count += 1;
            if out.kh.len() < MAX_CANDIDATES {
                out.kh.push(at + i * 8);
            }
        }
    }
}

/// `ranges` read in chunks of up to `buf.len()` (a failed chunk is skipped), at most `budget`
/// bytes tried.
pub(crate) fn scan_ranges(m: &impl Mem, k: &Keys, ranges: &[(usize, usize)], buf: &mut [u8], budget: u64) -> Scan {
    let mut out = Scan::default();
    let mut tried = 0u64;
    for &(a, b) in ranges {
        let mut at = a & !7;
        while at < b {
            let n = (b - at).min(buf.len()) & !7;
            if n == 0 {
                break;
            }
            if tried + n as u64 > budget {
                out.truncated = true;
                return out;
            }
            tried += n as u64;
            if m.read(at, &mut buf[..n]) {
                scan_chunk(&buf[..n], at, k, &mut out);
                out.bytes += n as u64;
            } else {
                out.failed_chunks += 1;
            }
            at += n;
        }
    }
    out
}

/// What the scan's candidates resolve to.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Found {
    /// KD candidates with `[dev+0x22e90] == dev`
    pub devices: Vec<usize>,
    /// heaps the accepted devices' managers name (KD path), sorted
    pub kd_heaps: Vec<usize>,
    /// KH candidates that pass H1..H7, sorted
    pub kh_heaps: Vec<usize>,
}

pub(crate) fn resolve(m: &impl Mem, k: &Keys, scan: &Scan) -> Found {
    let devices: Vec<usize> = scan.kd.iter().copied().filter(|&d| device_live(m, k, d)).collect();
    let mut kd_heaps: Vec<usize> = devices.iter().filter_map(|&d| heaps_of(m, d)).flat_map(|(_, hs)| hs).filter(|&h| h != 0).collect();
    kd_heaps.sort_unstable();
    kd_heaps.dedup();
    let mut kh_heaps: Vec<usize> = scan.kh.iter().copied().filter(|&h| check_heap(m, k, h).is_ok()).collect();
    kh_heaps.sort_unstable();
    kh_heaps.dedup();
    Found { devices, kd_heaps, kh_heaps }
}

fn hex_list(v: &[usize]) -> String {
    v.iter().map(|p| format!("{p:#x}")).collect::<Vec<_>>().join(",")
}

/// The title's memory and UCL's unified memory windows: left out of the scan.
fn skip_ranges() -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = crate::hle::kernelx::title_memory_ranges().into_iter().map(|(b, n)| (b, b.saturating_add(n))).collect();
    if let Some(u) = crate::gpu::uma::existing() {
        let (b, n) = u.span();
        v.push((b, b.saturating_add(n)));
    }
    v
}

// ---------------------------------------------------------------------------------------------
// the thread

/// From `real::init` once UCL's device is made: with `UCL_NV_SHADER_HEAP=1`, the gate and the
/// sampler's thread.
pub(crate) fn start(vendor: u32, warp: bool) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !switch_on(std::env::var("UCL_NV_SHADER_HEAP").ok().as_deref()) {
            return;
        }
        let why_off = if warp || vendor != NVIDIA {
            Err(format!("the device is not NVIDIA's (vendor {vendor:#x}{})", if warp { ", WARP" } else { "" }))
        } else if crate::util::under_wine() {
            Err("under Wine".to_string())
        } else {
            driver_module().and_then(|(base, stamp)| gate(stamp).map(|()| (base, stamp)))
        };
        let (base, stamp) = match why_off {
            Ok(v) => v,
            Err(why) => {
                crate::xlog_warn!("nv-shader-heap: {why}; off");
                return;
            }
        };
        let keys = Keys { base };
        let _ = KEYS.set(keys);
        let checksum = stamp.map_or(0, |s| s.checksum);
        crate::xlog_info!(
            "nv-shader-heap: on: {DLL} at {base:#x}, build {BUILD_TIMESTAMP:#x}/{BUILD_SIZE:#x}, checksum {checksum:#x}{}; scan now, then a sample every {} s",
            if checksum == BUILD_CHECKSUM { "" } else { " (not the expected one: the offsets are taken by the stamp and size)" },
            INTERVAL.as_secs()
        );
        match std::thread::Builder::new().name("ucl-nv-shader-heap".into()).spawn(move || run(keys)) {
            Ok(_) => ON.store(true, Ordering::Release),
            Err(e) => crate::xlog_warn!("nv-shader-heap: no thread ({e}); off"),
        }
        if !crate::eh::driver_exceptions::removal_dump::on() {
            crate::xlog_warn!(
                "nv-shader-heap: UCL_DRIVER_REMOVAL_DUMP is off: no sample when D3D12 prints that it removes the device, only the later one in the device-removed report (set both switches for the synchronous one)"
            );
        }
    });
}

fn run(keys: Keys) {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut s = Sampler { keys, ..Default::default() };
        s.scan();
        loop {
            std::thread::sleep(INTERVAL);
            s.tick(crate::log::uptime());
        }
    }));
    if r.is_err() {
        crate::xlog_warn!("nv-shader-heap: the sampler thread panicked: no more samples every {} s (the removal's sample still runs)", INTERVAL.as_secs());
    }
}

/// The sampler thread's state.
#[derive(Default)]
struct Sampler {
    keys: Keys,
    /// per heap: the values last written and when
    last: Vec<(usize, [u64; 8], f64)>,
    /// heaps and check kinds already logged (`Failed::bit`)
    logged: Vec<(usize, u32)>,
    /// devices whose one-time line was written, devices seen dead
    told: Vec<usize>,
    dead: Vec<usize>,
    scans: u32,
    scanned_at: f64,
}

impl Sampler {
    fn scan(&mut self) {
        let m = Rpm;
        let started = std::time::Instant::now();
        let mut buf = vec![0u8; CHUNK];
        let mut skip = skip_ranges();
        let own = buf.as_ptr() as usize;
        skip.push((own, own + buf.len()));
        let (ranges, skipped) = regions(&skip);
        let scan = scan_ranges(&m, &self.keys, &ranges, &mut buf, SCAN_BUDGET);
        drop(buf);
        let found = resolve(&m, &self.keys, &scan);
        self.scans += 1;
        self.scanned_at = crate::log::uptime();
        for &d in &found.devices {
            let n = NDEVICES.load(Ordering::Relaxed);
            if n < MAX_DEVICES && !DEVICES[..n].iter().any(|x| x.load(Ordering::Relaxed) == d) {
                DEVICES[n].store(d, Ordering::Relaxed);
                NDEVICES.store(n + 1, Ordering::Release);
            }
        }
        let n = NDEVICES.load(Ordering::Acquire);
        let labelled: Vec<String> = DEVICES[..n].iter().enumerate().map(|(i, d)| format!("dev#{i}={:#x}", d.load(Ordering::Relaxed))).collect();
        crate::xlog_info!(
            "nv-shader-heap: scan {} took {} ms: {} MiB{} in {} regions ({} partly left out as the title's memory, {} chunks unreadable); candidates kd={} kh={}; devices accepted {} [{}]{}",
            self.scans,
            started.elapsed().as_millis(),
            scan.bytes >> 20,
            if scan.truncated { format!(" (stopped at the budget of {} MiB)", SCAN_BUDGET >> 20) } else { String::new() },
            ranges.len(),
            skipped,
            scan.failed_chunks,
            scan.kd_count,
            scan.kh_count,
            found.devices.len(),
            labelled.join(" "),
            if found.devices.len() > MAX_DEVICES { " (only the first ones kept)" } else { "" }
        );
        for &d in &found.devices {
            self.tell_device(&m, d);
        }
        if found.kd_heaps != found.kh_heaps {
            crate::xlog_warn!("nv-shader-heap: scan mismatch kd=[{}] kh=[{}]", hex_list(&found.kd_heaps), hex_list(&found.kh_heaps));
        }
        let mut heaps = found.kd_heaps.clone();
        heaps.extend(&found.kh_heaps);
        heaps.sort_unstable();
        heaps.dedup();
        for h in heaps {
            let free = m.ptr(h.wrapping_sub(heap::FREE_FN)).map_or("unreadable".to_string(), |f| self.keys.free_fn(f));
            let soft = soft_checks(&m, &self.keys, h);
            let hard = match check_heap(&m, &self.keys, h) {
                Ok(r) => format!("{} of {} (mgr {:#x})", r.kind.name(), label(r.dev), r.mgr),
                Err(f) => format!("invalid check={f}"),
            };
            crate::xlog_info!(
                "nv-shader-heap: heap {h:#x}: {hard}; alignment h&0xf={:#x}, free function {free}; soft checks {}",
                h & 0xf,
                if soft.is_empty() { "all hold".to_string() } else { format!("failed: {}", soft.join(", ")) }
            );
        }
    }

    /// The one-time line of a device (spec 3.3).
    fn tell_device(&mut self, m: &impl Mem, dev: usize) {
        if self.told.contains(&dev) {
            return;
        }
        let Some((mgr, _)) = heaps_of(m, dev) else { return };
        self.told.push(dev);
        // (the raw slots: `heaps_of` folds b == a into 0)
        let (a, b) = (m.ptr(mgr.wrapping_add(8)).unwrap_or(0), m.ptr(mgr.wrapping_add(0x10)).unwrap_or(0));
        let settings = m.ptr(dev.wrapping_add(device::SETTINGS)).unwrap_or(0);
        let opt = |v: Option<u64>| v.map_or("?".to_string(), |v| format!("{v:#x}"));
        let owner = m.ptr(mgr).unwrap_or(0);
        crate::xlog_info!(
            "nv-shader-heap: {}={dev:#x} nvbase={:#x} [dev+0xe670]={} override={} cap_override={} [s+0x284]={} mgr={mgr:#x} mode={} borrower={} heaps=[{a:#x},{b:#x}]",
            label(dev),
            self.keys.base,
            opt(m.u32(dev.wrapping_add(device::E670)).map(u64::from)),
            opt(m.u8(settings.wrapping_add(device::OVERRIDE_ON)).map(u64::from)),
            opt(m.u32(settings.wrapping_add(device::OVERRIDE_CAP)).map(u64::from)),
            opt(m.u32(settings.wrapping_add(device::S284)).map(u64::from)),
            mode(a, b),
            if owner == dev { 0 } else { 1 },
        );
    }

    fn tick(&mut self, t: f64) {
        let m = Rpm;
        let n = NDEVICES.load(Ordering::Acquire);
        let mut live = 0;
        let mut seen = Vec::new();
        for d in DEVICES[..n].iter().map(|d| d.load(Ordering::Relaxed)) {
            if !device_live(&m, &self.keys, d) {
                if !self.dead.contains(&d) {
                    self.dead.push(d);
                    crate::xlog_info!("nv-shader-heap: {}={d:#x} is gone ([dev+0x22e90] != dev)", label(d));
                }
                continue;
            }
            live += 1;
            self.tell_device(&m, d);
            let Some((_, hs)) = heaps_of(&m, d) else { continue };
            for h in hs {
                if h == 0 || seen.contains(&h) {
                    continue;
                }
                seen.push(h);
                let s = match check_heap(&m, &self.keys, h) {
                    Ok(r) => sample(&m, r),
                    Err(f) => {
                        if !self.logged.contains(&(h, f.bit())) {
                            self.logged.push((h, f.bit()));
                            crate::xlog_warn!("nv-shader-heap: invalid h={h:#x} check={f} (each heap and kind logged once)");
                        }
                        continue;
                    }
                };
                let Some(s) = s else { continue };
                let peak = note_peak(&s);
                if due(&mut self.last, h, key_of(&s), t) {
                    crate::xlog_info!("{}", line(t, &label(s.heap.dev), &s, peak));
                }
            }
        }
        if rescan_due(live, self.scans, t, self.scanned_at) {
            crate::xlog_info!("nv-shader-heap: no live device: scanning again");
            self.scan();
        }
    }
}

/// What a heap's line is written again for when it changes (every input of the flags is in it).
pub(crate) fn key_of(s: &Sample) -> [u64; 8] {
    let desc_hi = s.backing.and_then(|b| b.desc_hi()).map_or(u64::MAX, |(a, b)| (a as u64) << 8 | b as u64);
    [s.cap, s.hw, s.backing.map_or(u64::MAX, |b| b.committed), s.opt_total, s.opt_limit, s.backing.and_then(|b| b.max_pages()).map_or(u64::MAX, u64::from), s.heap.shared as u64, desc_hi]
}

/// Whether a heap's line is due at `t`: its key changed, or `QUIET` passed; notes it in `last`.
pub(crate) fn due(last: &mut Vec<(usize, [u64; 8], f64)>, h: usize, key: [u64; 8], t: f64) -> bool {
    match last.iter_mut().find(|(lh, ..)| *lh == h) {
        Some(l) if l.1 == key && t - l.2 < QUIET => false,
        Some(l) => {
            *l = (h, key, t);
            true
        }
        None => {
            last.push((h, key, t));
            true
        }
    }
}

/// Whether to scan again: no accepted device is live, rescans are left and `RESCAN_EVERY` passed.
pub(crate) fn rescan_due(live: usize, scans: u32, t: f64, scanned_at: f64) -> bool {
    live == 0 && scans <= RESCANS && t - scanned_at >= RESCAN_EVERY
}

// ---------------------------------------------------------------------------------------------
// at the removal

/// How the block walk ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum WalkEnd {
    #[default]
    Sentinel,
    Limit,
    /// `[[n+8]] != n`
    Broken,
    Unreadable,
    /// the time budget ran out
    Time,
}

/// The heap's blocks summed (approximate: other threads may run).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Walk {
    pub blocks: u64,
    pub used: u64,
    pub free: u64,
    pub largest_free: u64,
    pub end: WalkEnd,
}

/// From the sentinel's head to the sentinel (spec 3.4): +0 prev, +8 next, u32 +0x10 size|flags;
/// at most `limit` blocks and about `budget` of time (asked every 1024 blocks).
pub(crate) fn walk_blocks(m: &impl Mem, h: usize, limit: u64, budget: Duration) -> Walk {
    let started = std::time::Instant::now();
    let s = h.wrapping_add(heap::LIST);
    let mut w = Walk::default();
    let Some(mut n) = m.ptr(s.wrapping_add(8)) else {
        w.end = WalkEnd::Unreadable;
        return w;
    };
    loop {
        if n == s {
            w.end = WalkEnd::Sentinel;
            return w;
        }
        if w.blocks >= limit {
            w.end = WalkEnd::Limit;
            return w;
        }
        if w.blocks % 1024 == 0 && started.elapsed() >= budget {
            w.end = WalkEnd::Time;
            return w;
        }
        let (Some(next), Some(size)) = (m.ptr(n.wrapping_add(8)), m.u32(n.wrapping_add(0x10))) else {
            w.end = WalkEnd::Unreadable;
            return w;
        };
        match m.ptr(next) {
            Some(p) if p == n => {}
            Some(_) => {
                w.end = WalkEnd::Broken;
                return w;
            }
            None => {
                w.end = WalkEnd::Unreadable;
                return w;
            }
        }
        let bytes = (size & !0xff) as u64;
        w.blocks += 1;
        if size & 1 != 0 {
            w.used += bytes;
        } else {
            w.free += bytes;
            w.largest_free = w.largest_free.max(bytes);
        }
        n = next;
    }
}

/// One heap at the removal: the sample and what only the removal reads.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AtRemoval {
    pub sample: Sample,
    pub peak: u64,
    pub lock_count: Option<i32>,
    pub owning_thread: Option<u64>,
    pub walk: Walk,
}

/// The removal's sample: on the stack, no allocation, no lock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Snapshot {
    pub t: f64,
    pub heaps: [Option<AtRemoval>; MAX_HEAPS],
    /// heaps that failed a hard check, or whose fields could not be read (check 0)
    pub failed: [Option<(usize, Failed)>; MAX_HEAPS],
    pub devices: usize,
    pub dead: usize,
}

/// All heaps of the accepted devices, read now (no allocation, no lock).
pub(crate) fn snapshot(m: &impl Mem, k: &Keys, devices: &[usize], t: f64) -> Snapshot {
    let mut out = Snapshot { t, heaps: [None; MAX_HEAPS], failed: [None; MAX_HEAPS], devices: devices.len(), dead: 0 };
    let (mut nh, mut nf) = (0, 0);
    let mut seen = [0usize; MAX_HEAPS];
    for &d in devices {
        if !device_live(m, k, d) {
            out.dead += 1;
            continue;
        }
        let Some((_, hs)) = heaps_of(m, d) else { continue };
        for h in hs {
            if h == 0 || seen[..nh + nf].contains(&h) || nh + nf >= MAX_HEAPS {
                continue;
            }
            seen[nh + nf] = h;
            match check_heap(m, k, h).map(|r| sample(m, r)) {
                Ok(Some(s)) => {
                    out.heaps[nh] = Some(AtRemoval {
                        sample: s,
                        peak: note_peak(&s),
                        lock_count: m.u32(h.wrapping_add(heap::LOCK_COUNT)).map(|v| v as i32),
                        owning_thread: m.u64(h.wrapping_add(heap::OWNING_THREAD)),
                        walk: walk_blocks(m, h, WALK_LIMIT, WALK_BUDGET),
                    });
                    nh += 1;
                }
                Ok(None) => {
                    out.failed[nf] = Some((h, Failed { check: 0, unreadable: true }));
                    nf += 1;
                }
                Err(f) => {
                    out.failed[nf] = Some((h, f));
                    nf += 1;
                }
            }
        }
    }
    out
}

/// From `removal_dump`'s first match, before its child: the heaps now, when on. One load off.
pub(crate) fn removal_sample() -> Option<Snapshot> {
    if !on() {
        return None;
    }
    let k = KEYS.get()?;
    let mut devices = [0usize; MAX_DEVICES];
    let n = NDEVICES.load(Ordering::Acquire).min(MAX_DEVICES);
    for (o, d) in devices.iter_mut().zip(&DEVICES[..n]) {
        *o = d.load(Ordering::Relaxed);
    }
    Some(snapshot(&Rpm, k, &devices[..n], crate::log::uptime()))
}

/// The lines of a removal's sample.
pub(crate) fn snapshot_lines(why: &str, s: &Snapshot) -> Vec<String> {
    let mut out = Vec::new();
    let nh = s.heaps.iter().flatten().count();
    out.push(format!("nv-shader-heap at {why} (t={:.3}): {} devices ({} gone), {nh} valid heaps", s.t, s.devices, s.dead));
    for r in s.heaps.iter().flatten() {
        let w = &r.walk;
        let desc = r.sample.backing.and_then(|b| b.desc_bytes).map_or("-".to_string(), |d| d.iter().map(|b| format!("{b:02x}")).collect());
        out.push(format!(
            "{} desc={desc} lock_count={} owning_thread={} blocks~{} used~{:.3} free~{:.3} largest_free~{:.3} walk={:?}",
            line(s.t, &label(r.sample.heap.dev), &r.sample, r.peak),
            r.lock_count.map_or("?".to_string(), |v| v.to_string()),
            r.owning_thread.map_or("?".to_string(), |v| v.to_string()),
            w.blocks,
            mib(w.used),
            mib(w.free),
            mib(w.largest_free),
            w.end,
        ));
        out.push(format!("nv-shader-heap verdict {} h={:#x}: {}", r.sample.heap.kind.name(), r.sample.heap.h, verdict(&r.sample)));
    }
    for (h, f) in s.failed.iter().flatten() {
        out.push(if f.check == 0 { format!("nv-shader-heap: h={h:#x}: fields unreadable") } else { format!("nv-shader-heap: invalid h={h:#x} check={f}") });
    }
    out
}

/// A removal's sample into the log.
pub(crate) fn log_snapshot(why: &str, s: &Snapshot) {
    for l in snapshot_lines(why, s) {
        crate::xlog_error!("{l}");
    }
}

/// From the device-removed report: a sample now, into the log (when on).
pub(crate) fn log_now(why: &str) {
    if let Some(s) = removal_sample() {
        log_snapshot(why, &s);
    }
}

#[cfg(test)]
mod tests;
