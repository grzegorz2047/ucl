//! `xcrdapi.dll` – the console's DirectStorage: `DStorageGetFactory` → IDStorageFactoryX.
//!
//! The interfaces are the PC DirectStorage ones in the console's vtable order and structure
//! layouts (as observed on game B, which reads all its data through them):
//! * factory: QueryInterface, AddRef, Release, CreateQueue(desc, riid, out), OpenFile(path,
//!   riid, out), CreateStatusArray(capacity, name, riid, out), SetCpuAffinity(mask),
//!   SetDebugFlags(flags), SetStagingBufferSize(bytes), then 7 more,
//! * queue desc (0x18): source type u32 @0 (0 file, 1 memory), capacity u16 @8, priority i8
//!   @10 (-1 … 2; memory queues 2), name @0x10; the newer factory's desc (0x20) adds options
//!   u64 @0x18 (`DSTORAGE_QUEUE_OPTIONS`: bit 0 `AutoSubmitDisabled`),
//! * request (0x48): options u64 @0 (`DSTORAGE_REQUEST_OPTIONS`: bit 0 `ZlibDecompress`,
//!   bits 1–4 `BcpackMode`, bits 5–20 `SwizzleMode`, bit 21 `DestinationIsPhysicalPages`,
//!   bit 22 `SourceType` (0 file / 1 memory), bit 23 `SourceIsPhysicalPages`),
//!   destination @8 (`void*` virtual/UMA address or `PULONG_PTR DestinationPageArray`),
//!   `DestinationPageOffset` u16 @0x10, destination size u32 @0x18,
//!   source @0x20 (`IDStorageFileX*`, `const void*`, or `PULONG_PTR SourcePageArray`),
//!   file offset u64 / `SourcePageOffset` u16 @0x28, source size u32 @0x30,
//!   intermediate size u32 @0x34, cancellation tag @0x38, name @0x40,
//! * queue: QueryInterface, AddRef, Release, EnqueueRequest, EnqueueStatus(array, index),
//!   EnqueueSignal(fence, value), Submit, CancelRequestsWithTag(mask, value), Close,
//!   GetErrorEvent, RetrieveErrorRecord (0x290 bytes), Query (0x1C: the desc, then empty
//!   slots u16 @0x18 and requests until the automatic submit u16 @0x1A), then the X1
//!   EnqueueSetEvent(handle) method and 5 more,
//! * file: QueryInterface, AddRef, Release, Close, GetHandle, 2 unknown, GetId, then 4 more;
//!   status array: QueryInterface, AddRef, Release, IsComplete(index), GetHResult(index),
//!   then 5 more.
//!
//! Each queue has a worker thread: submitted requests run in order (file reads through the
//! VFS like the title's own, memory copies, zlib, BCPack where `hle::bcpack` rebuilds the
//! blocks of the mode), a status entry gets the first failure of the requests since the
//! previous one, a signal sets the fence from the CPU, and an event signals a Win32 waiter.
//! Unlisted methods log and answer E_NOTIMPL. BCPack BC2, modes above 7, and the hardware
//! swizzle are refused.

#![allow(non_snake_case)]

mod destination_trace;
mod idle_state;
mod parallel;
mod verify;
pub(crate) use idle_state::log_idle_state;
pub(crate) use verify::log_totals as log_verify;
pub(crate) use destination_trace::log_totals as log_destination_trace;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::ops::Deref;
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use windows_sys::core::GUID;
use windows_sys::Win32::Foundation::{CloseHandle, DuplicateHandle, DUPLICATE_SAME_ACCESS, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, GetFinalPathNameByHandleW, ReOpenFile, FILE_FLAG_RANDOM_ACCESS, FILE_GENERIC_READ,
    FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, VOLUME_NAME_GUID,
};
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
use windows_sys::Win32::System::Threading::{CreateEventW, GetCurrentProcess, ResetEvent, SetEvent, EVENT_MODIFY_STATE};

use crate::util::{HRESULT, S_OK};
use windows_sys::Win32::Foundation::E_OUTOFMEMORY;

const DLL: &str = "xcrdapi.dll";

const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
const E_PENDING: HRESULT = 0x8000_000Au32 as i32;
const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
const E_ABORT: HRESULT = 0x8000_4004u32 as i32;
const E_QUEUE_CAPACITY: HRESULT = 0x8924_0003u32 as i32;
const E_END_OF_FILE: HRESULT = 0x8924_0007u32 as i32;
const E_ACCESS_VIOLATION: HRESULT = 0x8924_0009u32 as i32;
const E_DESTINATION_SIZE: HRESULT = 0x8924_000Fu32 as i32;
const E_QUEUE_CLOSED: HRESULT = 0x8924_0010u32 as i32;
const E_QUEUE_PRIORITY: HRESULT = 0x8924_0013u32 as i32;
const E_MEMORY_QUEUE_PRIORITY: HRESULT = 0x8924_0024u32 as i32;
const E_FILE_HANDLE: HRESULT = 0x8924_0017u32 as i32;
const E_SOURCE_TYPE: HRESULT = 0x8924_001Bu32 as i32;
const E_DECOMPRESSION: HRESULT = 0x8924_0030u32 as i32;
const E_ZLIB_DATA: HRESULT = 0x8924_0032u32 as i32;
const E_QUEUE_TYPE: HRESULT = 0x8924_00F5u32 as i32;

const IID_IUNKNOWN: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000046);
const IID_FACTORY: GUID = GUID::from_u128(0xfb3b54ac_bf82_463a_b777_73195837864d);
const IID_FILE: GUID = GUID::from_u128(0x43704f9f_27c6_4a9f_8815_d16527894df4);
const IID_QUEUE: GUID = GUID::from_u128(0xa3f6649a_8c2c_4b3a_8b6e_10186a04b9bc);
/// The factory and queue of a newer SDK (a retail game): the same first methods; the factory's slot 10
/// creates a queue from a 0x20-byte desc (a u64 @0x18 more) with `IID_QUEUE_X1`.
const IID_FACTORY_X1: GUID = GUID::from_u128(0x62959d11_d45f_4884_a0a3_f7862ea243ae);
const IID_QUEUE_X1: GUID = GUID::from_u128(0x3c02cb0c_c050_4195_99a1_a1ce94ba33c5);
const IID_STATUS_ARRAY: GUID = GUID::from_u128(0xcd66d752_2786_44f7_9070_e2a6fdad3f1b);

/// Console `DSTORAGE_REQUEST_OPTIONS` bitfields (Xbox Series X|S `dstorage_xs.h`):
/// - bit  0      : `ZlibDecompress` (1 bit: RFC 1950 zlib)
/// - bits 1..=4  : `BcpackMode` (4 bits: 0 = none, 1..=7 = BC1..BC7)
/// - bits 5..=20 : `SwizzleMode` (16 bits: 0 = none, 1..=4 = hardware texture swizzle)
/// - bit  21     : `DestinationIsPhysicalPages` (1 bit)
/// - bit  22     : `SourceType` (1 bit: 0 = file, 1 = memory)
/// - bit  23     : `SourceIsPhysicalPages` (1 bit)
/// - bits 24..=63: `Reserved` (40 bits)
///
/// Unlike PC DirectStorage (`dstorage.h`), Xbox Series X|S is UMA: placed D3D12 buffers and
/// textures live at virtual addresses in UMA or graphics reservations (tracked by
/// `MEM_WRITE_WATCH`), or in 64 KiB physical page arrays from `AllocateTitlePhysicalPages`.
const ZLIB_BIT: u64 = 1 << 0;
const BCPACK_SHIFT: u32 = 1;
const BCPACK_MASK: u64 = 0xF << BCPACK_SHIFT;
const SWIZZLE_SHIFT: u32 = 5;
const SWIZZLE_MASK: u64 = 0xFFFF << SWIZZLE_SHIFT;
const DEST_PHYS_PAGES_BIT: u64 = 1 << 21;
const SOURCE_MEMORY_BIT: u64 = 1 << 22;
const SOURCE_PHYS_PAGES_BIT: u64 = 1 << 23;
const KNOWN_OPTIONS_MASK: u64 = (1u64 << 24) - 1;
const REQUEST_BYTES: usize = 0x48;
const ERROR_RECORD_BYTES: usize = 0x290;
const NO_COMMAND: u32 = 0xFFFF_FFFF;
const COMMAND_REQUEST: u32 = 0;
/// ID3D12Fence::Signal
const FENCE_SIGNAL: usize = 10;

pub fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![DStorageGetFactory]
}

fn same(a: &GUID, b: &GUID) -> bool {
    (a.data1, a.data2, a.data3, a.data4) == (b.data1, b.data2, b.data3, b.data4)
}

fn warn_once(what: &str, why: std::fmt::Arguments) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap();
    if s.len() < 64 && !s.iter().any(|x| x == what) {
        s.push(what.to_string());
        crate::xlog_warn!("DirectStorage: {what}: {why}");
    }
}

// ---------------------------------------------------------------------------------------
// BCPack refusals (report.json → dstorage)
// ---------------------------------------------------------------------------------------

/// `DSTORAGE_BCPACK_MODE` names (GDK `dstorage_xs.h`); 8..=15 are not in the enum.
const BCPACK_NAMES: [&str; 8] = ["none", "BC1", "BC2", "BC3", "BC4", "BC5", "BC6H", "BC7"];

fn bcpack_name(mode: u8) -> String {
    BCPACK_NAMES.get(mode as usize).map_or_else(|| format!("mode {mode}"), |n| n.to_string())
}

/// BCPack requests refused at enqueue (BC2, mode 0 and the modes above 7), by mode.
struct BcpackRefusals {
    requests: [AtomicU64; 16],
    with_zlib: [AtomicU64; 16],
    bytes: [AtomicU64; 16],
    filled_bytes: [AtomicU64; 16],
    total: AtomicU64,
}

impl BcpackRefusals {
    const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Self { requests: [Z; 16], with_zlib: [Z; 16], bytes: [Z; 16], filled_bytes: [Z; 16], total: AtomicU64::new(0) }
    }

    /// Count a refused request; the number of BCPack refusals so far, this one included.
    fn note(&self, r: &Request) -> u64 {
        let m = r.bcpack() as usize & 0xF;
        self.requests[m].fetch_add(1, Ordering::Relaxed);
        if r.zlib() {
            self.with_zlib[m].fetch_add(1, Ordering::Relaxed);
        }
        self.bytes[m].fetch_add(r.destination_size as u64, Ordering::Relaxed);
        self.total.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn stats(&self) -> BTreeMap<String, BcpackStats> {
        (1..16u8)
            .filter(|&m| self.requests[m as usize].load(Ordering::Relaxed) > 0)
            .map(|m| {
                let i = m as usize;
                let s = BcpackStats {
                    requests: self.requests[i].load(Ordering::Relaxed),
                    with_zlib: self.with_zlib[i].load(Ordering::Relaxed),
                    destination_bytes: self.bytes[i].load(Ordering::Relaxed),
                    filled_bytes: self.filled_bytes[i].load(Ordering::Relaxed),
                };
                (bcpack_name(m), s)
            })
            .collect()
    }

    fn summary(&self) -> String {
        let s = self.stats();
        let parts: Vec<String> = s.iter().map(|(n, v)| format!("{n} {} ({} bytes)", v.requests, v.destination_bytes)).collect();
        parts.join(", ")
    }
}

static BCPACK: BcpackRefusals = BcpackRefusals::new();

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BcpackStats {
    pub requests: u64,
    /// of `requests`, zlib then BCPack (two-stage)
    pub with_zlib: u64,
    /// bytes the title's destinations were to receive
    pub destination_bytes: u64,
    /// bytes written by `UCL_DSTORAGE_BCPACK_FILL`
    pub filled_bytes: u64,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DStorageStats {
    /// BCPack requests refused at enqueue, by `DSTORAGE_BCPACK_MODE`
    pub bcpack_refused: BTreeMap<String, BcpackStats>,
    /// BCPack requests the decoder ran on, by `DSTORAGE_BCPACK_MODE`
    #[serde(default)]
    pub bcpack_unpacked: BTreeMap<String, BcpackUnpackStats>,
}

pub fn stats() -> DStorageStats {
    DStorageStats { bcpack_refused: BCPACK.stats(), bcpack_unpacked: UNPACKED.stats() }
}

/// BCPack requests that reached the decoder, by mode.
struct BcpackUnpacked {
    requests: [AtomicU64; 16],
    bytes: [AtomicU64; 16],
    failed: [AtomicU64; 16],
}

impl BcpackUnpacked {
    const fn new() -> Self {
        const Z: AtomicU64 = AtomicU64::new(0);
        Self { requests: [Z; 16], bytes: [Z; 16], failed: [Z; 16] }
    }

    fn stats(&self) -> BTreeMap<String, BcpackUnpackStats> {
        (1..16u8)
            .filter(|&m| self.requests[m as usize].load(Ordering::Relaxed) + self.failed[m as usize].load(Ordering::Relaxed) > 0)
            .map(|m| {
                let i = m as usize;
                let s = BcpackUnpackStats {
                    requests: self.requests[i].load(Ordering::Relaxed),
                    destination_bytes: self.bytes[i].load(Ordering::Relaxed),
                    failed: self.failed[i].load(Ordering::Relaxed),
                };
                (bcpack_name(m), s)
            })
            .collect()
    }
}

static UNPACKED: BcpackUnpacked = BcpackUnpacked::new();

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BcpackUnpackStats {
    /// requests whose blocks were rebuilt
    pub requests: u64,
    /// bytes of blocks rebuilt for them (counted before the write to the destination)
    pub destination_bytes: u64,
    /// requests whose stream the decoder did not take (they fail with E_DECOMPRESSION)
    pub failed: u64,
}

/// The BCPack stage of a request: unpack `packed` directly into `dst`, reusing `records`
/// for intermediate rANS lane storage and updating `UNPACKED` counters.
fn bcpack_unpack_into(bc: u8, packed: &[u8], dst: &mut [u8], records: &mut Vec<u8>) -> Result<(), HRESULT> {
    let i = bc as usize & 0xF;
    let n = dst.len();
    match super::bcpack::decode_into(bc, packed, dst, records) {
        Err(super::bcpack::Error::OutOfMemory) => Err(E_OUTOFMEMORY),
        Ok(()) => {
            if UNPACKED.requests[i].fetch_add(1, Ordering::Relaxed) == 0 {
                crate::xlog_info!("DirectStorage: BCPack {}: first request unpacked ({} to {n} bytes)", bcpack_name(bc), packed.len());
            }
            UNPACKED.bytes[i].fetch_add(n as u64, Ordering::Relaxed);
            Ok(())
        }
        Err(e) => {
            let k = UNPACKED.failed[i].fetch_add(1, Ordering::Relaxed) + 1;
            // one warning per mode and kind of failure, then a running count
            warn_once(
                &format!("BCPack {} stream ({})", bcpack_name(bc), e.kind()),
                format_args!("{e} (packed={}, dst={n}); the request fails with E_DECOMPRESSION", packed.len()),
            );
            if k <= 16 || k.is_power_of_two() {
                crate::xlog_info!("DirectStorage: BCPack {} streams not unpacked so far: {k}", bcpack_name(bc));
            }
            Err(E_DECOMPRESSION)
        }
    }
}

/// Log a refused BCPack request: one warning per mode, then a count on the first 16 and powers of two.
fn log_bcpack_refusal(r: &Request, k: u64) {
    let bc = r.bcpack();
    let key = format!("BCPack {}{}", bcpack_name(bc), if r.zlib() { " after zlib" } else { "" });
    warn_once(
        &key,
        format_args!(
            "mode {bc} unsupported or disabled (src={}, intermediate={}, dst={}, swizzle={}); the request fails with E_DECOMPRESSION",
            r.source_size,
            r.intermediate_size,
            r.destination_size,
            r.swizzle()
        ),
    );
    if k <= 16 || k.is_power_of_two() {
        crate::xlog_info!("DirectStorage: BCPack refusals so far: {k} requests: {}", BCPACK.summary());
    }
}

/// `UCL_DSTORAGE_BCPACK_FILL=1`: a refused BCPack destination gets solid BCn blocks (magenta, red for BC4/BC5).
/// The request still fails.
fn bcpack_fill_from_env() -> bool {
    std::env::var("UCL_DSTORAGE_BCPACK_FILL").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// BC1 colour block: both endpoints magenta (565 `0xF81F`), every index 0.
const BC1_MAGENTA: [u8; 8] = [0x1F, 0xF8, 0x1F, 0xF8, 0, 0, 0, 0];
/// BC4 block: both endpoints 255, every index 0.
const BC4_FULL: [u8; 8] = [0xFF, 0xFF, 0, 0, 0, 0, 0, 0];
/// BC4 block: both endpoints 0.
const BC4_ZERO: [u8; 8] = [0; 8];

/// One solid block of `mode`'s BCn format.
fn bcpack_fill_block(mode: u8) -> Option<Vec<u8>> {
    let cat = |a: &[u8], b: &[u8]| [a, b].concat();
    Some(match mode {
        1 => BC1_MAGENTA.to_vec(),
        2 => cat(&[0xFF; 8], &BC1_MAGENTA),
        3 => cat(&BC4_FULL, &BC1_MAGENTA),
        4 => BC4_FULL.to_vec(),
        5 => cat(&BC4_FULL, &BC4_ZERO),
        // mode 11 (5 bits 00011): one region, 10-bit endpoints r/g/b = 495/0/495 (1.0 in UF16), indices 0
        6 => (3u128 | 495 << 5 | 495 << 25 | 495 << 35 | 495 << 55).to_le_bytes().to_vec(),
        // mode 6 (bit 6): 7-bit endpoints r/g/b/a = 127/0/127/127, both p-bits 1, indices 0
        7 => (1u128 << 6 | 127 << 7 | 127 << 14 | 127 << 35 | 127 << 42 | 127 << 49 | 127 << 56 | 1 << 63 | 1 << 64)
            .to_le_bytes()
            .to_vec(),
        _ => return None,
    })
}

/// Where a refused BCPack request's fill goes: its virtual destination, or the physical pages
/// it named (snapshot at enqueue, as for a request that runs).
enum FillTarget {
    Virtual,
    Pages(Vec<usize>),
}

/// Fill the title's destination of `r` (exactly `destination_size` bytes) with solid blocks.
unsafe fn bcpack_fill(r: &Request, target: &FillTarget) -> bool {
    let Some(block) = bcpack_fill_block(r.bcpack()) else { return false };
    let n = r.destination_size as usize;
    let bytes: Vec<u8> = block.iter().copied().cycle().take(n).collect();
    let ok = match target {
        FillTarget::Pages(pages) => crate::hle::kernelx::write_physical_pages(pages, r.destination_page_offset as usize, &bytes),
        FillTarget::Virtual => {
            let Some(dest) = cpu_range(r.destination as usize, n).filter(|&d| writable(d, n)) else { return false };
            if n > 0 {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest as *mut u8, n);
            }
            true
        }
    };
    if ok {
        BCPACK.filled_bytes[r.bcpack() as usize & 0xF].fetch_add(n as u64, Ordering::Relaxed);
    }
    ok
}

/// A vtable: the listed methods, then logged E_NOTIMPL stubs up to `total` entries.
fn vtable(iface: &str, methods: &[usize], total: usize) -> &'static [usize] {
    let mut v = methods.to_vec();
    for i in methods.len()..total {
        let (stub, _) = crate::stubs::make_stub_info(DLL, &format!("{iface}::#{i}"), E_NOTIMPL as u32 as u64);
        v.push(stub);
    }
    Box::leak(v.into_boxed_slice())
}

/// COM object header: vtable, reference count, the shared part.
#[repr(C)]
struct Object<T> {
    vtbl: *const usize,
    refs: AtomicU32,
    inner: Arc<T>,
}

unsafe fn new_object<T>(vtbl: &'static [usize], inner: Arc<T>) -> *mut c_void {
    Box::into_raw(Box::new(Object { vtbl: vtbl.as_ptr(), refs: AtomicU32::new(1), inner })) as *mut c_void
}

unsafe fn inner<'a, T>(p: *mut c_void) -> &'a Arc<T> {
    &(*(p as *const Object<T>)).inner
}

unsafe fn add_ref<T>(p: *mut c_void) -> u32 {
    (*(p as *const Object<T>)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe fn release<T>(p: *mut c_void) -> u32 {
    let n = (*(p as *const Object<T>)).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        drop(Box::from_raw(p as *mut Object<T>));
    }
    n
}

unsafe fn no_ref(_p: *mut c_void) -> u32 {
    1
}

unsafe fn query(p: *mut c_void, own: &GUID, riid: *const GUID, out: *mut *mut c_void, add: unsafe fn(*mut c_void) -> u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() && (same(&*riid, own) || same(&*riid, &IID_IUNKNOWN)) {
        add(p);
        *out = p;
        return S_OK;
    }
    *out = std::ptr::null_mut();
    // a newer DirectStorage interface version a title asks for: named, so its assert has a cause
    if !riid.is_null() {
        let (r, o) = (&*riid, own);
        crate::xlog_warn!(
            "DirectStorage: QueryInterface({:08x}-{:04x}-{:04x}-{:02x?}) on the object of {:08x}-{:04x}-{:04x} refused (E_NOINTERFACE)",
            r.data1, r.data2, r.data3, r.data4, o.data1, o.data2, o.data3
        );
    }
    E_NOINTERFACE
}

// ---------------------------------------------------------------------------------------
// factory
// ---------------------------------------------------------------------------------------

/// `HRESULT DStorageGetFactory(REFIID riid, void** factory)`
pub unsafe extern "system" fn DStorageGetFactory(riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    static FACTORY: OnceLock<usize> = OnceLock::new();
    let f = *FACTORY.get_or_init(|| {
        let v = vtable(
            "IDStorageFactoryX",
            &[
                factory_qi as usize,
                static_ref as usize,
                static_ref as usize,
                factory_create_queue as usize,
                factory_open_file as usize,
                factory_create_status_array as usize,
                factory_set_cpu_affinity as usize,
                factory_set_debug_flags as usize,
                factory_set_staging_buffer_size as usize,
                factory_unknown as usize,
                factory_create_queue1 as usize,
            ],
            16,
        );
        Box::into_raw(Box::new(v.as_ptr())) as usize
    });
    factory_qi(f as *mut c_void, riid, out)
}

unsafe extern "system" fn static_ref(_p: *mut c_void) -> u32 {
    1
}

unsafe extern "system" fn factory_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if !riid.is_null() && same(&*riid, &IID_FACTORY_X1) {
        return query(p, &IID_FACTORY_X1, riid, out, no_ref);
    }
    let hr = query(p, &IID_FACTORY, riid, out, no_ref);
    if hr == E_NOINTERFACE && !riid.is_null() {
        // A refused factory IID fails far away in the title (rax=0x80004002); name it here
        // so the run log shows the cause (#161).
        let g = &*riid;
        warn_once(
            "DStorageGetFactory",
            format_args!(
                "refused IID {:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x} (E_NOINTERFACE)",
                g.data1, g.data2, g.data3,
                g.data4[0], g.data4[1], g.data4[2], g.data4[3], g.data4[4], g.data4[5], g.data4[6], g.data4[7]
            ),
        );
    }
    hr
}

unsafe extern "system" fn factory_unknown(_p: *mut c_void) -> HRESULT {
    warn_once("IDStorageFactoryX::#9", format_args!("called – answering E_NOTIMPL"));
    E_NOTIMPL
}

/// `DSTORAGE_QUEUE_OPTIONS` bit 0: the queue runs its requests only at `Submit`, not when it is
/// half full.
const AUTO_SUBMIT_DISABLED: u64 = 1;

/// Slot 10 of the newer factory: CreateQueue with a 0x20-byte desc – the 0x18 of
/// `factory_create_queue`, then the queue's options u64 (a retail game: `AutoSubmitDisabled`).
unsafe extern "system" fn factory_create_queue1(_p: *mut c_void, desc: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let mut options = 0;
    if !desc.is_null() {
        options = (desc.add(0x18) as *const u64).read_unaligned();
        static SEEN: AtomicBool = AtomicBool::new(false);
        if !SEEN.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("DirectStorage: CreateQueue (0x20 desc), options {options:#x}");
        }
        if options & !AUTO_SUBMIT_DISABLED != 0 {
            warn_once("DSTORAGE_QUEUE_OPTIONS", format_args!("unknown queue option bits {:#x}", options & !AUTO_SUBMIT_DISABLED));
        }
    }
    create_queue(desc, riid, out, options & AUTO_SUBMIT_DISABLED == 0)
}

unsafe extern "system" fn factory_set_cpu_affinity(_p: *mut c_void, _mask: u64) -> HRESULT {
    S_OK
}

unsafe extern "system" fn factory_set_debug_flags(_p: *mut c_void, _flags: u32) {}

unsafe extern "system" fn factory_set_staging_buffer_size(_p: *mut c_void, _bytes: u32) -> HRESULT {
    S_OK
}

// ---------------------------------------------------------------------------------------
// files (SSD per-worker ReOpenFile handle pool)
// ---------------------------------------------------------------------------------------

/// Maximum idle reopened handles cached per open DirectStorage archive file.
const MAX_POOLED_HANDLES: usize = 16;

/// `CTL_CODE(IOCTL_STORAGE_BASE = 0x2d, 0x500, METHOD_BUFFERED = 0, FILE_ANY_ACCESS = 0)`.
const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
/// `STORAGE_PROPERTY_ID::StorageDeviceSeekPenaltyProperty`.
const STORAGE_DEVICE_SEEK_PENALTY_PROPERTY: u32 = 7;
/// `STORAGE_QUERY_TYPE::PropertyStandardQuery`.
const PROPERTY_STANDARD_QUERY: u32 = 0;

#[repr(C)]
#[allow(dead_code)] // Fields are read by the Win32 DeviceIoControl kernel boundary.
struct StoragePropertyQuery {
    property_id: u32,
    query_type: u32,
    additional_parameters: [u8; 1],
}

#[repr(C)]
struct DeviceSeekPenaltyDescriptor {
    #[allow(dead_code)] // Part of the Win32 DEVICE_SEEK_PENALTY_DESCRIPTOR ABI layout.
    version: u32,
    size: u32,
    incurs_seek_penalty: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HandlePoolMode {
    Off,
    Auto,
    Force,
}

/// Parse `UCL_DSTORAGE_HANDLE_POOL`: `"0"`/`"false"`/`"off"` disables (for A/B),
/// `"1"`/`"true"`/`"on"` forces pooling, unset/`"auto"` enables on non-rotational volumes.
fn parse_handle_pool_env(raw: Option<&str>) -> HandlePoolMode {
    match raw.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => HandlePoolMode::Off,
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") => HandlePoolMode::Force,
        _ => HandlePoolMode::Auto,
    }
}

fn handle_pool_mode() -> HandlePoolMode {
    static MODE: OnceLock<HandlePoolMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_handle_pool_env(std::env::var("UCL_DSTORAGE_HANDLE_POOL").ok().as_deref()))
}

/// Parse `DEVICE_SEEK_PENALTY_DESCRIPTOR` returned by `IOCTL_STORAGE_QUERY_PROPERTY`.
/// Returns `Some(incurs_seek_penalty)` when `bytes_returned` and `desc.size` cover the struct.
fn parse_seek_penalty_descriptor(desc: &DeviceSeekPenaltyDescriptor, bytes_returned: u32) -> Option<bool> {
    let min = std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32;
    if bytes_returned < min || desc.size < min {
        return None;
    }
    Some(desc.incurs_seek_penalty != 0)
}

/// Extract the `\\?\Volume{...}` device path prefix (without trailing backslash) from the UTF-16
/// string returned by `GetFinalPathNameByHandleW(..., VOLUME_NAME_GUID)`.
fn extract_volume_guid_prefix(path: &[u16]) -> Option<Vec<u16>> {
    const PREFIX: [u16; 11] = [
        b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16,
        b'V' as u16, b'o' as u16, b'l' as u16, b'u' as u16, b'm' as u16, b'e' as u16, b'{' as u16,
    ];
    if !path.starts_with(&PREFIX) {
        return None;
    }
    let rel_end = path[PREFIX.len()..].iter().position(|&c| c == b'}' as u16)?;
    let end = PREFIX.len() + rel_end;
    if end == PREFIX.len() {
        return None;
    }
    Some(path[..=end].to_vec())
}

fn volume_guid_for_handle(handle: HANDLE) -> Option<Vec<u16>> {
    let mut buf = vec![0u16; 512];
    let n = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, VOLUME_NAME_GUID) } as usize;
    if n == 0 {
        return None;
    }
    if n >= buf.len() {
        buf.resize(n + 1, 0);
        let n2 = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), buf.len() as u32, VOLUME_NAME_GUID) } as usize;
        if n2 == 0 || n2 >= buf.len() {
            return None;
        }
        return extract_volume_guid_prefix(&buf[..n2]);
    }
    extract_volume_guid_prefix(&buf[..n])
}

/// Query `StorageDeviceSeekPenaltyProperty` on a `\\?\Volume{...}` device handle opened with
/// `desired_access = 0` (no admin privileges required).
fn probe_volume_seek_penalty(vol_guid: &[u16]) -> Option<bool> {
    let mut vol_nul = Vec::with_capacity(vol_guid.len() + 1);
    vol_nul.extend_from_slice(vol_guid);
    vol_nul.push(0);
    let raw = unsafe {
        CreateFileW(
            vol_nul.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if raw.is_null() || raw == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: `raw` is a newly opened kernel volume handle validated non-null and != INVALID_HANDLE_VALUE.
    let _vol = unsafe { OwnedHandle::from_raw_handle(raw) };
    let query = StoragePropertyQuery {
        property_id: STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
        query_type: PROPERTY_STANDARD_QUERY,
        additional_parameters: [0],
    };
    let mut desc = DeviceSeekPenaltyDescriptor { version: 0, size: 0, incurs_seek_penalty: 1 };
    let mut returned = 0u32;
    let ok = unsafe {
        DeviceIoControl(
            raw,
            IOCTL_STORAGE_QUERY_PROPERTY,
            &query as *const _ as *const c_void,
            std::mem::size_of::<StoragePropertyQuery>() as u32,
            &mut desc as *mut _ as *mut c_void,
            std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    parse_seek_penalty_descriptor(&desc, returned)
}

fn volume_seek_penalty_cached(file: &std::fs::File) -> Option<bool> {
    static CACHE: Mutex<Option<HashMap<Vec<u16>, Option<bool>>>> = Mutex::new(None);
    let vol_guid = volume_guid_for_handle(file.as_raw_handle())?;
    if let Some(&cached) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(&vol_guid)) {
        return cached;
    }
    // Run Win32 volume I/O outside the cache mutex.
    let probed = probe_volume_seek_penalty(&vol_guid);
    CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(vol_guid, probed);
    probed
}

fn should_pool_handles(file: &std::fs::File) -> bool {
    match handle_pool_mode() {
        HandlePoolMode::Off => {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                crate::xlog_info!("DirectStorage: per-worker file handle pool disabled (UCL_DSTORAGE_HANDLE_POOL=0)");
            }
            false
        }
        HandlePoolMode::Force => {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                crate::xlog_info!("DirectStorage: per-worker file handle pool forced on (UCL_DSTORAGE_HANDLE_POOL=1, cap {MAX_POOLED_HANDLES})");
            }
            true
        }
        HandlePoolMode::Auto => {
            if crate::util::under_wine() {
                return false;
            }
            match volume_seek_penalty_cached(file) {
                Some(false) => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        crate::xlog_info!(
                            "DirectStorage: non-rotational volume detected – enabling per-worker ReOpenFile handle pool (cap {MAX_POOLED_HANDLES})"
                        );
                    }
                    true
                }
                Some(true) => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        crate::xlog_info!("DirectStorage: rotational volume detected – keeping serialized primary file handle");
                    }
                    false
                }
                None => {
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        crate::xlog_info!("DirectStorage: volume seek-penalty unavailable – keeping serialized primary file handle");
                    }
                    false
                }
            }
        }
    }
}

/// Reopen an independent read-only Windows file object from `primary` so concurrent worker reads
/// bypass the Windows I/O Manager's per-FileObject synchronous lock.
fn reopen_read_handle(primary: &std::fs::File) -> Option<std::fs::File> {
    let raw = unsafe {
        ReOpenFile(
            primary.as_raw_handle(),
            FILE_GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_RANDOM_ACCESS,
        )
    };
    if raw.is_null() || raw == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: `ReOpenFile` returned a valid, uniquely owned file handle.
    Some(unsafe { std::fs::File::from_raw_handle(raw) })
}

enum ReaderHandle {
    Primary(Arc<std::fs::File>),
    Reopened(std::fs::File),
}

struct PooledFile<'a> {
    handle: Option<ReaderHandle>,
    pool: &'a HandlePool,
}

impl Deref for PooledFile<'_> {
    type Target = std::fs::File;

    fn deref(&self) -> &Self::Target {
        match self.handle.as_ref().expect("PooledFile handle present until drop") {
            ReaderHandle::Primary(f) => f,
            ReaderHandle::Reopened(f) => f,
        }
    }
}

impl Drop for PooledFile<'_> {
    fn drop(&mut self) {
        let Some(ReaderHandle::Reopened(f)) = self.handle.take() else { return };
        self.pool.release(f);
    }
}

struct HandlePool {
    enabled: bool,
    cap: usize,
    closed: AtomicBool,
    /// Latched once `ReOpenFile` fails so we fall back cleanly to the primary handle without retrying.
    reopen_failed: AtomicBool,
    idle: Mutex<Vec<std::fs::File>>,
}

impl HandlePool {
    fn new(enabled: bool, cap: usize) -> Self {
        Self {
            enabled,
            cap,
            closed: AtomicBool::new(false),
            reopen_failed: AtomicBool::new(false),
            idle: Mutex::new(Vec::new()),
        }
    }

    fn acquire(&self, primary: Arc<std::fs::File>) -> PooledFile<'_> {
        if !self.enabled || self.cap == 0 || self.closed.load(Ordering::Acquire) {
            return PooledFile { handle: Some(ReaderHandle::Primary(primary)), pool: self };
        }
        if let Some(f) = self.idle.lock().unwrap().pop() {
            return PooledFile { handle: Some(ReaderHandle::Reopened(f)), pool: self };
        }
        if !self.reopen_failed.load(Ordering::Acquire) {
            if let Some(f) = reopen_read_handle(&primary) {
                return PooledFile { handle: Some(ReaderHandle::Reopened(f)), pool: self };
            }
            self.reopen_failed.store(true, Ordering::Release);
        }
        PooledFile { handle: Some(ReaderHandle::Primary(primary)), pool: self }
    }

    fn release(&self, f: std::fs::File) {
        // Lock `idle` before observing `closed` so `close()` cannot miss a handle returned concurrently.
        let excess = {
            let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
            if !self.closed.load(Ordering::Acquire) && idle.len() < self.cap {
                idle.push(f);
                None
            } else {
                Some(f)
            }
        };
        drop(excess);
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let drained = std::mem::take(&mut *self.idle.lock().unwrap());
        drop(drained);
    }
}

struct FileInner {
    id: u32,
    path: Vec<u16>,
    file: Mutex<Option<Arc<std::fs::File>>>,
    pool: HandlePool,
}

impl FileInner {
    fn handle(&self) -> Option<Arc<std::fs::File>> {
        self.file.lock().unwrap().clone()
    }

    fn acquire_reader(&self) -> Option<PooledFile<'_>> {
        let primary = self.handle()?;
        Some(self.pool.acquire(primary))
    }

    fn close(&self) {
        let primary = self.file.lock().unwrap().take();
        self.pool.close();
        drop(primary);
    }
}

fn file_vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        vtable(
            "IDStorageFileX",
            &[file_qi as usize, file_add_ref as usize, file_release as usize, file_close as usize, file_get_handle as usize, file_unknown as usize, file_unknown as usize, file_get_id as usize],
            12,
        )
    })
}

unsafe extern "system" fn factory_open_file(_p: *mut c_void, path: *const u16, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    static NEXT_ID: AtomicU32 = AtomicU32::new(1);
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let Some(name) = crate::util::from_wide_ptr(path) else { return E_INVALIDARG };
    // through the VFS hooks, as the title's own CreateFileW
    let file = match std::fs::File::open(&name) {
        Ok(f) => f,
        Err(e) => {
            crate::xlog_warn!("DirectStorage: OpenFile '{name}': {e}");
            return e.raw_os_error().map_or(E_INVALIDARG, |c| (0x8007_0000u32 | (c as u32 & 0xFFFF)) as i32);
        }
    };
    let pool_enabled = should_pool_handles(&file);
    let inner = Arc::new(FileInner {
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        path: name.encode_utf16().collect(),
        file: Mutex::new(Some(Arc::new(file))),
        pool: HandlePool::new(pool_enabled, MAX_POOLED_HANDLES),
    });
    let o = new_object(file_vtbl(), inner);
    let hr = file_qi(o, riid, out);
    file_release(o);
    hr
}

unsafe extern "system" fn file_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    query(p, &IID_FILE, riid, out, add_ref::<FileInner>)
}

unsafe extern "system" fn file_add_ref(p: *mut c_void) -> u32 {
    add_ref::<FileInner>(p)
}

unsafe extern "system" fn file_release(p: *mut c_void) -> u32 {
    release::<FileInner>(p)
}

unsafe extern "system" fn file_close(p: *mut c_void) {
    inner::<FileInner>(p).close();
}

/// a handle of the title's own (it closes it)
unsafe extern "system" fn file_get_handle(p: *mut c_void) -> HANDLE {
    let Some(f) = inner::<FileInner>(p).handle() else { return std::ptr::null_mut() };
    let mut h: HANDLE = std::ptr::null_mut();
    let me = GetCurrentProcess();
    if DuplicateHandle(me, f.as_raw_handle() as HANDLE, me, &mut h, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
        return std::ptr::null_mut();
    }
    h
}

unsafe extern "system" fn file_unknown(_p: *mut c_void) -> HRESULT {
    warn_once("IDStorageFileX #5 / #6", format_args!("not modelled"));
    E_NOTIMPL
}

unsafe extern "system" fn file_get_id(p: *mut c_void) -> u32 {
    let f = inner::<FileInner>(p);
    if f.handle().is_some() {
        f.id
    } else {
        u32::MAX
    }
}

// ---------------------------------------------------------------------------------------
// status arrays
// ---------------------------------------------------------------------------------------

struct StatusInner {
    slots: Box<[AtomicI32]>,
}

fn status_vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        vtable(
            "IDStorageStatusArrayX",
            &[status_qi as usize, status_add_ref as usize, status_release as usize, status_is_complete as usize, status_get_hresult as usize],
            10,
        )
    })
}

unsafe extern "system" fn factory_create_status_array(_p: *mut c_void, capacity: u32, _name: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if capacity == 0 || capacity > 1 << 20 {
        return E_INVALIDARG;
    }
    // a slot nothing was enqueued into is complete (S_OK); EnqueueStatus makes it E_PENDING
    let inner = Arc::new(StatusInner { slots: (0..capacity).map(|_| AtomicI32::new(S_OK)).collect() });
    let o = new_object(status_vtbl(), inner);
    let hr = status_qi(o, riid, out);
    status_release(o);
    hr
}

unsafe extern "system" fn status_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    query(p, &IID_STATUS_ARRAY, riid, out, add_ref::<StatusInner>)
}

unsafe extern "system" fn status_add_ref(p: *mut c_void) -> u32 {
    add_ref::<StatusInner>(p)
}

unsafe extern "system" fn status_release(p: *mut c_void) -> u32 {
    release::<StatusInner>(p)
}

unsafe extern "system" fn status_is_complete(p: *mut c_void, index: u32) -> bool {
    let complete = inner::<StatusInner>(p).slots.get(index as usize).is_some_and(|s| s.load(Ordering::Acquire) != E_PENDING);
    idle_state::note_status_asked(complete);
    complete
}

unsafe extern "system" fn status_get_hresult(p: *mut c_void, index: u32) -> HRESULT {
    let status = inner::<StatusInner>(p).slots.get(index as usize).map_or(E_INVALIDARG, |s| s.load(Ordering::Acquire));
    idle_state::note_status_asked(status != E_PENDING);
    status
}

// ---------------------------------------------------------------------------------------
// requests
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Request {
    options: u64,
    destination: u64,
    destination_page_offset: u16,
    destination_size: u32,
    source: u64,
    offset: u64,
    source_page_offset: u16,
    source_size: u32,
    intermediate_size: u32,
    tag: u64,
}

impl Request {
    fn parse(b: &[u8; REQUEST_BYTES]) -> Request {
        let q = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let d = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let w = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap());
        let options = q(0);
        let memory = options & SOURCE_MEMORY_BIT != 0;
        let dest_phys = options & DEST_PHYS_PAGES_BIT != 0;
        let src_phys = memory && (options & SOURCE_PHYS_PAGES_BIT != 0);
        Request {
            options,
            destination: q(8),
            destination_page_offset: if dest_phys { w(0x10) } else { 0 },
            destination_size: d(0x18),
            source: q(0x20),
            offset: if memory { 0 } else { q(0x28) },
            source_page_offset: if src_phys { w(0x28) } else { 0 },
            source_size: d(0x30),
            intermediate_size: d(0x34),
            tag: q(0x38),
        }
    }

    fn zlib(&self) -> bool {
        self.options & ZLIB_BIT != 0
    }

    fn bcpack(&self) -> u8 {
        ((self.options & BCPACK_MASK) >> BCPACK_SHIFT) as u8
    }

    fn swizzle(&self) -> u16 {
        ((self.options & SWIZZLE_MASK) >> SWIZZLE_SHIFT) as u16
    }

    fn dest_physical_pages(&self) -> bool {
        self.options & DEST_PHYS_PAGES_BIT != 0
    }

    fn memory_source(&self) -> bool {
        self.options & SOURCE_MEMORY_BIT != 0
    }

    fn source_physical_pages(&self) -> bool {
        self.options & SOURCE_PHYS_PAGES_BIT != 0
    }

    /// What a queue of `source_memory` refuses at enqueue.
    fn check(&self, source_memory: bool) -> Result<(), HRESULT> {
        if self.memory_source() != source_memory || (self.source_physical_pages() && !self.memory_source()) {
            return Err(E_SOURCE_TYPE);
        }
        if self.destination == 0 || (self.memory_source() && self.source == 0) {
            return Err(E_ACCESS_VIOLATION);
        }
        if self.options & !KNOWN_OPTIONS_MASK != 0 {
            warn_once("DSTORAGE_REQUEST_OPTIONS", format_args!("unknown high option bits {:#x}", self.options & !KNOWN_OPTIONS_MASK));
        }
        if self.swizzle() != 0 {
            warn_once("SwizzleMode", format_args!("hardware swizzle mode {} unsupported", self.swizzle()));
            return Err(E_DECOMPRESSION);
        }
        match (self.zlib(), self.bcpack()) {
            // Uncompressed copy: source and destination sizes must match.
            (false, 0) => {
                if self.destination_size != self.source_size || (self.intermediate_size != 0 && self.intermediate_size != self.destination_size) {
                    return Err(E_DESTINATION_SIZE);
                }
            }
            // Zlib decompression: if `intermediate_size > 0`, inflate into an intermediate buffer
            // of that size (`source_size < intermediate_size <= destination_size`) before copying.
            (true, 0) => {
                if self.intermediate_size == 0 {
                    if self.destination_size <= self.source_size {
                        return Err(E_DESTINATION_SIZE);
                    }
                } else if self.intermediate_size <= self.source_size || self.intermediate_size > self.destination_size {
                    return Err(E_DESTINATION_SIZE);
                }
            }
            // Two-stage zlib -> BCPack: validate intermediate bounds when supplied, then refuse the
            // BCPack modes without a decoder (counted and logged at enqueue, `BcpackRefusals`).
            (true, bc) => {
                if self.intermediate_size != 0 && (self.intermediate_size <= self.source_size || self.destination_size <= self.intermediate_size) {
                    return Err(E_DESTINATION_SIZE);
                }
                if !super::bcpack::can_decode(bc) {
                    return Err(E_DECOMPRESSION);
                }
            }
            // Single-stage BCPack: `intermediate_size` must be 0, then refuse the modes without a decoder.
            (false, bc) => {
                if self.intermediate_size != 0 {
                    return Err(E_DESTINATION_SIZE);
                }
                if !super::bcpack::can_decode(bc) {
                    return Err(E_DECOMPRESSION);
                }
            }
        }
        if let Some(block) = super::bcpack::block_size(self.bcpack()) {
            if self.destination_size == 0 || self.destination_size as usize % block != 0 {
                return Err(E_DESTINATION_SIZE);
            }
        }
        Ok(())
    }
}

/// Snapshot a `PULONG_PTR` physical page array at enqueue time (callers often stack-allocate it).
/// `[p, p + len)` overlaps the calling thread's stack.
fn on_callers_stack(p: usize, len: usize) -> bool {
    let (mut lo, mut hi) = (0usize, 0usize);
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi) };
    p < hi && p.saturating_add(len.max(1)) > lo
}

unsafe fn snapshot_page_array(ptr: u64, offset: u16, byte_len: u32) -> Result<Vec<usize>, HRESULT> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let Some(span) = (offset as usize).checked_add(byte_len as usize) else {
        return Err(E_DESTINATION_SIZE);
    };
    let count = span.div_ceil(crate::hle::kernelx::PHYS_PAGE_SIZE);
    let Some(bytes) = count.checked_mul(std::mem::size_of::<usize>()) else {
        return Err(E_ACCESS_VIOLATION);
    };
    let mut pages = vec![0usize; count];
    if !read_own(ptr as usize, pages.as_mut_ptr() as *mut u8, bytes) {
        return Err(E_ACCESS_VIOLATION);
    }
    Ok(pages)
}

/// `len` bytes of this process at `at` into `out`, false when any cannot be read (a page not
/// committed, or decommitted meanwhile: the kernel's copy fails, nothing faults)
pub(crate) unsafe fn read_own(at: usize, out: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let read = |at: usize, out: *mut u8, len: usize| {
        let mut done = 0usize;
        ReadProcessMemory(GetCurrentProcess(), at as *const c_void, out as *mut c_void, len, &mut done) != 0 && done == len
    };
    if at == 0 {
        return false;
    }
    if read(at, out, len) {
        return true;
    }
    // memory committed on first use and still not (`kernelx::lazy`) is reserved to the OS: read
    // page by page, zeros for those pages (left uncommitted)
    use crate::hle::kernelx::lazy;
    if !lazy::sparse_any(at, len) {
        return false;
    }
    let end = at + len;
    let mut cur = at;
    while cur < end {
        let next = ((cur & !(lazy::PAGE - 1)) + lazy::PAGE).min(end);
        let dst = out.add(cur - at);
        if lazy::sparse_is_marked(cur) {
            std::ptr::write_bytes(dst, 0, next - cur);
        } else if !read(cur, dst, next - cur) {
            return false;
        }
        cur = next;
    }
    true
}

/// Whether `[p, p + n)` lies in UCL's sparse windows: memory the title's GPU heaps are in. UCL
/// commits their allocations whole; a part of one that the title gave back is found by the write
/// (`write_title`), not by a query of the pages (a VirtualQuery there walks to the end of the
/// committed run: 3-5 ms each for a 1-2 GB heap).
fn in_sparse_memory(p: usize, n: usize) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    n > 0 && u.is_sparse(p) && p.checked_add(n - 1).is_some_and(|e| u.is_sparse(e))
}

/// `use_it` with the pages of `[at, at + n)` at these addresses, or false. A page the title maps at
/// several addresses has its bytes at one of them here (`kernelx::bring_back`), and another thread
/// that uses another of its addresses takes them away again at any time: it comes back and is
/// tried again. On the console the page is at all of them at once and no such request fails.
fn with_pages_here(at: usize, n: usize, step: &str, use_it: impl FnMut() -> bool) -> bool {
    let (ok, tries) = retry_with(|| crate::hle::kernelx::bring_back(at, n), use_it);
    if tries > 1 || !ok {
        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let k = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
        if !ok || k.is_power_of_two() {
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            unsafe { VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) };
            crate::xlog_warn!(
                "DirectStorage: destination {at:#x} ({n} bytes) {} as it was {step}, {tries} tries (#{k}); sparse {}, now state {:#x} protection {:#x} for {:#x} bytes",
                if ok { "came back" } else { "was not there" }, in_sparse_memory(at, n), m.State, m.Protect, m.RegionSize
            );
        }
    }
    ok
}

/// `with_pages_here` for a write: done again when a page left the range meanwhile. It can take the
/// bytes with it from before the write, which then lands at an address nobody reads any more and
/// does not fail.
fn write_pages_here(at: usize, n: usize, mut write: impl FnMut() -> bool) -> bool {
    let (ok, tries) = until_still(|| crate::hle::kernelx::times_given_up(at, n), || with_pages_here(at, n, "written", &mut write));
    if tries > 1 {
        static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let k = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
        if k.is_power_of_two() {
            crate::xlog_info!("DirectStorage: a page of destination {at:#x} ({n} bytes) moved while it was written: written again, {tries} tries (#{k})");
        }
    }
    ok
}

/// `write` until `moves` is the same after it as before; whether it succeeded, and the tries.
fn until_still(moves: impl Fn() -> u64, mut write: impl FnMut() -> bool) -> (bool, u32) {
    const TRIES: u32 = 8;
    let mut before = moves();
    for k in 1..=TRIES {
        if !write() {
            return (false, k);
        }
        let after = moves();
        if after == before {
            return (true, k);
        }
        before = after;
    }
    (true, TRIES)
}

/// Whether `use_it` succeeded, and at which try. `back`: whether pages came back.
fn retry_with(mut back: impl FnMut() -> bool, mut use_it: impl FnMut() -> bool) -> (bool, u32) {
    const TRIES: u32 = 8;
    back();
    for k in 1..TRIES {
        if use_it() {
            return (true, k);
        }
        // (none to bring back: another thread did so meanwhile, or the memory is gone)
        if !back() {
            return (use_it(), k + 1);
        }
    }
    (use_it(), TRIES)
}

/// The bytes into the title's memory; false when the memory is not there (a write that faults).
unsafe fn write_title(p: usize, bytes: &[u8]) -> bool {
    crate::util::write_current_process_checked(p, bytes)
}

/// Where the CPU reads or writes `[p, p + n)` of the title's memory for a request: a GPU view of
/// its memory in a view window (`d3d12x::gpu_view_demand`; the CPU cannot touch it) at the CPU view
/// behind it, whose pages the view's tiles show – a retail title gives DirectStorage the GPU
/// view's addresses; any other address as it is. None: the range runs past its GPU view, or its
/// pages are kept apart (the queue's page mappings: written there, it would land in another
/// page's bytes).
fn cpu_range(p: usize, n: usize) -> Option<usize> {
    cpu_range_in(p, n, |a| crate::hle::d3d12x::gpu_view_demand::is_view(a as u64))
}

/// `cpu_range`, with `in_view` saying which addresses lie in a view window.
fn cpu_range_in(p: usize, n: usize, in_view: impl Fn(usize) -> bool) -> Option<usize> {
    if p == 0 || !in_view(p) {
        return Some(p);
    }
    // (every page of the range, not only its first and last byte)
    crate::hle::d3d12x::gpu_view_demand::cpu_run(p as u64, n as u64).map(|c| c as usize)
}

/// Whether `n` bytes at `p` are committed, writable memory.
fn writable(p: usize, n: usize) -> bool {
    let Some(end) = p.checked_add(n) else { return false };
    crate::hle::kernelx::lazy::ensure(p, n);
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(p, n)) {
        return true;
    }
    if crate::hle::d3d12x::sparse::known_writable(p, n) {
        return true;
    }
    let mut at = p;
    while at < end {
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) } == 0 {
            return false;
        }
        let rw = 0x04 | 0x08 | 0x40 | 0x80; // PAGE_READWRITE / WRITECOPY / EXECUTE_READWRITE / EXECUTE_WRITECOPY
        if m.State != MEM_COMMIT || m.Protect & rw == 0 || m.Protect & 0x100 != 0 {
            return false;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    true
}

fn read_exact_at(f: &std::fs::File, offset: u64, buf: &mut [u8]) -> Result<(), HRESULT> {
    let mut done = 0;
    while done < buf.len() {
        match f.seek_read(&mut buf[done..], offset + done as u64) {
            Ok(0) => return Err(E_END_OF_FILE),
            Ok(n) => done += n,
            Err(e) if e.raw_os_error() == Some(38) => return Err(E_END_OF_FILE), // ERROR_HANDLE_EOF
            Err(e) => return Err(e.raw_os_error().map_or(E_ABORT, |c| (0x8007_0000u32 | (c as u32 & 0xFFFF)) as i32)),
        }
    }
    Ok(())
}

static REQUESTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// (requests run, bytes delivered, requests failed) so far
pub fn counters() -> (u64, u64, u64) {
    (REQUESTS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed), FAILED.load(Ordering::Relaxed))
}

fn note_request(r: &Request) {
    let n = r.destination_size as usize;
    // the first requests: where a title's data goes and how it is packed
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    REQUESTS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(n as u64, Ordering::Relaxed);
    if k < 16 || k.is_power_of_two() {
        crate::xlog_info!(
            "DirectStorage: request #{k}: options {:#x} ({} source{}), destination {:#x}{} ({n} bytes, page offset {}), source size {}, intermediate {}",
            r.options,
            if r.memory_source() { "memory" } else { "file" },
            if r.zlib() { ", zlib" } else { "" },
            r.destination,
            if r.dest_physical_pages() { " (physical pages)" } else { "" },
            r.destination_page_offset,
            r.source_size,
            r.intermediate_size
        );
    }
    // destinations in a GPU view (written at its CPU view, `cpu_range`)
    if !r.dest_physical_pages() && crate::hle::d3d12x::gpu_view_demand::is_view(r.destination) {
        static VIEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static VIEW_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let k = VIEW.fetch_add(1, Ordering::Relaxed) + 1;
        let b = VIEW_BYTES.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
        if k.is_power_of_two() {
            crate::xlog_info!("DirectStorage: {k} requests so far into a GPU view of the title's memory ({} MB), written at its CPU view", b >> 20);
        }
    }
}

/// Maximum file input retained by a sequential queue worker between requests.
const MAX_CACHED_FILE_INPUT: usize = 1024 * 1024;

/// Copy a memory-backed request's source bytes (physical pages or virtual/GPU-view range) into `out`.
unsafe fn read_memory_source(r: &Request, src_pages: Option<&[usize]>, out: &mut [u8]) -> Result<(), HRESULT> {
    if r.source_physical_pages() {
        let pages = src_pages.ok_or(E_ACCESS_VIOLATION)?;
        if !crate::hle::kernelx::read_physical_pages(pages, r.source_page_offset as usize, out) {
            return Err(E_ACCESS_VIOLATION);
        }
    } else {
        let at = cpu_range(r.source as usize, out.len()).ok_or(E_ACCESS_VIOLATION)?;
        if !crate::gpu::shader::readable(at, out.len()) {
            return Err(E_ACCESS_VIOLATION);
        }
        if !out.is_empty() {
            std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len());
        }
    }
    Ok(())
}

/// Deliver decoded `payload` bytes into a physical-page destination, honoring late-filled
/// and post-enqueue-rewritten page lists just like the console.
unsafe fn deliver_physical_pages(
    r: &Request,
    dest_pages: Option<&[usize]>,
    dest_on_stack: bool,
    payload: &[u8],
) -> Result<(), HRESULT> {
    let pages = dest_pages.ok_or(E_ACCESS_VIOLATION)?;
    // The console reads the page list when it runs the request. A retail title keeps its
    // lists in slots of its own table and writes a slot's pages after EnqueueRequest, so at
    // enqueue a slot can still name the pages of its previous request: written there, the
    // data lands in memory the title has since used for something else, or in freed pages.
    // The list as it is now is taken when all its pages are allocated. A list that was on the
    // enqueuing thread's stack keeps the snapshot: that memory is reused once the call
    // returns, and a page ID written there since can belong to another allocation.
    const STACK_PAGE_LIST_CAP: usize = 64;
    let mut current_stack = [0usize; STACK_PAGE_LIST_CAP];
    let mut current_heap = Vec::new();
    let current: &mut [usize] = if pages.len() <= STACK_PAGE_LIST_CAP {
        &mut current_stack[..pages.len()]
    } else {
        current_heap.resize(pages.len(), 0);
        &mut current_heap
    };
    let pages: &[usize] = if !dest_on_stack
        && read_own(r.destination as usize, current.as_mut_ptr() as *mut u8, std::mem::size_of_val(pages))
        && *current != *pages
        && crate::hle::kernelx::physical_pages_live(current)
    {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let k = N.fetch_add(1, Ordering::Relaxed) + 1;
        if k == 1 || k.is_power_of_two() {
            crate::xlog_info!("DirectStorage: {k} page lists written after their request was enqueued: the pages named at execution are used");
        }
        &*current
    } else {
        pages
    };
    // A page number of 0 in the snapshot taken at enqueue (no page has it): the entry is
    // read again now. A retail title keeps its page arrays in its own tables and fills an
    // entry after EnqueueRequest – its streaming requests were refused by the thousand
    // with page 0. The title keeps an array with such an entry until the request is done: one
    // it has freed or reused meanwhile cannot be told from a late fill. Read like the snapshot
    // (`read_own`): an array unmapped since then fails the request instead of faulting in this
    // worker (#476).
    let mut late_stack = [0usize; STACK_PAGE_LIST_CAP];
    let mut late_heap = Vec::new();
    let pages: &[usize] = if pages.contains(&0) {
        let now: &mut [usize] = if pages.len() <= STACK_PAGE_LIST_CAP {
            &mut late_stack[..pages.len()]
        } else {
            late_heap.resize(pages.len(), 0);
            &mut late_heap
        };
        if read_own(r.destination as usize, now.as_mut_ptr() as *mut u8, std::mem::size_of_val(pages)) {
            for (dst, &then) in now.iter_mut().zip(pages) {
                if then != 0 {
                    *dst = then;
                }
            }
            &*now
        } else {
            pages
        }
    } else {
        pages
    };
    if !crate::hle::kernelx::write_physical_pages(pages, r.destination_page_offset as usize, payload) {
        return Err(E_ACCESS_VIOLATION);
    }
    verify::copied_to_pages(pages, r.destination_page_offset as usize, payload);
    Ok(())
}

#[cfg(test)]
unsafe fn execute(
    r: &Request, file: Option<&FileInner>, dest_pages: Option<&[usize]>,
    dest_on_stack: bool, src_pages: Option<&[usize]>, file_input: Option<&mut Vec<u8>>,
) -> Result<(), HRESULT> {
    execute_with_scratch(r, file, dest_pages, dest_on_stack, src_pages, file_input, None)
}

/// Run a request; the destination gets the bytes or nothing.
unsafe fn execute_with_scratch(
    r: &Request,
    file: Option<&FileInner>,
    dest_pages: Option<&[usize]>,
    dest_on_stack: bool,
    src_pages: Option<&[usize]>,
    file_input: Option<&mut Vec<u8>>,
    scratch: Option<&mut parallel::WorkerScratch>,
) -> Result<(), HRESULT> {
    let n = r.destination_size as usize;
    note_request(r);
    let trace = destination_trace::Probe::begin(r);
    // (a page list is read where it is: only a destination of bytes can be a GPU view)
    let dest = if r.dest_physical_pages() { r.destination as usize } else { cpu_range(r.destination as usize, n).ok_or(E_ACCESS_VIOLATION)? };
    let sparse_dest = !r.dest_physical_pages() && in_sparse_memory(dest, n);
    if !r.dest_physical_pages() && !with_pages_here(dest, n, "asked", || sparse_dest || writable(dest, n)) {
        return Err(E_ACCESS_VIOLATION);
    }
    let source_len = r.source_size as usize;
    let src: Cow<'_, [u8]> = if r.memory_source() {
        let mut b = vec![0u8; source_len];
        read_memory_source(r, src_pages, &mut b)?;
        Cow::Owned(b)
    } else {
        let f = file.and_then(FileInner::acquire_reader).ok_or(E_FILE_HANDLE)?;
        match file_input {
            Some(cached) if source_len <= MAX_CACHED_FILE_INPUT => {
                if cached.len() < source_len {
                    let len = source_len.next_power_of_two();
                    cached.reserve_exact(len - cached.len());
                    cached.resize(len, 0);
                }
                // Keep the initialized tail for future requests but expose only bytes
                // read by this one. A partial read fails before decode or delivery.
                let bytes = &mut cached[..source_len];
                read_exact_at(&f, r.offset, bytes)?;
                Cow::Borrowed(bytes)
            }
            _ => {
                let mut bytes = vec![0u8; source_len];
                read_exact_at(&f, r.offset, &mut bytes)?;
                Cow::Owned(bytes)
            }
        }
    };

    verify::source(r, file, &src);

    let bc = r.bcpack();
    if r.swizzle() != 0 || (bc != 0 && !super::bcpack::can_decode(bc)) {
        return Err(E_DECOMPRESSION);
    }

    let keep_scratch = scratch.is_some();
    let mut local_scratch = parallel::WorkerScratch::default();
    let ws = match scratch {
        Some(ws) => ws,
        None => &mut local_scratch,
    };

    // the stages in the console's order: zlib, then BCPack
    let result = (|| -> Result<(), HRESULT> {
        let parallel::WorkerScratch { stage1: stage1_buf, bcpack_records, output: out_buf } = &mut *ws;
        let stage1: &[u8] = if r.zlib() {
            let stage1_len = if r.intermediate_size != 0 { r.intermediate_size as usize } else { n };
            // zlib yields `intermediate_size` bytes; when the title names none, the destination's
            // size, or before BCPack a stream of any size up to it. That last case is UCL's
            // leniency, as is a BCPack stream no smaller than its blocks: the GDK documents
            // `IntermediateSize` as the size of the stream BCPack reads, and what the console does
            // with a request that leaves it 0 was not tested.
            let exact = bc == 0 || r.intermediate_size != 0;
            let buf_len = if bc == 0 { stage1_len.max(n) } else { stage1_len };
            parallel::WorkerScratch::prepare_zeroed(stage1_buf, buf_len);
            let written = parallel::decompress_zlib_slice(&src, &mut stage1_buf[..stage1_len], exact)?;
            if bc == 0 { &stage1_buf[..n] } else { &stage1_buf[..written] }
        } else {
            &src
        };
        let payload: &[u8] = if bc != 0 {
            parallel::WorkerScratch::prepare_zeroed(out_buf, n);
            bcpack_unpack_into(bc, stage1, &mut out_buf[..n], bcpack_records)?;
            &out_buf[..n]
        } else {
            stage1
        };

        if r.dest_physical_pages() {
            unsafe { deliver_physical_pages(r, dest_pages, dest_on_stack, &payload[..n])? };
        } else if n > 0 {
            if let Some(t) = &trace {
                t.before_copy(dest);
            }
            crate::hle::kernelx::page_log::note("DirectStorage write", dest, 0, n);
            // (plain memory, too, can be a page the title maps at several addresses: it can leave
            // between the look above and the copy)
            if !write_pages_here(dest, n, || (sparse_dest || writable(dest, n)) && unsafe { write_title(dest, &payload[..n]) }) {
                if let Some(t) = &trace {
                    t.after_copy(dest, false);
                }
                return Err(E_ACCESS_VIOLATION);
            }
            verify::copied(dest, &payload[..n]);
            // (where the bytes are: the CPU view's pages are watched and shown, a GPU view's are not)
            crate::hle::d3d12x::title_textures::note_known_write(dest, n);
            if let Some(t) = &trace {
                t.after_copy(dest, true);
            }
        }
        Ok(())
    })();
    if keep_scratch {
        ws.trim_to(parallel::MAX_RETAINED_SCRATCH_BYTES);
    }
    result
}

// ---------------------------------------------------------------------------------------
// queues
// ---------------------------------------------------------------------------------------

/// RAII wrapper holding one COM reference to an `ID3D12Fence` so it is never leaked on
/// queue close, cancellation, or drop.
struct FenceRef(usize);

impl FenceRef {
    unsafe fn signal(&self, value: u64) {
        let vt = *(self.0 as *const *const usize);
        let signal: unsafe extern "system" fn(usize, u64) -> HRESULT = std::mem::transmute(*vt.add(FENCE_SIGNAL));
        signal(self.0, value);
    }
}

impl Drop for FenceRef {
    fn drop(&mut self) {
        unsafe {
            let vt = *(self.0 as *const *const usize);
            let release: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(*vt.add(2));
            release(self.0);
        }
    }
}

enum Entry {
    Request {
        seq: u64,
        req: Request,
        file: Option<Arc<FileInner>>,
        dest_pages: Option<Vec<usize>>,
        /// the destination page list was on the enqueuing thread's stack (`on_callers_stack`)
        dest_on_stack: bool,
        src_pages: Option<Vec<usize>>,
    },
    /// refused at enqueue: reported in queue order by the worker (unless cancelled, as a request)
    Refused {
        seq: u64,
        hr: HRESULT,
        req: Request,
        file: Option<Arc<FileInner>>,
        /// a refused BCPack request under `UCL_DSTORAGE_BCPACK_FILL`: where its solid blocks go
        fill: Option<FillTarget>,
    },
    Status(Arc<StatusInner>, u32),
    /// a fence (one reference held) and the value it gets
    Signal(FenceRef, u64),
    SetEvent(OwnedHandle),
    #[cfg(test)]
    /// Test-only barrier to hold the worker deterministically while testing submitted-batch cancellation.
    Gate(Arc<std::sync::Barrier>),
}

struct Pending {
    entries: Vec<Entry>,
    next_seq: u64,
}

struct CancelRule {
    /// Cancels requests with `seq <= up_to_seq` (enqueued before this `CancelRequestsWithTag` call).
    up_to_seq: u64,
    mask: u64,
    value: u64,
}

struct FirstError {
    hr: HRESULT,
    request: Request,
    file: Vec<u16>,
}

struct PooledState {
    batches: VecDeque<Vec<Entry>>,
    scheduled: bool,
    since_status: HRESULT,
}

/// Map console `DSTORAGE_PRIORITY` (`-1` Low, `0` Normal, `1` High, `2` Realtime)
/// to a distinct scheduling band `0..4` (`3` = highest).
const fn priority_band(priority: i8) -> usize {
    match priority {
        ..=-1 => 0,
        0 => 1,
        1 => 2,
        2.. => 3,
    }
}

const FAIR_SHARE_HIGH_STREAK: u32 = 4;

struct SharedReadyState {
    bands: [VecDeque<Arc<QueueInner>>; 4],
    /// Consecutive dispatches served from HIGH/REALTIME bands (2..=3) while lower bands
    /// (0..=1) had waiting queues. Reaching `FAIR_SHARE_HIGH_STREAK` grants one fair-share
    /// turn to lower bands so LOW/NORMAL queues cannot starve under sustained high-band load.
    high_streak: u32,
    /// Alternates between NORMAL (1) and LOW (0) on fair-share turns so NORMAL cannot
    /// starve LOW either.
    low_prefer: usize,
}

impl SharedReadyState {
    fn new() -> Self {
        Self {
            bands: std::array::from_fn(|_| VecDeque::new()),
            high_streak: 0,
            low_prefer: 1,
        }
    }

    fn push(&mut self, q: Arc<QueueInner>) {
        let band = priority_band(q.priority);
        self.bands[band].push_back(q);
    }

    fn pop_next(&mut self) -> Option<Arc<QueueInner>> {
        let has_high = !self.bands[3].is_empty() || !self.bands[2].is_empty();
        let has_low = !self.bands[1].is_empty() || !self.bands[0].is_empty();
        if has_low && (!has_high || self.high_streak >= FAIR_SHARE_HIGH_STREAK) {
            self.high_streak = 0;
            if has_high {
                let first = self.low_prefer & 1;
                let second = 1 - first;
                if let Some(q) = self.bands[first].pop_front() {
                    self.low_prefer = second;
                    Some(q)
                } else if let Some(q) = self.bands[second].pop_front() {
                    self.low_prefer = first;
                    Some(q)
                } else {
                    None
                }
            } else {
                self.bands[1].pop_front().or_else(|| self.bands[0].pop_front())
            }
        } else if has_high {
            if has_low {
                self.high_streak += 1;
            } else {
                self.high_streak = 0;
            }
            self.bands[3].pop_front().or_else(|| self.bands[2].pop_front())
        } else {
            None
        }
    }
}

/// Shared bounded worker pool used under Wine so titles that open many DirectStorage queues do
/// not spawn one permanent OS thread (and alert kqueue) per queue while still preserving strict
/// per-queue FIFO ordering and starvation-free 4-band priority scheduling (`LOW < NORMAL < HIGH < REALTIME`).
struct SharedQueuePool {
    ready: Mutex<SharedReadyState>,
    wake: Condvar,
}

impl SharedQueuePool {
    fn new(threads: usize) -> Option<Arc<Self>> {
        let pool = Arc::new(Self {
            ready: Mutex::new(SharedReadyState::new()),
            wake: Condvar::new(),
        });
        let mut started = 0usize;
        for i in 0..threads.max(1) {
            let p = Arc::clone(&pool);
            if std::thread::Builder::new().name(format!("ucl-dstorage-{i}")).spawn(move || p.worker_loop()).is_ok() {
                started += 1;
            }
        }
        (started > 0).then_some(pool)
    }

    fn enqueue(&self, q: Arc<QueueInner>) {
        self.ready.lock().unwrap().push(q);
        self.wake.notify_one();
    }

    fn worker_loop(self: Arc<Self>) {
        let mut file_input = Vec::new();
        let mut scratch = parallel::WorkerScratch::default();
        loop {
            let q = {
                let mut g = self.ready.lock().unwrap();
                loop {
                    if let Some(q) = g.pop_next() {
                        break q;
                    }
                    g = self.wake.wait(g).unwrap();
                }
            };
            q.drain_pooled(&self, &mut file_input, &mut scratch);
        }
    }
}

fn shared_queue_pool() -> Option<&'static Arc<SharedQueuePool>> {
    static POOL: OnceLock<Option<Arc<SharedQueuePool>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("UCL_DSTORAGE_QUEUE_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4).clamp(1, 16);
        SharedQueuePool::new(threads)
    })
    .as_ref()
}

fn use_shared_queue_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::util::under_wine() && !std::env::var("UCL_DSTORAGE_PER_QUEUE_THREADS").is_ok_and(|v| v.trim() == "1")
    })
}

struct QueueInner {
    desc: [u8; 0x18],
    source_memory: bool,
    priority: i8,
    capacity: usize,
    pending: Mutex<Pending>,
    cancels: Mutex<Vec<CancelRule>>,
    worker: Mutex<Option<mpsc::Sender<Vec<Entry>>>>,
    pooled: Mutex<PooledState>,
    worker_active: (Mutex<bool>, Condvar),
    closed: AtomicBool,
    error_event: usize,
    errors: Mutex<(u32, Option<FirstError>)>,
    /// `UCL_DSTORAGE_BCPACK_FILL` when the queue was made
    bcpack_fill: AtomicBool,
    #[cfg(test)]
    pool_override: OnceLock<Option<Arc<parallel::DecompressPool>>>,
    #[cfg(test)]
    parallel_bcpack_override: OnceLock<bool>,
    #[cfg(test)]
    test_hook: OnceLock<parallel::TestHook>,
    /// a half-full queue submits by itself (not when made with `AutoSubmitDisabled`)
    auto_submit: bool,
    /// signalled when pending entries leave (`Submit`, a cancel, `Close`): a full queue made with
    /// `AutoSubmitDisabled` holds its next enqueue until then
    room: Condvar,
}

/// Whether `batch` contains any request eligible for parallel decompression offload on `q`.
/// Keeps plain/uncompressed and memory-copy batches off `DECOMPRESS_POOL` and avoids per-batch
/// `Pipeline` channel setup when no worker offload can run.
fn batch_needs_parallel_decompress(q: &QueueInner, batch: &[Entry]) -> bool {
    let want_bcpack = q.parallel_bcpack_enabled();
    #[cfg(test)]
    let want_zlib = !q.source_memory
        && (q.pool_override.get().is_some_and(Option::is_some) || parallel::parallel_zlib_enabled());
    #[cfg(not(test))]
    let want_zlib = !q.source_memory && parallel::parallel_zlib_enabled();
    if !want_bcpack && !want_zlib {
        return false;
    }
    batch.iter().any(|entry| {
        let Entry::Request { req, .. } = entry else {
            return false;
        };
        if req.swizzle() != 0 {
            return false;
        }
        let bc = req.bcpack();
        if bc != 0 {
            return want_bcpack && super::bcpack::can_decode(bc);
        }
        want_zlib && req.zlib() && !req.memory_source()
    })
}

impl QueueInner {
    fn fail(&self, hr: HRESULT, request: Request, file: Option<&FileInner>) {
        FAILED.fetch_add(1, Ordering::Relaxed);
        let mut e = self.errors.lock().unwrap();
        e.0 += 1;
        if e.1.is_none() {
            crate::xlog_warn!("DirectStorage: a request failed ({hr:#x}): {} bytes from {}", request.destination_size, file.map(|f| String::from_utf16_lossy(&f.path)).unwrap_or_default());
            e.1 = Some(FirstError { hr, request, file: file.map(|f| f.path.clone()).unwrap_or_default() });
        }
        unsafe { SetEvent(self.error_event as HANDLE) };
    }

    fn is_cancelled(&self, seq: u64, tag: u64) -> bool {
        let mut rules = self.cancels.lock().unwrap();
        // Worker processes requests in strictly increasing `seq` order, so rules with
        // `up_to_seq < seq` can never match this or any later request.
        rules.retain(|r| r.up_to_seq >= seq);
        rules.iter().any(|r| tag & r.mask == r.value)
    }

    fn parallel_bcpack_enabled(&self) -> bool {
        #[cfg(test)]
        if let Some(&v) = self.parallel_bcpack_override.get() {
            return v;
        }
        parallel::parallel_bcpack_enabled()
    }

    fn submit(self: &Arc<Self>) {
        // Lock `worker` before `pending` so concurrent `Submit()` calls always enqueue
        // batches to the channel in strict `seq` order.
        let mut w = self.worker.lock().unwrap();
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let batch = std::mem::take(&mut self.pending.lock().unwrap().entries);
        self.room.notify_all();
        if batch.is_empty() {
            return;
        }
        let _stall = crate::stall::span(crate::stall::StallKind::DirectStorage);
        #[cfg(test)]
        let has_pool_override = self.pool_override.get().is_some();
        #[cfg(not(test))]
        let has_pool_override = false;
        if w.is_none() && !has_pool_override && use_shared_queue_pool() {
            if let Some(pool) = shared_queue_pool() {
                self.submit_via_pool(batch, pool);
                return;
            }
        }
        if w.is_none() {
            let (tx, rx) = mpsc::channel::<Vec<Entry>>();
            let q = Arc::clone(self);
            *self.worker_active.0.lock().unwrap() = true;
            let started = std::thread::Builder::new().name("ucl-dstorage".into()).spawn(move || q.run(rx));
            if started.is_err() {
                *self.worker_active.0.lock().unwrap() = false;
                self.worker_active.1.notify_all();
                // Release `worker` before dropping `batch` so fence `Release` cannot re-enter under lock.
                drop(w);
                drop(batch);
                return;
            }
            *w = Some(tx);
        }
        let sent = w.as_ref().unwrap().send(batch);
        // Release `worker` before dropping any unsent `batch` returned in `Err`.
        drop(w);
        drop(sent);
    }

    fn submit_via_pool(self: &Arc<Self>, batch: Vec<Entry>, pool: &SharedQueuePool) {
        let schedule = {
            let mut p = self.pooled.lock().unwrap();
            p.batches.push_back(batch);
            if p.scheduled {
                false
            } else {
                p.scheduled = true;
                *self.worker_active.0.lock().unwrap() = true;
                true
            }
        };
        if schedule {
            pool.enqueue(Arc::clone(self));
        }
    }

    fn drain_pooled(self: &Arc<Self>, pool: &SharedQueuePool, file_input: &mut Vec<u8>, scratch: &mut parallel::WorkerScratch) {
        struct PanicGuard<'a>(&'a QueueInner, bool);
        impl Drop for PanicGuard<'_> {
            fn drop(&mut self) {
                if self.1 {
                    let mut p = self.0.pooled.lock().unwrap_or_else(|e| e.into_inner());
                    p.scheduled = false;
                    *self.0.worker_active.0.lock().unwrap_or_else(|e| e.into_inner()) = false;
                    self.0.worker_active.1.notify_all();
                }
            }
        }
        let mut guard = PanicGuard(self, true);
        let (batch, mut since_status) = {
            let mut p = self.pooled.lock().unwrap();
            match p.batches.pop_front() {
                Some(batch) => (batch, p.since_status),
                None => {
                    p.scheduled = false;
                    *self.worker_active.0.lock().unwrap() = false;
                    self.worker_active.1.notify_all();
                    guard.1 = false;
                    return;
                }
            }
        };
        let decomp_pool = batch_needs_parallel_decompress(self, &batch)
            .then(|| parallel::pool_for(self))
            .flatten();
        if let Some(decomp_pool) = decomp_pool {
            parallel::run_batch(self, decomp_pool, batch, &mut since_status, file_input, scratch);
        } else {
            for entry in batch {
                self.run_entry(entry, &mut since_status, Some(file_input), Some(scratch));
            }
        }
        // (the next batch can run on another worker)
        verify::before_told("end of the batch");
        let requeue = {
            let mut p = self.pooled.lock().unwrap();
            p.since_status = since_status;
            if p.batches.is_empty() {
                p.scheduled = false;
                *self.worker_active.0.lock().unwrap() = false;
                self.worker_active.1.notify_all();
                guard.1 = false;
                false
            } else {
                // Yield the worker after one batch while keeping `p.scheduled = true` and
                // `worker_active = true`, preserving strict per-queue FIFO and `queue_close`
                // drain guarantees while preventing a busy queue from monopolizing the pool.
                true
            }
        };
        if requeue {
            pool.enqueue(Arc::clone(self));
            guard.1 = false;
        }
    }

    fn run(&self, rx: mpsc::Receiver<Vec<Entry>>) {
        struct ActiveGuard<'a>(&'a QueueInner);
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                *self.0.worker_active.0.lock().unwrap() = false;
                self.0.worker_active.1.notify_all();
            }
        }
        let _active = ActiveGuard(self);
        if let Some(pool) = parallel::pool_for(self) {
            parallel::run(self, pool, rx);
            return;
        }
        // the first failure of the requests since the last status entry
        let mut since_status = S_OK;
        let mut file_input = Vec::new();
        let mut scratch = parallel::WorkerScratch::default();
        for batch in rx {
            for entry in batch {
                self.run_entry(entry, &mut since_status, Some(&mut file_input), Some(&mut scratch));
            }
        }
    }

    fn update_error(&self, hr: HRESULT, req: Request, file: Option<&FileInner>, since_status: &mut HRESULT) {
        self.fail(hr, req, file);
        if *since_status >= 0 {
            *since_status = hr;
        }
    }

    #[inline]
    fn run_entry(
        &self,
        e: Entry,
        since_status: &mut HRESULT,
        file_input: Option<&mut Vec<u8>>,
        scratch: Option<&mut parallel::WorkerScratch>,
    ) {
        if self.closed.load(Ordering::Acquire) {
            if let Entry::Status(s, i) = e {
                if let Some(slot) = s.slots.get(i as usize) {
                    slot.store(E_QUEUE_CLOSED, Ordering::Release);
                }
            }
            return;
        }
        match e {
            Entry::Request { seq, req, file, dest_pages, dest_on_stack, src_pages } => {
                if self.is_cancelled(seq, req.tag) {
                    // Cancelled requests are skipped without affecting status or error record.
                    return;
                }
                if let Err(hr) = unsafe {
                    execute_with_scratch(&req, file.as_deref(), dest_pages.as_deref(), dest_on_stack, src_pages.as_deref(), file_input, scratch)
                } {
                    self.update_error(hr, req, file.as_deref(), since_status);
                }
            }
            Entry::Refused { seq, hr, req, file, fill } => {
                // a cancelled request is no failure, refused or not
                if self.is_cancelled(seq, req.tag) {
                    return;
                }
                if let Some(t) = &fill {
                    // the destination gets solid blocks; the request still fails
                    unsafe { bcpack_fill(&req, t) };
                }
                self.update_error(hr, req, file.as_deref(), since_status);
            }
            Entry::Status(s, i) => {
                verify::before_told("status");
                idle_state::STATUSES.fetch_add(1, Ordering::Relaxed);
                if let Some(slot) = s.slots.get(i as usize) {
                    slot.store(*since_status, Ordering::Release);
                }
                *since_status = S_OK;
            }
            Entry::Signal(fence, value) => {
                verify::before_told("fence");
                idle_state::SIGNALS.fetch_add(1, Ordering::Relaxed);
                unsafe { fence.signal(value) };
            }
            Entry::SetEvent(event) => {
                verify::before_told("event");
                idle_state::EVENTS.fetch_add(1, Ordering::Relaxed);
                unsafe { SetEvent(event.as_raw_handle()) };
            }
            #[cfg(test)]
            Entry::Gate(b) => {
                b.wait();
            }
        }
    }

    /// A queue made with `AutoSubmitDisabled` that holds `capacity` entries: wait until the title's
    /// `Submit` (from another thread), a cancel or `Close` takes some, as the console's queue
    /// stalls an enqueue at capacity. Others never wait: they submit when half full.
    fn wait_for_room<'a>(&self, mut p: std::sync::MutexGuard<'a, Pending>) -> std::sync::MutexGuard<'a, Pending> {
        while !self.auto_submit && p.entries.len() >= self.capacity && !self.closed.load(Ordering::Acquire) {
            p = self.room.wait(p).unwrap();
        }
        p
    }

    fn enqueue(self: &Arc<Self>, e: Entry) {
        let n = {
            let mut p = self.wait_for_room(self.pending.lock().unwrap());
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            if let Entry::Status(ref s, i) = e {
                if let Some(slot) = s.slots.get(i as usize) {
                    slot.store(E_PENDING, Ordering::Release);
                }
            }
            p.entries.push(e);
            p.entries.len()
        };
        // as on PC: a half-full queue submits by itself
        if self.auto_submit && n >= (self.capacity / 2).max(1) {
            self.submit();
        }
    }

    fn enqueue_request(self: &Arc<Self>, req: Request, file: Option<Arc<FileInner>>, dest_pages: Option<Vec<usize>>, dest_on_stack: bool, src_pages: Option<Vec<usize>>) {
        self.enqueue_numbered(|seq| Entry::Request { seq, req, file, dest_pages, dest_on_stack, src_pages });
    }

    /// A request refused at enqueue, numbered as a request so `CancelRequestsWithTag` covers it.
    fn enqueue_refused(self: &Arc<Self>, hr: HRESULT, req: Request, file: Option<Arc<FileInner>>, fill: Option<FillTarget>) {
        self.enqueue_numbered(|seq| Entry::Refused { seq, hr, req, file, fill });
    }

    fn enqueue_numbered(self: &Arc<Self>, entry: impl FnOnce(u64) -> Entry) {
        let n = {
            let mut p = self.wait_for_room(self.pending.lock().unwrap());
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            let seq = p.next_seq;
            p.next_seq += 1;
            p.entries.push(entry(seq));
            p.entries.len()
        };
        if self.auto_submit && n >= (self.capacity / 2).max(1) {
            self.submit();
        }
    }
}

impl Drop for QueueInner {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.error_event as HANDLE) };
    }
}

fn queue_vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        vtable(
            "IDStorageQueueX",
            &[
                queue_qi as usize,
                queue_add_ref as usize,
                queue_release as usize,
                queue_enqueue_request as usize,
                queue_enqueue_status as usize,
                queue_enqueue_signal as usize,
                queue_submit as usize,
                queue_cancel as usize,
                queue_close as usize,
                queue_get_error_event as usize,
                queue_retrieve_error_record as usize,
                queue_query as usize,
                queue_enqueue_set_event as usize, // IDStorageQueueX1
            ],
            18,
        )
    })
}

unsafe extern "system" fn factory_create_queue(_p: *mut c_void, desc: *const u8, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    create_queue(desc, riid, out, true)
}

/// A queue from the 0x18 bytes of `desc` (`auto_submit`: a half-full queue submits by itself).
unsafe fn create_queue(desc: *const u8, riid: *const GUID, out: *mut *mut c_void, auto_submit: bool) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let raw: [u8; 0x18] = (desc as *const [u8; 0x18]).read_unaligned();
    let source = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let capacity = u16::from_le_bytes(raw[8..10].try_into().unwrap()) as usize;
    let priority = raw[10] as i8;
    if source > 1 {
        return E_QUEUE_TYPE;
    }
    if !(-1..=2).contains(&priority) {
        return E_QUEUE_PRIORITY;
    }
    if source == 1 && priority != 2 {
        return E_MEMORY_QUEUE_PRIORITY;
    }
    if capacity < 2 {
        return E_QUEUE_CAPACITY;
    }
    let ev = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
    if ev.is_null() {
        return E_ABORT;
    }
    let inner = Arc::new(QueueInner {
        desc: raw,
        source_memory: source == 1,
        priority,
        capacity,
        pending: Mutex::new(Pending { entries: Vec::new(), next_seq: 1 }),
        cancels: Mutex::new(Vec::new()),
        worker: Mutex::new(None),
        pooled: Mutex::new(PooledState { batches: VecDeque::new(), scheduled: false, since_status: S_OK }),
        worker_active: (Mutex::new(false), Condvar::new()),
        closed: AtomicBool::new(false),
        error_event: ev as usize,
        errors: Mutex::new((0, None)),
        bcpack_fill: AtomicBool::new(bcpack_fill_from_env()),
        #[cfg(test)]
        pool_override: OnceLock::new(),
        #[cfg(test)]
        parallel_bcpack_override: OnceLock::new(),
        #[cfg(test)]
        test_hook: OnceLock::new(),
        auto_submit,
        room: Condvar::new(),
    });
    idle_state::register(&inner);
    let o = new_object(queue_vtbl(), inner);
    let hr = queue_qi(o, riid, out);
    queue_release(o);
    hr
}

unsafe fn queue<'a>(p: *mut c_void) -> &'a Arc<QueueInner> {
    inner::<QueueInner>(p)
}

unsafe extern "system" fn queue_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if !riid.is_null() && same(&*riid, &IID_QUEUE_X1) {
        return query(p, &IID_QUEUE_X1, riid, out, add_ref::<QueueInner>);
    }
    query(p, &IID_QUEUE, riid, out, add_ref::<QueueInner>)
}

unsafe extern "system" fn queue_add_ref(p: *mut c_void) -> u32 {
    add_ref::<QueueInner>(p)
}

unsafe extern "system" fn queue_release(p: *mut c_void) -> u32 {
    let obj = p as *mut Object<QueueInner>;
    let n = (*obj).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let obj = Box::from_raw(obj);
        // Drop the channel sender so the worker thread exits and drops its
        // Arc<QueueInner> (breaking the worker <-> queue cycle).
        obj.inner.worker.lock().unwrap().take();
        drop(obj);
    }
    n
}

unsafe extern "system" fn queue_enqueue_request(p: *mut c_void, req: *const u8) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire) || req.is_null() {
        return;
    }
    let r = Request::parse(&*(req as *const [u8; REQUEST_BYTES]));
    if let Err(hr) = r.check(q.source_memory) {
        warn_once("EnqueueRequest", format_args!("refused ({hr:#x}): {r:x?}"));
        let mut fill = None;
        if hr == E_DECOMPRESSION && r.bcpack() != 0 {
            log_bcpack_refusal(&r, BCPACK.note(&r));
            if q.bcpack_fill.load(Ordering::Relaxed) {
                fill = if !r.dest_physical_pages() {
                    Some(FillTarget::Virtual)
                } else {
                    snapshot_page_array(r.destination, r.destination_page_offset, r.destination_size).ok().map(FillTarget::Pages)
                };
            }
        }
        return q.enqueue_refused(hr, r, None, fill);
    }
    let file = if r.memory_source() {
        None
    } else {
        // only a file this factory opened
        let f = r.source as *mut c_void;
        let mut vt = 0usize;
        if !read_own(f as usize, &mut vt as *mut usize as *mut u8, 8) || vt != file_vtbl().as_ptr() as usize {
            return q.enqueue_refused(E_FILE_HANDLE, r, None, None);
        }
        Some(Arc::clone(inner::<FileInner>(f)))
    };
    let dest_pages = if r.dest_physical_pages() {
        match snapshot_page_array(r.destination, r.destination_page_offset, r.destination_size) {
            Ok(pages) => Some(pages),
            Err(hr) => {
                return q.enqueue_refused(hr, r, file, None);
            }
        }
    } else {
        None
    };
    let src_pages = if r.memory_source() && r.source_physical_pages() {
        match snapshot_page_array(r.source, r.source_page_offset, r.source_size) {
            Ok(pages) => Some(pages),
            Err(hr) => {
                return q.enqueue_refused(hr, r, file, None);
            }
        }
    } else {
        None
    };
    let dest_on_stack = dest_pages.as_ref().is_some_and(|p| on_callers_stack(r.destination as usize, std::mem::size_of_val(&p[..])));
    q.enqueue_request(r, file, dest_pages, dest_on_stack, src_pages);
}

unsafe extern "system" fn queue_enqueue_status(p: *mut c_void, array: *mut c_void, index: u32) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire)
        || array.is_null()
        || !crate::gpu::shader::readable(array as usize, std::mem::size_of::<usize>())
        || *(array as *const *const usize) != status_vtbl().as_ptr()
    {
        return;
    }
    let s = Arc::clone(inner::<StatusInner>(array));
    q.enqueue(Entry::Status(s, index));
}

unsafe extern "system" fn queue_enqueue_signal(p: *mut c_void, fence: *mut c_void, value: u64) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire) || fence.is_null() || !crate::gpu::shader::readable(fence as usize, std::mem::size_of::<usize>()) {
        return;
    }
    let vt = *(fence as *const *const usize);
    if vt.is_null() || !crate::gpu::shader::readable(vt as usize, (FENCE_SIGNAL + 1) * std::mem::size_of::<usize>()) {
        return;
    }
    let add: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(1));
    add(fence);
    q.enqueue(Entry::Signal(FenceRef(fence as usize), value));
}

unsafe extern "system" fn queue_enqueue_set_event(p: *mut c_void, event: HANDLE) {
    let q = queue(p);
    if q.closed.load(Ordering::Acquire) || event.is_null() {
        return;
    }
    // Retain a separate handle until the marker reaches the worker or is discarded.
    let mut duplicate = std::ptr::null_mut();
    let me = GetCurrentProcess();
    if DuplicateHandle(me, event, me, &mut duplicate, EVENT_MODIFY_STATE, 0, 0) != 0 {
        q.enqueue(Entry::SetEvent(OwnedHandle::from_raw_handle(duplicate)));
    }
}

unsafe extern "system" fn queue_submit(p: *mut c_void) {
    let q = queue(p);
    if !q.closed.load(Ordering::Acquire) {
        q.submit();
    }
}

/// Requests enqueued before this call (both pending and already submitted but not yet
/// executed) whose tag matches (`tag & mask == value`) are skipped without error.
unsafe extern "system" fn queue_cancel(p: *mut c_void, mask: u64, value: u64) {
    let q = queue(p);
    let cutoff = {
        let mut pend = q.pending.lock().unwrap();
        pend.entries.retain(|e| !matches!(e, Entry::Request { req, .. } | Entry::Refused { req, .. } if req.tag & mask == value));
        q.room.notify_all();
        pend.next_seq.saturating_sub(1)
    };
    if cutoff == 0 {
        return;
    }
    let mut rules = q.cancels.lock().unwrap();
    if let Some(existing) = rules.iter_mut().find(|r| r.mask == mask && r.value == value) {
        existing.up_to_seq = existing.up_to_seq.max(cutoff);
    } else {
        rules.push(CancelRule { up_to_seq: cutoff, mask, value });
    }
}

unsafe extern "system" fn queue_close(p: *mut c_void) {
    let q = queue(p);
    // Lock `worker` then `pending` (same order as `submit`) so no racing enqueue or submit
    // can push new pending entries or spawn a new worker after `closed` is set.
    let drained = {
        let mut w = q.worker.lock().unwrap();
        let mut pend = q.pending.lock().unwrap();
        if q.closed.swap(true, Ordering::AcqRel) {
            Vec::new()
        } else {
            w.take();
            std::mem::take(&mut pend.entries)
        }
    };
    // an enqueue held by a full queue goes on (and finds the queue closed)
    q.room.notify_all();
    for e in drained {
        if let Entry::Status(s, i) = e {
            if let Some(slot) = s.slots.get(i as usize) {
                slot.store(E_QUEUE_CLOSED, Ordering::Release);
            }
        }
        // `Entry::Signal` drops `FenceRef` (calling Release); `Entry::Request` drops `FileInner`.
    }
    parallel::wake_waiters(q);
    // Wait outside queue locks so no in-flight worker request can still touch caller buffers
    // after `Close()` returns (including for concurrent `Close()` callers).
    let (lock, cvar) = &q.worker_active;
    let mut active = lock.lock().unwrap();
    let _stall = if *active { crate::stall::span(crate::stall::StallKind::DirectStorage) } else { None };
    while *active {
        active = cvar.wait(active).unwrap();
    }
}

/// Returns a duplicated event handle owned by the caller (who closes it with `CloseHandle`).
unsafe extern "system" fn queue_get_error_event(p: *mut c_void) -> HANDLE {
    let mut h: HANDLE = std::ptr::null_mut();
    let me = GetCurrentProcess();
    if DuplicateHandle(me, queue(p).error_event as HANDLE, me, &mut h, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
        return std::ptr::null_mut();
    }
    h
}

/// DSTORAGE_ERROR_RECORD (0x290): failure count u32 @0, then the first failure: HRESULT @8,
/// command type @0xC (none: 0xFFFFFFFF), the request's options @0x10, destination @0x18 and
/// size @0x20, its file name @0x24 (0x104 UTF-16) and file offset @0x230 or memory source @0x238,
/// source size @0x240, cancellation tag @0x248 (name @0x250 not kept)
unsafe extern "system" fn queue_retrieve_error_record(p: *mut c_void, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let q = queue(p);
    let mut rec = [0u8; ERROR_RECORD_BYTES];
    {
        let mut e = q.errors.lock().unwrap();
        match &e.1 {
            Some(f) => {
                rec[0..4].copy_from_slice(&e.0.to_le_bytes());
                rec[8..12].copy_from_slice(&f.hr.to_le_bytes());
                rec[0xC..0x10].copy_from_slice(&COMMAND_REQUEST.to_le_bytes());
                rec[0x10..0x18].copy_from_slice(&f.request.options.to_le_bytes());
                rec[0x18..0x20].copy_from_slice(&f.request.destination.to_le_bytes());
                rec[0x20..0x24].copy_from_slice(&f.request.destination_size.to_le_bytes());
                if f.request.memory_source() {
                    rec[0x238..0x240].copy_from_slice(&f.request.source.to_le_bytes());
                } else {
                    for (i, c) in f.file.iter().take(0x103).enumerate() {
                        rec[0x24 + 2 * i..0x26 + 2 * i].copy_from_slice(&c.to_le_bytes());
                    }
                    rec[0x230..0x238].copy_from_slice(&f.request.offset.to_le_bytes());
                }
                rec[0x240..0x244].copy_from_slice(&f.request.source_size.to_le_bytes());
                rec[0x248..0x250].copy_from_slice(&f.request.tag.to_le_bytes());
            }
            None => rec[0xC..0x10].copy_from_slice(&NO_COMMAND.to_le_bytes()),
        }
        e.0 = 0;
        e.1 = None;
        ResetEvent(q.error_event as HANDLE);
    }
    std::ptr::copy_nonoverlapping(rec.as_ptr(), out, ERROR_RECORD_BYTES);
}

/// DSTORAGE_QUEUE_INFO (0x1C): the queue's desc, empty slots, requests until it submits by itself
unsafe extern "system" fn queue_query(p: *mut c_void, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let q = queue(p);
    let pending = q.pending.lock().unwrap().entries.len();
    let empty = q.capacity.saturating_sub(pending) as u16;
    let until = (q.capacity / 2).max(1).saturating_sub(pending).max(1) as u16;
    let mut info = [0u8; 0x1C];
    info[..0x18].copy_from_slice(&q.desc);
    info[0x18..0x1A].copy_from_slice(&empty.to_le_bytes());
    info[0x1A..0x1C].copy_from_slice(&until.to_le_bytes());
    std::ptr::copy_nonoverlapping(info.as_ptr(), out, info.len());
}

#[cfg(test)]
mod tests;
