//! Process-wide table of modules UCL knows about:
//! * images mapped by the UCL loader (game exe + game-shipped DLLs),
//! * pseudo handles for HLE modules (`kernelx.dll` & co. have no real image).
//!
//! Address → module lookups used from exception dispatch (`RtlPcToFileHeader` hook) go
//! through a lock-free fixed array so they can never deadlock.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::pe::OwnedExports;

pub struct MappedModule {
    /// Lower-case file name, e.g. "game.exe".
    pub name: String,
    pub path: PathBuf,
    pub base: usize,
    pub size: usize,
    pub entry_rva: u32,
    pub is_dll: bool,
    pub exports: OwnedExports,
    pub tls_callbacks: Mutex<Vec<usize>>,
    /// DisableThreadLibraryCalls was called.
    pub no_thread_calls: AtomicBool,
    /// DllMain(PROCESS_ATTACH) has completed.
    pub initialized: AtomicBool,
    pub stack_reserve: u64,
}

impl MappedModule {
    pub fn contains(&self, addr: usize) -> bool {
        addr.checked_sub(self.base).is_some_and(|off| off < self.size)
    }
}

static MAPPED: RwLock<Vec<Arc<MappedModule>>> = RwLock::new(Vec::new());
static MAIN: RwLock<Option<Arc<MappedModule>>> = RwLock::new(None);

const MAX_RANGES: usize = 512;

#[repr(C)]
struct RangeEntry {
    base: AtomicUsize,
    size: AtomicUsize,
}

struct RangeTable {
    count: AtomicUsize,
    min_addr: AtomicUsize,
    max_inclusive: AtomicUsize,
    /// Cached slot index of the primary image (first registered or `set_main`), checked in O(1)
    /// without scanning `entries`. `usize::MAX` when empty.
    primary_idx: AtomicUsize,
    /// Cached slot index of the most-recently-matched or most-recently-registered secondary image,
    /// checked in O(1) before falling back to a scan. `usize::MAX` when unset.
    recent_idx: AtomicUsize,
    overflow_warned: AtomicBool,
    entries: [RangeEntry; MAX_RANGES],
}

impl RangeTable {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            min_addr: AtomicUsize::new(usize::MAX),
            max_inclusive: AtomicUsize::new(0),
            primary_idx: AtomicUsize::new(usize::MAX),
            recent_idx: AtomicUsize::new(usize::MAX),
            overflow_warned: AtomicBool::new(false),
            entries: [const { RangeEntry { base: AtomicUsize::new(0), size: AtomicUsize::new(0) } }; MAX_RANGES],
        }
    }

    #[inline]
    fn check_slot(&self, idx: usize, addr: usize) -> Option<usize> {
        if idx < MAX_RANGES {
            let entry = &self.entries[idx];
            let b = entry.base.load(Ordering::Acquire);
            if b != 0 && addr >= b {
                let s = entry.size.load(Ordering::Relaxed);
                if addr - b < s {
                    return Some(b);
                }
            }
        }
        None
    }

    fn insert(&self, base: usize, size: usize) -> bool {
        if base == 0 || size == 0 {
            return false;
        }
        let n = self.count.load(Ordering::Relaxed);
        if n >= MAX_RANGES {
            return !self.overflow_warned.swap(true, Ordering::Relaxed);
        }
        self.entries[n].size.store(size, Ordering::Relaxed);
        // Release pairs with Acquire in `check_slot`/`lookup` so `size` is visible whenever `base != 0`.
        self.entries[n].base.store(base, Ordering::Release);
        self.min_addr.fetch_min(base, Ordering::Relaxed);
        self.max_inclusive.fetch_max(base.saturating_add(size - 1), Ordering::Relaxed);
        self.count.store(n + 1, Ordering::Release);
        let _ = self.primary_idx.compare_exchange(usize::MAX, n, Ordering::Release, Ordering::Relaxed);
        self.recent_idx.store(n, Ordering::Release);
        false
    }

    fn set_primary(&self, base: usize) {
        if base == 0 {
            return;
        }
        let n = self.count.load(Ordering::Acquire);
        for (i, entry) in self.entries[..n].iter().enumerate() {
            if entry.base.load(Ordering::Acquire) == base {
                self.primary_idx.store(i, Ordering::Release);
                return;
            }
        }
    }

    fn remove(&self, base: usize) {
        if base == 0 {
            return;
        }
        let n = self.count.load(Ordering::Relaxed);
        for entry in &self.entries[..n] {
            if entry.base.load(Ordering::Relaxed) == base {
                entry.base.store(0, Ordering::Release);
            }
        }
        let recent = self.recent_idx.load(Ordering::Relaxed);
        if recent < n && self.entries[recent].base.load(Ordering::Relaxed) == 0 {
            self.recent_idx.store(usize::MAX, Ordering::Release);
        }
        let primary = self.primary_idx.load(Ordering::Relaxed);
        if primary < n && self.entries[primary].base.load(Ordering::Relaxed) == 0 {
            let replacement = self.entries[..n]
                .iter()
                .position(|e| e.base.load(Ordering::Relaxed) != 0)
                .unwrap_or(usize::MAX);
            self.primary_idx.store(replacement, Ordering::Release);
        }
    }

    #[inline]
    fn lookup(&self, addr: usize) -> Option<usize> {
        let primary = self.primary_idx.load(Ordering::Acquire);
        if let Some(b) = self.check_slot(primary, addr) {
            return Some(b);
        }
        let n = self.count.load(Ordering::Acquire);
        if n == 0 {
            return None;
        }
        let lo = self.min_addr.load(Ordering::Relaxed);
        let hi = self.max_inclusive.load(Ordering::Relaxed);
        if addr < lo || addr > hi {
            return None;
        }
        let recent = self.recent_idx.load(Ordering::Acquire);
        if recent != primary {
            if let Some(b) = self.check_slot(recent, addr) {
                return Some(b);
            }
        }
        for (i, entry) in self.entries[..n].iter().enumerate() {
            if i == primary || i == recent {
                continue;
            }
            let b = entry.base.load(Ordering::Acquire);
            if b != 0 && addr >= b {
                let s = entry.size.load(Ordering::Relaxed);
                if addr - b < s {
                    self.recent_idx.store(i, Ordering::Release);
                    return Some(b);
                }
            }
        }
        None
    }
}

static RANGES: RangeTable = RangeTable::new();

fn register_mapped_with(m: Arc<MappedModule>, after_range: impl FnOnce()) {
    let warn_overflow = {
        let mut g = MAPPED.write().unwrap();
        let warn = RANGES.insert(m.base, m.size);
        after_range();
        g.push(m);
        warn
    };
    if warn_overflow {
        crate::xlog_warn!("modules: lock-free range table full ({MAX_RANGES} entries); subsequent modules are not tracked in RANGES");
    }
}

pub fn register_mapped(m: Arc<MappedModule>) {
    register_mapped_with(m, || {});
}

/// The image at `base` failed to load: it is no longer found (by name, base, address), so a
/// later load maps it again – as Windows' loader unloads a DLL that failed.
pub fn unregister_mapped(base: usize) {
    let mut g = MAPPED.write().unwrap();
    g.retain(|m| m.base != base);
    RANGES.remove(base);
}

/// Lock-free: base of the mapped image containing `addr`.
pub fn image_base_for_addr(addr: usize) -> Option<usize> {
    RANGES.lookup(addr)
}

pub fn mapped_modules() -> Vec<Arc<MappedModule>> {
    MAPPED.read().map(|v| v.clone()).unwrap_or_default()
}

pub fn find_mapped_by_name(name: &str) -> Option<Arc<MappedModule>> {
    let key = crate::util::dll_key(name);
    MAPPED.read().ok()?.iter().find(|m| m.name == key).cloned()
}

pub fn find_mapped_by_base(base: usize) -> Option<Arc<MappedModule>> {
    MAPPED.read().ok()?.iter().find(|m| m.base == base).cloned()
}

pub fn find_mapped_by_addr(addr: usize) -> Option<Arc<MappedModule>> {
    MAPPED.read().ok()?.iter().find(|m| m.contains(addr)).cloned()
}

pub fn set_main(m: Arc<MappedModule>) {
    let base = m.base;
    *MAIN.write().unwrap() = Some(m);
    if let Ok(_g) = MAPPED.read() {
        RANGES.set_primary(base);
    }
}

pub fn main_module() -> Option<Arc<MappedModule>> {
    MAIN.read().ok()?.clone()
}

// ---------------------------------------------------------------------------------------
// HLE pseudo handles
// ---------------------------------------------------------------------------------------

static HLE_HANDLES: Mutex<Option<HashMap<String, usize>>> = Mutex::new(None);

/// Stable fake HMODULE for an HLE module: a committed page starting with "MZ".
pub fn hle_handle(module_name: &str) -> usize {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
    let key = crate::util::dll_key(module_name);
    let mut g = HLE_HANDLES.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(&h) = map.get(&key) {
        return h;
    }
    let p = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as *mut u8;
    unsafe {
        *p = b'M';
        *p.add(1) = b'Z';
    }
    map.insert(key, p as usize);
    p as usize
}

pub fn find_hle_handle(module_name: &str) -> Option<usize> {
    let key = crate::util::dll_key(module_name);
    let g = HLE_HANDLES.lock().ok()?;
    g.as_ref()?.get(&key).copied()
}

pub fn hle_name_by_handle(h: usize) -> Option<String> {
    let g = HLE_HANDLES.lock().ok()?;
    g.as_ref()?.iter().find(|(_, &v)| v == h).map(|(k, _)| k.clone())
}

/// `name+offset` for an address inside its module, else the bare address.
///
/// The addresses `describe_address` gets include raw stack words, which can be anything. Wine
/// may report a module for one with a handle above the address: the subtraction must not panic
/// there, or a crash report turns into a panic in the crash handler.
fn module_offset(name: &str, base: usize, addr: usize) -> String {
    match addr.checked_sub(base) {
        Some(offset) => format!("{name}+{offset:#x}"),
        None => format!("{addr:#x}"),
    }
}

/// "game.exe+0x1234", "KERNELBASE.dll+0x5678" or "0x...".
pub fn describe_address(addr: usize) -> String {
    if let Some(b) = image_base_for_addr(addr) {
        if let Ok(g) = MAPPED.try_read() {
            if let Some(m) = g.iter().find(|m| m.base == b) {
                return format!("{}+{:#x}", m.name, addr - b);
            }
        }
        return format!("{b:#x}+{:#x}", addr - b);
    }
    unsafe {
        use windows_sys::Win32::System::LibraryLoader::{
            GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        };
        let mut h = std::ptr::null_mut();
        if GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr as *const u16,
            &mut h,
        ) != 0
        {
            let mut buf = [0u16; 260];
            let n = GetModuleFileNameW(h, buf.as_mut_ptr(), 260) as usize;
            let full = String::from_utf16_lossy(&buf[..n]);
            let name = full.rsplit('\\').next().unwrap_or(&full).to_string();
            return module_offset(&name, h as usize, addr);
        }
    }
    format!("{addr:#x}")
}

#[cfg(test)]
mod tests;
