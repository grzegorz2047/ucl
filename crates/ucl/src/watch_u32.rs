//! Opt-in, read-only periodic `u32`/`u64` field watcher (`UCL_WATCH_U32`).
//!
//! Syntax:
//! `UCL_WATCH_U32=<name>@<ptr_off>:<field>,<field>,...;...`
//! where each `<field>` is `<off>` (4-byte little-endian `u32`) or `<off>q` (8-byte little-endian
//! `u64`, printed as hex).
//!
//! Each entry dereferences the pointer stored at `main_module.base + ptr_off`, then snapshots the
//! contiguous span covering all fields in a single `VirtualQuery` + `ReadProcessMemory` call so
//! related fields (such as a 64-bit lock-free head) are read together; if a watch spans an
//! unreadable page boundary or exceeds `MAX_SPAN_BYTES`, it falls back to guarded per-field reads
//! so readable fields still report while bad fields print `<unreadable>`.
//!
//! All reads are strictly read-only, skip uncommitted / `PAGE_NOACCESS` / `PAGE_GUARD` pages
//! without disturbing guard bits, and never fault or alter title behavior. Disabled by default
//! when `UCL_WATCH_U32` is unset or empty.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{
    VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOPY,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const READABLE_PROTECT: u32 = PAGE_READONLY
    | PAGE_READWRITE
    | PAGE_WRITECOPY
    | PAGE_EXECUTE_READ
    | PAGE_EXECUTE_READWRITE
    | PAGE_EXECUTE_WRITECOPY;

/// Maximum contiguous byte span read in a single `ReadProcessMemory` snapshot for one watch.
const MAX_SPAN_BYTES: usize = 64 * 1024;

#[cfg(test)]
thread_local! {
    /// Per-thread counter of `read_bytes_safe` invocations for verifying single-span reads.
    static TEST_READ_BYTES_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Width of a watched field (`u32` by default, or `u64` with a trailing `q`/`Q` suffix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FieldWidth {
    U32,
    U64,
}

impl FieldWidth {
    const fn bytes(self) -> usize {
        match self {
            FieldWidth::U32 => 4,
            FieldWidth::U64 => 8,
        }
    }
}

/// One field offset and width within a watched target object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WatchField {
    pub(crate) off: usize,
    pub(crate) width: FieldWidth,
}

/// One parsed `<name>@<ptr_off>:<field>,<field>,...` watch specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WatchSpec {
    pub(crate) name: String,
    pub(crate) ptr_off: usize,
    pub(crate) fields: Vec<WatchField>,
}

/// Parse an unsigned byte offset in hex (`0x...`/`0X...`) or decimal, with an optional leading `+`.
pub(crate) fn parse_offset(raw: &str) -> Option<usize> {
    let s = raw.trim();
    let s = s.strip_prefix('+').unwrap_or(s);
    if s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        usize::from_str_radix(hex, 16).ok()
    } else if s.bytes().all(|b| b.is_ascii_digit()) {
        s.parse::<usize>().ok()
    } else {
        None
    }
}

/// Parse one field token: `<off>` (`u32`) or `<off>q`/`<off>Q` (`u64`).
pub(crate) fn parse_field(raw: &str) -> Option<WatchField> {
    let s = raw.trim();
    if let Some(rest) = s.strip_suffix('q').or_else(|| s.strip_suffix('Q')) {
        Some(WatchField { off: parse_offset(rest)?, width: FieldWidth::U64 })
    } else {
        Some(WatchField { off: parse_offset(s)?, width: FieldWidth::U32 })
    }
}

/// Parse `UCL_WATCH_U32` value into `(valid_specs, invalid_segments)`.
pub(crate) fn parse_specs(raw: &str) -> (Vec<WatchSpec>, Vec<String>) {
    let mut valid = Vec::new();
    let mut invalid = Vec::new();
    for segment in raw.split(';') {
        let seg = segment.trim();
        if seg.is_empty() {
            continue;
        }
        let Some((name_raw, rest)) = seg.split_once('@') else {
            invalid.push(seg.to_string());
            continue;
        };
        let name = name_raw.trim();
        if name.is_empty() {
            invalid.push(seg.to_string());
            continue;
        }
        let Some((ptr_raw, fields_raw)) = rest.split_once(':') else {
            invalid.push(seg.to_string());
            continue;
        };
        let Some(ptr_off) = parse_offset(ptr_raw) else {
            invalid.push(seg.to_string());
            continue;
        };
        let mut fields = Vec::new();
        let mut ok = true;
        for f in fields_raw.split(',') {
            match parse_field(f) {
                Some(field) => fields.push(field),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok || fields.is_empty() {
            invalid.push(seg.to_string());
            continue;
        }
        valid.push(WatchSpec { name: name.to_string(), ptr_off, fields });
    }
    (valid, invalid)
}

fn configured_specs() -> &'static [WatchSpec] {
    static SPECS: OnceLock<Vec<WatchSpec>> = OnceLock::new();
    SPECS.get_or_init(|| {
        let Ok(raw) = std::env::var("UCL_WATCH_U32") else {
            return Vec::new();
        };
        if raw.trim().is_empty() {
            return Vec::new();
        }
        let (valid, invalid) = parse_specs(&raw);
        for bad in &invalid {
            crate::xlog_warn!(
                "watch_u32: ignoring malformed UCL_WATCH_U32 entry {bad:?} (expected <name>@<ptr_off>:<off>[q],...)"
            );
        }
        if !valid.is_empty() {
            crate::xlog_info!(
                "watch_u32: UCL_WATCH_U32 active ({} watch(es), read-only 2 s sampler)",
                valid.len()
            );
        }
        valid
    })
}

/// Whether `UCL_WATCH_U32` configured at least one valid watch.
pub fn enabled() -> bool {
    !configured_specs().is_empty()
}

/// Verify every page covering `[addr, addr + len)` is committed, readable, and not `PAGE_GUARD`
/// or `PAGE_NOACCESS`, so reading cannot clear a title guard page.
fn is_range_readable(addr: usize, len: usize) -> bool {
    if addr == 0 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(
                cur as *const c_void,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 || mbi.RegionSize == 0 || mbi.State != MEM_COMMIT {
            return false;
        }
        if (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0 || (mbi.Protect & READABLE_PROTECT) == 0
        {
            return false;
        }
        let Some(region_end) = (mbi.BaseAddress as usize).checked_add(mbi.RegionSize) else {
            return false;
        };
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

/// Safely read `buf.len()` bytes from `addr` in the current process without writing or faulting.
fn read_bytes_safe(addr: usize, buf: &mut [u8]) -> bool {
    #[cfg(test)]
    TEST_READ_BYTES_CALLS.with(|c| c.set(c.get().saturating_add(1)));

    if !is_range_readable(addr, buf.len()) {
        return false;
    }
    let mut read = 0usize;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const c_void,
            buf.as_mut_ptr().cast(),
            buf.len(),
            &mut read,
        )
    };
    ok != 0 && read == buf.len()
}

fn read_usize_safe(addr: usize) -> Option<usize> {
    let mut buf = [0u8; std::mem::size_of::<usize>()];
    read_bytes_safe(addr, &mut buf).then(|| usize::from_ne_bytes(buf))
}

fn read_u32_safe(addr: usize) -> Option<u32> {
    let mut buf = [0u8; 4];
    read_bytes_safe(addr, &mut buf).then(|| u32::from_le_bytes(buf))
}

fn read_u64_safe(addr: usize) -> Option<u64> {
    let mut word = 0u64;
    let buf = unsafe { std::slice::from_raw_parts_mut(&mut word as *mut u64 as *mut u8, 8) };
    read_bytes_safe(addr, buf).then(|| u64::from_le(word))
}

fn format_field_bytes(line: &mut String, sep: &str, field: WatchField, bytes: &[u8]) {
    match field.width {
        FieldWidth::U32 => {
            let v = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            line.push_str(&format!("{sep}+{:#x}={v} ({v:#x})", field.off));
        }
        FieldWidth::U64 => {
            let v = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            line.push_str(&format!("{sep}+{:#x}={v:#x}", field.off));
        }
    }
}

/// Try reading the full contiguous span `[min_off, max_end)` in one `VirtualQuery` +
/// `ReadProcessMemory` call into an 8-byte aligned buffer so all fields of one watch come from a
/// single snapshot (and 8-byte aligned `u64` fields stay aligned on both sides).
fn read_span_snapshot(ptr: usize, fields: &[WatchField]) -> Option<(usize, Vec<u64>)> {
    let min_off = fields.iter().map(|f| f.off).min()?;
    let mut max_end = 0usize;
    for f in fields {
        let end = f.off.checked_add(f.width.bytes())?;
        max_end = max_end.max(end);
    }
    // Round the start down to 8 bytes within the same 4 KiB page when `ptr` is 8-byte aligned so
    // aligned 64-bit fields copy with 8-byte alignment on both source and destination.
    let aligned_min_off = if (ptr & 7) == 0 { min_off & !7 } else { min_off };
    let span_len = max_end.checked_sub(aligned_min_off)?;
    if span_len == 0 || span_len > MAX_SPAN_BYTES {
        return None;
    }
    let span_addr = ptr.checked_add(aligned_min_off)?;
    let mut words = vec![0u64; span_len.div_ceil(8)];
    let dst = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, span_len) };
    read_bytes_safe(span_addr, dst).then_some((aligned_min_off, words))
}

/// Sample one watch against a `(module_base, module_size)` image range and format its log line.
pub(crate) fn sample_watch_in(watch: &WatchSpec, module_base: usize, module_size: usize) -> String {
    let ptr_end = watch.ptr_off.checked_add(std::mem::size_of::<usize>());
    let ptr_addr = module_base.checked_add(watch.ptr_off);
    let Some(ptr_addr) = ptr_addr.filter(|_| module_base != 0 && ptr_end.is_some_and(|e| e <= module_size))
    else {
        return format!("watch_u32 {} (@+{:#x}): out of module bounds", watch.name, watch.ptr_off);
    };
    let Some(ptr) = read_usize_safe(ptr_addr) else {
        return format!("watch_u32 {} (@+{:#x}): ptr unreadable", watch.name, watch.ptr_off);
    };
    if ptr == 0 {
        return format!("watch_u32 {} (@+{:#x}): ptr=null", watch.name, watch.ptr_off);
    }
    let mut line = format!("watch_u32 {} (@+{:#x} -> {ptr:#x}):", watch.name, watch.ptr_off);
    if let Some((span_off, words)) = read_span_snapshot(ptr, &watch.fields) {
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8)
        };
        for (idx, &field) in watch.fields.iter().enumerate() {
            let sep = if idx == 0 { " " } else { ", " };
            let rel = field.off - span_off;
            format_field_bytes(&mut line, sep, field, &bytes[rel..rel + field.width.bytes()]);
        }
        return line;
    }
    // Fallback when the full span crosses an unreadable page edge or exceeds `MAX_SPAN_BYTES`:
    // read each field individually so readable fields still print alongside `<unreadable>`.
    for (idx, &field) in watch.fields.iter().enumerate() {
        let sep = if idx == 0 { " " } else { ", " };
        let addr = ptr.checked_add(field.off);
        match field.width {
            FieldWidth::U32 => match addr.and_then(read_u32_safe) {
                Some(v) => line.push_str(&format!("{sep}+{:#x}={v} ({v:#x})", field.off)),
                None => line.push_str(&format!("{sep}+{:#x}=<unreadable>", field.off)),
            },
            FieldWidth::U64 => match addr.and_then(read_u64_safe) {
                Some(v) => line.push_str(&format!("{sep}+{:#x}={v:#x}", field.off)),
                None => line.push_str(&format!("{sep}+{:#x}=<unreadable>", field.off)),
            },
        }
    }
    line
}

/// Sample all watches against a `(module_base, module_size)` image range, returning one line each.
pub(crate) fn sample_watches_in(
    watches: &[WatchSpec],
    module_base: usize,
    module_size: usize,
) -> Vec<String> {
    watches.iter().map(|w| sample_watch_in(w, module_base, module_size)).collect()
}

/// Sample all configured `UCL_WATCH_U32` entries against the mapped main module.
/// Returns empty if disabled or before the main module is registered.
pub fn sample_lines() -> Vec<String> {
    let specs = configured_specs();
    if specs.is_empty() {
        return Vec::new();
    }
    let Some(main) = crate::modules::main_module() else {
        return Vec::new();
    };
    sample_watches_in(specs, main.base, main.size)
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE};

    struct VirtualAllocGuard(*mut c_void);

    impl Drop for VirtualAllocGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = VirtualFree(self.0, 0, MEM_RELEASE);
                }
            }
        }
    }

    fn field_u32(off: usize) -> WatchField {
        WatchField { off, width: FieldWidth::U32 }
    }

    fn field_u64(off: usize) -> WatchField {
        WatchField { off, width: FieldWidth::U64 }
    }

    #[test]
    fn parse_watch_u32_specs_handles_hex_dec_plus_q_and_malformed_entries() {
        let (valid, invalid) = parse_specs(
            " alpha@0x100:0x10,+0xC,32q,0X24Q ; ; beta@+0x200:0x0 ; bad_no_at ; @0x10:0x0 ; bad_ptr@xyz:0x4 ; bad_field@0x10:0x4,nope ; empty_fields@0x10: ; trailing_comma@0x10:0x4, ; dbl_plus@++0x10:0x0 ; hex_plus@0x+10:0x0 ; neg@-4:0x0 ; bare_q@0x10:q ; hex_q@0x10:0xq ; dbl_q@0x10:0x20qq ;",
        );
        assert_eq!(
            valid,
            vec![
                WatchSpec {
                    name: "alpha".into(),
                    ptr_off: 0x100,
                    fields: vec![field_u32(0x10), field_u32(0xC), field_u64(32), field_u64(0x24)],
                },
                WatchSpec { name: "beta".into(), ptr_off: 0x200, fields: vec![field_u32(0x0)] },
            ]
        );
        assert_eq!(invalid.len(), 12);
        assert!(parse_specs("").0.is_empty());
        assert!(parse_specs("   ; ; ").0.is_empty());
        if std::env::var_os("UCL_WATCH_U32").is_none() {
            assert!(!enabled());
            assert!(sample_lines().is_empty());
        }
    }

    #[test]
    fn sample_watches_reads_fake_module_buffer_in_single_span_including_u64_fields() {
        let mut fake_module = vec![0u8; 0x400];
        let mut obj_a = vec![0u64; 8];
        let obj_a_bytes = unsafe { std::slice::from_raw_parts_mut(obj_a.as_mut_ptr() as *mut u8, 0x40) };
        let mut obj_b = vec![0u64; 8];
        let obj_b_bytes = unsafe { std::slice::from_raw_parts_mut(obj_b.as_mut_ptr() as *mut u8, 0x40) };

        obj_a_bytes[0x0c..0x10].copy_from_slice(&4_096u32.to_le_bytes());
        obj_a_bytes[0x10..0x14].copy_from_slice(&3_210u32.to_le_bytes());
        obj_a_bytes[0x20..0x28].copy_from_slice(&0x0000_5566_1122_3344u64.to_le_bytes());

        obj_b_bytes[0x0c..0x10].copy_from_slice(&1024u32.to_le_bytes());
        obj_b_bytes[0x10..0x14].copy_from_slice(&42u32.to_le_bytes());

        let ptr_a = obj_a.as_ptr() as usize;
        let ptr_b = obj_b.as_ptr() as usize;
        fake_module[0x40..0x40 + std::mem::size_of::<usize>()].copy_from_slice(&ptr_a.to_ne_bytes());
        fake_module[0x108..0x108 + std::mem::size_of::<usize>()].copy_from_slice(&ptr_b.to_ne_bytes());

        let (specs, invalid) = parse_specs("slot_a@0x40:0x10,0xC,0x20q,0x20,0x24;slot_b@0x108:0x10,0xC");
        assert!(invalid.is_empty());

        TEST_READ_BYTES_CALLS.with(|c| c.set(0));
        let lines = sample_watches_in(&specs, fake_module.as_ptr() as usize, fake_module.len());
        let read_calls = TEST_READ_BYTES_CALLS.with(|c| c.get());
        // Exactly 2 reads per watch (1 module pointer deref + 1 contiguous span snapshot),
        // NOT 1 + number_of_fields.
        assert_eq!(read_calls, 4, "each watch must read its full field span in one ReadProcessMemory call");

        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            format!(
                "watch_u32 slot_a (@+0x40 -> {ptr_a:#x}): +0x10=3210 (0xc8a), +0xc=4096 (0x1000), +0x20=0x556611223344, +0x20=287454020 (0x11223344), +0x24=21862 (0x5566)"
            )
        );
        assert_eq!(
            lines[1],
            format!("watch_u32 slot_b (@+0x108 -> {ptr_b:#x}): +0x10=42 (0x2a), +0xc=1024 (0x400)")
        );
    }

    #[test]
    fn sample_watches_guards_null_oob_unmapped_noaccess_guard_and_straddling_pages() {
        let mut fake_module = vec![0u8; 0x200];

        // 1. Null pointer at +0x10.
        fake_module[0x10..0x18].copy_from_slice(&0usize.to_ne_bytes());

        // 2. Unmapped low address pointer at +0x20.
        fake_module[0x20..0x28].copy_from_slice(&0x1000usize.to_ne_bytes());

        // 3. Dedicated PAGE_NOACCESS page at +0x30.
        let noaccess_raw =
            unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!noaccess_raw.is_null());
        let _noaccess_guard = VirtualAllocGuard(noaccess_raw);
        let noaccess_ptr = noaccess_raw as usize;
        fake_module[0x30..0x38].copy_from_slice(&noaccess_ptr.to_ne_bytes());

        // 4. Dedicated PAGE_READWRITE | PAGE_GUARD page at +0x40; watcher must NOT trip PAGE_GUARD.
        let guard_raw = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE | PAGE_GUARD,
            )
        };
        assert!(!guard_raw.is_null());
        let _guard_page = VirtualAllocGuard(guard_raw);
        let guard_ptr = guard_raw as usize;
        fake_module[0x40..0x48].copy_from_slice(&guard_ptr.to_ne_bytes());

        // 5. Two-page reservation: page 0 committed RW, page 1 reserved/uncommitted.
        let split_raw =
            unsafe { VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!split_raw.is_null());
        let _split_guard = VirtualAllocGuard(split_raw);
        let committed = unsafe { VirtualAlloc(split_raw, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed, split_raw);
        unsafe {
            std::ptr::write_unaligned((split_raw as *mut u8).add(0xffc) as *mut u32, 0x1234_5678);
        }
        let split_ptr = split_raw as usize;
        fake_module[0x50..0x58].copy_from_slice(&split_ptr.to_ne_bytes());

        let (specs, invalid) = parse_specs(
            "null_p@0x10:0x0;oob_p@0x1fc:0x0;unmap_p@0x20:0x0,0x4;noacc_p@0x30:0x0;guard_p@0x40:0x0;split_p@0x50:0xffc,0xffe,0x1000q",
        );
        assert!(invalid.is_empty());

        let lines = sample_watches_in(&specs, fake_module.as_ptr() as usize, fake_module.len());
        assert_eq!(lines[0], "watch_u32 null_p (@+0x10): ptr=null");
        assert_eq!(lines[1], "watch_u32 oob_p (@+0x1fc): out of module bounds");
        assert_eq!(
            lines[2],
            "watch_u32 unmap_p (@+0x20 -> 0x1000): +0x0=<unreadable>, +0x4=<unreadable>"
        );
        assert_eq!(
            lines[3],
            format!("watch_u32 noacc_p (@+0x30 -> {noaccess_ptr:#x}): +0x0=<unreadable>")
        );
        assert_eq!(
            lines[4],
            format!("watch_u32 guard_p (@+0x40 -> {guard_ptr:#x}): +0x0=<unreadable>")
        );
        assert_eq!(
            lines[5],
            format!(
                "watch_u32 split_p (@+0x50 -> {split_ptr:#x}): +0xffc=305419896 (0x12345678), +0xffe=<unreadable>, +0x1000=<unreadable>"
            )
        );

        // Verify `is_range_readable` itself rejects PAGE_GUARD and straddling uncommitted pages
        // before `ReadProcessMemory`, and that the PAGE_GUARD bit was NOT cleared.
        assert!(!is_range_readable(guard_ptr, 4));
        assert!(!is_range_readable(split_ptr + 0xffe, 4));
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let q = unsafe {
            VirtualQuery(
                guard_raw,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_ne!(q, 0);
        assert_ne!(
            mbi.Protect & PAGE_GUARD,
            0,
            "watch_u32 must never clear PAGE_GUARD on a guarded page"
        );

        // Verify cross-region readable span (page 0 RW + page 1 RO) succeeds in ONE span read,
        // including fields straddling the page edge and residing on page 1.
        let committed_p1 = unsafe {
            VirtualAlloc(
                (split_raw as *mut u8).add(0x1000).cast(),
                0x1000,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!committed_p1.is_null());
        unsafe {
            std::ptr::write_unaligned((split_raw as *mut u8).add(0xff8) as *mut u32, 0xAABB_CCDD);
            std::ptr::write_unaligned((split_raw as *mut u8).add(0xffe) as *mut u32, 0xCAFE_BABE);
            std::ptr::write_unaligned((split_raw as *mut u8).add(0x1008) as *mut u64, 0x0102_0304_0506_0708);
            let mut old_prot = 0u32;
            assert_ne!(
                windows_sys::Win32::System::Memory::VirtualProtect(
                    committed_p1,
                    0x1000,
                    PAGE_READONLY,
                    &mut old_prot,
                ),
                0
            );
        }
        assert!(is_range_readable(split_ptr + 0xffe, 4));
        let cross_spec = WatchSpec {
            name: "cross".into(),
            ptr_off: 0x50,
            fields: vec![field_u32(0xff8), field_u32(0xffe), field_u64(0x1008)],
        };
        TEST_READ_BYTES_CALLS.with(|c| c.set(0));
        assert_eq!(
            sample_watch_in(&cross_spec, fake_module.as_ptr() as usize, fake_module.len()),
            format!(
                "watch_u32 cross (@+0x50 -> {split_ptr:#x}): +0xff8=2864434397 (0xaabbccdd), +0xffe=3405691582 (0xcafebabe), +0x1008=0x102030405060708"
            )
        );
        assert_eq!(
            TEST_READ_BYTES_CALLS.with(|c| c.get()),
            2,
            "cross-page readable watch must still snapshot all fields in one ReadProcessMemory call"
        );

        // Unreadable module base pointer, zero base, and field offset overflow are guarded cleanly.
        let bad_mod = sample_watch_in(&specs[0], noaccess_ptr, 0x1000);
        assert_eq!(bad_mod, "watch_u32 null_p (@+0x10): ptr unreadable");
        assert_eq!(sample_watch_in(&specs[0], 0, 0x1000), "watch_u32 null_p (@+0x10): out of module bounds");
        let ovf_spec = WatchSpec { name: "ovf".into(), ptr_off: 0x50, fields: vec![field_u32(usize::MAX)] };
        assert_eq!(
            sample_watch_in(&ovf_spec, fake_module.as_ptr() as usize, fake_module.len()),
            format!("watch_u32 ovf (@+0x50 -> {split_ptr:#x}): +{:#x}=<unreadable>", usize::MAX)
        );
    }
}
