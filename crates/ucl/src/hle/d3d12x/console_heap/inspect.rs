//! Console slot word reads/writes/copies, frame-trace census, and non-blocking heap inspection.

use super::*;

/// Monotonic counter bumped on every `console_heap::inspect::write` so cached table scans
/// invalidate cheaply when any descriptor slot is rewritten through UCL.
static VIEW_WRITE_GEN: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(in crate::hle::d3d12x) fn view_write_gen() -> u64 {
    VIEW_WRITE_GEN.load(Ordering::Acquire)
}

/// view slot address → the resource its view names (`UCL_TRACE_FRAME`, `UCL_DUMP_TARGETS`)
static RES: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);

#[inline]
fn observed_resource_slot(s: &Slot) -> bool {
    !s.sampler && (super::super::present::trace_frame() || super::super::targets::enabled() || super::super::capture::enabled())
}

// Keep the gate after write/mark_hot. Capture may finish while reading RES,
// so note_resource still checks it before updating the destination.
#[inline]
fn copy_resource_if_observed(dst: &Slot, read: impl FnOnce() -> usize) {
    if observed_resource_slot(dst) {
        note_resource(dst, read());
    }
}

/// For a crash report: where the view heaps lie and whether the GPU's results were ever copied
/// into them (titles keep lists of free slots in the slots themselves). With
/// `UCL_CRASH_HEAPS=1` the largest one's slots also go to `file`, the first eight bytes of each.
pub fn crash_report(file: &std::path::Path) {
    let Ok(heaps) = HEAPS.try_read() else {
        crate::xlog_error!("console descriptor heaps: busy");
        return;
    };
    let views = || heaps.iter().filter(|h| !h.sampler);
    for h in views() {
        let len = h.n as usize * SLOT as usize;
        let landed = crate::hle::kernelx::page_log::gpu_landed_in(h.shadow, len);
        if h.n >= 0x1_0000 || landed.is_some_and(|l| l.0 != 0) {
            crate::xlog_error!("console view heap {:#x}: {} slots at {:#x}; GPU results copied into it (pages, copies, ms since the last): {landed:?}", h.obj, h.n, h.shadow);
        }
    }
    if !std::env::var("UCL_CRASH_HEAPS").is_ok_and(|v| v.trim() == "1") {
        return;
    }
    let Some(h) = views().max_by_key(|h| h.n) else { return };
    let mut out = Vec::with_capacity(h.n as usize * 8);
    let mut page = [0u8; 0x1000];
    for at in (h.shadow..h.shadow + h.n as usize * SLOT as usize).step_by(page.len()) {
        if !unsafe { crate::hle::dstorage::read_own(at, page.as_mut_ptr(), page.len()) } {
            page.fill(0xFF);
        }
        for slot in page.chunks_exact(SLOT as usize) {
            out.extend_from_slice(&slot[..8]);
        }
    }
    crate::xlog_error!("console view heap {:#x}: its slots' first words written to a file: {:?}", h.obj, std::fs::write(file, out).map_err(|e| e.kind()));
}

/// The view in slot `s` names `res` (0: none).
pub fn note_resource(s: &Slot, res: usize) {
    if !observed_resource_slot(s) {
        return;
    }
    let mut g = RES.lock().unwrap();
    let m = g.get_or_insert_with(Default::default);
    if res == 0 {
        m.remove(&s.at);
    } else {
        m.insert(s.at, res);
    }
}

/// The resource of the view slot at UMA address `at`.
pub fn resource_at(at: usize) -> Option<usize> {
    RES.lock().unwrap().as_ref()?.get(&at).copied()
}

/// The PC resource the descriptor at index `i` of the shared heap names (0: none or not known;
/// `GONE`: the null view of a destroyed resource) – what a T# with that index in word 0 samples,
/// whichever slot the T# lies in (`UCL_TRACE_FRAME` diagnostics).
pub fn named_by_index(i: u32) -> usize {
    NAMES.get().map_or(0, |n| n.name(i))
}

fn tag_image(s: &Slot, words: &mut [u32; 8]) {
    if s.pc_srv != 0 && (words[3] >> 28) >= 8 {
        // Raw CPU copies of a synthetic image descriptor retain its PC SRV token.
        words[6] = registry::DIRECT_SRV_MAGIC;
        words[7] = registry::register_direct_srv(s);
    }
}

fn write_words(s: &Slot, words: &[u32]) {
    let n = words.len().min(if s.sampler { 4 } else { 8 });
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), s.at as *mut u32, n) };
    if !s.sampler {
        VIEW_WRITE_GEN.fetch_add(1, Ordering::Release);
    }
    // Shader-visible console descriptor heaps live in sparse window 0 (write-watched).
    // Keep the written slot's hot block seeded so `UCL_WATCH_HOT=1` uploads newly written
    // T#/V#/S# descriptors on the very next submit even after a heap block cooled off.
    if s.at != 0 && n > 0 {
        super::super::title_textures::mark_hot(s.at, n * 4);
    }
}

pub fn write(s: &Slot, words: &[u32]) {
    if !s.sampler && crate::hle::xg::is_xbox_one_mode() {
        let mut tagged = [0u32; 8];
        let n = words.len().min(tagged.len());
        tagged[..n].copy_from_slice(&words[..n]);
        if n == tagged.len() {
            tag_image(s, &mut tagged);
        }
        write_words(s, &tagged);
    } else {
        write_words(s, words);
    }
}

/// Copy a console slot's descriptor to another slot of the same kind, the PC heap index
/// in it (T# word 0, S# word 3 [11:0]) renumbered for the destination. Buffer V# carry
/// their address and stay as they are.
pub fn copy_words(src: &Slot, dst: &Slot) {
    let n = if src.sampler { 4 } else { 8 };
    let mut w = [0u32; 8];
    unsafe { std::ptr::copy_nonoverlapping(src.at as *const u32, w.as_mut_ptr(), n) };
    if src.sampler {
        let shared_source = crate::hle::xg::is_xbox_one_mode() && src.shared_srv != 0;
        if shared_source && dst.shared_srv != 0 {
            copy_sampler_desc(src.index, dst.index);
        }
        if !shared_source || dst.shared_srv != 0 || dst.index != 0 {
            w[3] = (w[3] & !0xFFF) | (dst.index & 0x3FF);
        }
    } else if w[3] >> 28 >= 8 {
        w[0] = dst.index;
    }
    write(dst, &w[..n]);
    if !src.sampler {
        copy_resource_if_observed(dst, || resource_at(src.at).unwrap_or(0));
    }
}

/// The tracking-only form of `copy_words`, retaining the exact source and destination bytes.
pub fn copy_words_captured(src: &Slot, dst: &Slot) -> ([u32; 8], [u32; 8]) {
    let mut source = [0u32; 8];
    unsafe { std::ptr::copy_nonoverlapping(src.at as *const u32, source.as_mut_ptr(), 8) };
    let mut destination = source;
    if destination[3] >> 28 >= 8 {
        destination[0] = dst.index;
    }
    if !dst.sampler && crate::hle::xg::is_xbox_one_mode() {
        tag_image(dst, &mut destination);
    }
    write_words(dst, &destination);
    copy_resource_if_observed(dst, || resource_at(src.at).unwrap_or(0));
    (source, destination)
}

/// `UCL_TRACE_FRAME`: what the slots of each shader-visible view heap hold – images whose
/// PC index is the slot's own (made or copied through the device) or another (copied by the
/// title itself, as memory), buffers, empty.
pub fn census() {
    let heaps = HEAPS.read().unwrap();
    // samplers: S# word 3 [11:0] is the PC index in the sampler heap the slot belongs to
    for h in heaps.iter().filter(|h| h.sampler) {
        let (mut empty, mut own, mut other) = (0u32, 0u32, 0u32);
        let mut examples: Vec<(u32, u32)> = Vec::new();
        for k in 0..h.n {
            let w = unsafe { std::slice::from_raw_parts((h.shadow + (k * SAMPLER_SLOT) as usize) as *const u32, 4) };
            if w.iter().all(|&x| x == 0) {
                empty += 1;
            } else if w[3] & 0xFFF == sampler_own_index(&h.pages, k) {
                own += 1;
            } else {
                other += 1;
                if examples.len() < 8 {
                    examples.push((k, w[3] & 0xFFF));
                }
            }
        }
        crate::xlog_info!(
            "frame trace: sampler heap {:#x} ({} slots, {}): {own} with their own index, {other} with another (slot, index: {examples:?}), {empty} empty",
            h.obj,
            h.n,
            if h.visible { "shader visible" } else { "CPU only" }
        );
    }
    for h in heaps.iter().filter(|h| !h.sampler) {
        let (mut empty, mut own, mut other, mut buffers) = (0u32, 0u32, 0u32, 0u32);
        let mut examples: Vec<(u32, u32)> = Vec::new();
        let own_index = |k: u32| match h.pages.get((k / PAGE_SLOTS) as usize) {
            Some(&f) if f != UNMAPPED => f + 2 * (k % PAGE_SLOTS),
            Some(_) => 0,
            None => 2 * k,
        };
        for k in 0..h.n {
            let w = unsafe { std::slice::from_raw_parts((h.shadow + (k * SLOT) as usize) as *const u32, 8) };
            if w.iter().all(|&x| x == 0) {
                empty += 1;
            } else if w[3] >> 28 >= 8 {
                if w[0] == own_index(k) {
                    own += 1;
                } else {
                    other += 1;
                    if examples.len() < 8 {
                        examples.push((k, w[0]));
                    }
                }
            } else {
                buffers += 1;
            }
        }
        crate::xlog_info!(
            "frame trace: view heap {:#x} ({} slots, {}): {own} images with their own PC index, {other} with another (slot, index: {examples:?}), {buffers} buffers, {empty} empty",
            h.obj,
            h.n,
            if h.visible { "shader visible" } else { "CPU only" }
        );
    }
}

/// Read-only, non-mutating snapshot of a console descriptor heap and up to `max_slots`
/// descriptors starting at a 32-bit console GPU descriptor address (`UCL_DRED_EI=1` removal
/// diagnostics). Never allocates pages, drains retired ranges, or blocks on a contended lock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct HeapTablePeek {
    pub(in crate::hle::d3d12x) obj: usize,
    pub(in crate::hle::d3d12x) generation: u64,
    pub(in crate::hle::d3d12x) sampler: bool,
    pub(in crate::hle::d3d12x) visible: bool,
    pub(in crate::hle::d3d12x) shared: bool,
    pub(in crate::hle::d3d12x) slot: u32,
    pub(in crate::hle::d3d12x) total: u32,
    pub(in crate::hle::d3d12x) unreadable: bool,
    /// `(slot_offset_from_table_start, raw_words)`. For sampler heaps only `words[..4]` are valid.
    pub(in crate::hle::d3d12x) words: Vec<(u32, [u32; 8])>,
}

/// Outcome of a non-blocking, read-only console heap lookup at removal time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum HeapPeekResult {
    Found(HeapTablePeek),
    NotInHeap,
    Locked,
    Poisoned,
    NoUma,
}

/// Non-blocking, read-only identity `(heap_obj, generation)` lookup for a slice of 32-bit console
/// descriptor addresses under one `HEAPS.try_read()` (`UCL_DRED_EI=1` record-time snapshot only).
pub(in crate::hle::d3d12x) fn peek_heap_identities(addrs: &[u32]) -> Vec<Option<(usize, u64)>> {
    let mut out = vec![None; addrs.len()];
    if addrs.iter().all(|&a| a == 0) {
        return out;
    }
    let Some(u) = crate::gpu::uma::get() else {
        return out;
    };
    let Ok(heaps) = HEAPS.try_read() else {
        return out;
    };
    for (slot, &addr32) in out.iter_mut().zip(addrs) {
        if addr32 == 0 {
            continue;
        }
        let Some(cpu) = u.base().checked_add(addr32 as usize).map(|v| v as u64) else {
            continue;
        };
        if let Some(h) = heaps.iter().find(|h| {
            let start = h.shadow as u64;
            let bytes = (h.n as u64).saturating_mul(h.slot_bytes() as u64);
            cpu >= start && cpu < start.saturating_add(bytes)
        }) {
            *slot = Some((h.obj, h.generation));
        }
    }
    out
}

/// Inspect the console descriptor heap covering `addr32` (low 32 bits of a console GPU descriptor
/// handle) without mutating any heap state or blocking if `HEAPS` is locked.
pub(in crate::hle::d3d12x) fn peek_at_console_addr(addr32: u32, max_slots: usize) -> HeapPeekResult {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if addr32 == 0 {
        return HeapPeekResult::NotInHeap;
    }
    let heaps = match HEAPS.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::WouldBlock) => return HeapPeekResult::Locked,
        Err(std::sync::TryLockError::Poisoned(_)) => return HeapPeekResult::Poisoned,
    };
    let Some(u) = crate::gpu::uma::get() else {
        return HeapPeekResult::NoUma;
    };
    let Some(cpu) = u.base().checked_add(addr32 as usize).map(|v| v as u64) else {
        return HeapPeekResult::NotInHeap;
    };
    let Some(h) = heaps.iter().find(|h| {
        let start = h.shadow as u64;
        let bytes = (h.n as u64).saturating_mul(h.slot_bytes() as u64);
        cpu >= start && cpu < start.saturating_add(bytes)
    }) else {
        return HeapPeekResult::NotInHeap;
    };
    let slot_bytes = h.slot_bytes() as usize;
    let slot = ((cpu - h.shadow as u64) / slot_bytes as u64) as u32;
    let count = max_slots.min(h.n.saturating_sub(slot) as usize);
    let mut words = Vec::with_capacity(count);
    let mut unreadable = false;
    let proc = unsafe { GetCurrentProcess() };
    for off in 0..count {
        let addr = h.shadow + ((slot as usize + off) * slot_bytes);
        let mut raw = [0u32; 8];
        let mut got = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                proc,
                addr as *const std::ffi::c_void,
                raw.as_mut_ptr() as *mut std::ffi::c_void,
                slot_bytes,
                &mut got,
            )
        };
        if ok == 0 || got != slot_bytes {
            unreadable = true;
            break;
        }
        words.push((off as u32, raw));
    }
    HeapPeekResult::Found(HeapTablePeek {
        obj: h.obj,
        generation: h.generation,
        sampler: h.sampler,
        visible: h.visible,
        shared: !h.pages.is_empty(),
        slot,
        total: h.n,
        unreadable,
        words,
    })
}

/// The descriptor at a console GPU address (low 32 bits, as in a descriptor table), if it
/// is in one of the console heaps.
pub fn words_at(addr32: u32) -> Option<[u32; 8]> {
    let u = crate::gpu::uma::get()?;
    let cpu = u.base().checked_add(addr32 as usize)? as u64;
    let heaps = HEAPS.read().unwrap();
    let h = heaps.iter().find(|h| {
        let start = h.shadow as u64;
        let bytes = (h.n as u64).saturating_mul(h.slot_bytes() as u64);
        cpu >= start && cpu < start.saturating_add(bytes)
    })?;
    let slot_bytes = h.slot_bytes() as usize;
    let k = ((cpu - h.shadow as u64) / slot_bytes as u64) as usize;
    let at = h.shadow.checked_add(k.checked_mul(slot_bytes)?)?;
    let mut w = [0u32; 8];
    // SAFETY: `HEAPS` is held so `h.shadow` cannot be detached/freed during the read, and
    // `dstorage::read_own` (`ReadProcessMemory`) returns `false` without faulting if the
    // title concurrently decommits or reprotects a `Memory::Title` heap page.
    let ok = unsafe { crate::hle::dstorage::read_own(at, w.as_mut_ptr().cast::<u8>(), slot_bytes) };
    ok.then_some(w)
}

/// Exact console words currently in view slots identified by heap generation and slot number.
/// Build the generation index once so validating S tracked slots across H heaps is O(S + H), and
/// keep `HEAPS` held while reading so the backing storage cannot be freed underneath us.
pub(in crate::hle::d3d12x) fn view_slot_words(slots: &[(u64, u32)]) -> Vec<Option<[u32; 8]>> {
    let heaps = HEAPS.read().unwrap();
    let by_generation: std::collections::HashMap<_, _> = heaps
        .iter()
        .filter(|heap| !heap.sampler)
        .map(|heap| (heap.generation, heap))
        .collect();
    slots
        .iter()
        .map(|&(generation, k)| {
            let h = by_generation.get(&generation).filter(|heap| k < heap.n)?;
            let mut words = [0u32; 8];
            unsafe { std::ptr::copy_nonoverlapping((h.shadow + (k * SLOT) as usize) as *const u32, words.as_mut_ptr(), 8) };
            Some(words)
        })
        .collect()
}

/// Exact console words currently in one view slot. The exact-generation heap lease used by a
/// caller keeps the native object and its backing allocation alive; `HEAPS` still verifies that
/// the allocation has not been detached before the point-in-time read.
pub(in crate::hle::d3d12x) fn exact_view_slot_words(generation: u64, k: u32) -> Option<[u32; 8]> {
    let heaps = HEAPS.read().unwrap();
    let h = heaps.iter().find(|heap| heap.generation == generation && !heap.sampler && k < heap.n)?;
    let mut words = [0u32; 8];
    unsafe { std::ptr::copy_nonoverlapping((h.shadow + (k * SLOT) as usize) as *const u32, words.as_mut_ptr(), 8) };
    Some(words)
}

/// Maximum number of view descriptor slots inspected per bound root descriptor table.
pub(in crate::hle::d3d12x) const MAX_TABLE_SCAN_SLOTS: usize = 32;

/// Upper bound on a single buffer V# byte extent recorded into `sparse_reads` from a bound
/// descriptor table (matches root CBV/SRV/UAV `MAX_LEN`, skipping sentinel/unbounded ranges).
pub(in crate::hle::d3d12x) const MAX_TABLE_BUFFER_READ_BYTES: u64 = 256 << 20;

/// Decode a GFX10 buffer descriptor (V#, 4 dwords) into its backing `(va, byte_len)` range for
/// cold-block write-watch rechecking. Returns `None` for image T# descriptors (`word[3] >> 28 >= 8`),
/// empty/null descriptors, BVH/unbounded sentinel descriptors (`num_records == u32::MAX`), or
/// extents exceeding [`MAX_TABLE_BUFFER_READ_BYTES`].
pub(in crate::hle::d3d12x) fn vsharp_buffer_range(w: &[u32; 4]) -> Option<(usize, usize)> {
    if w[3] >> 28 >= 8 {
        return None;
    }
    let b = crate::gpu::desc::buffer(w);
    if b.address < 0x10000 || b.num_records == 0 || b.num_records == u32::MAX {
        return None;
    }
    let byte_len = if b.stride == 0 {
        b.num_records as u64
    } else {
        (b.num_records as u64).checked_mul(b.stride as u64)?
    };
    if byte_len == 0 || byte_len > MAX_TABLE_BUFFER_READ_BYTES {
        return None;
    }
    Some((usize::try_from(b.address).ok()?, usize::try_from(byte_len).ok()?))
}

/// Read the first 16 bytes of every title descriptor. A group never crosses a
/// 4 KiB boundary or touches bytes past the last requested prefix. Do not retain
/// a copy after the bind. The caller holds HEAPS, not the bind lock.
#[inline]
fn title_buffer_ranges(table: usize, count: usize, out: &mut [(usize, usize)]) -> (usize, bool) {
    title_buffer_ranges_with(table, count, out, |at, dst, len| unsafe {
        crate::hle::dstorage::read_own(at, dst, len)
    })
}

#[inline]
fn title_buffer_ranges_with(
    table: usize,
    count: usize,
    out: &mut [(usize, usize)],
    mut read: impl FnMut(usize, *mut u8, usize) -> bool,
) -> (usize, bool) {
    const PREFIX: usize = 16;
    const STEP: usize = SLOT as usize;
    const PAGE: usize = 4096;
    if count == 0 || count > MAX_TABLE_SCAN_SLOTS || count > out.len()
        || table.checked_add((count - 1) * STEP + PREFIX).is_none() {
        return (0, false);
    }
    let mut found = 0;
    let mut off = 0;
    let mut complete = true;
    while off < count {
        let start = table + off * STEP;
        let left = PAGE - (start & (PAGE - 1));
        let group = (count - off).min(1 + left.saturating_sub(PREFIX) / STEP);
        if group > 1 {
            let mut rows = [[0u32; STEP / 4]; MAX_TABLE_SCAN_SLOTS];
            if read(start, rows.as_mut_ptr().cast(), (group - 1) * STEP + PREFIX) {
                for row in &rows[..group] {
                    let prefix = [row[0], row[1], row[2], row[3]];
                    if let Some(range) = vsharp_buffer_range(&prefix) {
                        out[found] = range;
                        found += 1;
                    }
                }
                off += group;
                continue;
            }
            // Discard the whole failed destination, including partial writes.
            // Preserve the old scalar stop-at-first-hole behavior and allow retry.
            complete = false;
        }
        for k in 0..group {
            let mut w = [0u32; 4];
            if !read(start + k * STEP, w.as_mut_ptr().cast(), PREFIX) {
                return (found, false);
            }
            if let Some(range) = vsharp_buffer_range(&w) {
                out[found] = range;
                found += 1;
            }
        }
        off += group;
    }
    (found, complete)
}

/// Collect the descriptor table's own slice plus all valid buffer V# backing `(va, byte_len)`
/// ranges from up to `max_slots` contiguous slots starting at console GPU handle `handle`.
///
/// Uses direct reads for UCL-owned `Memory::Sparse`/`Memory::Uma` heaps while holding `HEAPS`,
/// and `dstorage::read_own` for `Memory::Title` heaps. Must be called without holding `bind` locks.
/// Returns the number of recorded ranges and whether the full requested scan
/// succeeded. Keep the table and any prefix on failure, but allow a retry.
pub(in crate::hle::d3d12x) fn table_buffer_ranges(
    handle: u64,
    max_slots: u16,
    out: &mut [(usize, usize); MAX_TABLE_SCAN_SLOTS + 1],
) -> (usize, bool) {
    if handle == 0 || max_slots == 0 {
        return (0, false);
    }
    let Some(u) = crate::gpu::uma::get() else {
        return (0, false);
    };
    let cpu = if handle < (1u64 << 32) {
        let Some(addr) = u.base().checked_add(handle as usize) else {
            return (0, false);
        };
        addr
    } else {
        handle as usize
    };
    let heaps = HEAPS.read().unwrap();
    let Some(h) = heaps.iter().find(|h| {
        if h.sampler {
            return false;
        }
        let start = h.shadow;
        let bytes = (h.n as usize).saturating_mul(SLOT as usize);
        cpu >= start && cpu < start.saturating_add(bytes)
    }) else {
        return (0, false);
    };
    let start_slot = (cpu - h.shadow) / (SLOT as usize);
    let count = (max_slots as usize)
        .min((h.n as usize).saturating_sub(start_slot))
        .min(MAX_TABLE_SCAN_SLOTS);
    if count == 0 {
        return (0, false);
    }
    let table_addr = h.shadow + start_slot * (SLOT as usize);
    let mut n = 0usize;
    out[n] = (table_addr, count * (SLOT as usize));
    n += 1;
    if h.memory == Memory::Title {
        let (found, full) = title_buffer_ranges(table_addr, count, &mut out[n..]);
        return (n + found, full && count == (max_slots as usize).min(MAX_TABLE_SCAN_SLOTS));
    }
    for off in 0..count {
        let slot_addr = table_addr + off * (SLOT as usize);
        let mut w = [0u32; 4];
        // SAFETY: HEAPS is held until the owned shadow has been read.
        unsafe { std::ptr::copy_nonoverlapping(slot_addr as *const u32, w.as_mut_ptr(), 4) };
        if let Some(range) = vsharp_buffer_range(&w) {
            out[n] = range;
            n += 1;
        }
    }
    (n, count == (max_slots as usize).min(MAX_TABLE_SCAN_SLOTS))
}

#[cfg(all(test, feature = "t-d3d12x-misc"))]
mod word_gate_tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    fn slot(at: usize, index: u32, sampler: bool) -> Slot {
        Slot { generation: 1, at, index, pc_srv: 0, pc_uav: 0, pc_gpu_uav: 0, sampler, shared_srv: 0, k: 0, remaining: 1 }
    }

    fn eager_copy_words(src: &Slot, dst: &Slot) {
        let n = if src.sampler { 4 } else { 8 };
        let mut w = [0u32; 8];
        unsafe { std::ptr::copy_nonoverlapping(src.at as *const u32, w.as_mut_ptr(), n) };
        if src.sampler {
            w[3] = (w[3] & !0xFFF) | (dst.index & 0x3FF);
        } else if w[3] >> 28 >= 8 {
            w[0] = dst.index;
        }
        write(dst, &w[..n]);
        if !src.sampler {
            note_resource(dst, resource_at(src.at).unwrap_or(0));
        }
    }

    fn eager_copy_words_captured(src: &Slot, dst: &Slot) -> ([u32; 8], [u32; 8]) {
        let mut source = [0u32; 8];
        unsafe { std::ptr::copy_nonoverlapping(src.at as *const u32, source.as_mut_ptr(), 8) };
        let mut destination = source;
        if destination[3] >> 28 >= 8 {
            destination[0] = dst.index;
        }
        write(dst, &destination);
        note_resource(dst, resource_at(src.at).unwrap_or(0));
        (source, destination)
    }

    #[test]
    fn slot_copy_gate_preserves_words_and_diagnostics() {
        // Run in a new test process for each environment. No process-global
        // mutations of the OnceLock-backed switches.
        let enabled = crate::hle::d3d12x::present::trace_frame()
            || crate::hle::d3d12x::targets::enabled()
            || crate::hle::d3d12x::capture::enabled();
        for (sampler, kind) in [(true, 0x8123_abcd), (false, 0x7000_0004), (false, 0x8000_0004)] {
            let source = [0x231u32, 2, 3, kind, 5, 6, 7, 8];
            let mut dest = [0x5555_5555u32; 10];
            let src = slot(source.as_ptr() as usize, 0x231, sampler);
            let dst = slot(dest.as_mut_ptr().wrapping_add(1) as usize, 0x567, sampler);
            let mut reads = 0usize;
            copy_resource_if_observed(&dst, || {
                reads += 1;
                0
            });
            let tracking = !sampler && enabled;
            assert_eq!(reads, tracking as usize);
            let mut want = source;
            if sampler {
                want[3] = 0x8123_a167;
                want[4..].fill(0x5555_5555);
            } else if kind >> 28 >= 8 {
                want[0] = dst.index;
            }
            note_resource(&src, 0x789);
            note_resource(&dst, 0xabc);
            copy_words(&src, &dst);
            assert_eq!(&dest[1..9], &want);
            assert_eq!(resource_at(dst.at), tracking.then_some(0x789));
            note_resource(&src, 0);
            if !sampler {
                let (old, new) = copy_words_captured(&src, &dst);
                assert_eq!((old, new), (source, want));
                assert_eq!(resource_at(dst.at), None);
                note_resource(&src, 0xdef);
                assert_eq!(copy_words_captured(&src, &dst), (source, want));
                assert_eq!(resource_at(dst.at), tracking.then_some(0xdef));
            }
            assert_eq!((dest[0], dest[9]), (0x5555_5555, 0x5555_5555));
            note_resource(&src, 0);
            note_resource(&dst, 0);
        }
        eprintln!("slot_copy_gate diagnostics={enabled}");
    }

    #[test]
    #[ignore = "CPU microbenchmark; run serially and compare the same profile"]
    fn slot_copy_gate_abba_words() {
        let source = [1u32, 2, 3, 0x8000_0000, 5, 6, 7, 8];
        let mut dest = [0u32; 8];
        let src = slot(source.as_ptr() as usize, 1, false);
        let dst = slot(dest.as_mut_ptr() as usize, 72, false);
        note_resource(&src, 0x456);
        let tracking = observed_resource_slot(&dst);
        for captured in [false, true] {
            // Warm both copies, then measure A B B A. The generated A bodies
            // are verbatim from the base revision, including write/mark_hot.
            for (step, opt) in [false, true, false, true, true, false].into_iter().enumerate() {
                let n = if step < 2 { 1024 } else { 100_000 };
                let start = Instant::now();
                for _ in 0..n {
                    let (s, d) = black_box((&src, &dst));
                    if captured {
                        black_box(if opt { copy_words_captured(s, d) } else { eager_copy_words_captured(s, d) });
                    } else if opt {
                        copy_words(s, d);
                    } else {
                        eager_copy_words(s, d);
                    }
                    black_box(&dest);
                }
                let ns = start.elapsed().as_nanos();
                assert_eq!(dest, [72, 2, 3, 0x8000_0000, 5, 6, 7, 8]);
                assert_eq!(resource_at(dst.at), tracking.then_some(0x456));
                if step >= 2 {
                    eprintln!("slot_words step={step} tracking={tracking} captured={captured} opt={opt} count={n} ns={ns}");
                }
            }
        }
        note_resource(&src, 0);
        note_resource(&dst, 0);
    }
}

#[cfg(all(test, feature = "t-d3d12x-misc"))]
mod batch_tests;
