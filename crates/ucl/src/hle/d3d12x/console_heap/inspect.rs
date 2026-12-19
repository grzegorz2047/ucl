//! Console slot word reads/writes/copies, frame-trace census, and non-blocking heap inspection.

use super::*;

/// view slot address → the resource its view names (`UCL_TRACE_FRAME`, `UCL_DUMP_TARGETS`)
static RES: Mutex<Option<std::collections::HashMap<usize, usize>>> = Mutex::new(None);

/// The view in slot `s` names `res` (0: none).
pub fn note_resource(s: &Slot, res: usize) {
    if s.sampler || !(super::super::present::trace_frame() || super::super::targets::enabled() || super::super::capture::enabled()) {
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

pub fn write(s: &Slot, words: &[u32]) {
    let n = words.len().min(if s.sampler { 4 } else { 8 });
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), s.at as *mut u32, n) };
    // Shader-visible console descriptor heaps live in sparse window 0 (write-watched).
    // Keep the written slot's hot block seeded so `UCL_WATCH_HOT=1` uploads newly written
    // T#/V#/S# descriptors on the very next submit even after a heap block cooled off.
    if s.at != 0 && n > 0 {
        super::super::title_textures::mark_hot(s.at, n * 4);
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
        w[3] = (w[3] & !0xFFF) | (dst.index & 0x3FF);
    } else if w[3] >> 28 >= 8 {
        w[0] = dst.index;
    }
    write(dst, &w[..n]);
    if !src.sampler {
        note_resource(dst, resource_at(src.at).unwrap_or(0));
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
    write(dst, &destination);
    note_resource(dst, resource_at(src.at).unwrap_or(0));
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

/// Collect the descriptor table's own slice plus all valid buffer V# backing `(va, byte_len)`
/// ranges from up to `max_slots` contiguous slots starting at console GPU handle `handle`.
///
/// Uses direct reads for UCL-owned `Memory::Sparse`/`Memory::Uma` heaps while holding `HEAPS`,
/// and `dstorage::read_own` for `Memory::Title` heaps. Must be called without holding `bind` locks.
pub(in crate::hle::d3d12x) fn table_buffer_ranges(
    handle: u64,
    max_slots: u16,
    out: &mut [(usize, usize); MAX_TABLE_SCAN_SLOTS + 1],
) -> usize {
    if handle == 0 || max_slots == 0 {
        return 0;
    }
    let Some(u) = crate::gpu::uma::get() else {
        return 0;
    };
    let cpu = if handle < (1u64 << 32) {
        let Some(addr) = u.base().checked_add(handle as usize) else {
            return 0;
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
        return 0;
    };
    let start_slot = (cpu - h.shadow) / (SLOT as usize);
    let count = (max_slots as usize)
        .min((h.n as usize).saturating_sub(start_slot))
        .min(MAX_TABLE_SCAN_SLOTS);
    if count == 0 {
        return 0;
    }
    let table_addr = h.shadow + start_slot * (SLOT as usize);
    let mut n = 0usize;
    out[n] = (table_addr, count * (SLOT as usize));
    n += 1;
    let title_mem = h.memory == Memory::Title;
    for off in 0..count {
        let slot_addr = table_addr + off * (SLOT as usize);
        let mut w = [0u32; 4];
        if title_mem {
            let ok = unsafe { crate::hle::dstorage::read_own(slot_addr, w.as_mut_ptr().cast::<u8>(), 16) };
            if !ok {
                break;
            }
        } else {
            // SAFETY: `HEAPS` is held and UCL-owned `Sparse`/`Uma` shadow memory stays committed
            // until the heap is removed from `HEAPS` and freed.
            unsafe { std::ptr::copy_nonoverlapping(slot_addr as *const u32, w.as_mut_ptr(), 4) };
        }
        if let Some(range) = vsharp_buffer_range(&w) {
            out[n] = range;
            n += 1;
        }
    }
    n
}
