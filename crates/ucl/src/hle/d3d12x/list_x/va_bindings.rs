//! Console-to-PC GPU VA and mirror translation, descriptor heaps, VB/IB binding, and DrawIndexedX.
use super::*;

/// `pc_va` for other modules.
pub fn pc_va_of(va: u64) -> u64 {
    pc_va(va)
}

/// Where the CPU has the value at GPU address `va`: the CPU view of an address in a GPU view (the
/// title's CPU writes and reads it there; the CPU cannot touch the GPU view), else `va`. Waits
/// read their value there, and a write and a wait meet in one `SyncCell` whichever view each
/// names. One compare for an address outside the view windows.
pub fn cpu_at(va: u64) -> u64 {
    cpu_at_in(super::super::bind::view_span(), va)
}

/// `cpu_at` with the view windows `span` (`bind::view_span`).
pub(super) fn cpu_at_in(span: (u64, u64), va: u64) -> u64 {
    if super::super::bind::in_span(span, va) {
        super::super::gpu_view_demand::cpu(va)
    } else {
        va
    }
}

/// A GPU write at `va` reaches the CPU's view only when read back after the submit (`note_write`):
/// a window the GPU has a copy of (`Uma::is_gpu_copy`), or a GPU view, whose tiles are read
/// back to its CPU view (`sparse::readback_after_execute`).
pub(super) fn read_back(va: u64) -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.is_gpu_copy(va as usize) || u.is_view(va as usize))
}

// ---------------------------------------------------------------------------------------
// index buffers & DrawIndexedX
// ---------------------------------------------------------------------------------------

/// a console GPU address as the PC's (unified memory: the window buffer's)
/// A GPU address the title gave: its memory's PC address when it is live title memory in unified
/// memory, else unchanged only when a live PC buffer covers it, else 0.
fn uma_window_va_ensured(u: &crate::gpu::uma::Uma, k: usize) -> Option<u64> {
    real::uma_window_va(k).or_else(|| {
        (u.is_sparse_window(k) || u.is_view_window(k))
            .then(|| unsafe { super::super::sparse::ensure_window(k) })
            .filter(|&ok| ok)
            .and_then(|_| real::uma_window_va(k))
    })
}

pub(super) fn pc_va(va: u64) -> u64 {
    if va == 0 {
        return 0;
    }
    match crate::gpu::uma::get() {
        Some(u) => {
            let pc = pc_va_in_probes(
                u,
                va,
                |k| uma_window_va_ensured(u, k),
                |a| real::live_pc_buffer_room_in_uma(a, 1),
                |a| real::live_pc_buffer_room(a, 1),
            );
            // (a part of a view window that could not be mapped: null, the GPU stalls there)
            if pc != 0 && !super::super::view_parts::ensure(va as usize, 1) { 0 } else { pc }
        }
        None => if real::live_pc_buffer_room(va, 1).is_some() { va } else { 0 },
    }
}

/// Count of GPU addresses that matched both live title memory (a UMA title reservation or an
/// existing title CPU mirror) and a live non-UMA PC buffer (`live_pc_buffer_room`). Logged rather
/// than picking silently.
pub(super) static PC_UMA_VA_COLLISIONS: AtomicU64 = AtomicU64::new(0);

fn note_pc_uma_va_collision(va: u64, window: usize, translated: Option<u64>, pc_room: u64) {
    let n = PC_UMA_VA_COLLISIONS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        match translated {
            Some(dst) => crate::xlog_warn!(
                "D3D12.X: VA collision #{n}: {va:#x} matches both UMA window {window} (title address -> {dst:#x}) and a live PC buffer ({pc_room} bytes remaining) – using UMA window"
            ),
            None => crate::xlog_warn!(
                "D3D12.X: VA collision #{n}: {va:#x} matches both UMA window {window} (title address with no open backing) and a live PC buffer ({pc_room} bytes remaining) – binding as null"
            ),
        }
    }
}

fn note_pc_mirror_va_collision(va: u64, mirror: u64, pc_room: u64) {
    let n = PC_UMA_VA_COLLISIONS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_warn!(
            "D3D12.X: VA collision #{n}: {va:#x} matches both mirrored title CPU memory (-> {mirror:#x}) and a live PC buffer ({pc_room} bytes remaining) – using title mirror"
        );
    }
}

#[cfg(test)]
pub(super) fn pc_va_in(
    u: &crate::gpu::uma::Uma,
    va: u64,
    window_va: impl Fn(usize) -> Option<u64>,
    live_pc_room: impl Fn(u64) -> Option<u64>,
) -> u64 {
    pc_va_in_probes(u, va, window_va, &live_pc_room, &live_pc_room)
}

/// `pc_va` in `u`, whose windows have the PC addresses `window_va` (`real::uma_window_va`),
/// backing buffer caps `u.buffer_size(k)`, and live non-UMA PC buffers via `in_uma_pc_room` (fast
/// collision probe for addresses inside UMA windows) and `live_pc_room`. An address without live
/// title backing (freed or never-reserved window memory, an unopen window, or past a window's PC
/// buffer cap) becomes 0 unless a live PC buffer covers it: passing a raw console address to the PC
/// GPU hangs the device. When an address matches both a title reservation and a live PC buffer,
/// logs the collision instead of choosing silently.
pub(super) fn pc_va_in_probes(
    u: &crate::gpu::uma::Uma,
    va: u64,
    window_va: impl Fn(usize) -> Option<u64>,
    in_uma_pc_room: impl Fn(u64) -> Option<u64>,
    live_pc_room: impl Fn(u64) -> Option<u64>,
) -> u64 {
    if va == 0 {
        return 0;
    }
    let p = va as usize;
    if let Some(k) = u.window_of(p) {
        if u.is_title_address(p) {
            let off = p - u.window(k).0;
            let translated = if off < u.buffer_size(k) {
                window_va(k).map(|w| w + off as u64)
            } else {
                None
            };
            if let Some(pc_room) = in_uma_pc_room(va) {
                note_pc_uma_va_collision(va, k, translated, pc_room);
            }
            return translated.unwrap_or(0);
        }
        return if in_uma_pc_room(va).is_some() { va } else { 0 };
    }
    if live_pc_room(va).is_some() {
        va
    } else {
        0
    }
}

/// The clamped byte size when `[va, va + bytes)` starts in the title's memory of a window and
/// runs past that window's PC buffer end (None: it does not).
pub(super) fn bytes_in_window(u: &crate::gpu::uma::Uma, va: u64, bytes: u32) -> Option<u32> {
    let p = va as usize;
    let k = u.window_of(p)?;
    let base = u.window(k).0;
    let size = u.buffer_size(k);
    let room = (base + size).checked_sub(p)?;
    // (the title's memory is looked up only for a view across the end: a lock)
    (bytes as usize > room && u.is_title_address(p)).then_some(room as u32)
}

/// Outcome of resolving a vertex/index buffer `(va, bytes)` against UMA windows before checking
/// existing title CPU mirrors, outside-window live PC buffers, and readable title CPU memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundVa {
    /// Translated or verified live PC buffer `(BufferLocation, SizeInBytes)`.
    Ready(u64, u32),
    /// Non-zero address inside a UMA window with no live backing (freed/unreserved memory, unopen
    /// window, or past the window buffer cap) and not covered by a live PC buffer: bind `(0, 0)`.
    UnbackedWindow,
    /// Non-zero address outside every UMA window: caller checks existing mirrors first, then live
    /// PC buffers, then readable title CPU memory to mirror or copy into upload memory.
    TitleCpu,
}

#[cfg(test)]
pub(super) fn resolve_bound_va_in(
    u: &crate::gpu::uma::Uma,
    va: u64,
    bytes: u32,
    window_va: impl Fn(usize) -> Option<u64>,
    live_pc_room: impl Fn(u64, u64) -> Option<u64>,
) -> BoundVa {
    resolve_bound_va_in_probes(u, va, bytes, window_va, &live_pc_room)
}

pub(super) fn resolve_bound_va_in_probes(
    u: &crate::gpu::uma::Uma,
    va: u64,
    bytes: u32,
    window_va: impl Fn(usize) -> Option<u64>,
    in_uma_pc_room: impl Fn(u64, u64) -> Option<u64>,
) -> BoundVa {
    if va == 0 {
        return BoundVa::Ready(0, 0);
    }
    let p = va as usize;
    if let Some(k) = u.window_of(p) {
        if u.is_title_address(p) {
            let base = u.window(k).0;
            let size = u.buffer_size(k);
            let room = (base + size).checked_sub(p).filter(|&r| r > 0);
            let translated = room.and_then(|_| window_va(k).map(|w| w + (p - base) as u64));
            if let Some(pc_room) = in_uma_pc_room(va, bytes.max(1) as u64) {
                note_pc_uma_va_collision(va, k, translated, pc_room);
            }
            let (Some(room), Some(dst)) = (room, translated) else {
                return BoundVa::UnbackedWindow;
            };
            let clamped = if bytes as usize > room {
                static N: AtomicBool = AtomicBool::new(false);
                if !N.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!(
                        "D3D12.X: a vertex or index buffer at {va:#x} ({bytes} bytes) runs past the end of its memory window: bound up to it ({room} bytes)"
                    );
                }
                room.min(u32::MAX as usize) as u32
            } else {
                bytes
            };
            return BoundVa::Ready(dst, clamped);
        }
        return match in_uma_pc_room(va, bytes as u64) {
            Some(room) => BoundVa::Ready(va, (bytes as u64).min(room) as u32),
            None => BoundVa::UnbackedWindow,
        };
    }
    BoundVa::TitleCpu
}

/// `pc_va` and bounded size for an index or vertex buffer of `bytes` bytes bound on `list`. A
/// retail title also binds buffers in its ordinary memory (a private allocation outside the
/// unified-memory windows – on the console the GPU reads all of the title's memory). The PC's GPU
/// has no address for that (IASetIndexBuffer of it: debug layer message 725, then the device
/// hangs, 0x887a0006), so the bytes are copied into the list's upload memory as they are at the
/// bind; what the title writes there afterwards is not seen.
///
/// A buffer that stays bound (`mirror`) gets one block of unified memory for good – its
/// *mirror*, the same for every bind of that address and size – and each draw copies the part
/// it reads there first (`sync_title_buffers`), as the title wrote it by then. (A copy of the
/// whole buffer at every bind filled unified memory within two minutes of a retail title's
/// menus, and missed what the title wrote after the bind.)
///
/// When no live unified memory, live PC buffer, mirror, or upload copy backs the address, returns
/// `(0, 0)` so the PC GPU never receives a freed or raw console address.
pub(super) unsafe fn gpu_va(list: *mut c_void, va: u64, bytes: u32, what: &str, mirror: bool) -> (u64, u32) {
    if va == 0 {
        return (0, 0);
    }
    let Some(u) = crate::gpu::uma::get() else {
        return match real::live_pc_buffer_room(va, bytes as u64) {
            Some(room) => (va, (bytes as u64).min(room) as u32),
            None => (0, 0),
        };
    };
    // in a GPU view: its window's PC address, over tiles asked for here
    if u.is_view(va as usize) && u.is_title_address(va as usize) {
        let clamped = bytes_in_window(u, va, bytes).unwrap_or(bytes);
        super::super::bind::want_view(super::super::gpu_view_demand::Path::VertexIndex, va, clamped as u64);
        // (the input assembler looks at no ready mask)
        if !super::super::sparse::open_view_range(va as usize, clamped as usize) {
            return (0, 0);
        }
    }
    gpu_va_in_probes(
        u,
        va,
        bytes,
        what,
        mirror,
        |k| uma_window_va_ensured(u, k),
        real::live_pc_buffer_room_in_uma,
        real::live_pc_buffer_room_in_mirror,
        real::live_pc_buffer_room,
        |n| super::super::bind::allocate_upload_memory(list, n, 16),
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gpu_va_in(
    u: &crate::gpu::uma::Uma,
    va: u64,
    bytes: u32,
    what: &str,
    mirror: bool,
    window_va: impl Fn(usize) -> Option<u64>,
    live_pc_room: impl Fn(u64, u64) -> Option<u64>,
    alloc_upload: impl FnOnce(usize) -> *mut u8,
) -> (u64, u32) {
    gpu_va_in_probes(u, va, bytes, what, mirror, window_va, &live_pc_room, &live_pc_room, &live_pc_room, alloc_upload)
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gpu_va_in_probes(
    u: &crate::gpu::uma::Uma,
    va: u64,
    bytes: u32,
    what: &str,
    mirror: bool,
    window_va: impl Fn(usize) -> Option<u64>,
    in_uma_pc_room: impl Fn(u64, u64) -> Option<u64>,
    in_mirror_pc_room: impl Fn(u64, u64) -> Option<u64>,
    live_pc_room: impl Fn(u64, u64) -> Option<u64>,
    alloc_upload: impl FnOnce(usize) -> *mut u8,
) -> (u64, u32) {
    match resolve_bound_va_in_probes(u, va, bytes, &window_va, &in_uma_pc_room) {
        BoundVa::Ready(loc, sz) => return (loc, sz),
        BoundVa::UnbackedWindow => {
            if bytes > 0 {
                super::super::va_checks::note(
                    super::super::va_checks::Site::VertexIndex,
                    if va == 0 { super::super::va_checks::Reason::Zero } else { super::super::va_checks::Reason::Unbacked },
                    || super::super::va_checks::Detail {
                        console: va,
                        pc: 0,
                        bytes: bytes as u64,
                        cover: super::super::va_checks::Cover::None,
                        list: 0,
                        label: 0,
                        cause: Some("dropped_window"),
                    },
                );
                static DROPPED_WINDOW: AtomicU64 = AtomicU64::new(0);
                let n = DROPPED_WINDOW.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    crate::xlog_warn!(
                        "D3D12.X: {what} at {va:#x} ({bytes} bytes) has no live backing in its memory window – bound as null (0, 0) (#{n})"
                    );
                }
            }
            return (0, 0);
        }
        BoundVa::TitleCpu => {}
    }
    let bytes_usize = bytes as usize;
    let translate_uma = |p: usize| pc_va_in_probes(u, p as u64, &window_va, |a| in_uma_pc_room(a, 1), |a| live_pc_room(a, 1));
    // a buffer bound before has its mirror: check it ahead of live PC buffers (matching the
    // in-window preference for title memory) and ahead of `readable` (a `VirtualQuery` walk of the
    // title's memory when it is not resident – most of a retail title's render thread at a bind
    // per draw); `sync_title_buffers` checks what it reads. On the rare collision where a live PC
    // buffer numerically overlaps the mirror range (`in_mirror_pc_room` exits in atomic loads when
    // none does), check `readable` once: a stale mirror of freed title CPU memory yields to the
    // live PC buffer, while live readable title memory keeps its mirror and logs the collision.
    if let Some(p) = mirror.then(|| mirrored(va, bytes_usize)).flatten() {
        if let Some(pc_room) = in_mirror_pc_room(va, bytes.max(1) as u64) {
            if !crate::gpu::shader::readable(va as usize, bytes_usize) {
                return (va, (bytes as u64).min(pc_room) as u32);
            }
            note_pc_mirror_va_collision(va, p as u64, pc_room);
        }
        let pc = translate_uma(p);
        return if pc == 0 { (0, 0) } else { (pc, bytes) };
    }
    if let Some(room) = live_pc_room(va, bytes as u64) {
        return (va, (bytes as u64).min(room) as u32);
    }
    if bytes == 0 {
        return (0, 0);
    }
    let note_dropped_unreadable = || {
        super::super::va_checks::note(
            super::super::va_checks::Site::VertexIndex,
            if va == 0 { super::super::va_checks::Reason::Zero } else { super::super::va_checks::Reason::Unbacked },
            || super::super::va_checks::Detail {
                console: va,
                pc: 0,
                bytes: bytes as u64,
                cover: super::super::va_checks::Cover::None,
                list: 0,
                label: 0,
                cause: Some("dropped_unreadable"),
            },
        );
        static DROPPED_UNREADABLE: AtomicU64 = AtomicU64::new(0);
        let n = DROPPED_UNREADABLE.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            crate::xlog_warn!(
                "D3D12.X: {what} at {va:#x} ({bytes} bytes) is outside unified memory, unreadable, and not a live PC buffer – bound as null (0, 0) (#{n})"
            );
        }
    };
    if bytes_usize > (256 << 20) || (va as usize).checked_add(bytes_usize).is_none() {
        note_dropped_unreadable();
        return (0, 0);
    }
    if mirror {
        match mirror_of_inner(va, bytes_usize, what) {
            MirrorOutcome::Mapped(p) => {
                let pc = translate_uma(p);
                return if pc == 0 { (0, 0) } else { (pc, bytes) };
            }
            MirrorOutcome::Unreadable => {
                note_dropped_unreadable();
                return (0, 0);
            }
            MirrorOutcome::NoRoom => {}
        }
    }
    let mut probe = 0u8;
    if !crate::hle::dstorage::read_own(va as usize, &mut probe, 1)
        || (bytes_usize > 1 && !crate::hle::dstorage::read_own(va as usize + bytes_usize - 1, &mut probe, 1))
    {
        note_dropped_unreadable();
        return (0, 0);
    }
    let p = alloc_upload(bytes_usize);
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if p.is_null() {
        if n < 4 {
            crate::xlog_warn!("D3D12.X: {what} at {va:#x} ({bytes} bytes) is outside unified memory and there is no room for a copy – bound as null (0, 0)");
        }
        return (0, 0);
    }
    if !crate::hle::dstorage::read_own(va as usize, p, bytes_usize) {
        note_dropped_unreadable();
        return (0, 0);
    }
    if n < 4 || n.is_power_of_two() {
        crate::xlog_warn!("D3D12.X: {what} at {va:#x} ({bytes} bytes) is outside unified memory – bound as a copy made now (#{n})");
    }
    let pc = translate_uma(p as usize);
    if pc == 0 { (0, 0) } else { (pc, bytes) }
}

/// Ranges of the title's memory with a mirror in unified memory: (start, bytes, mirror). A
/// title binds one buffer at many offsets (a ring it fills through the frame: a retail title's
/// views all end at the buffer's end), so a mirror covers a 64 KiB-aligned range and a view
/// inside a mirrored range uses that mirror at its offset.
static MIRRORS: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());

/// bytes of mirrors made (never freed)
static MIRROR_BYTES: AtomicU64 = AtomicU64::new(0);

/// Append generation. Incremented while `MIRRORS` is locked, before publishing a new range, so a
/// lookup that observes it refreshes under that lock and cannot retain a stale negative result.
static MIRROR_GENERATION: AtomicU64 = AtomicU64::new(0);

std::thread_local! {
    /// Mirrors are append-only. A full ordered snapshot answers both hits and authoritative misses
    /// without the global lock until the append generation changes.
    static MIRROR_LOOKUP: std::cell::RefCell<(u64, Vec<(u64, usize, usize)>)> = const { std::cell::RefCell::new((0, Vec::new())) };
}

pub(super) fn mirror_in(ranges: &[(u64, usize, usize)], va: u64, bytes: usize) -> Option<usize> {
    ranges.iter()
        .find(|&&(start, len, _)| va >= start && va + bytes as u64 <= start + len as u64)
        .map(|&(start, _, mirror)| mirror + (va - start) as usize)
}

pub(super) fn cached_mirror(
    cache: &mut (u64, Vec<(u64, usize, usize)>), generation: u64, va: u64, bytes: usize,
    refresh: impl FnOnce() -> Vec<(u64, usize, usize)>,
) -> Option<usize> {
    if cache.0 != generation {
        cache.1 = refresh();
        cache.0 = generation;
    }
    mirror_in(&cache.1, va, bytes)
}

/// Where `[va, va + bytes)` is in a mirror, if it is in one.
pub(super) fn mirrored(va: u64, bytes: usize) -> Option<usize> {
    let generation = MIRROR_GENERATION.load(Ordering::Acquire);
    if generation == 0 {
        return None;
    }
    MIRROR_LOOKUP.with(|cache| {
        cached_mirror(&mut cache.borrow_mut(), generation, va, bytes, || MIRRORS.lock().unwrap().clone())
    })
}

enum MirrorOutcome {
    Mapped(usize),
    Unreadable,
    NoRoom,
}

unsafe fn mirror_of_inner(va: u64, bytes: usize, what: &str) -> MirrorOutcome {
    if va == 0 || bytes == 0 || bytes > (256 << 20) || (va as usize).checked_add(bytes).is_none() {
        return MirrorOutcome::Unreadable;
    }
    if let Some(p) = mirrored(va, bytes) {
        return MirrorOutcome::Mapped(p);
    }
    let mut probe = 0u8;
    if !crate::hle::dstorage::read_own(va as usize, &mut probe, 1)
        || (bytes > 1 && !crate::hle::dstorage::read_own(va as usize + bytes - 1, &mut probe, 1))
    {
        return MirrorOutcome::Unreadable;
    }
    let mut g = MIRRORS.lock().unwrap();
    // again under the lock: two lists binding one new range at once must share a mirror (a
    // second one would never be synced – every later lookup finds the first)
    if let Some(&(s, _, m)) = g.iter().find(|&&(s, l, _)| va >= s && va + bytes as u64 <= s + l as u64) {
        return MirrorOutcome::Mapped(m + (va - s) as usize);
    }
    let Some(u) = crate::gpu::uma::get() else {
        return MirrorOutcome::NoRoom;
    };
    static FULL: AtomicBool = AtomicBool::new(false);
    let mut try_mirror = |start: u64, len: usize| -> MirrorOutcome {
        if start == 0 || len == 0 || (start as usize).checked_add(len).is_none() {
            return MirrorOutcome::Unreadable;
        }
        if MIRROR_BYTES.load(Ordering::Relaxed).saturating_add(len as u64) > 2 << 30 {
            if !FULL.swap(true, Ordering::Relaxed) {
                crate::xlog_warn!("D3D12.X: 2 GiB of mirrors for buffers outside unified memory – further ones ({what} at {va:#x}) are bound as a copy made at the bind, which later writes do not reach");
            }
            return MirrorOutcome::NoRoom;
        }
        let (p, from_sparse) = match u.has_sparse().then(|| super::super::sparse::alloc(len, 0x1_0000)).flatten() {
            Some((p, _)) => (p, true),
            None => match u.alloc(len, 0x1_0000) {
                Some(p) => (p as usize, false),
                None => return MirrorOutcome::NoRoom,
            },
        };
        if !crate::hle::dstorage::read_own(start as usize, p as *mut u8, len) {
            if from_sparse {
                super::super::sparse::free(p);
            } else {
                u.free(p);
            }
            return MirrorOutcome::Unreadable;
        }
        // Register the mirrored range before publishing `MIRROR_GENERATION` so any reader observing
        // this mirror also sees an up-to-date `PC_BUFFER_VA_IN_MIRROR_COUNT`.
        real::note_mirror_va_range(start, start.saturating_add(len as u64));
        // Invalidate cached misses before publishing while still holding the lock. A lookup that sees
        // the new generation blocks on `g` until this range is present in the refreshed snapshot.
        MIRROR_GENERATION.fetch_add(1, Ordering::Release);
        g.push((start, len, p));
        let total = MIRROR_BYTES.fetch_add(len as u64, Ordering::Relaxed) + len as u64;
        if g.len() <= 8 || g.len().is_power_of_two() {
            crate::xlog_warn!("D3D12.X: {what} at {va:#x} ({bytes} bytes) is outside unified memory – {start:#x}..{:#x} mirrored at {p:#x}, each draw copies what it reads ({} mirrors, {} MB)", start + len as u64, g.len(), total >> 20);
        }
        MirrorOutcome::Mapped(p + (va - start) as usize)
    };
    let aligned_start = va & !0xffff;
    let aligned_len = va
        .checked_add(bytes as u64)
        .and_then(|end| end.checked_add(0xffff))
        .map(|end| (end & !0xffff) - aligned_start)
        .and_then(|l| usize::try_from(l).ok());
    if let Some(len) = aligned_len.filter(|&l| aligned_start != 0 && l <= (256 << 20)) {
        match try_mirror(aligned_start, len) {
            MirrorOutcome::Mapped(m) => return MirrorOutcome::Mapped(m),
            MirrorOutcome::Unreadable if (aligned_start, len) == (va, bytes) => {
                return MirrorOutcome::Unreadable;
            }
            MirrorOutcome::NoRoom if len <= bytes => {
                return MirrorOutcome::NoRoom;
            }
            MirrorOutcome::Unreadable | MirrorOutcome::NoRoom => {}
        }
    }
    try_mirror(va, bytes)
}

/// The mirror address of the title's buffer at `va`; its range's mirror is made (and filled
/// once) the first time.
#[cfg(test)]
pub(super) unsafe fn mirror_of(va: u64, bytes: usize, what: &str) -> Option<usize> {
    match mirror_of_inner(va, bytes, what) {
        MirrorOutcome::Mapped(p) => Some(p),
        MirrorOutcome::Unreadable | MirrorOutcome::NoRoom => None,
    }
}

/// Before a draw on `list`: the parts of mirrored buffers it reads are copied from the title's
/// memory. `indexed`: (first index, index count, base vertex); else `first_vertex`, `vertices`.
pub(in crate::hle::d3d12x) unsafe fn sync_title_buffers(list: *mut c_void, indexed: Option<(u32, u32, i32)>, first_vertex: u32, vertices: u32, instances: u32) {
    if MIRROR_BYTES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some((vbs, ib)) = LISTS.with_if_present(list as usize, |s| {
        let b = &s.bindings;
        (b.vertex_buffers.iter_titles().map(|(_, t)| t).collect::<Vec<_>>(), b.index_title)
    }) else {
        return;
    };
    let mirrors: Vec<Option<usize>> = {
        let mut v: Vec<Option<usize>> = vbs.iter().map(|&(va, bytes, _)| mirrored(va, bytes as usize)).collect();
        v.push(ib.and_then(|(va, bytes, _)| mirrored(va, bytes as usize)));
        if v.iter().all(Option::is_none) {
            return;
        }
        v
    };
    let copy = |va: u64, mirror: usize, bytes: u32, from: u64, len: u64| {
        let from = from.min(bytes as u64);
        let len = len.min(bytes as u64 - from) as usize;
        if len > 0 {
            if let (Some(src), Some(dst)) = ((va as usize).checked_add(from as usize), mirror.checked_add(from as usize)) {
                if src.checked_add(len).is_some() {
                    let _ = crate::hle::dstorage::read_own(src, dst as *mut u8, len);
                }
            }
        }
    };
    // the vertices read: [lo, hi)
    let (lo, hi) = match (indexed, ib) {
        (Some((first, count, base)), Some((va, bytes, format))) => {
            let size: u64 = if format == DXGI_FORMAT_R32_UINT.0 { 4 } else { 2 };
            let (from, len) = (first as u64 * size, count as u64 * size);
            if let Some(m) = mirrors[vbs.len()] {
                copy(va, m, bytes, from, len);
            }
            if mirrors[..vbs.len()].iter().all(Option::is_none) {
                return;
            }
            let n = (len.min((bytes as u64).saturating_sub(from)) / size) as usize;
            let idx_bytes = n * size as usize;
            const STACK_INDEX_BYTES: usize = 4096;
            const MAX_INDEX_SNAP_BYTES: usize = 16 << 20;
            let src_opt = (va as usize)
                .checked_add(from as usize)
                .filter(|s| s.checked_add(idx_bytes).is_some());
            let mut stack_buf = [0u8; STACK_INDEX_BYTES];
            let mut heap_buf = Vec::new();
            let idx_slice: Option<&[u8]> = if n == 0 || idx_bytes > MAX_INDEX_SNAP_BYTES {
                None
            } else if let Some(src) = src_opt {
                if idx_bytes <= STACK_INDEX_BYTES {
                    if crate::hle::dstorage::read_own(src, stack_buf.as_mut_ptr(), idx_bytes) {
                        Some(&stack_buf[..idx_bytes])
                    } else {
                        None
                    }
                } else {
                    heap_buf.resize(idx_bytes, 0);
                    if crate::hle::dstorage::read_own(src, heap_buf.as_mut_ptr(), idx_bytes) {
                        Some(heap_buf.as_slice())
                    } else {
                        None
                    }
                }
            } else {
                None
            };
            match idx_slice {
                None => (0, u64::MAX),
                Some(idx_slice) => {
                    let (mut lo, mut hi) = (u32::MAX, 0u32);
                    if size == 4 {
                        for chunk in idx_slice.chunks_exact(4) {
                            let i = u32::from_le_bytes(chunk.try_into().unwrap());
                            // (a strip's cut value counts as an index: whether 0xffff is one is the
                            // topology's to say, and a range too wide only copies more)
                            lo = lo.min(i);
                            hi = hi.max(i);
                        }
                    } else {
                        for chunk in idx_slice.chunks_exact(2) {
                            let i = u16::from_le_bytes(chunk.try_into().unwrap()) as u32;
                            lo = lo.min(i);
                            hi = hi.max(i);
                        }
                    }
                    if lo > hi {
                        return;
                    }
                    ((lo as i64 + base as i64).max(0) as u64, (hi as i64 + base as i64 + 1).max(0) as u64)
                }
            }
        }
        (Some(_), None) => (0, u64::MAX),
        (None, _) => (first_vertex as u64, first_vertex as u64 + vertices as u64),
    };
    for (k, &(va, bytes, stride)) in vbs.iter().enumerate() {
        let Some(m) = mirrors[k] else { continue };
        // a buffer stepped by instance is not told apart: with instances (callers pass more
        // than 1 for a first instance other than 0 too), all of it
        if instances > 1 || hi == u64::MAX || stride == 0 || hi.saturating_mul(stride as u64) > bytes as u64 {
            copy(va, m, bytes, 0, bytes as u64);
        } else {
            copy(va, m, bytes, lo * stride as u64, (hi - lo) * stride as u64);
        }
    }
}

pub(super) unsafe fn set_index_buffer(list: *mut c_void, view: Option<&D3D12_INDEX_BUFFER_VIEW>) {
    let f = pc::<unsafe extern "system" fn(*mut c_void, *const D3D12_INDEX_BUFFER_VIEW)>(list, PC_IA_SET_INDEX_BUFFER);
    f(list, view.map_or(std::ptr::null(), |v| v as *const _));
}

/// Ensure the shared shader-visible PC sampler heap exists when a console device is live so
/// directly-indexed root signatures (`SAMPLER_HEAP_DIRECTLY_INDEXED`) never run with 0 sampler
/// heaps bound (D3D12 #1419 / `0x887A0001`).
unsafe fn ensure_global_sampler_heap() -> Option<ID3D12DescriptorHeap> {
    if let Some(s) = super::super::console_heap::global_sampler_heap() {
        return Some(s);
    }
    let dev_raw = real::device_raw();
    if let Some(dev) = ID3D12Device::from_raw_borrowed(&dev_raw) {
        let _ = super::super::console_heap::shared_sampler_heap(dev);
    }
    super::super::console_heap::global_sampler_heap()
}

/// Build the default PC descriptor heap list to bind when a command list is missing a required
/// shader-visible view heap (`heap_windows`) or sampler heap (`SAMPLER_HEAP_DIRECTLY_INDEXED`).
/// Returns `Some((heaps, has_sampler_heap))` when `SetDescriptorHeaps` must be updated.
pub(super) fn default_bound_heaps(view: Option<usize>, sampler: Option<usize>, current: &[usize], has_sampler: bool) -> Option<(Vec<usize>, bool)> {
    if current.is_empty() {
        let mut out = Vec::with_capacity(2);
        if let Some(v) = view {
            out.push(v);
        }
        if let Some(s) = sampler {
            out.push(s);
        }
        return (!out.is_empty()).then_some((out, sampler.is_some()));
    }
    if current.len() == 1 {
        if !has_sampler {
            if let Some(s) = sampler {
                return Some((vec![current[0], s], true));
            }
        } else if let Some(v) = view {
            return Some((vec![v, current[0]], true));
        }
    }
    None
}

/// The heaps a list binds for console code: view and sampler heaps hosted in the shared
/// shader-visible heaps (`console_heap`) bind those shared heaps whatever the title names
/// (a console descriptor table may be copied via raw CPU memcpy from any heap); heaps that
/// kept their own shader-visible PC heap bind themselves for their local indices. Heaps whose
/// own PC backing was downgraded to CPU-only cannot be bound directly.
pub(in crate::hle::d3d12x) unsafe fn pc_heaps_with_shared(n: u32, heaps: *const usize) -> (Vec<Option<ID3D12DescriptorHeap>>, bool) {
    let mut view_heap = super::super::console_heap::global_heap();
    let shared_view = view_heap.as_ref().map(|heap| heap.as_raw() as usize);
    let mut sampler_heap = ensure_global_sampler_heap();
    let mut out = Vec::new();
    for k in 0..n as usize {
        let p = *heaps.add(k) as *mut c_void;
        if p.is_null() || super::super::console_heap::in_global(p as usize) || super::super::console_heap::in_global_sampler(p as usize) {
            continue;
        }
        let Some(h) = ID3D12DescriptorHeap::from_raw_borrowed(&p) else { continue };
        let desc = h.GetDesc();
        if desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
            if desc.Flags.contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
                view_heap = Some(h.clone());
            }
        } else if desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
            if desc.Flags.contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) {
                sampler_heap = Some(h.clone());
            }
        } else {
            out.push(Some(h.clone()));
        }
    }
    let uses_shared_view = shared_view.is_some_and(|shared| view_heap.as_ref().is_some_and(|heap| heap.as_raw() as usize == shared));
    out.extend(view_heap.map(Some));
    out.extend(sampler_heap.map(Some));
    (out, uses_shared_view)
}

/// Result of [`ensure_view_heap`] / [`ensure_view_heap_with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct EnsureViewHeapResult {
    /// Whether the shared shader-visible view heap is bound on this list.
    pub(in crate::hle::d3d12x) shared_view_bound: bool,
    /// Whether the bound heap set is settled and safe to cache on `bind::State::heap_bound` until
    /// `heaps_changed` / reset. `false` when a required shared heap (global view heap under
    /// `heap_windows`, or shared sampler heap) does not exist yet so a later bind after late heap
    /// creation will still bind it.
    pub(in crate::hle::d3d12x) cacheable: bool,
}

/// Core implementation of [`ensure_view_heap`], parameterized by `want_view` and optional global
/// view/sampler heap raw pointers so unit tests can exercise late global-heap creation without
/// mutating process-wide globals.
pub(in crate::hle::d3d12x) unsafe fn ensure_view_heap_with(
    this: *mut c_void,
    want_view: bool,
    view_raw: Option<usize>,
    sampler_raw: Option<usize>,
) -> EnsureViewHeapResult {
    if view_raw.is_none() && sampler_raw.is_none() {
        return EnsureViewHeapResult { shared_view_bound: false, cacheable: false };
    }
    let mut to_bind: Option<Vec<usize>> = None;
    let mut shared_view_bound = false;
    let mut cacheable = false;
    with_bindings(this, |b| {
        if let Some((next, has_sampler)) = default_bound_heaps(view_raw, sampler_raw, &b.heaps, b.has_sampler_heap) {
            b.heaps = next.clone();
            b.has_sampler_heap = has_sampler;
            b.shared_view_heap |= view_raw.is_some_and(|view| next.contains(&view));
            to_bind = Some(next);
        }
        shared_view_bound = b.shared_view_heap;
        // `default_bound_heaps` can only ever emit a future update (without a new
        // `SetDescriptorHeaps`) if the list still lacks a view heap while `want_view` is true or
        // still lacks a sampler heap.
        let has_view = b.heaps.len() > usize::from(b.has_sampler_heap);
        let view_settled = !want_view || has_view;
        let sampler_settled = b.has_sampler_heap;
        cacheable = view_settled && sampler_settled;
    });
    if let Some(raw) = to_bind {
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize)>(this, 28)(this, raw.len() as u32, raw.as_ptr());
    }
    EnsureViewHeapResult { shared_view_bound, cacheable }
}

/// Translated shaders with directly-indexed root signatures (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`
/// / `SAMPLER_HEAP_DIRECTLY_INDEXED`) and heap windows (`pso::heap_windows`) require valid
/// shader-visible view and sampler heaps to be bound even if the title bound 0 heaps (or only a
/// view heap with 0 sampler heaps).
pub(in crate::hle::d3d12x) unsafe fn ensure_view_heap(this: *mut c_void) -> EnsureViewHeapResult {
    let want_view = crate::gpu::recomp::pso::heap_windows();
    let view = if want_view {
        super::super::console_heap::global_heap()
    } else {
        None
    };
    let sampler = ensure_global_sampler_heap();
    let view_raw = view.as_ref().map(|h| h.as_raw() as usize);
    let sampler_raw = sampler.as_ref().map(|h| h.as_raw() as usize);
    ensure_view_heap_with(this, want_view, view_raw, sampler_raw)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn set_bound_heaps_for_test(
    this: *mut c_void,
    heaps: Vec<usize>,
    has_sampler_heap: bool,
    shared_view_heap: bool,
) {
    with_bindings(this, |b| {
        b.heaps = heaps;
        b.has_sampler_heap = has_sampler_heap;
        b.shared_view_heap = shared_view_heap;
    });
}

/// console #32 SetDescriptorHeaps (PC #28)
pub(in crate::hle::d3d12x) unsafe extern "system" fn set_descriptor_heaps_x(this: *mut c_void, n: u32, heaps: *const usize) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    const PC_SET_DESCRIPTOR_HEAPS: usize = 28;
    let f = pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize)>(this, PC_SET_DESCRIPTOR_HEAPS);
    let _c = super::super::capture::op(this, || {
        let given = if heaps.is_null() { &[][..] } else { std::slice::from_raw_parts(heaps, n as usize) };
        Some(super::super::capture::Op::Heaps(given.iter().map(|&h| super::super::console_heap::base(h).map_or((h, 0, false), |(s, b)| (h, b, s))).collect()))
    });
    super::super::bind::heaps_changed(this);
    super::super::bind::set_heaps(this, if heaps.is_null() { &[] } else { std::slice::from_raw_parts(heaps, n as usize) });
    if heaps.is_null() || n == 0 {
        // no heaps: nothing bound any more (`ensure_view_heap` binds the shared heaps again
        // before a translated draw or dispatch reads memory windows or samplers from them)
        with_bindings(this, |b| {
            b.heaps.clear();
            b.has_sampler_heap = false;
            b.shared_view_heap = false;
        });
        return f(this, n, heaps);
    }
    if super::super::console_heap::global_heap().is_none() && super::super::console_heap::global_sampler_heap().is_none() {
        let given = std::slice::from_raw_parts(heaps, n as usize).to_vec();
        let has_sampler = given.iter().any(|&p| {
            let p = p as *mut c_void;
            ID3D12DescriptorHeap::from_raw_borrowed(&p).is_some_and(|h| h.GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
        });
        with_bindings(this, |b| {
            b.heaps = given;
            b.has_sampler_heap = has_sampler;
            b.shared_view_heap = false;
        });
        return f(this, n, heaps);
    }
    let (h, shared_view_heap) = pc_heaps_with_shared(n, heaps);
    let has_sampler = h.iter().any(|x| x.as_ref().is_some_and(|h| h.GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER));
    let raw: Vec<usize> = h.iter().map(|x| x.as_ref().map_or(0, |x| x.as_raw() as usize)).collect();
    let kept = raw.clone();
    with_bindings(this, |b| {
        b.heaps = kept;
        b.has_sampler_heap = has_sampler;
        b.shared_view_heap = shared_view_heap;
    });
    f(this, raw.len() as u32, raw.as_ptr())
}

pub(super) const PC_IA_SET_VERTEX_BUFFERS: usize = 44;

pub(super) const INLINE_VB_CALL: usize = 16;

/// command list #48 IASetVertexBuffers(start slot, count, views) (PC #44): the addresses are
/// the title's (its memory: the GPU address of that memory for the PC).
///
/// Uses stack-allocated `[_; 16]` buffers for the common `n <= 16` case (overflowing to heap `Vec`
/// only when `n > 16`) and records into the flat `[Option<...>; 32]` slot array with zero heap
/// allocations per call.
pub(in crate::hle::d3d12x) unsafe extern "system" fn ia_set_vertex_buffers_x(this: *mut c_void, start: u32, n: u32, views: *const D3D12_VERTEX_BUFFER_VIEW) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let f = pc::<unsafe extern "system" fn(*mut c_void, u32, u32, *const D3D12_VERTEX_BUFFER_VIEW)>(this, PC_IA_SET_VERTEX_BUFFERS);
    if views.is_null() || n == 0 {
        return f(this, start, n, views);
    }
    let count = n as usize;
    let trace_on = super::super::present::trace_frame();
    let translate_one = |k: usize| -> (D3D12_VERTEX_BUFFER_VIEW, (u64, u32, u32)) {
        let mut v = views.add(k).read_unaligned();
        let title_info = (v.BufferLocation, v.SizeInBytes, v.StrideInBytes);
        let title = v.BufferLocation;
        let (location, size) = gpu_va(this, v.BufferLocation, v.SizeInBytes, "vertex buffer", true);
        v.BufferLocation = location;
        v.SizeInBytes = size;
        if trace_on {
            static N: AtomicU64 = AtomicU64::new(0);
            let i = N.fetch_add(1, Ordering::Relaxed);
            if i < 12 || (i.is_power_of_two() && i < 1 << 16) {
                let n = (v.SizeInBytes as usize).min(256);
                let data = (title != 0 && crate::gpu::shader::readable(title as usize, n))
                    .then(|| std::slice::from_raw_parts(title as *const u8, n).iter().filter(|&&b| b != 0).count());
                let win = crate::gpu::uma::get().and_then(|u| u.window_of(title as usize).map(|w| (w, u.window(w), u.is_sparse(title as usize))));
                let mut mbi: windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                let q = crate::hle::kernelx::VirtualQuery(title as *const c_void, &mut mbi, std::mem::size_of_val(&mbi));
                crate::xlog_info!(
                    "frame trace: vertex buffer #{i} slot {}: title {title:#x} → PC {:#x}, {} bytes, stride {}; non-zero in the first {n} bytes (CPU view): {data:?}; window (index, (base, size), sparse) {win:x?}; memory state {:#x} protect {:#x} (query {q})",
                    start + k as u32,
                    v.BufferLocation,
                    v.SizeInBytes,
                    v.StrideInBytes,
                    mbi.State,
                    mbi.Protect
                );
            }
        }
        (v, title_info)
    };
    if count <= INLINE_VB_CALL {
        let mut pc_views = [D3D12_VERTEX_BUFFER_VIEW::default(); INLINE_VB_CALL];
        let mut titles = [(0u64, 0u32, 0u32); INLINE_VB_CALL];
        for k in 0..count {
            let (v, t) = translate_one(k);
            pc_views[k] = v;
            titles[k] = t;
        }
        LISTS.with(this as usize, |s| {
            for k in 0..count {
                s.bindings.vertex_buffers.set(start.saturating_add(k as u32), pc_views[k], titles[k]);
                s.record_sparse_read(titles[k].0 as usize, titles[k].1 as usize);
            }
        });
        f(this, start, n, pc_views.as_ptr())
    } else {
        let mut pc_views = Vec::with_capacity(count);
        let mut titles = Vec::with_capacity(count);
        for k in 0..count {
            let (v, t) = translate_one(k);
            pc_views.push(v);
            titles.push(t);
        }
        LISTS.with(this as usize, |s| {
            for k in 0..count {
                s.bindings.vertex_buffers.set(start.saturating_add(k as u32), pc_views[k], titles[k]);
                s.record_sparse_read(titles[k].0 as usize, titles[k].1 as usize);
            }
        });
        f(this, start, n, pc_views.as_ptr())
    }
}

/// command list #47 IASetIndexBuffer(view) (PC #43): the address is the title's.
/// Collapsed to a single sharded `LISTS` lock per call.
pub(in crate::hle::d3d12x) unsafe extern "system" fn ia_set_index_buffer_x(this: *mut c_void, view: *const D3D12_INDEX_BUFFER_VIEW) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    if view.is_null() {
        LISTS.with(this as usize, |s| {
            s.index_buffer = None;
            s.bindings.index_title = None;
        });
        return set_index_buffer(this, None);
    }
    let mut v = view.read_unaligned();
    let title = (v.BufferLocation, v.SizeInBytes, v.Format.0);
    let (location, size) = gpu_va(this, v.BufferLocation, v.SizeInBytes, "index buffer", true);
    v.BufferLocation = location;
    v.SizeInBytes = size;
    LISTS.with(this as usize, |s| {
        s.bindings.index_title = Some(title);
        s.index_buffer = Some(v);
        s.record_sparse_read(title.0 as usize, title.1 as usize);
    });
    set_index_buffer(this, Some(&v));
}

/// command list #81 DrawIndexedX(index address, index format, index count, flags): one
/// instance of `count` indices read from that address; the bound index buffer stays
pub(in crate::hle::d3d12x) unsafe extern "system" fn draw_indexed_x(this: *mut c_void, va: u64, format: DXGI_FORMAT, count: u32, _flags: u32) {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::DrawRecord);
    let _c = super::super::bind::capture_work(this, || super::super::capture::WorkKind::DrawIndexedX { va, format: format.0, indices: count }, true);
    static N: AtomicU64 = AtomicU64::new(0);
    let stride = match format {
        DXGI_FORMAT_R16_UINT => 2,
        DXGI_FORMAT_R32_UINT => 4,
        f => return warn(&N, "DrawIndexedX", format_args!("index format {}", f.0)),
    };
    if count == 0 {
        return;
    }
    let Some(list) = super::super::bind::prepare_indexed_draw(this, count, 1, 0, 0) else {
        return;
    };
    let bound = LISTS.with_if_present(this as usize, |s| s.index_buffer).flatten();
    sync_title_buffers(this, None, 0, 0, 2);
    // (indices past the clamped size read as 0)
    let (location, size) = gpu_va(this, va, count.saturating_mul(stride), "DrawIndexedX indices", false);
    record_sparse_read(this, va as usize, count.saturating_mul(stride) as usize);
    let view = D3D12_INDEX_BUFFER_VIEW { BufferLocation: location, SizeInBytes: size, Format: format };
    set_index_buffer(this, Some(&view));
    super::super::bind::emit_prepared_indexed_draw(&list, count, 1, 0, 0, 0);
    set_index_buffer(this, bound.as_ref());
}
