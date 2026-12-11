//! Writes that are known without a look: noted by UCL or by the GPU.
use super::*;

/// Ranges of the title's memory UCL wrote itself (DirectStorage data) since the last look: a
/// title's loads write gigabytes that way, and the write watch would find the pages one look after
/// the other (each block of them stayed hot for `hot_for`, and every look walked it).
static KNOWN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// `UCL_DS_KNOWN_WRITES=0`: what DirectStorage writes is found by the write watch, as before.
pub(super) fn known_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_DS_KNOWN_WRITES").map_or(true, |v| v.trim() != "0"))
}

/// UCL wrote `[at, at + len)` of the title's memory itself (DirectStorage data). Called once the
/// bytes are there and before the title can learn of it. The write watch is cleared for the pages
/// inside the range (written whole by this, and by nobody else while the request ran); the pages
/// at its ends stay in it, for a neighbour's writes.
pub fn note_known_write(at: usize, len: usize) {
    if len == 0 || !known_writes() || crate::gpu::uma::get().is_none() {
        return;
    }
    let (lo, hi) = ((at + 0xFFF) & !0xFFF, (at + len) & !0xFFF);
    if hi > lo {
        // (not write-watched memory: nothing to clear)
        unsafe { ResetWriteWatch(lo as *const c_void, hi - lo) };
    }
    KNOWN.lock().unwrap().push((at, len));
}

/// Record a GPU write that landed directly into CPU memory `[at, at + len)` through a page view so
/// the next texture and mirror refresh scans those pages into `dirty`. Unlike `note_known_write`,
/// this does not reset write-watch and runs regardless of `UCL_DS_KNOWN_WRITES`.
pub(in crate::hle::d3d12x) fn gpu_wrote(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    KNOWN.lock().unwrap().push((at, len));
}

#[cfg(test)]
pub(crate) fn known_in(at: usize, len: usize) -> Vec<(usize, usize)> {
    KNOWN.lock().unwrap().iter().copied().filter(|r| r.0 >= at && r.0 < at + len).collect()
}

#[cfg(test)]
pub(crate) fn forget_known_in(at: usize, len: usize) {
    KNOWN.lock().unwrap().retain(|r| r.0 < at || r.0 >= at + len);
}

#[cfg(test)]
pub(crate) struct RefreshHold(Option<std::sync::MutexGuard<'static, ()>>);

#[cfg(test)]
impl Drop for RefreshHold {
    fn drop(&mut self) {
        drop(self.0.take());
        REFRESH.clear_poison();
    }
}

#[cfg(test)]
pub(crate) fn hold_refresh_for_test() -> RefreshHold {
    RefreshHold(Some(REFRESH.lock().unwrap_or_else(|e| e.into_inner())))
}

/// The pages of the known writes, added to `dirty`.
pub(super) fn take_known(dirty: &mut Vec<usize>) {
    let ranges = std::mem::take(&mut *KNOWN.lock().unwrap());
    for (at, len) in ranges {
        let mut p = at & !0xFFF;
        while p < at + len {
            dirty.push(p);
            p += 0x1000;
        }
    }
}

/// Memory the title just committed or placed something in: the looks take its blocks for a
/// while, as they do a block new to the ranges (a write made right after the commit is there
/// for the next submit).
pub(in crate::hle::d3d12x) fn mark_hot(at: usize, len: usize) {
    if len == 0 || !hot_looks() {
        return;
    }
    let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
    // (nothing looked yet: blocks new to the ranges start hot)
    let Some(h) = g.as_mut() else { return };
    let now = std::time::Instant::now();
    let mut b = at & !(HOT_BLOCK - 1);
    while b < at + len {
        h.hot.insert(b, now);
        b += HOT_BLOCK;
    }
}
