//! `UCL_READBACK_CHECK=1` (default off): do bytes read back from the GPU land in memory the title gave
//! back, or mapped anew, after the copy was recorded? Counted and logged only; nothing is left out.
//!
//! Two ways end in the title's memory without such a check: a page of a sparse window's own tile
//! (its `TileEntry::gen` stays 0) decommitted with a copy to it on its way, and a tracked texture
//! whose address changed while its download ran.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_READBACK_CHECK").is_ok_and(|v| v.trim() == "1"))
}

static DECOMMITS: AtomicU64 = AtomicU64::new(0);
static COPIES_MET: AtomicU64 = AtomicU64::new(0);
static DOWNLOADS: AtomicU64 = AtomicU64::new(0);
static DOWNLOADS_MOVED: AtomicU64 = AtomicU64::new(0);

fn tell(count: &AtomicU64, line: impl FnOnce() -> String) {
    let k = count.fetch_add(1, Relaxed) + 1;
    if k <= 40 || k.is_power_of_two() {
        crate::xlog_error!("readback check #{k}: {}", line());
    }
}

/// `[a, end)` is decommitted while `copies` ((address, bytes)) into own tiles are not back yet.
pub(super) fn decommitted(a: usize, end: usize, copies: impl Iterator<Item = (usize, usize)>) {
    DECOMMITS.fetch_add(1, Relaxed);
    for (va, len) in copies.filter(|&(va, len)| va < end && a < va.saturating_add(len)) {
        tell(&COPIES_MET, || format!("a copy of {len} bytes to {va:#x} is on its way as [{a:#x}, {end:#x}) is decommitted"));
    }
}

/// The texture bytes of `[at, at + size)`, read back since the change number `since`, are written.
pub(super) fn download(since: u64, at: usize, size: usize) {
    DOWNLOADS.fetch_add(1, Relaxed);
    match crate::hle::kernelx::memory_changes::after(since, at, at + size) {
        Some(ranges) if ranges.is_empty() => {}
        ranges => tell(&DOWNLOADS_MOVED, || match ranges {
            Some(r) => format!("texture bytes of [{at:#x}, {:#x}) are written though {} parts of it changed since the copy, first [{:#x}, {:#x})", at + size, r.len(), r[0].0, r[0].1),
            None => format!("texture bytes of [{at:#x}, {:#x}) are written, changes since the copy not known any more", at + size),
        }),
    }
}

pub(crate) fn log_totals() {
    if enabled() {
        crate::xlog_info!(
            "readback checks: {} decommits in sparse windows met {} copies on their way; {} texture downloads, {} into memory changed since",
            DECOMMITS.load(Relaxed), COPIES_MET.load(Relaxed), DOWNLOADS.load(Relaxed), DOWNLOADS_MOVED.load(Relaxed)
        );
    }
}
