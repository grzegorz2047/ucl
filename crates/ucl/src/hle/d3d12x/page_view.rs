//! Wine PS5 page-view ABI (`NtSetInformationVirtualMemory` classes `0x5057_0000..=0x5057_0002`),
//! the `ViewMaker` trait used by `sparse`, the pure enablement decision function, and the PC
//! test fake (`FakeViewMaker`).

#![allow(dead_code)] // Wired into `sparse` by the following page-view commits.

use std::ffi::c_void;

use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Wine `NtSetInformationVirtualMemory` information class: query counters & ABI version.
const CLASS_QUERY: u32 = 0x5057_0000;
/// Wine `NtSetInformationVirtualMemory` information class: map CPU pages onto GPU view tiles.
const CLASS_MAP: u32 = 0x5057_0001;
/// Wine `NtSetInformationVirtualMemory` information class: drop view references.
const CLASS_DROP: u32 = 0x5057_0002;
/// Wine `NtSetInformationVirtualMemory` information class: a sparse buffer mapped in parts
/// (`view_parts`). One entry, over the buffer's own address and exact size.
const CLASS_PARTS: u32 = 0x5057_0003;
const THIS_PROCESS: isize = -1;

/// Size of one GPU-view tile (64 KiB).
pub(super) const VIEW_TILE: usize = 64 * 1024;
/// Console direct-memory page size (16 KiB), the unit of `ViewInfo::made` and `ViewInfo::dropped`.
pub(super) const HOST_PAGE: usize = 16 * 1024;
/// Default pre-allocated batch capacity so `WineViewMaker` does not allocate on reclaim paths.
pub(super) const MAX_BATCH: usize = 256;
/// Wine's per-page maximum simultaneous view count.
pub(super) const MAX_VIEWS_PER_PAGE: usize = 127;

/// `MEMORY_RANGE_ENTRY`. For `MAP`: the CPU page; for `DROP`: the guard GPU address (or `0`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Range {
    address: usize,
    bytes: usize,
}

/// The ABI version this file speaks: 2 gives each view an id, which can be dropped once.
const ABI_VERSION: u64 = 2;

/// `ps5_view_entry`.
/// - `MAP`: `at` = GPU VA of the target tile in, `offset` = Wine dmem offset out (`-1` if refused,
///   `-2` if the driver was busy),
///   `id` = the driver's id of the buffer mapped in parts that `at` lies in in (`0`: none), this
///   view's own id out (`0` if refused).
/// - `DROP`: `at` = `0` in (guard lives in `Range::address`), `id` in; `offset` = `-1` out when
///   dropped (any other value = refused).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    at: u64,
    offset: i64,
    id: u64,
}

/// `ps5_view_info`: `made` and `dropped` count views in 16 KiB host pages (`HOST_PAGE`);
/// `held_bytes` and `orphaned_bytes` are bytes of direct memory, each host page counted once
/// regardless of how many views currently show it.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct ViewInfo {
    pub version: u64,
    pub made: u64,
    pub dropped: u64,
    pub held_bytes: u64,
    pub orphaned_bytes: u64,
    /// Views Wine refused that may be mapped all the same: their memory is kept for good.
    pub lost: u64,
}

/// `ps5_parts_entry`: `op` 0 asks for the buffer's `id`, 1 gives its zeros back (`id` in), 2 maps
/// `part` (`id` in), 3 asks for the version of all this (`id` out). `result` out: the driver's answer.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PartsEntry {
    op: u32,
    result: i32,
    id: u64,
    part: u32,
    reserved: u32,
}

const _: () = assert!(
    std::mem::size_of::<Range>() == 16
        && std::mem::size_of::<PartsEntry>() == 24
        && std::mem::size_of::<Entry>() == 24
        && std::mem::size_of::<ViewInfo>() == 48
);

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    fn NtSetInformationVirtualMemory(
        process: isize,
        class: u32,
        count: usize,
        ranges: *const Range,
        info: *mut c_void,
        bytes: u32,
    ) -> i32;
}

/// Request to map one CPU page onto a GPU-view tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MapReq {
    /// CPU address of the title's page (`c`).
    pub cpu: usize,
    /// GPU virtual address of the window resource tile (`res_gpu_va + (w - window_base)`).
    pub at: u64,
    /// Byte length (always `VIEW_TILE` for 64 KiB tiles).
    pub bytes: usize,
}

/// One view as `ViewMaker::map` made it. Views of the same memory share the offset, never the id.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ViewRef {
    /// Wine direct-memory offset (`-1` if the view was refused).
    pub offset: i64,
    /// What `DROP` takes: used once, `0` if the view was refused.
    pub id: u64,
}

impl ViewRef {
    pub(super) const REFUSED: Self = Self { offset: -1, id: 0 };
    /// Not made because the driver was at work on the range: to be asked for again, soon.
    pub(super) const BUSY: Self = Self { offset: -2, id: 0 };

    pub(super) fn made(&self) -> bool {
        self.offset >= 0 && self.id != 0
    }
}

/// Request to drop one previously created page-view reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DropReq {
    /// GPU virtual address the view was made at. Wine refuses another one, and refuses the drop
    /// while the view's memory is still mapped there for it.
    pub guard_at: u64,
    /// The view, as `ViewMaker::map` returned it.
    pub view: ViewRef,
    /// Byte length (always `VIEW_TILE` for 64 KiB tiles).
    pub bytes: usize,
}

/// Pure decision function for enabling page views: enabled only when `UCL_VIEW_ALIAS=1`, running
/// under Wine, `QUERY` answers version 2, an async readback queue (`rbq`) exists, and neither
/// `UCL_VIEW_KEEP` nor `UCL_VIEW_POISON` is set.
pub(super) fn should_enable_page_views(
    env_view_alias: bool,
    under_wine: bool,
    query_version: Option<u64>,
    has_rbq: bool,
    view_keep: bool,
    view_poison: bool,
) -> bool {
    env_view_alias && under_wine && query_version == Some(ABI_VERSION) && has_rbq && !view_keep && !view_poison
}

/// Backend interface for creating, dropping, querying, and reading page views.
pub(super) trait ViewMaker: Send {
    /// Query Wine's ABI version and view-accounting counters (`CLASS_QUERY`).
    fn query(&self) -> Result<ViewInfo, i32>;

    /// Create page views for `reqs`. Clears and fills `out_views` with one `ViewRef` per request
    /// (`ViewRef::REFUSED` if refused).
    fn map(&mut self, reqs: &[MapReq], out_views: &mut Vec<ViewRef>) -> Result<(), i32>;

    /// `map` without waiting for a driver at work: what it is busy with comes back `ViewRef::BUSY`.
    fn map_at_once(&mut self, reqs: &[MapReq], out_views: &mut Vec<ViewRef>) -> Result<(), i32> {
        self.map(reqs, out_views)
    }

    /// Drop page views for `reqs`. Clears and fills `out_refused` with one `bool` per request
    /// (`true` if refused, `false` if dropped), returning the total number of refused drops.
    fn drop_views(&mut self, reqs: &[DropReq], out_refused: &mut Vec<bool>) -> Result<usize, i32>;

    /// Read `out.len()` bytes from the mapped view address `at` without dereferencing it directly
    /// or triggering lazy CPU page faults. Returns `false` if unreadable.
    fn read(&self, at: u64, out: &mut [u8]) -> bool;

    /// Test hook invoked by `State::signal` after `map_tiles` (`unmap == false`) or `unmap_tiles`
    /// (`unmap == true`) queued GPU tile mappings behind `(fence, value)`.
    #[cfg(test)]
    fn mapping_queued(
        &mut self,
        _at: u64,
        _unmap: bool,
        _fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
        _value: u64,
    ) {
    }
}

type NtSetInfoVmFn = unsafe extern "system" fn(
    process: isize,
    class: u32,
    count: usize,
    ranges: *const Range,
    info: *mut c_void,
    bytes: u32,
) -> i32;

/// Real Wine PS5 implementation backed by `NtSetInformationVirtualMemory` and `ReadProcessMemory`.
/// Pre-allocates its `MAX_BATCH` scratch vectors so `map` and `drop_views` do not allocate under
/// memory pressure.
pub(super) struct WineViewMaker {
    ranges: Vec<Range>,
    entries: Vec<Entry>,
    call: NtSetInfoVmFn,
    /// The windows mapped in parts, whose ids Wine asks for.
    parts: Option<std::sync::Arc<super::view_parts::ViewParts>>,
}

/// The driver's calls for a buffer mapped in parts, through Wine.
pub(super) struct WinePartMaker {
    call: NtSetInfoVmFn,
}

impl WinePartMaker {
    pub(super) fn new() -> Self {
        Self { call: NtSetInformationVirtualMemory }
    }

    fn ask(&self, va: u64, bytes: usize, entry: PartsEntry) -> Result<PartsEntry, i32> {
        /// No answer of the driver's: an entry Wine left alone is not taken for one.
        const NONE: i32 = i32::MIN;
        let range = Range { address: va as usize, bytes };
        let mut entry = PartsEntry { result: NONE, ..entry };
        let status = unsafe {
            (self.call)(THIS_PROCESS, CLASS_PARTS, 1, &range, (&raw mut entry).cast(), std::mem::size_of::<PartsEntry>() as u32)
        };
        match status {
            0 if entry.result != NONE => Ok(entry),
            0 => Err(NONE),
            _ => Err(status),
        }
    }
}

impl super::view_parts::PartMaker for WinePartMaker {
    fn there(&self) -> Result<(), i32> {
        // (`CLASS_QUERY` says the same with and without it: an older Wine would wait at every
        // call for views, `DO_NOT_WAIT` or not)
        let e = self.ask(VIEW_TILE as u64, VIEW_TILE, PartsEntry { op: 3, ..Default::default() })?;
        match (e.result, e.id) {
            (0, PARTS_VERSION) => Ok(()),
            (0, _) => Err(i32::MIN),
            (e, _) => Err(e),
        }
    }

    fn id(&self, va: u64, bytes: usize) -> Result<u64, i32> {
        let e = self.ask(va, bytes, PartsEntry::default())?;
        if e.result == 0 { Ok(e.id) } else { Err(e.result) }
    }

    fn adopt(&self, va: u64, bytes: usize, id: u64) -> Result<i32, i32> {
        self.ask(va, bytes, PartsEntry { op: 1, id, ..Default::default() }).map(|e| e.result)
    }

    fn prepare(&self, va: u64, bytes: usize, id: u64, part: u32) -> Result<i32, i32> {
        self.ask(va, bytes, PartsEntry { op: 2, id, part, ..Default::default() }).map(|e| e.result)
    }
}

/// Wine's `PS5_PARTS_VERSION`: with it a view's offset may be `DO_NOT_WAIT`.
const PARTS_VERSION: u64 = 1;

/// `Entry::offset` of a view asked for: Wine does not wait for the driver for it.
const DO_NOT_WAIT: i64 = -2;

impl WineViewMaker {
    pub(super) fn new() -> Self {
        Self {
            ranges: Vec::with_capacity(MAX_BATCH),
            entries: Vec::with_capacity(MAX_BATCH),
            call: NtSetInformationVirtualMemory,
            parts: super::view_parts::global().cloned(),
        }
    }

    fn map_with(&mut self, reqs: &[MapReq], out_views: &mut Vec<ViewRef>, offset: i64) -> Result<(), i32> {
        out_views.clear();
        if reqs.is_empty() {
            return Ok(());
        }
        let Some(info_bytes) = reqs
            .len()
            .checked_mul(std::mem::size_of::<Entry>())
            .and_then(|b| u32::try_from(b).ok())
        else {
            return Err(0xC000_000Du32 as i32);
        };
        self.ranges.clear();
        self.entries.clear();
        for r in reqs {
            self.ranges.push(Range { address: r.cpu, bytes: r.bytes });
            let id = self.parts.as_ref().map_or(0, |p| p.id_at(r.at, r.bytes));
            self.entries.push(Entry { at: r.at, offset, id });
        }
        let status = unsafe {
            (self.call)(
                THIS_PROCESS,
                CLASS_MAP,
                reqs.len(),
                self.ranges.as_ptr(),
                self.entries.as_mut_ptr().cast(),
                info_bytes,
            )
        };
        if status != 0 {
            return Err(status);
        }
        out_views.reserve(self.entries.len());
        for e in &self.entries {
            // (a refused one may still hold the buffer's id, with the offset left at -1)
            let view = ViewRef { offset: e.offset, id: e.id };
            out_views.push(match view.offset {
                _ if view.made() => view,
                -2 => ViewRef::BUSY,
                _ => ViewRef::REFUSED,
            });
        }
        Ok(())
    }

    #[cfg(test)]
    fn with_call(call: NtSetInfoVmFn) -> Self {
        Self {
            ranges: Vec::with_capacity(MAX_BATCH),
            entries: Vec::with_capacity(MAX_BATCH),
            call,
            parts: None,
        }
    }

    pub(super) fn query_raw() -> Result<ViewInfo, i32> {
        let mut info = ViewInfo::default();
        let status = unsafe {
            NtSetInformationVirtualMemory(
                THIS_PROCESS,
                CLASS_QUERY,
                0,
                std::ptr::null(),
                (&raw mut info).cast(),
                std::mem::size_of::<ViewInfo>() as u32,
            )
        };
        if status == 0 { Ok(info) } else { Err(status) }
    }
}

impl ViewMaker for WineViewMaker {
    fn query(&self) -> Result<ViewInfo, i32> {
        Self::query_raw()
    }

    fn map(&mut self, reqs: &[MapReq], out_views: &mut Vec<ViewRef>) -> Result<(), i32> {
        self.map_with(reqs, out_views, -1)
    }

    fn map_at_once(&mut self, reqs: &[MapReq], out_views: &mut Vec<ViewRef>) -> Result<(), i32> {
        self.map_with(reqs, out_views, DO_NOT_WAIT)
    }

    fn drop_views(&mut self, reqs: &[DropReq], out_refused: &mut Vec<bool>) -> Result<usize, i32> {
        out_refused.clear();
        if reqs.is_empty() {
            return Ok(0);
        }
        let Some(info_bytes) = reqs
            .len()
            .checked_mul(std::mem::size_of::<Entry>())
            .and_then(|b| u32::try_from(b).ok())
        else {
            return Err(0xC000_000Du32 as i32);
        };
        self.ranges.clear();
        self.entries.clear();
        for r in reqs {
            // Wine leaves the offset of a refused entry alone, and -1 would read as dropped.
            debug_assert!(r.view.made());
            self.ranges.push(Range { address: r.guard_at as usize, bytes: r.bytes });
            self.entries.push(Entry { at: 0, offset: r.view.offset, id: r.view.id });
        }
        let status = unsafe {
            (self.call)(
                THIS_PROCESS,
                CLASS_DROP,
                reqs.len(),
                self.ranges.as_ptr(),
                self.entries.as_mut_ptr().cast(),
                info_bytes,
            )
        };
        if status != 0 {
            return Err(status);
        }
        let mut refused = 0usize;
        out_refused.reserve(self.entries.len());
        for e in &self.entries {
            let is_refused = e.offset != -1;
            if is_refused {
                refused += 1;
            }
            out_refused.push(is_refused);
        }
        Ok(refused)
    }

    fn read(&self, at: u64, out: &mut [u8]) -> bool {
        if out.is_empty() {
            return true;
        }
        if at == 0 {
            return false;
        }
        let mut done = 0usize;
        unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                at as *const c_void,
                out.as_mut_ptr().cast(),
                out.len(),
                &mut done,
            ) != 0
                && done == out.len()
        }
    }
}

/// Probe Wine page views using the runtime environment and `under_wine()`, returning a ready
/// `WineViewMaker` only when `should_enable_page_views` accepts.
pub(super) fn try_new_wine_maker(has_rbq: bool, view_keep: bool, view_poison: bool) -> Option<Box<dyn ViewMaker>> {
    let env_alias = std::env::var("UCL_VIEW_ALIAS").ok().as_deref() == Some("1");
    let under_wine = crate::util::under_wine();
    if !env_alias || !under_wine || !has_rbq || view_keep || view_poison {
        if under_wine || env_alias {
            crate::xlog_info!(
                "sparse page views: probe skipped (requested={env_alias}, Wine={under_wine}, rbq={has_rbq}, keep={view_keep}, poison={view_poison})"
            );
        }
        return None;
    }
    let query_version = match WineViewMaker::query_raw() {
        Ok(info) => {
            crate::xlog_info!("sparse page views: Wine ABI version={} (requires {ABI_VERSION})", info.version);
            Some(info.version)
        }
        Err(status) => {
            crate::xlog_warn!("sparse page views: Wine query failed ({status:#x}), retaining pool copies");
            None
        }
    };
    if !should_enable_page_views(env_alias, under_wine, query_version, has_rbq, view_keep, view_poison) {
        return None;
    }
    Some(Box::new(WineViewMaker::new()))
}

// =================================================================================================
// PC test fake (`FakeViewMaker`) + unit & GPU tests
// =================================================================================================

#[cfg(test)]
pub(in crate::hle::d3d12x) mod fake;

#[cfg(test)]
mod tests;
