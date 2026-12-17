use super::*;
use crate::gpu::recomp::runner::{child_skip, run_child_test};

#[cfg(feature = "t-core-host")]
mod cpu_views;
#[cfg(feature = "t-core-host")]
mod decommit;
#[cfg(feature = "t-core-host")]
mod gpu_views;
#[cfg(feature = "t-core-host")]
mod lazy_commit;
#[cfg(feature = "t-core-host")]
mod memory_calls;
#[cfg(feature = "t-core-host")]
mod page_homes;
#[cfg(feature = "t-core-host")]
mod page_moves;
#[cfg(feature = "t-core-host")]
mod physical_pages;
#[cfg(feature = "t-core-host")]
mod queries;
#[cfg(feature = "t-core-host")]
mod release;
#[cfg(feature = "t-core-host")]
mod settings;
#[cfg(feature = "t-core-host")]
mod timing;
#[cfg(feature = "t-core-host")]
mod zero_pages;

/// Serializes in-process tests that enable `lazy::set_sparse_cpu_for_tests(Some(true))` so
/// adjacent or reused sparse reservations do not coalesce `VirtualQuery` runs or re-mark a
/// just-released range in `LAZY.sparse` on another thread.
static LAZY_SPARSE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lazy_sparse_test_guard() -> std::sync::MutexGuard<'static, ()> {
    LAZY_SPARSE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// `n` pages with a sparse home (None, with nothing allocated: not on this adapter).
unsafe fn sparse_pages(n: usize) -> Option<Vec<usize>> {
    let u = crate::gpu::uma::get()?;
    let (mut num, mut pages) = (n, vec![0usize; n]);
    assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
    if u.is_sparse(page_home(pages[0]).unwrap()) {
        return Some(pages);
    }
    FreeTitlePhysicalPages(std::ptr::null_mut(), n, pages.as_mut_ptr());
    None
}

thread_local! {
    /// pages `unmap_away` copied back home on this thread
    pub(super) static HOME_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// runs of homes `commit_homes_ahead` committed on this thread
    pub(super) static HOME_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// committed 64 KiB homes decommitted by `give_back_homes*` on this thread
    pub(super) static HOMES_GIVEN_BACK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// what `source_going` told sparse on this thread: (start, bytes, whether the first page
    /// was still committed then)
    pub(super) static SOURCES_GOING: std::cell::RefCell<Vec<(usize, usize, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// what `source_going` told sparse on this thread of memory of no pair while pages were
    /// shown (`mirrors::any_mapped`): (start, bytes, whether the first page was still
    /// committed then)
    pub(super) static KEPT_GOING: std::cell::RefCell<Vec<(usize, usize, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// what `page_placed` told sparse on this thread: (page, the place the tiles follow it
    /// from – 0: none, its new place, the GPU-view pages whose tiles follow it, those linked
    /// again)
    pub(super) static PLACED: std::cell::RefCell<Vec<(usize, usize, usize, Vec<usize>, Vec<usize>)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// the ranges `mirrors::released` had sparse forget on this thread
    pub(super) static FORGOTTEN: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// one-shot hook called on this thread immediately after `mem::VirtualFree` in the plain
    /// `MEM_RELEASE` and `MEM_DECOMMIT` branches, before `VirtualFree` returns
    static AFTER_PLAIN_VIRTUAL_FREE: std::cell::RefCell<Option<Box<dyn FnOnce(usize, BOOL)>>> = const { std::cell::RefCell::new(None) };
    /// Per-thread hook called inside `copy_moving_page(from, to)` right before `copy_nonoverlapping`.
    pub(super) static BEFORE_MOVE_COPY: std::cell::RefCell<Option<Box<dyn FnMut(usize, usize)>>> = const { std::cell::RefCell::new(None) };
    /// Per-thread record of whether `STATE` was held during the last `copy_moving_page`.
    pub(super) static LAST_MOVE_COPY_HELD_STATE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(super) fn run_after_plain_virtual_free_hook(addr: usize, ok: BOOL) {
    let hook = AFTER_PLAIN_VIRTUAL_FREE.with(|slot| slot.borrow_mut().take());
    if let Some(f) = hook {
        f(addr, ok);
    }
}

struct PlainVirtualFreeHookGuard;
impl Drop for PlainVirtualFreeHookGuard {
    fn drop(&mut self) {
        AFTER_PLAIN_VIRTUAL_FREE.with(|slot| *slot.borrow_mut() = None);
    }
}

fn set_after_plain_virtual_free_hook(f: impl FnOnce(usize, BOOL) + 'static) -> PlainVirtualFreeHookGuard {
    AFTER_PLAIN_VIRTUAL_FREE.with(|slot| *slot.borrow_mut() = Some(Box::new(f)));
    PlainVirtualFreeHookGuard
}

/// The CPU view of a pair (`mirrors`) as the title's is – plain write-watched memory – with
/// a GPU view at `g` (only paired: never touched). `size` is the test's own, so no other
/// test's views pair with these.
unsafe fn cpu_view(size: usize, g: usize) -> usize {
    let c = reserve_watched(size, 0x2040_2000, mem::PAGE_READWRITE) as usize;
    assert!(c != 0 && in_graphics_reservation(c), "the CPU view is a graphics reservation: the looks take it");
    mirrors::reserved(c, size, 0x2040_2000, mem::PAGE_READWRITE);
    assert!(mirrors::reserved(g, size, 0x2040_2000, 0x801));
    assert_eq!(mirrors::source(g + 0x1_2340), Some(c + 0x1_2340));
    c
}

/// A batch of the queue's page-mapping method: the first destination, the number of ranges
/// (`kind, start, count` each) and a pointer to them.
#[repr(C)]
struct Batch {
    dest: u64,
    ranges_n: u32,
    _pad: u32,
    ranges: usize,
}
fn batch(dest: usize, r: &[[u32; 3]]) -> Batch {
    Batch { dest: dest as u64, ranges_n: r.len() as u32, _pad: 0, ranges: r.as_ptr() as usize }
}
