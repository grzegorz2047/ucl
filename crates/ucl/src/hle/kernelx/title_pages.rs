//! Which physical page the title mapped at an address last (`Away::title`), in a lock of its own.
//!
//! A submit asks for the pages of every texture level it binds (`resolve_title_page_homes`). With
//! the map under `AWAY` it waited for whole page calls – they commit, copy and decommit memory with
//! `AWAY` held, hundreds of milliseconds at times –, though the call nearly always concerns other
//! pages: 4 of 10 seconds of a submitting thread in a world on the PC.
//!
//! Only who holds `AWAY` changes the map (`TitlePages` is a part of `Away`). A call that changes it
//! in more than one step first says which addresses (`changing`), and takes that back before it
//! lets `AWAY` go. Who reads without `AWAY` gets no answer for those
//! addresses and has to wait for `AWAY` (`pages_at`), so it never sees a call half done; the
//! answer for any other address is the same before, during and after the call.
//!
//! The lock is a leaf: nothing is called with it held.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::PHYS_PAGE;

#[derive(Default)]
struct Map {
    /// address → physical page
    pages: HashMap<usize, usize>,
    /// address → physical page: mapped by the title, but the page's one copy moved on to another
    /// of its addresses. The console has the page at all of them (`bring_back`).
    given_up: BTreeMap<usize, usize>,
    /// `[start, end)` of the addresses the call that holds `AWAY` changes
    changing: Vec<(usize, usize)>,
}

static MAP: RwLock<Option<Map>> = RwLock::new(None);

fn read() -> RwLockReadGuard<'static, Option<Map>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

fn write() -> RwLockWriteGuard<'static, Option<Map>> {
    MAP.write().unwrap_or_else(|e| e.into_inner())
}

/// The title's mappings, for who holds `AWAY`.
#[derive(Default)]
pub(super) struct TitlePages(());

impl TitlePages {
    pub(super) fn get(&self, at: usize) -> Option<usize> {
        read().as_ref()?.pages.get(&at).copied()
    }

    pub(super) fn contains(&self, at: usize) -> bool {
        self.get(at).is_some()
    }

    pub(super) fn insert(&mut self, at: usize, page: usize) {
        let mut g = write();
        let m = g.get_or_insert_default();
        m.pages.insert(at, page);
        m.given_up.remove(&at);
    }

    /// The memory of `page` leaves `at` for another address, where the title maps it too. Only an
    /// address the title still has it at is kept.
    pub(super) fn give_up(&mut self, at: usize, page: usize) {
        if let Some(m) = write().as_mut().filter(|m| m.pages.get(&at) == Some(&page)) {
            m.given_up.insert(at, page);
        }
        // after it is in `given_up`, before the page's bytes are copied: `times_given_up`
        GIVEN_UP[slot(at)].fetch_add(1, Ordering::SeqCst);
    }

    /// Record a contiguous run of `pages` starting at `base` under a single write lock so large
    /// at-home `MapTitlePhysicalPages` batches do not repeatedly bounce `MAP.write()` against
    /// concurrent `resolve_title_page_homes` readers.
    pub(super) fn insert_contiguous(&mut self, base: usize, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let mut g = write();
        let m = g.get_or_insert_default();
        m.pages.reserve(pages.len());
        for (i, &p) in pages.iter().enumerate() {
            m.pages.insert(base + i * PHYS_PAGE, p);
            m.given_up.remove(&(base + i * PHYS_PAGE));
        }
    }

    pub(super) fn remove(&mut self, at: usize) {
        if let Some(m) = write().as_mut() {
            m.pages.remove(&at);
            m.given_up.remove(&at);
        }
    }

    /// The addresses in `[start, end)` with a page mapped.
    pub(super) fn mapped_in(&self, start: usize, end: usize) -> Vec<usize> {
        let g = read();
        let Some(m) = g.as_ref().filter(|m| !m.pages.is_empty() && start < end) else { return Vec::new() };
        // (a range of fewer pages than there are entries: each of its pages, not every entry)
        if (end - start).div_ceil(PHYS_PAGE) < m.pages.len() {
            let first = start.next_multiple_of(PHYS_PAGE);
            (first..end).step_by(PHYS_PAGE).filter(|at| m.pages.contains_key(at)).collect()
        } else {
            m.pages.keys().copied().filter(|at| (start..end).contains(at)).collect()
        }
    }

    /// The mappings at these addresses go, all at once.
    pub(super) fn remove_all(&mut self, at: &[usize]) {
        if at.is_empty() {
            return;
        }
        if let Some(m) = write().as_mut() {
            at.iter().for_each(|at| {
                m.pages.remove(at);
                m.given_up.remove(at);
            });
        }
    }

    /// The mappings of these pages go, wherever they are, all at once. Returns the virtual
    /// addresses whose mappings were removed so callers can notify `vram::Pages`.
    pub(super) fn remove_pages(&mut self, pages: &std::collections::HashSet<usize>) -> Vec<usize> {
        let mut removed = Vec::new();
        if let Some(m) = write().as_mut().filter(|m| !m.pages.is_empty()) {
            m.pages.retain(|&at, p| {
                if pages.contains(p) {
                    removed.push(at);
                    false
                } else {
                    true
                }
            });
            m.given_up.retain(|_, p| !pages.contains(p));
        }
        removed
    }

    /// The mappings in these `[start, end)` change until the result is dropped, which must be
    /// before `AWAY` is let go: declare it after the guard.
    #[must_use]
    pub(super) fn changing(&self, ranges: impl IntoIterator<Item = (usize, usize)>) -> Changing {
        let mut add: Vec<(usize, usize)> = ranges.into_iter().filter(|(start, end)| start < end).collect();
        add.sort_unstable();
        add.dedup_by(|next, last| {
            let joins = next.0 <= last.1;
            if joins {
                last.1 = last.1.max(next.1);
            }
            joins
        });
        let mut g = write();
        let changing = &mut g.get_or_insert_default().changing;
        let before = changing.len();
        changing.extend(add);
        Changing(before)
    }
}

/// How often pages left the addresses of a slot. Several addresses share one: a change may be
/// another address's, no change means that no page left any of them.
static GIVEN_UP: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];

fn slot(at: usize) -> usize {
    (at / PHYS_PAGE) % GIVEN_UP.len()
}

/// Changes when a page leaves an address in `[at, at + n)`: after `given_up_in` names it, before
/// its bytes are copied. The address can still be written until it is decommitted, so whoever
/// wrote there and finds this changed may have written behind the copy.
pub(crate) fn times_given_up(at: usize, n: usize) -> u64 {
    std::sync::atomic::fence(Ordering::SeqCst);
    let (first, last) = (at / PHYS_PAGE, at.saturating_add(n.max(1) - 1) / PHYS_PAGE);
    (first..=last).take(GIVEN_UP.len()).fold(0u64, |sum, p| sum.wrapping_add(GIVEN_UP[slot(p * PHYS_PAGE)].load(Ordering::SeqCst)))
}

/// The addresses in `[start, end)` whose page moved on although the title still maps it there.
pub(super) fn given_up_in(start: usize, end: usize) -> Vec<(usize, usize)> {
    if start >= end {
        return Vec::new();
    }
    let g = read();
    let Some(m) = g.as_ref().filter(|m| !m.given_up.is_empty()) else { return Vec::new() };
    m.given_up.range(start & !(PHYS_PAGE - 1)..end).map(|(&at, &page)| (at, page)).collect()
}

/// `TitlePages::changing`. (One inside another is fine: the inner one takes back its own.)
pub(super) struct Changing(usize);

impl Drop for Changing {
    fn drop(&mut self) {
        let done = write().as_mut().map(|m| m.changing.split_off(self.0.min(m.changing.len())));
        // (what is at these addresses is something else from here on)
        if let Some(done) = done {
            crate::hle::d3d12x::vram::note_physical_remap_ranges(&done);
            super::memory_changes::note(done);
        }
    }
}

/// `(index, page)` of each 64 KiB address `first + index * 64 KiB` (`count` of them) with a page
/// mapped, or None when a call is changing one of them: ask again with `AWAY` held (`held`), which
/// always answers.
pub(super) fn pages_at(first: usize, count: usize, held: bool) -> Option<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    pages_at_into(first, count, held, &mut out)?;
    Some(out)
}

pub(super) fn pages_at_into(first: usize, count: usize, held: bool, out: &mut Vec<(usize, usize)>) -> Option<()> {
    out.clear();
    let end = first.saturating_add(count.saturating_mul(PHYS_PAGE));
    let g = read();
    let Some(m) = g.as_ref() else { return Some(()) };
    if !held && m.changing.iter().any(|&(a, b)| a < end && first < b) {
        return None;
    }
    if m.pages.is_empty() {
        return Some(());
    }
    out.extend((0..count).filter_map(|i| Some((i, *m.pages.get(&first.checked_add(i.checked_mul(PHYS_PAGE)?)?)?))));
    Some(())
}

/// Non-blocking check whether `[first, first + count * PHYS_PAGE)` has any `MapTitlePhysicalPages`
/// mapping recorded or an in-progress `changing` mutation. Returns `None` on lock contention or
/// ongoing mutation so callers fail closed.
pub(super) fn try_range_has_mappings(first: usize, count: usize) -> Option<bool> {
    if count == 0 {
        return Some(false);
    }
    let end = first.saturating_add(count.saturating_mul(PHYS_PAGE));
    let g = MAP.try_read().ok()?;
    let Some(m) = g.as_ref() else {
        return Some(false);
    };
    if m.changing.iter().any(|&(a, b)| a < end && first < b) {
        return None;
    }
    if m.pages.is_empty() {
        return Some(false);
    }
    let hit = if count < m.pages.len() {
        (0..count).any(|i| {
            i.checked_mul(PHYS_PAGE)
                .and_then(|off| first.checked_add(off))
                .is_some_and(|a| m.pages.contains_key(&a))
        })
    } else {
        m.pages.keys().any(|&a| a >= first && a < end)
    };
    Some(hit)
}

#[cfg(test)]
impl TitlePages {
    pub(super) fn pages(&self) -> Vec<usize> {
        read().as_ref().map(|m| m.pages.values().copied().collect()).unwrap_or_default()
    }
}

#[cfg(test)]
pub(super) fn is_changing(at: usize) -> bool {
    read().as_ref().is_some_and(|m| m.changing.iter().any(|&(a, b)| (a..b).contains(&at)))
}

#[cfg(test)]
mod tests;
