//! The live placements of the title's textures on video memory shared by address (`vram`): each
//! PC texture, the title pages it has (`vram::owned_pages`: tile i on the page at `start + i *
//! 64 KiB`), its kind and when it came. Two textures on the same pages share video memory as on
//! the console – what one is written with, the other shows.
//!
//! `UCL_PLACE_CHECK=1` logs placements over the pages of a live texture (the first 32 in full)
//! and counts them every 2 s, by how their pages lie and by kind.
//!
//! A placement over other pages of a live target supersedes it (`supersedes`; `UCL_PLACE_RETIRE=0`
//! turns it off): what is uploaded into or drawn to the newer one then no longer shows in the
//! older one's tiles. Its tiles leave the shared pages once the queues are past the work submitted
//! before (`late_release::hold_unmap`), and come back when the title uses it again (a barrier or a
//! copy of it: `note_use`) or releases the newer ones over it while it still holds it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{ID3D12Resource, D3D12_RESOURCE_DESC};

/// What the GPU does with a placed texture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// a render target, depth buffer or UAV texture (`vram::gpu_owned`)
    Target,
    /// sampled: kept in step with the title's memory (`title_textures`)
    Sampled,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Target => "target",
            Kind::Sampled => "sampled",
        }
    }
}

/// Where a placement's video memory is: the title's pages of a device, or an arena (`vram`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Backing {
    Pages(usize),
    Arena(u64),
}

/// The PC description of a placed texture, for the log.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Desc {
    pub width: u64,
    pub height: u32,
    pub depth: u16,
    pub mips: u16,
    pub format: i32,
    pub flags: i32,
}

impl Desc {
    pub(super) fn of(d: &D3D12_RESOURCE_DESC) -> Desc {
        Desc { width: d.Width, height: d.Height, depth: d.DepthOrArraySize, mips: d.MipLevels, format: d.Format.0, flags: d.Flags.0 }
    }

    /// Whether a reserved texture of this description has the texels of one of `other`'s on the
    /// same tiles: the same size and levels and a texel of the same size (e.g. R9G9B9E5 sampled
    /// over an R32_UINT UAV target).
    pub(super) fn same_texels(&self, other: &Desc) -> bool {
        let plain = |f: i32| !matches!(f, 0 | 5..=8 | 66 | 68..=84 | 94..=99) && f < 100;
        let texel = |f: i32| super::targets::texel_bytes(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f));
        (self.width, self.height, self.depth, self.mips) == (other.width, other.height, other.depth, other.mips)
            && (self.format == other.format || (plain(self.format) && plain(other.format) && texel(self.format) == texel(other.format)))
    }
}

impl std::fmt::Display for Desc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}x{} format {} flags {:#x} {} mips", self.width, self.height, self.depth, self.format, self.flags, self.mips)
    }
}

#[derive(Clone, Debug)]
struct Placement {
    /// the title address it was placed at (`vram::canonical_va`)
    va: usize,
    /// its title pages `[start, end)` (none of its own: `start == end`)
    start: usize,
    end: usize,
    /// sorted, disjoint half-open backing-page intervals (`[(start, end)]` by default, or
    /// coalesced physical-page home ranges for `Backing::Pages` when alias invalidation is on)
    ranges: Vec<(usize, usize)>,
    backing: Backing,
    kind: Kind,
    seq: u64,
    at: Instant,
    desc: Desc,
    /// the title released it: it goes on the PC once the GPU is past it (`late_release`)
    released: bool,
    /// false: superseded, its tiles off the shared pages (or about to be)
    mapped: bool,
    /// the newer placements it is superseded by
    under: Vec<usize>,
    /// the older ones it supersedes
    over: Vec<usize>,
    /// `RECLAIM_OPEN_EPOCH` when this target's remap was last refused (`Some` iff pending remap)
    pending_epoch: Option<u64>,
    /// `Registry::seq` when this target became pending remap: only placements created AFTER it
    /// (`q.seq > pending_seq`) supersede it in `take_pending_remaps()`, so an explicit `note_use`
    /// while an older cover is live is still honored when budget reopens.
    pending_seq: u64,
    /// whether this target placement has already been counted as a distinct refused-remap target
    refused_remap_counted: bool,
}

/// How a newer placement's pages lie to an older one's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Overlap {
    /// the same pages: one memory under two descriptions
    Same,
    /// all its pages are the older one's
    Inside,
    /// all the older one's pages are its
    Around,
    /// some of each one's pages are the other's
    Partial,
}

impl Overlap {
    fn words(self) -> &'static str {
        match self {
            Overlap::Same => "on the same pages as",
            Overlap::Inside => "inside",
            Overlap::Around => "around",
            Overlap::Partial => "partly over",
        }
    }
}

/// Whether any interval in sorted disjoint `a` intersects any interval in sorted disjoint `b`.
fn ranges_intersect(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i].1 <= b[j].0 {
            i += 1;
        } else if b[j].1 <= a[i].0 {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

/// Whether every interval in coalesced sorted disjoint `sub` is contained in `sup`.
fn ranges_subset(sub: &[(usize, usize)], sup: &[(usize, usize)]) -> bool {
    let mut j = 0usize;
    for &(s, e) in sub {
        while j < sup.len() && sup[j].1 <= s {
            j += 1;
        }
        if j >= sup.len() || sup[j].0 > s || e > sup[j].1 {
            return false;
        }
    }
    true
}

/// Classify how sorted, coalesced backing-page ranges `new_r` lie relative to `old_r`.
fn overlap_ranges(new_r: &[(usize, usize)], old_r: &[(usize, usize)], same_va: bool) -> Option<Overlap> {
    if new_r.is_empty() && old_r.is_empty() {
        return same_va.then_some(Overlap::Same);
    }
    if new_r.is_empty() {
        return same_va.then_some(Overlap::Inside);
    }
    if old_r.is_empty() {
        return same_va.then_some(Overlap::Around);
    }
    if new_r.len() == 1 && old_r.len() == 1 {
        let ((ns, ne), (os, oe)) = (new_r[0], old_r[0]);
        let shared = ns < oe && os < ne;
        if !shared && !same_va {
            return None;
        }
        return Some(if (ns, ne) == (os, oe) {
            Overlap::Same
        } else if os <= ns && ne <= oe {
            Overlap::Inside
        } else if ns <= os && oe <= ne {
            Overlap::Around
        } else {
            Overlap::Partial
        });
    }
    if !ranges_intersect(new_r, old_r) && !same_va {
        return None;
    }
    Some(if new_r == old_r {
        Overlap::Same
    } else if ranges_subset(new_r, old_r) {
        Overlap::Inside
    } else if ranges_subset(old_r, new_r) {
        Overlap::Around
    } else {
        Overlap::Partial
    })
}

/// How placement `new`'s pages lie to `old`'s (None: they share no video memory). Placements at
/// one address share their tiles past their own pages too (`vram::Pages::extra_pages`).
fn overlap(new: &Placement, old: &Placement) -> Option<Overlap> {
    if new.backing != old.backing {
        return None;
    }
    overlap_ranges(&new.ranges, &old.ranges, new.va == old.va)
}

/// Whether a newer placement lying `overlap` to an older one supersedes it: a target the title
/// still holds, mapped, on the title's pages (an arena has no tiles to unmap), and on other pages
/// than the newer one (the same pages are one memory under two descriptions, shared as on the
/// console). An older sampled texture is retired by `title_textures` (under a sampled one:
/// `Table::insert`; under a target: `retire_overlapping`).
pub(super) fn supersedes(overlap: Overlap, old_kind: Kind, old_backing: Backing, old_released: bool, old_mapped: bool) -> bool {
    overlap != Overlap::Same && old_kind == Kind::Target && matches!(old_backing, Backing::Pages(_)) && !old_released && old_mapped
}

/// A placement over the pages of an older live one.
#[derive(Clone, Debug)]
pub(super) struct Case {
    pub old: usize,
    pub overlap: Overlap,
    /// (the newer one's, the older one's)
    pub kinds: (Kind, Kind),
    /// placements between them
    pub ago: u64,
    pub ms: u64,
    /// the older one was released by the title and is not gone on the PC yet
    pub released: bool,
    pub old_desc: Desc,
    /// the older one's (address, first page, end of its pages)
    pub old_range: (usize, usize, usize),
    pub old_seq: u64,
    /// the newer one supersedes it
    pub retired: bool,
}

/// the placements are found by the 2 MiB blocks of the title's addresses they cover
const BLOCK_SHIFT: usize = 21;

#[derive(Default)]
struct Registry {
    live: HashMap<usize, Placement>,
    /// block → the placements over it
    blocks: BTreeMap<usize, Vec<usize>>,
    seq: u64,
    /// live unmapped placements the title holds (`superseded_count + pending_by_epoch.len()`)
    unmapped: usize,
    /// exact set of live unmapped placement resource keys (mirrors `unmapped`)
    unmapped_keys: HashSet<usize>,
    /// live superseded placements (`!mapped && !released && !under.is_empty()`): published to `SUPERSEDED`
    superseded_count: usize,
    /// live placements whose remap was refused by `UCL_LOCAL_BUDGET`, ordered by `(pending_epoch, res)`
    /// for O(1) `min_pending_epoch()` and O(pending) `take_pending_remaps()`.
    pending_by_epoch: BTreeSet<(u64, usize)>,
}

/// What a placement found (`Registry::place`).
#[derive(Default)]
struct Placed {
    seq: u64,
    /// with `look`: the older ones on its video memory, oldest first
    cases: Vec<Case>,
    /// the older ones it supersedes
    victims: Vec<usize>,
    /// ones to map again (`Registry::release`)
    remap: Vec<usize>,
}

impl Registry {
    /// The 2 MiB blocks of `p`'s backing ranges and of its address.
    fn blocks_of(p: &Placement) -> Vec<usize> {
        let mut out = Vec::with_capacity(p.ranges.len().max(1) + 1);
        out.push(p.va >> BLOCK_SHIFT);
        for &(s, e) in &p.ranges {
            if e > s {
                out.extend((s >> BLOCK_SHIFT)..=((e - 1) >> BLOCK_SHIFT));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The live placements but `p` itself that share video memory with `p`.
    fn over(&self, res: usize, p: &Placement) -> Vec<(usize, Overlap)> {
        let mut out: Vec<(usize, Overlap)> = Vec::new();
        for b in Self::blocks_of(p) {
            for &o in self.blocks.get(&b).into_iter().flatten() {
                if o == res || out.iter().any(|&(k, _)| k == o) {
                    continue;
                }
                if let Some(ov) = self.live.get(&o).and_then(|old| overlap(p, old)) {
                    out.push((o, ov));
                }
            }
        }
        out
    }

    /// Texture `res` placed; with `look`, the older live ones it shares video memory with, and
    /// with `retire` the ones it supersedes (`supersedes`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, res: usize, va: usize, (start, end): (usize, usize), backing: Backing, kind: Kind, desc: Desc, now: Instant, look: bool, retire: bool) -> Placed {
        let end = end.max(start);
        let ranges = if end > start { vec![(start, end)] } else { Vec::new() };
        self.place_with_ranges(res, va, (start, end), ranges, backing, kind, desc, now, look, retire)
    }

    #[allow(clippy::too_many_arguments)]
    fn place_with_ranges(
        &mut self,
        res: usize,
        va: usize,
        (start, end): (usize, usize),
        ranges: Vec<(usize, usize)>,
        backing: Backing,
        kind: Kind,
        desc: Desc,
        now: Instant,
        look: bool,
        retire: bool,
    ) -> Placed {
        // (an object's address again: the one before went without a word)
        let remap = self.remove(res).unwrap_or_default();
        self.seq += 1;
        let mut p = Placement {
            va,
            start,
            end: end.max(start),
            ranges,
            backing,
            kind,
            seq: self.seq,
            at: now,
            desc,
            released: false,
            mapped: true,
            under: Vec::new(),
            over: Vec::new(),
            pending_epoch: None,
            pending_seq: 0,
            refused_remap_counted: false,
        };
        let found = if look || retire { self.over(res, &p) } else { Vec::new() };
        let mut out = Placed { seq: self.seq, remap, ..Default::default() };
        for &(o, overlap) in &found {
            let Some(old) = self.live.get_mut(&o) else { continue };
            let same_view = p.desc.format != 0 && p.va == old.va && p.desc.same_texels(&old.desc);
            // Treat a pending-remap target like a mapped one for retiring so a newer live
            // placement over its pages supersedes it immediately instead of letting a later
            // reclaim edge alias the stale target back onto the newer placement's pages.
            let was_pending = !old.mapped && !old.released && old.under.is_empty();
            let retired = retire && !same_view && supersedes(overlap, old.kind, old.backing, old.released, old.mapped || was_pending);
            if look {
                out.cases.push(Case {
                    old: o,
                    overlap,
                    kinds: (kind, old.kind),
                    ago: p.seq - old.seq,
                    ms: now.saturating_duration_since(old.at).as_millis() as u64,
                    released: old.released,
                    old_desc: old.desc,
                    old_range: (old.va, old.start, old.end),
                    old_seq: old.seq,
                    retired,
                });
            }
            if retired {
                old.under.push(res);
                p.over.push(o);
                if was_pending {
                    if let Some(ep) = old.pending_epoch.take() {
                        self.pending_by_epoch.remove(&(ep, o));
                    }
                    self.superseded_count += 1;
                } else {
                    old.mapped = false;
                    self.unmapped += 1;
                    self.unmapped_keys.insert(o);
                    self.superseded_count += 1;
                    out.victims.push(o);
                }
            }
        }
        out.cases.sort_by_key(|c| c.old_seq);
        out.victims.sort_by_key(|o| self.live.get(o).map_or(0, |q| q.seq));
        for b in Self::blocks_of(&p) {
            self.blocks.entry(b).or_default().push(res);
        }
        self.live.insert(res, p);
        out
    }

    /// The title released `res`; it stays until it is gone on the PC (`remove`). Returns the older
    /// ones it superseded that are to be mapped again: the title holds them, and no other newer one
    /// it holds lies over other pages of them (those supersede them from now on).
    fn release(&mut self, res: usize) -> Vec<usize> {
        let Some(p) = self.live.get_mut(&res).filter(|p| !p.released) else { return Vec::new() };
        p.released = true;
        if !p.mapped {
            // (its tiles go with it: `vram::forget`)
            self.unmapped -= 1;
            self.unmapped_keys.remove(&res);
            if p.under.is_empty() {
                if let Some(ep) = p.pending_epoch.take() {
                    self.pending_by_epoch.remove(&(ep, res));
                }
            } else {
                self.superseded_count -= 1;
            }
        }
        let (over, under) = (std::mem::take(&mut p.over), std::mem::take(&mut p.under));
        for n in under {
            if let Some(q) = self.live.get_mut(&n) {
                q.over.retain(|&r| r != res);
            }
        }
        let mut remap = Vec::new();
        for o in over {
            let Some(old) = self.live.get_mut(&o) else { continue };
            old.under.retain(|&r| r != res);
            if !old.under.is_empty() || old.released || old.mapped {
                continue;
            }
            let old = old.clone();
            let newer: Vec<usize> = self
                .over(o, &old)
                .into_iter()
                .filter(|&(n, ov)| ov != Overlap::Same && self.live.get(&n).is_some_and(|q| q.seq > old.seq && !q.released))
                .map(|(n, _)| n)
                .collect();
            for n in &newer {
                if let Some(q) = self.live.get_mut(n) {
                    q.over.push(o);
                }
            }
            if let Some(old) = self.live.get_mut(&o) {
                if newer.is_empty() {
                    old.mapped = true;
                    self.unmapped -= 1;
                    self.unmapped_keys.remove(&o);
                    self.superseded_count -= 1;
                    remap.push(o);
                } else {
                    old.under = newer;
                }
            }
        }
        remap
    }

    /// `res` is gone on the PC (None: it was not here); what to map again, as `release`.
    fn remove(&mut self, res: usize) -> Option<Vec<usize>> {
        let remap = self.release(res);
        let p = self.live.remove(&res)?;
        for b in Self::blocks_of(&p) {
            if let Some(v) = self.blocks.get_mut(&b) {
                v.retain(|&r| r != res);
                if v.is_empty() {
                    self.blocks.remove(&b);
                }
            }
        }
        Some(remap)
    }

    /// Refresh the physical-home ranges of live placement `res` after its physical pages were
    /// remapped, re-indexing `blocks` so future placements discover overlaps accurately.
    fn update_ranges(&mut self, res: usize, new_ranges: Vec<(usize, usize)>) {
        let Some(old_blocks) = self.live.get(&res).filter(|p| p.ranges != new_ranges).map(Self::blocks_of) else {
            return;
        };
        for b in old_blocks {
            if let Some(v) = self.blocks.get_mut(&b) {
                v.retain(|&r| r != res);
                if v.is_empty() {
                    self.blocks.remove(&b);
                }
            }
        }
        let new_blocks = {
            let p = self.live.get_mut(&res).unwrap();
            p.ranges = new_ranges;
            Self::blocks_of(p)
        };
        for b in new_blocks {
            self.blocks.entry(b).or_default().push(res);
        }
    }

    /// The title uses unmapped `res` again (either superseded or pending a deferred budget remap):
    /// it is mapped again. A pending-remap target is retried only once `RECLAIM_OPEN_EPOCH`
    /// (`current_epoch`) has moved past the epoch at which its remap was last refused, preventing
    /// per-draw retry storms under `PAGES` while usage stays over budget.
    fn use_again_checked(&mut self, res: usize, current_epoch: u64) -> Option<Vec<usize>> {
        let p = self.live.get_mut(&res).filter(|p| !p.mapped && !p.released)?;
        let was_pending = p.under.is_empty();
        if was_pending && p.pending_epoch.is_some_and(|ep| ep >= current_epoch) {
            return None;
        }
        p.mapped = true;
        let old_ep = p.pending_epoch.take();
        self.unmapped -= 1;
        self.unmapped_keys.remove(&res);
        if was_pending {
            if let Some(ep) = old_ep {
                self.pending_by_epoch.remove(&(ep, res));
            }
        } else {
            self.superseded_count -= 1;
        }
        let under = std::mem::take(&mut p.under);
        for n in &under {
            if let Some(q) = self.live.get_mut(n) {
                q.over.retain(|&r| r != res);
            }
        }
        Some(under)
    }

    #[cfg(test)]
    fn use_again(&mut self, res: usize) -> Vec<usize> {
        self.use_again_checked(res, u64::MAX).unwrap_or_default()
    }

    /// Put `res` back into the unmapped/pending-remap state after `vram::remap_if_unmapped` was
    /// refused by `UCL_LOCAL_BUDGET` at `epoch`. Returns `true` the first time this placement is
    /// refused (for counting distinct refused targets).
    fn mark_remap_pending(&mut self, res: usize, epoch: u64) -> bool {
        let Some(p) = self.live.get_mut(&res).filter(|p| p.mapped && !p.released) else {
            return false;
        };
        debug_assert!(p.under.is_empty());
        p.mapped = false;
        p.pending_epoch = Some(epoch);
        p.pending_seq = self.seq;
        self.unmapped += 1;
        self.unmapped_keys.insert(res);
        self.pending_by_epoch.insert((epoch, res));
        !std::mem::replace(&mut p.refused_remap_counted, true)
    }

    /// Minimum `pending_epoch` among live pending-remap placements (`u64::MAX` when none), in O(1).
    fn min_pending_epoch(&self) -> u64 {
        self.pending_by_epoch.first().map_or(u64::MAX, |&(ep, _)| ep)
    }

    /// Take live placements awaiting a deferred budget remap (`!mapped && !released && under.is_empty()`).
    /// Applies the same newer-live-overlap filter as `release()`: if a newer live placement now
    /// covers other pages of a pending target, converts it from pending to superseded under those
    /// newer placements instead of remapping it back under them.
    fn take_pending_remaps(&mut self) -> Vec<usize> {
        let pending = std::mem::take(&mut self.pending_by_epoch);
        let mut remap = Vec::new();
        for (_, o) in pending {
            let Some(old) = self
                .live
                .get(&o)
                .filter(|p| !p.mapped && !p.released && p.under.is_empty())
                .cloned()
            else {
                continue;
            };
            let newer: Vec<usize> = self
                .over(o, &old)
                .into_iter()
                .filter(|&(n, ov)| ov != Overlap::Same && self.live.get(&n).is_some_and(|q| q.seq > old.pending_seq && !q.released))
                .map(|(n, _)| n)
                .collect();
            if newer.is_empty() {
                if let Some(p) = self.live.get_mut(&o) {
                    p.mapped = true;
                    p.pending_epoch = None;
                    self.unmapped -= 1;
                    self.unmapped_keys.remove(&o);
                    remap.push(o);
                }
            } else {
                for &n in &newer {
                    if let Some(q) = self.live.get_mut(&n) {
                        if !q.over.contains(&o) {
                            q.over.push(o);
                        }
                    }
                }
                if let Some(p) = self.live.get_mut(&o) {
                    p.under = newer;
                    p.pending_epoch = None;
                    self.superseded_count += 1;
                }
            }
        }
        remap
    }

    /// Whether `res` is superseded by a live newer placement (its tiles are to leave the shared
    /// pages). Excludes targets that are merely awaiting a deferred budget remap (`under.is_empty()`).
    fn superseded(&self, res: usize) -> bool {
        self.live.get(&res).is_some_and(|p| !p.mapped && !p.released && !p.under.is_empty())
    }

    /// Whether `res` is live and awaiting a deferred budget remap (`!mapped && !released && under.is_empty()`).
    #[cfg(test)]
    fn remap_pending(&self, res: usize) -> bool {
        self.live.get(&res).is_some_and(|p| !p.mapped && !p.released && p.under.is_empty())
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

/// `UCL_PLACE_CHECK=1`: placements over the pages of live ones logged and counted.
pub(super) fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("UCL_PLACE_CHECK").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: UCL_PLACE_CHECK=1 - placements over the pages of live textures are logged (the first 32) and counted every 2 s");
        }
        on
    })
}

/// `UCL_PLACE_RETIRE` (on; `=0` off): a placement over other pages of a live target supersedes it.
pub(super) fn retire() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("UCL_PLACE_RETIRE").is_ok_and(|v| v.trim() == "0");
        if !on {
            crate::xlog_info!("D3D12.X: UCL_PLACE_RETIRE=0 - a target stays on the pages of a newer placement over it");
        }
        on
    })
}

/// superseded placements the title holds (`Registry::superseded_count`): excludes pending budget
/// remaps so per-draw descriptor table scans (`any_superseded`) stay off while over budget
static SUPERSEDED: AtomicUsize = AtomicUsize::new(0);
/// live placements in `Registry::live`: avoids locking `REGISTRY` when empty
static LIVE_COUNT: AtomicUsize = AtomicUsize::new(0);
/// live placements whose remap was refused by `UCL_LOCAL_BUDGET` (`Registry::pending_by_epoch.len()`): with none, `retry_pending_remaps` takes no lock
static PENDING_REMAPS: AtomicUsize = AtomicUsize::new(0);
/// One publication for the entire early-out predicate. During a pending ->
/// superseded transition, different loads could otherwise see both counts as zero.
static NOTE_USE_FROM_EPOCH: AtomicU64 = AtomicU64::new(u64::MAX);

fn first_note_use_epoch(superseded: usize, min_pending: u64) -> u64 {
    // Superseded always qualifies. A pending remap needs strictly newer reclaim.
    // Saturation permits an extra lookup at MAX, never a missed remap.
    if superseded != 0 { 0 } else { min_pending.saturating_add(1) }
}

const UNMAPPED_SNAP_CAP: usize = 64;
/// Even = consistent published snapshot, odd = write in progress under `REGISTRY`.
static UNMAPPED_SNAP_SEQ: AtomicU64 = AtomicU64::new(0);
/// Published count selects the exact snapshot, overflow filter, or unconditional fallback.
static UNMAPPED_SNAP_LEN: AtomicUsize = AtomicUsize::new(0);
static UNMAPPED_SNAP_KEYS: [AtomicUsize; UNMAPPED_SNAP_CAP] = [const { AtomicUsize::new(0) }; UNMAPPED_SNAP_CAP];

// A 4 KiB blocked Bloom filter for overflow only. Both probes share one atomic
// word. Collisions cost a registry lookup. A miss is useful only in a stable
// publication, with the length checked INSIDE the same seqlock interval.
const FILTER_WORDS: usize = 512;
const FILTER_LIMIT: usize = 8192;
struct UnmappedFilter([AtomicU64; FILTER_WORDS]);
static UNMAPPED_FILTER: UnmappedFilter = UnmappedFilter::new();

impl UnmappedFilter {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; FILTER_WORDS])
    }

    fn probes(key: usize) -> (usize, u64) {
        let h = (key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (((h >> 32) as usize) % FILTER_WORDS, (1u64 << (h >> 58)) | (1u64 << ((h >> 52) & 63)))
    }

    fn publish(&self, keys: &HashSet<usize>) {
        let mut words = [0u64; FILTER_WORDS];
        for &key in keys {
            let (i, mask) = Self::probes(key);
            words[i] |= mask;
        }
        for (dst, &bits) in self.0.iter().zip(&words) {
            dst.store(bits, Ordering::Relaxed);
        }
    }

    fn absent(&self, key: usize, start: u64, seq: &AtomicU64, len: &AtomicUsize) -> bool {
        if start & 1 != 0 || !(UNMAPPED_SNAP_CAP + 1..=FILTER_LIMIT).contains(&len.load(Ordering::Relaxed)) {
            return false;
        }
        let (i, mask) = Self::probes(key);
        if self.0[i].load(Ordering::Relaxed) & mask == mask {
            return false;
        }
        std::sync::atomic::fence(Ordering::Acquire);
        seq.load(Ordering::Acquire) == start
    }
}

fn overflow_definitely_absent(key: usize) -> bool {
    // The first length load only routes the query. A failed probe still runs
    // the original check, including its unresolved-overflow counter.
    UNMAPPED_SNAP_LEN.load(Ordering::Relaxed) > UNMAPPED_SNAP_CAP
        && UNMAPPED_FILTER.absent(key, UNMAPPED_SNAP_SEQ.load(Ordering::Acquire), &UNMAPPED_SNAP_SEQ, &UNMAPPED_SNAP_LEN)
}

static NOTE_USE_FAST_REJECTS: AtomicU64 = AtomicU64::new(0);
static NOTE_USE_LOCK_TAKES: AtomicU64 = AtomicU64::new(0);
static NOTE_USE_LOCK_NS: AtomicU64 = AtomicU64::new(0);
static NOTE_USE_OVERFLOWS: AtomicU64 = AtomicU64::new(0);

/// Cumulative `placements::note_use` lock-free fast-rejects vs mutex acquisitions, ns spent, and snapshot overflows.
pub(super) fn note_use_stats_snapshot() -> (u64, u64, u64, u64) {
    (
        NOTE_USE_FAST_REJECTS.load(Ordering::Relaxed),
        NOTE_USE_LOCK_TAKES.load(Ordering::Relaxed),
        NOTE_USE_LOCK_NS.load(Ordering::Relaxed),
        NOTE_USE_OVERFLOWS.load(Ordering::Relaxed),
    )
}

fn publish_unmapped_snapshot(r: &Registry) {
    debug_assert_eq!(r.unmapped_keys.len(), r.unmapped);
    let seq = UNMAPPED_SNAP_SEQ.load(Ordering::Relaxed);
    debug_assert_eq!(seq & 1, 0);
    UNMAPPED_SNAP_SEQ.store(seq.wrapping_add(1), Ordering::Release);
    std::sync::atomic::fence(Ordering::Release);
    let len = r.unmapped_keys.len();
    UNMAPPED_SNAP_LEN.store(len, Ordering::Relaxed);
    if len <= UNMAPPED_SNAP_CAP {
        for (i, &k) in r.unmapped_keys.iter().enumerate() {
            UNMAPPED_SNAP_KEYS[i].store(k, Ordering::Relaxed);
        }
    } else if len <= FILTER_LIMIT {
        // Equal lengths may still reflect different superseded/pending targets.
        UNMAPPED_FILTER.publish(&r.unmapped_keys);
    }
    UNMAPPED_SNAP_SEQ.store(seq.wrapping_add(2), Ordering::Release);
}

/// Returns `true` strictly when the seqlock snapshot confirms `res` is NOT in `Registry::unmapped_keys`
/// (and snapshot did not overflow). Fails closed (`false`) on concurrent update, overflow, or hit.
fn unmapped_snap_definitely_absent(res: usize) -> bool {
    let s1 = UNMAPPED_SNAP_SEQ.load(Ordering::Acquire);
    if (s1 & 1) != 0 {
        return false;
    }
    let len = UNMAPPED_SNAP_LEN.load(Ordering::Relaxed);
    if len > UNMAPPED_SNAP_CAP {
        NOTE_USE_OVERFLOWS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let mut found = false;
    for slot in &UNMAPPED_SNAP_KEYS[..len] {
        if slot.load(Ordering::Relaxed) == res {
            found = true;
            break;
        }
    }
    std::sync::atomic::fence(Ordering::Acquire);
    let s2 = UNMAPPED_SNAP_SEQ.load(Ordering::Acquire);
    s1 == s2 && !found
}

fn publish_counts(r: &Registry, force_fence: bool) {
    let pending = r.pending_by_epoch.len();
    let first = first_note_use_epoch(r.superseded_count, r.min_pending_epoch());
    debug_assert_eq!(r.unmapped, r.superseded_count + pending);
    publish_unmapped_snapshot(r);
    if NOTE_USE_FROM_EPOCH.load(Ordering::Relaxed) != first {
        NOTE_USE_FROM_EPOCH.store(first, Ordering::Release);
    }
    if SUPERSEDED.load(Ordering::Relaxed) != r.superseded_count {
        SUPERSEDED.store(r.superseded_count, Ordering::Release);
    }
    if LIVE_COUNT.load(Ordering::Relaxed) != r.live.len() {
        LIVE_COUNT.store(r.live.len(), Ordering::Release);
    }
    if force_fence || PENDING_REMAPS.load(Ordering::Relaxed) != pending {
        PENDING_REMAPS.store(pending, Ordering::SeqCst);
    }
}

/// Whether any live target placement currently awaits a deferred budget remap.
pub(super) fn has_pending_remaps() -> bool {
    PENDING_REMAPS.load(Ordering::Acquire) != 0
}

#[cfg(test)]
thread_local! {
    /// One-shot test hook run inside `map_again` right before marking a refused target pending,
    /// used to deterministically exercise the Dekker `RECLAIM_OPEN_EPOCH` inline retry path.
    static TEST_BEFORE_MARK_REMAP_PENDING: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_before_mark_remap_pending(hook: impl FnOnce(usize) + 'static) {
    TEST_BEFORE_MARK_REMAP_PENDING.with(|c| *c.borrow_mut() = Some(Box::new(hook)));
}

/// The counts of the 2 s line: [made, aliases at the same range, over released ones not gone
/// yet, partial (tt, st, ts, ss), one inside the other (tt, st, ts, ss), aliases of a sampled
/// texture over a target, older ones superseded, their tiles taken off the shared pages,
/// superseded ones used again] – tt: a target over a target, st: a sampled texture over a
/// target, ...
static COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
static LAST_LINE: Mutex<Option<Instant>> = Mutex::new(None);

/// The kinds' place in `COUNTS`' groups of four.
fn kinds_index((new, old): (Kind, Kind)) -> usize {
    (new == Kind::Sampled) as usize + 2 * (old == Kind::Sampled) as usize
}

/// The 2 s line of `counts` (`COUNTS`).
fn counts_line(c: &[u64; 15]) -> String {
    let p = c[3] + c[4] + c[5] + c[6];
    let i = c[7] + c[8] + c[9] + c[10];
    format!(
        "D3D12.X: placements (2 s): {} made, {} aliases at the same range ({} sampled over a target), {p} partial overlaps (tt/st/ts/ss {}/{}/{}/{}), {i} one inside the other (tt/st/ts/ss {}/{}/{}/{}), {} over ones the title released (not gone yet); {} older ones superseded, {} retired (off the shared pages), {} used again",
        c[0], c[1], c[11], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[2], c[12], c[13], c[14]
    )
}

/// The full line of a case (the first 32).
fn case_line(res: usize, seq: u64, kind: Kind, desc: &Desc, (va, start, end): (usize, usize, usize), c: &Case) -> String {
    format!(
        "D3D12.X: placement #{seq} ({} {desc}, object {res:#x}) at {va:#x}, pages {start:#x}..{end:#x}, is {} #{} ({} {}, object {:#x}) at {:#x}, pages {:#x}..{:#x}, placed {} placements / {} ms before{}{}",
        kind.word(),
        c.overlap.words(),
        c.old_seq,
        c.kinds.1.word(),
        c.old_desc,
        c.old,
        c.old_range.0,
        c.old_range.1,
        c.old_range.2,
        c.ago,
        c.ms,
        if c.released { ", released by the title (not gone yet)" } else { "" },
        if c.retired { "; it supersedes it" } else { "" }
    )
}

/// The cases of a placement into `COUNTS`, the first 32 logged; the 2 s line when it is due.
fn note(res: usize, seq: u64, kind: Kind, desc: &Desc, range: (usize, usize, usize), cases: &[Case]) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    for c in cases {
        let k = match c.overlap {
            Overlap::Same => 1,
            Overlap::Partial => 3 + kinds_index(c.kinds),
            Overlap::Inside | Overlap::Around => 7 + kinds_index(c.kinds),
        };
        COUNTS[k].fetch_add(1, Ordering::Relaxed);
        if c.overlap == Overlap::Same && c.kinds == (Kind::Sampled, Kind::Target) {
            COUNTS[11].fetch_add(1, Ordering::Relaxed);
        }
        if c.released {
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
        }
        if c.retired {
            COUNTS[12].fetch_add(1, Ordering::Relaxed);
        }
        // (an alias in full only of another kind: a sampled one is uploaded over what the GPU wrote)
        if (c.overlap != Overlap::Same || c.kinds.0 != c.kinds.1) && LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
            crate::xlog_info!("{}", case_line(res, seq, kind, desc, range, c));
        }
    }
    let now = Instant::now();
    let due = {
        let mut last = LAST_LINE.lock().unwrap();
        let due = last.is_some_and(|t| now.duration_since(t).as_secs() >= 2);
        if due || last.is_none() {
            *last = Some(now);
        }
        due
    };
    if due {
        let c: [u64; 15] = std::array::from_fn(|k| COUNTS[k].swap(0, Ordering::Relaxed));
        crate::xlog_info!("{}", counts_line(&c));
    }
}

/// A reference of UCL's own to placement `raw`, one the title holds (its release takes the
/// registry's lock first: `released`). Dropped outside that lock: it may be the last one.
unsafe fn resource(raw: usize) -> Option<ID3D12Resource> {
    let p = raw as *mut c_void;
    ID3D12Resource::from_raw_borrowed(&p).cloned()
}

/// Refresh `Registry`'s indexed physical-home ranges when `vram::remap_if_unmapped_with_ranges`
/// rebound a target onto updated physical homes while the caller already holds `REGISTRY`.
fn apply_remapped_ranges(r: &mut Registry, updated_ranges: Option<(usize, Vec<(usize, usize)>)>) {
    if let Some((placement_key, ranges)) = updated_ranges {
        r.update_ranges(placement_key, ranges);
    }
}

/// The superseded ones of `remap` go back on the shared pages (`vram::remap_if_unmapped_with_ranges`),
/// under the registry's lock: a deferred unmap (`unmap_if_superseded`) is before or after it. On a
/// transient `UCL_LOCAL_BUDGET` refusal, restores the placement to pending-remap so the next
/// `note_use` or post-reclaim edge retries it. Returns `(held, to_drop)` — the taken resource
/// references and any extra `ID3D12Resource` references returned by
/// `vram::remap_if_unmapped_with_ranges` (materialized deferred targets and cancelled
/// `HeldUnmap::res`) — both to drop strictly outside `REGISTRY`.
unsafe fn map_again(r: &mut Registry, remap: &[usize]) -> (Vec<ID3D12Resource>, Vec<ID3D12Resource>) {
    map_again_with(
        r,
        remap,
        |o| resource(o),
        |res, to_drop| super::vram::remap_if_unmapped_with_ranges(res, to_drop),
    )
}

fn map_again_with<R, E>(
    r: &mut Registry,
    remap: &[usize],
    mut acquire: impl FnMut(usize) -> Option<R>,
    mut remap_one: impl FnMut(
        &R,
        &mut Vec<E>,
    ) -> (super::vram::RemapOutcome, Option<(usize, Vec<(usize, usize)>)>),
) -> (Vec<R>, Vec<E>) {
    let epoch_before = super::vram::local_budget_reclaim_open_epoch();
    let mut held = Vec::with_capacity(remap.len());
    let mut to_drop = Vec::new();
    let mut refused = Vec::new();
    for &o in remap {
        let Some(res) = acquire(o) else { continue };
        let (outcome, updated_ranges) = remap_one(&res, &mut to_drop);
        apply_remapped_ranges(r, updated_ranges);
        if outcome == super::vram::RemapOutcome::RefusedBudget {
            #[cfg(test)]
            if let Some(hook) = TEST_BEFORE_MARK_REMAP_PENDING.with(|c| c.borrow_mut().take()) {
                hook(o);
            }
            if r.mark_remap_pending(o, epoch_before) {
                super::vram::note_local_budget_remap_refused_target();
            }
            refused.push((o, held.len()));
        }
        held.push(res);
    }
    publish_counts(r, !refused.is_empty());
    // If `ucl-local-reclaim` opened the budget before we published `PENDING_REMAPS` (Dekker pair
    // with `RECLAIM_OPEN_EPOCH`), run one bounded inline retry pass so the wakeup cannot be missed.
    let epoch_now = super::vram::local_budget_reclaim_open_epoch();
    if !refused.is_empty() && epoch_now != epoch_before {
        for (o, idx) in refused {
            if r.use_again_checked(o, epoch_now).is_some() {
                let (outcome, updated_ranges) = remap_one(&held[idx], &mut to_drop);
                apply_remapped_ranges(r, updated_ranges);
                if outcome == super::vram::RemapOutcome::RefusedBudget {
                    let _ = r.mark_remap_pending(o, epoch_now);
                }
            }
        }
        publish_counts(r, false);
    }
    (held, to_drop)
}

fn backing_ranges(raw_first: usize, (start, end): (usize, usize), backing: Backing) -> Vec<(usize, usize)> {
    let end = end.max(start);
    if end == start {
        return Vec::new();
    }
    if matches!(backing, Backing::Pages(_)) && super::vram::alias_invalidate_enabled() {
        const PAGE: usize = 0x1_0000;
        let count = (end - start).div_ceil(PAGE);
        let homes = crate::hle::kernelx::resolve_title_page_homes_for(raw_first, start, count);
        return super::vram::coalesce_page_ranges(&homes);
    }
    vec![(start, end)]
}

/// Texture `res` placed at title address `va` on `pages` (`[start, end)`: its own title pages),
/// its tiles mapped. Returns the older targets it supersedes: their tiles are to leave the shared
/// pages once the queues are past the work submitted before (`late_release::hold_unmap`).
pub(super) fn placed(res: usize, va: usize, pages: (usize, usize), backing: Backing, kind: Kind, desc: &D3D12_RESOURCE_DESC) -> Vec<ID3D12Resource> {
    placed_with_raw(res, pages.0, va, pages, backing, kind, desc)
}

/// Like `placed`, preserving the original un-canonicalized first page `raw_first` so GPU-view
/// page mappings (`CopyPageMappingsBatchX`) resolve to their physical-page homes.
pub(super) fn placed_with_raw(
    res: usize,
    raw_first: usize,
    va: usize,
    pages: (usize, usize),
    backing: Backing,
    kind: Kind,
    desc: &D3D12_RESOURCE_DESC,
) -> Vec<ID3D12Resource> {
    let (look, retire) = (check(), retire());
    let desc = Desc::of(desc);
    // Resolve physical-home intervals BEFORE locking `REGISTRY` so `REGISTRY` never nests `AWAY`.
    let ranges = backing_ranges(raw_first, pages, backing);
    let (out, victims, held, to_drop) = {
        let mut g = super::texture_cost::within(super::texture_cost::Part::OtherWait, || REGISTRY.lock().unwrap());
        let r = g.get_or_insert_with(Registry::default);
        let out = r.place_with_ranges(res, va, pages, ranges, backing, kind, desc, Instant::now(), look, retire);
        let victims: Vec<ID3D12Resource> = out.victims.iter().filter_map(|&o| unsafe { resource(o) }).collect();
        let (held, to_drop) = unsafe { map_again(r, &out.remap) };
        (out, victims, held, to_drop)
    };
    for res in &held {
        unsafe { super::vram::bind_overlapping_lazy_sampled_for_resource(res) };
    }
    drop(to_drop);
    drop(held);
    if look {
        note(res, out.seq, kind, &desc, (va, pages.0, pages.1.max(pages.0)), &out.cases);
    }
    victims
}

/// Update the coalesced physical-page home ranges of live placement `res` after `vram::Pages`
/// rebinds it for a physical-page remap. Called outside `PAGES`.
pub(super) fn update_physical_ranges(res: usize, ranges: Vec<(usize, usize)>) {
    if let Some(r) = REGISTRY.lock().unwrap().as_mut() {
        r.update_ranges(res, ranges);
    }
}

/// What `f` does to the registry, and the ones it says to map again mapped again.
fn settle(f: impl FnOnce(&mut Registry) -> Vec<usize>) {
    let (held, to_drop) = settle_with(
        f,
        |o| unsafe { resource(o) },
        |res, to_drop| unsafe { super::vram::remap_if_unmapped_with_ranges(res, to_drop) },
    );
    for res in &held {
        unsafe { super::vram::bind_overlapping_lazy_sampled_for_resource(res) };
    }
    drop(to_drop);
    drop(held);
}

fn settle_with<R, E>(
    f: impl FnOnce(&mut Registry) -> Vec<usize>,
    acquire: impl FnMut(usize) -> Option<R>,
    remap_one: impl FnMut(
        &R,
        &mut Vec<E>,
    ) -> (super::vram::RemapOutcome, Option<(usize, Vec<(usize, usize)>)>),
) -> (Vec<R>, Vec<E>) {
    let mut g = REGISTRY.lock().unwrap();
    let Some(r) = g.as_mut() else { return (Vec::new(), Vec::new()) };
    let remap = f(r);
    map_again_with(r, &remap, acquire, remap_one)
}

/// Retry any live targets whose earlier `remap_if_unmapped` was refused by `UCL_LOCAL_BUDGET`.
/// Called from `ucl-local-reclaim` after local usage drops below the budget ceiling (holding zero
/// UCL locks -> takes `REGISTRY -> PAGES`, the standard lock order).
pub(super) fn retry_pending_remaps() {
    if PENDING_REMAPS.load(Ordering::SeqCst) == 0 {
        return;
    }
    settle(|r| r.take_pending_remaps());
}

/// The title released placed texture `res` (`vram::forget`, after its pages went idle): the
/// older targets only it superseded go back on the shared pages.
pub(super) fn released(res: usize) {
    settle(|r| r.release(res));
}

/// Resource `res` is gone on the PC (or goes now).
pub(super) fn gone(res: usize) {
    settle(|r| r.remove(res).unwrap_or_default());
}

/// A superseded target's tiles leave the shared pages (`late_release::hold_unmap`, the queues
/// past the work submitted before) – unless the title used it again in the meantime, released
/// it, or released the newer ones over it.
pub(super) unsafe fn unmap_if_superseded(res: &ID3D12Resource) {
    unmap_if_superseded_with(res.as_raw() as usize, || super::vram::unmap_superseded_target(res));
}

/// Core lock/drop discipline for [`unmap_if_superseded`]: holds `REGISTRY` across `unmap` so
/// concurrent `note_use` / `released` calls serialize against it, then unlocks `REGISTRY` before
/// dropping any returned resources (`Vec<ID3D12Resource>` in production) so a final COM `Release`
/// re-entering `placements::released` / `placements::gone` cannot self-deadlock.
fn unmap_if_superseded_with<T>(raw: usize, unmap: impl FnOnce() -> T) {
    let to_drop = {
        let g = REGISTRY.lock().unwrap();
        if g.as_ref().is_some_and(|r| r.superseded(raw)) {
            let released = unmap();
            COUNTS[13].fetch_add(1, Ordering::Relaxed);
            Some(released)
        } else {
            None
        }
    };
    drop(to_drop);
}

/// Whether `res` is a live placement here: for a test.
#[cfg(test)]
pub(super) fn is_live(res: usize) -> bool {
    REGISTRY.lock().unwrap().as_ref().is_some_and(|r| r.live.contains_key(&res))
}

#[cfg(test)]
pub(super) fn register_for_test(res: usize, va: usize) -> bool {
    let mut g = REGISTRY.lock().unwrap();
    let r = g.get_or_insert_with(Registry::default);
    let existed = r.live.contains_key(&res);
    if !existed {
        r.place(
            res,
            va,
            (va, va + 0x10_0000),
            Backing::Pages(0x5EED_0001),
            Kind::Target,
            Desc::default(),
            Instant::now(),
            false,
            true,
        );
        publish_counts(r, false);
    }
    existed
}

#[cfg(test)]
pub(super) fn unregister_for_test(res: usize, existed: bool) {
    if existed {
        return;
    }
    let mut g = REGISTRY.lock().unwrap();
    if let Some(r) = g.as_mut() {
        let _ = r.remove(res);
        publish_counts(r, false);
    }
}

/// Keep only resources currently tracked as live placements in `REGISTRY`.
/// Fast-paths out lock-free when `LIVE_COUNT == 0`.
pub(super) fn retain_live(resources: &mut Vec<usize>) {
    if resources.is_empty() {
        return;
    }
    if LIVE_COUNT.load(Ordering::Acquire) == 0 {
        resources.clear();
        return;
    }
    let g = REGISTRY.lock().unwrap();
    if let Some(r) = g.as_ref() {
        resources.retain(|res| r.live.contains_key(res));
    } else {
        resources.clear();
    }
}

/// Whether live placement `res` is superseded.
pub(super) fn is_superseded(res: usize) -> bool {
    REGISTRY.lock().unwrap().as_ref().is_some_and(|r| r.superseded(res))
}

/// Whether live placement `res` is awaiting a deferred budget remap: for a test.
#[cfg(test)]
pub(super) fn is_remap_pending(res: usize) -> bool {
    REGISTRY.lock().unwrap().as_ref().is_some_and(|r| r.remap_pending(res))
}

/// Current indexed physical-home ranges of live placement `res`: for a test.
#[cfg(test)]
pub(super) fn physical_ranges_of_for_test(res: usize) -> Option<Vec<(usize, usize)>> {
    REGISTRY.lock().unwrap().as_ref()?.live.get(&res).map(|p| p.ranges.clone())
}

/// Whether any live target is currently superseded (`SUPERSEDED != 0`).
pub(super) fn any_superseded() -> bool {
    SUPERSEDED.load(Ordering::Acquire) != 0
}

// Count only the diagnostic rejections locally. Every resource, including a
// repeated name, still consults the current epoch and snapshot in slot order.
#[derive(Default)]
pub(super) struct TableUses(u64);

impl TableUses {
    #[inline]
    pub(super) fn note(&mut self, res: usize) {
        self.0 += note_use_rejected(res) as u64;
    }
}

impl Drop for TableUses {
    #[inline]
    fn drop(&mut self) {
        if self.0 != 0 {
            NOTE_USE_FAST_REJECTS.fetch_add(self.0, Ordering::Relaxed);
        }
    }
}

/// The title uses `res` (a barrier, a copy, or a descriptor table): a superseded or pending-remap
/// target goes back on the shared pages – on the console the title may use both over one memory
/// when it knows they share it. Logged once for each pair (the first 64). The work recorded now
/// waits for the mapping (`vram::before_execute` at its submit).
pub(super) fn note_use(res: usize) {
    if note_use_rejected(res) {
        NOTE_USE_FAST_REJECTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// `note_use`, and whether `res` was superseded until now.
pub(super) fn note_use_again(res: usize) -> bool {
    res != 0 && !surely_mapped(res) && note_use_registered(res, super::vram::local_budget_reclaim_open_epoch())
}

#[inline]
fn surely_mapped(res: usize) -> bool {
    let first = NOTE_USE_FROM_EPOCH.load(Ordering::Acquire);
    super::vram::local_budget_reclaim_open_epoch() < first || overflow_definitely_absent(res) || unmapped_snap_definitely_absent(res)
}

#[inline]
fn note_use_rejected(res: usize) -> bool {
    if res == 0 {
        return false;
    }
    let first = NOTE_USE_FROM_EPOCH.load(Ordering::Acquire);
    let current_epoch = super::vram::local_budget_reclaim_open_epoch();
    if current_epoch < first || overflow_definitely_absent(res) || unmapped_snap_definitely_absent(res) {
        return true;
    }
    note_use_registered(res, current_epoch);
    false
}

fn note_use_registered(res: usize, current_epoch: u64) -> bool {
    let t0 = Instant::now();
    static LOGGED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
    let (again, held, to_drop) = {
        let mut g = REGISTRY.lock().unwrap();
        let Some(r) = g.as_mut() else {
            NOTE_USE_LOCK_TAKES.fetch_add(1, Ordering::Relaxed);
            NOTE_USE_LOCK_NS.fetch_add(t0.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
            return false;
        };
        let Some(under) = r.use_again_checked(res, current_epoch) else {
            NOTE_USE_LOCK_TAKES.fetch_add(1, Ordering::Relaxed);
            NOTE_USE_LOCK_NS.fetch_add(t0.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
            return false;
        };
        if !under.is_empty() {
            COUNTS[14].fetch_add(1, Ordering::Relaxed);
            if let Some(old) = r.live.get(&res) {
                for n in &under {
                    let Some(new) = r.live.get(n) else { continue };
                    let mut seen = LOGGED.lock().unwrap();
                    let seen = seen.get_or_insert_with(Default::default);
                    if seen.len() < 64 && seen.insert((old.seq, new.seq)) {
                        crate::xlog_info!(
                            "D3D12.X: a superseded texture is used again: #{} ({} {}, object {res:#x}) at {:#x}, pages {:#x}..{:#x}, under #{} ({} {}, object {n:#x}) at {:#x}, pages {:#x}..{:#x}, placed {} placements later; it goes back on the shared pages",
                            old.seq, old.kind.word(), old.desc, old.va, old.start, old.end, new.seq, new.kind.word(), new.desc, new.va, new.start, new.end, new.seq - old.seq
                        );
                    }
                }
            }
        }
        let (held, to_drop) = unsafe { map_again(r, &[res]) };
        (!under.is_empty(), held, to_drop)
    };
    NOTE_USE_LOCK_TAKES.fetch_add(1, Ordering::Relaxed);
    NOTE_USE_LOCK_NS.fetch_add(t0.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
    for res in &held {
        unsafe { super::vram::bind_overlapping_lazy_sampled_for_resource(res) };
    }
    drop(to_drop);
    drop(held);
    again
}

/// Non-blocking O(1) lookup of a live placement's canonical `(va, bytes)` range in `REGISTRY`.
/// Returns `None` on lock contention (so callers fail closed) and `Some(None)` if absent.
pub(super) fn try_placement_va(res: usize) -> Option<Option<(usize, usize)>> {
    if res == 0 {
        return Some(None);
    }
    let g = REGISTRY.try_lock().ok()?;
    let Some(r) = g.as_ref() else {
        return Some(None);
    };
    let found = r.live.get(&res).map(|p| {
        let len = p.end.saturating_sub(p.va).max(1);
        (p.va, len)
    });
    Some(found)
}

/// Non-blocking O(blocks) check whether any live placed VRAM texture/target in `REGISTRY`
/// overlaps `[va, va + len)`. Returns `None` on lock contention so callers conservatively fall back.
pub(super) fn try_any_placement_overlaps_va(va: usize, len: usize) -> Option<bool> {
    try_any_other_placement_overlaps_va(va, len, 0, 0)
}

/// Non-blocking O(blocks) check whether any live placed VRAM texture/target in `REGISTRY` other
/// than `exclude1` / `exclude2` overlaps `[va, va + len)`. Returns `None` on lock contention so
/// callers fail closed.
pub(super) fn try_any_other_placement_overlaps_va(
    va: usize,
    len: usize,
    exclude1: usize,
    exclude2: usize,
) -> Option<bool> {
    if len == 0 {
        return Some(false);
    }
    let end = va.saturating_add(len);
    let g = REGISTRY.try_lock().ok()?;
    let Some(r) = g.as_ref() else {
        return Some(false);
    };
    let last = end.saturating_sub(1);
    for b in (va >> BLOCK_SHIFT)..=(last >> BLOCK_SHIFT) {
        for &o in r.blocks.get(&b).into_iter().flatten() {
            if (exclude1 != 0 && o == exclude1) || (exclude2 != 0 && o == exclude2) {
                continue;
            }
            if let Some(p) = r.live.get(&o) {
                if p.ranges.iter().any(|&(s, e)| s < end && va < e)
                    || (p.va < end && p.end.max(p.va) > va)
                {
                    return Some(true);
                }
            }
        }
    }
    Some(false)
}

#[cfg(test)]
mod tests;
