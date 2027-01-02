//! Uploads of the title's textures: what of them changed, and only that.
//!
//! A title writes its textures piece by piece – a streamed one arrives 64 KiB at a time, a video
//! plane or a glyph cache changes in places – and every submit in between wants what is there.
//! Uploading the whole texture each time sent a retail title's textures up many times over. Here
//! the written pages are compared with what they held (`changed`), the blocks of the levels those
//! bytes are (`tiling::Chain::parts`) are detiled by the standing workers straight into a mapped
//! upload buffer, and one list copies them in. Lists and buffers are kept: making them waits for
//! the video memory manager, and releasing them asked every queue how far it is.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::gpu::tiling::Rect;
use crate::hle::xg;

const PAGE: usize = 0x1000;
/// what a worker reads at a time
const READ: usize = 64 << 10;
/// Maximum contiguous dirty page span coalesced for one `changed()` compare read without `PageMap`.
const COMPARE_READ: usize = 128 << 10;
/// Maximum `PageMap` copy buffer kept in `SCRATCH` before falling back to transient heap allocation.
const PAGE_MAP_SCRATCH_MAX: usize = 256 << 10;
/// uploads of fewer bytes stay on the calling thread
const SHARE_FROM: u64 = 192 << 10;
/// Minimum total compared bytes (across >= 2 read groups) to engage worker cores during `changed()`.
const COMPARE_SHARE_FROM: usize = 64 << 10;

/// A texture to upload, or parts of it.
pub(super) struct Item {
    pub res: ID3D12Resource,
    /// where its bytes are
    pub src: usize,
    pub tex: Arc<xg::Texture>,
    /// the states it is in and is left in: one for every subresource, or one for each
    pub states: Vec<D3D12_RESOURCE_STATES>,
    /// the bytes of it that changed (from, to; sorted and disjoint); None: all of it
    pub changed: Option<Vec<(usize, usize)>>,
    /// where it is kept what its pages held
    pub known: Option<Known>,
    /// where its pages are read, for a texture in a GPU view whose pages the title mapped
    pub pages: Option<Arc<PageMap>>,
    /// bitmask of mip levels backed by private pool pages for lazy-level textures (`None`: all
    /// levels writable). Levels with bit 0 are skipped in `plan_item` so unmapped / shared-zero
    /// tiles are never copied into and zero mips consume zero staging bandwidth.
    pub mapped_levels: Option<u64>,
    /// Optional explicit subresource filter (`None`: all mapped subresources). Used by submit-time
    /// owed-subresource initialization so non-owed GPU-written subresources are neither
    /// transitioned nor overwritten.
    pub subresource_filter: Option<Vec<u32>>,
}

// ---------------------------------------------------------------------------------------
// what changed
// ---------------------------------------------------------------------------------------

/// A hash of `b` for "the same bytes as before" (four lanes of multiply-rotate over 8-byte words:
/// gigabytes a second; not for anything adversarial), never 0.
#[inline]
pub(super) fn content_hash(b: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let (mut h0, mut h1, mut h2, mut h3) = (K, K.rotate_left(17), K.rotate_left(31), K.rotate_left(47));
    let mut ptr = b.as_ptr();
    let mut rem = b.len();
    // SAFETY: `ptr` is valid for reading `rem` bytes; unaligned `[u64; 4]` reads remain within `b`.
    unsafe {
        while rem >= 64 {
            let a = ptr.cast::<[u64; 4]>().read_unaligned();
            let c = ptr.add(32).cast::<[u64; 4]>().read_unaligned();
            h0 = (h0 ^ u64::from_le(a[0])).wrapping_mul(K).rotate_left(29);
            h1 = (h1 ^ u64::from_le(a[1])).wrapping_mul(K).rotate_left(29);
            h2 = (h2 ^ u64::from_le(a[2])).wrapping_mul(K).rotate_left(29);
            h3 = (h3 ^ u64::from_le(a[3])).wrapping_mul(K).rotate_left(29);
            h0 = (h0 ^ u64::from_le(c[0])).wrapping_mul(K).rotate_left(29);
            h1 = (h1 ^ u64::from_le(c[1])).wrapping_mul(K).rotate_left(29);
            h2 = (h2 ^ u64::from_le(c[2])).wrapping_mul(K).rotate_left(29);
            h3 = (h3 ^ u64::from_le(c[3])).wrapping_mul(K).rotate_left(29);
            ptr = ptr.add(64);
            rem -= 64;
        }
        if rem >= 32 {
            let a = ptr.cast::<[u64; 4]>().read_unaligned();
            h0 = (h0 ^ u64::from_le(a[0])).wrapping_mul(K).rotate_left(29);
            h1 = (h1 ^ u64::from_le(a[1])).wrapping_mul(K).rotate_left(29);
            h2 = (h2 ^ u64::from_le(a[2])).wrapping_mul(K).rotate_left(29);
            h3 = (h3 ^ u64::from_le(a[3])).wrapping_mul(K).rotate_left(29);
            ptr = ptr.add(32);
            rem -= 32;
        }
    }
    let mut tail = b.len() as u64;
    // SAFETY: `(ptr, rem)` covers the remaining `< 32` bytes of `b`.
    let rem_slice = unsafe { std::slice::from_raw_parts(ptr, rem) };
    for (k, &x) in rem_slice.iter().enumerate() {
        tail = (tail ^ ((x as u64) << (8 * (k % 8)))).wrapping_mul(K).rotate_left(23);
    }
    let mut acc = (tail ^ h0).wrapping_mul(K).rotate_left(27);
    acc = (acc ^ h1).wrapping_mul(K).rotate_left(27);
    acc = (acc ^ h2).wrapping_mul(K).rotate_left(27);
    acc = (acc ^ h3).wrapping_mul(K).rotate_left(27);
    acc.max(1)
}

/// What a texture's pages held when they were last looked at.
#[derive(Default)]
pub(super) struct Pages {
    /// the hash of each page's bytes that are the texture's (0: not known, the next write there
    /// goes up). Empty: what the PC texture holds is not known at all, its next upload is of all
    /// of it
    hashes: Vec<u64>,
    /// counts the times that was forgotten: a comparison going on then is not kept
    forgotten: u64,
    /// the last upload on each queue that may not have run yet
    last: Vec<Sent>,
    /// what goes up again, and the uploads it has to come behind (`sent`)
    again: Option<(Change, Vec<Sent>)>,
    /// of a texture that went up with levels left out, which have no memory: up to which change of
    /// the title's memory (`memory_changes::now`) the above holds, and where its pages were then
    /// (`moved`)
    looked: Option<(u64, Option<Arc<PageMap>>)>,
}

/// Where an upload went: the queue, the fence of that queue's uploads and the value behind it.
#[derive(Clone)]
pub(super) struct Sent {
    pub queue: usize,
    pub fence: ID3D12Fence,
    pub value: u64,
}

impl Sent {
    fn done(&self) -> bool {
        unsafe { super::real::fence_completed(&self.fence) >= self.value }
    }

    /// The same queue's (of queues that went, `forget_queue`: the same fence's)
    fn same_queue(&self, o: &Sent) -> bool {
        self.queue == o.queue && (self.queue != GONE_QUEUE || self.fence == o.fence)
    }
}

pub(super) type Known = Arc<Mutex<Pages>>;

/// The pages `[src, src + size)` lies on.
fn pages_of(src: usize, size: usize) -> usize {
    ((src + size).div_ceil(PAGE) * PAGE - src / PAGE * PAGE) / PAGE
}

/// All of a texture is about to go up from `size` bytes at `src`: from here on writes there are
/// compared page by page.
pub(super) fn all_sent(known: &Known, src: usize, size: usize) {
    let mut k = known.lock().unwrap();
    k.hashes.clear();
    k.hashes.resize(pages_of(src, size), 0);
    k.again = None;
}

/// All of a texture's `size` bytes at `src` were just found to be zeros and nothing went up (a
/// deferred texture stays on its placeholder, which reads zeros): from here on its written pages
/// are compared against zeros, so a look reads only those, and only a non-zero byte in one of them
/// makes it due again. (`unknown` would make every later write anywhere on it read all of it again.)
pub(super) fn all_zero(known: &Known, src: usize, size: usize) {
    let hashes = (0..pages_of(src, size)).map(|k| zero_hash(src, size, k)).collect();
    let mut k = known.lock().unwrap();
    k.hashes = hashes;
    k.again = None;
}

/// Exact `content_hash` of a full zero-filled `PAGE` (4 KiB).
#[inline]
fn whole_zero_hash() -> u64 {
    static WHOLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static ZEROS: [u8; PAGE] = [0; PAGE];
    *WHOLE.get_or_init(|| content_hash(&ZEROS))
}

/// The hash page `k` of a texture of `size` bytes at `src` has while its bytes are zeros.
fn zero_hash(src: usize, size: usize, k: usize) -> u64 {
    static ZEROS: [u8; PAGE] = [0; PAGE];
    let p = src / PAGE * PAGE + k * PAGE;
    let n = (p + PAGE).min(src + size) - p.max(src);
    if n == PAGE { whole_zero_hash() } else { content_hash(&ZEROS[..n]) }
}

/// The pages of `part` (from, to) of a texture of `size` bytes at `src`: those with any byte of it,
/// and those whose bytes of the texture all lie in it.
fn pages_in(src: usize, size: usize, part: (usize, usize)) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let off = src % PAGE;
    let (from, to) = (part.0.min(size), part.1.min(size));
    if from >= to {
        return (0..0, 0..0);
    }
    let any = (off + from) / PAGE..(off + to).div_ceil(PAGE);
    let first = if from == 0 { 0 } else { (off + from).div_ceil(PAGE) };
    let last = if to == size { any.end } else { (off + to) / PAGE };
    (any, first..last.max(first))
}

/// `part` (from, to) of a texture does not go up with the rest of it: its PC texture has no memory
/// there and reads as zeros. With `zeros` it was just found to be zeros, and what is written there
/// from here on is compared with that; without, its next write goes up whatever it is.
pub(super) fn left_out(known: &Known, src: usize, size: usize, part: (usize, usize), zeros: bool) {
    let mut k = known.lock().unwrap();
    if k.hashes.len() != pages_of(src, size) {
        return;
    }
    let (any, whole) = pages_in(src, size, part);
    for p in any {
        // (a page shared with what does go up holds more than these zeros)
        k.hashes[p] = if zeros && whole.contains(&p) { zero_hash(src, size, p) } else { 0 };
    }
}

/// Whether `part` (from, to) of a texture held zeros when it was last looked at, as far as its
/// written pages tell.
pub(super) fn held_zeros(known: &Known, src: usize, size: usize, part: (usize, usize)) -> bool {
    let k = known.lock().unwrap();
    k.hashes.len() == pages_of(src, size) && pages_in(src, size, part).0.into_iter().all(|p| k.hashes[p] == zero_hash(src, size, p))
}

/// Nothing is known about what the PC texture holds: its next upload is of all of it.
pub(super) fn forget(known: &Known) {
    unknown(known);
    known.lock().unwrap().again = None;
}

/// What a texture's memory holds from here on is not taken for what the PC texture holds (an
/// upload going on keeps nothing it reads): its next write sends all of it. What is to go up
/// again stays.
pub(super) fn unknown(known: &Known) {
    let mut k = known.lock().unwrap();
    k.hashes.clear();
    k.forgotten += 1;
    k.looked = None;
}

/// The GPU writes the texture from here on, and no look compares its memory until that is over. Of
/// one with levels left out nothing is known then: its next write sends all of it.
pub(super) fn gpu_writes(known: &Known) {
    if known.lock().unwrap().looked.is_some() {
        unknown(known);
    }
}

/// What the pages hold of `parts` (from, to; None: of all of it) of a texture at `src` says nothing
/// about its PC texture from here on: what is written there goes up whatever it is.
pub(super) fn not_known(known: &Known, src: usize, parts: Option<&[(usize, usize)]>) {
    let mut k = known.lock().unwrap();
    if k.hashes.is_empty() {
        // (nothing is known, or a look has them now: it keeps nothing)
        k.forgotten += 1;
        return;
    }
    let n = k.hashes.len();
    for &(from, to) in parts.unwrap_or(&[(0, usize::MAX >> 1)]).iter().filter(|p| p.0 < p.1) {
        let off = src % PAGE;
        k.hashes[((off + from) / PAGE).min(n)..(off + to).div_ceil(PAGE).min(n)].fill(0);
    }
}

/// The title's memory under a texture was looked at, `at` being `memory_changes::now` from before
/// that. With levels `left_out`, `moved` tells from here on what became of it.
pub(super) fn looked_at(known: &Known, at: u64, pages: &Option<Arc<PageMap>>, left_out: bool) {
    known.lock().unwrap().looked = left_out.then(|| (at, pages.clone()));
}

/// What of a texture (`size` bytes at `src`, its pages where `pages` says) may hold other bytes
/// since it was last looked at though nobody wrote them: other pages are mapped there, or none.
/// That goes up with no comparison, and what it held is not known any more. `now`:
/// `memory_changes::now` from before its bytes are read. (Nothing for one without levels left out.)
pub(super) fn moved(known: &Known, src: usize, size: usize, pages: &Option<Arc<PageMap>>, now: u64) -> Change {
    let Some((then, before)) = known.lock().unwrap().looked.as_mut().map(|l| std::mem::replace(l, (now, pages.clone()))) else { return Change::None };
    let after = crate::hle::kernelx::memory_changes::after;
    let parts = match (pages.as_deref(), before.as_deref()) {
        (None, None) => after(then, src, src + size).map(|p| p.into_iter().map(|(a, b)| (a - src, b - src)).collect::<Vec<_>>()),
        (Some(m), Some(old)) => m.moved(old, src, size, |from, to| after(then, from, to)),
        _ => None,
    };
    match parts {
        None => {
            unknown(known);
            Change::All
        }
        Some(p) if p.is_empty() => Change::None,
        Some(p) => {
            not_known(known, src, Some(&p));
            join(Change::Parts(Vec::new()), Change::Parts(p))
        }
    }
}

/// `parts` of a texture at `src` (from, to) are not what its PC texture holds (a mapping changed
/// under them): they go up again with its next upload, with no comparison (`take_again`).
pub(super) fn stale(known: &Known, src: usize, parts: Vec<(usize, usize)>) {
    not_known(known, src, Some(&parts));
    // (sorted and joined)
    let parts = join(Change::Parts(Vec::new()), Change::Parts(parts));
    let mut k = known.lock().unwrap();
    k.again = Some(match k.again.take() {
        Some((c, behind)) => (join(c, parts), behind),
        None => (parts, Vec::new()),
    });
}

/// `changed` of a texture (None: all of it) went up on `to`. An older upload of the texture on
/// another queue that has not run yet (and that `to`'s queue has not waited for: `waited`) can land
/// over it: it goes up again, behind that one (`take_again`). True when there is such a thing.
pub(super) fn sent(known: &Known, changed: Option<&[(usize, usize)]>, to: &Sent, waited: usize) -> bool {
    let mut k = known.lock().unwrap();
    k.last.retain(|s| !s.done());
    let behind: Vec<Sent> = k.last.iter().filter(|s| s.queue != to.queue && s.queue != waited).cloned().collect();
    k.last.retain(|s| s.queue != to.queue);
    k.last.push(to.clone());
    if !behind.is_empty() {
        let mut change = changed.map_or(Change::All, |c| Change::Parts(c.to_vec()));
        let mut all = behind;
        if let Some((c, b)) = k.again.take() {
            change = join(c, change);
            // (the newest of each queue)
            all.extend(b.into_iter().filter(|o| !all.iter().any(|s| s.same_queue(o))).collect::<Vec<_>>());
        }
        k.again = Some((change, all));
    }
    k.again.is_some()
}

/// Uploads of `old` that may not have run yet can land over those of `new`, a texture over the same
/// video memory.
pub(super) fn inherit(new: &Known, old: &Known) {
    let unfinished: Vec<Sent> = old.lock().unwrap().last.iter().filter(|s| !s.done()).cloned().collect();
    let mut k = new.lock().unwrap();
    for s in unfinished {
        match k.last.iter_mut().find(|o| o.same_queue(&s)) {
            Some(o) => {
                if s.value > o.value {
                    *o = s;
                }
            }
            None => k.last.push(s),
        }
    }
}

/// The queue of the uploads of a queue that went (`forget_queue`): no queue made later is it, so
/// only their fences say when they have run.
const GONE_QUEUE: usize = usize::MAX;

/// Title queue `queue` went (`title_textures::forget_queue`): a queue made later at its address is
/// not taken for it. Its uploads that may not have run yet stay, under no queue's name, until their
/// fence passes (`sent`, `take_again`).
pub(super) fn forget_queue(known: &Known, queue: usize) {
    let mut k = known.lock().unwrap();
    let Pages { last, again, .. } = &mut *k;
    for s in last.iter_mut().chain(again.iter_mut().flat_map(|(_, behind)| behind.iter_mut())).filter(|s| s.queue == queue) {
        s.queue = GONE_QUEUE;
    }
}

/// What a texture has to send again.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Again {
    Nothing,
    /// an upload it has to come behind has not run yet, and is on another queue
    NotYet,
    Now(Change),
}

/// What of a texture goes up again with an upload on `queue`, which has waited for `waited`'s.
pub(super) fn take_again(known: &Known, queue: usize, waited: usize) -> Again {
    let mut k = known.lock().unwrap();
    match k.again.take() {
        None => Again::Nothing,
        Some((c, behind)) if behind.iter().all(|s| s.queue == queue || s.queue == waited || s.done()) => Again::Now(c),
        later => {
            k.again = later;
            Again::NotYet
        }
    }
}

/// Both of two changes.
pub(super) fn join(a: Change, b: Change) -> Change {
    match (a, b) {
        (Change::All, _) | (_, Change::All) => Change::All,
        (Change::None, c) | (c, Change::None) => c,
        (Change::Parts(mut a), Change::Parts(b)) => {
            a.extend(b);
            a.sort_unstable();
            let mut out: Vec<(usize, usize)> = Vec::with_capacity(a.len());
            for (from, to) in a {
                match out.last_mut() {
                    Some(l) if l.1 >= from => l.1 = l.1.max(to),
                    _ => out.push((from, to)),
                }
            }
            Change::Parts(out)
        }
    }
}

/// A texture with written pages, to be compared.
pub(super) struct Written<'a> {
    pub src: usize,
    pub size: usize,
    /// its written pages (sorted addresses)
    pub dirty: &'a [usize],
    pub known: &'a Known,
    /// where its pages are read (`Item::pages`)
    pub pages: Option<&'a PageMap>,
}

/// What became of a texture's written pages.
#[derive(Debug, PartialEq, Eq, Clone)]
pub(super) enum Change {
    /// they hold what they held
    None,
    /// what its PC texture holds is not known
    All,
    /// these bytes of it (from, to; sorted and disjoint) are not what they were
    Parts(Vec<(usize, usize)>),
}

struct ComparePage {
    texture: usize,
    at: usize,
    len: usize,
    /// its hash among the texture's
    slot: *mut u64,
    differs: AtomicBool,
}
// SAFETY: each page's slot is its own, and the hashes outlive the workers' use of them
unsafe impl Sync for ComparePage {}

#[derive(Default)]
struct CompareScratch {
    pages: Vec<ComparePage>,
    groups: Vec<std::ops::Range<usize>>,
}

thread_local! {
    static COMPARE_SCRATCH: RefCell<CompareScratch> = RefCell::new(CompareScratch::default());
}

unsafe fn changed_with_scratch(
    textures: &[Written],
    trust: bool,
    pages: &mut Vec<ComparePage>,
    groups: &mut Vec<std::ops::Range<usize>>,
) -> (Vec<Change>, usize) {
    let mut out: Vec<Change> = vec![Change::None; textures.len()];
    // (taken out while they are worked on, put back below)
    let mut taken: Vec<(Vec<u64>, u64)> = textures
        .iter()
        .map(|t| {
            let mut k = t.known.lock().unwrap();
            (std::mem::take(&mut k.hashes), k.forgotten)
        })
        .collect();
    pages.clear();
    groups.clear();
    for (k, (t, (h, _))) in textures.iter().zip(taken.iter_mut()).enumerate() {
        let (first, end) = (t.src / PAGE * PAGE, t.src + t.size);
        if h.len() != pages_of(t.src, t.size) {
            h.clear();
            if t.dirty.iter().any(|&p| p + PAGE > t.src && p < end) {
                out[k] = Change::All;
            }
            continue;
        }
        for &p in t.dirty.iter().filter(|&&p| p >= first && p < end) {
            let (at, to) = (p.max(t.src), (p + PAGE).min(end));
            pages.push(ComparePage { texture: k, at, len: to - at, slot: h.as_mut_ptr().add((p - first) / PAGE), differs: AtomicBool::new(!trust) });
        }
    }
    let bytes: usize = pages.iter().map(|p| p.len).sum();
    if trust && !pages.is_empty() {
        let whole_zero = whole_zero_hash();
        // neighbours are read together (up to `COMPARE_READ` when direct/title memory so larger
        // textures avoid splitting into 64 KiB `ReadProcessMemory` syscalls, capped at `READ` for
        // `PageMap` reads so `SCRATCH` stays hot)
        for (k, p) in pages.iter().enumerate() {
            let group_cap = if textures[p.texture].pages.is_some() { READ } else { COMPARE_READ };
            match groups.last_mut() {
                Some(g)
                    if pages[k - 1].texture == p.texture
                        && pages[k - 1].at + pages[k - 1].len == p.at
                        && p.at + p.len - pages[g.start].at <= group_cap =>
                {
                    g.end = k + 1;
                }
                _ => groups.push(k..k + 1),
            }
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let look = |g: usize| {
            let group = &pages[groups[g].clone()];
            let (first, last) = (&group[0], &group[group.len() - 1]);
            read(textures[first.texture].pages, first.at, last.at + last.len - first.at, |b| {
                for p in group {
                    let slice = &b[p.at - first.at..][..p.len];
                    // SAFETY: see `ComparePage`
                    let slot = unsafe { &mut *p.slot };
                    if p.len == PAGE
                        && *slot == whole_zero
                        && bytes_all_zero_fast(
                            slice,
                            #[cfg(target_arch = "x86_64")]
                            use_avx2,
                        )
                    {
                        continue;
                    }
                    let h = content_hash(slice);
                    if *slot != h {
                        *slot = h;
                        p.differs.store(true, Ordering::Relaxed);
                    }
                }
            });
        };
        if bytes >= COMPARE_SHARE_FROM && groups.len() >= 2 {
            super::worker_pool::run(groups.len(), &look);
        } else {
            (0..groups.len()).for_each(look);
        }
    }
    for p in pages.iter().filter(|p| p.differs.load(Ordering::Relaxed)) {
        let from = p.at - textures[p.texture].src;
        match &mut out[p.texture] {
            Change::Parts(v) => match v.last_mut() {
                Some(l) if l.1 >= from => l.1 = l.1.max(from + p.len),
                _ => v.push((from, from + p.len)),
            },
            c => *c = Change::Parts(vec![(from, from + p.len)]),
        }
    }
    pages.clear();
    groups.clear();
    for (t, (h, forgotten)) in textures.iter().zip(taken) {
        let mut k = t.known.lock().unwrap();
        if k.forgotten == forgotten {
            k.hashes = h;
        }
    }
    (out, bytes)
}

/// Result of a read-only comparison between a texture's stored per-page hashes (`Known::hashes`)
/// and current title memory (`rev#4223`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct KnownPageCompare {
    pub expected_pages: usize,
    pub known_pages: usize,
    pub nonzero_old_pages: usize,
    pub nonzero_same: usize,
    pub nonzero_changed: usize,
    pub zero_old_changed: usize,
    pub had_zero_hash: bool,
    pub bytes_hashed: u64,
}

impl KnownPageCompare {
    /// True iff every page (zero or non-zero) has a known hash and still matches title memory.
    pub fn all_pages_unchanged(self) -> bool {
        self.expected_pages > 0
            && self.known_pages == self.expected_pages
            && !self.had_zero_hash
            && self.nonzero_changed == 0
            && self.zero_old_changed == 0
    }
}

/// Compare all pages of `[src, src + size)` against `known.hashes` without mutating `known` and
/// without holding `known`'s lock across memory reads. When `stop_on_first_unchanged_nonzero` is
/// true, stops immediately upon seeing the first unchanged non-zero page (`rev#4226` #6).
pub(super) unsafe fn compare_known_pages(
    known: &Known,
    src: usize,
    size: usize,
    pages: Option<&PageMap>,
    stop_on_first_unchanged_nonzero: bool,
) -> KnownPageCompare {
    let expected_pages = pages_of(src, size);
    let mut cmp = KnownPageCompare {
        expected_pages,
        known_pages: 0,
        nonzero_old_pages: 0,
        nonzero_same: 0,
        nonzero_changed: 0,
        zero_old_changed: 0,
        had_zero_hash: false,
        bytes_hashed: 0,
    };
    if expected_pages == 0 || size == 0 {
        return cmp;
    }
    let hashes = known.lock().unwrap().hashes.clone();
    cmp.known_pages = hashes.len();
    if hashes.len() != expected_pages {
        return cmp;
    }
    if hashes.iter().any(|&h| h == 0) {
        cmp.had_zero_hash = true;
        return cmp;
    }
    let first = (src / PAGE) * PAGE;
    let end = src.saturating_add(size);
    let whole_zero = whole_zero_hash();
    let group_cap = if pages.is_some() { READ } else { COMPARE_READ };
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    let mut idx = 0usize;
    'outer: while idx < expected_pages {
        let p_start = first + idx * PAGE;
        let chunk_at = p_start.max(src);
        let mut idx_end = idx + 1;
        while idx_end < expected_pages {
            let next_to = (first + (idx_end + 1) * PAGE).min(end);
            if next_to.saturating_sub(chunk_at) > group_cap {
                break;
            }
            idx_end += 1;
        }
        let chunk_to = (first + idx_end * PAGE).min(end);
        let chunk_len = chunk_to.saturating_sub(chunk_at);
        let mut early_stop = false;
        read(pages, chunk_at, chunk_len, |b| {
            for k in idx..idx_end {
                let pa = (first + k * PAGE).max(src);
                let pz = (first + (k + 1) * PAGE).min(end);
                let slice = &b[pa - chunk_at..pz - chunk_at];
                cmp.bytes_hashed = cmp.bytes_hashed.saturating_add(slice.len() as u64);
                let old_h = hashes[k];
                let zh = zero_hash(src, size, k);
                let cur_h = if slice.len() == PAGE
                    && old_h == whole_zero
                    && bytes_all_zero_fast(
                        slice,
                        #[cfg(target_arch = "x86_64")]
                        use_avx2,
                    )
                {
                    whole_zero
                } else {
                    content_hash(slice)
                };
                if old_h != zh {
                    cmp.nonzero_old_pages += 1;
                    if cur_h == old_h {
                        cmp.nonzero_same += 1;
                        if stop_on_first_unchanged_nonzero {
                            early_stop = true;
                            break;
                        }
                    } else {
                        cmp.nonzero_changed += 1;
                    }
                } else if cur_h != old_h {
                    cmp.zero_old_changed += 1;
                }
            }
        });
        if early_stop {
            break 'outer;
        }
        idx = idx_end;
    }
    cmp
}

/// Populate `known.hashes` directly from current memory bytes (unit tests only).
#[cfg(test)]
pub(super) unsafe fn populate_hashes_for_test(known: &Known, src: usize, size: usize) {
    let n = pages_of(src, size);
    let first = (src / PAGE) * PAGE;
    let end = src.saturating_add(size);
    let mut hashes = Vec::with_capacity(n);
    for k in 0..n {
        let pa = (first + k * PAGE).max(src);
        let pz = (first + (k + 1) * PAGE).min(end);
        let slice = std::slice::from_raw_parts(pa as *const u8, pz - pa);
        hashes.push(content_hash(slice));
    }
    let mut lock = known.lock().unwrap();
    lock.hashes = hashes;
    lock.again = None;
}

/// The written pages of `textures` against what they held; what they hold now is remembered.
/// Also the bytes compared. `trust` false: a written page has changed (nothing is compared).
pub(super) unsafe fn changed(textures: &[Written], trust: bool) -> (Vec<Change>, usize) {
    COMPARE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            let CompareScratch { pages, groups } = &mut *scratch;
            changed_with_scratch(textures, trust, pages, groups)
        }
        Err(_) => {
            let (mut pages, mut groups) = (Vec::new(), Vec::new());
            changed_with_scratch(textures, trust, &mut pages, &mut groups)
        }
    })
}

// ---------------------------------------------------------------------------------------
// reading the title's memory
// ---------------------------------------------------------------------------------------

thread_local! {
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static READ_STATUS_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    static FILL_NOTE_HASHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Where the 64 KiB pages of a texture in a GPU view are read, resolved once for an upload
/// (`kernelx::mirrors::resolve`): a read takes no lock and asks Windows nothing but the bytes.
pub(super) struct PageMap {
    /// the 64 KiB page of the texture's first byte
    first: usize,
    /// for each page from `first` on: where the page mapped there is kept, 0 for nothing, or (bit
    /// 0 set) the address read for a page the title never mapped there
    at: Box<[usize]>,
}

impl PageMap {
    const PAGE: usize = crate::hle::kernelx::mirrors::PAGE;

    pub(super) fn has_any_mapped(&self) -> bool {
        self.at.iter().any(|&e| e != 0 && (e & 1) == 0)
    }

    /// The table of a texture at `va` from `resolve`'s addresses.
    pub fn new(va: usize, at: Vec<usize>) -> Self {
        PageMap { first: va & !(Self::PAGE - 1), at: at.into_boxed_slice() }
    }

    /// Where the bytes of a texture of `size` bytes at `src` are kept, page by page: (the part of it,
    /// the address). What shows nothing is left out.
    pub fn places(&self, src: usize, size: usize) -> impl Iterator<Item = ((usize, usize), usize)> + '_ {
        let end = src + size;
        self.at.iter().enumerate().filter(|e| *e.1 != 0).filter_map(move |(k, &e)| {
            let page = self.first + k * Self::PAGE;
            let (from, to) = (page.max(src), (page + Self::PAGE).min(end));
            (from < to).then(|| ((from - src, to - src), (e & !1) + (from - page)))
        })
    }

    /// The parts (from, to) of a texture of `size` bytes at `src` whose page is kept elsewhere than
    /// in `old`, or is where memory changed (`after`). None: not known.
    fn moved(&self, old: &PageMap, src: usize, size: usize, after: impl Fn(usize, usize) -> Option<Vec<(usize, usize)>>) -> Option<Vec<(usize, usize)>> {
        if self.first != old.first || self.at.len() != old.at.len() {
            return None;
        }
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (k, _) in self.at.iter().zip(&old.at).enumerate().filter(|(_, (a, b))| a != b) {
            let page = self.first + k * Self::PAGE;
            let (from, to) = (page.max(src), (page + Self::PAGE).min(src + size));
            if from < to {
                out.push((from - src, to - src));
            }
        }
        let (lo, hi) = self.places(src, size).fold((usize::MAX, 0), |(lo, hi), ((from, to), at)| (lo.min(at), hi.max(at + (to - from))));
        if lo < hi {
            let changed = after(lo, hi)?;
            if !changed.is_empty() {
                out.extend(self.places(src, size).flat_map(|((from, to), at)| {
                    let first = changed.partition_point(|c| c.1 <= at);
                    changed[first..].iter().take_while(move |c| c.0 < at + (to - from)).map(move |c| (from + (c.0.max(at) - at), from + (c.1.min(at + (to - from)) - at)))
                }));
            }
        }
        Some(out)
    }

    /// The bytes of the texture's address `at` on into `to`, a 64 KiB page at a time: zeros for a
    /// page that shows nothing (or lies past the table), where it is kept for a mapped page (one
    /// read: a physical page is committed whole or not at all), as any title memory otherwise.
    /// Returns `true` (`all_committed`) iff every byte came from committed, readable memory without
    /// zero-filling any unmapped or decommitted page.
    pub unsafe fn copy_with_status(&self, at: usize, to: &mut [u8]) -> bool {
        let mut done = 0;
        let mut all_committed = true;
        while done < to.len() {
            let a = at + done;
            let (k, off) = (a.wrapping_sub(self.first) / Self::PAGE, a & (Self::PAGE - 1));
            let n = (Self::PAGE - off).min(to.len() - done);
            let piece = &mut to[done..done + n];
            match self.at.get(k).copied().filter(|_| a >= self.first).unwrap_or(0) {
                0 => {
                    piece.fill(0);
                    all_committed = false;
                }
                p if p & 1 != 0 => {
                    if !super::title_textures::read_committed_into((p & !1) + off, piece) {
                        all_committed = false;
                    }
                }
                p => {
                    if !super::title_textures::copy_or_zeros(p + off, piece) {
                        all_committed = false;
                    }
                }
            }
            done += n;
        }
        all_committed
    }

    /// Same as [`Self::copy_with_status`], discarding the `all_committed` flag.
    pub unsafe fn copy(&self, at: usize, to: &mut [u8]) {
        let _ = self.copy_with_status(at, to);
    }
}

/// `f` with the `len` bytes of the title's memory at `at`: where they are in the window that stays
/// committed, else a copy of them (the title may decommit a page meanwhile on another thread), with
/// zeros for pages that cannot be read. With `pages`, they are read where its table says.
pub(super) unsafe fn read<R>(pages: Option<&PageMap>, at: usize, len: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    if let Some(m) = pages {
        if len > PAGE_MAP_SCRATCH_MAX {
            let mut v = vec![0u8; len];
            m.copy(at, &mut v);
            return f(&v);
        }
        return SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let want = len.max(READ);
            if s.len() < want {
                s.resize(want, 0);
            }
            m.copy(at, &mut s[..len]);
            f(&s[..len])
        });
    }
    super::title_textures::with_title_bytes(at, len, f)
}

/// Like [`read`], also passing `all_committed` (`true` iff every byte came from committed,
/// readable backing memory without zero-filling any unmapped, decommitted, or guarded page).
pub(super) unsafe fn read_with_status<R>(
    pages: Option<&PageMap>,
    at: usize,
    len: usize,
    f: impl FnOnce(&[u8], bool) -> R,
) -> R {
    if let Some(m) = pages {
        if len > PAGE_MAP_SCRATCH_MAX {
            let mut v = vec![0u8; len];
            let ok = m.copy_with_status(at, &mut v);
            return f(&v, ok);
        }
        return SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            let want = len.max(READ);
            if s.len() < want {
                s.resize(want, 0);
            }
            let ok = m.copy_with_status(at, &mut s[..len]);
            f(&s[..len], ok)
        });
    }
    if let Some(bytes) = super::uma_driver::read_vram_bytes(at, len) {
        return f(&bytes, true);
    }
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len)) {
        return f(std::slice::from_raw_parts(at as *const u8, len), true);
    }
    READ_STATUS_BUF.with(|b| match b.try_borrow_mut() {
        Ok(mut buf) => {
            if buf.len() < len {
                buf.resize(len, 0);
            }
            let ok = super::title_textures::read_committed_into(at, &mut buf[..len]);
            let r = f(&buf[..len], ok);
            if buf.capacity() > super::title_textures::title_bytes_kept_cap() {
                *buf = Vec::new();
            }
            r
        }
        Err(_) => {
            let mut v = vec![0u8; len];
            let ok = super::title_textures::read_committed_into(at, &mut v);
            f(&v, ok)
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bytes_all_zero_avx2(b: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let mut ptr = b.as_ptr();
    let mut rem = b.len();
    while rem >= 128 {
        let v0 = _mm256_loadu_si256(ptr.cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(32).cast::<__m256i>());
        let v2 = _mm256_loadu_si256(ptr.add(64).cast::<__m256i>());
        let v3 = _mm256_loadu_si256(ptr.add(96).cast::<__m256i>());
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            return false;
        }
        ptr = ptr.add(128);
        rem -= 128;
    }
    while rem >= 32 {
        let v = _mm256_loadu_si256(ptr.cast::<__m256i>());
        if _mm256_testz_si256(v, v) == 0 {
            return false;
        }
        ptr = ptr.add(32);
        rem -= 32;
    }
    while rem >= 8 {
        if ptr.cast::<u64>().read_unaligned() != 0 {
            return false;
        }
        ptr = ptr.add(8);
        rem -= 8;
    }
    let tail = std::slice::from_raw_parts(ptr, rem);
    tail.iter().all(|&x| x == 0)
}

#[inline]
fn bytes_all_zero_scalar(b: &[u8]) -> bool {
    let mut blocks = b.chunks_exact(256);
    blocks.all(|b| b.chunks_exact(8).fold(0, |any, w| any | u64::from_ne_bytes(w.try_into().unwrap())) == 0) && blocks.remainder().iter().all(|&x| x == 0)
}

#[inline]
fn bytes_all_zero_fast(b: &[u8], #[cfg(target_arch = "x86_64")] use_avx2: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: caller verified AVX2 support.
        return unsafe { bytes_all_zero_avx2(b) };
    }
    bytes_all_zero_scalar(b)
}

/// Whether every byte of `b` is zero (AVX2 128-byte early-exit when supported, else 256-byte scalar).
pub(super) fn bytes_all_zero(b: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    bytes_all_zero_fast(
        b,
        #[cfg(target_arch = "x86_64")]
        use_avx2,
    )
}

/// Whether the `len` bytes of the title's memory at `at` are zeros, read where `pages` says (a
/// 64 KiB page that shows nothing is, and is not read). What has texels mostly has some in its first
/// bytes: those are looked at alone, and the rest only behind zeros. Memory that cannot be read is
/// left out a region at a time (`title_textures::reads_as_zeros`).
pub(super) unsafe fn range_all_zero(pages: Option<&PageMap>, at: usize, len: usize) -> bool {
    // (its pieces ask the same regions)
    let _scope = super::title_textures::region_scope();
    let Some(m) = pages else { return super::title_textures::reads_as_zeros(at, len) };
    let entry = |a: usize| m.at.get(a.wrapping_sub(m.first) / PageMap::PAGE).copied().filter(|_| a >= m.first).unwrap_or(0);
    let (mut a, end) = (at, at + len);
    let mut looked = false;
    while a < end {
        let off = a & (PageMap::PAGE - 1);
        let mut to = (a - off + PageMap::PAGE).min(end);
        let e = entry(a);
        if e & 1 != 0 {
            // (pages the title never mapped, one behind the other in the CPU view as here)
            while to < end && entry(to) == e + (to - (a - off)) {
                to = (to + PageMap::PAGE).min(end);
            }
            if !super::title_textures::reads_as_zeros((e & !1) + off, to - a) {
                return false;
            }
        } else if e != 0 {
            let zeros = |from: usize, n: usize| {
                SCRATCH.with(|s| {
                    let mut s = s.borrow_mut();
                    if s.len() < READ {
                        s.resize(READ, 0);
                    }
                    // (not there: zeros)
                    let there = super::title_textures::copy_or_zeros(from, &mut s[..n]);
                    (there, !there || bytes_all_zero(&s[..n]))
                })
            };
            let first = if looked { to - a } else { (to - a).min(PAGE) };
            looked = true;
            let (there, zero) = zeros(e + off, first);
            if !zero || (there && first < to - a && !zeros(e + off + first, to - a - first).1) {
                return false;
            }
        }
        a = to;
    }
    true
}

/// A texture to look for texels in (`present_levels`).
pub(super) struct Looked<'a> {
    pub src: usize,
    pub tex: &'a xg::Texture,
    pub pages: Option<&'a PageMap>,
    pub known: &'a Known,
    /// the bytes of it that changed since it was last looked at (None: anything may have)
    pub changed: Option<&'a [(usize, usize)]>,
}

/// What its memory says about a texture's levels.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Levels {
    /// those with a byte that is not zero, and the others, in their order (of an array level 0 for
    /// all of it, or all of them: its levels have their memory together)
    pub present: Vec<u32>,
    pub zero: Vec<u32>,
    pub array: bool,
}

/// The levels of `textures` with texels in the title's memory (None: no texels to have). One whose
/// pages held zeros at the last look and that nothing changed is not read again. The rest is shared
/// with the workers when it is much.
pub(super) unsafe fn present_levels(textures: &[Looked]) -> Vec<Option<Levels>> {
    /// the bytes a worker looks at in one go, of one texture: it asks their regions once
    const UNIT: usize = 2 << 20;
    /// a level, or the levels that are looked at together
    struct Part {
        levels: std::ops::Range<u32>,
        found: AtomicBool,
    }
    let mut parts: Vec<Vec<Part>> = Vec::with_capacity(textures.len());
    // (texture, its pieces (part, from, length), lowest address first), of up to `UNIT` each
    let mut units: Vec<(usize, Vec<(usize, usize, usize)>)> = Vec::new();
    let mut bytes = 0usize;
    for (k, t) in textures.iter().enumerate() {
        let mut mine = Vec::new();
        if let Some(s) = t.tex.texels() {
            let (c, mips) = (&s.chain, s.chain.levels.len() as u32);
            let ranges: Vec<(std::ops::Range<u32>, (usize, usize))> = if s.array > 1 {
                vec![(0..mips, (0, c.slice_bytes.saturating_mul(s.array as usize)))]
            } else {
                let tail = c.first_tail() as u32;
                let of = |i: u32| (c.level_bytes(i as usize).start, c.level_bytes(i as usize).end);
                // (the levels in the tail share its block)
                (tail < mips).then(|| (tail..mips, of(tail))).into_iter().chain((0..tail).rev().map(|i| (i..i + 1, of(i)))).collect()
            };
            let mut left = 0;
            for (levels, (from, to)) in ranges {
                let same = t.changed.is_some_and(|c| c.iter().all(|&(a, b)| b <= from || a >= to)) && held_zeros(t.known, t.src, t.tex.size() as usize, (from, to));
                let mut at = from;
                while at < to && !same {
                    if left == 0 {
                        units.push((k, Vec::new()));
                        left = UNIT;
                    }
                    let n = left.min(to - at);
                    if let Some(u) = units.last_mut() {
                        u.1.push((mine.len(), at, n));
                    }
                    (at, left, bytes) = (at + n, left - n, bytes + n);
                }
                mine.push(Part { levels, found: AtomicBool::new(false) });
            }
        }
        parts.push(mine);
    }
    let look = |u: usize| {
        let (k, pieces) = &units[u];
        let t = &textures[*k];
        let _scope = super::title_textures::region_scope();
        for &(part, from, n) in pieces {
            let found = &parts[*k][part].found;
            // SAFETY: the title's memory is only read, as everywhere
            if !found.load(Ordering::Relaxed) && !unsafe { range_all_zero(t.pages, t.src + from, n) } {
                found.store(true, Ordering::Relaxed);
            }
        }
    };
    if bytes as u64 >= SHARE_FROM {
        super::worker_pool::run(units.len(), &look);
    } else {
        (0..units.len()).for_each(look);
    }
    textures
        .iter()
        .zip(parts)
        .map(|(t, parts)| {
            let array = t.tex.texels()?.array > 1;
            let (mut present, mut zero) = (Vec::new(), Vec::new());
            for p in parts {
                if p.found.into_inner() { &mut present } else { &mut zero }.extend(p.levels);
            }
            if array && !present.is_empty() {
                present = vec![0];
            }
            present.sort_unstable();
            zero.sort_unstable();
            Some(Levels { present, zero, array })
        })
        .collect()
}

// ---------------------------------------------------------------------------------------
// the plan of an upload
// ---------------------------------------------------------------------------------------

/// Part of one subresource in an upload buffer.
struct Piece {
    item: usize,
    sub: u32,
    /// array slice, level and the elements of it (3D: the level, all of its depth)
    slice: usize,
    level: usize,
    rect: Rect,
    /// where it goes in the subresource, in texels
    to: (u32, u32),
    /// where it lies in the upload buffer
    at: u64,
    footprint: D3D12_SUBRESOURCE_FOOTPRINT,
}

#[cfg(test)]
unsafe fn plan_item(dev: &ID3D12Device, k: usize, it: &Item, at: &mut u64, out: &mut Vec<Piece>) -> Result<(), String> {
    let (mut slice_ranges, mut part_spans, mut part_rects) = (Vec::new(), Vec::new(), Vec::new());
    plan_item_with_scratch(dev, k, it, at, out, &mut slice_ranges, &mut part_spans, &mut part_rects)
}

const PLAN_STACK_SUBRESOURCES: usize = 16;

/// Lock-free cache mapping `D3D12_RESOURCE_DESC::Format` to subresource-0
/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT::Footprint.Format` so partial non-volume texture uploads
/// avoid a per-item `GetCopyableFootprints` COM call.
const FOOTPRINT_FMT_CACHE_LEN: usize = 192;
static FOOTPRINT_FMT_CACHE: [AtomicI32; FOOTPRINT_FMT_CACHE_LEN] =
    [const { AtomicI32::new(0) }; FOOTPRINT_FMT_CACHE_LEN];

#[inline]
unsafe fn copyable_footprint_format(dev: &ID3D12Device, rd: &D3D12_RESOURCE_DESC) -> DXGI_FORMAT {
    let raw = rd.Format.0;
    if raw > 0 && (raw as usize) < FOOTPRINT_FMT_CACHE_LEN {
        let cached = FOOTPRINT_FMT_CACHE[raw as usize].load(Ordering::Relaxed);
        if cached > 0 {
            return DXGI_FORMAT(cached);
        }
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        dev.GetCopyableFootprints(rd, 0, 1, 0, Some(&mut fp), None, None, None);
        let out = fp.Footprint.Format;
        if out.0 > 0 {
            FOOTPRINT_FMT_CACHE[raw as usize].store(out.0, Ordering::Relaxed);
        }
        return out;
    }
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    dev.GetCopyableFootprints(rd, 0, 1, 0, Some(&mut fp), None, None, None);
    fp.Footprint.Format
}

/// The pieces of item `k`, placed in the upload buffer from `at` on.
unsafe fn plan_item_with_scratch(
    dev: &ID3D12Device,
    k: usize,
    it: &Item,
    at: &mut u64,
    out: &mut Vec<Piece>,
    slice_ranges: &mut Vec<(usize, usize)>,
    part_spans: &mut Vec<(usize, usize, usize)>,
    part_rects: &mut Vec<(usize, Rect)>,
) -> Result<(), String> {
    let s = it.tex.texels().ok_or("a texture without texels")?;
    let c = &s.chain;
    let (mips, array, volume) = (c.levels.len(), s.array as usize, s.depth > 0);
    let rd = it.res.GetDesc();
    let (n, layers) = if volume { (mips, s.depth as usize) } else { (mips * array, array) };
    if rd.MipLevels as usize != mips || rd.DepthOrArraySize as usize != layers || (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) != volume {
        return Err(format!("{mips} levels of {layers} slices for a resource of {} of {}", rd.MipLevels, rd.DepthOrArraySize));
    }
    if it.states.len() != 1 && it.states.len() != n {
        return Err(format!("{} subresource states for {n} subresources", it.states.len()));
    }
    let bpe = s.bpe as usize;
    let format: DXGI_FORMAT = if it.changed.is_none() || volume {
        let fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // all of it: the levels have to be the resource's (a part of one is taken to be, after it)
        let check_subresources = |fps: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT], rows: &[u32], row_bytes: &[u64]| -> Result<D3D12_PLACED_SUBRESOURCE_FOOTPRINT, String> {
            for i in 0..n {
                let l = &c.levels[i % mips];
                let depth = if volume { l.depth } else { 1 };
                if l.height != rows[i] as usize || l.width * bpe != row_bytes[i] as usize || depth != fps[i].Footprint.Depth as usize {
                    return Err(format!("texture subresource {i} is {}x{}x{depth} B, resource expects {}x{}x{} B", l.width * bpe, l.height, row_bytes[i], rows[i], fps[i].Footprint.Depth));
                }
            }
            Ok(fps[0])
        };
        if n <= PLAN_STACK_SUBRESOURCES {
            let mut fps = [fp; PLAN_STACK_SUBRESOURCES];
            let mut rows = [0u32; PLAN_STACK_SUBRESOURCES];
            let mut row_bytes = [0u64; PLAN_STACK_SUBRESOURCES];
            dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
            check_subresources(&fps[..n], &rows[..n], &row_bytes[..n])?.Footprint.Format
        } else {
            let (mut fps, mut rows, mut row_bytes) = (vec![fp; n], vec![0u32; n], vec![0u64; n]);
            dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), None);
            check_subresources(&fps, &rows, &row_bytes)?.Footprint.Format
        }
    } else {
        copyable_footprint_format(dev, &rd)
    };
    let mapped_levels = it.mapped_levels;
    let subresource_filter = it.subresource_filter.as_deref();
    let mut push = |slice: usize, level: usize, rect: Rect, depth: usize| {
        if let Some(mask) = mapped_levels {
            if level >= 64 || (mask & (1u64 << level)) == 0 {
                return;
            }
        }
        let sub = (slice * mips + level) as u32;
        if let Some(filter) = subresource_filter {
            if !filter.contains(&sub) {
                return;
            }
        }
        let (w, h) = (rect.x1 - rect.x0, rect.y1 - rect.y0);
        let pitch = (w * bpe).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize);
        *at = at.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64);
        out.push(Piece {
            item: k,
            sub: (slice * mips + level) as u32,
            slice,
            level,
            rect,
            to: ((rect.x0 as u32) * s.side, (rect.y0 as u32) * s.side),
            at: *at,
            footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: w as u32 * s.side, Height: h as u32 * s.side, Depth: depth as u32, RowPitch: pitch as u32 },
        });
        *at += (pitch * h * depth) as u64;
    };
    if volume {
        for (i, l) in c.levels.iter().enumerate() {
            push(0, i, Rect { x0: 0, y0: 0, x1: l.width, y1: l.height }, l.depth);
        }
        super::lut3d::wrote(it.res.as_raw() as usize, false, || {
            format!(
                "uploaded from the title's memory at {:#x}: {} bytes ({} tiled, swizzle mode {}), all {} levels and {} depth slices{}",
                it.src,
                s.size(),
                if c.layout.block_d > 1 { "thick" } else { "thin" },
                s.mode,
                mips,
                s.depth,
                if it.changed.is_some() { " (pages of it were written)" } else { "" }
            )
        });
        return Ok(());
    }
    let whole = [(0, c.slice_bytes * array)];
    // cut at the slices
    slice_ranges.clear();
    let mut slice = 0;
    for &(from, to) in it.changed.as_deref().unwrap_or(&whole) {
        let (mut from, to) = (from, to.min(c.slice_bytes * array));
        while from < to {
            let of = from / c.slice_bytes;
            if of != slice && !slice_ranges.is_empty() {
                c.parts_with_scratch(slice_ranges, part_spans, part_rects);
                for &(i, r) in part_rects.iter() {
                    push(slice, i, r, 1);
                }
                slice_ranges.clear();
            }
            slice = of;
            let end = to.min((of + 1) * c.slice_bytes);
            slice_ranges.push((from - of * c.slice_bytes, end - of * c.slice_bytes));
            from = end;
        }
    }
    if !slice_ranges.is_empty() {
        c.parts_with_scratch(slice_ranges, part_spans, part_rects);
        for &(i, r) in part_rects.iter() {
            push(slice, i, r, 1);
        }
    }
    Ok(())
}

/// What a worker does at a time.
enum Work {
    /// blocks of one row of them
    Blocks { piece: usize, by: usize, bx: std::ops::Range<usize> },
    /// the levels in a slice's mip tail: one block
    Tail { pieces: std::ops::Range<usize> },
    /// rows of a linear level (of the piece)
    Rows { piece: usize, y: std::ops::Range<usize> },
    /// the levels of a 3D texture
    Volume { pieces: std::ops::Range<usize> },
}

fn work_of(items: &[Item], pieces: &[Piece]) -> Vec<Work> {
    let mut out = Vec::new();
    let mut k = 0;
    while k < pieces.len() {
        let p = &pieces[k];
        // (planned: it has texels)
        let Some(s) = items[p.item].tex.texels() else { break };
        let (c, l) = (&s.chain, &s.chain.levels[p.level]);
        let same = |n: usize, f: &dyn Fn(&Piece) -> bool| pieces[n..].iter().take_while(|q| q.item == p.item && q.slice == p.slice && f(q)).count();
        if s.depth > 0 {
            let n = same(k, &|_| true);
            out.push(Work::Volume { pieces: k..k + n });
            k += n;
        } else if l.tail.is_some() {
            let n = same(k, &|q| c.levels[q.level].tail.is_some());
            out.push(Work::Tail { pieces: k..k + n });
            k += n;
        } else if is_linear(c, p.level) {
            let rows = (READ / (l.pitch << c.layout.elem_log2).max(1)).max(1);
            out.extend((p.rect.y0..p.rect.y1).step_by(rows).map(|y| Work::Rows { piece: k, y: y..(y + rows).min(p.rect.y1) }));
            k += 1;
        } else {
            let (rows, columns) = c.blocks_of(p.level, p.rect);
            let n = (READ / c.layout.block_bytes).max(1);
            for by in rows {
                out.extend(columns.clone().step_by(n).map(|bx| Work::Blocks { piece: k, by, bx: bx..(bx + n).min(columns.end) }));
            }
            k += 1;
        }
    }
    out
}

fn is_linear(c: &crate::gpu::tiling::Chain, level: usize) -> bool {
    c.layout.mode == 0 && c.layout.base_xor == 0 && c.levels[level].origin == (0, 0)
}

/// The page hashes of an item while its bytes are read.
struct Hashes<'a> {
    src: usize,
    end: usize,
    pages: &'a [AtomicU64],
    /// `true` when every changed page's hash was freshly computed by `changed()` in this same
    /// refresh round and the caller invalidates any concurrently-dirtied pages across the entire
    /// texture extent via a post-`fill` non-reset `GetWriteWatch(0)` check.
    hashes_fresh: bool,
}

impl Hashes<'_> {
    /// `b` was read at `from` and is about to go up: what is known of its pages is that (a page read
    /// in part is not known: its next write goes up). Neighbours of a changed page are read with it,
    /// and a title may write on between the comparison and here; what is kept is what the PC texture
    /// gets, or older than that (a write from here on is compared with it at the next look).
    ///
    /// `content_hash(slice)` may ONLY be skipped (for both dirty pages and clean neighbors) when
    /// `self.hashes_fresh && all_committed && prev != 0`: the caller has verified write-watch
    /// coverage and runs a post-`fill` non-reset `GetWriteWatch(0)` check over the entire texture
    /// extent to invalidate any page concurrently overwritten during `changed() -> fill()`.
    /// Whenever `!self.hashes_fresh` (no post-`fill` `GetWriteWatch(0)` guard) or `!all_committed`
    /// (any page in `b` was zero-filled from a hole/decommit), every copied whole page is hashed
    /// (with the fast all-zero check when `prev == whole_zero`) so concurrent committed-neighbor
    /// overwrites and decommits cannot leave stale hashes behind.
    fn note(&self, from: usize, b: &[u8], all_committed: bool) {
        let first = self.src / PAGE * PAGE;
        let whole_zero = whole_zero_hash();
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let mut p = from / PAGE * PAGE;
        while p < from + b.len() {
            let (a, z) = (p.max(self.src), (p + PAGE).min(self.end));
            if let Some(slot) = self.pages.get((p - first) / PAGE).filter(|_| a < z) {
                let whole = a >= from && z <= from + b.len();
                if whole {
                    let prev = slot.load(Ordering::Relaxed);
                    if self.hashes_fresh && all_committed && prev != 0 {
                        p += PAGE;
                        continue;
                    }
                    let slice = &b[a - from..z - from];
                    let h = if slice.len() == PAGE
                        && prev == whole_zero
                        && bytes_all_zero_fast(
                            slice,
                            #[cfg(target_arch = "x86_64")]
                            use_avx2,
                        )
                    {
                        whole_zero
                    } else {
                        #[cfg(test)]
                        FILL_NOTE_HASHES.with(|c| c.set(c.get() + 1));
                        content_hash(slice)
                    };
                    slot.store(h, Ordering::Relaxed);
                } else {
                    slot.store(0, Ordering::Relaxed);
                }
            }
            p += PAGE;
        }
    }
}

/// The texels of `pieces` into the upload buffer mapped at `ptr`, with what is kept of the items'
/// pages brought to what was read.
#[cfg(test)]
unsafe fn fill(items: &[Item], pieces: &[Piece], work: &[Work], ptr: *mut u8, bytes: u64) {
    fill_with_fresh(items, pieces, work, ptr, bytes, &[]);
}

unsafe fn fill_with_fresh(
    items: &[Item],
    pieces: &[Piece],
    work: &[Work],
    ptr: *mut u8,
    bytes: u64,
    hashes_fresh: &[bool],
) {
    // (taken out while they are worked on; AtomicU64 has identical layout to u64, avoiding
    // heap-converting Vec<u64> <-> Vec<AtomicU64> on every uploaded texture)
    let mut taken: Vec<Option<(Vec<u64>, u64)>> = items
        .iter()
        .map(|it| {
            let mut k = it.known.as_ref()?.lock().unwrap();
            if k.hashes.len() != pages_of(it.src, it.tex.size() as usize) {
                return None;
            }
            Some((std::mem::take(&mut k.hashes), k.forgotten))
        })
        .collect();
    {
        let views: Vec<Option<&[AtomicU64]>> = taken
            .iter_mut()
            .map(|t| {
                t.as_mut().map(|(h, _)| {
                    // SAFETY: `AtomicU64` has the same size and alignment as `u64`, we hold
                    // unique access to `h` while taken (`as_mut_ptr` preserves write provenance),
                    // and only atomic shared reads/writes run inside `fill_hashed` before `views` drops.
                    std::slice::from_raw_parts(h.as_mut_ptr().cast::<AtomicU64>(), h.len())
                })
            })
            .collect();
        fill_hashed(items, pieces, work, ptr, bytes, &views, hashes_fresh);
    }
    for (it, t) in items.iter().zip(taken) {
        if let (Some(known), Some((h, forgotten))) = (&it.known, t) {
            let mut k = known.lock().unwrap();
            if k.forgotten == forgotten {
                k.hashes = h;
            }
        }
    }
}

unsafe fn fill_hashed(
    items: &[Item],
    pieces: &[Piece],
    work: &[Work],
    ptr: *mut u8,
    bytes: u64,
    hashes: &[Option<&[AtomicU64]>],
    hashes_fresh: &[bool],
) {
    struct Mapped(*mut u8);
    // SAFETY: the workers write disjoint parts of the buffer
    unsafe impl Sync for Mapped {}
    let to = Mapped(ptr);
    let note = |item: usize, from: usize, b: &[u8], all_committed: bool| {
        if let Some(pages) = hashes[item] {
            let it = &items[item];
            Hashes {
                src: it.src,
                end: it.src + it.tex.size() as usize,
                pages,
                hashes_fresh: hashes_fresh.get(item).copied().unwrap_or(false),
            }
            .note(from, b, all_committed);
        }
    };
    let one = |k: usize| {
        let to = &to;
        // SAFETY: the pieces were placed inside the buffer; the title's memory is only read
        unsafe {
            match &work[k] {
                Work::Blocks { piece, by, bx } => {
                    let p = &pieces[*piece];
                    let (it, c) = (&items[p.item], &items[p.item].tex.texels().unwrap().chain);
                    let from = it.src + p.slice * c.slice_bytes + c.block_at(p.level, bx.start, *by);
                    read_with_status(it.pages.as_deref(), from, bx.len() * c.layout.block_bytes, |b, ok| {
                        note(p.item, from, b, ok);
                        c.detile_blocks(b, p.level, p.slice, *by, bx.clone(), p.rect, to.0.add(p.at as usize), p.footprint.RowPitch as usize);
                    });
                }
                Work::Tail { pieces: range } => {
                    let first = &pieces[range.start];
                    let (it, c) = (&items[first.item], &items[first.item].tex.texels().unwrap().chain);
                    let from = it.src + first.slice * c.slice_bytes;
                    read_with_status(it.pages.as_deref(), from, c.layout.block_bytes, |b, ok| {
                        note(first.item, from, b, ok);
                        for p in &pieces[range.clone()] {
                            c.detile_blocks(b, p.level, p.slice, 0, 0..1, p.rect, to.0.add(p.at as usize), p.footprint.RowPitch as usize);
                        }
                    });
                }
                Work::Rows { piece, y } => {
                    let p = &pieces[*piece];
                    let (it, c) = (&items[p.item], &items[p.item].tex.texels().unwrap().chain);
                    let (l, e) = (&c.levels[p.level], c.layout.elem_log2);
                    let (stride, row) = (l.pitch << e, (p.rect.x1 - p.rect.x0) << e);
                    let from = it.src + p.slice * c.slice_bytes + l.offset + y.start * stride + (p.rect.x0 << e);
                    read_with_status(it.pages.as_deref(), from, y.len() * stride - (p.rect.x0 << e), |b, ok| {
                        note(p.item, from, b, ok);
                        for (n, y) in y.clone().enumerate() {
                            let dst = to.0.add(p.at as usize + (y - p.rect.y0) * p.footprint.RowPitch as usize);
                            std::ptr::copy_nonoverlapping(b[n * stride..][..row].as_ptr(), dst, row);
                        }
                    });
                }
                Work::Volume { pieces: range } => {
                    let first = &pieces[range.start];
                    let it = &items[first.item];
                    let s = it.tex.texels().unwrap();
                    read_with_status(it.pages.as_deref(), it.src, s.size() as usize, |b, ok| {
                        note(first.item, it.src, b, ok);
                        for p in &pieces[range.clone()] {
                            let (l, row) = (&s.chain.levels[p.level], p.rect.x1 * s.bpe as usize);
                            let pitch = p.footprint.RowPitch as usize;
                            // The planner allocates full volume levels. Keep the scalar
                            // path for an incomplete source or unexpected dimensions.
                            if p.rect.x0 == 0 && p.rect.y0 == 0 && p.rect.x1 == l.width && p.rect.y1 == l.height
                                && s.bpe as usize == 1usize << s.chain.layout.elem_log2
                                && p.footprint.Depth as usize == l.depth
                                && s.chain.try_upload_volume(b, p.level, to.0.add(p.at as usize), pitch)
                            {
                                continue;
                            }
                            let data = s.chain.detile_volume(b, p.level);
                            for (n, r) in data.chunks_exact(row).enumerate().take(l.height * l.depth) {
                                std::ptr::copy_nonoverlapping(r.as_ptr(), to.0.add(p.at as usize + n * p.footprint.RowPitch as usize), row);
                            }
                        }
                    });
                }
            }
        }
    };
    if bytes >= SHARE_FROM {
        let shares = super::worker_pool::run(work.len(), &one);
        super::texture_cost::send_pool(
            work.len(),
            shares.by_caller,
            shares.by_workers,
            shares.first,
        );
    } else {
        (0..work.len()).for_each(one);
    }
}

fn transition(r: &ID3D12Resource, sub: u32, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: the list keeps no reference; the item holds one through recording and
                // `Job.targets` retains it until the upload queue's fence completes.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: sub,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

/// Record the copies of `pieces` from `buf`, and the transitions of the subresources they touch
/// (of no others: a title's work may be reading those).
unsafe fn record(list: &ID3D12GraphicsCommandList, items: &[Item], pieces: &[Piece], buf: &ID3D12Resource) {
    const COPY: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
    let (mut there, mut back) = (Vec::with_capacity(items.len()), Vec::with_capacity(items.len()));
    let mut subs: Vec<u32> = Vec::new();
    for of_item in pieces.chunk_by(|a, b| a.item == b.item) {
        let it = &items[of_item[0].item];
        subs.clear();
        subs.extend(of_item.iter().map(|p| p.sub));
        if subs.len() > 1 {
            subs.sort_unstable();
            subs.dedup();
        }
        let n = it.tex.texels().map_or(0, |s| if s.depth > 0 { s.chain.levels.len() } else { s.chain.levels.len() * s.array as usize });
        if it.states.len() == 1 && subs.len() == n {
            let state = it.states[0];
            if state != COPY {
                there.push(transition(&it.res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, COPY));
                back.push(transition(&it.res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, COPY, state));
            }
            continue;
        }
        for &sub in &subs {
            let state = if it.states.len() == 1 { it.states[0] } else { it.states[sub as usize] };
            if state != COPY {
                there.push(transition(&it.res, sub, state, COPY));
                back.push(transition(&it.res, sub, COPY, state));
            }
        }
    }
    if !there.is_empty() {
        list.ResourceBarrier(&there);
    }
    for p in pieces {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&items[p.item].res),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: p.sub },
        };
        let placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: p.at, Footprint: p.footprint };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(buf), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: placed } };
        if super::vram::check_deferred_placeholder_enabled() {
            super::vram::check_pc_resource_not_placeholder("texture_upload", list.GetType().0, "dst", items[p.item].res.as_raw() as usize);
        }
        list.CopyTextureRegion(&dst, p.to.0, p.to.1, 0, &src, None);
    }
    if !back.is_empty() {
        list.ResourceBarrier(&back);
    }
    super::texture_cost::send_note([(
        super::texture_cost::SendCount::Barriers,
        (there.len() + back.len()) as u64,
    )]);
}

// ---------------------------------------------------------------------------------------
// lists and buffers
// ---------------------------------------------------------------------------------------

/// A list with its allocator, a mapped upload buffer, and the destination resources referenced by
/// `list`: one batch at a time uses them. `targets` keeps every copied/transitioned destination
/// resource alive until the upload queue's fence completes (in D3D12, command lists do not add-ref
/// referenced resources) and is cleared outside all locks before the job enters `FREE`.
pub(super) struct Job {
    dev: usize,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    buf: ID3D12Resource,
    ptr: *mut u8,
    pub bytes: u64,
    targets: Vec<ID3D12Resource>,
}

// D3D12 objects are free-threaded; the mapped pointer is only used by the holder of the job
unsafe impl Send for Job {}

impl Drop for Job {
    fn drop(&mut self) {
        super::submit_markers::forget_list(self.list.as_raw());
    }
}

#[cfg(test)]
impl Job {
    pub(super) fn has_target_for_test(&self, raw: usize) -> bool {
        self.targets.iter().any(|r| r.as_raw() as usize == raw)
    }
}

/// jobs the GPU is done with
static FREE: Mutex<Vec<Job>> = Mutex::new(Vec::new());
/// the smallest upload buffer made, and the most bytes of them kept
const BUFFER_MIN: u64 = 1 << 20;

/// The size of the buffer made for `bytes`: up to 64 MiB a power of two (few sizes, so one fits
/// again), then the next 16 MiB.
fn capacity(bytes: u64) -> Option<u64> {
    const LARGE: u64 = 64 << 20;
    const STEP: u64 = 16 << 20;
    if bytes <= LARGE {
        Some(bytes.max(BUFFER_MIN).next_power_of_two())
    } else {
        bytes.checked_next_multiple_of(STEP)
    }
}

const FREE_BYTES: u64 = 512 << 20;
/// Tighter steady-state idle upload-buffer cache on native Windows hosts with tight local VRAM
/// (`< 6.5 GiB` DXGI local budget) or `<= 16 GiB` physical RAM: saves 128 MiB vs the 512 MiB
/// default while keeping enough staging headroom warm to avoid `CreateCommittedResource(UPLOAD)`
/// churn during streaming bursts.
const TIGHT_FREE_BYTES: u64 = 384 << 20;
/// DXGI local budget threshold below which native Windows defaults to `TIGHT_FREE_BYTES` (6.5 GiB).
const TIGHT_VRAM_BUDGET_BYTES: u64 = (13 << 30) / 2;
/// Host physical RAM threshold (17 GiB, covering 16 GiB and 15.73 GiB laptops) at or below which
/// native Windows defaults to `TIGHT_FREE_BYTES`.
const TIGHT_HOST_RAM_BYTES: u64 = 17 << 30;
/// Tighter idle upload-buffer cache under Wine (unified-memory hosts draw UPLOAD heaps from the
/// same physical RAM budget as VRAM and CPU direct memory; 64 MiB keeps hot <=32 MiB batches warm
/// while reclaiming up to 448 MiB of idle staging memory).
const WINE_FREE_BYTES: u64 = 64 << 20;
/// Tighter idle upload-buffer cache under non-local/total residency pressure or low available
/// host physical RAM (`< 384 MiB`): trims idle non-local UPLOAD staging down to 64 MiB instead of
/// hoarding 384-512 MiB ahead of a memory wall, while keeping staging warm on local-only VRAM
/// pressure when non-local headroom and host RAM are healthy.
const HARD_FREE_BYTES: u64 = 64 << 20;
/// Available host physical RAM threshold (`384 MiB`) below which idle UPLOAD staging buffers trim
/// aggressively down to `HARD_FREE_BYTES` (`64 MiB`).
const UPLOAD_HOST_PHYS_TRIM_BYTES: u64 = 384 << 20;

pub(super) fn upload_pool_pressure_active_for(
    hard_total: bool,
    non_local_low: bool,
    host_avail_phys: Option<u64>,
) -> bool {
    hard_total
        || non_local_low
        || host_avail_phys.is_some_and(|phys| phys < UPLOAD_HOST_PHYS_TRIM_BYTES)
}

fn idle_cap(steady: u64, hard: bool, dmem: super::governor::Level) -> u64 {
    use super::governor::Level;
    let cap = match dmem {
        Level::Green => steady,
        Level::Soft => steady.min(48 << 20),
        Level::Hard => steady.min(32 << 20),
        Level::Critical => steady.min(16 << 20),
    };
    if hard { cap.min(HARD_FREE_BYTES) } else { cap }
}

#[test]
fn dmem_idle_upload_cache_never_grows_a_smaller_explicit_cap() {
    use super::governor::Level::*;
    for (level, mb) in [(Green, 256), (Soft, 48), (Hard, 32), (Critical, 16)] {
        assert_eq!(idle_cap(256 << 20, false, level), mb << 20);
        assert_eq!(idle_cap(256 << 20, true, level), mb.min(64) << 20);
        assert_eq!(idle_cap(0, false, level), 0);
    }
}

fn upload_pool_pressure_active() -> bool {
    upload_pool_pressure_active_for(
        super::vram::hard_total_pressure_active(),
        super::vram::non_local_headroom_low(),
        super::vram::cached_host_avail_phys(),
    )
}

fn parse_upload_pool_bytes(env: Option<&str>) -> Option<u64> {
    let mb = env?.trim().parse::<u64>().ok()?;
    if mb == 0 {
        return Some(0);
    }
    Some(mb.clamp(16, 2048) << 20)
}

pub(super) fn free_bytes_cap_for_host(
    env: Option<&str>,
    under_wine: bool,
    hard_pressure: bool,
    local_vram_budget: Option<u64>,
    total_host_ram: Option<u64>,
) -> u64 {
    let steady = if let Some(bytes) = parse_upload_pool_bytes(env) {
        bytes
    } else if under_wine {
        WINE_FREE_BYTES
    } else {
        let tight_vram = local_vram_budget.is_some_and(|b| b > 0 && b < TIGHT_VRAM_BUDGET_BYTES);
        let tight_ram = total_host_ram.is_some_and(|r| r > 0 && r <= TIGHT_HOST_RAM_BYTES);
        if tight_vram || tight_ram { TIGHT_FREE_BYTES } else { FREE_BYTES }
    };
    if hard_pressure { steady.min(HARD_FREE_BYTES) } else { steady }
}

fn resolved_steady_free_bytes() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let env = std::env::var("UCL_UPLOAD_POOL_MB").ok();
        let under_wine = crate::util::under_wine();
        let explicit = parse_upload_pool_bytes(env.as_deref()).is_some();
        let (local_budget, total_ram) = if explicit || under_wine {
            (None, None)
        } else {
            (
                super::memory_report::local_vram_budget_for(None),
                crate::ram_budget::total_physical(),
            )
        };
        let cap = free_bytes_cap_for_host(env.as_deref(), under_wine, false, local_budget, total_ram);
        if !under_wine && cap != FREE_BYTES {
            crate::xlog_info!(
                "D3D12.X: texture upload staging pool cap set to {} MiB{}",
                cap >> 20,
                if explicit { " (UCL_UPLOAD_POOL_MB)" } else { " (tight VRAM/RAM default)" }
            );
        }
        cap
    })
}

#[cfg(test)]
fn free_bytes_cap_for(under_wine: bool) -> u64 {
    if under_wine { WINE_FREE_BYTES } else { FREE_BYTES }
}

#[cfg(test)]
pub(super) fn free_bytes_cap_for_pressure(under_wine: bool, hard_pressure: bool) -> u64 {
    if hard_pressure {
        HARD_FREE_BYTES
    } else {
        free_bytes_cap_for(under_wine)
    }
}

/// Total idle `UPLOAD` staging buffer bytes currently cached in `FREE` for `device` (or across all
/// devices when `device == 0`), for `memory_report`.
pub(super) fn free_bytes_for(device: usize) -> u64 {
    let g = FREE.lock().unwrap();
    g.iter()
        .filter(|j| device == 0 || j.dev == device)
        .map(|j| j.bytes)
        .fold(0u64, u64::saturating_add)
}

/// Drop the largest excess idle upload buffers in `FREE` until total cached bytes <= `cap`,
/// releasing COM buffers strictly outside `FREE`, and return bytes freed.
pub(super) fn trim_free_to(cap: u64) -> u64 {
    let mut dropped = Vec::new();
    {
        let mut g = FREE.lock().unwrap();
        while g.iter().map(|j| j.bytes).sum::<u64>() > cap {
            let Some(i) = g.iter().enumerate().max_by_key(|(_, j)| j.bytes).map(|(i, _)| i) else { break };
            dropped.push(g.swap_remove(i));
        }
    }
    let bytes: u64 = dropped.iter().map(|j| j.bytes).sum();
    drop(dropped);
    bytes
}

/// Minimum interval between periodic hard-pressure trims of the non-local `UPLOAD` staging ring
/// so brief boundary crossings do not repeatedly destroy and recreate staging buffers every 2 s.
const HARD_TRIM_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(10);

fn should_run_hard_trim(
    now: std::time::Instant,
    last: Option<std::time::Instant>,
    cooldown: std::time::Duration,
) -> bool {
    last.is_none_or(|t| now.saturating_duration_since(t) >= cooldown)
}

// The governor can escalate faster than the periodic sampler. During the cooldown,
// allow another trim only when active direct-memory pressure lowers the actual cap.
fn admit_idle_trim(
    last: &mut Option<(std::time::Instant, u64)>,
    now: std::time::Instant,
    cap: u64,
    dmem: super::governor::Level,
) -> bool {
    if let Some((at, previous_cap)) = *last {
        let tighter = dmem != super::governor::Level::Green && cap < previous_cap;
        if !tighter && !should_run_hard_trim(now, Some(at), HARD_TRIM_COOLDOWN) {
            return false;
        }
    }
    *last = Some((now, cap));
    true
}

static LAST_HARD_TRIM: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);

/// Proactively trim cached idle UPLOAD staging buffers when combined OS residency pressure, low
/// non-local headroom (`< 512 MiB`), or low available host physical RAM (`< 384 MiB`) is active,
/// or when the direct-memory governor requests a tighter idle cap. Repeated trims at the same
/// cap respect `HARD_TRIM_COOLDOWN`. COM handles are released outside both locks.
pub(crate) fn trim_free_under_hard_pressure() -> u64 {
    let hard = upload_pool_pressure_active();
    let dmem = super::governor::upload_level();
    if !hard && dmem == super::governor::Level::Green {
        return 0;
    }
    let cap = idle_cap(resolved_steady_free_bytes(), hard, dmem);
    {
        let mut last = LAST_HARD_TRIM.lock().unwrap_or_else(|e| e.into_inner());
        if !admit_idle_trim(&mut last, std::time::Instant::now(), cap, dmem) {
            return 0;
        }
    }
    let freed = trim_free_to(cap);
    if freed > 0 {
        super::vram::record_hard_reclaim(false, 0, 0, 0, 0, freed);
    }
    freed
}

/// Drop every idle upload buffer held in `FREE` (outside the mutex) and return bytes freed.
pub(super) fn drain_free() -> u64 {
    let drained: Vec<Job> = {
        let mut g = FREE.lock().unwrap();
        std::mem::take(&mut *g)
    };
    let bytes = drained.iter().map(|j| j.bytes).sum();
    drop(drained);
    bytes
}

/// OOM recovery helper for [`take`]: always tries the driver first, drains idle upload buffers
/// and retries once if any were freed, then delegates to `reclaim_and_retry` (per-class `OomRest`
/// for `OomClass::Upload`). If resting (`None`), keeps the original OOM error so `upload_rounds`
/// retries the batch later without starving or losing stores.
fn take_with_oom_recovery<T, E>(
    req_bytes: u64,
    cap_bytes: u64,
    mut try_create: impl FnMut() -> Result<T, E>,
    drain_idle: impl FnOnce() -> u64,
    reclaim_and_retry: impl FnOnce(&mut dyn FnMut() -> Result<T, E>) -> Option<Result<T, E>>,
    is_oom: impl Fn(&E) -> bool,
) -> Result<T, E> {
    static UPLOAD_OOM_LOGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let first = try_create();
    let Err(err) = first else { return first };
    if !is_oom(&err) {
        return Err(err);
    }
    let freed_idle = drain_idle();
    let mut after_idle = Err(err);
    if freed_idle > 0 {
        let retry_idle = try_create();
        match retry_idle {
            ok @ Ok(_) => return ok,
            Err(e2) if !is_oom(&e2) => return Err(e2),
            Err(e2) => after_idle = Err(e2),
        }
    }
    let mut outcome_label = "rested";
    let final_res = match reclaim_and_retry(&mut try_create) {
        Some(r) => {
            outcome_label = if r.is_ok() { "reclaimed_ok" } else { "reclaimed_oom" };
            r
        }
        None => after_idle,
    };
    let n = UPLOAD_OOM_LOGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        crate::xlog_info!(
            "D3D12.X: texture upload take OOM #{n}: req_bytes={req_bytes} cap_bytes={cap_bytes} freed_idle={freed_idle} outcome={outcome_label}",
        );
    }
    final_res
}

/// A job whose buffer takes `bytes` bytes.
unsafe fn take(dev: &ID3D12Device, bytes: u64) -> Result<Job, String> {
    let key = dev.as_raw() as usize;
    {
        let mut g = FREE.lock().unwrap();
        let best = g.iter().enumerate().filter(|(_, j)| j.dev == key && j.bytes >= bytes).min_by_key(|(_, j)| j.bytes).map(|(i, _)| i);
        if let Some(i) = best {
            return Ok(g.swap_remove(i));
        }
    }
    let e = |x: windows::core::Error| format!("texture upload: {x}");
    let _create = super::texture_cost::send_part(super::texture_cost::Part::SendCreate);
    let cap = capacity(bytes).ok_or("texture upload buffer size overflow")?;
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
    list.Close().map_err(e)?;
    let _ = list.SetName(windows::core::w!("ucl texture upload list"));
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: cap,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    let create_res = take_with_oom_recovery(
        bytes,
        cap,
        || {
            buf = None;
            super::title_textures::own_work(|| {
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buf)
            })
        },
        || drain_free(),
        |retry| {
            super::vram::reclaim_and_retry_for_as(
                dev.as_raw(),
                super::vram::OomClass::Upload,
                super::vram::OomCaller::Upload,
                retry,
                |r| r.is_ok(),
            )
        },
        |err| err.code() == windows::Win32::Foundation::E_OUTOFMEMORY,
    );
    create_res.map_err(e)?;
    let buf = buf.ok_or("texture upload buffer")?;
    let mut p: *mut c_void = std::ptr::null_mut();
    buf.Map(0, None, Some(&mut p)).map_err(e)?;
    Ok(Job { dev: key, alloc, list, buf, ptr: p as *mut u8, bytes: cap, targets: Vec::new() })
}

/// Whether `FREE` is currently unlocked (used by destruction-callback tests to verify destination
/// resources are never dropped while holding `FREE`).
#[cfg(test)]
pub(super) fn free_is_unlocked_for_test() -> bool {
    FREE.try_lock().is_ok()
}

/// Allocate or recycle an upload `Job` of at least `bytes` capacity (tests).
#[cfg(test)]
pub(super) unsafe fn take_for_test(dev: &ID3D12Device, bytes: u64) -> Result<Job, String> {
    take(dev, bytes)
}

/// The GPU is done with `job`. Destination references are dropped before taking `FREE` so cached
/// idle jobs never pin textures and COM `Release` never runs under `FREE`.
pub(super) fn give_back(mut job: Job) {
    let targets = std::mem::take(&mut job.targets);
    drop(targets);
    let hard = upload_pool_pressure_active();
    let steady = resolved_steady_free_bytes();
    let dmem = super::governor::upload_level();
    let cap = idle_cap(steady, hard, dmem);
    let mut dropped = Vec::new();
    {
        let mut g = FREE.lock().unwrap();
        debug_assert!(job.targets.is_empty(), "cached upload job must not retain destination targets");
        g.push(job);
        // (the biggest goes first: one burst does not keep its buffers for good)
        while g.iter().map(|j| j.bytes).sum::<u64>() > cap {
            let Some(i) = g.iter().enumerate().max_by_key(|(_, j)| j.bytes).map(|(i, _)| i) else { break };
            dropped.push(g.swap_remove(i));
        }
    }
    let trimmed_bytes: u64 = dropped.iter().map(|j| j.bytes).sum();
    drop(dropped);
    if (hard || dmem != super::governor::Level::Green) && trimmed_bytes > 0 {
        super::vram::record_hard_reclaim(false, 0, 0, 0, 0, trimmed_bytes);
    }
}

/// Upload `items` on `queue` (a DIRECT one): the ones that could not be (with why), and the job to
/// give back once `queue` is past here (None: nothing was submitted).
pub(super) unsafe fn submit(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[Item]) -> Result<(Vec<(usize, String)>, Option<Job>, u64), String> {
    submit_prepared(queue, prepare(dev, items))
}

// Keep the plan tied to the exact immutable item slice (including resource references,
// changed ranges and mapped mip mask). Never cache a pointer to title memory or its bytes.
pub(super) struct Prepared<'a> {
    dev: &'a ID3D12Device,
    items: &'a [Item],
    hashes_fresh: Vec<bool>,
    failed: Vec<(usize, String)>,
    pieces: Vec<Piece>,
    work: Vec<Work>,
    bytes: u64,
}

pub(super) unsafe fn prepare<'a>(dev: &'a ID3D12Device, items: &'a [Item]) -> Prepared<'a> {
    prepare_with_fresh(dev, items, Vec::new())
}

pub(super) unsafe fn prepare_with_fresh<'a>(
    dev: &'a ID3D12Device,
    items: &'a [Item],
    hashes_fresh: Vec<bool>,
) -> Prepared<'a> {
    let _plan = super::texture_cost::send_part(super::texture_cost::Part::SendPlan);
    let (mut failed, mut pieces, mut bytes) = (Vec::new(), Vec::with_capacity(items.len()), 0u64);
    let mut slice_ranges = Vec::new();
    let mut part_spans = Vec::new();
    let mut part_rects = Vec::new();
    for (k, it) in items.iter().enumerate() {
        let (n, at) = (pieces.len(), bytes);
        if let Err(e) = plan_item_with_scratch(dev, k, it, &mut bytes, &mut pieces, &mut slice_ranges, &mut part_spans, &mut part_rects) {
            pieces.truncate(n);
            bytes = at;
            failed.push((k, e));
        }
    }
    let work = work_of(items, &pieces);
    Prepared { dev, items, hashes_fresh, failed, pieces, work, bytes }
}

/// Result of [`submit_prepared_validated`]: either submitted (with optional in-flight `Job`) or
/// aborted fail-closed right under `queue`'s `queue_submit::with` turn before `ExecuteCommandLists`.
pub(super) enum SubmitPreparedOutcome<A> {
    Submitted((Vec<(usize, String)>, Option<Job>, u64)),
    Aborted(A),
}

pub(super) unsafe fn submit_prepared(
    queue: &ID3D12CommandQueue, prepared: Prepared<'_>,
) -> Result<(Vec<(usize, String)>, Option<Job>, u64), String> {
    match submit_prepared_validated(queue, prepared, || Ok::<(), std::convert::Infallible>(()))? {
        SubmitPreparedOutcome::Submitted(v) => Ok(v),
        SubmitPreparedOutcome::Aborted(never) => match never {},
    }
}

/// Submit a [`Prepared`] upload batch on `queue`, running `validate_at_queue_turn` strictly inside
/// `queue`'s final `queue_submit::with` turn immediately before `ExecuteCommandLists`. On
/// `Err(abort)`, skips `ExecuteCommandLists` completely, drops destination refs outside `FREE` via
/// [`give_back`], and returns `Ok(SubmitPreparedOutcome::Aborted(abort))`.
pub(super) unsafe fn submit_prepared_validated<A>(
    queue: &ID3D12CommandQueue,
    prepared: Prepared<'_>,
    validate_at_queue_turn: impl FnOnce() -> Result<(), A>,
) -> Result<SubmitPreparedOutcome<A>, String> {
    let Prepared { dev, items, hashes_fresh, failed, pieces, work, bytes } = prepared;
    if pieces.is_empty() {
        return Ok(SubmitPreparedOutcome::Submitted((failed, None, 0)));
    }
    let take_time = super::texture_cost::send_part(super::texture_cost::Part::SendTake);
    let mut job = take(dev, bytes)?;
    drop(take_time);
    let fill_time = super::texture_cost::send_part(super::texture_cost::Part::SendFill);
    fill_with_fresh(items, &pieces, &work, job.ptr, bytes, &hashes_fresh);
    drop(fill_time);
    use super::texture_cost::{send_note, SendCount};
    send_note([
        (SendCount::FillBytes, bytes),
        (SendCount::FillPieces, pieces.len() as u64),
        (SendCount::FillTasks, work.len() as u64),
        (SendCount::Shared, (bytes >= SHARE_FROM) as u64),
    ]);
    drop(work);
    let e = |x: windows::core::Error| format!("texture upload: {x}");
    let recorded = (|| {
        let reset_time = super::texture_cost::send_part(super::texture_cost::Part::SendReset);
        job.alloc.Reset().map_err(e)?;
        super::submit_markers::reset_ucl_list(dev, &job.list, &job.alloc, "tex-upload").map_err(e)?;
        drop(reset_time);
        let record_time = super::texture_cost::send_part(super::texture_cost::Part::SendRecord);
        record(&job.list, items, &pieces, &job.buf);
        drop(record_time);
        let _close = super::texture_cost::send_part(super::texture_cost::Part::SendClose);
        super::submit_markers::close_ucl_list(&job.list, super::submit_markers::OpKind::Copy).map_err(e)
    })();
    if let Err(e) = recorded {
        // (nothing runs it: the job goes, its list may be in any state)
        return Err(e);
    }
    debug_assert!(job.targets.is_empty(), "recycled upload job must not retain prior targets");
    job.targets.clear();
    // Retain one strong reference per referenced destination resource until `queue` passes the
    // upload fence; `pieces` is grouped by ascending `item` index from `plan_item`.
    for of_item in pieces.chunk_by(|a, b| a.item == b.item) {
        job.targets.push(items[of_item[0].item].res.clone());
    }
    // Hold `queue`'s submit turn across final ownership/generation re-validation and re-entrant
    // `sparse::pc_execute` so no cross-queue GPU write or physical rebind can slip between
    // fill/record and `ExecuteCommandLists`.
    let turn_time = super::texture_cost::send_part(super::texture_cost::Part::SendTurn);
    let turn = super::queue_submit::with(queue.as_raw() as usize, || {
        let validate_time = super::texture_cost::send_part(super::texture_cost::Part::SendValidate);
        validate_at_queue_turn()?;
        drop(validate_time);
        let _execute = super::texture_cost::send_part(super::texture_cost::Part::SendExecute);
        if super::unbound_write_check::on() {
            let own_uses: Vec<(usize, u32)> = pieces
                .iter()
                .map(|p| (items[p.item].res.as_raw() as usize, p.sub))
                .collect();
            super::unbound_write_check::check_own_upload(&own_uses);
        }
        super::sparse::pc_execute(queue, &job.list);
        Ok(())
    });
    drop(turn_time);
    match turn {
        Ok(()) => {
            send_note([
                (SendCount::IssuedBytes, bytes),
                (SendCount::IssuedPieces, pieces.len() as u64),
            ]);
            Ok(SubmitPreparedOutcome::Submitted((failed, Some(job), bytes)))
        }
        Err(abort) => {
            send_note([(SendCount::Aborted, 1)]);
            // `ExecuteCommandLists` was skipped while `job.list` is closed and unused: release
            // destination references outside `FREE` and return the upload buffer to the pool.
            give_back(job);
            Ok(SubmitPreparedOutcome::Aborted(abort))
        }
    }
}

#[cfg(test)]
mod tests;
