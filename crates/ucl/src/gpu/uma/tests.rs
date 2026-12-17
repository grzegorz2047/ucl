#![cfg(feature = "t-core-host")]
use super::*;

/// Arena blocks come from UCL's pool while the title holds the rest of window 0, and go
/// back to it when freed.
#[test]
fn arena_blocks_come_from_the_pool_when_the_title_took_the_rest() {
    let u = Uma::with_windows(1, 8 << 20).unwrap();
    u.reserve_pool(4 * ARENA_BLOCK);
    // the pool is the window's end: the title's first allocation is still its start
    assert_eq!(u.pool.lock().unwrap().1, u.base() + (8 << 20));
    assert_eq!(u.alloc(GRAIN, GRAIN).map(|p| p as usize), Some(u.base()));
    // the title takes everything else
    let mut title = Vec::new();
    while let Some(p) = u.alloc(GRAIN, GRAIN) {
        title.push(p as usize);
    }
    assert!(u.alloc_in(0, ARENA_BLOCK, GRAIN).is_none());
    let (mut a, mut blocks) = (Arena::default(), Vec::new());
    for _ in 0..4 * (ARENA_BLOCK / 256) {
        a.take(&u, 200, 256, &mut blocks).expect("a piece from the pool");
    }
    assert_eq!(blocks.len(), 4);
    assert!(a.take(&u, 200, 256, &mut blocks).is_none(), "pool used up, the rest is the title's");
    for b in blocks.drain(..) {
        assert!(u.free(b));
    }
    let mut a = Arena::default();
    assert!(a.take(&u, 200, 256, &mut blocks).is_some(), "freed blocks are back in the pool");
}

/// Many small pieces share a block (aligned, disjoint); a large one gets its own.
#[test]
fn arena_cuts_blocks_into_aligned_pieces() {
    let u = Uma::with_windows(1, 4 << 20).unwrap();
    let (mut a, mut blocks) = (Arena::default(), Vec::new());
    let mut got = Vec::new();
    for k in 0..1000usize {
        let n = 16 + (k % 7) * 40;
        let p = a.take(&u, n, 256, &mut blocks).unwrap() as usize;
        assert_eq!(p % 256, 0);
        assert_eq!(u.window_of(p), Some(0));
        got.push((p, n));
    }
    got.sort_unstable();
    assert!(got.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "pieces overlap");
    // 1000 pieces of at most 256 aligned bytes: 1000 · 256 B = 4 blocks, not 1000 grains
    assert_eq!(blocks.len(), (1000 * 256usize).div_ceil(ARENA_BLOCK));
    let big = a.take(&u, ARENA_BLOCK, 256, &mut blocks).unwrap() as usize;
    assert_eq!(blocks.last(), Some(&big));
    for b in blocks {
        assert!(u.free(b));
    }
    assert_eq!(u.used(), 0);
}

#[test]
fn windows_are_4_gib_apart_and_allocations_stay_inside() {
    let u = Uma::with_windows(2, 4 << 20).unwrap();
    assert_eq!(u.base() % (MAX_WINDOWS * WINDOW), 0, "16 GiB alignment");
    assert_eq!((u.windows(), u.size()), (2, 8 << 20));
    let a = u.alloc(3 << 20, 0).unwrap() as usize;
    let b = u.alloc(3 << 20, 0).unwrap() as usize; // no room left in window 0
    assert_eq!(u.window_of(a), Some(0));
    assert_eq!(u.window_of(b), Some(1));
    assert_eq!(b, u.base() + WINDOW);
    assert_eq!((b >> 32) & 3, 1, "window from the high address bits");
    assert!(u.alloc_in(0, 2 << 20, 0).is_none(), "window 0 full");
    assert!(u.alloc(2 << 20, 0).is_none());
    unsafe { *(b as *mut u32) = 7 };
    assert!(u.free(a) && u.free(b));
    assert!(!u.contains(u.base() + (4 << 20)) && !u.contains(u.base() + 2 * WINDOW));
}

#[test]
fn alloc_free_coalesce() {
    // without UCL's arena pool (`Uma::new` takes it at the start of window 0)
    let u = Uma::with_windows(1, 16 << 20).unwrap();
    assert_eq!(u.base() & 0xFFFF_FFFF, 0, "4 GiB alignment");
    let a = u.alloc(100, 0).unwrap() as usize;
    let b = u.alloc(0x2_0000, 0).unwrap() as usize;
    let c = u.alloc(0x1_0000, 0x10_0000).unwrap() as usize;
    assert_eq!(a, u.base());
    assert_eq!(b, u.base() + GRAIN);
    assert_eq!(c % 0x10_0000, 0, "alignment");
    assert_eq!(u.used(), 4 * GRAIN);
    unsafe { *(b as *mut u32) = 0xDEAD };
    assert!(u.free(b) && !u.free(b) && !u.free(12345));
    assert!(u.free(a));
    // a + b coalesced: a 3-grain block fits at the base again, zeroed
    let d = u.alloc(3 * GRAIN, 0).unwrap() as usize;
    assert_eq!(d, u.base());
    assert_eq!(unsafe { *((d + GRAIN) as *const u32) }, 0);
    assert!(u.free(c) && u.free(d));
    assert_eq!(u.used(), 0);
    // everything merged back into one range
    assert!(u.alloc(16 << 20, 0).is_some());
}

/// Only handed-out blocks are the title's memory: an address in a window's range that is
/// not one (a PC GPU address by number) is not.
#[test]
fn title_addresses_are_blocks_handed_out() {
    let u = Uma::new(16 << 20).unwrap();
    let a = u.alloc(0x2_0000, 0).unwrap() as usize;
    assert!(u.is_title_address(a) && u.is_title_address(a + 0x1_FFFF));
    assert!(!u.is_title_address(a + 0x2_0000) && !u.is_title_address(u.base() + (8 << 20)));
    assert!(!u.is_title_address(u.base() - 1) && !u.is_title_address(u.base() + (32 << 20)));
    assert!(u.free(a));
    assert!(!u.is_title_address(a));
}

/// Game C's first reservation is 8 GiB + 4 MiB, more than windows 1..2 hold: it has to go
/// across window 0 without taking the room its 32-bit descriptor heaps need there.
#[test]
fn a_reservation_larger_than_windows_1_and_2_leaves_window_0_room_for_descriptor_heaps() {
    let u = Uma::for_runtime(16 << 20).unwrap();
    let big = 0x2_0041_0000;
    let r = u.sparse_reserve(big).unwrap();
    let heap = 442_368 * 32;
    let (d, ld) = u.sparse_alloc_in(0, heap, 256).expect("a descriptor heap in window 0");
    assert_eq!(u.window_of(d), Some(0));
    assert!(d + ld <= r || d >= r + big, "the heap is not inside the title's reservation");
    assert_ne!(d, u.base(), "no descriptor table at console address 0");
    let (x, _) = u.sparse_alloc(0x2_0000, 0).expect("the title's graphics memory after its reservation");
    assert!(x >= r + big || x + 0x2_0000 <= r);
    assert_eq!(u.sparse_release(x), Some(0x2_0000));
    assert_eq!(u.sparse_release(d), Some(ld));
    assert_eq!(u.sparse_release(r), Some(big));
    assert_eq!(u.sparse_used(), 0);
}

#[test]
fn sparse_first_fit_keeps_the_range_crossing_the_lower_bound() {
    let lo = WINDOW;
    let hi = lo + 10 * GRAIN;
    let mut ranges = (
        BTreeMap::from([
            (GRAIN, GRAIN),
            (lo - GRAIN, 4 * GRAIN),
            (lo + 4 * GRAIN, 4 * GRAIN),
            (hi, 4 * GRAIN),
        ]),
        BTreeMap::new(),
    );

    // The range that starts before lo wins over the later range.
    assert_eq!(take_sparse_in(&mut ranges, lo, hi, 2 * GRAIN, GRAIN, true), Some(lo));
    assert_eq!(ranges.0.get(&(lo - GRAIN)), Some(&GRAIN));
    assert_eq!(ranges.0.get(&(lo + 2 * GRAIN)), Some(&GRAIN));
    // The remaining one-grain hole is too small. The next aligned fit is later.
    assert_eq!(take_sparse_in(&mut ranges, lo, hi, 2 * GRAIN, 4 * GRAIN, true), Some(lo + 4 * GRAIN));
    let after = ranges.clone();
    assert_eq!(take_sparse_in(&mut ranges, lo, hi, 3 * GRAIN, GRAIN, true), None);
    assert_eq!(ranges, after);
}

#[test]
fn sparse_first_fit_skips_a_window_boundary_only_when_requested() {
    let lo = WINDOW - GRAIN;
    let hi = WINDOW + 2 * GRAIN;
    let ranges = BTreeMap::from([(GRAIN, GRAIN), (lo - GRAIN, 4 * GRAIN), (hi + GRAIN, GRAIN)]);
    let mut single = (ranges.clone(), BTreeMap::new());
    let mut cross = (ranges, BTreeMap::new());
    assert_eq!(take_sparse_in(&mut single, lo, hi, 2 * GRAIN, GRAIN, true), Some(WINDOW));
    assert_eq!(take_sparse_in(&mut cross, lo, hi, 2 * GRAIN, GRAIN, false), Some(lo));
}

#[test]
fn runtime_layout_places_sparse_in_0_to_2_and_committed_in_3() {
    let u = Uma::for_runtime(16 << 20).unwrap();
    assert_eq!(u.base() % (MAX_WINDOWS * WINDOW), 0);
    assert_eq!(u.shader_windows(), 4);
    assert_eq!(u.windows(), 1);
    assert!(u.is_sparse_window(0) && u.is_sparse_window(1) && u.is_sparse_window(2));
    assert!(u.is_committed_window(3));

    // Committed allocations land in window 3
    let c = u.alloc(0x2_0000, 0).unwrap() as usize;
    assert_eq!(u.window_of(c), Some(3));
    assert!(u.is_committed(c) && !u.is_sparse(c) && u.is_title_address(c));
    assert!(u.free(c));

    // First sparse_alloc lands in window 0, after the descriptor range
    let (a, la) = u.sparse_alloc(0x2_0000, 0).unwrap();
    assert_eq!(a, u.base() + GRAIN + DESC_HEADROOM);
    assert_eq!(la, 0x2_0000);
    assert_eq!(u.window_of(a), Some(0));
    assert!(u.is_sparse(a) && u.is_title_address(a));

    // sparse_alloc_in(0, ...) stays inside window 0
    let (d, ld) = u.sparse_alloc_in(0, 4096, 256).unwrap();
    assert_eq!(u.window_of(d), Some(0));
    assert_eq!(ld, GRAIN);

    // Large sparse_reserve prefers window 1+
    let r = u.sparse_reserve(256 << 20).unwrap();
    assert_eq!(u.window_of(r), Some(1));

    // Release and coalesce
    assert_eq!(u.sparse_release(a), Some(la));
    assert_eq!(u.sparse_release(d), Some(ld));
    assert_eq!(u.sparse_release(r), Some(256 << 20));
    assert_eq!(u.sparse_used(), 0);
    assert!(!u.is_title_address(a));

    // Allocations <= 4 GiB never straddle a window boundary, and DESC_HEADROOM is preserved
    let fill_w0 = WINDOW - DESC_HEADROOM - GRAIN;
    let (x, _) = u.sparse_alloc(fill_w0, GRAIN).unwrap();
    assert_eq!(x, u.base() + GRAIN + DESC_HEADROOM);
    let (y, _) = u.sparse_alloc(GRAIN, GRAIN).unwrap();
    assert_eq!(u.window_of(y), Some(1), "overflows to window 1 before touching window 0 descriptor headroom");
    let (desc, _) = u.sparse_alloc_in(0, GRAIN, GRAIN).unwrap();
    assert_eq!(u.window_of(desc), Some(0), "descriptor headroom in window 0 remains available");
    assert_eq!(u.sparse_release(x), Some(fill_w0));
    assert_eq!(u.sparse_release(y), Some(GRAIN));
    assert_eq!(u.sparse_release(desc), Some(GRAIN));
    assert_eq!(u.sparse_used(), 0);
    // Contiguous sparse windows 0..2 are reported as one OS watch region; window 3 as another.
    assert_eq!(u.watch_regions(), vec![(u.base(), 3 * WINDOW), (u.base() + 3 * WINDOW, 16 << 20)]);
}

/// Whether Windows has nothing at `p` (MEM_FREE: it may place an allocation there).
fn free_at(p: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(p as *const std::ffi::c_void, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && m.State == MEM_FREE
}

#[test]
fn runtime_layout_supports_eight_and_sixteen_heap_windows() {
    for windows in [8usize, MAX_HEAP_WINDOWS] {
        let u = Uma::for_runtime_windows(16 << 20, RUNTIME_COMMITTED_CAP, windows).expect("expanded UMA aperture");
        let aperture = windows * WINDOW;
        assert_eq!(u.base() % aperture, 0, "base must be {windows}*4 GiB aligned");
        assert!(u.base() + aperture <= (1usize << 40), "expanded aperture must fit below 40-bit VA limit");
        assert_eq!(u.shader_windows(), windows);
        assert_eq!(u.windows(), 1);
        // Sparse VA stays capped at 3 windows (12 GiB) so huge startup heaps stay off sparse VRAM.
        for k in 0..MAX_RUNTIME_SPARSE_WINDOWS {
            assert!(u.is_sparse_window(k), "window {k} should be sparse");
        }
        assert_eq!(u.committed_window(), Some(MAX_RUNTIME_SPARSE_WINDOWS));
        // 8 windows: the trailing windows stay unreserved; 16: views right after the coherent
        // window, the rest kept empty (and reserved: `sixteen_windows_reserve_the_whole_aperture`)
        let views = MAX_RUNTIME_SPARSE_WINDOWS + 1..MAX_RUNTIME_SPARSE_WINDOWS + 1 + view_windows(windows);
        for k in (MAX_RUNTIME_SPARSE_WINDOWS + 1)..windows {
            assert!(!u.is_sparse_window(k) && !u.is_committed_window(k), "window {k} holds no CPU memory");
            assert_eq!(u.is_view_window(k), views.contains(&k), "window {k}: a view window in 16 only");
        }
        let c = u.alloc(0x2_0000, 0).unwrap() as usize;
        assert_eq!(u.window_of(c), Some(MAX_RUNTIME_SPARSE_WINDOWS));
        assert!(u.free(c));
        // Window 1..2 hold large reservations while preserving window 0 descriptor headroom; >12 GiB overflows cleanly.
        let big = 2 * WINDOW;
        let r = u.sparse_reserve(big).expect("8 GiB reservation in sparse windows 1..2");
        assert_eq!(u.window_of(r), Some(1));
        assert!(u.sparse_reserve(4 * WINDOW).is_none(), "reservations beyond 12 GiB sparse cap must overflow to host RAM");
        let (d, ld) = u.sparse_alloc_in(0, GRAIN, GRAIN).expect("window 0 descriptor headroom intact");
        assert_eq!(u.window_of(d), Some(0));
        assert_eq!(u.sparse_release(d), Some(ld));
        assert_eq!(u.sparse_release(r), Some(big));
        assert_eq!(u.sparse_used(), 0);
        assert_eq!(
            u.watch_regions(),
            vec![
                (u.base(), MAX_RUNTIME_SPARSE_WINDOWS * WINDOW),
                (u.base() + MAX_RUNTIME_SPARSE_WINDOWS * WINDOW, 16 << 20),
            ]
        );
    }
}

/// The Series X run's plan (`UCL_UMA_WINDOWS=16`, 4095 MB, a 512 MB coherent window) and where
/// its first graphics memory goes: 3 sparse windows, the coherent one, 6 view windows, 6
/// empty, and its GPU heaps of 1172 / 2199 / 563 / 596 MB and its 38 MB view heap at the
/// addresses that run logged (0xf2e00000 into window 0). Nothing of the title memory size
/// goes into the plan: the Series S profile gets the same one.
#[test]
fn the_series_x_plan_is_pinned() {
    let u = Uma::for_runtime_windows(4095 << 20, RUNTIME_COMMITTED_CAP, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let b = u.base();
    assert_eq!(b % (MAX_HEAP_WINDOWS * WINDOW), 0);
    use WindowKind::*;
    let mut kinds = vec![Sparse(WINDOW), Sparse(WINDOW), Sparse(WINDOW), Committed(512 << 20)];
    kinds.extend([View(WINDOW); VIEW_WINDOWS]);
    kinds.extend([None; 6]);
    assert_eq!(u.kinds, kinds);
    assert_eq!((u.shader_windows(), u.windows(), u.size()), (16, 1, 512 << 20));
    assert_eq!(u.desc_range(), Some((b + GRAIN, b + GRAIN + DESC_HEADROOM)));
    assert_eq!((u.title_sparse_start(), u.sparse_end()), (b + 0x2001_0000, b + 3 * WINDOW));
    for (p, k) in [(0xf2e0_0000, Some(0)), (WINDOW + 0x140_0000, Some(1)), (3 * WINDOW, Some(3)), (3 * WINDOW + (512 << 20), Option::None), (4 * WINDOW, Some(4)), (10 * WINDOW, Option::None)] {
        assert_eq!(u.window_of(b + p), k, "{p:#x}");
    }
    // the GPU heaps (2 MB pages, rounded as `kernelx::VirtualAlloc` does), then the view heap
    let at: Vec<usize> = [1172usize, 2199, 563, 596].iter().map(|&mb| u.sparse_alloc((mb << 20).next_multiple_of(2 << 20), 2 << 20).unwrap().0 - b).collect();
    assert_eq!(at, [0x2020_0000, 0x6960_0000, WINDOW, WINDOW + (564 << 20)]);
    assert_eq!(u.sparse_alloc(0x260_0000, GRAIN).map(|(a, _)| a - b), Some(0xf2e0_0000));
    // the home of the Series X run's page pool (99776 pages: more than a window) goes where it went
    let pool = 99776 * GRAIN;
    let above = u.sparse_alloc_above(pool, GRAIN);
    assert_eq!(above.map(|(a, n)| (a - b, n)), Some((WINDOW + (1160 << 20), pool)));
    assert_eq!(u.sparse_release(above.unwrap().0), Some(pool));
    assert_eq!(u.sparse_alloc(pool, GRAIN), above);
}

/// Memory no shader addresses with 32 bits keeps out of window 0 while windows 1+ have room,
/// and gets window 0 when they have none; above a window it goes as `sparse_alloc`'s.
#[test]
fn sparse_alloc_above_keeps_window_0_for_the_title() {
    let u = Uma::for_runtime_windows(16 << 20, RUNTIME_COMMITTED_CAP, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let b = u.base();
    let (h, n) = u.sparse_alloc_above(664 << 20, GRAIN).unwrap();
    assert_eq!((h, n), (b + WINDOW, 664 << 20));
    // window 0 still has the room a 38 MB view heap needs after 2.9 GB of GPU heaps
    let heaps = u.sparse_alloc(2892 << 20, 2 << 20).unwrap();
    assert_eq!(u.window_of(heaps.0), Some(0));
    assert_eq!(u.sparse_alloc(0x260_0000, GRAIN).map(|(a, _)| u.window_of(a)), Some(Some(0)));
    let used = (2892 << 20) + 0x260_0000;
    assert_eq!(u.sparse_free_in(0), (WINDOW - 0x2001_0000 - used, WINDOW - 0x2020_0000 - used));
    assert_eq!(u.sparse_free_in(1), (WINDOW - (664 << 20), WINDOW - (664 << 20)));
    // windows 1..2 full: window 0
    let rest = u.sparse_reserve(2 * WINDOW - (664 << 20)).unwrap();
    assert_eq!(u.window_of(rest), Some(1));
    let (w0, _) = u.sparse_alloc_above(GRAIN, GRAIN).unwrap();
    assert_eq!(u.window_of(w0), Some(0));
    assert!(w0 >= u.title_sparse_start(), "never the descriptor headroom");
    assert!(u.sparse_alloc_above(WINDOW + GRAIN, GRAIN).is_none(), "no room above a window");
}

/// After physical page homes (`sparse_alloc_above`) take the start of window 1, a title
/// `sparse_reserve` of at most one window that no longer fits in window 1 lands wholly in
/// window 2 instead of straddling the window 1 / window 2 boundary; smaller reservations
/// still fit in window 1, fragmented windows 1+ still fall back to cross-window placement
/// without cluttering window 0, and overflow sizes return `None`.
#[test]
fn sparse_reserve_keeps_single_window_reservations_inside_one_window() {
    let u = Uma::for_runtime_windows(16 << 20, RUNTIME_COMMITTED_CAP, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let b = u.base();
    // Series S layout: 2892 MiB GPU heaps + 38 MiB view heap in window 0, 664 MiB homes in window 1.
    let (heaps, _) = u.sparse_alloc(2892 << 20, 2 << 20).unwrap();
    let (homes, _) = u.sparse_alloc_above(664 << 20, GRAIN).unwrap();
    let (view_heap, _) = u.sparse_alloc(0x260_0000, GRAIN).unwrap();
    assert_eq!((u.window_of(heaps), u.window_of(homes), u.window_of(view_heap)), (Some(0), Some(1), Some(0)));

    // A ~3.42 GiB reservation exceeds window 1's remaining 3432 MiB and lands wholly in window 2.
    let arena = 3500 << 20;
    let r = u.sparse_reserve(arena).expect("single-window reservation in window 2");
    assert_eq!(r, b + 2 * WINDOW);
    assert_eq!((u.window_of(r), u.window_of(r + arena - 1)), (Some(2), Some(2)));

    // Smaller reservations still fit in window 1's remaining tail without touching window 0.
    let small = 256 << 20;
    let s = u.sparse_reserve(small).expect("fits in window 1 tail");
    assert_eq!((u.window_of(s), u.window_of(s + small - 1)), (Some(1), Some(1)));

    for p in [s, r, homes] {
        assert!(u.sparse_release(p).is_some());
    }

    // Fragmented windows 1+ (2 GiB free at end of window 1 + 2 GiB free at start of window 2):
    // a 3 GiB reservation still succeeds via cross-window fallback in windows 1+ without touching window 0.
    let (w1_head, _) = u.sparse_alloc_above(2 << 30, GRAIN).unwrap();
    let (w2_head, _) = u.sparse_alloc_in(2, 2 << 30, GRAIN).unwrap();
    let (w2_tail, _) = u.sparse_alloc_in(2, 2 << 30, GRAIN).unwrap();
    assert_eq!(u.sparse_release(w2_head), Some(2 << 30));
    let cross = 3 << 30;
    let c = u.sparse_reserve(cross).expect("cross-window fallback in windows 1+");
    assert_eq!((u.window_of(c), u.window_of(c + cross - 1)), (Some(1), Some(2)));

    assert_eq!(u.sparse_reserve(usize::MAX), None);

    for p in [c, w2_tail, w1_head, view_heap, heaps] {
        assert!(u.sparse_release(p).is_some());
    }
    assert_eq!(u.sparse_used(), 0);
}

/// With 16 windows nothing of Windows' lands in the aperture: shaders read every window of
/// it, and a window without memory of its own once read whatever Windows had put there.
#[test]
fn sixteen_windows_reserve_the_whole_aperture() {
    let u = Uma::for_runtime_windows(16 << 20, RUNTIME_COMMITTED_CAP, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let base = u.base();
    let coh = u.committed_window().unwrap();
    let (c, c_len) = u.window(coh);
    // each window's start and end, the coherent window's uncommitted tail
    let mut probes: Vec<usize> = (0..MAX_HEAP_WINDOWS).flat_map(|k| [base + k * WINDOW, base + (k + 1) * WINDOW - 1]).collect();
    probes.push(c + c_len);
    for &p in &probes {
        assert!(!free_at(p), "{:#x} (window {}) is free: Windows may place memory there", p, (p - base) / WINDOW);
    }
    // the view windows and the empty ones are no CPU memory and nobody's write-watched region
    for k in coh + 1..MAX_HEAP_WINDOWS {
        let p = base + k * WINDOW + 0x1234;
        assert!(!u.contains(p) && !u.is_sparse(p) && !u.is_committed(p) && !u.is_gpu_copy(p) && !u.is_title_address(p), "window {k}");
        assert!(!u.is_sparse_window(k) && !u.is_committed_window(k));
        assert_eq!(u.window_of(p).is_some(), u.is_view_window(k), "window {k}: only view windows are windows of their own");
    }
    assert!(u.watch_regions().iter().all(|&(a, n)| a + n <= c + c_len), "{:x?}", u.watch_regions());
}

/// GPU views go to the view windows, window-aligned: one of 24 GiB fills them, and its
/// release gives the range back whole. The CPU view never goes there.
#[test]
fn view_windows_hold_gpu_views() {
    let u = Uma::for_runtime_windows(16 << 20, RUNTIME_COMMITTED_CAP, MAX_HEAP_WINDOWS).expect("16-window aperture");
    let first = (0..MAX_HEAP_WINDOWS).find(|&k| u.is_view_window(k)).expect("view windows");
    assert_eq!((first..MAX_HEAP_WINDOWS).filter(|&k| u.is_view_window(k)).count(), VIEW_WINDOWS);
    let g = u.view_reserve(VIEW_WINDOWS * WINDOW).expect("24 GiB in the view windows");
    assert_eq!(g, u.base() + first * WINDOW);
    assert!(u.view_reserve(GRAIN).is_none(), "the views are full");
    for x in [0, 0x1234, 5 * WINDOW + 0x10_0000, VIEW_WINDOWS * WINDOW - 1] {
        assert!(u.is_view(g + x) && u.is_title_address(g + x), "{x:#x}");
        assert_eq!(u.window_of(g + x), Some(first + x / WINDOW));
        assert!(!u.contains(g + x) && !u.is_sparse(g + x), "{x:#x}: the CPU cannot touch a GPU view");
        assert_eq!(u.view_reservation(g + x), Some((g, VIEW_WINDOWS * WINDOW)));
    }
    // a CPU view of the same size does not fit the sparse windows and never takes the views
    assert!(u.sparse_reserve(VIEW_WINDOWS * WINDOW).is_none());
    assert!(u.sparse_alloc(2 * WINDOW, GRAIN).is_some_and(|(a, n)| a + n <= u.base() + MAX_RUNTIME_SPARSE_WINDOWS * WINDOW));
    assert_eq!(u.view_release(g), Some(VIEW_WINDOWS * WINDOW));
    assert_eq!(u.view_release(g), None);
    assert!(!u.is_title_address(g) && u.is_view(g));
    // smaller views start at a window each, and their room comes back merged
    let a = u.view_reserve(GRAIN).unwrap();
    let b = u.view_reserve(WINDOW + GRAIN).unwrap();
    assert_eq!((a, b), (g, g + WINDOW));
    assert_eq!(u.view_release(a), Some(GRAIN));
    assert_eq!(u.view_release(b), Some(WINDOW + GRAIN));
    assert_eq!(u.view_reserve(VIEW_WINDOWS * WINDOW), Some(g));
    // no view windows below 16
    let four = Uma::for_runtime(16 << 20).unwrap();
    assert!(four.view_reserve(GRAIN).is_none() && (0..MAX_WINDOWS).all(|k| !four.is_view_window(k)));
}

#[test]
fn expanded_heap_window_shaders_translate_and_validate() {
    use crate::gpu::dxil::kernel::{translate, KernelOptions};
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{self, Options, HEAP_WINDOWS};
    let mut code = Vec::new();
    code.extend(encode("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)], None).unwrap());
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    for w in [8u32, MAX_HEAP_WINDOWS as u32] {
        // HLSL path accepts 8/16 with heap_windows, rejects without.
        assert!(recomp::translate(&code, &Options { mem_windows: w, heap_windows: false, ..Default::default() }).is_err());
        let t = recomp::translate(&code, &Options { mem_windows: w, heap_windows: true, ..Default::default() }).unwrap();
        assert!(t.hlsl.contains(&format!("ucl_w >= {w}u")), "HLSL must range-check against {w} windows");
        assert!(!t.hlsl.contains("mem4"), "root signature ABI stays at 4 root UAVs");
        // Direct DXIL path validates cleanly with 8/16 | HEAP_WINDOWS.
        translate(&code, KernelOptions { wave64: true, split: false, mem_windows: w | HEAP_WINDOWS, sampler_base: 0 }).unwrap();
    }
}

#[test]
fn expanded_runtime_layout_splits_large_coherent_heaps_across_multiple_windows() {
    // Legacy 4-window layout stays capped at 1 coherent window (4095 MiB).
    assert_eq!(coherent_window_sizes(6 << 30, 6 << 30, MAX_WINDOWS), vec![MAX_SIZE]);
    // 8- and 16-window layouts split >4 GiB coherent heaps across up to 5 / 7 committed windows
    // with exact remainder sizing while keeping sparse windows capped at 3 (12 GiB) and, with
    // 16, the 6 view windows free.
    let want = MAX_SIZE + (512 << 20);
    for w in [8usize, MAX_HEAP_WINDOWS] {
        assert_eq!(coherent_window_sizes(want, want, w), vec![MAX_SIZE, 512 << 20]);
        assert_eq!(coherent_window_sizes(5 * MAX_SIZE, 5 * MAX_SIZE, w).len(), 5);
    }
    assert_eq!(coherent_window_sizes(20 << 30, 20 << 30, 8).len(), 5);
    assert_eq!(coherent_window_sizes(20 << 30, 20 << 30, MAX_HEAP_WINDOWS).len(), 6);
    // a coherent need past 7 windows (as a `coherent_file` may keep) stops at 7: windows
    // 10..15 stay the views'
    assert_eq!(coherent_window_sizes(40 << 30, 40 << 30, MAX_HEAP_WINDOWS), vec![MAX_SIZE; 7]);
    assert_eq!(max_coherent_windows(MAX_WINDOWS), 1);
    assert_eq!(max_coherent_windows(8), 5);
    assert_eq!(max_coherent_windows(MAX_HEAP_WINDOWS), MAX_HEAP_WINDOWS - MAX_RUNTIME_SPARSE_WINDOWS - VIEW_WINDOWS);
    assert_eq!(max_coherent_bytes(MAX_HEAP_WINDOWS), 7 * MAX_SIZE);
    // Multi-window Uma::alloc seamlessly spills into the 2nd committed window.
    let u = Uma::with_windows(2, 8 << 20).unwrap();
    let a = u.alloc(6 << 20, GRAIN).unwrap() as usize;
    let b = u.alloc(6 << 20, GRAIN).unwrap() as usize;
    assert_eq!(u.window_of(a), Some(0));
    assert_eq!(u.window_of(b), Some(1));
    assert!(u.free(a) && u.free(b));
}

/// The coherent window's size is kept per `UCL_COHERENT_HEAPS` setting: the 4582 MB a run
/// with every GPU heap in the window stored in `uma_coherent.txt` does not size the window of
/// a run that sends them to the sparse windows, which has a file of its own. The file of every
/// heap stays one number, the only text builds before this one read in the same data folder.
#[test]
fn the_stored_coherent_need_is_the_one_of_the_heaps_setting() {
    let x = |route| coherent_file_name(route, false);
    assert_eq!(x(ALL_HEAPS), "uma_coherent.txt", "the file builds before read and write");
    assert_eq!(x("sparse:16"), "uma_coherent_sparse_16.txt", "no ':' in a Windows file name");
    assert_eq!(x("sparse"), "uma_coherent_sparse.txt");
    assert_eq!(x("off"), "uma_coherent_off.txt");
    // the Series S profile's own files, beside the Series X ones
    assert_eq!(coherent_file_name(ALL_HEAPS, true), "uma_coherent_lockhart.txt");
    assert_eq!(coherent_file_name("sparse:16", true), "uma_coherent_sparse_16_lockhart.txt");
    // default and >=6144 MiB budgets preserve the existing filenames, while reduced budgets
    // get a dedicated file so lowering title_memory_mb does not stay pinned to a larger window
    assert_eq!(coherent_file_name_for_budget(ALL_HEAPS, true, 0), "uma_coherent_lockhart.txt");
    assert_eq!(coherent_file_name_for_budget(ALL_HEAPS, true, 6_144), "uma_coherent_lockhart.txt");
    assert_eq!(coherent_file_name_for_budget(ALL_HEAPS, true, 4_096), "uma_coherent_lockhart_4096m.txt");
    assert_eq!(coherent_file_name_for_budget("sparse:16", true, 4_096), "uma_coherent_sparse_16_lockhart_4096m.txt");
    assert_eq!(coherent_file_name_for_budget(ALL_HEAPS, false, 13_824), "uma_coherent.txt");
    assert_eq!(coherent_file_name_for_budget(ALL_HEAPS, false, 8_192), "uma_coherent_8192m.txt");
    let names: Vec<String> = [false, true].iter().flat_map(|&s| [ALL_HEAPS, "off", "sparse", "sparse:16", "sparse:64"].map(|r| coherent_file_name(r, s))).collect();
    assert!(names.iter().enumerate().all(|(i, n)| !names[..i].contains(n)), "one file per setting and console: {names:?}");
    // what is written is what builds before wrote (`bytes.to_string()`) and parse
    // (`s.trim().parse::<usize>()`)
    let stored = (4582usize << 20).to_string();
    assert_eq!(stored.trim().parse::<usize>(), Ok(4582 << 20));
    assert_eq!(stored_need(&stored), 4582 << 20);
    assert_eq!(stored_need(&format!("{stored}\r\n")), 4582 << 20);
    assert_eq!(stored_need(""), 0);
    // a text that is no number reads as none, as builds before read it: it is written over
    // with a number at the run's first GPU heap
    assert_eq!(stored_need("4804575232 all\n105000000 sparse:16\n"), 0);
}

/// A run lowers the stored coherent size only with a setting that sends GPU heaps to the
/// sparse windows, and by half at most: with every heap in the window, a run that stayed in
/// the menu (1 GB asked of a full run's 4582 MB) leaves it as it is.
#[test]
fn only_the_sparse_heaps_settings_lower_the_stored_coherent_need() {
    let full = 4582usize << 20;
    assert_eq!(settled_need(ALL_HEAPS, full, 1 << 30), None, "the next run that loads a level needs all of it");
    assert_eq!(settled_need(ALL_HEAPS, full, 0), None);
    assert_eq!(settled_need("off", full, 0), None);
    assert_eq!(settled_need("sparse:16", full, 105 << 20), Some(full / 2), "half at most per run");
    assert_eq!(settled_need("sparse:16", full / 2, 105 << 20), Some(full / 4));
    assert_eq!(settled_need("sparse:16", 200 << 20, 105 << 20), Some(105 << 20));
    assert_eq!(settled_need("sparse", 64 << 20, 0), Some(32 << 20));
    assert_eq!(settled_need("sparse:16", 105 << 20, 105 << 20), None, "nothing to lower");
    assert_eq!(settled_need("sparse:16", 105 << 20, 200 << 20), None, "growing is note_coherent_need's");
}
