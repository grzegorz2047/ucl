//! Tiles of a window mapped in 64 MiB parts (`view_parts`).

use super::super::super::view_parts::{tests::Fake, Taken, ViewParts, NO_MEMORY, PART};
use super::*;

const PT: usize = PART / TILE;

/// A window of `parts` parts over a CPU view as large, mapped in parts.
unsafe fn views(parts: usize) -> Option<(Views, Fake)> {
    let mut v = Views::new(parts * PT)?;
    let f = Fake::default();
    let p = Arc::new(ViewParts::new(Box::new(f.clone())));
    assert_eq!(p.take(crate::gpu::recomp::GUARDED_FIRST as usize, v.w, parts * PART, &v.buf, true), Taken::Parts);
    v.s.parts = Some(p);
    Some((v, f))
}

impl Views {
    /// Tiles `k..k + n` asked for, as `ask` does from the window's start.
    fn ask_at(&mut self, k: usize, n: usize) {
        let (lo, hi) = (self.w + k * TILE, self.w + (k + n) * TILE);
        map_mirror(lo, hi - lo);
        MIRROR_ASKS.lock().unwrap().retain(|&t| t < lo || t >= hi);
        self.s.asks.extend((lo..hi).step_by(TILE));
    }
}

#[test]
fn a_tile_gets_memory_once_its_part_is_mapped() {
    unsafe {
        let Some((mut v, f)) = views(3) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        // the last tile of part 0, and the first two of part 2 (whose first needs part 1)
        let ks = [PT - 1, 2 * PT, 2 * PT + 1];
        for k in ks {
            v.commit(k, 1);
            v.write(k, 1, k as u64);
        }
        v.ask_at(PT - 1, 1);
        v.submit(&[]);
        assert_eq!(f.0.lock().unwrap().asked, [0]);
        f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
        v.ask_at(2 * PT, 2);
        v.submit(&[]);
        assert_eq!(f.0.lock().unwrap().asked, [0, 1, 2], "part 1 is refused, part 2 comes all the same");
        let (first, second) = (v.w + 2 * PART, v.w + 2 * PART + TILE);
        assert!(!v.s.mapped.contains_key(&first) && v.s.refused.contains(&first), "no memory next to a part that is not ready");
        assert!(v.s.mapped.contains_key(&second) && v.s.no_memory.is_none());
        v.submit(&[]);
        assert_eq!(f.0.lock().unwrap().asked, [0, 1, 2], "the kernel is left alone for a while");
        let buf = v.buf.clone();
        // there is memory again: the tiles refused get theirs without being asked for anew
        f.0.lock().unwrap().refuse.clear();
        std::thread::sleep(std::time::Duration::from_millis(150));
        v.submit(&[]);
        assert!(v.s.mapped.contains_key(&first) && v.s.mapped.contains_key(&second));
        for k in ks {
            assert!(v.gpu_bytes(&buf, k * TILE, TILE) == v.cpu_tile(k), "tile {k}");
        }
        assert_eq!(f.0.lock().unwrap().asked, [0, 1, 2, 1]);
    }
}

#[test]
fn page_views_wait_for_the_part_too() {
    unsafe {
        let Some((mut v, f)) = views(2) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let ctrl = v.attach_fake_gpu();
        let k = PT + 3;
        v.commit(k, 1);
        v.write(k, 1, 5);
        f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
        v.ask_at(k, 1);
        v.submit(&[]);
        let w = v.w + k * TILE;
        assert!(!v.s.mapped.contains_key(&w) && !v.s.is_view_live_or_leaving(w));
        assert!(v.s.sent_tiles.borrow().is_empty());
        f.0.lock().unwrap().refuse.clear();
        std::thread::sleep(std::time::Duration::from_millis(150));
        v.submit(&[]);
        assert!(v.s.mapped.contains_key(&w) || v.s.is_view_live_or_leaving(w));
        drop(ctrl);
    }
}

#[test]
fn an_unmap_where_nothing_is_mapped_is_not_sent() {
    unsafe {
        let Some((mut v, f)) = views(2) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _ctrl = v.attach_fake();
        let (buf, w) = (v.buf.clone(), v.w);
        assert!(v.s.tile_open(w));
        v.s.unmap_tiles(&buf, w, &[w + TILE, w + PART + TILE]);
        assert_eq!(*v.s.sent_tiles.borrow(), [(v.gpu_va(w + TILE), true)]);
        v.s.unmap_tiles(&buf, w, &[w + PART + TILE]);
        assert_eq!(v.s.sent_tiles.borrow().len(), 1);
        assert_eq!(f.0.lock().unwrap().asked, [0]);
        assert!(v.s.signal());
    }
}

/// Memory a title places a buffer on without a CPU view behind it, and tiles listed only.
#[test]
fn own_tiles_wait_for_the_part_too() {
    unsafe {
        let Some((mut v, f)) = views(2) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
        let (a, b) = (v.w + TILE, v.w + PART + TILE);
        for t in [a, b] {
            v.s.ensure_mapped(t, TILE, |_| (0, 0));
        }
        assert!(v.s.mapped.contains_key(&a) && !v.s.mapped.contains_key(&b));
        v.s.ensure_listed(b, TILE);
        let mut reused = Vec::new();
        assert_eq!(v.s.materialize(b, TILE, true, &mut reused), (0, 1));
        assert!(v.s.mapped[&b].pool == LAZY && v.s.no_memory.is_none());
        f.0.lock().unwrap().refuse.clear();
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(v.s.materialize(b, TILE, true, &mut reused), (1, 0));
        v.s.flush_pending();
        assert!(v.s.wait_for(v.s.value));
    }
}

/// The driver was at work on a range: the tile is shown at the next submit, whatever else
/// happened to it, and Wine is asked once in a submit only.
#[test]
fn a_busy_driver_is_asked_again_at_the_next_submit() {
    use super::super::super::page_view::{DropReq, MapReq, ViewInfo, ViewMaker, ViewRef};
    struct Busy(Arc<std::sync::Mutex<(bool, usize)>>, Box<dyn ViewMaker>);
    impl ViewMaker for Busy {
        fn query(&self) -> Result<ViewInfo, i32> {
            self.1.query()
        }
        fn map(&mut self, reqs: &[MapReq], out: &mut Vec<ViewRef>) -> Result<(), i32> {
            let mut s = self.0.lock().unwrap();
            s.1 += 1;
            if s.0 {
                *out = vec![ViewRef::BUSY; reqs.len()];
                return Ok(());
            }
            self.1.map(reqs, out)
        }
        fn drop_views(&mut self, reqs: &[DropReq], out: &mut Vec<bool>) -> Result<usize, i32> {
            self.1.drop_views(reqs, out)
        }
        fn read(&self, at: u64, out: &mut [u8]) -> bool {
            self.1.read(at, out)
        }
        fn mapping_queued(&mut self, at: u64, unmap: bool, fence: &ID3D12Fence, value: u64) {
            self.1.mapping_queued(at, unmap, fence, value)
        }
    }
    unsafe {
        let Some(mut v) = Views::new(600) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _ctrl = v.attach_fake_gpu();
        let state = Arc::new(std::sync::Mutex::new((true, 0)));
        let pv = v.s.page_views.as_mut().unwrap();
        let (inner, _) = super::super::super::page_view::fake::FakeViewMaker::new();
        let real = std::mem::replace(&mut pv.maker, Box::new(inner));
        pv.maker = Box::new(Busy(state.clone(), real));
        // no video memory for another tile either: only a view can show the pages
        v.s.mirror_cap = 0;
        let n = 520;
        v.commit(0, n);
        v.write(0, n, 3);
        v.ask(n);
        v.submit(&[]);
        assert_eq!(state.lock().unwrap().1, 1, "three batches, one call");
        let pv = v.s.page_views.as_ref().unwrap();
        assert!(pv.maker_refused.is_empty() && pv.live.is_empty());
        state.lock().unwrap().0 = false;
        for _ in 0..4 {
            v.submit(&[]);
        }
        let pv = v.s.page_views.as_ref().unwrap();
        assert_eq!(pv.live.len() + pv.leaving.len(), n, "all shown, with no pool tile to be had");
        assert!(v.s.mapped.is_empty());
    }
}

/// Calls that get their views, but only after a wait each: one of a submit may wait, no more.
#[test]
fn only_the_first_call_of_a_submit_waits() {
    use super::super::super::page_view::{DropReq, MapReq, ViewInfo, ViewMaker, ViewRef};
    struct Slow(Arc<std::sync::atomic::AtomicUsize>, Box<dyn ViewMaker>, Arc<std::sync::atomic::AtomicUsize>);
    impl ViewMaker for Slow {
        fn query(&self) -> Result<ViewInfo, i32> {
            self.1.query()
        }
        fn map(&mut self, reqs: &[MapReq], out: &mut Vec<ViewRef>) -> Result<(), i32> {
            self.0.fetch_add(1, Ordering::Relaxed);
            self.1.map(reqs, out)
        }
        fn map_at_once(&mut self, reqs: &[MapReq], out: &mut Vec<ViewRef>) -> Result<(), i32> {
            self.2.fetch_add(1, Ordering::Relaxed);
            *out = vec![ViewRef::BUSY; reqs.len()];
            Ok(())
        }
        fn drop_views(&mut self, reqs: &[DropReq], out: &mut Vec<bool>) -> Result<usize, i32> {
            self.1.drop_views(reqs, out)
        }
        fn read(&self, at: u64, out: &mut [u8]) -> bool {
            self.1.read(at, out)
        }
        fn mapping_queued(&mut self, at: u64, unmap: bool, fence: &ID3D12Fence, value: u64) {
            self.1.mapping_queued(at, unmap, fence, value)
        }
    }
    unsafe {
        let Some((mut v, _f)) = views(1) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _ctrl = v.attach_fake_gpu();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hurried = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = || (calls.load(Ordering::Relaxed), hurried.load(Ordering::Relaxed));
        let pv = v.s.page_views.as_mut().unwrap();
        let (inner, _) = super::super::super::page_view::fake::FakeViewMaker::new();
        let real = std::mem::replace(&mut pv.maker, Box::new(inner));
        pv.maker = Box::new(Slow(calls.clone(), real, hurried.clone()));
        v.s.mirror_cap = 0;
        // four batches
        let n = 1000;
        v.commit(0, n);
        v.write(0, n, 3);
        v.ask(n);
        v.submit(&[]);
        // (no other when the first took all of the submit's time)
        assert!(matches!(seen(), (1, 0 | 1)), "four batches: one may wait, the next may not, then the driver is left alone: {:?}", seen());
        let pv = v.s.page_views.as_ref().unwrap();
        assert!(pv.maker_refused.is_empty() && !pv.live.is_empty() && pv.live.len() < n);
        // what is late again gets a tile of its own (`MirrorForce::Owed`): nothing is left out
        v.submit(&[]);
        assert!(matches!(seen(), (2, 0..=2)), "{:?}", seen());
        for k in 0..n {
            let w = v.w + k * TILE;
            assert!(v.s.mapped.contains_key(&w) || v.s.is_view_live_or_leaving(w), "tile {k}");
        }
    }
}

/// Submits, page remaps, unmaps and a kernel without memory now and then, in any order: a tile
/// has memory only where its part is mapped, the driver is not asked without end, and once there
/// is memory every tile shows what the title has there.
#[test]
fn remaps_and_refusals_in_any_order() {
    const PARTS: usize = 5;
    const POOL: usize = 4;
    for seed in [3u64, 0x5eed, 0xfeed_beef] {
        unsafe {
            let Some((mut v, f)) = views(PARTS) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let Some((pages, h)) = home_pages(POOL) else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let mut x = seed;
            // both sides of every border between parts
            let ks: Vec<usize> = (0..PARTS).flat_map(|p| [p * PT, p * PT + 1, (p + 1) * PT - 1]).collect();
            let mut has: Vec<Option<Option<usize>>> = vec![Some(None); ks.len()];
            for j in 0..POOL {
                std::ptr::write_bytes((h + j * TILE) as *mut u8, 0xc0 + j as u8, TILE);
            }
            for &k in &ks {
                v.commit(k, 1);
                v.write(k, 1, seed ^ k as u64);
            }
            // (asked for one by one on the way, so that parts come late, and none can be had at first)
            let mut wanted = vec![false; ks.len()];
            f.0.lock().unwrap().refuse.extend((0..PARTS as u32).map(|p| (p, Ok(NO_MEMORY))));
            let (start, mut last) = (std::time::Instant::now(), 0);
            for step in 0..120 {
                let (i, j) = (next(&mut x) as usize % ks.len(), next(&mut x) as usize % POOL);
                let at = v.w + ks[i] * TILE;
                let mut dirty = Vec::new();
                if !std::mem::replace(&mut wanted[i], true) {
                    v.ask_at(ks[i], 1);
                }
                match next(&mut x) % 8 {
                    0 | 1 => {
                        map_pages_at(at, &[[0, j as u32, 1]], h, POOL as u32);
                        has[i] = Some(Some(j));
                    }
                    2 => {
                        map_pages_at(at, &[[2, 0, 1]], h, POOL as u32);
                        has[i] = None;
                    }
                    3 => {
                        std::ptr::write_bytes((h + j * TILE) as *mut u8, step as u8, TILE);
                        dirty = (0..PAGES_PER_TILE).map(|p| h + j * TILE + p * PAGE).collect();
                    }
                    4 | 5 => {
                        f.0.lock().unwrap().refuse.insert(next(&mut x) as u32 % PARTS as u32, Ok(NO_MEMORY));
                    }
                    // (not before some were refused)
                    6 if step >= 40 => f.0.lock().unwrap().refuse.clear(),
                    _ => std::thread::sleep(std::time::Duration::from_millis(110)),
                }
                v.take_remaps(PARTS * PT);
                v.submit(&dirty);
                let d = f.0.lock().unwrap();
                for t in v.s.mapped.iter().filter(|(_, e)| e.pool != LAZY).map(|(&t, _)| t) {
                    let (part, first) = ((t - v.w) / PART, (t - v.w) % PART == 0);
                    assert!(d.given >> part & 1 == 1, "seed {seed} step {step}: tile {t:#x} has memory, its part is not mapped");
                    assert!(!first || part == 0 || d.given >> (part - 1) & 1 == 1, "seed {seed} step {step}: nor the part before {t:#x}");
                }
                last = d.asked.len();
            }
            // (each part once, and one call for it that is refused in 100 ms at most)
            assert!(last as u128 <= PARTS as u128 * (start.elapsed().as_millis() / 100 + 2), "seed {seed}: {last} calls");
            let (refused, given) = {
                let d = f.0.lock().unwrap();
                (d.refused, d.given)
            };
            assert!(refused >= 3 && given != 0, "seed {seed}: {refused} refusals and parts {given:#b} on the way test little");
            f.0.lock().unwrap().refuse.clear();
            for (i, _) in wanted.iter().enumerate().filter(|w| !w.1) {
                v.ask_at(ks[i], 1);
            }
            std::thread::sleep(std::time::Duration::from_millis(150));
            v.submit(&[]);
            v.submit(&[]);
            assert_eq!(f.0.lock().unwrap().given, (1 << PARTS) - 1, "seed {seed}: every part came in the end");
            let buf = v.buf.clone();
            for (i, &k) in ks.iter().enumerate() {
                let is = v.s.mapped.get(&(v.w + k * TILE)).is_some_and(|e| e.pool != LAZY);
                assert_eq!(is, has[i].is_some(), "seed {seed}: tile {k}");
                let want = match has[i] {
                    None => continue,
                    Some(None) => v.cpu_tile(k),
                    Some(Some(j)) => std::slice::from_raw_parts((h + j * TILE) as *const u8, TILE).to_vec(),
                };
                assert!(v.gpu_bytes(&buf, k * TILE, TILE) == want, "seed {seed}: what tile {k} shows ({:?})", has[i]);
            }
            let mut pages = pages;
            assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), POOL, pages.as_mut_ptr()), 1);
        }
    }
}

/// 16 windows, the view windows' buffers of four parts each.
fn small_view_windows() -> crate::gpu::uma::Uma {
    use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS};
    Uma::for_test_with_view_cap(16 << 20, 16 << 20, MAX_HEAP_WINDOWS, 4 * PART).expect("16-window aperture")
}

/// A window made on demand: in parts, as a whole when the kernel has no memory to change it, and
/// not at all when nobody knows what is mapped. Nothing of the last is ever open to the GPU.
#[test]
fn a_window_on_demand_that_cannot_be_had() {
    let u = small_view_windows();
    let k = crate::gpu::recomp::GUARDED_FIRST as usize;
    if !u.is_view_window(k) {
        return crate::gpu::recomp::runner::skip_test("the first guarded window is no view window here");
    }
    let base = u.window(k).0;
    for (adopt, made, open) in [(Ok(0), true, false), (Ok(NO_MEMORY), true, true), (Ok(-5), false, false), (Err(5), false, false)] {
        let f = Fake::default();
        f.0.lock().unwrap().adopt = Some(adopt);
        let p = ViewParts::new(Box::new(f.clone()));
        let mut mask = Box::new([7u32; 4]);
        unsafe {
            p.attach_mask(mask.as_mut_ptr(), [true, true]);
            let r = create_window_resource_in(&test_device(), &u, k, Some(&p), true);
            assert_eq!(r.is_ok(), made, "{adopt:?}");
            let seen = (mask.as_ptr().read_volatile(), mask.as_ptr().add(1).read_volatile());
            // (in parts: the first one is there from the start)
            assert_eq!(seen, if open { (u32::MAX, u32::MAX) } else { (made as u32, 0) }, "{adopt:?}");
            assert_eq!(p.ensure(base + TILE, 1), made, "{adopt:?}");
            assert_eq!(f.0.lock().unwrap().asked.len(), (made && !open) as usize, "{adopt:?}");
        }
    }
}

/// A window whose first part cannot be mapped is not made, as a refused shader access would read
/// there; a short lack of memory is waited for, and is no reason to never ask again.
#[test]
fn a_window_waits_for_its_first_part() {
    let u = small_view_windows();
    let k = crate::gpu::recomp::GUARDED_FIRST as usize;
    if !u.is_view_window(k) {
        return crate::gpu::recomp::runner::skip_test("the first guarded window is no view window here");
    }
    let dev = unsafe { test_device() };
    for (answer, comes, want) in [
        (Ok(NO_MEMORY), true, None),
        (Ok(NO_MEMORY), false, Some(NO_MEMORY_NOW)),
        (Err(5), false, Some(windows::Win32::Foundation::E_FAIL)),
    ] {
        let f = Fake::default();
        f.0.lock().unwrap().refuse.insert(0, answer);
        let p = ViewParts::new(Box::new(f.clone()));
        let mut mask = Box::new([7u32; 4]);
        let made = std::thread::scope(|s| unsafe {
            p.attach_mask(mask.as_mut_ptr(), [true, true]);
            if comes {
                s.spawn(|| {
                    let since = std::time::Instant::now();
                    while f.0.lock().unwrap().asked.is_empty() {
                        assert!(since.elapsed() < std::time::Duration::from_secs(10), "the first part is never asked for");
                        std::thread::yield_now();
                    }
                    f.0.lock().unwrap().refuse.clear();
                });
            }
            create_window_resource_in(&dev, &u, k, Some(&p), true)
        });
        assert_eq!(made.as_ref().err().map(|e| e.code()), want, "{answer:?} {comes}");
        assert_eq!(unsafe { mask.as_ptr().read_volatile() }, comes as u32, "{answer:?} {comes}");
        if want == Some(NO_MEMORY_NOW) {
            f.0.lock().unwrap().refuse.clear();
            assert!(unsafe { create_window_resource_in(&dev, &u, k, Some(&p), true) }.is_ok(), "it can be made later");
        }
    }
}

/// A buffer placed where a part could not be mapped, or no pool tile was to be had, gets its
/// memory later: also without a video memory budget, and also when another buffer's part never
/// comes.
#[test]
fn a_buffer_gets_the_memory_it_was_refused() {
    let _vram = crate::hle::d3d12x::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = crate::hle::d3d12x::vram::test_local_budget_global_lock();
    crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
    let _off = crate::hle::d3d12x::vram::set_test_local_budget(None, None);
    unsafe {
        let (base, mut s) = test_state_with_reserved(3 * PT);
        let f = Fake::default();
        let p = Arc::new(ViewParts::new(Box::new(f.clone())));
        let window = s.windows[0].1.clone();
        assert_eq!(p.take(crate::gpu::recomp::GUARDED_FIRST as usize, base, 3 * PART, &window, true), Taken::Parts);
        s.parts = Some(p);
        let dev = s.dev.clone();
        let (state, forgotten) = (Mutex::new(Some(s)), Mutex::new(Vec::new()));
        let (owed, count) = (Mutex::new(FxHashMap::<usize, OwedBuffer>::default()), AtomicUsize::new(0));
        let place = |k: usize, n: usize| {
            let mut at = std::ptr::null_mut();
            let create = |d: &D3D12_RESOURCE_DESC| {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).ok()?;
                at = r?.into_raw();
                Some((0, at))
            };
            let desc = buffer_desc((n * TILE) as u64);
            let placed = place_buffer_in_with_owed(&state, &forgotten, Some((&owed, &count)), base + k * TILE, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, create, |raw| {
                drop(ID3D12Resource::from_raw(raw))
            });
            assert_eq!(placed, Some((0, 0)));
            at as usize
        };
        let has = |raw: usize| state.lock().unwrap().as_ref().unwrap().buffers[&raw].len();
        // over the border of parts 0 and 1, the second of which the kernel has no memory for
        f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
        let a = place(PT - 1, 3);
        assert_eq!(has(a), 1);
        assert_eq!(owed.lock().unwrap().get(&a).map(|o| o.missing.clone()), Some(vec![base + PT * TILE, base + (PT + 1) * TILE]), "what it lacks is remembered");
        // four in part 0, with no pool tile to be had
        state.lock().unwrap().as_mut().unwrap().free.clear();
        FAIL_HEAPS.with(|h| h.set(100));
        let others: Vec<usize> = (0..4).map(|i| place(8 + 4 * i, 1)).collect();
        FAIL_HEAPS.with(|h| h.set(0));
        assert!(others.iter().all(|&b| has(b) == 0));
        assert_eq!(count.load(Ordering::Acquire), 5);
        // the pool has tiles again, the part is still refused
        retry_owed_buffers_in(&state, &forgotten, &owed, Some(&count), true);
        assert!(others.iter().all(|&b| has(b) == 1), "a part that does not come keeps nobody else waiting");
        assert_eq!((has(a), count.load(Ordering::Acquire)), (1, 1));
        // and now the part comes
        f.0.lock().unwrap().refuse.clear();
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert_eq!(retry_owed_buffers_in(&state, &forgotten, &owed, Some(&count), false), 2);
        assert_eq!((has(a), count.load(Ordering::Acquire)), (3, 0));
        for raw in others.into_iter().chain([a]) {
            let mut g = state.lock().unwrap();
            forget_in(g.as_mut().unwrap(), raw);
            drop(g);
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
        }
        let s = state.lock().unwrap().take().unwrap();
        s.wait_for(s.value);
        drop(s);
        VirtualFree(base as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
    }
}

/// A list is held back while a buffer it names lacks memory: what it writes is then in the
/// window's memory, and it is not let through when the memory does not come.
#[test]
fn a_list_waits_for_the_memory_of_its_buffers() {
    let uses = Uses::default();
    uses.note(1, 0xa);
    uses.note(1, 0xa);
    uses.note(2, 0xb);
    uses.bundle(3, 1);
    uses.bundle(3, 2);
    uses.bundle(4, 5);
    assert_eq!((uses.of([1]), uses.of([3, 2]), uses.of([4, 5])), (vec![0xa], vec![0xa, 0xb], vec![]));
    uses.forget(1);
    assert_eq!((uses.of([1]), uses.of([3])), (vec![], vec![0xa, 0xb]), "a bundle recorded anew was run before");

    let _vram = crate::hle::d3d12x::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = crate::hle::d3d12x::vram::test_local_budget_global_lock();
    crate::hle::d3d12x::vram::reset_global_local_budget_for_test();
    let _off = crate::hle::d3d12x::vram::set_test_local_budget(None, None);
    unsafe {
        let (base, mut s) = test_state_with_reserved(2 * PT);
        let f = Fake::default();
        let p = Arc::new(ViewParts::new(Box::new(f.clone())));
        let window = s.windows[0].1.clone();
        assert_eq!(p.take(crate::gpu::recomp::GUARDED_FIRST as usize, base, 2 * PART, &window, true), Taken::Parts);
        s.parts = Some(p);
        let dev = s.dev.clone();
        let (state, forgotten) = (Mutex::new(Some(s)), Mutex::new(Vec::new()));
        let (owed, count) = (Mutex::new(FxHashMap::<usize, OwedBuffer>::default()), AtomicUsize::new(0));
        f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
        let mut raw = std::ptr::null_mut();
        let create = |d: &D3D12_RESOURCE_DESC| {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut r).ok()?;
            raw = r?.into_raw();
            Some((0, raw))
        };
        // (its second and third tile are in part 1)
        let desc = buffer_desc(3 * TILE as u64);
        let placed = place_buffer_in_with_owed(&state, &forgotten, Some((&owed, &count)), base + (PT - 1) * TILE, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, create, |r| {
            drop(ID3D12Resource::from_raw(r))
        });
        assert_eq!(placed, Some((0, 0)));
        let buffer = ID3D12Resource::from_raw(raw);
        let used = [raw as usize];
        let retry = || {
            retry_owed_buffers_in(&state, &forgotten, &owed, Some(&count), false);
        };
        // a list that names another buffer does not wait
        assert!(wait_in(|| buffers_lack(&owed, &[1]), std::time::Instant::now(), || panic!("nothing to wait for")));
        // the part does not come: the time is up, the list does not run
        let since = std::time::Instant::now();
        assert!(!wait_in(|| buffers_lack(&owed, &used), since + std::time::Duration::from_millis(250), retry));
        assert!((250..2000).contains(&since.elapsed().as_millis()), "{:?}", since.elapsed());
        // it comes while the list waits
        std::thread::scope(|t| {
            t.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(60));
                f.0.lock().unwrap().refuse.clear();
            });
            assert!(wait_in(|| buffers_lack(&owed, &used), std::time::Instant::now() + std::time::Duration::from_secs(20), retry));
        });
        assert!(owed.lock().unwrap().is_empty());
        // what the list writes over the border of the parts is what the window has there
        let made = |ty, state| {
            let mut d = buffer_desc(3 * TILE as u64);
            d.Flags = D3D12_RESOURCE_FLAG_NONE;
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, state, None, &mut r).expect("buffer");
            let r = r.expect("buffer");
            let mut at = std::ptr::null_mut();
            r.Map(0, None, Some(&mut at)).expect("Map");
            (r, std::slice::from_raw_parts_mut(at as *mut u8, 3 * TILE))
        };
        let (up, bytes) = made(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let (back, got) = made(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i / 251 + i) as u8 | 1;
        }
        let mut s = state.lock().unwrap().take().unwrap();
        for (dst, dst_off, src, src_off) in [(&buffer, 0, &up, 0), (&back, 0, &window, ((PT - 1) * TILE) as u64)] {
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
            list.CopyBufferRegion(dst, dst_off, src, src_off, 3 * TILE as u64);
            list.Close().expect("Close");
            s.flush_pending();
            crate::hle::d3d12x::real::native_queue_execute(&s.queue, &list.cast::<ID3D12CommandList>().expect("list"));
            s.signal();
            s.wait_for(s.value);
        }
        assert!(got == bytes, "every byte the list wrote is in the window");
        forget_in(&mut s, raw as usize);
        drop(buffer);
        s.wait_for(s.value);
        drop(s);
        VirtualFree(base as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
    }
}

/// A single value the GPU writes has memory of its own when the pool has none left: a tile kept
/// for that. When those are used up too, the list may not run.
#[test]
fn a_single_value_never_goes_into_shared_zeros() {
    unsafe {
        let Some((mut v, _f)) = views(1) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _ctrl = v.attach_fake_gpu();
        v.commit(0, 2);
        v.write(0, 2, 9);
        let (w, c, q) = (v.w, v.c, v.title.clone());
        let _ = v.s.before_execute_on(&q, &[], PAGE);
        assert_eq!(v.s.imm_reserve.len(), IMM_RESERVE, "kept while there is memory");
        let buf = v.buf.clone();
        {
            let _none = NoTilesGuard::on();
            let _ = v.insert_live_view(w, c);
            note_imm_tiles(w + 0x20, 8);
            let _ = v.s.before_execute_on(&q, &[], PAGE);
            assert!(v.s.mapped.contains_key(&w) && !v.s.refused.contains(&w));
            assert_eq!(v.s.imm_reserve.len(), IMM_RESERVE - 1);
            v.gpu_fill(&q, 0x20, &7u64.to_le_bytes());
            let mut want = v.cpu_tile(0);
            want[0x20..0x28].copy_from_slice(&7u64.to_le_bytes());
            assert!(v.gpu_bytes(&buf, 0, TILE) == want, "the value, and the rest of the tile as the title has it");
            assert!(v.gpu_bytes(&buf, 5 * TILE, TILE).iter().all(|&b| b == 0), "a tile without memory still reads zeros");
            // none left
            v.s.imm_reserve.clear();
            let _ = v.insert_live_view(w + TILE, c + TILE);
            assert!(!v.s.give_imm_tiles(&[w, w + TILE]));
            assert!(!v.s.mapped.contains_key(&(w + TILE)));
        }
        assert!(v.s.give_imm_tiles(&[w, w + TILE]) && v.s.mapped.contains_key(&(w + TILE)));
        forget_imm_tiles(w, 2 * TILE);
        // no address space for the empty source: no memory, and no link that means something else
        NO_SOURCE_FAILS.with(|c| c.set(true));
        let far = w + 7 * TILE;
        crate::hle::kernelx::mirrors::set_for_watch_test(far, 0, 0);
        let got = v.s.give_imm_tiles(&[far]);
        NO_SOURCE_FAILS.with(|c| c.set(false));
        assert!(!got && !v.s.mirror_src.contains_key(&far) && !v.s.mapped.contains_key(&far));
        assert!(v.s.give_imm_tiles(&[far]) && v.s.mapped.contains_key(&far));
        crate::hle::kernelx::mirrors::unset_for_watch_test(far);
    }
}

/// An address that could not be reserved is tried for again; once there, it is one for all.
#[test]
fn a_failed_reservation_is_not_kept() {
    let (once, tries) = (ReservedOnce::new(), std::sync::atomic::AtomicUsize::new(0));
    let reserve = |at: usize| {
        tries.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(20));
        at
    };
    assert_eq!((once.get(|| reserve(0)), once.get(|| reserve(0))), (0, 0));
    let all: Vec<usize> = std::thread::scope(|s| {
        let of: Vec<_> = (1..=8).map(|k| s.spawn({ let (once, reserve) = (&once, &reserve); move || once.get(|| reserve(k * TILE)) })).collect();
        of.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(all[0] != 0 && all.iter().all(|&at| at == all[0]), "{all:x?}");
    assert_eq!((once.get(|| reserve(0)), tries.load(Ordering::Relaxed)), (all[0], 3), "reserved once");
}

/// A tile that a list writes a value into shows its new page before the list runs, however many
/// other changed pages wait: the value would go when the tile's turn came.
#[test]
fn a_single_value_lands_in_the_page_shown_now_behind_a_long_queue() {
    struct Pin(Option<bool>);
    impl Drop for Pin {
        fn drop(&mut self) {
            TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _pin = Pin(TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.get()));
    for (pin, others) in [(false, MIRROR_ASKS_MAX - 1), (false, MIRROR_ASKS_MAX), (true, MIRROR_ASKS_MAX - 1), (true, MIRROR_ASKS_MAX + 4)] {
        TEST_GPU_WRITTEN_MIRROR_PIN_OVERRIDE.with(|c| c.set(Some(pin)));
        unsafe {
            let Some((mut v, _f)) = views(1) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let Some((mut pages, h)) = home_pages(2) else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (w, q, buf) = (v.w, v.title.clone(), v.buf.clone());
            let (a, mut b) = (super::gpu_views::fill_tile(h, 70), super::gpu_views::fill_tile(h + TILE, 71));
            map_pages_at(w, &[[0, 0, 1]], h, 2);
            v.ask(1);
            v.take_remaps(1);
            v.submit(&[]);
            assert!(v.gpu_bytes(&buf, 0, TILE) == a, "the first page");
            // recorded, then another page is mapped there
            map_pages_at(w, &[[0, 1, 1]], h, 2);
            v.s.remaps = (1..=others).map(|k| k * TILE).collect();
            v.take_remaps(1);
            assert_eq!(v.s.remaps.last(), Some(&w));
            v.s.imm_due = vec![w];
            v.submit(&[]);
            assert_eq!(v.s.remaps.len(), others.saturating_sub(MIRROR_ASKS_MAX), "the others keep their turn");
            v.gpu_fill(&q, 0x20, &7u64.to_le_bytes());
            b[0x20..0x28].copy_from_slice(&7u64.to_le_bytes());
            assert!(v.gpu_bytes(&buf, 0, TILE) == b, "pin {pin}, {others} others: the value in the second page");
            v.submit(&[]);
            assert!(v.s.remaps.is_empty());
            assert!(v.gpu_bytes(&buf, 0, TILE) == b, "pin {pin}, {others} others: and it stays");
            assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
            v.take_remaps(1);
        }
    }
}

/// A tile nothing asks for any more when a list writes a value into it (its memory was given back
/// since) is linked for that alone. A page mapped there later reaches it all the same, and whoever
/// asks for it then sees that page.
#[test]
fn a_tile_linked_for_a_single_value_follows_its_page() {
    unsafe {
        let Some((mut v, _f)) = views(1) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let Some((mut pages, h)) = home_pages(2) else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let (w, buf) = (v.w, v.buf.clone());
        let (a, b) = (super::gpu_views::fill_tile(h, 72), super::gpu_views::fill_tile(h + TILE, 73));
        map_pages_at(w, &[[0, 0, 1]], h, 2);
        assert!(!MIRROR_ASKED.contains(w));
        v.s.imm_due = vec![w];
        v.submit(&[]);
        assert!(v.gpu_bytes(&buf, 0, TILE) == a, "the page shown then");
        map_pages_at(w, &[[0, 1, 1]], h, 2);
        v.take_remaps(1);
        v.ask(1);
        v.submit(&[]);
        assert!(v.gpu_bytes(&buf, 0, TILE) == b, "the page shown now");
        // one with no view behind it is not kept as asked for
        let none = v.w - TILE;
        assert!(v.s.give_imm_tiles(&[none]) && !MIRROR_ASKED.contains(none) && !v.s.mapped.contains_key(&none));
        assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        v.take_remaps(1);
    }
}

#[test]
fn zz_probe_reserved_sizes() {
    let dev = unsafe { test_device() };
    let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe {
        let _ = dev.CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, &mut va as *mut _ as *mut _, std::mem::size_of_val(&va) as u32);
        let _ = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut _, std::mem::size_of_val(&o) as u32);
    }
    println!("PROBE software {} va bits per resource {} process {} tiled tier {}", unsafe { software(&dev) }, va.MaxGPUVirtualAddressBitsPerResource, va.MaxGPUVirtualAddressBitsPerProcess, o.TiledResourcesTier.0);
    for mb in [64u64, 256, 512, 1024, 1536, 2047, 2048, 3072, 4095, 4096] {
        let mut r: Option<ID3D12Resource> = None;
        let e = unsafe { dev.CreateReservedResource(&buffer_desc(mb << 20), D3D12_RESOURCE_STATE_COMMON, None, &mut r) };
        println!("PROBE reserved {mb} MiB: {e:?}");
    }
    let mut keep = Vec::new();
    for i in 0..12 {
        let mut r: Option<ID3D12Resource> = None;
        let e = unsafe { dev.CreateReservedResource(&buffer_desc(1 << 30), D3D12_RESOURCE_STATE_COMMON, None, &mut r) };
        println!("PROBE 1 GiB number {i} kept: {e:?}");
        keep.push(r);
    }
}

unsafe fn zz_run(reserved: bool, timestamp: bool) {
    let dev = test_device();
    let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
    let mut heap: Option<ID3D12Heap> = None;
    dev.CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: TILE as u64, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS }, &mut heap).unwrap();
    let heap = heap.unwrap();
    let mut buf: Option<ID3D12Resource> = None;
    if reserved {
        dev.CreateReservedResource(&buffer_desc(4 * TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).unwrap();
        let at = D3D12_TILED_RESOURCE_COORDINATE { X: 1, ..Default::default() };
        let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, ..Default::default() };
        queue.UpdateTileMappings(buf.as_ref().unwrap(), 1, Some(&at), Some(&size), &heap, 1, Some(&D3D12_TILE_RANGE_FLAG_NONE), Some(&0), Some(&1), D3D12_TILE_MAPPING_FLAG_NONE);
    } else {
        dev.CreatePlacedResource(&heap, 0, &buffer_desc(TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut buf).unwrap();
    }
    let buf = buf.unwrap();
    let off = if reserved { TILE as u64 } else { 0 } + 0x40;
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let list: ID3D12GraphicsCommandList2 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
    let mut q: Option<ID3D12QueryHeap> = None;
    dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 16, NodeMask: 0 }, &mut q).unwrap();
    let q = q.unwrap();
    if timestamp {
        list.EndQuery(&q, D3D12_QUERY_TYPE_TIMESTAMP, 3);
        list.ResolveQueryData(&q, D3D12_QUERY_TYPE_TIMESTAMP, 3, 1, &buf, off);
    } else {
        let p = [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: buf.GetGPUVirtualAddress() + off, Value: 7 }];
        list.WriteBufferImmediate(1, p.as_ptr(), Some([D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT].as_ptr()));
    }
    list.Close().unwrap();
    println!("PROBE reserved {reserved} timestamp {timestamp}: recorded");
    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
    let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
    queue.Signal(&f, 1).unwrap();
    f.SetEventOnCompletion(1, Default::default()).unwrap();
    println!("PROBE reserved {reserved} timestamp {timestamp}: done, {:?}", dev.GetDeviceRemovedReason());
}
#[test]
fn zz_probe_run_placed_value() { unsafe { zz_run(false, false) } }
#[test]
fn zz_probe_run_placed_time() { unsafe { zz_run(false, true) } }
#[test]
fn zz_probe_run_reserved_value() { unsafe { zz_run(true, false) } }
#[test]
fn zz_probe_run_reserved_time() { unsafe { zz_run(true, true) } }
