#![cfg(feature = "t-d3d12x-sparse")]
use super::*;
use std::collections::HashMap;
use windows::Win32::Graphics::Direct3D12::*;

const LOST: i32 = -5;
const IN_USE: i32 = -3;
const STALE: i32 = -2;
const BASE: usize = 0x10_0000_0000;
const V4: usize = GUARDED_FIRST as usize;

/// The driver as `radv_ps5_sparse_parts.h` describes it, as far as a caller can see it.
#[derive(Default)]
pub(in crate::hle::d3d12x) struct Driver {
    id: Option<Result<u64, i32>>,
    pub(in crate::hle::d3d12x) adopt: Option<Result<i32, i32>>,
    /// Answers other than OK, by part.
    pub(in crate::hle::d3d12x) refuse: HashMap<u32, Result<i32, i32>>,
    pub(in crate::hle::d3d12x) asked: Vec<u32>,
    /// The parts that are mapped, one bit each.
    pub(in crate::hle::d3d12x) given: u64,
    /// How often one was refused.
    pub(in crate::hle::d3d12x) refused: u32,
    adopted: Option<(u64, usize)>,
    /// A ready mask to look at in the middle of a call, and what its first window had.
    mask: Option<usize>,
    seen: Vec<u64>,
}

#[derive(Clone, Default)]
pub(in crate::hle::d3d12x) struct Fake(pub(in crate::hle::d3d12x) Arc<Mutex<Driver>>);

unsafe fn word(mask: usize, i: usize) -> u64 {
    let half = |k: usize| AtomicU32::from_ptr((mask as *mut u32).add(2 * i + k)).load(Ordering::Acquire) as u64;
    half(0) | half(1) << 32
}

impl PartMaker for Fake {
    fn there(&self) -> Result<(), i32> {
        Ok(())
    }
    fn id(&self, _: u64, _: usize) -> Result<u64, i32> {
        self.0.lock().unwrap().id.unwrap_or(Ok(77))
    }
    fn adopt(&self, va: u64, bytes: usize, id: u64) -> Result<i32, i32> {
        assert_eq!(id, 77);
        let mut d = self.0.lock().unwrap();
        d.adopted = Some((va, bytes));
        d.adopt.unwrap_or(Ok(OK))
    }
    fn prepare(&self, va: u64, bytes: usize, id: u64, part: u32) -> Result<i32, i32> {
        let mut d = self.0.lock().unwrap();
        assert_eq!((d.adopted, id), (Some((va, bytes)), 77), "the address, size and id it was adopted by");
        assert!((part as usize) < bytes.div_ceil(PART));
        d.asked.push(part);
        if let Some(m) = d.mask {
            let w = unsafe { word(m, 0) };
            d.seen.push(w);
        }
        let r = d.refuse.get(&part).copied().unwrap_or(Ok(OK));
        if r == Ok(OK) {
            d.given |= 1 << part;
        } else {
            d.refused += 1;
        }
        r
    }
}

fn buffer(bytes: usize) -> ID3D12Resource {
    let dev = super::super::sparse::device_for_view_parts_test();
    let mut r: Option<ID3D12Resource> = None;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    unsafe { dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.expect("a reserved buffer");
    r.unwrap()
}

fn fake() -> (Fake, ViewParts) {
    let f = Fake::default();
    (f.clone(), ViewParts::new(Box::new(f)))
}

fn asked(f: &Fake) -> Vec<u32> {
    std::mem::take(&mut f.0.lock().unwrap().asked)
}

#[test]
fn it_is_on_only_with_all_it_needs() {
    assert!(wanted(true, true, true, true, false));
    for out in [
        wanted(false, true, true, true, false),
        wanted(true, false, true, true, false),
        wanted(true, true, false, true, false),
        wanted(true, true, true, false, false),
        wanted(true, true, true, true, true),
    ] {
        assert!(!out);
    }
    if !crate::util::under_wine() {
        assert!(global().is_none());
        assert!(ensure(0, usize::MAX) && ensure(BASE, 1));
    }
}

#[test]
fn the_parts_an_access_needs() {
    assert_eq!(parts_of(0, 1), 0b1);
    assert_eq!(parts_of(PART - 1, 1), 0b1);
    assert_eq!(parts_of(PART - 1, 2), 0b11);
    assert_eq!(parts_of(PART, TILE), 0b11, "a part's first tile needs the part before");
    assert_eq!(parts_of(PART + TILE, TILE), 0b10);
    assert_eq!(parts_of(3 * PART + TILE - 1, 1), 0b1100);
    assert_eq!(parts_of(63 * PART + TILE, 1), 1 << 63);
    assert_eq!(parts_of(0, 64 * PART), u64::MAX);
}

#[test]
fn a_new_window_is_in_parts_whole_or_not_to_be_used() {
    let res = buffer(3 * PART);
    let size = 3 * PART;
    use Taken::*;
    let cases: [(Option<Result<u64, i32>>, Option<Result<i32, i32>>, Taken); 9] = [
        (None, None, Parts),
        // asking changed nothing
        (Some(Ok(0)), None, Whole),
        (Some(Err(UNSUPPORTED)), None, Whole),
        // refused before anything was changed
        (None, Some(Ok(UNSUPPORTED)), Whole),
        (None, Some(Ok(NO_MEMORY)), Whole),
        // no telling what is mapped
        (None, Some(Ok(LOST)), Unusable),
        (None, Some(Ok(IN_USE)), Unusable),
        (None, Some(Ok(STALE)), Unusable),
        (None, Some(Err(0xC000_00BBu32 as i32)), Unusable),
    ];
    for (id, adopt, want) in cases {
        let (f, p) = fake();
        (f.0.lock().unwrap().id, f.0.lock().unwrap().adopt) = (id, adopt);
        let mut mask = Box::new([7u32; 4]);
        unsafe { p.attach_mask(mask.as_mut_ptr(), [true, true]) };
        let at = mask.as_ptr() as usize;
        unsafe {
            assert_eq!((word(at, 0), word(at, 1)), (0, 0), "closed as long as there is no buffer");
            assert_eq!(p.take(V4, BASE, size, &res, true), want, "{id:?} {adopt:?}");
            assert_eq!(word(at, 0), if want == Whole { u64::MAX } else { 0 }, "{id:?} {adopt:?}");
            assert_eq!(word(at, 1), 0);
        }
        assert_eq!(p.is_ready(BASE, 1), want == Whole);
        assert_eq!((p.ensure(BASE, size), p.in_parts(BASE + size - 1)), (want != Unusable, want != Whole));
        assert!(p.ensure(BASE + size, 1) && !p.in_parts(BASE + size) && !p.in_parts(BASE - 1));
        assert_eq!(p.id_at(res_va(&res), TILE), if want == Parts { 77 } else { 0 });
    }
    // shaders that do not look, a window out of the guard's sight, one too large
    let (f, p) = fake();
    unsafe {
        assert_eq!(p.take(V4, BASE, size, &res, false), Whole);
        assert_eq!(p.take(V4 - 1, BASE, size, &res, true), Whole);
        assert_eq!(p.take(V4 + WINDOWS, BASE, size, &res, true), Whole);
        assert_eq!(p.take(V4, BASE, 64 * PART + 1, &res, true), Whole);
    }
    assert!(f.0.lock().unwrap().adopted.is_none());
}

fn res_va(r: &ID3D12Resource) -> u64 {
    unsafe { r.GetGPUVirtualAddress() }
}

#[test]
fn a_part_is_mapped_once_and_told_after_it_is() {
    let size = 5 * PART / 2;
    let res = buffer(size);
    let (f, p) = fake();
    let mut mask = Box::new([7u32; 4]);
    let at = mask.as_mut_ptr() as usize;
    unsafe {
        p.attach_mask(at as *mut u32, [true, false]);
        assert_eq!(word(at, 1), u64::MAX, "not a view window");
        assert_eq!(p.take(V4, BASE, size, &res, true), Taken::Parts);
    }
    f.0.lock().unwrap().mask = Some(at);
    assert_eq!(p.counts(), (0, 3));
    assert!(!p.is_ready(BASE + PART, TILE) && asked(&f).is_empty(), "looking maps nothing");
    assert!(p.ensure(BASE + PART, TILE));
    assert_eq!(asked(&f), [0, 1]);
    assert_eq!(f.0.lock().unwrap().seen, [0, 0], "no bit before the parts are mapped");
    assert_eq!(unsafe { word(at, 0) }, 0b11);
    assert!(p.ensure(BASE, 2 * PART) && p.is_ready(BASE, 2 * PART) && asked(&f).is_empty());
    // over the end: what lies in the window; and all around it
    assert!(p.ensure(BASE + size - 1, usize::MAX));
    assert_eq!(asked(&f), [2]);
    assert!(p.ensure(BASE + size, PART) && p.ensure(BASE - PART, PART) && p.ensure(0, 0) && asked(&f).is_empty());
    assert_eq!((unsafe { word(at, 0) }, p.counts()), (0b111, (3, 3)));
    // a mask that comes later has it all
    let mut late = Box::new([7u32; 4]);
    unsafe {
        p.attach_mask(late.as_mut_ptr(), [true, true]);
        assert_eq!((word(late.as_ptr() as usize, 0), word(late.as_ptr() as usize, 1)), (0b111, 0));
    }
    let va = res_va(&res);
    assert_eq!((p.id_at(va, TILE), p.id_at(va + size as u64 - 1, 1)), (77, 77));
    assert_eq!((p.id_at(va + size as u64 - 1, 2), p.id_at(va.wrapping_sub(1), 1)), (0, 0));
}

/// A shader's access to a part that is not ready reads the window's first bytes instead.
#[test]
fn no_part_is_ready_before_the_first() {
    let size = 4 * PART;
    let res = buffer(size);
    let (f, p) = fake();
    let mut mask = Box::new([7u32; 4]);
    let at = mask.as_mut_ptr() as usize;
    unsafe {
        p.attach_mask(at as *mut u32, [true, true]);
        assert_eq!(p.take(V4, BASE, size, &res, true), Taken::Parts);
    }
    f.0.lock().unwrap().refuse.insert(0, Ok(NO_MEMORY));
    assert!(!p.ensure(BASE + 3 * PART + TILE, 1));
    assert_eq!((asked(&f), unsafe { word(at, 0) }), (vec![0], 0));
    f.0.lock().unwrap().refuse.clear();
    std::thread::sleep(RETRY + Duration::from_millis(20));
    assert!(p.ensure(BASE + 3 * PART + TILE, 1));
    assert_eq!((asked(&f), unsafe { word(at, 0) }), (vec![0, 3], 0b1001));
}

#[test]
fn two_windows_and_a_new_buffer_for_one() {
    let (a, b, c) = (buffer(PART), buffer(2 * PART), buffer(2 * PART));
    let (f, p) = fake();
    let next = BASE + PART;
    let mut mask = Box::new([7u32; 4]);
    let at = mask.as_mut_ptr() as usize;
    unsafe {
        p.attach_mask(at as *mut u32, [true, true]);
        assert_eq!(p.take(V4, BASE, PART, &a, true), Taken::Parts);
        // (the address and size a prepare names are the first window's here)
        assert!(p.ensure(BASE + TILE, 1));
        assert_eq!(p.take(V4 + 1, next, 2 * PART, &b, true), Taken::Parts);
        assert!(p.ensure(next - 1, 2 + PART));
        assert_eq!((asked(&f), word(at, 0), word(at, 1)), (vec![0, 0, 1], 1, 0b11));
        // the GPU may be at work in it: it stays as it is, whatever comes
        assert_eq!(p.take(V4 + 1, next, 2 * PART, &c, true), Taken::Unusable);
        assert_eq!((word(at, 0), word(at, 1), p.id_at(res_va(&b), 1)), (1, 0b11, 77));
        p.give_back(V4 + 1, &c);
        assert!(p.is_ready(next, PART), "another buffer's end is not its own");
        // it was never used after all
        p.give_back(V4 + 1, &b);
        assert_eq!((word(at, 0), word(at, 1)), (1, 0));
        assert!(!p.ensure(next, 1) && p.is_ready(BASE + TILE, 1) && asked(&f).is_empty());
        assert_eq!(p.take(V4 + 1, next, 2 * PART, &c, true), Taken::Parts);
        assert_eq!((word(at, 0), word(at, 1)), (1, 0), "nothing of a new buffer is ready");
        assert_eq!(p.id_at(res_va(&b), 1), 0);
        assert!(!p.is_ready(next, 1) && p.ensure(next, 1));
    }
}

#[test]
fn a_part_that_cannot_be_mapped() {
    let size = 4 * PART;
    let res = buffer(size);
    let (f, p) = fake();
    let mut mask = Box::new([7u32; 4]);
    let at = mask.as_mut_ptr() as usize;
    unsafe {
        p.attach_mask(at as *mut u32, [true, true]);
        assert_eq!(p.take(V4, BASE, size, &res, true), Taken::Parts);
    }
    f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
    assert!(!p.ensure(BASE, 3 * PART));
    assert_eq!(asked(&f), [0, 1], "nothing is asked for after a refusal");
    assert_eq!(unsafe { word(at, 0) }, 1, "what did become ready is told");
    assert!(p.ensure(BASE, PART), "and can be used");
    f.0.lock().unwrap().refuse.clear();
    assert!(!p.ensure(BASE + PART + TILE, 1) && asked(&f).is_empty(), "not again at once");
    std::thread::sleep(RETRY + Duration::from_millis(20));
    assert!(p.ensure(BASE + PART + TILE, 1));
    assert_eq!(asked(&f), [1]);
    // the driver knows the range no more: never again, but what is mapped stays
    for bad in [Ok(LOST), Ok(STALE), Ok(1), Err(5)] {
        let (f, p) = fake();
        unsafe { assert_eq!(p.take(V4, BASE, size, &res, true), Taken::Parts) };
        assert!(p.ensure(BASE, 1));
        f.0.lock().unwrap().refuse.insert(2, bad);
        assert!(!p.ensure(BASE + 2 * PART + TILE, 1));
        f.0.lock().unwrap().refuse.clear();
        asked(&f);
        std::thread::sleep(RETRY + Duration::from_millis(20));
        assert!(!p.ensure(BASE + 3 * PART + TILE, 1) && asked(&f).is_empty(), "{bad:?}");
        assert!(p.ensure(BASE, 1));
    }
}

#[test]
fn many_threads_map_each_part_once() {
    let size = 32 * PART;
    let res = buffer(size);
    let (f, p) = fake();
    unsafe { assert_eq!(p.take(V4, BASE, size, &res, true), Taken::Parts) };
    std::thread::scope(|s| {
        for t in 0..8usize {
            let p = &p;
            s.spawn(move || {
                for i in 0..32 {
                    let part = (i * (2 * t + 1)) % 32;
                    assert!(p.ensure(BASE + part * PART + TILE, 1) && p.is_ready(BASE + part * PART + TILE, 1));
                }
            });
        }
    });
    let mut parts = asked(&f);
    parts.sort_unstable();
    assert_eq!(parts, (0..32).collect::<Vec<_>>());
}

#[test]
fn a_whole_window_gets_another_whole_buffer() {
    let (a, b) = (buffer(PART), buffer(PART));
    let (f, p) = fake();
    f.0.lock().unwrap().adopt = Some(Ok(UNSUPPORTED));
    let mut mask = Box::new([7u32; 4]);
    let at = mask.as_mut_ptr() as usize;
    unsafe {
        p.attach_mask(at as *mut u32, [true, false]);
        assert_eq!(p.take(V4, BASE, PART, &a, true), Taken::Whole);
        // lists that use the first may be under way: the mask is not closed for a second in parts
        f.0.lock().unwrap().adopt = None;
        assert_eq!(p.take(V4, BASE, PART, &b, true), Taken::Whole);
        assert_eq!(word(at, 0), u64::MAX);
        p.give_back(V4, &a);
        assert!(p.is_ready(BASE, PART), "it has the second now");
        p.give_back(V4, &b);
        assert!(!p.is_ready(BASE, 1) && word(at, 0) == 0);
    }
}

#[test]
fn a_range_with_a_hole_is_not_covered() {
    const W: usize = 0x1000;
    // window 1 without a buffer, window 3's shorter than the window
    let at = |a: usize| {
        let k = (a / W).checked_sub(1).filter(|&k| k < 4)?;
        Some(((k + 1) * W, W, [W, 0, W, W / 2][k]))
    };
    let c = |a: usize, n: usize| covered(a, n, at);
    assert!(c(W, W) && c(W + 5, W - 5) && c(3 * W, W + W / 2) && c(W, 0));
    assert!(!c(W, W + 1) && !c(2 * W, 1) && !c(2 * W + 5, 2 * W), "a window whose buffer could not be made");
    assert!(!c(3 * W, W + W / 2 + 1) && !c(4 * W + W / 2, 1), "past the end of a buffer");
    assert!(!c(4 * W, 2 * W) && !c(0, 1) && !c(5 * W, 1) && !c(W + 1, usize::MAX));
}

/// Two windows with a buffer each are covered, but no one address reaches both.
#[test]
fn a_range_across_two_windows_is_in_no_buffer() {
    let r5 = buffer(PART);
    let r4 = buffer(PART);
    let (_f, p) = fake();
    unsafe {
        assert_eq!(p.take(V4, BASE, PART, &r4, true), Taken::Parts);
        assert_eq!(p.take(V4 + 1, BASE + PART, PART, &r5, false), Taken::Whole);
    }
    let a = BASE + PART - 256;
    let at = |x: usize| (BASE..BASE + 2 * PART).contains(&x).then(|| (BASE + (x - BASE) / PART * PART, PART));
    assert!(p.ensure(a, 512) && covered(a, 512, |x| at(x).map(|(b, n)| (b, n, n))), "both are ready");
    assert!(!in_one_buffer(a, 512, at) && in_one_buffer(a, 256, at) && in_one_buffer(a + 256, 512, at));
    assert!(!in_one_buffer(BASE + PART - 0xFF00, 0x1_0000, at) && !in_one_buffer(a, usize::MAX, at) && !in_one_buffer(0, 1, at));
}

/// The start of a range is ready and what follows cannot be mapped.
#[test]
fn the_tail_counts_too() {
    let res = buffer(3 * PART);
    let (f, p) = fake();
    unsafe { assert_eq!(p.take(V4, BASE, 3 * PART, &res, true), Taken::Parts) };
    f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
    let a = BASE + PART - TILE;
    assert!(p.ensure(a, TILE));
    // (a part brings the first 2 MiB of the next: that much is mapped, and is not enough)
    for n in [TILE + 1, 3 << 20, PART] {
        assert!(!p.ensure(a, n), "{n:#x}");
    }
    assert!(p.ensure(a, 1) && p.in_parts(a));
}

/// The kernel has no memory now and then, and many threads ask: no bit is ever told of a part
/// that is not mapped, the driver is asked again after a while only, and all come in the end.
#[test]
fn refusals_under_many_threads() {
    use std::sync::atomic::AtomicBool;
    #[derive(Default)]
    struct Short {
        calls: AtomicU64,
        refused: AtomicU64,
        given: AtomicU64,
    }
    impl PartMaker for Arc<Short> {
        fn there(&self) -> Result<(), i32> {
            Ok(())
        }
        fn id(&self, _: u64, _: usize) -> Result<u64, i32> {
            Ok(5)
        }
        fn adopt(&self, _: u64, _: usize, _: u64) -> Result<i32, i32> {
            Ok(OK)
        }
        fn prepare(&self, _: u64, _: usize, _: u64, part: u32) -> Result<i32, i32> {
            // (the first call too: a window whose first part fails)
            if self.calls.fetch_add(1, Ordering::SeqCst) % 4 == 0 {
                self.refused.fetch_add(1, Ordering::SeqCst);
                return Ok(NO_MEMORY);
            }
            std::thread::sleep(Duration::from_micros(200));
            self.given.fetch_or(1 << part, Ordering::SeqCst);
            Ok(OK)
        }
    }
    const N: usize = 24;
    let res = buffer(N * PART);
    let short = Arc::new(Short::default());
    let p = ViewParts::new(Box::new(short.clone()));
    let mut mask = Box::new([7u32; 4]);
    let at = mask.as_mut_ptr() as usize;
    unsafe {
        p.attach_mask(at as *mut u32, [true, true]);
        assert_eq!(p.take(V4, BASE, N * PART, &res, true), Taken::Parts);
    }
    let (start, over) = (Instant::now(), AtomicBool::new(false));
    std::thread::scope(|s| {
        let watch = s.spawn(|| {
            let mut looks = 0u64;
            while !over.load(Ordering::SeqCst) {
                let told = unsafe { word(at, 0) };
                assert_eq!(told & !short.given.load(Ordering::SeqCst), 0, "a part is told of before it is mapped");
                looks += 1;
            }
            looks
        });
        let asking: Vec<_> = (0..8usize)
            .map(|t| {
                let p = &p;
                s.spawn(move || {
                    for i in 0..N {
                        let part = (i * [1, 5, 7, 11][t % 4] + t) % N;
                        while !p.ensure(BASE + part * PART + TILE, TILE) {
                            assert!(start.elapsed() < Duration::from_secs(30));
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        assert!(p.is_ready(BASE + part * PART + TILE, TILE));
                    }
                })
            })
            .collect();
        let ended = asking.into_iter().map(|t| t.join()).all(|r| r.is_ok());
        over.store(true, Ordering::SeqCst);
        assert!(watch.join().unwrap() > 100 && ended);
    });
    let (calls, refused) = (short.calls.load(Ordering::SeqCst), short.refused.load(Ordering::SeqCst));
    assert_eq!((calls - refused, unsafe { word(at, 0) }), (N as u64, (1 << N) - 1), "each part is mapped once");
    assert!(refused >= 6 && refused as u128 <= N as u128 * (start.elapsed().as_millis() / RETRY.as_millis() + 1), "{refused} refusals: one in {RETRY:?} for each part");
}

#[test]
fn what_was_refused_is_asked_for_once_in_a_while() {
    let (last, t) = (Mutex::new(None), Instant::now());
    let at = |ms: u64| retry_due(&last, t + Duration::from_millis(ms));
    assert_eq!([at(0), at(1), at(99), at(100), at(150), at(200)], [true, false, false, true, false, true]);
}

/// A part another thread finds ready is one the shaders' mask has, also while the thread that
/// asked for it is still at the next part, and when that one is refused.
#[test]
fn a_part_is_ready_for_others_once_the_shaders_know() {
    use std::sync::Barrier;
    struct Slow(Arc<(Barrier, Barrier)>, Result<i32, i32>);
    impl PartMaker for Slow {
        fn there(&self) -> Result<(), i32> {
            Ok(())
        }
        fn id(&self, _: u64, _: usize) -> Result<u64, i32> {
            Ok(5)
        }
        fn adopt(&self, _: u64, _: usize, _: u64) -> Result<i32, i32> {
            Ok(OK)
        }
        fn prepare(&self, _: u64, _: usize, _: u64, part: u32) -> Result<i32, i32> {
            if part == 0 {
                return Ok(OK);
            }
            self.0 .0.wait();
            self.0 .1.wait();
            self.1
        }
    }
    let res = buffer(2 * PART);
    for (second, ends) in [(Ok(OK), 0b11), (Ok(NO_MEMORY), 0b01), (Ok(LOST), 0b01)] {
        let gates = Arc::new((Barrier::new(2), Barrier::new(2)));
        let p = ViewParts::new(Box::new(Slow(gates.clone(), second)));
        let mut mask = Box::new([7u32; 4]);
        let at = mask.as_mut_ptr() as usize;
        unsafe {
            p.attach_mask(at as *mut u32, [true, true]);
            assert_eq!(p.take(V4, BASE, 2 * PART, &res, true), Taken::Parts);
        }
        std::thread::scope(|s| {
            let asking = s.spawn(|| p.ensure(BASE, 2 * PART));
            // (the first part is mapped, the driver is at the second)
            gates.0.wait();
            let (ready, told) = (p.is_ready(BASE, TILE), unsafe { word(at, 0) });
            gates.1.wait();
            assert_eq!(asking.join().unwrap(), ends == 0b11);
            assert!(!ready || told & 1 == 1, "ready for the CPU, but the shaders' mask has {told:#b}");
        });
        assert_eq!(unsafe { word(at, 0) }, ends, "{second:?}");
        assert_eq!((p.is_ready(BASE, TILE), p.is_ready(BASE, 2 * PART)), (true, ends == 0b11));
    }
}

/// A part that is refused again and again keeps no other part of its window waiting, whichever is
/// asked for first, but the one after it does wait when it is entered at its first tile.
#[test]
fn a_refused_part_keeps_no_other_waiting() {
    let res = buffer(6 * PART);
    for order in [[1, 3], [3, 1]] {
        let (f, p) = fake();
        unsafe { assert_eq!(p.take(V4, BASE, 6 * PART, &res, true), Taken::Parts) };
        f.0.lock().unwrap().refuse.insert(1, Ok(NO_MEMORY));
        let got = order.map(|k| p.ensure(BASE + k * PART + 2 * TILE, TILE));
        assert_eq!(got, order.map(|k| k == 3), "{order:?}");
        assert!(!p.ensure(BASE + 2 * PART, TILE), "part 2's first tile needs part 1");
        assert!(p.ensure(BASE + 2 * PART + TILE, TILE));
        asked(&f);
        // (told once that part 1 may be asked for again, and once that it came)
        let later = Instant::now() + RETRY;
        assert_eq!([p.take_due(Instant::now() - RETRY), p.take_due(later), p.take_due(later)], [false, true, false]);
        assert!(!p.ensure(BASE + PART + TILE, TILE));
        f.0.lock().unwrap().refuse.clear();
        std::thread::sleep(RETRY + Duration::from_millis(20));
        assert!(p.ensure(BASE + PART + TILE, TILE));
        assert_eq!([p.take_due(Instant::now()), p.take_due(later + RETRY)], [true, false]);
    }
}
