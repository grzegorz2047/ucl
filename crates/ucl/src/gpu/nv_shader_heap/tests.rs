#![cfg(feature = "t-core-host")]
use super::*;

/// A made-up driver base: compared as a number, never read.
const BASE: usize = 0x7ff0_0000_0000;
const CAP: u64 = 0x2000_0000;
const MIB: u64 = 1 << 20;

fn keys() -> Keys {
    Keys { base: BASE }
}

/// An object in this process's memory, written at byte offsets; `at` is its address (after a
/// `pre`-byte prefix, for the allocator header before a heap).
struct Obj {
    buf: Vec<u64>,
    pre: usize,
}

impl Obj {
    fn new(bytes: usize, pre: usize) -> Obj {
        Obj { buf: vec![0u64; (pre + bytes).div_ceil(8) + 1], pre }
    }
    fn at(&self) -> usize {
        self.buf.as_ptr() as usize + self.pre
    }
    fn put<T: Copy>(&mut self, off: isize, v: T) {
        let p = (self.buf.as_mut_ptr() as usize + self.pre).wrapping_add_signed(off);
        assert!(p >= self.buf.as_ptr() as usize && p + std::mem::size_of::<T>() <= self.buf.as_ptr() as usize + self.buf.len() * 8);
        unsafe { (p as *mut T).write_unaligned(v) };
    }
}

/// A driver device with a manager and its heaps, the backing of each, as the spec lays them out.
struct Fixture {
    dev: Obj,
    settings: Obj,
    mgr: Obj,
    heaps: Vec<Obj>,
    b: Vec<Obj>,
    a: Vec<Obj>,
    desc: Vec<Obj>,
}

impl Fixture {
    /// `split`: Graphics + Compute; else one Shared heap in both slots. Every heap: cap 512 MiB,
    /// high-water 492 MiB, committed 468 MiB in pages of the descriptor.
    fn new(split: bool) -> Fixture {
        let mut f = Fixture {
            dev: Obj::new(0x2_4f00, 0),
            settings: Obj::new(0x300, 0),
            mgr: Obj::new(0x18, 0),
            heaps: Vec::new(),
            b: Vec::new(),
            a: Vec::new(),
            desc: Vec::new(),
        };
        let dev = f.dev.at();
        f.dev.put(0, keys().device_vtable());
        f.dev.put(device::SELF as isize, dev as u64);
        f.dev.put(device::MGR as isize, f.mgr.at() as u64);
        f.dev.put(device::E670 as isize, 0xc0u32);
        f.dev.put(device::SETTINGS as isize, f.settings.at() as u64);
        let kinds: &[Kind] = if split { &[Kind::Graphics, Kind::Compute] } else { &[Kind::Shared] };
        for &kind in kinds {
            f.add_heap(kind);
        }
        let first = f.heaps[0].at();
        let second = f.heaps.get(1).map_or(first, Obj::at);
        f.mgr.put(0, dev as u64);
        f.mgr.put(8, first as u64);
        f.mgr.put(0x10, second as u64);
        f
    }

    fn add_heap(&mut self, kind: Kind) {
        let mut desc = Obj::new(16, 0);
        desc.put(0, (CAP >> 12) as u32);
        desc.put(4, ((468 * MIB) >> 12) as u32);
        let mut a = Obj::new(0x238, 0);
        a.put(backing::FLAGS as isize, 4u8);
        a.put(backing::DESC as isize, desc.at() as u64);
        let mut b = Obj::new(8, 0);
        b.put(0, a.at() as u64);
        let mut h = Obj::new(0xd8, 0x10);
        let at = h.at();
        h.put(-0x10, 0x10u32);
        h.put(-8, (BASE + RVA_FREE_CRT) as u64);
        h.put(0, keys().heap_vtable());
        h.put(heap::DEV as isize, self.dev.at() as u64);
        h.put(heap::CAP as isize, CAP);
        h.put(heap::BACKING as isize, b.at() as u64);
        h.put(heap::HW as isize, ((492 * MIB) >> 8) as u32);
        h.put(heap::LIST as isize, (at + heap::LIST) as u64);
        h.put(heap::LIST as isize + 8, (at + heap::LIST) as u64);
        h.put(heap::OPT_TOTAL as isize, MIB);
        h.put(heap::PCT as isize, 50u32);
        h.put(heap::OPT_LIMIT as isize, opt_limit_for(CAP, 50));
        h.put(heap::DEV2 as isize, self.dev.at() as u64);
        h.put(heap::COMPUTE as isize, u8::from(kind == Kind::Compute));
        let name = match kind {
            Kind::Shared => RVA_NAME_SHARED,
            Kind::Graphics => RVA_NAME_GRAPHICS,
            Kind::Compute => RVA_NAME_COMPUTE,
        };
        h.put(heap::NAME as isize, (BASE + name) as u64);
        h.put(heap::INIT_FLAGS as isize, 1u8);
        self.heaps.push(h);
        self.b.push(b);
        self.a.push(a);
        self.desc.push(desc);
    }

    fn h(&self, i: usize) -> usize {
        self.heaps[i].at()
    }
}

fn failed(check: u8) -> Failed {
    Failed { check, unreadable: false }
}

#[test]
fn switch_values() {
    assert!(switch_on(Some("1")) && switch_on(Some(" on ")) && switch_on(Some("true")));
    assert!(!switch_on(None) && !switch_on(Some("0")) && !switch_on(Some("")));
}

/// A PE32+ header with these values.
fn pe(timestamp: u32, size: u32, checksum: u32, magic: u16) -> Vec<u8> {
    let mut v = vec![0u8; 0x200];
    v[..2].copy_from_slice(b"MZ");
    v[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    v[0x80..0x84].copy_from_slice(b"PE\0\0");
    v[0x88..0x8c].copy_from_slice(&timestamp.to_le_bytes());
    let opt = 0x80 + 24;
    v[opt..opt + 2].copy_from_slice(&magic.to_le_bytes());
    v[opt + 56..opt + 60].copy_from_slice(&size.to_le_bytes());
    v[opt + 64..opt + 68].copy_from_slice(&checksum.to_le_bytes());
    v
}

#[test]
fn pe_gate() {
    let ok = pe_stamp(&pe(BUILD_TIMESTAMP, BUILD_SIZE, BUILD_CHECKSUM, 0x20b));
    assert_eq!(ok, Some(PeStamp { timestamp: BUILD_TIMESTAMP, size: BUILD_SIZE, checksum: BUILD_CHECKSUM }));
    assert_eq!(gate(ok), Ok(()));
    // (the checksum is logged, not required)
    assert_eq!(gate(pe_stamp(&pe(BUILD_TIMESTAMP, BUILD_SIZE, 0, 0x20b))), Ok(()));
    assert_eq!(gate(pe_stamp(&pe(0x1234, BUILD_SIZE, 0, 0x20b))), Err("unsupported driver build 0x1234/0x58a7000".to_string()));
    assert_eq!(gate(pe_stamp(&pe(BUILD_TIMESTAMP, 0x1000, 0, 0x20b))), Err("unsupported driver build 0x6b00e51b/0x1000".to_string()));
    assert!(gate(None).is_err());
    // PE32, not MZ, truncated, e_lfanew past the end
    assert_eq!(pe_stamp(&pe(BUILD_TIMESTAMP, BUILD_SIZE, 0, 0x10b)), None);
    let mut bad = pe(BUILD_TIMESTAMP, BUILD_SIZE, 0, 0x20b);
    bad[0] = b'X';
    assert_eq!(pe_stamp(&bad), None);
    assert_eq!(pe_stamp(&pe(BUILD_TIMESTAMP, BUILD_SIZE, 0, 0x20b)[..0xd0]), None);
    let mut far = pe(BUILD_TIMESTAMP, BUILD_SIZE, 0, 0x20b);
    far[0x3c..0x40].copy_from_slice(&0xffff_fff0u32.to_le_bytes());
    assert_eq!(pe_stamp(&far), None);
}

#[test]
fn pe_stamp_of_a_loaded_module() {
    // (our own executable, read as the gate reads the driver's)
    let base = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null()) } as usize;
    let mut head = [0u8; 0x400];
    assert!(Rpm.read(base, &mut head));
    let s = pe_stamp(&head).expect("PE32+ header");
    assert!(s.size >= 0x1000 && s.size % 0x1000 == 0, "{s:?}");
}

#[test]
fn rpm_fails_softly() {
    let mut b = [0u8; 8];
    assert!(!Rpm.read(0, &mut b));
    assert!(!Rpm.read(0x1000, &mut b));
    assert!(!Rpm.read(usize::MAX - 3, &mut b));
    let v = 0x1122_3344_5566_7788u64;
    assert_eq!(Rpm.u64(&v as *const u64 as usize), Some(v));
    assert_eq!(Rpm.u32(&v as *const u64 as usize), Some(0x5566_7788));
}

#[test]
fn hard_checks_pass() {
    let f = Fixture::new(true);
    let (k, dev, mgr) = (keys(), f.dev.at(), f.mgr.at());
    assert_eq!(check_heap(&Rpm, &k, f.h(0)), Ok(HeapRef { h: f.h(0), dev, mgr, kind: Kind::Graphics, shared: false }));
    assert_eq!(check_heap(&Rpm, &k, f.h(1)), Ok(HeapRef { h: f.h(1), dev, mgr, kind: Kind::Compute, shared: false }));
    assert!(soft_checks(&Rpm, &k, f.h(0)).is_empty(), "{:?}", soft_checks(&Rpm, &k, f.h(0)));
    let s = Fixture::new(false);
    assert_eq!(check_heap(&Rpm, &k, s.h(0)).map(|r| (r.kind, r.shared)), Ok((Kind::Shared, true)));
    assert_eq!(heaps_of(&Rpm, s.dev.at()), Some((s.mgr.at(), [s.h(0), 0])));
    assert_eq!(heaps_of(&Rpm, f.dev.at()), Some((f.mgr.at(), [f.h(0), f.h(1)])));
}

#[test]
fn hard_checks_fail_one_by_one() {
    let k = keys();
    let check = |f: &Fixture, i: usize| check_heap(&Rpm, &k, f.h(i));
    // H1 vtable
    let mut f = Fixture::new(true);
    f.heaps[0].put(0, k.heap_vtable() + 8);
    assert_eq!(check(&f, 0), Err(failed(1)));
    // H2 name
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::NAME as isize, (BASE + 0x1234) as u64);
    assert_eq!(check(&f, 0), Err(failed(2)));
    // H3 torn down (cap 0)
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::CAP as isize, 0u64);
    assert_eq!(check(&f, 0), Err(failed(3)));
    // H4 the second device pointer, a destroyed device, another vtable
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::DEV2 as isize, 0x1234u64);
    assert_eq!(check(&f, 0), Err(failed(4)));
    let mut f = Fixture::new(true);
    f.dev.put(device::SELF as isize, 0u64);
    assert_eq!(check(&f, 0), Err(failed(4)));
    assert!(!device_live(&Rpm, &k, f.dev.at()));
    let mut f = Fixture::new(true);
    f.dev.put(0, 0u64);
    assert_eq!(check(&f, 0), Err(failed(4)));
    // H5 the manager's owner, the manager not holding the heap, no manager
    let mut f = Fixture::new(true);
    f.mgr.put(0, 0x1234u64);
    assert_eq!(check(&f, 0), Err(failed(5)));
    let mut f = Fixture::new(true);
    f.mgr.put(8, 0x1234u64);
    assert_eq!(check(&f, 0), Err(failed(5)));
    let mut f = Fixture::new(true);
    f.dev.put(device::MGR as isize, 0u64);
    assert_eq!(check(&f, 0), Err(failed(5)));
    // H6: Graphics with the compute byte; Compute with desc+8 set; Compute in the graphics
    // slot; Shared with two heaps; Graphics in both slots
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::COMPUTE as isize, 1u8);
    assert_eq!(check(&f, 0), Err(failed(6)));
    let mut f = Fixture::new(true);
    f.heaps[1].put(heap::DESC8 as isize, 1u32);
    assert_eq!(check(&f, 1), Err(failed(6)));
    let mut f = Fixture::new(true);
    f.heaps[1].put(heap::NAME as isize, (BASE + RVA_NAME_GRAPHICS) as u64);
    f.heaps[1].put(heap::COMPUTE as isize, 0u8);
    assert_eq!(check(&f, 1), Err(failed(6)));
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::NAME as isize, (BASE + RVA_NAME_SHARED) as u64);
    assert_eq!(check(&f, 0), Err(failed(6)));
    let mut f = Fixture::new(false);
    f.heaps[0].put(heap::NAME as isize, (BASE + RVA_NAME_GRAPHICS) as u64);
    assert_eq!(check(&f, 0), Err(failed(6)));
    // H7 the optional limit
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::OPT_LIMIT as isize, opt_limit_for(CAP, 50) + 1);
    assert_eq!(check(&f, 0), Err(failed(7)));
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::PCT as isize, 49u32);
    assert_eq!(check(&f, 0), Err(failed(7)));
    // unreadable: the heap itself, the device it names
    assert_eq!(check_heap(&Rpm, &k, 0x1000), Err(Failed { check: 1, unreadable: true }));
    let mut f = Fixture::new(true);
    f.heaps[0].put(heap::DEV as isize, 0x1000u64);
    f.heaps[0].put(heap::DEV2 as isize, 0x1000u64);
    assert_eq!(check(&f, 0), Err(Failed { check: 4, unreadable: true }));
}

#[test]
fn failure_kinds_have_their_own_bits() {
    let mut bits = 0u32;
    for check in 0..=7 {
        for unreadable in [false, true] {
            let b = Failed { check, unreadable }.bit();
            assert_eq!(bits & b, 0);
            bits |= b;
        }
    }
    assert_eq!(Failed { check: 4, unreadable: true }.to_string(), "H4 (unreadable)");
    assert_eq!(failed(7).to_string(), "H7");
}

#[test]
fn optional_limit_formula() {
    assert_eq!(opt_limit_for(CAP, 50), CAP / 2);
    assert_eq!(opt_limit_for(0x1000_0000, 0x32), 0x0800_0000);
    assert_eq!(opt_limit_for(0, 50), 0);
    // (the multiply wraps in u64 as the driver's imul does)
    let cap = u64::MAX / 3;
    assert_eq!(opt_limit_for(cap, 100), (200u64.wrapping_mul(cap) / 100).wrapping_sub(cap));
    // (pct + 100 wraps in u32)
    assert_eq!(opt_limit_for(100, u32::MAX), (99u64 * 100 / 100).wrapping_sub(100));
}

#[test]
fn derived_flags() {
    // 492 MiB: the next growth (x1.05, 64 KiB) passes 512 MiB
    let f = flags(492 * MIB, Some(468 * MIB), CAP);
    assert_eq!((f.pending, f.over, f.armed), (Some(true), false, true));
    assert_eq!(f.headroom, 20 * MIB as i64);
    // the threshold is about 487.6 MiB
    assert!(!flags(487 * MIB, Some(487 * MIB), CAP).armed);
    assert!(flags(488 * MIB, Some(488 * MIB), CAP).armed);
    assert_eq!(flags(488 * MIB, Some(488 * MIB), CAP).pending, Some(false));
    // over
    let f = flags(CAP + 0x100, Some(492 * MIB), CAP);
    assert!(f.over && f.armed && f.pending == Some(true) && f.headroom == -0x100);
    assert!(!flags(CAP, Some(CAP), CAP).over);
    // committed unknown
    assert_eq!(flags(MIB, None, CAP).pending, None);
    // the growth target: f32 multiply, truncated, rounded up to 64 KiB
    assert_eq!(next_grow_min(0), 0);
    assert_eq!(next_grow_min(0x1_0000), 0x2_0000);
    assert_eq!(next_grow_min(100 * MIB), ((100.0f32 * MIB as f32 * 1.05f32) as u64).div_ceil(0x1_0000) * 0x1_0000);
    assert_eq!(next_grow_min(468 * MIB) % 0x1_0000, 0);
    assert!(next_grow_min(468 * MIB) >= 491 * MIB);
}

#[test]
fn committed_size_formula() {
    assert_eq!(committed_size(4, 0x100, 0x999), 0x10_0000);
    assert_eq!(committed_size(4 | 1, 3, 0), 0x3000);
    assert_eq!(committed_size(0, 0x100, 0x4_0000), 0x4_0000);
    assert_eq!(committed_size(0xfb, 0x100, 7), 7);
}

#[test]
fn backing_reads() {
    let mut f = Fixture::new(true);
    let b = read_backing(&Rpm, f.b[0].at()).unwrap();
    assert!(b.pages);
    assert_eq!(b.committed, 468 * MIB);
    assert_eq!(b.max_pages(), Some((CAP >> 12) as u32));
    assert_eq!(b.desc_hi(), Some((0, 0)));
    // bytes mode
    f.a[0].put(backing::FLAGS as isize, 0u8);
    f.a[0].put(backing::BYTES as isize, 300 * MIB);
    let b = read_backing(&Rpm, f.b[0].at()).unwrap();
    assert_eq!((b.pages, b.committed), (false, 300 * MIB));
    // nothing committed yet
    assert_eq!(read_backing(&Rpm, 0), Some(Backing::default()));
    // unreadable A
    f.b[0].put(0, 0x1000u64);
    assert_eq!(read_backing(&Rpm, f.b[0].at()), None);
}

#[test]
fn sample_line_and_verdicts() {
    let f = Fixture::new(true);
    let r = check_heap(&Rpm, &keys(), f.h(0)).unwrap();
    let s = sample(&Rpm, r).unwrap();
    assert_eq!((s.cap, s.hw, s.opt_total, s.opt_limit), (CAP, 492 * MIB, MIB, 256 * MIB));
    let l = line(12.0, "dev#0", &s, 493 * MIB);
    for want in [
        "nv-shader-heap t=12.0 dev#0=",
        " heap=Graphics ",
        " cap=512.000 ",
        " hw=492.000 ",
        " committed=468.000 ",
        " opt=1.000/256.000 ",
        " max_pages=131072(=cap) desc_hi=0x0/0x0 ",
        " backing=pages ",
        " pending=1 over=0 armed=1 shared=0 ",
        " headroom=20.000 ",
        " peak_hw=493.000 ",
    ] {
        assert!(l.contains(want), "{want:?} not in {l}");
    }
    assert!(verdict(&s).starts_with("pending=1 over=0"));
    // over, committed within (cap/1.05, cap], the descriptor = cap: the hypothesis holds
    let over = Sample { hw: CAP + 0x1_0000, backing: s.backing.map(|b| Backing { committed: 492 * MIB, ..b }), ..s };
    assert!(verdict(&over).contains("the hypothesis holds"));
    // over, but committed far below
    let low = Sample { backing: s.backing.map(|b| Backing { committed: 100 * MIB, ..b }), ..over };
    assert!(verdict(&low).contains("not as expected"));
    let none_due = Sample { hw: 400 * MIB, backing: s.backing.map(|b| Backing { committed: 400 * MIB, ..b }), ..s };
    assert!(verdict(&none_due).starts_with("pending=0"));
    assert!(verdict(&Sample { backing: None, hw: 400 * MIB, ..s }).contains("no verdict"));
    let l = line(1.0, "dev#?", &Sample { backing: None, ..s }, 0);
    assert!(l.contains(" committed=? ") && l.contains(" pending=? ") && l.contains(" backing=? ") && l.contains(" max_pages=- "), "{l}");
}

#[test]
fn subtract_ranges() {
    let sub = |r: (usize, usize), skip: &[(usize, usize)]| subtract(r, &merge(skip));
    assert_eq!(sub((0x1000, 0x5000), &[]), vec![(0x1000, 0x5000)]);
    assert_eq!(sub((0x1000, 0x5000), &[(0x2000, 0x3000)]), vec![(0x1000, 0x2000), (0x3000, 0x5000)]);
    assert_eq!(sub((0x1000, 0x5000), &[(0x4000, 0x9000), (0, 0x2000)]), vec![(0x2000, 0x4000)]);
    assert_eq!(sub((0x1000, 0x5000), &[(0, 0x9000)]), vec![]);
    assert_eq!(sub((0x1000, 0x5000), &[(0x5000, 0x6000), (0x3000, 0x3000), (0, 0x1000)]), vec![(0x1000, 0x5000)]);
    // several holes, overlapping and touching skips
    assert_eq!(
        sub((0x1000, 0x9000), &[(0x7000, 0x8000), (0x2000, 0x3000), (0x2800, 0x4000), (0x4000, 0x4800)]),
        vec![(0x1000, 0x2000), (0x4800, 0x7000), (0x8000, 0x9000)]
    );
    assert_eq!(merge(&[(5, 9), (1, 3), (3, 4), (8, 12), (20, 20)]), vec![(1, 4), (5, 12)]);
}

#[test]
fn scan_finds_planted_objects() {
    let k = keys();
    let f = Fixture::new(true);
    // a device key without the self pointer, and a heap key in nothing like a heap
    let mut stray = Obj::new(0x100, 0);
    stray.put(0x10, k.device_vtable());
    stray.put(0x40, k.heap_vtable());
    let ranges: Vec<(usize, usize)> = [&f.dev, &f.heaps[0], &f.heaps[1], &stray].iter().map(|o| (o.buf.as_ptr() as usize, o.buf.as_ptr() as usize + o.buf.len() * 8)).collect();
    // (a small buffer: objects span several chunks)
    let mut buf = vec![0u8; 0x1000];
    let scan = scan_ranges(&Rpm, &k, &ranges, &mut buf, SCAN_BUDGET);
    assert_eq!((scan.kd_count, scan.kh_count), (2, 3));
    assert_eq!(scan.failed_chunks, 0);
    let found = resolve(&Rpm, &k, &scan);
    assert_eq!(found.devices, vec![f.dev.at()]);
    let mut heaps = vec![f.h(0), f.h(1)];
    heaps.sort_unstable();
    assert_eq!(found.kd_heaps, heaps);
    assert_eq!(found.kh_heaps, heaps);
    // an unreadable range is a failed chunk, not an error
    let scan = scan_ranges(&Rpm, &k, &[(0x1000, 0x3000)], &mut buf, SCAN_BUDGET);
    assert_eq!((scan.bytes, scan.failed_chunks), (0, 2));
}

#[test]
fn regions_hold_private_memory_and_leave_out_skips() {
    let o = Obj::new(0x10_0000, 0);
    let a = o.at();
    let (r, _) = regions(&[]);
    assert!(r.iter().any(|&(s, e)| s <= a && a < e));
    let (r, skipped) = regions(&[(a, a + 0x1000)]);
    assert!(!r.iter().any(|&(s, e)| s < a + 0x1000 && a < e));
    assert!(skipped >= 1);
}

#[test]
fn block_walk() {
    let mut f = Fixture::new(true);
    let h = f.h(0);
    let s = h + heap::LIST;
    let mut n: Vec<Obj> = (0..3).map(|_| Obj::new(0x20, 0)).collect();
    let at: Vec<usize> = n.iter().map(Obj::at).collect();
    let sizes = [0x1000u32 | 1, 0x2000 | 0x10, 0x3000 | 1];
    for i in 0..3 {
        n[i].put(0, (if i == 0 { s } else { at[i - 1] }) as u64);
        n[i].put(8, (if i == 2 { s } else { at[i + 1] }) as u64);
        n[i].put(0x10, sizes[i]);
    }
    f.heaps[0].put(heap::LIST as isize, at[2] as u64);
    f.heaps[0].put(heap::LIST as isize + 8, at[0] as u64);
    assert!(soft_checks(&Rpm, &keys(), h).is_empty());
    let w = walk_blocks(&Rpm, h, WALK_LIMIT, WALK_BUDGET);
    assert_eq!(w, Walk { blocks: 3, used: 0x4000, free: 0x2000, largest_free: 0x2000, end: WalkEnd::Sentinel });
    assert_eq!(walk_blocks(&Rpm, h, 2, WALK_BUDGET).end, WalkEnd::Limit);
    assert_eq!(walk_blocks(&Rpm, h, 2, WALK_BUDGET).blocks, 2);
    // the time budget (asked before the first block)
    assert_eq!(walk_blocks(&Rpm, h, WALK_LIMIT, Duration::ZERO), Walk { end: WalkEnd::Time, ..Walk::default() });
    // an empty list
    assert_eq!(walk_blocks(&Rpm, f.h(1), WALK_LIMIT, WALK_BUDGET), Walk::default());
    // a node whose next does not point back
    n[1].put(0, 0x1234u64);
    assert_eq!(walk_blocks(&Rpm, h, WALK_LIMIT, WALK_BUDGET).end, WalkEnd::Broken);
    n[1].put(0, at[0] as u64);
    n[2].put(8, 0x1000u64);
    assert_eq!(walk_blocks(&Rpm, h, WALK_LIMIT, WALK_BUDGET).end, WalkEnd::Unreadable);
}

#[test]
fn removal_snapshot() {
    let k = keys();
    let mut f = Fixture::new(true);
    let mut gone = Fixture::new(false);
    gone.dev.put(device::SELF as isize, 0u64);
    let s = snapshot(&Rpm, &k, &[f.dev.at(), gone.dev.at()], 5.0);
    assert_eq!((s.devices, s.dead), (2, 1));
    let heaps: Vec<&AtRemoval> = s.heaps.iter().flatten().collect();
    assert_eq!(heaps.len(), 2);
    assert!(s.failed.iter().all(Option::is_none));
    assert_eq!(heaps[0].sample.heap.kind, Kind::Graphics);
    assert_eq!(heaps[0].lock_count, Some(0));
    assert_eq!(heaps[0].walk.end, WalkEnd::Sentinel);
    let lines = snapshot_lines("removing device", &s);
    assert!(lines[0].contains("2 devices (1 gone), 2 valid heaps"), "{}", lines[0]);
    assert!(lines.iter().any(|l| l.contains(" desc=0000020000d40100") && l.contains("walk=Sentinel")), "{lines:?}");
    assert_eq!(lines.iter().filter(|l| l.starts_with("nv-shader-heap verdict ")).count(), 2);
    // a heap that fails a check is listed as such
    f.heaps[1].put(heap::OPT_LIMIT as isize, 1u64);
    let s = snapshot(&Rpm, &k, &[f.dev.at()], 6.0);
    assert_eq!(s.heaps.iter().flatten().count(), 1);
    assert_eq!(s.failed[0], Some((f.h(1), failed(7))));
    assert!(snapshot_lines("x", &s).iter().any(|l| l.contains("check=H7")));
}

#[test]
fn hard_checks_tie_the_name_to_the_slot() {
    let k = keys();
    // Compute and Graphics swapped between the slots: each fails H6 (Compute alone in the
    // first slot, Graphics in the second)
    let mut f = Fixture::new(true);
    let (g, c) = (f.h(0), f.h(1));
    f.mgr.put(8, c as u64);
    f.mgr.put(0x10, g as u64);
    assert_eq!(check_heap(&Rpm, &k, c), Err(failed(6)));
    assert_eq!(check_heap(&Rpm, &k, g), Err(failed(6)));
    // Shared with the compute byte set
    let mut f = Fixture::new(false);
    f.heaps[0].put(heap::COMPUTE as isize, 1u8);
    assert_eq!(check_heap(&Rpm, &k, f.h(0)), Err(failed(6)));
}

#[test]
fn heap_mode_from_the_raw_slots() {
    assert_eq!(mode(0x1000, 0x1000), "shared");
    assert_eq!(mode(0x1000, 0), "single");
    assert_eq!(mode(0x1000, 0x2000), "split");
    assert_eq!(mode(0, 0), "none");
    assert_eq!(mode(0, 0x2000), "none");
}

#[test]
fn backing_in_pages_needs_its_descriptor() {
    let mut f = Fixture::new(true);
    // pages mode: an unreadable or missing descriptor leaves committed unknown
    f.a[0].put(backing::DESC as isize, 0x1000u64);
    assert_eq!(read_backing(&Rpm, f.b[0].at()), None);
    f.a[0].put(backing::DESC as isize, 0u64);
    assert_eq!(read_backing(&Rpm, f.b[0].at()), None);
    // bytes mode does not need it
    f.a[0].put(backing::FLAGS as isize, 0u8);
    f.a[0].put(backing::BYTES as isize, 7 * MIB);
    assert_eq!(read_backing(&Rpm, f.b[0].at()), Some(Backing { b: f.b[0].at(), committed: 7 * MIB, pages: false, desc_bytes: None }));
}

#[test]
fn armed_only_above_the_cap() {
    // the highest high-water (256-byte steps) whose next growth lands exactly on the cap is not
    // armed; the next step is
    let mut hw = 487 * MIB;
    while next_grow_min(hw + 0x100) <= CAP {
        hw += 0x100;
    }
    assert!(hw < 488 * MIB);
    assert_eq!(next_grow_min(hw), CAP);
    assert!(!flags(hw, Some(hw), CAP).armed);
    assert!(flags(hw + 0x100, Some(hw), CAP).armed);
}

#[test]
fn verdict_needs_committed_near_the_cap_and_the_descriptor() {
    let f = Fixture::new(true);
    let s = sample(&Rpm, check_heap(&Rpm, &keys(), f.h(0)).unwrap()).unwrap();
    let with = |committed: u64, max_pages: u32| {
        let b = s.backing.unwrap();
        let mut d = b.desc_bytes.unwrap();
        d[..4].copy_from_slice(&max_pages.to_le_bytes());
        Sample { hw: CAP + 0x1_0000, backing: Some(Backing { committed, desc_bytes: Some(d), ..b }), ..s }
    };
    let cap_pages = (CAP >> 12) as u32;
    assert!(verdict(&with(492 * MIB, cap_pages)).contains("the hypothesis holds"));
    assert!(verdict(&with(CAP, cap_pages)).contains("the hypothesis holds"));
    // the descriptor is not the cap's
    assert!(verdict(&with(492 * MIB, cap_pages - 1)).contains("not as expected"));
    // committed above the cap, or at cap/1.05 exactly
    assert!(verdict(&with(CAP + 0x1000, cap_pages)).contains("not as expected"));
    assert!(verdict(&with(CAP * 100 / 105, cap_pages)).contains("not as expected"));
}

#[test]
fn lines_due_on_a_change_or_after_quiet() {
    let mut last = Vec::new();
    let key = [1u64; 8];
    assert!(due(&mut last, 0x10, key, 0.0));
    assert!(!due(&mut last, 0x10, key, 10.0));
    assert!(!due(&mut last, 0x10, key, QUIET - 0.1));
    assert!(due(&mut last, 0x10, key, QUIET));
    // another heap has its own entry
    assert!(due(&mut last, 0x20, key, QUIET + 1.0));
    let mut changed = key;
    changed[1] = 2;
    assert!(due(&mut last, 0x10, changed, QUIET + 1.0));
    assert!(!due(&mut last, 0x10, changed, QUIET + 2.0));
    assert_eq!(last.len(), 2);
    // every input of the flags, and desc_hi, is in the key
    let f = Fixture::new(true);
    let s = sample(&Rpm, check_heap(&Rpm, &keys(), f.h(0)).unwrap()).unwrap();
    let k0 = key_of(&s);
    assert_ne!(key_of(&Sample { hw: s.hw + 0x100, ..s }), k0);
    assert_ne!(key_of(&Sample { cap: s.cap + 0x1000, ..s }), k0);
    assert_ne!(key_of(&Sample { backing: s.backing.map(|b| Backing { committed: b.committed + 0x1000, ..b }), ..s }), k0);
    let mut d = s.backing.unwrap().desc_bytes.unwrap();
    d[8] = 1;
    assert_ne!(key_of(&Sample { backing: s.backing.map(|b| Backing { desc_bytes: Some(d), ..b }), ..s }), k0);
}

#[test]
fn rescans_only_without_a_live_device() {
    assert!(rescan_due(0, 1, RESCAN_EVERY, 0.0));
    assert!(!rescan_due(1, 1, RESCAN_EVERY, 0.0));
    assert!(!rescan_due(0, 1, RESCAN_EVERY - 1.0, 0.0));
    assert!(rescan_due(0, RESCANS, 2.0 * RESCAN_EVERY, RESCAN_EVERY));
    assert!(!rescan_due(0, RESCANS + 1, 2.0 * RESCAN_EVERY, RESCAN_EVERY));
}

#[test]
fn peak_cells_per_device_and_slot() {
    assert_eq!(peak_index(0, Kind::Graphics), 0);
    assert_eq!(peak_index(0, Kind::Shared), 0);
    assert_eq!(peak_index(0, Kind::Compute), 1);
    assert_eq!(peak_index(3, Kind::Graphics), 6);
    assert_eq!(peak_index(MAX_DEVICES - 1, Kind::Compute), MAX_HEAPS - 1);
}

#[test]
fn scan_stops_at_its_budget() {
    let o = Obj::new(0x4000, 0);
    let r = (o.buf.as_ptr() as usize, o.buf.as_ptr() as usize + 0x4000);
    let mut buf = vec![0u8; 0x1000];
    let s = scan_ranges(&Rpm, &keys(), &[r], &mut buf, 0x2000);
    assert_eq!((s.bytes, s.truncated), (0x2000, true));
    let s = scan_ranges(&Rpm, &keys(), &[r], &mut buf, 0x4000);
    assert_eq!((s.bytes, s.truncated), (0x4000, false));
}

#[test]
fn regions_are_read_write_private_only() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::*;
    let inside = |r: &[(usize, usize)], p: usize| r.iter().any(|&(s, e)| s <= p && p < e);
    unsafe {
        let ro = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_READONLY) as usize;
        let wc = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE | PAGE_WRITECOMBINE) as usize;
        let rw = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
        let map = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, 0x1_0000, std::ptr::null());
        assert!(ro != 0 && wc != 0 && rw != 0 && !map.is_null());
        let view = MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, 0x1_0000).Value as usize;
        assert!(view != 0);
        let (r, _) = regions(&[]);
        assert!(inside(&r, rw));
        assert!(!inside(&r, ro), "PAGE_READONLY");
        assert!(!inside(&r, wc), "PAGE_WRITECOMBINE");
        assert!(!inside(&r, view), "MEM_MAPPED");
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
        windows_sys::Win32::Foundation::CloseHandle(map);
        for p in [ro, wc, rw] {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
        }
    }
}
