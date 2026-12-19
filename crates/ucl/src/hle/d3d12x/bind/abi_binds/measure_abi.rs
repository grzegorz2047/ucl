use super::*;
use std::hint::black_box;
use std::time::Instant;

fn sample(n: usize) -> State {
    let mut s = State::default();
    let mut params = vec![
        Param::Descriptor { at: 0 },
        Param::Table { at: 8 },
        Param::Table { at: 8 },
        Param::Constants { at: 12, count: 1 },
    ];
    for at in (16..n).step_by(16) {
        params.push(Param::Descriptor { at: at as u32 });
        params.push(Param::Table { at: at as u32 + 8 });
    }
    let layout = Layout {
        params,
        size: n as u32,
        ..Default::default()
    };
    s.args = (0..n).map(|k| (k ^ 19) as u8).collect();
    s.args_gfx = (0..n).map(|k| (k ^ 88) as u8).collect();
    s.layout = Some(Arc::new(layout));
    s.layout_gfx = Some(Arc::new(Layout {
        params: vec![Param::Table { at: 4 }; 17],
        size: n as u32,
        ..Default::default()
    }));
    s
}
#[test]
fn abi_snapshot_owned_and_nested() {
    for n in [
        0, 1, 7, 8, 11, 12, 16, 19, 32, 63, 64, 127, 256, 512, 1023, 1024, 1025, 2048, 4096,
    ] {
        let mut s = sample(n);
        let a = take_abi_args(&s, false);
        let b = take_abi_args(&s, true);
        assert!(Arc::ptr_eq(
            a.0.as_ref().unwrap(),
            s.layout.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            b.0.as_ref().unwrap(),
            s.layout_gfx.as_ref().unwrap()
        ));
        let mut saved = Vec::new();
        for i in 0..7 {
            s.args.fill(i);
            saved.push(take_abi_args(&s, false));
        }
        let old = sample(n);
        assert_eq!(&*a.1, &old.args[..]);
        assert_eq!(&*b.1, &old.args_gfx[..]);
        drop(s);
        for (i, p) in saved.into_iter().rev().enumerate() {
            assert_eq!(&*p.1, vec![(6 - i) as u8; n]);
        }
        drop((a, b));
        ABI_SPARE.with(|s| assert!(s.take().capacity() <= ABI_SPARE_LIMIT));
    }
}
#[test]
fn abi_snapshot_reuses_allocation() {
    let s = sample(128);
    let p = take_abi_args(&s, true);
    let old = p.1.as_ptr() as usize;
    drop(p);
    let q = take_abi_args(&s, false);
    assert_eq!(q.1.as_ptr() as usize, old);
    assert_eq!(&*q.1, &s.args[..]);
    assert!(take_abi_args(&State::default(), true).0.is_none());
}

const PAGE: usize = 4096;
struct Range(*mut c_void);
impl Range {
    unsafe fn new() -> Self {
        use windows_sys::Win32::System::Memory::*;
        let ptr = VirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        assert!(!ptr.is_null());
        for i in 0..4 {
            std::ptr::write_bytes(ptr.cast::<u8>().add(i * PAGE), 0x51 + i as u8, PAGE);
        }
        Self(ptr)
    }
    unsafe fn hole(&self) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_DECOMMIT};
        assert_ne!(
            VirtualFree(self.0.cast::<u8>().add(2 * PAGE).cast(), PAGE, MEM_DECOMMIT),
            0
        );
    }
}
impl Drop for Range {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        unsafe {
            VirtualFree(self.0, 0, MEM_RELEASE);
        }
    }
}
#[test]
fn abi_snapshot_table_read_overwrites_every_byte() {
    unsafe {
        let region = Range::new();
        let base = region.0 as usize;
        let mut data = [0xff; 8192];
        let read = super::super::super::title_textures::read_committed_into;
        assert!(read(base, &mut data));
        assert!(data[..PAGE].iter().all(|b| *b == 0x51) && data[PAGE..].iter().all(|b| *b == 0x52));
        region.hole();
        for offset in [PAGE, 2 * PAGE, PAGE / 2, PAGE + 1, 2 * PAGE - 17] {
            data.fill(0xcc);
            assert!(!read(base + offset, &mut data));
            for (i, &v) in data.iter().enumerate() {
                let idx = (offset + i) / PAGE;
                assert_eq!(v, if idx == 2 { 0 } else { 0x51 + idx as u8 });
            }
        }
        assert!(!read(usize::MAX - 100, &mut data));
        assert!(data.iter().all(|&b| b == 0));
    }
}

#[inline(never)]
fn sink(layout: Option<&Layout>, args: &[u8]) -> u64 {
    let mut n = 0u64;
    let Some(l) = layout else { return 0 };
    for v in console_list::root_views(l, args) {
        n = n.wrapping_add(v);
    }
    for p in &l.params {
        let Param::Table { at } = *p else { continue };
        if let Some(b) = args.get(at as usize..at as usize + 4) {
            n = n.wrapping_add(u32::from_le_bytes(b.try_into().unwrap()) as u64);
        }
    }
    n
}
#[inline(never)]
fn timed<const B: bool>(source: &Mutex<State>, count: usize) -> (u64, u64) {
    let mut x = 0u64;
    let start = Instant::now();
    for i in 0..count {
        let s = source.lock().unwrap();
        let gfx = i & 1 == 1;
        if B {
            let (l, v) = take_abi_args(&s, gfx);
            drop(s);
            x = x.wrapping_add(sink(l.as_deref(), black_box(&v)));
        } else {
            let (l, v) = if gfx {
                (s.layout_gfx.clone(), s.args_gfx.clone())
            } else {
                (s.layout.clone(), s.args.clone())
            };
            drop(s);
            x = x.wrapping_add(sink(l.as_deref(), black_box(&v)));
        }
    }
    (start.elapsed().as_nanos() as u64, x)
}
#[inline(never)]
fn read_bench<const B: bool>(at: usize, count: usize) -> (u64, u64) {
    let mut table = [0u8; 8192];
    let mut x = 0u64;
    let start = Instant::now();
    for _ in 0..count {
        if !B {
            table.fill(0);
        }
        let full = unsafe {
            super::super::super::title_textures::read_committed_into(black_box(at), &mut table)
        };
        x = x.wrapping_add(u64::from(full));
        for b in black_box(&table).chunks_exact(32) {
            x = x.wrapping_add(u64::from(b[15]));
        }
    }
    (start.elapsed().as_nanos() as u64, x)
}
#[test]
#[ignore = "isolated optimized host run"]
fn measure_abi_snapshot_and_table_read() {
    let mut rows = 0;
    for n in [16, 64, 128, 256, 512, 1024, 2048, 8192, 8193] {
        let count = if n < 8192 { 30000 } else { 1200 };
        let state = Mutex::new(sample(n));
        let region = unsafe { Range::new() };
        if n == 8193 {
            unsafe {
                region.hole();
            }
        }
        let mut expected = None;
        for block in 0..11 {
            for slot in 0..4 {
                let b = (slot == 1 || slot == 2) ^ (block % 2 == 1);
                let (ns, x) = if n < 8192 {
                    if b {
                        timed::<true>(&state, count)
                    } else {
                        timed::<false>(&state, count)
                    }
                } else if b {
                    read_bench::<true>(region.0 as usize + PAGE, count)
                } else {
                    read_bench::<false>(region.0 as usize + PAGE, count)
                };
                assert_eq!(*expected.get_or_insert(x), x);
                if block == 0 {
                    continue;
                }
                println!("BIND20 n={n} block={block} slot={slot} opt={} count={count} ns={ns} digest={x}",b as u8);
                rows += 1;
            }
        }
    }
    assert_eq!(rows, 360);
    println!("BIND20_DONE rows={rows}");
}
