use super::*;
use std::hint::black_box;

type Range = (usize, usize);
const MAX: usize = MAX_TABLE_SCAN_SLOTS;
const WIDTH: usize = SLOT as usize;
const CANARY: Range = (usize::MAX, usize::MAX);

fn scalar(table: usize, n: usize, out: &mut [Range]) -> (usize, bool) {
    let mut found = 0;
    for k in 0..n {
        let mut words = [0u32; 4];
        if !unsafe { crate::hle::dstorage::read_own(table + k * WIDTH, words.as_mut_ptr().cast(), 16) } {
            return (found, false);
        }
        if let Some(r) = vsharp_buffer_range(&words) {
            out[found] = r;
            found += 1;
        }
    }
    (found, true)
}

fn payload(n: usize) -> Vec<u8> {
    let mut b = vec![0xA5; n * WIDTH];
    for (i, dst) in b.chunks_exact_mut(WIDTH).enumerate() {
        let mut w = [0x10000 + (i as u32) * 4096, 4 | (8 << 16), 300, 0];
        match i % 8 {
            1 => w[3] = 8 << 28,
            2 => w[2] = 0,
            3 => w[2] = u32::MAX,
            4 => w[2] = (MAX_TABLE_BUFFER_READ_BYTES / 8 + 1) as u32,
            5 => w = [0, 0, 32, 0],
            6 => w[1] = 3,
            _ => {}
        }
        for (i, value) in w.into_iter().enumerate() {
            dst[4 * i..4 * i + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    b
}

#[test]
fn table_batch_matches_scalar_across_page_edges() {
    let bytes = payload(MAX);
    let mut expected = [CANARY; MAX];
    let mut checked = 0;
    for count in 1..=MAX {
        let (found, ok) = scalar(bytes.as_ptr() as usize, count, &mut expected);
        assert!(ok);
        for start in [0x10_0000, 0x10_0fc0, 0x10_0ff0, 0x10_0ff8, 0x10_0fff, 0x10_0003] {
            let mut out = [CANARY; MAX];
            let mut calls = 0;
            let got = title_buffer_ranges_with(start, count, &mut out, |at, dst, len| {
                calls += 1;
                let off = at - start;
                assert_eq!(off % WIDTH, 0);
                assert!(len >= 16 && (len - 16) % WIDTH == 0);
                assert!(off + len <= (count - 1) * WIDTH + 16);
                assert!(len == 16 || at / 4096 == (at + len - 1) / 4096);
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(off), dst, len) }
                true
            });
            assert_eq!(got, (found, true));
            assert_eq!(out, expected);
            if start == 0x10_0000 { assert_eq!(calls, 1); }
            checked += 1;
        }
    }
    println!("TABLE21_WINDOWS cases={checked}");
}

#[test]
fn table_batch_partial_write_unreadable_prefix_and_retry() {
    let bytes = payload(MAX);
    for hole in 0..=MAX {
        let mut expected = [CANARY; MAX];
        let (found, _) = scalar(bytes.as_ptr() as usize, hole, &mut expected);
        let mut out = [CANARY; MAX];
        let mut end = 0;
        let got = title_buffer_ranges_with(0x10_0000, MAX, &mut out, |at, dst, len| {
            let off = at - 0x10_0000;
            if len > 16 {
                unsafe { std::ptr::write_bytes(dst, 0xCC, len / 2) }
                return false;
            }
            assert_eq!(off, end);
            end += WIDTH;
            if off / WIDTH == hole { return false; }
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(off), dst, len) }
            true
        });
        assert_eq!(got, (found, false));
        assert_eq!(out, expected);
        assert_eq!(end, (hole + 1).min(MAX) * WIDTH);
    }
    let mut out = [CANARY; MAX];
    for (addr, count) in [(usize::MAX - 15, 2), (64, MAX + 1), (64, 0)] {
        assert_eq!(title_buffer_ranges_with(addr, count, &mut out, |_,_,_| panic!()), (0, false));
        assert_eq!(out, [CANARY; MAX]);
    }
}

#[test]
fn table_batch_real_page_transition() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc,VirtualFree,MEM_RESERVE,MEM_COMMIT,MEM_RELEASE,PAGE_READWRITE};
    let bytes = payload(MAX);
    unsafe {
        let p = VirtualAlloc(std::ptr::null(),8192,MEM_RESERVE,PAGE_READWRITE);
        assert!(!p.is_null());
        struct Free(*mut std::ffi::c_void);
        impl Drop for Free {
            fn drop(&mut self) { unsafe { VirtualFree(self.0,0,MEM_RELEASE); } }
        }
        let _owned=Free(p);
        assert_eq!(VirtualAlloc(p,4096,MEM_COMMIT,PAGE_READWRITE),p);
        let base = p as usize + 4096 - WIDTH * 8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(),base as *mut u8,WIDTH*8);
        for pass in 0..2 {
            let mut a=[CANARY; MAX];
            let mut b=[CANARY; MAX];
            let control=scalar(base,MAX,&mut a);
            let actual=title_buffer_ranges(base,MAX,&mut b);
            assert_eq!(control,actual);
            assert_eq!(a,b);
            assert_eq!(actual.1,pass==1);
            if pass==0 {
                let tail=(p as usize+4096) as *mut std::ffi::c_void;
                assert_eq!(VirtualAlloc(tail,4096,MEM_COMMIT,PAGE_READWRITE),tail);
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(WIDTH*8),tail.cast(),WIDTH*(MAX-8));
            }
        }
    }
}

#[test]
#[ignore = "CPU only, optimized binary, no other test threads"]
fn measure_title_table_batch() {
    let payload = payload(MAX);
    let mut bytes=vec![0u8; 3*4096];
    let align=4096-(bytes.as_ptr() as usize&4095);
    let mut rows=0;
    for (count,offset) in [(1,0),(2,0),(4,0),(8,0),(16,0),(32,0),(32,4096-512),(32,4096-32)] {
        let start=align+offset;
        bytes[start..start+payload.len()].copy_from_slice(&payload);
        let base=bytes[start..].as_ptr() as usize;
        let mut expected=[CANARY; MAX];
        let wanted=scalar(base,count,&mut expected);
        let mut out=[CANARY; MAX];
        let loops=10000/count;
        for block in 0..=10 {
            for j in 0..4 {
                let fast=(j==1 || j==2) ^ (block%2==1);
                let mut sum=0;
                let t=std::time::Instant::now();
                for _ in 0..loops {
                    let r=if fast { title_buffer_ranges(black_box(base),black_box(count),black_box(&mut out)) }
                        else { scalar(black_box(base),black_box(count),black_box(&mut out)) };
                    assert_eq!(r,wanted);
                    sum+=r.0;
                    black_box(&out);
                }
                let ns=t.elapsed().as_nanos();
                assert_eq!(out,expected);
                if block==0 {continue}
                println!("TABLE21 n={count} offset={offset} block={block} slot={j} fast={} loops={loops} ns={ns} digest={sum}",fast as u8);
                rows+=1;
            }
        }
    }
    println!("TABLE21_DONE rows={rows}");
}
