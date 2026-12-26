#![cfg(feature = "t-core-host")]
use super::*;

fn request(options: u64, dst: u64, dst_size: u32, src: u64, offset: u64, src_size: u32) -> [u8; REQUEST_BYTES] {
    let mut b = [0u8; REQUEST_BYTES];
    b[0..8].copy_from_slice(&options.to_le_bytes());
    b[8..16].copy_from_slice(&dst.to_le_bytes());
    b[0x18..0x1C].copy_from_slice(&dst_size.to_le_bytes());
    b[0x20..0x28].copy_from_slice(&src.to_le_bytes());
    b[0x28..0x30].copy_from_slice(&offset.to_le_bytes());
    b[0x30..0x34].copy_from_slice(&src_size.to_le_bytes());
    b
}

#[test]
fn idle_lines_come_after_ten_seconds_then_every_minute() {
    let mut i = idle_state::Idle::default();
    assert_eq!(i.due(0, 50_000), None, "nothing was ever read");
    assert_eq!(i.due(7, 52_000), None);
    assert_eq!(i.due(7, 61_999), None);
    assert_eq!(i.due(7, 62_000), Some(10_000));
    assert_eq!(i.due(7, 121_999), None);
    assert_eq!(i.due(7, 122_000), Some(70_000));
    assert_eq!(i.due(8, 124_000), None, "a request starts it again");
    assert_eq!(i.due(8, 134_000), Some(10_000));
}

/// A queue the newer factory makes with `AutoSubmitDisabled` runs its requests at `Submit`
/// only, not when it is half full; one made without the option still submits by itself.
#[test]
fn a_queue_with_auto_submit_disabled_waits_for_submit() {
    use std::time::{Duration, Instant};
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY_X1, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue1: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(10));
        for (options, by_itself) in [(AUTO_SUBMIT_DISABLED, false), (0, true)] {
            let mut desc = [0u8; 0x20];
            desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory source
            desc[8..10].copy_from_slice(&4u16.to_le_bytes()); // capacity 4: half full at 2
            desc[10] = 2;
            desc[0x18..0x20].copy_from_slice(&options.to_le_bytes());
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue1(f, desc.as_ptr(), &IID_QUEUE_X1, &mut q), S_OK);
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));

            let src = [0x5Au8; 64];
            let dst = [vec![0u8; 64], vec![0u8; 64]];
            for d in &dst {
                enqueue(q, request(SOURCE_MEMORY_BIT, d.as_ptr() as u64, 64, src.as_ptr() as u64, 0, 64).as_ptr());
            }
            let done = || dst.iter().all(|d| d.iter().all(|b| std::ptr::read_volatile(b) == 0x5A));
            let t = Instant::now();
            while !done() && t.elapsed() < Duration::from_millis(300) {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(done(), by_itself, "options {options:#x}: a half-full queue submits by itself only without AutoSubmitDisabled");
            if !by_itself {
                submit(q);
                let t = Instant::now();
                while !done() && t.elapsed() < Duration::from_secs(5) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                assert!(done(), "Submit runs the queue's requests");
            }
            queue_close(q);
            queue_release(q);
        }
    }
}

/// A full queue made with `AutoSubmitDisabled` holds the next enqueue until another thread's
/// `Submit` takes its entries, and `Close` lets a held enqueue go (into the closed queue).
#[test]
fn a_full_queue_with_auto_submit_disabled_holds_an_enqueue_until_submit() {
    use std::time::{Duration, Instant};
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY_X1, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue1: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(10));
        let mut desc = [0u8; 0x20];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory source
        desc[8..10].copy_from_slice(&2u16.to_le_bytes()); // capacity 2
        desc[10] = 2;
        desc[0x18..0x20].copy_from_slice(&AUTO_SUBMIT_DISABLED.to_le_bytes());
        for close_instead in [false, true] {
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue1(f, desc.as_ptr(), &IID_QUEUE_X1, &mut q), S_OK);
            let qv = *(q as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
            let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));

            let src = [0x3Cu8; 64];
            let dst = [vec![0u8; 64], vec![0u8; 64], vec![0u8; 64]];
            let req = |k: usize| request(SOURCE_MEMORY_BIT, dst[k].as_ptr() as u64, 64, src.as_ptr() as u64, 0, 64);
            enqueue(q, req(0).as_ptr());
            enqueue(q, req(1).as_ptr());
            // the queue is full: a third enqueue waits
            let (third, qa) = (req(2), q as usize);
            let t = std::thread::spawn(move || {
                let e: unsafe extern "system" fn(*mut c_void, *const u8) = enqueue;
                e(qa as *mut c_void, third.as_ptr());
            });
            std::thread::sleep(Duration::from_millis(200));
            assert!(!t.is_finished(), "an enqueue into a full queue waits");
            if close_instead {
                queue_close(q);
            } else {
                submit(q);
            }
            let t0 = Instant::now();
            while !t.is_finished() && t0.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(t.is_finished(), "{} lets the held enqueue go", if close_instead { "Close" } else { "Submit" });
            t.join().unwrap();
            if !close_instead {
                submit(q);
                let done = || dst.iter().all(|d| d.iter().all(|b| std::ptr::read_volatile(b) == 0x3C));
                let t0 = Instant::now();
                while !done() && t0.elapsed() < Duration::from_secs(5) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                assert!(done(), "all three requests ran");
                queue_close(q);
            }
            queue_release(q);
        }
    }
}

#[test]
fn a_refused_factory_iid_returns_e_nointerface_and_clears_out() {
    unsafe {
        // The two IIDs the factory answers.
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let mut fx = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY_X1, &mut fx), S_OK);
        // An IID the factory does not answer: refused with E_NOINTERFACE, out pointer
        // cleared, and (per #161) the refusal is named in the log by warn_once.
        let unknown = GUID::from_u128(0xdead_beef_0000_4000_8000_001122334455);
        let mut p = 1usize as *mut c_void; // non-null on entry, must be cleared
        assert_eq!(DStorageGetFactory(&unknown, &mut p), E_NOINTERFACE);
        assert!(p.is_null(), "a refused QueryInterface clears the out pointer");
    }
}

#[test]
fn requests_are_checked_like_the_console() {
    let ok = Request::parse(&request(0, 0x1000, 64, 0x2000, 0, 64));
    assert_eq!(ok.check(false), Ok(()));
    assert_eq!(ok.check(true), Err(E_SOURCE_TYPE));
    let mem = Request::parse(&request(SOURCE_MEMORY_BIT | 1, 0x1000, 64, 0x2000, 0x99, 20));
    assert_eq!((mem.offset, mem.check(true)), (0, Ok(())), "a memory source has no offset");
    assert_eq!(Request::parse(&request(1, 0x1000, 20, 0x2000, 0, 20)).check(false), Err(E_DESTINATION_SIZE));
    assert_eq!(Request::parse(&request(2 << BCPACK_SHIFT, 0x1000, 64, 0x2000, 0, 20)).check(false), Err(E_DECOMPRESSION), "BCPack BC2");
    assert_eq!(Request::parse(&request(6 << BCPACK_SHIFT, 0x1000, 64, 0x2000, 0, 20)).check(false), Ok(()), "BCPack BC6H");
    assert_eq!(Request::parse(&request(7 << BCPACK_SHIFT, 0x1000, 24, 0x2000, 0, 20)).check(false), Err(E_DESTINATION_SIZE), "BCPack BC7 part block");
    assert_eq!(Request::parse(&request(4 << BCPACK_SHIFT, 0x1000, 12, 0x2000, 0, 20)).check(false), Err(E_DESTINATION_SIZE), "BCPack BC4 part block");
    assert_eq!(Request::parse(&request(0, 0, 64, 0x2000, 0, 64)).check(false), Err(E_ACCESS_VIOLATION));
}

/// A page taken away to another of its addresses between the two steps comes back for the write;
/// memory that is gone is refused after one more try, and nobody tries for ever.
#[test]
fn a_page_taken_away_meanwhile_comes_back() {
    let run = |back: &[bool], used: &[bool]| {
        let (mut b, mut u) = (back.iter().copied(), used.iter().copied());
        let r = retry_with(|| b.next().unwrap_or(false), || u.next().unwrap_or(false));
        (r, b.len(), u.len())
    };
    assert_eq!(run(&[false], &[true]), ((true, 1), 0, 0), "there at once");
    assert_eq!(run(&[false, true], &[false, true]), ((true, 2), 0, 0), "taken away, brought back");
    assert_eq!(run(&[true, true, true], &[false, false, true]), ((true, 3), 0, 0));
    assert_eq!(run(&[false, false], &[false, true]), ((true, 2), 0, 0), "another thread brought it back");
    assert_eq!(run(&[false, false, true], &[false, false, true]), ((false, 2), 1, 1), "gone");
    assert_eq!(run(&[true; 20], &[false; 20]), ((false, 8), 12, 12), "bounded");
}

/// A write behind the copy of a page that moves is done again, and nobody tries for ever.
#[test]
fn a_write_during_a_move_is_done_again() {
    let run = |moves: &[u64], wrote: &[bool]| {
        let (m, mut w) = (std::cell::RefCell::new(moves.iter().copied()), wrote.iter().copied());
        until_still(|| m.borrow_mut().next().unwrap_or(9), || w.next().unwrap_or(true))
    };
    assert_eq!(run(&[4, 4], &[true]), (true, 1), "nothing moved");
    assert_eq!(run(&[4, 5, 5], &[true, true]), (true, 2), "moved once");
    assert_eq!(run(&[4, 5], &[true, false]), (false, 2), "and is gone");
    assert_eq!(run(&[0, 1, 2, 3, 4, 5, 6, 7, 8], &[true; 9]), (true, 8), "bounded");
}

/// A destination (or memory source) in a GPU view of the title's memory is reached at the CPU
/// view behind it – the CPU cannot touch the GPU view, and such a request failed with
/// E_ACCESS_VIOLATION; a range that runs past the view is refused, and every other address,
/// every one without view windows too, is used as it is.
#[test]
fn a_range_in_a_gpu_view_is_reached_at_its_cpu_view() {
    use crate::hle::kernelx::mirrors;
    const SIZE: usize = 67 << 16;
    // (addresses far above anything Windows hands out: only the pairing is used)
    let (c, g) = (0x7250_0000_0000usize, 0x7258_0000_0000usize);
    mirrors::reserved(c, SIZE, 0x2040_2000, 0x04);
    assert!(mirrors::reserved(g, SIZE, 0x2040_2000, 0x801));
    let view = |a: usize| (g..g + SIZE).contains(&a);
    assert_eq!(cpu_range_in(g + 0x1_2340, 0x800, view), Some(c + 0x1_2340));
    assert_eq!(cpu_range_in(g + SIZE - 0x100, 0x100, view), Some(c + SIZE - 0x100));
    assert_eq!(cpu_range_in(g + SIZE - 0x100, 0x101, view), None, "past the view's end");
    assert_eq!(cpu_range_in(g, 0, view), Some(c));
    assert_eq!(cpu_range_in(c + 0x40, 0x100, view), Some(c + 0x40), "the CPU view itself");
    assert_eq!(cpu_range_in(g + 0x40, 0x100, |_| false), Some(g + 0x40), "no view windows: as it was");
    mirrors::released(c);
    assert_eq!(cpu_range_in(g + 0x40, 0x100, view), Some(g + 0x40), "unpaired: as it was (and refused where it is written)");
}

/// A range over GPU-view pages the queue's page mappings keep apart is refused (it would be
/// written into another page's bytes); one inside a single page is reached where that page is
/// kept, and one over pages never named at the CPU view, as before.
#[test]
fn a_range_over_gpu_view_pages_kept_apart_is_refused() {
    use crate::hle::d3d12x::gpu_view_demand::cpu_run;
    use crate::hle::kernelx::{self, mirrors::{self, PAGE}};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        // a pair of views of a size of the test's own, and two physical pages at their home:
        // the pool
        let size = 229 * PAGE;
        let c = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        let g = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(c != 0 && g != 0);
        mirrors::reserved(c, size, 0x2040_2000, 0x04);
        assert!(mirrors::reserved(g, size, 0x2040_2000, 0x801));
        let (mut n, mut pages) = (2usize, [0usize; 2]);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, pages.as_mut_ptr()) as usize;
        assert_ne!(home, 0);
        // pool page 1 at view page 0, pool page 0 at view page 1: kept apart
        let ranges: [[u32; 3]; 2] = [[0, 1, 1], [0, 0, 1]];
        let batch = [g as u64, 2, ranges.as_ptr() as u64];
        assert!(mirrors::apply_batches(1, batch.as_ptr() as usize, home, 2).is_some());
        let view = |a: usize| (g..g + size).contains(&a);
        assert_eq!(cpu_run(g as u64, 2 * PAGE as u64), None);
        assert_eq!(cpu_range_in(g + PAGE - 8, 16, view), None, "over two pages kept apart");
        assert_eq!(cpu_range_in(g + 8, 16, view), Some(home + PAGE + 8), "inside one: where it is kept");
        assert_eq!(cpu_range_in(g + PAGE + 8, 16, view), Some(home + 8));
        assert_eq!(cpu_range_in(g + 2 * PAGE, 2 * PAGE, view), Some(c + 2 * PAGE), "pages never named: the CPU view");
        kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
        mirrors::released(c);
        VirtualFree(c as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(g as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn a_memory_queue_inflates_zlib_and_reports_through_status_and_errors() {
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let call = |i: usize| *vt.add(i);
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(call(3));
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        desc[10] = 0;
        let mut bad = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut bad), E_MEMORY_QUEUE_PRIORITY, "a memory queue is realtime");
        desc[10] = 3;
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut bad), E_QUEUE_PRIORITY, "no such priority");
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(call(5));
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        let plain = b"UCL DirectStorage zlib payload, UCL DirectStorage zlib payload".to_vec();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let mut dst = vec![0u8; plain.len()];
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        enqueue(q, request(SOURCE_MEMORY_BIT | 1, dst.as_mut_ptr() as u64, dst.len() as u32, packed.as_ptr() as u64, 0, packed.len() as u32).as_ptr());
        status(q, s, 0);
        // a refused request: the next status reports it, the error record names it
        enqueue(q, request(SOURCE_MEMORY_BIT, dst.as_mut_ptr() as u64, 8, packed.as_ptr() as u64, 0, 4).as_ptr());
        status(q, s, 1);
        submit(q);
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
        let t = std::time::Instant::now();
        while !complete(s, 1) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, E_DESTINATION_SIZE));
        assert_eq!(dst, plain);
        let record: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(10));
        let mut rec = [0u8; ERROR_RECORD_BYTES];
        record(q, rec.as_mut_ptr());
        assert_eq!((u32::from_le_bytes(rec[0..4].try_into().unwrap()), i32::from_le_bytes(rec[8..12].try_into().unwrap())), (1, E_DESTINATION_SIZE));
        let qinfo: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(11));
        let mut info = [0u8; 0x1C];
        qinfo(q, info.as_mut_ptr());
        assert_eq!((info[10], u16::from_le_bytes([info[0x18], info[0x19]])), (2, 8));
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

fn request_ex(
    options: u64,
    dst: u64,
    dst_page_offset: u16,
    dst_size: u32,
    src: u64,
    offset_or_page_off: u64,
    src_size: u32,
    intermediate_size: u32,
    tag: u64,
) -> [u8; REQUEST_BYTES] {
    let mut b = request(options, dst, dst_size, src, offset_or_page_off, src_size);
    b[0x10..0x12].copy_from_slice(&dst_page_offset.to_le_bytes());
    b[0x34..0x38].copy_from_slice(&intermediate_size.to_le_bytes());
    b[0x38..0x40].copy_from_slice(&tag.to_le_bytes());
    b
}

#[repr(C)]
struct MockFence {
    vtbl: *const usize,
    refs: AtomicU32,
    signalled: std::sync::atomic::AtomicU64,
}

fn mock_fence_vtbl() -> &'static [usize] {
    unsafe extern "system" fn qi(_p: *mut c_void, _riid: *const GUID, _out: *mut *mut c_void) -> HRESULT {
        E_NOINTERFACE
    }
    unsafe extern "system" fn add(p: *mut c_void) -> u32 {
        (*(p as *const MockFence)).refs.fetch_add(1, Ordering::Relaxed) + 1
    }
    unsafe extern "system" fn rel(p: *mut c_void) -> u32 {
        (*(p as *const MockFence)).refs.fetch_sub(1, Ordering::AcqRel) - 1
    }
    unsafe extern "system" fn sig(p: *mut c_void, val: u64) -> HRESULT {
        (*(p as *const MockFence)).signalled.store(val, Ordering::Release);
        S_OK
    }
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        let mut v = vec![0usize; FENCE_SIGNAL + 1];
        v[0] = qi as usize;
        v[1] = add as usize;
        v[2] = rel as usize;
        v[FENCE_SIGNAL] = sig as usize;
        Box::leak(v.into_boxed_slice())
    })
}

#[test]
fn cancel_pending_and_submitted_requests_by_tag() {
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory queue
        desc[8..10].copy_from_slice(&32u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 3, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let signal: unsafe extern "system" fn(*mut c_void, *mut c_void, u64) = std::mem::transmute(*qv.add(5));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let cancel: unsafe extern "system" fn(*mut c_void, u64, u64) = std::mem::transmute(*qv.add(7));
        let record: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(10));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        let src_a = b"SUBMITTED_CANCELLED";
        let src_b = b"SUBMITTED_KEPT_____";
        let src_c = b"POST_CANCEL_MATCH__";
        let src_d = b"PENDING_CANCELLED__";
        let mut dst_a = vec![0u8; src_a.len()];
        let mut dst_b = vec![0u8; src_b.len()];
        let mut dst_c = vec![0u8; src_c.len()];
        let mut dst_d = vec![0u8; src_d.len()];

        let fence = MockFence {
            vtbl: mock_fence_vtbl().as_ptr(),
            refs: AtomicU32::new(1),
            signalled: std::sync::atomic::AtomicU64::new(0),
        };
        let fence_ptr = &fence as *const MockFence as *mut c_void;

        // Block the worker deterministically so the submitted batch sits in the channel.
        let gate = Arc::new(std::sync::Barrier::new(2));
        queue(q).enqueue(Entry::Gate(Arc::clone(&gate)));
        // Submitted + matching tag (0x1001 & 0xF000 == 0x1000) -> cancelled.
        enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_a.as_mut_ptr() as u64, 0, dst_a.len() as u32, src_a.as_ptr() as u64, 0, src_a.len() as u32, 0, 0x1001).as_ptr());
        // Submitted + matching tag pointing to unwritable address (0x10) -> cancelled before execute, so S_OK & 0 errors!
        enqueue(q, request_ex(SOURCE_MEMORY_BIT, 0x10, 0, 4, src_a.as_ptr() as u64, 0, 4, 0, 0x1002).as_ptr());
        // Submitted + non-matching tag (0x2001) -> executes.
        enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_b.as_mut_ptr() as u64, 0, dst_b.len() as u32, src_b.as_ptr() as u64, 0, src_b.len() as u32, 0, 0x2001).as_ptr());
        status(q, s, 0);
        signal(q, fence_ptr, 42);
        submit(q);
        assert_eq!(fence.refs.load(Ordering::Acquire), 2, "queue holds one fence reference");

        // Also enqueue an unsubmitted request with a matching tag before cancelling.
        enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_d.as_mut_ptr() as u64, 0, dst_d.len() as u32, src_d.as_ptr() as u64, 0, src_d.len() as u32, 0, 0x1003).as_ptr());
        cancel(q, 0xF000, 0x1000);

        // Enqueued AFTER CancelRequestsWithTag with a matching tag -> must NOT be cancelled.
        enqueue(q, request_ex(SOURCE_MEMORY_BIT, dst_c.as_mut_ptr() as u64, 0, dst_c.len() as u32, src_c.as_ptr() as u64, 0, src_c.len() as u32, 0, 0x1004).as_ptr());
        status(q, s, 1);
        submit(q);

        // Release the worker and wait for completion.
        gate.wait();
        let t = std::time::Instant::now();
        while !complete(s, 1) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert!(complete(s, 0) && complete(s, 1));
        assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, S_OK));
        assert!(dst_a.iter().all(|&b| b == 0), "submitted request should be cancelled");
        assert!(dst_d.iter().all(|&b| b == 0), "pending request should be cancelled");
        assert_eq!(dst_b.as_slice(), src_b);
        assert_eq!(dst_c.as_slice(), src_c, "request enqueued after cancel must run");
        assert_eq!(fence.signalled.load(Ordering::Acquire), 42);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1, "fence reference released after signal");
        assert!(queue(q).cancels.lock().unwrap().is_empty(), "expired cancel rules are pruned");

        let mut rec = [0u8; ERROR_RECORD_BYTES];
        record(q, rec.as_mut_ptr());
        assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 0, "cancelled requests do not record errors");

        // Closing a queue with an unsubmitted signal must release its fence ref cleanly.
        signal(q, fence_ptr, 99);
        status(q, s, 2);
        assert_eq!(fence.refs.load(Ordering::Acquire), 2);
        queue_close(q);
        assert_eq!(fence.refs.load(Ordering::Acquire), 1, "queue_close releases pending fence");
        assert_eq!(hresult(s, 2), E_QUEUE_CLOSED);

        queue_release(q);
        status_release(s);
    }
}

/// A request refused at enqueue (here a file source on a memory queue) and
/// then cancelled by tag – submitted or still pending – is no failure: "a cancelled request
/// is not counted as a failure in either IDStorageStatusArray or DSTORAGE_ERROR_RECORD".
/// One with a tag the cancel does not match, or enqueued after it, still fails.
#[test]
fn a_refused_request_that_is_cancelled_is_no_failure() {
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory queue
        desc[8..10].copy_from_slice(&32u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 3, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let cancel: unsafe extern "system" fn(*mut c_void, u64, u64) = std::mem::transmute(*qv.add(7));
        let record: unsafe extern "system" fn(*mut c_void, *mut u8) = std::mem::transmute(*qv.add(10));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        // a file source on this memory queue: refused at enqueue with E_SOURCE_TYPE
        let not_a_file = [0usize; 2];
        let mut dst = [0u8; 4];
        let dst_ptr = dst.as_mut_ptr() as u64;
        let refused = |tag: u64| request_ex(0, dst_ptr, 0, 4, not_a_file.as_ptr() as u64, 0, 4, 0, tag);

        let gate = Arc::new(std::sync::Barrier::new(2));
        queue(q).enqueue(Entry::Gate(Arc::clone(&gate)));
        enqueue(q, refused(0x1001).as_ptr()); // submitted, cancelled below
        status(q, s, 0);
        submit(q);
        enqueue(q, refused(0x1002).as_ptr()); // pending, cancelled below
        enqueue(q, refused(0x2001).as_ptr()); // pending, another tag: still fails
        status(q, s, 1);
        cancel(q, 0xF000, 0x1000);
        enqueue(q, refused(0x1003).as_ptr()); // after the cancel: still fails
        status(q, s, 2);
        submit(q);
        gate.wait();
        let t = std::time::Instant::now();
        while !complete(s, 2) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert!(complete(s, 0) && complete(s, 1) && complete(s, 2));
        assert_eq!(hresult(s, 0), S_OK, "the cancelled submitted request is no failure");
        assert_eq!(hresult(s, 1), E_SOURCE_TYPE, "the cancelled pending one is none; the other tag is one");
        assert_eq!(hresult(s, 2), E_SOURCE_TYPE, "enqueued after the cancel");
        let mut rec = [0u8; ERROR_RECORD_BYTES];
        record(q, rec.as_mut_ptr());
        assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 2, "two failures: tag 0x2001 and the one after the cancel");

        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

#[test]
fn multi_stage_intermediate_size_validation_and_zlib() {
    // Validation matrix for Request::check
    let bc1 = 1u64 << BCPACK_SHIFT;
    let bc2 = 2u64 << BCPACK_SHIFT;
    let bc6h = 6u64 << BCPACK_SHIFT;
    let swiz = 1u64 << SWIZZLE_SHIFT;

    // Zlib only with valid intermediate_size (== dst and < dst)
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 64, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 128, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
    // Zlib only with invalid intermediate_size (<= src or > dst)
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 128, 0x2000, 0, 20, 20, 0)).check(false), Err(E_DESTINATION_SIZE));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT, 0x1000, 0, 64, 0x2000, 0, 20, 96, 0)).check(false), Err(E_DESTINATION_SIZE));
    // Two-stage zlib + BCPack: valid sizes -> Ok for a mode with a decoder, E_DECOMPRESSION for BC2; invalid intermediate -> E_DESTINATION_SIZE
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc6h, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc2, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Err(E_DECOMPRESSION));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc1, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Ok(()));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc1, 0x1000, 0, 256, 0x2000, 0, 20, 20, 0)).check(false), Err(E_DESTINATION_SIZE));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc6h, 0x1000, 0, 256, 0x2000, 0, 20, 20, 0)).check(false), Err(E_DESTINATION_SIZE));
    assert_eq!(Request::parse(&request_ex(ZLIB_BIT | bc6h, 0x1000, 0, 64, 0x2000, 0, 20, 64, 0)).check(false), Err(E_DESTINATION_SIZE));
    // Single-stage BCPack: intermediate must be 0, then E_DECOMPRESSION for BC2
    assert_eq!(Request::parse(&request_ex(bc6h, 0x1000, 0, 256, 0x2000, 0, 20, 0, 0)).check(false), Ok(()));
    assert_eq!(Request::parse(&request_ex(bc2, 0x1000, 0, 256, 0x2000, 0, 20, 0, 0)).check(false), Err(E_DECOMPRESSION));
    assert_eq!(Request::parse(&request_ex(bc1, 0x1000, 0, 256, 0x2000, 0, 20, 0, 0)).check(false), Ok(()));
    assert_eq!(Request::parse(&request_ex(bc1, 0x1000, 0, 256, 0x2000, 0, 20, 64, 0)).check(false), Err(E_DESTINATION_SIZE));
    // Hardware swizzle mode unsupported
    assert_eq!(Request::parse(&request_ex(swiz, 0x1000, 0, 64, 0x2000, 0, 64, 0, 0)).check(false), Err(E_DECOMPRESSION));
    // SourceIsPhysicalPages requires memory source
    assert_eq!(Request::parse(&request_ex(SOURCE_PHYS_PAGES_BIT, 0x1000, 0, 64, 0x2000, 0, 64, 0, 0)).check(false), Err(E_SOURCE_TYPE));

    // End-to-end execution: zlib with intermediate_size < destination_size (padded destination)
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        let plain = b"UCL intermediate-buffer zlib test payload! UCL intermediate-buffer zlib test payload!".to_vec();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        assert!(packed.len() < plain.len());
        let mut dst = vec![0xCCu8; plain.len() + 32];

        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        // Valid intermediate_size == plain.len() < dst.len()
        enqueue(
            q,
            request_ex(SOURCE_MEMORY_BIT | ZLIB_BIT, dst.as_mut_ptr() as u64, 0, dst.len() as u32, packed.as_ptr() as u64, 0, packed.len() as u32, plain.len() as u32, 0).as_ptr(),
        );
        status(q, s, 0);
        // Wrong intermediate_size (1 byte off) -> E_ZLIB_DATA
        let mut dst_bad = vec![0u8; plain.len() + 32];
        enqueue(
            q,
            request_ex(SOURCE_MEMORY_BIT | ZLIB_BIT, dst_bad.as_mut_ptr() as u64, 0, dst_bad.len() as u32, packed.as_ptr() as u64, 0, packed.len() as u32, (plain.len() + 1) as u32, 0).as_ptr(),
        );
        status(q, s, 1);
        submit(q);

        let t = std::time::Instant::now();
        while !complete(s, 1) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, E_ZLIB_DATA));
        assert_eq!(&dst[..plain.len()], plain.as_slice());
        assert!(dst[plain.len()..].iter().all(|&b| b == 0), "trailing padding zeroed");

        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

#[test]
fn error_record_resets_after_retrieval_and_event_is_duplicated() {
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;

    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        // Caller owns and closes the returned error event handle without breaking the queue.
        let ev1 = queue_get_error_event(q);
        assert!(!ev1.is_null());
        assert_ne!(ev1 as usize, queue(q).error_event, "GetErrorEvent must return a duplicated handle");
        assert_eq!(WaitForSingleObject(ev1, 0), WAIT_TIMEOUT);
        assert_ne!(CloseHandle(ev1), 0);

        let ev2 = queue_get_error_event(q);
        assert!(!ev2.is_null());
        assert_eq!(WaitForSingleObject(ev2, 0), WAIT_TIMEOUT);

        // Trigger a refused request -> reported in queue order on Submit().
        let mut dst = [0u8; 8];
        let src = [0u8; 4];
        queue_enqueue_request(q, request(SOURCE_MEMORY_BIT, dst.as_mut_ptr() as u64, 8, src.as_ptr() as u64, 0, 4).as_ptr());
        queue_enqueue_status(q, s, 0);
        assert_eq!(WaitForSingleObject(ev2, 0), WAIT_TIMEOUT, "error event must not signal before Submit");
        queue_submit(q);
        let start = std::time::Instant::now();
        while !status_is_complete(s, 0) && start.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(status_get_hresult(s, 0), E_DESTINATION_SIZE);
        assert_eq!(WaitForSingleObject(ev2, 0), WAIT_OBJECT_0, "error event must signal on failure");

        let mut rec = [0u8; ERROR_RECORD_BYTES];
        queue_retrieve_error_record(q, rec.as_mut_ptr());
        assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 1);
        assert_eq!(i32::from_le_bytes(rec[8..12].try_into().unwrap()), E_DESTINATION_SIZE);
        assert_eq!(u32::from_le_bytes(rec[0xC..0x10].try_into().unwrap()), COMMAND_REQUEST);
        assert_eq!(WaitForSingleObject(ev2, 0), WAIT_TIMEOUT, "RetrieveErrorRecord must reset error event");

        // Second retrieval sees cleared state.
        rec.fill(0xAA);
        queue_retrieve_error_record(q, rec.as_mut_ptr());
        assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(rec[0xC..0x10].try_into().unwrap()), NO_COMMAND);

        assert_ne!(CloseHandle(ev2), 0);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

/// The first failure carries the request's file offset, source size and cancellation tag
/// (DSTORAGE_ERROR_FIRST_FAILURE @0x230 / 0x240 / 0x248), not only its destination and file.
#[test]
fn error_record_has_the_failed_requests_offset_source_size_and_tag() {
    unsafe {
        let path = std::env::temp_dir().join(format!("ucl-dstorage-error-record-{}.bin", std::process::id()));
        std::fs::write(&path, [0u8; 8]).unwrap();
        let wide: Vec<u16> = path.to_str().unwrap().encode_utf16().chain(Some(0)).collect();
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let open_file: unsafe extern "system" fn(*mut c_void, *const u16, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(4));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut file = std::ptr::null_mut();
        assert_eq!(open_file(f, wide.as_ptr(), &IID_FILE, &mut file), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        // 16 bytes at 0x100 of an 8-byte file
        let mut dst = [0u8; 16];
        queue_enqueue_request(q, request_ex(0, dst.as_mut_ptr() as u64, 0, 16, file as u64, 0x100, 16, 0, 0xABCD).as_ptr());
        queue_enqueue_status(q, s, 0);
        queue_submit(q);
        let start = std::time::Instant::now();
        while !status_is_complete(s, 0) && start.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_ne!(status_get_hresult(s, 0), S_OK);

        let mut rec = [0u8; ERROR_RECORD_BYTES];
        queue_retrieve_error_record(q, rec.as_mut_ptr());
        assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(rec[0x20..0x24].try_into().unwrap()), 16);
        assert_eq!(u64::from_le_bytes(rec[0x230..0x238].try_into().unwrap()), 0x100, "FileOffset");
        assert_eq!(u32::from_le_bytes(rec[0x240..0x244].try_into().unwrap()), 16, "SourceSize");
        assert_eq!(u64::from_le_bytes(rec[0x248..0x250].try_into().unwrap()), 0xABCD, "CancellationTag");

        queue_close(q);
        queue_release(q);
        status_release(s);
        file_release(file);
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn queue_release_concurrent_breaks_worker_cycle() {
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;

        for _ in 0..32 {
            let mut q = std::ptr::null_mut();
            assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            let weak = Arc::downgrade(queue(q));

            // Start the worker thread with a buffer-free status entry.
            queue_enqueue_status(q, s, 0);
            queue_submit(q);

            // Race two Release() calls from refs == 2.
            assert_eq!(queue_add_ref(q), 2);
            let barrier = Arc::new(std::sync::Barrier::new(2));
            let q_addr = q as usize;
            let b2 = Arc::clone(&barrier);
            let t = std::thread::spawn(move || {
                b2.wait();
                queue_release(q_addr as *mut c_void);
            });
            barrier.wait();
            queue_release(q);
            t.join().unwrap();

            // Worker must exit and drop the final Arc<QueueInner>.
            let start = std::time::Instant::now();
            while weak.upgrade().is_some() && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert!(weak.upgrade().is_none(), "concurrent Release leaked QueueInner / worker thread");
            status_release(s);
        }
    }
}

#[test]
fn queue_validates_status_and_fence_pointers_and_closed_rejects_work() {
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        // Foreign object pointer (wrong vtable) must be ignored safely by EnqueueStatus.
        let bogus_vtbl: [usize; 4] = [0; 4];
        let mut bogus_obj: [*const usize; 2] = [bogus_vtbl.as_ptr(), std::ptr::null()];
        queue_enqueue_status(q, bogus_obj.as_mut_ptr() as *mut c_void, 0);
        // Null-vtable fence must be ignored safely by EnqueueSignal.
        let mut null_vtbl_fence: [*const usize; 1] = [std::ptr::null()];
        queue_enqueue_signal(q, null_vtbl_fence.as_mut_ptr() as *mut c_void, 1);
        assert!(queue(q).pending.lock().unwrap().entries.is_empty());

        // Pending status fails with E_QUEUE_CLOSED on Close().
        queue_enqueue_status(q, s, 0);
        queue_close(q);
        assert_eq!(status_get_hresult(s, 0), E_QUEUE_CLOSED);

        // Subsequent EnqueueStatus / Submit on closed queue do not mutate status or spawn a worker.
        inner::<StatusInner>(s).slots[1].store(S_OK, Ordering::Release);
        queue_enqueue_status(q, s, 1);
        queue_submit(q);
        assert_eq!(status_get_hresult(s, 1), S_OK);
        assert!(queue(q).pending.lock().unwrap().entries.is_empty());
        assert!(queue(q).worker.lock().unwrap().is_none());

        queue_release(q);
        status_release(s);
    }
}

/// A slot nothing was enqueued into is complete with S_OK, so a title that waits for
/// IsComplete before (re)using a slot does not wait forever on its first use.
#[test]
fn a_new_status_array_slot_is_complete() {
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 4, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        assert!(status_is_complete(s, 3));
        assert_eq!(status_get_hresult(s, 3), S_OK);
        status_release(s);
    }
}

/// A destination page array whose entry is still 0 at EnqueueRequest and gets its page
/// before the request's turn: the data arrives (a retail title's streaming).
#[test]
fn a_destination_page_filled_in_after_enqueue() {
    use crate::hle::kernelx::{AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
    if crate::gpu::uma::get().is_none() {
        return;
    }
    unsafe {
        let mut count = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);

        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&16u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        // where the pages can be read back: mapped into a reservation
        let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            2 * PHYS_PAGE_SIZE,
            windows_sys::Win32::System::Memory::MEM_RESERVE,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        );
        assert!(!reserved.is_null());
        assert_eq!(MapTitlePhysicalPages(reserved, 2, 0, 4, pages.as_mut_ptr()), reserved);

        // 0. the title's table: the second entry has no page yet when the request is enqueued
        let data: Vec<u8> = (0..0x1800u32).map(|i| (i * 13 + 5) as u8).collect();
        let page_off = (PHYS_PAGE_SIZE - 0x800) as u16;
        let mut table = Box::new([pages[0], 0usize]);
        enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table.as_ptr() as u64, page_off, data.len() as u32, data.as_ptr() as u64, 0, data.len() as u32, 0, 0).as_ptr());
        std::ptr::write_volatile(&mut table[1], pages[1]);
        status(q, s, 0);

        // 1. an entry that is still 0 at the request's turn is refused as before
        let empty = Box::new([0usize]);
        enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, empty.as_ptr() as u64, 0, 16, data.as_ptr() as u64, 0, 16, 0, 0).as_ptr());
        status(q, s, 1);

        submit(q);
        let t = std::time::Instant::now();
        while !complete(s, 1) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!((hresult(s, 0), hresult(s, 1)), (S_OK, E_ACCESS_VIOLATION));
        let got = std::slice::from_raw_parts((reserved as *const u8).add(page_off as usize), data.len());
        assert_eq!(got, &data[..], "the bytes cross from the page that was there into the one filled in later");

        MapTitlePhysicalPages(reserved, 2, 0, 4, std::ptr::null_mut());
        windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

/// A destination page array with a deferred (0) entry whose memory is decommitted while
/// requests are on the queue (#476): the worker's reread fails the request
/// (E_ACCESS_VIOLATION) and never faults, whatever the array's state at that moment.
#[test]
fn a_deferred_page_array_unmapped_under_the_worker_fails_the_request() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const REQUESTS: u32 = 20_000;
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&64u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 1, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        // the title's page table: one entry, still 0 (the page comes later), on a page of its own
        let table = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(table, 0);
        let data = [0x5Au8; 16];

        // the title frees and reuses that memory while the requests wait for their turn
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let toggler = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    VirtualFree(table as *mut c_void, 0x1000, MEM_DECOMMIT);
                    VirtualAlloc(table as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE);
                }
            })
        };
        for i in 0..REQUESTS {
            enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, table as u64, 0, 16, data.as_ptr() as u64, 0, 16, 0, 0).as_ptr());
            if i % 16 == 15 {
                submit(q);
            }
        }
        status(q, s, 0);
        submit(q);
        let t = std::time::Instant::now();
        while !complete(s, 0) && t.elapsed().as_secs() < 60 {
            std::thread::yield_now();
        }
        stop.store(true, Ordering::Relaxed);
        toggler.join().unwrap();
        assert!(complete(s, 0), "the queue did not get through its requests");
        // refused at enqueue (array unreadable then) or failed at the reread: never a page
        assert_eq!(hresult(s, 0), E_ACCESS_VIOLATION);

        VirtualFree(table as *mut c_void, 0, MEM_RELEASE);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

/// A title's table slot still names its previous request's page at enqueue and gets this
/// request's page before Submit: the data goes to the page named at execution, and the old
/// page (in use for something else by then) is left alone. A list on the enqueuing thread's
/// stack keeps its snapshot: a page written there since, though allocated, is not taken.
#[test]
fn a_destination_page_rewritten_after_enqueue() {
    use crate::hle::kernelx::{AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
    if crate::gpu::uma::get().is_none() {
        return;
    }
    unsafe {
        let mut count = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);

        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&16u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            2 * PHYS_PAGE_SIZE,
            windows_sys::Win32::System::Memory::MEM_RESERVE,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        );
        assert!(!reserved.is_null());
        assert_eq!(MapTitlePhysicalPages(reserved, 2, 0, 4, pages.as_mut_ptr()), reserved);
        let old_page = std::slice::from_raw_parts_mut(reserved as *mut u8, 0x100);
        old_page.fill(0xAB);

        let data: Vec<u8> = (0..0x100u32).map(|i| (i * 7 + 1) as u8).collect();
        let mut slot = Box::new([pages[0]]);
        enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, slot.as_ptr() as u64, 0, data.len() as u32, data.as_ptr() as u64, 0, data.len() as u32, 0, 0).as_ptr());
        std::ptr::write_volatile(&mut slot[0], pages[1]);
        status(q, s, 0);
        submit(q);
        let t = std::time::Instant::now();
        while !complete(s, 0) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(hresult(s, 0), S_OK);
        let new_page = std::slice::from_raw_parts((reserved as *const u8).add(PHYS_PAGE_SIZE), data.len());
        assert_eq!(new_page, &data[..], "the data goes to the page the slot names at execution");
        assert!(old_page.iter().all(|&b| b == 0xAB), "the slot's previous page is left alone");

        // the same on the enqueuing thread's stack: rewritten after enqueue with another live
        // page, the list keeps its snapshot
        let other = std::slice::from_raw_parts_mut((reserved as *mut u8).add(PHYS_PAGE_SIZE), data.len());
        other.fill(0xCD);
        let data2: Vec<u8> = (0..0x100u32).map(|i| (i * 3 + 5) as u8).collect();
        let mut on_stack = [pages[0]];
        enqueue(q, request_ex(SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT, on_stack.as_ptr() as u64, 0, data2.len() as u32, data2.as_ptr() as u64, 0, data2.len() as u32, 0, 0).as_ptr());
        std::ptr::write_volatile(&mut on_stack[0], pages[1]);
        status(q, s, 1);
        submit(q);
        let t = std::time::Instant::now();
        while !complete(s, 1) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!(hresult(s, 1), S_OK);
        assert_eq!(&old_page[..], &data2[..], "a list on the stack: the page of its snapshot");
        assert!(other.iter().all(|&b| b == 0xCD), "the page written on the stack since is left alone");

        MapTitlePhysicalPages(reserved, 2, 0, 4, std::ptr::null_mut());
        windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

#[test]
fn physical_page_destinations_and_sources() {
    use crate::hle::kernelx::{AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
    if crate::gpu::uma::get().is_none() {
        return;
    }
    unsafe {
        let mut count = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);

        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&16u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 4, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);

        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));

        // 1. Zlib inflate into scattered physical pages [pages[2], pages[0]] crossing a 64 KiB boundary.
        let plain: Vec<u8> = (0..0x1000u32).map(|i| ((i * 37) ^ (i >> 3)) as u8).collect();
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
        let page_off = (PHYS_PAGE_SIZE - 0x800) as u16;
        let mut scattered = [pages[2], pages[0]];
        enqueue(
            q,
            request_ex(
                SOURCE_MEMORY_BIT | ZLIB_BIT | DEST_PHYS_PAGES_BIT,
                scattered.as_ptr() as u64,
                page_off,
                plain.len() as u32,
                packed.as_ptr() as u64,
                0,
                packed.len() as u32,
                0,
                0,
            )
            .as_ptr(),
        );
        // Clobber the stack array before Submit() to verify the page list was snapshotted at enqueue.
        std::ptr::write_volatile(&mut scattered, [0, 0]);
        status(q, s, 0);

        // 2. Read back from those scattered physical pages via SourceIsPhysicalPages into plain memory.
        let mut readback = vec![0u8; plain.len()];
        let src_scattered = [pages[2], pages[0]];
        enqueue(
            q,
            request_ex(
                SOURCE_MEMORY_BIT | SOURCE_PHYS_PAGES_BIT,
                readback.as_mut_ptr() as u64,
                0,
                readback.len() as u32,
                src_scattered.as_ptr() as u64,
                page_off as u64,
                readback.len() as u32,
                0,
                0,
            )
            .as_ptr(),
        );
        status(q, s, 1);

        // 3. Map pages[1] into a reserved virtual address (like a streamed texture) and write via physical page!
        let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            PHYS_PAGE_SIZE,
            windows_sys::Win32::System::Memory::MEM_RESERVE,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        );
        assert!(!reserved.is_null());
        assert_eq!(MapTitlePhysicalPages(reserved, 1, 0, 4, &mut pages[1]), reserved);
        let streamed = b"DIRECTSTORAGE_TO_MAPPED_PAGE";
        let mapped_list = [pages[1]];
        enqueue(
            q,
            request_ex(
                SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT,
                mapped_list.as_ptr() as u64,
                0x40,
                streamed.len() as u32,
                streamed.as_ptr() as u64,
                0,
                streamed.len() as u32,
                0,
                0,
            )
            .as_ptr(),
        );
        status(q, s, 2);

        // 4. Invalid physical page number -> E_ACCESS_VIOLATION.
        let bogus = [usize::MAX];
        enqueue(
            q,
            request_ex(
                SOURCE_MEMORY_BIT | DEST_PHYS_PAGES_BIT,
                bogus.as_ptr() as u64,
                0,
                streamed.len() as u32,
                streamed.as_ptr() as u64,
                0,
                streamed.len() as u32,
                0,
                0,
            )
            .as_ptr(),
        );
        status(q, s, 3);

        submit(q);
        let t = std::time::Instant::now();
        while !complete(s, 3) && t.elapsed().as_secs() < 5 {
            std::thread::yield_now();
        }
        assert_eq!((hresult(s, 0), hresult(s, 1), hresult(s, 2), hresult(s, 3)), (S_OK, S_OK, S_OK, E_ACCESS_VIOLATION));
        assert_eq!(readback, plain);
        let mapped_slice = std::slice::from_raw_parts((reserved as *const u8).add(0x40), streamed.len());
        assert_eq!(mapped_slice, streamed, "DirectStorage physical-page write lands in mapped reservation");

        // Unmap and free cleanly.
        MapTitlePhysicalPages(reserved, 1, 0, 4, std::ptr::null_mut());
        windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}
// Small reference decoders for the fill blocks (from the BCn block layouts; only what the
// solid blocks use is decoded).

fn bits(v: u128, at: u32, n: u32) -> u32 {
    ((v >> at) & ((1u128 << n) - 1)) as u32
}

/// BC1 colour block → 16 RGBA texels (`opaque`: the BC2/BC3 colour half, always 4 colours).
fn bc1_texels(b: &[u8], opaque: bool) -> [[u8; 4]; 16] {
    let c0 = u16::from_le_bytes([b[0], b[1]]);
    let c1 = u16::from_le_bytes([b[2], b[3]]);
    let rgb = |c: u16| {
        let (r, g, bl) = ((c >> 11) as u32, ((c >> 5) & 63) as u32, (c & 31) as u32);
        [(r * 255 + 15) / 31, (g * 255 + 31) / 63, (bl * 255 + 15) / 31]
    };
    let (e0, e1) = (rgb(c0), rgb(c1));
    let four = opaque || c0 > c1;
    let mut pal = [[0u8, 0, 0, 255]; 4];
    for c in 0..3 {
        pal[0][c] = e0[c] as u8;
        pal[1][c] = e1[c] as u8;
        if four {
            pal[2][c] = ((2 * e0[c] + e1[c]) / 3) as u8;
            pal[3][c] = ((e0[c] + 2 * e1[c]) / 3) as u8;
        } else {
            pal[2][c] = ((e0[c] + e1[c]) / 2) as u8;
        }
    }
    if !four {
        pal[3] = [0, 0, 0, 0];
    }
    let idx = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    std::array::from_fn(|i| pal[((idx >> (2 * i)) & 3) as usize])
}

/// BC4 block (also the BC3 alpha half) → 16 values.
fn bc4_values(b: &[u8]) -> [u8; 16] {
    let v = u64::from_le_bytes(b[..8].try_into().unwrap());
    let (a0, a1) = (b[0] as u32, b[1] as u32);
    std::array::from_fn(|i| {
        let k = ((v >> (16 + 3 * i)) & 7) as u32;
        match k {
            0 => a0 as u8,
            1 => a1 as u8,
            _ if a0 > a1 => (((8 - k) * a0 + (k - 1) * a1) / 7) as u8,
            6 => 0,
            7 => 255,
            _ => (((6 - k) * a0 + (k - 1) * a1) / 5) as u8,
        }
    })
}

/// 4-bit index weights of BC6H and BC7.
const WEIGHTS4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

/// Index `i` of a one-region block whose 4-bit indices start at bit 65 (index 0 has 3 bits).
fn index4(v: u128, i: usize) -> usize {
    (if i == 0 { bits(v, 65, 3) } else { bits(v, 68 + 4 * (i as u32 - 1), 4) }) as usize
}

/// BC7 mode 6 block → 16 RGBA texels.
fn bc7_mode6_texels(b: &[u8]) -> [[u8; 4]; 16] {
    let v = u128::from_le_bytes(b.try_into().unwrap());
    assert_eq!(v.trailing_zeros(), 6, "BC7 mode 6");
    let p = [bits(v, 63, 1), bits(v, 64, 1)];
    let ep = |c: usize, e: usize| bits(v, 7 + 14 * c as u32 + 7 * e as u32, 7) << 1 | p[e];
    std::array::from_fn(|i| {
        let w = WEIGHTS4[index4(v, i)];
        std::array::from_fn(|c| ((ep(c, 0) * (64 - w) + ep(c, 1) * w + 32) >> 6) as u8)
    })
}

/// BC6H (UF16) mode 11 block → 16 RGB half-float bit patterns.
fn bc6h_mode11_texels(b: &[u8]) -> [[u16; 3]; 16] {
    let v = u128::from_le_bytes(b.try_into().unwrap());
    assert_eq!(bits(v, 0, 5), 3, "BC6H mode 11");
    let unq = |e: u32| match e {
        0 => 0,
        1023 => 0xFFFF,
        _ => ((e << 16) + 0x8000) >> 10,
    };
    std::array::from_fn(|i| {
        let w = WEIGHTS4[index4(v, i)];
        std::array::from_fn(|c| {
            let (a, z) = (unq(bits(v, 5 + 10 * c as u32, 10)), unq(bits(v, 35 + 10 * c as u32, 10)));
            let l = (a * (64 - w) + z * w + 32) >> 6;
            ((l * 31) >> 6) as u16
        })
    })
}

#[test]
fn bcpack_fill_blocks_are_solid_in_their_bcn_format() {
    const MAGENTA: [u8; 4] = [255, 0, 255, 255];
    let b = |m| bcpack_fill_block(m).unwrap();
    assert_eq!(b(1).len(), 8);
    assert!(bc1_texels(&b(1), false).iter().all(|t| *t == MAGENTA), "BC1");
    assert_eq!((b(2).len(), &b(2)[..8]), (16, &[0xFF; 8][..]), "BC2 explicit alpha 15");
    assert!(bc1_texels(&b(2)[8..], true).iter().all(|t| *t == MAGENTA), "BC2 colour");
    assert!(bc4_values(&b(3)[..8]).iter().all(|&a| a == 255), "BC3 alpha");
    assert!(bc1_texels(&b(3)[8..], true).iter().all(|t| *t == MAGENTA), "BC3 colour");
    assert_eq!(b(4).len(), 8);
    assert!(bc4_values(&b(4)).iter().all(|&r| r == 255), "BC4");
    assert!(bc4_values(&b(5)[..8]).iter().all(|&r| r == 255) && bc4_values(&b(5)[8..]).iter().all(|&g| g == 0), "BC5");
    assert!(bc6h_mode11_texels(&b(6)).iter().all(|t| *t == [0x3C00, 0, 0x3C00]), "BC6H: 1.0, 0, 1.0");
    assert!(bc7_mode6_texels(&b(7)).iter().all(|t| *t == [255, 1, 255, 255]), "BC7");
    assert_eq!((bcpack_fill_block(0), bcpack_fill_block(8)), (None, None), "not a BCn mode");
}

#[test]
fn bcpack_refusals_are_counted_per_mode_and_still_fail() {
    let counts = BcpackRefusals::new();
    let bc2 = Request::parse(&request(SOURCE_MEMORY_BIT | 2 << BCPACK_SHIFT, 0x1000, 0x10000, 0x2000, 0, 0x4000));
    let bc2_zlib = Request::parse(&request(SOURCE_MEMORY_BIT | ZLIB_BIT | 2 << BCPACK_SHIFT, 0x1000, 0x10000, 0x2000, 0, 0x4000));
    let m8 = Request::parse(&request(SOURCE_MEMORY_BIT | 8 << BCPACK_SHIFT, 0x1000, 0x8000, 0x2000, 0, 0x1000));
    for (i, r) in [&bc2, &bc2_zlib, &m8, &bc2].into_iter().enumerate() {
        assert_eq!(r.check(true), Err(E_DECOMPRESSION), "the request fails as before");
        assert_eq!(counts.note(r), i as u64 + 1);
    }
    let s = counts.stats();
    assert_eq!(s.keys().collect::<Vec<_>>(), ["BC2", "mode 8"]);
    assert_eq!((s["BC2"].requests, s["BC2"].with_zlib, s["BC2"].destination_bytes), (3, 1, 0x30000));
    assert_eq!((s["mode 8"].requests, s["mode 8"].with_zlib, s["mode 8"].destination_bytes), (1, 0, 0x8000));
    assert_eq!(counts.summary(), "BC2 3 (196608 bytes), mode 8 1 (32768 bytes)");
    // every mode with a decoded block format; BC2 and the modes above 7 stay refused
    for m in 1..=15u64 {
        let r = Request::parse(&request(SOURCE_MEMORY_BIT | m << BCPACK_SHIFT, 0x1000, 64, 0x2000, 0, 20));
        assert_eq!(r.check(true), if matches!(m, 1 | 3 | 4 | 5 | 6 | 7) { Ok(()) } else { Err(E_DECOMPRESSION) }, "mode {m}");
    }
}

/// BC1 requests through a queue: BCPack alone and after zlib. Retail streams come from
/// `UCL_SAMPLE_BCPACK` (a folder of `*.bc1` with their blocks in `*.vic1`); without it
/// only the requests that cannot unpack run.
#[test]
fn bcpack_bc1_requests_through_the_queue() {
    let bc1 = SOURCE_MEMORY_BIT | 1 << BCPACK_SHIFT;
    // Not a stream: the failure and control cases do not need one.
    let junk: Vec<u8> = (0..194u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
    // (options, source, destination size, intermediate size) -> status, destination
    let mut cases: Vec<(u64, Vec<u8>, usize, usize, HRESULT, Option<Vec<u8>>)> = Vec::new();
    let mut unpacked = 0u64;
    if let Some(dir) = std::env::var_os("UCL_SAMPLE_BCPACK").map(std::path::PathBuf::from) {
        let mut streams: Vec<_> = std::fs::read_dir(&dir)
            .map(|d| d.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.extension().is_some_and(|x| x == "bc1")).collect())
            .unwrap_or_default();
        streams.sort();
        for stream in streams.into_iter().take(2) {
            let src = std::fs::read(&stream).unwrap();
            let blocks = std::fs::read(stream.with_extension("vic1")).unwrap();
            let zipped = miniz_oxide::deflate::compress_to_vec_zlib(&src, 6);
            let n = blocks.len();
            cases.push((bc1, src.clone(), n, 0, S_OK, Some(blocks.clone())));
            cases.push((bc1 | ZLIB_BIT, zipped, n, 0, S_OK, Some(blocks)));
            unpacked += 2;
        }
    }
    // Bytes that are not a stream: the queue's answer is the decoder's.
    let mut attempts = 0u64;
    let mut failures = 0;
    for src in [junk[..junk.len() / 2].to_vec(), junk.clone()] {
        attempts += 1;
        let dst: usize = if src.len() == junk.len() { 136 } else { 128 };
        let blocks = crate::hle::bcpack::decode(1, &src, dst);
        failures += u64::from(blocks.is_err());
        let status = if blocks.is_ok() { S_OK } else { E_DECOMPRESSION };
        cases.push((bc1, src, dst, 0, status, blocks.ok()));
    }
    // one byte cannot hold a block, whatever the stream says
    let one = vec![0xFFu8];
    assert!(crate::hle::bcpack::decode(1, &one, 8).is_err(), "a one-byte stream is not a block");
    cases.push((bc1, one, 8, 0, E_DECOMPRESSION, None));
    attempts += 1;
    failures += 1;
    // control: the same bytes without the BCPack stage are copied, not decoded
    cases.push((SOURCE_MEMORY_BIT, junk[..128].to_vec(), 128, 0, S_OK, Some(junk[..128].to_vec())));
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&32u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 8, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
        let before = stats().bcpack_unpacked.get("BC1").cloned().unwrap_or_default();

        let mut dsts: Vec<Vec<u8>> = cases.iter().map(|c| vec![0xCDu8; c.2 + 64]).collect();
        for (i, (c, dst)) in cases.iter().zip(dsts.iter_mut()).enumerate() {
            enqueue(q, request_ex(c.0, dst.as_mut_ptr() as u64, 0, c.2 as u32, c.1.as_ptr() as u64, 0, c.1.len() as u32, c.3 as u32, 0).as_ptr());
            status(q, s, i as u32);
        }
        submit(q);
        let t = std::time::Instant::now();
        while !complete(s, cases.len() as u32 - 1) && t.elapsed().as_secs() < 10 {
            std::thread::yield_now();
        }
        for (i, (c, dst)) in cases.iter().zip(&dsts).enumerate() {
            assert_eq!(hresult(s, i as u32), c.4, "request {i}");
            match &c.5 {
                Some(want) => assert!(&dst[..c.2] == want, "request {i}: the destination has the blocks"),
                None => assert!(dst[..c.2].iter().all(|&b| b == 0xCD), "request {i}: a failed request writes nothing"),
            }
            assert!(dst[c.2..].iter().all(|&b| b == 0xCD), "request {i}: nothing past the destination size");
        }
        let after = stats().bcpack_unpacked["BC1"].clone();
        assert_eq!(after.requests - before.requests, unpacked + attempts - failures);
        assert_eq!(after.failed - before.failed, failures);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

#[test]
fn a_refused_bcpack_request_is_filled_only_under_the_switch() {
    if bcpack_fill_from_env() {
        return; // the switch starts on, so there is nothing to turn on
    }
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_queue: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes());
        desc[8..10].copy_from_slice(&8u16.to_le_bytes());
        desc[10] = 2;
        let mut q = std::ptr::null_mut();
        assert_eq!(create_queue(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
        let mut s = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
        let qv = *(q as *const *const usize);
        let enqueue: unsafe extern "system" fn(*mut c_void, *const u8) = std::mem::transmute(*qv.add(3));
        let status: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(*qv.add(4));
        let submit: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(*qv.add(6));
        let sv = *(s as *const *const usize);
        let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
        let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
        let packed = [0x5Au8; 64];
        let run = |dst: &mut [u8], n: u32, index: u32| {
            let r = request(SOURCE_MEMORY_BIT | 2 << BCPACK_SHIFT, dst.as_mut_ptr() as u64, n, packed.as_ptr() as u64, 0, packed.len() as u32);
            enqueue(q, r.as_ptr());
            status(q, s, index);
            submit(q);
            let t = std::time::Instant::now();
            while !complete(s, index) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            hresult(s, index)
        };
        // a BC2 destination of 0x1008 bytes, then guard bytes
        let n = 0x1008usize;
        let mut dst = vec![0xCDu8; n + 64];
        assert!(!queue(q).bcpack_fill.load(Ordering::Relaxed), "off unless UCL_DSTORAGE_BCPACK_FILL is set");
        assert_eq!(run(&mut dst, n as u32, 0), E_DECOMPRESSION);
        assert!(dst.iter().all(|&b| b == 0xCD), "without the switch the destination is left as it was");

        queue(q).bcpack_fill.store(true, Ordering::Relaxed);
        let before = BCPACK.filled_bytes[2].load(Ordering::Relaxed);
        assert_eq!(run(&mut dst, n as u32, 1), E_DECOMPRESSION, "the fill does not change the status");
        let block = bcpack_fill_block(2).unwrap();
        assert!(dst[..n].chunks(16).all(|c| c == &block[..c.len()]), "solid BC2 blocks up to the destination size");
        assert!(dst[n..].iter().all(|&b| b == 0xCD), "nothing past the destination size");
        assert!(BCPACK.filled_bytes[2].load(Ordering::Relaxed) >= before + n as u64);
        queue_close(q);
        queue_release(q);
        status_release(s);
    }
}

#[test]
fn shared_queue_pool_preserves_per_queue_fifo_order_and_close_drain() {
    let pool = SharedQueuePool::new(2).expect("shared pool");
    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_q: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));
        let mut desc = [0u8; 0x18];
        desc[0..4].copy_from_slice(&1u32.to_le_bytes()); // memory source
        desc[8..10].copy_from_slice(&64u16.to_le_bytes()); // capacity
        desc[10] = 2; // realtime priority
        let mut queues = Vec::new();
        let mut statuses = Vec::new();
        let mut bufs = Vec::new();
        let src1 = [0x11u8; 64];
        let src2 = [0x22u8; 64];
        for _ in 0..8 {
            let mut q = std::ptr::null_mut();
            assert_eq!(create_q(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK);
            let mut s = std::ptr::null_mut();
            assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut s), S_OK);
            queues.push(q);
            statuses.push(s);
            bufs.push(vec![0u8; 64]);
        }
        for i in 0..queues.len() {
            let qi = queue(queues[i]);
            let si = Arc::clone(inner::<StatusInner>(statuses[i]));
            let r1 = Request::parse(&request(SOURCE_MEMORY_BIT, bufs[i].as_mut_ptr() as u64, 64, src1.as_ptr() as u64, 0, 64));
            let r2 = Request::parse(&request(SOURCE_MEMORY_BIT, bufs[i].as_mut_ptr() as u64, 64, src2.as_ptr() as u64, 0, 64));
            si.slots[0].store(E_PENDING, Ordering::Release);
            si.slots[1].store(E_PENDING, Ordering::Release);
            // Two back-to-back batches to the same target buffer: batch 2 must run strictly after batch 1.
            qi.submit_via_pool(vec![
                Entry::Request { seq: 1, req: r1, file: None, dest_pages: None, dest_on_stack: false, src_pages: None },
                Entry::Status(Arc::clone(&si), 0),
            ], &pool);
            qi.submit_via_pool(vec![
                Entry::Request { seq: 2, req: r2, file: None, dest_pages: None, dest_on_stack: false, src_pages: None },
                Entry::Status(si, 1),
            ], &pool);
        }
        for i in 0..queues.len() {
            let sv = *(statuses[i] as *const *const usize);
            let complete: unsafe extern "system" fn(*mut c_void, u32) -> bool = std::mem::transmute(*sv.add(3));
            let hresult: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = std::mem::transmute(*sv.add(4));
            let t = std::time::Instant::now();
            while (!complete(statuses[i], 0) || !complete(statuses[i], 1)) && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            assert!(complete(statuses[i], 0) && complete(statuses[i], 1), "queue {i} did not finish");
            assert_eq!(hresult(statuses[i], 0), S_OK);
            assert_eq!(hresult(statuses[i], 1), S_OK);
            assert!(bufs[i].iter().all(|&b| b == 0x22), "queue {i} lost FIFO ordering between batches");
            queue_close(queues[i]);
            queue_release(queues[i]);
            status_release(statuses[i]);
        }
    }
}

#[test]
fn parse_handle_pool_env_and_seek_penalty_descriptor() {
    assert_eq!(parse_handle_pool_env(None), HandlePoolMode::Auto);
    assert_eq!(parse_handle_pool_env(Some("")), HandlePoolMode::Auto);
    assert_eq!(parse_handle_pool_env(Some("auto")), HandlePoolMode::Auto);
    assert_eq!(parse_handle_pool_env(Some("0")), HandlePoolMode::Off);
    assert_eq!(parse_handle_pool_env(Some(" 0 ")), HandlePoolMode::Off);
    assert_eq!(parse_handle_pool_env(Some("false")), HandlePoolMode::Off);
    assert_eq!(parse_handle_pool_env(Some("OFF")), HandlePoolMode::Off);
    assert_eq!(parse_handle_pool_env(Some("1")), HandlePoolMode::Force);
    assert_eq!(parse_handle_pool_env(Some(" 1 ")), HandlePoolMode::Force);
    assert_eq!(parse_handle_pool_env(Some("true")), HandlePoolMode::Force);
    assert_eq!(parse_handle_pool_env(Some("ON")), HandlePoolMode::Force);

    let min = std::mem::size_of::<DeviceSeekPenaltyDescriptor>() as u32;
    assert_eq!(
        parse_seek_penalty_descriptor(&DeviceSeekPenaltyDescriptor { version: min, size: min, incurs_seek_penalty: 0 }, min - 1),
        None
    );
    assert_eq!(
        parse_seek_penalty_descriptor(&DeviceSeekPenaltyDescriptor { version: min, size: min - 1, incurs_seek_penalty: 0 }, min),
        None
    );
    assert_eq!(
        parse_seek_penalty_descriptor(&DeviceSeekPenaltyDescriptor { version: min, size: min, incurs_seek_penalty: 0 }, min),
        Some(false)
    );
    assert_eq!(
        parse_seek_penalty_descriptor(&DeviceSeekPenaltyDescriptor { version: min, size: min, incurs_seek_penalty: 1 }, min),
        Some(true)
    );
    assert_eq!(
        parse_seek_penalty_descriptor(&DeviceSeekPenaltyDescriptor { version: min, size: min + 4, incurs_seek_penalty: 42 }, min),
        Some(true)
    );

    let utf16 = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
    assert_eq!(
        extract_volume_guid_prefix(&utf16(r"\\?\Volume{72e09fd8-cc79-472a-a58b-64216c05b6a2}\dir\archive.bin")),
        Some(utf16(r"\\?\Volume{72e09fd8-cc79-472a-a58b-64216c05b6a2}"))
    );
    assert_eq!(extract_volume_guid_prefix(&utf16(r"\\?\C:\dir\archive.bin")), None);
    assert_eq!(extract_volume_guid_prefix(&utf16(r"\\?\UNC\server\share\archive.bin")), None);
    assert_eq!(extract_volume_guid_prefix(&utf16(r"\\?\Volume{}\archive.bin")), None);
    assert_eq!(extract_volume_guid_prefix(&utf16(r"\\?\Volume{unterminated")), None);
}

struct TempPoolFile(std::path::PathBuf);

impl TempPoolFile {
    fn create(tag: &str, bytes: &[u8]) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("ucl-ds-pool-{tag}-{}-{id}.bin", std::process::id()));
        std::fs::write(&path, bytes).expect("write temp archive");
        Self(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempPoolFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn handle_pool_borrow_return_cap_close_and_reopen_fallback() {
    use std::os::windows::fs::OpenOptionsExt;

    let payload = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!!";
    let tmp = TempPoolFile::create("cap", payload);

    // 1. Enabled pool with cap=2: reopens distinct handles, caps idle count, reuses idle handles,
    // and close() drains idle handles while preventing concurrent late returns.
    {
        let primary = Arc::new(std::fs::File::open(tmp.path()).expect("open primary"));
        let primary_raw = primary.as_raw_handle() as usize;
        let pool = HandlePool::new(true, 2);

        let h1 = pool.acquire(Arc::clone(&primary));
        let h2 = pool.acquire(Arc::clone(&primary));
        let h3 = pool.acquire(Arc::clone(&primary));
        let r1 = h1.as_raw_handle() as usize;
        let r2 = h2.as_raw_handle() as usize;
        let r3 = h3.as_raw_handle() as usize;
        assert_ne!(r1, primary_raw);
        assert_ne!(r2, primary_raw);
        assert_ne!(r3, primary_raw);
        assert_ne!(r1, r2);
        assert_ne!(r2, r3);
        assert_ne!(r1, r3);

        let mut buf = [0u8; 16];
        assert_eq!(read_exact_at(&h1, 10, &mut buf), Ok(()));
        assert_eq!(&buf, &payload[10..26]);

        drop(h1);
        drop(h2);
        drop(h3);
        assert_eq!(pool.idle.lock().unwrap().len(), 2, "idle pool must respect cap=2");

        // Next acquire reuses one of the pooled handles without calling ReOpenFile again.
        let reused = pool.acquire(Arc::clone(&primary));
        let reused_raw = reused.as_raw_handle() as usize;
        assert!(reused_raw == r1 || reused_raw == r2);
        assert_eq!(pool.idle.lock().unwrap().len(), 1);

        // close() immediately drains idle handles and prevents the in-flight handle from re-entering.
        pool.close();
        assert_eq!(pool.idle.lock().unwrap().len(), 0);
        drop(reused);
        assert_eq!(pool.idle.lock().unwrap().len(), 0);
    }

    // 2. Disabled pool or cap=0 always uses the primary handle directly.
    {
        let primary = Arc::new(std::fs::File::open(tmp.path()).expect("open primary"));
        let primary_raw = primary.as_raw_handle() as usize;
        for pool in [HandlePool::new(false, 4), HandlePool::new(true, 0)] {
            let h = pool.acquire(Arc::clone(&primary));
            assert_eq!(h.as_raw_handle() as usize, primary_raw);
            drop(h);
            assert!(pool.idle.lock().unwrap().is_empty());
        }
    }

    // 3. ReOpenFile failure (exclusive share_mode=0) latches reopen_failed and falls back to primary.
    {
        let primary = Arc::new(
            std::fs::OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(tmp.path())
                .expect("open exclusive"),
        );
        let primary_raw = primary.as_raw_handle() as usize;
        let pool = HandlePool::new(true, 4);
        assert!(!pool.reopen_failed.load(Ordering::Acquire));

        let h1 = pool.acquire(Arc::clone(&primary));
        assert!(pool.reopen_failed.load(Ordering::Acquire), "failed ReOpenFile must latch reopen_failed");
        assert_eq!(h1.as_raw_handle() as usize, primary_raw);
        let mut buf = [0u8; 10];
        assert_eq!(read_exact_at(&h1, 0, &mut buf), Ok(()));
        assert_eq!(&buf, &payload[..10]);
        drop(h1);

        let h2 = pool.acquire(Arc::clone(&primary));
        assert_eq!(h2.as_raw_handle() as usize, primary_raw);
        drop(h2);
        assert!(pool.idle.lock().unwrap().is_empty());
    }

    // On Windows, remove_file succeeds only once zero OS handles remain open on the file.
    assert!(std::fs::remove_file(tmp.path()).is_ok(), "all primary and pooled handles must be closed");
}

#[test]
fn handle_pool_concurrent_multithread_seek_read() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 64;
    const CHUNK: usize = 256;
    const FILE_SIZE: usize = 128 * 1024;

    let pattern: Vec<u8> = (0..FILE_SIZE)
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 7) ^ 0xA5) & 0xFF) as u8)
        .collect();
    let tmp = TempPoolFile::create("mt", &pattern);
    let pattern = Arc::new(pattern);

    {
        let primary = Arc::new(std::fs::File::open(tmp.path()).expect("open mt archive"));
        let primary_raw = primary.as_raw_handle() as usize;
        let pool = Arc::new(HandlePool::new(true, THREADS));
        let start = Arc::new(std::sync::Barrier::new(THREADS));
        let hold = Arc::new(std::sync::Barrier::new(THREADS));
        let seen_handles = Arc::new(Mutex::new(std::collections::HashSet::<usize>::new()));

        let mut workers = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let primary = Arc::clone(&primary);
            let pool = Arc::clone(&pool);
            let pattern = Arc::clone(&pattern);
            let start = Arc::clone(&start);
            let hold = Arc::clone(&hold);
            let seen = Arc::clone(&seen_handles);
            workers.push(std::thread::spawn(move || {
                start.wait();
                let mut buf = [0u8; CHUNK];
                for round in 0..ROUNDS {
                    let slot = (tid * 37 + round * 19) % (FILE_SIZE / CHUNK);
                    let off = slot * CHUNK;
                    let reader = pool.acquire(Arc::clone(&primary));
                    let raw = reader.as_raw_handle() as usize;
                    assert_ne!(raw, primary_raw, "pooled read must use a reopened handle");
                    seen.lock().unwrap().insert(raw);
                    assert_eq!(read_exact_at(&reader, off as u64, &mut buf), Ok(()));
                    assert_eq!(&buf[..], &pattern[off..off + CHUNK], "data mismatch tid={tid} round={round} off={off}");
                    if round == 0 {
                        // Hold all THREADS reopened handles simultaneously on round 0 to prove distinct OS handles.
                        hold.wait();
                    }
                }
            }));
        }
        for w in workers {
            w.join().expect("worker panicked");
        }
        assert_eq!(
            seen_handles.lock().unwrap().len(),
            THREADS,
            "all concurrent workers must hold distinct reopened handles simultaneously"
        );
        assert!(pool.idle.lock().unwrap().len() <= THREADS);
        pool.close();
        assert_eq!(pool.idle.lock().unwrap().len(), 0);
    }

    assert!(std::fs::remove_file(tmp.path()).is_ok(), "all handles must be closed after concurrent pool drop");
}

#[test]
fn shared_queue_pool_preserves_all_four_priority_bands_including_realtime() {
    assert_eq!(priority_band(-1), 0);
    assert_eq!(priority_band(0), 1);
    assert_eq!(priority_band(1), 2);
    assert_eq!(priority_band(2), 3);

    unsafe {
        let mut f = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut f), S_OK);
        let vt = *(f as *const *const usize);
        let create_q: unsafe extern "system" fn(*mut c_void, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(3));
        let create_status: unsafe extern "system" fn(*mut c_void, u32, *const u8, *const GUID, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(5));

        let priorities: [i8; 5] = [-1, 0, 1, 1, 2];
        let mut raw_queues = Vec::with_capacity(priorities.len());
        let mut ready = SharedReadyState::new();

        for (idx, &prio) in priorities.iter().enumerate() {
            let mut desc = [0u8; 0x18];
            desc[0..4].copy_from_slice(&0u32.to_le_bytes()); // file source supports all priorities -1..=2
            desc[8..10].copy_from_slice(&8u16.to_le_bytes());
            desc[10] = prio as u8;
            // Tag desc[12..16] with idx to verify FIFO order within the same priority band.
            desc[12..16].copy_from_slice(&(idx as u32).to_le_bytes());
            let mut q = std::ptr::null_mut();
            assert_eq!(create_q(f, desc.as_ptr(), &IID_QUEUE, &mut q), S_OK, "create file queue prio={prio}");
            ready.push(Arc::clone(queue(q)));
            raw_queues.push(q);
        }

        // 1. Normal burst drain preserves strict REALTIME > HIGH(FIFO) > NORMAL > LOW ordering.
        let mut drained = Vec::new();
        while let Some(q) = ready.pop_next() {
            let tag = u32::from_le_bytes(q.desc[12..16].try_into().unwrap());
            drained.push((q.priority, tag));
        }
        assert_eq!(
            drained,
            vec![(2, 4), (1, 2), (1, 3), (0, 1), (-1, 0)],
            "REALTIME(2) must precede HIGH(1, FIFO) > NORMAL(0) > LOW(-1)"
        );

        // 2. Sustained REALTIME/HIGH load must not starve NORMAL or LOW: fair-share turns serve
        //    both lower bands within bounded dispatches, alternating NORMAL and LOW.
        let mut contended = SharedReadyState::new();
        contended.push(Arc::clone(queue(raw_queues[0]))); // LOW (-1)
        contended.push(Arc::clone(queue(raw_queues[1]))); // NORMAL (0)
        contended.push(Arc::clone(queue(raw_queues[2]))); // HIGH (1)
        contended.push(Arc::clone(queue(raw_queues[4]))); // REALTIME (2)

        let total_turns = 4 * (FAIR_SHARE_HIGH_STREAK as usize + 1);
        let mut served = Vec::with_capacity(total_turns);
        for _ in 0..total_turns {
            let q = contended.pop_next().expect("contended ready state must stay non-empty");
            served.push(q.priority);
            contended.push(q);
        }
        assert_eq!(
            served.iter().position(|&p| p == 0),
            Some(FAIR_SHARE_HIGH_STREAK as usize),
            "NORMAL must receive a fair-share turn right after FAIR_SHARE_HIGH_STREAK high dispatches"
        );
        assert_eq!(
            served.iter().position(|&p| p == -1),
            Some(2 * FAIR_SHARE_HIGH_STREAK as usize + 1),
            "LOW must receive the alternating fair-share turn without starvation"
        );
        assert_eq!(served.iter().filter(|&&p| p == 0).count(), 2, "NORMAL must keep making steady progress");
        assert_eq!(served.iter().filter(|&&p| p == -1).count(), 2, "LOW must keep making steady progress");

        // 3. End-to-end single-worker pool with multi-batch queues: a busy REALTIME queue yields
        //    after each batch so a waiting LOW queue runs promptly while preserving strict per-queue FIFO.
        let pool = SharedQueuePool::new(1).expect("single-worker shared pool");
        let rt_qi = Arc::clone(queue(raw_queues[4]));
        let low_qi = Arc::clone(queue(raw_queues[0]));

        let mut rt_status_raw = std::ptr::null_mut();
        assert_eq!(create_status(f, 10, std::ptr::null(), &IID_STATUS_ARRAY, &mut rt_status_raw), S_OK);
        let rt_status = Arc::clone(inner::<StatusInner>(rt_status_raw));
        for slot in &rt_status.slots {
            slot.store(E_PENDING, Ordering::Release);
        }

        let mut low_status_raw = std::ptr::null_mut();
        assert_eq!(create_status(f, 2, std::ptr::null(), &IID_STATUS_ARRAY, &mut low_status_raw), S_OK);
        let low_status = Arc::clone(inner::<StatusInner>(low_status_raw));
        for slot in &low_status.slots {
            slot.store(E_PENDING, Ordering::Release);
        }

        let rt_srcs: [[u8; 64]; 10] = std::array::from_fn(|i| [(i + 1) as u8; 64]);
        let mut rt_buf = vec![0u8; 64];
        let low_src_a = [0xA1u8; 64];
        let low_src_b = [0xB2u8; 64];
        let mut low_buf = vec![0u8; 64];

        // Park the sole worker on an initial REALTIME gate batch (with no LOW queued yet, so
        // `high_streak` starts at 0) while we populate both multi-batch queues deterministically.
        let rt_entered = Arc::new(std::sync::Barrier::new(2));
        let rt_release = Arc::new(std::sync::Barrier::new(2));
        rt_qi.submit_via_pool(
            vec![Entry::Gate(Arc::clone(&rt_entered)), Entry::Gate(Arc::clone(&rt_release))],
            &pool,
        );
        rt_entered.wait();

        for (i, src) in rt_srcs.iter().enumerate() {
            let req = Request::parse(&request(SOURCE_MEMORY_BIT, rt_buf.as_mut_ptr() as u64, 64, src.as_ptr() as u64, 0, 64));
            rt_qi.submit_via_pool(
                vec![
                    Entry::Request { seq: (i + 1) as u64, req, file: None, dest_pages: None, dest_on_stack: false, src_pages: None },
                    Entry::Status(Arc::clone(&rt_status), i as u32),
                ],
                &pool,
            );
        }

        let low_entered = Arc::new(std::sync::Barrier::new(2));
        let low_release = Arc::new(std::sync::Barrier::new(2));
        let low_req_a = Request::parse(&request(SOURCE_MEMORY_BIT, low_buf.as_mut_ptr() as u64, 64, low_src_a.as_ptr() as u64, 0, 64));
        let low_req_b = Request::parse(&request(SOURCE_MEMORY_BIT, low_buf.as_mut_ptr() as u64, 64, low_src_b.as_ptr() as u64, 0, 64));
        low_qi.submit_via_pool(
            vec![
                Entry::Request { seq: 1, req: low_req_a, file: None, dest_pages: None, dest_on_stack: false, src_pages: None },
                Entry::Status(Arc::clone(&low_status), 0),
                Entry::Gate(Arc::clone(&low_entered)),
                Entry::Gate(Arc::clone(&low_release)),
            ],
            &pool,
        );
        low_qi.submit_via_pool(
            vec![
                Entry::Request { seq: 2, req: low_req_b, file: None, dest_pages: None, dest_on_stack: false, src_pages: None },
                Entry::Status(Arc::clone(&low_status), 1),
            ],
            &pool,
        );

        // Release the setup gate: after exactly FAIR_SHARE_HIGH_STREAK (4) REALTIME batches,
        // the worker must serve LOW batch 0 before draining the remaining 6 REALTIME batches.
        rt_release.wait();
        low_entered.wait();

        assert_eq!(low_status.slots[0].load(Ordering::Acquire), S_OK, "LOW batch 0 must complete on fair-share turn");
        assert!(low_buf.iter().all(|&b| b == 0xA1), "LOW batch 0 payload must be written");
        for i in 0..(FAIR_SHARE_HIGH_STREAK as usize) {
            assert_eq!(rt_status.slots[i].load(Ordering::Acquire), S_OK, "RT batch {i} must finish before fair-share turn");
        }
        for i in (FAIR_SHARE_HIGH_STREAK as usize)..rt_srcs.len() {
            assert_eq!(
                rt_status.slots[i].load(Ordering::Acquire),
                E_PENDING,
                "RT tail batch {i} must not starve LOW batch 0"
            );
        }
        assert!(
            rt_buf.iter().all(|&b| b == FAIR_SHARE_HIGH_STREAK as u8),
            "first FAIR_SHARE_HIGH_STREAK RT batches must execute in strict FIFO order"
        );

        // Let the rest of both queues finish and verify full per-queue FIFO completion.
        low_release.wait();
        let deadline = std::time::Instant::now();
        while (rt_status.slots[9].load(Ordering::Acquire) == E_PENDING
            || low_status.slots[1].load(Ordering::Acquire) == E_PENDING)
            && deadline.elapsed().as_secs() < 5
        {
            std::thread::yield_now();
        }
        for (i, slot) in rt_status.slots.iter().enumerate() {
            assert_eq!(slot.load(Ordering::Acquire), S_OK, "RT batch {i} did not finish");
        }
        for (i, slot) in low_status.slots.iter().enumerate() {
            assert_eq!(slot.load(Ordering::Acquire), S_OK, "LOW batch {i} did not finish");
        }

        for q in raw_queues {
            queue_close(q);
            queue_release(q);
        }
        status_release(rt_status_raw);
        status_release(low_status_raw);

        assert!(rt_buf.iter().all(|&b| b == 10), "multi-batch REALTIME queue must preserve strict FIFO order");
        assert!(low_buf.iter().all(|&b| b == 0xB2), "multi-batch LOW queue must preserve strict FIFO order");
    }
}
