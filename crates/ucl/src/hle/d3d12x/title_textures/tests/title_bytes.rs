use super::*;

/// A lazy page that was never used reads as zeros through `copy_or_zeros` and stays lazy
/// (UCL reading it is not the title using it); once used, or committed while its mark
/// stayed, its bytes are read.
#[test]
fn copy_or_zeros_reads_lazy_pages_as_they_are() {
    use crate::hle::kernelx::lazy;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), lazy::PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        lazy::mark(r);
        let mut piece = [0xffu8; 256];
        copy_or_zeros(r + 0x100, &mut piece);
        assert!(piece.iter().all(|&b| b == 0));
        assert!(lazy::uncommitted(r), "still lazy");
        std::ptr::write_volatile((r + 8) as *mut u32, 7);
        let mut piece = [0u8; 4];
        copy_or_zeros(r + 8, &mut piece);
        assert_eq!(u32::from_ne_bytes(piece), 7);
        // a mark that outlived a commit (committed behind the lazy handler's back): the bytes
        // are read all the same
        lazy::mark(r);
        assert!(lazy::uncommitted(r));
        let mut piece = [0u8; 4];
        copy_or_zeros(r + 8, &mut piece);
        assert_eq!(u32::from_ne_bytes(piece), 7, "a stale mark does not turn bytes into zeros");
        lazy::ensure(r, 4);
        assert!(!lazy::uncommitted(r));
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

/// `read_committed` copies committed pages and leaves uncommitted gaps zeroed, including
/// unaligned start/end offsets.
#[test]
fn read_committed_copies_committed_pages_and_zeroes_gaps() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const PAGE: usize = 0x10000;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        assert_ne!(VirtualAlloc(base as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
        assert_ne!(VirtualAlloc((base + 2 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
        std::ptr::write_bytes(base as *mut u8, 0x3A, PAGE);
        std::ptr::write_bytes((base + 2 * PAGE) as *mut u8, 0x7C, PAGE);

        let start = base + 0x0B00;
        let len = 2 * PAGE + 0x0500;
        let got = read_committed(start, len);
        assert_eq!(got.len(), len);
        assert!(got[..PAGE - 0x0B00].iter().all(|&b| b == 0x3A));
        assert!(got[PAGE - 0x0B00..2 * PAGE - 0x0B00].iter().all(|&b| b == 0));
        assert!(got[2 * PAGE - 0x0B00..].iter().all(|&b| b == 0x7C));

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// `read_committed` must not fault with 0xC0000005 when another thread concurrently
/// decommits/recommits pages between `VirtualQuery` and the copy, and surrounding committed
/// pages must remain intact.
#[test]
fn read_committed_tolerates_concurrent_decommit() {
    use std::sync::atomic::AtomicBool;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const PAGE: usize = 0x10000;
    const PAGES: usize = 16;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        assert_ne!(VirtualAlloc(base as *const c_void, PAGES * PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
        // Keep first and last 64 KiB pages permanently committed with known sentinels; race the middle.
        std::ptr::write_bytes(base as *mut u8, 0x5A, PAGE);
        std::ptr::write_bytes((base + (PAGES - 1) * PAGE) as *mut u8, 0xA5, PAGE);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = Arc::clone(&stop);
        let mutator = std::thread::spawn(move || {
            let mut i = 0usize;
            while !stop_w.load(Ordering::Relaxed) {
                let slot = 1 + (i % (PAGES - 2));
                let p = (base + slot * PAGE) as *const c_void;
                let _ = VirtualFree(p as *mut c_void, PAGE, MEM_DECOMMIT);
                let q = VirtualAlloc(p, PAGE, MEM_COMMIT, PAGE_READWRITE);
                if !q.is_null() {
                    std::ptr::write_bytes(q as *mut u8, 0x3C, 4096);
                }
                i = i.wrapping_add(1);
            }
        });

        // Unaligned start/end across the racing region (mirrors the streaming pool layout).
        let off = 0x0B00;
        let len = (PAGES - 1) * PAGE + 0x0500;
        for _ in 0..400 {
            let out = read_committed(base + off, len);
            assert_eq!(out.len(), len);
            assert!(out[..PAGE - off].iter().all(|&b| b == 0x5A));
            assert!(out[len - (off + 0x0500)..].iter().all(|&b| b == 0xA5));
        }

        stop.store(true, Ordering::Relaxed);
        mutator.join().unwrap();
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn batch_fits_caps_items_bytes_and_device() {
    // Empty batch always accepts its first upload, even when larger than BATCH_BYTES.
    assert!(batch_fits(0, 0, 0, 1, BATCH_BYTES + 4096));
    // Once an oversized texture is in the batch, the next upload starts a new batch.
    assert!(!batch_fits(1, BATCH_BYTES + 4096, 1, 1, 4096));

    // Many tiny textures split at BATCH_ITEMS even when well below BATCH_BYTES.
    assert!(batch_fits(BATCH_ITEMS - 1, (BATCH_ITEMS - 1) * 4096, 1, 1, 4096));
    assert!(!batch_fits(BATCH_ITEMS, BATCH_ITEMS * 4096, 1, 1, 4096));

    // Byte cap accepts exact BATCH_BYTES, splits past it, and does not overflow.
    assert!(batch_fits(1, BATCH_BYTES - 4096, 1, 1, 4096));
    assert!(!batch_fits(1, BATCH_BYTES - 4096, 1, 1, 4097));
    assert!(!batch_fits(1, usize::MAX - 10, 1, 1, 100));

    // Different device always starts a new batch.
    assert!(!batch_fits(1, 4096, 1, 2, 4096));
}

#[test]
fn wine_caps_in_flight_texture_uploads_tighter_than_native_windows() {
    assert_eq!(in_flight_caps_for(false), (IN_FLIGHT_BYTES, IN_FLIGHT_MAX));
    let (soft, hard) = in_flight_caps_for(true);
    assert_eq!((soft, hard), (WINE_IN_FLIGHT_BYTES, WINE_IN_FLIGHT_MAX));
    assert!(soft < hard && hard < IN_FLIGHT_BYTES);
}

/// Hashing the title's bytes must not fault with 0xC0000005 when another thread decommits
/// and commits pages of them meanwhile (memory outside the coherent window is not read in
/// place).
#[test]
fn title_bytes_survive_concurrent_decommit() {
    use std::sync::atomic::AtomicBool;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const PAGE: usize = 0x10000;
    const PAGES: usize = 16;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        assert_ne!(VirtualAlloc(base as *const c_void, PAGES * PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = Arc::clone(&stop);
        // decommits made while the hashing ran (none: the test would prove nothing)
        let decommits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let decommits_w = Arc::clone(&decommits);
        // each 4 KiB of the title's bytes holds its own number: a read sees it, or zeros where
        // a page was decommitted (a recommitted page reads as zeros; a page decommitted while
        // it was copied, its number then zeros)
        let tag = |k: usize| 1 + (k % 255) as u8;
        for k in 0..PAGES * PAGE / 4096 {
            std::ptr::write_bytes((base + k * 4096) as *mut u8, tag(k), 4096);
        }
        let mutator = std::thread::spawn(move || {
            let mut i = 0usize;
            while !stop_w.load(Ordering::Relaxed) {
                let p = (base + (1 + i % (PAGES - 2)) * PAGE) as *mut c_void;
                let freed = VirtualFree(p, PAGE, MEM_DECOMMIT) != 0;
                decommits_w.fetch_add(1, Ordering::Relaxed);
                assert!(freed, "decommit");
                assert!(!VirtualAlloc(p, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null(), "recommit");
                i = i.wrapping_add(1);
            }
        });
        // (the mutator is running before the first hash)
        while decommits.load(Ordering::Relaxed) == 0 && !mutator.is_finished() {
            std::thread::yield_now();
        }
        let before = decommits.load(Ordering::Relaxed);
        for _ in 0..2000 {
            let ok = with_title_bytes(base, PAGES * PAGE, |b| {
                std::hint::black_box(texture_upload::content_hash(b));
                b.chunks(4096).enumerate().all(|(k, c)| {
                    let n = c.iter().position(|&x| x != tag(k)).unwrap_or(c.len());
                    c[n..].iter().all(|&x| x == 0)
                })
            });
            if !ok {
                stop.store(true, Ordering::Relaxed);
                let _ = mutator.join();
                panic!("a read returned bytes that were neither the title's nor zeros");
            }
        }
        let during = decommits.load(Ordering::Relaxed) - before;
        stop.store(true, Ordering::Relaxed);
        mutator.join().unwrap();
        assert!(during > 0, "no page was decommitted while the bytes were hashed");
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// A guard or no-access page in the title's bytes reads as zeros, and the guard stays (a
/// title's guard page is its own: reading must not use it up).
#[test]
fn title_bytes_leave_guard_pages_alone() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE};
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        std::ptr::write_bytes(base as *mut u8, 0x77, 3 << 12);
        let mut old = 0;
        assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
        assert_ne!(VirtualProtect((base + (2 << 12)) as *const c_void, 1 << 12, PAGE_NOACCESS, &mut old), 0);
        with_title_bytes(base, 3 << 12, |b| {
            assert!(b[..1 << 12].iter().all(|&x| x == 0x77));
            assert!(b[1 << 12..].iter().all(|&x| x == 0), "guard and no-access pages read as zeros");
        });
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery((base + (1 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
        assert_ne!(m.Protect & PAGE_GUARD, 0, "the guard page is still a guard page");
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn write_changed_pages_updates_writable_pages_and_leaves_guard_pages_alone() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE};
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        std::ptr::write_bytes(base as *mut u8, 0x22, 3 << 12);
        let mut old = 0;
        assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
        assert_ne!(VirtualProtect((base + (2 << 12)) as *const c_void, 1 << 12, PAGE_READONLY, &mut old), 0);

        // Only page 0 changed: succeeds without touching guard or read-only pages.
        let old_buf = vec![0x22u8; 3 << 12];
        let mut new_buf = old_buf.clone();
        new_buf[64] = 0x99;
        assert!(write_changed_pages(base, &old_buf, &new_buf));
        assert_eq!(*((base + 64) as *const u8), 0x99);

        // Change on the guard page fails and preserves PAGE_GUARD.
        let mut guard_buf = new_buf.clone();
        guard_buf[1 << 12] = 0xAA;
        assert!(!write_changed_pages(base, &new_buf, &guard_buf));
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery((base + (1 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
        assert_ne!(m.Protect & PAGE_GUARD, 0, "guard page must remain intact");

        // Change on the read-only page fails cleanly.
        let mut ro_buf = new_buf.clone();
        ro_buf[2 << 12] = 0xBB;
        assert!(!write_changed_pages(base, &new_buf, &ro_buf));
        assert_eq!(*((base + (2 << 12)) as *const u8), 0x22);

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn title_queue_upload_states_are_leased_and_serialized_per_queue() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (first_key, second_key) = (0x7ffe_7100usize, 0x7ffe_7200usize);
    ON_QUEUE.lock().unwrap().remove(&first_key);
    ON_QUEUE.lock().unwrap().remove(&second_key);

    let first = queue_upload_state(first_key);
    let second = queue_upload_state(second_key);
    let first_guard = first.lock().unwrap();
    assert!(ON_QUEUE.try_lock().is_ok(), "one queue must not hold the upload registry");
    assert!(second.try_lock().is_ok(), "one queue must not serialize another queue's uploads");

    let removed = ON_QUEUE.lock().unwrap().remove(&first_key).unwrap();
    assert!(Arc::ptr_eq(&first, &removed), "registry removal returns the leased generation");
    let replacement = queue_upload_state(first_key);
    assert!(!Arc::ptr_eq(&first, &replacement), "raw-address reuse gets a fresh queue-local state");

    drop(first_guard);
    drop(removed);
    ON_QUEUE.lock().unwrap().remove(&first_key);
    ON_QUEUE.lock().unwrap().remove(&second_key);
}

#[test]
fn changed_page_runs_coalesces_contiguous_and_skips_unchanged() {
    assert!(changed_page_runs(0x10000, &[], &[]).is_empty());
    let old = vec![0u8; 4 << 12];
    assert!(changed_page_runs(0x10000, &old, &old).is_empty());

    // Pages 0, 1, 3 changed -> two coalesced runs: [0..8192) and [12288..16384).
    let mut new = old.clone();
    new[10] = 1;
    new[(1 << 12) + 5] = 2;
    new[(3 << 12) + 99] = 3;
    assert_eq!(changed_page_runs(0x10000, &old, &new), vec![(0, 2 << 12), (3 << 12, 4 << 12)]);

    // Unaligned base (0x10200): first page slice is 0xE00 bytes, second is 0x1000, third is 0x200.
    let old_u = vec![0u8; 2 << 12];
    let mut new_u = old_u.clone();
    new_u[0] = 0xAA;
    new_u[0xE00] = 0xBB;
    assert_eq!(changed_page_runs(0x10200, &old_u, &new_u), vec![(0, 0x1E00)]);
    new_u[0] = 0;
    assert_eq!(changed_page_runs(0x10200, &old_u, &new_u), vec![(0xE00, 0x1E00)]);
}

#[test]
fn write_changed_pages_coalesces_writes_and_respects_vm_protections() {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, ResetWriteWatch, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
    };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    unsafe {
        let pages = 4usize;
        let len = pages << 12;
        let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        std::ptr::write_bytes(base as *mut u8, 0x11, len);
        assert_eq!(ResetWriteWatch(base as *const c_void, len), 0);

        let old = vec![0x11u8; len];
        let mut new = old.clone();
        // Modify pages 0, 1, and 3; leave page 2 untouched.
        new[0] = 0x22;
        new[1 << 12] = 0x33;
        new[3 << 12] = 0x44;
        assert!(write_changed_pages(base, &old, &new));

        let got = std::slice::from_raw_parts(base as *const u8, len);
        assert_eq!(got, new.as_slice());

        let mut dirty = [std::ptr::null_mut::<c_void>(); 8];
        let mut count = dirty.len();
        let mut gran = 0u32;
        assert_eq!(GetWriteWatch(0, base as *const c_void, len, dirty.as_mut_ptr(), &mut count, &mut gran), 0);
        let mut addrs: Vec<usize> = dirty[..count].iter().map(|&p| p as usize).collect();
        addrs.sort_unstable();
        assert_eq!(addrs, vec![base, base + (1 << 12), base + (3 << 12)], "unchanged page 2 must not be dirtied");

        // A read-only or guard page inside a changed run must fail closed without clearing PAGE_GUARD.
        let mut prev = 0;
        assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READONLY, &mut prev), 0);
        assert_ne!(VirtualProtect((base + (2 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut prev), 0);
        let mut new2 = new.clone();
        new2[0] = 0x55;
        new2[1 << 12] = 0x66;
        assert!(!write_changed_pages(base, &new, &new2), "read-only page in changed run must fail closed");

        let mut new3 = new.clone();
        new3[2 << 12] = 0x77;
        assert!(!write_changed_pages(base, &new, &new3), "guard page in changed run must fail closed");
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery((base + (2 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
        assert_ne!(m.Protect & PAGE_GUARD, 0, "guard page must remain armed");

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn hot_looks_defaults_off_under_wine_and_honors_env_override() {
    assert!(hot_looks_for(None, false));
    assert!(!hot_looks_for(None, true));
    assert!(hot_looks_for(Some(""), false));
    assert!(!hot_looks_for(Some("  "), true));
    assert!(!hot_looks_for(Some("0"), false));
    assert!(!hot_looks_for(Some("0"), true));
    assert!(hot_looks_for(Some("1"), false));
    assert!(hot_looks_for(Some("1"), true));
}

#[test]
fn split_reset_write_watch_policy_and_run_coalescing() {
    assert!(!split_reset_write_watch_for(None, false));
    assert!(split_reset_write_watch_for(None, true));
    assert!(!split_reset_write_watch_for(Some("0"), true));
    assert!(!split_reset_write_watch_for(Some("off"), true));
    assert!(split_reset_write_watch_for(Some("1"), false));

    let p = |a: usize| a as *mut c_void;
    assert!(coalesce_page_runs(&[], 0x1000).is_empty());
    assert_eq!(
        coalesce_page_runs(&[p(0x10000), p(0x11000), p(0x11000), p(0x12000), p(0x15000)], 0x1000),
        vec![(0x10000, 0x3000), (0x15000, 0x1000)]
    );
}

#[test]
fn split_reset_write_watch_resets_dirty_runs_and_catches_next_writes() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    unsafe {
        let len = 8 * 0x1000;
        let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let _ = ResetWriteWatch(base as *const c_void, len);

        std::ptr::write_volatile((base + 0x0000) as *mut u8, 1);
        std::ptr::write_volatile((base + 0x1000) as *mut u8, 2);
        std::ptr::write_volatile((base + 0x5000) as *mut u8, 3);

        let mut buf = vec![std::ptr::null_mut(); 16];
        let mut dirty = Vec::new();
        let mut page = 0u32;
        assert!(take_written_with_reset_mode(base, len, &mut buf, &mut dirty, &mut page, None, true));
        assert_eq!(dirty, vec![base, base + 0x1000, base + 0x5000]);

        // Immediately re-querying must find zero dirty pages (only dirty runs were reset).
        dirty.clear();
        assert!(take_written_with_reset_mode(base, len, &mut buf, &mut dirty, &mut page, None, true));
        assert!(dirty.is_empty());

        // Subsequent write to a previously untouched page AND a previously reset page must both report.
        std::ptr::write_volatile((base + 0x1000) as *mut u8, 4);
        std::ptr::write_volatile((base + 0x3000) as *mut u8, 5);
        dirty.clear();
        assert!(take_written_with_reset_mode(base, len, &mut buf, &mut dirty, &mut page, None, true));
        assert_eq!(dirty, vec![base + 0x1000, base + 0x3000]);

        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}
