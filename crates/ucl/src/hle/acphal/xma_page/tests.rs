#![cfg(feature = "t-core-host")]

use super::*;

#[test]
fn stores_are_decoded_to_their_length_and_source() {
    let cases: &[(&[u8], Option<(usize, Value)>)] = &[
        // As the emulator writes a kick, a lock, a clear, the byte order and the run state.
        (&[0x42, 0x89, 0xb4, 0xa0, 0x40, 0x01, 0x00, 0x00], Some((8, Value::Register(6)))),
        (&[0x89, 0x94, 0x88, 0x40, 0x02, 0x00, 0x00], Some((7, Value::Register(2)))),
        (&[0x44, 0x89, 0x50, 0x20], Some((4, Value::Register(10)))),
        (&[0x44, 0x89, 0x70, 0x04], Some((4, Value::Register(14)))),
        (&[0x89, 0x08], Some((2, Value::Register(1)))),
        (&[0x89, 0x0c, 0x25, 1, 2, 3, 4], Some((7, Value::Register(1)))),
        (&[0xc7, 0x80, 0x40, 0x01, 0x00, 0x00, 0x78, 0x56, 0x34, 0x12], Some((10, Value::Immediate(0x1234_5678)))),
        // 64-bit and 16-bit stores, a register target, read-modify-write.
        (&[0x48, 0x89, 0x08], None),
        (&[0x66, 0x89, 0x08], None),
        (&[0x89, 0xc8], None),
        (&[0xf0, 0x09, 0x08], None),
        (&[0x87, 0x08], None),
    ];
    for (code, expected) in cases {
        assert_eq!(unsafe { store(code.as_ptr()) }, *expected, "{code:02x?}");
    }
}

#[test]
fn every_store_is_served_in_order_and_an_unknown_one_falls_back_to_memory() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let page = Page::new(Box::new(move |r, offset, value| {
        log.lock().unwrap().push((offset, value));
        if offset == 0x20 {
            r.word(offset).store(value, Ordering::Release);
        }
    }))
    .unwrap();
    let base = page.registers().title_address();
    let at = |offset: usize| (base + offset) as *mut u32;
    unsafe {
        SetLastError(1234);
        // Three contexts of one word, then the lock of the first: nothing may be merged.
        for (offset, value) in [(0x140, 1), (0x140, 2), (0x140, 1 << 31), (0x240, 1), (0x20, 0x60)] {
            at(offset).write_volatile(value);
        }
        assert_eq!(GetLastError(), 1234);
        assert_eq!(at(0x20).read_volatile(), 0x60);
        assert_eq!(at(0x140).read_volatile(), 0);
    }
    assert_eq!(*seen.lock().unwrap(), [(0x140, 1), (0x140, 2), (0x140, 1 << 31), (0x240, 1), (0x20, 0x60)]);
    unsafe {
        (*(at(0x140) as *const AtomicU32)).fetch_or(4, Ordering::SeqCst);
        assert_eq!(at(0x140).read_volatile(), 4);
    }
    assert_eq!(seen.lock().unwrap().len(), 5);
    drop(page);
    assert!(LIVE.lock().unwrap().iter().all(|l| l.registers.title != base));
}

#[test]
fn threads_writing_the_same_word_lose_nothing() {
    let count = Arc::new(AtomicU32::new(0));
    let sum = count.clone();
    let page = Page::new(Box::new(move |_, _, value| {
        sum.fetch_add(value, Ordering::Relaxed);
    }))
    .unwrap();
    let base = page.registers().title_address();
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| (0..1000).for_each(|_| unsafe { ((base + 0x140) as *mut u32).write_volatile(1) }));
        }
    });
    assert_eq!(count.load(Ordering::Relaxed), 4000);
}
