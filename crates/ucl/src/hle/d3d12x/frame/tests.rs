#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// the clock is one per process: the tests that run it take turns
static SERIAL: Mutex<()> = Mutex::new(());

/// A wait the origin semaphore wakes takes the origin that woke it, also when it runs between
/// the clock's release and the queueing (a pause there, `after_release`): finding the queue
/// empty, it would take a newer QPC, and the next wait the older origin – origins going
/// backwards (`statistics_name_each_frames_origin_...`, "each frame its own origin").
#[test]
fn a_woken_wait_takes_the_origin_that_woke_it() {
    let q = Mutex::new(VecDeque::new());
    unsafe {
        let sem = CreateSemaphoreW(std::ptr::null(), 0, ORIGIN_SEMAPHORE_MAX, std::ptr::null()) as usize;
        assert_ne!(sem, 0);
        std::thread::scope(|s| {
            let q = &q;
            let waiter = s.spawn(move || {
                let r = WaitForMultipleObjects(1, &(sem as HANDLE), 0, 5000);
                (r == WAIT_OBJECT_0, take_origin(q))
            });
            assert!(publish_origin(q, sem as HANDLE, 42, || std::thread::sleep(std::time::Duration::from_millis(100))));
            assert_eq!(waiter.join().unwrap(), (true, Some(42)), "the woken wait's origin");
        });
        // two origins, two waits: in order
        assert!(publish_origin(&q, sem as HANDLE, 43, || {}) && publish_origin(&q, sem as HANDLE, 44, || {}));
        assert_eq!((take_origin(&q), take_origin(&q), take_origin(&q)), (Some(43), Some(44), None));
        CloseHandle(sem as HANDLE);
    }
}

#[test]
fn interval_override_parsing_and_clamping() {
    assert_eq!(parse_interval_override(None), None);
    assert_eq!(parse_interval_override(Some("")), None);
    assert_eq!(parse_interval_override(Some("bad")), None);
    assert_eq!(parse_interval_override(Some("0")), Some(0));
    assert_eq!(parse_interval_override(Some("uncapped")), Some(0));
    assert_eq!(parse_interval_override(Some("OFF")), Some(0));
    assert_eq!(parse_interval_override(Some("8333")), Some(8333));

    assert_eq!(effective_clock_interval_us(0, Some(8333)), None);
    assert_eq!(effective_clock_interval_us(33333, None), Some(33333));
    assert_eq!(effective_clock_interval_us(33333, Some(0)), None);
    assert_eq!(effective_clock_interval_us(33333, Some(8333)), Some(8333));
    assert_eq!(effective_clock_interval_us(16667, Some(33333)), Some(16667));
    assert_eq!(effective_clock_interval_us(33333, Some(200)), Some(1000));
}

#[test]
fn note_signaled_requires_every_target_page_to_be_writable() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD,
        PAGE_READONLY, PAGE_READWRITE,
    };
    let block = |out: usize| {
        let mut b = [0u8; 0x18];
        b[0x10..].copy_from_slice(&out.to_le_bytes());
        b
    };
    unsafe {
        assert!(!writable(0, 4) && !writable(usize::MAX - 1, 4));
        let base = VirtualAlloc(std::ptr::null(), 0x3000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
        assert!(!base.is_null());
        let (ro, guard) = (base.add(0x1000), base.add(0x2000));
        (ro as *mut i32).write_unaligned(0x1234_5678);
        let mut old = 0;
        assert_ne!(VirtualProtect(ro as *const _, 0x1000, PAGE_READONLY, &mut old), 0);
        assert_ne!(VirtualProtect(guard as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
        assert!(writable(base as usize, 4));
        assert!(!writable(base as usize + 0xFFE, 4) && !writable(guard as usize, 4));
        note_signaled(block(ro as usize).as_ptr(), 9);
        assert_eq!((ro as *const i32).read_unaligned(), 0x1234_5678);
        note_signaled(block(base as usize).as_ptr(), 7);
        assert_eq!((base as *const i32).read_unaligned(), 7);
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(guard as *const _, &mut mbi, std::mem::size_of_val(&mbi)), 0);
        assert_ne!(mbi.Protect & PAGE_GUARD, 0, "validation consumed the guard page");
        assert_ne!(VirtualFree(base as *mut _, 0, MEM_RELEASE), 0);
    }
}

#[test]
fn ancillary_stack_handles_preserve_boundaries_and_order() {
    unsafe {
        assert!(ancillary(std::ptr::null()).unwrap().is_empty());
        let mut block = [0u8; 0x18];
        let list: [HANDLE; 63] = std::array::from_fn(|i| ((i + 1) * 4) as HANDLE);
        block[..4].copy_from_slice(&63u32.to_le_bytes());
        block[8..16].copy_from_slice(&(list.as_ptr() as usize).to_le_bytes());
        let got = ancillary(block.as_ptr()).unwrap();
        assert_eq!(&*got, &list);
        assert_eq!(got.into_iter().collect::<Vec<_>>(), list);
        block[..4].copy_from_slice(&64u32.to_le_bytes());
        assert_eq!(ancillary(block.as_ptr()).err(), Some(E_INVALIDARG));
    }
}

#[test]
fn frame_history_deques_evict_oldest_in_order() {
    let mut issued = VecDeque::new();
    for i in 0..KNOWN_TOKENS + 10 {
        if issued.len() >= KNOWN_TOKENS {
            issued.pop_front();
        }
        issued.push_back(i);
    }
    assert_eq!((issued.len(), issued.front(), issued.back()), (KNOWN_TOKENS, Some(&10), Some(&(KNOWN_TOKENS + 9))));

    let mut flipped = VecDeque::new();
    for i in 0..FLIPPED_KEEP + 10 {
        flipped.push_back(i);
        while flipped.len() > FLIPPED_KEEP {
            flipped.pop_front();
        }
    }
    assert_eq!((flipped.len(), flipped.front(), flipped.back()), (FLIPPED_KEEP, Some(&10), Some(&(FLIPPED_KEEP + 9))));
}

#[test]
fn console_intervals_and_deadlines() {
    assert!(interval_valid(16667, false) && interval_valid(16666 + 16, false) && interval_valid(33333, false));
    assert!(!interval_valid(16000, false) && !interval_valid(8333, false) && interval_valid(8333, true));
    assert!(interval_valid(16666, false) && interval_valid(66666, false) && interval_valid(33333 - 34, false));
    assert_eq!(next_deadline(100, 10, 3, 50), 103);
    assert_eq!(next_deadline(100, 10, 3, 103), 113);
    assert_eq!(next_deadline(100, 10, 3, 120), 123);
}

/// The origin event of a 60 Hz clock: waits return about one interval apart with fresh
/// tokens; a flipped token has statistics, an unknown one does not.
#[test]
fn origin_events_issue_tokens_and_flips_have_statistics() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let dev = std::ptr::null_mut();
        assert_eq!(set_frame_interval_x(dev, std::ptr::null_mut(), 16667, 1, 0), S_FALSE);
        assert_eq!(wait_frame_event_x(dev, 0, 10, std::ptr::null(), 0, std::ptr::null_mut()), E_INVALIDARG, "not scheduled");
        let hr = schedule_frame_event_x(dev, 0, 0, std::ptr::null(), 0);
        assert!(hr == STARTED_CLOCK || hr == S_FALSE, "{hr:#x}");
        let mut tokens = Vec::new();
        let t0 = std::time::Instant::now();
        for _ in 0..4 {
            let mut t = 0u64;
            assert_eq!(wait_frame_event_x(dev, 0, 200, std::ptr::null(), 0, &mut t), S_OK);
            tokens.push(t);
        }
        let ms = t0.elapsed().as_millis();
        assert!((25..=200).contains(&ms), "4 origins at 60 Hz took {ms} ms");
        assert!(tokens.windows(2).all(|w| w[1] > w[0]), "{tokens:?}");
        mark_flipped(tokens[2]);
        let (mut n, mut st) = (1u32, [0u8; 0x40]);
        assert_eq!(frame_statistics_x(dev, tokens[2], 0, &mut n, st.as_mut_ptr()), S_OK);
        let (origin, flip) = (i64::from_le_bytes(st[0x10..0x18].try_into().unwrap()), i64::from_le_bytes(st[0x18..0x20].try_into().unwrap()));
        assert!(n == 1 && origin > 0 && origin <= flip);
        assert_eq!(frame_statistics_x(dev, 0xDEAD, 0, &mut n, st.as_mut_ptr()), E_FAIL);
        assert_eq!(set_frame_interval_x(dev, std::ptr::null_mut(), 16000, 1, 0), E_INVALIDARG);
        assert_eq!(set_frame_interval_x(dev, std::ptr::null_mut(), 0, 0, 0), S_FALSE, "stops the clock");
    }
}

/// Each flipped frame reports its own origin, not the latest one (frames in flight), and the
/// ancillary handles of a frame event rescheduled while the clock fires stay valid until
/// the clock thread is done with them (#103).
#[test]
fn statistics_name_each_frames_origin_and_rescheduled_handles_outlive_the_clock_tick() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let dev = std::ptr::null_mut();
        assert_eq!(set_frame_interval_x(dev, std::ptr::null_mut(), 16667, 1, 0), S_FALSE);
        let hr = schedule_frame_event_x(dev, 0, 0, std::ptr::null(), 0);
        assert!(hr == STARTED_CLOCK || hr == S_FALSE, "{hr:#x}");
        // three frames in flight, flipped after the third origin
        let mut tokens = [0u64; 3];
        for t in tokens.iter_mut() {
            assert_eq!(wait_frame_event_x(dev, 0, 200, std::ptr::null(), 0, t), S_OK);
        }
        for &t in &tokens {
            mark_flipped(t);
        }
        let mut origins = Vec::new();
        for &t in &tokens {
            let (mut n, mut st) = (1u32, [0u8; 0x40]);
            assert_eq!(frame_statistics_x(dev, t, 0, &mut n, st.as_mut_ptr()), S_OK);
            let origin = i64::from_le_bytes(st[0x10..0x18].try_into().unwrap());
            let flip = i64::from_le_bytes(st[0x18..0x20].try_into().unwrap());
            assert!(origin <= flip);
            origins.push(origin);
        }
        assert!(origins[0] < origins[1] && origins[1] < origins[2], "each frame its own origin: {origins:?}");
        let spread = (origins[2] - origins[0]) * 1_000_000 / qpf();
        assert!((20_000..=100_000).contains(&spread), "two intervals apart: {spread} µs");

        // a type-1 event with an ancillary event, scheduled and unscheduled while the clock
        // fires it (offset 0: at the origin) – the thread must never signal a closed handle
        let ev = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
        let list = [ev];
        let mut signaled = 0i32;
        let mut block = [0u8; 0x18];
        block[..4].copy_from_slice(&1u32.to_le_bytes());
        block[8..16].copy_from_slice(&(list.as_ptr() as usize).to_le_bytes());
        block[16..24].copy_from_slice(&(&mut signaled as *mut i32 as usize).to_le_bytes());
        let t0 = std::time::Instant::now();
        while t0.elapsed() < std::time::Duration::from_millis(120) {
            assert_eq!(schedule_frame_event_x(dev, 1, 0, block.as_ptr(), 0), S_FALSE);
            std::thread::sleep(std::time::Duration::from_micros(300));
            assert_eq!(schedule_frame_event_x(dev, 1, 0, std::ptr::null(), UNSCHEDULE), S_FALSE);
        }
        CloseHandle(ev);
        // the clock still runs
        let mut t = 0u64;
        assert_eq!(wait_frame_event_x(dev, 0, 200, std::ptr::null(), 0, &mut t), S_OK);
        assert_eq!(set_frame_interval_x(dev, std::ptr::null_mut(), 0, 0, 0), S_FALSE, "stops the clock");
    }
}

#[test]
fn interval_valid_accepts_24hz() {
    assert!(interval_valid(41667, false));
    assert!(interval_valid(41666, false));
    assert!(interval_valid(16667, false));
    assert!(!interval_valid(8333, false));
    assert!(interval_valid(8333, true));
}
