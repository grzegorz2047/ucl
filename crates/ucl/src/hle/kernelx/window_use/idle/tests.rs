#![cfg(feature = "t-core-host")]
use super::super::{mark, BUFFER, CPU, WRITTEN};
use super::*;
use std::collections::BTreeSet;

const MB: usize = 1 << 20;
const W: usize = 0x13_0000_0000;
const ALL: [(usize, usize); 1] = [(W, 64 * MB)];

/// Wine: which pieces are idle, and those that are not zero.
#[derive(Default)]
struct Fake {
    idle: Mutex<BTreeSet<usize>>,
    dirty: Mutex<BTreeSet<usize>>,
    full: std::sync::atomic::AtomicBool,
    /// set while a piece is being taken: called then
    during: Option<Box<dyn Fn(usize) + Send + Sync>>,
}

impl Memory for Fake {
    fn idle(&self, piece: usize) -> i32 {
        if let Some(f) = &self.during {
            f(piece);
        }
        if self.dirty.lock().unwrap().contains(&piece) {
            return 1;
        }
        self.idle.lock().unwrap().insert(piece);
        0
    }

    fn wake(&self, at: usize, len: usize) -> i32 {
        if self.full.load(Ordering::SeqCst) {
            return -1;
        }
        let mut g = self.idle.lock().unwrap();
        let hit: Vec<usize> = g.range(at / PIECE * PIECE..at + len).copied().collect();
        hit.iter().for_each(|p| assert!(g.remove(p)));
        hit.len() as i32
    }
}

fn window() -> Vec<Marks> {
    vec![Marks::new(W, 64 * MB)]
}

fn ks(f: &Fake) -> Vec<usize> {
    f.idle.lock().unwrap().iter().map(|p| (p - W) / PIECE).collect()
}

fn looks(n: u8, f: &Fake, m: &[Marks], title: &[(usize, usize)], textures: Option<&[(usize, usize)]>) -> Look {
    (0..n).fold(Look::default(), |_, _| look(f, m, title, textures, &|_| true))
}

#[test]
fn a_piece_goes_only_when_nothing_uses_it_for_some_looks() {
    let (m, f) = (window(), Fake::default());
    mark(&m, W, 1, BUFFER);
    mark(&m, W + 3 * PIECE - 1, 1, CPU);
    mark(&m, W + 40 * MB + 5, 1, WRITTEN | ROOT);
    f.dirty.lock().unwrap().insert(W + 5 * PIECE);
    let title = [(W, 12 * MB), (W + 14 * MB + 1, 50 * MB - 1)];
    looks(LOOKS, &f, &m, &title, None);
    assert!(ks(&f).is_empty());
    let l = looks(1, &f, &m, &title, None);
    // not: 0 a buffer, 2 the CPU, 5 not zero, 6 and 7 not all in a block, 20 a root view, 21..=28 its reach
    let want: Vec<usize> = [1, 3, 4].into_iter().chain(8..20).chain(29..32).collect();
    assert_eq!(ks(&f), want);
    assert_eq!(l, Look { taken: want.len(), not_zero: 1, refused: 0, left: 0, span: l.span });
    assert_eq!(l.span, Some((W + PIECE, W + 31 * PIECE)));
    // the one that was not zero is left alone for a while, then asked again
    f.dirty.lock().unwrap().clear();
    looks(REST + LOOKS, &f, &m, &title, None);
    assert_eq!(ks(&f), want);
    looks(1, &f, &m, &title, None);
    assert!(ks(&f).contains(&5));
}

#[test]
fn under_textures_only_what_they_cover_to_the_byte() {
    let (m, f) = (window(), Fake::default());
    looks(LOOKS + 1, &f, &m, &ALL, Some(&[(W + 2 * MB, 4 * MB), (W + 8 * MB + 1, 6 * MB)]));
    assert_eq!(ks(&f), [1, 2, 5, 6]);
}

#[test]
fn what_is_about_to_be_used_is_woken_and_stays_awake() {
    let (m, f) = (window(), Fake::default());
    looks(LOOKS + 1, &f, &m, &ALL, None);
    assert_eq!(ks(&f).len(), 32);
    // (as `super::mark` does: the mark first)
    let use_it = |va: usize, len: usize, bits: u8| {
        mark(&m, va, len, bits);
        needed(&f, &m[0], va, if bits & ROOT != 0 { len + REACH } else { len });
    };
    use_it(W + 4 * MB - 1, 2, WRITTEN);
    assert!(!ks(&f).contains(&1) && !ks(&f).contains(&2) && ks(&f).len() == 30);
    use_it(W + 30 * MB, 1, WRITTEN | ROOT);
    assert_eq!(ks(&f), [0].into_iter().chain(3..15).chain(24..32).collect::<Vec<_>>());
    looks(LOOKS + REST + 2, &f, &m, &ALL, None);
    assert_eq!(ks(&f), [0].into_iter().chain(3..15).chain(24..32).collect::<Vec<_>>());
    // before the window, over its end, empty
    needed(&f, &m[0], W - MB, MB);
    needed(&f, &m[0], W + 2 * PIECE + PIECE, 0);
    assert_eq!(ks(&f).len(), 21);
    needed(&f, &m[0], W + 63 * MB, usize::MAX);
    assert_eq!(ks(&f).len(), 20);
    // no memory: it stays held, and the next use asks again
    f.full.store(true, Ordering::SeqCst);
    needed(&f, &m[0], W, 1);
    assert!(ks(&f).contains(&0) && m[0].idle.held[0].load(Ordering::SeqCst) == 1);
    f.full.store(false, Ordering::SeqCst);
    needed(&f, &m[0], W, 1);
    assert!(!ks(&f).contains(&0));
}

#[test]
fn a_use_while_a_piece_is_taken_waits_and_wakes_it() {
    let m: &'static [Marks] = Box::leak(window().into_boxed_slice());
    static USER: Mutex<Option<std::thread::JoinHandle<()>>> = Mutex::new(None);
    static F: OnceLock<Fake> = OnceLock::new();
    let during = move |p: usize| {
        if p == W + PIECE {
            *USER.lock().unwrap() = Some(std::thread::spawn(move || {
                mark(m, W + PIECE, 1, WRITTEN);
                needed(F.get().unwrap(), &m[0], W + PIECE, 1);
            }));
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    };
    let f = F.get_or_init(|| Fake { during: Some(Box::new(during)), ..Default::default() });
    looks(LOOKS + 1, f, m, &ALL, None);
    USER.lock().unwrap().take().unwrap().join().unwrap();
    assert!(!ks(f).contains(&1) && ks(f).len() == 31);
}

#[test]
fn a_block_that_went_meanwhile_is_not_taken() {
    let (m, f) = (window(), Fake::default());
    looks(LOOKS, &f, &m, &ALL, None);
    look(&f, &m, &ALL, None, &|p| p != W + 3 * PIECE);
    assert_eq!(ks(&f).len(), 31);
    assert!(!ks(&f).contains(&3));
}

#[test]
fn modes() {
    assert_eq!([None, Some(""), Some("0"), Some("textures "), Some("all")].map(parse), [None, None, None, Some(Mode::Textures), Some(Mode::All)]);
}

#[test]
fn a_store_that_was_not_noted_is_found() {
    assert_eq!(watched(&[0x3f, 0x40, 0x150], &[0x40, 0x150]), Watch::Kept);
    assert_eq!(watched(&[0x150], &[0x40, 0x150]), Watch::Lost(0x40), "the one that woke it");
    assert_eq!(watched(&[0x40], &[0x40, 0x150]), Watch::Lost(0x150), "one after");
}

/// Windows for the memory: nothing goes away, and its own write watch notes both stores.
#[test]
fn the_check_passes_where_stores_are_noted() {
    struct Stays(i32);
    impl Memory for Stays {
        fn idle(&self, _: usize) -> i32 { self.0 }
        fn wake(&self, _: usize, _: usize) -> i32 { 0 }
    }
    assert_eq!(check_watch(&Stays(0)), Watch::Kept);
    assert_eq!(check_watch(&Stays(-1)), Watch::Unknown);
}

/// On trial: a store of the CPU and a mark end it quietly, what the GPU wrote is found once.
#[test]
fn what_the_gpu_wrote_on_trial_is_found_and_the_cpus_is_not() {
    let (m, f) = (window(), Fake::default());
    mark(&m, W + 40 * MB, 1, WRITTEN | ROOT);
    looks(LOOKS + 1, &f, &m, &ALL, None);
    let opened = Mutex::new(Vec::new());
    let open = |p: usize| { opened.lock().unwrap().push(p); true };
    assert!(stored_in(&m, W + PIECE + 5, &open), "a store of the CPU");
    assert!(stored_in(&m, W + PIECE + 9, &open), "of another thread, which faulted before it was open");
    assert!(!stored_in(&m, W + 20 * PIECE, &open) && !stored_in(&m, W - 1, &open), "never on trial, and no window");
    assert_eq!(*opened.lock().unwrap(), [W + PIECE, W + PIECE]);
    mark(&m, W + 2 * PIECE, 8, BUFFER);
    needed(&f, &m[0], W + 2 * PIECE, 8);
    let full = |p: usize| match (p - W) / PIECE {
        1 | 2 | 3 | 30 => Found::Closed(p + 16, p + 64),
        5 => Found::Opened,
        _ => Found::Zero,
    };
    let (found, opened) = written_unknown(&f, &m, &full, &|at| at > W + 20 * PIECE);
    assert_eq!(opened, 1, "opened by the title: whose content it is stays unsaid");
    assert_eq!(found, [
        Unknown { first: W + 3 * PIECE + 16, last: W + 3 * PIECE + 64, root: None, faults: false },
        Unknown { first: W + 30 * PIECE + 16, last: W + 30 * PIECE + 64, root: Some(20 * MB + 16), faults: true },
    ]);
    assert_eq!(written_unknown(&f, &m, &full, &|at| at > W + 20 * PIECE), (Vec::new(), 0), "said once");
}

/// Only what the CPU could not write counts, and a commit of the title's opens a page without a fault.
#[test]
fn content_counts_only_where_the_cpu_could_not_store() {
    use windows_sys::Win32::System::Memory::*;
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), 2 * PIECE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let at = base.next_multiple_of(PIECE);
        let look = || find(at, &|| closed_parts(at, PIECE));
        assert!(cpu_may_store(at, false));
        assert_eq!(look(), Found::Zero);
        // a commit again, as the title does it, then its own data
        let page = at + 0x3_0000;
        assert_eq!(VirtualAlloc(page as *const c_void, 0x1_0000, MEM_COMMIT, PAGE_READWRITE) as usize, page);
        assert_eq!(look(), Found::Opened);
        (page as *mut u64).write_volatile(7);
        assert_eq!(look(), Found::Opened, "the title's own store is not the GPU's");
        // content under the protection
        assert!(cpu_may_store(at, true));
        (page as *mut u64).write_volatile(0);
        ((at + 0x100) as *mut u64).write_volatile(7);
        assert!(cpu_may_store(at, false));
        assert_eq!(look(), Found::Closed(at + 0x100, at + 0x100));
        // decommitted parts are not read
        assert_ne!(VirtualFree(at as *mut c_void, 0x1_0000, MEM_DECOMMIT), 0);
        assert_eq!(look(), Found::Opened);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// The store that asks changes nothing, and is told from one that the handler saw.
#[test]
fn a_store_that_faults_is_told_from_one_that_does_not() {
    let word = std::sync::atomic::AtomicU64::new(0x1234_5678_9abc_def0);
    let at = &word as *const _ as usize;
    assert!(!unsafe { store_faults(at) });
    assert_eq!(word.load(Ordering::SeqCst), 0x1234_5678_9abc_def0);
    TRIED.store(at, Ordering::SeqCst);
    note_store(at + 8);
    assert_eq!(TRIED.load(Ordering::SeqCst), at, "another address");
    note_store(at);
    assert_eq!(TRIED.load(Ordering::SeqCst), 0);
}
