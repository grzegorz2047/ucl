#![cfg(feature = "t-core-host")]
use super::*;
use std::cell::{Cell, RefCell};

const LEN: usize = 8 * GROUP;

struct Fake {
    bytes: Box<[Cell<u8>]>,
    base: usize,
    watch: RefCell<Vec<usize>>,
    /// a store that comes while the bytes are read
    during: Cell<Option<usize>>,
}

impl Fake {
    fn new(base: usize) -> Fake {
        Fake { bytes: (0..LEN).map(|_| Cell::new(0)).collect(), base, watch: RefCell::default(), during: Cell::new(None) }
    }

    fn gpu(&self, off: usize) {
        self.bytes[off].set(self.bytes[off].get().wrapping_add(1));
    }

    fn cpu(&self, off: usize) {
        self.gpu(off);
        self.watch.borrow_mut().push(self.base + off / 0x1000 * 0x1000);
    }
}

struct On<'a>(&'a Fake, &'a Marks);

impl Watched for On<'_> {
    fn take(&self, _: usize, _: usize) -> Option<Vec<usize>> {
        let w = self.0.watch.take();
        w.iter().for_each(|&p| known(self.1, p, 0x1000));
        Some(w)
    }

    fn peek(&self, _: usize, _: usize) -> Option<Vec<usize>> {
        Some(self.0.watch.borrow().clone())
    }

    fn read(&self, at: usize, len: usize) -> Option<&[u8]> {
        if self.0.during.get().is_some_and(|o| o / GROUP == (at - self.0.base) / GROUP) {
            self.0.cpu(self.0.during.take().unwrap());
        }
        let b = &self.0.bytes[at - self.0.base..][..len];
        Some(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, len) })
    }
}

fn window() -> Marks {
    let mut m = Marks::new(0x23_0000_0000, 4 * PAGE);
    m.stamps = Stamps::new(4 * PAGE, true);
    m
}

#[test]
fn only_a_write_nothing_is_known_of_is_told() {
    let m = window();
    let f = Fake::new(m.base);
    let mem = On(&f, &m);
    let mut r = Round::default();
    let mut look = || r.look(&mem, &m, m.base, LEN);
    assert_eq!(look(), vec![]);
    assert_eq!(look(), vec![]);
    // the CPU's, in another 4 KiB of the same group too
    f.cpu(GROUP + 5);
    f.gpu(GROUP + 0x2000);
    assert_eq!((look(), look(), look()), (vec![], vec![], vec![]));
    // the GPU's: told a round later, once
    f.gpu(2 * GROUP + 3 * PART + 7);
    assert_eq!(look(), vec![]);
    assert_eq!(look(), vec![Change { at: m.base + 2 * GROUP, parts: 1 << 3 }]);
    assert_eq!((look(), look()), (vec![], vec![]));
}

#[test]
fn a_store_reported_late_or_made_meanwhile_is_no_strange_write() {
    let m = window();
    let f = Fake::new(m.base);
    let mem = On(&f, &m);
    let mut r = Round::default();
    assert_eq!((r.look(&mem, &m, m.base, LEN), r.look(&mem, &m, m.base, LEN)), (vec![], vec![]));
    // taken from the watch by another look, which reports it after ours has compared
    f.gpu(GROUP);
    assert_eq!(r.look(&mem, &m, m.base, LEN), vec![]);
    known(&m, m.base + GROUP, 0x1000);
    assert_eq!((r.look(&mem, &m, m.base, LEN), r.look(&mem, &m, m.base, LEN)), (vec![], vec![]));
    // while it is read
    f.during.set(Some(3 * GROUP + 9));
    assert_eq!(r.look(&mem, &m, m.base, LEN), vec![]);
    assert_eq!(r.counts.busy, 1);
    assert_eq!((r.look(&mem, &m, m.base, LEN), r.look(&mem, &m, m.base, LEN)), (vec![], vec![]));
}

#[test]
fn where_the_gpu_may_write_is_left_out() {
    let marks = [window()];
    let m = &marks[0];
    let f = Fake::new(m.base);
    let mem = On(&f, m);
    let mut r = Round::default();
    r.look(&mem, m, m.base, LEN);
    // named after the round, and before it wrote
    super::super::mark(&marks, m.base + PAGE, 1, WRITTEN);
    f.gpu(PAGE + 3);
    assert_eq!((r.look(&mem, m, m.base, LEN), r.look(&mem, m, m.base, LEN)), (vec![], vec![]));
    assert!(r.counts.marked >= PAGE / GROUP);
    assert_eq!((root_below(m, m.base + 2 * PAGE, 1 << 20), root_below(m, m.base, 1 << 20)), (None, None));
    super::super::mark(&marks, m.base + PAGE, 1, ROOT);
    assert_eq!(root_below(m, m.base + 2 * PAGE, 1 << 20), Some(m.base + PAGE));
}

/// With Wine's or Windows' own write watch: a store is no strange write, also after another taker.
#[test]
fn stores_are_seen_by_the_real_write_watch() {
    let Some(u) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
    unsafe {
        let p = u.alloc(2 * PAGE, PAGE).expect("block");
        let at = p as usize;
        *p.add(0x1234) = 1;
        let took = Wine.take(at, 2 * PAGE);
        let seen = took.as_ref().is_some_and(|w| w.contains(&(at + 0x1000)));
        let left = Wine.peek(at, 2 * PAGE);
        let passed_on = crate::hle::d3d12x::title_textures::known_in(at, 2 * PAGE);
        let read = Wine.read(at, 2 * PAGE).map(|b| b[0x1234]);
        crate::hle::d3d12x::title_textures::forget_known_in(at, 2 * PAGE);
        assert!(u.free(at));
        if took.is_none() {
            return crate::gpu::recomp::runner::skip_test("no write watch");
        }
        assert!(seen && !passed_on.is_empty(), "{took:x?} {passed_on:x?}");
        assert_eq!((left, read), (Some(vec![]), Some(1)));
    }
}
