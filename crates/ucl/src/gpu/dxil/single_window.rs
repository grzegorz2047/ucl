//! Optional single checked, per-lane heap access for dynamic compute windows.
//! This is not a single-window address model. VAR_WIN still selects each lane's
//! real 4 GiB window and the original slow path still checks its validity.

use super::{
    container::Stage,
    lower::{BoundedFast, Lw},
};

fn requested(value: Option<&str>) -> bool {
    value == Some("1")
}

// Process identity only. The test-local override must never affect disk keys.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested(std::env::var("UCL_DXIL_SINGLE_WINDOW_PATH").ok().as_deref()))
}

fn supported(stage: Stage, compute: bool, fast: BoundedFast) -> bool {
    matches!(fast, BoundedFast::WaveAllSame(_)) && stage == Stage::Compute && compute
}

// Called only in the four existing fast-path arms, after checking the heap
// and address class. Uniform proofs never enter the experimental path.
pub(super) fn use_slow(lw: &Lw, fast: BoundedFast) -> bool {
    if !supported(lw.s.stage, lw.is_compute_entry, fast) {
        return false;
    }
    #[cfg(test)]
    if let Some(on) = probe::intercept() {
        return on;
    }
    enabled()
}

#[cfg(test)]
pub(crate) mod probe {
    use std::{
        cell::RefCell,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    #[derive(Clone)]
    pub(crate) struct Mode {
        enabled: bool,
        count: Arc<AtomicUsize>,
    }
    thread_local! {static ACTIVE:RefCell<Option<Mode>>=const{RefCell::new(None)};}
    pub(crate) struct Scope(Option<Mode>);
    impl Drop for Scope {
        fn drop(&mut self) {
            ACTIVE.with(|cell| {
                cell.replace(self.0.take());
            });
        }
    }
    pub(crate) fn current() -> Option<Mode> {
        ACTIVE.with(|cell| cell.borrow().clone())
    }
    pub(crate) fn enter(mode: Option<Mode>) -> Scope {
        Scope(ACTIVE.with(|cell| cell.replace(mode)))
    }
    pub(super) fn intercept() -> Option<bool> {
        ACTIVE.with(|cell| {
            cell.borrow().as_ref().map(|m| {
                if m.enabled {
                    m.count.fetch_add(1, Ordering::Relaxed);
                }
                m.enabled
            })
        })
    }
    // Only use with uncached kernel::translate_compute. This is separate
    // from the process setting used by PSO cache keys.
    pub(crate) fn with_mode<T>(on: bool, f: impl FnOnce() -> T) -> (T, usize) {
        let count = Arc::new(AtomicUsize::new(0));
        let _scope = enter(Some(Mode {
            enabled: on,
            count: count.clone(),
        }));
        let value = f();
        (value, count.load(Ordering::Acquire))
    }
}
#[cfg(test)]
pub(crate) use probe::with_mode;

#[cfg(test)]
mod single_window_tests;
