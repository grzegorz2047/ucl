//! Fence #12 of the newer console layout (a retail game): the address of the fence's completed value,
//! which the title reads and sleeps on (`monitorx` / `mwaitx`). On the console the GPU writes
//! that memory; a PC fence's value is only behind GetCompletedValue, so each fence asked gets a
//! cell of its own that a thread keeps equal to it: every Signal the title queues arms an event.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows_sys::Win32::System::Threading as th;

/// a cache line of its own: the title's monitors wake on writes to the line
#[repr(C, align(64))]
struct Cell(AtomicU64);

/// Heap-isolated cell plus per-fence refresh lock (`true` = live, `false` = retired).
/// Keeping `Box<Cell>` off the lock's cache line avoids false-sharing `monitorx`/`mwaitx` wakes.
struct CellMirror {
    cell: Box<Cell>,
    refresh_lock: Mutex<bool>,
}

#[derive(Default)]
struct Fence {
    cell: Option<Arc<CellMirror>>,
    /// the highest value a queue was told to signal
    signalled: u64,
    /// the highest value a queue was told to wait for
    waited: u64,
}

#[derive(Default)]
struct State {
    map: HashMap<usize, Fence>,
    cells: Vec<(usize, Arc<CellMirror>)>,
}

/// (fences are never freed in production: UCL holds a reference to each)
struct FenceTable {
    /// Keeps test-owned raw fence pointers alive across diagnostic COM calls.
    summary_lifetime: Mutex<()>,
    inner: Mutex<State>,
}

impl FenceTable {
    fn new() -> Self {
        Self { summary_lifetime: Mutex::new(()), inner: Mutex::new(State::default()) }
    }

    fn refresh_one(fence: usize, mirror: &CellMirror) {
        let live = mirror.refresh_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !*live {
            return;
        }
        if let Some(v) = unsafe { borrowed(fence, |f| super::real::fence_completed(f)) } {
            // what the lists wrote into the title's memory lands before the value that says they
            // are done (the title reads a cell and then the memory: the cell is no promise of the
            // hooked GetCompletedValue, which lands it as well)
            // (under this cell's lock only: `note_queue_signal` takes the table's)
            unsafe { super::sparse::settle_readbacks_within(20) };
            if super::title_textures::complete_fence_downloads(fence, v) {
                mirror.cell.0.store(v, Ordering::Release);
            }
        }
    }

    fn refresh(&self) {
        let cells = self.inner.lock().unwrap_or_else(|e| e.into_inner()).cells.clone();
        for (p, mirror) in cells {
            Self::refresh_one(p, &mirror);
        }
    }

    fn note_queue_signal(&self, fence: usize, value: u64) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let f = g.map.entry(fence).or_default();
        f.signalled = f.signalled.max(value);
        f.cell.is_some()
    }

    fn note_queue_wait(&self, fence: usize, value: u64) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let f = g.map.entry(fence).or_default();
        f.waited = f.waited.max(value);
    }

    fn note_cpu_signal(&self, fence: usize) {
        let mirror = self.inner.lock().unwrap_or_else(|e| e.into_inner()).map.get(&fence).and_then(|f| f.cell.clone());
        if let Some(mirror) = mirror {
            Self::refresh_one(fence, &mirror);
        }
    }

    fn pending_summary(&self) -> String {
        // Test teardown keeps this order: summary lifetime -> table -> per-cell refresh lock.
        let _lifetime = self.summary_lifetime.lock().unwrap_or_else(|e| e.into_inner());
        let snap: Vec<(usize, u64, u64, bool)> = {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.map.iter().map(|(&p, f)| (p, f.signalled, f.waited, f.cell.is_some())).collect()
        };
        let mut parts = Vec::new();
        for (p, signalled, waited, has_cell) in snap {
            let done = unsafe { borrowed(p, |f| super::real::fence_completed(f)) }.unwrap_or(0);
            if done < signalled || done < waited {
                parts.push(format!("{p:#x}(done={done:#x}/sig={signalled:#x}/wait={waited:#x},cell={has_cell})"));
            }
        }
        if parts.is_empty() { "none".into() } else { parts.join(", ") }
    }

    fn completed_value_address_with(&self, this: *mut c_void, arm_fn: impl FnOnce(usize, u64)) -> *const u64 {
        let key = this as usize;
        let (mirror, pending) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = g.map.get(&key).and_then(|f| f.cell.as_ref()) {
                return m.cell.0.as_ptr();
            }
            let m = Arc::new(CellMirror { cell: Box::new(Cell(AtomicU64::new(0))), refresh_lock: Mutex::new(true) });
            let pending = {
                let f = g.map.entry(key).or_default();
                f.cell = Some(Arc::clone(&m));
                f.signalled
            };
            g.cells.push((key, Arc::clone(&m)));
            (m, pending)
        };
        if pending > 0 {
            arm_fn(key, pending);
        }
        Self::refresh_one(key, &mirror);
        mirror.cell.0.as_ptr()
    }

    #[cfg(test)]
    fn forget_fence(&self, fence: usize) {
        let _lifetime = self.summary_lifetime.lock().unwrap_or_else(|e| e.into_inner());
        let removed = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.cells.retain(|(p, _)| *p != fence);
            g.map.remove(&fence).and_then(|f| f.cell)
        };
        if let Some(mirror) = removed {
            *mirror.refresh_lock.lock().unwrap_or_else(|e| e.into_inner()) = false;
        }
    }
}

fn table() -> &'static FenceTable {
    static T: OnceLock<FenceTable> = OnceLock::new();
    T.get_or_init(FenceTable::new)
}

static WORKER_EXITED: AtomicBool = AtomicBool::new(false);

/// True once the `ucl-fences` background worker failed to spawn or exited unexpectedly.
pub(super) fn worker_stopped() -> bool {
    WORKER_EXITED.load(Ordering::Acquire)
}

/// the event a completion sets (auto-reset); the first use starts the thread that follows it
fn event() -> usize {
    static E: OnceLock<usize> = OnceLock::new();
    *E.get_or_init(|| unsafe {
        let e = th::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) as usize;
        let spawned = std::thread::Builder::new().name("ucl-fences".into()).spawn(move || {
            struct WorkerExitGuard;
            impl Drop for WorkerExitGuard {
                fn drop(&mut self) {
                    WORKER_EXITED.store(true, Ordering::Release);
                    crate::xlog_error!("D3D12.X: ucl-fences worker exited unexpectedly");
                    super::title_textures::notify_fence_waiters();
                }
            }
            let _exit_guard = WorkerExitGuard;
            crate::hle::thread_priority::boost_xcl_frame_thread("ucl-fences");
            loop {
                th::WaitForSingleObject(e as _, th::INFINITE);
                super::title_textures::poll_fence_downloads();
                table().refresh();
            }
        });
        if let Err(err) = spawned {
            WORKER_EXITED.store(true, Ordering::Release);
            crate::xlog_error!("D3D12.X: no thread for the fences' completed values: {err}");
            super::title_textures::notify_fence_waiters();
        }
        e
    })
}

pub(super) fn wake_event() -> HANDLE {
    HANDLE(event() as *mut c_void)
}

unsafe fn borrowed<R>(fence: usize, f: impl FnOnce(&ID3D12Fence) -> R) -> Option<R> {
    let p = fence as *mut c_void;
    ID3D12Fence::from_raw_borrowed(&p).map(f)
}

unsafe fn arm(fence: usize, value: u64) {
    if let Some(Err(e)) = borrowed(fence, |f| f.SetEventOnCompletion(value, HANDLE(event() as *mut c_void))) {
        crate::xlog_warn!("D3D12.X: fence {fence:#x}: SetEventOnCompletion({value:#x}): {e}");
    }
}

/// A queue was told to signal `fence` (one of the title's) with `value`.
pub(super) unsafe fn note_queue_signal(fence: usize, value: u64) {
    if table().note_queue_signal(fence, value) {
        arm(fence, value);
    }
}

/// A queue was told to wait for `fence` (one of the title's) to reach `value`.
pub(super) fn note_queue_wait(fence: usize, value: u64) {
    table().note_queue_wait(fence, value);
}

/// The CPU signalled `fence`.
pub(super) fn note_cpu_signal(fence: usize) {
    table().note_cpu_signal(fence);
}

/// Diagnostic summary of title fences whose completed value lags their signalled or waited value.
pub(super) fn pending_summary() -> String {
    table().pending_summary()
}

/// fence #12: the address of its completed value
pub(super) unsafe extern "system" fn completed_value_address(this: *mut c_void) -> *const u64 {
    table().completed_value_address_with(this, |f, v| arm(f, v))
}

/// Remove a synthetic test fence from `FENCES` before it is dropped.
#[cfg(test)]
pub(super) fn forget_fence_for_test(fence: usize) {
    table().forget_fence(fence);
}

#[cfg(test)]
mod tests;
