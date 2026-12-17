//! `UCL_DRED`: what had which GPU address, and when, for the report of a GPU page fault.
//!
//! DRED names the faulting address only once the driver is back from the fault, which took ten
//! minutes on the PC (NVIDIA), and a title's textures have no name there that says where they came
//! from. So UCL keeps a list of its own: every heap and resource made and gone (the title's and
//! UCL's, with who asked), every tile mapping and every submit, the last `EVENTS` of them in memory.
//! At the first sign of a removal (a call that gives its code, or the watch thread's poll that does
//! not return) the list goes to `gpu-history.txt` beside the log, before anything asks the driver
//! for more; when the address is known, the log says what lived there (`near`).
//!
//! The calls are seen in the runtime's own vtables (`hooks`), so that UCL's objects are in the list
//! as the title's are. Not followed is what the runtime and the driver make inside other calls: swap
//! chain buffers, descriptor and query heaps, command allocators, pipelines. A texture has no GPU
//! address that can be asked for; DRED's report has its name, which begins with its number here.
//! Without `UCL_DRED` nothing here runs.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(super) mod fences;
mod hooks;
pub(super) use hooks::{install, not_followed, runtimes_own};

/// the events kept
const EVENTS: usize = 1 << 17;
/// the regions and ranges of tile mappings they may hold in all
const PARTS: usize = 1 << 20;
const TILE: u64 = 65536;
/// the watch thread polls the device ten times a second: a poll out for this long stands
const POLL_STANDS_MS: u64 = 3000;
/// what would end the process waits this long for an active removal report writer, at most
const REPORT_WAIT: Duration = Duration::from_secs(20 * 60);
/// shorter bound when no removal report writer is active (e.g. a stalled or exited watch thread)
const REPORT_WAIT_NO_WRITER: Duration = Duration::from_secs(2 * 60);

/// A heap or a resource.
struct Object {
    id: u64,
    ptr: usize,
    what: String,
    /// 0: not known (a texture's; a heap's until a buffer is placed in it)
    va: AtomicU64,
    size: u64,
    /// the heap it is placed in (0: none) and where
    heap: u64,
    offset: u64,
    at: f64,
    thread: u32,
    by: Box<[usize]>,
}

impl Object {
    fn covers(&self, va: u64) -> bool {
        let start = self.va.load(Ordering::Relaxed);
        start != 0 && va >= start && va - start < self.size
    }
}

/// One `UpdateTileMappings`.
struct Mapping {
    queue: usize,
    res: u64,
    /// the heap's number and its pointer. Null: the tiles are unmapped; a number of 0 with a pointer:
    /// a heap that is not in the list
    heap: u64,
    heap_ptr: usize,
    /// (subresource, first tile, tiles)
    regions: Box<[(u32, u32, u32)]>,
    /// (D3D12_TILE_RANGE_FLAGS, first tile of the heap, tiles)
    ranges: Box<[(i32, u32, u32)]>,
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Target {
    Unmapped,
    Tile(u32),
}

impl Mapping {
    /// What became of `tile` of the buffer; `None`: this call leaves it as it was.
    fn target(&self, tile: u32) -> Option<Target> {
        let mut at = 0u64;
        let mut found = false;
        for &(_, first, n) in &self.regions {
            if tile >= first && tile - first < n {
                at += (tile - first) as u64;
                found = true;
                break;
            }
            at += n as u64;
        }
        if !found {
            return None;
        }
        for &(flags, start, n) in &self.ranges {
            if at < n as u64 {
                return match flags {
                    1 => Some(Target::Unmapped), // D3D12_TILE_RANGE_FLAG_NULL
                    2 => None,                   // …_SKIP
                    _ if self.heap_ptr == 0 => Some(Target::Unmapped),
                    4 => Some(Target::Tile(start)), // …_REUSE_SINGLE_TILE
                    _ => Some(Target::Tile(start + at as u32)),
                };
            }
            at -= n as u64;
        }
        None
    }
}

struct LetGoInfo {
    id: u64,
    path: &'static str,
    by: Arc<[usize]>,
}

#[derive(Clone)]
enum What {
    Made(Arc<Object>),
    LetGo(Arc<LetGoInfo>),
    Gone(Arc<Object>, Arc<[usize]>),
    Mapped(Arc<Mapping>),
    /// CopyTileMappings: queue, the resource whose mappings it wrote, the one it read, tiles
    Copied(usize, u64, u64, u32),
    /// Evict (false), MakeResident (true): the objects
    Resident(bool, Arc<[u64]>),
    /// queue, how many native submits it has had (UCL's own with the title's, so this is not the
    /// number in the log's progress lines), `(list, recording serial)` pairs; noted before the call
    /// into the driver (serial is 0 when `UCL_SUBMIT_MARKERS` is off or the list was unmarked).
    Submit(usize, u64, Arc<[(usize, u32)]>),
    /// Signal (true) or Wait (false) on a queue: queue, fence, value; noted before the call. Queue 0:
    /// a Signal of the fence on the CPU
    Fence(usize, bool, usize, u64),
    /// a call of these that failed, and its code
    Failed(&'static str, i32),
    /// a call of these on a queue that took long: the call, the queue, milliseconds
    Slow(&'static str, usize, u32),
    /// 50 ms sampler observation of a queue's oldest unfinished list IN/EI stamp progress
    /// (`UCL_SUBMIT_MARKERS=1`, plus post-mesh EI stamps when `UCL_DRED_EI=1`).
    MarkerProgress(Arc<MarkerProgress>),
    /// the system's and the process's memory (`UCL_TRACE_MEMORY=1`, `memory_trace`)
    Memory(Arc<super::memory_trace::Sample>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MarkerProgress {
    queue: usize,
    submit_seq: u64,
    serial: u32,
    in_seen_at: f64,
    ei_stamped: u32,
    ei_total: u32,
    ei_seen_total: u32,
    ei_at: f64,
    ei_ambiguous: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TrackedQueueProgress {
    submit_seq: u64,
    serial: u32,
    in_seen: bool,
    in_seen_at: f64,
    ei_stamped: u32,
    ei_total: u32,
    ei_seen_total: u32,
    ei_ambiguous: bool,
}

#[derive(Default)]
struct MarkerProgressTracker {
    by_queue: HashMap<usize, TrackedQueueProgress>,
}

impl MarkerProgressTracker {
    fn update(
        &mut self,
        now: f64,
        samples: &[super::submit_markers::QueueProgressSample],
    ) -> Vec<MarkerProgress> {
        let mut active: HashMap<usize, ()> = HashMap::with_capacity(samples.len());
        let mut emitted = Vec::new();
        for &s in samples {
            active.insert(s.queue, ());
            if !s.in_seen {
                self.by_queue.insert(
                    s.queue,
                    TrackedQueueProgress {
                        submit_seq: s.submit_seq,
                        serial: s.serial,
                        in_seen: false,
                        in_seen_at: now,
                        ei_stamped: 0,
                        ei_total: s.ei_total,
                        ei_seen_total: s.ei_seen_total,
                        ei_ambiguous: s.ei_ambiguous,
                    },
                );
                continue;
            }
            let prev = self.by_queue.get(&s.queue).copied();
            let same_started =
                prev.filter(|p| p.submit_seq == s.submit_seq && p.serial == s.serial && p.in_seen);
            match same_started {
                None => {
                    let next = TrackedQueueProgress {
                        submit_seq: s.submit_seq,
                        serial: s.serial,
                        in_seen: true,
                        in_seen_at: now,
                        ei_stamped: s.ei_stamped,
                        ei_total: s.ei_total,
                        ei_seen_total: s.ei_seen_total,
                        ei_ambiguous: s.ei_ambiguous,
                    };
                    self.by_queue.insert(s.queue, next);
                    emitted.push(MarkerProgress {
                        queue: s.queue,
                        submit_seq: s.submit_seq,
                        serial: s.serial,
                        in_seen_at: now,
                        ei_stamped: s.ei_stamped,
                        ei_total: s.ei_total,
                        ei_seen_total: s.ei_seen_total,
                        ei_at: now,
                        ei_ambiguous: s.ei_ambiguous,
                    });
                }
                Some(p) => {
                    if (p.ei_stamped, p.ei_total, p.ei_seen_total, p.ei_ambiguous)
                        != (s.ei_stamped, s.ei_total, s.ei_seen_total, s.ei_ambiguous)
                    {
                        let next = TrackedQueueProgress {
                            submit_seq: s.submit_seq,
                            serial: s.serial,
                            in_seen: true,
                            in_seen_at: p.in_seen_at,
                            ei_stamped: s.ei_stamped,
                            ei_total: s.ei_total,
                            ei_seen_total: s.ei_seen_total,
                            ei_ambiguous: s.ei_ambiguous,
                        };
                        self.by_queue.insert(s.queue, next);
                        emitted.push(MarkerProgress {
                            queue: s.queue,
                            submit_seq: s.submit_seq,
                            serial: s.serial,
                            in_seen_at: p.in_seen_at,
                            ei_stamped: s.ei_stamped,
                            ei_total: s.ei_total,
                            ei_seen_total: s.ei_seen_total,
                            ei_at: now,
                            ei_ambiguous: s.ei_ambiguous,
                        });
                    }
                }
            }
        }
        self.by_queue.retain(|q, _| active.contains_key(q));
        emitted
    }
}

#[derive(Clone)]
struct Event {
    at: f64,
    thread: u32,
    what: What,
}

const _: () = assert!(std::mem::size_of::<Event>() <= 56);

#[derive(Default, Clone)]
struct History {
    last_id: u64,
    live: BTreeMap<u64, Arc<Object>>,
    by_ptr: HashMap<usize, u64>,
    submits: HashMap<usize, u64>,
    events: VecDeque<Event>,
    parts: usize,
}

const DEVICE_QUERY: &str = "GetDeviceRemovedReason";

#[derive(Clone, Copy)]
struct QueueCall {
    name: &'static str,
    queue: usize,
    thread: u32,
    at: f64,
}

#[derive(Clone, Copy)]
struct Removal {
    hr: i32,
    call: &'static str,
    recent_queue_call: Option<QueueCall>,
}

impl Removal {
    fn description(self) -> String {
        let mut text = format!("{} says the device is gone ({:#x})", self.call, self.hr as u32);
        if let Some(q) = self.recent_queue_call {
            let _ = write!(text, ", last recorded queue call was {} on queue {:#x} at {:.3} s (thread {})", q.name, q.queue, q.at, q.thread);
        }
        text
    }
}

static HISTORY: LazyLock<Mutex<History>> = LazyLock::new(Mutex::default);
/// the first code of a removal a call gave, and which call that was
static LOST: OnceLock<Removal> = OnceLock::new();
/// the report is in the log, or nobody waits for it any more
static OVER: AtomicBool = AtomicBool::new(false);
static ENDING: AtomicBool = AtomicBool::new(false);

/// Shutdown will suspend threads that may own the history or fence table locks.
pub(super) fn begin_end() {
    if super::dred::on() || super::submit_markers::on() {
        ENDING.store(true, Ordering::Release);
    }
}

fn history() -> std::sync::MutexGuard<'static, History> {
    HISTORY.lock().unwrap_or_else(|e| e.into_inner())
}

impl History {
    fn removal(&self, hr: i32, call: &'static str) -> Removal {
        // A failed HRESULT identifies its own call. A poll can only give the last recorded void
        // queue call as context, since a removal may become visible after that call returned.
        let recent_queue_call = (call == DEVICE_QUERY).then(|| {
            self.events.iter().rev().find_map(|e| {
                let (name, queue) = match &e.what {
                    What::Submit(q, ..) => ("ExecuteCommandLists", *q),
                    What::Mapped(m) => ("UpdateTileMappings", m.queue),
                    What::Copied(q, ..) => ("CopyTileMappings", *q),
                    _ => return None,
                };
                Some(QueueCall { name, queue, thread: e.thread, at: e.at })
            })
        }).flatten();
        Removal { hr, call, recent_queue_call }
    }

    /// The number of the object at `ptr` (0: not in the list).
    fn id(&self, ptr: *mut std::ffi::c_void) -> u64 {
        self.by_ptr.get(&(ptr as usize)).copied().unwrap_or(0)
    }

    fn add(&mut self, at: f64, thread: u32, what: What) {
        fn parts(e: &What) -> usize {
            match e {
                What::Mapped(m) => m.regions.len() + m.ranges.len(),
                What::Resident(_, ids) => ids.len(),
                _ => 0,
            }
        }
        self.parts += parts(&what);
        self.events.push_back(Event { at, thread, what });
        while self.events.len() > EVENTS || (self.parts > PARTS && self.events.len() > 1) {
            let Some(old) = self.events.pop_front() else { break };
            self.parts -= parts(&old.what);
        }
    }

    fn made(&mut self, mut o: Object) -> u64 {
        self.last_id += 1;
        o.id = self.last_id;
        // a buffer says where its heap is
        if let Some(h) = self.live.get(&o.heap) {
            let va = o.va.load(Ordering::Relaxed);
            if va > o.offset {
                h.va.store(va - o.offset, Ordering::Relaxed);
            }
        }
        let o = Arc::new(o);
        self.live.insert(o.id, Arc::clone(&o));
        self.by_ptr.insert(o.ptr, o.id);
        self.add(o.at, o.thread, What::Made(Arc::clone(&o)));
        o.id
    }

    fn gone(&mut self, id: u64, at: f64, thread: u32, by: &[usize]) {
        let Some(o) = self.live.remove(&id) else { return };
        if self.by_ptr.get(&o.ptr) == Some(&id) {
            self.by_ptr.remove(&o.ptr);
        }
        self.add(at, thread, What::Gone(o, by.into()));
    }

    fn let_go(&mut self, id: u64, at: f64, thread: u32, path: &'static str, by: Arc<[usize]>) {
        self.add(at, thread, What::LetGo(Arc::new(LetGoInfo { id, path, by })));
    }

    fn fate(&self, id: u64) -> Fate {
        if id == 0 || id > self.last_id {
            return Fate::NotKept;
        }
        let mut gone_at: Option<f64> = None;
        let mut let_go: Option<(f64, &'static str)> = None;
        let mut saw_made = false;
        for e in self.events.iter().rev() {
            match &e.what {
                What::Gone(o, _) if o.id == id && gone_at.is_none() => gone_at = Some(e.at),
                What::LetGo(lg) if lg.id == id && let_go.is_none() => let_go = Some((e.at, lg.path)),
                What::Made(o) if o.id == id => {
                    saw_made = true;
                    break;
                }
                _ => {}
            }
        }
        if let Some(o) = self.live.get(&id) {
            match let_go {
                Some((at, path)) => Fate::LetGo { at, path },
                None => Fate::Live { va: o.va.load(Ordering::Relaxed), size: o.size },
            }
        } else if let Some(at) = gone_at {
            let after_let_go = match let_go {
                Some((lg_at, path)) => GoneLetGo::By { at: lg_at, path },
                None if saw_made => GoneLetGo::None,
                None => GoneLetGo::UnknownOlderThanRing,
            };
            Fate::Gone { at, after_let_go }
        } else {
            Fate::NotKept
        }
    }

    fn fate_by_ptr(&self, ptr: usize, at: f64) -> (u64, Fate) {
        if ptr == 0 {
            return (0, Fate::NotKept);
        }
        if let Some(o) = self.by_ptr.get(&ptr).and_then(|id| self.live.get(id)) {
            if o.at <= at {
                return (o.id, self.fate(o.id));
            }
        }
        for e in self.events.iter().rev() {
            let obj = match &e.what {
                What::Made(o) | What::Gone(o, _) if o.ptr == ptr && o.at <= at => Some(o),
                _ => None,
            };
            if let Some(o) = obj {
                return (o.id, self.fate(o.id));
            }
        }
        (0, Fate::NotKept)
    }

    fn covering_va(&self, va: u64) -> Vec<(u64, String, u64, u64, Fate)> {
        if va == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut seen = Vec::new();
        for o in self.live.values() {
            if o.covers(va) {
                let start = o.va.load(Ordering::Relaxed);
                seen.push(o.id);
                out.push((o.id, o.what.clone(), start, o.size, self.fate(o.id)));
                if out.len() >= 4 {
                    return out;
                }
            }
        }
        for e in self.events.iter().rev() {
            if let What::Gone(o, _) = &e.what {
                if o.covers(va) && !seen.contains(&o.id) {
                    let start = o.va.load(Ordering::Relaxed);
                    seen.push(o.id);
                    out.push((o.id, o.what.clone(), start, o.size, self.fate(o.id)));
                    if out.len() >= 4 {
                        break;
                    }
                }
            }
        }
        out
    }

    #[cfg(test)]
    fn submit(&mut self, queue: usize, lists: &[usize], at: f64, thread: u32) {
        self.submit_with_serials(queue, lists, &[], at, thread);
    }

    fn submit_with_serials(&mut self, queue: usize, lists: &[usize], serials: &[u32], at: f64, thread: u32) {
        let n = self.submits.entry(queue).or_default();
        *n += 1;
        let n = *n;
        let paired: Arc<[(usize, u32)]> = lists
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, serials.get(i).copied().unwrap_or(0)))
            .collect();
        self.add(at, thread, What::Submit(queue, n, paired));
    }

    /// What lives or lived at the GPU address `va`, as lines for the log.
    fn near(&self, va: u64, now: f64, frames: &mut impl FnMut(&[usize]) -> String) -> Vec<String> {
        let mut out = Vec::new();
        let here: Vec<&Arc<Object>> = self.live.values().filter(|o| o.covers(va)).collect();
        for o in here.iter().take(8) {
            out.push(format!("there now: {}, {:.3} s old, byte {:#x} of it; made by {}", line(o), now - o.at, va - o.va.load(Ordering::Relaxed), frames(&o.by)));
        }
        let gone = self.events.iter().rev().filter_map(|e| match &e.what {
            What::Gone(o, by) if o.covers(va) => Some((e, o, by)),
            _ => None,
        });
        let mut were = Vec::new();
        for (e, o, by) in gone.take(8) {
            were.push(o);
            out.push(format!("was there: {}, gone for {:.3} s, byte {:#x} of it; made by {}; released on thread {} by {}", line(o), now - e.at, va - o.va.load(Ordering::Relaxed), frames(&o.by), e.thread, frames(by)));
        }
        for o in &here {
            let last = self.events.iter().rev().find_map(|e| match &e.what {
                What::Resident(resident, ids) if ids.iter().any(|&i| i == o.id || (i != 0 && i == o.heap)) => Some((e, *resident)),
                _ => None,
            });
            if let Some((e, false)) = last {
                out.push(format!("#{} or its heap was evicted {:.3} s ago on thread {} and not made resident since", o.id, now - e.at, e.thread));
            }
        }
        // what the tile of a buffer there was mapped to, newest first
        for o in here.iter().copied().chain(were) {
            let Ok(tile) = u32::try_from((va - o.va.load(Ordering::Relaxed)) / TILE) else { continue };
            let maps = self.events.iter().rev().filter_map(|e| match &e.what {
                What::Mapped(m) if m.res == o.id => m.target(tile).map(|t| (e, m, t)),
                _ => None,
            });
            let copied = self.events.iter().rev().find(|e| matches!(e.what, What::Copied(_, dst, ..) if dst == o.id));
            if let Some(e) = copied {
                out.push(format!("mappings of #{} were copied over {:.3} s ago (CopyTileMappings, tiles not followed)", o.id, now - e.at));
            }
            for (e, m, t) in maps.take(4) {
                let to = match t {
                    Target::Unmapped => "unmapped".to_string(),
                    Target::Tile(k) if m.heap == 0 => format!("tile {k} of a heap not in the list (at {:#x})", m.heap_ptr),
                    Target::Tile(k) => format!("tile {k} of heap #{}{}", m.heap, if self.live.contains_key(&m.heap) { "" } else { " (which is gone)" }),
                };
                out.push(format!("tile {tile} of #{}: {to}, {:.3} s ago on queue {:#x}, thread {}", o.id, now - e.at, m.queue, e.thread));
            }
        }
        if out.is_empty() {
            let known = || self.live.values().map(|o| (o.va.load(Ordering::Relaxed), o)).filter(|(v, _)| *v != 0);
            if let Some((v, o)) = known().filter(|(v, _)| *v <= va).max_by_key(|(v, o)| v + o.size) {
                out.push(format!("nothing known there; before it: {} (ends {:#x} bytes before)", line(o), va - (v + o.size)));
            }
            if let Some((v, o)) = known().filter(|(v, _)| *v > va).min_by_key(|(v, _)| *v) {
                out.push(format!("nothing known there; after it: {} (begins {:#x} bytes after)", line(o), v - va));
            }
        }
        out
    }
}

fn line(o: &Object) -> String {
    let mut s = format!("#{} {}", o.id, o.what);
    match o.va.load(Ordering::Relaxed) {
        0 => {}
        va => _ = write!(s, " at GPU {va:#x}..{:#x}", va + o.size),
    }
    if o.heap != 0 {
        _ = write!(s, " in #{} + {:#x}", o.heap, o.offset);
    }
    s
}

/// Code addresses as `module+offset`, each looked up once.
fn describer() -> impl FnMut(&[usize]) -> String {
    let mut known: HashMap<usize, String> = HashMap::new();
    move |by| {
        let mut s = String::new();
        for (i, &a) in by.iter().enumerate() {
            if i > 0 {
                s.push_str(" < ");
            }
            s.push_str(known.entry(a).or_insert_with(|| code_name(a)));
        }
        s
    }
}

/// `addr` as `module+offset`. Windows' modules go by the file mapped there: the loader's own answer
/// needs its lock, and whoever has that can be standing in the driver.
fn code_name(addr: usize) -> String {
    use windows_sys::Win32::System::{Memory::*, ProcessStatus::K32GetMappedFileNameW, Threading::GetCurrentProcess};
    if crate::modules::image_base_for_addr(addr).is_some() {
        return crate::modules::describe_address(addr);
    }
    let mut path = [0u16; 512];
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe {
        if VirtualQuery(addr as *const _, &mut m, size_of_val(&m)) == 0 || m.Type != MEM_IMAGE {
            return format!("{addr:#x}");
        }
        K32GetMappedFileNameW(GetCurrentProcess(), addr as *const _, path.as_mut_ptr(), path.len() as u32)
    };
    let path = String::from_utf16_lossy(&path[..n as usize]);
    let base = m.AllocationBase as usize;
    match path.rsplit('\\').next() {
        Some(name) if !name.is_empty() => format!("{name}+{:#x}", addr - base),
        _ => format!("{base:#x}+{:#x}", addr - base),
    }
}

/// A call gave `hr`: the first one that says the device is gone starts the report (`worker`). The
/// caller may hold any lock, so nothing is written here, not even to the log.
fn note_result(hr: i32, call: &'static str) -> bool {
    // (DXGI_ERROR_DEVICE_REMOVED, _HUNG, _RESET, _DRIVER_INTERNAL_ERROR)
    if !matches!(hr as u32, 0x887a_0005 | 0x887a_0006 | 0x887a_0007 | 0x887a_0020) || LOST.get().is_some() {
        return false;
    }
    super::dred::freeze_after_removal();
    let mut history = history();
    if LOST.get().is_some() {
        return false;
    }
    let removal = history.removal(hr, call);
    history.add(crate::log::uptime(), hooks::thread_id(), What::Failed(call, hr));
    let _ = LOST.set(removal);
    true
}

/// The device was found removed: the list goes to its file before the caller goes on.
pub(super) fn removed(hr: i32) {
    super::dred::freeze_after_removal();
    if super::dred::on() {
        note_result(hr, DEVICE_QUERY);
        let removal = LOST.get().copied().unwrap_or(Removal { hr, call: DEVICE_QUERY, recent_queue_call: None });
        write(&format!("{}; found removed", removal.description()), true);
    }
}

/// The removal's report is written: with `UCL_DRED`, the events since the first list go to
/// `gpu-history-end.txt` too (the first list stays as it was, from before the driver was asked).
pub(super) fn reported() {
    finish_report(&OVER, || {
        if super::dred::on() {
            write_to("gpu-history-end.txt", "the removal's report is written");
        }
    });
}

fn finish_report(over: &AtomicBool, write_end: impl FnOnce()) {
    // (before the report counts as done: whoever waits for it ends the process then)
    write_end();
    over.store(true, Ordering::Release);
}

/// Windows thread ID currently executing `device_removed::write_report` (`0` when none).
static WRITER_TID: AtomicU32 = AtomicU32::new(0);
/// Ensures at most one exiting thread attempts the orphaned-removal fallback report when no watch
/// thread is running.
static ORPHAN_REPORT_CLAIMED: AtomicBool = AtomicBool::new(false);

pub(super) fn set_report_writer(tid: u32) {
    WRITER_TID.store(tid, Ordering::Release);
}

pub(super) fn writer_active() -> bool {
    WRITER_TID.load(Ordering::Acquire) != 0
}

fn is_report_writer() -> bool {
    let tid = WRITER_TID.load(Ordering::Acquire);
    tid != 0 && tid == unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// Whether the calling thread is either `ucl-gpu-watch` or the active removal-report writer.
pub(crate) fn is_watch_or_report_writer() -> bool {
    should_abort_self_wait(super::gpu_watchdog::is_watch_thread(), is_report_writer())
}

/// Marks any pending removal report as finished/aborted and clears the active writer TID so
/// exiting threads waiting in `wait_for_report` unblock immediately instead of waiting `REPORT_WAIT`.
pub(crate) fn abort_report() {
    WRITER_TID.store(0, Ordering::Release);
    OVER.store(true, Ordering::Release);
}

fn should_abort_self_wait(is_watch: bool, is_writer: bool) -> bool {
    is_watch || is_writer
}

/// The report of a removal is still to come: a call gave its code, or the poll of the device stands.
fn report_pending() -> bool {
    !OVER.load(Ordering::Acquire) && (LOST.get().is_some() || poll_stands().is_some())
}

/// Before anything ends the process: with `UCL_DRED`, until the report of a removal that is still to
/// come is written (the driver can take ten minutes), and at least until the watch thread has asked
/// the device once more. The thread that writes the report ends the process itself.
pub fn wait_for_report() {
    if !super::dred::on() || OVER.load(Ordering::Acquire) {
        return;
    }
    // `ucl-gpu-watch` (or the thread currently writing the removal report) can never wait for its
    // own poll or report completion — if it is terminating (e.g. crashed inside DRED), unblock all
    // waiters at once.
    if is_watch_or_report_writer() {
        abort_report();
        return;
    }
    // If no watch thread runs and no writer is active, write any pending removal report once on
    // this thread instead of sleeping for the timeout waiting for a watch thread that is not there.
    if !super::gpu_watchdog::running() && !writer_active() {
        if LOST.get().is_some() {
            if !ORPHAN_REPORT_CLAIMED.swap(true, Ordering::AcqRel) {
                super::real::log_device_removed();
                OVER.store(true, Ordering::Release);
                return;
            }
        } else {
            OVER.store(true, Ordering::Release);
            return;
        }
    }
    wait_until_settled_bounded(
        Instant::now(),
        REPORT_WAIT_NO_WRITER,
        REPORT_WAIT,
        || OVER.load(Ordering::Acquire),
        report_pending,
        writer_active,
        super::gpu_watchdog::poll_age_ms,
    );
    OVER.store(true, Ordering::Release);
}

/// Until `done()` is true, or nothing is `pending` and a poll of the device begun after `start` has
/// come back (`poll_age`: how long ago the last one did; `None`: nobody polls), capped at
/// `writer_limit` while a removal report writer is active and `no_writer_limit` otherwise.
fn wait_until_settled_bounded(
    start: Instant,
    no_writer_limit: Duration,
    writer_limit: Duration,
    done: impl Fn() -> bool,
    pending: impl Fn() -> bool,
    is_writer_active: impl Fn() -> bool,
    poll_age: impl Fn() -> Option<u64>,
) {
    // (the first poll that comes back may have been under way at `start`: polls are 100 ms apart)
    let asked = || poll_age().is_none_or(|age| start.elapsed() >= Duration::from_millis(age + 200));
    loop {
        if done() {
            break;
        }
        let limit = if is_writer_active() { writer_limit } else { no_writer_limit };
        if start.elapsed() >= limit {
            break;
        }
        if !pending() && asked() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Until nothing is `pending` and a poll of the device begun after `start` has come back
/// (`poll_age`: how long ago the last one did; `None`: nobody polls), `limit` at most.
#[cfg(test)]
fn wait_until_settled(start: Instant, limit: Duration, pending: impl Fn() -> bool, poll_age: impl Fn() -> Option<u64>) {
    wait_until_settled_bounded(start, limit, limit, || false, pending, || false, poll_age);
}

/// How long the watch thread's poll of the device has been out, if that is too long.
fn poll_stands() -> Option<u64> {
    super::gpu_watchdog::poll_age_ms().filter(|&ms| ms > POLL_STANDS_MS)
}

fn sample_while_healthy(poll_late: bool, sample: impl FnOnce()) -> bool {
    if LOST.get().is_some() || ENDING.load(Ordering::Acquire) {
        return false;
    }
    if !poll_late {
        sample();
    }
    true
}

/// A memory sample of `memory_trace`'s thread into the history. The history's lock is not waited
/// for (the sampler keeps its pace): a sample that finds it taken is left out of the history only.
pub(super) fn note_memory(now: f64, m: super::memory_trace::Sample) {
    if ENDING.load(Ordering::Acquire) {
        return;
    }
    let mut h = match HISTORY.try_lock() {
        Ok(h) => h,
        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    h.add(now, hooks::thread_id(), What::Memory(Arc::new(m)));
}

/// A fence query can stall independently from the device watch. Keep it off the reporting thread.
fn fence_sampler() {
    let mut marker_progress = MarkerProgressTracker::default();
    while sample_while_healthy(poll_stands().is_some(), || {
        let now = crate::log::uptime();
        fences::sample(now);
        if super::submit_markers::on() {
            let completed = fences::completed_snapshot();
            if let Some(samples) = super::submit_markers::sample_oldest_unfinished(&completed) {
                let changes = marker_progress.update(now, &samples);
                if !changes.is_empty() {
                    let tid = hooks::thread_id();
                    let mut h = history();
                    for ev in changes {
                        h.add(now, tid, What::MarkerProgress(Arc::new(ev)));
                    }
                }
            }
        }
    }) {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Waits for the first sign of a removal, writes the list, then asks for the page fault until the
/// driver gives it. On a thread of its own: whoever asks the device why it was removed stands in
/// the driver until that is back.
fn worker() {
    let mut suspected = false;
    let removal = loop {
        if let Some(&lost) = LOST.get() {
            break lost;
        }
        if !suspected {
            if let Some(ms) = poll_stands() {
                suspected = true;
                write(&format!("the check of the device has not returned for {ms} ms"), false);
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let why = removal.description();
    // (first the file: the question below can stand for ten minutes. A file that cannot be written
    // at all must not keep it from being asked, though)
    for _ in 0..10 {
        if write(&why, true) {
            break;
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    while !super::real::log_page_fault(false) {
        std::thread::sleep(Duration::from_secs(5));
    }
}

/// The list to `gpu-history.txt`; `last`: the removal is certain, so once
/// it is written it stays. Whether it is there.
fn write(why: &str, last: bool) -> bool {
    static WRITTEN: Mutex<bool> = Mutex::new(false);
    let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if *written {
        return true;
    }
    let ok = write_to("gpu-history.txt", why);
    if ok {
        *written = last;
    }
    ok
}

/// The list to `name` beside the log; whether it is there.
fn write_to(name: &str, why: &str) -> bool {
    let Some(dir) = crate::state::boot().map(|b| b.logs_dir()) else { return false };
    let (events, live, parts): (Vec<Event>, Vec<Arc<Object>>, usize) = {
        let h = history();
        (h.events.iter().cloned().collect(), h.live.values().cloned().collect(), h.parts)
    };
    let path = dir.join(name);
    let text = text(why, crate::log::uptime(), &events, &live, &mut describer()) + &fences::text();
    // (a second list takes the first one's place only when it is whole)
    let part = path.with_extension("tmp");
    match std::fs::write(&part, text).and_then(|()| std::fs::rename(&part, &path)) {
        Ok(()) => {
            crate::xlog_error!("{why}: the last {} GPU objects made and gone, tile mappings ({parts} parts) and submits are in {}, with the {} objects there are", events.len(), path.display(), live.len());
            true
        }
        Err(e) => {
            crate::xlog_error!("{why}: {} could not be written: {e}", path.display());
            false
        }
    }
}

fn text(why: &str, now: f64, events: &[Event], live: &[Arc<Object>], frames: &mut impl FnMut(&[usize]) -> String) -> String {
    let mut s = format!("{why}, at {now:.3} s

{} events, oldest first
", events.len());
    for e in events {
        _ = write!(s, "[{:9.3}][{:5}] ", e.at, e.thread);
        _ = match &e.what {
            What::Made(o) => writeln!(s, "made {} | {}", line(o), frames(&o.by)),
            What::LetGo(lg) => writeln!(s, "let go #{} by {} | {}", lg.id, lg.path, frames(&lg.by)),
            What::Gone(o, by) => writeln!(s, "gone {} ({:.3} s old) | {}", line(o), e.at - o.at, frames(by)),
            What::Mapped(m) => writeln!(s, "mapped #{} from heap #{} ({:#x}) on queue {:#x}: (subresource, tile, tiles) {:?} to (flags, tile, tiles) {:?}", m.res, m.heap, m.heap_ptr, m.queue, m.regions, m.ranges),
            What::Copied(q, dst, src, n) => writeln!(s, "mapped #{dst} as #{src} on queue {q:#x}: {n} tiles"),
            What::Resident(resident, ids) => writeln!(s, "{} {ids:?}", if *resident { "made resident" } else { "evicted" }),
            What::Submit(q, n, lists) => {
                if lists.iter().any(|&(_, ser)| ser != 0) {
                    let items: Vec<String> = lists
                        .iter()
                        .map(|&(l, ser)| if ser != 0 { format!("{l:#x} (#{ser})") } else { format!("{l:#x}") })
                        .collect();
                    writeln!(s, "native submit {n} on queue {q:#x}: lists [{}]", items.join(", "))
                } else {
                    let ptrs: Vec<usize> = lists.iter().map(|&(l, _)| l).collect();
                    writeln!(s, "native submit {n} on queue {q:#x}: lists {ptrs:x?}")
                }
            }
            What::Fence(0, true, f, v) => writeln!(s, "signal fence {f:#x} to {v} on the CPU"),
            What::Fence(q, true, f, v) => writeln!(s, "signal fence {f:#x} to {v} on queue {q:#x}"),
            What::Fence(q, false, f, v) => writeln!(s, "wait for fence {f:#x} to reach {v} on queue {q:#x}"),
            What::Failed(call, hr) => writeln!(s, "{call} failed ({:#x})", *hr as u32),
            What::Slow(call, q, ms) => writeln!(s, "{call} on queue {q:#x} returned after {ms} ms"),
            What::MarkerProgress(m) => {
                let trunc = if m.ei_seen_total > m.ei_total {
                    format!(" ({} of {} EIs probed (tail dropped))", m.ei_total, m.ei_seen_total)
                } else {
                    String::new()
                };
                let amb = if m.ei_ambiguous { " (ambiguous)" } else { "" };
                writeln!(
                    s,
                    "queue {:#x} submit #{}: serial #{} IN seen at {:.3} s, EI stamps {}/{} at {:.3} s{trunc}{amb}",
                    m.queue, m.submit_seq, m.serial, m.in_seen_at, m.ei_stamped, m.ei_total, m.ei_at,
                )
            }
            What::Memory(m) => writeln!(s, "{}", m.line()),
        };
    }
    _ = writeln!(s, "
{} objects there are", live.len());
    for o in live {
        _ = writeln!(s, "[{:9.3}][{:5}] {} | {}", o.at, o.thread, line(o), frames(&o.by));
    }
    s
}

/// What is known of the faulting address, for the log.
pub(super) fn near(va: u64) -> Vec<String> {
    if !super::dred::on() {
        return Vec::new();
    }
    // (the code addresses are looked up without the lock)
    let copy = history().clone();
    copy.near(va, crate::log::uptime(), &mut describer())
}

/// The number the list has for the object at `ptr`.
pub(super) fn number(ptr: usize) -> Option<u64> {
    if !super::dred::on() {
        return None;
    }
    history().by_ptr.get(&ptr).copied()
}

/// What is known about any `LetGo` preceding a `Gone` event in the ring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum GoneLetGo {
    By { at: f64, path: &'static str },
    None,
    UnknownOlderThanRing,
}

/// What happened to a tracked GPU object as seen in a report snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Fate {
    Live { va: u64, size: u64 },
    LetGo { at: f64, path: &'static str },
    Gone { at: f64, after_let_go: GoneLetGo },
    NotKept,
}

/// Record that UCL let go of object `#id` on `path` (before its final COM Release runs).
pub(super) fn note_let_go(id: u64, path: &'static str) {
    if !super::dred::on() || id == 0 || ENDING.load(Ordering::Acquire) {
        return;
    }
    let by = hooks::callers_for_event(1);
    history().let_go(id, crate::log::uptime(), hooks::thread_id(), path, by);
}

/// One cloned snapshot of `HISTORY` used across all buffer/VA lookups in a single removal report.
pub(super) struct Snapshot(History);

impl Snapshot {
    pub(super) fn fate(&self, id: u64) -> Fate {
        self.0.fate(id)
    }

    pub(super) fn fate_by_ptr(&self, ptr: usize, at: f64) -> (u64, Fate) {
        self.0.fate_by_ptr(ptr, at)
    }

    pub(super) fn covering_va(&self, va: u64) -> Vec<(u64, String, u64, u64, Fate)> {
        self.0.covering_va(va)
    }
}

/// Clone `HISTORY` once for report-time fate and VA-coverage lookups.
pub(super) fn snapshot() -> Option<Snapshot> {
    if !super::dred::on() {
        return None;
    }
    Some(Snapshot(history().clone()))
}

#[cfg(test)]
mod tests;
