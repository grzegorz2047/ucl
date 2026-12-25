//! Leaves out export draws that would only write once more what is there.
//!
//! Emulated titles repeat most of their export draws every frame. Such a draw changes nothing but
//! guest memory, and what it writes depends only on the inputs that reach a store. If these are
//! the ones of an earlier run, and what that run left is still in guest memory and in the host
//! view (`memexport::unchanged`), running it again changes nothing.
//!
//! Inputs are compared by content, since the title moves them through rings, and always by the
//! bytes that the host buffer was filled from. If anything isn't known, the draw runs.
//!
//! Some shaders also take a note once, and what they write can depend on whether it was taken. All
//! their runs with the same inputs are equal from the second one on (see `Code::notes_once`), so
//! only that one or a later one counts.
use super::*;
use crate::hle::d3d11x_dxbc::{declared_views, export_inputs, ExportInputs, EXPORT_SLOTS};
use crate::hle::kernelx::process::enter_no_suspend;
use std::cell::Cell;

/// The views whose exports `memexport` follows.
const EXPORT_VIEWS: u64 = 1 << EXPORT_SLOTS[0] | 1 << EXPORT_SLOTS[1];
const POINT_LIST: u32 = 1;
/// Longest content that is kept for a comparison, and all of them together.
const MAX_CONTENT: usize = 1 << 20;
const CONTENT_BUDGET: usize = 64 << 20;
/// What a content costs besides its bytes, roughly.
const CONTENT_EXTRA: usize = 128;
const MAX_WANTED: usize = 1024;
/// Limits of a `Store`. A key has at most about 7000 dwords.
const MAX_KEYS: usize = 4096;
const KEY_BUDGET: usize = 2 << 20; // dwords

/// Set once a shader exists whose draws can be left out. Nothing is kept before.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Numbers of shaders, contents and programs. None is used twice.
static NEXT: AtomicU64 = AtomicU64::new(UNBOUND + 1);
/// Stands for an input that isn't bound, so it reads zeros.
const UNBOUND: u64 = 1;

fn next() -> u64 { NEXT.fetch_add(1, Ordering::Relaxed) }
fn active() -> bool { ACTIVE.load(Ordering::Relaxed) }
/// Call it after `enter_no_suspend`.
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

/// `UCL_D3D11_SKIP_EXPORTS=0` runs all draws. Command lists still land the exports whose buffer
/// they can write, which doesn't depend on it.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_D3D11_SKIP_EXPORTS").ok().as_deref() != Some("0"))
}

/// A graphics shader whose code was checked. It goes away with the wrapper.
pub(super) struct Shader {
    id: u64,
    vertex: bool,
    /// A bit for each view that it declares.
    declared: u64,
    /// For a vertex shader that writes nothing but exports and notes.
    inputs: Option<ExportInputs>,
    /// The host shaders that were made from the code. There can be two, which do the same (see
    /// `create_table_shader`). They are held, so no other shader can get their addresses.
    hosts: [OnceLock<RetainedPc>; 2],
}

/// Private data of host pixel shaders that write no views, so that a bound one can be told.
const WRITES_NO_VIEWS: [u32; 4] = [0x6b1d_52c7, 0x4c0e_91a4, 0x35d8_7f9a, 0xe240_6b13];

impl Shader {
    /// `host`: the shader that was made from `code`. `None` if it isn't checked.
    pub(super) unsafe fn new(
        dev: &D3D11DeviceXObj, host: *mut c_void, code: *const c_void, len: usize, vertex: bool,
    ) -> Option<Arc<Shader>> {
        if code.is_null() || dev.abi_v2 != 1 || !enabled() { return None; }
        let shader = Shader::check(std::slice::from_raw_parts(code.cast::<u8>(), len), vertex);
        shader.made(host);
        if shader.usable() && !ACTIVE.swap(true, Ordering::AcqRel) {
            crate::xlog_info!("d3d11x: export draws that would repeat their result are left out");
        }
        Some(Arc::new(shader))
    }

    fn check(code: &[u8], vertex: bool) -> Shader {
        let declared = declared_views(code).unwrap_or(!0);
        let inputs = if vertex && declared & EXPORT_VIEWS != 0 { export_inputs(code) } else { None };
        Shader { id: next(), vertex, declared, inputs, hosts: Default::default() }
    }

    /// Call it for each host shader that is made from the code, before it can be bound.
    pub(super) unsafe fn made(&self, host: *mut c_void) {
        if !self.vertex && self.declared == 0 {
            // SetPrivateData. Without it the draws with this shader run.
            let set: unsafe extern "system" fn(*mut c_void, *const [u32; 4], u32, *const u32) -> HRESULT =
                std::mem::transmute(pc_slot(host, 5));
            set(host, &WRITES_NO_VIEWS, 4, &1u32);
        }
        for place in &self.hosts {
            if place.set(RetainedPc::from_raw(host)).is_ok() { break; }
        }
    }

    fn is_host(&self, host: *mut c_void) -> bool {
        !host.is_null() && self.hosts.iter().any(|h| h.get().is_some_and(|h| h.as_ptr() == host))
    }

    fn usable(&self) -> bool { self.inputs.as_ref().is_some_and(|i| !i.unknown) }
}

/// A bit for each view that the shader behind a wrapper declares, with all of them for one that
/// wasn't checked.
pub(super) unsafe fn declared(shader: *mut c_void) -> u64 {
    if shader.is_null() || !enabled() { return 0; }
    if child_kind_of(shader) != Some(ChildKind::State) { return !0; }
    let child = &*(shader as *const D3D11ChildObj);
    child.views.as_ref().map_or(!0, |s| s.declared)
}

// ---- Contents of the buffers behind raw descriptors

/// A descriptor without the address.
type Shape = [u32; 3];

/// What the buffer of a host view was filled with last.
struct Fill {
    number: u64,
    /// Set if the content could have been kept.
    missed: Option<Shape>,
}

static FILLS: Mutex<Option<HashMap<usize, Fill>>> = Mutex::new(None);

struct Content { number: u64, copy: Arc<[u8]>, used: u64 }

#[derive(Default)]
struct Contents {
    /// By hash and shape: the content that came last.
    map: HashMap<(u64, Shape), Content>,
    bytes: usize,
    clock: u64,
    /// Shapes of buffers that a followed shader has read. Only these are kept.
    wanted: HashSet<Shape>,
}

static CONTENTS: Mutex<Option<Contents>> = Mutex::new(None);

/// New content of a buffer. The same bytes with the same shape get the same number again if they
/// were kept, other ones never do.
pub(super) struct Filling {
    fill: Fill,
    copy: Option<Arc<[u8]>>,
}

impl Filling {
    pub(super) fn unknown() -> Filling { Filling { fill: Fill { number: next(), missed: None }, copy: None } }

    pub(super) fn new(guest: &[u8], hash: u64, words: [u32; 4]) -> Filling {
        if active() && guest.len() <= MAX_CONTENT { Filling::keep(guest, hash, words) } else { Filling::unknown() }
    }

    fn keep(guest: &[u8], hash: u64, words: [u32; 4]) -> Filling {
        let shape = [words[1] & !0xFFF, words[2], words[3]];
        let _no_suspend = enter_no_suspend();
        let wanted = lock(&CONTENTS).as_ref().is_some_and(|c| c.wanted.contains(&shape));
        if !wanted { return Filling { fill: Fill { number: next(), missed: Some(shape) }, copy: None }; }
        let (number, copy) = number_of(guest, hash, shape);
        Filling { fill: Fill { number, missed: None }, copy: Some(copy) }
    }

    /// The bytes to fill the buffer from. The title may change `guest` meanwhile.
    pub(super) fn bytes<'a>(&'a self, guest: &'a [u8]) -> &'a [u8] { self.copy.as_deref().unwrap_or(guest) }

    /// The buffer of the host view `srv` holds it now.
    pub(super) fn done(self, srv: *mut c_void) {
        if active() { self.fill.note(srv); }
    }
}

impl Fill {
    fn note(self, srv: *mut c_void) {
        let _no_suspend = enter_no_suspend();
        lock(&FILLS).get_or_insert_with(HashMap::new).insert(srv as usize, self);
    }
}

/// The number of a content and a copy, which equals `bytes` as they were at some time.
fn number_of(bytes: &[u8], hash: u64, shape: Shape) -> (u64, Arc<[u8]>) {
    let _no_suspend = enter_no_suspend();
    let last = lock(&CONTENTS).get_or_insert_with(Contents::default).find((hash, shape));
    if let Some((number, copy)) = last {
        if *copy == *bytes { return (number, copy); }
    }
    let (number, copy) = (next(), Arc::<[u8]>::from(bytes));
    let old = lock(&CONTENTS).get_or_insert_with(Contents::default).keep((hash, shape), number, Arc::clone(&copy));
    drop(old); // without the lock
    (number, copy)
}

impl Contents {
    fn find(&mut self, key: (u64, Shape)) -> Option<(u64, Arc<[u8]>)> {
        self.clock += 1;
        let c = self.map.get_mut(&key)?;
        c.used = self.clock;
        Some((c.number, Arc::clone(&c.copy)))
    }

    /// Returns what had to go. Beyond the budget that is what was used the longest time ago.
    fn keep(&mut self, key: (u64, Shape), number: u64, copy: Arc<[u8]>) -> Vec<Content> {
        self.clock += 1;
        self.bytes += copy.len() + CONTENT_EXTRA;
        let new = Content { number, copy, used: self.clock };
        let mut old: Vec<Content> = self.map.insert(key, new).into_iter().collect();
        self.bytes -= old.iter().map(|c| c.copy.len() + CONTENT_EXTRA).sum::<usize>();
        if self.bytes > CONTENT_BUDGET {
            let mut ages: Vec<_> = self.map.iter().map(|(k, c)| (c.used, *k)).collect();
            ages.sort_unstable();
            for (_, k) in ages {
                if self.bytes <= CONTENT_BUDGET / 4 * 3 { break; }
                let Some(c) = self.map.remove(&k) else { continue };
                self.bytes -= c.copy.len() + CONTENT_EXTRA;
                old.push(c);
            }
        }
        old
    }
}

/// A followed shader reads a buffer with this shape.
fn want(shape: Shape) {
    let _no_suspend = enter_no_suspend();
    let mut contents = lock(&CONTENTS);
    let wanted = &mut contents.get_or_insert_with(Contents::default).wanted;
    if wanted.len() >= MAX_WANTED { wanted.clear(); }
    wanted.insert(shape);
}

/// Changes when the fills start to be noted, so that every buffer is filled once more then.
pub(super) fn fill_again() -> u64 { u64::from(active()) << 63 }

/// The host view goes away.
pub(super) fn forget_buffer(srv: *mut c_void) {
    if active() { forget_fill(srv); }
}

fn forget_fill(srv: *mut c_void) {
    let _no_suspend = enter_no_suspend();
    let mut fills = lock(&FILLS);
    if let Some(m) = fills.as_mut() { m.remove(&(srv as usize)); }
}

// ---- State of a context

#[derive(Default)]
pub(super) struct State {
    /// By stage (VS, HS, DS, GS, PS): views that the bound shader can write unseen.
    unfollowed: [u64; 5],
    /// The vertex shader, if its draws can be left out.
    vs: Option<Arc<Shader>>,
    /// The last host pixel shader that was seen to write no views.
    ps: Option<RetainedPc>,
    /// Running queries that can count draws, with their wrappers or 0.
    queries: Vec<(usize, usize)>,
    memory: Option<Box<Memory>>,
}

/// What a constant buffer was filled with last.
#[derive(Default)]
struct Constants {
    bytes: Vec<u8>,
    /// As for contents, 0 as long as nobody asked.
    number: Cell<u64>,
}

#[derive(Default)]
struct Memory {
    /// For the vertex shader, by slot and size class.
    constants: [[Constants; 4]; 14],
    /// The host views at u56, u60 and u61 with their buffers (see `memexport::view_buffers`). They
    /// are held, so `views_no` stands for them.
    views: Option<([RetainedPc; 3], Option<[usize; 3]>)>,
    views_no: u32,
    programs: Store<Program>,
    draws: Store<Draw>,
    /// Keys of the current draw.
    program: Vec<u32>,
    draw: Vec<u32>,
    /// The current draw runs, and `draw` has all its inputs.
    pending: bool,
    /// Its first run tells nothing about the next ones (`ExportInputs::noted`).
    noted: bool,
}

/// A shader with the constant buffer rows it uses.
struct Program {
    id: u64,
    /// The guest constant registers that reach an export then. `None` if that isn't found.
    registers: Option<[u128; 2]>,
}

struct Draw {
    /// Result of `memexport::finish`. Empty after a first run that tells nothing.
    left: Vec<(usize, u64)>,
    /// Runs since the last time it was left out.
    runs: u32,
}

/// Values by key. A quarter goes, the ones that weren't used for the longest time, if there are
/// too many or if their keys get too long together.
struct Store<T> {
    map: HashMap<Box<[u32]>, (u64, T)>,
    /// All keys together.
    dwords: usize,
    clock: u64,
}

impl<T> Default for Store<T> {
    fn default() -> Self { Store { map: HashMap::new(), dwords: 0, clock: 0 } }
}

impl<T> Store<T> {
    fn get(&mut self, key: &[u32]) -> Option<&mut T> {
        self.clock += 1;
        let entry = self.map.get_mut(key)?;
        entry.0 = self.clock;
        Some(&mut entry.1)
    }

    fn insert(&mut self, key: &[u32], value: T) {
        while !self.map.is_empty() && (self.map.len() >= MAX_KEYS || self.dwords + key.len() > KEY_BUDGET) {
            let mut ages: Vec<u64> = self.map.values().map(|e| e.0).collect();
            ages.sort_unstable();
            let last = ages[ages.len() / 4];
            self.map.retain(|_, e| e.0 > last);
            self.dwords = self.map.keys().map(|k| k.len()).sum();
        }
        self.clock += 1;
        if self.map.insert(key.into(), (self.clock, value)).is_none() { self.dwords += key.len(); }
    }

    fn remove(&mut self, key: &[u32]) {
        if self.map.remove(key).is_some() { self.dwords -= key.len(); }
    }
}

impl State {
    /// Views that the bound graphics shaders can write without an export.
    pub(super) fn unfollowed(&self) -> u64 { self.unfollowed.iter().fold(0, |a, b| a | b) }

    /// A shader wrapper is about to be bound. `checked`: its `views` if it is one of a shader.
    pub(super) unsafe fn set_shader(
        &mut self, stage: usize, shader: *mut c_void, checked: Option<&Arc<Shader>>,
    ) {
        if stage >= self.unfollowed.len() { return; }
        let declared = match checked {
            Some(s) => s.declared,
            None if shader.is_null() || !enabled() => 0,
            None => !0,
        };
        self.unfollowed[stage] = match checked {
            Some(s) if s.inputs.is_some() => 0,
            // `memexport` follows the views of exports without it too, if it knows the shader.
            Some(_) if stage == 0 && (*(shader as *const D3D11ChildObj)).mem_export != 0 => declared & !EXPORT_VIEWS,
            _ => declared,
        };
        if stage == 0 {
            // Not the host shader: which one that is can change until the draw.
            self.vs = checked.filter(|s| s.usable()).cloned();
        }
    }

    /// Remembers what a constant buffer is about to be filled with: `len` bytes and then zeros up
    /// to `size`. Returns what it has to be filled from, as the title may change `src` meanwhile.
    #[must_use]
    pub(super) unsafe fn keep_constants(
        &mut self, (stage, slot, class): (usize, usize, usize), src: *const u8, len: usize, size: usize,
    ) -> *const u8 {
        if stage != 0 || !active() { return src; }
        let src = std::slice::from_raw_parts(src, len);
        self.memory.get_or_insert_with(Default::default).constants[slot][class].set(src, size).as_ptr()
    }
}

impl Constants {
    /// `src` and then zeros up to `size`.
    fn set(&mut self, src: &[u8], size: usize) -> &[u8] {
        let size = size.max(src.len());
        let same = self.number.get() != 0 && self.bytes.len() == size && {
            let (head, tail) = self.bytes.split_at(src.len());
            head == src && tail.iter().all(|&b| b == 0)
        };
        if !same {
            self.number.set(0);
            self.bytes.clear();
            self.bytes.extend_from_slice(src);
            self.bytes.resize(size, 0);
        }
        &self.bytes
    }

    fn number(&self) -> u64 {
        if self.number.get() == 0 {
            // No descriptor has this shape, since the low bits of its first dword are clear.
            let shape = [!0, self.bytes.len() as u32, !0];
            self.number.set(number_of(&self.bytes, guest_bytes_hash(&self.bytes), shape).0);
        }
        self.number.get()
    }
}

/// The state of an immediate context.
unsafe fn state<'a>(this: *mut c_void) -> Option<&'a mut State> {
    let v2 = this as *mut D3D11ContextXV2Obj;
    ((*v2).abi_v2 == 1 && (*v2).recorder.is_null()).then(|| &mut (*v2).export_skip)
}

/// A software command list binds a shader that declares `views`. `setter` is the host's slot.
pub(super) unsafe fn shader_replayed(this: *mut c_void, setter: usize, views: u64) {
    let Some(state) = state(this) else { return };
    let stage = match setter {
        11 => 0,
        60 => 1,
        64 => 2,
        23 => 3,
        9 => 4,
        _ => return,
    };
    // `memexport` doesn't know this vertex shader.
    state.unfollowed[stage] = views;
    if stage == 0 { state.vs = None; }
}

/// A query is about to begin. A draw that is left out would be missing in most of them. The first
/// followed shader can come while one runs, so this doesn't wait for it.
pub(super) unsafe fn query_begins(this: *mut c_void, wrapper: *mut c_void, query: *mut c_void) {
    if query.is_null() || !enabled() { return; }
    let Some(state) = state(this) else { return };
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut [u32; 2]) = std::mem::transmute(pc_slot(query, 8));
    let mut desc = [u32::MAX; 2];
    get_desc(query, &mut desc);
    if desc[0] == 3 { return; } // D3D11_QUERY_TIMESTAMP_DISJOINT
    let wrapper = if child_kind_of(wrapper).is_some() { wrapper as usize } else { 0 };
    if state.queries.len() >= 64 { counted(&mut state.queries); }
    state.queries.retain(|q| q.0 != query as usize);
    state.queries.push((query as usize, wrapper));
}

pub(super) unsafe fn query_ends(this: *mut c_void, query: *mut c_void) {
    if let Some(state) = state(this) { state.queries.retain(|q| q.0 != query as usize); }
}

/// Forgets queries that the title has released, as they never end. True if one still runs.
fn counted(queries: &mut Vec<(usize, usize)>) -> bool {
    if !queries.is_empty() {
        let _no_suspend = enter_no_suspend();
        queries.retain(|&(_, w)| w == 0 || is_live_child(w as *mut c_void));
    }
    !queries.is_empty()
}

// ---- The draws

unsafe fn bound_shader(inner: *mut c_void, getter: usize) -> RetainedPc {
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void, *mut u32) =
        std::mem::transmute(pc_slot(inner, getter));
    let (mut p, mut classes) = (ptr::null_mut(), 0u32);
    get(inner, &mut p, ptr::null_mut(), &mut classes);
    RetainedPc(p)
}

/// Objects at `N` slots from `start` on, for getters with these arguments.
unsafe fn bound<const N: usize>(inner: *mut c_void, getter: usize, start: u32, count: u32) -> [RetainedPc; N] {
    let get: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, getter));
    let mut out = [ptr::null_mut::<c_void>(); N];
    get(inner, start, count.min(N as u32), out.as_mut_ptr());
    out.map(RetainedPc)
}

/// The draw may change its color or depth targets.
unsafe fn writes_targets(inner: *mut c_void, pixel_shader: bool, colors: &[RetainedPc; 8], depth: &RetainedPc) -> bool {
    if pixel_shader && colors.iter().any(|c| !c.as_ptr().is_null()) {
        // OMGetBlendState
        let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut [f32; 4], *mut u32) =
            std::mem::transmute(pc_slot(inner, 91));
        let (mut blend, mut factor, mut samples) = (RetainedPc(ptr::null_mut()), [0f32; 4], 0u32);
        get(inner, &mut blend.0, &mut factor, &mut samples);
        // D3D11_BLEND_DESC: independent targets at 1, then 8 dwords each with the write mask last
        let mut desc = [0xFu32; 66];
        if !blend.as_ptr().is_null() {
            let get_desc: unsafe extern "system" fn(*mut c_void, *mut [u32; 66]) =
                std::mem::transmute(pc_slot(blend.as_ptr(), 7));
            get_desc(blend.as_ptr(), &mut desc);
        }
        let mask = |i: usize| desc[2 + 8 * if desc[1] != 0 { i } else { 0 } + 7] & 0xF;
        if samples != 0 && colors.iter().enumerate().any(|(i, c)| !c.as_ptr().is_null() && mask(i) != 0) {
            return true;
        }
    }
    if depth.as_ptr().is_null() { return false; }
    // OMGetDepthStencilState
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32) = std::mem::transmute(pc_slot(inner, 92));
    let (mut state, mut stencil_ref) = (RetainedPc(ptr::null_mut()), 0u32);
    get(inner, &mut state.0, &mut stencil_ref);
    if state.as_ptr().is_null() { return true; }
    let get_desc: unsafe extern "system" fn(*mut c_void, *mut [u32; 13]) =
        std::mem::transmute(pc_slot(state.as_ptr(), 7));
    // D3D11_DEPTH_STENCIL_DESC: depth on, write mask, function, stencil on, masks, operations
    let mut desc = [0u32; 13];
    get_desc(state.as_ptr(), &mut desc);
    let stencil = desc[3] != 0 && desc[4] & 0xFF00 != 0 && [5, 6, 7, 9, 10, 11].iter().any(|&i| desc[i] != 1);
    desc[0] != 0 && desc[1] != 0 || stencil
}

/// True if the bound host pixel shader writes no views. `seen`: the last one with that answer. It
/// is held, so no other one can get its address.
unsafe fn writes_no_views(seen: &mut Option<RetainedPc>, pixel: *mut c_void) -> bool {
    if seen.as_ref().is_some_and(|p| p.as_ptr() == pixel) { return true; }
    // GetPrivateData
    let get: unsafe extern "system" fn(*mut c_void, *const [u32; 4], *mut u32, *mut u32) -> HRESULT =
        std::mem::transmute(pc_slot(pixel, 4));
    let (mut size, mut value) = (4u32, 0u32);
    if get(pixel, &WRITES_NO_VIEWS, &mut size, &mut value) != S_OK || (size, value) != (4, 1) { return false; }
    *seen = Some(RetainedPc::from_raw(pixel));
    true
}

fn push_number(key: &mut Vec<u32>, n: u64) { key.extend([n as u32, (n >> 32) as u32]); }

/// Four dwords of a constant buffer.
fn row(bytes: &[u8], row: usize) -> Option<[u32; 4]> {
    let r = bytes.get(row * 16..row * 16 + 16)?;
    Some(std::array::from_fn(|i| u32::from_le_bytes([r[i * 4], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3]])))
}

/// Cheap pre-check for whether `repeats_late` can defer constant uploads on this draw.
pub(super) unsafe fn may_skip(this: *mut c_void, count: u32) -> bool {
    if !active() || count == 0 { return false; }
    let Some(state) = state(this) else { return false };
    let v2 = this as *const D3D11ContextXV2Obj;
    let unfollowed = state.unfollowed();
    let Some(used) = state.vs.as_ref().and_then(|s| s.inputs.as_ref()) else { return false };
    unfollowed == 0 && decode_xbox_v2_topology((*v2).udm_topology) == Some(POINT_LIST)
        && used.cbs >> 14 == 0 && (used.cbs == 0 || (*v2).shader_cb_known[0]) && !counted(&mut state.queries)
}

/// Call it with everything bound for a plain draw. `Ok` if the draw would change nothing, so it
/// must not be issued. Else call `ran` after it. The registers of the vertex shader are returned
/// if they had to be decoded.
pub(super) unsafe fn repeats(
    this: *mut c_void, inner: *mut c_void, count: u32, start: u32,
) -> Result<(), Option<Vec<[u32; 4]>>> {
    let mut registers = None;
    if active() && look(this, inner, [count, start], &mut registers, false) == Some(true) { return Ok(()); }
    Err(registers.map(|(regs, _)| regs))
}

/// As `repeats`, reading guest constants without uploading them first. Returns the peeked
/// registers and their known mask so the caller can detect concurrent edits after `refresh_ctx`.
pub(super) unsafe fn repeats_late(
    this: *mut c_void, inner: *mut c_void, count: u32, start: u32,
) -> Result<(), Option<(Vec<[u32; 4]>, u64)>> {
    let mut registers = None;
    if active() && look(this, inner, [count, start], &mut registers, true) == Some(true) { return Ok(()); }
    Err(registers)
}

/// Drops the pending record from `repeats_late` when the uploaded registers differed.
pub(super) unsafe fn forget_pending(this: *mut c_void) {
    if let Some(m) = state(this).and_then(|s| s.memory.as_deref_mut()) { m.pending = false; }
}

/// `None` if the draw does more than export, or if one of its inputs isn't known.
unsafe fn look(
    this: *mut c_void, inner: *mut c_void, args: [u32; 2], registers: &mut Option<(Vec<[u32; 4]>, u64)>, late: bool,
) -> Option<bool> {
    let state = state(this)?;
    let v2 = this as *const D3D11ContextXV2Obj;
    let unfollowed = state.unfollowed();
    let State { vs, ps, queries, memory, .. } = state;
    if let Some(m) = memory.as_deref_mut() { m.pending = false; }
    let shader = vs.as_ref()?;
    let used = shader.inputs.as_ref()?;
    // The host always has the topology of the title here.
    if args[0] == 0 || unfollowed != 0 || decode_xbox_v2_topology((*v2).udm_topology) != Some(POINT_LIST) {
        return None;
    }
    if used.cbs >> 14 != 0 || used.cbs != 0 && !(*v2).shader_cb_known[0] || counted(queries) { return None; }

    // Command lists bind to the host only, so it has the last word. VSGetShader, PSGetShader
    if !shader.is_host(bound_shader(inner, 76).as_ptr()) { return None; }
    let pixel = bound_shader(inner, 74);
    let pixel_shader = !pixel.as_ptr().is_null();
    if pixel_shader && !writes_no_views(ps, pixel.as_ptr()) { return None; }
    // GSGetShader (stream output needs one too), HSGetShader, DSGetShader
    if [82, 98, 102].iter().any(|&g| !bound_shader(inner, g).as_ptr().is_null()) { return None; }
    let get_predication: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut i32) =
        std::mem::transmute(pc_slot(inner, 86));
    let (mut predicate, mut value) = (RetainedPc(ptr::null_mut()), 0i32);
    get_predication(inner, &mut predicate.0, &mut value);
    if !predicate.as_ptr().is_null() { return None; }

    // OMGetRenderTargetsAndUnorderedAccessViews with u56 to u63
    let get_targets: unsafe extern "system" fn(
        *mut c_void, u32, *mut *mut c_void, *mut *mut c_void, u32, u32, *mut *mut c_void,
    ) = std::mem::transmute(pc_slot(inner, 90));
    let (mut colors, mut uavs) = ([ptr::null_mut::<c_void>(); 8], [ptr::null_mut::<c_void>(); 8]);
    let mut depth = RetainedPc(ptr::null_mut());
    get_targets(inner, 8, colors.as_mut_ptr(), &mut depth.0, 56, 8, uavs.as_mut_ptr());
    let (colors, uavs) = (colors.map(RetainedPc), uavs.map(RetainedPc));
    let [byte, _, _, _, dwords, note, _, _] = uavs;
    let now_bound = [byte, dwords, note];
    if writes_targets(inner, pixel_shader, &colors, &depth) { return None; }

    let Memory { constants, views, views_no, programs, draws, program, draw, pending, noted } =
        &mut **memory.get_or_insert_with(Default::default);
    if !views.as_ref().is_some_and(|(v, _)| v.iter().zip(&now_bound).all(|(a, b)| a.as_ptr() == b.as_ptr())) {
        let bufs = memexport::view_buffers(&now_bound);
        *views = Some((now_bound, bufs));
        *views_no = views_no.wrapping_add(1);
        // The number may come round again.
        if *views_no == 0 { *draws = Store::default(); }
    }
    let bufs = views.as_ref()?.1?;
    if !memexport::views_followed(this, &bufs) { return None; }
    // Without its view the note is never taken, so no run would be like the next one.
    if used.noted && bufs[2] == 0 { return None; }

    let (decoded, known) = if late {
        memexport::current_vertex_registers_late(this, inner)?
    } else {
        memexport::current_vertex_registers(inner)?
    };
    let regs = &registers.insert((decoded, known)).0;
    if regs.len() != 256 { return None; }

    // The constant buffers: `None` if nothing is bound
    let mut cbs: [Option<&Constants>; 14] = [None; 14];
    if used.cbs != 0 {
        let bufs: [RetainedPc; 14] = bound(inner, 72, 0, 14); // VSGetConstantBuffers
        for slot in (0..14usize).filter(|s| used.cbs >> s & 1 != 0) {
            let (buf, size) = (bufs[slot].as_ptr(), (*v2).shader_cb_sizes[0][slot] as usize);
            if buf.is_null() { continue; }
            let class = (0..4usize).find(|&c| (*v2).cb_buckets[0][slot][c] == buf)?;
            let kept = &constants[slot][class];
            if size == 0 || kept.bytes.len() < size { return None; }
            cbs[slot] = Some(kept);
        }
    }
    program.clear();
    push_number(program, shader.id);
    for slot in (0..14usize).filter(|s| used.cbs >> s & 1 != 0) {
        program.push(cbs[slot].map_or(0, |c| c.bytes.len() as u32));
        let Some(cb) = cbs[slot] else { continue };
        if used.cb_rest >> slot & 1 != 0 {
            push_number(program, cb.number());
        } else {
            for r in (0..128usize).filter(|r| used.cb_rows[slot] >> r & 1 != 0) { program.extend(row(&cb.bytes, r)?); }
        }
    }
    let known_program = programs.get(program).map(|p| (p.id, p.registers));
    let (id, needed) = known_program.unwrap_or_else(|| {
        let found = used.registers(&|slot: u32, r: u32| {
            if slot >= 14 || used.cbs >> slot & 1 == 0 { return None; }
            cbs[slot as usize].map_or(Some([0; 4]), |c| row(&c.bytes, r as usize))
        });
        let id = next();
        programs.insert(program, Program { id, registers: found });
        (id, found)
    });
    let needed = needed?;

    draw.clear();
    push_number(draw, id);
    draw.extend([args[0], args[1], *views_no]);
    push_number(draw, memexport::other_writes());
    if used.srvs != 0 && !push_fills(inner, used.srvs, draw) { return None; }
    for (i, reg) in regs.iter().enumerate().filter(|&(i, _)| needed[i >> 7] >> (i & 127) & 1 != 0) {
        if known >> (i / 4) & 1 == 0 { return None; }
        draw.extend(reg);
    }

    let mut same = false;
    if let Some(d) = draws.get(draw) {
        same = memexport::unchanged(this, &mut d.left);
        if same { d.runs = 0; }
    }
    (*pending, *noted) = (!same, used.noted);
    Some(same)
}

/// Adds the numbers of what the vertex shader reads at `slots`. False if one isn't known.
unsafe fn push_fills(inner: *mut c_void, slots: u128, key: &mut Vec<u32>) -> bool {
    let first = slots.trailing_zeros();
    let srvs: [RetainedPc; 128] = bound(inner, 84, first, 128 - slots.leading_zeros() - first); // VSGetShaderResources
    let mut missed = Vec::new();
    let all = {
        let _no_suspend = enter_no_suspend();
        let mut fills = lock(&FILLS);
        (first..128).filter(|s| slots >> s & 1 != 0).all(|slot| {
            let srv = srvs[(slot - first) as usize].as_ptr() as usize;
            if srv == 0 {
                push_number(key, UNBOUND);
                return true;
            }
            let Some(fill) = fills.as_mut().and_then(|f| f.get_mut(&srv)) else { return false };
            missed.extend(fill.missed.take());
            push_number(key, fill.number);
            true
        })
    };
    for shape in missed { want(shape); }
    all
}

/// Remembers the draw that `repeats` has seen last. `left`: result of `memexport::finish`.
pub(super) unsafe fn ran(this: *mut c_void, left: Vec<(usize, u64)>) {
    if !active() { return; }
    if let Some(memory) = state(this).and_then(|s| s.memory.as_deref_mut()) { memory.ran(this, left); }
}

impl Memory {
    unsafe fn ran(&mut self, this: *mut c_void, left: Vec<(usize, u64)>) {
        let Memory { draws, draw, pending, noted, .. } = self;
        if !std::mem::take(pending) { return; }
        if left.is_empty() {
            draws.remove(draw);
        } else if let Some(d) = draws.get(draw) {
            d.runs = d.runs.saturating_add(1);
            // If other draws write the same ranges, only a copy of its own shows what this one leaves.
            let copy = d.runs <= 8 || d.runs.is_power_of_two();
            if !memexport::observe(this, &mut d.left, &left, copy) { d.left = left; }
        } else {
            // The entry says that it ran. If that gets lost, the count starts again.
            draws.insert(draw, Draw { left: if *noted { Vec::new() } else { left }, runs: 0 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_content_keeps_its_number_and_no_other_gets_it() {
        let words = [0x1000, 0x7E57_0123, 64, 7];
        let long: Vec<u8> = (0..300_000u32).map(|i| i as u8).collect();
        let fill = |bytes: &[u8], words| Filling::keep(bytes, guest_bytes_hash(bytes), words);
        // Nothing is kept until a followed shader has read such a buffer.
        let unasked = fill(&long, words);
        assert!(unasked.copy.is_none() && fill(&long, words).fill.number != unasked.fill.number);
        want(unasked.fill.missed.unwrap());
        let first = fill(&long, words);
        // At another address
        let moved = fill(&long, [0x2000, 0x7E57_0124, 64, 7]);
        assert_eq!((moved.fill.number, moved.bytes(&[])), (first.fill.number, &long[..]));
        assert_ne!(fill(&long, [0x1000, 0x7E57_0123, 65, 7]).fill.number, first.fill.number);
        // One byte that the hash of long data misses
        let mut other = long.clone();
        other[1] ^= 1;
        assert_eq!(guest_bytes_hash(&other), guest_bytes_hash(&long));
        let changed = fill(&other, words);
        assert_eq!(changed.bytes(&long), &other[..]);
        assert!(changed.fill.number > first.fill.number);
        // Only the last one is kept for a hash.
        assert!(fill(&long, words).fill.number > changed.fill.number);
    }

    #[test]
    fn the_contents_that_were_not_used_for_long_go_first() {
        let mut c = Contents::default();
        let copy: Arc<[u8]> = vec![0u8; CONTENT_BUDGET / 4 - CONTENT_EXTRA].into();
        for i in 0..4 { assert!(c.keep((i, [0; 3]), i, Arc::clone(&copy)).is_empty()); }
        assert_eq!(c.find((0, [0; 3])).unwrap().0, 0);
        assert_eq!(c.keep((3, [0; 3]), 9, Arc::clone(&copy)).len(), 1);
        assert_eq!(c.bytes, CONTENT_BUDGET);
        let gone: Vec<u64> = c.keep((4, [0; 3]), 4, Arc::clone(&copy)).iter().map(|c| c.number).collect();
        assert_eq!((gone, c.bytes), (vec![1, 2], CONTENT_BUDGET / 4 * 3));
        assert!([0, 3, 4].iter().all(|&i| c.find((i, [0; 3])).is_some()));
    }

    #[test]
    fn a_view_that_goes_away_takes_its_number_along() {
        let srv = 0x7E57_0010 as *mut c_void;
        let number = || lock(&FILLS).as_ref().and_then(|m| m.get(&(srv as usize)).map(|f| f.number));
        Filling::unknown().fill.note(srv);
        let first = number();
        Filling::unknown().fill.note(srv);
        assert!(number() > first && first.is_some());
        forget_fill(srv);
        assert_eq!(number(), None);
    }

    #[test]
    fn a_store_stays_in_its_limits_and_keeps_what_is_in_use() {
        let mut s = Store::default();
        for i in 0..MAX_KEYS as u32 { s.insert(&[i], i); }
        assert_eq!((s.map.len(), s.dwords), (MAX_KEYS, MAX_KEYS));
        assert_eq!(s.get(&[0]), Some(&mut 0));
        s.insert(&[u32::MAX], 7);
        assert!(s.map.len() < MAX_KEYS && s.dwords == s.map.len());
        assert!(s.get(&[0]).is_some() && s.get(&[u32::MAX]).is_some() && s.get(&[1]).is_none());
        // One key can take the place of all others.
        let long = vec![1u32; KEY_BUDGET];
        s.insert(&long, 8);
        assert_eq!((s.map.len(), s.dwords), (1, KEY_BUDGET));
        s.insert(&long, 9);
        s.remove(&[5]);
        assert_eq!((s.get(&long).copied(), s.dwords), (Some(9), KEY_BUDGET));
        s.remove(&long);
        assert_eq!((s.map.len(), s.dwords), (0, 0));
    }

    #[test]
    fn constants_get_the_number_of_their_content() {
        let mut c = Constants::default();
        let (a, b) = ([0x7Eu8; 24], [0x57u8; 24]);
        let mut number = |bytes: &[u8]| {
            let want = [bytes, &[0; 8]].concat();
            assert_eq!(c.set(bytes, 32), want);
            c.number()
        };
        let first = number(&a);
        assert_eq!(number(&a), first);
        let second = number(&b);
        assert_ne!(second, first);
        assert_eq!((number(&a), number(&b)), (first, second));
        // Zeros that belong to the data
        c.set(&[&b[..], &[0; 4]].concat(), 32);
        assert_eq!(c.number(), second);
        c.set(&[&b[..], &[0, 0, 0, 1]].concat(), 32);
        assert_ne!(c.number(), second);
    }

    #[test]
    fn an_unseen_shader_counts_until_it_is_replaced() {
        unsafe {
            let junk = Shader::check(b"junk", false);
            assert!(junk.declared == !0 && !junk.usable());
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1;
            let this = ptr::addr_of_mut!(*ctx).cast::<c_void>();
            let play = |pc_slot, views| {
                let obj = RetainedPc(ptr::null_mut());
                memexport::before_recorded(this, ptr::null_mut(), &RecCmd::SetShader { pc_slot, obj, views });
            };
            play(9, 1 << 60);
            play(11, 1 << 61);
            play(69, 1);
            assert_eq!(ctx.export_skip.unfollowed(), 1 << 60 | 1 << 61);
            play(9, 0);
            v2_record_shader_cb_sizes(this, 0, ptr::null_mut());
            assert_eq!(ctx.export_skip.unfollowed(), 0);
            // Not made by a device that checks shaders
            let mut raw = 0usize;
            let raw = ptr::addr_of_mut!(raw).cast::<c_void>();
            ctx.export_skip.set_shader(4, raw, None);
            assert_eq!((ctx.export_skip.unfollowed(), declared(raw)), (!0, !0));
            ctx.export_skip.set_shader(4, ptr::null_mut(), None);
            ctx.export_skip.set_shader(0, raw, None);
            assert_eq!(ctx.export_skip.unfollowed(), !0);
        }
    }

    #[test]
    fn a_first_run_with_a_note_that_matters_is_not_remembered() {
        for noted in [false, true] {
            let mut m = Memory { noted, draw: vec![1, 2], ..Default::default() };
            let mut run = |left: &[(usize, u64)], pending| {
                m.pending = pending;
                // Without a context nothing is known about older results.
                unsafe { m.ran(ptr::null_mut(), left.to_vec()); }
                let Memory { draws, draw, .. } = &mut m;
                draws.get(draw).map(|d| d.left.clone())
            };
            assert_eq!(run(&[(0, 5)], false), None);
            assert_eq!(run(&[(0, 6)], true), Some(if noted { Vec::new() } else { vec![(0, 6)] }));
            assert_eq!(run(&[(0, 7)], true), Some(vec![(0, 7)]));
            // A run that leaves nothing known starts the count again.
            assert_eq!(run(&[], true), None);
            assert_eq!(run(&[(0, 8)], true), Some(if noted { Vec::new() } else { vec![(0, 8)] }));
        }
    }

    #[test]
    fn a_released_query_does_not_count_any_longer() {
        let mut child = 0usize;
        let wrapper = ptr::addr_of_mut!(child).cast::<c_void>();
        register_live_child(wrapper);
        let mut queries = vec![(16, wrapper as usize)];
        assert!(counted(&mut queries));
        unregister_live_child(wrapper);
        assert!(!counted(&mut queries) && queries.is_empty());
        // Begun in a command list: only its end tells.
        queries.push((32, 0));
        assert!(counted(&mut queries));
    }
}
