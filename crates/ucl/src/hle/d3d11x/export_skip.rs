//! Follows the inputs of export draws, so that one that would only write once more what is there
//! can be left out.
//!
//! Emulated titles repeat most of their export draws every frame. Such a draw changes nothing but
//! guest memory, and what it writes depends only on the inputs that reach a store. If these are
//! the ones of an earlier run, and what that run left is still in guest memory and in the host
//! view (`memexport::unchanged`), running it again changes nothing.
//!
//! Inputs are compared by content, since the title moves them through rings, and always by the
//! bytes that the host buffer was filled from.
use super::*;
use crate::hle::d3d11x_dxbc::{declared_views, export_inputs, ExportInputs, EXPORT_SLOTS};
use crate::hle::kernelx::process::enter_no_suspend;
use std::cell::Cell;

/// The views whose exports `memexport` follows.
const EXPORT_VIEWS: u64 = 1 << EXPORT_SLOTS[0] | 1 << EXPORT_SLOTS[1];
/// Longest content that is kept for a comparison, and all of them together.
const MAX_CONTENT: usize = 1 << 20;
const CONTENT_BUDGET: usize = 64 << 20;
/// What a content costs besides its bytes, roughly.
const CONTENT_EXTRA: usize = 128;
const MAX_WANTED: usize = 1024;

/// Nothing is kept until this is set.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Numbers of shaders and contents. None is used twice.
static NEXT: AtomicU64 = AtomicU64::new(2);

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
    /// A bit for each view that it declares.
    declared: u64,
    /// For a vertex shader that writes nothing but exports and notes.
    inputs: Option<ExportInputs>,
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
        if !vertex && shader.declared == 0 {
            // SetPrivateData. Without it the draws with this shader run.
            let set: unsafe extern "system" fn(*mut c_void, *const [u32; 4], u32, *const u32) -> HRESULT =
                std::mem::transmute(pc_slot(host, 5));
            set(host, &WRITES_NO_VIEWS, 4, &1u32);
        }
        Some(Arc::new(shader))
    }

    fn check(code: &[u8], vertex: bool) -> Shader {
        let declared = declared_views(code).unwrap_or(!0);
        let inputs = if vertex && declared & EXPORT_VIEWS != 0 { export_inputs(code) } else { None };
        Shader { id: next(), declared, inputs }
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
    /// The host vertex shader, if its draws can be left out.
    vs: Option<(RetainedPc, Arc<Shader>)>,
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
            let usable = checked.filter(|s| s.usable());
            self.vs = usable.map(|s| (RetainedPc::from_raw(unwrap_pc_child(shader)), Arc::clone(s)));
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
