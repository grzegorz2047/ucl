//! The counts of an ExecuteIndirect, looked at before the GPU runs them.
//!
//! The counts come from memory the GPU (or an older copy) wrote. Where they are not what the
//! title meant, they can be anything: a float's bits are a billion groups, and a dispatch of a
//! billion groups or a draw of a billion vertices holds the GPU for seconds or until Windows
//! resets the driver (a retail title's world on an RTX 5090: culling passes that ran for 1.4 to
//! 30 s, and an indirect draw that ended in a driver error). So a program of UCL's own reads the
//! counts first and hands them to the ExecuteIndirect through a buffer of UCL's own: zeros where
//! they are out of range. It also writes them where the CPU reads them: the log names the first
//! ones out of range, and the profile (`UCL_GPU_PROFILE=1`) shows what an ExecuteIndirect ran.
//!
//! `UCL_INDIRECT_GUARD=0` turns it off (`=dispatch`: only dispatches are checked);
//! `UCL_INDIRECT_MAX_GROUPS` is the most groups one ExecuteIndirect may run (4 Mi: a 4K target
//! in 8x8 groups has 130 thousand).

use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::{transmute_copy, ManuallyDrop};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, Weak};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::real;

/// ExecuteIndirects whose counts are kept (a ring). A title can submit a recording again seconds
/// later, when its slot has been given to another: then one of the two runs the other's counts
/// (in range, but another program's), so the ring holds minutes of them.
const SLOTS: u32 = 1 << 18;
/// bytes of a slot in `out` and in `seen`: the arguments (5 words at most), in `seen` then 1
const SLOT: u32 = 32;
/// the word of a `seen` slot that says the GPU read it
const SEEN_WORD: u32 = 5;
/// `seen`: how many counts were out of range, how many the title's buffer showed differently, how
/// many of either kind, the first of these, then the slots
const BAD_AT: u32 = 32;
const BAD_SIZE: u32 = 64;
const BAD_KEPT: u32 = 128;
const SEEN_AT: u32 = BAD_AT + BAD_KEPT * BAD_SIZE;

/// vertices (indices) and instances one draw may have, and their product: far above what a
/// frame draws
const MAX_VERTICES: u32 = 1 << 28;
const MAX_INSTANCES: u32 = 1 << 24;

/// `UCL_INDIRECT_GUARD=compare`: what the title's buffer shows is read as well and compared with
/// the memory window (a diagnostic: the two are one memory).
fn compare() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("UCL_INDIRECT_GUARD").is_ok_and(|v| v.trim() == "compare"));
    *ON
}

/// What a command signature of one argument runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Counts {
    /// groups x, y, z
    Dispatch = 0,
    /// vertices, instances, first vertex, first instance
    Draw = 1,
    /// indices, instances, first index, base vertex, first instance
    DrawIndexed = 2,
}

impl Counts {
    /// Bytes the guard shader reads from `args` / `shown` (`program()`).
    const fn read_bytes(self) -> u64 {
        match self {
            Self::Dispatch => 12,
            Self::Draw => 16,
            Self::DrawIndexed => 20,
        }
    }
}

fn on(kind: Counts) -> bool {
    static MODE: LazyLock<u32> = LazyLock::new(|| match std::env::var("UCL_INDIRECT_GUARD").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("dispatch") => 1,
        _ => 2,
    });
    *MODE == 2 || (*MODE == 1 && kind == Counts::Dispatch)
}

/// The groups in all a dispatch whose counts UCL has to check, fold or clamp may have
/// (`UCL_INDIRECT_MAX_GROUPS`, 2^22 unless set).
pub(super) fn max_groups() -> u32 {
    static MAX: LazyLock<u32> = LazyLock::new(|| std::env::var("UCL_INDIRECT_MAX_GROUPS").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(1 << 22));
    *MAX
}

/// command signatures of one dispatch or draw and nothing else (its counts come first)
static PLAIN: super::sharded::Sharded<Counts> = super::sharded::Sharded::new();

/// A command signature was made from arguments of the types `types` (at each creation: one at a
/// freed one's address does not keep what that was).
pub(super) fn note_signature(sig: usize, types: &[i32]) {
    let counts = match types {
        [t] if *t == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 => Some(Counts::Dispatch),
        [t] if *t == D3D12_INDIRECT_ARGUMENT_TYPE_DRAW.0 => Some(Counts::Draw),
        [t] if *t == D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED.0 => Some(Counts::DrawIndexed),
        _ => None,
    };
    match counts {
        Some(c) => {
            PLAIN.insert(sig, c);
        }
        None => {
            PLAIN.remove(sig);
        }
    }
}

/// Whether `sig` is a signature of one dispatch and nothing else (its group counts first).
pub(super) fn plain_dispatch(sig: usize) -> bool {
    PLAIN.get(sig) == Some(Counts::Dispatch)
}

pub(super) const fn guard_config() -> super::builtin_shaders::IndirectGuardConfig {
    super::builtin_shaders::IndirectGuardConfig {
        slot_bytes: SLOT,
        bad_at: BAD_AT,
        bad_size: BAD_SIZE,
        bad_kept: BAD_KEPT,
        seen_at: SEEN_AT,
        max_vertices: MAX_VERTICES,
        max_instances: MAX_INSTANCES,
    }
}

pub(super) fn program() -> String {
    format!(
        r#"
cbuffer C : register(b0) {{ uint max_groups, slot, id_lo, id_hi, at_lo, at_hi, kind; }};
RWByteAddressBuffer args : register(u0);
RWByteAddressBuffer outp : register(u1);
RWByteAddressBuffer seen : register(u2);
// the same memory as the title's buffer shows it
RWByteAddressBuffer shown : register(u3);
[numthreads(1, 1, 1)]
void main() {{
    // (what lies behind the arguments may be no memory at all)
    uint4 a = uint4(args.Load3(0u), 0u);
    uint4 b = uint4(shown.Load3(0u), 0u);
    uint a4 = 0u;
    uint b4 = 0u;
    [branch] if (kind != 0u) {{ a.w = args.Load(12u); b.w = shown.Load(12u); }}
    [branch] if (kind == 2u) {{ a4 = args.Load(16u); b4 = shown.Load(16u); }}
    // (as floats: the product of the counts does not fit 32 bits; a count of 0 runs nothing)
    bool ok;
    if (kind == 0u)
        ok = a.x == 0u || a.y == 0u || a.z == 0u || (a.x <= max_groups && a.y <= 65535u && a.z <= 65535u && (float)a.x * (float)a.y * (float)a.z <= (float)max_groups);
    else
        ok = a.x == 0u || a.y == 0u || (a.x <= {MAX_VERTICES}u && a.y <= {MAX_INSTANCES}u && (float)a.x * (float)a.y <= (float){MAX_VERTICES}u);
    uint at = slot * {SLOT}u;
    outp.Store4(at, ok ? a : uint4(0u, 0u, 0u, 0u));
    outp.Store(at + 16u, ok ? a4 : 0u);
    seen.Store4({SEEN_AT}u + at, a);
    seen.Store2({SEEN_AT}u + at + 16u, uint2(a4, 1u));
    bool differs = any(a != b) || a4 != b4;
    if (differs) {{
        uint m;
        seen.InterlockedAdd(4u, 1u, m);
    }}
    if (!ok) {{
        uint m;
        seen.InterlockedAdd(0u, 1u, m);
    }}
    if (!ok || differs) {{
        uint n;
        seen.InterlockedAdd(8u, 1u, n);
        if (n < {BAD_KEPT}u) {{
            uint r = {BAD_AT}u + n * {BAD_SIZE}u;
            seen.Store4(r, a);
            seen.Store4(r + 16u, uint4(id_lo, id_hi, at_lo, at_hi));
            seen.Store4(r + 32u, b);
            // (the last word says that the record is there)
            seen.Store4(r + 48u, uint4(kind, (differs ? 1u : 0u) | (ok ? 0u : 2u), slot, 1u));
        }}
    }}
}}
"#
    )
}

struct Guard {
    dev: usize,
    rs: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// the arguments the ExecuteIndirects read: COMMON between its uses
    out: ID3D12Resource,
    out_va: u64,
    /// what the GPU found, on the CPU
    _seen: ID3D12Resource,
    seen_va: u64,
    seen_at: usize,
    next: AtomicU32,
}

// SAFETY: the mapping lives as long as `_seen`; D3D12 objects are free-threaded.
unsafe impl Send for Guard {}
unsafe impl Sync for Guard {}

impl Guard {
    fn word(&self, byte: u32) -> &AtomicU32 {
        unsafe { &*((self.seen_at + byte as usize) as *const AtomicU32) }
    }
}

trait HasDevice {
    fn dev_raw(&self) -> usize;
}

impl HasDevice for Guard {
    #[inline]
    fn dev_raw(&self) -> usize {
        self.dev
    }
}

const GUARD_CACHE_SLOTS: usize = 4;

struct GuardTlsCache<G> {
    entries: [Option<(usize, u64, Weak<G>)>; GUARD_CACHE_SLOTS],
    next: usize,
}

impl<G: HasDevice> GuardTlsCache<G> {
    const fn new() -> Self {
        Self { entries: [const { None }; GUARD_CACHE_SLOTS], next: 0 }
    }

    #[inline]
    fn get(&mut self, list_raw: usize, gen: u64, expected_dev: usize) -> Option<Arc<G>> {
        for slot in &mut self.entries {
            let Some((cached_list, cached_gen, weak)) = slot else { continue };
            if *cached_list != list_raw {
                continue;
            }
            if *cached_gen == gen {
                if let Some(g) = weak.upgrade().filter(|g| g.dev_raw() == expected_dev) {
                    return Some(g);
                }
            }
            *slot = None;
            return None;
        }
        None
    }

    fn insert(&mut self, list_raw: usize, gen: u64, g: &Arc<G>) {
        if let Some(slot) = self.entries.iter_mut().find(|s| s.as_ref().is_some_and(|(k, _, _)| *k == list_raw)) {
            *slot = Some((list_raw, gen, Arc::downgrade(g)));
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|s| s.is_none()) {
            *slot = Some((list_raw, gen, Arc::downgrade(g)));
            return;
        }
        self.entries[self.next] = Some((list_raw, gen, Arc::downgrade(g)));
        self.next = (self.next + 1) % GUARD_CACHE_SLOTS;
    }
}

/// Active guard store with an `RwLock`, atomic active-device tag, sharded adopted-list -> device
/// map, and monotonic eviction generation so hot-path `guard_of` skips both `ID3D12CommandList::GetDevice`
/// and the global lock while staying ABA-safe and multi-device-safe.
struct GuardStore<G> {
    guard: RwLock<Option<Arc<G>>>,
    guard_dev: AtomicUsize,
    list_dev: super::sharded::Sharded<usize>,
    list_dev_active: AtomicBool,
    forget_gen: AtomicU64,
    failed: AtomicU32,
}

impl<G: HasDevice> GuardStore<G> {
    const fn new() -> Self {
        Self {
            guard: RwLock::new(None),
            guard_dev: AtomicUsize::new(0),
            list_dev: super::sharded::Sharded::new(),
            list_dev_active: AtomicBool::new(false),
            forget_gen: AtomicU64::new(0),
            failed: AtomicU32::new(0),
        }
    }

    #[inline]
    fn current(&self) -> Option<Arc<G>> {
        self.guard.read().unwrap().clone()
    }

    #[cfg(test)]
    fn lock(&self) -> std::sync::LockResult<std::sync::RwLockReadGuard<'_, Option<Arc<G>>>> {
        self.guard.read()
    }

    fn forget_list(&self, list_raw: usize) {
        if list_raw == 0 || !self.list_dev_active.load(Ordering::SeqCst) {
            return;
        }
        self.list_dev.remove_and(list_raw, |_| {
            self.forget_gen.fetch_add(1, Ordering::AcqRel);
        });
    }

    fn resolve_with<D>(
        &self,
        list_raw: usize,
        adopted: bool,
        tls: &mut GuardTlsCache<G>,
        get_device: impl FnOnce() -> Option<(usize, D)>,
        make_guard: impl FnOnce(&D) -> Result<G, String>,
        on_error: impl FnOnce(&str),
    ) -> Option<Arc<G>> {
        if self.failed.load(Ordering::Relaxed) != 0 {
            return None;
        }
        let gen = self.forget_gen.load(Ordering::Acquire);
        let active_dev = self.guard_dev.load(Ordering::Acquire);
        if active_dev != 0 && list_raw != 0 {
            if let Some(g) = tls.get(list_raw, gen, active_dev) {
                return Some(g);
            }
            if self.list_dev_active.load(Ordering::Acquire) && self.list_dev.get(list_raw) == Some(active_dev) {
                let cached = self
                    .guard
                    .read()
                    .unwrap()
                    .as_ref()
                    .filter(|g| g.dev_raw() == active_dev)
                    .cloned();
                if let Some(g) = cached {
                    if self.forget_gen.load(Ordering::Acquire) == gen {
                        tls.insert(list_raw, gen, &g);
                    }
                    return Some(g);
                }
            }
        }
        let (dev_raw, dev) = get_device()?;
        // Release the read guard before acquiring the write guard in the `None` branch (an inline
        // `if let Some(_) = self.guard.read()...` extends the read guard temporary across `else`).
        let existing = self
            .guard
            .read()
            .unwrap()
            .as_ref()
            .filter(|g| g.dev_raw() == dev_raw)
            .cloned();
        let g = if let Some(existing) = existing {
            existing
        } else {
            let mut slot = self.guard.write().unwrap();
            if let Some(existing) = slot.as_ref().filter(|g| g.dev_raw() == dev_raw).cloned() {
                existing
            } else {
                match make_guard(&dev) {
                    Ok(n) => {
                        let n = Arc::new(n);
                        *slot = Some(n.clone());
                        self.guard_dev.store(dev_raw, Ordering::Release);
                        n
                    }
                    Err(e) => {
                        self.failed.store(1, Ordering::Relaxed);
                        on_error(&e);
                        return None;
                    }
                }
            }
        };
        if adopted && list_raw != 0 {
            if !self.list_dev_active.load(Ordering::Acquire) {
                self.list_dev_active.store(true, Ordering::SeqCst);
            }
            if self.list_dev.insert_if(list_raw, dev_raw, |_| self.forget_gen.load(Ordering::Acquire) == gen) {
                tls.insert(list_raw, gen, &g);
            }
        }
        Some(g)
    }
}

static GUARD: GuardStore<Guard> = GuardStore::new();

thread_local! {
    static GUARD_TLS: RefCell<GuardTlsCache<Guard>> = const { RefCell::new(GuardTlsCache::new()) };
}

/// Evict any cached command-list -> device association when an adopted command list is created or
/// released (`real::adopt` / `real::forget_command_list`).
pub(super) fn forget_list(list_raw: usize) {
    GUARD.forget_list(list_raw);
}

/// The device's guard, made on first use; None: not possible (logged once)
unsafe fn guard_of(list: &ID3D12GraphicsCommandList) -> Option<Arc<Guard>> {
    let list_raw = list.as_raw() as usize;
    let adopted = real::is_adopted_known_readable(list.as_raw());
    GUARD_TLS.with(|tls| {
        let mut tls = tls.borrow_mut();
        GUARD.resolve_with(
            list_raw,
            adopted,
            &mut tls,
            || {
                let mut dev: Option<ID3D12Device> = None;
                list.GetDevice(&mut dev).ok()?;
                let dev = dev?;
                Some((dev.as_raw() as usize, dev))
            },
            |dev| super::title_textures::own_work(|| make(dev)),
            |e| crate::xlog_warn!("D3D12.X: ExecuteIndirect: the counts are not checked ({e})"),
        )
    })
}

unsafe fn make(dev: &ID3D12Device) -> Result<Guard, String> {
    use super::builtin_shaders;
    let cs = if builtin_shaders::use_for_device(dev) {
        builtin_shaders::indirect_guard_cs(guard_config())
            .map_err(|e| format!("built-in indirect guard shader: {e}"))?
    } else {
        real::compile(&program(), "cs_5_0")
    };
    if cs.is_empty() {
        return Err("its program does not compile".into());
    }
    let root = |ty, anonymous| D3D12_ROOT_PARAMETER { ParameterType: ty, Anonymous: anonymous, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
    let uav = |k| root(D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: k, RegisterSpace: 0 } });
    let params = [
        root(D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 7 } }),
        uav(0),
        uav(1),
        uav(2),
        uav(3),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
    let blob = blob.ok_or("root signature")?;
    let rs: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize())).map_err(|e| format!("CreateRootSignature: {e}"))?;
    let code = D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() };
    let pso: ID3D12PipelineState = dev
        .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: code, ..Default::default() })
        .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
    let buffer = |heap: D3D12_HEAP_PROPERTIES, width: u64| -> Result<ID3D12Resource, String> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).map_err(|e| format!("a buffer of {width} bytes: {e}"))?;
        r.ok_or_else(|| "a buffer".into())
    };
    let out = buffer(D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, SLOTS as u64 * SLOT as u64)?;
    let cpu = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
    let bytes = SEEN_AT as u64 + SLOTS as u64 * SLOT as u64;
    let seen = buffer(cpu, bytes)?;
    let mut p = std::ptr::null_mut();
    seen.Map(0, None, Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
    std::ptr::write_bytes(p.cast::<u8>(), 0, bytes as usize);
    Ok(Guard {
        dev: dev.as_raw() as usize,
        out_va: out.GetGPUVirtualAddress(),
        seen_va: seen.GetGPUVirtualAddress(),
        seen_at: p as usize,
        rs,
        pso,
        out,
        _seen: seen,
        next: AtomicU32::new(0),
    })
}

/// bytes of an argument record the program reads (`check`)
const COUNT_BYTES: usize = 5 * 4;

/// The GPU address of the arguments at UMA address `t` through their memory window, when all
/// `COUNT_BYTES` of them are in one window. The program reads them through a root UAV, which
/// has no bounds: a record across a view window's end would be read past that window's buffer
/// (the view windows are separate 4 GiB resources). None: the caller reads the title's buffer.
fn counts_va(t: usize) -> Option<u64> {
    counts_va_in(t, |p, n| real::uma_window_buffer_gpu(p, n).is_some(), real::uma_va_of)
}

/// `counts_va` with the window lookups given: whether `n` bytes at an address are in one
/// window, and an address's GPU address.
fn counts_va_in(t: usize, in_one_window: impl Fn(usize, usize) -> bool, va_of: impl Fn(usize) -> Option<u64>) -> Option<u64> {
    in_one_window(t, COUNT_BYTES).then(|| va_of(t)).flatten()
}

/// Console address of the arguments in unified memory when `args` is a console buffer (`args_off`
/// is the PC buffer offset, which includes `delta = real::buffer_delta(args)`).
fn title_address(console: Option<(usize, usize)>, delta: u64, args_off: u64) -> Option<usize> {
    let (base, _) = console?;
    let guest_off = args_off.checked_sub(delta)?;
    base.checked_add(usize::try_from(guest_off).ok()?)
}

/// Resolve `(slot1_va, slot4_va)` for the guard compute shader from the resource's native PC GPU
/// VA, the PC buffer offset `args_off`, its lazy native buffer width, the shader read width
/// (`12`/`16`/`20`), the optional window-backed `counts_va`, and `compare`.
/// Never binds a console address or an out-of-range native input: if no valid aligned native PC VA
/// exists, or if a selected native input (fallback or compare-mode slot 4) exceeds `native_width`,
/// returns `None` so the caller runs `ExecuteIndirect` unguarded.
fn guard_vas(
    native_va: Option<u64>,
    args_off: u64,
    native_width: impl FnOnce() -> Option<u64>,
    read_bytes: u64,
    counts_va: Option<u64>,
    compare: bool,
) -> Option<(u64, u64)> {
    let shown = native_va
        .filter(|&v| v != 0)
        .and_then(|v| v.checked_add(args_off))
        .filter(|&v| v % 4 == 0)?;
    let window_va = counts_va.filter(|&v| v != 0 && v % 4 == 0);
    if window_va.is_none() || compare {
        let width = native_width()?;
        if args_off.checked_add(read_bytes).is_none_or(|end| end > width) {
            return None;
        }
    }
    let va = window_va.unwrap_or(shown);
    let slot4 = if compare { shown } else { va };
    Some((va, slot4))
}

/// Resolve `(slot1_va, slot4_va)` from the title's `ID3D12Resource` pointer (`res`), rejecting
/// zero base VA, addition overflow, misalignment, and out-of-range buffer reads on fallback or
/// compare mode. Note: resource slot 11 (`res_gpu_va_x`) is installed via `guard::make_split`, so
/// UCL callers already reach the native PC `GetGPUVirtualAddress` arm without `is_adopted`.
unsafe fn resolve_guard_vas(
    res: *mut c_void,
    args_off: u64,
    read_bytes: u64,
    counts: Option<u64>,
    compare_on: bool,
    mut on_past_end: impl FnMut(u64, u64),
) -> Option<(u64, u64)> {
    let r = ID3D12Resource::from_raw_borrowed(&res)?;
    let base_va = r.GetGPUVirtualAddress();
    let native_va = (base_va != 0).then_some(base_va);
    let native_width = || {
        let d = r.GetDesc();
        if d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            return None;
        }
        if args_off.checked_add(read_bytes).is_none_or(|end| end > d.Width) {
            on_past_end(base_va.saturating_add(args_off), d.Width);
        }
        Some(d.Width)
    };
    guard_vas(native_va, args_off, native_width, read_bytes, counts, compare_on)
}

/// An ExecuteIndirect whose counts UCL's program reads: what it runs instead of the title's.
pub(super) struct Checked {
    guard: Arc<Guard>,
    pub(super) slot: u32,
}

/// Barrier plan for `indirect_guard::check` before its compute shader reads the argument record
/// at `[title, title + COUNT_BYTES)`. Because `check` requires `max == 1 && count_buf == 0`, the
/// guard reads strictly that single range (via `counts_va(title)` inside the UMA window buffer
/// `win` when `!compare_on && counts_va.is_some()`). Any overlap with a placed VRAM resource or
/// another console buffer, or any non-UMA/compare/disabled case, falls back to global `UAV(NULL)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectGuardBarrier {
    Global,
    Scoped { win: usize, extra_args: Option<usize> },
}

#[allow(clippy::too_many_arguments)]
fn plan_indirect_guard_barrier(
    enabled: bool,
    compare_on: bool,
    counts_va: Option<u64>,
    win_raw: Option<usize>,
    args_raw: usize,
    args_has_uav: bool,
    overlaps_placement: bool,
    overlaps_other_buf: bool,
) -> IndirectGuardBarrier {
    if !enabled || compare_on || counts_va.is_none() || overlaps_placement || overlaps_other_buf {
        return IndirectGuardBarrier::Global;
    }
    let Some(win) = win_raw.filter(|&w| w != 0) else {
        return IndirectGuardBarrier::Global;
    };
    let extra_args = (win != args_raw && args_has_uav && args_raw != 0).then_some(args_raw);
    IndirectGuardBarrier::Scoped { win, extra_args }
}

/// Emit the pre-guard synchronization barrier before `indirect_guard`'s compute shader reads
/// `[title, title + COUNT_BYTES)` via `counts_va` (`win_res`) or `args`.
///
/// Under `UCL_ENHANCED_BARRIERS=1` (`!dred_ei()`):
/// - When `scoped` returns `Some((win_res, extra_args))`, `extra_args.is_none()`, `win_res` is a
///   verified non-console `COMMON` UAV buffer, and `list` has NO pending direct write targeting
///   `args_raw` (`!list_x::has_pending_direct_console_buf_write_to(list, args_raw)`), emits a
///   scoped `D3D12_BUFFER_BARRIER(&win_res, pre_indirect_buffer_params(direct))` covering all
///   shader, `EMIT_RT_POSTBUILD`, `CLEAR_UAV`, and `COPY_DEST` producers targeting `win_res`
///   without requiring `win_raw == args_raw`.
/// - Whenever `args_raw` has a pending direct console-buffer write (`CopyBufferRegion`,
///   `CopyResource`, `ResolveQueryData`, `ClearUnorderedAccessView*`, etc.) or
///   `extra_args.is_some()` (an `ALLOW_UNORDERED_ACCESS` distinct console buffer), fails closed
///   to `emit_pre_indirect_helper_barrier` (`D3D12_GLOBAL_BARRIER` covering `ALL_SHADING |
///   CLEAR_UAV | COPY | EMIT_RT_POSTBUILD -> COMPUTE_SHADING`, `UAV | COPY_DEST -> UAV | SRV`)
///   without touching `RENDER_TARGET`/`DEPTH_STENCIL` or mixing enhanced barriers on `args`.
/// - Falls back cleanly to legacy `ResourceBarrier` (requiring `win_raw == args_raw &&
///   extra_args.is_none()`) when Enhanced Barriers are disabled, `UCL_DRED_EI=1`, or unsupported.
unsafe fn emit_guard_pre_barrier(
    list: *mut c_void,
    l: &ID3D12GraphicsCommandList,
    args_raw: usize,
    scoped: Option<(ID3D12Resource, Option<ID3D12Resource>)>,
) {
    if let Some((win_res, extra_args)) = scoped {
        let win_raw = win_res.as_raw() as usize;
        let same_unaliased_res = extra_args.is_none() && win_raw == args_raw;
        let no_pending_direct_write =
            !super::list_x::has_pending_direct_console_buf_write_to(list, args_raw);
        if super::list_x::enhanced_barriers::enabled() && !super::dred::dred_ei() {
            if same_unaliased_res
                && no_pending_direct_write
                && real::console_buffer(win_raw).is_none()
                && super::list_x::enhanced_barriers::is_verified_uav_buffer_resource(&win_res)
            {
                let direct = super::list_x::enhanced_barriers::is_direct_list(l);
                let params =
                    super::list_x::enhanced_barriers::pre_indirect_buffer_params(direct);
                if super::list_x::enhanced_barriers::emit_buffer_barriers(
                    list,
                    &[(&win_res, params)],
                ) {
                    super::barrier_stats::note_uav_scoped_two_pass();
                    super::barrier_stats::note_uav_null_elided_scoped(1);
                    return;
                }
            } else if super::list_x::enhanced_barriers::emit_pre_indirect_helper_barrier(list) {
                return;
            }
        }
        // Legacy fallback when Enhanced Barriers are disabled, `UCL_DRED_EI=1`, or unsupported:
        // ONLY emit scoped legacy `UAV(Some(win_res))` when `win_raw == args_raw`,
        // `extra_args.is_none()`, AND there is no pending direct console-buffer write (such as
        // `CopyBufferRegion`/`CopyResource`/`ResolveQueryData` or bundle/overflow marker) on `list`.
        // Otherwise fail closed to legacy global `UAV(None)` so prior non-UAV writes are ordered
        // before the guard compute shader reads `win_res`.
        if same_unaliased_res && no_pending_direct_write {
            super::barrier_stats::note_uav_scoped_two_pass();
            super::barrier_stats::note_uav_null_elided_scoped(1);
            super::barrier_stats::note_pc_barrier_batch(0, 0);
            let mut b0 = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: ManuallyDrop::new(Some(win_res)),
                    }),
                },
            };
            l.ResourceBarrier(&[std::ptr::read(&b0)]);
            ManuallyDrop::drop(&mut (*b0.Anonymous.UAV).pResource);
            return;
        }
        drop(win_res);
        drop(extra_args);
        let written = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(None),
                }),
            },
        };
        super::barrier_stats::note_uav_null(super::barrier_stats::UavNullOrigin::GuardClamp);
        super::barrier_stats::note_pc_barrier_batch(0, 0);
        l.ResourceBarrier(&[written]);
    } else if !super::list_x::enhanced_barriers::emit_pre_indirect_helper_barrier(list) {
        let written = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(None),
                }),
            },
        };
        super::barrier_stats::note_uav_null(super::barrier_stats::UavNullOrigin::GuardClamp);
        super::barrier_stats::note_pc_barrier_batch(0, 0);
        l.ResourceBarrier(&[written]);
    }
}

/// Record the check of an ExecuteIndirect's counts (`args` + `args_off`, the PC buffer and the
/// offset in it) on `list`; None: not one this checks, it runs as it is. Binds a compute root
/// signature and a pipeline: the caller binds the dispatch's or draw's after it.
pub(super) unsafe fn check(list: *mut c_void, pso: usize, sig: usize, max: u32, args: usize, args_off: u64, count_buf: usize) -> Option<Checked> {
    if max != 1 || count_buf != 0 {
        return None;
    }
    let kind = PLAIN.get(sig)?;
    if !on(kind) {
        return None;
    }
    let ty = super::list_x::tracked_list_type(list)?;
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return None;
    }
    let l = ID3D12GraphicsCommandList::from_raw_borrowed(&list)?;
    let res = args as *mut c_void;
    if res.is_null() || args_off % 4 != 0 {
        return None;
    }
    // The memory window is what the title's shaders write: the counts are read there. (The
    // title's buffer is a resource of its own over the same video memory.)
    let delta = real::buffer_delta(args);
    let title = title_address(real::console_buffer(args), delta, args_off);
    // (in a GPU view: its window, which has the arguments once their tiles are asked for; the
    // program reads them on the GPU only)
    if let Some(t) = title {
        super::bind::want_view(super::gpu_view_demand::Path::MemoryOp, t as u64, COUNT_BYTES as u64);
    }
    let counts = title.and_then(counts_va);
    let compare_on = compare();
    let read_bytes = kind.read_bytes();
    // Validate the native PC GPU VA (`GetGPUVirtualAddress` already hits the PC arm of slot 11's
    // `make_split` for UCL callers) for zero, overflow, alignment, and buffer width before binding
    // any root UAV; if invalid, run `ExecuteIndirect` unguarded.
    let (va, shown) = resolve_guard_vas(res, args_off, read_bytes, counts, compare_on, |pc, width| {
        super::va_checks::note(
            super::va_checks::Site::IndirectGuard,
            super::va_checks::Reason::PastEnd,
            || super::va_checks::Detail {
                console: title.unwrap_or(0) as u64,
                pc,
                bytes: read_bytes,
                cover: super::va_checks::Cover::PcBuffer { room: width.saturating_sub(args_off) },
                list: list as usize,
                label: super::va_checks::pso_label(pso),
                cause: None,
            },
        );
    })?;
    let g = guard_of(l)?;
    let slot = g.next.fetch_add(1, Ordering::Relaxed) % SLOTS;
    g.word(SEEN_AT + slot * SLOT + 4 * SEEN_WORD).store(0, Ordering::Release);
    let id = real::pso_shaders(pso).map_or(0, |(a, _)| a);
    // the counts were written as UAVs: they are read after those writes. Because `check` requires
    // `max == 1 && count_buf == 0`, `counts` (`counts_va(title)`) is the single range
    // `[title, title + COUNT_BYTES)` inside one UMA window buffer. Scope only when that range is
    // strictly inside the UMA window with zero overlapping placed VRAM resources or other console
    // buffers; otherwise keep global `UAV(NULL)`.
    let enabled = super::barrier_stats::scoped_indirect_barriers_enabled();
    let (win_raw, overlaps_placement, overlaps_other_buf) = if enabled && !compare_on && counts.is_some() {
        match title {
            Some(t) => (
                real::uma_window_buffer_gpu(t, COUNT_BYTES).map(|(w, _)| w),
                super::placements::try_any_placement_overlaps_va(t, COUNT_BYTES).unwrap_or(true)
                    || crate::hle::kernelx::mirrors::blocks_scoped_barrier(t, COUNT_BYTES),
                real::try_any_other_console_buffer_overlaps_va(t, COUNT_BYTES, args).unwrap_or(true),
            ),
            None => (None, true, true),
        }
    } else {
        (None, false, false)
    };
    let args_has_uav = win_raw.is_some_and(|w| {
        w != args
            && ID3D12Resource::from_raw_borrowed(&res)
                .is_some_and(|r| (r.GetDesc().Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0) != 0)
    });
    let scoped = match plan_indirect_guard_barrier(
        enabled,
        compare_on,
        counts,
        win_raw,
        args,
        args_has_uav,
        overlaps_placement,
        overlaps_other_buf,
    ) {
        IndirectGuardBarrier::Scoped { win, extra_args } => {
            let pw = win as *mut c_void;
            ID3D12Resource::from_raw_borrowed(&pw).cloned().map(|win_res| {
                let extra_res = extra_args.and_then(|a| {
                    let pa = a as *mut c_void;
                    ID3D12Resource::from_raw_borrowed(&pa).cloned()
                });
                (win_res, extra_res)
            })
        }
        IndirectGuardBarrier::Global => None,
    };
    emit_guard_pre_barrier(list, l, args, scoped);
    l.SetComputeRootSignature(&g.rs);
    super::bind::invalidate_pc_root_cache(list, false);
    // (past the hook of a title's call: what the title bound stays the list's pipeline)
    super::list_x::set_compute_pipeline(list, g.pso.as_raw());
    // (the title's address, for the log; a buffer that is not in unified memory: the GPU's)
    let at = title.map_or(va, |t| t as u64);
    let constants = [max_groups(), slot, id as u32, (id >> 32) as u32, at as u32, (at >> 32) as u32, kind as u32];
    l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr() as *const c_void, 0);
    l.SetComputeRootUnorderedAccessView(1, va);
    l.SetComputeRootUnorderedAccessView(2, g.out_va);
    l.SetComputeRootUnorderedAccessView(3, g.seen_va);
    l.SetComputeRootUnorderedAccessView(4, shown);
    super::bind::mark_uav_dirty(list);
    l.Dispatch(1, 1, 1);
    report(&g);
    Some(Checked { guard: g, slot })
}

impl Checked {
    /// `op(buffer, offset)`: the ExecuteIndirect with the checked counts.
    pub(super) unsafe fn run(&self, list: *mut c_void, op: impl FnOnce(usize, u64)) {
        let out = self.guard.out.as_raw() as usize;
        // (the driver reads the counts after the program's writes with this transition only,
        // `bind::fresh_indirect_arguments`)
        super::list_x::transition(list, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        op(out, self.slot as u64 * SLOT as u64);
        super::list_x::transition(list, out, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
    }

    /// Where the checked counts are (buffer, offset), for a pass that reads them as a UAV in place
    /// of `run` (`indirect_clamp::before`); `read` after it.
    pub(super) fn arguments(&self) -> (usize, u64) {
        (self.guard.out.as_raw() as usize, self.slot as u64 * SLOT as u64)
    }

    /// After a pass read the counts at `arguments`: the buffer back to COMMON (its write and that
    /// read left it in UNORDERED_ACCESS).
    pub(super) unsafe fn read(&self, list: *mut c_void) {
        super::list_x::transition(list, self.guard.out.as_raw() as usize, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    }
}

/// The counts slot `slot`'s ExecuteIndirect was asked to run (groups; vertices or indices,
/// instances, the first of them), once the GPU has read them.
pub(super) fn counts(slot: u32) -> Option<[u32; 3]> {
    let g = GUARD.current()?;
    let at = SEEN_AT + slot * SLOT;
    (g.word(at + 4 * SEEN_WORD).load(Ordering::Acquire) != 0).then(|| std::array::from_fn(|k| g.word(at + 4 * k as u32).load(Ordering::Relaxed)))
}

/// Counts out of range so far.
fn bad_so_far(g: &Guard) -> u32 {
    g.word(0).load(Ordering::Acquire)
}

/// A counter that stood at `last` when it was last logged and stands at `now`: is it logged again
/// (the first few, then at each doubling)? It is looked at now and then, so it jumps.
fn logged_again(last: u64, now: u64) -> bool {
    now > last && (last < 4 || now.ilog2() > last.ilog2())
}

/// `report` from elsewhere (the GPU wait watchdog: nothing may be recorded any more).
pub(super) fn report_now() {
    let g = GUARD.current();
    if let Some(g) = g {
        report(&g);
    }
}

/// Maximum number of 1-shot `[INDIRECT-DIAG]` dumps emitted on `!ok` records per process.
const INDIRECT_DIAG_MAX: u32 = 8;
/// 64 KiB sparse tile alignment and 64 B CPU-dirty chunk size (mirrors `sparse`).
const SPARSE_TILE_BYTES: u64 = 64 * 1024;
const SPARSE_CHUNK_BYTES: u64 = 64;

static INDIRECT_DIAG_EMITTED: AtomicU32 = AtomicU32::new(0);

/// Claim a 1-shot diagnostic slot (`1..=max`) strictly on `!ok` records (`(record_flags & 2) != 0`).
/// Returns `None` for `ok` records or once `max` diagnostics have already been emitted.
fn claim_indirect_diag_slot(counter: &AtomicU32, max: u32, record_flags: u32) -> Option<u32> {
    if (record_flags & 2) == 0 {
        return None;
    }
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| (cur < max).then_some(cur + 1))
        .ok()
        .map(|prev| prev + 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndirectWindowClass {
    Sparse { window: usize, win_off: u64 },
    View { window: usize, win_off: u64, cpu_addr: u64 },
    Coherent { window: usize, win_off: u64, driver: bool },
    UmaOther { window: usize, win_off: u64 },
    NonUma,
}

impl IndirectWindowClass {
    fn cpu_addr(self, va: u64) -> u64 {
        match self {
            Self::View { cpu_addr, .. } => cpu_addr,
            _ => va,
        }
    }

    fn is_sparse_or_view(self) -> bool {
        matches!(self, Self::Sparse { .. } | Self::View { .. })
    }

    fn format_short(self) -> String {
        match self {
            Self::Sparse { window, win_off } => format!("sparse(win={window},+{win_off:#x})"),
            Self::View { window, win_off, cpu_addr } => {
                format!("view(win={window},+{win_off:#x},cpu={cpu_addr:#x})")
            }
            Self::Coherent { window, win_off, driver } => {
                format!("coherent(win={window},+{win_off:#x},driver={driver})")
            }
            Self::UmaOther { window, win_off } => format!("uma-other(win={window},+{win_off:#x})"),
            Self::NonUma => "non-uma".to_string(),
        }
    }
}

fn classify_window_from_flags(
    window: Option<(usize, u64)>,
    is_view: bool,
    is_sparse: bool,
    is_committed: bool,
    is_driver: bool,
    view_cpu: u64,
) -> IndirectWindowClass {
    let Some((window, win_off)) = window else {
        return IndirectWindowClass::NonUma;
    };
    if is_view {
        IndirectWindowClass::View { window, win_off, cpu_addr: view_cpu }
    } else if is_sparse {
        IndirectWindowClass::Sparse { window, win_off }
    } else if is_committed {
        IndirectWindowClass::Coherent { window, win_off, driver: is_driver }
    } else {
        IndirectWindowClass::UmaOther { window, win_off }
    }
}

fn classify_indirect_window(va: u64) -> IndirectWindowClass {
    let Some(u) = crate::gpu::uma::existing() else {
        return IndirectWindowClass::NonUma;
    };
    let addr = va as usize;
    let Some(k) = u.window_of(addr) else {
        return IndirectWindowClass::NonUma;
    };
    let (win_base, _) = u.window(k);
    let win_off = addr.saturating_sub(win_base) as u64;
    let is_view = u.is_view_window(k);
    let view_cpu = if is_view { super::gpu_view_demand::cpu(va) } else { 0 };
    classify_window_from_flags(
        Some((k, win_off)),
        is_view,
        u.is_sparse_window(k),
        u.is_committed_window(k),
        u.is_driver_window(k),
        view_cpu,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SparseTileDiag {
    mapped: bool,
    gpu_written: bool,
    cpu_written: bool,
    pinned: bool,
    aliased: bool,
    lazy: bool,
    mirrored: bool,
    gpu_telem_enabled: bool,
    mapped_gen: u64,
}

fn decode_sparse_tile_flags(flags: Option<u8>, gpu_telem_enabled: bool, mapped_gen: u64) -> SparseTileDiag {
    match flags {
        None => SparseTileDiag {
            mapped: false,
            gpu_written: false,
            cpu_written: false,
            pinned: false,
            aliased: false,
            lazy: false,
            mirrored: false,
            gpu_telem_enabled,
            mapped_gen,
        },
        Some(f) => SparseTileDiag {
            mapped: true,
            gpu_written: (f & super::sparse::TILE_FLAG_GPU_WRITTEN) != 0,
            cpu_written: (f & super::sparse::TILE_FLAG_CPU_WRITTEN) != 0,
            pinned: (f & super::sparse::TILE_FLAG_PINNED) != 0,
            aliased: (f & super::sparse::TILE_FLAG_ALIASED) != 0,
            lazy: (f & super::sparse::TILE_FLAG_LAZY) != 0,
            mirrored: (f & super::sparse::TILE_FLAG_MIRRORED) != 0,
            gpu_telem_enabled,
            mapped_gen,
        },
    }
}

/// Locate the tightest live console buffer `(base, len)` containing `va`, returning
/// `(base, offset_in_buffer, len)`.
fn find_console_buffer_at(ranges: &[(usize, usize)], va: usize) -> Option<(usize, usize, usize)> {
    ranges
        .iter()
        .copied()
        .filter(|&(base, len)| len > 0 && va >= base && va.saturating_sub(base) < len)
        .min_by_key(|&(_, len)| len)
        .map(|(base, len)| (base, va - base, len))
}

/// Pure read-only snapshot of 8 `u32` words (32 bytes) at `addr`, verifying every spanned page
/// via `VirtualQuery` (`MEM_COMMIT`, not `PAGE_GUARD` / `PAGE_NOACCESS`) so diagnostics never
/// fault, never allocate UMA, and never trigger lazy commits.
fn read_cpu_words_readonly(addr: usize) -> Option<[u32; 8]> {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS,
    };
    const LEN: usize = 32;
    let end = addr.checked_add(LEN)?;
    if addr == 0 {
        return None;
    }
    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe {
            VirtualQuery(
                cur as *const _,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        let base_prot = mbi.Protect & 0xFF;
        if n == 0
            || mbi.State != MEM_COMMIT
            || (mbi.Protect & PAGE_GUARD) != 0
            || base_prot == PAGE_NOACCESS
            || base_prot == 0
        {
            return None;
        }
        let next = (mbi.BaseAddress as usize).checked_add(mbi.RegionSize)?;
        if next <= cur {
            return None;
        }
        cur = next;
    }
    let mut words = [0u32; 8];
    for (i, slot) in words.iter_mut().enumerate() {
        *slot = unsafe { ((addr + i * 4) as *const u32).read_unaligned() };
    }
    Some(words)
}

struct IndirectDiag {
    seq: u32,
    kind: &'static str,
    shader_id: u64,
    slot: u32,
    va: u64,
    buf: Option<(usize, usize, usize)>,
    rejected: [u32; 4],
    shown: [u32; 3],
    differs: bool,
    window: IndirectWindowClass,
    sparse_tile: Option<SparseTileDiag>,
    placement_overlap: Option<bool>,
    counts_gpu_va: Option<u64>,
    cpu_addr: u64,
    cpu_words: Option<[u32; 8]>,
}

impl IndirectDiag {
    fn format_line(&self) -> String {
        let tile_va = self.va & !(SPARSE_TILE_BYTES - 1);
        let tile_off = self.va & (SPARSE_TILE_BYTES - 1);
        let page_off = self.va & 0xFFF;
        let chunk64 = page_off / SPARSE_CHUNK_BYTES;
        let buf_str = match self.buf {
            Some((base, off, len)) => format!("{base:#x}+{off:#x}(len={len:#x})"),
            None => "none".to_string(),
        };
        let tile_str = match self.sparse_tile {
            Some(t) => format!(
                "mapped={} gpu_written={} cpu_written={} pinned={} aliased={} lazy={} mirrored={} telem={} gen={}",
                t.mapped,
                t.gpu_written,
                t.cpu_written,
                t.pinned,
                t.aliased,
                t.lazy,
                t.mirrored,
                t.gpu_telem_enabled,
                t.mapped_gen
            ),
            None => "n/a".to_string(),
        };
        let pl_str = match self.placement_overlap {
            Some(v) => v.to_string(),
            None => "contended".to_string(),
        };
        let gpu_va_str = match self.counts_gpu_va {
            Some(v) => format!("{v:#x}"),
            None => "none".to_string(),
        };
        let cpu_str = match self.cpu_words {
            Some(w) => format!(
                "[{:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}]",
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]
            ),
            None => "<unreadable>".to_string(),
        };
        format!(
            "[INDIRECT-DIAG #{}/{}] {} shader={:016x} slot={} va={:#x} (tile={:#x}+{:#x} page_off={:#x} chunk64={}) buf={} rejected=[{:#x}, {:#x}, {:#x}, {:#x}] shown=[{:#x}, {:#x}, {:#x}] differs={} win={} tile=({}) counts_gpu_va={} placement_overlap={} cpu_at={:#x} cpu_words={}",
            self.seq,
            INDIRECT_DIAG_MAX,
            self.kind,
            self.shader_id,
            self.slot,
            self.va,
            tile_va,
            tile_off,
            page_off,
            chunk64,
            buf_str,
            self.rejected[0],
            self.rejected[1],
            self.rejected[2],
            self.rejected[3],
            self.shown[0],
            self.shown[1],
            self.shown[2],
            self.differs,
            self.window.format_short(),
            tile_str,
            gpu_va_str,
            pl_str,
            self.cpu_addr,
            cpu_str,
        )
    }
}

/// `!ok` slow-path 1-shot diagnostic (first `INDIRECT_DIAG_MAX` bad records; zero cost when `ok`).
fn maybe_emit_indirect_diag(w: &[u32; 16]) {
    let Some(seq) = claim_indirect_diag_slot(&INDIRECT_DIAG_EMITTED, INDIRECT_DIAG_MAX, w[13]) else {
        return;
    };
    let kind = match w[12] {
        0 => "Dispatch",
        1 => "Draw",
        2 => "DrawIndexed",
        _ => "Unknown",
    };
    let shader_id = w[4] as u64 | ((w[5] as u64) << 32);
    let va = w[6] as u64 | ((w[7] as u64) << 32);
    let window = classify_indirect_window(va);
    let cpu_addr = window.cpu_addr(va);
    let cpu_words = read_cpu_words_readonly(cpu_addr as usize);
    let buf = find_console_buffer_at(&real::console_buffer_ranges(), va as usize);
    let sparse_tile = if window.is_sparse_or_view() && !super::sparse::state_held_by_current_thread() {
        let snap = super::sparse::tile_states_snapshot();
        let tile_va = (va as usize) & !((SPARSE_TILE_BYTES as usize) - 1);
        Some(decode_sparse_tile_flags(
            snap.get(tile_va),
            snap.gpu_telem_enabled,
            super::sparse::mapped_gen(),
        ))
    } else {
        None
    };
    let placement_overlap = super::placements::try_any_placement_overlaps_va(va as usize, COUNT_BYTES);
    let counts_gpu_va = crate::gpu::uma::existing().and_then(|_| counts_va(va as usize));
    let diag = IndirectDiag {
        seq,
        kind,
        shader_id,
        slot: w[14],
        va,
        buf,
        rejected: [w[0], w[1], w[2], w[3]],
        shown: [w[8], w[9], w[10]],
        differs: (w[13] & 1) != 0,
        window,
        sparse_tile,
        placement_overlap,
        counts_gpu_va,
        cpu_addr,
        cpu_words,
    };
    crate::xlog_warn!("D3D12.X: {}", diag.format_line());
}

/// Log the counts found out of range since the last time (and how often the window and the
/// title's buffer held different ones).
fn report(g: &Guard) {
    static DIFFERED: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    static RECORDS: Mutex<u32> = Mutex::new(0);
    let (bad, d, n) = (bad_so_far(g) as u64, g.word(4).load(Ordering::Acquire) as u64, g.word(8).load(Ordering::Acquire));
    let records = RECORDS.try_lock();
    let Ok(mut records) = records else { return };
    let mut diag_records: Vec<[u32; 16]> = Vec::new();
    while *records < n.min(BAD_KEPT) {
        let at = BAD_AT + *records * BAD_SIZE;
        // (a record the GPU has counted but not written yet is logged the next time)
        if g.word(at + 60).load(Ordering::Acquire) == 0 {
            break;
        }
        *records += 1;
        let w: [u32; 16] = std::array::from_fn(|i| g.word(at + 4 * i as u32).load(Ordering::Relaxed));
        let id = w[4] as u64 | (w[5] as u64) << 32;
        let title = w[6] as u64 | (w[7] as u64) << 32;
        let what = match w[12] {
            0 => format!("CS {id:016x}: {:#x} x {:#x} x {:#x} groups", w[0], w[1], w[2]),
            _ => format!("VS {id:016x}: {:#x} vertices or indices x {:#x} instances", w[0], w[1]),
        };
        let shown = if w[13] & 1 != 0 { format!(" (the title's buffer shows {:#x}, {:#x}, {:#x})", w[8], w[9], w[10]) } else { String::new() };
        let is_bad = w[13] & 2 != 0;
        let verdict = if is_bad { "out of range, not run" } else { "run" };
        crate::xlog_warn!("D3D12.X: ExecuteIndirect of {what}, arguments at {title:#x}{shown} – {verdict} ({bad} out of range so far)");
        if is_bad && INDIRECT_DIAG_EMITTED.load(Ordering::Relaxed) < INDIRECT_DIAG_MAX {
            diag_records.push(w);
        }
    }
    drop(records);
    for w in &diag_records {
        maybe_emit_indirect_diag(w);
    }
    for (counter, now, what) in [(&BAD, bad, "counts out of range so far, not run"), (&DIFFERED, d, "time(s) the title's buffer did not show the counts the memory window holds")] {
        let last = counter.load(Ordering::Relaxed);
        if logged_again(last, now) && counter.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() && last >= BAD_KEPT as u64 {
            crate::xlog_warn!("D3D12.X: ExecuteIndirect: {now} {what}");
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_hotpath {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;

    struct MockGuard {
        dev: usize,
        id: u32,
    }

    impl HasDevice for MockGuard {
        fn dev_raw(&self) -> usize {
            self.dev
        }
    }

    #[test]
    fn guard_store_fast_path_skips_get_device_and_handles_multi_device_and_eviction() {
        let store: GuardStore<MockGuard> = GuardStore::new();
        let mut tls_a: GuardTlsCache<MockGuard> = GuardTlsCache::new();
        let mut tls_b: GuardTlsCache<MockGuard> = GuardTlsCache::new();
        let mut next_id = 1u32;
        let mut get_dev_calls = 0u32;

        let list1 = 0x7E57_A001usize;
        let list2 = 0x7E57_A002usize;
        let unadopted = 0x7E57_A003usize;
        let dev1 = 0xD000_0001usize;
        let dev2 = 0xD000_0002usize;

        // 1. First adopted call queries device and creates guard for dev1.
        let g1 = store
            .resolve_with(
                list1,
                true,
                &mut tls_a,
                || {
                    get_dev_calls += 1;
                    Some((dev1, dev1))
                },
                |&d| {
                    let id = next_id;
                    next_id += 1;
                    Ok(MockGuard { dev: d, id })
                },
                |_| panic!("unexpected error"),
            )
            .unwrap();
        assert_eq!((g1.dev, g1.id, get_dev_calls), (dev1, 1, 1));

        // 2. Repeated call on same thread hits TLS: zero GetDevice calls.
        let g1_tls = store
            .resolve_with(
                list1,
                true,
                &mut tls_a,
                || -> Option<(usize, usize)> { panic!("TLS hit must skip GetDevice") },
                |_| panic!("TLS hit must not rebuild guard"),
                |_| panic!("unexpected error"),
            )
            .unwrap();
        assert!(Arc::ptr_eq(&g1, &g1_tls));

        // 3. Call on another thread for the same adopted list hits sharded LIST_DEV + RwLock read: zero GetDevice calls.
        let g1_other_thread = store
            .resolve_with(
                list1,
                true,
                &mut tls_b,
                || -> Option<(usize, usize)> { panic!("LIST_DEV hit must skip GetDevice") },
                |_| panic!("LIST_DEV hit must not rebuild guard"),
                |_| panic!("unexpected error"),
            )
            .unwrap();
        assert!(Arc::ptr_eq(&g1, &g1_other_thread));

        // 4. Unadopted list never populates LIST_DEV / TLS and always calls GetDevice (safe for test fakes).
        for _ in 0..2 {
            let gu = store
                .resolve_with(
                    unadopted,
                    false,
                    &mut tls_a,
                    || {
                        get_dev_calls += 1;
                        Some((dev1, dev1))
                    },
                    |_| panic!("existing dev1 guard must be reused"),
                    |_| panic!("unexpected error"),
                )
                .unwrap();
            assert!(Arc::ptr_eq(&g1, &gu));
        }
        assert_eq!(get_dev_calls, 3);

        // 5. Multi-device fallback: list2 on dev2 calls GetDevice and builds a distinct guard for dev2.
        let g2 = store
            .resolve_with(
                list2,
                true,
                &mut tls_a,
                || {
                    get_dev_calls += 1;
                    Some((dev2, dev2))
                },
                |&d| {
                    let id = next_id;
                    next_id += 1;
                    Ok(MockGuard { dev: d, id })
                },
                |_| panic!("unexpected error"),
            )
            .unwrap();
        assert_eq!((g2.dev, g2.id, get_dev_calls), (dev2, 2, 4));

        // 6. Calling list1 (still cached for dev1 in tls_a/LIST_DEV) after dev2 became active must
        //    NOT return dev2's guard or stale dev1 guard — it must re-query GetDevice and rebuild for dev1.
        let g1_rebuilt = store
            .resolve_with(
                list1,
                true,
                &mut tls_a,
                || {
                    get_dev_calls += 1;
                    Some((dev1, dev1))
                },
                |&d| {
                    let id = next_id;
                    next_id += 1;
                    Ok(MockGuard { dev: d, id })
                },
                |_| panic!("unexpected error"),
            )
            .unwrap();
        assert_eq!((g1_rebuilt.dev, g1_rebuilt.id, get_dev_calls), (dev1, 3, 5));

        // 7. `forget_list(list1)` evicts LIST_DEV and bumps forget_gen so reusing address `list1`
        //    on dev2 forces GetDevice and never returns dev1's guard.
        store.forget_list(list1);
        let g1_reused_on_dev2 = store
            .resolve_with(
                list1,
                true,
                &mut tls_a,
                || {
                    get_dev_calls += 1;
                    Some((dev2, dev2))
                },
                |&d| {
                    let id = next_id;
                    next_id += 1;
                    Ok(MockGuard { dev: d, id })
                },
                |_| panic!("unexpected error"),
            )
            .unwrap();
        assert_eq!((g1_reused_on_dev2.dev, g1_reused_on_dev2.id, get_dev_calls), (dev2, 4, 6));
    }

    #[test]
    fn guard_pre_barrier_syncs_aliased_console_args_and_scopes_same_uma_buffer() {
        use std::sync::{Arc, Mutex};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

        let Ok(dev) = crate::gpu::recomp::runner::device() else {
            crate::gpu::recomp::runner::skip_test("no GPU for indirect_guard pre-barrier test");
            return;
        };

        #[repr(C)]
        struct FakeList {
            vt: *const usize,
            legacy_barriers: Mutex<Vec<usize>>,
        }
        unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
        unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn fake_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
            D3D12_COMMAND_LIST_TYPE_DIRECT
        }
        unsafe extern "system" fn fake_rb(
            this: *mut c_void,
            n: u32,
            p: *const D3D12_RESOURCE_BARRIER,
        ) {
            let mut out = (*(this as *const FakeList)).legacy_barriers.lock().unwrap();
            for i in 0..n as usize {
                let b = &*p.add(i);
                assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
                let raw: usize = std::mem::transmute_copy(&b.Anonymous.UAV.pResource);
                out.push(raw);
            }
        }

        let mut orig_vt = [0usize; 88];
        orig_vt[1] = fake_addref as usize;
        orig_vt[2] = fake_release as usize;
        orig_vt[8] = fake_get_type as usize;
        orig_vt[26] = fake_rb as usize;
        let mut ext_vt = [0usize; 89];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let fake_list = FakeList {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            legacy_barriers: Mutex::new(Vec::new()),
        };
        let list_raw = (&fake_list as *const FakeList) as *mut c_void;

        let make_buf = |flags: D3D12_RESOURCE_FLAGS| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            unsafe {
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .unwrap();
            }
            r.unwrap()
        };

        let win_buf = make_buf(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let args_buf = make_buf(D3D12_RESOURCE_FLAG_NONE);
        let other_buf = make_buf(D3D12_RESOURCE_FLAG_NONE);
        let win_raw = win_buf.as_raw() as usize;
        let args_raw = args_buf.as_raw() as usize;
        let other_raw = other_buf.as_raw() as usize;

        // Verify `pre_indirect_buffer_params` covers every non-RT-AS sync/access bit of
        // `pre_compute_helper_global_barrier` (`RT_AS_WRITE` / `BUILD_RT_AS` / `COPY_RT_AS` are
        // legal only on `D3D12_GLOBAL_BARRIER`, never on non-AS `D3D12_BUFFER_BARRIER`s).
        let helper_gb =
            super::super::list_x::enhanced_barriers::pre_compute_helper_global_barrier();
        let rt_as_sync = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0;
        let rt_as_access = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0;
        let req_sb = helper_gb.SyncBefore.0 & !rt_as_sync;
        let req_ab = helper_gb.AccessBefore.0 & !rt_as_access;
        for direct in [true, false] {
            let p = super::super::list_x::enhanced_barriers::pre_indirect_buffer_params(direct);
            assert_eq!(p.0.0 & req_sb, req_sb);
            assert_eq!(p.1.0 & helper_gb.SyncAfter.0, helper_gb.SyncAfter.0);
            assert_eq!(p.2.0 & req_ab, req_ab);
            assert_eq!(p.3.0 & helper_gb.AccessAfter.0, helper_gb.AccessAfter.0);
            assert_eq!(p.2.0 & rt_as_access, 0, "non-AS buffer barrier must not set RT_AS_WRITE");
        }

        #[derive(Debug, PartialEq)]
        enum Ev {
            Buf(usize, D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
            Global(D3D12_GLOBAL_BARRIER),
        }
        let recorded: Arc<Mutex<Vec<Ev>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_cb = recorded.clone();
        let _spy = super::super::list_x::enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                match g.Type {
                    D3D12_BARRIER_TYPE_BUFFER => unsafe {
                        for bb in std::slice::from_raw_parts(
                            g.Anonymous.pBufferBarriers,
                            g.NumBarriers as usize,
                        ) {
                            let p: usize = std::mem::transmute_copy(&bb.pResource);
                            out.push(Ev::Buf(
                                p,
                                bb.SyncBefore,
                                bb.SyncAfter,
                                bb.AccessBefore,
                                bb.AccessAfter,
                            ));
                        }
                    },
                    D3D12_BARRIER_TYPE_GLOBAL => unsafe {
                        for gb in std::slice::from_raw_parts(
                            g.Anonymous.pGlobalBarriers,
                            g.NumBarriers as usize,
                        ) {
                            out.push(Ev::Global(*gb));
                        }
                    },
                    _ => {}
                }
            }
            true
        });

        unsafe {
            let l = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
            real::set_test_console_buffer(args_raw, Some((0x5900_0000, 256)));
            real::set_test_console_buffer(other_raw, Some((0x5901_0000, 256)));

            // 1. Enhanced Barriers ON + distinct console buffer (`args_raw != win_raw`):
            //    MUST fail closed to `pre_compute_helper_global_barrier()` because barring only
            //    `win_raw` leaves prior-list or direct writes to `args_raw` unsynchronized.
            //    Same-resource (`args_raw == win_raw`, `extra_args == None`) scopes to `win_raw`.
            {
                let _on = super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
                let exp_pre =
                    super::super::list_x::enhanced_barriers::pre_indirect_buffer_params(true);
                emit_guard_pre_barrier(list_raw, l, args_raw, Some((win_buf.clone(), None)));
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Global(helper_gb)],
                    "distinct console args (win_raw != args_raw) must fail closed to global pre_compute_helper"
                );
                assert!(fake_list.legacy_barriers.lock().unwrap().is_empty());

                // 1b. Same-resource (`win_raw == args_raw`, `extra_args == None`) with no pending
                //     direct write scopes to `win_raw`; any pending direct write on the list fails
                //     closed when `win_raw` is not a console buffer.
                super::super::bind::mark_uav_dirty(list_raw);
                emit_guard_pre_barrier(list_raw, l, win_raw, Some((win_buf.clone(), None)));
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Buf(win_raw, exp_pre.0, exp_pre.1, exp_pre.2, exp_pre.3)],
                    "same-resource win_raw == args_raw with no pending direct write must scope to win_raw"
                );
                super::super::list_x::note_pending_direct_console_buf_write(list_raw, other_raw);
                emit_guard_pre_barrier(list_raw, l, win_raw, Some((win_buf.clone(), None)));
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Global(helper_gb)],
                    "non-console win_raw must fail closed when a direct console-buffer write is pending"
                );
                super::super::list_x::clear_pending_direct_console_buf_write(list_raw);

                // 1c. Pending direct write targeting `args_raw` itself MUST fail closed to global
                //     `pre_compute_helper_global_barrier()`.
                super::super::list_x::note_pending_direct_console_buf_write(list_raw, args_raw);
                emit_guard_pre_barrier(list_raw, l, args_raw, Some((win_buf.clone(), None)));
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Global(helper_gb)],
                    "pending direct write to args_raw must fail closed to global pre_compute_helper"
                );
                super::super::list_x::clear_pending_direct_console_buf_write(list_raw);

                // 1d. `extra_args = Some(args_buf)` MUST fail closed to global helper barrier.
                emit_guard_pre_barrier(
                    list_raw,
                    l,
                    args_raw,
                    Some((win_buf.clone(), Some(args_buf.clone()))),
                );
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Global(helper_gb)],
                    "extra_args=Some must fail closed to global pre_compute_helper"
                );

                // 2. Enhanced Barriers ON + direct UMA window (`args_raw == win_raw`, no extra):
                //    emits scoped D3D12_BUFFER_BARRIER(win_raw, pre_indirect_buffer_params(true)).
                emit_guard_pre_barrier(list_raw, l, win_raw, Some((win_buf.clone(), None)));
                assert_eq!(
                    std::mem::take(&mut *recorded.lock().unwrap()),
                    vec![Ev::Buf(win_raw, exp_pre.0, exp_pre.1, exp_pre.2, exp_pre.3)]
                );
                assert!(fake_list.legacy_barriers.lock().unwrap().is_empty());
            }

            // 3. Enhanced Barriers OFF:
            //    - `args_raw != win_raw` (with or without `extra_args`) MUST fail closed to
            //      legacy global `UAV(NULL)` (`0`) so prior `COPY_DEST` / non-UAV `args` writes
            //      are never missed before the guard reads `win_res`.
            //    - `args_raw == win_raw && extra_args.is_none()` keeps legacy scoped `UAV(win_res)`.
            {
                let _off = super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
                emit_guard_pre_barrier(
                    list_raw,
                    l,
                    args_raw,
                    Some((win_buf.clone(), Some(args_buf.clone()))),
                );
                assert!(recorded.lock().unwrap().is_empty());
                assert_eq!(
                    std::mem::take(&mut *fake_list.legacy_barriers.lock().unwrap()),
                    vec![0usize],
                    "legacy fallback with args_raw != win_raw (extra_args=Some) must emit global UAV(NULL)"
                );

                emit_guard_pre_barrier(
                    list_raw,
                    l,
                    args_raw,
                    Some((win_buf.clone(), None)),
                );
                assert!(recorded.lock().unwrap().is_empty());
                assert_eq!(
                    std::mem::take(&mut *fake_list.legacy_barriers.lock().unwrap()),
                    vec![0usize],
                    "legacy fallback with args_raw != win_raw (extra_args=None) must emit global UAV(NULL)"
                );

                emit_guard_pre_barrier(
                    list_raw,
                    l,
                    win_raw,
                    Some((win_buf.clone(), None)),
                );
                assert!(recorded.lock().unwrap().is_empty());
                assert_eq!(
                    std::mem::take(&mut *fake_list.legacy_barriers.lock().unwrap()),
                    vec![win_raw],
                    "legacy fallback with args_raw == win_raw && extra_args.is_none() keeps scoped UAV(win_buf)"
                );

                // Legacy fallback MUST fail closed to global UAV(NULL) whenever a pending direct
                // console-buffer write (or bundle/overflow marker) exists on `list_raw`.
                super::super::list_x::note_pending_direct_console_buf_write(list_raw, other_raw);
                emit_guard_pre_barrier(
                    list_raw,
                    l,
                    win_raw,
                    Some((win_buf.clone(), None)),
                );
                assert!(recorded.lock().unwrap().is_empty());
                assert_eq!(
                    std::mem::take(&mut *fake_list.legacy_barriers.lock().unwrap()),
                    vec![0usize],
                    "legacy fallback with pending direct console-buffer write must fail closed to global UAV(NULL)"
                );
                super::super::list_x::clear_pending_direct_console_buf_write(list_raw);
            }

            real::set_test_console_buffer(args_raw, None);
            real::set_test_console_buffer(other_raw, None);
            super::super::bind::forget(list_raw);
        }
    }
}
