//! Views in the title's descriptor heaps: their shapes, making them, and copying descriptors.
use super::*;

pub(super) mod view_at;
mod uav_delta;
mod native_srv;
pub(in crate::hle::d3d12x) use uav_delta::trace_buffer_uav_clear;

const TRACKED_SLOT_CAP: usize = super::super::console_heap::GLOBAL_MAX as usize / 2;
const TRACKED_WORD_COUNT: usize = (TRACKED_SLOT_CAP + 63) / 64;

/// Lock-free conservative bitset tracking shared-heap console descriptor slots that may hold an
/// entry in `vram::TRACKED_SRVS`. Zero means the slot is guaranteed untracked so CBV/UAV/buffer/
/// non-shared descriptor writes skip `TRACKED_SRV_WRITES` and `TRACKED_SRVS` completely.
struct TrackedSlotBits {
    words: [AtomicU64; TRACKED_WORD_COUNT],
    overflow: AtomicBool,
}

impl TrackedSlotBits {
    const fn new() -> Self {
        Self {
            words: [const { AtomicU64::new(0) }; TRACKED_WORD_COUNT],
            overflow: AtomicBool::new(false),
        }
    }

    #[inline]
    fn coords(slot: &super::super::console_heap::Slot) -> Option<(usize, u64)> {
        if (slot.index & 1) == 0 {
            let bit = (slot.index as usize) >> 1;
            if bit < TRACKED_SLOT_CAP {
                return Some((bit >> 6, 1u64 << (bit & 63)));
            }
        }
        None
    }

    #[inline]
    fn may_have(&self, slot: &super::super::console_heap::Slot) -> bool {
        if slot.shared_srv == 0 {
            return false;
        }
        match Self::coords(slot) {
            Some((word, mask)) => (self.words[word].load(Ordering::Acquire) & mask) != 0,
            None => self.overflow.load(Ordering::Acquire),
        }
    }

    /// Conservative check whether any slot in `[slot, slot + run)` may hold a tracked SRV entry.
    /// Callers must hold all corresponding `SLOT_LOCKS` stripes.
    #[inline]
    fn may_have_run(&self, slot: &super::super::console_heap::Slot, run: u32) -> bool {
        if slot.shared_srv == 0 || run == 0 {
            return false;
        }
        if run == 1 {
            return self.may_have(slot);
        }
        if (slot.index & 1) == 0 {
            let start_bit = (slot.index as usize) >> 1;
            let end_bit = start_bit.saturating_add(run as usize);
            if end_bit <= TRACKED_SLOT_CAP {
                let mut cur = start_bit;
                while cur < end_bit {
                    let word = cur >> 6;
                    let lo = cur & 63;
                    let take = (end_bit - cur).min(64 - lo);
                    let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << lo };
                    if (self.words[word].load(Ordering::Acquire) & mask) != 0 {
                        return true;
                    }
                    cur += take;
                }
                return false;
            }
        }
        (0..run).any(|j| advance_view_slot(slot, j).is_some_and(|sl| self.may_have(&sl)))
    }

    #[inline]
    fn mark(&self, slot: &super::super::console_heap::Slot) {
        if slot.shared_srv == 0 {
            return;
        }
        match Self::coords(slot) {
            Some((word, mask)) => {
                let w = &self.words[word];
                if (w.load(Ordering::Relaxed) & mask) == 0 {
                    w.fetch_or(mask, Ordering::Release);
                }
            }
            None => {
                self.overflow.store(true, Ordering::Release);
            }
        }
    }

    #[inline]
    fn clear(&self, slot: &super::super::console_heap::Slot) {
        if let Some((word, mask)) = Self::coords(slot) {
            let w = &self.words[word];
            if (w.load(Ordering::Relaxed) & mask) != 0 {
                w.fetch_and(!mask, Ordering::Release);
            }
        }
    }
}

static TRACKED_SLOTS: TrackedSlotBits = TrackedSlotBits::new();

const STAGING_BUCKET_WORDS: usize = 8192;
const STAGING_BUCKET_MASK: usize = (STAGING_BUCKET_WORDS * 64) - 1;

/// Lock-free conservative 2-hash filter tracking non-shared CPU staging console slots
/// (`slot.shared_srv == 0`) that may hold a tracked sampled texture SRV in `vram::TRACKED_SRVS`.
/// Starts empty (`any == false`) so zero-staging paths pay a single atomic load; individual bits
/// are never cleared so hash collisions can never cause false negatives.
struct StagingSlotBits {
    any: AtomicBool,
    words: [AtomicU64; STAGING_BUCKET_WORDS],
}

impl StagingSlotBits {
    const fn new() -> Self {
        Self {
            any: AtomicBool::new(false),
            words: [const { AtomicU64::new(0) }; STAGING_BUCKET_WORDS],
        }
    }

    #[inline]
    fn buckets(generation: u64, k: u32) -> ((usize, u64), (usize, u64)) {
        let mut h1 = generation.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (k as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h1 ^= h1 >> 30;
        let h2 = h1.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (h1 >> 27);
        let i1 = (h1 as usize) & STAGING_BUCKET_MASK;
        let i2 = (h2 as usize) & STAGING_BUCKET_MASK;
        ((i1 >> 6, 1u64 << (i1 & 63)), (i2 >> 6, 1u64 << (i2 & 63)))
    }

    #[inline]
    fn may_have(&self, slot: &super::super::console_heap::Slot) -> bool {
        if slot.shared_srv != 0 || !self.any.load(Ordering::Acquire) {
            return false;
        }
        let ((w1, m1), (w2, m2)) = Self::buckets(slot.generation, slot.k);
        (self.words[w1].load(Ordering::Acquire) & m1) != 0
            && (self.words[w2].load(Ordering::Acquire) & m2) != 0
    }

    #[inline]
    fn may_have_run(&self, slot: &super::super::console_heap::Slot, run: u32) -> bool {
        if slot.shared_srv != 0 || run == 0 || !self.any.load(Ordering::Acquire) {
            return false;
        }
        if run == 1 {
            return self.may_have(slot);
        }
        if run > 256 {
            return true;
        }
        let heap_gen = slot.generation;
        let base_k = slot.k;
        (0..run).any(|j| {
            let ((w1, m1), (w2, m2)) = Self::buckets(heap_gen, base_k + j);
            (self.words[w1].load(Ordering::Acquire) & m1) != 0
                && (self.words[w2].load(Ordering::Acquire) & m2) != 0
        })
    }

    #[inline]
    fn mark(&self, slot: &super::super::console_heap::Slot) {
        if slot.shared_srv != 0 {
            return;
        }
        let ((w1, m1), (w2, m2)) = Self::buckets(slot.generation, slot.k);
        if (self.words[w1].load(Ordering::Relaxed) & m1) == 0 {
            self.words[w1].fetch_or(m1, Ordering::Release);
        }
        if (self.words[w2].load(Ordering::Relaxed) & m2) == 0 {
            self.words[w2].fetch_or(m2, Ordering::Release);
        }
        if !self.any.load(Ordering::Relaxed) {
            self.any.store(true, Ordering::Release);
        }
    }
}

static STAGING_TRACKED_SLOTS: StagingSlotBits = StagingSlotBits::new();

#[inline]
fn slot_may_have_tracked_srv(slot: &super::super::console_heap::Slot) -> bool {
    super::super::vram::srv_tracking_enabled() && TRACKED_SLOTS.may_have(slot)
}

#[inline]
fn staging_slot_may_have_tracked_srv(slot: &super::super::console_heap::Slot) -> bool {
    super::super::vram::srv_tracking_enabled() && STAGING_TRACKED_SLOTS.may_have(slot)
}

#[inline]
fn runs_have_any_tracked_slot(runs: &[(super::super::console_heap::Slot, super::super::console_heap::Slot, u32)]) -> bool {
    super::super::vram::srv_tracking_enabled()
        && runs.iter().any(|&(d, s, run)| {
            TRACKED_SLOTS.may_have_run(&d, run)
                || TRACKED_SLOTS.may_have_run(&s, run)
                || STAGING_TRACKED_SLOTS.may_have_run(&d, run)
                || STAGING_TRACKED_SLOTS.may_have_run(&s, run)
        })
}

#[inline]
fn mark_slot_may_have_tracked_srv(slot: &super::super::console_heap::Slot) {
    if super::super::vram::srv_tracking_enabled() {
        TRACKED_SLOTS.mark(slot);
    }
}

#[inline]
fn mark_staging_slot_may_have_tracked_srv(slot: &super::super::console_heap::Slot) {
    if super::super::vram::srv_tracking_enabled() {
        STAGING_TRACKED_SLOTS.mark(slot);
    }
}

#[inline]
fn clear_tracked_srv_in_slot(slot: &super::super::console_heap::Slot) {
    super::super::vram::clear_tracked_srv(slot);
    TRACKED_SLOTS.clear(slot);
}

const SLOT_LOCK_COUNT: usize = 64;
const OVERFLOW_STRIPE: usize = SLOT_LOCK_COUNT - 1;
static SLOT_LOCKS: [Mutex<()>; SLOT_LOCK_COUNT] = [const { Mutex::new(()) }; SLOT_LOCK_COUNT];

#[inline]
fn slot_stripe(slot: &super::super::console_heap::Slot) -> usize {
    match TrackedSlotBits::coords(slot) {
        Some((word, mask)) => {
            let bit_in_word = mask.trailing_zeros() as usize;
            ((word << 6) | bit_in_word) & (SLOT_LOCK_COUNT - 1)
        }
        None => OVERFLOW_STRIPE,
    }
}

#[inline]
fn add_shared_run_stripes(mask: &mut u64, base: &super::super::console_heap::Slot, run: u32) {
    if base.shared_srv == 0 || run == 0 || *mask == u64::MAX {
        return;
    }
    if (base.index & 1) != 0 {
        *mask |= 1u64 << OVERFLOW_STRIPE;
        return;
    }
    let start_bit = (base.index as usize) >> 1;
    let end_bit = start_bit.saturating_add(run as usize);
    if end_bit <= TRACKED_SLOT_CAP {
        if run >= 64 {
            *mask = u64::MAX;
        } else {
            let bits = (1u64 << run) - 1;
            *mask |= bits.rotate_left((start_bit & 63) as u32);
        }
        return;
    }
    let valid = TRACKED_SLOT_CAP.saturating_sub(start_bit);
    if valid >= 64 {
        *mask = u64::MAX;
    } else if valid > 0 {
        let bits = (1u64 << valid) - 1;
        *mask |= bits.rotate_left((start_bit & 63) as u32);
    }
    *mask |= 1u64 << OVERFLOW_STRIPE;
}

#[inline]
fn visit_sorted_stripes(mut mask: u64, mut visit: impl FnMut(usize)) {
    while mask != 0 {
        let stripe = mask.trailing_zeros() as usize;
        visit(stripe);
        mask &= mask - 1;
    }
}

struct MultiSlotLocks<'a> {
    _guards: [Option<std::sync::MutexGuard<'a, ()>>; SLOT_LOCK_COUNT],
}

fn lock_slot_stripes_from<'a>(
    locks: &'a [Mutex<()>; SLOT_LOCK_COUNT],
    mask: u64,
) -> MultiSlotLocks<'a> {
    let mut guards = [const { None }; SLOT_LOCK_COUNT];
    let mut len = 0usize;
    visit_sorted_stripes(mask, |stripe| {
        guards[len] = Some(locks[stripe].lock().unwrap());
        len += 1;
    });
    MultiSlotLocks { _guards: guards }
}

#[inline]
fn lock_slot_stripes(mask: u64) -> MultiSlotLocks<'static> {
    lock_slot_stripes_from(&SLOT_LOCKS, mask)
}

#[inline]
fn lock_slot_stripe(slot: &super::super::console_heap::Slot) -> std::sync::MutexGuard<'static, ()> {
    SLOT_LOCKS[slot_stripe(slot)].lock().unwrap()
}

#[inline]
fn overwrite_slot_if_tracked<'a, G>(
    slot: &super::super::console_heap::Slot,
    slot_locks: &'a [Mutex<()>; SLOT_LOCK_COUNT],
    bits: &TrackedSlotBits,
    tracking_enabled: bool,
    lock_write_and_clear: impl FnOnce(&TrackedSlotBits) -> Option<G>,
) -> (Option<G>, Option<std::sync::MutexGuard<'a, ()>>) {
    if slot.shared_srv == 0 {
        return (None, None);
    }
    let slot_lock = Some(slot_locks[slot_stripe(slot)].lock().unwrap());
    let tracked_write = if tracking_enabled && bits.may_have(slot) {
        lock_write_and_clear(bits)
    } else {
        None
    };
    (tracked_write, slot_lock)
}

/// Drop order matters: `_tracked_write` (`TRACKED_SRV_WRITES`) must release before `_slot_lock`.
struct SlotWriteGuard {
    _tracked_write: Option<super::super::vram::TrackedSrvWriteGuard>,
    _slot_lock: Option<std::sync::MutexGuard<'static, ()>>,
}

#[inline]
fn take_tracked_write_if_needed(
    slot: &super::super::console_heap::Slot,
) -> Option<super::super::vram::TrackedSrvWriteGuard> {
    if slot.shared_srv == 0 {
        if !staging_slot_may_have_tracked_srv(slot) {
            return None;
        }
        let lock = super::super::vram::lock_tracked_srv_write();
        super::super::vram::clear_tracked_srv(slot);
        return lock;
    }
    if !slot_may_have_tracked_srv(slot) {
        return None;
    }
    let lock = super::super::vram::lock_tracked_srv_write();
    clear_tracked_srv_in_slot(slot);
    lock
}

#[inline]
fn begin_untracked_slot_overwrite(slot: &super::super::console_heap::Slot) -> SlotWriteGuard {
    if slot.shared_srv == 0 {
        let _tracked_write = take_tracked_write_if_needed(slot);
        return SlotWriteGuard {
            _tracked_write,
            _slot_lock: None,
        };
    }
    let (_tracked_write, _slot_lock) = overwrite_slot_if_tracked(
        slot,
        &SLOT_LOCKS,
        &TRACKED_SLOTS,
        super::super::vram::srv_tracking_enabled(),
        |_| {
            let lock = super::super::vram::lock_tracked_srv_write();
            clear_tracked_srv_in_slot(slot);
            lock
        },
    );
    SlotWriteGuard {
        _tracked_write,
        _slot_lock,
    }
}

const PRIMARY_LUID_UNSET: u8 = 0;
const PRIMARY_LUID_CLAIMING: u8 = 1;
const PRIMARY_LUID_READY: u8 = 2;

/// Lock-free cache for `D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW` queries on the
/// primary adapter LUID for `0 < fmt < 256`, falling back to `device_x::pc_typed_uav_supported`
/// for secondary adapters or `fmt >= 256`. Keying by `ID3D12Device::GetAdapterLuid()` avoids
/// raw COM pointer ABA across device destruction and recreation.
struct PrimaryTypedUavCache {
    state: std::sync::atomic::AtomicU8,
    luid: AtomicU64,
    probed: [AtomicU64; 4],
    supported: [AtomicU64; 4],
}

impl PrimaryTypedUavCache {
    const fn new() -> Self {
        Self {
            state: std::sync::atomic::AtomicU8::new(PRIMARY_LUID_UNSET),
            luid: AtomicU64::new(0),
            probed: [const { AtomicU64::new(0) }; 4],
            supported: [const { AtomicU64::new(0) }; 4],
        }
    }

    #[inline]
    fn matches_primary(&self, luid_u64: u64) -> bool {
        loop {
            match self.state.load(Ordering::Acquire) {
                PRIMARY_LUID_READY => return self.luid.load(Ordering::Relaxed) == luid_u64,
                PRIMARY_LUID_UNSET => {
                    if self
                        .state
                        .compare_exchange(
                            PRIMARY_LUID_UNSET,
                            PRIMARY_LUID_CLAIMING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        self.luid.store(luid_u64, Ordering::Relaxed);
                        self.state.store(PRIMARY_LUID_READY, Ordering::Release);
                        return true;
                    }
                }
                _ => std::hint::spin_loop(),
            }
        }
    }

    #[inline]
    unsafe fn check_with(&self, luid_u64: u64, fmt: i32, probe: impl FnOnce(i32) -> bool) -> bool {
        if fmt <= 0 {
            return true;
        }
        let fmt_u = fmt as u32;
        if fmt_u >= 256 || !self.matches_primary(luid_u64) {
            return probe(fmt);
        }
        let idx = fmt_u as usize;
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        if (self.probed[word].load(Ordering::Acquire) & mask) != 0 {
            return (self.supported[word].load(Ordering::Acquire) & mask) != 0;
        }
        let supported = probe(fmt);
        if supported {
            self.supported[word].fetch_or(mask, Ordering::Release);
        }
        self.probed[word].fetch_or(mask, Ordering::Release);
        supported
    }
}

static PRIMARY_TYPED_UAV_CACHE: PrimaryTypedUavCache = PrimaryTypedUavCache::new();

#[inline]
unsafe fn cached_pc_typed_uav_supported(dev_raw: *mut c_void, fmt: i32) -> bool {
    if dev_raw.is_null() || fmt <= 0 {
        return true;
    }
    let Some(dev) = ID3D12Device::from_raw_borrowed(&dev_raw) else {
        return true;
    };
    let luid = dev.GetAdapterLuid();
    let luid_u64 = ((luid.HighPart as u32 as u64) << 32) | (luid.LowPart as u64);
    PRIMARY_TYPED_UAV_CACHE.check_with(luid_u64, fmt, |f| {
        super::super::device_x::pc_typed_uav_supported(dev_raw, f)
    })
}

fn view_dim_to_image_type(dim: i32) -> Option<crate::gpu::desc::ImageType> {
    use crate::gpu::desc::ImageType as T;
    match dim {
        2 => Some(T::D1),
        3 => Some(T::D1Array),
        4 => Some(T::D2),
        5 => Some(T::D2Array),
        6 => Some(T::D2Msaa),
        7 => Some(T::D2MsaaArray),
        8 => Some(T::D3),
        9 | 10 => Some(T::Cube),
        _ => None,
    }
}

/// Resolve the true `D3D12_RESOURCE_DESC` for a view target `res`, preferring `real_res`
/// whenever a deferred/castable alias redirected `res` off its `4x4` placeholder, and preserving
/// the castable alias's format (`castable_fmt`) so format-sensitive view mapping never sees the
/// primary's base format (e.g. `R11G11B10_FLOAT` overriding an `R9G9B9E5_SHAREDEXP` alias).
unsafe fn resource_desc_for_view(
    res: *mut c_void,
    real_res: Option<&ID3D12Resource>,
    castable_fmt: Option<u32>,
) -> Option<D3D12_RESOURCE_DESC> {
    if let Some(real) = real_res {
        let mut d = real.GetDesc();
        if let Some(afmt) = castable_fmt {
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(afmt as i32);
        }
        return Some(d);
    }
    if let Some(mut d) = super::super::vram::deferred_desc(res as usize) {
        if let Some(afmt) = castable_fmt {
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(afmt as i32);
        }
        return Some(d);
    }
    ID3D12Resource::from_raw_borrowed(&res).map(|r| r.GetDesc())
}

/// Pure-desc shape and mip/sample-level breakdown for a console texture view:
/// `(gfx10_format, image_type, width, height, depth, base_level, last_level, max_mip)`.
/// For MSAA views, `base_level = 0`, `last_level = log2(SampleDesc.Count)` (GFX10 T# ABI),
/// and `max_mip = 0`.
fn view_shape_desc(
    r: &D3D12_RESOURCE_DESC,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    dim: i32,
    array: u32,
    base_mip: u32,
    mips: u32,
) -> Option<(u32, crate::gpu::desc::ImageType, u32, u32, u32, u32, u32, u32)> {
    use crate::gpu::desc::ImageType as T;
    let f = if format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN { r.Format } else { format };
    let fmt = view_tsharp_format(f);
    let (w, h, d) = (r.Width as u32, r.Height, r.DepthOrArraySize as u32);
    let ty = view_dim_to_image_type(dim)?;
    let depth = match ty {
        T::D3 => d,
        T::D1Array | T::D2Array | T::D2MsaaArray => array.max(1),
        // a cube view: its faces (6 per cube)
        T::Cube => array.max(6),
        _ => 1,
    };
    let (base_level, last_level, max_mip) = if matches!(ty, T::D2Msaa | T::D2MsaaArray) {
        (0, r.SampleDesc.Count.max(1).trailing_zeros().min(4), 0)
    } else {
        let res_max_mip = (r.MipLevels as u32).max(1) - 1;
        let base = base_mip.min(res_max_mip).min(15);
        let last = if mips == 0 || mips == u32::MAX {
            res_max_mip
        } else {
            base.saturating_add(mips.saturating_sub(1)).min(res_max_mip)
        }
        .min(15);
        (base, last, res_max_mip.min(15))
    };
    Some((fmt, ty, w, h, depth, base_level, last_level, max_mip))
}

/// The GFX10 format in the T# of a view in PC format `f` (0, a float image, when the table has
/// none). The PC's stencil views (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT) are not in the
/// table but are UINT views: they get 8_UINT, so that translated shaders load them as integers
/// (`img_cls`); a float load of a UINT view is undefined in D3D12.
fn view_tsharp_format(f: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UINT, DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT};
    let f = if f == DXGI_FORMAT_X24_TYPELESS_G8_UINT || f == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT { DXGI_FORMAT_R8_UINT } else { f };
    crate::gpu::desc::gfx10_format(f).unwrap_or(0)
}

/// Encode D3D12 `ResourceMinLODClamp` as GFX10 T# `MIN_LOD` (`t[1][19:8]`, u4.8 fixed point).
fn encode_tsharp_min_lod(min_lod_clamp: f32) -> u32 {
    if min_lod_clamp.is_finite() && min_lod_clamp > 0.0 {
        ((min_lod_clamp.min(4095.0 / 256.0) * 256.0).round() as u32).min(0xFFF)
    } else {
        0
    }
}

/// Build the UCL shader-ABI T# for an SRV, populating GFX10 `MIN_LOD` (`t[1][19:8]`, u4.8),
/// `BASE_LEVEL` (`t[3][15:12]`), `LAST_LEVEL` (`t[3][19:16]`, or `log2(SampleDesc.Count)` for
/// MSAA), and `MAX_MIP` (`t[5][7:4]`).
pub(super) fn srv_tsharp_from_desc(slot_index: u32, r: &D3D12_RESOURCE_DESC, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<[u32; 8]> {
    let (format, dim, array, base_mip, mips, min_lod_clamp) = match desc {
        Some(v) => {
            // SAFETY: each branch reads the union member selected by `v.ViewDimension`.
            let (array, base_mip, mips, min_lod_clamp) = unsafe {
                let a = &v.Anonymous;
                match v.ViewDimension.0 {
                    2 => (1, a.Texture1D.MostDetailedMip, a.Texture1D.MipLevels, a.Texture1D.ResourceMinLODClamp),
                    3 => (a.Texture1DArray.ArraySize, a.Texture1DArray.MostDetailedMip, a.Texture1DArray.MipLevels, a.Texture1DArray.ResourceMinLODClamp),
                    4 => (1, a.Texture2D.MostDetailedMip, a.Texture2D.MipLevels, a.Texture2D.ResourceMinLODClamp),
                    5 => (a.Texture2DArray.ArraySize, a.Texture2DArray.MostDetailedMip, a.Texture2DArray.MipLevels, a.Texture2DArray.ResourceMinLODClamp),
                    6 => (1, 0, 1, 0.0),
                    7 => (a.Texture2DMSArray.ArraySize, 0, 1, 0.0),
                    8 => (1, a.Texture3D.MostDetailedMip, a.Texture3D.MipLevels, a.Texture3D.ResourceMinLODClamp),
                    9 => (6, a.TextureCube.MostDetailedMip, a.TextureCube.MipLevels, a.TextureCube.ResourceMinLODClamp),
                    10 => (a.TextureCubeArray.NumCubes.max(1) * 6, a.TextureCubeArray.MostDetailedMip, a.TextureCubeArray.MipLevels, a.TextureCubeArray.ResourceMinLODClamp),
                    _ => (1, 0, 1, 0.0),
                }
            };
            (v.Format, v.ViewDimension.0, array, base_mip, mips, min_lod_clamp)
        }
        None => (r.Format, resource_dim_to_view(r), r.DepthOrArraySize as u32, 0, r.MipLevels as u32, 0.0),
    };
    let (fmt, ty, w, h, d, base_level, last_level, max_mip) = view_shape_desc(r, format, dim, array, base_mip, mips)?;
    let mut t = crate::gpu::desc::ucl_image_for_view(slot_index, fmt, ty, w, h, d, 1);
    let min_lod_u48 = encode_tsharp_min_lod(min_lod_clamp);
    t[1] = (t[1] & !(0xFFF << 8)) | (min_lod_u48 << 8);
    t[3] = (t[3] & !0x000F_F000) | ((base_level & 0xF) << 12) | ((last_level & 0xF) << 16);
    t[5] = (t[5] & !0x0000_00F0) | ((max_mip & 0xF) << 4);
    Some(t)
}

fn resource_dim_to_view(r: &D3D12_RESOURCE_DESC) -> i32 {
    match r.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if r.DepthOrArraySize > 1 {
                3
            } else {
                2
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => match (r.SampleDesc.Count > 1, r.DepthOrArraySize > 1) {
            (true, true) => 7,
            (true, false) => 6,
            (false, true) => 5,
            (false, false) => 4,
        },
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 8,
        _ => 1,
    }
}

static NON_UMA_BUFFER_VIEWS: AtomicU64 = AtomicU64::new(0);
static COHERENT_IMAGE_NO_UAV_FALLBACKS: AtomicU64 = AtomicU64::new(0);

fn note_coherent_image_no_uav_fallback() {
    let n = COHERENT_IMAGE_NO_UAV_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
    if crate::gpu::recomp::emit::coherent_images_mode()
        != crate::gpu::recomp::emit::CoherentImagesMode::Off
        && (n == 1 || n.is_power_of_two())
    {
        crate::xlog_info!("coherent image fallbacks {n} (UAV without ALLOW_UNORDERED_ACCESS left SRV-only)");
    }
}

/// Upper bound on buffer-view byte length seeded hot at descriptor creation (`4 MiB`).
/// Covers transient CBVs (`<= 64 KiB`) and dynamic vertex/instance/skinning buffer SRVs/UAVs
/// without pinning giant bindless mega-buffers hot under `UCL_WATCH_HOT=1`.
const DESCRIPTOR_BUFFER_HOT_MAX_BYTES: u64 = 4 << 20;

#[inline]
pub(super) fn should_mark_descriptor_buffer_hot(va: u64, len: u64) -> bool {
    va != 0 && len > 0 && len <= DESCRIPTOR_BUFFER_HOT_MAX_BYTES
}

#[inline]
fn mark_descriptor_buffer_hot(va: u64, len: u64) {
    if should_mark_descriptor_buffer_hot(va, len) {
        super::super::title_textures::mark_hot(va as usize, len as usize);
    }
}

/// V# of a buffer view (raw: 4-byte elements, num_records in bytes; structured / typed:
/// stride = element size, num_records in elements); empty when the buffer is not in UMA. A
/// buffer placed in a GPU view asks for the tiles of the range viewed (`gpu_view_demand`).
fn buffer_view(res: usize, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, first: u64, n: u32, stride: u32, raw: bool) -> [u32; 4] {
    let Some((at, bytes)) = console_buffer(res) else {
        note_buffer_view();
        return [0; 4];
    };
    let fmt = crate::gpu::desc::gfx10_format(format).unwrap_or(22);
    let (stride, elem) = if raw {
        (0, 4)
    } else if stride > 0 {
        (stride, stride)
    } else {
        let e = crate::gpu::desc::format_bytes(fmt);
        (e, e)
    };
    let base = at as u64 + first * elem as u64;
    let room = (bytes as u64).saturating_sub(first * elem as u64);
    let records = if stride == 0 { (n as u64 * 4).min(room) } else { (n as u64).min(room / stride as u64) };
    let byte_len = if stride == 0 { records } else { records * stride as u64 };
    mark_descriptor_buffer_hot(base, byte_len);
    super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::BufferView, base, byte_len);
    crate::gpu::desc::buffer_words(base, stride, records as u32, fmt)
}

#[cfg(test)]
pub(super) fn test_buffer_view(res: usize, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, first: u64, n: u32, stride: u32, raw: bool) -> [u32; 4] {
    buffer_view(res, format, first, n, stride, raw)
}

fn note_buffer_view() {
    if NON_UMA_BUFFER_VIEWS.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_warn!("buffer view in the console heap: the buffer is not in UMA – the shader gets an empty V# (num_records 0)");
    }
}

fn check_desc_window(site: super::super::va_checks::Site, va: u64, bytes: u64) {
    use super::super::va_checks;
    if !va_checks::on() {
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return };
    let base = u.base() as u64;
    let shader_windows = u.shader_windows();
    if let Some(reason) = va_checks::classify_window(
        va,
        bytes,
        base,
        shader_windows,
        |k| u.buffer_size(k) as u64,
        uma_window_va,
    ) {
        va_checks::note(site, reason, || va_checks::Detail {
            console: va,
            pc: 0,
            bytes,
            cover: va_checks::window_cover(va, base, shader_windows, |k| u.buffer_size(k) as u64),
            list: 0,
            label: 0,
            cause: None,
        });
    }
}

/// #17 CreateConstantBufferView: a V# of float4 rows at the buffer's console address
/// (`desc::cbv_words`; unified memory, anything else gets an empty V#). No PC CBV: translated
/// shaders read buffers through `mem`. One in a GPU view of the title's memory asks for its
/// tiles (`gpu_view_demand`).
/// 256-byte-aligned upload ring for Xbox One CBVs whose `BufferLocation` is only 16-byte aligned
/// (PC D3D12 `CreateConstantBufferView` requires 256-byte alignment and triggers device removal otherwise).
struct AlignedCbvRing {
    _res: ID3D12Resource,
    cpu: *mut u8,
    gpu: u64,
    cap: usize,
}
unsafe impl Send for AlignedCbvRing {}

static ALIGNED_CBV_RING: Mutex<Option<AlignedCbvRing>> = Mutex::new(None);
static ALIGNED_CBV_CUR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ALIGNED_CBV_RING_DEV: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ALIGNED_CBV_RING_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Live `(bytes, count)` of the 64 MiB raw PC aligned CBV UPLOAD ring on `device`.
pub(in crate::hle::d3d12x) fn aligned_cbv_ring_stats_for(device: usize) -> (u64, u64) {
    if device == 0 || ALIGNED_CBV_RING_DEV.load(Ordering::Acquire) != device {
        return (0, 0);
    }
    let bytes = ALIGNED_CBV_RING_BYTES.load(Ordering::Acquire);
    if bytes > 0 { (bytes, 1) } else { (0, 0) }
}

/// Where the CPU has the `len` bytes at `va`: `(address, offset in them, bytes)`, cut where a
/// 64 KiB page of a GPU view ends and the next lies elsewhere for the CPU (`cpu_at`).
fn cpu_pieces(va: u64, len: usize, cpu_at: impl Fn(u64) -> u64) -> Option<Vec<(usize, usize, usize)>> {
    va.checked_add(len as u64)?;
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(2);
    let mut done = 0;
    while done < len {
        let at = va + done as u64;
        let n = (0x1_0000 - (at & 0xFFFF) as usize).min(len - done);
        let cpu = cpu_at(at) as usize;
        match out.last_mut() {
            Some(l) if l.0 + l.2 == cpu => l.2 += n,
            _ => out.push((cpu, done, n)),
        }
        done += n;
    }
    Some(out)
}

#[cfg(test)]
#[test]
fn a_constant_buffer_is_read_page_by_page() {
    // the second page lies elsewhere, the third right behind it
    let cpu = |a: u64| if a < 0x2_0000 { a + 0x100_0000 } else { a + 0x500_0000 };
    let p = cpu_pieces(0x1_FF00, 0x1_0200, cpu).unwrap();
    assert_eq!(p, [(0x101_FF00, 0, 0x100), (0x502_0000, 0x100, 0x1_0100)]);
    assert_eq!(cpu_pieces(0x1_0000, 512, cpu).unwrap(), [(0x101_0000, 0, 512)]);
    assert!(cpu_pieces(u64::MAX - 4, 512, cpu).is_none());
}

pub(in crate::hle::d3d12x) unsafe fn stage_aligned_cbv(this: *mut c_void, console_va: u64, size: u32) -> Option<u64> {
    const RING_CAP: usize = 64 << 20; // 64 MiB raw PC upload ring (zero mid-frame wraparound)
    let copy_len = size as usize;
    let aligned_len = (copy_len + 255) & !255;
    if copy_len == 0 || aligned_len > 65536 {
        return None;
    }
    let pieces = cpu_pieces(console_va, copy_len, super::super::list_x::cpu_at)?;
    if !pieces.iter().all(|&(at, _, n)| crate::gpu::shader::readable(at, n)) {
        return None;
    }
    let (ring_cpu, ring_gpu, cap) = {
        let mut g = ALIGNED_CBV_RING.lock().unwrap();
        if g.is_none() {
            let hp = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: RING_CAP as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            // Call raw PC ID3D12Device::CreateCommittedResource (#27) directly, bypassing UCL's
            // console UMA hook so this ring is a pure PC upload buffer with direct CPU->GPU writes.
            type RawCreateCommitted = unsafe extern "system" fn(
                *mut c_void,
                *const D3D12_HEAP_PROPERTIES,
                D3D12_HEAP_FLAGS,
                *const D3D12_RESOURCE_DESC,
                D3D12_RESOURCE_STATES,
                *const D3D12_CLEAR_VALUE,
                *const windows::core::GUID,
                *mut *mut c_void,
            ) -> HRESULT;
            let create_ptr = if super::is_adopted(this) {
                orig_fn(this, 27)
            } else {
                *(*(this as *const *const usize)).add(27)
            };
            let raw_create: RawCreateCommitted = std::mem::transmute(create_ptr);
            let mut raw_res: *mut c_void = std::ptr::null_mut();
            let iid = <ID3D12Resource as windows::core::Interface>::IID;
            let hr = raw_create(
                this,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &rd,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &iid,
                &mut raw_res,
            );
            if hr >= 0 && !raw_res.is_null() {
                let r = ID3D12Resource::from_raw(raw_res);
                let mut mapped: *mut c_void = std::ptr::null_mut();
                let range = D3D12_RANGE { Begin: 0, End: 0 };
                if r.Map(0, Some(&range), Some(&mut mapped)).is_ok() && !mapped.is_null() {
                    let gpu = r.GetGPUVirtualAddress();
                    ALIGNED_CBV_RING_DEV.store(this as usize, Ordering::Release);
                    ALIGNED_CBV_RING_BYTES.store(RING_CAP as u64, Ordering::Release);
                    *g = Some(AlignedCbvRing {
                        _res: r,
                        cpu: mapped as *mut u8,
                        gpu,
                        cap: RING_CAP,
                    });
                }
            }
        }
        let r = g.as_ref()?;
        (r.cpu, r.gpu, r.cap)
    };
    let off = ALIGNED_CBV_CUR.fetch_add(aligned_len, Ordering::Relaxed) % (cap - 65536);
    let dst = ring_cpu.add(off);
    for (at, to, n) in pieces {
        std::ptr::copy_nonoverlapping(at as *const u8, dst.add(to), n);
    }
    if aligned_len > copy_len {
        std::ptr::write_bytes(dst.add(copy_len), 0, aligned_len - copy_len);
    }
    Some(ring_gpu + off as u64)
}

pub(super) unsafe extern "system" fn dev_create_cbv_x(this: *mut c_void, desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC, cpu: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    let Some(slot) = super::super::console_heap::slot(cpu).filter(|s| !s.sampler) else {
        native_srv::note_cbv(desc.as_ref());
        if super::super::va_checks::on() {
            if let Some(d) = desc.as_ref() {
                if d.BufferLocation != 0
                    && crate::gpu::uma::get().is_some_and(|u| u.is_title_address(d.BufferLocation as usize))
                    && live_pc_buffer_room_in_uma(d.BufferLocation, 1).is_none()
                {
                    super::super::va_checks::note(
                        super::super::va_checks::Site::DescCbv,
                        super::super::va_checks::Reason::ConsoleVa,
                        || super::super::va_checks::Detail {
                            console: d.BufferLocation,
                            pc: d.BufferLocation,
                            bytes: d.SizeInBytes as u64,
                            cover: super::super::va_checks::Cover::None,
                            list: 0,
                            label: 0,
                            cause: Some("native_cbv_uma_address"),
                        },
                    );
                }
            }
        }
        let f: unsafe extern "system" fn(*mut c_void, *const D3D12_CONSTANT_BUFFER_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 17));
        return f(this, desc, cpu);
    };
    let (va, size) = desc.as_ref().map_or((0, 0), |d| (d.BufferLocation, d.SizeInBytes));
    check_desc_window(super::super::va_checks::Site::DescCbv, va, size as u64);
    let words = match cbv_at(crate::gpu::uma::get(), va, size) {
        Some(words) => {
            mark_descriptor_buffer_hot(va, size as u64);
            words
        }
        None => {
            note_buffer_view();
            crate::gpu::desc::cbv_words(0, 0)
        }
    };
    super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::Cbv, va, size as u64);
    let _slot_guard = begin_untracked_slot_overwrite(&slot);
    super::super::console_heap::write(&slot, &words);
    if slot.pc_srv != 0 && (crate::hle::xg::is_xbox_one_mode() || super::graphics_pso::embedded_dxil_active()) {
        // (the title's own PC shaders look at no ready mask)
        let aligned_size = size.saturating_add(255) & !255;
        let open = va == 0 || !super::super::gpu_view_demand::is_view(va) || super::super::sparse::open_view_buffer(va as usize, aligned_size as usize);
        let raw_pc_va = if va == 0 || !open { 0 } else { super::super::list_x::pc_va_of(va) };
        let pc_va = if va != 0 && (raw_pc_va == 0 || (raw_pc_va & 255) != 0) {
            stage_aligned_cbv(this, va, size).unwrap_or(0)
        } else {
            raw_pc_va
        };
        let pc_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: pc_va,
            SizeInBytes: if pc_va == 0 { 0 } else { aligned_size },
        };
        let f: unsafe extern "system" fn(*mut c_void, *const D3D12_CONSTANT_BUFFER_VIEW_DESC, u64) =
            std::mem::transmute(orig_fn(this, 17));
        f(this, &pc_desc, slot.pc_srv);
        super::super::console_heap::publish(&slot, false, 0);
    }
}

/// The V# of a constant buffer view of `size` bytes at `va`, when shaders reach it there: the
/// CPU's unified memory, or a view window (a GPU view of the title's memory: the CPU cannot touch
/// it, its tiles show the CPU view). None: anywhere else.
pub(super) fn cbv_at(u: Option<&crate::gpu::uma::Uma>, va: u64, size: u32) -> Option<[u32; 4]> {
    let u = u?;
    (u.contains(va as usize) || u.is_view(va as usize)).then(|| crate::gpu::desc::cbv_words(va, size))
}

/// #22 CreateSampler: creates the standard PC sampler at `slot.pc_srv` and its mirrored
/// comparison-filter counterpart at `slot.pc_uav`, publishes both halves to `GLOBAL_SAMPLER`,
/// and writes real RDNA2 S# words `0..3` (with `slot.index & 0x3FF` in word 3 `[9:0]`).
pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_sampler_x(this: *mut c_void, desc: *const D3D12_SAMPLER_DESC, cpu: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    let f: unsafe extern "system" fn(*mut c_void, *const D3D12_SAMPLER_DESC, u64) = std::mem::transmute(orig_fn(this, 22));
    let Some(slot) = super::super::console_heap::slot(cpu).filter(|s| s.sampler) else { return f(this, desc, cpu) };
    f(this, desc, slot.pc_srv);
    if !desc.is_null() && slot.pc_uav != 0 {
        let cmp = super::super::console_heap::comparison_sampler_desc(&*desc);
        f(this, &cmp, slot.pc_uav);
    }
    super::super::console_heap::publish(&slot, false, 0);
    if slot.shared_srv != 0 && crate::hle::xg::is_xbox_one_mode() {
        let mirror = desc.as_ref().copied().unwrap_or_else(super::super::console_heap::zero_sampler);
        super::super::console_heap::note_sampler_desc(slot.index, mirror);
    }
    let words = if !desc.is_null() {
        crate::gpu::desc::rdna2_sampler_words(&*desc, slot.index)
    } else {
        [0, 0, 0, slot.index & 0x3FF]
    };
    super::super::console_heap::write(&slot, &words);
}

const INLINE_COPY_RUNS: usize = 4;
const INLINE_COPY_SRC_INDICES: usize = 16;
const INLINE_TRACKED_COPIES: usize = 8;

type TrackedCopy = (
    super::super::console_heap::Slot,
    super::super::console_heap::Slot,
    [u32; 8],
    [u32; 8],
);

enum InlineTrackedCopies {
    Inline { items: [TrackedCopy; INLINE_TRACKED_COPIES], len: usize },
    Heap(Vec<TrackedCopy>),
}

impl InlineTrackedCopies {
    #[inline]
    fn new(seed_s: super::super::console_heap::Slot, seed_d: super::super::console_heap::Slot) -> Self {
        Self::Inline {
            items: [(seed_s, seed_d, [0; 8], [0; 8]); INLINE_TRACKED_COPIES],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, value: TrackedCopy) {
        match self {
            Self::Inline { items, len } => {
                if *len < INLINE_TRACKED_COPIES {
                    items[*len] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(INLINE_TRACKED_COPIES * 2);
                    v.extend_from_slice(&items[..*len]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[TrackedCopy] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Advance a view `Slot` by `j` slots within the same `console_heap::own_run` page without
/// re-locking `HEAPS` or `GLOBAL`. Returns `None` for samplers with `j > 0` or the ambiguous
/// `j > 0 && base.shared_srv == 0 && base.k == 0` case so callers fall back to `console_heap::slot`.
#[inline]
fn advance_view_slot(base: &super::super::console_heap::Slot, j: u32) -> Option<super::super::console_heap::Slot> {
    if j == 0 {
        return Some(*base);
    }
    if base.sampler || (base.shared_srv == 0 && base.k == 0) {
        return None;
    }
    let inc = base.pc_uav.wrapping_sub(base.pc_srv);
    let delta_bytes = (2 * j as u64).wrapping_mul(inc);
    let (index, pc_gpu_uav, shared_srv) = if base.shared_srv != 0 {
        (
            base.index.wrapping_add(2 * j),
            base.pc_gpu_uav.wrapping_add(delta_bytes),
            base.shared_srv.wrapping_add(delta_bytes),
        )
    } else if base.index != 0 {
        // Non-shared view heap (`h.pages.is_empty()`): `index == 2 * k`, `shared_srv == 0`.
        (
            base.index.wrapping_add(2 * j),
            if base.pc_gpu_uav == 0 { 0 } else { base.pc_gpu_uav.wrapping_add(delta_bytes) },
            0,
        )
    } else {
        // Overflowed shared-heap page (`base.k > 0 && base.index == 0`): all slots on page map to 0.
        (0, 0, 0)
    };
    Some(super::super::console_heap::Slot {
        generation: base.generation,
        at: base.at + (j as usize) * super::super::console_heap::SLOT as usize,
        index,
        pc_srv: base.pc_srv.wrapping_add(delta_bytes),
        pc_uav: base.pc_uav.wrapping_add(delta_bytes),
        pc_gpu_uav,
        sampler: false,
        shared_srv,
        k: base.k + j,
        remaining: base.remaining - j,
    })
}

enum InlineRuns {
    Inline { items: [(super::super::console_heap::Slot, super::super::console_heap::Slot, u32); INLINE_COPY_RUNS], len: usize },
    Heap(Vec<(super::super::console_heap::Slot, super::super::console_heap::Slot, u32)>),
}

impl InlineRuns {
    #[inline]
    fn new(seed_d: super::super::console_heap::Slot, seed_s: super::super::console_heap::Slot) -> Self {
        Self::Inline { items: [(seed_d, seed_s, 0); INLINE_COPY_RUNS], len: 0 }
    }

    #[inline]
    fn push(&mut self, value: (super::super::console_heap::Slot, super::super::console_heap::Slot, u32)) {
        match self {
            Self::Inline { items, len } => {
                if *len < INLINE_COPY_RUNS {
                    items[*len] = value;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(INLINE_COPY_RUNS * 2);
                    v.extend_from_slice(&items[..*len]);
                    v.push(value);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(value),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(super::super::console_heap::Slot, super::super::console_heap::Slot, u32)] {
        match self {
            Self::Inline { items, len } => &items[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Walk destination and source descriptor ranges in lockstep without allocating, invoking
/// `visit(chunk_len, dst_handle, src_handle)` for each maximal contiguous aligned chunk.
fn walk_descriptor_copy_ranges(
    dsts: &[u64],
    dsizes: Option<&[u32]>,
    srcs: &[u64],
    ssizes: Option<&[u32]>,
    step: u64,
    mut visit: impl FnMut(u32, u64, u64),
) {
    let mut di = 0usize;
    let mut d_off = 0u32;
    let mut si = 0usize;
    let mut s_off = 0u32;
    loop {
        let d_len = loop {
            if di >= dsts.len() {
                return;
            }
            let len = dsizes.map_or(1, |s| s[di]);
            if d_off < len {
                break len;
            }
            di += 1;
            d_off = 0;
        };
        let s_len = loop {
            if si >= srcs.len() {
                return;
            }
            let len = ssizes.map_or(1, |s| s[si]);
            if s_off < len {
                break len;
            }
            si += 1;
            s_off = 0;
        };
        let chunk = (d_len - d_off).min(s_len - s_off);
        let d_addr = dsts[di].wrapping_add(d_off as u64 * step);
        let s_addr = srcs[si].wrapping_add(s_off as u64 * step);
        visit(chunk, d_addr, s_addr);
        d_off += chunk;
        if d_off == d_len {
            di += 1;
            d_off = 0;
        }
        s_off += chunk;
        if s_off == s_len {
            si += 1;
            s_off = 0;
        }
    }
}

/// Copy `n` console slots from `src` to `dst` (both in console heaps of one kind): the PC
/// descriptors (2 per view slot) and the slots. False: not two console ranges.
unsafe fn copy_console_slots(this: *mut c_void, n: u32, dst: u64, src: u64, ty: u32) -> bool {
    use super::super::console_heap::{copy_words, copy_words_captured, slot, SAMPLER_SLOT, SLOT};
    if crate::hle::xg::is_xbox_one_mode()
        && super::super::console_heap::copy_sampler_shadow_only(dst, src, n)
    {
        return true;
    }
    let (Some(d0), Some(s0)) = (slot(dst), slot(src)) else { return false };
    if d0.sampler != s0.sampler {
        return false;
    }
    let step = if d0.sampler { SAMPLER_SLOT } else { SLOT } as u64;
    // (slots past a heap's end are left out: what lies there may be another heap's)
    let n = n.min(d0.remaining).min(s0.remaining);
    if n == 0 {
        return true;
    }
    // Where the slots' own descriptors lie one after the other: a run ends with a page of either
    // view heap. Found before the write gate, as a page may have to be made.
    let mut runs = InlineRuns::new(d0, s0);
    if d0.sampler {
        runs.push((d0, s0, n));
    } else {
        let (mut done, mut at) = (0, Some((d0, s0)));
        while let Some((d, s)) = at {
            let run = super::super::console_heap::own_run(&d).min(super::super::console_heap::own_run(&s)).min(n - done);
            runs.push((d, s, run));
            done += run;
            at = if done < n { slot(dst + done as u64 * step).zip(slot(src + done as u64 * step)) } else { None };
        }
    }
    let n = runs.as_slice().iter().map(|r| r.2).sum::<u32>();
    let (
        mut has_shared_dst,
        mut has_shared_src,
        mut has_shared_to_non_shared,
        mut has_shared_to_shared,
        mut has_non_shared_to_shared,
    ) = (false, false, false, false, false);
    let mut stripe_mask = 0u64;
    if !d0.sampler {
        for &(d, s, run) in runs.as_slice() {
            let d_sh = d.shared_srv != 0;
            let s_sh = s.shared_srv != 0;
            has_shared_dst |= d_sh;
            has_shared_src |= s_sh;
            has_shared_to_non_shared |= !d_sh && s_sh;
            has_shared_to_shared |= d_sh && s_sh;
            has_non_shared_to_shared |= d_sh && !s_sh;
            if d_sh {
                add_shared_run_stripes(&mut stripe_mask, &d, run);
            }
            if s_sh {
                add_shared_run_stripes(&mut stripe_mask, &s, run);
            }
        }
    }
    let has_any_shared = has_shared_dst || has_shared_src;
    // Lock order: SLOT_LOCKS (ascending stripe index) -> TRACKED_SRV_WRITES -> SLOT_WRITES -> MADE.
    let _slot_locks = lock_slot_stripes(stripe_mask);
    // Non-shared and untracked shared slots skip `TRACKED_SRV_WRITES` and `TRACKED_SRVS` unless
    // a slot in `runs` is tracked (either shared or CPU staging).
    let any_tracked_slot = !d0.sampler && runs_have_any_tracked_slot(runs.as_slice());
    // (`dead_textures` ends a texture's resource under it: a copy out of the shared heap must not
    // run between its look at the pins and its null views)
    let copies_out = has_shared_to_non_shared && super::super::vram::dead_textures::enabled();
    let _tracked_write_lock = (any_tracked_slot || copies_out).then(super::super::vram::lock_tracked_srv_write).flatten();
    let ty = pc_heap_type(ty);
    // Capture source shared-heap indices, resource names, and retirement generations under
    // `SLOT_WRITES` before the CPU-only descriptor copy only when at least one destination slot
    // publishes into the shared heap (`shared_srv != 0`). Keep registration even when all source
    // slots are non-shared staging slots (`None`) so a placeholder retired between `publish_range`
    // and `republish_copied_srv` is still caught.
    let mut sources = if !has_shared_dst {
        super::super::console_heap::CopySources::empty()
    } else if (n as usize) <= INLINE_COPY_SRC_INDICES {
        let mut src_indices = [None; INLINE_COPY_SRC_INDICES];
        let mut idx = 0usize;
        for &(_, s, run) in runs.as_slice() {
            for j in 0..run {
                src_indices[idx] = (s.shared_srv != 0).then_some(s.index + 2 * j);
                idx += 1;
            }
        }
        super::super::console_heap::capture_copy_sources(&src_indices[..idx])
    } else {
        let mut src_indices = Vec::with_capacity(n as usize);
        for &(_, s, run) in runs.as_slice() {
            for j in 0..run {
                src_indices.push((s.shared_srv != 0).then_some(s.index + 2 * j));
            }
        }
        super::super::console_heap::capture_copy_sources(&src_indices)
    };
    // (nothing finds a view outside the shared heap again: what it is of must not end; one that
    // has ended is still in the source slot's own descriptor, so its copy is made a null view)
    let mut ended = Vec::new();
    if copies_out {
        for &(d, s, run) in runs.as_slice() {
            if d.shared_srv == 0 && s.shared_srv != 0 {
                for j in 0..run {
                    match super::super::console_heap::name_at(s.index + 2 * j) {
                        super::super::console_heap::GONE => ended.push((d.pc_srv + 2 * j as u64 * (d.pc_uav - d.pc_srv), (d.pc_uav - d.pc_srv) as u32)),
                        res => super::super::vram::dead_textures::pin(res),
                    }
                }
            }
        }
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32) = std::mem::transmute(orig_fn(this, 24));
    for (d, s, run) in runs.as_slice() {
        f(this, if d.sampler { *run } else { 2 * run }, d.pc_srv, s.pc_srv, ty);
        if d.sampler {
            if let Some((cmp_run, dst_cmp, src_cmp)) = super::super::console_heap::sampler_cmp_copy_span(d, s, *run) {
                f(this, cmp_run, dst_cmp, src_cmp, ty);
            }
        }
    }
    if !ended.is_empty() {
        if let Some(dev) = ID3D12Device::from_raw_borrowed(&this) {
            for (cpu, inc) in ended {
                super::super::console_heap::fill_null_descriptors(dev, cpu, inc, 1);
            }
        }
    }
    let tracking = !d0.sampler && (has_any_shared || any_tracked_slot) && super::super::vram::srv_tracking_enabled();
    // `materialized_shared_deferred_copies` matches shared->shared deferred copies AND tracked
    // staging->shared copies whose target has an active mip clamp (or staging created clamped),
    // so untracked staging->shared copies still release `sources` immediately during
    // `publish_range_for_copy`.
    let has_tracked_staging_to_shared = has_non_shared_to_shared
        && runs.as_slice().iter().any(|&(d, s, run)| {
            d.shared_srv != 0 && s.shared_srv == 0 && STAGING_TRACKED_SLOTS.may_have_run(&s, run)
        });
    let may_republish_direct = tracking
        && ((has_shared_to_shared && super::super::vram::any_deferred())
            || has_tracked_staging_to_shared);
    if d0.shared_srv != 0 || has_shared_dst {
        super::super::console_heap::publish_range_for_copy(&d0, n, &mut sources, may_republish_direct);
    }
    #[cfg(test)]
    srv_tests::observe_post_publish_in_flight();
    let mut tracked_copies = (tracking && any_tracked_slot).then(|| InlineTrackedCopies::new(s0, d0));
    let mut copied = 0u64;
    for &(run_d, run_s, run) in runs.as_slice() {
        for j in 0..run {
            let k = copied + j as u64;
            let d = advance_view_slot(&run_d, j).or_else(|| slot(dst + k * step));
            let s = advance_view_slot(&run_s, j).or_else(|| slot(src + k * step));
            if let (Some(d), Some(s)) = (d, s) {
                if let Some(copies) = tracked_copies.as_mut() {
                    let (source_words, destination_words) = copy_words_captured(&s, &d);
                    copies.push((s, d, source_words, destination_words));
                } else {
                    copy_words(&s, &d);
                }
            }
        }
        copied += run as u64;
    }
    let mut rebinds = Vec::new();
    if let Some(copies) = tracked_copies {
        let copies = copies.as_slice();
        if has_shared_to_non_shared {
            rebinds = super::super::vram::untracked_deferred_copies(copies);
        }
        let direct_real = if may_republish_direct {
            super::super::vram::materialized_shared_deferred_copies(copies)
        } else {
            Vec::new()
        };
        if direct_real.is_empty() {
            sources.release();
        }
        #[cfg(test)]
        srv_tests::observe_pre_copy_tracked_srvs_in_flight();
        let any_tracked_src = copies.iter().any(|(s, ..)| {
            if s.shared_srv != 0 {
                slot_may_have_tracked_srv(s)
            } else {
                staging_slot_may_have_tracked_srv(s)
            }
        });
        if any_tracked_src {
            for (_, d, _, _) in copies {
                if d.shared_srv != 0 {
                    mark_slot_may_have_tracked_srv(d);
                } else {
                    mark_staging_slot_may_have_tracked_srv(d);
                }
            }
        }
        super::super::vram::copy_tracked_srvs(this as usize, copies);
        if !any_tracked_src {
            for (_, d, _, _) in copies {
                if d.shared_srv != 0 {
                    TRACKED_SLOTS.clear(d);
                }
            }
        }
        if !direct_real.is_empty() {
            if let Some(dev) = ID3D12Device::from_raw_borrowed(&this) {
                let drop_tracked = !super::super::vram::budget_evict_enabled();
                for (dst_slot, placeholder, real_res, mut desc) in direct_real {
                    if let Some(clamped) = super::super::vram::clamp_srv_for_trimmed_target(
                        real_res.as_raw() as usize,
                        desc.as_ref(),
                        || Some(real_res.GetDesc()),
                    ) {
                        desc = Some(clamped);
                    }
                    native_create_srv(dev, real_res.as_raw(), desc.as_ref(), dst_slot.pc_srv);
                    super::super::console_heap::republish_copied_srv(&dst_slot, placeholder, &sources);
                    super::super::vram::clear_points_at_placeholder_for_slot(&dst_slot);
                    let keep_lazy = super::super::vram::should_track_lazy_srv_for_refused_clamp(real_res.as_raw() as usize);
                    let keep_dead = super::super::vram::dead_textures::tracks_srvs_of(placeholder);
                    if drop_tracked && !keep_lazy && !keep_dead && !view_at::tracks_resource(placeholder) {
                        clear_tracked_srv_in_slot(&dst_slot);
                    }
                }
            }
        }
    } else if tracking {
        sources.release();
        #[cfg(test)]
        srv_tests::observe_pre_copy_tracked_srvs_in_flight();
    }
    drop(sources);
    // (materializing takes `TRACKED_SRV_WRITES` itself; drop `_slot_locks` too before rebinding)
    drop(_tracked_write_lock);
    drop(_slot_locks);
    if !rebinds.is_empty() {
        if let Some(dev) = ID3D12Device::from_raw_borrowed(&this) {
            super::super::vram::rebind_deferred_copies(dev, rebinds);
        }
    }
    true
}

/// `UCL_TRACE_FRAME`: the device's descriptor copies (first few, and a count)
fn note_copy_call(what: &str, n: u32, dst: u64, src: u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    if super::super::present::trace_frame() && (k < 4 || k.is_power_of_two()) {
        crate::xlog_info!("frame trace: {what} #{k}: {n} from {src:#x} to {dst:#x}");
    }
}

static MIXED_COPIES: AtomicU64 = AtomicU64::new(0);

fn note_mixed_copy() {
    if MIXED_COPIES.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_warn!("CopyDescriptors (console): range outside the UCL console heaps – copying on the PC only");
    }
}

/// #24 CopyDescriptorsSimple(n, dst, src, type)
pub(super) unsafe extern "system" fn dev_copy_descriptors_simple_x(this: *mut c_void, n: u32, dst: u64, src: u64, ty: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    let ty = pc_heap_type(ty);
    note_copy_call("CopyDescriptorsSimple", n, dst, src);
    if copy_console_slots(this, n, dst, src, ty) {
        return;
    }
    if super::super::console_heap::slot(dst).is_some() || super::super::console_heap::slot(src).is_some() {
        note_mixed_copy();
        return;
    }
    if ty == D3D12_DESCRIPTOR_HEAP_TYPE_DSV.0 as u32 {
        super::super::depth_uav::dsvs_copied(this, n, dst, src);
        super::super::target_uses::dsvs_copied(this, n, dst, src);
    } else if ty == D3D12_DESCRIPTOR_HEAP_TYPE_RTV.0 as u32 {
        super::super::target_uses::rtvs_copied(this, n, dst, src);
        super::super::present::rtvs_copied(this, n, dst, src);
    }
    let f: unsafe extern "system" fn(*mut c_void, u32, u64, u64, u32) = std::mem::transmute(orig_fn(this, 24));
    f(this, n, dst, src, ty);
}

/// First non-empty descriptor handle in a `(handles, sizes)` range pair (`None` if `handles` is
/// empty or every range has size 0).
fn first_non_empty_descriptor_handle(handles: &[u64], sizes: Option<&[u32]>) -> Option<u64> {
    match sizes {
        None => handles.first().copied(),
        Some(sz) => handles
            .iter()
            .zip(sz.iter())
            .find_map(|(&h, &n)| (n > 0).then_some(h)),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyDescriptorsRoute {
    /// Zero descriptors to copy (`nd == 0`, `ns == 0`, null pointers, or all ranges have size 0).
    Empty,
    /// First non-empty destination range is in a console heap: walk ranges in lockstep through
    /// `copy_console_slots` (which handles mixed-source chunks as well).
    ConsoleWalk,
    /// First non-empty destination is a PC heap, while the first non-empty source is a console heap.
    Mixed,
    /// Both sides' first non-empty ranges are PC heaps: forward to native `CopyDescriptors`.
    NativePc,
}

fn classify_copy_descriptors(
    dst_slice: &[u64],
    dsize_slice: Option<&[u32]>,
    src_slice: &[u64],
    ssize_slice: Option<&[u32]>,
    is_console: impl Fn(u64) -> bool,
) -> (CopyDescriptorsRoute, u64, u64) {
    let first_dst = first_non_empty_descriptor_handle(dst_slice, dsize_slice);
    let first_src = first_non_empty_descriptor_handle(src_slice, ssize_slice);
    let log_dst = first_dst.unwrap_or(0);
    let log_src = first_src.unwrap_or(0);
    let (Some(d0), Some(s0)) = (first_dst, first_src) else {
        return (CopyDescriptorsRoute::Empty, log_dst, log_src);
    };
    let route = if is_console(d0) {
        CopyDescriptorsRoute::ConsoleWalk
    } else if is_console(s0) {
        CopyDescriptorsRoute::Mixed
    } else {
        CopyDescriptorsRoute::NativePc
    };
    (route, log_dst, log_src)
}

/// #23 CopyDescriptors(dst ranges, src ranges, type): range by range over console slots.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn dev_copy_descriptors_x(this: *mut c_void, nd: u32, dsts: *const u64, dsizes: *const u32, ns: u32, srcs: *const u64, ssizes: *const u32, ty: u32) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    let ty = pc_heap_type(ty);
    let dst_slice = if nd > 0 && !dsts.is_null() { std::slice::from_raw_parts(dsts, nd as usize) } else { &[] };
    let dsize_slice = (!dst_slice.is_empty() && !dsizes.is_null()).then(|| std::slice::from_raw_parts(dsizes, dst_slice.len()));
    let src_slice = if ns > 0 && !srcs.is_null() { std::slice::from_raw_parts(srcs, ns as usize) } else { &[] };
    let ssize_slice = (!src_slice.is_empty() && !ssizes.is_null()).then(|| std::slice::from_raw_parts(ssizes, src_slice.len()));
    use super::super::console_heap::{slot, SAMPLER_SLOT, SLOT};
    let (route, log_dst, log_src) = classify_copy_descriptors(dst_slice, dsize_slice, src_slice, ssize_slice, |h| slot(h).is_some());
    note_copy_call("CopyDescriptors", nd, log_dst, log_src);
    match route {
        CopyDescriptorsRoute::Empty => return,
        CopyDescriptorsRoute::Mixed => {
            note_mixed_copy();
            return;
        }
        CopyDescriptorsRoute::NativePc => {
            if ty == D3D12_DESCRIPTOR_HEAP_TYPE_DSV.0 as u32 {
                super::super::depth_uav::dsv_ranges_copied(this, nd, dsts, dsizes, ns, srcs, ssizes);
                super::super::target_uses::dsv_ranges_copied(this, nd, dsts, dsizes, ns, srcs, ssizes);
            } else if ty == D3D12_DESCRIPTOR_HEAP_TYPE_RTV.0 as u32 {
                super::super::target_uses::rtv_ranges_copied(this, nd, dsts, dsizes, ns, srcs, ssizes);
                super::super::present::rtv_ranges_copied(this, nd, dsts, dsizes, ns, srcs, ssizes);
            }
            type F = unsafe extern "system" fn(*mut c_void, u32, *const u64, *const u32, u32, *const u64, *const u32, u32);
            let f: F = std::mem::transmute(orig_fn(this, 23));
            return f(this, nd, dsts, dsizes, ns, srcs, ssizes, ty);
        }
        CopyDescriptorsRoute::ConsoleWalk => {}
    }
    // Walk destination and source ranges in lockstep without heap allocation, batching contiguous runs.
    let step = if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER.0 as u32 { SAMPLER_SLOT } else { SLOT } as u64;
    walk_descriptor_copy_ranges(dst_slice, dsize_slice, src_slice, ssize_slice, step, |chunk, d_addr, s_addr| {
        if !copy_console_slots(this, chunk, d_addr, s_addr, ty) {
            note_mixed_copy();
        }
    });
}

/// Default UAV dimension for a texture resource when `CreateUnorderedAccessView` receives a NULL desc.
fn default_uav_dimension(rd: &D3D12_RESOURCE_DESC) -> D3D12_UAV_DIMENSION {
    match rd.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if rd.DepthOrArraySize > 1 { D3D12_UAV_DIMENSION_TEXTURE1DARRAY } else { D3D12_UAV_DIMENSION_TEXTURE1D }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_UAV_DIMENSION_TEXTURE3D,
        _ => {
            if rd.DepthOrArraySize > 1 { D3D12_UAV_DIMENSION_TEXTURE2DARRAY } else { D3D12_UAV_DIMENSION_TEXTURE2D }
        }
    }
}

/// Build an explicit default `D3D12_UNORDERED_ACCESS_VIEW_DESC` matching `rd`'s dimension and
/// array/depth extent with format `fmt` (used when `desc` was NULL and `rd.Format` needed linear/view mapping).
fn default_uav_desc(rd: &D3D12_RESOURCE_DESC, fmt: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let dim = default_uav_dimension(rd);
    let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(fmt as i32),
        ViewDimension: dim,
        ..Default::default()
    };
    match dim {
        D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
            d.Anonymous.Texture1DArray.ArraySize = rd.DepthOrArraySize as u32;
        }
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
            d.Anonymous.Texture2DArray.ArraySize = rd.DepthOrArraySize as u32;
        }
        D3D12_UAV_DIMENSION_TEXTURE3D => {
            d.Anonymous.Texture3D.WSize = rd.DepthOrArraySize as u32;
        }
        _ => {}
    }
    d
}

/// Device #19 wrapper: guards non-depth texture UAVs against sRGB or host-unsupported
/// `D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW` formats (preventing `0x887A0001`)
/// before delegating to `dev_create_uav_x`.
pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_uav_checked_x(
    this: *mut c_void,
    res: *mut c_void,
    counter: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    cpu: u64,
) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    dev_create_uav_checked_inner(this, res, counter, desc, cpu);
}

unsafe fn dev_create_uav_checked_inner(
    this: *mut c_void,
    res: *mut c_void,
    counter: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    cpu: u64,
) {
    let alias_uav_fmt = if !res.is_null() {
        super::super::vram::castable_alias_format(res as usize)
    } else {
        None
    };
    let rd_opt = {
        let materialized_res = super::super::vram::materialized_resource(res as usize);
        resource_desc_for_view(res, materialized_res.as_ref(), alias_uav_fmt)
    };
    if let Some(rd) = rd_opt {
        let is_tex = rd.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
        let has_uav_flag = rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
        if is_tex && has_uav_flag {
            let mut patched = desc.as_ref().copied();
            let raw_fmt = patched.as_ref().map_or(0, |d| d.Format.0 as u32);
            let res_fmt = rd.Format.0 as u32;
            let is_depth = rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0;
            let eff_fmt = if is_depth {
                super::super::depth_uav::native_depth_uav_format(res_fmt, raw_fmt).unwrap_or_else(|| {
                    let mapped_fmt = super::super::device_x::pc_uav_linear_format(if raw_fmt == 0 { res_fmt } else { raw_fmt });
                    super::super::device_x::pc_shader_view_format(res_fmt, mapped_fmt)
                })
            } else {
                let mapped_fmt = super::super::device_x::pc_uav_linear_format(if raw_fmt == 0 { res_fmt } else { raw_fmt });
                super::super::device_x::pc_shader_view_format(res_fmt, mapped_fmt)
            };
            if let Some(c) = patched.as_mut() {
                if eff_fmt != 0 && (eff_fmt != raw_fmt && (raw_fmt != 0 || eff_fmt != res_fmt)) {
                    c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(eff_fmt as i32);
                }
            } else if eff_fmt != 0 && eff_fmt != res_fmt {
                patched = Some(default_uav_desc(&rd, eff_fmt));
            }
            if eff_fmt != 0 && !cached_pc_typed_uav_supported(this, eff_fmt as i32) {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "D3D12.X: CreateUnorderedAccessView format {} (resource fmt {}) lacks TYPED_UNORDERED_ACCESS_VIEW support on this GPU – binding null view",
                        eff_fmt,
                        rd.Format.0
                    );
                }
                let null_dim = desc.as_ref().map_or_else(|| default_uav_dimension(&rd), |d| d.ViewDimension);
                let null_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: null_dim,
                    ..Default::default()
                };
                return dev_create_uav_with_resolved(this, std::ptr::null_mut(), std::ptr::null_mut(), &null_desc, cpu, false, None, None);
            }
            if let Some(ref c) = patched {
                return dev_create_uav_with_resolved(this, res, counter, c as *const _, cpu, false, alias_uav_fmt, rd_opt);
            }
        }
    }
    dev_create_uav_with_resolved(this, res, counter, desc, cpu, false, alias_uav_fmt, rd_opt)
}

/// #21 CreateDepthStencilView: the console's view formats as the PC's (`pc_view_format`).
pub(super) unsafe extern "system" fn dev_create_dsv_x(this: *mut c_void, res: *mut c_void, desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC, cpu: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_DEPTH_STENCIL_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 21));
    let held_real = super::super::vram::materialize_deferred(res as usize, true, super::super::vram::MaterializeWhy::View);
    let pc_res = held_real.as_ref().map_or(res, |r| r.as_raw());
    let rd_opt = ID3D12Resource::from_raw_borrowed(&pc_res).map(|r| r.GetDesc());
    let mut copy = desc.as_ref().copied();
    if let Some(c) = copy.as_mut() {
        if c.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
            if let Some(fmt) = rd_opt.as_ref().and_then(|rd| concrete_depth_format(rd.Format.0)) {
                c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(fmt);
            }
        }
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_target_format(c.Format.0 as u32) as i32);
    }
    // no description: the resource's format – which a depth buffer made typeless
    // (`device_x::pc_resource_desc`) is not one a view can have
    if copy.is_none() {
        copy = rd_opt.as_ref().and_then(default_dsv);
    }
    // `UCL_DUMP_TARGETS`: the depth buffer a DSV names, kept with the RTVs' resources (DSV
    // and RTV handles are in different heaps)
    if super::super::targets::enabled() || super::super::tiny_uav_probe::follow_enabled() {
        super::super::present::note_rtv(cpu as usize, res);
    }
    if super::super::capture::enabled() {
        super::super::capture::note_view(cpu as usize, res as usize, true, copy.as_ref().map(|c| (c as *const D3D12_DEPTH_STENCIL_VIEW_DESC as *const [u32; 6]).read_unaligned()));
    }
    // `UCL_TRACE_FRAME`: the first 64 DSVs of depth buffers at least 1920 wide (flags 1: read-only
    // depth, 2: read-only stencil)
    if super::super::present::trace_frame() {
        if let Some(d) = rd_opt.filter(|d| d.Width >= 1920 && d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0) {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 64 {
                let (vf, flags) = copy.as_ref().map_or((0, 0), |c| (c.Format.0, c.Flags.0));
                // (the buffer's title address: two buffers at one address are one memory on
                // the console – a D16 buffer over the depth plane of a D16S8 one)
                let at = title_address(res as usize).or_else(|| super::super::title_textures::address(res as usize)).map_or(String::new(), |a| format!(", the buffer at {a:#x}"));
                crate::xlog_info!("frame trace: CreateDepthStencilView {cpu:#x} → {res:p} {}x{} PC format {}, view format {vf}, flags {flags:#x}{at}", d.Width, d.Height, d.Format.0);
            }
        }
    }
    let flags = copy.as_ref().map_or(0, |c| c.Flags.0 as u32);
    f(this, pc_res, copy.as_ref().map_or(desc, |c| c as *const _), cpu);
    if super::super::memory_report::tile_telemetry_enabled() && !res.is_null() {
        super::super::vram::note_touch(res as usize, super::super::vram::TOUCH_WRITE);
        if let Some((p, bytes)) = super::super::vram::target_va_bytes(res as usize) {
            super::super::sparse::note_tile_write_range(p, bytes);
        } else if let Some(p) = title_address(res as usize) {
            super::super::sparse::note_tile_write_range(p, 0x1_0000);
        }
    }
    super::super::depth_uav::note_dsv(cpu as usize, res as usize, flags);
    super::super::target_uses::note_depth_view_with_pc(cpu as usize, res as usize, pc_res as usize);
}

/// Concrete depth-stencil format for a typeless depth resource (`device_x::pc_resource_desc`).
fn concrete_depth_format(res_fmt: i32) -> Option<i32> {
    match res_fmt {
        19 => Some(20),
        39 => Some(40),
        44 => Some(45),
        53 => Some(55),
        _ => None,
    }
}

/// The view a DSV without a description has, for a depth buffer `pc_resource_desc` made
/// typeless (None: the resource's own format is a depth one, or unsupported dimension).
fn default_dsv(d: &D3D12_RESOURCE_DESC) -> Option<D3D12_DEPTH_STENCIL_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let format = concrete_depth_format(d.Format.0)?;
    let mut v = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT(format), ..Default::default() };
    let slices = u32::from(d.DepthOrArraySize);
    match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if slices > 1 {
                v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1DARRAY;
                v.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices };
            } else {
                v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE1D;
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            match (d.SampleDesc.Count > 1, slices > 1) {
                (true, true) => {
                    v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                    v.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV { FirstArraySlice: 0, ArraySize: slices };
                }
                (true, false) => v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS,
                (false, true) => {
                    v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
                    v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: 0, ArraySize: slices };
                }
                (false, false) => v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D,
            }
        }
        _ => return None,
    }
    Some(v)
}

/// A shader view `v` (None: the resource's default one) of `rd` with the PC's format names
/// (`device_x::pc_shader_view_format`) – None: as it is.
fn pc_srv(rd: &D3D12_RESOURCE_DESC, v: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    if rd.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return None;
    }
    let rf = rd.Format.0 as u32;
    let mut out = match v {
        Some(v) => *v,
        None => {
            // only a typeless depth buffer needs a description of its own
            if !matches!(rf, 19 | 39 | 44 | 53) {
                return None;
            }
            let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC { Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
            let slices = u32::from(rd.DepthOrArraySize);
            // a multisampled depth buffer has only the MS view dimensions
            match (rd.SampleDesc.Count > 1, slices > 1) {
                (true, true) => {
                    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                    v.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: slices };
                }
                (true, false) => v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS,
                (false, true) => {
                    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                    v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: slices, ..Default::default() };
                }
                (false, false) => {
                    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                    v.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: u32::MAX, ..Default::default() };
                }
            }
            v
        }
    };
    if out.ViewDimension == D3D12_SRV_DIMENSION_BUFFER || out.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
        return None;
    }
    let f = super::super::device_x::pc_shader_view_format(rf, out.Format.0 as u32);
    let stencil = super::super::device_x::stencil_view(rf, f);
    if v.is_some() && f == out.Format.0 as u32 && !stencil {
        return None;
    }
    out.Format = DXGI_FORMAT(f as i32);
    // the PC reads stencil from plane 1; the console's view of it is plane 0 in a stencil format
    if stencil {
        if out.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D {
            out.Anonymous.Texture2D.PlaneSlice = 1;
        } else if out.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY {
            out.Anonymous.Texture2DArray.PlaneSlice = 1;
        }
    }
    Some(out)
}

/// An empty acceleration structure of UCL's own in unified memory (`UCL_BVH_EMPTY`): a header
/// whose root is a box32 node with no child, so a traversal ends at the root.
fn empty_bvh() -> Option<u64> {
    static AT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        let p = crate::gpu::uma::get()?.alloc(0x1_0000, 0x1_0000)?;
        let data = crate::gpu::bvh::empty().data;
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        Some(p as u64)
    })
}

fn pin_srv_and_consume_lease(
    res: usize,
    flag: view_at::PinFlags,
    lease: &mut Option<view_at::ViewAtLease>,
) {
    if res == 0 {
        return;
    }
    let release_lease = lease.as_ref().is_some_and(|l| l.is_leased_for(res));
    if view_at::pin_and_release_lease(res, flag, release_lease) {
        if let Some(l) = lease.as_mut() {
            l.disarm();
        }
    }
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn dev_create_srv_x(this: *mut c_void, res: *mut c_void, desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC, cpu: u64) {
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    dev_create_srv_inner(this, res, desc, cpu, None);
}

/// Default SRV description for a promoted sRGB texture (`29 -> 27`, `91 -> 90`) when the title
/// passes a NULL desc or `DXGI_FORMAT_UNKNOWN`.
fn default_srv_desc_with_format(rd: &D3D12_RESOURCE_DESC, fmt: u32) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(fmt as i32),
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    let slices = u32::from(rd.DepthOrArraySize);
    match rd.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if slices > 1 {
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
                v.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: slices, ..Default::default() };
            } else {
                v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
                v.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: u32::MAX, ..Default::default() };
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            match (rd.SampleDesc.Count > 1, slices > 1) {
                (true, true) => {
                    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
                    v.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: slices };
                }
                (true, false) => v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS,
                (false, true) => {
                    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                    v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: u32::MAX, ArraySize: slices, ..Default::default() };
                }
                (false, false) => {
                    v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                    v.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: u32::MAX, ..Default::default() };
                }
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            v.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: u32::MAX, ..Default::default() };
        }
        _ => return None,
    }
    Some(v)
}

/// If a resource resolved to a castable alias after initial SRV desc setup (e.g. after
/// `materialize_deferred` or concurrent reverse-deferred attachment), synthesize a default SRV
/// desc when `desc` is `None` OR fill `Format = afmt` when `desc` is non-NULL with
/// `DXGI_FORMAT_UNKNOWN`, then normalize via `pc_view_format` / `pc_srv` (and `cube_as_cube_array`
/// when writing a console descriptor slot).
unsafe fn fill_late_castable_srv_desc(
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    real_res: Option<&ID3D12Resource>,
    afmt: u32,
    rewrite_cube: bool,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};
    let mut v = match desc {
        None => {
            let real = real_res?;
            let mut rd = real.GetDesc();
            rd.Format = DXGI_FORMAT(afmt as i32);
            default_srv_desc_with_format(&rd, afmt)?
        }
        Some(d) if d.Format == DXGI_FORMAT_UNKNOWN => {
            let mut c = *d;
            c.Format = DXGI_FORMAT(afmt as i32);
            c
        }
        Some(_) => return None,
    };
    v.Format = DXGI_FORMAT(super::super::device_x::pc_view_format(v.Format.0 as u32) as i32);
    if let Some(real) = real_res {
        let mut rd = real.GetDesc();
        rd.Format = DXGI_FORMAT(afmt as i32);
        if let Some(pv) = pc_srv(&rd, Some(&v)) {
            v = pv;
        }
    }
    if rewrite_cube {
        if let Some(c) = cube_as_cube_array(&v) {
            v = c;
        }
    }
    Some(v)
}

/// Internal `vram::note_touch` bit (`vram::levels::TOUCH_UNTRACKED_SRV`) marking a texture as
/// having an untracked SRV escape hatch so Layer 4B live fine-mip eviction fails closed on it.
const UNTRACKED_SRV_TOUCH_BIT: u8 = 1 << 7;

#[inline]
#[track_caller]
fn mark_vram_untracked_srv(resource: usize) {
    if resource != 0 {
        super::super::vram::note_touch(resource, UNTRACKED_SRV_TOUCH_BIT);
    }
}

#[inline]
unsafe fn is_texture_srv_desc(desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC) -> bool {
    desc.as_ref().is_none_or(|v| {
        v.ViewDimension != D3D12_SRV_DIMENSION_BUFFER
            && v.ViewDimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
    })
}

unsafe fn dev_create_srv_inner(
    this: *mut c_void,
    res: *mut c_void,
    desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    cpu: u64,
    mut lease: Option<view_at::ViewAtLease>,
) {
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 18));
    let mut castable_fmt = super::super::vram::castable_alias_format(res as usize);
    let mut materialized_res = super::super::vram::materialized_resource(res as usize);
    let format_override = super::super::device_x::promoted_srgb_format(res as usize).or(castable_fmt);
    let rdesc_init = resource_desc_for_view(res, materialized_res.as_ref(), castable_fmt);
    let mut copy = desc.as_ref().copied();
    if copy.is_none() {
        if let Some(fmt) = format_override {
            copy = rdesc_init.as_ref().and_then(|rd| default_srv_desc_with_format(rd, fmt));
        }
    }
    if let Some(c) = copy.as_mut() {
        if c.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
            if let Some(fmt) = format_override {
                c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(fmt as i32);
            }
        }
        c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_view_format(c.Format.0 as u32) as i32);
        if res.is_null()
            && c.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN
            && view_dim_to_image_type(c.ViewDimension.0).is_some()
        {
            c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
        }
    }
    // a depth buffer's view in the formats the PC has for it (a D24S8 format itself, R16_UNORM of
    // a D16S8 buffer …: an invalid call, the device removed)
    if let Some(v) = rdesc_init.as_ref().and_then(|rd| pc_srv(rd, copy.as_ref())) {
        copy = Some(v);
    }
    let desc = copy.as_ref().map_or(desc, |c| c as *const _);
    let Some(slot) = super::super::console_heap::slot(cpu) else {
        let tex_srv = is_texture_srv_desc(desc);
        if tex_srv {
            mark_vram_untracked_srv(res as usize);
        }
        pin_srv_and_consume_lease(res as usize, view_at::PinFlags::NO_CONSOLE_SLOT, &mut lease);
        super::super::vram::dead_textures::pin(res as usize);
        let held_real = super::super::vram::materialize_deferred(res as usize, false, super::super::vram::MaterializeWhy::View);
        let pc_res = held_real.as_ref().map_or(res, |r| r.as_raw());
        if tex_srv && pc_res != res {
            mark_vram_untracked_srv(pc_res as usize);
        }
        let desc_real = held_real.as_ref().or(materialized_res.as_ref());
        if castable_fmt.is_none() {
            castable_fmt = super::super::vram::castable_alias_format(res as usize);
        }
        let mut late_no_slot_desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC> = None;
        let desc = if let Some(afmt) = castable_fmt {
            if let Some(filled) = fill_late_castable_srv_desc(desc.as_ref(), desc_real, afmt, false) {
                late_no_slot_desc.insert(filled) as *const _
            } else {
                desc
            }
        } else {
            desc
        };
        let mip_clamped = if !res.is_null() {
            super::super::vram::prepare_and_note_srv_for_mip_trim(res as usize, desc.as_ref(), || {
                resource_desc_for_view(res, desc_real, castable_fmt)
            })
        } else {
            None
        };
        let desc = mip_clamped.as_ref().map_or(desc, |v| v as *const _);
        // A guest may receive native handles when its heap cannot be registered in UMA.
        // Adjust only that path. The ordinary console-slot V# must stay title-relative.
        let pc = native_srv::native(desc.as_ref(), rdesc_init.as_ref(), res as usize, pc_res as usize, cpu);
        return f(this, pc_res, pc.as_ref().map_or(desc, |p| p as *const _), cpu);
    };
    // Non-shared console slots cannot be tracked/rewritten via `GLOBAL`; pin view-at resources
    // and materialize deferred textures upfront.
    let mut non_shared_alias_desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC> = None;
    let desc = if slot.shared_srv == 0 {
        let tex_srv = is_texture_srv_desc(desc);
        if tex_srv {
            mark_vram_untracked_srv(res as usize);
        }
        pin_srv_and_consume_lease(res as usize, view_at::PinFlags::NON_SHARED_SLOT, &mut lease);
        super::super::vram::dead_textures::pin(res as usize);
        if super::super::vram::is_deferred(res as usize) {
            if let Some(real) = super::super::vram::materialize_deferred(res as usize, false, super::super::vram::MaterializeWhy::View) {
                materialized_res = Some(real);
            }
            if tex_srv {
                if let Some(ref real) = materialized_res {
                    mark_vram_untracked_srv(real.as_raw() as usize);
                }
            }
            if castable_fmt.is_none() {
                castable_fmt = super::super::vram::castable_alias_format(res as usize);
            }
            if let Some(afmt) = castable_fmt {
                if let Some(filled) = fill_late_castable_srv_desc(desc.as_ref(), materialized_res.as_ref(), afmt, false) {
                    non_shared_alias_desc.insert(filled) as *const _
                } else {
                    desc
                }
            } else {
                desc
            }
        } else {
            desc
        }
    } else {
        desc
    };
    let is_bvh = desc.as_ref().is_some_and(|v| v.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE);
    // Placed buffers with `buffer_delta != 0` can have unaligned structured offsets on the PC
    // backing; write a valid null PC buffer SRV so `slot.pc_srv` and `GLOBAL` never keep a stale
    // descriptor while translated shaders read the exact UMA address via `buffer_view` below.
    let buf_delta_null = !is_bvh
        && desc
            .as_ref()
            .is_some_and(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && buffer_delta(res as usize) != 0);
    let known_view_at = lease.as_ref().is_some_and(|l| l.is_leased_for(res as usize));
    let mut slot_lock = (slot.shared_srv != 0).then(|| lock_slot_stripe(&slot));
    let may_track_res = !res.is_null()
        && (super::super::vram::is_deferred(res as usize)
            || known_view_at
            || super::super::vram::should_track_lazy_srv_for_refused_clamp(res as usize)
            || ((super::super::vram::budget_evict_enabled()
                || super::super::vram::has_any_refused_mip_clamp()
                || (super::super::vram::refused_mip_clamp_enabled()
                    && super::super::vram::local_budget_any_active()))
                && super::super::vram::is_placed_texture(res as usize))
            || view_at::tracks_resource(res as usize));
    let may_track_staging = slot.shared_srv == 0
        && !res.is_null()
        && !is_bvh
        && !buf_delta_null
        && is_texture_srv_desc(desc)
        && (may_track_res || materialized_res.is_some());
    let mut tracked_write_lock = if is_bvh
        || buf_delta_null
        || (slot.shared_srv != 0 && !may_track_res)
        || (slot.shared_srv == 0 && !may_track_staging)
    {
        take_tracked_write_if_needed(&slot)
    } else {
        let lock = super::super::vram::lock_tracked_srv_write();
        if slot.shared_srv != 0 {
            if slot_may_have_tracked_srv(&slot) {
                clear_tracked_srv_in_slot(&slot);
            }
        } else if staging_slot_may_have_tracked_srv(&slot) {
            super::super::vram::clear_tracked_srv(&slot);
        }
        lock
    };
    // Raytracing acceleration structure SRV (pResource == NULL, Location == console GPU VA):
    // translated shaders read BVH nodes from UMA (`bvh_intersect`), never from a PC DXR SRV,
    // so write the RDNA2 BVH descriptor directly and skip forwarding the console VA to PC.
    if is_bvh {
        if let Some(v) = desc.as_ref() {
            let va = v.Anonymous.RaytracingAccelerationStructure.Location;
            // in a GPU view: its tiles are asked for from the root's on (the size is not known; the
            // build wrote the nodes through views that asked for theirs, and a buffer placed there
            // has all its tiles)
            let view = super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::Bvh, va, 0x1_0000);
            let in_uma = va != 0 && (view || crate::gpu::uma::get().is_some_and(|u| u.contains(va as usize)));
            // `UCL_BVH_EMPTY=1` (a test): every acceleration structure is an empty one – the application's
            // rays hit nothing. Tells what its ray tracing shaders do to the picture and the device.
            static EMPTY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let empty = *EMPTY.get_or_init(|| {
                let on = std::env::var("UCL_BVH_EMPTY").is_ok_and(|v| v.trim() == "1");
                if on {
                    crate::xlog_info!("D3D12.X: UCL_BVH_EMPTY: acceleration structures are given to the shaders as empty ones");
                }
                on
            });
            if in_uma && !empty {
                // and what rays read past it: the rest of the top level, its bottom levels, the
                // parent pointers (`bvh_tile_demand`; `UCL_BVH_WALK=0`: the 64 KiB above only)
                super::super::bvh_tile_demand::view_made(va);
                let w = crate::gpu::desc::bvh_words(va, true);
                return super::super::console_heap::write(&slot, &[w[0], w[1], w[2], w[3], 0, 0, 0, 0]);
            }
            // (an all-zero descriptor is no empty structure: the shader reads its root at 0x30 of
            // window 0)
            if let Some(at) = empty.then(empty_bvh).flatten() {
                let w = crate::gpu::desc::bvh_words(at, true);
                return super::super::console_heap::write(&slot, &[w[0], w[1], w[2], w[3], 0, 0, 0, 0]);
            }
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: CreateShaderResourceView(RAYTRACING_ACCELERATION_STRUCTURE) at {va:#x} is not in unified memory – writing empty BVH descriptor");
            }
            super::super::va_checks::note(
                super::super::va_checks::Site::DescBvh,
                super::super::va_checks::Reason::Zero,
                || super::super::va_checks::Detail {
                    console: va,
                    pc: 0,
                    bytes: 0,
                    cover: super::super::va_checks::Cover::None,
                    list: 0,
                    label: 0,
                    cause: Some("non_uma_bvh_zero_fallback"),
                },
            );
            return super::super::console_heap::write(&slot, &[0; 8]);
        }
    }
    // translated shaders declare every cube T# as a TextureCubeArray: a title's TEXTURECUBE
    // view becomes the cube array of that one cube (a dimension mismatch is undefined in D3D12)
    let cube = desc.as_ref().and_then(cube_as_cube_array);
    let base_desc = cube.as_ref().map_or(desc, |v| v as *const _);
    // Under VRAM pressure or after top-mip trimming, atomically clamp SRV minimum LOD and record
    // the resulting SRV's minimum readable mip before PC view creation, deferred tracking, and T#
    // emission so shaders never sample unmapped top mips and concurrent trimming cannot race.
    let (mut mip_clamped, mut refused_mip_track) = if !res.is_null() && !buf_delta_null {
        super::super::vram::prepare_and_note_srv_for_mip_trim_status(res as usize, base_desc.as_ref(), || {
            resource_desc_for_view(res, materialized_res.as_ref(), castable_fmt)
        })
    } else {
        (None, false)
    };
    let mut desc = mip_clamped.as_ref().map_or(base_desc, |v| v as *const _);
    let mut tracked_base_desc = base_desc;
    let mut late_alias_desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC> = None;
    let mut late_tracked_alias_desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC> = None;
    let mut deferred_track = false;
    let mut points_at_placeholder = false;
    if buf_delta_null {
        let null_buf = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        f(this, std::ptr::null_mut(), &null_buf, slot.pc_srv);
        super::super::console_heap::publish(&slot, false, 0);
    } else {
        let mut action = super::super::vram::resolve_deferred_for_srv_counting(res as usize, desc.as_ref(), true);
        if matches!(action, super::super::vram::DeferredSrvAction::NeedMaterialize) {
            drop(tracked_write_lock.take());
            drop(slot_lock.take());
            let _ = super::super::vram::materialize_deferred(res as usize, false, super::super::vram::MaterializeWhy::View);
            if slot.shared_srv != 0 {
                slot_lock = Some(lock_slot_stripe(&slot));
                let still_tracks = !res.is_null()
                    && (super::super::vram::is_deferred(res as usize)
                        || known_view_at
                        || super::super::vram::should_track_lazy_srv_for_refused_clamp(res as usize)
                        || ((super::super::vram::budget_evict_enabled()
                            || super::super::vram::has_any_refused_mip_clamp()
                            || (super::super::vram::refused_mip_clamp_enabled()
                                && super::super::vram::local_budget_any_active()))
                            && super::super::vram::is_placed_texture(res as usize))
                        || view_at::tracks_resource(res as usize));
                tracked_write_lock = if !still_tracks {
                    take_tracked_write_if_needed(&slot)
                } else {
                    let lock = super::super::vram::lock_tracked_srv_write();
                    if slot_may_have_tracked_srv(&slot) {
                        clear_tracked_srv_in_slot(&slot);
                    }
                    lock
                };
            } else if may_track_staging {
                let lock = super::super::vram::lock_tracked_srv_write();
                if staging_slot_may_have_tracked_srv(&slot) {
                    super::super::vram::clear_tracked_srv(&slot);
                }
                tracked_write_lock = lock;
            } else {
                tracked_write_lock = take_tracked_write_if_needed(&slot);
            }
            materialized_res = super::super::vram::materialized_resource(res as usize);
            castable_fmt = super::super::vram::castable_alias_format(res as usize);
            if let Some(afmt) = castable_fmt {
                if let Some(filled) = fill_late_castable_srv_desc(tracked_base_desc.as_ref(), materialized_res.as_ref(), afmt, true) {
                    tracked_base_desc = late_alias_desc.insert(filled) as *const _;
                }
            }
            // Re-run atomic clamp + min-mip note against the newly materialized target in case
            // an upload or pressure trim ran while `tracked_write_lock` was released.
            let (reclamped, refused_now) = super::super::vram::prepare_and_note_srv_for_mip_trim_status(
                res as usize,
                tracked_base_desc.as_ref(),
                || resource_desc_for_view(res, materialized_res.as_ref(), castable_fmt),
            );
            refused_mip_track = refused_now;
            desc = match reclamped {
                Some(clamped) => mip_clamped.insert(clamped) as *const _,
                None => tracked_base_desc,
            };
            action = super::super::vram::resolve_deferred_for_srv_counting(res as usize, desc.as_ref(), false);
        }
        deferred_track = matches!(
            action,
            super::super::vram::DeferredSrvAction::Deferred(_) | super::super::vram::DeferredSrvAction::NeedMaterialize
        );
        points_at_placeholder = matches!(action, super::super::vram::DeferredSrvAction::Deferred(_));
        let ticket = super::super::console_heap::capture_publish_ticket_for_slot(&slot, res as usize);
        match action {
            super::super::vram::DeferredSrvAction::NotDeferred => {
                f(this, res, desc, slot.pc_srv);
                super::super::console_heap::publish_with_ticket(&slot, false, ticket);
            }
            super::super::vram::DeferredSrvAction::NeedMaterialize => {
                // Materialization failed (e.g. OOM on `small_tex` staying placeholder): NEVER pass
                // the 4x4 placeholder handle with an incompatible unclamped SRV desc — emit a valid
                // null SRV (or cyan 1x1 marker ONLY if `is_deferred_ended`, `rev#4226` #5).
                let cyan = if super::super::vram::dead_textures::markers_enabled()
                    && super::super::vram::is_deferred_ended(res as usize)
                {
                    unsafe { super::super::vram::dead_textures::cyan_marker_for_device(this) }
                } else {
                    None
                };
                if let Some(cyan_tex) = cyan {
                    let mdesc = super::super::vram::dead_textures::marker_srv_desc_for(desc.as_ref());
                    f(this, cyan_tex.as_raw(), &mdesc, slot.pc_srv);
                    super::super::console_heap::publish_with_ticket(&slot, false, ticket);
                    super::super::vram::dead_textures::note_marker_cyan_write();
                } else {
                    let mut null_srv = if !desc.is_null() {
                        *desc
                    } else {
                        D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: 1,
                                    PlaneSlice: 0,
                                    ResourceMinLODClamp: 0.0,
                                },
                            },
                        }
                    };
                    if null_srv.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN {
                        null_srv.Format = super::super::vram::deferred_desc(res as usize)
                            .map(|d| d.Format)
                            .filter(|f| f.0 != 0)
                            .unwrap_or(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM);
                    }
                    if null_srv.ViewDimension == D3D12_SRV_DIMENSION_UNKNOWN {
                        null_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                        null_srv.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        };
                    }
                    f(this, std::ptr::null_mut(), &null_srv, slot.pc_srv);
                    super::super::console_heap::publish_with_ticket(&slot, false, ticket);
                }
            }
            super::super::vram::DeferredSrvAction::Materialized(real_res) => {
                if castable_fmt.is_none() {
                    castable_fmt = super::super::vram::castable_alias_format(res as usize);
                }
                if let Some(afmt) = castable_fmt {
                    if let Some(filled) = fill_late_castable_srv_desc(desc.as_ref(), Some(&real_res), afmt, true) {
                        desc = late_alias_desc.insert(filled) as *const _;
                    }
                    if refused_mip_track {
                        if let Some(filled) = fill_late_castable_srv_desc(tracked_base_desc.as_ref(), Some(&real_res), afmt, true) {
                            tracked_base_desc = late_tracked_alias_desc.insert(filled) as *const _;
                        }
                    } else {
                        tracked_base_desc = desc;
                    }
                }
                f(this, real_res.as_raw(), desc, slot.pc_srv);
                super::super::console_heap::publish_with_ticket(&slot, false, ticket);
                materialized_res = Some(real_res);
            }
            super::super::vram::DeferredSrvAction::Deferred(clamped) => {
                if super::super::vram::dead_textures::markers_enabled()
                    && super::super::vram::is_deferred_ended(res as usize)
                {
                    if let Some(cyan_tex) = unsafe { super::super::vram::dead_textures::cyan_marker_for_device(this) } {
                        let mdesc = super::super::vram::dead_textures::marker_srv_desc_for(desc.as_ref());
                        f(this, cyan_tex.as_raw(), &mdesc, slot.pc_srv);
                        super::super::console_heap::publish_with_ticket(&slot, false, ticket);
                        super::super::vram::dead_textures::note_marker_cyan_write();
                    } else {
                        f(this, res, &clamped, slot.pc_srv);
                        super::super::console_heap::publish_with_ticket(&slot, false, ticket);
                    }
                } else {
                    f(this, res, &clamped, slot.pc_srv);
                    super::super::console_heap::publish_with_ticket(&slot, false, ticket);
                }
            }
        }
    }
    let _slot_lock = slot_lock;
    let _tracked_write_lock = tracked_write_lock;
    super::super::console_heap::note_resource(&slot, res as usize);
    if res.is_null() || desc.as_ref().is_some_and(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        super::super::lut3d::slot_reused(slot.index, cpu, res as usize, || format!("a shader resource view of {res:p} (a buffer or none)"));
    }
    if !res.is_null() && super::super::memory_report::enabled() {
        super::super::vram::note_srv(res as usize, desc.as_ref());
    }
    if super::super::present::trace_frame() && super::super::title_textures::address(res as usize).is_some() {
        static N: AtomicU64 = AtomicU64::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 24 {
            let rd = resource_desc_for_view(res, materialized_res.as_ref(), castable_fmt);
            let v = desc.as_ref().map(|v| (v.Format.0, v.ViewDimension.0, v.Shader4ComponentMapping, v.Anonymous.Texture2D.MostDetailedMip, v.Anonymous.Texture2D.MipLevels, v.Anonymous.Texture2D.ResourceMinLODClamp));
            crate::xlog_info!(
                "frame trace: SRV of title texture {res:p} {:?}: view (format, dimension, mapping, mip, mips, clamp) {v:x?}",
                rd.map(|d| (d.Width, d.Height, d.Format.0, d.MipLevels, d.Flags.0))
            );
        }
    }
    let Some(_r) = ID3D12Resource::from_raw_borrowed(&res) else {
        // A null image SRV was already created and published at `slot.index`. Writing `[0; 8]`
        // would point shaders at `ResourceDescriptorHeap[0]` (memory window 0 / uninitialized),
        // so write a valid T# referencing `slot.index` with the view's format class and type.
        if let Some(v) = desc.as_ref() {
            if let Some(ty) = view_dim_to_image_type(v.ViewDimension.0) {
                let fmt = view_tsharp_format(v.Format);
                let depth = if ty == crate::gpu::desc::ImageType::Cube { 6 } else { 1 };
                return super::super::console_heap::write(&slot, &crate::gpu::desc::ucl_image_for_view(slot.index, fmt, ty, 1, 1, depth, 1));
            }
        }
        return super::super::console_heap::write(&slot, &[0; 8]);
    };
    if let Some(v) = desc.as_ref().filter(|v| v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        super::super::console_heap::write(&slot, &buffer_view(res as usize, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw));
    } else {
        let rdesc = resource_desc_for_view(res, materialized_res.as_ref(), castable_fmt).unwrap();
        super::super::lut3d::viewed(res as usize, &rdesc, desc.as_ref(), slot.index, cpu);
        if super::super::tiny_uav_probe::follow_enabled() {
            let va = title_address(res as usize)
                .or_else(|| super::super::title_textures::address(res as usize))
                .or_else(|| super::super::vram::target_va_bytes(res as usize).map(|(p, _)| p))
                .unwrap_or(0) as u64;
            super::super::tiny_uav_probe::note_srv_texture(slot.index, res as usize, va, &rdesc, desc.as_ref());
        }
        let tracked_view_desc = if refused_mip_track { tracked_base_desc } else { desc };
        if let Some(t) = srv_tsharp_from_desc(slot.index, &rdesc, tracked_view_desc.as_ref()) {
            super::super::console_heap::write(&slot, &t);
            #[cfg(test)]
            view_at::run_test_between_hit_and_track(res as usize);
            let known_view_at = lease.as_ref().is_some_and(|l| l.is_leased_for(res as usize));
            let keep_lazy_refused = super::super::vram::should_track_lazy_srv_for_refused_clamp(
                materialized_res.as_ref().map_or(res as usize, |r| r.as_raw() as usize),
            );
            let need_track_res = known_view_at
                || deferred_track
                || refused_mip_track
                || keep_lazy_refused
                || super::super::vram::dead_textures::tracks_srvs_of(res as usize)
                || view_at::tracks_resource(res as usize)
                || (super::super::vram::budget_evict_enabled()
                    && super::super::vram::is_placed_texture(res as usize));
            let need_track = slot.shared_srv != 0
                && super::super::vram::srv_tracking_enabled()
                && need_track_res;
            let need_track_staging = slot.shared_srv == 0
                && super::super::vram::srv_tracking_enabled()
                && (need_track_res || materialized_res.is_some());
            if need_track {
                mark_slot_may_have_tracked_srv(&slot);
                if super::super::vram::track_srv_with_lease_and_placeholder(
                    this as usize,
                    res as usize,
                    &slot,
                    tracked_view_desc.as_ref().copied(),
                    t,
                    known_view_at,
                    known_view_at,
                    points_at_placeholder,
                ) {
                    if let Some(l) = lease.as_mut() {
                        l.disarm();
                    }
                }
            } else if need_track_staging {
                mark_staging_slot_may_have_tracked_srv(&slot);
                let _ = super::super::vram::track_srv_with_lease_and_placeholder(
                    this as usize,
                    res as usize,
                    &slot,
                    tracked_view_desc.as_ref().copied(),
                    t,
                    false,
                    false,
                    points_at_placeholder,
                );
                // Keep Layer 4B fail-closed untracked pin on the materialized backing too in case
                // the title copies CPU staging memory without calling `CopyDescriptors`.
                if let Some(ref real) = materialized_res {
                    mark_vram_untracked_srv(real.as_raw() as usize);
                }
            } else {
                // Fail-closed pin: this texture SRV escaped `TRACKED_SRVS` (e.g. non-shared slot,
                // created before lazy registration, or SRV tracking off).
                mark_vram_untracked_srv(res as usize);
                if let Some(ref real) = materialized_res {
                    mark_vram_untracked_srv(real.as_raw() as usize);
                }
            }
            return;
        }
        note_buffer_view();
        super::super::console_heap::write(&slot, &[0; 8]);
    }
    if is_texture_srv_desc(desc) {
        mark_vram_untracked_srv(res as usize);
        if let Some(ref real) = materialized_res {
            mark_vram_untracked_srv(real.as_raw() as usize);
        }
    }
    pin_srv_and_consume_lease(res as usize, view_at::PinFlags::NO_TSHARP, &mut lease);
}

/// A TEXTURECUBE view as the TEXTURECUBEARRAY of its one cube (None: any other view).
fn cube_as_cube_array(v: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    if v.ViewDimension != D3D12_SRV_DIMENSION_TEXTURECUBE {
        return None;
    }
    // SAFETY: the union member the view dimension names
    let c = unsafe { v.Anonymous.TextureCube };
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                MostDetailedMip: c.MostDetailedMip,
                MipLevels: c.MipLevels,
                First2DArrayFace: 0,
                NumCubes: 1,
                ResourceMinLODClamp: c.ResourceMinLODClamp,
            },
        },
        ..*v
    })
}

/// The PC part of a resource desc (`D3D12_RESOURCE_DESC`, 0x38 bytes) as `resource_at` keys it:
/// its two padding gaps, after `Dimension` (@0x4..0x8) and after `Flags` (@0x34..0x38), are zero,
/// so whatever a title leaves there does not make a new resource for the same view.
pub(super) fn view_at_key(mut x: [u8; 0x38]) -> [u8; 0x38] {
    x[0x4..0x8].fill(0);
    x[0x34..].fill(0);
    x
}

/// device #70 (a retail game): a shader resource view of memory, without a resource object:
/// (resource desc, { the PC's SRV desc; GPU address @0x28; … }, destination).
pub(super) unsafe extern "system" fn dev_create_srv_at_x(this: *mut c_void, rdesc: *const u8, view: *const u8, cpu: u64) {
    if view.is_null() || !crate::gpu::shader::readable(view as usize, 0x40) {
        return;
    }
    let va = (view.add(0x28) as *const u64).read_unaligned();
    let v = (view as *const D3D12_SHADER_RESOURCE_VIEW_DESC).read_unaligned();
    if v.ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
        let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
        let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
        let Some(slot) = super::super::console_heap::slot(cpu) else { return };
        let _slot_guard = begin_untracked_slot_overwrite(&slot);
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        let (words, at, len) = buffer_words_at_checked(Some(super::super::va_checks::Site::DescBufferSrv), va, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        mark_descriptor_buffer_hot(at, len);
        super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::ViewAt, at, len);
        return super::super::console_heap::write(&slot, &words);
    }
    let lease = view_at::resource_at_pinned(this, rdesc, va, view_at::PinFlags::NONE);
    let r = lease.raw();
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    dev_create_srv_inner(this, r, &v, cpu, Some(lease));
}

/// device #71: the same for an unordered access view ({ the PC's UAV desc; GPU address @0x28;
/// the counter's address @0x30; … }).
pub(super) unsafe extern "system" fn dev_create_uav_at_x(this: *mut c_void, rdesc: *const u8, view: *const u8, cpu: u64) {
    if view.is_null() || !crate::gpu::shader::readable(view as usize, 0x40) {
        return;
    }
    let va = (view.add(0x28) as *const u64).read_unaligned();
    let v = (view as *const D3D12_UNORDERED_ACCESS_VIEW_DESC).read_unaligned();
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailViewDescriptor);
    if v.ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
        let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
        let Some(slot) = super::super::console_heap::slot(cpu) else { return };
        let _slot_guard = begin_untracked_slot_overwrite(&slot);
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        let (words, at, len) = buffer_words_at_checked(Some(super::super::va_checks::Site::DescBufferUav), va, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        if super::super::tiny_uav_probe::enabled() {
            let stride = if raw { 0 } else { b.StructureByteStride };
            let fmt = crate::gpu::desc::gfx10_format(v.Format).unwrap_or(22);
            super::super::tiny_uav_probe::note_uav_buffer(at, len, stride, fmt, v.Format);
        }
        super::super::sparse::note_gpu_write_range(at as usize, usize::try_from(len).unwrap_or(usize::MAX));
        mark_descriptor_buffer_hot(at, len);
        super::super::gpu_view_demand::want(super::super::gpu_view_demand::Path::ViewAt, at, len);
        return super::super::console_heap::write(&slot, &words);
    }
    if !rdesc.is_null() && va != 0 && crate::gpu::shader::readable(rdesc as usize, 0x38) {
        let x = view_at_key((rdesc as *const [u8; 0x38]).read_unaligned());
        if let Some(native_res) = super::super::depth_uav::lease_live_native_at(va as usize, &x) {
            let r = native_res.as_raw();
            let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
            dev_create_uav_inner(this, r, std::ptr::null_mut(), &v, cpu, true);
            drop(native_res);
            return;
        }
    }
    let lease = view_at::resource_at_pinned(this, rdesc, va, view_at::PinFlags::UAV);
    let r = lease.raw();
    #[cfg(test)]
    view_at::run_test_between_uav_hit_and_create(r as usize);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ViewDescriptor);
    dev_create_uav_inner(this, r, std::ptr::null_mut(), &v, cpu, true);
    drop(lease);
}

fn buffer_words_at_checked(
    site: Option<super::super::va_checks::Site>,
    va: u64,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    first: u64,
    n: u32,
    stride: u32,
    raw: bool,
) -> ([u32; 4], u64, u64) {
    let fmt = crate::gpu::desc::gfx10_format(format).unwrap_or(22);
    let (stride, elem) = match (raw, stride) {
        (true, _) => (0, 4),
        (false, 0) => {
            let e = crate::gpu::desc::format_bytes(fmt);
            (e, e)
        }
        (false, s) => (s, s),
    };
    if let Some(site) = site.filter(|_| super::super::va_checks::on()) {
        let checked_at = first.checked_mul(elem as u64).and_then(|off| va.checked_add(off));
        let checked_len = if stride == 0 {
            (n as u64).checked_mul(4)
        } else {
            (n as u64).checked_mul(stride as u64)
        };
        match (checked_at, checked_len) {
            (Some(at), Some(len)) => check_desc_window(site, at, len),
            _ => super::super::va_checks::note(site, super::super::va_checks::Reason::PastEnd, || super::super::va_checks::Detail {
                console: va,
                pc: 0,
                bytes: u64::MAX,
                cover: super::super::va_checks::Cover::None,
                list: 0,
                label: 0,
                cause: Some("buffer_view_overflow"),
            }),
        }
    }
    let records = if stride == 0 { n.saturating_mul(4) } else { n };
    let at = va + first * elem as u64;
    let len = if stride == 0 { records as u64 } else { records as u64 * stride as u64 };
    (crate::gpu::desc::buffer_words(at, stride, records, fmt), at, len)
}

/// V# of `n` elements from element `first` of the buffer at `va`, and the bytes it covers
/// (address, length): what a view in a GPU view asks the tiles of (`gpu_view_demand`).
#[cfg(test)]
pub(super) fn buffer_words_at(va: u64, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, first: u64, n: u32, stride: u32, raw: bool) -> ([u32; 4], u64, u64) {
    buffer_words_at_checked(None, va, format, first, n, stride, raw)
}

fn resolve_uav_array_size(array_size: u32, total_slices: u32, first_slice: u32) -> u32 {
    if array_size == 0 || array_size == u32::MAX {
        total_slices.saturating_sub(first_slice).max(1)
    } else {
        array_size
    }
}

/// Null-resource UAV descriptor matching `desc`'s (or `rd`'s) image dimension so PC D3D12
/// accepts a null UAV fallback when a resource lacks `ALLOW_UNORDERED_ACCESS`.
fn null_uav_desc(
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    rd: Option<&D3D12_RESOURCE_DESC>,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
    let dim = desc
        .map(|v| v.ViewDimension.0)
        .or_else(|| rd.map(resource_dim_to_view))
        .unwrap_or(D3D12_UAV_DIMENSION_TEXTURE2D.0);
    match dim {
        2 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1D,
            ..Default::default()
        },
        3 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: 1 },
            },
        },
        5 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: 1, PlaneSlice: 0 },
            },
        },
        8 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: 1 },
            },
        },
        _ => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        },
    }
}

/// Companion SRV for an image UAV slot so translated shaders can read from the UAV's T#
/// (`ResourceDescriptorHeap[slot.index]`). Returns `None` for buffer or unsupported dimensions.
/// When `null_resource` is true (either `pResource == NULL` or `DENY_SHADER_RESOURCE`),
/// returns a valid null-resource SRV descriptor of the matching dimension and concrete format.
fn uav_companion_srv(
    rd: Option<&D3D12_RESOURCE_DESC>,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
    null_resource: bool,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN};

    let (dim, raw_fmt, mip, first_slice, array_size, plane) = match desc {
        Some(v) => {
            // SAFETY: each branch reads the union field named by `v.ViewDimension`.
            let (mip, first, array, plane) = unsafe {
                match v.ViewDimension.0 {
                    2 => (v.Anonymous.Texture1D.MipSlice, 0, 1, 0),
                    3 => (
                        v.Anonymous.Texture1DArray.MipSlice,
                        v.Anonymous.Texture1DArray.FirstArraySlice,
                        v.Anonymous.Texture1DArray.ArraySize,
                        0,
                    ),
                    4 => (v.Anonymous.Texture2D.MipSlice, 0, 1, v.Anonymous.Texture2D.PlaneSlice),
                    5 => (
                        v.Anonymous.Texture2DArray.MipSlice,
                        v.Anonymous.Texture2DArray.FirstArraySlice,
                        v.Anonymous.Texture2DArray.ArraySize,
                        v.Anonymous.Texture2DArray.PlaneSlice,
                    ),
                    8 => (v.Anonymous.Texture3D.MipSlice, 0, 1, 0),
                    _ => return None,
                }
            };
            (v.ViewDimension.0, v.Format, mip, first, array, plane)
        }
        None => {
            let r = rd?;
            let dim = resource_dim_to_view(r);
            if !matches!(dim, 2 | 3 | 4 | 5 | 8) {
                return None;
            }
            (dim, r.Format, 0, 0, r.DepthOrArraySize as u32, 0)
        }
    };

    let fmt = if null_resource {
        // Avoid inheriting a potentially typeless or depth resource format for a null SRV.
        match desc.map(|v| v.Format).filter(|&f| f != DXGI_FORMAT_UNKNOWN) {
            Some(f) => f,
            None => DXGI_FORMAT_R32_FLOAT,
        }
    } else if raw_fmt == DXGI_FORMAT_UNKNOWN {
        rd.map_or(DXGI_FORMAT_R32_FLOAT, |r| {
            windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_uav_linear_format(r.Format.0 as u32) as i32)
        })
    } else {
        raw_fmt
    };

    let (mip, first_slice, array_size, plane) = if null_resource {
        (0, 0, 1, 0)
    } else {
        let total = rd.map_or(1, |r| r.DepthOrArraySize as u32);
        let array = resolve_uav_array_size(array_size, total, first_slice);
        (mip, first_slice, array, plane)
    };

    let mut srv = match dim {
        2 => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV { MostDetailedMip: mip, MipLevels: 1, ResourceMinLODClamp: 0.0 },
            },
        },
        3 => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                    MostDetailedMip: mip,
                    MipLevels: 1,
                    FirstArraySlice: first_slice,
                    ArraySize: array_size,
                    ResourceMinLODClamp: 0.0,
                },
            },
        },
        4 => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: 1, PlaneSlice: plane, ResourceMinLODClamp: 0.0 },
            },
        },
        5 => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: mip,
                    MipLevels: 1,
                    FirstArraySlice: first_slice,
                    ArraySize: array_size,
                    PlaneSlice: plane,
                    ResourceMinLODClamp: 0.0,
                },
            },
        },
        8 => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV { MostDetailedMip: mip, MipLevels: 1, ResourceMinLODClamp: 0.0 },
            },
        },
        _ => return None,
    };

    if let Some(r) = rd.filter(|_| !null_resource) {
        if let Some(v) = pc_srv(r, Some(&srv)) {
            srv = v;
        }
    }
    Some(srv)
}

#[cfg(test)]
unsafe extern "system" fn dev_create_uav_x(this: *mut c_void, res: *mut c_void, counter: *mut c_void, desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC, cpu: u64) {
    dev_create_uav_inner(this, res, counter, desc, cpu, false);
}

unsafe fn dev_create_uav_inner(
    this: *mut c_void,
    res: *mut c_void,
    counter: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    cpu: u64,
    already_pinned_uav: bool,
) {
    let alias_uav_fmt = if !res.is_null() {
        super::super::vram::castable_alias_format(res as usize)
    } else {
        None
    };
    let rd_opt = {
        let initial_real = super::super::vram::materialized_resource(res as usize);
        resource_desc_for_view(res, initial_real.as_ref(), alias_uav_fmt)
    };
    dev_create_uav_with_resolved(this, res, counter, desc, cpu, already_pinned_uav, alias_uav_fmt, rd_opt);
}

#[allow(clippy::too_many_arguments)]
unsafe fn dev_create_uav_with_resolved(
    this: *mut c_void,
    res: *mut c_void,
    counter: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    cpu: u64,
    already_pinned_uav: bool,
    alias_uav_fmt: Option<u32>,
    mut rd_opt: Option<D3D12_RESOURCE_DESC>,
) {
    if !already_pinned_uav && !res.is_null() {
        view_at::pin_resource(res as usize, view_at::PinFlags::UAV);
    }
    // a UAV of a depth buffer with unordered access: native Agility 1.621.0 depth+UAV resources
    // bind the depth resource directly with a spec-valid concrete UAV format and `PlaneSlice = 0`;
    // depth-only fallback resources redirect to their plane's twin (`depth_uav`).
    let mut res = res;
    let mut counter = counter;
    let mut native_view: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> = None;
    let null_why = match super::super::depth_uav::resolve_uav(this, res, rd_opt.as_ref(), desc.as_ref()) {
        super::super::depth_uav::Resolve::Native(native_res, view) => {
            if !cached_pc_typed_uav_supported(this, view.Format.0) {
                Some("native depth UAV format lacks TYPED_UNORDERED_ACCESS_VIEW")
            } else {
                if native_res != res {
                    rd_opt = ID3D12Resource::from_raw_borrowed(&native_res).map(|r| r.GetDesc());
                }
                res = native_res;
                counter = std::ptr::null_mut();
                native_view = Some(view);
                None
            }
        }
        super::super::depth_uav::Resolve::Twin(twin, view) => {
            if !res.is_null() {
                view_at::pin_resource(res as usize, view_at::PinFlags::DEPTH_TWIN);
            }
            return dev_create_uav_checked_inner(this, twin, std::ptr::null_mut(), &view, cpu);
        }
        super::super::depth_uav::Resolve::Null(why) => Some(why),
        super::super::depth_uav::Resolve::NotOurs => None,
    };
    // the view's format as the PC's for the resource (B5G5R5A1 of a target made R8G8B8A8,
    // `device_x::pc_resource_desc`: an invalid call, the device removed)
    let mut copy = native_view.or_else(|| desc.as_ref().copied());
    if let (None, Some(afmt), Some(rd)) = (&copy, alias_uav_fmt, rd_opt.as_ref()) {
        // NULL UAV desc on a castable alias: synthesize an explicit desc carrying the alias's
        // format since the redirected PC primary has the primary's format.
        let mut synth = D3D12_UNORDERED_ACCESS_VIEW_DESC::default();
        synth.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(afmt as i32);
        match rd.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                if rd.DepthOrArraySize > 1 {
                    synth.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                    synth.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: rd.DepthOrArraySize as u32,
                    };
                } else {
                    synth.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                synth.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                synth.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: u32::MAX };
            }
            _ => {
                if rd.DepthOrArraySize > 1 {
                    synth.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                    synth.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                        MipSlice: 0,
                        FirstArraySlice: 0,
                        ArraySize: rd.DepthOrArraySize as u32,
                        PlaneSlice: 0,
                    };
                } else {
                    synth.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
                }
            }
        }
        copy = Some(synth);
    }
    if let Some(c) = copy.as_mut() {
        if let Some(rd) = rd_opt.as_ref() {
            let rf = rd.Format.0 as u32;
            let raw_fmt = c.Format.0 as u32;
            let effective_fmt = if raw_fmt == 0 {
                alias_uav_fmt.unwrap_or(rf)
            } else {
                raw_fmt
            };
            let mapped = super::super::device_x::pc_uav_linear_format(effective_fmt);
            c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_shader_view_format(rf, mapped) as i32);
        } else {
            c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(super::super::device_x::pc_view_format(c.Format.0 as u32) as i32);
            if c.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN && view_dim_to_image_type(c.ViewDimension.0).is_some() {
                c.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
            }
        }
    }
    let desc = copy.as_ref().map_or(desc, |c| c as *const _);
    super::super::present::note_use(res as usize, super::super::present::USE_UAV);
    if super::super::memory_report::tile_telemetry_enabled() && !res.is_null() {
        super::super::vram::note_touch(res as usize, super::super::vram::TOUCH_WRITE);
        if let Some((p, bytes)) = console_buffer(res as usize).or_else(|| super::super::vram::target_va_bytes(res as usize)) {
            super::super::sparse::note_tile_write_range(p, bytes);
        } else if let Some(p) = title_address(res as usize) {
            let len = rd_opt.map_or(0x1_0000usize, |d| usize::try_from(d.Width).unwrap_or(0x1_0000).max(0x1_0000));
            super::super::sparse::note_tile_write_range(p, len);
        }
    }
    let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const D3D12_UNORDERED_ACCESS_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 19));
    if super::super::present::trace_frame() {
        if rd_opt.is_some_and(|d| d.Width >= 1920 && d.Flags.0 & 1 != 0) {
            let s = super::super::console_heap::slot(cpu);
            crate::xlog_info!(
                "frame trace: UAV of render target {res:p} {:?} at {cpu:#x}: console slot {:?}, view {:?}",
                rd_opt.map(|d| (d.Width, d.Height, d.Format.0)),
                s.as_ref().map(|s| (s.index, s.pc_uav, s.at)),
                desc.as_ref().map(|v| (v.Format.0, v.ViewDimension.0))
            );
        }
    }
    // a resource without ALLOW_UNORDERED_ACCESS (or a depth buffer whose view was rejected by
    // `depth_uav::resolve_uav`): a null view – an invalid UAV removes the device (0x887A0001)
    let no_uav = null_why.is_some()
        || rd_opt.is_some_and(|d| d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0);
    let null_desc = null_uav_desc(desc.as_ref(), rd_opt.as_ref());
    let held_real = if !no_uav {
        super::super::vram::materialize_deferred(res as usize, true, super::super::vram::MaterializeWhy::View)
    } else {
        None
    };
    if let Some(real) = held_real.as_ref() {
        rd_opt = resource_desc_for_view(res, Some(real), alias_uav_fmt);
    }
    let pc_res = held_real.as_ref().map_or(res, |r| r.as_raw());
    let pc_uav = |at: u64| {
        if no_uav {
            static N: AtomicU64 = AtomicU64::new(0);
            if let Some(why) = null_why {
                let pc_fmt = rd_opt.as_ref().map_or(0, |d| d.Format.0 as u32);
                let view_fmt = desc.as_ref().map_or(0, |v| v.Format.0 as u32);
                super::super::depth_uav::null_view(why, pc_fmt, view_fmt);
            } else if N.fetch_add(1, Ordering::Relaxed) < 4 {
                let pc_fmt = rd_opt.as_ref().map_or(0, |d| d.Format.0 as u32);
                let view_fmt = desc.as_ref().map_or(0, |v| v.Format.0 as u32);
                let flags = rd_opt.as_ref().map_or(0, |d| d.Flags.0 as u32);
                let (dim, w, h) = rd_opt.as_ref().map_or((0, 0, 0), |d| (d.Dimension.0, d.Width, d.Height));
                crate::xlog_warn!(
                    "D3D12.X: a UAV of a resource that cannot have one on the PC (a depth buffer) – a null view (dim={dim} {w}x{h} pc_fmt={pc_fmt} view_fmt={view_fmt} flags={flags:#x})"
                );
            }
            f(this, std::ptr::null_mut(), std::ptr::null_mut(), &null_desc, at)
        } else {
            // Offset only the native copy. Console V# below still takes the title's FirstElement.
            let native = desc.as_ref().and_then(|v| {
                if pc_res != res || res.is_null() || v.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
                    return None;
                }
                let rd = rd_opt.as_ref().filter(|rd| rd.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)?;
                uav_delta::native(v, res as usize, rd.Width, counter as usize, at)
            });
            f(this, pc_res, counter, native.as_ref().map_or(desc, |p| p as *const _), at)
        }
    };
    let Some(slot) = super::super::console_heap::slot(cpu) else { return pc_uav(cpu) };
    let _slot_guard = begin_untracked_slot_overwrite(&slot);
    let uav_ticket = super::super::console_heap::capture_publish_ticket_for_slot(&slot, if no_uav { 0 } else { res as usize });
    pc_uav(slot.pc_uav);
    super::super::lut3d::slot_reused(slot.index, cpu, res as usize, || format!("an unordered access view of {res:p} (its companion view)"));
    super::super::console_heap::publish_with_ticket(&slot, true, uav_ticket);
    super::super::console_heap::note_resource(&slot, res as usize);
    let Some(_r) = ID3D12Resource::from_raw_borrowed(&res) else {
        // A null image UAV was already created and published at `slot.index + 1`. Create a
        // matching null companion SRV at `slot.index` and write a valid T# referencing
        // `slot.index` so shaders never fall back to `ResourceDescriptorHeap[0]` / `[1]`.
        if let Some(v) = desc.as_ref() {
            if let Some(ty) = view_dim_to_image_type(v.ViewDimension.0) {
                if let Some(srv) = uav_companion_srv(None, Some(v), true) {
                    let g: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 18));
                    g(this, std::ptr::null_mut(), &srv, slot.pc_srv);
                    super::super::console_heap::publish(&slot, false, 0);
                }
                let fmt = view_tsharp_format(v.Format);
                return super::super::console_heap::write(&slot, &crate::gpu::desc::ucl_image_for_view(slot.index, fmt, ty, 1, 1, 1, 1));
            }
        }
        return super::super::console_heap::write(&slot, &[0; 8]);
    };
    let rd = rd_opt.unwrap();
    if let Some(v) = desc.as_ref().filter(|v| v.ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
        let b = &v.Anonymous.Buffer;
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        let words = buffer_view(res as usize, v.Format, b.FirstElement, b.NumElements, b.StructureByteStride, raw);
        if super::super::tiny_uav_probe::enabled() && words[2] != 0 {
            let va = (words[0] as u64) | (((words[1] & 0xFFFF) as u64) << 32);
            let stride = (words[1] >> 16) & 0x3FFF;
            let fmt = (words[3] >> 12) & 0x7F;
            let bytes = if stride == 0 { words[2] as u64 } else { (stride as u64).saturating_mul(words[2] as u64) };
            super::super::tiny_uav_probe::note_uav_buffer(va, bytes, stride, fmt, v.Format);
        }
        return super::super::console_heap::write(&slot, &words);
    }
    // UAV dimensions: 1 buffer, 2 tex1d, 3 tex1d array, 4 tex2d, 5 tex2d array, 8 tex3d
    let (format, dim, array, mip) = match desc.as_ref() {
        Some(v) => {
            let a = &v.Anonymous;
            let (array, mip) = match v.ViewDimension.0 {
                2 => (1, a.Texture1D.MipSlice),
                3 => (resolve_uav_array_size(a.Texture1DArray.ArraySize, rd.DepthOrArraySize as u32, a.Texture1DArray.FirstArraySlice), a.Texture1DArray.MipSlice),
                4 => (1, a.Texture2D.MipSlice),
                5 => (resolve_uav_array_size(a.Texture2DArray.ArraySize, rd.DepthOrArraySize as u32, a.Texture2DArray.FirstArraySlice), a.Texture2DArray.MipSlice),
                8 => (a.Texture3D.WSize, a.Texture3D.MipSlice),
                _ => (1, 0),
            };
            (v.Format, v.ViewDimension.0, array, mip)
        }
        None => (rd.Format, resource_dim_to_view(&rd), rd.DepthOrArraySize as u32, 0),
    };
    super::super::lut3d::wrote(res as usize, false, || {
        let first = desc.as_ref().filter(|v| v.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE3D).map_or(0, |v| v.Anonymous.Texture3D.FirstWSlice);
        format!("an unordered access view made in console slot {cpu:#x} (T# index {}, the UAV at + 1): format {}, mip {mip}, depth slices {first} (+{})", slot.index, format.0, array as i32)
    });
    let Some((fmt, ty, w, h, d, _, _, _)) = view_shape_desc(&rd, format, dim, array, 0, 1) else {
        note_buffer_view();
        return super::super::console_heap::write(&slot, &[0; 8]);
    };
    // RDNA images have no SRV / UAV distinction: console shaders may read any image UAV slot
    // (`image_load`, `image_sample_*`, `image_get_resinfo` all index `ResourceDescriptorHeap[slot.index]`).
    let deny_srv = rd.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0
        || (null_why.is_some() && rd.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0);
    if let Some(srv) = uav_companion_srv(Some(&rd), desc.as_ref(), deny_srv) {
        let srv_res = if deny_srv { std::ptr::null_mut() } else { pc_res };
        if !deny_srv {
            mark_vram_untracked_srv(res as usize);
            if pc_res != res {
                mark_vram_untracked_srv(pc_res as usize);
            }
        }
        let srv_ticket = super::super::console_heap::capture_publish_ticket_for_slot(&slot, srv_res as usize);
        let g: unsafe extern "system" fn(*mut c_void, *mut c_void, *const D3D12_SHADER_RESOURCE_VIEW_DESC, u64) = std::mem::transmute(orig_fn(this, 18));
        g(this, srv_res, &srv, slot.pc_srv);
        super::super::console_heap::publish_with_ticket(&slot, false, srv_ticket);
    }
    let (w, h) = ((w >> mip).max(1), (h >> mip).max(1));
    let d = if dim == 8 { (d >> mip).max(1) } else { d };
    if super::super::tiny_uav_probe::enabled() {
        let first_slice = desc.as_ref().map_or(0, |v| match v.ViewDimension.0 {
            3 => unsafe { v.Anonymous.Texture1DArray.FirstArraySlice },
            5 => unsafe { v.Anonymous.Texture2DArray.FirstArraySlice },
            _ => 0,
        });
        let va = if super::super::tiny_uav_probe::follow_enabled() {
            title_address(res as usize)
                .or_else(|| super::super::title_textures::address(res as usize))
                .or_else(|| super::super::vram::target_va_bytes(res as usize).map(|(p, _)| p))
                .unwrap_or(0) as u64
        } else {
            0
        };
        super::super::tiny_uav_probe::note_uav_texture(slot.index, pc_res as usize, va, format, mip, first_slice, rd.MipLevels as u32, w, h, d, dim == 8);
    }
    if super::super::hdr_target_scan::enabled() {
        let first_slice = desc.as_ref().map_or(0, |v| match v.ViewDimension.0 {
            3 => unsafe { v.Anonymous.Texture1DArray.FirstArraySlice },
            5 => unsafe { v.Anonymous.Texture2DArray.FirstArraySlice },
            _ => 0,
        });
        super::super::hdr_target_scan::note_uav_texture(slot.index, pc_res as usize, format.0 as u32, mip, first_slice, rd.MipLevels as u32, w, h, d, dim == 8);
    }
    let words = if no_uav {
        note_coherent_image_no_uav_fallback();
        crate::gpu::desc::ucl_image_for_view(slot.index, fmt, ty, w, h, d, 1)
    } else {
        crate::gpu::desc::ucl_image_for_uav_view(slot.index, fmt, ty, w, h, d, 1)
    };
    super::super::console_heap::write(&slot, &words);
}

#[cfg(test)]
mod srv_tests;

#[cfg(test)]
mod uav_companion_srv_tests;

#[cfg(test)]
mod depth_uav_twin_tests;

#[cfg(test)]
mod view_at_key_tests;

#[cfg(test)]
mod view_at_tests;

#[cfg(test)]
mod descriptor_range_walk_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use std::ffi::c_void;
    use std::sync::Mutex;

    use super::{
        advance_view_slot, classify_copy_descriptors, dev_copy_descriptors_x,
        walk_descriptor_copy_ranges, CopyDescriptorsRoute, InlineTrackedCopies,
        INLINE_TRACKED_COPIES,
    };

    #[test]
    fn walk_descriptor_copy_ranges_batches_contiguous_chunks_without_alloc() {
        let step = 32u64;

        // 1. Mismatched range splits: dst [5] vs src [2, 3].
        let mut out = Vec::new();
        walk_descriptor_copy_ranges(
            &[0x1000],
            Some(&[5]),
            &[0x2000, 0x3000],
            Some(&[2, 3]),
            step,
            |n, d, s| out.push((n, d, s)),
        );
        assert_eq!(out, vec![(2, 0x1000, 0x2000), (3, 0x1000 + 2 * step, 0x3000)]);

        // 2. Null size arrays default every range to length 1.
        out.clear();
        walk_descriptor_copy_ranges(&[0x100, 0x200, 0x300], None, &[0x400, 0x500], None, step, |n, d, s| {
            out.push((n, d, s))
        });
        assert_eq!(out, vec![(1, 0x100, 0x400), (1, 0x200, 0x500)]);

        // 3. Zero-length ranges are skipped cleanly without stalling or misaligning offsets.
        out.clear();
        walk_descriptor_copy_ranges(
            &[0x1000, 0x2000, 0x3000],
            Some(&[0, 4, 0]),
            &[0x4000, 0x5000, 0x6000, 0x7000],
            Some(&[0, 1, 0, 5]),
            step,
            |n, d, s| out.push((n, d, s)),
        );
        assert_eq!(out, vec![(1, 0x2000, 0x5000), (3, 0x2000 + step, 0x7000)]);

        // 4. Empty slices invoke callback zero times.
        out.clear();
        walk_descriptor_copy_ranges(&[], None, &[0x100], Some(&[2]), step, |n, d, s| out.push((n, d, s)));
        assert!(out.is_empty());
    }

    #[test]
    fn classify_copy_descriptors_skips_leading_zero_sized_ranges_and_handles_empty() {
        let is_console = |h: u64| (0xC000..0xD000).contains(&h);

        // Leading zero-sized range `[0, 1]` with a non-console placeholder at index 0 must classify
        // using index 1 (the console handle), not index 0.
        assert_eq!(
            classify_copy_descriptors(
                &[0, 0xC100],
                Some(&[0, 1]),
                &[0, 0xC200],
                Some(&[0, 1]),
                is_console,
            ),
            (CopyDescriptorsRoute::ConsoleWalk, 0xC100, 0xC200)
        );
        // PC dst + leading zero-sized range before console src must classify as Mixed.
        assert_eq!(
            classify_copy_descriptors(
                &[0, 0x1000],
                Some(&[0, 1]),
                &[0, 0xC200],
                Some(&[0, 1]),
                is_console,
            ),
            (CopyDescriptorsRoute::Mixed, 0x1000, 0xC200)
        );
        // Both PC handles after leading zero-sized range classify as NativePc.
        assert_eq!(
            classify_copy_descriptors(
                &[0xC999, 0x1000],
                Some(&[0, 1]),
                &[0xC888, 0x2000],
                Some(&[0, 1]),
                is_console,
            ),
            (CopyDescriptorsRoute::NativePc, 0x1000, 0x2000)
        );
        // All-zero ranges or empty slices fall back gracefully to Empty without misclassifying.
        assert_eq!(
            classify_copy_descriptors(&[0xC100, 0xC200], Some(&[0, 0]), &[0xC300], Some(&[1]), is_console),
            (CopyDescriptorsRoute::Empty, 0, 0xC300)
        );
        assert_eq!(
            classify_copy_descriptors(&[], None, &[0x1000], None, is_console),
            (CopyDescriptorsRoute::Empty, 0, 0x1000)
        );
    }

    #[test]
    fn dev_copy_descriptors_x_handles_zero_count_pointers_and_leading_zero_ranges() {
        #[repr(C)]
        struct FakeDev {
            #[allow(dead_code)] // read through COM vtable pointer
            vt: *const usize,
            calls: Mutex<Vec<(u32, usize, usize, u32, usize, usize, u32)>>,
        }
        #[allow(clippy::too_many_arguments)]
        unsafe extern "system" fn fake_copy_descriptors(
            this: *mut c_void,
            nd: u32,
            dsts: *const u64,
            dsizes: *const u32,
            ns: u32,
            srcs: *const u64,
            ssizes: *const u32,
            ty: u32,
        ) {
            let dev = &*(this as *const FakeDev);
            dev.calls.lock().unwrap().push((
                nd,
                dsts as usize,
                dsizes as usize,
                ns,
                srcs as usize,
                ssizes as usize,
                ty,
            ));
        }
        let mut orig_vt = [0usize; 32];
        orig_vt[23] = fake_copy_descriptors as usize;
        let ext_vt = [orig_vt.as_ptr() as usize, 0];
        let mut dev = FakeDev {
            vt: unsafe { ext_vt.as_ptr().add(1) },
            calls: Mutex::new(Vec::new()),
        };
        let this = &mut dev as *mut FakeDev as *mut c_void;
        let sentinel = 0xDEAD_BEEFusize as *const u64;
        let sentinel_sz = 0xDEAD_BEE0usize as *const u32;
        let one_handle = [0x7E57_D000_0000_1000u64];

        unsafe {
            // Zero counts with non-null dangling pointers must NEVER dereference them or invoke PC.
            dev_copy_descriptors_x(this, 0, sentinel, sentinel_sz, 0, sentinel, sentinel_sz, 0);
            dev_copy_descriptors_x(this, 0, sentinel, std::ptr::null(), 1, one_handle.as_ptr(), std::ptr::null(), 0);
            dev_copy_descriptors_x(this, 1, one_handle.as_ptr(), std::ptr::null(), 0, sentinel, std::ptr::null(), 0);
            assert!(dev.calls.lock().unwrap().is_empty());

            // All-zero size arrays copy 0 descriptors and return cleanly without invoking PC.
            let dsts_zero = [0x7E57_D000_0000_1000u64, 0x7E57_D000_0000_2000u64];
            let dsizes_zero = [0u32, 0u32];
            let srcs_one = [0x7E57_D000_0000_3000u64];
            let ssizes_one = [1u32];
            dev_copy_descriptors_x(
                this,
                2,
                dsts_zero.as_ptr(),
                dsizes_zero.as_ptr(),
                1,
                srcs_one.as_ptr(),
                ssizes_one.as_ptr(),
                0,
            );
            assert!(dev.calls.lock().unwrap().is_empty());

            // Leading zero-sized range `[0, 1]` on both sides classifies from index 1 and forwards PC call.
            let dsts = [0u64, 0x7E57_D000_0000_1000u64];
            let dsizes = [0u32, 1u32];
            let srcs = [0u64, 0x7E57_D000_0000_2000u64];
            let ssizes = [0u32, 1u32];
            dev_copy_descriptors_x(
                this,
                2,
                dsts.as_ptr(),
                dsizes.as_ptr(),
                2,
                srcs.as_ptr(),
                ssizes.as_ptr(),
                0,
            );
            assert_eq!(
                *dev.calls.lock().unwrap(),
                vec![(
                    2,
                    dsts.as_ptr() as usize,
                    dsizes.as_ptr() as usize,
                    2,
                    srcs.as_ptr() as usize,
                    ssizes.as_ptr() as usize,
                    0,
                )]
            );
        }
    }

    #[test]
    fn advance_view_slot_and_inline_tracked_copies_match_console_heap_arithmetic() {
        use super::super::super::console_heap::{Slot, SLOT};
        let inc = 32u64;
        // 1. Shared view slot advances index, pc_srv, pc_uav, pc_gpu_uav, shared_srv, at, k, remaining.
        let shared = Slot {
            generation: 7,
            at: 0x1000,
            index: 100,
            pc_srv: 0x2000,
            pc_uav: 0x2000 + inc,
            pc_gpu_uav: 0x3000 + inc,
            sampler: false,
            shared_srv: 0x4000,
            k: 4,
            remaining: 12,
        };
        let s3 = advance_view_slot(&shared, 3).expect("shared view slot advances inline");
        assert_eq!(s3.at, 0x1000 + 3 * SLOT as usize);
        assert_eq!(s3.index, 106);
        assert_eq!(s3.pc_srv, 0x2000 + 6 * inc);
        assert_eq!(s3.pc_uav, 0x2000 + 7 * inc);
        assert_eq!(s3.pc_gpu_uav, 0x3000 + 7 * inc);
        assert_eq!(s3.shared_srv, 0x4000 + 6 * inc);
        assert_eq!((s3.k, s3.remaining), (7, 9));

        // 2. Non-shared view slot with k > 0 advances index by 2*j and keeps shared_srv == 0.
        let non_shared = Slot {
            generation: 8,
            at: 0x5000,
            index: 6,
            pc_srv: 0x6000,
            pc_uav: 0x6000 + inc,
            pc_gpu_uav: 0,
            sampler: false,
            shared_srv: 0,
            k: 3,
            remaining: 10,
        };
        let ns2 = advance_view_slot(&non_shared, 2).expect("non-shared k>0 advances inline");
        assert_eq!((ns2.index, ns2.pc_gpu_uav, ns2.shared_srv, ns2.k, ns2.remaining), (10, 0, 0, 5, 8));

        // 3. Overflowed shared-heap page (k > 0, index == 0, shared_srv == 0) keeps index == 0.
        let overflow = Slot { index: 0, ..non_shared };
        let ov2 = advance_view_slot(&overflow, 2).expect("overflowed page advances with zero index");
        assert_eq!((ov2.index, ov2.pc_gpu_uav, ov2.shared_srv, ov2.k), (0, 0, 0, 5));

        // 4. Ambiguous k == 0 && shared_srv == 0 && j > 0 and samplers with j > 0 return None (fallback).
        let k0_non_shared = Slot { k: 0, index: 0, ..non_shared };
        assert!(advance_view_slot(&k0_non_shared, 0).is_some());
        assert!(advance_view_slot(&k0_non_shared, 1).is_none());
        let sampler = Slot { sampler: true, ..shared };
        assert!(advance_view_slot(&sampler, 0).is_some());
        assert!(advance_view_slot(&sampler, 1).is_none());

        // 5. InlineTrackedCopies stays inline up to INLINE_TRACKED_COPIES and spills cleanly past it.
        let mut copies = InlineTrackedCopies::new(shared, non_shared);
        for i in 0..(INLINE_TRACKED_COPIES + 3) {
            copies.push((shared, non_shared, [i as u32; 8], [i as u32 + 1; 8]));
            if i < INLINE_TRACKED_COPIES {
                assert!(matches!(copies, InlineTrackedCopies::Inline { .. }));
            } else {
                assert!(matches!(copies, InlineTrackedCopies::Heap(_)));
            }
        }
        assert_eq!(copies.as_slice().len(), INLINE_TRACKED_COPIES + 3);
        assert_eq!(copies.as_slice()[0].2[0], 0);
        assert_eq!(copies.as_slice()[INLINE_TRACKED_COPIES + 2].3[0], (INLINE_TRACKED_COPIES + 3) as u32);
    }
}

#[cfg(test)]
mod worker_recording_fastpath_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use std::cell::Cell;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::sync::Mutex;

    use super::super::super::console_heap::Slot;
    use super::{
        add_shared_run_stripes, lock_slot_stripes_from, overwrite_slot_if_tracked, slot_stripe,
        visit_sorted_stripes, PrimaryTypedUavCache, TrackedSlotBits, OVERFLOW_STRIPE,
        SLOT_LOCK_COUNT, TRACKED_SLOT_CAP,
    };

    fn test_slot(index: u32, shared_srv: u64) -> Slot {
        Slot {
            generation: 1,
            at: 0x1000,
            index,
            pc_srv: 0x2000,
            pc_uav: 0x2020,
            pc_gpu_uav: 0x3020,
            sampler: false,
            shared_srv,
            k: index / 2,
            remaining: 1,
        }
    }

    #[test]
    fn primary_typed_uav_cache_caches_primary_luid_below_256_and_falls_back_otherwise() {
        let cache = PrimaryTypedUavCache::new();
        let luid1 = 0x0000_0001_0001_2345u64;
        let luid2 = 0x0000_0002_0006_789Au64;
        let probes = Cell::new(0usize);

        let check = |luid: u64, fmt: i32, ans: bool| unsafe {
            cache.check_with(luid, fmt, |_| {
                probes.set(probes.get() + 1);
                ans
            })
        };

        // Non-positive formats return true without probing or latching `primary`.
        assert!(check(luid1, 0, false));
        assert!(check(luid1, -1, false));
        assert_eq!(probes.get(), 0);

        // First probe on `luid1` latches `primary` and populates `[AtomicU64; 4]` across all 4 words.
        for &(fmt, expected) in &[
            (1, true),
            (28, true),
            (29, false),
            (63, false),
            (64, true),
            (127, false),
            (128, true),
            (191, false),
            (192, true),
            (255, true),
        ] {
            assert_eq!(check(luid1, fmt, expected), expected);
        }
        assert_eq!(probes.get(), 10);

        // Subsequent calls for the same primary LUID hit cache cleanly (zero probe calls), even
        // representing recreated COM devices on the same adapter LUID.
        for &(fmt, expected) in &[
            (1, true),
            (28, true),
            (29, false),
            (63, false),
            (64, true),
            (127, false),
            (128, true),
            (191, false),
            (192, true),
            (255, true),
        ] {
            assert_eq!(check(luid1, fmt, !expected), expected);
        }
        assert_eq!(probes.get(), 10);

        // `fmt >= 256` on primary LUID falls back without touching cache bits.
        assert!(!check(luid1, 256, false));
        assert!(check(luid1, 256, true));
        assert_eq!(probes.get(), 12);

        // Secondary LUID (e.g., WARP / multi-GPU or different adapter at same pointer address)
        // always falls back without overwriting primary LUID cache bits.
        assert!(!check(luid2, 28, false));
        assert!(check(luid2, 29, true));
        assert_eq!(probes.get(), 14);
        assert!(check(luid1, 28, false));
        assert!(!check(luid1, 29, true));
        assert_eq!(probes.get(), 14);

        // Explicit zero LUID (`LowPart=0, HighPart=0`) also latches cleanly without confusion.
        let zero_cache = PrimaryTypedUavCache::new();
        unsafe {
            assert!(!zero_cache.check_with(0, 28, |_| false));
            assert!(!zero_cache.check_with(0, 28, |_| true));
            assert!(zero_cache.check_with(luid1, 28, |_| true));
        }
    }

    #[test]
    fn tracked_slot_bits_distinguish_non_shared_tracked_cleared_and_overflow_slots() {
        let bits = Box::new(TrackedSlotBits::new());
        let non_shared = test_slot(2, 0);
        let shared_a = test_slot(4, 0x9000);
        let shared_b = test_slot(130, 0xA000);
        let odd_overflow = test_slot(3, 0xB000);
        let out_of_range = test_slot(TRACKED_SLOT_CAP as u32 * 2, 0xC000);

        bits.mark(&non_shared);
        assert!(!bits.may_have(&non_shared));

        assert!(!bits.may_have(&shared_a));
        bits.mark(&shared_a);
        bits.mark(&shared_b);
        assert!(bits.may_have(&shared_a));
        assert!(bits.may_have(&shared_b));
        bits.clear(&shared_a);
        assert!(!bits.may_have(&shared_a));
        assert!(bits.may_have(&shared_b));
        bits.clear(&shared_b);
        assert!(!bits.may_have(&shared_b));

        assert!(!bits.may_have(&odd_overflow));
        bits.mark(&out_of_range);
        assert!(bits.may_have(&odd_overflow));
        assert!(bits.may_have(&out_of_range));
    }

    #[test]
    fn multi_stripe_mask_dedups_sorts_ascending_and_maps_overflow_runs() {
        let mut mask = 0u64;
        // Non-shared runs add nothing.
        add_shared_run_stripes(&mut mask, &test_slot(0, 0), 16);
        assert_eq!(mask, 0);

        // Two overlapping/out-of-order runs wrapping past stripe 63.
        let r1 = test_slot(2 * 62, 0x1000); // stripes 62, 63, 0, 1
        let r2 = test_slot(2 * 63, 0x2000); // stripes 63, 0, 1, 2
        add_shared_run_stripes(&mut mask, &r1, 4);
        add_shared_run_stripes(&mut mask, &r2, 4);
        let mut order = Vec::new();
        visit_sorted_stripes(mask, |s| order.push(s));
        assert_eq!(order, vec![0, 1, 2, 62, 63]);

        // Crossing `TRACKED_SLOT_CAP` hits exact valid stripes plus `OVERFLOW_STRIPE`.
        let mut edge_mask = 0u64;
        let boundary = test_slot(((TRACKED_SLOT_CAP - 2) * 2) as u32, 0x3000);
        add_shared_run_stripes(&mut edge_mask, &boundary, 4);
        let mut edge_order = Vec::new();
        visit_sorted_stripes(edge_mask, |s| edge_order.push(s));
        let mut expected = vec![
            slot_stripe(&test_slot(((TRACKED_SLOT_CAP - 2) * 2) as u32, 0x3000)),
            slot_stripe(&test_slot(((TRACKED_SLOT_CAP - 1) * 2) as u32, 0x3000)),
            OVERFLOW_STRIPE,
        ];
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(edge_order, expected);

        // Large run >= 64 saturates all 64 stripes.
        let mut full = 0u64;
        add_shared_run_stripes(&mut full, &test_slot(10, 0x4000), 128);
        assert_eq!(full, u64::MAX);
    }

    #[test]
    fn slot_stripes_serialize_tracked_srv_vs_cbv_overwrites_without_stale_tracking_or_deadlock() {
        let slot_locks: [Mutex<()>; SLOT_LOCK_COUNT] = [const { Mutex::new(()) }; SLOT_LOCK_COUNT];
        let bits = Box::new(TrackedSlotBits::new());
        let tracked_write = Mutex::new(());
        let tracked_map: Mutex<HashSet<u32>> = Mutex::new(HashSet::new());
        let desc_is_srv: [AtomicBool; 8] = [const { AtomicBool::new(false) }; 8];
        let slots: Vec<Slot> = (0..8u32).map(|i| test_slot(i * 2, 0x8000 + (i as u64) * 64)).collect();

        std::thread::scope(|scope| {
            // Thread 1: tracked SRV creators.
            scope.spawn(|| {
                for iter in 0..400usize {
                    let s = &slots[iter & 7];
                    let _s_lock = slot_locks[slot_stripe(s)].lock().unwrap();
                    let _w_lock = tracked_write.lock().unwrap();
                    if bits.may_have(s) {
                        tracked_map.lock().unwrap().remove(&s.index);
                        bits.clear(s);
                    }
                    bits.mark(s);
                    desc_is_srv[(s.index / 2) as usize].store(true, Ordering::Release);
                    tracked_map.lock().unwrap().insert(s.index);
                }
            });

            // Thread 2: untracked CBV overwrites via `overwrite_slot_if_tracked`.
            scope.spawn(|| {
                for iter in 0..400usize {
                    let s = &slots[(iter * 3) & 7];
                    let (w_guard, s_guard) = overwrite_slot_if_tracked(
                        s,
                        &slot_locks,
                        &bits,
                        true,
                        |b| {
                            let lock = tracked_write.lock().unwrap();
                            tracked_map.lock().unwrap().remove(&s.index);
                            b.clear(s);
                            Some(lock)
                        },
                    );
                    desc_is_srv[(s.index / 2) as usize].store(false, Ordering::Release);
                    drop(w_guard);
                    drop(s_guard);
                }
            });

            // Threads 3 & 4: opposing multi-stripe copies exercising ascending stripe locking.
            for reverse in [false, true] {
                let slots = &slots;
                let slot_locks = &slot_locks;
                let bits = &bits;
                let tracked_write = &tracked_write;
                let tracked_map = &tracked_map;
                let desc_is_srv = &desc_is_srv;
                scope.spawn(move || {
                    for iter in 0..200usize {
                        let a = (iter & 7) as u32;
                        let b = ((iter + 3) & 7) as u32;
                        let (sa, sb) = if reverse {
                            (&slots[b as usize], &slots[a as usize])
                        } else {
                            (&slots[a as usize], &slots[b as usize])
                        };
                        let mut mask = 0u64;
                        add_shared_run_stripes(&mut mask, sa, 2);
                        add_shared_run_stripes(&mut mask, sb, 2);
                        let _s_locks = lock_slot_stripes_from(slot_locks, mask);
                        let _w_lock = tracked_write.lock().unwrap();
                        let src_tracked = bits.may_have(sa);
                        if src_tracked {
                            bits.mark(sb);
                            tracked_map.lock().unwrap().insert(sb.index);
                            desc_is_srv[(sb.index / 2) as usize].store(true, Ordering::Release);
                        } else {
                            tracked_map.lock().unwrap().remove(&sb.index);
                            bits.clear(sb);
                            desc_is_srv[(sb.index / 2) as usize].store(false, Ordering::Release);
                        }
                    }
                });
            }
        });

        // Final invariant: every slot agrees strictly across descriptor state, bitset, and tracker map.
        let map = tracked_map.lock().unwrap();
        for (i, s) in slots.iter().enumerate() {
            let is_srv = desc_is_srv[i].load(Ordering::Acquire);
            assert_eq!(map.contains(&s.index), is_srv, "slot {i} tracked_map vs desc mismatch");
            assert_eq!(bits.may_have(s), is_srv, "slot {i} bitset vs desc mismatch");
        }
    }

    #[test]
    fn descriptor_buffer_hot_seeding_bounds() {
        assert!(!super::should_mark_descriptor_buffer_hot(0, 256));
        assert!(!super::should_mark_descriptor_buffer_hot(0x4_0000_0000, 0));
        assert!(super::should_mark_descriptor_buffer_hot(0x4_0000_0000, 256));
        assert!(super::should_mark_descriptor_buffer_hot(0x4_0000_0000, 65536));
        assert!(super::should_mark_descriptor_buffer_hot(0x4_0000_0000, super::DESCRIPTOR_BUFFER_HOT_MAX_BYTES));
        assert!(!super::should_mark_descriptor_buffer_hot(
            0x4_0000_0000,
            super::DESCRIPTOR_BUFFER_HOT_MAX_BYTES + 1,
        ));
    }

    #[test]
    fn staging_tracked_slots_low_fp_rate_at_16k() {
        let bits = super::StagingSlotBits::new();
        let slot = |k: u32| super::super::super::console_heap::Slot {
            generation: 1,
            at: 0x1000 + (k as usize) * 32,
            index: k,
            pc_srv: 0,
            pc_uav: 0,
            pc_gpu_uav: 0,
            sampler: false,
            shared_srv: 0,
            k,
            remaining: 1,
        };
        for k in 0..16_000u32 {
            bits.mark(&slot(k));
            assert!(bits.may_have(&slot(k)));
        }
        let fps = (16_000..20_000u32).filter(|&k| bits.may_have(&slot(k))).count();
        let rate = fps as f64 / 4_000.0;
        assert!(rate < 0.02, "expected < 2% FP rate with 524k-bit filter at 16k slots, got {:.2}% ({fps}/4000)", rate * 100.0);
    }
}
