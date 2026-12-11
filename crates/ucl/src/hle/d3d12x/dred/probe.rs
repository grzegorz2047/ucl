//! A mapped READBACK ring holding GPU-side probes of two-pass `ExecuteIndirect` arguments and
//! records (`UCL_DRED_EI=1`).
//!
//! Each probed two-pass `ExecuteIndirect` claims one 256-byte slot at record time (no lock, no
//! per-draw allocation), copies the title's arguments, count, scaled arguments, and command 0's
//! first/last records into it on the GPU, and stamps each group with `WriteBufferImmediate`
//! `MARKER_OUT`. On device removal the report reads the slot through `ReadProcessMemory` without
//! touching the device or waiting on the GPU.

use std::ffi::c_void;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::OnceLock;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

pub(in crate::hle::d3d12x) const SLOT_BYTES: usize = 256;
pub(in crate::hle::d3d12x) const RING_SLOTS: usize = 16384;
pub(in crate::hle::d3d12x) const MAGIC: u32 = 0x5049_4558; // "XEIP"
pub(in crate::hle::d3d12x) const NOT_WRITTEN: u32 = 0xDEAD_5EED;
pub(in crate::hle::d3d12x) const CMDS: usize = 4;

pub(in crate::hle::d3d12x) const RECORDED_AT: usize = 0x04;
pub(in crate::hle::d3d12x) const SEQ_AT: usize = 0x08;
pub(in crate::hle::d3d12x) const COUNT_AT: usize = 0x10;
pub(in crate::hle::d3d12x) const ARGS_DONE_AT: usize = 0x14;
pub(in crate::hle::d3d12x) const RECS_DONE_AT: usize = 0x18;
pub(in crate::hle::d3d12x) const MESH_DONE_AT: usize = 0x1C;
pub(in crate::hle::d3d12x) const TITLE_AT: usize = 0x20;
pub(in crate::hle::d3d12x) const COMPUTE_AT: usize = 0x50;
pub(in crate::hle::d3d12x) const MESH_AT: usize = 0x80;
pub(in crate::hle::d3d12x) const REC0_AT: usize = 0xC0;
pub(in crate::hle::d3d12x) const PRIMS_AT: usize = 0xD0;
pub(in crate::hle::d3d12x) const RECL_AT: usize = 0xE0;
pub(in crate::hle::d3d12x) const RECCAP_AT: usize = 0xF0;

pub(in crate::hle::d3d12x) const R_COUNT: u32 = 1 << 0;
pub(in crate::hle::d3d12x) const R_TITLE: u32 = 1 << 1;
pub(in crate::hle::d3d12x) const R_COMPUTE: u32 = 1 << 5;
pub(in crate::hle::d3d12x) const R_MESH: u32 = 1 << 9;
pub(in crate::hle::d3d12x) const R_REC0: u32 = 1 << 13;
pub(in crate::hle::d3d12x) const R_PRIMS: u32 = 1 << 14;
pub(in crate::hle::d3d12x) const R_RECL: u32 = 1 << 15;
pub(in crate::hle::d3d12x) const R_RECCAP: u32 = 1 << 16;
pub(in crate::hle::d3d12x) const R_ARGS_STAMP: u32 = 1 << 17;
pub(in crate::hle::d3d12x) const R_RECS_STAMP: u32 = 1 << 18;
pub(in crate::hle::d3d12x) const R_MESH_STAMP: u32 = 1 << 19;

#[cfg(test)]
pub(in crate::hle::d3d12x) const FIELDS: &[(&str, usize, usize)] = &[
    ("magic", 0, 4),
    ("recorded", RECORDED_AT, 4),
    ("seq", SEQ_AT, 8),
    ("count", COUNT_AT, 4),
    ("args_done", ARGS_DONE_AT, 4),
    ("recs_done", RECS_DONE_AT, 4),
    ("mesh_done", MESH_DONE_AT, 4),
    ("title", TITLE_AT, 12 * CMDS),
    ("compute", COMPUTE_AT, 12 * CMDS),
    ("mesh", MESH_AT, 16 * CMDS),
    ("rec0", REC0_AT, 16),
    ("prims", PRIMS_AT, 16),
    ("recl", RECL_AT, 16),
    ("reccap", RECCAP_AT, 16),
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct Probe {
    pub seq: u64,
    pub cmds: [u32; CMDS],
    pub max: u32,
    pub cap: u32,
    pub split: u32,
    pub region: u64,
    pub record_bytes: u32,
    pub max_vertices: u32,
    pub vert_dwords: u32,
    pub max_primitives: u32,
    pub vertices: u32,
    pub last: u32,
    pub cpu_groups: Option<[u32; 3]>,
    pub cpu_stale: bool,
    pub has_count: bool,
    pub predicated: bool,
    pub arg_ops: u8,
    pub rec_ops: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct Taken {
    pub seq: u64,
    pub ring_raw: usize,
    pub slot_off: u64,
    pub slot_va: u64,
}

struct Ring {
    dev: usize,
    res: usize,
    cpu: usize,
    gpu_va: u64,
    next: AtomicU64,
    /// Per-slot atomic `(seq generation, writing bit, recorded mask)` word so `take`,
    /// `mark_recorded`, and `read_slot` never race on `RECORDED_AT` or wrap backwards.
    meta: Box<[AtomicU64]>,
}

const META_MASK_BITS: u64 = (1u64 << 23) - 1;
const META_WRITING_BIT: u64 = 1u64 << 23;
const META_SEQ_SHIFT: u32 = 24;
const META_MAX_SEQ: u64 = u64::MAX >> META_SEQ_SHIFT;

fn pack_meta(seq: u64, writing: bool, mask: u32) -> u64 {
    debug_assert!(seq <= META_MAX_SEQ);
    (seq << META_SEQ_SHIFT)
        | if writing { META_WRITING_BIT } else { 0 }
        | ((mask as u64) & META_MASK_BITS)
}

fn meta_seq(v: u64) -> u64 {
    v >> META_SEQ_SHIFT
}

fn meta_writing(v: u64) -> bool {
    (v & META_WRITING_BIT) != 0
}

fn meta_mask(v: u64) -> u32 {
    (v & META_MASK_BITS) as u32
}

static RING: OnceLock<Option<Ring>> = OnceLock::new();
/// 0 = other device, 1 = no ring
static SKIPS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub(in crate::hle::d3d12x) fn slot_of(seq: u64) -> usize {
    (seq as usize) % RING_SLOTS
}

pub(in crate::hle::d3d12x) fn slot_image() -> [u8; SLOT_BYTES] {
    let mut buf = [0u8; SLOT_BYTES];
    buf[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    let mut off = COUNT_AT;
    while off + 4 <= SLOT_BYTES {
        buf[off..off + 4].copy_from_slice(&NOT_WRITTEN.to_le_bytes());
        off += 4;
    }
    buf
}

pub(in crate::hle::d3d12x) fn check_seq(before: u64, after: u64, want: u64) -> Result<(), u64> {
    if before == want && after == want {
        Ok(())
    } else if before == 0 || after == 0 {
        Err(0)
    } else {
        Err(before.max(after))
    }
}

unsafe fn create(dev: &ID3D12Device) -> Option<Ring> {
    let bytes = (RING_SLOTS * SLOT_BYTES) as u64;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut res: Option<ID3D12Resource> = None;
    if let Err(e) = dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &desc,
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
        &mut res,
    ) {
        crate::xlog_warn!("D3D12.X: DRED: EI probe ring allocation failed ({bytes} B): {e}");
        return None;
    }
    let Some(res) = res else {
        crate::xlog_warn!("D3D12.X: DRED: EI probe ring allocation returned no resource");
        return None;
    };
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if let Err(e) = res.Map(0, None, Some(&mut ptr)) {
        crate::xlog_warn!("D3D12.X: DRED: EI probe ring Map failed: {e}");
        return None;
    }
    if ptr.is_null() {
        crate::xlog_warn!("D3D12.X: DRED: EI probe ring Map returned null");
        return None;
    }
    let img = slot_image();
    for i in 0..RING_SLOTS {
        std::ptr::copy_nonoverlapping(img.as_ptr(), (ptr as *mut u8).add(i * SLOT_BYTES), SLOT_BYTES);
    }
    let _ = res.SetName(&windows::core::HSTRING::from("ucl dred ei probe ring"));
    let gpu_va = res.GetGPUVirtualAddress();
    let raw = res.as_raw() as usize;
    let cpu = ptr as usize;
    std::mem::forget(res);
    crate::xlog_info!(
        "D3D12.X: DRED: EI probe ring: {RING_SLOTS} slots of {SLOT_BYTES} B ({} MiB, READBACK, CPU {cpu:#x})",
        bytes >> 20
    );
    let meta = (0..RING_SLOTS).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();
    Some(Ring { dev: dev.as_raw() as usize, res: raw, cpu, gpu_va, next: AtomicU64::new(0), meta })
}

const TAKE_WRITE_SPIN_LIMIT: u32 = 64;

unsafe fn take_into_hook(
    p: usize,
    meta: &AtomicU64,
    seq: u64,
    mut after_load: impl FnMut(),
) -> bool {
    if seq == 0 || seq > META_MAX_SEQ {
        return false;
    }
    debug_assert_eq!(p % std::mem::align_of::<AtomicU64>(), 0);
    let mut write_spins = 0u32;
    loop {
        let cur = meta.load(Ordering::Acquire);
        if meta_seq(cur) >= seq {
            return false;
        }
        if meta_writing(cur) {
            write_spins += 1;
            if write_spins >= TAKE_WRITE_SPIN_LIMIT {
                return false;
            }
            std::hint::spin_loop();
            continue;
        }
        after_load();
        if meta
            .compare_exchange_weak(cur, pack_meta(seq, true, 0), Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            break;
        }
    }
    let img = slot_image();
    // Seqlock write: zero seq, Release fence, write body excluding [SEQ_AT..SEQ_AT+8), Release fence, store seq.
    (*((p + SEQ_AT) as *const AtomicU64)).store(0, Ordering::Relaxed);
    fence(Ordering::Release);
    std::ptr::copy_nonoverlapping(img.as_ptr(), p as *mut u8, SEQ_AT);
    std::ptr::copy_nonoverlapping(
        img.as_ptr().add(SEQ_AT + 8),
        (p + SEQ_AT + 8) as *mut u8,
        SLOT_BYTES - (SEQ_AT + 8),
    );
    fence(Ordering::Release);
    (*((p + SEQ_AT) as *const AtomicU64)).store(seq, Ordering::Release);
    meta.store(pack_meta(seq, false, 0), Ordering::Release);
    true
}

/// Monotonically claim `slot` for generation `seq` (never moving backwards) and reset its
/// READBACK bytes under exclusive CPU ownership. Returns `false` without touching the slot if
/// a generation `>= seq` already claimed it or another writer still holds the writing bit
/// after `TAKE_WRITE_SPIN_LIMIT` spins.
pub(in crate::hle::d3d12x) unsafe fn take_into(p: usize, meta: &AtomicU64, seq: u64) -> bool {
    take_into_hook(p, meta, seq, || {})
}

/// Claim one slot in the readback probe ring and reset its GPU words to `NOT_WRITTEN`.
/// Never call from inside a `bind::with(this, ...)` closure.
pub(in crate::hle::d3d12x) unsafe fn take(dev: &ID3D12Device) -> Option<Taken> {
    let Some(ring) = RING.get_or_init(|| create(dev)).as_ref() else {
        note_skip(1);
        return None;
    };
    if dev.as_raw() as usize != ring.dev {
        note_skip(0);
        return None;
    }
    for _ in 0..4 {
        let seq = ring.next.fetch_add(1, Ordering::Relaxed) + 1;
        let idx = slot_of(seq);
        let slot_off = (idx * SLOT_BYTES) as u64;
        if take_into(ring.cpu + slot_off as usize, &ring.meta[idx], seq) {
            return Some(Taken { seq, ring_raw: ring.res, slot_off, slot_va: ring.gpu_va + slot_off });
        }
    }
    note_skip(1);
    None
}

fn mark_in_slot_hook(meta: &AtomicU64, seq: u64, bits: u32, mut after_load: impl FnMut()) -> bool {
    let add = (bits as u64) & META_MASK_BITS;
    loop {
        let cur = meta.load(Ordering::Acquire);
        if meta_seq(cur) != seq || meta_writing(cur) {
            return false;
        }
        after_load();
        let next = cur | add;
        if meta.compare_exchange(cur, next, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return true;
        }
    }
}

/// Atomically OR `bits` into `meta`'s recorded mask only while its generation is still `seq`.
pub(in crate::hle::d3d12x) fn mark_in_slot(meta: &AtomicU64, seq: u64, bits: u32) -> bool {
    mark_in_slot_hook(meta, seq, bits, || {})
}

/// OR `bits` into the slot's `recorded` mask while the slot still belongs to `seq`.
pub(in crate::hle::d3d12x) unsafe fn mark_recorded(seq: u64, bits: u32) {
    let Some(ring) = RING.get().and_then(Option::as_ref) else {
        return;
    };
    mark_in_slot(&ring.meta[slot_of(seq)], seq, bits);
}

pub(in crate::hle::d3d12x) fn ring_raw() -> Option<(usize, u64)> {
    RING.get().and_then(Option::as_ref).map(|r| (r.res, r.gpu_va))
}

pub(in crate::hle::d3d12x) fn head() -> u64 {
    RING.get().and_then(Option::as_ref).map_or(0, |r| r.next.load(Ordering::Relaxed))
}

pub(in crate::hle::d3d12x) fn skips() -> [u64; 2] {
    [SKIPS[0].load(Ordering::Relaxed), SKIPS[1].load(Ordering::Relaxed)]
}

pub(in crate::hle::d3d12x) fn note_skip(i: usize) {
    if let Some(c) = SKIPS.get(i) {
        c.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum SlotRead {
    NoRing,
    Unreadable,
    Lost { magic: u32 },
    Rewriting,
    Reused { seq_now: u64 },
    Bytes(Box<[u8; SLOT_BYTES]>),
}

fn rpm_bytes(addr: usize, dst: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut got = 0usize;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const c_void,
            dst.as_mut_ptr() as *mut c_void,
            dst.len(),
            &mut got,
        )
    };
    ok != 0 && got == dst.len()
}

pub(in crate::hle::d3d12x) fn read_slot_at(p: usize, want: u64) -> SlotRead {
    if p == 0 {
        return SlotRead::Unreadable;
    }
    let mut before_buf = [0u8; 8];
    if !rpm_bytes(p + SEQ_AT, &mut before_buf) {
        return SlotRead::Unreadable;
    }
    fence(Ordering::Acquire);
    let mut bytes = Box::new([0u8; SLOT_BYTES]);
    if !rpm_bytes(p, &mut *bytes) {
        return SlotRead::Unreadable;
    }
    fence(Ordering::Acquire);
    let mut after_buf = [0u8; 8];
    if !rpm_bytes(p + SEQ_AT, &mut after_buf) {
        return SlotRead::Unreadable;
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != MAGIC {
        return SlotRead::Lost { magic };
    }
    let before = u64::from_le_bytes(before_buf);
    let after = u64::from_le_bytes(after_buf);
    match check_seq(before, after, want) {
        Ok(()) => SlotRead::Bytes(bytes),
        Err(0) => SlotRead::Rewriting,
        Err(seq_now) => SlotRead::Reused { seq_now },
    }
}

pub(in crate::hle::d3d12x) fn read_slot_with_meta(p: usize, meta: &AtomicU64, want: u64) -> SlotRead {
    let mut bytes = match read_slot_at(p, want) {
        SlotRead::Bytes(b) => b,
        other => return other,
    };
    let m = meta.load(Ordering::Acquire);
    if meta_writing(m) {
        return SlotRead::Rewriting;
    }
    let m_seq = meta_seq(m);
    if m_seq != want {
        return if m_seq == 0 { SlotRead::Rewriting } else { SlotRead::Reused { seq_now: m_seq } };
    }
    bytes[RECORDED_AT..RECORDED_AT + 4].copy_from_slice(&meta_mask(m).to_le_bytes());
    SlotRead::Bytes(bytes)
}

pub(in crate::hle::d3d12x) fn read_slot(seq: u64) -> SlotRead {
    let Some(ring) = RING.get().and_then(Option::as_ref) else {
        return SlotRead::NoRing;
    };
    let idx = slot_of(seq);
    read_slot_with_meta(ring.cpu + idx * SLOT_BYTES, &ring.meta[idx], seq)
}

/// Returns `true` iff `bytes` (already verified for ownership of `seq`) has `R_MESH_STAMP`
/// recorded, holds `seq as u32` at `MESH_DONE_AT`, and has no foreign stamp in `ARGS_DONE_AT`
/// or `RECS_DONE_AT`.
pub(in crate::hle::d3d12x) fn is_mesh_stamped_bytes(bytes: &[u8; SLOT_BYTES], seq: u64) -> bool {
    let recorded = word(bytes, RECORDED_AT);
    if recorded & R_MESH_STAMP == 0 {
        return false;
    }
    let want = seq as u32;
    if recorded & R_ARGS_STAMP != 0 {
        let v = word(bytes, ARGS_DONE_AT);
        if v != NOT_WRITTEN && v != want {
            return false;
        }
    }
    if recorded & R_RECS_STAMP != 0 {
        let v = word(bytes, RECS_DONE_AT);
        if v != NOT_WRITTEN && v != want {
            return false;
        }
    }
    word(bytes, MESH_DONE_AT) == want
}

/// Lock-free `ReadProcessMemory` check of whether probe `seq` completed its post-mesh stamp.
pub(in crate::hle::d3d12x) fn is_mesh_stamped(seq: u64) -> bool {
    let SlotRead::Bytes(bytes) = read_slot(seq) else {
        return false;
    };
    is_mesh_stamped_bytes(&bytes, seq)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum Field<T> {
    NotRecorded,
    NotWritten,
    Partly(T),
    Value(T),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct Decoded {
    pub recorded: u32,
    pub count: Field<u32>,
    pub args_stamp: Field<u32>,
    pub recs_stamp: Field<u32>,
    pub mesh_stamp: Field<u32>,
    pub title: [Field<[u32; 3]>; CMDS],
    pub compute: [Field<[u32; 3]>; CMDS],
    pub mesh: [Field<[u32; 4]>; CMDS],
    pub rec0: Field<[u32; 4]>,
    pub recl: Field<[u32; 4]>,
    pub reccap: Field<[u32; 4]>,
    pub prims: Field<[u32; 4]>,
}

fn word(bytes: &[u8; SLOT_BYTES], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn decode_u32(bytes: &[u8; SLOT_BYTES], recorded: u32, bit: u32, off: usize) -> Field<u32> {
    if recorded & bit == 0 {
        return Field::NotRecorded;
    }
    let v = word(bytes, off);
    if v == NOT_WRITTEN { Field::NotWritten } else { Field::Value(v) }
}

fn decode_words<const N: usize>(
    bytes: &[u8; SLOT_BYTES],
    recorded: u32,
    bit: u32,
    off: usize,
    used: usize,
) -> Field<[u32; N]> {
    if recorded & bit == 0 || used == 0 {
        return Field::NotRecorded;
    }
    let mut vals = [0u32; N];
    let mut sentinels = 0usize;
    let check = used.min(N);
    for (i, slot) in vals.iter_mut().enumerate() {
        let v = word(bytes, off + 4 * i);
        *slot = v;
        if i < check && v == NOT_WRITTEN {
            sentinels += 1;
        }
    }
    if sentinels == check {
        Field::NotWritten
    } else if sentinels == 0 {
        Field::Value(vals)
    } else {
        Field::Partly(vals)
    }
}

pub(in crate::hle::d3d12x) fn decode(bytes: &[u8; SLOT_BYTES], p: &Probe) -> Decoded {
    let recorded = word(bytes, RECORDED_AT);
    let mesh_words = if p.vertices == 0 { 3 } else { 4 };
    let prim_words = (p.max_primitives as usize).min(4);
    let mut title = [Field::NotRecorded; CMDS];
    let mut compute = [Field::NotRecorded; CMDS];
    let mut mesh = [Field::NotRecorded; CMDS];
    for i in 0..CMDS {
        title[i] = decode_words(bytes, recorded, R_TITLE << i, TITLE_AT + 12 * i, 3);
        compute[i] = decode_words(bytes, recorded, R_COMPUTE << i, COMPUTE_AT + 12 * i, 3);
        mesh[i] = decode_words(bytes, recorded, R_MESH << i, MESH_AT + 16 * i, mesh_words);
    }
    Decoded {
        recorded,
        count: decode_u32(bytes, recorded, R_COUNT, COUNT_AT),
        args_stamp: decode_u32(bytes, recorded, R_ARGS_STAMP, ARGS_DONE_AT),
        recs_stamp: decode_u32(bytes, recorded, R_RECS_STAMP, RECS_DONE_AT),
        mesh_stamp: decode_u32(bytes, recorded, R_MESH_STAMP, MESH_DONE_AT),
        title,
        compute,
        mesh,
        rec0: decode_words(bytes, recorded, R_REC0, REC0_AT, 4),
        recl: decode_words(bytes, recorded, R_RECL, RECL_AT, 4),
        reccap: decode_words(bytes, recorded, R_RECCAP, RECCAP_AT, 4),
        prims: decode_words(bytes, recorded, R_PRIMS, PRIMS_AT, prim_words),
    }
}

/// Mirror `SCALE_ARGS_HLSL`'s saturating group-count calculation (`bind/scaled_args.rs:32-38`).
pub(in crate::hle::d3d12x) fn expected_groups(title: [u32; 3], cap: u32, live: bool) -> u32 {
    let [x, y, z] = title;
    if !live || x == 0 || y == 0 || z == 0 {
        return 0;
    }
    const LIM: u32 = 0xFFFF_FFFD;
    let mut raw = x.min(LIM);
    raw = if y > LIM / raw { LIM } else { raw * y };
    raw = if z > LIM / raw { LIM } else { raw * z };
    raw.min(cap)
}

#[cfg(test)]
mod tests;
