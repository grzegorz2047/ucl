//! Console-shaped command lists and pipeline states.
//!
//! D3D12.X code compiled into a title writes command records straight into the command list
//! object (HANDOFF: "D3D12.X command list format"): +0x18 write pointer, +0x28 / +0x30
//! bounds, +0x344 + 4·i root parameter headers (filled by SetComputeRootSignature), and it
//! copies 28 bytes from +0x10 of the pipeline state object into the stream. So the title gets
//! UCL objects with that layout; the records are turned into PC commands at `close`:
//! each Dispatch gets the root arguments as the console passes them (`user_data`: the ones
//! that fit in user SGPRs s4…s15, the rest in a table in unified memory that s[0:1] points at)
//! and runs the translated pipeline on UCL's shader ABI.
//!
//! Compute only, and opt-in (`UCL_CONSOLE_LISTS=1`) until the graphics records are known.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::core::GUID;

use crate::util::{HRESULT, S_OK};

mod remap;
#[doc(hidden)]
pub use remap::Table as RemapTable;

const DLL: &str = "d3d12_xs.dll";
/// stream markers of our own (bits 31:30 = 10: neither a parameter header nor a dispatch)
const PIPE_MARKER: u32 = 0x8C0F_E002;
const RS_MARKER: u32 = 0x8C0F_E003;
const BARRIER_MARKER: u32 = 0x8C0F_E005;
const HEAPS_MARKER: u32 = 0x8C0F_E006;
const TRANSITIONS_MARKER: u32 = 0x8C0F_E007;
const COPY_BUFFER_MARKER: u32 = 0x8C0F_E008;
const CLEAR_UAV_MARKER: u32 = 0x8C0F_E009;
const COPY_TEXTURE_MARKER: u32 = 0x8C0F_E00A;
/// root parameter header: 0xC0000000 | i << 10 (bits 31:30 set: the inline code leaves its
/// dirty flag alone); the inline code adds the constant offset · 4 (bits 9:2) and
/// (count − 1) << 16
const PARAM_BASE: u32 = 0xC000_0000;
const DISPATCH: u32 = 0x4002_C400;
const LIST_SLOTS: usize = 600;
const PSO_SLOTS: usize = 64;
const CHUNK: usize = 1 << 20;
/// room past the visible end: inline writers check `write < end` and then write a record
const SLACK: usize = 4096;

pub fn enabled() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| std::env::var_os("UCL_CONSOLE_LISTS").is_some())
}

// ---------------------------------------------------------------------------------------
// root signature layouts (where each parameter sits in the root argument table)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Param {
    /// `count` 32-bit constants at byte `at`
    Constants { at: u32, count: u32 },
    /// root CBV / SRV / UAV: 64-bit GPU address at `at`
    Descriptor { at: u32 },
    /// descriptor table: 32-bit GPU address of its first descriptor (console shaders load
    /// it with the high half 0; amd_fidelityfx_upscaler_xbox.dll writes 1 word)
    Table { at: u32 },
}

/// Kind of a root descriptor parameter (`RTS0` parameter type or runtime root setter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RootViewKind {
    #[default]
    Unknown = 0,
    Cbv = 1,
    Srv = 2,
    Uav = 3,
}

/// Where a root signature's arguments go: all of them packed in order (`at`, `size` bytes);
/// the first `inline` bytes of that are passed in user SGPRs (compute from s4, graphics
/// stages from s8: `inline_gfx` bytes), the rest is the table.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub params: Vec<Param>,
    pub size: u32,
    pub inline: u32,
    pub inline_gfx: u32,
    /// the shaders index the view heap / the sampler heap themselves (the root signature's
    /// CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED / SAMPLER_HEAP_DIRECTLY_INDEXED): they take the 32-bit
    /// address of each from a user SGPR after the arguments, the view heap's first
    pub heaps: [bool; 2],
    pub inline_ms: u32,
    /// Exact descriptor ranges for superseded placements, owned by this root signature.
    /// None retains the full scan for layouts that cannot be narrowed.
    #[doc(hidden)]
    pub remap_tables: Option<Box<[RemapTable]>>,
    /// Exact declared `D3D12_DESCRIPTOR_RANGE_TYPE_UAV` (`kind == 1`) slots only.
    #[doc(hidden)]
    pub uav_tables: Option<Box<[RemapTable]>>,
}

const CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED: u32 = 0x400;
const SAMPLER_HEAP_DIRECTLY_INDEXED: u32 = 0x800;
/// Xbox-only root signature flags rejected by PC `CreateRootSignature`:
/// `FORCE_MEMORY_BASED_ABI` / `RAYTRACING` (`0x0100_0000`) spills all root parameters into the
/// memory argument table; `FORCE_COMPUTE_2_SPILL_AREA` (`0x0200_0000`) reserves a second compute
/// spill area on console hardware.
const FORCE_MEMORY_BASED_ABI: u32 = 0x0100_0000;
const XBOX_ROOT_SIGNATURE_FLAGS: u32 = 0x0300_0000;

/// Locate the `RTS0` payload byte range inside a DXBC container or bare `RTS0` blob.
fn rts0_range(blob: &[u8]) -> Option<(usize, usize)> {
    match crate::gpu::shader::container_parts(blob) {
        Some(parts) => {
            let p = parts.into_iter().find(|p| p.fourcc == "RTS0")?;
            let end = p.offset.checked_add(p.size)?;
            (end <= blob.len()).then_some((p.offset, end))
        }
        None => Some((0, blob.len())),
    }
}

/// Strip Xbox-only high-bit root signature flags (`0x0300_0000`) from `RTS0` and recompute the
/// DXBC container digest so PC `CreateRootSignature` accepts the real root signature instead of
/// falling back to an empty one. Returns `None` when no Xbox-only flags are set.
pub fn pc_root_signature_blob(blob: &[u8]) -> Option<Vec<u8>> {
    let (start, end) = rts0_range(blob)?;
    let flags_off = start.checked_add(20)?;
    if flags_off + 4 > end {
        return None;
    }
    let flags = u32::from_le_bytes(blob[flags_off..flags_off + 4].try_into().ok()?);
    if flags & XBOX_ROOT_SIGNATURE_FLAGS == 0 {
        return None;
    }
    let mut out = blob.to_vec();
    out[flags_off..flags_off + 4].copy_from_slice(&(flags & !XBOX_ROOT_SIGNATURE_FLAGS).to_le_bytes());
    if out.len() >= 32 && &out[..4] == b"DXBC" {
        let digest = crate::gpu::dxil::container::hash(&out[20..]);
        out[4..20].copy_from_slice(&digest);
    }
    Some(out)
}

/// User SGPRs the console's compiler gives root arguments: compute s4…s15 (s0…s3 are the
/// driver's), graphics stages (VS, PS) s8…s31 (s0…s7: the driver's, s[4:5] of a VS the
/// fetch shader) – both measured on its output (`tests/console_shaders.rs`).
const INLINE_SGPRS: u32 = 12;
const INLINE_SGPRS_GFX: u32 = 24;
const INLINE_SGPRS_MS: u32 = 16;
const FIRST_SGPR: usize = 4;
const FIRST_SGPR_GFX: usize = 8;
const FIRST_SGPR_MS: usize = 16;
/// Most bytes of root arguments a layout has. The PC's limit is 64 DWORDs (256 bytes: a
/// constant or a table 1, a root descriptor 2, D3D12 "Root Signature Limits"); the console's
/// is not known, so 16 times that. A malformed blob (a count of 0x3FFF_FFFF constants) gets no
/// layout instead of one of gigabytes, which every Set*RootSignature allocates.
const MAX_ARGS: u32 = 4096;
/// Maximum number of descriptor slots inspected per root descriptor table for `sparse_reads`.
const MAX_TABLE_SCAN_SLOTS: u32 = 32;
/// Prefix slots scanned when a view descriptor table contains an unbounded (`u32::MAX`) range.
const UNBOUNDED_TABLE_SCAN_SLOTS: u32 = 8;

/// Number of view-heap slots to inspect for buffer V# backing ranges on a root descriptor table
/// parameter (`0` for sampler tables; `1..=MAX_TABLE_SCAN_SLOTS` for CBV/SRV/UAV view tables).
fn table_view_slots_from_rts0(rts0: &[u8], version: u32, pay: usize) -> u16 {
    let r = |o: usize| rts0.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let Some(num_ranges) = r(pay) else {
        return 1;
    };
    let Some(ranges_off) = r(pay + 4).map(|v| v as usize) else {
        return 1;
    };
    if num_ranges == 0 {
        return 1;
    }
    let (range_stride, offset_field) = if version == 1 { (20usize, 16usize) } else { (24usize, 20usize) };
    let mut cursor = 0u32;
    let mut max_end = 0u32;
    let mut saw_view = false;
    for j in 0..(num_ranges as usize).min(64) {
        let Some(base) = ranges_off.checked_add(j * range_stride) else {
            break;
        };
        let (Some(range_type), Some(num_desc), Some(off)) = (r(base), r(base + 4), r(base + offset_field)) else {
            break;
        };
        // D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER = 3; sampler tables cannot mix with CBV/SRV/UAV views.
        if range_type == 3 {
            return 0;
        }
        saw_view = true;
        let start = if off == u32::MAX { cursor } else { off };
        let (end, next_cursor) = if num_desc == u32::MAX {
            (start.saturating_add(UNBOUNDED_TABLE_SCAN_SLOTS), start.saturating_add(1))
        } else {
            let e = start.saturating_add(num_desc);
            (e, e)
        };
        max_end = max_end.max(end);
        cursor = next_cursor;
    }
    if !saw_view {
        return 1;
    }
    max_end.min(MAX_TABLE_SCAN_SLOTS) as u16
}

/// Declared slot span for any descriptor table (views or samplers) from an `RTS0` parameter.
fn table_all_slots_from_rts0(rts0: &[u8], version: u32, pay: usize) -> u16 {
    let r = |o: usize| rts0.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (Some(num_ranges), Some(ranges_off)) = (r(pay), r(pay + 4).map(|v| v as usize)) else {
        return 0;
    };
    if num_ranges == 0 {
        return 0;
    }
    let (range_stride, offset_field) = if version == 1 { (20usize, 16usize) } else { (24usize, 20usize) };
    let mut cursor = 0u32;
    let mut max_end = 0u32;
    for j in 0..(num_ranges as usize).min(64) {
        let Some(base) = ranges_off.checked_add(j * range_stride) else {
            break;
        };
        let (Some(_range_type), Some(num_desc), Some(off)) = (r(base), r(base + 4), r(base + offset_field)) else {
            break;
        };
        let start = if off == u32::MAX { cursor } else { off };
        let (end, next_cursor) = if num_desc == u32::MAX {
            (start.saturating_add(UNBOUNDED_TABLE_SCAN_SLOTS), start.saturating_add(1))
        } else {
            let e = start.saturating_add(num_desc);
            (e, e)
        };
        max_end = max_end.max(end);
        cursor = next_cursor;
    }
    max_end.min(MAX_TABLE_SCAN_SLOTS) as u16
}

fn all_table_slots_from_blob(blob: &[u8]) -> Option<Vec<u16>> {
    let rts0 = match crate::gpu::shader::container_parts(blob) {
        Some(parts) => {
            let p = parts.into_iter().find(|p| p.fourcc == "RTS0")?;
            blob.get(p.offset..p.offset + p.size)?.to_vec()
        }
        None => blob.to_vec(),
    };
    let r = |o: usize| rts0.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let version = r(0)?;
    let (n, poff) = (r(4)? as usize, r(8)? as usize);
    let mut slots = Vec::with_capacity(n);
    for k in 0..n {
        let (ty, pay) = (r(poff + 12 * k)?, r(poff + 12 * k + 8)? as usize);
        slots.push(if ty == 0 { table_all_slots_from_rts0(&rts0, version, pay) } else { 0 });
    }
    Some(slots)
}

/// Layout, per-parameter descriptor kinds, and per-parameter view-table scan slot counts from a
/// serialized root signature: a DXBC container with `RTS0` or a bare `RTS0`.
pub fn layout_metadata_from_blob(blob: &[u8]) -> Option<(Layout, Vec<RootViewKind>, Vec<u16>)> {
    let rts0 = match crate::gpu::shader::container_parts(blob) {
        Some(parts) => {
            let p = parts.into_iter().find(|p| p.fourcc == "RTS0")?;
            blob.get(p.offset..p.offset + p.size)?.to_vec()
        }
        None => blob.to_vec(),
    };
    let r = |o: usize| rts0.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let version = r(0)?;
    let (n, poff) = (r(4)? as usize, r(8)? as usize);
    let flags = r(20).unwrap_or(0);
    let mut l = Layout { heaps: [CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, SAMPLER_HEAP_DIRECTLY_INDEXED].map(|f| flags & f != 0), ..Default::default() };
    let mut kinds = Vec::with_capacity(n);
    let mut table_slots = Vec::with_capacity(n);
    let mut remaps = Vec::new();
    let mut uav_tables = Vec::new();
    // the parameters go into user SGPRs in order while each fits whole; from the first one
    // that does not, the rest go to the table (packed from its start) – as the console's
    // compiler expects them (HANDOFF: root argument binding). Under FORCE_MEMORY_BASED_ABI every
    // parameter starts spilled in the memory table.
    let force_mem = flags & FORCE_MEMORY_BASED_ABI != 0;
    let (mut spilled, mut spilled_gfx, mut spilled_ms) = (force_mem, force_mem, force_mem);
    for k in 0..n {
        let (ty, pay) = (r(poff + 12 * k)?, r(poff + 12 * k + 8)? as usize);
        let (p, kind, slots) = match ty {
            1 => (Param::Constants { at: l.size, count: r(pay + 8)? }, RootViewKind::Unknown, 0),
            2 => (Param::Descriptor { at: l.size }, RootViewKind::Cbv, 0),
            3 => (Param::Descriptor { at: l.size }, RootViewKind::Srv, 0),
            4 => (Param::Descriptor { at: l.size }, RootViewKind::Uav, 0),
            _ => (Param::Table { at: l.size }, RootViewKind::Unknown, table_view_slots_from_rts0(&rts0, version, pay)),
        };
        let bytes = match p {
            Param::Constants { count, .. } => count.checked_mul(4)?,
            Param::Table { .. } => 4,
            Param::Descriptor { .. } => 8,
        };
        // the inline sums below are at most the size
        let size = l.size.checked_add(bytes).filter(|&s| s <= MAX_ARGS)?;
        spilled |= l.inline + bytes > 4 * INLINE_SGPRS;
        if !spilled {
            l.inline += bytes;
        }
        spilled_gfx |= l.inline_gfx + bytes > 4 * INLINE_SGPRS_GFX;
        if !spilled_gfx {
            l.inline_gfx += bytes;
        }
        spilled_ms |= l.inline_ms + bytes > 4 * INLINE_SGPRS_MS;
        if !spilled_ms {
            l.inline_ms += bytes;
        }
        if let Param::Table { at } = p {
            if let Some(table) = remap::Table::plan(at, ty, &rts0, version, pay) {
                remaps.push(table);
            }
            if let Some(uav_t) = remap::Table::plan_uav(at, ty, &rts0, version, pay) {
                uav_tables.push(uav_t);
            }
        }
        l.size = size;
        l.params.push(p);
        kinds.push(kind);
        table_slots.push(slots);
    }
    // Directly indexed view heaps may be read outside the declared tables.
    if !l.heaps[0] && poff >= 24 && poff % 4 == 0
        && (remaps.iter().any(|t| !t.full_span())
            || remaps.len() != l.params.iter().filter(|p| matches!(p, Param::Table { .. })).count())
    {
        l.remap_tables = Some(remaps.into_boxed_slice());
    }
    if !uav_tables.is_empty() {
        l.uav_tables = Some(uav_tables.into_boxed_slice());
    }
    Some((l, kinds, table_slots))
}

/// Layout and per-parameter descriptor kinds from a serialized root signature: a DXBC container
/// with `RTS0` or a bare `RTS0`.
pub fn layout_and_kinds_from_blob(blob: &[u8]) -> Option<(Layout, Vec<RootViewKind>)> {
    layout_metadata_from_blob(blob).map(|(l, kinds, _)| (l, kinds))
}

/// Layout from a serialized root signature: a DXBC container with RTS0 or a bare RTS0.
pub fn layout_from_blob(blob: &[u8]) -> Option<Layout> {
    layout_and_kinds_from_blob(blob).map(|(l, _)| l)
}

/// The addresses of the root views (root CBV / SRV / UAV) among `args`, packed by `l`.
pub(super) fn root_views<'a>(l: &'a Layout, args: &'a [u8]) -> impl Iterator<Item = u64> + 'a {
    l.params.iter().filter_map(move |p| match *p {
        Param::Descriptor { at } => args.get(at as usize..at as usize + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap())),
        _ => None,
    })
}

/// The `(slot, kind, va)` tuples of the root views (root CBV / SRV / UAV) among `args`, packed by `l`.
pub(super) fn root_view_entries<'a>(
    l: &'a Layout,
    kinds: Option<&'a [RootViewKind]>,
    args: &'a [u8],
) -> impl Iterator<Item = (u32, RootViewKind, u64)> + 'a {
    l.params.iter().enumerate().filter_map(move |(slot, p)| match *p {
        Param::Descriptor { at } => args.get(at as usize..at as usize + 8).map(|b| {
            let va = u64::from_le_bytes(b.try_into().unwrap());
            let kind = kinds.and_then(|ks| ks.get(slot).copied()).unwrap_or(RootViewKind::Unknown);
            (slot as u32, kind, va)
        }),
        _ => None,
    })
}

/// The user SGPRs of a dispatch: s[0:1] = `table_at` (where the bytes of `args` past the
/// inline part are), from s4 the inline part of `args` (all arguments packed by `l`).
pub fn user_data(l: &Layout, args: &[u8], table_at: u64) -> Vec<u32> {
    sgprs(FIRST_SGPR, l.inline, args, table_at)
}

/// Bytes of a compute dispatch's arguments that go in user SGPRs: the layout's rule, but
/// never more than the shader itself has registers for. `user_sgprs` is the shader's own
/// count (`real::pso_user_sgprs`; None = not known, the rule alone). The console's newer
/// compiler follows the rule; XboxBvhBuilder.dll's shaders were built with four user SGPRs
/// whatever their root signature (s4 is the group id) and take every argument from the
/// table, also where the first ones would fit. Parameters stay whole: the inline part ends
/// where the last parameter that fits the shader's registers ends.
pub fn inline_for(l: &Layout, user_sgprs: Option<u32>) -> u32 {
    let Some(user) = user_sgprs else { return l.inline };
    let has = 4 * user.saturating_sub(FIRST_SGPR as u32);
    if l.inline <= has {
        return l.inline;
    }
    let end = |p: &Param| match *p {
        Param::Constants { at, count } => at + 4 * count,
        Param::Descriptor { at } => at + 8,
        Param::Table { at } => at + 4,
    };
    l.params.iter().map(end).take_while(|&e| e <= has).last().unwrap_or(0)
}

/// `user_data` for a shader with `user_sgprs` user SGPRs (`inline_for`).
pub fn user_data_for(l: &Layout, user_sgprs: Option<u32>, args: &[u8], table_at: u64) -> Vec<u32> {
    sgprs(FIRST_SGPR, inline_for(l, user_sgprs), args, table_at)
}

/// `user_data` of a draw: the vertex and pixel shader's user SGPRs (inline from s8).
pub fn user_data_gfx(l: &Layout, args: &[u8], table_at: u64) -> Vec<u32> {
    sgprs(FIRST_SGPR_GFX, l.inline_gfx, args, table_at)
}

/// `sgprs` (`user_data_for` / `user_data_gfx`) and the addresses of the view heap and the sampler
/// heap set that the shaders index (`Layout::heaps`). A compute shader without registers left
/// for them (`user_sgprs`: its count) gets none.
pub fn with_heaps(l: &Layout, user_sgprs: Option<u32>, mut sgprs: Vec<u32>, heaps: [u32; 2]) -> Vec<u32> {
    for (_, base) in l.heaps.iter().zip(heaps).filter(|(&used, _)| used) {
        if user_sgprs.is_some_and(|n| sgprs.len() as u32 >= n) {
            break;
        }
        sgprs.push(base);
    }
    sgprs
}

pub fn user_data_ms(l: &Layout, args: &[u8], table_at: u64) -> Vec<u32> {
    let mut s = vec![0u32; FIRST_SGPR_MS];
    s[8] = table_at as u32;
    s[9] = (table_at >> 32) as u32;
    let inline = &args[..(l.inline_ms as usize).min(args.len())];
    s.extend(inline.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(w)
    }));
    s
}

fn sgprs(first: usize, inline: u32, args: &[u8], table_at: u64) -> Vec<u32> {
    let mut s = vec![0u32; first];
    s[0] = table_at as u32;
    s[1] = (table_at >> 32) as u32;
    let inline = &args[..(inline as usize).min(args.len())];
    s.extend(inline.chunks(4).map(|c| {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(w)
    }));
    s
}

/// Zero-allocation counterpart of `with_heaps(l, user_sgprs, user_data_for(...), heaps)` writing
/// directly into a zero-initialized `io` buffer (`KERNEL_SGPRS` words).
pub(super) fn fill_user_data_for(
    l: &Layout,
    user_sgprs: Option<u32>,
    args: &[u8],
    table_at: u64,
    heaps: [u32; 2],
    out: &mut [u32],
) {
    let written = fill_sgprs(out, FIRST_SGPR, 0, inline_for(l, user_sgprs), args, table_at);
    append_heaps(out, written, l, user_sgprs, heaps);
}

/// Zero-allocation counterpart of `with_heaps(l, None, user_data_gfx(...), heaps)`.
pub(super) fn fill_user_data_gfx(
    l: &Layout,
    args: &[u8],
    table_at: u64,
    heaps: [u32; 2],
    out: &mut [u32],
) {
    let written = fill_sgprs(out, FIRST_SGPR_GFX, 0, l.inline_gfx, args, table_at);
    append_heaps(out, written, l, None, heaps);
}

/// Zero-allocation counterpart of `with_heaps(l, None, user_data_ms(...), heaps)`.
pub(super) fn fill_user_data_ms(
    l: &Layout,
    args: &[u8],
    table_at: u64,
    heaps: [u32; 2],
    out: &mut [u32],
) {
    let written = fill_sgprs(out, FIRST_SGPR_MS, 8, l.inline_ms, args, table_at);
    append_heaps(out, written, l, None, heaps);
}

fn fill_sgprs(out: &mut [u32], first: usize, table_slot: usize, inline: u32, args: &[u8], table_at: u64) -> usize {
    if table_slot + 1 < out.len() {
        out[table_slot] = table_at as u32;
        out[table_slot + 1] = (table_at >> 32) as u32;
    }
    let inline = &args[..(inline as usize).min(args.len())];
    let mut idx = first;
    for c in inline.chunks(4) {
        if idx >= out.len() {
            break;
        }
        out[idx] = if c.len() == 4 {
            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
        } else {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        };
        idx += 1;
    }
    idx
}

fn append_heaps(out: &mut [u32], mut idx: usize, l: &Layout, user_sgprs: Option<u32>, heaps: [u32; 2]) {
    for (_, base) in l.heaps.iter().zip(heaps).filter(|(&used, _)| used) {
        if idx >= out.len() || user_sgprs.is_some_and(|n| idx as u32 >= n) {
            break;
        }
        out[idx] = base;
        idx += 1;
    }
}

static LAYOUTS: super::sharded::Sharded<Arc<Layout>> = super::sharded::Sharded::new();
static LAYOUT_KINDS: super::sharded::Sharded<Arc<Vec<RootViewKind>>> = super::sharded::Sharded::new();
static TABLE_VIEW_SLOTS: super::sharded::Sharded<Arc<Vec<u16>>> = super::sharded::Sharded::new();
static TABLE_ALL_SLOTS: super::sharded::Sharded<Arc<Vec<u16>>> = super::sharded::Sharded::new();

/// A root signature was created from `blob`: remember its argument layout, descriptor kinds,
/// and per-table slot counts.
pub fn note_root_signature(rs: usize, blob: &[u8]) {
    if let Some((l, kinds, table_slots)) = layout_metadata_from_blob(blob) {
        LAYOUTS.insert(rs, Arc::new(l));
        LAYOUT_KINDS.insert(rs, Arc::new(kinds));
        TABLE_VIEW_SLOTS.insert(rs, Arc::new(table_slots));
    }
    if let Some(all_slots) = all_table_slots_from_blob(blob) {
        TABLE_ALL_SLOTS.insert(rs, Arc::new(all_slots));
    }
}

pub(super) fn layout_of(rs: usize) -> Option<Arc<Layout>> {
    LAYOUTS.get(rs)
}

pub(super) fn descriptor_kinds_of(rs: usize) -> Option<Arc<Vec<RootViewKind>>> {
    LAYOUT_KINDS.get(rs)
}

pub(super) fn table_view_slots_of(rs: usize) -> Option<Arc<Vec<u16>>> {
    TABLE_VIEW_SLOTS.get(rs)
}

pub(super) fn table_all_slots_of(rs: usize) -> Option<Arc<Vec<u16>>> {
    TABLE_ALL_SLOTS.get(rs)
}

/// Both are the layout of the same root signature object (not merely of one at the same
/// address: a signature made at a freed one's address has a layout of its own).
pub(super) fn same_layout(a: &Option<Arc<Layout>>, b: &Option<Arc<Layout>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------
// pipeline states
// ---------------------------------------------------------------------------------------

/// +0x10..+0x2B is the pipeline packet the inline code copies into the stream.
#[repr(C)]
struct ConsolePso {
    vtable: *const usize,
    refs: AtomicU32,
    _pad: u32,
    packet: [u32; 4], // marker, 0, self (64-bit)
    flags: u64,       // bit 20 is copied to list +0x141
    tail: u32,
    _pad2: u32,
    pc: usize,
    translated: bool,
    /// root signature of the translated pipeline (static samplers; 0 = the plain ABI one)
    rs: usize,
}

fn pc_vtable_call(obj: usize, slot: usize) -> usize {
    unsafe { *(*(obj as *const *const usize)).add(slot) }
}

unsafe extern "system" fn pso_qi(this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    *ppv = this;
    pso_addref(this);
    S_OK
}
unsafe extern "system" fn pso_addref(this: *mut c_void) -> u32 {
    (*(this as *mut ConsolePso)).refs.fetch_add(1, Ordering::AcqRel) + 1
}
unsafe extern "system" fn pso_release(this: *mut c_void) -> u32 {
    let p = this as *mut ConsolePso;
    let n = (*p).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let release: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(pc_vtable_call((*p).pc, 2));
        release((*p).pc);
        drop(Box::from_raw(p));
    }
    n
}
/// ID3D12Object / DeviceChild / PipelineState methods 3..=8 go to the PC object
macro_rules! pso_forward {
    ($($name:ident = $slot:literal),*) => {$(
        unsafe extern "system" fn $name(this: *mut c_void, a: usize, b: usize, c: usize) -> HRESULT {
            let pc = (*(this as *mut ConsolePso)).pc;
            let f: unsafe extern "system" fn(usize, usize, usize, usize) -> HRESULT = std::mem::transmute(pc_vtable_call(pc, $slot));
            f(pc, a, b, c)
        }
    )*};
}
pso_forward!(pso_3 = 3, pso_4 = 4, pso_5 = 5, pso_6 = 6, pso_7 = 7, pso_8 = 8);

fn pso_vtable() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        let mut v: Vec<usize> = (0..PSO_SLOTS).map(|i| crate::stubs::make_stub_info(DLL, &format!("ID3D12PipelineState(console)::#{i}"), 0).0).collect();
        let known: [usize; 9] = [pso_qi as usize, pso_addref as usize, pso_release as usize, pso_3 as usize, pso_4 as usize, pso_5 as usize, pso_6 as usize, pso_7 as usize, pso_8 as usize];
        v[..9].copy_from_slice(&known);
        Box::leak(v.into_boxed_slice()).as_ptr() as usize
    })
}

/// Wrap a PC pipeline state (its reference moves into the wrapper) for console code.
pub unsafe fn wrap_pso(pc: *mut c_void, translated: bool, rs: usize) -> *mut c_void {
    let p = Box::into_raw(Box::new(ConsolePso {
        vtable: pso_vtable() as *const usize,
        refs: AtomicU32::new(1),
        _pad: 0,
        packet: [PIPE_MARKER, 0, 0, 0],
        flags: 0,
        tail: 0,
        _pad2: 0,
        pc: pc as usize,
        translated,
        rs,
    }));
    (*p).packet[2] = p as usize as u32;
    (*p).packet[3] = (p as usize >> 32) as u32;
    p as *mut c_void
}

// ---------------------------------------------------------------------------------------
// command lists
// ---------------------------------------------------------------------------------------

const F_WRITE: usize = 0x18;
const F_DISPATCH_END: usize = 0x28;
const F_END: usize = 0x30;
const F_HEADERS: usize = 0x344;
const MAX_PARAMS: usize = 64;
const OBJECT_BYTES: usize = 0x1000;

struct ListState {
    pc: usize,
    /// allocator the current recording uses (its Reset frees `uma`)
    allocator: usize,
    refs: u32,
    /// record chunks: (start, bytes used – filled in when the next chunk starts / at close)
    chunks: Vec<(Box<[u8]>, usize)>,
    /// unified-memory blocks owned by the list (upload memory, argument tables, io)
    uma: Vec<usize>,
    /// where the next draw's argument table and io go (blocks in `uma`)
    arena: crate::gpu::uma::Arena,
}

static LISTS: Mutex<Option<HashMap<usize, ListState>>> = Mutex::new(None);
/// unified-memory blocks of finished recordings by the PC allocator they were on, freed when the
/// GPU is done with it (it is reset, or `alloc_pool` sees it pass their submits)
static PENDING: Mutex<Option<HashMap<usize, Vec<usize>>>> = Mutex::new(None);

/// Unified-memory blocks a recording on the PC allocator `allocator` uses: freed when the GPU is
/// done with it (no allocator known: kept until the next reset of any – never freed early).
pub(super) fn hold_until_reset(allocator: usize, blocks: Vec<usize>) {
    if !blocks.is_empty() {
        PENDING.lock().unwrap().get_or_insert_with(HashMap::new).entry(allocator).or_default().extend(blocks);
    }
}

/// Unified-memory blocks recordings hold until their allocators reset: (allocators, blocks).
pub fn pending_blocks() -> (usize, usize) {
    PENDING.lock().unwrap().as_ref().map_or((0, 0), |m| (m.len(), m.values().map(|v| v.len()).sum()))
}

#[cfg(test)]
pub(crate) fn take_pending_for_test(allocator: usize) -> Vec<usize> {
    PENDING.lock().unwrap().as_mut().and_then(|m| m.remove(&allocator)).unwrap_or_default()
}

/// The GPU no longer uses what recordings on the PC allocator `allocator` put in unified memory:
/// it was reset, or `alloc_pool` saw the GPU pass their submits.
pub fn allocator_reset(allocator: *mut c_void) {
    let blocks = PENDING.lock().unwrap().as_mut().and_then(|m| m.remove(&(allocator as usize)));
    if let Some(b) = blocks {
        unsafe { free_uma(&b) };
    }
    super::bind::release_allocator_res(allocator as usize);
}

fn with_list<R>(obj: usize, f: impl FnOnce(&mut ListState) -> R) -> Option<R> {
    LISTS.lock().unwrap().as_mut()?.get_mut(&obj).map(f)
}

unsafe fn field(obj: usize, at: usize) -> *mut usize {
    (obj + at) as *mut usize
}

/// start a fresh record chunk (the previous one keeps what was written)
unsafe fn new_chunk(obj: usize, st: &mut ListState) {
    if let Some(last) = st.chunks.last_mut() {
        last.1 = *field(obj, F_WRITE) - last.0.as_ptr() as usize;
    }
    let c = vec![0u8; CHUNK].into_boxed_slice();
    let start = c.as_ptr() as usize;
    st.chunks.push((c, 0));
    *field(obj, F_WRITE) = start;
    *field(obj, F_END) = start + CHUNK - SLACK;
    *field(obj, F_DISPATCH_END) = start + CHUNK - SLACK;
}

/// append a record (methods: the same encodings the inline code writes)
unsafe fn push(obj: usize, words: &[u32]) {
    let w = *field(obj, F_WRITE);
    if w + 4 * words.len() > *field(obj, F_END) + SLACK / 2 {
        with_list(obj, |st| new_chunk(obj, st));
    }
    let w = *field(obj, F_WRITE);
    std::ptr::copy_nonoverlapping(words.as_ptr(), w as *mut u32, words.len());
    *field(obj, F_WRITE) = w + 4 * words.len();
}

fn header(i: usize) -> u32 {
    PARAM_BASE | (i as u32) << 10
}

unsafe extern "system" fn cl_qi(this: *mut c_void, _riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    *ppv = this;
    cl_addref(this);
    S_OK
}
unsafe extern "system" fn cl_addref(this: *mut c_void) -> u32 {
    with_list(this as usize, |st| {
        st.refs += 1;
        st.refs
    })
    .unwrap_or(1)
}
unsafe extern "system" fn cl_release(this: *mut c_void) -> u32 {
    let obj = this as usize;
    let left = with_list(obj, |st| {
        st.refs -= 1;
        st.refs
    })
    .unwrap_or(0);
    if left == 0 {
        super::title_textures::forget_list_closed(obj);
        if let Some(st) = LISTS.lock().unwrap().as_mut().and_then(|m| m.remove(&obj)) {
            super::list_x::clear_list_named_resources(st.pc);
            free_uma(&st.uma);
            let release: unsafe extern "system" fn(usize) -> u32 = std::mem::transmute(pc_vtable_call(st.pc, 2));
            release(st.pc);
        }
        drop(Box::from_raw(std::slice::from_raw_parts_mut(obj as *mut u8, OBJECT_BYTES)));
    }
    left
}
/// ID3D12Object / DeviceChild / CommandList methods 3..=8 go to the PC list
macro_rules! list_forward {
    ($($name:ident = $slot:literal),*) => {$(
        unsafe extern "system" fn $name(this: *mut c_void, a: usize, b: usize, c: usize) -> usize {
            let Some(pc) = with_list(this as usize, |st| st.pc) else { return 0 };
            let f: unsafe extern "system" fn(usize, usize, usize, usize) -> usize = std::mem::transmute(pc_vtable_call(pc, $slot));
            f(pc, a, b, c)
        }
    )*};
}
list_forward!(cl_3 = 3, cl_4 = 4, cl_5 = 5, cl_6 = 6, cl_7 = 7, cl_8 = 8);

unsafe extern "system" fn cl_close(this: *mut c_void) -> HRESULT {
    match close(this) {
        Ok(_) => S_OK,
        Err(e) => {
            crate::xlog_error!("console list: Close – {e}");
            crate::util::E_FAIL
        }
    }
}

unsafe extern "system" fn cl_reset(this: *mut c_void, allocator: *mut c_void, pso: *mut c_void) -> HRESULT {
    let obj = this as usize;
    let Some((pc, old_alloc, blocks)) = with_list(obj, |st| {
        st.chunks.clear();
        st.arena = Default::default();
        (st.pc, std::mem::replace(&mut st.allocator, allocator as usize), std::mem::take(&mut st.uma))
    }) else {
        return crate::util::E_FAIL;
    };
    super::title_textures::forget_list_closed(obj);
    super::list_x::clear_list_named_resources(pc);
    // what the previous recording left in unified memory lives until its allocator resets
    if !blocks.is_empty() {
        PENDING.lock().unwrap().get_or_insert_with(HashMap::new).entry(old_alloc).or_default().extend(blocks);
    }
    with_list(obj, |st| new_chunk(obj, st));
    let f: unsafe extern "system" fn(usize, *mut c_void, *mut c_void) -> HRESULT = std::mem::transmute(pc_vtable_call(pc, 10));
    // The adopted physical slot reaches real::cl_reset, which resolves and records the initial
    // generation. Do not clear that capture again in this outer console wrapper.
    forward_reset(pc, allocator, pso, |pc, allocator, pso| f(pc, allocator, pso))
}

unsafe fn forward_reset(
    pc: usize,
    allocator: *mut c_void,
    pso: *mut c_void,
    call: impl FnOnce(usize, *mut c_void, *mut c_void) -> HRESULT,
) -> HRESULT {
    call(pc, allocator, pc_pso(pso))
}

unsafe extern "system" fn cl_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    push(this as usize, &[DISPATCH, x, y, z]);
}
unsafe extern "system" fn cl_set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
    if pso.is_null() || *(pso as *const usize) != pso_vtable() {
        crate::xlog_warn!("console list: SetPipelineState with an object not from UCL ({pso:?}) – skipping");
        return;
    }
    let words: [u32; 7] = std::ptr::read((pso as usize + 0x10) as *const [u32; 7]);
    push(this as usize, &words);
}
unsafe extern "system" fn cl_set_compute_root_signature(this: *mut c_void, rs: *mut c_void) {
    let obj = this as usize;
    let n = layout_of(rs as usize).map(|l| l.params.len()).unwrap_or(0);
    if n == 0 {
        crate::xlog_warn!("console list: SetComputeRootSignature – unknown layout ({rs:?})");
    }
    for i in 0..MAX_PARAMS {
        *((obj + F_HEADERS + 4 * i) as *mut u32) = header(i);
    }
    push(obj, &[RS_MARKER, 0, rs as usize as u32, (rs as usize >> 32) as u32]);
}
unsafe extern "system" fn cl_set_root_constant(this: *mut c_void, i: u32, value: u32, offset: u32) {
    push(this as usize, &[header(i as usize) + 4 * offset, value]);
}
unsafe extern "system" fn cl_set_root_constants(this: *mut c_void, i: u32, n: u32, data: *const u32, offset: u32) {
    if n == 0 {
        return;
    }
    let mut w = vec![header(i as usize) + 4 * offset + ((n - 1) << 16)];
    w.extend_from_slice(std::slice::from_raw_parts(data, n as usize));
    push(this as usize, &w);
}
unsafe extern "system" fn cl_set_root_descriptor(this: *mut c_void, i: u32, va: u64) {
    push(this as usize, &[header(i as usize), va as u32, (va >> 32) as u32]);
}
unsafe extern "system" fn cl_set_root_uav(this: *mut c_void, i: u32, va: u64) {
    super::sparse::note_gpu_write_range(va as usize, 1);
    cl_set_root_descriptor(this, i, va);
}
/// #32 SetDescriptorHeaps(n, heaps)
unsafe extern "system" fn cl_set_descriptor_heaps(this: *mut c_void, n: u32, heaps: *const usize) {
    let mut w = vec![HEAPS_MARKER, n];
    for k in 0..n as usize {
        let h = *heaps.add(k);
        w.extend([h as u32, (h >> 32) as u32]);
    }
    push(this as usize, &w);
}
/// #26 ResourceBarrier(n, barriers): D3D12_RESOURCE_BARRIER, 32 bytes each
unsafe extern "system" fn cl_resource_barrier(this: *mut c_void, n: u32, barriers: *const [u32; 8]) {
    let mut w = vec![TRANSITIONS_MARKER, n];
    let mut named = Vec::new();
    for k in 0..n as usize {
        let b = *barriers.add(k);
        match b[0] {
            0 | 2 => {
                let r = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                if r != 0 { named.push(r); }
            }
            1 => {
                let r0 = (b[2] as u64 | (b[3] as u64) << 32) as usize;
                let r1 = (b[4] as u64 | (b[5] as u64) << 32) as usize;
                if r0 != 0 { named.push(r0); }
                if r1 != 0 { named.push(r1); }
            }
            _ => {}
        }
        w.extend_from_slice(&b);
    }
    if !named.is_empty() {
        if let Some(pc) = with_list(this as usize, |st| st.pc) {
            super::list_x::note_list_named_many_use(pc, &named, super::late_release::list_use::BARRIER);
        }
    }
    push(this as usize, &w);
}
/// #15 CopyBufferRegion(dst, dst offset, src, src offset, bytes)
unsafe extern "system" fn cl_copy_buffer_region(this: *mut c_void, dst: usize, dst_off: u64, src: usize, src_off: u64, n: u64) {
    if let Some(pc) = with_list(this as usize, |st| st.pc) {
        super::list_x::note_list_named_many_use(pc, &[dst, src], super::late_release::list_use::COPY);
    }
    let mut w = vec![COPY_BUFFER_MARKER];
    for v in [dst as u64, dst_off, src as u64, src_off, n] {
        w.extend([v as u32, (v >> 32) as u32]);
    }
    push(this as usize, &w);
}
/// #53 / #54 ClearUnorderedAccessViewUint / Float(gpu handle, cpu handle, resource, values[4],
/// rect count, rects) – amd_fidelityfx_upscaler_xbox.dll picks #54 for float targets
unsafe fn clear_uav(this: *mut c_void, float: bool, gpu: u64, cpu: u64, res: usize, values: *const u32, rects: u32) {
    if rects != 0 {
        crate::xlog_warn!("console list: ClearUnorderedAccessView with {rects} rectangles – clearing the whole view");
    }
    if let Some(pc) = with_list(this as usize, |st| st.pc) {
        super::list_x::note_list_named_use(pc, res, super::late_release::list_use::COPY);
    }
    let mut w = vec![CLEAR_UAV_MARKER, float as u32];
    for v in [gpu, cpu, res as u64] {
        w.extend([v as u32, (v >> 32) as u32]);
    }
    w.extend_from_slice(std::slice::from_raw_parts(values, 4));
    push(this as usize, &w);
}
unsafe extern "system" fn cl_clear_uav_uint(this: *mut c_void, gpu: u64, cpu: u64, res: usize, values: *const u32, rects: u32, _r: *const c_void) {
    clear_uav(this, false, gpu, cpu, res, values, rects);
}
unsafe extern "system" fn cl_clear_uav_float(this: *mut c_void, gpu: u64, cpu: u64, res: usize, values: *const u32, rects: u32, _r: *const c_void) {
    clear_uav(this, true, gpu, cpu, res, values, rects);
}
/// #85 CopyTextureRegion(dst location, x, y, z, src location, box) – 48-byte
/// D3D12_TEXTURE_COPY_LOCATION, 24-byte D3D12_BOX
unsafe extern "system" fn cl_copy_texture_region(this: *mut c_void, dst: *const [u32; 12], x: u32, y: u32, z: u32, src: *const [u32; 12], bx: *const [u32; 6]) {
    let dst_w = *dst;
    let src_w = *src;
    let dst_res = (dst_w[0] as u64 | (dst_w[1] as u64) << 32) as usize;
    let src_res = (src_w[0] as u64 | (src_w[1] as u64) << 32) as usize;
    if let Some(pc) = with_list(this as usize, |st| st.pc) {
        super::list_x::note_list_named_many_use(pc, &[dst_res, src_res], super::late_release::list_use::COPY);
    }
    let mut w = vec![COPY_TEXTURE_MARKER];
    w.extend_from_slice(&dst_w);
    w.extend([x, y, z]);
    w.extend_from_slice(&src_w);
    w.push(!bx.is_null() as u32);
    w.extend_from_slice(&bx.as_ref().copied().unwrap_or([0; 6]));
    push(this as usize, &w);
}
unsafe extern "system" fn cl_barrier(this: *mut c_void, _n: u32, _barriers: *const c_void) {
    push(this as usize, &[BARRIER_MARKER]);
}
unsafe extern "system" fn cl_allocate_upload_memory(this: *mut c_void, size: usize, align: usize) -> *mut u8 {
    let Some(u) = crate::gpu::uma::get() else { return std::ptr::null_mut() };
    let size = size.max(16);
    let align = align.max(16);
    if size <= crate::gpu::uma::ARENA_BLOCK / 2 {
        if let Some(p) = with_list(this as usize, |st| st.arena.take(u, size, align, &mut st.uma)).flatten() {
            return p;
        }
    }
    if u.has_sparse() {
        if let Some((p, _)) = super::sparse::alloc(size, align) {
            with_list(this as usize, |st| st.uma.push(p));
            return p as *mut u8;
        }
    }
    match u.alloc(size, align) {
        Some(p) => {
            with_list(this as usize, |st| st.uma.push(p as usize));
            p
        }
        None => std::ptr::null_mut(),
    }
}

fn list_vtable() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        let mut v: Vec<usize> = (0..LIST_SLOTS).map(|i| crate::stubs::make_stub_info(DLL, &format!("ID3D12GraphicsCommandList(console)::#{i}"), 0).0).collect();
        // console slots found on XboxBvhBuilder.dll (HANDOFF)
        for (slot, f) in [
            (0, cl_qi as usize),
            (1, cl_addref as usize),
            (2, cl_release as usize),
            (3, cl_3 as usize),
            (4, cl_4 as usize),
            (5, cl_5 as usize),
            (6, cl_6 as usize),
            (7, cl_7 as usize),
            (8, cl_8 as usize),
            (9, cl_close as usize),
            (10, cl_reset as usize),
            (14, cl_dispatch as usize),
            (15, cl_copy_buffer_region as usize),
            (25, cl_set_pipeline_state as usize),
            (26, cl_resource_barrier as usize),
            (32, cl_set_descriptor_heaps as usize),
            (53, cl_clear_uav_uint as usize),
            (54, cl_clear_uav_float as usize),
            (85, cl_copy_texture_region as usize),
            (33, cl_set_compute_root_signature as usize),
            (37, cl_set_root_constant as usize),
            (39, cl_set_root_constants as usize),
            (41, cl_set_root_descriptor as usize),
            (43, cl_set_root_descriptor as usize),
            (45, cl_set_root_uav as usize),
            (146, cl_barrier as usize),
            (148, cl_allocate_upload_memory as usize),
        ] {
            v[slot] = f;
        }
        Box::leak(v.into_boxed_slice()).as_ptr() as usize
    })
}

/// A console-shaped command list recording into `pc` (an open PC list; its reference moves
/// into the console list).
pub unsafe fn create(pc: *mut c_void) -> *mut c_void {
    create_with_allocator(pc, std::ptr::null_mut())
}

/// `create` for a list recording from `allocator` (its Reset frees the list's unified memory).
pub unsafe fn create_with_allocator(pc: *mut c_void, allocator: *mut c_void) -> *mut c_void {
    let obj = Box::into_raw(vec![0u8; OBJECT_BYTES].into_boxed_slice()) as *mut u8 as usize;
    *field(obj, 0) = list_vtable();
    let mut st = ListState { pc: pc as usize, allocator: allocator as usize, refs: 1, chunks: Vec::new(), uma: Vec::new(), arena: Default::default() };
    new_chunk(obj, &mut st);
    LISTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(obj, st);
    obj as *mut c_void
}

/// The PC list behind a console list (for ExecuteCommandLists).
pub fn pc_list(obj: *mut c_void) -> Option<*mut c_void> {
    if obj.is_null() || unsafe { *(obj as *const usize) } != list_vtable() {
        return None;
    }
    with_list(obj as usize, |st| st.pc as *mut c_void)
}

/// Whether `pc` is the internal PC command list behind an active `console_list` wrapper.
pub(super) fn is_backing(pc: *mut c_void) -> bool {
    if !enabled() || pc.is_null() {
        return false;
    }
    let p = pc as usize;
    LISTS.lock().unwrap().as_ref().is_some_and(|m| m.values().any(|st| st.pc == p))
}

/// The PC pipeline state behind a console-shaped one (others unchanged).
pub fn pc_pso(pso: *mut c_void) -> *mut c_void {
    if pso.is_null() || unsafe { *(pso as *const usize) } != pso_vtable() {
        return pso;
    }
    unsafe { (*(pso as *const ConsolePso)).pc as *mut c_void }
}

unsafe fn free_uma(blocks: &[usize]) {
    if let Some(u) = crate::gpu::uma::get() {
        for &b in blocks {
            if u.is_sparse(b) {
                super::sparse::free(b);
            } else {
                u.free(b);
            }
        }
    }
}

unsafe fn uma_copy(st: &mut ListState, bytes: &[u8]) -> Option<usize> {
    let u = crate::gpu::uma::get()?;
    // 32-bit console addresses: window 0; a piece of the list's arena
    let p = st.arena.take(u, bytes.len().max(16), 256, &mut st.uma)?;
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
    Some(p as usize)
}

/// The recorded words so far (diagnostics: what console code wrote).
pub fn recorded_words(obj: *mut c_void) -> Vec<u32> {
    let o = obj as usize;
    with_list(o, |st| {
        let mut out = Vec::new();
        let n = st.chunks.len();
        for (k, (c, used)) in st.chunks.iter().enumerate() {
            let used = if k + 1 == n { unsafe { *field(o, F_WRITE) - c.as_ptr() as usize } } else { *used };
            out.extend(c[..used].chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())));
        }
        out
    })
    .unwrap_or_default()
}

/// Counters for `COPY_TEXTURE_MARKER` and `TRANSITIONS_MARKER` deferred-resource resolutions
/// during `console_list::close()` playback (`rev#4180` (f)).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConsoleListCopyStats {
    pub total: u64,
    pub deferred_any: u64,
    pub deferred_dst: u64,
    pub deferred_src: u64,
    pub deferred_skipped: u64,
    pub deferred_barriers: u64,
    pub deferred_barriers_skipped: u64,
}

static COPY_TOTAL: AtomicU64 = AtomicU64::new(0);
static COPY_DEFERRED_ANY: AtomicU64 = AtomicU64::new(0);
static COPY_DEFERRED_DST: AtomicU64 = AtomicU64::new(0);
static COPY_DEFERRED_SRC: AtomicU64 = AtomicU64::new(0);
static COPY_DEFERRED_SKIPPED: AtomicU64 = AtomicU64::new(0);
static BARRIER_DEFERRED_RESOLVED: AtomicU64 = AtomicU64::new(0);
static BARRIER_DEFERRED_SKIPPED: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn copy_stats() -> ConsoleListCopyStats {
    ConsoleListCopyStats {
        total: COPY_TOTAL.load(Ordering::Relaxed),
        deferred_any: COPY_DEFERRED_ANY.load(Ordering::Relaxed),
        deferred_dst: COPY_DEFERRED_DST.load(Ordering::Relaxed),
        deferred_src: COPY_DEFERRED_SRC.load(Ordering::Relaxed),
        deferred_skipped: COPY_DEFERRED_SKIPPED.load(Ordering::Relaxed),
        deferred_barriers: BARRIER_DEFERRED_RESOLVED.load(Ordering::Relaxed),
        deferred_barriers_skipped: BARRIER_DEFERRED_SKIPPED.load(Ordering::Relaxed),
    }
}

pub(in crate::hle::d3d12x) fn log_shutdown_summary() {
    let s = copy_stats();
    if s.total > 0 || s.deferred_barriers > 0 || s.deferred_barriers_skipped > 0 {
        crate::xlog_info!(
            "D3D12.X: console_list summary: copies={} (deferred_any={} dst={} src={} skipped={}), deferred_barriers={} (skipped={})",
            s.total,
            s.deferred_any,
            s.deferred_dst,
            s.deferred_src,
            s.deferred_skipped,
            s.deferred_barriers,
            s.deferred_barriers_skipped
        );
    }
}

/// What `close` produced (for tests and logs).
#[derive(Debug, Default, Clone)]
pub struct Translation {
    pub dispatches: u32,
    pub skipped_dispatches: u32,
    pub barriers: u32,
    pub clears: u32,
    pub copies: u32,
    /// records whose resources / descriptors were not UCL's (skipped)
    pub skipped: u32,
    pub unknown: Option<(u32, usize)>,
}

/// Build the descriptor heap list to bind before a translated dispatch when a console list is
/// missing a required shader-visible view heap (`heap_windows`) or sampler heap
/// (`SAMPLER_HEAP_DIRECTLY_INDEXED`). Returns `Some((heaps, has_sampler_heap))` when
/// `SetDescriptorHeaps` must be updated.
fn default_dispatch_heaps<H: Clone>(view: Option<H>, sampler: Option<H>, current: &[H], has_sampler: bool) -> Option<(Vec<H>, bool)> {
    if current.is_empty() {
        let has_s = sampler.is_some();
        let mut out = Vec::with_capacity(2);
        if let Some(v) = view { out.push(v); }
        if let Some(s) = sampler { out.push(s); }
        return (!out.is_empty()).then_some((out, has_s));
    }
    if current.len() == 1 {
        if !has_sampler {
            if let Some(s) = sampler { return Some((vec![current[0].clone(), s], true)); }
        } else if let Some(v) = view {
            return Some((vec![v, current[0].clone()], true));
        }
    }
    None
}

unsafe fn heap_on_device(heap: Option<ID3D12DescriptorHeap>, dev_raw: usize) -> Option<ID3D12DescriptorHeap> {
    heap.filter(|h| {
        let mut d: Option<ID3D12Device> = None;
        h.GetDevice(&mut d).is_ok() && d.is_some_and(|d| d.as_raw() as usize == dev_raw)
    })
}

unsafe fn ensure_dispatch_heaps_with(list: &ID3D12GraphicsCommandList, bound: &mut Vec<ID3D12DescriptorHeap>, has_sampler: &mut bool, view: Option<ID3D12DescriptorHeap>, sampler: Option<ID3D12DescriptorHeap>) -> bool {
    let Some((next, next_has_sampler)) = default_dispatch_heaps(view, sampler, bound, *has_sampler) else { return false };
    let args: Vec<Option<ID3D12DescriptorHeap>> = next.iter().cloned().map(Some).collect();
    list.SetDescriptorHeaps(&args);
    *bound = next;
    *has_sampler = next_has_sampler;
    true
}

unsafe fn ensure_dispatch_heaps(
    list: &ID3D12GraphicsCommandList, bound: &mut Vec<ID3D12DescriptorHeap>, has_sampler: &mut bool, shared_view_bound: bool,
) -> bool {
    if bound.len() >= 2 { return shared_view_bound; }
    let mut dev: Option<ID3D12Device> = None;
    let _ = list.GetDevice(&mut dev);
    let sampler = super::console_heap::global_sampler_heap().or_else(|| {
        if let Some(d) = &dev { super::console_heap::shared_sampler_heap(d); }
        super::console_heap::global_sampler_heap()
    });
    let view = crate::gpu::recomp::pso::heap_windows().then(super::console_heap::global_heap).flatten();
    let (view, sampler) = match dev.as_ref().map(|d| d.as_raw() as usize) {
        Some(dev_raw) => (heap_on_device(view, dev_raw), heap_on_device(sampler, dev_raw)),
        None => (view, sampler),
    };
    let view_raw = view.as_ref().map(|h| h.as_raw() as usize);
    ensure_dispatch_heaps_with(list, bound, has_sampler, view, sampler);
    shared_view_bound || view_raw.is_some_and(|view| bound.iter().any(|heap| heap.as_raw() as usize == view))
}

/// Turn the recorded console commands into commands on the PC list and close it.
pub unsafe fn close(obj: *mut c_void) -> Result<Translation, String> {
    let obj = obj as usize;
    let mut guard = LISTS.lock().unwrap();
    let st = guard.as_mut().and_then(|m| m.get_mut(&obj)).ok_or("not an UCL console list")?;
    if let Some(last) = st.chunks.last_mut() {
        last.1 = *field(obj, F_WRITE) - last.0.as_ptr() as usize;
    }
    let list = ID3D12GraphicsCommandList::from_raw_borrowed(&(st.pc as *mut c_void)).ok_or("no PC list")?.clone();
    // created with the first translated pipeline (without one every dispatch is skipped)
    let rs = super::real::abi_rs_cached().and_then(|p| ID3D12RootSignature::from_raw_borrowed(&p).cloned());
    let uma_va = super::real::uma_gpu_va();
    let u = crate::gpu::uma::get();
    // the whole recording is replayed into the PC list here: its transitions and writes of
    // textures kept in step are these
    super::list_x::clear_texture_transitions(st.pc);
    super::list_x::clear_texture_writes(st.pc);
    super::dred::reset(st.pc as *mut c_void);
    super::submit_markers::begin_list(st.pc as *mut c_void, list.GetType(), super::submit_markers::Origin::Title);
    let windows = super::real::uma_window_vas();
    let checked_windows = if super::va_checks::on() { u.map_or(0, |u| u.shader_windows().min(4)) } else { 0 };
    let list_pc = st.pc;
    let va = |p: usize, pso_raw: usize| match super::real::uma_va_of(p) {
        Some(v) => v,
        None => {
            super::va_checks::note(super::va_checks::Site::ConsoleList, super::va_checks::Reason::IoFallback, || super::va_checks::Detail {
                console: p as u64,
                pc: uma_va,
                bytes: 256,
                cover: super::va_checks::Cover::None,
                list: list_pc,
                label: super::va_checks::pso_label(pso_raw),
                cause: None,
            });
            uma_va
        }
    };
    let mut out = Translation::default();
    let mut layout: Option<Arc<Layout>> = None;
    let mut layout_kinds: Option<Arc<Vec<RootViewKind>>> = None;
    let mut table: Vec<u8> = Vec::new();
    let mut pso: Option<*const ConsolePso> = None;
    // tracked PC descriptor heaps bound on `list` (for `heap_windows` + `SAMPLER_HEAP_DIRECTLY_INDEXED`)
    let mut bound_heaps: Vec<ID3D12DescriptorHeap> = Vec::new();
    let mut has_sampler_heap = false;
    let track_shared_view = super::vram::srv_tracking_enabled();
    let mut shared_view_bound = false;
    let mut recording_uses_shared_view = false;
    let chunks: Vec<Vec<u32>> = st.chunks.iter().map(|(c, used)| c[..*used].chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()).collect();
    'chunks: for words in &chunks {
        let mut at = 0usize;
        while at < words.len() {
            let w0 = words[at];
            let get = |k: usize| words.get(at + k).copied().unwrap_or(0);
            if w0 == PIPE_MARKER {
                pso = Some((get(2) as usize | (get(3) as usize) << 32) as *const ConsolePso);
                at += 7;
            } else if w0 == RS_MARKER {
                let r = get(2) as usize | (get(3) as usize) << 32;
                let new = layout_of(r);
                let new_kinds = descriptor_kinds_of(r);
                if !same_layout(&layout, &new) {
                    table = vec![0u8; new.as_ref().map_or(0, |l| l.size as usize)];
                }
                layout = new;
                layout_kinds = new_kinds;
                at += 4;
            } else if w0 == HEAPS_MARKER {
                let n = get(1) as usize;
                let named: Vec<usize> = (0..n).map(|k| get(2 + 2 * k) as usize | (get(3 + 2 * k) as usize) << 32).collect();
                if super::present::trace_frame() {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        crate::xlog_info!("frame trace: SetDescriptorHeaps {:x?}", named);
                    }
                }
                if n == 0 {
                    list.SetDescriptorHeaps(&[]);
                    bound_heaps.clear();
                    has_sampler_heap = false;
                    shared_view_bound = false;
                } else {
                    let (heaps, uses_shared_view) = super::list_x::pc_heaps_with_shared(n as u32, named.as_ptr());
                    list.SetDescriptorHeaps(&heaps);
                    bound_heaps = heaps.into_iter().flatten().collect();
                    has_sampler_heap = bound_heaps.iter().any(|h| h.GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
                    shared_view_bound = uses_shared_view;
                }
                at += 2 + 2 * n;
            } else if w0 == TRANSITIONS_MARKER {
                let n = get(1) as usize;
                let words = &words[(at + 2).min(words.len())..(at + 2 + 8 * n).min(words.len())];
                // (a depth buffer whose depth plane can have a twin rests in `depth_uav::PARK`
                // where the title has it in UNORDERED_ACCESS, here as on every list; a compute
                // list copies nothing)
                let parked = (words.len() == 8 * n && super::depth_uav::any_kept()).then(|| {
                    let mut v: Vec<[u32; 8]> = words.chunks_exact(8).map(|c| c.try_into().unwrap()).collect();
                    let _ = super::depth_uav::plan_barriers(&mut v, false, &mut Vec::new());
                    v
                });
                let (sent, m) = parked.as_ref().map_or((words, n), |v| (v.as_flattened(), v.len()));
                if words.len() == 8 * n && m > 0 {
                    // 4-byte aligned in the stream: copy out; the resource pointers are
                    // borrowed (ManuallyDrop fields, nothing released)
                    let mut b: Vec<u64> = vec![0; 4 * m];
                    std::ptr::copy_nonoverlapping(sent.as_ptr() as *const u8, b.as_mut_ptr() as *mut u8, 32 * m);
                    if super::title_textures::any() || super::lut3d::on() {
                        // each barrier: type | flags, resource, subresource | before, after
                        let t: Vec<(usize, u32, D3D12_RESOURCE_STATES)> =
                            b.chunks_exact(4).filter(|c| c[0] as u32 == 0).map(|c| (c[1] as usize, c[2] as u32, D3D12_RESOURCE_STATES(c[3] as u32 as i32))).collect();
                        super::list_x::note_texture_transitions(st.pc, &t);
                    }
                    for c in b.chunks_exact(4).filter(|c| c[0] as u32 == 0) {
                        let r = c[1] as usize;
                        let cr = super::barrier_groups::cached_castable_barrier_info(r).canonical_or(r);
                        super::list_x::record_target_use_with_kind(st.pc, cr, super::late_release::list_use::BARRIER);
                        super::placements::note_use(cr);
                    }
                    if super::vram::any_deferred() {
                        // Resolve deferred placeholder handles at playback (not recording); keep
                        // backing COM refs alive until `ResourceBarrier` returns without touching
                        // the borrowed `ManuallyDrop` fields inside the raw barrier words.
                        let mut kept_barriers: Vec<ID3D12Resource> = Vec::new();
                        let mut emitted: Vec<[u64; 4]> = Vec::with_capacity(m);
                        for raw in b.chunks_exact(4) {
                            let mut c = [raw[0], raw[1], raw[2], raw[3]];
                            let ty = c[0] as u32;
                            match ty {
                                0 => {
                                    let flags = (c[0] >> 32) as u32;
                                    let r = c[1] as usize;
                                    let sub = c[2] as u32;
                                    let before = (c[2] >> 32) as u32;
                                    let after = c[3] as u32;
                                    // 5C: leave castable aliases untouched here rather than rewriting
                                    // to primary without `resource_barrier_x`'s reconcile step.
                                    // Known gap (console_list is off by default): aliases are copied
                                    // through the primary while their barriers stay on the placeholder.
                                    if r != 0
                                        && super::vram::is_deferred(r)
                                        && super::vram::castable_alias_primary_format(r).is_none()
                                    {
                                        let map_all = (before | after) & super::vram::DEFERRED_WRITE_STATES != 0;
                                        let why = super::vram::barrier_why(flags, sub, before, after);
                                        if let Some(real) = super::vram::materialize_deferred(r, map_all, why) {
                                            super::list_x::note_list_named_use(st.pc, real.as_raw() as usize, super::late_release::list_use::BARRIER);
                                            c[1] = real.as_raw() as u64;
                                            kept_barriers.push(real);
                                            BARRIER_DEFERRED_RESOLVED.fetch_add(1, Ordering::Relaxed);
                                            emitted.push(c);
                                        } else {
                                            BARRIER_DEFERRED_SKIPPED.fetch_add(1, Ordering::Relaxed);
                                            out.skipped += 1;
                                        }
                                    } else {
                                        emitted.push(c);
                                    }
                                }
                                1 => {
                                    let mut ok = true;
                                    for slot in &mut c[1..3] {
                                        let r = *slot as usize;
                                        if r != 0
                                            && super::vram::is_deferred(r)
                                            && super::vram::castable_alias_primary_format(r).is_none()
                                        {
                                            if let Some(real) = super::vram::materialize_deferred(r, false, super::vram::MaterializeWhy::Barrier) {
                                                super::list_x::note_list_named_use(st.pc, real.as_raw() as usize, super::late_release::list_use::BARRIER);
                                                *slot = real.as_raw() as u64;
                                                kept_barriers.push(real);
                                                BARRIER_DEFERRED_RESOLVED.fetch_add(1, Ordering::Relaxed);
                                            } else {
                                                BARRIER_DEFERRED_SKIPPED.fetch_add(1, Ordering::Relaxed);
                                                out.skipped += 1;
                                                ok = false;
                                                break;
                                            }
                                        }
                                    }
                                    if ok {
                                        emitted.push(c);
                                    }
                                }
                                2 => {
                                    let r = c[1] as usize;
                                    if r != 0
                                        && super::vram::is_deferred(r)
                                        && super::vram::castable_alias_primary_format(r).is_none()
                                    {
                                        if let Some(real) = super::vram::materialize_deferred(r, true, super::vram::MaterializeWhy::Barrier) {
                                            super::list_x::note_list_named_use(st.pc, real.as_raw() as usize, super::late_release::list_use::BARRIER);
                                            c[1] = real.as_raw() as u64;
                                            kept_barriers.push(real);
                                            BARRIER_DEFERRED_RESOLVED.fetch_add(1, Ordering::Relaxed);
                                        } else {
                                            // Downgrade failed UAV barrier to a global UAV barrier.
                                            c[1] = 0;
                                            BARRIER_DEFERRED_SKIPPED.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                    emitted.push(c);
                                }
                                _ => emitted.push(c),
                            }
                        }
                        if !emitted.is_empty() {
                            if super::vram::check_deferred_placeholder_enabled() {
                                let ltype = list.GetType().0;
                                for c in &emitted {
                                    match c[0] as u32 {
                                        0 => super::vram::check_pc_resource_not_placeholder("console_list::transitions_deferred", ltype, "transition", c[1] as usize),
                                        1 => {
                                            super::vram::check_pc_resource_not_placeholder("console_list::transitions_deferred", ltype, "alias_before", c[1] as usize);
                                            super::vram::check_pc_resource_not_placeholder("console_list::transitions_deferred", ltype, "alias_after", c[2] as usize);
                                        }
                                        2 => super::vram::check_pc_resource_not_placeholder("console_list::transitions_deferred", ltype, "uav", c[1] as usize),
                                        _ => {}
                                    }
                                }
                            }
                            list.ResourceBarrier(std::slice::from_raw_parts(
                                emitted.as_ptr() as *const D3D12_RESOURCE_BARRIER,
                                emitted.len(),
                            ));
                            super::submit_markers::note_op(list_pc as *mut c_void, super::submit_markers::OpKind::Barrier);
                        }
                        drop(kept_barriers);
                    } else {
                        if super::vram::check_deferred_placeholder_enabled() {
                            let ltype = list.GetType().0;
                            for c in b.chunks_exact(4).take(m) {
                                match c[0] as u32 {
                                    0 => super::vram::check_pc_resource_not_placeholder("console_list::transitions", ltype, "transition", c[1] as usize),
                                    1 => {
                                        super::vram::check_pc_resource_not_placeholder("console_list::transitions", ltype, "alias_before", c[1] as usize);
                                        super::vram::check_pc_resource_not_placeholder("console_list::transitions", ltype, "alias_after", c[2] as usize);
                                    }
                                    2 => super::vram::check_pc_resource_not_placeholder("console_list::transitions", ltype, "uav", c[1] as usize),
                                    _ => {}
                                }
                            }
                        }
                        list.ResourceBarrier(std::slice::from_raw_parts(b.as_ptr() as *const D3D12_RESOURCE_BARRIER, m));
                        super::submit_markers::note_op(list_pc as *mut c_void, super::submit_markers::OpKind::Barrier);
                    }
                }
                out.barriers += n as u32;
                at += 2 + 8 * n;
            } else if w0 == COPY_BUFFER_MARKER {
                let q = |k: usize| get(1 + 2 * k) as u64 | (get(2 + 2 * k) as u64) << 32;
                let (dst, src) = (q(0) as *mut c_void, q(2) as *mut c_void);
                if let (Some(d), Some(s)) = (ID3D12Resource::from_raw_borrowed(&dst), ID3D12Resource::from_raw_borrowed(&src)) {
                    super::list_x::note_list_named_many_use(st.pc, &[dst as usize, src as usize], super::late_release::list_use::COPY);
                    let dst_off = q(1) + super::real::buffer_delta(dst as usize);
                    let src_off = q(3) + super::real::buffer_delta(src as usize);
                    list.CopyBufferRegion(d, dst_off, s, src_off, q(4));
                    super::submit_markers::note_op(list_pc as *mut c_void, super::submit_markers::OpKind::Copy);
                    out.copies += 1;
                } else {
                    out.skipped += 1;
                }
                at += 11;
            } else if w0 == CLEAR_UAV_MARKER {
                let q = |k: usize| get(2 + 2 * k) as u64 | (get(3 + 2 * k) as u64) << 32;
                let values = [get(8), get(9), get(10), get(11)];
                let res = q(2) as *mut c_void;
                let (gpu, cpu) = (super::console_heap::slot(q(0)), super::console_heap::slot(q(1)));
                match (gpu, cpu, ID3D12Resource::from_raw_borrowed(&res)) {
                    (Some(g), Some(c), Some(_)) if g.pc_gpu_uav != 0 => {
                        // a view of a depth buffer's twin is cleared through the twin (as a direct
                        // list's clear: `list_x::clear_uav`); bit-zero clears on unbacked lazy
                        // twins are elided cleanly.
                        let orig_res = super::barrier_groups::cached_castable_barrier_info(res as usize).canonical_or(res as usize);
                        super::target_uses::note_on(st.pc as *mut c_void, orig_res, super::target_uses::By::ConsoleList);
                        match super::list_x::uav_clear_target(st.pc, orig_res, Some(g), Some(values), get(1) != 0) {
                            super::list_x::UavClearTarget::Resource(target) => {
                                if target != orig_res {
                                    super::target_uses::note_on(st.pc as *mut c_void, target, super::target_uses::By::ConsoleList);
                                }
                                let t = target as *mut c_void;
                                if let Some(r) = ID3D12Resource::from_raw_borrowed(&t) {
                                    let (gh, ch) = (D3D12_GPU_DESCRIPTOR_HANDLE { ptr: g.pc_gpu_uav }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: c.pc_uav as usize });
                                    if get(1) != 0 {
                                        let f = values.map(f32::from_bits);
                                        list.ClearUnorderedAccessViewFloat(gh, ch, r, &f, &[]);
                                    } else {
                                        list.ClearUnorderedAccessViewUint(gh, ch, r, &values, &[]);
                                    }
                                    super::submit_markers::note_op(list_pc as *mut c_void, super::submit_markers::OpKind::Clear);
                                    out.clears += 1;
                                } else {
                                    out.skipped += 1;
                                }
                            }
                            super::list_x::UavClearTarget::SkipZeroUnbacked => {
                                out.clears += 1;
                            }
                            super::list_x::UavClearTarget::NotDone => {
                                out.skipped += 1;
                            }
                        }
                    }
                    _ => out.skipped += 1,
                }
                at += 12;
            } else if w0 == COPY_TEXTURE_MARKER {
                const _: () = assert!(std::mem::size_of::<D3D12_TEXTURE_COPY_LOCATION>() == 48);
                // aligned copies of the two 48-byte locations and the box (borrowed pointers)
                let loc = |from: usize| -> [u64; 6] {
                    let mut b = [0u64; 6];
                    let src = &words[(at + from).min(words.len())..(at + from + 12).min(words.len())];
                    std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, b.as_mut_ptr() as *mut u8, 4 * src.len());
                    b
                };
                let (dst_words, src_words) = (loc(1), loc(16));
                let (dx, dy, dz) = (get(13), get(14), get(15));
                let has_box = get(28) != 0;
                let bx: [u32; 6] = [get(29), get(30), get(31), get(32), get(33), get(34)];
                let (pd, ps) = (dst_words[0] as *mut c_void, src_words[0] as *mut c_void);
                if ID3D12Resource::from_raw_borrowed(&pd).is_some() && ID3D12Resource::from_raw_borrowed(&ps).is_some() {
                    let (orig_dst, orig_src) = (pd as usize, ps as usize);
                    let mut d: D3D12_TEXTURE_COPY_LOCATION = std::mem::transmute(dst_words);
                    let mut s: D3D12_TEXTURE_COPY_LOCATION = std::mem::transmute(src_words);
                    if d.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                        d.Anonymous.PlacedFootprint.Offset += super::real::buffer_delta(orig_dst);
                    }
                    if s.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                        s.Anonymous.PlacedFootprint.Offset += super::real::buffer_delta(orig_src);
                    }
                    COPY_TOTAL.fetch_add(1, Ordering::Relaxed);
                    super::target_uses::note_on(st.pc as *mut c_void, orig_dst, super::target_uses::By::ConsoleList);
                    super::target_uses::note_on(st.pc as *mut c_void, orig_src, super::target_uses::By::ConsoleList);
                    let dst_canon = super::barrier_groups::cached_castable_barrier_info(orig_dst).canonical_or(orig_dst);
                    let src_canon = super::barrier_groups::cached_castable_barrier_info(orig_src).canonical_or(orig_src);
                    super::list_x::record_target_use_with_kind(st.pc, dst_canon, super::late_release::list_use::COPY);
                    super::list_x::record_target_use_with_kind(st.pc, src_canon, super::late_release::list_use::COPY);
                    super::placements::note_use(dst_canon);
                    super::placements::note_use(src_canon);

                    // Resolve deferred placeholder textures at playback (never at recording) so
                    // placeholder size/format mismatches cannot poison command-list Close().
                    let mut real_dst: Option<ID3D12Resource> = None;
                    let mut real_src: Option<ID3D12Resource> = None;
                    let (mut dst_deferred, mut src_deferred) = (false, false);
                    let (mut dst_failed, mut src_failed) = (false, false);
                    let box_opt = has_box.then_some(D3D12_BOX {
                        left: bx[0],
                        top: bx[1],
                        front: bx[2],
                        right: bx[3],
                        bottom: bx[4],
                        back: bx[5],
                    });
                    if s.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
                        super::vram::note_copy_source_read(orig_src, Some(s.Anonymous.SubresourceIndex));
                    }
                    if super::vram::any_deferred()
                        && s.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
                        && super::vram::is_deferred(orig_src)
                    {
                        src_deferred = true;
                        let castable_fmt = super::vram::castable_alias_primary_format(orig_src);
                        match super::vram::materialize_deferred(orig_src, false, super::vram::MaterializeWhy::Copy) {
                            Some(real) => {
                                super::list_x::note_list_named_use(st.pc, real.as_raw() as usize, super::late_release::list_use::COPY);
                                std::ptr::write(&mut s.pResource as *mut _ as *mut usize, real.as_raw() as usize);
                                real_src = Some(real);
                                if let Some(pfmt) = castable_fmt {
                                    if d.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                                        d.Anonymous.PlacedFootprint.Footprint.Format = pfmt;
                                    }
                                }
                            }
                            None => src_failed = true,
                        }
                    }
                    let dst_desc_opt = if d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
                        super::vram::deferred_desc(orig_dst).or_else(|| {
                            let p = orig_dst as *mut c_void;
                            ID3D12Resource::from_raw_borrowed(&p).map(|r| r.GetDesc())
                        })
                    } else {
                        None
                    };
                    let partial_on_sub = dst_desc_opt.as_ref().map_or(true, |dd| {
                        super::list_x::copy_texture_region_is_partial(
                            dd,
                            d.Anonymous.SubresourceIndex,
                            dx,
                            dy,
                            dz,
                            &s,
                            orig_src,
                            box_opt.as_ref(),
                        )
                    });
                    let dst_multi_sub = dst_desc_opt
                        .as_ref()
                        .is_some_and(|dd| super::vram::desc_subresource_count(dd) > 1);
                    if !src_failed
                        && super::vram::any_deferred()
                        && d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
                        && super::vram::is_deferred(orig_dst)
                    {
                        dst_deferred = true;
                        let castable_fmt = super::vram::castable_alias_primary_format(orig_dst);
                        match super::vram::materialize_deferred_gpu_write(orig_dst, partial_on_sub || dst_multi_sub) {
                            Some(real) => {
                                super::list_x::note_list_named_use(st.pc, real.as_raw() as usize, super::late_release::list_use::COPY);
                                std::ptr::write(&mut d.pResource as *mut _ as *mut usize, real.as_raw() as usize);
                                real_dst = Some(real);
                                if let Some(pfmt) = castable_fmt {
                                    if s.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                                        s.Anonymous.PlacedFootprint.Footprint.Format = pfmt;
                                    }
                                }
                            }
                            None => dst_failed = true,
                        }
                    }
                    if dst_deferred {
                        COPY_DEFERRED_DST.fetch_add(1, Ordering::Relaxed);
                    }
                    if src_deferred {
                        COPY_DEFERRED_SRC.fetch_add(1, Ordering::Relaxed);
                    }
                    if dst_deferred || src_deferred {
                        COPY_DEFERRED_ANY.fetch_add(1, Ordering::Relaxed);
                    }
                    if dst_failed || src_failed {
                        COPY_DEFERRED_SKIPPED.fetch_add(1, Ordering::Relaxed);
                        out.skipped += 1;
                        static SKIP_LOG: AtomicU32 = AtomicU32::new(0);
                        if SKIP_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                            crate::xlog_warn!(
                                "console list: skipped CopyTextureRegion with unresolved deferred resource (dst={orig_dst:#x} failed={dst_failed}, src={orig_src:#x} failed={src_failed})"
                            );
                        }
                    } else {
                        if dst_deferred || src_deferred {
                            static DEFER_LOG: AtomicU32 = AtomicU32::new(0);
                            if DEFER_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                                let fmt_loc = |l: &D3D12_TEXTURE_COPY_LOCATION, orig: usize| -> String {
                                    let p: *mut c_void = std::mem::transmute_copy(&l.pResource);
                                    let va = super::title_textures::address(orig);
                                    if l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
                                        let fp = l.Anonymous.PlacedFootprint;
                                        format!(
                                            "fp(orig={orig:#x} real={p:p} va={va:?} off={:#x} {}x{}x{} fmt={} pitch={})",
                                            fp.Offset, fp.Footprint.Width, fp.Footprint.Height, fp.Footprint.Depth, fp.Footprint.Format.0, fp.Footprint.RowPitch
                                        )
                                    } else {
                                        let desc = ID3D12Resource::from_raw_borrowed(&p).map(|r| r.GetDesc());
                                        let shape = desc.map_or_else(
                                            || "?".into(),
                                            |desc| format!("{}x{}x{} mips={} fmt={}", desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0),
                                        );
                                        format!("sub{}(orig={orig:#x} real={p:p} va={va:?} {shape})", l.Anonymous.SubresourceIndex)
                                    }
                                };
                                crate::xlog_info!(
                                    "console list: deferred CopyTextureRegion (dst_def={dst_deferred} src_def={src_deferred}): dst={} <- src={} at=({dx},{dy},{dz}) box={:?}",
                                    fmt_loc(&d, orig_dst),
                                    fmt_loc(&s, orig_src),
                                    has_box.then_some(bx)
                                );
                            }
                        }
                        let dst_ptr: usize = std::mem::transmute_copy(&d.pResource);
                        let src_ptr: usize = std::mem::transmute_copy(&s.pResource);
                        let src_origin = if has_box { (bx[0], bx[1], bx[2]) } else { (0, 0, 0) };
                        let identity_self_copy = d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
                            && s.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX
                            && dst_ptr != 0
                            && dst_ptr == src_ptr
                            && d.Anonymous.SubresourceIndex == s.Anonymous.SubresourceIndex
                            && (dx, dy, dz) == src_origin;
                        if !identity_self_copy {
                            if d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
                                let overwrites_whole =
                                    d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX && !partial_on_sub;
                                super::list_x::note_texture_write_with_whole(
                                    st.pc,
                                    orig_dst,
                                    d.Anonymous.SubresourceIndex,
                                    overwrites_whole,
                                );
                            }
                            if super::vram::check_deferred_placeholder_enabled() {
                                let ltype = list.GetType().0;
                                super::vram::check_pc_resource_not_placeholder("console_list::copy_texture_region", ltype, "dst", dst_ptr);
                                super::vram::check_pc_resource_not_placeholder("console_list::copy_texture_region", ltype, "src", src_ptr);
                            }
                            let bx_ptr = if has_box { bx.as_ptr() as *const D3D12_BOX } else { std::ptr::null() };
                            if !super::list_x::copy_texture_region_realigned(list_pc as *mut c_void, &d, dx, dy, dz, &s, bx_ptr) {
                                list.CopyTextureRegion(
                                    &d,
                                    dx,
                                    dy,
                                    dz,
                                    &s,
                                    if has_box { Some(bx_ptr) } else { None },
                                );
                            }
                            super::submit_markers::note_op(list_pc as *mut c_void, super::submit_markers::OpKind::Copy);
                            out.copies += 1;
                        }
                    }
                    drop((real_dst, real_src));
                } else {
                    out.skipped += 1;
                }
                at += 35;
            } else if w0 == BARRIER_MARKER {
                super::barrier_stats::note_uav_null(super::barrier_stats::UavNullOrigin::ConsoleList);
                super::barrier_stats::note_pc_barrier_batch(0, 0);
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
                }]);
                super::submit_markers::note_op(list_pc as *mut c_void, super::submit_markers::OpKind::Barrier);
                out.barriers += 1;
                at += 1;
            } else if w0 == DISPATCH || w0 & !4 == 0x4002_E800 {
                let (x, y, z) = (get(1), get(2), get(3));
                at += 4;
                match pso {
                    Some(p) if (*p).translated => {
                        let u = u.ok_or("no UMA")?;
                        if uma_va == 0 {
                            return Err("the UMA buffer is not open on the GPU".into());
                        }
                        // a pipeline still being built in the background is waited for; if
                        // the background translation failed, skip instead of binding UCL's
                        // ABI root signature onto the stand-in
                        let real = super::list_x::resolve_and_record_pipeline_wait(st.pc, (*p).pc);
                        if !super::real::is_translated_compute(real) {
                            out.skipped_dispatches += 1;
                            continue;
                        }
                        let user_sgprs = super::real::pso_user_sgprs_exact(real);
                        // (the list is submitted after this: its root views in a GPU view get their tiles there)
                        super::bind::check_root_views(layout.as_deref(), &table, super::va_checks::Site::TranslatedRootConsoleList, st.pc, real);
                        super::bind::want_root_views_with_kinds(
                            layout.as_deref(),
                            layout_kinds.as_deref().map(Vec::as_slice),
                            &table,
                            super::gpu_view_demand::Path::RootView,
                        );
                        let inline = layout.as_ref().map_or(0, |l| inline_for(l, user_sgprs) as usize).min(table.len());
                        let table_at = uma_copy(st, &table[inline..]).ok_or("UMA: argument table")?;
                        let mut io = match layout.as_ref() {
                            Some(l) => user_data_for(l, user_sgprs, &table, table_at as u64),
                            None => vec![table_at as u32, (table_at >> 32) as u32],
                        };
                        io.resize(crate::gpu::recomp::KERNEL_SGPRS, 0);
                        io[crate::gpu::recomp::IO_UMA_BASE_HI] = (u.base() >> 32) as u32;
                        // (the console's counts: the groups that run, also when folded below)
                        if super::bind::dispatch_loop_budget_wanted() {
                            io[crate::gpu::recomp::IO_LOOP_BUDGET] = crate::gpu::recomp::dispatch_loop_budget([x, y, z]);
                        }
                        // more groups in X than D3D12 takes: folded (`recomp::IO_GROUP_LIMIT`)
                        let (limit, folded) = super::bind::fold(x, y, z);
                        io[crate::gpu::recomp::IO_GROUP_LIMIT] = limit;
                        let io_at = uma_copy(st, bytemuck_u32(&io)).ok_or("UMA: io")?;
                        let res_at = uma_copy(st, &[0u8; 256]).ok_or("UMA: res")?;
                        // the pipeline's own root signature when it has static samplers
                        let own = super::real::pso_root_signature_exact(real).or(((*p).rs != 0).then_some((*p).rs)).map(|r| r as *mut c_void);
                        match own.as_ref().and_then(|r| ID3D12RootSignature::from_raw_borrowed(r)) {
                            Some(r) => list.SetComputeRootSignature(r),
                            None => list.SetComputeRootSignature(rs.as_ref().ok_or("no UCL ABI root signature")?),
                        }
                        shared_view_bound = ensure_dispatch_heaps(&list, &mut bound_heaps, &mut has_sampler_heap, shared_view_bound);
                        let io_va = va(io_at, real);
                        list.SetComputeRootUnorderedAccessView(0, io_va);
                        list.SetComputeRootUnorderedAccessView(1, va(res_at, real));
                        // (every window slot gets a buffer: direct DXIL compute reads all four, as in `bind`)
                        for k in 0..4 {
                            let win_va = windows.get(k).copied().filter(|&v| v != 0);
                            if win_va.is_none() && k < checked_windows {
                                super::va_checks::note(super::va_checks::Site::ConsoleList, super::va_checks::Reason::WindowMissing, || super::va_checks::Detail {
                                    console: u.window(k).0 as u64,
                                    pc: uma_va,
                                    bytes: 0,
                                    cover: super::va_checks::Cover::Window { k, buf: u.buffer_size(k) as u64, room: 0 },
                                    list: st.pc,
                                    label: super::va_checks::pso_label(real),
                                    cause: None,
                                });
                            }
                            list.SetComputeRootUnorderedAccessView(2 + k as u32, win_va.unwrap_or(uma_va));
                        }
                        super::real::dispatch_chain::set_unused_roots(&list, real, io_va);
                        super::real::bind_pipeline_exact(list.as_raw(), (*p).pc, real);
                        super::bind::set_pc_bound_pso_if_present(list.as_raw(), real);
                        // (the span names the console's groups, the chain dispatches the folded ones)
                        super::submit_markers::note_op(list.as_raw(), super::submit_markers::OpKind::Dispatch);
                        let t = super::gpu_profile::begin(list.as_raw(), real, super::gpu_profile::Kind::Dispatch, [x, y, z]);
                        let ran = super::real::dispatch_chain::dispatch(&list, (*p).pc, real, st.allocator, folded);
                        super::gpu_profile::end(list.as_raw(), t);
                        ran?;
                        recording_uses_shared_view |= track_shared_view && shared_view_bound;
                        out.dispatches += 1;
                    }
                    _ => out.skipped_dispatches += 1,
                }
            } else if w0 & 0xC000_0000 == PARAM_BASE {
                let i = ((w0 >> 10) & 0x3F) as usize;
                let off = ((w0 & 0x3FF) >> 2) as usize;
                let n = ((w0 >> 16) & 0x3FFF) as usize + 1;
                match layout.as_ref().and_then(|l| l.params.get(i).copied()) {
                    Some(Param::Constants { at: o, count }) => {
                        let limit = count as usize;
                        for k in 0..n {
                            if off + k >= limit {
                                break;
                            }
                            let d = (o as usize) + 4 * (off + k);
                            if let Some(t) = table.get_mut(d..d + 4) {
                                t.copy_from_slice(&get(1 + k).to_le_bytes());
                            }
                        }
                        at += 1 + n;
                    }
                    Some(Param::Table { at: o }) => {
                        let o = o as usize;
                        if let Some(t) = table.get_mut(o..o + 4) {
                            t.copy_from_slice(&get(1).to_le_bytes());
                        }
                        at += 2;
                    }
                    Some(Param::Descriptor { at: o }) => {
                        let o = o as usize;
                        if let Some(t) = table.get_mut(o..o + 8) {
                            t[..4].copy_from_slice(&get(1).to_le_bytes());
                            t[4..].copy_from_slice(&get(2).to_le_bytes());
                        }
                        at += 3;
                    }
                    None => {
                        out.unknown = Some((w0, at));
                        break 'chunks;
                    }
                }
            } else {
                out.unknown = Some((w0, at));
                break 'chunks;
            }
        }
    }
    drop(guard);
    if recording_uses_shared_view {
        super::list_x::note_shared_view_heap_use(list.as_raw());
    }
    if std::env::var_os("UCL_CONSOLE_LISTS_LOG").is_some() {
        crate::xlog_info!(
            "console list: {} dispatches, {} skipped (PSO without a translation), {} barriers, {} clears, {} copies, {} skipped records",
            out.dispatches,
            out.skipped_dispatches,
            out.barriers,
            out.clears,
            out.copies,
            out.skipped
        );
    }
    if let Some((w, at)) = out.unknown {
        crate::xlog_warn!("console list: unknown record {w:#010x} (word {at}) – rest skipped");
    }
    super::submit_markers::end_list(list.as_raw());
    if let Err(e) = list.Close() {
        if !super::real::is_adopted(list_pc as *mut c_void) {
            super::list_x::note_close_failure_detail("console_list", list_pc, list.GetType().0, e.code().0);
        }
        return Err(format!("Close: {e}"));
    }
    super::title_textures::note_list_closed(obj);
    Ok(out)
}

fn bytemuck_u32(v: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

#[cfg(test)]
mod tests;
