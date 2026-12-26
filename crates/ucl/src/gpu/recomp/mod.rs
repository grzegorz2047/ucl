//! RDNA2 → HLSL recompiler (design §5.7a / §5.7b).
//!
//! Execution model – exact without control-flow structurisation:
//! * every branch in AMD GPU code is scalar, i.e. uniform across the wave, so the program
//!   becomes a dispatcher loop over basic blocks (`switch (pc)`) with one `pc` per wave;
//!   branch-free programs are emitted as straight-line code,
//! * structured form where possible (DXC compiles it much faster): forward skips as `if`,
//!   if / else, loops with the back edge at their end (also entered in the middle: rotated),
//!   and any other forward jump – loop breaks, jumps past a join, s_endpgm before the end –
//!   as a skip flag (`ucl_skip_<target>`: set at the jump, the code up to the target runs
//!   under `if (!flag)`, loops `break`); retail pack: 90% of the programs need no `pc`,
//! * SGPRs, VCC, EXEC, M0 and SCC are ordinary variables that every lane computes alike
//!   (uniform); lane masks produced by vector instructions come from `WaveActiveBallot`,
//! * VGPRs are per-lane variables; vector writes are masked by the lane's EXEC bit,
//! * cross-lane reads use `WaveReadLaneAt`.
//!
//! Modes: `Kernel` – a compute shader that loads the initial register file from a buffer,
//! runs the program and stores registers and exports back (instruction tests on the real
//! GPU, see `runner`). `Vertex` / `Pixel` – graphics entry points whose inputs and outputs
//! follow the DXBC signatures (rules measured on retail data, design §5.7b):
//! * VS: the fetch shader puts ISG1 element r into v[4 + 4r + c] (ES variant: v[9 + 4r + c]),
//!   v0 = SV_VertexID, v3 = SV_InstanceID; `exp pos0` = SV_Position, `exp param N` = N-th
//!   non-system OSG1 element (register order), then SV_ClipDistance / SV_CullDistance,
//! * PS: the initial VGPRs follow SPI_PS_INPUT_ENA (FSSM +0x248); `v_interp_* attrN` reads the
//!   N-th non-system ISG1 element, interpolated by the PC rasteriser in the mode given by the
//!   I/J pair it uses; `exp mrtN` / `mrtz` = SV_Target / SV_Depth; lanes without a DONE export
//!   are discarded.
//! * MS (NGG, 9 282 programs in the retail pack): a compute shader (`[WaveSize(64)]`, the
//!   thread group of PSV0) runs the program; `s_sendmsg 9` (GS_ALLOC_REQ, M0 = primitives << 12
//!   | vertices), `exp pos/param` (vertex = thread index in the group) and `exp prim` (packed
//!   indices, bit 31 = null) go to a record per group in `res`; a generated pass-through mesh
//!   shader ([`mesh_passthrough`]) rasterises the records. DXC allows `WaveSize` only for
//!   compute, and the console code relies on 64-lane ballots, hence two passes. Inputs:
//!   s3[27:24] = wave index in the group, v5 = group · threads + thread (the group id is v5 >> 7
//!   in the retail code, as in RADV's gfx10.3 mesh emulation), other SGPRs from `io`.
//! * GS (legacy on-chip GS, `GS_*` + the ES variant of its VS): ES and GS code of one pipeline
//!   become one compute shader (wave64, one group = up to 21 triangles = 63 ES vertices); the
//!   ES writes its vertices to LDS (`groupshared`, one item of 16 bytes per ES output
//!   register – the ESGS item size the console driver derives from the ES) and `s_setpc_b64`
//!   continues into the GS code; GS inputs v0/v1 = LDS dword offsets of the triangle's
//!   vertices (packed 16-bit), s3 = vertices | primitives << 8, s2 = start of the GS output
//!   area in LDS (after 64 ES items); `s_sendmsg`
//!   emit/cut builds triangles from the output strips, and the emitted vertices (found from
//!   the lowest LDS address each GS lane wrote) go to the mesh-mode record, drawn by
//!   [`mesh_passthrough`]. ES vertex attributes come pre-fetched from `mem` (float4 per ISG1
//!   register, address in io[`IO_GS_VERTICES`]); the primitive count is io[`IO_GS_PRIMS`].
//! * CS (real compute ABI): the FSSM stage descriptor holds COMPUTE_PGM_RSRC2 at +0x38 (user
//!   SGPR count, TGID_X/Y/Z and TG_SIZE enables, thread-id components) and numthreads at
//!   +0x3C (= PSV0 on all 36 retail CS checked); user SGPRs come from `io`, then the enabled
//!   group ids, v0..v2 = thread id in the group.
//! Memory instructions use a flat model: descriptor/base addresses index one
//! `ByteAddressBuffer` (`mem`); initial SGPRs (user data) come from `io`. Textures come next.

pub mod cfg;
pub mod dxc;
pub mod dxil;
pub mod lane_masks;
pub(crate) mod lanes_on;
pub mod lower;
pub mod lower_dxil;
pub(crate) mod emit;
pub mod mesh_dispatch;
pub mod mesh_wave;
pub mod partition;
pub mod ps_masks;
pub mod x64_masks;
pub mod pso;
pub use emit::mesh_passthrough;
pub(crate) use emit::direct_mesh_wanted;
pub mod runner;
pub mod ssa;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod heap_window_tests;
#[cfg(test)]
mod link_tests;

/// First descriptor of the memory windows in the shader-visible heap (`Options::heap_windows`):
/// window k is raw UAV `MEM_HEAP_BASE + k`. Not 0: a T# whose word 0 is 0 (an empty console
/// slot, all zeros) makes image shaders take `ResourceDescriptorHeap[0]` (SRV) and `[1]` (UAV);
/// with the windows there that is a 4 GiB raw buffer UAV read as a texture, which hangs NVIDIA
/// GPUs (DXGI_ERROR_DEVICE_HUNG). Descriptors below hold null views
/// (`console_heap::null_views`).
pub const MEM_HEAP_BASE: u32 = 4;

/// Null raw-UAV descriptors just after all window slots. Heap-window loads outside the active
/// layout read zero from `MEM_NULL_LOAD`; stores are redirected to `MEM_NULL_STORE` and dropped.
pub const MEM_NULL_LOAD: u32 = MEM_HEAP_BASE + crate::gpu::uma::MAX_HEAP_WINDOWS as u32;
pub const MEM_NULL_STORE: u32 = MEM_NULL_LOAD + 1;

/// Flag in a memory-windows count (`pso::mem_windows`, the translation caches' keys):
/// `Options::heap_windows`. `translate` takes it out of `mem_windows`.
pub const HEAP_WINDOWS: u32 = 0x100;

/// Flag in a memory-windows count next to `HEAP_WINDOWS` (`pso::mem_windows`, the caches' keys):
/// the direct DXIL translator reads the heap windows of compute stages without a branch
/// (`Lw::with_mem_i32s`). The HLSL path ignores it.
pub const HEAP_FLAT: u32 = 0x200;

/// Flag in a memory-windows count next to `HEAP_WINDOWS` (the caches' keys): the direct DXIL
/// translator lets an access into a view window through only where the mask at `PART_MASK` says
/// its 64 MiB part is ready (`pso::part_guard`). The HLSL path ignores it.
pub const PART_GUARD: u32 = 0x400;

/// Every flag a memory-windows count can carry.
pub const WINDOW_FLAGS: u32 = HEAP_WINDOWS | HEAP_FLAT | PART_GUARD;

/// The windows `PART_GUARD` looks at (the 4 GiB view windows) and their first.
pub const GUARDED_FIRST: u32 = 4;
pub const GUARDED_WINDOWS: u32 = 2;

/// Raw SRV of the ready mask, two dwords for each guarded window: bit p of the 64 is part p.
pub const PART_MASK: u32 = MEM_NULL_STORE + 1;

pub(crate) fn valid_window_count(windows: usize, heap: bool) -> bool {
    windows <= crate::gpu::uma::MAX_WINDOWS
        || (heap && windows.is_power_of_two() && windows <= crate::gpu::uma::MAX_HEAP_WINDOWS)
}
pub mod upper_lanes;

use std::collections::{BTreeMap, BTreeSet};

use super::dxbc::SigElement;
use super::rdna2::{self, Decoded};

/// Kernel ABI: register file slots in the `io` / `res` buffers (dwords).
pub const KERNEL_SGPRS: usize = 128;
pub const KERNEL_VGPRS: usize = 256;
pub const KERNEL_LANES: usize = 64;
/// SCC is passed in the slot of the `null` register (125).
pub const KERNEL_SCC_SLOT: usize = 125;
/// first dword of the export area in `res`: 64 targets × 64 lanes × 4 components
pub const KERNEL_EXPORTS: usize = KERNEL_SGPRS + KERNEL_LANES * KERNEL_VGPRS;
/// split wave64 (`Options::split_wave64`): the upper half's SGPRs (+ SCC slot), then
/// `KERNEL_SPLIT_MAGIC` – the runner checks both halves ended with the same scalar state
pub const KERNEL_SPLIT_SGPRS: usize = KERNEL_EXPORTS + 64 * KERNEL_LANES * 4;
pub const KERNEL_SPLIT_MAGIC: u32 = 0x5741_5645;
pub const KERNEL_RES_DWORDS: usize = KERNEL_SPLIT_SGPRS + KERNEL_SGPRS + 1;

/// Vertex shader interface.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VsInterface {
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// first attribute VGPR: 4 (hardware VS) or 9 (ES variant)
    pub attr_base: u64,
    /// the OSG1 register & packing of each `exp param N` from the console's table
    /// (`vs_output_table`; None: the N-th distinct register, unpacked 32-bit)
    pub params: Option<Vec<OutputParam>>,
}

impl VsInterface {
    /// The first VGPR the fetch shader puts ISG1 register `register` in (None: not fetched).
    pub fn input_vgpr(&self, register: u32) -> Option<u64> {
        fetched_registers(&self.inputs).iter().position(|&r| r == register).map(|k| self.attr_base + 4 * k as u64)
    }
}

/// The ISG1 registers the console's fetch shader loads, in the order of their VGPRs (four
/// each from the first attribute VGPR): those the program reads (an element's ReadWriteMask).
/// An input the program never reads gets no VGPRs – game A's UI vertex shader declares
/// COLOR0 r0, NORMAL0 r1 (unread), POSITION0 r2, TEXCOORD0 r3 and reads POSITION in v8, not
/// in v[4 + 4·2]: counting the unread register put NORMAL where the position is read, and
/// every vertex of those draws on one point (the create-world screen drew nothing). A
/// signature that marks nothing as read (no such information) keeps every register.
pub fn fetched_registers(inputs: &[SigElement]) -> Vec<u32> {
    let any_read = inputs.iter().any(|e| e.rw_mask != 0);
    let mut regs: Vec<u32> = inputs.iter().filter(|e| !any_read || e.rw_mask != 0).map(|e| e.register).collect();
    regs.sort_unstable();
    regs.dedup();
    regs
}

/// Pixel shader interface.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PsInterface {
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// SPI_PS_INPUT_ENA: which system values occupy the initial VGPRs
    pub input_ena: u32,
    /// the console's PS input table (`ps_input_table`; None: attributes in register order)
    pub attrs: Option<Vec<PsAttr>>,
}

/// Whether a DXGI_FORMAT value has 32-bit per-channel components (`R32*`, `R32G32*`,
/// `R32G32B32*`, `R32G32B32A32*`).
pub fn is_rt32_format(dxgi_fmt: u32) -> bool {
    matches!(dxgi_fmt, 1..=8 | 15..=18 | 39 | 41..=43)
}

/// Bitmask of render targets 0..8 whose DXGI format has 32-bit per-channel components.
pub fn rt32_mask_from_formats(formats: &[u32]) -> u8 {
    let mut mask = 0u8;
    for (i, &fmt) in formats.iter().take(8).enumerate() {
        if is_rt32_format(fmt) {
            mask |= 1u8 << i;
        }
    }
    mask
}

/// Map each RDNA2 pixel-shader color export target (`exp mrt<k>`, `0..8`) to the declared
/// OSG1 `SV_Target<j>` index it writes.
///
/// Normally `exp mrt<k>` maps directly to `SV_Target<k>`. However, when a console pixel shader
/// declares sparse `SV_Target` outputs (for example `SV_Target0`, `SV_Target2`, `SV_Target4` on
/// a 5-RT G-buffer) while its RDNA2 binary emits compact sequential exports (`exp mrt0`,
/// `exp mrt1`, `exp mrt2`), direct lookup drops `exp mrt1`, routes `exp mrt2` into `SV_Target2`,
/// and leaves `SV_Target4` zero. Whenever at least one active `exp mrt<k>` is undeclared and the
/// active export mask is compact `0..K` with `K <= declared.len()`, map `exp mrt<i>` to the
/// `i`-th declared `SV_Target` in ascending semantic-index order.
pub fn ps_mrt_target_map(ps: &PsInterface, insts: &[Decoded]) -> [Option<u32>; 8] {
    let mut declared: Vec<u32> = ps
        .outputs
        .iter()
        .filter(|e| e.system_value == 64 && e.index < 8)
        .map(|e| e.index)
        .collect();
    declared.sort_unstable();
    declared.dedup();
    let mut declared_mask = 0u8;
    for &idx in &declared {
        declared_mask |= 1u8 << idx;
    }

    let mut exported_mask = 0u8;
    for d in insts {
        if d.enc.name != "ENC_EXP" {
            continue;
        }
        let tgt = rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
        let en = rdna2::field_value(d.enc, &d.words, "EN").unwrap_or(0);
        if tgt < 8 && en != 0 {
            exported_mask |= 1u8 << tgt;
        }
    }

    let mut map = [None; 8];
    let k = exported_mask.count_ones() as usize;
    let is_compact = k > 0 && exported_mask == ((1u16 << k) - 1) as u8;
    if (exported_mask & !declared_mask) != 0 && is_compact && k <= declared.len() {
        for (i, &sv_target) in declared.iter().take(k).enumerate() {
            map[i] = Some(sv_target);
        }
    } else {
        for &sv_target in &declared {
            map[sv_target as usize] = Some(sv_target);
        }
    }
    map
}

/// Log once per unique pixel shader when `ps_mrt_target_map` compacts `exp mrt<i>` onto sparse
/// declared `SV_Target` indices (`i != target`).
pub fn log_ps_mrt_compact_map(code: &[u8], map: &[Option<u32>; 8]) {
    let remapped = map.iter().enumerate().any(|(i, t)| matches!(t, Some(dst) if *dst as usize != i));
    if !remapped {
        return;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in code {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    let count = {
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let set = g.get_or_insert_with(std::collections::HashSet::new);
        if !set.insert(hash) {
            return;
        }
        set.len()
    };
    let pairs: Vec<String> = map
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|dst| format!("{i}->{dst}")))
        .collect();
    crate::xlog_info!(
        "D3D12.X: PS {hash:016x}: mrt compacted map [{}] ({count} shader(s) so far)",
        pairs.join(", ")
    );
}

/// Patch a console pixel shader's default FP16 compressed export epilogue (`v_cvt_pkrtz_f16_f32`
/// + `exp mrtK ... compr`) into an uncompressed 32-bit export for every MRT `K` whose mapped
/// `SV_Target` bit is set in `rt32_mask`. Both the HLSL and direct-DXIL backends run this right
/// after decoding.
pub(crate) fn patch_ps_32bit_exports(insts: &mut [Decoded], rt32_mask: u8, mrt_map: &[Option<u32>; 8]) {
    if rt32_mask == 0 || insts.is_empty() {
        return;
    }
    let mut branch_targets = BTreeSet::new();
    for d in insts.iter() {
        if let Some(t) = rdna2::branch_target(d) {
            branch_targets.insert(t);
        }
    }
    let pkrtz_srcs = |d: &Decoded| -> Option<(u64, u64)> {
        if d.inst.name != "V_CVT_PKRTZ_F16_F32" {
            return None;
        }
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        match d.enc.name {
            "ENC_VOP2" => {
                let s0 = f("SRC0");
                let s1 = f("VSRC1");
                ((256..512).contains(&s0) && s1 < 256).then(|| (s0 - 256, s1))
            }
            "ENC_VOP3" => {
                if f("ABS") != 0 || f("NEG") != 0 || f("CLAMP") != 0 || f("OMOD") != 0 {
                    return None;
                }
                let s0 = f("SRC0");
                let s1 = f("SRC1");
                ((256..512).contains(&s0) && (256..512).contains(&s1)).then(|| (s0 - 256, s1 - 256))
            }
            _ => None,
        }
    };
    let find_pkrtz = |insts: &[Decoded], exp_idx: usize, dst_vgpr: u64| -> Option<(usize, u64, u64)> {
        let mut j = exp_idx;
        while j > 0 {
            if branch_targets.contains(&insts[j].pc) {
                break;
            }
            j -= 1;
            let d = &insts[j];
            if rdna2::branch_target(d).is_some() || d.inst.flags & rdna2::F_TERMINATOR != 0 {
                break;
            }
            let (_, writes) = rdna2::vgpr_uses(d);
            if writes.contains(&dst_vgpr) {
                let (a, b) = pkrtz_srcs(d)?;
                return Some((j, a, b));
            }
        }
        None
    };

    for i in 0..insts.len() {
        if insts[i].enc.name != "ENC_EXP" {
            continue;
        }
        let f = |n: &str| rdna2::field_value(insts[i].enc, &insts[i].words, n).unwrap_or(0);
        let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
        if tgt >= 8 || !compr {
            continue;
        }
        let Some(sv_target) = mrt_map[tgt as usize] else {
            continue;
        };
        if sv_target >= 8 || (rt32_mask >> sv_target) & 1 == 0 {
            continue;
        }
        let (vsrc0, vsrc1) = (f("VSRC0"), f("VSRC1"));
        let need_lo = (en & 0x3) != 0;
        let need_hi = (en & 0xC) != 0;
        let lo = if need_lo {
            match find_pkrtz(&insts, i, vsrc0) {
                Some(m) => Some(m),
                None => continue,
            }
        } else {
            None
        };
        let hi = if need_hi {
            match find_pkrtz(&insts, i, vsrc1) {
                Some(m) => Some(m),
                None => continue,
            }
        } else {
            None
        };
        let lo_idx = lo.map(|(idx, _, _)| idx);
        let hi_idx = hi.map(|(idx, _, _)| idx);
        let clobbered = |def_idx: usize, a: u64, b: u64| -> bool {
            ((def_idx + 1)..i).any(|k| {
                if Some(k) == lo_idx || Some(k) == hi_idx {
                    return false;
                }
                let (_, writes) = rdna2::vgpr_uses(&insts[k]);
                writes.contains(&a) || writes.contains(&b)
            })
        };
        if let Some((idx, a, b)) = lo {
            if clobbered(idx, a, b) {
                continue;
            }
        }
        if let Some((idx, a, b)) = hi {
            if clobbered(idx, a, b) {
                continue;
            }
        }

        let (c0, c1) = lo.map_or((0, 0), |(_, a, b)| (a, b));
        let (c2, c3) = hi.map_or((0, 0), |(_, a, b)| (a, b));
        let used_srcs = [c0, c1, c2, c3];

        // Check liveness of every matched v_cvt_pkrtz_f16_f32 destination before mutating the
        // export. If a conversion overwrote an input VGPR needed by the raw export AND a later
        // instruction still reads the packed destination, decline the patch so neither consumer
        // sees the wrong value.
        let mut to_nop = Vec::new();
        let mut unsafe_alias = false;
        for (idx, dst_v) in [lo_idx.map(|x| (x, vsrc0)), hi_idx.map(|x| (x, vsrc1))].into_iter().flatten() {
            if insts[idx].inst.name != "V_CVT_PKRTZ_F16_F32" {
                continue;
            }
            let overwrites_src = (need_lo && (dst_v == used_srcs[0] || dst_v == used_srcs[1]))
                || (need_hi && (dst_v == used_srcs[2] || dst_v == used_srcs[3]));
            let mut read_elsewhere = false;
            for k in (idx + 1)..insts.len() {
                if branch_targets.contains(&insts[k].pc) {
                    read_elsewhere = true;
                    break;
                }
                if k == i || Some(k) == lo_idx || Some(k) == hi_idx {
                    continue;
                }
                let (reads, writes) = rdna2::vgpr_uses(&insts[k]);
                if reads.contains(&dst_v) {
                    read_elsewhere = true;
                    break;
                }
                if writes.contains(&dst_v) || insts[k].inst.flags & rdna2::F_TERMINATOR != 0 {
                    break;
                }
                if rdna2::branch_target(&insts[k]).is_some() {
                    read_elsewhere = true;
                    break;
                }
            }
            if overwrites_src && read_elsewhere {
                unsafe_alias = true;
                break;
            }
            if !read_elsewhere {
                to_nop.push(idx);
            }
        }
        if unsafe_alias {
            continue;
        }

        insts[i].words[0] &= !(1u32 << 10); // clear COMPR
        insts[i].words[1] = (c0 as u32) | ((c1 as u32) << 8) | ((c2 as u32) << 16) | ((c3 as u32) << 24);
        for idx in to_nop {
            let (pc, len) = (insts[idx].pc, insts[idx].len);
            let mut nop = rdna2::decode(&0xBF80_0000u32.to_le_bytes(), pc).expect("decode s_nop");
            nop.len = len;
            insts[idx] = nop;
        }
    }
}

/// Mesh (NGG) shader interface.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MsInterface {
    /// per-vertex outputs (OSG1)
    pub outputs: Vec<SigElement>,
    /// threads per group (PSV0 numthreads.x)
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// the OSG1 register & packing of each `exp param N` from the console's table
    /// (`vs_output_table`; None: the N-th distinct register, unpacked 32-bit)
    pub params: Option<Vec<OutputParam>>,
}

/// dwords before the vertices of a mesh record: vertex count, primitive count, 2 spare
pub const MESH_HEADER: usize = 4;

impl MsInterface {
    /// dwords per vertex: pos0 + every param (4 each, raw bits)
    pub fn vert_dwords(&self) -> usize {
        4 * (1 + ranked(&self.outputs, true).len())
    }
    /// dwords of one group's record: header, vertices, primitives (1 dword each)
    pub fn record_dwords(&self) -> usize {
        MESH_HEADER + self.max_vertices as usize * self.vert_dwords() + self.max_primitives as usize
    }
}

/// Legacy geometry shader emulated in compute (see the module docs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GsInterface {
    /// ES (vertex) inputs: ISG1 of the VS whose ES variant feeds the GS
    pub es_inputs: Vec<SigElement>,
    /// ES outputs (OSG1 of that VS): their registers make the ESGS item size
    pub es_outputs: Vec<SigElement>,
    /// GS outputs (OSG1): LDS layout = one 16-byte slot per register
    pub outputs: Vec<SigElement>,
    /// vertices one GS invocation may emit (PSV0)
    pub max_vertex_count: u32,
    /// byte offset of the GS code in the program (the ES code comes first and its
    /// `s_setpc_b64` jumps here); None: ES alone (`s_setpc_b64` ends it); Some(0): GS alone
    pub gs_start: Option<u64>,
}

/// triangles per thread group (their 3 vertices each fit the 64 ES lanes)
pub const GS_PRIMS_PER_GROUP: u32 = 21;
/// io slots (trap-temp SGPR range, unused by titles): primitive count, address of the
/// pre-fetched vertex attributes in `mem`, and the high 32 bits of UMA window 0's base
/// (`Uma::base() >> 32`, used when `mem_windows > 1` to range-check memory window selection).
pub const IO_GS_PRIMS: usize = 110;
pub const IO_GS_VERTICES: usize = 111;
pub const IO_UMA_BASE_HI: usize = 112;
/// io slot of a compute dispatch's loop budget (`dispatch_loop_budget`): the passes the lanes
/// of one of its thread groups may run together in one entry of a loop, 0 = not known (an
/// indirect dispatch, a test: 65 536 a lane, as the lane's whole budget).
pub const IO_LOOP_BUDGET: usize = 113;
/// io slot (trap-temp range) of a compute dispatch whose groups were folded: the console's group
/// count in X, 0 when not folded. The console takes up to 2^32 − 1 groups a dimension, D3D12
/// 65 535 – a dispatch of more in X (and 1 in Y) runs as 65 535 × ⌈n / 65 535⌉ groups, and
/// the translated program takes `gid.x + gid.y · 65 535` as its group in X, leaving out the
/// groups at or past `n` (a retail game's 72 512 × 1 × 1 hung the GPU).
pub const IO_GROUP_LIMIT: usize = 114;
/// Groups a folded dispatch has in X.
pub const FOLD_X: u32 = 65_535;
/// High dword `s_getpc_b64` gives a program that has constant data in its code region
/// (`Options::rodata`) and several memory windows: its code addresses are then above every
/// address a title can have (user space ends at 0x7FFF_FFFF_FFFF), so a load from the data is
/// told from a load of the title's memory at the same low dword (descriptor tables in window 0).
pub const CODE_ADDRESS_HI: u32 = 0xC0DE;
/// io slots (trap-temp range, after `IO_GROUP_LIMIT`) of a `DispatchX` with thread dimensions
/// (flag 0x20): the thread count of each axis when it is not a whole number of groups (0: the
/// last group is whole), so the program can leave the lanes past it out of EXEC. Written by
/// D3D12.X; every compute prologue reads the three at once (one 12-byte load: they must stay
/// consecutive) and leaves a lane out of its EXEC when its thread along an axis (the console's
/// group, unfolded, times the group size plus its thread in the group) is at or past the count.
pub const IO_THREAD_LIMIT: [usize; 3] = [115, 116, 117];
const _: () = assert!(IO_THREAD_LIMIT[1] == IO_THREAD_LIMIT[0] + 1 && IO_THREAD_LIMIT[2] == IO_THREAD_LIMIT[0] + 2);

/// First console mesh group in this dispatch slice. Record indices always start at zero.
pub const IO_MESH_GROUP_BASE: usize = 118;
/// Host-zeroed io slot (trap-temp range, always 0) used on NVIDIA graphics stages to make
/// user-data `io` byte offsets runtime-dynamic so the driver compiler cannot mis-hoist or
/// fold constant-offset loads across mesh->PS handoff.
pub const IO_USER_ZERO: usize = 119;
/// Base `io` dword slot where direct 1-pass `ms_6_6` (`Entry::DirectMesh`) reads the console
/// mesh shader's user SGPRs (`io[40..74]`), leaving `io[0..34]` dedicated to PS user data.
pub const IO_DIRECT_MS_USER_BASE: usize = 40;
/// Number of console user-SGPR slots preserved for MS inside `IO_DIRECT_MS_USER_BASE`.
pub const IO_DIRECT_MS_USER_WORDS: usize = 34;
const _: () = assert!(IO_DIRECT_MS_USER_BASE + IO_DIRECT_MS_USER_WORDS <= IO_GS_PRIMS);
/// Optional 3D dispatch strides (`dim_x`, `dim_x * dim_y`) read by `Entry::DirectMesh` when
/// flattening 3D `DispatchMesh(x, y, z)` (`0` when already flattened to 1D `(groups, 1, 1)`).
pub const IO_DIRECT_MS_DIM_X: usize = 120;
pub const IO_DIRECT_MS_DIM_XY: usize = 121;
/// Bit-inverted console `#142` quad sample mask (`!quad_sample_mask`, 64 bits: four 16-bit
/// per-pixel sample masks across a 2x2 pixel quad). Stored inverted so zero-initialized `io`
/// buffers default to `0xFFFF_FFFF_FFFF_FFFF` (all samples enabled).
pub const IO_QUAD_SAMPLE_MASK_LO: usize = 122;
pub const IO_QUAD_SAMPLE_MASK_HI: usize = 123;
const _: () = assert!(IO_QUAD_SAMPLE_MASK_HI == IO_QUAD_SAMPLE_MASK_LO + 1);

impl GsInterface {
    /// bytes of one ES vertex in LDS (ESGS item: 16 per ES output register)
    pub fn es_item_bytes(&self) -> u32 {
        16 * (self.es_outputs.iter().map(|e| e.register).max().unwrap_or(0) + 1)
    }
    /// LDS bytes for the ES vertices of a group; the GS output area follows (s2)
    pub fn es_ring_bytes(&self) -> u32 {
        64 * self.es_item_bytes()
    }
    /// bytes of one output vertex in LDS
    pub fn vertex_bytes(&self) -> u32 {
        16 * (self.outputs.iter().map(|e| e.register).max().unwrap_or(0) + 1)
    }
    /// float4 slots per pre-fetched input vertex
    pub fn input_registers(&self) -> u32 {
        self.es_inputs.iter().filter(|e| e.system_value == 0).map(|e| e.register + 1).max().unwrap_or(0)
    }
    /// The record the emulation writes per group (drawn by `mesh_passthrough`).
    pub fn record(&self) -> MsInterface {
        let mvc = self.max_vertex_count.max(1);
        MsInterface {
            outputs: self.outputs.clone(),
            threads: 64,
            max_vertices: (GS_PRIMS_PER_GROUP * mvc).clamp(1, 256),
            max_primitives: (GS_PRIMS_PER_GROUP * mvc.saturating_sub(2).max(1)).clamp(1, 256),
            params: None,
        }
    }
}

/// Compute shader with the console's dispatch ABI (see the module docs).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CsInterface {
    pub threads: [u32; 3],
    pub user_sgprs: u32,
    /// TGID_X / Y / Z enabled: the group id follows the user SGPRs in this order
    pub tgid: [bool; 3],
    /// TG_SIZE SGPR after the group ids (wave count | wave index << 6 – not used by the pack)
    pub tg_size: bool,
    /// thread id VGPRs: 1 (v0), 2 (v0, v1) or 3 (v0..v2)
    pub tid_components: u32,
    /// Declared guest LDS reservation in bytes from `COMPUTE_PGM_RSRC2.LDS_SIZE`
    /// (`((rsrc2 >> 15) & 0x1FF) * 512`), or `None` when unknown / zero.
    pub lds_bytes: Option<u32>,
}

impl CsInterface {
    /// From the FSSM stage descriptor at `desc` (COMPUTE_PGM_RSRC2 at +0x38, numthreads +0x3C).
    pub fn from_descriptor(fssm: &[u8], desc: usize) -> Option<CsInterface> {
        let rd = |o: usize| fssm.get(desc + o..desc + o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let r = rd(0x38)?;
        let threads = [rd(0x3C)?, rd(0x40)?, rd(0x44)?];
        if threads.iter().any(|&t| t == 0 || t > 1024) || threads.iter().product::<u32>() > 1024 {
            return None;
        }
        Some(Self::from_rsrc2(threads, r))
    }

    fn from_rsrc2(threads: [u32; 3], r: u32) -> Self {
        let lds_blocks = (r >> 15) & 0x1FF;
        Self {
            threads,
            user_sgprs: (r >> 1) & 31,
            tgid: [(r >> 7) & 1 == 1, (r >> 8) & 1 == 1, (r >> 9) & 1 == 1],
            tg_size: (r >> 10) & 1 == 1,
            tid_components: ((r >> 11) & 3) + 1,
            lds_bytes: (lds_blocks > 0).then_some(lds_blocks * 512),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    Kernel,
    Compute(CsInterface),
    Vertex(VsInterface),
    Pixel(PsInterface),
    Mesh(MsInterface),
    Geometry(GsInterface),
}

/// ES variant of a VS container + a GS container → one program (ES code, then GS code) and
/// its interface. Triangle input and triangle-strip output only.
pub fn geometry_program(es_blob: &[u8], gs_blob: &[u8]) -> Result<(Vec<u8>, GsInterface), String> {
    use super::xbox;
    let pick = |blob: &[u8], hw: u8| -> Result<Vec<u8>, String> {
        let sh = xbox::parse(blob).ok_or("not a console shader container")?;
        let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == hw)).ok_or_else(|| format!("no variant {}", xbox::hw_stage_name(hw)))?;
        let p = f.programs.first().ok_or("FSSM without a program")?;
        Ok(f.data[p.offset..p.offset + p.len].to_vec())
    };
    let (es, gs) = (pick(es_blob, 2)?, pick(gs_blob, 3)?);
    let psv = super::dxbc::psv(gs_blob).ok_or("GS without PSV0")?;
    if psv.gs_input_primitive != 3 || psv.gs_output_topology != 5 {
        return Err(format!("GS: input {} / output {} – supported: triangles → triangle strip", psv.gs_input_primitive, psv.gs_output_topology));
    }
    let (es_inputs, es_outputs) = super::dxbc::signatures(es_blob);
    let g = GsInterface {
        es_inputs,
        es_outputs,
        outputs: super::dxbc::signatures(gs_blob).1,
        max_vertex_count: psv.gs_max_vertex_count as u32,
        gs_start: Some(es.len() as u64),
    };
    let mut code = es;
    code.extend_from_slice(&gs);
    Ok((code, g))
}

/// Non-system elements in register order – the order of `exp param N` / `v_interp attrN`.
pub fn ranked(sig: &[SigElement], with_clip: bool) -> Vec<&SigElement> {
    let mut user: Vec<&SigElement> = sig.iter().filter(|e| e.system_value == 0 && !e.name.starts_with("SV_")).collect();
    user.sort_by_key(|e| e.register);
    if with_clip {
        let mut clip: Vec<&SigElement> = sig.iter().filter(|e| matches!(e.system_value, 2 | 3)).collect();
        clip.sort_by_key(|e| e.register);
        user.extend(clip);
    }
    user
}

/// What `exp param N` (VS, MS) and `v_interp attrN` (PS) name on the console is a signature
/// *register*, not an element: elements packed into one register (game C: UV1 in .xy and UV0
/// in .zw of one) share a param, and the console's compiler numbers only the registers it uses
/// (game B's Slate PS reads COLOR0 and TEXCOORD1 of COLOR0, ORIGINAL_POSITION0, TEXCOORD0,
/// TEXCOORD1: attr1 is TEXCOORD1's register). UCL used to count elements on both sides – right
/// only while the VS and PS signatures were alike and unpacked (the two errors cancelled), and
/// game B's UI sampled at ORIGINAL_POSITION. Now a param / attribute is a register: the VS
/// writes channel c of param N into every element at that register (component c of each), the
/// PS reads channel c of an attribute from an element at its register – the PC linkage stays
/// by semantic, the struct declarations are unchanged.
///
/// The registers in `exp param` / attribute order when the console's own table is not at hand:
/// the distinct registers of `ranked(sig, with_clip)` (for unpacked signatures: one per element,
/// as before).
pub fn param_registers(sig: &[SigElement], with_clip: bool) -> Vec<u32> {
    let mut regs = Vec::new();
    for e in ranked(sig, with_clip) {
        if !regs.contains(&e.register) {
            regs.push(e.register);
        }
    }
    regs
}

/// The elements (places in `ranked(sig, with_clip)`) at signature register `register`.
pub fn elements_at(sig: &[SigElement], with_clip: bool, register: u32) -> Vec<usize> {
    ranked(sig, with_clip).iter().enumerate().filter(|(_, e)| e.register == register).map(|(j, _)| j).collect()
}

/// First channel index (0..3) of an output element in its console register: nonzero only for
/// clip/cull elements packed into upper channels of a shared row (e.g. `mask = 0xC` -> `2`).
pub fn output_comp_start(e: &SigElement) -> usize {
    if matches!(e.system_value, 2 | 3) && e.mask != 0 {
        e.mask.trailing_zeros() as usize
    } else {
        0
    }
}

/// Number of output components declared for an output element: clip/cull distances by their
/// packed mask span, the rest as 4-vectors.
pub fn output_comp_count(e: &SigElement) -> usize {
    if matches!(e.system_value, 2 | 3) {
        if e.mask == 0 {
            0
        } else {
            ((8 - e.mask.leading_zeros()) as usize).saturating_sub(e.mask.trailing_zeros() as usize)
        }
    } else {
        4
    }
}

/// Determine the starting `exp posN` target (`13` = `pos1`, `14` = `pos2`) for clip/cull
/// distance vectors in `outputs`, cross-checking OSG1 against the program's own `exp pos1..pos3`
/// and `exp param` instructions.
///
/// Per AMD RDNA2 (`PA_CL_VS_OUT_CNTL`), `pos1` (`tgt=13`) carries the misc vector whenever ANY
/// of point size, edge flag, RTAI, VPAI, or VRS shading rate is exported — and point size, edge
/// flag, or an undeclared VRS rate do not appear as OSG1 `sv 4|5`. Counting the program's
/// `pos1..pos3` exports catches an undeclared misc vector so `pos1` rate/size bits are never
/// misinterpreted as clip distances (which would clip geometry). Returns `None` if no clip/cull
/// vectors are declared, every declared clip/cull register is already exported via `exp param`
/// (PS-consumed clip/cull distances), no `pos1..pos3` exports exist, or fewer `pos1..pos3` targets
/// are exported than declared clip vectors (`n_pos < n_clip`, logged once).
pub fn pos_clip_base(
    code: &[u8],
    outputs: &[SigElement],
    params_table: Option<&[OutputParam]>,
    insts: &[Decoded],
) -> Option<u64> {
    let params = ranked(outputs, true);
    let mut clip_regs: Vec<u32> = Vec::new();
    for e in &params {
        if matches!(e.system_value, 2 | 3) && !clip_regs.contains(&e.register) {
            clip_regs.push(e.register);
        }
    }
    let n_clip = clip_regs.len();
    if n_clip == 0 {
        return None;
    }
    let fallback_regs = param_registers(outputs, true);
    let mut param_written_regs: Vec<u32> = Vec::new();
    let mut pos_mask = 0u8;
    let mut highest_pos: Option<u64> = None;
    for d in insts {
        if d.enc.name != "ENC_EXP" {
            continue;
        }
        let tgt = rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
        let en = rdna2::field_value(d.enc, &d.words, "EN").unwrap_or(0);
        if en == 0 {
            continue;
        }
        if (13..=15).contains(&tgt) {
            pos_mask |= 1u8 << (tgt - 13);
            highest_pos = Some(highest_pos.map_or(tgt, |h| h.max(tgt)));
        } else if (32..=63).contains(&tgt) {
            let k = (tgt - 32) as usize;
            let param = params_table
                .map_or_else(|| fallback_regs.get(k).copied().map(OutputParam::raw32), |t| t.get(k).copied());
            if let Some(p) = param {
                if !param_written_regs.contains(&p.register) {
                    param_written_regs.push(p.register);
                }
                if let Some(hi) = p.hi_register {
                    if !param_written_regs.contains(&hi) {
                        param_written_regs.push(hi);
                    }
                }
            }
        }
    }
    if clip_regs.iter().all(|r| param_written_regs.contains(r)) {
        return None;
    }
    let highest_pos = highest_pos?;
    let n_pos = pos_mask.count_ones() as usize;
    let sig_misc = outputs.iter().any(|e| matches!(e.system_value, 4 | 5));
    let sig_base: u64 = if sig_misc { 14 } else { 13 };
    let log_once = |msg: String| {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for &b in code {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
        static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
        let first = {
            let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            g.get_or_insert_with(std::collections::HashSet::new).insert(hash)
        };
        if first {
            crate::xlog_info!("[GFX-AUDIT] pos-misc mismatch ({hash:016x}): {msg}");
        }
    };
    if n_pos < n_clip {
        log_once(format!(
            "exported {n_pos} pos1..pos3 target(s) (mask {pos_mask:#x}) < {n_clip} declared clip/cull vector(s); skipping pos clip exports"
        ));
        return None;
    }
    let export_base = highest_pos.saturating_sub((n_clip - 1) as u64).max(13);
    let clip_base = sig_base.max(export_base);
    if export_base != sig_base {
        log_once(format!(
            "sig_misc={sig_misc} (base pos{}) vs exports mask {pos_mask:#x} / n_clip={n_clip} (base pos{}); using pos{}",
            sig_base - 12,
            export_base - 12,
            clip_base - 12
        ));
    }
    Some(clip_base)
}

/// Map an RDNA2 clip/cull position export (`exp pos1..pos3`, `tgt = 13..=15`) to
/// `(param_idx, output_comp, src_channel)` writes into `ranked(outputs, true)`, using the
/// starting target `clip_base` computed by [`pos_clip_base`]. Distinct clip/cull registers in
/// `ranked(outputs, true)` map 1:1 to vector 0 (`0..3`) and vector 1 (`4..7`).
pub fn pos_clip_exports(outputs: &[SigElement], clip_base: Option<u64>, tgt: u64) -> Vec<(usize, usize, usize)> {
    let Some(clip_base) = clip_base else {
        return Vec::new();
    };
    if tgt < clip_base || tgt > 15 {
        return Vec::new();
    }
    let vec_idx = (tgt - clip_base) as usize;
    let params = ranked(outputs, true);
    let mut clip_regs: Vec<u32> = Vec::new();
    for e in &params {
        if matches!(e.system_value, 2 | 3) && !clip_regs.contains(&e.register) {
            clip_regs.push(e.register);
        }
    }
    let Some(&reg) = clip_regs.get(vec_idx) else {
        return Vec::new();
    };
    let mut writes = Vec::new();
    for (param_idx, e) in params.iter().enumerate() {
        if matches!(e.system_value, 2 | 3) && e.register == reg {
            let start = output_comp_start(e);
            let count = output_comp_count(e);
            for comp in 0..count {
                let chan = start + comp;
                if chan < 4 && (e.mask >> chan & 1) != 0 {
                    writes.push((param_idx, comp, chan));
                }
            }
        }
    }
    writes
}

/// FSSM sub-version (+0x10): 5 in game B's GDK; 6 in game C's and game A's, which has 8
/// more bytes before the stage tables.
fn fssm_shift(fssm: &[u8]) -> Option<usize> {
    match fssm.get(0x10..0x14).map(|b| u32::from_le_bytes(b.try_into().unwrap()))? {
        5 => Some(0),
        6 => Some(8),
        _ => None,
    }
}

/// Packing mode of one `exp param N` entry from the console VS/MS FSSM output table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamPacking {
    /// Standard 32-bit components (`r[5] == 0`).
    Raw32,
    /// Unpacked `float16` (`r[5] == 1`): one `f16` in the low 16 bits of each exported VGPR.
    UnpackedF16,
    /// Packed `float16` (`r[5] == 3`): two `f16`s per VGPR (`vsrc0` = `lo.xy`, `vsrc1` = `lo.zw`;
    /// when paired with `hi_register`, `vsrc2` = `hi.xy`, `vsrc3` = `hi.zw`).
    PackedF16,
}

/// One entry of the console's VS/MS FSSM output table (`0x1D4 + fssm_shift`): maps `exp param N`
/// to its OSG1 register(s) and `float16` packing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputParam {
    pub register: u32,
    /// Second `component_type == 6` OSG1 register packed into `vsrc2..vsrc3` when `packing == PackedF16`.
    pub hi_register: Option<u32>,
    pub packing: ParamPacking,
}

impl OutputParam {
    pub const fn raw32(register: u32) -> Self {
        Self { register, hi_register: None, packing: ParamPacking::Raw32 }
    }
}

/// One attribute of the console's PS input table (FSSM): the ISG1 register(s) `v_interp attrN`
/// reads, its SPI export slot, and its interpolation/packing flags; `kind` 6 = a user input
/// (0x11 seen once, for a system value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsAttr {
    pub kind: u8,
    pub register: u8,
    /// Second ISG1 register packed into channels 2..3 (`r[5]` when `is_packed_f16()` and `r[5] != r[1]`).
    pub hi_register: Option<u8>,
    pub mask: u8,
    /// SPI export slot (`r[6]`; drops below `register` after any preceding 2-in-1 `float16` pair).
    pub spi_slot: u8,
    /// FSSM interpolation/type flags (`r[7]`: 1 flat f32, 2 linear f32, 9 flat f16, 10 linear f16, 26 packed linear f16).
    pub flags: u8,
    pub flat: bool,
}

impl PsAttr {
    /// Attribute carries `float16` (`component_type == 6`) data (`r[7] & 0x08 != 0`: `9`, `10`, `26`).
    pub const fn is_fp16(&self) -> bool {
        self.flags & 0x08 != 0
    }
    /// Attribute packs `2 × f16` per 32-bit channel (`r[7] & 0x10 != 0`: `26`).
    pub const fn is_packed_f16(&self) -> bool {
        self.flags & 0x10 != 0
    }
}

/// The PS input table of an FSSM: SPI_PS_INPUT_ENA and, per `v_interp attrN`, the register(s) it
/// reads. 32 records of 8 bytes at +0x130 (+ the sub-version shift):
/// `(kind, lo_reg, mask, attr_idx, 0, hi_reg_or_lo_or_0, spi_slot, flags)`; then the record count
/// (+0x100) and SPI_PS_INPUT_ENA (+0x110).
/// `flags` (`r[7]`): `1` flat f32, `2` linear f32, `9` flat unpacked f16, `10` linear unpacked f16,
/// `26` linear packed `2 × f16` (with optional paired `hi_reg = r[5]` in channels 2..3, causing
/// subsequent `spi_slot` (`r[6]`) values to drop below `lo_reg` (`r[1]`)).
pub fn ps_input_table(fssm: &[u8]) -> Option<(u32, Vec<PsAttr>)> {
    let base = 0x130 + fssm_shift(fssm)?;
    let rd = |o: usize| fssm.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (n, ena) = (rd(base + 0x100)? as usize, rd(base + 0x110)?);
    if n > 32 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let r = fssm.get(base + 8 * k..base + 8 * k + 8)?;
        let packed_f16 = r[7] & 0x10 != 0;
        if r[3] as usize != k
            || r[4] != 0
            || r[1] >= 32
            || r[6] >= 32
            || !matches!(r[7], 1 | 2 | 9 | 10 | 26)
            || (!packed_f16 && r[5] != 0)
        {
            return None;
        }
        let hi_register = (packed_f16 && r[5] != 0 && r[5] != r[1]).then_some(r[5]);
        out.push(PsAttr {
            kind: r[0],
            register: r[1],
            hi_register,
            mask: r[2],
            spi_slot: r[6],
            flags: r[7],
            flat: r[7] & 1 != 0,
        });
    }
    Some((ena, out))
}

/// Fill in `hi_register` for packed `float16` PS attributes whose FSSM `r[5]` equals `r[1]`
/// (for example when two ISG1 elements share `lo_reg`, or when a non-contiguous `component_type == 6`
/// register is paired across intervening `f32` registers). Mirrors `vs_output_table`'s sorted
/// `unlisted_f16` pool pairing.
pub fn resolve_ps_packed_f16_pairs(attrs: &mut [PsAttr], inputs: &[SigElement]) {
    let mut listed: BTreeSet<u32> = BTreeSet::new();
    for a in attrs.iter() {
        listed.insert(a.register as u32);
        if let Some(hi) = a.hi_register {
            listed.insert(hi as u32);
        }
    }
    let mut unlisted_f16: BTreeSet<u32> = BTreeSet::new();
    for e in ranked(inputs, false) {
        if e.component_type == 6 && !listed.contains(&e.register) {
            unlisted_f16.insert(e.register);
        }
    }
    if unlisted_f16.is_empty() {
        return;
    }
    let mut pool: Vec<u32> = attrs
        .iter()
        .filter(|a| a.is_packed_f16() && a.hi_register.is_none())
        .map(|a| a.register as u32)
        .chain(unlisted_f16.iter().copied())
        .collect();
    pool.sort_unstable();
    pool.dedup();
    for a in attrs.iter_mut() {
        if a.is_packed_f16() && a.hi_register.is_none() {
            if let Some(idx) = pool.iter().position(|&r| r == a.register as u32) {
                if let Some(&next) = pool.get(idx + 1) {
                    if unlisted_f16.contains(&next) && next <= u8::MAX as u32 {
                        a.hi_register = Some(next as u8);
                    }
                }
            }
        }
    }
}

/// The VS/MS output table of an FSSM: per `exp param N`, the OSG1 register(s) it writes and their
/// `float16` packing mode. 32 records of 6 bytes at +0x1D4 (+ the sub-version shift):
/// `(kind, lo_reg, param_idx, r3, 0, mode)` followed by the record count at +0xC0.
/// `mode` (`r[5]`): `0` = raw 32-bit (`r3 == 0`), `1` = unpacked f16 (`r3 == 0`), `3` = packed
/// `2 × f16` per VGPR (`r3 == lo_reg`, optionally pairing the next unlisted `component_type == 6`
/// OSG1 register into `vsrc2..vsrc3`).
pub fn vs_output_table(fssm: &[u8], outputs: &[SigElement]) -> Option<Vec<OutputParam>> {
    let base = 0x1D4 + fssm_shift(fssm)?;
    let n = fssm.get(base + 0xC0..base + 0xC4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))? as usize;
    if n > 32 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let r = fssm.get(base + 6 * k..base + 6 * k + 6)?;
        if r[2] as usize != k || r[4] != 0 {
            return None;
        }
        let packing = match (r[3], r[5]) {
            (0, 0) => ParamPacking::Raw32,
            (0, 1) => ParamPacking::UnpackedF16,
            (r3, 3) if r3 == r[1] => ParamPacking::PackedF16,
            _ => return None,
        };
        out.push(OutputParam { register: r[1] as u32, hi_register: None, packing });
    }
    let listed: BTreeSet<u32> = out.iter().map(|p| p.register).collect();
    let mut unlisted_f16: BTreeSet<u32> = BTreeSet::new();
    for e in ranked(outputs, false) {
        if e.component_type == 6 && !listed.contains(&e.register) {
            unlisted_f16.insert(e.register);
        }
    }
    if !unlisted_f16.is_empty() {
        let mut pool: Vec<u32> = out
            .iter()
            .filter(|p| p.packing == ParamPacking::PackedF16)
            .map(|p| p.register)
            .chain(unlisted_f16.iter().copied())
            .collect();
        pool.sort_unstable();
        pool.dedup();
        for p in &mut out {
            if p.packing == ParamPacking::PackedF16 {
                if let Some(idx) = pool.iter().position(|&r| r == p.register) {
                    if let Some(&next) = pool.get(idx + 1) {
                        if unlisted_f16.contains(&next) {
                            p.hi_register = Some(next);
                        }
                    }
                }
            }
        }
    }
    Some(out)
}

/// One-shot telemetry per unique PS blob whenever its FSSM input table has shifted SPI slots
/// (`r[6] != r[1]`) or `float16` (`r[7] & 0x08 != 0`) inputs.
fn log_ps_input_table_packing(blob: &[u8], attrs: &[PsAttr]) {
    let shifted = attrs.iter().filter(|a| a.spi_slot != a.register).count();
    let max_shift = attrs.iter().map(|a| a.register.saturating_sub(a.spi_slot)).max().unwrap_or(0);
    let packed_f16 = attrs.iter().filter(|a| a.is_packed_f16()).count();
    let unpacked_f16 = attrs.iter().filter(|a| a.is_fp16() && !a.is_packed_f16()).count();
    if shifted == 0 && packed_f16 == 0 && unpacked_f16 == 0 {
        return;
    }
    let hash = super::shader::fnv64(blob);
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<u64>>> = std::sync::OnceLock::new();
    let inserted = SEEN
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(hash);
    if !inserted {
        return;
    }
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static SHIFTED_PS: AtomicUsize = AtomicUsize::new(0);
    static PACKED_F16_PS: AtomicUsize = AtomicUsize::new(0);
    static UNPACKED_F16_PS: AtomicUsize = AtomicUsize::new(0);
    let n_shifted = if shifted > 0 { SHIFTED_PS.fetch_add(1, Relaxed) + 1 } else { SHIFTED_PS.load(Relaxed) };
    let n_packed = if packed_f16 > 0 { PACKED_F16_PS.fetch_add(1, Relaxed) + 1 } else { PACKED_F16_PS.load(Relaxed) };
    let n_unpacked = if unpacked_f16 > 0 { UNPACKED_F16_PS.fetch_add(1, Relaxed) + 1 } else { UNPACKED_F16_PS.load(Relaxed) };
    crate::xlog_info!(
        "[GFX-AUDIT] ps input table ({hash:016x}): shifted={shifted} (max_shift={max_shift}), packed_f16={packed_f16}, unpacked_f16={unpacked_f16} (totals: shifted_ps={n_shifted}, packed_f16_ps={n_packed}, unpacked_f16_ps={n_unpacked})"
    );
}

/// The register `v_interp attr` reads: the console's table, else the attr-th distinct register.
pub fn ps_attribute_register(ps: &PsInterface, attr: usize) -> Option<u32> {
    match &ps.attrs {
        Some(t) => t.get(attr).map(|a| a.register as u32),
        None => param_registers(&ps.inputs, false).get(attr).copied(),
    }
}

/// The place in `ranked(inputs, false)` (the PC input struct's a0, a1 …) to read channel `chan`
/// of attribute `attr` from: an element at its register (the one declaring `chan`, if any).
pub fn ps_attribute_slot(ps: &PsInterface, attr: usize, chan: usize) -> Option<usize> {
    let r = ps_attribute_register(ps, attr)?;
    let all = ranked(&ps.inputs, false);
    all.iter().position(|e| e.register == r && e.mask >> chan & 1 == 1).or_else(|| all.iter().position(|e| e.register == r))
}

/// Resolve a `v_interp_p*_f16` read `(attr, chan, high)` to `(input_slot, component)` in
/// `ranked(&ps.inputs, false)`.
///
/// For packed `float16` attributes (`PsAttr::is_packed_f16()`, or fallback without FSSM table
/// when `chan < 2` and either `high != 0` or the register is declared `component_type == 6`):
/// - `chan < 2` maps to `lo_reg`, component `2 * chan + high` (`.x/.y/.z/.w`);
/// - `chan >= 2` maps to `hi_reg`, component `2 * (chan - 2) + high` (`.x/.y/.z/.w`).
/// Unpacked attributes (`r[7] == 10` scalar f16, or uncompressed f32/int inputs read via
/// `v_interp_p2_f16` with `high == 0`) map directly to `lo_reg`, component `chan`.
pub fn ps_interp_f16_target(ps: &PsInterface, attr: usize, chan: usize, high: usize) -> Option<(usize, usize)> {
    let info = ps.attrs.as_deref().and_then(|t| t.get(attr).copied());
    let packed = match info {
        Some(a) => a.is_packed_f16(),
        None => {
            let r = ps_attribute_register(ps, attr)?;
            let is_ct6 = ranked(&ps.inputs, false).iter().any(|e| e.register == r && e.component_type == 6);
            chan < 2 && (high != 0 || is_ct6)
        }
    };
    let (reg, comp) = if packed {
        if chan < 2 {
            (ps_attribute_register(ps, attr)?, 2 * chan + high)
        } else {
            let hi = match info?.hi_register {
                Some(hi) => hi as u32,
                None => {
                    let mut resolved = ps.attrs.as_deref()?.to_vec();
                    resolve_ps_packed_f16_pairs(&mut resolved, &ps.inputs);
                    resolved.get(attr)?.hi_register? as u32
                }
            };
            (hi, 2 * (chan - 2) + high)
        }
    } else {
        (ps_attribute_register(ps, attr)?, chan)
    };
    let all = ranked(&ps.inputs, false);
    let slot = all
        .iter()
        .position(|e| e.register == reg && (e.mask >> comp & 1) == 1)
        .or_else(|| all.iter().position(|e| e.register == reg))?;
    Some((slot, comp))
}

/// Whether `v_interp_mov_f32` on `attr` (`slot`) carries an unpacked `float16` value (`r[7] == 9`
/// in the FSSM table, or `component_type == 6` when no FSSM table is present).
pub fn ps_mov_is_fp16(ps: &PsInterface, attr: usize, slot: usize) -> bool {
    match ps.attrs.as_deref().and_then(|t| t.get(attr)) {
        Some(a) => a.is_fp16(),
        None => ranked(&ps.inputs, false).get(slot).is_some_and(|e| e.component_type == 6),
    }
}

/// The attribute the input at `slot` of `ranked(inputs, false)` belongs to (None: not read).
pub fn ps_slot_attribute(ps: &PsInterface, slot: usize) -> Option<usize> {
    let e = ranked(&ps.inputs, false).get(slot).copied()?;
    let r = e.register;
    match &ps.attrs {
        Some(t) => t
            .iter()
            .position(|a| a.register as u32 == r && (a.mask & e.mask) != 0)
            .or_else(|| t.iter().position(|a| a.register as u32 == r || a.hi_register.is_some_and(|hi| hi as u32 == r))),
        None => param_registers(&ps.inputs, false).iter().position(|&x| x == r),
    }
}

/// Resolve `exp param N` for a VS or MS using its FSSM output table (or register-order fallback).
pub fn output_param(outputs: &[SigElement], params: Option<&[OutputParam]>, n: usize) -> Option<OutputParam> {
    match params {
        Some(t) => t.get(n).copied(),
        None => param_registers(outputs, true).get(n).copied().map(OutputParam::raw32),
    }
}

/// The register `exp param N` of a VS writes: the console's table, else the N-th distinct one.
pub fn vs_param_register(vs: &VsInterface, n: usize) -> Option<u32> {
    output_param(&vs.outputs, vs.params.as_deref(), n).map(|p| p.register)
}

/// Hardware order and VGPR sizes of the PS inputs enabled in SPI_PS_INPUT_ENA (bit → size):
/// persp sample/center/centroid (2), pull model (3), linear sample/center/centroid (2),
/// line stipple, pos x/y/z/w, front face, ancillary, sample coverage, pos fixed (1 each).
pub const PS_INPUT_SIZES: [u64; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

/// First VGPR of PS input `bit` (None if not enabled).
pub fn ps_input_vgpr(ena: u32, bit: u32) -> Option<u64> {
    if ena >> bit & 1 == 0 {
        return None;
    }
    Some((0..bit).filter(|b| ena >> b & 1 == 1).map(|b| PS_INPUT_SIZES[b as usize]).sum())
}

/// Interface of a console program from its container (None: not a VS/PS we can drive).
pub fn interface(blob: &[u8], sh: &super::xbox::XboxShader, f: &super::xbox::Fssm) -> Option<Mode> {
    let (inputs, outputs) = super::dxbc::signatures(blob);
    let hw = f.stages.first()?.hw;
    match (sh.stage.as_str(), hw) {
        ("VS", 4) => {
            let params = vs_output_table(&f.data, &outputs);
            Some(Mode::Vertex(VsInterface { inputs, outputs, attr_base: 4, params }))
        }
        ("PS", 5) => {
            let (ena, attrs) = match ps_input_table(&f.data) {
                Some((ena, mut t)) => {
                    resolve_ps_packed_f16_pairs(&mut t, &inputs);
                    log_ps_input_table_packing(blob, &t);
                    (ena, Some(t))
                }
                None => (f.data.get(0x248..0x24C).map(|b| u32::from_le_bytes(b.try_into().unwrap()))?, None),
            };
            Some(Mode::Pixel(PsInterface { inputs, outputs, input_ena: ena, attrs }))
        }
        // ES variant of a VS (before a GS) and the GS itself, each translatable on its own
        ("VS", 2) => Some(Mode::Geometry(GsInterface { es_inputs: inputs, es_outputs: outputs, max_vertex_count: 1, ..Default::default() })),
        ("GS", 3) => {
            let p = super::dxbc::psv(blob)?;
            Some(Mode::Geometry(GsInterface { outputs, max_vertex_count: p.gs_max_vertex_count.max(1) as u32, gs_start: Some(0), ..Default::default() }))
        }
        ("CS", 6) => Some(Mode::Compute(CsInterface::from_descriptor(&f.data, f.stages.first()?.offset)?)),
        ("MS", 7) => {
            let p = super::dxbc::psv(blob)?;
            let threads = p.numthreads.map(|t| t[0] * t[1].max(1) * t[2].max(1)).filter(|&t| t > 0).unwrap_or(128);
            if p.ms_topology != 2 {
                return None; // lines / points: not yet
            }
            let params = vs_output_table(&f.data, &outputs);
            Some(Mode::Mesh(MsInterface {
                outputs,
                threads,
                max_vertices: (p.ms_max_vertices as u32).clamp(1, 256),
                max_primitives: (p.ms_max_primitives as u32).clamp(1, 256),
                params,
            }))
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub mode: Mode,
    /// wave64 (64-bit EXEC/VCC) or wave32 program
    pub wave64: bool,
    /// kernel mode only: 64 forces `[WaveSize(64)]` for a wave32 program, which then runs as
    /// two independent halves – the wave-size independent form VS/PS always get (tests)
    pub hw_wave: u32,
    /// the GPU runs only 32-lane waves (`D3D12_FEATURE_DATA_D3D12_OPTIONS1::WaveLaneCountMax`
    /// < 64, e.g. NVIDIA): each console wave of a wave64 kernel / compute / mesh / geometry
    /// program runs as two hardware wave32 halves that exchange masks and lane values through
    /// groupshared memory (`docs/wave64-on-wave32.md`). For a wave64 VS / PS (wave size picked
    /// by the driver) it means the GPU *can* run 32-lane waves (`pso::graphics_wave32`, also
    /// RDNA): the program gets the values of lanes 32..63 it reads where a 32-lane wave lacks
    /// them (`upper_lanes`). No effect on wave32 programs.
    pub split_wave64: bool,
    /// first register (space 1) of the program's static samplers (another stage of the same
    /// pipeline may come first)
    pub static_sampler_base: u32,
    /// 4 GiB memory windows the program may address (`gpu::uma`): 1 = `mem` only (the HLSL is
    /// then exactly the single-window form); 2..4 add `mem1`.. (u3..) and pick the window of
    /// every access from the high address bits
    pub mem_windows: u32,
    /// with `mem_windows` > 1: reach window k through descriptor `MEM_HEAP_BASE + k` of the
    /// shader-visible heap (a raw UAV of the window, `ResourceDescriptorHeap`) – one access per
    /// site instead of a `switch` over the root UAVs `mem`, `mem1`.., which inlines every
    /// access once per window (HANDOFF: twice the DXC + driver time with 4 windows)
    pub heap_windows: bool,
    /// structured control flow when the program allows it (false, or `UCL_RECOMP_NO_STRUCTURED`:
    /// always the guarded block chain)
    pub structured: bool,
    /// constant data the console compiler put in the code region after the program
    /// (`xbox::Fssm::rodata`): (address from the program's start, dwords). The program finds
    /// it with `s_getpc_b64` and reads it with `s_load` / `global_load`; the title's memory does
    /// not hold the code, so a load at a code address in one of these ranges takes the dwords
    /// from the shader (`CODE_ADDRESS_HI`)
    pub rodata: Vec<(u32, Vec<u32>)>,
    /// force the console-sized form used when an indirect dispatch cannot scale GPU arguments
    pub no_remap: bool,
    /// Pixel shader only: bitmask of render targets 0..8 whose PSO format has 32-bit per-channel
    /// components (`R32*`, `R32G32*`, `R32G32B32*`, `R32G32B32A32*`).
    pub ps_rt32_mask: u8,
    /// Pixel shader only: emit `#142 SetQuadSampleMaskX` (`io[122..=123]`) quad-cell discard &
    /// coverage masking. Default `false` preserves hardware Early-Z on full-mask draws.
    pub ps_quad_sample_mask: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { mode: Mode::Kernel, wave64: true, hw_wave: 0, split_wave64: false, static_sampler_base: 0, mem_windows: 1, heap_windows: false, structured: true, rodata: Vec::new(), no_remap: false, ps_rt32_mask: 0, ps_quad_sample_mask: false }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Translation {
    pub hlsl: String,
    /// instructions we cannot translate yet (mnemonic → count); the HLSL still compiles,
    /// these become comments
    pub unsupported: BTreeMap<String, usize>,
    /// "mnemonic: reason" → count
    pub unsupported_why: BTreeMap<String, usize>,
    /// instructions without an effect in this model (waits, prefetch, mode changes…)
    pub ignored: BTreeMap<String, usize>,
    pub instructions: usize,
    pub blocks: usize,
    /// static samplers the program samples with (S# built from constants in its code – the
    /// console root signature's static samplers): (S#, comparison), register
    /// `static_sampler_base + i` in space 1
    pub static_samplers: Vec<([u32; 4], bool)>,
    /// `(hardware groups per console group, scaled dimension)` for wave-local split-wave64 compute
    pub dispatch_remap: Option<(u32, u32)>,
}

impl Translation {
    pub fn complete(&self) -> bool {
        self.unsupported.is_empty()
    }
}

struct Ctx<'a> {
    insts: &'a [Decoded],
    starts: &'a BTreeSet<u64>,
    leaders: &'a [u64],
    loops: &'a [(u64, u64)],
    /// every branch: (address of the branch, target)
    edges: &'a [(u64, u64)],
    /// geometry mode: the ES's unresolved s_setpc ends the ES (into the GS, or the end), so no
    /// structured stretch may run across it, in any wave form
    geometry: bool,
    /// geometry mode: the GS's first instruction, entered from the ES's s_setpc (an edge
    /// `edges` does not hold), so no structured stretch may start before it and run across it
    gs_entry: Option<u64>,
    /// `structurable_to` results: (lo, hi, exit) → targets leaving the range
    memo: std::cell::RefCell<std::collections::HashMap<MemoKey, Option<BTreeSet<u64>>>>,
}

/// How a block ends (from its last instruction).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Term {
    Next,
    Cond(u64),
    Jump(u64),
    End,
    /// s_setpc and other terminators the structured form does not handle
    Other,
}

/// The instructions in [start, end) (`insts` is in address order: a binary search, not a scan –
/// retail programs have tens of thousands of instructions and blocks).
fn insts_in<'a>(c: &Ctx<'a>, start: u64, end: u64) -> &'a [Decoded] {
    let a = c.insts.partition_point(|d| d.pc < start);
    let b = c.insts.partition_point(|d| d.pc < end);
    &c.insts[a..b.max(a)]
}

fn block_end(c: &Ctx, i: usize) -> u64 {
    c.leaders.get(i + 1).copied().unwrap_or(u64::MAX)
}

fn term(c: &Ctx, start: u64, end: u64) -> Term {
    let Some(d) = insts_in(c, start, end).last() else { return Term::Next };
    match (rdna2::branch_target(d), d.inst.name) {
        (Some(t), n) if n.starts_with("S_CBRANCH") => Term::Cond(t),
        (Some(t), "S_BRANCH" | "S_SETPC_B64") => Term::Jump(t),
        (Some(_), _) => Term::Other,
        (None, "S_ENDPGM") => Term::End,
        (None, _) if d.inst.flags & rdna2::F_TERMINATOR != 0 => Term::Other,
        _ => Term::Next,
    }
}

/// `UCL_RECOMP_WHY`: print why a program stays on the guarded block chain.
fn why(_at: u64, msg: &str) {
    if std::env::var_os("UCL_RECOMP_WHY").is_some() {
        eprintln!("unstructured: {msg}");
    }
}

/// (lo, hi, exit, nest, the loops around it, targets entering the range)
type MemoKey = (u64, u64, Option<u64>, usize, Conts, Vec<u64>);

/// The loops around a level, by their heads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Conts {
    /// the innermost one: a jump back to it is `continue`
    inner: Option<u64>,
    /// the ones around that: a jump back to one sets its flag (`skip_flag` of the head), which
    /// leaves the loops inside it and is `continue` there
    outer: Vec<u64>,
}

impl Conts {
    /// Inside a loop with head `head` (None: one that is not continued by a jump to its head).
    fn enter(&self, head: Option<u64>) -> Conts {
        Conts { inner: head, outer: self.outer.iter().copied().chain(self.inner).collect() }
    }
    /// A backward target that an enclosing loop's level takes care of.
    fn heads(&self, t: u64) -> bool {
        self.inner == Some(t) || self.outer.contains(&t)
    }
}

/// At the top of every emitted loop: a lane's loop iterations are capped (`ucl_budget`, in
/// the prelude: 65 536; in a compute program each entry of a loop besides, by the dispatch's
/// size: `Em::loop_guard`, `dispatch_loop_budget`) – console code that loops on what UCL passed it wrong (an address, a
/// count) must not keep the PC GPU busy for minutes (a process with such work in flight cannot
/// even be terminated). Once the budget is spent every loop
/// leaves at its next iteration and the program runs to its end.
const LOOP_GUARD: &str = "if (ucl_budget == 0u) break; ucl_budget--;";

/// The passes all the lanes of one compute dispatch may run together in one entry of a loop
/// before the loop is ended (`Em::loop_guard`). 65 536 passes a lane keep a small dispatch
/// busy for a moment and a large one for far longer than Windows waits for the GPU (2 s, then
/// the device is removed): a retail program of 4 x 4 x 4 threads given a loop count that never
/// comes, dispatched as 16 x 16 x 16 groups on an RTX 3060 Ti, measured 0.47 ms a pass – 31 s
/// for 65 536 of them, 0.5 s for the 1024 a lane that this many passes in all leave it.
pub const DISPATCH_LOOP_PASSES: u64 = 1 << 28;
/// The passes of one entry of a loop a lane has however large its dispatch is: a working
/// program's loop is not cut short because many threads run it.
pub const DISPATCH_LOOP_PASSES_MIN: u32 = 1024;

/// What a compute dispatch of `groups` thread groups puts into `IO_LOOP_BUDGET`: its share of
/// `DISPATCH_LOOP_PASSES` for one group. The program divides it by its threads per group
/// (between `DISPATCH_LOOP_PASSES_MIN` and 65 536 a lane); never 0, which means "not known".
pub fn dispatch_loop_budget(groups: [u32; 3]) -> u32 {
    let n: u64 = groups.iter().map(|&g| g.max(1) as u64).product();
    (DISPATCH_LOOP_PASSES / n).clamp(1, u32::MAX as u64) as u32
}

/// Structured code longer than this many bytes per byte of program falls back to the `pc` form.
/// Each guard of the structured form lists every pending skip flag, so it grows with the
/// square of the flags: one retail program made 455 B per byte (148 MB, 14 MB as `pc` blocks),
/// the next largest 61 (#1307).
const STRUCTURED_BYTES_PER_CODE_BYTE: usize = 128;

/// The loops the translator emits: ranges spanned by backward jumps (far jumps included),
/// partly overlapping ones merged until they nest, sorted. `x64_masks` uses them for the
/// exits through `LOOP_GUARD`.
pub(super) fn loop_ranges(insts: &[Decoded]) -> Vec<(u64, u64)> {
    let mut loops: Vec<(u64, u64)> = Vec::new();
    for d in insts {
        if let Some(t) = rdna2::branch_target(d) {
            if t <= d.pc {
                loops.push((t, d.pc + d.len as u64));
            }
        }
    }
    loop {
        let mut merged = false;
        'scan: for i in 0..loops.len() {
            for j in 0..loops.len() {
                let (a, b) = (loops[i], loops[j]);
                if i != j && a.0 < b.0 && b.0 < a.1 && a.1 < b.1 {
                    loops[i] = (a.0, b.1);
                    loops.remove(j);
                    merged = true;
                    break 'scan;
                }
            }
        }
        if !merged {
            break;
        }
    }
    loops.sort();
    loops.dedup();
    loops
}

/// `loop_ranges` for structured code: of two partly overlapping ranges the later one stays, as a
/// loop inside their union (the back edge of the earlier one then leaves it: `Conts::outer`).
fn nested_loop_ranges(insts: &[Decoded]) -> Vec<(u64, u64)> {
    let mut loops: Vec<(u64, u64)> =
        insts.iter().filter_map(|d| rdna2::branch_target(d).filter(|&t| t <= d.pc).map(|t| (t, d.pc + d.len as u64))).collect();
    loop {
        let overlap = loops.iter().enumerate().find_map(|(i, a)| loops.iter().find(|b| a.0 < b.0 && b.0 < a.1 && a.1 < b.1).map(|b| (i, b.1)));
        match overlap {
            Some((i, end)) => loops[i].1 = end,
            None => break,
        }
    }
    loops.sort();
    loops.dedup();
    loops
}

/// Target of an s_endpgm before the end of the program: "skip to the end".
const END: u64 = u64::MAX;
/// "Target" of a jump back to the head of the innermost loop: `continue`.
const CONT: u64 = u64::MAX - 1;
/// Deepest if / loop nesting of structured code: deeper conditional jumps become skip flags
/// (flat). Pixel shaders check for "no live lane left" after every discard and jump to one
/// shared exit – as ifs that would nest hundreds deep (the translator's recursion and DXC's
/// run out of stack).
const MAX_NEST: usize = 24;

/// Flag of a forward jump out of nested structured code: set at the jump, every level skips
/// its following code while it is set, cleared where its target starts.
fn skip_flag(t: u64) -> String {
    if t == END {
        "ucl_skip_end".into()
    } else {
        format!("ucl_skip_{t:x}")
    }
}

/// One item of a structured level.
#[derive(Clone, Copy, Debug)]
enum Item {
    /// loop [a, b) whose last block (`latch`) branches back to a – `latch` = b: it does not, the
    /// loop is only continued from inside and its end leaves it; `entry`: entered by a jump
    /// to this point inside (the rotated form `for (;;) { [entry, latch) latch [a, entry) }`)
    Loop { a: u64, b: u64, latch: u64, entry: Option<u64> },
    /// `if (!cond) { [end, t) } [else { [t, u) }]` after the block [start, end)
    If { start: u64, end: u64, t: u64, u: Option<u64> },
    /// a plain block; `raise`: the forward target it jumps to past the code that follows
    /// (conditional / unconditional branch, s_endpgm before the end → END)
    Block { start: u64, end: u64, raise: Option<u64> },
}

impl Item {
    fn range(&self) -> (u64, u64) {
        match *self {
            Item::Loop { a, b, .. } => (a, b),
            Item::If { start, t, u, .. } => (start, u.unwrap_or(t)),
            Item::Block { start, end, .. } => (start, end),
        }
    }
}

/// The item starting at leader `i` of a level [lo, hi) and the index after it (`exit`: the
/// jump ending an if branch over its else branch; `pending`: forward targets of earlier jumps
/// at this level – no if may swallow one, a conditional jump past it becomes a skip flag).
/// Err: a shape the structured form cannot express (backward jumps other than loop latches,
/// s_setpc …).
fn item_at(c: &Ctx, i: usize, lo: u64, hi: u64, exit: Option<u64>, nest: usize, cont: &Conts, pending: &BTreeSet<u64>) -> Result<(Item, usize), String> {
    let start = c.leaders[i];
    let end = block_end(c, i);
    let next = |x: u64| c.leaders.partition_point(|&l| l < x);
    let inside = |a: u64, b: u64| pending.iter().any(|&p| p > a && p < b);
    // a jump from here to `t` enters a loop that starts in between: no if (its range would cut the
    // loop) but a skip flag, which the loop's first iteration starts under (`enter_loop`)
    let into_loop = |t: u64| c.loops.iter().any(|&(a, b)| a >= end && a < t && t < b);
    // (a range that is exactly a loop – e.g. the body of an if – is that loop; of several with
    // this head the longest, the others' back edges are `continue` in it)
    if let Some(&(a, b)) = c.loops.iter().filter(|&&(a, b)| a == start && b <= hi && cont.inner != Some(a)).max_by_key(|l| l.1) {
        let last = next(b) - 1;
        let mut latch = c.leaders[last];
        if !matches!(term(c, latch, b), Term::Cond(t) | Term::Jump(t) if t == a) {
            latch = b;
        }
        return Ok((Item::Loop { a, b, latch, entry: None }, next(b)));
    }
    let last_pc = c.insts.last().map_or(0, |d| d.pc);
    let item = match term(c, start, end) {
        Term::Next => Item::Block { start, end, raise: None },
        // back to the head of the innermost loop: continue
        Term::Cond(t) | Term::Jump(t) if Some(t) == cont.inner => Item::Block { start, end, raise: Some(CONT) },
        // back to the head of a loop around that: its flag
        Term::Cond(t) | Term::Jump(t) if cont.outer.contains(&t) => Item::Block { start, end, raise: Some(t) },
        // a jump into the loop that starts right after: the rotated form (the jump itself is
        // the loop entry, emitted as nothing)
        Term::Jump(u) if rotated_loop(c, start, end, u, lo, hi).is_some() => Item::Block { start, end, raise: None },
        Term::Cond(t) if nest < MAX_NEST && t >= end && t <= hi && (t == hi || c.leaders.binary_search(&t).is_ok()) && !inside(start, t) && !into_loop(t) => {
            // if / else only when both branches are structured on their own, the if branch
            // does not jump into the else branch and no earlier jump lands in it; otherwise a
            // plain if (the else branch then runs under the skip flag of the jump over it)
            let u = else_end(c, end, t, hi).filter(|&u| !inside(start, u) && !into_loop(u) && else_ok(c, end, t, u, nest, cont));
            return Ok((Item::If { start, end, t, u }, next(u.unwrap_or(t))));
        }
        // past the level, or over a target an earlier jump waits for: a skip flag
        Term::Cond(t) if t > end => Item::Block { start, end, raise: Some(t) },
        Term::Jump(u) if Some(u) == exit && end == hi => Item::Block { start, end, raise: None },
        Term::Jump(u) if u >= end => Item::Block { start, end, raise: Some(u) },
        // the last block of the program: the natural end
        Term::End if end == u64::MAX || last_pc < end => Item::Block { start, end, raise: None },
        Term::End => Item::Block { start, end, raise: Some(END) },
        other => return Err(format!("block {start:#x}..{end:#x} in {lo:#x}..{hi:#x}: {other:?}")),
    };
    Ok((item, i + 1))
}

/// The rotated loop entered by the jump ending block `i` (see `rotated_loop`).
fn rotated_after(c: &Ctx, i: usize, lo: u64, hi: u64) -> Option<Item> {
    let (start, end) = (c.leaders[i], block_end(c, i));
    let Term::Jump(u) = term(c, start, end) else { return None };
    let (a, b, latch) = rotated_loop(c, start, end, u, lo, hi)?;
    Some(Item::Loop { a, b, latch, entry: Some(u) })
}

/// A loop [a, b) starting at `end` (the block [start, end) ends with `s_branch u` into it),
/// entered only by that jump: (a, b, latch).
fn rotated_loop(c: &Ctx, start: u64, end: u64, u: u64, lo: u64, hi: u64) -> Option<(u64, u64, u64)> {
    // the loop starts right after the jump, past s_nop padding (dead code, not emitted)
    let padding = |a: u64| insts_in(c, end, a).iter().all(|d| d.inst.name == "S_NOP");
    let &(a, b) = c.loops.iter().find(|&&(a, b)| a >= end && u > a && u < b && b <= hi && (a, b) != (lo, hi) && padding(a))?;
    if c.edges.iter().any(|&(_, dst)| dst >= end && dst < a) {
        return None;
    }
    c.leaders.binary_search(&u).ok()?;
    let last = c.leaders.partition_point(|&l| l < b) - 1;
    let latch = c.leaders[last];
    if u > latch || !matches!(term(c, latch, b), Term::Cond(t) | Term::Jump(t) if t == a) {
        return None;
    }
    let outside_in = c.edges.iter().any(|&(src, dst)| dst >= a && dst < b && (src < a || src >= b) && !(dst == u && src >= start && src < end));
    (!outside_in).then_some((a, b, latch))
}

/// `if (!c) { [end, t) } else { [t, u) }` holds: both branches structured, the if branch does
/// not jump into the else branch.
fn else_ok(c: &Ctx, end: u64, t: u64, u: u64, nest: usize, cont: &Conts) -> bool {
    let none = BTreeSet::new();
    match structurable_to(c, end, t, Some(u), nest + 1, cont, &none) {
        Some(r) if !r.iter().any(|&x| x >= t && x < u) => structurable_to(c, t, u, None, nest + 1, cont, &none).is_some(),
        _ => false,
    }
}

/// Can [lo, hi) be emitted as structured code (no `pc` guards)? Linear blocks, forward
/// conditional skips, if / else, loops whose only way back is a (conditional or not) branch
/// at their end, and
/// forward jumps out of nested code (loop breaks, jumps past a join, s_endpgm before the end)
/// whose target starts an item of an enclosing level. Some(targets that leave the range).
fn structurable(c: &Ctx, lo: u64, hi: u64) -> Option<BTreeSet<u64>> {
    structurable_to(c, lo, hi, None, 0, &Conts::default(), &BTreeSet::new())
}

/// The else branch of `if (cond) { [then_lo, t) } else { [t, u) }`: the last block of the
/// then branch ends with `s_branch u`, u past t and inside `hi`.
fn else_end(c: &Ctx, then_lo: u64, t: u64, hi: u64) -> Option<u64> {
    let last = c.leaders.partition_point(|&l| l < t).checked_sub(1)?;
    let lb = c.leaders[last];
    if lb < then_lo {
        return None;
    }
    match term(c, lb, t) {
        Term::Jump(u) if u > t && u <= hi && (u == hi || c.leaders.binary_search(&u).is_ok()) => Some(u),
        _ => None,
    }
}

/// `cont`: the loops around the range; `incoming`: forward
/// targets of jumps from before the range that land inside it (a loop entered in its middle:
/// the code before them runs under their skip flags, i.e. from the second iteration on).
fn structurable_to(c: &Ctx, lo: u64, hi: u64, exit: Option<u64>, nest: usize, cont: &Conts, incoming: &BTreeSet<u64>) -> Option<BTreeSet<u64>> {
    let key = (lo, hi, exit, nest.min(MAX_NEST), cont.clone(), incoming.iter().copied().collect::<Vec<_>>());
    if let Some(r) = c.memo.borrow().get(&key) {
        return r.clone();
    }
    let r = structurable_uncached(c, lo, hi, exit, nest, cont, incoming);
    c.memo.borrow_mut().insert(key, r.clone());
    r
}

/// Targets of `pending` strictly inside loop [a, b): they enter it (taken out of `pending`).
fn enter_loop(pending: &mut BTreeSet<u64>, a: u64, b: u64) -> BTreeSet<u64> {
    let inner: BTreeSet<u64> = pending.range(a + 1..b).copied().collect();
    for t in &inner {
        pending.remove(t);
    }
    inner
}

fn structurable_uncached(c: &Ctx, lo: u64, hi: u64, exit: Option<u64>, nest: usize, cont: &Conts, incoming: &BTreeSet<u64>) -> Option<BTreeSet<u64>> {
    let mut pending: BTreeSet<u64> = incoming.clone();
    let mut i = c.leaders.partition_point(|&l| l < lo);
    let mut queued: Option<Item> = None;
    while queued.is_some() || (i < c.leaders.len() && c.leaders[i] < hi) {
        let it = match queued.take() {
            Some(q) => q,
            None => {
                pending.remove(&c.leaders[i]);
                match item_at(c, i, lo, hi, exit, nest, cont, &pending) {
                    Ok((it, n)) => {
                        queued = rotated_after(c, i, lo, hi);
                        i = if let Some(Item::Loop { b, .. }) = queued { c.leaders.partition_point(|&l| l < b) } else { n };
                        it
                    }
                    Err(e) => {
                        why(lo, &e);
                        return None;
                    }
                }
            }
        };
        let (s, e) = it.range();
        pending.remove(&s);
        let inner = match it {
            Item::Loop { a, b, entry: None, .. } => enter_loop(&mut pending, a, b),
            _ => BTreeSet::new(),
        };
        if let Some(t) = pending.iter().find(|&&t| t > s && t < e) {
            why(s, &format!("branch to {t:#x} inside {s:#x}..{e:#x}"));
            return None;
        }
        let none = BTreeSet::new();
        let raised: BTreeSet<u64> = match it {
            Item::Loop { a, latch, entry: None, .. } => {
                let mut r = structurable_to(c, a, latch, None, nest + 1, &cont.enter(Some(a)), &inner)?;
                if latch != e {
                    r.remove(&latch);
                }
                r.remove(&a);
                r
            }
            Item::Loop { a, latch, entry: Some(u), .. } => {
                // the head [a, u) runs at the end of an iteration and may only fall into u
                if structurable_to(c, a, u, None, nest + 1, &cont.enter(None), &none)?.iter().any(|&t| t != u) {
                    why(a, &format!("rotated loop {a:#x}: the head exits elsewhere than {u:#x}"));
                    return None;
                }
                let mut r = structurable_to(c, u, latch, None, nest + 1, &cont.enter(None), &none)?;
                r.remove(&latch);
                r
            }
            Item::If { end, t, u, .. } => {
                let mut r = structurable_to(c, end, t, u, nest + 1, cont, &none)?;
                if let Some(u) = u {
                    if r.contains(&t) {
                        why(t, &format!("branch from the if to the start of the else {t:#x}"));
                        return None;
                    }
                    r.extend(structurable_to(c, t, u, None, nest + 1, cont, &none)?);
                }
                r
            }
            Item::Block { raise: Some(CONT), .. } => BTreeSet::new(),
            Item::Block { raise, .. } => raise.into_iter().collect(),
        };
        if let Some(t) = raised.iter().find(|&&t| t < e && !cont.heads(t)) {
            why(s, &format!("backward/inward branch to {t:#x} from {s:#x}..{e:#x}"));
            return None;
        }
        pending.extend(raised);
    }
    Some(pending)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReductionScope {
    Half32,
    Whole64,
}

#[derive(Clone, Copy)]
pub(crate) struct Reduction {
    pub seed: u64,
    pub accum: u64,
    pub op: &'static str,
    pub scope: ReductionScope,
}

/// The compiler's whole-wave reductions in vertex and pixel shaders.
#[derive(Default)]
pub struct Reductions {
    /// pc of a `v_cndmask` that starts one → the VGPR it writes
    pub(crate) seeds: std::collections::BTreeMap<u64, u64>,
    /// pc of the `v_readlane` that ends one → its reduction
    pub(crate) reads: std::collections::BTreeMap<u64, Reduction>,
}

/// The reductions the console's compiler makes over the lanes of a graphics wave:
/// `s_or_saveexec_b32 s, -1` (every lane runs, launched or not), `v_cndmask v, identity, value,
/// mask`, three DPP8 steps (within 2, 4 and 8 lanes), a DPP row mirror, `v_permlanex16 w, v`, one more
/// step and `v_readlane s, v, 0`. Wave64 adds a read of lane 32 and one last combine before that
/// read. Nothing else is in between and the sequence is all in one basic block.
pub(crate) fn graphics_reductions(insts: &[Decoded], leaders: &std::collections::BTreeSet<u64>, wave64: bool) -> Reductions {
    let op_of = |d: &Decoded| match d.inst.name {
        "V_OR_B32" => Some(("or", 128)),
        "V_MAX_U32" => Some(("max", 128)),
        "V_AND_B32" => Some(("and", 193)),
        "V_MIN_U32" => Some(("min", 193)),
        _ => None,
    };
    let f = |d: &Decoded, n: &str| rdna2::field_value(d.enc, &d.words, n);
    let ext = |d: &Decoded, n: &str| emit::ext_encoding(d).and_then(|e| rdna2::field_value(e, &d.words, n));
    let unmodified = |d: &Decoded| {
        ["ABS", "NEG", "CLAMP", "OMOD", "OP_SEL", "SRC0_ABS", "SRC0_NEG", "SRC1_ABS", "SRC1_NEG"]
            .iter()
            .all(|n| f(d, n).or_else(|| ext(d, n)).unwrap_or(0) == 0)
    };
    // (the steps' waits and nops are not part of it)
    let idle = |d: &Decoded| matches!(d.inst.name, "S_NOP" | "S_WAITCNT" | "V_NOP" | "S_WAITCNT_DEPCTR" | "S_INST_PREFETCH");
    // step k takes its value from the other half of the 2^(k+1) lanes a lane is in (all lanes of a
    // half hold the same by then, so any of them will do)
    let other_half = |k: usize, n: u64, sel: Option<u64>| sel.is_some_and(|s| s >> (k + 1) == n >> (k + 1) && (s ^ n) >> k & 1 == 1);
    let mut out = Reductions::default();
    for (i, seed) in insts.iter().enumerate() {
        if seed.inst.name != "V_CNDMASK_B32" || seed.variant != rdna2::Variant::Plain || !unmodified(seed) {
            continue;
        }
        // the every-lane section it is in, with no other EXEC write before the end
        let opener = if wave64 { "S_OR_SAVEEXEC_B64" } else { "S_OR_SAVEEXEC_B32" };
        let Some(open) = insts[..i].iter().rev().take(6).position(|d| d.inst.name == opener && f(d, "SSRC0") == Some(193)) else { continue };
        let open = i - 1 - open;
        // In a wave64 reduction the select mask is the old EXEC, optionally narrowed further.
        // Proving that makes every never-launched lane's seed the identity.
        if wave64 {
            let (Some(saved), Some(mask)) = (f(&insts[open], "SDST"), f(seed, "SRC2")) else { continue };
            let Some(narrow) = (open + 1..i).rev().find(|&j| !idle(&insts[j])) else { continue };
            let narrow_inst = &insts[narrow];
            if narrow_inst.inst.name != "S_AND_B64"
                || f(narrow_inst, "SDST") != Some(mask)
                || ![f(narrow_inst, "SSRC0"), f(narrow_inst, "SSRC1")].contains(&Some(saved))
            {
                continue;
            }
            let overwrites = |d: &Decoded, pair: u64| rdna2::sgpr_uses(d).1.iter().any(|&s| s == pair || s == pair + 1);
            if insts[open + 1..narrow].iter().any(|d| overwrites(d, saved))
                || insts[narrow + 1..i].iter().any(|d| overwrites(d, mask))
            {
                continue;
            }
        }
        let n = if wave64 { 9 } else { 7 };
        let steps: Vec<&Decoded> = insts[i + 1..].iter().filter(|d| !idle(d)).take(n).collect();
        if steps.len() != n {
            continue;
        }
        let (a, b, c, mirror, cross, last) = (steps[0], steps[1], steps[2], steps[3], steps[4], steps[5]);
        let Some((op, identity)) = op_of(a) else { continue };
        let (_, w) = rdna2::vgpr_uses(seed);
        let [v] = w[..] else { continue };
        if f(seed, "SRC0") != Some(identity) {
            continue;
        }
        let same = |d: &Decoded, variant: rdna2::Variant| {
            let (r, w) = rdna2::vgpr_uses(d);
            op_of(d).map(|o| o.0) == Some(op)
                && d.variant == variant
                && unmodified(d)
                && w == vec![v]
                && r.contains(&v)
        };
        let reads_only_v = |d: &Decoded| {
            let r = rdna2::vgpr_uses(d).0;
            !r.is_empty() && r.iter().all(|&x| x == v)
        };
        let dpp8 = [a, b, c]
            .iter()
            .enumerate()
            .all(|(k, d)| same(d, rdna2::Variant::Dpp8) && reads_only_v(d) && (0..8).all(|n| other_half(k, n, ext(d, &format!("LANE_SEL_{n}")))));
        let (cr, cw) = rdna2::vgpr_uses(cross);
        let (lr, _) = rdna2::vgpr_uses(last);
        let crossed = cross.inst.name == "V_PERMLANEX16_B32"
            && unmodified(cross)
            && cr == vec![v]
            && cw.len() == 1
            && cw[0] != v
            && f(cross, "SRC1") == Some(128)
            && f(cross, "SRC2") == Some(128);
        let last_exact = crossed && same(last, rdna2::Variant::Plain) && lr.len() == 2 && lr.contains(&v) && lr.contains(&cw[0]);
        if !dpp8
            || !same(mirror, rdna2::Variant::Dpp16)
            || !reads_only_v(mirror)
            || ext(mirror, "DPP_CTRL") != Some(0x140)
            || ext(mirror, "ROW_MASK") != Some(0xf)
            || ext(mirror, "BANK_MASK") != Some(0xf)
            || ext(mirror, "BOUND_CTRL").unwrap_or(0) != 0
            || ext(mirror, "FI").unwrap_or(0) != 0
            || !crossed
            || !last_exact
        {
            continue;
        }
        let read = if wave64 {
            let (upper, whole, read) = (steps[6], steps[7], steps[8]);
            let (r, _) = rdna2::vgpr_uses(upper);
            let Some(bridge) = f(upper, "VDST") else { continue };
            if upper.inst.name != "V_READLANE_B32"
                || !unmodified(upper)
                || r != vec![v]
                || f(upper, "SRC1") != Some(160)
                || !same(whole, rdna2::Variant::Plain)
                || !reads_only_v(whole)
                || f(whole, "SRC0") != Some(bridge)
            {
                continue;
            }
            read
        } else {
            steps[6]
        };
        let (r, _) = rdna2::vgpr_uses(read);
        if read.inst.name != "V_READLANE_B32" || !unmodified(read) || r != vec![v] || f(read, "SRC1") != Some(128) {
            continue;
        }
        // one basic block, and EXEC kept all ones from the section's start
        let end = insts.iter().position(|d| d.pc == read.pc).unwrap_or(i);
        let inside = &insts[open + 1..=end];
        let straight = inside.iter().all(|d| !leaders.contains(&d.pc) && d.inst.flags & rdna2::F_TERMINATOR == 0 && rdna2::branch_target(d).is_none());
        let exec = inside.iter().any(|d| {
            d.inst.name.contains("SAVEEXEC")
                || d.inst.name.contains("WREXEC")
                || d.inst.name.starts_with("V_CMPX")
                || rdna2::sgpr_uses(d).1.iter().any(|&s| (126..=127).contains(&s))
        });
        if !straight || exec {
            continue;
        }
        out.seeds.insert(seed.pc, v);
        out.reads.insert(
            read.pc,
            Reduction { seed: seed.pc, accum: v, op, scope: if wave64 { ReductionScope::Whole64 } else { ReductionScope::Half32 } },
        );
    }
    out
}

/// The instructions of block [start, end) at `depth`; the flow of the last one.
fn emit_block(c: &Ctx, em: &mut emit::Em, body: &mut String, start: u64, end: u64, depth: usize, blocks: &mut usize) -> emit::Flow {
    em.indent = depth;
    let flow = em.emit_insts(insts_in(c, start, end), end);
    body.push_str(&em.take());
    *blocks += 1;
    flow
}

/// Emit a range `structurable` accepted; returns the jump targets that leave it (their flags
/// are set; `flags` collects every flag for the declarations).
#[allow(clippy::too_many_arguments)]
fn emit_structured(
    c: &Ctx,
    em: &mut emit::Em,
    body: &mut String,
    lo: u64,
    hi: u64,
    exit: Option<u64>,
    nest: usize,
    cont: &Conts,
    incoming: &BTreeSet<u64>,
    depth: usize,
    blocks: &mut usize,
    flags: &mut BTreeSet<u64>,
) -> BTreeSet<u64> {
    let pad = "    ".repeat(depth);
    let mut pending: BTreeSet<u64> = incoming.clone();
    let none = BTreeSet::new();
    // flags of the open `if (!(skip …)) {` around the following items
    let mut guard: Option<BTreeSet<u64>> = None;
    let mut i = c.leaders.partition_point(|&l| l < lo);
    let mut queued: Option<Item> = None;
    while queued.is_some() || (i < c.leaders.len() && c.leaders[i] < hi) {
        let resolved = queued.is_none() && pending.remove(&c.leaders[i]);
        let it = match queued.take() {
            Some(q) => q,
            None => {
                let Ok((it, n)) = item_at(c, i, lo, hi, exit, nest, cont, &pending) else { break };
                queued = rotated_after(c, i, lo, hi);
                i = if let Some(Item::Loop { b, .. }) = queued { c.leaders.partition_point(|&l| l < b) } else { n };
                it
            }
        };
        let (s, _) = it.range();
        // targets inside a loop enter it: not a guard around the loop
        let inner = match it {
            Item::Loop { a, b, entry: None, .. } => enter_loop(&mut pending, a, b),
            _ => BTreeSet::new(),
        };
        if guard.as_ref() != Some(&pending).filter(|p| !p.is_empty()) {
            if guard.take().is_some() {
                body.push_str(&format!("{pad}}}\n"));
            }
            if !pending.is_empty() {
                let cond: Vec<String> = pending.iter().map(|&t| skip_flag(t)).collect();
                body.push_str(&format!("{pad}if (!({})) {{\n", cond.join(" || ")));
                guard = Some(pending.clone());
            }
        }
        let d = depth + guard.is_some() as usize;
        let ipad = "    ".repeat(d);
        if resolved {
            body.push_str(&format!("{ipad}{} = false;\n", skip_flag(s)));
        }
        let raised: BTreeSet<u64> = match it {
            Item::Loop { a, b, latch, entry } => {
                let (before, guard) = em.loop_guard();
                if !before.is_empty() {
                    body.push_str(&format!("{ipad}{before}\n"));
                }
                body.push_str(&format!("{ipad}[loop] for (;;) {{\n{ipad}    {guard}\n"));
                let (lcont, lin) = if entry.is_none() { (cont.enter(Some(a)), &inner) } else { (cont.enter(None), &none) };
                let mut r = emit_structured(c, em, body, entry.unwrap_or(a), latch, None, nest + 1, &lcont, lin, d + 1, blocks, flags);
                for &t in &r {
                    if t == latch && latch != b {
                        body.push_str(&format!("{ipad}    {} = false;\n", skip_flag(t)));
                    } else if t == a {
                        // `continue` from a loop inside this one
                        body.push_str(&format!("{ipad}    if ({0}) {{ {0} = false; continue; }}\n", skip_flag(t)));
                    } else {
                        body.push_str(&format!("{ipad}    if ({}) break;\n", skip_flag(t)));
                    }
                }
                if latch != b {
                    r.remove(&latch);
                }
                r.remove(&a);
                let latched = if latch == b { emit::Flow::Next } else { emit_block(c, em, body, latch, b, d + 1, blocks) };
                match latched {
                    emit::Flow::Cond(cond, _) => body.push_str(&format!("{ipad}    if (!({cond})) break;\n")),
                    // unconditional back edge: the loop is left through the skip flags' breaks
                    emit::Flow::Jump(_) | emit::Flow::JumpExpr(_) => {}
                    _ => body.push_str(&format!("{ipad}    break;\n")),
                }
                if let Some(u) = entry {
                    // rotated: the head after the latch, falling into the next iteration
                    for t in emit_structured(c, em, body, a, u, None, nest + 1, &cont.enter(None), &none, d + 1, blocks, flags) {
                        body.push_str(&format!("{ipad}    {} = false;\n", skip_flag(t)));
                    }
                }
                body.push_str(&format!("{ipad}}}\n"));
                r
            }
            Item::If { start, end, t, u } => {
                let cond = match emit_block(c, em, body, start, end, d, blocks) {
                    emit::Flow::Cond(cond, _) => cond,
                    _ => "false".into(),
                };
                body.push_str(&format!("{ipad}if (!({cond})) {{\n"));
                let mut r = emit_structured(c, em, body, end, t, u, nest + 1, cont, &none, d + 1, blocks, flags);
                if let Some(u) = u {
                    body.push_str(&format!("{ipad}}} else {{\n"));
                    r.extend(emit_structured(c, em, body, t, u, None, nest + 1, cont, &none, d + 1, blocks, flags));
                }
                body.push_str(&format!("{ipad}}}\n"));
                r
            }
            Item::Block { start, end, raise } => {
                let flow = emit_block(c, em, body, start, end, d, blocks);
                match raise {
                    None => BTreeSet::new(),
                    Some(CONT) => {
                        match flow {
                            emit::Flow::Cond(cond, _) => body.push_str(&format!("{ipad}if ({cond}) continue;\n")),
                            _ => body.push_str(&format!("{ipad}continue;\n")),
                        }
                        BTreeSet::new()
                    }
                    Some(t) => {
                        flags.insert(t);
                        match flow {
                            emit::Flow::Cond(cond, _) => body.push_str(&format!("{ipad}if ({cond}) {} = true;\n", skip_flag(t))),
                            _ => body.push_str(&format!("{ipad}{} = true;\n", skip_flag(t))),
                        }
                        BTreeSet::from([t])
                    }
                }
            }
        };
        // a flag this item may set that the open guard has tested already: what follows tests it again
        if guard.is_some() && raised.iter().any(|t| pending.contains(t)) {
            body.push_str(&format!("{pad}}}
"));
            guard = None;
        }
        pending.extend(raised);
    }
    if guard.is_some() {
        body.push_str(&format!("{pad}}}\n"));
    }
    pending
}

/// The longest range [start, x) (x ≤ hi) entered only at `start`, left only by falling into
/// x, that `structurable` accepts – emitted as plain structured code under one `pc` guard.
fn structured_span(c: &Ctx, i: usize, hi: u64) -> Option<u64> {
    let start = c.leaders[i];
    // candidate ends: block boundaries where every forward branch from inside is resolved
    let mut ends = Vec::new();
    let mut reach = start;
    let mut j = i;
    while j < c.leaders.len() && c.leaders[j] < hi {
        let (s, e) = (c.leaders[j], block_end(c, j));
        if j > i && c.gs_entry == Some(s) {
            break;
        }
        if c.geometry && insts_in(c, s, e).last().is_some_and(|d| d.inst.name == "S_SETPC_B64" && d.far_target.is_none()) {
            break;
        }
        match term(c, s, e) {
            Term::End | Term::Other => break,
            Term::Cond(t) | Term::Jump(t) if t > s => reach = reach.max(t),
            Term::Cond(t) | Term::Jump(t) if t < start => break,
            _ => {}
        }
        let x = e.min(hi);
        if reach <= x && x > block_end(c, i) {
            ends.push(x);
        }
        j += 1;
    }
    // entered only at start: no branch from outside lands strictly inside
    let entered_inside = |x: u64| c.edges.iter().any(|&(src, dst)| dst > start && dst < x && (src < start || src >= x));
    ends.iter().rev().take(64).copied().find(|&x| !entered_inside(x) && structurable_to(c, start, x, None, 0, &Conts::default(), &BTreeSet::new()).is_some_and(|r| r.iter().all(|&t| t == x)))
}

/// Emit the blocks starting in [lo, hi) at nesting `depth`; loop ranges become `while`.
fn emit_range(c: &Ctx, em: &mut emit::Em, body: &mut String, lo: u64, hi: u64, depth: usize, blocks: &mut usize, flags: &mut BTreeSet<u64>) {
    let pad = "    ".repeat(depth);
    let mut i = c.leaders.partition_point(|&l| l < lo);
    while i < c.leaders.len() && c.leaders[i] < hi {
        let start = c.leaders[i];
        let inner = c.loops.iter().filter(|&&(a, b)| a == start && b <= hi && (a, b) != (lo, hi)).max_by_key(|x| x.1).copied();
        if let Some((a, b)) = inner {
            let (before, guard) = em.loop_guard();
            if !before.is_empty() {
                body.push_str(&format!("{pad}{before}\n"));
            }
            body.push_str(&format!("{pad}[loop] while (pc >= {a}u && pc < {b}u) {{\n{pad}    {guard}\n"));
            emit_range(c, em, body, a, b, depth + 1, blocks, flags);
            body.push_str(&format!("{pad}}}\n"));
            i = c.leaders.partition_point(|&l| l < b);
            continue;
        }
        // a single-entry, single-exit stretch: structured code under one guard
        if let Some(x) = structured_span(c, i, hi) {
            body.push_str(&format!("{pad}if (pc == {start}u) {{\n"));
            for t in emit_structured(c, em, body, start, x, None, 0, &Conts::default(), &BTreeSet::new(), depth + 1, blocks, flags) {
                body.push_str(&format!("{pad}    {} = false;\n", skip_flag(t)));
            }
            let next = if x == u64::MAX || !c.starts.contains(&x) { "0xFFFFFFFFu".to_string() } else { format!("{x}u") };
            body.push_str(&format!("{pad}    pc = {next};\n{pad}}}\n"));
            i = c.leaders.partition_point(|&l| l < x);
            continue;
        }
        let end = c.leaders.get(i + 1).copied().unwrap_or(u64::MAX);
        body.push_str(&format!("{pad}if (pc == {start}u) {{\n"));
        em.indent = depth + 1;
        let flow = em.emit_insts(insts_in(c, start, end), end);
        body.push_str(&em.take());
        let fallthrough = if end == u64::MAX || !c.starts.contains(&end) { "0xFFFFFFFFu".to_string() } else { format!("{end}u") };
        let tail = match flow {
            emit::Flow::Next => format!("pc = {fallthrough};"),
            emit::Flow::Jump(t) => format!("pc = {t}u;"),
            emit::Flow::JumpExpr(e) => format!("pc = {e};"),
            emit::Flow::Cond(cond, t) => format!("pc = ({cond}) ? {t}u : {fallthrough};"),
            emit::Flow::End => "pc = 0xFFFFFFFFu;".to_string(),
        };
        body.push_str(&format!("{pad}    {tail}\n{pad}}}\n"));
        *blocks += 1;
        i += 1;
    }
}

/// Cross-lane reads of a wave64 program that are still wrong when the GPU runs it in waves of
/// 32 lanes (VS / PS: the driver picks the wave size), by kind: reads of a lane ≥ 32 – or of a
/// lane chosen at run time – whose value `upper_lanes` cannot follow. The form for 32-lane
/// GPUs (`Options::split_wave64`) resolves the others. A wave32 program in 64-lane waves is
/// handled (the halves act as separate waves).
pub fn wave_hazards(code: &[u8]) -> BTreeSet<&'static str> {
    wave_lane_reads(code).0
}

/// `wave_hazards` and the kinds of reads `upper_lanes` resolves.
pub fn wave_lane_reads(code: &[u8]) -> (BTreeSet<&'static str>, BTreeSet<&'static str>) {
    let mut insts = Vec::new();
    let mut off = 0;
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else { break };
        off += d.len;
        insts.push(d);
    }
    rdna2::resolve_far_jumps(&mut insts);
    let a = upper_lanes::analyze(&insts);
    (a.hazards(&insts), a.resolved())
}

/// Operations that cannot be split into two independent native wave32 halves while
/// preserving one logical wave64. The split form (`Options::split_wave64`) exchanges masks
/// and lane values between the halves and needs no such list; a program without any of these
/// could run as two independent halves without exchanges (a possible fast path).
pub fn geometry_wave32_hazards(code: &[u8]) -> BTreeSet<&'static str> {
    let mut out = BTreeSet::new();
    let mut mask_regs = BTreeSet::from([106u64, 107, 126, 127]); // VCC and EXEC
    let mut mask_scc = false;
    let mut off = 0;
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else { break };
        off += d.len;
        let n = d.inst.name;
        let (reads, writes) = rdna2::sgpr_uses(&d);
        let reads_mask = reads.iter().any(|r| mask_regs.contains(r));
        // a v_cmp result is a mask too, also in an SGPR pair (VOP3)
        if (reads_mask && n.ends_with("_B64")) || n.starts_with("V_CMP") {
            mask_regs.extend(writes.iter().copied());
        }
        if (n.starts_with("S_CMP") || n.starts_with("S_CMPK")) && !reads_mask {
            mask_scc = false;
        }
        if reads_mask
            && matches!(
                n,
                "S_AND_B64"
                    | "S_OR_B64"
                    | "S_XOR_B64"
                    | "S_ANDN2_B64"
                    | "S_ORN2_B64"
                    | "S_NAND_B64"
                    | "S_NOR_B64"
                    | "S_XNOR_B64"
            )
        {
            mask_scc = true;
        }
        if mask_scc && matches!(n, "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1") {
            out.insert("branch on a half-local scalar condition");
        }
        if matches!(
            n,
            "V_READLANE_B32"
                | "V_WRITELANE_B32"
                | "V_READFIRSTLANE_B32"
                | "V_PERMLANE16_B32"
                | "V_PERMLANEX16_B32"
                | "DS_BPERMUTE_B32"
                | "DS_PERMUTE_B32"
                | "DS_SWIZZLE_B32"
        ) || d.enc.name.contains("DPP")
        {
            out.insert("cross-half lane exchange");
        }
        if matches!(n, "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" | "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ") {
            out.insert("branch on a whole-wave mask");
        }
        if matches!(n, "S_BCNT0_I32_B64" | "S_BCNT1_I32_B64" | "S_FF1_I32_B64" | "S_FLBIT_I32_B64" | "S_FLBIT_I32_I64") {
            out.insert("whole-wave mask reduction");
        }
        // one 32-bit word of a mask: a half sees its own lanes in its own word only
        if reads_mask && matches!(n, "S_BCNT0_I32_B32" | "S_BCNT1_I32_B32" | "S_FF1_I32_B32" | "S_FLBIT_I32_B32") {
            out.insert("whole-wave mask reduction");
        }
        // v_mbcnt over a mask: lanes 32..63 also count the active lanes of 0..31, which the
        // high half does not have (the lane-index idiom, a constant SRC0, is fine)
        if n.starts_with("V_MBCNT") && !matches!(rdna2::field_value(d.enc, &d.words, "SRC0"), Some(128..=208 | 240..=248 | 255)) {
            out.insert("prefix count over a whole-wave mask");
        }
        if matches!(n, "S_CMP_EQ_U64" | "S_CMP_LG_U64" | "S_BITCMP0_B64" | "S_BITCMP1_B64") {
            out.insert("scalar condition from a whole-wave mask");
        }
    }
    let report = mesh_wave::analyze(code);
    if !report.mask_scc_branches.is_empty() {
        out.insert("branch on a half-local scalar condition");
    }
    if report.undecoded_at.is_some() {
        out.insert("incomplete geometry program decode");
    }
    if !report.invalid_branch_targets.is_empty() {
        out.insert("invalid geometry branch target");
    }
    out
}

/// Translate a complete ES+GS program; `split_wave64`: for a GPU with 32-lane waves only.
/// `mem_windows`: the title's memory windows (`pso::mem_windows`), as for VS / PS / CS.
pub fn translate_geometry(code: &[u8], interface: GsInterface, split_wave64: bool, mem_windows: u32) -> Result<Translation, String> {
    translate(code, &Options { mode: Mode::Geometry(interface), wave64: true, split_wave64, mem_windows, ..Default::default() })
}

/// Translate an NGG mesh program; `split_wave64`: for a GPU with 32-lane waves only;
/// `mem_windows`: the title's memory windows (`pso::mem_windows`), as for VS / PS / CS – with
/// one, a program reading title memory above the first window read the wrong memory.
pub fn translate_mesh(code: &[u8], ms: MsInterface, wave64: bool, split_wave64: bool, mem_windows: u32) -> Result<Translation, String> {
    translate(code, &Options { mode: Mode::Mesh(ms), wave64, split_wave64, mem_windows, ..Default::default() })
}

/// Wave size of an FSSM's program: wave32 when its header says so (`Fssm::wave32`), else by
/// the code. A wave32 program that never writes EXEC has nothing in its code to tell, and
/// `detect_wave64` takes it for wave64: its cross-lane reads (`v_readfirstlane`, `v_readlane`,
/// permutes) then span 64 threads instead of 32.
pub fn fssm_wave64(f: &super::xbox::Fssm, code: &[u8]) -> bool {
    !f.wave32() && detect_wave64(code)
}

/// Wave size the program was compiled for: 64-bit EXEC/VCC writes mean wave64.
pub fn detect_wave64(code: &[u8]) -> bool {
    let mut off = 0;
    let (mut w64, mut w32) = (0, 0);
    while off + 4 <= code.len() {
        let Ok(d) = rdna2::decode(&code[off..], off as u64) else { break };
        let n = d.inst.name;
        if n.ends_with("_SAVEEXEC_B64") || n.ends_with("_WREXEC_B64") || n.starts_with("V_CMPX") {
            w64 += n.ends_with("_B64") as i32;
        }
        if n.ends_with("_SAVEEXEC_B32") || n.ends_with("_WREXEC_B32") {
            w32 += 1;
        }
        // s_mov_b64 exec / s_and_b64 exec …: SDST 126
        if let Some(sd) = rdna2::field_value(d.enc, &d.words, "SDST") {
            if sd == 126 && n.ends_with("_B64") {
                w64 += 1;
            }
            if sd == 126 && n.ends_with("_B32") {
                w32 += 1;
            }
        }
        off += d.len;
    }
    !(w32 > 0 && w64 == 0)
}

/// Value of a scalar constant source operand (inline constant or literal), if it is one.
fn scalar_constant(d: &Decoded, code: u64) -> Option<u32> {
    Some(match code {
        128..=192 => (code - 128) as u32,
        193..=208 => (-((code - 192) as i32)) as u32,
        240..=247 => [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][(code - 240) as usize].to_bits(),
        248 => 0x3E22_F983, // 1 / (2π)
        255 => d.literal?,
        _ => return None,
    })
}

#[cfg(test)]
std::thread_local! {
    static TEST_COMPUTE_FOLLOW_SAMPLERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestComputeFollowSamplersGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestComputeFollowSamplersGuard {
    fn drop(&mut self) {
        TEST_COMPUTE_FOLLOW_SAMPLERS.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_compute_follow_samplers_for_test(on: bool) -> TestComputeFollowSamplersGuard {
    let prev = TEST_COMPUTE_FOLLOW_SAMPLERS.with(|c| c.replace(Some(on)));
    TestComputeFollowSamplersGuard { prev }
}

#[cfg(test)]
pub(crate) fn compute_follow_samplers_test_override() -> Option<bool> {
    TEST_COMPUTE_FOLLOW_SAMPLERS.with(|c| c.get())
}

/// Whether Compute and Mesh shaders propagate compile-time constant `S#` descriptors across
/// basic-block boundaries in [`constant_samplers`].
/// Opt-in (`UCL_COMPUTE_FOLLOW_SAMPLERS=1`/`true`/`on` enables; default off).
pub(crate) fn compute_follow_samplers_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_COMPUTE_FOLLOW_SAMPLERS.with(|c| c.get()) {
        return v;
    }
    emit::parse_opt_in_flag(std::env::var("UCL_COMPUTE_FOLLOW_SAMPLERS").ok().as_deref())
}

/// True for MIMG instructions that actually consume an `S#` sampler descriptor (`SSAMP`).
fn is_mimg_sampling_op(d: &Decoded) -> bool {
    d.enc.name == "ENC_MIMG"
        && (d.inst.name.starts_with("IMAGE_SAMPLE")
            || d.inst.name.starts_with("IMAGE_GATHER4")
            || d.inst.name == "IMAGE_GET_LOD")
}

/// True when `S#` word 3 can be represented as a compile-time static sampler: no runtime
/// sampler-heap index in `BORDER_COLOR_PTR[11:0]` and no custom border-color table (`type == 3`).
fn is_static_sampler_word3(w3: u32) -> bool {
    (w3 & 0xFFF) == 0 && (w3 >> 30) != 3
}

/// S# built from constants in the code – how the console compiler places the static
/// samplers of a root signature: for each MIMG sampling/gather/`get_lod` instruction whose
/// four sampler SGPRs hold valid static `S#` constants on every path that reaches it, those words.
///
/// The constants are followed through the program's branches when `follow` is true (the compiler
/// sets an S# before a loop or an `if` and samples inside it): a register is a constant at a
/// block's start when every block that leads there leaves it with the same one. A program with
/// any call, PC swap, exception return, or branch whose target is not statically known falls
/// back safely to block-local analysis.
pub(crate) fn constant_samplers(insts: &[Decoded], leaders: &BTreeSet<u64>, follow: bool) -> BTreeMap<u64, [u32; 4]> {
    type Known = std::collections::HashMap<u64, u32>;
    // one block's instructions on `known`; the S# of its MIMG sampling instructions into `out`
    fn run(block: &[Decoded], known: &mut Known, mut out: Option<&mut BTreeMap<u64, [u32; 4]>>) {
        for d in block {
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n);
            if is_mimg_sampling_op(d) {
                if let (Some(out), Some(s)) = (out.as_deref_mut(), f("SSAMP").map(|v| v * rdna2::register_scale("SSAMP"))) {
                    if let (Some(&a), Some(&b), Some(&c), Some(&e)) =
                        (known.get(&s), known.get(&(s + 1)), known.get(&(s + 2)), known.get(&(s + 3)))
                    {
                        if is_static_sampler_word3(e) {
                            out.insert(d.pc, [a, b, c, e]);
                        }
                    }
                }
            }
            if matches!(
                d.inst.name,
                "S_MOVRELD_B32"
                    | "S_MOVRELD_B64"
                    | "S_MOVRELSD_2_B32"
                    | "S_CALL_B64"
                    | "S_SWAPPC_B64"
                    | "S_RFE_B64"
                    | "S_RFE_RESTORE_B64"
            ) {
                known.clear();
                continue;
            }
            let val32 = |c: u64, known: &Known| -> Option<u32> {
                match c {
                    0..=105 => known.get(&c).copied(),
                    125 => Some(0),
                    _ => scalar_constant(d, c),
                }
            };
            let set: Vec<(u64, u32)> = match d.inst.name {
                "S_MOV_B32" => f("SDST")
                    .zip(f("SSRC0").and_then(|c| val32(c, known)))
                    .map(|(r, v)| vec![(r, v)])
                    .unwrap_or_default(),
                "S_MOVK_I32" => f("SDST").zip(f("SIMM16")).map(|(r, v)| vec![(r, v as u16 as i16 as i32 as u32)]).unwrap_or_default(),
                // a constant with only high bits set, as the compiler writes it: `s_brev_b32 s66, 40`
                "S_BREV_B32" => f("SDST")
                    .zip(f("SSRC0").and_then(|c| val32(c, known)))
                    .map(|(r, v)| vec![(r, v.reverse_bits())])
                    .unwrap_or_default(),
                // 64-bit moves (matches `dxil::lower::Lw::code64(..., f64 = false)`)
                "S_MOV_B64" => match (f("SDST"), f("SSRC0")) {
                    (Some(r), Some(c)) if c < 106 => {
                        let mut copied = Vec::with_capacity(2);
                        if let Some(&lo) = known.get(&c) {
                            copied.push((r, lo));
                        }
                        if c + 1 < 106 {
                            if let Some(&hi) = known.get(&(c + 1)) {
                                copied.push((r + 1, hi));
                            }
                        }
                        copied
                    }
                    (Some(r), Some(125)) => vec![(r, 0), (r + 1, 0)],
                    (Some(r), Some(c @ 128..=208)) => {
                        let v = scalar_constant(d, c).unwrap() as i32 as i64;
                        vec![(r, v as u32), (r + 1, (v >> 32) as u32)]
                    }
                    // 32-bit literal is zero-extended into the 64-bit pair (matching `code64(..., false)`)
                    (Some(r), Some(255)) => d.literal.map(|v| vec![(r, v), (r + 1, 0)]).unwrap_or_default(),
                    _ => Vec::new(),
                },
                // a run of set bits: `s_bfm_b32 s17, 12, 12` is 0x00fff000
                "S_BFM_B32" => match (
                    f("SDST"),
                    f("SSRC0").and_then(|c| val32(c, known)),
                    f("SSRC1").and_then(|c| val32(c, known)),
                ) {
                    (Some(r), Some(a), Some(b)) => vec![(r, ((1u32 << (a & 31)) - 1) << (b & 31))],
                    _ => Vec::new(),
                },
                _ => Vec::new(),
            };
            for w in rdna2::sgpr_uses(d).1 {
                known.remove(&w);
            }
            // SDWA VOPC can write an explicit SGPR (or SGPR pair in wave64) via the extension
            // dword, which `rdna2::sgpr_uses` does not inspect.
            if d.variant == rdna2::Variant::Sdwa && d.enc.name == "ENC_VOPC" {
                if let Some(&ext) = d.words.get(1) {
                    if (ext >> 15) & 1 != 0 {
                        let r = ((ext >> 8) & 0x7f) as u64;
                        known.remove(&r);
                        known.remove(&(r + 1));
                    }
                }
            }
            // Defensive clear for lane-to-SGPR reads whose destination is in `VDST`.
            if matches!(d.inst.name, "V_READFIRSTLANE_B32" | "V_READLANE_B32") {
                if let Some(r) = f("VDST").or_else(|| f("SDST")) {
                    known.remove(&r);
                }
            }
            for (r, v) in set {
                if r < 106 {
                    known.insert(r, v);
                }
            }
        }
    }
    // Build a complete leader set so blocks can never merge across an unsplit branch target or
    // post-branch/terminator/call fallthrough even if a caller passes an incomplete `leaders` set.
    let mut all_leaders: BTreeSet<u64> = leaders.clone();
    if let Some(first) = insts.first() {
        all_leaders.insert(first.pc);
    }
    for (i, d) in insts.iter().enumerate() {
        if let Some(t) = rdna2::branch_target(d) {
            all_leaders.insert(t);
            if let Some(next_inst) = insts.get(i + 1) {
                all_leaders.insert(next_inst.pc);
            }
        } else if d.inst.flags & (rdna2::F_TERMINATOR | rdna2::F_BRANCH | rdna2::F_INDIRECT) != 0
            || matches!(
                d.inst.name,
                "S_ENDPGM"
                    | "S_ENDPGM_SAVED"
                    | "S_ENDPGM_ORDERED_PS_DONE"
                    | "S_CALL_B64"
                    | "S_SWAPPC_B64"
                    | "S_SETPC_B64"
                    | "S_RFE_B64"
                    | "S_RFE_RESTORE_B64"
            )
        {
            if let Some(next_inst) = insts.get(i + 1) {
                all_leaders.insert(next_inst.pc);
            }
        }
    }
    // the blocks, in address order
    let mut starts: Vec<usize> = insts
        .iter()
        .enumerate()
        .filter(|(i, d)| *i == 0 || all_leaders.contains(&d.pc))
        .map(|(i, _)| i)
        .collect();
    starts.push(insts.len());
    let blocks: Vec<&[Decoded]> = starts.windows(2).map(|w| &insts[w[0]..w[1]]).filter(|b| !b.is_empty()).collect();
    let at: std::collections::HashMap<u64, usize> = blocks.iter().enumerate().map(|(k, b)| (b[0].pc, k)).collect();
    // where each block goes on; None: somewhere that is not known (or an unmodeled call/swap/rfe)
    let next: Option<Vec<Vec<usize>>> = blocks
        .iter()
        .enumerate()
        .map(|(k, b)| {
            if b.iter().any(|inst| {
                matches!(
                    inst.inst.name,
                    "S_CALL_B64" | "S_SWAPPC_B64" | "S_RFE_B64" | "S_RFE_RESTORE_B64" | "S_TRAP"
                ) || ((inst.inst.name == "S_SETPC_B64" || inst.inst.flags & rdna2::F_INDIRECT != 0)
                    && rdna2::branch_target(inst).is_none())
            }) {
                return None;
            }
            let d = b.last().unwrap();
            let after = (k + 1 < blocks.len()).then_some(k + 1);
            Some(match (rdna2::branch_target(d), d.inst.name) {
                (Some(t), n) if n.starts_with("S_CBRANCH") => after.into_iter().chain([*at.get(&t)?]).collect(),
                (Some(t), "S_BRANCH" | "S_SETPC_B64") => vec![*at.get(&t)?],
                (Some(_), _) => return None,
                (None, "S_ENDPGM" | "S_ENDPGM_SAVED" | "S_ENDPGM_ORDERED_PS_DONE") => Vec::new(),
                (None, "S_SETPC_B64") => return None,
                (None, _) if d.inst.flags & (rdna2::F_TERMINATOR | rdna2::F_BRANCH | rdna2::F_INDIRECT) != 0 => return None,
                _ => after.into_iter().collect(),
            })
        })
        .collect();
    let mut out = BTreeMap::new();
    let Some(next) = next.filter(|_| follow) else {
        for b in &blocks {
            run(b, &mut Known::new(), Some(&mut out));
        }
        return out;
    };
    // what is known at each block's start (None: not reached yet): what every way in agrees on
    let mut start: Vec<Option<Known>> = vec![None; blocks.len()];
    let mut work: Vec<usize> = Vec::new();
    if !blocks.is_empty() {
        start[0] = Some(Known::new());
        work.push(0);
    }
    while let Some(k) = work.pop() {
        let mut known = start[k].clone().unwrap_or_default();
        run(blocks[k], &mut known, None);
        for &n in &next[k] {
            let changed = match &mut start[n] {
                slot @ None => {
                    *slot = Some(known.clone());
                    true
                }
                Some(have) => {
                    let before = have.len();
                    have.retain(|r, v| known.get(r) == Some(v));
                    have.len() != before
                }
            };
            if changed {
                work.push(n);
            }
        }
    }
    for (k, b) in blocks.iter().enumerate() {
        // (a block nothing leads to: nothing known at its start)
        run(b, &mut start[k].clone().unwrap_or_default(), Some(&mut out));
    }
    out
}

/// Why a single instruction requires globally coherent flat memory (`None` for plain L1-cached ops).
pub(crate) fn inst_is_coherent_mem(d: &Decoded) -> Option<&'static str> {
    let name = d.inst.name;
    if matches!(name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL0_INV" | "BUFFER_GL1_INV") {
        return Some("inv");
    }
    if name.starts_with("BUFFER_ATOMIC_")
        || name.starts_with("GLOBAL_ATOMIC_")
        || name.starts_with("FLAT_ATOMIC_")
    {
        return Some("atomic");
    }
    if matches!(
        d.enc.name,
        "ENC_SMEM" | "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL"
    ) && ["GLC", "DLC", "SLC"]
        .iter()
        .any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1))
    {
        return Some("glc_dlc_slc");
    }
    None
}

/// True when the program contains a memory cache-invalidation instruction (`S_DCACHE_INV`,
/// `S_GL1_INV`, `BUFFER_GL0_INV`, `BUFFER_GL1_INV`): subsequent plain loads may expect to see
/// other workgroups' writes, so per-access coherence falls back to whole-program coherence.
pub(crate) fn has_mem_cache_inv(insts: &[Decoded]) -> bool {
    insts
        .iter()
        .any(|d| matches!(d.inst.name, "S_DCACHE_INV" | "S_GL1_INV" | "BUFFER_GL0_INV" | "BUFFER_GL1_INV"))
}

/// First instruction triggering `needs_coherent_mem`: `(pc, opcode_name, reason)`.
pub(crate) fn first_coherent_trigger(insts: &[Decoded]) -> Option<(u64, &'static str, &'static str)> {
    insts
        .iter()
        .find_map(|d| inst_is_coherent_mem(d).map(|why| (d.pc, d.inst.name, why)))
}

/// Log the first coherent-memory trigger instruction once per compute program hash when
/// `UCL_PER_ACCESS_COHERENT=1` is active (showing whether the shader took per-access or
/// whole-program coherence, and the ratio of coherent to total flat-memory instructions).
pub(crate) fn log_coherent_mem_trigger(backend: &str, code: &[u8], insts: &[Decoded], per_access: bool) {
    if !emit::per_access_coherent_wanted() {
        return;
    }
    let Some((pc, name, why)) = first_coherent_trigger(insts) else {
        return;
    };
    static LOGGED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<(u64, u8)>>> = std::sync::OnceLock::new();
    let hash = crate::gpu::shader::fnv64(code);
    let tag = if backend == "direct" { 1u8 } else { 0u8 };
    let first = LOGGED
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((hash, tag));
    if !first {
        return;
    }
    let mut mem_ops = 0usize;
    let mut coh_ops = 0usize;
    for d in insts {
        let is_mem = matches!(d.enc.name, "ENC_SMEM" | "ENC_MUBUF" | "ENC_MTBUF" | "ENC_FLAT" | "ENC_FLAT_GLBL");
        if is_mem {
            mem_ops += 1;
            if inst_is_coherent_mem(d).is_some() {
                coh_ops += 1;
            }
        }
    }
    let mode = if per_access { "per-access" } else { "whole-program" };
    let has_inv = has_mem_cache_inv(insts);
    crate::xlog_info!(
        "coherent mem [{backend}] code={hash:016x} len={} mode={mode} trigger={pc:#x}:{name}({why}) coh_ops={coh_ops}/{mem_ops} inv={has_inv}",
        code.len()
    );
}

/// Does the program require `globallycoherent` flat memory windows (`mem`, `mem1`…)?
///
/// Compute work that coordinates across workgroups (e.g. bottom-up BVH builds: atomics,
/// then reading what other groups wrote) relies on `GLC`/`DLC`/`SLC`, memory atomics, or
/// cache invalidation on the console. Programs without any of those only access read-only
/// or disjointly written memory within the dispatch, so keeping their flat memory windows
/// un-qualified lets the GPU cache them in L1.
pub(crate) fn needs_coherent_mem(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| inst_is_coherent_mem(d).is_some())
}

#[inline]
pub fn translate(code: &[u8], opt: &Options) -> Result<Translation, String> {
    let _stall = crate::stall::span(crate::stall::StallKind::ShaderTranslation);
    translate_inner(code, opt)
}

fn translate_inner(code: &[u8], opt: &Options) -> Result<Translation, String> {
    let program = code;
    let normalized;
    let opt = if opt.mem_windows & HEAP_WINDOWS != 0 {
        normalized = Options { mem_windows: opt.mem_windows & !WINDOW_FLAGS, heap_windows: true, ..opt.clone() };
        &normalized
    } else {
        opt
    };
    if !valid_window_count(opt.mem_windows as usize, opt.heap_windows) {
        return Err(format!("unsupported shader memory layout: {} windows (heap: {})", opt.mem_windows, opt.heap_windows));
    }
    let mut insts: Vec<Decoded> = Vec::new();
    let mut off = 0usize;
    while off + 4 <= code.len() {
        let d = rdna2::decode(&code[off..], off as u64).map_err(|e| format!("+{off:#x}: cannot decode ({e:?})"))?;
        off += d.len;
        insts.push(d);
    }
    rdna2::resolve_far_jumps(&mut insts);
    let ps_mrt_map = match &opt.mode {
        Mode::Pixel(ps) => {
            let map = ps_mrt_target_map(ps, &insts);
            log_ps_mrt_compact_map(code, &map);
            patch_ps_32bit_exports(&mut insts, opt.ps_rt32_mask, &map);
            map
        }
        _ => [None; 8],
    };
    let starts: BTreeSet<u64> = insts.iter().map(|d| d.pc).collect();
    let mut leaders: BTreeSet<u64> = BTreeSet::from([0]);
    let mut branches = 0usize;
    // geometry mode: the ES's s_setpc_b64 continues into the GS code (or ends the ES alone)
    let gs_jump = match &opt.mode {
        Mode::Geometry(g) => Some(g.gs_start.filter(|&s| s > 0)),
        _ => None,
    };
    for d in &insts {
        let next = d.pc + d.len as u64;
        if let (Some(target), "S_SETPC_B64", None) = (gs_jump, d.inst.name, d.far_target) {
            if let Some(t) = target.filter(|t| starts.contains(t)) {
                leaders.insert(t);
                branches += 1;
            }
            leaders.insert(next);
            continue;
        }
        if let Some(t) = rdna2::branch_target(d) {
            if !starts.contains(&t) {
                return Err(format!("+{:#x}: branch to {t:#x}, which is not the start of an instruction", d.pc));
            }
            leaders.insert(t);
            leaders.insert(next);
            branches += 1;
        } else if d.inst.flags & rdna2::F_TERMINATOR != 0 {
            leaders.insert(next);
        }
    }
    let pos_clip_base = match &opt.mode {
        Mode::Vertex(vs) => pos_clip_base(code, &vs.outputs, vs.params.as_deref(), &insts),
        Mode::Mesh(ms) => pos_clip_base(code, &ms.outputs, ms.params.as_deref(), &insts),
        _ => None,
    };
    let mut em = emit::Em::new(opt.clone());
    em.ps_mrt_map = ps_mrt_map;
    em.pos_clip_base = pos_clip_base;
    em.coherent_mem = matches!(opt.mode, Mode::Compute(_)) && needs_coherent_mem(&insts);
    em.per_access_coherent = em.coherent_mem
        && opt.heap_windows
        && opt.mem_windows > 1
        && emit::per_access_coherent_wanted()
        && !has_mem_cache_inv(&insts);
    if em.coherent_mem {
        log_coherent_mem_trigger("hlsl", program, &insts, em.per_access_coherent);
    }
    em.configure_round_modes(&insts, branches == 0);
    em.writes_lds = emit::lds_order_wanted() && emit::writes_lds(&insts);
    let follow_samplers = matches!(opt.mode, Mode::Vertex(_) | Mode::Pixel(_))
        || (matches!(opt.mode, Mode::Compute(_) | Mode::Mesh(_)) && compute_follow_samplers_wanted());
    em.static_ss = constant_samplers(&insts, &leaders, follow_samplers);
    // split wave64: masks only read lane by lane skip the halves' exchange (geometry mode
    // continues from the ES into the GS through s_setpc: left as it is); pixel shaders: they
    // skip the quad reads that give the helper lanes' bits
    if opt.wave64 && opt.split_wave64 && matches!(opt.mode, Mode::Kernel | Mode::Compute(_) | Mode::Mesh(_)) && std::env::var_os("UCL_X64_ALL_MASKS").is_none() {
        em.full_mask_destinations = x64_masks::full_mask_destinations(&insts, matches!(opt.mode, Mode::Kernel), true);
    } else if matches!(opt.mode, Mode::Pixel(_)) {
        em.full_mask_destinations = x64_masks::full_mask_destinations(&insts, false, opt.wave64);
    }
    // Graphics VS / PS: preserve constant-lane v_writelane spill slots in partial waves at any
    // wave size (wave32 and wave64), and for wave64 also supply absent lanes 32..63 on a 32-lane
    // GPU. Constants only need the 32-lane form; spill shadows are needed at every wave size.
    if matches!(opt.mode, Mode::Vertex(_) | Mode::Pixel(_)) {
        let mut a = upper_lanes::analyze_for(&insts, opt.wave64);
        let shadow = a.reads.values().any(|r| matches!(r, upper_lanes::Read::Shadow));
        let split_const = opt.wave64 && opt.split_wave64 && a.reads.values().any(|r| matches!(r, upper_lanes::Read::Const(_)));
        if shadow || split_const {
            if !opt.split_wave64 {
                for r in a.reads.values_mut() {
                    if matches!(r, upper_lanes::Read::Const(_)) {
                        *r = upper_lanes::Read::Native;
                    }
                }
            }
            em.upper = Some(a);
        }
    }
    if matches!(opt.mode, Mode::Vertex(_) | Mode::Pixel(_)) {
        em.reductions = graphics_reductions(&insts, &leaders, opt.wave64);
    }
    em.max_vgpr = insts
        .iter()
        .flat_map(|d| {
            let (r, w) = rdna2::vgpr_uses(d);
            r.into_iter().chain(w)
        })
        .max()
        .unwrap_or(0);
    if let Mode::Pixel(ps) = &opt.mode {
        em.ps_modes = emit::ps_attr_modes(&insts, ps.input_ena);
    }
    let mut body = String::new();
    let mut blocks = 0usize;
    if branches == 0 {
        // straight line: stop at the first s_endpgm (the rest is unreachable)
        em.indent = 1;
        em.emit_insts(&insts, u64::MAX);
        body.push_str(&em.take());
        blocks = 1;
    } else {
        // Blocks in address order as a chain of `if (pc == start)`: a forward branch is found
        // further down the chain, so only ranges spanned by backward branches need a loop
        // (`while (pc in range)`); ranges are merged until they nest. Same semantics as a
        // dispatcher loop over all blocks, but DXC sees an acyclic graph almost everywhere
        // (optimising one big dispatcher loop took minutes on large retail programs).
        let leaders: Vec<u64> = leaders.into_iter().filter(|l| starts.contains(l)).collect();
        let loops = loop_ranges(&insts);
        let edges: Vec<(u64, u64)> = insts.iter().filter_map(|d| rdna2::branch_target(d).map(|t| (d.pc, t))).collect();
        let (geometry, gs_entry) = (gs_jump.is_some(), gs_jump.flatten());
        let ctx = Ctx { insts: &insts, starts: &starts, leaders: &leaders, loops: &loops, edges: &edges, geometry, gs_entry, memo: Default::default() };
        let mut flags = BTreeSet::new();
        let mut code = String::new();
        let nested = nested_loop_ranges(&insts);
        let sctx = Ctx { insts: &insts, starts: &starts, leaders: &leaders, loops: &nested, edges: &edges, geometry, gs_entry, memo: Default::default() };
        if gs_jump.is_none() && opt.structured && std::env::var_os("UCL_RECOMP_NO_STRUCTURED").is_none() && structurable(&sctx, 0, u64::MAX).is_some() {
            // structured control flow: plain if / loops, no block dispatch on `pc` (much
            // smaller for DXC and the driver on big programs)
            emit_structured(&sctx, &mut em, &mut code, 0, u64::MAX, None, 0, &Conts::default(), &BTreeSet::new(), 1, &mut blocks, &mut flags);
            if code.len() > STRUCTURED_BYTES_PER_CODE_BYTE * program.len() {
                return translate_inner(program, &Options { structured: false, ..opt.clone() });
            }
        } else {
            if gs_jump.is_some() && opt.split_wave64 && opt.wave64 {
                code.push_str("    uint pc = ucl_entry_pc;\n");
            } else {
                code.push_str("    uint pc = 0;\n");
            }
            emit_range(&ctx, &mut em, &mut code, 0, u64::MAX, 1, &mut blocks, &mut flags);
        }
        for &t in &flags {
            body.push_str(&format!("    bool {} = false;\n", skip_flag(t)));
        }
        body.push_str(&code);
    }
    let hlsl = em.finish(&body);
    let static_samplers = em.static_used.clone();
    let dispatch_remap = em.remap().map(|(ratio, dim, _)| (ratio, dim as u32));
    Ok(Translation { hlsl, unsupported: em.unsupported, unsupported_why: em.unsupported_why, ignored: em.ignored, instructions: insts.len(), blocks, static_samplers, dispatch_remap })
}

#[cfg(test)]
mod attribute_tests {
    #![cfg(feature = "t-recomp")]
    use super::*;

    fn input(name: &str, index: u32, register: u32, rw_mask: u8) -> SigElement {
        SigElement { name: name.into(), index, system_value: 0, component_type: 3, register, mask: 0xF, rw_mask, stream: 0 }
    }

    /// Game B's Slate PS (FSSM sub-version 5): attr0 = COLOR0, attr1 = TEXCOORD1; the table's
    /// layout one sub-version on (6) sits 8 bytes later
    #[test]
    fn ps_attributes_from_the_input_table() {
        let mut pos = input("SV_Position", 0, 0, 0);
        pos.system_value = 1;
        let inputs = vec![pos, input("COLOR", 0, 1, 0xF), input("ORIGINAL_POSITION", 0, 2, 0), input("TEXCOORD", 0, 3, 0), input("TEXCOORD", 1, 4, 3)];
        for (sub, base) in [(5u32, 0x130usize), (6, 0x138)] {
            let mut f = vec![0u8; 0x400];
            f[0x10..0x14].copy_from_slice(&sub.to_le_bytes());
            f[base..base + 16].copy_from_slice(&[6, 1, 0xF, 0, 0, 0, 1, 2, 6, 4, 0xF, 1, 0, 0, 4, 2]);
            f[base + 0x100] = 2;
            f[base + 0x110] = 2;
            let (ena, attrs) = ps_input_table(&f).unwrap();
            assert_eq!((ena, attrs.len(), attrs[1].register), (2, 2, 4));
            let ps = PsInterface { inputs: inputs.clone(), attrs: Some(attrs), ..Default::default() };
            let all = ranked(&ps.inputs, false);
            assert_eq!(all[ps_attribute_slot(&ps, 0, 3).unwrap()].semantic(), "COLOR0");
            assert_eq!(all[ps_attribute_slot(&ps, 1, 0).unwrap()].semantic(), "TEXCOORD1");
            assert_eq!(ps_attribute_slot(&ps, 2, 0), None);
            assert_eq!((0..4).map(|j| ps_slot_attribute(&ps, j)).collect::<Vec<_>>(), [Some(0), None, None, Some(1)]);
        }
        // no table: the attr-th register
        let ps = PsInterface { inputs, ..Default::default() };
        assert_eq!(ps_attribute_slot(&ps, 1, 0), Some(1));
    }

    /// Game A's UI vertex shader: an ISG1 input the program never reads (NORMAL0, r1) gets
    /// no fetch-shader VGPRs – POSITION0 (r2) is read in v8, TEXCOORD0 (r3) in v12.
    #[test]
    fn unread_inputs_take_no_fetch_vgprs() {
        let inputs = vec![input("COLOR", 0, 0, 0xF), input("NORMAL", 0, 1, 0), input("POSITION", 0, 2, 7), input("TEXCOORD", 0, 3, 3)];
        assert_eq!(fetched_registers(&inputs), [0, 2, 3]);
        let vs = VsInterface { inputs: inputs.clone(), attr_base: 4, ..Default::default() };
        assert_eq!([0, 1, 2, 3].map(|r| vs.input_vgpr(r)), [Some(4), None, Some(8), Some(12)]);
        // the ES variant starts at v9
        let es = VsInterface { inputs, attr_base: 9, ..Default::default() };
        assert_eq!(es.input_vgpr(3), Some(17));
        // a signature without read masks keeps every register (v[base + 4r])
        let unmarked = vec![input("COLOR", 0, 0, 0), input("NORMAL", 0, 1, 0), input("POSITION", 0, 2, 0)];
        assert_eq!(fetched_registers(&unmarked), [0, 1, 2]);
    }

    /// Elements packed into one register (game C: UV1 in .xy, UV0 in .zw) share a param /
    /// attribute; channel c is read from the element declaring it.
    #[test]
    fn packed_registers_are_one_param() {
        let mut uv1 = input("UV", 1, 0, 3);
        uv1.mask = 0x3;
        let mut uv0 = input("UV", 0, 0, 0xC);
        uv0.mask = 0xC;
        let sig = vec![uv1, uv0, input("COLOR", 0, 1, 0xF), input("NORMAL", 0, 2, 0x7)];
        assert_eq!(param_registers(&sig, true), [0, 1, 2]);
        assert_eq!(elements_at(&sig, true, 0), [0, 1]);
        let ps = PsInterface { inputs: sig.clone(), ..Default::default() };
        assert_eq!((ps_attribute_slot(&ps, 0, 0), ps_attribute_slot(&ps, 0, 3), ps_attribute_slot(&ps, 1, 0)), (Some(0), Some(1), Some(2)));
        assert_eq!((0..4).map(|j| ps_slot_attribute(&ps, j)).collect::<Vec<_>>(), [Some(0), Some(0), Some(1), Some(2)]);
        let vs = VsInterface { outputs: sig, ..Default::default() };
        assert_eq!((vs_param_register(&vs, 1), vs_param_register(&vs, 3)), (Some(1), None));
        // the console's table: a VS of game B whose SV_Position register is param 1
        let mut f = vec![0u8; 0x400];
        f[0x10] = 5;
        f[0x1D4..0x1D4 + 18].copy_from_slice(&[6, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 6, 2, 2, 0, 0, 0]);
        f[0x1D4 + 0xC0] = 3;
        assert_eq!(vs_output_table(&f, &[]), Some(vec![OutputParam::raw32(0), OutputParam::raw32(1), OutputParam::raw32(2)]));
        f[0x1D4 + 8] = 7;
        assert_eq!(vs_output_table(&f, &[]), None);
    }

    /// Console FSSM `vs_output_table` (`r[5] in {0, 1, 3}`) and `ps_input_table`
    /// (`r[7] in {1, 2, 9, 10, 26}`, `r[5]` paired `hi_register`, `r[6]` shifted SPI slot)
    /// across both sub-version 5 and sub-version 6, including non-contiguous packed `float16`
    /// register pairs and partial masks.
    #[test]
    fn f16_varying_tables_parse_packed_unpacked_and_shifted_slots() {
        let el = |name: &str, index: u32, sv: u32, ct: u32, register: u32, mask: u8| SigElement {
            name: name.into(),
            index,
            system_value: sv,
            component_type: ct,
            register,
            mask,
            rw_mask: mask,
            stream: 0,
        };
        let vs_outputs = vec![
            el("SV_Position", 0, 1, 3, 0, 0xF),
            el("TEXCOORD", 0, 0, 6, 1, 0xF), // packed lo -> paired with unlisted reg 3 (skipping f32 reg 2!)
            el("TEXCOORD", 1, 0, 3, 2, 0xF), // raw32 between non-contiguous pair
            el("TEXCOORD", 2, 0, 6, 3, 0x7), // unlisted packed hi paired into param 0
            el("TEXCOORD", 3, 0, 6, 4, 0x1), // unpacked f16 (r[5] == 1)
            el("TEXCOORD", 4, 0, 6, 5, 0x7), // unpaired packed f16 (r[5] == 3)
            el("TEXCOORD", 5, 0, 3, 6, 0xF), // raw32 trailing
        ];
        let ps_inputs = vec![
            el("SV_Position", 0, 1, 3, 0, 0xF),
            el("TEXCOORD", 0, 0, 3, 1, 0xF), // slot 0: linear f32 (r[7]=2)
            el("TEXCOORD", 1, 0, 6, 2, 0x7), // slot 1: packed f16 lo (r[7]=26, r[5]=4 -> non-contiguous!)
            el("TEXCOORD", 2, 0, 3, 3, 0xF), // slot 2: flat f32 (r[7]=1)
            el("TEXCOORD", 3, 0, 6, 4, 0xF), // slot 3: packed f16 hi (paired into attr 1)
            el("TEXCOORD", 4, 0, 6, 5, 0xF), // slot 4: flat unpacked f16 (r[7]=9, r[6]=4 shifted!)
            el("TEXCOORD", 5, 0, 6, 6, 0x1), // slot 5: linear unpacked f16 (r[7]=10, r[6]=5 shifted!)
            el("TEXCOORD", 6, 0, 3, 7, 0xF), // slot 6: linear f32 (r[7]=2, r[6]=6 shifted!)
        ];
        for (sub, shift) in [(5u32, 0usize), (6, 8)] {
            let mut vf = vec![0u8; 0x400];
            vf[0x10..0x14].copy_from_slice(&sub.to_le_bytes());
            let vb = 0x1D4 + shift;
            #[rustfmt::skip]
            let vrec: [u8; 30] = [
                6, 1, 0, 1, 0, 3, // param0: reg 1 PackedF16 (pairs with unlisted reg 3)
                6, 2, 1, 0, 0, 0, // param1: reg 2 Raw32
                6, 4, 2, 0, 0, 1, // param2: reg 4 UnpackedF16
                6, 5, 3, 5, 0, 3, // param3: reg 5 PackedF16 (unpaired)
                6, 6, 4, 0, 0, 0, // param4: reg 6 Raw32
            ];
            vf[vb..vb + vrec.len()].copy_from_slice(&vrec);
            vf[vb + 0xC0..vb + 0xC4].copy_from_slice(&5u32.to_le_bytes());
            assert_eq!(
                vs_output_table(&vf, &vs_outputs),
                Some(vec![
                    OutputParam { register: 1, hi_register: Some(3), packing: ParamPacking::PackedF16 },
                    OutputParam::raw32(2),
                    OutputParam { register: 4, hi_register: None, packing: ParamPacking::UnpackedF16 },
                    OutputParam { register: 5, hi_register: None, packing: ParamPacking::PackedF16 },
                    OutputParam::raw32(6),
                ]),
                "sub={sub}"
            );
            // Invalid r[5] or r[3] != r[1] for PackedF16 must reject cleanly.
            let mut bad_mode = vf.clone();
            bad_mode[vb + 5] = 2;
            assert_eq!(vs_output_table(&bad_mode, &vs_outputs), None);
            let mut bad_r3 = vf.clone();
            bad_r3[vb + 3] = 2;
            assert_eq!(vs_output_table(&bad_r3, &vs_outputs), None);

            let mut pf = vec![0u8; 0x400];
            pf[0x10..0x14].copy_from_slice(&sub.to_le_bytes());
            let pb = 0x130 + shift;
            #[rustfmt::skip]
            let prec: [u8; 48] = [
                6, 1, 0xF, 0, 0, 0, 1, 2,  // attr0: reg 1, spi 1, linear f32
                6, 2, 0xF, 1, 0, 4, 2, 26, // attr1: reg 2 + hi_reg 4, spi 2, packed linear f16
                6, 3, 0xF, 2, 0, 0, 3, 1,  // attr2: reg 3, spi 3, flat f32
                6, 5, 0xF, 3, 0, 0, 4, 9,  // attr3: reg 5, spi 4 (dropped!), flat unpacked f16
                6, 6, 0x1, 4, 0, 0, 5, 10, // attr4: reg 6, spi 5 (dropped!), linear unpacked f16
                6, 7, 0xF, 5, 0, 0, 6, 2,  // attr5: reg 7, spi 6 (dropped!), linear f32
            ];
            pf[pb..pb + prec.len()].copy_from_slice(&prec);
            pf[pb + 0x100..pb + 0x104].copy_from_slice(&6u32.to_le_bytes());
            pf[pb + 0x110..pb + 0x114].copy_from_slice(&0x302u32.to_le_bytes());
            let (ena, attrs) = ps_input_table(&pf).unwrap_or_else(|| panic!("sub={sub} ps_input_table"));
            assert_eq!((ena, attrs.len()), (0x302, 6));
            assert_eq!(attrs[1].hi_register, Some(4));
            assert!(attrs[1].is_packed_f16() && attrs[1].is_fp16() && !attrs[1].flat);
            assert!(attrs[2].flat && !attrs[2].is_fp16());
            assert!(attrs[3].flat && attrs[3].is_fp16() && !attrs[3].is_packed_f16() && attrs[3].spi_slot == 4);
            assert!(!attrs[4].flat && attrs[4].is_fp16() && !attrs[4].is_packed_f16() && attrs[4].spi_slot == 5);
            assert!(!attrs[5].flat && !attrs[5].is_fp16() && attrs[5].spi_slot == 6);

            let ps = PsInterface { inputs: ps_inputs.clone(), attrs: Some(attrs), input_ena: ena, ..Default::default() };
            // Both lo_reg (slot 1, reg 2) and hi_reg (slot 3, reg 4) map back to attr 1.
            assert_eq!(
                (0..7).map(|slot| ps_slot_attribute(&ps, slot)).collect::<Vec<_>>(),
                [Some(0), Some(1), Some(2), Some(1), Some(3), Some(4), Some(5)]
            );
            // All 8 (chan, high) combinations for packed attr 1 -> lo_reg (slot 1) and hi_reg (slot 3).
            for chan in 0..4 {
                for high in 0..2 {
                    let want = if chan < 2 { (1, 2 * chan + high) } else { (3, 2 * (chan - 2) + high) };
                    assert_eq!(ps_interp_f16_target(&ps, 1, chan, high), Some(want), "chan={chan} high={high}");
                }
            }
            // Unpacked linear f16 attr 4 (r[7]=10) maps directly to lo_reg[chan].
            assert_eq!(ps_interp_f16_target(&ps, 4, 0, 0), Some((5, 0)));
            assert_eq!(ps_interp_f16_target(&ps, 4, 1, 0), Some((5, 1)));
            // Flat unpacked f16 attr 3 (r[7]=9) triggers f16 roundtrip in v_interp_mov_f32; f32 attrs do not.
            assert!(ps_mov_is_fp16(&ps, 3, 4));
            assert!(!ps_mov_is_fp16(&ps, 2, 2));
            assert!(!ps_mov_is_fp16(&ps, 0, 0));

            // Invalid PS records must reject cleanly.
            let mut bad_flags = pf.clone();
            bad_flags[pb + 7] = 3;
            assert_eq!(ps_input_table(&bad_flags), None);
            let mut bad_spi = pf.clone();
            bad_spi[pb + 6] = 32; // spi_slot >= 32 out of range
            assert_eq!(ps_input_table(&bad_spi), None);
            let mut bad_r5 = pf.clone();
            bad_r5[pb + 5] = 2; // non-packed f32 with nonzero r[5]
            assert_eq!(ps_input_table(&bad_r5), None);
        }
    }

    /// Packed `float16` PS inputs where FSSM records `r[5] == r[1]` (e.g. split register `reg 1`
    /// `0x3 + 0xc` paired with unlisted `reg 2`, or non-contiguous `reg 3` paired with unlisted
    /// `reg 6` across `f32` regs `4..5`) and reordered split flat inputs with `r[6] > r[1]`.
    #[test]
    fn ps_f16_pool_pairing_and_reordered_split_spi_slots() {
        let el = |name: &str, index, sv, ct, register, mask| SigElement {
            name: name.into(),
            index,
            system_value: sv,
            component_type: ct,
            register,
            mask,
            rw_mask: mask,
            stream: 0,
        };
        let make_ps_fssm = |recs: &[[u8; 8]]| {
            let mut pf = vec![0u8; 0x300];
            pf[0..4].copy_from_slice(b"FSSM");
            pf[4..8].copy_from_slice(&0x101u32.to_le_bytes());
            pf[0x10..0x14].copy_from_slice(&6u32.to_le_bytes());
            let pb = 0x130 + 8;
            for (k, r) in recs.iter().enumerate() {
                pf[pb + 8 * k..pb + 8 * k + 8].copy_from_slice(r);
            }
            pf[pb + 0x100..pb + 0x104].copy_from_slice(&(recs.len() as u32).to_le_bytes());
            pf[pb + 0x110..pb + 0x114].copy_from_slice(&0xB02u32.to_le_bytes());
            pf
        };

        // Case 1: Split reg 1 (0x3 + 0xc) + unlisted reg 2 (0xf), r[5] == r[1] == 1.
        let inputs1 = vec![
            el("SV_Position", 0, 1, 3, 0, 0xF),
            el("TEXCOORD", 0, 0, 6, 1, 0x3), // slot 0: reg 1 .xy
            el("TEXCOORD", 7, 0, 6, 1, 0xC), // slot 1: reg 1 .zw
            el("TEXCOORD", 1, 0, 6, 2, 0xF), // slot 2: reg 2 (unlisted -> paired into attr 0!)
            el("TEXCOORD", 2, 0, 6, 3, 0xF), // slot 3: reg 3
            el("TEXCOORD", 4, 0, 6, 4, 0x7), // slot 4: reg 4 (paired into attr 1 via r[5]=4)
            el("TEXCOORD", 9, 0, 6, 7, 0x7), // slot 5: reg 7 (unpaired tail f16)
            el("TEXCOORD", 13, 0, 3, 8, 0x7), // slot 6: reg 8 (f32)
        ];
        let pf1 = make_ps_fssm(&[
            [6, 1, 0x3, 0, 0, 1, 1, 26],
            [6, 3, 0x3, 1, 0, 4, 2, 26],
            [6, 7, 0x3, 2, 0, 7, 4, 26],
            [6, 8, 0x7, 3, 0, 0, 5, 2],
        ]);
        let (ena1, mut attrs1) = ps_input_table(&pf1).expect("case 1 ps_input_table");
        resolve_ps_packed_f16_pairs(&mut attrs1, &inputs1);
        assert_eq!(attrs1[0].hi_register, Some(2));
        assert_eq!(attrs1[1].hi_register, Some(4));
        assert_eq!(attrs1[2].hi_register, None);
        let ps1 = PsInterface { inputs: inputs1, attrs: Some(attrs1), input_ena: ena1, ..Default::default() };
        assert_eq!(ps_interp_f16_target(&ps1, 0, 0, 0), Some((0, 0)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 0, 1), Some((0, 1)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 1, 0), Some((1, 2)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 1, 1), Some((1, 3)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 2, 0), Some((2, 0)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 2, 1), Some((2, 1)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 3, 0), Some((2, 2)));
        assert_eq!(ps_interp_f16_target(&ps1, 0, 3, 1), Some((2, 3)));
        assert_eq!(ps_slot_attribute(&ps1, 2), Some(0));

        // Case 2: Non-contiguous reg 3 (ct=6, r[5]=3) paired with unlisted reg 6 across f32 regs 4..5.
        let inputs2 = vec![
            el("TEXCOORD", 0, 0, 1, 2, 0xF),
            el("TEXCOORD", 1, 0, 6, 3, 0xF),
            el("TEXCOORD", 2, 0, 3, 4, 0xF),
            el("TEXCOORD", 3, 0, 3, 5, 0xF),
            el("TEXCOORD", 4, 0, 6, 6, 0x1),
            el("TEXCOORD", 5, 0, 3, 7, 0x1),
        ];
        let pf2 = make_ps_fssm(&[
            [6, 2, 0xF, 0, 0, 0, 2, 1],
            [6, 3, 0x3, 1, 0, 3, 3, 26],
            [6, 4, 0xF, 2, 0, 0, 4, 2],
            [6, 5, 0xF, 3, 0, 0, 5, 2],
            [6, 7, 0x1, 4, 0, 0, 6, 2],
        ]);
        let (ena2, mut attrs2) = ps_input_table(&pf2).expect("case 2 ps_input_table");
        resolve_ps_packed_f16_pairs(&mut attrs2, &inputs2);
        assert_eq!(attrs2[1].hi_register, Some(6));
        let ps2 = PsInterface { inputs: inputs2, attrs: Some(attrs2), input_ena: ena2, ..Default::default() };
        assert_eq!(ps_interp_f16_target(&ps2, 1, 2, 0), Some((4, 0)));

        // Case 3: Reordered split flat element with spi_slot (13) > register (7).
        let inputs3 = vec![
            el("TEXCOORD", 0, 0, 3, 7, 0x3), // slot 0: reg 7 .xy -> attr 0 (spi 6)
            el("TEXCOORD", 1, 0, 3, 7, 0xC), // slot 1: reg 7 .zw -> attr 2 (spi 13)
            el("TEXCOORD", 2, 0, 3, 13, 0x7), // slot 2: reg 13 -> attr 1 (spi 12)
        ];
        let pf3 = make_ps_fssm(&[
            [6, 7, 0x3, 0, 0, 0, 6, 1],
            [6, 13, 0x7, 1, 0, 0, 12, 2],
            [6, 7, 0xC, 2, 0, 0, 13, 1],
        ]);
        let (ena3, attrs3) = ps_input_table(&pf3).expect("case 3 reordered spi_slot > register");
        assert_eq!(attrs3[2].spi_slot, 13);
        let ps3 = PsInterface { inputs: inputs3, attrs: Some(attrs3), input_ena: ena3, ..Default::default() };
        assert_eq!(ps_slot_attribute(&ps3, 0), Some(0));
        assert_eq!(ps_slot_attribute(&ps3, 1), Some(2));
        assert_eq!(ps_slot_attribute(&ps3, 2), Some(1));

        // Case 4 (per #1640): lo_reg == 0, r[5] == 0 with split reg 0 (0x3 + 0xc) + unlisted reg 1 (0xf).
        let inputs4 = vec![
            el("TEXCOORD", 0, 0, 6, 0, 0x3), // slot 0: reg 0 .xy
            el("TEXCOORD", 7, 0, 6, 0, 0xC), // slot 1: reg 0 .zw
            el("TEXCOORD", 1, 0, 6, 1, 0xF), // slot 2: reg 1 (unlisted -> paired into attr 0!)
            el("TEXCOORD", 2, 0, 6, 2, 0x7), // slot 3: reg 2
        ];
        let pf4 = make_ps_fssm(&[
            [6, 0, 0x3, 0, 0, 0, 0, 26],
            [6, 2, 0x3, 1, 0, 2, 1, 26],
        ]);
        let (ena4, mut attrs4) = ps_input_table(&pf4).expect("case 4 lo=0 r5=0 ps_input_table");
        resolve_ps_packed_f16_pairs(&mut attrs4, &inputs4);
        assert_eq!(attrs4[0].hi_register, Some(1));
        assert_eq!(attrs4[1].hi_register, None);
        let ps4 = PsInterface { inputs: inputs4, attrs: Some(attrs4), input_ena: ena4, ..Default::default() };
        assert_eq!(ps_interp_f16_target(&ps4, 0, 2, 0), Some((2, 0)));
        assert_eq!(ps_interp_f16_target(&ps4, 0, 2, 1), Some((2, 1)));
        assert_eq!(ps_interp_f16_target(&ps4, 0, 3, 0), Some((2, 2)));
        assert_eq!(ps_interp_f16_target(&ps4, 0, 3, 1), Some((2, 3)));
    }
}

#[cfg(test)]
mod constant_samplers_tests {
    #![cfg(feature = "t-recomp")]
    use super::*;

    fn decode_all(code: &[u8]) -> (Vec<Decoded>, BTreeSet<u64>) {
        let mut insts = Vec::new();
        let mut off = 0usize;
        while off + 4 <= code.len() {
            let d = rdna2::decode(&code[off..], off as u64).expect("decode test inst");
            off += d.len;
            insts.push(d);
        }
        rdna2::resolve_far_jumps(&mut insts);
        let mut leaders = BTreeSet::from([0u64]);
        for d in &insts {
            let next = d.pc + d.len as u64;
            if let Some(t) = rdna2::branch_target(d) {
                leaders.insert(t);
                leaders.insert(next);
            } else if d.inst.flags & (rdna2::F_TERMINATOR | rdna2::F_BRANCH | rdna2::F_INDIRECT) != 0 {
                leaders.insert(next);
            }
        }
        (insts, leaders)
    }

    fn enc(name: &str, enc_name: &str, fields: &[(&str, u64)], lit: Option<u32>) -> Vec<u8> {
        rdna2::encode(name, enc_name, fields, lit).unwrap_or_else(|e| panic!("encode {name}/{enc_name}: {e}"))
    }

    fn mov_lit(sdst: u64, v: u32) -> Vec<u8> {
        enc("S_MOV_B32", "ENC_SOP1", &[("SDST", sdst), ("SSRC0", 255)], Some(v))
    }

    fn mov_reg(sdst: u64, src: u64) -> Vec<u8> {
        enc("S_MOV_B32", "ENC_SOP1", &[("SDST", sdst), ("SSRC0", src)], None)
    }

    fn set_static_s(base: u64, words: [u32; 4]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, w) in words.into_iter().enumerate() {
            out.extend(mov_lit(base + i as u64, w));
        }
        out
    }

    const LINEAR_CLAMP_S: [u32; 4] = [0x0000_0049, 0x0000_0000, 0x0005_0000, 0x0000_0000];
    const POINT_WRAP_S: [u32; 4] = [0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000];

    #[test]
    fn cross_block_compute_static_sampler_resolves_when_followed_and_gated_off_by_default() {
        let sample = enc(
            "IMAGE_SAMPLE_L",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
            None,
        );
        let endpgm = enc("S_ENDPGM", "ENC_SOPP", &[], None);
        // Block 0: set s[24..27] = LINEAR_CLAMP_S, S_CBRANCH_EXECZ -> endpgm
        // Block 1: IMAGE_SAMPLE_L using SSAMP=6 (s[24..27])
        // Block 2: S_ENDPGM
        let mut code = set_static_s(24, LINEAR_CLAMP_S);
        code.extend(enc("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", (sample.len() / 4) as u64)], None));
        let sample_pc = code.len() as u64;
        code.extend(&sample);
        code.extend(&endpgm);

        let (insts, leaders) = decode_all(&code);
        assert!(constant_samplers(&insts, &leaders, false).is_empty(), "block-local must not cross S_CBRANCH_EXECZ");
        let resolved = constant_samplers(&insts, &leaders, true);
        assert_eq!(resolved.get(&sample_pc), Some(&LINEAR_CLAMP_S));
        // Even with an empty caller `leaders` set, internal leader discovery splits the branch cleanly.
        let resolved_incomplete = constant_samplers(&insts, &BTreeSet::new(), true);
        assert_eq!(resolved_incomplete.get(&sample_pc), Some(&LINEAR_CLAMP_S));

        // HLSL compute translation honors `UCL_COMPUTE_FOLLOW_SAMPLERS` (default opt-in OFF).
        let cs = CsInterface { threads: [64, 1, 1], ..Default::default() };
        let opts = Options { mode: Mode::Compute(cs), wave64: true, ..Default::default() };
        let t_off = {
            let _g = set_compute_follow_samplers_for_test(false);
            translate(&code, &opts).expect("translate compute follow=false")
        };
        assert!(t_off.static_samplers.is_empty(), "compute follow=false must not promote cross-block S#");
        let t_on = {
            let _g = set_compute_follow_samplers_for_test(true);
            translate(&code, &opts).expect("translate compute follow=true")
        };
        assert_eq!(t_on.static_samplers, vec![(LINEAR_CLAMP_S, false)]);
    }

    #[test]
    fn movreld_clobbers_known_samplers() {
        let mut code = set_static_s(24, LINEAR_CLAMP_S);
        code.extend(enc("S_MOVRELD_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 128)], None));
        code.extend(enc(
            "IMAGE_SAMPLE_L",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
            None,
        ));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[], None));
        let (insts, leaders) = decode_all(&code);
        assert!(constant_samplers(&insts, &leaders, true).is_empty(), "S_MOVRELD_B32 must clobber all known SGPRs");
    }

    #[test]
    fn non_sampling_mimg_never_emits_static_sampler() {
        let mut code = set_static_s(24, LINEAR_CLAMP_S);
        code.extend(enc(
            "IMAGE_LOAD",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)],
            None,
        ));
        code.extend(enc(
            "IMAGE_BVH64_INTERSECT_RAY",
            "ENC_MIMG",
            &[("VDATA", 8), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF)],
            None,
        ));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[], None));
        let (insts, leaders) = decode_all(&code);
        assert!(
            constant_samplers(&insts, &leaders, true).is_empty(),
            "IMAGE_LOAD and IMAGE_BVH64_INTERSECT_RAY must never emit static samplers"
        );
    }

    #[test]
    fn nonzero_heap_index_and_custom_border_color_stay_dynamic() {
        for bad_w3 in [
            0x0000_0005u32, // legitimate dynamic nonzero sampler-heap index in w[3] & 0xFFF
            0x0000_0401u32, // comparison heap slot index in w[3] & 0xFFF
            0xC000_0000u32, // border_color_type == 3 (custom border color table register)
            0xC000_0003u32, // both type == 3 and nonzero index
        ] {
            let words = [LINEAR_CLAMP_S[0], LINEAR_CLAMP_S[1], LINEAR_CLAMP_S[2], bad_w3];
            let mut code = set_static_s(24, words);
            code.extend(enc(
                "IMAGE_SAMPLE_L",
                "ENC_MIMG",
                &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
                None,
            ));
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[], None));
            let (insts, leaders) = decode_all(&code);
            assert!(
                constant_samplers(&insts, &leaders, true).is_empty(),
                "w3={bad_w3:#010x} must stay on dynamic heap path"
            );
        }
    }

    #[test]
    fn reg_to_reg_mov_propagates_static_sampler_across_blocks() {
        let mut code = set_static_s(16, LINEAR_CLAMP_S);
        // Copy s[16..17] via S_MOV_B64 and s[18..19] via S_MOV_B32 into s[24..27]
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 16)], None));
        code.extend(mov_reg(26, 18));
        code.extend(mov_reg(27, 19));
        let sample = enc(
            "IMAGE_SAMPLE_L",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
            None,
        );
        code.extend(enc("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", (sample.len() / 4) as u64)], None));
        let sample_pc = code.len() as u64;
        code.extend(&sample);
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[], None));
        let (insts, leaders) = decode_all(&code);
        assert_eq!(constant_samplers(&insts, &leaders, true).get(&sample_pc), Some(&LINEAR_CLAMP_S));
    }

    #[test]
    fn cross_branch_clobber_or_disagreement_prevents_stale_static_sampler() {
        let sample = enc(
            "IMAGE_SAMPLE_L",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
            None,
        );
        let endpgm = enc("S_ENDPGM", "ENC_SOPP", &[], None);

        // Case A: Block 0 sets static S#, branch skips SMEM overwrite on one path, other path
        // overwrites s[24..27] via S_LOAD_DWORDX4 -> join must NOT emit stale static S#.
        let smem = enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 24), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)], None);
        let mut code_a = set_static_s(24, LINEAR_CLAMP_S);
        code_a.extend(enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (smem.len() / 4) as u64)], None));
        code_a.extend(&smem);
        code_a.extend(&sample);
        code_a.extend(&endpgm);
        let (insts_a, leaders_a) = decode_all(&code_a);
        assert!(
            constant_samplers(&insts_a, &leaders_a, true).is_empty(),
            "S_LOAD_DWORDX4 on one incoming branch must invalidate static S# at join"
        );

        // Case B: One arm sets LINEAR_CLAMP_S, other arm sets POINT_WRAP_S -> join disagrees.
        let arm_b = set_static_s(24, POINT_WRAP_S);
        let jump_over_b = enc("S_BRANCH", "ENC_SOPP", &[("SIMM16", (arm_b.len() / 4) as u64)], None);
        let mut arm_a = set_static_s(24, LINEAR_CLAMP_S);
        arm_a.extend(&jump_over_b);
        let mut code_b = enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (arm_a.len() / 4) as u64)], None);
        code_b.extend(&arm_a);
        code_b.extend(&arm_b);
        code_b.extend(&sample);
        code_b.extend(&endpgm);
        let (insts_b, leaders_b) = decode_all(&code_b);
        assert!(
            constant_samplers(&insts_b, &leaders_b, true).is_empty(),
            "conflicting static S# across diamond branches must not emit a static sampler"
        );
    }

    #[test]
    fn unwritten_or_partial_sampler_slot_preserved_on_dynamic_path() {
        // Unwritten s[24..27] (e.g. dynamic slot passed in user SGPRs) and partially written s[24..26]
        // without s27 must both stay dynamic.
        let sample = enc(
            "IMAGE_SAMPLE_L",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
            None,
        );
        let endpgm = enc("S_ENDPGM", "ENC_SOPP", &[], None);

        let mut unwritten = Vec::new();
        unwritten.extend(&sample);
        unwritten.extend(&endpgm);
        let (insts_u, leaders_u) = decode_all(&unwritten);
        assert!(constant_samplers(&insts_u, &leaders_u, true).is_empty());

        let mut partial = Vec::new();
        partial.extend(mov_lit(24, LINEAR_CLAMP_S[0]));
        partial.extend(mov_lit(25, LINEAR_CLAMP_S[1]));
        partial.extend(mov_lit(26, LINEAR_CLAMP_S[2]));
        // s27 intentionally unwritten (dynamic heap index in user/loaded SGPR)
        partial.extend(&sample);
        partial.extend(&endpgm);
        let (insts_p, leaders_p) = decode_all(&partial);
        assert!(constant_samplers(&insts_p, &leaders_p, true).is_empty());
    }

    #[test]
    fn indirect_setpc_and_calls_fall_back_to_block_local() {
        let sample = enc(
            "IMAGE_SAMPLE_L",
            "ENC_MIMG",
            &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
            None,
        );
        let endpgm = enc("S_ENDPGM", "ENC_SOPP", &[], None);
        for ctrl in [
            enc("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 10)], None),
            enc("S_SWAPPC_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 10)], None),
            enc("S_CALL_B64", "ENC_SOPK", &[("SDST", 12), ("SIMM16", 2)], None),
        ] {
            let mut code = set_static_s(24, LINEAR_CLAMP_S);
            code.extend(&ctrl);
            code.extend(&sample);
            code.extend(&endpgm);
            let (insts, leaders) = decode_all(&code);
            assert!(
                constant_samplers(&insts, &leaders, true).is_empty(),
                "unmodeled control transfer must fall back to block-local and not carry S# across"
            );
        }
    }

    #[test]
    fn patch_ps_32bit_exports_preserves_vop3_pkrtz_with_clamp() {
        let enc = |n, e, f: &[(&str, u64)], lit| rdna2::encode(n, e, f, lit).unwrap();
        let make_prog = |clamp: u64| {
            let mut code = enc(
                "V_CVT_PKRTZ_F16_F32",
                "ENC_VOP3",
                &[("VDST", 0), ("SRC0", 256 + 1), ("SRC1", 256 + 2), ("CLAMP", clamp)],
                None,
            );
            code.extend(enc(
                "EXP",
                "ENC_EXP",
                &[("TGT", 0), ("EN", 0x3), ("COMPR", 1), ("DONE", 1), ("VM", 1), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0)],
                None,
            ));
            code.extend(enc("S_ENDPGM", "ENC_SOPP", &[], None));
            decode_all(&code).0
        };
        let mut map = [None; 8];
        map[0] = Some(0);

        let mut clamped = make_prog(1);
        patch_ps_32bit_exports(&mut clamped, 1, &map);
        assert_eq!(clamped[1].inst.name, "EXP");
        assert_eq!(rdna2::field_value(clamped[1].enc, &clamped[1].words, "COMPR"), Some(1), "CLAMP=1 VOP3 PKRTZ must stay compressed");

        let mut unclamped = make_prog(0);
        patch_ps_32bit_exports(&mut unclamped, 1, &map);
        assert_eq!(rdna2::field_value(unclamped[1].enc, &unclamped[1].words, "COMPR"), Some(0), "CLAMP=0 VOP3 PKRTZ must expand to 32-bit");
    }
}
