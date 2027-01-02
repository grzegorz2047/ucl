//! Direct DXIL emission: console GPU code → DXIL containers without HLSL or
//! DXC. Design and roadmap: `docs/specs/2026-11-24-direct-dxil.md`.
//!
//! Layers, bottom up:
//! * [`bitstream`] — LLVM bitstream writer (unabbreviated records only);
//! * [`module`] — an LLVM 3.7 module (types, constants, one entry function,
//!   metadata) and its bitcode;
//! * [`shader`] — DXIL on top: `dx.op` intrinsics, resource handles,
//!   entry-point metadata, shader flags;
//! * [`container`] — the DXBC container (`SFI0`, signatures, `PSV0`,
//!   `DXIL`) and its digest, so no SDK DLL is needed at run time;
//! * [`validate`] — `dxil.dll` validator and DXC disassembler as test oracles.

pub mod bitstream;
pub mod cfg;
mod compact;
pub mod container;
pub mod coverage;
pub mod graphics;
pub mod kernel;
mod lanes;
pub(crate) use lanes::has_global_store_and_load;
pub(crate) use lanes::code_has_s_barrier;
mod mask_exchange;
pub mod lower;
pub mod lower_direct_mesh;
mod lower_geom;
mod lower_gfx;
pub(crate) mod lower_image;
mod lower_mem;
pub(crate) use lower_mem::{
    code_uses_native_16bit_store, code_uses_subdword_store,
    compute_blob_uses_native_16bit_store, compute_blob_uses_subdword_store,
    stage_blob_uses_native_16bit_store, stage_blob_uses_subdword_store,
};
mod lower_round;
mod lower_valu;
mod lower_wide;
mod lower_window;
pub(crate) mod single_window;
pub mod module;
pub mod ops;
pub mod ops_core;
mod prelude;
pub(crate) use prelude::{
    ps_direct_mrt_export_enabled, ps_early_z_enabled, ps_fast_f16_rtz_enabled,
    ps_fast_mul_legacy_enabled, ps_heap_flat_enabled, ps_hoist_loop_handles_enabled,
    ps_uniform_handles_enabled,
};
mod pure_lane;
pub(crate) use pure_lane::code_is_pure_lane_split_eligible;
pub mod reload;
pub mod shader;
pub mod ssa;
pub mod validate;
mod waterfall;

#[cfg(test)]
mod compact_tests;
#[cfg(test)]
mod core_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod ops_tests;
#[cfg(test)]
mod bitreader_tests;
#[cfg(test)]
mod robustness_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod msaa_tests;
#[cfg(test)]
mod round_tests;
#[cfg(test)]
mod geometry_tests;
#[cfg(test)]
mod select_tests;
#[cfg(test)]
mod nv_visuals_tests;
