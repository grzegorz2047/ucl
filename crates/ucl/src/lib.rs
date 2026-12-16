//! UCL — Xbox Series X|S → Windows compatibility layer.

// Function → address casts are the whole point of an import resolver.
#![allow(function_casts_as_integer)]

/// The system allocator, with a ballast freed when it fails and a report of what failed.
#[global_allocator]
static ALLOC: alloc_guard::Global = alloc_guard::GLOBAL;

#[macro_use]
pub mod log;
pub mod alloc_guard;
pub mod child_job;
pub mod manifest;
pub(crate) mod cli;
pub mod config;
pub mod debug_tools;
pub mod disasm;
pub mod dxcache_trim;
pub mod eh;
pub mod gpu;
pub mod hle;
pub mod hooks;
pub mod host;
pub mod insn;
pub mod inspect;
pub mod launcher;
#[path = "../../../library/library.rs"]
pub mod library;
#[path = "../../../library/library_art.rs"]
pub mod library_art;
#[path = "../../../library/library_gog.rs"]
pub mod library_gog;
#[path = "../../../library/library_i18n.rs"]
pub mod library_i18n;
#[path = "../../../library/library_web.rs"]
pub mod library_web;
pub mod loader;
pub mod modules;
pub mod mutant;
pub mod pe;
pub mod preflight;
pub mod ram_budget;
pub mod ram_telemetry;
pub mod report;
pub mod resolver;
pub mod rpf;
mod rpf_probe;
pub mod shaders;
#[cfg(test)]
mod source_hash;
pub mod stall;
pub mod state;
pub mod stubs;
pub mod tls;
pub mod util;
pub mod vfs;
pub mod vfs_hooks;
pub mod watch_u32;
