#![cfg(feature = "t-d3d12x-vram")]
use super::*;
use std::time::{Duration, Instant};

mod alias_mosaic;
mod aliasing;
mod arenas;
mod before_execute;
mod deferred;
mod local_budget;
mod mip_trim;
mod page_textures;
mod reserved_pool;
mod retirement;
mod rgb9e5_probe;
mod texel_ranges;
mod tile_pools;
mod tracked_views;
mod compaction_and_eviction;

/// A placement's arena id, with heaps numbered as they are made.
fn take(a: &mut Arenas<u32>, va: usize, bytes: usize, align: usize, now: Instant) -> u64 {
    let n = a.list.len() as u32;
    a.take_for(1, va, bytes, align, now, |_, _| Some(n)).0.unwrap().2
}
