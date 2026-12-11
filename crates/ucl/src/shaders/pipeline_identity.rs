//! The roots and the cache identity of a pipeline, and the builds in flight.
use super::*;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum PipelineRoot {
    Whole,
    DirectChain,
    IndirectChain,
}

pub(super) fn split_piece_roots(prewarm_indirect: bool) -> &'static [PipelineRoot] {
    if prewarm_indirect {
        &[PipelineRoot::DirectChain, PipelineRoot::IndirectChain]
    } else {
        &[PipelineRoot::DirectChain]
    }
}

/// Whether startup preparation builds a split program's dispatch chain once its whole form was
/// tried: not when the whole was built and its driver blob is on disk. The runtime then takes the
/// whole (`CachedWhole`) and never builds the chain, for direct and indirect dispatches alike.
pub(super) fn chain_needed(whole_built: bool, blob_on_disk: bool) -> bool {
    !(whole_built && blob_on_disk)
}

pub(super) fn split_whole_roots(prewarm_indirect: bool) -> &'static [PipelineRoot] {
    if prewarm_indirect {
        &[PipelineRoot::DirectChain, PipelineRoot::IndirectChain]
    } else {
        &[]
    }
}

pub(super) fn required_piece_workers(piece_count: usize, root: PipelineRoot) -> usize {
    if root == PipelineRoot::IndirectChain { piece_count.min(2) } else { 1 }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) struct PipelineCacheIdentity {
    dxil_len: usize,
    dxil_hash_a: u64,
    dxil_hash_b: u64,
    flags: i32,
    node_mask: u32,
    root: PipelineRoot,
    sampler_words: Vec<u32>,
    cache_path: Option<PathBuf>,
}

impl PipelineCacheIdentity {
    pub(super) fn new(
        dxil: &[u8],
        flags: i32,
        node_mask: u32,
        root: PipelineRoot,
        sampler_words: Vec<u32>,
        cache_path: Option<PathBuf>,
    ) -> Self {
        let mut alt = 0x9e37_79b9_7f4a_7c15u64;
        for &byte in dxil {
            alt ^= u64::from(byte);
            alt = alt.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        Self {
            dxil_len: dxil.len(),
            dxil_hash_a: shader::fnv64(dxil),
            dxil_hash_b: alt,
            flags,
            node_mask,
            root,
            sampler_words,
            cache_path,
        }
    }
}

#[derive(Default)]
pub(super) struct InflightBuilds {
    pub(super) active: HashSet<PipelineCacheIdentity>,
}

pub(super) struct InflightGuard<'a> {
    state: &'a (Mutex<InflightBuilds>, std::sync::Condvar),
    id: PipelineCacheIdentity,
}

impl<'a> InflightGuard<'a> {
    pub(super) fn enter(state: &'a (Mutex<InflightBuilds>, std::sync::Condvar), id: PipelineCacheIdentity) -> Self {
        let mut builds = state.0.lock().unwrap_or_else(|e| e.into_inner());
        while builds.active.contains(&id) {
            builds = state.1.wait(builds).unwrap_or_else(|e| e.into_inner());
        }
        builds.active.insert(id.clone());
        Self { state, id }
    }
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        let mut builds = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        builds.active.remove(&self.id);
        self.state.1.notify_all();
    }
}
