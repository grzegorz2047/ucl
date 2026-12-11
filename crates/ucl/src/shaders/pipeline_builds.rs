//! Building the pipelines of a corpus into the driver's cache: the threads and their cap.
use super::*;

/// `--precompile`: translate every VS / PS / MS / CS program and compile it into the DXIL cache
/// (`recomp::dxc::cache_dir()`), matching the runtime path so a title does not translate or run
/// DXC on first use. CS and standalone VS / PS variants also warm the runtime's `translated/v2`
/// cache (including the direct graphics backend). Resumable: cached programs are skipped. GS
/// halves need their pipeline partner and are left to the runtime.
/// The options are the runtime's: `windows` memory windows as a title's unified memory has
/// (`pso::mem_windows`, 4; `--windows 1` for a title without it), and the split wave64 form when
/// this machine's GPU (`UCL_ADAPTER`) runs 32-lane waves. Still different at run time: a paired
/// PS follows its VS's static samplers (only sampler base 0 can be known here), and the mesh
/// pass-through is built with its pixel shader.
/// `--pipelines`: each compute program's pipeline made on the GPU as a title's would be (UCL's
/// ABI root signature with its static samplers). Save the driver's compiled blob in the same
/// cache the runtime reads at startup. Nothing runs on the GPU.
/// Programs whose DXIL is over `UCL_PIPELINE_MAX_KB` (8 MiB by default; 0 turns the cap off)
/// and that have no blob yet are counted as capped and left to the runtime: their driver
/// compile takes tens of minutes and gigabytes, and stopped the pass on the biggest programs
/// (the > 8 MB HLSL programs DXC compiles at `-O0`, #1269).
pub(super) struct Pipelines {
    pub(super) dev: windows::Win32::Graphics::Direct3D12::ID3D12Device,
    pub(super) scope: crate::hle::d3d12x::real::driver_cache::DriverCacheScope,
    signatures: Mutex<std::collections::HashMap<(PipelineRoot, Vec<u32>), windows::Win32::Graphics::Direct3D12::ID3D12RootSignature>>,
    pub(super) warm_blobs: Option<warm_blobs::Verified>,
    /// `CreateComputePipelineState` calls, with and without a blob
    #[cfg(test)]
    pub(super) native_creates: AtomicUsize,
    pub(super) verified: AtomicUsize,
    pub(super) made: AtomicUsize,
    pub(super) refused: AtomicUsize,
    pub(super) device_lost: AtomicBool,
    pub(super) reused: AtomicUsize,
    /// Successful uncached native creations (as distinct from accepted saved blobs).
    pub(super) created: AtomicUsize,
    /// What durable artifact, if any, each successful uncached creation produced.
    pub(super) persistence: PersistenceCounters,
    persistence_warned: AtomicBool,
    /// pipelines an OS-backed claim proves another preparation process is already building
    pub(super) elsewhere: AtomicUsize,
    pub(super) split_programs: AtomicUsize,
    pub(super) split_pieces: AtomicUsize,
    pub(super) indirect_programs: AtomicUsize,
    /// programs over `max_dxil` with no blob yet, and their DXIL bytes
    pub(super) capped: AtomicUsize,
    pub(super) capped_bytes: AtomicUsize,
    /// intra-process builds keyed by full pipeline cache identity, so duplicate threads wait
    /// rather than entering the driver together when the disk claim is unavailable
    inflight: (Mutex<InflightBuilds>, std::sync::Condvar),
    /// driver compiles running and the most at once (`UCL_PIPELINE_THREADS`, 4): each of the
    /// biggest takes ~1.5 GB in the driver – fifteen at once took 24 GB
    running: (Mutex<usize>, std::sync::Condvar),
    pub(super) most: usize,
    /// DXIL bytes a pipeline is still handed to the driver (`UCL_PIPELINE_MAX_KB`, 8 MiB; 0: off)
    pub(super) max_dxil: usize,
    #[cfg(test)]
    pub(super) cache_dir: Option<PathBuf>,
}

/// `UCL_PIPELINE_MAX_KB`: the KiB of DXIL `--pipelines` still compiles (default 8 MiB; 0: no
/// cap). Above it sit the programs whose driver compile takes tens of minutes and gigabytes —
/// the > 8 MB HLSL programs DXC compiles at `-O0` (#1269) — and they hang the pass.
pub(super) fn pipeline_cap_kb(set: Option<&str>) -> usize {
    set.and_then(|v| v.parse().ok()).unwrap_or(8192)
}

pub(super) fn default_pipeline_threads(cores: usize, memory_gb: Option<u64>) -> usize {
    let by_memory = memory_gb.map_or(4, |gb| (gb / 2) as usize);
    cores.min(by_memory).clamp(1, 32)
}

/// Default per-process driver pipeline-compile thread count across `outer_workers` concurrent
/// preparation processes. Single-process callers (`outer_workers <= 1`) use
/// `default_pipeline_threads`; multi-worker preparation splits the cross-process budget across
/// `outer_workers` and caps each worker to `1..=4` so multiple worker processes cannot multiply
/// into `outer_workers * (RAM_GB / 2)` concurrent driver compiles on 16 GiB hosts.
pub(super) fn default_pipeline_threads_for_workers(
    cores: usize,
    memory_gb: Option<u64>,
    outer_workers: usize,
) -> usize {
    let total = default_pipeline_threads(cores, memory_gb);
    if outer_workers > 1 {
        (total / outer_workers).clamp(1, 4)
    } else {
        total
    }
}

/// Infer the number of concurrent preparation worker processes from environment hints so direct
/// callers or sliced workers without an explicit `UCL_PIPELINE_THREADS` still stay bounded.
pub(super) fn inferred_outer_workers(
    outer_workers_env: Option<&str>,
    slice_env: Option<&str>,
    prepare_workers_env: Option<&str>,
    has_parent: bool,
) -> usize {
    if let Some(n) = outer_workers_env
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        return n;
    }
    if has_parent || slice_env.is_some() {
        if let Some(n) = prepare_workers_env
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
        {
            return n;
        }
    }
    if let Some((_, total)) = precompile_slice(false, slice_env) {
        return total.max(1);
    }
    if has_parent { 2 } else { 1 }
}

pub(super) fn pipeline_threads() -> usize {
    if let Some(threads) = std::env::var("UCL_PIPELINE_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        return threads.max(1);
    }
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut memory: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    memory.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    let memory_gb = (unsafe { GlobalMemoryStatusEx(&mut memory) } != 0).then_some(memory.ullTotalPhys >> 30);
    let outer_workers = inferred_outer_workers(
        std::env::var("UCL_PREPARE_OUTER_WORKERS").ok().as_deref(),
        std::env::var("UCL_PRECOMPILE_SLICE").ok().as_deref(),
        std::env::var("UCL_PREPARE_WORKERS").ok().as_deref(),
        std::env::var_os("UCL_PRECOMPILE_PARENT").is_some(),
    );
    default_pipeline_threads_for_workers(cores, memory_gb, outer_workers)
}

/// Dispatch-chain piece roots that `prepare_compiled_compute` prepares after attempting
/// `PipelineRoot::Whole`. Never re-compiles `program.dxil` under `DirectChain`/`IndirectChain`:
/// when `Whole` succeeded and persisted on disk, the runtime loads `CachedWhole` directly;
/// when `Whole` failed or could not persist on disk, compiling the chain pieces alone avoids
/// compiling the whole DXIL a second time under a chain root.
pub(super) fn prepare_chain_fallback_roots(
    whole_ok: bool,
    whole_on_disk: bool,
    prewarm_indirect: bool,
) -> &'static [PipelineRoot] {
    if chain_needed(whole_ok, whole_on_disk) {
        split_piece_roots(prewarm_indirect)
    } else {
        &[]
    }
}

/// Exact pipeline-library entry name for a compute pipeline, matching runtime
/// `compute_pso::compute_container_scoped` and `two_pass::finish_two_pass`.
pub(super) fn compute_library_name(
    dxil: &[u8],
    flags: i32,
    node_mask: u32,
    root: PipelineRoot,
    samplers: &[recomp::pso::StaticSampler],
) -> String {
    use crate::hle::d3d12x::real::driver_cache;
    match root {
        PipelineRoot::Whole => driver_cache::name_for_root_node(dxil, flags, false, samplers, node_mask),
        PipelineRoot::DirectChain => driver_cache::name_for_chain_root_node(
            dxil,
            flags,
            driver_cache::ChainRoot::DirectConstants,
            samplers,
            node_mask,
        ),
        PipelineRoot::IndirectChain => driver_cache::name_for_chain_root_node(
            dxil,
            flags,
            driver_cache::ChainRoot::IndirectCbv,
            samplers,
            node_mask,
        ),
    }
}

#[derive(Default)]
pub(super) struct ComputeConsolidateCounts {
    pub(super) from_blob: usize,
    pub(super) skipped_missing: usize,
    pub(super) skipped_refused: usize,
    pub(super) capped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConsolidateOutcome {
    StoredImported,
    StoredFromBlob,
    Duplicate,
    MissingBlob,
    RefusedBlob,
    Capped,
}

// D3D12 devices and root signatures are free-threaded
unsafe impl Sync for Pipelines {}

impl Pipelines {
    pub(super) fn new() -> Result<Pipelines, String> { Self::for_adapter("auto") }

    pub(super) fn for_adapter(adapter: &str) -> Result<Pipelines, String> {
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| e.to_string())?;
            let sel = crate::gpu::adapter::Selector::from_env_or(adapter);
            let (dev, vendor) = if sel == crate::gpu::adapter::Selector::Warp {
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().map_err(|e| e.to_string())?;
                let dev = crate::gpu::adapter::LEVELS
                    .iter()
                    .find_map(|&lvl| crate::gpu::agility::create_device(&warp, lvl).ok())
                    .ok_or_else(|| "D3D12 device (WARP)".to_string())?;
                (dev, 0)
            } else {
                let candidates = crate::gpu::adapter::candidates(&factory, &sel);
                if candidates.is_empty() {
                    return Err(crate::gpu::adapter::no_match(&factory, &sel));
                }
                let created = crate::gpu::adapter::create_device(&factory, &candidates)?;
                (created.device, created.vendor)
            };
            crate::hle::d3d12x::real::driver_cache::note_vendor(vendor);
            crate::gpu::dxil::kernel::note_target_vendor(vendor);
            let scope = crate::hle::d3d12x::real::preparation_driver_cache_scope(&dev);
            let mut signatures = std::collections::HashMap::new();
            if let Ok(rs) = recomp::pso::abi_root_signature_with(&dev, true, &[]) {
                signatures.insert((PipelineRoot::Whole, Vec::new()), rs);
            }
            for &sampler in crate::hle::d3d12x::real::canonical_preprime_samplers() {
                let words: Vec<u32> = sampler.0.iter().copied().chain([sampler.1 as u32]).collect();
                if let Ok(rs) = recomp::pso::abi_root_signature_with(&dev, true, &[sampler]) {
                    signatures.insert((PipelineRoot::Whole, words), rs);
                }
            }
            let most = pipeline_threads();
            let max_dxil = pipeline_cap_kb(std::env::var("UCL_PIPELINE_MAX_KB").ok().as_deref()).saturating_mul(1024);
            Ok(Pipelines {
                dev,
                scope,
                signatures: Mutex::new(signatures),
                warm_blobs: None,
                #[cfg(test)]
                native_creates: AtomicUsize::new(0),
                verified: AtomicUsize::new(0),
                made: AtomicUsize::new(0),
                refused: AtomicUsize::new(0),
                device_lost: AtomicBool::new(false),
                reused: AtomicUsize::new(0),
                created: AtomicUsize::new(0),
                persistence: PersistenceCounters::default(),
                persistence_warned: AtomicBool::new(false),
                elsewhere: AtomicUsize::new(0),
                split_programs: AtomicUsize::new(0),
                split_pieces: AtomicUsize::new(0),
                indirect_programs: AtomicUsize::new(0),
                capped: AtomicUsize::new(0),
                capped_bytes: AtomicUsize::new(0),
                inflight: (Mutex::new(InflightBuilds::default()), std::sync::Condvar::new()),
                running: (Mutex::new(0), std::sync::Condvar::new()),
                most,
                max_dxil,
                #[cfg(test)]
                cache_dir: None,
            })
        }
    }

    /// The compute pipeline of `c` (made and released). When direct translation split the program
    /// into a dispatch chain of at least two pieces, each piece is built and cached under the
    /// dispatch-chain root signature (`.chain.pso`) as the runtime does (`dispatch_chain::build`),
    /// instead of the unsplit whole container.
    pub(super) fn make(&self, c: &recomp::pso::Compiled) {
        self.make_selected(c, false, None);
    }

    #[cfg(test)]
    pub(super) fn make_with_cache_path(&self, c: &recomp::pso::Compiled, path_override: Option<PathBuf>) {
        self.make_selected(c, false, path_override);
    }

    pub(super) fn make_selected(&self, c: &recomp::pso::Compiled, prewarm_indirect: bool, path_override: Option<PathBuf>) {
        if path_override.is_none() {
            if let Some(chain) = c.dispatch_chain.as_deref().filter(|chain| chain.pieces.len() >= 2) {
                self.split_programs.fetch_add(1, Ordering::Relaxed);
                self.split_pieces.fetch_add(chain.pieces.len(), Ordering::Relaxed);
                for &root in split_piece_roots(prewarm_indirect) {
                    self.make_chain_pieces(&chain.pieces, &c.samplers, root);
                }
                if prewarm_indirect {
                    self.indirect_programs.fetch_add(1, Ordering::Relaxed);
                    for &root in split_whole_roots(true) {
                        self.make_one(&c.dxil, &c.samplers, root, None);
                    }
                }
                return;
            }
        }
        self.make_one(&c.dxil, &c.samplers, PipelineRoot::Whole, path_override);
    }

    pub(super) fn prepare_compute(&self, blob: &[u8], windows: u32, prewarm_indirect: bool) -> Result<(), String> {
        let split = recomp::pso::wave32_only_for_device(&self.dev);
        let program = recomp::pso::console_to_dxil_in(blob, recomp::pso::Stage::Compute, 0, split, windows)?;
        self.prepare_compiled_compute(&program, prewarm_indirect)
    }

    pub(super) fn prepare_compiled_compute(&self, program: &recomp::pso::Compiled, prewarm_indirect: bool) -> Result<(), String> {
        let whole = self.make_required(&program.dxil, &program.samplers, PipelineRoot::Whole, None, true);
        let Some(chain) = program.dispatch_chain.as_deref().filter(|c| c.pieces.len() >= 2) else { return whole };
        let on_disk = whole.is_ok() && self.whole_blob_path(&program.dxil, &program.samplers).is_some_and(|p| p.is_file());
        let fallback_roots = prepare_chain_fallback_roots(whole.is_ok(), on_disk, prewarm_indirect);
        if fallback_roots.is_empty() {
            return Ok(());
        }
        if let Err(e) = &whole {
            crate::xlog_info!("Shader preparation: {e}; the program's dispatch chain is prepared instead");
        }
        // Build only the dispatch-chain pieces on fallback; do NOT compile `&program.dxil` a
        // second time under `DirectChain` / `IndirectChain` after `PipelineRoot::Whole` was
        // already attempted above.
        for &root in fallback_roots {
            self.make_chain_pieces_required(&chain.pieces, &program.samplers, root)?;
        }
        Ok(())
    }

    /// Where `make_required` keeps the driver blob of `dxil` under the ABI root: the blob the
    /// runtime's `CachedWhole` loads for a split program.
    fn whole_blob_path(&self, dxil: &[u8], samplers: &[recomp::pso::StaticSampler]) -> Option<PathBuf> {
        use crate::hle::d3d12x::real::driver_cache;
        #[cfg(test)]
        if let Some(dir) = self.cache_dir.as_deref() {
            return driver_cache::scoped_name_for_root(dxil, 0, false, samplers, self.scope)
                .map(|name| dir.join(name));
        }
        driver_cache::path_for_root(dxil, 0, false, samplers, self.scope)
    }

    fn make_chain_pieces_required(&self, pieces: &[Vec<u8>], samplers: &[recomp::pso::StaticSampler],
                                  root: PipelineRoot) -> Result<(), String> {
        let largest = pieces.iter().map(Vec::len).max().unwrap_or(0);
        let workers = crate::hle::d3d12x::real::piece_builds_at_once(pieces.len(), largest);
        if workers <= 1 {
            for piece in pieces {
                self.make_required(piece, samplers, root, None, true)?;
            }
            return Ok(());
        }

        let next = AtomicUsize::new(0);
        let failure = Mutex::new(None);
        std::thread::scope(|scope| {
            for k in 0..workers {
                // the driver builds each piece on this thread: the workers' stack too
                worker_thread(format!("ucl-pipeline-piece-{k}")).spawn_scoped(scope, || loop {
                    if failure.lock().unwrap_or_else(|e| e.into_inner()).is_some() { break }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(piece) = pieces.get(i) else { break };
                    if let Err(error) = self.make_required(piece, samplers, root, None, true) {
                        let mut first = failure.lock().unwrap_or_else(|e| e.into_inner());
                        if first.is_none() { *first = Some(error) }
                        break;
                    }
                }).expect("a pipeline piece thread");
            }
        });
        failure.into_inner().unwrap_or_else(|e| e.into_inner()).map_or(Ok(()), Err)
    }

    fn make_chain_pieces(&self, pieces: &[Vec<u8>], samplers: &[recomp::pso::StaticSampler], root: PipelineRoot) {
        let workers = pieces.len().min(self.most);
        if workers <= 1 {
            for piece in pieces {
                self.make_one(piece, samplers, root, None);
            }
        } else {
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for k in 0..workers {
                    // the driver builds each piece on this thread: the workers' stack too
                    worker_thread(format!("ucl-pipeline-piece-{k}")).spawn_scoped(s, || loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(piece) = pieces.get(i) else { break };
                        self.make_one(piece, samplers, root, None);
                    }).expect("a pipeline piece thread");
                }
            });
        }
    }

    fn get_or_create_root_signature(
        &self,
        root: PipelineRoot,
        samplers: &[recomp::pso::StaticSampler],
        sampler_words: &[u32],
    ) -> Result<windows::Win32::Graphics::Direct3D12::ID3D12RootSignature, String> {
        let key = (root, sampler_words.to_vec());
        let mut g = self.signatures.lock().unwrap();
        if let Some(rs) = g.get(&key) {
            return Ok(rs.clone());
        }
        let created = match root {
            PipelineRoot::Whole => recomp::pso::abi_root_signature_with(&self.dev, true, samplers),
            PipelineRoot::DirectChain => recomp::pso::dispatch_chain_root_signature(&self.dev, samplers),
            PipelineRoot::IndirectChain => recomp::pso::dispatch_chain_indirect_root_signature(&self.dev, samplers),
        };
        match created {
            Ok(rs) => {
                g.insert(key, rs.clone());
                Ok(rs)
            }
            Err(e) => {
                if unsafe { self.dev.GetDeviceRemovedReason() }.is_err() {
                    self.device_lost.store(true, Ordering::Release);
                }
                Err(format!("Creating compute root signature: {e}"))
            }
        }
    }

    /// Pack a single already-cached compute PSO (from `previous` `.plib` or an on-disk scoped
    /// driver blob) into the active `pipeline_library` builder without ever issuing an uncached
    /// cold driver compile.
    fn consolidate_cached_compute_one(
        &self,
        dxil: &[u8],
        samplers: &[recomp::pso::StaticSampler],
        root: PipelineRoot,
        soft_limit_bytes: u64,
    ) -> Result<ConsolidateOutcome, String> {
        use crate::hle::d3d12x::real::driver_cache;
        use windows::Win32::Graphics::Direct3D12::*;

        struct OwnedComputeDesc(D3D12_COMPUTE_PIPELINE_STATE_DESC);
        impl Drop for OwnedComputeDesc {
            fn drop(&mut self) {
                drop(unsafe { std::mem::ManuallyDrop::take(&mut self.0.pRootSignature) });
            }
        }

        if self.device_lost.load(Ordering::Acquire) {
            let reason = unsafe { self.dev.GetDeviceRemovedReason() }
                .err()
                .map_or_else(|| "D3D12 device removed".to_string(), |e| e.to_string());
            return Err(format!("D3D12 device removed: {reason}"));
        }
        let library_name = compute_library_name(dxil, 0, 0, root, samplers);
        if pipeline_library::contains_building_name(&library_name) {
            return Ok(ConsolidateOutcome::Duplicate);
        }
        if pipeline_library::current_serialized_size() as u64 >= soft_limit_bytes {
            return Ok(ConsolidateOutcome::Capped);
        }
        let sampler_words: Vec<u32> = samplers
            .iter()
            .flat_map(|(w, cmp)| w.iter().copied().chain([*cmp as u32]))
            .collect();
        let rs = self.get_or_create_root_signature(root, samplers, &sampler_words)?;
        let mut desc = OwnedComputeDesc(D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(rs)),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            ..Default::default()
        });
        if let Some(pso) = pipeline_library::load_compute(&library_name, &desc.0) {
            pipeline_library::store(library_name, &pso)?;
            drop(pso);
            return Ok(ConsolidateOutcome::StoredImported);
        }
        let path = match root {
            PipelineRoot::Whole => driver_cache::path_for_root(dxil, 0, false, samplers, self.scope),
            PipelineRoot::DirectChain => driver_cache::path_for_chain_root_node(
                dxil,
                0,
                driver_cache::ChainRoot::DirectConstants,
                samplers,
                0,
                self.scope,
            ),
            PipelineRoot::IndirectChain => driver_cache::path_for_chain_root_node(
                dxil,
                0,
                driver_cache::ChainRoot::IndirectCbv,
                samplers,
                0,
                self.scope,
            ),
        };
        let Some(loaded) = path.as_deref().and_then(|p| driver_cache::load_scoped(p, self.scope)) else {
            return Ok(ConsolidateOutcome::MissingBlob);
        };
        let blob = loaded.shared();
        desc.0.CachedPSO = D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: blob.as_ptr().cast(),
            CachedBlobSizeInBytes: blob.len(),
        };
        match unsafe { self.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc.0) } {
            Ok(pso) => {
                pipeline_library::store(library_name, &pso)?;
                drop(pso);
                Ok(ConsolidateOutcome::StoredFromBlob)
            }
            Err(_) => {
                if unsafe { self.dev.GetDeviceRemovedReason() }.is_err() {
                    self.device_lost.store(true, Ordering::Release);
                }
                Ok(ConsolidateOutcome::RefusedBlob)
            }
        }
    }

    /// Pack a compiled compute program's already-cached whole form (or, when no whole blob is
    /// available for a split program, its already-cached chain forms) into the active local
    /// pipeline library. Never issues an uncached cold compile.
    pub(super) fn consolidate_compiled_compute(
        &self,
        program: &recomp::pso::Compiled,
        prewarm_indirect: bool,
        soft_limit_bytes: u64,
        counts: &mut ComputeConsolidateCounts,
    ) -> Result<(), String> {
        let whole = self.consolidate_cached_compute_one(
            &program.dxil,
            &program.samplers,
            PipelineRoot::Whole,
            soft_limit_bytes,
        )?;
        match whole {
            ConsolidateOutcome::StoredImported | ConsolidateOutcome::Duplicate => return Ok(()),
            ConsolidateOutcome::StoredFromBlob => {
                counts.from_blob += 1;
                return Ok(());
            }
            ConsolidateOutcome::Capped => {
                counts.capped = true;
                return Ok(());
            }
            ConsolidateOutcome::MissingBlob | ConsolidateOutcome::RefusedBlob => {}
        }
        let Some(chain) = program.dispatch_chain.as_deref().filter(|c| c.pieces.len() >= 2) else {
            match whole {
                ConsolidateOutcome::MissingBlob => counts.skipped_missing += 1,
                ConsolidateOutcome::RefusedBlob => counts.skipped_refused += 1,
                _ => {}
            }
            return Ok(());
        };
        let direct_whole = self.consolidate_cached_compute_one(
            &program.dxil,
            &program.samplers,
            PipelineRoot::DirectChain,
            soft_limit_bytes,
        )?;
        match direct_whole {
            ConsolidateOutcome::StoredImported | ConsolidateOutcome::Duplicate => return Ok(()),
            ConsolidateOutcome::StoredFromBlob => {
                counts.from_blob += 1;
                return Ok(());
            }
            ConsolidateOutcome::Capped => {
                counts.capped = true;
                return Ok(());
            }
            ConsolidateOutcome::MissingBlob | ConsolidateOutcome::RefusedBlob => {}
        }
        for &root in split_piece_roots(prewarm_indirect) {
            if root == PipelineRoot::IndirectChain {
                match self.consolidate_cached_compute_one(
                    &program.dxil,
                    &program.samplers,
                    PipelineRoot::IndirectChain,
                    soft_limit_bytes,
                )? {
                    ConsolidateOutcome::StoredFromBlob => counts.from_blob += 1,
                    ConsolidateOutcome::Capped => {
                        counts.capped = true;
                        return Ok(());
                    }
                    ConsolidateOutcome::StoredImported
                    | ConsolidateOutcome::Duplicate
                    | ConsolidateOutcome::MissingBlob
                    | ConsolidateOutcome::RefusedBlob => {}
                }
            }
            for piece in &chain.pieces {
                match self.consolidate_cached_compute_one(
                    piece,
                    &program.samplers,
                    root,
                    soft_limit_bytes,
                )? {
                    ConsolidateOutcome::StoredFromBlob => counts.from_blob += 1,
                    ConsolidateOutcome::StoredImported | ConsolidateOutcome::Duplicate => {}
                    ConsolidateOutcome::MissingBlob => counts.skipped_missing += 1,
                    ConsolidateOutcome::RefusedBlob => counts.skipped_refused += 1,
                    ConsolidateOutcome::Capped => {
                        counts.capped = true;
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn make_one(&self, dxil: &[u8], samplers: &[recomp::pso::StaticSampler], root: PipelineRoot, path_override: Option<PathBuf>) {
        let _ = self.make_required(dxil, samplers, root, path_override, false);
    }

    fn make_required(&self, dxil: &[u8], samplers: &[recomp::pso::StaticSampler], root: PipelineRoot,
                     path_override: Option<PathBuf>, required: bool) -> Result<(), String> {
        use windows::Win32::Graphics::Direct3D12::*;
        if self.device_lost.load(Ordering::Acquire) {
            let reason = unsafe { self.dev.GetDeviceRemovedReason() }
                .err()
                .map_or_else(|| "D3D12 device removed".to_string(), |e| e.to_string());
            return Err(format!("D3D12 device removed: {reason}"));
        }
        let sampler_words: Vec<u32> = samplers
            .iter()
            .flat_map(|(w, cmp)| w.iter().copied().chain([*cmp as u32]))
            .collect();
        let key = (root, sampler_words.clone());
        let layout = self.warm_blobs.as_ref().map(|_| warm_blobs::digest(&key));
        let rs = match self.get_or_create_root_signature(root, samplers, &sampler_words) {
            Ok(rs) => rs,
            Err(e) => {
                self.refused.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(rs)),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
            ..Default::default()
        };
        use crate::hle::d3d12x::real::driver_cache;
        let library_name = compute_library_name(dxil, desc.Flags.0, desc.NodeMask, root, samplers);
        let path = path_override.or_else(|| {
            #[cfg(test)]
            if let Some(dir) = self.cache_dir.as_deref() {
                let name = match root {
                    PipelineRoot::Whole => driver_cache::scoped_name_for_root(dxil, desc.Flags.0, false, samplers, self.scope),
                    PipelineRoot::DirectChain => driver_cache::scoped_name_for_chain_root_node(
                        dxil, desc.Flags.0, driver_cache::ChainRoot::DirectConstants, samplers, desc.NodeMask, self.scope,
                    ),
                    PipelineRoot::IndirectChain => driver_cache::scoped_name_for_chain_root_node(
                        dxil, desc.Flags.0, driver_cache::ChainRoot::IndirectCbv, samplers, desc.NodeMask, self.scope,
                    ),
                };
                return name.map(|n| dir.join(n));
            }
            match root {
                PipelineRoot::Whole => driver_cache::path_for_root(dxil, desc.Flags.0, false, samplers, self.scope),
                PipelineRoot::DirectChain => driver_cache::path_for_chain_root_node(
                    dxil, desc.Flags.0, driver_cache::ChainRoot::DirectConstants, samplers, desc.NodeMask, self.scope,
                ),
                PipelineRoot::IndirectChain => driver_cache::path_for_chain_root_node(
                    dxil, desc.Flags.0, driver_cache::ChainRoot::IndirectCbv, samplers, desc.NodeMask, self.scope,
                ),
            }
        });
        let mut loaded = path.as_deref().and_then(|p| driver_cache::load_scoped(p, self.scope));
        let mut cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
        let receipt = self.warm_blobs.as_ref().zip(layout).zip(path.as_deref());
        if let (Some(((book, layout), path)), Some(blob)) = (receipt, cached.as_ref()) {
            if !pipeline_library::building() && book.contains(&warm_blobs::stamp(path, layout, blob)) {
                self.verified.fetch_add(1, Ordering::Relaxed);
                drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
                return Ok(());
            }
        }
        if let Some(pso) = pipeline_library::load_compute(&library_name, &desc) {
            self.reused.fetch_add(1, Ordering::Relaxed);
            let library = pipeline_library::store(library_name, &pso);
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            let done = self.made.fetch_add(1, Ordering::Relaxed) + 1;
            if done % 25 == 0 {
                eprintln!("  pipelines: {} made, {} refused", self.made.load(Ordering::Relaxed), self.refused.load(Ordering::Relaxed));
            }
            return library;
        }
        let over_cap = self.max_dxil != 0 && dxil.len() > self.max_dxil;
        // over the cap and no blob from an earlier run: the driver's compile of this one takes
        // tens of minutes and gigabytes; the pass finishes without it, and the runtime builds it
        // when a title needs the pipeline. `UCL_PIPELINE_MAX_KB` 0 turns the cap off.
        if cached.is_none() && over_cap {
            self.capped.fetch_add(1, Ordering::Relaxed);
            self.capped_bytes.fetch_add(dxil.len(), Ordering::Relaxed);
            drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
            return Err(format!("Compute DXIL exceeds the native pipeline size limit ({} bytes)", dxil.len()));
        }
        let identity = PipelineCacheIdentity::new(dxil, desc.Flags.0, desc.NodeMask, root, sampler_words, path.clone());
        let _inflight = InflightGuard::enter(&self.inflight, identity);
        // A valid blob may be used by many processes, but validation itself can fall through to
        // a full driver compile when the blob is stale. Claim before either path so only one
        // process can validate/rebuild/remove this exact cache entry at a time.
        let _claim = match path.as_deref() {
            Some(path) => match Claim::acquire(path) {
                ClaimAcquire::Acquired(claim) => Some(claim),
                ClaimAcquire::HeldElsewhere if required => None,
                ClaimAcquire::HeldElsewhere => {
                    self.elsewhere.fetch_add(1, Ordering::Relaxed);
                    drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
                    return Err("Another process is preparing this compute pipeline".into());
                }
                ClaimAcquire::Unavailable(e) => {
                    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        crate::xlog_warn!("Shader preparation: cannot coordinate claim for {}: {e}; building locally", path.display());
                    }
                    None
                }
            },
            None => None,
        };
        if _claim.is_some() {
            // The previous owner can publish and close between our first lookup and OPEN_ALWAYS.
            loaded = path.as_deref().and_then(|p| driver_cache::load_scoped(p, self.scope));
            cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
            if cached.is_none() && over_cap {
                self.capped.fetch_add(1, Ordering::Relaxed);
                self.capped_bytes.fetch_add(dxil.len(), Ordering::Relaxed);
                drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
                return Err(format!("Compute DXIL exceeds the native pipeline size limit ({} bytes)", dxil.len()));
            }
        }
        let _permit = RunningPermit::enter(&self.running, self.most);
        // (another process may have written the blob while this one waited for its turn)
        if cached.is_none() {
            loaded = path.as_deref().and_then(|p| driver_cache::load_scoped(p, self.scope));
            cached = loaded.as_ref().map(driver_cache::LoadedBlob::shared);
        }
        // (a blob is written where this process may write it: it claimed the pipeline, or the
        // blob there was handed to the driver)
        let persist_path = path.as_deref().filter(|_| _claim.is_some() || cached.is_some());
        let mut cached_refusal_hr: Option<crate::util::HRESULT> = None;
        let build = build_with_blob(
            cached.as_deref().map(Vec::as_slice),
            persist_path.is_some(),
            over_cap,
            |blob| {
                desc.CachedPSO = blob.map_or_else(Default::default, |b| D3D12_CACHED_PIPELINE_STATE { pCachedBlob: b.as_ptr().cast(), CachedBlobSizeInBytes: b.len() });
                #[cfg(test)]
                self.native_creates.fetch_add(1, Ordering::Relaxed);
                let res = unsafe { self.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
                if blob.is_some() {
                    if let Err(ref e) = res {
                        cached_refusal_hr = Some(e.code().0);
                    }
                }
                res
            },
            |pso| {
                DriverBlob::of(unsafe { pso.GetCachedBlob() }.ok()?)
            },
        );
        // A stale blob is not a usable cache hit: remove the file object that supplied it.
        if cached.is_some() {
            if matches!(build, BlobBuild::Made { reused: true, .. }) {
                driver_cache::record_outcome_accepted(driver_cache::BlobOrigin::Prefetch);
            } else {
                let kind = match root {
                    PipelineRoot::Whole => "offline-compute",
                    PipelineRoot::DirectChain => "offline-compute-chain",
                    PipelineRoot::IndirectChain => "offline-compute-indirect-chain",
                };
                driver_cache::record_outcome_refused(
                    driver_cache::BlobOrigin::Prefetch,
                    cached_refusal_hr.unwrap_or(crate::util::S_FALSE),
                    kind,
                    crate::gpu::shader::fnv64(dxil),
                    self.scope,
                );
                if let Some(loaded) = loaded.take() {
                    let _ = loaded.invalidate();
                }
            }
        } else {
            driver_cache::record_outcome_cold_miss(driver_cache::BlobOrigin::Prefetch);
        }
        let r = match build {
            // A stale blob is not a usable cache hit. Do not let its presence bypass the offline
            // size cap and start the expensive uncached driver compile.
            BlobBuild::Capped => {
                self.capped.fetch_add(1, Ordering::Relaxed);
                self.capped_bytes.fetch_add(dxil.len(), Ordering::Relaxed);
                drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
                return Err(format!("The cached compute pipeline was rejected and {} bytes of DXIL exceed the limit", dxil.len()));
            }
            BlobBuild::Made { pso, reused: true, .. } => {
                if let (Some(((book, layout), path)), Some(blob)) = (receipt, cached.as_ref()) {
                    book.record(warm_blobs::stamp(path, layout, blob));
                }
                self.reused.fetch_add(1, Ordering::Relaxed);
                Ok(pso)
            }
            BlobBuild::Made { pso, reused: false, replacement } => {
                let persistence = match (persist_path, replacement) {
                    (None, _) => PersistenceOutcome::Disabled,
                    (Some(_), None) => PersistenceOutcome::BlobUnavailable,
                    (Some(path), Some(blob)) => {
                        if driver_cache::write(path, blob.as_ref()) {
                            if let Some(((book, layout), _)) = receipt {
                                book.record(warm_blobs::stamp(path, layout, blob.as_ref()));
                            }
                            PersistenceOutcome::Saved
                        } else {
                            PersistenceOutcome::WriteFailed
                        }
                    }
                };
                record_fresh_creation(Some(persistence), &self.created, &self.persistence);
                if matches!(persistence, PersistenceOutcome::BlobUnavailable | PersistenceOutcome::WriteFailed)
                    && !self.persistence_warned.swap(true, Ordering::Relaxed)
                {
                    if let Some(path) = persist_path {
                        crate::xlog_warn!("Shader preparation: failed to persist driver blob {}; this pipeline will be rebuilt on the next run", path.display());
                    }
                }
                Ok(pso)
            }
            BlobBuild::Refused(e) => {
                if unsafe { self.dev.GetDeviceRemovedReason() }.is_err() {
                    self.device_lost.store(true, Ordering::Release);
                }
                Err(e)
            }
        };
        let library = match &r {
            Ok(pso) => pipeline_library::store(library_name, pso),
            Err(_) => Ok(()),
        };
        drop(std::mem::ManuallyDrop::into_inner(desc.pRootSignature));
        let done = match &r {
            Ok(_) => self.made.fetch_add(1, Ordering::Relaxed) + 1,
            Err(_) => self.refused.fetch_add(1, Ordering::Relaxed) + 1,
        };
        if done % 25 == 0 {
            eprintln!("  pipelines: {} made, {} refused", self.made.load(Ordering::Relaxed), self.refused.load(Ordering::Relaxed));
        }
        r.map(drop).map_err(|e| format!("Creating native compute pipeline ({} bytes of DXIL): {e}", dxil.len()))?;
        library
    }
}
