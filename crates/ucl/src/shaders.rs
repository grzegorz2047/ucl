//! `ucl shaders <file|folder> [--top N] [--json] [--recomp] [--compile N]` – statistics over
//! a shader corpus: formats, stages, FSSM variants and the RDNA2 instruction histogram that
//! sets the recompiler's priorities. Inputs: a single blob, a folder (e.g. `<data>\shaders\`)
//! or an RPF9 shader pack (records found by scanning, see `gpu::pack`). `--recomp`
//! translates every program to HLSL (kernel mode) and reports what is still missing;
//! `--compile N` also compiles N of the complete translations with DXC. `--export-hlsl`
//! writes deterministic compute HLSL, and `--measure-pso` times one exact driver compile.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::gpu::{dxbc, pack, rdna2, recomp, shader, xbox};
use crate::hle::d3d12x::gfx_records;
use crate::hle::d3d12x::pso_async::WORKER_STACK;
pub(crate) mod pso_corpus;
pub(crate) mod pipeline_library;
mod history_manifest;
mod warm_blobs;
mod warm_pack;
mod warm_library;
mod local_pipeline_library;
pub(crate) mod warm_replay;

mod warm_settings;
use warm_settings::*;

#[cfg(test)]
#[test]
fn warm_settings_ignore_worker_identity_but_keep_backend_changes() {
    let key = |entries: &[(&str, &str)]| warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
    let offline = key(&[("UCL_DIRECT_DXIL", "1")]);
    let worker = key(&[
        ("UCL_PRECOMPILE_PARENT", "812"), ("UCL_DXC_THREADS", "2"),
        ("UCL_HUGE_PSO_CONCURRENCY", "4"), ("UCL_PSO_AHEAD", "0"),
        ("UCL_PSO_PRELOAD", "0"), ("ucl_direct_dxil", "1"),
    ]);
    assert_eq!(offline, worker);
    assert_ne!(offline, key(&[("ucl_direct_dxil", "all")]));
}

#[cfg(test)]
#[test]
fn warm_settings_ignore_waits_watchdogs_and_traces_but_keep_pipeline_switches() {
    let key = |entries: &[(&str, &str)]| warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
    let plain = key(&[("UCL_DIRECT_DXIL", "1")]);
    let left_out = [
        ("UCL_PSO_WAIT_MS", "500"),
        ("UCL_GFX_PSO_WAIT_MS", "40"),
        ("UCL_HUGE_PSO_CONCURRENCY", "2"),
        ("UCL_HUGE_PSO_WANTED_CONCURRENCY", "3"),
        ("UCL_PSO_DISK_CACHE_MIN_MS", "100"),
        ("UCL_GPU_WAIT_TIMEOUT_MS", "9000"),
        ("UCL_WAIT_TIMEOUT_MS", "4000"),
        ("UCL_DUMP_TARGETS", "1"),
        ("UCL_DUMP_AFTER_S", "30"),
        ("UCL_THREAD_DUMP_AT", "60"),
        ("UCL_NETWORK", "0"),
        ("UCL_DRED", "pagefault"),
        ("UCL_PLACE_RETIRE", "0"),
        ("UCL_PLACE_CHECK", "1"),
        ("UCL_PREPARE_CACHE_ONLY", "1"),
        ("UCL_PREPARE_STRICT", "1"),
        ("ucl_trace_frame", "1"),
        ("UCL_TRACE_SHADERS", "0123456789abcdef"),
    ];
    for &knob in &left_out {
        assert_eq!(plain, key(&[("UCL_DIRECT_DXIL", "1"), knob]), "{} stays out of the key", knob.0);
    }
    let mut all = vec![("UCL_DIRECT_DXIL", "1")];
    all.extend(left_out);
    assert_eq!(plain, key(&all));
    assert_ne!(plain, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_PAGE_ALIAS", "1")]), "page alias stays in the key");
    assert_ne!(plain, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_TWO_PASS_DRAW", "vertices")]), "what a two-pass pipeline is made of stays in the key");
    assert_ne!(plain, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_NV_USER_ZERO_WORKAROUND", "0")]), "NV user-zero switch stays in the key");
    assert_ne!(plain, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_POINT_SAMPLE_BIAS", "0")]), "point sample bias switch stays in the key");
    assert_ne!(plain, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_EXACT_RCP", "0")]), "exact rcp switch stays in the key");
    assert_eq!(plain, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_TRACEX", "1")]), "unknown diagnostics stay cache-neutral until reviewed");
}

#[cfg(test)]
#[test]
fn warm_settings_are_canonical_and_only_hash_semantic_switches() {
    let key = |entries: &[(&str, &str)]| warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
    let a = key(&[("UCL_HEAP_WINDOWS", "1"), ("ucl_direct_dxil", "all")]);
    let b = key(&[("UCL_DIRECT_DXIL", "all"), ("UCL_HEAP_WINDOWS", "1")]);
    assert_eq!(a, b);
    assert_ne!(a, key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_HEAP_WINDOWS", "1")]));
    assert_eq!(a, key(&[("UCL_HEAP_WINDOWS", "1"), ("UCL_DIRECT_DXIL", "all"), ("UCL_NEW_LOG", "yes")]));
}

mod interface_stats;
use interface_stats::*;

mod recomp_stats;
use recomp_stats::*;

mod corpus_survey;
pub(crate) mod embedded_compute;
use corpus_survey::*;

mod options;
use options::*;

const PSO_PRECOMPILE_HELP: &str = "\
Usage: ucl pso-precompile <game folder | shaders.rpf> [--threads N] [--records FILE] [--used]\n\
Translates compute programs and prepares their driver pipeline cache before a run.\n\
  --threads N     maximum driver compiles at once\n\
  --records FILE  restrict preparation to hexadecimal record hashes or pipeline keys\n\
  --used          restrict preparation to keys from used-pipelines.txt\n";

/// Prepare the compute pipelines in a title's shader package before its run.
pub fn pso_precompile(game: &Path, args: &[String]) -> i32 {
    if matches!(game.to_str(), Some("--help" | "-h")) || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{PSO_PRECOMPILE_HELP}");
        return 0;
    }
    let Some(pack) = shader_package(game) else {
        eprintln!("ucl pso-precompile: no shaders.rpf in {}", game.display());
        return 2;
    };
    let mut all = vec!["--precompile".to_string(), "--pipelines".to_string()];
    all.extend(args.iter().cloned());
    run(&pack, &all)
}

/// Replay a captured PSO recipe directory (`UCL_PSO_RECIPE_DUMP`) offline into the driver-blob cache.
pub fn prewarm_recipes(dir: &Path, args: &[String]) -> i32 {
    prewarm_recipes::run(dir, args)
}

/// A title's shader package: the path itself when it is a file, else `shaders.rpf` in its folder.
fn shader_package(game: &Path) -> Option<PathBuf> {
    if game.is_file() {
        return Some(game.to_path_buf());
    }
    let pack = game.join("shaders.rpf");
    pack.is_file().then_some(pack)
}

pub fn run(path: &Path, args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--prewarm-recipes") {
        let filtered: Vec<String> = args
            .iter()
            .filter(|a| a.as_str() != "--prewarm-recipes")
            .cloned()
            .collect();
        return prewarm_recipes::run(path, &filtered);
    }
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("ucl shaders: {e}");
            return 2;
        }
    };
    let milestone = match (&opts.pso_manifest, opts.through_present) {
        (Some(manifest), Some(present)) => {
            let compatible = opts.precompile
                && opts.pipelines
                && opts.only.as_deref().is_none_or(|stage| stage.eq_ignore_ascii_case("cs"))
                && !opts.used_only
                && opts.records.is_none()
                && opts.limit == usize::MAX
                && opts.export_hlsl.is_none()
                && opts.measure_pso.is_none()
                && !opts.direct
                && !opts.prepare_corpus
                && !opts.graphics_records;
            if !compatible {
                eprintln!("use --precompile --pipelines --pso-manifest FILE --through-present N for a compute milestone");
                return 2;
            }
            Some((manifest.as_path(), present))
        }
        (None, None) => None,
        _ => {
            eprintln!("--pso-manifest and --through-present must be used together");
            return 2;
        }
    };
    if opts.prepare_corpus {
        if opts.split.is_some() || opts.limit != usize::MAX || opts.only.is_some() || opts.used_only {
            eprintln!("ucl shaders: --prepare-corpus requires all staged recipes and their recorded memory configuration");
            return 2;
        }
        let progress = LaunchPreparation { adapter: "auto".into(), ..Default::default() };
        let result = pso_corpus::discover(path)
            .and_then(|c| c.ok_or_else(|| "No pipeline corpus found in this title folder".to_string()))
            .and_then(|c| c.prepare_with_threads(&progress, opts.threads))
            .and_then(|_| progress.check_corpus_complete());
        return match result {
            Ok(()) => { println!("Prepared all {} discovered pipeline recipes", progress.done.load(Ordering::Acquire)); 0 }
            Err(e) => { eprintln!("ucl shaders: {e}"); 2 }
        };
    }
    // the runtime's memory windows: as many as a run has (`UCL_UMA_WINDOWS`) unless `--windows`
    // says, as its shaders take them (`runtime_windows`), as `--precompile`
    let runtime_windows = {
        let windows = opts.windows.map_or_else(crate::gpu::uma::configured_runtime_windows, |w| w as usize);
        let heap = windows > 1 && recomp::pso::heap_windows();
        if !recomp::valid_window_count(windows, heap) {
            eprintln!("ucl shaders: --windows {windows}: 1 to 4, or 8 or 16 with UCL_HEAP_WINDOWS=1");
            return 2;
        }
        let windows = windows as u32;
        move || runtime_windows(windows)
    };
    if opts.graphics_records {
        return graphics_worker(path, runtime_windows(), opts.threads);
    }
    let top = opts.top;
    let json = opts.json;
    let compile = opts.compile;
    let recomp_on = compile > 0 || opts.recomp;
    let iface_on = opts.iface;
    if let Some(m) = &opts.example {
        let _ = EXAMPLE_FOR.set(m.clone());
    }
    let t0 = std::time::Instant::now();

    let (input, what) = if let Some(stamp) = embedded_compute::worker_stamp() {
        let Some(input) = embedded_compute::reopen(path, &stamp).filter(|_| opts.precompile && opts.pipelines && embedded_compute::enabled()) else {
            eprintln!("ucl shaders: missing or changed embedded compute source");
            return 2;
        };
        (input, "embedded compute".to_string())
    } else if path.is_dir() {
        let mut files = Vec::new();
        collect_files(path, &mut files);
        let n = files.len();
        (Input::Files(files), format!("folder, {n} files"))
    } else {
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ucl shaders: {}: {e}", path.display());
                return 2;
            }
        };
        if data.starts_with(pack::RPF9_MAGIC) {
            let records = pack::scan(&data, 0x40);
            let what = format!("RPF9 package {:.1} MB, {} shader records", data.len() as f64 / 1048576.0, records.len());
            (Input::Pack { data, records }, what)
        } else if opts.export_hlsl.is_some() || opts.measure_pso.is_some() || milestone.is_some() {
            // one shader file: the record to export or measure
            (Input::Files(vec![path.to_path_buf()]), "single file".to_string())
        } else {
            let mut a = Agg { recomp_on, keep: compile, iface_on, ..Default::default() };
            a.add(&path.display().to_string(), &data);
            return print(path, "single file", a, top, json, t0, compile);
        }
    };
    if let Some((manifest, cutoff)) = milestone {
        // it translates and builds on its thread: the workers' stack
        let windows = runtime_windows();
        return match on_worker_stack("ucl-milestone", || history_manifest::run(&input, manifest, cutoff, windows, opts.split)) {
            Ok(()) => 0,
            Err(e) => { eprintln!("ucl shaders: {e}"); 2 }
        };
    }
    if let Some(dir) = &opts.export_hlsl {
        return export_hlsl(
            &input,
            dir,
            opts.min_kb,
            opts.count,
            runtime_windows(),
            opts.split,
            opts.record_hash,
        );
    }
    if let Some(hash) = opts.measure_pso {
        return measure_pso(
            &input,
            hash,
            opts.repeat.max(1),
            runtime_windows(),
            opts.split,
        );
    }
    if opts.precompile {
        let mut selected = match &opts.records {
            Some(path) => match std::fs::read_to_string(path) {
                Ok(text) => Some(parse_pipeline_keys(&text)),
                Err(e) => {
                    eprintln!("ucl shaders --records {}: {e}", path.display());
                    return 2;
                }
            },
            None => None,
        };
        if opts.used_only {
            selected.get_or_insert_with(Default::default).extend(crate::hle::d3d12x::pso_async::earlier_used_keys());
        }
        // the runtime's key: heap windows with `UCL_HEAP_WINDOWS=1` (`pso::mem_windows`)
        if !opts.pipelines {
            let _ = open_preparation_device("auto");
        }
        let windows = runtime_windows();
        let coverage = match ComputeCoverage::worker() {
            Ok(coverage) => coverage,
            Err(e) => { eprintln!("ucl shaders: {e}"); return 2; }
        };
        let indirect = (opts.used_only && opts.pipelines)
            .then(crate::hle::d3d12x::real::earlier_indirect_split_records);
        let strict = worker_prepare_strict(std::env::var("UCL_PREPARE_STRICT").ok().as_deref());
        return match precompile(&input, opts.limit, windows, opts.split, opts.only.as_deref(), opts.pipelines,
            selected.as_ref(), indirect.as_ref(), opts.threads, t0, None, coverage.as_ref(), strict) {
            Ok(_) => 0,
            Err(e) => { eprintln!("ucl shaders: {e}"); 2 }
        };
    }
    if opts.direct {
        return direct_sweep(&input, &opts, t0);
    }
    let agg = analyze(&input, recomp_on, compile, iface_on);
    drop(input);
    print(path, &what, agg, top, json, t0, compile)
}

mod hlsl_export;
use hlsl_export::*;

mod pso_measures;
use pso_measures::*;
pub(crate) use pso_measures::worker_thread;

#[cfg(test)]
mod worker_stack_tests;

mod pipeline_builds;
use pipeline_builds::*;

mod persistence_counts;
use persistence_counts::*;

#[cfg(test)]
mod pipeline_persistence_tests;

mod pipeline_identity;
use pipeline_identity::*;

#[cfg(test)]
mod inflight_build_tests;

mod pipeline_claims;
use pipeline_claims::*;

#[cfg(test)]
mod running_permit_tests;

#[cfg(test)]
mod pipeline_claim_tests;

#[cfg(test)]
mod pipeline_cap_tests;

mod pipeline_jobs;
use pipeline_jobs::*;

#[cfg(test)]
mod build_with_blob_tests;

/// A compute program a title used in an earlier run (`--used-only`): its pipeline's key, as the
/// runtime notes it (`real::shaders_key` of the one shader), is among `used`.
#[cfg(test)]
fn used_compute(blob: &[u8], used: &std::collections::HashSet<u64>) -> bool {
    used.contains(&pipeline_key(blob))
}

// Optional, read-only A/B on a small list of user-selected compute programs.
// Never run a captured program without its bindings. Only translate, validate
// and build the native pipeline. No shader data goes into the report.
#[test]
#[ignore = "requires UCL_SAMPLE_COMPUTE_SOURCE, UCL_SAMPLE_COMPUTE_HASHES, UCL_HEAP_FLAT=wave32 and D3D12"]
fn sample_compare_single_wave_compute() {
    let path = std::env::var_os("UCL_SAMPLE_COMPUTE_SOURCE").unwrap();
    let mut keys: HashSet<_> = std::env::var("UCL_SAMPLE_COMPUTE_HASHES").unwrap().split(',')
        .map(|s| u64::from_str_radix(s.trim(), 16).unwrap()).collect();
    assert!((1..=8).contains(&keys.len()));
    let data = std::fs::read(path).unwrap();
    let mut selected = Vec::new();
    // A user-selected raw DXBC file or a binary containing multiple containers.
    // Only the requested identities are passed to the translator.
    for (offset, _) in data.windows(4).enumerate().filter(|(_, s)| *s == b"DXBC") {
        if keys.is_empty() { break; }
        let tail = &data[offset..];
        let Some(bytes) = tail.get(24..28) else { continue };
        let size = u32::from_le_bytes(bytes.try_into().unwrap()) as usize;
        if !(32..=64 << 20).contains(&size) { continue; }
        let Some(blob) = tail.get(..size) else { continue };
        let key = shader::fnv64(blob);
        if keys.remove(&key) { selected.push((key, blob.to_vec())); }
    }
    drop(data);
    assert!(keys.is_empty(), "requested compute programs missing");
    std::thread::Builder::new().stack_size(32 << 20).spawn(move || {
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D12::*;
        let dev = recomp::runner::device().expect("compute A/B requires a D3D12 device");
        eprintln!("compute A/B adapter={}", recomp::runner::adapter().unwrap());
        let rs = recomp::pso::abi_root_signature(&dev, false).unwrap();
        let base = recomp::pso::windows_for(16);
        assert_ne!(base & recomp::HEAP_WINDOWS, 0);
        for (key, blob) in selected {
            let chosen = recomp::pso::compute_windows_for_blob(&blob, base);
            assert_ne!(chosen, base, "expected a single-wave compute variant");
            for windows in [base, chosen] {
                let k = recomp::pso::direct_compute(&blob, 0, windows, true).unwrap();
                assert!(k.dispatch_chain.is_none());
                crate::gpu::dxil::validate::validate(&k.dxil).unwrap();
                let dis = crate::gpu::dxil::validate::disassemble(&k.dxil).unwrap();
                let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: k.dxil.as_ptr().cast(), BytecodeLength: k.dxil.len() },
                    ..Default::default()
                };
                let pso: windows::core::Result<ID3D12PipelineState> = unsafe { dev.CreateComputePipelineState(&desc) };
                unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature); }
                let built = pso.unwrap();
                assert!(!built.as_raw().is_null());
                eprintln!("compute A/B {key:016x} windows={windows} bytes={} branches={} phi={} loads={} stores={} atomics={} PSO=ok",
                    k.dxil.len(), dis.matches("\n  br ").count(), dis.matches(" = phi ").count(),
                    dis.matches("call %dx.types.ResRet.i32 @dx.op.rawBufferLoad").count(),
                    dis.matches("call void @dx.op.rawBufferStore").count(), dis.matches("call i32 @dx.op.atomicBinOp").count());
            }
        }
    }).unwrap().join().unwrap();
}

#[cfg(test)]
mod pipeline_selection_tests;

mod launch_preparation;
#[cfg(test)]
use launch_preparation::*;
pub(crate) use launch_preparation::{LaunchPreparation, prepare_for_launch};
pub use launch_preparation::cache_status;

#[cfg(test)]
#[test]
fn cache_only_refuses_missing_and_incompatible_preparation() {
    assert!(cache_only_miss(false, false).is_ok());
    assert!(cache_only_miss(true, false).is_ok());
    assert!(cache_only_miss(false, true).unwrap_err().contains("no complete prepared pipeline corpus"));
    assert!(cache_only_miss(true, true).unwrap_err().contains("not reusable"));
}

mod compute_coverage;
use compute_coverage::*;

mod worker_processes;
use worker_processes::*;
pub(crate) use worker_processes::set_in_process_only;

mod graphics_history;
use graphics_history::*;

mod graphics_in_process;
use graphics_in_process::*;

mod graphics_workers;
use graphics_workers::*;

mod precompiles;
use precompiles::*;

mod prewarm_recipes;

mod reports;
use reports::*;

#[cfg(test)]
mod tests;

mod direct_sweeps;
use direct_sweeps::*;

#[cfg(test)]
mod in_process_worker_tests;
