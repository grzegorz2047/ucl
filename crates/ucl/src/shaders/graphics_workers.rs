//! A graphics worker: its records, what it can build, its summary, and its end with the parent.
use super::*;

/// Only identical serialized descriptors can be left for the subsequent mandatory staged job.
pub(super) fn merge_staged_history(
    staged: &Path, records: &mut Vec<(Vec<u8>, GraphicsHistoryRecord)>, local_count: usize,
    embedded: &mut HashMap<u64, Vec<u8>>,
) -> Result<usize, String> {
    let mut covered: HashMap<&[u8], bool> = records.iter().map(|(p, _)| (p.as_slice(), false)).collect();
    let wanted: HashSet<u64> = records.iter().flat_map(|(_, r)| r.identity().1.iter().copied()).filter(|k| *k != 0).collect();
    gfx_records::visit_payloads(staged, |payload| {
        if let Some((key, code)) = gfx_records::shader_payload(payload) {
            if wanted.contains(&key) {
                if crate::hle::d3d12x::real::shader_key(code) != key || embedded.get(&key).is_some_and(|prior| prior.as_slice() != code) {
                    return Err(format!("Staged graphics shader {key:016x} failed its identity check"));
                }
                embedded.entry(key).or_insert_with(|| code.to_vec());
            }
        } else if let Some(present) = covered.get_mut(payload) {
            *present = true;
        }
        Ok(())
    })?;
    let keep: Vec<bool> = records.iter().map(|(p, _)| !covered[p.as_slice()]).collect();
    let remaining_local = keep[..local_count].iter().filter(|&&k| k).count();
    let mut keep = keep.into_iter();
    records.retain(|_| keep.next().unwrap());
    Ok(remaining_local)
}

/// The bytes of the shaders `wanted` (`real::shader_key`) in the title's shader files, looked
/// for on every processor.
pub(super) fn shaders_by_key(inputs: &[Input], wanted: HashSet<u64>, progress: &LaunchPreparation) -> std::collections::HashMap<u64, Vec<u8>> {
    let found = Mutex::new(std::collections::HashMap::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for input in inputs {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= input.len() || progress.cancel.load(Ordering::Relaxed) { break; }
                    let Some(blob) = input.get(i).1 else { continue };
                    let key = crate::hle::d3d12x::real::shader_key(&blob);
                    if wanted.contains(&key) { found.lock().unwrap().insert(key, blob); }
                });
            }
        });
    }
    found.into_inner().unwrap()
}

pub(super) enum GraphicsHistoryRecord {
    Legacy(gfx_records::Record),
    Mesh(gfx_records::MeshRecord),
    GraphicsStream(gfx_records::GraphicsStreamRecord),
}

impl GraphicsHistoryRecord {
    pub(super) fn from_entry(entry: gfx_records::Entry) -> Option<Self> {
        match entry {
            gfx_records::Entry::Pipeline(record) => Some(Self::Legacy(record)),
            gfx_records::Entry::MeshPipeline(record) => Some(Self::Mesh(record)),
            gfx_records::Entry::GraphicsStream(record) => Some(Self::GraphicsStream(record)),
            gfx_records::Entry::Shader(..) => None,
        }
    }

    pub(super) fn identity(&self) -> (u64, &[u64]) {
        match self {
            Self::Legacy(record) => (record.key, &record.shaders),
            Self::Mesh(record) => (record.key, &record.shaders),
            Self::GraphicsStream(record) => (record.key, &record.shaders),
        }
    }
}

/// The distinct (VS, GS) shader keys (`real::shader_key`) of the GS pipelines among graphics
/// history `payloads` (`gfx_records`); with `selected`, of the pipelines whose key it holds only.
pub(super) fn recorded_geometry_pairs(payloads: &[Vec<u8>], selected: Option<&HashSet<u64>>) -> Vec<(u64, u64)> {
    let mut seen = HashSet::new();
    payloads
        .iter()
        .filter_map(|p| match gfx_records::decode(p)? {
            gfx_records::Entry::Pipeline(r) => Some(r),
            _ => None,
        })
        // (VS, PS, DS, HS, GS; with HS / DS the runtime makes no GS pipeline)
        .filter(|r| r.shaders[0] != 0 && r.shaders[4] != 0 && r.shaders[2] == 0 && r.shaders[3] == 0)
        .filter(|r| selected.is_none_or(|s| s.contains(&r.key)))
        .map(|r| (r.shaders[0], r.shaders[4]))
        .filter(|pair| seen.insert(*pair))
        .collect()
}

/// The records (by their index) whose shaders are all in `shaders` and make their set's key, and
/// how many are not.
pub(super) fn buildable<'a>(records: impl Iterator<Item = &'a GraphicsHistoryRecord>, shaders: &HashMap<u64, Vec<u8>>) -> (Vec<usize>, usize) {
    let (mut ok, mut missing) = (Vec::new(), 0);
    for (i, record) in records.enumerate() {
        let (key, keys) = record.identity();
        let blobs: Option<Vec<&[u8]>> = keys.iter().filter(|&&k| k != 0).map(|k| shaders.get(k).map(Vec::as_slice)).collect();
        match blobs {
            Some(blobs) if crate::hle::d3d12x::real::shader_set_key(blobs.iter().copied()) == key => ok.push(i),
            _ => missing += 1,
        }
    }
    (ok, missing)
}

/// The counts of a graphics worker's last line (`graphics pipelines: 5 made, 1 failed; driver
/// blobs: 2 from disk, 3 kept`): made, failed, blobs from disk, blobs kept.
pub(super) fn graphics_summary(line: &str) -> Option<[usize; 4]> {
    let rest = line.trim().strip_prefix("graphics pipelines: ")?;
    let mut n = rest.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse::<usize>());
    let out = [n.next()?.ok()?, n.next()?.ok()?, n.next()?.ok()?, n.next()?.ok()?];
    n.next().is_none().then_some(out)
}

pub(super) fn graphics_verified_count(line: &str) -> Option<usize> {
    line.trim()
        .strip_prefix("previously verified native graphics recipes: ")?
        .parse()
        .ok()
}

pub(super) fn graphics_compiled_reused(made: usize, verified: usize, from_disk: usize, kept: usize) -> (usize, usize) {
    let unverified = made.saturating_sub(verified);
    // Driver blobs below the persistence latency threshold are not counted in `kept`, so count
    // every unverified pipeline not loaded from disk as freshly compiled (and at least `kept`,
    // clamped to `unverified`, if a multi-pass record logged extra disk hits).
    let compiled = unverified.saturating_sub(from_disk).max(kept.min(unverified));
    (compiled, made.saturating_sub(compiled))
}

pub(super) fn corpus_threads(requested: Option<usize>, default: usize) -> usize {
    requested.or_else(|| std::env::var("UCL_PIPELINE_THREADS").ok()?.parse().ok()).unwrap_or(default).clamp(1, 32)
}

/// `ucl shaders <job> --graphics-records` (a worker of `graphics_in_workers`): the graphics
/// pipelines of a job file built as the title builds them, with the
/// title's memory windows (`windows`) and on its adapter (`UCL_ADAPTER`), `UCL_PIPELINE_THREADS`
/// at a time. A progress line a pipeline, then the summary `graphics_summary` reads.
pub(super) fn graphics_worker(job: &Path, windows: u32, requested: Option<usize>) -> i32 {
    use crate::hle::d3d12x::real;
    end_with_parent();
    let mut shaders = std::collections::HashMap::new();
    let mut records = Vec::new();
    let entries = match gfx_records::read_job(job) {
        Ok(entries) => entries,
        Err(e) => { eprintln!("ucl shaders: {}: {e}", job.display()); return 2; }
    };
    let mut recipe_keys = Vec::new();
    for (key, entry) in entries {
        match entry {
            gfx_records::Entry::Shader(key, code) => {
                if real::shader_key(&code) != key || shaders.get(&key).is_some_and(|prior| prior != &code) {
                    eprintln!("ucl shaders: invalid or conflicting shader {key:016x} in {}", job.display());
                    return 2;
                }
                shaders.insert(key, code);
            }
            entry => if let Some(record) = GraphicsHistoryRecord::from_entry(entry) { records.push(record); recipe_keys.push(key); },
        }
    }
    let n = records.len();
    let (ready, missing) = buildable(records.iter(), &shaders);
    if missing != 0 { eprintln!("ucl shaders: {missing} graphics records have missing or mismatched shaders"); }
    if ready.is_empty() {
        eprintln!("graphics pipelines: 0 made, {missing} failed; driver blobs: 0 from disk, 0 kept");
        return if missing == 0 { 0 } else { 2 };
    }
    // (no title memory here: its windows are given)
    crate::gpu::uma::leave_out();
    recomp::pso::set_title_windows(windows);
    recomp::dxc::set_memory_reserve(2);
    let library_path = std::env::var_os("UCL_PIPELINE_LIBRARY_OUT").map(PathBuf::from);
    let (device, book) = match Pipelines::for_adapter("auto") {
        Ok(p) => {
            if library_path.is_some() {
                match pipeline_library::begin(
                    &p.dev,
                    library_path.as_ref().map(|path| path.with_extension("")).as_deref(),
                ) {
                    Ok(_) => {}
                    Err(e) => { eprintln!("ucl shaders: {e}"); return 2; }
                }
            }
            let cache = recomp::dxc::cache_dir();
            let book = warm_replay::graphics_native_key(&p.dev).and_then(|key| {
                let known = warm_replay::driver_files(&cache.join("driver")).unwrap_or_default();
                warm_replay::Index::open(&cache, &known, key, windows)
            });
            (real::prepare_device(p.dev), book)
        },
        Err(e) => { eprintln!("ucl shaders: no pipeline device: {e}"); return 2; }
    };
    let threads = corpus_threads(requested, 1).min(ready.len());
    let verified = AtomicUsize::new(0);
    let (next, made, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(missing));
    let t0 = std::time::Instant::now();
    // the driver builds on these threads: the workers' stack
    on_worker_threads("ucl-graphics-pipeline", threads, || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let Some(&index) = ready.get(i) else { break };
        let r = &records[index];
        let code = |key| shaders.get(&key).map(Vec::as_slice);
        // (a pipeline that panics fails; the others are built)
        let key = recipe_keys[index];
        let run = || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match r {
            GraphicsHistoryRecord::Legacy(record) => {
                let desc = record.desc(record.shaders.map(code));
                unsafe { real::prepare_graphics(device, &desc, record.depth_bounds) }
            }
            GraphicsHistoryRecord::Mesh(record) => {
                unsafe { real::replay_mesh_record(device, record, record.shaders.map(code)).is_ok() }
            }
            GraphicsHistoryRecord::GraphicsStream(record) => {
                unsafe { real::replay_graphics_stream_record(device, record, record.shaders.map(code)).is_ok() }
            }
        })).unwrap_or(false);
        let ok = if let Some(book) = &book {
            if !pipeline_library::building() && book.can_defer(key) {
                verified.fetch_add(1, Ordering::Relaxed);
                true
            } else {
                let (ok, files) = warm_replay::capture(run);
                if ok { book.add(key, files, matches!(r, GraphicsHistoryRecord::Mesh(_))); }
                ok
            }
        } else { run() };
        if ok {
            let d = made.fetch_add(1, Ordering::Relaxed) + 1;
            eprintln!("  {d}/{n} ({:.0} s)", t0.elapsed().as_secs_f64());
        } else {
            failed.fetch_add(1, Ordering::Relaxed);
            eprintln!("ucl shaders: failed graphics record {} (shader set {:016x})", index + 1, r.identity().0);
        }
    });
    if let Some(book) = book { book.save(); }
    eprintln!("previously verified native graphics recipes: {}", verified.into_inner());
    let (hits, _, stored) = real::driver_cache_stats();
    let mut failed = failed.into_inner();
    if failed == 0 {
        if let Some(path) = library_path.as_deref().filter(|_| pipeline_library::building()) {
            match pipeline_library::finish(path) {
                Ok(n) => eprintln!("pipeline library: {n} graphics entries"),
                Err(e) => { eprintln!("ucl shaders: {e}"); failed += 1; }
            }
        }
    } else {
        pipeline_library::abort();
    }
    eprintln!("graphics pipelines: {} made, {failed} failed; driver blobs: {hits} from disk, {stored} kept", made.into_inner());
    if failed == 0 { 0 } else { 2 }
}

/// `UCL_PRECOMPILE_PARENT=pid` (set for a title's preparation workers): this process ends when
/// that one does, so no builder is left on the GPU behind a title that was ended.
pub(super) fn end_with_parent() {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, WaitForSingleObject, INFINITE, PROCESS_SYNCHRONIZE};
    let Some(pid) = std::env::var("UCL_PRECOMPILE_PARENT").ok().and_then(|v| v.parse::<u32>().ok()) else { return };
    let h = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
    if h.is_null() {
        // (gone already)
        std::process::exit(3);
    }
    let h = h as usize;
    std::thread::spawn(move || unsafe {
        WaitForSingleObject(h as _, INFINITE);
        CloseHandle(h as _);
        std::process::exit(3);
    });
}
