//! The keys of pipelines, building one with a driver blob, and the order of the jobs.
use super::*;

pub(super) fn pipeline_key(blob: &[u8]) -> u64 {
    crate::hle::d3d12x::real::shader_key(blob)
}

pub(super) fn parse_pipeline_keys(text: &str) -> std::collections::HashSet<u64> {
    text.lines().filter_map(|line| u64::from_str_radix(line.trim(), 16).ok()).filter(|&key| key != 0).collect()
}

/// The selector accepts the record hash printed by the compile log or the pipeline key written
/// to `used-pipelines.txt`. Return the keys this record satisfied so unmatched inputs can be named.
pub(super) fn selected_keys(blob: &[u8], selected: &std::collections::HashSet<u64>) -> Vec<u64> {
    let hash = shader::fnv64(blob);
    let pipeline = crate::hle::d3d12x::real::shader_key_of_hash(hash);
    [hash, pipeline].into_iter().filter(|key| selected.contains(key)).collect()
}

/// What `--pipelines` made of one program, with the driver's blob of an earlier run or without one
/// (`build_with_blob`).
pub(super) enum BlobBuild<P, B, E> {
    /// `reused`: made from the blob handed over. `replacement`: the driver's blob of a pipeline
    /// that was not, to keep for the next run.
    Made { pso: P, reused: bool, replacement: Option<B> },
    Refused(E),
    /// a program over the cap whose blob was not used: not compiled without it
    Capped,
}

/// The driver's blob of a made pipeline, read in place: only a blob that replaces a stale one is
/// read, to be written out.
pub(super) struct DriverBlob(windows::Win32::Graphics::Direct3D::ID3DBlob);

impl DriverBlob {
    /// `None` for an empty blob
    pub(super) fn of(blob: windows::Win32::Graphics::Direct3D::ID3DBlob) -> Option<Self> {
        let blob = Self(blob);
        (!blob.as_ref().is_empty()).then_some(blob)
    }
}

impl AsRef<[u8]> for DriverBlob {
    fn as_ref(&self) -> &[u8] {
        let bytes = unsafe { self.0.GetBufferPointer() }.cast::<u8>();
        let len = unsafe { self.0.GetBufferSize() };
        if bytes.is_null() || len == 0 {
            return &[];
        }
        // the blob owns its buffer, which lives as long as it does
        unsafe { std::slice::from_raw_parts(bytes, len) }
    }
}

/// The pipeline of one program: `create(Some(blob))` with the blob kept from an earlier run
/// (`cached`), `create(None)` without one; `blob_of` is the driver's blob of a made pipeline,
/// asked for a pipeline made without a blob only when it can be kept (`keep`: there is a path
/// to write it to).
///
/// A driver that cannot use the blob may compile from the DXIL itself and still succeed (#1774):
/// that pipeline is made, so it is not created a second time (#2939). It is a hit only when it
/// carries a blob of the size handed over; otherwise its own blob replaces the stale one. A
/// refused blob is compiled again without it. Over the cap a blob that was not used is a miss,
/// as before: that compile takes tens of minutes and gigabytes and is left to the runtime.
pub(super) fn build_with_blob<P, B: AsRef<[u8]>, E>(cached: Option<&[u8]>, keep: bool, over_cap: bool, mut create: impl FnMut(Option<&[u8]>) -> Result<P, E>, blob_of: impl Fn(&P) -> Option<B>) -> BlobBuild<P, B, E> {
    if let Some(bytes) = cached {
        match create(Some(bytes)) {
            Ok(pso) => {
                let blob = blob_of(&pso);
                let reused = blob.as_ref().is_some_and(|b| b.as_ref().len() == bytes.len());
                if !reused && over_cap {
                    return BlobBuild::Capped;
                }
                return BlobBuild::Made { pso, reused, replacement: blob.filter(|_| !reused && keep) };
            }
            Err(_) if over_cap => return BlobBuild::Capped,
            Err(_) => {}
        }
    }
    match create(None) {
        Ok(pso) => {
            let replacement = if keep { blob_of(&pso) } else { None };
            BlobBuild::Made { pso, reused: false, replacement }
        }
        Err(e) => BlobBuild::Refused(e),
    }
}

pub(super) struct PipelineJob {
    pub(super) used: bool,
    pub(super) prewarm_indirect: bool,
    pub(super) compiled: recomp::pso::Compiled,
}

pub(super) fn order_pipeline_jobs(jobs: &mut [PipelineJob]) {
    jobs.sort_by(|a, b| b.used.cmp(&a.used).then(b.compiled.dxil.len().cmp(&a.compiled.dxil.len())));
}

pub(super) fn make_pipelines(pipelines: &Pipelines, mut jobs: Vec<PipelineJob>) {
    order_pipeline_jobs(&mut jobs);
    let used = jobs.iter().filter(|job| job.used).count();
    println!("pipelines: {} compute programs ({used} used earlier: first), {} driver compiles at once", jobs.len(), pipelines.most);
    run_pipeline_jobs(jobs, pipelines.most, |job| pipelines.make_selected(&job.compiled, job.prewarm_indirect, None));
}

pub(super) fn run_pipeline_jobs<T: Send>(jobs: Vec<T>, workers: usize, build: impl Fn(&T) + Sync) {
    let workers = workers.min(jobs.len());
    let jobs = Mutex::new(jobs.into_iter());
    std::thread::scope(|scope| {
        for k in 0..workers {
            // the driver builds on this thread: the workers' stack
            worker_thread(format!("ucl-pipeline-{k}")).spawn_scoped(scope, || loop {
                let job = jobs.lock().unwrap().next();
                let Some(job) = job else { break };
                // Release the job's buffers as soon as its driver build returns.
                build(&job);
            }).expect("a pipeline thread");
        }
    });
}
