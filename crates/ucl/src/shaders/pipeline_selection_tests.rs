use super::*;

fn job(used: bool, bytes: usize) -> PipelineJob {
    PipelineJob {
        used,
        prewarm_indirect: false,
        compiled: recomp::pso::Compiled { dispatch_chain: None, dispatch_remap: None, dxil: vec![0; bytes], samplers: Vec::new() },
    }
}

#[test]
fn earlier_pipelines_go_first_then_largest_first() {
    let mut jobs = vec![job(false, 10), job(true, 5), job(false, 900), job(true, 50)];
    order_pipeline_jobs(&mut jobs);
    let order: Vec<_> = jobs.iter().map(|job| (job.used, job.compiled.dxil.len())).collect();
    assert_eq!(order, [(true, 50), (true, 5), (false, 900), (false, 10)]);
}

#[test]
fn offline_pipeline_jobs_drop_their_inputs_after_each_build() {
    use std::sync::Arc;

    let jobs: Vec<_> = (0..3).map(Arc::new).collect();
    let inputs: Vec<_> = jobs.iter().map(Arc::downgrade).collect();
    let next = AtomicUsize::new(0);
    run_pipeline_jobs(jobs, 1, |job| {
        let index = next.fetch_add(1, Ordering::Relaxed);
        assert_eq!(**job, index, "jobs keep their priority order");
        assert!(inputs[..index].iter().all(|input| input.upgrade().is_none()),
            "completed jobs still hold their inputs");
        assert!(inputs[index..].iter().all(|input| input.upgrade().is_some()),
            "active and queued jobs need their inputs");
    });
    assert_eq!(next.into_inner(), inputs.len());
    assert!(inputs.iter().all(|input| input.upgrade().is_none()));
}

#[test]
fn selectors_name_record_and_pipeline_matches() {
    let blob = vec![1, 2, 3, 4];
    let record = shader::fnv64(&blob);
    let pipeline = pipeline_key(&blob);
    let selected = [record, pipeline, 0x1234].into_iter().collect();
    let mut matched = selected_keys(&blob, &selected);
    matched.sort_unstable();
    let mut expected = vec![record, pipeline];
    expected.sort_unstable();
    assert_eq!(matched, expected);
    assert_eq!(parse_pipeline_keys("not-a-key\n0000000000000000\n0000000000001234\n"), [0x1234].into_iter().collect());
}
