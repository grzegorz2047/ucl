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

#[test]
fn lpt_record_order_puts_matching_stage_and_largest_records_first_with_index_tiebreak() {
    let sizes = [
        (false, 500), // 0: non-matching large
        (true, 100),  // 1: matching small
        (true, 400),  // 2: matching large (tie A)
        (true, 400),  // 3: matching large (tie B)
        (false, 500), // 4: non-matching large (tie B)
        (false, 50),  // 5: non-matching small
    ];
    assert_eq!(lpt_record_order(&sizes), vec![2, 3, 1, 0, 4, 5]);
}

#[test]
fn input_lpt_order_schedules_largest_compute_records_first_across_worker_slices() {
    let rec = |name: &str, size: usize| pack::Record {
        name: name.into(),
        offset: 0,
        flag: 0,
        data: 0,
        csize: size / 2,
        usize: size,
    };
    let records = vec![
        rec("PS_Huge", 9000),            // 0
        rec("CS_Small", 100),            // 1
        rec("effect:CS_Large", 8000),    // 2
        rec("VS_Medium", 2000),          // 3
        rec("CS_MediumA", 4000),         // 4
        rec("CS_MediumB", 4000),         // 5
        rec("CS_Giant", 16000),          // 6
    ];
    let input = Input::Pack { data: Vec::new(), records };
    let cs_order = input_lpt_order(&input, input.len(), Some("cs"));
    // All CS records first in descending uncompressed size order (deterministic index tie-break),
    // followed by remaining records in descending size order so no record is ever dropped.
    assert_eq!(cs_order, vec![6, 2, 4, 5, 1, 0, 3]);

    // Round-robin slicing (pos % workers == part) hands the top 3 largest CS records to
    // 3 distinct workers at position 0, and partitions all records with zero overlap/omission.
    let workers = 3usize;
    let slices: Vec<Vec<usize>> = (0..workers)
        .map(|part| {
            cs_order
                .iter()
                .enumerate()
                .filter(|&(pos, _)| pos % workers == part)
                .map(|(_, &idx)| idx)
                .collect()
        })
        .collect();
    assert_eq!(slices[0][0], 6); // 16000 B CS starts on worker 0
    assert_eq!(slices[1][0], 2); //  8000 B CS starts on worker 1
    assert_eq!(slices[2][0], 4); //  4000 B CS starts on worker 2
    let mut covered: Vec<usize> = slices.into_iter().flatten().collect();
    covered.sort_unstable();
    assert_eq!(covered, vec![0, 1, 2, 3, 4, 5, 6]);

    // Without a stage filter, all records sort strictly by uncompressed size descending.
    assert_eq!(input_lpt_order(&input, input.len(), None), vec![6, 0, 2, 4, 5, 3, 1]);
}
