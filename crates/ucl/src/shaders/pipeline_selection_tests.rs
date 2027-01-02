#![cfg(feature = "t-core-host")]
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
fn borrowed_key_matches_the_single_shader_set_for_every_selector() {
    let large: Vec<u8> = (0..131_073).map(|i| (i * 13) as u8).collect();
    for bytes in [&[][..], &[0], &[1, 0, 0xff], large.as_slice(), &large[1..]] {
        let record = shader::fnv64(bytes);
        let pipeline = crate::hle::d3d12x::real::shaders_key(&[bytes]);
        assert_eq!(pipeline_key(bytes), pipeline);
        for allowed in [vec![], vec![record], vec![pipeline], vec![record, pipeline], vec![record ^ 2]] {
            let selectors = allowed.into_iter().collect::<std::collections::HashSet<_>>();
            let expected: Vec<_> = [record, pipeline].into_iter().filter(|k| selectors.contains(k)).collect();
            assert_eq!(selected_keys(bytes, &selectors), expected);
        }
    }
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

#[test]
fn graphics_lpt_order_puts_largest_shader_byte_totals_first_with_stable_index_tiebreak() {
    use crate::hle::d3d12x::gfx_records::{decode, encode, encode_mesh};
    use crate::hle::d3d12x::real::{shader_key, shaders_key};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    };

    let vs_small = vec![1u8; 10];
    let ps_small = vec![2u8; 20];
    let vs_med = vec![3u8; 100];
    let vs_tie = vec![4u8; 60];
    let ps_tie = vec![5u8; 60];
    let vs_large = vec![6u8; 300];
    let ms_giant = vec![7u8; 500];
    let ps_med = vec![8u8; 100];

    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let legacy = |blobs: &[&Vec<u8>], slots: [u64; 5]| {
        let key = shaders_key(&blobs.iter().map(|b| (*b).clone()).collect::<Vec<_>>());
        let payload = unsafe { encode(key, slots, &desc) };
        let record = GraphicsHistoryRecord::from_entry(decode(&payload).unwrap()).unwrap();
        (payload, record)
    };
    let mesh = |ms: &Vec<u8>, ps: &Vec<u8>| {
        let key = shaders_key(&[ms.clone(), ps.clone()]);
        let layout = [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32,
        ];
        let payload = encode_mesh(key, [shader_key(ms), shader_key(ps)], &layout, &desc, false).unwrap();
        let record = GraphicsHistoryRecord::from_entry(decode(&payload).unwrap()).unwrap();
        (payload, record)
    };

    let records = vec![
        // 0: 10 + 20 = 30 B
        legacy(&[&vs_small, &ps_small], [shader_key(&vs_small), shader_key(&ps_small), 0, 0, 0]),
        // 1: 100 + 20 = 120 B (tie A)
        legacy(&[&vs_med, &ps_small], [shader_key(&vs_med), shader_key(&ps_small), 0, 0, 0]),
        // 2: 500 + 100 = 600 B (mesh)
        mesh(&ms_giant, &ps_med),
        // 3: 60 + 60 = 120 B (tie B — must come after index 1)
        legacy(&[&vs_tie, &ps_tie], [shader_key(&vs_tie), shader_key(&ps_tie), 0, 0, 0]),
        // 4: 300 B only (zero slots ignored)
        legacy(&[&vs_large], [shader_key(&vs_large), 0, 0, 0, 0]),
    ];

    let shaders: HashMap<u64, Vec<u8>> = [
        vs_small, ps_small, vs_med, vs_tie, ps_tie, vs_large, ms_giant, ps_med,
    ]
    .into_iter()
    .map(|b| (shader_key(&b), b))
    .collect();

    let ordered = graphics_lpt_order(&[0, 1, 2, 3, 4], &records, &shaders);
    assert_eq!(ordered, vec![2, 4, 1, 3, 0]);
    assert_eq!(graphics_lpt_order(&[3, 0, 1, 4], &records, &shaders), vec![4, 1, 3, 0]);

    // Round-robin distribution spreads the top `total_chunks` heaviest pipelines 1-per-chunk
    // instead of packing them into chunk 0.
    let chunks = graphics_lpt_chunks(&ordered, 2);
    assert_eq!(chunks, vec![vec![2, 3], vec![4, 0], vec![1]]);
    assert_eq!(
        chunks.iter().map(|c| c[0]).collect::<Vec<_>>(),
        vec![2, 4, 1],
        "top 3 heaviest pipelines must start on 3 distinct chunks",
    );
    let legacy_chunks = graphics_lpt_chunks(&ordered, graphics_chunk_size(Some("0"), ordered.len(), 2));
    assert_eq!(legacy_chunks, vec![vec![2, 1, 0], vec![4, 3]]);
    assert!(graphics_lpt_chunks(&[], 2).is_empty());
    assert!(graphics_lpt_chunks(&ordered, 0).is_empty());
}

#[test]
fn graphics_and_compute_chunk_sizing_respects_defaults_small_totals_and_zero_opt_out() {
    // Graphics chunk sizing
    assert_eq!(graphics_chunk_size(None, 0, 4), 0);
    assert_eq!(graphics_chunk_size(Some("32"), 0, 4), 0);
    assert_eq!(graphics_chunk_size(Some("0"), 0, 4), 0);
    assert_eq!(graphics_chunk_size(None, 1835, 2), 96);
    assert_eq!(graphics_chunk_size(None, 1835, 4), 96);
    assert_eq!(graphics_chunk_size(None, 1835, 1), 96);
    // Small totals parallelize across all workers instead of leaving workers idle.
    assert_eq!(graphics_chunk_size(None, 80, 4), 20);
    assert_eq!(graphics_chunk_size(None, 120, 4), 30);
    assert_eq!(graphics_chunk_size(None, 10, 4), 3);
    assert_eq!(graphics_chunk_size(None, 50, 1), 50);
    // Explicit 0 opts out to legacy 1 static job per worker.
    assert_eq!(graphics_chunk_size(Some("0"), 1835, 2), 918);
    assert_eq!(graphics_chunk_size(Some(" 0 "), 1835, 4), 459);
    assert_eq!(graphics_chunk_size(Some("0"), 1835, 1), 1835);
    // Explicit positive override is clamped to 1..=total; blank/invalid falls back to default.
    assert_eq!(graphics_chunk_size(Some("48"), 1835, 2), 48);
    assert_eq!(graphics_chunk_size(Some("5000"), 100, 2), 100);
    assert_eq!(graphics_chunk_size(Some("1"), 100, 2), 1);
    assert_eq!(graphics_chunk_size(Some(""), 1835, 2), 96);
    assert_eq!(graphics_chunk_size(Some("bad"), 1835, 2), 96);

    // Compute chunk count sizing
    assert_eq!(compute_chunk_count(None, 0, 4), 0);
    assert_eq!(compute_chunk_count(None, 26503, 2), 8);
    assert_eq!(compute_chunk_count(None, 26503, 3), 12);
    assert_eq!(compute_chunk_count(None, 26503, 4), 16);
    assert_eq!(compute_chunk_count(None, 26503, 12), 32);
    assert_eq!(compute_chunk_count(None, 26503, 32), 32);
    // Small packs (< 256) or 1 worker stay at workers (clamped to records).
    assert_eq!(compute_chunk_count(None, 200, 4), 4);
    assert_eq!(compute_chunk_count(None, 2, 4), 2);
    assert_eq!(compute_chunk_count(None, 26503, 1), 1);
    // Explicit 0 opts out to legacy 1 static slice per worker.
    assert_eq!(compute_chunk_count(Some("0"), 26503, 4), 4);
    assert_eq!(compute_chunk_count(Some(" 0 "), 26503, 2), 2);
    // Explicit positive override clamps to [workers, 64] and <= records.
    assert_eq!(compute_chunk_count(Some("16"), 26503, 2), 16);
    assert_eq!(compute_chunk_count(Some("1"), 26503, 4), 4);
    assert_eq!(compute_chunk_count(Some("100"), 26503, 4), 64);
    assert_eq!(compute_chunk_count(Some("16"), 10, 2), 10);
    assert_eq!(compute_chunk_count(Some(""), 26503, 2), 8);
    assert_eq!(compute_chunk_count(Some("invalid"), 26503, 2), 8);
}

#[test]
fn compute_slice_counts_partition_records_exactly_for_any_chunk_count() {
    assert!(compute_slice_counts(10, 0).is_empty());
    for &(records, chunks) in &[
        (0usize, 4usize),
        (1, 1),
        (1, 4),
        (7, 3),
        (256, 8),
        (26503, 8),
        (26503, 12),
        (26503, 16),
        (26503, 32),
        (100, 64),
    ] {
        let counts = compute_slice_counts(records, chunks);
        assert_eq!(counts.len(), chunks, "records={records}, chunks={chunks}");
        assert_eq!(counts.iter().sum::<usize>(), records, "records={records}, chunks={chunks}");
        for (i, &got) in counts.iter().enumerate() {
            let expected = (0..records).filter(|&pos| pos % chunks == i).count();
            assert_eq!(got, expected, "records={records}, chunks={chunks}, slice={i}");
        }
    }
}
