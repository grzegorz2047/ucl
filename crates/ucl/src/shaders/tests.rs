/// The workers of a title's shader preparation: four logical processors are left free,
/// 3 GB of commit for each, and one where there is no room.
#[test]
fn preparation_workers_leave_two_processors_and_follow_the_commit_left() {
    assert_eq!(workers_for(32, 100_000), 28);
    assert_eq!(workers_for(8, 100_000), 4);
    assert_eq!(workers_for(32, 10_000), 3);
    assert_eq!(workers_for(2, 100_000), 1);
    assert_eq!(workers_for(64, 1_000_000), 32);
    assert_eq!(workers_for(32, 0), 1);
}

/// The commit figures come in bytes: 6 GiB left on 16 logical processors is room for two
/// workers, not twelve; a commit that is not known (0, 0) gives one.
#[test]
fn preparation_workers_take_the_commit_left_in_bytes() {
    const GIB: u64 = 1 << 30;
    assert_eq!(workers_for_commit(16, 10 * GIB, 16 * GIB), 2);
    assert_eq!(workers_for_commit(16, 0, 64 * GIB), 12);
    assert_eq!(workers_for_commit(16, 0, 0), 1);
    assert_eq!(workers_for_commit(16, 20 * GIB, 16 * GIB), 1);
}

/// A builder's progress line gives its record count; its other lines give none.
#[test]
fn a_builders_progress_line_gives_its_count() {
    assert_eq!(progress_count("  400/26503 (12 s)"), Some(400));
    assert_eq!(progress_count("26400/26503 (1339 s)"), Some(26400));
    assert_eq!(progress_count("ucl: [SHADER] direct DXIL fallback stage=CS reason=a/b (c)"), None);
    assert_eq!(progress_count("  pipelines: 50 made, 0 refused"), None);
    assert_eq!(progress_count("3/4"), None);
}

/// A graphics worker's summary gives its counts; its progress lines and others give none.
#[test]
fn a_graphics_workers_summary_gives_its_counts() {
    assert_eq!(graphics_summary("graphics pipelines: 512 made, 3 failed; driver blobs: 40 from disk, 470 kept"), Some([512, 3, 40, 470]));
    assert_eq!(graphics_summary("  graphics pipelines: 0 made, 0 failed; driver blobs: 0 from disk, 0 kept\r"), Some([0; 4]));
    assert_eq!(graphics_summary("  12/512 (3 s)"), None);
    assert_eq!(graphics_summary("graphics pipelines: 5 made"), None);
    assert_eq!(graphics_summary("graphics pipelines: 1 made, 2 failed; driver blobs: 3 from disk, 4 kept, 5 more"), None);
    assert_eq!(progress_count("graphics pipelines: 512 made, 3 failed; driver blobs: 40 from disk, 470 kept"), None);
}

/// A graphics record is built when every shader it names is found and they make its set's
/// key (the key `used-pipelines.txt` has); one with a shader not in the title's files, or
/// other shaders under its keys, is left out.
#[test]
fn a_graphics_record_is_built_only_with_its_own_shaders() {
    use crate::hle::d3d12x::gfx_records::{decode, encode, encode_mesh};
    use crate::hle::d3d12x::real::{shader_key, shaders_key};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    };
    let (vs, ps, ms) = (b"vertex".to_vec(), b"pixel".to_vec(), b"mesh".to_vec());
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let record = |key, shaders| {
        GraphicsHistoryRecord::from_entry(decode(&unsafe { encode(key, shaders, &desc) }).unwrap()).unwrap()
    };
    let both = [shader_key(&vs), shader_key(&ps), 0, 0, 0];
    let mesh = |key, shaders| {
        let layout = [D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32];
        let payload = encode_mesh(key, shaders, &layout, &desc, false).unwrap();
        GraphicsHistoryRecord::from_entry(decode(&payload).unwrap()).unwrap()
    };
    let records = [
        record(shaders_key(&[vs.clone(), ps.clone()]), both),
        record(shaders_key(&[vs.clone()]), [shader_key(&vs), 0, 0, 0, 0]),
        record(shaders_key(&[vs.clone(), b"other".to_vec()]), [shader_key(&vs), shader_key(b"other"), 0, 0, 0]),
        record(shaders_key(&[ps.clone(), vs.clone()]), both),
        mesh(shaders_key(&[ms.clone(), ps.clone()]), [shader_key(&ms), shader_key(&ps)]),
        mesh(shaders_key(&[ps.clone(), ms.clone()]), [shader_key(&ms), shader_key(&ps)]),
    ];
    let shaders = HashMap::from([(shader_key(&vs), vs), (shader_key(&ps), ps), (shader_key(&ms), ms)]);
    assert_eq!(buildable(records.iter(), &shaders), (vec![0, 1, 4], 3));
}

#[test]
fn recorded_geometry_pairs_are_the_gs_pipelines_once_each() {
    use windows::Win32::Graphics::Direct3D12::D3D12_GRAPHICS_PIPELINE_STATE_DESC;
    let payload = |key, shaders, mask| unsafe {
        gfx_records::encode(key, shaders, &D3D12_GRAPHICS_PIPELINE_STATE_DESC { SampleMask: mask, ..Default::default() })
    };
    let payloads = vec![
        payload(1, [10, 20, 0, 0, 30], 1),
        // the same VS + GS with another PS or state
        payload(2, [10, 21, 0, 0, 30], 1),
        payload(3, [10, 20, 0, 0, 30], 2),
        payload(4, [11, 20, 0, 0, 30], 1),
        // no GS; tessellation (not a GS pipeline at runtime)
        payload(5, [10, 20, 0, 0, 0], 1),
        payload(6, [10, 20, 40, 41, 30], 1),
        vec![0xff],
    ];
    assert_eq!(recorded_geometry_pairs(&payloads, None), [(10, 30), (11, 30)]);
    assert_eq!(recorded_geometry_pairs(&payloads, Some(&HashSet::from([2, 5]))), [(10, 30)]);
    assert!(recorded_geometry_pairs(&payloads, Some(&HashSet::from([6]))).is_empty());
}

#[test]
fn exact_graphics_history_selection_preserves_manifest_order() {
    use windows::Win32::Graphics::Direct3D12::D3D12_GRAPHICS_PIPELINE_STATE_DESC;
    let payload = |mask| unsafe {
        gfx_records::encode(
            7, [7, 0, 0, 0, 0],
            &D3D12_GRAPHICS_PIPELINE_STATE_DESC { SampleMask: mask, ..Default::default() },
        )
    };
    let first = payload(1);
    let second = payload(2);
    let ids = [gfx_records::payload_key(&second), gfx_records::payload_key(&first)];
    let selected = exact_graphics_records(&ids, vec![first, second, vec![0xff]]).unwrap();
    assert_eq!(selected.iter().map(|record| match record {
        GraphicsHistoryRecord::Legacy(record) => record.desc([None; 5]).SampleMask,
        GraphicsHistoryRecord::Mesh(_) | GraphicsHistoryRecord::GraphicsStream(_) => 0,
    }).collect::<Vec<_>>(), [2, 1]);
    let Err(error) = exact_graphics_records(&[3], Vec::new()) else { panic!("missing recipe accepted") };
    assert!(error.contains("0000000000000003"));
}

#[test]
fn staged_history_defers_exact_recipes_and_supplies_sources_for_other_variants() {
    use crate::hle::d3d12x::real::shader_key;
    use windows::Win32::Graphics::Direct3D12::D3D12_GRAPHICS_PIPELINE_STATE_DESC;
    let path = std::env::temp_dir().join(format!("ucl-staged-history-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let code = b"vertex source";
    let key = shader_key(code);
    let pipeline = |mask| {
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC { SampleMask: mask, ..Default::default() };
        let payload = unsafe { gfx_records::encode(key, [key, 0, 0, 0, 0], &desc) };
        let record = GraphicsHistoryRecord::from_entry(gfx_records::decode(&payload).unwrap()).unwrap();
        (payload, record)
    };
    let mut records = vec![pipeline(1), pipeline(2), pipeline(1), pipeline(3)];
    {
        let mut staged = gfx_records::Writer::open(&path, u64::MAX).unwrap();
        staged.add(&records[0].0).unwrap();
        staged.add(&gfx_records::shader_entry(key, code)).unwrap();
    }
    let mut sources = HashMap::new();
    assert_eq!(merge_staged_history(&path, &mut records, 2, &mut sources).unwrap(), 1);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].0, pipeline(2).0);
    assert_eq!(records[1].0, pipeline(3).0);
    assert_eq!(buildable(records.iter().map(|(_, r)| r), &sources), (vec![0, 1], 0));
    {
        let mut staged = gfx_records::Writer::open(&path, u64::MAX).unwrap();
        staged.add(&gfx_records::shader_entry(key, b"wrong")).unwrap();
    }
    assert!(merge_staged_history(&path, &mut records, 1, &mut sources).unwrap_err().contains("identity check"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_graphics_job_with_a_missing_or_incorrectly_named_shader_fails() {
    use crate::hle::d3d12x::gfx_records::{encode_mesh, shader_entry, Writer};
    use crate::hle::d3d12x::real::shader_key;
    let path = std::env::temp_dir().join(format!("ucl-graphics-missing-{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let bytes = b"mesh";
    let key = shader_key(bytes);
    {
        let mut job = Writer::open(&path, u64::MAX).unwrap();
        job.add(&encode_mesh(key, [key, 0], &[25], &Default::default(), false).unwrap()).unwrap();
    }
    assert_eq!(graphics_worker(&path, 1, Some(1)), 2);
    {
        let mut job = Writer::open(&path, u64::MAX).unwrap();
        job.add(&shader_entry(key, b"different mesh")).unwrap();
    }
    assert_eq!(graphics_worker(&path, 1, Some(1)), 2);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn explicit_pipeline_worker_counts_can_use_all_thirty_two_slots() {
    for count in [1, 2, 8, 16, 32] {
        assert_eq!(corpus_threads(Some(count), 1), count);
    }
    assert_eq!(corpus_threads(Some(0), 1), 1);
    assert_eq!(corpus_threads(Some(33), 1), 32);
}

/// Offline commands and the runtime must use the same cache identity. Environment switches
/// are process-global (`OnceLock`), so exercise each setting in a fresh test process.
#[test]
fn precompile_windows_are_the_runtimes() {
    use crate::gpu::recomp::{pso, HEAP_FLAT, HEAP_WINDOWS};
    const RUN: &str = "UCL_TEST_PRECOMPILE_WINDOWS";
    if let Ok(want) = std::env::var(RUN) {
        assert_eq!(super::runtime_windows(4), pso::windows_for(4));
        assert_eq!(super::runtime_windows(4), want.parse::<u32>().unwrap());
        return;
    }
    for (flat, want) in [("1", 4 | HEAP_WINDOWS | HEAP_FLAT), ("0", 4 | HEAP_WINDOWS)] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shaders::tests::precompile_windows_are_the_runtimes", "--nocapture"])
            .env(RUN, want.to_string())
            .env("UCL_HEAP_WINDOWS", "1")
            .env("UCL_HEAP_FLAT", flat)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "UCL_HEAP_FLAT={flat}: {stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    }
}

/// `--used-only` keeps a compute program exactly when the runtime noted its pipeline: the
/// key of a pipeline of that one shader, as `real::shaders_key` makes it.
#[test]
fn used_only_keeps_the_compute_programs_an_earlier_run_used() {
    let (a, b) = (vec![1u8, 2, 3, 4], vec![5u8, 6, 7, 8]);
    let used: std::collections::HashSet<u64> = [crate::hle::d3d12x::real::shaders_key(&[a.clone()])].into_iter().collect();
    assert!(super::used_compute(&a, &used));
    assert!(!super::used_compute(&b, &used));
    // the keys as the runtime writes them, one hexadecimal key a line
    let text = format!("{:016x}
", crate::hle::d3d12x::real::shaders_key(&[b.clone()]));
    let keys: std::collections::HashSet<u64> = text.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).collect();
    assert!(super::used_compute(&b, &keys));
    let indirect: std::collections::HashSet<u64> = [crate::gpu::shader::fnv64(&a)].into();
    assert!(super::used_indirect_split(&a, &indirect));
    assert!(!super::used_indirect_split(&b, &indirect));
}

#[test]
fn pipeline_worker_command_forwards_console_profile() {
    let get_env = |cmd: &std::process::Command, key: &str| {
        cmd.get_envs()
            .find_map(|(k, v)| (k == std::ffi::OsStr::new(key)).then(|| v.map(|s| s.to_string_lossy().into_owned())))
            .flatten()
    };
    let get_compute_env = |series_s, strict, key: &str| {
        let cmd = super::pipeline_worker_command(Path::new("ucl.exe"), Path::new("shaders.rpf"), 4, false, "0/2", series_s, strict);
        get_env(&cmd, key)
    };
    assert_eq!(get_compute_env(true, false, "UCL_DEVICE_TYPE").as_deref(), Some("lockhart"));
    assert_eq!(get_compute_env(false, false, "UCL_DEVICE_TYPE").as_deref(), Some("anaconda"));
    assert_eq!(get_compute_env(false, false, "UCL_PREPARE_STRICT").as_deref(), Some("0"));
    assert_eq!(get_compute_env(false, true, "UCL_PREPARE_STRICT").as_deref(), Some("1"));
    assert_eq!(get_compute_env(false, false, "UCL_PREPARE_OUTER_WORKERS").as_deref(), Some("2"));

    // Phase 3 graphics worker command propagates outer-worker count and bounded defaults too.
    let gfx = super::graphics_worker_command(Path::new("ucl.exe"), Path::new("chunk.bin"), 4, 4, "auto");
    assert_eq!(get_env(&gfx, "UCL_PREPARE_OUTER_WORKERS").as_deref(), Some("4"));
    // Both compute and graphics child workers must strip both HEAP_WINDOWS and HEAP_FLAT when
    // serializing the raw `--windows <count>` CLI argument (child calls `windows_for` again).
    let masked = 16 | recomp::HEAP_WINDOWS | recomp::HEAP_FLAT;
    let cs_args: Vec<String> = super::pipeline_worker_command(Path::new("ucl.exe"), Path::new("shaders.rpf"), masked, false, "0/2", true, false)
        .get_args().map(|a| a.to_string_lossy().into_owned()).collect();
    let cs_win_pos = cs_args.iter().position(|a| a == "--windows").expect("compute --windows arg");
    assert_eq!(cs_args.get(cs_win_pos + 1).map(String::as_str), Some("16"));
    let gfx_args: Vec<String> = super::graphics_worker_command(Path::new("ucl.exe"), Path::new("chunk.bin"), masked, 2, "auto")
        .get_args().map(|a| a.to_string_lossy().into_owned()).collect();
    let gfx_win_pos = gfx_args.iter().position(|a| a == "--windows").expect("graphics --windows arg");
    assert_eq!(gfx_args.get(gfx_win_pos + 1).map(String::as_str), Some("16"));
    if std::env::var("UCL_PIPELINE_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).is_none() {
        assert_eq!(get_compute_env(false, false, "UCL_PIPELINE_THREADS").as_deref(), Some("1"));
        assert_eq!(get_env(&gfx, "UCL_PIPELINE_THREADS").as_deref(), Some("1"));
    }

    assert_eq!(super::effective_worker_pipeline_threads(None), 1);
    assert_eq!(super::effective_worker_pipeline_threads(Some("")), 1);
    assert_eq!(super::effective_worker_pipeline_threads(Some("bad")), 1);
    assert_eq!(super::effective_worker_pipeline_threads(Some("0")), 1);
    assert_eq!(super::effective_worker_pipeline_threads(Some(" 3 ")), 3);

    // Trimmed positive env overrides are written normalized into child commands so child parsers
    // without `.trim()` honor whitespace-padded values, while invalid/zero values normalize cleanly.
    let padded = super::worker_command_with_thread_envs(Path::new("ucl.exe"), 4, Some(" 3 "), Some(" 2 "));
    assert_eq!(get_env(&padded, "UCL_PREPARE_OUTER_WORKERS").as_deref(), Some("4"));
    assert_eq!(get_env(&padded, "UCL_DXC_THREADS").as_deref(), Some("3"));
    assert_eq!(get_env(&padded, "UCL_PIPELINE_THREADS").as_deref(), Some("2"));

    let fallback = super::worker_command_with_thread_envs(Path::new("ucl.exe"), 2, Some(" bad "), Some(" 0 "));
    assert_eq!(get_env(&fallback, "UCL_DXC_THREADS").as_deref(), Some("2"));
    assert_eq!(get_env(&fallback, "UCL_PIPELINE_THREADS").as_deref(), Some("1"));
}

#[test]
fn open_preparation_device_probes_native_16bit_ops_matching_d3d12_options4() {
    if std::env::var_os("UCL_TEST_PROBE_16BIT_CHILD").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "shaders::tests::open_preparation_device_probes_native_16bit_ops_matching_d3d12_options4", "--nocapture"])
            .env("UCL_TEST_PROBE_16BIT_CHILD", "1")
            .env("UCL_NATIVE_16BIT_STORE", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "child probe test failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        return;
    }
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(
        !crate::gpu::recomp::emit::native_16bit_store_wanted(),
        "before device probe, native_16bit_store_wanted starts false",
    );
    let Ok((dev, _vendor)) = super::open_preparation_device("auto") else {
        return;
    };
    let mut o4 = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    let expected = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS4,
            &mut o4 as *mut _ as *mut std::ffi::c_void,
            std::mem::size_of_val(&o4) as u32,
        )
    }
    .is_ok()
        && o4.Native16BitShaderOpsSupported.as_bool();
    assert_eq!(
        crate::gpu::recomp::emit::native_16bit_store_wanted(),
        expected,
        "offline shader preparation must probe OPTIONS4 native 16-bit shader ops to match runtime cache keys",
    );
}

use super::*;
use crate::gpu::xbox::tests::{fssm, sample, CODE};

pub(super) fn compute_sample() -> Vec<u8> {
    let mut compute = fssm(&CODE, &[(6, 3)]);
    for offset in [0x13C, 0x140, 0x144] {
        compute[offset..offset + 4].copy_from_slice(&1u32.to_le_bytes());
    }
    sample(5, &[compute])
}

#[test]
fn staged_compute_covers_only_its_exact_sources_in_loose_and_pack_passes() {
    let name = format!("ucl-compute-membership-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    let root = std::env::temp_dir().join(name);
    let base = root.join(".ucl/pso-corpus");
    let dir = base.join("compute");
    std::fs::create_dir_all(&dir).unwrap();
    let blob = compute_sample();
    let file = dir.join(format!("{:016x}.dxbc", shader::fnv64(&blob)));
    std::fs::write(&file, &blob).unwrap();
    std::fs::write(base.join("windows"), "4").unwrap();
    std::fs::write(base.join("complete"), "0 1").unwrap();
    let corpus = pso_corpus::discover(&root).unwrap().unwrap();
    let parent = ComputeCoverage::Published(&corpus, Mutex::default(), AtomicUsize::new(0));
    assert!(parent.covers(3, &blob).unwrap());
    assert!(parent.all_staged(), "no compute slice workers needed");
    assert!(!parent.covers(6, b"different source").unwrap());
    assert!(!parent.all_staged(), "uncovered compute records still need the slice");
    let (map, directory) = parent.slice_file().unwrap().unwrap();
    let child = ComputeCoverage::read_slice(&map.0, directory.to_owned()).unwrap();
    assert!(child.covers(3, &blob).unwrap());
    assert!(!child.covers(7, &blob).unwrap(), "index absent from the checked pack");
    assert!(!child.covers(3, b"changed input").unwrap(), "parent and child pack differ");
    std::fs::write(&file, b"changed after discovery").unwrap();
    assert!(child.covers(3, &blob).is_err(), "corrupt staged data cannot satisfy a recipe");
    std::fs::remove_file(&file).unwrap();
    assert!(parent.covers(3, &blob).is_err(), "missing staged data cannot satisfy a recipe");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn launch_owner_ignores_inherited_slices_and_workers_drop_foreign_coverage() {
    assert_eq!(precompile_slice(true, Some("1/2")), None);
    assert_eq!(precompile_slice(false, Some("1/2")), Some((1, 2)));
    let command = worker_command(Path::new("ucl.exe"));
    for name in [COVERAGE_MAP, COVERAGE_DIR] {
        assert!(command.get_envs().any(|(key, value)| key == name && value.is_none()));
    }
}

#[test]
fn graphics_precompile_variants_match_runtime_stage_and_key_inputs() {
    let vs_blob = sample(1, &[fssm(&CODE, &[(4, 0)]), fssm(&CODE, &[(4, 0)])]);
    let ps_blob = sample(0, &[fssm(&CODE, &[(5, 1)])]);
    let vs = xbox::parse(&vs_blob).unwrap();
    let ps = xbox::parse(&ps_blob).unwrap();
    assert_eq!(
        standalone_graphics_variants(&vs_blob, &vs, true, 4 | recomp::HEAP_WINDOWS),
        vec![(recomp::pso::Stage::Vertex, 0, true, 4 | recomp::HEAP_WINDOWS)],
        "duplicate FSSMs still warm the one runtime-selected VS key",
    );
    assert_eq!(
        standalone_graphics_variants(&ps_blob, &ps, false, 1),
        vec![(recomp::pso::Stage::Pixel, 0, false, 1)],
        "the PS key keeps the exact split/windows and the only knowable sampler base",
    );
    let es_blob = sample(1, &[fssm(&CODE, &[(3, 0), (4, 0)])]);
    let es = xbox::parse(&es_blob).unwrap();
    assert!(standalone_graphics_variants(&es_blob, &es, false, 1).is_empty(), "runtime only classifies the first hardware stage");
}

#[test]
fn record_hash_is_strict_hex() {
    assert_eq!(parse_record_hash("0x0123aB").unwrap(), 0x123AB);
    for bad in ["", "0x", "xyz", "1234567890abcdef0"] {
        assert!(parse_record_hash(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn hlsl_export_is_ordered_and_exact_hash_selects_one_record() {
    struct Temp(std::path::PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let root = Temp(std::env::temp_dir().join(format!("ucl-export-hlsl-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&root.0);
    std::fs::create_dir_all(&root.0).unwrap();
    let first = compute_sample();
    let mut second = first.clone();
    *second.last_mut().unwrap() ^= 1; // outside the shader data; a distinct console-blob hash
    let first_path = root.0.join("first.bin");
    let second_path = root.0.join("second.bin");
    std::fs::write(&first_path, &first).unwrap();
    std::fs::write(&second_path, &second).unwrap();
    let input = Input::Files(vec![second_path, first_path]);

    let ordered = root.0.join("ordered");
    assert_eq!(export_hlsl(&input, &ordered, 0, 1, 4, Some(false), None), 0);
    let second_hash = shader::fnv64(&second);
    assert!(ordered.join(format!("{second_hash:016x}.hlsl")).is_file());
    assert_eq!(std::fs::read_dir(&ordered).unwrap().count(), 1);

    let exact = root.0.join("exact");
    let first_hash = shader::fnv64(&first);
    assert_eq!(export_hlsl(&input, &exact, usize::MAX, 9, 4, Some(false), Some(first_hash)), 0);
    assert!(exact.join(format!("{first_hash:016x}.hlsl")).is_file());
    assert_eq!(std::fs::read_dir(&exact).unwrap().count(), 1);

    let short = root.0.join("short");
    assert_eq!(export_hlsl(&input, &short, 0, 3, 4, Some(false), None), 2);
    let missing = root.0.join("missing");
    assert_eq!(export_hlsl(&input, &missing, 0, 1, 4, Some(false), Some(u64::MAX)), 2);

    // a non-compute record is skipped silently, unless it is the one asked for
    let other_path = root.0.join("other.bin");
    let other = b"not a console shader".to_vec();
    std::fs::write(&other_path, &other).unwrap();
    let mixed = Input::Files(vec![other_path.clone(), root.0.join("first.bin")]);
    assert_eq!(export_hlsl(&mixed, &root.0.join("mixed"), 0, 1, 4, Some(false), None), 0);
    assert_eq!(export_hlsl(&mixed, &root.0.join("other"), 0, 1, 4, Some(false), Some(shader::fnv64(&other))), 2);

    // through the command line: one shader file is an input of its own
    let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let single = root.0.join("single");
    let hex = format!("{first_hash:016x}");
    assert_eq!(run(&root.0.join("first.bin"), &args(&["--export-hlsl", single.to_str().unwrap(), "--record-hash", &hex, "--split", "0"])), 0);
    assert!(single.join(format!("{hex}.hlsl")).is_file());
}

#[test]
fn a_flag_without_its_value_is_an_error() {
    let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let dir = std::env::temp_dir().join(format!("ucl-flag-value-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    assert_eq!(run(&dir, &args(&["--export-hlsl", "--record-hash", "DEADBEEF"])), 2);
    assert!(!std::path::Path::new("--record-hash").exists(), "the next flag is not taken as the value");
    assert_eq!(run(&dir, &args(&["--measure-pso"])), 2);
    assert_eq!(run(&dir, &args(&["--export-hlsl", "out", "--record-hash"])), 2);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pso_measurement_compiles_an_exact_synthetic_record() {
    if let Err(e) = recomp::runner::wave64_supported() {
        recomp::runner::skip_test(&e);
        return;
    }
    let _serial = crate::shaders::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
    struct Temp(std::path::PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let path = Temp(std::env::temp_dir().join(format!("ucl-measure-pso-{}.bin", std::process::id())));
    let blob = compute_sample();
    std::fs::write(&path.0, &blob).unwrap();
    let hash = shader::fnv64(&blob);
    match measure_pso_result(&Input::Files(vec![path.0.clone()]), hash, 1, 4, None) {
        Ok(()) => {}
        // no DXC, a WARP-only or cacheless device, cache control without Developer Mode
        Err(MeasureError::Unavailable(e)) => recomp::runner::skip_test(&e),
        Err(MeasureError::Failed(e)) => panic!("{e}"),
    }
}

#[test]
fn aggregates_console_shaders() {
    let mut a = Agg::default();
    a.add("PS_a", &sample(0, &[fssm(&CODE, &[(5, 1)])]));
    a.add("VS_b", &sample(1, &[fssm(&CODE, &[(2, 0)]), fssm(&CODE, &[(4, 0)])]));
    a.add("junk", b"not a shader");
    assert_eq!(a.total, 3);
    assert_eq!(a.by_kind.get("xbox-native"), Some(&2));
    assert_eq!(a.by_hw.get("ES"), Some(&1));
    assert_eq!(a.fssm, 3);
    assert_eq!(a.programs, 3);
    assert_eq!(a.insts.instructions, 9);
    assert_eq!(a.failed_count, 0, "{:?}", a.failed);
    assert_eq!(a.shader_count.get("s_endpgm"), Some(&2));
    let ranked = a.insts.sorted();
    let order = by_shader_count(&a, &ranked);
    assert_eq!(order.len(), 3);
    let cov = coverage(&a, &order, &[1, 3]);
    assert_eq!(cov, vec![(1, 0), (3, 2)]);
}

/// The recompiler statistics take a program's wave size as the pipelines do: from the FSSM
/// header's wave32 flag where the code has no EXEC write to tell.
#[test]
fn recompiler_statistics_count_wave32_by_the_header_flag() {
    let wave32 = |flags: u32| {
        let mut f = fssm(&CODE, &[(6, 5)]);
        f[0xD4..0xD8].copy_from_slice(&flags.to_le_bytes());
        let mut a = Agg { recomp_on: true, ..Default::default() };
        a.add("CS_a", &sample(5, &[f]));
        (a.rc.programs, a.rc.wave32)
    };
    assert_eq!(wave32(0x20), (1, 1));
    assert_eq!(wave32(0), (1, 0));
}

/// Real data check (skipped unless UCL_SAMPLE_RPF points at an RPF9 shader pack).
#[test]
fn retail_pack_sample() {
    let Ok(p) = std::env::var("UCL_SAMPLE_RPF") else {
        println!("UCL_SAMPLE_RPF not set – skipping");
        return;
    };
    let data = std::fs::read(&p).unwrap();
    let mut records = pack::scan(&data, 0x40);
    records.truncate(300);
    let agg = analyze(&Input::Pack { data, records }, false, 0, false);
    assert_eq!(agg.inflate_errors, 0);
    assert_eq!(agg.by_kind.get("xbox-native"), Some(&agg.total), "{:?}", agg.by_kind);
    assert_eq!(agg.failed_count, 0, "{:?}", agg.failed);
    assert_eq!(agg.insts.undecoded, 0);
}

#[test]
fn prepare_strict_policy_keeps_corpus_cache_only_and_explicit_strict_fail_fast() {
    assert!(!prepare_strict(false, false, None));
    assert!(!prepare_strict(false, false, Some("0")));
    assert!(!prepare_strict(false, false, Some("")));
    assert!(prepare_strict(false, false, Some("1")));
    assert!(prepare_strict(false, false, Some(" 1 ")));
    assert!(prepare_strict(true, false, None));
    assert!(prepare_strict(true, false, Some("0")));
    assert!(prepare_strict(false, true, None));
    assert!(prepare_strict(false, true, Some("0")));

    assert!(!worker_prepare_strict(Some("0")));
    assert!(!worker_prepare_strict(Some(" 0 ")));
    assert!(worker_prepare_strict(Some("1")));
    assert!(worker_prepare_strict(None));
}

#[test]
fn precompile_outcome_stops_on_strict_refused_device_loss_and_fatal_io() {
    let translation_only = PrecompileOutcome {
        translation_failed: 2,
        first_translation_error: Some("CS_Alpha @0x40: unsupported instruction".into()),
        ..Default::default()
    };
    assert!(evaluate_precompile_outcome(false, &translation_only).is_ok());
    let strict_err = evaluate_precompile_outcome(true, &translation_only).unwrap_err();
    assert!(strict_err.contains("2 record failures"), "{strict_err}");
    assert!(strict_err.contains("CS_Alpha @0x40: unsupported instruction"), "{strict_err}");

    let refused = PrecompileOutcome {
        refused: 1,
        pipeline_failed: 1,
        first_fatal: Some("CS_Beta @0x80: Creating native compute pipeline: E_INVALIDARG".into()),
        ..Default::default()
    };
    let refused_err = evaluate_precompile_outcome(false, &refused).unwrap_err();
    assert!(refused_err.contains("1 refused pipelines"), "{refused_err}");
    assert!(refused_err.contains("E_INVALIDARG"), "{refused_err}");

    let capped = PrecompileOutcome {
        capped: 1,
        ..Default::default()
    };
    let capped_err = evaluate_precompile_outcome(false, &capped).unwrap_err();
    assert!(capped_err.contains("1 over the size cap"), "{capped_err}");

    let device_lost = PrecompileOutcome {
        device_removed: Some("DXGI_ERROR_DEVICE_REMOVED".into()),
        ..Default::default()
    };
    let removed_err = evaluate_precompile_outcome(false, &device_lost).unwrap_err();
    assert!(removed_err.contains("D3D12 device removed"), "{removed_err}");
    assert!(removed_err.contains("DXGI_ERROR_DEVICE_REMOVED"), "{removed_err}");

    let fatal_io = PrecompileOutcome {
        fatal_io_errors: 1,
        first_fatal: Some("shaders/broken.dxbc: failed to read shader file".into()),
        ..Default::default()
    };
    let io_err = evaluate_precompile_outcome(false, &fatal_io).unwrap_err();
    assert!(io_err.contains("1 fatal I/O errors"), "{io_err}");
    assert!(io_err.contains("failed to read shader file"), "{io_err}");

    let cancelled = PrecompileOutcome {
        cancelled: true,
        ..Default::default()
    };
    assert!(evaluate_precompile_outcome(false, &cancelled).unwrap_err().contains("cancelled"));
}

#[test]
fn best_effort_precompile_continues_into_subsequent_phases_and_strict_stops() {
    struct TempDir(PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = TempDir(std::env::temp_dir().join(format!("ucl-best-effort-{}-{nonce}", std::process::id())));
    std::fs::create_dir_all(&dir.0).unwrap();

    // Minimal valid DXBC container with a SHEX part (recognized cleanly, no DXC needed).
    let mut valid_dxbc = vec![0u8; 44];
    valid_dxbc[0..4].copy_from_slice(b"DXBC");
    valid_dxbc[28..32].copy_from_slice(&1u32.to_le_bytes());
    valid_dxbc[32..36].copy_from_slice(&36u32.to_le_bytes());
    valid_dxbc[36..40].copy_from_slice(b"SHEX");
    valid_dxbc[40..44].copy_from_slice(&0u32.to_le_bytes());

    let ok_path = dir.0.join("valid.dxbc");
    let bad_path = dir.0.join("broken.dxbc");
    std::fs::write(&ok_path, &valid_dxbc).unwrap();
    std::fs::write(&bad_path, b"corrupt shader payload").unwrap();

    let input = Input::Files(vec![ok_path, bad_path]);
    let progress = LaunchPreparation::default();

    // Best-effort: Phase 1 records 1 translation failure + first error, then Phase 2 and Phase 3 still run.
    let (mut phase2_ran, mut phase3_ran) = (false, false);
    let summary = run_prepared_phases(
        false,
        |summary| {
            let phase = run_pack_worker_phases(
                false,
                |strict| {
                    precompile(
                        &input, usize::MAX, 4, Some(false), None, false,
                        None, None, None, std::time::Instant::now(), Some(&progress), None, strict,
                    )
                },
                |strict| {
                    assert!(!strict);
                    phase2_ran = true;
                    Ok(PhaseSummary { compiled: 2, reused: 5, skipped: 1, failed: 0, first_error: None })
                },
                |_| unreachable!("fallback should not run when compute workers succeed"),
            )?;
            summary.translate.merge(&phase.translate);
            summary.compute.merge(&phase.compute);
            Ok(())
        },
        || {
            phase3_ran = true;
            Ok(PhaseSummary { compiled: 1, reused: 3, skipped: 2, failed: 0, first_error: None })
        },
    )
    .expect("best-effort preparation should continue past per-record translation failures");
    assert!(phase2_ran, "Phase 2 compute preparation must run after Phase 1 translation failure");
    assert!(phase3_ran, "Phase 3 graphics preparation must run after Phase 1 translation failure");
    assert_eq!(summary.translate.failed, 1);
    assert_eq!(summary.total_failed(), 1);
    let first = summary.translate.first_error.as_deref().expect("first error recorded");
    assert!(first.contains("broken.dxbc") && first.contains("unrecognized shader container"), "{first}");
    let line = summary.format_line();
    assert!(line.contains("Shader preparation summary (mode=best-effort, failed=1):"), "{line}");
    assert!(line.contains("translate[compiled=0 reused=0 skipped=0 failed=1 (first: "), "{line}");
    assert!(line.contains("compute[compiled=2 reused=5 skipped=1 failed=0]"), "{line}");
    assert!(line.contains("graphics[compiled=1 reused=3 skipped=2 failed=0]"), "{line}");

    // Strict mode: Phase 1 stops immediately on per-record failures and skips Phase 2 and Phase 3.
    let (mut strict_phase2_ran, mut strict_phase3_ran) = (false, false);
    let err = run_prepared_phases(
        true,
        |summary| {
            let phase = run_pack_worker_phases(
                true,
                |strict| {
                    precompile(
                        &input, usize::MAX, 4, Some(false), None, false,
                        None, None, None, std::time::Instant::now(), Some(&progress), None, strict,
                    )
                },
                |_| {
                    strict_phase2_ran = true;
                    Ok(PhaseSummary::default())
                },
                |_| unreachable!(),
            )?;
            summary.translate.merge(&phase.translate);
            summary.compute.merge(&phase.compute);
            Ok(())
        },
        || {
            strict_phase3_ran = true;
            Ok(PhaseSummary::default())
        },
    )
    .unwrap_err();
    assert!(!strict_phase2_ran, "strict mode must not proceed to Phase 2 after Phase 1 failure");
    assert!(!strict_phase3_ran, "strict mode must not proceed to Phase 3 after Phase 1 failure");
    assert!(err.contains("1 record failures") && err.contains("unrecognized shader container"), "{err}");

    // Best-effort still stops if Phase 2 reports a refused pipeline / failed compute worker.
    let mut after_refused_phase3_ran = false;
    let worker_err = run_prepared_phases(
        false,
        |summary| {
            let phase = run_pack_worker_phases(
                false,
                |strict| {
                    precompile(
                        &input, usize::MAX, 4, Some(false), None, false,
                        None, None, None, std::time::Instant::now(), Some(&progress), None, strict,
                    )
                },
                |_| Err(WorkerError::Failed("1 of 2 compute pipeline workers failed".into())),
                |_| unreachable!(),
            )?;
            summary.translate.merge(&phase.translate);
            summary.compute.merge(&phase.compute);
            Ok(())
        },
        || {
            after_refused_phase3_ran = true;
            Ok(PhaseSummary::default())
        },
    )
    .unwrap_err();
    assert!(!after_refused_phase3_ran, "Phase 3 must not run after a fatal compute worker failure");
    assert!(worker_err.contains("compute pipeline workers failed"), "{worker_err}");

    // Fatal I/O error (missing file) stops even in best-effort mode.
    let missing_input = Input::Files(vec![dir.0.join("missing.dxbc")]);
    let io_err = precompile(
        &missing_input, usize::MAX, 4, Some(false), None, false,
        None, None, None, std::time::Instant::now(), Some(&progress), None, false,
    )
    .unwrap_err();
    assert!(io_err.contains("1 fatal I/O errors") && io_err.contains("failed to read shader file"), "{io_err}");
}

#[test]
fn compute_and_graphics_worker_summaries_parse_and_format_cleanly() {
    assert_eq!(
        compute_summary("compute pipelines: 5 compiled, 12 reused, 1 skipped, 2 failed"),
        Some([5, 12, 1, 2]),
    );
    assert_eq!(
        compute_summary("  compute pipelines: 0 compiled, 0 reused, 0 skipped, 0 failed\r"),
        Some([0, 0, 0, 0]),
    );
    assert_eq!(compute_summary("  12/512 (3 s)"), None);
    assert_eq!(compute_summary("graphics pipelines: 5 made, 0 failed; driver blobs: 2 from disk, 3 kept"), None);
    assert_eq!(
        compute_first_error("compute pipelines first error: CS_Foo @0x10: unsupported op"),
        Some("CS_Foo @0x10: unsupported op"),
    );
    assert_eq!(compute_first_error("compute pipelines first error:   "), None);
    assert_eq!(graphics_verified_count("previously verified native graphics recipes: 17"), Some(17));
    assert_eq!(graphics_verified_count("other line"), None);

    assert_eq!(graphics_compiled_reused(10, 0, 0, 10), (10, 0)); // cold with blob persistence
    assert_eq!(graphics_compiled_reused(10, 0, 0, 0), (10, 0));  // cold without blob persistence
    assert_eq!(graphics_compiled_reused(10, 10, 0, 0), (0, 10)); // warm via verified replay index
    assert_eq!(graphics_compiled_reused(10, 0, 10, 0), (0, 10)); // warm via driver blobs
    assert_eq!(graphics_compiled_reused(10, 4, 4, 2), (2, 8));   // mixed
    assert_eq!(graphics_compiled_reused(10, 0, 4, 0), (6, 4));   // partial disk hit + fast fresh compiles
    assert_eq!(graphics_compiled_reused(10, 0, 4, 1), (6, 4));   // partial disk hit + mixed fast/kept compiles
    assert_eq!(graphics_compiled_reused(10, 2, 4, 0), (4, 6));   // verified + disk hit + fast fresh compiles

    let clean = PreparationSummary {
        strict: false,
        translate: PhaseSummary { compiled: 10, reused: 20, skipped: 1, failed: 0, first_error: None },
        compute: PhaseSummary { compiled: 3, reused: 15, skipped: 0, failed: 0, first_error: None },
        graphics: PhaseSummary { compiled: 2, reused: 8, skipped: 1, failed: 0, first_error: None },
    };
    assert_eq!(
        clean.format_line(),
        "Shader preparation summary (mode=best-effort, failed=0): translate[compiled=10 reused=20 skipped=1 failed=0] compute[compiled=3 reused=15 skipped=0 failed=0] graphics[compiled=2 reused=8 skipped=1 failed=0]",
    );
}

#[test]
fn multi_worker_pack_summary_preserves_disjoint_phase1_and_phase2_failures() {
    // Phase 1 fails record A (`err-A`) and Phase 2 fails a distinct record B (`err-B`).
    // Both phases must retain their own failure counts and `first_error` intact.
    let phase = run_pack_worker_phases(
        false,
        |_| {
            Ok(PrecompileSummary {
                translate: PhaseSummary {
                    compiled: 10,
                    reused: 5,
                    skipped: 0,
                    failed: 1,
                    first_error: Some("err-A".into()),
                },
                compute: PhaseSummary::default(),
            })
        },
        |_| {
            Ok(PhaseSummary {
                compiled: 2,
                reused: 4,
                skipped: 0,
                failed: 1,
                first_error: Some("err-B".into()),
            })
        },
        |_| unreachable!(),
    )
    .unwrap();
    let summary = PreparationSummary {
        strict: false,
        translate: phase.translate,
        compute: phase.compute,
        graphics: PhaseSummary::default(),
    };
    assert_eq!(summary.translate.failed, 1);
    assert_eq!(summary.compute.failed, 1);
    assert_eq!(summary.translate.first_error.as_deref(), Some("err-A"));
    assert_eq!(summary.compute.first_error.as_deref(), Some("err-B"));
    assert_eq!(summary.total_failed(), 2);
    let line = summary.format_line();
    assert!(line.contains("Shader preparation summary (mode=best-effort, failed=2):"), "{line}");
    assert!(line.contains("translate[compiled=10 reused=5 skipped=0 failed=1 (first: err-A)]"), "{line}");
    assert!(line.contains("compute[compiled=2 reused=4 skipped=0 failed=1 (first: err-B)]"), "{line}");
}

#[test]
fn multi_worker_pack_summary_reports_independent_phase_counts_for_shared_failure() {
    // Phase 1 fails 1 compute translation and Phase 2 encounters the same failure:
    // both phases report their own failure count cleanly without erasing `first_error`.
    let phase = run_pack_worker_phases(
        false,
        |_| {
            Ok(PrecompileSummary {
                translate: PhaseSummary {
                    compiled: 20,
                    reused: 30,
                    skipped: 0,
                    failed: 1,
                    first_error: Some("cs_0: translation error".into()),
                },
                compute: PhaseSummary::default(),
            })
        },
        |_| {
            Ok(PhaseSummary {
                compiled: 4,
                reused: 10,
                skipped: 0,
                failed: 1,
                first_error: Some("cs_0: translation error".into()),
            })
        },
        |_| unreachable!(),
    )
    .unwrap();
    let summary = PreparationSummary {
        strict: false,
        translate: phase.translate,
        compute: phase.compute,
        graphics: PhaseSummary::default(),
    };
    assert_eq!(summary.translate.failed, 1);
    assert_eq!(summary.compute.failed, 1);
    assert_eq!(summary.translate.first_error.as_deref(), Some("cs_0: translation error"));
    assert_eq!(summary.compute.first_error.as_deref(), Some("cs_0: translation error"));
    assert!(summary.total_failed() > 0);
    assert_eq!(summary.total_failed(), 2);
    let line = summary.format_line();
    assert!(line.contains("Shader preparation summary (mode=best-effort, failed=2):"), "{line}");
    assert!(line.contains("translate[compiled=20 reused=30 skipped=0 failed=1 (first: cs_0: translation error)]"), "{line}");
    assert!(line.contains("compute[compiled=4 reused=10 skipped=0 failed=1 (first: cs_0: translation error)]"), "{line}");
}

#[test]
fn worker_pool_progress_stays_monotonic_across_dynamic_chunk_handoffs() {
    let chunks = [96usize, 96, 96, 96, 16];
    let total: usize = chunks.iter().sum();
    assert_eq!(total, 400);
    let pool = PoolProgress::new(2, total);
    let mut last = 0usize;
    let mut check = |expected: usize| {
        let now = pool.advance();
        assert!(now >= last, "worker pool progress regressed: {now} < {last}");
        assert_eq!(now, expected);
        last = now;
    };

    check(0);
    // Initial two chunks running concurrently on slot 0 and slot 1.
    pool.record_slot_progress(0, 40, chunks[0]);
    check(40);
    pool.record_slot_progress(1, 15, chunks[1]);
    check(55);
    pool.record_slot_progress(0, 90, chunks[0]);
    check(105);
    pool.record_slot_progress(1, 30, chunks[1]);
    check(120);

    // Over-reporting past a chunk's own record count is clamped to that chunk.
    pool.record_slot_progress(0, 999, chunks[0]);
    check(126);

    // Slot 0 completes chunk 0 and steals chunk 2 without any progress dip.
    pool.finish_chunk(0, chunks[0]);
    check(126);
    pool.record_slot_progress(0, 1, chunks[2]);
    check(127);

    // Even a noisy/regressing child line cannot pull the monotonic high-water mark backward.
    pool.record_slot_progress(1, 10, chunks[1]);
    check(127);
    pool.record_slot_progress(1, 50, chunks[1]);
    check(147);

    // Fast slot 0 completes chunk 2 (without printing 96/96), then steals chunks 3 and 4 while
    // straggler slot 1 is still on chunk 1.
    pool.finish_chunk(0, chunks[2]);
    check(242);
    pool.record_slot_progress(0, 96, chunks[3]);
    check(338);
    pool.finish_chunk(0, chunks[3]);
    check(338);
    pool.record_slot_progress(0, 16, chunks[4]);
    check(354);
    pool.finish_chunk(0, chunks[4]);
    check(354);

    // Straggler slot 1 finishes chunk 1 last; progress reaches total and stays clamped there.
    pool.finish_chunk(1, chunks[1]);
    check(400);
    pool.record_slot_progress(1, 50, 50);
    check(400);
}

#[test]
fn worker_pool_schedule_handles_cancel_precedence_and_stops_dispatch_on_failure() {
    // Cancel after an unsupported spawn must report cancelled (not all_unsupported).
    let mut cancelled_after_unsupported = PoolSchedule::new(8);
    assert_eq!(cancelled_after_unsupported.next_initial_chunk(false), Some(0));
    cancelled_after_unsupported.note_initial_spawn(false, true);
    assert_eq!(cancelled_after_unsupported.next_initial_chunk(true), None);
    assert_eq!(cancelled_after_unsupported.initial_wave_stop(true), Some((true, false)));
    assert_eq!(cancelled_after_unsupported.failed(), 1);

    // Without cancellation, all-unsupported initial spawns trigger in-process fallback.
    let mut unsupported = PoolSchedule::new(8);
    assert_eq!(unsupported.next_initial_chunk(false), Some(0));
    unsupported.note_initial_spawn(false, true);
    assert_eq!(unsupported.next_initial_chunk(false), Some(1));
    unsupported.note_initial_spawn(false, true);
    assert_eq!(unsupported.initial_wave_stop(false), Some((false, true)));
    assert_eq!(unsupported.failed(), 2);

    // Fatal chunk failure stops dispatching remaining queued chunks while draining active slots.
    let mut stop = PoolSchedule::new(10);
    assert_eq!(stop.next_initial_chunk(false), Some(0));
    stop.note_initial_spawn(true, false);
    assert_eq!(stop.next_initial_chunk(false), Some(1));
    stop.note_initial_spawn(true, false);
    assert_eq!(stop.initial_wave_stop(false), None);
    assert_eq!(stop.next_refill_chunk(false), Some(2));
    stop.note_chunk_failed();
    assert_eq!(stop.next_refill_chunk(false), None);
    assert!(!stop.is_done(true));
    assert!(stop.is_done(false));
    assert_eq!(stop.failed(), 1);

    // Normal run dispatches every chunk and completes once all active slots finish.
    let mut ok = PoolSchedule::new(4);
    for expected in 0..2 {
        assert_eq!(ok.next_initial_chunk(false), Some(expected));
        ok.note_initial_spawn(true, false);
    }
    assert_eq!(ok.initial_wave_stop(false), None);
    assert_eq!(ok.next_refill_chunk(false), Some(2));
    assert_eq!(ok.next_refill_chunk(false), Some(3));
    assert_eq!(ok.next_refill_chunk(false), None);
    assert!(!ok.is_done(true));
    assert!(ok.is_done(false));
    assert_eq!(ok.failed(), 0);
}
