use super::*;

/// The shaders of a set are kept when a pipeline of the set is used, each once, and not
/// before: a set that is only made keeps nothing.
#[test]
fn the_shaders_of_a_used_set_are_kept_for_the_next_run() {
    let (set, other) = (0x5e70_0000_0000_0001u64, 0x5e70_0000_0000_0003u64);
    let (vs, ps, cs) = (0x5e70_0000_0000_0011u64, 0x5e70_0000_0000_0013u64, 0x5e70_0000_0000_0015u64);
    shaders_of(set, vec![vs, ps]);
    shaders_of(other, vec![cs]);
    assert!(!used_pipelines::shader_noted(vs) && !used_pipelines::shader_noted(ps), "made, not used yet");
    used_pipelines::note(set);
    assert!(used_pipelines::shader_noted(vs) && used_pipelines::shader_noted(ps), "the shaders of the used set");
    assert!(!used_pipelines::shader_noted(cs), "the other set was not used");
}

#[test]
fn the_keys_of_a_file_are_read_and_other_lines_passed_over() {
    let keys = used_pipelines::parse("00000000000000ff\n\nnot a key\n  1a2b \n0\n");
    assert_eq!(keys.len(), 2);
    assert!(keys.contains(&0xff) && keys.contains(&0x1a2b));
}

#[test]
fn used_file_ranks_follow_unique_valid_first_occurrences() {
    let ranks = used_pipelines::parse_ranked("10\nnot a key\n10\n0\n 20 \ninvalid\n30\n20\n");
    assert_eq!(ranks.len(), 3);
    assert_eq!(ranks.get(&0x10), Some(&0));
    assert_eq!(ranks.get(&0x20), Some(&1));
    assert_eq!(ranks.get(&0x30), Some(&2));
}

/// A lazy pipeline of shaders an earlier run used is built without a bind; another one is
/// not kept as used until its first use (the backlog may build it ahead of that: `send_ahead`),
/// and that use is kept for the next run.
#[test]
fn a_pipeline_an_earlier_run_used_is_built_ahead_of_its_first_use() {
    let (known, unknown) = (0x7E57_7101usize, 0x7E57_7102usize);
    let (known_key, unknown_key) = (0x5EED_0001u64, 0x5EED_0002u64);
    used_pipelines::earlier_run_used(known_key);
    submit_lazy(known, false, Box::new(|| 0x4321), known_key);
    submit_lazy(unknown, false, Box::new(|| 0x4322), unknown_key);
    let start = std::time::Instant::now();
    while is_pending(known) && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!is_pending(known), "built by the workers that build ahead, with no bind");
    assert_eq!(resolve(known), 0x4321);
    assert!(!used_pipelines::noted(unknown_key), "nobody used it and no earlier run did");
    assert_eq!(resolve_wait(unknown), 0x4322);
    assert!(used_pipelines::noted(unknown_key) && used_pipelines::noted(known_key), "a first use is kept for the next run");
    released(known);
    released(unknown);
}

/// What a pipeline's first use tells (a graphics one's description: `gfx_records`) is told
/// once, at that use, not when it is made or built.
#[test]
fn a_first_use_is_told_once() {
    let (standin, key) = (0x7E57_7011usize, 0x5EED_0011u64);
    let told = Arc::new(AtomicUsize::new(0));
    submit_lazy(standin, true, Box::new(|| 0x4331), key);
    let t = told.clone();
    on_first_use(standin, Box::new(move || { t.fetch_add(1, Ordering::SeqCst); }));
    assert_eq!(told.load(Ordering::SeqCst), 0, "not at its making");
    assert_eq!(resolve_wait(standin), 0x4331);
    assert_eq!(told.load(Ordering::SeqCst), 1);
    assert_eq!(resolve(standin), 0x4331);
    assert_eq!(resolve_wait(standin), 0x4331);
    assert_eq!(told.load(Ordering::SeqCst), 1, "once");
    on_first_use(0x7E57_7012, Box::new(|| unreachable!("no such pipeline")));
    released(standin);
}

#[test]
fn graphics_first_use_carries_the_exact_serialized_recipe_identity() {
    let standin = 0x7E57_7013usize;
    let payload = b"canonical graphics recipe".to_vec();
    // (no made-up pipeline: a worker that builds it ahead releases what it made when the
    // test is over first)
    submit_lazy(standin, false, Box::new(|| 0), 0x5EED_0013);
    on_first_use_graphics(standin, payload.clone());
    let pending = entry(standin).unwrap();
    assert_eq!(pending.manifest_recipe.load(Ordering::Acquire), super::super::super::gfx_records::payload_key(&payload));
    assert!(pending.on_use.lock().unwrap().is_some());
    released(standin);
}

#[test]
fn used_manifests_separate_series_s_from_series_x() {
    assert_eq!(used_file_name("used-pipelines", "txt", false), "used-pipelines.txt");
    assert_eq!(used_file_name("used-shaders", "txt", false), "used-shaders.txt");
    assert_eq!(used_file_name("used-graphics-pipelines", "bin", false), "used-graphics-pipelines.bin");
    assert_eq!(used_file_name("used-pipelines", "txt", true), "used-pipelines-lockhart.txt");
    assert_eq!(used_file_name("used-shaders", "txt", true), "used-shaders-lockhart.txt");
    assert_eq!(used_file_name("used-graphics-pipelines", "bin", true), "used-graphics-pipelines-lockhart.bin");

    // Host boot config takes precedence over environment variables.
    assert!(profile_is_series_s_from(Some(true), Some("anaconda")));
    assert!(!profile_is_series_s_from(Some(false), Some("lockhart")));
    // Standalone CLI / preparation workers without a boot record fall back to UCL_DEVICE_TYPE.
    for raw in ["lockhart", "Series S", "series_s", "xss", "S"] {
        assert!(profile_is_series_s_from(None, Some(raw)), "{raw}");
    }
    for raw in ["anaconda", "Series X", "xsx", "X", "", "unknown"] {
        assert!(!profile_is_series_s_from(None, Some(raw)), "{raw}");
    }
    assert!(!profile_is_series_s_from(None, None));
}
