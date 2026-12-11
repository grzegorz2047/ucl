use super::{on_worker_stack, WORKER_STACK};

fn stack_reserve() -> usize {
    let (mut lo, mut hi) = (0usize, 0usize);
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut lo, &mut hi) };
    hi - lo
}

#[test]
fn offline_builds_run_on_the_runtime_workers_stack() {
    assert!(on_worker_stack("ucl-test", stack_reserve) >= WORKER_STACK);
    assert_eq!(on_worker_stack("ucl-test", || 7), 7);
}

/// (stack reserve, name) of every `precompile` thread that ran, from every test
static PRECOMPILE_THREADS: std::sync::Mutex<Vec<(usize, Option<String>)>> = std::sync::Mutex::new(Vec::new());

/// called on `precompile`'s threads
pub(super) fn note_precompile_thread() {
    let name = std::thread::current().name().map(String::from);
    PRECOMPILE_THREADS.lock().unwrap().push((stack_reserve(), name));
}

#[test]
fn precompile_threads_are_named_and_get_the_workers_stack() {
    // (a missing file: no translation, no device, nothing written to a cache)
    let missing = std::env::temp_dir().join(format!("ucl-precompile-stack-{}.bin", std::process::id()));
    let input = super::Input::Files(vec![missing]);
    super::precompile(&input, 1, 4, Some(false), None, false, None, None, None, std::time::Instant::now(), None, None, true).unwrap();
    let seen = PRECOMPILE_THREADS.lock().unwrap();
    assert!(!seen.is_empty());
    for (stack, name) in seen.iter() {
        assert!(*stack >= WORKER_STACK, "{name:?}: {stack} B");
        assert!(name.as_deref().is_some_and(|n| n.starts_with("ucl-precompile-")), "{name:?}");
    }
}

#[test]
fn deferred_pipeline_jobs_build_on_the_workers_stack() {
    let stacks = std::sync::Mutex::new(Vec::new());
    super::run_pipeline_jobs(vec![0, 1, 2], 2, |_| stacks.lock().unwrap().push(stack_reserve()));
    let stacks = stacks.into_inner().unwrap();
    assert_eq!(stacks.len(), 3);
    assert!(stacks.iter().all(|&s| s >= WORKER_STACK));
}

// (the graphics and corpus builders' own call sites need a device; this pins their helper)
#[test]
fn worker_threads_are_named_and_get_the_workers_stack() {
    let seen = std::sync::Mutex::new(Vec::new());
    super::on_worker_threads("ucl-graphics-pipeline", 3, || {
        seen.lock().unwrap().push((stack_reserve(), std::thread::current().name().map(String::from)));
    });
    let mut seen = seen.into_inner().unwrap();
    seen.sort_by(|a, b| a.1.cmp(&b.1));
    assert!(seen.iter().all(|&(s, _)| s >= WORKER_STACK));
    let names: Vec<_> = seen.into_iter().filter_map(|(_, n)| n).collect();
    assert_eq!(names, ["ucl-graphics-pipeline-0", "ucl-graphics-pipeline-1", "ucl-graphics-pipeline-2"]);
}

#[test]
fn a_panic_on_the_worker_reaches_the_caller() {
    let r = std::panic::catch_unwind(|| on_worker_stack("ucl-test", || panic!("build")));
    assert!(r.is_err());
}
