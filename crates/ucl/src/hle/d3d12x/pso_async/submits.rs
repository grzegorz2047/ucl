//! How a pipeline comes in: the stand-in the title has, and the job that builds what is behind it.
use super::*;

pub fn submit(standin: usize, compute: bool, job: Job) {
    submit_eager_with(standin, compute, job, 0, None, 0);
}

pub(in crate::hle::d3d12x) fn submit_eager(
    standin: usize,
    compute: bool,
    job: Job,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
) {
    submit_eager_with(standin, compute, job, key, compute_key, 0);
}

/// `submit_eager`, with a compute pipeline's console program for the log (`record`; 0: not known).
pub(in crate::hle::d3d12x) fn submit_eager_with(
    standin: usize,
    compute: bool,
    job: Job,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
    record: u64,
) {
    let key = if super::super::pso_manifest::enabled() { key } else { 0 };
    submit_as(standin, compute, job, None, true, key, compute_key, None, record, 0);
}

/// Lazy pipeline creation (`UCL_LAZY_PSO=0`: off): a title's pipelines with console shaders get
/// their stand-in when made and are built when first used – the first bind of a graphics one
/// sends it to the workers, a compute one is built at its first bind. A retail game makes
/// ~51 000 pipelines in its first 30 s and uses few; each one built stays in the driver
/// (~400 KB), and the process ran out of commit.
pub fn lazy() -> bool {
    static L: OnceLock<bool> = OnceLock::new();
    *L.get_or_init(|| enabled() && std::env::var("UCL_LAZY_PSO").map_or(true, |v| v != "0"))
}

/// `submit`, sent to the workers only on its first `resolve` (`lazy`) – or now, at a low
/// priority, when an earlier run used a pipeline of these shaders (`key`, 0 = none; `used`) –
/// and built ahead of it by the backlog when no run used them yet (`send_ahead`).
pub fn submit_lazy(standin: usize, compute: bool, job: Job, key: u64) {
    submit_lazy_keyed_with(standin, compute, job, key, None, None, 0);
}

pub(in crate::hle::d3d12x) fn submit_lazy_keyed(
    standin: usize,
    compute: bool,
    job: Job,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
) {
    submit_lazy_keyed_with(standin, compute, job, key, compute_key, None, 0);
}

/// `submit_lazy_keyed`, with the pipeline's translation and DXC compile on their own (`warm`): the
/// backlog does that for every pipeline it holds before the driver builds any of them. `record`:
/// a compute pipeline's console program, for the log (0: not known).
pub(in crate::hle::d3d12x) fn submit_lazy_keyed_with(
    standin: usize,
    compute: bool,
    job: Job,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
    warm: Option<Warm>,
    record: u64,
) {
    submit_as(standin, compute, job, None, false, key, compute_key, warm, record, 0);
}

#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn submit_lazy_keyed_with_recipe(
    standin: usize,
    compute: bool,
    job: Job,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
    warm: Option<Warm>,
    record: u64,
    recipe_id: u64,
) {
    submit_as(standin, compute, job, None, false, key, compute_key, warm, record, recipe_id);
}

pub(in crate::hle::d3d12x) fn submit_recipe_keyed(
    standin: usize,
    compute: bool,
    recipe: Recipe,
    send: bool,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
) {
    submit_recipe_keyed_with(standin, compute, recipe, send, key, compute_key, None, 0);
}

/// `submit_recipe_keyed` with a lazy pipeline's translation ahead (`warm`) and a compute
/// pipeline's console program (`record`), as `submit_lazy_keyed_with` has them.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn submit_recipe_keyed_with(
    standin: usize,
    compute: bool,
    recipe: Recipe,
    send: bool,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
    warm: Option<Warm>,
    record: u64,
) {
    let job = recipe.initial_job();
    submit_as(standin, compute, job, Some(recipe), send, key, compute_key, warm, record, 0);
}

#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) fn submit_recipe_keyed_with_recipe(
    standin: usize,
    compute: bool,
    recipe: Recipe,
    send: bool,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
    warm: Option<Warm>,
    record: u64,
    recipe_id: u64,
) {
    let job = recipe.initial_job();
    submit_as(standin, compute, job, Some(recipe), send, key, compute_key, warm, record, recipe_id);
}

/// A lazy pipeline's translation and DXC compile without the driver's: what makes the DXIL
/// caches (in memory and on disk) hold its shaders, so its build is the driver's compile only.
pub type Warm = Box<dyn FnOnce() + Send>;

#[allow(clippy::too_many_arguments)]
fn submit_as(
    standin: usize,
    compute: bool,
    job: Job,
    recipe: Option<Recipe>,
    send: bool,
    key: u64,
    compute_key: Option<super::super::real::compute_build_key::ComputeBuildKey>,
    warm: Option<Warm>,
    record: u64,
    recipe_id: u64,
) {
    debug_assert!(compute || compute_key.is_none());
    let warm = (ahead_cap() > 0).then_some(warm).flatten();
    let kind = PipelineKind::submitted(compute, super::super::console_list::enabled());
    // (false: an earlier submit of the same compute build made it and decided where it goes)
    let mut created = true;
    let build = if let Some(compute_key) = compute_key {
        let mut removed = None;
        let mut retired_build = None;
        let build = {
            let mut shard = IN_FLIGHT.shard(&compute_key).lock().unwrap();
            let builds = shard.get_or_insert_with(HashMap::new);
            let active = builds.get(&compute_key).and_then(Weak::upgrade).and_then(|build| {
                if build.kind != kind || build.completed.load(Ordering::Acquire) {
                    retired_build = Some(build);
                    return None;
                }
                let done = build.done.lock().unwrap();
                let active = !*done && !build.orphan.load(Ordering::Acquire);
                if active {
                    build.owners.fetch_add(1, Ordering::Relaxed);
                }
                drop(done);
                if active {
                    Some(build)
                } else {
                    retired_build = Some(build);
                    None
                }
            });
            if let Some(build) = active {
                COALESCING.hit();
                created = false;
                build
            } else {
                // A dead, completed, or orphaned value is removed only when this exact key is
                // submitted again. Keep the removed Arc/Weak alive until after unlocking.
                removed = builds.remove_entry(&compute_key);
                if removed.is_some() {
                    COALESCING.finished(1);
                }
                let compute_key = Arc::new(compute_key);
                let build = Arc::new(
                    Build::new_keyed_kind(job, false, Some(compute_key.clone()), recipe, kind).with_submit(!send, record, warm),
                );
                builds.insert(compute_key, Arc::downgrade(&build));
                COALESCING.unique();
                build
            }
        };
        drop(removed);
        drop(retired_build);
        build
    } else {
        Arc::new(Build::new_keyed_kind(job, false, None, recipe, kind).with_submit(!send, record, warm))
    };
    let p = Arc::new(Pending {
        build: build.clone(),
        driver: AtomicUsize::new(0),
        compute,
        key,
        manifest_recipe: AtomicU64::new(0),
        track_used: !send,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    build.tracked.store(true, Ordering::Release);
    if !send {
        LAZY_MADE.fetch_add(1, Ordering::Relaxed);
        if !compute {
            LAZY_GRAPHICS.fetch_add(1, Ordering::Relaxed);
        }
    }
    start_stats();
    PENDING.insert(standin, p.clone());
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::xlog_info!(
            "D3D12.X: pipelines whose shaders are not compiled yet get a stand-in and are built in the background (preload cap {}, build-ahead {})",
            used_pipelines::preload_cap_label(),
            ahead_cap_label(),
        );
    });
    if send {
        schedule(&build, Priority::BoundSoon, false, None);
    } else if let Some(rank) = used_pipelines::rank(key).filter(|_| preload_enabled()) {
        match used_pipelines::allow_preload(compute, key, recipe_id, rank) {
            used_pipelines::PreloadDecision::Admitted => schedule(&build, Priority::Preload, true, Some(rank)),
            used_pipelines::PreloadDecision::SkippedRank | used_pipelines::PreloadDecision::SkippedCap if created => {
                send_ahead_ranked(&build, rank);
            }
            _ => {}
        }
    } else if created && key != 0 {
        // (shaders no earlier run used: the backlog builds it ahead of its first use, its
        // translation first when it has one, as commit and `UCL_PSO_AHEAD` allow)
        send_ahead(&build);
    }
}
