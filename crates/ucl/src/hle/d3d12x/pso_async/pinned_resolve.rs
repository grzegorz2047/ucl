//! Resolving a stand-in and holding on to the very generation that was chosen, in one step.
use super::*;

/// Resolve and strongly pin the exact native generation as one operation. The
/// generation is chosen while holding `Build.done`, the same lock that publishes it and that
/// `released` uses before giving up the original raw owner. Recipe-backed and one-shot builds
/// therefore return the same generation-owned result.
pub(in crate::hle::d3d12x) fn resolve_and_pin_for_bind(pso: usize) -> (usize, Option<NativeGeneration>) {
    resolve_and_pin_mode(pso, ResolveMode::ForBind)
}

#[derive(Clone, Copy)]
pub(super) enum ResolveMode { Lazy, Wait, ForBind }

pub(super) fn resolve_and_pin_mode(pso: usize, mode: ResolveMode) -> (usize, Option<NativeGeneration>) {
    let Some(p) = entry(pso) else { return (pso, None) };
    resolve_and_pin_pending(pso, &p, mode)
}

pub(super) fn resolve_and_pin_pending(pso: usize, p: &Arc<Pending>, mode: ResolveMode) -> (usize, Option<NativeGeneration>) {
    // Resolve directly against this retained Pending: a concurrent release/address reuse cannot
    // make selection consult a new registry entry while validation still uses the old recipe.
    let resolved = match mode {
        ResolveMode::Lazy => resolve_pending(p, pso),
        ResolveMode::Wait => {
            p.note_use();
            resolve_wait_pending_budgets(p, pso, wait_budget(), gfx_wait_budget(), cs_wait_budget())
        }
        ResolveMode::ForBind if p.compute => {
            p.note_use();
            resolve_wait_pending(p, pso, budget_for(true, wait_budget(), None, cs_wait_budget()))
        }
        ResolveMode::ForBind => resolve_pending(p, pso),
    };
    let bound_unbuilt = p.bound_unbuilt(pso, resolved);
    let (resolved, generation, _) = pin_resolved(pso, p, resolved, bound_unbuilt);
    (resolved, generation)
}

pub(super) fn pin_resolved(pso: usize, p: &Pending, resolved: usize, bound_unbuilt: bool) -> (usize, Option<NativeGeneration>, bool) {
    let recipe = p.build.recipe.as_ref();
    if recipe.is_some() {
        // The resolver already published this use's timestamp. Queue only the weak identity here
        // so exact pinning does not perform a second timestamp writer round trip.
        note_eviction_candidate_identity(&p.build);
    }
    if bound_unbuilt && !p.build.completed.load(Ordering::Acquire) {
        return (resolved, None, false);
    }
    let _done = p.build.done.lock().unwrap();
    let current = p.build.real.load(Ordering::Acquire);
    if current == resolved {
        return match recipe {
            Some(recipe) => {
                let (generation, residency) = recipe.pin_with_residency(resolved);
                let unavailable = generation.is_none() && matches!(residency, Residency::Evicted | Residency::Rebuilding);
                (resolved, generation, unavailable)
            }
            None => (resolved, p.build.pin_one_shot(resolved), false),
        };
    }
    // Preserve a resolver's deliberate stand-in choice. If an eventual rebuild replaced a
    // native generation between resolution and this lock, select and pin the current publication.
    // Eviction can instead leave no publication: fail closed to the retained stand-in, never the
    // ownerless raw pointer which resolution observed before it took this lock.
    if bound_unbuilt {
        return (resolved, None, false);
    }
    let Some(recipe) = recipe else {
        return match p.build.pin_one_shot(current) {
            Some(generation) => (current, Some(generation), false),
            None => {
                let stand = p.stand(pso);
                (stand, None, resolved != stand)
            }
        };
    };
    let (generation, residency) = recipe.pin_with_residency(current);
    match generation {
        Some(generation) => (current, Some(generation), false),
        None => {
            let stand = p.stand(pso);
            let unavailable = resolved != stand || matches!(residency, Residency::Evicted | Residency::Rebuilding);
            (stand, None, unavailable)
        }
    }
}

/// Preserve the ordinary resolver exactly unless recipe rebuilding was explicitly enabled.
pub(in crate::hle::d3d12x) fn resolve_and_pin_if_enabled(pso: usize) -> (usize, Option<NativeGeneration>) {
    if rebuild_recipes_enabled() { resolve_and_pin_for_bind(pso) } else { (resolve_for_bind(pso), None) }
}

pub(in crate::hle::d3d12x) fn resolve_and_pin_if_enabled_lazy(pso: usize) -> (usize, Option<NativeGeneration>) {
    if rebuild_recipes_enabled() { resolve_and_pin_mode(pso, ResolveMode::Lazy) } else { (resolve(pso), None) }
}

pub(in crate::hle::d3d12x) fn resolve_and_pin_if_enabled_wait(pso: usize) -> (usize, Option<NativeGeneration>) {
    if rebuild_recipes_enabled() { resolve_and_pin_mode(pso, ResolveMode::Wait) } else { (resolve_wait(pso), None) }
}

pub(in crate::hle::d3d12x) fn resolve_and_pin_if_enabled_identity(pso: usize) -> (usize, Option<NativeGeneration>) {
    (pso, None)
}

#[cfg(test)]
pub(super) fn resolve_wait_bound_and_pin(pso: usize) -> ((usize, bool), Option<NativeGeneration>) {
    let Some(p) = entry(pso) else { return ((pso, false), None) };
    p.note_use();
    let bound = resolve_wait_pending_budgets(&p, pso, wait_budget(), gfx_wait_budget(), cs_wait_budget());
    let choice = (bound, p.bound_unbuilt(pso, bound));
    let (resolved, generation, stale_fallback) = pin_resolved(pso, &p, choice.0, choice.1);
    ((resolved, choice.1 || stale_fallback), generation)
}

/// Resolve one retained Pending to an exactly owned generation without consulting its title
/// address. One-shot and recipe-backed builds share the same wait policy at this boundary.
pub(super) fn resolve_retained_for_emission(pso: usize, p: &Arc<Pending>) -> PipelineChoice {
    if p.build.owners.load(Ordering::Acquire) == 0
        || p.build.orphan.load(Ordering::Acquire)
    {
        return PipelineChoice::Unavailable;
    }
    p.note_use();
    let bound = resolve_wait_pending_budgets(p, pso, wait_budget(), gfx_wait_budget(), cs_wait_budget());
    let bound_unbuilt = p.bound_unbuilt(pso, bound);
    let (raw, generation, _) = pin_resolved(pso, p, bound, bound_unbuilt);
    match generation {
        Some(generation) => PipelineChoice::Available { raw, generation },
        None => PipelineChoice::Unavailable,
    }
}
