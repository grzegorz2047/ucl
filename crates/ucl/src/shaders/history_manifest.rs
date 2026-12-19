use super::{is_compute_container, Input, Pipelines};
use crate::gpu::recomp;
use crate::hle::d3d12x::real::shaders_key;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const HEADER: &str = "# ucl pso manifest v1: ";
const MAX_PIPELINES: usize = 500;
const MAX_TAIL_PIPELINES: usize = 4096;

pub(super) struct LaunchOptions {
    pub cutoff: HistoryCutoff,
    pub budget: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HistoryCutoff {
    Present(u64),
    /// Pipelines first requested after the recording's final present.
    Tail,
}

#[derive(Debug, Eq, PartialEq)]
pub(super) struct HistorySelection {
    pub compute: Vec<u64>,
    pub graphics: Vec<u64>,
}

pub(super) struct HistoryTiming {
    began: Instant,
    budget: Duration,
    count: usize,
    slow: usize,
    total: Duration,
    max: Duration,
}

impl HistoryTiming {
    pub fn new(began: Instant, budget: Duration) -> Self {
        Self { began, budget, count: 0, slow: 0, total: Duration::ZERO, max: Duration::ZERO }
    }

    pub fn record(&mut self, kind: &str, key: u64, took: Duration) {
        self.count += 1;
        self.total += took;
        self.max = self.max.max(took);
        if took >= Duration::from_secs(1) {
            self.slow += 1;
            crate::xlog_info!(
                "History preparation: {kind} {key:016x} took {:.1} s; {:.1} s elapsed, {:.1} s budget remaining",
                took.as_secs_f64(), self.began.elapsed().as_secs_f64(), self.budget.saturating_sub(self.began.elapsed()).as_secs_f64()
            );
        }
    }

    pub fn finish(&self) {
        crate::xlog_info!(
            "History preparation timing: {} pipelines, {:.1} s in calls, {:.1} s slowest, {} at least 1 s, {:.1} s wall time, {:.1} s over budget",
            self.count, self.total.as_secs_f64(), self.max.as_secs_f64(), self.slow,
            self.began.elapsed().as_secs_f64(), self.began.elapsed().saturating_sub(self.budget).as_secs_f64()
        );
    }
}

pub(super) fn launch_options(cutoff: Option<&str>, seconds: Option<&str>) -> Result<Option<LaunchOptions>, String> {
    let Some(cutoff) = cutoff else { return Ok(None) };
    let cutoff = match cutoff.trim() {
        value if value.eq_ignore_ascii_case("tail") => HistoryCutoff::Tail,
        value => HistoryCutoff::Present(value.parse::<u64>().ok().filter(|&n| n != 0)
            .ok_or("UCL_PREPARE_HISTORY_PRESENT needs a positive present count or 'tail'")?),
    };
    let seconds = seconds.unwrap_or("15").trim().parse::<u64>().ok().filter(|&n| n != 0)
        .ok_or("UCL_PREPARE_HISTORY_SECONDS needs a positive number of seconds")?;
    Ok(Some(LaunchOptions { cutoff, budget: Duration::from_secs(seconds) }))
}

fn history_prefix(reader: impl BufRead, cutoff: HistoryCutoff) -> Result<HistorySelection, String> {
    let mut lines = reader.lines();
    let header = lines.next().transpose().map_err(|e| e.to_string())?.unwrap_or_default();
    if !header.starts_with(HEADER) {
        return Err("expected an UCL PSO manifest v1 header".into());
    }
    let (mut compute, mut graphics) = (Vec::new(), Vec::new());
    let (mut seen_compute, mut seen_graphics) = (HashSet::new(), HashSet::new());
    let mut tail_overflow = false;
    let limit = if cutoff == HistoryCutoff::Tail { MAX_TAIL_PIPELINES } else { MAX_PIPELINES };
    for (seq, row) in lines.enumerate() {
        let row = row.map_err(|e| e.to_string())?;
        let fields: Vec<_> = row.split('\t').collect();
        let invalid = || format!("invalid manifest event on line {}", seq + 2);
        if fields.first().and_then(|v| v.parse::<usize>().ok()) != Some(seq)
            || fields.get(1).and_then(|v| v.parse::<u128>().ok()).is_none() {
            return Err(invalid());
        }
        match fields[2..] {
            ["use", key, kind @ ("compute" | "graphics"), "ready" | "cold"] => {
                if key.len() != 16 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(invalid());
                }
                let key = u64::from_str_radix(key, 16).map_err(|_| invalid())?;
                if kind == "compute" && seen_compute.insert(key) {
                    if compute.len() + graphics.len() == limit {
                        if cutoff != HistoryCutoff::Tail {
                            return Err(format!("manifest prefix exceeds the {limit}-pipeline startup limit"));
                        }
                        tail_overflow = true;
                    } else {
                        compute.push(key);
                    }
                }
            }
            ["use", key, kind @ ("compute" | "graphics"), "ready" | "cold", recipe] => {
                if key.len() != 16 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(invalid());
                }
                let key = u64::from_str_radix(key, 16).map_err(|_| invalid())?;
                let recipe = match recipe {
                    "-" => None,
                    value if value.len() == 16 && value.bytes().all(|b| b.is_ascii_hexdigit()) =>
                        Some(u64::from_str_radix(value, 16).map_err(|_| invalid())?),
                    _ => return Err(invalid()),
                };
                if kind == "compute" && seen_compute.insert(key) {
                    if compute.len() + graphics.len() == limit {
                        if cutoff != HistoryCutoff::Tail {
                            return Err(format!("manifest prefix exceeds the {limit}-pipeline startup limit"));
                        }
                        tail_overflow = true;
                    } else {
                        compute.push(key);
                    }
                } else if kind == "graphics" && recipe.is_some_and(|recipe| seen_graphics.insert(recipe)) {
                    if compute.len() + graphics.len() == limit {
                        if cutoff != HistoryCutoff::Tail {
                            return Err(format!("manifest prefix exceeds the {limit}-pipeline startup limit"));
                        }
                        tail_overflow = true;
                    } else {
                        graphics.push(recipe.unwrap());
                    }
                }
            }
            ["build", _, _, _, _, _, _] | ["build", _, _, _, _, _, _, _, _, _, _] => {}
            ["present", n] => {
                let n = n.parse::<u64>().map_err(|_| invalid())?;
                match cutoff {
                    HistoryCutoff::Present(cutoff) if n == cutoff =>
                        return Ok(HistorySelection { compute, graphics }),
                    HistoryCutoff::Present(cutoff) if n > cutoff => break,
                    HistoryCutoff::Tail => {
                        compute.clear();
                        graphics.clear();
                        seen_compute.clear();
                        seen_graphics.clear();
                        tail_overflow = false;
                    }
                    HistoryCutoff::Present(_) => {}
                }
            }
            _ => return Err(invalid()),
        }
    }
    match cutoff {
        HistoryCutoff::Present(cutoff) => Err(format!("manifest has no recorded present {cutoff}")),
        HistoryCutoff::Tail if tail_overflow =>
            Err(format!("manifest tail exceeds the {MAX_TAIL_PIPELINES}-pipeline startup limit")),
        HistoryCutoff::Tail => Ok(HistorySelection { compute, graphics }),
    }
}

#[cfg(test)]
fn compute_prefix(reader: impl BufRead, cutoff: u64) -> Result<Vec<u64>, String> {
    Ok(history_prefix(reader, HistoryCutoff::Present(cutoff))?.compute)
}

pub(super) fn history_selection(manifest: &Path, cutoff: u64) -> Result<HistorySelection, String> {
    let file = std::fs::File::open(manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    history_prefix(BufReader::new(file), HistoryCutoff::Present(cutoff))
}

pub(super) fn launch_selection(manifest: &Path, options: &LaunchOptions) -> Result<HistorySelection, String> {
    let file = std::fs::File::open(manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    history_prefix(BufReader::new(file), options.cutoff)
}

#[cfg(test)]
fn record_indices(input: &Input, keys: &[u64]) -> Result<Vec<usize>, String> {
    Ok(record_locations(std::slice::from_ref(input), keys)?.into_iter().map(|(_, index)| index).collect())
}

mod compact_pack;

fn available_records(inputs: &[Input], keys: &[u64]) -> (Vec<(u64, usize, usize)>, Vec<u64>) {
    scan_records(inputs, keys, None)
}

fn scan_records(
    inputs: &[Input], keys: &[u64], mut index_keys: Option<&mut Vec<u64>>,
) -> (Vec<(u64, usize, usize)>, Vec<u64>) {
    let mut wanted: HashSet<_> = keys.iter().copied().collect();
    let mut found = HashMap::new();
    for (input_index, input) in inputs.iter().enumerate() {
        for index in 0..input.len() {
            if wanted.is_empty() { break }
            let (_, Some(blob)) = input.get(index) else { continue };
            let key = shaders_key(std::slice::from_ref(&blob));
            if let Some(index_keys) = &mut index_keys { index_keys.push(key); }
            if wanted.contains(&key) && is_compute_container(&blob) {
                found.insert(key, (input_index, index));
                wanted.remove(&key);
            }
        }
        if wanted.is_empty() { break }
    }
    let selected = keys.iter().filter_map(|key| found.get(key).map(|&(input, index)| (*key, input, index))).collect();
    let missing = keys.iter().filter(|key| wanted.contains(*key)).copied().collect();
    (selected, missing)
}

fn record_locations(inputs: &[Input], keys: &[u64]) -> Result<Vec<(usize, usize)>, String> {
    let (selected, missing) = available_records(inputs, keys);
    if !missing.is_empty() {
        let missing: Vec<_> = missing.iter().map(|key| format!("{key:016x}")).collect();
        return Err(format!("unmatched compute keys ({}): {}", missing.len(), missing.join(", ")));
    }
    Ok(selected.into_iter().map(|(_, input, index)| (input, index)).collect())
}

fn selected_records(inputs: &[Input], keys: Vec<u64>) -> Result<Vec<(u64, usize, usize)>, String> {
    let locations = record_locations(inputs, &keys)?;
    Ok(keys.into_iter().zip(locations).map(|(key, (input, index))| (key, input, index)).collect())
}

// An optional hint for the existing tail only. The caller has already checked
// the manifest, selected concrete source records and handled missing shaders.
// Never admit a new program, change a record location or alter the graphics list.
fn prioritize_submits(rows: &mut [(u64, usize, usize)], hint: Option<&str>) -> usize {
    const CAP: usize = 8;
    let Some(value) = hint else { return 0 };
    if value.is_empty() || value.len() > CAP * 17 - 1 {
        return 0;
    }
    let mut keys = [0u64; CAP];
    for (n, field) in value.split(',').enumerate() {
        if n == CAP || field.len() != 16 || !field.bytes().all(|b| b.is_ascii_hexdigit()) {
            return 0;
        }
        let Ok(key) = u64::from_str_radix(field, 16) else { return 0 };
        if key == 0 || keys[..n].contains(&key) {
            return 0;
        }
        keys[n] = key;
    }
    // Rotate only the affected prefix. Up to eight scans, no auxiliary work list.
    let mut count = 0;
    for key in keys.into_iter().take_while(|&key| key != 0) {
        if let Some(i) = rows[count..].iter().position(|row| row.0 == key) {
            rows[count..=count + i].rotate_right(1);
            count += 1;
        }
    }
    count
}

#[cfg(all(test, feature = "t-core-host"))]
mod submit_first {
    use super::*;
    #[test]
    fn stable_with_gaps_and_missing_sources() {
        let mut rows = [(1, 2, 4), (2, 3, 0), (3, 1, 1), (4, 0, 9), (5, 6, 8)];
        let order = Some("0000000000000004,000000000000000A,0000000000000002");
        assert_eq!(prioritize_submits(&mut rows, order), 2);
        let expected = [(4, 0, 9), (2, 3, 0), (1, 2, 4), (3, 1, 1), (5, 6, 8)];
        assert_eq!(rows, expected);
        assert_eq!(prioritize_submits(&mut rows, order), 2);
        assert_eq!(rows, expected);
        assert_eq!(prioritize_submits(&mut [], order), 0);
    }
    #[test]
    fn invalid_order_is_atomic() {
        let first = "0000000000000002";
        for bad in ["", "2", "0000000000000000", first, "000000000000000X", " 000000000000001"] {
            let mut rows = [(1, 0, 0), (2, 0, 1)];
            assert_eq!(prioritize_submits(&mut rows, Some(&format!("{first},{bad}"))), 0);
            assert_eq!(rows, [(1, 0, 0), (2, 0, 1)]);
        }
        let mut rows = [(1, 0, 0), (2, 0, 1)];
        assert_eq!(prioritize_submits(&mut rows, None), 0);
        let long = (1..=9).rev().map(|n| format!("{n:016x}")).collect::<Vec<_>>().join(",");
        assert_eq!(prioritize_submits(&mut rows, Some(&long)), 0);
        assert_eq!(rows, [(1, 0, 0), (2, 0, 1)]);
    }
    #[test]
    fn full_window_and_maximum_number_of_hints() {
        let mut rows: Vec<_> = (1..=4096).map(|k| (k as u64, k % 7, k)).collect();
        let mut expected = rows.clone();
        let order = (4089..=4096).rev().map(|n| format!("{n:016x}")).collect::<Vec<_>>().join(",");
        expected[4088..].reverse();
        expected.rotate_right(8);
        assert_eq!(prioritize_submits(&mut rows, Some(&order)), 8);
        assert_eq!(rows, expected);
    }
}

pub(super) fn prepare_launch(
    inputs: &mut [Input], keys: Vec<u64>, graphics: &[u64], options: &LaunchOptions, windows: u32,
    adapter: &str, progress: &super::LaunchPreparation, began: Instant, timing: &mut HistoryTiming,
) -> Result<(), String> {
    let (mut selected, missing) = if options.cutoff == HistoryCutoff::Tail {
        compact_pack::tail_records(inputs, &keys, graphics, || {
            progress.cancel.load(Ordering::Relaxed) || began.elapsed() >= options.budget
        })
    } else {
        (selected_records(inputs, keys)?, Vec::new())
    };
    if !missing.is_empty() {
        progress.total.fetch_sub(missing.len(), Ordering::Relaxed);
        crate::xlog_info!(
            "History preparation: skipping {} post-present compute pipelines whose shader sources are unavailable",
            missing.len()
        );
    }
    if selected.is_empty() { return Ok(()) }
    let mut priorities = 0;
    if options.cutoff == HistoryCutoff::Tail {
        if let Ok(order) = std::env::var("UCL_PREPARE_HISTORY_SUBMIT_ORDER") {
            priorities = prioritize_submits(&mut selected, Some(&order));
            crate::xlog_info!("History preparation: prioritized {priorities} of {} compute records from submit waits", selected.len());
        }
    }
    let mut pipelines = Pipelines::for_adapter(adapter)?;
    pipelines.warm_blobs = super::warm_blobs::Verified::for_device(&pipelines.dev);
    let indirect = crate::hle::d3d12x::real::earlier_indirect_split_records();
    let counters = |p: &Pipelines| [
        p.verified.load(Ordering::Relaxed), p.reused.load(Ordering::Relaxed),
        p.created.load(Ordering::Relaxed), p.capped.load(Ordering::Relaxed),
    ];
    for (ordinal, (key, input, index)) in selected.iter().copied().enumerate() {
        if progress.cancel.load(Ordering::Relaxed) { return Err("Pipeline preparation cancelled".into()) }
        if began.elapsed() >= options.budget {
            if ordinal < priorities {
                crate::xlog_info!("History preparation: budget ended before submit priority {key:016x}, {ordinal}/{priorities} processed");
            }
            crate::xlog_info!(
                "History preparation: time budget ended after {} of {} compute pipelines",
                progress.done.load(Ordering::Relaxed), selected.len()
            );
            break;
        }
        let (_, blob) = inputs[input].get(index);
        let blob = blob.ok_or_else(|| format!("cannot reread record for {key:016x}"))?;
        if shaders_key(std::slice::from_ref(&blob)) != key {
            return Err(format!("record for {key:016x} changed during preparation"));
        }
        let before = (ordinal < priorities).then(|| counters(&pipelines));
        let started = Instant::now();
        let prewarm_indirect = super::used_indirect_split(&blob, &indirect);
        pipelines.prepare_compute(&blob, windows, prewarm_indirect).map_err(|e| format!("compute {key:016x}: {e}"))?;
        let took = started.elapsed();
        timing.record("compute", key, took);
        if let Some(first) = before {
            let last = counters(&pipelines);
            crate::xlog_info!(
                "History preparation: submit priority {}/{priorities} key={key:016x} elapsed_ms={} verified={} reused={} created={} capped={}",
                ordinal + 1, took.as_millis(), last[0] - first[0], last[1] - first[1],
                last[2] - first[2], last[3] - first[3]
            );
        }
        progress.done.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(book) = &pipelines.warm_blobs { book.save(); }
    crate::xlog_info!(
        "History preparation compute outcomes: {} previously verified, {} pipeline-library/driver-blob reuses, {} uncached native creations",
        pipelines.verified.load(Ordering::Relaxed), pipelines.reused.load(Ordering::Relaxed),
        pipelines.created.load(Ordering::Relaxed)
    );
    crate::xlog_info!(
        "History preparation: {} of {} compute pipelines confirmed through {} in {:.1} s",
        progress.done.load(Ordering::Relaxed), selected.len(),
        match options.cutoff {
            HistoryCutoff::Present(n) => format!("present {n}"),
            HistoryCutoff::Tail => "the recording's post-present tail".into(),
        },
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

pub(super) fn run(input: &Input, manifest: &Path, cutoff: u64, windows: u32, split: Option<bool>) -> Result<(), String> {
    let selected = selected_records(std::slice::from_ref(input), history_selection(manifest, cutoff)?.compute)?;
    println!("present {cutoff}: {} compute pipelines in first-use order", selected.len());
    if selected.is_empty() {
        return Ok(());
    }
    let pipelines = Pipelines::new()?;
    let split = split.unwrap_or_else(|| recomp::pso::split_wave64_forced() || recomp::runner::wave64_supported().is_ok_and(|w| !w));
    recomp::dxc::set_memory_reserve(2);
    for (key, _, index) in selected {
        let (_, blob) = input.get(index);
        let blob = blob.ok_or_else(|| format!("cannot reread record for {key:016x}"))?;
        if shaders_key(std::slice::from_ref(&blob)) != key {
            return Err(format!("record for {key:016x} changed during precompile"));
        }
        let compiled = recomp::pso::console_to_dxil_in(&blob, recomp::pso::Stage::Compute, 0, split, windows)
            .map_err(|e| format!("compute {key:016x}: {e}"))?;
        pipelines.make(&compiled);
    }
    let made = pipelines.made.load(Ordering::Relaxed);
    let reused = pipelines.reused.load(Ordering::Relaxed);
    let refused = pipelines.refused.load(Ordering::Relaxed);
    let capped = pipelines.capped.load(Ordering::Relaxed);
    println!("present {cutoff}: made {made}, including {reused} from driver blobs; refused {refused}, over cap {capped}");
    if refused + capped > 0 {
        return Err(format!("{} compute pipelines still need a runtime build", refused + capped));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
