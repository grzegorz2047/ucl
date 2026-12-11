//! Exporting the compute HLSL of a record (`--export-hlsl`).
use super::*;

/// The runtime's memory windows, as the offline commands key and translate programs.
pub(super) fn runtime_windows(windows: u32) -> u32 {
    recomp::pso::windows_for(windows)
}

#[cfg(test)]
pub(super) fn parse_record_hash(s: &str) -> Result<u64, String> {
    crate::cli::parse_hex_u64_str(s)
}

pub(super) fn is_compute_container(blob: &[u8]) -> bool {
    if recomp::pso::fspx(blob).is_some() {
        return true;
    }
    xbox::parse(blob).is_some_and(|sh| sh.fssm.iter().any(|f| matches!(recomp::interface(blob, &sh, f), Some(recomp::Mode::Compute(_)))))
}

pub(super) fn record_by_hash(input: &Input, target: u64) -> Result<(String, Vec<u8>), String> {
    let mut unreadable = 0usize;
    for i in 0..input.len() {
        let (name, blob) = input.get(i);
        let Some(blob) = blob else {
            unreadable += 1;
            continue;
        };
        if shader::fnv64(&blob) == target {
            return Ok((name, blob));
        }
    }
    Err(format!("record {target:016x} not found ({unreadable} record(s) could not be read or inflated)"))
}

/// Write compute HLSL in input order. `record_hash` selects exactly one console blob and
/// bypasses the size threshold, so a timing experiment can name its source reproducibly.
pub(super) fn export_hlsl(input: &Input, dir: &Path, min_kb: usize, count: usize, windows: u32, split: Option<bool>, record_hash: Option<u64>) -> i32 {
    if let Err(e) = std::fs::create_dir_all(dir) {
        eprintln!("{}: {e}", dir.display());
        return 2;
    }
    let split = split.unwrap_or_else(|| recomp::pso::split_wave64_forced() || recomp::runner::wave64_supported().is_ok_and(|w| !w));
    let wanted = if record_hash.is_some() { 1 } else { count };
    let min_bytes = min_kb.saturating_mul(1024);
    let mut written = 0usize;
    let mut failures = 0usize;
    let mut matched = false;
    let mut exported = HashSet::new();
    for i in 0..input.len() {
        if written == wanted {
            break;
        }
        let (name, blob) = input.get(i);
        let Some(blob) = blob else {
            failures += 1;
            eprintln!("  {name}: could not read or inflate record");
            continue;
        };
        let hash = shader::fnv64(&blob);
        if record_hash.is_some_and(|want| want != hash) {
            continue;
        }
        if exported.contains(&hash) {
            continue;
        }
        if !is_compute_container(&blob) {
            if record_hash.is_some() {
                matched = true;
                failures += 1;
                eprintln!("  {name} ({hash:016x}): not a console compute shader");
                break;
            }
            continue;
        }
        matched = true;
        let hlsl = match recomp::pso::console_hlsl(&blob, recomp::pso::Stage::Compute, windows, split) {
            Ok((hlsl, _)) => hlsl,
            Err(e) => {
                failures += 1;
                eprintln!("  {name} ({hash:016x}): {e}");
                if record_hash.is_some() {
                    break;
                }
                continue;
            }
        };
        if record_hash.is_none() && hlsl.len() < min_bytes {
            continue;
        }
        let file = format!("{hash:016x}.hlsl");
        if let Err(e) = std::fs::write(dir.join(&file), &hlsl) {
            failures += 1;
            eprintln!("  {name} ({hash:016x}): cannot write {file}: {e}");
            if record_hash.is_some() {
                break;
            }
            continue;
        }
        println!("{:>8} KB  {file} {name}", hlsl.len() / 1024);
        exported.insert(hash);
        written += 1;
    }
    if record_hash.is_some() && !matched {
        eprintln!("  record {:016x} not found", record_hash.unwrap());
    }
    println!(
        "{written} program(s) written to {} (split wave64: {split}, {} windows{}, {failures} failure(s))",
        dir.display(),
        windows & !(recomp::HEAP_WINDOWS | recomp::HEAP_FLAT),
        if windows & recomp::HEAP_WINDOWS != 0 { " from the descriptor heap" } else { "" }
    );
    if written == wanted { 0 } else {
        eprintln!("ucl shaders --export-hlsl: requested {wanted} program(s), wrote {written}");
        2
    }
}
