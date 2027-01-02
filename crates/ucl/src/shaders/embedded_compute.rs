//! Optional compute input from standalone DXBC containers in title libraries.
//! Read regular files as data. Never load a module or persist its contents.
use super::*;
use std::io::Read;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use windows_sys::Win32::Storage::FileSystem::{FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT};

const MAX_FILE: u64 = 16 << 20;
const MAX_READ: u64 = 64 << 20;
const MAX_INPUT: usize = 8 << 20;
const MAX_MODULES: usize = 128;
const MAX_SHADERS: usize = 512;
const MAX_HEADERS: usize = 4096;
const WORKER: &str = "UCL_PRECOMPILE_FSPX_MODULE";

pub(crate) fn enabled() -> bool {
    std::env::var("UCL_PREPARE_FSPX_MODULES").is_ok_and(|s| s.trim() == "1")
}

fn library(path: &Path) -> bool {
    path.extension().is_some_and(|s| s.eq_ignore_ascii_case("dll"))
}

fn file_size(path: &Path) -> Option<u64> {
    let m = path.symlink_metadata().ok()?;
    (m.is_file() && m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
        && (32..=MAX_FILE).contains(&m.len())).then_some(m.len())
}

fn read(path: &Path, size: u64) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    let file = std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(path).ok()?;
    let m = file.metadata().ok()?;
    if !m.is_file() || m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 || m.len() != size { return None; }
    file.take(size + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 == size).then_some(bytes)
}

// Only a complete, standalone driver compute program qualifies. A bad header
// must not hide a later real one or cause an allocation of the declared size.
pub(super) fn containers(data: &[u8]) -> Option<Vec<Vec<u8>>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut rest = data;
    let mut headers = 0;
    let mut checked = 0;
    let mut kept = 0;
    while let Some(at) = rest.iter().position(|&b| b == b'D') {
        let start = &rest[at..];
        rest = &start[1..];
        if start.len() < 32 || !start.starts_with(b"DXBC") { continue; }
        headers += 1;
        if headers > MAX_HEADERS { return None; }
        if start[20..24] != 1u32.to_le_bytes() { continue; }
        let size = u32::from_le_bytes(start[24..28].try_into().unwrap()) as usize;
        if !(44..=MAX_INPUT).contains(&size) { continue; }
        let Some(blob) = start.get(..size) else { continue };
        let Some(parts) = shader::container_parts(blob) else { continue };
        let mut end = 32 + 4 * parts.len();
        let mut driver = false;
        for part in &parts {
            if part.offset < end + 8 || part.fourcc == "XDAT" { end = 0; break; }
            end = part.offset + part.size;
            if part.fourcc == "ACCC" { driver = true; }
        }
        if !driver || end != size { continue; }
        checked += size;
        if checked > 2 * MAX_FILE as usize { return None; }
        if xbox::is_xbox(blob) || recomp::pso::fspx(blob).is_none() { continue; }
        rest = &start[size..];
        if out.iter().any(|old| old == blob) { continue; }
        kept += size;
        if kept > MAX_INPUT || out.len() == MAX_SHADERS { return None; }
        out.push(blob.to_vec());
    }
    Some(out)
}

// A single compute stage has the same key in the shader and pipeline
// histories. Freeze their union once for planning, translation and all slices.
pub(super) fn select(mut shaders: Vec<Vec<u8>>, only: Option<&HashSet<u64>>, stamp: u64) -> (String, Vec<Vec<u8>>) {
    let mut tag = format!("{stamp}/");
    shaders.retain(|blob| {
        let keep = only.is_none_or(|keys| keys.contains(&crate::hle::d3d12x::real::shader_key(blob)));
        tag.push(if keep { '1' } else { '0' });
        keep
    });
    (tag, shaders)
}

pub(super) fn used(only: Option<&HashSet<u64>>, mut pipelines: HashSet<u64>) -> Option<HashSet<u64>> {
    pipelines.extend(only?);
    Some(pipelines)
}

pub(super) fn append(root: &Path, inputs: &mut Vec<Input>, cancel: &AtomicBool, only: Option<&HashSet<u64>>) -> Result<(), String> {
    let mut paths = Vec::new();
    let mut bytes = 0;
    for entry in std::fs::read_dir(root).map_err(|e| e.to_string())? {
        if cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
        let Ok(entry) = entry else { continue };
        let path = entry.path();
        if !library(&path) { continue; }
        let Some(size) = file_size(&path) else { continue };
        bytes += size;
        if bytes > MAX_READ || paths.len() == MAX_MODULES {
            crate::xlog_warn!("Shader preparation: module search budget exceeded, skipping optional inputs");
            return Ok(());
        }
        paths.push((path, size));
    }
    paths.sort();
    let mut found = Vec::new();
    let (mut seen, mut count, mut kept) = (0, 0, 0);
    for (path, size) in paths {
        if cancel.load(Ordering::Relaxed) { return Err("Shader preparation cancelled".into()); }
        let Some(bytes) = read(&path, size) else { continue };
        let Some(shaders) = containers(&bytes) else {
            crate::xlog_warn!("Shader preparation: module record budget exceeded, skipping this library");
            continue;
        };
        seen += shaders.len();
        if shaders.is_empty() { continue; }
        let (stamp, shaders) = select(shaders, only, shader::fnv64(&bytes));
        if shaders.is_empty() { continue; }
        count += shaders.len();
        kept += shaders.iter().map(Vec::len).sum::<usize>();
        if count > MAX_SHADERS || kept > MAX_INPUT {
            crate::xlog_warn!("Shader preparation: module input budget exceeded, skipping optional inputs");
            return Ok(());
        }
        found.push(Input::Module { path, stamp, shaders });
    }
    crate::xlog_info!("Shader preparation: selected {count} of {seen} embedded compute records in {} modules ({kept} B)", found.len());
    inputs.extend(found);
    Ok(())
}

// The launcher plans slices and exact staged coverage using these record
// indices. Workers must reject a changed source before applying either.
pub(super) fn mark(command: &mut std::process::Command, input: &Input) {
    if let Input::Module { stamp, .. } = input {
        command.env(WORKER, stamp);
    } else {
        command.env_remove(WORKER);
    }
}

pub(super) fn worker_stamp() -> Option<String> {
    std::env::var_os("UCL_PRECOMPILE_PARENT")?;
    std::env::var_os(WORKER).map(|s| s.to_string_lossy().into_owned())
}

pub(super) fn reopen(path: &Path, stamp: &str) -> Option<Input> {
    if !library(path) { return None; }
    let bytes = read(path, file_size(path)?)?;
    let (hash, mask) = stamp.split_once('/')?;
    if shader::fnv64(&bytes) != hash.parse::<u64>().ok()? { return None; }
    let mut shaders = containers(&bytes)?;
    if mask.len() != shaders.len() || !mask.bytes().all(|b| matches!(b, b'0' | b'1')) { return None; }
    let mut bits = mask.bytes();
    shaders.retain(|_| bits.next() == Some(b'1'));
    if shaders.is_empty() { return None; }
    Some(Input::Module { path: path.to_owned(), stamp: stamp.to_owned(), shaders })
}
