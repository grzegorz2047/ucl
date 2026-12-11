//! Which compute programs were built, written to a coverage file.
use super::*;

/// Only records verified byte-for-byte against the discovered corpus may leave their native
/// preparation to that pass. A worker also checks the index, key and bytes of its own pack.
pub(super) enum ComputeCoverage<'a> {
    Published(&'a pso_corpus::Corpus, Mutex<BTreeMap<usize, u64>>, AtomicUsize),
    Slice(PathBuf, BTreeMap<usize, u64>),
}

pub(super) const COVERAGE_MAP: &str = "UCL_PRECOMPILE_COVERAGE_MAP";
pub(super) const COVERAGE_DIR: &str = "UCL_PRECOMPILE_COVERAGE_DIR";

pub(super) struct CoverageFile(pub(super) PathBuf);
impl Drop for CoverageFile {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
}

impl ComputeCoverage<'_> {
    pub(super) fn all_staged(&self) -> bool {
        matches!(self, Self::Published(_, _, remaining) if remaining.load(Ordering::Relaxed) == 0)
    }

    pub(super) fn covers(&self, index: usize, blob: &[u8]) -> Result<bool, String> {
        let key = shader::fnv64(blob);
        let path = match self {
            Self::Published(corpus, _, remaining) => match corpus.compute_path(key) {
                Some(path) => path.to_path_buf(),
                None => { remaining.fetch_add(1, Ordering::Relaxed); return Ok(false); }
            },
            Self::Slice(dir, keys) if keys.get(&index) == Some(&key) => dir.join(format!("{key:016x}.dxbc")),
            Self::Slice(..) => return Ok(false),
        };
        let staged = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if blob != staged {
            if shader::fnv64(&staged) != key { return Err(format!("Staged compute shader {key:016x} changed")); }
            if let Self::Published(_, _, remaining) = self { remaining.fetch_add(1, Ordering::Relaxed); }
            return Ok(false);
        }
        if let Self::Published(_, selected, _) = self { selected.lock().unwrap().insert(index, key); }
        Ok(true)
    }

    pub(super) fn slice_file(&self) -> Result<Option<(CoverageFile, &Path)>, String> {
        use std::io::Write;
        let Self::Published(corpus, selected, _) = self else { return Ok(None) };
        let Some(dir) = corpus.compute_directory() else { return Ok(None) };
        let selected = selected.lock().unwrap();
        if selected.is_empty() { return Ok(None); }
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
        let path = std::env::temp_dir().join(format!("ucl-compute-coverage-{}-{nonce}.bin", std::process::id()));
        let mut file = std::fs::File::create_new(&path).map_err(|e| e.to_string())?;
        let cleanup = CoverageFile(path);
        let mut bytes = Vec::with_capacity(selected.len()*16);
        for (&i, &key) in selected.iter() { bytes.extend_from_slice(&(i as u64).to_le_bytes()); bytes.extend_from_slice(&key.to_le_bytes()); }
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        Ok(Some((cleanup, dir)))
    }

    pub(super) fn worker() -> Result<Option<Self>, String> {
        if std::env::var_os("UCL_PRECOMPILE_PARENT").is_none() { return Ok(None); }
        let Some(path) = std::env::var_os(COVERAGE_MAP) else { return Ok(None) };
        let dir = std::env::var_os(COVERAGE_DIR).ok_or("Missing staged compute directory for worker")?;
        Self::read_slice(Path::new(&path), PathBuf::from(dir)).map(Some)
    }

    pub(super) fn read_slice(path: &Path, dir: PathBuf) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        if bytes.len() % 16 != 0 { return Err("Incomplete compute worker coverage map".into()); }
        let keys = bytes.chunks_exact(16).map(|b| (u64::from_le_bytes(b[..8].try_into().unwrap()) as usize,
            u64::from_le_bytes(b[8..].try_into().unwrap()))).collect();
        Ok(Self::Slice(dir, keys))
    }
}
