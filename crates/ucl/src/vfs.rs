//! Virtual file system (design §5.4).
//!
//! * Console path prefixes (`G:\`, `GAME:`, `T:\` …) are translated via mounts.
//! * The game folder is **read-only**. A write to a game file first copies that single
//!   file into `<data>\overlay\` and the write goes to the copy. Reads prefer the
//!   overlay. Deleting a game file records a "whiteout" instead of touching the original.
//! * This module is pure logic + std::fs; the Win32 hooks that feed it live in
//!   `vfs_hooks.rs`.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// Not ours – use the path unchanged.
    Pass,
    /// A console path translated to a real, writable location (e.g. T:\ → data\temp).
    Translated(String),
    /// Inside the (read-only) game folder; `rel` has no leading separator ("" = root).
    Game { rel: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Pass,
    Use(String),
    /// Use this path with a rewritten Win32 creation disposition (e.g. `TRUNCATE_EXISTING`
    /// on an un-overlaid game file becomes `CREATE_ALWAYS` in the overlay so no placeholder
    /// file is published before the native open succeeds).
    UseWithDisposition(String, u32),
    /// CREATE_ALWAYS creates an overlay file over an existing original.
    CreateOverOriginal(String),
    /// Fail with this Win32 error code.
    Fail(u32),
}

pub const ERROR_FILE_NOT_FOUND: u32 = 2;
pub const ERROR_PATH_NOT_FOUND: u32 = 3;
pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_FILE_EXISTS: u32 = 80;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_ALREADY_EXISTS: u32 = 183;
pub const ERROR_DIR_NOT_EMPTY: u32 = 145;
pub const ERROR_DIRECTORY: u32 = 267;

const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;

const GENERIC_WRITE: u32 = 0x4000_0000;
const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
const WRITE_ACCESS: u32 = GENERIC_WRITE
    | 0x1000_0000 // GENERIC_ALL
    | MAXIMUM_ALLOWED // can grant write rights even without an explicit write bit
    | 0x0000_0002 // FILE_WRITE_DATA / ADD_FILE
    | 0x0000_0004 // FILE_APPEND_DATA / ADD_SUBDIRECTORY
    | 0x0000_0010 // FILE_WRITE_EA
    | 0x0000_0100 // FILE_WRITE_ATTRIBUTES
    | 0x0001_0000 // DELETE
    | 0x0004_0000 // WRITE_DAC
    | 0x0008_0000; // WRITE_OWNER
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

pub struct Vfs {
    game_root: String,
    game_root_lc: String,
    /// UCL's data folder for the title, absolute and lower-case.
    data_root_lc: String,
    pls_root: PathBuf,
    pls_root_lc: String,
    era_pls: OnceLock<String>,
    /// Other folders UCL itself reads and writes (`own_folder`), absolute and lower-case.
    own_roots_lc: Vec<String>,
    overlay: String,
    mounts: Vec<(String, String)>,
    shared_storage: OnceLock<SharedMount>,
    whiteouts: Mutex<HashSet<String>>,
    whiteout_file: PathBuf,
    existing_drives: u32,
    unmapped: Mutex<BTreeSet<String>>,
    writes: Mutex<BTreeSet<String>>,
}

struct SharedMount {
    root: String,
    root_lc: String,
    active: std::sync::atomic::AtomicBool,
}

pub(crate) const SHARED_PATH: &str = r"T:\SharedStorage";
const ERA_PLS_PATH: &str = r"t:\persistentlocalstorage";

static VFS: OnceLock<Vfs> = OnceLock::new();

pub fn init(v: Vfs) -> &'static Vfs {
    let _ = VFS.set(v);
    VFS.get().unwrap()
}

pub fn get() -> Option<&'static Vfs> {
    VFS.get()
}

fn norm(s: &str) -> String {
    s.replace('/', "\\")
}

fn trim_sep(s: &str) -> String {
    s.trim_end_matches('\\').to_string()
}

/// `rest` (what follows a mount's prefix) below the mount's `target`, its `.` and `..` resolved
/// inside it: a `..` stops at the mount's root, as one does at a drive's root on Windows
/// (`G:\..\x` is `G:\x`) – so no console path names a file outside the folder it is mounted on.
fn below_mount(target: &str, rest: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for s in rest.split('\\') {
        match s {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        target.to_string()
    } else {
        format!("{target}\\{}", parts.join("\\"))
    }
}

fn strip_verbatim(p: &str) -> String {
    if let Some(r) = p.strip_prefix("\\\\?\\UNC\\") {
        return format!("\\\\{r}");
    }
    if let Some(r) = p.strip_prefix("\\\\?\\") {
        return r.to_string();
    }
    if let Some(r) = p.strip_prefix("\\??\\") {
        return r.to_string();
    }
    p.to_string()
}

fn is_device(p: &str) -> bool {
    let l = p.to_ascii_lowercase();
    if l.starts_with("\\\\.\\") || l.starts_with("\\\\?\\globalroot") {
        return true;
    }
    // "\\?\" / "\??\" names that are not a drive path or UNC: device interfaces
    // ("\\?\hid#vid_045e&pid_…#{guid}" – XInput opens the controller this way, SetupAPI
    // hands them out), volumes ("\\?\Volume{…}") – never files of the title
    if let Some(r) = l.strip_prefix("\\\\?\\").or_else(|| l.strip_prefix("\\??\\")) {
        let b = r.as_bytes();
        let drive = b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':';
        if !drive && !r.starts_with("unc\\") {
            return true;
        }
    }
    let base = l.trim_end_matches(':');
    matches!(base, "con" | "nul" | "prn" | "aux" | "conin$" | "conout$" | "clock$")
        || (base.len() == 4 && (base.starts_with("com") || base.starts_with("lpt")) && base.as_bytes()[3].is_ascii_digit())
}

/// Full path via GetFullPathNameW (no file system access).
pub fn full_path(p: &str) -> Option<String> {
    use windows_sys::Win32::Storage::FileSystem::GetFullPathNameW;
    let w = crate::util::wide(p);
    let mut buf = vec![0u16; 1024];
    let n = unsafe { GetFullPathNameW(w.as_ptr(), buf.len() as u32, buf.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    if n == 0 {
        return None;
    }
    if n > buf.len() {
        buf.resize(n + 1, 0);
        let n2 = unsafe { GetFullPathNameW(w.as_ptr(), buf.len() as u32, buf.as_mut_ptr(), std::ptr::null_mut()) } as usize;
        return (n2 > 0).then(|| String::from_utf16_lossy(&buf[..n2]));
    }
    Some(String::from_utf16_lossy(&buf[..n]))
}

fn logical_drives() -> u32 {
    unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() }
}

impl Vfs {
    pub fn new(game_root: &Path, data_dir: &Path, mounts: Vec<(String, String)>) -> Vfs {
        let game_root = trim_sep(&norm(&game_root.to_string_lossy()));
        let overlay_dir = data_dir.join("overlay");
        let whiteout_file = overlay_dir.join(".ucl_whiteouts");
        let whiteouts = std::fs::read_to_string(&whiteout_file)
            .map(|s| s.lines().filter(|l| !l.is_empty()).map(str::to_string).collect())
            .unwrap_or_default();
        let mut mounts: Vec<(String, String)> = mounts
            .into_iter()
            .map(|(p, t)| (p.to_ascii_lowercase().trim_end_matches(['\\', '/']).to_string(), trim_sep(&norm(&t))))
            .collect();
        // longest prefix first ("GAME:" before "G:")
        mounts.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let data_root = data_dir.to_string_lossy();
        let data_root = full_path(&data_root).unwrap_or_else(|| data_root.into_owned());
        let pls_root = Path::new(&data_root).join("pls");
        let pls_root_lc = strip_verbatim(&norm(&pls_root.to_string_lossy())).to_lowercase();
        Vfs {
            game_root_lc: game_root.to_lowercase(),
            data_root_lc: trim_sep(&norm(&data_root)).to_lowercase(),
            pls_root,
            pls_root_lc,
            era_pls: OnceLock::new(),
            own_roots_lc: Vec::new(),
            game_root,
            overlay: trim_sep(&norm(&overlay_dir.to_string_lossy())),
            mounts,
            shared_storage: OnceLock::new(),
            whiteouts: Mutex::new(whiteouts),
            whiteout_file,
            existing_drives: logical_drives(),
            unmapped: Mutex::new(BTreeSet::new()),
            writes: Mutex::new(BTreeSet::new()),
        }
    }

    /// `dir` is a folder of UCL's own outside the title's data folder – the shader cache, which
    /// titles share. A console drive mount must not translate its paths either: with the cache on
    /// the PC's D: drive ("D:" is the console's game drive) the title's process wrote its DXIL
    /// into the overlay and looked for it in the game folder, so what `ucl shaders --precompile`
    /// had put into the cache was never found and every run compiled again.
    pub fn own_folder(mut self, dir: &Path) -> Vfs {
        let dir = dir.to_string_lossy();
        let dir = full_path(&dir).unwrap_or_else(|| dir.into_owned());
        let dir = trim_sep(&strip_verbatim(&norm(&dir))).to_lowercase();
        if !dir.is_empty() {
            self.own_roots_lc.push(dir);
        }
        self
    }

    pub fn game_root(&self) -> &str {
        &self.game_root
    }

    /// Find the quota root for a path already translated by this VFS.
    pub(crate) fn pls_root_for(&self, translated: &str) -> Option<&Path> {
        let path = translated.to_lowercase();
        path.strip_prefix(&self.pls_root_lc)
            .filter(|rest| rest.is_empty() || rest.starts_with('\\'))
            .map(|_| self.pls_root.as_path())
    }

    pub(crate) fn mount_shared_storage(&self, dir: &Path) -> std::io::Result<()> {
        let mount = self.shared_storage.get_or_init(|| {
            // An explicit directory mount wins over the package default.
            let root = self.mounts.iter().find(|(p, _)| p.eq_ignore_ascii_case(SHARED_PATH))
                .map(|(_, t)| t.clone()).unwrap_or_else(|| dir.to_string_lossy().into_owned());
            let root = strip_verbatim(&norm(&full_path(&root).unwrap_or(root)));
            SharedMount { root_lc: root.to_lowercase(), root, active: std::sync::atomic::AtomicBool::new(false) }
        });
        if self.is_game_path(Path::new(&mount.root)) {
            return Err(std::io::Error::from_raw_os_error(ERROR_ACCESS_DENIED as i32));
        }
        std::fs::create_dir_all(&mount.root)?;
        mount.active.store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    pub(crate) fn unmount_shared_storage(&self) {
        if let Some(mount) = self.shared_storage.get() {
            mount.active.store(false, std::sync::atomic::Ordering::Release);
        }
    }

    // ERA also exposes the title's persistent drive as a directory on T:.
    // Create only the mount root: CreateDirectory on the first child is
    // non-recursive and the title must still be able to create that child.
    fn era_pls_root(&self) -> &str {
        self.era_pls.get_or_init(|| {
            let root = self.mounts.iter().find(|(p, _)| p == ERA_PLS_PATH)
                .map(|(_, t)| t.clone()).unwrap_or_else(|| self.pls_root.to_string_lossy().into_owned());
            let root = strip_verbatim(&norm(&full_path(&root).unwrap_or(root)));
            // An explicit mount into the package still follows overlay rules.
            if !root.to_lowercase().strip_prefix(&self.game_root_lc).is_some_and(|s| s.is_empty() || s.starts_with('\\')) {
                if let Err(e) = std::fs::create_dir_all(&root) {
                    crate::xlog_warn!("VFS: cannot create persistent storage root: {e}");
                }
            }
            root
        })
    }

    fn apply_mounts(&self, p: &str, era: bool) -> Option<String> {
        // to_ascii_lowercase keeps byte offsets, so slicing `p` with prefix.len() is safe
        let l = p.to_ascii_lowercase();
        if era && l.strip_prefix(ERA_PLS_PATH).is_some_and(|rest| rest.is_empty() || rest.starts_with('\\')) {
            return Some(below_mount(self.era_pls_root(), &p[ERA_PLS_PATH.len()..]));
        }
        if let Some(mount) = self.shared_storage.get() {
            if let Some(rest) = l.strip_prefix(r"t:\sharedstorage") {
                if (rest.is_empty() || rest.starts_with('\\')) && mount.active.load(std::sync::atomic::Ordering::Acquire) {
                    return Some(below_mount(&mount.root, &p[SHARED_PATH.len()..]));
                }
            }
        }
        // Embedded "...\GAME:\rest": some runtimes treat "GAME:\x" as a relative path and
        // prepend the current directory. A component ending in ':' is never a valid file
        // name, so it can only be a console mount – checked first, so that a drive mount
        // ("D:") does not take the path when the current directory is on that drive.
        for (prefix, target) in &self.mounts {
            if !prefix.ends_with(':') {
                continue;
            }
            let needle = format!("\\{prefix}");
            let mut from = 0;
            while let Some(i) = l[from..].find(&needle) {
                let at = from + i;
                let after = at + needle.len();
                let rest = &p[after..];
                if rest.is_empty() || rest.starts_with('\\') {
                    return Some(below_mount(target, rest));
                }
                from = after;
            }
        }
        for (prefix, target) in &self.mounts {
            if !l.starts_with(prefix.as_str()) {
                continue;
            }
            // Once managed, the directory follows the shared mount's lifetime
            // even if its backing folder came from an explicit mount.
            if self.shared_storage.get().is_some() && prefix.eq_ignore_ascii_case(SHARED_PATH) {
                continue;
            }
            let rest = &p[prefix.len()..];
            // "G:" / "GAME:" accept anything after the colon ("G:foo" == "G:\foo");
            // directory-style prefixes need a separator boundary.
            if !(prefix.ends_with(':') || rest.is_empty() || rest.starts_with('\\')) {
                continue;
            }
            return Some(below_mount(target, rest));
        }
        None
    }

    /// Classify a path using `full` to absolutise (injected for unit tests).
    pub fn classify_with(&self, path: &str, full: impl Fn(&str) -> Option<String>) -> Target {
        self.classify_with_mode(path, full, crate::hle::era_winrt::is_era_mode())
    }

    fn classify_with_mode(&self, path: &str, full: impl Fn(&str) -> Option<String>, era: bool) -> Target {
        if path.is_empty() {
            return Target::Pass;
        }
        let p = norm(path);
        if is_device(&p) {
            return Target::Pass;
        }
        let p = strip_verbatim(&p);
        if p.starts_with("\\\\") {
            return Target::Pass; // UNC
        }
        let (p, translated) = match self.apply_mounts(&p, era) {
            Some(t) if !self.in_own_folders(&p, &full) => (t, true),
            _ => (p, false),
        };
        if !translated {
            let b = p.as_bytes();
            if b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic() {
                let bit = (b[0].to_ascii_uppercase() - b'A') as u32;
                if self.existing_drives & (1 << bit) == 0 {
                    let mut u = self.unmapped.lock().unwrap();
                    if u.len() < 1000 && u.insert(p.clone()) {
                        crate::xlog_warn!("[VFS] unmapped console path: {p}");
                    }
                    return Target::Pass;
                }
            }
        }
        let Some(abs) = full(&p) else { return Target::Pass };
        let abs = trim_sep(&strip_verbatim(&norm(&abs)));
        let lc = abs.to_lowercase();
        if lc == self.game_root_lc {
            return Target::Game { rel: String::new() };
        }
        if let Some(rest) = lc.strip_prefix(&self.game_root_lc) {
            if rest.starts_with('\\') {
                return Target::Game { rel: abs[self.game_root.len() + 1..].to_string() };
            }
        }
        if translated {
            Target::Translated(abs)
        } else {
            Target::Pass
        }
    }

    /// A path that already names the game folder or one of UCL's own folders on the PC (the
    /// title's data, `own_folder`). A console drive mount ("D:") must not translate it when the
    /// PC has its folders on that drive.
    /// Only a plain drive path counts: "<game>\GAME:\x" still names a console mount.
    fn in_own_folders(&self, p: &str, full: impl Fn(&str) -> Option<String>) -> bool {
        let b = p.as_bytes();
        if !(b.len() >= 2 && b[1] == b':' && b[0].is_ascii_alphabetic()) || p[2..].contains(':') {
            return false;
        }
        let Some(abs) = full(p) else { return false };
        let lc = trim_sep(&strip_verbatim(&norm(&abs))).to_lowercase();
        let shared = self.shared_storage.get().map(|m| &m.root_lc);
        [&self.game_root_lc, &self.data_root_lc].into_iter().chain(&self.own_roots_lc).chain(shared).any(|root| {
            lc.strip_prefix(root.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with('\\'))
        })
    }

    pub(crate) fn at_package_root(&self) -> bool {
        let is_root = |path| matches!(self.classify_with(path, full_path), Target::Game { rel } if rel.is_empty());
        is_root(".") && is_root(r"G:\")
    }

    // A single leading separator is relative to the current drive. When
    // GetCurrentDirectoryW reports the package drive, the same rule must
    // hold for file opens, without changing the process working directory.
    fn classify_current_drive(&self, path: &str, era: bool) -> Target {
        if era && path.starts_with(['/', '\\']) && !path[1..].starts_with(['/', '\\'])
            && !path.starts_with(r"\??\") && self.at_package_root()
        {
            return self.classify_with(&format!("G:{path}"), full_path);
        }
        self.classify_with_mode(path, full_path, era)
    }

    pub fn classify(&self, path: &str) -> Target {
        self.classify_current_drive(path, crate::hle::era_winrt::is_era_mode())
    }

    pub fn is_game_path(&self, p: &Path) -> bool {
        matches!(self.classify(&p.to_string_lossy()), Target::Game { .. })
    }

    pub fn overlay_path(&self, rel: &str) -> String {
        if rel.is_empty() {
            self.overlay.clone()
        } else {
            format!("{}\\{rel}", self.overlay)
        }
    }

    pub fn original_path(&self, rel: &str) -> String {
        if rel.is_empty() {
            self.game_root.clone()
        } else {
            format!("{}\\{rel}", self.game_root)
        }
    }

    fn wkey(rel: &str) -> String {
        rel.to_lowercase()
    }

    pub fn is_whiteout(&self, rel: &str) -> bool {
        let k = Self::wkey(rel);
        let g = self.whiteouts.lock().unwrap();
        if g.is_empty() {
            return false;
        }
        // a whiteout on a parent directory hides everything below it
        if g.contains(&k) {
            return true;
        }
        let mut cur = k.as_str();
        while let Some((parent, _)) = cur.rsplit_once('\\') {
            if g.contains(parent) {
                return true;
            }
            cur = parent;
        }
        false
    }

    pub fn has_whiteouts_under(&self, rel_dir: &str) -> bool {
        let k = Self::wkey(rel_dir);
        let g = self.whiteouts.lock().unwrap();
        if k.is_empty() {
            return !g.is_empty();
        }
        let pre = format!("{k}\\");
        g.iter().any(|w| w.starts_with(&pre))
    }

    fn persist_whiteouts(&self, g: &HashSet<String>) {
        let _ = std::fs::create_dir_all(&self.overlay);
        let mut v: Vec<&String> = g.iter().collect();
        v.sort();
        let body: String = v.into_iter().map(|s| format!("{s}\n")).collect();
        let _ = std::fs::write(&self.whiteout_file, body);
    }

    fn add_whiteout(&self, rel: &str) {
        let mut g = self.whiteouts.lock().unwrap();
        if g.insert(Self::wkey(rel)) {
            self.persist_whiteouts(&g);
        }
    }

    fn remove_whiteout(&self, rel: &str) {
        let k = Self::wkey(rel);
        if k.is_empty() {
            return;
        }
        let mut g = self.whiteouts.lock().unwrap();
        // Walk top-down through every ancestor prefix and `k` itself.
        // If a whited-out directory is un-hidden (recreated, or a child is created under it),
        // push whiteouts down to its immediate original children so none of them resurrect.
        let mut changed = false;
        let mut end = 0;
        loop {
            let next = k[end..].find('\\').map(|i| end + i);
            let prefix = match next {
                Some(pos) => &k[..pos],
                None => k.as_str(),
            };
            if g.remove(prefix) {
                changed = true;
                let orig = self.original_path(prefix);
                if let Ok(entries) = std::fs::read_dir(&orig) {
                    for entry in entries.flatten() {
                        let name = entry.file_name().to_string_lossy().to_lowercase();
                        g.insert(format!("{prefix}\\{name}"));
                    }
                }
            }
            match next {
                Some(pos) => end = pos + 1,
                None => break,
            }
        }
        if changed {
            self.persist_whiteouts(&g);
        }
    }

    fn record_write(&self, rel: &str) {
        let mut w = self.writes.lock().unwrap();
        if w.len() < 10_000 && w.insert(rel.to_string()) {
            crate::xlog_info!("[VFS] write to a game file redirected to the overlay: {rel}");
        }
    }

    pub fn visible_in_overlay(&self, rel: &str) -> bool {
        Path::new(&self.overlay_path(rel)).exists()
    }

    pub fn visible_in_original(&self, rel: &str) -> bool {
        !self.is_whiteout(rel) && Path::new(&self.original_path(rel)).exists()
    }

    pub fn exists(&self, rel: &str) -> bool {
        self.visible_in_overlay(rel) || self.visible_in_original(rel)
    }

    pub fn is_dir(&self, rel: &str) -> bool {
        if let Ok(m) = std::fs::metadata(self.overlay_path(rel)) {
            return m.is_dir();
        }
        self.visible_in_original(rel) && Path::new(&self.original_path(rel)).is_dir()
    }

    /// Real path to read `path` from. None = hidden by a whiteout.
    pub fn real_path_for_read(&self, path: &str) -> Option<String> {
        match self.classify(path) {
            Target::Pass => Some(path.to_string()),
            Target::Translated(p) => Some(p),
            Target::Game { rel } => self.read_path_rel(&rel),
        }
    }

    pub fn read_path_rel(&self, rel: &str) -> Option<String> {
        if self.visible_in_overlay(rel) {
            return Some(self.overlay_path(rel));
        }
        if self.is_whiteout(rel) {
            return None;
        }
        Some(self.original_path(rel))
    }

    /// Stage the overlay path for a new/overwritten file (e.g. copy/move destination)
    /// without removing whiteouts or recording the write yet. Call `commit_write(rel)`
    /// only after the underlying file operation succeeds so a failed operation cannot
    /// resurrect a whited-out original.
    pub fn stage_write(&self, rel: &str) -> Result<String, u32> {
        if let Some((parent_rel, _)) = rel.rsplit_once('\\') {
            if !self.is_dir(parent_rel) {
                return Err(ERROR_PATH_NOT_FOUND);
            }
        }
        let ov = self.overlay_path(rel);
        if let Some(parent) = Path::new(&ov).parent() {
            std::fs::create_dir_all(parent).map_err(|_| ERROR_PATH_NOT_FOUND)?;
        }
        Ok(ov)
    }

    /// Finalise a staged write once the underlying file operation succeeded.
    pub fn commit_write(&self, rel: &str) {
        self.remove_whiteout(rel);
        self.record_write(rel);
    }

    /// Record removal of an overlay file and hide the game file it covered.
    pub fn commit_overlay_removal(&self, rel: &str) {
        if Path::new(&self.original_path(rel)).exists() {
            self.add_whiteout(rel);
        }
        self.record_write(rel);
    }

    /// Ensure `rel` exists in the overlay (copying the original when `keep_content`)
    /// without removing whiteouts or recording the write yet. Call `commit_write(rel)`
    /// only after the underlying file operation succeeds so a failed open cannot
    /// resurrect a whited-out original.
    pub fn prepare_write_staged(&self, rel: &str, keep_content: bool) -> Result<String, u32> {
        let ov = self.overlay_path(rel);
        if let Some(parent) = Path::new(&ov).parent() {
            std::fs::create_dir_all(parent).map_err(|_| ERROR_PATH_NOT_FOUND)?;
        }
        if keep_content && !Path::new(&ov).exists() && self.visible_in_original(rel) {
            let orig = self.original_path(rel);
            if Path::new(&orig).is_dir() {
                std::fs::create_dir_all(&ov).map_err(|_| ERROR_ACCESS_DENIED)?;
            } else {
                std::fs::copy(&orig, &ov).map_err(|_| ERROR_ACCESS_DENIED)?;
            }
        }
        Ok(ov)
    }

    /// Ensure `rel` exists in the overlay (copying the original when `keep_content`)
    /// and return the overlay path.
    pub fn prepare_write(&self, rel: &str, keep_content: bool) -> Result<String, u32> {
        let ov = self.prepare_write_staged(rel, keep_content)?;
        self.commit_write(rel);
        Ok(ov)
    }

    fn is_write(access: u32, disposition: u32, flags: u32) -> bool {
        access & WRITE_ACCESS != 0
            || matches!(disposition, CREATE_NEW | CREATE_ALWAYS | TRUNCATE_EXISTING)
            || flags & FILE_FLAG_DELETE_ON_CLOSE != 0
    }

    /// Decide how to open `target`, staging any overlay write without removing whiteouts
    /// or recording the write yet. Callers must call `commit_write(rel)` on the returned
    /// relative path only after the underlying open succeeds.
    pub fn open_decision_staged_for(&self, target: Target, access: u32, disposition: u32, flags: u32) -> (Decision, Option<String>) {
        match target {
            Target::Pass => (Decision::Pass, None),
            Target::Translated(p) => {
                if Self::is_write(access, disposition, flags) || disposition == OPEN_ALWAYS {
                    if let Some(parent) = Path::new(&p).parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                }
                (Decision::Use(p), None)
            }
            Target::Game { rel } => {
                let in_ov = self.visible_in_overlay(&rel);
                let in_orig = self.visible_in_original(&rel);
                let visible = in_ov || in_orig;
                let write = Self::is_write(access, disposition, flags) || (disposition == OPEN_ALWAYS && !visible);
                if !write {
                    let decision = match self.read_path_rel(&rel) {
                        Some(p) => Decision::Use(p),
                        None => Decision::Fail(ERROR_FILE_NOT_FOUND),
                    };
                    return (decision, None);
                }
                // Win32 CreateFile requires GENERIC_WRITE for TRUNCATE_EXISTING before checking existence.
                if disposition == TRUNCATE_EXISTING && access & GENERIC_WRITE == 0 {
                    return (Decision::Fail(ERROR_INVALID_PARAMETER), None);
                }
                match disposition {
                    CREATE_NEW if visible => return (Decision::Fail(ERROR_FILE_EXISTS), None),
                    OPEN_EXISTING | TRUNCATE_EXISTING if !visible => return (Decision::Fail(ERROR_FILE_NOT_FOUND), None),
                    _ => {}
                }
                let ov_entry = in_ov || Path::new(&self.overlay_path(&rel)).symlink_metadata().is_ok();
                if disposition == TRUNCATE_EXISTING {
                    let check_path = if in_ov { self.overlay_path(&rel) } else { self.original_path(&rel) };
                    let is_dir = if flags & FILE_FLAG_OPEN_REPARSE_POINT != 0 {
                        Path::new(&check_path).symlink_metadata().is_ok_and(|m| m.is_dir())
                    } else {
                        Path::new(&check_path).is_dir()
                    };
                    if is_dir {
                        let err = if flags & FILE_FLAG_BACKUP_SEMANTICS != 0 {
                            ERROR_INVALID_PARAMETER
                        } else {
                            ERROR_ACCESS_DENIED
                        };
                        return (Decision::Fail(err), None);
                    }
                }
                let keep = matches!(disposition, OPEN_EXISTING | OPEN_ALWAYS);
                let replaces_original = disposition == CREATE_ALWAYS
                    && !ov_entry
                    && in_orig
                    && Path::new(&self.original_path(&rel)).is_file();
                match self.prepare_write_staged(&rel, keep) {
                    Ok(p) if disposition == TRUNCATE_EXISTING && !ov_entry => (Decision::UseWithDisposition(p, CREATE_ALWAYS), Some(rel)),
                    Ok(p) if replaces_original => (Decision::CreateOverOriginal(p), Some(rel)),
                    Ok(p) => (Decision::Use(p), Some(rel)),
                    Err(e) => (Decision::Fail(e), None),
                }
            }
        }
    }

    pub fn open_decision_staged(&self, path: &str, access: u32, disposition: u32, flags: u32) -> (Decision, Option<String>) {
        self.open_decision_staged_for(self.classify(path), access, disposition, flags)
    }

    pub fn open_decision_for(&self, target: Target, access: u32, disposition: u32, flags: u32) -> Decision {
        let (decision, commit_rel) = self.open_decision_staged_for(target, access, disposition, flags);
        if let Some(rel) = commit_rel {
            self.commit_write(&rel);
        }
        decision
    }

    pub fn open_decision(&self, path: &str, access: u32, disposition: u32, flags: u32) -> Decision {
        self.open_decision_for(self.classify(path), access, disposition, flags)
    }

    pub fn delete_file(&self, rel: &str) -> Result<(), u32> {
        let ov = self.overlay_path(rel);
        let ov_path = Path::new(&ov);
        if let Ok(meta) = std::fs::metadata(ov_path) {
            if meta.is_dir() {
                return Err(ERROR_ACCESS_DENIED);
            }
            std::fs::remove_file(ov_path).map_err(|_| ERROR_ACCESS_DENIED)?;
            self.commit_overlay_removal(rel);
            return Ok(());
        }
        if !self.visible_in_original(rel) {
            return Err(ERROR_FILE_NOT_FOUND);
        }
        if Path::new(&self.original_path(rel)).is_dir() {
            return Err(ERROR_ACCESS_DENIED);
        }
        self.add_whiteout(rel);
        self.record_write(rel);
        Ok(())
    }

    pub fn create_dir(&self, rel: &str) -> Result<(), u32> {
        if self.visible_in_overlay(rel) || self.visible_in_original(rel) {
            return Err(ERROR_ALREADY_EXISTS);
        }
        std::fs::create_dir_all(self.overlay_path(rel)).map_err(|_| ERROR_PATH_NOT_FOUND)?;
        self.remove_whiteout(rel);
        self.record_write(rel);
        Ok(())
    }

    fn check_original_dir_empty(&self, rel: &str) -> Result<(), u32> {
        if self.is_whiteout(rel) {
            return Ok(());
        }
        let entries = match std::fs::read_dir(self.original_path(rel)) {
            Ok(entries) => entries,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => return Ok(()),
            Err(e) => return Err(e.raw_os_error().map(|c| c as u32).unwrap_or(ERROR_ACCESS_DENIED)),
        };
        for entry in entries {
            let entry = entry.map_err(|e| e.raw_os_error().map(|c| c as u32).unwrap_or(ERROR_ACCESS_DENIED))?;
            let child = format!("{rel}\\{}", entry.file_name().to_string_lossy());
            if !self.is_whiteout(&child) {
                return Err(ERROR_DIR_NOT_EMPTY);
            }
        }
        Ok(())
    }

    pub fn remove_dir(&self, rel: &str) -> Result<(), u32> {
        if rel.is_empty() {
            return Err(ERROR_ACCESS_DENIED);
        }
        let ov = self.overlay_path(rel);
        let ov_path = Path::new(&ov);
        if let Ok(meta) = std::fs::metadata(ov_path) {
            if !meta.is_dir() {
                return Err(ERROR_DIRECTORY);
            }
            self.check_original_dir_empty(rel)?;
            std::fs::remove_dir(ov_path).map_err(|_| ERROR_DIR_NOT_EMPTY)?;
            if Path::new(&self.original_path(rel)).exists() {
                self.add_whiteout(rel);
            }
            self.record_write(rel);
            return Ok(());
        }
        if !self.visible_in_original(rel) {
            return Err(ERROR_FILE_NOT_FOUND);
        }
        if !Path::new(&self.original_path(rel)).is_dir() {
            return Err(ERROR_DIRECTORY);
        }
        self.check_original_dir_empty(rel)?;
        self.add_whiteout(rel);
        self.record_write(rel);
        Ok(())
    }

    /// Whether directory listings under `rel_dir` must merge overlay + original.
    pub fn needs_merge(&self, rel_dir: &str) -> bool {
        Path::new(&self.overlay_path(rel_dir)).is_dir() || self.has_whiteouts_under(rel_dir)
    }

    pub fn unmapped_paths(&self) -> Vec<String> {
        self.unmapped.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default()
    }

    pub fn redirected_writes(&self) -> Vec<String> {
        self.writes.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default()
    }

    pub fn whiteouts(&self) -> Vec<String> {
        let mut v: Vec<String> = self.whiteouts.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
        v.sort();
        v
    }
}

#[cfg(test)]
mod tests;
