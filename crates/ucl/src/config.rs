//! Per-title configuration (`%LOCALAPPDATA%\UCL\<title>\ucl.toml`) and the boot record
//! the launcher hands to the host process.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `CONSOLE_TYPE_XBOX_ONE_S`
const CONSOLE_TYPE_ONE_S: u32 = 2;
/// The default of `console_type_raw`, and what the library writes for the Series X
const CONSOLE_TYPE_SERIES_X: u32 = 6;
/// What the library writes for the Series S
const CONSOLE_TYPE_SERIES_S: u32 = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// "anaconda" (Series X) or "lockhart" (Series S).
    pub device_type: String,
    /// Raw value returned by kernelx `GetConsoleType`. Series values are not public;
    /// this is a guess and can be overridden.
    pub console_type_raw: u32,
    pub gamertag: String,
    pub user_id: u64,
    pub console_id: String,
    pub sandbox_id: String,
    /// Title memory budget reported by TitleMemoryStatus (MiB); 0 = the standard budget of
    /// `device_type` (13 824 Series X, 8 192 Series S).
    pub title_memory_mb: u64,
    /// "auto" (MicrosoftGame.Config), "standard" or "advanced" title memory mode.
    pub title_memory: String,
    /// Persistent local storage quota (MiB); 0 = MicrosoftGame.Config, else 4096.
    pub pls_mb: u64,
    /// Unified (GPU-visible) memory (MiB, up to 4 × 4095: above 4095 it is split into 4 GiB
    /// windows, see `gpu::uma`); 0 = 4095 for "advanced" title memory,
    /// else 2048. `UCL_UMA_MB` overrides.
    pub uma_mb: u64,
    /// Committed coherent UMA window size (MiB, 0 = automatic 512 MiB / `uma_coherent.txt`).
    /// Sets `UCL_COHERENT_MB` when unset. Raise for titles whose committed textures exceed
    /// the default 512 MiB window (e.g. under runtimes that restrict custom env vars).
    pub coherent_mb: u64,
    pub log_level: String,
    pub log_to_stderr: bool,
    /// Executable inside the game folder (auto-detected when empty).
    pub exe: String,
    pub package_identifier: String,
    /// Xbox title id (hex) for XGameGetXboxTitleId; empty = `<TitleId>` of MicrosoftGame.Config.
    pub title_id: String,
    /// Console path prefix → target. `{game}` and `{data}` are expanded.
    pub mounts: BTreeMap<String, String>,
    /// Import DLL pattern → route: an HLE module ("kernelx.dll"), "@system" or "@stub".
    pub aliases: BTreeMap<String, String>,
    /// "dll!function" (or "*!function") → return value for auto-stubs.
    pub stub_returns: BTreeMap<String, String>,
    /// "d3d12" (real GPU, default) or "null" (no rendering).
    pub graphics: String,
    /// "auto" (high-performance GPU, then WARP), "warp", a number (that hardware adapter in
    /// high-performance order) or a part of the adapter's name ("radeon"). `UCL_ADAPTER` overrides.
    pub d3d12_adapter: String,
    /// Enable the D3D12 debug layer (needs Graphics Tools).
    pub d3d12_debug: bool,
    /// "auto" (show the title's frames in an UCL window) or "off".
    pub present: String,
    /// Raytracing tier reported by `CheckFeatureSupport(D3D12_OPTIONS5)`:
    /// "auto" (host GPU tier), "tier1_1" (11), "tier1_0" (10), or "off" (0).
    /// `UCL_RAYTRACING` overrides.
    pub raytracing: String,
    pub window_width: u32,
    pub window_height: u32,
    /// The UCL window's position: "auto" (CW_USEDEFAULT – Windows may place it on any monitor),
    /// "center" (the primary monitor's work area), or "x,y" (top-left of the window, screen
    /// coordinates; clamped into the nearest monitor's work area). `UCL_WINDOW_POS` overrides.
    pub window_pos: String,
    /// Answer `XUserGetTokenAndSignature*` with UCL's local placeholder token (for a backend of
    /// your own that accepts it). Off: the request fails as on a console that cannot reach Xbox
    /// Live (0x80072EFD), and titles go their offline way – Xbox Live's and the titles' own
    /// services would reject the placeholder anyway (game A retried its sign-in forever).
    pub xbox_live_tokens: bool,
    /// Keyboard and mouse play as the gamepad while the UCL window has the focus: WASD the
    /// left stick, the mouse the right stick (the cursor is held in the window), the mouse
    /// buttons the triggers, the wheel the bumpers (see `hle::kbm`).
    pub keyboard_mouse: bool,
    /// Per-title keyboard and mouse bindings. Omitted fields inherit UCL Default.
    #[serde(skip_serializing_if = "crate::hle::kbm::InputProfile::is_default")]
    pub(crate) input_profile: crate::hle::kbm::InputProfile,
    /// How far the right stick goes for a mouse speed: 1.0 = full deflection at 4000 mouse
    /// counts a second.
    pub mouse_sensitivity: f32,
    /// Optional direct DXIL mode ("", "1", or "all") – sets `UCL_DIRECT_DXIL` when unset.
    /// Useful under runtimes that restrict custom environment variables (e.g. prospero-win).
    pub direct_dxil: String,
    /// Optional vkd3d-proton D3D12 feature level override ("", "12_0", or "12_1") – sets
    /// `VKD3D_FEATURE_LEVEL` when unset (useful for games requiring FL 12_0 on PS5 RADV).
    pub vkd3d_feature_level: String,
    /// Network access for the title (default true). False sets `UCL_NETWORK=0` when unset.
    pub network: bool,
    /// Periodic 2 s activity & memory log (`UCL_ACTIVITY=1`).
    pub activity: bool,
    /// Heavy per-operation sparse GPU-write & lazy-texture touch telemetry (`UCL_TILE_TELEMETRY=1`).
    #[serde(default)]
    pub tile_telemetry: bool,
    /// Verbose GameInput / XUser / XTaskQueue diagnostic tracing.
    pub trace_input: bool,
    /// Log up to 128 unique blocked network targets under `network = false`.
    pub trace_net: bool,
    /// Comma-separated substrings for VFS file-open tracing (e.g. "saves,ui,options").
    pub trace_vfs: String,
    /// Function-entry RVAs (hex strings) in the main executable to hook with software call probes.
    pub sw_probes: Vec<String>,
    /// Flush `ucl.log` on every INFO line (useful for live FTP tailing on PS5).
    pub live_flush: bool,
    /// Optional `UCL_*` environment variable overrides applied at startup when unset in the host
    /// environment. Useful under runtimes that restrict custom environment variables.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// Optional extra command-line arguments passed to the title executable (merged before
    /// `patches.toml`'s `args`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Optional RVA-verified runtime byte patches applied at PE load time (merged before
    /// `patches.toml`'s `[[patches]]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patches: Vec<BytePatch>,
}

fn default_true() -> bool {
    true
}

/// One RVA-anchored, `expect`-verified runtime byte patch applied when a PE module loads.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BytePatch {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Target module basename (empty = main title executable).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub module: String,
    /// Hex ("0x...") or decimal RVA relative to the loaded module base.
    pub rva: String,
    /// Expected original bytes as hex (spaces/commas/underscores allowed). Skipped on mismatch.
    pub expect: String,
    /// Replacement bytes as hex (must match `expect` length).
    pub replace: String,
}

/// Optional per-title patch file (`%LOCALAPPDATA%\UCL\<title>\patches.toml`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct PatchFile {
    pub args: Vec<String>,
    pub patches: Vec<BytePatch>,
}

/// Load an optional `patches.toml` file. Returns an empty `PatchFile` if missing.
pub fn load_patch_file(path: &Path) -> Result<PatchFile, String> {
    match std::fs::read_to_string(path) {
        Ok(s) => toml::from_str::<PatchFile>(&s).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(PatchFile::default()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// Parse a hex (`0x...`/`0X...`) or decimal RVA (underscores allowed).
pub fn parse_rva(raw: &str) -> Option<usize> {
    let s: String = raw.trim().chars().filter(|&c| c != '_').collect();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        usize::from_str_radix(hex, 16).ok()
    } else if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        s.parse::<usize>().ok()
    } else {
        None
    }
}

/// Parse a non-empty hex byte string (whitespace/commas/underscores and optional `0x` prefixes allowed).
pub fn parse_hex_bytes(raw: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == '_') {
        if tok.is_empty() {
            continue;
        }
        let t = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")).unwrap_or(tok);
        if t.is_empty() || t.len() % 2 != 0 || !t.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        for i in (0..t.len()).step_by(2) {
            out.push(u8::from_str_radix(&t[i..i + 2], 16).ok()?);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Quote a single argument according to MSVC `CommandLineToArgvW` rules.
pub fn quote_windows_arg(arg: &str) -> String {
    if arg.is_empty() {
        return "\"\"".to_string();
    }
    if !arg.chars().any(|c| c.is_ascii_whitespace() || c == '"') {
        return arg.to_string();
    }
    let mut out = String::with_capacity(arg.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in arg.chars() {
        if ch == '\\' {
            backslashes += 1;
        } else if ch == '"' {
            for _ in 0..(backslashes * 2 + 1) {
                out.push('\\');
            }
            out.push('"');
            backslashes = 0;
        } else {
            for _ in 0..backslashes {
                out.push('\\');
            }
            backslashes = 0;
            out.push(ch);
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

/// Append quoted `extra_args` onto an existing Windows command line without dropping or trimming user args.
pub fn append_command_line(base: &str, extra_args: &[String]) -> String {
    let mut cmd = base.to_string();
    for arg in extra_args {
        if !cmd.is_empty() {
            cmd.push(' ');
        }
        cmd.push_str(&quote_windows_arg(arg));
    }
    cmd
}

/// Build a Windows command line starting with quoted `exe_path` followed by `extra_args`.
pub fn format_command_line(exe_path: &Path, extra_args: &[String]) -> String {
    let base = format!("\"{}\"", exe_path.to_string_lossy());
    append_command_line(&base, extra_args)
}

impl Config {
    /// Fill the "auto" settings from the game's MicrosoftGame.Config (if any); afterwards every
    /// setting has a concrete value. Returns what came from the manifest (for the log).
    pub fn resolve(&mut self, manifest: Option<&crate::manifest::Manifest>) -> Vec<String> {
        let mut from = Vec::new();
        let series_s = self.is_series_s();
        // "Auto" / "Advanced" in ucl.toml: read in any case, as device_type and the manifest (#106)
        self.title_memory = self.title_memory.trim().to_ascii_lowercase();
        if self.title_memory == "auto" {
            let m = manifest.and_then(|m| if series_s { m.lockhart_memory.clone() } else { m.anaconda_memory.clone() });
            if let Some(m) = &m {
                from.push(format!("title memory {m}"));
            }
            self.title_memory = m.unwrap_or_else(|| "standard".into()).to_ascii_lowercase();
        }
        // the standard budgets; "advanced" adds memory the console docs do not give publicly –
        // the standard figure stays (ucl.toml can raise it)
        self.title_memory_mb = self.title_memory_budget_mb();
        if self.pls_mb == 0 {
            self.pls_mb = match manifest.and_then(|m| m.pls_mb) {
                Some(v) => {
                    from.push(format!("PLS {v} MB"));
                    v
                }
                None => 4096,
            };
        }
        if self.title_id.is_empty() {
            if let Some(t) = manifest.and_then(|m| m.title_id.clone()) {
                from.push(format!("TitleId {t}"));
                self.title_id = t;
            }
        }
        if self.uma_mb == 0 {
            self.uma_mb = if self.title_memory == "advanced" { 4095 } else { 2048 };
        }
        from
    }

    /// TitleMemoryStatus budget (MiB): `title_memory_mb`, 0 = the device's standard budget.
    pub fn title_memory_budget_mb(&self) -> u64 {
        match self.title_memory_mb {
            0 if self.is_series_s() => 8_192,
            0 => 13_824,
            v => v,
        }
    }
}

/// Mount target of the persistent local storage drive (`XPersistentLocalStorageGetPath`).
pub const PLS_MOUNT_TARGET: &str = "{data}\\pls";

impl Config {
    pub(crate) fn pls_quota_bytes(&self) -> u64 {
        match self.pls_mb {
            0 => 4096,
            mb => mb,
        }
        .saturating_mul(1024 * 1024)
    }

    /// The console drive the title is given as its persistent local storage root ("S:\"):
    /// the drive-letter mount onto `{data}\pls`. None when the mounts have no such drive.
    pub fn pls_drive(&self) -> Option<String> {
        self.mounts.iter().find_map(|(prefix, target)| {
            let b = prefix.as_bytes();
            let target = target.replace('/', "\\");
            let is_drive = b.len() == 2 && b[0].is_ascii_alphabetic() && b[1] == b':';
            (is_drive && target.trim_end_matches('\\').eq_ignore_ascii_case(PLS_MOUNT_TARGET)).then(|| format!("{}\\", prefix.to_ascii_uppercase()))
        })
    }
}

impl Default for Config {
    fn default() -> Self {
        let mut mounts = BTreeMap::new();
        mounts.insert("GAME:".into(), "{game}".into());
        mounts.insert("G:".into(), "{game}".into());
        // the package drive of the XDK days, still used by GDK titles (game C reads all its data from there)
        mounts.insert("D:".into(), "{game}".into());
        mounts.insert("T:".into(), "{data}\\temp".into());
        // persistent local storage: on the console a folder mounted at the root of a drive
        mounts.insert("S:".into(), PLS_MOUNT_TARGET.into());
        Config {
            device_type: "anaconda".into(),
            console_type_raw: CONSOLE_TYPE_SERIES_X,
            gamertag: "Player1".into(),
            user_id: 0x0009_0000_0000_0001,
            console_id: CONSOLE_ID.into(),
            sandbox_id: "RETAIL".into(),
            title_memory_mb: 0,
            title_memory: "auto".into(),
            pls_mb: 0,
            uma_mb: 0,
            coherent_mb: 0,
            log_level: "info".into(),
            log_to_stderr: true,
            exe: String::new(),
            package_identifier: String::new(),
            title_id: String::new(),
            mounts,
            aliases: BTreeMap::new(),
            stub_returns: BTreeMap::new(),
            graphics: "d3d12".into(),
            d3d12_adapter: "auto".into(),
            d3d12_debug: false,
            present: "auto".into(),
            raytracing: "auto".into(),
            window_width: 1280,
            window_height: 720,
            window_pos: "auto".into(),
            xbox_live_tokens: false,
            keyboard_mouse: true,
            input_profile: Default::default(),
            mouse_sensitivity: 1.0,
            direct_dxil: String::new(),
            vkd3d_feature_level: String::new(),
            network: true,
            activity: false,
            tile_telemetry: false,
            trace_input: false,
            trace_net: false,
            trace_vfs: String::new(),
            sw_probes: Vec::new(),
            live_flush: false,
            env: BTreeMap::new(),
            args: Vec::new(),
            patches: Vec::new(),
        }
    }
}

const HEADER: &str = "# UCL – title configuration. Created automatically; you can edit it.\n\
# device_type: \"anaconda\" (Series X) or \"lockhart\" (Series S)\n\
# mounts: console path prefix -> folder ({game} = game folder, read-only; {data} = UCL data)\n\
# aliases: DLL pattern -> \"kernelx.dll\" / \"xgameruntime.dll\" / \"d3d12_xs.dll\" / \"@system\" / \"@stub\"\n\
# stub_returns: \"dll!Function\" -> value the stub returns (e.g. \"E_NOTIMPL\", \"0\", \"0x1\")\n\n";

/// What XSystemGetConsoleId returns on a PC and in RETAIL (the default sandbox): the console id
/// format, 38 characters, which titles size their buffer for (XSystemConsoleIdBytes).
pub const CONSOLE_ID: &str = "00000000.00000000.00000000.00000000.00";
/// The default before: 41 characters, too long for that buffer.
const OLD_CONSOLE_ID: &str = "UCL00000000000000000000000000000000000001";

impl Config {
    pub fn load_or_create(path: &Path) -> Result<Config, String> {
        match std::fs::read_to_string(path) {
            Ok(s) => {
                let mut c: Config = toml::from_str(&s).map_err(|e| format!("{}: {e}", path.display()))?;
                // default mounts added since the file was written
                for (k, v) in Config::default().mounts {
                    c.mounts.entry(k).or_insert(v);
                }
                // the old default console id, written into every ucl.toml created before
                if c.console_id == OLD_CONSOLE_ID {
                    c.console_id = CONSOLE_ID.into();
                }
                Ok(c)
            }
            // only a missing file gets the defaults written: an unreadable one (locked, not UTF-8)
            // must not be replaced by them (issue #106)
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(format!("{}: {e}", path.display())),
            Err(_) => {
                let c = Config::default();
                let body = toml::to_string_pretty(&c).map_err(|e| e.to_string())?;
                if let Some(d) = path.parent() {
                    let _ = std::fs::create_dir_all(d);
                }
                let _ = std::fs::write(path, format!("{HEADER}{body}"));
                Ok(c)
            }
        }
    }

    /// `device_type` names the Series S in any spelling `UCL_DEVICE_TYPE` takes ([`parse_device_type`]).
    pub fn is_series_s(&self) -> bool {
        parse_device_type(&self.device_type) == Some("lockhart")
    }

    /// What `GetConsoleType` returns. A title from before the Series consoles (`era`) knows only the
    /// Xbox One family, and a Series S runs it as an Xbox One S: without the settings for the
    /// Xbox One X, such as a higher resolution. A value of the user's own in `ucl.toml` wins.
    pub fn console_type(&self, era: bool) -> u32 {
        let own = !matches!(self.console_type_raw, CONSOLE_TYPE_SERIES_S | CONSOLE_TYPE_SERIES_X);
        if era && self.is_series_s() && !own {
            return CONSOLE_TYPE_ONE_S;
        }
        self.console_type_raw
    }

    /// Normalize and apply a `UCL_DEVICE_TYPE` override ("anaconda"/"series x"/"xsx"/"x" or
    /// "lockhart"/"series s"/"xss"/"s") in memory without modifying `ucl.toml`.
    /// Returns the canonical device type name when applied.
    pub fn apply_device_type_override(&mut self, raw: &str) -> Option<&'static str> {
        let canonical = parse_device_type(raw)?;
        self.device_type = canonical.into();
        Some(canonical)
    }

    /// Configured `D3D12_RAYTRACING_TIER` override for `CheckFeatureSupport(D3D12_OPTIONS5)`:
    /// `None` keeps the host GPU tier ("auto"), `Some(0 / 10 / 11)` forces NOT_SUPPORTED /
    /// TIER_1_0 / TIER_1_1. `UCL_RAYTRACING` overrides `ucl.toml`.
    pub fn raytracing_tier_override(&self) -> Option<u32> {
        let env = std::env::var("UCL_RAYTRACING").ok();
        let mode = env.as_deref().unwrap_or(self.raytracing.as_str()).trim();
        parse_raytracing_tier(mode)
    }
}

pub fn parse_device_type(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "lockhart" | "series s" | "series_s" | "xss" | "s" => Some("lockhart"),
        "anaconda" | "series x" | "series_x" | "xsx" | "x" => Some("anaconda"),
        _ => None,
    }
}

pub fn parse_raytracing_tier(mode: &str) -> Option<u32> {
    if mode.eq_ignore_ascii_case("off") || mode.eq_ignore_ascii_case("none") || mode == "0" {
        Some(0)
    } else if mode.eq_ignore_ascii_case("tier1_0") || mode.eq_ignore_ascii_case("1.0") || mode == "10" {
        Some(10)
    } else if mode.eq_ignore_ascii_case("tier1_1") || mode.eq_ignore_ascii_case("1.1") || mode == "11" {
        Some(11)
    } else {
        None
    }
}

/// Whether a `[env]` key in `ucl.toml` is permitted to be applied at host startup.
/// Restricts config-driven overrides strictly to uppercase ASCII `UCL_*` keys so a title
/// configuration file can never overwrite arbitrary OS or driver variables.
pub fn is_allowed_config_env_key(key: &str) -> bool {
    key.starts_with("UCL_")
        && key.len() > 4
        && key
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Apply allowed `UCL_*` entries from `ucl.toml`'s `[env]` table when unset in the host
/// environment. Returns `(applied_keys, rejected_keys)` in deterministic `BTreeMap` order.
pub fn apply_config_env_entries<'a>(
    entries: &'a BTreeMap<String, String>,
    mut is_set: impl FnMut(&str) -> bool,
    mut set_var: impl FnMut(&str, &str),
) -> (Vec<&'a str>, Vec<&'a str>) {
    let mut applied = Vec::new();
    let mut rejected = Vec::new();
    for (key, val) in entries {
        if !is_allowed_config_env_key(key) {
            rejected.push(key.as_str());
            continue;
        }
        if is_set(key) {
            continue;
        }
        set_var(key, val.trim());
        applied.push(key.as_str());
    }
    (applied, rejected)
}

/// Everything the host process needs; written by the launcher as JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Boot {
    pub title: String,
    pub exe_path: PathBuf,
    pub game_root: PathBuf,
    pub data_dir: PathBuf,
    pub config: Config,
}

impl Boot {
    pub fn logs_dir(&self) -> PathBuf {
        let logs = self.data_dir.join("logs");
        if crate::hle::kernelx::process::is_child() {
            logs.join(format!("child-{}", std::process::id()))
        } else {
            logs
        }
    }
    pub fn cache_dir(&self) -> PathBuf {
        self.data_dir.join("cache")
    }
    pub fn report_path(&self) -> PathBuf {
        self.logs_dir().join("report.json")
    }
    pub fn expand(&self, s: &str) -> String {
        s.replace("{game}", &self.game_root.to_string_lossy())
            .replace("{data}", &self.data_dir.to_string_lossy())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod vkd3d_feature_level_tests;
