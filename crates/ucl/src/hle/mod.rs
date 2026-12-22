//! HLE ("high-level emulation") modules: our own implementations of console DLLs.
//!
//! A module is just a name → function address table. Routing decides which imported DLL
//! names go to which module (`kernelx.dll`, `kernel32.dll`, `api-ms-win-core-*` → kernelx;
//! `xgameruntime*.dll` → xgameruntime; `d3d12_xs.dll` → d3d12x …). Config aliases win.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::config::Config;
use crate::util::glob_match;

pub mod api_cost;
pub mod acphal;
pub mod bcpack;
pub mod bink;
pub mod d3d11x;
mod d3d11x_dxbc;
pub mod d3d12_layout;
pub mod d3d12x;
pub mod dstorage;
pub mod dxcompiler;
pub mod era_winrt;
pub mod era_xbox;
mod frame_rate;
pub mod gameinput;
pub mod kbm;
pub mod kernelx;
pub mod kinect;
pub mod mfplat;
pub mod offline_network;
pub mod opus;
pub mod playstation;
pub(crate) mod shared_storage;
pub mod thread_priority;
pub mod user;
pub mod wasapi;
pub mod x360_profile;
pub mod xaudio2;
pub mod xma2;
pub mod xg;
pub mod xgameruntime;

/// Build an export list from functions whose Rust names equal the exported names.
#[macro_export]
macro_rules! hle_exports {
    ($($name:ident),* $(,)?) => {
        vec![$( (stringify!($name), $name as usize) ),*]
    };
}

pub struct HleModule {
    /// Canonical DLL name, e.g. "kernelx.dll".
    pub name: &'static str,
    pub exports: HashMap<&'static str, usize>,
    /// Optional HLE fallbacks tried only after `fallback` system DLL lookup fails
    /// (never searched via `Registry::find_any`).
    pub fallback_exports: HashMap<&'static str, usize>,
    pub ordinals: HashMap<u16, &'static str>,
    /// For names we do not implement: real Windows DLLs to try, in order. `"@self"` is
    /// the DLL name the title imported (when it is not our canonical name).
    pub fallback: &'static [&'static str],
}

/// The real DLL a name we route here stands for.
pub const SELF: &str = "@self";

impl HleModule {
    fn new(name: &'static str, list: Vec<(&'static str, usize)>, fallback: &'static [&'static str]) -> Self {
        HleModule {
            name,
            exports: list.into_iter().collect(),
            fallback_exports: HashMap::new(),
            ordinals: HashMap::new(),
            fallback,
        }
    }

    fn with_fallback_exports(mut self, list: Vec<(&'static str, usize)>) -> Self {
        self.fallback_exports = list.into_iter().collect();
        self
    }

    /// Kernel family: the names routed here (kernel32.dll, api-ms-win-core-*) are real
    /// Windows DLLs, so LoadLibrary / GetModuleHandle hand out the genuine module.
    pub fn aliases_are_system(&self) -> bool {
        self.fallback.contains(&SELF)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    /// Index into `Registry::modules`.
    Hle(usize),
    /// Load the real DLL with LoadLibrary.
    System,
    /// Every import becomes an auto-stub.
    Stub,
}

pub struct Registry {
    pub modules: Vec<HleModule>,
    routes: Vec<(String, Route)>,
}

static REG: OnceLock<Registry> = OnceLock::new();

pub const KERNELX: &str = "kernelx.dll";
pub const XGAMERUNTIME: &str = "xgameruntime.dll";
pub const D3D12X: &str = "d3d12_xs.dll";
/// Xbox One ERA Direct3D 11.X (`d3d11_x.dll`)
pub const D3D11X: &str = "d3d11_x.dll";
/// Xbox One ERA WinRT / C++/CX hooks
pub const VCCORLIB110: &str = "vccorlib110.dll";
pub const VCCORLIB120: &str = "vccorlib120.dll";
pub const VCCORLIB140: &str = "vccorlib140.dll";
pub const COMBASE: &str = "combase.dll";
pub const ETWPLUS: &str = "etwplus.dll";
pub const D3DCOMPILER46: &str = "d3dcompiler_46.dll";
pub const XAUDIO2: &str = "xaudio2_9.dll";
pub const MMDEVAPI: &str = "mmdevapi.dll";
pub const MFPLAT: &str = "mfplat.dll";
pub const DXCOMPILER: &str = "dxcompiler_xs.dll";
/// the console's texture layout library (`xg`)
pub const XG: &str = "xg_xs.dll";
/// Xbox One texture layout library (`xg_x.dll`, 0x1740-byte XG_RESOURCE_LAYOUT)
pub const XG_X: &str = "xg_x.dll";
/// the console's DirectStorage (`dstorage`)
pub const XCRDAPI: &str = "xcrdapi.dll";
pub const SHARED_STORAGE: &str = "sharedstoragehelper.dll";
/// the console's user32 subset (windows, the message loop): the PC user32
pub const MINUSERX: &str = "minuserx.dll";
/// the console's audio processor (APU memory, its channel, SHAPE contexts), decoder (xapu) and
/// DSP (chad)
pub const ACPHAL: &str = "acphal.dll";
/// controllers (`GameInputCreate`)
pub const GAMEINPUT: &str = "gameinput.dll";

fn build(config: &Config) -> Registry {
    let mut modules = vec![
        HleModule::new(KERNELX, kernelx::exports(), &[SELF, "kernelbase.dll", "kernel32.dll", "advapi32.dll", "sechost.dll"]),
        HleModule::new(XGAMERUNTIME, xgameruntime::exports(), &[]),
        HleModule::new(D3D12X, d3d12x::exports(), &[]),
        HleModule::new(D3D11X, d3d11x::exports(), &[]),
        HleModule::new(VCCORLIB110, era_winrt::vccorlib110_exports(), &["vccorlib110.dll"])
            .with_fallback_exports(era_winrt::vccorlib_fallback_exports()),
        HleModule::new(VCCORLIB120, era_winrt::vccorlib120_exports(), &["vccorlib120.dll"])
            .with_fallback_exports(era_winrt::vccorlib_fallback_exports()),
        HleModule::new(VCCORLIB140, era_winrt::vccorlib140_exports(), &["vccorlib140.dll"])
            .with_fallback_exports(era_winrt::vccorlib_fallback_exports()),
        HleModule::new(COMBASE, era_winrt::combase_exports(), &["combase.dll"]),
        HleModule::new(ETWPLUS, era_winrt::etwplus_exports(), &[]),
        HleModule::new(D3DCOMPILER46, d3d11x_dxbc::d3dcompiler_exports(), &["d3dcompiler_47.dll"]),
        HleModule::new(XAUDIO2, xaudio2::exports(), &["xaudio2_9.dll"]),
        HleModule::new(MMDEVAPI, wasapi::exports(), &[MMDEVAPI]),
        HleModule::new(MFPLAT, mfplat::exports(), &["mfplat.dll"]),
        HleModule::new(DXCOMPILER, dxcompiler::exports(), &[]),
        HleModule::new(MINUSERX, user::exports(), &["user32.dll"]),
        HleModule::new(XCRDAPI, dstorage::exports(), &[]),
        HleModule::new(SHARED_STORAGE, shared_storage::exports(), &[]),
        HleModule::new(XG, xg::exports(), &[]),
        HleModule::new(XG_X, xg::exports_xb1(), &[]),
        HleModule::new(ACPHAL, acphal::exports(), &[]),
        HleModule::new(GAMEINPUT, gameinput::exports(), &[]),
    ];
    let offline = offline_network::enabled();
    if offline {
        // the system's own network functions too, for whatever reaches them (#305)
        offline_network::install_system_hooks();
        let mut m = HleModule::new(offline_network::NETOFF, offline_network::exports(), &[SELF]);
        m.ordinals = offline_network::ordinals().into_iter().collect();
        modules.push(m);
    }
    let idx = |n: &str| modules.iter().position(|m| m.name == n).unwrap();
    let mut routes: Vec<(String, Route)> = Vec::new();
    // user aliases first – they take precedence
    for (pat, target) in &config.aliases {
        let t = target.trim().to_ascii_lowercase();
        let route = match t.as_str() {
            "@system" => Some(Route::System),
            "@stub" => Some(Route::Stub),
            other => modules
                .iter()
                .position(|m| m.name == crate::util::dll_key(other))
                .map(Route::Hle),
        };
        match route {
            Some(r) => routes.push((pat.to_ascii_lowercase(), r)),
            None => crate::xlog_warn!("aliases: unknown target '{target}' for '{pat}' – skipping"),
        }
    }
    let k = idx(KERNELX);
    // the console's *legacy / minappmodelx DLLs: kernel32 / advapi32 functions (game B takes
    // GetProcessAffinityMask / SetThreadAffinityMask from kernel32legacy) and app-state notifications
    for p in [
        "kernelx.dll",
        "kernel32.dll",
        "kernelbase.dll",
        "advapi32.dll",
        "kernel32legacy.dll",
        "advapi32legacy.dll",
        "minappmodelx.dll",
        "xmem.dll",
        "api-ms-win-core-*",
        "ext-ms-win-core-*",
    ] {
        routes.push((p.into(), Route::Hle(k)));
    }
    let x = idx(XGAMERUNTIME);
    for p in ["xgameruntime.dll", "xgameruntime*.dll", "xgameplatform.dll"] {
        routes.push((p.into(), Route::Hle(x)));
    }
    let d = idx(D3D12X);
    for p in ["d3d12_xs.dll", "d3d12_x.dll", "d3d12x.dll"] {
        routes.push((p.into(), Route::Hle(d)));
    }
    let d11 = idx(D3D11X);
    for p in ["d3d11_x.dll", "d3d11x.dll"] {
        routes.push((p.into(), Route::Hle(d11)));
    }
    routes.push(("vccorlib110.dll".into(), Route::Hle(idx(VCCORLIB110))));
    routes.push(("vccorlib120.dll".into(), Route::Hle(idx(VCCORLIB120))));
    routes.push(("vccorlib140.dll".into(), Route::Hle(idx(VCCORLIB140))));
    routes.push(("combase.dll".into(), Route::Hle(idx(COMBASE))));
    routes.push(("etwplus.dll".into(), Route::Hle(idx(ETWPLUS))));
    let d3dc = idx(D3DCOMPILER46);
    routes.push(("d3dcompiler_46.dll".into(), Route::Hle(d3dc)));
    routes.push(("d3dcompiler_47.dll".into(), Route::Hle(d3dc)));
    let a = idx(XAUDIO2);
    for p in ["xaudio2_9.dll", "xaudio2_9d.dll", "xaudio2_9redist.dll"] {
        routes.push((p.into(), Route::Hle(a)));
    }
    routes.push((MMDEVAPI.into(), Route::Hle(idx(MMDEVAPI))));
    let mf = idx(MFPLAT);
    routes.push((MFPLAT.into(), Route::Hle(mf)));
    let u = idx(MINUSERX);
    routes.push((MINUSERX.into(), Route::Hle(u)));
    // the console's ntuser API sets: Windows' user32 but for the ANSI window functions (`user`)
    routes.push(("ext-ms-win-rtcore-ntuser-window-ansi-*".into(), Route::Hle(u)));
    // … and its Unicode window functions: CreateWindowExW makes the console's screen, the rest
    // is user32 (the module's fallback)
    routes.push(("ext-ms-win-rtcore-ntuser-window-l1-*".into(), Route::Hle(u)));
    let s = idx(XCRDAPI);
    routes.push((XCRDAPI.into(), Route::Hle(s)));
    routes.push((SHARED_STORAGE.into(), Route::Hle(idx(SHARED_STORAGE))));
    let g = idx(XG);
    routes.push(("xg_xs.dll".into(), Route::Hle(g)));
    let gx = idx(XG_X);
    for p in ["xg_x.dll", "xg.dll"] {
        routes.push((p.into(), Route::Hle(gx)));
    }
    let ap = idx(ACPHAL);
    for p in ["acphal.dll", "xapu.dll", "chad.dll"] {
        routes.push((p.into(), Route::Hle(ap)));
    }
    let gi = idx(GAMEINPUT);
    routes.push((GAMEINPUT.into(), Route::Hle(gi)));
    let c = idx(DXCOMPILER);
    for p in ["dxcompiler_xs.dll", "dxcompiler_x.dll"] {
        routes.push((p.into(), Route::Hle(c)));
    }
    if offline {
        let n = idx(offline_network::NETOFF);
        for p in ["winhttp.dll", "ws2_32.dll"] {
            routes.push((p.into(), Route::Hle(n)));
        }
    }
    Registry { modules, routes }
}

pub fn init(config: &Config) {
    let _ = REG.set(build(config));
}

pub fn registry() -> &'static Registry {
    REG.get_or_init(|| build(&Config::default()))
}

impl Registry {
    pub fn route(&self, dll_key: &str) -> Option<&Route> {
        self.routes.iter().find(|(p, _)| glob_match(p, dll_key)).map(|(_, r)| r)
    }

    pub fn module_by_name(&self, name: &str) -> Option<&HleModule> {
        let k = crate::util::dll_key(name);
        self.modules.iter().find(|m| m.name == k)
    }

    /// Which HLE module (if any) a DLL name routes to.
    pub fn hle_for(&self, dll_key: &str) -> Option<&HleModule> {
        match self.route(dll_key)? {
            Route::Hle(i) => self.modules.get(*i),
            _ => None,
        }
    }

    /// Cross-module lookup: functions whose hosting DLL on the console is unknown
    /// (e.g. XMem*, XThread*) are found wherever we implemented them.
    pub fn find_any(&self, name: &str) -> Option<(&HleModule, usize)> {
        self.modules
            .iter()
            .find_map(|m| m.exports.get(name).map(|&a| (m, a)))
    }
}

#[cfg(test)]
mod tests;
