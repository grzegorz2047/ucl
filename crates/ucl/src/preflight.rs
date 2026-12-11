//! What the PC has of what a run needs, checked by `ucl run` before the game starts: DXC, the
//! system XGameRuntime and the GPU the game will get (Shader Model 6.6, mesh shaders, wave
//! width). Without one of them the game still starts, but draws nothing or part of the
//! picture, so each missing piece is printed with what to do, and kept in `report.json`.

use serde::{Deserialize, Serialize};

/// How much a missing piece costs the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Ok,
    /// runs, with a known limit
    Note,
    /// part of the game is missing (no geometry, no system services, software rendering)
    Warning,
    /// the game draws nothing
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Check {
    pub level: Level,
    pub what: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

/// The GPU the game gets, as D3D12 reports it.
#[derive(Debug, Clone, Default)]
pub struct Gpu {
    pub name: String,
    pub warp: bool,
    /// (6, 6) = Shader Model 6.6
    pub shader_model: (u8, u8),
    /// the message for a missing SM 6.6 (it depends on the Agility SDK state)
    pub no_sm66: String,
    pub mesh: bool,
    pub wave_min: u32,
    pub wave_max: u32,
}

/// Everything the checks look at; `checks` turns it into the list.
#[derive(Debug, Clone)]
pub struct Found {
    pub dxc: Result<String, String>,
    /// the DXC in that folder, for its version
    pub dxc_toolchain: crate::gpu::recomp::dxc::Toolchain,
    pub xgameruntime: bool,
    pub gpu: Result<Gpu, String>,
}

fn check(level: Level, what: impl Into<String>, fix: Option<&str>) -> Check {
    Check { level, what: what.into(), fix: fix.map(str::to_string) }
}

pub fn checks(f: &Found) -> Vec<Check> {
    let mut v = Vec::new();
    match &f.gpu {
        Err(e) => v.push(check(Level::Error, format!("no D3D12 device: {e}"), Some("update the GPU driver"))),
        Ok(g) => {
            if g.warp {
                v.push(check(Level::Warning, "GPU: WARP (software renderer) – no hardware D3D12 device was usable", Some("update the GPU driver; d3d12_adapter in ucl.toml or UCL_ADAPTER picks the GPU")));
            } else {
                v.push(check(Level::Ok, format!("GPU: {}", g.name), None));
            }
            if g.shader_model < (6, 6) {
                v.push(check(Level::Error, format!("{} (has {}.{}): shaders cannot run", g.no_sm66, g.shader_model.0, g.shader_model.1), Some("update the GPU driver; on Windows 10, put the D3D12 Agility SDK's D3D12Core.dll in a D3D12 folder next to ucl.exe")));
            }
            if !g.mesh {
                v.push(check(Level::Warning, "no mesh shaders: the game's geometry and NGG programs are not drawn", Some("a GPU with D3D12 mesh shaders is needed (NVIDIA RTX 20 / GTX 16 or newer, AMD RX 6000 or newer, Intel Arc)")));
            }
            let wave64 = g.wave_min <= 64 && g.wave_max >= 64;
            let wave32 = g.wave_min <= 32 && g.wave_max >= 32;
            if !wave64 && wave32 {
                v.push(check(Level::Note, format!("waves of {}–{} lanes: the console's 64-lane programs run as two 32-lane halves (slower; vertex / pixel shaders that read lanes 32–63 can differ)", g.wave_min, g.wave_max), None));
            } else if !wave64 && !wave32 && g.wave_max > 0 {
                v.push(check(Level::Error, format!("waves of {}–{} lanes: neither 64 nor 32, the console's programs cannot run", g.wave_min, g.wave_max), None));
            }
        }
    }
    match &f.dxc {
        Ok(dir) => {
            use crate::gpu::recomp::dxc;
            let t = &f.dxc_toolchain;
            v.push(check(Level::Ok, format!("DXC {}: {dir}", t.dxcompiler), None));
            if t.outdated() {
                v.push(check(Level::Note, format!("DXC is older than {}.{}: {}", dxc::RECOMMENDED.0, dxc::RECOMMENDED.1, dxc::OUTDATED_COST), Some(dxc::OUTDATED_FIX)));
            }
        }
        Err(_) => v.push(check(Level::Error, "no DXC (dxcompiler.dll + dxil.dll): no shader can be compiled, the game draws nothing", Some("install the Windows SDK, or put dxcompiler.dll and dxil.dll next to ucl.exe (or in %UCL_DXC_DIR%)"))),
    }
    if !f.xgameruntime {
        v.push(check(Level::Warning, "no System32\\xgameruntime.dll: dialogs, text entry, game invites and game streaming are missing (UCL's own task queues, async and networking are used)", Some("install Gaming Services (Microsoft Store)")));
    }
    v
}

/// The adapter `setting` (`d3d12_adapter`, overridden by `UCL_ADAPTER`) picks – the same
/// choice and the same fallback to WARP as the D3D12 backend's device.
fn probe_gpu(setting: &str) -> Result<Gpu, String> {
    use crate::gpu::adapter::{self, Selector};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| format!("DXGI: {e}"))?;
        let sel = Selector::from_env_or(setting);
        let mut list = Vec::new();
        if sel != Selector::Warp {
            list = adapter::candidates(&factory, &sel);
            if list.is_empty() {
                list = adapter::candidates(&factory, &Selector::Auto);
            }
        }
        let adapter::Device { device: dev, name, warp, .. } = adapter::create_device(&factory, &list)?;
        // the highest model asked for that the runtime knows; a lower one comes back if that is all
        let mut shader_model = (0, 0);
        for m in [D3D_SHADER_MODEL_6_6, D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_0] {
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: m };
            if dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as _, std::mem::size_of_val(&sm) as u32).is_ok() {
                let x = sm.HighestShaderModel.0 as u32;
                shader_model = ((x >> 4) as u8, (x & 15) as u8);
                break;
            }
        }
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        let _ = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &mut o1 as *mut _ as _, std::mem::size_of_val(&o1) as u32);
        let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        let mesh = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, &mut o7 as *mut _ as _, std::mem::size_of_val(&o7) as u32).is_ok()
            && o7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0;
        let no_sm66 = crate::gpu::agility::format_no_sm66_message(&name, crate::gpu::agility::state());
        Ok(Gpu { name, warp, shader_model, no_sm66, mesh, wave_min: o1.WaveLaneCountMin, wave_max: o1.WaveLaneCountMax })
    }
}

fn xgameruntime_present() -> bool {
    let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
    std::path::Path::new(&root).join("System32").join("xgameruntime.dll").is_file()
}

/// Check this PC for a run with the adapter `setting`.
pub fn run(setting: &str) -> Vec<Check> {
    let found = Found {
        dxc: crate::gpu::recomp::dxc::location().map(|p| p.display().to_string()),
        dxc_toolchain: crate::gpu::recomp::dxc::toolchain(),
        xgameruntime: xgameruntime_present(),
        gpu: probe_gpu(setting),
    };
    checks(&found)
}

/// The checks as console lines: OK ones first as `  label`, the rest as WARNING / ERROR with
/// what to do.
pub fn print(checks: &[Check]) {
    for c in checks {
        let tag = match c.level {
            Level::Ok => "  ",
            Level::Note => "  NOTE: ",
            Level::Warning => "  WARNING: ",
            Level::Error => "  ERROR: ",
        };
        println!("{tag}{}", c.what);
        if let Some(fix) = &c.fix {
            println!("           → {fix}");
        }
    }
}

#[cfg(test)]
mod tests;
