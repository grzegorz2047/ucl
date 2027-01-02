//! The settings that key a warm pack: the switches that change pipelines, and the older key.
use super::*;

pub(crate) fn warm_settings_key() -> u64 { warm_settings(std::env::vars_os()) }
pub(crate) fn legacy_warm_settings_key() -> u64 { legacy_warm_settings(std::env::vars_os()) }

// Driver and cache directory are keyed separately. Worker PIDs, title paths, scheduling
// and observation settings do not affect the recipe the driver validates.
fn semantic_pipeline_setting(name: &str) -> bool {
    matches!(name,
        "UCL_BAR_ALIVE" | "UCL_BAR_STATE" | "UCL_COHERENT_IMAGES" | "UCL_COMPUTE_FOLLOW_SAMPLERS" | "UCL_DEBUG_CS_SUB" | "UCL_DEBUG_LOD0" |
        "UCL_DEBUG_MAGENTA" | "UCL_DEBUG_NO_CULL" | "UCL_DEBUG_NO_STENCIL" |
        "UCL_DEBUG_PS_EXPR" | "UCL_DEBUG_PS_SUB" | "UCL_DIRECT_COMPACT" |
        "UCL_DIRECT_COMPACT_NEST" | "UCL_DIRECT_DXIL" | "UCL_DIRECT_HUGE" |
        "UCL_DIRECT_MESH" | "UCL_DIRECT_SPLIT_INSTRUCTIONS" | "UCL_DXIL_NO_OPT" | "UCL_EXACT_RCP" | "UCL_HEAP_FLAT" |
        "UCL_HEAP_WINDOWS" | "UCL_LDS_TOP" | "UCL_LINK_MEM" | "UCL_MEM_ACCESSORS" |
        "UCL_MW" | "UCL_NATIVE_16BIT_STORE" | "UCL_NV_USER_ZERO_WORKAROUND" | "UCL_PAGE_ALIAS" |
        "UCL_PER_ACCESS_COHERENT" | "UCL_PER_LANE" | "UCL_PIXEL" | "UCL_POINT_SAMPLE_BIAS" |
        "UCL_RECOMP_DXIL" | "UCL_RECOMP_NO_STRUCTURED" | "UCL_SAFE_BARRIER" |
        "UCL_SPLIT_WAVE64" | "UCL_STREAM_DYNAMIC_DEPTH_BIAS" | "UCL_TWO_PASS_DRAW" | "UCL_TWO_PASS_EMPTY_MESH" |
        "UCL_TWO_PASS_FINITE_POS" | "UCL_TWO_PASS_NO_VIEW_INSTANCING" |
        "UCL_TWO_PASS_MESH_PRECLEAR_NAN" | "UCL_TWO_PASS_TRIVIAL_PS" | "UCL_UNIFORM_MEM_HANDLES" | "UCL_WAVE64_SPIN" |
        "UCL_WAVE_UNIFORM_HANDLES" | "UCL_WT" |
        "UCL_X64_ALL_MASKS" | "UCL_X64_COMPUTE_LINEARIZE" | "UCL_X64_EXECZ_MIDDLE" | "UCL_X64_GLOBAL_WAITCNT_ORDER" | "UCL_X64_LDS_MASK_DEMAND" |
        "UCL_X64_PARTNER_PRESENT_VERIFIED" | "UCL_X64_PURE_LANE_W32" | "UCL_X64_UNIFORM_BARRIER_SYNC" |
        "UCL_XC" | "UCL_XS" | "UCL_XW" | "UCL_X_FAIL" | "UCL_X_LDS_ORDER" |
        "UCL_X_LDS_TOP" | "UCL_X_SLOT" | "UCL_X_SPIN" | "UCL_X_THREADS" | "UCL_X_WAVES")
        || matches!(name, "UCL_DXIL_OPT_V2" | "UCL_WATERFALL_COLLAPSE" | "UCL_X64_COMPACT_LDS" | "UCL_DXIL_SINGLE_WINDOW_PATH")
}

/// Matches `hle::d3d12x::device_x::stream_dynamic_depth_bias_for` (default OFF; opt-in via
/// `"1"`, `"true"`, or `"TRUE"` after trimming).
fn parse_stream_dynamic_depth_bias_flag(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1") | Some("true") | Some("TRUE"))
}

pub(super) fn warm_settings(vars: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>) -> u64 {
    let mut settings = Vec::new();
    let mut raw_lds_mask_demand: Option<String> = None;
    let mut raw_global_waitcnt_order: Option<String> = None;
    let mut raw_uniform_mem_handles: Option<String> = None;
    let mut raw_wave_uniform_handles: Option<String> = None;
    let mut raw_x64_uniform_barrier_sync: Option<String> = None;
    let mut raw_x64_partner_present_verified: Option<String> = None;
    let mut raw_x64_compute_linearize: Option<String> = None;
    let mut raw_two_pass_mesh_preclear_nan: Option<String> = None;
    let mut raw_direct_mesh: Option<String> = None;
    let mut raw_compute_follow_samplers: Option<String> = None;
    let mut raw_stream_dynamic_depth_bias: Option<String> = None;
    for (name, value) in vars {
        let name = name.to_string_lossy().to_ascii_uppercase();
        if !semantic_pipeline_setting(&name) {
            continue;
        }
        let value = value.to_string_lossy().into_owned();
        if name == "UCL_DXIL_SINGLE_WINDOW_PATH" && value != "1" { continue; }
        if name == "UCL_X64_EXECZ_MIDDLE" {
            if recomp::pso::parse_x64_execz_middle(Some(&value)) {
                settings.push((name, "1".into()));
            }
            continue;
        }
        // `UCL_COHERENT_IMAGES=sync` and `=0` share the base warm pack (`local-*.plib` and
        // `translated/v2/`): selected shaders carry their own translated DXIL & pipeline-library
        // entry name, while ~90-95% of pipelines remain warm hits. Only global `=1`/`all`
        // partitions the warm-settings key.
        if name == "UCL_COHERENT_IMAGES" {
            if crate::gpu::recomp::emit::parse_coherent_images_mode(Some(&value))
                != crate::gpu::recomp::emit::CoherentImagesMode::All
            {
                continue;
            }
            settings.push((name, "1".to_string()));
            continue;
        }
        // `UCL_X64_LDS_MASK_DEMAND` defaults ON (opt-out via `0`/`false`/`off`), while
        // `UCL_X64_GLOBAL_WAITCNT_ORDER` defaults OFF (opt-in via `=1`); normalize both onto
        // their effective boolean pair so equivalent env combinations share the same
        // warm-settings key and every distinct effective state partitions cleanly.
        if name == "UCL_X64_LDS_MASK_DEMAND" {
            raw_lds_mask_demand = Some(value);
            continue;
        }
        if name == "UCL_X64_GLOBAL_WAITCNT_ORDER" {
            raw_global_waitcnt_order = Some(value);
            continue;
        }
        if name == "UCL_UNIFORM_MEM_HANDLES" {
            raw_uniform_mem_handles = Some(value.clone());
            settings.push((name, value));
            continue;
        }
        // `UCL_WAVE_UNIFORM_HANDLES` defaults OFF (opt-in `1`/`true`/`on`, and inactive whenever
        // `UCL_UNIFORM_MEM_HANDLES` is disabled): normalize opt-ins onto `"1"` and keep
        // unset/off on the base key.
        // `UCL_X64_UNIFORM_BARRIER_SYNC` defaults OFF (opt-in `1`/`true`/`on`): normalize opt-ins
        // onto `"1"` and keep unset/off on the base key.
        if name == "UCL_WAVE_UNIFORM_HANDLES" {
            raw_wave_uniform_handles = Some(value);
            continue;
        }
        if name == "UCL_X64_UNIFORM_BARRIER_SYNC" {
            raw_x64_uniform_barrier_sync = Some(value);
            continue;
        }
        if name == "UCL_X64_PARTNER_PRESENT_VERIFIED" {
            raw_x64_partner_present_verified = Some(value);
            continue;
        }
        if name == "UCL_X64_COMPUTE_LINEARIZE" {
            raw_x64_compute_linearize = Some(value);
            continue;
        }
        if name == "UCL_TWO_PASS_MESH_PRECLEAR_NAN" {
            raw_two_pass_mesh_preclear_nan = Some(value);
            continue;
        }
        if name == "UCL_DIRECT_MESH" {
            raw_direct_mesh = Some(value);
            continue;
        }
        if name == "UCL_COMPUTE_FOLLOW_SAMPLERS" {
            raw_compute_follow_samplers = Some(value);
            continue;
        }
        if name == "UCL_STREAM_DYNAMIC_DEPTH_BIAS" {
            raw_stream_dynamic_depth_bias = Some(value);
            continue;
        }
        settings.push((name, value));
    }
    let lds_on = crate::gpu::recomp::emit::parse_opt_out_flag(raw_lds_mask_demand.as_deref());
    let gw_on = crate::gpu::recomp::emit::parse_x64_global_waitcnt_order(
        raw_global_waitcnt_order.as_deref(),
        lds_on,
    );
    if lds_on {
        settings.push(("UCL_X64_LDS_MASK_DEMAND".to_string(), "1".to_string()));
    }
    if gw_on {
        settings.push(("UCL_X64_GLOBAL_WAITCNT_ORDER".to_string(), "1".to_string()));
    }
    let uniform_mem_on =
        crate::gpu::recomp::emit::parse_opt_out_flag(raw_uniform_mem_handles.as_deref());
    let wave_uniform_on = uniform_mem_on
        && crate::gpu::recomp::emit::parse_opt_in_flag(raw_wave_uniform_handles.as_deref());
    if wave_uniform_on {
        settings.push(("UCL_WAVE_UNIFORM_HANDLES".to_string(), "1".to_string()));
    }
    if crate::gpu::recomp::emit::parse_opt_in_flag(raw_x64_uniform_barrier_sync.as_deref()) {
        settings.push(("UCL_X64_UNIFORM_BARRIER_SYNC".to_string(), "1".to_string()));
    }
    if !crate::gpu::recomp::emit::parse_opt_out_flag(raw_x64_partner_present_verified.as_deref()) {
        settings.push(("UCL_X64_PARTNER_PRESENT_VERIFIED".to_string(), "0".to_string()));
    }
    if crate::gpu::recomp::emit::parse_opt_in_flag(raw_x64_compute_linearize.as_deref()) {
        settings.push(("UCL_X64_COMPUTE_LINEARIZE".to_string(), "1".to_string()));
    }
    if !crate::gpu::recomp::emit::parse_opt_out_flag(raw_two_pass_mesh_preclear_nan.as_deref()) {
        settings.push(("UCL_TWO_PASS_MESH_PRECLEAR_NAN".to_string(), "0".to_string()));
    }
    if crate::gpu::recomp::emit::parse_opt_in_flag(raw_direct_mesh.as_deref()) {
        settings.push(("UCL_DIRECT_MESH".to_string(), "1".to_string()));
    }
    if crate::gpu::recomp::emit::parse_opt_in_flag(raw_compute_follow_samplers.as_deref()) {
        settings.push(("UCL_COMPUTE_FOLLOW_SAMPLERS".to_string(), "1".to_string()));
    }
    if parse_stream_dynamic_depth_bias_flag(raw_stream_dynamic_depth_bias.as_deref()) {
        settings.push(("UCL_STREAM_DYNAMIC_DEPTH_BIAS".to_string(), "1".to_string()));
    }
    settings.sort();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"ucl-pipeline-settings-v3\0");
    for (name, value) in settings {
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    shader::fnv64(&bytes)
}

fn legacy_warm_settings(vars: impl IntoIterator<Item = (std::ffi::OsString, std::ffi::OsString)>) -> u64 {
    let mut settings = Vec::new();
    for (name, value) in vars {
        let name = name.to_string_lossy().to_ascii_uppercase();
        if !name.starts_with("UCL_") { continue; }
        if name == "UCL_DXIL_SINGLE_WINDOW_PATH" && value.to_string_lossy() != "1" { continue; }
        if name == "UCL_X64_EXECZ_MIDDLE" {
            if recomp::pso::parse_x64_execz_middle(value.to_str()) {
                settings.push((name, "1".into()));
            }
            continue;
        }
        if matches!(name.as_str(),
            "UCL_HOST" | "UCL_DATA_ROOT" | "UCL_ADAPTER" | "UCL_DXIL_CACHE" | "UCL_UMA_MB" |
            "UCL_PRECOMPILE_PARENT" | "UCL_PREPARATION_PARENT" | "UCL_PREPARATION_MENU" |
            "UCL_BUFFER_UAV_DELTA" | "UCL_BUFFER_UAV_TRACE" |
            "UCL_BUFFER_TITLE_WIDTH" | "UCL_BUFFER_TITLE_TRACE" |
            "UCL_BUFFER_SRV_DELTA" | "UCL_BUFFER_NATIVE_TRACE" |
            "UCL_WATCH_MIRROR_REUSE" | "UCL_WATCH_MIRROR_TRACE" | "UCL_WATCH_MIRROR_DELTA" |
            "UCL_WATCH_MIRROR_RUNS" | "UCL_WATCH_PHASES" | "UCL_TEXTURE_SEND_COST" | "UCL_TEXTURE_LEVEL_COST" |
            "UCL_PRECOMPILE_SLICE" | "UCL_PRECOMPILE_COVERAGE_MAP" | "UCL_PRECOMPILE_COVERAGE_DIR" |
            "UCL_DXC_THREADS" | "UCL_PIPELINE_THREADS" | "UCL_PREPARE_WORKERS" | "UCL_PREPARE_OUTER_WORKERS" | "UCL_PIPELINE_LIBRARY_OUT" | "UCL_PREPARE" |
            "UCL_LOCAL_PIPELINE_LIBRARY" | "UCL_LOCAL_PIPELINE_LIBRARY_MB" |
            "UCL_HUGE_PSO_CONCURRENCY" | "UCL_PSO_AHEAD" | "UCL_PSO_PRELOAD" |
            "UCL_SPARSE_SCAN_MASK" |
            "UCL_PREPARE_HISTORY_PRESENT" | "UCL_PREPARE_HISTORY_SECONDS" |
            "UCL_PREPARE_HISTORY_SUBMIT_ORDER" |
            "UCL_PREPARE_GRAPHICS" | "UCL_PREPARE_ALL_LIVE" | "UCL_RUN_SECONDS" | "UCL_PRESS_AT" |
            "UCL_PRESS_AFTER_POLL" | "UCL_ACTIVITY" | "UCL_SKIP_BINK" | "UCL_FRAME_DUMP" | "UCL_SHOW_FPS" |
            "UCL_FRAME_DUMP_FULL" | "UCL_PRESENT_ALLOW_TEARING" | "UCL_KEEP_DISPLAY_AWAKE" | "UCL_GPU_CULPRIT" | "UCL_DSTORAGE_LATE_PAGE_MS" | "UCL_DISPATCH_TILE_AXIS" |
            // how long binds wait and how many huge builds run at once, which builds keep a file,
            // the sync watchdogs, dumps, DRED, the network, thread dumps, placement retirement
            // and its log
            "UCL_PSO_WAIT_MS" | "UCL_GFX_PSO_WAIT_MS" | "UCL_DRIVER_BLOBS_RECLAIM" |
            "UCL_DRIVER_BLOBS_DISK_MB" | "UCL_FRAME_DUMP_PACKED" |
            "UCL_STAGE_SLICES_KIB" | "UCL_COMPACT_HISTORY_PACK" | "UCL_HISTORY_PACK_THREADS" |
            "UCL_HUGE_PSO_WANTED_CONCURRENCY" | "UCL_PSO_DISK_CACHE_MIN_MS" | "UCL_PSO_DISK_CACHE_COMPUTE_MIN_MS" | "UCL_PREPARE_CACHE_ONLY" |
            "UCL_PREPARE_STRICT" | "UCL_PREPARE_GFX_CHUNK" | "UCL_PREPARE_COMPUTE_CHUNKS" |
            "UCL_GPU_WAIT_TIMEOUT_MS" | "UCL_WAIT_TIMEOUT_MS" | "UCL_DUMP_TARGETS" | "UCL_DUMP_AFTER_S" |
            "UCL_THREAD_DUMP_AT" | "UCL_NETWORK" | "UCL_DRED" | "UCL_PLACE_RETIRE" | "UCL_PLACE_CHECK" |
            "UCL_COPY_BARRIERS")
            // logging only: the trace family
            || name.starts_with("UCL_TRACE_") {
            continue;
        }
        settings.push((name, value));
    }
    settings.sort();
    warm_blobs::digest(&settings)
}

#[cfg(all(test, any(feature = "t-d3d12x-real", feature = "t-core-host")))]
#[test]
fn buffer_rebase_and_mirror_policy_is_cache_neutral() {
    let base = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
    for key in [
        "UCL_BUFFER_UAV_DELTA", "UCL_BUFFER_UAV_TRACE",
        "UCL_BUFFER_TITLE_WIDTH", "UCL_BUFFER_TITLE_TRACE",
        "UCL_BUFFER_SRV_DELTA", "UCL_BUFFER_NATIVE_TRACE",
        "UCL_WATCH_MIRROR_REUSE", "UCL_WATCH_MIRROR_TRACE", "UCL_WATCH_MIRROR_DELTA",
        "UCL_WATCH_MIRROR_RUNS", "UCL_WATCH_PHASES", "UCL_TEXTURE_SEND_COST", "UCL_TEXTURE_LEVEL_COST",
    ] {
        for val in ["0", "1", "verify"] {
            let mut vars = base.clone();
            vars.push((key.into(), val.into()));
            assert_eq!(warm_settings(base.clone()), warm_settings(vars.clone()), "{key}");
            assert_eq!(legacy_warm_settings(base.clone()), legacy_warm_settings(vars), "{key}");
        }
    }
    let mut changed = base.clone();
    changed[0].1 = "0".into();
    assert_ne!(warm_settings(base.clone()), warm_settings(changed.clone()));
    assert_ne!(legacy_warm_settings(base), legacy_warm_settings(changed));
}

#[cfg(all(test, any(feature = "t-d3d12x-real", feature = "t-core-host")))]
#[test]
fn driver_blob_reclaim_is_cache_neutral() {
    let vars = |v: Option<&str>| {
        let mut settings = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
        if let Some(value) = v {
            settings.push(("UCL_DRIVER_BLOBS_RECLAIM".into(), value.into()));
        }
        settings
    };
    for mode in ["0", "1"] {
        assert_eq!(warm_settings(vars(None)), warm_settings(vars(Some(mode))));
        assert_eq!(legacy_warm_settings(vars(None)), legacy_warm_settings(vars(Some(mode))));
    }
}

#[cfg(all(test, any(feature = "t-d3d12x-sparse", feature = "t-core-host")))]
#[test]
fn stage_slices_preserves_both_warm_keys() {
    let base = vec![(
        std::ffi::OsString::from("UCL_DIRECT_DXIL"),
        std::ffi::OsString::from("1"),
    )];
    for value in ["0", "512", "1024", "2048"] {
        let mut settings = base.clone();
        settings.push(("UCL_STAGE_SLICES_KIB".into(), value.into()));
        assert_eq!(warm_settings(base.clone()), warm_settings(settings.clone()));
        assert_eq!(
            legacy_warm_settings(base.clone()),
            legacy_warm_settings(settings)
        );
    }
}

#[cfg(all(test, any(feature = "t-d3d12x-misc", feature = "t-core-host")))]
#[test]
fn present_allow_tearing_is_cache_neutral() {
    let vars = |v: Option<&str>| {
        let mut settings = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
        if let Some(value) = v {
            settings.push(("UCL_PRESENT_ALLOW_TEARING".into(), value.into()));
        }
        settings
    };
    for mode in ["0", "1"] {
        assert_eq!(warm_settings(vars(None)), warm_settings(vars(Some(mode))));
        assert_eq!(legacy_warm_settings(vars(None)), legacy_warm_settings(vars(Some(mode))));
    }
}

#[cfg(all(test, any(feature = "t-d3d12x-misc", feature = "t-core-host")))]
#[test]
fn keep_display_awake_is_cache_neutral() {
    let vars = |v: Option<&str>| {
        let mut settings = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
        if let Some(value) = v {
            settings.push(("UCL_KEEP_DISPLAY_AWAKE".into(), value.into()));
        }
        settings
    };
    for mode in ["0", "1"] {
        assert_eq!(warm_settings(vars(None)), warm_settings(vars(Some(mode))));
        assert_eq!(legacy_warm_settings(vars(None)), legacy_warm_settings(vars(Some(mode))));
    }
}

#[cfg(all(test, any(feature = "t-d3d12x-misc", feature = "t-core-host")))]
#[test]
fn copy_barriers_is_cache_neutral() {
    let vars = |v: Option<&str>| {
        let mut settings = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
        if let Some(value) = v {
            settings.push(("UCL_COPY_BARRIERS".into(), value.into()));
        }
        settings
    };
    for mode in ["0", "1"] {
        assert_eq!(warm_settings(vars(None)), warm_settings(vars(Some(mode))));
        assert_eq!(legacy_warm_settings(vars(None)), legacy_warm_settings(vars(Some(mode))));
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn dxil_opt_v2_and_waterfall_collapse_are_semantic_pipeline_settings() {
        assert!(semantic_pipeline_setting("UCL_DXIL_OPT_V2"));
        assert!(semantic_pipeline_setting("UCL_WATERFALL_COLLAPSE"));
        let key = |entries: &[(&str, &str)]| warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
        let plain = key(&[("UCL_DIRECT_DXIL", "1")]);
        assert_ne!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DXIL_OPT_V2", "0")]),
            "UCL_DXIL_OPT_V2=0 must partition warm-library settings key"
        );
        assert_ne!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WATERFALL_COLLAPSE", "0")]),
            "UCL_WATERFALL_COLLAPSE=0 must partition warm-library settings key"
        );
        for var in [
            "UCL_UNIFORM_MEM_HANDLES",
            "UCL_X64_GLOBAL_WAITCNT_ORDER",
            "UCL_X64_PURE_LANE_W32",
        ] {
            assert!(semantic_pipeline_setting(var), "{var} must be a semantic pipeline setting");
            assert_ne!(
                plain,
                key(&[("UCL_DIRECT_DXIL", "1"), (var, "1")]),
                "{var}=1 must partition warm-library settings key"
            );
        }
        assert!(semantic_pipeline_setting("UCL_X64_LDS_MASK_DEMAND"));
        assert_eq!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_LDS_MASK_DEMAND", "1")]),
            "UCL_X64_LDS_MASK_DEMAND defaults ON and shares base key with =1"
        );
        assert_ne!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_LDS_MASK_DEMAND", "0")]),
            "UCL_X64_LDS_MASK_DEMAND=0 must partition warm-library settings key"
        );
        assert!(semantic_pipeline_setting("UCL_X64_PARTNER_PRESENT_VERIFIED"));
        assert_eq!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_PARTNER_PRESENT_VERIFIED", "1")]),
            "UCL_X64_PARTNER_PRESENT_VERIFIED defaults ON and shares base key with =1"
        );
        assert_ne!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_PARTNER_PRESENT_VERIFIED", "0")]),
            "UCL_X64_PARTNER_PRESENT_VERIFIED=0 must partition warm-library settings key"
        );
        assert!(semantic_pipeline_setting("UCL_TWO_PASS_MESH_PRECLEAR_NAN"));
        assert_eq!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_TWO_PASS_MESH_PRECLEAR_NAN", "1")]),
            "UCL_TWO_PASS_MESH_PRECLEAR_NAN defaults ON and shares base key with =1"
        );
        assert_ne!(
            plain,
            key(&[("UCL_DIRECT_DXIL", "1"), ("UCL_TWO_PASS_MESH_PRECLEAR_NAN", "0")]),
            "UCL_TWO_PASS_MESH_PRECLEAR_NAN=0 must partition warm-library settings key"
        );
    }

    #[test]
    fn outer_workers_and_compute_disk_cache_min_ms_are_cache_neutral() {
        let v2 = |entries: &[(&str, &str)]| warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
        let v1 = |entries: &[(&str, &str)]| legacy_warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
        let base = [("UCL_DIRECT_DXIL", "1")];
        let extra = [
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_PREPARE_OUTER_WORKERS", "4"),
            ("UCL_PSO_DISK_CACHE_COMPUTE_MIN_MS", "5"),
        ];
        assert_eq!(v2(&base), v2(&extra));
        assert_eq!(v1(&base), v1(&extra));
    }

    #[test]
    fn local_pipeline_library_env_vars_are_cache_neutral() {
        let v2 = |entries: &[(&str, &str)]| warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
        let v1 = |entries: &[(&str, &str)]| legacy_warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())));
        let base = [("UCL_DIRECT_DXIL", "1")];
        let enabled = [
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_LOCAL_PIPELINE_LIBRARY", "1"),
            ("UCL_LOCAL_PIPELINE_LIBRARY_MB", "256"),
        ];
        let disabled = [
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_LOCAL_PIPELINE_LIBRARY", "0"),
            ("UCL_LOCAL_PIPELINE_LIBRARY_MB", "512"),
        ];
        assert!(!semantic_pipeline_setting("UCL_LOCAL_PIPELINE_LIBRARY"));
        assert!(!semantic_pipeline_setting("UCL_LOCAL_PIPELINE_LIBRARY_MB"));
        assert_eq!(v2(&base), v2(&enabled));
        assert_eq!(v2(&base), v2(&disabled));
        assert_eq!(v1(&base), v1(&enabled));
        assert_eq!(v1(&base), v1(&disabled));
    }

    #[test]
    fn coherent_images_sync_shares_v2_warm_settings_key_with_off_while_all_differs() {
        let v2 = |entries: &[(&str, &str)]| {
            warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())))
        };
        let unset = v2(&[("UCL_DIRECT_DXIL", "1")]);
        let off = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COHERENT_IMAGES", "0")]);
        let sync_lo = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COHERENT_IMAGES", "sync")]);
        let sync_hi = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COHERENT_IMAGES", " SYNC ")]);
        let all_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COHERENT_IMAGES", "1")]);
        let all_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COHERENT_IMAGES", "all")]);

        assert_eq!(sync_lo, off, "UCL_COHERENT_IMAGES=sync must match UCL_COHERENT_IMAGES=0");
        assert_eq!(sync_lo, unset, "UCL_COHERENT_IMAGES=sync must match unset base warm key");
        assert_eq!(sync_hi, off, "UCL_COHERENT_IMAGES=SYNC must be case/whitespace insensitive");
        assert_ne!(all_1, off, "UCL_COHERENT_IMAGES=1 must still partition warm settings key");
        assert_ne!(all_1, sync_lo, "UCL_COHERENT_IMAGES=1 must differ from sync");
        assert_eq!(all_1, all_word, "UCL_COHERENT_IMAGES=all must normalize identically to =1");
    }

    #[test]
    fn x64_global_waitcnt_order_warm_key_matches_independent_opt_in_state() {
        let v2 = |entries: &[(&str, &str)]| {
            warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())))
        };
        let base = v2(&[("UCL_DIRECT_DXIL", "1")]);
        let lds0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_LDS_MASK_DEMAND", "0")]);
        let lds0_gw0 = v2(&[
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_X64_LDS_MASK_DEMAND", "0"),
            ("UCL_X64_GLOBAL_WAITCNT_ORDER", "0"),
        ]);
        let lds0_gw1 = v2(&[
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_X64_LDS_MASK_DEMAND", "0"),
            ("UCL_X64_GLOBAL_WAITCNT_ORDER", "1"),
        ]);
        let gw0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_GLOBAL_WAITCNT_ORDER", "0")]);
        let gw1_only = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_GLOBAL_WAITCNT_ORDER", "1")]);
        let lds1_default = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_LDS_MASK_DEMAND", "1")]);
        let lds1_gw1 = v2(&[
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_X64_LDS_MASK_DEMAND", "1"),
            ("UCL_X64_GLOBAL_WAITCNT_ORDER", "1"),
        ]);
        let lds1_gw0 = v2(&[
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_X64_LDS_MASK_DEMAND", "1"),
            ("UCL_X64_GLOBAL_WAITCNT_ORDER", "0"),
        ]);

        // Equivalent effective pairs share identical keys (LDS defaults ON; GW defaults OFF).
        assert_eq!(base, lds1_default);
        assert_eq!(base, gw0);
        assert_eq!(base, lds1_gw0);
        assert_eq!(lds0, lds0_gw0);
        assert_eq!(gw1_only, lds1_gw1);
        assert_ne!(base, lds0);
        assert_ne!(base, lds1_gw1);

        // All four distinct effective (lds_mask_demand, global_waitcnt_order) states partition.
        let distinct = [lds0, lds0_gw1, lds1_default, lds1_gw1];
        for i in 0..distinct.len() {
            for j in (i + 1)..distinct.len() {
                assert_ne!(distinct[i], distinct[j], "effective states {i} and {j} must partition warm key");
            }
        }
    }

    #[test]
    fn wave_uniform_handles_and_x64_uniform_barrier_sync_opt_in_partition_warm_settings() {
        let v2 = |entries: &[(&str, &str)]| {
            warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())))
        };
        let base = v2(&[("UCL_DIRECT_DXIL", "1")]);

        // `UCL_WAVE_UNIFORM_HANDLES` defaults OFF (opt-in `1`/`true`/`on` partitions).
        let wh_on_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WAVE_UNIFORM_HANDLES", "1")]);
        let wh_on_true = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WAVE_UNIFORM_HANDLES", "true")]);
        let wh_on_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WAVE_UNIFORM_HANDLES", " ON ")]);
        let wh_off_0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WAVE_UNIFORM_HANDLES", "0")]);
        let wh_off_false = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WAVE_UNIFORM_HANDLES", "false")]);
        let wh_off_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_WAVE_UNIFORM_HANDLES", " OFF ")]);
        assert!(semantic_pipeline_setting("UCL_WAVE_UNIFORM_HANDLES"));
        assert_eq!(wh_off_0, base, "UCL_WAVE_UNIFORM_HANDLES=0 must share default-off warm key");
        assert_eq!(wh_off_false, base, "UCL_WAVE_UNIFORM_HANDLES=false must share default-off warm key");
        assert_eq!(wh_off_word, base, "UCL_WAVE_UNIFORM_HANDLES=OFF must share default-off warm key");
        assert_ne!(wh_on_1, base, "UCL_WAVE_UNIFORM_HANDLES=1 must partition warm-settings key");
        assert_ne!(wh_on_1, wh_off_0, "UCL_WAVE_UNIFORM_HANDLES=1 must partition from =0");
        assert_eq!(wh_on_true, wh_on_1, "UCL_WAVE_UNIFORM_HANDLES=true must normalize to =1");
        assert_eq!(wh_on_word, wh_on_1, "UCL_WAVE_UNIFORM_HANDLES=ON must normalize to =1");

        // `UCL_X64_UNIFORM_BARRIER_SYNC` is opt-in default OFF (`1`/`true`/`on` partitions).
        assert!(semantic_pipeline_setting("UCL_X64_UNIFORM_BARRIER_SYNC"));
        let bar_off_0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_UNIFORM_BARRIER_SYNC", "0")]);
        let bar_off_false = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_UNIFORM_BARRIER_SYNC", "false")]);
        let bar_off_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_UNIFORM_BARRIER_SYNC", " OFF ")]);
        let bar_on_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_UNIFORM_BARRIER_SYNC", "1")]);
        let bar_on_true = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_UNIFORM_BARRIER_SYNC", "true")]);
        let bar_on_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_UNIFORM_BARRIER_SYNC", " ON ")]);
        assert_eq!(bar_off_0, base, "UCL_X64_UNIFORM_BARRIER_SYNC=0 must share default-off warm key");
        assert_eq!(bar_off_false, base, "UCL_X64_UNIFORM_BARRIER_SYNC=false must share default-off warm key");
        assert_eq!(bar_off_word, base, "UCL_X64_UNIFORM_BARRIER_SYNC=OFF must share default-off warm key");
        assert_ne!(bar_on_1, base, "UCL_X64_UNIFORM_BARRIER_SYNC=1 must partition warm-settings key");
        assert_eq!(bar_on_true, bar_on_1, "UCL_X64_UNIFORM_BARRIER_SYNC=true must normalize to =1");
        assert_eq!(bar_on_word, bar_on_1, "UCL_X64_UNIFORM_BARRIER_SYNC=ON must normalize to =1");

        assert_ne!(wh_on_1, bar_on_1);

        // When UCL_UNIFORM_MEM_HANDLES is disabled, wave handle hoisting has no effect.
        let um_off = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_UNIFORM_MEM_HANDLES", "0")]);
        let um_off_wh_on = v2(&[
            ("UCL_DIRECT_DXIL", "1"),
            ("UCL_UNIFORM_MEM_HANDLES", "0"),
            ("UCL_WAVE_UNIFORM_HANDLES", "1"),
        ]);
        assert_eq!(um_off, um_off_wh_on);

        // `UCL_DIRECT_MESH` is opt-in default OFF (`1`/`true`/`on` partitions).
        assert!(semantic_pipeline_setting("UCL_DIRECT_MESH"));
        let dm_off_0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DIRECT_MESH", "0")]);
        let dm_off_false = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DIRECT_MESH", "false")]);
        let dm_off_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DIRECT_MESH", " OFF ")]);
        let dm_on_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DIRECT_MESH", "1")]);
        let dm_on_true = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DIRECT_MESH", "true")]);
        let dm_on_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_DIRECT_MESH", " ON ")]);
        assert_eq!(dm_off_0, base);
        assert_eq!(dm_off_false, base);
        assert_eq!(dm_off_word, base);
        assert_ne!(dm_on_1, base);
        assert_eq!(dm_on_true, dm_on_1);
        assert_eq!(dm_on_word, dm_on_1);

        // `UCL_X64_COMPUTE_LINEARIZE` is opt-in default OFF (`1`/`true`/`on` partitions).
        assert!(semantic_pipeline_setting("UCL_X64_COMPUTE_LINEARIZE"));
        let cl_off_0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_COMPUTE_LINEARIZE", "0")]);
        let cl_off_false = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_COMPUTE_LINEARIZE", "false")]);
        let cl_off_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_COMPUTE_LINEARIZE", " OFF ")]);
        let cl_on_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_COMPUTE_LINEARIZE", "1")]);
        let cl_on_true = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_COMPUTE_LINEARIZE", "true")]);
        let cl_on_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_X64_COMPUTE_LINEARIZE", " ON ")]);
        assert_eq!(cl_off_0, base);
        assert_eq!(cl_off_false, base);
        assert_eq!(cl_off_word, base);
        assert_ne!(cl_on_1, base);
        assert_ne!(cl_on_1, bar_on_1);
        assert_ne!(cl_on_1, dm_on_1);
        assert_eq!(cl_on_true, cl_on_1);
        assert_eq!(cl_on_word, cl_on_1);

        // `UCL_COMPUTE_FOLLOW_SAMPLERS` is opt-in default OFF (`1`/`true`/`on` partitions).
        assert!(semantic_pipeline_setting("UCL_COMPUTE_FOLLOW_SAMPLERS"));
        let cfs_off_0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COMPUTE_FOLLOW_SAMPLERS", "0")]);
        let cfs_off_false = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COMPUTE_FOLLOW_SAMPLERS", "false")]);
        let cfs_off_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COMPUTE_FOLLOW_SAMPLERS", " OFF ")]);
        let cfs_on_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COMPUTE_FOLLOW_SAMPLERS", "1")]);
        let cfs_on_true = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COMPUTE_FOLLOW_SAMPLERS", "true")]);
        let cfs_on_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_COMPUTE_FOLLOW_SAMPLERS", " ON ")]);
        assert_eq!(cfs_off_0, base);
        assert_eq!(cfs_off_false, base);
        assert_eq!(cfs_off_word, base);
        assert_ne!(cfs_on_1, base);
        assert_ne!(cfs_on_1, cl_on_1);
        assert_ne!(cfs_on_1, dm_on_1);
        assert_eq!(cfs_on_true, cfs_on_1);
        assert_eq!(cfs_on_word, cfs_on_1);
    }

    #[test]
    fn stream_dynamic_depth_bias_opt_in_partitions_warm_settings_key() {
        let v2 = |entries: &[(&str, &str)]| {
            warm_settings(entries.iter().map(|(k, v)| ((*k).into(), (*v).into())))
        };
        let base = v2(&[("UCL_DIRECT_DXIL", "1")]);

        assert!(semantic_pipeline_setting("UCL_STREAM_DYNAMIC_DEPTH_BIAS"));
        // Default OFF: unset, "", "0", trimmed " 0 ", "false", and non-accepted words ("on")
        // all map identically to the base warm-settings key (matching `device_x::stream_dynamic_depth_bias_for`).
        let off_empty = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "")]);
        let off_0 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "0")]);
        let off_0_ws = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", " 0 ")]);
        let off_false = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "false")]);
        let off_on_word = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "on")]);
        assert_eq!(off_empty, base, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=\"\" must share default-off base key");
        assert_eq!(off_0, base, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=0 must share default-off base key");
        assert_eq!(off_0_ws, base, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=\" 0 \" must share default-off base key");
        assert_eq!(off_false, base, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=false must share default-off base key");
        assert_eq!(off_on_word, base, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=on is inactive and must share base key");

        // Opt-in ON: "1", " 1 ", "true", and "TRUE" canonicalize to one distinct warm-settings key.
        let on_1 = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "1")]);
        let on_1_ws = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", " 1 ")]);
        let on_true = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "true")]);
        let on_upper = v2(&[("UCL_DIRECT_DXIL", "1"), ("UCL_STREAM_DYNAMIC_DEPTH_BIAS", "TRUE")]);
        assert_ne!(on_1, base, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=1 must partition warm-settings key");
        assert_eq!(on_1_ws, on_1, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=\" 1 \" must normalize to =1");
        assert_eq!(on_true, on_1, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=true must normalize to =1");
        assert_eq!(on_upper, on_1, "UCL_STREAM_DYNAMIC_DEPTH_BIAS=TRUE must normalize to =1");
    }
}

#[cfg(all(test, any(feature = "t-d3d12x-sparse", feature = "t-core-host")))]
#[test]
fn scan_mask_preserves_both_warm_keys() {
    let base = vec![(
        std::ffi::OsString::from("UCL_DIRECT_DXIL"),
        std::ffi::OsString::from("1"),
    )];
    for value in ["0", "1"] {
        let mut settings = base.clone();
        settings.push(("UCL_SPARSE_SCAN_MASK".into(), value.into()));
        assert_eq!(warm_settings(base.clone()), warm_settings(settings.clone()));
        assert_eq!(
            legacy_warm_settings(base.clone()),
            legacy_warm_settings(settings)
        );
    }
}

#[cfg(all(test, any(feature = "t-d3d12x-real", feature = "t-core-host")))]
#[test]
fn disk_watermark_and_dump_preserve_warm_library_migration() {
    let base = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
    for (name, value) in [("UCL_DRIVER_BLOBS_DISK_MB", "16"), ("UCL_FRAME_DUMP_PACKED", "1"), ("UCL_SHOW_FPS", "1")] {
        let mut settings = base.clone();
        settings.push((name.into(), value.into()));
        assert_eq!(warm_settings(base.clone()), warm_settings(settings.clone()));
        assert_eq!(legacy_warm_settings(base.clone()), legacy_warm_settings(settings));
    }
    // A semantic change must remain visible to the migration check.
    let mut changed = base.clone();
    changed[0].1 = "0".into();
    assert_ne!(legacy_warm_settings(base), legacy_warm_settings(changed));
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn history_tail_compact_preserves_warm_settings_and_migration() {
    let base = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
    for mode in ["0", "1"] {
        let mut vars = base.clone();
        vars.push(("UCL_COMPACT_HISTORY_PACK".into(), mode.into()));
        assert_eq!(warm_settings(base.clone()), warm_settings(vars.clone()));
        assert_eq!(legacy_warm_settings(base.clone()), legacy_warm_settings(vars));
    }
    let mut changed = base.clone();
    changed[0].1 = "0".into();
    assert_ne!(warm_settings(base.clone()), warm_settings(changed.clone()));
    assert_ne!(legacy_warm_settings(base), legacy_warm_settings(changed));
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn submit_first_preserves_warm_settings_and_migration() {
    let base = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
    for mode in ["", "0000000000000001", "0000000000000004,0000000000000002"] {
        let mut vars = base.clone();
        vars.push(("UCL_PREPARE_HISTORY_SUBMIT_ORDER".into(), mode.into()));
        assert_eq!(warm_settings(base.clone()), warm_settings(vars.clone()));
        assert_eq!(legacy_warm_settings(base.clone()), legacy_warm_settings(vars));
    }
    let mut changed = base.clone();
    changed[0].1 = "0".into();
    assert_ne!(warm_settings(base.clone()), warm_settings(changed.clone()));
    assert_ne!(legacy_warm_settings(base), legacy_warm_settings(changed));
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn history_scan_pack_preserves_warm_settings_and_migration() {
    let base = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
    for mode in ["0", "2", "3", "4"] {
        let mut vars = base.clone();
        vars.push(("UCL_HISTORY_PACK_THREADS".into(), mode.into()));
        assert_eq!(warm_settings(base.clone()), warm_settings(vars.clone()));
        assert_eq!(legacy_warm_settings(base.clone()), legacy_warm_settings(vars));
    }
    let mut changed = base.clone();
    changed[0].1 = "0".into();
    assert_ne!(warm_settings(base.clone()), warm_settings(changed.clone()));
    assert_ne!(legacy_warm_settings(base), legacy_warm_settings(changed));
}

#[cfg(all(test, any(feature = "t-recomp", feature = "t-d3d12x-real", feature = "t-core-host")))]
#[test]
fn single_window_warm_keys() {
    use std::ffi::OsString;
    let vars = |v: &str| vec![(OsString::from("UCL_DXIL_SINGLE_WINDOW_PATH"), OsString::from(v))];
    for off in ["0", "", "true"] {
        assert_eq!(warm_settings(vars(off)), warm_settings(Vec::new()));
        assert_eq!(legacy_warm_settings(vars(off)), legacy_warm_settings(Vec::new()));
    }
    assert_ne!(warm_settings(vars("1")), warm_settings(Vec::new()));
    assert_ne!(legacy_warm_settings(vars("1")), legacy_warm_settings(Vec::new()));
}

#[cfg(test)]
#[test]
fn x64_execz_middle_warm_keys_only_split_for_one() {
    assert!(semantic_pipeline_setting("UCL_X64_EXECZ_MIDDLE"));
    let keys = |raw: Option<&str>| {
        let mut vars = vec![(std::ffi::OsString::from("UCL_DIRECT_DXIL"), std::ffi::OsString::from("1"))];
        if let Some(value) = raw {
            vars.push(("UCL_X64_EXECZ_MIDDLE".into(), value.into()));
        }
        (warm_settings(vars.clone()), legacy_warm_settings(vars))
    };
    let off = keys(None);
    for value in ["0", "", "off", "true", "on", "01", "2"] {
        assert_eq!(keys(Some(value)), off);
    }
    let on = keys(Some("1"));
    assert_eq!(keys(Some(" 1 ")), on);
    assert_ne!(off.0, on.0);
    assert_ne!(off.1, on.1);
}
