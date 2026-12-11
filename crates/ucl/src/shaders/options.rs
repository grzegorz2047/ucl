//! The options of `ucl shaders`, and parsing them.
use super::*;

pub(super) struct ShadersOptions {
    pub(super) top: usize,
    pub(super) json: bool,
    pub(super) compile: usize,
    pub(super) recomp: bool,
    pub(super) iface: bool,
    pub(super) example: Option<String>,
    /// `--windows`; None: the runtime's count for `--precompile` / `--export-hlsl` /
    /// `--measure-pso` (`configured_runtime_windows`), 4 for `--direct`
    pub(super) windows: Option<u32>,
    pub(super) split: Option<bool>,
    pub(super) export_hlsl: Option<PathBuf>,
    pub(super) min_kb: usize,
    pub(super) count: usize,
    pub(super) record_hash: Option<u64>,
    pub(super) measure_pso: Option<u64>,
    pub(super) repeat: usize,
    pub(super) precompile: bool,
    pub(super) prepare_corpus: bool,
    pub(super) limit: usize,
    pub(super) only: Option<String>,
    pub(super) pipelines: bool,
    pub(super) used_only: bool,
    pub(super) records: Option<PathBuf>,
    pub(super) pso_manifest: Option<PathBuf>,
    pub(super) through_present: Option<u64>,
    /// `--graphics-records`: the path is a job file of `graphics_in_workers` (`graphics_worker`)
    pub(super) graphics_records: bool,
    pub(super) direct: bool,
    pub(super) sample: usize,
    pub(super) seed: u64,
    pub(super) validate: bool,
    pub(super) compare: bool,
    pub(super) threads: Option<usize>,
    pub(super) trace: bool,
    pub(super) max_bytes: usize,
    pub(super) timeout: u64,
    pub(super) lanes: bool,
    pub(super) hash: Option<u64>,
    pub(super) dump: Option<PathBuf>,
}

pub(super) fn parse_args(args: &[String]) -> Result<ShadersOptions, String> {
    let mut opts = ShadersOptions {
        top: 60,
        json: false,
        compile: 0,
        recomp: false,
        iface: false,
        example: None,
        windows: None,
        split: None,
        export_hlsl: None,
        min_kb: 1024,
        count: 2,
        record_hash: None,
        measure_pso: None,
        repeat: 1,
        precompile: false,
        prepare_corpus: false,
        limit: usize::MAX,
        only: None,
        pipelines: false,
        used_only: false,
        records: None,
        pso_manifest: None,
        through_present: None,
        graphics_records: false,
        direct: false,
        sample: 200,
        seed: 1,
        validate: false,
        compare: false,
        threads: None,
        trace: false,
        max_bytes: 16384,
        timeout: 10,
        lanes: false,
        hash: None,
        dump: None,
    };
    let mut p = crate::cli::Parser::new(args);
    while let Some(arg) = p.next_arg() {
        match arg {
            "--top" => opts.top = p.parse_usize("--top")?,
            "--json" => opts.json = true,
            "--compile" => opts.compile = p.parse_usize("--compile")?,
            "--recomp" => opts.recomp = true,
            "--iface" => opts.iface = true,
            "--example" => opts.example = Some(p.value("--example")?.to_string()),
            "--windows" => {
                let w = p.parse_usize("--windows")?;
                opts.windows = Some(u32::try_from(w).map_err(|_| format!("invalid value for --windows: {w}"))?);
            }
            "--split" => opts.split = Some(p.parse_bool_01("--split")?),
            "--export-hlsl" => opts.export_hlsl = Some(PathBuf::from(p.value("--export-hlsl")?)),
            "--min-kb" => opts.min_kb = p.parse_usize("--min-kb")?,
            "--count" => opts.count = p.parse_usize("--count")?,
            "--record-hash" => opts.record_hash = Some(p.parse_hex_u64("--record-hash")?),
            "--measure-pso" => opts.measure_pso = Some(p.parse_hex_u64("--measure-pso")?),
            "--repeat" => opts.repeat = p.parse_usize("--repeat")?,
            "--precompile" => opts.precompile = true,
            "--prepare-corpus" => opts.prepare_corpus = true,
            "--limit" => opts.limit = p.parse_usize("--limit")?,
            "--only" => opts.only = Some(p.value("--only")?.to_ascii_lowercase()),
            "--pipelines" => opts.pipelines = true,
            "--used-only" | "--used" => opts.used_only = true,
            "--records" => opts.records = Some(PathBuf::from(p.value("--records")?)),
            "--pso-manifest" => opts.pso_manifest = Some(PathBuf::from(p.value("--pso-manifest")?)),
            "--through-present" => {
                let n = p.parse_u64("--through-present")?;
                if n == 0 {
                    return Err("--through-present needs a positive present count".into());
                }
                opts.through_present = Some(n);
            }
            "--graphics-records" => opts.graphics_records = true,
            "--direct" => opts.direct = true,
            "--sample" => opts.sample = p.parse_usize("--sample")?,
            "--seed" => opts.seed = p.parse_u64("--seed")?,
            "--validate" => opts.validate = true,
            "--compare" => opts.compare = true,
            "--threads" => opts.threads = Some(p.parse_usize("--threads")?),
            "--trace" => opts.trace = true,
            "--max-bytes" => opts.max_bytes = p.parse_usize("--max-bytes")?,
            "--timeout" => opts.timeout = p.parse_u64("--timeout")?,
            "--lanes" => opts.lanes = true,
            "--hash" => opts.hash = Some(p.parse_hex_u64("--hash")?),
            "--dump" => opts.dump = Some(PathBuf::from(p.value("--dump")?)),
            other => return Err(crate::cli::Parser::unexpected(other)),
        }
    }
    Ok(opts)
}
