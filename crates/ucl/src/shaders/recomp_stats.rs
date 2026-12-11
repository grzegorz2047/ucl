//! What is counted of the translations of a corpus: what is missing, and an example of each.
use super::*;

pub(super) static HEADER_SHOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `ucl shaders --example MNEMONIC`
pub(super) static EXAMPLE_FOR: std::sync::OnceLock<String> = std::sync::OnceLock::new();

#[derive(Default)]
pub(super) struct RecompAgg {
    pub(super) programs: usize,
    pub(super) complete: usize,
    pub(super) wave32: usize,
    pub(super) errors: usize,
    pub(super) error_examples: Vec<String>,
    /// mnemonic → (instructions, programs that use it)
    pub(super) missing: HashMap<String, (usize, usize)>,
    /// programs whose only missing mnemonic is this one
    pub(super) sole: HashMap<String, usize>,
    /// "mnemonic: reason" → programs
    pub(super) why: HashMap<String, usize>,
    /// (name, HLSL, profile) of complete translations kept for the DXC check
    pub(super) samples: Vec<(String, String, &'static str)>,
    /// programs translated in a graphics mode (VS / PS interface from the container)
    pub(super) by_mode: BTreeMap<String, (usize, usize)>,
    pub(super) hlsl_bytes: usize,
    /// VS / PS (the driver picks the wave size): wave32 programs (run split in 64-lane waves)
    /// and wave64 programs whose cross-lane reads break in 32-lane waves (kind → programs)
    pub(super) graphics_wave32: usize,
    pub(super) graphics_wave64: usize,
    pub(super) wave_hazards: BTreeMap<String, usize>,
    /// … and the reads of lanes ≥ 32 the 32-lane form resolves (kind → programs)
    pub(super) wave_resolved: BTreeMap<String, usize>,
    /// `--example MNEMONIC`: listing of the first program missing it, its HLSL and profile
    pub(super) example: Option<(String, String, &'static str)>,
    /// `lane_masks` (direct DXIL): programs analysed, those with no guard left, vector
    /// instructions, those still guarded, lane branches, uniform branches; failures by reason
    pub(super) lanes: [usize; 6],
    pub(super) lanes_failed: BTreeMap<String, usize>,
    /// compute programs, per-lane DXIL (`lower_dxil`) vs #1426's per-instruction form: tried,
    /// per-lane ok, per-instruction ok, both ok, per-lane bytes and per-instruction bytes where
    /// both are ok; why the per-lane form refused (first words of the reason)
    pub(super) cs_forms: [usize; 6],
    pub(super) cs_lane_why: BTreeMap<String, usize>,
    /// survey of every refusal, per stage (CS, MS): tried, wave64, per-lane ok, per-instruction
    /// ok, both ok, per-lane refused only for instructions (no structural reason), the same with
    /// the per-instruction form ok, refused by the lane-mask analysis
    pub(super) forms: BTreeMap<String, [usize; 8]>,
    /// "stage | reason" → programs (each reason once per program): every per-lane reason, the
    /// structural ones that are a program's only structural reason, the per-instruction reasons
    pub(super) lane_every: BTreeMap<String, usize>,
    pub(super) lane_sole: BTreeMap<String, usize>,
    pub(super) inst_why: BTreeMap<String, usize>,
}

impl RecompAgg {
    pub(super) fn merge(&mut self, o: RecompAgg, keep: usize) {
        self.programs += o.programs;
        self.complete += o.complete;
        self.wave32 += o.wave32;
        self.errors += o.errors;
        self.error_examples.extend(o.error_examples);
        self.error_examples.truncate(10);
        for (k, (a, b)) in o.missing {
            let e = self.missing.entry(k).or_default();
            e.0 += a;
            e.1 += b;
        }
        for (k, v) in o.sole {
            *self.sole.entry(k).or_default() += v;
        }
        for (k, v) in o.why {
            *self.why.entry(k).or_default() += v;
        }
        self.samples.extend(o.samples);
        self.samples.truncate(keep);
        if self.example.is_none() {
            self.example = o.example;
        }
        self.graphics_wave32 += o.graphics_wave32;
        self.graphics_wave64 += o.graphics_wave64;
        for (k, v) in o.wave_hazards {
            *self.wave_hazards.entry(k).or_default() += v;
        }
        for (k, v) in o.wave_resolved {
            *self.wave_resolved.entry(k).or_default() += v;
        }
        for (k, (a, b)) in o.by_mode {
            let e = self.by_mode.entry(k).or_default();
            e.0 += a;
            e.1 += b;
        }
        self.hlsl_bytes += o.hlsl_bytes;
        for (a, b) in self.lanes.iter_mut().zip(o.lanes) {
            *a += b;
        }
        for (k, v) in o.lanes_failed {
            *self.lanes_failed.entry(k).or_default() += v;
        }
        for (a, b) in self.cs_forms.iter_mut().zip(o.cs_forms) {
            *a += b;
        }
        for (k, v) in o.cs_lane_why {
            *self.cs_lane_why.entry(k).or_default() += v;
        }
        for (k, v) in o.forms {
            for (a, b) in self.forms.entry(k).or_default().iter_mut().zip(v) {
                *a += b;
            }
        }
        for (m, o) in [(&mut self.lane_every, o.lane_every), (&mut self.lane_sole, o.lane_sole), (&mut self.inst_why, o.inst_why)] {
            for (k, v) in o {
                *m.entry(k).or_default() += v;
            }
        }
    }

    pub(super) fn add(&mut self, name: &str, code: &[u8], wave64: bool, keep: usize, mode: recomp::Mode) {
        // `UCL_RECOMP_ONLY=<hash>` (the hex prefix of an `UCL_DUMP_HLSL` file): that program alone
        if let Ok(only) = std::env::var("UCL_RECOMP_ONLY") {
            if format!("{:016x}", name_hash(name)) != only {
                return;
            }
        }
        // `UCL_RECOMP_STAGES=CS,MS`: only programs of these stages
        if let Ok(st) = std::env::var("UCL_RECOMP_STAGES") {
            let l = match &mode {
                recomp::Mode::Vertex(_) => "VS",
                recomp::Mode::Pixel(_) => "PS",
                recomp::Mode::Kernel => "kernel",
                recomp::Mode::Mesh(_) => "MS",
                recomp::Mode::Geometry(_) => "GS",
                recomp::Mode::Compute(_) => "CS",
            };
            if !st.split(',').any(|x| x == l) {
                return;
            }
        }
        self.programs += 1;
        self.wave32 += !wave64 as usize;
        let (label, profile) = match &mode {
            recomp::Mode::Vertex(_) => ("VS", "vs_6_6"),
            recomp::Mode::Pixel(_) => ("PS", "ps_6_6"),
            recomp::Mode::Kernel => ("kernel", "cs_6_6"),
            recomp::Mode::Mesh(_) => ("MS", "cs_6_6"),
            recomp::Mode::Geometry(_) => ("GS", "cs_6_6"),
            recomp::Mode::Compute(_) => ("CS", "cs_6_6"),
        };
        if matches!(label, "VS" | "PS") {
            if wave64 {
                self.graphics_wave64 += 1;
                let (hz, resolved) = recomp::wave_lane_reads(code);
                for k in &hz {
                    *self.wave_hazards.entry(k.to_string()).or_default() += 1;
                }
                for k in &resolved {
                    *self.wave_resolved.entry(k.to_string()).or_default() += 1;
                }
                if !resolved.is_empty() {
                    *self.wave_resolved.entry("(programs)".into()).or_default() += 1;
                }
                if !hz.is_empty() {
                    *self.wave_hazards.entry("(programs at risk)".into()).or_default() += 1;
                }
            } else {
                self.graphics_wave32 += 1;
            }
        }
        if let recomp::Mode::Compute(cs) = &mode {
            let lane = recomp::lower_dxil::compute_code(code, cs, wave64);
            let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let inst = crate::gpu::dxil::kernel::translate_compute(code, o, cs).map(|k| k.dxil);
            self.cs_forms[0] += 1;
            self.cs_forms[1] += lane.is_ok() as usize;
            self.cs_forms[2] += inst.is_ok() as usize;
            if let (Ok(a), Ok(b)) = (&lane, &inst) {
                self.cs_forms[3] += 1;
                self.cs_forms[4] += a.len();
                self.cs_forms[5] += b.len();
            }
            if let Err(e) = &lane {
                let key: String = e.split([':', '(']).next().unwrap_or("").split_whitespace().take(5).collect::<Vec<_>>().join(" ");
                *self.cs_lane_why.entry(key).or_default() += 1;
            }
        }
        let survey_cs = match &mode {
            recomp::Mode::Compute(cs) => Some(("CS", cs.clone())),
            // the mesh pass is a compute pass of the NGG program: its threads in a 1-D group
            recomp::Mode::Mesh(ms) => Some(("MS", recomp::CsInterface { threads: [ms.threads, 1, 1], tid_components: 1, ..Default::default() })),
            _ => None,
        };
        if let Some((st, cs)) = survey_cs {
            let lane = recomp::lower_dxil::survey_compute_code(code, &cs, wave64);
            let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let inst = match &mode {
                recomp::Mode::Mesh(ms) => crate::gpu::dxil::kernel::translate_mesh(code, o, ms).map(|_| ()),
                _ => crate::gpu::dxil::kernel::translate_compute(code, o, &cs).map(|_| ()),
            };
            let mut keys: Vec<(String, bool)> = lane.iter().map(|r| (survey_key(r), survey_structural(r))).collect();
            keys.sort();
            keys.dedup();
            let structural: Vec<&String> = keys.iter().filter(|k| k.1).map(|k| &k.0).collect();
            let lm = lane.len() == 1 && ["lane conditions", "indirect jump", "branch to the entry", "irreducible", "no fixpoint", "cannot decode"].iter().any(|w| lane[0].starts_with(w));
            let f = self.forms.entry(st.to_string()).or_default();
            let bridge = !lane.is_empty() && structural.is_empty();
            for (i, c) in [true, wave64, lane.is_empty(), inst.is_ok(), lane.is_empty() && inst.is_ok(), bridge, bridge && inst.is_ok(), lm].into_iter().enumerate() {
                f[i] += c as usize;
            }
            for (k, _) in &keys {
                *self.lane_every.entry(format!("{st} | {k}")).or_default() += 1;
            }
            if let [k] = structural[..] {
                *self.lane_sole.entry(format!("{st} | {k}")).or_default() += 1;
            }
            if let Err(e) = &inst {
                *self.inst_why.entry(format!("{st} | {}", survey_key(e.lines().next().unwrap_or("")))).or_default() += 1;
            }
        }
        match recomp::lane_masks::analyze_code(code, wave64) {
            Ok(s) => {
                let counts = [1, s.guarded.is_empty() as usize, s.vector, s.guarded.len(), s.lane_branches, s.uniform_branches];
                for (a, b) in self.lanes.iter_mut().zip(counts) {
                    *a += b;
                }
            }
            Err(why) => *self.lanes_failed.entry(why.to_string()).or_default() += 1,
        }
        // `UCL_RECOMP_NO_HLSL=1`: the direct DXIL survey alone
        if std::env::var("UCL_RECOMP_NO_HLSL").is_ok() {
            return;
        }
        // `UCL_RECOMP_WINDOWS=4`: as a title with unified memory translates (`pso::mem_windows`)
        let mem_windows = std::env::var("UCL_RECOMP_WINDOWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        match recomp::translate(code, &recomp::Options { mode, wave64, mem_windows, ..Default::default() }) {
            Ok(t) => {
                let e = self.by_mode.entry(label.to_string()).or_default();
                e.0 += 1;
                e.1 += t.complete() as usize;
                self.hlsl_bytes += t.hlsl.len();
                for (m, n) in &t.unsupported {
                    let e = self.missing.entry(m.clone()).or_default();
                    e.0 += n;
                    e.1 += 1;
                }
                for k in t.unsupported_why.keys() {
                    *self.why.entry(k.clone()).or_default() += 1;
                }
                if t.unsupported.len() == 1 {
                    *self.sole.entry(t.unsupported.keys().next().unwrap().clone()).or_default() += 1;
                }
                if let (Some(want), None) = (EXAMPLE_FOR.get(), &self.example) {
                    // `--example MNEMONIC` (first program missing it) or `--example name=SUBSTR`
                    let hit = match want.strip_prefix("name=") {
                        Some(sub) => name.contains(sub),
                        None => t.unsupported.contains_key(want),
                    };
                    if hit {
                        let why: Vec<&String> = t.unsupported_why.keys().collect();
                        let mut txt = format!("{name} (mode {label}, wave{}): {why:?}
", if wave64 { 64 } else { 32 });
                        for l in crate::gpu::rdna2::disassemble(code, 0, false) {
                            txt.push_str(&format!("  {:04x}: {}
", l.pc, l.text));
                        }
                        self.example = Some((txt, t.hlsl.clone(), profile));
                    }
                }
                if t.complete() {
                    dump_hlsl(name, label, profile, &t.hlsl);
                    self.complete += 1;
                    if self.samples.len() < keep {
                        self.samples.push((name.to_string(), t.hlsl, profile));
                    }
                }
            }
            Err(e) => {
                self.errors += 1;
                if self.error_examples.len() < 10 {
                    self.error_examples.push(format!("{name}: {e}"));
                }
            }
        }
    }
}
