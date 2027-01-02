//! Reading a corpus: its inputs and files, the counts of formats and stages, the coverage.
use super::*;

#[derive(Default)]
pub(super) struct Agg {
    /// translate programs (`--recomp`), keep this many complete HLSL samples
    pub(super) recomp_on: bool,
    pub(super) keep: usize,
    pub(super) rc: RecompAgg,
    pub(super) iface_on: bool,
    pub(super) iface: IfaceAgg,
    pub(super) total: usize,
    pub(super) by_kind: BTreeMap<String, usize>,
    pub(super) by_stage: BTreeMap<String, usize>,
    pub(super) by_hw: BTreeMap<String, usize>,
    pub(super) fssm: usize,
    pub(super) programs: usize,
    pub(super) data_blocks: usize,
    pub(super) no_code: usize,
    pub(super) failed: Vec<String>,
    pub(super) failed_count: usize,
    /// examples: FSSM with several programs, programs with undecodable dwords
    pub(super) odd: Vec<String>,
    pub(super) odd_count: usize,
    pub(super) inflate_errors: usize,
    pub(super) insts: xbox::InstStats,
    /// in how many shaders a mnemonic appears
    pub(super) shader_count: HashMap<String, usize>,
    /// distinct mnemonics of every console shader (for coverage)
    pub(super) sets: Vec<Vec<String>>,
}

impl Agg {
    fn merge(&mut self, o: Agg) {
        self.total += o.total;
        for (k, v) in o.by_kind {
            *self.by_kind.entry(k).or_default() += v;
        }
        for (k, v) in o.by_stage {
            *self.by_stage.entry(k).or_default() += v;
        }
        for (k, v) in o.by_hw {
            *self.by_hw.entry(k).or_default() += v;
        }
        self.fssm += o.fssm;
        self.programs += o.programs;
        self.data_blocks += o.data_blocks;
        self.no_code += o.no_code;
        self.failed_count += o.failed_count;
        self.failed.extend(o.failed);
        self.failed.truncate(20);
        self.odd_count += o.odd_count;
        self.odd.extend(o.odd);
        self.odd.truncate(20);
        self.inflate_errors += o.inflate_errors;
        self.insts.merge(&o.insts);
        for (k, v) in o.shader_count {
            *self.shader_count.entry(k).or_default() += v;
        }
        self.sets.extend(o.sets);
        let keep = self.keep;
        self.rc.merge(o.rc, keep);
        self.iface.merge(o.iface);
    }

    pub(super) fn add(&mut self, name: &str, blob: &[u8]) {
        self.total += 1;
        let (kind, _) = shader::classify(blob);
        *self.by_kind.entry(kind.label().to_string()).or_default() += 1;
        if kind != shader::Kind::XboxNative {
            return;
        }
        let Some(sh) = xbox::parse(blob) else { return };
        *self.by_stage.entry(sh.stage.clone()).or_default() += 1;
        let mut failed = !sh.notes.is_empty() || sh.fssm.is_empty();
        let mut st = xbox::InstStats::default();
        for f in &sh.fssm {
            self.fssm += 1;
            *self.by_hw.entry(f.stage_label()).or_default() += 1;
            self.programs += f.programs.len();
            self.data_blocks += f.data_blocks.len();
            if f.programs.is_empty() {
                self.no_code += 1;
            }
            failed |= f.error.is_some() || f.programs.is_empty() || !f.code_from_header;
        }
        st.add_shader(&sh);
        let multi = sh.fssm.iter().filter(|f| f.programs.len() > 1).count();
        if multi > 0 || st.undecoded > 0 {
            self.odd_count += 1;
            if self.odd.len() < 20 {
                self.odd.push(format!("{name}: FSSMs with several programs: {multi}, undecoded dwords: {}", st.undecoded));
            }
        }
        if failed {
            self.failed_count += 1;
            if self.failed.len() < 20 {
                let why: Vec<String> =
                    sh.notes.iter().cloned().chain(sh.fssm.iter().filter_map(|f| f.error.clone())).collect();
                self.failed.push(format!("{name}: {}", if why.is_empty() { "no code / code found by scanning".into() } else { why.join("; ") }));
            }
        }
        if self.iface_on {
            self.iface.add(name, blob, &sh);
        }
        // `--example name=SUBSTR` only needs the matching programs
        let wanted = match EXAMPLE_FOR.get().and_then(|w| w.strip_prefix("name=")) {
            Some(sub) => name.contains(sub),
            None => true,
        };
        if self.recomp_on && wanted {
            for (fi, f) in sh.fssm.iter().enumerate() {
                let mode = recomp::interface(blob, &sh, f).unwrap_or(recomp::Mode::Kernel);
                for p in &f.programs {
                    let keep = self.keep;
                    let code = &f.data[p.offset..p.offset + p.len];
                    self.rc.add(&format!("{name} FSSM#{fi}"), code, recomp::fssm_wave64(f, code), keep, mode.clone());
                    // `--example name=…`: FSSM header (up to the code) as dwords, once
                    if EXAMPLE_FOR.get().is_some_and(|w| w.starts_with("name=")) && !HEADER_SHOWN.swap(true, Ordering::Relaxed) {
                        let end = f.code.map(|c| c.0).unwrap_or(0x400).min(f.data.len()).min(0x800);
                        let mut txt = format!("FSSM header {name} (up to the code, {end:#x} B):
");
                        for (i, c) in f.data[..end].chunks(4).enumerate() {
                            if i % 8 == 0 {
                                txt.push_str(&format!("  {:04x}:", i * 4));
                            }
                            let v = u32::from_le_bytes([c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0), *c.get(3).unwrap_or(&0)]);
                            txt.push_str(&format!(" {v:08x}"));
                            if i % 8 == 7 {
                                txt.push(10 as char);
                            }
                        }
                        println!("{txt}");
                    }
                }
            }
        }
        let set: Vec<String> = st.by_mnemonic.keys().cloned().collect();
        for m in &set {
            *self.shader_count.entry(m.clone()).or_default() += 1;
        }
        self.sets.push(set);
        self.insts.merge(&st);
    }
}

pub(super) enum Input {
    Pack { data: Vec<u8>, records: Vec<pack::Record> },
    Files(Vec<PathBuf>),
    Module { path: PathBuf, stamp: String, shaders: Vec<Vec<u8>> },
}

impl Input {
    pub(super) fn len(&self) -> usize {
        match self {
            Input::Pack { records, .. } => records.len(),
            Input::Files(f) => f.len(),
            Input::Module { shaders, .. } => shaders.len(),
        }
    }

    /// (name, blob); blob is None when a record does not inflate
    pub(super) fn get(&self, i: usize) -> (String, Option<Vec<u8>>) {
        match self {
            Input::Pack { data, records } => (format!("{} @{:#x}", records[i].name, records[i].offset), pack::inflate(data, &records[i])),
            Input::Module { shaders, .. } => (format!("embedded compute {i}"), Some(shaders[i].clone())),
            Input::Files(f) => (f[i].display().to_string(), std::fs::read(&f[i]).ok()),
        }
    }
}

pub(super) fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_files(&p, out);
            continue;
        }
        let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        // our own side files in <data>\shaders\ (FSSM dumps, listings)
        if name.ends_with(".txt") || name.contains(".fssm") {
            continue;
        }
        out.push(p);
    }
}

pub(super) fn analyze(input: &Input, recomp_on: bool, keep: usize, iface_on: bool) -> Agg {
    let n = input.len();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(32);
    let parts: Vec<Agg> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut a = Agg { recomp_on, keep, iface_on, ..Default::default() };
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        match input.get(i) {
                            (name, Some(blob)) => a.add(&name, &blob),
                            (_, None) => a.inflate_errors += 1,
                        }
                    }
                    a
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut agg = Agg { recomp_on, keep, iface_on, ..Default::default() };
    for p in parts {
        agg.merge(p);
    }
    agg
}

pub(super) fn fmt_map(m: &BTreeMap<String, usize>) -> String {
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    v.iter().map(|(k, c)| format!("{k} {c}")).collect::<Vec<_>>().join(", ")
}

/// Mnemonics in implementation order: used by the most shaders first (ties: more
/// frequent first) – the order that unlocks whole shaders soonest.
pub(super) fn by_shader_count(agg: &Agg, ranked: &[(String, u64)]) -> Vec<String> {
    let mut v: Vec<(&String, usize, u64)> = ranked.iter().map(|(m, c)| (m, agg.shader_count.get(m).copied().unwrap_or(0), *c)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)).then_with(|| a.0.cmp(b.0)));
    v.into_iter().map(|x| x.0.clone()).collect()
}

/// Shaders whose every mnemonic is among the first `k` of `order`.
pub(super) fn coverage(agg: &Agg, order: &[String], ks: &[usize]) -> Vec<(usize, usize)> {
    let rank: HashMap<&str, usize> = order.iter().enumerate().map(|(i, m)| (m.as_str(), i)).collect();
    let max_rank: Vec<usize> = agg.sets.iter().map(|s| s.iter().map(|m| rank[m.as_str()] + 1).max().unwrap_or(0)).collect();
    ks.iter().map(|&k| (k, max_rank.iter().filter(|&&r| r <= k).count())).collect()
}
