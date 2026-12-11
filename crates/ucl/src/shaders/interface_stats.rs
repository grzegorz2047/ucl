//! What is counted of the interfaces of a corpus: stage inputs and outputs, resources.
use super::*;

/// `--iface`: how console programs connect to their DXBC signatures (hypothesis checks for
/// the VS/PS interface of the recompiler).
#[derive(Default)]
pub(super) struct IfaceAgg {
    pub(super) ps: usize,
    pub(super) ps_in_regs: usize,
    pub(super) ps_eq_regs: usize,
    pub(super) ps_examples: Vec<String>,
    pub(super) vs: usize,
    pub(super) vs_param_in_regs: usize,
    pub(super) vs_param_eq: usize,
    pub(super) vs_param_examples: Vec<String>,
    pub(super) vs_inputs: usize,
    pub(super) vs_in_vec4: usize,
    pub(super) vs_in_packed: usize,
    pub(super) vs_input_examples: Vec<String>,
    /// attr / param index = rank among the non-system elements (register order)
    pub(super) ps_rank: usize,
    pub(super) vs_rank: usize,
    /// (hw stage, smallest base B with inputs ⊆ {B + 4·register + c}) → programs
    pub(super) vs_base: BTreeMap<String, usize>,
    /// PS: SPI_PS_INPUT_ENA at FSSM +0x248 explains the I/J VGPRs of v_interp / the initial VGPRs read
    pub(super) ps_ena_ij: usize,
    pub(super) ps_ena_reads: usize,
    pub(super) ps_ena_examples: Vec<String>,
    /// hardware stage → (programs, VGPR read before written → programs, SGPR → programs, export target → programs)
    pub(super) inputs: BTreeMap<String, StageInputs>,
}

#[derive(Default)]
pub(super) struct StageInputs {
    pub(super) programs: usize,
    pub(super) vgpr: BTreeMap<u64, usize>,
    pub(super) sgpr: BTreeMap<u64, usize>,
    pub(super) exports: BTreeMap<u64, usize>,
    pub(super) sendmsg: BTreeMap<u64, usize>,
    /// PSV0: "kind / max verts / max prims / topology / numthreads / groupshared" → programs
    pub(super) psv: BTreeMap<String, usize>,
    /// first instruction reading an input register (v0–v7, s0–s3) → programs
    pub(super) first_use: BTreeMap<String, usize>,
}

impl IfaceAgg {
    pub(super) fn merge(&mut self, o: IfaceAgg) {
        self.ps += o.ps;
        self.ps_in_regs += o.ps_in_regs;
        self.ps_eq_regs += o.ps_eq_regs;
        self.vs += o.vs;
        self.vs_param_in_regs += o.vs_param_in_regs;
        self.vs_param_eq += o.vs_param_eq;
        self.vs_inputs += o.vs_inputs;
        self.vs_in_vec4 += o.vs_in_vec4;
        self.vs_in_packed += o.vs_in_packed;
        self.ps_rank += o.ps_rank;
        self.ps_ena_ij += o.ps_ena_ij;
        self.ps_ena_reads += o.ps_ena_reads;
        self.ps_ena_examples.extend(o.ps_ena_examples);
        self.ps_ena_examples.truncate(8);
        self.vs_rank += o.vs_rank;
        for (k, v) in o.vs_base {
            *self.vs_base.entry(k).or_default() += v;
        }
        for (a, b) in [(&mut self.ps_examples, o.ps_examples), (&mut self.vs_param_examples, o.vs_param_examples), (&mut self.vs_input_examples, o.vs_input_examples)] {
            a.extend(b);
            a.truncate(8);
        }
        for (k, x) in o.inputs {
            let e = self.inputs.entry(k).or_default();
            e.programs += x.programs;
            for (a, b) in [(&mut e.vgpr, x.vgpr), (&mut e.sgpr, x.sgpr), (&mut e.exports, x.exports), (&mut e.sendmsg, x.sendmsg)] {
                for (r, n) in b {
                    *a.entry(r).or_default() += n;
                }
            }
            for (r, n) in x.psv {
                *e.psv.entry(r).or_default() += n;
            }
            for (r, n) in x.first_use {
                *e.first_use.entry(r).or_default() += n;
            }
        }
    }

    pub(super) fn add(&mut self, name: &str, blob: &[u8], sh: &xbox::XboxShader) {
        let (isg, osg) = dxbc::signatures(blob);
        let user = |s: &[dxbc::SigElement]| -> Vec<(u32, u8, String)> {
            s.iter().filter(|e| e.system_value == 0 && !e.name.starts_with("SV_")).map(|e| (e.register, e.mask, e.semantic())).collect()
        };
        let sig_txt = |s: &[dxbc::SigElement]| s.iter().map(|e| format!("{}@r{}:{:x}", e.semantic(), e.register, e.mask)).collect::<Vec<_>>().join(" ");
        for f in &sh.fssm {
            let Some(p) = f.programs.first() else { continue };
            let code = &f.data[p.offset..p.offset + p.len];
            let mut attrs = std::collections::BTreeSet::new();
            let mut ij = std::collections::BTreeSet::new();
            let mut params = std::collections::BTreeSet::new();
            let (mut read, mut written) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let (mut sread, mut swritten) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let (mut exps, mut msgs) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let mut first: Vec<String> = Vec::new();
            let mut off = 0;
            while off + 4 <= code.len() {
                let Ok(d) = rdna2::decode(&code[off..], off as u64) else { break };
                off += d.len;
                let n = d.inst.name;
                if n.starts_with("V_INTERP") {
                    let a = rdna2::field_value(d.enc, &d.words, "ATTR")
                        .or_else(|| rdna2::field_value(d.enc, &d.words, "SRC0").map(|v| v & 0x3f));
                    if let Some(a) = a {
                        attrs.insert(a as u32);
                    }
                    if n == "V_INTERP_P1_F32" || n == "V_INTERP_P2_F32" {
                        if let Some(v) = rdna2::field_value(d.enc, &d.words, "VSRC") {
                            ij.insert(v);
                        }
                    }
                }
                if n == "EXP" {
                    let t = rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
                    if (32..64).contains(&t) {
                        params.insert((t - 32) as u32);
                    }
                }
                let (r, w) = rdna2::vgpr_uses(&d);
                for v in r {
                    if !written.contains(&v) {
                        if v < 8 && !read.contains(&v) {
                            first.push(format!("v{v}: {}", rdna2::format(&d)));
                        }
                        read.insert(v);
                    }
                }
                written.extend(w);
                let (r, w) = rdna2::sgpr_uses(&d);
                for v in r {
                    if !swritten.contains(&v) {
                        if v < 4 && !sread.contains(&v) {
                            first.push(format!("s{v}: {}", rdna2::format(&d)));
                        }
                        sread.insert(v);
                    }
                }
                swritten.extend(w);
                if n == "EXP" {
                    exps.insert(rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0));
                }
                if n == "S_SENDMSG" || n == "S_SENDMSGHALT" {
                    msgs.insert(rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 0xF);
                }
            }
            {
                let hw0 = f.stages.first().map(|s| s.hw).unwrap_or(99);
                let e = self.inputs.entry(format!("{} {}", sh.stage, xbox::hw_stage_name(hw0))).or_default();
                e.programs += 1;
                for &v in &read {
                    *e.vgpr.entry(v).or_default() += 1;
                }
                for &v in &sread {
                    *e.sgpr.entry(v).or_default() += 1;
                }
                for &t in &exps {
                    *e.exports.entry(t).or_default() += 1;
                }
                for &m in &msgs {
                    *e.sendmsg.entry(m).or_default() += 1;
                }
                let key = match dxbc::psv(blob) {
                    Some(p) if p.kind == Some(13) => format!(
                        "MS v{} p{} topo{} threads{:?} lds{} wave{}-{}",
                        p.ms_max_vertices, p.ms_max_primitives, p.ms_topology, p.numthreads.unwrap_or_default(), p.ms_groupshared, p.min_wave, p.max_wave
                    ),
                    Some(p) => format!("kind {:?} threads{:?} wave{}-{}", p.kind, p.numthreads, p.min_wave, p.max_wave),
                    None => "no PSV0".into(),
                };
                *e.psv.entry(key).or_default() += 1;
                for u in first {
                    *e.first_use.entry(u).or_default() += 1;
                }
            }
            let hw = f.stages.first().map(|s| s.hw).unwrap_or(99);
            if sh.stage == "PS" && hw == 5 && !attrs.is_empty() {
                self.ps += 1;
                let regs: std::collections::BTreeSet<u32> = user(&isg).iter().map(|x| x.0).collect();
                let inside = attrs.is_subset(&regs);
                self.ps_in_regs += inside as usize;
                self.ps_eq_regs += (attrs == regs) as usize;
                let n = user(&isg).len() as u32;
                self.ps_rank += attrs.iter().all(|&a| a < n) as usize;
                // VGPR layout of the enabled PS inputs (hardware order, sizes 2/2/2/3/2/2/2/1…)
                let ena = f.data.get(0x248..0x24C).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
                let sizes = [2u64, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
                let (mut at, mut pairs) = (0u64, std::collections::BTreeSet::new());
                for (bit, sz) in sizes.iter().enumerate() {
                    if ena >> bit & 1 == 1 {
                        if bit <= 6 && bit != 3 {
                            pairs.insert(at);
                            pairs.insert(at + 1);
                        }
                        at += sz;
                    }
                }
                let ij_ok = ij.is_subset(&pairs);
                let rd_ok = read.iter().all(|&v| v < at);
                self.ps_ena_ij += ij_ok as usize;
                self.ps_ena_reads += rd_ok as usize;
                if (!ij_ok || !rd_ok) && self.ps_ena_examples.len() < 8 {
                    self.ps_ena_examples.push(format!("{name}: ena {ena:#x} ({at} VGPR) I/J {ij:?} read before write {:?}", read.iter().take(12).collect::<Vec<_>>()));
                }
                if !inside && self.ps_examples.len() < 8 {
                    self.ps_examples.push(format!("{name}: attr {attrs:?} vs ISG1 {}", sig_txt(&isg)));
                }
            }
            if sh.stage == "VS" && (hw == 4 || hw == 2) {
                self.vs += 1;
                let regs: std::collections::BTreeSet<u32> = user(&osg).iter().map(|x| x.0).collect();
                let inside = params.is_subset(&regs);
                self.vs_param_in_regs += inside as usize;
                self.vs_param_eq += (params == regs) as usize;
                let n = user(&osg).len() as u32;
                let rank_ok = params.iter().all(|&a| a < n);
                self.vs_rank += rank_ok as usize;
                if !rank_ok && self.vs_param_examples.len() < 8 {
                    self.vs_param_examples.push(format!("RANK {name} [{}]: param {params:?} vs OSG1 {}", xbox::hw_stage_name(hw), sig_txt(&osg)));
                }

                // attribute VGPRs the fetch shader fills: read before written, above the 4 system VGPRs
                let ins: std::collections::BTreeSet<u64> = read.iter().copied().filter(|&v| v >= 4).collect();
                let u = user(&isg);
                if !ins.is_empty() && !u.is_empty() {
                    self.vs_inputs += 1;
                    let vec4: std::collections::BTreeSet<u64> =
                        u.iter().flat_map(|(r, m, _)| (0..4).filter(move |c| m >> c & 1 == 1).map(move |c| 4 + 4 * *r as u64 + c)).collect();
                    let mut packed = std::collections::BTreeSet::new();
                    let mut sorted = u.clone();
                    sorted.sort();
                    let mut next = 4u64;
                    for (_, m, _) in &sorted {
                        let n = 8 - m.leading_zeros() as u64; // highest component + 1
                        packed.extend(next..next + n);
                        next += n;
                    }
                    // system values with a register (SV_VertexID / SV_InstanceID) arrive like attributes
                    let sv_regs: Vec<u32> = isg.iter().filter(|e| matches!(e.system_value, 6 | 8)).map(|e| e.register).collect();
                    for b in [4u64, 9] {
                        let all: std::collections::BTreeSet<u64> =
                            u.iter().map(|x| x.0).chain(sv_regs.iter().copied()).flat_map(|r| (0..4).map(move |c| b + 4 * r as u64 + c)).collect();
                        if ins.is_subset(&all) {
                            *self.vs_base.entry(format!("{} matches v{b}+4r+c", xbox::hw_stage_name(hw))).or_default() += 1;
                        } else if b == 4 && hw == 4 && self.vs_input_examples.len() < 8 {
                            let extra: Vec<u64> = ins.difference(&all).copied().collect();
                            self.vs_input_examples.push(format!("v4 NO: {name}: reads {ins:?} outside: {extra:?} | ISG1 {}", sig_txt(&isg)));
                        }
                    }
                    *self.vs_base.entry(format!("{} total", xbox::hw_stage_name(hw))).or_default() += 1;
                    let a = ins.is_subset(&vec4);
                    let b = ins.is_subset(&packed);
                    self.vs_in_vec4 += a as usize;
                    self.vs_in_packed += b as usize;
let _ = b;
                }
            }
        }
    }
}
