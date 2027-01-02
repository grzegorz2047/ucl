//! Whole-shader HLSL assembly (`Em::finish`), entrypoints, split-wave64 wiring, and loop guards.

use super::*;

/// D3D12 `cs_6_6` thread-group shared memory limit in 32-bit dwords (32 KiB).
const HLSL_TGSM_DWORDS: usize = 8192;

/// Check that declared guest LDS plus HLSL groupshared scratch fit within D3D12's 32 KiB
/// (`8192` dwords) TGSM budget without silently clamping guest LDS dwords onto `top`.
fn check_hlsl_tgsm_budget(
    x64: bool,
    uses_lds: bool,
    geometry: bool,
    hw_threads: u32,
    x64_words: usize,
    safe_barrier: bool,
    guest_lds_bytes: Option<u32>,
) -> Result<(), String> {
    let x64_lds = x64 && (uses_lds || geometry);
    let waves = hw_threads.div_ceil(64).max(1) as usize;
    let bar_words = if safe_barrier { 2usize } else { 0usize };
    let (scratch_dwords, has_lds_array) = if x64_lds {
        let slots = waves.saturating_mul(4).saturating_mul(x64_words);
        let counters = waves.saturating_mul(2);
        let scratch = slots
            .saturating_add(counters)
            .saturating_add(1)
            .saturating_add(bar_words);
        (scratch, true)
    } else if x64 {
        let slots = waves.saturating_mul(4).saturating_mul(x64_words);
        let counters = waves.saturating_mul(2);
        let scratch = slots
            .saturating_add(counters)
            .saturating_add(1)
            .saturating_add(bar_words);
        (scratch, false)
    } else if uses_lds && safe_barrier {
        // `UCL_LDS_TOP = 8188u`: words 8189..=8191 hold `UCL_BAR_ALIVE`, `UCL_BAR_STATE`, and
        // optional `UCL_WT`; guest dwords >= 8189 would clamp onto 8188.
        (3usize, true)
    } else if uses_lds {
        (0usize, true)
    } else {
        return Ok(());
    };

    if !has_lds_array {
        if scratch_dwords > HLSL_TGSM_DWORDS {
            return Err(format!(
                "HLSL TGSM overflow: scratch ({scratch_dwords} dwords, slot={x64_words}, waves={waves}, safe_bar={safe_barrier}) exceeds {HLSL_TGSM_DWORDS} dwords (32 KiB)"
            ));
        }
        return Ok(());
    }

    match guest_lds_bytes.filter(|&b| b > 0) {
        Some(bytes) => {
            let guest_dwords = bytes.div_ceil(4) as usize;
            let available = HLSL_TGSM_DWORDS.saturating_sub(scratch_dwords);
            if scratch_dwords >= HLSL_TGSM_DWORDS || guest_dwords > available {
                let top_desc = if available > 0 {
                    format!("top={}", available - 1)
                } else {
                    "top=none".to_string()
                };
                return Err(format!(
                    "HLSL TGSM overflow: guest LDS ({bytes} B = {guest_dwords} dwords) + scratch ({scratch_dwords} dwords, slot={x64_words}, waves={waves}, safe_bar={safe_barrier}, {top_desc}) exceeds {HLSL_TGSM_DWORDS} dwords (32 KiB)"
                ));
            }
        }
        None => {
            if scratch_dwords >= HLSL_TGSM_DWORDS {
                return Err(format!(
                    "HLSL TGSM overflow with unknown guest LDS size: scratch ({scratch_dwords} dwords, slot={x64_words}, waves={waves}, safe_bar={safe_barrier}) >= {HLSL_TGSM_DWORDS} dwords (32 KiB)"
                ));
            }
        }
    }
    Ok(())
}

impl Em {
    // ---------------------------------------------------------------- whole shader

    /// Split wave64: threads of the console's thread group.
    fn x64_threads(&self) -> u32 {
        match &self.opt.mode {
            Mode::Compute(cs) => cs.threads.iter().product(),
            Mode::Mesh(ms) => ms.threads,
            _ => 64,
        }
    }

    /// Split-wave64 compute whose console waves share neither LDS nor a group barrier: groups per
    /// console group, scaled dispatch dimension, and the one-wave hardware group shape.
    pub(crate) fn remap(&self) -> Option<(u32, usize, [u32; 3])> {
        if self.opt.no_remap || !self.x64() || self.uses_lds || self.has_s_barrier {
            return None;
        }
        let Mode::Compute(cs) = &self.opt.mode else { return None };
        let [x, y, z] = cs.threads;
        let threads = x.checked_mul(y)?.checked_mul(z)?;
        if x == 0 || threads <= 64 || threads % 64 != 0 {
            return None;
        }
        if x >= 64 && x % 64 == 0 && y == 1 && z == 1 {
            return Some((x / 64, 0, [64, 1, 1]));
        }
        if x <= 64 && 64 % x == 0 {
            let rows = 64 / x;
            if rows <= y && y % rows == 0 && z == 1 {
                return Some((y / rows, 1, [x, rows, 1]));
            }
        }
        None
    }

    fn x64_hw_threads(&self) -> u32 {
        self.remap().map_or(self.x64_threads(), |_| 64)
    }

    /// Split wave64: how the halves meet (`UCL_X_SPIN`, `x64_spin_for`).
    pub(super) fn x64_spin(&self) -> bool {
        x64_spin_for(self.x64_hw_threads(), std::env::var("UCL_WAVE64_SPIN").ok().as_deref())
    }

    /// Stop a counter-paired console wave after its partner failed to arrive. Multi-wave
    /// compute/mesh groups must first leave the emulated safe barrier's live-wave count.
    pub(super) fn x64_fail_closed_since(&mut self, from: usize) {
        let emitted = &self.out[from..];
        let exchanged = ["ucl_x_meet(", "ucl_x_ballot(", "ucl_x_rla_uniform(", "ucl_x_rla_any("].iter().any(|s| emitted.contains(s));
        if self.x64() && exchanged && self.x64_spin() {
            self.line(if self.safe_barrier { "if (ucl_x_dead) { ucl_s_barrier_exit(); return; }" } else { "if (ucl_x_dead) return;" });
        }
    }

    /// The console LDS block (`ucl_lds`) is declared before the split-wave64 prelude, which
    /// keeps its exchange in the top of it.
    fn x64_lds(&self) -> bool {
        // geometry mode always has the LDS (the ES ring and the GS output)
        self.x64() && (self.uses_lds || matches!(self.opt.mode, Mode::Geometry(_)))
    }

    /// Storage and functions of the split wave64 form (`PRELUDE_X64`).
    fn x64_prelude(&self, h: &mut String) {
        let threads = self.x64_hw_threads();
        let waves = threads.div_ceil(64).max(1) as usize;
        let slot = self.x64_words;
        // slots (console wave, half, parity), the arrival counters (console wave, half), the
        // wave counter of `ucl_x_thread`
        let (slots, counters) = (waves * 4 * slot, waves * 2);
        let _ = writeln!(h, "#define UCL_X_THREADS {threads}u\n#define UCL_X_WAVES {waves}u\n#define UCL_X_SLOT {slot}u\n#define UCL_X_SPIN {}", self.x64_spin() as u32);
        if self.x64_lds() {
            // the D3D12 limit (32 KB) is the whole block already: the exchange (and optional
            // safe-barrier words at 8189..8190) takes its top, the program's LDS accesses stop
            // below it (`UCL_X_LDS_TOP`)
            let bar_words = if self.safe_barrier { 2 } else { 0 };
            let base = 8192 - slots - counters - 1 - bar_words;
            h.push_str("groupshared uint ucl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB); the top holds the wave64 exchange\n");
            let _ = writeln!(h, "#define UCL_X_LDS_TOP {}u", base - 1);
            let _ = writeln!(h, "#define UCL_XS(i) ucl_lds[{base}u + (i)]\n#define UCL_XC(i) ucl_lds[{}u + (i)]\n#define UCL_XW ucl_lds[8191u]", base + slots);
        } else {
            let _ = writeln!(h, "groupshared uint ucl_xs[{slots}];\ngroupshared uint ucl_xc[{counters}];\ngroupshared uint ucl_xw;");
            h.push_str("#define UCL_XS(i) ucl_xs[(i)]\n#define UCL_XC(i) ucl_xc[(i)]\n#define UCL_XW ucl_xw\n");
        }
        h.push_str(PRELUDE_X64);
    }

    /// Storage and functions for early-exit-safe, bounded `s_barrier` (`PRELUDE_SAFE_BARRIER`).
    fn safe_barrier_prelude(&self, h: &mut String) {
        if !self.safe_barrier {
            return;
        }
        if self.x64_lds() {
            h.push_str("#define UCL_BAR_ALIVE ucl_lds[8189u]\n#define UCL_BAR_STATE ucl_lds[8190u]\n");
        } else if !self.x64() && self.uses_lds {
            h.push_str("#define UCL_LDS_TOP 8188u\n#define UCL_BAR_ALIVE ucl_lds[8189u]\n#define UCL_BAR_STATE ucl_lds[8190u]\n");
        } else {
            h.push_str("groupshared uint ucl_bar_alive_g;\ngroupshared uint ucl_bar_state_g;\n#define UCL_BAR_ALIVE ucl_bar_alive_g\n#define UCL_BAR_STATE ucl_bar_state_g\n");
        }
        h.push_str(PRELUDE_SAFE_BARRIER);
    }

    /// Split wave64, at the start of `main`: the console thread this thread stands for
    /// (`ucl_tid`, `ucl_x_thread`), its lane, half and wave, and the size of the other half.
    fn x64_entry(&self, h: &mut String) {
        h.push_str("    uint ucl_tid = ucl_x_thread(gi);\n    lane_id = ucl_tid & 63u;\n    ucl_half = (ucl_tid >> 5) & 1u;\n    ucl_cw = ucl_tid >> 6;\n");
        h.push_str("    ucl_xn = UCL_X_THREADS > ((ucl_tid & ~31u) ^ 32u) ? min(32u, UCL_X_THREADS - ((ucl_tid & ~31u) ^ 32u)) : 0u;\n");
    }

    /// What goes before a loop and at its top (`LOOP_GUARD`). In a compute program every entry
    /// of a loop also has its own count of passes, `ucl_cap`: 65 536, or the share of
    /// `DISPATCH_LOOP_PASSES` the dispatch gives a lane (`IO_LOOP_BUDGET`). A loop that runs
    /// away alone ends there; loops inside one another keep the lane's whole budget.
    pub fn loop_guard(&mut self) -> (String, String) {
        if !matches!(self.opt.mode, Mode::Compute(_)) {
            return (String::new(), super::super::LOOP_GUARD.to_string());
        }
        self.loop_ids += 1;
        let n = format!("ucl_n{}", self.loop_ids);
        (format!("uint {n}{LOOP_CAP_INIT}"), format!("if ({n} == 0u) break; {n}--; {}", super::super::LOOP_GUARD))
    }

    /// Reject unsafe HLSL `ucl_lds[8192]` layouts before emitting or caching HLSL when declared
    /// guest LDS dwords would exceed the available guest space below scratch (`top + 1`).
    fn check_tgsm_budget(&self) -> Result<(), String> {
        let guest_lds_bytes = match &self.opt.mode {
            Mode::Compute(cs) => cs.lds_bytes,
            _ => None,
        };
        check_hlsl_tgsm_budget(
            self.x64(),
            self.uses_lds,
            matches!(self.opt.mode, Mode::Geometry(_)),
            self.x64_hw_threads(),
            self.x64_words,
            self.safe_barrier,
            guest_lds_bytes,
        )
    }

    pub fn finish(&mut self, body: &str) -> String {
        if let Err(msg) = self.check_tgsm_budget() {
            *self.unsupported.entry("HLSL TGSM overflow".into()).or_default() += 1;
            *self.unsupported_why.entry(msg.clone()).or_default() += 1;
            return format!("// {msg}\n");
        }
        let mut h = String::new();
        h.push_str("// generated by UCL (RDNA2 -> HLSL), do not edit\n");
        if matches!(self.opt.mode, Mode::Pixel(_)) {
            // lane reads within a quad see helper lanes (`rla`)
            h.push_str("#define UCL_PIXEL 1\n");
            if !crate::gpu::dxil::kernel::ps_absent_lane_own_enabled() {
                h.push_str("#define UCL_PS_ABSENT_LANE_ZERO 1\n");
            }
        }
        h.push_str("RWByteAddressBuffer io : register(u0);\nRWByteAddressBuffer res : register(u1);\n");
        // compute work across workgroups (bottom-up BVH builds: atomics, then reading what
        // other groups wrote) relies on GLC / cache invalidation on the console: keep the flat
        // memory coherent across the GPU only when the program actually uses those; otherwise
        // keep the cached (faster) view
        let coherent = if self.coherent_mem && !self.per_access_coherent { "globallycoherent " } else { "" };
        let max_win = if self.opt.heap_windows { crate::gpu::uma::MAX_HEAP_WINDOWS as u32 } else { crate::gpu::uma::MAX_WINDOWS as u32 };
        let windows = self.opt.mem_windows.clamp(1, max_win);
        let _ = writeln!(h, "{coherent}RWByteAddressBuffer mem : register(u2);");
        if windows > 1 {
            for k in 1..windows.min(crate::gpu::uma::MAX_WINDOWS as u32) {
                let _ = writeln!(h, "{coherent}RWByteAddressBuffer mem{k} : register(u{});", 2 + k);
            }
            h.push_str("static uint ucl_w = 0u;\nstatic uint ucl_uma_base = 0u;\n");
            h.push_str(MEM_ACCESSORS_HERE);
        } else {
            h.push_str(LOADX4_ONE_WINDOW);
        }
        h.push_str(&rodata_loader(&self.opt.rodata, windows > 1, self.per_access_coherent));
        for (i, (_, cmp)) in self.static_used.iter().enumerate() {
            let k = self.opt.static_sampler_base as usize + i;
            let ty = if *cmp { "SamplerComparisonState" } else { "SamplerState" };
            let _ = writeln!(h, "{ty} ucl_ss{k} : register(s{k}, space1);");
        }
        h.push_str(PRELUDE);
        if body.contains(LOOP_CAP_INIT) {
            h.push_str("// loop passes one entry of a loop may run (`Em::loop_guard`)
static uint ucl_cap = 1u << 16;
");
        }
        if matches!(self.opt.mode, Mode::Pixel(_)) {
            h.push_str(PRELUDE_PIXEL);
        }
        if !self.reductions.reads.is_empty() {
            h.push_str(PRELUDE_REDUCE);
        }
        if self.x64() {
            self.x64_prelude(&mut h);
        }
        if let Some(u) = &self.upper {
            // VS / PS missing-lane values and spill shadows (`upper_lanes`)
            if self.upper_const() {
                h.push_str("static bool ucl_hw32 = false;\n");
            }
            if self.upper_presence() {
                h.push_str("static uint2 ucl_present = uint2(0u, 0u); // physical lanes (PS: whole live quads)\n");
            }
            for (v, l) in &u.shadows {
                let _ = writeln!(h, "static uint ucl_sh{v}_{l} = 0u; // v_writelane slot: v{v} lane {l}");
            }
        }
        let infos: Vec<String> = (0..BUF_FORMATS.len()).map(|i| format!("0x{:08X}u", buf_format_info(i))).collect();
        let _ = writeln!(h, "static const uint FMT_INFO[78] = {{ {} }};", infos.join(", "));
        h.push_str(PRELUDE_MEM);
        if self.uses_scratch {
            h.push_str(PRELUDE_SCRATCH);
        }
        if self.dynamic_f16_rm {
            h.push_str("static uint ucl_fp16_rm = 0u;\n");
        }
        if self.track_frexp_denorm {
            h.push_str("static uint ucl_frexp_f32_denorm = 0u;\n");
        }
        for s in &self.img_writes {
            let _ = writeln!(h, "static uint ucl_iw{s} = 0u; // tw0 + 1 of the last image store / atomic through s{s}");
        }
        let mut sg: BTreeSet<u64> = self.sgprs.clone();
        sg.extend([106, 107, 124, 126, 127]);
        let load_sgprs = |h: &mut String| {
            if windows > 1 {
                let _ = writeln!(h, "    ucl_w = 0u;\n    ucl_uma_base = io.Load({}u);", super::super::IO_UMA_BASE_HI * 4);
            }
            for &c in &sg {
                let _ = writeln!(h, "    uint {} = io.Load({}u);", sname(c).unwrap(), c * 4);
            }
        };
        match &self.opt.mode {
            Mode::Kernel => {
                // hw_wave 64 with a wave32 program: the wave-size independent form (two halves)
                let split = self.opt.hw_wave == 64 && !self.opt.wave64;
                let lanes = if self.opt.wave64 || split { 64 } else { 32 };
                if self.uses_lds && !self.x64_lds() {
                    h.push_str("groupshared uint ucl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                }
                // split wave64: 64 threads (the console wave) in two hardware wave32s
                let hw_lanes = if self.x64() { 32 } else { lanes };
                let _ = writeln!(h, "[WaveSize({hw_lanes})]\n[numthreads({lanes}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex)\n{{");
                if split {
                    h.push_str("    uint ucl_hw_lane = WaveGetLaneIndex();\n    ucl_w32 = WaveGetLaneCount() > 32u;\n    ucl_half = ucl_w32 ? ucl_hw_lane >> 5 : 0u;\n    lane_id = ucl_hw_lane & 31u;\n");
                } else if self.x64() {
                    self.x64_entry(&mut h);
                    // the console lane: its registers in io / res
                    h.push_str("    uint ucl_hw_lane = ucl_tid;\n");
                } else {
                    h.push_str("    uint ucl_hw_lane = WaveGetLaneIndex();\n    lane_id = ucl_hw_lane;\n");
                }
                load_sgprs(&mut h);
                let _ = writeln!(h, "    uint scc = io.Load({}u);", KERNEL_SCC_SLOT * 4);
                for &v in &self.vgprs {
                    let _ = writeln!(h, "    uint v{v} = io.Load(({}u + ucl_hw_lane * {}u + {v}u) * 4u);", KERNEL_SGPRS, KERNEL_VGPRS);
                }
                h.push_str(body);
                h.push_str("    if (ucl_hw_lane == 0u) {\n");
                for &c in &sg {
                    let _ = writeln!(h, "        res.Store({}u, {});", c * 4, sname(c).unwrap());
                }
                let _ = writeln!(h, "        res.Store({}u, scc);", KERNEL_SCC_SLOT * 4);
                h.push_str("    }\n");
                if self.x64() {
                    // the upper half's scalar state too: the runner checks both halves agree
                    h.push_str("    if (ucl_tid == 32u) {\n");
                    for &c in &sg {
                        let _ = writeln!(h, "        res.Store({}u, {});", (KERNEL_SPLIT_SGPRS + c as usize) * 4, sname(c).unwrap());
                    }
                    let _ = writeln!(h, "        res.Store({}u, scc);", (KERNEL_SPLIT_SGPRS + KERNEL_SCC_SLOT) * 4);
                    let _ = writeln!(h, "        res.Store({}u, {KERNEL_SPLIT_MAGIC}u);", (KERNEL_SPLIT_SGPRS + KERNEL_SGPRS) * 4);
                    h.push_str("    }\n");
                }
                for &v in &self.vgprs {
                    let _ = writeln!(h, "    res.Store(({}u + ucl_hw_lane * {}u + {v}u) * 4u, v{v});", KERNEL_SGPRS, KERNEL_VGPRS);
                }
                h.push_str("}\n");
            }
            Mode::Vertex(vs) => {
                h.push_str("struct UclIn {\n");
                let inputs: Vec<&SigElement> = vs.inputs.iter().filter(|e| e.system_value == 0 && !e.name.starts_with("SV_")).collect();
                for e in &inputs {
                    let _ = writeln!(h, "    {}4 a{} : {};", hlsl_type(e), e.register, e.semantic());
                }
                h.push_str("    uint ucl_vid : SV_VertexID;\n    uint ucl_iid : SV_InstanceID;\n};\n");
                out_struct(&mut h, "UclOut", &vs.outputs);
                h.push_str("UclOut main(UclIn xi)\n{\n    UclOut xo = (UclOut)0;\n");
                h.push_str(if self.opt.wave64 { "    lane_id = WaveGetLaneIndex();\n" } else { "    uint ucl_hw_lane = WaveGetLaneIndex();\n    ucl_w32 = WaveGetLaneCount() > 32u;\n    ucl_half = ucl_w32 ? ucl_hw_lane >> 5 : 0u;\n    lane_id = ucl_hw_lane & 31u;\n" });
                if self.upper_const() {
                    h.push_str("    ucl_hw32 = WaveGetLaneCount() < 64u;\n");
                }
                if self.upper_presence() {
                    h.push_str("    ucl_present = ballot(true);\n");
                }
                load_sgprs(&mut h);
                h.push_str("    uint scc = 0u;\n    { uint2 e0 = ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                for &v in &self.vgprs {
                    // SV_VertexID / SV_InstanceID listed in ISG1 come through the fetch shader like an
                    // attribute (retail VInstanced* read the instance id in v8 = r1)
                    let sv_at = vs.inputs.iter().find(|e| matches!(e.system_value, 6 | 8) && vs.input_vgpr(e.register) == Some(v));
                    let init = if v == 0 {
                        "xi.ucl_vid".to_string()
                    } else if v == 3 {
                        "xi.ucl_iid".to_string()
                    } else if let Some(e) = sv_at {
                        if e.system_value == 6 { "xi.ucl_vid" } else { "xi.ucl_iid" }.to_string()
                    } else {
                        // the fetch shader's VGPRs: four per register the program reads (`fetched_registers`)
                        inputs
                            .iter()
                            .find_map(|e| vs.input_vgpr(e.register).filter(|&b| v >= b && v < b + 4).map(|b| format!("asuint(xi.a{}[{}])", e.register, v - b)))
                            .unwrap_or_else(|| "0u".into())
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                h.push_str("    return xo;\n}\n");
            }
            Mode::Compute(cs) => {
                let lanes = if self.opt.wave64 { 64 } else { 32 };
                if self.uses_lds && !self.x64_lds() {
                    h.push_str("groupshared uint ucl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                }
                let [x, y, z] = cs.threads;
                let remap = self.remap();
                let [nx, ny, nz] = remap.map_or([x, y, z], |(_, _, hw)| hw);
                // split wave64: the same group in hardware wave32s (a console wave = two of them)
                let hw_lanes = if self.x64() { 32 } else { lanes };
                // 2-D / 3-D groups: the PC driver need not form its waves from consecutive
                // thread indices (AMD RDNA4 lays them out in 2 x 2 quads: lanes 0, 1, 4, 5, 8 …
                // of an 8 x 8 group; NVIDIA differs too), the console does – a hardware wave
                // takes the next `lanes` console threads as it arrives, lane l the l-th of them
                let reorder = !self.x64() && y * z > 1;
                if reorder {
                    // console threads handed to waves so far: the program's top LDS word while
                    // the waves take their threads (the console's LDS starts undefined; D3D12's
                    // 32 KB has no room for another word next to a full `ucl_lds`)
                    if self.uses_lds && !self.x64_lds() {
                        h.push_str("#define UCL_WT ucl_lds[8191u]\n");
                    } else {
                        h.push_str("groupshared uint ucl_wt;\n#define UCL_WT ucl_wt\n");
                    }
                }
                self.safe_barrier_prelude(&mut h);
                let _ = writeln!(
                    h,
                    "[WaveSize({hw_lanes})]\n[numthreads({nx}, {ny}, {nz})]\nvoid main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)\n{{"
                );
                if self.safe_barrier {
                    h.push_str("    ucl_s_barrier_init(gi);\n");
                }
                if let Some((ratio, dim, _)) = remap {
                    let d = ["x", "y", "z"][dim];
                    h.push_str("    uint ucl_local = ucl_x_thread(gi);\n    lane_id = ucl_local & 63u;\n    ucl_half = (ucl_local >> 5) & 1u;\n    ucl_cw = 0u;\n    ucl_xn = UCL_X_THREADS > ((ucl_local & ~31u) ^ 32u) ? min(32u, UCL_X_THREADS - ((ucl_local & ~31u) ^ 32u)) : 0u;\n");
                    let _ = writeln!(h, "    uint ucl_tid = (gid.{d} % {ratio}u) * 64u + ucl_local;\n    gtid = uint3(ucl_tid % {x}u, (ucl_tid / {x}u) % {y}u, ucl_tid / {}u);\n    gi = ucl_tid;", x * y);
                } else if self.x64() {
                    // the console thread's ids (`ucl_x_thread`), not this hardware thread's
                    self.x64_entry(&mut h);
                    let _ = writeln!(h, "    gtid = uint3(ucl_tid % {x}u, (ucl_tid / {x}u) % {y}u, ucl_tid / {}u);\n    gi = ucl_tid;", x * y);
                } else if reorder {
                    let t = x * y * z;
                    let _ = writeln!(
                        h,
                        "    if (gi == 0u) UCL_WT = 0u;\n    GroupMemoryBarrierWithGroupSync();\n    lane_id = WaveGetLaneIndex();\n    {{\n        bool full = WaveActiveCountBits(true) == {lanes}u;\n        uint base = {}u;\n        if (WaveIsFirstLane() && full) InterlockedAdd(UCL_WT, {lanes}u, base);\n        uint ucl_tid = WaveReadLaneFirst(base) + lane_id;\n        gtid = uint3(ucl_tid % {x}u, (ucl_tid / {x}u) % {y}u, ucl_tid / {}u);\n        gi = ucl_tid;\n    }}\n    GroupMemoryBarrierWithGroupSync(); // all waves have their threads before the program writes LDS",
                        t & !(lanes - 1),
                        x * y
                    );
                } else {
                    h.push_str("    lane_id = WaveGetLaneIndex();\n");
                }
                load_sgprs(&mut h);
                // a folded dispatch (`IO_GROUP_LIMIT`): the console's group in X, the groups
                // past its count left out (the whole group returns)
                let _ = writeln!(
                    h,
                    "    uint3 ucl_gid = gid;\n    {{\n        uint ucl_gl = io.Load({}u);\n        if (ucl_gl != 0u) {{\n            uint ucl_f = gid.x + gid.y * {}u;\n            if (ucl_f >= ucl_gl) return;\n            ucl_gid = uint3(ucl_f, 0u, gid.z);\n        }}\n    }}",
                    super::super::IO_GROUP_LIMIT * 4,
                    super::super::FOLD_X
                );
                // a program with a loop: the dispatch's share of loop passes for a group
                // (`IO_LOOP_BUDGET`, 0 = not known) among its threads
                if body.contains(LOOP_CAP_INIT) {
                    let _ = writeln!(
                        h,
                        "    {{ uint ucl_gb = io.Load({}u); if (ucl_gb != 0u) ucl_cap = clamp(ucl_gb / {}u, {}u, 1u << 16); }}",
                        super::super::IO_LOOP_BUDGET * 4,
                        x * y * z,
                        super::super::DISPATCH_LOOP_PASSES_MIN
                    );
                }
                // system SGPRs after the user data: enabled group ids, then TG_SIZE
                let mut next = cs.user_sgprs as u64;
                for (k, c) in ["x", "y", "z"].iter().enumerate() {
                    if cs.tgid[k] {
                        if sg.contains(&next) {
                            // the console's group: unfolded (`ucl_gid`), and of a wave-local
                            // remap's hardware groups the one they share
                            let div = match remap {
                                Some((ratio, dim, _)) if ["x", "y", "z"][dim] == *c => format!(" / {ratio}u"),
                                _ => String::new(),
                            };
                            let _ = writeln!(h, "    {} = ucl_gid.{c}{div};", sname(next).unwrap());
                        }
                        next += 1;
                    }
                }
                if cs.tg_size && sg.contains(&next) {
                    // waves in the group: a last, partial wave counts (96 threads: 2 of 64)
                    let _ = writeln!(h, "    {} = {}u | ((gi / {lanes}u) << 6);", sname(next).unwrap(), (x * y * z).div_ceil(lanes));
                }
                // a dispatch with thread dimensions (`IO_THREAD_LIMIT`): a lane whose thread
                // (the console's group, unfolded, times the group size plus its thread in the
                // group) is at or past an axis's count is not in EXEC, as the console never
                // starts it. A count of 0 (no limit) less 1 passes every thread: one load and a
                // compare an axis, no branch (so no split-wave exchange inside lane-divergent
                // control flow), the same EXEC as before for every other dispatch. A wave-local
                // remap's hardware groups share their console group (`gid / ratio` on its axis;
                // `gtid` is already the console thread)
                let (cg, group) = match remap {
                    Some((ratio, dim, _)) => {
                        let d = ["x", "y", "z"][dim];
                        (format!("\n        uint3 ucl_cg = ucl_gid; ucl_cg.{d} = ucl_gid.{d} / {ratio}u;"), "ucl_cg")
                    }
                    None => (String::new(), "ucl_gid"),
                };
                let _ = writeln!(
                    h,
                    "    uint scc = 0u;\n    {{\n        uint3 ucl_tl = io.Load3({}u) - 1u;{cg}\n        uint2 e0 = {}(all({group} * uint3({x}u, {y}u, {z}u) + gtid <= ucl_tl));\n        exec_lo = e0.x; exec_hi = e0.y;\n    }}",
                    super::super::IO_THREAD_LIMIT[0] * 4,
                    self.ballot_fn()
                );
                // the entry ballot is an exchange of the split form: a pair whose partner did not
                // arrive stops there (`x64_fail_closed_since`)
                if self.x64() && self.x64_spin() {
                    h.push_str(if self.safe_barrier { "    if (ucl_x_dead) { ucl_s_barrier_exit(); return; }\n" } else { "    if (ucl_x_dead) return;\n" });
                }
                // a wave with no thread left (past the count in a group of several waves) is one
                // the console does not start: it leaves (from the early-exit-safe barrier too),
                // but not where a plain group barrier would wait for it
                if !body.contains("GroupMemoryBarrierWithGroupSync") {
                    let leave = if self.safe_barrier { "ucl_s_barrier_exit(); " } else { "" };
                    let _ = writeln!(h, "    if ((exec_lo | exec_hi) == 0u) {{ {leave}return; }}");
                }
                for &v in &self.vgprs {
                    let init = match v {
                        0 => "gtid.x",
                        1 if cs.tid_components >= 2 => "gtid.y",
                        2 if cs.tid_components >= 3 => "gtid.z",
                        _ => "0u",
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                if self.safe_barrier {
                    h.push_str("    ucl_s_barrier_exit();\n");
                }
                h.push_str("}\n");
            }
            Mode::Mesh(ms) => {
                // split wave64: each console wave in two hardware wave32s (`PRELUDE_X64`)
                let native_lanes = if !self.opt.wave64 || self.x64() { 32 } else { 64 };
                let lanes = if self.opt.wave64 { 64 } else { 32 };
                if self.uses_lds && !self.x64_lds() {
                    h.push_str("groupshared uint ucl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                }
                self.safe_barrier_prelude(&mut h);
                let t = ms.threads;
                let tri_base = MESH_HEADER + ms.max_vertices as usize * ms.vert_dwords();
                let _ = writeln!(h, "[WaveSize({native_lanes})]\n[numthreads({t}, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{{");
                let _ = writeln!(h, "    uint ucl_rec = gid.x * {}u;", ms.record_dwords());
                // Pre-clear recycled `FREE_RES` header `(nv, np)` and primitive slots (`null_prim`)
                // before any wave can exit early or run `s_sendmsg`/`exp prim`.
                h.push_str("    if (gi == 0u) { res.Store2(ucl_rec * 4u, uint2(0u, 0u)); }\n");
                if ms.max_primitives > 0 {
                    if ms.max_primitives <= t {
                        let _ = writeln!(h, "    if (gi < {}u) {{ res.Store((ucl_rec + {tri_base}u + gi) * 4u, 0x80000000u); }}", ms.max_primitives);
                    } else {
                        let _ = writeln!(h, "    for (uint ucl_pj = gi; ucl_pj < {}u; ucl_pj += {t}u) {{ res.Store((ucl_rec + {tri_base}u + ucl_pj) * 4u, 0x80000000u); }}", ms.max_primitives);
                    }
                }
                // Single-wave groups (`t <= native_lanes`) rely on same-lane program order between
                // `gi == 0` header zero -> lane 0 `GS_ALLOC_REQ` and lane `j` null -> slot `j` export.
                if t > native_lanes {
                    h.push_str("    AllMemoryBarrierWithGroupSync();\n");
                }
                if self.safe_barrier {
                    h.push_str("    ucl_s_barrier_init(gi);\n");
                }
                if self.x64() {
                    // the console thread's index (`ucl_x_thread`), not this hardware thread's
                    self.x64_entry(&mut h);
                    h.push_str("    gi = ucl_tid;\n");
                } else {
                    h.push_str("    lane_id = WaveGetLaneIndex();\n");
                }
                // thread index in the group as the console numbers it: wave · lanes + lane
                let _ = writeln!(h, "    uint ucl_wave = gi / {lanes}u;\n    uint ucl_slot = ucl_wave * {lanes}u + lane_id;");
                let _ = writeln!(h, "    uint ucl_vtx = ucl_rec + {MESH_HEADER}u + ucl_slot * {}u;", ms.vert_dwords());
                let _ = writeln!(h, "    uint ucl_prm = ucl_rec + {tri_base}u + ucl_slot;");
                // A record has room for `max_vertices` vertices and `max_primitives` primitives; a
                // thread past either exports nothing (the console's hardware drops an export past
                // what the program asked room for). `res` is a root UAV: nothing bounds a store
                // there, and one past the last record of the buffer is a store to an unmapped
                // address (a retail title's first frames with mesh programs lost the device to a
                // shader's access to unmapped memory on five shader units at once).
                let _ = writeln!(h, "    bool ucl_vok = ucl_slot < {}u;", ms.max_vertices);
                let _ = writeln!(h, "    bool ucl_pok = ucl_slot < {}u;", ms.max_primitives);
                load_sgprs(&mut h);
                if sg.contains(&3) {
                    h.push_str("    s3 = (s3 & 0xF0FFFFFFu) | (ucl_wave << 24);\n");
                }
                let _ = writeln!(h, "    uint scc = 0u;\n    {{ uint2 e0 = {}(true); exec_lo = e0.x; exec_hi = e0.y; }}", self.ballot_fn());
                if self.x64() && self.x64_spin() {
                    h.push_str(if self.safe_barrier { "    if (ucl_x_dead) { ucl_s_barrier_exit(); return; }\n" } else { "    if (ucl_x_dead) return;\n" });
                }
                for &v in &self.vgprs {
                    let init = if v == 5 {
                        format!("(gid.x + io.Load({}u)) * {t}u + ucl_slot", super::super::IO_MESH_GROUP_BASE * 4)
                    } else {
                        "0u".into()
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                if self.safe_barrier {
                    h.push_str("    ucl_s_barrier_exit();\n");
                }
                h.push_str("}\n");
            }
            Mode::Geometry(g) => {
                if !self.x64() {
                    let pg = super::super::GS_PRIMS_PER_GROUP;
                    let rec = g.record();
                    let (vd, vb) = (rec.vert_dwords(), g.vertex_bytes());
                    let (maxv, maxp) = (rec.max_vertices, rec.max_primitives);
                    let maxt = g.max_vertex_count.saturating_sub(2).max(1);
                    let nreg = g.input_registers();
                    let fetched = super::super::fetched_registers(&g.es_inputs);
                    h.push_str("groupshared uint ucl_lds[8192]; // D3D12 limit: 32 KB (the console allows 64 KB)\n");
                    h.push_str("[WaveSize(64)]\n[numthreads(64, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{\n");
                    h.push_str("    lane_id = WaveGetLaneIndex();\n");
                    let _ = writeln!(h, "    uint ucl_total = io.Load({}u);\n    uint ucl_vin = io.Load({}u);", super::super::IO_GS_PRIMS * 4, super::super::IO_GS_VERTICES * 4);
                    let _ = writeln!(h, "    uint ucl_p0 = gid.x * {pg}u;\n    uint ucl_np = ucl_total > ucl_p0 ? min({pg}u, ucl_total - ucl_p0) : 0u;\n    uint ucl_nv = 3u * ucl_np;");
                    let _ = writeln!(h, "    uint ucl_rec = gid.x * {}u;", rec.record_dwords());
                    let _ = writeln!(h, "    uint ucl_emitted = 0u, ucl_strip = 0u, ucl_ntri = 0u, ucl_gs_base = 0xFFFFFFFFu;\n    uint ucl_tri[{maxt}];");
                    load_sgprs(&mut h);
                    if sg.contains(&2) {
                        let _ = writeln!(h, "    s2 = {}u; // GS output area in LDS (after the ES items)", g.es_ring_bytes());
                    }
                    let item = g.es_item_bytes() / 4;
                    if sg.contains(&3) {
                        h.push_str("    s3 = ucl_nv | (ucl_np << 8); // merged wave info: ES vertices, GS primitives, wave 0\n");
                    }
                    h.push_str("    uint scc = 0u;\n    { uint2 e0 = ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                    for &v in &self.vgprs {
                        let init = match v {
                            0 => format!("(lane_id < ucl_np) ? ((lane_id * 3u * {item}u) | ((lane_id * 3u + 1u) * {item}u << 16)) : 0u"),
                            1 => format!("(lane_id < ucl_np) ? ((lane_id * 3u + 2u) * {item}u) : 0u"),
                            2 => "ucl_p0 + lane_id".to_string(),
                            5 => "ucl_p0 * 3u + lane_id".to_string(),
                            // the fetch shader's VGPRs: four per register the ES reads (`fetched_registers`);
                            // the pre-fetched vertices hold one float4 per register
                            v if v >= 9 && ((v - 9) / 4) < fetched.len() as u64 && fetched[((v - 9) / 4) as usize] < nreg => {
                                let (r, c) = (fetched[((v - 9) / 4) as usize], (v - 9) % 4);
                                format!("(lane_id < ucl_nv) ? mem.Load(ucl_vin + ((ucl_p0 * 3u + lane_id) * {nreg}u + {r}u) * 16u + {}u) : 0u", c * 4)
                            }
                            _ => "0u".to_string(),
                        };
                        let _ = writeln!(h, "    uint v{v} = {init};");
                    }
                    h.push_str(body);
                    let pos_reg = g.outputs.iter().find(|e| e.system_value == 1).map(|e| e.register).unwrap_or(0);
                    let regs: Vec<u32> = std::iter::once(pos_reg).chain(ranked(&g.outputs, true).iter().map(|e| e.register)).collect();
                    h.push_str("    uint ucl_vb = WavePrefixSum(ucl_emitted);\n    uint ucl_tb = WavePrefixSum(ucl_ntri);\n");
                    h.push_str("    uint ucl_tv = WaveActiveSum(ucl_emitted);\n    uint ucl_tt = WaveActiveSum(ucl_ntri);\n");
                    let _ = writeln!(h, "    if (lane_id == 0u) {{ res.Store(ucl_rec * 4u, min(ucl_tv, {maxv}u)); res.Store(ucl_rec * 4u + 4u, min(ucl_tt, {maxp}u)); }}");
                    let _ = writeln!(h, "    for (uint k = 0u; k < ucl_emitted && ucl_gs_base != 0xFFFFFFFFu; k++) {{\n        uint vi = ucl_vb + k;\n        if (vi >= {maxv}u) break;");
                    let _ = writeln!(h, "        uint src = ucl_gs_base + k * {vb}u;\n        uint dst = ucl_rec + {MESH_HEADER}u + vi * {vd}u;");
                    for (slot, r) in regs.iter().enumerate() {
                        for c in 0..4 {
                            let _ = writeln!(h, "        res.Store((dst + {}u) * 4u, ucl_lds[((src + {}u) >> 2) & 8191u]);", 4 * slot + c, 16 * r + 4 * c as u32);
                        }
                    }
                    h.push_str("    }\n");
                    let _ = writeln!(h, "    for (uint j = 0u; j < ucl_ntri; j++) {{\n        uint t = ucl_tri[j];\n        if (ucl_tb + j >= {maxp}u) break;");
                    let _ = writeln!(
                        h,
                        "        res.Store((ucl_rec + {}u + ucl_tb + j) * 4u, ((t & 0x3FFu) + ucl_vb) | ((((t >> 10) & 0x3FFu) + ucl_vb) << 10) | ((((t >> 20) & 0x3FFu) + ucl_vb) << 20));\n    }}",
                        MESH_HEADER + maxv as usize * vd
                    );
                    h.push_str("}\n");
                } else {
                let pg = super::super::GS_PRIMS_PER_GROUP;
                let rec = g.record();
                let (vd, vb) = (rec.vert_dwords(), g.vertex_bytes());
                let (maxv, maxp) = (rec.max_vertices, rec.max_primitives);
                let maxt = g.max_vertex_count.saturating_sub(2).max(1);
                let nreg = g.input_registers();
                let fetched = super::super::fetched_registers(&g.es_inputs);
                // split wave64 (the native form is above): the ES in both hardware wave32s, the GS
                // (at most 21 primitives) in the lower one alone; `ucl_lds` comes with `PRELUDE_X64`
                h.push_str("[WaveSize(32)]\n[numthreads(64, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{\n");
                h.push_str("    uint ucl_tid = ucl_x_thread(gi);\n    gi = ucl_tid;\n");
                let _ = writeln!(h, "    uint ucl_total = io.Load({}u);\n    uint ucl_vin = io.Load({}u);", super::super::IO_GS_PRIMS * 4, super::super::IO_GS_VERTICES * 4);
                let _ = writeln!(h, "    uint ucl_p0 = gid.x * {pg}u;\n    uint ucl_np = ucl_total > ucl_p0 ? min({pg}u, ucl_total - ucl_p0) : 0u;\n    uint ucl_nv = 3u * ucl_np;");
                let _ = writeln!(h, "    uint ucl_rec = gid.x * {}u;", rec.record_dwords());
                let item = g.es_item_bytes() / 4; // dwords per ES vertex
                let gs_start = g.gs_start.unwrap_or(0);
                let phase = |h: &mut String, es: bool| {
                    h.push_str("    {\n");
                    let _ = writeln!(h, "        bool ucl_es_phase = {};", if es { "true" } else { "false" });
                    let _ = writeln!(h, "        uint ucl_entry_pc = {}u;", if es { 0 } else { gs_start });
                    // the GS phase has no other half to exchange with
                    let _ = writeln!(h, "        lane_id = gi; ucl_half = gi >> 5; ucl_xn = {}u;", if es { 32 } else { 0 });
                    let _ = writeln!(h, "        uint ucl_emitted = 0u, ucl_strip = 0u, ucl_ntri = 0u, ucl_gs_base = 0xFFFFFFFFu;\n        uint ucl_tri[{maxt}];");
                    load_sgprs(h);
                    if sg.contains(&2) {
                        let _ = writeln!(h, "        s2 = {}u; // GS output area in LDS (after the ES items)", g.es_ring_bytes());
                    }
                    if sg.contains(&3) {
                        h.push_str("        s3 = ucl_nv | (ucl_np << 8); // merged wave info: ES vertices, GS primitives, wave 0\n");
                    }
                    h.push_str("        uint scc = 0u;\n        { uint2 e0 = ucl_x_ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                    for &v in &self.vgprs {
                        let init = match v {
                            // LDS dword offsets of the triangle's vertices (ES vertex i at i · item)
                            0 => format!("(lane_id < ucl_np) ? ((lane_id * 3u * {item}u) | ((lane_id * 3u + 1u) * {item}u << 16)) : 0u"),
                            1 => format!("(lane_id < ucl_np) ? ((lane_id * 3u + 2u) * {item}u) : 0u"),
                            2 => "ucl_p0 + lane_id".to_string(),
                            5 => "ucl_p0 * 3u + lane_id".to_string(),
                            // the fetch shader's VGPRs: four per register the ES reads (`fetched_registers`);
                            // the pre-fetched vertices hold one float4 per register
                            v if v >= 9 && ((v - 9) / 4) < fetched.len() as u64 && fetched[((v - 9) / 4) as usize] < nreg => {
                                let (r, c) = (fetched[((v - 9) / 4) as usize], (v - 9) % 4);
                                format!("(lane_id < ucl_nv) ? mem.Load(ucl_vin + ((ucl_p0 * 3u + lane_id) * {nreg}u + {r}u) * 16u + {}u) : 0u", c * 4)
                            }
                            _ => "0u".to_string(),
                        };
                        let _ = writeln!(h, "        uint v{v} = {init};");
                    }
                    h.push_str(body);
                    if es {
                        h.push_str("    }\n");
                    }
                };
                phase(&mut h, true);
                h.push_str("    GroupMemoryBarrierWithGroupSync();\n    if (gi < 32u)\n");
                phase(&mut h, false);
                // emitted vertices (LDS, register r at +16·r) and strip triangles → the record
                let pos_reg = g.outputs.iter().find(|e| e.system_value == 1).map(|e| e.register).unwrap_or(0);
                let regs: Vec<u32> = std::iter::once(pos_reg).chain(ranked(&g.outputs, true).iter().map(|e| e.register)).collect();
                h.push_str("    uint ucl_vb = WavePrefixSum(ucl_emitted);\n    uint ucl_tb = WavePrefixSum(ucl_ntri);\n");
                // wave sums with every lane active (not inside the lane-0 branch)
                h.push_str("    uint ucl_tv = WaveActiveSum(ucl_emitted);\n    uint ucl_tt = WaveActiveSum(ucl_ntri);\n");
                let _ = writeln!(h, "    if (lane_id == 0u) {{ res.Store(ucl_rec * 4u, min(ucl_tv, {maxv}u)); res.Store(ucl_rec * 4u + 4u, min(ucl_tt, {maxp}u)); }}");
                let _ = writeln!(h, "    for (uint k = 0u; k < ucl_emitted && ucl_gs_base != 0xFFFFFFFFu; k++) {{\n        uint vi = ucl_vb + k;\n        if (vi >= {maxv}u) break;");
                let _ = writeln!(h, "        uint src = ucl_gs_base + k * {vb}u;\n        uint dst = ucl_rec + {MESH_HEADER}u + vi * {vd}u;");
                for (slot, r) in regs.iter().enumerate() {
                    for c in 0..4 {
                        let _ = writeln!(h, "        res.Store((dst + {}u) * 4u, ucl_lds[((src + {}u) >> 2) & 8191u]);", 4 * slot + c, 16 * r + 4 * c as u32);
                    }
                }
                h.push_str("    }\n");
                let _ = writeln!(h, "    for (uint j = 0u; j < ucl_ntri; j++) {{\n        uint t = ucl_tri[j];\n        if (ucl_tb + j >= {maxp}u) break;");
                let _ = writeln!(
                    h,
                    "        res.Store((ucl_rec + {}u + ucl_tb + j) * 4u, ((t & 0x3FFu) + ucl_vb) | ((((t >> 10) & 0x3FFu) + ucl_vb) << 10) | ((((t >> 20) & 0x3FFu) + ucl_vb) << 20));\n    }}",
                    MESH_HEADER + maxv as usize * vd
                );
                h.push_str("    }\n}\n");
                }
            }
            Mode::Pixel(ps) => {
                // conservative depth output (SV_DepthGreater/LessEqual): DXIL wants the position
                // input non-perspective centroid (or sample)
                let conservative = ps.outputs.iter().any(|e| matches!(e.system_value, 67 | 68));
                let pos_mode = if conservative { "noperspective centroid " } else { "" };
                let _ = writeln!(h, "struct UclIn {{\n    {pos_mode}float4 ucl_pos : SV_Position;");
                for (k, e) in ranked(&ps.inputs, false).iter().enumerate() {
                    // the mode of the attribute this input is read through (none: never read)
                    let attr = ps_slot_attribute(ps, k);
                    let attr_info = attr.and_then(|a| ps.attrs.as_deref()?.get(a).copied());
                    let mut m = attr.and_then(|a| self.ps_modes.get(&(a as u32))).cloned().unwrap_or_default();
                    if !matches!(e.component_type, 1..=6) {
                        crate::xlog_info!(
                            "recomp: PS input {k} ({}) has unexpected component_type={}",
                            e.semantic(),
                            e.component_type
                        );
                    }
                    if !matches!(e.component_type, 3 | 6) || attr_info.is_some_and(|a| a.flat) {
                        m = "nointerpolation".into();
                    }
                    let _ = writeln!(h, "    {m} {}4 a{k} : {};", hlsl_type(e), e.semantic());
                }
                if ps.input_ena >> 12 & 1 == 1 {
                    h.push_str("    bool ucl_ff : SV_IsFrontFace;\n");
                }
                if ps.input_ena >> 14 & 1 == 1 {
                    h.push_str("    uint ucl_cov : SV_Coverage;\n");
                }
                // the ancillary VGPR's sample index (Mesa, ac_nir_lower_intrinsics_to_args.c:
                // load_sample_id is ancillary bits [11:8]); SV_SampleIndex makes the PS run per
                // sample, so only when the console's signature has it. Its render-target array
                // index ([28:16]) stays 0: SV_RenderTargetArrayIndex links to an output of the
                // stage before, which the translated VS / GS do not write
                let si = ps.input_ena >> 13 & 1 == 1 && ps.inputs.iter().any(|e| e.system_value == 10);
                if si {
                    h.push_str("    uint ucl_si : SV_SampleIndex;\n");
                }
                h.push_str("};\nstruct UclOut {\n");
                for e in &ps.outputs {
                    match e.system_value {
                        64 => {
                            let _ = writeln!(h, "    {}4 t{} : SV_Target{};", hlsl_type(e), e.index, e.index);
                        }
                        65 => h.push_str("    float ucl_depth : SV_Depth;\n"),
                        67 => h.push_str("    float ucl_depth : SV_DepthGreaterEqual;\n"),
                        68 => h.push_str("    float ucl_depth : SV_DepthLessEqual;\n"),
                        66 if self.ps_writes_mask => h.push_str("    uint ucl_mask : SV_Coverage;\n"),
                        _ => {}
                    }
                }
                if !self.ps_writes_mask && !ps.outputs.iter().any(|e| matches!(e.system_value, 64 | 65 | 67 | 68)) {
                    h.push_str("    float4 ucl_unused : SV_Target7;\n");
                }
                h.push_str("};\nUclOut main(UclIn xi)\n{\n    UclOut xo = (UclOut)0;\n");
                if self.ps_writes_mask {
                    h.push_str("    xo.ucl_mask = 0xFFFFFFFFu;\n");
                }
                h.push_str("    bool ucl_live = false;\n");
                h.push_str(if self.opt.wave64 { "    lane_id = WaveGetLaneIndex();\n" } else { "    uint ucl_hw_lane = WaveGetLaneIndex();\n    ucl_w32 = WaveGetLaneCount() > 32u;\n    ucl_half = ucl_w32 ? ucl_hw_lane >> 5 : 0u;\n    lane_id = ucl_hw_lane & 31u;\n" });
                if self.upper_const() {
                    h.push_str("    ucl_hw32 = WaveGetLaneCount() < 64u;\n");
                }
                if self.upper_presence() {
                    h.push_str("    ucl_present = ballot_px(true);\n");
                }
                load_sgprs(&mut h);
                h.push_str("    uint scc = 0u;\n    { uint2 e0 = ballot(true); exec_lo = e0.x; exec_hi = e0.y; }\n");
                let sys = |bit: u32| ps_input_vgpr(ps.input_ena, bit);
                for &v in &self.vgprs {
                    let init = if Some(v) == sys(8) {
                        "asuint(xi.ucl_pos.x)"
                    } else if Some(v) == sys(9) {
                        "asuint(xi.ucl_pos.y)"
                    } else if Some(v) == sys(10) {
                        "asuint(xi.ucl_pos.z)"
                    } else if Some(v) == sys(11) {
                        "asuint(xi.ucl_pos.w)"
                    } else if Some(v) == sys(12) {
                        "xi.ucl_ff ? 1u : 0u"
                    } else if Some(v) == sys(13) && si {
                        "((xi.ucl_si & 0xFu) << 8)"
                    } else if Some(v) == sys(14) {
                        "xi.ucl_cov"
                    } else if Some(v) == sys(15) {
                        // POS_FIXED_PT: integer pixel x in [15:0], y in [31:16] (Mesa: load_pixel_coord)
                        "((uint)xi.ucl_pos.x & 0xFFFFu) | ((uint)xi.ucl_pos.y << 16)"
                    } else {
                        "0u"
                    };
                    let _ = writeln!(h, "    uint v{v} = {init};");
                }
                h.push_str(body);
                if self.opt.ps_quad_sample_mask {
                    let lo_off = super::super::IO_QUAD_SAMPLE_MASK_LO * 4;
                    let hi_off = super::super::IO_QUAD_SAMPLE_MASK_HI * 4;
                    let _ = writeln!(
                        h,
                        "    {{\n        uint ucl_qm_inv = (((int)xi.ucl_pos.y & 1) != 0) ? io.Load({hi_off}u) : io.Load({lo_off}u);\n        uint ucl_qm_m = ((~ucl_qm_inv) >> (((int)xi.ucl_pos.x & 1) << 4)) & 0xFFFFu;\n        if (ucl_qm_m == 0u) discard;"
                    );
                    if self.ps_writes_mask {
                        h.push_str("        xo.ucl_mask &= ucl_qm_m;\n");
                    }
                    h.push_str("    }\n");
                }
                if self.ps_done {
                    h.push_str("    if (!ucl_live) discard;\n");
                }
                h.push_str("    return xo;\n}\n");
            }
        }
        if windows > 1 {
            let coherent = if self.coherent_mem { "globallycoherent " } else { "" };
            h = windowed(&h, windows, self.opt.heap_windows.then_some(coherent), self.per_access_coherent);
        }
        h
    }
}

#[cfg(test)]
mod tgsm_budget_tests {
    #![cfg(feature = "t-recomp")]
    use super::check_hlsl_tgsm_budget;

    #[test]
    fn hlsl_tgsm_budget_guards_exact_boundaries_and_preserves_fitting_layouts() {
        // 256 threads (waves=4), slot=32 (ds_bpermute_b32), no safe_bar:
        // scratch = 4*4*32 + 4*2 + 1 = 521 dwords -> available = 8192 - 521 = 7671 (top = 7670).
        assert!(check_hlsl_tgsm_budget(true, true, false, 256, 32, false, Some(7671 * 4)).is_ok());
        let err_7672 = check_hlsl_tgsm_budget(true, true, false, 256, 32, false, Some(7671 * 4 + 1)).unwrap_err();
        assert!(err_7672.contains("HLSL TGSM overflow"), "{err_7672}");
        assert!(err_7672.contains("top=7670"), "{err_7672}");

        let err_32256 = check_hlsl_tgsm_budget(true, true, false, 256, 32, false, Some(32_256)).unwrap_err();
        assert!(err_32256.contains("HLSL TGSM overflow"), "{err_32256}");
        assert!(err_32256.contains("8064 dwords"), "{err_32256}");
        assert!(err_32256.contains("top=7670"), "{err_32256}");

        // 31_232 B (7808 dwords) exceeds HLSL's 7671-dword cap (direct DXIL handles it via single-buffer).
        assert!(check_hlsl_tgsm_budget(true, true, false, 256, 32, false, Some(31_232)).is_err());

        // With safe_bar: scratch = 523 -> available = 7669 (top = 7668).
        assert!(check_hlsl_tgsm_budget(true, true, false, 256, 32, true, Some(7669 * 4)).is_ok());
        assert!(check_hlsl_tgsm_budget(true, true, false, 256, 32, true, Some(7669 * 4 + 1)).is_err());

        // Non-split with safe_bar: UCL_LDS_TOP = 8188 -> available = 8189 dwords.
        assert!(check_hlsl_tgsm_budget(false, true, false, 256, 1, true, Some(8189 * 4)).is_ok());
        assert!(check_hlsl_tgsm_budget(false, true, false, 256, 1, true, Some(32_768)).is_err());

        // Non-split without safe_bar: full 32 KiB fits; > 32 KiB overflows.
        assert!(check_hlsl_tgsm_budget(false, true, false, 256, 1, false, Some(32_768)).is_ok());
        assert!(check_hlsl_tgsm_budget(false, true, false, 256, 1, false, Some(33_280)).is_err());

        // Unknown / zero declared guest LDS with active DS_* fits as long as scratch < 8192.
        assert!(check_hlsl_tgsm_budget(true, true, false, 256, 32, false, None).is_ok());
        assert!(check_hlsl_tgsm_budget(true, true, false, 256, 32, false, Some(0)).is_ok());
        assert!(check_hlsl_tgsm_budget(true, false, true, 64, 32, false, None).is_ok());

        // No LDS array emitted: large declared lds_bytes does not falsely trigger overflow.
        assert!(check_hlsl_tgsm_budget(true, false, false, 256, 32, false, Some(32_768)).is_ok());
    }
}
