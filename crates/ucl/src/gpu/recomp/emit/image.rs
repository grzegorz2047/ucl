//! MIMG image sampling, loads, stores, atomics, and static sampler resolution.

use super::*;

/// The T# SGPRs (SRSRC) of a program's image stores and atomics, at most 16, sorted. An
/// image_load reads through the UAV (`tw0 + 1`) where the invocation stored to the same image
/// before (`ucl_iw{srsrc}` holds `tw0 + 1` of the last such store): the SRV need not see a
/// write of the same dispatch, and RDNA reads its own writes.
pub fn image_write_srsrcs(insts: &[Decoded]) -> Vec<u64> {
    let mut v: Vec<u64> = insts
        .iter()
        .filter(|d| d.enc.name.starts_with("ENC_MIMG"))
        .filter(|d| {
            let n = d.inst.name.to_ascii_lowercase();
            n.starts_with("image_store") || n.starts_with("image_atomic")
        })
        .map(|d| rdna2::field_value(d.enc, &d.words, "SRSRC").unwrap_or(0) * rdna2::register_scale("SRSRC"))
        .collect();
    v.sort_unstable();
    v.dedup();
    v.truncate(16);
    v
}

/// MIMG sample coordinates per DIM as HLSL takes them (array layer rounded); empty for cubes.
fn sample_coord(dim: u64, c: &[String]) -> String {
    match dim {
        0 => c[0].clone(),
        1 => format!("float2({}, {})", c[0], c[1]),
        2 => format!("float3({}, {}, {})", c[0], c[1], c[2]),
        4 => format!("float2({}, round({}))", c[0], c[1]),
        5 => format!("float3({}, {}, round({}))", c[0], c[1], c[2]),
        _ => String::new(),
    }
}

/// The coordinates moved by the offset vector `o` (from `texel_offset`); array layers stay.
fn moved_coords(dim: u64, c: &[String], o: &str) -> Vec<String> {
    c.iter().enumerate().map(|(k, x)| if (dim == 4 && k == 1) || (dim == 5 && k == 2) { x.clone() } else { format!("({x} + {o}[{k}])") }).collect()
}

impl Em {
    /// The sampler of the MIMG instruction at `pc`: a static sampler when its S# is constant
    /// (register `static_sampler_base + i`, space 1), else the sampler heap entry S# word 3
    /// [11:0] names (UCL shader ABI).
    fn sampler_ref(&mut self, pc: u64, comparison: bool, s3: &str) -> String {
        let Some(&w) = self.static_ss.get(&pc) else {
            return if comparison {
                format!("SamplerDescriptorHeap[NonUniformResourceIndex(({s3} & 0x3FFu) | 0x400u)]")
            } else {
                format!("SamplerDescriptorHeap[NonUniformResourceIndex({s3} & 0x3FFu)]")
            };
        };
        let i = match self.static_used.iter().position(|&x| x == (w, comparison)) {
            Some(i) => i,
            None => {
                self.static_used.push((w, comparison));
                self.static_used.len() - 1
            }
        };
        format!("ucl_ss{}", self.opt.static_sampler_base as usize + i)
    }
}

impl Em {
    // ---------------------------------------------------------------- images (MIMG)

    /// Isotropic 2D LOD before clamping. CalculateLevelOfDetail is quantized on
    /// Intel. Apply the sampler's signed 5.8 bias before the instruction's clamp.
    fn lod_2d(&mut self, t: &str, coord: &str, w2: &str) {
        self.line(&format!("uint {t}_bw, {t}_bh, {t}_bn; {t}_T.GetDimensions(0u, {t}_bw, {t}_bh, {t}_bn);"));
        self.line(&format!("float2 {t}_size = float2({t}_bw, {t}_bh);"));
        self.line(&format!("float2 {t}_dx = ddx({coord}) * {t}_size, {t}_dy = ddy({coord}) * {t}_size;"));
        self.line(&format!("float {t}_lambda = 0.5f * log2(max(dot({t}_dx, {t}_dx), dot({t}_dy, {t}_dy)));"));
        self.line(&format!("float {t}_bias_s = (int(({w2}) << 18) >> 18) / 256.0f;"));
    }

    /// SampleCmp can share a fractional minimum LOD across the quad on Intel.
    /// A point comparison needs just one texel. Select its mip per invocation,
    /// with the same S#/T# limits and addressing as direct DXIL's mimg_gather4_lod.
    fn point_cmp_2d(&mut self, t: &str, coord: &str, z: &str, lod: &str, tw1: &str, words: &[String; 4]) {
        let [w0, w1, w2, w3] = words;
        self.line(&format!("float {t}_min_lod = ((({tw1}) >> 8) & 4095u) / 256.0f;"));
        self.line(&format!("float {t}_clamped = clamp({lod}, (({w1}) & 4095u) / 256.0f, ((({w1}) >> 12) & 4095u) / 256.0f);"));
        self.line(&format!("uint {t}_mip_filter = (({w2}) >> 26) & 3u;"));
        self.line(&format!("bool {t}_point = (({w2}) & 0x00500000u) == 0u && {t}_mip_filter != 2u;"));
        self.line(&format!("uint {t}_level = (uint)({t}_mip_filter == 0u ? {t}_min_lod : max({t}_clamped, {t}_min_lod) + 0.501953125f);"));
        self.line(&format!("{t}_level = min({t}_level, max({t}_bn, 1u) - 1u);"));
        self.line(&format!("uint2 {t}_extent = max(uint2({t}_bw, {t}_bh) >> {t}_level, 1u);"));
        self.line(&format!("int2 {t}_i = int2(floor({coord} * float2({t}_extent)));"));
        self.line(&format!("uint2 {t}_mode = uint2({w0}, ({w0}) >> 3) & 7u;"));
        // Reflect -1 onto 0 before unsigned modulo. Wrapping a negative index
        // reflects the remainder back, mirroring reflects every other tile.
        self.line(&format!("uint2 {t}_abs_i = uint2(max({t}_i, ~{t}_i));"));
        self.line(&format!("uint2 {t}_last = {t}_extent - 1u, {t}_rem = {t}_abs_i % {t}_extent;"));
        self.line(&format!("bool2 {t}_flip = select({t}_mode == 0u, {t}_i < 0, (({t}_abs_i / {t}_extent) & 1u) != 0u);"));
        self.line(&format!("uint2 {t}_tile = select({t}_flip, {t}_last - {t}_rem, {t}_rem);"));
        self.line(&format!("uint2 {t}_edge = min({t}_last, select(({t}_mode & 1u) != 0u, {t}_abs_i, uint2(max({t}_i, 0))));"));
        self.line(&format!("uint2 {t}_texel = select({t}_mode < 2u, {t}_tile, {t}_edge);"));
        self.line(&format!("bool {t}_border = any(and({t}_mode >= 6u, select({t}_mode == 7u, {t}_abs_i, uint2({t}_i)) >= {t}_extent));"));
        self.line(&format!("float {t}_depth = {t}_border ? float((({w3}) >> 30) == 2u) : {t}_T.Load(int3({t}_texel, {t}_level)).x;"));
        self.line(&format!("uint {t}_func = (({w0}) >> 12) & 7u;"));
        self.line(&format!("float {t}_cmp = float({t}_func == 7u || ({t}_func == 1u && {z} < {t}_depth) || ({t}_func == 2u && {z} == {t}_depth) || ({t}_func == 3u && {z} <= {t}_depth) || ({t}_func == 4u && {z} > {t}_depth) || ({t}_func == 5u && {z} != {t}_depth) || ({t}_func == 6u && {z} >= {t}_depth));"));
    }

    /// SM 6.6 has no comparison sample with gradients. For each pixel in a quad, build a
    /// footprint centered at its coordinate and let SampleCmp do its usual filtering.
    /// Evaluate all four samples before selecting so the texture derivatives see the whole quad.
    fn sample_cmp_grad(&mut self, t: &str, ty: &str, coord: &str, dx: &str, dy: &str, args: &str) -> String {
        self.line(&format!("int2 {t}_xy = int2(xi.ucl_pos.x > QuadReadAcrossX(xi.ucl_pos.x), xi.ucl_pos.y > QuadReadAcrossY(xi.ucl_pos.y));"));
        self.line(&format!("float4 {t}_values; [unroll] for (uint {t}_q = 0; {t}_q < 4; ++{t}_q) {{"));
        self.line(&format!("    int2 {t}_delta = {t}_xy - int2({t}_q & 1u, {t}_q >> 1);"));
        self.line(&format!("    {ty} {t}_p = QuadReadLaneAt({coord}, {t}_q);"));
        self.line(&format!("    {ty} {t}_dx = QuadReadLaneAt({dx}, {t}_q), {t}_dy = QuadReadLaneAt({dy}, {t}_q);"));
        // Keep the coordinate on each stationary axis even for a nonfinite gradient (0 * inf is NaN).
        self.line(&format!("    {t}_p = {t}_delta.x == 0 ? {t}_p : {t}_p + {t}_delta.x * {t}_dx;"));
        self.line(&format!("    {t}_p = {t}_delta.y == 0 ? {t}_p : {t}_p + {t}_delta.y * {t}_dy;"));
        self.line(&format!("    {t}_values[{t}_q] = {t}_T.SampleCmp({t}_S, {args});"));
        self.line("}");
        format!("{t}_values[{t}_xy.x + 2 * {t}_xy.y].xxxx")
    }

    /// MIMG → SM 6.6 dynamic resources. UCL image descriptors (T#, 8 dwords) keep the GFX10
    /// layout, but BASE_ADDRESS (word 0) holds the index of the SRV in the CBV/SRV/UAV heap
    /// (UAV at +1); FORMAT (word 1 [28:20]) selects the typed view (float/uint/sint).
    /// Sampler descriptors (S#, 4 dwords) hold the sampler heap index in BORDER_COLOR_PTR
    /// (word 3 [11:0]). Address layout with A16 (16-bit bias/coordinates/lod, 32-bit offset,
    /// compare and gradients) as AnyPS5's `componentShape` describes it (read
    /// as a reference for the hardware behaviour; no code taken).
    /// `float3 {t}_o{sfx}`: an MIMG texel offset (`o`, three 6-bit signed fields) in the texture
    /// coordinates of mip `level` – offset / that level's size (array layers do not move).
    fn texel_offset(&mut self, t: &str, dim: u64, o: &str, level: &str, sfx: &str) {
        let (w, h, z, n) = (format!("{t}_w{sfx}"), format!("{t}_h{sfx}"), format!("{t}_d{sfx}"), format!("{t}_n{sfx}"));
        let dims = match dim {
            0 => format!("{t}_T.GetDimensions({level}, {w}, {n});"),
            1 => format!("{t}_T.GetDimensions({level}, {w}, {h}, {n});"),
            2 => format!("{t}_T.GetDimensions({level}, {w}, {h}, {z}, {n});"),
            4 => format!("{t}_T.GetDimensions({level}, {w}, {z}, {n}); {z} = 1u;"),
            _ => format!("{t}_T.GetDimensions({level}, {w}, {h}, {z}, {n}); {z} = 1u;"),
        };
        self.line(&format!("uint {w} = 1u, {h} = 1u, {z} = 1u, {n}; {dims}"));
        self.line(&format!(
            "float3 {t}_o{sfx} = float3((float)(((int)({o} << 26)) >> 26) / (float){w}, (float)(((int)({o} << 18)) >> 26) / (float){h}, (float)(((int)({o} << 10)) >> 26) / (float){z});"
        ));
    }

    pub(super) fn mimg(&mut self, d: &Decoded, name: &str) -> Result<(), &'static str> {
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        if f("TFE") != 0 || f("LWE") != 0 {
            return Err("MIMG tfe/lwe");
        }
        let (a16, d16) = (f("A16") == 1, f("D16") == 1);
        let dim = f("DIM");
        let dmask = f("DMASK");
        let (vdata, srsrc, ssamp) = (f("VDATA"), Self::field(d, "SRSRC"), Self::field(d, "SSAMP"));
        let nsa = f("NSA");
        // non-sequential addresses: VADDR, then VADDRA, VADDRB … (4 per extra dword)
        let nsa_enc = rdna2::encoding(&format!("MIMG_NSA{nsa}"));
        let addr_reg = |j: u64| -> u64 {
            match nsa_enc {
                Some(e) if nsa > 0 && j > 0 => {
                    let letter = (b'A' + (j - 1).min(25) as u8) as char;
                    rdna2::field_value(e, &d.words, &format!("VADDR{letter}")).unwrap_or(0)
                }
                _ => f("VADDR") + j,
            }
        };
        let base = name.trim_start_matches("image_");
        if base == "bvh_intersect_ray" || base == "bvh64_intersect_ray" {
            // ray tracing: one BVH node per instruction (public RDNA2 / RADV node format)
            let r = |s: &mut Self, j: u64| s.vreg(addr_reg(j));
            let wide = base == "bvh64_intersect_ray";
            let node = r(self, 0);
            let node_hi = if wide { Some(r(self, 1)) } else { None };
            let k = if wide { 2 } else { 1 };
            let fl = |s: &mut Self, j: u64| format!("asfloat({})", r(s, j));
            let extent = fl(self, k);
            let origin = format!("float3({}, {}, {})", fl(self, k + 1), fl(self, k + 2), fl(self, k + 3));
            let (dir, inv) = if a16 {
                // A16: dir.xy | dir.z inv.x | inv.yz as half pairs
                let (h0, h1, h2) = (r(self, k + 4), r(self, k + 5), r(self, k + 6));
                (
                    format!("float3(f16tof32({h0}), f16tof32({h0} >> 16), f16tof32({h1}))"),
                    format!("float3(f16tof32({h1} >> 16), f16tof32({h2}), f16tof32({h2} >> 16))"),
                )
            } else {
                (
                    format!("float3({}, {}, {})", fl(self, k + 4), fl(self, k + 5), fl(self, k + 6)),
                    format!("float3({}, {}, {})", fl(self, k + 7), fl(self, k + 8), fl(self, k + 9)),
                )
            };
            let (d0, d1, d3) = (self.sreg(srsrc), self.sreg(srsrc + 1), self.sreg(srsrc + 3));
            let a = self.t();
            let t = self.t();
            let act = self.act();
            // descriptor: 48-bit base address in 256-byte units (word 0 + word 1 [7:0]),
            // box grow ULPs = word 1 [30:23], box sorting = word 1 bit 31,
            // triangle return mode = word 3 bit 24 (bit 120); node offset is 32-bit (bvh) or 64-bit (bvh64) in 8-byte units
            let off = match node_hi {
                Some(hi) => format!("((((uint64_t){hi} << 32) | (uint64_t)({node} & ~7u)) << 3)"),
                None => format!("((uint64_t)({node} & ~7u) << 3)"),
            };
            self.line(&format!("uint64_t {a} = ((((uint64_t)({d1} & 0xFFu) << 32) | (uint64_t){d0}) << 8) + {off};"));
            self.window_read(&format!("(uint)({a} >> 32)"));
            let intersect = format!("bvh_intersect({node} & 7u, (uint){a}, {extent}, {origin}, {dir}, {inv}, ({d1} >> 31) != 0u, ({d1} >> 23) & 0xFFu, (({d3} >> 24) & 1u) != 0u)");
            if self.opt.mem_windows > 1 {
                self.line(&format!("uint4 {t}; if (ucl_w < {}u) {{ {t} = {intersect}; }} else if (({node} & 7u) < 4u) {{ {t} = uint4(0x7f800000u, 0x3f800000u, 0u, 0u); }} else {{ {t} = 0xffffffffu; }}", self.opt.mem_windows));
            } else {
                self.line(&format!("uint4 {t} = {intersect};"));
            }
            let st: Vec<String> = (0..4).map(|c| format!("{} = {t}.{};", self.vreg(vdata + c), ["x", "y", "z", "w"][c as usize])).collect();
            self.line(&format!("if ({act}) {{ {} }}", st.join(" ")));
            return Ok(());
        }
        // gather4h / gather4h_pck / gather8h_pck fetch a horizontal row of texels, not the 2x2
        // footprint of Gather: rejected until the row's position and rounding are measured
        if base.starts_with("gather4h") || base.starts_with("gather8h") {
            return Err("image_gather4h");
        }
        // body coordinates per DIM: 1D, 2D, 3D, CUBE, 1D_ARRAY, 2D_ARRAY, 2D_MSAA, 2D_MSAA_ARRAY
        let body = [1u64, 2, 3, 3, 2, 3, 3, 4][dim as usize];
        let sampling = base.starts_with("sample") || base.starts_with("gather4");
        let rest = base.trim_start_matches("sample").trim_start_matches("gather4");
        let mods: Vec<&str> = if sampling { rest.split('_').filter(|x| !x.is_empty()).collect() } else { Vec::new() };
        // `cd` (coarse derivatives) samples like `d`: the gradients are the instruction's own
        let (has_cl, has_o) = (mods.contains(&"cl"), mods.contains(&"o"));
        let (has_b, has_c, has_d, has_l, has_lz) =
            (mods.contains(&"b"), mods.contains(&"c"), mods.contains(&"d") || mods.contains(&"cd"), mods.contains(&"l"), mods.contains(&"lz"));
        let grad_n = if has_d { [1u64, 2, 3, 2, 1, 2, 2, 2][dim as usize] } else { 0 };
        // address components: (16-bit?, starts a dword?)
        let h = if a16 { 16 } else { 32 };
        let mut shape: Vec<(u32, bool)> = Vec::new();
        let (mut i_bias, mut i_cmp, mut i_grad, mut i_body, mut i_extra, mut i_clamp) = (None, None, 0usize, 0usize, None, None);
        if sampling {
            // address order: offset, bias, z-compare, derivatives, body, lod / clamp
            if has_o {
                shape.push((32, true));
            }
            if has_b {
                i_bias = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_c {
                i_cmp = Some(shape.len());
                shape.push((32, true));
            }
            i_grad = shape.len();
            for _ in 0..2 * grad_n {
                shape.push((32, true));
            }
            i_body = shape.len();
            for k in 0..body {
                shape.push((h, !a16 || (grad_n != 0 && k == 0)));
            }
            if has_l {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
            if has_cl {
                i_clamp = Some(shape.len());
                shape.push((h, !a16));
            }
        } else if base == "get_resinfo" {
            i_extra = Some(0);
            shape.push((32, true));
        } else {
            i_body = 0;
            for _ in 0..body {
                shape.push((h, !a16));
            }
            if base.ends_with("_mip") {
                i_extra = Some(shape.len());
                shape.push((h, !a16));
            }
        }
        let mut pos: Vec<(u64, Option<u64>)> = Vec::new();
        let mut cursor = 0u64; // in 16-bit units
        for &(w, starts) in &shape {
            if (w == 32 || starts) && cursor % 2 == 1 {
                cursor += 1;
            }
            pos.push((cursor / 2, (w == 16).then_some(cursor % 2)));
            cursor += if w == 32 { 2 } else { 1 };
        }
        let compf = |s: &mut Self, i: usize| -> String {
            let (dw, half) = pos[i];
            let v = s.vreg(addr_reg(dw));
            match half {
                None => format!("asfloat({v})"),
                Some(hh) => format!("f16tof32(({v} >> {}u) & 0xFFFFu)", 16 * hh),
            }
        };
        let compu = |s: &mut Self, i: usize| -> String {
            let (dw, half) = pos[i];
            let v = s.vreg(addr_reg(dw));
            match half {
                None => v,
                Some(hh) => format!("(({v} >> {}u) & 0xFFFFu)", 16 * hh),
            }
        };
        let t = self.t();
        let tw0 = self.sreg(srsrc);
        let tw1 = self.sreg(srsrc + 1);
        let tw3 = self.sreg(srsrc + 3);
        let act = self.act();
        let ps = matches!(self.opt.mode, Mode::Pixel(_));
        // Guard against null / unpatched / OOB T# descriptors so AMD Tier-3 GPUs never page-fault
        // indexing `ResourceDescriptorHeap` (valid UCL T#: type >= 8, BASE_ADDRESS_HI cleared,
        // SRV index < (1 << 21) - 1 so `tw0 + 1` stays in bounds without wrapping).
        self.line(&format!("bool {t}_ok = (({tw3} >> 28) >= 8u) && ((({tw1}) & 0xFFu) == 0u) && (({tw0}) < {}u);", crate::gpu::dxil::lower_image::VIEW_HEAP_MAX_SRV));
        let comps: Vec<u64> = (0..4).filter(|c| dmask >> c & 1 == 1).collect();
        // write the selected result components (`r` is a uint4 of raw bits); D16 packs halves
        let write_result = |s: &mut Self, r: &str, n: usize, sel: &dyn Fn(usize) -> u64, half: &dyn Fn(&str) -> String| {
            // selects, not `if (act)`: a branch per image instruction is work for DXC on big
            // programs, and the result is computed for every lane anyway
            let a = format!("{r}_act");
            s.line(&format!("bool {a} = {act};"));
            if d16 {
                for k in (0..n).step_by(2) {
                    let v = s.vreg(vdata + k as u64 / 2);
                    let lo = half(&format!("{r}.{}", ["x", "y", "z", "w"][sel(k) as usize]));
                    let hi = if k + 1 < n { half(&format!("{r}.{}", ["x", "y", "z", "w"][sel(k + 1) as usize])) } else { "0u".into() };
                    s.line(&format!("{v} = select({a}, ({lo} & 0xFFFFu) | ({hi} << 16), {v});"));
                }
            } else {
                for k in 0..n {
                    let v = s.vreg(vdata + k as u64);
                    s.line(&format!("{v} = select({a}, {r}.{}, {v});", ["x", "y", "z", "w"][sel(k) as usize]));
                }
            }
        };
        let f16 = |e: &str| format!("f32tof16(asfloat({e}))");

        if sampling {
            if matches!(dim, 6 | 7) {
                return Err("MIMG sample MSAA");
            }
            let bias = i_bias.map(|i| compf(self, i));
            let cmp = i_cmp.map(|i| compf(self, i));
            let grads = if has_d {
                let dx: Vec<String> = (0..grad_n as usize).map(|k| compf(self, i_grad + k)).collect();
                let dy: Vec<String> = (0..grad_n as usize).map(|k| compf(self, i_grad + grad_n as usize + k)).collect();
                Some((dx, dy))
            } else {
                None
            };
            let coords: Vec<String> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let lod = i_extra.map(|i| compf(self, i));
            let cl = i_clamp.map(|i| compf(self, i));
            // the clamp overloads take an offset first (none for cubes)
            let zoff = match dim {
                0 | 4 => Some("0"),
                1 | 5 => Some("int2(0, 0)"),
                2 => Some("int3(0, 0, 0)"),
                _ => None,
            };
            let tail = |args: String| -> String {
                match (&cl, zoff) {
                    (Some(c), Some(z)) => format!("{args}, {z}, {c}"),
                    (Some(c), None) => format!("{args}, {c}"),
                    _ => args,
                }
            };
            let s3 = self.sreg(ssamp + 3);
            // texel offsets come from a VGPR (6-bit fields); SM 6.6 takes only immediate offsets, so
            // the coordinates move by offset / size of the sampled mip (exact for lz / integer l /
            // gather; an implicit LOD with a linear mip filter is sampled per mip further down)
            let offset = if has_o {
                if dim == 3 {
                    return Err("MIMG offset cube");
                }
                let o = compu(self, 0);
                Some(o)
            } else {
                None
            };
            let coord0 = sample_coord(dim, &coords);
            let coords_unmoved = coords.clone();
            let coords: Vec<String> = if offset.is_some() { moved_coords(dim, &coords, &format!("{t}_o")) } else { coords };
            let (ty, coord) = match dim {
                0 => ("Texture1D<float4>", coords[0].clone()),
                1 => ("Texture2D<float4>", format!("float2({}, {})", coords[0], coords[1])),
                2 => ("Texture3D<float4>", format!("float3({}, {}, {})", coords[0], coords[1], coords[2])),
                // every cube T# is a cube array view; the face coordinate is face + 8 · slice
                3 => ("TextureCubeArray<float4>", format!("float4(cube_dir({0}, {1}, {2}), cube_slice({2}))", coords[0], coords[1], coords[2])),
                4 => ("Texture1DArray<float4>", format!("float2({}, round({}))", coords[0], coords[1])),
                5 => ("Texture2DArray<float4>", format!("float3({}, {}, round({}))", coords[0], coords[1], coords[2])),
                _ => return Err("MIMG dim"),
            };
            if f("UNORM") != 0 && dim != 3 {
                return Err("MIMG unorm");
            }
            let samp = if has_c { "SamplerComparisonState" } else { "SamplerState" };
            let gather = base.starts_with("gather4");
            let implicit_lod = ps && !gather && !has_lz && grads.is_none() && lod.is_none();
            let idx = if implicit_lod {
                self.line(&format!("uint {t}_tw0 = select({t}_ok, {tw0}, 0u);"));
                format!("{t}_tw0")
            } else {
                self.line(&format!("uint4 {t}_r = uint4(0u, 0u, 0u, 0u);"));
                self.line(&format!("if (and({act}, {t}_ok)) {{"));
                tw0.clone()
            };
            self.line(&format!("{ty} {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({idx})];"));
            let sampler = self.sampler_ref(d.pc, has_c, &s3);
            self.line(&format!("{samp} {t}_S = {sampler};"));
            if let Some(o) = &offset {
                let level = match (&lod, has_lz || base.starts_with("gather4"), ps && grads.is_none() && !has_c) {
                    (_, true, _) => "0u".to_string(),
                    (Some(l), _, _) => format!("(uint)max(round({l}), 0.0f)"),
                    (None, _, true) => format!("(uint)max(round({t}_T.CalculateLevelOfDetail({t}_S, {coord0})), 0.0f)"),
                    _ => "0u".to_string(),
                };
                self.texel_offset(&t, dim, o, &level, "");
            }
            let call = if gather {
                if comps.len() != 1 {
                    return Err("gather4 dmask");
                }
                let ch = ["Red", "Green", "Blue", "Alpha"][comps[0] as usize];
                match &cmp {
                    Some(z) => format!("{t}_T.GatherCmp{ch}({t}_S, {coord}, {z})"),
                    None => format!("{t}_T.Gather{ch}({t}_S, {coord})"),
                }
            } else {
                // outside PS there are no implicit derivatives: LOD 0 (bias = LOD), raised by the clamp
                let floor = |l: String| match &cl {
                    Some(c) => format!("max({l}, {c})"),
                    None => l,
                };
                match (&cmp, &grads, &lod, &bias) {
                    (Some(z), _, _, _) if has_lz || !ps => format!("float4({t}_T.SampleCmpLevelZero({t}_S, {coord}, {z}).xxxx)"),
                    (Some(z), _, _, Some(b)) => {
                        // Bias is added to log2(footprint), so scale both screen derivatives by 2^bias.
                        // A texel offset moves the lookup, not its footprint. Cubes use direction space.
                        let unmoved = if dim == 3 { &coord } else { &coord0 };
                        let ty = ["float", "float2", "float3", "float4", "float2", "float3"][dim as usize];
                        let dx = format!("(ddx({unmoved}) * exp2({b}))");
                        let dy = format!("(ddy({unmoved}) * exp2({b}))");
                        let scaled = self.sample_cmp_grad(&t, ty, &coord, &dx, &dy, &tail(format!("{t}_p, {z}")));
                        if dim == 1 && !has_o && matches!(crate::gpu::dxil::kernel::target_vendor(), 0 | 0x8086) {
                            let words = match self.static_ss.get(&d.pc) {
                                Some(w) => w.map(|v| format!("{v}u")),
                                None => std::array::from_fn(|i| self.sreg(ssamp + i as u64)),
                            };
                            self.lod_2d(&t, &coord0, &words[2]);
                            let limit = floor(format!("{t}_lambda + {t}_bias_s + {b}"));
                            self.point_cmp_2d(&t, &coord0, z, &limit, &tw1, &words);
                            format!("select({t}_point, {t}_cmp, ({scaled}).x).xxxx")
                        } else {
                            scaled
                        }
                    }
                    (Some(z), _, _, _) => format!("float4({t}_T.SampleCmp({t}_S, {}).xxxx)", tail(format!("{coord}, {z}"))),
                    // cube maps: RDNA takes face-space 2D gradients, HLSL wants direction-space 3D
                    // ones (and has no clamp form) – the LOD from the gradients and the face size
                    (None, Some((dx, dy)), _, _) if dim == 3 => {
                        let len = |x: &[String]| format!("length(float2({}, {}))", x[0], x.get(1).cloned().unwrap_or("0.0f".into()));
                        let size = format!("{t}_cw");
                        self.line(&format!("uint {size} = 1u, {t}_ch = 1u, {t}_ce = 1u, {t}_cn = 1u; {t}_T.GetDimensions(0u, {size}, {t}_ch, {t}_ce, {t}_cn);"));
                        let lod = format!("log2(max(max({}, {}) * (float){size}, 1e-8f))", len(dx), len(dy));
                        format!("{t}_T.SampleLevel({t}_S, {coord}, {})", floor(lod))
                    }
                    (None, Some((dx, dy)), _, _) => {
                        let v = |x: &[String]| if x.len() == 1 { x[0].clone() } else { format!("float{}({})", x.len(), x.join(", ")) };
                        format!("{t}_T.SampleGrad({t}_S, {})", tail(format!("{coord}, {}, {}", v(dx), v(dy))))
                    }
                    (None, None, Some(l), _) => format!("{t}_T.SampleLevel({t}_S, {coord}, {l})"),
                    (None, None, None, Some(b)) if ps => format!("{t}_T.SampleBias({t}_S, {})", tail(format!("{coord}, {b}"))),
                    (None, None, None, Some(b)) => format!("{t}_T.SampleLevel({t}_S, {coord}, {})", floor(b.clone())),
                    _ if has_lz || !ps => format!("{t}_T.SampleLevel({t}_S, {coord}, {})", floor("0.0f".into())),
                    // implicit LOD with an offset and a linear mip filter: the console moves each of
                    // the two blended mips by the offset in its own texels – sampled per mip and
                    // blended here. Anisotropic or point-mip samplers keep the one-mip form above.
                    _ if offset.is_some() => {
                        let o = offset.clone().unwrap_or_default();
                        let (w0, w2) = match self.static_ss.get(&d.pc) {
                            Some(w) => (format!("{}u", w[0]), format!("{}u", w[2])),
                            None => (self.sreg(ssamp), self.sreg(ssamp + 2)),
                        };
                        // the level a clamp past the last mip asks for is the last mip ({t}_n: the view's levels)
                        let lod = if dim == 1 && matches!(crate::gpu::dxil::kernel::target_vendor(), 0 | 0x8086) {
                            let w1 = match self.static_ss.get(&d.pc) {
                                Some(w) => format!("{}u", w[1]),
                                None => self.sreg(ssamp + 1),
                            };
                            self.lod_2d(&t, &coord0, &w2);
                            floor(format!("clamp({t}_lambda + {t}_bias_s, (({w1}) & 4095u) / 256.0f, ((({w1}) >> 12) & 4095u) / 256.0f)"))
                        } else {
                            floor(format!("{t}_T.CalculateLevelOfDetail({t}_S, {coord0})"))
                        };
                        self.line(&format!("float {t}_L = min({lod}, (float)(max({t}_n, 1u) - 1u)); float {t}_l0 = floor({t}_L);"));
                        let l1 = format!("min((uint){t}_l0 + 1u, max({t}_n, 1u) - 1u)");
                        self.texel_offset(&t, dim, &o, &format!("(uint){t}_l0"), "a");
                        self.texel_offset(&t, dim, &o, &l1, "b");
                        let c0 = sample_coord(dim, &moved_coords(dim, &coords_unmoved, &format!("{t}_oa")));
                        let c1 = sample_coord(dim, &moved_coords(dim, &coords_unmoved, &format!("{t}_ob")));
                        self.line(&format!("float4 {t}_m0 = {t}_T.SampleLevel({t}_S, {c0}, {t}_l0);"));
                        self.line(&format!("float4 {t}_m1 = {t}_T.SampleLevel({t}_S, {c1}, (float)({l1}));"));
                        self.line(&format!("float4 {t}_s1 = {t}_T.Sample({t}_S, {});", tail(coord.clone())));
                        // S# word 2: XY_MAG_FILTER [21:20], XY_MIN_FILTER [23:22], MIP_FILTER [27:26];
                        // word 0: MAX_ANISO_RATIO [11:9] – anisotropic only with an aniso bilinear (3)
                        // min / mag filter, and linear = bilinear or aniso bilinear (aniso point is
                        // point), as `desc::sampler_d3d12` decides. A level-0 SampleLevel filters with
                        // the mag filter, so mip 0 of a minified sample needs min = mag.
                        self.line(&format!(
                            "uint {t}_mag = (({w2}) >> 20) & 3u, {t}_min = (({w2}) >> 22) & 3u; bool {t}_pm = ((({w2}) >> 26) & 3u) == 2u && !(({t}_mag == 3u || {t}_min == 3u) && ((({w0}) >> 9) & 7u) != 0u) && ({t}_l0 >= 1.0f || ({t}_mag & 1u) == ({t}_min & 1u));"
                        ));
                        format!("({t}_pm ? lerp({t}_m0, {t}_m1, {t}_L - {t}_l0) : {t}_s1)")
                    }
                    _ => format!("{t}_T.Sample({t}_S, {})", tail(coord.clone())),
                }
            };
            if implicit_lod {
                self.line(&format!("uint4 {t}_r = ({t}_ok ? asuint({call}) : uint4(0u, 0u, 0u, 0u));"));
            } else {
                self.line(&format!("{t}_r = asuint({call}); }}"));
            }
            let n = if gather { 4 } else { comps.len() };
            let comps2 = comps.clone();
            let sel = move |k: usize| if gather { k as u64 } else { comps2[k] };
            write_result(self, &format!("{t}_r"), n, &sel, &f16);
            return Ok(());
        }

        if base == "get_lod" {
            if !ps {
                return Err("image_get_lod outside PS");
            }
            let coords: Vec<String> = (0..body as usize).map(|k| compf(self, i_body + k)).collect();
            let (ty, coord) = match dim {
                0 => ("Texture1D<float4>", coords[0].clone()),
                1 => ("Texture2D<float4>", format!("float2({}, {})", coords[0], coords[1])),
                2 => ("Texture3D<float4>", format!("float3({}, {}, {})", coords[0], coords[1], coords[2])),
                // a cube array's level of detail takes the direction only
                3 => ("TextureCubeArray<float4>", format!("cube_dir({}, {}, {})", coords[0], coords[1], coords[2])),
                4 => ("Texture1DArray<float4>", format!("float2({}, round({}))", coords[0], coords[1])),
                5 => ("Texture2DArray<float4>", format!("float3({}, {}, round({}))", coords[0], coords[1], coords[2])),
                _ => return Err("MIMG dim"),
            };
            let s3 = self.sreg(ssamp + 3);
            self.line(&format!("uint {t}_tw0 = select({t}_ok, {tw0}, 0u);"));
            self.line(&format!("{ty} {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({t}_tw0)];"));
            let sampler = self.sampler_ref(d.pc, false, &s3);
            self.line(&format!("SamplerState {t}_S = {sampler};"));
            self.line(&format!(
                "uint4 {t}_r = ({t}_ok ? asuint(float4({t}_T.CalculateLevelOfDetail({t}_S, {coord}), {t}_T.CalculateLevelOfDetailUnclamped({t}_S, {coord}), 0.0f, 0.0f)) : uint4(0u, 0u, 0u, 0u));"
            ));
            let comps2 = comps.clone();
            write_result(self, &format!("{t}_r"), comps.len(), &move |k| comps2[k], &f16);
            return Ok(());
        }

        if base == "get_resinfo" {
            let mipv = compu(self, 0);
            let (ty, call) = match dim {
                // RDNA2 gives 0 for the depth of a DIM without layers (1D, 2D, 2D MSAA)
                0 => ("Texture1D", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_n); {t}_h = 1u; {t}_d = 0u;")),
                1 => ("Texture2D", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_n); {t}_d = 0u;")),
                2 => ("Texture3D", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_d, {t}_n);")),
                // the hardware returns the layers (6 per cube), as for a 2D array
                3 => ("TextureCubeArray", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_d, {t}_n); {t}_d *= 6u;")),
                // RDNA gives a 1D array's layers in y (only GFX9, which binds it as a 2D array, in z)
                4 => ("Texture1DArray", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_n); {t}_d = {t}_h;")),
                5 => ("Texture2DArray", format!("{t}_T.GetDimensions({mipv}, {t}_w, {t}_h, {t}_d, {t}_n);")),
                _ => return Err("get_resinfo dim"),
            };
            self.line(&format!("uint4 {t}_r = uint4(0u, 0u, 0u, 0u);"));
            // a level past the last: RDNA2 gives 0 for every size and the level count. D3D12 asks
            // for the same, but an AMD driver (RDNA4) answers for a level it clamped
            let query = format!("{{ {ty}<float4> {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})]; uint {t}_w, {t}_h, {t}_d, {t}_n; {call} if ({mipv} >= {t}_n) {{ {t}_w = 0u; {t}_h = 0u; {t}_d = 0u; }} {t}_r = uint4({t}_w, {t}_h, {t}_d, {t}_n); }}");
            let query = if matches!(dim, 0 | 1) {
                // DIM 1D / 2D on a 2D MSAA (TYPE 14) or MSAA-array (TYPE 15) T#: RDNA2 gives
                // (width, height, 0, 1) (AnyPS5 docs/dev/debt/shader.md, gfx1036). The host view is
                // multisampled, so it is queried as one: a Texture1D / Texture2D handle on it leaves
                // the level count to the host (RADV: log2(samples) + 1).
                let ms = |ty: &str, extra: &str| {
                    format!("{{ {ty}<float4> {t}_M = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})]; uint {t}_w, {t}_h, {extra}{t}_s; {t}_M.GetDimensions({t}_w, {t}_h, {extra}{t}_s); {t}_r = uint4({t}_w, {t}_h, 0u, 1u); }}")
                };
                format!(
                    "if (({tw3} >> 28) == 14u) {} else if (({tw3} >> 28) == 15u) {} else {query}",
                    ms("Texture2DMS", ""),
                    ms("Texture2DMSArray", &format!("{t}_e, "))
                )
            } else {
                query
            };
            self.line(&format!("if (and({act}, {t}_ok)) {{ {query} }}"));
            let comps2 = comps.clone();
            write_result(self, &format!("{t}_r"), comps.len(), &move |k| comps2[k], &|e: &str| e.to_string());
            return Ok(());
        }

        // integer coordinates for load / store / atomics
        let ic: Vec<String> = (0..body as usize).map(|k| compu(self, i_body + k)).collect();
        let mip = i_extra.map(|i| compu(self, i)).unwrap_or("0u".into());
        let (rty, icoord, load_arg) = match dim {
            0 => ("1D", format!("int({})", ic[0]), format!("int2({}, {mip})", ic[0])),
            1 => ("2D", format!("int2({}, {})", ic[0], ic[1]), format!("int3({}, {}, {mip})", ic[0], ic[1])),
            2 => ("3D", format!("int3({}, {}, {})", ic[0], ic[1], ic[2]), format!("int4({}, {}, {}, {mip})", ic[0], ic[1], ic[2])),
            4 => ("1DArray", format!("int2({}, {})", ic[0], ic[1]), format!("int3({}, {}, {mip})", ic[0], ic[1])),
            5 | 3 => ("2DArray", format!("int3({}, {}, {})", ic[0], ic[1], ic[2]), format!("int4({}, {}, {}, {mip})", ic[0], ic[1], ic[2])),
            6 => ("2DMS", format!("int2({}, {})", ic[0], ic[1]), String::new()),
            _ => return Err("MIMG dim"),
        };
        if dim == 3 && base.starts_with("load") {
            return Err("image_load cube");
        }
        self.line(&format!("uint {t}_cls = img_cls(({tw1} >> 20) & 0x1FFu);"));
        if (base.starts_with("store") || base.starts_with("atomic_")) && self.img_writes.contains(&srsrc) {
            self.line(&format!("if ({t}_ok) ucl_iw{srsrc} = {tw0} + 1u;"));
        }
        let coherent_op = self.coherent_images && (f("GLC") == 1 || f("DLC") == 1);
        match base {
            "load" | "load_mip" => {
                self.line(&format!("uint4 {t}_r = uint4(0u, 0u, 0u, 0u);"));
                let ld = if dim == 6 { format!("{t}_T.Load({icoord}, {})", ic.get(2).cloned().unwrap_or("0u".into())) } else { format!("{t}_T.Load({load_arg})") };
                let tex = |vt: &str| format!("Texture{rty}<{vt}4> {t}_T = ResourceDescriptorHeap[NonUniformResourceIndex({tw0})];");
                let srv = format!(
                    "if ({t}_cls == 1u) {{ {} {t}_r = {ld}; }} else if ({t}_cls == 2u) {{ {} {t}_r = asuint({ld}); }} else {{ {} {t}_r = asuint({ld}); }}",
                    tex("uint"),
                    tex("int"),
                    tex("float")
                );
                // an image this invocation stored to (non-GLC) or any UAV image read with GLC/DLC
                // under `UCL_COHERENT_IMAGES=1`: through the UAV, which sees writes of the same
                // dispatch across lanes/workgroups (SRV-only T#s lack TSHARP_HAS_UAV_BIT and
                // fall back safely to the SRV). `image_load` only – a UAV view is one mip.
                let mut rw: Vec<String> = if base == "load" && dim != 6 { self.img_writes.iter().map(|s| format!("ucl_iw{s} == {tw0} + 1u")).collect() } else { Vec::new() };
                if coherent_op && base == "load" && dim != 6 {
                    rw.push(format!("(({tw1} & {:#X}u) != 0u)", crate::gpu::desc::TSHARP_HAS_UAV_BIT));
                }
                if rw.is_empty() {
                    self.line(&format!("if (and({act}, {t}_ok)) {{ {srv} }}"));
                } else {
                    let qual = if coherent_op { "globallycoherent " } else { "" };
                    let uav = |vt: &str| format!("{qual}RWTexture{rty}<{vt}4> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)];");
                    self.line(&format!("bool {t}_rw = {};", rw.join(" || ")));
                    self.line(&format!(
                        "if (and({act}, {t}_ok)) {{ if ({t}_rw) {{ if ({t}_cls == 1u) {{ {} {t}_r = {t}_U[{icoord}]; }} else if ({t}_cls == 2u) {{ {} {t}_r = asuint({t}_U[{icoord}]); }} else {{ {} {t}_r = asuint({t}_U[{icoord}]); }} }} else {{ {srv} }} }}",
                        uav("uint"),
                        uav("int"),
                        uav("float")
                    ));
                }
                let cls = format!("{t}_cls");
                let half = move |e: &str| format!("(({cls} == 0u) ? f32tof16(asfloat({e})) : ({e} & 0xFFFFu))");
                let comps2 = comps.clone();
                write_result(self, &format!("{t}_r"), comps.len(), &move |k| comps2[k], &half);
            }
            "store" | "store_mip" => {
                if base == "store_mip" {
                    return Err("image_store_mip");
                }
                let mut vals = Vec::new();
                for c in 0..4u64 {
                    vals.push(match comps.iter().position(|&x| x == c) {
                        Some(k) if d16 => {
                            let v = self.vreg(vdata + k as u64 / 2);
                            let hpart = format!("(({v} >> {}u) & 0xFFFFu)", 16 * (k % 2));
                            format!("(({t}_cls == 0u) ? asuint(f16tof32({hpart})) : (({t}_cls == 2u) ? (uint)(((int)({hpart} << 16)) >> 16) : {hpart}))")
                        }
                        Some(k) => self.vreg(vdata + k as u64),
                        None => "0u".into(),
                    });
                }
                let v4 = format!("uint4({})", vals.join(", "));
                let qual = if self.coherent_images && (coherent_op || self.global_uav_sync || self.coherent_image_load) { "globallycoherent " } else { "" };
                let uav = |vt: &str| format!("{qual}RWTexture{rty}<{vt}4> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)];");
                self.line(&format!(
                    "if (and({act}, {t}_ok)) {{ if ({t}_cls == 1u) {{ {} {t}_U[{icoord}] = {v4}; }} else if ({t}_cls == 2u) {{ {} {t}_U[{icoord}] = (int4){v4}; }} else {{ {} {t}_U[{icoord}] = asfloat({v4}); }} }}",
                    uav("uint"),
                    uav("int"),
                    uav("float")
                ));
            }
            _ if base.starts_with("atomic_") && matches!(&base[7..], "cmpswap" | "sub" | "inc" | "dec" | "fcmpswap" | "fmin" | "fmax") => {
                // the operations without an int view: on the uint texel (CAS loops where needed)
                let (v, cmp) = (self.vreg(vdata), self.vreg(vdata + 1));
                self.line(&format!("uint {t}_old = 0u;"));
                let body = rmw32(&base[7..], &At::Ref(format!("{t}_U[{icoord}]")), &v, &cmp, &format!("{t}_old"), &t).ok_or("image_atomic")?;
                let qual = if self.coherent_images { "globallycoherent " } else { "" };
                self.line(&format!("if (and({act}, {t}_ok)) {{ {qual}RWTexture{rty}<uint> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)]; {body} }}"));
                if f("GLC") == 1 {
                    self.line(&format!("if ({act}) {v} = {t}_old;"));
                }
            }
            _ if base.starts_with("atomic_") => {
                let op = match &base[7..] {
                    "add" => "InterlockedAdd",
                    "smin" | "umin" => "InterlockedMin",
                    "smax" | "umax" => "InterlockedMax",
                    "and" => "InterlockedAnd",
                    "or" => "InterlockedOr",
                    "xor" => "InterlockedXor",
                    "swap" => "InterlockedExchange",
                    _ => return Err("image_atomic"),
                };
                let signed = base.ends_with("smin") || base.ends_with("smax");
                let v = self.vreg(vdata);
                let vt = if signed { "int" } else { "uint" };
                let val = if signed { format!("(int){v}") } else { v.clone() };
                let qual = if self.coherent_images { "globallycoherent " } else { "" };
                self.line(&format!("{vt} {t}_old = 0;"));
                self.line(&format!("if (and({act}, {t}_ok)) {{ {qual}RWTexture{rty}<{vt}> {t}_U = ResourceDescriptorHeap[NonUniformResourceIndex({tw0} + 1u)]; {op}({t}_U[{icoord}], {val}, {t}_old); }}"));
                if f("GLC") == 1 {
                    self.line(&format!("if ({act}) {v} = (uint){t}_old;"));
                }
            }
            _ => return Err("MIMG"),
        }
        Ok(())
    }
}
