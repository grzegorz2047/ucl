use super::*;

/// v_fract_f32 at the edges, as RDNA computes it (x - floor(x) kept below 1.0): ±inf gives
/// NaN and a NaN stays NaN – a `min()` clamp returned 0.99999994 there on NVIDIA (HLSL min
/// returns its non-NaN operand); a tiny negative value rounds to the largest float below 1.
#[test]
fn gpu_fract_f32_edges() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[("V_FRACT_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None)]);
    let inputs = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -0.0, 1.5, -0.25, -(2f32.powi(-25)), 7.0];
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = inputs[l % inputs.len()].to_bits();
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        let (x, got) = (inputs[l % inputs.len()], f32::from_bits(r.vgpr[l][2]));
        if x.is_infinite() || x.is_nan() {
            assert!(got.is_nan(), "lane {l}: fract({x}) = {got}, want NaN");
        } else if x == -(2f32.powi(-25)) {
            assert_eq!(r.vgpr[l][2], 0x3F7F_FFFF, "lane {l}: fract({x}) below 1.0");
        } else {
            assert_eq!(got.to_bits(), (x - x.floor()).to_bits(), "lane {l}: fract({x})");
        }
    }
}

/// f64 compares with NaN operands, both the ordered ones and the negated ones that are true
/// when unordered, bit for bit against IEEE.
#[test]
fn gpu_f64_compares_with_nan() {
    for wave64 in gpu_waves() {
        f64_compares_with_nan(wave64);
    }
}

fn f64_compares_with_nan(wave64: bool) {
    const OPS: [&str; 8] = ["O", "U", "NEQ", "NLT", "NGE", "EQ", "LT", "LG"];
    let insts: Vec<(String, u64)> = OPS.iter().enumerate().map(|(i, op)| (format!("V_CMP_{op}_F64"), 20 + 2 * i as u64)).collect();
    let fields: Vec<[(&str, u64); 3]> = insts.iter().map(|(_, d)| [("VDST", *d), ("SRC0", V), ("SRC1", V + 2)]).collect();
    let list: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> =
        insts.iter().zip(&fields).map(|((n, _), f)| (n.as_str(), "ENC_VOP3", &f[..], None)).collect();
    let p = prog(&list);
    let nan = f64::from_bits(0x7FF8_0000_0000_1234);
    let pairs = [(1.0, 1.0), (nan, 1.0), (2.0, nan), (-0.0, 0.0), (f64::INFINITY, f64::INFINITY), (nan, nan), (1.0, 2.0)];
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (a, b): (f64, f64) = pairs[l % pairs.len()];
        (r[0], r[1], r[2], r[3]) = (a.to_bits() as u32, (a.to_bits() >> 32) as u32, b.to_bits() as u32, (b.to_bits() >> 32) as u32);
    }
    let (r, lanes) = run_wave(&p, &st, wave64);
    let mut bad = Vec::new();
    for (i, op) in OPS.iter().enumerate() {
        let mask = r.sgpr[20 + 2 * i] as u64 | (r.sgpr[21 + 2 * i] as u64) << 32;
        for l in 0..lanes {
            let (a, b) = pairs[l % pairs.len()];
            let want = match *op {
                "O" => !a.is_nan() && !b.is_nan(),
                "U" => a.is_nan() || b.is_nan(),
                "NEQ" => !(a == b),
                "NLT" => !(a < b),
                "NGE" => !(a >= b),
                "EQ" => a == b,
                "LT" => a < b,
                _ => a < b || a > b,
            };
            if (mask >> l & 1 == 1) != want {
                bad.push(format!("v_cmp_{}_f64({a:e}, {b:e}) = {}, want {want}", op.to_lowercase(), !want));
            }
        }
    }
    bad.sort();
    bad.dedup();
    assert!(bad.is_empty(), "wave{lanes}:\n{}", bad.join("\n"));
}

/// Every f32 compare with NaN operands against IEEE. Before the explicit NaN tests, lt, ge
/// and lg came back true and nlg false for a NaN operand on an AMD RX 7900 XTX. The driver
/// gave lt the result of the nge before it, as `float_compare` describes.
#[test]
fn gpu_f32_compares_with_nan() {
    for wave64 in gpu_waves() {
        f32_compares_with_nan(wave64);
    }
}

fn f32_compares_with_nan(wave64: bool) {
    const OPS: [&str; 12] = ["O", "U", "NEQ", "NLT", "NGE", "EQ", "LT", "LG", "LE", "GT", "GE", "NLG"];
    let insts: Vec<(String, u64)> = OPS.iter().enumerate().map(|(i, op)| (format!("V_CMP_{op}_F32"), 20 + 2 * i as u64)).collect();
    let fields: Vec<[(&str, u64); 3]> = insts.iter().map(|(_, d)| [("VDST", *d), ("SRC0", V), ("SRC1", V + 1)]).collect();
    let list: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> =
        insts.iter().zip(&fields).map(|((n, _), f)| (n.as_str(), "ENC_VOP3", &f[..], None)).collect();
    let p = prog(&list);
    let nan = f32::from_bits(0x7FC0_1234);
    let pairs = [(1.0f32, 1.0f32), (nan, 1.0), (2.0, nan), (-0.0, 0.0), (f32::INFINITY, f32::INFINITY), (nan, nan), (1.0, 2.0)];
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (a, b) = pairs[l % pairs.len()];
        (r[0], r[1]) = (a.to_bits(), b.to_bits());
    }
    let (r, lanes) = run_wave(&p, &st, wave64);
    let mut bad = Vec::new();
    for (i, op) in OPS.iter().enumerate() {
        let mask = r.sgpr[20 + 2 * i] as u64 | (r.sgpr[21 + 2 * i] as u64) << 32;
        for l in 0..lanes {
            let (a, b) = pairs[l % pairs.len()];
            let want = match *op {
                "O" => !a.is_nan() && !b.is_nan(),
                "U" => a.is_nan() || b.is_nan(),
                "NEQ" => !(a == b),
                "NLT" => !(a < b),
                "NGE" => !(a >= b),
                "EQ" => a == b,
                "LT" => a < b,
                "LG" => a < b || a > b,
                "LE" => a <= b,
                "GT" => a > b,
                "GE" => a >= b,
                _ => !(a < b || a > b),
            };
            if (mask >> l & 1 == 1) != want {
                bad.push(format!("v_cmp_{}_f32({a:e}, {b:e}) = {}, want {want}", op.to_lowercase(), !want));
            }
        }
    }
    bad.sort();
    bad.dedup();
    assert!(bad.is_empty(), "wave{lanes}:\n{}", bad.join("\n"));
}

/// xorshift64, the fixed-seed generator of the randomized GPU tests
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

/// A random f64 weighted towards the edges: specials, any bit pattern, values next to
/// integers up to 2^64, denormals, magnitudes around 2^±65, small values on 1/8 steps.
fn rand_f64(r: &mut Rng) -> f64 {
    const SPECIAL: [u64; 12] = [0, 1 << 63, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000, 0x7FF8_0000_0000_0000,
        0x7FF0_0000_0000_0001, 0xFFF8_0000_0000_1234, 1, 0x000F_FFFF_FFFF_FFFF, 0x7FEF_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000, 0x8000_0000_0000_0001];
    match r.below(6) {
        0 => f64::from_bits(SPECIAL[r.below(12) as usize]),
        1 => f64::from_bits(r.next()),                                        // any bits
        2 => { // near an integer of any size up to 2^64
            let k = (r.next() >> r.below(64)) as f64;
            let d = [0.0, 0.5, -0.5, 0.25, 1e-9, -1e-9, 0.9999999999][r.below(7) as usize];
            let v = k + d;
            if r.below(2) == 0 { -v } else { v }
        }
        3 => f64::from_bits(r.next() & 0x800F_FFFF_FFFF_FFFF),                 // denormal
        4 => { let e = 1023 + r.below(130) - 65; f64::from_bits((e << 52) | (r.next() & 0x800F_FFFF_FFFF_FFFF)) } // |x| around 2^±65
        _ => (r.below(2000) as f64 - 1000.0) / 8.0,                           // small values on 1/8 steps
    }
}

/// 2^e for a normal e
fn p2f(e: i32) -> f64 { f64::from_bits(((e + 1023) as u64) << 52) }

/// x · 2^n on the CPU with a single rounding, since each step but the last is exact. None when
/// that is not possible.
fn ldexp_ref(x: f64, n: i32) -> Option<f64> {
    if x.is_nan() || x.is_infinite() || x == 0.0 { return Some(x); }
    if n > 4000 { return Some(f64::INFINITY.copysign(x)); }
    if n < -4000 { return Some(x * 0.0); }
    if (-1022..=1023).contains(&n) { return Some(x * p2f(n)); }
    if n > 1023 && n <= 2046 { return Some((x * p2f(1023)) * p2f(n - 1023)); }
    if (-2044..-1022).contains(&n) && (1.0..2.0).contains(&x.abs()) { return Some((x * p2f(-1022)) * p2f(n + 1022)); }
    None
}

/// The f64 math against the CPU on random inputs, one wave per dispatch in 50 dispatches, or
/// n dispatches with UCL_FUZZ_ITERS=n, as wave64 and as wave32. floor, ceil, trunc, fract and the i32 and u32
/// conversions must match bit for bit, and so must ldexp wherever the CPU can compute it with
/// one rounding. sqrt must be within 1 ulp and rsq within 2.
#[test]
fn gpu_f64_math_random() {
    for wave64 in gpu_waves() {
        f64_math_random(wave64);
    }
}

fn f64_math_random(wave64: bool) {
    let iters: usize = std::env::var("UCL_FUZZ_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(50);
    let p = prog(&[
        ("V_FLOOR_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)], None),
        ("V_CEIL_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
        ("V_TRUNC_F64", "ENC_VOP1", &[("VDST", 6), ("SRC0", V)], None),
        ("V_FRACT_F64", "ENC_VOP1", &[("VDST", 8), ("SRC0", V)], None),
        ("V_CVT_I32_F64", "ENC_VOP1", &[("VDST", 10), ("SRC0", V)], None),
        ("V_CVT_U32_F64", "ENC_VOP1", &[("VDST", 11), ("SRC0", V)], None),
        ("V_SQRT_F64", "ENC_VOP1", &[("VDST", 12), ("SRC0", V)], None),
        ("V_RSQ_F64", "ENC_VOP1", &[("VDST", 14), ("SRC0", V)], None),
        ("V_LDEXP_F64", "ENC_VOP3", &[("VDST", 16), ("SRC0", V), ("SRC1", V + 20)], None),
        ("V_TRUNC_F64", "ENC_VOP3", &[("VDST", 22), ("SRC0", V), ("NEG", 1)], None),
        ("V_FLOOR_F64", "ENC_VOP3", &[("VDST", 24), ("SRC0", V), ("ABS", 1)], None),
    ]);
    let (dxil, mem) = kernel_wave(&p, wave64);
    let lanes = if wave64 { 64 } else { 32 };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let same = |g: f64, w: f64| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
    let ulps = |g: f64, w: f64| -> u64 {
        if same(g, w) { 0 } else if g.is_nan() || w.is_nan() || g.is_sign_negative() != w.is_sign_negative() { u64::MAX } else { g.to_bits().abs_diff(w.to_bits()) }
    };
    let (mut checked, mut ldexp_checked, mut sqrt_exact, mut sqrt_1ulp, mut rsq_hist) = (0usize, 0usize, 0usize, 0usize, [0usize; 4]);
    let mut bad: Vec<String> = Vec::new();
    for _ in 0..iters {
        let mut st = KernelState::default();
        let mut xs = Vec::new();
        for r in st.vgpr.iter_mut() {
            let x = rand_f64(&mut rng);
            let n: i32 = match rng.below(5) {
                0 => rng.below(2047) as i32 - 1023,
                1 => rng.below(1025) as i32 + 1023,
                2 => -(rng.below(1023) as i32) - 1022,
                3 => rng.next() as i32,
                _ => rng.below(120) as i32 - 60,
            };
            (r[0], r[1], r[20]) = (x.to_bits() as u32, (x.to_bits() >> 32) as u32, n as u32);
            xs.push((x, n));
        }
        let r = runner::run(&dxil, &st, &mem).unwrap();
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            let (x, n) = xs[l];
            checked += 1;
            let fract = if x.is_finite() { (x - x.floor()).min(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF)) } else { f64::NAN };
            for (name, g, w) in [("floor", pair(v, 2), x.floor()), ("ceil", pair(v, 4), x.ceil()), ("trunc", pair(v, 6), x.trunc()),
                                 ("fract", pair(v, 8), fract), ("trunc(-x)", pair(v, 22), (-x).trunc()), ("floor(|x|)", pair(v, 24), x.abs().floor())] {
                if !same(g, w) {
                    bad.push(format!("{name}({x:e} / {:#018x}) = {g:e}, want {w:e}", x.to_bits()));
                }
            }
            if v[10] as i32 != x as i32 { bad.push(format!("cvt_i32({x:e}) = {}, want {}", v[10] as i32, x as i32)); }
            if v[11] != x as u32 { bad.push(format!("cvt_u32({x:e}) = {}, want {}", v[11], x as u32)); }
            let (gs, ws) = (pair(v, 12), x.sqrt());
            match ulps(gs, ws) { 0 => sqrt_exact += 1, 1 => sqrt_1ulp += 1, _ => bad.push(format!("sqrt({x:e} / {:#018x}) = {gs:e}, want {ws:e}", x.to_bits())) }
            let u = ulps(pair(v, 14), 1.0 / x.sqrt());
            if u <= 2 { rsq_hist[u as usize] += 1 } else { rsq_hist[3] += 1; bad.push(format!("rsq({x:e}) = {:e}, want {:e}", pair(v, 14), 1.0 / x.sqrt())) }
            if let Some(w) = ldexp_ref(x, n) {
                ldexp_checked += 1;
                if !same(pair(v, 16), w) { bad.push(format!("ldexp({x:e} / {:#018x}, {n}) = {:e}, want {w:e}", x.to_bits(), pair(v, 16))); }
            }
        }
    }
    println!("wave{lanes}: lanes {checked}, ldexp checked {ldexp_checked}, sqrt exact {sqrt_exact} / 1 ulp {sqrt_1ulp}, rsq ulps 0/1/2/>2 {rsq_hist:?}");
    bad.sort(); bad.dedup();
    println!("{} distinct failures", bad.len());
    for b in bad.iter().take(40) { println!("  {b}"); }
    assert!(bad.is_empty());
}

fn f16_to_f64(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1F;
    let m = (h & 0x3FF) as f64;
    match e {
        0 => s * m * (2.0f64).powi(-24),
        31 => if m == 0.0 { s * f64::INFINITY } else { f64::NAN },
        _ => s * (1.0 + m / 1024.0) * (2.0f64).powi(e as i32 - 15),
    }
}

/// All 16 float compares of f32, f64 and f16 and v_cmpx_lt against the CPU on random operand
/// pairs, a quarter of them equal. The VOP3 forms write SGPR pairs and the VOPC forms VCC.
/// One wave of pairs per dispatch in 50 dispatches, or n dispatches with UCL_FUZZ_ITERS=n,
/// as wave64 and as wave32. An f32
/// result that only matches with f32 denormals flushed to zero is counted and does not fail
/// the test. That comes from the shader's denormal mode, not from the compare.
#[test]
fn gpu_float_compares_random() {
    for wave64 in gpu_waves() {
        float_compares_random(wave64);
    }
}

fn float_compares_random(wave64: bool) {
    let iters: usize = std::env::var("UCL_FUZZ_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(50);
    const OPS: [&str; 16] = ["F", "LT", "EQ", "LE", "GT", "LG", "GE", "O", "U", "NGE", "NLG", "NGT", "NLE", "NEQ", "NLT", "TRU"];
    let want_of = |op: &str, a: f64, b: f64| match op {
        "F" => false, "LT" => a < b, "EQ" => a == b, "LE" => a <= b, "GT" => a > b, "LG" => a < b || a > b, "GE" => a >= b,
        "O" => !a.is_nan() && !b.is_nan(), "U" => a.is_nan() || b.is_nan(), "NGE" => !(a >= b), "NLG" => !(a < b || a > b),
        "NGT" => !(a > b), "NLE" => !(a <= b), "NEQ" => !(a == b), "NLT" => !(a < b), _ => true,
    };
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut total_bad = 0usize;
    for ty in ["F32", "F64", "F16"] {
        let (s0, s1) = if ty == "F64" { (V + 2, 4u64) } else { (V, 1u64) };
        let names: Vec<String> = OPS.iter().map(|o| format!("V_CMP_{o}_{ty}")).collect();
        let f3: Vec<[(&str, u64); 3]> = (0..16).map(|i| [("VDST", 20 + 2 * i as u64), ("SRC0", s0), ("SRC1", V + s1)]).collect();
        let fc: Vec<[(&str, u64); 2]> = (0..16).map(|_| [("SRC0", s0), ("VSRC1", s1)]).collect();
        let fm: Vec<[(&str, u64); 2]> = (0..16).map(|i| [("SDST", 60 + 2 * i as u64), ("SSRC0", 106)]).collect();
        let cmpx = format!("V_CMPX_LT_{ty}");
        let fx = [("SRC0", s0), ("VSRC1", s1)];
        let mut list: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = Vec::new();
        for i in 0..16 { list.push((names[i].as_str(), "ENC_VOP3", &f3[i][..], None)); }
        for i in 0..16 { list.push((names[i].as_str(), "ENC_VOPC", &fc[i][..], None)); list.push(("S_MOV_B64", "ENC_SOP1", &fm[i][..], None)); }
        list.push((cmpx.as_str(), "ENC_VOPC", &fx[..], None));
        let p = prog(&list);
        let (dxil, mem) = kernel_wave(&p, wave64);
        let n = if wave64 { 64 } else { 32 };
        let mut bad: Vec<String> = Vec::new();
        let mut lanes = 0usize;
        let mut denorm = 0usize;
        for _ in 0..iters {
            let mut st = KernelState::default();
            let mut ab = Vec::new();
            for r in st.vgpr.iter_mut() {
                let (a, b) = match ty {
                    "F64" => {
                        let a = rand_f64(&mut rng);
                        let b = if rng.below(4) == 0 { a } else { rand_f64(&mut rng) };
                        (r[2], r[3], r[4], r[5]) = (a.to_bits() as u32, (a.to_bits() >> 32) as u32, b.to_bits() as u32, (b.to_bits() >> 32) as u32);
                        (a, b)
                    }
                    "F32" => {
                        let g = |rng: &mut Rng| -> f32 { match rng.below(3) { 0 => rand_f64(rng) as f32, 1 => f32::from_bits(rng.next() as u32),
                            _ => f32::from_bits([0u32, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x7F80_0001, 0xFFC1_2345, 1][rng.below(8) as usize]) } };
                        let a = g(&mut rng);
                        let b = if rng.below(4) == 0 { a } else { g(&mut rng) };
                        (r[0], r[1]) = (a.to_bits(), b.to_bits());
                        (a as f64, b as f64)
                    }
                    _ => {
                        let g = |rng: &mut Rng| -> u16 { if rng.below(3) == 0 { [0u16, 0x8000, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFE12, 1, 0x3C00][rng.below(9) as usize] } else { rng.next() as u16 } };
                        let a = g(&mut rng);
                        let b = if rng.below(4) == 0 { a } else { g(&mut rng) };
                        // the high halves hold junk: compares read the low half
                        (r[0], r[1]) = (a as u32 | (rng.next() as u32) << 16, b as u32 | (rng.next() as u32) << 16);
                        (f16_to_f64(a), f16_to_f64(b))
                    }
                };
                ab.push((a, b));
            }
            let r = runner::run(&dxil, &st, &mem).unwrap();
            ab.truncate(n);
            lanes += n;
            for (i, op) in OPS.iter().enumerate() {
                let m3 = r.sgpr[20 + 2 * i] as u64 | (r.sgpr[21 + 2 * i] as u64) << 32;
                let mc = r.sgpr[60 + 2 * i] as u64 | (r.sgpr[61 + 2 * i] as u64) << 32;
                for (l, &(a, b)) in ab.iter().enumerate() {
                    let w = want_of(op, a, b);
                    let ftz = |x: f64| if ty == "F32" && x != 0.0 && x.abs() < f32::MIN_POSITIVE as f64 { 0.0f64.copysign(x) } else { x };
                    let wz = want_of(op, ftz(a), ftz(b));
                    for (enc, m) in [("VOP3", m3), ("VOPC", mc)] {
                        let g = m >> l & 1 == 1;
                        if g != w && g != wz { bad.push(format!("{ty} {enc} {op}({a:e}, {b:e}) = {g}")); } else if g != w { denorm += 1; }
                    }
                }
            }
            let ex = r.sgpr[126] as u64 | (r.sgpr[127] as u64) << 32;
            for (l, &(a, b)) in ab.iter().enumerate() {
                let ftz = |x: f64| if ty == "F32" && x != 0.0 && x.abs() < f32::MIN_POSITIVE as f64 { 0.0f64.copysign(x) } else { x };
                let g = ex >> l & 1 == 1;
                if g != (a < b) && g != (ftz(a) < ftz(b)) { bad.push(format!("{ty} CMPX LT({a:e}, {b:e}) = {g}")); } else if g != (a < b) { denorm += 1; }
            }
        }
        bad.sort(); bad.dedup();
        println!("wave{n} {ty}: {lanes} lanes x 33 compares, {} distinct failures, {denorm} results that match only a flush of f32 denormals", bad.len());
        for b in bad.iter().take(15) { println!("  {b}"); }
        total_bad += bad.len();
    }
    assert_eq!(total_bad, 0);
}

/// image_gather4h(_pck) / image_gather8h_pck read a row of texels: not translated as a 2x2 Gather.
#[test]
fn image_gather4h_is_unsupported() {
    for name in ["IMAGE_GATHER4H", "IMAGE_GATHER4H_PCK", "IMAGE_GATHER8H_PCK"] {
        let code = prog(&[(name, "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)], None)]);
        let t = translate(&code, &Options::default()).unwrap();
        assert!(!t.complete(), "{name}\n{}", t.hlsl);
        let key = format!("{}: image_gather4h", name.to_ascii_lowercase());
        assert!(t.unsupported_why.contains_key(&key), "{name}: {:?}", t.unsupported_why);
    }
}

#[test]
fn round_mode_classification_and_lowering() {
    let opt = Options { wave64: false, hw_wave: 32, ..Options::default() };

    // Default RNE (0x0): exact NOOP even when f16/f64 ops are present.
    let def = prog(&[
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0x0)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_ADD_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 4), ("SRC1", V + 6)], None),
    ]);
    let t = translate(&def, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(!t.hlsl.contains("ucl_fp16_rm"));
    assert_eq!(t.ignored.get("s_round_mode"), Some(&1));

    // Retail graphics pattern (`s_round_mode 0xC`: f32=RNE, f16/f64=RTZ) with no f16/f64 ops:
    // exact NOOP, zero HLSL overhead.
    let f32_only = prog(&[
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0xC)], None),
        ("V_ADD_F32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V), ("VSRC1", 2)], None),
    ]);
    let t = translate(&f32_only, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(!t.hlsl.contains("ucl_fp16_rm"));
    assert_eq!(t.ignored.get("s_round_mode"), Some(&1));

    // `s_round_mode 0xC` with f16 ops: emits `ucl_fp16_rm` and routes f16 rounding through `f32_to_f16_rm`.
    let f16_rtz = prog(&[
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0xC)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
    ]);
    let t = translate(&f16_rtz, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(t.hlsl.contains("static uint ucl_fp16_rm = 0u;"));
    assert!(t.hlsl.contains("ucl_fp16_rm = 3u;"));
    assert!(t.hlsl.contains("f32_to_f16_rm("));

    // Non-default f64 round mode: rejected instead of silently running RNE.
    let f64_rtz = prog(&[
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0xC)], None),
        ("V_ADD_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 4), ("SRC1", V + 6)], None),
    ]);
    let t = translate(&f64_rtz, &opt).unwrap();
    assert!(!t.complete());
    assert!(t.unsupported_why.contains_key("s_round_mode: non-default f64 round mode"), "{:?}", t.unsupported_why);

    // Non-default f32 round mode: rejected.
    for sp in [1u64, 2, 3] {
        let f32_rm = prog(&[
            ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", sp)], None),
            ("V_ADD_F32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V), ("VSRC1", 2)], None),
        ]);
        let t = translate(&f32_rm, &opt).unwrap();
        assert!(!t.complete(), "sp={sp}");
        assert!(t.unsupported_why.contains_key("s_round_mode: non-default f32 round mode"), "{:?}", t.unsupported_why);
    }

    // `s_setreg_imm32_b32`: full MODE[3:0] write, partial bit writes, non-MODE & denorm-bit NOOPs, rejections.
    let setreg_partial = prog(&[
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 1))], Some(1)),
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 3, 1))], Some(1)),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
    ]);
    let t = translate(&setreg_partial, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(t.hlsl.contains("ucl_fp16_rm = (ucl_fp16_rm & 2u) | 1u;"), "{}", t.hlsl);
    assert!(t.hlsl.contains("ucl_fp16_rm = (ucl_fp16_rm & 1u) | 2u;"), "{}", t.hlsl);

    let setreg_f32_bad = prog(&[
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 0, 4))], Some(0x1)),
    ]);
    let t = translate(&setreg_f32_bad, &opt).unwrap();
    assert!(!t.complete());
    assert!(t.unsupported_why.contains_key("s_setreg_imm32_b32: non-default f32 round mode"), "{:?}", t.unsupported_why);

    let setreg_f64_bad = prog(&[
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 2))], Some(0x3)),
        ("V_MUL_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 4), ("SRC1", V + 6)], None),
    ]);
    let t = translate(&setreg_f64_bad, &opt).unwrap();
    assert!(!t.complete());
    assert!(t.unsupported_why.contains_key("s_setreg_imm32_b32: non-default f64 round mode"), "{:?}", t.unsupported_why);

    let setreg_noop = prog(&[
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(20, 0, 32))], Some(0x1234_5678)), // flat scratch
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 4, 4))], Some(0xF)),           // MODE denorm bits
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
    ]);
    let t = translate(&setreg_noop, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(!t.hlsl.contains("ucl_fp16_rm"));
    assert_eq!(t.ignored.get("s_setreg_imm32_b32"), Some(&2));

    // `s_setreg_b32`: dynamic SGPR write to MODE[3:2] with f16 ops succeeds; f32/f64 rejected.
    let setreg_dyn = prog(&[
        ("S_SETREG_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 2)), ("SDST", 0)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
    ]);
    let t = translate(&setreg_dyn, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(t.hlsl.contains("ucl_fp16_rm = (s0 & 3u);"), "{}", t.hlsl);

    let setreg_dyn_f32 = prog(&[
        ("S_SETREG_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 0, 2)), ("SDST", 0)], None),
    ]);
    let t = translate(&setreg_dyn_f32, &opt).unwrap();
    assert!(!t.complete());
    assert!(t.unsupported_why.contains_key("s_setreg_b32: dynamic f32 round mode"), "{:?}", t.unsupported_why);

    let setreg_dyn_f64 = prog(&[
        ("S_SETREG_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 2)), ("SDST", 0)], None),
        ("V_ADD_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 4), ("SRC1", V + 6)], None),
    ]);
    let t = translate(&setreg_dyn_f64, &opt).unwrap();
    assert!(!t.complete());
    assert!(t.unsupported_why.contains_key("s_setreg_b32: dynamic f64 round mode"), "{:?}", t.unsupported_why);

    // Straight-line pre-scan stops at `s_endpgm`: unreachable trailing f64 op does not break `s_round_mode 0xC`.
    let mut trailing = prog(&[("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0xC)], None)]);
    trailing.extend(encode("V_ADD_F64", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 4), ("SRC1", V + 6)], None).unwrap());
    let t = translate(&trailing, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
}

#[test]
fn gpu_nonfused_mad_and_mac_prevent_fma_contraction() {
    if !gpu_ready() {
        return;
    }
    // Two golden vectors where fused FMA and non-fused multiply-then-add disagree:
    //   lane 0 (overflow):     a = f32::MAX, b = 1 + 2^-23, c = -f32::MAX
    //     non-fused -> +inf (0x7F800000), fused -> 0x73FFFFFF
    //   lane 1 (cancellation): a = 1 + 2^-23, b = 1 + 2^-23, c = -(1 + 2^-22)
    //     non-fused -> +0.0 (0x00000000), fused -> 2^-46 (0x28800000)
    let code = prog(&[
        ("V_MAC_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", V + 0), ("VSRC1", 1)], None),
        ("V_MAC_F32", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 0), ("SRC1", V + 1)], None),
        ("V_MAD_F32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 0), ("SRC1", V + 1), ("SRC2", V + 2)], None),
        ("V_MADMK_F32", "ENC_VOP2", &[("VDST", 13), ("SRC0", V + 0), ("VSRC1", 2)], Some(0x3F80_0001)),
        ("V_MADAK_F32", "ENC_VOP2", &[("VDST", 14), ("SRC0", V + 0), ("VSRC1", 1)], Some(0xFF7F_FFFF)),
        ("V_MADAK_F32", "ENC_VOP2", &[("VDST", 15), ("SRC0", V + 0), ("VSRC1", 1)], Some(0xBF80_0002)),
        // Fused control on the exact same inputs proves the backend has hardware FMA and `precise` mattered.
        ("V_FMA_F32", "ENC_VOP3", &[("VDST", 16), ("SRC0", V + 0), ("SRC1", V + 1), ("SRC2", V + 2)], None),
    ]);
    let opt = Options { wave64: false, hw_wave: 32, ..Options::default() };
    let t = translate(&code, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let dxil = direct_or(&code, &opt, super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());

    let mut st = KernelState::default();
    st.sgpr[127] = 0;
    let vectors = [
        (0x7F7F_FFFFu32, 0x3F80_0001u32, 0xFF7F_FFFFu32), // overflow
        (0x3F80_0001u32, 0x3F80_0001u32, 0xBF80_0002u32), // cancellation
    ];
    for (l, &(a, b, c)) in vectors.iter().enumerate() {
        st.vgpr[l][0] = a;
        st.vgpr[l][1] = b;
        st.vgpr[l][2] = c;
        st.vgpr[l][10] = c;
        st.vgpr[l][11] = c;
    }
    let r = runner::run(&dxil, &st, &[]).unwrap();

    let v0 = &r.vgpr[0];
    assert_eq!(v0[10], 0x7F80_0000, "v_mac_f32 (VOP2) overflow must not fuse");
    assert_eq!(v0[11], 0x7F80_0000, "v_mac_f32 (VOP3) overflow must not fuse");
    assert_eq!(v0[12], 0x7F80_0000, "v_mad_f32 overflow must not fuse");
    assert_eq!(v0[13], 0x7F80_0000, "v_madmk_f32 overflow must not fuse");
    assert_eq!(v0[14], 0x7F80_0000, "v_madak_f32 overflow must not fuse");
    assert_eq!(v0[16], 0x73FF_FFFF, "v_fma_f32 overflow control should stay fused");

    let v1 = &r.vgpr[1];
    assert_eq!(v1[10], 0x0000_0000, "v_mac_f32 (VOP2) cancellation must not fuse");
    assert_eq!(v1[11], 0x0000_0000, "v_mac_f32 (VOP3) cancellation must not fuse");
    assert_eq!(v1[12], 0x0000_0000, "v_mad_f32 cancellation must not fuse");
    assert_eq!(v1[13], 0x0000_0000, "v_madmk_f32 cancellation must not fuse");
    assert_eq!(v1[15], 0x0000_0000, "v_madak_f32 cancellation must not fuse");
    assert_eq!(v1[16], 0x2880_0000, "v_fma_f32 cancellation control should stay fused");
}

#[test]
fn gpu_f16_defaults_to_round_to_nearest_even() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V)], None),
        ("V_MUL_F16", "ENC_VOP2", &[("VDST", 11), ("SRC0", V + 1), ("VSRC1", 2)], None),
        ("V_PK_MUL_F16", "ENC_VOP3P", &[("VDST", 12), ("SRC0", V + 1), ("SRC1", V + 2), ("OP_SEL_HI", 3)], None),
    ]);
    let opt = Options { wave64: false, hw_wave: 32, ..Options::default() };
    let t = translate(&code, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap();

    let cases: [(f32, u16); 7] = [
        (f32::from_bits(3075.0f32.to_bits() - 1), 0x6A01),
        (3075.0, 0x6A02),
        (f32::from_bits(3075.0f32.to_bits() + 1), 0x6A02),
        (3081.0, 0x6A04),
        (-3075.0, 0xEA02),
        (65520.0, 0x7C00),
        (f32::from_bits(0x3300_0001), 0x0001),
    ];
    let mut st = KernelState::default();
    st.sgpr[127] = 0;
    for (lane, &(value, _)) in cases.iter().enumerate() {
        st.vgpr[lane][0] = value.to_bits();
    }
    // 3072 * (1 + 2^-10) is the exact binary16 midpoint 3075.
    st.vgpr[0][1] = 0xEA00_6A00;
    st.vgpr[0][2] = 0x3C01_3C01;

    let r = runner::run(&dxil, &st, &[]).unwrap();
    let actual: [u16; 7] = std::array::from_fn(|lane| r.vgpr[lane][10] as u16);
    let expected = cases.map(|(_, bits)| bits);
    let product = r.vgpr[0][11] as u16;
    let packed = r.vgpr[0][12];
    assert_eq!(
        (actual, product, packed),
        (expected, 0x6A02, 0xEA02_6A02),
        "conversion {actual:04x?}, multiplication {product:04x}, packed multiplication {packed:08x}",
    );
}

#[test]
fn gpu_s_round_mode_controls_f16_rounding_across_modes() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        // Default RNE (0) -> v10 (v_cvt_f16_f32), v20 (v_mul_f16), v21 (v_pk_mul_f16), v22 (v_fma_mixlo_f16)
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 0)], None),
        ("V_MUL_F16", "ENC_VOP2", &[("VDST", 20), ("SRC0", V + 1), ("VSRC1", 2)], None),
        ("V_PK_MUL_F16", "ENC_VOP3P", &[("VDST", 21), ("SRC0", V + 1), ("SRC1", V + 2), ("OP_SEL_HI", 3)], None),
        ("V_FMA_MIXLO_F16", "ENC_VOP3P", &[("VDST", 22), ("SRC0", V + 0), ("SRC1", 242), ("SRC2", 128)], None),
        // Switch to RTZ (3) via S_ROUND_MODE 0xC -> v11, v23, v24, v25
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0xC)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 11), ("SRC0", V + 0)], None),
        ("V_MUL_F16", "ENC_VOP2", &[("VDST", 23), ("SRC0", V + 1), ("VSRC1", 2)], None),
        ("V_PK_MUL_F16", "ENC_VOP3P", &[("VDST", 24), ("SRC0", V + 1), ("SRC1", V + 2), ("OP_SEL_HI", 3)], None),
        ("V_FMA_MIXLO_F16", "ENC_VOP3P", &[("VDST", 25), ("SRC0", V + 0), ("SRC1", 242), ("SRC2", 128)], None),
        // Switch to +inf (1) via S_ROUND_MODE 0x4 -> v12
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0x4)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 12), ("SRC0", V + 0)], None),
        // Switch to -inf (2) via S_ROUND_MODE 0x8 -> v13
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0x8)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 13), ("SRC0", V + 0)], None),
        // Switch back to RNE (0) via S_ROUND_MODE 0x0 -> v14
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0x0)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 14), ("SRC0", V + 0)], None),
        // Switch to RTZ (3) via S_SETREG_IMM32_B32, then clear bit 0 -> -inf (2) -> v15
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 2))], Some(3)),
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 1))], Some(0)),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 15), ("SRC0", V + 0)], None),
        // Switch dynamically via S_SETREG_B32 from s0 (= 1 -> +inf) -> v16
        ("S_SETREG_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 2)), ("SDST", 0)], None),
        ("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 16), ("SRC0", V + 0)], None),
    ]);
    let opt = Options { wave64: false, hw_wave: 32, ..Options::default() };
    let t = translate(&code, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let dxil = direct_or(&code, &opt, super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());

    // (f32 bits, RNE, RTZ, +inf, -inf)
    let cases: &[(u32, u16, u16, u16, u16)] = &[
        (0x3F80_0800, 0x3C00, 0x3C00, 0x3C01, 0x3C00), // +(1 + 2^-12)
        (0xBF80_0800, 0xBC00, 0xBC00, 0xBC00, 0xBC01), // -(1 + 2^-12)
        (0x3F80_1000, 0x3C00, 0x3C00, 0x3C01, 0x3C00), // +(1 + 2^-11): tie to even (0x3C00)
        (0x3F80_3000, 0x3C02, 0x3C01, 0x3C02, 0x3C01), // +(1 + 3*2^-11): tie to odd -> rounds up to 0x3C02
        (0xBF80_3000, 0xBC02, 0xBC01, 0xBC01, 0xBC02), // -(1 + 3*2^-11)
        (0x477F_E040, 0x7BFF, 0x7BFF, 0x7C00, 0x7BFF), // +65504.5
        (0xC77F_E040, 0xFBFF, 0xFBFF, 0xFBFF, 0xFC00), // -65504.5
        (0x477F_F000, 0x7C00, 0x7BFF, 0x7C00, 0x7BFF), // +65520.0 (tie to +inf)
        (0xC77F_F000, 0xFC00, 0xFBFF, 0xFBFF, 0xFC00), // -65520.0 (tie to -inf)
        (0x4788_B800, 0x7C00, 0x7BFF, 0x7C00, 0x7BFF), // +70000.0 (> 65536 overflow)
        (0xC788_B800, 0xFC00, 0xFBFF, 0xFBFF, 0xFC00), // -70000.0
        (0x33C0_0000, 0x0002, 0x0001, 0x0002, 0x0001), // +1.5 * 2^-24 (subnormal tie to even)
        (0x387F_FFFF, 0x0400, 0x03FF, 0x0400, 0x03FF), // subnormal-to-normal carry
        (0x3300_0000, 0x0000, 0x0000, 0x0001, 0x0000), // +2^-25 (exact tie to 0)
        (0x3300_0001, 0x0001, 0x0000, 0x0001, 0x0000), // +(2^-25 + eps)
        (0x8D80_0000, 0x8000, 0x8000, 0x8000, 0x8001), // tiny negative underflow
        (0x0000_0000, 0x0000, 0x0000, 0x0000, 0x0000), // +0.0
        (0x8000_0000, 0x8000, 0x8000, 0x8000, 0x8000), // -0.0
        (0x7F80_0000, 0x7C00, 0x7C00, 0x7C00, 0x7C00), // +inf
        (0xFF80_0000, 0xFC00, 0xFC00, 0xFC00, 0xFC00), // -inf
    ];

    let mut st = KernelState::default();
    st.sgpr[0] = 1; // +inf for S_SETREG_B32
    st.sgpr[127] = 0;
    for (l, &(bits, ..)) in cases.iter().enumerate() {
        st.vgpr[l][0] = bits;
        // Pack two f16 overflow pairs: 65504 * (1 + 2^-10) = 65567.96875 -> +inf (RNE) vs 65504 (RTZ)
        // High half: -65504 * (1 + 2^-10) -> -inf (RNE) vs -65504 (RTZ)
        st.vgpr[l][1] = 0xFBFF_7BFF;
        st.vgpr[l][2] = 0x3C01_3C01;
    }
    // Lane 20: quiet NaN preservation check
    st.vgpr[20][0] = 0x7FC0_2000;

    let r = runner::run(&dxil, &st, &[]).unwrap();
    for (l, &(bits, rne, rtz, rtp, rtn)) in cases.iter().enumerate() {
        let v = &r.vgpr[l];
        assert_eq!(v[10] as u16, rne, "lane {l} ({bits:#010x}) RNE");
        assert_eq!(v[11] as u16, rtz, "lane {l} ({bits:#010x}) RTZ");
        assert_eq!(v[12] as u16, rtp, "lane {l} ({bits:#010x}) +inf");
        assert_eq!(v[13] as u16, rtn, "lane {l} ({bits:#010x}) -inf");
        assert_eq!(v[14] as u16, rne, "lane {l} ({bits:#010x}) reset to RNE");
        assert_eq!(v[15] as u16, rtn, "lane {l} ({bits:#010x}) setreg_imm32 partial -> -inf");
        assert_eq!(v[16] as u16, rtp, "lane {l} ({bits:#010x}) setreg_b32 dynamic -> +inf");
        assert_eq!(v[22] as u16, rne, "lane {l} ({bits:#010x}) v_fma_mixlo_f16 RNE");
        assert_eq!(v[25] as u16, rtz, "lane {l} ({bits:#010x}) v_fma_mixlo_f16 RTZ");
    }
    // Verify V_MUL_F16 & V_PK_MUL_F16 honor RNE vs RTZ
    assert_eq!(r.vgpr[0][20] as u16, 0x7C00, "v_mul_f16 overflow RNE");
    assert_eq!(r.vgpr[0][23] as u16, 0x7BFF, "v_mul_f16 overflow RTZ");
    assert_eq!(r.vgpr[0][21], 0xFC00_7C00, "v_pk_mul_f16 overflow RNE");
    assert_eq!(r.vgpr[0][24], 0xFBFF_7BFF, "v_pk_mul_f16 overflow RTZ");
    // Verify NaN stays NaN across all 4 rounding modes
    for reg in [10, 11, 12, 13] {
        let h = r.vgpr[20][reg] as u16;
        assert!((h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0, "reg v{reg} NaN corrupted: {h:#06x}");
    }
}

#[test]
fn gpu_mad_nf_f16_rounds_intermediate_in_binary16() {
    if !gpu_ready() {
        return;
    }
    // Compile a wave32 kernel containing the recompiler PRELUDE and exercise `mad_nf_f16` directly.
    let base = prog(&[("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 0)], None)]);
    let opt = Options { wave64: false, hw_wave: 32, ..Options::default() };
    let mut hlsl = translate(&base, &opt).unwrap().hlsl;
    let probe = "\
    if (lane_id == 0u) v0 = f32_to_f16_rm(mad_nf_f16(f16tof32(0x7BFFu), f16tof32(0x3C01u), f16tof32(0xFBFFu), 0u), 0u);\n\
    if (lane_id == 1u) v0 = f32_to_f16_rm(mad_nf_f16(f16tof32(0x7BFFu), f16tof32(0x3C01u), f16tof32(0xFBFFu), 3u), 3u);\n\
    if (lane_id == 2u) v0 = f32_to_f16_rm(mad_nf_f16(f16tof32(0x3C01u), f16tof32(0x3C01u), f16tof32(0xBC02u), 0u), 0u);\n";
    let marker = "    v0 = select((((exec_lo >> lane_id) & 1u) != 0u), (v0), v0);\n";
    assert!(hlsl.contains(marker), "unexpected kernel body:\n{hlsl}");
    hlsl = hlsl.replace(marker, probe);

    let dxil = super::super::dxc::compile(&hlsl, "main", "cs_6_6", &[]).unwrap();
    let mut st = KernelState::default();
    st.sgpr[127] = 0;
    let r = runner::run(&dxil, &st, &[]).unwrap();

    assert_eq!(r.vgpr[0][0], 0x7C00, "mad_nf_f16 RNE overflow: 65504*(1+2^-10)-65504 -> +inf");
    assert_eq!(r.vgpr[1][0], 0x0000, "mad_nf_f16 RTZ clamp: 65504*(1+2^-10)->65504, -65504 -> 0");
    assert_eq!(r.vgpr[2][0], 0x0000, "mad_nf_f16 cancellation: (1+2^-10)^2-(1+2^-9) -> 0 (not 2^-20)");
}
