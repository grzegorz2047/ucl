use super::*;

/// Console unified memory: the GPU reads constants and buffers straight from process memory
/// (4 GiB-aligned arena opened as a D3D12 heap) and its stores land there, no copies.
#[test]
fn gpu_unified_memory_arena() {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::new(1 << 20).unwrap();
    let va = arena.base() as u64;
    assert_eq!(va & 0xFFFF_FFFF, 0, "4 GiB alignment");
    let words = || unsafe { std::slice::from_raw_parts_mut(arena.base() as *mut u32, arena.size() / 4) };
    let w = words();
    w[0x1000 / 4] = 0xC0FFEE;
    w[0x1000 / 4 + 1] = 0x1234;
    for l in 0..64 {
        w[0x2000 / 4 + l] = 1000 + l as u32;
    }
    let p = prog(&[
        ("S_LOAD_DWORDX2", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 1), ("OFFSET", 0)], None), // s[2:3] = console address
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1)], None),
    ]);
    let t = translate(&p, &on_gpu(Options::default())).unwrap();
    let dxil = direct_or(&p, &on_gpu(Options::default()), super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());
    let hi = (va >> 32) as u32;
    let mut st = KernelState::default();
    st.sgpr[2..4].copy_from_slice(&[(va + 0x1000) as u32, hi]);
    st.sgpr[8..12].copy_from_slice(&[(va + 0x2000) as u32, hi & 0xFFFF | 4 << 16, 64, 0]);
    st.sgpr[12..16].copy_from_slice(&[(va + 0x3000) as u32, hi & 0xFFFF | 4 << 16, 64, 0]);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = l as u32;
        r[2] = 7 * l as u32;
    }
    let r = runner::run_in_arena(&dxil, &st, &arena).unwrap();
    assert_eq!((r.sgpr[20], r.sgpr[21]), (0xC0FFEE, 0x1234), "s_load from process memory");
    for l in 0..64 {
        assert_eq!(r.vgpr[l][1], 1000 + l as u32, "lane {l} buffer_load from process memory");
        assert_eq!(words()[0x3000 / 4 + l], 7 * l as u32, "lane {l} buffer_store visible to the CPU");
    }
}

/// An NGG program (mesh mode) reading title memory above the first window: its vertex table
/// is in window 1, decoys sit at the same offset in window 0. Translated with the title's
/// windows (`translate_mesh`'s `mem_windows`, as `pso::console_mesh` now does) it reads window
/// 1; with one window – what MS / GS programs got before – it read the decoys.
#[test]
fn gpu_mesh_mode_reads_memory_windows() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, MsInterface, MESH_HEADER};
    let sig = |name: &str, sv: u32, reg: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index: 0,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let ms = MsInterface { outputs: vec![sig("SV_Position", 1, 0)], threads: 64, max_vertices: 64, max_primitives: 64, params: None };
    let list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", V)], None), // thread
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 255)], Some(1 << 12 | 3)), // 1 primitive, 3 vertices
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("V_CMPX_GT_U32", "ENC_VOPC", vec![("SRC0", 131), ("VSRC1", 0)], None), // threads 0..2
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("EXP", "ENC_EXP", vec![("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13), ("DONE", 1)], None),
    ];
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let code = prog(&refs);
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    let word = |a: u64| unsafe { &mut *(a as *mut u32) };
    for (i, (x, y)) in [(-1.0f32, -1.0f32), (-1.0, 1.0), (0.0, -1.0)].iter().enumerate() {
        for (k, v) in [*x, *y, 0.0, 1.0].iter().enumerate() {
            *word(w1 + 0x100 + 16 * i as u64 + 4 * k as u64) = f(*v);
            *word(w0 + 0x100 + 16 * i as u64 + 4 * k as u64) = f(9.0); // must not be read
        }
    }
    let mut st = KernelState::default();
    // V#: the vertex table in window 1, stride 16, 3 records
    st.sgpr[16..20].copy_from_slice(&[(w1 + 0x100) as u32, ((w1 >> 32) as u32) & 0xFFFF | 16 << 16, 3, 0]);
    let vd = ms.vert_dwords();
    let positions = |windows: u32| -> Vec<[f32; 4]> {
        let t = super::super::translate_mesh(&code, ms.clone(), true, runner::split_wave64(), windows).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        let cs = dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}"));
        let r = runner::run_in_arena(&cs, &st, &arena).unwrap();
        assert_eq!((r.raw[0], r.raw[1]), (3, 1), "GS_ALLOC_REQ counts ({windows} windows)");
        (0..3).map(|v| std::array::from_fn(|c| f32::from_bits(r.raw[MESH_HEADER + v * vd + c]))).collect()
    };
    assert_eq!(positions(2), vec![[-1.0, -1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0], [0.0, -1.0, 0.0, 1.0]], "the vertex table from window 1");
    assert_eq!(positions(1)[0], [9.0; 4], "one window: window 0 at the same offset (the old MS / GS translation)");
}

/// Memory above 4 GiB: two UMA windows 4 GiB apart; every access kind picks its window from
/// the high address bits (V#, SGPR pair, 64-bit VGPR address, SADDR pair) and reaches the
/// right one – s_load, buffer load / store, global load / store / atomic in window 1 next to
/// accesses in window 0.
#[test]
fn gpu_memory_windows_above_4_gib() {
    memory_windows_above_4_gib(false);
}

/// The same program with the windows taken from the descriptor heap (`Options::heap_windows`):
/// same results, and no `switch` over windows in the HLSL.
#[test]
fn gpu_memory_windows_from_the_heap() {
    memory_windows_above_4_gib(true);
}

#[test]
fn heap_flat_cache_flag_does_not_change_hlsl_translation() {
    let p = prog(&[("S_ENDPGM", "ENC_SOPP", &[], None)]);
    let guarded = translate(&p, &Options { mem_windows: 4 | super::super::HEAP_WINDOWS, ..Default::default() }).unwrap();
    let flat = translate(&p, &Options { mem_windows: 4 | super::super::HEAP_WINDOWS | super::super::HEAP_FLAT, ..Default::default() }).unwrap();
    assert_eq!(flat.hlsl, guarded.hlsl, "HEAP_FLAT distinguishes direct-DXIL cache entries but is ignored by HLSL");
}

fn memory_windows_above_4_gib(heap: bool) {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    assert_eq!(w1 - w0, 1 << 32);
    let word = |a: u64| unsafe { &mut *(a as *mut u32) };
    *word(w1 + 0x1000) = 0xC0FFEE;
    *word(w1 + 0x1004) = 0x1234;
    for l in 0..64u64 {
        *word(w1 + 0x2000 + 4 * l) = 1000 + l as u32;
        *word(w1 + 0x4000 + 4 * l) = 5000 + l as u32;
        *word(w0 + 0x4000 + 4 * l) = 9; // same low address in window 0: must not be read
    }
    let glbl = |n: &'static str, f: &[(&str, u64)]| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        (n, "ENC_FLAT_GLBL", f.iter().map(|&(a, b)| (unsafe { std::mem::transmute::<&str, &'static str>(a) }, b)).collect(), None)
    };
    let list = vec![
        ("S_LOAD_DWORDX2", "ENC_SMEM", vec![("SDATA", 20), ("SBASE", 1), ("OFFSET", 0)], None), // s[2:3] → window 1
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 1), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None), // V# in window 1
        ("S_BUFFER_LOAD_DWORDX4", "ENC_SMEM", vec![("SDATA", 24), ("SBASE", 4), ("OFFSET", 4)], None), // that V#: one switch, 4 dwords
        ("BUFFER_STORE_DWORD", "ENC_MUBUF", vec![("VDATA", 2), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1)], None), // V# in window 0
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 6), ("ADDR", 4), ("SADDR", 0x7D), ("OFFSET", 0)]), // v[4:5] → window 1
        glbl("GLOBAL_STORE_DWORD", &[("ADDR", 8), ("DATA", 2), ("SADDR", 0x7D), ("OFFSET", 0)]), // v[8:9] → window 1
        glbl("GLOBAL_ATOMIC_ADD", &[("VDST", 10), ("ADDR", 3), ("DATA", 11), ("SADDR", 16), ("OFFSET", 0), ("GLC", 1)]), // s[16:17] + v3 → window 1
    ];
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let p = prog(&refs);
    let one = translate(&p, &Options::default()).unwrap();
    assert!(!one.hlsl.contains("mem1") && !one.hlsl.contains("ucl_w =") && !one.hlsl.contains("ucl_m"), "one window: the single-window HLSL");
    let t = translate(&p, &on_gpu(Options { mem_windows: 2, heap_windows: heap, ..Default::default() })).unwrap();
    assert!(t.hlsl.contains("RWByteAddressBuffer mem1 : register(u3)"));
    assert_eq!(t.hlsl.contains("switch (ucl_w)"), !heap, "heap windows: no switch over windows");
    assert_eq!(t.hlsl.contains("ResourceDescriptorHeap[NonUniformResourceIndex(4u + ucl_w)]"), heap);
    let hlsl_dxil = || super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap();
    let dxil = direct_or(&p, &on_gpu(Options { mem_windows: 2, heap_windows: heap, ..Default::default() }), hlsl_dxil());
    let hi = |a: u64| (a >> 32) as u32;
    let mut st = KernelState::default();
    st.sgpr[2..4].copy_from_slice(&[(w1 + 0x1000) as u32, hi(w1)]);
    st.sgpr[8..12].copy_from_slice(&[(w1 + 0x2000) as u32, hi(w1) & 0xFFFF | 4 << 16, 64, 0]);
    st.sgpr[12..16].copy_from_slice(&[(w0 + 0x3000) as u32, hi(w0) & 0xFFFF | 4 << 16, 64, 0]);
    st.sgpr[16..18].copy_from_slice(&[(w1 + 0x6000) as u32, hi(w1)]);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l = l as u64;
        r[0] = l as u32;
        r[2] = 7 * l as u32;
        r[3] = 0; // atomic offset: all lanes on one counter
        r[4] = (w1 + 0x4000 + 4 * l) as u32;
        r[5] = hi(w1);
        r[8] = (w1 + 0x5000 + 4 * l) as u32;
        r[9] = hi(w1);
        r[11] = 1;
    }
    let r = runner::run_in_arena(&dxil, &st, &arena).unwrap();
    assert_eq!((r.sgpr[20], r.sgpr[21]), (0xC0FFEE, 0x1234), "s_load from window 1");
    assert_eq!(r.sgpr[24..28], [1001, 1002, 1003, 1004], "s_buffer_load_dwordx4 from window 1");
    for l in 0..64u64 {
        assert_eq!(r.vgpr[l as usize][1], 1000 + l as u32, "lane {l}: buffer_load from window 1");
        assert_eq!(r.vgpr[l as usize][6], 5000 + l as u32, "lane {l}: global_load from window 1");
        assert_eq!(*word(w0 + 0x3000 + 4 * l), 7 * l as u32, "lane {l}: buffer_store into window 0");
        assert_eq!(*word(w1 + 0x5000 + 4 * l), 7 * l as u32, "lane {l}: global_store into window 1");
    }
    assert_eq!(*word(w1 + 0x6000), 64, "global_atomic_add in window 1");
    assert_eq!(*word(w0 + 0x6000), 0, "nothing in window 0 at the same low address");
}

/// Out-of-UMA addresses must NEVER alias onto live UMA windows via `& 3`:
/// - high dwords outside `[base_hi, base_hi + mem_windows)` (such as `base_hi + 4` / `+ 5` /
///   `base_hi - 1` / `0xFFFFFFFF` that share low bits with live windows) drop stores & atomics
///   (including CAS-loop atomics like `global_atomic_inc`) and read 0;
/// - `hi == 0` reads still reach window 0 (32-bit console descriptor tables), while `hi == 0`
///   writes are dropped so null pointers cannot clobber window 0;
/// - V# stride bits `d1[29:16]` are masked off before window selection, and 64-bit carry/borrow
///   on `global_load`/`global_store` updates the target window accurately.
#[test]
fn gpu_memory_windows_reject_out_of_uma_aliasing() {
    memory_windows_reject_out_of_uma_aliasing(false);
}

/// The same with the windows taken from the descriptor heap (`Options::heap_windows`): an
/// address outside them reads 0 and drops its stores and atomics there too.
#[test]
fn gpu_heap_windows_reject_out_of_uma_aliasing() {
    memory_windows_reject_out_of_uma_aliasing(true);
}

fn memory_windows_reject_out_of_uma_aliasing(heap: bool) {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    assert_eq!(w1 - w0, 1 << 32);
    let base_hi = (w0 >> 32) as u32;
    assert!(base_hi >= 4);
    let word = |a: u64| unsafe { &mut *(a as *mut u32) };

    // Canaries in window 0 and window 1 that out-of-UMA stores/atomics must NOT touch
    const CANARY0: u32 = 0xCAFE_BABE;
    const CANARY1: u32 = 0x1337_BEEF;
    *word(w0 + 0x1000) = CANARY0;
    *word(w1 + 0x1000) = CANARY1;
    *word(w0 + 0x2000) = CANARY0;
    *word(w1 + 0x2000) = CANARY1;
    *word(w0 + 0x3000) = CANARY0;
    *word(w1 + 0x3000) = CANARY1;
    *word(w0 + 0x4000) = 0xABCD_0123; // 32-bit hi=0 descriptor-table style read target
    *word(w1 + 0x5000) = 0x5566_7788; // valid strided V# buffer_load target
    *word(w1 + 0x0010) = 0x99AA_BBCC; // 64-bit carry target: (w0 + 0xFFFF_FFF0) + 0x20 == w1 + 0x10

    let glbl = |n: &'static str, f: &[(&str, u64)]| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        (n, "ENC_FLAT_GLBL", f.iter().map(|&(a, b)| (unsafe { std::mem::transmute::<&str, &'static str>(a) }, b)).collect(), None)
    };
    let list = vec![
        // 1. Out-of-UMA s_load from hi = base_hi + 4 (would alias w0 under `& 3`) -> must read 0
        ("S_LOAD_DWORD", "ENC_SMEM", vec![("SDATA", 30), ("SBASE", 1), ("OFFSET", 0)], None), // s[2:3]
        // 2. 32-bit hi == 0 s_load at offset 0x4000 -> MUST read w0 + 0x4000
        ("S_LOAD_DWORD", "ENC_SMEM", vec![("SDATA", 31), ("SBASE", 2), ("OFFSET", 0)], None), // s[4:5]
        // 3. Out-of-UMA buffer_store with V# hi = base_hi + 5 and stride = 4 -> must NOT touch w1 + 0x1000
        ("BUFFER_STORE_DWORD", "ENC_MUBUF", vec![("VDATA", 1), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None), // s[8:11]
        // 4. Out-of-UMA buffer_load with V# hi = base_hi + 5 and stride = 4 -> must read 0 (v2)
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 2), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        // 5. Valid strided V# buffer_load from w1 + 0x5000 (d1 has non-zero stride 4 in bits 29:16) -> must read 0x5566_7788 (v3)
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 3), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1)], None), // s[12:15]
        // 6. Out-of-UMA global_store with hi = base_hi + 4 (would alias w0 + 0x1000) -> dropped
        glbl("GLOBAL_STORE_DWORD", &[("ADDR", 4), ("DATA", 1), ("SADDR", 0x7D), ("OFFSET", 0)]),
        // 7. Out-of-UMA global_store with hi = 0 (null/32-bit pointer at 0x2000) -> dropped, must NOT touch w0 + 0x2000
        glbl("GLOBAL_STORE_DWORD", &[("ADDR", 6), ("DATA", 1), ("SADDR", 0x7D), ("OFFSET", 0)]),
        // 8. Out-of-UMA global_atomic_add (hi = base_hi + 5) & global_atomic_inc CAS loop (hi = 0xFFFF_FFFF) -> dropped & terminates cleanly
        glbl("GLOBAL_ATOMIC_ADD", &[("VDST", 10), ("ADDR", 8), ("DATA", 1), ("SADDR", 0x7D), ("OFFSET", 0), ("GLC", 1)]),
        glbl("GLOBAL_ATOMIC_INC", &[("VDST", 11), ("ADDR", 12), ("DATA", 1), ("SADDR", 0x7D), ("OFFSET", 0), ("GLC", 1)]),
        // 9. Out-of-UMA buffer_atomic_add with V# hi = base_hi + 4 (would alias w0 + 0x3000) -> dropped
        ("BUFFER_ATOMIC_ADD", "ENC_MUBUF", vec![("VDATA", 14), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1), ("GLC", 1)], None), // s[16:19]
        // 10. 64-bit carry on global_load: s[20:21] = (w0 + 0xFFFF_FFF0) + v16 (0x20) -> w1 + 0x10 -> must read 0x99AA_BBCC (v17)
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 17), ("ADDR", 16), ("SADDR", 20), ("OFFSET", 0)]),
        // 11. 64-bit signed borrow out of UMA: s[22:23] = w0 + 0x0 + (-16) -> (base_hi - 1, 0xFFFF_FFF0) -> dropped, reads 0 (v18)
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 18), ("ADDR", 0), ("SADDR", 22), ("OFFSET", 0xFF0)]),
    ];
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let p = prog(&refs);
    let t = translate(&p, &on_gpu(Options { mem_windows: 2, heap_windows: heap, ..Default::default() })).unwrap();
    assert_eq!(t.hlsl.contains("switch (ucl_w)"), !heap);
    let hlsl_dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap();
    let dxil = direct_or(&p, &on_gpu(Options { mem_windows: 2, heap_windows: heap, ..Default::default() }), hlsl_dxil);

    let mut st = KernelState::default();
    st.sgpr[2..4].copy_from_slice(&[0x1000, base_hi + 4]); // s[2:3]: out-of-UMA hi = base_hi + 4
    st.sgpr[4..6].copy_from_slice(&[0x4000, 0]); // s[4:5]: hi == 0 32-bit descriptor read
    st.sgpr[8..12].copy_from_slice(&[0x1000, ((base_hi + 5) & 0xFFFF) | (4 << 16), 64, 0]); // out-of-UMA V# (aliases w1 under & 3)
    st.sgpr[12..16].copy_from_slice(&[0x5000, ((base_hi + 1) & 0xFFFF) | (4 << 16), 64, 0]); // valid strided V# in w1
    st.sgpr[16..20].copy_from_slice(&[0x3000, ((base_hi + 4) & 0xFFFF) | (4 << 16), 64, 0]); // out-of-UMA atomic V# (aliases w0 under & 3)
    st.sgpr[20..22].copy_from_slice(&[0xFFFF_FFF0, base_hi]); // carry base
    st.sgpr[22..24].copy_from_slice(&[0, base_hi]); // borrow base (0 - 16 borrows into base_hi - 1)
    for r in st.vgpr.iter_mut() {
        r[0] = 0; // index 0
        r[1] = 0xBAD0_DEAD; // poison value to store
        r[2] = 0x7777_7777; // sentinel overwritten to 0 by out-of-UMA buffer_load
        r[10] = 0x7777_7777;
        r[11] = 0x7777_7777;
        r[14] = 0xBAD0_DEAD;
        r[4] = 0x1000;
        r[5] = base_hi + 4; // out-of-UMA global_store (aliases w0 under & 3)
        r[6] = 0x2000;
        r[7] = 0; // hi == 0 global_store (null pointer -> must be dropped)
        r[8] = 0x2000;
        r[9] = base_hi + 5; // out-of-UMA global_atomic_add (aliases w1 under & 3)
        r[12] = 0x3000;
        r[13] = 0xFFFF_FFFF; // out-of-UMA global_atomic_inc CAS loop
        r[16] = 0x20; // carry offset: 0xFFFF_FFF0 + 0x20 = 0x1_0000_0010 -> w1 + 0x10
        r[18] = 0x7777_7777;
    }

    let r = runner::run_in_arena(&dxil, &st, &arena).unwrap();
    assert_eq!(r.sgpr[30], 0, "out-of-UMA s_load must return 0");
    assert_eq!(r.sgpr[31], 0xABCD_0123, "hi == 0 s_load must still read window 0 (32-bit descriptor tables)");
    assert_eq!(r.vgpr[0][2], 0, "out-of-UMA buffer_load must return 0");
    assert_eq!(r.vgpr[0][3], 0x5566_7788, "valid strided V# buffer_load must mask stride out of d1");
    assert_eq!(r.vgpr[0][10], 0, "out-of-UMA global_atomic_add GLC must return 0");
    assert_eq!(r.vgpr[0][11], 0, "out-of-UMA global_atomic_inc CAS loop must return 0 and terminate");
    assert_eq!(r.vgpr[0][14], 0, "out-of-UMA buffer_atomic_add GLC must return 0");
    assert_eq!(r.vgpr[0][17], 0x99AA_BBCC, "64-bit carry global_load must cross from w0 into w1");
    assert_eq!(r.vgpr[0][18], 0, "64-bit signed borrow below window 0 must be rejected and read 0");

    assert_eq!(*word(w0 + 0x1000), CANARY0, "out-of-UMA global_store must not clobber w0");
    assert_eq!(*word(w1 + 0x1000), CANARY1, "out-of-UMA buffer_store must not clobber w1");
    assert_eq!(*word(w0 + 0x2000), CANARY0, "hi == 0 global_store must not clobber w0");
    assert_eq!(*word(w1 + 0x2000), CANARY1, "out-of-UMA global_atomic_add must not clobber w1");
    assert_eq!(*word(w0 + 0x3000), CANARY0, "out-of-UMA buffer_atomic_add must not clobber w0");
    assert_eq!(*word(w1 + 0x3000), CANARY1, "out-of-UMA global_atomic_inc must not clobber w1");
}

#[test]
fn gpu_window_at_32bit_carry_edge_cases() {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    assert_eq!(w1 - w0, 1 << 32);
    let base_hi = (w0 >> 32) as u32;
    assert!(base_hi >= 4);
    let word = |a: u64| unsafe { &mut *(a as *mut u32) };

    *word(w0 + 0x0000) = 0x2222_3333;
    *word(w0 + 0x0010) = 0x9999_AAAA;
    *word(w0 + 0x0020) = 0xDEAD_DEAD;
    *word(w1 + 0x0000) = 0x1111_2222;
    *word(w1 + 0x0004) = 0x7777_8888;
    *word(w1 + 0x0008) = 0x3333_4444;
    *word(w1 + 0x0010) = 0x5555_6666;
    *word(w1 + 0x0020) = 0xCAFE_CAFE;

    let glbl = |n: &'static str, f: &[(&str, u64)]| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        (n, "ENC_FLAT_GLBL", f.iter().map(|&(a, b)| (unsafe { std::mem::transmute::<&str, &'static str>(a) }, b)).collect(), None)
    };
    let list = vec![
        // 1. Ea::U carry: (w0 + 0xFFFF_FFFC) + v0(4) = w1 + 0x0000 -> 0x1111_2222
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 10), ("ADDR", 0), ("SADDR", 2), ("OFFSET", 0)]),
        // 2. Ea::S positive constant carry: (w0 + 0xFFFF_FFF8) + OFFSET(+16) = w1 + 0x0008 -> 0x3333_4444
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 11), ("ADDR", 1), ("SADDR", 4), ("OFFSET", 16)]),
        // 3. Ea::Mul pure high carry: w0 + (0x1000 * 0x10_0000) + v3(0x10) = w1 + 0x10 -> 0x5555_6666
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 12), ("VADDR", 2), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1), ("OFFEN", 1), ("OFFSET", 0)], None),
        // 4. Ea::Mul simultaneous lo-carry + phi: ((base_hi - 1):0xFFFF_F004) + (0x1000 * 0x10_0001) = w1 + 4 -> 0x7777_8888
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 13), ("VADDR", 4), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1), ("OFFEN", 0), ("OFFSET", 0)], None),
        // 5. S_LOAD_DWORD negative Ea::S(OFFSET = -16) borrows base_hi -> base_hi-1, then Ea::U(SOFFSET = s16 = 0x20) carries back to w0 + 0x10 -> 0x9999_AAAA
        ("S_LOAD_DWORD", "ENC_SMEM", vec![("SDATA", 20), ("SBASE", 3), ("OFFSET", 0x1F_FFF0), ("SOFFSET", 16)], None),
        // 6. Carry past end of UMA: (w1 + 0xFFFF_FFF0) + v6(0x20) = base_hi+2 -> read 0, drop store
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 14), ("ADDR", 6), ("SADDR", 24), ("OFFSET", 0)]),
        glbl("GLOBAL_STORE_DWORD", &[("ADDR", 6), ("DATA", 7), ("SADDR", 24), ("OFFSET", 0)]),
        // 7. Ea::S negative OFFSET(-16) with uaddc carry=1 cancels -1+1=0: (w0 + 0x0010) + (-16) = w0 + 0 -> 0x2222_3333
        glbl("GLOBAL_LOAD_DWORD", &[("VDST", 15), ("ADDR", 1), ("SADDR", 18), ("OFFSET", 0xFF0)]),
        // 8. Ea::S negative OFFSET(-16) without carry borrows below w0: (w0 + 0x0030) - 0x30 + (-16) => store at (w0 + 0x0000) - 16 is dropped, w0 + 0x0020 intact
        glbl("GLOBAL_STORE_DWORD", &[("ADDR", 1), ("DATA", 8), ("SADDR", 6), ("OFFSET", 0xFF0)]),
    ];
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let p = prog(&refs);
    let t = translate(&p, &on_gpu(Options { mem_windows: 2, ..Default::default() })).unwrap();
    let hlsl_dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap();
    let dxil = direct_or(&p, &on_gpu(Options { mem_windows: 2, ..Default::default() }), hlsl_dxil);

    let mut st = KernelState::default();
    st.sgpr[2..4].copy_from_slice(&[0xFFFF_FFFC, base_hi]); // s[2:3] = w0 + 0xFFFF_FFFC
    st.sgpr[4..6].copy_from_slice(&[0xFFFF_FFF8, base_hi]); // s[4:5] = w0 + 0xFFFF_FFF8
    st.sgpr[6..8].copy_from_slice(&[0, base_hi]); // s[6:7] = w0 + 0 (SBASE 3)
    st.sgpr[8..12].copy_from_slice(&[0, (base_hi & 0xFFFF) | (0x1000 << 16), 0x20_0000, 0]); // SRSRC 2 (s[8:11])
    st.sgpr[12..16].copy_from_slice(&[0xFFFF_F004, ((base_hi - 1) & 0xFFFF) | (0x1000 << 16), 0x20_0000, 0]); // SRSRC 3 (s[12:15])
    st.sgpr[16] = 0x20; // SOFFSET for S_LOAD_DWORD
    st.sgpr[18..20].copy_from_slice(&[0x0010, base_hi]); // s[18:19] = w0 + 0x10
    st.sgpr[24..26].copy_from_slice(&[0xFFFF_FFF0, base_hi + 1]); // s[24:25] = w1 + 0xFFFF_FFF0
    for r in st.vgpr.iter_mut() {
        r[0] = 4;
        r[1] = 0;
        r[2] = 0x10_0000;
        r[3] = 0x10;
        r[4] = 0x10_0001;
        r[6] = 0x20;
        r[7] = 0xDEAD_C0DE;
        r[8] = 0x1234_5678;
        r[14] = 0x9999_9999;
    }

    let r = runner::run_in_arena(&dxil, &st, &arena).unwrap();
    assert_eq!(r.vgpr[0][10], 0x1111_2222, "Ea::U carry w0 -> w1");
    assert_eq!(r.vgpr[0][11], 0x3333_4444, "Ea::S positive carry w0 -> w1");
    assert_eq!(r.vgpr[0][12], 0x5555_6666, "Ea::Mul high dword carry w0 -> w1");
    assert_eq!(r.vgpr[0][13], 0x7777_8888, "Ea::Mul lo-carry + phi w0-1 -> w1");
    assert_eq!(r.sgpr[20], 0x9999_AAAA, "S_LOAD_DWORD borrow then SOFFSET carry-back to w0");
    assert_eq!(r.vgpr[0][14], 0, "carry past UMA limit returns 0");
    assert_eq!(r.vgpr[0][15], 0x2222_3333, "Ea::S negative OFFSET with carry=1 stays in w0");
    assert_eq!(*word(w0 + 0x0020), 0xDEAD_DEAD, "store borrowing below w0 is dropped");
    assert_eq!(*word(w1 + 0x0020), 0xCAFE_CAFE, "store past UMA limit dropped");
}

/// The start-up check of the coherent UMA windows (`real::check_uma_import`): the GPU sees what
/// the CPU writes there. Fails, as it should, where the import fell back to memory of its own
/// (vkd3d-proton under a Wine without `userfaultfd` write watches, #175).
#[test]
fn gpu_uma_import_check_at_init() {
    if !gpu_ready() {
        return;
    }
    assert_eq!(crate::hle::d3d12x::backend(), crate::hle::d3d12x::Backend::Real, "real D3D12.X backend");
    let s = crate::hle::d3d12x::real::stats().uma_import_check;
    // a committed window the GPU only has a copy of (no host-memory heaps): there is no import
    // to check, and only that window may say so
    let shadowed = crate::gpu::uma::get().is_some_and(|u| u.shadowed());
    assert!(s.starts_with("ok") || s.starts_with("off") || (shadowed && s.starts_with("not run: the coherent window has a copy in video memory")), "{s}");
}

/// End-to-end GPU test of the sparse-window VRAM runtime layout:
/// - Window 0..2 = sparse VRAM (tiled reserved buffers on DEFAULT heaps)
/// - Window 3 = committed coherent RAM (`OpenExistingHeapFromAddress`)
/// Exercises a DXC-compiled SM 6.6 translated RDNA2 compute shader (`mem_windows = 4`)
/// reading a 64-bit spilled root-argument constant from Window 3 (`s[0:1]`), loading two
/// V# buffer descriptors through a 32-bit `hi = 0` descriptor table pointer in Window 0
/// sparse VRAM (`console_heap`), reading input from `XMemAlloc` graphics memory in sparse
/// VRAM, writing to Window 3, and then mutating both the buffer and the descriptor slot in
/// Window 0 sparse VRAM between submits.
#[test]
fn gpu_sparse_vram_descriptors_buffers_and_xmem() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::*;

    if !gpu_ready() {
        return;
    }
    assert_eq!(crate::hle::d3d12x::backend(), crate::hle::d3d12x::Backend::Real, "real D3D12.X backend");
    let u = crate::gpu::uma::get().expect("UMA");
    // 4 windows, or 16 with `UCL_UMA_WINDOWS=16` (windows 0..3 as with 4; then view windows and
    // windows without memory)
    assert_eq!(u.shader_windows(), crate::gpu::uma::configured_runtime_windows(), "runtime layout has the configured shader windows");
    assert!(u.is_sparse_window(0) && u.is_sparse_window(1) && u.is_sparse_window(2), "windows 0..2 sparse VRAM");
    assert!(u.is_committed_window(3), "window 3 coherent committed RAM");
    let windows = crate::hle::d3d12x::real::uma_window_vas();
    assert_eq!(windows.len(), u.shader_windows());
    assert!(windows.iter().enumerate().all(|(k, &va)| (va != 0) == (u.window(k).1 > 0)), "every window with memory has a GPU VA, the others none: {windows:x?}");
    assert!(windows[..4].iter().all(|&va| va != 0), "the 4 root-UAV windows' GPU VAs must be valid: {windows:x?}");

    // 1. Console descriptor heap in Window 0 sparse VRAM (32-bit hi = 0 table addressing)
    let heap_obj = 0xDEAD_5EA7usize;
    assert!(crate::hle::d3d12x::console_heap::register(heap_obj, 4, 0x1000, 0x5000, 32, false, false, true));
    let heap_va = crate::hle::d3d12x::console_heap::start(heap_obj).unwrap() as usize;
    assert_eq!(u.window_of(heap_va), Some(0), "descriptor heap must live in window 0");
    assert!(u.is_sparse(heap_va), "descriptor heap must live in sparse VRAM");

    // 2. XMem graphics allocations in sparse VRAM
    let gfx_attrs = 1u64 << 29;
    let in_a = unsafe { crate::hle::kernelx::XMemAllocDefault(0x1_0000, gfx_attrs) } as usize;
    let in_b = unsafe { crate::hle::kernelx::XMemAllocDefault(0x1_0000, gfx_attrs) } as usize;
    assert!(in_a != 0 && in_b != 0 && u.is_sparse(in_a) && u.is_sparse(in_b), "XMem graphics buffers must live in sparse VRAM");

    // 3. Coherent Window 3 allocations: spilled root argument table + output buffer + io/res
    let arg_table = u.alloc(0x1_0000, 256).unwrap() as usize;
    let out_buf = u.alloc(0x1_0000, 256).unwrap() as usize;
    let io_buf = u.alloc(0x1_0000, 256).unwrap() as usize;
    let res_buf = u.alloc(0x1_0000, 256).unwrap() as usize;
    assert_eq!(u.window_of(arg_table), Some(3));
    assert_eq!(u.window_of(out_buf), Some(3));

    // Populate initial data & descriptors (slot 0 = V# in_a, slot 1 = V# out_buf)
    let vsharp = |addr: usize| -> [u32; 4] { [addr as u32, (((addr >> 32) as u32) & 0xFFFF) | (4 << 16), 64, 0] };
    unsafe {
        *(arg_table as *mut u32) = 77;
        for l in 0..64usize {
            *((in_a + 4 * l) as *mut u32) = 1000 + l as u32;
            *((in_b + 4 * l) as *mut u32) = 5000 + 2 * l as u32;
        }
    }
    let slot0 = crate::hle::d3d12x::console_heap::slot(heap_va as u64).unwrap();
    let slot1 = crate::hle::d3d12x::console_heap::slot(heap_va as u64 + 32).unwrap();
    crate::hle::d3d12x::console_heap::write(&slot0, &vsharp(in_a));
    crate::hle::d3d12x::console_heap::write(&slot1, &vsharp(out_buf));

    // Translate + DXC-compile RDNA2 compute shader (4 windows, 32-bit descriptor table with hi = 0)
    let p = prog(&[
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)], None), // s[0:1] -> Window 3 root arg table
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 128)], None), // s5 = 0 (32-bit descriptor table pointer)
        ("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 2), ("OFFSET", 0), ("SOFFSET", 125)], None), // s[4:5] + 0 -> Window 0 sparse desc slot 0
        ("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 12), ("SBASE", 2), ("OFFSET", 32), ("SOFFSET", 125)], None), // s[4:5] + 32 -> Window 0 sparse desc slot 1
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 20), ("VSRC1", 1)], None),
        ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1)], None),
    ]);
    let cs = super::super::CsInterface { threads: [64, 1, 1], user_sgprs: 6, ..Default::default() };
    let opt = on_gpu(Options { mode: Mode::Compute(cs), mem_windows: 4, ..Default::default() });
    let t = translate(&p, &opt).unwrap();
    let dxil = direct_or(&p, &opt, super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap());

    // Execute on the real D3D12.X device + queue (goes through q_execute_command_lists -> sparse::before_execute)
    unsafe {
        let dev_raw = crate::hle::d3d12x::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&dev_raw).expect("device").clone();
        let rs = crate::gpu::recomp::pso::abi_root_signature(&dev, false).expect("ABI root signature");
        let pso: ID3D12PipelineState = dev
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as *const _, BytecodeLength: dxil.len() },
                ..Default::default()
            })
            .expect("CreateComputePipelineState");
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso)).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        // The ABI root signature indexes both heaps directly, so they must be bound before it.
        let heap = |ty| -> ID3D12DescriptorHeap {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: ty, NumDescriptors: 1, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 }).unwrap()
        };
        let heaps = [Some(heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)), Some(heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER))];

        // User SGPRs: s[0:1] = 64-bit arg_table (Window 3), s4 = 32-bit descriptor table offset in Window 0
        let mut io = vec![0u32; crate::gpu::recomp::KERNEL_SGPRS];
        io[crate::gpu::recomp::IO_UMA_BASE_HI] = (u.base() >> 32) as u32;
        io[0] = arg_table as u32;
        io[1] = (arg_table >> 32) as u32;
        io[4] = (heap_va - u.base()) as u32;
        io[5] = 0xDEAD_BEEF; // shader overwrites s5 = 0 to prove hi == 0 32-bit addressing hits Window 0 sparse VRAM
        std::ptr::copy_nonoverlapping(io.as_ptr() as *const u8, io_buf as *mut u8, io.len() * 4);

        let record_and_run = |fence_val: u64, first: bool| {
            if !first {
                alloc.Reset().unwrap();
                list.Reset(&alloc, Some(&pso)).unwrap();
            }
            list.SetDescriptorHeaps(&heaps);
            list.SetComputeRootSignature(&rs);
            list.SetComputeRootUnorderedAccessView(0, crate::hle::d3d12x::real::uma_va_of(io_buf).unwrap());
            list.SetComputeRootUnorderedAccessView(1, crate::hle::d3d12x::real::uma_va_of(res_buf).unwrap());
            // (the root signature has 4 window UAVs, u2..u5, whatever the layout)
            for (k, &va) in windows.iter().take(crate::gpu::uma::MAX_WINDOWS).enumerate() {
                list.SetComputeRootUnorderedAccessView(2 + k as u32, va);
            }
            list.Dispatch(1, 1, 1);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            queue.Signal(&fence, fence_val).unwrap();
            if fence.GetCompletedValue() < fence_val {
                let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
                fence.SetEventOnCompletion(fence_val, ev).unwrap();
                windows::Win32::System::Threading::WaitForSingleObject(ev, 5000);
                let _ = windows::Win32::Foundation::CloseHandle(ev);
            }
        };

        // a window the GPU has a copy of: what the shader stored comes back on request
        let gpu_wrote = || {
            if u.shadowed() {
                crate::hle::d3d12x::sparse::readback_now(out_buf, 256);
            }
        };

        // Submit 1: reads slot 0 -> in_a (sparse VRAM) + arg_table constant 77 (Window 3)
        record_and_run(1, true);
        gpu_wrote();
        // the copy back of what the shader stored lands asynchronously: before a CPU read the
        // title's lists are done for, UCL settles it (as in Map and the CPU memory waits)
        crate::hle::d3d12x::sparse::settle_readbacks();
        for l in 0..64usize {
            let got = *((out_buf + 4 * l) as *const u32);
            assert_eq!(got, 1000 + l as u32 + 77, "submit 1 lane {l} mismatch");
        }

        // Submit 2: mutate descriptor slot 0 in Window 0 sparse VRAM -> in_b, and mutate in_b[3] + arg_table
        *(arg_table as *mut u32) = 13;
        *((in_b + 4 * 3) as *mut u32) = 9999;
        crate::hle::d3d12x::console_heap::write(&slot0, &vsharp(in_b));
        record_and_run(2, false);
        gpu_wrote();
        crate::hle::d3d12x::sparse::settle_readbacks();
        for l in 0..64usize {
            let expected = if l == 3 { 9999 + 13 } else { 5000 + 2 * l as u32 + 13 };
            let got = *((out_buf + 4 * l) as *const u32);
            assert_eq!(got, expected, "submit 2 (mutated sparse descriptor + XMem buffer) lane {l} mismatch");
        }

        // Submits 3..: a constant the CPU rewrites before every submit reaches the shader each time
        for n in 0..40u32 {
            *(arg_table as *mut u32) = 100 + n;
            record_and_run(3 + n as u64, false);
            gpu_wrote();
            assert_eq!(*(out_buf as *const u32), 5000 + 100 + n, "submit {} (constant rewritten in window 3)", 3 + n);
        }

        // Clean up
        crate::hle::d3d12x::console_heap::unregister(heap_obj);
        crate::hle::kernelx::XMemFreeDefault(in_a as *mut _, gfx_attrs);
        crate::hle::kernelx::XMemFreeDefault(in_b as *mut _, gfx_attrs);
        assert!(u.free(arg_table) && u.free(out_buf) && u.free(io_buf) && u.free(res_buf));
    }
}

/// Constant data after the program (`Options::rodata`): `s_getpc_b64` plus the compiler's
/// offset is its address, and `s_load` / `global_load` read it from the shader. The memory
/// does not hold the code (a retail tone-map LUT bake read zeros for its spline coefficients
/// there and wrote one colour to every texel); any other address still reads the memory.
#[test]
fn gpu_loads_read_the_constant_data_after_the_program() {
    let body = |table: u32| {
        prog(&[
            ("S_GETPC_B64", "ENC_SOP1", &[("SDST", 0)], None), // s[0:1] = 4
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 255)], Some(table.wrapping_sub(4))),
            ("S_ADDC_U32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 1), ("SSRC1", 128)], None),
            ("GLOBAL_LOAD_DWORDX3", "ENC_FLAT_GLBL", &[("VDST", 5), ("ADDR", 10), ("SADDR", 0), ("OFFSET", 0)], None),
            ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 0), ("OFFSET", 4), ("SOFFSET", 125)], None),
            ("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 24), ("SBASE", 0), ("OFFSET", 8), ("SOFFSET", 125)], None),
            // memory, not the data: v[12:13] and s[2:3]
            ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 8), ("ADDR", 12), ("SADDR", 0x7D), ("OFFSET", 0)], None),
            ("S_LOAD_DWORDX2", "ENC_SMEM", &[("SDATA", 28), ("SBASE", 1), ("OFFSET", 0), ("SOFFSET", 125)], None),
        ])
    };
    // as in retail data: program, guard s_endpgm, block (u32 N, N dwords, s_endpgm)
    let block = body(0).len() as u32 + 4;
    let code = body(block + 4);
    let table: Vec<u32> = (0..8).map(|i| 0x7AB1_E000 + i).collect();
    let mut data = vec![table.len() as u32];
    data.extend(&table);
    data.push(0xBF81_0000);
    let rodata = vec![(block, data)];
    assert!(!translate(&code, &Options::default()).unwrap().hlsl.contains("ucl_gload"), "no data, no loader");
    if !gpu_ready() {
        return;
    }
    let check = |r: &runner::KernelResult, what: &str| {
        assert_eq!(r.sgpr[20], table[1], "{what}: s_load_dword of the table");
        assert_eq!(r.sgpr[24..28], table[2..6], "{what}: s_load_dwordx4 of the table");
        assert_eq!(r.sgpr[28..30], [4242, 4343], "{what}: s_load from memory");
        for l in 0..64usize {
            let k = l % 6;
            assert_eq!(r.vgpr[l][5..8], table[k..k + 3], "{what}, lane {l}: three dwords of the table from {k}");
            assert_eq!(r.vgpr[l][8], 7000 + l as u32, "{what}, lane {l}: memory outside the data");
        }
    };
    // one window: nothing of the code is in the memory
    let mut st = KernelState::default();
    st.sgpr[2] = 0x900;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[10] = 4 * (l as u32 % 6);
        r[12] = 0x800 + 4 * l as u32;
    }
    let mut mem = vec![0u32; 1024];
    mem[0x240..0x242].copy_from_slice(&[4242, 4343]);
    for l in 0..64 {
        mem[0x200 + l] = 7000 + l as u32;
    }
    let t = translate(&code, &Options { rodata: rodata.clone(), ..runner::options(Mode::Kernel) }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap();
    check(&runner::run(&dxil, &st, &mem).unwrap(), "one window");
    // several windows: a code address is in none of them, and window 0 holds other bytes at
    // the table's offset
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    let word = |a: u64| unsafe { &mut *(a as *mut u32) };
    for k in 0..16u64 {
        *word(w0 + block as u64 + 4 * k) = 0xBAD0_0000 + k as u32;
    }
    *word(w1 + 0x900) = 4242;
    *word(w1 + 0x904) = 4343;
    st.sgpr[2..4].copy_from_slice(&[(w1 + 0x900) as u32, (w1 >> 32) as u32]);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        *word(w1 + 0x800 + 4 * l as u64) = 7000 + l as u32;
        r[12] = (w1 + 0x800 + 4 * l as u64) as u32;
        r[13] = (w1 >> 32) as u32;
    }
    for heap in [false, true] {
        let t = translate(&code, &on_gpu(Options { mem_windows: 2, heap_windows: heap, rodata: rodata.clone(), ..Default::default() })).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported);
        assert!(t.hlsl.contains(&format!("if (ucl_w == 0xC0DEu - ucl_uma_base && a - {block}u < 40u)")), "the data is at code addresses only:\n{}", t.hlsl);
        let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap();
        check(&runner::run_in_arena(&dxil, &st, &arena).unwrap(), if heap { "heap windows" } else { "two windows" });
    }
}

/// Experiment: does OpenExistingHeapFromAddress accept a reservation with only part committed?
#[test]
#[ignore]
fn gpu_arena_partial_commit_probe() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows_sys::Win32::System::Memory::*;
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev).unwrap();
        let dev3: ID3D12Device3 = dev.unwrap().cast().unwrap();
        let size = 256usize << 20;
        let p = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE);
        let c = VirtualAlloc(p, 1 << 20, MEM_COMMIT, PAGE_READWRITE);
        println!("reserve {p:?} commit {c:?}");
        let r: windows::core::Result<ID3D12Heap> = dev3.OpenExistingHeapFromAddress(p);
        println!("partial commit: {:?}", r.as_ref().map(|h| h.GetDesc().SizeInBytes));
        let q = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        let r2: windows::core::Result<ID3D12Heap> = dev3.OpenExistingHeapFromAddress(q);
        println!("full commit 256 MB: {:?}", r2.as_ref().map(|h| h.GetDesc().SizeInBytes));
        for mb in [1024usize, 2047, 2048, 3072, 4095] {
            let big = mb << 20;
            let b = VirtualAlloc(std::ptr::null(), big, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            let t0 = std::time::Instant::now();
            let r3: windows::core::Result<ID3D12Heap> = if b.is_null() { Err(windows::core::Error::from_thread()) } else { dev3.OpenExistingHeapFromAddress(b) };
            println!("full commit {mb} MB: {:?} in {:.2} s", r3.as_ref().map(|h| h.GetDesc().SizeInBytes), t0.elapsed().as_secs_f64());
            drop(r3);
            VirtualFree(b, 0, MEM_RELEASE);
        }
    }
}

/// Decoded GFX10 T#s give resource descriptions the driver accepts.
#[test]
fn gpu_tsharp_to_d3d12_resources() {
    if !gpu_ready() {
        return;
    }
    use crate::gpu::desc;
    let t = |fmt: u32, w: u32, h: u32, depth: u32, ty: u32, mips: u32| -> [u32; 8] {
        let (w1, h1) = (w - 1, h - 1);
        [0, fmt << 20 | (w1 & 3) << 30, (w1 >> 2) | h1 << 14, 4 | 5 << 3 | 6 << 6 | 7 << 9 | (mips - 1) << 16 | ty << 28, depth - 1, (mips - 1) << 4, 0, 0]
    };
    for (name, words) in [
        ("2D RGBA8 9 mips", t(56, 256, 256, 1, 9, 9)),
        ("2D BC7 sRGB", t(182, 128, 64, 1, 9, 1)),
        ("cube RGBA16F", t(71, 64, 64, 6, 11, 7)),
        ("3D R11G11B10", t(36, 32, 32, 16, 10, 1)),
        ("2D array BC1 ×8", t(169, 64, 64, 8, 13, 4)),
        ("1D R32F", t(22, 1024, 1, 1, 8, 1)),
    ] {
        let img = desc::image(&words).unwrap();
        let (res, _srv) = desc::image_d3d12(&img).unwrap();
        runner::try_create_texture(&res).unwrap_or_else(|e| panic!("{name}: {e} ({res:?})"));
    }
}

/// Prints signatures / PSV0 of named retail shaders (`UCL_SAMPLE_RPF`, `UCL_DUMP=a,b`).
#[test]
#[ignore]
fn dump_retail_interfaces() {
    let (Ok(path), Ok(names)) = (std::env::var("UCL_SAMPLE_RPF"), std::env::var("UCL_DUMP")) else { return };
    let data = std::fs::read(path).unwrap();
    for r in crate::gpu::pack::scan(&data, 0x40) {
        if !names.split(',').any(|n| r.name.contains(n)) {
            continue;
        }
        let blob = crate::gpu::pack::inflate(&data, &r).unwrap();
        let (i, o) = crate::gpu::dxbc::signatures(&blob);
        let sh = crate::gpu::xbox::parse(&blob).unwrap();
        println!("{} hw {:?}", r.name, sh.fssm.iter().map(|f| f.stage_label()).collect::<Vec<_>>());
        println!("  ISG1: {:?}", i.iter().map(|e| format!("{}@r{}:{:x} sv{} t{}", e.semantic(), e.register, e.mask, e.system_value, e.component_type)).collect::<Vec<_>>());
        println!("  OSG1: {:?}", o.iter().map(|e| format!("{}@r{}:{:x} sv{} t{}", e.semantic(), e.register, e.mask, e.system_value, e.component_type)).collect::<Vec<_>>());
        if let Some(parts) = crate::gpu::shader::container_parts(&blob) {
            if let Some(p) = parts.iter().find(|p| p.fourcc == "PSV0") {
                let d = &blob[p.offset..p.offset + p.size];
                println!("  PSV0 {:02x?}", &d[..d.len().min(60)]);
            }
        }
    }
}
