#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn console_reset_preserves_the_physical_initial_generation_capture() {
    let mut pins = vec![1u64];
    let hr = unsafe { forward_reset(0xC1, std::ptr::null_mut(), std::ptr::null_mut(), |_, _, _| {
        pins.clear();
        pins.push(2);
        S_OK
    }) };
    assert_eq!(hr, S_OK);
    assert_eq!(pins, [2], "the outer wrapper must not clear the physical Reset hook's new pin");
}

#[test]
fn layout_packs_parameters_in_order() {
    // RTS0 v2: consts b0 x19 | UAV u0 | UAV u1 | SRV t0
    let mut r = vec![2u32, 4, 24, 0, 0, 0];
    let pay = 24 + 4 * 12;
    r.extend([1, 0, pay as u32, 4, 0, pay as u32 + 12, 4, 0, pay as u32 + 24, 3, 0, pay as u32 + 36]);
    r.extend([0, 0, 19, 0, 0, 0, 1, 0, 0, 0, 0, 0]);
    let bytes: Vec<u8> = r.iter().flat_map(|w| w.to_le_bytes()).collect();
    let l = layout_from_blob(&bytes).unwrap();
    assert_eq!(l.params, vec![Param::Constants { at: 0, count: 19 }, Param::Descriptor { at: 76 }, Param::Descriptor { at: 84 }, Param::Descriptor { at: 92 }]);
    assert_eq!(l.size, 100);
    assert_eq!(l.inline, 0, "19 constants do not fit in user SGPRs: everything in the table");
}

/// The shader's own count of user SGPRs caps what goes inline: a shader built with four
/// (XboxBvhBuilder.dll's, whatever the root signature) takes every argument from the table.
#[test]
fn a_shader_with_four_user_sgprs_takes_every_argument_from_the_table() {
    // two root descriptors and 16 constants: by the rule alone the descriptors are inline
    let l = layout_from_blob(&rts0(&[(4, 0), (4, 0), (1, 16)])).unwrap();
    assert_eq!((l.size, l.inline), (80, 16));
    let args: Vec<u8> = (0..80u8).collect();
    assert_eq!(inline_for(&l, None), 16, "count not known: the rule");
    assert_eq!(inline_for(&l, Some(8)), 16, "four registers of arguments: the rule");
    assert_eq!(inline_for(&l, Some(20)), 16, "more registers than the rule uses: the rule");
    assert_eq!(inline_for(&l, Some(6)), 8, "two registers of arguments: one descriptor");
    assert_eq!(inline_for(&l, Some(7)), 8, "three: still one descriptor, a parameter stays whole");
    assert_eq!(inline_for(&l, Some(4)), 0, "s4 is not an argument: everything in the table");
    assert_eq!(inline_for(&l, Some(0)), 0, "no user SGPR at all");
    assert_eq!(user_data_for(&l, Some(4), &args, 0x7_0000_0100), vec![0x100, 7, 0, 0]);
    assert_eq!(user_data_for(&l, Some(8), &args, 0x7_0000_0100), user_data(&l, &args, 0x7_0000_0100));
}

/// RTS0 v2 of parameters (type: 0 table, 1 constants, 2–4 CBV / SRV / UAV; constant count)
fn rts0(params: &[(u32, u32)]) -> Vec<u8> {
    let n = params.len() as u32;
    let mut r = vec![2u32, n, 24, 0, 0, 0];
    let pay = 24 + 12 * n;
    for (k, &(ty, _)) in params.iter().enumerate() {
        r.extend([ty, 0, pay + 12 * k as u32]);
    }
    for &(_, count) in params {
        r.extend([0, 0, count]);
    }
    r.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Shaders that index the heaps set themselves get the heaps' addresses after their
/// arguments, the view heap's first; a compute shader without registers for them does not.
#[test]
fn heap_addresses_follow_the_arguments() {
    let layout = |flags: u32, p: &[(u32, u32)]| {
        let mut blob = rts0(p);
        blob[20..24].copy_from_slice(&flags.to_le_bytes());
        layout_from_blob(&blob).unwrap()
    };
    let heaps = [0x6000_0000, 0x6381_0000];
    // a table and two constants
    let args: Vec<u8> = [0x80u32, 5, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let gfx = |flags: u32| {
        let l = layout(flags, &[(0, 0), (1, 2)]);
        with_heaps(&l, None, user_data_gfx(&l, &args, 0x200), heaps)[8..].to_vec()
    };
    assert_eq!(gfx(1), [0x80, 5, 0]);
    assert_eq!(gfx(0x801), [0x80, 5, 0, 0x6381_0000]);
    assert_eq!(gfx(0x401), [0x80, 5, 0, 0x6000_0000]);
    assert_eq!(gfx(0xC01), [0x80, 5, 0, 0x6000_0000, 0x6381_0000]);
    let cs = |flags: u32, user: u32| {
        let l = layout(flags, &[(0, 0), (1, 2)]);
        with_heaps(&l, Some(user), user_data_for(&l, Some(user), &args, 0x200), heaps)[4..].to_vec()
    };
    assert_eq!(cs(0xC00, 9), [0x80, 5, 0, 0x6000_0000, 0x6381_0000]);
    assert_eq!(cs(0xC00, 8), [0x80, 5, 0, 0x6000_0000]);
    assert_eq!(cs(0xC00, 7), [0x80, 5, 0], "no register left");
    assert_eq!(cs(0, 9), [0x80, 5, 0]);
}

/// A blob whose constant count makes the arguments overflow u32 (0x4000_0000) or take
/// gigabytes (0x3FFF_FFFF: 0xFFFF_FFFC bytes, allocated at every Set*RootSignature) has no
/// layout; the largest one allowed still has one.
#[test]
fn a_huge_constant_count_has_no_layout() {
    assert!(layout_from_blob(&rts0(&[(1, 0x4000_0000)])).is_none());
    assert!(layout_from_blob(&rts0(&[(1, 0x3FFF_FFFF)])).is_none());
    assert!(layout_from_blob(&rts0(&[(4, 0), (1, 0xFFFF_FFFF)])).is_none());
    assert!(layout_from_blob(&rts0(&[(1, MAX_ARGS / 4), (0, 0)])).is_none());
    let l = layout_from_blob(&rts0(&[(1, MAX_ARGS / 4 - 3), (4, 0), (0, 0)])).unwrap();
    assert_eq!((l.size, l.inline), (MAX_ARGS, 0));
}

/// What the console's compiler does (its output on these root signatures): parameters in
/// user SGPRs s4… while each fits whole, the rest in the table from its start.
#[test]
fn arguments_that_fit_go_in_user_sgprs() {
    let inline = |p: &[(u32, u32)]| layout_from_blob(&rts0(p)).unwrap().inline;
    assert_eq!(inline(&[(4, 0)]), 8);
    assert_eq!(inline(&[(1, 2), (4, 0)]), 16);
    assert_eq!(inline(&[(0, 0)]), 4);
    assert_eq!(inline(&[(4, 0); 6]), 48);
    assert_eq!(inline(&[(1, 10), (4, 0)]), 48);
    assert_eq!(inline(&[(1, 11), (4, 0)]), 44, "the UAV goes to the table");
    assert_eq!(inline(&[(4, 0), (1, 11)]), 8, "the constants go to the table, whole");
    assert_eq!(inline(&[(1, 20), (4, 0)]), 0, "once one goes to the table, the rest follow");
    let l = layout_from_blob(&rts0(&[(1, 1), (4, 0), (1, 11)])).unwrap();
    let args: Vec<u8> = [7u32, 0x1000, 4].iter().flat_map(|w| w.to_le_bytes()).chain([0u8; 44]).collect();
    assert_eq!(user_data(&l, &args, 0x4_0000_0100), vec![0x100, 4, 0, 0, 7, 0x1000, 4]);
}

/// The same for a vertex / pixel shader: from s8, 24 SGPRs (the console compiler's output).
#[test]
fn graphics_arguments_go_in_user_sgprs_from_s8() {
    let inline = |p: &[(u32, u32)]| layout_from_blob(&rts0(p)).unwrap().inline_gfx;
    assert_eq!(inline(&[(1, 2), (2, 0), (0, 0)]), 20);
    assert_eq!(inline(&[(1, 22), (2, 0)]), 96);
    assert_eq!(inline(&[(1, 23), (2, 0)]), 92, "the CBV goes to the table");
    assert_eq!(inline(&[(1, 25), (2, 0)]), 0);
    let l = layout_from_blob(&rts0(&[(1, 2), (2, 0), (0, 0)])).unwrap();
    let args: Vec<u8> = [1u32, 2, 0x5000, 4, 0x80].iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(user_data_gfx(&l, &args, 0x200), vec![0x200, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0x5000, 4, 0x80]);
}

#[test]
fn mesh_arguments_go_in_user_sgprs_from_s16() {
    let inline = |p: &[(u32, u32)]| layout_from_blob(&rts0(p)).unwrap().inline_ms;
    assert_eq!(inline(&[(1, 2), (2, 0), (0, 0)]), 20);
    assert_eq!(inline(&[(1, 14), (2, 0)]), 64);
    assert_eq!(inline(&[(1, 15), (2, 0)]), 60);
    assert_eq!(inline(&[(1, 17), (2, 0)]), 0);
    let l = layout_from_blob(&rts0(&[(1, 2), (2, 0), (0, 0)])).unwrap();
    let args: Vec<u8> = [1u32, 2, 0x5000, 4, 0x80].iter().flat_map(|w| w.to_le_bytes()).collect();
    let got = user_data_ms(&l, &args, 0x7_0000_0200);
    assert_eq!(got[8], 0x200);
    assert_eq!(got[9], 7);
    assert_eq!(&got[16..], &[1, 2, 0x5000, 4, 0x80]);
}

#[test]
fn force_memory_based_abi_spills_all_parameters_and_strips_xbox_flags() {
    let mut blob = rts0(&[(1, 2), (2, 0), (0, 0)]);
    assert!(pc_root_signature_blob(&blob).is_none());
    let flags = CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | FORCE_MEMORY_BASED_ABI | 0x0200_0000;
    blob[20..24].copy_from_slice(&flags.to_le_bytes());
    let l = layout_from_blob(&blob).expect("layout");
    assert_eq!((l.size, l.inline, l.inline_gfx, l.inline_ms), (20, 0, 0, 0));
    assert_eq!(l.heaps, [true, false]);
    let pc = pc_root_signature_blob(&blob).expect("sanitized blob");
    assert_eq!(u32::from_le_bytes(pc[20..24].try_into().unwrap()), CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED);
    assert!(pc_root_signature_blob(&pc).is_none());

    // FORCE_COMPUTE_2_SPILL_AREA alone is stripped for PC without forcing memory-based ABI.
    let mut spill2 = rts0(&[(1, 2), (2, 0)]);
    spill2[20..24].copy_from_slice(&0x0200_0000u32.to_le_bytes());
    let l2 = layout_from_blob(&spill2).expect("layout2");
    assert_eq!((l2.inline, l2.inline_gfx, l2.inline_ms), (16, 16, 16));
    let pc2 = pc_root_signature_blob(&spill2).expect("sanitized spill2");
    assert_eq!(u32::from_le_bytes(pc2[20..24].try_into().unwrap()), 0);
}

#[test]
fn default_dispatch_heaps_binds_and_upgrades_missing_view_or_sampler() {
    // 0 heaps bound: binds both under heap_windows, or sampler alone when view == None.
    assert_eq!(default_dispatch_heaps(Some(0x10usize), Some(0x20), &[], false), Some((vec![0x10, 0x20], true)));
    assert_eq!(default_dispatch_heaps(None, Some(0x20usize), &[], false), Some((vec![0x20], true)));
    assert_eq!(default_dispatch_heaps(Some(0x10usize), None, &[], false), Some((vec![0x10], false)));
    assert_eq!(default_dispatch_heaps::<usize>(None, None, &[], false), None);
    // 1 view heap bound -> appends sampler heap; 1 sampler heap bound -> prepends view heap when needed.
    assert_eq!(default_dispatch_heaps(Some(0x10usize), Some(0x20), &[0x77], false), Some((vec![0x77, 0x20], true)));
    assert_eq!(default_dispatch_heaps(None, Some(0x20usize), &[0x77], false), Some((vec![0x77, 0x20], true)));
    assert_eq!(default_dispatch_heaps(Some(0x10usize), Some(0x20), &[0x99], true), Some((vec![0x10, 0x99], true)));
    assert_eq!(default_dispatch_heaps(None, Some(0x20usize), &[0x99], true), None);
    // Both heaps already bound -> no-op.
    assert_eq!(default_dispatch_heaps(Some(0x10usize), Some(0x20), &[0x10, 0x20], true), None);
}

#[test]
fn gpu_ensure_dispatch_heaps_binds_view_and_sampler_heaps() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let mk_heap = |ty| -> ID3D12DescriptorHeap {
            dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: ty,
                NumDescriptors: 8,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap()
        };
        let (view, sampler) = (mk_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), mk_heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER));

        // 0 heaps -> binds [view, sampler]; second call is a no-op.
        let (mut bound, mut has_sampler) = (Vec::new(), false);
        assert!(ensure_dispatch_heaps_with(&list, &mut bound, &mut has_sampler, Some(view.clone()), Some(sampler.clone())));
        assert_eq!((bound.len(), has_sampler), (2, true));
        assert!(!ensure_dispatch_heaps_with(&list, &mut bound, &mut has_sampler, Some(view.clone()), Some(sampler.clone())));

        // Clearing via SetDescriptorHeaps(&[]) resets state; !heap_windows (view == None) still binds sampler.
        list.SetDescriptorHeaps(&[]);
        bound.clear();
        has_sampler = false;
        assert!(ensure_dispatch_heaps_with(&list, &mut bound, &mut has_sampler, None, Some(sampler.clone())));
        assert_eq!((bound.len(), has_sampler), (1, true));

        // 1 view heap alone upgrades to [view, sampler]; 1 sampler alone upgrades to [view, sampler].
        list.SetDescriptorHeaps(&[Some(view.clone())]);
        bound = vec![view.clone()];
        has_sampler = false;
        assert!(ensure_dispatch_heaps_with(&list, &mut bound, &mut has_sampler, Some(view.clone()), Some(sampler.clone())));
        assert_eq!((bound.len(), has_sampler), (2, true));

        list.SetDescriptorHeaps(&[Some(sampler.clone())]);
        bound = vec![sampler.clone()];
        has_sampler = true;
        assert!(ensure_dispatch_heaps_with(&list, &mut bound, &mut has_sampler, Some(view.clone()), Some(sampler.clone())));
        assert_eq!((bound.len(), has_sampler), (2, true));

        list.Close().unwrap();
    }
}

#[test]
fn sharded_layouts_preserve_concurrent_and_reused_root_signatures() {
    let (rs_a, rs_b) = (0x7C01_1001usize, 0x7C01_1002usize);
    note_root_signature(rs_a, &rts0(&[(1, 4)]));
    note_root_signature(rs_b, &rts0(&[(4, 0), (1, 8)]));

    let la = layout_of(rs_a).expect("rs_a layout");
    let lb = layout_of(rs_b).expect("rs_b layout");
    assert_eq!(la.params, vec![Param::Constants { at: 0, count: 4 }]);
    assert_eq!(lb.params, vec![Param::Descriptor { at: 0 }, Param::Constants { at: 8, count: 8 }]);
    assert!(!same_layout(&Some(la.clone()), &Some(lb)));

    // Replacing a reused root signature address produces a distinct Arc<Layout>.
    note_root_signature(rs_a, &rts0(&[(1, 4)]));
    let la2 = layout_of(rs_a).expect("reused rs_a layout");
    assert!(!same_layout(&Some(la), &Some(la2)));
}

fn build_rts0_with_tables(version: u32, tables: &[&[(u32, u32, u32)]]) -> Vec<u8> {
    let n = tables.len() as u32;
    let param_off = 24u32;
    let pay_base = param_off + 12 * n;
    let ranges_base = pay_base + 8 * n;
    let stride = if version == 1 { 20u32 } else { 24u32 };
    let mut r = vec![version, n, param_off, 0, 0, 0];
    for k in 0..n {
        r.extend([0u32, 0, pay_base + 8 * k]);
    }
    let mut cur_range_off = ranges_base;
    for ranges in tables {
        r.extend([ranges.len() as u32, cur_range_off]);
        cur_range_off += ranges.len() as u32 * stride;
    }
    for ranges in tables {
        for &(range_type, num_desc, offset) in *ranges {
            if version == 1 {
                r.extend([range_type, num_desc, 0, 0, offset]);
            } else {
                r.extend([range_type, num_desc, 0, 0, 0, offset]);
            }
        }
    }
    r.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn rts0_table_view_slots_parse_v1_and_v2_ranges() {
    // Table 0: CBV(3) + SRV(4) with OFFSET_APPEND -> 7 slots
    // Table 1: Sampler(8) -> 0 slots (samplers skipped)
    // Table 2: SRV(2) at explicit offset 10 -> 12 slots
    // Table 3: Unbounded SRV(u32::MAX) at 0 -> UNBOUNDED_TABLE_SCAN_SLOTS (8)
    // Table 4: Huge CBV/SRV(128) -> clamped to MAX_TABLE_SCAN_SLOTS (32)
    let tables: &[&[(u32, u32, u32)]] = &[
        &[(2, 3, u32::MAX), (0, 4, u32::MAX)],
        &[(3, 8, u32::MAX)],
        &[(0, 2, 10)],
        &[(0, u32::MAX, 0)],
        &[(0, 128, 0)],
    ];
    for version in [1u32, 2u32] {
        let blob = build_rts0_with_tables(version, tables);
        let (_, _, slots) = layout_metadata_from_blob(&blob).expect("table metadata");
        assert_eq!(slots, vec![7, 0, 12, 8, 32], "version {version}");
    }
}

fn remap_trace(layout: &Layout, args: &[u8]) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut reads = Vec::new();
    let mut visits = Vec::new();
    layout.scan_remap_tables(
        args,
        |start, dst| {
            assert_eq!(dst.len() % 32, 0);
            reads.push((start, dst.len()));
            for (i, slot) in dst.chunks_exact_mut(32).enumerate() {
                slot[..8].copy_from_slice(&((start + i * 32) as u64).to_le_bytes());
            }
        },
        |src| {
            for slot in src.chunks_exact(32) {
                visits.push(u64::from_le_bytes(slot[..8].try_into().unwrap()) as usize);
            }
        },
    );
    (reads, visits)
}

#[test]
fn remap_tables_use_complete_view_ranges_only() {
    for version in [1, 2] {
        let blob = build_rts0_with_tables(version, &[
            &[(3, 4, 0), (3, 1, u32::MAX)],
            &[(2, 1, 15), (0, 3, 4), (1, 2, u32::MAX), (0, 6, 6), (0, 2, 14)],
            &[(0, 128, 0)],
            &[(1, 1, 255)],
        ]);
        let (layout, _, slots) = layout_metadata_from_blob(&blob).unwrap();
        assert_eq!(slots, [0, 16, 32, 32], "sparse hints are independent");
        let args: Vec<_> = [8u32, 4096, 8192, 16384].into_iter().flat_map(u32::to_le_bytes).collect();
        let (reads, visits) = remap_trace(&layout, &args);
        assert_eq!(reads, [(4096 + 4 * 32, 12 * 32), (8192, 128 * 32), (16384 + 255 * 32, 32)]);
        let mut want: Vec<_> = (4..12).chain(14..16).map(|i| 4096 + 32 * i).collect();
        want.extend((0..128).map(|i| 8192 + 32 * i));
        want.push(16384 + 255 * 32);
        assert_eq!(visits, want);
        assert!(remap_trace(&layout, &args[..7]).0.is_empty());
        assert!(remap_trace(&layout, &[0; 16]).0.is_empty());
    }
}

#[test]
fn remap_tables_conservative_for_incomplete_or_unbounded_ranges() {
    let full = |l: &Layout| {
        assert!(l.remap_tables.is_none());
        let (reads, visits) = remap_trace(l, &64u32.to_le_bytes());
        assert_eq!(reads, [(64, 8192)]);
        assert_eq!(visits, (0..256).map(|i| 64 + i * 32).collect::<Vec<_>>());
    };
    full(&Layout { params: vec![Param::Table { at: 0 }], ..Default::default() });
    full(&layout_from_blob(&build_rts0_with_tables(2, &[&[(0, 256, 0)]])).unwrap());
    let mut alias = build_rts0_with_tables(1, &[&[(3, 1, 0)]]);
    alias[28..32].copy_from_slice(&1u32.to_le_bytes());
    alias[40..44].copy_from_slice(&24u32.to_le_bytes());
    full(&layout_from_blob(&alias[..44]).unwrap());
    alias[40..44].copy_from_slice(&36u32.to_le_bytes());
    full(&layout_from_blob(&alias).unwrap());
    for version in [1, 2] {
        let mut direct = build_rts0_with_tables(version, &[&[(0, 3, 0)]]);
        direct[20..24].copy_from_slice(&0x400u32.to_le_bytes());
        full(&layout_from_blob(&direct).unwrap());
        for ranges in [
            vec![], vec![(3, 1, 0), (0, 1, 0)], vec![(0, u32::MAX, 0)], vec![(0, 0, 0)],
            vec![(0, 2, 255)], vec![(0, 4, u32::MAX - 2)], vec![(4, 8, 0)], vec![(3, 1, 0); 65],
        ] {
            let b = build_rts0_with_tables(version, &[&ranges]);
            full(&layout_from_blob(&b).unwrap());
        }
        let blob = build_rts0_with_tables(version, &[&[(3, 1, 0), (3, 2, 1)]]);
        for end in 36..blob.len() {
            full(&layout_from_blob(&blob[..end]).unwrap());
        }
        for (off, value) in [(0, 7u32), (24, 19), (32, u32::MAX), (40, u32::MAX), (40, 4)] {
            let mut malformed = blob.clone();
            malformed[off..off + 4].copy_from_slice(&value.to_le_bytes());
            full(&layout_from_blob(&malformed).unwrap());
        }
    }
}

#[test]
fn remap_tables_keep_distinct_bindings_and_fresh_reads() {
    let mut blob = build_rts0_with_tables(2, &[&[(0, 2, 0)], &[(1, 3, 0)]]);
    let args = [64u32.to_le_bytes(), 64u32.to_le_bytes()].concat();
    let layout = layout_from_blob(&blob).unwrap();
    let mut id = 0u8;
    let mut visits = vec![];
    layout.scan_remap_tables(&args, |_, data| { id += 1; data.fill(id); }, |v| visits.push((v[0], v.len())));
    assert_eq!(visits, [(1, 64), (2, 96)]);
    // First parameter is a root descriptor. The second table now begins at byte 8.
    blob[24..28].copy_from_slice(&2u32.to_le_bytes());
    let layout = layout_from_blob(&blob).unwrap();
    let args = [0u32, 8, 128].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    assert_eq!(remap_trace(&layout, &args).0, [(128, 96)]);
}

#[test]
fn uav_tables_visit_only_declared_uav_ranges_with_real_slot_base() {
    let blob = build_rts0_with_tables(2, &[
        &[(0, 4, 0), (1, 2, 4), (0, 3, u32::MAX), (1, 1, u32::MAX)],
        &[(0, 8, 0)],
    ]);
    let layout = layout_from_blob(&blob).unwrap();
    let args = [1024u32.to_le_bytes(), 2048u32.to_le_bytes()].concat();
    let mut visited = Vec::new();
    let mut reads = Vec::new();
    layout.scan_uav_tables(
        &args,
        |offset, dst| {
            reads.push((offset, dst.len()));
            dst.fill(0);
        },
        |slot_base, slice| {
            visited.push((slot_base, slice.len() / 32));
        },
    );
    assert_eq!(reads, vec![(1024 + 4 * 32, 6 * 32)], "must read only spanning UAV range");
    assert_eq!(visited, vec![(4, 2), (9, 1)], "must visit ONLY declared kind==1 UAV slots with real slot base");
}

#[test]
fn close_failure_detail_records_first_case_and_counts_all() {
    let _guard = super::super::list_x::CLOSE_FAILURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let prev = super::super::list_x::snapshot_close_failures_for_test();
    super::super::list_x::restore_close_failures_for_test((0, None));
    let n1 = super::super::list_x::note_close_failure_detail("console_list", 0x1234, 0, 0x8007_0057u32 as i32);
    let n2 = super::super::list_x::note_close_failure_detail("dma_list", 0x5678, 3, 0x8000_4005u32 as i32);
    assert_eq!(n1, 1);
    assert_eq!(n2, 2);
    assert_eq!(super::super::list_x::close_failures(), 2);
    let first = super::super::list_x::first_close_failure().expect("first close failure recorded");
    assert!(first.contains("console_list"), "{first}");
    assert!(first.contains("0x1234"), "{first}");
    assert!(first.contains("type=0"), "{first}");
    assert!(first.contains("0x80070057"), "{first}");
    super::super::list_x::restore_close_failures_for_test(prev);
}
