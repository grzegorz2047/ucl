#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn the_switch_takes_frames_and_seconds() {
    assert_eq!(parse("3"), Some(Config { frames: 3, after: Duration::ZERO }));
    assert_eq!(parse(" 3 , 200 "), Some(Config { frames: 3, after: Duration::from_secs(200) }));
    assert_eq!(parse("2,2.5"), Some(Config { frames: 2, after: Duration::from_millis(2500) }));
    assert_eq!(parse("100"), Some(Config { frames: FRAMES_MOST, after: Duration::ZERO }), "16 frames at most");
    for bad in ["0", "", "x", "3,x", "3,-1", "3,inf", "3,1,2", "-3"] {
        assert_eq!(parse(bad), None, "{bad:?}");
    }
}

/// A list takes its queries a block at a time; a call needs one query, a list's first call two.
#[test]
fn queries_come_in_blocks_until_the_heap_is_used_up() {
    let mut runs = Vec::new();
    let mut blocks = vec![Some(128), Some(512), None].into_iter();
    let mut take = || blocks.next().unwrap();
    let got: Vec<Option<u32>> = (0..2 * BLOCK + 1).map(|_| next_query(&mut runs, &mut take)).collect();
    assert_eq!(got[0], Some(128));
    assert_eq!(got[BLOCK as usize - 1], Some(128 + BLOCK - 1));
    assert_eq!(got[BLOCK as usize], Some(512), "a new block");
    assert_eq!(got[2 * BLOCK as usize - 1], Some(512 + BLOCK - 1));
    assert_eq!(got[2 * BLOCK as usize], None, "the heap is used up");
    assert_eq!(runs, vec![(128, BLOCK), (512, BLOCK)]);
}

fn op(kind: Kind, a: u64, size: [u32; 3]) -> Op {
    Op { program: Program { kind, a, b: 0, pso: 0 }, size, indirect: false }
}

/// Stamps become ns by their queue's clock; programs add up over the frames and keep their
/// longest call; stamps not written or out of order do not count.
#[test]
fn intervals_add_up_by_program_and_by_submit() {
    let (cs, other) = (op(Kind::Compute, 0xc5, [80, 45, 1]), op(Kind::Graphics, 0x75, [3, 1, 0]));
    let big = Op { size: [160, 90, 1], ..cs };
    // 10 MHz: a tick is 100 ns
    let frame = |present: u64, calls: Vec<(Op, u64, u64)>, more: Vec<(Op, u64, u64)>| FrameRead {
        present,
        wall: Duration::from_millis(200),
        unmeasured: 0,
        dropped: 0,
        submits: vec![
            SubmitRead { ty: D3D12_COMMAND_LIST_TYPE_DIRECT, hz: 10_000_000, lists: 2, bare: 1, calls },
            SubmitRead { ty: D3D12_COMMAND_LIST_TYPE_COMPUTE, hz: 10_000_000, lists: 1, bare: 0, calls: more },
        ],
    };
    let frames = vec![
        // one query between two calls: [1000, 1100] [1100, 1400]
        frame(10, vec![(cs, 1000, 1100), (big, 1100, 1400), (other, 1400, 1450)], vec![(cs, 2000, 2010), (cs, 0, 2020), (cs, 2030, 2025)]),
        frame(11, vec![(cs, 5000, 5100)], vec![]),
    ];
    let (totals, sums) = summarize(&frames);
    let t = &totals[&cs.program];
    assert_eq!((t.calls, t.ns, t.max, t.size), (4, (100 + 300 + 10 + 100) * 100, 30_000, [160, 90, 1]));
    assert_eq!(totals[&other.program].ns, 5_000);
    let s = &sums[0];
    assert_eq!((s.calls, s.ns, s.pending, s.bad, s.bare), (4, 46_000, 1, 1, 1));
    assert_eq!(s.submits, vec![(D3D12_COMMAND_LIST_TYPE_DIRECT.0, 2, 3, 45_000), (D3D12_COMMAND_LIST_TYPE_COMPUTE.0, 1, 1, 1_000)]);
    assert_eq!(s.span, Some((2010 - 1000) * 100), "first to last stamp");
    assert_eq!(sums[1].ns, 10_000);
    // a queue of another clock: no span across them
    let mut odd = frame(12, vec![(cs, 1, 2)], vec![(cs, 1, 2)]);
    odd.submits[1].hz = 1_000;
    assert_eq!(summarize(&[odd]).1[0].span, None);
}

/// The table: by ms per frame, most first (ties: more calls); each row names the shader as
/// the target dump does and the costliest call's size.
#[test]
fn the_table_ranks_programs_by_time() {
    let mut t = HashMap::new();
    let p = |kind: Kind, a: u64, pso: usize| Program { kind, a, b: if kind == Kind::Graphics { 0x99 } else { 0 }, pso };
    let (x, y, z, w) = (p(Kind::Compute, 1, 0), p(Kind::Graphics, 2, 0), p(Kind::Mesh("GS"), 3, 0), p(Kind::Pc, 0, 0x40));
    t.insert(x, Total { calls: 2, ns: 500, max: 400, size: [8, 4, 1], indirect: false, ..Default::default() });
    t.insert(y, Total { calls: 9, ns: 900, max: 100, size: [3, 2, 0], indirect: false, ..Default::default() });
    t.insert(z, Total { calls: 3, ns: 500, max: 200, size: [64, 0, 0], indirect: true, ..Default::default() });
    t.insert(w, Total { calls: 1, ns: 50, max: 50, size: [1, 0, 0], indirect: true, ..Default::default() });
    let order: Vec<Program> = ranked(&t, 10).into_iter().map(|r| r.0).collect();
    assert_eq!(order, vec![y, z, x, w]);
    assert_eq!(ranked(&t, 2).len(), 2);
    let wave = |h: u64| (h == 1).then_some("wave64 split in halves");
    assert_eq!(program_text(&x, &wave), format!("compute {}, wave64 split in halves", shader_text("cs", 1)));
    assert!(shader_text("cs", 1).starts_with(&format!("cs {:016x} (dump hash 0000000000000001)", super::super::real::shader_key_of_hash(1))));
    assert_eq!(program_text(&y, &wave), format!("graphics {}, {}", shader_text("vs", 2), shader_text("ps", 0x99)));
    assert_eq!(program_text(&z, &wave), format!("mesh two-pass {}, no ps", shader_text("gs", 3)));
    assert_eq!(program_text(&w, &wave), "PC pipeline 0x40");
    assert_eq!(size_text(Kind::Compute, [8, 4, 1], false), "8x4x1 groups");
    assert_eq!(size_text(Kind::Graphics, [3, 2, 0], false), "3 vertices or indices x 2 instances");
    assert_eq!(size_text(Kind::Mesh("GS"), [64, 0, 0], true), "ExecuteIndirect, max count 64");
    assert_eq!(size_text(Kind::MeshBatch, [12, 0, 0], false), "12 draws");
    assert_eq!(program_text(&p(Kind::MeshBatch, 0, 0), &wave), "mesh two-pass compute passes of deferred draws (all programs)");
    let c = Config { frames: 2, after: Duration::ZERO };
    let frames = vec![FrameRead {
        present: 7,
        wall: Duration::from_millis(5),
        unmeasured: 3,
        dropped: 0,
        submits: vec![SubmitRead { ty: D3D12_COMMAND_LIST_TYPE_DIRECT, hz: 1_000_000_000, lists: 1, bare: 0, calls: vec![(op(Kind::Compute, 1, [2, 1, 1]), 10, 2_000_010)] }],
    }];
    let l = lines(&frames, &c, false, 1 << 17, &wave);
    assert!(l.iter().any(|s| s.contains("ran out: 3 call(s)")), "{l:#?}");
    assert!(l.iter().any(|s| s.contains("#0 direct 1 lists 1 calls 2.000 ms")), "{l:#?}");
    let row = l.last().unwrap();
    assert!(
        row.starts_with(" 1.    2.000 ms/frame  [direct] compute cs ")
            && row.ends_with(": 1 calls (1.0/frame), call mean 2.000 / p50 2.000 / p95 2.000 / max 2.000 ms (2x1x1 groups)"),
        "{row}"
    );
}

#[test]
fn percentiles_expose_spike_victims_separately_from_median_and_p95() {
    assert_eq!(sample_percentiles_ns(&[]), (0, 0, 0, 0));
    assert_eq!(sample_percentiles_ns(&[42]), (42, 42, 42, 42));
    assert_eq!(sample_percentiles_ns(&[30, 10]), (20, 20, 30, 30));
    assert_eq!(sample_percentiles_ns(&[100, 10, 50]), (53, 50, 100, 100));
    // 24 tiny calls (10 us) + 1 huge overlap spike (56.3 ms): p50 and p95 stay at 10 us while max/mean spike.
    let mut spike = vec![10_000u64; 24];
    spike.push(56_300_000);
    let (mean, p50, p95, max) = sample_percentiles_ns(&spike);
    assert_eq!(p50, 10_000);
    assert_eq!(p95, 10_000);
    assert_eq!(max, 56_300_000);
    assert_eq!(mean, (24 * 10_000 + 56_300_000) / 25);
    // 20 sorted values 1..=20: nearest-rank p95 is 19.
    let ramp: Vec<u64> = (1..=20).rev().collect();
    assert_eq!(sample_percentiles_ns(&ramp), (10, 10, 19, 20));
}

#[test]
fn per_queue_totals_overlap_and_percentiles_are_reported() {
    let cs_direct = op(Kind::Compute, 0x11, [16, 1, 1]);
    let cs_async = op(Kind::Compute, 0x22, [1, 1, 1]);
    let cs_shared = op(Kind::Compute, 0x33, [8, 8, 1]);
    // 1 GHz: 1 tick == 1 ns
    let hz = 1_000_000_000;
    let frames = vec![
        FrameRead {
            present: 20,
            wall: Duration::from_millis(12),
            unmeasured: 0,
            dropped: 0,
            submits: vec![
                SubmitRead {
                    ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    hz,
                    lists: 1,
                    bare: 0,
                    calls: vec![
                        (cs_direct, 1_000_000, 4_000_000),
                        (cs_shared, 4_000_000, 5_000_000),
                    ],
                },
                SubmitRead {
                    ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    hz,
                    lists: 1,
                    bare: 0,
                    calls: vec![
                        (cs_async, 1_500_000, 1_600_000),
                        (cs_async, 1_600_000, 1_700_000),
                        (cs_async, 1_700_000, 7_700_000),
                        (cs_shared, 7_700_000, 8_700_000),
                    ],
                },
            ],
        },
        FrameRead {
            present: 21,
            wall: Duration::from_millis(10),
            unmeasured: 0,
            dropped: 0,
            submits: vec![SubmitRead {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                hz,
                lists: 1,
                bare: 0,
                calls: vec![(cs_direct, 10_000_000, 12_000_000)],
            }],
        },
    ];
    let (totals, sums) = summarize(&frames);
    assert_eq!(sums[0].direct_calls, 2);
    assert_eq!(sums[0].direct_ns, 4_000_000);
    assert_eq!(sums[0].direct_span, Some(4_000_000));
    assert_eq!(sums[0].compute_calls, 4);
    assert_eq!(sums[0].compute_ns, 7_200_000);
    assert_eq!(sums[0].compute_span, Some(7_200_000));
    assert_eq!(sums[0].span, Some(7_700_000));
    assert_eq!(queue_label(totals[&cs_direct.program].direct_calls, totals[&cs_direct.program].compute_calls), "direct");
    assert_eq!(queue_label(totals[&cs_async.program].direct_calls, totals[&cs_async.program].compute_calls), "compute");
    assert_eq!(queue_label(totals[&cs_shared.program].direct_calls, totals[&cs_shared.program].compute_calls), "direct+compute");
    let c = Config { frames: 2, after: Duration::ZERO };
    let wave = |_: u64| None;
    let out = lines_with_mode(&frames, &c, false, 1 << 17, &wave, true, 5, 1);
    assert!(out.iter().any(|l| l.contains("sync mode (UCL_GPU_TIMES_SYNC=1): 5 submit(s) drained, 1 skipped")), "{out:#?}");
    assert!(
        out.iter().any(|l| l.contains("frame ending at present 20: queues: direct 4.00 ms (2 calls, span 4.00 ms), compute 7.20 ms (4 calls, span 7.20 ms), cross-queue overlap 3.50 ms")),
        "{out:#?}"
    );
    assert!(
        out.iter().any(|l| l.contains("per-queue average over 2 frame(s): direct 3.00 ms/frame (1.5 calls/frame), compute 3.60 ms/frame (2.0 calls/frame), sum 6.60 ms/frame")),
        "{out:#?}"
    );
    assert!(out.iter().any(|l| l.contains("[compute]") && l.contains("call mean 2.067 / p50 0.100 / p95 6.000 / max 6.000 ms")), "{out:#?}");
    assert!(out.iter().any(|l| l.contains("[direct+compute]") && l.contains("call mean 1.000 / p50 1.000 / p95 1.000 / max 1.000 ms")), "{out:#?}");
}

#[test]
fn cross_queue_overlap_intersects_merged_intervals_for_disconnected_direct_calls() {
    // Direct runs [1, 3] and [9, 11] ms while compute runs [1, 3] ms:
    // summed calls (6 ms) - first-to-last span (10 ms) would falsely report 0 ms,
    // whereas merged-interval intersection reports the true 2.00 ms overlap.
    let hz = 1_000_000_000;
    let d = op(Kind::Graphics, 0x10, [3, 1, 1]);
    let c = op(Kind::Compute, 0x20, [1, 1, 1]);
    let frame = FrameRead {
        present: 42,
        wall: Duration::from_millis(12),
        unmeasured: 0,
        dropped: 0,
        submits: vec![
            SubmitRead {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                hz,
                lists: 1,
                bare: 0,
                calls: vec![
                    (d, 1_000_000, 3_000_000),
                    (d, 9_000_000, 11_000_000),
                ],
            },
            SubmitRead {
                ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                hz,
                lists: 1,
                bare: 0,
                calls: vec![(c, 1_000_000, 3_000_000)],
            },
        ],
    };
    let frames = [frame];
    let (_, sums) = summarize(&frames);
    assert_eq!(sums[0].span, Some(10_000_000));
    assert_eq!(sums[0].cross_queue_overlap, Some(2_000_000));
    let out = lines(&frames, &Config { frames: 1, after: Duration::ZERO }, false, 1 << 16, &|_| None);
    assert!(
        out.iter().any(|l| l.contains("cross-queue overlap 2.00 ms")),
        "expected true 2.00 ms interval intersection overlap:\n{out:#?}"
    );

    // Different queue clocks must report n/a instead of comparing uncalibrated ticks.
    let diff_clock = FrameRead {
        present: 43,
        wall: Duration::from_millis(12),
        unmeasured: 0,
        dropped: 0,
        submits: vec![
            SubmitRead { ty: D3D12_COMMAND_LIST_TYPE_DIRECT, hz: 1_000_000_000, lists: 1, bare: 0, calls: vec![(d, 1_000_000, 3_000_000)] },
            SubmitRead { ty: D3D12_COMMAND_LIST_TYPE_COMPUTE, hz: 500_000_000, lists: 1, bare: 0, calls: vec![(c, 500_000, 1_500_000)] },
        ],
    };
    let (_, sums_diff) = summarize(&[diff_clock]);
    assert_eq!(sums_diff[0].cross_queue_overlap, None);
}

#[test]
fn compute_split_reports_per_queue_totals_and_percentiles() {
    let p_direct = Program { kind: Kind::Compute, a: 0x101, b: 0, pso: 0 };
    let p_async = Program { kind: Kind::Compute, a: 0x202, b: 0, pso: 0 };
    let hz = 1_000_000_000;
    let submits = vec![
        SplitSubmitRead {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            hz,
            calls: vec![(p_direct, 100, 100_100, 2_100_100)],
        },
        SplitSubmitRead {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            hz,
            calls: vec![
                (p_async, 10, 110, 100_110),
                (p_async, 200, 300, 100_300),
                (p_async, 400, 500, 5_000_500),
                (p_async, 0, 10, 20),
            ],
        },
    ];
    let wave = |_: u64| None;
    let out = compute_split_lines(&submits, 1, &wave);
    assert_eq!(out.len(), 3, "{out:#?}");
    assert!(out[0].contains("direct lead=0.100 dispatch=2.000 ms/frame (1 pairs), compute lead=0.000 dispatch=5.200 ms/frame (3 pairs)"), "{out:#?}");
    assert!(out[1].contains("[compute]") && out[1].contains("(call mean 1.733 / p50 0.100 / p95 5.000 / max 5.000 ms) pairs=3 invalid=1"), "{out:#?}");
    assert!(out[2].contains("[direct]") && out[2].contains("(call mean 2.000 / p50 2.000 / p95 2.000 / max 2.000 ms) pairs=1 invalid=0"), "{out:#?}");
}

#[test]
fn sync_flag_defaults_off_and_isolates_calls_with_uav_barriers() {
    assert!(!parse_sync_flag(None));
    assert!(!parse_sync_flag(Some("")));
    assert!(!parse_sync_flag(Some("0")));
    assert!(!parse_sync_flag(Some("true")));
    assert!(parse_sync_flag(Some("1")));
    assert!(parse_sync_flag(Some(" 1 ")));

    let c = op(Kind::Compute, 0xc5, [1, 1, 1]);
    // Normal mode shares the boundary timestamp and emits no UAV barriers.
    let mut rec_normal = Rec::default();
    let events_normal: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
    let mut next_q = 0u32;
    for _ in 0..2 {
        assert!(open_state(
            &mut rec_normal,
            c,
            false,
            false,
            || events_normal.borrow_mut().push("uav"),
            |_| {
                events_normal.borrow_mut().push("stamp");
                let q = next_q;
                next_q += 1;
                Some(q)
            },
        ));
        assert!(shut_state(
            &mut rec_normal,
            false,
            || events_normal.borrow_mut().push("uav"),
            |_| {
                events_normal.borrow_mut().push("stamp");
                let q = next_q;
                next_q += 1;
                Some(q)
            },
        ));
    }
    assert_eq!(*events_normal.borrow(), vec!["stamp", "stamp", "stamp"]);
    assert_eq!(rec_normal.spans[0].start, 0);
    assert_eq!(rec_normal.spans[0].end, 1);
    assert_eq!(rec_normal.spans[1].start, 1);
    assert_eq!(rec_normal.spans[1].end, 2);

    // Sync mode emits UAV barriers before start and before end and never reuses end as next start.
    let mut rec_sync = Rec::default();
    let events_sync: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
    let mut next_sync_q = 0u32;
    for _ in 0..2 {
        assert!(open_state(
            &mut rec_sync,
            c,
            true,
            true,
            || events_sync.borrow_mut().push("uav"),
            |_| {
                events_sync.borrow_mut().push("stamp");
                let q = next_sync_q;
                next_sync_q += 1;
                Some(q)
            },
        ));
        assert!(shut_state(
            &mut rec_sync,
            true,
            || events_sync.borrow_mut().push("uav"),
            |_| {
                events_sync.borrow_mut().push("stamp");
                let q = next_sync_q;
                next_sync_q += 1;
                Some(q)
            },
        ));
    }
    assert_eq!(*events_sync.borrow(), vec!["uav", "stamp", "uav", "stamp", "uav", "stamp", "uav", "stamp"]);
    assert_eq!(rec_sync.spans[0].start, 0);
    assert_eq!(rec_sync.spans[0].dispatch, Some(0));
    assert_eq!(rec_sync.spans[0].end, 1);
    assert_eq!(rec_sync.spans[1].start, 2);
    assert_eq!(rec_sync.spans[1].dispatch, Some(2));
    assert_eq!(rec_sync.spans[1].end, 3);
    assert_eq!(rec_sync.last, None);
}

/// On a D3D12 device (WARP if no other): two dispatches on a list stamped as the switch
/// stamps them get two intervals that share their middle query, both read back in order.
#[test]
fn two_dispatches_get_two_intervals() {
    check_dispatch_intervals(false);
}

#[test]
fn compute_split_keeps_call_count_and_resolves_the_middle_timestamp() {
    assert_eq!(split_ns(100, 103, 110, 1_000_000), Some((3000, 7000)));
    assert_eq!(split_ns(100, 100, 110, 1_000_000), Some((0, 10000)));
    for (a, b, c, hz) in [(0, 2, 3, 10), (1, 0, 3, 10), (1, 3, 2, 10), (1, 2, 3, 0)] {
        assert_eq!(split_ns(a, b, c, hz), None);
    }
    check_dispatch_intervals(true);
}

fn check_dispatch_intervals(split: bool) {
    use crate::gpu::{fence, recomp::runner::skip_test};
    use std::mem::transmute_copy;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    if crate::gpu::recomp::dxc::location().is_err() {
        skip_test("no DXC");
        return;
    }
    let src = "[RootSignature(\"RootFlags(0)\")]\n[numthreads(64, 1, 1)]\nvoid main() {}\n";
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_0", &[]).unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).unwrap();
        let cs = D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() };
        let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: cs, ..Default::default() }).unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, &pso).unwrap();
        list.SetComputeRootSignature(&rs);
        let heap = Heap::make(&dev, 4 * BLOCK).unwrap();
        let raw = list.as_raw();
        let mut r = Rec::default();
        let c = op(Kind::Compute, 0xc5, [1024, 1, 1]);
        for _ in 0..2 {
            assert!(open_with_split(&heap, &mut r, raw, c, split));
            list.Dispatch(1024, 1, 1);
            assert!(shut(&heap, &mut r, raw));
        }
        assert_eq!(r.spans.len(), 2);
        assert_eq!(r.spans[0].end, r.spans[1].start, "one query between the two calls");
        if split {
            assert_eq!(r.spans[0].dispatch, Some(0));
            assert_eq!(r.spans[1].dispatch, Some(2));
            assert_eq!(r.runs, vec![(0, 4)]);
        } else {
            assert_eq!(r.runs, vec![(0, 3)]);
            assert!(r.spans.iter().all(|s| s.dispatch.is_none()));
        }
        assert_eq!(resolve(&heap, &mut r, raw), 0);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&done, 1).unwrap();
        fence::wait(&done, 1, &dev, None, 10_000).unwrap();
        let hz = frequency(queue.as_raw());
        assert!(hz > 0);
        let spans = r.closed.take().unwrap();
        if split {
            for s in &spans {
                assert!(split_ns(heap.word(s.start), heap.word(s.dispatch.unwrap()), heap.word(s.end), hz).is_some());
            }
        }
        let read = FrameRead {
            present: 1,
            wall: Duration::ZERO,
            unmeasured: 0,
            dropped: 0,
            submits: vec![SubmitRead { ty, hz, lists: 1, bare: 0, calls: spans.iter().map(|s| (s.op, heap.word(s.start), heap.word(s.end))).collect() }],
        };
        for s in &spans {
            assert!(matches!(stamps(heap.word(s.start), heap.word(s.end)), Stamps::Span(_)), "{} {}", heap.word(s.start), heap.word(s.end));
        }
        let (totals, sums) = summarize(&[read]);
        assert_eq!((sums[0].calls, sums[0].pending, sums[0].bad), (2, 0, 0));
        assert_eq!(totals[&c.program].calls, 2);
        println!("two dispatches: {} ns in all at {hz} Hz", totals[&c.program].ns);
    }
}
