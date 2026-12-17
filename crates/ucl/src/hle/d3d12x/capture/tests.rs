#![cfg(feature = "t-d3d12x-misc")]
use super::*;

fn draw(pso: usize, targets: &[usize], root: Vec<RootArg>) -> Op {
    Op::Work(Box::new(Work {
        kind: WorkKind::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 },
        pso,
        gfx: true,
        targets: targets.to_vec(),
        dsv: None,
        root,
        delta: false,
        heaps: [0x1000, 0x8000],
        views: Vec::new(),
        outcome: None,
    }))
}

fn dispatch(pso: usize, root: Vec<RootArg>) -> Op {
    Op::Work(Box::new(Work {
        kind: WorkKind::Dispatch([4, 4, 1]),
        pso,
        gfx: false,
        targets: Vec::new(),
        dsv: None,
        root,
        delta: false,
        heaps: [0; 2],
        views: Vec::new(),
        outcome: None,
    }))
}

fn c(i: u32, w: u32) -> RootArg {
    RootArg { i, v: RootVal::Constants(vec![w]) }
}

fn part(r: &Rec) -> Part {
    r.closed.as_ref().map(|(ops, w)| (ops.clone(), *w, r.partial, r.dropped))
}

/// A `DispatchX` with thread dimensions is written as a dispatch with the groups it launched
/// (null: not known when recorded), its thread counts and its flags.
#[test]
fn a_dispatch_with_thread_dimensions_is_written_with_its_threads_and_groups() {
    let Op::Work(mut w) = dispatch(0xd0, vec![]) else { unreachable!() };
    w.kind = WorkKind::DispatchThreads { threads: [100, 1, 1], flags: 0x8020, groups: Some([2, 1, 1]) };
    assert!(w.dispatch());
    assert_eq!(Op::Work(w.clone()).name(), "dispatch");
    let mut m = Map::new();
    work_json(&w, &mut m);
    assert_eq!((&m["groups"], &m["threads"], &m["dispatch_flags"]), (&json!([2, 1, 1]), &json!([100, 1, 1]), &json!("0x8020")));
    w.kind = WorkKind::DispatchThreads { threads: [100, 1, 1], flags: 0x20, groups: None };
    let mut m = Map::new();
    work_json(&w, &mut m);
    assert_eq!(m["groups"], Value::Null);
}

#[test]
fn the_switch_takes_a_work_threshold_and_seconds() {
    assert_eq!(parse("500"), Some(Config { work: 500, after: Duration::ZERO }));
    assert_eq!(parse(" 500 , 2.5 "), Some(Config { work: 500, after: Duration::from_millis(2500) }));
    for bad in ["0", "x", "500,x", "500,-1", "500,1,2", ""] {
        assert_eq!(parse(bad), None, "{bad:?}");
    }
    let c = Config { work: 10, after: Duration::ZERO };
    let f = |work, first| Frame { work, first, ..Default::default() };
    assert!(due(&c, &f(10, false)));
    assert!(!due(&c, &f(9, false)), "too little work");
    assert!(!due(&c, &f(100, true)), "the first frame recorded began before the recording");
}

/// Lists recorded at once (on several threads: their operations interleaved in time) come out
/// in the order they were submitted, each in its own order, the draws numbered so.
#[test]
fn operations_come_out_in_the_order_they_were_executed() {
    let (mut a, mut b) = (Rec::default(), Rec::default());
    begin(&mut a, 0);
    begin(&mut b, 0);
    // a and b interleaved: a0 b0 a1 b1 b2
    push_to(&mut a, Op::Pipeline(0xa0), OPS_MOST);
    push_to(&mut b, Op::Pipeline(0xb0), OPS_MOST);
    push_to(&mut a, draw(0xa0, &[0x10], vec![]), OPS_MOST);
    push_to(&mut b, draw(0xb0, &[0x20], vec![]), OPS_MOST);
    push_to(&mut b, dispatch(0xb1, vec![]), OPS_MOST);
    close(&mut a);
    close(&mut b);
    // submitted b, then a (b on a second queue first), then a again
    let mut f = Frame::default();
    f.submit(0x51, vec![(0xb, part(&b)), (0xc, None)], false, OPS_MOST);
    f.submit(0x52, vec![(0xa, part(&a))], false, OPS_MOST);
    f.submit(0x52, vec![(0xa, part(&a))], false, OPS_MOST);
    assert_eq!(f.work, 2 + 1 + 1);
    let e = flatten(&f.items);
    let seq: Vec<String> = e
        .iter()
        .map(|e| match e {
            Entry::Op { list, op, n } => format!("{list:x}:{}{}", op.name(), n.map_or(String::new(), |n| format!("#{n}"))),
            Entry::Item(Item::Submit { queue, lists, .. }) => format!("submit {queue:x} {:?}", lists.iter().map(|l| l.1).collect::<Vec<_>>()),
            Entry::Item(_) => "?".into(),
        })
        .collect();
    assert_eq!(
        seq,
        [
            "submit 51 [Yes, No]",
            "b:list_begin",
            "b:set_pipeline",
            "b:draw#0",
            "b:dispatch#1",
            "b:list_end",
            "submit 52 [Yes]",
            "a:list_begin",
            "a:set_pipeline",
            "a:draw#2",
            "a:list_end",
            "submit 52 [Yes]",
            "a:list_begin",
            "a:set_pipeline",
            "a:draw#3",
            "a:list_end",
        ]
    );
    // the passes: b's draw into 0x20, b's dispatch (no targets bound), a's draws into 0x10
    let p = passes(&e);
    assert_eq!(p.iter().map(|p| (p.targets.clone(), p.draws, p.dispatches)).collect::<Vec<_>>(), vec![(vec![0x20], 1, 0), (vec![], 0, 1), (vec![0x10], 2, 0)]);
    assert_eq!((p[2].first, p[2].last), (9, 14));
    // a list recorded from the middle (no Begin): partial
    let mut late = Rec::default();
    push_to(&mut late, draw(1, &[], vec![]), OPS_MOST);
    close(&mut late);
    let mut f = Frame::default();
    f.submit(1, vec![(0xd, part(&late))], false, OPS_MOST);
    assert!(matches!(&f.items[0], Item::Submit { lists, .. } if lists[0].1 == Recorded::Partial));
}

/// Root arguments: all at a list's first draw and after a root signature is set, then only the
/// changed ones where they are fewer – per kind (graphics, compute) – flagged as such.
#[test]
fn root_arguments_are_recorded_as_changed_since_the_last_draw() {
    assert_eq!(root_delta(None, &[c(0, 1), c(1, 2)]), (false, vec![c(0, 1), c(1, 2)]));
    assert_eq!(root_delta(Some(&[c(0, 1), c(1, 2)]), &[c(0, 1), c(1, 3)]), (true, vec![c(1, 3)]));
    assert_eq!(root_delta(Some(&[c(0, 1), c(1, 2)]), &[c(0, 1), c(1, 2)]), (true, vec![]), "nothing changed");
    assert_eq!(root_delta(Some(&[c(0, 1), c(1, 2)]), &[c(0, 5), c(1, 6)]), (false, vec![c(0, 5), c(1, 6)]), "all changed: not smaller");
    assert_eq!(root_delta(Some(&[c(0, 1)]), &[c(0, 1), c(1, 2)]), (false, vec![c(0, 1), c(1, 2)]), "another layout");
    let mut r = Rec::default();
    begin(&mut r, 0);
    let t = |i, va| RootArg { i, v: RootVal::Table(va) };
    let v = |i, va| RootArg { i, v: RootVal::View(va) };
    push_to(&mut r, draw(1, &[], vec![t(0, 0x100), c(1, 7), v(2, 0x9000)]), OPS_MOST);
    push_to(&mut r, dispatch(2, vec![c(0, 1), c(1, 2)]), OPS_MOST);
    push_to(&mut r, draw(1, &[], vec![t(0, 0x100), c(1, 8), v(2, 0x9000)]), OPS_MOST);
    push_to(&mut r, dispatch(2, vec![c(0, 1), c(1, 3)]), OPS_MOST);
    push_to(&mut r, Op::RootSig { gfx: true, rs: 9 }, OPS_MOST);
    push_to(&mut r, draw(1, &[], vec![t(0, 0x100), c(1, 8), v(2, 0x9000)]), OPS_MOST);
    let got: Vec<(bool, Vec<RootArg>)> = r.ops.iter().filter_map(|o| if let Op::Work(w) = o { Some((w.delta, w.root.clone())) } else { None }).collect();
    assert_eq!(
        got,
        vec![
            (false, vec![t(0, 0x100), c(1, 7), v(2, 0x9000)]),
            (false, vec![c(0, 1), c(1, 2)]),
            (true, vec![c(1, 8)]),
            (true, vec![c(1, 3)]),
            (false, vec![t(0, 0x100), c(1, 8), v(2, 0x9000)]),
        ]
    );
    // the heap slot a table starts at: the nearest heap below it
    assert_eq!(table_index(0x1000 + 5 * 32, [0x1000, 0x8000]), Some(("view", 5)));
    assert_eq!(table_index(0x8000 + 3 * 16, [0x1000, 0x8000]), Some(("sampler", 3)));
    assert_eq!(table_index(0x800, [0x1000, 0]), None);
    // a view's mip and first slice by its dimension (RTV 2D array, 3D; DSV 2D, MS array)
    assert_eq!(mip_slice(false, 5, [2, 7, 1]), (2, 7));
    assert_eq!(mip_slice(false, 8, [1, 4, 2]), (1, 4));
    assert_eq!(mip_slice(true, 3, [3, 9, 9]), (3, 0));
    assert_eq!(mip_slice(true, 6, [5, 1, 0]), (0, 5));
}

/// A frame of each kind of operation goes to `frame.jsonl` one object a line, in order, with the
/// draws numbered and the root arguments as recorded; the other files are there.
/// (`UCL_CAPTURE_TEST_DIR=<dir>`: written there and kept, for reading it with a script.)
#[test]
fn a_frame_is_written_one_operation_a_line() {
    let kept = std::env::var_os("UCL_CAPTURE_TEST_DIR").map(std::path::PathBuf::from);
    let dir = kept.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("ucl-capture-test-{}", std::process::id())));
    let mut r = Rec::default();
    begin(&mut r, 0);
    let rt = View { handle: 0x500, res: 0x7000, format: 10, mip: 0, slice: 0 };
    for op in [
        Op::Heaps(vec![(0x60, 0x1000, false), (0x61, 0x8000, true)]),
        Op::Pipeline(0xa0),
        Op::RootSig { gfx: true, rs: 0x99 },
        Op::Targets { rtvs: vec![rt], dsv: None },
        Op::Viewports(vec![[0.0, 0.0, 1920.0, 1080.0, 0.0, 1.0]]),
        Op::Scissors(vec![[0, 0, 1920, 1080]]),
        Op::Barrier { title: vec![[0, 0, 0x7000, 0, u32::MAX, 0x800_0000 | 4, 0x40, 0]], sent: vec![[0, 0, 0x7000, 0, u32::MAX, 4, 0x40, 0], [2, 0, 0, 0, 0, 0, 0, 0]], plane_copies: 0 },
        draw(0xa0, &[0x7000], vec![RootArg { i: 0, v: RootVal::Table(0x1000 + 64) }, c(1, 5)]),
        draw(0xa0, &[0x7000], vec![RootArg { i: 0, v: RootVal::Table(0x1000 + 64) }, c(1, 6)]),
        dispatch(0xb0, vec![c(0, 1)]),
        Op::Copy { kind: "texture_region", dst: Loc::Sub(0x7100, 0), src: Loc::Footprint(0x7200, 512, 28, 64, 64, 1, 256), at: [0; 3], bx: None, bytes: None, refused: false },
        Op::Clear { kind: "uav_float", view: 0x1040, res: 0x7100, values: [1.0f32.to_bits(), 0, 0, 0], flags: 0, rects: 0, refused: true },
        Op::Resolve { dst: 0x7300, dst_sub: 0, src: 0x7000, src_sub: 0, format: 28, region: None },
    ] {
        push_to(&mut r, op, OPS_MOST);
    }
    let mut ind = dispatch(0xb0, vec![c(0, 1)]);
    if let Op::Work(w) = &mut ind {
        w.kind = WorkKind::Indirect(Box::new(Indirect { sig: 0x40, stride: 12, types: vec![2], dispatches: true, args: 0x7400, args_off: 16, count: 0, count_off: 0, max: 2, values: Some(vec![8, 8, 1, 0, 1, 1]), count_value: None }));
        w.outcome = Some(Outcome::StandIn);
    }
    push_to(&mut r, ind, OPS_MOST);
    close(&mut r);
    let mut f = Frame::default();
    f.submit(0x51, vec![(0xa, part(&r)), (0xc, None)], false, OPS_MOST);
    f.items.push(Item::Present { queue: 0x51, res: vec![0x7300], frame: 7 });
    write(&dir, &f, 7).unwrap();
    let text = std::fs::read_to_string(dir.join("frame.jsonl")).unwrap();
    let lines: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let ops: Vec<&str> = lines.iter().map(|l| l["op"].as_str().unwrap()).collect();
    assert_eq!(
        ops,
        [
            "submit", "list_begin", "heaps", "set_pipeline", "root_signature", "set_render_targets", "viewport", "scissor", "barrier", "draw", "draw", "dispatch", "copy", "clear",
            "resolve", "execute_indirect", "list_end", "present"
        ]
    );
    assert!(lines.iter().enumerate().all(|(i, l)| l["i"] == json!(i)));
    assert_eq!(lines[9]["n"], json!(0));
    assert_eq!(lines[9]["root"]["args"][0]["table"], json!({"va": "0x1040", "heap": "view", "index": 2}));
    assert_eq!((lines[10]["root"]["delta"].clone(), lines[10]["root"]["args"].clone()), (json!(true), json!([{"i": 1, "constants": ["0x00000006"]}])));
    assert_eq!(lines[10]["targets"], json!([{"pc": "0x7000"}]));
    assert_eq!(lines[8]["rewritten"], json!(true));
    assert_eq!(lines[8]["barriers"][0]["sub"], json!("all"));
    assert_eq!(lines[15]["values"], json!([8, 8, 1, 0, 1, 1]));
    assert_eq!(lines[15]["outcome"], json!("standin"));
    assert_eq!(lines[0]["lists"], json!([{"list": "0xa", "recorded": true}, {"list": "0xc", "recorded": false}]));
    let res = std::fs::read_to_string(dir.join("resources.jsonl")).unwrap();
    assert_eq!(res.lines().count(), 5, "0x7000 0x7100 0x7200 0x7300 0x7400: {res}");
    let pipes = std::fs::read_to_string(dir.join("pipelines.jsonl")).unwrap();
    assert_eq!(pipes.lines().count(), 2);
    let summary = std::fs::read_to_string(dir.join("summary.txt")).unwrap();
    assert!(summary.contains("passes (draws and dispatches in a row with the same render targets): 2"), "{summary}");
    assert!(summary.contains("1 barrier calls UCL rewrote"), "{summary}");
    assert!(summary.contains("1 copies or clears UCL did not do"), "{summary}");
    assert!(summary.contains("1 draws or dispatches with a stand-in pipeline"), "{summary}");
    if kept.is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A list keeps `most` operations (the rest counted as dropped), a frame takes as many as fit
/// in its bound (the rest counted as truncated, and their draws not counted).
#[test]
fn a_frame_and_a_list_stop_at_their_bounds() {
    assert_eq!(admit(0, 5, 10), 5);
    assert_eq!(admit(8, 5, 10), 2);
    assert_eq!(admit(10, 5, 10), 0);
    assert_eq!(admit(12, 5, 10), 0);
    let mut r = Rec::default();
    begin(&mut r, 0);
    for _ in 0..6 {
        push_to(&mut r, draw(1, &[], vec![]), 4);
    }
    assert_eq!((r.ops.len(), r.dropped, r.work), (4, 3, 3), "begin + 3 draws kept, 3 dropped");
    close(&mut r);
    let ops = r.closed.as_ref().unwrap().0.clone();
    assert!(matches!(ops.last(), Some(Op::End)), "the end is kept past the bound");
    // a frame of 6 at most: the first list whole (5), one operation of the second
    let mut f = Frame::default();
    f.submit(1, vec![(0xa, part(&r)), (0xb, part(&r))], false, 6);
    assert_eq!((f.ops, f.truncated, f.dropped, f.work), (6, 4, 6, 3 + 0));
    f.submit(1, vec![(0xc, part(&r))], false, 6);
    assert_eq!((f.ops, f.truncated), (6, 9));
    assert_eq!(flatten(&f.items).iter().filter(|e| matches!(e, Entry::Op { .. })).count(), 6);
}
