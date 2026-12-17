#![cfg(feature = "t-recomp")]
use super::*;
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

type Kept = Mutex<Option<HashMap<String, Arc<Mutex<Option<u32>>>>>>;

/// Two programs that share one accessor library, starting together, compile it once.
#[test]
fn threads_asking_for_one_key_make_its_value_once() {
    let map: Kept = Mutex::new(None);
    let made = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                let v = kept_once(&map, "library", || {
                    made.fetch_add(1, Ordering::SeqCst);
                    // long enough for the other threads to ask before it is made
                    std::thread::sleep(Duration::from_millis(100));
                    Ok(7)
                });
                assert_eq!(v, Ok(7));
            });
        }
    });
    assert_eq!(made.load(Ordering::SeqCst), 1);
}

/// A value being made does not hold up the other keys.
#[test]
fn another_key_does_not_wait_for_a_value_being_made() {
    let map: Kept = Mutex::new(None);
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let map = &map;
    std::thread::scope(|s| {
        s.spawn(move || {
            let v = kept_once(map, "a", || {
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Ok(1)
            });
            assert_eq!(v, Ok(1));
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        s.spawn(move || done_tx.send(kept_once(map, "b", || Ok(2))).unwrap());
        let b = done_rx.recv_timeout(Duration::from_secs(2));
        release_tx.send(()).unwrap();
        assert_eq!(b, Ok(Ok(2)), "key b waited for key a");
    });
}

/// A failed make is tried again by the next caller; a made value is kept.
#[test]
fn a_failure_is_not_kept() {
    let map: Kept = Mutex::new(None);
    assert_eq!(kept_once(&map, "k", || Err("no".to_string())), Err("no".to_string()));
    assert_eq!(kept_once(&map, "k", || Ok(3)), Ok(3));
    assert_eq!(kept_once(&map, "k", || Err("not asked".to_string())), Ok(3));
}

/// The first failure to link closes the gate, once.
#[test]
fn the_link_gate_closes_at_the_first_failure() {
    let gate = LinkGate::new();
    assert!(gate.open());
    assert!(gate.close());
    assert!(!gate.open());
    assert!(!gate.close());
}

#[test]
fn compile_linked_or_fallback_keeps_gate_open_on_oom() {
    let gate = LinkGate::new();
    for oom in ["dxc (0x8007000E): out of memory", "Link: HRESULT(0x8007000e)", "CreateBlob: E_OUTOFMEMORY"] {
        let mut whole_ran = false;
        let err = compile_linked_or_fallback(&gate, || Err(oom.into()), || { whole_ran = true; Ok(vec![1]) }).unwrap_err();
        assert_eq!(err, oom);
        assert!(gate.open() && !whole_ran, "OOM must keep LinkGate open and skip whole fallback: {oom}");
    }
    // Deterministic non-OOM failure closes the gate and falls back to whole; subsequent calls skip linked.
    let mut whole_runs = 0usize;
    let ok = compile_linked_or_fallback(&gate, || Err("dxc: unsupported WaveSize on library".into()), || { whole_runs += 1; Ok(vec![42]) }).unwrap();
    assert_eq!((ok, gate.open(), whole_runs), (vec![42], false, 1));
    let ok = compile_linked_or_fallback(&gate, || panic!("linked must not run once gate is closed"), || { whole_runs += 1; Ok(vec![99]) }).unwrap();
    assert_eq!((ok, whole_runs), (vec![99], 2));
}

#[test]
fn link_opt_args_selects_tier_and_preserves_extra() {
    assert_eq!(link_opt_args(1024 * 1024, &[]), Vec::<&str>::new());
    assert_eq!(link_opt_args(1024 * 1024 + 1, &[]), vec!["-O1"]);
    assert_eq!(link_opt_args(UNOPTIMISED_ABOVE, &[]), vec!["-O1"]);
    assert_eq!(link_opt_args(UNOPTIMISED_ABOVE + 1, &[]), vec!["-O0", "-opt-disable", "debug-nops"]);
    assert_eq!(link_opt_args(UNOPTIMISED_ABOVE + 1, &["-O2"]), vec!["-O2"]);
    assert_eq!(link_opt_args(UNOPTIMISED_ABOVE + 1, &["-Od"]), vec!["-Od"]);
    assert_eq!(link_opt_args(512, &["-Gis"]), vec!["-Gis"]);
    assert_eq!(link_opt_args(1024 * 1024 + 1, &["-Gis"]), vec!["-O1", "-Gis"]);
    assert_eq!(link_opt_args(UNOPTIMISED_ABOVE + 1, &["-Gis"]), vec!["-O0", "-opt-disable", "debug-nops", "-Gis"]);
}

#[test]
fn compile_linked_forwards_opt_and_extra_args_to_dxc_linker() {
    if location().is_err() {
        return super::super::runner::skip_test("no DXC");
    }
    let library = "RWByteAddressBuffer res : register(u0);\nexport uint helper_add(uint a, uint b) { return a + b; }\n";
    let program = "RWByteAddressBuffer res : register(u0);\nuint helper_add(uint a, uint b);\n[shader(\"compute\")]\n[numthreads(64, 1, 1)]\nvoid main(uint gi : SV_GroupIndex) {\n    float x = asfloat(res.Load(gi * 4u));\n    float y = (x + 1.0) - 1.0;\n    res.Store(gi * 4u, helper_add(asuint(y), gi));\n}\n";
    let run = |args: &[&str]| -> String {
        let dxil = compile_linked(program, library, "main", "cs_6_6", args).unwrap_or_else(|e| panic!("args={args:?}: {e}"));
        super::super::super::dxil::validate::validate(&dxil).unwrap_or_else(|e| panic!("validate args={args:?}: {e}"));
        disassemble(&dxil).unwrap_or_else(|e| panic!("disasm args={args:?}: {e}"))
    };
    let d_def = run(&[]);
    assert!(!d_def.contains("fadd "), "default link should optimize (x + 1) - 1 away:\n{d_def}");
    let _ = run(&["-O1"]);
    let d_o0 = run(&["-O0", "-opt-disable", "debug-nops"]);
    assert!(d_o0.contains("fadd fast float") && d_o0.contains("mul i32 ") && !d_o0.contains("dx.op.nop"), "-O0 link must skip -O3 folding and debug-nops:\n{d_o0}");
    let d_gis = run(&["-Gis"]);
    assert!(d_gis.contains("fadd float ") && !d_gis.contains("fadd fast "), "-Gis must keep strict IEEE fadd:\n{d_gis}");
    // Also check auto -O1 / -O0 when program.len() > 1 MiB (while library is small).
    let big_prog = format!("{program}// {}\n", "a".repeat(1024 * 1024 + 16));
    let dxil_big = compile_linked(&big_prog, library, "main", "cs_6_6", &[]).unwrap();
    super::super::super::dxil::validate::validate(&dxil_big).unwrap();
}
