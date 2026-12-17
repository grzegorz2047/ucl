use super::*;

/// (tests) every event written, in file order, with its `ms` column as 0
pub(super) static RECORDED: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[test]
fn release_does_not_forget_a_new_pipeline_at_the_same_address() {
    let pso = 0x7E57_4000;
    let key = 0x5EED;
    register_ready_compute(pso, key);
    let old = ready_compute_generation(pso).unwrap();

    // The driver frees the address, then reuses it before the old Release hook cleans up.
    // The new pipeline can even have the same shader key.
    register_ready_compute(pso, key);
    let new = ready_compute_generation(pso).unwrap();
    forget_ready_compute(pso, old);
    assert_eq!(ready_compute_generation(pso), Some(new));

    forget_ready_compute(pso, new);
    assert_eq!(ready_compute_generation(pso), None);
}

/// Two binds of one pipeline at once (#2096, ettehn's interleaving): the one that does not
/// write the first use goes on only after that line is written, so a present it records next
/// comes after the use line.
#[test]
fn a_second_bind_comes_after_the_first_use_line() {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Barrier};
    for round in 0..200u64 {
        let key = 0x5EED_0000 + round;
        let used = Arc::new(AtomicBool::new(false));
        let go = Arc::new(Barrier::new(2));
        let binds: Vec<_> = (0..2)
            .map(|_| {
                let (used, go) = (used.clone(), go.clone());
                std::thread::spawn(move || {
                    go.wait();
                    if !note_first_on(&used, Event::Use { key, compute: true, ready: false, recipe: None }) {
                        // the losing bind goes on and the title presents
                        let m = get();
                        let mut f = m.file.lock().unwrap();
                        write_event(m, &mut f, &Event::Present { n: key });
                    }
                })
            })
            .collect();
        for b in binds {
            b.join().unwrap();
        }
        let rec = RECORDED.lock().unwrap();
        let use_at = rec.iter().position(|l| l.contains(&format!("	use	{key:016x}	"))).expect("one use line");
        let present_at = rec.iter().position(|l| l.ends_with(&format!("	present	{key}"))).expect("the losing bind's present");
        assert!(use_at < present_at, "round {round}: use after present: {:?}", &rec[use_at.min(present_at)..]);
        assert_eq!(rec.iter().filter(|l| l.contains(&format!("	use	{key:016x}	"))).count(), 1, "round {round}: one first use");
    }
}

#[test]
fn manifest_lines_have_one_column_layout_per_event() {
    assert_eq!(line(0, 5, &Event::Use { key: 0xAB, compute: true, ready: false, recipe: None }), "0\t5\tuse\t00000000000000ab\tcompute\tcold\t-");
    assert_eq!(line(1, 6, &Event::Use { key: 1, compute: false, ready: true, recipe: Some(2) }), "1\t6\tuse\t0000000000000001\tgraphics\tready\t0000000000000002");
    assert_eq!(
        line(
            2,
            700,
            &Event::Build {
                kind: "compute",
                bytes: 404008,
                record: Some(0x1122_3344_5566_7788),
                cached: false,
                driver_ms: 3266,
                waited_ms: 37588,
                cache_key: Some(0xdead_beef_cafe_f00d),
                source: BuildSource::Cold,
                miss_reason: BuildMissReason::Absent,
                store_outcome: BuildStoreOutcome::Stored,
            }
        ),
        "2\t700\tbuild\tcompute\t404008\t1122334455667788\tcold\t3266\t37588\tdeadbeefcafef00d\tcold\tabsent\tstored"
    );
    assert_eq!(
        line(
            3,
            701,
            &Event::Build {
                kind: "graphics",
                bytes: 10,
                record: Some(1),
                cached: true,
                driver_ms: 2,
                waited_ms: 0,
                cache_key: Some(0x42),
                source: BuildSource::Disk,
                miss_reason: BuildMissReason::None,
                store_outcome: BuildStoreOutcome::Reused,
            }
        ),
        "3\t701\tbuild\tgraphics\t10\t0000000000000001\tblob\t2\t0\t0000000000000042\tdisk\t-\treused"
    );
    assert_eq!(
        line(
            4,
            702,
            &Event::Build {
                kind: "graphics",
                bytes: 10,
                record: None,
                cached: false,
                driver_ms: 2,
                waited_ms: 0,
                cache_key: None,
                source: BuildSource::Cold,
                miss_reason: BuildMissReason::Uncacheable,
                store_outcome: BuildStoreOutcome::Skipped,
            }
        ),
        "4\t702\tbuild\tgraphics\t10\t-\tcold\t2\t0\t-\tcold\tuncacheable\tskipped"
    );
    assert_eq!(line(5, 900, &Event::Present { n: 64 }), "5\t900\tpresent\t64");
    // every event kind's line has as many columns as its part of the header names
    let header: Vec<usize> = HEADER.trim_start_matches("# ucl pso manifest v1: ").split(" | ").map(|p| p.split('\t').count()).collect();
    assert_eq!(header, vec![7, 13, 4]);
}

#[test]
fn build_trace_records_memory_disk_cold_refusal_retry_and_store_outcomes() {
    struct ForceGuard(bool);
    impl Drop for ForceGuard {
        fn drop(&mut self) {
            flush_pending_build();
            TEST_FORCE_ENABLED.with(|c| c.set(self.0));
        }
    }
    let _g = ForceGuard(TEST_FORCE_ENABLED.with(|c| c.replace(true)));

    let start_len = RECORDED.lock().unwrap().len();
    let k_mem = 0xaaaa_0000_0000_0001u64;
    let k_disk = 0xbbbb_0000_0000_0002u64;
    let k_cold = 0xcccc_0000_0000_0003u64;
    let k_refuse = 0xdddd_0000_0000_0004u64;

    // 1. RAM hit (upgraded to scoped disk key hash) -> memory / - / reused
    note_ram_lookup(0x1111, true);
    note_disk_key(Some(k_mem), None);
    note_driver_build("compute", 1024, Some(0x1), true, 1, 0, Some(true));

    // 2. Disk hit -> disk / - / reused
    note_ram_lookup(0x2222, false);
    note_disk_lookup(k_disk, Ok(()));
    note_driver_build("graphics", 2048, Some(0x2), true, 3, 0, Some(true));

    // 3. Cold absent miss -> cold / absent / stored
    note_ram_lookup(0x3333, false);
    note_disk_lookup(k_cold, Err(BuildMissReason::Absent));
    note_driver_build("compute", 4096, Some(0x3), false, 40, 5, Some(true));
    note_store_outcome(BuildStoreOutcome::Stored);

    // 4. Disk blob refused -> err, then retry -> cold / refused_version / stored_mem
    note_ram_lookup(0x4444, false);
    note_disk_lookup(k_refuse, Ok(()));
    note_driver_build("compute", 8192, Some(0x4), true, 4, 0, Some(false));
    note_blob_refused(BuildMissReason::RefusedOther, false);
    note_blob_refused(BuildMissReason::RefusedVersion, true);
    note_driver_build("compute retry", 8192, Some(0x4), false, 120, 10, Some(true));
    note_store_outcome(BuildStoreOutcome::StoredMem);

    // 5. Uncacheable graphics PSO -> - / cold / uncacheable / skipped
    note_driver_build("graphics", 512, Some(0x5), false, 7, 0, Some(true));

    let rows: Vec<String> = RECORDED.lock().unwrap()[start_len..].to_vec();
    let tail = |needle: &str| rows.iter().find(|r| r.contains(needle)).cloned().unwrap_or_default();
    assert!(tail(&format!("{k_mem:016x}")).ends_with(&format!("\t{k_mem:016x}\tmemory\t-\treused")), "{rows:?}");
    assert!(tail(&format!("{k_disk:016x}")).ends_with(&format!("\t{k_disk:016x}\tdisk\t-\treused")), "{rows:?}");
    assert!(tail(&format!("{k_cold:016x}")).ends_with(&format!("\t{k_cold:016x}\tcold\tabsent\tstored")), "{rows:?}");
    assert!(
        rows.iter().any(|r| r.ends_with(&format!("\t{k_refuse:016x}\tdisk\t-\terr"))),
        "refused disk blob build must log err: {rows:?}"
    );
    assert!(
        rows.iter().any(|r| r.ends_with(&format!("\t{k_refuse:016x}\tcold\trefused_version\tstored_mem"))),
        "retry after refusal must carry cache_key and refused_version: {rows:?}"
    );
    assert!(
        rows.iter().any(|r| r.ends_with("\t512\t0000000000000005\tcold\t7\t0\t-\tcold\tuncacheable\tskipped")),
        "uncacheable build must log skipped immediately: {rows:?}"
    );
}

#[test]
fn presents_are_noted_at_milestones() {
    let first: Vec<u64> = (1..=3000).filter(|&n| present_milestone(n)).collect();
    assert_eq!(first, vec![1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]);
    assert!(!present_milestone(0) && present_milestone(4096) && present_milestone(3072) && !present_milestone(3071));
}
