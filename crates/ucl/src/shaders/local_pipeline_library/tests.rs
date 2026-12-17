#![cfg(feature = "t-core-host")]
use super::*;
use crate::hle::d3d12x::real::driver_cache;
use crate::shaders::{compute_library_name, PipelineRoot};
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicU64;
use windows::Win32::Graphics::Direct3D12::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ucl-local-plib-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn component_reuse_requires_matching_input_driver_budget_and_contents() {
    let temp = TempDir::new("component-reuse");
    let dir = temp.path();
    let compat = LocalCompatibility { layout: 1, translation: 2, settings: 3, windows: 4, driver: 5 };
    let bytes = [1u8, 2, 3];
    let component = LocalComponent { bytes: 3, count: 1, hash: shader::fnv64(&bytes) };
    let mut r = LocalReceipt {
        version: RECEIPT_VERSION, compatibility: compat.clone(),
        compute: Some(component.clone()), graphics: Some(component.clone()),
        source_fingerprint: Some(11), compute_source: Some(21), graphics_source: Some(31),
    };
    for (compute, name, key) in [(true, COMPUTE_FILE, 21), (false, GRAPHICS_FILE, 31)] {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let check = |compat, source, fresh, budget| {
            reusable_component(Some(&r), compat, compute, source, fresh, dir, budget)
        };
        assert_eq!(check(&compat, key, false, 3), Some(component.clone()));
        assert_eq!(check(&compat, key + 1, false, 3), None);
        assert_eq!(check(&compat, key, true, 3), None);
        assert_eq!(check(&compat, key, false, 2), None);
        let mut changed = compat.clone();
        changed.driver += 1;
        assert_eq!(check(&changed, key, false, 3), None);
        std::fs::write(&path, [3, 2, 1]).unwrap();
        assert_eq!(check(&compat, key, false, 3), None);
        std::fs::write(&path, bytes).unwrap();
    }
    r.graphics_source = None;
    assert_eq!(reusable_component(Some(&r), &compat, false, 31, false, dir, 3), None);
    r.source_fingerprint = None;
    assert_eq!(reusable_component(Some(&r), &compat, true, 21, false, dir, 3), None);
}

#[test]
fn env_parsing_and_budget_helpers_behave_safely() {
    assert!(!parse_enabled(None));
    assert!(!parse_enabled(Some("")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("false")));
    assert!(!parse_enabled(Some("off")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some("ON")));

    assert_eq!(DEFAULT_MAX_MB, 1024);
    assert_eq!(parse_max_bytes(None), 1024 << 20);
    assert_eq!(parse_max_bytes(Some("")), 1024 << 20);
    assert_eq!(parse_max_bytes(Some("invalid")), 1024 << 20);
    assert_eq!(parse_max_bytes(Some("0")), 0);
    assert_eq!(parse_max_bytes(Some("256")), 256 << 20);
    assert_eq!(parse_max_bytes(Some(" 64 ")), 64 << 20);
    assert_eq!(parse_max_bytes(Some("999999")), 4096 << 20);

    assert_eq!(compute_budget_bytes(512 << 20, false), 512 << 20);
    let split_compute = compute_budget_bytes(512 << 20, true);
    assert!(split_compute > 0 && split_compute < (512 << 20));
    assert_eq!(compute_budget_bytes(1024 << 20, false), 1024 << 20);
    let split_1024 = compute_budget_bytes(1024 << 20, true);
    assert_eq!(split_1024, ((1024u64 << 20) / 3) * 2);
    assert_eq!(compute_budget_bytes(16 << 20, true), 16 << 20);
    assert_eq!(soft_budget_limit(0), 0);
    assert_eq!(soft_budget_limit(512 << 20), (512 << 20) - (8 << 20));
    assert_eq!(soft_budget_limit(1024 << 20), (1024 << 20) - (8 << 20));
    assert_eq!(soft_budget_limit(64 << 20), (64 << 20) - (4 << 20));
}

#[test]
fn mesh_records_are_excluded_from_local_graphics_budget_and_fingerprint() {
    let mesh_entry = |tag: u64| {
        let d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let payload = gfx_records::encode_mesh(
            tag,
            [tag, 0],
            &[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32],
            &d,
            false,
        )
        .expect("encode_mesh");
        let rec = GraphicsHistoryRecord::from_entry(gfx_records::decode(&payload).expect("decode mesh"))
            .expect("mesh record");
        (payload, rec)
    };
    let gfx_entry = |tag: u64| {
        let payload = gfx_records::encode_graphics_stream(tag, [tag, 0, 0, 0, 0], &[], &[], None)
            .expect("encode_graphics_stream");
        let rec = GraphicsHistoryRecord::from_entry(gfx_records::decode(&payload).expect("decode gfx"))
            .expect("gfx stream record");
        (payload, rec)
    };

    let cap = 96 << 20;
    // Mesh-only history: filtered to empty -> full 96 MiB compute budget, zero graphics entries.
    let mut mesh_only = vec![mesh_entry(1), mesh_entry(2)];
    retain_local_graphics_records(&mut mesh_only);
    assert!(mesh_only.is_empty());
    assert_eq!(compute_budget_bytes(cap, !mesh_only.is_empty()), 96 << 20);

    // Mesh + one ordinary graphics record: 64 MiB compute budget, 1 graphics entry, and adding
    // another skipped mesh record leaves both the filtered list and graphics fingerprint identical.
    let mut mixed_a = vec![mesh_entry(1), gfx_entry(10)];
    retain_local_graphics_records(&mut mixed_a);
    assert_eq!(mixed_a.len(), 1);
    assert_eq!(compute_budget_bytes(cap, !mixed_a.is_empty()), 64 << 20);
    let keys_a: Vec<u64> = mixed_a.iter().map(|(p, _)| gfx_records::payload_key(p)).collect();
    let fp_a = source_fingerprint(&[], &keys_a, true, cap);

    let mut mixed_b = vec![mesh_entry(1), gfx_entry(10), mesh_entry(3)];
    retain_local_graphics_records(&mut mixed_b);
    assert_eq!(mixed_b.len(), 1);
    let keys_b: Vec<u64> = mixed_b.iter().map(|(p, _)| gfx_records::payload_key(p)).collect();
    let fp_b = source_fingerprint(&[], &keys_b, true, cap);
    assert_eq!(fp_a, fp_b, "adding skipped Mesh records must not churn local-graphics fingerprint");
}

#[test]
fn default_1024_mib_cap_preserves_two_to_one_compute_graphics_split() {
    let default_bytes = parse_max_bytes(None);
    assert_eq!(default_bytes, 1024 << 20);
    let compute = compute_budget_bytes(default_bytes, true);
    let graphics = default_bytes - compute;
    // 2:1 compute:graphics split at the 1024 MiB default (~682.7 MiB compute, ~341.3 MiB graphics).
    assert!(compute > (680 << 20) && compute < (684 << 20));
    assert!(graphics > (340 << 20) && graphics < (344 << 20));
    assert_eq!(compute + graphics, default_bytes);
    assert_eq!(parse_max_bytes(Some("512")), 512 << 20);
}

#[test]
fn receipt_round_trips_and_invalidates_on_every_mismatch_and_cap() {
    let temp = TempDir::new("receipt");
    let dir = temp.path();
    let compute_bytes = vec![0xAAu8; 4096];
    let graphics_bytes = vec![0x55u8; 8192];
    std::fs::write(dir.join(COMPUTE_FILE), &compute_bytes).unwrap();
    std::fs::write(dir.join(GRAPHICS_FILE), &graphics_bytes).unwrap();

    let base_compat = LocalCompatibility {
        layout: 0x1111_2222_3333_4444,
        translation: 0x5555_6666_7777_8889,
        settings: 0x9999_AAAA_BBBB_CCCC,
        windows: 4,
        driver: 0xDEAD_BEEF_CAFE_BABE,
    };
    let compute_hash = shader::fnv64(&compute_bytes);
    let graphics_hash = shader::fnv64(&graphics_bytes);
    let receipt = LocalReceipt {
        version: RECEIPT_VERSION,
        compatibility: base_compat.clone(),
        compute: Some(LocalComponent {
            bytes: compute_bytes.len() as u64,
            count: 17,
            hash: compute_hash,
        }),
        graphics: Some(LocalComponent {
            bytes: graphics_bytes.len() as u64,
            count: 42,
            hash: graphics_hash,
        }),
        source_fingerprint: Some(0x1234_5678),
        compute_source: None,
        graphics_source: None,
    };
    write_receipt_atomic(dir, &receipt).unwrap();

    let total = (compute_bytes.len() + graphics_bytes.len()) as u64;
    let loaded = validate_and_load_bytes(dir, &base_compat, total)
        .expect("matching receipt and files must validate");
    assert_eq!(loaded.compute_count, 17);
    assert_eq!(loaded.graphics_count, 42);
    assert_eq!(loaded.compute_bytes, compute_bytes.len() as u64);
    assert_eq!(loaded.graphics_bytes, graphics_bytes.len() as u64);
    assert_eq!(loaded.compute.as_deref(), Some(compute_bytes.as_slice()));
    assert_eq!(loaded.graphics.as_deref(), Some(graphics_bytes.as_slice()));

    // Each compatibility field must independently invalidate the receipt.
    let mut changed = base_compat.clone();
    changed.driver ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("driver"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.layout ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("layout"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.translation ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("translation"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.translation = 0;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("translation"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.settings ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("settings"), "unexpected reason: {}", err.reason());

    let mut changed = base_compat.clone();
    changed.windows ^= 1;
    let err = validate_and_load_bytes(dir, &changed, total).unwrap_err();
    assert!(err.reason().contains("windows"), "unexpected reason: {}", err.reason());

    // Memory cap enforcement (UCL_LOCAL_PIPELINE_LIBRARY_MB).
    let err = validate_and_load_bytes(dir, &base_compat, total - 1).unwrap_err();
    assert!(
        err.reason().contains("UCL_LOCAL_PIPELINE_LIBRARY_MB"),
        "unexpected cap reason: {}",
        err.reason(),
    );
    let err = validate_and_load_bytes(dir, &base_compat, 0).unwrap_err();
    assert!(
        err.reason().contains("UCL_LOCAL_PIPELINE_LIBRARY_MB"),
        "unexpected zero-cap reason: {}",
        err.reason(),
    );

    // Byte-size mismatch on disk invalidates cleanly.
    std::fs::write(dir.join(COMPUTE_FILE), b"short").unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        err.reason().contains("size mismatch"),
        "unexpected size mismatch reason: {}",
        err.reason(),
    );
    std::fs::write(dir.join(COMPUTE_FILE), &compute_bytes).unwrap();

    // Same-size content replacement (e.g. mid-publish crash or stale file) invalidates cleanly via hash.
    let mut tampered_compute = compute_bytes.clone();
    tampered_compute[0] ^= 0xFF;
    std::fs::write(dir.join(COMPUTE_FILE), &tampered_compute).unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        matches!(err, LoadFailure::Fallback(_)) && err.reason().contains("digest mismatch"),
        "unexpected compute digest mismatch reason: {}",
        err.reason(),
    );
    std::fs::write(dir.join(COMPUTE_FILE), &compute_bytes).unwrap();

    let mut tampered_graphics = graphics_bytes.clone();
    let last = tampered_graphics.len() - 1;
    tampered_graphics[last] ^= 0x01;
    std::fs::write(dir.join(GRAPHICS_FILE), &tampered_graphics).unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        matches!(err, LoadFailure::Fallback(_)) && err.reason().contains("digest mismatch"),
        "unexpected graphics digest mismatch reason: {}",
        err.reason(),
    );
    std::fs::write(dir.join(GRAPHICS_FILE), &graphics_bytes).unwrap();

    // Missing .plib file invalidates cleanly.
    std::fs::remove_file(dir.join(GRAPHICS_FILE)).unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        err.reason().contains("missing"),
        "unexpected missing file reason: {}",
        err.reason(),
    );
    std::fs::write(dir.join(GRAPHICS_FILE), &graphics_bytes).unwrap();

    // Unsupported receipt version invalidates cleanly.
    let mut bad_ver = receipt.clone();
    bad_ver.version = RECEIPT_VERSION + 1;
    write_receipt_atomic(dir, &bad_ver).unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(
        err.reason().contains("version"),
        "unexpected version reason: {}",
        err.reason(),
    );

    // Empty component set invalidates cleanly.
    let mut empty = receipt.clone();
    empty.compute = None;
    empty.graphics = None;
    write_receipt_atomic(dir, &empty).unwrap();
    assert!(validate_and_load_bytes(dir, &base_compat, total).is_err());

    // Corrupt receipt invalidates cleanly.
    std::fs::write(dir.join(RECEIPT_FILE), b"corrupt-receipt-bytes").unwrap();
    let err = validate_and_load_bytes(dir, &base_compat, total).unwrap_err();
    assert!(err.reason().contains("corrupt"), "unexpected corrupt reason: {}", err.reason());

    // Missing receipt returns Absent.
    std::fs::remove_file(dir.join(RECEIPT_FILE)).unwrap();
    assert!(matches!(
        validate_and_load_bytes(dir, &base_compat, total),
        Err(LoadFailure::Absent(_)),
    ));
}

#[test]
fn publish_plan_preserves_prior_library_and_omits_fingerprint_on_failure_or_overshoot() {
    let compat = LocalCompatibility {
        layout: 0x1001,
        translation: 0x2002,
        settings: 0x3003,
        windows: 4,
        driver: 0x4004,
    };
    let old_compute_bytes = vec![0x11u8; 2048];
    let old_graphics_bytes = vec![0x22u8; 4096];
    let new_compute_bytes = vec![0x33u8; 3072];
    let new_graphics_bytes = vec![0x44u8; 5120];
    let old_compute = LocalComponent {
        bytes: old_compute_bytes.len() as u64,
        count: 10,
        hash: shader::fnv64(&old_compute_bytes),
    };
    let old_graphics = LocalComponent {
        bytes: old_graphics_bytes.len() as u64,
        count: 20,
        hash: shader::fnv64(&old_graphics_bytes),
    };
    let new_compute_stats = FinishStats {
        count: 12,
        imported: 8,
        bytes: new_compute_bytes.len() as u64,
        hash: shader::fnv64(&new_compute_bytes),
    };
    let new_graphics_stats = FinishStats {
        count: 25,
        imported: 15,
        bytes: new_graphics_bytes.len() as u64,
        hash: shader::fnv64(&new_graphics_bytes),
    };
    let cap = 16 * 1024u64;
    let fp = 0xABCD_EF01_2345_6789;

    for (cs, gfx) in [
        (PassResult::Built(new_compute_stats), PassResult::Reused),
        (PassResult::Reused, PassResult::Built(new_graphics_stats)),
    ] {
        let plan = plan_publish(PublishInputs {
            compat: compat.clone(), max_bytes: cap, fingerprint: fp,
            preserve_graphics_if_not_requested: false, history_load_failed: false,
            compute_pass: cs, graphics_pass: gfx,
            existing_compute: Some(old_compute.clone()), existing_graphics: Some(old_graphics.clone()),
        });
        assert_eq!(plan.compute.is_pending(), cs != PassResult::Reused);
        assert_eq!(plan.graphics.is_pending(), gfx != PassResult::Reused);
        let receipt = plan.receipt.unwrap();
        assert_eq!(receipt.source_fingerprint, Some(fp));
        if cs == PassResult::Reused {
            assert_eq!(receipt.compute, Some(old_compute.clone()));
        } else {
            assert_eq!(receipt.graphics, Some(old_graphics.clone()));
        }
    }

    // 1. Both passes succeed -> both published and source_fingerprint stamped.
    let full = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: false,
        history_load_failed: false,
        compute_pass: PassResult::Built(new_compute_stats),
        graphics_pass: PassResult::Built(new_graphics_stats),
        existing_compute: Some(old_compute.clone()),
        existing_graphics: Some(old_graphics.clone()),
    });
    assert!(matches!(full.compute, ComponentAction::PublishPending(_)));
    assert!(matches!(full.graphics, ComponentAction::PublishPending(_)));
    let full_receipt = full.receipt.as_ref().expect("full receipt");
    assert_eq!(full_receipt.source_fingerprint, Some(fp));
    assert_eq!(full_receipt.compute.as_ref().unwrap().hash, new_compute_stats.hash);
    assert_eq!(full_receipt.graphics.as_ref().unwrap().hash, new_graphics_stats.hash);

    // 2. Compute succeeds, graphics fails/overshoots, prior valid graphics exists and fits cap:
    //    prior local-graphics.plib MUST be preserved on disk and in the receipt, while
    //    source_fingerprint MUST be None so the next prepare retries graphics.
    let temp = TempDir::new("preserve-gfx");
    let dir = temp.path();
    let compute_pending = dir.join("local-compute.plib.pending");
    let graphics_pending = dir.join("local-graphics.plib.pending");
    std::fs::write(dir.join(COMPUTE_FILE), &old_compute_bytes).unwrap();
    std::fs::write(dir.join(GRAPHICS_FILE), &old_graphics_bytes).unwrap();
    std::fs::write(&compute_pending, &new_compute_bytes).unwrap();

    let partial_gfx_fail = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: false,
        history_load_failed: false,
        compute_pass: PassResult::Built(new_compute_stats),
        graphics_pass: PassResult::FailedOrOvershot,
        existing_compute: Some(old_compute.clone()),
        existing_graphics: Some(old_graphics.clone()),
    });
    assert!(matches!(partial_gfx_fail.compute, ComponentAction::PublishPending(_)));
    assert_eq!(partial_gfx_fail.graphics, ComponentAction::KeepExisting(old_graphics.clone()));
    let partial_receipt = partial_gfx_fail.receipt.as_ref().expect("partial receipt");
    assert_eq!(partial_receipt.source_fingerprint, None);
    assert_eq!(partial_receipt.graphics, Some(old_graphics.clone()));

    apply_publish(dir, &compute_pending, &graphics_pending, &partial_gfx_fail)
        .expect("apply partial publish");
    let loaded = validate_and_load_bytes(dir, &compat, cap)
        .expect("new compute + preserved graphics must both validate");
    assert_eq!(loaded.compute.as_deref(), Some(new_compute_bytes.as_slice()));
    assert_eq!(loaded.graphics.as_deref(), Some(old_graphics_bytes.as_slice()));
    let saved = warm_replay::read_receipt::<LocalReceipt>(&dir.join(RECEIPT_FILE)).unwrap();
    assert_eq!(saved.source_fingerprint, None);

    // 3. Compute succeeds, graphics fails/overshoots, NO prior graphics:
    //    source_fingerprint MUST still be None so graphics is never locked out permanently.
    let no_prior_gfx = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: false,
        history_load_failed: false,
        compute_pass: PassResult::Built(new_compute_stats),
        graphics_pass: PassResult::FailedOrOvershot,
        existing_compute: None,
        existing_graphics: None,
    });
    assert_eq!(no_prior_gfx.graphics, ComponentAction::LeaveUntouched);
    let no_prior_receipt = no_prior_gfx.receipt.expect("compute-only receipt");
    assert_eq!(no_prior_receipt.graphics, None);
    assert_eq!(no_prior_receipt.source_fingerprint, None);

    // 4. Compute fails/overshoots, graphics succeeds, prior valid compute exists and fits cap:
    //    prior local-compute.plib MUST be preserved and source_fingerprint MUST be None.
    let partial_cs_fail = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: false,
        history_load_failed: false,
        compute_pass: PassResult::FailedOrOvershot,
        graphics_pass: PassResult::Built(new_graphics_stats),
        existing_compute: Some(old_compute.clone()),
        existing_graphics: Some(old_graphics.clone()),
    });
    assert_eq!(partial_cs_fail.compute, ComponentAction::KeepExisting(old_compute.clone()));
    assert!(matches!(partial_cs_fail.graphics, ComponentAction::PublishPending(_)));
    let cs_fail_receipt = partial_cs_fail.receipt.expect("preserved compute + new graphics");
    assert_eq!(cs_fail_receipt.compute, Some(old_compute.clone()));
    assert_eq!(cs_fail_receipt.source_fingerprint, None);

    // 5. Neither pass built a new library (both failed/overshot) -> leave disk untouched, no receipt overwrite.
    let both_failed = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: false,
        history_load_failed: false,
        compute_pass: PassResult::FailedOrOvershot,
        graphics_pass: PassResult::FailedOrOvershot,
        existing_compute: Some(old_compute.clone()),
        existing_graphics: Some(old_graphics.clone()),
    });
    assert_eq!(both_failed.compute, ComponentAction::LeaveUntouched);
    assert_eq!(both_failed.graphics, ComponentAction::LeaveUntouched);
    assert_eq!(both_failed.receipt, None);

    // 6. New compute + preserved prior graphics exceeds cap -> drop prior graphics from receipt
    //    without deleting its file, and omit source_fingerprint.
    let tight_cap = new_compute_stats.bytes + 512;
    let cap_conflict = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: tight_cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: false,
        history_load_failed: false,
        compute_pass: PassResult::Built(new_compute_stats),
        graphics_pass: PassResult::FailedOrOvershot,
        existing_compute: None,
        existing_graphics: Some(old_graphics.clone()),
    });
    assert!(matches!(cap_conflict.compute, ComponentAction::PublishPending(_)));
    assert_eq!(cap_conflict.graphics, ComponentAction::LeaveUntouched);
    let cap_receipt = cap_conflict.receipt.expect("bounded compute receipt");
    assert_eq!(cap_receipt.graphics, None);
    assert_eq!(cap_receipt.source_fingerprint, None);

    // 7. Graphics history load failure preserves prior graphics and omits source_fingerprint.
    let history_err = plan_publish(PublishInputs {
        compat: compat.clone(),
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: true,
        history_load_failed: true,
        compute_pass: PassResult::Built(new_compute_stats),
        graphics_pass: PassResult::NotRequested,
        existing_compute: None,
        existing_graphics: Some(old_graphics.clone()),
    });
    assert_eq!(history_err.graphics, ComponentAction::KeepExisting(old_graphics.clone()));
    assert_eq!(history_err.receipt.expect("receipt").source_fingerprint, None);

    // 8. Intentional UCL_PREPARE_GRAPHICS=0 preserves prior graphics AND stamps source_fingerprint.
    let skip_gfx = plan_publish(PublishInputs {
        compat,
        max_bytes: cap,
        fingerprint: fp,
        preserve_graphics_if_not_requested: true,
        history_load_failed: false,
        compute_pass: PassResult::Built(new_compute_stats),
        graphics_pass: PassResult::NotRequested,
        existing_compute: None,
        existing_graphics: Some(old_graphics.clone()),
    });
    assert_eq!(skip_gfx.graphics, ComponentAction::KeepExisting(old_graphics));
    assert_eq!(skip_gfx.receipt.expect("receipt").source_fingerprint, Some(fp));
}

#[test]
fn move_atomic_retries_transient_sharing_and_access_errors() {
    // 1. Recovers on the 5th attempt after transient sharing/access/lock errors.
    let mut attempts = 0usize;
    let mut sleeps = Vec::new();
    let res = pipeline_library::retry_transient_move(
        || {
            attempts += 1;
            match attempts {
                1 => Err(std::io::Error::from_raw_os_error(32)), // ERROR_SHARING_VIOLATION
                2 => Err(std::io::Error::from_raw_os_error(5)),  // ERROR_ACCESS_DENIED
                3 => Err(std::io::Error::from_raw_os_error(33)), // ERROR_LOCK_VIOLATION
                4 => Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "busy")),
                _ => Ok(()),
            }
        },
        |d| sleeps.push(d),
    );
    assert!(res.is_ok());
    assert_eq!(attempts, 5);
    assert_eq!(sleeps.len(), 4);
    assert!(sleeps.iter().all(|&d| d == std::time::Duration::from_millis(20)));

    // 2. Gives up after 5 attempts on persistent sharing violation.
    let mut persistent_attempts = 0usize;
    let mut persistent_sleeps = 0usize;
    let err = pipeline_library::retry_transient_move(
        || {
            persistent_attempts += 1;
            Err(std::io::Error::from_raw_os_error(32))
        },
        |_| persistent_sleeps += 1,
    )
    .unwrap_err();
    assert_eq!(persistent_attempts, 5);
    assert_eq!(persistent_sleeps, 4);
    assert_eq!(err.raw_os_error(), Some(32));

    // 3. Fails immediately with zero retries on non-transient errors.
    let mut immediate_attempts = 0usize;
    let mut immediate_sleeps = 0usize;
    let err = pipeline_library::retry_transient_move(
        || {
            immediate_attempts += 1;
            Err(std::io::Error::from_raw_os_error(2)) // ERROR_FILE_NOT_FOUND
        },
        |_| immediate_sleeps += 1,
    )
    .unwrap_err();
    assert_eq!(immediate_attempts, 1);
    assert_eq!(immediate_sleeps, 0);
    assert_eq!(err.raw_os_error(), Some(2));
}

#[test]
fn consolidation_lookup_names_match_runtime_compute_graphics_and_stream_keys() {
    let dxil = b"DXBC-synthetic-compute-payload-for-key-parity-test";
    let samplers: [recomp::pso::StaticSampler; 2] = [
        ([0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888], false),
        ([0xAAAA_BBBB, 0xCCCC_DDDD, 0xEEEE_FFFF, 0x0102_0304], true),
    ];

    // Runtime `compute_pso::compute_container_scoped` (Whole / CachedWhole) and
    // `two_pass::finish_two_pass` query `driver_cache::name_for_root_node(dxil, flags, false, samplers, canonical_node_mask(node))`.
    for sampler_slice in [&[][..], &samplers[..1], &samplers[..]] {
        for flags in [0i32, 1i32] {
            let whole_0 = compute_library_name(dxil, flags, 0, PipelineRoot::Whole, sampler_slice);
            let whole_1 = compute_library_name(dxil, flags, 1, PipelineRoot::Whole, sampler_slice);
            let runtime_whole_0 = driver_cache::name_for_root_node(dxil, flags, false, sampler_slice, 0);
            let runtime_whole_1 = driver_cache::name_for_root_node(dxil, flags, false, sampler_slice, 1);
            assert_eq!(whole_0, runtime_whole_0);
            assert_eq!(whole_0, runtime_whole_1, "single-GPU NodeMask=1 must canonicalize to NodeMask=0");
            assert_eq!(whole_1, runtime_whole_1);

            let whole_node2 = compute_library_name(dxil, flags, 2, PipelineRoot::Whole, sampler_slice);
            assert_eq!(
                whole_node2,
                driver_cache::name_for_root_node(dxil, flags, false, sampler_slice, 2),
            );
            assert_ne!(whole_node2, whole_0);

            // Runtime `compute_pso::compute_container_scoped` (DirectChain / CachedDirectChain).
            let direct = compute_library_name(dxil, flags, 0, PipelineRoot::DirectChain, sampler_slice);
            assert_eq!(
                direct,
                driver_cache::name_for_chain_root_node(
                    dxil,
                    flags,
                    driver_cache::ChainRoot::DirectConstants,
                    sampler_slice,
                    0,
                ),
            );
            assert_ne!(direct, whole_0);

            // Indirect split chain root namespace.
            let indirect = compute_library_name(dxil, flags, 0, PipelineRoot::IndirectChain, sampler_slice);
            assert_eq!(
                indirect,
                driver_cache::name_for_chain_root_node(
                    dxil,
                    flags,
                    driver_cache::ChainRoot::IndirectCbv,
                    sampler_slice,
                    0,
                ),
            );
            assert_ne!(indirect, direct);
            assert_ne!(indirect, whole_0);
        }
    }

    // Legacy graphics (`graphics_pso.rs`), graphics streams (`graphics_stream.rs`), and two-pass
    // mesh streams (`two_pass.rs`) all call `driver_cache::graphics_name(hash, bytes)` directly
    // for both `pipeline_library::store` during consolidation and `load_graphics`/`load_stream` at
    // runtime.
    let gfx_name = driver_cache::graphics_name(0x0123_4567_89ab_cdef, 0x1234);
    assert_eq!(
        gfx_name,
        format!("gfx-g{:x}-0123456789abcdef-1234.pso", driver_cache::GENERATION),
    );
}

#[test]
fn pipeline_library_telemetry_snapshot_formats_hits_misses_and_loose_loads() {
    let snap = pipeline_library::TelemetrySnapshot {
        compute_hits: 120,
        compute_misses: 3,
        graphics_hits: 300,
        graphics_misses: 5,
        stream_hits: 80,
        stream_misses: 2,
    };
    assert_eq!(snap.hits(), 500);
    assert_eq!(snap.misses(), 10);
    assert_eq!(snap.total(), 510);
    let line = snap.format_line(7);
    assert_eq!(
        line,
        "pipeline-library: hits=500 (compute=120, graphics=300, stream=80), misses=10 (compute=3, graphics=5, stream=2), loose_blob_loads=7",
    );
}

#[test]
fn live_d3d12_local_library_round_trips_and_loads_compute_pso() {
    let _serial = pipeline_library::BUILD_TEST
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Err(reason) = recomp::dxc::location() {
        recomp::runner::skip_test(&format!("no DXC: {reason}"));
        return;
    }
    let pipelines = match Pipelines::new() {
        Ok(p) => p,
        Err(reason) => {
            recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
            return;
        }
    };
    if !NativeLibrary::supported(&pipelines.dev) {
        recomp::runner::skip_test("adapter does not support D3D12 pipeline libraries");
        return;
    }
    let Some(driver) = pipelines.scope.digest() else {
        recomp::runner::skip_test("driver cache scope unavailable");
        return;
    };
    if recomp::pso::translation_cache_identity() == 0 {
        recomp::runner::skip_test("translation cache disabled");
        return;
    }

    let source = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { output.Store(0, 77); }
"#;
    let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).expect("DXC compile");
    let root: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }
        .expect("create root signature");
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        ..Default::default()
    };
    let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
        .expect("create compute PSO");

    let key = compute_library_name(&dxil, 0, 0, PipelineRoot::Whole, &[]);
    let temp = TempDir::new("live-gpu");
    let dir = temp.path();
    let compute_path = dir.join(COMPUTE_FILE);
    let windows = configured_windows();

    pipeline_library::abort();
    assert!(pipeline_library::begin(&pipelines.dev, None).expect("begin local compute library"));
    pipeline_library::store(key.clone(), &pso).expect("store compute PSO");
    let stats = pipeline_library::finish_bounded(&compute_path, 64 << 20)
        .expect("finish bounded")
        .expect("non-empty stats");
    assert_eq!(stats.count, 1);
    assert_eq!(stats.imported, 0);
    assert!(stats.bytes > 0);
    assert_eq!(
        stats.hash,
        shader::fnv64(&std::fs::read(&compute_path).expect("read serialized compute library")),
    );

    // Incremental pass with previous library imports the exact stored entry.
    assert!(
        pipeline_library::begin(&pipelines.dev, Some(&compute_path))
            .expect("begin incremental local compute library")
    );
    let imported = pipeline_library::load_compute(&key, &desc).expect("import from previous .plib");
    pipeline_library::store(key.clone(), &imported).expect("re-store imported compute PSO");
    drop(imported);
    let stats2 = pipeline_library::finish_bounded(&compute_path, 64 << 20)
        .expect("finish incremental bounded")
        .expect("non-empty incremental stats");
    assert_eq!(stats2.count, 1);
    assert_eq!(stats2.imported, 1);
    assert_eq!(
        stats2.hash,
        shader::fnv64(&std::fs::read(&compute_path).expect("read incremental compute library")),
    );

    let receipt = LocalReceipt {
        version: RECEIPT_VERSION,
        compatibility: LocalCompatibility::current(driver, windows),
        compute: Some(LocalComponent {
            bytes: stats2.bytes,
            count: stats2.count,
            hash: stats2.hash,
        }),
        graphics: None,
        source_fingerprint: None,
        compute_source: None,
        graphics_source: None,
    };
    write_receipt_atomic(dir, &receipt).expect("write receipt");

    let opened = open_validated(dir, &pipelines.dev, windows, 64 << 20)
        .expect("open validated local library");
    assert_eq!(opened.compute_count, 1);
    assert_eq!(opened.graphics_count, 0);
    assert!(opened.graphics.is_none());
    let compute_lib = opened.compute.expect("compute NativeLibrary");
    let loaded = compute_lib
        .load_compute(&key, &desc)
        .expect("load_compute from reopened local library");
    assert!(unsafe { loaded.GetCachedBlob() }.is_ok());
    assert!(compute_lib.load_compute("missing.pso", &desc).is_err());

    // Cap smaller than serialized bytes must be rejected cleanly before loading.
    assert!(matches!(
        open_validated(dir, &pipelines.dev, windows, stats2.bytes - 1),
        Err(LoadFailure::Fallback(_)),
    ));
    // Mismatched windows must be rejected cleanly.
    assert!(matches!(
        open_validated(dir, &pipelines.dev, windows ^ 1, 64 << 20),
        Err(LoadFailure::Absent(_)),
    ));

    drop(loaded);
    drop(compute_lib);
    drop(pso);
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
}
