#![cfg(feature = "t-recomp")]
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn synthetic_dxil(marker: u8) -> Vec<u8> {
    let mut b = vec![0u8; 68];
    b[..4].copy_from_slice(b"DXBC");
    b[20..24].copy_from_slice(&1u32.to_le_bytes());
    b[24..28].copy_from_slice(&68u32.to_le_bytes());
    b[28..32].copy_from_slice(&1u32.to_le_bytes());
    b[32..36].copy_from_slice(&36u32.to_le_bytes());
    b[36..40].copy_from_slice(b"DXIL");
    b[40..44].copy_from_slice(&24u32.to_le_bytes());
    b[52..56].copy_from_slice(b"DXIL"); // inner DxilBitcodeHeader magic
    b[67] = marker;
    b
}

#[test]
fn cache_statistics_separate_deferred_misses_failures_and_hits() {
    let dir = std::env::temp_dir().join(format!("ucl-dxil-stats-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let counters = CacheCounters::default();
    let src = "cache diagnostics";
    let request = |compile_one: fn() -> Result<Vec<u8>, String>| {
        compile_cached_in_observed(&dir, src, "shade", "ps_6_6", &counters, compile_one)
    };

    let (r, missed) = cached_only(|| request(|| panic!("a cached-only miss must not compile")));
    assert!(r.is_err() && missed);
    assert_eq!(
        counters.snapshot(),
        CacheStats {
            deferred_misses: 1,
            ..Default::default()
        }
    );

    let error = request(|| Err("synthetic DXC diagnostic\nline 2".into())).unwrap_err();
    assert!(
        error.contains(&format!("{:016x}.dxil", cache_key(src, "shade", "ps_6_6"))),
        "{error}"
    );
    assert!(
        error.contains("ps_6_6, entry \"shade\", 17 B HLSL"),
        "{error}"
    );
    assert!(
        error.ends_with("synthetic DXC diagnostic\nline 2"),
        "{error}"
    );
    let invalid = request(|| Ok(b"invalid DXIL".to_vec())).unwrap_err();
    assert!(invalid.contains("invalid DXIL container"), "{invalid}");

    let (dxil, hit) = request(|| Ok(synthetic_dxil(6))).unwrap();
    assert!(!hit);
    assert_eq!(dxil, synthetic_dxil(6));
    let (_, hit) = request(|| panic!("a cache hit must not compile")).unwrap();
    assert!(hit);
    let (r, missed) = cached_only(|| request(|| panic!("a cached-only hit must not compile")));
    assert!(r.unwrap().1 && !missed);

    assert_eq!(
        counters.snapshot(),
        CacheStats {
            hits: 2,
            misses: 3,
            deferred_misses: 1,
            compilations: 3,
            compilation_failures: 2,
            compilation_errors: vec![error, invalid],
            ..Default::default()
        }
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compilation_error_samples_are_bounded_and_distinct() {
    let counters = CacheCounters::default();
    for _ in 0..25 {
        counters.failure("same shader failed".into());
    }
    assert_eq!(
        counters.snapshot().compilation_errors,
        ["same shader failed"]
    );
    for k in 0..25 {
        counters.failure(format!("another shader {k}"));
    }
    let stats = counters.snapshot();
    assert_eq!(stats.compilation_failures, 50);
    assert_eq!(stats.compilation_errors.len(), 20);
    assert_eq!(stats.compilation_errors[0], "same shader failed");
    assert_eq!(stats.compilation_errors[19], "another shader 18");
}

#[test]
fn dxil_cache_round_trip() {
    if location().is_err() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("ucl-dxil-test-{}", std::process::id()));
    let src = "[numthreads(1, 1, 1)] void main() {}";
    let (a, hit) = compile_cached_in(&dir, src, "main", "cs_6_6").unwrap();
    assert!(!hit);
    let (b, hit) = compile_cached_in(&dir, src, "main", "cs_6_6").unwrap();
    assert!(hit && a == b);
    assert_ne!(cache_key(src, "main", "cs_6_6"), cache_key(src, "main", "cs_6_7"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cache_key_tracks_the_dxc_toolchain() {
    let a = cache_key_for_toolchain("source", "main", "cs_6_6", "compiler-a/signer-a");
    assert_eq!(a, cache_key_for_toolchain("source", "main", "cs_6_6", "compiler-a/signer-a"));
    assert_ne!(a, cache_key_for_toolchain("source", "main", "cs_6_6", "compiler-b/signer-a"));
    assert_ne!(a, cache_key_for_toolchain("source", "main", "cs_6_6", "compiler-a/signer-b"));
}

#[test]
fn generated_cache_keys_ignore_only_comments_and_outer_indentation() {
    let key = |src: &str| cache_key_for_toolchain(src, "main", "cs_6_6", "tc");
    let a = "// generated\n[numthreads(1,1,1)]\nvoid main() {\n    // pc: 0000\n    uint x = 1; /* note */\n}\n";
    let b = "// another header\n[numthreads(1,1,1)]\nvoid main() {\n  uint x = 1;\n}\n";
    assert_eq!(key(a), key(b));
    assert_ne!(key(a), key(&a.replace("uint x = 1", "uint x = 2")));
    assert_ne!(key(a), key(&a.replace("uint x", "uint  x")), "spaces inside a code line remain semantic");
    assert_ne!(exact_key_for_toolchain(a, "main", "cs_6_6", "tc"), exact_key_for_toolchain(b, "main", "cs_6_6", "tc"));
}

#[test]
fn generated_cache_keys_keep_line_sensitive_sources_exact() {
    for source in [
        "uint x = __LINE__;\n",
        "#line 40\nuint x = 1;\n",
        "uint x = 1; // continued \\\nuint y = 2;\n",
        "uint x = 1; // trigraph ??/\nuint y = 2;\n",
    ] {
        assert!(!code_lines_keyable(source));
        assert_ne!(cache_key_for_toolchain(source, "main", "cs_6_6", "tc"), cache_key_for_toolchain(&format!("// other\n{source}"), "main", "cs_6_6", "tc"));
    }
}

#[test]
fn generated_cache_promotes_an_exact_legacy_entry_without_compiling() {
    let dir = std::env::temp_dir().join(format!("ucl-dxil-key-promotion-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let source = "[numthreads(1,1,1)] void main() { /* old key */ }";
    let expected = synthetic_dxil(31);
    let (_, old_hit) = compile_cached_in_with(&dir, source, "main", "cs_6_6", || Ok(expected.clone())).unwrap();
    assert!(!old_hit);
    let calls = AtomicUsize::new(0);
    let (promoted, hit) = compile_generated_in_with(&dir, source, "main", "cs_6_6", || {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(synthetic_dxil(32))
    }).unwrap();
    assert!(hit);
    assert_eq!(promoted, expected);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let twin = source.replace("old key", "different comment");
    let (shared, hit) = compile_generated_in_with(&dir, &twin, "main", "cs_6_6", || panic!("comment twin recompiled")).unwrap();
    assert!(hit && shared == expected);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn toolchain_identity_follows_dll_contents_not_modification_times() {
    let root = std::env::temp_dir().join(format!("ucl_dxc_identity_{}", std::process::id()));
    let (a, b) = (root.join("a"), root.join("b"));
    for dir in [&a, &b] {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("dxcompiler.dll"), b"MZ compiler bytes 0123456789").unwrap();
        std::fs::write(dir.join("dxil.dll"), b"MZ signer").unwrap();
    }
    // the same DLLs copied at another time (another install, a runtime sync): the same identity
    let old = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
    for name in ["dxcompiler.dll", "dxil.dll"] {
        std::fs::File::options().write(true).open(b.join(name)).unwrap().set_modified(old).unwrap();
    }
    assert_eq!(identity_of(&a), identity_of(&b));
    // another compiler of the same length, or another signer: another identity
    std::fs::write(b.join("dxcompiler.dll"), b"MZ compiler bytes 0123456788").unwrap();
    assert_ne!(identity_of(&a), identity_of(&b));
    std::fs::write(b.join("dxcompiler.dll"), b"MZ compiler bytes 0123456789").unwrap();
    assert_eq!(identity_of(&a), identity_of(&b));
    std::fs::write(b.join("dxil.dll"), b"MZ signer 2").unwrap();
    assert_ne!(identity_of(&a), identity_of(&b));
    // a missing signer is not the same as an empty one
    std::fs::remove_file(b.join("dxil.dll")).unwrap();
    let missing = identity_of(&b);
    std::fs::write(b.join("dxil.dll"), b"").unwrap();
    assert_ne!(missing, identity_of(&b));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn validates_dxil_cache_structure_and_rebuilds_corruption() {
    let valid = synthetic_dxil(7);
    assert!(valid_dxil_container(&valid));
    assert!(!valid_dxil_container(&valid[..valid.len() - 1]));
    let mut bad = valid.clone();
    bad[0] = b'X';
    assert!(!valid_dxil_container(&bad));
    let mut bad = valid.clone();
    bad[24..28].copy_from_slice(&999u32.to_le_bytes());
    assert!(!valid_dxil_container(&bad));
    let mut bad = valid.clone();
    bad[32..36].copy_from_slice(&35u32.to_le_bytes());
    assert!(!valid_dxil_container(&bad));
    let mut bad = valid.clone();
    bad[36..40].copy_from_slice(b"STAT");
    assert!(!valid_dxil_container(&bad));
    let mut bad = valid.clone();
    bad[52..56].fill(0);
    assert!(!valid_dxil_container(&bad));

    let mut overlap = vec![0u8; 80];
    overlap[..4].copy_from_slice(b"DXBC");
    overlap[20..24].copy_from_slice(&1u32.to_le_bytes());
    overlap[24..28].copy_from_slice(&80u32.to_le_bytes());
    overlap[28..32].copy_from_slice(&2u32.to_le_bytes());
    overlap[32..36].copy_from_slice(&40u32.to_le_bytes());
    overlap[36..40].copy_from_slice(&40u32.to_le_bytes());
    overlap[40..44].copy_from_slice(b"DXIL");
    overlap[44..48].copy_from_slice(&24u32.to_le_bytes());
    overlap[56..60].copy_from_slice(b"DXIL");
    assert!(!valid_dxil_container(&overlap));

    let dir = std::env::temp_dir().join(format!("ucl-dxil-corrupt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let key = cache_key("corrupt", "main", "cs_6_6");
    let file = dir.join(format!("{key:016x}.dxil"));
    std::fs::write(&file, b"truncated cache entry").unwrap();
    let calls = AtomicUsize::new(0);
    let (rebuilt, hit) = compile_cached_in_with(&dir, "corrupt", "main", "cs_6_6", || {
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(synthetic_dxil(8))
    })
    .unwrap();
    assert!(!hit);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(rebuilt, synthetic_dxil(8));
    let (_, hit) = compile_cached_in_with(&dir, "corrupt", "main", "cs_6_6", || panic!("valid rebuilt entry was not reused")).unwrap();
    assert!(hit);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rejects_invalid_fresh_dxil_without_poisoning_the_cache() {
    let dir = std::env::temp_dir().join(format!("ucl-dxil-fresh-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let key = cache_key("fresh validation", "main", "cs_6_6");
    let file = dir.join(format!("{key:016x}.dxil"));

    let error = compile_cached_in_with(&dir, "fresh validation", "main", "cs_6_6", || Ok(b"not DXIL".to_vec())).unwrap_err();
    assert!(error.contains("invalid DXIL container"));
    assert!(!file.exists());

    let valid = synthetic_dxil(11);
    let (rebuilt, hit) = compile_cached_in_with(&dir, "fresh validation", "main", "cs_6_6", || Ok(valid.clone())).unwrap();
    assert!(!hit);
    assert_eq!(rebuilt, valid);
    let (_, hit) = compile_cached_in_with(&dir, "fresh validation", "main", "cs_6_6", || panic!("valid retry was not cached")).unwrap();
    assert!(hit);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_cache_misses_compile_once() {
    let dir = std::env::temp_dir().join(format!("ucl-dxil-flight-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let calls = AtomicUsize::new(0);
    let hits = AtomicUsize::new(0);
    let counters = CacheCounters::default();
    std::thread::scope(|s| {
        let mut threads = Vec::new();
        for _ in 0..8 {
            threads.push(s.spawn(|| {
                let (dxil, hit) = compile_cached_in_observed(&dir, "same source", "main", "cs_6_6", &counters, || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(25));
                    Ok(synthetic_dxil(4))
                })
                .unwrap();
                assert_eq!(dxil, synthetic_dxil(4));
                hits.fetch_add(hit as usize, Ordering::SeqCst);
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(hits.load(Ordering::SeqCst), 7);
    let stats = counters.snapshot();
    assert_eq!(stats.compilations, 1);
    assert_eq!(stats.compilation_failures, 0);
    assert_eq!(stats.hits + stats.coalesced_hits, 7);
    assert_eq!(stats.misses, 1 + stats.coalesced_hits);
    assert_eq!(stats.hits + stats.misses, 8);
    assert_eq!(stats.deferred_misses, 0);

    // A cached-only attempt (non-blocking pipeline creation on the title's thread) does not
    // wait for a worker compiling the same shader: it misses at once.
    std::thread::scope(|s| {
        let worker = s.spawn(|| {
            compile_cached_in_with(&dir, "slow", "main", "cs_6_6", || {
                std::thread::sleep(Duration::from_millis(400));
                Ok(synthetic_dxil(5))
            })
        });
        std::thread::sleep(Duration::from_millis(50));
        let t0 = std::time::Instant::now();
        let (r, missed) = cached_only(|| compile_cached_in_with(&dir, "slow", "main", "cs_6_6", || Ok(synthetic_dxil(5))));
        assert!(r.is_err() && missed, "cached-only: a miss");
        assert!(t0.elapsed() < Duration::from_millis(200), "cached-only waited {:?} for the compile", t0.elapsed());
        worker.join().unwrap().unwrap();
    });

    // A failed leader releases the flight; the next caller can retry.
    let failed = compile_cached_in_with(&dir, "retry", "main", "cs_6_6", || Err("synthetic failure".into()));
    assert!(failed.is_err());
    let (dxil, hit) = compile_cached_in_with(&dir, "retry", "main", "cs_6_6", || Ok(synthetic_dxil(9))).unwrap();
    assert!(!hit);
    assert_eq!(dxil, synthetic_dxil(9));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn different_cache_keys_do_not_block_each_other() {
    let dir = std::env::temp_dir().join(format!("ucl-dxil-parallel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|s| {
        let a = s.spawn(|| compile_cached_in_with(&dir, "source a", "main", "cs_6_6", || {
            barrier.wait();
            Ok(synthetic_dxil(1))
        }));
        let b = s.spawn(|| compile_cached_in_with(&dir, "source b", "main", "cs_6_6", || {
            barrier.wait();
            Ok(synthetic_dxil(2))
        }));
        assert_eq!(a.join().unwrap().unwrap().0, synthetic_dxil(1));
        assert_eq!(b.join().unwrap().unwrap().0, synthetic_dxil(2));
    });
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn path_aliases_share_the_same_cache_flight() {
    let root = std::env::temp_dir().join(format!("ucl-dxil-alias-{}", std::process::id()));
    let dir = root.join("cache");
    let child = dir.join("child");
    let alias = child.join("..");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&child).unwrap();
    assert_eq!(normalized_cache_dir(&dir), normalized_cache_dir(&alias));
    assert_eq!(normalized_cache_dir(&root.join("future")), normalized_cache_dir(&child.join("..").join("..").join("future")));
    let key = cache_key("aliased source", "main", "cs_6_6");
    assert_eq!(
        cache_mutex_name(&dir.join(format!("{key:016x}.dxil"))),
        cache_mutex_name(&alias.join(format!("{key:016x}.dxil")))
    );

    let start = std::sync::Barrier::new(2);
    let calls = AtomicUsize::new(0);
    let hits = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            start.wait();
            compile_cached_in_with(&dir, "aliased source", "main", "cs_6_6", || {
                calls.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(50));
                Ok(synthetic_dxil(12))
            })
            .unwrap()
        });
        let second = scope.spawn(|| {
            start.wait();
            compile_cached_in_with(&alias, "aliased source", "main", "cs_6_6", || {
                calls.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(50));
                Ok(synthetic_dxil(12))
            })
            .unwrap()
        });
        for result in [first.join().unwrap(), second.join().unwrap()] {
            assert_eq!(result.0, synthetic_dxil(12));
            hits.fetch_add(result.1 as usize, Ordering::SeqCst);
        }
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn process_cache_mutex_serializes_the_same_file() {
    let file = std::env::temp_dir().join(format!("ucl-dxil-mutex-{}-{}.dxil", std::process::id(), cache_key("mutex", "main", "cs_6_6")));
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (second_tx, second_rx) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        let first_file = file.clone();
        s.spawn(move || {
            let _guard = process_cache_lock(&first_file).unwrap();
            held_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        held_rx.recv().unwrap();
        s.spawn(move || {
            let _guard = process_cache_lock(&file).unwrap();
            second_tx.send(()).unwrap();
        });
        assert!(second_rx.recv_timeout(Duration::from_millis(30)).is_err());
        release_tx.send(()).unwrap();
        second_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    });
}

#[test]
fn dxc_compile_failure_is_cached_and_skips_recompilation() {
    let dir = std::env::temp_dir().join(format!("ucl-dxil-neg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let counters = CacheCounters::default();
    let src = "float4 main() : SV_Target { return bad_op(); }";

    // 1. Deterministic DXC failure ("dxc: ...") is compiled once and cached in `.err`.
    let first = compile_cached_in_observed(&dir, src, "main", "ps_6_6", &counters, || {
        Err("dxc: error: undeclared identifier 'bad_op'".into())
    })
    .unwrap_err();
    assert!(first.contains("undeclared identifier 'bad_op'"), "{first}");
    assert_eq!(counters.snapshot().compilations, 1);
    assert_eq!(counters.snapshot().compilation_failures, 1);

    // 2. Subsequent runs (normal and cached_only) return the exact cached error with 0 compiles.
    let second = compile_cached_in_observed(&dir, src, "main", "ps_6_6", &counters, || {
        panic!("cached DXC failure must not invoke compiler again")
    })
    .unwrap_err();
    assert_eq!(second, first);
    let (probe, missed) = cached_only(|| {
        compile_cached_in_observed(&dir, src, "main", "ps_6_6", &counters, || {
            panic!("cached_only hit on DXC failure must not compile")
        })
    });
    assert!(!missed);
    assert_eq!(probe.unwrap_err(), first);
    assert_eq!(counters.snapshot().compilations, 1);
    assert_eq!(counters.snapshot().compilation_failures, 1);

    // 3. Different profile/key misses the old marker and compiles cleanly.
    let (dxil, hit) = compile_cached_in_observed(&dir, src, "main", "cs_6_6", &counters, || {
        Ok(synthetic_dxil(7))
    })
    .unwrap();
    assert!(!hit);
    assert_eq!(dxil, synthetic_dxil(7));
    assert_eq!(counters.snapshot().compilations, 2);

    // 4. Transient non-DXC errors (e.g. missing DLL) and DXC internal errors are never cached.
    let transient_src = "transient missing dxc";
    let _ = compile_cached_in_observed(&dir, transient_src, "main", "cs_6_6", &counters, || {
        Err("dxcompiler.dll not found".into())
    })
    .unwrap_err();
    let (ok, hit) = compile_cached_in_observed(&dir, transient_src, "main", "cs_6_6", &counters, || {
        Ok(synthetic_dxil(8))
    })
    .unwrap();
    assert!(!hit);
    assert_eq!(ok, synthetic_dxil(8));

    let ice_src = "transient dxc internal error";
    let _ = compile_cached_in_observed(&dir, ice_src, "main", "cs_6_6", &counters, || {
        Err("dxc: Internal Compiler error: out of memory".into())
    })
    .unwrap_err();
    let (ok_ice, hit_ice) = compile_cached_in_observed(&dir, ice_src, "main", "cs_6_6", &counters, || {
        Ok(synthetic_dxil(9))
    })
    .unwrap();
    assert!(!hit_ice);
    assert_eq!(ok_ice, synthetic_dxil(9));

    let _ = std::fs::remove_dir_all(&dir);
}
