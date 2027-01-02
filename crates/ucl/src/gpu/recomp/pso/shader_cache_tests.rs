#![cfg(feature = "t-recomp")]
use super::*;

/// The switch form (no heap windows, or a pipeline retried in it) has 4 root UAVs: a wider
/// count there is 4, which every translator takes; the heap form keeps all of them.
#[test]
fn the_switch_form_never_asks_for_more_windows_than_root_uavs() {
    let heap = super::super::HEAP_WINDOWS;
    // (`UCL_HEAP_FLAT=1` adds its own flag to the heap form: not what this checks)
    let windows_for = |n, h| windows_for_mode(n, h) & !super::super::HEAP_FLAT;
    assert_eq!(windows_for(16, false), 4);
    assert_eq!(windows_for(8, false), 4);
    assert_eq!(windows_for(16, true), 16 | heap);
    assert_eq!((windows_for(4, false), windows_for(4, true)), (4, 4 | heap));
    assert_eq!((windows_for(1, false), windows_for(1, true)), (1, 1));
    for n in [1u32, 2, 4, 8, 16] {
        for h in [false, true] {
            let w = windows_for(n, h);
            assert!(super::super::valid_window_count((w & !heap) as usize, w & heap != 0), "{n} windows, heap {h}: {w:#x}");
        }
    }
}

#[test]
fn heap_flat_partitions_only_compute_cache_keys() {
    let windows = 4 | super::super::HEAP_WINDOWS | super::super::HEAP_FLAT;
    for stage in [Stage::Compute, Stage::Mesh] {
        assert_eq!(windows_for_stage(windows, stage), windows);
    }
    for stage in [Stage::Vertex, Stage::Pixel, Stage::Geometry] {
        assert_eq!(windows_for_stage(windows, stage), windows & !super::super::HEAP_FLAT);
    }
}

#[test]
fn translated_identity_tracks_sources_and_dxc() {
    let built_source = env!("UCL_TRANSLATOR_SOURCE_ID");
    assert_eq!(built_source.len(), 16);
    assert!(u64::from_str_radix(built_source, 16).is_ok());
    let a = translated::identity_for("source-a", "dxc-a");
    assert_ne!(a, 0);
    assert_eq!(a, translated::identity_for("source-a", "dxc-a"));
    assert_ne!(a, translated::identity_for("source-b", "dxc-a"));
    assert_ne!(a, translated::identity_for("source-a", "dxc-b"));
}

#[test]
fn translated_namespace_tracks_every_request_input() {
    let dir = PathBuf::from("cache");
    let base = translated::file(&dir, 42, b"console", Stage::Compute, 3, 2, false);
    let paths = [
        base.clone(),
        translated::file(&dir, 43, b"console", Stage::Compute, 3, 2, false),
        translated::file(&dir, 42, b"consolf", Stage::Compute, 3, 2, false),
        translated::file(&dir, 42, b"console", Stage::Vertex, 3, 2, false),
        translated::file(&dir, 42, b"console", Stage::Compute, 4, 2, false),
        translated::file(&dir, 42, b"console", Stage::Compute, 3, 3, false),
        translated::file(&dir, 42, b"console", Stage::Compute, 3, 2, true),
    ];
    assert_eq!(paths.iter().collect::<std::collections::HashSet<_>>().len(), paths.len());
    assert!(base.starts_with(dir.join("translated").join("v2").join("000000000000002a")));
}

/// A translation on disk comes back for the same bytes and semantic identity only: other
/// bytes of the same length, another translator/toolchain or a cut file are misses.
#[test]
fn translations_on_disk_need_the_same_bytes_and_identity() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-{}", std::process::id()));
    let path = dir.join("t.bin");
    let c = Compiled { dispatch_chain: None, dxil: synthetic_dxil(5), samplers: vec![([7, 8, 9, 10], true), ([1, 2, 3, 4], false)], dispatch_remap: Some((2, 1)) };
    translated::store_in(&path, 42, b"console", &c);
    let back = translated::load_in(&path, 42, b"console").expect("stored");
    assert_eq!((back.dxil, back.samplers, back.dispatch_remap), (c.dxil.clone(), c.samplers.clone(), c.dispatch_remap));
    assert!(translated::load_in(&path, 43, b"console").is_none(), "another identity");
    assert!(translated::load_in(&path, 42, b"consolf").is_none(), "other bytes");
    let full = std::fs::read(&path).unwrap();
    std::fs::write(&path, &full[..full.len() - 1]).unwrap();
    assert!(translated::load_in(&path, 42, b"console").is_none(), "a cut file");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn translated_v2_ignores_valid_entries_outside_its_namespace() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-legacy-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let blob = b"console";
    let ident = 42;
    let unnamespaced = dir.join("translated").join(format!("{:016x}_Compute_0_1_0.bin", crate::gpu::shader::fnv64(blob)));
    // Use a valid v2 payload so the miss proves the namespace, rather than header parsing,
    // kept the old root-level location out of consideration.
    let old = compiled(3);
    translated::store_in(&unnamespaced, ident, blob, &old);

    let mut calls = 0;
    let first = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || {
        calls += 1;
        Ok(compiled(7))
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(first.dxil, synthetic_dxil(7));
    assert!(unnamespaced.exists());
    assert!(translated::file(&dir, ident, blob, Stage::Compute, 0, 1, false).exists());

    let second = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || panic!("v2 entry was not reused")).unwrap();
    assert_eq!(second.dxil, first.dxil);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Direct DXIL entries have their own identity per routing mode and translator version;
/// the HLSL identity is the pre-direct one (its entries stay valid).
#[test]
fn direct_dxil_identity_never_collides_with_hlsl() {
    use translated::{identity_for, identity_with, Backend};
    let hlsl = identity_with("s", "t", Backend::Hlsl, 1);
    assert_eq!(hlsl, identity_for("s", "t"));
    assert_eq!(hlsl, identity_with("s", "t", Backend::Hlsl, 2), "the direct version does not touch HLSL entries");
    let ids = [
        hlsl,
        identity_with("s", "t", Backend::DirectCompute, 1),
        identity_with("s", "t", Backend::DirectAll, 1),
        identity_with("s", "t", Backend::DirectCompute, 2),
        identity_with("s2", "t", Backend::DirectCompute, 1),
        identity_with("s", "t2", Backend::DirectCompute, 1),
    ];
    assert!(ids.iter().all(|&i| i != 0));
    assert_eq!(ids.iter().collect::<std::collections::HashSet<_>>().len(), ids.len());
}

/// An edit of the direct translator's sources changes the direct entries' identity (no
/// `TRANSLATOR_VERSION` bump needed) and leaves the HLSL path's.
#[test]
fn direct_dxil_identity_tracks_its_sources() {
    use translated::{direct_version, identity_with, Backend};
    let built = env!("UCL_DIRECT_DXIL_SOURCE_ID");
    assert_eq!(built.len(), 16);
    assert!(u64::from_str_radix(built, 16).is_ok());
    let id = |backend, version, source| identity_with("s", "t", backend, direct_version(version, source));
    for backend in [Backend::DirectCompute, Backend::DirectAll] {
        assert_ne!(id(backend, 7, built), id(backend, 7, "edited"), "{backend:?}: edited sources, same version");
        assert_ne!(id(backend, 7, built), id(backend, 8, built), "{backend:?}: a version bump");
    }
    assert_eq!(id(Backend::Hlsl, 7, built), id(Backend::Hlsl, 8, "edited"));
}

#[test]
fn huge_direct_threshold_from_env() {
    assert_eq!(huge_direct_min_from(None), Some(HUGE_DIRECT_MIN_DEFAULT));
    assert_eq!(huge_direct_min_from(Some("1")), Some(HUGE_DIRECT_MIN_DEFAULT));
    assert_eq!(huge_direct_min_from(Some("0")), None);
    assert_eq!(huge_direct_min_from(Some(" 200 ")), Some(200 << 10));
    assert_eq!(huge_direct_min_from(Some("junk")), Some(HUGE_DIRECT_MIN_DEFAULT));
}

/// Hit / miss through a temp cache dir: a direct entry is reused by the same identity and
/// is a miss for the HLSL identity (and the other way round) for the same request.
#[test]
fn direct_and_hlsl_disk_entries_are_separate() {
    use translated::{cached_in, identity_with, Backend};
    let dir = std::env::temp_dir().join(format!("ucl-translated-direct-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let blob = b"console-direct";
    let hlsl = identity_with("s", "t", Backend::Hlsl, 1);
    let direct = identity_with("s", "t", Backend::DirectCompute, 1);
    let go = |ident, marker: u8, calls: &mut u32| {
        cached_in(&dir, ident, blob, Stage::Compute, 0, 1, true, || {
            *calls += 1;
            Ok(compiled(marker))
        })
        .unwrap()
        .dxil[67]
    };
    let mut calls = 0;
    assert_eq!(go(direct, 1, &mut calls), 1);
    assert_eq!(go(direct, 9, &mut calls), 1, "direct hit");
    assert_eq!(calls, 1);
    assert_eq!(go(hlsl, 2, &mut calls), 2, "HLSL misses the direct entry");
    assert_eq!(calls, 2);
    assert_eq!(go(hlsl, 9, &mut calls), 2, "HLSL hit");
    assert_eq!(go(direct, 9, &mut calls), 1, "direct entry not overwritten");
    assert_eq!(calls, 2);
    let v2 = identity_with("s", "t", Backend::DirectCompute, 2);
    assert_eq!(go(v2, 3, &mut calls), 3, "a version bump misses");
    // another split_wave64 / sampler base is another entry
    let other = cached_in(&dir, direct, blob, Stage::Compute, 0, 1, false, || Ok(compiled(4))).unwrap();
    assert_eq!(other.dxil[67], 4);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Only compute HLSL that DXC would compile unoptimised goes to the direct translator.
#[test]
fn only_enormous_compute_hlsl_is_rerouted() {
    let at = dxc::UNOPTIMISED_ABOVE;
    assert!(enormous(Stage::Compute, at + 1));
    assert!(!enormous(Stage::Compute, at), "compiled at -O1 as before");
    assert!(!enormous(Stage::Vertex, at + 1));
    assert!(!enormous(Stage::Pixel, at + 1));
}

/// A rerouted translation comes back from the disk under its own identity, which follows the
/// direct translator's version; the HLSL path's entries are not touched by a version bump.
#[test]
fn rerouted_disk_entries_follow_the_direct_translator() {
    use translated::{cached_rerouted, rerouted_identity};
    let dir = std::env::temp_dir().join(format!("ucl-translated-rerouted-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (enormous_blob, plain_blob) = (b"console-enormous".as_slice(), b"console-plain".as_slice());
    let ident = 0x1234;
    let go = |blob: &[u8], version: u64, marker: u8, rerouted: bool, calls: &mut u32| {
        cached_rerouted(&dir, ident, version, blob, Stage::Compute, 0, 1, true, || {
            *calls += 1;
            Ok((compiled(marker), rerouted))
        })
        .unwrap()
        // (`compiled`: a DXIL container whose marker byte is 67, not its first byte)
        .dxil[67]
    };
    let mut calls = 0;
    assert_eq!(go(enormous_blob, 7, 1, true, &mut calls), 1);
    assert_eq!(go(enormous_blob, 7, 9, true, &mut calls), 1, "rerouted hit");
    assert_eq!(calls, 1);
    let eff_ident = translated::effective_identity(ident, enormous_blob, Stage::Compute);
    let eff_direct = translated::effective_identity_for(7, enormous_blob, Stage::Compute, true);
    let rerouted_file = translated::file(&dir, rerouted_identity(eff_ident, eff_direct), enormous_blob, Stage::Compute, 0, 1, true);
    assert!(rerouted_file.exists(), "kept under the rerouted identity");
    assert!(!translated::file(&dir, eff_ident, enormous_blob, Stage::Compute, 0, 1, true).exists(), "not under the HLSL one");
    assert_eq!(go(plain_blob, 7, 2, false, &mut calls), 2);
    assert_eq!(calls, 2);
    // a new direct translator: the rerouted program is translated again, the HLSL one is not
    assert_eq!(go(enormous_blob, 8, 3, true, &mut calls), 3, "a version bump misses");
    assert_eq!(go(plain_blob, 8, 9, false, &mut calls), 2, "HLSL entry kept");
    assert_eq!(calls, 3);
    assert_ne!(rerouted_identity(ident, 7), ident);
    assert_ne!(rerouted_identity(ident, 7), rerouted_identity(ident + 1, 7));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rerouted_disk_entries_follow_compact_nesting_policy() {
    use std::process::Command;

    const RUN: &str = "UCL_TEST_REROUTED_CACHE_RUN";
    if let Ok(case) = std::env::var(RUN) {
        let (marker, expected) = case.split_once(':').unwrap();
        let marker = marker.parse::<u8>().unwrap();
        let read = |blob: &[u8], value, rerouted| {
            translated::cached(&dxc::cache_dir(), blob, Stage::Compute, 0, 1, true, || {
                Ok((compiled(value), rerouted))
            }).unwrap().dxil[67]
        };
        assert_eq!(read(b"console-enormous", marker, true), expected.parse::<u8>().unwrap());
        assert_eq!(read(b"console-plain", marker + 16, false), 17);
        return;
    }

    // These identities use OnceLock. Restart to test what changing real CLI settings does
    // to a shared disk cache, including the HLSL entry written by the first process.
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("ucl-translated-nesting-{}-{nonce}", std::process::id()));
    for (nest, split, case) in [
        ("0", "12500", "1:1"),
        ("4", "12500", "2:2"),
        ("4", "0", "3:3"),
        ("off", "12500", "9:1"),
        ("4", "12500", "9:2"),
        ("4", "0", "9:3"),
    ] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["gpu::recomp::pso::shader_cache_tests::rerouted_disk_entries_follow_compact_nesting_policy", "--exact", "--nocapture"])
            .env(RUN, case)
            .env("UCL_DXIL_CACHE", &dir)
            .env("UCL_TRANSLATED_CACHE", "1")
            .env("UCL_DIRECT_DXIL", "0")
            .env("UCL_DIRECT_COMPACT_NEST", nest)
            .env("UCL_DIRECT_SPLIT_INSTRUCTIONS", split)
            .output().unwrap();
        assert!(out.status.success(), "nest={nest}, split={split}: {}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn key(hash: u64) -> ShaderKey {
    ShaderKey {
        hash,
        stage: Stage::Compute,
        sampler_base: 0,
        windows: 1,
        split_wave64: false,
        rt32_mask: 0,
        quad_sample_mask: false,
        ps_absent_lane_own: true,
        nv_user_zero: false,
        intel_workarounds: false,
        exact_rcp: false,
        compact_lds: false,
        execz_middle: false,
        cache_dir: "cache".into(),
    }
}

fn synthetic_dxil(marker: u8) -> Vec<u8> {
    let mut b = vec![0u8; 68];
    b[..4].copy_from_slice(b"DXBC");
    b[20..24].copy_from_slice(&1u32.to_le_bytes());
    b[24..28].copy_from_slice(&68u32.to_le_bytes());
    b[28..32].copy_from_slice(&1u32.to_le_bytes());
    b[32..36].copy_from_slice(&36u32.to_le_bytes());
    b[36..40].copy_from_slice(b"DXIL");
    b[40..44].copy_from_slice(&24u32.to_le_bytes());
    b[52..56].copy_from_slice(b"DXIL");
    b[67] = marker;
    b
}

#[test]
fn translated_cache_rejects_corrupt_dxil_payload_and_rebuilds() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-corrupt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let blob = b"console-corrupt";
    let ident = 42u64;
    let path = translated::file(&dir, ident, blob, Stage::Compute, 0, 1, false);

    // Store a valid entry first, then corrupt only the DXIL payload while keeping the
    // UCLTRAN2 header and payload length intact (e.g. zeroed blocks after a hard reset).
    let valid = Compiled { dispatch_chain: None, dxil: synthetic_dxil(1), samplers: vec![([1, 2, 3, 4], false)], dispatch_remap: None };
    translated::store_in(&path, ident, blob, &valid);
    let mut raw = std::fs::read(&path).unwrap();
    let dxil_start = raw.len() - valid.dxil.len();
    raw[dxil_start..].fill(0);
    std::fs::write(&path, &raw).unwrap();
    assert!(translated::load_in(&path, ident, blob).is_none(), "zeroed DXIL payload must not load as a cache hit");

    // Also corrupt only the inner DXIL magic inside an otherwise valid-looking DXBC chunk.
    let mut bad_inner = valid.dxil.clone();
    bad_inner[52..56].fill(0);
    raw[dxil_start..].copy_from_slice(&bad_inner);
    std::fs::write(&path, &raw).unwrap();
    assert!(translated::load_in(&path, ident, blob).is_none(), "corrupt inner DXIL header must not load as a cache hit");

    // `cached_in` must rebuild, overwrite the corrupt file on disk, and reuse the rebuilt entry.
    let mut calls = 0usize;
    let rebuilt = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || {
        calls += 1;
        Ok(Compiled { dispatch_chain: None, dxil: synthetic_dxil(9), samplers: vec![([5, 6, 7, 8], true)], dispatch_remap: None })
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(rebuilt.dxil, synthetic_dxil(9));

    let cached = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || {
        panic!("rebuilt translated cache entry was not reused")
    })
    .unwrap();
    assert_eq!(cached.dxil, synthetic_dxil(9));
    assert_eq!(cached.samplers, vec![([5, 6, 7, 8], true)]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn translated_cache_rejects_invalid_fresh_dxil_without_poisoning_disk() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-fresh-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let blob = b"console-fresh";
    let ident = 42u64;
    let path = translated::file(&dir, ident, blob, Stage::Compute, 0, 1, false);

    let err = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || {
        Ok(Compiled { dispatch_chain: None, dxil: b"not DXIL".to_vec(), samplers: Vec::new(), dispatch_remap: None })
    })
    .err()
    .expect("invalid fresh DXIL must be rejected");
    assert!(err.contains("invalid DXIL container"), "{err}");
    assert!(!path.exists(), "invalid fresh DXIL must not be written to disk");

    translated::store_in(&path, ident, blob, &Compiled { dispatch_chain: None, dxil: b"not DXIL".to_vec(), samplers: Vec::new(), dispatch_remap: None });
    assert!(!path.exists(), "store_in must not write an invalid DXIL container");

    // A real container emitted by the direct DXIL backend must be accepted and cached.
    let real_direct = crate::gpu::dxil::shader::Shader::new(crate::gpu::dxil::container::Stage::Compute, (6, 6)).finish([1, 1, 1], None);
    let stored = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || {
        Ok(Compiled { dispatch_chain: None, dxil: real_direct.clone(), samplers: Vec::new(), dispatch_remap: None })
    })
    .unwrap();
    assert_eq!(stored.dxil, real_direct);
    let hit = translated::cached_in(&dir, ident, blob, Stage::Compute, 0, 1, false, || {
        panic!("valid direct DXIL entry was not reused")
    })
    .unwrap();
    assert_eq!(hit.dxil, real_direct);
    let _ = std::fs::remove_dir_all(&dir);
}

fn compiled(marker: u8) -> Compiled {
    Compiled {
        dispatch_chain: None,
        dxil: synthetic_dxil(marker),
        samplers: vec![([marker as u32; 4], false)],
        dispatch_remap: None,
    }
}

#[test]
fn translated_cache_reuses_unsplit_read_buffer() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-buffer-{}", std::process::id()));
    let path = dir.join("entry");
    let blob = b"console-buffer";
    for count in [0, 1, 65] {
        let mut expected = compiled(7);
        expected.samplers = (0..count).map(|i| ([i, i + 1, i + 2, i + 3], i % 2 != 0)).collect();
        translated::store_in(&path, 42, blob, &expected);
        let raw = std::fs::read(&path).unwrap();
        let (ptr, capacity) = (raw.as_ptr(), raw.capacity());
        let actual = translated::decode_entry(raw, 42, blob).unwrap();
        assert_eq!(actual.dxil, expected.dxil);
        assert_eq!(actual.samplers, expected.samplers);
        assert!(actual.dispatch_chain.is_none());
        assert_eq!(actual.dxil.as_ptr(), ptr, "reuse the file allocation");
        assert_eq!(actual.dxil.capacity(), capacity);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn translated_cache_buffer_decode_preserves_validation_and_split_entries() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-decode-{}", std::process::id()));
    let path = dir.join("entry");
    let blob = b"console-decode";
    let mut expected = compiled(9);
    translated::store_in(&path, 42, blob, &expected);
    let raw = std::fs::read(&path).unwrap();
    for len in 0..raw.len() {
        assert!(translated::decode_entry(raw[..len].to_vec(), 42, blob).is_none(), "truncated at {len}");
    }
    for count in 1..=16 {
        let mut trailing = raw.clone();
        trailing.resize(raw.len() + count, 0);
        assert!(translated::decode_entry(trailing, 42, blob).is_none(), "{count} trailing bytes");
    }

    let chain = Arc::new(crate::gpu::dxil::kernel::DispatchChain {
        dwords_per_group: 8,
        pieces: vec![synthetic_dxil(2), synthetic_dxil(3)],
    });
    expected.dispatch_chain = Some(chain.clone());
    translated::store_in(&path, 42, blob, &expected);
    let split = std::fs::read(&path).unwrap();
    let actual = translated::load_in(&path, 42, blob).unwrap();
    assert_eq!(actual.dxil, expected.dxil);
    assert_eq!(actual.samplers, expected.samplers);
    let actual_chain = actual.dispatch_chain.unwrap();
    assert_eq!(actual_chain.dwords_per_group, chain.dwords_per_group);
    assert_eq!(actual_chain.pieces, chain.pieces);
    for len in raw.len() + 1..split.len() {
        assert!(translated::decode_entry(split[..len].to_vec(), 42, blob).is_none(), "split truncated at {len}");
    }
    for offset in [0, 4, 8, 12] {
        let mut corrupt = split.clone();
        corrupt[raw.len() + offset..raw.len() + offset + 4].fill(0);
        assert!(translated::decode_entry(corrupt, 42, blob).is_none(), "invalid split field at {offset}");
    }
    let mut trailing = split;
    trailing.push(0);
    assert!(translated::decode_entry(trailing, 42, blob).is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn shader_cache_skips_repeated_translation_and_disk_lookups() {
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    let mut calls = 0;
    let first = cached_shader(&cache, key(1), b"a", || {
        calls += 1;
        Ok(compiled(7))
    })
    .unwrap();
    for _ in 0..100 {
        let next = cached_shader(&cache, key(1), b"a", || {
            panic!("repeated shader reached the compiler path")
        })
        .unwrap();
        assert!(Arc::ptr_eq(&first, &next));
        assert_eq!(next.dxil, first.dxil);
        assert_eq!(next.samplers, first.samplers);
    }
    assert_eq!(calls, 1);
    let mut owned = first.as_ref().clone();
    owned.dxil[67] = 99;
    owned.samplers.clear();
    assert_eq!(first.dxil[67], 7);
    assert_eq!(first.samplers.len(), 1);
}

#[test]
fn shader_cache_checks_context_and_blob_bytes() {
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    let original = key(7);
    let a = cached_shader(&cache, original.clone(), b"a", || Ok(compiled(1))).unwrap();
    for changed in [
        ShaderKey {
            stage: Stage::Vertex,
            ..original.clone()
        },
        ShaderKey {
            sampler_base: 1,
            ..original.clone()
        },
        ShaderKey {
            windows: 2,
            ..original.clone()
        },
        ShaderKey {
            cache_dir: "other cache".into(),
            ..original.clone()
        },
    ] {
        let b = cached_shader(&cache, changed, b"a", || Ok(compiled(2))).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(b.dxil[67], 2);
    }
    let b = cached_shader(&cache, original.clone(), b"b", || Ok(compiled(3))).unwrap();
    assert_eq!(b.dxil[67], 3);
    let a_again =
        cached_shader(&cache, original, b"a", || panic!("original entry lost")).unwrap();
    assert!(Arc::ptr_eq(&a, &a_again));
}

#[test]
fn shader_cache_retries_failed_and_deferred_compiles() {
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    assert!(cached_shader(&cache, key(1), b"a", || Err("compile failed".into())).is_err());
    let dir = std::env::temp_dir().join(format!("ucl-shader-probe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (result, missed) = dxc::cached_only(|| {
        cached_shader(&cache, key(1), b"a", || {
            let dxil = dxc::compile_cached_in(&dir, "probe", "main", "cs_6_6")?.0;
            Ok(Compiled {
                        dispatch_chain: None,
                dxil,
                samplers: Vec::new(),
                dispatch_remap: None,
            })
        })
    });
    assert!(result.is_err() && missed);
    assert!(cache.lock().unwrap().entries.is_empty());
    let t = cached_shader(&cache, key(1), b"a", || Ok(compiled(9))).unwrap();
    assert_eq!(t.dxil[67], 9);
}

#[test]
fn shader_cache_evicts_old_entries_and_skips_oversized_shaders() {
    let t = Arc::new(compiled(1));
    let limit = 2 * ShaderEntry {
        key: key(1),
        blob: b"a".to_vec(),
        shader: t.clone(),
        gen: 0,
    }
    .bytes();
    let mut cache = ShaderCache::new(limit);
    cache.insert(key(1), b"a", t.clone());
    cache.insert(key(2), b"b", t.clone());
    assert!(cache.get(&key(1), b"a").is_some());
    cache.insert(key(3), b"c", t.clone());
    assert!(cache.get(&key(2), b"b").is_none());
    assert!(cache.get(&key(1), b"a").is_some());
    assert!(cache.get(&key(3), b"c").is_some());
    cache.insert(
        key(4),
        b"d",
        Arc::new(Compiled {
            dispatch_chain: None,
            dxil: vec![0; limit + 1],
            samplers: Vec::new(),
            dispatch_remap: None,
        }),
    );
    assert!(cache.get(&key(4), b"d").is_none());
    assert_eq!(cache.bytes, limit);
    assert_eq!(cache.entries.len(), 2);
    let mut cache = ShaderCache::new(64 << 20);
    for i in 0..=(SHADER_CACHE_MAX_ENTRIES as u64) {
        cache.insert(key(i), b"a", t.clone());
    }
    assert_eq!(cache.entries.len(), SHADER_CACHE_MAX_ENTRIES);
    assert!(cache.get(&key(0), b"a").is_none());
}

#[test]
fn shader_cache_charges_split_piece_capacity_on_insert() {
    let mut split = compiled(7);
    split.dispatch_chain = Some(Arc::new(crate::gpu::dxil::kernel::DispatchChain {
        dwords_per_group: 8,
        pieces: vec![vec![0u8; 4096], vec![0u8; 2048]],
    }));
    let split = Arc::new(split);
    let entry = ShaderEntry { key: key(1), blob: b"split".to_vec(), shader: split.clone(), gen: 0 };
    let piece_bytes: usize = split.dispatch_chain.as_ref().unwrap().pieces.iter().map(Vec::capacity).sum();
    let mut cache = ShaderCache::new(entry.bytes() - piece_bytes);
    cache.insert(key(1), b"split", split);
    assert!(cache.entries.is_empty(), "a split shader larger than the byte budget is not admitted");
    assert_eq!(cache.bytes, 0);
}

#[test]
fn shader_cache_coalesces_concurrent_same_key_compiles() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    let compiles = AtomicUsize::new(0);
    let barrier = std::sync::Barrier::new(4);
    let k = key(0xC0A1_E5CE);
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for _ in 0..4 {
            let cache = &cache;
            let compiles = &compiles;
            let barrier = &barrier;
            let k = k.clone();
            threads.push(scope.spawn(move || {
                barrier.wait();
                cached_shader(cache, k, b"shared-ms", || {
                    compiles.fetch_add(1, Ordering::AcqRel);
                    std::thread::sleep(std::time::Duration::from_millis(40));
                    Ok(compiled(0x42))
                })
            }));
        }
        let results: Vec<_> = threads.into_iter().map(|t| t.join().unwrap().unwrap()).collect();
        assert_eq!(compiles.load(Ordering::Acquire), 1, "concurrent same-key translates must coalesce to 1");
        for r in &results[1..] {
            assert!(Arc::ptr_eq(&results[0], r));
        }
    });
}

fn synthetic_mesh_container() -> Vec<u8> {
    use crate::gpu::xbox::tests::{container, dxil_part, fssm, CODE};
    use crate::gpu::xbox::shader_container::mesh_psv;
    let psv0 = mesh_psv(3, 1, [32, 1, 1], [0, 0]);

    // Minimal OSG1 with SV_Position (system_value = 1, mask = 0xF, float = 3).
    let name = b"SV_Position\0";
    let mut osg1 = Vec::new();
    osg1.extend_from_slice(&1u32.to_le_bytes()); // count
    osg1.extend_from_slice(&8u32.to_le_bytes()); // offset
    let name_off = (8 + 32) as u32;
    for w in [0u32, name_off, 0, 1, 3, 0, 0x0F0F, 0] {
        osg1.extend_from_slice(&w.to_le_bytes());
    }
    osg1.extend_from_slice(name);

    let f = fssm(&CODE, &[(7, 0)]);
    container(&[
        (b"SFI0", &[0; 8]),
        (b"HASH", &[0; 20]),
        (b"OSG1", &osg1),
        (b"PSV0", &psv0),
        (b"DXIL", &dxil_part(13, &[f])),
    ])
}

#[test]
fn console_mesh_caches_hlsl_compute_pass_in_memory_and_on_disk() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let blob = synthetic_mesh_container();
    let dir = std::env::temp_dir().join(format!("ucl-mesh-hlsl-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = Mutex::new(ShaderCache::new(64 << 20));
    let compiles = AtomicUsize::new(0);

    let run = |c: &Mutex<ShaderCache>| {
        console_mesh_with(&blob, None, false, 1, &dir, c, TwoPassDraw::Mesh, |code, rodata, ms, wave64| {
            compiles.fetch_add(1, Ordering::SeqCst);
            compile_console_mesh(&blob, code, rodata, ms, wave64, 1, false)
        })
    };

    let first = run(&cache).expect("first console_mesh compile");
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert_eq!(cache.lock().unwrap().entries.len(), 1);

    // Second call must hit in-memory ShaderCache without re-translating or recompiling.
    let second = run(&cache).expect("in-memory cached console_mesh");
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert_eq!(second.cs, first.cs);
    assert_eq!(second.samplers, first.samplers);

    // Cold RAM cache must hit the on-disk translated/v2 Stage::Mesh entry unless disk caching is disabled.
    if std::env::var("UCL_TRANSLATED_CACHE").ok().as_deref() != Some("0") {
        let cold_cache = Mutex::new(ShaderCache::new(64 << 20));
        let third = run(&cold_cache).expect("disk cached console_mesh");
        assert_eq!(compiles.load(Ordering::SeqCst), 1);
        assert_eq!(third.cs, first.cs);
        assert_eq!(third.samplers, first.samplers);
    }

    // Public entry point also populates the global cache so a cached_only repeat succeeds.
    let pub_first = console_mesh(&blob, None, false, TwoPassDraw::Mesh).expect("public console_mesh");
    let (pub_second, missed) = dxc::cached_only(|| console_mesh(&blob, None, false, TwoPassDraw::Mesh));
    let pub_second = pub_second.expect("cached_only console_mesh hit");
    assert!(!missed);
    assert_eq!(pub_second.cs, pub_first.cs);
    assert_eq!(pub_second.ms, pub_first.ms);

    let _ = std::fs::remove_dir_all(&dir);
}

/// A VS with its ES variant and a GS (triangles in, a strip of up to 3 vertices out), each
/// one trivial program; `hash` fills the GS's HASH part (another GS of the same shape).
fn synthetic_geometry_pair(hash: u8) -> (Vec<u8>, Vec<u8>) {
    use crate::gpu::xbox::tests::{container, dxil_part, fssm, CODE};
    let mut r = vec![0u8; 48];
    r[0..4].copy_from_slice(&3u32.to_le_bytes());
    r[4..8].copy_from_slice(&5u32.to_le_bytes());
    r[24] = 2; // GS
    r[26..28].copy_from_slice(&3u16.to_le_bytes());
    let mut psv0 = 48u32.to_le_bytes().to_vec();
    psv0.extend_from_slice(&r);
    psv0.extend_from_slice(&0u32.to_le_bytes());
    let vs = container(&[(b"SFI0", &[0; 8]), (b"HASH", &[0; 20]), (b"DXIL", &dxil_part(1, &[fssm(&CODE, &[(2, 0)]), fssm(&CODE, &[(4, 0)])]))]);
    let gs = container(&[(b"SFI0", &[0; 8]), (b"HASH", &[hash; 20]), (b"PSV0", &psv0), (b"DXIL", &dxil_part(2, &[fssm(&CODE, &[(3, 2)])]))]);
    (vs, gs)
}

#[test]
fn console_geometry_caches_its_compute_pass_in_memory_and_on_disk() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (vs, gs) = synthetic_geometry_pair(0);
    let (_, other_gs) = synthetic_geometry_pair(1);
    let dir = std::env::temp_dir().join(format!("ucl-geometry-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache = Mutex::new(ShaderCache::new(64 << 20));
    let compiles = AtomicUsize::new(0);
    let run = |c: &Mutex<ShaderCache>, gs: &[u8]| {
        console_geometry_cs_with(&vs, gs, false, 1, &dir, c, |_, _| {
            compiles.fetch_add(1, Ordering::SeqCst);
            Ok(compiled(0x5A))
        })
    };

    let (first, record) = run(&cache, &gs).expect("first geometry pass");
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert_eq!(record.max_vertices, super::super::GS_PRIMS_PER_GROUP * 3);
    // the same pair again (another PS or state): from RAM
    let (second, _) = run(&cache, &gs).expect("in-memory geometry pass");
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert_eq!((second.dxil, second.samplers), (first.dxil.clone(), first.samplers.clone()));
    // a cold RAM cache (the next run, or the run after a precompile): from translated/v2
    if std::env::var("UCL_TRANSLATED_CACHE").ok().as_deref() != Some("0") {
        let cold = Mutex::new(ShaderCache::new(64 << 20));
        let (third, _) = run(&cold, &gs).expect("disk cached geometry pass");
        assert_eq!(compiles.load(Ordering::SeqCst), 1);
        assert_eq!(third.dxil, first.dxil);
        let names: Vec<String> = std::fs::read_dir(dir.join("translated").join("v2")).unwrap().flatten()
            .flat_map(|d| std::fs::read_dir(d.path()).unwrap().flatten().map(|f| f.file_name().to_string_lossy().into_owned()))
            .collect();
        assert!(names.iter().any(|n| n.ends_with("_Geometry_0_1_0.bin")), "{names:?}");
    }
    // another GS with the same VS: its own pass
    run(&cache, &other_gs).expect("other GS");
    assert_eq!(compiles.load(Ordering::SeqCst), 2);
    // (the VS's length keeps the boundary between the two containers in the key)
    assert_ne!(geometry_key_blob(b"ab", b"c"), geometry_key_blob(b"a", b"bc"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn shader_cache_bypasses_debug_overrides() {
    for name in [
        "UCL_RECOMP_NO_STRUCTURED",
        "UCL_RECOMP_WHY",
        "UCL_X64_ALL_MASKS",
        "UCL_WAVE64_SPIN",
        "UCL_SAFE_BARRIER",
        "UCL_DXIL_NO_OPT",
        "UCL_DXIL_OPT_V2",
        "UCL_WATERFALL_COLLAPSE",
    ] {
        assert!(!cache_allowed(Stage::Compute, |v| v == name));
        assert!(!cache_allowed(Stage::Mesh, |v| v == name));
        assert!(!cache_allowed(Stage::Geometry, |v| v == name));
        assert!(!cache_allowed(Stage::Vertex, |v| v == name));
        assert!(!cache_allowed(Stage::Pixel, |v| v == name));
    }
    for name in [
        "UCL_DEBUG_MAGENTA",
        "UCL_DEBUG_LOD0",
        "UCL_DEBUG_PS_SUB",
        "UCL_DEBUG_PS_EXPR",
    ] {
        assert!(!cache_allowed(Stage::Pixel, |v| v == name));
        assert!(cache_allowed(Stage::Compute, |v| v == name));
    }
    assert!(cache_allowed(Stage::Pixel, |_| false));
}

/// `UCL_DEBUG_PS_SUB` / `UCL_DEBUG_CS_SUB`: the pairs of the shader named, none for another.
#[test]
fn a_debug_substitution_names_one_shader_by_its_dump_hash() {
    let pairs = |v: &[(&str, &str)]| v.iter().map(|(f, t)| (f.to_string(), t.to_string())).collect::<Vec<_>>();
    let v = "00000000DEADBEEF:r0.x=>0.0f||max(a, b)=>a";
    assert_eq!(debug_subs(v, 0xdead_beef), Some(pairs(&[("r0.x", "0.0f"), ("max(a, b)", "a")])));
    assert_eq!(debug_subs(" deadbeef :x=>y", 0xdead_beef), Some(pairs(&[("x", "y")])));
    assert_eq!(debug_subs(v, 0xdead_bee0), None, "another shader");
    assert_eq!(debug_subs("deadbeef", 0xdead_beef), None, "no substitutions");
    assert_eq!(debug_subs("nothex:x=>y", 0xdead_beef), None);
    // a part without `=>` is left out; `to` may hold a `:`
    assert_eq!(debug_subs("deadbeef:x||a=>b?c:d", 0xdead_beef), Some(pairs(&[("a", "b?c:d")])));
    let mut hlsl = "float r0 = a; r0 = a + a;".to_string();
    apply_debug_subs(&mut hlsl, &pairs(&[("a", "1.0f"), ("r0", "q")]), "UCL_DEBUG_CS_SUB");
    assert_eq!(hlsl, "flo1.0ft q = 1.0f; q = 1.0f + 1.0f;");
    // with the switch unset no compute shader is named
    if std::env::var_os("UCL_DEBUG_CS_SUB").is_none() {
        assert_eq!(cs_subs(b"console", Stage::Compute), None);
    }
}

#[test]
fn shader_cache_probe_does_not_wait_for_an_in_flight_compile() {
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    let dir = std::env::temp_dir().join(format!("ucl-shader-pending-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (probe_tx, probe_rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let cache = &cache;
        let worker = scope.spawn(move || {
            cached_shader(cache, key(1), b"a", || {
                started_tx.send(()).unwrap();
                release_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
                Ok(compiled(1))
            })
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        let probe = scope.spawn(move || {
            let (result, missed) = dxc::cached_only(|| {
                cached_shader(cache, key(1), b"a", || {
                    let dxil =
                        dxc::compile_cached_in(&dir, "pending probe", "main", "cs_6_6")?.0;
                    Ok(Compiled {
                        dispatch_chain: None,
                        dxil,
                        samplers: Vec::new(),
                        dispatch_remap: None,
                    })
                })
            });
            probe_tx.send(result.is_err() && missed).unwrap();
        });
        let result = probe_rx.recv_timeout(std::time::Duration::from_secs(2));
        release_tx.send(()).unwrap();
        worker.join().unwrap().unwrap();
        probe.join().unwrap();
        assert!(result.unwrap());
    });
}

#[test]
fn shader_cache_does_not_serialize_different_compiles() {
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for hash in [1, 2] {
            let cache = &cache;
            let barrier = &barrier;
            threads.push(scope.spawn(move || {
                cached_shader(cache, key(hash), b"a", || {
                    barrier.wait();
                    Ok(compiled(1))
                })
            }));
        }
        for thread in threads {
            assert_eq!(thread.join().unwrap().unwrap().dxil[67], 1);
        }
    });
}

#[test]
fn translated_cache_caches_refusals_by_capability_identity() {
    let dir = std::env::temp_dir().join(format!("ucl-translated-neg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let blob = b"console-shader-with-unsupported-op";
    let ident_v1 = translated::identity_for("src-v1", "dxc-v1");
    let ident_v2 = translated::identity_for("src-v2", "dxc-v1");

    // 1. First refusal lowers once and writes capability-scoped `.err` marker with reason text.
    let mut calls = 0usize;
    let err1 = translated::cached_in(&dir, ident_v1, blob, Stage::Compute, 0, 1, false, || {
        calls += 1;
        Err("image_atomic_add_64 is not supported".into())
    })
    .err()
    .unwrap();
    assert_eq!(err1, "image_atomic_add_64 is not supported");
    assert_eq!(calls, 1);

    // 2. Second run with unchanged capability identity returns the identical reason with 0 lowerings.
    let err2 = translated::cached_in(&dir, ident_v1, blob, Stage::Compute, 0, 1, false, || {
        panic!("cached refusal must not re-lower")
    })
    .err()
    .unwrap();
    assert_eq!(err2, err1);

    // 3. Changing wave mode (`split: true`) or translator source identity (`ident_v2`) invalidates
    //    the marker and allows the shader to succeed cleanly.
    let ok_split = translated::cached_in(&dir, ident_v1, blob, Stage::Compute, 0, 1, true, || {
        Ok(compiled(3))
    })
    .unwrap();
    assert_eq!(ok_split.dxil, compiled(3).dxil);

    let ok_v2 = translated::cached_in(&dir, ident_v2, blob, Stage::Compute, 0, 1, false, || {
        Ok(compiled(4))
    })
    .unwrap();
    assert_eq!(ok_v2.dxil, compiled(4).dxil);

    // 4. Disabled cache (`ident == 0`) bypasses negative markers completely.
    let ok_disabled = translated::cached_in(&dir, 0, blob, Stage::Compute, 0, 1, false, || {
        Ok(compiled(5))
    })
    .unwrap();
    assert_eq!(ok_disabled.dxil, compiled(5).dxil);

    // 5. A deferred `cached_only` miss is never recorded as a permanent refusal.
    let deferred_blob = b"console-shader-deferred";
    let (res, missed) = dxc::cached_only(|| {
        translated::cached_in(&dir, ident_v1, deferred_blob, Stage::Compute, 0, 1, false, || {
            let dxil = dxc::compile_cached_in(&dir, "deferred probe", "main", "cs_6_6")?.0;
            Ok(Compiled { dxil, samplers: Vec::new(), dispatch_chain: None, dispatch_remap: None })
        })
    });
    assert!(res.is_err() && missed);
    let ok_after_defer = translated::cached_in(&dir, ident_v1, deferred_blob, Stage::Compute, 0, 1, false, || {
        Ok(compiled(6))
    })
    .unwrap();
    assert_eq!(ok_after_defer.dxil, compiled(6).dxil);

    // 6. A transient DXC failure (e.g. OOM `0x8007000E`) formatted by `dxc.rs` is NOT cached
    //    in `translated`, so the next call retries and succeeds; deterministic `: dxc: `
    //    compile errors remain cached.
    let transient_blob = b"console-shader-transient-dxc-oom";
    let oom = translated::cached_in(&dir, ident_v1, transient_blob, Stage::Compute, 0, 1, false, || {
        Err("DXIL cache C:\\cache\\0001.dxil (cs_6_6, entry \"main\", 128 B HLSL): Compile: E_OUTOFMEMORY (0x8007000E)".into())
    })
    .err()
    .unwrap();
    assert!(oom.contains("0x8007000E"));
    let ok_after_oom = translated::cached_in(&dir, ident_v1, transient_blob, Stage::Compute, 0, 1, false, || {
        Ok(compiled(7))
    })
    .unwrap();
    assert_eq!(ok_after_oom.dxil, compiled(7).dxil);

    let dxc_err_blob = b"console-shader-deterministic-dxc-err";
    let dxc_err1 = translated::cached_in(&dir, ident_v1, dxc_err_blob, Stage::Compute, 0, 1, false, || {
        Err("DXIL cache C:\\cache\\0002.dxil (cs_6_6, entry \"main\", 128 B HLSL): dxc: error: invalid op".into())
    })
    .err()
    .unwrap();
    let dxc_err2 = translated::cached_in(&dir, ident_v1, dxc_err_blob, Stage::Compute, 0, 1, false, || {
        panic!("deterministic DXC rejection must stay cached in translated")
    })
    .err()
    .unwrap();
    assert_eq!(dxc_err2, dxc_err1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn translated_cache_rerouted_caches_refusals_and_skips_transient_errors() {
    let dir = std::env::temp_dir().join(format!("ucl-rerouted-refusal-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ident = 0x5555_6666_7777_8888u64;

    // 1. Deterministic refusal cached under rerouted identity; version bump invalidates it.
    let blob = b"console-rerouted-refusal";
    let err1 = translated::cached_rerouted(&dir, ident, 7, blob, Stage::Compute, 0, 1, false, || {
        Err("unsupported opcode".into())
    })
    .err()
    .unwrap();
    let err2 = translated::cached_rerouted(&dir, ident, 7, blob, Stage::Compute, 0, 1, false, || {
        panic!("cached rerouted refusal must not re-lower")
    })
    .err()
    .unwrap();
    assert_eq!(err2, err1);
    let ok_v8 = translated::cached_rerouted(&dir, ident, 8, blob, Stage::Compute, 0, 1, false, || {
        Ok((compiled(11), true))
    })
    .unwrap();
    assert_eq!(ok_v8.dxil, compiled(11).dxil);

    // 2. Cross-process lock error ("DXIL cache: ...") is NOT cached by cached_rerouted.
    let lock_blob = b"console-rerouted-lock-err";
    let lock_err = translated::cached_rerouted(&dir, ident, 7, lock_blob, Stage::Compute, 0, 1, false, || {
        Err("DXIL cache: cannot create the cross-process mutex".into())
    })
    .err()
    .unwrap();
    assert!(lock_err.contains("cross-process mutex"));
    let ok_after_lock = translated::cached_rerouted(&dir, ident, 7, lock_blob, Stage::Compute, 0, 1, false, || {
        Ok((compiled(12), false))
    })
    .unwrap();
    assert_eq!(ok_after_lock.dxil, compiled(12).dxil);

    // 3. DXC internal compiler error (which can wrap E_OUTOFMEMORY) is NOT cached.
    let ice_blob = b"console-rerouted-dxc-ice";
    let _ = translated::cached_rerouted(&dir, ident, 7, ice_blob, Stage::Compute, 0, 1, false, || {
        Err("DXIL cache C:\\cache\\0003.dxil (cs_6_6, entry \"main\", 128 B HLSL): dxc: Internal Compiler error: ".into())
    })
    .err()
    .unwrap();
    let ok_after_ice = translated::cached_rerouted(&dir, ident, 7, ice_blob, Stage::Compute, 0, 1, false, || {
        Ok((compiled(13), false))
    })
    .unwrap();
    assert_eq!(ok_after_ice.dxil, compiled(13).dxil);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn native_16bit_store_salts_only_affected_compute_shaders() {
    // Global translator identity must NOT change when UCL_NATIVE_16BIT_STORE toggles: unaffected
    // graphics and compute shaders must keep their warm translated DXIL & driver PSO caches.
    let base_id = {
        let _g = crate::gpu::recomp::emit::set_native_16bit_store_for_test(false);
        translated::identity_from_source("test-source-id")
    };
    let on_id = {
        let _g = crate::gpu::recomp::emit::set_native_16bit_store_for_test(true);
        translated::identity_from_source("test-source-id")
    };
    assert_eq!(base_id, on_id, "global translated identity must stay stable across UCL_NATIVE_16BIT_STORE");

    // Per-shader identity salts direct-DXIL compute, mesh, vertex, and pixel shaders that
    // actually contain 16-bit / formatted buffer stores (Geometry remains unsalted).
    let salted = translated::effective_identity_with(base_id, Stage::Compute, true, true, true);
    assert_ne!(salted, base_id);
    assert_eq!(translated::effective_identity_with(base_id, Stage::Compute, true, true, false), base_id);
    assert_eq!(translated::effective_identity_with(base_id, Stage::Compute, true, false, true), base_id);
    assert_eq!(translated::effective_identity_with(base_id, Stage::Compute, false, true, true), base_id);
    for stage in [Stage::Mesh, Stage::Vertex, Stage::Pixel] {
        assert_eq!(translated::effective_identity_with(base_id, stage, true, true, true), salted);
        assert_eq!(translated::effective_identity_with(base_id, stage, true, true, false), base_id);
        assert_eq!(translated::effective_identity_with(base_id, stage, false, true, true), base_id);
    }
    assert_eq!(translated::effective_identity_with(base_id, Stage::Geometry, true, true, true), base_id);
    assert_eq!(translated::effective_identity_with(0, Stage::Compute, true, true, true), 0);

    // Encoded RDNA2 microcode check: plain ALU + s_endpgm vs global_store_short + s_endpgm.
    let plain_words: [u32; 2] = [0x0600_0100, 0xBF81_0000]; // v_add_f32 + s_endpgm
    let plain_code: Vec<u8> = plain_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(!crate::gpu::dxil::code_uses_native_16bit_store(&plain_code));

    let store_short = crate::gpu::rdna2::encode(
        "GLOBAL_STORE_SHORT",
        "ENC_FLAT_GLBL",
        &[("ADDR", 1), ("DATA", 2), ("SADDR", 0x7F), ("OFFSET", 0)],
        None,
    )
    .expect("encode GLOBAL_STORE_SHORT");
    let mut with_short = store_short;
    with_short.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
    assert!(crate::gpu::dxil::code_uses_native_16bit_store(&with_short));
}

#[test]
fn uniform_mem_handles_salts_only_direct_compute_shaders() {
    let base_id = translated::identity_from_source("test-uniform-handles-id");
    let u_only = translated::effective_identity_with_flags(base_id, Stage::Compute, true, false, false, true);
    let n_only = translated::effective_identity_with_flags(base_id, Stage::Compute, true, true, true, false);
    let both = translated::effective_identity_with_flags(base_id, Stage::Compute, true, true, true, true);
    assert_ne!(u_only, base_id);
    assert_ne!(both, u_only);
    assert_ne!(both, n_only);
    assert_eq!(translated::effective_identity_with_flags(base_id, Stage::Compute, true, false, false, false), base_id);
    assert_eq!(translated::effective_identity_with_flags(base_id, Stage::Compute, false, false, false, true), base_id);
    assert_eq!(translated::effective_identity_with_flags(base_id, Stage::Mesh, true, false, false, true), u_only);
    assert_eq!(translated::effective_identity_with_flags(base_id, Stage::Mesh, false, false, false, true), base_id);
    for stage in [Stage::Vertex, Stage::Pixel, Stage::Geometry] {
        assert_eq!(translated::effective_identity_with_flags(base_id, stage, true, false, false, true), base_id);
        assert_eq!(translated::effective_identity_with_flags(base_id, stage, false, false, false, true), base_id);
    }
    assert_eq!(translated::effective_identity_with_flags(0, Stage::Compute, true, false, false, true), 0);
}

#[test]
fn x64_lds_mask_demand_salts_only_direct_compute_and_mesh_shaders() {
    let base_id = translated::identity_from_source("test-lds-mask-demand-id");
    for stage in [Stage::Compute, Stage::Mesh] {
        let m_only = translated::effective_identity_with_all_flags(base_id, stage, true, false, false, false, true);
        let both = translated::effective_identity_with_all_flags(base_id, stage, true, false, false, true, true);
        assert_ne!(m_only, base_id, "{stage:?} must salt UCL_X64_LDS_MASK_DEMAND");
        assert_ne!(both, m_only, "{stage:?} must combine UCL_UNIFORM_MEM_HANDLES + UCL_X64_LDS_MASK_DEMAND");
        assert_eq!(translated::effective_identity_with_all_flags(base_id, stage, true, false, false, false, false), base_id);
        assert_eq!(translated::effective_identity_with_all_flags(base_id, stage, false, false, false, false, true), base_id);
    }
    assert_eq!(translated::effective_identity_with_all_flags(base_id, Stage::Vertex, true, false, false, false, true), base_id);
    assert_eq!(translated::effective_identity_with_all_flags(base_id, Stage::Pixel, true, false, false, false, true), base_id);
    assert_eq!(translated::effective_identity_with_all_flags(base_id, Stage::Geometry, true, false, false, false, true), base_id);
    assert_eq!(translated::effective_identity_with_all_flags(0, Stage::Compute, true, false, false, false, true), 0);
}

#[test]
fn x64_global_waitcnt_order_salts_only_direct_compute_and_mesh_shaders() {
    let base_id = translated::identity_from_source("test-global-waitcnt-order-id");
    for stage in [Stage::Compute, Stage::Mesh] {
        let gw_only = translated::salt_x64_global_waitcnt_order(base_id, stage, true, true);
        let lds_only = translated::effective_identity_with_all_flags(base_id, stage, true, false, false, false, true);
        let both = translated::salt_x64_global_waitcnt_order(lds_only, stage, true, true);
        assert_ne!(gw_only, base_id, "{stage:?} must salt UCL_X64_GLOBAL_WAITCNT_ORDER");
        assert_ne!(gw_only, lds_only, "UCL_X64_GLOBAL_WAITCNT_ORDER must be distinct from UCL_X64_LDS_MASK_DEMAND");
        assert_ne!(both, lds_only, "{stage:?} must combine UCL_X64_LDS_MASK_DEMAND + UCL_X64_GLOBAL_WAITCNT_ORDER");
        assert_eq!(translated::salt_x64_global_waitcnt_order(base_id, stage, true, false), base_id);
        assert_eq!(translated::salt_x64_global_waitcnt_order(base_id, stage, false, true), base_id);
    }
    for stage in [Stage::Vertex, Stage::Pixel, Stage::Geometry] {
        assert_eq!(translated::salt_x64_global_waitcnt_order(base_id, stage, true, true), base_id);
        assert_eq!(translated::salt_x64_global_waitcnt_order(base_id, stage, false, true), base_id);
    }
    assert_eq!(translated::salt_x64_global_waitcnt_order(0, Stage::Compute, true, true), 0);
}

#[test]
fn x64_global_waitcnt_order_defaults_off_in_policy_and_identity() {
    use crate::gpu::recomp::emit;
    // Parser truth table: unset defaults OFF regardless of lds_mask_demand; explicit "1"/"0" overrides.
    assert!(!emit::parse_x64_global_waitcnt_order(None, false));
    assert!(!emit::parse_x64_global_waitcnt_order(None, true));
    assert!(!emit::parse_x64_global_waitcnt_order(Some("0"), true));
    assert!(emit::parse_x64_global_waitcnt_order(Some("1"), false));
    assert!(emit::parse_x64_global_waitcnt_order(Some(" 1 "), false));

    if std::env::var_os("UCL_X64_GLOBAL_WAITCNT_ORDER").is_some() {
        return;
    }
    let blob = synthetic_fspx_blob(
        &crate::gpu::rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
    );
    let base_id = translated::identity_from_source("test-waitcnt-default-off");
    let _n16 = emit::set_native_16bit_store_for_test(false);
    let _uni = emit::set_uniform_mem_handles_for_test(false);
    let _pl = emit::set_x64_pure_lane_w32_for_test(false);
    let _cl = emit::set_x64_compute_linearize_for_test(false);
    let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);
    let _coh = emit::set_coherent_images_mode_for_test(emit::CoherentImagesMode::Off);

    // LDS=false, GW=unset -> effective (false, false)
    let (pol_off, id_off) = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(false);
        assert!(!emit::x64_global_waitcnt_order_wanted());
        (
            compute_policy_key(),
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
        )
    };
    assert!(!pol_off.x64_lds_mask_demand && !pol_off.x64_global_waitcnt_order);
    assert_eq!(id_off, base_id);

    // LDS=true, GW=unset -> effective (true, false) — matches explicit (true, false)!
    let (pol_lds_default, id_lds_default) = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(true);
        assert!(!emit::x64_global_waitcnt_order_wanted());
        (
            compute_policy_key(),
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
        )
    };
    let (pol_lds_gw0, id_lds_gw0) = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(true);
        let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
        (
            compute_policy_key(),
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
        )
    };
    let (pol_opt_in, id_opt_in) = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(true);
        let _gw = emit::set_x64_global_waitcnt_order_for_test(true);
        (
            compute_policy_key(),
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
        )
    };
    assert!(pol_lds_default.x64_lds_mask_demand && !pol_lds_default.x64_global_waitcnt_order);
    assert_eq!(pol_lds_default, pol_lds_gw0);
    assert_eq!(id_lds_default, id_lds_gw0);
    assert_ne!(id_lds_default, base_id);
    assert!(pol_opt_in.x64_lds_mask_demand && pol_opt_in.x64_global_waitcnt_order);
    assert_ne!(pol_lds_default, pol_opt_in);
    assert_ne!(id_lds_default, id_opt_in);
}

#[test]
fn intel_lowering_partitions_all_shader_stages_and_rerouted_entries() {
    use crate::gpu::dxil::kernel::intel_workarounds_for;
    use translated::{intel_ident, rerouted_identity};
    assert!(intel_workarounds_for(0));
    assert!(intel_workarounds_for(0x8086));
    assert!(!intel_workarounds_for(0x1002));
    assert!(!intel_workarounds_for(0x10de));
    assert_eq!(intel_ident(0, true), 0);

    let base = 0x1234;
    let intel = intel_ident(base, true);
    assert_eq!(intel_ident(base, false), base);
    assert_ne!(intel, 0);
    assert_ne!(intel, base);
    assert_ne!(rerouted_identity(intel, 7), rerouted_identity(base, 7));
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    for stage in [Stage::Compute, Stage::Vertex, Stage::Pixel, Stage::Mesh, Stage::Geometry] {
        let plain = ShaderKey { stage, ..key(42) };
        let special = ShaderKey { intel_workarounds: true, ..plain.clone() };
        assert_ne!(plain, special);
        let a = cached_shader(&cache, plain.clone(), b"console", || Ok(compiled(1))).unwrap();
        let b = cached_shader(&cache, special, b"console", || Ok(compiled(2))).unwrap();
        assert_ne!(a.dxil, b.dxil, "{stage:?}");
        let again = cached_shader(&cache, plain, b"console", || panic!("original entry lost")).unwrap();
        assert_eq!(again.dxil, a.dxil);
    }
}

#[test]
fn nv_user_zero_partitions_only_graphics_cache_identities_and_keys() {
    let base = 0x1234_5678_9abc_def0u64;
    // Disk translated identity: partitioned for Vertex / Pixel when nv_user_zero is active,
    // unchanged for Compute / Mesh / Geometry (and when disabled or base == 0).
    for gfx in [Stage::Vertex, Stage::Pixel] {
        assert_eq!(translated::graphics_ident(base, gfx, false), base);
        let nv = translated::graphics_ident(base, gfx, true);
        assert_ne!(nv, base, "{gfx:?}: NVIDIA user-zero must partition disk cache identity");
        assert_ne!(nv, 0);
        assert_eq!(translated::graphics_ident(0, gfx, true), 0);
    }
    for non_gfx in [Stage::Compute, Stage::Mesh, Stage::Geometry] {
        assert_eq!(translated::graphics_ident(base, non_gfx, true), base, "{non_gfx:?} must stay shared");
        assert_eq!(translated::graphics_ident(base, non_gfx, false), base);
    }

    // In-memory ShaderKey distinguishes nv_user_zero and exact_rcp cleanly.
    let key_off = ShaderKey {
        hash: 7,
        stage: Stage::Pixel,
        sampler_base: 0,
        windows: 4,
        split_wave64: false,
        rt32_mask: 0,
        quad_sample_mask: false,
        ps_absent_lane_own: true,
        nv_user_zero: false,
        intel_workarounds: false,
        exact_rcp: false,
        compact_lds: false,
        execz_middle: false,
        cache_dir: PathBuf::from("cache"),
    };
    let key_on = ShaderKey { nv_user_zero: true, ..key_off.clone() };
    assert_ne!(key_off, key_on);
    let key_rcp = ShaderKey { exact_rcp: true, ..key_off.clone() };
    assert_ne!(key_off, key_rcp);

    // Disk translated identity partitions non-FP64 / disabled exact_rcp entries across all stages,
    // while preserving the default identity when exact_rcp is enabled (NVIDIA / unit tests).
    assert_eq!(translated::exact_rcp_ident(base, true), base);
    let no_rcp = translated::exact_rcp_ident(base, false);
    assert_ne!(no_rcp, base);
    assert_ne!(no_rcp, 0);
    assert_eq!(translated::exact_rcp_ident(0, false), 0);

    // Diagnostic kill switches disable disk caching so modified translations never pollute it.
    // `UCL_EXACT_RCP` is explicitly keyed in `ShaderKey`, `exact_rcp_ident`, and `warm_settings`,
    // so it stays cache-allowed.
    assert!(cache_allowed(Stage::Pixel, |_| false));
    assert!(!cache_allowed(Stage::Pixel, |name| name == "UCL_POINT_SAMPLE_BIAS"));
    assert!(cache_allowed(Stage::Compute, |name| name == "UCL_EXACT_RCP"));
    assert!(cache_allowed(Stage::Pixel, |name| name == "UCL_EXACT_RCP"));
}

fn synthetic_fspx_blob(code: &[u8]) -> Vec<u8> {
    let head_off = 0x30u32;
    let head_len = 0x1Cu32;
    let code_entry_off = head_off + head_len;
    let code_entry_len = (0x24 + code.len()) as u32;
    let part_len = code_entry_off + code_entry_len;
    let mut part = vec![0u8; part_len as usize];
    part[0..4].copy_from_slice(b"FSPX");
    part[4..8].copy_from_slice(&1u32.to_le_bytes());
    part[8..12].copy_from_slice(&2u32.to_le_bytes());
    part[12..16].copy_from_slice(&part_len.to_le_bytes());
    // Entry 0: type 0 (header)
    part[0x10..0x14].copy_from_slice(&0u32.to_le_bytes());
    part[0x14..0x18].copy_from_slice(&head_off.to_le_bytes());
    part[0x18..0x1C].copy_from_slice(&head_len.to_le_bytes());
    // Entry 1: type 6 (code)
    part[0x20..0x24].copy_from_slice(&6u32.to_le_bytes());
    part[0x24..0x28].copy_from_slice(&code_entry_off.to_le_bytes());
    part[0x28..0x2C].copy_from_slice(&code_entry_len.to_le_bytes());
    // Header: numthreads = [64, 1, 1]
    part[head_off as usize + 0x0C..head_off as usize + 0x0E].copy_from_slice(&64u16.to_le_bytes());
    part[head_off as usize + 0x0E..head_off as usize + 0x10].copy_from_slice(&1u16.to_le_bytes());
    part[head_off as usize + 0x10..head_off as usize + 0x12].copy_from_slice(&1u16.to_le_bytes());
    // Code payload after 0x24-byte prologue
    part[code_entry_off as usize + 0x24..].copy_from_slice(code);

    let total_len = 44 + part.len();
    let mut blob = vec![0u8; total_len];
    blob[..4].copy_from_slice(b"DXBC");
    blob[20..24].copy_from_slice(&1u32.to_le_bytes());
    blob[24..28].copy_from_slice(&(total_len as u32).to_le_bytes());
    blob[28..32].copy_from_slice(&1u32.to_le_bytes());
    blob[32..36].copy_from_slice(&36u32.to_le_bytes());
    blob[36..40].copy_from_slice(b"ACCC");
    blob[40..44].copy_from_slice(&(part.len() as u32).to_le_bytes());
    blob[44..].copy_from_slice(&part);
    blob
}

#[test]
fn coherent_images_sync_salts_only_selected_non_graphics_shaders() {
    use crate::gpu::rdna2;
    use crate::gpu::recomp::emit::{
        code_needs_selective_coherent_images, parse_coherent_images_mode,
        set_coherent_images_mode_for_test, CoherentImagesMode,
    };

    assert_eq!(parse_coherent_images_mode(None), CoherentImagesMode::Off);
    assert_eq!(parse_coherent_images_mode(Some("")), CoherentImagesMode::Off);
    assert_eq!(parse_coherent_images_mode(Some("0")), CoherentImagesMode::Off);
    assert_eq!(parse_coherent_images_mode(Some("sync")), CoherentImagesMode::Sync);
    assert_eq!(parse_coherent_images_mode(Some(" SYNC ")), CoherentImagesMode::Sync);
    assert_eq!(parse_coherent_images_mode(Some("1")), CoherentImagesMode::All);
    assert_eq!(parse_coherent_images_mode(Some("all")), CoherentImagesMode::All);
    assert_eq!(parse_coherent_images_mode(Some(" ALL ")), CoherentImagesMode::All);

    // Global translator identity MUST stay identical between Off and Sync (so ~90-95% of
    // translated/v2 caches stay warm), while All still partitions globally.
    let id_off = {
        let _g = set_coherent_images_mode_for_test(CoherentImagesMode::Off);
        translated::identity_from_source("test-coherent-sync-source")
    };
    let id_sync = {
        let _g = set_coherent_images_mode_for_test(CoherentImagesMode::Sync);
        translated::identity_from_source("test-coherent-sync-source")
    };
    let id_all = {
        let _g = set_coherent_images_mode_for_test(CoherentImagesMode::All);
        translated::identity_from_source("test-coherent-sync-source")
    };
    assert_eq!(id_off, id_sync, "UCL_COHERENT_IMAGES=sync must not alter global translated identity");
    assert_ne!(id_off, id_all, "UCL_COHERENT_IMAGES=1/all must still alter global identity");

    // Per-shader identity helper: salts ONLY non-graphics stages with "ucl-coherent-images-sync".
    let expected_sync_id = translated::identity_for(&id_off.to_string(), "ucl-coherent-images-sync");
    for stage in [Stage::Compute, Stage::Mesh, Stage::Geometry] {
        for direct in [false, true] {
            assert_eq!(
                translated::effective_identity_with_coherent_sync(
                    id_off, stage, direct, false, false, false, false, false, false
                ),
                id_off,
                "unselected {stage:?} (direct={direct}) must keep base identity"
            );
            assert_eq!(
                translated::effective_identity_with_coherent_sync(
                    id_off, stage, direct, false, false, false, false, false, true
                ),
                expected_sync_id,
                "selected {stage:?} (direct={direct}) must get ucl-coherent-images-sync salt"
            );
        }
    }
    for gfx_stage in [Stage::Vertex, Stage::Pixel] {
        assert_eq!(
            translated::effective_identity_with_coherent_sync(
                id_off, gfx_stage, true, false, false, false, false, false, true
            ),
            id_off,
            "graphics stage {gfx_stage:?} must never be salted by coherent-images-sync"
        );
    }
    assert_eq!(
        translated::effective_identity_with_coherent_sync(
            0, Stage::Compute, true, false, false, false, false, false, true
        ),
        0
    );

    // Encoded RDNA2 instruction predicates.
    let enc = |n: &str, e: &str, f: &[(&str, u64)]| {
        rdna2::encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"))
    };
    let endpgm = enc("S_ENDPGM", "ENC_SOPP", &[]);

    // 1. Read-only CS with GLC IMAGE_LOAD (and even BUFFER_GL0_INV, no stores/atomics): NOT selected.
    let mut ro_glc_code = Vec::new();
    ro_glc_code.extend(enc(
        "IMAGE_LOAD",
        "ENC_MIMG",
        &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)],
    ));
    ro_glc_code.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
    ro_glc_code.extend(&endpgm);
    assert!(!code_needs_selective_coherent_images(&ro_glc_code));

    // 2. Write-only IMAGE_STORE + non-GLC IMAGE_LOAD: NOT selected.
    let mut store_non_glc_code = Vec::new();
    store_non_glc_code.extend(enc(
        "IMAGE_STORE",
        "ENC_MIMG",
        &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)],
    ));
    store_non_glc_code.extend(enc(
        "IMAGE_LOAD",
        "ENC_MIMG",
        &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 12), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)],
    ));
    store_non_glc_code.extend(&endpgm);
    assert!(!code_needs_selective_coherent_images(&store_non_glc_code));

    // 3. IMAGE_STORE + GLC IMAGE_LOAD: SELECTED.
    let mut store_glc_load_code = Vec::new();
    store_glc_load_code.extend(enc(
        "IMAGE_STORE",
        "ENC_MIMG",
        &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)],
    ));
    store_glc_load_code.extend(enc(
        "IMAGE_LOAD",
        "ENC_MIMG",
        &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 12), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("GLC", 1)],
    ));
    store_glc_load_code.extend(&endpgm);
    assert!(code_needs_selective_coherent_images(&store_glc_load_code));

    // 4. IMAGE_STORE + DLC IMAGE_LOAD: SELECTED.
    let mut store_dlc_load_code = Vec::new();
    store_dlc_load_code.extend(enc(
        "IMAGE_STORE",
        "ENC_MIMG",
        &[("VDATA", 6), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1)],
    ));
    store_dlc_load_code.extend(enc(
        "IMAGE_LOAD",
        "ENC_MIMG",
        &[("VDATA", 10), ("VADDR", 2), ("SRSRC", 12), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("DLC", 1)],
    ));
    store_dlc_load_code.extend(&endpgm);
    assert!(code_needs_selective_coherent_images(&store_dlc_load_code));

    // 5. IMAGE_ATOMIC_ADD alone: SELECTED.
    let mut atomic_code = Vec::new();
    atomic_code.extend(enc(
        "IMAGE_ATOMIC_ADD",
        "ENC_MIMG",
        &[("VDATA", 7), ("VADDR", 2), ("SRSRC", 8), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1), ("GLC", 1)],
    ));
    atomic_code.extend(&endpgm);
    assert!(code_needs_selective_coherent_images(&atomic_code));

    // 6. has_global_uav_sync (GLOBAL_STORE_DWORD + BUFFER_GL0_INV): SELECTED.
    let mut uav_sync_code = Vec::new();
    uav_sync_code.extend(enc(
        "GLOBAL_STORE_DWORD",
        "ENC_FLAT_GLBL",
        &[("ADDR", 2), ("DATA", 4), ("SADDR", 0x7D), ("OFFSET", 0)],
    ));
    uav_sync_code.extend(enc("BUFFER_GL0_INV", "ENC_MUBUF", &[]));
    uav_sync_code.extend(&endpgm);
    assert!(code_needs_selective_coherent_images(&uav_sync_code));

    // End-to-end blob inspection + ComputePolicyKey + translated::effective_identity using FSPX blobs.
    let ro_blob = synthetic_fspx_blob(&ro_glc_code);
    let sync_blob = synthetic_fspx_blob(&store_glc_load_code);
    let atomic_blob = synthetic_fspx_blob(&atomic_code);
    assert!(fspx(&ro_blob).is_some() && fspx(&sync_blob).is_some() && fspx(&atomic_blob).is_some());

    {
        let _g = set_coherent_images_mode_for_test(CoherentImagesMode::Sync);
        let _n16 = crate::gpu::recomp::emit::set_native_16bit_store_for_test(false);
        let _uni = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(false);
        let _lds = crate::gpu::recomp::emit::set_x64_lds_mask_demand_for_test(false);
        let _gw = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(false);
        let _pl = crate::gpu::recomp::emit::set_x64_pure_lane_w32_for_test(false);
        let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);

        assert!(!compute_policy_key_for_shader(&ro_blob).coherent_images);
        assert!(compute_policy_key_for_shader(&sync_blob).coherent_images);
        assert!(compute_policy_key_for_shader(&atomic_blob).coherent_images);

        assert_eq!(
            translated::effective_identity(id_sync, &ro_blob, Stage::Compute),
            id_sync,
            "read-only GLC CS must keep base translated identity under sync"
        );
        assert_eq!(
            translated::effective_identity(id_sync, &sync_blob, Stage::Compute),
            expected_sync_id,
            "store+GLC-load CS must receive ucl-coherent-images-sync identity"
        );
        assert_eq!(
            translated::effective_identity(id_sync, &atomic_blob, Stage::Compute),
            expected_sync_id,
            "image_atomic CS must receive ucl-coherent-images-sync identity"
        );
        assert_eq!(
            translated::effective_identity(id_sync, &sync_blob, Stage::Pixel),
            id_sync,
            "Pixel stage must keep base identity under sync"
        );
    }
    {
        let _g = set_coherent_images_mode_for_test(CoherentImagesMode::Off);
        assert!(!compute_policy_key_for_shader(&ro_blob).coherent_images);
        assert!(!compute_policy_key_for_shader(&sync_blob).coherent_images);
    }
    {
        let _g = set_coherent_images_mode_for_test(CoherentImagesMode::All);
        assert!(compute_policy_key_for_shader(&ro_blob).coherent_images);
        assert!(compute_policy_key_for_shader(&sync_blob).coherent_images);
    }
}

#[test]
fn rerouted_compute_under_hlsl_backend_salts_direct_switches() {
    use crate::gpu::rdna2;
    let mut code = Vec::new();
    code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None).unwrap());
    code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None).unwrap());
    code.extend(rdna2::encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 129)], None).unwrap());
    code.extend(rdna2::encode("GLOBAL_STORE_SHORT", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 0x7D)], None).unwrap());
    code.extend(rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let blob = synthetic_fspx_blob(&code);
    let base_hlsl = 0x1111_2222_3333_4444u64;
    let base_direct = 0xAAAA_BBBB_CCCC_DDDDu64;

    let (hlsl_off, rerouted_off) = {
        let _n16 = crate::gpu::recomp::emit::set_native_16bit_store_for_test(false);
        let _uni = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(false);
        let _lds = crate::gpu::recomp::emit::set_x64_lds_mask_demand_for_test(false);
        let _gw = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(false);
        let _pl = crate::gpu::recomp::emit::set_x64_pure_lane_w32_for_test(false);
        let h = translated::effective_identity_for(base_hlsl, &blob, Stage::Compute, false);
        let d = translated::effective_identity_for(base_direct, &blob, Stage::Compute, true);
        (h, translated::rerouted_identity(h, d))
    };
    let (hlsl_uni, rerouted_uni) = {
        let _n16 = crate::gpu::recomp::emit::set_native_16bit_store_for_test(false);
        let _uni = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(true);
        let _lds = crate::gpu::recomp::emit::set_x64_lds_mask_demand_for_test(false);
        let _gw = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(false);
        let _pl = crate::gpu::recomp::emit::set_x64_pure_lane_w32_for_test(false);
        let h = translated::effective_identity_for(base_hlsl, &blob, Stage::Compute, false);
        let d = translated::effective_identity_for(base_direct, &blob, Stage::Compute, true);
        (h, translated::rerouted_identity(h, d))
    };
    let (hlsl_n16, rerouted_n16) = {
        let _n16 = crate::gpu::recomp::emit::set_native_16bit_store_for_test(true);
        let _uni = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(false);
        let _lds = crate::gpu::recomp::emit::set_x64_lds_mask_demand_for_test(false);
        let _gw = crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test(false);
        let _pl = crate::gpu::recomp::emit::set_x64_pure_lane_w32_for_test(false);
        let h = translated::effective_identity_for(base_hlsl, &blob, Stage::Compute, false);
        let d = translated::effective_identity_for(base_direct, &blob, Stage::Compute, true);
        (h, translated::rerouted_identity(h, d))
    };
    assert_eq!(hlsl_off, hlsl_uni, "HLSL entry must not salt UCL_UNIFORM_MEM_HANDLES");
    assert_eq!(hlsl_off, hlsl_n16, "HLSL entry must not salt UCL_NATIVE_16BIT_STORE");
    assert_ne!(rerouted_off, rerouted_uni, "rerouted direct compute must salt UCL_UNIFORM_MEM_HANDLES");
    assert_ne!(rerouted_off, rerouted_n16, "rerouted direct compute must salt UCL_NATIVE_16BIT_STORE");
    assert_ne!(rerouted_uni, rerouted_n16, "distinct direct switches must yield distinct rerouted identities");
}

#[test]
fn wave_uniform_handles_and_uniform_barrier_sync_salt_relevant_identities() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::emit;
    let base_id = translated::identity_from_source("test-wave-hoist-and-uniform-bar");
    let no_bar_blob = synthetic_fspx_blob(&encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let bar_code = [
        encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap(),
        encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
    ]
    .concat();
    let bar_blob = synthetic_fspx_blob(&bar_code);

    assert!(!compute_blob_has_s_barrier(&no_bar_blob));
    assert!(compute_blob_has_s_barrier(&bar_blob));

    let _n16 = emit::set_native_16bit_store_for_test(false);
    let _lds = emit::set_x64_lds_mask_demand_for_test(false);
    let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
    let _pl = emit::set_x64_pure_lane_w32_for_test(false);
    let _cl = emit::set_x64_compute_linearize_for_test(false);
    let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);
    let _coh = emit::set_coherent_images_mode_for_test(emit::CoherentImagesMode::Off);

    // Wave handle hoisting salts direct Compute/Mesh only when BOTH uniform_mem_handles and
    // wave_uniform_handles are active, and populates ComputePolicyKey accordingly.
    let (id_wh_on, id_wh_off, pk_wh_on, pk_wh_off) = {
        let _uni = emit::set_uniform_mem_handles_for_test(true);
        let (on, pk_on) = {
            let _wh = emit::set_wave_uniform_handles_for_test(true);
            (
                translated::effective_identity_for(base_id, &no_bar_blob, Stage::Compute, true),
                compute_policy_key_for_shader(&no_bar_blob),
            )
        };
        let (off, pk_off) = {
            let _wh = emit::set_wave_uniform_handles_for_test(false);
            (
                translated::effective_identity_for(base_id, &no_bar_blob, Stage::Compute, true),
                compute_policy_key_for_shader(&no_bar_blob),
            )
        };
        (on, off, pk_on, pk_off)
    };
    assert_ne!(id_wh_on, id_wh_off);
    assert!(pk_wh_on.wave_uniform_handles);
    assert!(!pk_wh_off.wave_uniform_handles);
    assert_ne!(pk_wh_on, pk_wh_off);
    {
        let _uni = emit::set_uniform_mem_handles_for_test(false);
        let _wh = emit::set_wave_uniform_handles_for_test(true);
        assert!(!compute_policy_key_for_shader(&no_bar_blob).wave_uniform_handles);
    }
    assert_eq!(
        translated::salt_wave_uniform_handles(base_id, Stage::Compute, true, false, true),
        base_id
    );
    assert_eq!(
        translated::salt_wave_uniform_handles(base_id, Stage::Pixel, true, true, true),
        base_id
    );
    assert_eq!(
        translated::salt_wave_uniform_handles(0, Stage::Compute, true, true, true),
        0
    );
    if std::env::var_os("UCL_WAVE_UNIFORM_HANDLES").is_none() {
        let _uni = emit::set_uniform_mem_handles_for_test(true);
        assert!(!emit::wave_uniform_handles_wanted());
        assert!(!compute_policy_key_for_shader(&no_bar_blob).wave_uniform_handles);
        assert_eq!(
            translated::effective_identity_for(base_id, &no_bar_blob, Stage::Compute, true),
            id_wh_off,
            "wave_uniform_handles must default OFF when UCL_WAVE_UNIFORM_HANDLES is unset"
        );
    }

    // Uniform barrier sync defaults OFF (opt-in) and salts direct Compute + sets ComputePolicyKey
    // only when S_BARRIER is present and enabled.
    let _uni = emit::set_uniform_mem_handles_for_test(false);
    if std::env::var_os("UCL_X64_UNIFORM_BARRIER_SYNC").is_none() {
        assert!(!emit::x64_uniform_barrier_sync_wanted());
        assert!(!compute_policy_key_for_shader(&bar_blob).x64_uniform_barrier_sync);
        assert_eq!(
            translated::effective_identity_for(base_id, &bar_blob, Stage::Compute, true),
            base_id
        );
    }
    let (id_bar_on, pk_bar_on) = {
        let _ubs = emit::set_x64_uniform_barrier_sync_for_test(true);
        (
            translated::effective_identity_for(base_id, &bar_blob, Stage::Compute, true),
            compute_policy_key_for_shader(&bar_blob),
        )
    };
    let (id_bar_off, pk_bar_off) = {
        let _ubs = emit::set_x64_uniform_barrier_sync_for_test(false);
        (
            translated::effective_identity_for(base_id, &bar_blob, Stage::Compute, true),
            compute_policy_key_for_shader(&bar_blob),
        )
    };
    let (id_nobar_on, pk_nobar_on) = {
        let _ubs = emit::set_x64_uniform_barrier_sync_for_test(true);
        (
            translated::effective_identity_for(base_id, &no_bar_blob, Stage::Compute, true),
            compute_policy_key_for_shader(&no_bar_blob),
        )
    };
    assert_ne!(id_bar_on, id_bar_off);
    assert_eq!(id_bar_off, base_id);
    assert_eq!(id_nobar_on, base_id);
    assert!(pk_bar_on.x64_uniform_barrier_sync);
    assert!(!pk_bar_off.x64_uniform_barrier_sync);
    assert!(!pk_nobar_on.x64_uniform_barrier_sync);
    assert_ne!(pk_bar_on, pk_bar_off);
    assert_eq!(
        translated::salt_x64_uniform_barrier_sync(base_id, Stage::Mesh, true, true, true),
        base_id
    );
}

#[test]
fn run47_compute_cache_key_salting_and_default_policy_flags() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::emit;

    // Direct DXIL translator version must be bumped past Run46 (v12 -> v13).
    assert!(
        crate::gpu::dxil::kernel::TRANSLATOR_VERSION >= 13,
        "expected TRANSLATOR_VERSION >= 13 for Run47 compute optimizations"
    );

    // Default flags when env vars are unset: LDS mask-demand ON, global waitcnt & wave hoist OFF.
    if std::env::var_os("UCL_X64_LDS_MASK_DEMAND").is_none() {
        assert!(emit::x64_lds_mask_demand_wanted());
    }
    if std::env::var_os("UCL_X64_GLOBAL_WAITCNT_ORDER").is_none() {
        assert!(!emit::x64_global_waitcnt_order_wanted());
    }
    if std::env::var_os("UCL_WAVE_UNIFORM_HANDLES").is_none() {
        assert!(!emit::wave_uniform_handles_wanted());
    }

    let blob = synthetic_fspx_blob(&encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let base_id = translated::identity_from_source("run47-cache-salt-check");

    let _n16 = emit::set_native_16bit_store_for_test(false);
    let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
    let _wh = emit::set_wave_uniform_handles_for_test(false);
    let _ubs = emit::set_x64_uniform_barrier_sync_for_test(false);
    let _cl = emit::set_x64_compute_linearize_for_test(false);
    let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);
    let _coh = emit::set_coherent_images_mode_for_test(emit::CoherentImagesMode::Off);

    // Verify each bumped Run47 salt produces an identity distinct from both base and Run46 tags.
    let run46_salt = |tag: &str| translated::identity_for(&base_id.to_string(), tag);

    // 1. `UCL_X64_LDS_MASK_DEMAND` salts direct Compute & Mesh and differs from Run46 `-1` tag.
    let (id_lds_on, id_lds_off, pk_lds_on, pk_lds_off) = {
        let _uni = emit::set_uniform_mem_handles_for_test(false);
        let _pl = emit::set_x64_pure_lane_w32_for_test(false);
        let on = {
            let _g = emit::set_x64_lds_mask_demand_for_test(true);
            (
                translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
                compute_policy_key_for_shader(&blob),
            )
        };
        let off = {
            let _g = emit::set_x64_lds_mask_demand_for_test(false);
            (
                translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
                compute_policy_key_for_shader(&blob),
            )
        };
        (on.0, off.0, on.1, off.1)
    };
    assert_ne!(id_lds_on, id_lds_off);
    assert_ne!(id_lds_on, run46_salt("ucl-x64-lds-mask-demand-1"));
    assert_eq!(id_lds_on, run46_salt("ucl-x64-lds-mask-demand-2"));
    assert!(pk_lds_on.x64_lds_mask_demand);
    assert!(!pk_lds_off.x64_lds_mask_demand);
    assert_ne!(pk_lds_on, pk_lds_off);

    // 2. `UCL_UNIFORM_MEM_HANDLES` differs from Run46 `-1` tag.
    let id_uni_on = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(false);
        let _pl = emit::set_x64_pure_lane_w32_for_test(false);
        let _uni = emit::set_uniform_mem_handles_for_test(true);
        translated::effective_identity_for(base_id, &blob, Stage::Compute, true)
    };
    assert_ne!(id_uni_on, base_id);
    assert_ne!(id_uni_on, run46_salt("ucl-uniform-mem-handles-1"));
    assert_eq!(id_uni_on, run46_salt("ucl-uniform-mem-handles-2"));

    // 3. `UCL_X64_PURE_LANE_W32` differs from Run46 `-2` tag (via direct pure-lane identity path).
    let id_pl_on = translated::effective_identity_with_pure_lane(
        base_id,
        Stage::Compute,
        true,
        false,
        false,
        false,
        false,
        true,
    );
    assert_ne!(id_pl_on, base_id);
    assert_ne!(id_pl_on, run46_salt("ucl-x64-pure-lane-w32-2"));
    assert_eq!(id_pl_on, run46_salt("ucl-x64-pure-lane-w32-3"));

    // 4. `UCL_X64_PARTNER_PRESENT_VERIFIED`: defaults ON (shares base identity), opt-out (`=0`)
    //    salts direct Compute/Mesh and updates ComputePolicyKey without affecting Pixel/HLSL.
    if std::env::var_os("UCL_X64_PARTNER_PRESENT_VERIFIED").is_none() {
        assert!(emit::x64_partner_present_verified_wanted());
        assert!(compute_policy_key_for_shader(&blob).x64_partner_present_verified);
    }
    let (id_pp_on, id_pp_off, id_pp_mesh_off, id_pp_ps_off, id_pp_hlsl_off, pk_pp_on, pk_pp_off) = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(false);
        let _uni = emit::set_uniform_mem_handles_for_test(false);
        let _pl = emit::set_x64_pure_lane_w32_for_test(false);
        let (on, pk_on) = {
            let _pp = emit::set_x64_partner_present_verified_for_test(true);
            (
                translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
                compute_policy_key_for_shader(&blob),
            )
        };
        let (off, mesh_off, ps_off, hlsl_off, pk_off) = {
            let _pp = emit::set_x64_partner_present_verified_for_test(false);
            (
                translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
                translated::effective_identity_for(base_id, &blob, Stage::Mesh, true),
                translated::effective_identity_for(base_id, &blob, Stage::Pixel, true),
                translated::effective_identity_for(base_id, &blob, Stage::Compute, false),
                compute_policy_key_for_shader(&blob),
            )
        };
        (on, off, mesh_off, ps_off, hlsl_off, pk_on, pk_off)
    };
    assert_eq!(id_pp_on, base_id, "default-ON Partner::Present shares base identity");
    assert_ne!(id_pp_off, base_id, "opt-out Partner::Present=0 must salt direct Compute");
    assert_eq!(id_pp_mesh_off, id_pp_off, "opt-out Partner::Present=0 must salt direct Mesh identically");
    assert_eq!(id_pp_ps_off, base_id, "Pixel stage must ignore UCL_X64_PARTNER_PRESENT_VERIFIED");
    assert_eq!(id_pp_hlsl_off, base_id, "HLSL backend must ignore UCL_X64_PARTNER_PRESENT_VERIFIED");
    assert!(pk_pp_on.x64_partner_present_verified);
    assert!(!pk_pp_off.x64_partner_present_verified);
    assert_ne!(pk_pp_on, pk_pp_off);

    // 5. `UCL_TWO_PASS_MESH_PRECLEAR_NAN`: defaults ON (shares base identity), opt-out (`=0`)
    //    salts direct Stage::Mesh and updates ComputePolicyKey without affecting Compute/Pixel/HLSL.
    if std::env::var_os("UCL_TWO_PASS_MESH_PRECLEAR_NAN").is_none() {
        assert!(emit::two_pass_mesh_preclear_nan_wanted());
        assert!(compute_policy_key_for_shader(&blob).two_pass_mesh_preclear_nan);
    }
    let (id_nan_mesh_on, id_nan_mesh_off, id_nan_cs_off, id_nan_ps_off, id_nan_hlsl_off, pk_nan_on, pk_nan_off) = {
        let _lds = emit::set_x64_lds_mask_demand_for_test(false);
        let _uni = emit::set_uniform_mem_handles_for_test(false);
        let _pl = emit::set_x64_pure_lane_w32_for_test(false);
        let _pp = emit::set_x64_partner_present_verified_for_test(true);
        let (on, pk_on) = {
            let _nan = emit::set_two_pass_mesh_preclear_nan_for_test(true);
            (
                translated::effective_identity_for(base_id, &blob, Stage::Mesh, true),
                compute_policy_key_for_shader(&blob),
            )
        };
        let (off, cs_off, ps_off, hlsl_off, pk_off) = {
            let _nan = emit::set_two_pass_mesh_preclear_nan_for_test(false);
            (
                translated::effective_identity_for(base_id, &blob, Stage::Mesh, true),
                translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
                translated::effective_identity_for(base_id, &blob, Stage::Pixel, true),
                translated::effective_identity_for(base_id, &blob, Stage::Mesh, false),
                compute_policy_key_for_shader(&blob),
            )
        };
        (on, off, cs_off, ps_off, hlsl_off, pk_on, pk_off)
    };
    assert_eq!(id_nan_mesh_on, base_id, "default-ON two-pass mesh preclear qNaN shares base identity");
    assert_ne!(id_nan_mesh_off, base_id, "opt-out UCL_TWO_PASS_MESH_PRECLEAR_NAN=0 must salt direct Mesh");
    assert_eq!(id_nan_cs_off, base_id, "Compute stage must ignore UCL_TWO_PASS_MESH_PRECLEAR_NAN");
    assert_eq!(id_nan_ps_off, base_id, "Pixel stage must ignore UCL_TWO_PASS_MESH_PRECLEAR_NAN");
    assert_eq!(id_nan_hlsl_off, base_id, "HLSL backend must ignore UCL_TWO_PASS_MESH_PRECLEAR_NAN");
    assert!(pk_nan_on.two_pass_mesh_preclear_nan);
    assert!(!pk_nan_off.two_pass_mesh_preclear_nan);
    assert_ne!(pk_nan_on, pk_nan_off);
}

#[test]
fn compute_linearize_flag_salts_only_direct_compute_and_partitions_warm_settings() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::emit;

    let blob = synthetic_fspx_blob(&encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let base_id = translated::identity_from_source("compute-linearize-cache-salt-check");

    if std::env::var_os("UCL_X64_COMPUTE_LINEARIZE").is_none() {
        assert!(!emit::x64_compute_linearize_wanted());
        assert!(!compute_policy_key_for_shader(&blob).x64_compute_linearize);
    }

    let _n16 = emit::set_native_16bit_store_for_test(false);
    let _lds = emit::set_x64_lds_mask_demand_for_test(false);
    let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
    let _uni = emit::set_uniform_mem_handles_for_test(false);
    let _wh = emit::set_wave_uniform_handles_for_test(false);
    let _pl = emit::set_x64_pure_lane_w32_for_test(false);
    let _ubs = emit::set_x64_uniform_barrier_sync_for_test(false);
    let _pp = emit::set_x64_partner_present_verified_for_test(true);
    let _nan = emit::set_two_pass_mesh_preclear_nan_for_test(true);
    let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);
    let _coh = emit::set_coherent_images_mode_for_test(emit::CoherentImagesMode::Off);

    let (id_off, pk_off) = {
        let _cl = emit::set_x64_compute_linearize_for_test(false);
        (
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
            compute_policy_key_for_shader(&blob),
        )
    };
    let (id_cs_on, id_ms_on, id_ps_on, id_vs_on, id_gs_on, id_hlsl_on, pk_on) = {
        let _cl = emit::set_x64_compute_linearize_for_test(true);
        (
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
            translated::effective_identity_for(base_id, &blob, Stage::Mesh, true),
            translated::effective_identity_for(base_id, &blob, Stage::Pixel, true),
            translated::effective_identity_for(base_id, &blob, Stage::Vertex, true),
            translated::effective_identity_for(base_id, &blob, Stage::Geometry, true),
            translated::effective_identity_for(base_id, &blob, Stage::Compute, false),
            compute_policy_key_for_shader(&blob),
        )
    };

    assert_eq!(id_off, base_id, "default-OFF UCL_X64_COMPUTE_LINEARIZE must keep base identity");
    assert_ne!(id_cs_on, base_id, "opt-in UCL_X64_COMPUTE_LINEARIZE=1 must salt direct Stage::Compute");
    assert_eq!(
        id_cs_on,
        translated::identity_for(&base_id.to_string(), "ucl-x64-compute-linearize-1")
    );
    assert_eq!(id_ms_on, base_id, "Stage::Mesh must ignore UCL_X64_COMPUTE_LINEARIZE");
    assert_eq!(id_ps_on, base_id, "Stage::Pixel must ignore UCL_X64_COMPUTE_LINEARIZE");
    assert_eq!(id_vs_on, base_id, "Stage::Vertex must ignore UCL_X64_COMPUTE_LINEARIZE");
    assert_eq!(id_gs_on, base_id, "Stage::Geometry must ignore UCL_X64_COMPUTE_LINEARIZE");
    assert_eq!(id_hlsl_on, base_id, "HLSL Compute backend must ignore UCL_X64_COMPUTE_LINEARIZE");
    assert_eq!(translated::salt_x64_compute_linearize(0, Stage::Compute, true, true), 0);
    assert!(!pk_off.x64_compute_linearize);
    assert!(pk_on.x64_compute_linearize);
    assert_ne!(pk_on, pk_off);
}

#[test]
fn compute_follow_samplers_salts_compute_and_mesh_in_direct_and_hlsl_and_defaults_off() {
    use crate::gpu::dxil::lower_direct_mesh::DirectMeshCaps;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::emit;

    let blob = synthetic_fspx_blob(&encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let base_id = translated::identity_from_source("compute-follow-samplers-cache-salt-check");

    if std::env::var_os("UCL_COMPUTE_FOLLOW_SAMPLERS").is_none() {
        assert!(!crate::gpu::recomp::compute_follow_samplers_wanted());
        assert!(!compute_policy_key_for_shader(&blob).compute_follow_samplers);
    }

    let _n16 = emit::set_native_16bit_store_for_test(false);
    let _lds = emit::set_x64_lds_mask_demand_for_test(false);
    let _gw = emit::set_x64_global_waitcnt_order_for_test(false);
    let _uni = emit::set_uniform_mem_handles_for_test(false);
    let _wh = emit::set_wave_uniform_handles_for_test(false);
    let _pl = emit::set_x64_pure_lane_w32_for_test(false);
    let _ubs = emit::set_x64_uniform_barrier_sync_for_test(false);
    let _pp = emit::set_x64_partner_present_verified_for_test(true);
    let _cl = emit::set_x64_compute_linearize_for_test(false);
    let _nan = emit::set_two_pass_mesh_preclear_nan_for_test(true);
    let _coh = emit::set_coherent_images_mode_for_test(emit::CoherentImagesMode::Off);

    let caps = DirectMeshCaps { wave32_only: false, graphics_wave32: false };
    let (id_cs_off, id_ms_off, dm_key_off, pk_off) = {
        let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);
        (
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
            translated::effective_identity_for(base_id, &blob, Stage::Mesh, true),
            direct_mesh_key_blob(&blob, None, caps, true, false),
            compute_policy_key_for_shader(&blob),
        )
    };
    let (id_cs_direct_on, id_cs_hlsl_on, id_ms_direct_on, id_ms_hlsl_on, id_ps_on, id_vs_on, id_gs_on, dm_key_on, pk_on) = {
        let _cfs = crate::gpu::recomp::set_compute_follow_samplers_for_test(true);
        (
            translated::effective_identity_for(base_id, &blob, Stage::Compute, true),
            translated::effective_identity_for(base_id, &blob, Stage::Compute, false),
            translated::effective_identity_for(base_id, &blob, Stage::Mesh, true),
            translated::effective_identity_for(base_id, &blob, Stage::Mesh, false),
            translated::effective_identity_for(base_id, &blob, Stage::Pixel, true),
            translated::effective_identity_for(base_id, &blob, Stage::Vertex, true),
            translated::effective_identity_for(base_id, &blob, Stage::Geometry, true),
            direct_mesh_key_blob(&blob, None, caps, true, false),
            compute_policy_key_for_shader(&blob),
        )
    };

    let want_salt = translated::identity_for(&base_id.to_string(), "ucl-compute-follow-samplers-1");
    assert_eq!(id_cs_off, base_id, "default-OFF UCL_COMPUTE_FOLLOW_SAMPLERS must keep base Compute identity");
    assert_eq!(id_ms_off, base_id, "default-OFF UCL_COMPUTE_FOLLOW_SAMPLERS must keep base Mesh identity");
    assert_eq!(id_cs_direct_on, want_salt, "opt-in UCL_COMPUTE_FOLLOW_SAMPLERS=1 must salt direct Compute");
    assert_eq!(id_cs_hlsl_on, want_salt, "opt-in UCL_COMPUTE_FOLLOW_SAMPLERS=1 must salt HLSL Compute");
    assert_eq!(id_ms_direct_on, want_salt, "opt-in UCL_COMPUTE_FOLLOW_SAMPLERS=1 must salt direct Mesh");
    assert_eq!(id_ms_hlsl_on, want_salt, "opt-in UCL_COMPUTE_FOLLOW_SAMPLERS=1 must salt HLSL Mesh");
    assert_ne!(id_cs_direct_on, base_id);
    assert_eq!(id_ps_on, base_id, "Pixel stage must ignore UCL_COMPUTE_FOLLOW_SAMPLERS");
    assert_eq!(id_vs_on, base_id, "Vertex stage must ignore UCL_COMPUTE_FOLLOW_SAMPLERS");
    assert_eq!(id_gs_on, base_id, "Geometry stage must ignore UCL_COMPUTE_FOLLOW_SAMPLERS");
    assert_eq!(translated::salt_compute_follow_samplers(0, Stage::Compute, true), 0);
    assert_ne!(dm_key_on, dm_key_off, "direct_mesh_key_blob must split on UCL_COMPUTE_FOLLOW_SAMPLERS");
    assert!(!pk_off.compute_follow_samplers);
    assert!(pk_on.compute_follow_samplers);
    assert_ne!(pk_on, pk_off);
}

#[test]
fn compact_lds_cache_identity_is_scoped() {
    use translated::compact_lds_identity;
    assert_eq!(compact_lds_identity(0, true), 0);
    assert_eq!(compact_lds_identity(0, false), 0);
    assert_eq!(compact_lds_identity(42, false), 42);
    assert_ne!(compact_lds_identity(42, true), 42);
    assert_ne!(compact_lds_identity(42, true), compact_lds_identity(43, true));

    let actual = env!("UCL_DIRECT_DXIL_SOURCE_ID");
    assert_eq!(actual.len(), 16);
    assert!(actual.bytes().all(|b| b.is_ascii_hexdigit()));
    for stage in [Stage::Vertex,Stage::Pixel,Stage::Mesh,Stage::Geometry] {
        assert!(!split_compute_modes(&[], stage, true).0);
    }
    assert!(!split_compute_modes(&[], Stage::Compute, false).0);
    assert!(!split_compute_modes(&[], Stage::Compute, true).0);
}

#[test]
fn x64_execz_middle_is_opt_in_and_split_compute_only() {
    assert!(!parse_x64_execz_middle(None));
    for raw in ["", "0", "true", "01", "1.0", "2"] {
        assert!(!parse_x64_execz_middle(Some(raw)));
    }
    assert!(parse_x64_execz_middle(Some(" 1 ")));
    let enabled = std::env::var("UCL_X64_EXECZ_MIDDLE").is_ok_and(|s| s.trim() == "1");
    assert_eq!(x64_execz_middle_wanted(), enabled);
    assert_eq!(compute_policy_key().x64_execz_middle, enabled);
    assert!(!compute_policy_key_for_shader(&[]).x64_execz_middle);
    for stage in [Stage::Pixel, Stage::Vertex, Stage::Geometry, Stage::Mesh, Stage::Compute] {
        assert!(!split_compute_modes(&[], stage, false).1);
        assert!(!split_compute_modes(&[], stage, true).1);
    }
    let off = ShaderKey { split_wave64: true, ..key(7) };
    let on = ShaderKey { execz_middle: true, ..off.clone() };
    let cache = Mutex::new(ShaderCache::new(1 << 20));
    for (k, marker) in [(off.clone(), 2), (on.clone(), 3)] {
        let c = cached_shader(&cache, k, b"example", || Ok(compiled(marker))).unwrap();
        assert_eq!(c.dxil, synthetic_dxil(marker));
    }
    for (k, marker) in [(on, 3), (off, 2)] {
        let c = cached_shader(&cache, k, b"example", || panic!("expected RAM hit")).unwrap();
        assert_eq!(c.dxil, synthetic_dxil(marker));
    }
}

#[test]
fn x64_execz_middle_separates_whole_and_rerouted_chain_cache() {
    use translated::{compact_lds_identity, rerouted_identity, x64_execz_middle_identity as salt};
    assert_eq!(salt(0, true), 0);
    assert_eq!(salt(42, false), 42);
    assert_ne!(salt(42, true), compact_lds_identity(42, true));
    let dir = std::env::temp_dir().join(format!("ucl-execz-middle-{}", std::process::id()));
    let blob = b"execz-middle";
    let regular = 42;
    let direct = 77;
    let path = |id| translated::file(&dir, id, blob, Stage::Compute, 0, 1, true);
    for compact in [false, true] {
        let off = compact_lds_identity(regular, compact);
        let on = salt(off, true);
        let a = rerouted_identity(off, direct);
        let b = rerouted_identity(on, salt(direct, true));
        for (base, changed) in [(off, on), (a, b)] {
            assert_ne!(base, changed);
            assert_ne!(path(base), path(changed));
            let mut item = compiled(7);
            item.dispatch_chain = Some(Arc::new(crate::gpu::dxil::kernel::DispatchChain {
                dwords_per_group: 8,
                pieces: vec![synthetic_dxil(2), synthetic_dxil(3)],
            }));
            translated::store_in(&path(base), base, blob, &item);
            assert!(translated::load_in(&path(base), changed, blob).is_none());
            let hit = translated::load_in(&path(base), base, blob).unwrap();
            assert_eq!(hit.dxil, item.dxil);
            assert_eq!(hit.dispatch_chain.unwrap().pieces, item.dispatch_chain.unwrap().pieces);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn x64_execz_middle_real_selector_rejects_opposite_chain() {
    use crate::gpu::xbox::tests::{fssm, sample, CODE};
    use translated::{compact_lds_identity, rerouted_identity, x64_execz_middle_identity as salt};
    let container = |wave64: bool, threads: [u32; 3]| {
        let mut f = fssm(&CODE, &[(6, 0)]);
        f[0x138..0x13c].copy_from_slice(&(1u32 << 15).to_le_bytes());
        for (i, n) in threads.into_iter().enumerate() {
            f[0x13c + 4*i..0x140 + 4*i].copy_from_slice(&n.to_le_bytes());
        }
        f[0xd4..0xd8].copy_from_slice(&(if wave64 { 0u32 } else { 0x20 }).to_le_bytes());
        sample(5, &[f])
    };
    let blob = container(true, [8, 8, 1]);
    let cs = Stage::Compute;
    let active = x64_execz_middle_wanted();
    let (compact, enabled) = split_compute_modes(&blob, cs, true);
    assert_eq!(enabled, active);
    assert_eq!(compute_policy_key_for_shader(&blob).x64_execz_middle, active);
    assert!(!split_compute_modes(&blob, cs, false).1);
    assert!(!split_compute_modes(&blob, Stage::Mesh, true).1);
    assert!(!split_compute_modes(&container(false, [8, 8, 1]), cs, true).1);
    assert!(!split_compute_modes(&container(true, [8, 8, 2]), cs, true).1);

    let regular = compact_lds_identity(translated::effective_identity(42, &blob, cs), compact);
    let explicit = compact_lds_identity(translated::effective_identity_for(77, &blob, cs, true), compact);
    let route = |middle, rerouted| {
        let id = salt(regular, middle);
        if rerouted { rerouted_identity(id, salt(explicit, middle)) } else { id }
    };
    for rerouted in [false, true] {
        let dir = std::env::temp_dir().join(format!("ucl-execz-selector-{}-{rerouted}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let file = |id| translated::file(&dir, id, &blob, cs, 0, 1, true);
        let chain = |marker| {
            let mut item = compiled(marker);
            item.dispatch_chain = Some(Arc::new(crate::gpu::dxil::kernel::DispatchChain {
                dwords_per_group: 8,
                pieces: vec![synthetic_dxil(marker), synthetic_dxil(3)],
            }));
            item
        };
        let other = route(!active, rerouted);
        let expected = route(active, rerouted);
        translated::store_in(&file(other), other, &blob, &chain(2));
        let built = translated::cached_rerouted(&dir, 42, 77, &blob, cs, 0, 1, true,
            || Ok((chain(8), rerouted))).unwrap();
        assert_eq!(built.dxil, synthetic_dxil(8));
        assert_eq!(translated::load_in(&file(other), other, &blob).unwrap().dxil, synthetic_dxil(2));
        assert_eq!(translated::load_in(&file(expected), expected, &blob).unwrap().dxil, synthetic_dxil(8));
        let hit = translated::cached_rerouted(&dir, 42, 77, &blob, cs, 0, 1, true,
            || panic!("expected translated cache hit")).unwrap();
        assert_eq!(hit.dispatch_chain.unwrap().pieces[0], synthetic_dxil(8));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
