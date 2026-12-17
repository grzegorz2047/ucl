#![cfg(feature = "t-core-host")]
use super::*;

fn record(name: &str, payload: &[u8]) -> Vec<u8> {
    let z = miniz_oxide::deflate::compress_to_vec(payload, 6);
    let mut v = vec![(name.len() + 1) as u8];
    v.extend_from_slice(name.as_bytes());
    v.push(0);
    v.push(50);
    for x in [z.len() as u32, 0xddce7, z.len() as u32, payload.len() as u32] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.extend_from_slice(&z);
    v
}

#[test]
fn finds_records_between_noise() {
    let mut pack = b"9FPR".to_vec();
    pack.resize(0x40, 0xAA);
    let a = crate::gpu::xbox::tests::sample(0, &[crate::gpu::xbox::tests::fssm(&crate::gpu::xbox::tests::CODE, &[(5, 1)])]);
    pack.extend(record("PS_Test_1234abcd_Wrapped", &a));
    pack.extend_from_slice(&[0x13, 0x37, 0, 1, 2, 3]);
    pack.extend(record("VS_Other", b"DXBC-not-really"));
    pack.extend_from_slice(&[0u8; 40]);
    let recs = scan(&pack, 0x40);
    assert_eq!(recs.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(), vec!["PS_Test_1234abcd_Wrapped", "VS_Other"]);
    assert_eq!(inflate(&pack, &recs[0]).unwrap(), a);
    assert_eq!(recs[0].flag, 50);
    assert_eq!(name_stage(&recs[0].name), Some("PS"));
    assert_eq!(name_stage("ptfx_x"), None);
}

/// An effect-qualified name is one record under its full name, also when the `:` byte
/// equals the length of the rest of the name (which makes the tail look like a record).
#[test]
fn qualified_names_are_whole_records() {
    let tail = format!("CS_Trap{}_Wrapped", "a".repeat(42));
    assert_eq!(tail.len() + 1, b':' as usize);
    let qualified = format!("Autofocus:{tail}");
    let mut pack = b"9FPR".to_vec();
    pack.resize(0x40, 0xAA);
    pack.extend(record(&qualified, b"DXBC-compute"));
    pack.extend(record("alphaResolve:CS_Denoise_2871f2e9_Wrapped", b"DXBC-other"));
    pack.extend(record("PS_Plain", b"DXBC-pixel"));
    pack.extend_from_slice(&[0u8; 40]);
    let recs = scan(&pack, 0x40);
    let names: Vec<_> = recs.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, vec![qualified.as_str(), "alphaResolve:CS_Denoise_2871f2e9_Wrapped", "PS_Plain"]);
    assert_eq!(inflate(&pack, &recs[0]).unwrap(), b"DXBC-compute");
    assert_eq!(name_stage(&recs[0].name), Some("CS"));

    // a qualifier still has to start like an identifier
    let mut bare = b"9FPR".to_vec();
    bare.resize(0x40, 0xAA);
    bare.extend(record(":CS_NoEffect", b"DXBC"));
    bare.extend_from_slice(&[0u8; 40]);
    assert!(scan(&bare, 0x40).iter().all(|r| !r.name.starts_with(':')));
}

#[test]
fn inflate_rejects_hostile_ranges_and_size_mismatches() {
    let payload = b"synthetic payload";
    let compressed = miniz_oxide::deflate::compress_to_vec(payload, 6);
    let base = Record {
        name: "PS_Synthetic".into(),
        offset: 0,
        flag: 0,
        data: 0,
        csize: compressed.len(),
        usize: payload.len(),
    };
    assert_eq!(inflate(&compressed, &base).as_deref(), Some(payload.as_slice()));

    let mut record = base.clone();
    record.data = usize::MAX;
    record.csize = 2;
    assert_eq!(inflate(&compressed, &record), None);

    record = base.clone();
    record.data = compressed.len() + 1;
    assert_eq!(inflate(&compressed, &record), None);

    record = base;
    record.usize += 1;
    assert_eq!(inflate(&compressed, &record), None);
}

#[test]
fn scan_is_bounded_for_hostile_offsets_and_arbitrary_bytes() {
    assert!(scan(&[0; 64], usize::MAX).is_empty());

    let mut state = 0x6f6c_796d_7075_7355u64;
    for len in 0..512usize {
        let mut bytes = vec![0u8; len];
        for byte in &mut bytes {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        for from in [0, len / 2, len, len.saturating_add(1), usize::MAX] {
            let records = scan(&bytes, from);
            let mut previous_end = from;
            for record in records {
                let end = record.data.checked_add(record.csize).expect("record range");
                assert!(record.offset >= previous_end);
                assert!(end <= bytes.len());
                assert!(record.csize < 16 << 20);
                assert!(record.usize < 64 << 20);
                previous_end = end;
            }
        }
    }

    let payload: Vec<u8> = (0..128).map(|value| value as u8).collect();
    let complete = record("PS_TruncationProbe", &payload);
    for end in 0..=complete.len() {
        for record in scan(&complete[..end], 0) {
            assert!(record.data.checked_add(record.csize).is_some_and(|record_end| record_end <= end));
        }
    }
    assert_eq!(scan(&complete, 0).len(), 1);
}
