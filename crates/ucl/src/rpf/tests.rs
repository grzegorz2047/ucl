#![cfg(feature = "t-core-host")]
use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn record(name: &str, payload: &[u8]) -> Vec<u8> {
    let compressed = miniz_oxide::deflate::compress_to_vec(payload, 6);
    let mut bytes = vec![(name.len() + 1) as u8];
    bytes.extend_from_slice(name.as_bytes());
    bytes.push(0);
    bytes.push(50);
    for value in [
        compressed.len() as u32,
        0,
        compressed.len() as u32,
        payload.len() as u32,
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(&compressed);
    bytes
}

#[test]
fn extraction_preserves_duplicate_record_names() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("ucl-rpf-{}-{nonce}", std::process::id()));
    let archive = root.join("synthetic.rpf");
    let out = root.join("out");
    std::fs::create_dir_all(&root).unwrap();

    let mut data = b"9FPR".to_vec();
    data.resize(0x40, 0);
    data.extend(record("PS_Duplicate", b"first"));
    data.extend(record("PS_Duplicate", b"second"));
    let records = pack::scan(&data, 0x40);
    assert_eq!(records.len(), 2);
    std::fs::write(&archive, data).unwrap();

    let args = vec![
        "--extract".into(),
        "PS_Duplicate".into(),
        "--out".into(),
        out.to_string_lossy().into_owned(),
    ];
    assert_eq!(run(&archive, &args), 0);
    assert_eq!(std::fs::read(out.join("PS_Duplicate")).unwrap(), b"first");
    assert_eq!(
        std::fs::read(out.join(format!("PS_Duplicate.{:08x}", records[1].offset))).unwrap(),
        b"second"
    );

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn atomic_extraction_cleans_up_an_interrupted_write() {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("ucl-rpf-atomic-{}-{nonce}", std::process::id()));
    let output = root.join("record.bin");
    std::fs::create_dir_all(&root).unwrap();

    let error = atomic_write_with(&output, b"complete payload", |_| {
        Err(io::Error::new(io::ErrorKind::Other, "injected before commit"))
    })
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::Other);
    assert!(!output.exists());
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);

    let error = atomic_write_with(&output, b"replacement", |_| std::fs::write(&output, b"appeared concurrently")).unwrap_err();
    assert!(matches!(error.kind(), io::ErrorKind::AlreadyExists | io::ErrorKind::PermissionDenied));
    assert_eq!(std::fs::read(&output).unwrap(), b"appeared concurrently");
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn extraction_reports_an_unusable_output_directory() {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("ucl-rpf-error-{}-{nonce}", std::process::id()));
    let archive = root.join("synthetic.rpf");
    let output_file = root.join("not-a-directory");
    std::fs::create_dir_all(&root).unwrap();

    let mut data = b"9FPR".to_vec();
    data.resize(0x40, 0);
    data.extend(record("PS_OutputProbe", b"payload"));
    std::fs::write(&archive, data).unwrap();
    std::fs::write(&output_file, b"preserve me").unwrap();

    let args = vec![
        "--extract".into(),
        "PS_OutputProbe".into(),
        "--out".into(),
        output_file.to_string_lossy().into_owned(),
    ];
    assert_eq!(run(&archive, &args), 2);
    assert_eq!(std::fs::read(&output_file).unwrap(), b"preserve me");

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn extraction_reports_a_corrupt_matching_record() {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("ucl-rpf-corrupt-{}-{nonce}", std::process::id()));
    let archive = root.join("synthetic.rpf");
    let out = root.join("out");
    std::fs::create_dir_all(&root).unwrap();

    let name = "PS_CorruptProbe";
    let mut bad_record = record(name, b"payload");
    let data_offset = name.len() + 19;
    bad_record[data_offset..].fill(0xff);
    let mut data = b"9FPR".to_vec();
    data.resize(0x40, 0);
    data.extend(bad_record);
    std::fs::write(&archive, data).unwrap();

    let args = vec!["--extract".into(), name.into(), "--out".into(), out.to_string_lossy().into_owned()];
    assert_eq!(run(&archive, &args), 2);
    assert!(!out.exists());

    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn truncated_rpf_headers_are_reported_without_panicking() {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("ucl-rpf-header-{}-{nonce}", std::process::id()));
    let archive = root.join("truncated.rpf");
    std::fs::create_dir_all(&root).unwrap();

    std::fs::write(&archive, b"9FPR").unwrap();
    assert_eq!(run(&archive, &[]), 0);

    let mut nested = vec![0u8; 0x800];
    nested[..4].copy_from_slice(b"9FPR");
    nested.extend_from_slice(b"9FPR");
    std::fs::write(&archive, nested).unwrap();
    assert_eq!(run(&archive, &[]), 0);

    std::fs::remove_dir_all(root).unwrap();
}
