use super::super::super::{exact_graphics_records, tests::compute_sample};
use super::super::{available_records, scan_records, shaders_key};
use super::*;
use crate::gpu::pack;
use std::io::Write;
use windows::Win32::Graphics::Direct3D12::D3D12_GRAPHICS_PIPELINE_STATE_DESC;

fn fixture() -> (Vec<Input>, Vec<u64>, Vec<Vec<u8>>) {
    let cs = compute_sample();
    let mut data = vec![0x46; 32768];
    let mut records = Vec::new();
    let mut keys = Vec::new();
    for (n, item) in [
        b"unused".as_slice(),
        &cs,
        b"vertex",
        b"mesh",
        b"unused2",
        b"pixel",
        &cs,
        b"stream",
    ]
    .into_iter()
    .enumerate()
    {
        let compressed = miniz_oxide::deflate::compress_to_vec(item, 1);
        let at = data.len();
        records.push(pack::Record {
            name: format!("r{n}"),
            flag: 1,
            offset: at - 7,
            data: at,
            csize: compressed.len(),
            usize: item.len(),
        });
        data.extend_from_slice(&compressed);
        data.extend_from_slice(&[0x42; 7]);
        keys.push(shaders_key(&[item.to_vec()]));
    }
    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    let legacy = unsafe { gfx_records::encode(1, [keys[2], keys[6], 0, 0, 0], &desc) };
    let mesh = gfx_records::encode_mesh(3, [keys[3], keys[5]], &[2, 10, 24, 0, 15, 20], &desc, false).unwrap();
    let stream = gfx_records::encode_graphics_stream(5, [keys[7], 0, 0, 0, 0], &[], &[], None).unwrap();
    (vec![Input::Pack { data, records }], keys, vec![legacy, mesh, stream])
}

struct History(PathBuf);
impl History {
    fn new() -> Self {
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("ucl-pack-{}-{n}.bin", std::process::id()));
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        Self(path)
    }
    fn append(&self, payload: &[u8]) {
        gfx_records::Writer::open(&self.0, MAX_META as u64)
            .unwrap()
            .add(payload)
            .unwrap();
    }
    fn keys(&self, ids: &[u64]) -> Option<HashSet<u64>> {
        graphics_keys(std::slice::from_ref(&self.0), ids, || false)
    }
    fn late(&self, ids: &[u64]) -> Result<Vec<GraphicsHistoryRecord>, String> {
        exact_graphics_records(ids, gfx_records::read_history_payloads(&self.0)?)
    }
}
impl Drop for History {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap();
    }
}

#[test]
fn history_tail_compact_sources_and_duplicate_selection_are_byte_identical() {
    let (mut inputs, k, mut payloads) = fixture();
    payloads.reverse();
    let history = History::new();
    let ids: Vec<_> = payloads.iter().map(|p| gfx_records::payload_key(p)).collect();
    for p in &payloads {
        history.append(p);
    }
    let wanted = history.keys(&ids).unwrap();
    assert_eq!(wanted, HashSet::from([k[2], k[6], k[3], k[5], k[7]]));
    let keys = [k[1], 0, k[1]];
    let mut index = Vec::new();
    let (mut selected, missing) = scan_records(&inputs, &keys, Some(&mut index));
    assert_eq!((selected.clone(), missing.clone()), available_records(&inputs, &keys));
    assert_eq!(missing, [0]);
    assert_eq!(selected, [(k[1], 0, 1), (k[1], 0, 1)]);
    assert_eq!(index, k);
    let list = |input: &Input| (0..input.len()).map(|i| input.get(i)).collect::<Vec<_>>();
    let old = list(&inputs[0]);
    let cs = old[1].clone();
    let (size, kept, count) = compact(&mut inputs, &mut selected, &index, &wanted, MAX_COPY, || false).unwrap();
    assert!(size > 32768 && kept < 32768);
    assert_eq!(count, 6);
    assert_eq!(selected, [(k[1], 0, 0), (k[1], 0, 0)]);
    assert_eq!(cs, inputs[0].get(0));
    assert_eq!(list(&inputs[0]), [1, 2, 3, 5, 6, 7].map(|i| old[i].clone()));
    let got = history.late(&ids).unwrap();
    assert_eq!(got.iter().map(|r| r.identity().0).collect::<Vec<_>>(), [5, 3, 1]);
}

#[test]
fn history_tail_compact_no_stale_recipes_after_append_truncation_or_fallback() {
    let (mut inputs, k, payloads) = fixture();
    let ids: Vec<_> = payloads.iter().map(|p| gfx_records::payload_key(p)).collect();
    let history = History::new();
    history.append(&payloads[0]);
    // Late recipe not present yet. No early snapshot can be committed.
    assert!(history.keys(&ids).is_none());
    let keys = history.keys(&ids[..1]).unwrap();
    let mut selected = vec![(k[1], 0, 1)];
    assert!(compact(&mut inputs, &mut selected, &k, &keys, 1, || false).is_none());
    history.append(&payloads[1]);
    history.append(&payloads[2]);
    assert_eq!(history.late(&ids).unwrap().len(), 3);
    assert_eq!(history.keys(&ids).unwrap().len(), 5);
    // Appends do not change the required IDs. Even with the original ID available,
    // a half-written frame must disable compaction. Normal reads can still use it.
    assert_eq!(history.keys(&ids[..1]).unwrap(), keys);
    std::fs::OpenOptions::new()
        .append(true)
        .open(&history.0)
        .unwrap()
        .write_all(&[1, 2, 3])
        .unwrap();
    assert!(history.keys(&ids).is_none());
    assert_eq!(history.late(&ids).unwrap().len(), 3);
    assert_eq!(inputs[0].len(), 8);
    // The authoritative strict graphics path must still notice a replacement.
    std::fs::write(&history.0, []).unwrap();
    history.append(&payloads[0]);
    assert!(history.late(&ids).is_err());
    assert!(history.keys(&ids).is_none());
}

#[test]
fn history_tail_compact_keeps_normal_early_stop_and_partial_index_fallback() {
    let (mut inputs, k, _) = fixture();
    let mut index = vec![];
    let (mut selected, miss) = scan_records(&inputs, &[k[1]], Some(&mut index));
    assert_eq!(index, k[..2]);
    assert!(miss.is_empty());
    assert!(compact(
        &mut inputs,
        &mut selected,
        &index,
        &HashSet::from([k[3]]),
        MAX_COPY,
        || false
    )
    .is_none());
    assert_eq!(inputs[0].len(), 8);
    if let Input::Pack { records, .. } = &mut inputs[0] {
        records[4].data = usize::MAX;
    }
    let mut index = vec![];
    let keys = [k[1], 0];
    let (mut selected, miss) = scan_records(&inputs, &keys, Some(&mut index));
    assert_eq!((selected.clone(), miss), available_records(&inputs, &keys));
    assert_eq!(index.len(), 7);
    assert!(compact(
        &mut inputs,
        &mut selected,
        &index,
        &HashSet::from([k[3]]),
        MAX_COPY,
        || false
    )
    .is_none());
}

#[test]
fn history_tail_compact_is_atomic_on_bad_inputs_and_cancel() {
    for case in 0..8 {
        let (mut inputs, mut index, _) = fixture();
        let mut selected = vec![(index[1], 0, 1)];
        let mut wanted = HashSet::from([index[2]]);
        match case {
            0 => selected[0].1 = 1,
            1 => selected[0].2 = usize::MAX,
            2 => index[1] ^= 1,
            3 => wanted.clear(),
            4 => {
                if let Input::Pack { records, .. } = &mut inputs[0] {
                    records[1].data = usize::MAX;
                }
            }
            5 => inputs.push(Input::Files(vec![])),
            6 => selected.clear(),
            _ => {}
        }
        let copies = selected.clone();
        let Input::Pack { data, records } = &inputs[0] else {
            unreachable!()
        };
        let raw = data.clone();
        let meta = records.clone();
        let n = std::cell::Cell::new(0);
        let stop = || {
            n.set(n.get() + 1);
            case == 7 && n.get() >= 5
        };
        assert_eq!(
            compact(&mut inputs, &mut selected, &index, &wanted, MAX_COPY, stop),
            None,
            "case {case}"
        );
        let Input::Pack { data, records } = &inputs[0] else {
            unreachable!()
        };
        assert_eq!(data, &raw);
        assert_eq!(records, &meta);
        assert_eq!(selected, copies);
    }
}

#[test]
fn history_tail_compact_needs_physical_and_commit_headroom() {
    let n = 1664 * MIB as u64;
    let mut m = win32::HostMemoryStatus {
        avail_phys_bytes: Some(n),
        system_commit_limit_bytes: Some(2 * n),
        system_commit_bytes: Some(n),
        ..Default::default()
    };
    assert!(headroom(m));
    m.avail_phys_bytes = Some(n - 1);
    assert!(!headroom(m));
    m.avail_phys_bytes = Some(n);
    m.system_commit_bytes = Some(n + 1);
    assert!(!headroom(m));
    m.system_commit_bytes = None;
    assert!(!headroom(m));
}
