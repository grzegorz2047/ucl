#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn graphics_pack_proof_requires_every_output_and_valid_indices() {
    let receipt = || Receipt {
        stages: BTreeMap::from([(0, vec![1, 9]), (3, vec![9])]),
        outputs: BTreeMap::from([(1, [30, 4, 5]), (9, [60, 7, 8])]),
    };
    let mut files = receipt().outputs;
    files.insert(11, [40, 2, 3]);
    assert_eq!(receipt().verified(4, &files).unwrap().stages.len(), 2);
    assert!(receipt().verified(3, &files).is_none());
    files.get_mut(&9).unwrap()[2] += 1;
    assert!(receipt().verified(4, &files).is_none());
    files.remove(&9);
    assert!(receipt().verified(4, &files).is_none());
}

#[test]
fn pack_rebuilds_only_records_depending_on_stale_outputs() {
    let mut files = BTreeMap::from([(1, [30, 4, 5]), (9, [60, 7, 8])]);
    let mut r = Receipt::default();
    r.add(0, &[(1, 30)], &files);
    r.add(1, &[(1, 30), (9, 60)], &files);
    r.add(2, &[(1, 30), (9, 61)], &files);
    r.add(3, &[], &files);
    assert_eq!(r.stages.len(), 2);
    let json = serde_json::to_vec(&r).unwrap();
    let read = || serde_json::from_slice::<Receipt>(&json).unwrap();
    files.get_mut(&9).unwrap()[2] += 1;
    let mut partial = read().verified(4, &files).unwrap();
    assert_eq!(partial.stages, BTreeMap::from([(0, vec![1])]));
    partial.add(1, &[(1, 30), (9, 60)], &files);
    assert_eq!(partial.verified(4, &files).unwrap().stages.len(), 2);
    files.remove(&9);
    assert_eq!(read().verified(4, &files).unwrap().stages.len(), 1);
    files.remove(&1);
    assert!(read().verified(4, &files).is_none());
}
