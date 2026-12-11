use super::*;

#[test]
fn graphics_pack_proof_requires_every_output_and_valid_indices() {
    let receipt = Receipt { indices: BTreeSet::from([0, 3]), outputs: BTreeMap::from([(1, [30, 4, 5]), (9, [60, 7, 8])]) };
    let mut files = receipt.outputs.clone();
    files.insert(11, [40, 2, 3]);
    assert!(receipt.valid(4, &files));
    assert!(!receipt.valid(3, &files));
    files.get_mut(&9).unwrap()[2] += 1;
    assert!(!receipt.valid(4, &files));
    files.remove(&9);
    assert!(!receipt.valid(4, &files));
}
