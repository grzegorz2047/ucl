use super::*;

#[test]
fn recorded_writes_merge_ascending_ranges() {
    let mut writes = RecordedWrites::default();
    writes.insert(0x1000, 8);
    writes.insert(0x1008, 8);
    writes.insert(0x1010, 8);
    assert_eq!(writes.ranges, BTreeMap::from([(0x1000, 0x1018)]));
}

#[test]
fn recorded_writes_merge_descending_ranges() {
    let mut writes = RecordedWrites::default();
    writes.insert(0x1010, 8);
    writes.insert(0x1008, 8);
    writes.insert(0x1000, 8);
    assert_eq!(writes.ranges, BTreeMap::from([(0x1000, 0x1018)]));
}

#[test]
fn recorded_writes_merge_adjacent_ranges() {
    let mut writes = RecordedWrites::default();
    writes.insert(0x1000, 4);
    writes.insert(0x1008, 4);
    writes.insert(0x1004, 4);
    assert_eq!(writes.ranges, BTreeMap::from([(0x1000, 0x100c)]));
}

#[test]
fn recorded_writes_merge_overlapping_ranges() {
    let mut writes = RecordedWrites::default();
    writes.insert(0x1008, 0x10);
    writes.insert(0x1000, 0x10);
    writes.insert(0x1004, 0x20);
    assert_eq!(writes.ranges, BTreeMap::from([(0x1000, 0x1024)]));
}

#[test]
fn recorded_writes_keep_disjoint_ranges() {
    let mut writes = RecordedWrites::default();
    writes.insert(0x1000, 8);
    writes.insert(0x1020, 8);
    writes.insert(0x1040, 8);
    assert_eq!(writes.ranges, BTreeMap::from([(0x1000, 0x1008), (0x1020, 0x1028), (0x1040, 0x1048)]));
}

#[test]
fn recorded_writes_handle_thousands_in_reverse_order() {
    let mut writes = RecordedWrites::default();
    for i in (0..4096u64).rev() {
        writes.insert(0x1000 + i * 16, 8);
    }
    assert_eq!(writes.ranges.len(), 4096);
    for i in 0..4096u64 {
        let va = 0x1000 + i * 16;
        assert!(writes.overlaps(va, 8));
        assert!(!writes.overlaps(va + 8, 8));
    }
}

#[test]
fn recorded_writes_preserve_gaps_when_bridging_neighbors() {
    let mut writes = RecordedWrites::default();
    writes.insert(0x1000, 8);
    writes.insert(0x1010, 8);
    writes.insert(0x1020, 8);
    assert!(!writes.overlaps(0x1008, 8));
    assert!(!writes.overlaps(0x1018, 8));

    writes.insert(0x1008, 8);
    assert!(writes.overlaps(0x1008, 8));
    assert!(!writes.overlaps(0x1018, 8));
    assert_eq!(writes.ranges, BTreeMap::from([(0x1000, 0x1018), (0x1020, 0x1028)]));
}
