#![cfg(feature = "t-core-host")]
use super::{build_with_blob, BlobBuild};

/// A driver for `build_with_blob`: each create is recorded with the blob it was handed, and
/// answers `answer(blob)`; a made pipeline is the blob the driver returns for it.
struct Driver {
    creates: Vec<Option<Vec<u8>>>,
}

impl Driver {
    fn build(&mut self, cached: Option<&[u8]>, over_cap: bool, answer: impl Fn(Option<&[u8]>) -> Result<Vec<u8>, &'static str>) -> BlobBuild<Vec<u8>, Vec<u8>, &'static str> {
        self.build_keeping(cached, true, over_cap, answer).0
    }

    /// `build`, with `keep`; also the number of blobs asked of made pipelines
    fn build_keeping(&mut self, cached: Option<&[u8]>, keep: bool, over_cap: bool, answer: impl Fn(Option<&[u8]>) -> Result<Vec<u8>, &'static str>) -> (BlobBuild<Vec<u8>, Vec<u8>, &'static str>, usize) {
        let exports = std::cell::Cell::new(0);
        let built = build_with_blob(
            cached,
            keep,
            over_cap,
            |blob| {
                self.creates.push(blob.map(<[u8]>::to_vec));
                answer(blob)
            },
            |pso| {
                exports.set(exports.get() + 1);
                Some(pso.clone()).filter(|b| !b.is_empty())
            },
        );
        (built, exports.get())
    }
}

#[test]
fn without_a_path_a_pipeline_made_without_a_blob_is_not_asked_for_its_blob() {
    // UCL_PSO_DISK_CACHE=0: nothing to write the blob to, so it is not exported (akimfomin)
    let mut d = Driver { creates: vec![] };
    let (built, exports) = d.build_keeping(None, false, false, |_| Ok(good()));
    let BlobBuild::Made { reused, replacement, .. } = built else { panic!("not made") };
    assert_eq!(d.creates, vec![None]);
    assert_eq!(exports, 0);
    assert!(!reused);
    assert_eq!(replacement, None);
}

#[test]
fn with_a_path_a_pipeline_made_without_a_blob_is_asked_for_its_blob_once() {
    let mut d = Driver { creates: vec![] };
    let (_, exports) = d.build_keeping(None, true, false, |_| Ok(good()));
    assert_eq!(exports, 1);
}

/// the driver's blob of the stock pipeline; a stale one is longer (ettehn's 1,418 → 1,402 bytes)
fn good() -> Vec<u8> {
    (0..1402u32).map(|i| (i * 7) as u8).collect()
}

#[test]
fn a_stale_blob_the_driver_takes_is_one_create_and_replaced() {
    let mut stale = good();
    stale.extend([0; 16]);
    let mut d = Driver { creates: vec![] };
    let BlobBuild::Made { pso, reused, replacement } = d.build(Some(&stale), false, |_| Ok(good())) else { panic!("not made") };
    assert_eq!(d.creates, vec![Some(stale)], "one native create, with the blob");
    assert_eq!(pso, good());
    assert!(!reused);
    assert_eq!(replacement, Some(good()));
}

#[test]
fn a_stale_blob_over_the_cap_the_driver_takes_is_capped_after_one_create() {
    let mut stale = good();
    stale.extend([0; 16]);
    let mut d = Driver { creates: vec![] };
    assert!(matches!(d.build(Some(&stale), true, |_| Ok(good())), BlobBuild::Capped));
    assert_eq!(d.creates.len(), 1);
}

#[test]
fn a_blob_the_driver_hands_back_over_the_cap_is_a_hit() {
    let mut d = Driver { creates: vec![] };
    let BlobBuild::Made { reused, .. } = d.build(Some(&good()), true, |b| Ok(b.unwrap().to_vec())) else { panic!("not made") };
    assert_eq!(d.creates.len(), 1);
    assert!(reused);
}

#[test]
fn a_returned_blob_of_the_same_size_but_other_bytes_is_one_create() {
    // akimfomin's control: a size comparison cannot tell these apart, but the one-create rule
    // holds whatever the hit rule makes of them
    let mut d = Driver { creates: vec![] };
    let other: Vec<u8> = good().iter().map(|b| !b).collect();
    let BlobBuild::Made { pso, .. } = d.build(Some(&good()), false, |_| Ok(other.clone())) else { panic!("not made") };
    assert_eq!(d.creates.len(), 1);
    assert_eq!(pso, other);
}

#[test]
fn the_blob_the_driver_hands_back_is_a_hit_and_not_written_again() {
    let mut d = Driver { creates: vec![] };
    let BlobBuild::Made { reused, replacement, .. } = d.build(Some(&good()), false, |b| Ok(b.unwrap().to_vec())) else { panic!("not made") };
    assert_eq!(d.creates.len(), 1);
    assert!(reused);
    assert_eq!(replacement, None);
}

#[test]
fn a_made_pipeline_without_a_blob_is_no_hit() {
    let mut d = Driver { creates: vec![] };
    let BlobBuild::Made { reused, replacement, .. } = d.build(Some(&good()), false, |_| Ok(vec![])) else { panic!("not made") };
    assert_eq!(d.creates.len(), 1);
    assert!(!reused);
    assert_eq!(replacement, None);
}

#[test]
fn a_refused_blob_is_compiled_again_without_it() {
    let mut d = Driver { creates: vec![] };
    let answer = |b: Option<&[u8]>| if b.is_some() { Err("E_INVALIDARG") } else { Ok(good()) };
    let BlobBuild::Made { reused, replacement, .. } = d.build(Some(b"garbage"), false, answer) else { panic!("not made") };
    assert_eq!(d.creates, vec![Some(b"garbage".to_vec()), None]);
    assert!(!reused);
    assert_eq!(replacement, Some(good()));
}

#[test]
fn a_refused_blob_over_the_cap_is_capped_after_one_create() {
    let mut d = Driver { creates: vec![] };
    let built = d.build(Some(b"garbage"), true, |b| if b.is_some() { Err("E_INVALIDARG") } else { Ok(good()) });
    assert!(matches!(built, BlobBuild::Capped));
    assert_eq!(d.creates.len(), 1);
}

#[test]
fn without_a_blob_one_create_and_its_blob_is_kept() {
    let mut d = Driver { creates: vec![] };
    let BlobBuild::Made { reused, replacement, .. } = d.build(None, false, |_| Ok(good())) else { panic!("not made") };
    assert_eq!(d.creates, vec![None]);
    assert!(!reused);
    assert_eq!(replacement, Some(good()));
    assert!(matches!(d.build(None, false, |_| Err("refused")), BlobBuild::Refused("refused")));
}
