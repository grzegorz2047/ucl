#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn values_stay_with_their_keys() {
    static M: Sharded<u64> = Sharded::new();
    // addresses as objects have them: 16 bytes to 64 KiB apart
    let keys: Vec<usize> = (0..4000).map(|k| 0x7FF6_1234_0000 + k * [16, 0x330, 0x1_0000][k % 3] + k).collect();
    for (n, &k) in keys.iter().enumerate() {
        assert_eq!(M.insert(k, n as u64), None);
    }
    for (n, &k) in keys.iter().enumerate() {
        assert!(M.contains(k) && M.get(k) == Some(n as u64));
        assert_eq!(M.with(k, |v| std::mem::replace(v, *v + 1)), n as u64);
    }
    let mut seen = 0;
    M.for_each(|_, _| seen += 1);
    assert_eq!(seen, keys.len());
    // (no part has much more than its share)
    let most = M.0.iter().map(|s| s.0.lock().unwrap().as_ref().map_or(0, |m| m.len())).max().unwrap();
    assert!(most < keys.len() / SHARDS * 3, "{most} of {} in one part", keys.len());
    for (n, &k) in keys.iter().enumerate() {
        assert_eq!(M.remove(k), Some(n as u64 + 1));
        assert!(!M.contains(k) && M.remove(k).is_none());
    }
    assert_eq!(M.with(5, |v| *v), 0, "made when there is none");
}
