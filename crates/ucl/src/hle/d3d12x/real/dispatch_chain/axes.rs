//! Cumulative axis masks from the single Load3 already consumed by the indirect slicer.
//! Mapped counters are sampled independently, without a GPU fence. Consistent totals
//! are a useful check, not proof of completion or an input to dispatch selection.
use super::INDIRECT_STATS_WORDS;

pub(super) fn format(raw: &[u32; INDIRECT_STATS_WORDS]) -> String {
    let calls = u64::from(raw[0]);
    let zero_grid = u64::from(raw[1]);
    let bins = &raw[24..32];
    let zeros: u64 = bins[1..].iter().copied().map(u64::from).sum();
    let nonzero = u64::from(bins[0]);
    let completed: u64 = raw[6..24].iter().copied().map(u64::from).sum();
    let consistent = calls == zeros + nonzero
        && zeros == zero_grid
        && zeros == u64::from(raw[5])
        && nonzero == completed + u64::from(raw[2]) + u64::from(raw[3]);
    format!(
        "compute split indirect axes: calls={calls} zero_grid={zero_grid} consistent={consistent} masks=[none={} X={} Y={} XY={} Z={} XZ={} YZ={} XYZ={}]",
        bins[0], bins[1], bins[2], bins[3], bins[4], bins[5], bins[6], bins[7]
    )
}

#[cfg(all(test, any(feature = "t-recomp", feature = "t-d3d12x-bind-pso")))]
mod tests {
    use super::super::IndirectStats;
    use super::*;

    #[test]
    fn split_axes_decode_all_bins_and_keep_existing_rounds() {
        let mut raw = [0; INDIRECT_STATS_WORDS];
        raw[0] = 45;
        raw[1] = 35;
        raw[2] = 1;
        raw[3] = 2;
        raw[4] = 37;
        raw[5] = 35;
        raw[6] = 2;
        raw[22] = 2;
        raw[23] = 3;
        let old = IndirectStats::decode(&raw);
        raw[24..].copy_from_slice(&[10, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(IndirectStats::decode(&raw), old);
        assert_eq!(format(&raw),
            "compute split indirect axes: calls=45 zero_grid=35 consistent=true masks=[none=10 X=2 Y=3 XY=4 Z=5 XZ=6 YZ=7 XYZ=8]");
        assert_eq!(old.format_line(16),
            "compute split indirect stats: calls=45 zero_grid=35 overflow_whole=1 overflow_no_whole=2 max_needed=37 (configured=16) rounds=[0=35 1=2 17..32=2 >32=3]");
        for i in [0, 1, 2, 3, 5, 6, 22, 23, 24, 25, 31] {
            let mut torn = raw;
            torn[i] = u32::MAX;
            assert!(format(&torn).contains("consistent=false"), "word {i}");
        }
    }
}
