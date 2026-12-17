#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn the_setting_turns_it_on_for_the_ps5_alone_unless_told() {
    assert_eq!(mode_for(None, true), Mode::On);
    assert_eq!(mode_for(None, false), Mode::Off);
    assert_eq!(mode_for(Some(" "), true), Mode::On);
    for off in ["0", "off", "false"] {
        assert_eq!(mode_for(Some(off), true), Mode::Off, "{off}");
    }
    assert_eq!(mode_for(Some("log"), true), Mode::Observe);
    assert_eq!(mode_for(Some("log"), false), Mode::Observe);
    assert_eq!(mode_for(Some("1"), false), Mode::On);
}

#[test]
fn the_ballast_is_32_mb_unless_told() {
    assert_eq!(ballast_mb_from(None), 32);
    assert_eq!(ballast_mb_from(Some("0")), 0);
    assert_eq!(ballast_mb_from(Some(" 64 ")), 64);
    assert_eq!(ballast_mb_from(Some("lots")), 32);
}

#[test]
fn thresholds_are_three_falling_numbers() {
    assert_eq!(thresholds_from(None), THRESHOLDS);
    assert_eq!(thresholds_from(Some("1500, 1100,700")), [1500, 1100, 700]);
    assert_eq!(thresholds_from(Some("600,900,300")), THRESHOLDS, "not falling");
    assert_eq!(thresholds_from(Some("900,900,300")), THRESHOLDS, "not falling");
    assert_eq!(thresholds_from(Some("900,600")), THRESHOLDS);
    assert_eq!(thresholds_from(Some("a,b,c")), THRESHOLDS);
}

#[test]
fn free_memory_is_both_segments_remainders() {
    const M: u64 = 1 << 20;
    let s = |usage: u64, budget: u64| Segment { usage: usage * M, budget: budget * M };
    assert_eq!(free_mb(s(7042, 7072), s(0, 15), false), 45, "the end of a run: 30 + 15");
    assert_eq!(free_mb(s(5000, 7000), s(0, 1000), false), 3000);
    assert_eq!(free_mb(s(7100, 7072), s(0, 15), false), 15, "usage over budget is none left, not a wrap");
    assert_eq!(free_mb(s(4000, 6000), s(4000, 6000), false), 2000, "one heap shown in both: once");
    assert_eq!(free_mb(s(0, 6000), s(0, 6000), true), 6000, "the one heap before any use: once");
}

/// Samples a second apart, from `t0`: the level after each.
fn levels(t: &mut Tracker, t0: u64, frees: &[u32]) -> Vec<Level> {
    frees.iter().enumerate().map(|(i, &f)| {
        t.sample(t0 + i as u64 * 1000, f);
        t.level
    }).collect()
}

#[test]
fn a_level_begins_below_its_threshold_or_where_free_memory_is_heading() {
    use Level::*;
    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[1000, 1000, 960, 920]), [Green, Green, Green, Soft], "falling 40 MB/s: 920 heads below 900");
    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[1000, 1000, 1000, 899]), [Green, Green, Green, Soft]);
    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[1200, 1200, 250]), [Green, Green, Critical], "several levels at once on the way up");
    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[800, 800, 750, 640]), [Soft, Soft, Soft, Hard], "640 falling ~53 MB/s heads below 600");
}

/// Samples every 250 ms of a figure that, like RADV's, is refreshed once a second: free
/// memory falling `per_s` MB a second from `from`, for `secs` seconds. The slope after each.
fn stepped(t: &mut Tracker, from: f64, per_s: f64, secs: u64) -> Vec<f64> {
    (0..secs * 4).map(|i| {
        let shown = from + per_s * (i / 4) as f64;
        t.sample(i * 250, shown.max(0.0) as u32);
        t.slope
    }).collect()
}

#[test]
fn the_trend_of_a_figure_refreshed_once_a_second_is_its_real_rate() {
    for per_s in [-50.0, -100.0, -200.0] {
        let mut t = Tracker::new([100, 50, 10]);
        let slopes = stepped(&mut t, 9000.0, per_s, 20);
        for (i, s) in slopes.iter().enumerate().skip(8) {
            let k = s / per_s;
            assert!((0.6..=1.4).contains(&k), "{per_s} MB/s: at sample {i} the trend is {s:.0} ({k:.2}x)");
        }
    }
}

#[test]
fn a_single_drop_well_above_the_thresholds_is_not_a_fall_into_them() {
    use Level::*;
    for (before, after) in [(1500, 1150), (1200, 1000), (1400, 1100)] {
        let mut t = Tracker::new(THRESHOLDS);
        for i in 0..40u64 {
            t.sample(i * 250, if i < 12 { before } else { after });
            assert_eq!(t.level, Green, "{before} -> {after}, sample {i}: heading for {}", t.projected(t.recent.back().unwrap().1));
        }
    }
}

#[test]
fn a_level_is_not_left_while_free_memory_is_still_falling_towards_it() {
    use Level::*;
    // falling 200 MB/s through soft: free memory spends more than a second over 750 (600 +
    // 150) after hard has begun, but it is heading below 600
    let mut t = Tracker::new(THRESHOLDS);
    let mut seen = Vec::new();
    for i in 0..40u64 {
        let shown = (1400.0 - 200.0 * (i / 4) as f64).max(0.0) as u32;
        t.sample(i * 250, shown);
        if seen.last() != Some(&t.level) {
            seen.push(t.level);
        }
    }
    assert_eq!(seen, [Green, Soft, Hard, Critical], "only up while falling");
}

#[test]
fn a_level_ends_one_at_a_time_a_while_after_free_memory_is_well_above_it() {
    use Level::*;
    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[1000, 880]), [Green, Soft]);
    assert_eq!(levels(&mut t, 2000, &[1000, 1040, 1000, 1040]), [Soft, Soft, Soft, Soft], "not 150 MB above 900");
    assert_eq!(levels(&mut t, 6000, &[1100, 1100]), [Soft, Green], "1 s above 1050");

    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[2000, 200]), [Green, Critical]);
    assert_eq!(levels(&mut t, 2000, &[3000, 3000, 3000, 3000, 3000]), [Critical, Hard, Soft, Green, Green], "a level a second");
    let mut t = Tracker::new(THRESHOLDS);
    assert_eq!(levels(&mut t, 0, &[2000, 200, 500, 440, 500]), [Green, Critical, Critical, Critical, Critical], "440 is not 150 above 300: the wait starts again");
}
