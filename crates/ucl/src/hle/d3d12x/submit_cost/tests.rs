#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// 1024 submits get a line whenever they come; fewer get one after 10 s, none gets none.
#[test]
fn a_line_is_due_by_submits_or_by_time() {
    let s = Duration::from_millis;
    assert!(due(1024, s(1)) && due(5000, s(0)) && !due(1023, s(9999)));
    assert!(due(1, s(10_000)) && due(200, s(60_000)) && !due(0, s(60_000)));
}

/// The part for what lies outside the named stages: the refresh's call less its lock wait and
/// itself, the submission less its driver, after and previous-submit parts; never below 0.
#[test]
fn the_outside_part_is_what_the_named_stages_leave() {
    let mut ms = [0.0f64; STAGES];
    ms[LOCK] = 0.5;
    ms[REFRESH] = 5.0;
    ms[CALL] = 5.75;
    ms[LISTS] = 0.1;
    ms[DRIVER] = 0.25;
    ms[AFTER] = 1.0;
    ms[PREVIOUS] = 0.5;
    ms[EXEC] = 3.0;
    ms[SPLIT_WAITS] = 0.25;
    ms[SPLIT_SPARSE] = 1.0;
    ms[SPLITS] = 0.5;
    ms[END] = 0.2;
    assert_eq!(outside_part(&ms), "outside them: entry 0.25, lists 0.10, previous submits 0.50, splits 1.25 (waits 0.25, sparse again 1.00; 0.50 a submit), end 0.20");
    ms[CALL] = 1.0;
    ms[EXEC] = 0.0;
    assert!(outside_part(&ms).starts_with("outside them: entry 0.00, lists 0.10, previous submits 0.50, splits 0.00"));
}
