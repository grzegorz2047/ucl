#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn reports_without_dxil_cache_statistics_still_deserialize() {
    let mut old = serde_json::to_value(D3d12Stats::default()).unwrap();
    old.as_object_mut().unwrap().remove("dxil_cache");
    let decoded: D3d12Stats = serde_json::from_value(old).unwrap();
    assert_eq!(
        decoded.dxil_cache,
        crate::gpu::recomp::dxc::CacheStats::default()
    );
}

#[test]
fn pipeline_pressure_statistics_have_a_backward_compatible_shape() {
    let mut stats = D3d12Stats::default();
    stats.pipeline_pressure = super::super::pso_async::PipelinePressureStats {
        publications_detached: 1,
        policy_owner_retirements: 2,
        generation_owners_released: 3,
        restoration_attempts: 4,
        restoration_succeeded: 5,
        restoration_failed: 6,
    };
    let mut json = serde_json::to_value(stats).unwrap();
    assert_eq!(json["pipeline_pressure"]["publications_detached"], 1);
    assert_eq!(json["pipeline_pressure"]["policy_owner_retirements"], 2);
    assert_eq!(json["pipeline_pressure"]["generation_owners_released"], 3);
    assert_eq!(json["pipeline_pressure"]["restoration_attempts"], 4);
    assert_eq!(json["pipeline_pressure"]["restoration_succeeded"], 5);
    assert_eq!(json["pipeline_pressure"]["restoration_failed"], 6);

    json.as_object_mut().unwrap().remove("pipeline_pressure");
    let decoded: D3d12Stats = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.pipeline_pressure, Default::default());
}

#[test]
fn reports_without_submission_distribution_still_deserialize() {
    let mut old = serde_json::to_value(D3d12Stats::default()).unwrap();
    let old = old.as_object_mut().unwrap();
    for field in [
        "submission_total_ns", "submission_mean_ms", "submission_p95_upper_ms",
        "submission_p99_upper_ms", "submission_histogram_log2_ns",
    ] {
        old.remove(field);
    }
    let decoded: D3d12Stats = serde_json::from_value(serde_json::Value::Object(old.clone())).unwrap();
    assert_eq!(decoded.submission_total_ns, 0);
    assert!(decoded.submission_histogram_log2_ns.is_empty());
}
