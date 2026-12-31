use super::*;
use crate::moe::prefill_timing::fixture::sample;
use serde_json::json;

fn entry(id: u64, timing: PrefillTiming) -> Value {
    json!({"id": id, "conversation_id": "a", "queued_at_s": id * 100, "prefill_timing": timing})
}

fn run(filter: Value, history: &[Value]) -> Value {
    let filter = serde_json::from_value::<Filter>(filter).unwrap().validate().unwrap();
    let samples = filter.select(history);
    serde_json::to_value(report(filter, &samples)).unwrap()
}

fn one() -> Value {
    run(json!({}), &[entry(1, sample())])
}

#[test]
fn summarizes_reading_speed() {
    let summary = &one()["summary"];
    assert_eq!(summary["replies"], 1);
    assert_eq!(summary["tokens_per_second"], 1000.0);
    assert_eq!(summary["largest_group"]["id"], "gpu_math");
    assert_eq!(summary["largest_group"]["share"], 0.7);
}

#[test]
fn splits_time_by_gpu() {
    let report = one();
    assert_eq!(report["groups"].as_array().unwrap().len(), 6);
    assert_eq!(report["per_gpu"][0]["share"], 0.6);
    assert_eq!(report["per_gpu"][1]["groups"][1]["label"], "Waiting on disk");
}

#[test]
fn scales_gpu_work_over_sampled_requests_only() {
    let unsampled = PrefillTiming { sampled_layers: 0, ..sample() };
    let work = &run(json!({}), &[entry(1, sample()), entry(2, unsampled)])["gpu_work"];
    assert_eq!((&work["layers"], &work["sampled_layers"]), (&json!(192), &json!(32)));
    assert_eq!(work["sample_every"], 3);
    assert_eq!(work["ms"], 600.0);
    assert_eq!(work["ms_per_token"], 0.6);
    assert_eq!(work["parts"][0]["id"], "projections");
    assert_eq!(work["per_gpu"][1]["parts"][0]["share"], 1.0);
}

#[test]
fn omits_gpu_work_without_samples() {
    let unsampled = PrefillTiming { sampled_layers: 0, ..sample() };
    assert!(run(json!({}), &[entry(1, unsampled)])["gpu_work"].is_null());
}

#[test]
fn totals_expert_traffic() {
    let experts = &one()["experts"];
    assert_eq!(experts["disk_read_bytes"], 8000);
    assert_eq!(experts["disk_read_bytes_per_token"], 8.0);
    assert_eq!(experts["total"], json!({"picks": 1000, "cached_picks": 800, "hit_rate": 0.8, "uploaded_bytes": 4000}));
    assert_eq!(experts["per_gpu"][1]["cache"]["hit_rate"], 0.75);
}

#[test]
fn groups_requests_by_new_tokens() {
    let long = PrefillTiming { tokens: 40_000, ..sample() };
    let buckets = &run(json!({}), &[entry(1, sample()), entry(2, long)])["breakdowns"]["new_tokens"];
    assert_eq!(buckets.as_array().unwrap().len(), 2);
    assert_eq!(buckets[0]["label"], "500–1,999 tokens");
    assert_eq!(buckets[1]["min_tokens"], 32_000);
    assert!(buckets[1]["max_tokens"].is_null());
}

#[test]
fn trends_speed_over_time() {
    let slower = PrefillTiming { tokens: 500, ..sample() };
    let trend = &run(json!({}), &[entry(1, sample()), entry(2, slower)])["trend"];
    assert_eq!(trend[1]["start_s"], 200);
    assert_eq!(trend[1]["tokens_per_second"], 500.0);
}

#[test]
fn leaves_out_older_and_inconsistent_requests() {
    let broken = PrefillTiming { total_ns: 1, ..sample() };
    let report = run(json!({}), &[json!({"id": 1, "decode_timing": null}), entry(2, broken)]);
    assert_eq!(report["summary"]["replies"], 0);
    assert!(report["experts"]["total"].is_null());
    assert_eq!(report["per_gpu"], json!([]));
}
