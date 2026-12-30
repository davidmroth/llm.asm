use super::*;
use crate::moe::decode_timing::fixture::sample;
use serde_json::json;

fn entry(id: u64, chat: &str, timing: DecodeTiming) -> Value {
    let card = Card { stages: [1_000_000, 2_000_000, 3_000_000, 4_000_000, 9], picks: 100, cached_picks: 80, uploads: 20, bytes: 1000, faults: 1 };
    json!({"id": id, "conversation_id": chat, "queued_at_s": id * 100, "prompt": 1000,
           "decode_timing": timing, "decode_experts": [card, card]})
}

fn history() -> Vec<Value> {
    vec![
        entry(1, "a", sample()),
        entry(2, "b", sample()),
        json!({"id": 3, "conversation_id": "a", "queued_at_s": 300, "prompt": 10}),
        entry(4, "a", sample()),
    ]
}

fn run(filter: Value, history: &[Value]) -> Value {
    let filter = serde_json::from_value::<Filter>(filter).unwrap().validate().unwrap();
    let samples = filter.select(history);
    serde_json::to_value(report(filter, &samples)).unwrap()
}

fn replies(filter: Value) -> Value {
    run(filter, &history())["summary"]["replies"].clone()
}

#[test]
fn summarizes_speed_over_measured_replies() {
    let summary = &run(json!({}), &history())["summary"];
    assert_eq!(summary["replies"], 3);
    assert_eq!(summary["tokens"], 30);
    assert_eq!(summary["total_ms"], 600.0);
    assert_eq!(summary["tokens_per_second"], 50.0);
    assert_eq!(summary["ms_per_token"], 20.0);
    assert_eq!(summary["largest_group"]["id"], "gpu_wait");
}

#[test]
fn ranks_groups_and_accounts_for_all_time() {
    let report = run(json!({"request": 1}), &history());
    let groups = report["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 9);
    assert_eq!(groups[0], json!({"id": "gpu_wait", "label": "GPU doing math",
        "ms": 120.0, "share": 0.6, "ms_per_token": 12.0}));
    assert_eq!(groups[1]["id"], "experts");
    let total: f64 = groups.iter().map(|group| group["ms"].as_f64().unwrap()).sum();
    assert_eq!(total, 200.0);
}

#[test]
fn splits_groups_by_gpu() {
    let cards = &run(json!({"request": 1}), &history())["per_gpu"];
    assert_eq!(cards[0]["ms"], 120.0);
    assert_eq!(cards[1]["share"], 0.4);
    assert_eq!(cards[1]["groups"][0]["share"], 0.75);
}

#[test]
fn scales_gpu_work_by_sampled_tokens() {
    let work = &run(json!({"request": 1}), &history())["gpu_work"];
    assert_eq!(work["sampled_tokens"], 2);
    assert_eq!(work["ms_per_token"], 10.0);
    assert_eq!(work["parts"][0]["id"], "linear_attention");
    assert_eq!(work["parts"][0]["share"], 0.8);
    assert_eq!(work["per_gpu"][1]["parts"][0]["ms_per_token"], 5.0);
}

#[test]
fn omits_gpu_work_without_samples() {
    let timing = DecodeTiming { sampled_tokens: 0, ..sample() };
    assert!(run(json!({}), &[entry(1, "a", timing)])["gpu_work"].is_null());
}

#[test]
fn reports_expert_use_per_gpu() {
    let experts = &run(json!({"conversation_id": "a"}), &history())["experts"];
    assert_eq!(experts["disk_read_bytes"], 8192);
    let card = &experts["per_gpu"][1];
    assert_eq!(card["capacity"], 5000);
    assert_eq!(card["cache"]["hit_rate"], 0.8);
    assert_eq!(card["cache"]["uploads"], 40);
    assert_eq!(card["cache"]["staging_ms"], 4.0);
}

#[test]
fn missing_disk_and_cache_counters_stay_unknown() {
    let mut stored = entry(1, "a", DecodeTiming { disk_read_bytes: None, ..sample() });
    stored["decode_experts"] = Value::Null;
    let alone = &run(json!({}), std::slice::from_ref(&stored))["experts"];
    assert!(alone["disk_read_bytes"].is_null());
    assert!(alone["per_gpu"][0]["cache"].is_null());
    let mixed = &run(json!({}), &[stored, entry(2, "a", sample())])["experts"];
    assert_eq!(mixed["disk_read_bytes_per_token"], 409.6);
}

#[test]
fn filters_by_chat_request_and_time() {
    assert_eq!(replies(json!({"conversation_id": "a"})), 2);
    assert_eq!(replies(json!({"request": 2})), 1);
    assert_eq!(replies(json!({"since": 200})), 2);
    assert_eq!(replies(json!({"until": 200})), 1);
    assert_eq!(replies(json!({"conversation_id": "a", "since": 150, "until": 401})), 1);
}

#[test]
fn rejects_an_empty_time_range() {
    let filter = Filter { since: Some(5), until: Some(5), ..Default::default() };
    assert_eq!(filter.validate(), Err(FilterError::EmptyRange { since: 5, until: 5 }));
}

#[test]
fn groups_replies_by_length() {
    let long = DecodeTiming { tokens: 600, ..sample() };
    let mut second = entry(2, "a", long);
    second["prompt"] = json!(80_000);
    let breakdowns = &run(json!({}), &[entry(1, "a", sample()), second])["breakdowns"];
    let replies = &breakdowns["reply_length"];
    assert_eq!(replies.as_array().unwrap().len(), 2);
    assert_eq!(replies[1]["min_tokens"], 500);
    assert_eq!(replies[1]["max_tokens"], 2000);
    assert_eq!(replies[1]["summary"]["tokens"], 600);
    let chats = &breakdowns["chat_length"];
    assert_eq!(chats[1]["label"], "64k+ tokens");
    assert!(chats[1]["max_tokens"].is_null());
}

#[test]
fn trend_follows_the_largest_groups_over_time() {
    let slower = DecodeTiming { tokens: 5, ..sample() };
    let trend = &run(json!({}), &[entry(1, "a", sample()), entry(2, "a", slower)])["trend"];
    assert_eq!(trend[0]["tokens_per_second"], 50.0);
    assert_eq!(trend[1]["tokens_per_second"], 25.0);
    assert_eq!(trend[1]["start_s"], 200);
    assert_eq!(trend[1]["groups"].as_array().unwrap().len(), 3);
    assert_eq!(trend[1]["groups"][0]["ms_per_token"], 24.0);
}

#[test]
fn trend_caps_the_number_of_points() {
    let many: Vec<Value> = (0..100).map(|id| entry(id, "a", sample())).collect();
    let report = run(json!({}), &many);
    let trend = report["trend"].as_array().unwrap();
    assert!(trend.len() <= TREND_POINTS);
    assert_eq!(trend.iter().map(|p| p["replies"].as_u64().unwrap()).sum::<u64>(), 100);
}

#[test]
fn empty_selection_has_no_rates() {
    let report = run(json!({"request": 99}), &history());
    assert_eq!(report["summary"]["replies"], 0);
    assert!(report["summary"]["tokens_per_second"].is_null());
    assert!(report["summary"]["largest_group"].is_null());
    assert_eq!(report["groups"], json!([]));
    assert_eq!(report["trend"], json!([]));
}

#[test]
fn ignores_corrupt_stored_timing() {
    let mut stored = entry(1, "a", sample());
    stored["decode_timing"]["total_ns"] = json!(1);
    assert_eq!(run(json!({}), &[stored])["summary"]["replies"], 0);
}
