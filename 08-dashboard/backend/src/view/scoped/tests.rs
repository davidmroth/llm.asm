use super::*;
use serde_json::json;

fn record(id: u64, conversation: Option<&str>, cached: u64) -> Value {
    json!({
        "id": id,
        "conversation_id": conversation,
        "status": "ok",
        "queued_at_s": 1_700_000_000 + id,
        "queue_ms": 0,
        "worker_ms": 2000,
        "first_ms": 1000,
        "prompt": 1000,
        "cached": cached,
        "generated": 100,
        "calls": 0,
        "prefill_us": 1_000_000,
        "decode_us": 1_000_000,
        "decode_tokens": 50,
        "reasoning": {"exhausted": false}
    })
}

fn telemetry(history: Vec<Value>) -> Telemetry {
    serde_json::from_value(json!({
        "model": "mock",
        "ready": true,
        "context_limit": 10_000,
        "engine": null,
        "stats": {"busy": false},
        "queue": {"active": null, "pending": 0},
        "history": history,
        "anchors": null
    }))
    .unwrap()
}

fn conversation(count: u64) -> Telemetry {
    telemetry((1..=count).map(|id| record(id, Some("alpha"), 0)).collect())
}

fn expansion(pairs: &[(&str, &str)]) -> Expansion {
    Expansion::from_pairs(
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
    )
    .unwrap()
}

fn render(telemetry: &Telemetry, query: Value, expansion: &Expansion) -> Value {
    let query: PageQuery = serde_json::from_value(query).unwrap();
    serde_json::to_value(build(telemetry, &[], &query, expansion)).unwrap()
}

fn requests(telemetry: &Telemetry, expansion: &Expansion) -> Value {
    render(telemetry, json!({"scope": "requests"}), expansion)["view"].clone()
}

#[test]
fn it_sends_only_header_fields_for_the_chrome_scope() {
    let snapshot = render(&conversation(2), json!({"scope": "chrome"}), &expansion(&[]));
    let view = snapshot["view"].as_object().unwrap();
    assert_eq!(view.len(), 3);
    assert_eq!(view["filter_counts"]["all"], 2);
    assert!(snapshot.get("anchors").is_none());
}

#[test]
fn it_limits_health_trends_to_the_newest_visible_points() {
    let snapshot = render(&conversation(100), json!({"scope": "health"}), &expansion(&[]));
    let points = snapshot["view"]["trends"][0]["points"].as_array().unwrap();
    assert_eq!(points.len(), VISIBLE_TREND_POINTS);
    assert_eq!(points.last().unwrap()["id"], 100);
    assert!(snapshot["view"].get("groups").is_none());
    assert!(snapshot.get("anchors").is_some());
}

#[test]
fn it_withholds_members_of_a_collapsed_group() {
    let view = requests(&conversation(3), &expansion(&[]));
    let group = &view["groups"][0];
    assert_eq!(group["kind"], "group");
    assert_eq!(group["count"], 3);
    assert_eq!(group["latest_id"], 3);
    assert_eq!(group["members"], json!([]));
    assert!(view.get("trends").is_none());
}

#[test]
fn it_sends_newest_members_first_for_an_expanded_group() {
    let view = requests(&conversation(3), &expansion(&[("expand", "alpha"), ("members", "2")]));
    let members = view["groups"][0]["members"].as_array().unwrap();
    let ids: Vec<_> = members.iter().map(|m| m["id"].as_u64().unwrap()).collect();
    assert_eq!(ids, [3, 2]);
}

#[test]
fn it_averages_every_member_of_a_group() {
    let mut failed = record(2, Some("alpha"), 1000);
    failed["status"] = json!("error");
    let view = requests(&telemetry(vec![record(1, Some("alpha"), 0), failed]), &expansion(&[]));
    let group = &view["groups"][0];
    assert_eq!(group["issues"], 1);
    assert_eq!(group["summary"]["reuse_pct"], 50.0);
    assert_eq!(group["summary"]["context_pct"], 11.0);
    assert_eq!(group["summary"]["generated"], 200);
    assert_eq!(group["summary"]["decode_tps"], 50.0);
}

#[test]
fn it_attaches_details_to_a_single_request() {
    let view = requests(&telemetry(vec![record(7, None, 0)]), &expansion(&[]));
    let group = &view["groups"][0];
    assert_eq!(group["kind"], "single");
    assert_eq!(group["request"]["queued_at_s"], 1_700_000_007);
    assert_eq!(group["request"]["reasoning"]["exhausted"], false);
}

#[test]
fn it_reports_the_active_request_as_pending() {
    let mut facts = conversation(2);
    facts.queue["active"] = json!(9);
    assert_eq!(requests(&facts, &expansion(&[]))["pending_id"], 9);
}

#[test]
fn it_hides_the_pending_row_once_that_request_finished() {
    let mut facts = conversation(2);
    facts.queue["active"] = json!(1);
    assert!(requests(&facts, &expansion(&[]))["pending_id"].is_null());
}

#[test]
fn it_hides_the_pending_row_under_a_filter() {
    let mut facts = conversation(2);
    facts.queue["active"] = json!(9);
    let snapshot = render(&facts, json!({"scope": "requests", "filter": "cold"}), &expansion(&[]));
    assert!(snapshot["view"]["pending_id"].is_null());
}

#[test]
fn it_rejects_a_member_limit_out_of_range() {
    for bad in ["0", "1001", "many"] {
        let parsed = Expansion::from_pairs(vec![("members".into(), bad.into())]);
        assert_eq!(parsed, Err(InvalidMemberLimit(bad.into())));
    }
}

#[test]
fn it_skips_gpu_sampling_for_pages_without_gpu_cards() {
    assert!(!Scope::Requests.needs_gpu());
    assert!(!Scope::Chrome.needs_gpu());
    assert!(Scope::Health.needs_gpu());
}
