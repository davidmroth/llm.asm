use super::*;
use axum::{Json, Router, routing::get};
use serde_json::{Value, json};
use std::collections::VecDeque;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn sample_history() -> VecDeque<Value> {
    VecDeque::from([
        json!({
            "id": 1,
            "status": "ok",
            "queue_ms": 0,
            "worker_ms": 9010,
            "first_ms": 8900,
            "prompt": 40884,
            "cached": 0,
            "generated": 110,
            "calls": 0,
            "prefill_us": 8_900_000,
            "decode_us": 0,
            "decode_tokens": 0,
            "reasoning": {"exhausted": false}
        }),
        json!({
            "id": 2,
            "status": "ok",
            "queue_ms": 0,
            "worker_ms": 294,
            "first_ms": 120,
            "prompt": 41399,
            "cached": 41216,
            "generated": 20,
            "calls": 0,
            "prefill_us": 120_000,
            "decode_us": 174_000,
            "decode_tokens": 20,
            "conversation_id": "alpha",
            "reasoning": {"exhausted": false}
        }),
        json!({
            "id": 3,
            "status": "ok",
            "queue_ms": 0,
            "worker_ms": 294,
            "first_ms": 120,
            "prompt": 41399,
            "cached": 41216,
            "generated": 20,
            "calls": 1,
            "prefill_us": 120_000,
            "decode_us": 174_000,
            "decode_tokens": 20,
            "conversation_id": "alpha",
            "reasoning": {"exhausted": true}
        }),
    ])
}

fn sample_telemetry() -> Value {
    json!({
        "model": "mock",
        "ready": true,
        "context_limit": 524288,
        "engine": {"sha256": "abc123", "release": null},
        "stats": {"busy": false, "finished": 3},
        "queue": {"active": null, "pending": 0},
        "history": sample_history(),
        "anchors": null,
        "moe": {"request": 3, "largest": 2}
    })
}

#[test]
fn telemetry_payload_deserializes_the_api_contract() {
    let telemetry: Telemetry = serde_json::from_value(sample_telemetry()).unwrap();
    assert_eq!(telemetry.model, "mock");
    assert!(telemetry.ready);
    assert_eq!(telemetry.context_limit, Some(524288));
    assert_eq!(telemetry.history.len(), 3);
    assert_eq!(telemetry.moe.unwrap()["request"], 3);
}

#[test]
fn view_marks_exhausted_thinking_as_cap_hit() {
    let history = sample_history();
    let (view, _) = view::build(
        true,
        Some(524288),
        &json!({"busy": false}),
        &json!({"pending": 0}),
        &history,
        &[],
        PageQuery::default(),
    );
    let latest = view
        .requests
        .iter()
        .find(|row| row.id == 3)
        .expect("latest request");
    assert_eq!(latest.outcome.code, view::OutcomeCode::CapHit);
}

#[test]
fn view_collapses_requests_that_share_a_conversation_id() {
    let history = sample_history();
    let (view, page) = view::build(
        true,
        Some(524288),
        &json!({"busy": false}),
        &json!({"pending": 0}),
        &history,
        &[],
        PageQuery::default(),
    );
    assert_eq!(view.group_count, 2);
    assert_eq!(page.len(), 3);
}

fn sample_expert_cache() -> Value {
    json!({
        "persisted": {
            "status": "ok",
            "path": "/models/flash-next.asmbin.expertCache",
            "file_bytes": 147704,
            "updated_at_s": 1767060000,
            "version": 1,
            "nlayers": 48,
            "nexp": 512,
            "gpu_count": 2,
            "model_size": 71925249536_u64,
            "heat": {
                "catalog": 24576,
                "tracked": 18420,
                "total": 912345,
                "max": 420,
                "groups": [
                    {"percent": 10, "specialists": 2458, "weight": 612000},
                    {"percent": 25, "specialists": 6144, "weight": 790000},
                    {"percent": 50, "specialists": 12288, "weight": 885000}
                ],
                "top_experts": [
                    {"key": 1029, "layer": 2, "expert": 5, "value": 420}
                ]
            },
            "gpus": [
                {
                    "gpu": 0,
                    "catalog": 24576,
                    "tracked": 15200,
                    "total": 120000,
                    "max": 255,
                    "top_experts": [
                        {"key": 1029, "layer": 2, "expert": 5, "value": 255}
                    ]
                }
            ]
        },
        "live": {
            "request": 3,
            "reading": [
                {"picks": 1000, "cached_picks": 800, "uploads": 20, "bytes": 81920, "faults": 2},
                {"picks": 1000, "cached_picks": 700, "uploads": 30, "bytes": 122880, "faults": 1}
            ],
            "writing": [
                {"picks": 1000, "cached_picks": 900, "uploads": 5, "bytes": 20480, "faults": 0},
                {"picks": 1000, "cached_picks": 600, "uploads": 10, "bytes": 40960, "faults": 0}
            ],
            "combined": {"picks": 4000, "cached_picks": 3000, "uploads": 65, "bytes": 266240, "faults": 3},
            "eviction_churn": {"total": 12, "distinct": 5, "max_per_expert": 4}
        }
    })
}

async fn mock_api() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new()
                .route("/telemetry", get(|| async { Json(sample_telemetry()) }))
                .route("/expert-cache", get(|| async { Json(sample_expert_cache()) }))
                .route(
                    "/decode-timing",
                    get(|axum::extract::RawQuery(query): axum::extract::RawQuery| async move {
                        Json(serde_json::json!({"query": query, "summary": {"replies": 3}}))
                    }),
                )
                .route(
                    "/prefill-timing",
                    get(|axum::extract::RawQuery(query): axum::extract::RawQuery| async move {
                        Json(serde_json::json!({"query": query, "summary": {"replies": 5}}))
                    }),
                )
                .route(
                    "/vision-timing",
                    get(|| async {
                        Json(serde_json::json!({
                            "latest": {"request_id": 9, "ok": true},
                            "summary": {"requests": 1, "successes": 1, "failures": 0}
                        }))
                    }),
                )
                .route("/metrics", get(|| async { "inference_finished 3\n" }))
                .route("/health", get(|| async { "ok" }))
                .route("/ready", get(|| async { "ok" })),
        )
        .await
        .unwrap();
    });
    format!("http://{addr}")
}

async fn http_get(addr: std::net::SocketAddr, path: &str) -> String {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream
        .write_all(
            format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").as_bytes(),
        )
        .await
        .unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    String::from_utf8(response).unwrap()
}

fn json_body(response: &str) -> Value {
    let body = response.split("\r\n\r\n").nth(1).unwrap_or("");
    serde_json::from_str(body).unwrap()
}

#[tokio::test]
async fn dashboard_composes_views_from_api_telemetry() {
    let dir = tempfile::tempdir().unwrap();
    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../public");
    let upstream = mock_api().await;
    let dashboard = Dashboard::for_tests(upstream, assets, &dir.path().join("dashboard.sqlite"));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, routes(dashboard)).await.unwrap();
    });

    let page = http_get(addr, "/dashboard").await;
    assert!(page.starts_with("HTTP/1.1 200"), "{page}");
    assert!(page.contains("/dashboard/data"), "{page}");

    let data = http_get(addr, "/dashboard/data?page=1&filter=all").await;
    assert!(data.starts_with("HTTP/1.1 200"), "{data}");
    let snapshot = json_body(&data);
    assert_eq!(snapshot["model"], "mock");
    assert_eq!(snapshot["engine"]["sha256"], "abc123");
    assert!(snapshot["view"]["requests"].is_array());
    assert_eq!(snapshot["view"]["group_count"], 2);
    assert_eq!(
        snapshot["view"]["requests"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == 3)
            .unwrap()["outcome"]["code"],
        "cap_hit"
    );

    let model = http_get(addr, "/dashboard/model/data").await;
    assert_eq!(json_body(&model)["request"], 3);

    let expert_cache = http_get(addr, "/dashboard/expert-cache/data").await;
    assert!(expert_cache.starts_with("HTTP/1.1 200"), "{expert_cache}");
    assert!(expert_cache.to_ascii_lowercase().contains("cache-control: no-store"));
    let cache_body = json_body(&expert_cache);
    assert_eq!(cache_body["persisted"]["status"], "ok");
    assert_eq!(cache_body["persisted"]["heat"]["tracked"], 18420);
    assert_eq!(cache_body["live"]["combined"]["cached_picks"], 3000);

    let metrics = http_get(addr, "/dashboard/metrics").await;
    assert!(metrics.contains("inference_finished 3"), "{metrics}");

    let suites = http_get(addr, "/dashboard/scorecard/suites").await;
    assert!(suites.starts_with("HTTP/1.1 200"), "{suites}");
    assert!(json_body(&suites)["suites"].is_array());
}

#[tokio::test]
async fn dashboard_data_fails_when_telemetry_is_missing() {
    let dir = tempfile::tempdir().unwrap();
    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../public");
    let dashboard = Dashboard::for_tests(
        "http://127.0.0.1:1".into(),
        assets,
        &dir.path().join("dashboard.sqlite"),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, routes(dashboard)).await.unwrap();
    });

    let data = http_get(addr, "/dashboard/data").await;
    assert!(data.starts_with("HTTP/1.1 502"), "{data}");

    let expert_cache = http_get(addr, "/dashboard/expert-cache/data").await;
    assert!(expert_cache.starts_with("HTTP/1.1 502"), "{expert_cache}");

    let timing = http_get(addr, "/dashboard/decode-timing/data").await;
    assert!(timing.starts_with("HTTP/1.1 502"), "{timing}");
}

async fn serve_mock_dashboard(dir: &tempfile::TempDir) -> String {
    let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../public");
    let dashboard = Dashboard::for_tests(
        mock_api().await,
        assets,
        &dir.path().join("dashboard.sqlite"),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, routes(dashboard)).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn scoped_data_answers_not_modified_for_an_unchanged_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let url = format!(
        "{}/dashboard/data?scope=requests&expand=alpha&expand=beta",
        serve_mock_dashboard(&dir).await
    );
    let client = reqwest::Client::new();
    let first = client.get(&url).send().await.unwrap();
    let tag = first.headers()["etag"].clone();
    let snapshot: Value = first.json().await.unwrap();
    assert_eq!(snapshot["view"]["groups"][0]["members"].as_array().unwrap().len(), 2);

    let second = client.get(&url).header("if-none-match", tag).send().await.unwrap();
    assert_eq!(second.status(), 304);
}

#[tokio::test]
async fn scoped_data_rejects_an_unknown_scope_or_member_limit() {
    let dir = tempfile::tempdir().unwrap();
    let origin = serve_mock_dashboard(&dir).await;
    for query in ["scope=everything", "scope=requests&members=0"] {
        let response = reqwest::get(format!("{origin}/dashboard/data?{query}")).await.unwrap();
        assert_eq!(response.status(), 400, "{query}");
    }
}

#[tokio::test]
async fn pages_and_scripts_are_compressed_for_browsers() {
    let dir = tempfile::tempdir().unwrap();
    let origin = serve_mock_dashboard(&dir).await;
    let client = reqwest::Client::new();
    for path in ["/dashboard/requests", "/dashboard/loading.js"] {
        let response = client
            .get(format!("{origin}{path}"))
            .header("accept-encoding", "gzip")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "{path}");
        assert_eq!(response.headers()["content-encoding"], "gzip", "{path}");
    }
}

#[tokio::test]
async fn decode_timing_relays_filters_to_the_api() {
    let dir = tempfile::tempdir().unwrap();
    let base = serve_mock_dashboard(&dir).await;
    let addr = base.trim_start_matches("http://").parse().unwrap();

    let all = http_get(addr, "/dashboard/decode-timing/data").await;
    assert!(all.to_ascii_lowercase().contains("cache-control: no-store"), "{all}");
    assert_eq!(json_body(&all)["summary"]["replies"], 3);
    assert!(json_body(&all)["query"].is_null());

    let filtered = http_get(addr, "/dashboard/decode-timing/data?request=7&since=10").await;
    assert_eq!(json_body(&filtered)["query"], "request=7&since=10");

    let script = http_get(addr, "/dashboard/model/decode-timing.js").await;
    assert!(script.starts_with("HTTP/1.1 200"), "{script}");
}

#[tokio::test]
async fn prefill_timing_relays_filters_to_the_api() {
    let dir = tempfile::tempdir().unwrap();
    let base = serve_mock_dashboard(&dir).await;
    let addr = base.trim_start_matches("http://").parse().unwrap();

    let filtered = http_get(addr, "/dashboard/prefill-timing/data?request=7").await;
    assert_eq!(json_body(&filtered)["query"], "request=7");
    assert_eq!(json_body(&filtered)["summary"]["replies"], 5);

    for name in ["tabs", "timing-view", "prefill-timing"] {
        let script = http_get(addr, &format!("/dashboard/model/{name}.js")).await;
        assert!(script.starts_with("HTTP/1.1 200"), "{script}");
    }
}

#[tokio::test]
async fn vision_timing_relays_the_api_report() {
    let dir = tempfile::tempdir().unwrap();
    let base = serve_mock_dashboard(&dir).await;
    let addr = base.trim_start_matches("http://").parse().unwrap();

    let report = http_get(addr, "/dashboard/vision-timing/data").await;
    assert_eq!(json_body(&report)["latest"]["request_id"], 9);
    assert_eq!(json_body(&report)["summary"]["successes"], 1);

    let script = http_get(addr, "/dashboard/model/vision-timing.js").await;
    assert!(script.starts_with("HTTP/1.1 200"), "{script}");
}
