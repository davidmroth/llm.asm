use super::*;
use http_body_util::BodyExt;
use model::Adapter;

#[test]
fn flash_next_q4_selects_host_experts_at_full_context() {
    assert_eq!(
        qwen::Profile::FlashNextQ4.expert_flag(),
        Some("--dual-gpu")
    );
    assert_eq!(qwen::Profile::FlashNextQ4.context(), qwen::CONTEXT_TOKENS);
    assert!(qwen::Profile::FlashNextQ4.flash_next());
    assert_eq!(qwen::Profile::FlashNext.expert_flag(), Some("--q2-gguf"));
    assert_eq!(
        qwen::Profile::FlashNext512K.expert_flag(),
        Some("--q2-gguf-512k")
    );
    assert_ne!(
        qwen::Profile::FlashNextQ4.context(),
        qwen::Profile::FlashNext.context()
    );
}

#[test]
fn flash_next_image_request() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use std::process::Command;

    // Isolate the model environment from concurrent text-only tests.
    if std::env::var_os("FLASH_IMAGE_TEST_CHILD").is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::flash_next_image_request"])
            .env("FLASH_IMAGE_TEST_CHILD", "1")
            .env("FLASH_NEXT_VISION_BIN", "flash-next-vision")
            .env("FLASH_NEXT_VISION_WEIGHTS", "flash.vision.bin")
            .env_remove("QWEN4_VISION_BIN")
            .env_remove("QWEN4_VISION_WEIGHTS")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(256, 256)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let url = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    );
    let request = serde_json::from_value(json!({
        "model":"qwen3.8-flash-next",
        "messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}},
            {"type":"text","text":"Describe this."}
        ]}]
    }))
    .unwrap();
    assert!(!qwen::Qwen.vision());
    for profile in [
        qwen::Profile::FlashNext,
        qwen::Profile::FlashNext512K,
        qwen::Profile::FlashNextQ4,
    ] {
        let prepared = profile.prepare(&request, true).unwrap();
        assert_eq!(prepared.images.len(), 1);
        let pad = (248056u32 | 0x80000000).to_le_bytes();
        assert_eq!(prepared.input.windows(4).filter(|w| *w == pad).count(), 64);
    }
}

#[tokio::test]
async fn picker_variants_select_the_advertised_effort() {
    check_picker(qwen::MODEL, &qwen::Qwen, "high", "off").await;
    for profile in [
        &qwen::Profile::FlashNext,
        &qwen::Profile::FlashNext512K,
        &qwen::Profile::FlashNextQ4,
    ] {
        check_picker("qwen3.8-flash-next", profile, "medium", "medium").await;
    }
}

async fn check_picker(
    model: &'static str,
    adapter: &'static dyn Adapter,
    middle: &str,
    default: &str,
) {
    let app = App {
        queue: Queue::new(1, 4096),
        model,
        adapter,
        engine: None, expert_cache: Default::default(),
    };
    let Json(list) = models(State(app.clone())).await;
    assert_eq!(list["data"].as_array().unwrap().len(), 5);
    assert_eq!(
        list["data"][0]["capabilities"]["default_reasoning_effort"],
        default
    );
    for (suffix, effort) in [
        ("none", "off"),
        ("low", "low"),
        (middle, middle),
        ("xhigh", "xhigh"),
    ] {
        let queue = Queue::new(1, 4096);
        if effort == "off" {
            tokio::spawn(queue.clone().run(worker::Mock(Duration::ZERO)));
        } else {
            tokio::spawn(
                queue
                    .clone()
                    .run(ThinkingBackend(true, adapter.flash_next())),
            );
        }
        let app = App {
            queue: queue.clone(),
            ..app.clone()
        };
        let id = format!("{model}-{suffix}");
        let row = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == id)
            .unwrap();
        assert_eq!(row["capabilities"]["default_reasoning_effort"], effort);
        let request =
            serde_json::from_value(json!({"model":id,"messages":[{"role":"user","content":"hi"}]}))
                .unwrap();
        let response = generate::<true>(State(app.clone()), Ok(Json(request))).await;
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["model"],
            id
        );
        assert_eq!(
            queue.history().back().unwrap()["reasoning"]["effort"],
            effort
        );
    }
}

#[tokio::test]
async fn model_discovery_reports_adapter_capabilities() {
    let adapters: [(&str, &dyn Adapter, bool); 2] = [
        ("mock", &model::PlainText, false),
        (qwen::MODEL, &qwen::Qwen, true),
    ];
    for (name, adapter, tools) in adapters {
        let app = App {
            queue: Queue::new(1, 256),
            model: name,
            adapter,
            engine: None, expert_cache: Default::default(),
        };
        let Json(list) = models(State(app.clone())).await;
        let response = one_model(State(app), Path(name.to_owned())).await;
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let detail: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(list["data"][0], detail);
        assert_eq!(detail["input_modalities"], json!(["text"]));
        assert_eq!(detail["output_modalities"], json!(["text"]));
        if name == qwen::MODEL {
            for entry in list["data"].as_array().unwrap() {
                assert_eq!(entry["context_window"], qwen::CONTEXT_TOKENS);
                assert_eq!(entry["max_output_tokens"], qwen::CONTEXT_TOKENS - 1);
                assert_eq!(entry["recommended_output_tokens"], 16_384);
            }
        } else {
            assert!(detail.get("context_window").is_none());
        }
        let mut expected = json!({"vision":false,"tool_calling":tools,"streaming":true,
            "conversation_id":true,"reasoning":name==qwen::MODEL});
        if name == qwen::MODEL {
            expected["reasoning_efforts"] = json!(["off", "low", "high", "xhigh"]);
            expected["default_reasoning_effort"] = json!("off");
        }
        assert_eq!(detail["capabilities"], expected);
    }
}

struct MeasuredReply;

impl scheduler::Backend for MeasuredReply {
    async fn recover(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let bytes = moe::measured_trailer();
        job.moe
            .include(moe::read_pass(&mut bytes.as_slice()).await?);
        job.moe.include_timing(Some(moe::decode_timing::fixture::sample()));
        job.moe.include_prefill_timing(Some(moe::prefill_timing::fixture::sample()));
        job.emit(Event::Text("pong".into())).await;
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 0,
            prompt: 19,
            generated: 1,
            length: false,
        })
        .await;
        Ok(())
    }
}

async fn finish_measured(queue: &Arc<Queue>, conversation: Option<&str>) {
    let worker = tokio::spawn(queue.clone().run(MeasuredReply));
    let mut ticket = queue
        .enqueue(
            model::Prepared {
                sampling: None,
                images: vec![],
                thinking: None,
                input: b"ping".to_vec(),
                limit: 2,
                tools: vec![],
            },
            &model::PlainText,
            conversation.map(str::to_owned),
        )
        .unwrap();
    while ticket.rx.recv().await.is_some() {}
    drop(ticket);
    worker.abort();
    assert!(worker.await.unwrap_err().is_cancelled());
}

#[tokio::test]
async fn prefill_counters_survive_later_requests_and_dashboard_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dashboard.sqlite");
    let queue = Queue::open(1, 256, &db).unwrap();
    finish_measured(&queue, Some("chat")).await;
    finish_measured(&queue, Some("chat")).await;
    drop(queue);

    let reopened = Queue::open(1, 256, &db).unwrap();
    let history = reopened.history();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0]["id"], 1);
    let reading = &history[0]["prefill_experts"];
    assert_eq!(reading["stages"], json!([7, 8, 42, 6, 4]));
    assert_eq!(reading["uploads"], 30);
    assert_eq!(reading["faults"], 3);
}

#[tokio::test]
async fn decode_counters_survive_later_requests_and_dashboard_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dashboard.sqlite");
    let queue = Queue::open(1, 256, &db).unwrap();
    finish_measured(&queue, Some("chat")).await;
    finish_measured(&queue, Some("chat")).await;
    drop(queue);

    let history = Queue::open(1, 256, &db).unwrap().history();
    for entry in &history {
        let writing = &entry["decode_experts"];
        assert_eq!(writing[0]["stages"], json!([0, 1, 2, 8, 8]));
        assert_eq!(writing[1]["cached_picks"], 600);
    }
    assert_eq!(history.len(), 2);
}

#[tokio::test]
async fn decode_timing_survives_a_dashboard_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dashboard.sqlite");
    let queue = Queue::open(1, 256, &db).unwrap();
    finish_measured(&queue, Some("chat")).await;
    drop(queue);

    let history = Queue::open(1, 256, &db).unwrap().history();
    let stored = serde_json::from_value(history[0]["decode_timing"].clone()).unwrap();
    assert_eq!(moe::decode_timing::fixture::sample(), stored);
    let stored = serde_json::from_value(history[0]["prefill_timing"].clone()).unwrap();
    assert_eq!(moe::prefill_timing::fixture::sample(), stored);
}

/// A worker that answers each prompt with one token. With `timed` it
/// negotiates DEC1 and sends `trailer` before an empty MOE1 account.
async fn history_from_worker(timed: bool, trailer: &[u8]) -> std::collections::VecDeque<Value> {
    let script = format!(
        r#"
import os, struct, sys
src, dst = sys.stdin.buffer, sys.stdout.buffer
timed = {timed}
trailer = bytes.fromhex("{trailer}")
def word():
    data = src.read(4)
    if len(data) < 4:
        sys.exit(0)
    return struct.unpack("<I", data)[0]
def send(data):
    dst.write(data); dst.flush()
def send_word(n):
    send(struct.pack("<I", n))
caps = 0
if timed and os.environ.get("ASM_DECODE_TIMING_V1") == "1":
    caps = (1 << 31) | (1 << 28)
    if b"PRE1" in trailer and os.environ.get("ASM_PREFILL_TIMING_V1") == "1":
        caps |= 1 << 27
send(b"Q4W4"); send_word(524288 | caps)
while True:
    word()
    while (n := word()):
        if n < 0x80000000:
            src.read(n)
    send_word(2); send_word(0)
    word(); send_word(0xFFFFFFFB)
    word(); send_word(2); send(b"x")
    word(); send_word(0)
    if caps:
        send(trailer + b"MOE1"); send_word(0)
"#,
        timed = if timed { "True" } else { "False" },
        trailer = trailer.iter().map(|b| format!("{b:02x}")).collect::<String>(),
    );
    let command = vec!["/usr/bin/python3".into(), "-c".into(), script.into()];
    let backend = worker::Worker::start(command, qwen::Profile::FlashNextQ4).await.unwrap();
    let queue = Queue::new(1, 256);
    let runner = tokio::spawn(queue.clone().run(backend));
    for _ in 0..2 {
        let mut ticket = queue.submit(vec![1, 0, 0, 0, b'a', 0, 0, 0, 0], 4).unwrap();
        while ticket.rx.recv().await.is_some() {}
    }
    runner.abort();
    queue.history()
}

#[tokio::test]
async fn worker_stores_negotiated_decode_timing() {
    let sample = moe::decode_timing::fixture::sample();
    let history = history_from_worker(true, &moe::decode_timing::fixture::trailer(&sample)).await;
    assert_eq!(history.len(), 2);
    for entry in &history {
        assert_eq!(entry["status"], "ok");
        assert_eq!(entry["decode_timing"]["tokens"], 10);
        assert!(entry["prefill_timing"].is_null());
    }
}

#[tokio::test]
async fn worker_stores_negotiated_prefill_timing() {
    let mut trailer = moe::decode_timing::fixture::trailer(&moe::decode_timing::fixture::sample());
    trailer.extend(moe::prefill_timing::fixture::trailer(&moe::prefill_timing::fixture::sample()));
    let history = history_from_worker(true, &trailer).await;
    assert_eq!(history.len(), 2);
    for entry in &history {
        assert_eq!(entry["status"], "ok");
        assert_eq!(entry["decode_timing"]["tokens"], 10);
        assert_eq!(entry["prefill_timing"]["tokens"], 1000);
    }
}

#[tokio::test]
async fn inconsistent_decode_timing_does_not_fail_the_reply() {
    let mut sample = moe::decode_timing::fixture::sample();
    sample.total_ns += 1;
    let history = history_from_worker(true, &moe::decode_timing::fixture::trailer(&sample)).await;
    assert_eq!(history.len(), 2);
    for entry in &history {
        assert_eq!(entry["status"], "ok");
        assert!(entry["decode_timing"].is_null());
    }
}

#[tokio::test]
async fn older_workers_run_without_decode_timing() {
    let history = history_from_worker(false, &[]).await;
    assert_eq!(history.len(), 2);
    for entry in &history {
        assert_eq!(entry["status"], "ok");
        assert!(entry["decode_timing"].is_null());
    }
}

#[tokio::test]
async fn decode_timing_endpoint_serves_filtered_history() {
    let queue = Queue::new(1, 256);
    finish_measured(&queue, Some("chat")).await;
    let app = routes(App {
        queue,
        model: "mock",
        adapter: &model::PlainText,
        engine: None,
        expert_cache: Default::default(),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let get = async |path: &str| -> Value {
        let response = http_get(addr, path).await;
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    };

    let report = get("/decode-timing?conversation_id=chat&request=1").await;
    assert_eq!(report["summary"]["replies"], 1);
    assert_eq!(report["experts"]["per_gpu"][0]["cache"]["cached_picks"], 900);
    assert_eq!(get("/decode-timing?conversation_id=other").await["summary"]["replies"], 0);
    let reading = get("/prefill-timing?conversation_id=chat&request=1").await;
    assert_eq!(reading["summary"]["tokens"], 1000);
    assert_eq!(get("/prefill-timing?conversation_id=other").await["summary"]["replies"], 0);
    let spec = get("/openapi.json").await;
    assert_eq!(spec["paths"]["/prefill-timing"]["get"]["parameters"][1]["name"], "request");
    assert!(http_get(addr, "/prefill-timing?request=abc").await.starts_with("HTTP/1.1 400"));
    assert_eq!(spec["paths"]["/decode-timing"]["get"]["parameters"][1]["name"], "request");
    for invalid in ["request=abc", "since=9&until=3", "chat=x"] {
        let response = http_get(addr, &format!("/decode-timing?{invalid}")).await;
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
    }
    server.abort();
}

#[tokio::test]
async fn vision_timing_endpoint_serves_image_records_only() {
    let queue = Queue::new(1, 256);
    queue.record_vision(crate::vision_stats::VisionRecord {
        request_id: 9,
        conversation_id: Some("chat".into()),
        queued_at_s: 10,
        image_count: 1,
        images: vec![crate::vision_stats::ImageSize {
            width: 1440,
            height: 1440,
            pixels: 2_073_600,
        }],
        encode_ms: 42.5,
        gpu1_free_mib: Some(1600),
        ok: false,
        error: Some("CUDA out of memory".into()),
    });
    let app = routes(App {
        queue,
        model: "mock",
        adapter: &model::PlainText,
        engine: None,
        expert_cache: Default::default(),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let response = http_get(addr, "/vision-timing").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let report: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(report["latest"]["request_id"], 9);
    assert_eq!(report["latest"]["images"][0]["width"], 1440);
    assert_eq!(report["summary"]["failures"], 1);
    assert_eq!(report["summary"]["last_failure"], "CUDA out of memory");
    let spec = http_get(addr, "/openapi.json").await;
    assert!(spec.contains("/vision-timing"), "{spec}");
    server.abort();
}

#[tokio::test]
async fn model_page_shows_the_saved_reply_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dashboard.sqlite");
    let queue = Queue::open(1, 256, &db).unwrap();
    finish_measured(&queue, Some("chat")).await;
    drop(queue);

    let queue = Queue::open(1, 256, &db).unwrap();
    let view = serde_json::to_value(queue.latest_moe()).unwrap();
    assert_eq!(view["request"], 1);
    assert_eq!(view["largest"], 2);
    assert_eq!(view["total_ns"], 100);
    assert_eq!(view["reading"][0]["stages"], json!([4, 4, 20, 3, 2]));
    assert_eq!(view["reading"][1]["stages"], json!([3, 4, 22, 3, 2]));
    assert_eq!(view["writing"][0]["stages"], json!([0, 1, 2, 8, 8]));
    assert_eq!(view["writing"][1]["stages"], json!([0, 1, 1, 8, 4]));
    assert_eq!(view["heat"]["replies"], 1);

    let worker = tokio::spawn(queue.clone().run(worker::Mock(Duration::ZERO)));
    let mut ticket = queue.submit(b"next".to_vec(), 2).unwrap();
    while ticket.rx.recv().await.is_some() {}
    drop(ticket);
    worker.abort();
    assert!(worker.await.unwrap_err().is_cancelled());
    drop(queue);

    let queue = Queue::open(1, 256, &db).unwrap();
    assert!(queue.latest_moe().is_none());
    finish_measured(&queue, Some("chat")).await;
    drop(queue);
    let queue = Queue::open(1, 256, &db).unwrap();
    let view = serde_json::to_value(queue.latest_moe()).unwrap();
    assert_eq!(view["heat"]["replies"], 2);
    assert_eq!(view["reading"][0]["stages"][2], 20);
}

async fn http_get(addr: std::net::SocketAddr, path: &str) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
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

#[tokio::test]
async fn dashboard_pages_and_assets_live_under_dashboard() {
    let dir = tempfile::tempdir().unwrap();
    let queue = Queue::open(1, 256, &dir.path().join("dashboard.sqlite")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            routes(App {
                queue,
                model: "mock",
                adapter: &model::PlainText,
                engine: None, expert_cache: Default::default(),
            }),
        )
        .await
        .unwrap();
    });

    for path in ["/telemetry", "/metrics", "/favicon.svg", "/queue"] {
        let response = http_get(addr, path).await;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "{path} should stay on the API: {response}"
        );
    }

    for path in [
        "/dashboard/scorecard/data",
        "/dashboard/scorecard/runs",
        "/dashboard/scorecard/suites",
        "/dashboard/scorecard/tests",
        "/dashboard/data",
        "/dashboard/model/data",
        "/dashboard/expert-cache/data",
    ] {
        let response = http_get(addr, path).await;
        assert!(
            response.starts_with("HTTP/1.1 404"),
            "{path} should leave the API: {response}"
        );
    }

    for path in [
        "/dashboard",
        "/dashboard/requests",
        "/dashboard/model",
        "/dashboard/scorecard",
        "/dashboard/metrics",
        "/dashboard/scorecard.css",
        "/dashboard/scorecard.js",
        "/dashboard/nav.js",
        "/dashboard/nav.css",
        "/dashboard/dashboard.css",
        "/dashboard/model/view.js",
        "/dashboard/model/view.css",
        "/requests",
        "/model",
        "/model/data",
        "/nav.js",
    ] {
        let response = http_get(addr, path).await;
        assert!(
            response.starts_with("HTTP/1.1 308"),
            "{path} should redirect to the standalone dashboard: {response}"
        );
        assert!(
            response
                .to_ascii_lowercase()
                .contains(&format!("location: http://localhost:8081{path}")),
            "{path} should redirect to the standalone dashboard: {response}"
        );
    }

    server.abort();
}

#[tokio::test]
async fn telemetry_publishes_the_dashboard_contract() {
    let dir = tempfile::tempdir().unwrap();
    let queue = Queue::open(1, 256, &dir.path().join("dashboard.sqlite")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            routes(App {
                queue,
                model: "mock",
                adapter: &model::PlainText,
                engine: None, expert_cache: Default::default(),
            }),
        )
        .await
        .unwrap();
    });

    let response = http_get(addr, "/telemetry").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let body = response.split("\r\n\r\n").nth(1).unwrap_or("");
    let snapshot: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(snapshot["model"], "mock");
    assert!(snapshot["ready"].is_boolean());
    assert!(snapshot.get("engine").is_some());
    assert!(snapshot["stats"].is_object());
    assert!(snapshot["queue"].is_object());
    assert!(snapshot["history"].is_array());
    assert!(snapshot.get("anchors").is_some());
    assert!(snapshot.get("moe").is_some());
    assert!(snapshot.get("view").is_none());
    assert!(snapshot.get("gpus").is_none());

    server.abort();
}

#[tokio::test]
async fn expert_cache_endpoint_publishes_persisted_and_live_stats() {
    let dir = tempfile::tempdir().unwrap();
    let cache_path = dir.path().join("flash-next.asmbin.expertCache");
    let mut payload = Vec::new();
    payload.extend_from_slice(b"ASMEXPC1");
    for value in [1_u32, 1, 2, 1] {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    payload.extend_from_slice(&123_456_u64.to_le_bytes());
    for value in [2_u32, 1, 2, 0, 0, 0] {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    payload.extend_from_slice(&10_u32.to_le_bytes());
    payload.extend_from_slice(&30_u32.to_le_bytes());
    payload.extend_from_slice(&7_u32.to_le_bytes());
    payload.extend_from_slice(&[5_u8, 25]);
    std::fs::write(&cache_path, payload).unwrap();

    let queue = Queue::open(1, 256, &dir.path().join("dashboard.sqlite")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            routes(App {
                queue,
                model: "mock",
                adapter: &model::PlainText,
                engine: None,
                expert_cache: expert_cache::ExpertCacheSource::new(Some(cache_path)),
            }),
        )
        .await
        .unwrap();
    });

    let response = http_get(addr, "/expert-cache").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let body = response.split("\r\n\r\n").nth(1).unwrap_or("");
    let report: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(report["persisted"]["status"], "ok");
    assert_eq!(report["persisted"]["nlayers"], 1);
    assert_eq!(report["persisted"]["nexp"], 2);
    assert_eq!(report["persisted"]["heat"]["total"], 40);
    assert_eq!(report["persisted"]["heat"]["top_experts"][0]["value"], 30);
    assert_eq!(report["persisted"]["gpus"][0]["max"], 25);
    assert!(report["live"].is_null());

    server.abort();
}

#[tokio::test(start_paused = true)]
async fn dashboard_preserves_the_request_queue_time_across_restarts() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dashboard.sqlite");
    let queue = Queue::open(1, 256, &db).unwrap();
    let mut ticket = queue.submit(b"test".to_vec(), 2).unwrap();
    let queued_at_s = ticket.queued_at_s;
    assert!(queued_at_s > 0);
    let worker = tokio::spawn(queue.run(worker::Mock(Duration::ZERO)));
    while ticket.rx.recv().await.is_some() {}
    drop(ticket);
    worker.abort();
    assert!(worker.await.unwrap_err().is_cancelled());

    let app = App {
        queue: Queue::open(1, 256, &db).unwrap(),
        model: "mock",
        adapter: &model::PlainText,
        engine: None, expert_cache: Default::default(),
    };
    let Json(snapshot) = telemetry(State(app)).await;
    assert_eq!(snapshot["history"][0]["queued_at_s"], queued_at_s);
}

#[tokio::test(start_paused = true)]
async fn dashboard_bounds_history_and_excludes_content() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("dashboard.sqlite");
    let queue = Queue::open(1, 256, &db).unwrap();
    let worker = tokio::spawn(queue.clone().run(worker::Mock(Duration::ZERO)));
    for _ in 0..1_001 {
        let mut ticket = queue.submit(b"private input".to_vec(), 2).unwrap();
        while ticket.rx.recv().await.is_some() {}
    }
    worker.abort();
    assert!(worker.await.unwrap_err().is_cancelled());
    drop(queue);
    let queue = Queue::open(1, 256, &db).unwrap();
    let app = App {
        queue: queue.clone(),
        model: "mock",
        adapter: &model::PlainText,
        engine: None, expert_cache: Default::default(),
    };
    let Json(snapshot) = telemetry(State(app)).await;
    assert!(snapshot["engine"].is_null());
    assert_eq!(queue.submit(vec![], 2).unwrap().id, 1_002);
    let rows = snapshot["history"].as_array().unwrap();
    assert_eq!(rows.len(), 1_000);
    assert_eq!(rows[0]["id"], 2);
    assert_eq!(rows[999]["id"], 1_001);
    assert_eq!(rows[999]["generated"], 2);
    assert_eq!(rows[999]["status"], "ok");
    assert_eq!(snapshot["stats"]["finished"], 1_001);
    assert!(!snapshot.to_string().contains("private input"));
    assert!(!snapshot.to_string().contains("Mock response"));
}

struct TelemetryBackend;
impl scheduler::Backend for TelemetryBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let cold = job.input == b"cold";
        let prefill_ms = if cold { 8900 } else { 120 };
        let decode_ms = if cold { 0 } else { 174 };
        tokio::time::sleep(Duration::from_millis(prefill_ms)).await;
        job.emit(Event::Text("ok".into())).await;
        tokio::time::sleep(Duration::from_millis(decode_ms)).await;
        job.timings(
            Duration::from_millis(prefill_ms),
            Duration::from_millis(decode_ms),
            if cold { 0 } else { 20 },
        );
        job.emit(Event::Done {
            timings: Default::default(),
            cached: if cold { 0 } else { 41_216 },
            prompt: if cold { 40_884 } else { 41_399 },
            generated: if cold { 110 } else { 20 },
            length: false,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn dashboard_view_computes_percentages_deltas_and_classifications() {
    let queue = Queue::new(10, 1024);
    tokio::spawn(queue.clone().run(TelemetryBackend));
    for input in [&b"cold"[..], &b"warm"[..], &b"warm"[..]] {
        let mut ticket = queue.submit(input.to_vec(), 128).unwrap();
        while ticket.rx.recv().await.is_some() {}
    }
    let app = App {
        queue,
        model: "mock",
        adapter: &qwen::Qwen,
        engine: None, expert_cache: Default::default(),
    };
    let Json(snapshot) = telemetry(State(app)).await;
    assert_eq!(snapshot["history"].as_array().unwrap().len(), 3);
    assert_eq!(snapshot["history"][0]["id"], 1);
    assert_eq!(snapshot["context_limit"], 524288);
    assert_eq!(snapshot["history"][2]["generated"], 20);
}

async fn finish_grouped(queue: &Arc<Queue>, conversation: Option<&str>) {
    let mut ticket = queue
        .enqueue(
            model::Prepared {
                sampling: None,
                images: vec![],
                thinking: None,
                input: b"ping".to_vec(),
                limit: 2,
                tools: vec![],
            },
            &model::PlainText,
            conversation.map(str::to_owned),
        )
        .unwrap();
    while ticket.rx.recv().await.is_some() {}
}

#[tokio::test]
async fn dashboard_collapses_requests_that_share_a_conversation_id() {
    let queue = Queue::new(16, 4096);
    let worker = tokio::spawn(queue.clone().run(MeasuredReply));
    for conversation in [Some("alpha"), Some("alpha"), Some("beta"), None] {
        finish_grouped(&queue, conversation).await;
    }
    let app = App {
        queue,
        model: "mock",
        adapter: &model::PlainText,
        engine: None, expert_cache: Default::default(),
    };
    let Json(snapshot) = telemetry(State(app)).await;
    let history = snapshot["history"].as_array().unwrap();
    assert_eq!(history.len(), 4);
    assert_eq!(history[0]["conversation_id"], "alpha");
    assert_eq!(history[1]["conversation_id"], "alpha");
    assert_eq!(history[2]["conversation_id"], "beta");
    assert!(history[3]["conversation_id"].is_null());
    worker.abort();
}

#[tokio::test]
async fn dashboard_pages_by_request_group() {
    let queue = Queue::new(16, 4096);
    let worker = tokio::spawn(queue.clone().run(MeasuredReply));
    for index in 0..13 {
        finish_grouped(&queue, Some(&format!("chat-{index}"))).await;
    }
    finish_grouped(&queue, Some("chat-12")).await;
    let app = App {
        queue,
        model: "mock",
        adapter: &model::PlainText,
        engine: None, expert_cache: Default::default(),
    };
    let Json(snapshot) = telemetry(State(app)).await;
    assert_eq!(snapshot["history"].as_array().unwrap().len(), 14);
    worker.abort();
}

#[tokio::test(start_paused = true)]
async fn queue_heartbeats_and_disconnect() {
    let q = Queue::new(2, 128);
    let first = q.submit(vec![1], 1).unwrap();
    let request =
        serde_json::from_value(json!({"model":"mock","prompt":"hello","stream":true})).unwrap();
    let app = App {
        queue: q.clone(),
        model: "mock",
        adapter: &model::PlainText,
        engine: None, expert_cache: Default::default(),
    };
    let mut body = generate::<false>(State(app), Ok(Json(request)))
        .await
        .into_body();
    assert!(q.submit(vec![1], 1).is_none());
    for _ in 0..240 {
        tokio::time::advance(Duration::from_secs(15)).await;
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        assert!(frame.starts_with(b": keep-alive"));
    }

    assert_eq!(q.snapshot()["oldest_wait_seconds"], 3600);
    assert_eq!(q.snapshot()["ids"], json!([first.id, first.id + 1]));
    drop(body);
    assert_eq!(q.stats()["queued_bytes"], 1);
    assert!(q.submit(vec![1; 128], 1).is_none());
    drop(first);
    assert!(q.submit(vec![1; 128], 1).is_some());
}

struct ThinkingBackend(bool, bool);

fn post_tool_request(stream: bool) -> model::Request {
    serde_json::from_value(json!({
        "model":"test","stream":stream,
        "tools":[{"type":"function","function":{"name":"lookup"}}],
        "messages":[
            {"role":"user","content":"Compare records"},
            {"role":"assistant","reasoning_content":"prior reasoning","tool_calls":[
                {"id":"a","type":"function","function":{"name":"lookup","arguments":"{\"key\":1}"}},
                {"id":"b","type":"function","function":{"name":"lookup","arguments":"{}"}}
            ]},
            {"role":"tool","tool_call_id":"b","content":"second"},
            {"role":"tool","tool_call_id":"a","content":"first"}
        ]
    }))
    .unwrap()
}

#[test]
fn qwen_post_tool_framing() {
    let input = qwen::Qwen
        .prepare(&post_tool_request(false), true)
        .unwrap()
        .input;
    assert!(
        !input
            .windows(b"prior reasoning".len())
            .any(|w| w == b"prior reasoning")
    );
    let mut bytes = input.as_slice();
    let mut prompt = String::new();
    loop {
        let word = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        bytes = &bytes[4..];
        if word == 0 {
            break;
        }
        if word < 0x80000000 {
            let (text, rest) = bytes.split_at(word as usize);
            prompt.push_str(std::str::from_utf8(text).unwrap());
            bytes = rest;
        } else {
            prompt.push_str(match word & 0x7fffffff {
                198 => "\n",
                846 => "user",
                74455 => "assistant",
                248045 => "<|im_start|>",
                248046 => "<|im_end|>",
                248058 => "<tool_call>",
                248059 => "</tool_call>",
                248068 => "<think>",
                248069 => "</think>",
                id => panic!("unexpected token {id}"),
            });
        }
    }
    assert!(prompt.starts_with("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools"));
    assert!(prompt.contains("\"type\":\"function\""));
    assert!(prompt.ends_with(concat!(
        "<|im_start|>assistant\n<think></think><tool_call>\n<function=lookup>\n",
        "<parameter=key>\n1\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>\n",
        "<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n<|im_end|>\n",
        "<|im_start|>assistant\n<think></think>"
    )));
}

#[test]
fn flash_next_history_and_defaults() {
    for profile in [
        qwen::Profile::FlashNext,
        qwen::Profile::FlashNext512K,
        qwen::Profile::FlashNextQ4,
    ] {
        let mut request = post_tool_request(false);
        let prepared = profile.prepare(&request, true).unwrap();
        assert_eq!(prepared.thinking, Some(model::Effort::Medium));
        assert_eq!(prepared.limit, 8192);
        let prompt = |bytes: &[u8]| decode_prompt_text(bytes);
        assert!(!prompt(&prepared.input).contains("prior reasoning"));
        assert!(prompt(&prepared.input).contains("lookup"));
        request.preserve_thinking = Some(false);
        assert!(!prompt(&profile.prepare(&request, true).unwrap().input).contains("prior reasoning"));
        request.preserve_thinking = Some(true);
        assert!(!prompt(&profile.prepare(&request, true).unwrap().input).contains("prior reasoning"));
        request
            .messages
            .as_mut()
            .unwrap()
            .push(serde_json::from_value(json!({"role":"user","content":"Next"})).unwrap());
        assert!(!prompt(&profile.prepare(&request, true).unwrap().input).contains("prior reasoning"));
        request.preserve_thinking = None;
        request.enable_thinking = Some(false);
        let prepared = profile.prepare(&request, true).unwrap();
        assert_eq!(prepared.limit, 1024);
        assert!(!prompt(&prepared.input).contains("prior reasoning"));
        request.preserve_thinking = Some(true);
        assert!(!prompt(&profile.prepare(&request, true).unwrap().input).contains("prior reasoning"));
    }
}

#[test]
#[ignore = "requires FLASH_NEXT_TOKENIZER_DIR, Python tokenizers and jinja2"]
fn flash_next_tokenizer_parity() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut cases = Vec::new();
    let without_prior_reasoning = |mut body: serde_json::Value| {
        if let Some(messages) = body
            .get_mut("messages")
            .and_then(serde_json::Value::as_array_mut)
        {
            for message in messages {
                if let Some(object) = message.as_object_mut() {
                    object.remove("reasoning_content");
                }
            }
        }
        body
    };
    for settings in [
        json!({}),
        json!({"enable_thinking":false}),
        json!({"reasoning_effort":"low"}),
        json!({"reasoning_effort":"medium"}),
        json!({"preserve_thinking":false}),
    ] {
        for tools in [true, false] {
            let mut body = settings.clone();
            body["model"] = json!("test");
            body["messages"] = json!([
                {"role":"system","content":" Be concise. "},
                {"role":"user","content":" Hi "},
                {"role":"assistant","content":" OK ","reasoning_content":" Check "},
                {"role":"user","content":"Why?"}
            ]);
            if tools {
                body["tools"] = json!([
                    {"type":"function","function":{"name":"lookup","parameters":{"type":"object",
                        "properties":{"key":{"type":"integer"},"flags":{"type":"array"}}}}},
                    {"type":"function","function":{"name":"write","description":"Write UTF-8 text"}}
                ]);
                body["messages"].as_array_mut().unwrap().extend([
                    json!({"role":"assistant","content":"Checking.","reasoning_content":"Inspect","tool_calls":[
                        {"id":"a","type":"function","function":{"name":"lookup","arguments":"{\"key\":1,\"flags\":[true,false]}"}},
                        {"id":"b","type":"function","function":{"name":"write","arguments":"{\"text\":\"type X = Map<string, number>;\\n// café\"}"}}
                    ]}),
                    json!({"role":"tool","tool_call_id":"a","content":"first"}),
                    json!({"role":"tool","tool_call_id":"b","content":"second"}),
                ]);
                let mut reordered = body.clone();
                reordered["tools"].as_array_mut().unwrap().reverse();
                reordered["messages"].as_array_mut().unwrap()[5..].reverse();
                let request = serde_json::from_value(reordered).unwrap();
                let prepared = qwen::Profile::FlashNext.prepare(&request, true).unwrap();
                cases.push(json!([without_prior_reasoning(body.clone()), prepared.input]));
            }
            let mut no_system = body.clone();
            no_system["messages"].as_array_mut().unwrap().remove(0);
            let request = serde_json::from_value(no_system.clone()).unwrap();
            let prepared = qwen::Profile::FlashNext512K
                .prepare(&request, true)
                .unwrap();
            cases.push(json!([without_prior_reasoning(no_system), prepared.input]));
            let request = serde_json::from_value(body.clone()).unwrap();
            let prepared = qwen::Profile::FlashNext.prepare(&request, true).unwrap();
            cases.push(json!([without_prior_reasoning(body), prepared.input]));
        }
    }
    let mut child = Command::new("python3")
        .arg("test_flash_template.py")
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&cases).unwrap())
        .unwrap();
    assert!(child.wait().unwrap().success());
}

struct EmptyBackend(bool);
impl scheduler::Backend for EmptyBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        if self.0 {
            job.emit(Event::Text(" \n".into())).await;
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 0,
            prompt: 100,
            generated: 1,
            length: false,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn empty_post_tool_stop_is_not_success() {
    for stream in [false, true] {
        for whitespace in [false, true] {
            let queue = Queue::new(1, 4096);
            tokio::spawn(queue.clone().run(EmptyBackend(whitespace)));
            let app = App {
                queue: queue.clone(),
                model: "test",
                adapter: &qwen::Qwen,
                engine: None, expert_cache: Default::default(),
            };
            let response = generate::<true>(State(app), Ok(Json(post_tool_request(stream)))).await;
            assert_eq!(response.status().as_u16(), if stream { 200 } else { 502 });
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body = std::str::from_utf8(&bytes).unwrap();
            assert!(body.contains("generation ended without an answer or tool call"));
            assert!(!body.contains("\"finish_reason\":\"stop\""));
            assert_eq!(queue.history().back().unwrap()["status"], "error");
        }
    }
}

#[test]
fn sampling_defaults_and_greedy_override() {
    let mut request = post_tool_request(false);
    assert!(
        qwen::Qwen
            .prepare(&request, true)
            .unwrap()
            .sampling
            .is_none()
    );
    request.enable_thinking = Some(true);
    let s = qwen::Qwen
        .prepare(&request, true)
        .unwrap()
        .sampling
        .unwrap();
    assert_eq!((s.temperature, s.top_p, s.top_k), (1., 0.95, 20));
    request.temperature = Some(0.);
    assert!(
        qwen::Qwen
            .prepare(&request, true)
            .unwrap()
            .sampling
            .is_none()
    );
    request.top_k = Some(257);
    assert!(qwen::Qwen.prepare(&request, true).is_err());
    request.top_k = Some(20);
    request.top_p = Some(0.);
    assert!(qwen::Qwen.prepare(&request, true).is_err());
}

#[test]
fn reasoning_effort_controls_prompt_and_budget() {
    for level in ["off", "low", "high", "xhigh"] {
        let mut request: model::Request = serde_json::from_value(json!({
            "model":"test","messages":[{"role":"user","content":"hello"}],
            "reasoning_effort":level
        }))
        .unwrap();
        let prepared = qwen::Qwen.prepare(&request, true).unwrap();
        let expected = format!("Reasoning effort is set to {level}.");
        assert!(decode_prompt_text(&prepared.input).contains(&expected));
        assert_eq!(prepared.limit, if level == "off" { 1024 } else { 8192 });
        let effort = prepared.thinking.unwrap();
        let expected_16k = match level {
            "off" => 0,
            "low" => 2_048,
            "high" => 8_192,
            "xhigh" => 14_336,
            _ => unreachable!(),
        };
        assert_eq!(effort.reasoning_budget(16_384), expected_16k);
        assert_eq!(
            effort.reasoning_budget(32_768),
            if level == "xhigh" {
                24_576
            } else {
                expected_16k
            }
        );
        assert_eq!(
            effort.reasoning_budget(256),
            if level == "off" { 0 } else { 192 }
        );
        assert_eq!(
            effort.reasoning_budget(3),
            if level == "off" { 0 } else { 1 }
        );
        assert_eq!(
            effort.reasoning_budget(1),
            if level == "off" { 0 } else { 1 }
        );
        request.max_tokens = Some(256);
        request.enable_thinking = Some(level != "off");
        assert_eq!(qwen::Qwen.prepare(&request, true).unwrap().limit, 256);
        request.enable_thinking = Some(level == "off");
        assert!(qwen::Qwen.prepare(&request, true).is_err());
    }
}

struct RunawayThinkingBackend {
    split_utf8: bool,
}

fn emit_forced_thinking_token(job: &mut scheduler::Job, token: u32) {
    if token == 248069 {
        job.record_token(b"</think>", tokio::time::Instant::now());
    } else {
        job.record_token(b"wrap", tokio::time::Instant::now());
    }
}

impl scheduler::Backend for RunawayThinkingBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut generated = 0u32;
        let mut closed = false;
        let mut utf8_complete = true;
        while generated < job.limit {
            if let Some(forced) = job.forced_token(generated, utf8_complete) {
                if forced == 248069 {
                    assert!(!closed);
                    closed = true;
                } else {
                    assert!(!closed);
                    assert!(qwen::Qwen.thinking_wrap_up_tokens().contains(&forced));
                }
                generated += 1;
                emit_forced_thinking_token(job, forced);
                let text = if forced == 248069 { "</think>" } else { "wrap" };
                job.emit(Event::Text(text.into())).await;
                continue;
            }
            generated += 1;
            if !closed {
                if self.split_utf8 && generated == 96 {
                    utf8_complete = false;
                    job.record_token(&[0xc3], tokio::time::Instant::now());
                    continue;
                }
                if !utf8_complete {
                    utf8_complete = true;
                    job.record_token(&[0xa9], tokio::time::Instant::now());
                    job.emit(Event::Text("é".into())).await;
                    continue;
                }
                job.record_token(b"loop ", tokio::time::Instant::now());
                job.emit(Event::Text("loop ".into())).await;
            } else {
                let call = "<tool_call>\n<function=lookup>\n<parameter=key>\nfw\n</parameter>\n</function>\n</tool_call>";
                job.record_token(call.as_bytes(), tokio::time::Instant::now());
                job.emit(Event::Text(call.into())).await;
                break;
            }
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 12,
            prompt: 24,
            generated,
            length: generated == job.limit,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn enforced_reasoning_budget_forces_close_and_completes_tool_call() {
    for stream in [false, true] {
        for split_utf8 in [false, true] {
            let queue = Queue::new(1, 4096);
            tokio::spawn(queue.clone().run(RunawayThinkingBackend { split_utf8 }));
            let app = App {
                queue: queue.clone(),
                model: qwen::MODEL,
                adapter: &qwen::Qwen,
                engine: None, expert_cache: Default::default(),
            };
            // max_tokens=128 => reserve=32, low budget=96, enough room for wrap-up
            let request = serde_json::from_value(json!({
                "model": "qwen4-35b-a3b-low",
                "messages": [{"role": "user", "content": "Deploy the new firmware."}],
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
                "stream": stream,
                "max_tokens": 128
            }))
            .unwrap();
            let response = generate::<true>(State(app), Ok(Json(request))).await;
            assert_eq!(response.status().as_u16(), 200);
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body = std::str::from_utf8(&bytes).unwrap();
            assert!(body.contains(r#""finish_reason":"tool_calls""#));
            assert!(body.contains(r#"\"key\":\"fw\""#) || body.contains(r#"{"key":"fw"}"#));
            let history = queue.history();
            let row = history.back().unwrap();
            assert_eq!(row["status"], "ok");
            assert_eq!(row["calls"], 1);
            let stats = &row["reasoning"];
            assert_eq!(stats["effort"], "low");
            assert_eq!(stats["budget"], 96);
            assert_eq!(stats["tokens"], if split_utf8 { 97 } else { 96 });
            assert_eq!(stats["output_tokens"], 1);
            assert_eq!(stats["exhausted"], true);
        }
    }
}

struct RearmThinkingBackend;

impl scheduler::Backend for RearmThinkingBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut generated = 0u32;
        let mut closes = 0u32;
        let mut reopened = false;
        while generated < job.limit {
            if let Some(forced) = job.forced_token(generated, true) {
                generated += 1;
                emit_forced_thinking_token(job, forced);
                let text = if forced == 248069 { "</think>" } else { "wrap" };
                job.emit(Event::Text(text.into())).await;
                if forced == 248069 {
                    closes += 1;
                }
                continue;
            }
            generated += 1;
            if closes == 0 || (closes == 1 && reopened) {
                job.record_token(b"loop ", tokio::time::Instant::now());
                job.emit(Event::Text("loop ".into())).await;
            } else if closes == 1 {
                reopened = true;
                job.record_token(b"<think>", tokio::time::Instant::now());
                job.emit(Event::Text("<think>".into())).await;
            } else {
                job.record_token(b"answer", tokio::time::Instant::now());
                job.emit(Event::Text("answer".into())).await;
                break;
            }
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 12,
            prompt: 24,
            generated,
            length: generated == job.limit,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn thinking_budget_rearms_when_think_opens_again() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(RearmThinkingBackend));
    let app = App {
        queue: queue.clone(),
        model: qwen::MODEL,
        adapter: &qwen::Qwen,
        engine: None, expert_cache: Default::default(),
    };
    let request = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b-low",
        "messages": [{"role": "user", "content": "Keep going."}],
        "max_tokens": 512
    }))
    .unwrap();
    let response = generate::<true>(State(app), Ok(Json(request))).await;
    assert_eq!(response.status().as_u16(), 200);
    let history = queue.history();
    let stats = &history.back().unwrap()["reasoning"];
    assert_eq!(stats["exhausted"], true);
    let generated = history.back().unwrap()["generated"].as_u64().unwrap();
    let wrap_up = qwen::Qwen.thinking_wrap_up_tokens().len() as u64;
    assert!(
        generated > stats["budget"].as_u64().unwrap() + wrap_up + 2,
        "re-armed thinking should force a second wrap-up, generated={generated}"
    );
}

struct TurnBudgetBackend {
    calls: u8,
}

impl scheduler::Backend for TurnBudgetBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        self.calls += 1;
        let mut generated = 0u32;
        if self.calls == 1 {
            for _ in 0..10 {
                generated += 1;
                job.record_token(b"loop ", tokio::time::Instant::now());
                job.emit(Event::Text("loop ".into())).await;
            }
            job.record_token(b"</think>", tokio::time::Instant::now());
            job.emit(Event::Text("</think>".into())).await;
            generated += 1;
            let call = "<tool_call>\n<function=lookup>\n<parameter=key>\nfw\n</parameter>\n</function>\n</tool_call>";
            job.record_token(call.as_bytes(), tokio::time::Instant::now());
            job.emit(Event::Text(call.into())).await;
            generated += 1;
        } else {
            for _ in 0..10 {
                generated += 1;
                job.record_token(b"loop ", tokio::time::Instant::now());
                job.emit(Event::Text("loop ".into())).await;
            }
            job.record_token(b"</think>", tokio::time::Instant::now());
            job.emit(Event::Text("</think>".into())).await;
            generated += 1;
            job.record_token(b"done", tokio::time::Instant::now());
            job.emit(Event::Text("done".into())).await;
            generated += 1;
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 8,
            prompt: 16,
            generated,
            length: false,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn tool_rounds_get_a_fresh_thinking_budget() {
    let queue = Queue::new(1, 8192);
    tokio::spawn(queue.clone().run(TurnBudgetBackend { calls: 0 }));
    let app = App {
        queue: queue.clone(),
        model: qwen::MODEL,
        adapter: &qwen::Qwen,
        engine: None, expert_cache: Default::default(),
    };
    let first = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b-low",
        "conversation_id": "turn-budget",
        "messages": [{"role": "user", "content": "Look it up."}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 16384
    }))
    .unwrap();
    let response = generate::<true>(State(app.clone()), Ok(Json(first))).await;
    assert_eq!(response.status().as_u16(), 200);
    let first_history = queue.history();
    assert_eq!(first_history.back().unwrap()["conversation_id"], "turn-budget");
    assert_eq!(first_history.back().unwrap()["reasoning"]["budget"], 2048);
    assert_eq!(first_history.back().unwrap()["reasoning"]["tokens"], 10);
    assert_eq!(first_history.back().unwrap()["calls"], 1);

    let second = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b-low",
        "conversation_id": "turn-budget",
        "messages": [
            {"role": "user", "content": "Look it up."},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"key\":\"fw\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 16384
    }))
    .unwrap();
    let response = generate::<true>(State(app), Ok(Json(second))).await;
    assert_eq!(response.status().as_u16(), 200);
    let second_history = queue.history();
    let stats = &second_history.back().unwrap()["reasoning"];
    assert_eq!(stats["budget"], 2048);
    assert_eq!(stats["tokens"], 10);
    assert_eq!(stats["exhausted"], false);
}

// Mirrors shared/cuda/worker_main.asm after the phase contract: reading
// replies progress, the last prompt chunk replies ready-to-write, and a
// forced token during reading is rejected without exiting the process.
macro_rules! fake_q4w4_prefill_worker {
    ($later_round:literal) => {
        concat!(
            r#"
import os, struct, sys

PROMPT_LEN = 16
TARGET = PROMPT_LEN - 1
CLOSE_THINK = 248069
CTX = 524288
PROGRESS = 0xFFFFFFFF
READY = 0xFFFFFFFB
PROTOCOL_ERROR = 0xFFFFFFFA
TOOL_CALL = (
    b"<tool_call>\n<function=lookup>\n<parameter=key>\nfw\n</parameter>\n</function>\n</tool_call>"
)

def read_exact(n):
    out = bytearray()
    while len(out) < n:
        chunk = os.read(0, n - len(out))
        if not chunk:
            sys.exit(0)
        out.extend(chunk)
    return bytes(out)

def read_u32():
    return struct.unpack("<I", read_exact(4))[0]

def write_exact(data):
    view = memoryview(data)
    while view:
        view = view[os.write(1, view):]

def write_u32(val):
    write_exact(struct.pack("<I", val))

def emit_token(data):
    write_u32(len(data) + 1)
    write_exact(data)

write_exact(b"Q4W4")
write_u32(CTX)
req = 0
while True:
    _limit = read_u32()
    while True:
        word = read_u32()
        if word == 0:
            break
        if (word & 0x80000000) == 0:
            read_exact(word)
    req += 1
    write_u32(PROMPT_LEN)
    write_u32(0)
    cursor = 0
    closed = False
    finished = False
    while True:
        grant = read_u32()
        if grant == 0:
            break
        if finished:
            write_u32(0)
            break
        if grant & 0x80000000:
            if cursor < TARGET:
                write_u32(PROTOCOL_ERROR)
                break
            if (grant & 0x7fffffff) == CLOSE_THINK:
                closed = True
                emit_token(b"</think>")
            else:
                emit_token(b"wrap")
            continue
        if cursor < TARGET:
            cursor = TARGET
            write_u32(READY)
            continue
        if req == 1:
            if not closed:
                emit_token(b"loop ")
            else:
                emit_token(TOOL_CALL)
                finished = True
        else:
"#,
            $later_round
        )
    };
}

const FAKE_Q4W4_PREFILL_WORKER: &str = fake_q4w4_prefill_worker!(
    r#"
            emit_token(b"done")
            finished = True
"#
);

// Round 2 still has thinking open after a fresh per-call budget, so this
// worker closes thinking before answering. Otherwise "done" is reasoning
// and the HTTP request can fail with no visible reply.
const FAKE_Q4W4_FRESH_THINKING_WORKER: &str = fake_q4w4_prefill_worker!(
    r#"
            if not closed:
                emit_token(b"</think>")
                closed = True
            else:
                emit_token(b"done")
                finished = True
"#
);

#[tokio::test]
async fn exhausted_turn_budget_does_not_force_token_before_prefill() {
    let command = vec![
        std::ffi::OsString::from("/usr/bin/python3"),
        std::ffi::OsString::from("-c"),
        std::ffi::OsString::from(FAKE_Q4W4_FRESH_THINKING_WORKER),
    ];
    let backend = worker::Worker::start(command, qwen::Profile::FlashNextQ4)
        .await
        .expect("start fake Q4W4 worker");
    let queue = Queue::new(1, 16_384);
    tokio::spawn(queue.clone().run(backend));
    let app = App {
        queue: queue.clone(),
        model: qwen::MODEL,
        adapter: &qwen::Profile::FlashNextQ4,
        engine: None, expert_cache: Default::default(),
    };
    let first = serde_json::from_value(json!({
        "model": "qwen3.8-flash-next-low",
        "conversation_id": "exhausted-turn-budget-crash",
        "messages": [{"role": "user", "content": "Look it up."}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 16384
    }))
    .unwrap();
    let response = generate::<true>(State(app.clone()), Ok(Json(first))).await;
    assert_eq!(response.status().as_u16(), 200);
    let first_history = queue.history();
    let first_row = first_history.back().unwrap();
    assert_eq!(first_row["status"], "ok");
    assert_eq!(first_row["calls"], 1);
    assert_eq!(first_row["reasoning"]["budget"], 2048);
    assert_eq!(first_row["reasoning"]["tokens"], 2048);
    assert_eq!(first_row["reasoning"]["exhausted"], true);

    let second = serde_json::from_value(json!({
        "model": "qwen3.8-flash-next-low",
        "conversation_id": "exhausted-turn-budget-crash",
        "messages": [
            {"role": "user", "content": "Look it up."},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"key\":\"fw\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 16384
    }))
    .unwrap();
    let response = generate::<true>(State(app), Ok(Json(second))).await;
    let status = response.status().as_u16();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let second_history = queue.history();
    let second_row = second_history.back().unwrap();
    assert_eq!(
        status,
        200,
        "round 2 failed with {status}: {} (history={second_row})",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(second_row["status"], "ok");
    assert_eq!(second_row["reasoning"]["budget"], 2048);
    assert_eq!(second_row["reasoning"]["exhausted"], false);
}

fn prompt_tokens(bytes: &[u8]) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let word = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if word == 0 {
            break;
        }
        if word & 0x8000_0000 != 0 {
            tokens.push(word & 0x7fff_ffff);
        } else {
            pos += word as usize;
        }
    }
    tokens
}

fn generation_thinking_closed(bytes: &[u8]) -> bool {
    prompt_tokens(bytes).last() == Some(&248069)
}

#[test]
fn spent_turn_budget_closes_open_generation_thinking() {
    let mut request = post_tool_request(false);
    request.enable_thinking = Some(true);
    request.reasoning_effort = Some(model::Effort::Low);
    for profile in [qwen::Profile::FlashNextQ4, qwen::Qwen] {
        let mut prepared = profile.prepare(&request, true).unwrap();
        assert!(!generation_thinking_closed(&prepared.input));
        profile.close_generation_thinking(&mut prepared.input);
        assert!(generation_thinking_closed(&prepared.input));
        let before = prepared.input.clone();
        profile.close_generation_thinking(&mut prepared.input);
        assert_eq!(prepared.input, before);
    }
}

#[derive(Default)]
struct SpentRoundObservation {
    prompt_closed: bool,
    forced: bool,
}

struct SpentTurnBudgetBackend {
    calls: u8,
    observed: std::sync::Arc<std::sync::Mutex<SpentRoundObservation>>,
}

impl scheduler::Backend for SpentTurnBudgetBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        self.calls += 1;
        let mut generated = 0u32;
        if self.calls == 1 {
            while generated < job.limit {
                if let Some(forced) = job.forced_token(generated, true) {
                    generated += 1;
                    emit_forced_thinking_token(job, forced);
                    let text = if forced == 248069 { "</think>" } else { "wrap" };
                    job.emit(Event::Text(text.into())).await;
                    if forced == 248069 {
                        break;
                    }
                    continue;
                }
                generated += 1;
                job.record_token(b"loop ", tokio::time::Instant::now());
                job.emit(Event::Text("loop ".into())).await;
            }
            let call = "<tool_call>\n<function=lookup>\n<parameter=key>\nfw\n</parameter>\n</function>\n</tool_call>";
            job.record_token(call.as_bytes(), tokio::time::Instant::now());
            job.emit(Event::Text(call.into())).await;
            generated += 1;
        } else {
            {
                let mut observed = self.observed.lock().unwrap();
                observed.prompt_closed = generation_thinking_closed(&job.input);
                observed.forced = job.forced_token(generated, true).is_some();
            }
            job.record_token(b"loop ", tokio::time::Instant::now());
            job.emit(Event::Text("loop ".into())).await;
            generated += 1;
            job.record_token(b"</think>", tokio::time::Instant::now());
            job.emit(Event::Text("</think>".into())).await;
            generated += 1;
            let call = "<tool_call>\n<function=lookup>\n<parameter=key>\nfw\n</parameter>\n</function>\n</tool_call>";
            job.record_token(call.as_bytes(), tokio::time::Instant::now());
            job.emit(Event::Text(call.into())).await;
            generated += 1;
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 8,
            prompt: 16,
            generated,
            length: false,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn capped_call_gives_the_next_round_a_fresh_thinking_budget() {
    let queue = Queue::new(1, 8192);
    let observed = std::sync::Arc::new(std::sync::Mutex::new(SpentRoundObservation::default()));
    let backend = SpentTurnBudgetBackend {
        calls: 0,
        observed: observed.clone(),
    };
    tokio::spawn(queue.clone().run(backend));
    let app = App {
        queue: queue.clone(),
        model: qwen::MODEL,
        adapter: &qwen::Profile::FlashNextQ4,
        engine: None, expert_cache: Default::default(),
    };
    let first = serde_json::from_value(json!({
        "model": "qwen3.8-flash-next-low",
        "conversation_id": "spent-turn-budget",
        "messages": [{"role": "user", "content": "Look it up."}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 16384
    }))
    .unwrap();
    let response = generate::<true>(State(app.clone()), Ok(Json(first))).await;
    assert_eq!(response.status().as_u16(), 200);
    let first_history = queue.history();
    assert_eq!(first_history.back().unwrap()["reasoning"]["exhausted"], true);
    assert_eq!(first_history.back().unwrap()["calls"], 1);

    let second = serde_json::from_value(json!({
        "model": "qwen3.8-flash-next-low",
        "conversation_id": "spent-turn-budget",
        "messages": [
            {"role": "user", "content": "Look it up."},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{\"key\":\"fw\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 16384
    }))
    .unwrap();
    let response = generate::<true>(State(app), Ok(Json(second))).await;
    assert_eq!(response.status().as_u16(), 200);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(body.contains(r#""finish_reason":"tool_calls""#));
    assert!(!body.contains("Considering the limited time by the user"));
    let second_history = queue.history();
    let stats = &second_history.back().unwrap()["reasoning"];
    assert_eq!(stats["effort"], "low");
    assert_eq!(stats["budget"], 2048);
    assert_eq!(stats["tokens"], 1);
    assert_eq!(stats["exhausted"], false);
    let observed = observed.lock().unwrap();
    assert!(!observed.prompt_closed, "next round must open thinking again");
    assert!(!observed.forced, "fresh budget must not inject wrap-up");
}

struct WrapUpPhaseBackend;

impl scheduler::Backend for WrapUpPhaseBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut generated = 0u32;
        while generated < 96 {
            assert!(
                job.forced_token_for_phase(false, generated, true)
                    .is_none(),
                "wrap-up must wait until the prompt is fully read"
            );
            generated += 1;
            job.record_token(b"loop ", tokio::time::Instant::now());
            job.emit(Event::Text("loop ".into())).await;
        }
        assert!(
            job.forced_token_for_phase(false, generated, true)
                .is_none(),
            "spent budget must not emit wrap-up during prompt reading"
        );
        let mut closed = false;
        while generated < job.limit {
            if let Some(forced) = job.forced_token_for_phase(true, generated, true) {
                generated += 1;
                emit_forced_thinking_token(job, forced);
                let text = if forced == 248069 { "</think>" } else { "wrap" };
                job.emit(Event::Text(text.into())).await;
                if forced == 248069 {
                    closed = true;
                }
                continue;
            }
            generated += 1;
            if !closed {
                job.record_token(b"loop ", tokio::time::Instant::now());
                job.emit(Event::Text("loop ".into())).await;
            } else {
                let call = "<tool_call>\n<function=lookup>\n<parameter=key>\nfw\n</parameter>\n</function>\n</tool_call>";
                job.record_token(call.as_bytes(), tokio::time::Instant::now());
                job.emit(Event::Text(call.into())).await;
                break;
            }
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 0,
            prompt: 16,
            generated,
            length: generated == job.limit,
        })
        .await;
        Ok(())
    }

    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn wrap_up_tokens_wait_until_the_session_is_ready_to_write() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(WrapUpPhaseBackend));
    let app = App {
        queue: queue.clone(),
        model: qwen::MODEL,
        adapter: &qwen::Qwen,
        engine: None, expert_cache: Default::default(),
    };
    let request = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b-low",
        "messages": [{"role": "user", "content": "Deploy the new firmware."}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 128
    }))
    .unwrap();
    let response = generate::<true>(State(app), Ok(Json(request))).await;
    assert_eq!(response.status().as_u16(), 200);
    let history = queue.history();
    let stats = &history.back().unwrap()["reasoning"];
    assert_eq!(stats["budget"], 96);
    assert_eq!(stats["exhausted"], true);
}

async fn start_fake_q4w4_worker() -> (tokio::process::Child, tokio::net::UnixStream) {
    use std::os::{fd::OwnedFd, unix::net::UnixStream as Socket};
    use tokio::io::AsyncReadExt;
    use tokio::process::Command;

    let (server, worker) = Socket::pair().unwrap();
    server.set_nonblocking(true).unwrap();
    let mut socket = tokio::net::UnixStream::from_std(server).unwrap();
    let process = Command::new("/usr/bin/python3")
        .args(["-c", FAKE_Q4W4_PREFILL_WORKER])
        .stdin(std::process::Stdio::from(OwnedFd::from(
            worker.try_clone().unwrap(),
        )))
        .stdout(std::process::Stdio::from(OwnedFd::from(worker)))
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut version = [0; 4];
    socket.read_exact(&mut version).await.unwrap();
    assert_eq!(&version, b"Q4W4");
    let _context = socket.read_u32_le().await.unwrap();
    (process, socket)
}

async fn write_fake_prompt(socket: &mut tokio::net::UnixStream) {
    use tokio::io::AsyncWriteExt;
    socket.write_u32_le(8).await.unwrap();
    socket.write_u32_le(1 | 0x8000_0000).await.unwrap();
    socket.write_u32_le(0).await.unwrap();
}

#[tokio::test]
async fn force_grant_during_prompt_reading_does_not_stop_the_worker() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (mut process, mut socket) = start_fake_q4w4_worker().await;
    write_fake_prompt(&mut socket).await;
    assert_eq!(socket.read_u32_le().await.unwrap(), 16);
    assert_eq!(socket.read_u32_le().await.unwrap(), 0);
    socket
        .write_u32_le(248069 | 0x8000_0000)
        .await
        .unwrap();
    assert_eq!(
        socket.read_u32_le().await.unwrap(),
        crate::q4w4::PROTOCOL_ERROR
    );
    assert!(
        process.try_wait().unwrap().is_none(),
        "illegal grant must not exit the worker"
    );

    write_fake_prompt(&mut socket).await;
    assert_eq!(socket.read_u32_le().await.unwrap(), 16);
    assert_eq!(socket.read_u32_le().await.unwrap(), 0);
    socket.write_u32_le(1).await.unwrap();
    assert_eq!(
        socket.read_u32_le().await.unwrap(),
        crate::q4w4::READY_TO_WRITE
    );
    socket.write_u32_le(1).await.unwrap();
    let size = socket.read_u32_le().await.unwrap();
    assert!(size > 1 && size <= 65537);
    let mut bytes = vec![0; (size - 1) as usize];
    socket.read_exact(&mut bytes).await.unwrap();
    assert_eq!(bytes, b"done");
    socket.write_u32_le(0).await.unwrap();
    assert!(
        process.try_wait().unwrap().is_none(),
        "worker must stay in the request loop after a rejected grant"
    );
}

#[test]
fn flash_next_medium_gets_an_effort_instruction() {
    let request: model::Request = serde_json::from_value(json!({
        "model": "test",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let prepared = qwen::Profile::FlashNext.prepare(&request, true).unwrap();
    assert_eq!(prepared.thinking, Some(model::Effort::Medium));
    assert!(
        decode_prompt_text(&prepared.input)
            .contains("Reasoning effort is set to medium.")
    );
}

#[tokio::test]
async fn dashboard_marks_exhausted_thinking_as_cap_hit() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(RunawayThinkingBackend { split_utf8: false }));
    let app = App {
        queue: queue.clone(),
        model: qwen::MODEL,
        adapter: &qwen::Qwen,
        engine: None, expert_cache: Default::default(),
    };
    let request = serde_json::from_value(json!({
        "model": "qwen4-35b-a3b-low",
        "messages": [{"role": "user", "content": "Deploy the new firmware."}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "max_tokens": 128
    }))
    .unwrap();
    let response = generate::<true>(State(app.clone()), Ok(Json(request))).await;
    assert_eq!(response.status().as_u16(), 200);
    let Json(snapshot) = telemetry(State(app)).await;
    let latest = &snapshot["history"][0];
    assert_eq!(latest["reasoning"]["exhausted"], true);
}

impl scheduler::Backend for ThinkingBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut suffix = vec![0x80000000u32 | 248068];
        if self.1 {
            suffix.push(0x80000000 | 198);
        }
        suffix.push(0);
        assert!(
            job.input.ends_with(
                &suffix
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>()
            )
        );
        job.record_token(b"<tool_call>private", tokio::time::Instant::now());
        job.emit(Event::Text("<tool_call>private".into())).await;
        tokio::time::sleep(Duration::from_millis(12)).await;
        if self.0 {
            job.record_token(b"</think>", tokio::time::Instant::now());
            job.emit(Event::Text("</think>".into())).await;
            job.record_token(b"answer", tokio::time::Instant::now());
            job.emit(Event::Text("answer".into())).await;
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 0,
            prompt: 20,
            generated: if self.0 { 3 } else { 1 },
            length: !self.0,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test(start_paused = true)]
async fn reasoning_is_separate_before_tool_parsing() {
    for stream in [false, true] {
        for answer in [false, true] {
            let queue = Queue::new(1, 4096);
            tokio::spawn(queue.clone().run(ThinkingBackend(answer, false)));
            let app = App {
                queue: queue.clone(),
                model: "test",
                adapter: &qwen::Qwen,
                engine: None, expert_cache: Default::default(),
            };
            let request = serde_json::from_value(json!({
                "model":"test","messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{"name":"lookup"}}],
                "stream":stream,"enable_thinking":true,"max_tokens":if answer {3} else {1}
            }))
            .unwrap();
            let response = generate::<true>(State(app), Ok(Json(request))).await;
            assert_eq!(
                response.status().as_u16(),
                if stream || answer { 200 } else { 502 }
            );
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let body = std::str::from_utf8(&bytes).unwrap();
            if answer || stream {
                assert!(body.contains(r#""reasoning_content":"<tool_call>private""#));
            }
            assert!(!body.contains(r#""content":"<tool_call>"#));
            assert_eq!(body.contains(r#""content":"answer""#), answer);
            assert_eq!(body.contains("reasoning ended without"), !answer);
            let history = queue.history();
            let stats = &history.back().unwrap()["reasoning"];
            assert_eq!(stats["effort"], "high");
            assert_eq!(stats["tokens"], 1);
            assert_eq!(stats["output_tokens"], u32::from(answer));
            assert_eq!(stats["exhausted"], !answer);
            assert_eq!(stats["first_answer_ms"].is_number(), answer);
            assert!(stats["thinking_ms"].as_u64().unwrap() >= 12);
        }
    }
}

#[tokio::test]
async fn chat_usage_reports_reasoning_tokens() {
    for stream in [false, true] {
        let queue = Queue::new(1, 4096);
        tokio::spawn(queue.clone().run(ThinkingBackend(true, false)));
        let app = App {
            queue: queue.clone(),
            model: "test",
            adapter: &qwen::Qwen,
            engine: None, expert_cache: Default::default(),
        };
        let mut body = json!({
            "model":"test",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"lookup"}}],
            "stream":stream,
            "enable_thinking":true,
            "max_tokens":3
        });
        if stream {
            body["stream_options"] = json!({"include_usage": true});
        }
        let request = serde_json::from_value(body).unwrap();
        let response = generate::<true>(State(app), Ok(Json(request))).await;
        assert_eq!(response.status().as_u16(), 200);
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = std::str::from_utf8(&bytes).unwrap();
        let usage = if stream {
            let line = body
                .lines()
                .find(|line| line.contains("\"usage\""))
                .expect("stream usage chunk");
            serde_json::from_str::<Value>(line.strip_prefix("data: ").unwrap()).unwrap()["usage"]
                .clone()
        } else {
            serde_json::from_slice::<Value>(&bytes).unwrap()["usage"].clone()
        };
        let history_tokens = queue.history().back().unwrap()["reasoning"]["tokens"].clone();
        assert_eq!(history_tokens, 1);
        assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], history_tokens);
        assert_eq!(usage["completion_tokens"], 3);
    }
}

struct ImplicitCloseBackend {
    prior_reasoning: bool,
}

impl scheduler::Backend for ImplicitCloseBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut generated = 0u32;
        if self.prior_reasoning {
            generated += 1;
            job.record_token(b"checking script", tokio::time::Instant::now());
            job.emit(Event::Text("checking script".into())).await;
            tokio::time::sleep(Duration::from_millis(12)).await;
        }
        for frame in [
            "<tool_call>",
            "\n<function=lookup>\n<parameter=key>\ninitrd\n</parameter>\n</function>\n",
            "</tool_call>",
        ] {
            generated += 1;
            job.record_token(frame.as_bytes(), tokio::time::Instant::now());
            job.emit(Event::Text(frame.into())).await;
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 16,
            prompt: 32,
            generated,
            length: false,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test(start_paused = true)]
async fn tool_call_token_implicitly_closes_thinking_when_tools_enabled() {
    for stream in [false, true] {
        for prior_reasoning in [false, true] {
            for tools_enabled in [true, false] {
                let queue = Queue::new(1, 4096);
                tokio::spawn(queue.clone().run(ImplicitCloseBackend { prior_reasoning }));
                let app = App {
                    queue: queue.clone(),
                    model: qwen::MODEL,
                    adapter: &qwen::Qwen,
                    engine: None, expert_cache: Default::default(),
                };
                let request = serde_json::from_value(json!({
                    "model": "qwen4-35b-a3b-low",
                    "messages": [{"role": "user", "content": "Inspect initrd"}],
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    "tool_choice": if tools_enabled { "auto" } else { "none" },
                    "stream": stream,
                    "max_tokens": 32
                }))
                .unwrap();
                let response = generate::<true>(State(app), Ok(Json(request))).await;
                assert_eq!(
                    response.status().as_u16(),
                    if tools_enabled || stream { 200 } else { 502 }
                );
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                let body = std::str::from_utf8(&bytes).unwrap();
                let history = queue.history();
                let row = history.back().unwrap();
                let stats = &row["reasoning"];
                if tools_enabled {
                    assert_eq!(row["status"], "ok");
                    assert_eq!(row["calls"], 1);
                    assert!(body.contains(r#""finish_reason":"tool_calls""#));
                    assert!(
                        body.contains(r#"\"key\":\"initrd\""#)
                            || body.contains(r#"{"key":"initrd"}"#)
                    );
                    assert!(!body.contains("<tool_call>"));
                    assert_eq!(body.contains("checking script"), prior_reasoning);
                    assert_eq!(stats["tokens"], u32::from(prior_reasoning));
                    assert_eq!(stats["output_tokens"], 3);
                    assert_eq!(stats["exhausted"], false);
                    if prior_reasoning {
                        assert!(stats["thinking_ms"].as_u64().unwrap() >= 12);
                    } else {
                        assert_eq!(stats["thinking_ms"], 0);
                    }
                } else {
                    assert_eq!(row["status"], "error");
                    assert_eq!(row["calls"], 0);
                    assert!(body.contains("reasoning ended without"));
                    assert_eq!(stats["tokens"], 3 + u32::from(prior_reasoning));
                    assert_eq!(stats["output_tokens"], 0);
                }
            }
        }
    }
}

struct Scripted {
    attempts: u8,
    fail_again: bool,
}
impl scheduler::Backend for Scripted {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        self.attempts += 1;
        assert!(self.attempts <= 2);
        if self.attempts == 1 {
            assert!(!job.is_correction());
            job.emit(Event::Text("Checking.<tool_".into())).await;
            job.emit(Event::Text("call><function=loo".into())).await;
            assert!(!job.invalid_prefix());
            job.emit(Event::Text("z".into())).await;
            assert!(job.invalid_prefix());
        } else {
            assert!(job.is_correction());
            assert_eq!(job.limit, 17);
            assert!(decode_prompt_text(&job.input).contains("<function=lookup>"));
            if self.fail_again {
                job.emit(Event::Text("<parameter=unfinished>".to_owned()))
                    .await;
            } else {
                job.emit(Event::Text(
                    "<parameter=key>\nabc\n</parameter></function></tool_call>".into(),
                ))
                .await;
            }
        }
        job.timings(
            std::time::Duration::from_millis(10),
            std::time::Duration::from_millis(20),
            2,
        );
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 10,
            prompt: 20,
            generated: 3,
            length: false,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        panic!("no worker restart expected")
    }
}

#[tokio::test]
async fn correction_keeps_one_ticket_and_hides_invalid_output() {
    for stream in [false, true] {
        let queue = Queue::new(1, 4096);
        tokio::spawn(queue.clone().run(Scripted {
            attempts: 0,
            fail_again: false,
        }));
        let app = App {
            queue: queue.clone(),
            model: "test",
            adapter: &qwen::Qwen,
            engine: None, expert_cache: Default::default(),
        };
        let request=serde_json::from_value(json!({"model":"test","conversation_id":"chat-42","messages":[{"role":"user","content":"lookup abc"}],"tools":[{"type":"function","function":{"name":"lookup"}}],"stream":stream,"max_tokens":20})).unwrap();
        let response = generate::<true>(State(app.clone()), Ok(Json(request))).await;
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let Json(snapshot) = telemetry(State(app)).await;
        assert_eq!(snapshot["history"][0]["conversation_id"], "chat-42");
        let body = std::str::from_utf8(&bytes).unwrap();
        assert!(
            body.contains("Checking.")
                && body.contains("abc")
                && body.contains("\"finish_reason\":\"tool_calls\"")
        );
        assert!(!body.contains("looz") && !body.contains("<tool_"));
        let finish = if stream {
            body.lines()
                .find(|line| line.contains("\"finish_reason\":\"tool_calls\""))
                .unwrap()
                .strip_prefix("data: ")
                .unwrap()
        } else {
            body
        };
        let timings = &serde_json::from_str::<Value>(finish).unwrap()["timings"];
        assert_eq!(timings["prompt_per_second"], 1000.0);
        assert_eq!(timings["prompt_n"], 20);
        assert_eq!(timings["cache_n"], 10);
        assert_eq!(timings["predicted_per_second"], 100.0);
        assert_eq!(timings["predicted_n"], 4);
        assert!(timings["ttft_ms"].is_number());
        if !stream {
            let parsed = serde_json::from_slice::<Value>(&bytes).unwrap();
            assert_eq!(parsed["usage"]["prompt_tokens"], 20);
            assert_eq!(parsed["usage"]["prompt_tokens_details"]["cached_tokens"], 10);
            assert_eq!(parsed["usage"]["completion_tokens"], 6);
            assert_eq!(parsed["usage"]["completion_tokens_details"]["reasoning_tokens"], 0);
            assert_eq!(parsed["usage"]["total_tokens"], 26);
        }
        assert_eq!(queue.stats()["finished"], 1);
        assert_eq!(queue.stats()["prompt_tokens_total"], 20);
        assert_eq!(queue.stats()["cached_tokens_total"], 10);
        assert_eq!(queue.stats()["prefill_tokens_total"], 20);
        assert_eq!(queue.stats()["prefix_hits_total"], 1);
    }
}

#[tokio::test]
async fn failed_correction_is_terminal() {
    let q = Queue::new(1, 4096);
    let request=serde_json::from_value(json!({"model":"test","messages":[{"role":"user","content":"lookup"}],"tools":[{"type":"function","function":{"name":"lookup"}}],"max_tokens":20})).unwrap();
    let mut ticket = q
        .enqueue(
            qwen::Qwen.prepare(&request, true).unwrap(),
            &qwen::Qwen,
            None,
        )
        .unwrap();
    tokio::spawn(q.clone().run(Scripted {
        attempts: 0,
        fail_again: true,
    }));
    assert!(matches!(ticket.rx.recv().await,Some(Event::Text(t)) if t=="Checking."));
    assert!(matches!(ticket.rx.recv().await, Some(Event::Error(502, _))));
    assert!(ticket.rx.recv().await.is_none());
    assert_eq!(q.stats()["worker_restarts"], 0);
}

#[tokio::test]
async fn plain_chat_does_not_require_qwen_framing() {
    let queue = Queue::new(1, 64);
    tokio::spawn(queue.clone().run(worker::Mock(Duration::ZERO)));
    let app = App {
        queue,
        model: "plain",
        adapter: &model::PlainText,
        engine: None, expert_cache: Default::default(),
    };
    let request = serde_json::from_value(
        json!({"model":"plain","messages":[{"role":"user","content":"hi"}]}),
    )
    .unwrap();
    assert_eq!(
        model::PlainText.prepare(&request, true).unwrap().input,
        b"user: hi\nassistant:"
    );
    let response = generate::<true>(State(app), Ok(Json(request))).await;
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap()["choices"][0]["message"]["content"],
        "Mock response"
    );
}
fn spec(name: &str) -> model::ToolSpec {
    model::ToolSpec {
        name: name.into(),
        parameters: Value::Null,
    }
}

#[test]
fn reject_incomplete_writes_and_validate_structured_edits() {
    let mut write = spec("write");
    write.parameters = json!({"required":["path","content"],"additionalProperties":false,
            "properties":{"path":{"type":"string","minLength":1},"content":{"type":"string"}}});
    let mut edit = spec("edit");
    edit.parameters = json!({"required":["edits"],"properties":{"edits":{"type":"array","minItems":1,
            "items":{"type":"object","required":["oldText","newText"],"additionalProperties":false,
            "properties":{"oldText":{"type":"string"},"newText":{"type":"string"}}}}}});
    let tools = [write, edit];
    let parse = |raw: &str| qwen::Profile::FlashNext.parse_calls(raw, &tools, 1301, false);
    let call = |name: &str, args: Value| {
        format!(
            "<tool_call>{}</tool_call>",
            json!({"name":name,"arguments":args})
        )
    };
    assert!(
        parse("<tool_call><function=write><parameter=content>x</parameter></function></tool_call>")
            .is_err()
    );
    assert!(parse(&call("write", json!({"content":"x"}))).is_err());
    let write_ts = |text: &str| call("write", json!({"path":"test.ts","content":text}));
    for bad in ["<", "<\"", "<\n  readonly kind = \"flee\";"] {
        assert!(
            parse(&write_ts(&format!(
                "export class FleeProgram implements MotorProgram{bad}"
            )))
            .is_err()
        );
    }
    let valid = write_ts("export class FleeProgram implements MotorProgram<\"flee\"> {}");
    assert!(parse(&valid).is_ok());
    assert!(parse(&valid[..valid.len() - 15]).is_err());
    let edits = json!([{"oldText":"a","newText":"b"}]);
    let result = parse(&call("edit", json!({"edits":edits.to_string()})))
        .unwrap()
        .unwrap();
    let args: Value =
        serde_json::from_str(result[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["edits"], edits);
    for invalid in [
        json!([]),
        json!([{"oldText":"a"}]),
        json!([{"oldText":"a","newText":"b","reason":"x"}]),
        json!("[{"),
    ] {
        assert!(parse(&call("edit", json!({"edits":invalid}))).is_err());
    }
}

#[test]
fn native_arguments_preserve_code_and_follow_declared_types() {
    let request = serde_json::from_value(json!({
        "model":"test", "messages":[{"role":"user","content":"edit"}],
        "tools":[{"type":"function","function":{"name":"write","parameters":{"properties":{
            "code":{"type":"string"}, "count":{"type":"integer"}, "force":{"type":"boolean"},
            "options":{"type":"object"}, "lines":{"type":"array"}, "literal":{"type":"string"}
        }}}}]
    }))
    .unwrap();
    let code =
        "type X = Map<string, 'flee'>;\n// literal </parameter> here\n<parameter=x>25</parameter>";
    let call = format!(
        "<tool_call><function= write >\n<parameter= code >\n{code}\n</parameter>\
        <parameter=count>2</parameter><parameter=force>false</parameter>\
        <parameter=options>{{\"a\":1}}</parameter><parameter=lines>[1,2]</parameter>\
        <parameter=literal>true</parameter></function></tool_call>"
    );
    for profile in [qwen::Qwen, qwen::Profile::FlashNext] {
        let tools = profile.prepare(&request, true).unwrap().tools;
        let parse = |s: &str| profile.parse_calls(s, &tools, 1, false);
        let calls = parse(&call).unwrap().unwrap();
        let alternate = call.replace("<parameter=count>", "<parameter name=\"count\">");
        assert_eq!(parse(&alternate).unwrap().unwrap(), calls);
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(
            args,
            json!({"code":code,"count":2,"force":false,"options":{"a":1},"lines":[1,2],"literal":"true"})
        );
        assert!(parse(&call.replace(">2</parameter>", ">2.5</parameter>")).is_err());
        assert!(parse(&call.replace("literal>", "count>")).is_err());
        assert!(parse(&call.replace("</function>", "")).is_err());
    }
}

#[test]
fn stable_parallel_tool_history() {
    let mut request: model::Request = serde_json::from_value(json!({
        "model":"test","tools":[{"type":"function","function":{"name":"z"}},{"type":"function","function":{"name":"a"}}],
        "messages":[{"role":"user","content":"run"},{"role":"assistant","content":"","tool_calls":[
            {"id":"z","type":"function","function":{"name":"z","arguments":"{}"}},
            {"id":"a","type":"function","function":{"name":"a","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"z","content":"first"},
            {"role":"tool","tool_call_id":"a","content":"second"}]
    })).unwrap();
    for profile in [qwen::Qwen, qwen::Profile::FlashNext] {
        let before = profile.prepare(&request, true).unwrap().input;
        request.tools.as_mut().unwrap().reverse();
        request.messages.as_mut().unwrap().swap(2, 3);
        let after = profile.prepare(&request, true).unwrap().input;
        assert_eq!(before, after);
        assert!(
            before.windows(5).rposition(|w| w == b"first").unwrap()
                < before.windows(6).rposition(|w| w == b"second").unwrap()
        );
    }
}

#[test]
fn preserve_blank_lines() {
    for expected in ["\nhello\n", "hello", "  hi  ", "\n\n", ""] {
        for nl in ["\n", "\r\n"] {
            let text = format!(
                "<tool_call><function=write><parameter=text>{nl}{expected}{nl}</parameter></function></tool_call>"
            );
            let calls = qwen::Qwen
                .parse_calls(&text, &[spec("write")], 1, false)
                .unwrap()
                .unwrap();
            let args: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args["text"], expected);
        }
    }
}

#[test]
fn native_calls_after_prose() {
    let tag = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(qwen::Qwen.pending_call("Reading.<tool_"), Some((8, false)));
    let calls = qwen::Qwen
        .parse_calls(
            &format!("Reading.{tag}{tag}"),
            &[spec("read_file")],
            1,
            false,
        )
        .unwrap()
        .unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0]["function"]["arguments"],
        r#"{"path":"src/main.rs"}"#
    );
}

#[test]
fn tool_output_must_be_complete_and_declared() {
    let names = [spec("lookup")];
    let call = r#"<tool_call>{"name":"lookup","arguments":{"lake":"Alder"}}"#;
    let parse = |s: &str| qwen::Qwen.parse_calls(s, &names, 4, false);
    let calls = parse(&format!("<tool_call>{call}")).unwrap().unwrap();
    assert_eq!(calls[0]["function"]["arguments"], r#"{"lake":"Alder"}"#);
    assert_eq!(
        parse(&format!("{call}</tool_call>{call}</tool_call>"))
            .unwrap()
            .unwrap()
            .len(),
        2
    );
    assert!(parse(&call.replace("lookup", "unknown")).is_err());
    assert!(parse(&call[..call.len() - 1]).is_err());
    assert!(qwen::Qwen.parse_calls(call, &names, 4, true).is_err());
}

struct CrashOnce(bool);
impl scheduler::Backend for CrashOnce {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        if !self.0 {
            return Err(io::Error::other("test failure"));
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 0,
            prompt: 1,
            generated: 1,
            length: true,
        })
        .await;
        Ok(())
    }
    async fn recover(&mut self) -> io::Result<()> {
        tokio::time::sleep(Duration::from_secs(60)).await;
        self.0 = true;
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn crash_only_fails_active_job() {
    let q = Queue::new(3, 32);
    let mut first = q.submit(vec![1], 1).unwrap();
    let mut middle = q.submit(vec![2], 1).unwrap();
    let mut last = q.submit(vec![3], 1).unwrap();
    assert!(q.cancel(middle.id));
    assert!(matches!(middle.rx.recv().await, Some(Event::Error(409, _))));
    tokio::spawn(q.clone().run(CrashOnce(false)));
    assert!(matches!(first.rx.recv().await, Some(Event::Error(502, _))));
    assert!(!q.ready.load(Ordering::Relaxed));
    assert_eq!(q.status(last.id).unwrap()["position"], 1);
    assert!(matches!(last.rx.recv().await, Some(Event::Done { .. })));
    assert_eq!(q.stats()["worker_restarts"], 1);
}

#[test]
fn flash_next_tool_response_preserves_leading_indentation() {
    let request: model::Request = serde_json::from_value(json!({
        "model": "test",
        "messages": [
            {"role": "user", "content": "read file"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{\"path\":\"src/lib.ts\"}"}
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "\n    this.hash.query();\n    return true;\n"
            }
        ],
        "tools": [{"type": "function", "function": {"name": "read"}}]
    }))
    .unwrap();
    let prepared = qwen::Profile::FlashNext.prepare(&request, true).unwrap();
    let expected = "\n    this.hash.query();\n    return true;\n";
    assert!(
        decode_prompt_text(&prepared.input).contains(expected),
        "leading indentation on line 1 of FlashNext tool output must be preserved"
    );
}

#[test]
fn asm_handoff_preserves_whitespace_unicode_and_rejects_all_injected_mutations() {
    let edit_spec = model::ToolSpec {
        name: "edit".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {"type": "string"},
                            "newText": {"type": "string"}
                        },
                        "required": ["oldText", "newText"]
                    }
                }
            },
            "required": ["path", "edits"]
        }),
    };
    let write_spec = model::ToolSpec {
        name: "write".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["path", "content"]
        }),
    };
    let specs = [edit_spec, write_spec];

    // Valid native XML edit preserving tabs, CRLF, leading spaces, generics, and Unicode.
    let old_text = "\t  const note = \"flee → rear\"; // λ\r\n      if (a < b) {\r\n";
    let new_text = "\t  const note = \"flee — flank\"; // λ\r\n      if (a < b) {\r\n";
    let edits_json = json!([{"oldText": old_text, "newText": new_text}]).to_string();
    let xml = format!(
        "<tool_call>\n<function=edit>\n<parameter=path>\nsrc/sim/BattleSim.ts\n</parameter>\n<parameter=edits>\n{edits_json}\n</parameter>\n</function>\n</tool_call>"
    );
    let parsed = qwen::Profile::FlashNext
        .parse_calls(&xml, &specs, 77, false)
        .unwrap()
        .unwrap();
    let args: Value =
        serde_json::from_str(parsed[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["path"], "src/sim/BattleSim.ts");
    assert_eq!(args["edits"][0]["oldText"], old_text);
    assert_eq!(args["edits"][0]["newText"], new_text);

    // Valid JSON-wrapped call with stringified edits array is normalized into an array.
    let json_call = format!(
        "<tool_call>{}</tool_call>",
        json!({"name": "edit", "arguments": {"path": "src/sim/BattleSim.ts", "edits": edits_json}})
    );
    let parsed_json = qwen::Profile::FlashNext
        .parse_calls(&json_call, &specs, 78, false)
        .unwrap()
        .unwrap();
    let json_args: Value =
        serde_json::from_str(parsed_json[0]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert!(json_args["edits"].is_array());
    assert_eq!(json_args["edits"][0]["oldText"], old_text);

    // Mutation 1: truncated_generic_write
    let trunc_write = "<tool_call>\n<function=write>\n<parameter=path>\nsrc/Flee.ts\n</parameter>\n<parameter=content>\nexport class Flee implements MotorProgram<\"\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        qwen::Profile::FlashNext.parse_calls(trunc_write, &specs, 79, false),
        Err("incomplete TypeScript implements clause in write")
    );

    // Mutation 2: missing_required_arg
    let missing_path = "<tool_call>\n<function=write>\n<parameter=content>\nexport const x = 1;\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        qwen::Profile::FlashNext.parse_calls(missing_path, &specs, 80, false),
        Err("missing required tool argument")
    );

    // Mutation 3: duplicate_parameter
    let dup_param = "<tool_call>\n<function=write>\n<parameter=path>\na.ts\n</parameter>\n<parameter=path>\nb.ts\n</parameter>\n<parameter=content>\nx\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        qwen::Profile::FlashNext.parse_calls(dup_param, &specs, 81, false),
        Err("invalid or duplicate parameter")
    );

    // Fragmented streaming check: pending_call holds partial opening tag until complete.
    assert_eq!(
        qwen::Profile::FlashNext.pending_call("hi <tool_c"),
        Some((3, false))
    );
    assert_eq!(
        qwen::Profile::FlashNext.pending_call("hi <tool_call>"),
        Some((3, true))
    );
}

fn decode_prompt_text_frames(bytes: &[u8]) -> Vec<String> {
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let word = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if word == 0 {
            assert_eq!(pos, bytes.len());
            break;
        }
        if word & 0x8000_0000 != 0 {
            continue;
        }
        let len = word as usize;
        let end = pos + len;
        frames.push(std::str::from_utf8(&bytes[pos..end]).unwrap().to_owned());
        pos = end;
    }
    frames
}

fn decode_prompt_text(bytes: &[u8]) -> String {
    decode_prompt_text_frames(bytes).concat()
}

#[test]
fn flash_next_pretokenizes_incident_indent_and_generic_frames() {
    let sample = "{\n  applyMoraleShock(\n      if (x) {\n    return 1;\n}\nMotorProgram<\"flee\">\t  return\r\n";
    let request = serde_json::from_value(json!({
        "model": "test",
        "messages": [{"role": "user", "content": sample}]
    }))
    .unwrap();
    let prepared = qwen::Profile::FlashNext.prepare(&request, true).unwrap();
    let frames = decode_prompt_text_frames(&prepared.input);
    let contains_window = |expected: &[&str]| -> bool {
        frames
            .windows(expected.len())
            .any(|w| w.iter().map(String::as_str).eq(expected.iter().copied()))
    };
    assert!(
        contains_window(&["{\n", " ", " applyMoraleShock", "(\n"]),
        "2-space indent must split into ' ' + ' applyMoraleShock', got: {frames:?}"
    );
    assert!(
        contains_window(&["     ", " if", " ("]),
        "6-space indent must split into '     ' + ' if', got: {frames:?}"
    );
    assert!(
        contains_window(&[" {\n", "   ", " return", " ", "1", ";\n"]),
        "4-space indent must split into '   ' + ' return', got: {frames:?}"
    );
    assert!(
        contains_window(&["MotorProgram", "<\"", "flee", "\">", "\t ", " return"]),
        "generic quotes and tab-space indent must match Qwen split, got: {frames:?}"
    );
}
