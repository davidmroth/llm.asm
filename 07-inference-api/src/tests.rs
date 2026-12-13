use super::*;
use http_body_util::BodyExt;
use model::Adapter;

#[tokio::test(start_paused = true)]
async fn queue_heartbeats_and_disconnect() {
    let q = Queue::new(2, 128);
    let first = q.submit(vec![1], 1).unwrap();
    let request =
        serde_json::from_value(json!({"model":"mock","prompt":"hello","stream":true})).unwrap();
    let app = App {
        queue: q.clone(),
        model: "mock",
        adapter: &qwen::Qwen,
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

#[test]
fn preserve_blank_lines() {
    for expected in ["\nhello\n", "hello", "  hi  ", "\n\n", ""] {
        for nl in ["\n", "\r\n"] {
            let text = format!(
                "<tool_call><function=write><parameter=text>{nl}{expected}{nl}</parameter></function></tool_call>"
            );
            let calls = qwen::Qwen
                .parse_calls(&text, &["write".into()], 1, false)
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
            &["read_file".into()],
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
    let names = ["lookup".to_string()];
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
    async fn generate(&mut self, job: &scheduler::Job) -> io::Result<()> {
        if !self.0 {
            return Err(io::Error::other("test failure"));
        }
        job.emit(Event::Done {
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
