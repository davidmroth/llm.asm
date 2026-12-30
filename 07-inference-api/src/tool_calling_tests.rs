//! Tool-calling contracts for Flash Next: Pi-like schemas, wrap-up, and correction.

use super::*;
use http_body_util::BodyExt;
use model::Adapter;

const READ_PATH: &str = "src/game/units/UnitType.ts";
const BASH_COMMAND: &str = "python3 -c \"print('spawn')";
const WRAP_UP_CLOSE: u32 = 248069;

fn pi_tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "additionalProperties": false,
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"}
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "additionalProperties": false,
                    "properties": {
                        "command": {"type": "string", "minLength": 1},
                        "timeout": {"type": "integer"}
                    }
                }
            }
        }
    ])
}

fn pi_specs() -> Vec<model::ToolSpec> {
    let request = serde_json::from_value(json!({
        "model": "test",
        "messages": [{"role": "user", "content": "Inspect the unit file."}],
        "tools": pi_tools()
    }))
    .unwrap();
    qwen::Profile::FlashNext
        .prepare(&request, true)
        .unwrap()
        .tools
}

fn native_call(name: &str, params: &[(&str, &str)]) -> String {
    let mut xml = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in params {
        xml.push_str(&format!("<parameter={key}>\n{value}\n</parameter>\n"));
    }
    xml.push_str("</function>\n</tool_call>");
    xml
}

fn parsed_arguments(calls: &[Value]) -> Value {
    serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap()
}

fn decode_prompt_text(bytes: &[u8]) -> String {
    let mut text = String::new();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let word = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if word == 0 {
            break;
        }
        if word & 0x8000_0000 != 0 {
            continue;
        }
        let len = word as usize;
        text.push_str(std::str::from_utf8(&bytes[pos..pos + len]).unwrap());
        pos += len;
    }
    text
}

fn emit_forced_thinking_token(job: &mut scheduler::Job, token: u32) {
    if token == WRAP_UP_CLOSE {
        job.record_token(b"</think>", tokio::time::Instant::now());
    } else {
        job.record_token(b"wrap", tokio::time::Instant::now());
    }
}

async fn exhaust_thinking_with_wrap_up(job: &mut scheduler::Job, generated: &mut u32) {
    while *generated < job.limit {
        if let Some(forced) = job.forced_token(*generated, true) {
            *generated += 1;
            emit_forced_thinking_token(job, forced);
            let text = if forced == WRAP_UP_CLOSE {
                "</think>"
            } else {
                "wrap"
            };
            job.emit(Event::Text(text.into())).await;
            if forced == WRAP_UP_CLOSE {
                return;
            }
            continue;
        }
        *generated += 1;
        job.record_token(b"loop ", tokio::time::Instant::now());
        job.emit(Event::Text("loop ".into())).await;
    }
}

async fn finish_generation(job: &mut scheduler::Job, generated: u32, length: bool) {
    job.emit(Event::Done {
        timings: Default::default(),
        cached: 8,
        prompt: 16,
        generated,
        length,
    })
    .await;
}

fn flash_next_app(queue: std::sync::Arc<Queue>) -> App {
    App {
        queue,
        model: qwen::MODEL,
        adapter: &qwen::Profile::FlashNextQ4,
        engine: None,
        expert_cache: Default::default(),
    }
}

fn read_only_tools() -> Value {
    json!([pi_tools()[0].clone()])
}

fn tool_request(model: &str, tools: Value, max_tokens: u32) -> model::Request {
    serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": "Read the unit file, then run the spawn check."}],
        "tools": tools,
        "max_tokens": max_tokens
    }))
    .unwrap()
}

async fn response_json(response: axum::response::Response) -> (u16, Value) {
    let status = response.status().as_u16();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or(json!({}));
    (status, body)
}

#[test]
fn pi_read_and_bash_calls_keep_declared_arguments() {
    let tools = pi_specs();
    let parse = |raw: &str| qwen::Profile::FlashNext.parse_calls(raw, &tools, 3744, false);
    let read = native_call(
        "read",
        &[("path", READ_PATH), ("offset", "130"), ("limit", "20")],
    );
    let read_calls = parse(&read).unwrap().unwrap();
    assert_eq!(
        parsed_arguments(&read_calls),
        json!({"path": READ_PATH, "offset": 130, "limit": 20})
    );

    let bash = native_call("bash", &[("command", BASH_COMMAND), ("timeout", "15")]);
    let wrapped = format!("Considering the limited time by the user.\n{bash}");
    let bash_calls = parse(&wrapped).unwrap().unwrap();
    assert_eq!(
        parsed_arguments(&bash_calls),
        json!({"command": BASH_COMMAND, "timeout": 15})
    );
}

#[test]
fn pi_tools_reject_unexpected_mistyped_and_missing_arguments() {
    let tools = pi_specs();
    let parse = |raw: &str| qwen::Profile::FlashNext.parse_calls(raw, &tools, 3727, false);
    assert_eq!(
        parse(&native_call(
            "read",
            &[("path", READ_PATH), ("file", READ_PATH)]
        )),
        Err("unexpected tool argument")
    );
    assert_eq!(
        parse(&native_call(
            "read",
            &[("path", READ_PATH), ("offset", "\"130\"")]
        )),
        Err("incorrect tool argument type")
    );
    assert_eq!(
        parse(&native_call("read", &[("offset", "130")])),
        Err("missing required tool argument")
    );
    assert_eq!(
        parse(&native_call("shell", &[("command", "pwd")])),
        Err("undeclared function name")
    );
}

struct WrapUpThenBashBackend;

impl scheduler::Backend for WrapUpThenBashBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut generated = 0u32;
        exhaust_thinking_with_wrap_up(job, &mut generated).await;
        let call = native_call("bash", &[("command", BASH_COMMAND)]);
        generated += 1;
        job.record_token(call.as_bytes(), tokio::time::Instant::now());
        job.emit(Event::Text(call)).await;
        finish_generation(job, generated, false).await;
        Ok(())
    }

    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn wrap_up_then_pi_bash_call_keeps_the_quoted_command() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(WrapUpThenBashBackend));
    let request = tool_request("qwen3.8-flash-next-low", pi_tools(), 128);
    let response = generate::<true>(State(flash_next_app(queue.clone())), Ok(Json(request))).await;
    let (status, body) = response_json(response).await;
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let arguments: Value = serde_json::from_str(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(arguments["command"], BASH_COMMAND);
    let history = queue.history();
    let row = history.back().unwrap();
    assert_eq!(row["calls"], 1);
    assert_eq!(row["reasoning"]["exhausted"], true);
}

struct UnexpectedArgumentBackend {
    attempts: u8,
    fail_again: bool,
    wrap_up_first: bool,
}

impl scheduler::Backend for UnexpectedArgumentBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        self.attempts += 1;
        assert!(self.attempts <= 2);
        let mut generated = 0u32;
        if self.attempts == 1 {
            assert!(!job.is_correction());
            if self.wrap_up_first {
                exhaust_thinking_with_wrap_up(job, &mut generated).await;
            }
            let invalid = native_call("read", &[("path", READ_PATH), ("file", READ_PATH)]);
            generated += 1;
            job.record_token(invalid.as_bytes(), tokio::time::Instant::now());
            job.emit(Event::Text(invalid)).await;
        } else {
            assert!(job.is_correction());
            let prompt = decode_prompt_text(&job.input);
            assert!(prompt.contains("Tool format error: unexpected tool argument"));
            assert!(prompt.contains("<function=read>"));
            if self.fail_again {
                job.emit(Event::Text(
                    "<parameter=path>\nsrc/game/units/UnitType.ts\n</parameter>\n<parameter=file>\nsrc/game/units/UnitType.ts\n</parameter>\n</function>\n</tool_call>"
                        .into(),
                ))
                .await;
            } else {
                job.emit(Event::Text(
                    "<parameter=path>\nsrc/game/units/UnitType.ts\n</parameter>\n<parameter=offset>\n1\n</parameter>\n</function>\n</tool_call>"
                        .into(),
                ))
                .await;
            }
            generated = 3;
        }
        finish_generation(job, generated, false).await;
        Ok(())
    }

    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn unexpected_read_argument_is_corrected_once() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(UnexpectedArgumentBackend {
        attempts: 0,
        fail_again: false,
        wrap_up_first: false,
    }));
    let request = tool_request("qwen3.8-flash-next-none", read_only_tools(), 64);
    let response = generate::<true>(State(flash_next_app(queue.clone())), Ok(Json(request))).await;
    let (status, body) = response_json(response).await;
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let encoded = body.to_string();
    assert!(!encoded.contains("\"file\""));
    let arguments: Value = serde_json::from_str(
        body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(arguments["path"], READ_PATH);
    assert_eq!(arguments["offset"], 1);
    assert_eq!(queue.history().back().unwrap()["calls"], 1);
}

#[tokio::test]
async fn wrap_up_then_unexpected_argument_still_corrects_once() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(UnexpectedArgumentBackend {
        attempts: 0,
        fail_again: false,
        wrap_up_first: true,
    }));
    let request = tool_request("qwen3.8-flash-next-low", read_only_tools(), 128);
    let response = generate::<true>(State(flash_next_app(queue.clone())), Ok(Json(request))).await;
    let (status, body) = response_json(response).await;
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(queue.history().back().unwrap()["reasoning"]["exhausted"], true);
    assert_eq!(queue.history().back().unwrap()["calls"], 1);
}

#[tokio::test]
async fn failed_unexpected_argument_correction_returns_502() {
    let queue = Queue::new(1, 4096);
    tokio::spawn(queue.clone().run(UnexpectedArgumentBackend {
        attempts: 0,
        fail_again: true,
        wrap_up_first: true,
    }));
    let request = tool_request("qwen3.8-flash-next-low", read_only_tools(), 128);
    let response = generate::<true>(State(flash_next_app(queue.clone())), Ok(Json(request))).await;
    let (status, body) = response_json(response).await;
    assert_eq!(status, 502);
    assert_eq!(body["error"]["message"], "unexpected tool argument");
    assert_eq!(queue.history().back().unwrap()["status"], "error");
    assert_eq!(queue.history().back().unwrap()["calls"], 0);
}

struct WrapUpVisibleStallBackend;

impl scheduler::Backend for WrapUpVisibleStallBackend {
    async fn generate(&mut self, job: &mut scheduler::Job) -> io::Result<()> {
        let mut generated = 0u32;
        exhaust_thinking_with_wrap_up(job, &mut generated).await;
        while generated < job.limit {
            generated += 1;
            job.record_token(b"RangedVolley ", tokio::time::Instant::now());
            job.emit(Event::Text("RangedVolley ".into())).await;
        }
        finish_generation(job, generated, true).await;
        Ok(())
    }

    async fn recover(&mut self) -> io::Result<()> {
        panic!("unexpected restart")
    }
}

#[tokio::test]
async fn wrap_up_visible_length_stall_is_not_a_finished_tool_turn() {
    for stream in [false, true] {
        let queue = Queue::new(1, 4096);
        tokio::spawn(queue.clone().run(WrapUpVisibleStallBackend));
        let mut request = tool_request("qwen3.8-flash-next-low", pi_tools(), 128);
        request.stream = stream;
        let response = generate::<true>(State(flash_next_app(queue.clone())), Ok(Json(request))).await;
        let status = response.status().as_u16();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let body = String::from_utf8_lossy(&bytes);
        let calls = queue.history().back().unwrap()["calls"].as_u64().unwrap_or(0);
        assert_eq!(calls, 0);
        assert!(
            body.contains("generation ended without a tool call"),
            "wrap-up then visible text to the length cap with no tool call is a failed tool turn; stream={stream} status={status} body={body}"
        );
        assert!(
            !body.contains("\"finish_reason\":\"length\"") && !body.contains("\"finish_reason\":\"stop\""),
            "a failed tool turn must not be returned as a finished reply; stream={stream} body={body}"
        );
        if stream {
            assert_eq!(status, 200);
        } else {
            assert_eq!(status, 502);
            let parsed: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                parsed["error"]["message"],
                "generation ended without a tool call"
            );
            assert!(parsed.get("choices").is_none());
        }
    }
}

fn outcome_and_todos_tools() -> Vec<crate::model::ToolSpec> {
    vec![
        crate::model::ToolSpec {
            name: "report_turn_outcome".into(),
            parameters: json!({
                "type": "object",
                "required": ["success", "summary"],
                "additionalProperties": false,
                "properties": {
                    "success": { "type": "boolean" },
                    "summary": { "type": "string" },
                    "evidence": { "type": "string" },
                    "reason": { "type": "string" }
                }
            }),
        },
        crate::model::ToolSpec {
            name: "update_conversation_todos".into(),
            parameters: json!({
                "type": "object",
                "required": ["items"],
                "additionalProperties": false,
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["id", "title"],
                            "additionalProperties": false,
                            "properties": {
                                "id": { "type": "string" },
                                "title": { "type": "string" }
                            }
                        }
                    }
                }
            }),
        },
    ]
}

fn decoded_correction_text(input: &[u8]) -> String {
    let mut out = String::new();
    let mut offset = 0usize;
    while offset + 4 <= input.len() {
        let len = u32::from_le_bytes(input[offset..offset + 4].try_into().unwrap());
        offset += 4;
        if len == 0 {
            break;
        }
        if len & 0x8000_0000 != 0 {
            continue;
        }
        let n = len as usize;
        out.push_str(&String::from_utf8_lossy(&input[offset..offset + n]));
        offset += n;
    }
    out
}

#[test]
fn correction_names_unexpected_argument_tool_and_allowed_parameters() {
    let adapter = crate::qwen::Profile::FlashNext;
    let tools = outcome_and_todos_tools();
    let bad = "<tool_call>\n<function=report_turn_outcome>\n<parameter=success>\ntrue\n</parameter>\n<parameter=summary>\ndone\n</parameter>\n<parameter=composerId>\n01a2a420\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        adapter.parse_calls(bad, &tools, 1, false),
        Err("unexpected tool argument")
    );
    let mut input = vec![0u8; 4];
    let prefix = adapter
        .correction_for_output(&mut input, &tools, "unexpected tool argument", bad)
        .unwrap();
    assert_eq!(prefix, "<tool_call>\n<function=");
    let text = decoded_correction_text(&input);
    assert!(text.contains("unexpected tool argument 'composerId' on 'report_turn_outcome'"), "got: {text}");
    assert!(text.contains("allowed: evidence, reason, success, summary"), "got: {text}");
    assert!(text.contains("required: success, summary"), "got: {text}");
}

#[test]
fn correction_names_nested_unexpected_argument_path() {
    let adapter = crate::qwen::Profile::FlashNext;
    let tools = outcome_and_todos_tools();
    let bad = "<tool_call>\n<function=update_conversation_todos>\n<parameter=items>\n[{\"id\":\"1\",\"title\":\"ok\",\"parameter_0\":\"bad\"}]\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        adapter.parse_calls(bad, &tools, 1, false),
        Err("unexpected tool argument")
    );
    let mut input = vec![0u8; 4];
    adapter
        .correction_for_output(&mut input, &tools, "unexpected tool argument", bad)
        .unwrap();
    let text = decoded_correction_text(&input);
    assert!(text.contains("items[0].parameter_0"), "got: {text}");
    assert!(text.contains("update_conversation_todos"), "got: {text}");
    assert!(text.contains("allowed: id, title"), "got: {text}");
}

#[test]
fn correction_names_invalid_typed_argument_details() {
    let adapter = crate::qwen::Profile::FlashNext;
    let tools = outcome_and_todos_tools();
    let bad = "<tool_call>\n<function=report_turn_outcome>\n<parameter=success>\nyes\n</parameter>\n<parameter=summary>\ndone\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        adapter.parse_calls(bad, &tools, 1, false),
        Err("invalid typed tool argument")
    );
    let mut input = vec![0u8; 4];
    adapter
        .correction_for_output(&mut input, &tools, "invalid typed tool argument", bad)
        .unwrap();
    let text = decoded_correction_text(&input);
    assert!(
        text.contains("invalid typed tool argument 'success' on 'report_turn_outcome' (expected boolean)"),
        "got: {text}"
    );
}
