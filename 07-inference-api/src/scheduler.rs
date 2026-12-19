use crate::model::TokenKind;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::sync::{Notify, mpsc};
use tokio::time::Instant;

pub enum Event {
    Reasoning(String),
    Text(String),
    Calls(Vec<serde_json::Value>),
    Done {
        cached: u32,
        prompt: u32,
        generated: u32,
        length: bool,
        timings: serde_json::Value,
    },
    Error(u16, &'static str),
}

pub struct Job {
    pub sampling: Option<crate::model::Sampling>,
    adapter: &'static dyn crate::model::Adapter,
    conversation_id: Option<String>,
    thinking: Option<bool>,
    close_thinking_token: Option<u32>,
    had_reasoning: bool,
    answered: bool,
    pub anchor_reports: Vec<crate::anchors::Report>,
    telemetry: Telemetry,
    pub input: Vec<u8>,
    pub images: Vec<image::RgbImage>,
    queued_bytes: usize,
    pub limit: u32,
    tx: mpsc::Sender<Event>,
    tools: Option<ToolOutput>,
    entry: Entry,
}

#[derive(Default)]
struct Telemetry {
    effort: Option<crate::model::Effort>,
    budget: u32,
    reasoning_tokens: u32,
    output_tokens: u32,
    thinking_since: Option<Instant>,
    thinking_time: Duration,
    exhausted: bool,
    answer_ms: Option<u64>,
    prefill_us: u64,
    decode_us: u64,
    decode_tokens: u32,
    complete: bool,
    tool_error: bool,
    prompt: u32,
    cached: u32,
    prefill: u32,
    generated: u32,
    first_ms: Option<u64>,
    failed: bool,
    calls: u64,
}

impl Telemetry {
    fn timings(&self) -> serde_json::Value {
        let prompt = self.prefill;
        let rate = |n: u32, us: u64| (us > 0).then(|| n as f64 * 1e6 / us as f64);
        serde_json::json!({
            "cache_n": self.cached,
            "prompt_n": prompt,
            "prompt_ms": self.prefill_us as f64 / 1000.0,
            "prompt_per_second": rate(prompt, self.prefill_us),
            "predicted_n": self.decode_tokens,
            "predicted_ms": self.decode_us as f64 / 1000.0,
            "predicted_per_second": rate(self.decode_tokens, self.decode_us),
            "ttft_ms": self.first_ms,
        })
    }
}

struct ToolOutput {
    specs: Vec<crate::model::ToolSpec>,
    trace: Option<ToolTrace>,
    buffer: String,
    in_call: bool,
    previous: Option<(u32, u32)>,
}

struct TracePass {
    retry: bool,
    framed_input: Vec<u8>,
    token_ids: Vec<u32>,
    raw_bytes: Vec<u8>,
}

struct ToolTrace {
    dir: std::path::PathBuf,
    raw: Vec<u8>,
    current_framed_input: Vec<u8>,
    current_token_ids: Vec<u32>,
    passes: Vec<TracePass>,
}

impl ToolTrace {
    fn configured(conversation: Option<&str>) -> Option<Self> {
        if conversation? != std::env::var("ASM_TRACE_CONVERSATION").ok()? {
            return None;
        }
        Some(Self {
            dir: std::env::var_os("ASM_TOOL_TRACE_DIR")?.into(),
            raw: Vec::new(),
            current_framed_input: Vec::new(),
            current_token_ids: Vec::new(),
            passes: Vec::new(),
        })
    }

    fn finish_pass(&mut self, retry: bool) {
        if self.current_framed_input.is_empty()
            && self.current_token_ids.is_empty()
            && self.raw.is_empty()
        {
            return;
        }
        self.passes.push(TracePass {
            retry,
            framed_input: std::mem::take(&mut self.current_framed_input),
            token_ids: std::mem::take(&mut self.current_token_ids),
            raw_bytes: std::mem::take(&mut self.raw),
        });
    }

    fn save(
        &mut self,
        id: u64,
        retry: bool,
        buffer: &str,
        generated: u32,
        length: bool,
        result: &Result<Option<Vec<serde_json::Value>>, &'static str>,
    ) -> std::io::Result<()> {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let raw = std::mem::take(&mut self.raw);
        let framed_input = std::mem::take(&mut self.current_framed_input);
        let token_ids = std::mem::take(&mut self.current_token_ids);
        let mut passes_json: Vec<serde_json::Value> = self
            .passes
            .drain(..)
            .enumerate()
            .map(|(index, pass)| {
                serde_json::json!({
                    "pass_index": index,
                    "retry": pass.retry,
                    "framed_input_base64": STANDARD.encode(pass.framed_input),
                    "token_ids": pass.token_ids,
                    "worker_bytes_base64": STANDARD.encode(pass.raw_bytes),
                })
            })
            .collect();
        passes_json.push(serde_json::json!({
            "pass_index": passes_json.len(),
            "retry": retry,
            "framed_input_base64": STANDARD.encode(&framed_input),
            "token_ids": &token_ids,
            "worker_bytes_base64": STANDARD.encode(&raw),
        }));
        let mut file = tempfile::Builder::new()
            .prefix(&format!("tool-{id}-"))
            .tempfile_in(&self.dir)?;
        serde_json::to_writer(
            &mut file,
            &serde_json::json!({
                "request_id": id, "retry": retry, "generated": generated, "length": length,
                "framed_input_base64": STANDARD.encode(framed_input),
                "token_ids": token_ids,
                "worker_bytes_base64": STANDARD.encode(raw),
                "passes": passes_json,
                "parser_input": buffer,
                "tool_calls": result.as_ref().ok().and_then(|v| v.as_ref()),
                "error": result.as_ref().err()
            }),
        )?;
        file.keep()?;
        Ok(())
    }
}

#[test]
fn trace_separates_worker_bytes_from_retry_prefix() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let raw = b"<parameter=content>MotorProgram<\"flee\"></parameter></function>";
    let framed = b"\x01\x00\x00\x80\x00\x00\x00\x00";
    let mut trace = ToolTrace {
        dir: dir.path().to_owned(),
        raw: raw.to_vec(),
        current_framed_input: framed.to_vec(),
        current_token_ids: vec![101, 202, 303],
        passes: vec![TracePass {
            retry: false,
            framed_input: b"pass0".to_vec(),
            token_ids: vec![11, 22],
            raw_bytes: b"bad".to_vec(),
        }],
    };
    let input = format!(
        "<tool_call><function=write>{}",
        std::str::from_utf8(raw).unwrap()
    );
    trace
        .save(
            1301,
            true,
            &input,
            171,
            false,
            &Err("missing required tool argument"),
        )
        .unwrap();
    let file = dir.path().read_dir().unwrap().next().unwrap().unwrap();
    assert_eq!(file.metadata().unwrap().permissions().mode() & 0o077, 0);
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(file.path()).unwrap()).unwrap();
    assert_eq!(
        STANDARD
            .decode(record["worker_bytes_base64"].as_str().unwrap())
            .unwrap(),
        raw
    );
    assert_eq!(
        STANDARD
            .decode(record["framed_input_base64"].as_str().unwrap())
            .unwrap(),
        framed
    );
    assert_eq!(record["token_ids"], serde_json::json!([101, 202, 303]));
    assert_eq!(record["passes"].as_array().unwrap().len(), 2);
    assert_eq!(record["passes"][0]["token_ids"], serde_json::json!([11, 22]));
    assert_eq!(record["passes"][1]["retry"], true);
    assert_eq!(record["parser_input"], input);
    assert_eq!(record["error"], "missing required tool argument");
    assert!(record["tool_calls"].is_null());
    assert!(trace.raw.is_empty());
    assert!(trace.current_token_ids.is_empty());
    assert!(trace.current_framed_input.is_empty());
    assert!(trace.passes.is_empty());
}

#[test]
fn trace_is_strictly_opt_in() {
    assert!(ToolTrace::configured(None).is_none());
    assert!(ToolTrace::configured(Some("unmatched-conversation")).is_none());
}

impl Job {
    pub fn record_token(&mut self, bytes: &[u8], now: Instant) -> TokenKind {
        let kind = self.adapter.classify_token(bytes);
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
            && (tools.in_call || kind == TokenKind::ToolCallStart || !trace.raw.is_empty())
        {
            trace.raw.extend_from_slice(bytes);
        }
        if self.tools.as_ref().is_some_and(|tools| tools.in_call) {
            self.telemetry.output_tokens += 1;
            return TokenKind::Text;
        }
        let Some(active) = self.thinking else {
            return kind;
        };
        let t = &mut self.telemetry;
        match kind {
            TokenKind::ThinkEnd => {
                if let Some(start) = t.thinking_since.take() {
                    t.thinking_time += now.duration_since(start);
                }
            }
            TokenKind::ToolCallStart if active && self.tools.is_some() => {
                if let Some(start) = t.thinking_since.take() {
                    t.thinking_time += now.duration_since(start);
                }
                t.output_tokens += 1;
            }
            TokenKind::ThinkStart => {
                t.thinking_since.get_or_insert(now);
            }
            _ if active => {
                t.thinking_since.get_or_insert(now);
                t.reasoning_tokens += 1;
            }
            _ => {
                t.output_tokens += 1;
            }
        }
        kind
    }
    pub fn forced_token(&mut self, generated: u32, utf8_complete: bool) -> Option<u32> {
        if self.thinking != Some(true)
            || self.telemetry.reasoning_tokens < self.telemetry.budget
            || generated >= self.limit
        {
            return None;
        }
        if !utf8_complete && generated + 2 < self.limit {
            return None;
        }
        let token = self.close_thinking_token.take()?;
        self.telemetry.exhausted = true;
        Some(token)
    }
    pub fn timings(&mut self, prefill: Duration, decode: Duration, decode_tokens: u32) {
        self.telemetry.prefill_us += prefill.as_micros() as u64;
        self.telemetry.decode_us += decode.as_micros() as u64;
        self.telemetry.decode_tokens += decode_tokens;
    }
    pub fn invalid_prefix(&self) -> bool {
        self.tools.as_ref().is_some_and(|tools| {
            tools.in_call && self.adapter.invalid_prefix(&tools.buffer, &tools.specs)
        })
    }
    pub fn has_tool_trace(&self) -> bool {
        self.tools
            .as_ref()
            .is_some_and(|tools| tools.trace.is_some())
    }
    pub fn record_current_trace_input(&mut self) {
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.current_framed_input = self.input.clone();
            trace.current_token_ids.clear();
        }
    }
    pub fn record_trace_token_id(&mut self, token_id: u32) {
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.current_token_ids.push(token_id);
        }
    }
    pub fn is_correction(&self) -> bool {
        self.tools
            .as_ref()
            .is_some_and(|tools| tools.previous.is_some())
    }
    pub fn cancelled(&self) -> bool {
        self.tx.is_closed() || self.entry.cancelled.load(Ordering::Relaxed)
    }

    pub async fn emit(&mut self, event: Event) -> bool {
        // The worker emits one vocabulary entry per frame, not arbitrary text chunks.
        let tools_enabled = self.tools.is_some();
        if !self.tools.as_ref().is_some_and(|tools| tools.in_call)
            && let (Some(active), Event::Text(text)) = (&mut self.thinking, &event)
        {
            match self.adapter.classify_token(text.as_bytes()) {
                TokenKind::ThinkStart => {
                    *active = true;
                    self.had_reasoning = true;
                    return true;
                }
                TokenKind::ThinkEnd => {
                    *active = false;
                    self.had_reasoning = true;
                    return true;
                }
                TokenKind::ToolCallStart if *active && tools_enabled => {
                    *active = false;
                    self.had_reasoning = true;
                }
                _ if *active => return self.send(Event::Reasoning(text.clone())).await,
                _ => {}
            }
        }
        if let Event::Done {
            prompt,
            cached,
            generated,
            length,
            ..
        } = &event
        {
            self.telemetry.exhausted |= *length && self.thinking == Some(true);
            if let Some(start) = self.telemetry.thinking_since.take() {
                self.telemetry.thinking_time += start.elapsed();
            }
            if !self.is_correction() {
                self.telemetry.prompt = *prompt;
                self.telemetry.cached = *cached;
            }
            self.telemetry.prefill += prompt.saturating_sub(*cached);
            self.telemetry.generated += *generated;
        }
        let Some(tools) = &mut self.tools else {
            return self.send(event).await;
        };
        match event {
            Event::Text(text) => {
                tools.buffer.push_str(&text);
                if tools.in_call {
                    return true;
                }
                let end = match self.adapter.pending_call(&tools.buffer) {
                    Some((start, complete)) => {
                        tools.in_call = complete;
                        start
                    }
                    None => tools.buffer.len(),
                };
                if end == 0 {
                    return true;
                }
                let text = tools.buffer.drain(..end).collect();
                self.send(Event::Text(text)).await
            }
            Event::Done {
                timings,
                prompt,
                generated,
                length,
                ..
            } => {
                let _ = tools.previous;
                let parsed =
                    self.adapter
                        .parse_calls(&tools.buffer, &tools.specs, self.entry.id, length);
                if (tools.in_call || parsed.is_err())
                    && let Some(trace) = &mut tools.trace
                    && let Err(error) = trace.save(
                        self.entry.id,
                        tools.previous.is_some(),
                        &tools.buffer,
                        generated,
                        length,
                        &parsed,
                    )
                {
                    eprintln!("request={} tool trace failed: {error}", self.entry.id);
                }
                let output = match parsed {
                    Ok(Some(calls)) => Some(Event::Calls(calls)),
                    Ok(None) if tools.previous.is_some() => {
                        self.telemetry.tool_error = true;
                        return self.send(Event::Error(502, "incomplete tool call")).await;
                    }
                    Ok(None) if !tools.buffer.is_empty() => {
                        Some(Event::Text(std::mem::take(&mut tools.buffer)))
                    }
                    Ok(None) => None,
                    Err(reason) => {
                        if !length
                            && tools.previous.is_none()
                            && generated < self.limit
                            && let Some(prefix) =
                                self.adapter
                                    .correction(&mut self.input, &tools.specs, reason)
                        {
                            if let Some(trace) = &mut tools.trace {
                                trace.finish_pass(false);
                            }
                            tools.buffer = prefix;
                            tools.in_call = true;
                            tools.previous = Some((prompt, generated));
                            self.limit -= generated;
                            return true;
                        }
                        self.telemetry.tool_error = true;
                        return self.send(Event::Error(502, reason)).await;
                    }
                };
                if let Some(output) = output
                    && !self.send(output).await
                {
                    return false;
                }
                self.send(Event::Done {
                    timings,
                    cached: self.telemetry.cached,
                    prompt: self.telemetry.prompt,
                    generated: self.telemetry.generated,
                    length,
                })
                .await
            }
            Event::Reasoning(_) | Event::Error(..) => self.send(event).await,
            Event::Calls(_) => self.send(Event::Error(502, "unexpected tool event")).await,
        }
    }

    async fn send(&mut self, mut event: Event) -> bool {
        if matches!(event, Event::Done { .. })
            && (self.had_reasoning || self.thinking.is_some())
            && !self.answered
        {
            event = Event::Error(
                502,
                if self.had_reasoning || self.thinking == Some(true) {
                    "reasoning ended without an answer or tool call"
                } else {
                    "generation ended without an answer or tool call"
                },
            );
        }
        match &mut event {
            Event::Reasoning(_) => self.had_reasoning = true,
            Event::Text(_) | Event::Calls(_) => {
                self.answered |= !matches!(&event, Event::Text(s) if s.trim().is_empty());
                if self.answered {
                    self.telemetry
                        .answer_ms
                        .get_or_insert_with(|| self.entry.queued.elapsed().as_millis() as u64);
                }
                self.telemetry
                    .first_ms
                    .get_or_insert_with(|| self.entry.queued.elapsed().as_millis() as u64);
                if let Event::Calls(calls) = &event {
                    self.telemetry.calls += calls.len() as u64;
                }
            }
            Event::Error(..) => self.telemetry.failed = true,
            Event::Done { timings, .. } => {
                self.telemetry.complete = true;
                *timings = self.telemetry.timings();
            }
        }
        // Limit stalled output, not time waiting for the GPU.
        self.tx
            .send_timeout(event, Duration::from_secs(30))
            .await
            .is_ok()
    }
}

pub trait Backend: Send + 'static {
    fn exited(&mut self) -> impl Future<Output = std::io::Error> + Send {
        std::future::pending()
    }
    fn generate(&mut self, job: &mut Job) -> impl Future<Output = std::io::Result<()>> + Send;
    fn recover(&mut self) -> impl Future<Output = std::io::Result<()>> + Send;
}

#[derive(Clone)]
struct Entry {
    id: u64,
    queued: Instant,
    cancelled: Arc<AtomicBool>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct State {
    #[serde(skip)]
    db: Option<rusqlite::Connection>,
    comparison: Option<crate::anchors::Comparison>,
    history: VecDeque<serde_json::Value>,
    tool_errors: u64,
    tool_batches: u64,
    prompt: u64,
    cached: u64,
    generated: u64,
    hits: u64,
    errors: u64,
    queue_ms: u64,
    worker_ms: u64,
    prefill_us: u64,
    decode_us: u64,
    first_ms: u64,
    first_count: u64,
    calls: u64,
    corrections: u64,
    client_errors: u64,
    #[serde(skip)]
    pending: VecDeque<Job>,
    #[serde(skip)]
    bytes: usize,
    #[serde(skip)]
    active: Option<Entry>,
    next: u64,
    finished: u64,
    succeeded: u64,
    interrupted: u64,
    cancelled: u64,
    restarts: u64,
    #[serde(default)]
    extra_prefill: u64,
}

impl State {
    fn save(&self) {
        if let Some(db) = &self.db {
            let result = serde_json::to_string(self)
                .map_err(std::io::Error::other)
                .and_then(|snapshot| {
                    db.execute(
                        "INSERT OR REPLACE INTO dashboard VALUES (1, ?1)",
                        [snapshot],
                    )
                    .map_err(std::io::Error::other)
                });
            if let Err(err) = result {
                eprintln!("dashboard persistence failed: {err}");
            }
        }
    }
}

pub struct Queue {
    state: Mutex<State>,
    wake: Notify,
    pub ready: AtomicBool,
    capacity: usize,
    memory: usize,
}

pub struct Ticket {
    pub id: u64,
    pub rx: mpsc::Receiver<Event>,
    queue: Arc<Queue>,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.queue.cancel(self.id);
    }
}

impl Queue {
    pub fn open(
        capacity: usize,
        memory: usize,
        path: &std::path::Path,
    ) -> std::io::Result<Arc<Self>> {
        use rusqlite::OptionalExtension;
        use std::io::Error;
        let db = rusqlite::Connection::open(path).map_err(Error::other)?;
        db.execute(
            "CREATE TABLE IF NOT EXISTS dashboard (id INTEGER PRIMARY KEY CHECK(id=1), snapshot TEXT NOT NULL)",
            [],
        ).map_err(Error::other)?;
        let snapshot: Option<String> = db
            .query_row("SELECT snapshot FROM dashboard WHERE id=1", [], |row| {
                row.get(0)
            })
            .optional()
            .map_err(Error::other)?;
        let mut state: State = snapshot
            .as_deref()
            .map(serde_json::from_str)
            .transpose()?
            .unwrap_or_default();
        state.db = Some(db);
        let queue = Self::new(capacity, memory);
        *queue.state.lock().unwrap() = state;
        Ok(queue)
    }

    pub fn new(capacity: usize, memory: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::default(),
            wake: Notify::new(),
            ready: AtomicBool::new(true),
            capacity,
            memory,
        })
    }

    #[cfg(test)]
    pub fn submit(self: &Arc<Self>, input: Vec<u8>, limit: u32) -> Option<Ticket> {
        self.enqueue(
            crate::model::Prepared {
                sampling: None,
                images: vec![],
                thinking: None,
                input,
                limit,
                tools: vec![],
            },
            &crate::model::PlainText,
            None,
        )
    }

    pub fn enqueue(
        self: &Arc<Self>,
        prepared: crate::model::Prepared,
        adapter: &'static dyn crate::model::Adapter,
        conversation_id: Option<String>,
    ) -> Option<Ticket> {
        let crate::model::Prepared {
            sampling,
            images,
            thinking,
            input,
            limit,
            tools: specs,
        } = prepared;
        let mut s = self.state.lock().unwrap();
        let queued_bytes =
            input.capacity() + images.iter().map(|i| i.as_raw().capacity()).sum::<usize>();
        if s.pending.len() >= self.capacity || queued_bytes > self.memory - s.bytes {
            return None;
        }
        s.next += 1;
        let id = s.next;
        let (tx, rx) = mpsc::channel(256);
        let entry = Entry {
            id,
            queued: Instant::now(),
            cancelled: Arc::default(),
        };
        let budget = thinking.map_or(0, |effort| effort.reasoning_budget(limit));
        let close_thinking_token = thinking
            .filter(|&effort| effort != crate::model::Effort::Off && limit >= 3)
            .and_then(|_| adapter.close_thinking_token());
        s.bytes += queued_bytes;
        s.pending.push_back(Job {
            sampling,
            adapter,
            images,
            queued_bytes,
            tools: (!specs.is_empty()).then(|| ToolOutput {
                specs,
                trace: ToolTrace::configured(conversation_id.as_deref()),
                buffer: String::new(),
                in_call: false,
                previous: None,
            }),
            conversation_id,
            thinking: thinking.map(|e| e != crate::model::Effort::Off),
            close_thinking_token,
            had_reasoning: false,
            answered: false,
            telemetry: Telemetry {
                effort: thinking,
                budget,
                ..Telemetry::default()
            },
            anchor_reports: Vec::new(),
            input,
            limit,
            tx,
            entry,
        });
        self.wake.notify_one();
        Some(Ticket {
            id,
            rx,
            queue: self.clone(),
        })
    }

    pub fn cancel(&self, id: u64) -> bool {
        let mut s = self.state.lock().unwrap();
        if let Some(i) = s.pending.iter().position(|j| j.entry.id == id) {
            let job = s.pending.remove(i).unwrap();
            s.bytes -= job.queued_bytes;
            let _ = job.tx.try_send(Event::Error(409, "request cancelled"));
        } else if let Some(a) = s.active.as_ref().filter(|a| a.id == id) {
            if a.cancelled.swap(true, Ordering::Relaxed) {
                return false;
            }
        } else {
            return false;
        }
        s.cancelled += 1;
        s.save();
        true
    }

    pub fn status(&self, id: u64) -> Option<serde_json::Value> {
        let s = self.state.lock().unwrap();
        if let Some(a) = s.active.as_ref().filter(|a| a.id == id) {
            return Some(
                serde_json::json!({"id":id, "status":if a.cancelled.load(Ordering::Relaxed) {"cancelling"} else {"running"}}),
            );
        }
        s.pending
            .iter()
            .position(|j| j.entry.id == id)
            .map(|i| serde_json::json!({"id":id,"status":"queued","position":i+1}))
    }

    pub fn client_error(&self) {
        let mut s = self.state.lock().unwrap();
        s.client_errors += 1;
        s.save();
    }

    pub fn history(&self) -> VecDeque<serde_json::Value> {
        self.state.lock().unwrap().history.clone()
    }

    pub fn comparison(&self) -> Option<crate::anchors::Comparison> {
        self.state.lock().unwrap().comparison.clone()
    }

    pub fn stats(&self) -> serde_json::Value {
        let s = self.state.lock().unwrap();
        serde_json::json!({
            "pending":s.pending.len(), "queued_bytes":s.bytes, "busy":s.active.is_some(),
            "oldest_wait_seconds":s.pending.front().map_or(0, |j| j.entry.queued.elapsed().as_secs()),
            "finished":s.finished, "succeeded_total":s.succeeded,
            "interrupted_total":s.interrupted, "cancelled":s.cancelled, "worker_restarts":s.restarts,
            "prompt_tokens_total":s.prompt,"cached_tokens_total":s.cached,
            "prefill_tokens_total":s.prompt.saturating_sub(s.cached)+s.extra_prefill,"generated_tokens_total":s.generated,
            "prefix_hits_total":s.hits,"failed_total":s.errors,"http_4xx_total":s.client_errors,
            "queue_ms_total":s.queue_ms,"worker_ms_total":s.worker_ms,
            "prefill_us_total":s.prefill_us,"decode_us_total":s.decode_us,
            "first_output_ms_sum":s.first_ms,"first_output_ms_count":s.first_count,
            "tool_calls_total":s.calls,"corrections_total":s.corrections,
            "tool_batches_total":s.tool_batches,"tool_errors_total":s.tool_errors
        })
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let s = self.state.lock().unwrap();
        serde_json::json!({
            "active":s.active.as_ref().map(|a|a.id),
            "pending":s.pending.len(),
            "capacity":self.capacity,
            "ids":s.pending.iter().map(|j|j.entry.id).collect::<Vec<_>>(),
            "queued_bytes":s.bytes,
            "memory_limit":self.memory,
            "oldest_wait_seconds":s.pending.front().map_or(0, |j| j.entry.queued.elapsed().as_secs())
        })
    }

    fn take(&self) -> Option<Job> {
        let mut s = self.state.lock().unwrap();
        let job = s.pending.pop_front()?;
        s.bytes -= job.queued_bytes;
        s.active = Some(job.entry.clone());
        Some(job)
    }

    async fn restart(&self, backend: &mut impl Backend, error: std::io::Error) {
        self.ready.store(false, Ordering::Relaxed);
        eprintln!("worker error: {error}");
        while let Err(e) = backend.recover().await {
            eprintln!("worker restart failed: {e}");
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        let mut s = self.state.lock().unwrap();
        s.restarts += 1;
        s.save();
        self.ready.store(true, Ordering::Relaxed);
    }

    pub async fn run(self: Arc<Self>, mut backend: impl Backend) {
        loop {
            let Some(mut job) = self.take() else {
                tokio::select! {
                    error = backend.exited() => self.restart(&mut backend,error).await,
                    _ = self.wake.notified() => {}
                }
                continue;
            };
            let start = Instant::now();
            let mut result = backend.generate(&mut job).await;
            if result.is_ok() && !job.cancelled() && job.is_correction() {
                result = backend.generate(&mut job).await;
            }
            let queue_ms = start.duration_since(job.entry.queued).as_millis() as u64;
            let worker_ms = start.elapsed().as_millis() as u64;
            let t = &job.telemetry;
            {
                let mut s = self.state.lock().unwrap();
                s.active = None;
                for report in &job.anchor_reports {
                    s.comparison.get_or_insert_default().record(report);
                }
                s.finished += 1;
                s.queue_ms += queue_ms;
                s.worker_ms += worker_ms;
                s.prefill_us += t.prefill_us;
                s.decode_us += t.decode_us;
                s.prompt += u64::from(t.prompt);
                s.generated += u64::from(t.generated);
                s.cached += u64::from(t.cached);
                s.extra_prefill += u64::from(t.prefill.saturating_sub(t.prompt.saturating_sub(t.cached)));
                s.hits += u64::from(t.cached > 0);
                s.errors += u64::from(result.is_err() || t.failed);
                s.calls += t.calls;
                s.tool_batches += u64::from(t.calls > 0);
                s.tool_errors += u64::from(t.tool_error);
                if s.history.len() == 1_000 {
                    s.history.pop_front();
                }
                let status = if result.is_err() || t.failed {
                    "error"
                } else if t.complete {
                    s.succeeded += 1;
                    "ok"
                } else if job.cancelled() {
                    "cancelled"
                } else {
                    s.interrupted += 1;
                    "interrupted"
                };
                s.history.push_back(serde_json::json!({
                    "reasoning":t.effort.map(|effort| serde_json::json!({
                        "effort":effort,"budget":t.budget,"tokens":t.reasoning_tokens,
                        "output_tokens":t.output_tokens,"thinking_ms":t.thinking_time.as_millis(),
                        "first_answer_ms":t.answer_ms,"exhausted":t.exhausted
                    })),
                    "conversation_id":job.conversation_id,
                    "id":job.entry.id,"status":status,"queue_ms":queue_ms,"worker_ms":worker_ms,
                    "first_ms":t.first_ms,"prompt":t.prompt,"cached":t.cached,"generated":t.generated,
                    "calls":t.calls,"prefill_us":t.prefill_us,"decode_us":t.decode_us,"decode_tokens":t.decode_tokens
                }));
                s.corrections += u64::from(job.is_correction());
                if let Some(ms) = t.first_ms {
                    s.first_ms += ms;
                    s.first_count += 1;
                }
                s.save();
            }
            eprintln!(
                "request={} queue_ms={queue_ms} worker_ms={worker_ms} first_output_ms={:?} prompt={} cached={} generated={} calls={}",
                job.entry.id, t.first_ms, t.prompt, t.cached, t.generated, t.calls
            );
            if let Err(e) = result {
                let _ = job
                    .tx
                    .try_send(Event::Error(502, "inference worker failed"));
                drop(job);
                self.restart(&mut backend, e).await;
            } else if job.cancelled() {
                let _ = job.tx.try_send(Event::Error(409, "request cancelled"));
            }
        }
    }
}
