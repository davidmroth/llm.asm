use crate::model::TokenKind;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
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
    pub(crate) moe: crate::moe::Reply,
    pub sampling: Option<crate::model::Sampling>,
    adapter: &'static dyn crate::model::Adapter,
    conversation_id: Option<String>,
    thinking: Option<bool>,
    close_thinking_token: Option<u32>,
    force_armed: bool,
    forcing: bool,
    forced_tokens: VecDeque<u32>,
    had_reasoning: bool,
    answered: bool,
    pub anchor_reports: Vec<crate::anchors::Report>,
    telemetry: Telemetry,
    pub input: Vec<u8>,
    pub images: Vec<image::RgbImage>,
    pub(crate) vision: Option<crate::vision_stats::VisionRecord>,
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
            "reasoning_tokens": self.reasoning_tokens,
            "reasoning_budget": self.budget,
            "reasoning_exhausted": self.exhausted,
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

const TRACE_WRAP_UP_SCORES: usize = 32;
const TRACE_RECENT_SCORES: usize = 64;

#[derive(Clone)]
struct SamplingSnapshot {
    greedy: bool,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    seed: Option<u64>,
}

#[derive(Clone)]
struct ScoreFrame {
    index: u32,
    seed: Option<u64>,
    rank: u32,
    candidates: Vec<(f32, u32)>,
}

struct TracePass {
    retry: bool,
    framed_input: Vec<u8>,
    token_ids: Vec<u32>,
    raw_bytes: Vec<u8>,
    sampling: Option<SamplingSnapshot>,
    prompt: u32,
    cached: u32,
    wrap_up_scores: Vec<ScoreFrame>,
    recent_scores: Vec<ScoreFrame>,
}

struct ToolTrace {
    dir: std::path::PathBuf,
    raw: Vec<u8>,
    current_framed_input: Vec<u8>,
    current_token_ids: Vec<u32>,
    passes: Vec<TracePass>,
    scores_enabled: bool,
    sampling: Option<SamplingSnapshot>,
    prompt: u32,
    cached: u32,
    wrap_up_open: bool,
    wrap_up_scores: Vec<ScoreFrame>,
    recent_scores: VecDeque<ScoreFrame>,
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
            scores_enabled: scores_trace_enabled(),
            sampling: None,
            prompt: 0,
            cached: 0,
            wrap_up_open: false,
            wrap_up_scores: Vec::new(),
            recent_scores: VecDeque::new(),
        })
    }

    fn record_sampling(&mut self, sampling: Option<&crate::model::Sampling>) {
        self.sampling = Some(match sampling {
            Some(sampling) => SamplingSnapshot {
                greedy: false,
                temperature: Some(sampling.temperature),
                top_p: Some(sampling.top_p),
                top_k: Some(sampling.top_k),
                seed: sampling.seed,
            },
            None => SamplingSnapshot {
                greedy: true,
                temperature: None,
                top_p: None,
                top_k: None,
                seed: None,
            },
        });
    }

    fn record_prompt_cache(&mut self, prompt: u32, cached: u32) {
        self.prompt = prompt;
        self.cached = cached;
    }

    fn mark_wrap_up(&mut self) {
        self.wrap_up_open = true;
    }

    fn record_scores(&mut self, index: u32, seed: Option<u64>, rank: u32, pairs: &[u8]) {
        if !self.scores_enabled {
            return;
        }
        let frame = ScoreFrame {
            index,
            seed,
            rank,
            candidates: decode_score_candidates(pairs),
        };
        if self.wrap_up_open && self.wrap_up_scores.len() < TRACE_WRAP_UP_SCORES {
            self.wrap_up_scores.push(frame.clone());
        }
        if self.recent_scores.len() == TRACE_RECENT_SCORES {
            self.recent_scores.pop_front();
        }
        self.recent_scores.push_back(frame);
    }

    fn reset_pass(&mut self) {
        self.current_framed_input.clear();
        self.current_token_ids.clear();
        self.raw.clear();
        self.prompt = 0;
        self.cached = 0;
        self.wrap_up_open = false;
        self.wrap_up_scores.clear();
        self.recent_scores.clear();
    }

    fn take_pass(&mut self, retry: bool) -> TracePass {
        TracePass {
            retry,
            framed_input: std::mem::take(&mut self.current_framed_input),
            token_ids: std::mem::take(&mut self.current_token_ids),
            raw_bytes: std::mem::take(&mut self.raw),
            sampling: self.sampling.clone(),
            prompt: self.prompt,
            cached: self.cached,
            wrap_up_scores: std::mem::take(&mut self.wrap_up_scores),
            recent_scores: self.recent_scores.drain(..).collect(),
        }
    }

    fn finish_pass(&mut self, retry: bool) {
        if self.current_framed_input.is_empty()
            && self.current_token_ids.is_empty()
            && self.raw.is_empty()
            && self.wrap_up_scores.is_empty()
            && self.recent_scores.is_empty()
        {
            return;
        }
        let pass = self.take_pass(retry);
        self.passes.push(pass);
        self.wrap_up_open = false;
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
        let current = self.take_pass(retry);
        let mut passes_json: Vec<serde_json::Value> = self
            .passes
            .drain(..)
            .enumerate()
            .map(|(index, pass)| pass_json(index, pass))
            .collect();
        let current_json = pass_json(passes_json.len(), current);
        passes_json.push(current_json.clone());
        let mut file = tempfile::Builder::new()
            .prefix(&format!("tool-{id}-"))
            .tempfile_in(&self.dir)?;
        serde_json::to_writer(
            &mut file,
            &serde_json::json!({
                "request_id": id, "retry": retry, "generated": generated, "length": length,
                "framed_input_base64": current_json["framed_input_base64"],
                "token_ids": current_json["token_ids"],
                "worker_bytes_base64": current_json["worker_bytes_base64"],
                "sampling": current_json["sampling"],
                "prompt": current_json["prompt"],
                "cached": current_json["cached"],
                "scores_enabled": self.scores_enabled,
                "wrap_up_scores": current_json["wrap_up_scores"],
                "recent_scores": current_json["recent_scores"],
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

fn scores_trace_enabled() -> bool {
    matches!(std::env::var("ASM_TRACE_SCORES").as_deref(), Ok("1"))
}

fn decode_score_candidates(pairs: &[u8]) -> Vec<(f32, u32)> {
    pairs
        .chunks_exact(8)
        .map(|pair| {
            (
                f32::from_le_bytes(pair[..4].try_into().unwrap()),
                u32::from_le_bytes(pair[4..].try_into().unwrap()),
            )
        })
        .collect()
}

fn sampling_json(sampling: Option<&SamplingSnapshot>) -> serde_json::Value {
    match sampling {
        Some(sampling) => serde_json::json!({
            "greedy": sampling.greedy,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "seed": sampling.seed,
        }),
        None => serde_json::Value::Null,
    }
}

fn scores_json(frames: &[ScoreFrame]) -> serde_json::Value {
    serde_json::Value::Array(
        frames
            .iter()
            .map(|frame| {
                serde_json::json!({
                    "index": frame.index,
                    "seed": frame.seed,
                    "rank": frame.rank,
                    "candidates": frame.candidates.iter().map(|(logit, token_id)| {
                        serde_json::json!({"logit": logit, "token_id": token_id})
                    }).collect::<Vec<_>>(),
                })
            })
            .collect(),
    )
}

fn pass_json(index: usize, pass: TracePass) -> serde_json::Value {
    use base64::{Engine, engine::general_purpose::STANDARD};
    serde_json::json!({
        "pass_index": index,
        "retry": pass.retry,
        "framed_input_base64": STANDARD.encode(pass.framed_input),
        "token_ids": pass.token_ids,
        "worker_bytes_base64": STANDARD.encode(pass.raw_bytes),
        "sampling": sampling_json(pass.sampling.as_ref()),
        "prompt": pass.prompt,
        "cached": pass.cached,
        "wrap_up_scores": scores_json(&pass.wrap_up_scores),
        "recent_scores": scores_json(&pass.recent_scores),
    })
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
            sampling: None,
            prompt: 0,
            cached: 0,
            wrap_up_scores: Vec::new(),
            recent_scores: Vec::new(),
        }],
        scores_enabled: false,
        sampling: None,
        prompt: 0,
        cached: 0,
        wrap_up_open: false,
        wrap_up_scores: Vec::new(),
        recent_scores: VecDeque::new(),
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

fn empty_trace(dir: &std::path::Path, scores_enabled: bool) -> ToolTrace {
    ToolTrace {
        dir: dir.to_owned(),
        raw: Vec::new(),
        current_framed_input: Vec::new(),
        current_token_ids: Vec::new(),
        passes: Vec::new(),
        scores_enabled,
        sampling: None,
        prompt: 0,
        cached: 0,
        wrap_up_open: false,
        wrap_up_scores: Vec::new(),
        recent_scores: VecDeque::new(),
    }
}

fn score_pairs(candidates: &[(f32, u32)]) -> Vec<u8> {
    candidates
        .iter()
        .flat_map(|(logit, token_id)| {
            logit
                .to_le_bytes()
                .into_iter()
                .chain(token_id.to_le_bytes())
        })
        .collect()
}

#[test]
fn trace_is_strictly_opt_in() {
    assert!(ToolTrace::configured(None).is_none());
    assert!(ToolTrace::configured(Some("unmatched-conversation")).is_none());
}

#[test]
fn scores_trace_stays_off_unless_flagged() {
    assert!(!scores_trace_enabled() || std::env::var("ASM_TRACE_SCORES").as_deref() == Ok("1"));
}

#[test]
fn trace_records_sampling_seed_and_cache_without_scores() {
    let dir = tempfile::tempdir().unwrap();
    let mut trace = empty_trace(dir.path(), false);
    trace.record_sampling(Some(&crate::model::Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: Some(42),
    }));
    trace.record_prompt_cache(385_000, 384_512);
    trace.record_scores(0, Some(42), 0, &score_pairs(&[(3.0, 11), (2.0, 22)]));
    trace
        .save(3744, false, "", 16_384, true, &Ok(None))
        .unwrap();
    let file = dir.path().read_dir().unwrap().next().unwrap().unwrap();
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(file.path()).unwrap()).unwrap();
    assert_eq!(record["sampling"]["seed"], 42);
    assert_eq!(record["sampling"]["top_k"], 20);
    assert_eq!(record["prompt"], 385_000);
    assert_eq!(record["cached"], 384_512);
    assert_eq!(record["scores_enabled"], false);
    assert_eq!(record["recent_scores"], serde_json::json!([]));
    assert_eq!(record["wrap_up_scores"], serde_json::json!([]));
    assert_eq!(record["length"], true);
}

#[test]
fn trace_keeps_wrap_up_scores_and_a_bounded_recent_tail() {
    let dir = tempfile::tempdir().unwrap();
    let mut trace = empty_trace(dir.path(), true);
    let pairs = score_pairs(&[(4.0, 248_001), (1.0, 17)]);
    trace.record_scores(0, Some(7), 1, &pairs);
    trace.mark_wrap_up();
    for index in 1..=40 {
        trace.record_scores(index, Some(7), 0, &pairs);
    }
    trace
        .save(3744, false, "CatchUpBonus", 40, true, &Ok(None))
        .unwrap();
    let file = dir.path().read_dir().unwrap().next().unwrap().unwrap();
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(file.path()).unwrap()).unwrap();
    assert_eq!(record["scores_enabled"], true);
    assert_eq!(record["wrap_up_scores"].as_array().unwrap().len(), 32);
    assert_eq!(record["wrap_up_scores"][0]["index"], 1);
    assert_eq!(record["recent_scores"].as_array().unwrap().len(), 41);
    assert_eq!(record["recent_scores"][0]["index"], 0);
    assert_eq!(
        record["recent_scores"][0]["candidates"][0]["token_id"],
        248_001
    );
}

#[test]
fn trace_recent_scores_drop_the_oldest_frames() {
    let dir = tempfile::tempdir().unwrap();
    let mut trace = empty_trace(dir.path(), true);
    let pairs = score_pairs(&[(1.0, 9)]);
    for index in 0..70 {
        trace.record_scores(index, Some(1), 0, &pairs);
    }
    trace.save(1, false, "", 70, false, &Ok(None)).unwrap();
    let file = dir.path().read_dir().unwrap().next().unwrap().unwrap();
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(file.path()).unwrap()).unwrap();
    let recent = record["recent_scores"].as_array().unwrap();
    assert_eq!(recent.len(), 64);
    assert_eq!(recent[0]["index"], 6);
    assert_eq!(recent[63]["index"], 69);
}

impl Job {
    pub(crate) fn request_id(&self) -> u64 {
        self.entry.id
    }

    pub(crate) fn conversation_id(&self) -> Option<&str> {
        self.conversation_id.as_deref()
    }

    pub(crate) fn queued_at_s(&self) -> u64 {
        self.entry.queued_at_s
    }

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
                if self.forced_tokens.is_empty() {
                    self.force_armed = self.close_thinking_token.is_some();
                    self.forcing = false;
                }
            }
            _ if active => {
                t.thinking_since.get_or_insert(now);
                if !self.forcing {
                    t.reasoning_tokens += 1;
                }
            }
            _ => {
                t.output_tokens += 1;
            }
        }
        kind
    }
    /// Choose the next wrap-up token, but only after the worker session is
    /// ready to write. Prefill must finish before any forced token is sent.
    pub fn forced_token_for_phase(
        &mut self,
        ready_to_write: bool,
        generated: u32,
        utf8_complete: bool,
    ) -> Option<u32> {
        if !ready_to_write {
            return None;
        }
        self.forced_token(generated, utf8_complete)
    }

    pub fn forced_token(&mut self, generated: u32, utf8_complete: bool) -> Option<u32> {
        if let Some(token) = self.forced_tokens.pop_front() {
            return Some(token);
        }
        if self.thinking != Some(true)
            || !self.force_armed
            || self.telemetry.reasoning_tokens < self.telemetry.budget
            || generated >= self.limit
        {
            return None;
        }
        let wrap_up = self.adapter.thinking_wrap_up_tokens();
        let close_cost = 1 + wrap_up.len() as u32;
        if !utf8_complete && generated + close_cost < self.limit {
            return None;
        }
        let close = self.close_thinking_token?;
        self.force_armed = false;
        self.forcing = true;
        self.telemetry.exhausted = true;
        let remaining = self.limit.saturating_sub(generated);
        if remaining > wrap_up.len() as u32 {
            self.forced_tokens.extend(wrap_up.iter().copied());
        }
        self.forced_tokens.push_back(close);
        self.forced_tokens.pop_front()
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
            trace.reset_pass();
            trace.current_framed_input = self.input.clone();
        }
    }
    pub fn record_trace_token_id(&mut self, token_id: u32) {
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.current_token_ids.push(token_id);
        }
    }
    pub fn prepare_trace_sampling(&mut self) -> std::io::Result<()> {
        if !self.has_tool_trace() {
            return Ok(());
        }
        if let Some(sampling) = &mut self.sampling
            && sampling.seed.is_none()
        {
            sampling.seed = Some(
                getrandom::u64().map_err(|error| std::io::Error::other(error.to_string()))?,
            );
        }
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.record_sampling(self.sampling.as_ref());
        }
        Ok(())
    }
    pub fn record_trace_prompt_cache(&mut self, prompt: u32, cached: u32) {
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.record_prompt_cache(prompt, cached);
        }
    }
    pub fn mark_trace_wrap_up(&mut self) {
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.mark_wrap_up();
        }
    }
    pub fn record_trace_scores(&mut self, index: u32, seed: Option<u64>, rank: u32, pairs: &[u8]) {
        if let Some(tools) = &mut self.tools
            && let Some(trace) = &mut tools.trace
        {
            trace.record_scores(index, seed, rank, pairs);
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
                    self.forcing = false;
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
                if let Some(trace) = &mut tools.trace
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
                    Ok(None) if length => {
                        // Visible tool text is flushed before Done, so the
                        // buffer is often empty here. A length finish with no
                        // parsed call is still a failed tool turn.
                        self.telemetry.tool_error = true;
                        let visible = self.answered || !tools.buffer.trim().is_empty();
                        let reason = if visible {
                            "generation ended without a tool call"
                        } else if self.had_reasoning || self.thinking == Some(true) {
                            "reasoning ended without an answer or tool call"
                        } else {
                            "generation ended without an answer or tool call"
                        };
                        return self.send(Event::Error(502, reason)).await;
                    }
                    Ok(None) if !tools.buffer.is_empty() => {
                        Some(Event::Text(std::mem::take(&mut tools.buffer)))
                    }
                    Ok(None) => None,
                    Err(reason) => {
                        if !length
                            && tools.previous.is_none()
                            && generated < self.limit
                            && let Some(prefix) = self.adapter.correction_for_output(
                                &mut self.input,
                                &tools.specs,
                                reason,
                                &tools.buffer,
                            )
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

/// Result of advancing one slot by a single continuous-batching iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchSlotOutcome {
    Running,
    NeedsCorrection,
    Finished,
    Cancelled,
}

/// Multi-slot backend interface for iteration-level continuous batching.
pub trait BatchBackend: Send + 'static {
    fn max_batch(&self) -> usize;
    fn exited(&mut self) -> impl Future<Output = std::io::Error> + Send {
        std::future::pending()
    }
    fn admit(
        &mut self,
        slot: usize,
        job: &mut Job,
    ) -> impl Future<Output = std::io::Result<()>> + Send;
    fn step(
        &mut self,
        slots: &mut [(usize, &mut Job)],
    ) -> impl Future<Output = std::io::Result<Vec<(usize, BatchSlotOutcome)>>> + Send;
    fn drop_slot(&mut self, slot: usize) -> impl Future<Output = std::io::Result<()>> + Send;
    fn recover(&mut self) -> impl Future<Output = std::io::Result<()>> + Send;
}

#[derive(Clone)]
struct Entry {
    id: u64,
    queued: Instant,
    queued_at_s: u64,
    cancelled: Arc<AtomicBool>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct State {
    #[serde(skip)]
    db: Option<rusqlite::Connection>,
    comparison: Option<crate::anchors::Comparison>,
    history: VecDeque<serde_json::Value>,
    #[serde(default)]
    vision: crate::vision_stats::VisionLog,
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
    #[serde(skip)]
    active_slots: Vec<Entry>,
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
    reports: Mutex<crate::moe::Reports>,
    wake: Notify,
    pub ready: AtomicBool,
    capacity: usize,
    memory: usize,
    max_batch: usize,
}

pub struct Ticket {
    pub id: u64,
    pub queued_at_s: u64,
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
        Self::open_with_max_batch(capacity, memory, 1, path)
    }

    pub fn open_with_max_batch(
        capacity: usize,
        memory: usize,
        max_batch: usize,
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
        crate::moe::journal::ensure(&db)?;
        let reports = crate::moe::journal::load(&db)?;
        state.db = Some(db);
        let queue = Self::with_max_batch(capacity, memory, max_batch);
        *queue.state.lock().unwrap() = state;
        *queue.reports.lock().unwrap() = reports;
        Ok(queue)
    }

    pub fn new(capacity: usize, memory: usize) -> Arc<Self> {
        Self::with_max_batch(capacity, memory, 1)
    }

    pub fn with_max_batch(capacity: usize, memory: usize, max_batch: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::default(),
            reports: Mutex::default(),
            wake: Notify::new(),
            ready: AtomicBool::new(true),
            capacity,
            memory,
            max_batch: max_batch.max(1),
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
            mut input,
            limit,
            tools: specs,
        } = prepared;
        let mut s = self.state.lock().unwrap();
        let budget = thinking.map_or(0, |effort| effort.reasoning_budget(limit));
        let thinking_enabled = thinking.is_some_and(|effort| effort != crate::model::Effort::Off);
        let thinking_budget_spent = thinking_enabled && budget == 0;
        if thinking_budget_spent {
            adapter.close_generation_thinking(&mut input);
        }
        let queued_bytes =
            input.capacity() + images.iter().map(|i| i.as_raw().capacity()).sum::<usize>();
        if s.pending.len() >= self.capacity || queued_bytes > self.memory - s.bytes {
            return None;
        }
        s.next += 1;
        let id = s.next;
        let (tx, rx) = mpsc::channel(256);
        let queued_at_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let entry = Entry {
            id,
            queued: Instant::now(),
            queued_at_s,
            cancelled: Arc::default(),
        };
        let close_thinking_token = thinking
            .filter(|&effort| effort != crate::model::Effort::Off && limit >= 3)
            .and_then(|_| adapter.close_thinking_token());
        s.bytes += queued_bytes;
        s.pending.push_back(Job {
            moe: Default::default(),
            sampling,
            adapter,
            images,
            vision: None,
            queued_bytes,
            tools: (!specs.is_empty()).then(|| ToolOutput {
                specs,
                trace: ToolTrace::configured(conversation_id.as_deref()),
                buffer: String::new(),
                in_call: false,
                previous: None,
            }),
            conversation_id,
            thinking: thinking.map(|effort| {
                effort != crate::model::Effort::Off && !thinking_budget_spent
            }),
            close_thinking_token,
            force_armed: close_thinking_token.is_some() && !thinking_budget_spent,
            forcing: false,
            forced_tokens: VecDeque::new(),
            had_reasoning: false,
            answered: false,
            telemetry: Telemetry {
                effort: thinking,
                budget,
                exhausted: thinking_budget_spent,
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
            queued_at_s,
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
        } else if let Some(a) = s.active_slots.iter().find(|a| a.id == id) {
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
        if let Some(a) = s
            .active
            .as_ref()
            .filter(|a| a.id == id)
            .or_else(|| s.active_slots.iter().find(|a| a.id == id))
        {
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

    pub(crate) fn timing_samples<S: crate::moe::timing_report::HistorySample>(
        &self,
        filter: &crate::moe::timing_report::Filter,
    ) -> Vec<S> {
        filter.select(&self.state.lock().unwrap().history)
    }

    pub(crate) fn vision_report(&self) -> crate::vision_stats::VisionReport {
        self.state.lock().unwrap().vision.report()
    }

    #[cfg(test)]
    pub(crate) fn record_vision(&self, record: crate::vision_stats::VisionRecord) {
        self.state.lock().unwrap().vision.record(record);
    }

    pub fn comparison(&self) -> Option<crate::anchors::Comparison> {
        self.state.lock().unwrap().comparison.clone()
    }

    pub fn stats(&self) -> serde_json::Value {
        let s = self.state.lock().unwrap();
        let active_count = s.active_slots.len() + usize::from(s.active.is_some());
        serde_json::json!({
            "pending":s.pending.len(), "queued_bytes":s.bytes, "busy":active_count > 0,
            "active_count":active_count, "max_batch":self.max_batch,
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
        let mut active_ids: Vec<u64> = s.active_slots.iter().map(|a| a.id).collect();
        if let Some(a) = &s.active {
            active_ids.insert(0, a.id);
        }
        serde_json::json!({
            "active":active_ids.first().copied(),
            "active_count":active_ids.len(),
            "active_ids":active_ids,
            "max_batch":self.max_batch,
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

    fn take_for_slot(&self) -> Option<Job> {
        let mut s = self.state.lock().unwrap();
        let job = s.pending.pop_front()?;
        s.bytes -= job.queued_bytes;
        s.active_slots.push(job.entry.clone());
        Some(job)
    }

    pub(crate) fn latest_moe(&self) -> Option<crate::moe::Snapshot> {
        self.reports.lock().unwrap().latest.clone()
    }

    pub(crate) fn latest_expert_cache_live(&self) -> Option<crate::moe::ExpertCacheLive> {
        self.reports
            .lock()
            .unwrap()
            .latest
            .as_ref()
            .map(crate::moe::Snapshot::cache_summary)
    }

    fn persist_model_account(&self) {
        let document = self.reports.lock().unwrap().document();
        let state = self.state.lock().unwrap();
        let Some(db) = state.db.as_ref() else {
            return;
        };
        if let Err(err) = crate::moe::journal::save(db, &document) {
            eprintln!("model account persistence failed: {err}");
        }
    }

    fn record_completion(&self, mut job: Job, result: &std::io::Result<()>, queue_ms: u64, worker_ms: u64, single: bool) {
        let t = &job.telemetry;
        let mut prefill_experts = None;
        let mut decode_experts = None;
        let mut decode_timing = None;
        let mut prefill_timing = None;
        if result.is_ok() && t.complete && !t.failed {
            prefill_experts = job.moe.prefill_account();
            decode_experts = job.moe.decode_account();
            decode_timing = job.moe.decode_timing();
            prefill_timing = job.moe.prefill_timing();
            self.reports.lock().unwrap().publish(
                job.entry.id,
                job.conversation_id.as_deref(),
                std::mem::take(&mut job.moe),
            );
            self.persist_model_account();
        }
        {
            let mut s = self.state.lock().unwrap();
            if single {
                s.active = None;
            } else {
                s.active_slots.retain(|a| a.id != job.entry.id);
            }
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
            if let Some(record) = job.vision.take() {
                s.vision.record(record);
            }
            s.history.push_back(serde_json::json!({
                "reasoning":t.effort.map(|effort| serde_json::json!({
                    "effort":effort,"budget":t.budget,"tokens":t.reasoning_tokens,
                    "output_tokens":t.output_tokens,"thinking_ms":t.thinking_time.as_millis(),
                    "first_answer_ms":t.answer_ms,"exhausted":t.exhausted
                })),
                "conversation_id":job.conversation_id,
                "queued_at_s":job.entry.queued_at_s,
                "id":job.entry.id,"status":status,"queue_ms":queue_ms,"worker_ms":worker_ms,
                "first_ms":t.first_ms,"prompt":t.prompt,"cached":t.cached,"generated":t.generated,
                "prefill_experts":prefill_experts,
                "decode_experts":decode_experts,
                "decode_timing":decode_timing,
                "prefill_timing":prefill_timing,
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
        if result.is_err() {
            let _ = job.tx.try_send(Event::Error(502, "inference worker failed"));
        } else if job.cancelled() {
            let _ = job.tx.try_send(Event::Error(409, "request cancelled"));
        }
    }

    async fn restart(&self, backend: &mut impl Backend, error: std::io::Error) {
        self.ready.store(false, Ordering::Relaxed);
        eprintln!("worker error: {error}");
        crate::worker_pause::wait_while_paused().await;
        while let Err(e) = backend.recover().await {
            eprintln!("worker restart failed: {e}");
            crate::worker_pause::wait_while_paused().await;
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        let mut s = self.state.lock().unwrap();
        s.restarts += 1;
        s.save();
        self.ready.store(true, Ordering::Relaxed);
    }

    async fn restart_batch(&self, backend: &mut impl BatchBackend, error: std::io::Error) {
        self.ready.store(false, Ordering::Relaxed);
        eprintln!("batch worker error: {error}");
        crate::worker_pause::wait_while_paused().await;
        while let Err(e) = backend.recover().await {
            eprintln!("batch worker restart failed: {e}");
            crate::worker_pause::wait_while_paused().await;
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        let mut s = self.state.lock().unwrap();
        s.restarts += 1;
        s.save();
        self.ready.store(true, Ordering::Relaxed);
    }

    /// Free a slot this scheduler still owns.
    ///
    /// `SlotEmpty` means the slot is already free, so a later acquire cannot
    /// observe it as busy. Any other release failure leaves the allocator
    /// unusable until the caller rebuilds it after the worker restarts.
    fn release_owned_slot(
        allocator: &mut crate::batch::SlotAllocator,
        slot: usize,
    ) -> std::io::Result<()> {
        match allocator.release(slot) {
            Ok(()) => Ok(()),
            Err(crate::batch::BatchError::SlotEmpty(_)) => Ok(()),
            Err(err) => Err(err.into()),
        }
    }

    fn retire_batch_slot(
        &self,
        slot: usize,
        job: Job,
        started: Instant,
        queue_ms: u64,
        allocator: &mut crate::batch::SlotAllocator,
        result: &std::io::Result<()>,
    ) -> std::io::Result<()> {
        let released = Self::release_owned_slot(allocator, slot);
        let worker_ms = started.elapsed().as_millis() as u64;
        self.record_completion(job, result, queue_ms, worker_ms, false);
        released
    }

    fn fail_all_active_slots(
        &self,
        active: &mut Vec<ActiveBatchSlot>,
        allocator: &mut crate::batch::SlotAllocator,
        message: &'static str,
    ) {
        for entry in active.drain(..) {
            let _ = self.retire_batch_slot(
                entry.slot,
                entry.job,
                entry.started,
                entry.queue_ms,
                allocator,
                &Err(std::io::Error::other(message)),
            );
        }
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
            let failed = result.is_err();
            self.record_completion(job, &result, queue_ms, worker_ms, true);
            if failed && let Err(e) = result {
                self.restart(&mut backend, e).await;
            }
        }
    }

    /// Iteration-level continuous batching loop.
    ///
    /// Every iteration prunes cancelled slots, admits pending requests into all
    /// free slots up to `min(self.max_batch, backend.max_batch())`, advances all
    /// active slots together in one `step`, and immediately frees completed or
    /// cancelled slots so waiting requests do not stall behind long replies.
    pub async fn run_batched(self: Arc<Self>, mut backend: impl BatchBackend) {
        let effective_max = self.max_batch.min(backend.max_batch()).max(1);
        let fresh_allocator = || {
            crate::batch::SlotAllocator::new(effective_max)
                .expect("effective batch size is bounded")
        };
        let mut allocator = fresh_allocator();
        let mut active: Vec<ActiveBatchSlot> = Vec::with_capacity(effective_max);

        loop {
            // 1. Prune cancelled slots before stepping so GPU work is not wasted.
            // A failed GPU drop keeps the slot occupied until the worker restarts.
            let mut drop_error: Option<std::io::Error> = None;
            let mut idx = 0;
            while idx < active.len() {
                if active[idx].job.cancelled() {
                    let slot = active[idx].slot;
                    if let Err(err) = backend.drop_slot(slot).await {
                        drop_error = Some(err);
                        break;
                    }
                    let entry = active.swap_remove(idx);
                    if let Err(err) = self.retire_batch_slot(
                        entry.slot,
                        entry.job,
                        entry.started,
                        entry.queue_ms,
                        &mut allocator,
                        &Ok(()),
                    ) {
                        drop_error = Some(err);
                        break;
                    }
                } else {
                    idx += 1;
                }
            }
            if let Some(err) = drop_error {
                self.fail_all_active_slots(&mut active, &mut allocator, "batch worker restarting");
                self.restart_batch(&mut backend, err).await;
                allocator = fresh_allocator();
                continue;
            }

            // 2. Admit pending requests into all free slots on this iteration.
            let mut admit_error: Option<std::io::Error> = None;
            while let Some(slot) = allocator.acquire() {
                let Some(mut job) = self.take_for_slot() else {
                    if let Err(err) = Self::release_owned_slot(&mut allocator, slot) {
                        admit_error = Some(err);
                    }
                    break;
                };
                let started = Instant::now();
                let queue_ms = started.duration_since(job.entry.queued).as_millis() as u64;
                if job.cancelled() {
                    if let Err(err) =
                        self.retire_batch_slot(slot, job, started, queue_ms, &mut allocator, &Ok(()))
                    {
                        admit_error = Some(err);
                        break;
                    }
                    continue;
                }
                match backend.admit(slot, &mut job).await {
                    Ok(()) => active.push(ActiveBatchSlot {
                        slot,
                        job,
                        started,
                        queue_ms,
                    }),
                    Err(err) => {
                        let copy = std::io::Error::new(err.kind(), err.to_string());
                        let _ = self.retire_batch_slot(
                            slot,
                            job,
                            started,
                            queue_ms,
                            &mut allocator,
                            &Err(copy),
                        );
                        admit_error = Some(err);
                        break;
                    }
                }
            }

            if let Some(err) = admit_error {
                self.fail_all_active_slots(&mut active, &mut allocator, "batch worker restarting");
                self.restart_batch(&mut backend, err).await;
                allocator = fresh_allocator();
                continue;
            }

            // 3. Idle wait.
            if active.is_empty() {
                tokio::select! {
                    error = backend.exited() => self.restart_batch(&mut backend, error).await,
                    _ = self.wake.notified() => {}
                }
                continue;
            }

            // 4. Advance all active slots together in one step.
            let step_result = {
                let mut refs: Vec<(usize, &mut Job)> =
                    active.iter_mut().map(|s| (s.slot, &mut s.job)).collect();
                backend.step(&mut refs).await
            };

            let outcomes = match step_result {
                Ok(outcomes) => outcomes,
                Err(err) => {
                    self.fail_all_active_slots(&mut active, &mut allocator, "batch step failed");
                    self.restart_batch(&mut backend, err).await;
                    allocator = fresh_allocator();
                    continue;
                }
            };

            // 5. Retire finished/cancelled slots and re-admit correction passes.
            let mut fatal: Option<std::io::Error> = None;
            for (slot, outcome) in outcomes {
                let Some(pos) = active.iter().position(|entry| entry.slot == slot) else {
                    continue;
                };
                match outcome {
                    BatchSlotOutcome::Running => {}
                    BatchSlotOutcome::NeedsCorrection => {
                        if let Err(err) = backend.drop_slot(slot).await {
                            fatal = Some(err);
                            break;
                        }
                        if active[pos].job.cancelled() {
                            let entry = active.swap_remove(pos);
                            if let Err(err) = self.retire_batch_slot(
                                slot,
                                entry.job,
                                entry.started,
                                entry.queue_ms,
                                &mut allocator,
                                &Ok(()),
                            ) {
                                fatal = Some(err);
                                break;
                            }
                        } else if let Err(err) = backend.admit(slot, &mut active[pos].job).await {
                            fatal = Some(err);
                            break;
                        }
                    }
                    BatchSlotOutcome::Finished | BatchSlotOutcome::Cancelled => {
                        if let Err(err) = backend.drop_slot(slot).await {
                            // The step already finished this reply. Keep the slot
                            // occupied so the next admit cannot reuse a GPU slot
                            // the worker failed to clear. The restart below
                            // rebuilds the allocator only after recovery.
                            fatal = Some(err);
                            break;
                        }
                        let entry = active.swap_remove(pos);
                        if let Err(err) = self.retire_batch_slot(
                            slot,
                            entry.job,
                            entry.started,
                            entry.queue_ms,
                            &mut allocator,
                            &Ok(()),
                        ) {
                            fatal = Some(err);
                            break;
                        }
                    }
                }
            }

            if let Some(err) = fatal {
                self.fail_all_active_slots(&mut active, &mut allocator, "batch worker restarting");
                self.restart_batch(&mut backend, err).await;
                allocator = fresh_allocator();
            }
        }
    }
}

struct ActiveBatchSlot {
    slot: usize,
    job: Job,
    started: Instant,
    queue_ms: u64,
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct ScriptedBatch {
        max_batch: usize,
        admits: Arc<Mutex<Vec<(usize, u64)>>>,
        steps: Arc<Mutex<Vec<Vec<(usize, u64)>>>>,
        drops: Arc<Mutex<Vec<usize>>>,
        remaining: Vec<u32>,
        corrupt_once: Vec<bool>,
        fail_on_step: Option<usize>,
        fail_drop: Option<usize>,
        step_index: usize,
        recovers: Arc<AtomicUsize>,
        trace: Arc<Mutex<Vec<&'static str>>>,
        cancel_after_step: Option<(usize, Arc<Queue>, u64)>,
        gate: Option<Arc<Notify>>,
    }

    impl ScriptedBatch {
        fn new(max_batch: usize) -> Self {
            Self {
                max_batch,
                admits: Arc::default(),
                steps: Arc::default(),
                drops: Arc::default(),
                remaining: vec![0; max_batch],
                corrupt_once: vec![false; max_batch],
                fail_on_step: None,
                fail_drop: None,
                step_index: 0,
                recovers: Arc::default(),
                trace: Arc::default(),
                cancel_after_step: None,
                gate: None,
            }
        }
    }

    impl BatchBackend for ScriptedBatch {
        fn max_batch(&self) -> usize {
            self.max_batch
        }

        async fn admit(&mut self, slot: usize, job: &mut Job) -> std::io::Result<()> {
            self.trace.lock().unwrap().push("admit");
            self.admits.lock().unwrap().push((slot, job.entry.id));
            self.remaining[slot] = job.limit;
            if job.input == b"corrupt" && !self.corrupt_once[slot] {
                self.corrupt_once[slot] = true;
                self.remaining[slot] = 1;
            }
            Ok(())
        }

        async fn step(
            &mut self,
            slots: &mut [(usize, &mut Job)],
        ) -> std::io::Result<Vec<(usize, BatchSlotOutcome)>> {
            self.step_index += 1;
            if self.fail_on_step == Some(self.step_index) {
                return Err(std::io::Error::other("simulated gpu fault"));
            }
            let ids: Vec<(usize, u64)> = slots.iter().map(|(s, j)| (*s, j.entry.id)).collect();
            self.steps.lock().unwrap().push(ids);

            if let Some(gate) = &self.gate {
                gate.notify_waiters();
                tokio::task::yield_now().await;
            }

            let mut outcomes = Vec::with_capacity(slots.len());
            for (slot, job) in slots.iter_mut() {
                if job.cancelled() {
                    outcomes.push((*slot, BatchSlotOutcome::Cancelled));
                    continue;
                }
                let rem = &mut self.remaining[*slot];
                if *rem > 0 {
                    *rem -= 1;
                    let _ = job.emit(Event::Text(format!("t{}", job.entry.id))).await;
                }
                if *rem == 0 {
                    if job.input == b"corrupt" && self.corrupt_once[*slot] {
                        job.input = b"fixed".to_vec();
                        outcomes.push((*slot, BatchSlotOutcome::NeedsCorrection));
                    } else {
                        let _ = job
                            .emit(Event::Done {
                                cached: 0,
                                prompt: 2,
                                generated: job.limit,
                                length: false,
                                timings: serde_json::json!({}),
                            })
                            .await;
                        outcomes.push((*slot, BatchSlotOutcome::Finished));
                    }
                } else {
                    outcomes.push((*slot, BatchSlotOutcome::Running));
                }
            }

            if let Some((target_step, q, target_id)) = self.cancel_after_step.take() {
                if target_step == self.step_index {
                    q.cancel(target_id);
                } else {
                    self.cancel_after_step = Some((target_step, q, target_id));
                }
            }
            Ok(outcomes)
        }

        async fn drop_slot(&mut self, slot: usize) -> std::io::Result<()> {
            if self.fail_drop == Some(slot) {
                self.fail_drop = None;
                self.trace.lock().unwrap().push("drop-fail");
                return Err(std::io::Error::other("slot cleanup failed"));
            }
            self.trace.lock().unwrap().push("drop");
            self.drops.lock().unwrap().push(slot);
            self.remaining[slot] = 0;
            Ok(())
        }

        async fn recover(&mut self) -> std::io::Result<()> {
            self.trace.lock().unwrap().push("recover");
            self.recovers.fetch_add(1, Ordering::Relaxed);
            self.remaining.fill(0);
            Ok(())
        }
    }

    async fn drain(mut ticket: Ticket) -> (Vec<String>, bool, Option<u16>) {
        let mut texts = Vec::new();
        let mut done = false;
        let mut err = None;
        while let Some(ev) = ticket.rx.recv().await {
            match ev {
                Event::Text(t) => texts.push(t),
                Event::Done { .. } => {
                    done = true;
                    break;
                }
                Event::Error(code, _) => {
                    err = Some(code);
                    break;
                }
                _ => {}
            }
        }
        (texts, done, err)
    }

    #[tokio::test]
    async fn test_concurrent_slots_interleave_steps() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let backend = ScriptedBatch::new(2);
        let steps = backend.steps.clone();
        let t1 = queue.submit(b"a".to_vec(), 2).unwrap();
        let t2 = queue.submit(b"b".to_vec(), 2).unwrap();
        let task = tokio::spawn(queue.clone().run_batched(backend));

        let (r1, r2) = tokio::join!(drain(t1), drain(t2));
        task.abort();

        assert!(r1.1 && r2.1);
        assert_eq!(r1.0, vec!["t1", "t1"]);
        assert_eq!(r2.0, vec!["t2", "t2"]);
        let recorded = steps.lock().unwrap();
        assert_eq!(recorded.len(), 2, "two 2-token jobs must finish in 2 steps");
        assert_eq!(recorded[0], vec![(0, 1), (1, 2)]);
        assert_eq!(recorded[1], vec![(0, 1), (1, 2)]);
        let stats = queue.stats();
        assert_eq!(stats["finished"], 2);
        assert_eq!(stats["succeeded_total"], 2);
        assert_eq!(stats["max_batch"], 2);
    }

    #[tokio::test]
    async fn test_iteration_level_admission_reuses_completed_slot() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let backend = ScriptedBatch::new(2);
        let steps = backend.steps.clone();
        let t1 = queue.submit(b"short".to_vec(), 1).unwrap();
        let t2 = queue.submit(b"long".to_vec(), 3).unwrap();
        let t3 = queue.submit(b"next".to_vec(), 2).unwrap();
        let task = tokio::spawn(queue.clone().run_batched(backend));

        let (r1, r2, r3) = tokio::join!(drain(t1), drain(t2), drain(t3));
        task.abort();

        assert!(r1.1 && r2.1 && r3.1);
        let recorded = steps.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        assert!(recorded[0].contains(&(0, 1)) && recorded[0].contains(&(1, 2)));
        assert!(
            recorded[1].contains(&(0, 3)) && recorded[1].contains(&(1, 2)),
            "job 3 must enter slot 0 immediately after job 1 completes"
        );
        assert!(recorded[2].contains(&(0, 3)) && recorded[2].contains(&(1, 2)));
    }

    #[tokio::test]
    async fn test_cancelling_one_slot_isolates_peer_slot() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let mut backend = ScriptedBatch::new(2);
        let drops = backend.drops.clone();
        let t1 = queue.submit(b"cancel-me".to_vec(), 4).unwrap();
        let t2 = queue.submit(b"keep-me".to_vec(), 3).unwrap();
        backend.cancel_after_step = Some((1, queue.clone(), t1.id));
        let task = tokio::spawn(queue.clone().run_batched(backend));

        let (r1, r2) = tokio::join!(drain(t1), drain(t2));
        task.abort();

        assert!(!r1.1);
        assert_eq!(r1.2, Some(409));
        assert!(r2.1);
        assert_eq!(r2.0, vec!["t2", "t2", "t2"]);
        assert!(drops.lock().unwrap().contains(&0));
        let hist = queue.history();
        assert_eq!(hist.len(), 2);
        assert!(hist.iter().any(|h| h["id"] == 1 && h["status"] == "cancelled"));
        assert!(hist.iter().any(|h| h["id"] == 2 && h["status"] == "ok"));
    }

    #[tokio::test]
    async fn test_correction_pass_readmits_slot_without_blocking_peer() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let backend = ScriptedBatch::new(2);
        let admits = backend.admits.clone();
        let t1 = queue.submit(b"corrupt".to_vec(), 1).unwrap();
        let t2 = queue.submit(b"normal".to_vec(), 2).unwrap();
        let task = tokio::spawn(queue.clone().run_batched(backend));

        let (r1, r2) = tokio::join!(drain(t1), drain(t2));
        task.abort();

        assert!(r1.1 && r2.1);
        let admitted = admits.lock().unwrap();
        let job1_admits = admitted.iter().filter(|(_, id)| *id == 1).count();
        assert_eq!(job1_admits, 2, "correction pass must re-admit slot 0 once");
        assert_eq!(r2.0, vec!["t2", "t2"]);
    }

    #[tokio::test]
    async fn test_fatal_step_error_fails_active_slots_and_recovers() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let mut backend = ScriptedBatch::new(2);
        backend.fail_on_step = Some(1);
        let recovers = backend.recovers.clone();
        let t1 = queue.submit(b"a".to_vec(), 2).unwrap();
        let t2 = queue.submit(b"b".to_vec(), 2).unwrap();
        let task = tokio::spawn(queue.clone().run_batched(backend));

        let (r1, r2) = tokio::join!(drain(t1), drain(t2));
        assert_eq!(r1.2, Some(502));
        assert_eq!(r2.2, Some(502));

        let t3 = queue.submit(b"after-recover".to_vec(), 1).unwrap();
        let r3 = drain(t3).await;
        task.abort();

        assert!(r3.1, "queue must recover and serve new requests after fatal error");
        assert_eq!(recovers.load(Ordering::Relaxed), 1);
        assert_eq!(queue.stats()["worker_restarts"], 1);
        assert_eq!(queue.stats()["failed_total"], 2);
    }

    #[tokio::test]
    async fn test_snapshot_tracks_active_slots() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let mut backend = ScriptedBatch::new(2);
        let gate = Arc::new(Notify::new());
        backend.gate = Some(gate.clone());
        let t1 = queue.submit(b"a".to_vec(), 1).unwrap();
        let t2 = queue.submit(b"b".to_vec(), 1).unwrap();
        let task = tokio::spawn(queue.clone().run_batched(backend));

        gate.notified().await;
        let snap = queue.snapshot();
        assert_eq!(snap["max_batch"], 2);
        assert_eq!(snap["active_count"], 2);
        assert_eq!(queue.stats()["busy"], true);
        assert_eq!(queue.status(t1.id).unwrap()["status"], "running");
        assert_eq!(queue.status(t2.id).unwrap()["status"], "running");

        let _ = tokio::join!(drain(t1), drain(t2));
        task.abort();
    }

    #[tokio::test]
    async fn test_failed_slot_cleanup_restarts_before_reuse() {
        let queue = Queue::with_max_batch(8, 1024, 2);
        let mut backend = ScriptedBatch::new(2);
        backend.fail_drop = Some(0);
        let trace = backend.trace.clone();
        let recovers = backend.recovers.clone();
        let short = queue.submit(b"short".to_vec(), 1).unwrap();
        let peer = queue.submit(b"peer".to_vec(), 4).unwrap();
        let task = tokio::spawn(queue.clone().run_batched(backend));

        let peer_result = drain(peer).await;
        assert_eq!(peer_result.2, Some(502));
        assert_eq!(recovers.load(Ordering::Relaxed), 1);

        let events = trace.lock().unwrap().clone();
        let failed = events.iter().position(|event| *event == "drop-fail").unwrap();
        let recovered = events.iter().position(|event| *event == "recover").unwrap();
        assert!(recovered > failed);
        assert!(
            !events[failed + 1..recovered].contains(&"admit"),
            "a failed cleanup must not admit another request onto that slot"
        );

        let next = queue.submit(b"after".to_vec(), 1).unwrap();
        let next_result = drain(next).await;
        task.abort();
        let _ = drain(short).await;
        assert!(next_result.1, "the rebuilt allocator must serve a request after recovery");
    }
}
