use serde::Deserialize;
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Text,
    ThinkStart,
    ThinkEnd,
    ToolCallStart,
}

pub trait Adapter: Sync {
    fn flash_next(&self) -> bool {
        false
    }
    fn vision(&self) -> bool {
        false
    }
    fn reasoning_variants(&self) -> &'static [(&'static str, Effort)] {
        &[]
    }
    fn supports_tools(&self) -> bool {
        false
    }
    fn context_limit(&self) -> Option<u32> {
        None
    }
    fn close_thinking_token(&self) -> Option<u32> {
        None
    }
    fn thinking_wrap_up_tokens(&self) -> &'static [u32] {
        &[]
    }
    /// Close an open generation `<think>` block so a spent turn can continue
    /// without thinking. Leave the prompt unchanged when thinking is already closed.
    fn close_generation_thinking(&self, _input: &mut Vec<u8>) {}
    fn classify_token(&self, _bytes: &[u8]) -> TokenKind {
        TokenKind::Text
    }
    fn invalid_prefix(&self, _text: &str, _tools: &[ToolSpec]) -> bool {
        false
    }
    fn prepare(&self, request: &Request, chat: bool) -> Result<Prepared, &'static str>;
    fn pending_call(&self, _text: &str) -> Option<(usize, bool)> {
        None
    }
    fn correction(
        &self,
        _input: &mut Vec<u8>,
        _tools: &[ToolSpec],
        _reason: &str,
    ) -> Option<String> {
        None
    }
    fn correction_for_output(
        &self,
        input: &mut Vec<u8>,
        tools: &[ToolSpec],
        reason: &str,
        _output: &str,
    ) -> Option<String> {
        self.correction(input, tools, reason)
    }
    fn parse_calls(
        &self,
        _text: &str,
        _tools: &[ToolSpec],
        _id: u64,
        _length: bool,
    ) -> Result<Option<Vec<Value>>, &'static str> {
        Ok(None)
    }
}

pub struct PlainText;

impl Adapter for PlainText {
    fn prepare(&self, request: &Request, chat: bool) -> Result<Prepared, &'static str> {
        if request.enable_thinking == Some(true) || request.reasoning_effort.is_some() {
            return Err("thinking requires Qwen chat");
        }
        let limit = request.output_limit()?;
        if request.sampling(false)?.is_some() {
            return Err("sampling requires Qwen");
        }
        if request.tools.as_ref().is_some_and(|t| !t.is_empty()) || request.tool_choice.is_some() {
            return Err("this model does not support tools");
        }
        let input = match (&request.messages, &request.prompt, chat) {
            (None, Some(text), false) if !text.is_empty() => text.as_bytes().to_vec(),
            (Some(messages), None, true) if !messages.is_empty() => {
                let mut prompt = String::new();
                for msg in messages {
                    if !matches!(
                        msg.role.as_str(),
                        "user" | "system" | "assistant" | "developer"
                    ) || msg.tool_calls.is_some()
                        || msg.tool_call_id.is_some()
                    {
                        return Err("expected text messages");
                    }
                    let text = msg
                        .content
                        .as_ref()
                        .and_then(Value::as_str)
                        .ok_or("expected text content")?;
                    prompt.push_str(&format!("{}: {text}\n", msg.role));
                }
                prompt.push_str("assistant:");
                prompt.into_bytes()
            }
            _ => return Err("expected a nonempty prompt or chat messages for this endpoint"),
        };
        Ok(Prepared {
            sampling: None,
            images: vec![],
            thinking: None,
            input,
            limit,
            tools: vec![],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

impl Effort {
    pub fn reasoning_budget(self, limit: u32) -> u32 {
        let cap = match self {
            Self::Off => return 0,
            Self::Low => 2_048,
            Self::Medium | Self::High => 8_192,
            Self::Xhigh => 24_576,
        };
        if limit < 3 {
            return limit;
        }
        let reserve = (limit / 4).clamp(2, 2_048);
        cap.min(limit - reserve)
    }
}

impl Request {
    pub fn effort(&self) -> Result<Effort, &'static str> {
        match (self.enable_thinking, self.reasoning_effort) {
            (Some(enabled), Some(level)) if enabled == (level == Effort::Off) => {
                Err("enable_thinking conflicts with reasoning_effort")
            }
            (_, Some(level)) => Ok(level),
            (Some(true), None) => Ok(Effort::High),
            _ => Ok(Effort::Off),
        }
    }
    pub fn sampling(&self, thinking: bool) -> Result<Option<Sampling>, &'static str> {
        let temperature = self.temperature.unwrap_or(if thinking { 1.0 } else { 0.0 });
        let top_p = self.top_p.unwrap_or(if thinking { 0.95 } else { 0.8 });
        let top_k = self.top_k.unwrap_or(20);
        if !(0.0..=2.0).contains(&temperature) {
            return Err("temperature must be between 0 and 2");
        }
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err("top_p must be greater than 0 and at most 1");
        }
        if !(1..=256).contains(&top_k) {
            return Err("top_k must be between 1 and 256");
        }
        Ok((temperature > 0.0 && top_k > 1).then_some(Sampling {
            temperature,
            top_p,
            top_k,
            seed: self.seed,
        }))
    }
    pub fn output_limit(&self) -> Result<u32, &'static str> {
        self.output_limit_for(self.effort()?)
    }
    pub fn output_limit_for(&self, effort: Effort) -> Result<u32, &'static str> {
        if self.n.is_some_and(|n| n != 1) {
            return Err("only n=1 is supported");
        }
        if !self.stream && self.stream_options.is_some() {
            return Err("stream_options requires stream=true");
        }
        match self.max_tokens {
            Some(0) => Err("invalid max_tokens"),
            Some(limit) => Ok(limit),
            None => Ok(if effort == Effort::Off { 1024 } else { 8192 }),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Accepted for compatibility. Flash Next omits prior reasoning from the prompt.
    #[allow(dead_code)]
    pub preserve_thinking: Option<bool>,
    pub reasoning_effort: Option<Effort>,
    pub model: String,
    pub conversation_id: Option<String>,
    pub prompt: Option<String>,
    pub messages: Option<Vec<Message>>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
    pub n: Option<u32>,
    pub tools: Option<Vec<Tool>>,
    pub tool_choice: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: String,
    /// Accepted from clients and omitted from the next Flash Next prompt.
    #[allow(dead_code)]
    pub reasoning_content: Option<Value>,
    pub content: Option<Value>,
    pub tool_calls: Option<Vec<Call>>,
    pub tool_call_id: Option<String>,
}

#[derive(Deserialize)]
pub struct Call {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: Function,
}

#[derive(Deserialize)]
pub struct Function {
    pub name: String,
    pub arguments: String,
}

#[derive(Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: Value,
}

pub struct ToolSpec {
    pub name: String,
    pub parameters: Value,
}

pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub seed: Option<u64>,
}

pub struct Prepared {
    pub sampling: Option<Sampling>,
    pub images: Vec<image::RgbImage>,
    pub thinking: Option<Effort>,
    pub input: Vec<u8>,
    pub tools: Vec<ToolSpec>,
    pub limit: u32,
}
