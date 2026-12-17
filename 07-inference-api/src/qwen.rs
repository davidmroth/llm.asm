use crate::model::{Adapter, Effort, Prepared, Request, TokenKind};
use serde_json::{Value, json};
use std::collections::HashMap;

const MAX_INPUT: usize = 4 * 1024 * 1024;
pub const CONTEXT_TOKENS: u32 = 524_288;
pub const MODEL: &str = "qwen4-35b-a3b";

#[derive(Clone, Copy)]
pub enum Profile {
    Qwen,
    FlashNext,
    FlashNext512K,
}
pub use Profile::Qwen;

impl Profile {
    pub fn context(self) -> u32 {
        match self {
            Self::FlashNext => 262_144,
            Self::FlashNext512K | Self::Qwen => CONTEXT_TOKENS,
        }
    }

    pub fn expert_flag(self) -> Option<&'static str> {
        match self {
            Self::Qwen => None,
            Self::FlashNext => Some("--q2-gguf"),
            Self::FlashNext512K => Some("--q2-gguf-512k"),
        }
    }
}

#[test]
fn images_follow_content_order_across_messages() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    use image::{ImageFormat, RgbImage};
    let mut prompt = Prompt::default();
    let mut expected = Prompt::default();
    for (mime, format, w) in [
        ("png", ImageFormat::Png, 256),
        ("jpeg", ImageFormat::Jpeg, 288),
        ("webp", ImageFormat::WebP, 320),
    ] {
        let mut data = std::io::Cursor::new(vec![]);
        RgbImage::new(w, 256).write_to(&mut data, format).unwrap();
        let url = format!(
            "data:image/{mime};base64,{}",
            STANDARD.encode(data.into_inner())
        );
        let parts = json!([{"type":"text","text":"before"},{"type":"image_url","image_url":{"url":url}},{"type":"text","text":"after"}]);
        assert!(Prompt::default().content(Some(&parts), false).is_err());
        prompt.content(Some(&parts), true).unwrap();
        expected.text("before");
        expected.token(248053);
        for _ in 0..w / 4 {
            expected.token(248056);
        }
        expected.token(248054);
        expected.text("after");
    }
    assert_eq!(prompt.0, expected.0);
    assert_eq!(
        prompt.1.iter().map(RgbImage::width).collect::<Vec<_>>(),
        [256, 288, 320]
    );
}

#[derive(Default)]
struct Prompt(Vec<u8>, Vec<image::RgbImage>);

impl Prompt {
    fn token(&mut self, id: u32) {
        self.0.extend((id | 0x80000000).to_le_bytes());
    }

    fn text(&mut self, text: &str) {
        if !text.is_empty() {
            self.0.extend((text.len() as u32).to_le_bytes());
            self.0.extend(text.as_bytes());
        }
    }

    fn start(&mut self, role: &str) {
        self.token(248045);
        match role {
            "assistant" => self.token(74455),
            "user" => self.token(846),
            _ => self.text(role),
        }
        self.token(198);
    }

    fn end(&mut self) {
        self.token(248046);
        self.token(198);
    }

    fn content(&mut self, content: Option<&Value>, vision: bool) -> Result<(), &'static str> {
        match content {
            Some(Value::String(text)) => self.text(text),
            Some(Value::Array(parts)) if !parts.is_empty() => {
                for part in parts {
                    if part["type"] == "image_url" && vision {
                        let url = part["image_url"]["url"]
                            .as_str()
                            .ok_or("invalid image_url")?;
                        let image = crate::vision::decode(url, &self.1)?;
                        self.token(248053);
                        for _ in 0..image.width() * image.height() / 1024 {
                            self.token(248056);
                        }
                        self.token(248054);
                        self.1.push(image);
                        continue;
                    }
                    if part["type"] != "text" {
                        return Err("unsupported content part or vision disabled");
                    }
                    self.text(part["text"].as_str().ok_or("invalid text part")?);
                }
            }
            _ => return Err("expected message content"),
        }
        Ok(())
    }
}

impl Adapter for Profile {
    fn vision(&self) -> bool {
        matches!(self, Self::Qwen)
            && std::env::var_os("QWEN4_VISION_BIN").is_some()
            && std::env::var_os("QWEN4_VISION_WEIGHTS").is_some()
    }
    fn reasoning_variants(&self) -> &'static [(&'static str, Effort)] {
        if !matches!(self, Self::Qwen) {
            return &[];
        }
        &[
            ("qwen4-35b-a3b-none", Effort::Off),
            ("qwen4-35b-a3b-low", Effort::Low),
            ("qwen4-35b-a3b-high", Effort::High),
            ("qwen4-35b-a3b-xhigh", Effort::Xhigh),
        ]
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn context_limit(&self) -> Option<u32> {
        Some(self.context())
    }

    fn close_thinking_token(&self) -> Option<u32> {
        Some(248069)
    }

    fn classify_token(&self, bytes: &[u8]) -> TokenKind {
        match bytes {
            b"<think>" => TokenKind::ThinkStart,
            b"</think>" => TokenKind::ThinkEnd,
            b"<tool_call>" => TokenKind::ToolCallStart,
            _ => TokenKind::Text,
        }
    }

    fn prepare(&self, request: &Request, chat: bool) -> Result<Prepared, &'static str> {
        let effort = request.effort()?;
        let limit = request.output_limit()?;
        if !(1..self.context()).contains(&limit) {
            return Err("invalid max_tokens");
        }
        let mut p = Prompt::default();
        let mut names = vec![];
        if chat {
            let messages = request.messages.as_deref().ok_or("messages required")?;
            if messages.is_empty() || request.prompt.is_some() {
                return Err("expected nonempty messages, not prompt");
            }
            if !matches!(request.tool_choice.as_deref(), None | Some("auto" | "none")) {
                return Err("tool_choice must be auto or none");
            }
            let tools = request.tools.as_deref().unwrap_or_default();
            p.start("system");
            p.text(match effort {
                Effort::Off => "Reasoning effort is set to off.",
                Effort::Low => "Reasoning effort is set to low.",
                Effort::High => "Reasoning effort is set to high.",
                Effort::Xhigh => "Reasoning effort is set to xhigh.",
            });
            if !tools.is_empty() && request.tool_choice.as_deref() != Some("none") {
                p.text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                for tool in tools {
                    let name = tool.function["name"]
                        .as_str()
                        .ok_or("missing function name")?;
                    if tool.kind != "function"
                        || name.is_empty()
                        || name.len() > 64
                        || !name
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
                    {
                        return Err("invalid function tool");
                    }
                    if names.iter().any(|n| n == name) {
                        return Err("duplicate function name");
                    }
                    names.push(name.to_owned());
                    p.text(&json!({"type":"function","function":tool.function}).to_string());
                    p.token(198);
                }
                p.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
                p.token(248058);
                p.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
                p.token(248059);
            }
            p.end();
            let mut calls = HashMap::new();
            let mut results = Vec::new();
            for msg in messages {
                let role = msg.role.as_str();
                if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
                    return Err("unknown message role");
                }
                if role != "tool" && (!calls.is_empty() || msg.tool_call_id.is_some()) {
                    return Err("expected matching tool results");
                }
                if role != "assistant" && msg.tool_calls.is_some() {
                    return Err("only assistant messages can contain tool_calls");
                }
                if role == "tool" {
                    let id = msg.tool_call_id.as_deref().ok_or("tool_call_id required")?;
                    let index = calls.remove(id).ok_or("unknown tool_call_id")?;
                    results.push((index, msg.content.as_ref()));
                    if calls.is_empty() {
                        results.sort_unstable_by_key(|r| r.0);
                        for (_, content) in results.drain(..) {
                            p.start("tool");
                            p.content(content, self.vision())?;
                            p.token(198);
                            p.end();
                        }
                    }
                    continue;
                } else {
                    p.start(if role == "developer" { "system" } else { role });
                    if role == "assistant" {
                        p.token(248068);
                        p.token(248069);
                    }
                    let history = msg.tool_calls.as_deref().unwrap_or_default();
                    if msg.content.is_some() || history.is_empty() {
                        p.content(msg.content.as_ref(), role == "user" && self.vision())?;
                    }
                    for (index, call) in history.iter().enumerate() {
                        let f = &call.function;
                        let args: Value = serde_json::from_str(&f.arguments)
                            .map_err(|_| "invalid tool arguments")?;
                        if call.kind != "function"
                            || !args.is_object()
                            || calls.insert(call.id.as_str(), index).is_some()
                        {
                            return Err("invalid tool call");
                        }
                        p.token(248058);
                        if let Some(fields) = args.as_object().filter(|fields| {
                            fields.iter().all(|(key, v)| {
                                !key.contains(['<', '>', '\n'])
                                    && !v.as_str().is_some_and(|s| s.contains("</parameter>"))
                            }) && !f.name.contains(['<', '>', '\n'])
                        }) {
                            p.text(&format!("\n<function={}>\n", f.name));
                            for (key, value) in fields {
                                p.text(&format!("<parameter={key}>\n"));
                                if let Some(text) = value.as_str() {
                                    p.text(text);
                                } else {
                                    p.text(&value.to_string());
                                }
                                p.text("\n</parameter>\n");
                            }
                            p.text("</function>\n");
                        } else {
                            p.text(&json!({"name":f.name,"arguments":args}).to_string());
                        }
                        p.token(248059);
                    }
                }
                p.end();
            }
            if !calls.is_empty() {
                return Err("missing tool results");
            }
            p.start("assistant");
            p.token(248068);
            if effort == Effort::Off {
                p.token(248069);
            }
        } else {
            if effort != Effort::Off || request.reasoning_effort.is_some() {
                return Err("thinking requires Qwen chat");
            }
            if request.messages.is_some()
                || request.tools.is_some()
                || request.tool_choice.is_some()
            {
                return Err("use chat completions for messages and tools");
            }
            p.text(request.prompt.as_deref().ok_or("prompt required")?);
        }
        if p.0.is_empty() || p.0.len() > MAX_INPUT {
            return Err("empty prompt or prompt exceeds 4 MiB");
        }
        p.0.extend(0u32.to_le_bytes());
        p.0.shrink_to_fit();
        Ok(Prepared {
            sampling: request.sampling(effort != Effort::Off)?,
            images: p.1,
            thinking: chat.then_some(effort),
            input: p.0,
            names,
            limit,
        })
    }

    fn correction(&self, input: &mut Vec<u8>, names: &[String], reason: &str) -> Option<String> {
        let mut suffix = Prompt::default();
        suffix.end();
        suffix.start("user");
        suffix.text(&format!(
            "Tool format error: {reason}. Return only a corrected function call. Choose from: {}.",
            names.join(", ")
        ));
        suffix.end();
        suffix.start("assistant");
        for token in [248068, 248069, 248058] {
            suffix.token(token);
        }
        let prefix = if let [name] = names {
            format!("\n<function={name}>\n")
        } else {
            "\n<function=".to_owned()
        };
        suffix.text(&prefix);
        if input.len() + suffix.0.len() > MAX_INPUT {
            return None;
        }
        input.truncate(input.len() - 4);
        input.extend(suffix.0);
        input.extend(0u32.to_le_bytes());
        Some(format!("<tool_call>{prefix}"))
    }

    fn pending_call(&self, text: &str) -> Option<(usize, bool)> {
        if text.starts_with('{') {
            return Some((0, true));
        }
        text.find("<tool_call>").map(|i| (i, true)).or_else(|| {
            text.rfind('<')
                .filter(|&i| "<tool_call>".starts_with(&text[i..]))
                .map(|i| (i, false))
        })
    }

    fn invalid_prefix(&self, text: &str, names: &[String]) -> bool {
        let Some(body) = text.strip_prefix("<tool_call>") else {
            return false;
        };
        let Some(name) = body.trim_start().strip_prefix("<function=") else {
            return false;
        };
        match name.split_once('>') {
            Some((name, _)) => !names.iter().any(|n| n == name),
            None => !names.iter().any(|n| n.starts_with(name)),
        }
    }

    fn parse_calls(
        &self,
        text: &str,
        names: &[String],
        id: u64,
        length: bool,
    ) -> Result<Option<Vec<Value>>, &'static str> {
        if !names.is_empty() && text.starts_with('{') {
            if let Ok(value) = serde_json::from_str::<Value>(text)
                && value.get("name").is_some()
                && value.get("arguments").is_some()
            {
                return Err("missing tool_call tags");
            }
            return Ok(None);
        }
        if self.invalid_prefix(text, names) {
            return Err("undeclared function name");
        }
        let Some(start) = text.find("<tool_call>").filter(|_| !names.is_empty()) else {
            return Ok(None);
        };
        let mut rest = text[start..].trim_end();
        if length {
            return Err("truncated tool call");
        }
        let mut calls = vec![];
        while !rest.is_empty() {
            // The model sometimes repeats the opening token or emits EOS instead
            // of a closing token. Never accept partial JSON or trailing prose.
            let body = rest
                .strip_prefix("<tool_call>")
                .ok_or("malformed tool call")?
                .trim_start();
            let body = body.strip_prefix("<tool_call>").unwrap_or(body);
            let (call, tail) = if let Some(native) = body.trim_start().strip_prefix("<function=") {
                native_call(native)?
            } else {
                let mut parser = serde_json::Deserializer::from_str(body).into_iter::<Value>();
                let call = parser
                    .next()
                    .ok_or("missing tool call")?
                    .map_err(|_| "invalid tool call JSON")?;
                (call, &body[parser.byte_offset()..])
            };
            let tail = tail.trim_start();
            let next = if tail.is_empty() {
                tail
            } else {
                tail.strip_prefix("</tool_call>")
                    .ok_or("malformed tool call")?
            };
            let name = call["name"].as_str().ok_or("missing tool name")?;
            if !names.iter().any(|n| n == name) || !call["arguments"].is_object() {
                return Err("undeclared tool or invalid arguments");
            }
            calls.push(
                json!({"id":format!("call_{id}_{}",calls.len()),"type":"function",
            "function":{"name":name,"arguments":call["arguments"].to_string()}}),
            );
            rest = next.trim_start();
        }
        Ok(Some(calls))
    }
}

fn native_call(body: &str) -> Result<(Value, &str), &'static str> {
    let (name, mut rest) = body.split_once('>').ok_or("invalid function tag")?;
    let mut args = serde_json::Map::new();
    while let Some(param) = rest.trim_start().strip_prefix("<parameter=") {
        let (key, value) = param.split_once('>').ok_or("invalid parameter tag")?;
        let (value, next) = value
            .split_once("</parameter>")
            .ok_or("missing parameter end")?;
        let value = value
            .strip_prefix("\r\n")
            .or_else(|| value.strip_prefix('\n'))
            .unwrap_or(value);
        let value = value
            .strip_suffix("\r\n")
            .or_else(|| value.strip_suffix('\n'))
            .unwrap_or(value);
        if key.is_empty()
            || key.contains('<')
            || value.contains("<parameter=")
            || args.insert(key.to_owned(), json!(value)).is_some()
        {
            return Err("invalid or duplicate parameter");
        }
        rest = next;
    }
    let tail = rest
        .trim_start()
        .strip_prefix("</function>")
        .ok_or("missing function end")?;
    Ok((json!({"name":name,"arguments":args}), tail))
}
