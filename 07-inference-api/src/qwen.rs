use crate::model::{Adapter, Effort, Prepared, Request, TokenKind, ToolSpec};
use serde_json::{Value, json};
use std::collections::HashMap;

const MAX_INPUT: usize = 4 * 1024 * 1024;
const MAX_WIRE_INPUT: usize = 8 * 1024 * 1024;
pub const CONTEXT_TOKENS: u32 = 524_288;
pub const MODEL: &str = "qwen4-35b-a3b";

#[derive(Clone, Copy)]
pub enum Profile {
    Qwen,
    FlashNext,
    FlashNext512K,
    /// Host-cached Q4_0 experts on both GPUs. The worker still reports the
    /// full 524288-token context; only the expert residency changes.
    FlashNextQ4,
}
pub use Profile::Qwen;

fn has_image(content: Option<&Value>) -> bool {
    matches!(content, Some(Value::Array(parts)) if parts.iter().any(|part| part["type"] == "image_url"))
}

fn raw_text(content: Option<&Value>) -> Result<String, &'static str> {
    match content {
        None => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.to_owned()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if part["type"] != "text" {
                    return Err("unsupported content part or vision disabled");
                }
                text.push_str(part["text"].as_str().ok_or("invalid text part")?);
            }
            Ok(text)
        }
        _ => Err("expected message content"),
    }
}

fn trimmed(content: Option<&Value>) -> Result<String, &'static str> {
    Ok(raw_text(content)?.trim().to_owned())
}

fn tool_response_text(content: Option<&Value>) -> Result<String, &'static str> {
    Ok(raw_text(content)?.trim_matches(['\r', '\n']).to_owned())
}

fn spaced_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(spaced_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(k, v)| format!("{}: {}", json!(k), spaced_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => value.to_string(),
    }
}

impl Profile {
    pub fn vision_config(self) -> (&'static str, &'static str, usize) {
        match self {
            Self::Qwen => ("QWEN4_VISION_BIN", "QWEN4_VISION_WEIGHTS", 2048),
            Self::FlashNext | Self::FlashNext512K | Self::FlashNextQ4 => {
                ("FLASH_NEXT_VISION_BIN", "FLASH_NEXT_VISION_WEIGHTS", 2560)
            }
        }
    }

    pub fn context(self) -> u32 {
        match self {
            Self::FlashNext => 262_144,
            Self::FlashNext512K | Self::FlashNextQ4 | Self::Qwen => CONTEXT_TOKENS,
        }
    }

    pub fn expert_flag(self) -> Option<&'static str> {
        match self {
            Self::Qwen => None,
            Self::FlashNext => Some("--q2-gguf"),
            Self::FlashNext512K => Some("--q2-gguf-512k"),
            Self::FlashNextQ4 => Some("--dual-gpu"),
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
struct Prompt(Vec<u8>, Vec<image::RgbImage>, usize);

impl Prompt {
    fn thinking(&mut self, reasoning: Option<&str>) {
        self.token(248068);
        if let Some(text) = reasoning {
            self.text(&format!("\n{}\n", text.trim()));
            self.token(248069);
            self.text("\n\n");
        } else {
            self.token(198);
        }
    }

    fn token(&mut self, id: u32) {
        self.0.extend((id | 0x80000000).to_le_bytes());
        self.2 += 1;
    }

    fn text(&mut self, text: &str) {
        for piece in crate::pretokenize::split(text) {
            self.0.extend((piece.len() as u32).to_le_bytes());
            self.0.extend(piece.as_bytes());
            self.2 += piece.len();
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

const THINK_START: u32 = 248068;
const THINK_END: u32 = 248069;
const NEWLINE: u32 = 198;

fn special_token(word: u32) -> Option<u32> {
    (word & 0x8000_0000 != 0).then_some(word & 0x7fff_ffff)
}

fn trailing_token(input: &[u8]) -> Option<u32> {
    let bytes = input.get(input.len().checked_sub(4)?..)?;
    special_token(u32::from_le_bytes(bytes.try_into().ok()?))
}

fn pop_token(input: &mut Vec<u8>, expected: u32) -> bool {
    if trailing_token(input) != Some(expected) {
        return false;
    }
    input.truncate(input.len() - 4);
    true
}

fn pop_terminator(input: &mut Vec<u8>) -> bool {
    if input.len() < 4 || input[input.len() - 4..] != 0u32.to_le_bytes() {
        return false;
    }
    input.truncate(input.len() - 4);
    true
}

fn push_token(input: &mut Vec<u8>, id: u32) {
    input.extend((id | 0x8000_0000).to_le_bytes());
}

fn close_generation_thinking(input: &mut Vec<u8>, flash: bool) {
    let had_terminator = pop_terminator(input);
    if flash {
        let opened_with_newline = pop_token(input, NEWLINE);
        if opened_with_newline && pop_token(input, THINK_START) {
            let mut closed = Prompt::default();
            closed.thinking(Some(""));
            input.extend(closed.0);
        } else if opened_with_newline {
            push_token(input, NEWLINE);
        }
    } else if trailing_token(input) == Some(THINK_START) {
        push_token(input, THINK_END);
    }
    if had_terminator {
        input.extend(0u32.to_le_bytes());
    }
}

impl Adapter for Profile {
    fn flash_next(&self) -> bool {
        !matches!(self, Self::Qwen)
    }
    fn vision(&self) -> bool {
        let (bin, weights, _) = self.vision_config();
        [bin, weights]
            .iter()
            .all(|key| std::env::var_os(key).is_some_and(|v| !v.is_empty()))
    }
    fn reasoning_variants(&self) -> &'static [(&'static str, Effort)] {
        if !matches!(self, Self::Qwen) {
            return &[
                ("qwen3.8-flash-next-none", Effort::Off),
                ("qwen3.8-flash-next-low", Effort::Low),
                ("qwen3.8-flash-next-medium", Effort::Medium),
                ("qwen3.8-flash-next-xhigh", Effort::Xhigh),
            ];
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

    fn thinking_wrap_up_tokens(&self) -> &'static [u32] {
        // Official Qwen wrap-up, tokenized with the Flash Next / Qwen4 vocab:
        // "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."
        &[
            271, 79939, 279, 6973, 854, 539, 279, 1156, 11, 353, 599, 310, 2873, 279, 6093, 3018,
            383, 279, 7047, 5774, 1381, 13,
        ]
    }

    fn close_generation_thinking(&self, input: &mut Vec<u8>) {
        close_generation_thinking(input, self.flash_next());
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
        let flash = chat && self.flash_next();
        let mut effort = request.effort()?;
        if flash && request.reasoning_effort.is_none() && request.enable_thinking != Some(false) {
            effort = Effort::Medium;
        }
        if flash && effort == Effort::High || !flash && effort == Effort::Medium {
            return Err("unsupported reasoning effort for this model");
        }
        let limit = request.output_limit_for(effort)?;
        if !(1..self.context()).contains(&limit) {
            return Err("invalid max_tokens");
        }
        let mut p = Prompt::default();
        let mut specs = vec![];
        if chat {
            let messages = request.messages.as_deref().ok_or("messages required")?;
            if messages.is_empty() || request.prompt.is_some() {
                return Err("expected nonempty messages, not prompt");
            }
            if !matches!(request.tool_choice.as_deref(), None | Some("auto" | "none")) {
                return Err("tool_choice must be auto or none");
            }
            let tools = request.tools.as_deref().unwrap_or_default();
            let mut last_query = None;
            let mut system = String::new();
            let has_tools = !tools.is_empty() && request.tool_choice.as_deref() != Some("none");
            if flash {
                for (i, msg) in messages.iter().enumerate() {
                    match msg.role.as_str() {
                        "system" | "developer" if i == 0 => system = trimmed(msg.content.as_ref())?,
                        "system" | "developer" => return Err("system message must be first"),
                        "user" if has_image(msg.content.as_ref()) => last_query = Some(i),
                        "user" => {
                            let text = trimmed(msg.content.as_ref())?;
                            if !(text.starts_with("<tool_response>")
                                && text.ends_with("</tool_response>"))
                            {
                                last_query = Some(i);
                            }
                        }
                        _ => {}
                    }
                }
                if last_query.is_none() {
                    return Err("missing user query");
                }
            }
            let instruction = match effort {
                Effort::Off if flash => "",
                Effort::Medium if flash => {
                    "Reasoning effort is set to medium. Think through the task, then answer or call a tool without unnecessary extra steps."
                }
                Effort::Medium => "",
                Effort::Low if flash => {
                    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration."
                }
                Effort::Xhigh if flash => {
                    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
                }
                Effort::Off => "Reasoning effort is set to off.",
                Effort::Low => "Reasoning effort is set to low.",
                Effort::High => "Reasoning effort is set to high.",
                Effort::Xhigh => "Reasoning effort is set to xhigh.",
            };
            let has_system = has_tools || !instruction.is_empty() || !system.is_empty();
            if has_system {
                p.start("system");
                p.text(instruction);
            }
            if has_tools {
                if flash {
                    if !instruction.is_empty() {
                        p.text("\n\n");
                    }
                    p.text("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
                } else {
                    p.text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                }
                let mut ordered: Vec<_> = tools.iter().collect();
                ordered.sort_by_key(|tool| tool.function["name"].as_str());
                for tool in ordered {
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
                    if specs.last().is_some_and(|s: &ToolSpec| s.name == name) {
                        return Err("duplicate function name");
                    }
                    specs.push(ToolSpec {
                        name: name.to_owned(),
                        parameters: tool.function["parameters"].clone(),
                    });
                    if flash {
                        p.text(&format!(
                            "{{\"type\": \"function\", \"function\": {}}}",
                            spaced_json(&tool.function)
                        ));
                    } else {
                        let mut schema = json!({"type":"function","function":tool.function});
                        schema.sort_all_objects();
                        p.text(&schema.to_string());
                    }
                    p.token(198);
                }
                if flash {
                    p.text("</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n");
                    p.token(248058);
                    p.text("\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n");
                    p.token(248059);
                    p.text("\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ");
                    p.token(248058);
                    p.token(248059);
                    p.text(" XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
                } else {
                    p.text(
                        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                    );
                    p.token(248058);
                    p.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
                    p.token(248059);
                }
            }
            if !system.is_empty() {
                if has_tools || !instruction.is_empty() {
                    p.text("\n\n");
                }
                p.text(&system);
            }
            if has_system {
                p.end();
            }
            let mut calls = HashMap::new();
            let mut results = Vec::new();
            for (i, msg) in messages.iter().enumerate() {
                let role = msg.role.as_str();
                if flash && matches!(role, "system" | "developer") {
                    continue;
                }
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
                        if flash {
                            p.start("user");
                            for (j, (_, content)) in results.drain(..).enumerate() {
                                if j != 0 {
                                    p.token(198);
                                }
                                p.token(248066);
                                if has_image(content) {
                                    p.token(198);
                                    p.content(content, self.vision())?;
                                    p.token(198);
                                } else {
                                    p.text(&format!("\n{}\n", tool_response_text(content)?));
                                }
                                p.token(248067);
                            }
                            p.end();
                            continue;
                        }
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
                    if role == "assistant" && flash {
                        if request.preserve_thinking != Some(false) || Some(i) > last_query {
                            p.thinking(Some(
                                msg.reasoning_content
                                    .as_ref()
                                    .and_then(Value::as_str)
                                    .unwrap_or(""),
                            ));
                        }
                    } else if role == "assistant" {
                        p.token(248068);
                        p.token(248069);
                    }
                    let history = msg.tool_calls.as_deref().unwrap_or_default();
                    if flash && role == "user" && has_image(msg.content.as_ref()) {
                        p.content(msg.content.as_ref(), self.vision())?;
                    } else if flash {
                        let content = trimmed(msg.content.as_ref())?;
                        p.text(&content);
                        if !content.is_empty() && !history.is_empty() {
                            p.text("\n\n");
                        }
                    } else if msg.content.is_some() || history.is_empty() {
                        p.content(msg.content.as_ref(), role == "user" && self.vision())?;
                    }
                    for (index, call) in history.iter().enumerate() {
                        let f = &call.function;
                        let mut args: Value = serde_json::from_str(&f.arguments)
                            .map_err(|_| "invalid tool arguments")?;
                        if !flash {
                            args.sort_all_objects();
                        }
                        if call.kind != "function"
                            || !args.is_object()
                            || calls.insert(call.id.as_str(), index).is_some()
                        {
                            return Err("invalid tool call");
                        }
                        if flash && index > 0 {
                            p.token(198);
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
                                } else if flash {
                                    p.text(&spaced_json(value));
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
            if flash {
                p.thinking((effort == Effort::Off).then_some(""));
            } else {
                p.token(248068);
                if effort == Effort::Off {
                    p.token(248069);
                }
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
        if p.0.is_empty() || p.2 > MAX_INPUT || p.0.len() > MAX_WIRE_INPUT {
            return Err("empty prompt or prompt exceeds limit");
        }
        p.0.extend(0u32.to_le_bytes());
        p.0.shrink_to_fit();
        Ok(Prepared {
            sampling: request.sampling(effort != Effort::Off)?,
            images: p.1,
            thinking: chat.then_some(effort),
            input: p.0,
            tools: specs,
            limit,
        })
    }

    fn correction(&self, input: &mut Vec<u8>, tools: &[ToolSpec], reason: &str) -> Option<String> {
        let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
        let mut suffix = Prompt::default();
        suffix.end();
        suffix.start("user");
        suffix.text(&format!(
            "Tool format error: {reason}. Return only a corrected function call. Choose from: {}.",
            names.join(", ")
        ));
        suffix.end();
        suffix.start("assistant");
        if self.flash_next() {
            suffix.thinking(Some(""));
        } else {
            suffix.token(248068);
            suffix.token(248069);
        }
        suffix.token(248058);
        let prefix = if let [name] = names.as_slice() {
            format!("\n<function={name}>\n")
        } else {
            "\n<function=".to_owned()
        };
        suffix.text(&prefix);
        if input.len() + suffix.0.len() > MAX_WIRE_INPUT {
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

    fn invalid_prefix(&self, text: &str, tools: &[ToolSpec]) -> bool {
        let Some(body) = text.strip_prefix("<tool_call>") else {
            return false;
        };
        let Some(name) = body.trim_start().strip_prefix("<function=") else {
            return false;
        };
        match name.split_once('>') {
            Some((name, _)) => !tools.iter().any(|t| t.name == name.trim()),
            None => !tools.iter().any(|t| t.name.starts_with(name.trim())),
        }
    }

    fn parse_calls(
        &self,
        text: &str,
        tools: &[ToolSpec],
        id: u64,
        length: bool,
    ) -> Result<Option<Vec<Value>>, &'static str> {
        if !tools.is_empty() && text.starts_with('{') {
            if let Ok(value) = serde_json::from_str::<Value>(text)
                && value.get("name").is_some()
                && value.get("arguments").is_some()
            {
                return Err("missing tool_call tags");
            }
            return Ok(None);
        }
        if self.invalid_prefix(text, tools) {
            return Err("undeclared function name");
        }
        let Some(start) = text.find("<tool_call>").filter(|_| !tools.is_empty()) else {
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
            let (mut call, tail) =
                if let Some(native) = body.trim_start().strip_prefix("<function=") {
                    native_call(native, tools)?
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
            let spec = tools
                .iter()
                .find(|t| t.name == name)
                .ok_or("undeclared function name")?;
            let args = call["arguments"]
                .as_object_mut()
                .ok_or("invalid tool arguments")?;
            for (key, value) in args {
                let schema = &spec.parameters["properties"][key.as_str()];
                if matches!(schema["type"].as_str(), Some("array" | "object"))
                    && let Some(encoded) = value.as_str()
                {
                    *value = serde_json::from_str(encoded)
                        .map_err(|_| "invalid structured tool argument")?;
                }
            }
            validate_argument(&call["arguments"], &spec.parameters)?;
            if spec.name == "write"
                && (spec.parameters["properties"].get("path").is_some()
                    || spec.parameters["properties"].get("file_path").is_some())
            {
                validate_write(&call["arguments"])?;
            }
            calls.push(
                json!({"id":format!("call_{id}_{}",calls.len()),"type":"function",
            "function":{"name":spec.name,"arguments":call["arguments"].to_string()}}),
            );
            rest = next.trim_start();
        }
        Ok(Some(calls))
    }
}

fn validate_write(args: &Value) -> Result<(), &'static str> {
    let Some(content) = args["content"]
        .as_str()
        .or_else(|| args["contents"].as_str())
    else {
        return Ok(());
    };
    let Some(path) = args["path"].as_str().or_else(|| args["file_path"].as_str()) else {
        return Err("missing write path");
    };
    if path.trim().is_empty() {
        return Err("empty write path");
    }
    // Reject a cut-off class declaration, not arbitrary '<' in source or JSX.
    if path.ends_with(".ts") || path.ends_with(".tsx") {
        let mut lines = content
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .peekable();
        while let Some(line) = lines.next() {
            if line
                .trim_start_matches("export ")
                .trim_start_matches("default ")
                .trim_start_matches("abstract ")
                .starts_with("class ")
                && line.contains(" implements ")
                && (line.ends_with('<') || line.ends_with("<\"") || line.ends_with("<'"))
                && lines
                    .peek()
                    .is_none_or(|next| next.ends_with(';') && !next.contains('>'))
            {
                return Err("incomplete TypeScript implements clause in write");
            }
        }
    }
    Ok(())
}

fn parameter_start(text: &str) -> Option<(&str, &str)> {
    if let Some(param) = text.strip_prefix("<parameter=") {
        return param.split_once('>');
    }
    text.strip_prefix("<parameter name=\"")?.split_once("\">")
}

fn parameter_body(text: &str) -> Result<(&str, &str), &'static str> {
    // Code and documentation can themselves contain complete parameter examples.
    let mut depth = 0;
    for (i, _) in text.match_indices('<') {
        let tag = &text[i..];
        if tag.starts_with("<parameter=") || tag.starts_with("<parameter name=\"") {
            depth += 1;
        } else if let Some(after) = tag.strip_prefix("</parameter>") {
            if depth > 0 {
                depth -= 1;
                continue;
            }
            let next = after.trim_start();
            if parameter_start(next).is_some() || next.starts_with("</function>") {
                return Ok((&text[..i], after));
            }
        }
    }
    Err("missing parameter end")
}

fn validate_argument(value: &Value, schema: &Value) -> Result<(), &'static str> {
    let valid = match schema["type"].as_str() {
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("string") => value.is_string(),
        Some("null") => value.is_null(),
        _ => true,
    };
    if !valid {
        return Err("incorrect tool argument type");
    }
    if let Some(fields) = value.as_object() {
        for key in schema["required"].as_array().into_iter().flatten() {
            if !fields.contains_key(key.as_str().ok_or("invalid required property")?) {
                return Err("missing required tool argument");
            }
        }
        for (key, field) in fields {
            if let Some(property) = schema["properties"].get(key) {
                validate_argument(field, property)?;
            } else if schema["additionalProperties"] == false {
                return Err("unexpected tool argument");
            }
        }
    } else if let Some(items) = value.as_array() {
        if (items.len() as u64) < schema["minItems"].as_u64().unwrap_or(0) {
            return Err("too few tool argument items");
        }
        if let Some(item_schema) = schema.get("items") {
            for item in items {
                validate_argument(item, item_schema)?;
            }
        }
    } else if let Some(text) = value.as_str()
        && let Some(min) = schema["minLength"].as_u64()
        && (text.chars().count() as u64) < min
    {
        return Err("tool argument too short");
    }
    Ok(())
}

fn native_call<'a>(body: &'a str, tools: &[ToolSpec]) -> Result<(Value, &'a str), &'static str> {
    let (name, mut rest) = body.split_once('>').ok_or("invalid function tag")?;
    let name = name.trim();
    let spec = tools
        .iter()
        .find(|t| t.name == name)
        .ok_or("undeclared function name")?;
    let mut args = serde_json::Map::new();
    while let Some((key, value)) = parameter_start(rest.trim_start()) {
        let key = key.trim();
        let (value, next) = parameter_body(value)?;
        let value = value
            .strip_prefix("\r\n")
            .or_else(|| value.strip_prefix('\n'))
            .unwrap_or(value);
        let value = value
            .strip_suffix("\r\n")
            .or_else(|| value.strip_suffix('\n'))
            .unwrap_or(value);
        let argument = match spec.parameters["properties"][key]["type"].as_str() {
            Some("integer" | "number" | "boolean" | "array" | "object" | "null") => {
                serde_json::from_str(value).map_err(|_| "invalid typed tool argument")?
            }
            _ => Value::String(value.to_owned()),
        };
        if key.is_empty()
            || key.contains(['<', '>', '\n', '\r'])
            || args.insert(key.to_owned(), argument).is_some()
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
