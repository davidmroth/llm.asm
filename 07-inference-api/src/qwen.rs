use crate::model::{Adapter, Prepared, Request};
use serde_json::{Value, json};
use std::collections::HashMap;

const MAX_INPUT: usize = 4 * 1024 * 1024;
pub const MODEL: &str = "qwen4-35b-a3b";

pub struct Qwen;

#[derive(Default)]
struct Prompt(Vec<u8>);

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

    fn content(&mut self, content: Option<&Value>) -> Result<(), &'static str> {
        match content {
            Some(Value::String(text)) => self.text(text),
            Some(Value::Array(parts)) if !parts.is_empty() => {
                for part in parts {
                    if part["type"] != "text" {
                        return Err("only text content is supported");
                    }
                    self.text(part["text"].as_str().ok_or("invalid text part")?);
                }
            }
            _ => return Err("expected message content"),
        }
        Ok(())
    }
}

impl Adapter for Qwen {
    fn prepare(&self, request: &Request, chat: bool) -> Result<Prepared, &'static str> {
        let limit = request.max_tokens.unwrap_or(1024);
        if !(1..524288).contains(&limit) {
            return Err("invalid max_tokens");
        }
        if request.temperature.is_some_and(|t| t != 0.)
            || request.top_p.is_some_and(|p| p != 1.)
            || request.n.is_some_and(|n| n != 1)
        {
            return Err("only greedy generation (temperature=0, top_p=1, n=1) is supported");
        }
        if !request.stream && request.stream_options.is_some() {
            return Err("stream_options requires stream=true");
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
            if !tools.is_empty() && request.tool_choice.as_deref() != Some("none") {
                p.start("system");
                p.text("You can call the following functions:\n<tools>\n");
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
                    names.push(name.to_owned());
                    p.text(&tool.function.to_string());
                    p.token(198);
                }
                p.text("</tools>\nTo use a function, return only one or more calls in this exact format: ");
                p.token(248058);
                p.text(r#"{"name":"function_name","arguments":{"key":"value"}}"#);
                p.token(248059);
                p.text(" After receiving a tool response, use it to answer the user.");
                p.end();
            }
            let mut calls = HashMap::new();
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
                p.start(match role {
                    "tool" => "user",
                    "developer" => "system",
                    _ => role,
                });
                if role == "tool" {
                    let id = msg.tool_call_id.as_deref().ok_or("tool_call_id required")?;
                    let name = calls.remove(id).ok_or("unknown tool_call_id")?;
                    p.token(248066);
                    p.text(&format!("{name}: "));
                    p.content(msg.content.as_ref())?;
                    p.token(248067);
                } else {
                    let history = msg.tool_calls.as_deref().unwrap_or_default();
                    if msg.content.is_some() || history.is_empty() {
                        p.content(msg.content.as_ref())?;
                    }
                    for call in history {
                        let f = &call.function;
                        let args: Value = serde_json::from_str(&f.arguments)
                            .map_err(|_| "invalid tool arguments")?;
                        if call.kind != "function"
                            || !args.is_object()
                            || calls.insert(call.id.as_str(), &f.name).is_some()
                        {
                            return Err("invalid tool call");
                        }
                        p.token(248058);
                        p.text(&json!({"name":f.name,"arguments":args}).to_string());
                        p.token(248059);
                    }
                }
                p.end();
            }
            if !calls.is_empty() {
                return Err("missing tool results");
            }
            p.start("assistant");
            for id in [248068, 271, 248069, 271] {
                p.token(id);
            }
        } else {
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
            input: p.0,
            names,
            limit,
        })
    }

    fn pending_call(&self, text: &str) -> Option<(usize, bool)> {
        text.find("<tool_call>").map(|i| (i, true)).or_else(|| {
            text.rfind('<')
                .filter(|&i| "<tool_call>".starts_with(&text[i..]))
                .map(|i| (i, false))
        })
    }

    fn parse_calls(
        &self,
        text: &str,
        names: &[String],
        id: u64,
        length: bool,
    ) -> Result<Option<Vec<Value>>, &'static str> {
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
