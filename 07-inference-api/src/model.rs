use serde::Deserialize;
use serde_json::Value;

pub trait Adapter: Sync {
    fn prepare(&self, request: &Request, chat: bool) -> Result<Prepared, &'static str>;
    fn pending_call(&self, text: &str) -> Option<(usize, bool)>;
    fn parse_calls(
        &self,
        text: &str,
        names: &[String],
        id: u64,
        length: bool,
    ) -> Result<Option<Vec<Value>>, &'static str>;
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub model: String,
    pub prompt: Option<String>,
    pub messages: Option<Vec<Message>>,
    #[serde(default)]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    #[serde(alias = "max_completion_tokens")]
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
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

pub struct Prepared {
    pub input: Vec<u8>,
    pub names: Vec<String>,
    pub limit: u32,
}
