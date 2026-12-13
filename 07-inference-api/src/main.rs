mod model;
mod qwen;
mod scheduler;
#[cfg(test)]
mod tests;
mod worker;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Path, State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event as SseEvent, KeepAlive},
    },
    routing::{get, post},
};
use scheduler::{Event, Queue, Ticket};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    env, io,
    sync::{Arc, atomic::Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

#[derive(Clone)]
struct App {
    queue: Arc<Queue>,
    model: &'static str,
    adapter: &'static dyn model::Adapter,
}

fn error(message: &str) -> Value {
    json!({"error":{"message":message,"type":"inference_error"}})
}

fn failure(status: u16, message: &str) -> Response {
    (
        StatusCode::from_u16(status).expect("valid HTTP error"),
        Json(error(message)),
    )
        .into_response()
}

fn model(app: &App) -> Value {
    json!({"object":"model","id":app.model,"created":0,"owned_by":"local"})
}

async fn models(State(app): State<App>) -> Json<Value> {
    Json(json!({"object":"list","data":[model(&app)]}))
}

async fn one_model(State(app): State<App>, Path(name): Path<String>) -> Response {
    if name == app.model {
        Json(model(&app)).into_response()
    } else {
        failure(404, "model not found")
    }
}

async fn ready(State(app): State<App>) -> StatusCode {
    if app.queue.ready.load(Ordering::Relaxed) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn queue(State(app): State<App>) -> Json<Value> {
    Json(app.queue.snapshot())
}

async fn status(State(app): State<App>, Path(id): Path<u64>) -> Response {
    match app.queue.status(id) {
        Some(state) => Json(state).into_response(),
        None => failure(404, "request not found"),
    }
}

async fn cancel(State(app): State<App>, Path(id): Path<u64>) -> Response {
    if app.queue.cancel(id) {
        StatusCode::NO_CONTENT.into_response()
    } else {
        failure(404, "request not found")
    }
}

async fn metrics(State(app): State<App>) -> String {
    let stats = app.queue.stats();
    let mut text = String::new();
    for (key, value) in stats.as_object().unwrap() {
        let n = match value {
            Value::Bool(b) => u64::from(*b),
            _ => value.as_u64().unwrap(),
        };
        text.push_str(&format!("inference_{key} {n}\n"));
    }
    text
}

struct Completion {
    adapter: &'static dyn model::Adapter,
    id: u64,
    model: &'static str,
    created: u64,
    chat: bool,
    include_usage: bool,
    tools: Vec<String>,
}

impl Completion {
    fn envelope(&self, stream: bool, choices: Value) -> Value {
        let object = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        let prefix = if self.chat { "chatcmpl" } else { "cmpl" };
        json!({"id":format!("{prefix}-{}",self.id),"model":self.model,"created":self.created,"object":object,"choices":choices})
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        let field = if self.chat { "delta" } else { "text" };
        self.envelope(
            true,
            json!([{"index":0,field:delta,"finish_reason":finish}]),
        )
    }

    fn text(&self, text: &str) -> Value {
        self.chunk(
            if self.chat {
                json!({"content":text})
            } else {
                json!(text)
            },
            None,
        )
    }

    fn stream(self, mut ticket: Ticket) -> Response {
        let events = async_stream::stream! {
            let mut buffer=String::new();
            let mut buffering_call=false;
            let mut started=false;
            loop {
                let event=ticket.rx.recv().await;
                match event {
                    Some(Event::Text(text))=>{
                        if self.chat && !started {
                            started=true;
                            yield sse(self.chunk(json!({"role":"assistant"}), None));
                        }
                        buffer.push_str(&text);
                        if buffering_call {continue;}
                        if !self.tools.is_empty() && let Some((start,complete))=self.adapter.pending_call(&buffer) {
                            if start>0 {yield sse(self.text(&buffer[..start]));buffer.drain(..start);}
                            buffering_call=complete;
                            continue;
                        }
                        yield sse(self.text(&buffer));
                        buffer.clear();
                    }
                    Some(Event::Done{prompt,generated,length})=>{
                        let mut reason=if length {"length"} else {"stop"};
                        if self.chat && !started { yield sse(self.chunk(json!({"role":"assistant"}),None)); }
                        match self.adapter.parse_calls(&buffer,&self.tools,self.id,length) {
                            Ok(Some(mut calls))=>{
                                for (index,call) in calls.iter_mut().enumerate(){call["index"]=json!(index);}
                                yield sse(self.chunk(json!({"tool_calls":calls}),None));
                                reason="tool_calls";
                            }
                            Ok(None)=>if !buffer.is_empty(){yield sse(self.text(&buffer));},
                            Err(msg)=>{yield sse(error(msg));break;}
                        }
                        yield sse(self.chunk(if self.chat {json!({})} else {json!("")},Some(reason)));
                        if self.include_usage {
                            let mut tail=self.envelope(true,json!([]));
                            tail["usage"]=usage(prompt,generated);
                            yield sse(tail);
                        }
                        break;
                    }
                    Some(Event::Error(_,msg))=>{yield sse(error(msg));break;}
                    None=>{yield sse(error("worker stream interrupted"));break;}
                }
            }
            yield Ok(SseEvent::default().data("[DONE]"));
        };
        Sse::new(events)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .text("keep-alive"),
            )
            .into_response()
    }

    async fn collect(self, mut ticket: Ticket) -> Response {
        let mut text = String::new();
        while let Some(event) = ticket.rx.recv().await {
            match event {
                Event::Text(part) => text.push_str(&part),
                Event::Error(status, msg) => return failure(status, msg),
                Event::Done {
                    prompt,
                    generated,
                    length,
                } => {
                    let mut choice =
                        json!({"index":0,"finish_reason":if length {"length"} else {"stop"}});
                    if self.chat {
                        choice["message"] =
                            match self
                                .adapter
                                .parse_calls(&text, &self.tools, self.id, length)
                            {
                                Ok(Some(calls)) => {
                                    choice["finish_reason"] = json!("tool_calls");
                                    json!({"role":"assistant","content":null,"tool_calls":calls})
                                }
                                Ok(None) => json!({"role":"assistant","content":text}),
                                Err(msg) => return failure(502, msg),
                            };
                    } else {
                        choice["text"] = json!(text);
                    }
                    let mut body = self.envelope(false, json!([choice]));
                    body["usage"] = usage(prompt, generated);
                    return Json(body).into_response();
                }
            }
        }
        failure(502, "worker stream interrupted")
    }
}

fn usage(prompt: u32, generated: u32) -> Value {
    json!({"prompt_tokens":prompt,"completion_tokens":generated,"total_tokens":prompt+generated})
}

fn sse(value: Value) -> Result<SseEvent, Infallible> {
    Ok(SseEvent::default().data(value.to_string()))
}

async fn generate<const CHAT: bool>(
    State(app): State<App>,
    body: Result<Json<model::Request>, JsonRejection>,
) -> Response {
    let request = match body {
        Ok(Json(r)) => r,
        Err(e) => return failure(e.status().as_u16(), &e.body_text()),
    };
    if request.model != app.model {
        return failure(404, "model not found");
    }
    let prepared = match app.adapter.prepare(&request, CHAT) {
        Ok(p) => p,
        Err(msg) => return failure(400, msg),
    };
    let stream = request.stream;
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);
    drop(request);
    let Some(ticket) = app.queue.submit(prepared.input, prepared.limit) else {
        return failure(429, "request queue full");
    };
    let id = ticket.id;
    let completion = Completion {
        adapter: app.adapter,
        id,
        model: app.model,
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        chat: CHAT,
        include_usage,
        tools: prepared.names,
    };
    let mut response = if stream {
        completion.stream(ticket)
    } else {
        completion.collect(ticket).await
    };
    response.headers_mut().insert("x-request-id", id.into());
    response
}

async fn openapi() -> Json<Value> {
    let mut paths = json!({});
    for path in [
        "/health",
        "/ready",
        "/v1/models",
        "/v1/models/{name}",
        "/queue",
        "/queue/{id}",
        "/metrics",
        "/openapi.json",
    ] {
        paths[path] = json!({"get":{"responses":{"200":{"description":"Successful request"}}}});
    }
    for (path, param, kind) in [
        ("/queue/{id}", "id", "integer"),
        ("/v1/models/{name}", "name", "string"),
    ] {
        paths[path]["parameters"] =
            json!([{"name":param,"in":"path","required":true,"schema":{"type":kind}}]);
    }
    paths["/queue/{id}"]["delete"] =
        json!({"responses":{"204":{"description":"Cancellation requested"}}});
    for (path, input) in [
        ("/v1/chat/completions", "messages"),
        ("/v1/completions", "prompt"),
    ] {
        let schema = if input == "messages" {
            json!({"type":"array","items":{"type":"object"}})
        } else {
            json!({"type":"string"})
        };
        paths[path] = json!({"post":{"requestBody":{"required":true,"content":{"application/json":{"schema":{
            "type":"object","required":["model",input],"properties":{"model":{"type":"string"},input:schema,
            "stream":{"type":"boolean"},"max_tokens":{"type":"integer","minimum":1}}
        }}}},"responses":{"200":{"description":"JSON completion or SSE stream"},"429":{"description":"Queue full"}}}});
    }
    Json(
        json!({"openapi":"3.1.0","info":{"title":"Inference API","version":env!("CARGO_PKG_VERSION")},"paths":paths}),
    )
}

fn routes(app: App) -> Router {
    Router::new()
        .route("/openapi.json", get(openapi))
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/ready", get(ready))
        .route("/v1/models", get(models))
        .route("/v1/models/{name}", get(one_model))
        .route("/v1/chat/completions", post(generate::<true>))
        .route("/v1/completions", post(generate::<false>))
        .route("/queue", get(queue))
        .route("/queue/{id}", get(status).delete(cancel))
        .route("/metrics", get(metrics))
        .layer(DefaultBodyLimit::max(5 * 1024 * 1024))
        .with_state(app)
}

fn setting(name: &str, default: usize) -> io::Result<usize> {
    let Some(value) = env::var_os(name) else {
        return Ok(default);
    };
    value
        .to_str()
        .and_then(|s| s.parse().ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| io::Error::other(format!("{name} must be a positive integer")))
}

#[tokio::main]
async fn main() -> io::Result<()> {
    let queue = Queue::new(
        setting("QUEUE_CAPACITY", 256)?,
        setting("QUEUE_BYTES", 4 * 1024 * 1024 * 1024)?,
    );
    let port =
        u16::try_from(setting("PORT", 8080)?).map_err(|_| io::Error::other("invalid PORT"))?;
    let bind = env::var("BIND_ADDR")
        .or_else(|e| match e {
            env::VarError::NotPresent => Ok("0.0.0.0".to_owned()),
            _ => Err(io::Error::other(e)),
        })?
        .parse::<std::net::Ipv4Addr>()
        .map_err(io::Error::other)?;
    let key = match env::var("API_KEY") {
        Ok(key) if !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic()) => {
            Some(format!("Bearer {key}"))
        }
        Err(env::VarError::NotPresent) if bind.is_loopback() => None,
        _ => {
            return Err(io::Error::other(
                "set API_KEY to a nonempty printable token or use BIND_ADDR=127.0.0.1 without API_KEY",
            ));
        }
    };
    let listener = tokio::net::TcpListener::bind((bind, port)).await?;
    let args: Vec<_> = env::args_os().skip(1).collect();
    let model = match args.as_slice() {
        [arg] if arg == "--mock" => {
            let delay = Duration::from_millis(setting("MOCK_DELAY_MS", 10)? as u64);
            tokio::spawn(queue.clone().run(worker::Mock(delay)));
            "mock"
        }
        [worker, model, ple] => {
            let backend =
                worker::Worker::start([worker.clone(), model.clone(), ple.clone()]).await?;
            tokio::spawn(queue.clone().run(backend));
            qwen::MODEL
        }
        _ => {
            return Err(io::Error::other(
                "usage: inference-api --mock | WORKER MODEL PLE",
            ));
        }
    };
    eprintln!("serving {model} at http://{}", listener.local_addr()?);
    axum::serve(
        listener,
        routes(App {
            queue,
            model,
            adapter: &qwen::Qwen,
        })
        .layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let authorized = key.as_ref().is_none_or(|expected| {
                    req.headers()
                        .get("authorization")
                        .is_some_and(|value| value.as_bytes() == expected.as_bytes())
                });
                async move {
                    if authorized {
                        next.run(req).await
                    } else {
                        failure(401, "invalid API key")
                    }
                }
            },
        )),
    )
    .with_graceful_shutdown(async {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("SIGTERM handler");
        tokio::select! { _=tokio::signal::ctrl_c()=>{}, _=terminate.recv()=>{} }
        eprintln!("draining accepted requests");
    })
    .await
}
