mod anchors;
mod batch;
mod engine;
mod expert_cache;
mod model;
mod moe;
mod prefix_checkpoint;
mod prefix_delta;
mod prefix_ram;
mod prefix_retention;
mod pretokenize;
mod q4w4;
mod qwen;
mod scheduler;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tool_calling_tests;
mod vision;
mod vision_stats;
mod worker;
mod worker_pause;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, OriginalUri, Path, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode, Uri},
    response::{
        IntoResponse, Redirect, Response, Sse,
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
    time::Duration,
};

#[derive(Clone)]
struct App {
    queue: Arc<Queue>,
    model: &'static str,
    adapter: &'static dyn model::Adapter,
    engine: Option<engine::Engine>,
    expert_cache: expert_cache::ExpertCacheSource,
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

fn model(app: &App, id: &str, default: model::Effort) -> Value {
    let efforts: Vec<_> = app
        .adapter
        .reasoning_variants()
        .iter()
        .map(|(_, level)| level)
        .collect();
    let default = if id == app.model && app.adapter.flash_next() {
        model::Effort::Medium
    } else {
        default
    };
    let mut metadata = json!({
        "object":"model","id":id,"created":0,"owned_by":"local",
        "input_modalities":if app.adapter.vision() {json!(["text","image"])} else {json!(["text"])},
        "output_modalities":["text"],
        "capabilities":{
            "vision":app.adapter.vision(),
            "tool_calling":app.adapter.supports_tools(),
            "streaming":true,
            "conversation_id":true,
            "reasoning":!efforts.is_empty()
        }
    });
    if let Some(window) = app.adapter.context_limit() {
        metadata["context_window"] = json!(window);
        metadata["max_output_tokens"] = json!(window - 1);
        metadata["recommended_output_tokens"] = json!(16_384);
    }
    if !efforts.is_empty() {
        metadata["capabilities"]["reasoning_efforts"] = json!(efforts);
        metadata["capabilities"]["default_reasoning_effort"] = json!(default);
    }
    metadata
}

async fn models(State(app): State<App>) -> Json<Value> {
    let mut data = vec![model(&app, app.model, model::Effort::Off)];
    data.extend(
        app.adapter
            .reasoning_variants()
            .iter()
            .map(|&(id, level)| model(&app, id, level)),
    );
    Json(json!({"object":"list","data":data}))
}

fn variant(app: &App, name: &str) -> Option<(&'static str, model::Effort)> {
    app.adapter
        .reasoning_variants()
        .iter()
        .copied()
        .find(|(id, _)| *id == name)
}

async fn one_model(State(app): State<App>, Path(name): Path<String>) -> Response {
    if name == app.model {
        Json(model(&app, &name, model::Effort::Off)).into_response()
    } else if let Some((id, level)) = variant(&app, &name) {
        Json(model(&app, id, level)).into_response()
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

async fn telemetry(State(app): State<App>) -> Json<Value> {
    Json(json!({
        "model": app.model,
        "ready": app.queue.ready.load(Ordering::Relaxed),
        "context_limit": app.adapter.context_limit(),
        "engine": app.engine,
        "stats": app.queue.stats(),
        "queue": app.queue.snapshot(),
        "history": app.queue.history(),
        "anchors": app.queue.comparison(),
        "moe": app.queue.latest_moe(),
    }))
}

async fn expert_cache(State(app): State<App>) -> Json<expert_cache::ExpertCacheReport> {
    Json(expert_cache::ExpertCacheReport {
        persisted: app.expert_cache.snapshot(),
        live: app.queue.latest_expert_cache_live(),
    })
}

type TimingQuery = Result<
    axum::extract::Query<moe::timing_report::Filter>,
    axum::extract::rejection::QueryRejection,
>;

fn timing_response<S: moe::timing_report::HistorySample, R: serde::Serialize>(
    app: &App,
    query: TimingQuery,
    report: impl FnOnce(moe::timing_report::Filter, &[S]) -> R,
) -> Response {
    let filter = match query {
        Ok(axum::extract::Query(filter)) => filter,
        Err(rejection) => return failure(400, &rejection.body_text()),
    };
    match filter.validate() {
        Ok(filter) => {
            let samples = app.queue.timing_samples(&filter);
            Json(report(filter, &samples)).into_response()
        }
        Err(error) => failure(400, &error.to_string()),
    }
}

async fn decode_timing(State(app): State<App>, query: TimingQuery) -> Response {
    timing_response(&app, query, moe::decode_summary::report)
}

async fn prefill_timing(State(app): State<App>, query: TimingQuery) -> Response {
    timing_response(&app, query, moe::prefill_summary::report)
}

async fn vision_timing(State(app): State<App>) -> Json<vision_stats::VisionReport> {
    Json(app.queue.vision_report())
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
    id: u64,
    model: &'static str,
    created: u64,
    chat: bool,
    include_usage: bool,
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
            let mut called=false;
            let mut started=false;
            loop {
                let event=ticket.rx.recv().await;
                match event {
                    Some(Event::Reasoning(text))=>{
                        if !started {yield sse(self.chunk(json!({"role":"assistant"}),None));started=true;}
                        yield sse(self.chunk(json!({"reasoning_content":text}),None));
                    }
                    Some(Event::Text(text))=>{
                        if self.chat && !started {
                            started=true;
                            yield sse(self.chunk(json!({"role":"assistant"}), None));
                        }
                        yield sse(self.text(&text));
                    }
                    Some(Event::Calls(mut calls))=>{
                        if !started {yield sse(self.chunk(json!({"role":"assistant"}),None));started=true;}
                        for (index,call) in calls.iter_mut().enumerate(){call["index"]=json!(index);}
                        yield sse(self.chunk(json!({"tool_calls":calls}),None));
                        called=true;
                    }
                    Some(Event::Done{prompt,cached,generated,length,timings})=>{
                        let reason=if called {"tool_calls"} else if length {"length"} else {"stop"};
                        if self.chat && !started { yield sse(self.chunk(json!({"role":"assistant"}),None)); }
                        let mut finish=self.chunk(if self.chat {json!({})} else {json!("")},Some(reason));
                        let reasoning=reasoning_tokens(&timings);
                        finish["timings"]=timings;
                        yield sse(finish);
                        if self.include_usage {
                            let mut tail=self.envelope(true,json!([]));
                            tail["usage"]=usage(prompt,generated,cached,reasoning);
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
        let mut tool_calls = None;
        let mut reasoning = String::new();
        while let Some(event) = ticket.rx.recv().await {
            match event {
                Event::Reasoning(part) => reasoning.push_str(&part),
                Event::Text(part) => text.push_str(&part),
                Event::Calls(calls) => tool_calls = Some(calls),
                Event::Error(status, msg) => return failure(status, msg),
                Event::Done {
                    timings,
                    cached,
                    prompt,
                    generated,
                    length,
                } => {
                    let mut choice =
                        json!({"index":0,"finish_reason":if length {"length"} else {"stop"}});
                    if self.chat {
                        choice["message"] = match tool_calls {
                            Some(calls) => {
                                choice["finish_reason"] = json!("tool_calls");
                                json!({"role":"assistant","content":(!text.is_empty()).then_some(text),"tool_calls":calls})
                            }
                            None => json!({"role":"assistant","content":text}),
                        };
                        if !reasoning.is_empty() {
                            choice["message"]["reasoning_content"] = json!(reasoning);
                        }
                    } else {
                        choice["text"] = json!(text);
                    }
                    let mut body = self.envelope(false, json!([choice]));
                    body["usage"] = usage(prompt, generated, cached, reasoning_tokens(&timings));
                    body["timings"] = timings;
                    return Json(body).into_response();
                }
            }
        }
        failure(502, "worker stream interrupted")
    }
}

fn reasoning_tokens(timings: &Value) -> u32 {
    timings["reasoning_tokens"].as_u64().unwrap_or(0) as u32
}

fn usage(prompt: u32, generated: u32, cached: u32, reasoning: u32) -> Value {
    json!({
        "prompt_tokens": prompt,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens": generated,
        "completion_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": prompt + generated
    })
}

fn sse(value: Value) -> Result<SseEvent, Infallible> {
    Ok(SseEvent::default().data(value.to_string()))
}

async fn generate<const CHAT: bool>(
    State(app): State<App>,
    body: Result<Json<model::Request>, JsonRejection>,
) -> Response {
    let mut request = match body {
        Ok(Json(r)) => r,
        Err(e) => return failure(e.status().as_u16(), &e.body_text()),
    };
    let selected = if request.model == app.model {
        app.model
    } else if let Some((id, level)) = variant(&app, &request.model) {
        if !CHAT {
            return failure(400, "reasoning variants require chat completions");
        }
        if request
            .reasoning_effort
            .is_some_and(|explicit| explicit != level)
        {
            return failure(400, "reasoning_effort conflicts with model variant");
        }
        request.reasoning_effort = Some(level);
        id
    } else {
        return failure(404, "model not found");
    };
    let stream = request.stream;
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);
    let conversation_id = request.conversation_id.take();
    let prepared = if app.adapter.vision()
        && request.messages.iter().flatten().any(|m| {
            m.content
                .as_ref()
                .and_then(Value::as_array)
                .is_some_and(|parts| parts.iter().any(|part| part["type"] == "image_url"))
        }) {
        static DECODERS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
        let Ok(permit) = DECODERS.try_acquire() else {
            return failure(429, "content decoders busy");
        };
        match tokio::task::spawn_blocking(move || {
            let _permit = permit;
            app.adapter.prepare(&request, CHAT)
        })
        .await
        {
            Ok(result) => result,
            Err(_) => return failure(500, "content decoder failed"),
        }
    } else {
        let result = app.adapter.prepare(&request, CHAT);
        drop(request);
        result
    };
    let prepared = match prepared {
        Ok(p) => p,
        Err(msg) => return failure(400, msg),
    };
    if let Some(id) = &conversation_id
        && (id.trim().is_empty() || id.chars().count() > 128 || id.chars().any(char::is_control))
    {
        return failure(
            400,
            "conversation_id must be 1-128 nonblank characters without control characters",
        );
    }
    let Some(ticket) = app.queue.enqueue(prepared, app.adapter, conversation_id) else {
        return failure(429, "request queue full");
    };
    let id = ticket.id;
    let completion = Completion {
        id,
        model: selected,
        created: ticket.queued_at_s,
        chat: CHAT,
        include_usage,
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
        "/telemetry",
        "/expert-cache",
        "/decode-timing",
        "/vision-timing",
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
    for (path, summary) in [
        ("/decode-timing", "Where writing time went across the last 1,000 requests"),
        ("/prefill-timing", "Where reading time went across the last 1,000 requests"),
    ] {
    paths[path] = json!({"get": {
        "summary": summary,
        "parameters": moe::timing_report::FILTERS.map(|(name, kind, description)| json!({
            "name":name,"in":"query","required":false,"description":description,"schema":{"type":kind}
        })),
        "responses":{"200":{"description":"Summary, groups, GPU work, experts, breakdowns and trend"},
            "400":{"description":"Invalid filter"}}
    }});
    }
    paths["/vision-timing"] = json!({"get": {
        "summary": "Image encode stats across the last 1,000 image requests",
        "responses":{"200":{"description":"Latest image request and recent success, failure, and encode-time summary"}}
    }});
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
            "conversation_id":{"type":["string","null"],"minLength":1,"maxLength":128,"description":"Nonblank dashboard identifier without control characters"},
            "temperature":{"type":"number","minimum":0,"maximum":2},
            "top_k":{"type":"integer","minimum":1,"maximum":256,"default":20},
            "top_p":{"type":"number","exclusiveMinimum":0,"maximum":1},
            "seed":{"type":"integer","minimum":0},
            "stream":{"type":"boolean"},"max_tokens":{"type":"integer","minimum":1}}
        }}}},"responses":{"200":{"description":"JSON completion or SSE stream"},"429":{"description":"Queue full"}}}});
        if input == "messages" {
            paths[path]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
                ["preserve_thinking"] = json!({"type":"boolean","default":true,"description":"Accepted for compatibility. Flash Next omits prior reasoning_content from the next prompt."});
            paths[path]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
                ["enable_thinking"] = json!({"type":"boolean","description":"Flash Next defaults to true (medium); Qwen4 defaults to false (true selects high)."});
            paths[path]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
                ["reasoning_effort"] = json!({"type":"string","enum":["off","low","medium","high","xhigh"],"description":"Flash Next defaults to medium and supports xhigh but not high. Qwen4 defaults to off."});
        }
    }
    Json(
        json!({"openapi":"3.1.0","info":{"title":"Inference API","version":env!("CARGO_PKG_VERSION")},"paths":paths}),
    )
}

fn dashboard_ui_redirects() -> Router<App> {
    Router::new()
        .route("/", get(redirect_to_dashboard_ui))
        .route("/requests", get(redirect_to_dashboard_ui))
        .route("/metrics", get(redirect_to_dashboard_ui))
        .route("/model", get(redirect_to_dashboard_ui))
        .route("/model/view.js", get(redirect_to_dashboard_ui))
        .route("/model/view.css", get(redirect_to_dashboard_ui))
        .route("/nav.css", get(redirect_to_dashboard_ui))
        .route("/dashboard.css", get(redirect_to_dashboard_ui))
        .route("/nav.js", get(redirect_to_dashboard_ui))
        .route("/scorecard", get(redirect_to_dashboard_ui))
        .route("/scorecard.css", get(redirect_to_dashboard_ui))
        .route("/scorecard.js", get(redirect_to_dashboard_ui))
}

async fn redirect_to_dashboard_ui(OriginalUri(uri): OriginalUri, headers: HeaderMap) -> Redirect {
    Redirect::permanent(&dashboard_ui_url(&headers, &uri))
}

fn dashboard_ui_url(headers: &HeaderMap, uri: &Uri) -> String {
    let origin = dashboard_ui_origin(headers);
    match uri.query() {
        Some(query) => format!("{origin}{}?{query}", uri.path()),
        None => format!("{origin}{}", uri.path()),
    }
}

fn dashboard_ui_origin(headers: &HeaderMap) -> String {
    if let Ok(origin) = env::var("DASHBOARD_ORIGIN") {
        return origin.trim_end_matches('/').to_owned();
    }
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("127.0.0.1");
    let hostname = host
        .rsplit_once(':')
        .filter(|(_, port)| port.chars().all(|ch| ch.is_ascii_digit()))
        .map(|(name, _)| name)
        .unwrap_or(host);
    format!("http://{hostname}:8081")
}

fn legacy_dashboard_redirects() -> Router<App> {
    Router::new()
        .route("/requests", get(redirect_to_dashboard_ui))
        .route("/model", get(redirect_to_dashboard_ui))
        .route("/model/data", get(redirect_to_dashboard_ui))
        .route("/model/view.js", get(redirect_to_dashboard_ui))
        .route("/model/view.css", get(redirect_to_dashboard_ui))
        .route("/nav.css", get(redirect_to_dashboard_ui))
        .route("/nav.js", get(redirect_to_dashboard_ui))
}

fn routes(app: App) -> Router {
    Router::new()
        .route("/openapi.json", get(openapi))
        .route("/favicon.svg", get(|| async {
            ([(axum::http::header::CONTENT_TYPE, "image/svg+xml")], include_str!("favicon.svg"))
        }))
        .route("/favicon.ico", get(|| async {
            axum::response::Redirect::temporary("/favicon.svg")
        }))
        .route("/health", get(|| async { StatusCode::OK }))
        .route("/ready", get(ready))
        .route("/v1/models", get(models))
        .route("/v1/models/{name}", get(one_model))
        .route("/v1/chat/completions", post(generate::<true>))
        .route("/v1/completions", post(generate::<false>))
        .route("/queue", get(queue))
        .route("/queue/{id}", get(status).delete(cancel))
        .route("/metrics", get(metrics))
        .route("/telemetry", get(telemetry))
        .route("/expert-cache", get(expert_cache))
        .route("/decode-timing", get(decode_timing))
        .route("/prefill-timing", get(prefill_timing))
        .route("/vision-timing", get(vision_timing))
        .nest("/dashboard", dashboard_ui_redirects())
        .merge(legacy_dashboard_redirects())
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
    let args: Vec<_> = env::args_os().skip(1).collect();
    let default_db = if matches!(args.as_slice(), [arg] if arg == "--mock") {
        "dashboard-mock.sqlite"
    } else {
        "dashboard.sqlite"
    };
    let db = env::var_os("DASHBOARD_DB").unwrap_or_else(|| default_db.into());
    let batch = batch::BatchConfig::from_env().map_err(io::Error::other)?;
    let db_path = std::path::Path::new(&db);
    let queue = Queue::open_with_max_batch(
        setting("QUEUE_CAPACITY", 256)?,
        setting("QUEUE_BYTES", 4 * 1024 * 1024 * 1024)?,
        batch.max_batch,
        db_path,
    )?;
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
        Err(env::VarError::NotPresent) => None,
        _ => {
            return Err(io::Error::other(
                "unset API_KEY or set it to a nonempty printable ASCII token without spaces",
            ));
        }
    };
    let listener = tokio::net::TcpListener::bind((bind, port)).await?;
    let (model, adapter, engine, expert_cache, checkpoints): (
        &str,
        &'static dyn model::Adapter,
        Option<engine::Engine>,
        expert_cache::ExpertCacheSource,
        Option<Arc<prefix_checkpoint::PrefixCheckpoints>>,
    ) = match args.as_slice() {
        [arg] if arg == "--mock" => {
            let delay = Duration::from_millis(setting("MOCK_DELAY_MS", 10)? as u64);
            if batch.max_batch > 1 {
                tokio::spawn(
                    queue
                        .clone()
                        .run_batched(worker::MockBatch::new(delay, batch.max_batch)),
                );
            } else {
                tokio::spawn(queue.clone().run(worker::Mock(delay)));
            }
            (
                "mock",
                &model::PlainText,
                None,
                expert_cache::ExpertCacheSource::from_env(None),
                None,
            )
        }
        [worker, model_path, _] => {
            if batch.max_batch > 1 {
                return Err(io::Error::other(
                    "MAX_BATCH_SIZE > 1 requires a Q4B1 multi-slot worker",
                ));
            }
            let engine = engine::Engine::identify(worker.as_ref())
                .inspect_err(|err| eprintln!("Worker identity unavailable: {err}"))
                .ok();
            let cache = expert_cache::ExpertCacheSource::from_env(Some(model_path.as_ref()));
            let backend = worker::Worker::start(args, qwen::Qwen).await?;
            let checkpoints = backend.checkpoints();
            tokio::spawn(queue.clone().run(backend));
            (qwen::MODEL, &qwen::Qwen, engine, cache, checkpoints)
        }
        [worker, model_path, ple, flag, gguf] if flag == "--q2-gguf" || flag == "--q2-gguf-512k" => {
            if batch.max_batch > 1 {
                return Err(io::Error::other(
                    "MAX_BATCH_SIZE > 1 requires a Q4B1 multi-slot worker",
                ));
            }
            let profile = if flag == "--q2-gguf" {
                &qwen::Profile::FlashNext
            } else {
                &qwen::Profile::FlashNext512K
            };
            let engine = engine::Engine::identify(worker.as_ref())
                .inspect_err(|err| eprintln!("Worker identity unavailable: {err}"))
                .ok();
            let cache = expert_cache::ExpertCacheSource::from_env(Some(model_path.as_ref()));
            let files = vec![worker.clone(), model_path.clone(), ple.clone(), gguf.clone()];
            let backend = worker::Worker::start(files, *profile).await?;
            let checkpoints = backend.checkpoints();
            tokio::spawn(queue.clone().run(backend));
            ("qwen3.8-flash-next", profile, engine, cache, checkpoints)
        }
        [worker, model_path, ple, flag] if flag == "--dual-gpu" => {
            if batch.max_batch > 1 {
                return Err(io::Error::other(
                    "MAX_BATCH_SIZE > 1 requires a Q4B1 multi-slot worker",
                ));
            }
            let engine = engine::Engine::identify(worker.as_ref())
                .inspect_err(|err| eprintln!("Worker identity unavailable: {err}"))
                .ok();
            let cache = expert_cache::ExpertCacheSource::from_env(Some(model_path.as_ref()));
            let files = vec![worker.clone(), model_path.clone(), ple.clone()];
            let backend = worker::Worker::start(files, qwen::Profile::FlashNextQ4).await?;
            let checkpoints = backend.checkpoints();
            tokio::spawn(queue.clone().run(backend));
            (
                "qwen3.8-flash-next",
                &qwen::Profile::FlashNextQ4,
                engine,
                cache,
                checkpoints,
            )
        }
        _ => {
            return Err(io::Error::other(
                "usage: inference-api --mock | WORKER MODEL PLE (--dual-gpu | [--q2-gguf|--q2-gguf-512k GGUF])",
            ));
        }
    };
    let (flush_stop_tx, flush_stop_rx) = tokio::sync::watch::channel(false);
    let flusher = checkpoints
        .as_ref()
        .map(|store| store.spawn_flusher(flush_stop_rx));
    eprintln!("serving {model} at http://{}", listener.local_addr()?);
    let counters = queue.clone();
    let served = axum::serve(
        listener,
        routes(App {
            queue,
            model,
            adapter,
            engine,
            expert_cache,
        })
        .layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let counters = counters.clone();
                let authorized = key.as_ref().is_none_or(|expected| {
                    req.headers()
                        .get("authorization")
                        .is_some_and(|value| value.as_bytes() == expected.as_bytes())
                });
                async move {
                    let response = if authorized {
                        next.run(req).await
                    } else {
                        failure(401, "invalid API key")
                    };
                    if response.status().is_client_error() {
                        counters.client_error();
                    }
                    response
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
    .await;
    let _ = flush_stop_tx.send(true);
    if let Some(handle) = flusher {
        let _ = handle.await;
    }
    if let Some(store) = checkpoints {
        match tokio::task::spawn_blocking(move || store.flush_all()).await {
            Ok(Ok(_)) => {}
            Ok(Err(err)) => eprintln!("prefix_disk shutdown flush failed: {err}"),
            Err(err) => eprintln!("prefix_disk shutdown flush join failed: {err}"),
        }
    }
    served
}
