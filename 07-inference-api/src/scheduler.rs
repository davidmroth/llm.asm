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
    Text(String),
    Calls(Vec<serde_json::Value>),
    Done {
        prompt: u32,
        generated: u32,
        length: bool,
    },
    Error(u16, &'static str),
}

pub struct Job {
    pub input: Vec<u8>,
    pub limit: u32,
    tx: mpsc::Sender<Event>,
    tools: Option<ToolOutput>,
    entry: Entry,
}

struct ToolOutput {
    adapter: &'static dyn crate::model::Adapter,
    names: Vec<String>,
    buffer: String,
    in_call: bool,
    previous: Option<(u32, u32)>,
}

impl Job {
    pub fn invalid_prefix(&self) -> bool {
        self.tools.as_ref().is_some_and(|tools| {
            tools.in_call && tools.adapter.invalid_prefix(&tools.buffer, &tools.names)
        })
    }
    pub fn cancelled(&self) -> bool {
        self.tx.is_closed() || self.entry.cancelled.load(Ordering::Relaxed)
    }

    pub async fn emit(&mut self, event: Event) -> bool {
        let Some(tools) = &mut self.tools else {
            return self.send(event).await;
        };
        match event {
            Event::Text(text) => {
                tools.buffer.push_str(&text);
                if tools.in_call {
                    return true;
                }
                let end = match tools.adapter.pending_call(&tools.buffer) {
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
                prompt,
                generated,
                length,
            } => {
                let (prev_prompt, prev_generated) = tools.previous.unwrap_or_default();
                let output = match tools.adapter.parse_calls(
                    &tools.buffer,
                    &tools.names,
                    self.entry.id,
                    length,
                ) {
                    Ok(Some(calls)) => Some(Event::Calls(calls)),
                    Ok(None) if tools.previous.is_some() => {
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
                                tools
                                    .adapter
                                    .correction(&mut self.input, &tools.names, reason)
                        {
                            tools.buffer = prefix;
                            tools.in_call = true;
                            tools.previous = Some((prompt, generated));
                            self.limit -= generated;
                            return true;
                        }
                        return self.send(Event::Error(502, reason)).await;
                    }
                };
                if let Some(output) = output
                    && !self.send(output).await
                {
                    return false;
                }
                self.send(Event::Done {
                    prompt: prompt + prev_prompt,
                    generated: generated + prev_generated,
                    length,
                })
                .await
            }
            Event::Error(..) => self.send(event).await,
            Event::Calls(_) => self.send(Event::Error(502, "unexpected tool event")).await,
        }
    }

    async fn send(&self, event: Event) -> bool {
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

#[derive(Default)]
struct State {
    pending: VecDeque<Job>,
    bytes: usize,
    active: Option<Entry>,
    next: u64,
    finished: u64,
    cancelled: u64,
    restarts: u64,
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
                input,
                limit,
                names: vec![],
            },
            &crate::model::PlainText,
        )
    }

    pub fn enqueue(
        self: &Arc<Self>,
        prepared: crate::model::Prepared,
        adapter: &'static dyn crate::model::Adapter,
    ) -> Option<Ticket> {
        let crate::model::Prepared {
            input,
            limit,
            names,
        } = prepared;
        let mut s = self.state.lock().unwrap();
        if s.pending.len() >= self.capacity || input.capacity() > self.memory - s.bytes {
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
        s.bytes += input.capacity();
        s.pending.push_back(Job {
            tools: (!names.is_empty()).then_some(ToolOutput {
                adapter,
                names,
                buffer: String::new(),
                in_call: false,
                previous: None,
            }),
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
            s.bytes -= job.input.capacity();
            let _ = job.tx.try_send(Event::Error(409, "request cancelled"));
        } else if let Some(a) = s.active.as_ref().filter(|a| a.id == id) {
            if a.cancelled.swap(true, Ordering::Relaxed) {
                return false;
            }
        } else {
            return false;
        }
        s.cancelled += 1;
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

    pub fn stats(&self) -> serde_json::Value {
        let s = self.state.lock().unwrap();
        serde_json::json!({
            "pending":s.pending.len(), "queued_bytes":s.bytes, "busy":s.active.is_some(),
            "oldest_wait_seconds":s.pending.front().map_or(0, |j| j.entry.queued.elapsed().as_secs()),
            "finished":s.finished, "cancelled":s.cancelled, "worker_restarts":s.restarts
        })
    }

    pub fn snapshot(&self) -> serde_json::Value {
        let s = self.state.lock().unwrap();
        serde_json::json!({
            "active":s.active.as_ref().map(|a|a.id),
            "pending":s.pending.len(),
            "ids":s.pending.iter().map(|j|j.entry.id).collect::<Vec<_>>(),
            "queued_bytes":s.bytes,
            "oldest_wait_seconds":s.pending.front().map_or(0, |j| j.entry.queued.elapsed().as_secs())
        })
    }

    fn take(&self) -> Option<Job> {
        let mut s = self.state.lock().unwrap();
        let job = s.pending.pop_front()?;
        s.bytes -= job.input.capacity();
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
        self.state.lock().unwrap().restarts += 1;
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
            if result.is_ok()
                && !job.cancelled()
                && job.tools.as_ref().is_some_and(|t| t.previous.is_some())
            {
                result = backend.generate(&mut job).await;
            }
            {
                let mut s = self.state.lock().unwrap();
                s.active = None;
                s.finished += 1;
            }
            eprintln!(
                "request={} queue_ms={} worker_ms={}",
                job.entry.id,
                start.duration_since(job.entry.queued).as_millis(),
                start.elapsed().as_millis()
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
