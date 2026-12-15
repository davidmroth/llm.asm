use crate::scheduler::{Backend, Event, Job};
use std::{
    ffi::OsString,
    io,
    os::{fd::OwnedFd, unix::net::UnixStream as Socket},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
    process::{Child, Command},
};

#[derive(Default)]
struct Discovery {
    anchors: Option<crate::anchors::History>,
    recent: std::collections::VecDeque<Vec<u8>>,
}

impl Discovery {
    fn observe(&mut self, tokens: Vec<u8>) -> (usize, usize, Vec<usize>) {
        let mut common = 0;
        let mut forks = Vec::new();
        for prior in &self.recent {
            let matched = tokens
                .chunks_exact(4)
                .zip(prior.chunks_exact(4))
                .take_while(|(a, b)| a == b)
                .count();
            common = common.max(matched);
            if matched * 4 < tokens.len().min(prior.len()) {
                forks.push(matched);
            }
        }
        let eligible = (tokens.len() / 4).saturating_sub(8);
        let boundary = common.min(eligible) / 256 * 256;
        if self.recent.len() == 16 {
            self.recent.pop_front();
        }
        self.recent.push_back(tokens);
        (common, boundary, forks)
    }
}

#[test]
fn discovery_tracks_non_adjacent_forks_and_expires_old_inputs() {
    let mut history = Discovery::default();
    let original = vec![0; 520 * 4];
    assert_eq!(history.observe(original.clone()), (0, 0, vec![]));
    history.observe(vec![1; 520 * 4]);
    let mut branch = original.clone();
    branch[512 * 4 + 3] = 1;
    assert_eq!(history.observe(branch), (512, 512, vec![512, 0]));
    for _ in 0..16 {
        history.observe(vec![1; 520 * 4]);
    }
    assert_eq!(history.observe(original).0, 0);
    assert_eq!(history.observe(vec![0; 519 * 4]), (519, 256, vec![0; 15]));
}

pub struct Worker {
    cache: bool,
    discovery: Option<Discovery>,
    command: [OsString; 3],
    process: Child,
    socket: UnixStream,
}

impl Worker {
    pub async fn start(command: [OsString; 3]) -> io::Result<Self> {
        let cache = match std::env::var("PREFIX_CACHE").as_deref() {
            Ok("0") => false,
            Ok("1") | Err(std::env::VarError::NotPresent) => true,
            _ => return Err(io::Error::other("PREFIX_CACHE must be 0 or 1")),
        };
        let mut discovery = match std::env::var("PREFIX_DISCOVERY").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            Ok("1") if cache => Some(Discovery::default()),
            Ok("1") => return Err(io::Error::other("PREFIX_DISCOVERY requires PREFIX_CACHE")),
            _ => return Err(io::Error::other("PREFIX_DISCOVERY must be 0 or 1")),
        };
        match std::env::var("PREFIX_ANCHORS").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => {}
            Ok("1") => {
                let state = discovery.as_mut().ok_or_else(|| {
                    io::Error::other("PREFIX_ANCHORS requires PREFIX_DISCOVERY=1")
                })?;
                state.anchors = Some(match std::env::var_os("PREFIX_ANCHOR_DIR") {
                    Some(dir) if dir.is_empty() => {
                        return Err(io::Error::other("empty PREFIX_ANCHOR_DIR"));
                    }
                    Some(dir) => crate::anchors::History::open(dir, &command)?,
                    None => Default::default(),
                });
            }
            _ => return Err(io::Error::other("PREFIX_ANCHORS must be 0 or 1")),
        }
        let (server, worker) = Socket::pair()?;
        server.set_nonblocking(true)?;
        let mut socket = UnixStream::from_std(server)?;
        let process = Command::new(&command[0])
            .env_remove("API_KEY")
            .args(&command[1..])
            .args(discovery.as_ref().map(|_| "Q4D1"))
            .process_group(0)
            .stdin(Stdio::from(OwnedFd::from(worker.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(worker)))
            .kill_on_drop(true)
            .spawn()?;
        let mut version = [0; 4];
        socket.read_exact(&mut version).await?;
        let expected = if discovery.is_some() {
            b"Q4D1"
        } else {
            b"Q4W2"
        };
        if &version != expected || socket.read_u32_le().await? != 524288 {
            return Err(io::Error::other("incompatible Qwen4 worker"));
        }
        Ok(Self {
            cache,
            discovery,
            command,
            process,
            socket,
        })
    }
}

impl Backend for Worker {
    async fn exited(&mut self) -> io::Error {
        match self.process.wait().await {
            Ok(status) => io::Error::other(format!("worker exited: {status}")),
            Err(e) => e,
        }
    }

    async fn recover(&mut self) -> io::Result<()> {
        if self.process.try_wait()?.is_none() {
            self.process.kill().await?;
        }
        *self = Self::start(self.command.clone()).await?;
        Ok(())
    }

    async fn generate(&mut self, job: &mut Job) -> io::Result<()> {
        let start = tokio::time::Instant::now();
        let mut first = None;
        let mut last = start;
        let socket = &mut self.socket;
        socket
            .write_u32_le(job.limit | (u32::from(!self.cache) << 31))
            .await?;
        socket.write_all(&job.input).await?;
        let prompt = socket.read_u32_le().await?;
        if prompt == 0 {
            job.emit(Event::Error(400, "empty input or context length exceeded"))
                .await;
            return Ok(());
        }
        let cached = socket.read_u32_le().await?;
        if prompt > 524288 || cached >= prompt || (!self.cache && cached != 0) {
            return Err(io::Error::other("invalid cached token count"));
        }
        let mut pending = None;
        if let Some(history) = &mut self.discovery {
            let mut tokens = vec![0; prompt as usize * 4];
            socket.read_exact(&mut tokens).await?;
            if let Some(anchors) = &mut history.anchors {
                let report =
                    anchors.observe(&tokens, cached as usize, std::time::SystemTime::now());
                pending = Some(report);
            }
            let (common, boundary, branches) = history.observe(tokens);
            let extra = boundary.saturating_sub(cached as usize);
            eprintln!(
                "prefix_discovery input={prompt} cached={cached} common={common} boundary={boundary} extra={extra} forks={branches:?}"
            );
        }
        let mut generated = 0;
        let mut disconnected = false;
        let mut bytes = Vec::new();
        let length = loop {
            if job.cancelled() || generated == job.limit {
                socket.write_u32_le(0).await?;
                break true;
            }
            socket.write_u32_le(1).await?;
            let size = match socket.read_u32_le().await? {
                u32::MAX => continue, // prefill chunk complete
                0 => break false,
                n if n <= 65537 => (n - 1) as usize,
                _ => return Err(io::Error::other("invalid worker frame")),
            };
            let old = bytes.len();
            bytes.resize(old + size, 0);
            socket.read_exact(&mut bytes[old..]).await?;
            last = tokio::time::Instant::now();
            first.get_or_insert(last);
            generated += 1;
            job.record_token(&bytes[old..], last);
            if old != 0 && matches!(&bytes[old..], b"<think>" | b"</think>") {
                // Flush an incomplete character on its original side of the boundary.
                let partial = String::from_utf8_lossy(&bytes[..old]).into_owned();
                bytes.drain(..old);
                if !job.emit(Event::Text(partial)).await {
                    socket.write_u32_le(0).await?;
                    disconnected = true;
                    break true;
                }
            }
            // A single UTF-8 character may span several vocabulary entries.
            let end = match std::str::from_utf8(&bytes) {
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                _ => bytes.len(),
            };
            if end != 0 {
                let text = String::from_utf8_lossy(&bytes[..end]).into_owned();
                bytes.drain(..end);
                if !job.emit(Event::Text(text)).await {
                    socket.write_u32_le(0).await?;
                    disconnected = true;
                    break true;
                }
                if job.invalid_prefix() {
                    socket.write_u32_le(0).await?;
                    break generated == job.limit;
                }
            }
        };
        if !disconnected && !job.cancelled() {
            if let Some(first) = first {
                job.timings(first - start, last - first, generated - 1);
            }
            if !bytes.is_empty() {
                job.emit(Event::Text(String::from_utf8_lossy(&bytes).into_owned()))
                    .await;
            }
            job.emit(Event::Done {
                timings: Default::default(),
                cached,
                prompt,
                generated,
                length,
            })
            .await;
        }
        if let Some(mut report) = pending
            && let Some(anchors) = self.discovery.as_mut().and_then(|d| d.anchors.as_mut())
        {
            if let Err(error) = anchors.finish(&mut report, generated > 0 || !length) {
                eprintln!("anchor telemetry failed: {error}");
            }
            job.anchor_reports.push(report);
        }
        Ok(())
    }
}

pub struct Mock(pub Duration);

impl Backend for Mock {
    async fn recover(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn generate(&mut self, job: &mut Job) -> io::Result<()> {
        let words = ["Mock", " response"];
        let generated = job.limit.min(words.len() as u32);
        let start = tokio::time::Instant::now();
        let mut last = start;
        for (index, word) in words[..generated as usize].iter().enumerate() {
            tokio::time::sleep(self.0).await;
            let now = tokio::time::Instant::now();
            if index == 0 {
                job.timings(now - start, Duration::ZERO, 0);
            } else {
                job.timings(Duration::ZERO, now - last, 1);
            }
            last = now;
            if job.cancelled() || !job.emit(Event::Text(word.to_string())).await {
                return Ok(());
            }
        }
        job.emit(Event::Done {
            timings: Default::default(),
            cached: 0,
            prompt: 1,
            generated,
            length: generated == job.limit,
        })
        .await;
        Ok(())
    }
}
