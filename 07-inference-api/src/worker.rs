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

pub struct Worker {
    cache: bool,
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
        let (server, worker) = Socket::pair()?;
        server.set_nonblocking(true)?;
        let mut socket = UnixStream::from_std(server)?;
        let process = Command::new(&command[0])
            .env_remove("API_KEY")
            .args(&command[1..])
            .process_group(0)
            .stdin(Stdio::from(OwnedFd::from(worker.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(worker)))
            .kill_on_drop(true)
            .spawn()?;
        let mut version = [0; 4];
        socket.read_exact(&mut version).await?;
        if &version != b"Q4W2" || socket.read_u32_le().await? != 524288 {
            return Err(io::Error::other("incompatible Qwen4 worker"));
        }
        Ok(Self {
            cache,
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
        if cached >= prompt || (!self.cache && cached != 0) {
            return Err(io::Error::other("invalid cached token count"));
        }
        let mut generated = 0;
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
                    return Ok(());
                }
                if job.invalid_prefix() {
                    socket.write_u32_le(0).await?;
                    break generated == job.limit;
                }
            }
        };
        if !job.cancelled() {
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
