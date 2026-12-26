use crate::model::TokenKind;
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

impl crate::model::Sampling {
    fn choose(&mut self, pairs: &[u8]) -> io::Result<u32> {
        let mut cumulative = [0.0; 256];
        let mut total = 0.0;
        let mut max = 0.0;
        let mut previous = f64::INFINITY;
        for (i, pair) in pairs.chunks_exact(8).enumerate() {
            let logit = f32::from_le_bytes(pair[..4].try_into().unwrap()) as f64;
            if !logit.is_finite() || logit > previous {
                return Err(io::Error::other("invalid sorted sampling logits"));
            }
            if i == 0 {
                max = logit;
            }
            previous = logit;
            total += ((logit - max) / self.temperature).exp();
            cumulative[i] = total;
        }
        let cdf = &cumulative[..self.top_k as usize];
        let last = cdf.partition_point(|&p| p < total * self.top_p);
        // SplitMix64 advances once per sampled token, including correction passes.
        let state = match self.seed {
            Some(seed) => seed,
            None => getrandom::u64().map_err(|e| io::Error::other(e.to_string()))?,
        }
        .wrapping_add(0x9e3779b97f4a7c15);
        self.seed = Some(state);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let uniform = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
        let target = uniform * cdf[last];
        Ok(cdf[..last].partition_point(|&p| p <= target) as u32)
    }
}

#[derive(Default)]
struct Discovery {
    anchors: Option<crate::anchors::History>,
    recent: std::collections::VecDeque<Vec<u8>>,
}

impl Discovery {
    fn observe(&mut self, tokens: Vec<u8>, miss: bool) -> (usize, usize, Vec<usize>) {
        let mut common = 0;
        let mut forks = Vec::new();
        for (i, prior) in self.recent.iter().enumerate() {
            let matched = tokens
                .chunks_exact(4)
                .zip(prior.chunks_exact(4))
                .take_while(|(a, b)| a == b)
                .count();
            common = common.max(matched);
            if miss && i + 1 == self.recent.len() {
                let reason = if matched * 4 < tokens.len().min(prior.len()) {
                    "token"
                } else if tokens.len() == prior.len() {
                    "identical"
                } else {
                    "length"
                };
                eprintln!(
                    "prefix_miss previous_tokens={} common_tokens={matched} divergence={reason}",
                    prior.len() / 4
                );
            }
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
fn sampling_respects_nucleus_temperature_and_seed() {
    let data: Vec<u8> = [3f32, 2., 1.]
        .into_iter()
        .flat_map(|v| v.to_le_bytes().into_iter().chain([0; 4]))
        .collect();
    let mut options = crate::model::Sampling {
        temperature: 1.,
        top_k: 3,
        top_p: 0.8,
        seed: Some(42),
    };
    let mut draw = |temp, p| {
        options.temperature = temp;
        options.top_p = p;
        options.seed = Some(42);
        (0..256)
            .map(|_| options.choose(&data).unwrap())
            .collect::<Vec<_>>()
    };
    let ranks = draw(1., 0.8);
    assert!(ranks.contains(&1) && !ranks.contains(&2));
    assert_eq!(ranks, draw(1., 0.8));
    assert!(draw(1., 1.).contains(&2));
    assert_eq!(draw(1., 0.5), vec![0; 256]);
    assert_eq!(draw(0.01, 1.), vec![0; 256]);
}

#[test]
fn discovery_tracks_non_adjacent_forks_and_expires_old_inputs() {
    let mut history = Discovery::default();
    let original = vec![0; 520 * 4];
    assert_eq!(history.observe(original.clone(), true), (0, 0, vec![]));
    history.observe(vec![1; 520 * 4], true);
    let mut branch = original.clone();
    branch[512 * 4 + 3] = 1;
    assert_eq!(history.observe(branch, false), (512, 512, vec![512, 0]));
    for _ in 0..16 {
        history.observe(vec![1; 520 * 4], false);
    }
    assert_eq!(history.observe(original, true).0, 0);
    assert_eq!(
        history.observe(vec![0; 519 * 4], true),
        (519, 256, vec![0; 15])
    );
}

pub struct Worker {
    moe: bool,
    disk: Option<crate::disk::Store>,
    encoder: Option<Command>,
    cache: bool,
    discovery: Option<Discovery>,
    command: Vec<OsString>,
    profile: crate::qwen::Profile,
    process: Child,
    socket: UnixStream,
}

impl Worker {
    pub async fn start(command: Vec<OsString>, profile: crate::qwen::Profile) -> io::Result<Self> {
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
                    Some(dir) => crate::anchors::History::open(dir, &command, profile)?,
                    None => Default::default(),
                });
            }
            _ => return Err(io::Error::other("PREFIX_ANCHORS must be 0 or 1")),
        }
        let disk = match std::env::var_os("PREFIX_KV_DIR") {
            Some(dir) if discovery.as_ref().is_some_and(|d| d.anchors.is_some()) => {
                Some(crate::disk::Store::open(dir, &command, profile)?)
            }
            Some(_) => return Err(io::Error::other("PREFIX_KV_DIR requires PREFIX_ANCHORS=1")),
            None => None,
        };
        let mode = if disk.is_some() {
            Some("Q4S3")
        } else {
            discovery.as_ref().map(|_| "Q4D3")
        };
        let (server, worker) = Socket::pair()?;
        server.set_nonblocking(true)?;
        let mut socket = UnixStream::from_std(server)?;
        let process = Command::new(&command[0])
            .env_remove("API_KEY")
            .env("ASM_MOE_V1", "1")
            .args(&command[1..3])
            .args(mode)
            .args(profile.expert_flag())
            .args(&command[3..])
            .process_group(0)
            .stdin(Stdio::from(OwnedFd::from(worker.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(worker)))
            .kill_on_drop(true)
            .spawn()?;
        let mut version = [0; 4];
        socket.read_exact(&mut version).await?;
        let expected = mode.unwrap_or("Q4W4").as_bytes();
        let context = socket.read_u32_le().await?;
        let moe = context & crate::moe::CAPABILITY != 0;
        if version != expected || context & !crate::moe::CAPABILITY != profile.context() {
            return Err(io::Error::other("incompatible Qwen worker"));
        }
        Ok(Self {
            moe,
            disk,
            encoder: crate::vision::command(profile)?,
            cache,
            discovery,
            command,
            profile,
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
        *self = Self::start(self.command.clone(), self.profile).await?;
        Ok(())
    }

    async fn generate(&mut self, job: &mut Job) -> io::Result<()> {
        let start = tokio::time::Instant::now();
        let mut first = None;
        let mut last = start;
        let socket = &mut self.socket;
        let vision = !job.images.is_empty();
        let frame = if vision {
            let encoder = self
                .encoder
                .as_mut()
                .ok_or_else(|| io::Error::other("missing encoder"))?;
            match crate::vision::encode(encoder, &job.images, self.profile).await {
                Ok(frame) => frame,
                Err(error) => {
                    eprintln!("vision encoder failed: {error}");
                    job.emit(Event::Error(502, "vision encoder failed")).await;
                    return Ok(());
                }
            }
        } else {
            Vec::new()
        };
        let ephemeral = job.is_correction();
        let trace_tokens = job.has_tool_trace();
        if trace_tokens {
            job.record_current_trace_input();
            job.prepare_trace_sampling()?;
        }
        socket
            .write_u32_le(encode_limit_word(
                job.limit,
                self.cache,
                vision,
                ephemeral,
                trace_tokens,
            ))
            .await?;
        socket.write_all(&job.input).await?;
        socket.write_all(&frame).await?;
        let prompt = socket.read_u32_le().await?;
        if prompt == 0 {
            job.emit(Event::Error(400, "empty input or context length exceeded"))
                .await;
            return Ok(());
        }
        let mut cached = socket.read_u32_le().await?;
        if prompt > self.profile.context()
            || cached >= prompt
            || ((!self.cache || vision) && cached != 0)
        {
            return Err(io::Error::other("invalid cached token count"));
        }
        let mut pending = None;
        let mut disk_tokens = Vec::new();
        if let Some(history) = &mut self.discovery {
            let mut tokens = vec![0; prompt as usize * 4];
            socket.read_exact(&mut tokens).await?;
            if !vision && !ephemeral {
                if let Some(anchors) = &mut history.anchors {
                    let report =
                        anchors.observe(&tokens, cached as usize, std::time::SystemTime::now());
                    pending = Some(report);
                }
                if self.disk.is_some() {
                    disk_tokens.clone_from(&tokens);
                }
                let (common, boundary, branches) =
                    history.observe(tokens, cached == 0 && self.cache);
                let extra = boundary.saturating_sub(cached as usize);
                eprintln!(
                    "prefix_discovery input={prompt} cached={cached} common={common} boundary={boundary} extra={extra} forks={branches:?}"
                );
            }
        }
        if let Some(store) = &self.disk {
            let armed = pending.as_ref().map_or(0, |r| r.armed);
            socket.write_u32_le(armed as u32).await?;
            let restore = if cached == 0 && !vision && !ephemeral {
                store.find(&disk_tokens)?
            } else {
                None
            };
            if let Some((depth, file)) = restore {
                socket.write_u32_le(depth as u32).await?;
                crate::disk::restore(socket, file).await?;
                cached = depth as u32;
                eprintln!("prefix_disk restored={depth}");
            } else {
                socket.write_u32_le(0).await?;
            }
        }
        let mut generated = 0;
        let mut disconnected = false;
        let mut protocol_failed = false;
        let mut bytes = Vec::new();
        if trace_tokens {
            job.record_trace_prompt_cache(prompt, cached);
        }
        let mut session = crate::q4w4::WorkerSession::after_prompt(prompt, cached);
        let length = loop {
            if job.cancelled() || generated == job.limit {
                socket.write_u32_le(0).await?;
                break true;
            }
            let k = if let Some(forced) =
                job.forced_token_for_phase(session.can_force(), generated, bytes.is_empty())
            {
                if trace_tokens {
                    job.mark_trace_wrap_up();
                }
                socket.write_u32_le(forced | 0x8000_0000).await?;
                0
            } else {
                let k = job.sampling.as_ref().map_or(0, |s| s.top_k);
                socket.write_u32_le(1 + k).await?;
                k
            };
            let mut frame = socket.read_u32_le().await?;
            if frame == crate::q4w4::SAMPLING {
                if k == 0 {
                    return Err(io::Error::other("unexpected sampling frame"));
                }
                let options = job
                    .sampling
                    .as_mut()
                    .ok_or_else(|| io::Error::other("unexpected sampling frame"))?;
                let mut pairs = [0u8; 256 * 8];
                let data = &mut pairs[..k as usize * 8];
                socket.read_exact(data).await?;
                let seed = options.seed;
                let rank = options.choose(data)?;
                if trace_tokens {
                    job.record_trace_scores(generated, seed, rank, data);
                }
                socket.write_u32_le(rank).await?;
                frame = socket.read_u32_le().await?;
            }
            // Trace frames (-4, token_id) precede the token bytes for the same grant
            // word; read the following frame without sending another grant word.
            while trace_tokens && frame == crate::q4w4::TRACE {
                let token_id = socket.read_u32_le().await?;
                job.record_trace_token_id(token_id);
                frame = socket.read_u32_le().await?;
            }
            let size = match frame {
                crate::q4w4::PREFILL_PROGRESS => {
                    session.observe_progress();
                    continue;
                }
                crate::q4w4::READY_TO_WRITE => {
                    session.observe_ready();
                    continue;
                }
                crate::q4w4::PROTOCOL_ERROR => {
                    protocol_failed = true;
                    break false;
                }
                crate::q4w4::SNAPSHOT if !vision && self.disk.is_some() => {
                    let depth = socket.read_u32_le().await? as usize;
                    self.disk
                        .as_ref()
                        .unwrap()
                        .capture(socket, &disk_tokens, depth)
                        .await?;
                    continue;
                }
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
            session.observe_token();
            let kind = job.record_token(&bytes[old..], last);
            if old != 0 && kind != TokenKind::Text {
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
        // Even a cancelled grant has a trailer. Drain it before the next prompt.
        if self.moe {
            job.moe.include(crate::moe::read_pass(socket).await?);
        }
        if protocol_failed {
            job.emit(Event::Error(502, "worker rejected grant")).await;
        } else if !disconnected && !job.cancelled() {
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

fn encode_limit_word(
    limit: u32,
    cache: bool,
    vision: bool,
    preserve_prefix: bool,
    trace_tokens: bool,
) -> u32 {
    limit
        | (u32::from(!cache || vision) << 31)
        | (u32::from(vision) << 30)
        | (u32::from(preserve_prefix) << 29)
        | (u32::from(trace_tokens) << 28)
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

/// Multi-slot mock backend implementing iteration-level continuous batching
/// for tests and `--mock` deployments with `MAX_BATCH_SIZE > 1`.
pub struct MockBatch {
    delay: Duration,
    max_batch: usize,
    cursors: Vec<u32>,
}

impl MockBatch {
    pub fn new(delay: Duration, max_batch: usize) -> Self {
        Self {
            delay,
            max_batch: max_batch.max(1),
            cursors: vec![0; max_batch.max(1)],
        }
    }
}

impl crate::scheduler::BatchBackend for MockBatch {
    fn max_batch(&self) -> usize {
        self.max_batch
    }

    async fn admit(&mut self, slot: usize, _job: &mut Job) -> io::Result<()> {
        self.cursors[slot] = 0;
        Ok(())
    }

    async fn step(
        &mut self,
        slots: &mut [(usize, &mut Job)],
    ) -> io::Result<Vec<(usize, crate::scheduler::BatchSlotOutcome)>> {
        use crate::scheduler::BatchSlotOutcome;
        let words = ["Mock", " response"];
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        let mut outcomes = Vec::with_capacity(slots.len());
        for (slot, job) in slots.iter_mut() {
            if job.cancelled() {
                outcomes.push((*slot, BatchSlotOutcome::Cancelled));
                continue;
            }
            let target = job.limit.min(words.len() as u32);
            let idx = self.cursors[*slot];
            if idx < target {
                if !job.emit(Event::Text(words[idx as usize].to_string())).await {
                    outcomes.push((*slot, BatchSlotOutcome::Cancelled));
                    continue;
                }
                self.cursors[*slot] = idx + 1;
            }
            if self.cursors[*slot] >= target {
                job.emit(Event::Done {
                    timings: Default::default(),
                    cached: 0,
                    prompt: 1,
                    generated: self.cursors[*slot],
                    length: self.cursors[*slot] == job.limit,
                })
                .await;
                outcomes.push((*slot, BatchSlotOutcome::Finished));
            } else {
                outcomes.push((*slot, BatchSlotOutcome::Running));
            }
        }
        Ok(outcomes)
    }

    async fn drop_slot(&mut self, slot: usize) -> io::Result<()> {
        if let Some(cursor) = self.cursors.get_mut(slot) {
            *cursor = 0;
        }
        Ok(())
    }

    async fn recover(&mut self) -> io::Result<()> {
        self.cursors.fill(0);
        Ok(())
    }
}

#[test]
fn limit_word_flags_encode_cache_vision_preserve_prefix_and_trace() {
    assert_eq!(encode_limit_word(128, true, false, false, false), 128);
    assert_eq!(
        encode_limit_word(128, false, false, false, false),
        128 | (1 << 31)
    );
    assert_eq!(
        encode_limit_word(128, true, true, false, false),
        128 | (1 << 31) | (1 << 30)
    );
    assert_eq!(
        encode_limit_word(128, true, false, true, false),
        128 | (1 << 29)
    );
    assert_eq!(
        encode_limit_word(128, true, false, false, true),
        128 | (1 << 28)
    );
    assert_eq!(
        encode_limit_word(128, true, false, true, true),
        128 | (1 << 29) | (1 << 28)
    );
}
