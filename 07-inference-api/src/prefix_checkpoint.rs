use std::{
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};
use crate::prefix_delta::{ChainLink, DeltaChainReader, SnapshotLayout};
use crate::prefix_ram::SharedPayload;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
    sync::watch,
};

const PROTOCOL_MODE: &str = "Q4S3";
const TERMINAL: &str = "q4kv";
const ANCHOR: &str = "q4anchor";
// A full four-window grant: capture once before a long, mutable suffix.
const FALLBACK_DEPTH: usize = 32 * 1024;
const LIMIT: u64 = 16 << 30;
const CHUNK: usize = 4 << 20;
const CHECKSUM_LEN: usize = 32;
const TOKENS_PER_BLOCK: usize = 256;
const BYTES_PER_TOKEN: usize = 4;
const BLOCK_BYTES: usize = TOKENS_PER_BLOCK * BYTES_PER_TOKEN;
const MIN_TAIL_BYTES: usize = 8 * BYTES_PER_TOKEN;
pub(crate) const DEFAULT_FLUSH_INTERVAL: Duration = Duration::from_secs(5 * 60);
pub(crate) const DEFAULT_IDLE_FLUSH: Duration = Duration::from_secs(30);
const MAX_FLUSH_SECS: u64 = 24 * 3600;

/// Schedule governing when RAM-held dirty checkpoints are written to SSD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlushPolicy {
    pub periodic: Duration,
    pub idle: Duration,
}

impl FlushPolicy {
    pub fn from_env() -> io::Result<Self> {
        Ok(Self {
            periodic: parse_flush_secs(
                "PREFIX_KV_FLUSH_INTERVAL_SECS",
                std::env::var_os("PREFIX_KV_FLUSH_INTERVAL_SECS").as_deref(),
                DEFAULT_FLUSH_INTERVAL,
            )?,
            idle: parse_flush_secs(
                "PREFIX_KV_IDLE_FLUSH_SECS",
                std::env::var_os("PREFIX_KV_IDLE_FLUSH_SECS").as_deref(),
                DEFAULT_IDLE_FLUSH,
            )?,
        })
    }

    /// True when new captures should land in RAM first instead of writing synchronously.
    pub fn deferred_enabled(self) -> bool {
        !self.periodic.is_zero() || !self.idle.is_zero()
    }

    /// Polling cadence for the background flush loop.
    fn tick_interval(self) -> Duration {
        let mut step = Duration::from_secs(10);
        if !self.idle.is_zero() {
            step = step.min(self.idle / 2);
        }
        if !self.periodic.is_zero() {
            step = step.min(self.periodic / 4);
        }
        step.max(Duration::from_millis(25))
    }
}

impl Default for FlushPolicy {
    fn default() -> Self {
        Self {
            periodic: DEFAULT_FLUSH_INTERVAL,
            idle: DEFAULT_IDLE_FLUSH,
        }
    }
}

fn parse_flush_secs(
    name: &str,
    value: Option<&OsStr>,
    default: Duration,
) -> io::Result<Duration> {
    let Some(value) = value else {
        return Ok(default);
    };
    match value.to_str().and_then(|s| s.parse::<u64>().ok()) {
        Some(secs) if secs <= MAX_FLUSH_SECS => Ok(Duration::from_secs(secs)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name} must be an integer between 0 and {MAX_FLUSH_SECS}"),
        )),
    }
}

/// RAII guard marking an active request so idle flushes wait until requests finish.
pub struct RequestActivity<'a> {
    store: &'a PrefixCheckpoints,
}

impl Drop for RequestActivity<'_> {
    fn drop(&mut self) {
        if self.store.in_flight.fetch_sub(1, Ordering::AcqRel) == 1
            && let Ok(mut last) = self.store.last_idle.lock()
        {
            *last = Instant::now();
        }
    }
}

/// Outcome of handling a worker snapshot stream for a single prefix depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureOutcome {
    /// Accepted a new checkpoint into RAM (or disk when deferred writeback is off).
    Captured { bytes: u64 },
    /// Reused an existing fresh checkpoint and drained the stream without writing.
    SkippedExisting,
    /// Dropped a snapshot stream that exceeded the configured byte limit.
    SkippedOversized { bytes: u64 },
}

/// Self-contained RAM + disk store and Q4S3 wire coordinator for text prefix KV checkpoints.
pub struct PrefixCheckpoints {
    dir: PathBuf,
    scope: blake3::Hash,
    /// Previous worker-inclusive namespace, kept so an API upgrade can still restore.
    legacy_scope: Option<blake3::Hash>,
    /// Namespace of header-less checkpoints, read-only once deltas are in use.
    raw_scope: Option<blake3::Hash>,
    limit: u64,
    ttl: Duration,
    ram: crate::prefix_ram::PrefixRam,
    policy: FlushPolicy,
    flush_lock: Mutex<()>,
    in_flight: AtomicUsize,
    last_idle: Mutex<Instant>,
}

impl Drop for PrefixCheckpoints {
    fn drop(&mut self) {
        if let Err(err) = self.flush_all() {
            eprintln!("prefix_disk shutdown flush failed: {err}");
        }
    }
}

pub(crate) enum CheckpointSource {
    Disk(File),
    Ram(Cursor<SharedPayload>),
}

impl CheckpointSource {
    fn total_len(&self) -> io::Result<u64> {
        match self {
            Self::Disk(file) => Ok(file.metadata()?.len()),
            Self::Ram(payload) => Ok(payload.get_ref().len() as u64),
        }
    }
}

impl Read for CheckpointSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Disk(file) => std::io::Read::read(file, buf),
            Self::Ram(payload) => std::io::Read::read(payload, buf),
        }
    }
}

impl Seek for CheckpointSource {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::Disk(file) => file.seek(pos),
            Self::Ram(payload) => payload.seek(pos),
        }
    }
}

pub(crate) enum RestoredCheckpoint {
    Disk(File),
    Ram(Cursor<SharedPayload>),
    Delta {
        reader: DeltaChainReader<CheckpointSource>,
        expected_len: u64,
    },
}

impl Read for RestoredCheckpoint {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Disk(file) => std::io::Read::read(file, buf),
            Self::Ram(payload) => std::io::Read::read(payload, buf),
            Self::Delta { reader, .. } => reader.read(buf),
        }
    }
}

impl PrefixCheckpoints {
    /// Open the checkpoint store when `PREFIX_KV_DIR` is configured.
    ///
    /// Returns `Ok(None)` when disk checkpointing is disabled.
    pub fn from_env(
        anchors_enabled: bool,
        command: &[OsString],
        profile: crate::qwen::Profile,
    ) -> io::Result<Option<Self>> {
        Self::from_config(
            std::env::var_os("PREFIX_KV_DIR"),
            anchors_enabled,
            command,
            profile,
        )
    }

    fn from_config(
        dir: Option<OsString>,
        anchors_enabled: bool,
        command: &[OsString],
        profile: crate::qwen::Profile,
    ) -> io::Result<Option<Self>> {
        let Some(dir) = dir else {
            return Ok(None);
        };
        if !anchors_enabled {
            return Err(io::Error::other("PREFIX_KV_DIR requires PREFIX_ANCHORS=1"));
        }
        Self::open(dir, command, profile).map(Some)
    }

    /// Open a private (0700) checkpoint directory bound to the model weights and quantization.
    pub fn open(
        dir: OsString,
        command: &[OsString],
        profile: crate::qwen::Profile,
    ) -> io::Result<Self> {
        let dir = PathBuf::from(dir).canonicalize()?;
        if !dir.is_dir() || dir.metadata()?.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::other(
                "PREFIX_KV_DIR requires a private directory (0700)",
            ));
        }
        let raw = identity(command, profile)?;
        let legacy = legacy_worker_identity(command, profile)?;
        let store = Self {
            dir,
            scope: delta_identity(raw),
            legacy_scope: (legacy != raw).then_some(legacy),
            raw_scope: Some(raw),
            limit: LIMIT,
            ttl: crate::prefix_retention::from_env()?,
            ram: crate::prefix_ram::PrefixRam::new(crate::prefix_ram::DEFAULT_RAM_LIMIT),
            policy: FlushPolicy::from_env()?,
            flush_lock: Mutex::new(()),
            in_flight: AtomicUsize::new(0),
            last_idle: Mutex::new(Instant::now()),
        };
        store.prune(0)?;
        Ok(store)
    }

    /// Mark an active request so idle flushes wait until generation finishes.
    pub fn begin_request(&self) -> RequestActivity<'_> {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        RequestActivity { store: self }
    }

    /// Elapsed idle time when no request is in flight.
    pub fn idle_for(&self) -> Option<Duration> {
        if self.in_flight.load(Ordering::Acquire) != 0 {
            return None;
        }
        self.last_idle.lock().ok().map(|last| last.elapsed())
    }

    /// Flush every dirty RAM checkpoint atomically to SSD.
    pub fn flush_all(&self) -> io::Result<usize> {
        self.flush_snapshots(None)
    }

    /// Flush dirty checkpoints that satisfy the idle or periodic schedule.
    pub fn flush_due(&self) -> io::Result<usize> {
        if !self.ram.has_dirty() {
            return Ok(0);
        }
        if !self.policy.idle.is_zero()
            && self.idle_for().is_some_and(|idle| idle >= self.policy.idle)
        {
            return self.flush_all();
        }
        if !self.policy.periodic.is_zero()
            && self
                .ram
                .oldest_dirty_age()
                .is_some_and(|age| age >= self.policy.periodic)
        {
            return self.flush_snapshots(Some(self.policy.periodic));
        }
        Ok(0)
    }

    /// Spawn the background periodic + idle SSD flusher until `shutdown` fires.
    pub fn spawn_flusher(
        self: &Arc<Self>,
        mut shutdown: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let store = Arc::clone(self);
        let cadence = self.policy.tick_interval();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(cadence);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let flush_store = Arc::clone(&store);
                        match tokio::task::spawn_blocking(move || flush_store.flush_due()).await {
                            Ok(Ok(_)) => {}
                            Ok(Err(err)) => eprintln!("prefix_disk background flush failed: {err}"),
                            Err(err) => eprintln!("prefix_disk background flush join failed: {err}"),
                        }
                    }
                    _ = shutdown.changed() => {
                        if *shutdown.borrow() {
                            break;
                        }
                    }
                }
            }
        })
    }

    fn flush_snapshots(&self, min_age: Option<Duration>) -> io::Result<usize> {
        let _guard = self.lock_disk()?;
        let dirty = self.ram.dirty_snapshots(min_age);
        if dirty.is_empty() {
            return Ok(0);
        }
        let started = Instant::now();
        let mut flushed = 0usize;
        let mut flushed_bytes = 0u64;
        for entry in dirty {
            self.persist_locked(&entry.path, &entry.payload)?;
            self.ram.mark_clean(&entry.path, entry.captured_at);
            flushed += 1;
            flushed_bytes += entry.payload.len() as u64;
        }
        eprintln!(
            "prefix_disk flushed count={flushed} bytes={flushed_bytes} ms={}",
            started.elapsed().as_millis()
        );
        Ok(flushed)
    }

    /// Wire protocol version required when disk checkpointing is enabled.
    pub fn protocol_mode(&self) -> &'static str {
        PROTOCOL_MODE
    }

    /// Exchange armed anchor and restore depth words with a `Q4S3` worker.
    ///
    /// Suppresses `armed` when a fresh checkpoint for that anchor already exists
    /// or when a restored prefix already covers it.
    pub async fn negotiate(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        armed: usize,
        eligible_to_restore: bool,
    ) -> io::Result<Option<usize>> {
        let started = Instant::now();
        let restore = if eligible_to_restore {
            self.find(tokens)?
        } else {
            None
        };
        let lookup_us = started.elapsed().as_micros();
        let armed = if eligible_to_restore
            && restore.is_none()
            && armed == 0
            && terminal_depth(tokens) > FALLBACK_DEPTH
        {
            FALLBACK_DEPTH
        } else {
            armed
        };
        let effective_armed =
            self.effective_armed(tokens, armed, restore.as_ref().map(|(d, _)| *d))?;
        socket.write_u32_le(effective_armed as u32).await?;
        let Some((depth, source)) = restore else {
            socket.write_u32_le(0).await?;
            if eligible_to_restore {
                eprintln!("prefix_disk miss lookup_us={lookup_us} armed={effective_armed}");
            }
            return Ok(None);
        };
        let transfer = Instant::now();
        socket.write_u32_le(depth as u32).await?;
        restore_checkpoint(socket, source).await?;
        eprintln!(
            "prefix_disk restored={depth} lookup_us={lookup_us} transfer_us={}",
            transfer.elapsed().as_micros()
        );
        Ok(Some(depth))
    }

    /// Read the snapshot depth word emitted after `SNAPSHOT` and optionally
    /// negotiate an incremental delta base before capturing the stream.
    pub async fn handle_snapshot_delta(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        delta_enabled: bool,
    ) -> io::Result<CaptureOutcome> {
        let depth = socket.read_u32_le().await? as usize;
        let started = Instant::now();
        let outcome = if delta_enabled {
            self.capture_delta(socket, tokens, depth).await?
        } else {
            self.capture_with_layout(socket, tokens, depth, None)
                .await?
        };
        eprintln!(
            "prefix_disk depth={depth} snapshot_us={}",
            started.elapsed().as_micros()
        );
        Ok(outcome)
    }

    async fn capture_delta(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        depth: usize,
    ) -> io::Result<CaptureOutcome> {
        let (existing, path) = self.capture_paths(tokens, depth)?;
        let prefix = &tokens[..depth * BYTES_PER_TOKEN];
        let mut buffer = vec![0; CHUNK];
        if self.has_fresh_checkpoint(&existing, prefix, self.scope)? {
            // Already cached: ask for the smallest slice and discard it.
            let base_depth = depth.saturating_sub(TOKENS_PER_BLOCK) as u32;
            socket.write_u32_le(base_depth).await?;
            SnapshotLayout::read_wire(socket, base_depth).await?;
            return self
                .reuse_existing(socket, &existing, &path, prefix, depth, &mut buffer)
                .await;
        }
        let plan = self.plan_delta(tokens, depth, is_anchor(&path))?;
        socket.write_u32_le(plan.base_depth).await?;
        let layout = SnapshotLayout::read_wire(socket, plan.base_depth).await?;
        self.drop_stale_twin(&existing, &path)?;
        let outcome = self
            .write_checkpoint(socket, &path, prefix, depth, Some(layout), &mut buffer)
            .await?;
        if matches!(outcome, CaptureOutcome::Captured { .. }) {
            self.settle_delta_plan(&plan, &path)?;
        }
        Ok(outcome)
    }

    /// Keep ancestors at least as fresh as the delta that depends on them,
    /// and drop the unflushed terminal this capture replaces.
    fn settle_delta_plan(&self, plan: &DeltaPlan, path: &Path) -> io::Result<()> {
        for ancestor in plan.ancestors.iter().rev() {
            self.refresh_checkpoint(ancestor)?;
        }
        if let Some(replaced) = &plan.replaces {
            self.ram.supersede(replaced, path);
        }
        Ok(())
    }

    fn refresh_checkpoint(&self, path: &Path) -> io::Result<()> {
        self.ram.promote_path(path, path);
        match touch_checkpoint(path) {
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
            other => other,
        }
    }

    /// Choose the nearest usable ancestor `< depth` by reading headers only.
    ///
    /// Checksums are verified on restore, so capture never rereads the chain.
    /// Anchors depend only on anchors, which keeps pruning from orphaning them.
    /// An unflushed terminal delta is replaced by its successor.
    fn plan_delta(&self, tokens: &[u8], depth: usize, anchor: bool) -> io::Result<DeltaPlan> {
        let entries = self.index(tokens, self.scope);
        let mut replaces = None;
        for (cand_depth, terminal) in entries.iter().rev() {
            if *cand_depth >= depth {
                continue;
            }
            let path = self.existing_path(terminal.clone())?;
            if anchor && !is_anchor(&path) {
                continue;
            }
            let Some(layout) = self.peek_layout(&path, *cand_depth, tokens)? else {
                if self.ram.has_path(&path) || path.try_exists()? {
                    break;
                }
                continue;
            };
            if !anchor && layout.base_depth != 0 && self.is_replaceable(&path, *cand_depth, tokens) {
                replaces = Some(path);
                let base = layout.base_depth as usize;
                return self.plan_from(&entries, base, tokens, replaces);
            }
            return self.plan_from(&entries, *cand_depth, tokens, replaces);
        }
        Ok(DeltaPlan::default())
    }

    fn is_replaceable(&self, path: &Path, depth: usize, tokens: &[u8]) -> bool {
        !is_anchor(path)
            && self
                .ram
                .has_fresh_dirty(path, &tokens[..depth * BYTES_PER_TOKEN], self.ttl)
    }

    fn plan_from(
        &self,
        entries: &[(usize, PathBuf)],
        base: usize,
        tokens: &[u8],
        replaces: Option<PathBuf>,
    ) -> io::Result<DeltaPlan> {
        let mut ancestors = Vec::new();
        let mut target = base;
        while ancestors.len() + 1 < crate::prefix_delta::MAX_CHAIN {
            let Some((_, terminal)) = entries.iter().find(|(d, _)| *d == target) else {
                break;
            };
            let path = self.existing_path(terminal.clone())?;
            let Some(layout) = self.peek_layout(&path, target, tokens)? else {
                break;
            };
            ancestors.push(path);
            let next = layout.base_depth as usize;
            if next == 0 {
                return Ok(DeltaPlan {
                    base_depth: base as u32,
                    ancestors,
                    replaces,
                });
            }
            if next >= target {
                break;
            }
            target = next;
        }
        Ok(DeltaPlan::default())
    }

    /// Read only the layout header of a stored checkpoint.
    fn peek_layout(
        &self,
        path: &Path,
        depth: usize,
        tokens: &[u8],
    ) -> io::Result<Option<SnapshotLayout>> {
        let start = (CHECKSUM_LEN + depth * BYTES_PER_TOKEN) as u64;
        let mut source = if let Some((_, payload)) = self.ram.lookup_path(path, tokens) {
            CheckpointSource::Ram(payload)
        } else if let Some(file) = open_if_exists(path)? {
            if !self.is_fresh(&file.metadata()?)? {
                return Ok(None);
            }
            CheckpointSource::Disk(file)
        } else {
            return Ok(None);
        };
        let total = source.total_len()?;
        source.seek(SeekFrom::Start(start))?;
        let Ok(Some(layout)) = SnapshotLayout::parse_header(&mut source) else {
            return Ok(None);
        };
        let expected = start + layout.header_len() as u64;
        let fits = layout
            .payload_len()
            .is_ok_and(|len| expected.checked_add(len) == Some(total));
        Ok(fits.then_some(layout))
    }

    /// Find the longest fresh, checksum-verified checkpoint matching `tokens`.
    pub(crate) fn find(&self, tokens: &[u8]) -> io::Result<Option<(usize, RestoredCheckpoint)>> {
        self.prune(0)?;
        self.ram.retain_existing(self.ttl);
        let mut best: Option<(usize, RestoredCheckpoint)> = None;
        for scope in self.lookup_scopes() {
            if let Some(found) = self.find_in_scope(tokens, scope)?
                && best.as_ref().is_none_or(|(depth, _)| found.0 > *depth)
            {
                best = Some(found);
            }
        }
        Ok(best)
    }

    fn lookup_scopes(&self) -> impl Iterator<Item = blake3::Hash> {
        std::iter::once(self.scope)
            .chain(self.raw_scope)
            .chain(self.legacy_scope)
    }

    fn find_in_scope(
        &self,
        tokens: &[u8],
        scope: blake3::Hash,
    ) -> io::Result<Option<(usize, RestoredCheckpoint)>> {
        let entries = self.index(tokens, scope);
        for (depth, path) in entries.iter().rev() {
            let Some((resolved_path, mut source)) =
                self.open_verified_source(*depth, path.clone(), tokens, scope)?
            else {
                continue;
            };
            let layout = match SnapshotLayout::parse_header(&mut source) {
                Ok(layout) => layout,
                Err(_) => {
                    self.discard_checkpoint(&resolved_path, *depth, "corrupt delta header")?;
                    continue;
                }
            };
            let Some(layout) = layout else {
                // Legacy raw full checkpoint.
                return Ok(Some((*depth, source_into_restored(source))));
            };
            let data_start = source.stream_position()?;
            let remaining = source.total_len()?.saturating_sub(data_start);
            if layout.payload_len().ok() != Some(remaining) {
                self.discard_checkpoint(&resolved_path, *depth, "delta payload length mismatch")?;
                continue;
            }
            if layout.base_depth == 0 {
                return Ok(Some((*depth, source_into_restored(source))));
            }
            let Some(mut chain) =
                self.resolve_delta_chain(&entries, layout.base_depth as usize, tokens, scope)?
            else {
                self.discard_checkpoint(&resolved_path, *depth, "missing delta ancestor")?;
                continue;
            };
            chain.push(ChainLink {
                source,
                data_start,
                layout,
            });
            match DeltaChainReader::new(chain) {
                Ok((reader, expected_len)) => {
                    return Ok(Some((
                        *depth,
                        RestoredCheckpoint::Delta {
                            reader,
                            expected_len,
                        },
                    )));
                }
                Err(_) => {
                    self.discard_checkpoint(&resolved_path, *depth, "incompatible delta chain")?;
                }
            }
        }
        Ok(None)
    }

    fn open_verified_source(
        &self,
        depth: usize,
        terminal: PathBuf,
        tokens: &[u8],
        scope: blake3::Hash,
    ) -> io::Result<Option<(PathBuf, CheckpointSource)>> {
        let path = self.existing_path(terminal)?;
        if let Some((ram_depth, mut payload)) = self.ram.lookup_path(&path, tokens) {
            payload.set_position((CHECKSUM_LEN + ram_depth * BYTES_PER_TOKEN) as u64);
            return Ok(Some((path, CheckpointSource::Ram(payload))));
        }
        let mut file = match open_if_exists(&path)? {
            Some(file) => file,
            None => return Ok(None),
        };
        let prefix = &tokens[..depth * BYTES_PER_TOKEN];
        if self.verify_checkpoint(&mut file, prefix, scope)? {
            file.seek(SeekFrom::Start((CHECKSUM_LEN + prefix.len()) as u64))?;
            let _ = self.remember_file(&path, prefix);
            return Ok(Some((path, CheckpointSource::Disk(file))));
        }
        self.discard_checkpoint(&path, depth, "invalid checksum")?;
        Ok(None)
    }

    fn resolve_delta_chain(
        &self,
        entries: &[(usize, PathBuf)],
        leaf_depth: usize,
        tokens: &[u8],
        scope: blake3::Hash,
    ) -> io::Result<Option<Vec<ChainLink<CheckpointSource>>>> {
        let mut reversed = Vec::new();
        let mut target = leaf_depth;
        while reversed.len() < crate::prefix_delta::MAX_CHAIN {
            let Some((_, terminal)) = entries.iter().find(|(d, _)| *d == target) else {
                return Ok(None);
            };
            let Some((_, mut source)) =
                self.open_verified_source(target, terminal.clone(), tokens, scope)?
            else {
                return Ok(None);
            };
            let Ok(Some(layout)) = SnapshotLayout::parse_header(&mut source)
            else {
                return Ok(None);
            };
            let data_start = source.stream_position()?;
            let remaining = source.total_len()?.saturating_sub(data_start);
            if layout.payload_len().ok() != Some(remaining) {
                return Ok(None);
            }
            let next_base = layout.base_depth as usize;
            reversed.push(ChainLink {
                source,
                data_start,
                layout,
            });
            if next_base == 0 {
                reversed.reverse();
                return Ok(Some(reversed));
            }
            if next_base >= target {
                return Ok(None);
            }
            target = next_base;
        }
        Ok(None)
    }

    fn discard_checkpoint(&self, path: &Path, depth: usize, reason: &str) -> io::Result<()> {
        eprintln!("prefix_disk invalid checkpoint at depth {depth} ({reason}); discarding");
        self.ram.forget(path);
        if path.try_exists()? {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    /// Stream and hold a snapshot in RAM (or write directly when deferred flush is disabled).
    pub async fn capture(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        depth: usize,
    ) -> io::Result<CaptureOutcome> {
        self.capture_with_layout(socket, tokens, depth, None).await
    }

    async fn capture_with_layout(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        depth: usize,
        layout: Option<SnapshotLayout>,
    ) -> io::Result<CaptureOutcome> {
        let (existing, path) = self.capture_paths(tokens, depth)?;
        let prefix = &tokens[..depth * BYTES_PER_TOKEN];
        let mut buffer = vec![0; CHUNK];
        if self.has_fresh_checkpoint(&existing, prefix, self.scope)? {
            return self
                .reuse_existing(socket, &existing, &path, prefix, depth, &mut buffer)
                .await;
        }
        self.drop_stale_twin(&existing, &path)?;
        self.write_checkpoint(socket, &path, prefix, depth, layout, &mut buffer)
            .await
    }

    async fn reuse_existing(
        &self,
        socket: &mut UnixStream,
        existing: &Path,
        path: &Path,
        prefix: &[u8],
        depth: usize,
        buffer: &mut [u8],
    ) -> io::Result<CaptureOutcome> {
        drain_stream(socket, buffer).await?;
        self.promote_checkpoint(existing, path)?;
        self.refresh_checkpoint(path)?;
        if !self.ram.has_path(path) && path.try_exists()? {
            self.remember_file(path, prefix)?;
        }
        eprintln!("prefix_disk skipped_existing={depth}");
        Ok(CaptureOutcome::SkippedExisting)
    }

    fn promote_checkpoint(&self, from: &Path, to: &Path) -> io::Result<()> {
        if from == to {
            return Ok(());
        }
        let _guard = self.lock_disk()?;
        self.ram.promote_path(from, to);
        if from.try_exists()? {
            fs::rename(from, to)?;
        }
        Ok(())
    }

    fn drop_stale_twin(&self, existing: &Path, path: &Path) -> io::Result<()> {
        if existing != path {
            self.ram.forget(existing);
            if existing.try_exists()? {
                fs::remove_file(existing)?;
            }
        }
        Ok(())
    }

    fn existing_path(&self, terminal: PathBuf) -> io::Result<PathBuf> {
        let anchor = terminal.with_extension(ANCHOR);
        if self.ram.has_path(&anchor) || anchor.try_exists()? {
            Ok(anchor)
        } else {
            Ok(terminal)
        }
    }

    fn capture_paths(&self, tokens: &[u8], depth: usize) -> io::Result<(PathBuf, PathBuf)> {
        let terminal = self
            .checkpoint_path(tokens, depth)
            .ok_or_else(|| io::Error::other("invalid snapshot depth"))?;
        let existing = self.existing_path(terminal)?;
        let target = if depth < terminal_depth(tokens) {
            existing.with_extension(ANCHOR)
        } else {
            existing.clone()
        };
        Ok((existing, target))
    }

    fn effective_armed(
        &self,
        tokens: &[u8],
        armed: usize,
        restored: Option<usize>,
    ) -> io::Result<usize> {
        if armed == 0 {
            return Ok(0);
        }
        if restored.is_some_and(|depth| armed <= depth) {
            return Ok(0);
        }
        let (existing, target) = self.capture_paths(tokens, armed)?;
        if self.has_fresh_checkpoint(&existing, &tokens[..armed * BYTES_PER_TOKEN], self.scope)? {
            self.promote_checkpoint(&existing, &target)?;
            return Ok(0);
        }
        Ok(armed)
    }

    fn has_fresh_checkpoint(
        &self,
        path: &Path,
        prefix: &[u8],
        scope: blake3::Hash,
    ) -> io::Result<bool> {
        if self.ram.has_fresh_dirty(path, prefix, self.ttl) {
            return Ok(true);
        }
        let Some(mut file) = open_if_exists(path)? else {
            return Ok(false);
        };
        let meta = file.metadata()?;
        if !meta.is_file() || !self.is_fresh(&meta)? {
            return Ok(false);
        }
        self.verify_checkpoint(&mut file, prefix, scope)
    }

    fn verify_checkpoint(
        &self,
        file: &mut File,
        prefix: &[u8],
        scope: blake3::Hash,
    ) -> io::Result<bool> {
        if file.metadata()?.len() <= (CHECKSUM_LEN + prefix.len()) as u64 {
            return Ok(false);
        }
        let Some((checksum, saved_prefix)) = read_header(file, prefix.len())? else {
            return Ok(false);
        };
        if saved_prefix != prefix {
            return Ok(false);
        }
        let mut hash = blake3::Hasher::new();
        hash.update(scope.as_bytes()).update(&saved_prefix);
        hash.update_reader(file)?;
        Ok(hash.finalize().as_bytes() == &checksum)
    }

    async fn write_checkpoint(
        &self,
        socket: &mut UnixStream,
        path: &Path,
        prefix: &[u8],
        depth: usize,
        layout: Option<SnapshotLayout>,
        buffer: &mut [u8],
    ) -> io::Result<CaptureOutcome> {
        let mut hash = blake3::Hasher::new();
        hash.update(self.scope.as_bytes()).update(prefix);
        let header_bytes = layout.as_ref().map_or(0, |l| l.header_len());
        let expected_raw = match &layout {
            Some(l) => Some(l.payload_len()?),
            None => None,
        };
        let base_depth = layout.as_ref().map_or(0, |l| l.base_depth);
        let reserve = expected_raw.unwrap_or(0).min(self.limit) as usize;
        let mut payload =
            Vec::with_capacity(CHECKSUM_LEN + prefix.len() + header_bytes + reserve);
        payload.extend_from_slice(&[0; CHECKSUM_LEN]);
        payload.extend_from_slice(prefix);
        if let Some(ref l) = layout {
            let hdr_start = payload.len();
            l.encode_header(&mut payload);
            hash.update(&payload[hdr_start..]);
        }
        let mut bytes = payload.len() as u64;
        let mut raw_bytes = 0u64;
        while let Some(chunk) = next_frame(socket, buffer).await? {
            socket.read_exact(chunk).await?;
            bytes += chunk.len() as u64;
            raw_bytes += chunk.len() as u64;
            if bytes <= self.limit {
                hash.update(chunk);
                payload.extend_from_slice(chunk);
            } else if !payload.is_empty() {
                payload.clear();
                payload.shrink_to_fit();
            }
        }
        if bytes > self.limit {
            eprintln!("prefix_disk skipped oversized checkpoint bytes={bytes}");
            return Ok(CaptureOutcome::SkippedOversized { bytes });
        }
        if let Some(expected) = expected_raw
            && raw_bytes != expected
        {
            return Err(io::Error::other(format!(
                "delta snapshot stream length mismatch: got {raw_bytes}, expected {expected}"
            )));
        }
        payload[..CHECKSUM_LEN].copy_from_slice(hash.finalize().as_bytes());

        if !self.policy.deferred_enabled() {
            self.persist_payload(path, &payload)?;
            self.ram
                .remember(path.to_path_buf(), prefix.to_vec(), payload);
            eprintln!("prefix_disk captured={depth} base={base_depth} bytes={bytes} tier=disk");
            return Ok(CaptureOutcome::Captured { bytes });
        }

        let twin = twin_path(path);
        match self
            .ram
            .remember_dirty(path.to_path_buf(), Some(&twin), prefix.to_vec(), payload)
        {
            Ok(evicted) => {
                for pending in evicted {
                    self.persist_payload(&pending.path, &pending.payload)?;
                }
                eprintln!("prefix_disk captured={depth} base={base_depth} bytes={bytes} tier=ram");
            }
            Err(oversized_for_ram) => {
                self.persist_payload(path, &oversized_for_ram)?;
                eprintln!("prefix_disk captured={depth} base={base_depth} bytes={bytes} tier=disk");
            }
        }
        Ok(CaptureOutcome::Captured { bytes })
    }

    fn lock_disk(&self) -> io::Result<std::sync::MutexGuard<'_, ()>> {
        self.flush_lock
            .lock()
            .map_err(|_| io::Error::other("checkpoint flush lock poisoned"))
    }

    fn persist_payload(&self, path: &Path, payload: &[u8]) -> io::Result<()> {
        let _guard = self.lock_disk()?;
        self.persist_locked(path, payload)
    }

    fn persist_locked(&self, path: &Path, payload: &[u8]) -> io::Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(&self.dir)?;
        tmp.write_all(payload)?;
        self.prune(payload.len() as u64)?;
        tmp.persist(path).map_err(|err| err.error)?;
        if path.extension().and_then(|e| e.to_str()) == Some(ANCHOR) {
            let stale_terminal = path.with_extension(TERMINAL);
            if stale_terminal.try_exists()? {
                let _ = fs::remove_file(stale_terminal);
            }
        }
        Ok(())
    }

    fn remember_file(&self, path: &Path, prefix: &[u8]) -> io::Result<()> {
        if let Some(payload) =
            crate::prefix_ram::load_payload(path, crate::prefix_ram::DEFAULT_RAM_LIMIT)?
        {
            self.ram
                .remember(path.to_path_buf(), prefix.to_vec(), payload);
        }
        Ok(())
    }

    fn checkpoint_path(&self, tokens: &[u8], depth: usize) -> Option<PathBuf> {
        self.index(tokens, self.scope)
            .into_iter()
            .find(|(d, _)| *d == depth)
            .map(|(_, path)| path)
    }

    fn index(&self, tokens: &[u8], scope: blake3::Hash) -> Vec<(usize, PathBuf)> {
        let mut hash = blake3::Hasher::new();
        hash.update(scope.as_bytes());
        tokens[..tokens.len().saturating_sub(MIN_TAIL_BYTES)]
            .as_chunks::<BLOCK_BYTES>()
            .0
            .iter()
            .enumerate()
            .map(|(i, block)| {
                hash.update(block);
                (
                    (i + 1) * TOKENS_PER_BLOCK,
                    self.dir.join(format!("{}.{TERMINAL}", hash.finalize())),
                )
            })
            .collect()
    }

    fn is_fresh(&self, meta: &fs::Metadata) -> io::Result<bool> {
        Ok(meta.modified()?.elapsed().is_ok_and(|age| age < self.ttl))
    }

    fn fresh_entries(&self) -> io::Result<Vec<StoredPrefix>> {
        let mut entries = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            let anchor = match path.extension().and_then(|ext| ext.to_str()) {
                Some(ANCHOR) => true,
                Some(TERMINAL) => false,
                _ => continue,
            };
            if !entry.file_type()?.is_file() {
                continue;
            }
            let meta = entry.metadata()?;
            if !self.is_fresh(&meta)? {
                fs::remove_file(path)?;
            } else {
                entries.push(StoredPrefix {
                    modified: meta.modified()?,
                    path,
                    bytes: meta.len(),
                    protected: anchor,
                });
            }
        }
        Ok(entries)
    }

    fn prune(&self, incoming: u64) -> io::Result<()> {
        let mut entries = self.fresh_entries()?;
        let mut bytes = entries
            .iter()
            .fold(incoming, |sum, entry| sum.saturating_add(entry.bytes));
        if bytes <= self.limit {
            return Ok(());
        }
        // Protect the newest anchors up to half the budget. Unused space
        // remains available to terminals; even protected files can be evicted.
        entries.sort_by_key(|entry| entry.modified);
        let mut reserve = self.limit / 2;
        for entry in entries.iter_mut().rev() {
            entry.protected &= entry.bytes <= reserve;
            if entry.protected {
                reserve -= entry.bytes;
            }
        }
        entries.sort_by_key(|entry| entry.protected);
        for entry in entries {
            if bytes <= self.limit {
                break;
            }
            self.ram.forget(&entry.path);
            fs::remove_file(entry.path)?;
            bytes -= entry.bytes;
        }
        Ok(())
    }
}

/// Where a new delta attaches and which checkpoints that decision affects.
#[derive(Default)]
struct DeltaPlan {
    base_depth: u32,
    /// Dependent-to-root order.
    ancestors: Vec<PathBuf>,
    replaces: Option<PathBuf>,
}

fn is_anchor(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some(ANCHOR)
}

struct StoredPrefix {
    modified: SystemTime,
    path: PathBuf,
    bytes: u64,
    protected: bool,
}

/// Bind checkpoints to weights, PLE, and quantization without reading tens of
/// gigabytes on every API start. Path, size, and mtime change when a weight
/// file is replaced. The worker binary is omitted so a same-model rebuild can
/// reuse KV.
fn identity(command: &[OsString], profile: crate::qwen::Profile) -> io::Result<blake3::Hash> {
    identity_from_files(model_files(command), profile)
}

/// Keep self-describing checkpoints out of the raw namespace, so an API
/// rollback misses them instead of loading their header as model state.
fn delta_identity(raw: blake3::Hash) -> blake3::Hash {
    let mut hash = blake3::Hasher::new();
    hash.update(crate::prefix_delta::MAGIC).update(raw.as_bytes());
    hash.finalize()
}

/// Previous namespace that also hashed the worker binary. Restore still accepts
/// those files so an API upgrade can reuse checkpoints already on disk.
fn legacy_worker_identity(
    command: &[OsString],
    profile: crate::qwen::Profile,
) -> io::Result<blake3::Hash> {
    identity_from_files(command, profile)
}

fn model_files(command: &[OsString]) -> &[OsString] {
    command.get(1..).unwrap_or(&[])
}

fn identity_from_files(
    files: &[OsString],
    profile: crate::qwen::Profile,
) -> io::Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    hash.update(PROTOCOL_MODE.as_bytes());
    if let Some(flag) = profile.expert_flag() {
        // The same GGUF with different rotary frequencies cannot reuse KV.
        hash.update(flag.as_bytes());
    }
    for arg in files {
        hash_launch_file(&mut hash, arg)?;
    }
    Ok(hash.finalize())
}

fn hash_launch_file(hash: &mut blake3::Hasher, arg: &OsString) -> io::Result<()> {
    let path = fs::canonicalize(arg)?;
    let meta = path.metadata()?;
    hash.update(path.as_os_str().as_encoded_bytes());
    hash.update(&meta.len().to_le_bytes());
    hash.update(
        &meta
            .modified()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_nanos()
            .to_le_bytes(),
    );
    Ok(())
}

fn open_if_exists(path: &Path) -> io::Result<Option<File>> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

fn terminal_depth(tokens: &[u8]) -> usize {
    tokens.len().saturating_sub(MIN_TAIL_BYTES) / BLOCK_BYTES * TOKENS_PER_BLOCK
}

fn twin_path(path: &Path) -> PathBuf {
    if path.extension().and_then(|e| e.to_str()) == Some(ANCHOR) {
        path.with_extension(TERMINAL)
    } else {
        path.with_extension(ANCHOR)
    }
}

#[cfg(test)]
fn existing_path(terminal: PathBuf) -> io::Result<PathBuf> {
    let anchor = terminal.with_extension(ANCHOR);
    Ok(if anchor.try_exists()? {
        anchor
    } else {
        terminal
    })
}

fn touch_checkpoint(path: &Path) -> io::Result<()> {
    File::options()
        .write(true)
        .open(path)?
        .set_modified(SystemTime::now())
}

fn read_header(
    file: &mut File,
    prefix_len: usize,
) -> io::Result<Option<([u8; CHECKSUM_LEN], Vec<u8>)>> {
    let mut checksum = [0; CHECKSUM_LEN];
    let mut prefix = vec![0; prefix_len];
    if file.read_exact(&mut checksum).is_err() || file.read_exact(&mut prefix).is_err() {
        return Ok(None);
    }
    Ok(Some((checksum, prefix)))
}

async fn next_frame<'a>(
    socket: &mut UnixStream,
    buffer: &'a mut [u8],
) -> io::Result<Option<&'a mut [u8]>> {
    match socket.read_u32_le().await? as usize {
        0 => Ok(None),
        n if n <= CHUNK && n <= buffer.len() => Ok(Some(&mut buffer[..n])),
        _ => Err(io::Error::other("invalid snapshot frame")),
    }
}

async fn drain_stream(socket: &mut UnixStream, buffer: &mut [u8]) -> io::Result<()> {
    while let Some(chunk) = next_frame(socket, buffer).await? {
        socket.read_exact(chunk).await?;
    }
    Ok(())
}

/// Stream a verified checkpoint file back to the worker using its requested frame sizes.
pub async fn restore_stream(socket: &mut UnixStream, mut file: File) -> io::Result<()> {
    let mut buffer = vec![0; CHUNK];
    while let Some(chunk) = next_frame(socket, &mut buffer).await? {
        file.read_exact(chunk)?;
        socket.write_all(chunk).await?;
    }
    if file.stream_position()? != file.metadata()?.len() {
        return Err(io::Error::other("snapshot layout mismatch"));
    }
    Ok(())
}

fn source_into_restored(source: CheckpointSource) -> RestoredCheckpoint {
    match source {
        CheckpointSource::Disk(file) => RestoredCheckpoint::Disk(file),
        CheckpointSource::Ram(payload) => RestoredCheckpoint::Ram(payload),
    }
}

async fn restore_checkpoint(
    socket: &mut UnixStream,
    source: RestoredCheckpoint,
) -> io::Result<()> {
    match source {
        RestoredCheckpoint::Disk(file) => restore_stream(socket, file).await,
        RestoredCheckpoint::Ram(payload) => {
            let expected = payload.get_ref().len() as u64 - payload.position();
            restore_reader(socket, payload, Some(expected)).await
        }
        RestoredCheckpoint::Delta {
            reader,
            expected_len,
        } => restore_reader(socket, reader, Some(expected_len)).await,
    }
}

async fn restore_reader<R: Read>(
    socket: &mut UnixStream,
    mut reader: R,
    expected_len: Option<u64>,
) -> io::Result<()> {
    let mut buffer = vec![0; CHUNK];
    let mut transferred = 0_u64;
    while let Some(chunk) = next_frame(socket, &mut buffer).await? {
        reader.read_exact(chunk)?;
        transferred += chunk.len() as u64;
        socket.write_all(chunk).await?;
    }
    if let Some(expected) = expected_len {
        if transferred != expected {
            return Err(io::Error::other("snapshot layout mismatch"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_retention::DEFAULT_TTL as TTL;

    fn test_store(dir: &Path, limit: u64) -> PrefixCheckpoints {
        test_store_with_policy(dir, limit, FlushPolicy::default())
    }

    fn test_store_with_policy(
        dir: &Path,
        limit: u64,
        policy: FlushPolicy,
    ) -> PrefixCheckpoints {
        PrefixCheckpoints {
            dir: dir.into(),
            scope: blake3::hash(b"model"),
            legacy_scope: None,
            raw_scope: None,
            limit,
            ttl: TTL,
            ram: crate::prefix_ram::PrefixRam::new(crate::prefix_ram::DEFAULT_RAM_LIMIT),
            policy,
            flush_lock: Mutex::new(()),
            in_flight: AtomicUsize::new(0),
            last_idle: Mutex::new(Instant::now()),
        }
    }

    async fn send_snapshot(worker: &mut UnixStream, payload: &[u8]) {
        worker.write_u32_le(payload.len() as u32).await.unwrap();
        worker.write_all(payload).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
    }

    fn private_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    fn write_model_files(dir: &tempfile::TempDir) -> [OsString; 3] {
        let worker = dir.path().join("worker");
        let model = dir.path().join("model");
        let ple = dir.path().join("ple");
        fs::write(&worker, b"worker-bytes").unwrap();
        fs::write(&model, b"model-bytes").unwrap();
        fs::write(&ple, b"ple-bytes").unwrap();
        [worker.into(), model.into(), ple.into()]
    }

    #[tokio::test]
    async fn cold_long_prompt_can_resume_after_overnight_restart_and_suffix_rewrite() {
        let dir = private_dir();
        let mut store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let mut tokens = vec![0; 52_723 * BYTES_PER_TOKEN];
        assert_eq!(
            store.negotiate(&mut api, &tokens, 0, true).await.unwrap(),
            None
        );
        assert_eq!(worker.read_u32_le().await.unwrap(), 32_768);
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        for depth in [32_768, 52_480] {
            send_snapshot(&mut worker, b"state").await;
            store.capture(&mut api, &tokens, depth).await.unwrap();
        }
        store.flush_all().unwrap();
        let saved_at = SystemTime::now() - Duration::from_secs(8 * 3600);
        for entry in fs::read_dir(dir.path()).unwrap() {
            File::open(entry.unwrap().path())
                .unwrap()
                .set_modified(saved_at)
                .unwrap();
        }
        store = test_store(dir.path(), LIMIT);
        store.ttl = Duration::from_secs(24 * 3600);
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 52_480);
        tokens[43_985 * BYTES_PER_TOKEN] = 1;
        worker.write_u32_le(5).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
        let restored = store.negotiate(&mut api, &tokens, 0, true).await.unwrap();
        assert_eq!(restored, Some(32_768));
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        assert_eq!(worker.read_u32_le().await.unwrap(), 32_768);
        let mut payload = [0; 5];
        worker.read_exact(&mut payload).await.unwrap();
        assert_eq!(&payload, b"state");
        tokens[(32_768 - 1) * BYTES_PER_TOKEN] = 1;
        assert!(store.find(&tokens).unwrap().is_none());
    }

    #[tokio::test]
    async fn fallback_does_not_override_a_learned_fork_or_split_a_warm_or_short_prompt() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        for (length, cold, fork, expected) in [
            (52_723, true, 43_776, 43_776),
            (52_723, false, 0, 0),
            (32_768 + 263, true, 0, 0),
            (32_768 + 264, true, 0, 32_768),
        ] {
            let tokens = vec![0; length * BYTES_PER_TOKEN];
            store
                .negotiate(&mut api, &tokens, fork, cold)
                .await
                .unwrap();
            assert_eq!(worker.read_u32_le().await.unwrap(), expected);
            assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        }
    }

    #[tokio::test]
    async fn terminal_churn_preserves_the_shared_anchor_within_the_byte_limit() {
        let dir = private_dir();
        let limit = 3500;
        let store = test_store(dir.path(), limit);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let mut tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"fork").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        store.flush_all().unwrap();
        let anchor = fs::read_dir(dir.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        File::open(anchor)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        for suffix in 1..=50 {
            tokens[BLOCK_BYTES] = suffix;
            send_snapshot(&mut worker, b"terminal").await;
            store.capture(&mut api, &tokens, 512).await.unwrap();
            store.flush_all().unwrap();
        }
        let total: u64 = fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().metadata().unwrap().len())
            .sum();
        assert!(total <= limit);
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 512);
        tokens[BLOCK_BYTES] = 0;
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 256);
    }

    #[tokio::test]
    async fn test_it_restores_longest_valid_prefix_and_expires_it() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let mut tokens = vec![0; 520 * BYTES_PER_TOKEN];
        for depth in [256, 512] {
            send_snapshot(&mut worker, b"state").await;
            let outcome = store.capture(&mut api, &tokens, depth).await.unwrap();
            assert!(matches!(outcome, CaptureOutcome::Captured { .. }));
        }
        drop(store);
        let store = test_store(dir.path(), LIMIT);
        let (depth, source) = store.find(&tokens).unwrap().unwrap();
        assert_eq!(depth, 512);
        worker.write_u32_le(2).await.unwrap();
        worker.write_u32_le(3).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
        restore_checkpoint(&mut api, source).await.unwrap();
        let mut restored = [0; 5];
        worker.read_exact(&mut restored).await.unwrap();
        assert_eq!(&restored, b"state");
        // Disk identity ignores the last eight tokens, so a 519-token prompt
        // cannot restore the 512-token snapshot even when RAM still holds it.
        assert_eq!(
            store
                .find(&tokens[..519 * BYTES_PER_TOKEN])
                .unwrap()
                .unwrap()
                .0,
            256
        );
        tokens[0] = 1;
        assert!(store.find(&tokens).unwrap().is_none());
        tokens[0] = 0;
        let index = store.index(&tokens, store.scope);
        let mut corrupt = File::options().write(true).open(&index[1].1).unwrap();
        corrupt.seek(SeekFrom::End(-1)).unwrap();
        corrupt.write_all(b"!").unwrap();
        // The live process still has the verified snapshot in RAM.
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 512);
        drop(store);
        let store = test_store(dir.path(), LIMIT);
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 256);
        File::open(existing_path(index[0].1.clone()).unwrap())
            .unwrap()
            .set_modified(SystemTime::now() - TTL)
            .unwrap();
        assert!(store.find(&tokens).unwrap().is_none());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn ram_restore_survives_a_worker_restart_without_rereading_disk() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"state").await;
        store.capture(&mut api, &tokens, 512).await.unwrap();
        worker.write_u32_le(5).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
        let restored = store.negotiate(&mut api, &tokens, 0, true).await.unwrap();
        assert_eq!(restored, Some(512));
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        assert_eq!(worker.read_u32_le().await.unwrap(), 512);
        let mut payload = [0; 5];
        worker.read_exact(&mut payload).await.unwrap();
        assert_eq!(&payload, b"state");
        drop(store);
        let store = test_store(dir.path(), LIMIT);
        worker.write_u32_le(5).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
        let restored = store.negotiate(&mut api, &tokens, 0, true).await.unwrap();
        assert_eq!(restored, Some(512));
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        assert_eq!(worker.read_u32_le().await.unwrap(), 512);
        worker.read_exact(&mut payload).await.unwrap();
        assert_eq!(&payload, b"state");
    }

    #[tokio::test]
    async fn test_it_skips_rewriting_an_existing_fresh_checkpoint_and_drains_stream() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"first").await;
        assert!(matches!(
            store.capture(&mut api, &tokens, 256).await.unwrap(),
            CaptureOutcome::Captured { .. }
        ));
        store.flush_all().unwrap();
        let path = existing_path(store.checkpoint_path(&tokens, 256).unwrap()).unwrap();
        let original_bytes = fs::read(&path).unwrap();
        let aged = SystemTime::now() - Duration::from_secs(3600);
        File::open(&path).unwrap().set_modified(aged).unwrap();

        send_snapshot(&mut worker, b"second-should-skip").await;
        worker.write_u32_le(0x1234).await.unwrap();
        let outcome = store.capture(&mut api, &tokens, 256).await.unwrap();
        assert_eq!(outcome, CaptureOutcome::SkippedExisting);
        assert_eq!(api.read_u32_le().await.unwrap(), 0x1234);
        assert_eq!(fs::read(&path).unwrap(), original_bytes);
        assert!(fs::metadata(&path).unwrap().modified().unwrap() > aged);
    }

    #[tokio::test]
    async fn test_it_rewrites_a_checkpoint_whose_payload_checksum_fails() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"old").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        store.flush_all().unwrap();
        let path = existing_path(store.checkpoint_path(&tokens, 256).unwrap()).unwrap();
        let mut file = File::options().write(true).open(&path).unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        file.write_all(b"!").unwrap();

        send_snapshot(&mut worker, b"repaired").await;
        assert!(matches!(
            store.capture(&mut api, &tokens, 256).await.unwrap(),
            CaptureOutcome::Captured { .. }
        ));
        let (_, mut restored) = store.find(&tokens).unwrap().unwrap();
        let mut payload = Vec::new();
        restored.read_to_end(&mut payload).unwrap();
        assert_eq!(&payload, b"repaired");
    }

    #[tokio::test]
    async fn test_it_rewrites_an_expired_checkpoint_at_the_same_depth() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"old").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        store.flush_all().unwrap();
        let path = existing_path(store.checkpoint_path(&tokens, 256).unwrap()).unwrap();
        File::open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - TTL)
            .unwrap();

        send_snapshot(&mut worker, b"new").await;
        assert!(matches!(
            store.capture(&mut api, &tokens, 256).await.unwrap(),
            CaptureOutcome::Captured { .. }
        ));
        let (_, mut file) = store.find(&tokens).unwrap().unwrap();
        let mut payload = Vec::new();
        file.read_to_end(&mut payload).unwrap();
        assert_eq!(&payload, b"new");
    }

    #[tokio::test]
    async fn test_it_rewrites_a_checkpoint_whose_prefix_bytes_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"old").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        store.flush_all().unwrap();
        let path = existing_path(store.checkpoint_path(&tokens, 256).unwrap()).unwrap();
        let mut file = File::options().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(CHECKSUM_LEN as u64)).unwrap();
        file.write_all(&[9]).unwrap();

        send_snapshot(&mut worker, b"repaired").await;
        assert!(matches!(
            store.capture(&mut api, &tokens, 256).await.unwrap(),
            CaptureOutcome::Captured { .. }
        ));
        let (_, mut restored) = store.find(&tokens).unwrap().unwrap();
        let mut payload = Vec::new();
        restored.read_to_end(&mut payload).unwrap();
        assert_eq!(&payload, b"repaired");
    }

    #[tokio::test]
    async fn test_it_suppresses_armed_anchor_when_checkpoint_already_exists() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];

        assert_eq!(
            store
                .negotiate(&mut api, &tokens, 256, false)
                .await
                .unwrap(),
            None
        );
        assert_eq!(worker.read_u32_le().await.unwrap(), 256);
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);

        send_snapshot(&mut worker, b"anchor").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();

        assert_eq!(
            store
                .negotiate(&mut api, &tokens, 256, false)
                .await
                .unwrap(),
            None
        );
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_it_suppresses_armed_anchor_covered_by_restored_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"state").await;
        store.capture(&mut api, &tokens, 512).await.unwrap();

        worker.write_u32_le(5).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
        let restored = store.negotiate(&mut api, &tokens, 256, true).await.unwrap();
        assert_eq!(restored, Some(512));
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        assert_eq!(worker.read_u32_le().await.unwrap(), 512);
        let mut payload = [0; 5];
        worker.read_exact(&mut payload).await.unwrap();
        assert_eq!(&payload, b"state");
    }

    #[tokio::test]
    async fn test_it_handles_oversized_checkpoint_without_writing_or_stalling_socket() {
        let dir = tempfile::tempdir().unwrap();
        let store = test_store(dir.path(), CHECKSUM_LEN as u64 + 10);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"oversized").await;
        worker.write_u32_le(0x9999).await.unwrap();
        let outcome = store.capture(&mut api, &tokens, 256).await.unwrap();
        assert!(matches!(outcome, CaptureOutcome::SkippedOversized { .. }));
        assert_eq!(api.read_u32_le().await.unwrap(), 0x9999);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn test_it_opens_without_reading_weight_file_contents() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        PrefixCheckpoints::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNextQ4,
        )
        .unwrap();
    }

    #[test]
    fn test_it_keeps_the_same_namespace_when_files_are_unchanged() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let first = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        let second = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        assert_eq!(first, second);
    }

    #[test]
    fn test_it_changes_namespace_when_a_weight_file_is_replaced() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let before = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        fs::write(&files[1], b"model-bytes-replaced").unwrap();
        let after = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        assert_ne!(before, after);
    }

    #[test]
    fn test_it_keeps_the_same_namespace_when_the_worker_file_is_replaced() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let before = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        fs::write(&files[0], b"worker-bytes-replaced").unwrap();
        let after = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        assert_eq!(before, after);
        assert_ne!(
            legacy_worker_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap(),
            before
        );
    }

    #[test]
    fn test_it_changes_namespace_when_quantization_changes() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let q4 = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        let q2 = identity(&files, crate::qwen::Profile::FlashNext512K).unwrap();
        assert_ne!(q4, q2);
    }

    #[tokio::test]
    async fn test_it_restores_after_the_worker_file_is_replaced() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        let store = PrefixCheckpoints::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNextQ4,
        )
        .unwrap();
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        send_snapshot(&mut worker, b"state").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        drop(store);

        fs::write(&files[0], b"worker-bytes-replaced").unwrap();
        let store = PrefixCheckpoints::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNextQ4,
        )
        .unwrap();
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 256);
    }

    #[tokio::test]
    async fn test_it_restores_a_checkpoint_from_the_legacy_worker_namespace() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        let mut store = PrefixCheckpoints::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNextQ4,
        )
        .unwrap();
        store.scope = legacy_worker_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        store.legacy_scope = None;
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        send_snapshot(&mut worker, b"legacy").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        drop(store);

        let store = PrefixCheckpoints::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNextQ4,
        )
        .unwrap();
        let (depth, mut file) = store.find(&tokens).unwrap().unwrap();
        assert_eq!(depth, 256);
        let mut payload = Vec::new();
        file.read_to_end(&mut payload).unwrap();
        assert_eq!(&payload, b"legacy");
    }

    #[test]
    fn test_it_rejects_a_world_readable_checkpoint_directory() {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
        let files = write_model_files(&dir);
        let error = match PrefixCheckpoints::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNextQ4,
        ) {
            Ok(_) => panic!("world-readable checkpoint directory was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("0700"));
    }

    #[test]
    fn test_it_rejects_env_config_without_anchors() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let result = PrefixCheckpoints::from_config(
            Some(dir.path().as_os_str().to_owned()),
            false,
            &files,
            crate::qwen::Profile::FlashNextQ4,
        );
        let error = match result {
            Ok(_) => panic!("PREFIX_KV_DIR was accepted without anchors"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("PREFIX_ANCHORS=1"));
    }

    #[tokio::test]
    async fn test_it_holds_captures_in_ram_and_restores_before_disk_flush() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];

        send_snapshot(&mut worker, b"in-memory-state").await;
        let outcome = store.capture(&mut api, &tokens, 512).await.unwrap();
        assert!(matches!(outcome, CaptureOutcome::Captured { .. }));
        // Nothing written to SSD yet!
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        assert!(store.ram.has_dirty());

        // Restore still serves the dirty in-RAM snapshot with exact byte parity.
        let (depth, mut source) = store.find(&tokens).unwrap().unwrap();
        assert_eq!(depth, 512);
        let mut restored = Vec::new();
        source.read_to_end(&mut restored).unwrap();
        assert_eq!(&restored, b"in-memory-state");
    }

    #[tokio::test]
    async fn test_it_flushes_dirty_checkpoints_when_idle_and_skips_while_busy() {
        let dir = private_dir();
        let policy = FlushPolicy {
            periodic: Duration::from_secs(3600),
            idle: Duration::from_millis(20),
        };
        let store = test_store_with_policy(dir.path(), LIMIT, policy);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];

        let active = store.begin_request();
        send_snapshot(&mut worker, b"idle-test").await;
        store.capture(&mut api, &tokens, 512).await.unwrap();
        std::thread::sleep(Duration::from_millis(30));
        // Still busy: idle flush must not fire.
        assert_eq!(store.flush_due().unwrap(), 0);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        drop(active);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(store.flush_due().unwrap(), 1);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert!(!store.ram.has_dirty());
    }

    #[tokio::test]
    async fn test_it_flushes_dirty_checkpoints_periodically_even_while_busy() {
        let dir = private_dir();
        let policy = FlushPolicy {
            periodic: Duration::from_millis(20),
            idle: Duration::from_secs(3600),
        };
        let store = test_store_with_policy(dir.path(), LIMIT, policy);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];

        let _active = store.begin_request();
        send_snapshot(&mut worker, b"periodic-test").await;
        store.capture(&mut api, &tokens, 512).await.unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(store.flush_due().unwrap(), 1);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert!(!store.ram.has_dirty());
    }

    #[tokio::test]
    async fn test_it_promotes_ram_only_terminal_to_anchor_and_flushes_with_anchor_extension() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let short_tokens = vec![0; 264 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"promoted").await;
        store.capture(&mut api, &short_tokens, 256).await.unwrap();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);

        // A longer prompt turns depth 256 into an anchor while still only in RAM.
        let long_tokens = vec![0; 520 * BYTES_PER_TOKEN];
        assert_eq!(
            store
                .negotiate(&mut api, &long_tokens, 256, false)
                .await
                .unwrap(),
            None
        );
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);
        assert_eq!(worker.read_u32_le().await.unwrap(), 0);

        assert_eq!(store.flush_all().unwrap(), 1);
        let files: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1);
        assert_eq!(
            files[0].extension().and_then(|e| e.to_str()),
            Some(ANCHOR)
        );
    }

    #[test]
    fn test_it_rejects_invalid_flush_policy_values() {
        for bad in ["", "-1", "86401", "never"] {
            let err = parse_flush_secs(
                "PREFIX_KV_IDLE_FLUSH_SECS",
                Some(OsStr::new(bad)),
                DEFAULT_IDLE_FLUSH,
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
        assert_eq!(
            parse_flush_secs("PREFIX_KV_IDLE_FLUSH_SECS", Some(OsStr::new("0")), DEFAULT_IDLE_FLUSH)
                .unwrap(),
            Duration::ZERO
        );
    }

    async fn emit_delta_snapshot(
        worker: &mut UnixStream,
        depth: u32,
        recurrent: &[u8],
        slices_by_block: &[&[u8]],
        tail: &[u8],
    ) -> u32 {
        worker.write_u32_le(depth).await.unwrap();
        let base_depth = worker.read_u32_le().await.unwrap();
        let start_blk = (base_depth as usize) / TOKENS_PER_BLOCK;
        let end_blk = (depth as usize) / TOKENS_PER_BLOCK;
        // Two KV slices (e.g. K and V), each 4 bytes per 256-token block.
        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        for blk in &slices_by_block[start_blk..end_blk] {
            s0.extend_from_slice(&blk[..2]);
            s1.extend_from_slice(&blk[2..4]);
        }
        worker
            .write_u64_le(recurrent.len() as u64)
            .await
            .unwrap();
        worker.write_u32_le(2).await.unwrap();
        worker.write_u64_le(s0.len() as u64).await.unwrap();
        worker.write_u64_le(s1.len() as u64).await.unwrap();
        worker.write_u64_le(tail.len() as u64).await.unwrap();
        let mut body = Vec::new();
        body.extend_from_slice(recurrent);
        body.extend_from_slice(&s0);
        body.extend_from_slice(&s1);
        body.extend_from_slice(tail);
        send_snapshot(worker, &body).await;
        base_depth
    }

    #[tokio::test]
    async fn test_it_captures_and_restores_incremental_delta_checkpoints_from_ram_and_disk() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 776 * BYTES_PER_TOKEN];
        let blocks: [&[u8]; 3] = [b"A0a0", b"B1b1", b"C2c2"];

        // Depth 256 -> full base (base_depth = 0).
        let (base1, outcome1) = tokio::join!(
            emit_delta_snapshot(&mut worker, 256, b"REC1", &blocks, b"TAIL1___________"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert_eq!(base1, 0);
        assert!(matches!(outcome1.unwrap(), CaptureOutcome::Captured { .. }));

        // Flush the base to disk.
        store.flush_all().unwrap();

        // Depth 512 -> delta from 256.
        let (base2, outcome2) = tokio::join!(
            emit_delta_snapshot(&mut worker, 512, b"REC2", &blocks, b"TAIL2___________"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert_eq!(base2, 256);
        assert!(matches!(outcome2.unwrap(), CaptureOutcome::Captured { .. }));

        // Depth 768 -> delta from 512 once 512 is durable.
        store.flush_all().unwrap();
        let (base3, outcome3) = tokio::join!(
            emit_delta_snapshot(&mut worker, 768, b"REC3", &blocks, b"TAIL3___________"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert_eq!(base3, 512);
        assert!(matches!(outcome3.unwrap(), CaptureOutcome::Captured { .. }));

        // Reconstruct full depth-768 snapshot: latest recurrent + full K slices + full V slices + latest tail.
        let expected = b"REC3A0B1C2a0b1c2TAIL3___________";
        let (depth, mut restored) = store.find(&tokens).unwrap().unwrap();
        assert_eq!(depth, 768);
        let mut bytes = Vec::new();
        restored.read_to_end(&mut bytes).unwrap();
        assert_eq!(&bytes, expected);

        // Flush all and verify reload from a brand-new store (pure disk delta chain).
        store.flush_all().unwrap();
        drop(store);
        let reloaded = test_store(dir.path(), LIMIT);
        let (depth, mut restored) = reloaded.find(&tokens).unwrap().unwrap();
        assert_eq!(depth, 768);
        let mut disk_bytes = Vec::new();
        restored.read_to_end(&mut disk_bytes).unwrap();
        assert_eq!(&disk_bytes, expected);
    }

    #[tokio::test]
    async fn test_it_discards_broken_delta_when_base_is_missing_and_falls_back() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        let blocks: [&[u8]; 2] = [b"A0a0", b"B1b1"];

        let (b1, _) = tokio::join!(
            emit_delta_snapshot(&mut worker, 256, b"REC1", &blocks, b"TAIL1___________"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert_eq!(b1, 0);
        let (b2, _) = tokio::join!(
            emit_delta_snapshot(&mut worker, 512, b"REC2", &blocks, b"TAIL2___________"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert_eq!(b2, 256);
        store.flush_all().unwrap();

        // Delete the depth-256 base from disk + forget from RAM.
        let base_path = existing_path(store.checkpoint_path(&tokens, 256).unwrap()).unwrap();
        store.ram.forget(&base_path);
        fs::remove_file(&base_path).unwrap();

        // find() must reject and discard the orphaned depth-512 delta cleanly instead of erroring.
        assert!(store.find(&tokens).unwrap().is_none());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[tokio::test]
    async fn test_it_starts_a_new_full_checkpoint_when_delta_chain_reaches_max_depth() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let steps = crate::prefix_delta::MAX_CHAIN + 1;
        let all = vec![0; (steps * TOKENS_PER_BLOCK + 8) * BYTES_PER_TOKEN];
        let blocks: Vec<&[u8]> = vec![b"K0v0"; steps];

        for step in 1..=steps {
            let depth = (step * TOKENS_PER_BLOCK) as u32;
            let tokens = &all[..(depth as usize + 8) * BYTES_PER_TOKEN];
            store.flush_all().unwrap();
            let (base, outcome) = tokio::join!(
                emit_delta_snapshot(&mut worker, depth, b"RECR", &blocks, b"TAIL____________"),
                store.handle_snapshot_delta(&mut api, &tokens, true)
            );
            assert!(matches!(outcome.unwrap(), CaptureOutcome::Captured { .. }));
            if step == 1 || step == crate::prefix_delta::MAX_CHAIN + 1 {
                assert_eq!(base, 0, "step {step} should emit a fresh full checkpoint");
            } else {
                assert_eq!(base, ((step - 1) * TOKENS_PER_BLOCK) as u32);
            }
        }
    }

    const BLOCKS: [&[u8]; 4] = [b"A0a0", b"B1b1", b"C2c2", b"D3d3"];

    /// Capture `depth` as a terminal, or as an anchor when `anchor` is set.
    async fn capture_step(store: &PrefixCheckpoints, depth: usize, anchor: bool) -> u32 {
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let extra = if anchor { TOKENS_PER_BLOCK } else { 0 };
        let tokens = vec![0; (depth + extra + 8) * BYTES_PER_TOKEN];
        let (base, outcome) = tokio::join!(
            emit_delta_snapshot(&mut worker, depth as u32, b"RECR", &BLOCKS, b"TAIL"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert!(matches!(outcome.unwrap(), CaptureOutcome::Captured { .. }));
        base
    }

    fn restored_bytes(store: &PrefixCheckpoints, depth: usize) -> Vec<u8> {
        let tokens = vec![0; (depth + 8) * BYTES_PER_TOKEN];
        let (found, mut source) = store.find(&tokens).unwrap().unwrap();
        assert_eq!(found, depth);
        let mut bytes = Vec::new();
        source.read_to_end(&mut bytes).unwrap();
        bytes
    }

    #[tokio::test]
    async fn test_it_replaces_an_unflushed_terminal_delta() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        assert_eq!(capture_step(&store, 256, false).await, 0);
        assert_eq!(capture_step(&store, 512, false).await, 256);
        assert_eq!(capture_step(&store, 768, false).await, 256);
        assert_eq!(restored_bytes(&store, 768), b"RECRA0B1C2a0b1c2TAIL");
        assert_eq!(store.flush_all().unwrap(), 2);
    }

    #[tokio::test]
    async fn test_it_bases_anchors_only_on_anchors() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        assert_eq!(capture_step(&store, 256, true).await, 0);
        assert_eq!(capture_step(&store, 512, false).await, 256);
        assert_eq!(capture_step(&store, 768, true).await, 256);
    }

    #[tokio::test]
    async fn test_it_refreshes_ancestors_when_a_delta_is_captured() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        capture_step(&store, 256, false).await;
        store.flush_all().unwrap();
        let tokens = vec![0; 264 * BYTES_PER_TOKEN];
        let base = store.checkpoint_path(&tokens, 256).unwrap();
        let aged = SystemTime::now() - Duration::from_secs(3600);
        File::open(&base).unwrap().set_modified(aged).unwrap();
        assert_eq!(capture_step(&store, 512, false).await, 256);
        assert!(fs::metadata(&base).unwrap().modified().unwrap() > aged);
    }

    #[tokio::test]
    async fn test_it_starts_a_full_checkpoint_after_a_raw_ancestor() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 264 * BYTES_PER_TOKEN];
        send_snapshot(&mut worker, b"raw-state").await;
        store.capture(&mut api, &tokens, 256).await.unwrap();
        assert_eq!(capture_step(&store, 512, false).await, 0);
    }

    #[tokio::test]
    async fn test_it_discards_a_repeat_delta_capture() {
        let dir = private_dir();
        let store = test_store(dir.path(), LIMIT);
        capture_step(&store, 512, false).await;
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let tokens = vec![0; 520 * BYTES_PER_TOKEN];
        let (_, outcome) = tokio::join!(
            emit_delta_snapshot(&mut worker, 512, b"OTHR", &BLOCKS, b"TAIL"),
            store.handle_snapshot_delta(&mut api, &tokens, true)
        );
        assert_eq!(outcome.unwrap(), CaptureOutcome::SkippedExisting);
        assert_eq!(restored_bytes(&store, 512), b"RECRA0B1a0b1TAIL");
    }

    #[tokio::test]
    async fn test_it_hides_delta_files_from_the_raw_namespace_but_still_reads_it() {
        let dir = private_dir();
        let files = write_model_files(&dir);
        let open = || {
            PrefixCheckpoints::open(
                dir.path().as_os_str().to_owned(),
                &files,
                crate::qwen::Profile::FlashNextQ4,
            )
            .unwrap()
        };
        let mut older = open();
        older.scope = identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap();
        older.raw_scope = None;
        let tokens = vec![0; 264 * BYTES_PER_TOKEN];
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        send_snapshot(&mut worker, b"raw-state").await;
        older.capture(&mut api, &tokens, 256).await.unwrap();
        older.flush_all().unwrap();

        let store = open();
        assert_eq!(restored_bytes(&store, 256), b"raw-state");
        capture_step(&store, 512, false).await;
        store.flush_all().unwrap();
        assert_eq!(restored_bytes(&older, 256), b"raw-state");
        let longer = vec![0; 520 * BYTES_PER_TOKEN];
        assert_eq!(older.find(&longer).unwrap().unwrap().0, 256);
    }

    #[tokio::test]
    async fn test_it_flushes_a_replaced_terminal_on_the_original_schedule() {
        let dir = private_dir();
        let policy = FlushPolicy {
            periodic: Duration::from_millis(150),
            idle: Duration::from_secs(3600),
        };
        let store = test_store_with_policy(dir.path(), LIMIT, policy);
        let _active = store.begin_request();
        capture_step(&store, 256, false).await;
        store.flush_all().unwrap();
        assert_eq!(capture_step(&store, 512, false).await, 256);
        std::thread::sleep(policy.periodic);
        assert_eq!(capture_step(&store, 768, false).await, 256);
        assert_eq!(store.flush_due().unwrap(), 1);
        assert_eq!(restored_bytes(&store, 768), b"RECRA0B1C2a0b1c2TAIL");

        // The next capture chains from the saved one on a fresh schedule.
        assert_eq!(capture_step(&store, 1024, false).await, 768);
        assert_eq!(store.flush_due().unwrap(), 0);
    }
}
