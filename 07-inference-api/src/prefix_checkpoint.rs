use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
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

/// Outcome of handling a worker snapshot stream for a single prefix depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureOutcome {
    /// Wrote a new checkpoint atomically to disk.
    Captured { bytes: u64 },
    /// Reused an existing fresh checkpoint and drained the stream without writing.
    SkippedExisting,
    /// Dropped a snapshot stream that exceeded the configured byte limit.
    SkippedOversized { bytes: u64 },
}

/// Self-contained disk store and Q4S3 wire coordinator for text prefix KV checkpoints.
pub struct PrefixCheckpoints {
    dir: PathBuf,
    scope: blake3::Hash,
    /// Previous worker-inclusive namespace, kept so an API upgrade can still restore.
    legacy_scope: Option<blake3::Hash>,
    limit: u64,
    ttl: Duration,
    ram: crate::prefix_ram::PrefixRam,
}

pub(crate) enum RestoredCheckpoint {
    Disk(File),
    Ram(Cursor<Vec<u8>>),
}

impl Read for RestoredCheckpoint {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Disk(file) => std::io::Read::read(file, buf),
            Self::Ram(payload) => std::io::Read::read(payload, buf),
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
        let scope = identity(command, profile)?;
        let legacy = legacy_worker_identity(command, profile)?;
        let store = Self {
            dir,
            scope,
            legacy_scope: (legacy != scope).then_some(legacy),
            limit: LIMIT,
            ttl: crate::prefix_retention::from_env()?,
            ram: crate::prefix_ram::PrefixRam::new(crate::prefix_ram::DEFAULT_RAM_LIMIT),
        };
        store.prune(0)?;
        Ok(store)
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

    /// Read the snapshot depth word emitted after `SNAPSHOT` and process the stream.
    pub async fn handle_snapshot(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
    ) -> io::Result<CaptureOutcome> {
        let depth = socket.read_u32_le().await? as usize;
        let started = Instant::now();
        let outcome = self.capture(socket, tokens, depth).await?;
        eprintln!(
            "prefix_disk depth={depth} snapshot_us={}",
            started.elapsed().as_micros()
        );
        Ok(outcome)
    }

    /// Find the longest fresh, checksum-verified checkpoint matching `tokens`.
    pub(crate) fn find(&self, tokens: &[u8]) -> io::Result<Option<(usize, RestoredCheckpoint)>> {
        self.prune(0)?;
        self.ram.retain_existing();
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
        std::iter::once(self.scope).chain(self.legacy_scope)
    }

    fn find_in_scope(
        &self,
        tokens: &[u8],
        scope: blake3::Hash,
    ) -> io::Result<Option<(usize, RestoredCheckpoint)>> {
        for (depth, path) in self.index(tokens, scope).into_iter().rev() {
            let path = existing_path(path)?;
            if let Some((ram_depth, mut payload)) = self.ram.lookup_path(&path, tokens) {
                payload.set_position((CHECKSUM_LEN + ram_depth * BYTES_PER_TOKEN) as u64);
                return Ok(Some((ram_depth, RestoredCheckpoint::Ram(payload))));
            }
            let mut file = match open_if_exists(&path)? {
                Some(file) => file,
                None => continue,
            };
            let prefix = &tokens[..depth * BYTES_PER_TOKEN];
            if self.verify_checkpoint(&mut file, prefix, scope)? {
                file.seek(SeekFrom::Start((CHECKSUM_LEN + prefix.len()) as u64))?;
                let _ = self.remember_file(&path, prefix);
                return Ok(Some((depth, RestoredCheckpoint::Disk(file))));
            }
            eprintln!("prefix_disk invalid checkpoint at depth {depth}; discarding");
            self.ram.forget(&path);
            fs::remove_file(path)?;
        }
        Ok(None)
    }

    /// Stream and persist a snapshot for `depth`, or skip writing if unchanged and fresh.
    pub async fn capture(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        depth: usize,
    ) -> io::Result<CaptureOutcome> {
        let (existing, path) = self.capture_paths(tokens, depth)?;
        let prefix = &tokens[..depth * BYTES_PER_TOKEN];
        let mut buffer = vec![0; CHUNK];
        if self.has_fresh_checkpoint(&existing, prefix, self.scope)? {
            drain_stream(socket, &mut buffer).await?;
            if existing != path {
                fs::rename(existing, &path)?;
            }
            touch_checkpoint(&path)?;
            self.remember_file(&path, prefix)?;
            eprintln!("prefix_disk skipped_existing={depth}");
            return Ok(CaptureOutcome::SkippedExisting);
        }
        if existing != path && existing.try_exists()? {
            fs::remove_file(existing)?;
        }
        self.write_checkpoint(socket, &path, prefix, depth, &mut buffer)
            .await
    }

    fn capture_paths(&self, tokens: &[u8], depth: usize) -> io::Result<(PathBuf, PathBuf)> {
        let terminal = self
            .checkpoint_path(tokens, depth)
            .ok_or_else(|| io::Error::other("invalid snapshot depth"))?;
        let existing = existing_path(terminal)?;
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
            if existing != target {
                fs::rename(existing, target)?;
            }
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
        buffer: &mut [u8],
    ) -> io::Result<CaptureOutcome> {
        let mut tmp = tempfile::NamedTempFile::new_in(&self.dir)?;
        let mut hash = blake3::Hasher::new();
        hash.update(self.scope.as_bytes()).update(prefix);
        tmp.write_all(&[0; CHECKSUM_LEN])?;
        tmp.write_all(prefix)?;
        let mut bytes = (CHECKSUM_LEN + prefix.len()) as u64;
        while let Some(chunk) = next_frame(socket, buffer).await? {
            socket.read_exact(chunk).await?;
            bytes += chunk.len() as u64;
            if bytes <= self.limit {
                hash.update(chunk);
                tmp.write_all(chunk)?;
            }
        }
        if bytes > self.limit {
            eprintln!("prefix_disk skipped oversized checkpoint bytes={bytes}");
            return Ok(CaptureOutcome::SkippedOversized { bytes });
        }
        tmp.rewind()?;
        tmp.write_all(hash.finalize().as_bytes())?;
        self.prune(bytes)?;
        tmp.persist(path)?;
        self.remember_file(path, prefix)?;
        eprintln!("prefix_disk captured={depth} bytes={bytes}");
        Ok(CaptureOutcome::Captured { bytes })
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
        PrefixCheckpoints {
            dir: dir.into(),
            scope: blake3::hash(b"model"),
            legacy_scope: None,
            limit,
            ttl: TTL,
            ram: crate::prefix_ram::PrefixRam::new(crate::prefix_ram::DEFAULT_RAM_LIMIT),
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
}
