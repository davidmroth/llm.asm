use crate::prefix_retention::DEFAULT_TTL as TTL;
use std::{
    collections::VecDeque,
    ffi::OsString,
    io::{self, Write},
    path::PathBuf,
    time::{Duration, SystemTime},
};

const BLOCK: usize = 256;
const WINDOW: usize = 128;
const BUDGET: usize = 524288;
const INTERVAL: usize = 2048;

#[derive(serde::Serialize, serde::Deserialize)]
struct Observation {
    at: SystemTime,
    path: Vec<blake3::Hash>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Checkpoint {
    at: SystemTime,
    depth: usize,
    prefix: blake3::Hash,
    #[serde(default)]
    recovered: u64,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Cache(VecDeque<Checkpoint>);

impl Cache {
    fn used(&self) -> usize {
        self.0.iter().map(|c| c.depth).sum()
    }

    fn lookup(&self, path: &[blake3::Hash]) -> usize {
        self.0
            .iter()
            .filter(|c| path.get(c.depth / BLOCK - 1) == Some(&c.prefix))
            .map(|c| c.depth)
            .max()
            .unwrap_or(0)
    }

    fn update(
        &mut self,
        obs: &Observation,
        cached: usize,
        hit: usize,
        captures: impl Iterator<Item = usize>,
    ) -> usize {
        if hit > cached {
            let index = self
                .0
                .iter()
                .position(|c| c.depth == hit && c.prefix == obs.path[hit / BLOCK - 1])
                .expect("scored checkpoint");
            let mut entry = self.0.remove(index).unwrap();
            entry.recovered += (hit - cached) as u64;
            self.0.push_back(entry);
        }
        let mut used = self.used();
        let mut written = 0;
        for depth in captures.filter(|&d| d > cached.max(hit)) {
            while used + depth > BUDGET {
                used -= self.0.pop_front().unwrap().depth;
            }
            self.0.push_back(Checkpoint {
                recovered: 0,
                at: obs.at,
                depth,
                prefix: obs.path[depth / BLOCK - 1],
            });
            used += depth;
            written += depth;
        }
        written
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct History {
    paths: VecDeque<Observation>,
    adaptive: Cache,
    fixed: Cache,
    terminal: Cache,
    #[serde(skip)]
    file: Option<PathBuf>,
    #[serde(skip)]
    retention: Option<Duration>,
}

#[derive(Default, serde::Serialize)]
pub struct Report {
    input: usize,
    cached: usize,
    overlap: usize,
    fork: usize,
    pub(crate) armed: usize,
    extra: usize,
    simulated: usize,
    simulated_extra: usize,
    capture: usize,
    fixed: usize,
    terminal: usize,
    fixed_extra: usize,
    terminal_extra: usize,
    fixed_written: usize,
    terminal_written: usize,
    completed: bool,
    expired: usize,
    #[serde(skip)]
    inventory: Vec<InventoryRow>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct InventoryRow {
    depth: usize,
    recovered: u64,
    expires: u64,
}

#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct Comparison {
    recent: VecDeque<(usize, usize, usize)>,
    armed: u64,
    captures: u64,
    expired: u64,
    inventory: Vec<InventoryRow>,
    samples: u64,
    uncached: u64,
    adaptive: Policy,
    fixed: Policy,
    terminal: Policy,
}

#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
struct Policy {
    recovered: u64,
    written: u64,
    hits: u64,
}

impl Comparison {
    pub fn record(&mut self, report: &Report) {
        self.inventory.clone_from(&report.inventory);
        self.expired += report.expired as u64;
        if !report.completed {
            return;
        }
        self.samples += 1;
        self.armed += u64::from(report.armed > 0);
        self.captures += u64::from(report.capture > 0);
        if self.recent.len() == 60 {
            self.recent.pop_front();
        }
        self.recent.push_back((
            report.input - report.cached,
            report.simulated_extra,
            report.fork,
        ));
        self.uncached += (report.input - report.cached) as u64;
        for (policy, recovered, written) in [
            (&mut self.adaptive, report.simulated_extra, report.capture),
            (&mut self.fixed, report.fixed_extra, report.fixed_written),
            (
                &mut self.terminal,
                report.terminal_extra,
                report.terminal_written,
            ),
        ] {
            policy.recovered += recovered as u64;
            policy.written += written as u64;
            policy.hits += u64::from(recovered > 0);
        }
    }
}

impl History {
    pub(crate) fn in_memory() -> io::Result<Self> {
        Ok(Self {
            retention: Some(crate::prefix_retention::from_env()?),
            ..Self::default()
        })
    }

    /// Open persisted history bound to model weights and quantization.
    ///
    /// Replacing the worker binary keeps the same file. A previous
    /// worker-inclusive snapshot is migrated once when the new file is absent.
    pub fn open(
        dir: OsString,
        command: &[OsString],
        profile: crate::qwen::Profile,
    ) -> io::Result<Self> {
        let dir = PathBuf::from(dir);
        let current = dir.join(history_filename(&model_identity(command, profile)?));
        if current.exists() {
            return Self::load(current);
        }
        let legacy = dir.join(history_filename(&legacy_worker_identity(command, profile)?));
        if legacy.exists() {
            let mut history = Self::read(legacy)?;
            history.file = Some(current);
            history.save()?;
            return Ok(history);
        }
        Self::load(current)
    }

    fn load(file: PathBuf) -> io::Result<Self> {
        let history = Self::read(file)?;
        history.save()?;
        Ok(history)
    }

    fn read(file: PathBuf) -> io::Result<Self> {
        let mut history = Self {
            file: Some(file.clone()),
            ..Default::default()
        };
        match std::fs::File::open(&file) {
            Ok(source) => {
                if source.metadata()?.len() > 18 * 1024 * 1024 {
                    return Err(io::Error::other("oversized anchor history"));
                }
                history = rmp_serde::from_read(std::io::BufReader::new(source))
                    .map_err(io::Error::other)?;
                history.file = Some(file);
                if history.paths.len() > WINDOW
                    || history.paths.iter().any(|p| p.path.len() > 524288 / BLOCK)
                    || [&history.adaptive, &history.fixed, &history.terminal]
                        .iter()
                        .any(|cache| {
                            cache.0.len() > BUDGET / BLOCK
                                || cache.0.iter().any(|c| {
                                    c.depth == 0 || c.depth > BUDGET || c.depth % BLOCK != 0
                                })
                                || cache.used() > BUDGET
                        })
                {
                    return Err(io::Error::other("invalid anchor history"));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        history.retention = Some(crate::prefix_retention::from_env()?);
        history.expire(SystemTime::now());
        Ok(history)
    }

    fn save(&self) -> io::Result<()> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let mut tmp = tempfile::NamedTempFile::new_in(file.parent().unwrap())?;
        let mut out = std::io::BufWriter::new(&mut tmp);
        rmp_serde::encode::write(&mut out, self).map_err(io::Error::other)?;
        out.flush()?;
        drop(out);
        tmp.persist(file)?;
        Ok(())
    }

    fn expire(&mut self, now: SystemTime) {
        let ttl = self.retention.unwrap_or(TTL);
        self.paths
            .retain(|p| now.duration_since(p.at).is_ok_and(|age| age < ttl));
        for cache in [&mut self.adaptive, &mut self.fixed, &mut self.terminal] {
            cache
                .0
                .retain(|c| now.duration_since(c.at).is_ok_and(|age| age < ttl));
        }
    }

    pub fn observe(&mut self, tokens: &[u8], cached: usize, now: SystemTime) -> Report {
        let before = self.adaptive.0.len();
        self.expire(now);
        let input = tokens.len() / 4;
        let mut report = Report {
            expired: before - self.adaptive.0.len(),
            input,
            cached,
            ..Default::default()
        };
        let mut hash = blake3::Hasher::new();
        let path: Vec<_> = tokens
            .as_chunks::<{ BLOCK * 4 }>()
            .0
            .iter()
            .map(|chunk| {
                hash.update(chunk);
                hash.finalize()
            })
            .collect();

        // Only earlier paths can qualify an anchor. The first observed fork
        // arms a checkpoint so this prefill can capture it. Two different
        // prior continuations also arm, even when this input repeats one of
        // them. Repeating a path alone cannot qualify it.
        for (i, prefix) in path
            .iter()
            .enumerate()
            .take(input.saturating_sub(8) / BLOCK)
        {
            let depth = (i + 1) * BLOCK;
            let mut first = None;
            for prior in &self.paths {
                if prior.path.get(i) != Some(prefix) {
                    continue;
                }
                report.overlap = depth;
                if let Some(child) = prior.path.get(i + 1) {
                    if first.get_or_insert(child) != &child {
                        report.armed = depth;
                    }
                    if path.get(i + 1).is_some_and(|next| next != child) {
                        report.fork = depth;
                        report.armed = depth;
                    }
                }
            }
        }
        report.extra = report.armed.saturating_sub(cached);
        let eligible = &path[..input.saturating_sub(8) / BLOCK];
        report.simulated = self.adaptive.lookup(eligible);
        report.fixed = self.fixed.lookup(eligible);
        report.terminal = self.terminal.lookup(eligible);
        report.fixed_extra = report.fixed.saturating_sub(cached);
        report.terminal_extra = report.terminal.saturating_sub(cached);
        report.simulated_extra = report.simulated.saturating_sub(cached);
        if report.armed > cached.max(report.simulated) {
            report.capture = report.armed;
        }
        if self.paths.len() == WINDOW {
            self.paths.pop_front();
        }
        self.paths.push_back(Observation { at: now, path });
        report
    }

    pub fn finish(&mut self, report: &mut Report, completed: bool) -> io::Result<()> {
        report.completed = completed;
        if completed {
            let obs = self.paths.back().expect("observation before finish");
            let end = report.input.saturating_sub(8) / BLOCK * BLOCK;
            self.adaptive.update(
                obs,
                report.cached,
                report.simulated,
                std::iter::once(report.capture),
            );
            report.fixed_written = self.fixed.update(
                obs,
                report.cached,
                report.fixed,
                (INTERVAL..=end).step_by(INTERVAL),
            );
            report.terminal_written =
                self.terminal
                    .update(obs, report.cached, report.terminal, std::iter::once(end));
        } else {
            report.capture = 0;
        }
        report.inventory = self
            .adaptive
            .0
            .iter()
            .rev()
            .map(|c| InventoryRow {
                depth: c.depth,
                recovered: c.recovered,
                expires: c
                    .at
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .expect("valid checkpoint time")
                    .as_secs()
                    + self.retention.unwrap_or(TTL).as_secs(),
            })
            .collect();
        eprintln!("prefix_anchors {}", serde_json::to_string(&report)?);
        self.save()
    }
}

fn history_filename(scope: &blake3::Hash) -> String {
    format!("{scope}.anchors")
}

/// Bind persisted anchors to weights, PLE, and quantization. Path, size, and
/// mtime change when a weight file is replaced. The worker binary is omitted
/// so a same-model rebuild keeps learned fork history.
fn model_identity(command: &[OsString], profile: crate::qwen::Profile) -> io::Result<blake3::Hash> {
    identity_from_files(b"anchor-history-v3", model_files(command), profile)
}

/// Previous namespace that also hashed the worker binary. Open still reads
/// those files so an API upgrade can keep history already on disk.
fn legacy_worker_identity(
    command: &[OsString],
    profile: crate::qwen::Profile,
) -> io::Result<blake3::Hash> {
    identity_from_files(b"anchor-history-v2", command, profile)
}

fn model_files(command: &[OsString]) -> &[OsString] {
    command.get(1..).unwrap_or(&[])
}

fn identity_from_files(
    version: &[u8],
    files: &[OsString],
    profile: crate::qwen::Profile,
) -> io::Result<blake3::Hash> {
    let mut scope = blake3::Hasher::new();
    scope.update(version);
    if let Some(flag) = profile.expert_flag() {
        scope.update(flag.as_bytes());
    }
    for arg in files {
        hash_launch_file(&mut scope, arg)?;
    }
    Ok(scope.finalize())
}

fn hash_launch_file(scope: &mut blake3::Hasher, arg: &OsString) -> io::Result<()> {
    let path = std::fs::canonicalize(arg)?;
    let meta = path.metadata()?;
    scope.update(path.as_os_str().as_encoded_bytes());
    scope.update(&meta.len().to_le_bytes());
    scope.update(
        &meta
            .modified()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_nanos()
            .to_le_bytes(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dashboard_weights_uncached_tokens_and_skips_incomplete_prefills() {
        let mut totals = Comparison::default();
        let mut report = Report {
            input: 1024,
            cached: 512,
            simulated_extra: 256,
            fixed_written: 2048,
            terminal_extra: 512,
            ..Default::default()
        };
        totals.record(&report);
        report.completed = true;
        totals.record(&report);
        totals.record(&Report {
            input: 1536,
            completed: true,
            ..Default::default()
        });
        assert_eq!((totals.samples, totals.uncached), (2, 2048));
        assert_eq!((totals.adaptive.hits, totals.adaptive.recovered), (1, 256));
        assert_eq!((totals.fixed.hits, totals.fixed.written), (0, 2048));
        assert_eq!(totals.terminal.recovered, 512);
    }

    #[test]
    fn baselines_score_before_writing_and_skip_cancelled_prefill() {
        let mut history = History::default();
        let now = SystemTime::now();
        let end = INTERVAL + BLOCK;
        let mut tokens = vec![0; (end + 8) * 4];
        for completed in [false, true] {
            let mut r = history.observe(&tokens, 0, now);
            assert_eq!((r.fixed, r.terminal), (0, 0));
            history.finish(&mut r, completed).unwrap();
        }
        let mut r = history.observe(&tokens, INTERVAL, now);
        assert_eq!((r.fixed_extra, r.terminal_extra), (0, BLOCK));
        history.finish(&mut r, true).unwrap();
        tokens[INTERVAL * 4] = 1;
        let r = history.observe(&tokens, 0, now);
        assert_eq!((r.fixed, r.terminal, r.simulated), (INTERVAL, 0, 0));
    }

    #[test]
    fn terminal_hit_protects_entry_under_budget_pressure() {
        let mut cache = Cache::default();
        let depth = BUDGET / 2;
        let obs = |id| Observation {
            at: SystemTime::now(),
            path: vec![blake3::hash(&[id]); depth / BLOCK],
        };
        for id in [1, 2, 1, 3] {
            let input = obs(id);
            let hit = cache.lookup(&input.path);
            cache.update(&input, 0, hit, std::iter::once(depth));
        }
        assert_eq!(cache.used(), BUDGET);
        assert_eq!(cache.lookup(&obs(1).path), depth);
        assert_eq!(cache.lookup(&obs(2).path), 0);
    }

    #[test]
    fn capture_requires_completed_crossing_before_restart_hit() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.anchors");
        let mut history = History::load(file.clone()).unwrap();
        let mut tokens = vec![0; BLOCK * 8];
        for (child, cached, completed, capture) in [
            (0, 0, true, 0),
            (1, 0, false, BLOCK),
            (2, 0, true, BLOCK),
        ] {
            tokens[BLOCK * 4] = child;
            let mut report = history.observe(&tokens, cached, SystemTime::now());
            assert_eq!((report.simulated, report.capture), (0, capture));
            history.finish(&mut report, completed).unwrap();
        }
        let mut restored = History::load(file).unwrap();
        let now = SystemTime::now();
        let mut hit = restored.observe(&tokens, 0, now);
        assert_eq!(hit.simulated_extra, BLOCK);
        restored.finish(&mut hit, true).unwrap();
        assert_eq!(hit.inventory[0].recovered, BLOCK as u64);
        assert_eq!(restored.observe(&tokens, BLOCK, now).simulated_extra, 0);
        let expiry = now + restored.retention.unwrap_or(TTL);
        let expired = restored.observe(&tokens, 0, expiry);
        assert_eq!((expired.simulated, expired.expired), (0, 1));
    }

    #[test]
    fn overnight_history_can_still_arm_a_fork_until_the_configured_expiry() {
        let ttl = Duration::from_secs(24 * 3600);
        let mut history = History {
            retention: Some(ttl),
            ..History::default()
        };
        let start = SystemTime::now();
        let mut tokens = vec![0; BLOCK * 8];
        history.observe(&tokens, 0, start);
        tokens[BLOCK * 4] = 1;
        let later = start + Duration::from_secs(8 * 3600);
        let mut branch = history.observe(&tokens, 0, later);
        assert_eq!(branch.armed, BLOCK);
        history.finish(&mut branch, true).unwrap();
        let expiry = (later + ttl)
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap();
        assert_eq!(branch.inventory[0].expires, expiry.as_secs());
        assert_eq!(history.observe(&tokens, 0, later + ttl).simulated, 0);
    }

    #[test]
    fn test_it_captures_on_the_first_completed_fork() {
        let mut history = History::default();
        let now = SystemTime::now();
        let mut tokens = vec![0; BLOCK * 8];
        let mut first = history.observe(&tokens, 0, now);
        assert_eq!((first.fork, first.armed, first.capture), (0, 0, 0));
        history.finish(&mut first, true).unwrap();

        tokens[BLOCK * 4] = 1;
        let mut branch = history.observe(&tokens, 0, now);
        assert_eq!((branch.fork, branch.armed, branch.capture), (BLOCK, BLOCK, BLOCK));
        history.finish(&mut branch, true).unwrap();

        let mut hit = history.observe(&tokens, 0, now);
        assert_eq!(hit.simulated_extra, BLOCK);
        history.finish(&mut hit, true).unwrap();
    }

    #[test]
    fn test_it_does_not_arm_when_a_path_is_only_repeated() {
        let mut history = History::default();
        let now = SystemTime::now();
        let tokens = vec![0; BLOCK * 8];
        history.observe(&tokens, 0, now);
        let repeated = history.observe(&tokens, 0, now);
        assert_eq!((repeated.fork, repeated.armed, repeated.capture), (0, 0, 0));
    }

    #[test]
    fn malformed_snapshot_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.anchors");
        std::fs::write(&file, b"invalid").unwrap();
        assert!(History::load(file.clone()).is_err());
        assert_eq!(std::fs::read(file).unwrap(), b"invalid");
    }

    #[test]
    fn first_fork_arms_the_same_prefix_and_repeats_keep_it_armed() {
        let mut history = History::default();
        let now = SystemTime::now();
        let mut tokens = vec![0; BLOCK * 8];
        history.observe(&tokens, 0, now);
        history.observe(&tokens, 0, now);
        tokens[BLOCK * 4] = 1;
        let branch = history.observe(&tokens, 0, now);
        assert_eq!((branch.fork, branch.armed), (BLOCK, BLOCK));
        assert_eq!(history.observe(&tokens, BLOCK, now).extra, 0);
        assert_eq!(history.observe(&tokens[..263 * 4], 0, now).armed, 0);
        assert_eq!(history.observe(&tokens[..264 * 4], 0, now).extra, BLOCK);
        tokens[0] = 2;
        assert_eq!(history.observe(&tokens, 0, now).overlap, 0);
    }

    fn write_launch_files(dir: &tempfile::TempDir) -> [OsString; 3] {
        let worker = dir.path().join("worker");
        let model = dir.path().join("model");
        let ple = dir.path().join("ple");
        std::fs::write(&worker, b"worker-bytes").unwrap();
        std::fs::write(&model, b"model-bytes").unwrap();
        std::fs::write(&ple, b"ple-bytes").unwrap();
        [worker.into(), model.into(), ple.into()]
    }

    fn persist_overlap(dir: &tempfile::TempDir, files: &[OsString]) {
        let mut history =
            History::open(dir.path().as_os_str().to_owned(), files, crate::qwen::Profile::FlashNextQ4)
                .unwrap();
        let tokens = vec![0; 264 * 4];
        let mut report = history.observe(&tokens, 0, SystemTime::now());
        history.finish(&mut report, true).unwrap();
    }

    #[test]
    fn test_it_keeps_learned_history_when_the_worker_file_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let files = write_launch_files(&dir);
        persist_overlap(&dir, &files);
        std::fs::write(&files[0], b"worker-bytes-replaced").unwrap();
        let mut restored =
            History::open(dir.path().as_os_str().to_owned(), &files, crate::qwen::Profile::FlashNextQ4)
                .unwrap();
        let tokens = vec![0; 264 * 4];
        assert_eq!(restored.observe(&tokens, 0, SystemTime::now()).overlap, BLOCK);
        assert_ne!(
            legacy_worker_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap(),
            model_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap()
        );
    }

    #[test]
    fn test_it_starts_fresh_history_when_a_weight_file_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let files = write_launch_files(&dir);
        persist_overlap(&dir, &files);
        std::fs::write(&files[1], b"model-bytes-replaced").unwrap();
        let mut restored =
            History::open(dir.path().as_os_str().to_owned(), &files, crate::qwen::Profile::FlashNextQ4)
                .unwrap();
        assert_eq!(
            restored.observe(&vec![0; 264 * 4], 0, SystemTime::now()).overlap,
            0
        );
    }

    #[test]
    fn test_it_isolates_history_when_quantization_changes() {
        let dir = tempfile::tempdir().unwrap();
        let files = write_launch_files(&dir);
        persist_overlap(&dir, &files);
        let mut other = History::open(
            dir.path().as_os_str().to_owned(),
            &files,
            crate::qwen::Profile::FlashNext512K,
        )
        .unwrap();
        assert_eq!(
            other.observe(&vec![0; 264 * 4], 0, SystemTime::now()).overlap,
            0
        );
    }

    #[test]
    fn test_it_migrates_history_from_the_legacy_worker_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let files = write_launch_files(&dir);
        let legacy = dir.path().join(history_filename(
            &legacy_worker_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap(),
        ));
        let mut history = History::load(legacy.clone()).unwrap();
        let tokens = vec![0; 264 * 4];
        let mut report = history.observe(&tokens, 0, SystemTime::now());
        history.finish(&mut report, true).unwrap();

        let mut restored =
            History::open(dir.path().as_os_str().to_owned(), &files, crate::qwen::Profile::FlashNextQ4)
                .unwrap();
        assert_eq!(restored.observe(&tokens, 0, SystemTime::now()).overlap, BLOCK);
        let current = dir.path().join(history_filename(
            &model_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap(),
        ));
        assert!(current.exists());
        assert!(legacy.exists());
    }

    #[test]
    fn test_it_prefers_current_history_over_the_legacy_worker_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let files = write_launch_files(&dir);
        persist_overlap(&dir, &files);
        let legacy = dir.path().join(history_filename(
            &legacy_worker_identity(&files, crate::qwen::Profile::FlashNextQ4).unwrap(),
        ));
        std::fs::write(&legacy, b"invalid").unwrap();
        let mut restored =
            History::open(dir.path().as_os_str().to_owned(), &files, crate::qwen::Profile::FlashNextQ4)
                .unwrap();
        assert_eq!(
            restored.observe(&vec![0; 264 * 4], 0, SystemTime::now()).overlap,
            BLOCK
        );
        assert_eq!(std::fs::read(legacy).unwrap(), b"invalid");
    }

    #[test]
    fn history_outlives_exact_window_but_expires() {
        let mut history = History::default();
        let now = SystemTime::now();
        let tokens = vec![0; 264 * 4];
        history.observe(&tokens, 0, now);
        for _ in 0..17 {
            history.observe(&[], 0, now);
        }
        assert_eq!(history.observe(&tokens, 0, now).overlap, BLOCK);
        assert_eq!(history.observe(&tokens, 0, now + TTL).overlap, 0);
    }
}
