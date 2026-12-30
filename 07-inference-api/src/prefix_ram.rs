//! Bounded RAM copies of recently verified prefix checkpoints.
//!
//! Newly captured checkpoints land here first so requests never stall on a
//! synchronous gigabyte SSD write. Dirty entries are flushed to disk
//! periodically, when the server goes idle, on eviction, and before shutdown.

use std::{
    collections::VecDeque,
    io::{self, Cursor},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

/// Two recent ~1 GiB terminals fit here without pinning expert weights.
pub(crate) const DEFAULT_RAM_LIMIT: u64 = 2 << 30;

/// Immutable checkpoint bytes shared by readers and the flusher without copying.
#[derive(Debug, Clone)]
pub(crate) struct SharedPayload(Arc<Vec<u8>>);

impl SharedPayload {
    fn new(payload: Vec<u8>) -> Self {
        Self(Arc::new(payload))
    }
}

impl std::ops::Deref for SharedPayload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl AsRef<[u8]> for SharedPayload {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

/// Snapshot of a dirty RAM entry ready to be written atomically to disk.
#[derive(Debug, Clone)]
pub(crate) struct PendingFlush {
    pub(crate) path: PathBuf,
    pub(crate) payload: SharedPayload,
    pub(crate) captured_at: Instant,
}

/// In-process checkpoint tier shared by capture, restore, and background flush.
pub(crate) struct PrefixRam {
    limit: u64,
    inner: Mutex<RamState>,
}

struct RamState {
    bytes: u64,
    entries: VecDeque<RamEntry>,
}

struct RamEntry {
    path: PathBuf,
    prefix: Vec<u8>,
    payload: SharedPayload,
    dirty: bool,
    captured_at: Instant,
    /// When unsaved progress began; survives replacement by a successor.
    dirty_since: Instant,
    modified: SystemTime,
}

impl PrefixRam {
    /// Create an empty tier that never holds more than `limit` payload bytes.
    pub(crate) fn new(limit: u64) -> Self {
        Self {
            limit,
            inner: Mutex::new(RamState {
                bytes: 0,
                entries: VecDeque::new(),
            }),
        }
    }

    /// Remember an already-persisted verified checkpoint.
    ///
    /// Evicts only clean entries so dirty checkpoints are never dropped silently.
    pub(crate) fn remember(&self, path: PathBuf, prefix: Vec<u8>, payload: Vec<u8>) {
        let payload_bytes = payload.len() as u64;
        if payload_bytes == 0 || payload_bytes > self.limit {
            return;
        }
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        state.forget_path(&path);
        while state.bytes.saturating_add(payload_bytes) > self.limit {
            if !state.evict_oldest_clean() {
                return;
            }
        }
        state.push_entry(RamEntry {
            path,
            prefix,
            payload: SharedPayload::new(payload),
            dirty: false,
            captured_at: Instant::now(),
            dirty_since: Instant::now(),
            modified: SystemTime::now(),
        });
    }

    /// Store a newly captured dirty checkpoint in RAM before disk flush.
    ///
    /// Returns any dirty entries that had to be evicted to fit `payload` so the
    /// caller can persist them immediately without losing data. Returns `Err`
    /// with the original `payload` when it exceeds the RAM tier limit.
    pub(crate) fn remember_dirty(
        &self,
        path: PathBuf,
        twin_path: Option<&Path>,
        prefix: Vec<u8>,
        payload: Vec<u8>,
    ) -> Result<Vec<PendingFlush>, Vec<u8>> {
        let payload_bytes = payload.len() as u64;
        if payload_bytes == 0 || payload_bytes > self.limit {
            return Err(payload);
        }
        let Ok(mut state) = self.inner.lock() else {
            return Err(payload);
        };
        state.forget_path(&path);
        if let Some(twin) = twin_path {
            state.forget_path(twin);
        }
        let mut evicted_dirty = Vec::new();
        while state.bytes.saturating_add(payload_bytes) > self.limit {
            if state.evict_oldest_clean() {
                continue;
            }
            let Some(oldest) = state.entries.pop_front() else {
                break;
            };
            state.recompute_bytes();
            if oldest.dirty {
                evicted_dirty.push(oldest.into_pending());
            }
        }
        if state.bytes.saturating_add(payload_bytes) > self.limit {
            return Err(payload);
        }
        state.push_entry(RamEntry {
            path,
            prefix,
            payload: SharedPayload::new(payload),
            dirty: true,
            captured_at: Instant::now(),
            dirty_since: Instant::now(),
            modified: SystemTime::now(),
        });
        Ok(evicted_dirty)
    }

    /// Return the RAM snapshot stored for `path` when its prefix still matches.
    pub(crate) fn lookup_path(
        &self,
        path: &Path,
        tokens: &[u8],
    ) -> Option<(usize, Cursor<SharedPayload>)> {
        let state = self.inner.lock().ok()?;
        state.entries.iter().rev().find_map(|entry| {
            if entry.path != path
                || entry.prefix.len() % 4 != 0
                || !tokens.starts_with(&entry.prefix)
            {
                return None;
            }
            Some((
                entry.prefix.len() / 4,
                Cursor::new(entry.payload.clone()),
            ))
        })
    }

    /// Return whether `path` currently has a RAM entry.
    pub(crate) fn has_path(&self, path: &Path) -> bool {
        self.inner
            .lock()
            .ok()
            .is_some_and(|state| state.entries.iter().any(|entry| entry.path == path))
    }

    /// Return whether `path` has a fresh, unflushed dirty copy for `prefix`.
    pub(crate) fn has_fresh_dirty(&self, path: &Path, prefix: &[u8], ttl: Duration) -> bool {
        let Ok(state) = self.inner.lock() else {
            return false;
        };
        state.entries.iter().rev().any(|entry| {
            entry.dirty
                && entry.path == path
                && entry.prefix == prefix
                && entry.is_fresh(ttl)
        })
    }

    /// Rename a RAM entry (e.g. terminal promoted to anchor) and refresh its mtime.
    pub(crate) fn promote_path(&self, from: &Path, to: &Path) -> bool {
        let Ok(mut state) = self.inner.lock() else {
            return false;
        };
        if from != to {
            state.forget_path(to);
        }
        let Some(entry) = state.entries.iter_mut().find(|entry| entry.path == from) else {
            return false;
        };
        entry.path = to.to_path_buf();
        entry.modified = SystemTime::now();
        true
    }

    /// Return the longest RAM snapshot whose saved prefix matches `tokens`.
    #[cfg(test)]
    pub(crate) fn lookup(&self, tokens: &[u8]) -> Option<(usize, Cursor<SharedPayload>)> {
        let state = self.inner.lock().ok()?;
        state
            .entries
            .iter()
            .rev()
            .filter(|entry| tokens.starts_with(&entry.prefix) && entry.prefix.len() % 4 == 0)
            .max_by_key(|entry| entry.prefix.len())
            .map(|entry| (entry.prefix.len() / 4, Cursor::new(entry.payload.clone())))
    }

    /// Drop clean entries whose disk files were pruned, and expire stale dirty ones.
    pub(crate) fn retain_existing(&self, ttl: Duration) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        state.entries.retain(|entry| {
            if entry.dirty {
                entry.is_fresh(ttl)
            } else {
                entry.path.is_file()
            }
        });
        state.recompute_bytes();
    }

    /// Clone dirty entries eligible for flush (`min_age = None` selects all dirty).
    pub(crate) fn dirty_snapshots(&self, min_age: Option<Duration>) -> Vec<PendingFlush> {
        let Ok(state) = self.inner.lock() else {
            return Vec::new();
        };
        state
            .entries
            .iter()
            .filter(|entry| {
                entry.dirty
                    && min_age.is_none_or(|age| entry.dirty_since.elapsed() >= age)
            })
            .map(|entry| PendingFlush {
                path: entry.path.clone(),
                payload: entry.payload.clone(),
                captured_at: entry.captured_at,
            })
            .collect()
    }

    /// Mark an entry clean if no newer capture replaced it while flushing.
    pub(crate) fn mark_clean(&self, path: &Path, captured_at: Instant) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        if let Some(entry) = state
            .entries
            .iter_mut()
            .find(|entry| entry.path == path && entry.captured_at == captured_at)
        {
            entry.dirty = false;
        }
    }

    /// Return whether any checkpoint in RAM has not yet been written to SSD.
    pub(crate) fn has_dirty(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .is_some_and(|state| state.entries.iter().any(|entry| entry.dirty))
    }

    /// Return the age of the oldest unflushed dirty entry, if any.
    pub(crate) fn oldest_dirty_age(&self) -> Option<Duration> {
        let state = self.inner.lock().ok()?;
        state
            .entries
            .iter()
            .filter(|entry| entry.dirty)
            .map(|entry| entry.dirty_since.elapsed())
            .max()
    }

    /// Drop the unflushed entry `replaced` and hand its flush age to
    /// `successor`, so steady follow-ups cannot postpone a periodic flush.
    ///
    /// Leaves both entries alone when `replaced` was already flushed.
    pub(crate) fn supersede(&self, replaced: &Path, successor: &Path) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        let Some(since) = state
            .entries
            .iter()
            .find(|entry| entry.dirty && entry.path == replaced)
            .map(|entry| entry.dirty_since)
        else {
            return;
        };
        if let Some(entry) = state
            .entries
            .iter_mut()
            .find(|entry| entry.dirty && entry.path == successor)
        {
            entry.dirty_since = entry.dirty_since.min(since);
        }
        state.forget_path(replaced);
    }

    /// Forget one path after a rewrite or failed verification.
    pub(crate) fn forget(&self, path: &Path) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        state.forget_path(path);
    }
}

impl RamEntry {
    fn is_fresh(&self, ttl: Duration) -> bool {
        self.modified.elapsed().is_ok_and(|age| age < ttl)
    }

    fn into_pending(self) -> PendingFlush {
        PendingFlush {
            path: self.path,
            payload: self.payload,
            captured_at: self.captured_at,
        }
    }
}

impl RamState {
    fn push_entry(&mut self, entry: RamEntry) {
        self.bytes = self.bytes.saturating_add(entry.payload.len() as u64);
        self.entries.push_back(entry);
    }

    fn evict_oldest_clean(&mut self) -> bool {
        let Some(index) = self.entries.iter().position(|entry| !entry.dirty) else {
            return false;
        };
        self.entries.remove(index);
        self.recompute_bytes();
        true
    }

    fn forget_path(&mut self, path: &Path) {
        self.entries.retain(|entry| entry.path != path);
        self.recompute_bytes();
    }

    fn recompute_bytes(&mut self) {
        self.bytes = self
            .entries
            .iter()
            .map(|entry| entry.payload.len() as u64)
            .sum();
    }
}

/// Read a persisted checkpoint into RAM when it fits the tier.
pub(crate) fn load_payload(path: &Path, limit: u64) -> io::Result<Option<Vec<u8>>> {
    let bytes = path.metadata()?.len();
    if bytes == 0 || bytes > limit {
        return Ok(None);
    }
    Ok(Some(std::fs::read(path)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn lookup_returns_the_longest_matching_prefix() {
        let ram = PrefixRam::new(1024);
        ram.remember(
            PathBuf::from("/tmp/a"),
            b"abcd".to_vec(),
            b"short".to_vec(),
        );
        ram.remember(
            PathBuf::from("/tmp/b"),
            b"abcdefgh".to_vec(),
            b"longer!!".to_vec(),
        );
        let (depth, mut payload) = ram.lookup(b"abcdefghijkl").unwrap();
        assert_eq!(depth, 2);
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut payload, &mut bytes).unwrap();
        assert_eq!(bytes, b"longer!!");
        assert!(ram.lookup(b"ab").is_none());
        let (path_depth, _) = ram
            .lookup_path(Path::new("/tmp/b"), b"abcdefghijkl")
            .unwrap();
        assert_eq!(path_depth, 2);
        assert!(ram.lookup_path(Path::new("/tmp/a"), b"ab").is_none());
    }

    #[test]
    fn remember_evicts_oldest_entries_to_stay_within_the_limit() {
        let ram = PrefixRam::new(10);
        ram.remember(PathBuf::from("/tmp/a"), b"aaaa".to_vec(), b"12345".to_vec());
        ram.remember(PathBuf::from("/tmp/b"), b"bbbb".to_vec(), b"67890".to_vec());
        ram.remember(PathBuf::from("/tmp/c"), b"cccc".to_vec(), b"abcde".to_vec());
        assert!(ram.lookup(b"aaaa").is_none());
        assert_eq!(ram.lookup(b"cccc").unwrap().0, 1);
    }

    #[test]
    fn retain_existing_drops_pruned_clean_files_but_keeps_fresh_dirty_entries() {
        let dir = tempfile::tempdir().unwrap();
        let clean = dir.path().join("clean.q4kv");
        let dirty = dir.path().join("dirty.q4kv");
        fs::write(&clean, b"payload").unwrap();
        let ram = PrefixRam::new(1024);
        ram.remember(clean.clone(), b"abcd".to_vec(), b"payload".to_vec());
        let evicted = ram
            .remember_dirty(dirty.clone(), None, b"efgh".to_vec(), b"in-ram".to_vec())
            .unwrap();
        assert!(evicted.is_empty());
        fs::remove_file(&clean).unwrap();
        ram.retain_existing(Duration::from_secs(60));
        assert!(ram.lookup(b"abcd").is_none());
        assert_eq!(ram.lookup(b"efgh").unwrap().0, 1);
    }

    #[test]
    fn remember_dirty_evicts_clean_first_and_returns_evicted_dirty_entries() {
        let ram = PrefixRam::new(10);
        ram.remember(PathBuf::from("/tmp/clean"), b"aaaa".to_vec(), b"12345".to_vec());
        let evicted = ram
            .remember_dirty(
                PathBuf::from("/tmp/d1"),
                None,
                b"bbbb".to_vec(),
                b"67890".to_vec(),
            )
            .unwrap();
        assert!(evicted.is_empty());
        // Adding a second dirty entry evicts the clean entry first, returning 0 dirty evictions.
        let evicted = ram
            .remember_dirty(
                PathBuf::from("/tmp/d2"),
                None,
                b"cccc".to_vec(),
                b"abcde".to_vec(),
            )
            .unwrap();
        assert!(evicted.is_empty());
        assert!(ram.lookup(b"aaaa").is_none());
        // Adding a third dirty entry must return d1 so the caller flushes it to SSD.
        let evicted = ram
            .remember_dirty(
                PathBuf::from("/tmp/d3"),
                None,
                b"dddd".to_vec(),
                b"fghij".to_vec(),
            )
            .unwrap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].path, PathBuf::from("/tmp/d1"));
        assert_eq!(&*evicted[0].payload, b"67890");
    }

    #[test]
    fn lookups_share_one_copy_of_the_payload() {
        let ram = PrefixRam::new(1024);
        let path = PathBuf::from("/tmp/shared");
        ram.remember_dirty(path.clone(), None, b"aaaa".to_vec(), b"state".to_vec())
            .unwrap();
        let (_, first) = ram.lookup_path(&path, b"aaaa").unwrap();
        let pending = ram.dirty_snapshots(None);
        assert!(Arc::ptr_eq(&first.get_ref().0, &pending[0].payload.0));
    }

    #[test]
    fn mark_clean_ignores_stale_capture_timestamp_after_overwrite() {
        let ram = PrefixRam::new(1024);
        let path = PathBuf::from("/tmp/x.q4kv");
        ram.remember_dirty(path.clone(), None, b"aaaa".to_vec(), b"first".to_vec())
            .unwrap();
        let first_snap = ram.dirty_snapshots(None);
        assert_eq!(first_snap.len(), 1);
        std::thread::sleep(Duration::from_millis(2));
        ram.remember_dirty(path.clone(), None, b"aaaa".to_vec(), b"second".to_vec())
            .unwrap();
        // Completing the flush of the first snapshot must not mark the newer capture clean.
        ram.mark_clean(&path, first_snap[0].captured_at);
        assert!(ram.has_dirty());
        let second_snap = ram.dirty_snapshots(None);
        ram.mark_clean(&path, second_snap[0].captured_at);
        assert!(!ram.has_dirty());
    }

    fn store_dirty(ram: &PrefixRam, path: &str) {
        ram.remember_dirty(PathBuf::from(path), None, b"aaaa".to_vec(), b"state".to_vec())
            .unwrap();
    }

    fn due_paths(ram: &PrefixRam, age: Duration) -> Vec<PathBuf> {
        ram.dirty_snapshots(Some(age))
            .into_iter()
            .map(|pending| pending.path)
            .collect()
    }

    #[test]
    fn supersede_carries_the_flush_age_across_repeated_replacements() {
        let ram = PrefixRam::new(1024);
        let age = Duration::from_millis(40);
        store_dirty(&ram, "/tmp/a");
        std::thread::sleep(age);
        store_dirty(&ram, "/tmp/b");
        ram.supersede(Path::new("/tmp/a"), Path::new("/tmp/b"));
        store_dirty(&ram, "/tmp/c");
        ram.supersede(Path::new("/tmp/b"), Path::new("/tmp/c"));
        assert!(ram.oldest_dirty_age().unwrap() >= age);
        assert_eq!(due_paths(&ram, age), vec![PathBuf::from("/tmp/c")]);
    }

    #[test]
    fn supersede_keeps_the_successor_capture_identity() {
        let ram = PrefixRam::new(1024);
        store_dirty(&ram, "/tmp/a");
        let stale = ram.dirty_snapshots(None)[0].captured_at;
        std::thread::sleep(Duration::from_millis(2));
        store_dirty(&ram, "/tmp/b");
        ram.supersede(Path::new("/tmp/a"), Path::new("/tmp/b"));
        ram.mark_clean(Path::new("/tmp/b"), stale);
        assert!(ram.has_dirty());
    }

    #[test]
    fn supersede_ignores_an_entry_that_was_already_flushed() {
        let ram = PrefixRam::new(1024);
        let age = Duration::from_millis(20);
        store_dirty(&ram, "/tmp/a");
        std::thread::sleep(age);
        let flushed = ram.dirty_snapshots(None)[0].captured_at;
        ram.mark_clean(Path::new("/tmp/a"), flushed);
        store_dirty(&ram, "/tmp/b");
        ram.supersede(Path::new("/tmp/a"), Path::new("/tmp/b"));
        assert!(ram.has_path(Path::new("/tmp/a")));
        assert!(ram.oldest_dirty_age().unwrap() < age);
    }
}
