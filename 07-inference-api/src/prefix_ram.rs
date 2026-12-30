//! Bounded RAM copies of recently verified prefix checkpoints.
//!
//! The API process keeps the newest snapshots so a worker restart can restore
//! without hashing a gigabyte-scale file again. Disk remains the source of
//! truth after the API itself restarts.

use std::{
    collections::VecDeque,
    io::{self, Cursor},
    path::{Path, PathBuf},
    sync::Mutex,
};

/// Two recent ~1 GiB terminals fit here without pinning expert weights.
pub(crate) const DEFAULT_RAM_LIMIT: u64 = 2 << 30;

/// In-process checkpoint tier shared by capture and restore.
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
    payload: Vec<u8>,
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

    /// Remember a verified checkpoint. Oversized payloads are ignored.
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
            if state.entries.pop_front().is_none() {
                break;
            }
            state.recompute_bytes();
        }
        if state.bytes.saturating_add(payload_bytes) > self.limit {
            return;
        }
        state.bytes = state.bytes.saturating_add(payload_bytes);
        state.entries.push_back(RamEntry {
            path,
            prefix,
            payload,
        });
    }

    /// Return the RAM snapshot stored for `path` when its prefix still matches.
    pub(crate) fn lookup_path(
        &self,
        path: &Path,
        tokens: &[u8],
    ) -> Option<(usize, Cursor<Vec<u8>>)> {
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

    /// Return the longest RAM snapshot whose saved prefix matches `tokens`.
    pub(crate) fn lookup(&self, tokens: &[u8]) -> Option<(usize, Cursor<Vec<u8>>)> {
        let state = self.inner.lock().ok()?;
        state
            .entries
            .iter()
            .rev()
            .filter(|entry| tokens.starts_with(&entry.prefix) && entry.prefix.len() % 4 == 0)
            .max_by_key(|entry| entry.prefix.len())
            .map(|entry| (entry.prefix.len() / 4, Cursor::new(entry.payload.clone())))
    }

    /// Drop entries whose files were pruned or expired.
    pub(crate) fn retain_existing(&self) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        state.entries.retain(|entry| entry.path.is_file());
        state.recompute_bytes();
    }

    /// Forget one path after a rewrite or failed verification.
    pub(crate) fn forget(&self, path: &Path) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        state.forget_path(path);
    }
}

impl RamState {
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
    fn retain_existing_drops_pruned_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keep.q4kv");
        fs::write(&path, b"payload").unwrap();
        let ram = PrefixRam::new(1024);
        ram.remember(path.clone(), b"abcd".to_vec(), b"payload".to_vec());
        fs::remove_file(&path).unwrap();
        ram.retain_existing();
        assert!(ram.lookup(b"abcd").is_none());
    }
}
