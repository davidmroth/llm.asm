//! Hold the inference worker stopped while a GPU-only check needs the cards.

use std::{
    env,
    path::{Path, PathBuf},
    time::Duration,
};

const DEFAULT_PAUSE: &str = "/home/bot/.local/llm-api/worker.pause";

/// Path of the pause file. Presence means the scheduler must not restart the worker.
pub fn pause_path() -> PathBuf {
    env::var_os("ASM_WORKER_PAUSE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PAUSE))
}

/// True when a GPU check has asked the API to leave the cards free.
pub fn is_paused() -> bool {
    is_paused_at(&pause_path())
}

pub fn is_paused_at(path: &Path) -> bool {
    path.is_file()
}

/// Block worker recovery until the pause file is removed.
pub async fn wait_while_paused() {
    while is_paused() {
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_it_treats_a_missing_pause_file_as_ready() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!is_paused_at(&dir.path().join("worker.pause")));
    }

    #[test]
    fn test_it_holds_the_worker_while_the_pause_file_exists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("worker.pause");
        fs::write(&path, b"gpu-check\n").unwrap();
        assert!(is_paused_at(&path));
    }
}
