use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, io, path::Path};

#[derive(Clone, Serialize)]
pub struct Engine {
    sha256: String,
    release: Option<Release>,
}

#[derive(Clone, Deserialize, Serialize)]
struct Release {
    commit: Option<String>,
    deployed_at_s: u64,
}

#[derive(Deserialize)]
struct Manifest {
    sha256: String,
    #[serde(flatten)]
    release: Release,
}

impl Engine {
    /// Identify the worker once at startup, independently of the API build.
    pub fn identify(worker: &Path) -> io::Result<Self> {
        let mut hasher = Sha256::new();
        io::copy(&mut fs::File::open(worker)?, &mut hasher)?;
        let sha256 = format!("{:x}", hasher.finalize());
        let release = match read_release(worker, &sha256) {
            Ok(release) => Some(release),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => {
                eprintln!("Ignoring worker release metadata: {err}");
                None
            }
        };
        Ok(Self { sha256, release })
    }

    pub(crate) fn sha256(&self) -> &str {
        &self.sha256
    }
}

fn read_release(worker: &Path, sha256: &str) -> io::Result<Release> {
    let file = fs::File::open(worker.with_added_extension("release.json"))?;
    let Manifest {
        sha256: expected,
        release,
    } = serde_json::from_reader(file)?;
    let valid_commit = release
        .commit
        .as_ref()
        .is_none_or(|id| matches!(id.len(), 40 | 64) && id.bytes().all(|b| b.is_ascii_hexdigit()));
    if expected != sha256 || !valid_commit || !(1..=253402300799).contains(&release.deployed_at_s) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid or mismatched worker manifest",
        ));
    }
    Ok(release)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    fn identify(manifest: Option<serde_json::Value>) -> serde_json::Value {
        let dir = tempfile::tempdir().unwrap();
        let worker = dir.path().join("worker");
        fs::write(&worker, b"abc").unwrap();
        if let Some(metadata) = manifest {
            fs::write(dir.path().join("worker.release.json"), metadata.to_string()).unwrap();
        }
        json!(Engine::identify(&worker).unwrap())
    }

    #[test]
    fn binds_commit_and_deployment_time_to_the_binary() {
        let manifest = json!({"sha256": SHA, "commit": "a".repeat(40), "deployed_at_s": 100});
        let engine = identify(Some(manifest));
        assert_eq!(engine["release"]["commit"], "a".repeat(40));
        assert_eq!(engine["release"]["deployed_at_s"], 100);
    }

    #[test]
    fn direct_install_does_not_invent_a_commit_or_date() {
        assert_eq!(identify(None), json!({"sha256": SHA, "release": null}));
    }

    #[test]
    fn dated_binary_install_keeps_the_date_without_claiming_a_commit() {
        let manifest = json!({"sha256": SHA, "deployed_at_s": 100});
        let engine = identify(Some(manifest));
        assert_eq!(
            engine["release"],
            json!({"commit": null, "deployed_at_s": 100})
        );
    }

    #[test]
    fn stale_manifest_cannot_label_a_replaced_worker() {
        let manifest =
            json!({"sha256": "b".repeat(64), "commit": "a".repeat(40), "deployed_at_s": 100});
        assert_eq!(
            identify(Some(manifest)),
            json!({"sha256": SHA, "release": null})
        );
    }

    #[test]
    fn invalid_metadata_leaves_the_fingerprint_visible() {
        let manifest = json!({"sha256": SHA, "commit": "not git", "deployed_at_s": 100});
        assert_eq!(
            identify(Some(manifest)),
            json!({"sha256": SHA, "release": null})
        );
    }
}
