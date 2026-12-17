use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
};

const TTL: Duration = Duration::from_secs(6 * 3600);
const LIMIT: u64 = 16 << 30;
const CHUNK: usize = 4 << 20;

pub struct Store {
    dir: PathBuf,
    scope: blake3::Hash,
}

impl Store {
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
        let mut hash = blake3::Hasher::new();
        hash.update(b"Q4S1");
        if let Some(flag) = profile.expert_flag() {
            // The same GGUF with different rotary frequencies cannot reuse KV.
            hash.update(flag.as_bytes());
        }
        for arg in command {
            let mut content = blake3::Hasher::new();
            content.update_reader(File::open(arg)?)?;
            hash.update(content.finalize().as_bytes());
        }
        let store = Self {
            dir,
            scope: hash.finalize(),
        };
        store.prune(0)?;
        Ok(store)
    }

    fn prune(&self, mut bytes: u64) -> io::Result<()> {
        let mut entries = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if !entry.file_type()?.is_file()
                || !entry.file_name().to_string_lossy().ends_with(".q4kv")
            {
                continue;
            }
            let meta = entry.metadata()?;
            let at = meta.modified()?;
            if !at.elapsed().is_ok_and(|age| age < TTL) {
                fs::remove_file(entry.path())?;
            } else {
                bytes += meta.len();
                entries.push((at, entry.path(), meta.len()));
            }
        }
        entries.sort_unstable();
        for (_, path, size) in entries {
            if bytes <= LIMIT {
                break;
            }
            fs::remove_file(path)?;
            bytes -= size;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn restart_restores_longest_valid_prefix_and_expires_it() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Store {
            dir: dir.path().into(),
            scope: blake3::hash(b"model"),
        };
        let store = open();
        let (mut api, mut worker) = UnixStream::pair().unwrap();
        let mut tokens = vec![0; 520 * 4];
        for depth in [256, 512] {
            worker.write_u32_le(5).await.unwrap();
            worker.write_all(b"state").await.unwrap();
            worker.write_u32_le(0).await.unwrap();
            store.capture(&mut api, &tokens, depth).await.unwrap();
        }
        drop(store);
        let store = open();
        let (depth, file) = store.find(&tokens).unwrap().unwrap();
        assert_eq!(depth, 512);
        worker.write_u32_le(2).await.unwrap();
        worker.write_u32_le(3).await.unwrap();
        worker.write_u32_le(0).await.unwrap();
        restore(&mut api, file).await.unwrap();
        let mut restored = [0; 5];
        worker.read_exact(&mut restored).await.unwrap();
        assert_eq!(&restored, b"state");
        assert_eq!(store.find(&tokens[..519 * 4]).unwrap().unwrap().0, 256);
        tokens[0] = 1;
        assert!(store.find(&tokens).unwrap().is_none());
        tokens[0] = 0;
        let index = store.index(&tokens);
        let mut corrupt = File::options().write(true).open(&index[1].1).unwrap();
        corrupt.seek(SeekFrom::End(-1)).unwrap();
        corrupt.write_all(b"!").unwrap();
        assert_eq!(store.find(&tokens).unwrap().unwrap().0, 256);
        File::open(&index[0].1)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - TTL)
            .unwrap();
        assert!(store.find(&tokens).unwrap().is_none());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}

impl Store {
    fn index(&self, tokens: &[u8]) -> Vec<(usize, PathBuf)> {
        let mut hash = blake3::Hasher::new();
        hash.update(self.scope.as_bytes());
        tokens[..tokens.len().saturating_sub(32)]
            .as_chunks::<1024>()
            .0
            .iter()
            .enumerate()
            .map(|(i, block)| {
                hash.update(block);
                (
                    (i + 1) * 256,
                    self.dir.join(format!("{}.q4kv", hash.finalize())),
                )
            })
            .collect()
    }

    pub fn find(&self, tokens: &[u8]) -> io::Result<Option<(usize, File)>> {
        self.prune(0)?;
        for (depth, path) in self.index(tokens).into_iter().rev() {
            let mut file = match File::open(&path) {
                Ok(file) => file,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            let mut checksum = [0; 32];
            let mut prefix = vec![0; depth * 4];
            let mut hash = blake3::Hasher::new();
            hash.update(self.scope.as_bytes());
            if file.metadata()?.len() > (32 + prefix.len()) as u64 {
                file.read_exact(&mut checksum)?;
                file.read_exact(&mut prefix)?;
                hash.update(&prefix);
                hash.update_reader(&mut file)?;
                if prefix == tokens[..depth * 4] && hash.finalize().as_bytes() == &checksum {
                    file.seek(SeekFrom::Start((32 + prefix.len()) as u64))?;
                    return Ok(Some((depth, file)));
                }
            }
            eprintln!("prefix_disk invalid checkpoint at depth {depth}; discarding");
            fs::remove_file(path)?;
        }
        Ok(None)
    }

    pub async fn capture(
        &self,
        socket: &mut UnixStream,
        tokens: &[u8],
        depth: usize,
    ) -> io::Result<()> {
        let (_, path) = self
            .index(tokens)
            .into_iter()
            .find(|(d, _)| *d == depth)
            .ok_or_else(|| io::Error::other("invalid snapshot depth"))?;
        let mut tmp = tempfile::NamedTempFile::new_in(&self.dir)?;
        let prefix = &tokens[..depth * 4];
        let mut hash = blake3::Hasher::new();
        hash.update(self.scope.as_bytes()).update(prefix);
        tmp.write_all(&[0; 32])?;
        tmp.write_all(prefix)?;
        let mut buffer = vec![0; CHUNK];
        let mut bytes = (32 + prefix.len()) as u64;
        while let Some(chunk) = next(socket, &mut buffer).await? {
            socket.read_exact(chunk).await?;
            bytes += chunk.len() as u64;
            if bytes <= LIMIT {
                hash.update(chunk);
                tmp.write_all(chunk)?;
            }
        }
        if bytes > LIMIT {
            eprintln!("prefix_disk skipped oversized checkpoint bytes={bytes}");
            return Ok(());
        }
        tmp.rewind()?;
        tmp.write_all(hash.finalize().as_bytes())?;
        self.prune(bytes)?;
        tmp.persist(path)?;
        eprintln!("prefix_disk captured={depth} bytes={bytes}");
        Ok(())
    }
}

async fn next<'a>(
    socket: &mut UnixStream,
    buffer: &'a mut [u8],
) -> io::Result<Option<&'a mut [u8]>> {
    match socket.read_u32_le().await? as usize {
        0 => Ok(None),
        n if n <= CHUNK => Ok(Some(&mut buffer[..n])),
        _ => Err(io::Error::other("invalid snapshot frame")),
    }
}

pub async fn restore(socket: &mut UnixStream, mut file: File) -> io::Result<()> {
    let mut buffer = vec![0; CHUNK];
    while let Some(chunk) = next(socket, &mut buffer).await? {
        file.read_exact(chunk)?;
        socket.write_all(chunk).await?;
    }
    if file.stream_position()? != file.metadata()?.len() {
        return Err(io::Error::other("snapshot layout mismatch"));
    }
    Ok(())
}
