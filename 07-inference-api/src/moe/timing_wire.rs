//! Shared plumbing for the engine's timing trailers.
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt};

/// Keeps sums over the retained history far from overflow.
const MAX_WORD: u64 = 1 << 48;

/// Declares a fixed set of counters with one wire order and named JSON fields.
macro_rules! counters {
    ($kind:ident, $set:ident, $($variant:ident => $field:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
        #[serde(rename_all = "snake_case")]
        pub(crate) enum $kind { $($variant),+ }

        impl $kind {
            pub(crate) const ALL: &'static [$kind] = &[$($kind::$variant),+];
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        pub(crate) struct $set { $(pub(crate) $field: u64),+ }

        impl $set {
            pub(crate) fn get(&self, kind: $kind) -> u64 {
                match kind { $($kind::$variant => self.$field),+ }
            }

            pub(crate) fn from_fn(mut value: impl FnMut($kind) -> u64) -> Self {
                Self { $($field: value($kind::$variant)),+ }
            }

            pub(crate) fn values(&self) -> impl Iterator<Item = u64> + '_ {
                $kind::ALL.iter().map(|&kind| self.get(kind))
            }

            pub(crate) fn total(&self) -> u64 {
                self.values().sum()
            }

            pub(crate) fn plus(&self, other: &Self) -> Self {
                Self::from_fn(|kind| self.get(kind) + other.get(kind))
            }
        }
    };
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TimingError {
    OutOfRange(u64),
    GroupsMismatch { groups_ns: u64, total_ns: u64 },
    SamplesExceedTokens { sampled: u64, tokens: u64 },
    SamplesExceedLayers { sampled: u64, layers: u64 },
    HitsExceedPicks { hits: u64, picks: u64 },
    InvalidDiskFlag(u64),
}

/// One request's timing as sent by the engine.
pub(crate) trait Timing: Copy + Default {
    const MAGIC: &'static [u8; 4];
    const PAYLOAD_BYTES: usize;
    fn decode(words: &mut Words) -> Result<Self, TimingError>;
    fn validate(self) -> Result<Self, TimingError>;
    /// Adds a later pass of the same request.
    fn merge(&self, later: &Self) -> Self;
    fn tokens(&self) -> u64;
}

pub(crate) struct Words<'a>(std::slice::ChunksExact<'a, u8>);

impl Words<'_> {
    pub(crate) fn next(&mut self) -> u64 {
        let word = self.0.next().expect("payload length is fixed");
        u64::from_le_bytes(word.try_into().unwrap())
    }

    pub(crate) fn disk_read_bytes(&mut self) -> Result<Option<u64>, TimingError> {
        match (self.next(), self.next()) {
            (_, 0) => Ok(None),
            (bytes, 1) => Ok(Some(bytes)),
            (_, other) => Err(TimingError::InvalidDiskFlag(other)),
        }
    }
}

pub(crate) fn check_range(words: impl IntoIterator<Item = u64>) -> Result<(), TimingError> {
    match words.into_iter().find(|&word| word > MAX_WORD) {
        Some(word) => Err(TimingError::OutOfRange(word)),
        None => Ok(()),
    }
}

pub(crate) fn check_groups(groups_ns: u64, total_ns: u64) -> Result<(), TimingError> {
    if groups_ns != total_ns {
        return Err(TimingError::GroupsMismatch { groups_ns, total_ns });
    }
    Ok(())
}

/// An empty pass has no disk count, so it cannot make the other unknown.
pub(crate) fn merge_disk(a: (u64, Option<u64>), b: (u64, Option<u64>)) -> Option<u64> {
    match (a.0, b.0) {
        (0, _) => b.1,
        (_, 0) => a.1,
        _ => a.1.zip(b.1).map(|(a, b)| a + b),
    }
}

/// Accumulates the passes of one reply. One lost pass discards the whole
/// reply so that partial timings are never presented as complete.
#[derive(Default)]
pub(crate) enum ReplyTiming<T> {
    #[default]
    Unmeasured,
    Measured(Box<T>),
    Discarded,
}

impl<T: Timing> ReplyTiming<T> {
    pub(crate) fn include(&mut self, pass: Option<T>) {
        *self = match (&*self, pass) {
            (Self::Discarded, _) | (_, None) => Self::Discarded,
            (Self::Unmeasured, Some(pass)) => Self::Measured(Box::new(pass)),
            (Self::Measured(earlier), Some(pass)) => Self::Measured(Box::new(earlier.merge(&pass))),
        };
    }

    pub(crate) fn measured(&self) -> Option<T> {
        match self {
            Self::Measured(timing) if timing.tokens() > 0 => Some(**timing),
            _ => None,
        }
    }
}

/// Reads a negotiated timing trailer. Only broken framing is an error.
pub(crate) async fn read_trailer<T: Timing>(
    stream: &mut (impl AsyncRead + Unpin),
) -> io::Result<Option<T>> {
    let name = String::from_utf8_lossy(T::MAGIC);
    let mut magic = [0; 4];
    stream.read_exact(&mut magic).await?;
    if &magic != T::MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("expected {name} trailer")));
    }
    match stream.read_u32_le().await? as usize {
        0 => return Ok(None),
        size if size == T::PAYLOAD_BYTES => {}
        size => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid {name} size {size}"),
            ));
        }
    }
    let mut payload = vec![0; T::PAYLOAD_BYTES];
    stream.read_exact(&mut payload).await?;
    Ok(T::decode(&mut Words(payload.chunks_exact(8)))
        .and_then(T::validate)
        .inspect_err(|error| eprintln!("discarding inconsistent {name} timing: {error:?}"))
        .ok())
}

#[cfg(test)]
pub(crate) fn frame<T: Timing>(words: Vec<u64>) -> Vec<u8> {
    let mut bytes = T::MAGIC.to_vec();
    bytes.extend((T::PAYLOAD_BYTES as u32).to_le_bytes());
    bytes.extend(words.into_iter().flat_map(u64::to_le_bytes));
    bytes
}
