//! Exclusive breakdown of writing time, measured by shared/cuda/decode_timing.c.
use serde::{Deserialize, Serialize};
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt};

pub(crate) const CAPABILITY: u32 = 1 << 28;
const HEADER_WORDS: usize = 6;
const CARD_WORDS: usize = Group::ALL.len() + GpuWork::ALL.len() + 1;
const PAYLOAD_BYTES: usize = (HEADER_WORDS + 2 * CARD_WORDS) * 8;
/// Keeps sums over the retained history far from overflow.
const MAX_WORD: u64 = 1 << 48;

/// Declares a fixed set of counters with one wire order and named JSON fields.
macro_rules! counters {
    ($kind:ident, $set:ident, $($variant:ident => $field:ident),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
        #[serde(rename_all = "snake_case")]
        pub(crate) enum $kind { $($variant),+ }

        impl $kind {
            pub(crate) const ALL: &'static [$kind] = &[$($kind::$variant),+];
        }

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        pub(crate) struct $set { $(pub(crate) $field: u64),+ }

        impl $set {
            pub(crate) fn get(&self, kind: $kind) -> u64 {
                match kind { $($kind::$variant => self.$field),+ }
            }

            fn from_fn(mut value: impl FnMut($kind) -> u64) -> Self {
                Self { $($field: value($kind::$variant)),+ }
            }

            pub(crate) fn total(&self) -> u64 {
                $kind::ALL.iter().map(|&kind| self.get(kind)).sum()
            }

            pub(crate) fn plus(&self, other: &Self) -> Self {
                Self::from_fn(|kind| self.get(kind) + other.get(kind))
            }
        }
    };
}

counters!(Group, GroupTimes,
    Input => input,
    Launch => launch,
    GpuWait => gpu_wait,
    Experts => experts,
    Readahead => readahead,
    Switch => switch,
    Select => select,
    Api => api,
    Other => other,
);

counters!(GpuWork, GpuWorkTimes,
    LinearAttention => linear_attention,
    FullAttention => full_attention,
    Routing => routing,
    Experts => experts,
    SharedExpert => shared_expert,
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CardTiming {
    pub(crate) groups_ns: GroupTimes,
    pub(crate) gpu_ns: GpuWorkTimes,
    pub(crate) expert_capacity: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DecodeTiming {
    pub(crate) tokens: u64,
    pub(crate) total_ns: u64,
    pub(crate) disk_read_bytes: Option<u64>,
    pub(crate) sampled_tokens: u64,
    pub(crate) sample_every: u64,
    pub(crate) cards: [CardTiming; 2],
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum TimingError {
    OutOfRange(u64),
    GroupsMismatch { groups_ns: u64, total_ns: u64 },
    SamplesExceedTokens { sampled: u64, tokens: u64 },
    InvalidDiskFlag(u64),
}

impl DecodeTiming {
    pub(crate) fn groups(&self) -> GroupTimes {
        self.cards[0].groups_ns.plus(&self.cards[1].groups_ns)
    }

    pub(crate) fn gpu_work(&self) -> GpuWorkTimes {
        self.cards[0].gpu_ns.plus(&self.cards[1].gpu_ns)
    }

    /// Checks the invariants that aggregation relies on.
    pub(crate) fn validate(self) -> Result<Self, TimingError> {
        let words = [self.tokens, self.total_ns, self.disk_read_bytes.unwrap_or(0)]
            .into_iter()
            .chain(self.cards.iter().flat_map(|card| {
                Group::ALL
                    .iter()
                    .map(|&group| card.groups_ns.get(group))
                    .chain(GpuWork::ALL.iter().map(|&work| card.gpu_ns.get(work)))
                    .chain([card.expert_capacity])
            }));
        if let Some(word) = words.into_iter().find(|&word| word > MAX_WORD) {
            return Err(TimingError::OutOfRange(word));
        }
        let groups_ns = self.groups().total();
        if groups_ns != self.total_ns {
            return Err(TimingError::GroupsMismatch { groups_ns, total_ns: self.total_ns });
        }
        if self.sampled_tokens > self.tokens {
            return Err(TimingError::SamplesExceedTokens {
                sampled: self.sampled_tokens,
                tokens: self.tokens,
            });
        }
        Ok(self)
    }

    /// Adds a later pass of the same reply. Capacity is the latest known value.
    pub(crate) fn merge(&self, later: &Self) -> Self {
        let disk_read_bytes = match (self.tokens, later.tokens) {
            (0, _) => later.disk_read_bytes,
            (_, 0) => self.disk_read_bytes,
            _ => self.disk_read_bytes.zip(later.disk_read_bytes).map(|(a, b)| a + b),
        };
        Self {
            tokens: self.tokens + later.tokens,
            total_ns: self.total_ns + later.total_ns,
            disk_read_bytes,
            sampled_tokens: self.sampled_tokens + later.sampled_tokens,
            sample_every: later.sample_every,
            cards: std::array::from_fn(|i| {
                let (a, b) = (&self.cards[i], &later.cards[i]);
                CardTiming {
                    groups_ns: a.groups_ns.plus(&b.groups_ns),
                    gpu_ns: a.gpu_ns.plus(&b.gpu_ns),
                    expert_capacity: if b.expert_capacity > 0 {
                        b.expert_capacity
                    } else {
                        a.expert_capacity
                    },
                }
            }),
        }
    }

    fn decode(payload: &[u8]) -> Result<Self, TimingError> {
        let mut words = payload
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()));
        let mut next = || words.next().expect("payload length is fixed");
        let (tokens, total_ns, disk_bytes, disk_flag) = (next(), next(), next(), next());
        let disk_read_bytes = match disk_flag {
            0 => None,
            1 => Some(disk_bytes),
            other => return Err(TimingError::InvalidDiskFlag(other)),
        };
        Self {
            tokens,
            total_ns,
            disk_read_bytes,
            sampled_tokens: next(),
            sample_every: next(),
            cards: std::array::from_fn(|_| CardTiming {
                groups_ns: GroupTimes::from_fn(|_| next()),
                gpu_ns: GpuWorkTimes::from_fn(|_| next()),
                expert_capacity: next(),
            }),
        }
        .validate()
    }
}

/// Accumulates the passes of one reply. One lost pass discards the whole
/// reply so that partial timings are never presented as complete.
#[derive(Default)]
pub(crate) enum ReplyTiming {
    #[default]
    Unmeasured,
    Measured(Box<DecodeTiming>),
    Discarded,
}

impl ReplyTiming {
    pub(crate) fn include(&mut self, pass: Option<DecodeTiming>) {
        *self = match (&*self, pass) {
            (Self::Discarded, _) | (_, None) => Self::Discarded,
            (Self::Unmeasured, Some(pass)) => Self::Measured(Box::new(pass)),
            (Self::Measured(earlier), Some(pass)) => Self::Measured(Box::new(earlier.merge(&pass))),
        };
    }

    pub(crate) fn measured(&self) -> Option<DecodeTiming> {
        match self {
            Self::Measured(timing) if timing.tokens > 0 => Some(**timing),
            _ => None,
        }
    }
}

/// Reads the negotiated DEC1 trailer. Only broken framing is an error.
pub(crate) async fn read_timing(
    stream: &mut (impl AsyncRead + Unpin),
) -> io::Result<Option<DecodeTiming>> {
    let mut magic = [0; 4];
    stream.read_exact(&mut magic).await?;
    if &magic != b"DEC1" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected DEC1 trailer"));
    }
    match stream.read_u32_le().await? as usize {
        0 => return Ok(None),
        PAYLOAD_BYTES => {}
        size => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid DEC1 size {size}"),
            ));
        }
    }
    let mut payload = [0; PAYLOAD_BYTES];
    stream.read_exact(&mut payload).await?;
    Ok(DecodeTiming::decode(&payload)
        .inspect_err(|error| eprintln!("discarding inconsistent DEC1 timing: {error:?}"))
        .ok())
}

#[cfg(test)]
pub(crate) mod fixture {
    use super::*;

    /// Ten tokens in 200 ms, mostly waiting for the GPU.
    pub(crate) fn sample() -> DecodeTiming {
        const MS: u64 = 1_000_000;
        DecodeTiming {
            tokens: 10,
            total_ns: 200 * MS,
            disk_read_bytes: Some(4096),
            sampled_tokens: 2,
            sample_every: 5,
            cards: [
                CardTiming {
                    groups_ns: GroupTimes {
                        input: 10 * MS,
                        gpu_wait: 60 * MS,
                        experts: 30 * MS,
                        api: 20 * MS,
                        ..Default::default()
                    },
                    gpu_ns: GpuWorkTimes {
                        linear_attention: 6 * MS,
                        full_attention: 2 * MS,
                        experts: 2 * MS,
                        ..Default::default()
                    },
                    expert_capacity: 3000,
                },
                CardTiming {
                    groups_ns: GroupTimes { gpu_wait: 60 * MS, experts: 20 * MS, ..Default::default() },
                    gpu_ns: GpuWorkTimes { linear_attention: 10 * MS, ..Default::default() },
                    expert_capacity: 5000,
                },
            ],
        }
    }

    pub(crate) fn trailer(timing: &DecodeTiming) -> Vec<u8> {
        let mut words = vec![
            timing.tokens,
            timing.total_ns,
            timing.disk_read_bytes.unwrap_or(0),
            u64::from(timing.disk_read_bytes.is_some()),
            timing.sampled_tokens,
            timing.sample_every,
        ];
        for card in &timing.cards {
            words.extend(Group::ALL.iter().map(|&group| card.groups_ns.get(group)));
            words.extend(GpuWork::ALL.iter().map(|&work| card.gpu_ns.get(work)));
            words.push(card.expert_capacity);
        }
        let mut bytes = b"DEC1".to_vec();
        bytes.extend((PAYLOAD_BYTES as u32).to_le_bytes());
        bytes.extend(words.into_iter().flat_map(u64::to_le_bytes));
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::{fixture::*, *};

    async fn read(bytes: &[u8]) -> io::Result<Option<DecodeTiming>> {
        read_timing(&mut &bytes[..]).await
    }

    #[tokio::test]
    async fn decodes_the_engine_layout() {
        let bytes = trailer(&sample());
        assert_eq!(bytes.len(), 8 + 288);
        // Word 20 is the first card's capacity in shared/cuda/decode_timing.h.
        assert_eq!(u64::from_le_bytes(bytes[168..176].try_into().unwrap()), 3000);
        assert_eq!(read(&bytes).await.unwrap(), Some(sample()));
    }

    #[tokio::test]
    async fn keeps_an_unknown_disk_count_unknown() {
        let timing = DecodeTiming { disk_read_bytes: None, ..sample() };
        assert_eq!(read(&trailer(&timing)).await.unwrap().unwrap().disk_read_bytes, None);
    }

    #[tokio::test]
    async fn drops_inconsistent_measurements() {
        let timing = DecodeTiming { total_ns: 1, ..sample() };
        assert_eq!(read(&trailer(&timing)).await.unwrap(), None);
        assert_eq!(read(b"DEC1\0\0\0\0").await.unwrap(), None);
    }

    #[test]
    fn names_each_broken_invariant() {
        let mismatch = DecodeTiming { total_ns: 1, ..sample() }.validate();
        assert_eq!(
            mismatch,
            Err(TimingError::GroupsMismatch { groups_ns: 200_000_000, total_ns: 1 })
        );
        let samples = DecodeTiming { sampled_tokens: 11, ..sample() }.validate();
        assert_eq!(samples, Err(TimingError::SamplesExceedTokens { sampled: 11, tokens: 10 }));
        let huge = DecodeTiming { tokens: u64::MAX, ..sample() }.validate();
        assert_eq!(huge, Err(TimingError::OutOfRange(u64::MAX)));
    }

    #[tokio::test]
    async fn rejects_broken_framing() {
        for bytes in [&b"MOE1\0\0\0\0"[..], &b"DEC1\x08\0\0\0"[..]] {
            assert_eq!(read(bytes).await.unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn adds_a_retry_to_the_first_pass() {
        let mut reply = ReplyTiming::default();
        reply.include(Some(sample()));
        let mut retry = sample();
        retry.cards[0].expert_capacity = 2500;
        reply.include(Some(retry));
        let merged = reply.measured().unwrap().validate().unwrap();
        assert_eq!((merged.tokens, merged.total_ns), (20, 400_000_000));
        assert_eq!(merged.disk_read_bytes, Some(8192));
        assert_eq!(merged.cards[1].groups_ns.gpu_wait, 120_000_000);
        assert_eq!(merged.cards[0].expert_capacity, 2500);
    }

    #[test]
    fn an_empty_pass_leaves_the_measurement_intact() {
        let empty = DecodeTiming { sample_every: 5, ..Default::default() };
        assert_eq!(sample().merge(&empty), sample());
        assert_eq!(empty.merge(&sample()), sample());
    }

    #[test]
    fn a_lost_pass_discards_the_reply() {
        let mut reply = ReplyTiming::default();
        reply.include(Some(sample()));
        reply.include(None);
        reply.include(Some(sample()));
        assert_eq!(reply.measured(), None);
    }

    #[test]
    fn replies_without_tokens_are_not_stored() {
        let mut reply = ReplyTiming::default();
        reply.include(Some(DecodeTiming::default()));
        assert_eq!(reply.measured(), None);
    }
}
