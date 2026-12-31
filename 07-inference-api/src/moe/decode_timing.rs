//! Exclusive breakdown of writing time, measured by shared/cuda/decode_timing.c.
use super::timing_wire::{Timing, TimingError, Words, check_groups, check_range, merge_disk};
use serde::{Deserialize, Serialize};
use std::io;
use tokio::io::AsyncRead;

pub(crate) const CAPABILITY: u32 = 1 << 28;
const HEADER_WORDS: usize = 6;
const CARD_WORDS: usize = Group::ALL.len() + GpuWork::ALL.len() + 1;
const PAYLOAD_BYTES: usize = (HEADER_WORDS + 2 * CARD_WORDS) * 8;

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

impl DecodeTiming {
    pub(crate) fn groups(&self) -> GroupTimes {
        self.cards[0].groups_ns.plus(&self.cards[1].groups_ns)
    }

    pub(crate) fn gpu_work(&self) -> GpuWorkTimes {
        self.cards[0].gpu_ns.plus(&self.cards[1].gpu_ns)
    }

}

impl Timing for DecodeTiming {
    const MAGIC: &'static [u8; 4] = b"DEC1";
    const PAYLOAD_BYTES: usize = PAYLOAD_BYTES;

    fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Checks the invariants that aggregation relies on.
    fn validate(self) -> Result<Self, TimingError> {
        let words = [self.tokens, self.total_ns, self.disk_read_bytes.unwrap_or(0)]
            .into_iter()
            .chain(self.cards.iter().flat_map(|card| {
                card.groups_ns
                    .values()
                    .chain(card.gpu_ns.values())
                    .chain([card.expert_capacity])
            }));
        check_range(words)?;
        check_groups(self.groups().total(), self.total_ns)?;
        if self.sampled_tokens > self.tokens {
            return Err(TimingError::SamplesExceedTokens {
                sampled: self.sampled_tokens,
                tokens: self.tokens,
            });
        }
        Ok(self)
    }

    /// Adds a later pass of the same reply. Capacity is the latest known value.
    fn merge(&self, later: &Self) -> Self {
        let disk_read_bytes = merge_disk(
            (self.tokens, self.disk_read_bytes),
            (later.tokens, later.disk_read_bytes),
        );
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

    fn decode(words: &mut Words) -> Result<Self, TimingError> {
        let (tokens, total_ns) = (words.next(), words.next());
        let disk_read_bytes = words.disk_read_bytes()?;
        let mut next = || words.next();
        Ok(Self {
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
        })
    }
}

/// Reads the negotiated DEC1 trailer. Only broken framing is an error.
pub(crate) async fn read_timing(
    stream: &mut (impl AsyncRead + Unpin),
) -> io::Result<Option<DecodeTiming>> {
    super::timing_wire::read_trailer(stream).await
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
        crate::moe::timing_wire::frame::<DecodeTiming>(words)
    }
}

#[cfg(test)]
mod tests {
    use super::{fixture::*, *};
    use crate::moe::timing_wire::ReplyTiming;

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
