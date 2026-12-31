//! Exclusive breakdown of reading time, measured by shared/cuda/prefill_timing.c.
use super::timing_wire::{Timing, TimingError, Words, check_groups, check_range, merge_disk};
use serde::{Deserialize, Serialize};

/// Only offered together with decode timing.
pub(crate) const CAPABILITY: u32 = 1 << 27;
const HEADER_WORDS: usize = 7;
const CARD_WORDS: usize = Group::ALL.len() + GpuWork::ALL.len() + 3;

counters!(Group, GroupTimes,
    GpuMath => gpu_math,
    MoveExperts => move_experts,
    Disk => disk,
    Input => input,
    Bookkeeping => bookkeeping,
    Other => other,
);

counters!(GpuWork, GpuWorkTimes,
    Projections => projections,
    Experts => experts,
    Mixing => mixing,
    Routing => routing,
    LinearAttention => linear_attention,
    FullAttention => full_attention,
    SharedExpert => shared_expert,
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CardTiming {
    pub(crate) groups_ns: GroupTimes,
    /// GPU time of the sampled layers only.
    pub(crate) gpu_ns: GpuWorkTimes,
    pub(crate) expert_bytes: u64,
    pub(crate) expert_picks: u64,
    pub(crate) cached_picks: u64,
}

impl CardTiming {
    fn plus(&self, other: &Self) -> Self {
        Self {
            groups_ns: self.groups_ns.plus(&other.groups_ns),
            gpu_ns: self.gpu_ns.plus(&other.gpu_ns),
            expert_bytes: self.expert_bytes + other.expert_bytes,
            expert_picks: self.expert_picks + other.expert_picks,
            cached_picks: self.cached_picks + other.cached_picks,
        }
    }

    fn words(&self) -> impl Iterator<Item = u64> + '_ {
        self.groups_ns
            .values()
            .chain(self.gpu_ns.values())
            .chain([self.expert_bytes, self.expert_picks, self.cached_picks])
    }

    fn decode(words: &mut Words) -> Self {
        Self {
            groups_ns: GroupTimes::from_fn(|_| words.next()),
            gpu_ns: GpuWorkTimes::from_fn(|_| words.next()),
            expert_bytes: words.next(),
            expert_picks: words.next(),
            cached_picks: words.next(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrefillTiming {
    pub(crate) tokens: u64,
    pub(crate) total_ns: u64,
    pub(crate) disk_read_bytes: Option<u64>,
    /// Layer visits. A prompt split into windows visits each layer per window.
    pub(crate) layers: u64,
    pub(crate) sampled_layers: u64,
    pub(crate) sample_every: u64,
    pub(crate) cards: [CardTiming; 2],
}

impl PrefillTiming {
    pub(crate) fn combined(&self) -> CardTiming {
        self.cards[0].plus(&self.cards[1])
    }

    /// Scales sampled GPU work up to every layer of this request.
    pub(crate) fn scaled_work(&self, times: &GpuWorkTimes) -> GpuWorkTimes {
        if self.sampled_layers == 0 {
            return GpuWorkTimes::default();
        }
        GpuWorkTimes::from_fn(|work| {
            let scaled = u128::from(times.get(work)) * u128::from(self.layers);
            (scaled / u128::from(self.sampled_layers)) as u64
        })
    }
}

impl Timing for PrefillTiming {
    const MAGIC: &'static [u8; 4] = b"PRE1";
    const PAYLOAD_BYTES: usize = (HEADER_WORDS + 2 * CARD_WORDS) * 8;

    fn tokens(&self) -> u64 {
        self.tokens
    }

    fn decode(words: &mut Words) -> Result<Self, TimingError> {
        Ok(Self {
            tokens: words.next(),
            total_ns: words.next(),
            disk_read_bytes: words.disk_read_bytes()?,
            layers: words.next(),
            sampled_layers: words.next(),
            sample_every: words.next(),
            cards: std::array::from_fn(|_| CardTiming::decode(words)),
        })
    }

    fn validate(self) -> Result<Self, TimingError> {
        check_range(
            [self.tokens, self.total_ns, self.disk_read_bytes.unwrap_or(0), self.layers]
                .into_iter()
                .chain(self.cards.iter().flat_map(CardTiming::words)),
        )?;
        check_groups(self.combined().groups_ns.total(), self.total_ns)?;
        if self.sampled_layers > self.layers {
            return Err(TimingError::SamplesExceedLayers {
                sampled: self.sampled_layers,
                layers: self.layers,
            });
        }
        if let Some(card) = self.cards.iter().find(|card| card.cached_picks > card.expert_picks) {
            return Err(TimingError::HitsExceedPicks {
                hits: card.cached_picks,
                picks: card.expert_picks,
            });
        }
        Ok(self)
    }

    fn merge(&self, later: &Self) -> Self {
        Self {
            tokens: self.tokens + later.tokens,
            total_ns: self.total_ns + later.total_ns,
            disk_read_bytes: merge_disk(
                (self.tokens, self.disk_read_bytes),
                (later.tokens, later.disk_read_bytes),
            ),
            layers: self.layers + later.layers,
            sampled_layers: self.sampled_layers + later.sampled_layers,
            sample_every: later.sample_every,
            cards: std::array::from_fn(|i| self.cards[i].plus(&later.cards[i])),
        }
    }
}

#[cfg(test)]
pub(crate) mod fixture {
    use super::*;

    /// 1,000 tokens in one second, mostly GPU math.
    pub(crate) fn sample() -> PrefillTiming {
        const MS: u64 = 1_000_000;
        PrefillTiming {
            tokens: 1000,
            total_ns: 1000 * MS,
            disk_read_bytes: Some(8000),
            layers: 96,
            sampled_layers: 32,
            sample_every: 3,
            cards: [
                CardTiming {
                    groups_ns: GroupTimes {
                        gpu_math: 400 * MS,
                        move_experts: 150 * MS,
                        input: 50 * MS,
                        ..Default::default()
                    },
                    gpu_ns: GpuWorkTimes { projections: 90 * MS, experts: 60 * MS, ..Default::default() },
                    expert_bytes: 3000,
                    expert_picks: 600,
                    cached_picks: 500,
                },
                CardTiming {
                    groups_ns: GroupTimes { gpu_math: 300 * MS, disk: 100 * MS, ..Default::default() },
                    gpu_ns: GpuWorkTimes { full_attention: 50 * MS, ..Default::default() },
                    expert_bytes: 1000,
                    expert_picks: 400,
                    cached_picks: 300,
                },
            ],
        }
    }

    pub(crate) fn trailer(timing: &PrefillTiming) -> Vec<u8> {
        let mut words = vec![
            timing.tokens,
            timing.total_ns,
            timing.disk_read_bytes.unwrap_or(0),
            u64::from(timing.disk_read_bytes.is_some()),
            timing.layers,
            timing.sampled_layers,
            timing.sample_every,
        ];
        words.extend(timing.cards.iter().flat_map(CardTiming::words));
        crate::moe::timing_wire::frame::<PrefillTiming>(words)
    }
}

#[cfg(test)]
mod tests {
    use super::{fixture::*, *};
    use crate::moe::timing_wire::{ReplyTiming, read_trailer};

    #[tokio::test]
    async fn decodes_the_engine_layout() {
        let bytes = trailer(&sample());
        assert_eq!(bytes.len(), 8 + 312);
        // Word 21 is the first card's picks in shared/cuda/prefill_timing.h.
        assert_eq!(u64::from_le_bytes(bytes[176..184].try_into().unwrap()), 600);
        assert_eq!(read_trailer(&mut &bytes[..]).await.unwrap(), Some(sample()));
    }

    #[tokio::test]
    async fn rejects_another_trailers_framing() {
        let error = read_trailer::<PrefillTiming>(&mut &b"DEC1\0\0\0\0"[..]).await.unwrap_err();
        assert_eq!(error.to_string(), "expected PRE1 trailer");
    }

    #[test]
    fn names_each_broken_invariant() {
        let samples = PrefillTiming { sampled_layers: 97, ..sample() }.validate();
        assert_eq!(samples, Err(TimingError::SamplesExceedLayers { sampled: 97, layers: 96 }));
        let mut hits = sample();
        hits.cards[1].cached_picks = 401;
        assert_eq!(hits.validate(), Err(TimingError::HitsExceedPicks { hits: 401, picks: 400 }));
        let huge = PrefillTiming { layers: u64::MAX, ..sample() }.validate();
        assert_eq!(huge, Err(TimingError::OutOfRange(u64::MAX)));
    }

    #[test]
    fn adds_a_second_pass() {
        let mut reply = ReplyTiming::default();
        reply.include(Some(sample()));
        reply.include(Some(sample()));
        let merged = reply.measured().unwrap().validate().unwrap();
        assert_eq!((merged.tokens, merged.layers, merged.sampled_layers), (2000, 192, 64));
        assert_eq!(merged.cards[0].expert_bytes, 6000);
        assert_eq!(merged.disk_read_bytes, Some(16000));
    }

    #[test]
    fn scales_sampled_work_to_all_layers() {
        let timing = sample();
        assert_eq!(timing.scaled_work(&timing.combined().gpu_ns).total(), 600_000_000);
        let unsampled = PrefillTiming { sampled_layers: 0, ..timing };
        assert_eq!(unsampled.scaled_work(&timing.combined().gpu_ns).total(), 0);
    }
}
