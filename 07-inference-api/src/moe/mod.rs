#[macro_use]
pub(crate) mod timing_wire;
pub(crate) mod decode_summary;
pub(crate) mod decode_timing;
mod eviction;
mod heat;
pub(crate) mod journal;
pub(crate) mod prefill_summary;
pub(crate) mod prefill_timing;
#[cfg(test)]
mod tests;
pub(crate) mod timing_report;
mod wire;

#[cfg(test)]
pub(crate) use wire::measured_trailer;

use eviction::EvictionChurn;
use heat::{AccountError, Coverage, SessionRecord, Sessions};
use serde::{Deserialize, Serialize};

pub(crate) use wire::{CAPABILITY, EVICT_CAPABILITY, read_evictions, read_pass};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Card {
    // Estimated drive stall, staging CPU, DMA, routed math, peer wait (ns).
    stages: [u64; 5],
    picks: u64,
    cached_picks: u64,
    uploads: u64,
    bytes: u64,
    faults: u64,
}

impl Card {
    fn add(&mut self, other: &Self) {
        for (total, elapsed) in self.stages.iter_mut().zip(other.stages) {
            *total += elapsed;
        }
        self.picks += other.picks;
        self.cached_picks += other.cached_picks;
        self.uploads += other.uploads;
        self.bytes += other.bytes;
        self.faults += other.faults;
    }
}

pub(crate) struct Pass {
    cards: [Card; 4],
    histogram: Vec<u64>,
}

#[derive(Default)]
pub(crate) struct Reply {
    pass: Option<Pass>,
    evictions: Option<Vec<u64>>,
    timing: timing_wire::ReplyTiming<decode_timing::DecodeTiming>,
    prefill: timing_wire::ReplyTiming<prefill_timing::PrefillTiming>,
    incomplete: bool,
}

impl Reply {
    /// Combined prefill counters for request history. Card times overlap;
    /// they measure work across GPUs, not elapsed wall time.
    pub(crate) fn prefill_account(&self) -> Option<Card> {
        let pass = self.complete_pass()?;
        let mut reading = pass.cards[0];
        reading.add(&pass.cards[1]);
        Some(reading)
    }

    /// Per-GPU decode counters for request history.
    pub(crate) fn decode_account(&self) -> Option<[Card; 2]> {
        let [_, _, first, second] = self.complete_pass()?.cards;
        Some([first, second])
    }

    pub(crate) fn include_timing(&mut self, pass: Option<decode_timing::DecodeTiming>) {
        self.timing.include(pass);
    }

    pub(crate) fn decode_timing(&self) -> Option<decode_timing::DecodeTiming> {
        self.timing.measured()
    }

    pub(crate) fn include_prefill_timing(&mut self, pass: Option<prefill_timing::PrefillTiming>) {
        self.prefill.include(pass);
    }

    pub(crate) fn prefill_timing(&self) -> Option<prefill_timing::PrefillTiming> {
        self.prefill.measured()
    }

    fn complete_pass(&self) -> Option<&Pass> {
        self.pass.as_ref().filter(|_| !self.incomplete)
    }

    // Tool correction can run a second pass within the same user reply.
    pub(crate) fn include(&mut self, measurement: Option<Pass>) {
        let Some(pass) = measurement else {
            self.incomplete = true;
            return;
        };
        let Some(account) = self.pass.as_mut() else {
            self.pass = Some(pass);
            return;
        };
        for (total, card) in account.cards.iter_mut().zip(pass.cards) {
            total.add(&card);
        }
        for (total, count) in account.histogram.iter_mut().zip(pass.histogram) {
            *total += count;
        }
    }

    pub(crate) fn include_evictions(&mut self, counts: Option<Vec<u64>>) {
        let Some(counts) = counts else {
            return;
        };
        let Some(existing) = self.evictions.as_mut() else {
            self.evictions = Some(counts);
            return;
        };
        for (total, count) in existing.iter_mut().zip(counts) {
            *total = total.saturating_add(count);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ExpertCacheLive {
    pub request: u64,
    pub reading: [CacheCounters; 2],
    pub writing: [CacheCounters; 2],
    pub combined: CacheCounters,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eviction_churn: Option<EvictionSummary>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct CacheCounters {
    pub picks: u64,
    pub cached_picks: u64,
    pub uploads: u64,
    pub bytes: u64,
    pub faults: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct EvictionSummary {
    pub total: u64,
    pub distinct: usize,
    pub max_per_expert: u64,
}

impl From<Card> for CacheCounters {
    fn from(card: Card) -> Self {
        Self {
            picks: card.picks,
            cached_picks: card.cached_picks,
            uploads: card.uploads,
            bytes: card.bytes,
            faults: card.faults,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Snapshot {
    request: u64,
    reading: [Card; 2],
    writing: [Card; 2],
    combined: Card,
    total_ns: u64,
    largest: Option<usize>,
    heat: Coverage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    eviction_churn: Option<EvictionChurn>,
}

impl Snapshot {
    /// Compact live VRAM cache stats for the expert cache API.
    pub(crate) fn cache_summary(&self) -> ExpertCacheLive {
        ExpertCacheLive {
            request: self.request,
            reading: self.reading.map(CacheCounters::from),
            writing: self.writing.map(CacheCounters::from),
            combined: CacheCounters::from(self.combined),
            eviction_churn: self.eviction_churn.as_ref().map(|churn| EvictionSummary {
                total: churn.total,
                distinct: churn.distinct,
                max_per_expert: churn.max_per_expert,
            }),
        }
    }
}

#[derive(Default)]
pub(crate) struct Reports {
    sessions: Sessions,
    pub(crate) latest: Option<Snapshot>,
}

impl Reports {
    pub(crate) fn publish(&mut self, request: u64, conversation: Option<&str>, reply: Reply) {
        self.latest = None;
        let Some(pass) = reply.pass.filter(|_| !reply.incomplete) else {
            return;
        };
        let mut combined = Card::default();
        for card in &pass.cards {
            combined.add(card);
        }
        let [read0, read1, write0, write1] = pass.cards;
        let total_ns = combined.stages.iter().sum();
        let largest = (total_ns > 0)
            .then(|| (0..combined.stages.len()).max_by_key(|&i| combined.stages[i]))
            .flatten();
        self.latest = Some(Snapshot {
            request,
            reading: [read0, read1],
            writing: [write0, write1],
            combined,
            total_ns,
            largest,
            heat: self.sessions.observe(conversation, &pass.histogram),
            eviction_churn: reply
                .evictions
                .as_deref()
                .map(EvictionChurn::from_counts),
        });
    }

    pub(crate) fn document(&self) -> Document {
        Document {
            latest: self.latest.clone(),
            sessions: self.sessions.records(),
        }
    }

    pub(super) fn from_document(document: Document) -> Result<Self, AccountError> {
        Ok(Self {
            sessions: Sessions::restore(document.sessions)?,
            latest: document.latest,
        })
    }
}

/// Durable view of the account. Specialist counts stay sparse so this row
/// does not rewrite the whole catalog on every reply.
#[derive(Serialize, Deserialize)]
pub(crate) struct Document {
    latest: Option<Snapshot>,
    sessions: Vec<SessionRecord>,
}
