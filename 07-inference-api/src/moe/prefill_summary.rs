//! Aggregates stored prefill timings for `GET /prefill-timing`.
use super::prefill_timing::{CardTiming, GpuWork, GpuWorkTimes, Group, GroupTimes, PrefillTiming};
use super::timing_report::*;
use super::timing_wire::Timing;
use serde::Serialize;
use serde_json::Value;

/// Upper bounds (exclusive) of each bucket of newly read tokens.
const NEW_TOKENS: &[(u64, &str)] = &[
    (500, "Under 500 tokens"),
    (2_000, "500–1,999 tokens"),
    (8_000, "2k–8k tokens"),
    (32_000, "8k–32k tokens"),
    (u64::MAX, "32k+ tokens"),
];

pub(crate) struct Sample {
    queued_at_s: u64,
    timing: PrefillTiming,
}

impl HistorySample for Sample {
    fn from_history(entry: &Value) -> Option<Self> {
        Some(Self {
            timing: stored_timing(entry, "prefill_timing")?,
            queued_at_s: entry["queued_at_s"].as_u64().unwrap_or(0),
        })
    }

    fn queued_at_s(&self) -> u64 {
        self.queued_at_s
    }
}

impl Group {
    fn label(self) -> &'static str {
        match self {
            Self::GpuMath => "GPU doing math",
            Self::MoveExperts => "Moving experts",
            Self::Disk => "Waiting on disk",
            Self::Input => "Preparing the input",
            Self::Bookkeeping => "CPU bookkeeping",
            Self::Other => "Other",
        }
    }
}

impl GpuWork {
    fn label(self) -> &'static str {
        match self {
            Self::Projections => "Projections",
            Self::Experts => "Expert math",
            Self::Mixing => "Mixing between layers",
            Self::Routing => "Choosing experts",
            Self::LinearAttention => "Running-summary attention",
            Self::FullAttention => "KV-cache attention",
            Self::SharedExpert => "Shared expert and input setup",
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Report {
    filter: Filter,
    #[serde(flatten)]
    overall: Breakdown,
    breakdowns: Breakdowns,
    trend: Vec<TrendPoint<Group>>,
}

#[derive(Debug, Serialize)]
struct Breakdown {
    summary: Summary<Group>,
    groups: Vec<Slice<Group>>,
    per_gpu: Vec<CardGroups<Group>>,
    gpu_work: Option<SampledWork>,
    experts: Experts,
}

/// Sampled GPU work, scaled up to every layer of the sampled requests.
#[derive(Debug, Serialize)]
struct SampledWork {
    layers: u64,
    sampled_layers: u64,
    sample_every: u64,
    ms: f64,
    ms_per_token: f64,
    parts: Vec<Slice<GpuWork>>,
    per_gpu: Vec<CardWork<GpuWork>>,
}

#[derive(Debug, Serialize)]
struct Experts {
    disk_read_bytes: Option<u64>,
    disk_read_bytes_per_token: Option<f64>,
    total: Option<CacheUse>,
    per_gpu: Vec<CardExperts>,
}

#[derive(Debug, Serialize)]
struct CardExperts {
    gpu: usize,
    cache: CacheUse,
}

#[derive(Debug, Serialize)]
struct CacheUse {
    picks: u64,
    cached_picks: u64,
    hit_rate: Option<f64>,
    uploaded_bytes: u64,
}

#[derive(Debug, Serialize)]
struct Breakdowns {
    new_tokens: Vec<Bucket<Breakdown>>,
}

impl From<&CardTiming> for CacheUse {
    fn from(card: &CardTiming) -> Self {
        Self {
            picks: card.expert_picks,
            cached_picks: card.cached_picks,
            hit_rate: ratio(card.cached_picks, card.expert_picks),
            uploaded_bytes: card.expert_bytes,
        }
    }
}

fn group_slices(times: &GroupTimes, tokens: u64) -> Vec<Slice<Group>> {
    let total = times.total();
    if total == 0 {
        return Vec::new();
    }
    largest_first(
        Group::ALL
            .iter()
            .map(|&group| slice(group, group.label(), times.get(group), total, tokens))
            .collect(),
    )
}

fn work_slices(times: &GpuWorkTimes, tokens: u64) -> Vec<Slice<GpuWork>> {
    let total = times.total();
    largest_first(
        GpuWork::ALL
            .iter()
            .map(|&work| slice(work, work.label(), times.get(work), total, tokens))
            .collect(),
    )
}

fn combine(samples: &[&Sample]) -> PrefillTiming {
    samples
        .iter()
        .fold(PrefillTiming::default(), |sum, sample| sum.merge(&sample.timing))
}

fn sampled_work(samples: &[&Sample], timing: &PrefillTiming) -> Option<SampledWork> {
    if timing.sampled_layers == 0 {
        return None;
    }
    // Scale each request on its own; one without samples adds nothing.
    let mut tokens = 0;
    let mut cards = [GpuWorkTimes::default(); 2];
    for timing in samples.iter().map(|s| &s.timing).filter(|t| t.sampled_layers > 0) {
        tokens += timing.tokens;
        for (sum, card) in cards.iter_mut().zip(&timing.cards) {
            *sum = sum.plus(&timing.scaled_work(&card.gpu_ns));
        }
    }
    let all = cards[0].plus(&cards[1]);
    Some(SampledWork {
        layers: timing.layers,
        sampled_layers: timing.sampled_layers,
        sample_every: timing.sample_every,
        ms: ms(all.total()),
        ms_per_token: ms(all.total()) / tokens.max(1) as f64,
        parts: work_slices(&all, tokens),
        per_gpu: cards
            .iter()
            .enumerate()
            .map(|(gpu, times)| CardWork { gpu, parts: work_slices(times, tokens) })
            .collect(),
    })
}

fn experts(samples: &[&Sample], timing: &PrefillTiming) -> Experts {
    let (disk_read_bytes, disk_read_bytes_per_token) =
        disk_reads(samples.iter().map(|s| (s.timing.disk_read_bytes, s.timing.tokens)));
    Experts {
        disk_read_bytes,
        disk_read_bytes_per_token,
        total: (!samples.is_empty()).then(|| CacheUse::from(&timing.combined())),
        per_gpu: timing
            .cards
            .iter()
            .enumerate()
            .filter(|_| !samples.is_empty())
            .map(|(gpu, card)| CardExperts { gpu, cache: card.into() })
            .collect(),
    }
}

fn break_down(samples: &[&Sample]) -> Breakdown {
    let timing = combine(samples);
    let groups = group_slices(&timing.combined().groups_ns, timing.tokens);
    let per_gpu = timing
        .cards
        .iter()
        .enumerate()
        .filter(|_| !samples.is_empty())
        .map(|(gpu, card)| {
            let groups = group_slices(&card.groups_ns, timing.tokens);
            card_groups(gpu, card.groups_ns.total(), timing.total_ns, groups)
        })
        .collect();
    Breakdown {
        summary: summarize(samples.len(), timing.tokens, timing.total_ns, &groups),
        groups,
        per_gpu,
        gpu_work: sampled_work(samples, &timing),
        experts: experts(samples, &timing),
    }
}

pub(crate) fn report(filter: Filter, samples: &[Sample]) -> Report {
    let samples: Vec<&Sample> = samples.iter().collect();
    let overall = break_down(&samples);
    Report {
        filter,
        breakdowns: Breakdowns {
            new_tokens: bucket_by(&samples, NEW_TOKENS, |s| s.timing.tokens, break_down),
        },
        trend: trend(&samples, &overall.groups, |chunk| {
            let timing = combine(chunk);
            let times = timing.combined().groups_ns;
            (timing.tokens, timing.total_ns, move |group| times.get(group))
        }),
        overall,
    }
}

#[cfg(test)]
#[path = "prefill_summary_tests.rs"]
mod tests;
