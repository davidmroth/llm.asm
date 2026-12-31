//! Aggregates stored decode timings for `GET /decode-timing`.
use super::Card;
use super::decode_timing::{DecodeTiming, GpuWork, GpuWorkTimes, Group, GroupTimes};
use super::timing_report::*;
use super::timing_wire::Timing;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Upper bounds (exclusive) of each length bucket.
const REPLY_LENGTHS: &[(u64, &str)] = &[
    (100, "Under 100 tokens"),
    (500, "100–499 tokens"),
    (2_000, "500–1,999 tokens"),
    (u64::MAX, "2,000+ tokens"),
];
const CHAT_LENGTHS: &[(u64, &str)] = &[
    (8_000, "Under 8k tokens"),
    (32_000, "8k–32k tokens"),
    (64_000, "32k–64k tokens"),
    (u64::MAX, "64k+ tokens"),
];

pub(crate) struct Sample {
    queued_at_s: u64,
    chat_tokens: u64,
    timing: DecodeTiming,
    experts: Option<[Card; 2]>,
}

impl HistorySample for Sample {
    fn from_history(entry: &Value) -> Option<Self> {
        Some(Self {
            timing: stored_timing(entry, "decode_timing")?,
            queued_at_s: entry["queued_at_s"].as_u64().unwrap_or(0),
            chat_tokens: entry["prompt"].as_u64().unwrap_or(0),
            experts: <[Card; 2]>::deserialize(&entry["decode_experts"]).ok(),
        })
    }

    fn queued_at_s(&self) -> u64 {
        self.queued_at_s
    }
}

impl Group {
    fn label(self) -> &'static str {
        match self {
            Self::Input => "Preparing the input",
            Self::Launch => "CPU sending work to GPU",
            // The host waits here while the GPU computes; name the busy side.
            Self::GpuWait => "GPU doing math",
            Self::Experts => "CPU loading experts",
            Self::Readahead => "CPU preparing disk reads",
            Self::Switch => "Switching GPUs",
            Self::Select => "Choosing the next token",
            Self::Api => "Handing tokens to the API",
            Self::Other => "Other",
        }
    }
}

impl GpuWork {
    fn label(self) -> &'static str {
        match self {
            Self::LinearAttention => "Running-summary attention",
            Self::FullAttention => "KV-cache attention",
            Self::Routing => "Choosing experts",
            Self::Experts => "Expert math",
            Self::SharedExpert => "Shared expert math",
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

#[derive(Debug, Serialize)]
struct SampledWork {
    sampled_tokens: u64,
    ms_per_token: f64,
    parts: Vec<Slice<GpuWork>>,
    per_gpu: Vec<CardWork<GpuWork>>,
}

#[derive(Debug, Serialize)]
struct Experts {
    disk_read_bytes: Option<u64>,
    disk_read_bytes_per_token: Option<f64>,
    per_gpu: Vec<CardExperts>,
}

#[derive(Debug, Serialize)]
struct CardExperts {
    gpu: usize,
    capacity: Option<u64>,
    cache: Option<CacheUse>,
}

#[derive(Debug, Serialize)]
struct CacheUse {
    picks: u64,
    cached_picks: u64,
    hit_rate: Option<f64>,
    uploads: u64,
    uploaded_bytes: u64,
    faults: u64,
    disk_wait_ms: f64,
    staging_ms: f64,
    upload_ms: f64,
    math_ms: f64,
}

#[derive(Debug, Serialize)]
struct Breakdowns {
    reply_length: Vec<Bucket<Breakdown>>,
    chat_length: Vec<Bucket<Breakdown>>,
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

fn work_slices(times: &GpuWorkTimes, sampled: u64) -> Vec<Slice<GpuWork>> {
    let total = times.total();
    largest_first(
        GpuWork::ALL
            .iter()
            .map(|&work| slice(work, work.label(), times.get(work), total, sampled))
            .collect(),
    )
}

fn combine(samples: &[&Sample]) -> DecodeTiming {
    samples
        .iter()
        .fold(DecodeTiming::default(), |sum, sample| sum.merge(&sample.timing))
}

fn sampled_work(timing: &DecodeTiming) -> Option<SampledWork> {
    let sampled = timing.sampled_tokens;
    (sampled > 0).then(|| SampledWork {
        sampled_tokens: sampled,
        ms_per_token: ms(timing.gpu_work().total()) / sampled as f64,
        parts: work_slices(&timing.gpu_work(), sampled),
        per_gpu: timing
            .cards
            .iter()
            .enumerate()
            .map(|(gpu, card)| CardWork { gpu, parts: work_slices(&card.gpu_ns, sampled) })
            .collect(),
    })
}

impl From<Card> for CacheUse {
    fn from(card: Card) -> Self {
        let [disk, staging, upload, math, _idle] = card.stages;
        Self {
            picks: card.picks,
            cached_picks: card.cached_picks,
            hit_rate: ratio(card.cached_picks, card.picks),
            uploads: card.uploads,
            uploaded_bytes: card.bytes,
            faults: card.faults,
            disk_wait_ms: ms(disk),
            staging_ms: ms(staging),
            upload_ms: ms(upload),
            math_ms: ms(math),
        }
    }
}

fn cache_use(samples: &[&Sample], gpu: usize) -> Option<CacheUse> {
    samples
        .iter()
        .filter_map(|sample| sample.experts.map(|cards| cards[gpu]))
        .reduce(|mut sum, card| {
            sum.add(&card);
            sum
        })
        .map(CacheUse::from)
}

fn experts(samples: &[&Sample], timing: &DecodeTiming) -> Experts {
    let (disk_read_bytes, disk_read_bytes_per_token) =
        disk_reads(samples.iter().map(|s| (s.timing.disk_read_bytes, s.timing.tokens)));
    Experts {
        disk_read_bytes,
        disk_read_bytes_per_token,
        per_gpu: (0..timing.cards.len())
            .filter(|_| !samples.is_empty())
            .map(|gpu| CardExperts {
                gpu,
                capacity: Some(timing.cards[gpu].expert_capacity).filter(|&n| n > 0),
                cache: cache_use(samples, gpu),
            })
            .collect(),
    }
}

fn break_down(samples: &[&Sample]) -> Breakdown {
    let timing = combine(samples);
    let groups = group_slices(&timing.groups(), timing.tokens);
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
        gpu_work: sampled_work(&timing),
        experts: experts(samples, &timing),
    }
}

pub(crate) fn report(filter: Filter, samples: &[Sample]) -> Report {
    let samples: Vec<&Sample> = samples.iter().collect();
    let overall = break_down(&samples);
    Report {
        filter,
        breakdowns: Breakdowns {
            reply_length: bucket_by(&samples, REPLY_LENGTHS, |sample| sample.timing.tokens, break_down),
            chat_length: bucket_by(&samples, CHAT_LENGTHS, |sample| sample.chat_tokens, break_down),
        },
        trend: trend(&samples, &overall.groups, |chunk| {
            let timing = combine(chunk);
            let times = timing.groups();
            (timing.tokens, timing.total_ns, move |group| times.get(group))
        }),
        overall,
    }
}

#[cfg(test)]
#[path = "decode_summary_tests.rs"]
mod tests;
