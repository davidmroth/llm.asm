//! Aggregates stored decode timings for `GET /decode-timing`.
use super::Card;
use super::decode_timing::{DecodeTiming, GpuWork, GpuWorkTimes, Group, GroupTimes};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const TREND_POINTS: usize = 24;
const TREND_GROUPS: usize = 3;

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

pub(crate) const FILTERS: [(&str, &str, &str); 4] = [
    ("conversation_id", "string", "Only replies in this chat"),
    ("request", "integer", "Only this request id"),
    ("since", "integer", "Only requests queued at or after this Unix time in seconds"),
    ("until", "integer", "Only requests queued before this Unix time in seconds"),
];

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Filter {
    conversation_id: Option<String>,
    request: Option<u64>,
    since: Option<u64>,
    until: Option<u64>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum FilterError {
    EmptyRange { since: u64, until: u64 },
}

impl std::fmt::Display for FilterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyRange { since, until } => {
                write!(f, "until ({until}) must be later than since ({since})")
            }
        }
    }
}

impl Filter {
    pub(crate) fn validate(self) -> Result<Self, FilterError> {
        match (self.since, self.until) {
            (Some(since), Some(until)) if until <= since => {
                Err(FilterError::EmptyRange { since, until })
            }
            _ => Ok(self),
        }
    }

    fn matches(&self, entry: &Value) -> bool {
        let queued = entry["queued_at_s"].as_u64().unwrap_or(0);
        self.request.is_none_or(|id| entry["id"].as_u64() == Some(id))
            && self.since.is_none_or(|since| queued >= since)
            && self.until.is_none_or(|until| queued < until)
            && self
                .conversation_id
                .as_deref()
                .is_none_or(|chat| entry["conversation_id"].as_str() == Some(chat))
    }

    /// Selects the measured replies this filter covers, oldest first.
    pub(crate) fn select<'a>(&self, history: impl IntoIterator<Item = &'a Value>) -> Vec<Sample> {
        history
            .into_iter()
            .filter(|entry| self.matches(entry))
            .filter_map(Sample::from_history)
            .collect()
    }
}

pub(crate) struct Sample {
    queued_at_s: u64,
    chat_tokens: u64,
    timing: DecodeTiming,
    experts: Option<[Card; 2]>,
}

impl Sample {
    fn from_history(entry: &Value) -> Option<Self> {
        let stored = entry.get("decode_timing").filter(|value| !value.is_null())?;
        let timing = DecodeTiming::deserialize(stored)
            .map_err(|error| error.to_string())
            .and_then(|timing| timing.validate().map_err(|error| format!("{error:?}")))
            .inspect_err(|error| {
                eprintln!("ignoring stored decode timing of request {}: {error}", entry["id"]);
            })
            .ok()?;
        (timing.tokens > 0).then(|| Self {
            queued_at_s: entry["queued_at_s"].as_u64().unwrap_or(0),
            chat_tokens: entry["prompt"].as_u64().unwrap_or(0),
            timing,
            experts: <[Card; 2]>::deserialize(&entry["decode_experts"]).ok(),
        })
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

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
}

#[derive(Debug, Serialize)]
pub(crate) struct Report {
    filter: Filter,
    #[serde(flatten)]
    overall: Breakdown,
    breakdowns: Breakdowns,
    trend: Vec<TrendPoint>,
}

#[derive(Debug, Serialize)]
struct Breakdown {
    summary: Summary,
    groups: Vec<Slice<Group>>,
    per_gpu: Vec<CardGroups>,
    gpu_work: Option<SampledWork>,
    experts: Experts,
}

#[derive(Debug, Serialize)]
struct Summary {
    replies: usize,
    tokens: u64,
    total_ms: f64,
    tokens_per_second: Option<f64>,
    ms_per_token: Option<f64>,
    largest_group: Option<Slice<Group>>,
}

#[derive(Clone, Debug, Serialize)]
struct Slice<K> {
    id: K,
    label: &'static str,
    ms: f64,
    share: f64,
    ms_per_token: f64,
}

#[derive(Debug, Serialize)]
struct CardGroups {
    gpu: usize,
    ms: f64,
    share: f64,
    groups: Vec<Slice<Group>>,
}

#[derive(Debug, Serialize)]
struct SampledWork {
    sampled_tokens: u64,
    ms_per_token: f64,
    parts: Vec<Slice<GpuWork>>,
    per_gpu: Vec<CardWork>,
}

#[derive(Debug, Serialize)]
struct CardWork {
    gpu: usize,
    parts: Vec<Slice<GpuWork>>,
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
    reply_length: Vec<Bucket>,
    chat_length: Vec<Bucket>,
}

#[derive(Debug, Serialize)]
struct Bucket {
    label: &'static str,
    min_tokens: u64,
    max_tokens: Option<u64>,
    #[serde(flatten)]
    breakdown: Breakdown,
}

#[derive(Debug, Serialize)]
struct TrendPoint {
    start_s: u64,
    end_s: u64,
    replies: usize,
    tokens: u64,
    tokens_per_second: Option<f64>,
    groups: Vec<Slice<Group>>,
}

fn slice<K>(id: K, label: &'static str, ns: u64, total_ns: u64, tokens: u64) -> Slice<K> {
    Slice {
        id,
        label,
        ms: ms(ns),
        share: ratio(ns, total_ns).unwrap_or(0.0),
        ms_per_token: ms(ns) / tokens.max(1) as f64,
    }
}

fn largest_first<K>(mut slices: Vec<Slice<K>>) -> Vec<Slice<K>> {
    slices.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    slices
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

fn tokens_per_second(timing: &DecodeTiming) -> Option<f64> {
    ratio(timing.tokens, timing.total_ns).map(|rate| rate * 1e9)
}

fn combine(samples: &[&Sample]) -> DecodeTiming {
    samples
        .iter()
        .fold(DecodeTiming::default(), |sum, sample| sum.merge(&sample.timing))
}

fn summarize(replies: usize, timing: &DecodeTiming, groups: &[Slice<Group>]) -> Summary {
    Summary {
        replies,
        tokens: timing.tokens,
        total_ms: ms(timing.total_ns),
        tokens_per_second: tokens_per_second(timing),
        ms_per_token: ratio(timing.total_ns, timing.tokens).map(|ns| ns / 1e6),
        largest_group: groups.first().cloned(),
    }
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
    // A reply without a disk counter must not dilute the others.
    let (bytes, tokens) = samples
        .iter()
        .filter_map(|sample| Some((sample.timing.disk_read_bytes?, sample.timing.tokens)))
        .fold((0, 0), |(bytes, tokens), (b, t)| (bytes + b, tokens + t));
    Experts {
        disk_read_bytes: (tokens > 0).then_some(bytes),
        disk_read_bytes_per_token: ratio(bytes, tokens),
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
        .map(|(gpu, card)| CardGroups {
            gpu,
            ms: ms(card.groups_ns.total()),
            share: ratio(card.groups_ns.total(), timing.total_ns).unwrap_or(0.0),
            groups: group_slices(&card.groups_ns, timing.tokens),
        })
        .collect();
    Breakdown {
        summary: summarize(samples.len(), &timing, &groups),
        groups,
        per_gpu,
        gpu_work: sampled_work(&timing),
        experts: experts(samples, &timing),
    }
}

fn bucket_by(
    samples: &[&Sample],
    bounds: &[(u64, &'static str)],
    length: impl Fn(&Sample) -> u64,
) -> Vec<Bucket> {
    let mut min_tokens = 0;
    let mut buckets = Vec::new();
    for &(limit, label) in bounds {
        let members: Vec<&Sample> = samples
            .iter()
            .copied()
            .filter(|sample| (min_tokens..limit).contains(&length(sample)))
            .collect();
        if !members.is_empty() {
            buckets.push(Bucket {
                label,
                min_tokens,
                max_tokens: (limit != u64::MAX).then_some(limit),
                breakdown: break_down(&members),
            });
        }
        min_tokens = limit;
    }
    buckets
}

fn trend(samples: &[&Sample], ranked: &[Slice<Group>]) -> Vec<TrendPoint> {
    let per_point = samples.len().div_ceil(TREND_POINTS).max(1);
    samples
        .chunks(per_point)
        .map(|chunk| {
            let timing = combine(chunk);
            let times = timing.groups();
            TrendPoint {
                start_s: chunk[0].queued_at_s,
                end_s: chunk[chunk.len() - 1].queued_at_s,
                replies: chunk.len(),
                tokens: timing.tokens,
                tokens_per_second: tokens_per_second(&timing),
                groups: ranked
                    .iter()
                    .take(TREND_GROUPS)
                    .map(|top| {
                        slice(top.id, top.label, times.get(top.id), timing.total_ns, timing.tokens)
                    })
                    .collect(),
            }
        })
        .collect()
}

pub(crate) fn report(filter: Filter, samples: &[Sample]) -> Report {
    let samples: Vec<&Sample> = samples.iter().collect();
    let overall = break_down(&samples);
    Report {
        filter,
        breakdowns: Breakdowns {
            reply_length: bucket_by(&samples, REPLY_LENGTHS, |sample| sample.timing.tokens),
            chat_length: bucket_by(&samples, CHAT_LENGTHS, |sample| sample.chat_tokens),
        },
        trend: trend(&samples, &overall.groups),
        overall,
    }
}

#[cfg(test)]
#[path = "decode_summary_tests.rs"]
mod tests;
