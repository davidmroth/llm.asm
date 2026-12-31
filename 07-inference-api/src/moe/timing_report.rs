//! Filters and report shapes shared by the decode and prefill endpoints.
use super::timing_wire::Timing;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(crate) const TREND_POINTS: usize = 24;
pub(crate) const TREND_GROUPS: usize = 3;

pub(crate) const FILTERS: [(&str, &str, &str); 4] = [
    ("conversation_id", "string", "Only replies in this chat"),
    ("request", "integer", "Only this request id"),
    ("since", "integer", "Only requests queued at or after this Unix time in seconds"),
    ("until", "integer", "Only requests queued before this Unix time in seconds"),
];

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Filter {
    pub(crate) conversation_id: Option<String>,
    pub(crate) request: Option<u64>,
    pub(crate) since: Option<u64>,
    pub(crate) until: Option<u64>,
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

    /// Selects the measured requests this filter covers, oldest first.
    pub(crate) fn select<'a, S: HistorySample>(
        &self,
        history: impl IntoIterator<Item = &'a Value>,
    ) -> Vec<S> {
        history
            .into_iter()
            .filter(|entry| self.matches(entry))
            .filter_map(S::from_history)
            .collect()
    }
}

pub(crate) trait HistorySample: Sized {
    fn from_history(entry: &Value) -> Option<Self>;
    fn queued_at_s(&self) -> u64;
}

/// Reads a stored measurement, skipping requests that have none.
pub(crate) fn stored_timing<T: Timing + DeserializeOwned>(entry: &Value, field: &str) -> Option<T> {
    let stored = entry.get(field).filter(|value| !value.is_null())?;
    let timing = T::deserialize(stored)
        .map_err(|error| error.to_string())
        .and_then(|timing| timing.validate().map_err(|error| format!("{error:?}")))
        .inspect_err(|error| {
            eprintln!("ignoring stored {field} of request {}: {error}", entry["id"]);
        })
        .ok()?;
    (timing.tokens() > 0).then_some(timing)
}

pub(crate) fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

pub(crate) fn ratio(part: u64, whole: u64) -> Option<f64> {
    (whole > 0).then(|| part as f64 / whole as f64)
}

#[derive(Debug, Serialize)]
pub(crate) struct Summary<K> {
    pub(crate) replies: usize,
    pub(crate) tokens: u64,
    pub(crate) total_ms: f64,
    pub(crate) tokens_per_second: Option<f64>,
    pub(crate) ms_per_token: Option<f64>,
    pub(crate) largest_group: Option<Slice<K>>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Slice<K> {
    pub(crate) id: K,
    pub(crate) label: &'static str,
    pub(crate) ms: f64,
    pub(crate) share: f64,
    pub(crate) ms_per_token: f64,
}

#[derive(Debug, Serialize)]
pub(crate) struct CardGroups<K> {
    pub(crate) gpu: usize,
    pub(crate) ms: f64,
    pub(crate) share: f64,
    pub(crate) groups: Vec<Slice<K>>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CardWork<K> {
    pub(crate) gpu: usize,
    pub(crate) parts: Vec<Slice<K>>,
}

#[derive(Debug, Serialize)]
pub(crate) struct Bucket<B> {
    pub(crate) label: &'static str,
    pub(crate) min_tokens: u64,
    pub(crate) max_tokens: Option<u64>,
    #[serde(flatten)]
    pub(crate) breakdown: B,
}

#[derive(Debug, Serialize)]
pub(crate) struct TrendPoint<K> {
    pub(crate) start_s: u64,
    pub(crate) end_s: u64,
    pub(crate) replies: usize,
    pub(crate) tokens: u64,
    pub(crate) tokens_per_second: Option<f64>,
    pub(crate) groups: Vec<Slice<K>>,
}

pub(crate) fn slice<K>(id: K, label: &'static str, ns: u64, total_ns: u64, tokens: u64) -> Slice<K> {
    Slice {
        id,
        label,
        ms: ms(ns),
        share: ratio(ns, total_ns).unwrap_or(0.0),
        ms_per_token: ms(ns) / tokens.max(1) as f64,
    }
}

pub(crate) fn largest_first<K>(mut slices: Vec<Slice<K>>) -> Vec<Slice<K>> {
    slices.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    slices
}

pub(crate) fn tokens_per_second(tokens: u64, total_ns: u64) -> Option<f64> {
    ratio(tokens, total_ns).map(|rate| rate * 1e9)
}

pub(crate) fn summarize<K: Clone>(
    replies: usize,
    tokens: u64,
    total_ns: u64,
    groups: &[Slice<K>],
) -> Summary<K> {
    Summary {
        replies,
        tokens,
        total_ms: ms(total_ns),
        tokens_per_second: tokens_per_second(tokens, total_ns),
        ms_per_token: ratio(total_ns, tokens).map(|ns| ns / 1e6),
        largest_group: groups.first().cloned(),
    }
}

pub(crate) fn card_groups<K>(
    gpu: usize,
    ns: u64,
    total_ns: u64,
    groups: Vec<Slice<K>>,
) -> CardGroups<K> {
    CardGroups { gpu, ms: ms(ns), share: ratio(ns, total_ns).unwrap_or(0.0), groups }
}

/// Disk bytes and bytes per token over the requests that measured them.
pub(crate) fn disk_reads(
    reads: impl IntoIterator<Item = (Option<u64>, u64)>,
) -> (Option<u64>, Option<f64>) {
    // A request without a disk counter must not dilute the others.
    let (bytes, tokens) = reads
        .into_iter()
        .filter_map(|(bytes, tokens)| Some((bytes?, tokens)))
        .fold((0, 0), |(bytes, tokens), (b, t)| (bytes + b, tokens + t));
    ((tokens > 0).then_some(bytes), ratio(bytes, tokens))
}

pub(crate) fn bucket_by<S, B>(
    samples: &[&S],
    bounds: &[(u64, &'static str)],
    length: impl Fn(&S) -> u64,
    break_down: impl Fn(&[&S]) -> B,
) -> Vec<Bucket<B>> {
    let mut min_tokens = 0;
    let mut buckets = Vec::new();
    for &(limit, label) in bounds {
        let members: Vec<&S> = samples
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

/// Splits the samples into at most TREND_POINTS spans. `measure` returns the
/// tokens, total time and group lookup of one span.
pub(crate) fn trend<S: HistorySample, K: Copy, G: Fn(K) -> u64>(
    samples: &[&S],
    ranked: &[Slice<K>],
    measure: impl Fn(&[&S]) -> (u64, u64, G),
) -> Vec<TrendPoint<K>> {
    let per_point = samples.len().div_ceil(TREND_POINTS).max(1);
    samples
        .chunks(per_point)
        .map(|chunk| {
            let (tokens, total_ns, group_ns) = measure(chunk);
            TrendPoint {
                start_s: chunk[0].queued_at_s(),
                end_s: chunk[chunk.len() - 1].queued_at_s(),
                replies: chunk.len(),
                tokens,
                tokens_per_second: tokens_per_second(tokens, total_ns),
                groups: ranked
                    .iter()
                    .take(TREND_GROUPS)
                    .map(|top| slice(top.id, top.label, group_ns(top.id), total_ns, tokens))
                    .collect(),
            }
        })
        .collect()
}
