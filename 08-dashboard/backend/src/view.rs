use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;

pub mod scoped;

const GPU_THERMAL_CEILING_C: f64 = 90.0;
const NOTABLE_ROW_DELTA_PCT: f64 = 20.0;
const PAGE_SIZE: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tone {
    Healthy,
    Active,
    Warning,
    Critical,
    Neutral,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Up,
    Down,
    Flat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sentiment {
    Positive,
    Negative,
    Neutral,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceCode {
    Ready,
    Generating,
    Recovering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeCode {
    Ok,
    CapHit,
    Cancelled,
    Interrupted,
    Error,
}

#[derive(Clone, Debug, Serialize)]
pub struct ServiceBanner {
    pub code: ServiceCode,
    pub icon: &'static str,
    pub tone: Tone,
    pub label: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct DeltaBadge {
    pub pct: f64,
    pub direction: Direction,
    pub sentiment: Sentiment,
    pub text: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct BarMetric {
    pub icon: &'static str,
    pub label: &'static str,
    pub pct: Option<f64>,
    pub display: String,
    pub tone: Tone,
    pub raw: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TrendPoint {
    pub id: u64,
    pub height_pct: f64,
    pub tone: Tone,
    pub tooltip: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TrendCard {
    pub key: &'static str,
    pub icon: &'static str,
    pub title: &'static str,
    pub primary: String,
    pub unit_hint: &'static str,
    pub tone: Tone,
    pub delta: Option<DeltaBadge>,
    pub summary: String,
    pub raw: String,
    pub points: Vec<TrendPoint>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SummaryCard {
    pub icon: &'static str,
    pub title: String,
    pub badge: Option<String>,
    pub tone: Tone,
    pub primary_pct: Option<f64>,
    pub primary_display: String,
    pub primary_label: &'static str,
    pub primary_raw: String,
    pub segments: Option<[f64; 3]>,
    pub metrics: Vec<BarMetric>,
    pub empty_note: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OutcomeBadge {
    pub code: OutcomeCode,
    pub icon: &'static str,
    pub tone: Tone,
    pub label: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct RequestRawView {
    pub tokens: String,
    pub timings: String,
    pub throughput: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RequestRowView {
    pub conversation_id: Option<String>,
    pub id: u64,
    pub outcome: OutcomeBadge,
    pub is_cache_hit: bool,
    pub has_tools: bool,
    pub is_issue: bool,
    pub reuse_pct: Option<f64>,
    pub reuse_display: String,
    pub reuse_tone: Tone,
    pub context_pct: Option<f64>,
    pub context_display: String,
    pub context_kind: &'static str,
    pub first_token_display: String,
    pub first_token_ms: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub generated: u64,
    pub first_token_delta: Option<DeltaBadge>,
    pub queue_pct: f64,
    pub prefill_pct: f64,
    pub decode_pct: f64,
    pub has_timing: bool,
    pub split_label: String,
    pub split_tone: Tone,
    pub gen_peak_pct: Option<f64>,
    pub gen_display: String,
    pub gen_sub: String,
    pub gen_delta: Option<DeltaBadge>,
    pub calls: u64,
    pub output_tokens_display: String,
    pub raw: RequestRawView,
}

#[derive(Clone, Debug, Serialize)]
pub struct FilterCounts {
    pub all: usize,
    pub hits: usize,
    pub cold: usize,
    pub tools: usize,
    pub issues: usize,
}

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct PageQuery {
    page: usize,
    filter: Filter,
    scope: scoped::Scope,
}

impl PageQuery {
    /// Which slice of the dashboard the caller asked for.
    pub fn scope(&self) -> scoped::Scope {
        self.scope
    }
}

#[derive(Default, Deserialize, Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Filter {
    #[default]
    All,
    Hits,
    Cold,
    Tools,
    Issues,
}

impl Filter {
    fn matches(self, s: &Sample) -> bool {
        match self {
            Self::All => true,
            Self::Hits => s.cached > 0,
            Self::Cold => s.cached == 0,
            Self::Tools => s.calls > 0,
            Self::Issues => s.status != "ok" || s.exhausted,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DashboardView {
    filter: Filter,
    page: usize,
    pages: usize,
    page_size: usize,
    pub banner: ServiceBanner,
    pub context_limit: Option<u32>,
    pub context_label: Option<String>,
    pub trends: [TrendCard; 4],
    pub gpu: SummaryCard,
    pub gpus: Vec<SummaryCard>,
    pub queue: SummaryCard,
    pub cache: SummaryCard,
    pub service: SummaryCard,
    pub filter_counts: FilterCounts,
    pub group_count: usize,
    pub requests: Vec<RequestRowView>,
}

struct Sample {
    conversation_id: Option<String>,
    id: u64,
    status: String,
    queue_ms: u64,
    worker_ms: u64,
    first_ms: Option<u64>,
    prompt: u64,
    cached: u64,
    generated: u64,
    calls: u64,
    prefill_us: u64,
    decode_us: u64,
    decode_tokens: u64,
    exhausted: bool,
}

impl Sample {
    fn from_value(v: &Value) -> Self {
        Self {
            id: u64_at(v, "id"),
            conversation_id: v["conversation_id"].as_str().map(str::to_owned),
            status: v["status"].as_str().unwrap_or("interrupted").to_owned(),
            queue_ms: u64_at(v, "queue_ms"),
            worker_ms: u64_at(v, "worker_ms"),
            first_ms: v["first_ms"].as_u64(),
            prompt: u64_at(v, "prompt"),
            cached: u64_at(v, "cached"),
            generated: u64_at(v, "generated"),
            calls: u64_at(v, "calls"),
            prefill_us: u64_at(v, "prefill_us"),
            decode_us: u64_at(v, "decode_us"),
            decode_tokens: u64_at(v, "decode_tokens"),
            exhausted: v["reasoning"]["exhausted"].as_bool().unwrap_or(false),
        }
    }

    fn reuse_pct(&self) -> Option<f64> {
        pct_clamped(self.cached as f64, self.prompt as f64)
    }

    fn first_token_ms(&self) -> Option<f64> {
        if self.prefill_us > 0 {
            Some(self.queue_ms as f64 + self.prefill_us as f64 / 1000.0)
        } else {
            self.first_ms.map(|ms| ms as f64)
        }
    }

    fn prefill_tps(&self) -> Option<f64> {
        let uncached = self.prompt.saturating_sub(self.cached);
        (self.prefill_us > 0 && uncached > 0)
            .then(|| uncached as f64 * 1e6 / self.prefill_us as f64)
    }

    fn decode_tps(&self) -> Option<f64> {
        (self.decode_us > 0 && self.decode_tokens > 0)
            .then(|| self.decode_tokens as f64 * 1e6 / self.decode_us as f64)
    }
}

/// The groups of matching requests that fall on one page.
struct RequestPage {
    page: usize,
    pages: usize,
    group_count: usize,
    groups: Vec<Vec<usize>>,
}

impl RequestPage {
    fn select(samples: &[Sample], query: &PageQuery) -> Self {
        let matching: Vec<_> = (0..samples.len())
            .rev()
            .filter(|&i| query.filter.matches(&samples[i]))
            .collect();
        let groups = group_matching(samples, &matching);
        let group_count = groups.len();
        let pages = group_count.div_ceil(PAGE_SIZE).max(1);
        let page = query.page.clamp(1, pages);
        Self {
            page,
            pages,
            group_count,
            groups: groups
                .into_iter()
                .skip((page - 1) * PAGE_SIZE)
                .take(PAGE_SIZE)
                .collect(),
        }
    }

    fn indices(&self) -> Vec<usize> {
        self.groups.iter().flatten().copied().collect()
    }
}

fn parse_samples(history: &VecDeque<Value>) -> Vec<Sample> {
    history.iter().map(Sample::from_value).collect()
}

fn build_banner(ready: bool, stats: &Value, queue: &Value) -> ServiceBanner {
    let busy = stats["busy"].as_bool().unwrap_or(false);
    classify_banner(ready, busy, queue["active"].as_u64())
}

fn context_label(context_limit: Option<u32>) -> Option<String> {
    context_limit.map(|c| format!("{}k ctx", c / 1024))
}

fn primary_gpu_card(gpus: &[SummaryCard]) -> SummaryCard {
    gpus.first()
        .cloned()
        .unwrap_or_else(|| build_gpu_card(&Value::Null))
}

pub fn build<'a>(
    ready: bool,
    context_limit: Option<u32>,
    stats: &Value,
    queue: &Value,
    history: &'a VecDeque<Value>,
    devices: &[Value],
    query: PageQuery,
) -> (DashboardView, Vec<&'a Value>) {
    let samples = parse_samples(history);
    let selection = RequestPage::select(&samples, &query);
    let indices = selection.indices();
    let requests = build_requests(&samples, context_limit, &indices);
    let mut history_indices = indices;
    history_indices.sort_unstable();
    let rows = history_indices.iter().map(|&i| &history[i]).collect();
    let gpus: Vec<_> = devices.iter().map(build_gpu_card).collect();
    (
        DashboardView {
            page: selection.page,
            pages: selection.pages,
            page_size: PAGE_SIZE,
            filter: query.filter,
            banner: build_banner(ready, stats, queue),
            context_limit,
            context_label: context_label(context_limit),
            trends: build_trends(&samples, stats),
            gpu: primary_gpu_card(&gpus),
            gpus,
            queue: build_queue_card(queue, stats),
            cache: build_cache_card(stats, &samples),
            service: build_service_card(stats),
            filter_counts: count_filters(&samples),
            group_count: selection.group_count,
            requests,
        },
        rows,
    )
}

fn group_key(sample: &Sample) -> String {
    match &sample.conversation_id {
        Some(id) => format!("c:{id}"),
        None => format!("r:{}", sample.id),
    }
}

/// Newest matching request first. Requests that share a conversation id stay
/// together, ordered by the newest member. A request with no conversation id
/// is its own group, keyed by the numeric request id.
fn group_matching(samples: &[Sample], matching: &[usize]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for &sample_index in matching {
        let key = group_key(&samples[sample_index]);
        if let Some(&group_index) = index.get(&key) {
            groups[group_index].push(sample_index);
        } else {
            index.insert(key, groups.len());
            groups.push(vec![sample_index]);
        }
    }
    groups
}

fn count_filters(requests: &[Sample]) -> FilterCounts {
    let count = |filter: Filter| requests.iter().filter(|s| filter.matches(s)).count();
    FilterCounts {
        all: requests.len(),
        hits: count(Filter::Hits),
        cold: count(Filter::Cold),
        tools: count(Filter::Tools),
        issues: count(Filter::Issues),
    }
}

fn classify_banner(ready: bool, busy: bool, active: Option<u64>) -> ServiceBanner {
    if !ready {
        return ServiceBanner {
            code: ServiceCode::Recovering,
            icon: "warning",
            tone: Tone::Warning,
            label: "Recovering worker".into(),
        };
    }
    if busy {
        let label = match active {
            Some(id) => format!("Generating #{id}"),
            None => "Generating".into(),
        };
        return ServiceBanner {
            code: ServiceCode::Generating,
            icon: "bolt",
            tone: Tone::Active,
            label,
        };
    }
    ServiceBanner {
        code: ServiceCode::Ready,
        icon: "ok",
        tone: Tone::Healthy,
        label: "Ready".into(),
    }
}

fn classify_outcome(status: &str, exhausted: bool) -> OutcomeBadge {
    match status {
        "ok" if exhausted => OutcomeBadge {
            code: OutcomeCode::CapHit,
            icon: "warning",
            tone: Tone::Warning,
            label: "Cap hit",
        },
        "ok" => OutcomeBadge {
            code: OutcomeCode::Ok,
            icon: "ok",
            tone: Tone::Healthy,
            label: "OK",
        },
        "cancelled" => OutcomeBadge {
            code: OutcomeCode::Cancelled,
            icon: "cancelled",
            tone: Tone::Neutral,
            label: "Cancelled",
        },
        "error" => OutcomeBadge {
            code: OutcomeCode::Error,
            icon: "error",
            tone: Tone::Critical,
            label: "Error",
        },
        _ => OutcomeBadge {
            code: OutcomeCode::Interrupted,
            icon: "warning",
            tone: Tone::Warning,
            label: "Interrupted",
        },
    }
}

fn build_trends(samples: &[Sample], stats: &Value) -> [TrendCard; 4] {
    [
        build_reuse_trend(samples, stats),
        build_first_token_trend(samples),
        build_speed_trend(
            samples,
            ("generation", "gauge", "Generation pace"),
            true,
            Sample::decode_tps,
        ),
        build_speed_trend(
            samples,
            ("prefill", "prefill", "Prefill pace"),
            false,
            Sample::prefill_tps,
        ),
    ]
}

fn build_reuse_trend(samples: &[Sample], stats: &Value) -> TrendCard {
    let series: Vec<(u64, f64, String)> = samples
        .iter()
        .filter_map(|s| {
            let p = s.reuse_pct()?;
            let raw = format!(
                "#{} · {} ({} / {} tok)",
                s.id,
                fmt_pct(p, 1),
                fmt_int(s.cached),
                fmt_int(s.prompt)
            );
            Some((s.id, p, raw))
        })
        .collect();
    let latest = series.last().map(|(_, p, _)| *p);
    let (med, count) = median(series.iter().map(|(_, p, _)| *p));
    let lifetime = pct_clamped(
        u64_at(stats, "cached_tokens_total") as f64,
        u64_at(stats, "prompt_tokens_total") as f64,
    );
    let last_raw = samples
        .last()
        .map(|s| {
            format!(
                "{} / {} tok on #{}",
                fmt_int(s.cached),
                fmt_int(s.prompt),
                s.id
            )
        })
        .unwrap_or_else(|| "No completed prompts".into());
    TrendCard {
        key: "reuse",
        icon: "layers",
        title: "Prompt cache reuse",
        primary: latest.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
        unit_hint: "of latest prompt",
        tone: latest.map_or(Tone::Neutral, reuse_tone),
        delta: latest
            .zip(med)
            .and_then(|(v, m)| delta_points(v - m, None, count, true)),
        summary: lifetime.map_or_else(
            || "Waiting for first prompt".into(),
            |p| format!("{} lifetime token reuse", fmt_pct(p, 1)),
        ),
        raw: last_raw,
        points: series
            .into_iter()
            .map(|(id, p, tooltip)| TrendPoint {
                id,
                height_pct: p.clamp(3.0, 100.0),
                tone: reuse_tone(p),
                tooltip,
            })
            .collect(),
    }
}

fn build_first_token_trend(samples: &[Sample]) -> TrendCard {
    let timed: Vec<(&Sample, f64)> = samples
        .iter()
        .filter_map(|s| Some((s, s.first_token_ms()?)))
        .collect();
    let (med, count) = median(timed.iter().map(|(_, ms)| *ms));
    let (avg, _) = mean(timed.iter().map(|(_, ms)| *ms));
    let max_ms = peak(timed.iter().map(|(_, ms)| *ms)).unwrap_or(1.0);
    let last = timed.last().copied();
    let latest_delta = last
        .zip(med)
        .and_then(|((_, ms), m)| delta(ms, m, count, false));
    let latest_share = last.and_then(|(s, ms)| {
        let total = (s.queue_ms + s.worker_ms) as f64;
        pct_clamped(ms, total.max(ms))
    });
    let tone = latest_delta
        .as_ref()
        .map_or(Tone::Active, |d| sentiment_tone(d.sentiment));
    let summary = match (med, latest_share) {
        (Some(m), Some(sh)) => format!("Median {} · {} of request", fmt_ms(m), fmt_pct(sh, 0)),
        (Some(m), None) => format!("Median {}", fmt_ms(m)),
        _ => "Queue + prefill to 1st token".into(),
    };
    TrendCard {
        key: "ttft",
        icon: "timer",
        title: "First token",
        primary: last.map_or_else(|| "—".into(), |(_, ms)| fmt_ms(ms)),
        unit_hint: "queue + prefill",
        tone,
        delta: latest_delta,
        summary,
        raw: match (last, med, avg) {
            (Some((_, v)), Some(m), Some(a)) => {
                format!(
                    "Latest {} · median {} · mean {}",
                    fmt_ms(v),
                    fmt_ms(m),
                    fmt_ms(a)
                )
            }
            _ => "No first-token samples yet".into(),
        },
        points: timed
            .into_iter()
            .map(|(s, ms)| first_token_point(s.id, ms, med, count, max_ms))
            .collect(),
    }
}

fn first_token_point(id: u64, ms: f64, med: Option<f64>, count: usize, max_ms: f64) -> TrendPoint {
    let d = med.and_then(|m| delta(ms, m, count, false));
    let tone = d
        .as_ref()
        .map_or(Tone::Active, |x| sentiment_tone(x.sentiment));
    let rel = d.map_or_else(String::new, |x| format!(" ({} vs median)", x.text));
    TrendPoint {
        id,
        height_pct: (100.0 * ms / max_ms.max(1.0)).clamp(4.0, 100.0),
        tone,
        tooltip: format!("#{id} · {}{rel}", fmt_ms(ms)),
    }
}

fn build_speed_trend(
    samples: &[Sample],
    (key, icon, title): (&'static str, &'static str, &'static str),
    decode: bool,
    extract: fn(&Sample) -> Option<f64>,
) -> TrendCard {
    let series: Vec<(u64, f64)> = samples
        .iter()
        .filter_map(|s| Some((s.id, extract(s)?)))
        .collect();
    let max_tps = peak(series.iter().map(|(_, v)| *v));
    let (med, count) = median(series.iter().map(|(_, v)| *v));
    let latest = series.last().map(|(_, v)| *v);
    let peak_pct = latest.zip(max_tps).and_then(|(v, m)| pct_clamped(v, m));
    let badge = latest.zip(med).and_then(|(v, m)| delta(v, m, count, true));
    let decimals = usize::from(decode);
    TrendCard {
        key,
        icon,
        title,
        primary: peak_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 0)),
        unit_hint: "of session peak",
        tone: if decode { Tone::Active } else { Tone::Healthy },
        delta: badge,
        summary: match (latest, max_tps) {
            (Some(v), Some(p)) => {
                format!("{} · peak {}", fmt_tps(v, decimals), fmt_tps(p, decimals))
            }
            _ => "Waiting for timed tokens".into(),
        },
        raw: match (latest, med, max_tps) {
            (Some(v), Some(m), Some(p)) => format!(
                "Latest {} · median {} · peak {}",
                fmt_tps(v, decimals),
                fmt_tps(m, decimals),
                fmt_tps(p, decimals)
            ),
            _ => "No throughput samples yet".into(),
        },
        points: series
            .into_iter()
            .map(|(id, v)| {
                let p = (100.0 * v / max_tps.unwrap_or(1.0).max(1e-9)).clamp(0.0, 100.0);
                TrendPoint {
                    id,
                    height_pct: p.max(4.0),
                    tone: if decode { Tone::Active } else { Tone::Healthy },
                    tooltip: format!(
                        "#{id} · {} ({} of peak)",
                        fmt_tps(v, decimals),
                        fmt_pct(p, 0)
                    ),
                }
            })
            .collect(),
    }
}

fn build_gpu_card(gpu: &Value) -> SummaryCard {
    let Some(name) = gpu["name"].as_str() else {
        let note = gpu["error"]
            .as_str()
            .unwrap_or("No GPU telemetry for this backend")
            .to_owned();
        return SummaryCard {
            icon: "cpu",
            title: "GPU saturation".into(),
            badge: Some("Offline".into()),
            tone: Tone::Neutral,
            primary_pct: None,
            primary_display: "—".into(),
            primary_label: "GPU active time",
            primary_raw: note.clone(),
            segments: None,
            metrics: vec![],
            empty_note: Some(note),
        };
    };
    let load = gpu["load"].as_f64().map(|v| v.clamp(0.0, 100.0));
    let metrics = build_gpu_metrics(gpu);
    let tone = metrics
        .iter()
        .map(|m| m.tone)
        .fold(load.map_or(Tone::Neutral, load_tone), worst_tone);
    SummaryCard {
        icon: "cpu",
        title: name.to_owned(),
        badge: gpu["index"].as_u64().map(|index| format!("GPU {index}")),
        tone,
        primary_pct: load,
        primary_display: load.map_or_else(|| "—".into(), |p| fmt_pct(p, 0)),
        primary_label: "GPU active time",
        primary_raw: load.map_or_else(
            || "Utilization unavailable".into(),
            |p| format!("A kernel ran for {p:.0}% of the sample interval. This is not percent of peak compute."),
        ),
        segments: None,
        metrics,
        empty_note: None,
    }
}

#[test]
fn gpu_activity_is_labeled_by_physical_device_not_list_position() {
    let card = build_gpu_card(&serde_json::json!({"index": 3, "name": "RTX", "load": 25}));
    assert_eq!(card.badge.as_deref(), Some("GPU 3"));
    assert_eq!(card.primary_display, "25%");
    assert_eq!(card.primary_label, "GPU active time");
    assert_eq!(card.metrics[0].display, "—");
}

fn build_gpu_metrics(gpu: &Value) -> Vec<BarMetric> {
    let used = gpu["used"].as_f64();
    let total = gpu["total"].as_f64();
    let vram_pct = used.zip(total).and_then(|(u, t)| pct_clamped(u, t));
    let power = gpu["power"].as_f64();
    let limit = gpu["power_limit"].as_f64();
    let power_pct = power.zip(limit).and_then(|(p, l)| pct_clamped(p, l));
    let temp = gpu["temp"].as_f64();
    let temp_pct = temp.and_then(|t| pct_clamped(t, GPU_THERMAL_CEILING_C));
    vec![
        BarMetric {
            icon: "memory",
            label: "VRAM used",
            pct: vram_pct,
            display: vram_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
            tone: vram_pct.map_or(Tone::Neutral, |p| threshold_tone(p, 82.0, 93.0)),
            raw: match (used, total) {
                (Some(u), Some(t)) => format!("{u:.0} / {t:.0} MiB"),
                _ => "Memory unavailable".into(),
            },
        },
        BarMetric {
            icon: "bolt",
            label: "Power budget",
            pct: power_pct,
            display: match (power_pct, power) {
                (Some(p), _) => fmt_pct(p, 0),
                (None, Some(w)) => format!("{w:.0} W"),
                _ => "—".into(),
            },
            tone: power_pct.map_or(Tone::Neutral, |p| threshold_tone(p, 85.0, 96.0)),
            raw: match (power, limit) {
                (Some(w), Some(l)) => format!("{w:.0} / {l:.0} W"),
                (Some(w), None) => format!("{w:.0} W draw (limit N/A)"),
                _ => "Power unavailable".into(),
            },
        },
        BarMetric {
            icon: "thermometer",
            label: "Thermal load",
            pct: temp_pct,
            display: temp_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 0)),
            tone: temp.map_or(Tone::Neutral, |c| threshold_tone(c, 75.0, 85.0)),
            raw: temp.map_or_else(
                || "Temperature unavailable".into(),
                |c| format!("{c:.0} °C of {GPU_THERMAL_CEILING_C:.0} °C ceiling"),
            ),
        },
    ]
}

fn build_queue_card(queue: &Value, stats: &Value) -> SummaryCard {
    let pending = u64_at(queue, "pending");
    let capacity = u64_at(queue, "capacity").max(1);
    let bytes = u64_at(queue, "queued_bytes");
    let mem_limit = u64_at(queue, "memory_limit").max(1);
    let wait_s = u64_at(queue, "oldest_wait_seconds");
    let slot_pct = pct_clamped(pending as f64, capacity as f64).unwrap_or(0.0);
    let mem_pct = pct_clamped(bytes as f64, mem_limit as f64).unwrap_or(0.0);
    let q_ms = u64_at(stats, "queue_ms_total") as f64;
    let w_ms = u64_at(stats, "worker_ms_total") as f64;
    let wait_share = pct_clamped(q_ms, q_ms + w_ms);
    let active_badge = match queue["active"].as_u64() {
        Some(id) => format!("Active #{id}"),
        None => "Worker idle".into(),
    };
    let tone = if slot_pct >= 85.0 || mem_pct >= 85.0 {
        Tone::Critical
    } else if slot_pct >= 50.0 || wait_s >= 15 {
        Tone::Warning
    } else if queue["active"].is_u64() {
        Tone::Active
    } else {
        Tone::Healthy
    };
    SummaryCard {
        icon: "inbox",
        title: "Queue pressure".into(),
        badge: Some(active_badge),
        tone,
        primary_pct: Some(slot_pct),
        primary_display: fmt_pct(slot_pct, if pending > 0 && slot_pct < 10.0 { 1 } else { 0 }),
        primary_label: "Pending slot capacity",
        primary_raw: format!("{} / {} slots queued", fmt_int(pending), fmt_int(capacity)),
        segments: None,
        metrics: vec![
            BarMetric {
                icon: "memory",
                label: "Input buffer",
                pct: Some(mem_pct),
                display: fmt_pct(mem_pct, 1),
                tone: threshold_tone(mem_pct, 60.0, 85.0),
                raw: format!(
                    "{:.2} / {:.0} MiB",
                    bytes as f64 / 1_048_576.0,
                    mem_limit as f64 / 1_048_576.0
                ),
            },
            BarMetric {
                icon: "timer",
                label: "Queue time share",
                pct: Some(wait_share.unwrap_or(0.0)),
                display: wait_share.map_or_else(|| "0%".into(), |p| fmt_pct(p, 1)),
                tone: wait_share.map_or(Tone::Neutral, |p| threshold_tone(p, 25.0, 50.0)),
                raw: format!("{} queued · oldest wait {wait_s} s", fmt_ms(q_ms)),
            },
        ],
        empty_note: None,
    }
}

fn build_cache_card(stats: &Value, samples: &[Sample]) -> SummaryCard {
    let prompt = u64_at(stats, "prompt_tokens_total");
    let cached = u64_at(stats, "cached_tokens_total");
    let hits = u64_at(stats, "prefix_hits_total");
    let finished = u64_at(stats, "finished");
    let reuse = pct_clamped(cached as f64, prompt as f64);
    let hit_rate = pct_clamped(hits as f64, finished as f64);
    let (saved_pct, saved_raw) = estimate_prefill_saved(stats, samples, cached);
    let fresh_pct = reuse.map(|p| (100.0 - p).clamp(0.0, 100.0));
    SummaryCard {
        icon: "layers",
        title: "Prefix cache".into(),
        badge: Some("All time".into()),
        tone: reuse.map_or(Tone::Neutral, reuse_tone),
        primary_pct: reuse,
        primary_display: reuse.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
        primary_label: "Prompt tokens reused",
        primary_raw: format!("{} / {} tokens", fmt_int(cached), fmt_int(prompt)),
        segments: None,
        metrics: vec![
            BarMetric {
                icon: "target",
                label: "Request hit rate",
                pct: hit_rate,
                display: hit_rate.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
                tone: hit_rate.map_or(Tone::Neutral, reuse_tone),
                raw: format!("{} of {} completed jobs", fmt_int(hits), fmt_int(finished)),
            },
            BarMetric {
                icon: "timer",
                label: "Est. prefill saved",
                pct: saved_pct,
                display: saved_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
                tone: saved_pct.map_or(Tone::Neutral, reuse_tone),
                raw: saved_raw,
            },
            BarMetric {
                icon: "prefill",
                label: "Uncached prefill",
                pct: fresh_pct,
                display: fresh_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
                tone: Tone::Neutral,
                raw: format!(
                    "{} new tokens computed",
                    fmt_int(prompt.saturating_sub(cached))
                ),
            },
        ],
        empty_note: None,
    }
}

fn estimate_prefill_saved(stats: &Value, samples: &[Sample], cached: u64) -> (Option<f64>, String) {
    let cold: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.prefill_us > 0 && s.cached == 0 && s.prompt >= 1024)
        .collect();
    let cold_tokens: u64 = cold.iter().map(|s| s.prompt).sum();
    let cold_us: u64 = cold.iter().map(|s| s.prefill_us).sum();
    if cold_tokens == 0 || cold_us == 0 {
        return (None, "Needs >=1,024-token cold sample".into());
    }
    let saved_ms = (cached as f64 * cold_us as f64 / cold_tokens as f64) / 1000.0;
    let actual_prefill_ms = u64_at(stats, "prefill_us_total") as f64 / 1000.0;
    let baseline_ms = if actual_prefill_ms > 0.0 {
        actual_prefill_ms
    } else {
        u64_at(stats, "worker_ms_total") as f64
    };
    let pct = pct_clamped(saved_ms, saved_ms + baseline_ms);
    (pct, format!("Est. {} saved at cold rate", fmt_ms(saved_ms)))
}

fn build_service_card(stats: &Value) -> SummaryCard {
    let ok = u64_at(stats, "succeeded_total");
    let failed = u64_at(stats, "failed_total");
    let cancelled = u64_at(stats, "cancelled");
    let interrupted = u64_at(stats, "interrupted_total");
    let http_4xx = u64_at(stats, "http_4xx_total");
    let restarts = u64_at(stats, "worker_restarts");
    let total = ok + failed + cancelled + interrupted;
    let ok_pct = pct_clamped(ok as f64, total as f64);
    let cancel_pct = pct_clamped((cancelled + interrupted) as f64, total as f64).unwrap_or(0.0);
    let err_pct = pct_clamped(failed as f64, total as f64).unwrap_or(0.0);
    let segments = (total > 0).then(|| [ok_pct.unwrap_or(0.0), cancel_pct, err_pct]);
    let tone = if failed > 0 && err_pct >= 10.0 {
        Tone::Critical
    } else if failed > 0 || restarts > 0 {
        Tone::Warning
    } else if total > 0 {
        Tone::Healthy
    } else {
        Tone::Neutral
    };
    SummaryCard {
        icon: "shield",
        title: "Service & tools".into(),
        badge: Some("All time".into()),
        tone,
        primary_pct: ok_pct,
        primary_display: ok_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
        primary_label: "Request success rate",
        primary_raw: format!(
            "{} ok · {} failed · {} cancelled · {} HTTP 4xx · {restarts} restarts",
            fmt_int(ok),
            fmt_int(failed),
            fmt_int(cancelled),
            fmt_int(http_4xx)
        ),
        segments,
        metrics: build_service_metrics(stats, ok),
        empty_note: None,
    }
}

fn build_service_metrics(stats: &Value, ok: u64) -> Vec<BarMetric> {
    let valid = u64_at(stats, "tool_batches_total");
    let invalid = u64_at(stats, "tool_errors_total");
    let calls = u64_at(stats, "tool_calls_total");
    let retries = u64_at(stats, "corrections_total");
    let valid_pct = pct_clamped(valid as f64, (valid + invalid) as f64);
    let tool_share = pct_clamped(valid as f64, ok as f64);
    let pre_us = u64_at(stats, "prefill_us_total") as f64;
    let dec_us = u64_at(stats, "decode_us_total") as f64;
    let dec_pct = pct_clamped(dec_us, pre_us + dec_us);
    let ttft_count = u64_at(stats, "first_output_ms_count");
    let mean_ttft =
        (ttft_count > 0).then(|| u64_at(stats, "first_output_ms_sum") as f64 / ttft_count as f64);
    vec![
        BarMetric {
            icon: "ok",
            label: "Valid tool batches",
            pct: valid_pct,
            display: valid_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
            tone: valid_pct.map_or(Tone::Neutral, |p| {
                if p >= 99.0 {
                    Tone::Healthy
                } else if p >= 85.0 {
                    Tone::Warning
                } else {
                    Tone::Critical
                }
            }),
            raw: format!("{valid} valid · {invalid} invalid · {calls} calls · {retries} retried"),
        },
        BarMetric {
            icon: "tool",
            label: "Responses with tools",
            pct: tool_share,
            display: tool_share.map_or_else(|| "—".into(), |p| fmt_pct(p, 0)),
            tone: Tone::Active,
            raw: format!("{valid} of {ok} successful responses"),
        },
        BarMetric {
            icon: "split",
            label: "Decode compute share",
            pct: dec_pct,
            display: dec_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 0)),
            tone: Tone::Healthy,
            raw: mean_ttft.map_or_else(
                || "No GPU phase timings yet".into(),
                |m| format!("Mean first output {}", fmt_ms(m)),
            ),
        },
    ]
}

/// Baselines from the whole retained window that each row is compared with.
struct RowBaselines {
    context_limit: Option<u32>,
    max_tokens: u64,
    ttft: (Option<f64>, usize),
    generation: (Option<f64>, usize, Option<f64>),
}

impl RowBaselines {
    fn measure(samples: &[Sample], context_limit: Option<u32>) -> Self {
        let (gen_med, gen_count) = median(samples.iter().filter_map(Sample::decode_tps));
        Self {
            context_limit,
            max_tokens: samples
                .iter()
                .map(|s| s.prompt + s.generated)
                .max()
                .unwrap_or(0),
            ttft: median(samples.iter().filter_map(Sample::first_token_ms)),
            generation: (
                gen_med,
                gen_count,
                peak(samples.iter().filter_map(Sample::decode_tps)),
            ),
        }
    }

    fn build_row(&self, sample: &Sample) -> RequestRowView {
        build_request_row(
            sample,
            self.context_limit,
            self.max_tokens,
            self.ttft,
            self.generation,
        )
    }
}

fn build_requests(
    samples: &[Sample],
    context_limit: Option<u32>,
    indices: &[usize],
) -> Vec<RequestRowView> {
    let baselines = RowBaselines::measure(samples, context_limit);
    indices
        .iter()
        .map(|&i| baselines.build_row(&samples[i]))
        .collect()
}

fn build_request_row(
    s: &Sample,
    context_limit: Option<u32>,
    max_tokens: u64,
    (ttft_med, ttft_count): (Option<f64>, usize),
    (gen_med, gen_count, gen_peak): (Option<f64>, usize, Option<f64>),
) -> RequestRowView {
    let outcome = classify_outcome(&s.status, s.exhausted);
    let reuse_pct = s.reuse_pct();
    let total_tok = s.prompt + s.generated;
    let (context_pct, context_kind) = match context_limit {
        Some(limit) => (pct_clamped(total_tok as f64, limit as f64), "of ctx"),
        None => (pct_clamped(total_tok as f64, max_tokens as f64), "of max"),
    };
    let (queue_pct, prefill_pct, decode_pct, has_timing) = latency_shares(s);
    let first_tok = s.first_token_ms();
    let first_token_delta = first_tok
        .zip(ttft_med)
        .and_then(|(v, m)| delta(v, m, ttft_count, false))
        .filter(|d| d.pct.abs() >= NOTABLE_ROW_DELTA_PCT);
    let gen_tps = s.decode_tps();
    let gen_peak_pct = gen_tps.zip(gen_peak).and_then(|(v, p)| pct_clamped(v, p));
    let gen_delta = gen_tps
        .zip(gen_med)
        .and_then(|(v, m)| delta(v, m, gen_count, true))
        .filter(|d| d.pct.abs() >= NOTABLE_ROW_DELTA_PCT);
    RequestRowView {
        conversation_id: s.conversation_id.clone(),
        id: s.id,
        is_issue: outcome.code != OutcomeCode::Ok,
        outcome,
        is_cache_hit: s.cached > 0,
        has_tools: s.calls > 0,
        reuse_pct,
        reuse_display: reuse_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
        reuse_tone: reuse_pct.map_or(Tone::Neutral, reuse_tone),
        context_pct,
        context_display: context_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 1)),
        context_kind,
        first_token_display: first_tok.map_or_else(|| "—".into(), fmt_ms),
        first_token_ms: first_tok,
        prefill_tps: s.prefill_tps(),
        decode_tps: gen_tps,
        generated: s.generated,
        first_token_delta,
        queue_pct,
        prefill_pct,
        decode_pct,
        has_timing,
        split_label: format_split_label(queue_pct, prefill_pct, decode_pct, has_timing),
        split_tone: if queue_pct >= 30.0 {
            Tone::Warning
        } else {
            Tone::Healthy
        },
        gen_peak_pct,
        gen_display: gen_peak_pct.map_or_else(|| "—".into(), |p| fmt_pct(p, 0)),
        gen_sub: gen_tps.map_or_else(String::new, |v| fmt_tps(v, 0)),
        gen_delta,
        calls: s.calls,
        output_tokens_display: format!("{} tok", fmt_int(s.generated)),
        raw: build_request_raw(s, context_limit),
    }
}

fn latency_shares(s: &Sample) -> (f64, f64, f64, bool) {
    let q_us = (s.queue_ms as f64) * 1000.0;
    let gpu_us = (s.prefill_us + s.decode_us) as f64;
    let w_us = ((s.worker_ms as f64) * 1000.0).max(gpu_us);
    let total_us = q_us + w_us;
    if total_us <= 0.0 {
        return (0.0, 0.0, 0.0, false);
    }
    let q_pct = (100.0 * q_us / total_us).clamp(0.0, 100.0);
    let rem = (100.0 - q_pct).max(0.0);
    if gpu_us > 0.0 {
        let pre_pct = (rem * (s.prefill_us as f64 / gpu_us)).clamp(0.0, rem);
        return (q_pct, pre_pct, (rem - pre_pct).max(0.0), true);
    }
    let first_worker_ms = s.first_ms.unwrap_or(s.queue_ms).saturating_sub(s.queue_ms) as f64;
    let w_ms = (s.worker_ms as f64).max(1.0);
    let pre_pct = (rem * (first_worker_ms / w_ms)).clamp(0.0, rem);
    (q_pct, pre_pct, (rem - pre_pct).max(0.0), true)
}

fn format_split_label(q: f64, pre: f64, dec: f64, has_timing: bool) -> String {
    if !has_timing {
        return "<1 ms total".into();
    }
    if q >= 1.0 {
        format!(
            "{} q · {} pre · {} gen",
            fmt_pct(q, 0),
            fmt_pct(pre, 0),
            fmt_pct(dec, 0)
        )
    } else {
        format!("{} prefill · {} gen", fmt_pct(pre, 0), fmt_pct(dec, 0))
    }
}

fn build_request_raw(s: &Sample, context_limit: Option<u32>) -> RequestRawView {
    let uncached = s.prompt.saturating_sub(s.cached);
    let ctx = context_limit.map_or_else(String::new, |c| format!(" (max {})", fmt_int(c as u64)));
    let tokens = format!(
        "Input {} · Reused {} · New {} · Output {}{ctx}",
        fmt_int(s.prompt),
        fmt_int(s.cached),
        fmt_int(uncached),
        fmt_int(s.generated)
    );
    let first_tok = s.first_token_ms().map_or_else(|| "—".into(), fmt_ms);
    let first_out = s.first_ms.map_or_else(|| "—".into(), |v| fmt_ms(v as f64));
    let timings = format!(
        "Queued {} · First token {first_tok} · First output {first_out} · Decode {} · Total {}",
        fmt_ms(s.queue_ms as f64),
        fmt_ms(s.decode_us as f64 / 1000.0),
        fmt_ms((s.queue_ms + s.worker_ms) as f64)
    );
    let pre_tps = s
        .prefill_tps()
        .map_or_else(|| "—".into(), |v| fmt_tps(v, 0));
    let dec_tps = s.decode_tps().map_or_else(|| "—".into(), |v| fmt_tps(v, 1));
    let throughput = format!(
        "Prefill {pre_tps} · Generation {dec_tps} · Tool calls {}",
        s.calls
    );
    RequestRawView {
        tokens,
        timings,
        throughput,
    }
}

fn pct_clamped(part: f64, whole: f64) -> Option<f64> {
    (whole > 0.0 && part.is_finite() && whole.is_finite())
        .then(|| (100.0 * part / whole).clamp(0.0, 100.0))
}

fn delta(value: f64, baseline: f64, count: usize, higher_is_better: bool) -> Option<DeltaBadge> {
    if count < 2 || baseline <= 0.0 || !value.is_finite() || !baseline.is_finite() {
        return None;
    }
    let ratio = value / baseline;
    delta_points(100.0 * (ratio - 1.0), Some(ratio), count, higher_is_better)
}

fn delta_points(
    pct: f64,
    ratio: Option<f64>,
    count: usize,
    higher_is_better: bool,
) -> Option<DeltaBadge> {
    if count < 2 || !pct.is_finite() {
        return None;
    }
    let direction = if pct > 0.5 {
        Direction::Up
    } else if pct < -0.5 {
        Direction::Down
    } else {
        Direction::Flat
    };
    let sentiment = match direction {
        Direction::Flat => Sentiment::Neutral,
        Direction::Up if higher_is_better => Sentiment::Positive,
        Direction::Down if !higher_is_better => Sentiment::Positive,
        _ => Sentiment::Negative,
    };
    let text = match (direction, ratio) {
        (Direction::Flat, _) => "0%".into(),
        (Direction::Up, Some(r)) if pct >= 200.0 => {
            if r >= 10.0 {
                format!("{r:.0}×")
            } else {
                format!("{r:.1}×")
            }
        }
        (Direction::Up, _) => format!("+{}", fmt_pct(pct, 0)),
        (Direction::Down, _) => fmt_pct(pct, 0),
    };
    Some(DeltaBadge {
        pct,
        direction,
        sentiment,
        text,
    })
}

fn median(values: impl Iterator<Item = f64>) -> (Option<f64>, usize) {
    let mut vals: Vec<f64> = values.filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return (None, 0);
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    let med = if vals.len().is_multiple_of(2) {
        (vals[mid - 1] + vals[mid]) / 2.0
    } else {
        vals[mid]
    };
    (Some(med), vals.len())
}

fn mean(values: impl Iterator<Item = f64>) -> (Option<f64>, usize) {
    let mut sum = 0.0;
    let mut count = 0usize;
    for v in values {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    ((count > 0).then(|| sum / count as f64), count)
}

fn peak(values: impl Iterator<Item = f64>) -> Option<f64> {
    values.filter(|v| v.is_finite()).reduce(f64::max)
}

fn reuse_tone(pct: f64) -> Tone {
    if pct >= 70.0 {
        Tone::Healthy
    } else if pct > 0.0 {
        Tone::Active
    } else {
        Tone::Neutral
    }
}

fn load_tone(pct: f64) -> Tone {
    if pct >= 95.0 {
        Tone::Warning
    } else if pct >= 5.0 {
        Tone::Active
    } else {
        Tone::Healthy
    }
}

fn threshold_tone(value: f64, warn: f64, crit: f64) -> Tone {
    if value >= crit {
        Tone::Critical
    } else if value >= warn {
        Tone::Warning
    } else {
        Tone::Healthy
    }
}

fn sentiment_tone(sentiment: Sentiment) -> Tone {
    match sentiment {
        Sentiment::Positive => Tone::Healthy,
        Sentiment::Negative => Tone::Warning,
        Sentiment::Neutral => Tone::Neutral,
    }
}

fn worst_tone(a: Tone, b: Tone) -> Tone {
    let rank = |t: Tone| match t {
        Tone::Critical => 4,
        Tone::Warning => 3,
        Tone::Active => 2,
        Tone::Healthy => 1,
        Tone::Neutral => 0,
    };
    if rank(b) > rank(a) { b } else { a }
}

fn u64_at(value: &Value, key: &str) -> u64 {
    value[key].as_u64().unwrap_or(0)
}

fn fmt_pct(pct: f64, decimals: usize) -> String {
    if decimals == 0 || (pct - pct.round()).abs() < 0.05 {
        format!("{:.0}%", pct)
    } else {
        format!("{pct:.decimals$}%")
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms <= 0.0 {
        "0 ms".into()
    } else if ms < 1.0 {
        "<1 ms".into()
    } else if ms >= 1000.0 {
        format!("{:.2} s", ms / 1000.0)
    } else {
        format!("{ms:.0} ms")
    }
}

fn fmt_tps(tps: f64, decimals: usize) -> String {
    if tps >= 1000.0 {
        format!("{} tok/s", fmt_int(tps.round() as u64))
    } else {
        format!("{tps:.decimals$} tok/s")
    }
}

fn fmt_int(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (idx, ch) in digits.chars().enumerate() {
        if idx > 0 && (digits.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}
