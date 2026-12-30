//! Compact views that carry only what one dashboard page draws.

use super::*;
use crate::telemetry::Telemetry;
use std::collections::HashSet;

/// The sparkline is 300 units wide with 5 units per bar; older bars fall outside it.
const VISIBLE_TREND_POINTS: usize = 60;
const DEFAULT_MEMBERS: usize = 25;
const MAX_MEMBERS: usize = 1000;

#[derive(Default, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Scope {
    /// The complete response that scripts rely on.
    #[default]
    Full,
    /// Header status and navigation counts only.
    Chrome,
    Health,
    Requests,
}

impl Scope {
    pub fn needs_gpu(self) -> bool {
        matches!(self, Self::Full | Self::Health)
    }
}

/// Which conversation groups are open and how many of their requests to send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expansion {
    conversations: HashSet<String>,
    members: usize,
}

impl Default for Expansion {
    fn default() -> Self {
        Self {
            conversations: HashSet::new(),
            members: DEFAULT_MEMBERS,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct InvalidMemberLimit(String);

impl std::fmt::Display for InvalidMemberLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "members must be a whole number from 1 to {MAX_MEMBERS}, got {:?}",
            self.0
        )
    }
}

impl Expansion {
    /// Reads repeated `expand` parameters, which a plain struct cannot hold.
    pub fn from_pairs(pairs: Vec<(String, String)>) -> Result<Self, InvalidMemberLimit> {
        let mut expansion = Self::default();
        for (name, value) in pairs {
            match name.as_str() {
                "expand" => {
                    expansion.conversations.insert(value);
                }
                "members" => expansion.members = parse_member_limit(value)?,
                _ => {}
            }
        }
        Ok(expansion)
    }

    fn limit_for(&self, conversation: Option<&str>) -> usize {
        match conversation {
            Some(id) if self.conversations.contains(id) => self.members,
            _ => 0,
        }
    }
}

fn parse_member_limit(value: String) -> Result<usize, InvalidMemberLimit> {
    match value.parse::<usize>() {
        Ok(limit) if (1..=MAX_MEMBERS).contains(&limit) => Ok(limit),
        _ => Err(InvalidMemberLimit(value)),
    }
}

#[derive(Serialize)]
pub struct ScopedSnapshot<'a> {
    model: &'a str,
    engine: &'a Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anchors: Option<&'a Option<Value>>,
    view: ScopedView<'a>,
}

#[derive(Serialize)]
struct ScopedView<'a> {
    banner: ServiceBanner,
    context_label: Option<String>,
    filter_counts: FilterCounts,
    #[serde(flatten)]
    body: ScopeBody<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum ScopeBody<'a> {
    Chrome {},
    Health(Box<HealthBody>),
    Requests(RequestsBody<'a>),
}

#[derive(Serialize)]
struct HealthBody {
    trends: [TrendCard; 4],
    gpu: SummaryCard,
    gpus: Vec<SummaryCard>,
    queue: SummaryCard,
    cache: SummaryCard,
    service: SummaryCard,
}

#[derive(Serialize)]
struct RequestsBody<'a> {
    filter: Filter,
    page: usize,
    pages: usize,
    page_size: usize,
    group_count: usize,
    pending_id: Option<u64>,
    groups: Vec<GroupView<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum GroupView<'a> {
    Single {
        request: Box<DetailRow<'a>>,
    },
    Group {
        conversation_id: String,
        latest_id: u64,
        count: usize,
        issues: usize,
        outcome: OutcomeBadge,
        summary: GroupSummary,
        members: Vec<DetailRow<'a>>,
    },
}

#[derive(Serialize)]
struct DetailRow<'a> {
    #[serde(flatten)]
    row: RequestRowView,
    reasoning: &'a Value,
    queued_at_s: &'a Value,
}

#[derive(Serialize, Debug)]
struct GroupSummary {
    reuse_pct: Option<f64>,
    context_pct: Option<f64>,
    context_kind: &'static str,
    first_token_ms: Option<f64>,
    prefill_tps: Option<f64>,
    decode_tps: Option<f64>,
    queue_pct: f64,
    prefill_pct: f64,
    decode_pct: f64,
    generated: u64,
    has_timing: bool,
}

/// Builds the compact snapshot for `query.scope()`.
pub fn build<'a>(
    telemetry: &'a Telemetry,
    devices: &[Value],
    query: &PageQuery,
    expansion: &Expansion,
) -> ScopedSnapshot<'a> {
    let samples = parse_samples(&telemetry.history);
    let (body, anchors) = match query.scope {
        Scope::Chrome => (ScopeBody::Chrome {}, None),
        Scope::Requests => (
            ScopeBody::Requests(build_requests_body(telemetry, &samples, query, expansion)),
            None,
        ),
        Scope::Health | Scope::Full => (
            ScopeBody::Health(Box::new(build_health_body(telemetry, &samples, devices))),
            Some(&telemetry.anchors),
        ),
    };
    ScopedSnapshot {
        model: &telemetry.model,
        engine: &telemetry.engine,
        anchors,
        view: ScopedView {
            banner: build_banner(telemetry.ready, &telemetry.stats, &telemetry.queue),
            context_label: context_label(telemetry.context_limit),
            filter_counts: count_filters(&samples),
            body,
        },
    }
}

fn build_health_body(telemetry: &Telemetry, samples: &[Sample], devices: &[Value]) -> HealthBody {
    let mut trends = build_trends(samples, &telemetry.stats);
    for card in &mut trends {
        let hidden = card.points.len().saturating_sub(VISIBLE_TREND_POINTS);
        card.points.drain(..hidden);
    }
    let gpus: Vec<_> = devices.iter().map(build_gpu_card).collect();
    HealthBody {
        trends,
        gpu: primary_gpu_card(&gpus),
        gpus,
        queue: build_queue_card(&telemetry.queue, &telemetry.stats),
        cache: build_cache_card(&telemetry.stats, samples),
        service: build_service_card(&telemetry.stats),
    }
}

struct RowSource<'a, 's> {
    history: &'a VecDeque<Value>,
    samples: &'s [Sample],
    baselines: RowBaselines,
}

impl<'a> RowSource<'a, '_> {
    fn detail(&self, index: usize) -> DetailRow<'a> {
        let record = &self.history[index];
        DetailRow {
            row: self.baselines.build_row(&self.samples[index]),
            reasoning: &record["reasoning"],
            queued_at_s: &record["queued_at_s"],
        }
    }
}

fn build_requests_body<'a>(
    telemetry: &'a Telemetry,
    samples: &[Sample],
    query: &PageQuery,
    expansion: &Expansion,
) -> RequestsBody<'a> {
    let selection = RequestPage::select(samples, query);
    let source = RowSource {
        history: &telemetry.history,
        samples,
        baselines: RowBaselines::measure(samples, telemetry.context_limit),
    };
    RequestsBody {
        filter: query.filter,
        page: selection.page,
        pages: selection.pages,
        page_size: PAGE_SIZE,
        group_count: selection.group_count,
        pending_id: find_pending(&telemetry.queue, samples, query.filter, &selection),
        groups: selection
            .groups
            .iter()
            .map(|group| build_group(&source, group, expansion))
            .collect(),
    }
}

fn find_pending(
    queue: &Value,
    samples: &[Sample],
    filter: Filter,
    selection: &RequestPage,
) -> Option<u64> {
    if filter != Filter::All || selection.page != 1 {
        return None;
    }
    let active = queue["active"].as_u64()?;
    let finished = selection
        .groups
        .iter()
        .flatten()
        .any(|&i| samples[i].id == active);
    (!finished).then_some(active)
}

fn build_group<'a>(source: &RowSource<'a, '_>, group: &[usize], expansion: &Expansion) -> GroupView<'a> {
    if let [only] = group {
        return GroupView::Single {
            request: Box::new(source.detail(*only)),
        };
    }
    let latest = &source.samples[group[0]];
    let conversation = latest.conversation_id.as_deref();
    let members: Vec<&Sample> = group.iter().map(|&i| &source.samples[i]).collect();
    GroupView::Group {
        conversation_id: conversation.unwrap_or_default().to_owned(),
        latest_id: latest.id,
        count: group.len(),
        issues: members
            .iter()
            .filter(|s| classify_outcome(&s.status, s.exhausted).code != OutcomeCode::Ok)
            .count(),
        outcome: classify_outcome(&latest.status, latest.exhausted),
        summary: summarize(&members, &source.baselines),
        members: group
            .iter()
            .take(expansion.limit_for(conversation))
            .map(|&i| source.detail(i))
            .collect(),
    }
}

fn average<T: Copy>(values: &[T], read: impl Fn(T) -> Option<f64>) -> Option<f64> {
    mean(values.iter().filter_map(|&v| read(v))).0
}

fn summarize(members: &[&Sample], baselines: &RowBaselines) -> GroupSummary {
    let (whole, context_kind) = match baselines.context_limit {
        Some(limit) => (f64::from(limit), "of ctx"),
        None => (baselines.max_tokens as f64, "of max"),
    };
    let shares: Vec<_> = members.iter().map(|s| latency_shares(s)).collect();
    GroupSummary {
        reuse_pct: average(members, Sample::reuse_pct),
        context_pct: average(members, |s| {
            pct_clamped((s.prompt + s.generated) as f64, whole)
        }),
        context_kind,
        first_token_ms: average(members, Sample::first_token_ms),
        prefill_tps: average(members, Sample::prefill_tps),
        decode_tps: average(members, Sample::decode_tps),
        queue_pct: average(&shares, |s| Some(s.0)).unwrap_or(0.0),
        prefill_pct: average(&shares, |s| Some(s.1)).unwrap_or(0.0),
        decode_pct: average(&shares, |s| Some(s.2)).unwrap_or(0.0),
        generated: members.iter().map(|s| s.generated).sum(),
        has_timing: shares.iter().any(|s| s.3),
    }
}

#[cfg(test)]
mod tests;
