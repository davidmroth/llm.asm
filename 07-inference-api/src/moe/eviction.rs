use super::heat::KEYS;
use serde::{Deserialize, Serialize};

const EXPERTS_PER_LAYER: usize = 512;
const TOP_CHURN_LIMIT: usize = 10;

/// Per-expert eviction churn entry ranked for the dashboard.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ExpertEviction {
    pub key: usize,
    pub layer: usize,
    pub expert: usize,
    pub evictions: u64,
}

/// Summary of VRAM evictions recorded during a measured reply.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct EvictionChurn {
    pub total: u64,
    pub distinct: usize,
    pub max_per_expert: u64,
    pub top_experts: Vec<ExpertEviction>,
}

impl EvictionChurn {
    /// Summarizes per-key eviction counts across the 48 x 512 expert catalog.
    pub(super) fn from_counts(counts: &[u64]) -> Self {
        let mut total = 0_u64;
        let mut distinct = 0_usize;
        let mut max_per_expert = 0_u64;
        let mut active: Vec<(usize, u64)> = Vec::new();
        for (key, &count) in counts.iter().take(KEYS).enumerate() {
            if count == 0 {
                continue;
            }
            total = total.saturating_add(count);
            distinct += 1;
            if count > max_per_expert {
                max_per_expert = count;
            }
            active.push((key, count));
        }
        active.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        active.truncate(TOP_CHURN_LIMIT);
        let top_experts = active
            .into_iter()
            .map(|(key, evictions)| ExpertEviction {
                key,
                layer: key / EXPERTS_PER_LAYER,
                expert: key % EXPERTS_PER_LAYER,
                evictions,
            })
            .collect();
        Self {
            total,
            distinct,
            max_per_expert,
            top_experts,
        }
    }
}
