use serde::Serialize;
use std::collections::VecDeque;

pub(super) const KEYS: usize = 48 * 512;
// Limit retained route counters to 12 MiB, independent of queue traffic.
const MAX_SESSIONS: usize = 64;

#[derive(Default)]
pub(super) struct Sessions(VecDeque<(String, Histogram)>);

struct Histogram {
    replies: u64,
    counts: Vec<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Coverage {
    pub conversation: bool,
    pub replies: u64,
    pub distinct: usize,
    pub catalog: usize,
    pub picks: u64,
    pub groups: [Group; 3],
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Group {
    pub percent: usize,
    pub specialists: usize,
    pub picks: u64,
}

impl Sessions {
    pub(super) fn observe(&mut self, conversation: Option<&str>, picks: &[u64]) -> Coverage {
        // Missing conversation IDs must never merge unrelated users' histories.
        let mut heat = conversation
            .and_then(|id| self.0.iter().position(|(key, _)| key == id))
            .and_then(|index| self.0.remove(index))
            .map(|(_, heat)| heat)
            .unwrap_or_else(|| Histogram {
                replies: 0,
                counts: vec![0; KEYS],
            });
        heat.replies += 1;
        for (total, count) in heat.counts.iter_mut().zip(picks) {
            *total += count;
        }
        let coverage = heat.coverage(conversation.is_some());
        if let Some(id) = conversation {
            if self.0.len() == MAX_SESSIONS {
                self.0.pop_front();
            }
            self.0.push_back((id.to_owned(), heat));
        }
        coverage
    }
}

impl Histogram {
    fn coverage(&self, conversation: bool) -> Coverage {
        let mut ranked = self.counts.clone();
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        Coverage {
            conversation,
            replies: self.replies,
            distinct: ranked.partition_point(|&count| count != 0),
            catalog: KEYS,
            picks: ranked.iter().sum(),
            groups: [10, 25, 50].map(|percent| {
                let specialists = (KEYS * percent).div_ceil(100);
                Group {
                    percent,
                    specialists,
                    picks: ranked[..specialists].iter().sum(),
                }
            }),
        }
    }
}
