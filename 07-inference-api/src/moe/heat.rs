use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

pub(super) const KEYS: usize = 48 * 512;
// Limit retained route counters to 12 MiB, independent of queue traffic.
const MAX_SESSIONS: usize = 64;

#[derive(Default)]
pub(super) struct Sessions(VecDeque<(String, Histogram)>);

struct Histogram {
    replies: u64,
    counts: Vec<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Coverage {
    pub conversation: bool,
    pub replies: u64,
    pub distinct: usize,
    pub catalog: usize,
    pub picks: u64,
    pub groups: [Group; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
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

    pub(super) fn records(&self) -> Vec<SessionRecord> {
        self.0
            .iter()
            .map(|(id, heat)| SessionRecord {
                id: id.clone(),
                replies: heat.replies,
                picks: nonzero_picks(&heat.counts),
            })
            .collect()
    }

    pub(super) fn restore(records: Vec<SessionRecord>) -> Result<Self, AccountError> {
        if records.len() > MAX_SESSIONS {
            return Err(AccountError::TooManySessions(records.len()));
        }
        let mut seen = HashSet::new();
        let mut sessions = VecDeque::new();
        for record in records {
            if !seen.insert(record.id.clone()) {
                return Err(AccountError::DuplicateSession(record.id));
            }
            if record.replies == 0 {
                return Err(AccountError::SessionWithoutReplies(record.id));
            }
            let counts = counts_from_picks(&record)?;
            sessions.push_back((
                record.id,
                Histogram {
                    replies: record.replies,
                    counts,
                },
            ));
        }
        Ok(Self(sessions))
    }
}

fn nonzero_picks(counts: &[u64]) -> Vec<(u32, u64)> {
    counts
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
        .map(|(index, count)| (index as u32, *count))
        .collect()
}

fn counts_from_picks(record: &SessionRecord) -> Result<Vec<u64>, AccountError> {
    let mut counts = vec![0; KEYS];
    for &(index, count) in &record.picks {
        let index = index as usize;
        if index >= KEYS {
            return Err(AccountError::SpecialistOutOfRange {
                session: record.id.clone(),
                index,
            });
        }
        if count == 0 {
            return Err(AccountError::EmptyPick {
                session: record.id.clone(),
                index,
            });
        }
        if counts[index] != 0 {
            return Err(AccountError::DuplicateSpecialist {
                session: record.id.clone(),
                index,
            });
        }
        counts[index] = count;
    }
    Ok(counts)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SessionRecord {
    pub id: String,
    pub replies: u64,
    pub picks: Vec<(u32, u64)>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AccountError {
    TooManySessions(usize),
    DuplicateSession(String),
    SpecialistOutOfRange { session: String, index: usize },
    DuplicateSpecialist { session: String, index: usize },
    EmptyPick { session: String, index: usize },
    SessionWithoutReplies(String),
}

impl std::fmt::Display for AccountError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooManySessions(count) => {
                write!(f, "model account has {count} sessions; limit is {MAX_SESSIONS}")
            }
            Self::DuplicateSession(id) => write!(f, "session {id} is listed more than once"),
            Self::SpecialistOutOfRange { session, index } => write!(
                f,
                "session {session} names specialist {index}, outside the catalog of {KEYS}"
            ),
            Self::DuplicateSpecialist { session, index } => {
                write!(f, "session {session} lists specialist {index} more than once")
            }
            Self::EmptyPick { session, index } => {
                write!(f, "session {session} lists specialist {index} with no picks")
            }
            Self::SessionWithoutReplies(id) => write!(f, "session {id} has no replies"),
        }
    }
}

impl std::error::Error for AccountError {}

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
