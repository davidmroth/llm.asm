mod heat;
pub(crate) mod journal;
#[cfg(test)]
mod tests;
mod wire;

#[cfg(test)]
pub(crate) use wire::measured_trailer;

use axum::{
    Json,
    extract::State,
    http::header,
    response::{Html, IntoResponse},
};
use heat::{AccountError, Coverage, SessionRecord, Sessions};
use serde::{Deserialize, Serialize};

pub(crate) use wire::{CAPABILITY, read_pass};

pub(crate) async fn page() -> Html<&'static str> {
    Html(include_str!("page.html"))
}

pub(crate) async fn data(State(app): State<crate::App>) -> impl IntoResponse {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(app.queue.latest_moe()),
    )
}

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
    incomplete: bool,
}

impl Reply {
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
