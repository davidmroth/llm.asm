//! MOE1 is a negotiated trailer after EOS or the client's zero grant.
//! The original Q4W4, Q4D3 and Q4S3 token frames are unchanged.
use super::{Card, Pass, heat::KEYS};
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt};

pub(crate) const CAPABILITY: u32 = 1 << 31;
pub(crate) const EVICT_CAPABILITY: u32 = 1 << 30;
const CARD_BYTES: usize = 10 * 8;
const PAYLOAD_BYTES: usize = 4 * CARD_BYTES + KEYS * 4;
const EVICT_PAYLOAD_BYTES: usize = KEYS * 4;

pub(crate) async fn read_pass(stream: &mut (impl AsyncRead + Unpin)) -> io::Result<Option<Pass>> {
    let mut magic = [0; 4];
    stream.read_exact(&mut magic).await?;
    if &magic != b"MOE1" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected MOE1 trailer",
        ));
    }
    match stream.read_u32_le().await? as usize {
        0 => return Ok(None),
        PAYLOAD_BYTES => {}
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid MOE1 size",
            ));
        }
    }
    let mut payload = vec![0; PAYLOAD_BYTES];
    stream.read_exact(&mut payload).await?;
    let (records, counts) = payload.split_at(4 * CARD_BYTES);
    let cards = std::array::from_fn(|index| decode_card(&records[index * CARD_BYTES..]));
    let histogram: Vec<_> = counts
        .chunks_exact(4)
        .map(|word| u64::from(u32::from_le_bytes(word.try_into().unwrap())))
        .collect();
    if !valid(&cards, &histogram) {
        // A complete but inconsistent measurement must not lose the reply.
        eprintln!("discarding inconsistent MOE1 accounting");
        return Ok(None);
    }
    Ok(Some(Pass { cards, histogram }))
}

/// Reads an optional EVC1 per-expert eviction churn trailer following MOE1.
pub(crate) async fn read_evictions(
    stream: &mut (impl AsyncRead + Unpin),
) -> io::Result<Option<Vec<u64>>> {
    let mut magic = [0; 4];
    stream.read_exact(&mut magic).await?;
    if &magic != b"EVC1" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected EVC1 trailer",
        ));
    }
    match stream.read_u32_le().await? as usize {
        0 => return Ok(None),
        EVICT_PAYLOAD_BYTES => {}
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid EVC1 size",
            ));
        }
    }
    let mut payload = vec![0; EVICT_PAYLOAD_BYTES];
    stream.read_exact(&mut payload).await?;
    let counts = payload
        .chunks_exact(4)
        .map(|word| u64::from(u32::from_le_bytes(word.try_into().unwrap())))
        .collect();
    Ok(Some(counts))
}

#[cfg(test)]
pub(crate) fn measured_evictions_trailer(entries: &[(usize, u32)]) -> Vec<u8> {
    let mut counts = vec![0_u32; KEYS];
    for &(key, count) in entries {
        counts[key] = count;
    }
    let mut bytes = b"EVC1".to_vec();
    bytes.extend((EVICT_PAYLOAD_BYTES as u32).to_le_bytes());
    bytes.extend(counts.into_iter().flat_map(u32::to_le_bytes));
    bytes
}

fn decode_card(record: &[u8]) -> Card {
    let word = |i: usize| u64::from_le_bytes(record[i * 8..][..8].try_into().unwrap());
    Card {
        stages: std::array::from_fn(word),
        picks: word(5),
        cached_picks: word(6),
        uploads: word(7),
        bytes: word(8),
        faults: word(9),
    }
}

#[cfg(test)]
pub(crate) fn measured_trailer() -> Vec<u8> {
    let records: [[u64; 10]; 4] = [
        [4, 4, 20, 3, 2, 1000, 700, 10, 40960, 2],
        [3, 4, 22, 3, 2, 1000, 800, 20, 81920, 1],
        [0, 1, 2, 8, 8, 1000, 900, 5, 20480, 0],
        [0, 1, 1, 8, 4, 1000, 600, 5, 20480, 0],
    ];
    let mut bytes = b"MOE1".to_vec();
    bytes.extend(98624_u32.to_le_bytes());
    bytes.extend(records.into_iter().flatten().flat_map(u64::to_le_bytes));
    for index in 0..KEYS {
        let count: u32 = match index {
            0..1000 => 2,
            12288..13288 => 2,
            _ => 0,
        };
        bytes.extend(count.to_le_bytes());
    }
    bytes
}

fn valid(cards: &[Card; 4], histogram: &[u64]) -> bool {
    let bounded = cards.iter().all(|card| {
        card.cached_picks <= card.picks
            && card.uploads <= card.picks
            && card.faults <= u32::MAX.into()
            && card.bytes <= u64::MAX / 8
            && card.stages.iter().all(|&ns| ns <= u64::MAX / 40)
    });
    bounded
        && cards
            .iter()
            .try_fold(0_u64, |sum, card| sum.checked_add(card.picks))
            == Some(histogram.iter().sum())
}
