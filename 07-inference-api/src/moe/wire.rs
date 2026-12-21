//! MOE1 is a negotiated trailer after EOS or the client's zero grant.
//! The original Q4W4, Q4D3 and Q4S3 token frames are unchanged.
use super::{Card, Pass, heat::KEYS};
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt};

pub(crate) const CAPABILITY: u32 = 1 << 31;
const CARD_BYTES: usize = 10 * 8;
const PAYLOAD_BYTES: usize = 4 * CARD_BYTES + KEYS * 4;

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
