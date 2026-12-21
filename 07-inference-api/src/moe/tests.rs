use super::{Reply, Reports, heat::KEYS, read_pass};
use std::io::ErrorKind;

// Independent worker fixture, ordered as read 0/1, write 0/1.
fn trailer() -> Vec<u8> {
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

async fn measured() -> Reply {
    let mut reply = Reply::default();
    reply.include(read_pass(&mut trailer().as_slice()).await.unwrap());
    reply
}

#[tokio::test]
async fn known_pass_sums_each_stage_and_selects_largest_across_both_cards() {
    let mut reports = Reports::default();
    reports.publish(5, None, measured().await);
    let view = reports.latest.unwrap();
    assert_eq!(view.combined.stages, [7, 10, 45, 22, 16]);
    assert_eq!(view.total_ns, 100);
    assert_eq!(view.largest, Some(2));
    assert_eq!(view.reading[1].faults, 1);
    assert_eq!(view.writing[0].cached_picks, 900);
    assert_eq!(view.heat.distinct, 2000);
    assert_eq!(view.heat.picks, 4000);
}

#[tokio::test]
async fn correction_counts_as_part_of_one_reply() {
    let mut reports = Reports::default();
    let mut reply = measured().await;
    reply.include(read_pass(&mut trailer().as_slice()).await.unwrap());
    reports.publish(6, Some("a"), reply);
    let view = reports.latest.unwrap();
    assert_eq!(view.total_ns, 200);
    assert_eq!(view.heat.picks, 8000);
    assert_eq!(view.heat.replies, 1);
}

#[tokio::test]
async fn session_ranks_the_whole_catalog_including_dormant_specialists() {
    let mut reports = Reports::default();
    let mut reply = measured().await;
    let pass = reply.pass.as_mut().unwrap();
    pass.histogram.fill(1);
    pass.histogram[KEYS - 1] = 501;
    for card in &mut pass.cards {
        card.picks = (KEYS as u64 + 500) / 4;
    }
    reports.publish(1, Some("a"), reply);
    let heat = reports.latest.unwrap().heat;
    assert_eq!(heat.groups.map(|group| group.picks), [2958, 6644, 12788]);
}

#[tokio::test]
async fn interleaved_conversations_and_anonymous_replies_are_isolated() {
    let mut reports = Reports::default();
    for (id, expected) in [
        (Some("a"), 1),
        (Some("b"), 1),
        (None, 1),
        (None, 1),
        (Some("a"), 2),
    ] {
        reports.publish(1, id, measured().await);
        let heat = &reports.latest.as_ref().unwrap().heat;
        assert_eq!(heat.replies, expected);
        assert_eq!(heat.picks, expected * 4000);
    }
}

#[tokio::test]
async fn unavailable_trailer_does_not_leave_stale_values_or_consume_next_prompt() {
    let mut reports = Reports::default();
    reports.publish(1, None, measured().await);
    let mut stream = &b"MOE1\0\0\0\0next"[..];
    let mut reply = Reply::default();
    reply.include(read_pass(&mut stream).await.unwrap());
    reports.publish(2, None, reply);
    assert!(reports.latest.is_none());
    assert_eq!(stream, b"next");
}

#[tokio::test]
async fn cancelled_pass_can_be_drained_without_publishing_it() {
    let mut bytes = trailer();
    bytes.extend(123_u32.to_le_bytes());
    let mut stream = bytes.as_slice();
    assert!(read_pass(&mut stream).await.unwrap().is_some());
    assert_eq!(stream, 123_u32.to_le_bytes());
}

#[tokio::test]
async fn rejects_unknown_version_without_guessing_a_layout() {
    let error = read_pass(&mut &b"MOE2"[..]).await.err().unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(error.to_string(), "expected MOE1 trailer");
}

#[tokio::test]
async fn rejects_unknown_size_before_allocating() {
    let error = read_pass(&mut &b"MOE1\xff\xff\xff\xff"[..])
        .await
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(error.to_string(), "invalid MOE1 size");
}

#[tokio::test]
async fn inconsistent_histogram_drops_only_the_measurement() {
    let mut bytes = trailer();
    *bytes.last_mut().unwrap() = 1;
    assert!(read_pass(&mut bytes.as_slice()).await.unwrap().is_none());
}
