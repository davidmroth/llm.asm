use super::{
    Reply, Reports, heat::AccountError, heat::KEYS, read_evictions, read_pass,
    wire::measured_evictions_trailer,
};
use std::io::ErrorKind;

fn trailer() -> Vec<u8> {
    super::measured_trailer()
}

async fn measured() -> Reply {
    let mut reply = Reply::default();
    reply.include(read_pass(&mut trailer().as_slice()).await.unwrap());
    reply
}

#[tokio::test]
async fn request_history_counts_both_read_cards_and_excludes_decode() {
    let mut reply = measured().await;
    let reading = reply.prefill_account().unwrap();
    assert_eq!(reading.stages, [7, 8, 42, 6, 4]);
    assert_eq!((reading.picks, reading.cached_picks), (2000, 1500));
    assert_eq!(
        (reading.uploads, reading.bytes, reading.faults),
        (30, 122880, 3)
    );
    reply.include(read_pass(&mut trailer().as_slice()).await.unwrap());
    assert_eq!(reply.prefill_account().unwrap().uploads, 60);
}

#[tokio::test]
async fn missing_pass_does_not_report_partial_prefill_measurements() {
    let mut reply = measured().await;
    reply.include(None);
    assert!(reply.prefill_account().is_none());
}

#[tokio::test]
async fn request_history_keeps_decode_counters_for_each_card() {
    let [first, second] = measured().await.decode_account().unwrap();
    assert_eq!(first.stages, [0, 1, 2, 8, 8]);
    assert_eq!(second.stages, [0, 1, 1, 8, 4]);
    assert_eq!((first.cached_picks, second.cached_picks), (900, 600));
}

#[tokio::test]
async fn request_history_adds_retried_decode_counters() {
    let mut reply = measured().await;
    reply.include(read_pass(&mut trailer().as_slice()).await.unwrap());
    assert_eq!(reply.decode_account().unwrap()[1].uploads, 10);
}

#[tokio::test]
async fn missing_pass_does_not_report_partial_decode_measurements() {
    let mut reply = measured().await;
    reply.include(None);
    assert!(reply.decode_account().is_none());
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
async fn reloaded_account_keeps_both_cards_and_continues_the_session() {
    let mut reports = Reports::default();
    reports.publish(5, Some("chat"), measured().await);
    let mut restored = Reports::from_document(reports.document()).unwrap();
    let view = restored.latest.clone().unwrap();
    assert_eq!(view.request, 5);
    assert_eq!(view.combined.stages, [7, 10, 45, 22, 16]);
    assert_eq!(view.total_ns, 100);
    assert_eq!(view.largest, Some(2));
    assert_eq!(view.reading[0].stages, [4, 4, 20, 3, 2]);
    assert_eq!(view.reading[1].stages, [3, 4, 22, 3, 2]);
    assert_eq!(view.writing[0].cached_picks, 900);
    assert_eq!(view.heat.replies, 1);
    assert_eq!(view.heat.picks, 4000);
    restored.publish(6, Some("chat"), measured().await);
    let next = restored.latest.unwrap();
    assert_eq!(next.heat.replies, 2);
    assert_eq!(next.heat.picks, 8000);
}

#[tokio::test]
async fn saved_account_reloads_and_a_cleared_reply_stays_cleared() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dashboard.sqlite");
    let mut reports = Reports::default();
    reports.publish(5, Some("chat"), measured().await);
    {
        let db = rusqlite::Connection::open(&path).unwrap();
        super::journal::ensure(&db).unwrap();
        super::journal::save(&db, &reports.document()).unwrap();
    }
    let loaded = {
        let db = rusqlite::Connection::open(&path).unwrap();
        super::journal::load(&db).unwrap()
    };
    assert_eq!(loaded.latest.as_ref().unwrap().request, 5);

    let mut cleared = loaded;
    let mut reply = Reply::default();
    reply.include(read_pass(&mut &b"MOE1\0\0\0\0"[..]).await.unwrap());
    cleared.publish(6, Some("chat"), reply);
    {
        let db = rusqlite::Connection::open(&path).unwrap();
        super::journal::save(&db, &cleared.document()).unwrap();
    }
    let mut reloaded = {
        let db = rusqlite::Connection::open(&path).unwrap();
        super::journal::load(&db).unwrap()
    };
    assert!(reloaded.latest.is_none());
    reloaded.publish(7, Some("chat"), measured().await);
    assert_eq!(reloaded.latest.unwrap().heat.replies, 2);
}

#[tokio::test]
async fn specialist_outside_the_catalog_is_rejected() {
    let mut reports = Reports::default();
    reports.publish(5, Some("chat"), measured().await);
    let mut document = reports.document();
    document.sessions[0].picks.push((KEYS as u32, 1));
    let Err(error) = Reports::from_document(document) else {
        panic!("specialist outside the catalog was accepted");
    };
    assert_eq!(
        error,
        AccountError::SpecialistOutOfRange {
            session: "chat".into(),
            index: KEYS,
        }
    );
}

#[tokio::test]
async fn corrupt_model_account_refuses_to_load() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dashboard.sqlite");
    let db = rusqlite::Connection::open(&path).unwrap();
    super::journal::ensure(&db).unwrap();
    db.execute(
        "INSERT INTO model_account (id, document) VALUES (1, ?1)",
        ["{"],
    )
    .unwrap();
    let Err(error) = super::journal::load(&db) else {
        panic!("corrupt model account was accepted");
    };
    assert!(error.to_string().contains("model account could not be read"));
}

#[tokio::test]
async fn inconsistent_histogram_drops_only_the_measurement() {
    let mut bytes = trailer();
    *bytes.last_mut().unwrap() = 1;
    assert!(read_pass(&mut bytes.as_slice()).await.unwrap().is_none());
}

#[tokio::test]
async fn eviction_trailer_decodes_merges_and_ranks_top_specialists() {
    let evc1 = measured_evictions_trailer(&[(512 * 3 + 7, 4), (9, 2)]);
    let evc2 = measured_evictions_trailer(&[(512 * 3 + 7, 3), (512 * 47 + 1, 10)]);
    let mut reply = measured().await;
    reply.include_evictions(read_evictions(&mut evc1.as_slice()).await.unwrap());
    reply.include_evictions(read_evictions(&mut evc2.as_slice()).await.unwrap());
    let mut reports = Reports::default();
    reports.publish(9, Some("chat"), reply);
    let churn = reports.latest.unwrap().eviction_churn.unwrap();
    assert_eq!(churn.total, 19);
    assert_eq!(churn.distinct, 3);
    assert_eq!(churn.max_per_expert, 10);
    assert_eq!(churn.top_experts[0].layer, 47);
    assert_eq!(churn.top_experts[0].expert, 1);
    assert_eq!(churn.top_experts[0].evictions, 10);
    assert_eq!(churn.top_experts[1].layer, 3);
    assert_eq!(churn.top_experts[1].expert, 7);
    assert_eq!(churn.top_experts[1].evictions, 7);
    assert_eq!(churn.top_experts[2].key, 9);
    assert_eq!(churn.top_experts[2].evictions, 2);
}

#[tokio::test]
async fn eviction_trailer_drains_zero_length_and_rejects_bad_header() {
    let mut stream = &b"EVC1\0\0\0\0next"[..];
    assert!(read_evictions(&mut stream).await.unwrap().is_none());
    assert_eq!(stream, b"next");
    let err = read_evictions(&mut &b"EVC2"[..]).await.err().unwrap();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
    assert_eq!(err.to_string(), "expected EVC1 trailer");
    let err = read_evictions(&mut &b"EVC1\xff\xff\xff\xff"[..])
        .await
        .err()
        .unwrap();
    assert_eq!(err.kind(), ErrorKind::InvalidData);
    assert_eq!(err.to_string(), "invalid EVC1 size");
}

#[tokio::test]
async fn legacy_snapshot_without_eviction_churn_deserializes_cleanly() {
    let mut reports = Reports::default();
    reports.publish(5, Some("chat"), measured().await);
    let json = serde_json::to_string(&reports.document()).unwrap();
    assert!(!json.contains("eviction_churn"));
    let parsed: super::Document = serde_json::from_str(&json).unwrap();
    let restored = Reports::from_document(parsed).unwrap();
    assert!(restored.latest.unwrap().eviction_churn.is_none());
}
