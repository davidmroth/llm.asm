//! Last 1,000 image-encode records and the `GET /vision-timing` report.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const KEEP: usize = 1_000;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct ImageSize {
    pub width: u32,
    pub height: u32,
    pub pixels: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct VisionRecord {
    pub request_id: u64,
    pub conversation_id: Option<String>,
    pub queued_at_s: u64,
    pub image_count: u32,
    pub images: Vec<ImageSize>,
    pub encode_ms: f64,
    pub gpu1_free_mib: Option<u64>,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct VisionLog {
    records: VecDeque<VisionRecord>,
}

#[derive(Debug, Serialize)]
pub(crate) struct VisionSummary {
    requests: usize,
    successes: usize,
    failures: usize,
    median_encode_ms: Option<f64>,
    last_failure: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct VisionReport {
    latest: Option<VisionRecord>,
    summary: VisionSummary,
}

impl VisionLog {
    pub(crate) fn record(&mut self, record: VisionRecord) {
        if self.records.len() == KEEP {
            self.records.pop_front();
        }
        self.records.push_back(record);
    }

    pub(crate) fn report(&self) -> VisionReport {
        VisionReport {
            latest: self.records.back().cloned(),
            summary: summarize(&self.records),
        }
    }
}

fn summarize(records: &VecDeque<VisionRecord>) -> VisionSummary {
    let successes = records.iter().filter(|record| record.ok).count();
    let failures = records.len() - successes;
    VisionSummary {
        requests: records.len(),
        successes,
        failures,
        median_encode_ms: median_encode_ms(records),
        last_failure: records
            .iter()
            .rev()
            .find(|record| !record.ok)
            .and_then(|record| record.error.clone()),
    }
}

fn median_encode_ms(records: &VecDeque<VisionRecord>) -> Option<f64> {
    if records.is_empty() {
        return None;
    }
    let mut times: Vec<f64> = records.iter().map(|record| record.encode_ms).collect();
    times.sort_by(|left, right| left.total_cmp(right));
    let mid = times.len() / 2;
    Some(if times.len() % 2 == 1 {
        times[mid]
    } else {
        (times[mid - 1] + times[mid]) / 2.0
    })
}

pub(crate) fn image_sizes(images: &[image::RgbImage]) -> Vec<ImageSize> {
    images
        .iter()
        .map(|image| {
            let (width, height) = image.dimensions();
            ImageSize {
                width,
                height,
                pixels: width.saturating_mul(height),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: u64, ok: bool, encode_ms: f64, error: Option<&str>) -> VisionRecord {
        VisionRecord {
            request_id: id,
            conversation_id: Some("chat".into()),
            queued_at_s: id,
            image_count: 1,
            images: vec![ImageSize {
                width: 1440,
                height: 1440,
                pixels: 2_073_600,
            }],
            encode_ms,
            gpu1_free_mib: Some(1600),
            ok,
            error: error.map(str::to_string),
        }
    }

    #[test]
    fn test_it_keeps_only_the_last_thousand_image_records() {
        let mut log = VisionLog::default();
        for id in 1..=1_001 {
            log.record(record(id, true, 10.0, None));
        }
        let report = log.report();
        assert_eq!(report.summary.requests, 1_000);
        assert_eq!(report.latest.unwrap().request_id, 1_001);
    }

    #[test]
    fn test_it_summarizes_success_failure_median_and_last_error() {
        let mut log = VisionLog::default();
        log.record(record(1, true, 10.0, None));
        log.record(record(2, false, 30.0, Some("CUDA out of memory")));
        log.record(record(3, true, 20.0, None));
        let report = log.report();
        assert_eq!(report.summary.requests, 3);
        assert_eq!(report.summary.successes, 2);
        assert_eq!(report.summary.failures, 1);
        assert_eq!(report.summary.median_encode_ms, Some(20.0));
        assert_eq!(
            report.summary.last_failure.as_deref(),
            Some("CUDA out of memory")
        );
        assert_eq!(report.latest.unwrap().request_id, 3);
    }

    #[test]
    fn test_it_reports_an_empty_log_without_a_latest_request() {
        let report = VisionLog::default().report();
        assert!(report.latest.is_none());
        assert_eq!(report.summary.requests, 0);
        assert_eq!(report.summary.median_encode_ms, None);
        assert_eq!(report.summary.last_failure, None);
    }
}
