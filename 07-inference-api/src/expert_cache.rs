//! Read-only reader and summarizer for the worker's `ASMEXPC1` expert cache file.
//!
//! `shared/cuda/expertCache.c` owns writing this snapshot atomically next to the
//! model file (`<model_path>.expertCache`, or `ASM_EXPERT_CACHE_PATH`). This
//! module parses, validates, caches by `(size, mtime)`, and summarizes the ranked
//! usage tables for the dashboard API without exposing all 24,576 raw entries.

use crate::moe::ExpertCacheLive;
use serde::Serialize;
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

const MAGIC: &[u8; 8] = b"ASMEXPC1";
const SUPPORTED_VERSION: u32 = 1;
const MAX_GPUS: usize = 2;
const HEADER_BYTES: usize = 56;
const MAX_SNAPSHOT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_EXPERTS_CATALOG: usize = 1_048_576;
const TOP_EXPERT_LIMIT: usize = 10;

/// Environment variable overriding the default `<model_path>.expertCache` path.
pub(crate) const PATH_ENV: &str = "ASM_EXPERT_CACHE_PATH";

/// Full payload returned by `GET /expert-cache`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ExpertCacheReport {
    pub persisted: PersistedExpertCache,
    pub live: Option<ExpertCacheLive>,
}

/// Persisted snapshot status and summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(crate) enum PersistedExpertCache {
    Ok(PersistedSnapshot),
    Missing { path: String, reason: String },
    Unconfigured { reason: String },
    Invalid { path: String, reason: String },
}

/// Validated summary of an `ASMEXPC1` file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct PersistedSnapshot {
    pub path: String,
    pub file_bytes: u64,
    pub updated_at_s: Option<u64>,
    pub version: u32,
    pub nlayers: u32,
    pub nexp: u32,
    pub gpu_count: u32,
    pub model_size: u64,
    pub heat: TableSummary,
    pub gpus: Vec<GpuFreqSummary>,
}

/// Concentration group for the busiest share of specialists.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct CoverageGroup {
    pub percent: usize,
    pub specialists: usize,
    pub weight: u64,
}

/// Single ranked expert entry for dashboard display.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RankedExpert {
    pub key: usize,
    pub layer: usize,
    pub expert: usize,
    pub value: u64,
}

/// Summary of an expert usage table (RAM heat or GPU frequency).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct TableSummary {
    pub catalog: usize,
    pub tracked: usize,
    pub total: u64,
    pub max: u64,
    pub groups: [CoverageGroup; 3],
    pub top_experts: Vec<RankedExpert>,
}

/// Summary of a single GPU's TinyLFU frequency table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct GpuFreqSummary {
    pub gpu: usize,
    pub catalog: usize,
    pub tracked: usize,
    pub total: u64,
    pub max: u64,
    pub top_experts: Vec<RankedExpert>,
}

/// Validation errors returned when reading an `ASMEXPC1` snapshot.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ExpertCacheError {
    TooLarge(u64),
    HeaderTruncated(usize),
    BadMagic,
    UnsupportedVersion(u32),
    InvalidDimensions { nlayers: u32, nexp: u32 },
    InvalidGpuCount(u32),
    InvalidCounts {
        heat_count: u32,
        age_count: u32,
        freq_count: u32,
        expected_keys: usize,
        nlayers: u32,
    },
    SizeMismatch { expected: usize, actual: usize },
    Io(String),
}

impl std::fmt::Display for ExpertCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooLarge(bytes) => {
                write!(f, "expert cache file is too large ({bytes} bytes)")
            }
            Self::HeaderTruncated(bytes) => {
                write!(f, "truncated expert cache header ({bytes} bytes, need {HEADER_BYTES})")
            }
            Self::BadMagic => write!(f, "unexpected expert cache magic header"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported expert cache version {version}")
            }
            Self::InvalidDimensions { nlayers, nexp } => {
                write!(f, "invalid expert cache dimensions ({nlayers}x{nexp})")
            }
            Self::InvalidGpuCount(count) => {
                write!(f, "invalid expert cache gpu_count {count}")
            }
            Self::InvalidCounts {
                heat_count,
                age_count,
                freq_count,
                expected_keys,
                nlayers,
            } => write!(
                f,
                "inconsistent expert cache counts (heat={heat_count}, age={age_count}, freq={freq_count}, expected {expected_keys}/{nlayers})"
            ),
            Self::SizeMismatch { expected, actual } => {
                write!(f, "expert cache size mismatch: expected {expected} bytes, got {actual}")
            }
            Self::Io(message) => write!(f, "could not read expert cache: {message}"),
        }
    }
}

impl std::error::Error for ExpertCacheError {}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
}

#[derive(Default)]
struct CachedRead {
    stamp: Option<FileStamp>,
    value: Option<PersistedExpertCache>,
}

/// Resolves and caches reads of the persisted expert cache file.
#[derive(Clone, Default)]
pub(crate) struct ExpertCacheSource {
    path: Option<PathBuf>,
    cache: Arc<Mutex<CachedRead>>,
}

impl ExpertCacheSource {
    /// Resolves `ASM_EXPERT_CACHE_PATH` if set, otherwise `<model_path>.expertCache`.
    pub(crate) fn from_env(model_path: Option<&Path>) -> Self {
        let override_path = env::var_os(PATH_ENV).filter(|value| !value.is_empty());
        let path = override_path
            .map(PathBuf::from)
            .or_else(|| model_path.map(default_cache_path));
        Self::new(path)
    }

    pub(crate) fn new(path: Option<PathBuf>) -> Self {
        Self {
            path,
            cache: Arc::new(Mutex::new(CachedRead::default())),
        }
    }

    /// Returns the latest persisted snapshot summary, reusing the cached parse
    /// when the file size and modification timestamp have not changed.
    pub(crate) fn snapshot(&self) -> PersistedExpertCache {
        let Some(path) = self.path.as_deref() else {
            return PersistedExpertCache::Unconfigured {
                reason: "no model path or ASM_EXPERT_CACHE_PATH configured".into(),
            };
        };
        let path_text = path.display().to_string();
        let meta = match fs::metadata(path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let mut guard = self.cache.lock().unwrap();
                guard.stamp = None;
                guard.value = None;
                return PersistedExpertCache::Missing {
                    path: path_text,
                    reason: "expert cache snapshot has not been written yet".into(),
                };
            }
            Err(err) => {
                return PersistedExpertCache::Invalid {
                    path: path_text,
                    reason: ExpertCacheError::Io(err.to_string()).to_string(),
                };
            }
        };
        let stamp = FileStamp {
            len: meta.len(),
            modified: meta.modified().ok(),
        };
        {
            let guard = self.cache.lock().unwrap();
            if guard.stamp.as_ref() == Some(&stamp)
                && let Some(cached) = guard.value.as_ref()
            {
                return cached.clone();
            }
        }
        let parsed = match read_snapshot_file(path, &meta) {
            Ok(snapshot) => PersistedExpertCache::Ok(snapshot),
            Err(err) => PersistedExpertCache::Invalid {
                path: path_text,
                reason: err.to_string(),
            },
        };
        let mut guard = self.cache.lock().unwrap();
        guard.stamp = Some(stamp);
        guard.value = Some(parsed.clone());
        parsed
    }
}

fn default_cache_path(model_path: &Path) -> PathBuf {
    let mut name = model_path.as_os_str().to_os_string();
    name.push(".expertCache");
    PathBuf::from(name)
}

#[derive(Clone, Copy, Debug)]
struct Header {
    version: u32,
    nlayers: u32,
    nexp: u32,
    gpu_count: u32,
    model_size: u64,
    heat_count: u32,
    age_count: u32,
    freq_count: u32,
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn parse_header(bytes: &[u8]) -> Result<(Header, usize), ExpertCacheError> {
    if bytes.len() < HEADER_BYTES {
        return Err(ExpertCacheError::HeaderTruncated(bytes.len()));
    }
    if &bytes[..8] != MAGIC {
        return Err(ExpertCacheError::BadMagic);
    }
    let header = Header {
        version: read_u32_le(bytes, 8),
        nlayers: read_u32_le(bytes, 12),
        nexp: read_u32_le(bytes, 16),
        gpu_count: read_u32_le(bytes, 20),
        model_size: read_u64_le(bytes, 24),
        heat_count: read_u32_le(bytes, 32),
        age_count: read_u32_le(bytes, 36),
        freq_count: read_u32_le(bytes, 40),
    };
    if header.version != SUPPORTED_VERSION {
        return Err(ExpertCacheError::UnsupportedVersion(header.version));
    }
    if header.gpu_count == 0 || header.gpu_count as usize > MAX_GPUS {
        return Err(ExpertCacheError::InvalidGpuCount(header.gpu_count));
    }
    let keys = (header.nlayers as usize)
        .checked_mul(header.nexp as usize)
        .filter(|&k| k > 0 && k <= MAX_EXPERTS_CATALOG)
        .ok_or(ExpertCacheError::InvalidDimensions {
            nlayers: header.nlayers,
            nexp: header.nexp,
        })?;
    if header.heat_count as usize != keys
        || header.age_count != header.nlayers
        || header.freq_count as usize != keys
    {
        return Err(ExpertCacheError::InvalidCounts {
            heat_count: header.heat_count,
            age_count: header.age_count,
            freq_count: header.freq_count,
            expected_keys: keys,
            nlayers: header.nlayers,
        });
    }
    Ok((header, keys))
}

fn expected_file_bytes(header: Header, keys: usize) -> Option<usize> {
    let heat_bytes = keys.checked_mul(4)?;
    let age_bytes = (header.age_count as usize).checked_mul(4)?;
    let freq_bytes = keys.checked_mul(header.gpu_count as usize)?;
    HEADER_BYTES
        .checked_add(heat_bytes)?
        .checked_add(age_bytes)?
        .checked_add(freq_bytes)
}

fn read_snapshot_file(path: &Path, meta: &fs::Metadata) -> Result<PersistedSnapshot, ExpertCacheError> {
    if meta.len() > MAX_SNAPSHOT_BYTES {
        return Err(ExpertCacheError::TooLarge(meta.len()));
    }
    let bytes = fs::read(path).map_err(|err| ExpertCacheError::Io(err.to_string()))?;
    let updated_at_s = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|dur| dur.as_secs());
    parse_snapshot(&path.display().to_string(), &bytes, updated_at_s)
}

/// Parses and summarizes an `ASMEXPC1` snapshot buffer.
pub(crate) fn parse_snapshot(
    path: &str,
    bytes: &[u8],
    updated_at_s: Option<u64>,
) -> Result<PersistedSnapshot, ExpertCacheError> {
    let (header, keys) = parse_header(bytes)?;
    let expected = expected_file_bytes(header, keys).ok_or(ExpertCacheError::InvalidDimensions {
        nlayers: header.nlayers,
        nexp: header.nexp,
    })?;
    if bytes.len() != expected {
        return Err(ExpertCacheError::SizeMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let heat_start = HEADER_BYTES;
    let heat_end = heat_start + keys * 4;
    let heat_values: Vec<u64> = bytes[heat_start..heat_end]
        .chunks_exact(4)
        .map(|word| u64::from(u32::from_le_bytes(word.try_into().unwrap())))
        .collect();
    let nexp = header.nexp as usize;
    let heat = summarize_table(&heat_values, nexp);

    let freq_start = heat_end + header.age_count as usize * 4;
    let mut gpus = Vec::with_capacity(header.gpu_count as usize);
    for gpu in 0..header.gpu_count as usize {
        let start = freq_start + gpu * keys;
        let freq_values: Vec<u64> = bytes[start..start + keys]
            .iter()
            .map(|&v| u64::from(v))
            .collect();
        let summary = summarize_table(&freq_values, nexp);
        gpus.push(GpuFreqSummary {
            gpu,
            catalog: summary.catalog,
            tracked: summary.tracked,
            total: summary.total,
            max: summary.max,
            top_experts: summary.top_experts,
        });
    }

    Ok(PersistedSnapshot {
        path: path.to_owned(),
        file_bytes: bytes.len() as u64,
        updated_at_s,
        version: header.version,
        nlayers: header.nlayers,
        nexp: header.nexp,
        gpu_count: header.gpu_count,
        model_size: header.model_size,
        heat,
        gpus,
    })
}

fn summarize_table(values: &[u64], nexp: usize) -> TableSummary {
    let catalog = values.len();
    let mut total = 0_u64;
    let mut max = 0_u64;
    let mut active: Vec<(usize, u64)> = Vec::new();
    for (key, &value) in values.iter().enumerate() {
        if value == 0 {
            continue;
        }
        total = total.saturating_add(value);
        if value > max {
            max = value;
        }
        active.push((key, value));
    }
    let tracked = active.len();
    active.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let groups = [10, 25, 50].map(|percent| {
        let specialists = (catalog * percent).div_ceil(100);
        let take = specialists.min(active.len());
        let weight = active[..take]
            .iter()
            .fold(0_u64, |sum, &(_, v)| sum.saturating_add(v));
        CoverageGroup {
            percent,
            specialists,
            weight,
        }
    });
    let top_experts = active
        .into_iter()
        .take(TOP_EXPERT_LIMIT)
        .map(|(key, value)| RankedExpert {
            key,
            layer: key / nexp,
            expert: key % nexp,
            value,
        })
        .collect();

    TableSummary {
        catalog,
        tracked,
        total,
        max,
        groups,
        top_experts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_snapshot(
        nlayers: u32,
        nexp: u32,
        gpu_count: u32,
        model_size: u64,
        heat: &[u32],
        ages: &[u32],
        freqs: &[&[u8]],
    ) -> Vec<u8> {
        let keys = (nlayers * nexp) as usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&SUPPORTED_VERSION.to_le_bytes());
        buf.extend_from_slice(&nlayers.to_le_bytes());
        buf.extend_from_slice(&nexp.to_le_bytes());
        buf.extend_from_slice(&gpu_count.to_le_bytes());
        buf.extend_from_slice(&model_size.to_le_bytes());
        buf.extend_from_slice(&(keys as u32).to_le_bytes());
        buf.extend_from_slice(&nlayers.to_le_bytes());
        buf.extend_from_slice(&(keys as u32).to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.extend_from_slice(&0_u32.to_le_bytes()); // LP64 trailing header padding
        assert_eq!(buf.len(), HEADER_BYTES);
        for &h in heat {
            buf.extend_from_slice(&h.to_le_bytes());
        }
        for &a in ages {
            buf.extend_from_slice(&a.to_le_bytes());
        }
        for gpu in freqs {
            buf.extend_from_slice(gpu);
        }
        buf
    }

    #[test]
    fn parses_dual_gpu_snapshot_and_ranks_heat_and_frequency() {
        let heat = [0, 10, 50, 0, 5, 25, 0, 10];
        let ages = [7, 9];
        let freq0 = [0, 3, 255, 0, 1, 9, 0, 4];
        let freq1 = [2, 0, 40, 10, 0, 0, 1, 0];
        let bytes = encode_snapshot(2, 4, 2, 123_456, &heat, &ages, &[&freq0, &freq1]);

        let parsed = parse_snapshot("/tmp/model.expertCache", &bytes, Some(1_700_000_000)).unwrap();
        assert_eq!(parsed.nlayers, 2);
        assert_eq!(parsed.nexp, 4);
        assert_eq!(parsed.gpu_count, 2);
        assert_eq!(parsed.model_size, 123_456);
        assert_eq!(parsed.updated_at_s, Some(1_700_000_000));
        assert_eq!(parsed.heat.catalog, 8);
        assert_eq!(parsed.heat.tracked, 5);
        assert_eq!(parsed.heat.total, 100);
        assert_eq!(parsed.heat.max, 50);
        assert_eq!(parsed.heat.top_experts[0], RankedExpert { key: 2, layer: 0, expert: 2, value: 50 });
        assert_eq!(parsed.heat.top_experts[1], RankedExpert { key: 5, layer: 1, expert: 1, value: 25 });
        assert_eq!(parsed.heat.groups[0].specialists, 1);
        assert_eq!(parsed.heat.groups[0].weight, 50);
        assert_eq!(parsed.gpus.len(), 2);
        assert_eq!(parsed.gpus[0].tracked, 5);
        assert_eq!(parsed.gpus[0].max, 255);
        assert_eq!(parsed.gpus[0].top_experts[0], RankedExpert { key: 2, layer: 0, expert: 2, value: 255 });
        assert_eq!(parsed.gpus[1].tracked, 4);
        assert_eq!(parsed.gpus[1].top_experts[0], RankedExpert { key: 2, layer: 0, expert: 2, value: 40 });
    }

    #[test]
    fn rejects_bad_magic_and_unsupported_version() {
        let mut bytes = encode_snapshot(1, 2, 1, 99, &[1, 2], &[3], &[&[4, 5]]);
        bytes[0] = b'X';
        assert_eq!(
            parse_snapshot("x", &bytes, None).unwrap_err(),
            ExpertCacheError::BadMagic
        );
        bytes[0] = b'A';
        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(
            parse_snapshot("x", &bytes, None).unwrap_err(),
            ExpertCacheError::UnsupportedVersion(2)
        );
    }

    #[test]
    fn rejects_truncated_header_and_body_mismatch() {
        assert_eq!(
            parse_snapshot("x", b"ASMEXPC1", None).unwrap_err(),
            ExpertCacheError::HeaderTruncated(8)
        );
        let mut bytes = encode_snapshot(1, 2, 1, 99, &[1, 2], &[3], &[&[4, 5]]);
        let expected = bytes.len();
        bytes.pop();
        assert_eq!(
            parse_snapshot("x", &bytes, None).unwrap_err(),
            ExpertCacheError::SizeMismatch {
                expected,
                actual: expected - 1,
            }
        );
    }

    #[test]
    fn rejects_invalid_gpu_count_and_inconsistent_counts() {
        let mut bytes = encode_snapshot(1, 2, 1, 99, &[1, 2], &[3], &[&[4, 5]]);
        bytes[20..24].copy_from_slice(&3_u32.to_le_bytes());
        assert_eq!(
            parse_snapshot("x", &bytes, None).unwrap_err(),
            ExpertCacheError::InvalidGpuCount(3)
        );
        bytes[20..24].copy_from_slice(&1_u32.to_le_bytes());
        bytes[32..36].copy_from_slice(&9_u32.to_le_bytes());
        assert_eq!(
            parse_snapshot("x", &bytes, None).unwrap_err(),
            ExpertCacheError::InvalidCounts {
                heat_count: 9,
                age_count: 1,
                freq_count: 2,
                expected_keys: 2,
                nlayers: 1,
            }
        );
    }

    #[test]
    fn source_reports_unconfigured_missing_and_updates_when_file_changes() {
        let unconfigured = ExpertCacheSource::new(None);
        assert!(matches!(
            unconfigured.snapshot(),
            PersistedExpertCache::Unconfigured { .. }
        ));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("flash-next.asmbin.expertCache");
        let source = ExpertCacheSource::new(Some(path.clone()));
        assert!(matches!(
            source.snapshot(),
            PersistedExpertCache::Missing { .. }
        ));

        let first = encode_snapshot(1, 2, 1, 100, &[4, 8], &[1], &[&[2, 6]]);
        fs::write(&path, &first).unwrap();
        match source.snapshot() {
            PersistedExpertCache::Ok(snap) => assert_eq!(snap.heat.total, 12),
            other => panic!("expected ok snapshot, got {other:?}"),
        }

        // Write a different length so stamp always changes even on coarse FS clocks.
        let second = encode_snapshot(1, 4, 1, 100, &[1, 2, 3, 4], &[1], &[&[1, 1, 1, 1]]);
        fs::write(&path, &second).unwrap();
        match source.snapshot() {
            PersistedExpertCache::Ok(snap) => assert_eq!(snap.heat.total, 10),
            other => panic!("expected updated snapshot, got {other:?}"),
        }
    }

    #[test]
    fn default_cache_path_appends_suffix_without_stripping_extension() {
        assert_eq!(
            default_cache_path(Path::new("/models/flash-next.asmbin")),
            PathBuf::from("/models/flash-next.asmbin.expertCache")
        );
    }
}
