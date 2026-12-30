//! Shared lifetime for saved prefix state and the history used to place it.
use std::{ffi::OsStr, io, time::Duration};

pub(crate) const DEFAULT_TTL: Duration = Duration::from_secs(6 * 3600);

pub(crate) fn from_env() -> io::Result<Duration> {
    parse_hours(std::env::var_os("PREFIX_RETENTION_HOURS").as_deref())
}

fn parse_hours(value: Option<&OsStr>) -> io::Result<Duration> {
    let Some(value) = value else {
        return Ok(DEFAULT_TTL);
    };
    match value.to_str().and_then(|s| s.parse::<u64>().ok()) {
        Some(hours @ 1..=168) => Ok(Duration::from_secs(hours * 3600)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "PREFIX_RETENTION_HOURS must be an integer between 1 and 168",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retention_does_not_silently_extend_plaintext_storage() {
        assert_eq!(parse_hours(None).unwrap().as_secs(), 6 * 3600);
        assert_eq!(parse_hours(Some("24".as_ref())).unwrap().as_secs(), 86400);
    }

    #[test]
    fn rejects_invalid_or_unbounded_lifetimes() {
        for value in ["", "-1", "0", "1.5", "169", "forever"] {
            let err = parse_hours(Some(value.as_ref())).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
    }
}
