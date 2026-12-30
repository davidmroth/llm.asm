use csv::{ReaderBuilder, Trim};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{env, io, sync::Arc, time::Duration};
use tokio::{
    process::Command,
    sync::Mutex,
    time::{Instant, timeout},
};

const INTERVAL: Duration = Duration::from_secs(2);
const QUERY: &str = "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit";

/// A metric may be unavailable even when the rest of a device's row is valid.
#[derive(Deserialize, Serialize)]
struct Reading {
    index: u32,
    name: String,
    #[serde(deserialize_with = "csv::invalid_option")]
    load: Option<f64>,
    #[serde(deserialize_with = "csv::invalid_option")]
    used: Option<f64>,
    #[serde(deserialize_with = "csv::invalid_option")]
    total: Option<f64>,
    #[serde(deserialize_with = "csv::invalid_option")]
    temp: Option<f64>,
    #[serde(deserialize_with = "csv::invalid_option")]
    power: Option<f64>,
    #[serde(deserialize_with = "csv::invalid_option")]
    power_limit: Option<f64>,
}

type CachedReadings = Option<(Instant, Vec<Value>)>;

#[derive(Clone)]
pub struct Monitor {
    devices: String,
    last: Arc<Mutex<CachedReadings>>,
}

impl Monitor {
    pub fn new(count: usize) -> Self {
        Self {
            devices: device_ids(env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(), count),
            last: Arc::default(),
        }
    }

    pub async fn readings(&self) -> Vec<Value> {
        let mut last = self.last.lock().await;
        if let Some((at, values)) = &*last
            && at.elapsed() < INTERVAL
        {
            return values.clone();
        }
        let values = self
            .sample()
            .await
            .unwrap_or_else(|err| vec![json!({"error":err.to_string()})]);
        *last = Some((Instant::now(), values.clone()));
        values
    }

    async fn sample(&self) -> io::Result<Vec<Value>> {
        if self.devices.is_empty() {
            return Err(io::Error::other("No visible GPUs"));
        }
        let output = timeout(
            INTERVAL,
            Command::new("nvidia-smi")
                .env_remove("API_KEY")
                .args(["-i", &self.devices, QUERY, "--format=csv,noheader,nounits"])
                .kill_on_drop(true)
                .output(),
        )
        .await??;
        if !output.status.success() {
            return Err(io::Error::other("nvidia-smi failed"));
        }
        parse_readings(&output.stdout)
    }
}

fn device_ids(visible: Option<&str>, count: usize) -> String {
    match visible {
        None => (0..count)
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(","),
        Some(ids) => ids
            .split(',')
            .take(count)
            .map(str::trim)
            .collect::<Vec<_>>()
            .join(","),
    }
}

fn parse_readings(stdout: &[u8]) -> io::Result<Vec<Value>> {
    let mut reader = ReaderBuilder::new()
        .has_headers(false)
        .trim(Trim::All)
        .from_reader(stdout);
    let mut readings = Vec::new();
    for row in reader.deserialize::<Reading>() {
        readings.push(json!(row?));
    }
    if readings.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "No GPU samples"));
    }
    Ok(readings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_devices_to_worker_width_in_visible_order() {
        assert_eq!(device_ids(Some("2,0,1"), 2), "2,0");
        assert_eq!(device_ids(Some("GPU-abc,GPU-def"), 1), "GPU-abc");
        assert_eq!(device_ids(None, 2), "0,1");
        assert_eq!(device_ids(Some(""), 2), "");
    }

    #[test]
    fn identical_models_keep_separate_physical_ids_and_activity() {
        let readings = parse_readings(b"2, RTX 3090, 21, 23956, 24576, 68, 158.36, 280\n0, RTX 3090, 29, 23958, 24576, 49, N/A, 280\n").unwrap();
        assert_eq!(readings.len(), 2);
        assert_eq!(readings[0]["index"], 2);
        assert_eq!(readings[0]["load"], 21.0);
        assert_eq!(readings[1]["index"], 0);
        assert_eq!(readings[1]["load"], 29.0);
        assert!(readings[1]["power"].is_null());
    }

    #[test]
    fn malformed_samples_do_not_look_idle() {
        assert!(parse_readings(b"0, incomplete\n").is_err());
        assert_eq!(
            parse_readings(b"").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
