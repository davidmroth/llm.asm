//! Start an official scorecard suite from the dashboard.

use super::catalog::{self, LaunchableSuite};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

static LAUNCH_LOCK: OnceLock<Mutex<Option<u32>>> = OnceLock::new();

#[derive(Debug, Deserialize)]
pub struct LaunchRequest {
    pub suite_id: String,
}

#[derive(Debug, Serialize)]
pub struct LaunchAccepted {
    pub suite_id: String,
    pub name: String,
    pub status: &'static str,
}

#[derive(Debug)]
pub enum LaunchError {
    UnknownSuite,
    AlreadyRunning,
    RunnerMissing(String),
    SpawnFailed(String),
}

impl LaunchError {
    pub fn status_code(&self) -> u16 {
        match self {
            Self::UnknownSuite => 400,
            Self::AlreadyRunning => 409,
            Self::RunnerMissing(_) | Self::SpawnFailed(_) => 503,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::UnknownSuite => "unknown or unlaunchable suite".into(),
            Self::AlreadyRunning => "a scorecard suite is already running".into(),
            Self::RunnerMissing(path) => format!("suite runner is missing: {path}"),
            Self::SpawnFailed(reason) => format!("could not start suite: {reason}"),
        }
    }
}

pub fn launchable_suites() -> Vec<LaunchableSuite> {
    catalog::launchable_suites()
}

pub fn launch_suite(suite_id: &str) -> Result<LaunchAccepted, LaunchError> {
    let script_name = catalog::launch_script(suite_id).ok_or(LaunchError::UnknownSuite)?;
    let name = catalog::suite_title(suite_id);
    if dry_run() {
        return Ok(LaunchAccepted {
            suite_id: suite_id.to_owned(),
            name,
            status: "started",
        });
    }
    let script = runner_path(&script_name).ok_or_else(|| {
        LaunchError::RunnerMissing(script_name.clone())
    })?;
    let mut slot = launch_slot().lock().expect("scorecard launch lock");
    if let Some(pid) = *slot {
        if process_is_running(pid) {
            return Err(LaunchError::AlreadyRunning);
        }
        reap_exited(pid);
        *slot = None;
    }
    let child = spawn_runner(&script, suite_id)?;
    *slot = Some(child);
    Ok(LaunchAccepted {
        suite_id: suite_id.to_owned(),
        name,
        status: "started",
    })
}

fn dry_run() -> bool {
    env::var_os("ASM_SCORECARD_LAUNCH_DRY_RUN").is_some()
}

fn launch_slot() -> &'static Mutex<Option<u32>> {
    LAUNCH_LOCK.get_or_init(|| Mutex::new(None))
}

fn process_is_running(pid: u32) -> bool {
    reap_exited(pid);
    match fs::read_to_string(format!("/proc/{pid}/status")) {
        Ok(status) => !process_has_exited(&status),
        Err(_) => false,
    }
}

fn process_has_exited(status: &str) -> bool {
    status.lines().any(|line| {
        let mut parts = line.split_whitespace();
        parts.next() == Some("State:") && matches!(parts.next(), Some("Z") | Some("X"))
    })
}

fn reap_exited(pid: u32) {
    let mut status = 0;
    unsafe {
        waitpid(pid as i32, &mut status, WNOHANG);
    }
}

const WNOHANG: i32 = 1;

unsafe extern "C" {
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
}

fn spawn_runner(script: &Path, suite_id: &str) -> Result<u32, LaunchError> {
    let log_path = launch_log_path();
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let log = fs::File::create(&log_path)
        .map_err(|err| LaunchError::SpawnFailed(err.to_string()))?;
    let err_log = log
        .try_clone()
        .map_err(|err| LaunchError::SpawnFailed(err.to_string()))?;
    let mut command = Command::new("bash");
    command
        .arg(script)
        .current_dir(script.parent().unwrap_or(Path::new(".")))
        .env("ASM_SCORECARD_URL", scorecard_url())
        .env("ASM_SCORECARD_TRIGGER_ID", trigger_id(suite_id))
        .env("ASM_SCORECARD_TRIGGER_SUITE_ID", suite_id)
        .env(
            "ASM_SCORECARD_TRIGGER_STARTED_MS",
            unix_now_ms().to_string(),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(err_log));
    strip_production_worker_env(&mut command);
    apply_host_cargo_env(&mut command);
    let child = command
        .spawn()
        .map_err(|err| LaunchError::SpawnFailed(err.to_string()))?;
    Ok(child.id())
}

fn runner_path(script_name: &str) -> Option<PathBuf> {
    eval_roots()
        .into_iter()
        .map(|root| root.join(script_name))
        .find(|path| path.is_file())
}

fn eval_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(explicit) = env::var_os("ASM_SCORECARD_EVAL_ROOT") {
        roots.push(PathBuf::from(explicit));
    }
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd.join("eval"));
        roots.push(cwd.join("07-inference-api/eval"));
    }
    if let Ok(exe) = env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push(dir.join("eval"));
        roots.push(dir.join("../../07-inference-api/eval"));
    }
    if let Some(home) = env::var_os("HOME") {
        roots.push(PathBuf::from(home).join(".local/llm-api/scorecard-src/07-inference-api/eval"));
    }
    roots
}

fn scorecard_url() -> String {
    env::var("ASM_SCORECARD_URL").unwrap_or_else(|_| {
        let port = env::var("PORT").unwrap_or_else(|_| "8081".into());
        format!("http://127.0.0.1:{port}")
    })
}

fn strip_production_worker_env(command: &mut Command) {
    for key in [
        "PREFIX_DISCOVERY",
        "PREFIX_ANCHORS",
        "PREFIX_ANCHOR_DIR",
        "PREFIX_CACHE",
        "PREFIX_KV_DIR",
        "PREFIX_RETENTION_HOURS",
        "FLASH_NEXT_VISION_BIN",
        "FLASH_NEXT_VISION_WEIGHTS",
        "QWEN4_VISION_BIN",
        "QWEN4_VISION_WEIGHTS",
        "VISION_CUDA_VISIBLE_DEVICES",
        "VISION_MAX_PIXELS",
    ] {
        command.env_remove(key);
    }
}

fn apply_host_cargo_env(command: &mut Command) {
    let Some(home) = env::var_os("HOME") else {
        return;
    };
    let home = PathBuf::from(home);
    let rustup_home = home.join(".local/llm-api/rustup");
    let cargo_home = home.join(".local/llm-api/cargo");
    if rustup_home.is_dir() {
        command.env("RUSTUP_HOME", &rustup_home);
    }
    if cargo_home.is_dir() {
        command.env("CARGO_HOME", &cargo_home);
    }
    if let Some(path) = cargo_bin_dir(&home) {
        let current = env::var("PATH").unwrap_or_default();
        command.env("PATH", format!("{path}:{current}"));
    }
}

fn cargo_bin_dir(home: &Path) -> Option<String> {
    let toolchain = home.join(".local/llm-api/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin");
    if toolchain.join("cargo").is_file() {
        return Some(toolchain.display().to_string());
    }
    let proxy = home.join(".local/llm-api/cargo/bin");
    proxy.is_dir().then(|| proxy.display().to_string())
}

fn trigger_id(suite_id: &str) -> String {
    format!("{suite_id}-{}", unix_now_ms())
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn launch_log_path() -> PathBuf {
    env::var_os("ASM_SCORECARD_LAUNCH_LOG")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/scorecard-suite-launch.log"))
}
