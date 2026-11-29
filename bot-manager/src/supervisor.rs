//! Multi-bot isolated process supervisor, live WebSocket session registry, and
//! auto-reconnect lifecycle coordinator.

use crate::db::Database;
use mc_bot_protocol::{
    now_ms, BotLifecycleState, BotProfile, CombatRuleset, LifecycleCommand, ProtocolEnvelope,
    ProtocolPayload, TelemetryFrame,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::process::Command;
use tokio::sync::{broadcast, mpsc, watch, RwLock};
use tracing::{info, warn};

const RATIONALE_RING_CAP: usize = 64;
const GRACEFUL_STOP_TIMEOUT_MS: u64 = 1800;
const AUTO_RECONNECT_BACKOFF_MS: u64 = 1500;

#[derive(Debug, Error)]
pub enum SupervisorError {
    #[error("Bot profile '{0}' not found")]
    BotNotFound(String),
    #[error("Bot '{bot_id}' is already running (pid {pid})")]
    AlreadyRunning { bot_id: String, pid: u32 },
    #[error("Bot '{0}' is not currently connected over WebSocket")]
    NotConnected(String),
    #[error("bot-engine binary not found at '{0}'")]
    EngineBinaryNotFound(String),
    #[error("Failed to spawn bot-engine process: {0}")]
    SpawnFailed(#[from] std::io::Error),
    #[error("Database error: {0}")]
    Db(#[from] crate::db::DbError),
}

/// Real-time event broadcast to connected dashboard UI clients over `/ws/ui`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiEvent {
    pub event: String,
    pub bot_id: Option<String>,
    pub data: serde_json::Value,
    pub timestamp_ms: u64,
}

impl UiEvent {
    pub fn new(
        event: impl Into<String>,
        bot_id: Option<String>,
        data: serde_json::Value,
    ) -> Self {
        Self {
            event: event.into(),
            bot_id,
            data,
            timestamp_ms: now_ms(),
        }
    }
}

/// Snapshot of runtime status returned by REST API endpoints.
#[derive(Debug, Clone)]
pub struct BotRuntimeSnapshot {
    pub connected: bool,
    pub pid: Option<u32>,
    pub state: BotLifecycleState,
    pub active_checkpoint: Option<String>,
    pub latest_telemetry: Option<TelemetryFrame>,
    pub recent_rationales: Vec<String>,
}

impl Default for BotRuntimeSnapshot {
    fn default() -> Self {
        Self {
            connected: false,
            pid: None,
            state: BotLifecycleState::Idle,
            active_checkpoint: None,
            latest_telemetry: None,
            recent_rationales: Vec::new(),
        }
    }
}

struct ManagedProcess {
    shutdown_tx: watch::Sender<bool>,
    exited_rx: watch::Receiver<bool>,
}

/// Live in-memory state for a single bot managed by the supervisor.
pub struct BotRuntimeState {
    pub connected: bool,
    pub conn_id: u64,
    pub ws_tx: Option<mpsc::UnboundedSender<ProtocolEnvelope>>,
    pub pid: Option<u32>,
    pub state: BotLifecycleState,
    pub active_checkpoint: Option<String>,
    pub latest_telemetry: Option<TelemetryFrame>,
    pub recent_rationales: VecDeque<String>,
    pub intentionally_stopped: bool,
    process: Option<ManagedProcess>,
}

impl Default for BotRuntimeState {
    fn default() -> Self {
        Self {
            connected: false,
            conn_id: 0,
            ws_tx: None,
            pid: None,
            state: BotLifecycleState::Idle,
            active_checkpoint: None,
            latest_telemetry: None,
            recent_rationales: VecDeque::with_capacity(RATIONALE_RING_CAP),
            intentionally_stopped: false,
            process: None,
        }
    }
}

impl BotRuntimeState {
    fn snapshot(&self) -> BotRuntimeSnapshot {
        BotRuntimeSnapshot {
            connected: self.connected,
            pid: self.pid,
            state: self.state,
            active_checkpoint: self.active_checkpoint.clone(),
            latest_telemetry: self.latest_telemetry.clone(),
            recent_rationales: self.recent_rationales.iter().cloned().collect(),
        }
    }

    fn push_rationale(&mut self, rationale: String) {
        if rationale.is_empty() {
            return;
        }
        if self.recent_rationales.len() >= RATIONALE_RING_CAP {
            self.recent_rationales.pop_front();
        }
        self.recent_rationales.push_back(rationale);
    }
}

/// Multi-bot process supervisor and WebSocket session registry.
pub struct Supervisor {
    db: Database,
    data_dir: PathBuf,
    engine_bin: PathBuf,
    ws_host: RwLock<String>,
    ui_tx: broadcast::Sender<UiEvent>,
    bots: RwLock<HashMap<String, BotRuntimeState>>,
    conn_seq: AtomicU64,
}

impl Supervisor {
    pub fn new(
        db: Database,
        data_dir: PathBuf,
        engine_bin: Option<PathBuf>,
        ws_host: String,
        ui_tx: broadcast::Sender<UiEvent>,
    ) -> Self {
        let resolved_bin = resolve_engine_binary(engine_bin);
        Self {
            db,
            data_dir,
            engine_bin: resolved_bin,
            ws_host: RwLock::new(ws_host),
            ui_tx,
            bots: RwLock::new(HashMap::new()),
            conn_seq: AtomicU64::new(1),
        }
    }

    pub fn engine_binary_path(&self) -> &Path {
        &self.engine_bin
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Updates the manager WebSocket host:port after binding a `TcpListener` (especially
    /// important when binding to `127.0.0.1:0` or `0.0.0.0:8787`).
    pub async fn set_ws_host_from_addr(&self, addr: SocketAddr) {
        let host = if addr.ip().is_unspecified() {
            "127.0.0.1".to_string()
        } else {
            addr.ip().to_string()
        };
        let mut guard = self.ws_host.write().await;
        *guard = format!("{host}:{}", addr.port());
    }

    pub async fn ws_host(&self) -> String {
        self.ws_host.read().await.clone()
    }

    pub async fn active_bot_count(&self) -> usize {
        let bots = self.bots.read().await;
        bots.values()
            .filter(|b| b.connected || b.pid.is_some())
            .count()
    }

    pub async fn get_runtime_snapshot(&self, bot_id: &str) -> BotRuntimeSnapshot {
        let bots = self.bots.read().await;
        bots.get(bot_id).map(|b| b.snapshot()).unwrap_or_default()
    }

    pub async fn connected_bot_ids(&self) -> Vec<String> {
        let bots = self.bots.read().await;
        bots.iter()
            .filter(|(_, st)| st.connected && st.ws_tx.is_some())
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Registers a newly accepted engine WebSocket connection and returns its unique `conn_id`.
    pub async fn register_ws_connection(
        &self,
        bot_id: &str,
        tx: mpsc::UnboundedSender<ProtocolEnvelope>,
    ) -> u64 {
        let conn_id = self.conn_seq.fetch_add(1, Ordering::Relaxed);
        let mut bots = self.bots.write().await;
        let entry = bots.entry(bot_id.to_string()).or_default();
        entry.connected = true;
        entry.conn_id = conn_id;
        entry.ws_tx = Some(tx);
        conn_id
    }

    /// Unregisters a closed engine WebSocket connection only if `conn_id` matches the active one.
    pub async fn unregister_ws_connection(&self, bot_id: &str, conn_id: u64) -> bool {
        let mut bots = self.bots.write().await;
        if let Some(entry) = bots.get_mut(bot_id) {
            if entry.conn_id == conn_id {
                entry.connected = false;
                entry.ws_tx = None;
                if entry.pid.is_none() && entry.state != BotLifecycleState::Error {
                    entry.state = BotLifecycleState::Idle;
                }
                return true;
            }
        }
        false
    }

    pub async fn update_on_hello(
        &self,
        bot_id: &str,
        active_checkpoint: String,
        simulation_mode: bool,
    ) -> Option<u32> {
        let mut bots = self.bots.write().await;
        let entry = bots.entry(bot_id.to_string()).or_default();
        entry.active_checkpoint = Some(active_checkpoint);
        if entry.state == BotLifecycleState::Idle || entry.state == BotLifecycleState::Starting {
            entry.state = if simulation_mode {
                BotLifecycleState::Playing
            } else {
                BotLifecycleState::Idle
            };
        }
        entry.pid
    }

    pub async fn update_on_state_changed(&self, bot_id: &str, state: BotLifecycleState) {
        let mut bots = self.bots.write().await;
        let entry = bots.entry(bot_id.to_string()).or_default();
        entry.state = state;
    }

    pub async fn update_on_telemetry(&self, bot_id: &str, frame: TelemetryFrame) {
        let mut bots = self.bots.write().await;
        let entry = bots.entry(bot_id.to_string()).or_default();
        entry.state = frame.state;
        entry.active_checkpoint = Some(frame.active_onnx_version.clone());
        entry.push_rationale(frame.decision_rationale.clone());
        entry.latest_telemetry = Some(frame);
    }

    pub async fn update_on_checkpoint_swapped(&self, bot_id: &str, active_version: String) {
        let mut bots = self.bots.write().await;
        let entry = bots.entry(bot_id.to_string()).or_default();
        entry.active_checkpoint = Some(active_version);
    }

    pub async fn mark_intentionally_stopped(&self, bot_id: &str, stopped: bool) {
        let mut bots = self.bots.write().await;
        let entry = bots.entry(bot_id.to_string()).or_default();
        entry.intentionally_stopped = stopped;
    }

    /// Sends a `ProtocolPayload` wrapped in a `ProtocolEnvelope` to a connected bot over WS.
    /// Returns the generated `message_id`.
    pub async fn send_to_bot(
        &self,
        bot_id: &str,
        payload: ProtocolPayload,
    ) -> Result<String, SupervisorError> {
        let env = ProtocolEnvelope::new(bot_id, payload);
        let msg_id = env.message_id.clone();

        let tx_opt = {
            let bots = self.bots.read().await;
            bots.get(bot_id)
                .filter(|st| st.connected)
                .and_then(|st| st.ws_tx.clone())
        };

        let Some(tx) = tx_opt else {
            return Err(SupervisorError::NotConnected(bot_id.to_string()));
        };

        tx.send(env)
            .map_err(|_| SupervisorError::NotConnected(bot_id.to_string()))?;
        Ok(msg_id)
    }

    /// Spawns an isolated `./bot-engine` child process for the given `bot_id`.
    pub async fn spawn_bot(self: &Arc<Self>, bot_id: &str) -> Result<u32, SupervisorError> {
        let profile = self
            .db
            .get_bot_profile(bot_id)
            .await?
            .ok_or_else(|| SupervisorError::BotNotFound(bot_id.to_string()))?;

        if !self.engine_bin.is_file() {
            return Err(SupervisorError::EngineBinaryNotFound(
                self.engine_bin.display().to_string(),
            ));
        }

        // Check if already running
        {
            let bots = self.bots.read().await;
            if let Some(st) = bots.get(bot_id) {
                if let Some(pid) = st.pid {
                    return Err(SupervisorError::AlreadyRunning {
                        bot_id: bot_id.to_string(),
                        pid,
                    });
                }
            }
        }

        self.spawn_process_inner(&profile).await
    }

    fn spawn_child_command(
        &self,
        profile: &BotProfile,
        ws_host: &str,
    ) -> Result<(tokio::process::Child, u32, String), SupervisorError> {
        let bot_id = &profile.bot_id;
        let manager_ws = format!("ws://{ws_host}/ws/bot/{bot_id}");
        let bot_data_dir = self.data_dir.join("bots").join(bot_id);
        std::fs::create_dir_all(&bot_data_dir)?;

        let ruleset_arg = match profile.combat_ruleset {
            CombatRuleset::Era1_8 => "1.8",
            CombatRuleset::Era1_9Plus => "1.9+",
        };
        let sim_arg = if profile.simulation_mode {
            "true"
        } else {
            "false"
        };

        let mut cmd = Command::new(&self.engine_bin);
        cmd.arg("--bot-id")
            .arg(bot_id)
            .arg("--profile-name")
            .arg(&profile.name)
            .arg("--manager-ws")
            .arg(&manager_ws)
            .arg("--data-dir")
            .arg(&bot_data_dir)
            .arg("--mc-version")
            .arg(&profile.mc_version)
            .arg("--ruleset")
            .arg(ruleset_arg)
            .arg("--server-host")
            .arg(&profile.server_host)
            .arg("--server-port")
            .arg(profile.server_port.to_string())
            .arg("--auth-username")
            .arg(&profile.auth_username)
            .arg("--simulation")
            .arg(sim_arg);

        if let Some(ckpt) = &profile.pinned_checkpoint {
            let trimmed = ckpt.trim();
            if !trimmed.is_empty() {
                cmd.arg("--checkpoint").arg(trimmed);
            }
        }

        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        let child = cmd.spawn()?;
        let pid = child.id().unwrap_or(0);
        Ok((child, pid, manager_ws))
    }

    async fn spawn_process_inner(
        self: &Arc<Self>,
        profile: &BotProfile,
    ) -> Result<u32, SupervisorError> {
        let bot_id = profile.bot_id.clone();
        let ws_host = self.ws_host().await;
        let (child, pid, manager_ws) = self.spawn_child_command(profile, &ws_host)?;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (exited_tx, exited_rx) = watch::channel(false);

        {
            let mut bots = self.bots.write().await;
            let entry = bots.entry(bot_id.clone()).or_default();
            entry.pid = Some(pid);
            entry.state = BotLifecycleState::Starting;
            entry.intentionally_stopped = false;
            entry.process = Some(ManagedProcess {
                shutdown_tx,
                exited_rx,
            });
        }

        info!(
            bot_id = %bot_id,
            pid,
            engine_bin = %self.engine_bin.display(),
            manager_ws = %manager_ws,
            "spawned isolated bot-engine process"
        );

        let sup = Arc::clone(self);
        let monitored_bot_id = bot_id.clone();
        tokio::spawn(async move {
            let mut current_child = child;
            let mut current_pid = pid;
            let mut current_shutdown_rx = shutdown_rx;
            let mut current_exited_tx = exited_tx;

            loop {
                let mut forced_stop = false;

                tokio::select! {
                    status = current_child.wait() => {
                        match status {
                            Ok(st) => info!(bot_id = %monitored_bot_id, pid = current_pid, code = ?st.code(), "bot-engine exited"),
                            Err(err) => warn!(bot_id = %monitored_bot_id, pid = current_pid, error = %err, "error awaiting bot-engine exit"),
                        }
                    }
                    _ = wait_for_true(&mut current_shutdown_rx) => {
                        forced_stop = true;
                        match tokio::time::timeout(Duration::from_millis(GRACEFUL_STOP_TIMEOUT_MS), current_child.wait()).await {
                            Ok(Ok(st)) => {
                                info!(bot_id = %monitored_bot_id, pid = current_pid, code = ?st.code(), "bot-engine exited gracefully");
                            }
                            Ok(Err(err)) => {
                                warn!(bot_id = %monitored_bot_id, pid = current_pid, error = %err, "error awaiting graceful exit");
                            }
                            Err(_) => {
                                warn!(bot_id = %monitored_bot_id, pid = current_pid, "bot-engine did not exit in time; force killing");
                                let _ = current_child.kill().await;
                                let _ = current_child.wait().await;
                            }
                        }
                    }
                }

                // Clear PID & process handle if still pointing to this PID.
                let should_check_reconnect = {
                    let mut bots = sup.bots.write().await;
                    if let Some(entry) = bots.get_mut(&monitored_bot_id) {
                        if entry.pid == Some(current_pid) {
                            entry.pid = None;
                            entry.process = None;
                            if !entry.connected {
                                entry.state = if entry.intentionally_stopped || forced_stop {
                                    BotLifecycleState::Idle
                                } else {
                                    BotLifecycleState::Error
                                };
                            }
                        }
                        !entry.intentionally_stopped && !forced_stop
                    } else {
                        false
                    }
                };

                let _ = current_exited_tx.send(true);

                if !should_check_reconnect {
                    break;
                }

                let Ok(Some(fresh_profile)) = sup.db.get_bot_profile(&monitored_bot_id).await else {
                    break;
                };
                if !fresh_profile.auto_reconnect {
                    break;
                }

                warn!(
                    bot_id = %monitored_bot_id,
                    backoff_ms = AUTO_RECONNECT_BACKOFF_MS,
                    "bot-engine exited unexpectedly; scheduling auto-reconnect respawn"
                );
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(AUTO_RECONNECT_BACKOFF_MS)) => {}
                    _ = wait_for_true(&mut current_shutdown_rx) => {
                        break;
                    }
                }

                let still_allowed = {
                    let bots = sup.bots.read().await;
                    bots.get(&monitored_bot_id)
                        .map(|st| !st.intentionally_stopped && st.pid.is_none())
                        .unwrap_or(false)
                };
                if !still_allowed {
                    break;
                }

                let Ok(Some(latest_profile)) = sup.db.get_bot_profile(&monitored_bot_id).await else {
                    break;
                };
                if !latest_profile.auto_reconnect {
                    break;
                }

                let ws_host = sup.ws_host().await;
                match sup.spawn_child_command(&latest_profile, &ws_host) {
                    Ok((next_child, next_pid, next_ws)) => {
                        let (next_shutdown_tx, next_shutdown_rx) = watch::channel(false);
                        let (next_exited_tx, next_exited_rx) = watch::channel(false);
                        {
                            let mut bots = sup.bots.write().await;
                            let entry = bots.entry(monitored_bot_id.clone()).or_default();
                            entry.pid = Some(next_pid);
                            entry.state = BotLifecycleState::Starting;
                            entry.process = Some(ManagedProcess {
                                shutdown_tx: next_shutdown_tx,
                                exited_rx: next_exited_rx,
                            });
                        }
                        info!(
                            bot_id = %monitored_bot_id,
                            pid = next_pid,
                            manager_ws = %next_ws,
                            "auto-reconnected bot-engine process"
                        );
                        current_child = next_child;
                        current_pid = next_pid;
                        current_shutdown_rx = next_shutdown_rx;
                        current_exited_tx = next_exited_tx;
                    }
                    Err(err) => {
                        warn!(
                            bot_id = %monitored_bot_id,
                            error = %err,
                            "auto-reconnect respawn failed"
                        );
                        break;
                    }
                }
            }
        });

        Ok(pid)
    }

    /// Gracefully stops a running bot: marks intentionally stopped, sends `LifecycleCommand::Stop`
    /// over WS if connected, signals the process monitor, and waits until the child has terminated.
    pub async fn stop_bot(&self, bot_id: &str, graceful: bool) {
        self.mark_intentionally_stopped(bot_id, true).await;

        let _ = self
            .send_to_bot(
                bot_id,
                ProtocolPayload::LifecycleCommand(LifecycleCommand::Stop { graceful }),
            )
            .await;

        let mut exited_rx_opt = None;
        {
            let mut bots = self.bots.write().await;
            if let Some(entry) = bots.get_mut(bot_id) {
                if let Some(proc_handle) = &entry.process {
                    let _ = proc_handle.shutdown_tx.send(true);
                    exited_rx_opt = Some(proc_handle.exited_rx.clone());
                }
                entry.state = BotLifecycleState::Stopping;
            }
        }

        if let Some(mut rx) = exited_rx_opt {
            let _ = tokio::time::timeout(
                Duration::from_millis(GRACEFUL_STOP_TIMEOUT_MS + 1000),
                wait_for_true(&mut rx),
            )
            .await;
        }

        {
            let mut bots = self.bots.write().await;
            if let Some(entry) = bots.get_mut(bot_id) {
                if entry.pid.is_none() {
                    entry.state = BotLifecycleState::Idle;
                }
            }
        }
    }

    /// Removes runtime entry after profile deletion (stopping any live process first).
    pub async fn remove_bot(&self, bot_id: &str) {
        self.stop_bot(bot_id, true).await;
        let mut bots = self.bots.write().await;
        bots.remove(bot_id);
    }

    /// Stops all managed child processes cleanly so zero zombie `bot-engine` processes remain.
    pub async fn shutdown_all(&self) {
        let bot_ids: Vec<String> = {
            let bots = self.bots.read().await;
            bots.keys().cloned().collect()
        };

        for bot_id in bot_ids {
            self.stop_bot(&bot_id, true).await;
        }
    }

    pub fn broadcast_ui(&self, event: UiEvent) {
        let _ = self.ui_tx.send(event);
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        if let Ok(bots) = self.bots.try_read() {
            for st in bots.values() {
                if let Some(proc_handle) = &st.process {
                    let _ = proc_handle.shutdown_tx.send(true);
                }
            }
        }
    }
}

async fn wait_for_true(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

/// Auto-detects the `bot-engine` binary path from explicit CLI arg, environment variable,
/// sibling/parent of current executable, or workspace `target/{debug,release}` directories.
pub fn resolve_engine_binary(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }

    if let Ok(env_path) = std::env::var("BOT_ENGINE_BIN") {
        let p = PathBuf::from(env_path);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }

    let bin_name = if cfg!(windows) {
        "bot-engine.exe"
    } else {
        "bot-engine"
    };

    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(bin_name));
            // Cargo integration test binaries live in `target/debug/deps/<test>`
            if let Some(parent_dir) = dir.parent() {
                candidates.push(parent_dir.join(bin_name));
            }
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.parent() {
        candidates.push(workspace_root.join("target").join("debug").join(bin_name));
        candidates.push(workspace_root.join("target").join("release").join(bin_name));
    }

    candidates.push(PathBuf::from("target").join("debug").join(bin_name));
    candidates.push(PathBuf::from("target").join("release").join(bin_name));

    for cand in &candidates {
        if cand.is_file() {
            return cand.clone();
        }
    }

    // Fallback default if not built yet.
    candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from("target/debug/bot-engine"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_engine_bin_takes_precedence() {
        let custom = PathBuf::from("/custom/path/bot-engine");
        assert_eq!(resolve_engine_binary(Some(custom.clone())), custom);
    }

    #[tokio::test]
    async fn ws_host_normalizes_unspecified_ipv4() {
        let db = Database::connect(Path::new(":memory:")).await.unwrap();
        let (tx, _) = broadcast::channel(16);
        let sup = Supervisor::new(db, PathBuf::from("./data"), None, "127.0.0.1:8787".into(), tx);
        let addr: SocketAddr = "0.0.0.0:9123".parse().unwrap();
        sup.set_ws_host_from_addr(addr).await;
        assert_eq!(sup.ws_host().await, "127.0.0.1:9123");
    }
}
