//! Axum REST API, Engine IPC WebSocket (`/ws/bot/{bot_id}`), UI Broadcast WebSocket (`/ws/ui`),
//! and static SPA file server.

use crate::db::{Database, DbError, KnowledgeDocSummary};
use crate::knowledge::{build_knowledge_injection, chunk_and_embed_document};
use crate::supervisor::{Supervisor, SupervisorError, UiEvent};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use mc_bot_protocol::{
    now_ms, BotLifecycleState, BotMind, BotProfile, CheckpointInfo, CheckpointPromotion,
    CombatRuleset, LifecycleCommand, LlmModelConfig, ProtocolEnvelope, ProtocolPayload,
    RlAlgorithm, TacticalRuleSet, TelemetryFrame, TrainingTrigger, PROTOCOL_VERSION,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};
use tracing::{debug, info, warn};
use uuid::Uuid;

/// Shared application state injected into Axum handlers.
pub struct AppState {
    pub db: Database,
    pub supervisor: Arc<Supervisor>,
    pub ui_tx: broadcast::Sender<UiEvent>,
    pub static_dir: PathBuf,
}

impl AppState {
    pub fn new(
        db: Database,
        data_dir: PathBuf,
        static_dir: PathBuf,
        engine_bin: Option<PathBuf>,
        ws_host: String,
    ) -> Arc<Self> {
        let (ui_tx, _) = broadcast::channel(1024);
        let supervisor = Arc::new(Supervisor::new(
            db.clone(),
            data_dir,
            engine_bin,
            ws_host,
            ui_tx.clone(),
        ));
        Arc::new(Self {
            db,
            supervisor,
            ui_tx,
            static_dir,
        })
    }

    pub fn broadcast_ui(&self, event: &str, bot_id: Option<String>, data: serde_json::Value) {
        let _ = self.ui_tx.send(UiEvent::new(event, bot_id, data));
    }
}

/// Builds the complete Axum router with static UI routes, REST API endpoints, and WebSockets.
pub fn build_router(state: Arc<AppState>) -> Router {
    let index_file = state.static_dir.join("index.html");
    let styles_file = state.static_dir.join("styles.css");
    let app_js_file = state.static_dir.join("app.js");
    let static_dir = state.static_dir.clone();

    Router::new()
        // Static SPA assets
        .route_service("/", ServeFile::new(index_file))
        .route_service("/styles.css", ServeFile::new(styles_file))
        .route_service("/app.js", ServeFile::new(app_js_file))
        .nest_service("/static", ServeDir::new(static_dir))
        // Health
        .route("/api/health", get(get_health))
        // Bots CRUD & lifecycle
        .route("/api/bots", get(list_bots).post(create_bot))
        .route("/api/bots/{bot_id}", get(get_bot).delete(delete_bot))
        .route("/api/bots/{bot_id}/spawn", post(spawn_bot))
        .route("/api/bots/{bot_id}/command", post(send_bot_command))
        .route("/api/bots/{bot_id}/telemetry", get(get_bot_telemetry))
        .route(
            "/api/bots/{bot_id}/rules",
            get(get_bot_rules).put(put_bot_rules),
        )
        .route(
            "/api/bots/{bot_id}/mind",
            get(get_bot_mind).put(put_bot_mind),
        )
        .route("/api/bots/{bot_id}/mind/fact", post(add_bot_mind_fact))
        .route("/api/bots/{bot_id}/checkpoints", get(get_bot_checkpoints))
        .route("/api/bots/{bot_id}/train", post(trigger_bot_training))
        .route(
            "/api/bots/{bot_id}/checkpoints/promote",
            post(promote_bot_checkpoint),
        )
        .route("/api/bots/{bot_id}/chat", post(send_bot_chat))
        .route("/api/bots/{bot_id}/llm", get(get_bot_llm).post(update_bot_llm))
        // Knowledge library
        .route("/api/knowledge", get(list_knowledge).post(ingest_knowledge))
        .route("/api/knowledge/{doc_id}/push", post(push_knowledge))
        .route("/api/knowledge/{doc_id}", delete(delete_knowledge))
        // WebSockets
        .route("/ws/bot/{bot_id}", get(ws_bot_handler))
        .route("/ws/ui", get(ws_ui_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

// ---------- Error Handling ----------

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, msg)
    }

    fn bad_request(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, msg)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "ok": false,
                "error": self.message
            })),
        )
            .into_response()
    }
}

impl From<DbError> for ApiError {
    fn from(err: DbError) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, err.to_string())
    }
}

impl From<SupervisorError> for ApiError {
    fn from(err: SupervisorError) -> Self {
        let status = match &err {
            SupervisorError::BotNotFound(_) => StatusCode::NOT_FOUND,
            SupervisorError::AlreadyRunning { .. } => StatusCode::CONFLICT,
            SupervisorError::NotConnected(_) => StatusCode::CONFLICT,
            SupervisorError::EngineBinaryNotFound(_) => StatusCode::SERVICE_UNAVAILABLE,
            SupervisorError::SpawnFailed(_) | SupervisorError::Db(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        Self::new(status, err.to_string())
    }
}

// ---------- Request / Response DTOs ----------

#[derive(Debug, Serialize)]
struct HealthResponse {
    ok: bool,
    service: &'static str,
    protocol_version: &'static str,
    active_bots: usize,
    engine_binary: String,
}

#[derive(Debug, Serialize)]
struct BotSummaryResponse {
    profile: BotProfile,
    state: BotLifecycleState,
    connected: bool,
    pid: Option<u32>,
    active_checkpoint: Option<String>,
    latest_telemetry: Option<TelemetryFrame>,
}

#[derive(Debug, Serialize)]
struct BotDetailResponse {
    profile: BotProfile,
    state: BotLifecycleState,
    connected: bool,
    pid: Option<u32>,
    active_checkpoint: Option<String>,
    latest_telemetry: Option<TelemetryFrame>,
    checkpoints: Vec<CheckpointInfo>,
    rules: TacticalRuleSet,
}

#[derive(Debug, Deserialize)]
struct CreateBotRequest {
    #[serde(default)]
    bot_id: Option<String>,
    name: String,
    #[serde(default)]
    auth_username: Option<String>,
    #[serde(default = "default_server_host")]
    server_host: String,
    #[serde(default = "default_server_port")]
    server_port: u16,
    #[serde(default = "default_mc_version")]
    mc_version: String,
    #[serde(default)]
    combat_ruleset: CombatRuleset,
    #[serde(default)]
    lobby_macros: Vec<String>,
    #[serde(default)]
    pinned_checkpoint: Option<String>,
    #[serde(default = "default_true")]
    simulation_mode: bool,
    #[serde(default = "default_true")]
    auto_reconnect: bool,
}

fn default_server_host() -> String {
    "127.0.0.1".to_string()
}

fn default_server_port() -> u16 {
    25565
}

fn default_mc_version() -> String {
    "1.21.4".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize, Default)]
struct TriggerTrainingRequest {
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    algorithm: Option<RlAlgorithm>,
    #[serde(default)]
    epochs: Option<u32>,
    #[serde(default)]
    batch_size: Option<usize>,
    #[serde(default)]
    kl_beta: Option<f32>,
    #[serde(default)]
    ewc_lambda: Option<f32>,
    #[serde(default)]
    learning_rate: Option<f32>,
    #[serde(default)]
    checkpoint_tag: Option<String>,
    #[serde(default)]
    auto_promote: Option<bool>,
}

impl TriggerTrainingRequest {
    fn into_trigger(self) -> TrainingTrigger {
        let defaults = TrainingTrigger::default();
        TrainingTrigger {
            job_id: self
                .job_id
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(defaults.job_id),
            algorithm: self.algorithm.unwrap_or(defaults.algorithm),
            epochs: self.epochs.unwrap_or(defaults.epochs),
            batch_size: self.batch_size.unwrap_or(defaults.batch_size),
            kl_beta: self.kl_beta.unwrap_or(defaults.kl_beta),
            ewc_lambda: self.ewc_lambda.unwrap_or(defaults.ewc_lambda),
            learning_rate: self.learning_rate.unwrap_or(defaults.learning_rate),
            checkpoint_tag: self
                .checkpoint_tag
                .filter(|s| !s.trim().is_empty())
                .or(defaults.checkpoint_tag),
            auto_promote: self.auto_promote.unwrap_or(defaults.auto_promote),
        }
    }
}

#[derive(Debug, Deserialize)]
struct PromoteCheckpointRequest {
    version: String,
    #[serde(default)]
    onnx_path: Option<String>,
    #[serde(default)]
    rollback: bool,
}

#[derive(Debug, Serialize)]
struct CheckpointsResponse {
    active_checkpoint: Option<String>,
    checkpoints: Vec<CheckpointInfo>,
}

#[derive(Debug, Deserialize)]
struct IngestKnowledgeRequest {
    #[serde(default)]
    doc_id: Option<String>,
    title: String,
    content: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    push_to_bot_ids: Vec<String>,
}

#[derive(Debug, Serialize)]
struct IngestKnowledgeResponse {
    doc_id: String,
    title: String,
    chunk_count: usize,
    created_at_ms: u64,
    tags: Vec<String>,
    preview: String,
    pushed_to_bot_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct PushKnowledgeRequest {
    bot_ids: Vec<String>,
}

// ---------- REST Handlers ----------

async fn get_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let active_bots = state.supervisor.active_bot_count().await;
    Json(HealthResponse {
        ok: true,
        service: "bot-manager",
        protocol_version: PROTOCOL_VERSION,
        active_bots,
        engine_binary: state.supervisor.engine_binary_path().display().to_string(),
    })
}

async fn list_bots(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<BotSummaryResponse>>, ApiError> {
    let profiles = state.db.list_bot_profiles().await?;
    let mut out = Vec::with_capacity(profiles.len());

    for profile in profiles {
        let rt = state.supervisor.get_runtime_snapshot(&profile.bot_id).await;
        let (db_active, _) = state.db.list_checkpoints(&profile.bot_id).await?;
        let active_checkpoint = rt.active_checkpoint.or(db_active);
        out.push(BotSummaryResponse {
            profile,
            state: rt.state,
            connected: rt.connected,
            pid: rt.pid,
            active_checkpoint,
            latest_telemetry: rt.latest_telemetry,
        });
    }

    Ok(Json(out))
}

async fn create_bot(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateBotRequest>,
) -> Result<(StatusCode, Json<BotProfile>), ApiError> {
    let name = req.name.trim().to_string();
    if name.is_empty() {
        return Err(ApiError::bad_request("Bot name cannot be empty"));
    }

    let bot_id = match req.bot_id {
        Some(id) if !id.trim().is_empty() => id.trim().to_string(),
        _ => format!("bot-{}", &Uuid::new_v4().to_string()[..8]),
    };

    let auth_username = req
        .auth_username
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| name.clone());

    let pinned_checkpoint = req
        .pinned_checkpoint
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let profile = BotProfile {
        bot_id,
        name,
        auth_username,
        server_host: req.server_host.trim().to_string(),
        server_port: req.server_port,
        mc_version: req.mc_version.trim().to_string(),
        combat_ruleset: req.combat_ruleset,
        lobby_macros: req.lobby_macros,
        pinned_checkpoint,
        simulation_mode: req.simulation_mode,
        auto_reconnect: req.auto_reconnect,
    };

    state.db.upsert_bot_profile(&profile).await?;
    Ok((StatusCode::CREATED, Json(profile)))
}

async fn get_bot(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<BotDetailResponse>, ApiError> {
    let profile = state
        .db
        .get_bot_profile(&bot_id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("Bot '{bot_id}' not found")))?;

    let rt = state.supervisor.get_runtime_snapshot(&bot_id).await;
    let (db_active, checkpoints) = state.db.list_checkpoints(&bot_id).await?;
    let rules = state
        .db
        .get_tactical_rules(&bot_id)
        .await?
        .unwrap_or_default();

    Ok(Json(BotDetailResponse {
        profile,
        state: rt.state,
        connected: rt.connected,
        pid: rt.pid,
        active_checkpoint: rt.active_checkpoint.or(db_active),
        latest_telemetry: rt.latest_telemetry,
        checkpoints,
        rules,
    }))
}

async fn delete_bot(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    state.supervisor.remove_bot(&bot_id).await;
    let deleted = state.db.delete_bot_profile(&bot_id).await?;
    if !deleted {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    Ok(Json(json!({ "ok": true, "bot_id": bot_id })))
}

async fn spawn_bot(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let pid = state.supervisor.spawn_bot(&bot_id).await?;
    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "pid": pid
    })))
}

async fn send_bot_command(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(cmd): Json<LifecycleCommand>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }

    if let LifecycleCommand::Stop { graceful } = cmd {
        state.supervisor.stop_bot(&bot_id, graceful).await;
        return Ok(Json(json!({
            "ok": true,
            "bot_id": bot_id,
            "action": "stop",
            "graceful": graceful
        })));
    }

    let message_id = state
        .supervisor
        .send_to_bot(&bot_id, ProtocolPayload::LifecycleCommand(cmd))
        .await?;

    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "message_id": message_id
    })))
}

async fn get_bot_telemetry(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<Vec<TelemetryFrame>>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    let frames = state.db.get_recent_telemetry(&bot_id, 200).await?;
    Ok(Json(frames))
}

async fn get_bot_rules(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<TacticalRuleSet>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    let rules = state
        .db
        .get_tactical_rules(&bot_id)
        .await?
        .unwrap_or_default();
    Ok(Json(rules))
}

async fn put_bot_rules(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(rules): Json<TacticalRuleSet>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }

    state.db.upsert_tactical_rules(&bot_id, &rules).await?;
    let pushed_live = state
        .supervisor
        .send_to_bot(&bot_id, ProtocolPayload::InjectTacticalRules(rules.clone()))
        .await
        .is_ok();

    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "pushed_live": pushed_live,
        "rules": rules
    })))
}

#[derive(Debug, Deserialize)]
struct AddMindFactRequest {
    #[serde(default)]
    fact: Option<String>,
    #[serde(default)]
    waypoint_name: Option<String>,
    #[serde(default)]
    waypoint_pos: Option<[f32; 3]>,
}

fn synthesize_default_mind(profile: &BotProfile) -> BotMind {
    let mut mind = BotMind::default();
    mind.bot_id = profile.bot_id.clone();
    mind.bot_name = profile.name.clone();
    mind.persona.codename = profile.name.clone();
    mind.persona.commander = "LeapSec".to_string();
    mind.updated_at_ms = now_ms();
    mind
}

async fn get_bot_mind(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<BotMind>, ApiError> {
    let profile = state
        .db
        .get_bot_profile(&bot_id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("Bot '{bot_id}' not found")))?;

    let mind = match state.db.get_bot_mind(&bot_id).await? {
        Some(m) => m,
        None => synthesize_default_mind(&profile),
    };
    Ok(Json(mind))
}

async fn put_bot_mind(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(mut mind): Json<BotMind>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }

    mind.bot_id = bot_id.clone();
    mind.updated_at_ms = now_ms();
    state.db.upsert_bot_mind(&mind).await?;

    let pushed_live = state
        .supervisor
        .send_to_bot(&bot_id, ProtocolPayload::UpdateMind(mind.clone()))
        .await
        .is_ok();

    if let Ok(val) = serde_json::to_value(&mind) {
        state.broadcast_ui("mind_updated", Some(bot_id.clone()), val);
    }

    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "pushed_live": pushed_live,
        "mind": mind
    })))
}

async fn add_bot_mind_fact(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(req): Json<AddMindFactRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let profile = state
        .db
        .get_bot_profile(&bot_id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("Bot '{bot_id}' not found")))?;

    let mut mind = match state.db.get_bot_mind(&bot_id).await? {
        Some(m) => m,
        None => synthesize_default_mind(&profile),
    };

    let mut modified = false;
    if let Some(fact) = req.fact {
        let trimmed = fact.trim().to_string();
        if !trimmed.is_empty() {
            if !mind.memory.remembered_facts.iter().any(|f| f == &trimmed) {
                mind.memory.remembered_facts.push(trimmed);
            }
            modified = true;
        }
    }

    if let (Some(wp_name), Some(wp_pos)) = (req.waypoint_name, req.waypoint_pos) {
        let trimmed_name = wp_name.trim().to_string();
        if !trimmed_name.is_empty() {
            mind.memory.personal_waypoints.insert(trimmed_name, wp_pos);
            modified = true;
        }
    }

    if !modified {
        return Err(ApiError::bad_request(
            "Provide a non-empty 'fact' or 'waypoint_name' and 'waypoint_pos'",
        ));
    }

    mind.bot_id = bot_id.clone();
    mind.updated_at_ms = now_ms();
    state.db.upsert_bot_mind(&mind).await?;

    let pushed_live = state
        .supervisor
        .send_to_bot(&bot_id, ProtocolPayload::UpdateMind(mind.clone()))
        .await
        .is_ok();

    if let Ok(val) = serde_json::to_value(&mind) {
        state.broadcast_ui("mind_updated", Some(bot_id.clone()), val);
    }

    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "pushed_live": pushed_live,
        "mind": mind
    })))
}

async fn get_bot_checkpoints(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<CheckpointsResponse>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    let rt = state.supervisor.get_runtime_snapshot(&bot_id).await;
    let (db_active, checkpoints) = state.db.list_checkpoints(&bot_id).await?;
    Ok(Json(CheckpointsResponse {
        active_checkpoint: rt.active_checkpoint.or(db_active),
        checkpoints,
    }))
}

async fn trigger_bot_training(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    body: Option<Json<TriggerTrainingRequest>>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }

    let trigger = body.map(|Json(r)| r).unwrap_or_default().into_trigger();
    let job_id = trigger.job_id.clone();
    let message_id = state
        .supervisor
        .send_to_bot(&bot_id, ProtocolPayload::TriggerTraining(trigger.clone()))
        .await?;

    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "job_id": job_id,
        "message_id": message_id,
        "trigger": trigger
    })))
}

#[derive(Debug, Deserialize)]
struct ChatDirectiveRequest {
    sender: Option<String>,
    message: String,
}

async fn send_bot_chat(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(req): Json<ChatDirectiveRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    let msg = req.message.trim().to_string();
    if msg.is_empty() {
        return Err(ApiError::bad_request("Chat message cannot be empty"));
    }
    let sender = req
        .sender
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Owner".to_string());
    let message_id = state
        .supervisor
        .send_to_bot(
            &bot_id,
            ProtocolPayload::ChatDirective {
                sender,
                message: msg,
            },
        )
        .await?;
    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "message_id": message_id
    })))
}

async fn get_bot_llm(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> Result<Json<LlmModelConfig>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    let cfg = state
        .db
        .get_bot_llm_config(&bot_id)
        .await?
        .unwrap_or_default();
    Ok(Json(cfg))
}

async fn update_bot_llm(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(cfg): Json<LlmModelConfig>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }
    state.db.upsert_bot_llm_config(&bot_id, &cfg).await?;
    let pushed_live = state
        .supervisor
        .send_to_bot(&bot_id, ProtocolPayload::LlmConfigUpdate(cfg.clone()))
        .await
        .is_ok();
    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "pushed_live": pushed_live,
        "provider": cfg.provider,
        "model": cfg.model,
        "thinking_level": cfg.thinking_level
    })))
}

async fn promote_bot_checkpoint(
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
    Json(req): Json<PromoteCheckpointRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if state.db.get_bot_profile(&bot_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Bot '{bot_id}' not found")));
    }

    let version = req.version.trim().to_string();
    if version.is_empty() {
        return Err(ApiError::bad_request("Checkpoint version cannot be empty"));
    }

    let resolved_path = match req.onnx_path.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
        Some(p) => p,
        None => match state.db.find_checkpoint_path(&bot_id, &version).await? {
            Some(p) => p,
            None => {
                let candidate = state
                    .supervisor
                    .data_dir()
                    .join("bots")
                    .join(&bot_id)
                    .join("checkpoints")
                    .join(format!("{version}.onnx"));
                if candidate.is_file() {
                    candidate.to_string_lossy().into_owned()
                } else {
                    return Err(ApiError::not_found(format!(
                        "Checkpoint '{version}' path not found for bot '{bot_id}'"
                    )));
                }
            }
        },
    };

    let promotion = CheckpointPromotion {
        version,
        onnx_path: resolved_path,
        rollback: req.rollback,
    };

    let message_id = state
        .supervisor
        .send_to_bot(
            &bot_id,
            ProtocolPayload::PromoteCheckpoint(promotion.clone()),
        )
        .await?;

    Ok(Json(json!({
        "ok": true,
        "bot_id": bot_id,
        "message_id": message_id,
        "promotion": promotion
    })))
}

// ---------- Knowledge Library Handlers ----------

async fn list_knowledge(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<KnowledgeDocSummary>>, ApiError> {
    let docs = state.db.list_knowledge_docs().await?;
    Ok(Json(docs))
}

async fn ingest_knowledge(
    State(state): State<Arc<AppState>>,
    Json(req): Json<IngestKnowledgeRequest>,
) -> Result<(StatusCode, Json<IngestKnowledgeResponse>), ApiError> {
    let title = req.title.trim().to_string();
    let content = req.content.trim().to_string();
    if title.is_empty() || content.is_empty() {
        return Err(ApiError::bad_request(
            "Both 'title' and 'content' are required",
        ));
    }

    let doc_id = match req.doc_id {
        Some(id) if !id.trim().is_empty() => id.trim().to_string(),
        _ => format!("doc-{}", &Uuid::new_v4().to_string()[..8]),
    };

    let chunks = chunk_and_embed_document(&doc_id, &title, &content, &req.tags);
    let created_at_ms = now_ms();
    let summary = state
        .db
        .insert_knowledge_doc(&doc_id, &title, &content, &req.tags, &chunks, created_at_ms)
        .await?;

    let injection = build_knowledge_injection(&doc_id, &title, chunks, true);
    let pushed_to_bot_ids = push_injection_to_bots(&state, &req.push_to_bot_ids, &injection).await;

    state.broadcast_ui(
        "knowledge_updated",
        None,
        json!({ "doc_id": doc_id, "action": "ingested" }),
    );

    Ok((
        StatusCode::CREATED,
        Json(IngestKnowledgeResponse {
            doc_id: summary.doc_id,
            title: summary.title,
            chunk_count: summary.chunk_count,
            created_at_ms: summary.created_at_ms,
            tags: summary.tags,
            preview: summary.preview,
            pushed_to_bot_ids,
        }),
    ))
}

async fn push_knowledge(
    State(state): State<Arc<AppState>>,
    Path(doc_id): Path<String>,
    Json(req): Json<PushKnowledgeRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let injection = state
        .db
        .get_knowledge_injection(&doc_id)
        .await?
        .ok_or_else(|| ApiError::not_found(format!("Knowledge doc '{doc_id}' not found")))?;

    let pushed = push_injection_to_bots(&state, &req.bot_ids, &injection).await;

    Ok(Json(json!({
        "ok": true,
        "doc_id": doc_id,
        "pushed_to_bot_ids": pushed
    })))
}

async fn delete_knowledge(
    State(state): State<Arc<AppState>>,
    Path(doc_id): Path<String>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let deleted = state.db.delete_knowledge_doc(&doc_id).await?;
    if !deleted {
        return Err(ApiError::not_found(format!(
            "Knowledge doc '{doc_id}' not found"
        )));
    }
    state.broadcast_ui(
        "knowledge_updated",
        None,
        json!({ "doc_id": doc_id, "action": "deleted" }),
    );
    Ok(Json(json!({ "ok": true, "doc_id": doc_id })))
}

async fn push_injection_to_bots(
    state: &AppState,
    requested_bot_ids: &[String],
    injection: &mc_bot_protocol::KnowledgeInjection,
) -> Vec<String> {
    let targets = if requested_bot_ids.iter().any(|id| id == "*") {
        state.supervisor.connected_bot_ids().await
    } else {
        requested_bot_ids.to_vec()
    };

    let mut pushed = Vec::new();
    for bot_id in targets {
        if state
            .supervisor
            .send_to_bot(
                &bot_id,
                ProtocolPayload::InjectKnowledge(injection.clone()),
            )
            .await
            .is_ok()
        {
            pushed.push(bot_id);
        }
    }
    pushed
}

// ---------- Engine IPC WebSocket (/ws/bot/{bot_id}) ----------

async fn ws_bot_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
    Path(bot_id): Path<String>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_bot_ws(socket, state, bot_id))
}

async fn handle_bot_ws(socket: WebSocket, state: Arc<AppState>, bot_id: String) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<ProtocolEnvelope>();
    let conn_id = state
        .supervisor
        .register_ws_connection(&bot_id, out_tx.clone())
        .await;

    info!(bot_id = %bot_id, conn_id, "bot-engine WebSocket connected");

    let writer_bot_id = bot_id.clone();
    let writer_task = tokio::spawn(async move {
        while let Some(env) = out_rx.recv().await {
            match env.to_json() {
                Ok(text) => {
                    if ws_tx.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    warn!(bot_id = %writer_bot_id, error = %err, "failed to serialize outbound protocol envelope");
                }
            }
        }
    });

    while let Some(msg) = ws_rx.next().await {
        match msg {
            Ok(Message::Text(text)) => match ProtocolEnvelope::from_json(text.as_str()) {
                Ok(env) => {
                    process_bot_envelope(&state, &bot_id, &out_tx, env).await;
                }
                Err(err) => {
                    warn!(bot_id = %bot_id, error = %err, "ignoring malformed protocol envelope from bot");
                }
            },
            Ok(Message::Close(_)) => break,
            Ok(Message::Ping(_)) | Ok(Message::Pong(_)) | Ok(Message::Binary(_)) => {}
            Err(err) => {
                debug!(bot_id = %bot_id, error = %err, "bot WebSocket read error");
                break;
            }
        }
    }

    writer_task.abort();
    let was_active = state
        .supervisor
        .unregister_ws_connection(&bot_id, conn_id)
        .await;

    if was_active {
        info!(bot_id = %bot_id, conn_id, "bot-engine WebSocket disconnected");
        state.broadcast_ui(
            "bot_disconnected",
            Some(bot_id),
            json!({ "reason": "ws_closed" }),
        );
    }
}

async fn process_bot_envelope(
    state: &AppState,
    bot_id: &str,
    out_tx: &mpsc::UnboundedSender<ProtocolEnvelope>,
    env: ProtocolEnvelope,
) {
    match env.payload {
        ProtocolPayload::Hello(hello) => {
            let pid = state
                .supervisor
                .update_on_hello(bot_id, hello.active_checkpoint.clone(), hello.simulation_mode)
                .await;

            // Record initial checkpoint path if present on disk.
            let init_candidate = state
                .supervisor
                .data_dir()
                .join("bots")
                .join(bot_id)
                .join("checkpoints")
                .join(format!("{}.onnx", hello.active_checkpoint));
            let init_path = if init_candidate.is_file() {
                init_candidate.to_string_lossy().into_owned()
            } else {
                String::new()
            };
            if let Err(err) = state
                .db
                .ensure_checkpoint_recorded(bot_id, &hello.active_checkpoint, &init_path, true)
                .await
            {
                warn!(bot_id = %bot_id, error = %err, "failed to record initial checkpoint");
            }

            // Automatically push persisted tactical rules on connect.
            if let Ok(Some(rules)) = state.db.get_tactical_rules(bot_id).await {
                let _ = out_tx.send(ProtocolEnvelope::new(
                    bot_id,
                    ProtocolPayload::InjectTacticalRules(rules),
                ));
            }

            // Automatically push persisted bot mind on connect.
            if let Ok(Some(mind)) = state.db.get_bot_mind(bot_id).await {
                let _ = out_tx.send(ProtocolEnvelope::new(
                    bot_id,
                    ProtocolPayload::UpdateMind(mind),
                ));
            }

            // Automatically push persisted LLM config on connect.
            if let Ok(Some(llm_cfg)) = state.db.get_bot_llm_config(bot_id).await {
                let _ = out_tx.send(ProtocolEnvelope::new(
                    bot_id,
                    ProtocolPayload::LlmConfigUpdate(llm_cfg),
                ));
            }

            // Automatically push persisted knowledge docs on connect.
            if let Ok(injections) = state.db.list_all_knowledge_injections().await {
                for inj in injections {
                    let _ = out_tx.send(ProtocolEnvelope::new(
                        bot_id,
                        ProtocolPayload::InjectKnowledge(inj),
                    ));
                }
            }

            state.broadcast_ui(
                "bot_connected",
                Some(bot_id.to_string()),
                json!({
                    "pid": pid,
                    "hello": hello
                }),
            );
        }

        ProtocolPayload::Ping { nonce } => {
            let _ = out_tx.send(ProtocolEnvelope::new(bot_id, ProtocolPayload::Pong { nonce }));
        }

        ProtocolPayload::Pong { .. } => {}

        ProtocolPayload::StateChanged(evt) => {
            state
                .supervisor
                .update_on_state_changed(bot_id, evt.state)
                .await;
            if let Ok(val) = serde_json::to_value(&evt) {
                state.broadcast_ui("state_changed", Some(bot_id.to_string()), val);
            }
        }

        ProtocolPayload::CommandAck(ack) => {
            if let Ok(val) = serde_json::to_value(&ack) {
                state.broadcast_ui("command_ack", Some(bot_id.to_string()), val);
            }
        }

        ProtocolPayload::Telemetry(frame) => {
            state
                .supervisor
                .update_on_telemetry(bot_id, frame.clone())
                .await;

            // Ensure the active ONNX checkpoint (e.g., v0-init) has its real path recorded in SQLite.
            let _ = state
                .db
                .ensure_checkpoint_recorded(
                    bot_id,
                    &frame.active_onnx_version,
                    &frame.active_onnx_path,
                    true,
                )
                .await;

            if let Err(err) = state
                .db
                .insert_telemetry(bot_id, &frame, env.timestamp_ms)
                .await
            {
                warn!(bot_id = %bot_id, error = %err, "failed to persist telemetry frame");
            }

            if let Ok(val) = serde_json::to_value(&frame) {
                state.broadcast_ui("telemetry", Some(bot_id.to_string()), val);
            }
        }

        ProtocolPayload::TrainingProgress(progress) => {
            if let Some(ckpt) = &progress.produced_checkpoint {
                if let Err(err) = state.db.upsert_checkpoint(bot_id, ckpt, false).await {
                    warn!(bot_id = %bot_id, error = %err, "failed to persist produced checkpoint");
                }
            }
            if let Ok(val) = serde_json::to_value(&progress) {
                state.broadcast_ui("training_progress", Some(bot_id.to_string()), val);
            }
        }

        ProtocolPayload::CheckpointSwapped(swapped) => {
            state
                .supervisor
                .update_on_checkpoint_swapped(bot_id, swapped.active_version.clone())
                .await;
            if let Err(err) = state
                .db
                .set_active_checkpoint(bot_id, &swapped.active_version, &swapped.onnx_path)
                .await
            {
                warn!(bot_id = %bot_id, error = %err, "failed to update active checkpoint");
            }
            if let Ok(val) = serde_json::to_value(&swapped) {
                state.broadcast_ui("checkpoint_swapped", Some(bot_id.to_string()), val);
            }
        }

        ProtocolPayload::ChatReply {
            sender,
            user_message,
            bot_reply,
            directive,
            latency_ms,
            backend,
        } => {
            state.broadcast_ui(
                "chat_reply",
                Some(bot_id.to_string()),
                json!({
                    "sender": sender,
                    "user_message": user_message,
                    "bot_reply": bot_reply,
                    "directive": directive,
                    "latency_ms": latency_ms,
                    "backend": backend
                }),
            );
        }

        ProtocolPayload::SyncMind(mut mind) => {
            mind.bot_id = bot_id.to_string();
            if mind.updated_at_ms == 0 {
                mind.updated_at_ms = now_ms();
            }
            if let Err(err) = state.db.upsert_bot_mind(&mind).await {
                warn!(bot_id = %bot_id, error = %err, "failed to persist synced bot mind");
            }
            if let Ok(val) = serde_json::to_value(&mind) {
                state.broadcast_ui("mind_updated", Some(bot_id.to_string()), val);
            }
        }

        other => {
            debug!(bot_id = %bot_id, payload = ?other, "ignoring manager-bound-only payload from bot");
        }
    }
}

// ---------- Dashboard UI Broadcast WebSocket (/ws/ui) ----------

async fn ws_ui_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ui_ws(socket, state))
}

async fn handle_ui_ws(socket: WebSocket, state: Arc<AppState>) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut ui_rx = state.ui_tx.subscribe();

    loop {
        tokio::select! {
            evt = ui_rx.recv() => {
                match evt {
                    Ok(ev) => {
                        if let Ok(text) = serde_json::to_string(&ev) {
                            if ws_tx.send(Message::Text(text.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        debug!(skipped, "UI WebSocket client lagged behind broadcast channel");
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            incoming = ws_rx.next() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(data))) => {
                        if ws_tx.send(Message::Pong(data)).await.is_err() {
                            break;
                        }
                    }
                    Some(Err(_)) => break,
                    _ => {}
                }
            }
        }
    }
}
