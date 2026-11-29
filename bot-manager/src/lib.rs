//! `bot-manager` control plane library: SQLite persistence, local RAG chunking & embedding,
//! isolated multi-bot process supervisor, and Axum REST + WebSocket server.

pub mod db;
pub mod knowledge;
pub mod server;
pub mod supervisor;

pub use db::{Database, DbError, KnowledgeDocSummary};
pub use server::{build_router, AppState};
pub use supervisor::{resolve_engine_binary, BotRuntimeSnapshot, Supervisor, SupervisorError, UiEvent};

use std::path::PathBuf;

/// Auto-detects the `bot-manager/static` directory containing `index.html`, `styles.css`, and `app.js`.
pub fn resolve_static_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }

    let candidates = [
        PathBuf::from("./bot-manager/static"),
        PathBuf::from("./static"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("static"),
    ];

    for cand in &candidates {
        if cand.join("index.html").is_file() {
            return cand.clone();
        }
    }

    candidates[0].clone()
}
