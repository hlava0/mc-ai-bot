use bot_manager::{build_router, resolve_static_dir, AppState, Database};
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use tokio::net::TcpListener;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "bot-manager",
    version,
    about = "Local fleet control plane, SQLite RAG knowledge store, and dashboard for bot-engine"
)]
struct Cli {
    /// HTTP/WebSocket bind address (overrides BOT_MANAGER_BIND; default: 127.0.0.1:8787)
    #[arg(long)]
    bind: Option<String>,

    /// Path to SQLite database file
    #[arg(long, default_value = "./data/bot-manager.db")]
    db_path: PathBuf,

    /// Base directory for per-bot isolated data directories
    #[arg(long, default_value = "./data")]
    data_dir: PathBuf,

    /// Directory containing static SPA files (auto-detected if omitted)
    #[arg(long)]
    static_dir: Option<PathBuf>,

    /// Explicit path to the `bot-engine` binary (auto-detected if omitted)
    #[arg(long)]
    engine_bin: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    let bind_str = cli
        .bind
        .or_else(|| {
            std::env::var("BOT_MANAGER_BIND")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "127.0.0.1:8787".to_string());

    let bind_addr: SocketAddr = match bind_str.parse() {
        Ok(a) => a,
        Err(err) => {
            error!(bind = %bind_str, error = %err, "invalid bind address");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = std::fs::create_dir_all(&cli.data_dir) {
        error!(path = %cli.data_dir.display(), error = %err, "failed to create data directory");
        return ExitCode::FAILURE;
    }

    let db = match Database::connect(&cli.db_path).await {
        Ok(db) => db,
        Err(err) => {
            error!(path = %cli.db_path.display(), error = %err, "failed to connect SQLite database");
            return ExitCode::FAILURE;
        }
    };

    let static_dir = resolve_static_dir(cli.static_dir);
    let state = AppState::new(
        db,
        cli.data_dir,
        static_dir.clone(),
        cli.engine_bin,
        bind_addr.to_string(),
    );

    let listener = match TcpListener::bind(bind_addr).await {
        Ok(l) => l,
        Err(err) => {
            error!(addr = %bind_addr, error = %err, "failed to bind TCP listener");
            return ExitCode::FAILURE;
        }
    };

    let local_addr = match listener.local_addr() {
        Ok(a) => a,
        Err(err) => {
            error!(error = %err, "failed to read bound socket address");
            return ExitCode::FAILURE;
        }
    };

    state.supervisor.set_ws_host_from_addr(local_addr).await;

    info!(
        url = %format!("http://{local_addr}"),
        static_dir = %static_dir.display(),
        engine_bin = %state.supervisor.engine_binary_path().display(),
        "bot-manager listening"
    );

    let router = build_router(state.clone());

    let shutdown_state = state.clone();
    let server_res = axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            info!("shutdown signal received; stopping all managed bot-engine processes");
            shutdown_state.supervisor.shutdown_all().await;
        })
        .await;

    state.supervisor.shutdown_all().await;

    if let Err(err) = server_res {
        error!(error = %err, "HTTP server terminated with error");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
