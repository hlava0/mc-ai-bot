use bot_engine::transport::{BotEngineRunner, EngineConfig};
use clap::Parser;
use mc_bot_protocol::CombatRuleset;
use std::path::PathBuf;
use std::process::ExitCode;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "bot-engine",
    version,
    about = "Legitimate non-cheating Minecraft Java Edition AI PvP & gameplay bot"
)]
struct Cli {
    #[arg(long, default_value = "bot-local-1")]
    bot_id: String,

    #[arg(long, default_value = "duelist-default")]
    profile_name: String,

    #[arg(long)]
    manager_ws: Option<String>,

    #[arg(long, default_value = "./data/bot-local-1")]
    data_dir: PathBuf,

    #[arg(long, default_value = "1.21.4")]
    mc_version: String,

    #[arg(long, default_value = "1.9+", value_parser = parse_ruleset)]
    ruleset: CombatRuleset,

    #[arg(long, default_value = "127.0.0.1")]
    server_host: String,

    #[arg(long, default_value_t = 25565)]
    server_port: u16,

    #[arg(long, default_value = "LegitPlayer")]
    auth_username: String,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    simulation: bool,

    #[arg(long, default_value_t = false)]
    no_simulation: bool,

    #[arg(long)]
    checkpoint: Option<PathBuf>,

    #[arg(long, default_value_t = 30)]
    tick_hz: u64,

    #[arg(long)]
    standalone_ticks: Option<u64>,

    #[arg(long, default_value_t = false)]
    check_ready: bool,
}

fn parse_ruleset(s: &str) -> Result<CombatRuleset, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1.8" | "1.8.9" | "era1_8" => Ok(CombatRuleset::Era1_8),
        "1.9+" | "1.9" | "1.20" | "1.21" | "1.21.4" | "era1_9_plus" => Ok(CombatRuleset::Era1_9Plus),
        other => Err(format!("Unsupported ruleset '{other}'; expected '1.8' or '1.9+'")),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    if cli.check_ready {
        let temp_dir = std::env::temp_dir().join(format!("mc-bot-check-{}", std::process::id()));
        match BotEngineRunner::verify_self_check(&temp_dir) {
            Ok(report) => {
                let _ = std::fs::remove_dir_all(&temp_dir);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{\"ok\":true}".into())
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&temp_dir);
                eprintln!("Self-check failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let simulation_mode = if cli.no_simulation {
        false
    } else {
        cli.simulation
    };

    let cfg = EngineConfig {
        bot_id: cli.bot_id,
        profile_name: cli.profile_name,
        manager_ws: cli.manager_ws,
        data_dir: cli.data_dir,
        mc_version: cli.mc_version,
        combat_ruleset: cli.ruleset,
        server_host: cli.server_host,
        server_port: cli.server_port,
        auth_username: cli.auth_username,
        simulation_mode,
        checkpoint_path: cli.checkpoint,
        tick_hz: cli.tick_hz,
        standalone_ticks: cli.standalone_ticks,
    };

    let mut runner = match BotEngineRunner::new(cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Failed to initialize bot-engine: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = runner.run().await {
        eprintln!("bot-engine runtime error: {e}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
