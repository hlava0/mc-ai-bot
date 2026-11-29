use mc_bot_protocol::protocol_json_schema;
use std::fs;
use std::path::PathBuf;

fn main() {
    let schema = protocol_json_schema();
    let json = serde_json::to_string_pretty(&schema).expect("pretty JSON schema");
    let out_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../schemas/protocol.schema.json"));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("create schema dir");
    }
    fs::write(&out_path, format!("{json}\n")).expect("write schema");
    println!("Wrote JSON schema to {}", out_path.display());
}
