# mc-ai-bot

Legitimate Minecraft Java Edition 26.2 AI PvP & gameplay bot workspace with continuous online reinforcement learning, natural-language chat understanding, and a web control plane.

## Workspace Crates

- **`bot-engine`** (`bot-engine/Cargo.toml`): Headless Minecraft 26.2 TCP/VarInt client, vanilla physics/knockback simulator, chunk-aware A* pathfinder, environmental & blast-geometry perception, Tier-1 1.9+ SMP/Crystal/Anchor combat engine, legitimate human-like motor/aim guards, and online RL trainer (`onnx` policy hot-swap).
- **`bot-manager`** (`bot-manager/Cargo.toml`): Axum HTTP/WebSocket fleet control plane, SQLite knowledge/RAG store, process supervisor, and dark-mode single-page dashboard (`bot-manager/static/`).
- **`mc-bot-protocol`** (`shared/protocol/rust/Cargo.toml`): Shared WebSocket/IPC protocol schema and generated Protobuf / TypeScript / Python / JSON Schema bindings (`shared/protocol/`).
- **`knowledge-base/`**: Markdown tactical guides and SQLite ingestion script (`ingest_all.py`).

## Quick Start

```bash
# Run the entire workspace test suite
cargo test --workspace

# Build and start bot-manager + web UI at http://127.0.0.1:8787
./start-all.sh
```

## Legitimacy & Anti-Cheat Compliance

`bot-engine` enforces strict vanilla client constraints via `LegitimacyGuard`:
- Maximum melee/interaction reach capped at vanilla bounds (`<= 3.0` blocks).
- Target perception gated on FOV (`90°`) and raytraced line-of-sight.
- Human-bounded angular turn speed, click variance, reaction latency, and authentic vanilla physics.

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

All workspace crates inherit `license = "MIT"` from the root `Cargo.toml`. Third-party Rust dependencies use permissive licenses (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`, `CDLA-Permissive-2.0`).

> **Disclaimer:** Not an official Minecraft product. Not approved by or associated with Mojang AB or Microsoft Corporation.
