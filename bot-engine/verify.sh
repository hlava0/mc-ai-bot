#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/4] Building bot-engine..."
cargo build -p bot-engine

echo "[2/4] Running cargo test -p bot-engine..."
cargo test -p bot-engine

echo "[3/4] Running --check-ready self-check..."
cargo run -p bot-engine -- --check-ready

TMP_DATA_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DATA_DIR}"' EXIT

echo "[4/4] Running --standalone-ticks 60..."
cargo run -p bot-engine -- --standalone-ticks 60 --data-dir "${TMP_DATA_DIR}"

echo "bot-engine verification complete."
