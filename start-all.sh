#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CHECK_ONLY=0
FORCE_BUILD=0

for arg in "$@"; do
  case "$arg" in
    --check-only)
      CHECK_ONLY=1
      ;;
    --build)
      FORCE_BUILD=1
      ;;
    -h|--help)
      echo "Usage: $0 [--check-only] [--build]"
      echo "  --check-only  Build if needed, verify bot-engine --check-ready, and exit without starting the server"
      echo "  --build       Force cargo build --workspace before starting"
      echo "Env:"
      echo "  BOT_MANAGER_BIND  Bind address for bot-manager (default: 127.0.0.1:8787)"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

ENGINE_BIN="$ROOT_DIR/target/debug/bot-engine"
MANAGER_BIN="$ROOT_DIR/target/debug/bot-manager"

if [[ -x "$ROOT_DIR/target/release/bot-engine" && -x "$ROOT_DIR/target/release/bot-manager" && "$FORCE_BUILD" -eq 0 ]]; then
  ENGINE_BIN="$ROOT_DIR/target/release/bot-engine"
  MANAGER_BIN="$ROOT_DIR/target/release/bot-manager"
fi

if [[ "$FORCE_BUILD" -eq 1 || ! -x "$ENGINE_BIN" || ! -x "$MANAGER_BIN" ]]; then
  echo "[start-all] Building Rust workspace..."
  cargo build --workspace
  ENGINE_BIN="$ROOT_DIR/target/debug/bot-engine"
  MANAGER_BIN="$ROOT_DIR/target/debug/bot-manager"
fi

echo "[start-all] Verifying bot-engine runtime, ONNX roundtrip, and legitimacy guard..."
"$ENGINE_BIN" --check-ready

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[start-all] --check-only complete. Binaries verified:"
  echo "  bot-engine : $ENGINE_BIN"
  echo "  bot-manager: $MANAGER_BIN"
  exit 0
fi

BIND_ADDR="${BOT_MANAGER_BIND:-127.0.0.1:8787}"
DATA_DIR="${BOT_MANAGER_DATA_DIR:-$ROOT_DIR/data}"
DB_PATH="${BOT_MANAGER_DB_PATH:-$DATA_DIR/bot-manager.db}"
STATIC_DIR="$ROOT_DIR/bot-manager/static"

mkdir -p "$DATA_DIR"

echo "[start-all] Launching bot-manager at http://$BIND_ADDR"
exec "$MANAGER_BIN" \
  --bind "$BIND_ADDR" \
  --db-path "$DB_PATH" \
  --data-dir "$DATA_DIR" \
  --static-dir "$STATIC_DIR" \
  --engine-bin "$ENGINE_BIN"
