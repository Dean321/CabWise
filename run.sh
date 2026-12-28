#!/usr/bin/env bash
set -euo pipefail

# Always run from the repository root so .streamlit/config.toml is loaded
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${1:-8501}"

exec "$SCRIPT_DIR/.venv/bin/streamlit" run "$SCRIPT_DIR/app.py" \
  --server.address=127.0.0.1 \
  --server.port="$PORT" \
  --server.headless=true \
  --server.enableCORS=false \
  --server.enableXsrfProtection=false \
  --server.enableWebsocketCompression=false \
  --browser.gatherUsageStats=false
