#!/usr/bin/env bash
# pnpm dev のエントリポイント。
#
# demo-api の前提（uv / LLM_PROVIDER と EMBEDDING_PROVIDER に対応する API キー /
# ANSWER_AGENT_MODEL_NAME / 教材索引）が揃っていれば demo-api + learning-app を同時起動し、
# 揃っていなければ案内を表示して MSW モックモード（Phase 1 と同じ）で learning-app のみを起動する。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEMO_API_DIR="$ROOT/apps/demo-api"
DEMO_API_PORT="${DEMO_API_PORT:-8001}"
INDEX_DB_PATH="${INDEX_DB_PATH:-$DEMO_API_DIR/data/index.sqlite}"

missing=()

if ! command -v uv >/dev/null 2>&1; then
  missing+=("uv がインストールされていません（https://docs.astral.sh/uv/ 参照）")
else
  # 設定はサーバと同じコード（AgentSettings）で確かめ、.env の解釈を食い違わせない
  # --no-build で依存の build script を実行しない（workspace のメンバーは uv 0.12.10 以降ならビルドされる）
  check_stderr="$(mktemp)"
  if ! llm_provider="$(cd "$DEMO_API_DIR" && uv run --quiet --no-build python scripts/check_settings.py 2>"$check_stderr")"; then
    missing+=("$(printf '%s\n%s' "$llm_provider" "$(cat "$check_stderr")" | sed '/^$/d')")
  fi
  rm -f "$check_stderr"
fi
if [ ! -f "$INDEX_DB_PATH" ]; then
  missing+=("教材索引が見つかりません: $INDEX_DB_PATH（apps/demo-api/README.md の手順で生成）")
fi

if [ ${#missing[@]} -gt 0 ]; then
  echo "──────────────────────────────────────────────────────────"
  echo "demo-api の前提が揃っていないため、MSW モックモードで起動します。"
  echo "RAG agent つきで起動するには以下を解消してください:"
  for m in "${missing[@]}"; do
    printf '%s\n' "$m" | sed '1s/^/  - /; 2,$s/^/    /'
  done
  echo "──────────────────────────────────────────────────────────"
  exec pnpm --filter learning-app dev
fi

echo "demo-api (http://localhost:$DEMO_API_PORT, LLM_PROVIDER=$llm_provider) と learning-app を起動します..."

cleanup() {
  if [ -n "${DEMO_API_PID:-}" ] && kill -0 "$DEMO_API_PID" 2>/dev/null; then
    kill "$DEMO_API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

LEARNING_APP_PORT=5173
DEMO_API_URL="http://localhost:$DEMO_API_PORT"
if [ -n "${CODESPACE_NAME:-}" ] && [ -n "${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-}" ]; then
  # Codespaces ではブラウザが転送されたアドレスから learning-app だけを開く。API と教材ファイルは
  # 同じアドレスに向け、Vite の dev サーバーが demo-api へ中継する。demo-api のポートを公開せずに済み、CORS も要らない
  APP_ORIGIN="https://${CODESPACE_NAME}-${LEARNING_APP_PORT}.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}"
  export PUBLIC_BASE_URL="$APP_ORIGIN"
  export VITE_API_PROXY_TARGET="$DEMO_API_URL"
  API_BASE_URL="$APP_ORIGIN"
  echo "learning-app は $APP_ORIGIN で開きます"
else
  API_BASE_URL="$DEMO_API_URL"
fi

# システムプロンプト（packages/chat-core）や demo-api のコードを保存すると、demo-api を自動で再起動する
(
  cd "$DEMO_API_DIR"
  INDEX_DB_PATH="$INDEX_DB_PATH" exec uv run uvicorn "src.main:create_app" --factory --host 127.0.0.1 --port "$DEMO_API_PORT" \
    --reload --reload-dir src --reload-dir ../../packages/chat-core/src
) &
DEMO_API_PID=$!

# learning-app をローカル demo-api モードで起動
# 注意: apps/learning-app/.env.local に VITE_AUTH0_* が設定されていると
# Auth0 モードになるため、ローカル demo-api モードでは空にしておくこと。
# 別のポートに逃げると demo-api の CORS や Codespaces のアドレスと食い違うため、5173 が使用中なら起動を止める
VITE_API_BASE_URL="$API_BASE_URL" pnpm --filter learning-app dev --port "$LEARNING_APP_PORT" --strictPort
