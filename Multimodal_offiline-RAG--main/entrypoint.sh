#!/usr/bin/env bash
set -euo pipefail

echo "[entrypoint] Starting Multimodal RAG Streamlit app"

# If running inside compose with ollama service, ensure model pulled
if curl -sSf "${OLLAMA_HOST:-http://localhost:11434}" >/dev/null 2>&1; then
  echo "[entrypoint] Ollama reachable at ${OLLAMA_HOST:-http://localhost:11434}"
  if ! ollama list | grep -q "gemma3:1b"; then
    echo "[entrypoint] Pulling gemma3:1b model..."
    ollama pull gemma3:1b || echo "[entrypoint] Warning: could not pull gemma3:1b"
  fi
else
  echo "[entrypoint] Ollama NOT reachable; LLM calls may fail."
fi

# Create Chroma persistence directory if missing
mkdir -p "${CHROMA_PERSIST_DIR:-/app/chroma_store}"

# Launch Streamlit
exec streamlit run multimodal_chatbot.py --server.port=8501 --server.address=0.0.0.0
