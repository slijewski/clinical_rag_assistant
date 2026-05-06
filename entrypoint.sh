#!/bin/bash
set -e

echo "🔍 Checking Ollama status at http://ollama:11434..."

until curl -s http://ollama:11434 > /dev/null; do
  echo "⏳ Ollama is still starting... waiting 2s"
  sleep 2
done

echo "✅ Ollama is up! Pulling model gemma4:e2b..."
curl -X POST http://ollama:11434/api/pull -d '{"name": "gemma4:e2b"}'

echo "🗂️ Running data ingestion..."
python src/ingestion.py

echo "🚀 Starting Streamlit application..."
streamlit run app.py --server.port=8501 --server.address=0.0.0.0