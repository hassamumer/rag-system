#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT_ROOT"

if [ ! -f ".env" ]; then
  echo ".env file not found. Create one based on .env.example before running."
  exit 1
fi

export $(grep -v '^#' .env | xargs -d '\n' || true)

streamlit run ui/streamlit_app.py

