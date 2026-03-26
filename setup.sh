#!/usr/bin/env bash
set -e

git submodule update --init --recursive

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example — please fill in your API keys, then re-run this script."
  exit 1
fi

docker compose up --build "$@"
