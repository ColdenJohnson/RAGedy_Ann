# ragedy_ann

This repo now runs as a clean, isolated Docker Compose stack from the repository root.

## Services

- `db`: Postgres backing store for LiteLLM
- `litellm`: OpenAI-compatible proxy and spend tracking
- `open-webui`: user-facing chat and document UI

## Repo layout

- `compose.yaml`: canonical stack entrypoint
- `.env` / `.env.example`: single root-level runtime configuration
- `services/litellm/`: LiteLLM config
- `services/open-webui/`: Open WebUI customization area

## Start the stack

```bash
docker compose up -d
```

Use this from the repo root only. If you later add custom Dockerfiles for service patches, switch to:

```bash
docker compose up -d --build
```

## Required config

Runtime configuration now lives in the root [`.env`](/Users/colden/Documents/VSCode/RAGedy_Ann/.env) file. Start from [`.env.example`](/Users/colden/Documents/VSCode/RAGedy_Ann/.env.example).

Required LiteLLM values:

- `LITELLM_MASTER_KEY`
- `LITELLM_SALT_KEY`
- `OPENROUTER_API_KEY`

Open WebUI and OIDC settings also live in the same root `.env`.

If you want Open WebUI to come up already authenticated against LiteLLM with no UI-side API setup, set this in the root `.env` to the same shared value as `LITELLM_MASTER_KEY`:

```bash
OPENAI_API_KEY=...
```

The base URL is already wired to the internal Compose network as `http://litellm:4000/v1`.

This stack uses a fresh Compose project name and fresh named volumes, so it does not reuse the older LiteLLM or Open WebUI data volumes.

## Endpoints

- Open WebUI: http://localhost:3005
- LiteLLM admin/UI: http://localhost:4005/ui
- LiteLLM API: http://localhost:4005
- Postgres: internal only (not published to the host)
