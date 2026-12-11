# AI Router Services

BLAZ: A security-first AI orchestrator where verified users, bots, and models play in sync—enforcing auth, strict JSON schemas, and RAG to execute safe microservice actions.

## Components

- `auth_server_simple.py` — lightweight demo authentication server
- `auth_server_keycloak.py` — Keycloak/OIDC authentication server
- `rag_server.py` — RAG and routed API service
- `wh.py` and `whk.py` — webhook handlers
- `index.html` — browser interface
- `config/` — model, provider, route, and service configuration

## Setup

Create a virtual environment and install the Python dependencies used by the services. Copy `config/.env.example` to `config/.env`, then replace the example secrets and API key values.

Run services as needed, for example:

```bash
python rag_server.py
python auth_server_simple.py
```

## Configuration

Environment variables used by the project include:

- `HOST`
- `PORT`
- `WEBHOOK_SECRET`
- `OPENAI_API_KEY`
- `KC_CLIENT_SECRET` for Keycloak mode

Never commit real credentials or local environment files.

## Model artifact

The local `e5-small-onnx-int8/` model directory is intentionally excluded because it contains a large ONNX file. Download or place the model artifact in the project root before running embedding-dependent features.
