import copy
import hashlib
import hmac
import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from omegaconf import OmegaConf
from pydantic import BaseModel

# Load .env variables into os.environ before OmegaConf resolves them
load_dotenv()


def load_config_json(filepath: str) -> Any:
    """Loads a JSON file via OmegaConf and resolves all ${oc.env:...} interpolations."""
    cfg = OmegaConf.load(filepath)
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


# ---------------------------------------------------------------------------
# Load & Resolve All Configs
# ---------------------------------------------------------------------------
APP_CONFIG = load_config_json("config/config.json")
MODELS_LIST_RESPONSE = load_config_json("config/models.json")
PROVIDERS = load_config_json("config/providers.json")
AUTHENTICATORS = load_config_json("config/authenticators.json")
ROUTER_RESPONSE_FORMAT = load_config_json("config/router_schema.json")
SERVICES = load_config_json("config/services.json")
SERVICES_MAP = load_config_json("config/services_mapping.json")

SERVER_HOST: str = APP_CONFIG["host"]
SERVER_PORT: int = int(APP_CONFIG["port"])
ROUTER_MODEL: str = APP_CONFIG["router_model_id"]
SYSTEM_PROMPT: str = APP_CONFIG["router_system_prompt"]
WEBHOOK_SECRET: str = APP_CONFIG["webhook_secret"]
WEBHOOK_MAX_AGE_SECONDS: int = int(APP_CONFIG["webhook_max_age_seconds"])

# Semantic Router Config
SEMANTIC_ROUTER_ENABLED: bool = bool(APP_CONFIG.get("semantic_router_enabled", False))
SEMANTIC_ROUTER_THRESHOLD: float = float(
    APP_CONFIG.get("semantic_router_threshold", 0.85)
)
SEMANTIC_ROUTER_MODEL: Optional[str] = APP_CONFIG.get("semantic_router_model_id")
INTENT_SAMPLES_PATH: str = APP_CONFIG.get(
    "intent_samples_path", "config/intent_samples.json"
)

# ---------------------------------------------------------------------------
# Logging & Base Application Config
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("rag-proxy")

# ---------------------------------------------------------------------------
# In-Memory Storage
# ---------------------------------------------------------------------------
SESSION_TOKEN_STORE: Dict[str, Dict[str, Any]] = {}
# Maps route_name -> List of L2-normalized embedding vectors
SEMANTIC_INTENT_VECTORS: Dict[str, List[List[float]]] = {}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class AuthWebhookPayload(BaseModel):
    session_id: str
    access_token: str
    refresh_token: Optional[str] = None
    expires_in: int
    route: Optional[str] = None
    authenticator: Optional[str] = None


# ---------------------------------------------------------------------------
# Ingress Routing Configuration & Multi-Provider Resolution
# ---------------------------------------------------------------------------
AVAILABLE_MODELS: List[str] = [
    m["id"] for m in MODELS_LIST_RESPONSE.get("data", []) if "id" in m
]
if not AVAILABLE_MODELS:
    raise ValueError("config/models.json must contain at least one model with an 'id'.")

ALLOWED_MODEL_IDS: Set[str] = set(AVAILABLE_MODELS)
if ROUTER_MODEL not in ALLOWED_MODEL_IDS:
    raise ValueError(
        f"router_model_id '{ROUTER_MODEL}' from config/config.json is not defined in config/models.json"
    )

if SEMANTIC_ROUTER_ENABLED:
    if not SEMANTIC_ROUTER_MODEL:
        raise ValueError(
            "semantic_router_enabled is True, but 'semantic_router_model_id' is missing in config/config.json"
        )
    if SEMANTIC_ROUTER_MODEL not in ALLOWED_MODEL_IDS:
        raise ValueError(
            f"semantic_router_model_id '{SEMANTIC_ROUTER_MODEL}' is not defined in config/models.json"
        )

# Map each model_id -> {"url": ..., "headers": ...} based on its 'owned_by' provider
MODEL_PROVIDERS: Dict[str, Dict[str, Any]] = {}
for m in MODELS_LIST_RESPONSE.get("data", []):
    model_id = m.get("id")
    owner = m.get("owned_by")
    if not model_id:
        continue
    if owner not in PROVIDERS:
        raise ValueError(
            f"Model '{model_id}' references unknown provider '{owner}' not found in config/providers.json"
        )
    provider_cfg = PROVIDERS[owner]
    provider_url = provider_cfg.get("url")
    if not provider_url:
        raise ValueError(f"Provider '{owner}' in config/providers.json is missing 'url'.")
    api_key_env = provider_cfg.get("api_key_env")
    api_key = os.getenv(api_key_env, "") if api_key_env else ""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    MODEL_PROVIDERS[model_id] = {
        "provider": owner,
        "url": provider_url,
        "headers": headers,
    }


def get_provider_target(model: str) -> Tuple[str, Dict[str, str]]:
    """Resolves the upstream chat completions URL and auth headers for a given model."""
    target = MODEL_PROVIDERS[model]
    return target["url"], target["headers"]


def get_embedding_target(model: str) -> Tuple[str, Dict[str, str]]:
    """Resolves the OpenAI-compatible /v1/embeddings URL and auth headers for a given model."""
    target = MODEL_PROVIDERS[model]
    chat_url: str = target["url"]
    if chat_url.endswith("/chat/completions"):
        embed_url = chat_url[: -len("/chat/completions")] + "/embeddings"
    else:
        parsed = urlparse(chat_url)
        embed_url = urlunparse(parsed._replace(path="/v1/embeddings"))
    return embed_url, target["headers"]


# ---------------------------------------------------------------------------
# Semantic Router Embedding & Filtering Helpers
# ---------------------------------------------------------------------------
def _normalize_vector(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def _cosine_similarity(norm_vec_a: List[float], norm_vec_b: List[float]) -> float:
    """Dot product of two L2-normalized vectors equals cosine similarity."""
    return sum(a * b for a, b in zip(norm_vec_a, norm_vec_b))


async def compute_embeddings(texts: List[str], model: str) -> List[List[float]]:
    """Calls the OpenAI-compatible /v1/embeddings endpoint and returns normalized vectors."""
    if not texts:
        return []
    embed_url, headers = get_embedding_target(model)
    payload = {"model": model, "input": texts}
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(embed_url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    sorted_items = sorted(data.get("data", []), key=lambda item: item["index"])
    return [_normalize_vector(item["embedding"]) for item in sorted_items]


async def initialize_semantic_router() -> None:
    """Loads intent samples and populates SEMANTIC_INTENT_VECTORS in memory at startup."""
    if not SEMANTIC_ROUTER_ENABLED or not SEMANTIC_ROUTER_MODEL:
        logger.info("Semantic router is disabled.")
        return

    intent_samples: Dict[str, List[str]] = load_config_json(INTENT_SAMPLES_PATH)
    SEMANTIC_INTENT_VECTORS.clear()

    total_samples = 0
    for route, samples in intent_samples.items():
        if not samples:
            continue
        vectors = await compute_embeddings(samples, SEMANTIC_ROUTER_MODEL)
        SEMANTIC_INTENT_VECTORS[route] = vectors
        total_samples += len(vectors)

    logger.info(
        "Semantic router initialized: model=%s threshold=%.2f routes=%d total_samples=%d",
        SEMANTIC_ROUTER_MODEL,
        SEMANTIC_ROUTER_THRESHOLD,
        len(SEMANTIC_INTENT_VECTORS),
        total_samples,
    )


async def filter_router_schema(user_text: str) -> Dict[str, Any]:
    """
    Compares user_text embedding against stored sample embeddings.
    If one or more routes meet or exceed SEMANTIC_ROUTER_THRESHOLD, removes all
    low-matched entries from decision.anyOf in the JSON Schema.
    """
    if (
        not SEMANTIC_ROUTER_ENABLED
        or not SEMANTIC_ROUTER_MODEL
        or not SEMANTIC_INTENT_VECTORS
        or not user_text.strip()
    ):
        return ROUTER_RESPONSE_FORMAT

    try:
        query_vecs = await compute_embeddings([user_text], SEMANTIC_ROUTER_MODEL)
        if not query_vecs:
            return ROUTER_RESPONSE_FORMAT
        query_vec = query_vecs[0]
    except Exception as exc:
        logger.warning(
            "Semantic embedding failed (%s); falling back to full router schema.", exc
        )
        return ROUTER_RESPONSE_FORMAT

    matched_routes: Set[str] = set()
    route_scores: Dict[str, float] = {}

    for route, sample_vecs in SEMANTIC_INTENT_VECTORS.items():
        max_sim = max(_cosine_similarity(query_vec, s_vec) for s_vec in sample_vecs)
        route_scores[route] = round(max_sim, 4)
        if max_sim >= SEMANTIC_ROUTER_THRESHOLD:
            matched_routes.add(route)

    logger.info(
        "Semantic router scores=%s | threshold=%.2f | matched_routes=%s",
        route_scores,
        SEMANTIC_ROUTER_THRESHOLD,
        list(matched_routes),
    )

    if not matched_routes:
        return ROUTER_RESPONSE_FORMAT

    filtered_format = copy.deepcopy(ROUTER_RESPONSE_FORMAT)
    any_of_list: List[Dict[str, Any]] = (
        filtered_format.get("json_schema", {})
        .get("schema", {})
        .get("properties", {})
        .get("decision", {})
        .get("anyOf", [])
    )

    pruned_any_of = []
    for option in any_of_list:
        route_enum = (
            option.get("properties", {}).get("route", {}).get("enum", [])
        )
        if any(r in matched_routes for r in route_enum):
            pruned_any_of.append(option)

    if pruned_any_of:
        filtered_format["json_schema"]["schema"]["properties"]["decision"][
            "anyOf"
        ] = pruned_any_of

    return filtered_format


# ---------------------------------------------------------------------------
# FastAPI Lifespan & App Setup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialize_semantic_router()
    yield


app = FastAPI(title="Enterprise OpenAI-Compatible RAG Proxy", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Derive route -> login URL mapping from SERVICES_MAP and AUTHENTICATORS
AUTH_REQUIRED_ROUTES: Dict[str, str] = {}
for route, cfg in SERVICES_MAP.items():
    auth_name = cfg.get("authenticator")
    if auth_name:
        if auth_name not in AUTHENTICATORS:
            raise ValueError(
                f"Route '{route}' references unknown authenticator '{auth_name}' not found in authenticators.json"
            )
        AUTH_REQUIRED_ROUTES[route] = AUTHENTICATORS[auth_name]

# Map each route directly to its service URL (skips routes where service is null)
ROUTE_TO_WEBHOOK: Dict[str, str] = {}
for route, cfg in SERVICES_MAP.items():
    service_name = cfg.get("service")
    if service_name:
        if service_name not in SERVICES:
            raise ValueError(
                f"Route '{route}' references unknown service '{service_name}' not found in services.json"
            )
        ROUTE_TO_WEBHOOK[route] = SERVICES[service_name]


def build_router_system_prompt(allowed_routes: Optional[Set[str]] = None) -> str:
    """Builds a clean stateless system prompt with route-to-service mappings (excluding '@bot')."""
    route_descriptions = {
        route: (cfg.get("service") or "direct_llm")
        for route, cfg in SERVICES_MAP.items()
        if route != "@bot" and (allowed_routes is None or route in allowed_routes)
    }
    return (
        f"{SYSTEM_PROMPT.strip()}\n"
        f"Available Routes Mapping: {json.dumps(route_descriptions)}"
    )


# ---------------------------------------------------------------------------
# Auth, Session & JWT Helpers
# ---------------------------------------------------------------------------
def get_auth_scope(
    route: Optional[str] = None, authenticator: Optional[str] = None
) -> str:
    """Groups routes/authenticators that share the exact same login URL under one token scope."""
    if authenticator and authenticator in AUTHENTICATORS:
        return AUTHENTICATORS[authenticator]
    if route and route in AUTH_REQUIRED_ROUTES:
        return AUTH_REQUIRED_ROUTES[route]
    return "default"


def _make_store_key(
    session_id: str,
    route: Optional[str] = None,
    authenticator: Optional[str] = None,
) -> str:
    return f"{session_id}::{get_auth_scope(route=route, authenticator=authenticator)}"


def resolve_session_id(
    body: Dict[str, Any],
    x_session_id: Optional[str] = None,
    authorization: Optional[str] = None,
) -> str:
    """Resolves session_id from body['user'] -> X-Session-ID -> Bearer token -> default."""
    bearer_session = None
    if authorization and authorization.startswith("Bearer "):
        token_val = authorization.removeprefix("Bearer ").strip()
        if token_val and token_val != "ollama":
            bearer_session = token_val
    return body.get("user") or x_session_id or bearer_session or "default_session"


def get_valid_access_token(
    session_id: str, route: Optional[str] = None
) -> Optional[str]:
    """Returns a non-expired access_token for (session_id, route), or None if missing/expired."""
    store_key = _make_store_key(session_id, route=route)
    token_data = SESSION_TOKEN_STORE.get(store_key)
    if not token_data:
        return None
    if time.time() >= token_data.get("expires_at", 0):
        SESSION_TOKEN_STORE.pop(store_key, None)
        return None
    return token_data.get("access_token")


def resolve_bearer_header(
    incoming_auth_header: Optional[str],
    session_id: str,
    route: Optional[str] = None,
) -> Optional[str]:
    """Resolves the Authorization header to propagate downstream."""
    if incoming_auth_header and incoming_auth_header.startswith("Bearer "):
        token_val = incoming_auth_header.removeprefix("Bearer ").strip()
        if token_val and token_val not in (
            "ollama",
            "sk-no-key-required",
            "null",
            "undefined",
        ):
            return incoming_auth_header
    stored_token = get_valid_access_token(session_id, route)
    logger.info(
        "Session %s (route=%s) stored_token found: %s",
        session_id,
        route,
        bool(stored_token),
    )
    if stored_token:
        return f"Bearer {stored_token}"
    return None


def build_login_portal_url(session_id: str, route: str) -> str:
    """Builds the route-specific Auth Web Server URL with session_id, route, and authenticator params."""
    base_url = AUTH_REQUIRED_ROUTES[route]
    authenticator = SERVICES_MAP[route].get("authenticator")
    parsed = urlparse(base_url)
    query_params = dict(parse_qsl(parsed.query))
    query_params["session_id"] = session_id
    query_params["route"] = route
    if authenticator:
        query_params["authenticator"] = authenticator
    updated_query = urlencode(query_params)
    return urlunparse(parsed._replace(query=updated_query))


def verify_webhook_signature(
    raw_body: bytes,
    timestamp_header: Optional[str],
    signature_header: Optional[str],
) -> None:
    """Verifies webhook freshness and HMAC-SHA256 signature to prevent replay and tampering."""
    if not timestamp_header or not signature_header:
        raise HTTPException(
            status_code=401,
            detail="Missing X-Webhook-Timestamp or X-Webhook-Signature header.",
        )
    try:
        webhook_ts = int(timestamp_header)
    except ValueError:
        raise HTTPException(
            status_code=401, detail="Invalid X-Webhook-Timestamp format."
        )
    now = int(time.time())
    if abs(now - webhook_ts) > WEBHOOK_MAX_AGE_SECONDS:
        raise HTTPException(
            status_code=401, detail="Webhook timestamp expired (replay rejected)."
        )
    signed_payload = f"{timestamp_header}.".encode("utf-8") + raw_body
    expected_sig = hmac.new(
        WEBHOOK_SECRET.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_sig, signature_header):
        raise HTTPException(status_code=401, detail="Invalid webhook signature.")


def store_session_tokens(payload: AuthWebhookPayload) -> None:
    """Persists session tokens scoped by (session_id, route/authenticator) with an expiration buffer."""
    store_key = _make_store_key(
        payload.session_id,
        route=payload.route,
        authenticator=payload.authenticator,
    )
    SESSION_TOKEN_STORE[store_key] = {
        "access_token": payload.access_token,
        "refresh_token": payload.refresh_token,
        "expires_at": time.time() + payload.expires_in - 10,
    }


# ---------------------------------------------------------------------------
# Auth Webhook Router
# ---------------------------------------------------------------------------
auth_router = APIRouter(prefix="/webhook", tags=["auth"])


@auth_router.post("/auth-completed")
async def auth_completed_webhook(
    request: Request,
    x_webhook_timestamp: Optional[str] = Header(
        default=None, alias="X-Webhook-Timestamp"
    ),
    x_webhook_signature: Optional[str] = Header(
        default=None, alias="X-Webhook-Signature"
    ),
):
    """Receives session tokens from an Auth Web Server upon successful login."""
    raw_body = await request.body()
    verify_webhook_signature(raw_body, x_webhook_timestamp, x_webhook_signature)
    payload = AuthWebhookPayload.model_validate_json(raw_body)
    store_session_tokens(payload)
    logger.info(
        "Webhook received: stored tokens for session_id=%s route=%s authenticator=%s (expires_in=%ss)",
        payload.session_id,
        payload.route,
        payload.authenticator,
        payload.expires_in,
    )
    return {
        "status": "ok",
        "session_id": payload.session_id,
        "route": payload.route,
        "authenticator": payload.authenticator,
    }


app.include_router(auth_router)


def enrich_decision_with_metadata(
    decision_payload: Dict[str, Any],
    session_id: str,
    model: str,
) -> Dict[str, Any]:
    """Enriches the LLM's structured routing JSON with request metadata."""
    decision = decision_payload.get("decision", {})
    route = decision.get("route")
    route_cfg = SERVICES_MAP.get(route, {})
    target_webhook = ROUTE_TO_WEBHOOK.get(route)
    return {
        **decision_payload,
        "metadata": {
            "request_id": f"req-{uuid.uuid4().hex}",
            "timestamp": int(time.time()),
            "session_id": session_id,
            "model": model,
            "provider": MODEL_PROVIDERS[model]["provider"],
            "service": route_cfg.get("service"),
            "authenticator": route_cfg.get("authenticator"),
            "target_webhook": target_webhook,
        },
    }


async def dispatch_to_webhook(
    enriched_payload: Dict[str, Any],
    auth_header: Optional[str] = None,
) -> Dict[str, Any]:
    """Forwards the enriched structured routing payload and propagates JWT to its mapped webhook."""
    decision = enriched_payload.get("decision", {})
    route = decision.get("route")
    webhook_url = enriched_payload.get("metadata", {}).get("target_webhook")
    if not webhook_url:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported or unconfigured webhook for route: {route}",
        )
    headers: Dict[str, str] = {}
    if auth_header:
        headers["Authorization"] = auth_header
    logger.info(
        "Dispatching route=%s to webhook=%s (auth_propagated=%s)",
        route,
        webhook_url,
        bool(auth_header),
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        webhook_resp = await client.post(
            webhook_url, json=enriched_payload, headers=headers
        )
        webhook_resp.raise_for_status()
        return webhook_resp.json()


# ---------------------------------------------------------------------------
# OpenAI Response Formatting Helpers
# ---------------------------------------------------------------------------
def format_openai_chat_completion(content: str, model: str) -> Dict[str, Any]:
    now = int(time.time())
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def stream_openai_text(content: str, model: str) -> AsyncGenerator[str, None]:
    """Emits a synthetic OpenAI SSE stream."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    now = int(time.time())
    first_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": now,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": None,
            }
        ],
    }
    stop_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": now,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(first_chunk)}\n\n"
    yield f"data: {json.dumps(stop_chunk)}\n\n"
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# OpenAI-Compatible Endpoints
# ---------------------------------------------------------------------------
@app.get("/v1/models")
async def list_models():
    """OpenAI-compatible models endpoint serving directly from config/models.json."""
    return MODELS_LIST_RESPONSE


async def generate_direct_llm_response(
    messages: List[Dict[str, Any]],
    model: str,
    stream: bool,
):
    """Forwards the conversation directly to the model's mapped LLM provider."""
    provider_url, llm_headers = get_provider_target(model)
    payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    logger.info(
        "Direct LLM call -> model=%s provider=%s url=%s",
        model,
        MODEL_PROVIDERS[model]["provider"],
        provider_url,
    )
    if stream:

        async def sse_generator() -> AsyncGenerator[str, None]:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST", provider_url, json=payload, headers=llm_headers
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if line:
                            yield f"{line}\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(provider_url, json=payload, headers=llm_headers)
        resp.raise_for_status()
        data = resp.json()
        answer = data["choices"][0]["message"]["content"]
        return JSONResponse(content=format_openai_chat_completion(answer, model))


async def generate_rag_response(
    messages: List[Dict[str, Any]],
    context: str,
    model: str,
    stream: bool,
):
    """Sends the original user conversation along with webhook context to the model's provider."""
    provider_url, llm_headers = get_provider_target(model)
    rag_system_prompt = (
        "You are a helpful assistant. Answer the user's latest request based strictly "
        "on the provided context below. Do not invent facts outside the context.\n\n"
        f"Context:\n{context}"
    )
    rag_messages = [{"role": "system", "content": rag_system_prompt}, *messages]
    payload = {
        "model": model,
        "messages": rag_messages,
        "stream": stream,
    }
    logger.info(
        "RAG synthesis call -> model=%s provider=%s url=%s",
        model,
        MODEL_PROVIDERS[model]["provider"],
        provider_url,
    )
    if stream:

        async def sse_generator() -> AsyncGenerator[str, None]:
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST", provider_url, json=payload, headers=llm_headers
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if line:
                            yield f"{line}\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(provider_url, json=payload, headers=llm_headers)
        resp.raise_for_status()
        data = resp.json()
        answer = data["choices"][0]["message"]["content"]
        return JSONResponse(content=format_openai_chat_completion(answer, model))


@app.post("/v1/chat/completions")
async def openai_chat_completions(
    request: Request,
    x_session_id: Optional[str] = Header(default=None, alias="X-Session-ID"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
):
    """OpenAI-compatible chat completions proxy acting as a stateless ingress router."""
    body: Dict[str, Any] = await request.json()
    messages: List[Dict[str, Any]] = body.get("messages", [])
    stream: bool = bool(body.get("stream", False))
    requested_model: Optional[str] = body.get("model")

    if not requested_model:
        raise HTTPException(
            status_code=400,
            detail="Missing required field 'model' in request payload.",
        )
    if requested_model not in ALLOWED_MODEL_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{requested_model}' is not supported. Allowed models: {AVAILABLE_MODELS}",
        )

    session_id = resolve_session_id(body, x_session_id, authorization)

    # 1. Route any '/' message directly to "@bot"; otherwise classify via ROUTER_MODEL
    last_content = messages[-1].get("content", "") if messages else ""
    is_bot_command = (
        bool(messages)
        and messages[-1].get("role") == "user"
        and isinstance(last_content, str)
        and last_content.strip().startswith("/")
    )

    if is_bot_command:
        if "@bot" not in SERVICES_MAP:
            raise HTTPException(
                status_code=500,
                detail="Bot command received, but '@bot' is not configured in services_mapping.json.",
            )
        decision_payload = {
            "decision": {
                "route": "@bot",
                "query": last_content.strip(),
            },
            "response_mode": "final",
        }
    else:
        router_url, router_headers = get_provider_target(ROUTER_MODEL)
        user_query = last_content if isinstance(last_content, str) else ""
        active_response_format = await filter_router_schema(user_query)

        # Extract the remaining active routes from the filtered schema to keep the system prompt aligned
        active_any_of = (
            active_response_format.get("json_schema", {})
            .get("schema", {})
            .get("properties", {})
            .get("decision", {})
            .get("anyOf", [])
        )
        allowed_routes = {
            r
            for opt in active_any_of
            for r in opt.get("properties", {}).get("route", {}).get("enum", [])
        }

        system_prompt = build_router_system_prompt(allowed_routes or None)
        augmented_messages = [{"role": "system", "content": system_prompt}, *messages]
        forward_payload = {
            **body,
            "model": ROUTER_MODEL,
            "messages": augmented_messages,
            "stream": False,
            "response_format": active_response_format,
        }
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            llm_provider_resp = await client.post(
                router_url, json=forward_payload, headers=router_headers
            )
            llm_provider_resp.raise_for_status()
            llm_provider_data = llm_provider_resp.json()

        raw_decision = llm_provider_data["choices"][0]["message"]["content"]
        decision_payload = json.loads(raw_decision)

    route = decision_payload.get("decision", {}).get("route")
    response_mode = decision_payload.get("response_mode", "final")

    if route not in SERVICES_MAP:
        raise HTTPException(status_code=400, detail=f"Unknown route extracted: {route}")

    # 2. Enrich obtained JSON with request metadata (records the user's requested_model)
    enriched_payload = enrich_decision_with_metadata(
        decision_payload=decision_payload,
        session_id=session_id,
        model=requested_model,
    )

    # 3. Enforce authentication ONLY if the resolved route specifies an authenticator
    auth_header: Optional[str] = None
    if route in AUTH_REQUIRED_ROUTES:
        auth_header = resolve_bearer_header(authorization, session_id, route)
        if not auth_header:
            login_url = build_login_portal_url(session_id, route)
            login_msg = (
                f"Authentication required for route '{route}' (session '{session_id}'). "
                f"Please log in via our Auth Portal here:\n{login_url}"
            )
            if stream:
                return StreamingResponse(
                    stream_openai_text(login_msg, requested_model),
                    media_type="text/event-stream",
                )
            return JSONResponse(
                content=format_openai_chat_completion(login_msg, requested_model)
            )

    # 4. If the route has no downstream service (e.g., general_chat where service is null), answer directly
    service_name = SERVICES_MAP[route].get("service")
    if service_name is None:
        return await generate_direct_llm_response(
            messages=messages,
            model=requested_model,
            stream=stream,
        )

    # 5. Dispatch enriched JSON (and JWT if required) to the mapped webhook
    try:
        webhook_result = await dispatch_to_webhook(
            enriched_payload, auth_header=auth_header
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401 and route in AUTH_REQUIRED_ROUTES:
            login_url = build_login_portal_url(session_id, route)
            login_msg = (
                f"Authentication required or token expired for route '{route}' "
                f"(session '{session_id}'). Please log in via our Auth Portal here:\n{login_url}"
            )
            if stream:
                return StreamingResponse(
                    stream_openai_text(login_msg, requested_model),
                    media_type="text/event-stream",
                )
            return JSONResponse(
                content=format_openai_chat_completion(login_msg, requested_model)
            )
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Downstream webhook error: {exc.response.text}",
        )

    # 6. Handle webhook response according to LLM's response_mode ('rag' vs 'final')
    if response_mode == "rag":
        context_data = json.dumps(webhook_result, indent=2, ensure_ascii=False)
        return await generate_rag_response(
            messages=messages,
            context=context_data,
            model=requested_model,
            stream=stream,
        )

    final_content = json.dumps(webhook_result, indent=2, ensure_ascii=False)
    if stream:
        return StreamingResponse(
            stream_openai_text(final_content, requested_model),
            media_type="text/event-stream",
        )
    return JSONResponse(
        content=format_openai_chat_completion(final_content, requested_model)
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
