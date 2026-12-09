import base64
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse

# ---------------------------------------------------------------------------
# Logging & Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("auth-server")

KC_CLIENT_ID = os.getenv("KC_CLIENT_ID", "my-client")
KC_CLIENT_SECRET = os.getenv(
    "KC_CLIENT_SECRET",
    "lofOPTqnPNBId4vBCfgCncdDBv1chh1w4tIkTMCLdFb4vo9yApnjgIXcLuOQjukXG8D5h8WZK3HMEEuqDEqSEk",
)
REDIRECT_URI = os.getenv("REDIRECT_URI", "http://localhost:8081/oauth/callback")

# RAG Server webhook configuration
RAG_WEBHOOK_URL = os.getenv("RAG_WEBHOOK_URL", "http://localhost:8082/webhook/auth-completed")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "super-secret-webhook-signing-key")

# OIDC Discovery URL
# Examples:
#   Google:   https://accounts.google.com/.well-known/openid-configuration
#   Keycloak: http://localhost:8080/realms/my-app-realm/.well-known/openid-configuration
DISCOVERY_URL = os.getenv(
    "DISCOVERY_URL",
    "http://localhost:8080/realms/my-app-realm/.well-known/openid-configuration",
)
PKCE_STATE_TTL_SECONDS = 300  # 5 minutes

# ---------------------------------------------------------------------------
# In-Memory Storage (Replace with Redis in production)
# Production Redis equivalent:
#   SETEX oauth:state:{state} 300 '{"session_id": "...", "route": "...", "code_verifier": "..."}'
# ---------------------------------------------------------------------------
OAUTH_STATE_STORE: Dict[str, Dict[str, Any]] = {}

# Cached OIDC endpoints discovered at startup / lazily
OIDC_CONFIG: Dict[str, str] = {}


# ---------------------------------------------------------------------------
# OIDC Discovery & Lifespan
# ---------------------------------------------------------------------------
async def ensure_oidc_discovery() -> Dict[str, str]:
    """Fetches and caches the OIDC provider's discovery document."""
    if OIDC_CONFIG.get("authorization_endpoint") and OIDC_CONFIG.get("token_endpoint"):
        return OIDC_CONFIG

    logger.info("Fetching OIDC discovery document from %s", DISCOVERY_URL)
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(DISCOVERY_URL)
        resp.raise_for_status()
        data = resp.json()

    OIDC_CONFIG["authorization_endpoint"] = data["authorization_endpoint"]
    OIDC_CONFIG["token_endpoint"] = data["token_endpoint"]
    OIDC_CONFIG["jwks_uri"] = data.get("jwks_uri", "")

    logger.info("Discovered authorization_endpoint: %s", OIDC_CONFIG["authorization_endpoint"])
    logger.info("Discovered token_endpoint:         %s", OIDC_CONFIG["token_endpoint"])
    logger.info("Discovered jwks_uri:               %s", OIDC_CONFIG["jwks_uri"])
    return OIDC_CONFIG


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await ensure_oidc_discovery()
    except Exception as exc:
        logger.warning(
            "Initial OIDC discovery failed (%s). Will retry lazily on first request.", exc
        )
    yield


app = FastAPI(title="Standalone OIDC Auth Web Server", lifespan=lifespan)


# ---------------------------------------------------------------------------
# PKCE & Webhook Helpers
# ---------------------------------------------------------------------------
def generate_pkce_pair() -> tuple[str, str]:
    """Generates a cryptographically random PKCE code_verifier and S256 code_challenge."""
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return code_verifier, code_challenge


async def build_authorization_url(session_id: str, route: Optional[str] = None) -> str:
    """Creates single-use OAuth state + PKCE verifier (5-min TTL) and returns login URL."""
    oidc = await ensure_oidc_discovery()
    state = secrets.token_urlsafe(32)
    code_verifier, code_challenge = generate_pkce_pair()

    OAUTH_STATE_STORE[state] = {
        "session_id": session_id,
        "route": route,
        "code_verifier": code_verifier,
        "expires_at": time.time() + PKCE_STATE_TTL_SECONDS,
    }

    params = {
        "client_id": KC_CLIENT_ID,
        "response_type": "code",
        "scope": "openid profile email",
        "redirect_uri": REDIRECT_URI,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return f"{oidc['authorization_endpoint']}?{urlencode(params)}"


async def notify_rag_server_webhook(
    session_id: str,
    access_token: str,
    refresh_token: Optional[str],
    expires_in: int,
    route: Optional[str] = None,
) -> None:
    """Delivers authenticated session tokens to the RAG server via replay-protected signed webhook."""
    payload = {
        "session_id": session_id,
        "route": route,
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_in": expires_in,
    }
    raw_body = json.dumps(payload).encode("utf-8")
    timestamp = str(int(time.time()))
    signed_payload = f"{timestamp}.".encode("utf-8") + raw_body

    signature = hmac.new(
        WEBHOOK_SECRET.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()

    headers = {
        "Content-Type": "application/json",
        "X-Webhook-Timestamp": timestamp,
        "X-Webhook-Signature": signature,
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(RAG_WEBHOOK_URL, content=raw_body, headers=headers)
        if resp.status_code != 200:
            logger.error("RAG webhook delivery failed (%s): %s", resp.status_code, resp.text)
            raise HTTPException(
                status_code=502,
                detail=f"Webhook failed ({resp.status_code}): {resp.text}",
            )

    logger.info(
        "Successfully delivered OIDC token webhook for session_id='%s' route='%s'",
        session_id,
        route,
    )


# ---------------------------------------------------------------------------
# OAuth2 / OIDC Login & Callback Routes
# ---------------------------------------------------------------------------
@app.get("/login")
async def login(
    session_id: str = Query("default_session"),
    route: Optional[str] = Query(None),
):
    """Redirects user to the OIDC provider while preserving session_id and route in PKCE state."""
    clean_route = route.strip() if route and route.strip() else None
    auth_url = await build_authorization_url(session_id=session_id, route=clean_route)
    logger.info("Redirecting session_id='%s' route='%s' to OIDC login", session_id, clean_route)
    return RedirectResponse(url=auth_url, status_code=302)


@app.get("/oauth/callback", response_class=HTMLResponse)
async def oauth_callback(
    code: Optional[str] = Query(None),
    state: Optional[str] = Query(None),
    error: Optional[str] = Query(None),
    error_description: Optional[str] = Query(None),
):
    """Exchanges authorization code for tokens and notifies the RAG server with session_id + route."""
    if error:
        raise HTTPException(
            status_code=400,
            detail=f"OIDC provider returned error '{error}': {error_description or ''}",
        )

    if not code or not state:
        raise HTTPException(status_code=400, detail="Missing 'code' or 'state' query parameter.")

    state_data = OAUTH_STATE_STORE.pop(state, None)
    if not state_data:
        raise HTTPException(status_code=400, detail="Invalid or already-used OAuth state.")

    if time.time() >= state_data.get("expires_at", 0):
        raise HTTPException(status_code=400, detail="OAuth state expired. Please retry login.")

    session_id: str = state_data["session_id"]
    route: Optional[str] = state_data.get("route")
    code_verifier: str = state_data["code_verifier"]

    oidc = await ensure_oidc_discovery()
    token_form = {
        "grant_type": "authorization_code",
        "client_id": KC_CLIENT_ID,
        "client_secret": KC_CLIENT_SECRET,
        "code": code,
        "redirect_uri": REDIRECT_URI,
        "code_verifier": code_verifier,
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        token_resp = await client.post(oidc["token_endpoint"], data=token_form)
        if token_resp.status_code != 200:
            logger.error(
                "Token exchange failed (%s): %s", token_resp.status_code, token_resp.text
            )
            raise HTTPException(
                status_code=502,
                detail=f"Failed to exchange authorization code: {token_resp.text}",
            )
        token_data = token_resp.json()

    # Prefer id_token for Google OIDC (RS256 JWT) if present, otherwise use access_token
    if "accounts.google.com" in DISCOVERY_URL and token_data.get("id_token"):
        access_token = token_data["id_token"]
    else:
        access_token = token_data.get("access_token") or token_data.get("id_token")

    if not access_token:
        raise HTTPException(status_code=502, detail="OIDC token response contained no token.")

    refresh_token = token_data.get("refresh_token")
    expires_in = int(token_data.get("expires_in", 3600))

    await notify_rag_server_webhook(
        session_id=session_id,
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
        route=route,
    )

    safe_session = html.escape(session_id)
    safe_route = html.escape(route or "default")
    return HTMLResponse(
        content=f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Authentication Complete</title>
    <style>
        body {{ font-family: system-ui, sans-serif; background: #f4f6f8; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }}
        .card {{ background: white; padding: 2rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); width: 340px; text-align: center; }}
        h2 {{ color: #059669; margin-top: 0; }}
        p {{ color: #374151; font-size: 0.95rem; }}
    </style>
</head>
<body>
    <div class="card">
        <h2>✓ Authenticated</h2>
        <p>Session <strong>{safe_session}</strong> is now authorized for route <strong>{safe_route}</strong>.</p>
        <p>You may close this tab and return to your chat.</p>
    </div>
</body>
</html>"""
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8081))
    uvicorn.run(app, host="0.0.0.0", port=port)
