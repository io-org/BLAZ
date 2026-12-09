import base64
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import time
from typing import Any, Dict, Optional

import httpx
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi import FastAPI, Form, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

# ---------------------------------------------------------------------------
# Logging & Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("auth-server-simple")

# RAG Server webhook configuration
RAG_WEBHOOK_URL = os.getenv("RAG_WEBHOOK_URL", "http://localhost:8082/webhook/auth-completed")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "super-secret-webhook-signing-key")

# OIDC / Keycloak-compatible Issuer & Client ID
SELF_BASE_URL = os.getenv("SELF_BASE_URL", "http://localhost:8085").rstrip("/")
KC_REALM = os.getenv("KC_REALM", "my-app-realm")
JWT_ISSUER = os.getenv("JWT_ISSUER", f"{SELF_BASE_URL}/realms/{KC_REALM}")
JWT_AUDIENCE = os.getenv("KC_CLIENT_ID", "my-client")

# Demo users & profile metadata
DEMO_USERS: Dict[str, Dict[str, Any]] = {
    os.getenv("DEMO_USERNAME", "admin"): {
        "password": os.getenv("DEMO_PASSWORD", "password123"),
        "sub": "demo-user-admin-001",
        "email": "admin@example.com",
        "name": "Demo Admin",
        "roles": ["admin", "user"],
    },
    "demo": {
        "password": "demo",
        "sub": "demo-user-002",
        "email": "demo@example.com",
        "name": "Demo User",
        "roles": ["user"],
    },
}

app = FastAPI(title="Simple Demo Auth Web Server (RS256 + JWKS)")


# ---------------------------------------------------------------------------
# RSA Keypair & RS256 JWT + JWKS Helpers (Matches Keycloak)
# ---------------------------------------------------------------------------
def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _int_to_b64url(val: int) -> str:
    byte_length = (val.bit_length() + 7) // 8
    return _b64url_encode(val.to_bytes(byte_length, "big"))


RSA_PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
RSA_PUBLIC_NUMBERS = RSA_PRIVATE_KEY.public_key().public_numbers()
RSA_KEY_ID = f"demo-kc-kid-{secrets.token_hex(8)}"

JWKS_PAYLOAD = {
    "keys": [
        {
            "kid": RSA_KEY_ID,
            "kty": "RSA",
            "alg": "RS256",
            "use": "sig",
            "n": _int_to_b64url(RSA_PUBLIC_NUMBERS.n),
            "e": _int_to_b64url(RSA_PUBLIC_NUMBERS.e),
        }
    ]
}


def create_rs256_jwt(payload: Dict[str, Any]) -> str:
    """Signs a JWT using RS256 + Key ID (kid), matching Keycloak's exact token format."""
    header = {
        "alg": "RS256",
        "typ": "JWT",
        "kid": RSA_KEY_ID,
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    signature = RSA_PRIVATE_KEY.sign(
        signing_input,
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    signature_b64 = _b64url_encode(signature)
    return f"{header_b64}.{payload_b64}.{signature_b64}"


def generate_demo_tokens(
    username: str, user_info: Dict[str, Any], expires_in: int = 3600
) -> tuple[str, str]:
    """Builds Keycloak-compatible RS256 access and refresh JWTs."""
    now = int(time.time())

    access_claims = {
        "iss": JWT_ISSUER,
        "sub": user_info["sub"],
        "aud": JWT_AUDIENCE,
        "iat": now,
        "exp": now + expires_in,
        "jti": secrets.token_hex(16),
        "typ": "Bearer",
        "azp": JWT_AUDIENCE,
        "scope": "openid profile email",
        "preferred_username": username,
        "email": user_info["email"],
        "email_verified": True,
        "name": user_info["name"],
        "realm_access": {"roles": user_info["roles"]},
    }

    refresh_claims = {
        "iss": JWT_ISSUER,
        "sub": user_info["sub"],
        "aud": JWT_ISSUER,
        "iat": now,
        "exp": now + (expires_in * 24),
        "jti": secrets.token_hex(16),
        "typ": "Refresh",
        "azp": JWT_AUDIENCE,
    }

    return create_rs256_jwt(access_claims), create_rs256_jwt(refresh_claims)


# ---------------------------------------------------------------------------
# OIDC Discovery & JWKS Endpoints
# ---------------------------------------------------------------------------
def _build_oidc_metadata() -> Dict[str, Any]:
    realm_prefix = f"{SELF_BASE_URL}/realms/{KC_REALM}"
    return {
        "issuer": JWT_ISSUER,
        "authorization_endpoint": f"{SELF_BASE_URL}/login",
        "token_endpoint": f"{realm_prefix}/protocol/openid-connect/token",
        "jwks_uri": f"{realm_prefix}/protocol/openid-connect/certs",
        "userinfo_endpoint": f"{realm_prefix}/protocol/openid-connect/userinfo",
        "id_token_signing_alg_values_supported": ["RS256"],
        "response_types_supported": ["code"],
        "subject_types_supported": ["public"],
    }


@app.get("/.well-known/openid-configuration")
@app.get("/realms/{realm}/.well-known/openid-configuration")
async def oidc_discovery(realm: Optional[str] = None):
    """Serves OIDC discovery metadata pointing to this server's JWKS endpoint."""
    return JSONResponse(content=_build_oidc_metadata())


@app.get("/.well-known/jwks.json")
@app.get("/jwks")
@app.get("/protocol/openid-connect/certs")
@app.get("/realms/{realm}/protocol/openid-connect/certs")
async def jwks_endpoint(realm: Optional[str] = None):
    """Serves the RSA public key in standard JWKS format for RS256 signature verification."""
    return JSONResponse(content=JWKS_PAYLOAD)


# ---------------------------------------------------------------------------
# Webhook Helper
# ---------------------------------------------------------------------------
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
        "Successfully delivered RS256 JWT webhook for session_id='%s' route='%s'",
        session_id,
        route,
    )


# ---------------------------------------------------------------------------
# HTML UI & Login Endpoints
# ---------------------------------------------------------------------------
def render_login_html(
    session_id: str,
    route: Optional[str] = None,
    error_msg: Optional[str] = None,
) -> str:
    safe_session = html.escape(session_id)
    safe_route = html.escape(route or "")
    route_badge = f"<p><strong>Route:</strong> {safe_route}</p>" if route else ""
    error_banner = (
        f'<div class="error">{html.escape(error_msg)}</div>' if error_msg else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Auth Portal Login</title>
    <style>
        body {{ font-family: system-ui, sans-serif; background: #f4f6f8; display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }}
        .card {{ background: white; padding: 2rem; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); width: 340px; }}
        h2 {{ margin-top: 0; color: #111827; }}
        .meta {{ font-size: 0.85rem; color: #4b5563; background: #f3f4f6; padding: 0.5rem 0.75rem; border-radius: 4px; margin-bottom: 1rem; }}
        .meta p {{ margin: 0.25rem 0; }}
        .error {{ background: #fee2e2; color: #b91c1c; padding: 0.6rem; border-radius: 4px; margin-bottom: 1rem; font-size: 0.9rem; }}
        label {{ display: block; margin-bottom: 0.3rem; font-weight: 600; font-size: 0.9rem; }}
        input[type="text"], input[type="password"] {{ width: 100%; padding: 0.5rem; margin-bottom: 1rem; border: 1px solid #d1d5db; border-radius: 4px; box-sizing: border-box; }}
        button {{ width: 100%; padding: 0.6rem; background: #2563eb; color: white; border: none; border-radius: 4px; font-weight: 600; cursor: pointer; }}
        button:hover {{ background: #1d4ed8; }}
    </style>
</head>
<body>
    <div class="card">
        <h2>Sign In</h2>
        <div class="meta">
            <p><strong>Session:</strong> {safe_session}</p>
            {route_badge}
        </div>
        {error_banner}
        <form method="post" action="/login">
            <input type="hidden" name="session_id" value="{safe_session}" />
            <input type="hidden" name="route" value="{safe_route}" />
            <label for="username">Username</label>
            <input type="text" id="username" name="username" value="admin" required />
            <label for="password">Password</label>
            <input type="password" id="password" name="password" value="password123" required />
            <button type="submit">Authorize Session</button>
        </form>
    </div>
</body>
</html>"""


@app.get("/login", response_class=HTMLResponse)
async def login_page(
    session_id: str = Query("default_session"),
    route: Optional[str] = Query(None),
):
    return HTMLResponse(content=render_login_html(session_id=session_id, route=route))


@app.post("/login", response_class=HTMLResponse)
async def login_submit(
    session_id: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    route: Optional[str] = Form(None),
):
    user_info = DEMO_USERS.get(username)
    if not user_info or user_info["password"] != password:
        return HTMLResponse(
            content=render_login_html(
                session_id=session_id,
                route=route,
                error_msg="Invalid username or password.",
            ),
            status_code=401,
        )

    expires_in = 3600
    access_token, refresh_token = generate_demo_tokens(
        username=username, user_info=user_info, expires_in=expires_in
    )

    clean_route = route.strip() if route and route.strip() else None
    await notify_rag_server_webhook(
        session_id=session_id,
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
        route=clean_route,
    )

    safe_session = html.escape(session_id)
    safe_route = html.escape(clean_route or "default")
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

    port = int(os.getenv("PORT", 8085))
    uvicorn.run(app, host="0.0.0.0", port=port)
