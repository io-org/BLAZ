import os
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, FastAPI, Header, HTTPException, Request

# Point to local auth server OR Keycloak:
# Local:    http://localhost:8081/.well-known/jwks.json
# Keycloak: http://localhost:8080/realms/master/protocol/openid-connect/certs
#JWKS_URL = os.getenv("JWKS_URL", "http://localhost:8080/.well-known/jwks.json")
JWKS_URL=                        os.getenv("JWKS_URL", "http://localhost:8080/realms/my-app-realm/protocol/openid-connect/certs")
#JWKS_URL = os.getenv("JWKS_URL", "http://localhost:8080/realms/my-app-realm/protocol/openid-connect/certs")
#JWKS_URL = os.getenv("JWKS_URL", "http://localhost:8081/realms/my-app-realm/protocol/openid-connect/certs")
#EXPECTED_AUDIENCE = os.getenv("EXPECTED_AUDIENCE")
#EXPECTED_ISSUER = os.getenv("EXPECTED_ISSUER")

# Strip whitespace so "" becomes None
EXPECTED_AUDIENCE = os.getenv("EXPECTED_AUDIENCE", "").strip() or None
#EXPECTED_ISSUER = os.getenv("EXPECTED_ISSUER", "http://localhost:8080/realms/my-app-realm")
EXPECTED_ISSUER = os.getenv("EXPECTED_ISSUER", "http://localhost:8080/realms/my-app-realm")

# Optional: support comma-separated audiences (e.g. "account,my-client-id")
ALLOWED_AUDIENCES = (
    [a.strip() for a in EXPECTED_AUDIENCE.split(",") if a.strip()]
    if EXPECTED_AUDIENCE
    else None
)

jwks_client = jwt.PyJWKClient(JWKS_URL, cache_keys=True)

app = FastAPI(title="RS256 JWT Echo Webhook")


def verify_jwt_token(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    token = authorization.removeprefix("Bearer ").strip()

    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            audience=EXPECTED_AUDIENCE,
            issuer=EXPECTED_ISSUER,
            options={
                "verify_signature": True,
                "verify_exp": True,
                "verify_aud": bool(EXPECTED_AUDIENCE),
                "verify_iss": bool(EXPECTED_ISSUER),
            },
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="JWT token has expired")
    # except jwt.PyJWTError as exc:
    #     raise HTTPException(status_code=401, detail=f"JWT verification failed: {exc}")
    except jwt.PyJWTError as exc:
        print(f"AUTH ERROR: {exc} | JWKS={JWKS_URL} | ISS={EXPECTED_ISSUER} | AUD={EXPECTED_AUDIENCE}")
        raise HTTPException(status_code=401, detail=f"JWT verification failed: {exc}")


@app.post("/webhooks/{route_name}")
async def echo_webhook(
    route_name: str,
    request: Request,
    claims: Dict[str, Any] = Depends(verify_jwt_token),
):
    return {
        "status": "verified",
        "webhook_route": route_name,
        "user_info": {
            "sub": claims.get("sub"),
            "username": claims.get("preferred_username"),
            "roles": claims.get("realm_access", {}).get("roles", []),
        },
        "raw_jwt_claims": claims,
        "received_proxy_payload": await request.json(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=9001)
