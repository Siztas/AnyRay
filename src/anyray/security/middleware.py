"""FastAPI middleware for AnyRay authentication."""

from __future__ import annotations

import logging

from starlette.types import ASGIApp, Receive, Scope, Send

from anyray.security.auth import AuthManager

log = logging.getLogger(__name__)

_PUBLIC_PATHS = {
    "/", "/health", "/api/v1/health",
    "/docs", "/redoc", "/openapi.json",
    "/favicon.ico",
}


class AuthMiddleware:
    """
    ASGI middleware that enforces API Key or JWT Bearer authentication.
    Public paths and WebSocket connections are exempt.
    """

    def __init__(self, app: ASGIApp, auth_manager: AuthManager) -> None:
        self._app = app
        self._auth = auth_manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await self._app(scope, receive, send)
            return

        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        if path in _PUBLIC_PATHS or path.startswith("/api/v1/terminal/"):
            await self._app(scope, receive, send)
            return

        headers: dict[str, str] = {}
        for key, value in scope.get("headers", []):
            headers[key.decode("latin-1").lower()] = value.decode("latin-1")

        auth_header = headers.get("authorization", "")

        # Bearer JWT
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            payload = self._auth.verify_jwt(token)
            if payload is None:
                await self._send_error(send, 401, '{"error": "Invalid or expired JWT"}')
                return
            scope.setdefault("state", {})["user"] = payload.get("sub", "anonymous")
            scope.setdefault("state", {})["scopes"] = payload.get("scopes", [])
            await self._app(scope, receive, send)
            return

        # API Key
        api_key = headers.get("x-api-key", "")
        if api_key:
            record = self._auth.verify_api_key(api_key)
            if record is None:
                await self._send_error(send, 401, '{"error": "Invalid API key"}')
                return
            scope.setdefault("state", {})["user"] = record.name
            scope.setdefault("state", {})["scopes"] = record.scopes
            await self._app(scope, receive, send)
            return

        await self._send_error(
            send, 401,
            '{"error": "Authentication required. Provide X-API-Key or Bearer token"}',
        )

    @staticmethod
    async def _send_error(send: Send, status: int, body: str) -> None:
        body_bytes = body.encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                [b"content-type", b"application/json"],
                [b"content-length", str(len(body_bytes)).encode()],
            ],
        })
        await send({"type": "http.response.body", "body": body_bytes})
