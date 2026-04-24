"""Dashboard application factory — assembles FastAPI app with all routes."""

import logging
from typing import TYPE_CHECKING

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi

from anyray.dashboard.api import router as api_router, root_router
from anyray.security.auth import AuthManager
from anyray.security.middleware import AuthMiddleware

if TYPE_CHECKING:
    from anyray.core import AnyRay

log = logging.getLogger(__name__)


def create_dashboard_app(
    anyray: "AnyRay",
    auth_manager: "AuthManager | None" = None,
    enable_auth: bool = True,
    cors_origins: "list[str] | None" = None,
) -> FastAPI:
    """Create and configure the dashboard FastAPI application."""

    app = FastAPI(
        title="AnyRay Dashboard",
        version="0.1.0",
        description="Multi-platform GPU elastic compute cluster dashboard",
    )

    app.state.anyray = anyray

    if enable_auth:
        _auth = auth_manager or AuthManager()
        app.state.auth_manager = _auth
        app.add_middleware(AuthMiddleware, auth_manager=_auth)

        def _custom_openapi() -> dict:
            if app.openapi_schema:
                return app.openapi_schema
            schema = get_openapi(
                title=app.title,
                version=app.version,
                description=app.description,
                routes=app.routes,
            )
            schema["components"]["securitySchemes"] = {
                "APIKeyHeader": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-API-Key",
                    "description": "API Key (from `anyray serve` first-run output)",
                },
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "bearerFormat": "JWT",
                },
            }
            schema["security"] = [
                {"APIKeyHeader": []},
                {"BearerAuth": []},
            ]
            app.openapi_schema = schema
            return schema

        app.openapi = _custom_openapi  # type: ignore[assignment]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(root_router)
    app.include_router(api_router)

    from fastapi import WebSocket
    from anyray.dashboard.websocket import terminal_websocket

    @app.websocket("/api/v1/terminal/{node_id}")
    async def ws_terminal(websocket: WebSocket, node_id: str) -> None:
        await terminal_websocket(websocket, node_id, anyray)

    @app.on_event("startup")
    async def _log_startup() -> None:
        log.info("AnyRay Dashboard started")
        # Recover existing instances from providers
        try:
            for name in anyray.list_providers():
                if name == "static":
                    continue
                try:
                    provider = anyray.registry.get(name)
                    instances = provider.list_instances()
                    for handle in instances:
                        existing = anyray.node_provider.get_all_nodes()
                        if handle.instance_id not in existing:
                            anyray.node_provider.register_rented_node(handle)
                    if instances:
                        log.info(f"Recovered {len(instances)} nodes from {name}")
                except Exception:
                    log.warning(f"Failed to recover nodes from {name}", exc_info=True)
        except Exception:
            pass

    return app

