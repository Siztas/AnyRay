"""Dashboard API — FastAPI backend for cluster monitoring and management."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, Response

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["dashboard"])
root_router = APIRouter(tags=["root"])

_DASHBOARD_HTML = ""
_HTML_PATH = Path(__file__).parent / "dashboard.html"


@root_router.get("/", include_in_schema=False)
async def dashboard_page() -> HTMLResponse:
    content = _HTML_PATH.read_text(encoding="utf-8")
    return HTMLResponse(
        content,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@root_router.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(status_code=204)


def _get_anyray(request: Request) -> Any:
    return request.app.state.anyray


# --- Health ---

@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# --- Providers ---

@router.get("/providers")
async def list_providers(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    providers = anyray.list_providers()
    result: list[dict[str, Any]] = []
    for name in providers:
        entry: dict[str, Any] = {"name": name}
        if name != "static":
            try:
                provider = anyray.registry.get(name)
                entry["gpu_specs"] = [s.model_dump() for s in provider.available_gpu_specs()]
                entry["images"] = [i.model_dump() for i in provider.list_images()]
                entry["balance"] = provider.get_balance()
                if hasattr(provider, "get_gpu_availability"):
                    entry["gpu_availability"] = provider.get_gpu_availability()
            except Exception:
                pass
        result.append(entry)
    return {"providers": result}


@router.get("/providers/{name}/images")
async def list_provider_images(
    name: str,
    public_only: bool = True,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, Any]:
    provider = anyray.registry.get(name)
    images = provider.list_images(public_only=public_only)
    return {"provider": name, "images": [i.model_dump() for i in images]}


@router.get("/providers/{name}/gpu_specs")
async def list_provider_gpu_specs(
    name: str,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, Any]:
    provider = anyray.registry.get(name)
    specs = provider.available_gpu_specs()
    return {"provider": name, "gpu_specs": [s.model_dump() for s in specs]}


@router.delete("/providers/{name}")
async def remove_provider(
    name: str,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, str]:
    anyray.unregister_provider(name)
    return {"status": "removed", "provider": name}


@router.post("/providers/{name}/instances")
async def create_instance(
    name: str,
    request: Request,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, Any]:
    from anyray.models import GPUSpec, InstanceSpec
    body = await request.json()
    provider = anyray.registry.get(name)
    spec = InstanceSpec(
        gpu_spec=GPUSpec(
            name=body.get("gpu_name", ""),
            vram_gb=int(body.get("vram_gb", 0)),
            provider=name,
            spec_id=body.get("spec_id", ""),
            hourly_cost=float(body.get("hourly_cost", 0)),
        ),
        gpu_count=int(body.get("gpu_count", 1)),
        platform_image_id=body.get("platform_image_id", ""),
    )
    handle = provider.create_instance(spec)
    anyray.node_provider.register_rented_node(handle)
    return {
        "status": "created",
        "instance_id": handle.instance_id,
        "provider": handle.provider_name,
        "internal_ip": handle.internal_ip,
        "external_ip": handle.external_ip,
        "ssh_port": handle.ssh_port,
        "ssh_user": handle.tags.get("ssh_user", "root"),
        "ssh_password": handle.tags.get("ssh_password", ""),
    }


@router.get("/providers/{name}/instances")
async def list_provider_instances(
    name: str,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, Any]:
    provider = anyray.registry.get(name)
    instances = provider.list_instances()
    return {
        "provider": name,
        "instances": [
            {
                "instance_id": h.instance_id,
                "status": h.status.value,
                "internal_ip": h.internal_ip,
                "external_ip": h.external_ip,
                "gpu": h.spec.gpu_spec.name,
                "gpu_count": h.spec.gpu_count,
            }
            for h in instances
        ],
    }



# --- Nodes ---

@router.get("/nodes")
async def list_nodes(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    nodes = anyray.node_provider.get_all_nodes()

    # Refresh rented nodes' status and IP from their providers
    for nid, handle in nodes.items():
        if handle.tags.get("origin") != "rented":
            continue
        try:
            provider = anyray.registry.get(handle.provider_name)
            fresh_status = provider.get_status(handle)
            handle.status = fresh_status
            for inst in provider.list_instances():
                if inst.platform_id == handle.platform_id:
                    handle.external_ip = inst.external_ip or handle.external_ip
                    handle.internal_ip = inst.internal_ip or handle.internal_ip
                    handle.ssh_port = inst.ssh_port or handle.ssh_port
                    for k in ("ssh_password", "ssh_user"):
                        if inst.tags.get(k):
                            handle.tags[k] = inst.tags[k]
                    break
        except Exception:
            pass

    result = []
    for nid, handle in nodes.items():
        created = handle.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        uptime_s = max(0, (now - created).total_seconds())
        uptime_h = uptime_s / 3600
        hourly_cost = handle.spec.gpu_spec.hourly_cost * handle.spec.gpu_count
        origin = handle.tags.get("origin", "static")
        ssh_host = handle.external_ip or handle.internal_ip
        jupyter_port = 8888 if origin == "rented" else 0
        result.append({
            "id": nid,
            "provider": handle.provider_name,
            "status": handle.status.value,
            "internal_ip": handle.internal_ip,
            "external_ip": handle.external_ip,
            "gpu": handle.spec.gpu_spec.name,
            "gpu_count": handle.spec.gpu_count,
            "created_at": handle.created_at.isoformat(),
            "uptime_h": round(uptime_h, 2),
            "hourly_cost": round(hourly_cost, 2),
            "cost_incurred": round(uptime_h * hourly_cost, 2),
            "ssh_host": ssh_host,
            "ssh_port": handle.ssh_port,
            "ssh_user": handle.tags.get("ssh_user", "root"),
            "ssh_password": handle.tags.get("ssh_password", ""),
            "origin": origin,
            "jupyter_port": jupyter_port,
            "keepalive": handle.tags.get("keepalive") == "true",
        })
    return {"nodes": result, "count": len(result)}


@router.delete("/nodes/{node_id}")
async def terminate_node(
    node_id: str,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, Any]:
    result = anyray.node_provider.terminate_node(node_id)
    if result is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
    return {"status": "terminated", "node_id": node_id}

# --- Serve Deployments ---

@router.get("/deployments")
async def list_deployments(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    deployments = anyray.list_serve_deployments()
    result = []
    for d in deployments:
        result.append({
            "name": d.spec.name,
            "import_path": d.spec.import_path,
            "replicas": f"{d.spec.min_replicas}-{d.spec.max_replicas}",
            "current_replicas": d.current_replicas,
            "scale_to_zero": d.is_scale_to_zero,
            "keepalive": d.is_keepalive,
            "platform_image": d.spec.platform_image_id,
            "docker_image": d.spec.docker_image,
        })
    return {"deployments": result}


# --- Jobs ---

@router.get("/jobs")
async def list_jobs(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    jobs = anyray.list_jobs()
    result = []
    for j in jobs:
        result.append({
            "job_id": j.job_id,
            "name": j.spec.name,
            "status": j.status.value,
            "gpus": j.spec.num_gpus,
            "interactive": j.spec.interactive,
            "node_id": j.node_id,
            "submitted_at": j.submitted_at.isoformat(),
        })
    return {"jobs": result}


# --- Wallet ---

@router.get("/wallet")
async def wallet_status(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    balances = anyray.wallet.check_all_balances()
    return {
        "balances": balances,
        "daily_spending": anyray.wallet.daily_spending(),
        "total_spending": anyray.wallet.total_spending(),
        "spending_by_provider": anyray.wallet.spending_by_provider(),
    }


# --- Audit ---

@router.get("/audit")
async def get_audit_events(
    event_type: str | None = None,
    resource_type: str | None = None,
    limit: int = 50,
    anyray: Any = Depends(_get_anyray),
) -> dict[str, Any]:
    events = anyray.audit._store.query(
        event_type=event_type,
        resource_type=resource_type,
        limit=limit,
    )
    return {
        "events": [
            {
                "timestamp": e.timestamp.isoformat(),
                "event_type": e.event_type,
                "actor": e.actor,
                "resource_type": e.resource_type,
                "resource_id": e.resource_id,
                "action": e.action.value,
                "result": e.result,
                "error": e.error,
                "details": e.details,
            }
            for e in events
        ],
        "count": len(events),
    }


# --- Cluster overview ---

@router.get("/overview")
async def cluster_overview(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    nodes = anyray.node_provider.get_all_nodes()
    deployments = anyray.list_serve_deployments()
    jobs = anyray.list_jobs()

    running_jobs = sum(1 for j in jobs if j.status.value == "running")
    keepalive_nodes = sum(1 for n in nodes.values() if n.tags.get("keepalive") == "true")

    ray_status = "disconnected"
    ray_dashboard = ""
    if anyray.ray_manager.is_initialized:
        ray_status = "connected"
        try:
            info = anyray.ray_manager.get_cluster_info()
            ray_dashboard = info.dashboard_url
        except Exception:
            pass

    return {
        "total_nodes": len(nodes),
        "keepalive_nodes": keepalive_nodes,
        "active_deployments": len(deployments),
        "total_jobs": len(jobs),
        "running_jobs": running_jobs,
        "providers": anyray.list_providers(),
        "ray_status": ray_status,
        "ray_dashboard": ray_dashboard,
    }


# --- Metrics ---

@router.get("/metrics")
async def cluster_metrics(anyray: Any = Depends(_get_anyray)) -> dict[str, Any]:
    if not anyray.ray_manager.is_initialized:
        return {"error": "Ray not initialized", "nodes": [], "cluster_resources": {}}
    return anyray.ray_manager.get_metrics()
