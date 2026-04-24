"""Ray cluster lifecycle management — init, status, metrics, shutdown."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class RayClusterInfo:
    address: str
    dashboard_url: str
    node_count: int
    is_head: bool
    gcs_address: str = ""
    metrics_export_port: int = 0


class RayManager:
    """
    Manages Ray cluster lifecycle.
    Responsible for initializing/connecting to Ray, querying cluster status,
    and collecting metrics from the Prometheus endpoint.
    """

    def __init__(
        self,
        head_address: str = "auto",
        dashboard_port: int = 8265,
        metrics_export_port: int = 8090,
    ) -> None:
        self._head_address = head_address
        self._dashboard_port = dashboard_port
        self._metrics_export_port = metrics_export_port
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def init_or_connect(self, force_head: bool = False) -> RayClusterInfo:
        """
        Initialize Ray head node or connect to an existing cluster.
        If head_address is "auto" and force_head is True, starts a new head node.
        If head_address is a remote address, connects as a client.
        """
        import ray

        if ray.is_initialized():
            log.info("Ray already initialized, reusing existing context")
            self._initialized = True
            return self._get_cluster_info()

        init_kwargs: dict[str, Any] = {
            "logging_level": logging.WARNING,
            "include_dashboard": True,
            "dashboard_port": self._dashboard_port,
        }

        if self._head_address == "auto" or force_head:
            log.info(f"Starting Ray head node (dashboard_port={self._dashboard_port})")
            ray.init(**init_kwargs)
        else:
            address = self._head_address
            if ":" not in address:
                address = f"{address}:6379"
            log.info(f"Connecting to Ray cluster at {address}")
            init_kwargs["address"] = address
            init_kwargs.pop("include_dashboard", None)
            init_kwargs.pop("dashboard_port", None)
            ray.init(**init_kwargs)

        self._initialized = True
        info = self._get_cluster_info()
        log.info(
            f"Ray cluster ready: {info.node_count} node(s), "
            f"dashboard={info.dashboard_url}"
        )
        return info

    def shutdown(self) -> None:
        import ray
        if ray.is_initialized():
            ray.shutdown()
            self._initialized = False
            log.info("Ray cluster shut down")

    def get_cluster_info(self) -> RayClusterInfo:
        self._ensure_initialized()
        return self._get_cluster_info()

    def get_nodes(self) -> list[dict[str, Any]]:
        """Get all Ray nodes with resource info."""
        self._ensure_initialized()
        import ray
        nodes = ray.nodes()
        result: list[dict[str, Any]] = []
        for node in nodes:
            resources = node.get("Resources", {})
            result.append({
                "node_id": node.get("NodeID", ""),
                "node_ip": node.get("NodeManagerAddress", ""),
                "alive": node.get("Alive", False),
                "resources": {
                    "cpu_total": resources.get("CPU", 0),
                    "gpu_total": resources.get("GPU", 0),
                    "memory_bytes": resources.get("memory", 0),
                    "object_store_bytes": resources.get("object_store_memory", 0),
                },
                "resources_available": {
                    k: v for k, v in node.get("Resources", {}).items()
                },
                "resources_used": {
                    k: node["Resources"].get(k, 0) - node.get("ResourcesAvailable", {}).get(k, 0)
                    for k in node.get("Resources", {})
                },
            })
        return result

    def get_cluster_resources(self) -> dict[str, Any]:
        """Get aggregated cluster resource summary."""
        self._ensure_initialized()
        import ray
        resources = ray.cluster_resources()
        available = ray.available_resources()
        return {
            "total": dict(resources),
            "available": dict(available),
            "used": {
                k: resources.get(k, 0) - available.get(k, 0)
                for k in resources
            },
        }

    def get_metrics(self) -> dict[str, Any]:
        """
        Fetch metrics from Ray's Prometheus endpoint.
        Returns parsed metric name -> value dict for the most recent scrape.
        """
        self._ensure_initialized()
        import httpx

        dashboard_url = self._get_dashboard_url()
        if not dashboard_url:
            return {"error": "Dashboard URL not available"}

        metrics: dict[str, Any] = {
            "cluster_resources": self.get_cluster_resources(),
            "nodes": [],
        }

        nodes = self.get_nodes()
        for node in nodes:
            if not node["alive"]:
                continue
            node_metrics = {
                "node_id": node["node_id"],
                "node_ip": node["node_ip"],
                "cpu_total": node["resources"]["cpu_total"],
                "gpu_total": node["resources"]["gpu_total"],
                "memory_bytes": node["resources"]["memory_bytes"],
            }
            metrics["nodes"].append(node_metrics)

        # Attempt to fetch Prometheus metrics
        try:
            prom_url = f"http://{dashboard_url}/api/prometheus/sd"
            resp = httpx.get(prom_url, timeout=5.0)
            if resp.status_code == 200:
                targets = resp.json()
                metrics["prometheus_targets"] = targets
        except Exception:
            metrics["prometheus_targets"] = []

        return metrics

    def _get_cluster_info(self) -> RayClusterInfo:
        import ray
        context = ray.get_runtime_context()
        nodes = ray.nodes()
        alive_count = sum(1 for n in nodes if n.get("Alive", False))

        dashboard_url = self._get_dashboard_url()

        return RayClusterInfo(
            address=str(getattr(context, "gcs_address", "unknown")),
            dashboard_url=dashboard_url,
            node_count=alive_count,
            is_head=self._head_address == "auto",
            gcs_address=str(getattr(context, "gcs_address", "")),
        )

    def _get_dashboard_url(self) -> str:
        try:
            import ray
            ctx = ray.get_runtime_context()
            url = getattr(ctx, "dashboard_url", None)
            if url:
                return str(url)
        except Exception:
            pass
        return f"127.0.0.1:{self._dashboard_port}"

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            raise RuntimeError(
                "Ray not initialized. Call ray_manager.init_or_connect() first, "
                "or run `anyray serve` to auto-start."
            )
