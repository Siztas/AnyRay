"""Static node provider — manages self-owned GPU nodes with fixed IPs."""

from __future__ import annotations

import logging
from typing import Any

from anyray.models import (
    ConnectionInfo,
    GPUSpec,
    InstanceHandle,
    InstanceSpec,
    InstanceStatus,
    PlatformImage,
)

log = logging.getLogger(__name__)


class StaticNodeConfig:
    """Configuration for a single static node."""

    def __init__(
        self,
        host: str,
        gpu_name: str = "unknown",
        gpu_count: int = 1,
        vram_gb: int = 0,
        ssh_port: int = 22,
        username: str = "root",
        ssh_key_path: str = "",
        password: str = "",
        keepalive: bool = False,
    ) -> None:
        self.host = host
        self.gpu_name = gpu_name
        self.gpu_count = gpu_count
        self.vram_gb = vram_gb
        self.ssh_port = ssh_port
        self.username = username
        self.ssh_key_path = ssh_key_path
        self.password = password
        self.keepalive = keepalive


class StaticProvider:
    """
    Manages pre-existing GPU nodes (self-owned, fixed IP).
    These nodes are always available and are never created/terminated via API.
    """

    def __init__(self, nodes: list[dict[str, Any]] | None = None) -> None:
        self._nodes: dict[str, StaticNodeConfig] = {}
        self._handles: dict[str, InstanceHandle] = {}
        if nodes:
            for node_cfg in nodes:
                self.add_node(StaticNodeConfig(**node_cfg))

    @property
    def name(self) -> str:
        return "static"

    def add_node(self, config: StaticNodeConfig) -> None:
        node_id = f"static:{config.host}"
        self._nodes[node_id] = config
        gpu_spec = GPUSpec(
            name=config.gpu_name,
            vram_gb=config.vram_gb,
            provider="static",
            spec_id=f"static-{config.gpu_name}",
            hourly_cost=0.0,
        )
        self._handles[node_id] = InstanceHandle(
            instance_id=node_id,
            provider_name="static",
            platform_id=config.host,
            spec=InstanceSpec(gpu_spec=gpu_spec, gpu_count=config.gpu_count),
            status=InstanceStatus.RUNNING,
            internal_ip=config.host,
            external_ip=config.host,
            ssh_port=config.ssh_port,
            tags={"keepalive": str(config.keepalive).lower()},
        )
        log.info(
            f"Static node added: {config.host} "
            f"(GPU: {config.gpu_name} x{config.gpu_count}, keepalive={config.keepalive})"
        )

    def remove_node(self, host: str) -> None:
        node_id = f"static:{host}"
        self._nodes.pop(node_id, None)
        self._handles.pop(node_id, None)

    def get_keepalive_nodes(self) -> list[InstanceHandle]:
        return [
            h for h in self._handles.values()
            if h.tags.get("keepalive") == "true"
        ]

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle:
        raise RuntimeError("Static provider does not support creating instances")

    def terminate_instance(self, handle: InstanceHandle) -> None:
        raise RuntimeError("Static provider does not support terminating instances")

    def list_instances(self) -> list[InstanceHandle]:
        return list(self._handles.values())

    def get_status(self, handle: InstanceHandle) -> InstanceStatus:
        return InstanceStatus.RUNNING

    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo:
        node_id = handle.instance_id
        cfg = self._nodes.get(node_id)
        if cfg is None:
            raise KeyError(f"Static node not found: {node_id}")
        return ConnectionInfo(
            host=cfg.host,
            port=cfg.ssh_port,
            username=cfg.username,
            ssh_key_path=cfg.ssh_key_path,
            password=cfg.password,
        )

    def available_gpu_specs(self) -> list[GPUSpec]:
        specs: list[GPUSpec] = []
        seen: set[str] = set()
        for handle in self._handles.values():
            key = handle.spec.gpu_spec.name
            if key not in seen:
                specs.append(handle.spec.gpu_spec)
                seen.add(key)
        return specs

    def list_images(self, public_only: bool = True) -> list[PlatformImage]:
        return []

    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float:
        return 0.0

    def get_balance(self) -> float:
        return float("inf")
