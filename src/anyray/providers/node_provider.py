"""AnyRayNodeProvider — bridges Ray autoscaler with AnyRay's provider system."""

from __future__ import annotations

import logging
import threading
from typing import Any

from anyray.models import InstanceHandle, InstanceSpec, InstanceStatus, GPUSpec
from anyray.providers.registry import ProviderRegistry

log = logging.getLogger(__name__)


class ProviderStrategy:
    """Selects the best provider for a given resource request."""

    def __init__(
        self,
        registry: ProviderRegistry,
        priority: list[str] | None = None,
    ) -> None:
        self._registry = registry
        self._priority = priority or []

    def select(self, node_config: dict[str, Any]) -> str:
        """Return the provider name best suited for this node request."""
        requested_provider = node_config.get("provider")
        if requested_provider:
            return requested_provider

        # Priority order: explicit list → lowest cost
        for name in self._priority:
            if name == "static":
                continue
            try:
                provider = self._registry.get(name)
                if provider.get_balance() > 0:
                    return name
            except KeyError:
                continue

        # Fallback: first provider with positive balance
        for provider in self._registry.list_all():
            if provider.name == "static":
                continue
            if provider.get_balance() > 0:
                return provider.name

        raise RuntimeError("No provider available with positive balance")


class AnyRayNodeProvider:
    """
    Implements the interface expected by Ray's autoscaler to manage node lifecycle.
    Delegates actual instance operations to registered CloudProviders.

    All public methods are thread-safe.

    NOTE: This is not a direct subclass of ray.autoscaler.node_provider.NodeProvider
    to avoid hard Ray import at module level. The actual Ray integration adapter
    that inherits from NodeProvider will wrap this class.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        strategy: ProviderStrategy,
    ) -> None:
        self._registry = registry
        self._strategy = strategy
        self._nodes: dict[str, InstanceHandle] = {}
        self._tags: dict[str, dict[str, str]] = {}
        self._lock = threading.Lock()

    def create_node(
        self,
        node_config: dict[str, Any],
        tags: dict[str, str],
        count: int,
    ) -> dict[str, dict[str, str]] | None:
        """Create `count` nodes. Returns mapping of node_id → tags."""
        created: dict[str, dict[str, str]] = {}

        for _ in range(count):
            provider_name = self._strategy.select(node_config)
            provider = self._registry.get(provider_name)

            gpu_type = node_config.get("gpu_type", "")
            gpu_count = node_config.get("gpu_count", 1)
            docker_image = node_config.get("docker_image", "")

            gpu_specs = provider.available_gpu_specs()
            gpu_spec = self._match_gpu(gpu_specs, gpu_type)

            spec = InstanceSpec(
                gpu_spec=gpu_spec,
                gpu_count=gpu_count,
                docker_image=docker_image,
            )

            handle = provider.create_instance(spec)
            node_id = handle.instance_id

            with self._lock:
                self._nodes[node_id] = handle
                self._tags[node_id] = dict(tags)
                created[node_id] = dict(tags)

            log.info(
                f"Node created: {node_id} on {provider_name} "
                f"(GPU: {gpu_spec.name} x{gpu_count})"
            )

        return created if created else None

    def terminate_node(self, node_id: str) -> dict[str, Any] | None:
        with self._lock:
            handle = self._nodes.get(node_id)
            if handle is None:
                log.warning(f"terminate_node: unknown node {node_id}")
                return None

        if handle.provider_name == "static":
            log.warning(f"Cannot terminate static node {node_id}")
            return None

        provider = self._registry.get(handle.provider_name)
        provider.terminate_instance(handle)

        with self._lock:
            self._nodes.pop(node_id, None)
            self._tags.pop(node_id, None)

        log.info(f"Node terminated: {node_id}")
        return {"node_id": node_id}

    def terminate_nodes(self, node_ids: list[str]) -> dict[str, Any] | None:
        results: dict[str, Any] = {}
        for nid in node_ids:
            result = self.terminate_node(nid)
            if result:
                results[nid] = result
        return results if results else None

    def non_terminated_nodes(self, tag_filters: dict[str, str]) -> list[str]:
        with self._lock:
            result: list[str] = []
            for node_id, tags in self._tags.items():
                match = all(tags.get(k) == v for k, v in tag_filters.items())
                if match:
                    result.append(node_id)
            return result

    def is_running(self, node_id: str) -> bool:
        with self._lock:
            handle = self._nodes.get(node_id)
        if handle is None:
            return False
        if handle.provider_name == "static":
            return True
        provider = self._registry.get(handle.provider_name)
        status = provider.get_status(handle)
        return status == InstanceStatus.RUNNING

    def is_terminated(self, node_id: str) -> bool:
        with self._lock:
            return node_id not in self._nodes

    def node_tags(self, node_id: str) -> dict[str, str]:
        with self._lock:
            return dict(self._tags.get(node_id, {}))

    def set_node_tags(self, node_id: str, tags: dict[str, str]) -> None:
        with self._lock:
            if node_id in self._tags:
                self._tags[node_id].update(tags)

    def internal_ip(self, node_id: str) -> str:
        with self._lock:
            handle = self._nodes.get(node_id)
        return handle.internal_ip if handle else ""

    def external_ip(self, node_id: str) -> str:
        with self._lock:
            handle = self._nodes.get(node_id)
        return handle.external_ip if handle else ""

    def get_all_nodes(self) -> dict[str, InstanceHandle]:
        with self._lock:
            return dict(self._nodes)

    def register_static_nodes(self, handles: list[InstanceHandle]) -> None:
        """Register pre-existing static nodes into the node tracking state."""
        with self._lock:
            for handle in handles:
                self._nodes[handle.instance_id] = handle
                self._tags[handle.instance_id] = dict(handle.tags)
        log.info(f"Registered {len(handles)} static nodes")

    def register_rented_node(self, handle: InstanceHandle) -> None:
        """Register a dynamically rented instance as a tracked node."""
        with self._lock:
            self._nodes[handle.instance_id] = handle
            self._tags[handle.instance_id] = dict(handle.tags)
        log.info(f"Registered rented node: {handle.instance_id} ({handle.provider_name})")

    @staticmethod
    def _match_gpu(specs: list[GPUSpec], requested_type: str) -> GPUSpec:
        if not specs:
            raise RuntimeError("Provider has no available GPU specs")
        if not requested_type:
            return specs[0]
        for s in specs:
            if requested_type.lower() in s.name.lower():
                return s
        raise RuntimeError(f"GPU type '{requested_type}' not found in provider")
