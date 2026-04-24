"""Cold start optimization — pre-warming and instance pool management."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from anyray.models import InstanceHandle, InstanceSpec, GPUSpec

log = logging.getLogger(__name__)


@dataclass
class WarmPoolConfig:
    """Configuration for a warm pool of pre-created instances."""

    gpu_type: str
    provider: str
    platform_image_id: str = ""
    pool_size: int = 1
    idle_timeout_s: int = 1800
    gpu_count: int = 1


@dataclass
class WarmInstance:
    handle: InstanceHandle
    created_at: float = field(default_factory=time.time)
    last_claimed_at: float = 0.0
    in_use: bool = False


class WarmPool:
    """
    Maintains a pool of pre-warmed instances to reduce cold start latency.
    Instances are created proactively, kept idle until claimed by a deployment
    or job, and recycled after use.
    """

    def __init__(self) -> None:
        self._pools: dict[str, list[WarmInstance]] = {}
        self._configs: dict[str, WarmPoolConfig] = {}
        self._lock = threading.Lock()

    def register_pool(self, pool_id: str, config: WarmPoolConfig) -> None:
        with self._lock:
            self._configs[pool_id] = config
            self._pools[pool_id] = []
        log.info(
            f"Warm pool registered: {pool_id} "
            f"(gpu={config.gpu_type}, size={config.pool_size}, provider={config.provider})"
        )

    def unregister_pool(self, pool_id: str) -> None:
        with self._lock:
            self._configs.pop(pool_id, None)
            self._pools.pop(pool_id, None)

    def add_instance(self, pool_id: str, handle: InstanceHandle) -> None:
        with self._lock:
            if pool_id not in self._pools:
                raise KeyError(f"Pool '{pool_id}' not registered")
            self._pools[pool_id].append(WarmInstance(handle=handle))
        log.info(f"Instance added to warm pool '{pool_id}': {handle.instance_id}")

    def claim(self, pool_id: str) -> InstanceHandle | None:
        """Claim an available warm instance from the pool."""
        with self._lock:
            instances = self._pools.get(pool_id, [])
            for inst in instances:
                if not inst.in_use:
                    inst.in_use = True
                    inst.last_claimed_at = time.time()
                    log.info(f"Warm instance claimed from '{pool_id}': {inst.handle.instance_id}")
                    return inst.handle
        return None

    def release(self, pool_id: str, instance_id: str) -> None:
        """Release a claimed instance back to the pool."""
        with self._lock:
            instances = self._pools.get(pool_id, [])
            for inst in instances:
                if inst.handle.instance_id == instance_id:
                    inst.in_use = False
                    log.info(f"Warm instance released to '{pool_id}': {instance_id}")
                    return

    def get_idle_instances(self, pool_id: str) -> list[WarmInstance]:
        """Return instances that have been idle beyond their timeout."""
        config = self._configs.get(pool_id)
        if config is None:
            return []

        now = time.time()
        result: list[WarmInstance] = []
        with self._lock:
            for inst in self._pools.get(pool_id, []):
                if not inst.in_use:
                    idle_time = now - max(inst.created_at, inst.last_claimed_at)
                    if idle_time > config.idle_timeout_s:
                        result.append(inst)
        return result

    def remove_instance(self, pool_id: str, instance_id: str) -> None:
        with self._lock:
            instances = self._pools.get(pool_id, [])
            self._pools[pool_id] = [
                i for i in instances if i.handle.instance_id != instance_id
            ]

    def pool_status(self, pool_id: str) -> dict:
        with self._lock:
            instances = self._pools.get(pool_id, [])
            config = self._configs.get(pool_id)
            return {
                "pool_id": pool_id,
                "config": {
                    "gpu_type": config.gpu_type if config else "",
                    "pool_size": config.pool_size if config else 0,
                    "provider": config.provider if config else "",
                },
                "total": len(instances),
                "available": sum(1 for i in instances if not i.in_use),
                "in_use": sum(1 for i in instances if i.in_use),
            }

    def all_pool_ids(self) -> list[str]:
        return list(self._configs.keys())

    def needs_replenishment(self, pool_id: str) -> int:
        """Return number of instances needed to reach target pool_size."""
        config = self._configs.get(pool_id)
        if config is None:
            return 0
        with self._lock:
            available = sum(
                1 for i in self._pools.get(pool_id, []) if not i.in_use
            )
        return max(0, config.pool_size - available)
