"""AnyRay — main facade class tying all subsystems together."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from anyray.audit.logger import AuditLogger
from anyray.audit.models import AuditAction
from anyray.audit.store import AuditStore
from anyray.config import AnyRayConfig
from anyray.models import DeploymentSpec, JobHandle, JobSpec
from anyray.providers.node_provider import AnyRayNodeProvider, ProviderStrategy
from anyray.providers.protocol import CloudProvider
from anyray.providers.registry import ProviderRegistry
from anyray.providers.static import StaticProvider
from anyray.ray_manager import RayManager
from anyray.scheduler.reservation import ReservationManager
from anyray.scheduler.scheduler import Scheduler, SelectionStrategy
from anyray.scheduler.warm_pool import WarmPool
from anyray.services.docker import DockerRuntime
from anyray.services.jobs import JobManager
from anyray.services.serve import ServeDeployment, ServeManager
from anyray.wallet.manager import WalletManager

log = logging.getLogger(__name__)


class AnyRay:
    """
    Top-level orchestrator. Entry point for all AnyRay operations.

    Usage:
        cluster = AnyRay.from_config("anyray.toml")
        cluster.register_provider(AutoDLProvider(token="..."))
        cluster.deploy_serve(name="llm", ...)
        cluster.submit_job(name="train", ...)
    """

    def __init__(self, config: AnyRayConfig | None = None) -> None:
        self._config = config or AnyRayConfig.empty()
        self._registry = ProviderRegistry()
        self._static = StaticProvider()
        self._strategy = ProviderStrategy(
            self._registry,
            priority=self._config.provider_priority,
        )
        self._node_provider = AnyRayNodeProvider(
            registry=self._registry,
            strategy=self._strategy,
        )
        self._audit_store = AuditStore(
            db_path=self._config.audit.get("db_path", "~/.anyray/audit.db")
        )
        self._audit = AuditLogger(self._audit_store)
        self._docker = DockerRuntime()
        self._serve_manager = ServeManager(
            head_address=self._config.head_address,
        )
        self._job_manager = JobManager(
            head_address=self._config.head_address,
            docker_runtime=self._docker,
        )
        self._wallet = WalletManager(
            registry=self._registry,
            audit=self._audit,
            max_daily_budget=self._config.max_daily_budget,
        )
        self._scheduler = Scheduler(
            registry=self._registry,
            strategy=SelectionStrategy(
                self._config.scheduler.get("strategy", "balanced")
            ),
            priority_order=self._config.provider_priority,
        )
        self._reservations = ReservationManager()
        self._warm_pool = WarmPool()
        self._ray_manager = RayManager(
            head_address=self._config.head_address,
            dashboard_port=int(self._config.ray.get("dashboard_port", 8265)),
            metrics_export_port=int(self._config.ray.get("metrics_export_port", 8090)),
        )

        self._setup_static_nodes()
        self._load_providers_from_config()

        log.info("AnyRay initialized")

    @classmethod
    def from_config(cls, path: str | Path) -> AnyRay:
        config = AnyRayConfig.from_file(path)
        return cls(config)

    # -- Provider management --

    def register_provider(self, provider: CloudProvider) -> None:
        self._registry.register(provider)
        self._audit.log_provider_event(
            AuditAction.REGISTER,
            provider.name,
            details={"gpu_specs": [s.name for s in provider.available_gpu_specs()]},
        )

    def unregister_provider(self, name: str) -> None:
        self._registry.unregister(name)
        self._audit.log_provider_event(AuditAction.UNREGISTER, name)

    def list_providers(self) -> list[str]:
        names = self._registry.list_names()
        if self._static.list_instances():
            names = ["static"] + names
        return names

    # -- Serve deployments --

    def deploy_serve(
        self,
        name: str,
        import_path: str,
        platform_image_id: str = "",
        docker_image: str = "",
        gpu_per_replica: int = 1,
        gpu_type: str = "",
        min_replicas: int = 0,
        max_replicas: int = 8,
        idle_timeout_s: int = 600,
        target_ongoing_requests: int = 1,
        keepalive: bool = False,
    ) -> ServeDeployment:
        spec = DeploymentSpec(
            name=name,
            import_path=import_path,
            platform_image_id=platform_image_id,
            docker_image=docker_image,
            gpu_per_replica=gpu_per_replica,
            gpu_type=gpu_type,
            min_replicas=min_replicas,
            max_replicas=max_replicas,
            idle_timeout_s=idle_timeout_s,
            target_ongoing_requests=target_ongoing_requests,
            keepalive=keepalive,
        )

        deployment = self._serve_manager.deploy(spec)

        self._audit.log_serve_event(
            AuditAction.DEPLOY,
            name,
            details=spec.model_dump(),
        )
        return deployment

    def delete_serve(self, name: str) -> None:
        self._serve_manager.delete(name)
        self._audit.log_serve_event(AuditAction.DELETE, name)

    def list_serve_deployments(self) -> list[ServeDeployment]:
        return self._serve_manager.list_deployments()

    # -- Job submission --

    def submit_job(
        self,
        name: str,
        entrypoint: str,
        platform_image_id: str = "",
        docker_image: str = "",
        num_gpus: int = 1,
        gpu_type: str = "",
        runtime_env: dict | None = None,
        interactive: bool = False,
        node_host: str = "",
    ) -> JobHandle:
        spec = JobSpec(
            name=name,
            entrypoint=entrypoint,
            platform_image_id=platform_image_id,
            docker_image=docker_image,
            num_gpus=num_gpus,
            gpu_type=gpu_type,
            runtime_env=runtime_env,
            interactive=interactive,
        )

        handle = self._job_manager.submit(spec, node_host=node_host)

        self._audit.log_job_event(
            AuditAction.SUBMIT,
            handle.job_id,
            details={"name": name, "gpus": num_gpus, "interactive": interactive},
        )
        return handle

    def cancel_job(self, job_id: str) -> None:
        self._job_manager.cancel(job_id)
        self._audit.log_job_event(AuditAction.CANCEL, job_id)

    def attach(self, job_id: str) -> str:
        """Get the attach command for an interactive job."""
        return self._job_manager.attach_command(job_id)

    def start_job(self, job_id: str) -> None:
        """Start the entrypoint of an interactive job after manual configuration."""
        self._job_manager.start_entrypoint(job_id)
        self._audit.log_job_event(AuditAction.START, job_id)

    def list_jobs(self) -> list[JobHandle]:
        return self._job_manager.list_jobs()

    # -- Subsystem access --

    @property
    def node_provider(self) -> AnyRayNodeProvider:
        return self._node_provider

    @property
    def registry(self) -> ProviderRegistry:
        return self._registry

    @property
    def audit(self) -> AuditLogger:
        return self._audit

    @property
    def config(self) -> AnyRayConfig:
        return self._config

    @property
    def wallet(self) -> WalletManager:
        return self._wallet

    @property
    def serve_manager(self) -> ServeManager:
        return self._serve_manager

    @property
    def job_manager(self) -> JobManager:
        return self._job_manager

    @property
    def scheduler(self) -> Scheduler:
        return self._scheduler

    @property
    def reservations(self) -> ReservationManager:
        return self._reservations

    @property
    def warm_pool(self) -> WarmPool:
        return self._warm_pool

    @property
    def ray_manager(self) -> RayManager:
        return self._ray_manager

    def start_ray(self, force_head: bool = False) -> dict[str, Any]:
        """Start Ray head node or connect to existing cluster. Returns cluster info."""
        info = self._ray_manager.init_or_connect(force_head=force_head)
        self._audit.log_provider_event(
            AuditAction.CREATE,
            "ray",
            details={
                "dashboard_url": info.dashboard_url,
                "node_count": info.node_count,
                "is_head": info.is_head,
            },
        )
        return {
            "dashboard_url": info.dashboard_url,
            "node_count": info.node_count,
            "is_head": info.is_head,
            "address": info.address,
        }

    def shutdown_ray(self) -> None:
        self._ray_manager.shutdown()

    # -- Internal setup --

    def _setup_static_nodes(self) -> None:
        keepalive_hosts = set(self._config.keepalive_hosts)

        static_cfgs = self._config.static_hosts
        for cfg in static_cfgs:
            host = cfg if isinstance(cfg, str) else cfg.get("host", "")
            if host:
                is_keepalive = host in keepalive_hosts
                node_cfg: dict[str, Any] = (
                    {"host": host, "keepalive": is_keepalive}
                    if isinstance(cfg, str)
                    else {**cfg, "keepalive": is_keepalive or cfg.get("keepalive", False)}
                )
                from anyray.providers.static import StaticNodeConfig

                self._static.add_node(StaticNodeConfig(**node_cfg))

        for host in keepalive_hosts:
            existing = [h for h in self._static.list_instances() if h.internal_ip == host]
            if not existing:
                from anyray.providers.static import StaticNodeConfig

                self._static.add_node(StaticNodeConfig(host=host, keepalive=True))

        static_instances = self._static.list_instances()
        if static_instances:
            self._node_provider.register_static_nodes(static_instances)

    def _load_providers_from_config(self) -> None:
        providers_cfg = self._config.providers
        if providers_cfg:
            self._registry.load_from_config(providers_cfg)
