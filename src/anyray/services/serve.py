"""Ray Serve deployment management — scale-to-zero and keepalive modes."""

from __future__ import annotations

import logging
from typing import Any

from anyray.models import DeploymentSpec

log = logging.getLogger(__name__)


class ServeDeployment:
    """Tracks a single Ray Serve deployment and its configuration."""

    def __init__(self, spec: DeploymentSpec) -> None:
        self.spec = spec
        self.current_replicas: int = spec.min_replicas
        self._active = False

    @property
    def is_scale_to_zero(self) -> bool:
        return self.spec.min_replicas == 0

    @property
    def is_keepalive(self) -> bool:
        return self.spec.keepalive or self.spec.min_replicas > 0


class ServeManager:
    """
    Manages Ray Serve deployments. Bridges AnyRay's deployment API with
    Ray Serve's autoscaling configuration.

    Deployment flow:
    1. User calls deploy_serve() → creates DeploymentSpec
    2. ServeManager translates to Ray Serve config
    3. Ray Serve's autoscaler handles replica scaling
    4. When replicas need nodes, Ray's cluster autoscaler calls AnyRayNodeProvider
    """

    def __init__(self, head_address: str = "auto") -> None:
        self._head_address = head_address
        self._deployments: dict[str, ServeDeployment] = {}

    def deploy(self, spec: DeploymentSpec) -> ServeDeployment:
        """Deploy or update a Ray Serve application."""
        serve_config = self._build_serve_config(spec)

        if self._is_ray_available():
            self._apply_ray_serve(spec, serve_config)
        else:
            log.warning(
                "Ray runtime not available, deployment registered but not applied. "
                "Start the Ray cluster first."
            )

        deployment = ServeDeployment(spec)
        deployment._active = True
        self._deployments[spec.name] = deployment

        log.info(
            f"Serve deployment '{spec.name}': "
            f"replicas={spec.min_replicas}-{spec.max_replicas}, "
            f"scale_to_zero={deployment.is_scale_to_zero}, "
            f"keepalive={deployment.is_keepalive}"
        )
        return deployment

    def delete(self, name: str) -> None:
        deployment = self._deployments.pop(name, None)
        if deployment is None:
            raise KeyError(f"Deployment '{name}' not found")

        if self._is_ray_available():
            self._delete_ray_serve(name)

        log.info(f"Serve deployment deleted: {name}")

    def get(self, name: str) -> ServeDeployment:
        if name not in self._deployments:
            raise KeyError(f"Deployment '{name}' not found")
        return self._deployments[name]

    def list_deployments(self) -> list[ServeDeployment]:
        return list(self._deployments.values())

    def get_status(self, name: str) -> dict[str, Any]:
        """Query runtime status from Ray Serve."""
        if not self._is_ray_available():
            deployment = self.get(name)
            return {
                "name": name,
                "status": "registered",
                "replicas": deployment.current_replicas,
                "spec": deployment.spec.model_dump(),
            }

        try:
            from ray import serve as ray_serve

            status = ray_serve.status()
            app_status = status.applications.get(name, None)
            if app_status:
                return {
                    "name": name,
                    "status": app_status.status,
                    "deployments": {
                        d_name: {
                            "status": d.status,
                            "replicas": len(d.replica_states) if hasattr(d, "replica_states") else 0,
                        }
                        for d_name, d in (app_status.deployments or {}).items()
                    },
                }
        except Exception:
            log.exception(f"Failed to get Ray Serve status for {name}")

        return {"name": name, "status": "unknown"}

    def _build_serve_config(self, spec: DeploymentSpec) -> dict[str, Any]:
        """Translate DeploymentSpec into Ray Serve deployment config."""
        autoscaling_config: dict[str, Any] = {
            "min_replicas": spec.min_replicas,
            "max_replicas": spec.max_replicas,
            "target_ongoing_requests": spec.target_ongoing_requests,
        }

        if spec.min_replicas == 0:
            autoscaling_config["downscale_delay_s"] = spec.idle_timeout_s
            autoscaling_config["upscale_delay_s"] = 0

        ray_actor_options: dict[str, Any] = {}
        if spec.gpu_per_replica > 0:
            ray_actor_options["num_gpus"] = spec.gpu_per_replica

        return {
            "name": spec.name,
            "import_path": spec.import_path,
            "autoscaling_config": autoscaling_config,
            "ray_actor_options": ray_actor_options,
        }

    def _apply_ray_serve(self, spec: DeploymentSpec, serve_config: dict[str, Any]) -> None:
        """Actually deploy to Ray Serve runtime."""
        try:
            from ray import serve as ray_serve

            ray_serve.run(
                ray_serve.deployment(spec.import_path).options(
                    name=spec.name,
                    num_replicas=None,
                    autoscaling_config=serve_config["autoscaling_config"],
                    ray_actor_options=serve_config.get("ray_actor_options"),
                ).bind(),
                name=spec.name,
            )
        except ImportError:
            log.error("ray[serve] not installed")
            raise
        except Exception:
            log.exception(f"Failed to deploy '{spec.name}' to Ray Serve")
            raise

    def _delete_ray_serve(self, name: str) -> None:
        try:
            from ray import serve as ray_serve

            ray_serve.delete(name)
        except Exception:
            log.exception(f"Failed to delete Ray Serve app '{name}'")

    @staticmethod
    def _is_ray_available() -> bool:
        try:
            import ray

            return ray.is_initialized()
        except ImportError:
            return False
