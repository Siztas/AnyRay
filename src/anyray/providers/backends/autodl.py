"""AutoDL cloud provider backend."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from anyray.models import (
    ConnectionInfo,
    GPUSpec,
    InstanceHandle,
    InstanceSpec,
    InstanceStatus,
    PlatformImage,
)

log = logging.getLogger(__name__)

_API_BASE = "https://api.autodl.com"

_DEFAULT_IMAGE = "image-pytorch-2.1.0-cuda12.1"

_PUBLIC_IMAGES: tuple[PlatformImage, ...] = (
    PlatformImage(image_id="image-pytorch-2.1.0-cuda12.1", name="PyTorch 2.1.0 / CUDA 12.1", provider="autodl", framework="PyTorch 2.1", cuda_version="12.1", python_version="3.10"),
    PlatformImage(image_id="image-pytorch-2.0.0-cuda11.8", name="PyTorch 2.0.0 / CUDA 11.8", provider="autodl", framework="PyTorch 2.0", cuda_version="11.8", python_version="3.10"),
    PlatformImage(image_id="image-pytorch-1.13.0-cuda11.6", name="PyTorch 1.13.0 / CUDA 11.6", provider="autodl", framework="PyTorch 1.13", cuda_version="11.6", python_version="3.8"),
    PlatformImage(image_id="image-tensorflow-2.14.0-cuda12.2", name="TensorFlow 2.14 / CUDA 12.2", provider="autodl", framework="TensorFlow 2.14", cuda_version="12.2", python_version="3.10"),
    PlatformImage(image_id="image-tensorflow-2.12.0-cuda11.8", name="TensorFlow 2.12 / CUDA 11.8", provider="autodl", framework="TensorFlow 2.12", cuda_version="11.8", python_version="3.10"),
    PlatformImage(image_id="image-miniconda-cuda12.1", name="Miniconda / CUDA 12.1", provider="autodl", framework="", cuda_version="12.1", python_version="3.10"),
    PlatformImage(image_id="image-miniconda-cuda11.8", name="Miniconda / CUDA 11.8", provider="autodl", framework="", cuda_version="11.8", python_version="3.10"),
)


class AutoDLProvider:
    """
    AutoDL (autodl.com) cloud GPU provider.
    Implements CloudProvider Protocol.

    Requires a developer token from AutoDL console → Settings → Developer Token.
    The account must have "Container Instance Pro" enabled for API instance creation.
    """

    def __init__(
        self,
        token: str = "",
        token_encrypted: str = "",
        api_base: str = _API_BASE,
        timeout: float = 30.0,
    ) -> None:
        self._token = token
        self._api_base = api_base.rstrip("/")
        self._client = httpx.Client(
            base_url=self._api_base,
            headers={"Authorization": self._token},
            timeout=timeout,
        )
        self._gpu_specs: list[GPUSpec] | None = None
        self._images_cache: list[PlatformImage] | None = None

    @property
    def name(self) -> str:
        return "autodl"

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle:
        image_id = spec.platform_image_id or _DEFAULT_IMAGE
        payload: dict[str, Any] = {
            "gpu_spec_uuid": spec.gpu_spec.spec_id,
            "req_gpu_amount": spec.gpu_count,
            "image_uuid": image_id,
            "expand_system_disk_by_gb": 0,
            "cuda_v_from": 118,
        }
        if spec.region:
            payload["data_center_list"] = [spec.region]
        if spec.startup_command:
            payload["start_command"] = spec.startup_command

        resp = self._request("POST", "/api/v1/dev/instance/pro/create", json=payload)
        data = resp.get("data", {})
        instance_uuid = data.get("instance_uuid", "")

        handle = InstanceHandle(
            instance_id=f"autodl:{instance_uuid}",
            provider_name="autodl",
            platform_id=instance_uuid,
            spec=spec,
            status=InstanceStatus.CREATING,
        )
        log.info(f"AutoDL instance created: {instance_uuid} (image={image_id})")
        return handle

    def terminate_instance(self, handle: InstanceHandle) -> None:
        self._request(
            "POST",
            "/api/v1/dev/instance/pro/ops",
            json={
                "instance_uuid": handle.platform_id,
                "action": "poweroff",
            },
        )
        log.info(f"AutoDL instance terminated: {handle.platform_id}")

    def list_instances(self) -> list[InstanceHandle]:
        resp = self._request("GET", "/api/v1/dev/instance/pro/list")
        instances = resp.get("data", {}).get("list", [])
        result: list[InstanceHandle] = []
        for inst in instances:
            gpu_spec = GPUSpec(
                name=inst.get("gpu_type", "unknown"),
                vram_gb=0,
                provider="autodl",
                spec_id=inst.get("gpu_spec_uuid", ""),
            )
            handle = InstanceHandle(
                instance_id=f"autodl:{inst['uuid']}",
                provider_name="autodl",
                platform_id=inst["uuid"],
                spec=InstanceSpec(gpu_spec=gpu_spec),
                status=self._map_status(inst.get("status", "")),
                internal_ip=inst.get("private_ip", ""),
                external_ip=inst.get("public_ip", ""),
                ssh_port=inst.get("ssh_port", 22),
            )
            result.append(handle)
        return result

    def get_status(self, handle: InstanceHandle) -> InstanceStatus:
        resp = self._request(
            "GET",
            f"/api/v1/dev/instance/pro/{handle.platform_id}",
        )
        status_str = resp.get("data", {}).get("status", "")
        return self._map_status(status_str)

    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo:
        resp = self._request(
            "GET",
            f"/api/v1/dev/instance/pro/{handle.platform_id}",
        )
        data = resp.get("data", {})
        return ConnectionInfo(
            host=data.get("public_ip", data.get("private_ip", "")),
            port=data.get("ssh_port", 22),
            username="root",
        )

    def available_gpu_specs(self) -> list[GPUSpec]:
        if self._gpu_specs is not None:
            return self._gpu_specs

        self._gpu_specs = [
            GPUSpec(name="RTX 4090", vram_gb=24, provider="autodl", spec_id="rtx4090-p", hourly_cost=2.0),
            GPUSpec(name="RTX 3090", vram_gb=24, provider="autodl", spec_id="rtx3090-p", hourly_cost=1.2),
            GPUSpec(name="A100-80G", vram_gb=80, provider="autodl", spec_id="a100-80g-p", hourly_cost=8.0),
            GPUSpec(name="A100-40G", vram_gb=40, provider="autodl", spec_id="a100-40g-p", hourly_cost=5.0),
            GPUSpec(name="A800-80G", vram_gb=80, provider="autodl", spec_id="a800-80g-p", hourly_cost=7.5),
            GPUSpec(name="H100-80G", vram_gb=80, provider="autodl", spec_id="h100-80g-p", hourly_cost=15.0),
            GPUSpec(name="L40S", vram_gb=48, provider="autodl", spec_id="l40s-p", hourly_cost=4.5),
        ]
        return self._gpu_specs

    def list_images(self, public_only: bool = True) -> list[PlatformImage]:
        if self._images_cache is not None:
            return self._images_cache

        images: list[PlatformImage] = list(_PUBLIC_IMAGES)

        if not public_only:
            try:
                resp = self._request(
                    "POST",
                    "/api/v1/dev/image/private/list",
                    json={"page_index": 1, "page_size": 100},
                )
                for img in resp.get("data", {}).get("list", []):
                    images.append(PlatformImage(
                        image_id=img.get("image_uuid", ""),
                        name=img.get("image_name", ""),
                        provider="autodl",
                        is_public=False,
                    ))
            except Exception:
                log.exception("Failed to fetch AutoDL private images")

        self._images_cache = images
        return images

    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float:
        return spec.gpu_spec.hourly_cost * spec.gpu_count * hours

    def get_balance(self) -> float:
        resp = self._request("GET", "/api/v1/dev/user/info")
        balance = resp.get("data", {}).get("balance", 0)
        return float(balance)

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        resp = self._client.request(method, path, **kwargs)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        if data.get("code") not in (None, "Success", 0, "0"):
            msg = data.get("msg", data.get("message", str(data)))
            raise RuntimeError(f"AutoDL API error: {msg}")
        return data

    @staticmethod
    def _map_status(status: str) -> InstanceStatus:
        mapping: dict[str, InstanceStatus] = {
            "creating": InstanceStatus.CREATING,
            "running": InstanceStatus.RUNNING,
            "stopping": InstanceStatus.STOPPING,
            "stopped": InstanceStatus.STOPPED,
            "shutdown": InstanceStatus.STOPPED,
            "terminated": InstanceStatus.TERMINATED,
            "error": InstanceStatus.ERROR,
        }
        return mapping.get(status.lower(), InstanceStatus.ERROR)
