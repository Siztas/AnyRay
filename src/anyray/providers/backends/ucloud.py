"""UCloud (ucloud.cn) GPU cloud provider backend.

Uses UCloud REST API with SHA1 signature authentication.
API docs: https://docs.ucloud.cn/api/summary/overview
"""

from __future__ import annotations

import hashlib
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

_API_BASE = "https://api.ucloud.cn"

_DEFAULT_IMAGE = "uimage-pytorch2.1-cuda12.1"

_GPU_SPECS: tuple[GPUSpec, ...] = (
    GPUSpec(name="V100-16G", vram_gb=16, provider="ucloud", spec_id="gpu-v100", hourly_cost=12.0),
    GPUSpec(name="V100S-32G", vram_gb=32, provider="ucloud", spec_id="gpu-v100s", hourly_cost=18.0),
    GPUSpec(name="T4-16G", vram_gb=16, provider="ucloud", spec_id="gpu-t4", hourly_cost=6.5),
    GPUSpec(name="P40-24G", vram_gb=24, provider="ucloud", spec_id="gpu-p40", hourly_cost=8.0),
    GPUSpec(name="A100-40G", vram_gb=40, provider="ucloud", spec_id="gpu-a100-40g", hourly_cost=25.0),
    GPUSpec(name="A100-80G", vram_gb=80, provider="ucloud", spec_id="gpu-a100-80g", hourly_cost=35.0),
)

_PUBLIC_IMAGES: tuple[PlatformImage, ...] = (
    PlatformImage(image_id="uimage-pytorch2.1-cuda12.1", name="PyTorch 2.1 / CUDA 12.1 / Ubuntu 22.04", provider="ucloud", framework="PyTorch 2.1", cuda_version="12.1", python_version="3.10"),
    PlatformImage(image_id="uimage-pytorch2.0-cuda11.8", name="PyTorch 2.0 / CUDA 11.8 / Ubuntu 22.04", provider="ucloud", framework="PyTorch 2.0", cuda_version="11.8", python_version="3.10"),
    PlatformImage(image_id="uimage-tensorflow2.14-cuda12.2", name="TensorFlow 2.14 / CUDA 12.2 / Ubuntu 22.04", provider="ucloud", framework="TensorFlow 2.14", cuda_version="12.2", python_version="3.10"),
    PlatformImage(image_id="uimage-ubuntu2204-cuda12.1", name="Ubuntu 22.04 / CUDA 12.1 (bare)", provider="ucloud", framework="", cuda_version="12.1", python_version=""),
    PlatformImage(image_id="uimage-ubuntu2204-cuda11.8", name="Ubuntu 22.04 / CUDA 11.8 (bare)", provider="ucloud", framework="", cuda_version="11.8", python_version=""),
)


class UCloudProvider:
    """
    UCloud (ucloud.cn) GPU cloud provider.
    Implements CloudProvider Protocol.

    Requires PublicKey + PrivateKey from UCloud console → API Key management.
    All API calls are authenticated via SHA1(sorted_params + PrivateKey) signature.
    """

    def __init__(
        self,
        public_key: str = "",
        private_key: str = "",
        project_id: str = "",
        region: str = "cn-bj2",
        api_base: str = _API_BASE,
        timeout: float = 30.0,
    ) -> None:
        self._public_key = public_key
        self._private_key = private_key
        self._project_id = project_id
        self._region = region
        self._api_base = api_base.rstrip("/")
        self._client = httpx.Client(timeout=timeout)
        self._images_cache: list[PlatformImage] | None = None

    @property
    def name(self) -> str:
        return "ucloud"

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle:
        image_id = spec.platform_image_id or _DEFAULT_IMAGE
        gpu_spec_id = spec.gpu_spec.spec_id

        params: dict[str, Any] = {
            "Action": "CreateUHostInstance",
            "Region": self._region,
            "Zone": f"{self._region}-02",
            "ImageId": image_id,
            "LoginMode": "Password",
            "Password": "",  # will be set via SSH key in practice
            "MachineType": "GPU",
            "MinimalCpuPlatform": "Intel/Auto",
            "GPU": spec.gpu_count,
            "GpuType": gpu_spec_id,
            "CPU": max(spec.gpu_count * 8, 4),
            "Memory": max(spec.gpu_count * 32768, 16384),
            "ChargeType": "Dynamic",  # pay-as-you-go
            "Name": f"anyray-{gpu_spec_id}-{spec.gpu_count}",
            "Disks.0.Size": 100,
            "Disks.0.Type": "CLOUD_SSD",
            "Disks.0.IsBoot": "True",
        }

        resp = self._request(params)
        uhost_id = resp.get("UHostIds", [""])[0] if resp.get("UHostIds") else ""

        handle = InstanceHandle(
            instance_id=f"ucloud:{uhost_id}",
            provider_name="ucloud",
            platform_id=uhost_id,
            spec=spec,
            status=InstanceStatus.CREATING,
        )
        log.info(f"UCloud instance created: {uhost_id} (image={image_id}, gpu={gpu_spec_id}x{spec.gpu_count})")
        return handle

    def terminate_instance(self, handle: InstanceHandle) -> None:
        # UCloud requires stop before terminate
        self._request({
            "Action": "StopUHostInstance",
            "Region": self._region,
            "UHostId": handle.platform_id,
        })
        self._request({
            "Action": "TerminateUHostInstance",
            "Region": self._region,
            "UHostId": handle.platform_id,
            "Destroy": 1,
        })
        log.info(f"UCloud instance terminated: {handle.platform_id}")

    def list_instances(self) -> list[InstanceHandle]:
        resp = self._request({
            "Action": "DescribeUHostInstance",
            "Region": self._region,
            "Limit": 100,
        })
        result: list[InstanceHandle] = []
        for inst in resp.get("UHostSet", []):
            gpu_count = inst.get("GPU", 0)
            if gpu_count == 0:
                continue

            gpu_spec = GPUSpec(
                name=inst.get("GpuType", "unknown"),
                vram_gb=0,
                provider="ucloud",
                spec_id=inst.get("GpuType", ""),
            )
            ip_set = inst.get("IPSet", [])
            external_ip = ""
            internal_ip = ""
            for ip_info in ip_set:
                if ip_info.get("Type") == "Private":
                    internal_ip = ip_info.get("IP", "")
                else:
                    external_ip = ip_info.get("IP", "")

            handle = InstanceHandle(
                instance_id=f"ucloud:{inst['UHostId']}",
                provider_name="ucloud",
                platform_id=inst["UHostId"],
                spec=InstanceSpec(gpu_spec=gpu_spec, gpu_count=gpu_count),
                status=self._map_status(inst.get("State", "")),
                internal_ip=internal_ip,
                external_ip=external_ip,
            )
            result.append(handle)
        return result

    def get_status(self, handle: InstanceHandle) -> InstanceStatus:
        resp = self._request({
            "Action": "DescribeUHostInstance",
            "Region": self._region,
            "UHostIds.0": handle.platform_id,
        })
        hosts = resp.get("UHostSet", [])
        if not hosts:
            return InstanceStatus.TERMINATED
        return self._map_status(hosts[0].get("State", ""))

    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo:
        resp = self._request({
            "Action": "DescribeUHostInstance",
            "Region": self._region,
            "UHostIds.0": handle.platform_id,
        })
        hosts = resp.get("UHostSet", [])
        if not hosts:
            raise RuntimeError(f"UCloud instance not found: {handle.platform_id}")

        inst = hosts[0]
        ip_set = inst.get("IPSet", [])
        host_ip = ""
        for ip_info in ip_set:
            if ip_info.get("Type") != "Private":
                host_ip = ip_info.get("IP", "")
                break
        if not host_ip:
            for ip_info in ip_set:
                host_ip = ip_info.get("IP", "")
                if host_ip:
                    break

        return ConnectionInfo(
            host=host_ip,
            port=22,
            username="root",
        )

    def available_gpu_specs(self) -> list[GPUSpec]:
        return list(_GPU_SPECS)

    def list_images(self, public_only: bool = True) -> list[PlatformImage]:
        if self._images_cache is not None:
            return self._images_cache

        images: list[PlatformImage] = list(_PUBLIC_IMAGES)

        if not public_only:
            try:
                resp = self._request({
                    "Action": "DescribeImage",
                    "Region": self._region,
                    "ImageType": "Custom",
                    "Limit": 100,
                })
                for img in resp.get("ImageSet", []):
                    images.append(PlatformImage(
                        image_id=img.get("ImageId", ""),
                        name=img.get("ImageName", ""),
                        provider="ucloud",
                        description=img.get("ImageDescription", ""),
                        is_public=False,
                    ))
            except Exception:
                log.exception("Failed to fetch UCloud custom images")

        self._images_cache = images
        return images

    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float:
        return spec.gpu_spec.hourly_cost * spec.gpu_count * hours

    def get_balance(self) -> float:
        resp = self._request({
            "Action": "GetBalance",
        })
        info_list = resp.get("AccountInfo", {})
        if isinstance(info_list, dict):
            return float(info_list.get("Amount", 0)) / 100.0
        return 0.0

    # -- Internal helpers --

    def _sign(self, params: dict[str, Any]) -> str:
        """UCloud SHA1 signature: sorted(key+value) + PrivateKey."""
        items = sorted(params.items())
        param_str = "".join(f"{k}{v}" for k, v in items)
        param_str += self._private_key
        return hashlib.sha1(param_str.encode()).hexdigest()

    def _request(self, params: dict[str, Any]) -> dict[str, Any]:
        params["PublicKey"] = self._public_key
        if self._project_id:
            params.setdefault("ProjectId", self._project_id)
        params["Signature"] = self._sign(params)

        resp = self._client.get(self._api_base, params=params)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        ret_code = data.get("RetCode", -1)
        if ret_code != 0:
            msg = data.get("Message", str(data))
            raise RuntimeError(f"UCloud API error (RetCode={ret_code}): {msg}")
        return data

    @staticmethod
    def _map_status(state: str) -> InstanceStatus:
        mapping: dict[str, InstanceStatus] = {
            "Initializing": InstanceStatus.CREATING,
            "Starting": InstanceStatus.CREATING,
            "Running": InstanceStatus.RUNNING,
            "Stopping": InstanceStatus.STOPPING,
            "Stopped": InstanceStatus.STOPPED,
            "Install Fail": InstanceStatus.ERROR,
            "Rebooting": InstanceStatus.RUNNING,
        }
        return mapping.get(state, InstanceStatus.ERROR)
