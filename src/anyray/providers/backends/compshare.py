"""Compshare (compshare.cn / 优云智算) GPU cloud provider backend.

Uses UCloud-compatible REST API with SHA1 signature authentication.
API base: https://api.compshare.cn
API docs: https://www.compshare.cn/docs/gpus/instance/createcompshareinstance

Dynamic queries:
  - DescribeAvailableCompShareInstanceTypes — GPU specs, availability, VRAM
  - GetCompShareInstancePrice — per-spec pricing (Dynamic hourly)
  - DescribeImage — platform images

Caching strategy:
  - GPU specs (name/vram/price/machine sizes): 5-min TTL
  - Availability (Normal/SoldOut): always fetched fresh, never cached
  - Images: 5-min TTL
  - API unreachable: return previous cache, or empty list if no cache
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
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

_API_BASE = "https://api.compshare.cn"

_CACHE_TTL_S = 300


@dataclass
class _CachedGpuInfo:
    """Cached GPU spec data (excludes real-time availability)."""
    spec: GPUSpec
    machine_sizes: list[dict[str, Any]] = field(default_factory=list)


class CompshareProvider:
    """
    Compshare (compshare.cn / 优云智算) GPU cloud provider.
    Implements CloudProvider Protocol.

    GPU specs, pricing, and images are fetched dynamically from the API.
    Static data (specs/prices/images) cached 5 minutes.
    Availability (Normal/SoldOut) always queried fresh.

    API keys: https://console.compshare.cn/uaccount/api_manage
    """

    def __init__(
        self,
        public_key: str = "",
        private_key: str = "",
        project_id: str = "",
        region: str = "cn-wlcb",
        zone: str = "",
        api_base: str = _API_BASE,
        timeout: float = 30.0,
    ) -> None:
        self._public_key = public_key
        self._private_key = private_key
        self._project_id = project_id
        self._region = region
        self._zone = zone or f"{region}-01"
        self._api_base = api_base.rstrip("/")
        self._client = httpx.Client(timeout=timeout)

        self._gpu_info_cache: dict[str, _CachedGpuInfo] = {}
        self._gpu_info_ts: float = 0
        self._images_cache: list[PlatformImage] | None = None
        self._images_ts: float = 0

    @property
    def name(self) -> str:
        return "compshare"

    # ── GPU specs ──

    def available_gpu_specs(self) -> list[GPUSpec]:
        self._refresh_gpu_info_if_stale()

        availability = self._fetch_availability()
        available_ids = {name for name, status in availability.items() if status == "Normal"}
        soldout_ids = {name for name, status in availability.items() if status != "Normal"}

        specs: list[GPUSpec] = []
        for spec_id, info in self._gpu_info_cache.items():
            if spec_id in available_ids:
                specs.insert(0, info.spec)
            elif spec_id in soldout_ids:
                specs.append(info.spec)
            else:
                specs.append(info.spec)
        return specs

    def get_gpu_availability(self) -> dict[str, str]:
        """Return {gpu_type: "Normal"|"SoldOut"} — always fresh from API."""
        return self._fetch_availability()

    # ── Images ──

    def list_images(self, public_only: bool = True) -> list[PlatformImage]:
        now = time.monotonic()
        if self._images_cache is not None and (now - self._images_ts) < _CACHE_TTL_S:
            return self._images_cache

        images: list[PlatformImage] = []
        for img_type in ("App", "System"):
            try:
                resp = self._request({
                    "Action": "DescribeCompShareImages",
                    "Region": self._region,
                    "Zone": self._zone,
                    "ImageType": img_type,
                })
                for img in resp.get("ImageSet", []):
                    tags = img.get("Tags") or []
                    framework = ""
                    cuda_ver = ""
                    name: str = img.get("Name", "")
                    lower = name.lower()
                    for tag in tags:
                        tl = tag.lower()
                        if "pytorch" in tl or "torch" in tl:
                            framework = framework or "PyTorch"
                        elif "tensorflow" in tl:
                            framework = framework or "TensorFlow"
                    if not framework:
                        framework, cuda_ver = self._parse_image_meta(name)
                    images.append(PlatformImage(
                        image_id=img.get("CompShareImageId", ""),
                        name=name,
                        provider="compshare",
                        description=f"[{img_type}] {img.get('Author', '')}",
                        framework=framework,
                        cuda_version=cuda_ver,
                        is_public=True,
                    ))
            except Exception:
                log.warning(f"Compshare: DescribeCompShareImages({img_type}) failed", exc_info=True)

        if images:
            self._images_cache = images
            self._images_ts = now
        elif self._images_cache is not None:
            return self._images_cache
        return images

    # ── Instance CRUD ──

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle:
        import base64
        import secrets
        import string

        gpu_type = spec.gpu_spec.spec_id
        cpu, mem_gb = self._get_machine_size(gpu_type, spec.gpu_count)

        image_id = spec.platform_image_id or ""
        is_app_image = image_id.startswith("compshareImage")
        ssh_port = 23
        ssh_user = "root"

        alphabet = string.ascii_letters + string.digits + "!@#$%"
        password = "".join(secrets.choice(alphabet) for _ in range(16))
        password_b64 = base64.b64encode(password.encode()).decode()

        params: dict[str, Any] = {
            "Action": "CreateCompShareInstance",
            "Region": self._region,
            "Zone": self._zone,
            "MachineType": "G",
            "GpuType": gpu_type,
            "GPU": spec.gpu_count,
            "CPU": cpu,
            "Memory": mem_gb * 1024,
            "ChargeType": "Dynamic",
            "Name": f"anyray-{gpu_type}-x{spec.gpu_count}",
            "LoginMode": "Password",
            "Password": password_b64,
            "Disks.0.IsBoot": "true",
            "Disks.0.Size": 200,
            "Disks.0.Type": "CLOUD_SSD",
        }
        if is_app_image:
            params["CompShareImageId"] = image_id
        elif image_id:
            params["ImageId"] = image_id

        resp = self._request(params)
        uhost_ids = resp.get("UHostIds", [])
        uhost_id = uhost_ids[0] if uhost_ids else ""

        handle = InstanceHandle(
            instance_id=f"compshare:{uhost_id}",
            provider_name="compshare",
            platform_id=uhost_id,
            spec=spec,
            status=InstanceStatus.CREATING,
            ssh_port=ssh_port,
            tags={
                "ssh_password": password,
                "ssh_user": ssh_user,
                "origin": "rented",
            },
        )
        log.info(f"Compshare instance created: {uhost_id} (gpu={gpu_type}x{spec.gpu_count}, ssh_port={ssh_port})")
        return handle

    def terminate_instance(self, handle: InstanceHandle) -> None:
        self._request({
            "Action": "StopCompShareInstance",
            "Region": self._region,
            "Zone": self._zone,
            "UHostId": handle.platform_id,
        })
        self._request({
            "Action": "TerminateCompShareInstance",
            "Region": self._region,
            "Zone": self._zone,
            "UHostId": handle.platform_id,
            "Destroy": 1,
        })
        log.info(f"Compshare instance terminated: {handle.platform_id}")

    def list_instances(self) -> list[InstanceHandle]:
        import base64 as b64mod

        resp = self._request({
            "Action": "DescribeCompShareInstance",
            "Region": self._region,
            "Zone": self._zone,
            "Limit": 100,
        })
        result: list[InstanceHandle] = []
        for inst in resp.get("UHostSet", []):
            gpu_count = inst.get("GPU", 0)
            if gpu_count == 0:
                continue

            gpu_type_id = inst.get("GpuType", "unknown")
            vram = 0
            gm = inst.get("GraphicsMemory")
            if isinstance(gm, dict):
                vram = gm.get("Value", 0)
            gpu_spec = GPUSpec(
                name=gpu_type_id, vram_gb=int(vram),
                provider="compshare", spec_id=gpu_type_id,
            )

            ip_set = inst.get("IPSet", [])
            external_ip = ""
            internal_ip = ""
            for ip_info in ip_set:
                if ip_info.get("Type") == "Private":
                    internal_ip = ip_info.get("IP", "")
                else:
                    external_ip = ip_info.get("IP", "")

            password = ""
            raw_pwd = inst.get("Password", "")
            if raw_pwd:
                try:
                    password = b64mod.b64decode(raw_pwd).decode()
                except Exception:
                    password = raw_pwd

            ssh_port = 23
            ssh_user = "root"

            handle = InstanceHandle(
                instance_id=f"compshare:{inst['UHostId']}",
                provider_name="compshare",
                platform_id=inst["UHostId"],
                spec=InstanceSpec(gpu_spec=gpu_spec, gpu_count=gpu_count),
                status=self._map_status(inst.get("State", "")),
                internal_ip=internal_ip,
                external_ip=external_ip,
                ssh_port=ssh_port,
                tags={
                    "ssh_password": password,
                    "ssh_user": ssh_user,
                    "origin": "rented",
                },
            )
            result.append(handle)
        return result

    def get_status(self, handle: InstanceHandle) -> InstanceStatus:
        resp = self._request({
            "Action": "DescribeCompShareInstance",
            "Region": self._region,
            "Zone": self._zone,
            "UHostIds.0": handle.platform_id,
        })
        hosts = resp.get("UHostSet", [])
        if not hosts:
            return InstanceStatus.TERMINATED
        return self._map_status(hosts[0].get("State", ""))

    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo:
        resp = self._request({
            "Action": "DescribeCompShareInstance",
            "Region": self._region,
            "Zone": self._zone,
            "UHostIds.0": handle.platform_id,
        })
        hosts = resp.get("UHostSet", [])
        if not hosts:
            raise RuntimeError(f"Compshare instance not found: {handle.platform_id}")

        ip_set = hosts[0].get("IPSet", [])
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

        return ConnectionInfo(host=host_ip, port=22, username="root")

    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float:
        return spec.gpu_spec.hourly_cost * spec.gpu_count * hours

    def get_balance(self) -> float:
        resp = self._request({"Action": "GetBalance"})
        info = resp.get("AccountInfo", {})
        if isinstance(info, dict):
            return float(info.get("Amount", 0)) / 100.0
        return 0.0

    # ── Internal: caching & queries ──

    def _refresh_gpu_info_if_stale(self) -> None:
        """Refresh GPU spec/price/machine-size cache if older than TTL."""
        now = time.monotonic()
        if self._gpu_info_cache and (now - self._gpu_info_ts) < _CACHE_TTL_S:
            return

        try:
            resp = self._request({
                "Action": "DescribeAvailableCompShareInstanceTypes",
                "Region": self._region,
                "Zone": self._zone,
            })
        except Exception:
            log.warning("Compshare: DescribeAvailableCompShareInstanceTypes failed")
            return

        types = resp.get("AvailableInstanceTypes", [])
        if not types:
            return

        new_cache: dict[str, _CachedGpuInfo] = {}
        for t in types:
            gpu_name = t.get("Name", "unknown")
            vram = t.get("GraphicsMemory", {}).get("Value", 0)
            machine_sizes = t.get("MachineSizes", [])

            hourly_cost = self._query_hourly_price(gpu_name)
            spec = GPUSpec(
                name=f"{gpu_name} ({vram}GB)" if vram else gpu_name,
                vram_gb=int(vram),
                provider="compshare",
                spec_id=gpu_name,
                hourly_cost=hourly_cost,
            )
            new_cache[gpu_name] = _CachedGpuInfo(spec=spec, machine_sizes=machine_sizes)

        self._gpu_info_cache = new_cache
        self._gpu_info_ts = now
        log.info(f"Compshare: refreshed {len(new_cache)} GPU specs")

    def _fetch_availability(self) -> dict[str, str]:
        """Always fresh — returns {gpu_type: "Normal"|"SoldOut"}."""
        try:
            resp = self._request({
                "Action": "DescribeAvailableCompShareInstanceTypes",
                "Region": self._region,
                "Zone": self._zone,
            })
            return {
                t.get("Name", ""): t.get("Status", "SoldOut")
                for t in resp.get("AvailableInstanceTypes", [])
            }
        except Exception:
            log.warning("Compshare: availability query failed")
            return {}

    def _query_hourly_price(self, gpu_type: str) -> float:
        cpu, mem_gb = self._default_cpu_mem(gpu_type)
        try:
            resp = self._request({
                "Action": "GetCompShareInstancePrice",
                "Region": self._region,
                "Zone": self._zone,
                "GpuType": gpu_type,
                "GPU": 1,
                "CPU": cpu,
                "Memory": mem_gb * 1024,
                "ChargeType": "Dynamic",
                "Disks.0.IsBoot": "true",
                "Disks.0.Size": 60,
                "Disks.0.Type": "CLOUD_SSD",
                "Count": 1,
            })
            details = resp.get("PriceDetails", [])
            for d in details:
                if d.get("ChargeType") == "Dynamic":
                    return float(d.get("Instance", 0))
            if details:
                return float(details[0].get("Instance", 0))
        except Exception:
            log.debug(f"Compshare: price query failed for {gpu_type}")
        return 0.0

    def _get_machine_size(self, gpu_type: str, gpu_count: int) -> tuple[int, int]:
        """Get (CPU, Memory_GB) from cached machine sizes."""
        info = self._gpu_info_cache.get(gpu_type)
        if info:
            for ms in info.machine_sizes:
                if ms.get("Gpu") == gpu_count:
                    coll = ms.get("Collection", [])
                    if coll:
                        cpu = coll[0].get("Cpu", 16)
                        memories = coll[0].get("Memory", [64])
                        mem = memories[0] if memories else 64
                        return (cpu, mem)
        cpu, mem = self._default_cpu_mem(gpu_type)
        return (cpu * gpu_count, mem * gpu_count)

    # ── Signature & request ──

    def _sign(self, params: dict[str, Any]) -> str:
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
            raise RuntimeError(f"Compshare API error (RetCode={ret_code}): {msg}")
        return data

    # ── Defaults ──

    @staticmethod
    def _default_cpu_mem(gpu_type: str) -> tuple[int, int]:
        defaults: dict[str, tuple[int, int]] = {
            "4090":     (16, 64),
            "4090_48G": (16, 64),
            "5090":     (16, 64),
            "A100":     (16, 128),
            "A800":     (16, 128),
            "H20":      (16, 128),
            "3090":     (12, 48),
            "3080Ti":   (12, 48),
            "2080Ti":   (8, 32),
            "2080":     (8, 32),
            "P40":      (8, 32),
            "V100S":    (8, 64),
        }
        return defaults.get(gpu_type, (16, 64))
    @staticmethod
    def _parse_image_meta(name: str) -> tuple[str, str]:
        """Extract (framework, cuda_version) from image OsName/ImageName."""
        import re
        framework = ""
        cuda_ver = ""

        lower = name.lower()
        if "pytorch" in lower or "torch" in lower:
            m = re.search(r"pytorch?\s*([\d.]+)", lower)
            framework = f"PyTorch {m.group(1)}" if m else "PyTorch"
        elif "tensorflow" in lower:
            m = re.search(r"tensorflow\s*([\d.]+)", lower)
            framework = f"TensorFlow {m.group(1)}" if m else "TensorFlow"
        elif "miniconda" in lower or "conda" in lower:
            framework = "Miniconda"
        elif "paddlepaddle" in lower or "paddle" in lower:
            framework = "PaddlePaddle"
        elif "nemoclaw" in lower:
            framework = "NemoClaw"
        elif "openclaw" in lower:
            framework = "OpenClaw"

        cuda_m = re.search(r"cuda\s*([\d.]+)", lower)
        if cuda_m:
            cuda_ver = cuda_m.group(1)

        return (framework, cuda_ver)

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
