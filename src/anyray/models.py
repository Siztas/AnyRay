"""Core data models for AnyRay."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class InstanceStatus(str, Enum):
    CREATING = "creating"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    TERMINATED = "terminated"
    ERROR = "error"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class GPUSpec(BaseModel, frozen=True):
    """GPU hardware specification from a provider."""

    name: str
    vram_gb: int
    provider: str
    spec_id: str
    hourly_cost: float = 0.0


class PlatformImage(BaseModel, frozen=True):
    """A platform-native image (not a Docker Hub image)."""

    image_id: str
    name: str
    provider: str
    framework: str = ""       # e.g. "PyTorch 2.1", "TensorFlow 2.15"
    cuda_version: str = ""    # e.g. "12.2"
    python_version: str = ""  # e.g. "3.10"
    description: str = ""
    is_public: bool = True


class InstanceSpec(BaseModel, frozen=True):
    """Specification for creating a GPU instance."""

    gpu_spec: GPUSpec
    gpu_count: int = 1
    platform_image_id: str = ""   # platform-native image UUID
    region: str = ""
    startup_command: str = ""


class ConnectionInfo(BaseModel, frozen=True):
    """SSH/connection details for an instance."""

    host: str
    port: int = 22
    username: str = "root"
    ssh_key_path: str = ""
    password: str = ""


class InstanceHandle(BaseModel):
    """Tracks a provisioned GPU instance across its lifecycle."""

    instance_id: str
    provider_name: str
    platform_id: str
    spec: InstanceSpec
    status: InstanceStatus = InstanceStatus.CREATING
    internal_ip: str = ""
    external_ip: str = ""
    ssh_port: int = 22
    created_at: datetime = Field(default_factory=datetime.now)
    tags: dict[str, str] = Field(default_factory=dict)


class DeploymentSpec(BaseModel):
    """Specification for a Ray Serve deployment."""

    name: str
    import_path: str
    platform_image_id: str = ""   # platform base image for the instance
    docker_image: str = ""        # user Docker image to pull inside the instance
    gpu_per_replica: int = 1
    gpu_type: str = ""
    min_replicas: int = 0
    max_replicas: int = 8
    idle_timeout_s: int = 600
    target_ongoing_requests: int = 1
    keepalive: bool = False


class JobSpec(BaseModel):
    """Specification for a training/batch job."""

    name: str
    entrypoint: str
    platform_image_id: str = ""   # platform base image for the instance
    docker_image: str = ""        # user Docker image to pull inside the instance
    num_gpus: int = 1
    gpu_type: str = ""
    runtime_env: dict | None = None
    interactive: bool = False


class JobHandle(BaseModel):
    """Tracks a submitted job."""

    job_id: str
    spec: JobSpec
    status: JobStatus = JobStatus.PENDING
    node_id: str = ""
    container_id: str = ""
    submitted_at: datetime = Field(default_factory=datetime.now)
    completed_at: datetime | None = None
