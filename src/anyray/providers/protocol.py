"""CloudProvider Protocol — the contract any GPU platform must satisfy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from anyray.models import (
    ConnectionInfo,
    GPUSpec,
    InstanceHandle,
    InstanceSpec,
    InstanceStatus,
    PlatformImage,
)


@runtime_checkable
class CloudProvider(Protocol):
    """
    Any GPU cloud platform can be plugged into AnyRay by implementing this Protocol.
    All methods are synchronous; implementations may use internal async machinery.
    """

    @property
    def name(self) -> str:
        """Unique provider identifier, e.g. 'autodl', 'ucloud'."""
        ...

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle:
        """Provision a new GPU instance. Blocks until the instance is booting."""
        ...

    def terminate_instance(self, handle: InstanceHandle) -> None:
        """Destroy an instance and release all resources."""
        ...

    def list_instances(self) -> list[InstanceHandle]:
        """Return all managed instances for this provider."""
        ...

    def get_status(self, handle: InstanceHandle) -> InstanceStatus:
        """Poll current instance status."""
        ...

    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo:
        """Retrieve SSH/connection details for a running instance."""
        ...

    def available_gpu_specs(self) -> list[GPUSpec]:
        """Query GPU hardware options offered by this provider."""
        ...

    def list_images(self, public_only: bool = True) -> list[PlatformImage]:
        """List available platform-native images (not Docker Hub images)."""
        ...

    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float:
        """Estimate cost in CNY for running `spec` for `hours`."""
        ...

    def get_balance(self) -> float:
        """Query current account balance in CNY."""
        ...
