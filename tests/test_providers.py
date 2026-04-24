"""Tests for CloudProvider Protocol and ProviderRegistry."""

from __future__ import annotations

import pytest

from anyray.models import (
    ConnectionInfo,
    GPUSpec,
    InstanceHandle,
    InstanceSpec,
    InstanceStatus,
    PlatformImage,
)
from anyray.providers.protocol import CloudProvider
from anyray.providers.registry import ProviderRegistry


class MockProvider:
    """A minimal mock that satisfies CloudProvider Protocol."""

    def __init__(self, provider_name: str = "mock") -> None:
        self._name = provider_name
        self._instances: dict[str, InstanceHandle] = {}
        self._counter = 0

    @property
    def name(self) -> str:
        return self._name

    def create_instance(self, spec: InstanceSpec) -> InstanceHandle:
        self._counter += 1
        iid = f"{self._name}:inst-{self._counter}"
        handle = InstanceHandle(
            instance_id=iid,
            provider_name=self._name,
            platform_id=f"inst-{self._counter}",
            spec=spec,
            status=InstanceStatus.RUNNING,
            internal_ip=f"10.0.0.{self._counter}",
        )
        self._instances[iid] = handle
        return handle

    def terminate_instance(self, handle: InstanceHandle) -> None:
        self._instances.pop(handle.instance_id, None)

    def list_instances(self) -> list[InstanceHandle]:
        return list(self._instances.values())

    def get_status(self, handle: InstanceHandle) -> InstanceStatus:
        if handle.instance_id in self._instances:
            return InstanceStatus.RUNNING
        return InstanceStatus.TERMINATED

    def get_connection_info(self, handle: InstanceHandle) -> ConnectionInfo:
        return ConnectionInfo(host=handle.internal_ip, port=22)

    def available_gpu_specs(self) -> list[GPUSpec]:
        return [
            GPUSpec(name="A100-80G", vram_gb=80, provider=self._name, spec_id="a100",
                    hourly_cost=8.0),
            GPUSpec(name="RTX 4090", vram_gb=24, provider=self._name, spec_id="4090",
                    hourly_cost=2.0),
        ]

    def estimate_cost(self, spec: InstanceSpec, hours: float) -> float:
        return spec.gpu_spec.hourly_cost * spec.gpu_count * hours

    def list_images(self, public_only: bool = True) -> list[PlatformImage]:
        return [
            PlatformImage(
                image_id="mock-pytorch-2.1",
                name="PyTorch 2.1 / CUDA 12.1",
                provider=self._name,
                framework="PyTorch 2.1",
                cuda_version="12.1",
            ),
        ]

    def get_balance(self) -> float:
        return 100.0


class TestCloudProviderProtocol:
    def test_mock_satisfies_protocol(self) -> None:
        provider = MockProvider()
        assert isinstance(provider, CloudProvider)

    def test_non_conforming_class_fails(self) -> None:
        class BadProvider:
            pass

        assert not isinstance(BadProvider(), CloudProvider)


class TestProviderRegistry:
    def test_register_and_list(self) -> None:
        registry = ProviderRegistry()
        p1 = MockProvider("alpha")
        p2 = MockProvider("beta")

        registry.register(p1)
        registry.register(p2)

        assert registry.count == 2
        assert set(registry.list_names()) == {"alpha", "beta"}

    def test_register_duplicate_raises(self) -> None:
        registry = ProviderRegistry()
        p = MockProvider("dup")
        registry.register(p)
        with pytest.raises(ValueError, match="already registered"):
            registry.register(p)

    def test_unregister(self) -> None:
        registry = ProviderRegistry()
        p = MockProvider("temp")
        registry.register(p)
        registry.unregister("temp")
        assert registry.count == 0

    def test_unregister_missing_raises(self) -> None:
        registry = ProviderRegistry()
        with pytest.raises(KeyError):
            registry.unregister("ghost")

    def test_get(self) -> None:
        registry = ProviderRegistry()
        p = MockProvider("target")
        registry.register(p)
        assert registry.get("target") is p

    def test_get_missing_raises(self) -> None:
        registry = ProviderRegistry()
        with pytest.raises(KeyError):
            registry.get("missing")

    def test_register_non_protocol_raises(self) -> None:
        registry = ProviderRegistry()
        with pytest.raises(TypeError, match="does not satisfy"):
            registry.register("not a provider")  # type: ignore
