"""Tests for UCloud provider backend."""

from __future__ import annotations

import hashlib

from anyray.providers.backends.ucloud import UCloudProvider, _GPU_SPECS, _PUBLIC_IMAGES
from anyray.providers.protocol import CloudProvider


class TestUCloudProvider:
    def test_satisfies_protocol(self) -> None:
        provider = UCloudProvider()
        assert isinstance(provider, CloudProvider)

    def test_name(self) -> None:
        provider = UCloudProvider()
        assert provider.name == "ucloud"

    def test_available_gpu_specs(self) -> None:
        provider = UCloudProvider()
        specs = provider.available_gpu_specs()
        assert len(specs) == len(_GPU_SPECS)
        names = {s.name for s in specs}
        assert "A100-80G" in names
        assert "T4-16G" in names
        assert all(s.provider == "ucloud" for s in specs)

    def test_list_images_public(self) -> None:
        provider = UCloudProvider()
        images = provider.list_images(public_only=True)
        assert len(images) == len(_PUBLIC_IMAGES)
        assert all(i.provider == "ucloud" for i in images)
        assert any("PyTorch" in i.name for i in images)

    def test_estimate_cost(self) -> None:
        provider = UCloudProvider()
        specs = provider.available_gpu_specs()
        a100 = next(s for s in specs if "A100-80G" in s.name)
        from anyray.models import InstanceSpec
        spec = InstanceSpec(gpu_spec=a100, gpu_count=2)
        cost = provider.estimate_cost(spec, hours=3.0)
        assert cost == a100.hourly_cost * 2 * 3.0

    def test_signature(self) -> None:
        provider = UCloudProvider(
            public_key="test_pub_key",
            private_key="test_priv_key",
        )
        params = {"Action": "DescribeUHostInstance", "Region": "cn-bj2"}
        sig = provider._sign(params)
        # verify manually
        expected_str = "ActionDescribeUHostInstanceRegioncn-bj2test_priv_key"
        expected_sig = hashlib.sha1(expected_str.encode()).hexdigest()
        assert sig == expected_sig

    def test_map_status(self) -> None:
        assert UCloudProvider._map_status("Running") == "running"
        assert UCloudProvider._map_status("Stopped") == "stopped"
        assert UCloudProvider._map_status("Initializing") == "creating"
        assert UCloudProvider._map_status("UnknownState") == "error"
