"""Tests for Compshare provider backend."""

from __future__ import annotations

import hashlib

from anyray.providers.backends.compshare import CompshareProvider
from anyray.providers.protocol import CloudProvider


class TestCompshareProvider:
    def test_satisfies_protocol(self) -> None:
        provider = CompshareProvider()
        assert isinstance(provider, CloudProvider)

    def test_name(self) -> None:
        provider = CompshareProvider()
        assert provider.name == "compshare"

    def test_available_gpu_specs_empty_without_api(self) -> None:
        """Without API keys, should return empty list (no fallback)."""
        provider = CompshareProvider()
        specs = provider.available_gpu_specs()
        assert isinstance(specs, list)
        assert len(specs) == 0

    def test_list_images_returns_list(self) -> None:
        provider = CompshareProvider()
        images = provider.list_images(public_only=True)
        assert isinstance(images, list)
        for img in images:
            assert img.provider == "compshare"

    def test_estimate_cost(self) -> None:
        from anyray.models import GPUSpec, InstanceSpec
        gpu = GPUSpec(name="4090", vram_gb=24, provider="compshare", spec_id="4090", hourly_cost=2.60)
        provider = CompshareProvider()
        ispec = InstanceSpec(gpu_spec=gpu, gpu_count=2)
        cost = provider.estimate_cost(ispec, hours=3.0)
        assert cost == 2.60 * 2 * 3.0

    def test_signature(self) -> None:
        provider = CompshareProvider(
            public_key="test_pub_key",
            private_key="test_priv_key",
        )
        params = {"Action": "DescribeCompShareInstance", "Region": "cn-wlcb"}
        sig = provider._sign(params)
        expected_str = "ActionDescribeCompShareInstanceRegioncn-wlcbtest_priv_key"
        expected_sig = hashlib.sha1(expected_str.encode()).hexdigest()
        assert sig == expected_sig

    def test_map_status(self) -> None:
        assert CompshareProvider._map_status("Running") == "running"
        assert CompshareProvider._map_status("Stopped") == "stopped"
        assert CompshareProvider._map_status("Initializing") == "creating"
        assert CompshareProvider._map_status("UnknownState") == "error"

    def test_api_base(self) -> None:
        provider = CompshareProvider()
        assert provider._api_base == "https://api.compshare.cn"

    def test_default_region(self) -> None:
        provider = CompshareProvider()
        assert provider._region == "cn-wlcb"
        assert provider._zone == "cn-wlcb-01"

    def test_custom_region(self) -> None:
        provider = CompshareProvider(region="cn-zj", zone="cn-zj-02")
        assert provider._region == "cn-zj"
        assert provider._zone == "cn-zj-02"

    def test_default_cpu_mem(self) -> None:
        cpu, mem = CompshareProvider._default_cpu_mem("4090")
        assert cpu == 16
        assert mem == 64

    def test_default_cpu_mem_a100(self) -> None:
        cpu, mem = CompshareProvider._default_cpu_mem("A100")
        assert cpu == 16
        assert mem == 128

    def test_default_cpu_mem_unknown(self) -> None:
        cpu, mem = CompshareProvider._default_cpu_mem("unknown_gpu")
        assert cpu == 16
        assert mem == 64

    def test_get_machine_size_no_cache(self) -> None:
        provider = CompshareProvider()
        cpu, mem = provider._get_machine_size("4090", 1)
        assert cpu == 16
        assert mem == 64

    def test_get_machine_size_multi_gpu_no_cache(self) -> None:
        provider = CompshareProvider()
        cpu, mem = provider._get_machine_size("A100", 4)
        assert cpu == 16 * 4
        assert mem == 128 * 4

    def test_availability_empty_without_api(self) -> None:
        provider = CompshareProvider()
        avail = provider.get_gpu_availability()
        assert isinstance(avail, dict)
        assert len(avail) == 0

    def test_no_fallback_attributes(self) -> None:
        """Ensure fallback methods do not exist."""
        assert not hasattr(CompshareProvider, "_fallback_specs")
        assert not hasattr(CompshareProvider, "_fallback_images")
        assert not hasattr(CompshareProvider, "_estimated_price")
