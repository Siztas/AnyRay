"""Tests for static node provider."""

from __future__ import annotations

from anyray.models import InstanceStatus
from anyray.providers.protocol import CloudProvider
from anyray.providers.static import StaticNodeConfig, StaticProvider


class TestStaticProvider:
    def test_satisfies_protocol(self) -> None:
        sp = StaticProvider()
        assert isinstance(sp, CloudProvider)

    def test_add_and_list(self) -> None:
        sp = StaticProvider()
        sp.add_node(StaticNodeConfig(host="192.168.1.10", gpu_name="RTX 3090"))
        sp.add_node(StaticNodeConfig(host="192.168.1.11", gpu_name="A100"))

        instances = sp.list_instances()
        assert len(instances) == 2
        assert all(i.status == InstanceStatus.RUNNING for i in instances)

    def test_keepalive_filter(self) -> None:
        sp = StaticProvider()
        sp.add_node(StaticNodeConfig(host="10.0.0.1", keepalive=True))
        sp.add_node(StaticNodeConfig(host="10.0.0.2", keepalive=False))
        sp.add_node(StaticNodeConfig(host="10.0.0.3", keepalive=True))

        keepalive = sp.get_keepalive_nodes()
        assert len(keepalive) == 2
        assert all(h.tags.get("keepalive") == "true" for h in keepalive)

    def test_connection_info(self) -> None:
        sp = StaticProvider()
        sp.add_node(StaticNodeConfig(
            host="10.0.0.5",
            ssh_port=2222,
            username="user",
            ssh_key_path="/path/to/key",
        ))
        instances = sp.list_instances()
        conn = sp.get_connection_info(instances[0])
        assert conn.host == "10.0.0.5"
        assert conn.port == 2222
        assert conn.username == "user"

    def test_balance_infinite(self) -> None:
        sp = StaticProvider()
        assert sp.get_balance() == float("inf")

    def test_cost_zero(self) -> None:
        sp = StaticProvider()
        from anyray.models import GPUSpec, InstanceSpec
        spec = InstanceSpec(gpu_spec=GPUSpec(
            name="test", vram_gb=0, provider="static", spec_id="x"))
        assert sp.estimate_cost(spec, 100) == 0.0
