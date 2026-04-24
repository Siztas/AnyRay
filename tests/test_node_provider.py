"""Tests for AnyRayNodeProvider."""

from __future__ import annotations

from anyray.providers.node_provider import AnyRayNodeProvider, ProviderStrategy
from anyray.providers.registry import ProviderRegistry
from tests.test_providers import MockProvider


class TestNodeProvider:
    def _make_provider(self) -> tuple[AnyRayNodeProvider, MockProvider]:
        registry = ProviderRegistry()
        mock = MockProvider("cloud1")
        registry.register(mock)
        strategy = ProviderStrategy(registry, priority=["cloud1"])
        np = AnyRayNodeProvider(registry=registry, strategy=strategy)
        return np, mock

    def test_create_and_list(self) -> None:
        np, _ = self._make_provider()
        result = np.create_node(
            node_config={"gpu_type": "A100"},
            tags={"ray-node-type": "worker"},
            count=2,
        )
        assert result is not None
        assert len(result) == 2
        nodes = np.non_terminated_nodes({})
        assert len(nodes) == 2

    def test_terminate_node(self) -> None:
        np, _ = self._make_provider()
        np.create_node(
            node_config={"gpu_type": "A100"},
            tags={"ray-node-type": "worker"},
            count=1,
        )
        nodes = np.non_terminated_nodes({})
        assert len(nodes) == 1

        np.terminate_node(nodes[0])
        assert np.non_terminated_nodes({}) == []
        assert np.is_terminated(nodes[0])

    def test_tag_filtering(self) -> None:
        np, _ = self._make_provider()
        np.create_node(
            node_config={"gpu_type": "A100"},
            tags={"role": "trainer"},
            count=1,
        )
        np.create_node(
            node_config={"gpu_type": "4090"},
            tags={"role": "inference"},
            count=1,
        )

        trainers = np.non_terminated_nodes({"role": "trainer"})
        assert len(trainers) == 1

        inferencers = np.non_terminated_nodes({"role": "inference"})
        assert len(inferencers) == 1

    def test_ip_access(self) -> None:
        np, _ = self._make_provider()
        np.create_node(
            node_config={"gpu_type": "A100"},
            tags={},
            count=1,
        )
        nodes = np.non_terminated_nodes({})
        ip = np.internal_ip(nodes[0])
        assert ip.startswith("10.0.0.")

    def test_set_node_tags(self) -> None:
        np, _ = self._make_provider()
        np.create_node(node_config={}, tags={"a": "1"}, count=1)
        nodes = np.non_terminated_nodes({})
        np.set_node_tags(nodes[0], {"b": "2"})
        tags = np.node_tags(nodes[0])
        assert tags == {"a": "1", "b": "2"}


class TestProviderStrategy:
    def test_selects_by_priority(self) -> None:
        registry = ProviderRegistry()
        p1 = MockProvider("expensive")
        p2 = MockProvider("cheap")
        registry.register(p1)
        registry.register(p2)

        strategy = ProviderStrategy(registry, priority=["cheap", "expensive"])
        selected = strategy.select({})
        assert selected == "cheap"

    def test_selects_explicit_provider(self) -> None:
        registry = ProviderRegistry()
        p1 = MockProvider("alpha")
        registry.register(p1)

        strategy = ProviderStrategy(registry, priority=[])
        selected = strategy.select({"provider": "alpha"})
        assert selected == "alpha"
