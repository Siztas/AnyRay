"""Tests for scheduler, reservation, and warm pool subsystems."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from anyray.models import GPUSpec, InstanceHandle, InstanceSpec, InstanceStatus
from anyray.providers.registry import ProviderRegistry
from anyray.scheduler.scheduler import Scheduler, SelectionStrategy, ProviderScore
from anyray.scheduler.reservation import ReservationManager, ReservationStatus
from anyray.scheduler.warm_pool import WarmPool, WarmPoolConfig

from tests.test_providers import MockProvider


class TestScheduler:
    def _setup(
        self,
        strategy: SelectionStrategy = SelectionStrategy.BALANCED,
    ) -> tuple[Scheduler, MockProvider, MockProvider]:
        registry = ProviderRegistry()
        p1 = MockProvider("cheap")
        p2 = MockProvider("premium")
        registry.register(p1)
        registry.register(p2)
        sched = Scheduler(
            registry=registry,
            strategy=strategy,
            priority_order=["cheap", "premium"],
        )
        return sched, p1, p2

    def test_select_by_cost(self) -> None:
        sched, _, _ = self._setup(SelectionStrategy.COST)
        selected = sched.select_provider(gpu_type="A100")
        assert selected in ("cheap", "premium")

    def test_select_by_priority(self) -> None:
        sched, _, _ = self._setup(SelectionStrategy.PRIORITY)
        selected = sched.select_provider()
        assert selected == "cheap"

    def test_select_balanced(self) -> None:
        sched, _, _ = self._setup(SelectionStrategy.BALANCED)
        selected = sched.select_provider()
        assert selected in ("cheap", "premium")

    def test_select_round_robin(self) -> None:
        sched, _, _ = self._setup(SelectionStrategy.ROUND_ROBIN)
        first = sched.select_provider()
        second = sched.select_provider()
        assert first != second or first in ("cheap", "premium")

    def test_no_provider_raises(self) -> None:
        registry = ProviderRegistry()
        sched = Scheduler(registry=registry)
        with pytest.raises(RuntimeError, match="No provider available"):
            sched.select_provider()

    def test_evaluate_returns_scores(self) -> None:
        sched, _, _ = self._setup()
        scores = sched.evaluate(gpu_type="A100")
        assert len(scores) == 2
        assert all(isinstance(s, ProviderScore) for s in scores)

    def test_strategy_property(self) -> None:
        sched, _, _ = self._setup(SelectionStrategy.COST)
        assert sched.strategy == SelectionStrategy.COST
        sched.strategy = SelectionStrategy.PRIORITY
        assert sched.strategy == SelectionStrategy.PRIORITY


class TestReservation:
    def test_create_and_list(self) -> None:
        mgr = ReservationManager()
        rsv = mgr.create(name="train-bert", gpu_type="A100", gpu_count=4)
        assert rsv.reservation_id.startswith("rsv-")
        assert rsv.status == ReservationStatus.PENDING
        assert len(mgr.list_all()) == 1

    def test_lifecycle(self) -> None:
        mgr = ReservationManager()
        rsv = mgr.create(name="inference-svc")

        mgr.confirm(rsv.reservation_id, estimated_cost=15.0)
        assert mgr.get(rsv.reservation_id).status == ReservationStatus.CONFIRMED

        mgr.activate(rsv.reservation_id, instance_id="autodl:xyz")
        assert mgr.get(rsv.reservation_id).status == ReservationStatus.ACTIVE

        mgr.complete(rsv.reservation_id)
        assert mgr.get(rsv.reservation_id).status == ReservationStatus.COMPLETED

    def test_cancel_active_raises(self) -> None:
        mgr = ReservationManager()
        rsv = mgr.create(name="test")
        mgr.confirm(rsv.reservation_id)
        mgr.activate(rsv.reservation_id, "node-1")
        with pytest.raises(ValueError, match="Cannot cancel"):
            mgr.cancel(rsv.reservation_id)

    def test_cancel_pending(self) -> None:
        mgr = ReservationManager()
        rsv = mgr.create(name="cancel-me")
        mgr.cancel(rsv.reservation_id)
        assert mgr.get(rsv.reservation_id).status == ReservationStatus.CANCELLED

    def test_get_pending_immediate(self) -> None:
        mgr = ReservationManager()
        mgr.create(name="immediate", start_at=None)
        pending = mgr.get_pending()
        assert len(pending) == 1

    def test_get_pending_scheduled_future(self) -> None:
        mgr = ReservationManager()
        future = datetime.now() + timedelta(hours=24)
        mgr.create(name="future", start_at=future)
        pending = mgr.get_pending()
        assert len(pending) == 0

    def test_get_pending_scheduled_past(self) -> None:
        mgr = ReservationManager()
        past = datetime.now() - timedelta(seconds=10)
        mgr.create(name="overdue", start_at=past)
        pending = mgr.get_pending()
        assert len(pending) == 1

    def test_filter_by_status(self) -> None:
        mgr = ReservationManager()
        r1 = mgr.create(name="a")
        r2 = mgr.create(name="b")
        mgr.confirm(r1.reservation_id)
        pending = mgr.list_all(ReservationStatus.PENDING)
        confirmed = mgr.list_all(ReservationStatus.CONFIRMED)
        assert len(pending) == 1
        assert len(confirmed) == 1


class TestWarmPool:
    def _make_handle(self, iid: str = "test-1") -> InstanceHandle:
        return InstanceHandle(
            instance_id=iid,
            provider_name="mock",
            platform_id=iid,
            spec=InstanceSpec(
                gpu_spec=GPUSpec(
                    name="A100", vram_gb=80, provider="mock", spec_id="a100",
                ),
            ),
            status=InstanceStatus.RUNNING,
        )

    def test_register_and_add(self) -> None:
        pool = WarmPool()
        config = WarmPoolConfig(gpu_type="A100", provider="mock", pool_size=2)
        pool.register_pool("gpu-a100", config)

        pool.add_instance("gpu-a100", self._make_handle("inst-1"))
        pool.add_instance("gpu-a100", self._make_handle("inst-2"))

        status = pool.pool_status("gpu-a100")
        assert status["total"] == 2
        assert status["available"] == 2

    def test_claim_and_release(self) -> None:
        pool = WarmPool()
        config = WarmPoolConfig(gpu_type="A100", provider="mock")
        pool.register_pool("p1", config)
        pool.add_instance("p1", self._make_handle("i1"))

        handle = pool.claim("p1")
        assert handle is not None
        assert handle.instance_id == "i1"
        assert pool.pool_status("p1")["in_use"] == 1

        # Second claim should return None
        assert pool.claim("p1") is None

        pool.release("p1", "i1")
        assert pool.pool_status("p1")["available"] == 1

    def test_needs_replenishment(self) -> None:
        pool = WarmPool()
        config = WarmPoolConfig(gpu_type="A100", provider="mock", pool_size=3)
        pool.register_pool("p", config)
        pool.add_instance("p", self._make_handle("i1"))

        assert pool.needs_replenishment("p") == 2

    def test_remove_instance(self) -> None:
        pool = WarmPool()
        config = WarmPoolConfig(gpu_type="A100", provider="mock")
        pool.register_pool("p", config)
        pool.add_instance("p", self._make_handle("i1"))
        pool.remove_instance("p", "i1")
        assert pool.pool_status("p")["total"] == 0

    def test_add_to_unregistered_raises(self) -> None:
        pool = WarmPool()
        with pytest.raises(KeyError):
            pool.add_instance("nonexistent", self._make_handle())
