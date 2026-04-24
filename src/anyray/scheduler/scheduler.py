"""Scheduler — multi-strategy provider selection and resource scheduling."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from anyray.models import GPUSpec, InstanceSpec
from anyray.providers.registry import ProviderRegistry

log = logging.getLogger(__name__)


class SelectionStrategy(str, Enum):
    COST = "cost"
    PRIORITY = "priority"
    BALANCED = "balanced"
    ROUND_ROBIN = "round_robin"


@dataclass
class ProviderScore:
    """Evaluation result for a single provider."""

    provider_name: str
    available: bool
    balance: float = 0.0
    cost_per_hour: float = 0.0
    has_target_gpu: bool = False
    priority_rank: int = 999
    score: float = 0.0


class Scheduler:
    """
    Selects the optimal provider for a given resource request based on
    configurable strategies: cost-based, priority-based, balanced, or round-robin.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        strategy: SelectionStrategy = SelectionStrategy.BALANCED,
        priority_order: list[str] | None = None,
        min_balance_threshold: float = 5.0,
    ) -> None:
        self._registry = registry
        self._strategy = strategy
        self._priority = priority_order or []
        self._min_balance = min_balance_threshold
        self._rr_index = 0

    @property
    def strategy(self) -> SelectionStrategy:
        return self._strategy

    @strategy.setter
    def strategy(self, value: SelectionStrategy) -> None:
        self._strategy = value

    def select_provider(
        self,
        gpu_type: str = "",
        gpu_count: int = 1,
        estimated_hours: float = 1.0,
    ) -> str:
        """Select the best provider name for the request."""
        scores = self._evaluate_all(gpu_type, gpu_count, estimated_hours)
        eligible = [s for s in scores if s.available]

        if not eligible:
            raise RuntimeError(
                f"No provider available (gpu={gpu_type or 'any'}, "
                f"count={gpu_count}, min_balance={self._min_balance})"
            )

        if self._strategy == SelectionStrategy.COST:
            eligible.sort(key=lambda s: s.cost_per_hour)
        elif self._strategy == SelectionStrategy.PRIORITY:
            eligible.sort(key=lambda s: s.priority_rank)
        elif self._strategy == SelectionStrategy.BALANCED:
            for s in eligible:
                cost_score = 1.0 / max(s.cost_per_hour, 0.01)
                priority_score = 1.0 / max(s.priority_rank, 1)
                balance_score = min(s.balance / 100.0, 1.0)
                gpu_bonus = 2.0 if s.has_target_gpu else 0.0
                s.score = cost_score * 0.3 + priority_score * 0.3 + balance_score * 0.2 + gpu_bonus * 0.2
            eligible.sort(key=lambda s: s.score, reverse=True)
        elif self._strategy == SelectionStrategy.ROUND_ROBIN:
            self._rr_index = self._rr_index % len(eligible)
            selected = eligible[self._rr_index]
            self._rr_index += 1
            return selected.provider_name

        best = eligible[0]
        log.info(
            f"Scheduler selected '{best.provider_name}' "
            f"(strategy={self._strategy.value}, score={best.score:.2f}, "
            f"cost={best.cost_per_hour:.2f}/h)"
        )
        return best.provider_name

    def evaluate(
        self,
        gpu_type: str = "",
        gpu_count: int = 1,
        estimated_hours: float = 1.0,
    ) -> list[ProviderScore]:
        """Evaluate all providers and return scored rankings."""
        scores = self._evaluate_all(gpu_type, gpu_count, estimated_hours)
        scores.sort(key=lambda s: (not s.available, -s.score))
        return scores

    def _evaluate_all(
        self,
        gpu_type: str,
        gpu_count: int,
        estimated_hours: float,
    ) -> list[ProviderScore]:
        scores: list[ProviderScore] = []

        for provider in self._registry.list_all():
            if provider.name == "static":
                continue

            try:
                balance = provider.get_balance()
            except Exception:
                balance = 0.0

            gpu_specs = provider.available_gpu_specs()
            matched_spec = self._find_gpu(gpu_specs, gpu_type)
            has_gpu = matched_spec is not None
            cost = 0.0
            if matched_spec:
                spec = InstanceSpec(gpu_spec=matched_spec, gpu_count=gpu_count)
                cost = provider.estimate_cost(spec, estimated_hours)

            priority_rank = 999
            if provider.name in self._priority:
                priority_rank = self._priority.index(provider.name)

            available = balance >= self._min_balance and has_gpu

            ps = ProviderScore(
                provider_name=provider.name,
                available=available,
                balance=balance,
                cost_per_hour=matched_spec.hourly_cost * gpu_count if matched_spec else 0.0,
                has_target_gpu=has_gpu,
                priority_rank=priority_rank,
                score=0.0,
            )
            scores.append(ps)

        return scores

    @staticmethod
    def _find_gpu(specs: list[GPUSpec], requested: str) -> GPUSpec | None:
        if not specs:
            return None
        if not requested:
            return specs[0]
        for s in specs:
            if requested.lower() in s.name.lower():
                return s
        return None
