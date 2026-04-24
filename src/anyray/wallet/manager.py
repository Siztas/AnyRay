"""Wallet Manager — balance monitoring, budget enforcement, cost tracking."""

from __future__ import annotations

import logging
from datetime import date, datetime

from anyray.audit.logger import AuditLogger
from anyray.audit.models import AuditAction
from anyray.providers.registry import ProviderRegistry

log = logging.getLogger(__name__)


class CostRecord:
    """Tracks cost for a single charge event."""

    __slots__ = ("timestamp", "provider", "instance_id", "amount", "description")

    def __init__(
        self,
        provider: str,
        instance_id: str,
        amount: float,
        description: str = "",
    ) -> None:
        self.timestamp = datetime.now()
        self.provider = provider
        self.instance_id = instance_id
        self.amount = amount
        self.description = description


class WalletManager:
    """
    Monitors provider balances, enforces budget limits,
    and tracks per-task costs.
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        audit: AuditLogger,
        max_daily_budget: float = float("inf"),
        low_balance_threshold: float = 10.0,
    ) -> None:
        self._registry = registry
        self._audit = audit
        self._max_daily_budget = max_daily_budget
        self._low_balance_threshold = low_balance_threshold
        self._costs: list[CostRecord] = []

    def check_balance(self, provider_name: str) -> float:
        provider = self._registry.get(provider_name)
        balance = provider.get_balance()

        if balance < self._low_balance_threshold:
            log.warning(
                f"Low balance on {provider_name}: ¥{balance:.2f} "
                f"(threshold: ¥{self._low_balance_threshold:.2f})"
            )
            self._audit.log_wallet_event(
                AuditAction.ALERT,
                details={
                    "provider": provider_name,
                    "balance": balance,
                    "threshold": self._low_balance_threshold,
                },
            )
        return balance

    def check_all_balances(self) -> dict[str, float]:
        balances: dict[str, float] = {}
        for provider in self._registry.list_all():
            if provider.name == "static":
                continue
            balances[provider.name] = self.check_balance(provider.name)
        return balances

    def can_afford(self, provider_name: str, estimated_cost: float) -> bool:
        """Check if budget and balance allow this expenditure."""
        daily_spent = self.daily_spending()
        if daily_spent + estimated_cost > self._max_daily_budget:
            log.warning(
                f"Budget exceeded: daily spent ¥{daily_spent:.2f} + "
                f"estimated ¥{estimated_cost:.2f} > limit ¥{self._max_daily_budget:.2f}"
            )
            return False

        balance = self.check_balance(provider_name)
        return balance >= estimated_cost

    def record_cost(
        self,
        provider: str,
        instance_id: str,
        amount: float,
        description: str = "",
    ) -> None:
        record = CostRecord(provider, instance_id, amount, description)
        self._costs.append(record)
        self._audit.log_wallet_event(
            AuditAction.CHARGE,
            details={
                "provider": provider,
                "instance_id": instance_id,
                "amount": amount,
                "description": description,
            },
        )
        log.info(f"Cost recorded: ¥{amount:.2f} on {provider} ({description})")

    def daily_spending(self, day: date | None = None) -> float:
        target = day or date.today()
        return sum(
            r.amount for r in self._costs if r.timestamp.date() == target
        )

    def total_spending(self) -> float:
        return sum(r.amount for r in self._costs)

    def spending_by_provider(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for r in self._costs:
            result[r.provider] = result.get(r.provider, 0) + r.amount
        return result
