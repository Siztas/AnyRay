"""Reservation system — schedule future GPU resource allocations."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)


class ReservationStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class Reservation(BaseModel):
    """A scheduled future resource reservation."""

    reservation_id: str = Field(default_factory=lambda: f"rsv-{uuid.uuid4().hex[:12]}")
    name: str
    gpu_type: str = ""
    gpu_count: int = 1
    provider: str = ""
    platform_image_id: str = ""
    docker_image: str = ""
    start_at: datetime | None = None
    duration_hours: float = 1.0
    status: ReservationStatus = ReservationStatus.PENDING
    estimated_cost: float = 0.0
    instance_id: str = ""
    created_at: datetime = Field(default_factory=datetime.now)
    notes: str = ""


class ReservationManager:
    """
    Manages scheduled GPU reservations.
    Reservations can be immediate (start_at=None) or scheduled for a future time.
    """

    def __init__(self) -> None:
        self._reservations: dict[str, Reservation] = {}

    def create(
        self,
        name: str,
        gpu_type: str = "",
        gpu_count: int = 1,
        provider: str = "",
        platform_image_id: str = "",
        docker_image: str = "",
        start_at: datetime | None = None,
        duration_hours: float = 1.0,
        notes: str = "",
    ) -> Reservation:
        rsv = Reservation(
            name=name,
            gpu_type=gpu_type,
            gpu_count=gpu_count,
            provider=provider,
            platform_image_id=platform_image_id,
            docker_image=docker_image,
            start_at=start_at,
            duration_hours=duration_hours,
            notes=notes,
        )
        self._reservations[rsv.reservation_id] = rsv
        log.info(
            f"Reservation created: {rsv.reservation_id} ({name}, "
            f"gpu={gpu_type or 'any'} x{gpu_count}, "
            f"scheduled={'immediate' if start_at is None else start_at.isoformat()})"
        )
        return rsv

    def confirm(self, reservation_id: str, estimated_cost: float = 0.0) -> Reservation:
        rsv = self._get(reservation_id)
        rsv.status = ReservationStatus.CONFIRMED
        rsv.estimated_cost = estimated_cost
        log.info(f"Reservation confirmed: {reservation_id} (est. ¥{estimated_cost:.2f})")
        return rsv

    def activate(self, reservation_id: str, instance_id: str) -> Reservation:
        rsv = self._get(reservation_id)
        rsv.status = ReservationStatus.ACTIVE
        rsv.instance_id = instance_id
        log.info(f"Reservation active: {reservation_id} → {instance_id}")
        return rsv

    def complete(self, reservation_id: str) -> Reservation:
        rsv = self._get(reservation_id)
        rsv.status = ReservationStatus.COMPLETED
        return rsv

    def cancel(self, reservation_id: str) -> Reservation:
        rsv = self._get(reservation_id)
        if rsv.status in (ReservationStatus.COMPLETED, ReservationStatus.ACTIVE):
            raise ValueError(f"Cannot cancel reservation in state '{rsv.status.value}'")
        rsv.status = ReservationStatus.CANCELLED
        log.info(f"Reservation cancelled: {reservation_id}")
        return rsv

    def get(self, reservation_id: str) -> Reservation:
        return self._get(reservation_id)

    def list_all(self, status: ReservationStatus | None = None) -> list[Reservation]:
        if status is None:
            return list(self._reservations.values())
        return [r for r in self._reservations.values() if r.status == status]

    def get_pending(self) -> list[Reservation]:
        """Return reservations that should be checked for activation."""
        now = datetime.now()
        result: list[Reservation] = []
        for rsv in self._reservations.values():
            if rsv.status not in (ReservationStatus.PENDING, ReservationStatus.CONFIRMED):
                continue
            if rsv.start_at is None or rsv.start_at <= now:
                result.append(rsv)
        return result

    def _get(self, reservation_id: str) -> Reservation:
        if reservation_id not in self._reservations:
            raise KeyError(f"Reservation '{reservation_id}' not found")
        return self._reservations[reservation_id]
