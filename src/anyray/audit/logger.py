"""Audit logger — convenient API for recording audit events."""

from __future__ import annotations

import logging

from anyray.audit.models import AuditAction, AuditEvent
from anyray.audit.store import AuditStore

log = logging.getLogger(__name__)


class AuditLogger:
    """High-level API for emitting structured audit events."""

    def __init__(self, store: AuditStore) -> None:
        self._store = store

    def log_instance_event(
        self,
        action: AuditAction,
        instance_id: str,
        actor: str = "system",
        details: dict | None = None,
        error: str = "",
    ) -> None:
        event = AuditEvent(
            event_type=f"instance.{action.value}",
            actor=actor,
            resource_type="instance",
            resource_id=instance_id,
            action=action,
            details=details or {},
            result="failure" if error else "success",
            error=error,
        )
        self._store.record(event)
        log.debug(f"Audit: {event.event_type} {instance_id}")

    def log_serve_event(
        self,
        action: AuditAction,
        deployment_name: str,
        actor: str = "system",
        details: dict | None = None,
        error: str = "",
    ) -> None:
        event = AuditEvent(
            event_type=f"serve.{action.value}",
            actor=actor,
            resource_type="deployment",
            resource_id=deployment_name,
            action=action,
            details=details or {},
            result="failure" if error else "success",
            error=error,
        )
        self._store.record(event)

    def log_job_event(
        self,
        action: AuditAction,
        job_id: str,
        actor: str = "system",
        details: dict | None = None,
        error: str = "",
    ) -> None:
        event = AuditEvent(
            event_type=f"job.{action.value}",
            actor=actor,
            resource_type="job",
            resource_id=job_id,
            action=action,
            details=details or {},
            result="failure" if error else "success",
            error=error,
        )
        self._store.record(event)

    def log_provider_event(
        self,
        action: AuditAction,
        provider_name: str,
        actor: str = "system",
        details: dict | None = None,
        error: str = "",
    ) -> None:
        event = AuditEvent(
            event_type=f"provider.{action.value}",
            actor=actor,
            resource_type="provider",
            resource_id=provider_name,
            action=action,
            details=details or {},
            result="failure" if error else "success",
            error=error,
        )
        self._store.record(event)

    def log_wallet_event(
        self,
        action: AuditAction,
        details: dict | None = None,
    ) -> None:
        event = AuditEvent(
            event_type=f"wallet.{action.value}",
            actor="system",
            resource_type="wallet",
            action=action,
            details=details or {},
        )
        self._store.record(event)

    def log_auth_event(
        self,
        action: AuditAction,
        actor: str,
        details: dict | None = None,
        error: str = "",
    ) -> None:
        event = AuditEvent(
            event_type=f"auth.{action.value}",
            actor=actor,
            resource_type="auth",
            action=action,
            details=details or {},
            result="failure" if error else "success",
            error=error,
        )
        self._store.record(event)
