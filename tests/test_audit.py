"""Tests for audit logging subsystem."""

from __future__ import annotations

import tempfile
from pathlib import Path

from anyray.audit.logger import AuditLogger
from anyray.audit.models import AuditAction
from anyray.audit.store import AuditStore


class TestAuditStore:
    def _make_store(self) -> AuditStore:
        tmp = Path(tempfile.mktemp(suffix=".db"))
        return AuditStore(db_path=tmp)

    def test_record_and_query(self) -> None:
        store = self._make_store()
        logger = AuditLogger(store)

        logger.log_instance_event(AuditAction.CREATE, "node-1")
        logger.log_instance_event(AuditAction.TERMINATE, "node-2")
        logger.log_job_event(AuditAction.SUBMIT, "job-abc")

        all_events = store.query()
        assert len(all_events) == 3

        instance_events = store.query(resource_type="instance")
        assert len(instance_events) == 2

        job_events = store.query(resource_type="job")
        assert len(job_events) == 1
        assert job_events[0].resource_id == "job-abc"

        store.close()

    def test_query_by_event_type(self) -> None:
        store = self._make_store()
        logger = AuditLogger(store)

        logger.log_instance_event(AuditAction.CREATE, "n1")
        logger.log_serve_event(AuditAction.DEPLOY, "svc-1")

        serve_events = store.query(event_type="serve.deploy")
        assert len(serve_events) == 1
        assert serve_events[0].resource_id == "svc-1"

        store.close()

    def test_cleanup(self) -> None:
        store = self._make_store()
        logger = AuditLogger(store)

        logger.log_instance_event(AuditAction.CREATE, "old-node")
        # Cleanup with 0 days retention should remove everything
        deleted = store.cleanup(retention_days=0)
        assert deleted == 1
        assert len(store.query()) == 0

        store.close()
