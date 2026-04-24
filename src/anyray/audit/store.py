"""Audit event storage — SQLite backend."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from anyray.audit.models import AuditEvent

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT,
    action TEXT NOT NULL,
    details TEXT,
    result TEXT NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_timestamp ON audit_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_event_type ON audit_events(event_type);
CREATE INDEX IF NOT EXISTS idx_resource_type ON audit_events(resource_type);
"""


class AuditStore:
    """SQLite-backed audit event storage."""

    def __init__(self, db_path: str | Path = "~/.anyray/audit.db") -> None:
        self._db_path = Path(db_path).expanduser()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        log.info(f"Audit store initialized: {self._db_path}")

    def record(self, event: AuditEvent) -> None:
        self._conn.execute(
            """INSERT INTO audit_events
            (timestamp, event_type, actor, resource_type, resource_id, action, details, result, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.timestamp.isoformat(),
                event.event_type,
                event.actor,
                event.resource_type,
                event.resource_id,
                event.action.value,
                json.dumps(event.details),
                event.result,
                event.error,
            ),
        )
        self._conn.commit()

    def query(
        self,
        event_type: str | None = None,
        resource_type: str | None = None,
        actor: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        conditions: list[str] = []
        params: list[str] = []

        if event_type:
            conditions.append("event_type = ?")
            params.append(event_type)
        if resource_type:
            conditions.append("resource_type = ?")
            params.append(resource_type)
        if actor:
            conditions.append("actor = ?")
            params.append(actor)
        if since:
            conditions.append("timestamp >= ?")
            params.append(since.isoformat())
        if until:
            conditions.append("timestamp <= ?")
            params.append(until.isoformat())

        where = " AND ".join(conditions) if conditions else "1=1"
        sql = f"SELECT * FROM audit_events WHERE {where} ORDER BY timestamp DESC LIMIT ?"
        params.append(str(limit))

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_event(r) for r in rows]

    def cleanup(self, retention_days: int = 90) -> int:
        cutoff = (datetime.now() - timedelta(days=retention_days)).isoformat()
        cursor = self._conn.execute(
            "DELETE FROM audit_events WHERE timestamp < ?", (cutoff,)
        )
        self._conn.commit()
        deleted = cursor.rowcount
        if deleted:
            log.info(f"Audit cleanup: removed {deleted} events older than {retention_days} days")
        return deleted

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> AuditEvent:
        return AuditEvent(
            timestamp=datetime.fromisoformat(row["timestamp"]),
            event_type=row["event_type"],
            actor=row["actor"],
            resource_type=row["resource_type"],
            resource_id=row["resource_id"] or "",
            action=row["action"],
            details=json.loads(row["details"]) if row["details"] else {},
            result=row["result"],
            error=row["error"] or "",
        )
