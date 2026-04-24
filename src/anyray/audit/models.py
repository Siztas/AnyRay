"""Audit event data model."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class AuditAction(str, Enum):
    CREATE = "create"
    TERMINATE = "terminate"
    DEPLOY = "deploy"
    DELETE = "delete"
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    SUBMIT = "submit"
    START = "start"
    COMPLETE = "complete"
    FAIL = "fail"
    CANCEL = "cancel"
    LOGIN = "login"
    REGISTER = "register"
    UNREGISTER = "unregister"
    CHARGE = "charge"
    ALERT = "alert"


class AuditEvent(BaseModel):
    """Immutable record of a significant system event."""

    timestamp: datetime = Field(default_factory=datetime.now)
    event_type: str
    actor: str = "system"
    resource_type: str
    resource_id: str = ""
    action: AuditAction
    details: dict = Field(default_factory=dict)
    result: str = "success"
    error: str = ""
