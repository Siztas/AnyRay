"""Configuration loading from TOML files."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if sys.version_info < (3, 11):
    import tomli as tomllib
else:
    import tomllib


class AnyRayConfig:
    """Structured access to anyray.toml configuration."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    @classmethod
    def from_file(cls, path: str | Path) -> AnyRayConfig:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return cls(data)

    @classmethod
    def empty(cls) -> AnyRayConfig:
        return cls({})

    @property
    def cluster(self) -> dict[str, Any]:
        return self._data.get("cluster", {})

    @property
    def head_address(self) -> str:
        return self.cluster.get("head_address", "auto")

    @property
    def providers(self) -> dict[str, Any]:
        return self._data.get("providers", {})

    @property
    def keepalive_hosts(self) -> list[str]:
        return self._data.get("nodes", {}).get("keepalive", {}).get("hosts", [])

    @property
    def static_hosts(self) -> list[dict[str, Any]]:
        return self._data.get("nodes", {}).get("static", {}).get("hosts", [])

    @property
    def scheduler(self) -> dict[str, Any]:
        return self._data.get("scheduler", {})

    @property
    def provider_priority(self) -> list[str]:
        return self.scheduler.get("provider_priority", [])

    @property
    def idle_timeout_s(self) -> int:
        return self.scheduler.get("idle_timeout_s", 600)

    @property
    def max_daily_budget(self) -> float:
        return self.scheduler.get("max_daily_budget", float("inf"))

    @property
    def security(self) -> dict[str, Any]:
        return self._data.get("security", {})

    @property
    def audit(self) -> dict[str, Any]:
        return self._data.get("audit", {})

    @property
    def dashboard(self) -> dict[str, Any]:
        return self._data.get("dashboard", {})

    @property
    def ray(self) -> dict[str, Any]:
        return self._data.get("ray", {})

    @property
    def raw(self) -> dict[str, Any]:
        return self._data
