"""Authentication — API Key and JWT token management for the gateway."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path

import jwt

log = logging.getLogger(__name__)

_JWT_ALGORITHM = "HS256"
_DEFAULT_EXPIRY = 3600 * 24  # 24 hours
_DEFAULT_AUTH_PATH = "~/.anyray/auth.json"


@dataclass(frozen=True)
class APIKeyRecord:
    key_hash: str
    name: str
    scopes: list[str] = field(default_factory=lambda: ["*"])
    created_at: float = field(default_factory=time.time)
    active: bool = True


class AuthManager:
    """
    Manages API key verification and JWT token issuance.
    API keys are stored as SHA-256 hashes (the plaintext is shown only once on creation).
    State is persisted to ~/.anyray/auth.json so keys survive restarts.
    """

    def __init__(
        self,
        jwt_secret: str = "",
        persist_path: str | Path = _DEFAULT_AUTH_PATH,
    ) -> None:
        self._persist_path = Path(persist_path).expanduser()
        self._api_keys: dict[str, APIKeyRecord] = {}
        self._jwt_secret = jwt_secret

        self._load()

        if not self._jwt_secret:
            self._jwt_secret = secrets.token_urlsafe(32)
            self._save()

    def create_api_key(self, name: str, scopes: list[str] | None = None) -> str:
        """Create a new API key. Returns the plaintext key (shown only once)."""
        raw_key = f"anyray_{secrets.token_urlsafe(32)}"
        key_hash = self._hash_key(raw_key)
        record = APIKeyRecord(
            key_hash=key_hash,
            name=name,
            scopes=scopes or ["*"],
        )
        self._api_keys[key_hash] = record
        self._save()
        log.info(f"API key created: {name}")
        return raw_key

    def revoke_api_key(self, key_hash: str) -> None:
        if key_hash not in self._api_keys:
            raise KeyError(f"API key not found: {key_hash[:16]}...")
        del self._api_keys[key_hash]
        self._save()
        log.info(f"API key revoked: {key_hash[:16]}...")

    def verify_api_key(self, raw_key: str) -> APIKeyRecord | None:
        """Verify an API key and return its record, or None if invalid."""
        key_hash = self._hash_key(raw_key)
        record = self._api_keys.get(key_hash)
        if record and record.active:
            return record
        return None

    def issue_jwt(
        self,
        subject: str,
        scopes: list[str] | None = None,
        expiry_seconds: int = _DEFAULT_EXPIRY,
    ) -> str:
        now = time.time()
        payload = {
            "sub": subject,
            "scopes": scopes or ["*"],
            "iat": now,
            "exp": now + expiry_seconds,
        }
        return jwt.encode(payload, self._jwt_secret, algorithm=_JWT_ALGORITHM)

    def verify_jwt(self, token: str) -> dict | None:
        """Verify and decode a JWT. Returns the payload dict or None."""
        try:
            payload: dict = jwt.decode(
                token,
                self._jwt_secret,
                algorithms=[_JWT_ALGORITHM],
            )
            return payload
        except jwt.ExpiredSignatureError:
            log.warning("JWT expired")
            return None
        except jwt.InvalidTokenError:
            log.warning("Invalid JWT")
            return None

    def has_scope(self, payload: dict, required_scope: str) -> bool:
        scopes: list[str] = payload.get("scopes", [])
        return "*" in scopes or required_scope in scopes

    def list_api_keys(self) -> list[APIKeyRecord]:
        return list(self._api_keys.values())

    # -- Persistence --

    def _save(self) -> None:
        data = {
            "jwt_secret": self._jwt_secret,
            "api_keys": [
                {
                    "key_hash": r.key_hash,
                    "name": r.name,
                    "scopes": r.scopes,
                    "created_at": r.created_at,
                    "active": r.active,
                }
                for r in self._api_keys.values()
            ],
        }
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._persist_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load(self) -> None:
        if not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
            self._jwt_secret = data.get("jwt_secret", self._jwt_secret)
            for entry in data.get("api_keys", []):
                record = APIKeyRecord(
                    key_hash=entry["key_hash"],
                    name=entry["name"],
                    scopes=entry.get("scopes", ["*"]),
                    created_at=entry.get("created_at", 0.0),
                    active=entry.get("active", True),
                )
                self._api_keys[record.key_hash] = record
            if self._api_keys:
                log.info(f"Loaded {len(self._api_keys)} API key(s) from {self._persist_path}")
        except Exception:
            log.exception(f"Failed to load auth state from {self._persist_path}")

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode()).hexdigest()
