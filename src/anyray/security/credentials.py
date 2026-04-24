"""Credential encryption — Fernet-based provider credential management."""

from __future__ import annotations

import logging
import secrets
from pathlib import Path

from cryptography.fernet import Fernet

log = logging.getLogger(__name__)


class CredentialVault:
    """
    Encrypts/decrypts provider credentials using Fernet symmetric encryption.
    Master key is stored at ~/.anyray/master.key (generated on first init).
    """

    def __init__(self, key_path: str | Path = "~/.anyray/master.key") -> None:
        self._key_path = Path(key_path).expanduser()
        self._fernet: Fernet | None = None

    def _ensure_key(self) -> Fernet:
        if self._fernet is not None:
            return self._fernet

        if self._key_path.exists():
            key = self._key_path.read_bytes().strip()
        else:
            key = Fernet.generate_key()
            self._key_path.parent.mkdir(parents=True, exist_ok=True)
            self._key_path.write_bytes(key)
            self._key_path.chmod(0o600)
            log.info(f"Master key generated: {self._key_path}")

        self._fernet = Fernet(key)
        return self._fernet

    def encrypt(self, plaintext: str) -> str:
        f = self._ensure_key()
        return f.encrypt(plaintext.encode()).decode()

    def decrypt(self, ciphertext: str) -> str:
        f = self._ensure_key()
        return f.decrypt(ciphertext.encode()).decode()

    def rotate_key(self) -> None:
        """Generate a new master key, invalidating all existing encrypted values."""
        new_key = Fernet.generate_key()
        self._key_path.write_bytes(new_key)
        self._key_path.chmod(0o600)
        self._fernet = Fernet(new_key)
        log.warning("Master key rotated — all previously encrypted credentials are now invalid")
