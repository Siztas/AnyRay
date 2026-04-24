"""Tests for security subsystem — credentials, auth, middleware."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest

from anyray.security.credentials import CredentialVault
from anyray.security.auth import AuthManager


class TestCredentialVault:
    def test_encrypt_decrypt_roundtrip(self) -> None:
        tmp = Path(tempfile.mktemp(suffix=".key"))
        vault = CredentialVault(key_path=tmp)
        plaintext = "my_secret_token_12345"
        encrypted = vault.encrypt(plaintext)
        assert encrypted != plaintext
        decrypted = vault.decrypt(encrypted)
        assert decrypted == plaintext

    def test_different_encryptions_differ(self) -> None:
        tmp = Path(tempfile.mktemp(suffix=".key"))
        vault = CredentialVault(key_path=tmp)
        e1 = vault.encrypt("same_text")
        e2 = vault.encrypt("same_text")
        # Fernet uses random IV, so ciphertexts should differ
        assert e1 != e2

    def test_key_persistence(self) -> None:
        tmp = Path(tempfile.mktemp(suffix=".key"))
        vault1 = CredentialVault(key_path=tmp)
        encrypted = vault1.encrypt("persistent_secret")

        vault2 = CredentialVault(key_path=tmp)
        decrypted = vault2.decrypt(encrypted)
        assert decrypted == "persistent_secret"

    def test_rotate_key_invalidates(self) -> None:
        tmp = Path(tempfile.mktemp(suffix=".key"))
        vault = CredentialVault(key_path=tmp)
        encrypted = vault.encrypt("will_be_lost")
        vault.rotate_key()
        with pytest.raises(Exception):
            vault.decrypt(encrypted)


class TestAuthManager:
    def test_create_and_verify_api_key(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        raw_key = auth.create_api_key("test-client")
        assert raw_key.startswith("anyray_")

        record = auth.verify_api_key(raw_key)
        assert record is not None
        assert record.name == "test-client"

    def test_invalid_api_key_returns_none(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        assert auth.verify_api_key("fake_key") is None

    def test_revoke_api_key(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        raw_key = auth.create_api_key("revokable")
        record = auth.verify_api_key(raw_key)
        assert record is not None

        auth.revoke_api_key(record.key_hash)
        assert auth.verify_api_key(raw_key) is None

    def test_issue_and_verify_jwt(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        token = auth.issue_jwt("user@example.com", scopes=["read", "write"])

        payload = auth.verify_jwt(token)
        assert payload is not None
        assert payload["sub"] == "user@example.com"
        assert "read" in payload["scopes"]
        assert "write" in payload["scopes"]

    def test_expired_jwt(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        token = auth.issue_jwt("temp", expiry_seconds=-1)
        assert auth.verify_jwt(token) is None

    def test_invalid_jwt(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        assert auth.verify_jwt("not.a.jwt") is None

    def test_scope_check(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        token = auth.issue_jwt("admin", scopes=["*"])
        payload = auth.verify_jwt(token)
        assert payload is not None
        assert auth.has_scope(payload, "anything")

        token2 = auth.issue_jwt("limited", scopes=["read"])
        payload2 = auth.verify_jwt(token2)
        assert payload2 is not None
        assert auth.has_scope(payload2, "read")
        assert not auth.has_scope(payload2, "write")

    def test_list_api_keys(self) -> None:
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        auth.create_api_key("a")
        auth.create_api_key("b")
        keys = auth.list_api_keys()
        assert len(keys) == 2
        names = {k.name for k in keys}
        assert names == {"a", "b"}


class TestDashboardAPI:
    """Tests for the dashboard FastAPI app using TestClient."""

    def test_health_no_auth(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        app = create_dashboard_app(cluster, enable_auth=False)
        client = TestClient(app)

        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_overview_no_auth(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        app = create_dashboard_app(cluster, enable_auth=False)
        client = TestClient(app)

        resp = client.get("/api/v1/overview")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_nodes" in data
        assert "active_deployments" in data

    def test_auth_required_rejects_unauthenticated(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        app = create_dashboard_app(cluster, auth_manager=auth, enable_auth=True)
        client = TestClient(app)

        resp = client.get("/api/v1/overview")
        assert resp.status_code == 401

    def test_auth_with_api_key(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        raw_key = auth.create_api_key("tester")
        app = create_dashboard_app(cluster, auth_manager=auth, enable_auth=True)
        client = TestClient(app)

        resp = client.get("/api/v1/overview", headers={"X-API-Key": raw_key})
        assert resp.status_code == 200

    def test_auth_with_jwt(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        auth = AuthManager(persist_path=tempfile.mktemp(suffix=".json"))
        token = auth.issue_jwt("user1")
        app = create_dashboard_app(cluster, auth_manager=auth, enable_auth=True)
        client = TestClient(app)

        resp = client.get(
            "/api/v1/overview",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200

    def test_nodes_endpoint(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        app = create_dashboard_app(cluster, enable_auth=False)
        client = TestClient(app)

        resp = client.get("/api/v1/nodes")
        assert resp.status_code == 200
        assert "nodes" in resp.json()

    def test_audit_endpoint(self) -> None:
        from fastapi.testclient import TestClient
        from anyray.core import AnyRay
        from anyray.dashboard.app import create_dashboard_app

        cluster = AnyRay()
        app = create_dashboard_app(cluster, enable_auth=False)
        client = TestClient(app)

        resp = client.get("/api/v1/audit?limit=5")
        assert resp.status_code == 200
        assert "events" in resp.json()
