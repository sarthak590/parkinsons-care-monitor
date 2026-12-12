"""Tests for Milestone 1 (Part 1A): dual-SQLite PII separation, login, sessions, and audit logs."""

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.config import Settings
from pcm_app.core.models import AuditLog
from pcm_app.core.security import hash_password, verify_password
from pcm_app.main import create_app


@pytest.fixture()
def isolated_app(tmp_path: Path):
    pii_db_path = tmp_path / "patient_pii.db"
    clinical_db_path = tmp_path / "clinical.db"
    settings = Settings(
        pii_database_url=f"sqlite:///{pii_db_path}",
        clinical_database_url=f"sqlite:///{clinical_db_path}",
        seed_demo_data=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client, app, pii_db_path, clinical_db_path


def test_password_hashing_uses_unique_salts_and_verifies() -> None:
    h1 = hash_password("strong-pass-123")
    h2 = hash_password("strong-pass-123")
    assert h1 != h2
    assert verify_password("strong-pass-123", h1) is True
    assert verify_password("wrong-pass", h1) is False

    with pytest.raises(ValueError):
        hash_password("short")


def test_dual_sqlite_physical_pii_isolation(isolated_app) -> None:
    _client, _app, pii_db_path, clinical_db_path = isolated_app

    assert pii_db_path.exists()
    assert clinical_db_path.exists()

    with sqlite3.connect(pii_db_path) as conn:
        pii_tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    with sqlite3.connect(clinical_db_path) as conn:
        clinical_tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }

    assert pii_tables == {"patient_pii"}
    assert "patient_pii" not in clinical_tables
    assert {"users", "user_sessions", "patient_profiles", "consent_grants", "audit_logs"}.issubset(
        clinical_tables
    )

    # Confirm the demo patient's real name and email are NOT stored in clinical.db
    clinical_bytes = clinical_db_path.read_bytes()
    assert b"Alex Mercer" not in clinical_bytes
    assert b"alex.demo@example.invalid" not in clinical_bytes


def test_unauthenticated_requests_are_blocked(isolated_app) -> None:
    client, _app, _pii, _clin = isolated_app

    dash_resp = client.get("/dashboard", follow_redirects=False)
    assert dash_resp.status_code == 303
    assert dash_resp.headers["location"] == "/login"

    me_resp = client.get("/api/v1/auth/me")
    assert me_resp.status_code == 401


def test_login_audit_and_server_side_logout_revocation(isolated_app) -> None:
    client, app, _pii, _clin = isolated_app

    # 1. Bad password fails and is audited
    bad_resp = client.post(
        "/login",
        data={"username": "dr.sharma", "password": "wrongpassword"},
        follow_redirects=False,
    )
    assert bad_resp.status_code == 401

    # 2. Valid login sets HttpOnly cookie and redirects to dashboard
    good_resp = client.post(
        "/login",
        data={"username": "dr.sharma", "password": "doctor1234"},
        follow_redirects=False,
    )
    assert good_resp.status_code == 303
    assert good_resp.headers["location"] == "/doctor"
    cookie_value = good_resp.cookies.get("pcm_session")
    assert cookie_value is not None

    # 3. Authenticated requests succeed
    me_resp = client.get("/api/v1/auth/me")
    assert me_resp.status_code == 200
    assert me_resp.json()["username"] == "dr.sharma"
    assert me_resp.json()["role"] == "doctor"

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "Dr. A. Sharma" in dash_resp.text

    # 4. Logout revokes the session on the server
    logout_resp = client.post("/logout", follow_redirects=False)
    assert logout_resp.status_code == 303
    assert logout_resp.headers["location"] == "/login"

    # Replaying the revoked cookie must fail
    replay_resp = client.get("/api/v1/auth/me", cookies={"pcm_session": cookie_value})
    assert replay_resp.status_code == 401

    # 5. Verify all 3 auth events exist in append-only audit_logs
    with app.state.db_manager.ClinicalSessionLocal() as db:
        actions = list(db.scalars(select(AuditLog.action)))
    assert "login_failed" in actions
    assert "login_success" in actions
    assert "logout" in actions
