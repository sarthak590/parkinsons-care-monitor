"""Security, RBAC, doctor-isolation, and instant consent revocation tests (Part 1B)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from pcm_app.config import Settings
from pcm_app.core.models import AuditLog, DiseaseStageRecord, PatientProfile, User, UserRole
from pcm_app.core.security import hash_password
from pcm_app.main import create_app


@pytest.fixture()
def portal_env(tmp_path: Path):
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


def _login(client: TestClient, username: str, password: str) -> None:
    resp = client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=False,
    )
    assert resp.status_code == 303


def _logout(client: TestClient) -> None:
    resp = client.post("/logout", follow_redirects=False)
    assert resp.status_code == 303


def test_cross_role_portal_access_is_forbidden(portal_env) -> None:
    client, _app, _pii, _clin = portal_env

    # Patient cannot access Doctor or Caregiver portals
    _login(client, "patient.alex", "patient1234")
    assert client.get("/patient").status_code == 200
    assert client.get("/doctor").status_code == 403
    assert client.get("/caregiver").status_code == 403
    _logout(client)

    # Caregiver cannot access Doctor or Patient portals
    _login(client, "caregiver.sam", "caregiver1234")
    assert client.get("/caregiver").status_code == 200
    assert client.get("/doctor").status_code == 403
    assert client.get("/patient").status_code == 403
    _logout(client)

    # Doctor cannot access Patient or Caregiver portals
    _login(client, "dr.sharma", "doctor1234")
    assert client.get("/doctor").status_code == 200
    assert client.get("/patient").status_code == 403
    assert client.get("/caregiver").status_code == 403


def test_unassigned_doctor_cannot_view_or_modify_other_doctors_patient(portal_env) -> None:
    client, app, _pii, _clin = portal_env

    with app.state.db_manager.ClinicalSessionLocal() as db:
        other_doc = User(
            username="dr.other",
            display_name="Dr. Other",
            role=UserRole.DOCTOR,
            password_hash=hash_password("otherdoc1234"),
        )
        db.add(other_doc)
        db.commit()
        alex_profile = db.scalar(select(PatientProfile).limit(1))
        assert alex_profile is not None
        alex_ref = alex_profile.patient_ref_id

    _login(client, "dr.other", "otherdoc1234")

    # Dashboard shows 0 patients for unassigned doctor
    dash = client.get("/doctor")
    assert dash.status_code == 200
    assert "Alex Mercer" not in dash.text

    # Direct URL access and stage mutation must be blocked with 403
    assert client.get(f"/doctor/patients/{alex_ref}").status_code == 403
    stage_resp = client.post(
        f"/doctor/patients/{alex_ref}/stage",
        data={"stage_value": "Stage 3", "clinical_notes": "Unauthorized attempt"},
        follow_redirects=False,
    )
    assert stage_resp.status_code == 403


def test_doctor_creates_patient_splits_pii_and_appends_stage_history(portal_env) -> None:
    client, app, pii_db_path, clinical_db_path = portal_env

    _login(client, "dr.sharma", "doctor1234")

    create_resp = client.post(
        "/doctor/patients/new",
        data={
            "full_name": "Jordan Lee",
            "username": "patient.jordan",
            "password": "jordanpass123",
            "date_of_birth": "1958-09-20",
            "email": "jordan.lee@example.invalid",
            "phone": "555-0199",
            "medical_history_summary": "Mild unilateral resting tremor.",
            "initial_stage": "Stage 1",
        },
        follow_redirects=False,
    )
    assert create_resp.status_code == 303
    patient_url = create_resp.headers["location"]
    patient_ref_id = patient_url.rsplit("/", 1)[-1]

    # Verify PII is strictly isolated to patient_pii.db
    assert b"Jordan Lee" in pii_db_path.read_bytes()
    assert b"Jordan Lee" not in clinical_db_path.read_bytes()
    assert b"jordan.lee@example.invalid" not in clinical_db_path.read_bytes()

    # Append a second stage update and verify BOTH rows remain (append-only!)
    stage_resp = client.post(
        f"/doctor/patients/{patient_ref_id}/stage",
        data={"stage_value": "Stage 1.5", "clinical_notes": "Follow-up visit"},
        follow_redirects=False,
    )
    assert stage_resp.status_code == 303

    with app.state.db_manager.ClinicalSessionLocal() as db:
        stages = list(
            db.scalars(
                select(DiseaseStageRecord.stage_value).where(
                    DiseaseStageRecord.patient_ref_id == patient_ref_id
                )
            )
        )
    assert stages == ["Stage 1", "Stage 1.5"]


def test_patient_consent_grant_and_instant_revocation_for_caregiver(portal_env) -> None:
    client, app, _pii, _clin = portal_env

    with app.state.db_manager.ClinicalSessionLocal() as db:
        alex_profile = db.scalar(select(PatientProfile).limit(1))
        caregiver = db.scalar(select(User).where(User.username == "caregiver.sam"))
        assert alex_profile is not None and caregiver is not None
        alex_ref = alex_profile.patient_ref_id
        caregiver_id = caregiver.id

    # 1. Initially, caregiver does NOT have `view_stage` consent -> stage is hidden
    _login(client, "caregiver.sam", "caregiver1234")
    before = client.get("/caregiver")
    assert before.status_code == 200
    assert "Stage 2 (Demo Placeholder)" not in before.text
    assert "Restricted" in before.text
    _logout(client)

    # 2. Patient grants `view_stage` consent
    _login(client, "patient.alex", "patient1234")
    grant_resp = client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "view_stage",
            "enabled": "true",
        },
        follow_redirects=False,
    )
    assert grant_resp.status_code == 303
    _logout(client)

    # 3. Caregiver immediately sees the stage
    _login(client, "caregiver.sam", "caregiver1234")
    after_grant = client.get("/caregiver")
    assert after_grant.status_code == 200
    assert "Stage 2 (Demo Placeholder)" in after_grant.text
    _logout(client)

    # 4. Patient revokes `view_stage` consent
    _login(client, "patient.alex", "patient1234")
    revoke_resp = client.post(
        "/patient/consents",
        data={
            "patient_ref_id": alex_ref,
            "caregiver_user_id": caregiver_id,
            "scope": "view_stage",
            "enabled": "false",
        },
        follow_redirects=False,
    )
    assert revoke_resp.status_code == 303
    _logout(client)

    # 5. Caregiver immediately loses access
    _login(client, "caregiver.sam", "caregiver1234")
    after_revoke = client.get("/caregiver")
    assert after_revoke.status_code == 200
    assert "Stage 2 (Demo Placeholder)" not in after_revoke.text

    # 6. Both consent events are recorded in the append-only audit log
    with app.state.db_manager.ClinicalSessionLocal() as db:
        actions = list(db.scalars(select(AuditLog.action)))
    assert "consent_granted" in actions
    assert "consent_revoked" in actions
