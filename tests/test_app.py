"""Baseline UI, API, and clinical-safety invariant tests."""

import json
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient

from pcm_app.config import Settings
from pcm_app.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(
        pii_database_url=f"sqlite:///{tmp_path / 'patient_pii.db'}",
        clinical_database_url=f"sqlite:///{tmp_path / 'clinical.db'}",
        seed_demo_data=True,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_home_page_renders_with_safety_notice(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Clinical &amp; Safety Boundary" in response.text
    assert "Doctor Portal" in response.text
    assert "Patient App" in response.text
    assert "Caregiver Portal" in response.text


def test_health_endpoint_reports_sqlite(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "parkinsons-care-monitor"
    assert payload["database_engine"] == "sqlite"


def test_clinical_boundaries_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/system/boundaries")
    assert response.status_code == 200
    payload = response.json()
    assert payload["diagnostic_capability"] is False
    assert payload["autonomous_prescription_capability"] is False
    assert payload["requires_clinician_rule_approval"] is True
    assert payload["ai_outputs_separated_from_clinical_notes"] is True
    assert payload["pii_physically_isolated"] is True


def test_draft_stage_protocol_conforms_to_schema_and_is_not_clinically_approved() -> None:
    schema_path = REPO_ROOT / "packages" / "schemas" / "stage_protocol_rule.schema.json"
    sample_path = REPO_ROOT / "packages" / "schemas" / "sample_draft_stage_protocol.json"

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    sample = json.loads(sample_path.read_text(encoding="utf-8"))

    jsonschema.validate(instance=sample, schema=schema)
    assert sample["clinical_review_status"] == "draft_pending_clinical_review"
    assert sample["approved_by_clinician"] is None
