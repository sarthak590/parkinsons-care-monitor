"""Care coordination routes: medication reminders, care messaging, notifications & digest."""

from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from pcm_app.agents.coordination import generate_care_coordination_digest
from pcm_app.agents.guardrails import PolicyViolationError
from pcm_app.agents.llm import LLMUnavailableError, get_llm_provider
from pcm_app.coordination.medications import (
    create_medication_schedule,
    deactivate_medication_schedule,
    log_medication_adherence,
)
from pcm_app.coordination.messaging import mark_notification_read, send_care_message
from pcm_app.core.models import PatientPII, User, UserRole
from pcm_app.core.permissions import require_role
from pcm_app.core.security import get_user_by_session_token

router = APIRouter(prefix="/coordination", tags=["coordination"])


def get_clinical_db(request: Request) -> Session:
    yield from request.app.state.db_manager.get_clinical_session()


def get_pii_db(request: Request) -> Session:
    yield from request.app.state.db_manager.get_pii_session()


ClinicalDB = Annotated[Session, Depends(get_clinical_db)]
PiiDB = Annotated[Session, Depends(get_pii_db)]


def get_optional_user(
    request: Request,
    clinical_db: ClinicalDB,
) -> User | None:
    cookie_name = request.app.state.settings.session_cookie_name
    raw_token = request.cookies.get(cookie_name)
    return get_user_by_session_token(clinical_db, raw_token)


OptionalUser = Annotated[User | None, Depends(get_optional_user)]


def _return_url_for_patient_action(user: User, patient_ref_id: str) -> str:
    if user.role == UserRole.DOCTOR:
        return f"/doctor/patients/{patient_ref_id}"
    if user.role == UserRole.CAREGIVER:
        return "/caregiver"
    return "/patient"


@router.post("/patients/{patient_ref_id}/medications")
def create_medication_schedule_route(
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    medication_label: Annotated[str, Form()],
    scheduled_time_local: Annotated[str, Form()],
    dose_note: Annotated[str, Form()] = "",
) -> RedirectResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    try:
        create_medication_schedule(
            clinical_db,
            actor=current_user,
            patient_ref_id=patient_ref_id,
            medication_label=medication_label,
            scheduled_time_local=scheduled_time_local,
            dose_note=dose_note,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return RedirectResponse(
        url=_return_url_for_patient_action(current_user, patient_ref_id),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/patients/{patient_ref_id}/medications/{schedule_id}/deactivate")
def deactivate_medication_schedule_route(
    patient_ref_id: str,
    schedule_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
) -> RedirectResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    deactivate_medication_schedule(
        clinical_db,
        actor=current_user,
        patient_ref_id=patient_ref_id,
        schedule_id=schedule_id,
    )
    return RedirectResponse(
        url=_return_url_for_patient_action(current_user, patient_ref_id),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/medications/{schedule_id}/log")
def log_medication_adherence_route(
    schedule_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    adherence_status: Annotated[str, Form()],
    notes: Annotated[str, Form()] = "",
) -> RedirectResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    try:
        entry = log_medication_adherence(
            clinical_db,
            actor=current_user,
            schedule_id=schedule_id,
            adherence_status=adherence_status,
            notes=notes,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return RedirectResponse(
        url=_return_url_for_patient_action(current_user, entry.patient_ref_id),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/patients/{patient_ref_id}/messages")
def send_care_message_route(
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    body: Annotated[str, Form()],
) -> RedirectResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    try:
        send_care_message(
            clinical_db,
            actor=current_user,
            patient_ref_id=patient_ref_id,
            body=body,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return RedirectResponse(
        url=_return_url_for_patient_action(current_user, patient_ref_id),
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/notifications/{notification_id}/read")
def mark_notification_read_route(
    notification_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
) -> RedirectResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    mark_notification_read(
        clinical_db,
        actor=current_user,
        notification_id=notification_id,
    )
    if current_user.role == UserRole.DOCTOR:
        return RedirectResponse(url="/doctor", status_code=status.HTTP_303_SEE_OTHER)
    if current_user.role == UserRole.CAREGIVER:
        return RedirectResponse(url="/caregiver", status_code=status.HTTP_303_SEE_OTHER)
    return RedirectResponse(url="/patient", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/patients/{patient_ref_id}/care-digest")
def generate_care_digest_route(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> RedirectResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    provider = get_llm_provider(request.app.state.settings)
    pii = pii_db.get(PatientPII, patient_ref_id)
    redaction_terms = [pii.full_name] if pii and pii.full_name else []

    try:
        generate_care_coordination_digest(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            provider=provider,
            redaction_terms=redaction_terms,
        )
    except (LLMUnavailableError, PolicyViolationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )
