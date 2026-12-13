"""Interactive assessment routes for Daily Check-In and Touchscreen Finger-Tapping."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from pcm_app.agents.guidance import get_assessment_guidance
from pcm_app.agents.llm import get_llm_provider
from pcm_app.assessments.service import (
    MEDICATION_STATES,
    get_authorized_assignment,
    submit_daily_checkin,
    submit_finger_tapping,
    submit_voice_phonation,
)
from pcm_app.clinical.planner import MODULE_LABELS
from pcm_app.core.models import ConsentScope, DerivedMeasurement, User, UserRole
from pcm_app.core.permissions import has_patient_self_consent
from pcm_app.core.security import get_user_by_session_token

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)

router = APIRouter(prefix="/assessments", tags=["assessments"])


def get_clinical_db(request: Request) -> Session:
    yield from request.app.state.db_manager.get_clinical_session()


ClinicalDB = Annotated[Session, Depends(get_clinical_db)]


def get_optional_user(
    request: Request,
    clinical_db: ClinicalDB,
) -> User | None:
    cookie_name = request.app.state.settings.session_cookie_name
    raw_token = request.cookies.get(cookie_name)
    return get_user_by_session_token(clinical_db, raw_token)


OptionalUser = Annotated[User | None, Depends(get_optional_user)]


def _portal_return_url(user: User) -> str:
    return "/caregiver" if user.role == UserRole.CAREGIVER else "/patient"


@router.get("/{assignment_id}", response_class=HTMLResponse)
def open_assessment_page(
    request: Request,
    assignment_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    assignment, assisted_by_id = get_authorized_assignment(
        clinical_db, current_user, assignment_id
    )
    provider = get_llm_provider(request.app.state.settings)
    guidance = get_assessment_guidance(
        clinical_db,
        provider=provider,
        assignment=assignment,
        actor_user_id=current_user.id,
        is_caregiver_assisted=assisted_by_id is not None,
    )
    context = {
        "current_user": current_user,
        "assignment": assignment,
        "module_label": MODULE_LABELS.get(assignment.module_id, assignment.module_id),
        "medication_states": MEDICATION_STATES,
        "is_caregiver_assisted": assisted_by_id is not None,
        "guidance": guidance,
        "return_url": _portal_return_url(current_user),
        "error_message": None,
    }

    if assignment.module_id == "daily_checkin":
        return templates.TemplateResponse(
            request=request, name="assessment_checkin.html", context=context
        )
    if assignment.module_id == "finger_tapping":
        return templates.TemplateResponse(
            request=request, name="assessment_tapping.html", context=context
        )
    if assignment.module_id == "voice_phonation":
        context["retain_raw_audio"] = has_patient_self_consent(
            clinical_db, assignment.patient_ref_id, ConsentScope.RETAIN_RAW_AUDIO
        )
        return templates.TemplateResponse(
            request=request, name="assessment_voice.html", context=context
        )

    return templates.TemplateResponse(
        request=request,
        name="assessment_complete.html",
        context={
            "current_user": current_user,
            "module_label": context["module_label"],
            "session": None,
            "measurements": [],
            "return_url": context["return_url"],
            "notice_message": "This assessment module is scheduled for an upcoming milestone.",
        },
    )


@router.post("/{assignment_id}/checkin", response_class=HTMLResponse)
def submit_checkin_route(
    request: Request,
    assignment_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    medication_state: Annotated[str, Form()],
    fatigue_score: Annotated[int, Form()],
    sleep_quality_score: Annotated[int, Form()],
    mobility_comfort_score: Annotated[int, Form()],
    notes: Annotated[str, Form()] = "",
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    user_agent = request.headers.get("user-agent", "browser")
    try:
        session = submit_daily_checkin(
            clinical_db,
            actor=current_user,
            assignment_id=assignment_id,
            medication_state=medication_state,
            fatigue_score=fatigue_score,
            sleep_quality_score=sleep_quality_score,
            mobility_comfort_score=mobility_comfort_score,
            notes=notes,
            device_metadata=user_agent,
        )
    except ValueError as exc:
        assignment, assisted_by_id = get_authorized_assignment(
            clinical_db, current_user, assignment_id
        )
        return templates.TemplateResponse(
            request=request,
            name="assessment_checkin.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context={
                "current_user": current_user,
                "assignment": assignment,
                "module_label": MODULE_LABELS.get(assignment.module_id, assignment.module_id),
                "medication_states": MEDICATION_STATES,
                "is_caregiver_assisted": assisted_by_id is not None,
                "return_url": _portal_return_url(current_user),
                "error_message": str(exc),
            },
        )

    measurements = list(
        clinical_db.scalars(
            select(DerivedMeasurement).where(DerivedMeasurement.session_id == session.id)
        )
    )
    return templates.TemplateResponse(
        request=request,
        name="assessment_complete.html",
        context={
            "current_user": current_user,
            "module_label": MODULE_LABELS["daily_checkin"],
            "session": session,
            "measurements": measurements,
            "return_url": _portal_return_url(current_user),
            "notice_message": None,
        },
    )


@router.post("/{assignment_id}/tapping", response_class=HTMLResponse)
def submit_tapping_route(
    request: Request,
    assignment_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    medication_state: Annotated[str, Form()],
    tap_events_json: Annotated[str, Form()],
    duration_ms: Annotated[float, Form()] = 20000.0,
    input_mode: Annotated[str, Form()] = "browser",
    notes: Annotated[str, Form()] = "",
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    user_agent = request.headers.get("user-agent", "browser")
    device_info = f"{input_mode} | {user_agent}"[:200]
    try:
        session = submit_finger_tapping(
            clinical_db,
            actor=current_user,
            assignment_id=assignment_id,
            medication_state=medication_state,
            tap_events_json=tap_events_json,
            duration_ms=duration_ms,
            notes=notes,
            device_metadata=device_info,
        )
    except ValueError as exc:
        assignment, assisted_by_id = get_authorized_assignment(
            clinical_db, current_user, assignment_id
        )
        return templates.TemplateResponse(
            request=request,
            name="assessment_tapping.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context={
                "current_user": current_user,
                "assignment": assignment,
                "module_label": MODULE_LABELS.get(assignment.module_id, assignment.module_id),
                "medication_states": MEDICATION_STATES,
                "is_caregiver_assisted": assisted_by_id is not None,
                "return_url": _portal_return_url(current_user),
                "error_message": str(exc),
            },
        )

    measurements = list(
        clinical_db.scalars(
            select(DerivedMeasurement).where(DerivedMeasurement.session_id == session.id)
        )
    )
    return templates.TemplateResponse(
        request=request,
        name="assessment_complete.html",
        context={
            "current_user": current_user,
            "module_label": MODULE_LABELS["finger_tapping"],
            "session": session,
            "measurements": measurements,
            "return_url": _portal_return_url(current_user),
            "notice_message": None,
        },
    )


@router.post("/{assignment_id}/voice", response_class=HTMLResponse)
async def submit_voice_route(
    request: Request,
    assignment_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    medication_state: Annotated[str, Form()],
    audio_file: Annotated[UploadFile, File()],
    notes: Annotated[str, Form()] = "",
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    wav_bytes = await audio_file.read()
    user_agent = request.headers.get("user-agent", "browser")
    settings = request.app.state.settings

    try:
        session, raw_audio_retained = submit_voice_phonation(
            clinical_db,
            actor=current_user,
            assignment_id=assignment_id,
            medication_state=medication_state,
            wav_bytes=wav_bytes,
            ephemeral_media_dir=settings.ephemeral_media_dir,
            ttl_hours=settings.raw_media_default_ttl_hours,
            notes=notes,
            device_metadata=f"mic | {user_agent}"[:200],
        )
    except ValueError as exc:
        assignment, assisted_by_id = get_authorized_assignment(
            clinical_db, current_user, assignment_id
        )
        return templates.TemplateResponse(
            request=request,
            name="assessment_voice.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context={
                "current_user": current_user,
                "assignment": assignment,
                "module_label": MODULE_LABELS.get(assignment.module_id, assignment.module_id),
                "medication_states": MEDICATION_STATES,
                "is_caregiver_assisted": assisted_by_id is not None,
                "retain_raw_audio": has_patient_self_consent(
                    clinical_db, assignment.patient_ref_id, ConsentScope.RETAIN_RAW_AUDIO
                ),
                "return_url": _portal_return_url(current_user),
                "error_message": str(exc),
            },
        )

    measurements = list(
        clinical_db.scalars(
            select(DerivedMeasurement).where(DerivedMeasurement.session_id == session.id)
        )
    )
    privacy_notice = (
        f"Raw audio retained temporarily under your explicit opt-in consent "
        f"(auto-purges after {settings.raw_media_default_ttl_hours} hours)."
        if raw_audio_retained
        else "Privacy confirmed: raw voice audio was deleted immediately in memory; "
        "only non-biometric acoustic numbers were stored."
    )
    return templates.TemplateResponse(
        request=request,
        name="assessment_complete.html",
        context={
            "current_user": current_user,
            "module_label": MODULE_LABELS["voice_phonation"],
            "session": session,
            "measurements": measurements,
            "return_url": _portal_return_url(current_user),
            "notice_message": privacy_notice,
        },
    )
