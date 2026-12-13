"""Role-specific HTML portal routes for Doctor, Patient, and Caregiver."""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.agents.guardrails import PolicyViolationError
from pcm_app.agents.llm import LLMUnavailableError, get_llm_provider
from pcm_app.agents.monitoring import run_personal_baseline_monitoring_check
from pcm_app.agents.reporting import (
    generate_doctor_previsit_summary,
    list_patient_ai_observations,
    review_ai_observation,
)
from pcm_app.assessments.service import list_patient_sessions_with_metrics
from pcm_app.clinical.planner import (
    MODULE_LABELS,
    approve_protocol,
    generate_stage_assignments_for_patient,
    get_active_approved_protocol,
    list_patient_assignments,
    list_protocols,
    parse_protocol_rules,
)
from pcm_app.clinical.service import (
    HOEHN_AND_YAHR_STAGES,
    create_patient_account,
    get_latest_stage,
    get_stage_history,
    link_or_create_caregiver,
    record_disease_stage,
    set_caregiver_consent,
    set_patient_raw_audio_consent,
)
from pcm_app.coordination.medications import (
    compute_adherence_summary,
    get_due_reminders_for_patient,
)
from pcm_app.coordination.messaging import (
    list_care_messages,
    list_unread_notifications,
)
from pcm_app.core.models import (
    AuditLog,
    CareTeamLink,
    ConsentScope,
    PatientPII,
    PatientProfile,
    User,
    UserRole,
)
from pcm_app.core.permissions import (
    CONSENT_SCOPE_LABELS,
    get_active_consents,
    has_consent,
    has_patient_self_consent,
    list_caregiver_patient_refs,
    list_doctor_patient_refs,
    require_doctor_for_patient,
    require_role,
)
from pcm_app.core.security import get_user_by_session_token
from pcm_app.monitoring.service import (
    add_clinical_note,
    build_patient_trend_views,
    list_clinical_notes,
)

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)

router = APIRouter(tags=["portals"])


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


def _load_patient_caregivers(clinical_db: Session, patient_ref_id: str) -> list[dict]:
    links = list(
        clinical_db.scalars(
            select(CareTeamLink).where(
                CareTeamLink.patient_ref_id == patient_ref_id,
                CareTeamLink.relationship_role == UserRole.CAREGIVER,
                CareTeamLink.is_active.is_(True),
            )
        )
    )
    items: list[dict] = []
    for link in links:
        cg_user = clinical_db.get(User, link.member_user_id)
        if cg_user is None:
            continue
        active_scopes = sorted(get_active_consents(clinical_db, patient_ref_id, cg_user.id))
        items.append({"user": cg_user, "active_scopes": active_scopes})
    return items


def _get_assigned_doctor_name(clinical_db: Session, patient_ref_id: str) -> str | None:
    doc_id = clinical_db.scalar(
        select(CareTeamLink.member_user_id).where(
            CareTeamLink.patient_ref_id == patient_ref_id,
            CareTeamLink.relationship_role == UserRole.DOCTOR,
            CareTeamLink.is_active.is_(True),
        )
    )
    if doc_id is None:
        return None
    doc = clinical_db.get(User, doc_id)
    return doc.display_name if doc else None


def _build_doctor_dashboard_context(
    doctor: User,
    clinical_db: Session,
    pii_db: Session,
    *,
    error_message: str | None = None,
    success_message: str | None = None,
) -> dict:
    patient_refs = list_doctor_patient_refs(clinical_db, doctor.id)
    patients: list[dict] = []
    for ref_id in patient_refs:
        pii = pii_db.get(PatientPII, ref_id)
        latest_stage = get_latest_stage(clinical_db, ref_id)
        patients.append(
            {
                "patient_ref_id": ref_id,
                "full_name": pii.full_name if pii else f"Patient {ref_id[:8]}",
                "latest_stage": latest_stage,
            }
        )
    return {
        "current_user": doctor,
        "patients": patients,
        "unread_notifications": list_unread_notifications(clinical_db, doctor.id),
        "stages": HOEHN_AND_YAHR_STAGES,
        "error_message": error_message,
        "success_message": success_message,
    }


def _build_patient_detail_context(
    doctor: User,
    patient_ref_id: str,
    clinical_db: Session,
    pii_db: Session,
    *,
    llm_label: str = "mock",
    error_message: str | None = None,
    success_message: str | None = None,
) -> dict:
    profile = clinical_db.get(PatientProfile, patient_ref_id)
    pii = pii_db.get(PatientPII, patient_ref_id)
    stage_history = get_stage_history(clinical_db, patient_ref_id)
    caregivers = _load_patient_caregivers(clinical_db, patient_ref_id)
    assignments = list_patient_assignments(clinical_db, patient_ref_id)
    recent_sessions = list_patient_sessions_with_metrics(clinical_db, patient_ref_id)
    trend_views = build_patient_trend_views(clinical_db, patient_ref_id)
    clinical_notes = list_clinical_notes(clinical_db, patient_ref_id, shared_only=False)
    ai_observations = list_patient_ai_observations(clinical_db, patient_ref_id)
    due_reminders = get_due_reminders_for_patient(clinical_db, patient_ref_id)
    adherence_summary = compute_adherence_summary(clinical_db, patient_ref_id)
    care_messages = list_care_messages(clinical_db, patient_ref_id)
    active_protocol = get_active_approved_protocol(clinical_db)
    audit_logs = list(
        clinical_db.scalars(
            select(AuditLog)
            .where(AuditLog.resource_id == patient_ref_id)
            .order_by(desc(AuditLog.created_at))
            .limit(15)
        )
    )
    return {
        "current_user": doctor,
        "profile": profile,
        "pii": pii,
        "stage_history": stage_history,
        "caregivers": caregivers,
        "assignments": assignments,
        "recent_sessions": recent_sessions,
        "trend_views": trend_views,
        "clinical_notes": clinical_notes,
        "ai_observations": ai_observations,
        "due_reminders": due_reminders,
        "adherence_summary": adherence_summary,
        "care_messages": care_messages,
        "llm_label": llm_label,
        "active_protocol": active_protocol,
        "module_labels": MODULE_LABELS,
        "stages": HOEHN_AND_YAHR_STAGES,
        "audit_logs": audit_logs,
        "error_message": error_message,
        "success_message": success_message,
    }


def _build_protocols_context(
    doctor: User,
    clinical_db: Session,
    *,
    error_message: str | None = None,
    success_message: str | None = None,
) -> dict:
    items = [
        {"protocol": proto, "rules": parse_protocol_rules(proto)}
        for proto in list_protocols(clinical_db)
    ]
    return {
        "current_user": doctor,
        "protocols": items,
        "module_labels": MODULE_LABELS,
        "error_message": error_message,
        "success_message": success_message,
    }


# ---------------------------------------------------------------------------
# DOCTOR PORTAL & PROTOCOL GOVERNANCE
# ---------------------------------------------------------------------------


@router.get("/doctor", response_class=HTMLResponse)
def doctor_dashboard(
    request: Request,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    doctor = require_role(current_user, {UserRole.DOCTOR})
    context = _build_doctor_dashboard_context(doctor, clinical_db, pii_db)
    return templates.TemplateResponse(
        request=request, name="doctor_dashboard.html", context=context
    )


@router.get("/doctor/protocols", response_class=HTMLResponse)
def doctor_protocols_page(
    request: Request,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    doctor = require_role(current_user, {UserRole.DOCTOR})
    context = _build_protocols_context(doctor, clinical_db)
    return templates.TemplateResponse(
        request=request, name="doctor_protocols.html", context=context
    )


@router.post("/doctor/protocols/{protocol_id}/approve", response_class=HTMLResponse)
def doctor_approve_protocol(
    request: Request,
    protocol_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    clinician_acknowledgement: Annotated[str, Form()] = "",
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        protocol = approve_protocol(
            clinical_db,
            doctor=doctor,
            protocol_id=protocol_id,
            clinician_acknowledgement=clinician_acknowledgement.lower() == "true",
        )
    except ValueError as exc:
        context = _build_protocols_context(doctor, clinical_db, error_message=str(exc))
        return templates.TemplateResponse(
            request=request,
            name="doctor_protocols.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    context = _build_protocols_context(
        doctor,
        clinical_db,
        success_message=(
            f"Protocol '{protocol.protocol_key}' ({protocol.version}) is now "
            "Clinician Approved and active."
        ),
    )
    return templates.TemplateResponse(
        request=request, name="doctor_protocols.html", context=context
    )


@router.post("/doctor/patients/new", response_class=HTMLResponse)
def doctor_create_patient(
    request: Request,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
    full_name: Annotated[str, Form()],
    username: Annotated[str, Form()],
    password: Annotated[str, Form()],
    date_of_birth: Annotated[str, Form()] = "",
    email: Annotated[str, Form()] = "",
    phone: Annotated[str, Form()] = "",
    medical_history_summary: Annotated[str, Form()] = "",
    initial_stage: Annotated[str, Form()] = "",
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        profile = create_patient_account(
            clinical_db,
            pii_db,
            doctor=doctor,
            username=username,
            password=password,
            full_name=full_name,
            date_of_birth=date_of_birth,
            email=email,
            phone=phone,
            medical_history_summary=medical_history_summary,
            initial_stage=initial_stage,
        )
    except ValueError as exc:
        context = _build_doctor_dashboard_context(
            doctor, clinical_db, pii_db, error_message=str(exc)
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_dashboard.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{profile.patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.get("/doctor/patients/{patient_ref_id}", response_class=HTMLResponse)
def doctor_patient_detail(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    require_doctor_for_patient(clinical_db, current_user, patient_ref_id)
    settings = request.app.state.settings
    llm_label = (
        f"ollama / {settings.ollama_model}"
        if settings.llm_provider == "ollama"
        else "mock (offline)"
    )
    context = _build_patient_detail_context(
        current_user, patient_ref_id, clinical_db, pii_db, llm_label=llm_label
    )
    return templates.TemplateResponse(
        request=request, name="doctor_patient_detail.html", context=context
    )


@router.post("/doctor/patients/{patient_ref_id}/stage", response_class=HTMLResponse)
def doctor_record_stage(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
    stage_value: Annotated[str, Form()],
    clinical_notes: Annotated[str, Form()] = "",
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        record_disease_stage(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            stage_value=stage_value,
            clinical_notes=clinical_notes,
        )
    except ValueError as exc:
        context = _build_patient_detail_context(
            doctor, patient_ref_id, clinical_db, pii_db, error_message=str(exc)
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/doctor/patients/{patient_ref_id}/plan", response_class=HTMLResponse)
def doctor_generate_plan(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        created = generate_stage_assignments_for_patient(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
        )
    except ValueError as exc:
        context = _build_patient_detail_context(
            doctor, patient_ref_id, clinical_db, pii_db, error_message=str(exc)
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    msg = (
        f"Scheduled {len(created)} new stage-aware assessment assignment(s)."
        if created
        else "All stage-appropriate assignments are already pending for this patient."
    )
    context = _build_patient_detail_context(
        doctor, patient_ref_id, clinical_db, pii_db, success_message=msg
    )
    return templates.TemplateResponse(
        request=request, name="doctor_patient_detail.html", context=context
    )


@router.post("/doctor/patients/{patient_ref_id}/notes", response_class=HTMLResponse)
def doctor_add_clinical_note(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
    note_text: Annotated[str, Form()],
    share_with_patient: Annotated[str, Form()] = "",
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        add_clinical_note(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            note_text=note_text,
            share_with_patient=share_with_patient.lower() == "true",
        )
    except ValueError as exc:
        context = _build_patient_detail_context(
            doctor, patient_ref_id, clinical_db, pii_db, error_message=str(exc)
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/doctor/patients/{patient_ref_id}/ai-summary", response_class=HTMLResponse)
def doctor_generate_ai_summary(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    settings = request.app.state.settings
    provider = get_llm_provider(settings)
    llm_label = f"{provider.provider_name} / {provider.model_name}"

    pii = pii_db.get(PatientPII, patient_ref_id)
    redaction_terms = [pii.full_name] if pii and pii.full_name else []

    try:
        generate_doctor_previsit_summary(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            provider=provider,
            redaction_terms=redaction_terms,
        )
    except (LLMUnavailableError, PolicyViolationError, ValueError) as exc:
        context = _build_patient_detail_context(
            doctor,
            patient_ref_id,
            clinical_db,
            pii_db,
            llm_label=llm_label,
            error_message=str(exc),
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/doctor/patients/{patient_ref_id}/monitoring-check", response_class=HTMLResponse)
def doctor_run_monitoring_check(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
    sensitivity_pct: Annotated[float, Form()] = 20.0,
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    settings = request.app.state.settings
    provider = get_llm_provider(settings)
    llm_label = f"{provider.provider_name} / {provider.model_name}"

    pii = pii_db.get(PatientPII, patient_ref_id)
    redaction_terms = [pii.full_name] if pii and pii.full_name else []

    try:
        run_personal_baseline_monitoring_check(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            provider=provider,
            sensitivity_pct=sensitivity_pct,
            redaction_terms=redaction_terms,
        )
    except (LLMUnavailableError, PolicyViolationError, ValueError) as exc:
        context = _build_patient_detail_context(
            doctor,
            patient_ref_id,
            clinical_db,
            pii_db,
            llm_label=llm_label,
            error_message=str(exc),
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post(
    "/doctor/patients/{patient_ref_id}/ai-observations/{observation_id}/review",
    response_class=HTMLResponse,
)
def doctor_review_ai_observation(
    request: Request,
    patient_ref_id: str,
    observation_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
    decision: Annotated[str, Form()],
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        review_ai_observation(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            observation_id=observation_id,
            decision=decision,
        )
    except ValueError as exc:
        context = _build_patient_detail_context(
            doctor, patient_ref_id, clinical_db, pii_db, error_message=str(exc)
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/doctor/patients/{patient_ref_id}/caregivers", response_class=HTMLResponse)
def doctor_link_caregiver(
    request: Request,
    patient_ref_id: str,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
    caregiver_username: Annotated[str, Form()],
    display_name: Annotated[str, Form()] = "",
    password: Annotated[str, Form()] = "",
) -> HTMLResponse:
    doctor = require_role(current_user, {UserRole.DOCTOR})
    try:
        link_or_create_caregiver(
            clinical_db,
            doctor=doctor,
            patient_ref_id=patient_ref_id,
            caregiver_username=caregiver_username,
            display_name=display_name,
            password=password,
        )
    except ValueError as exc:
        context = _build_patient_detail_context(
            doctor, patient_ref_id, clinical_db, pii_db, error_message=str(exc)
        )
        return templates.TemplateResponse(
            request=request,
            name="doctor_patient_detail.html",
            status_code=status.HTTP_400_BAD_REQUEST,
            context=context,
        )

    return RedirectResponse(
        url=f"/doctor/patients/{patient_ref_id}",
        status_code=status.HTTP_303_SEE_OTHER,
    )


# ---------------------------------------------------------------------------
# PATIENT PORTAL
# ---------------------------------------------------------------------------


@router.get("/patient", response_class=HTMLResponse)
def patient_portal(
    request: Request,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    patient_user = require_role(current_user, {UserRole.PATIENT})

    profile = clinical_db.scalar(
        select(PatientProfile).where(PatientProfile.user_id == patient_user.id)
    )
    pii = pii_db.get(PatientPII, profile.patient_ref_id) if profile else None
    latest_stage = get_latest_stage(clinical_db, profile.patient_ref_id) if profile else None
    doctor_name = (
        _get_assigned_doctor_name(clinical_db, profile.patient_ref_id) if profile else None
    )
    caregivers = _load_patient_caregivers(clinical_db, profile.patient_ref_id) if profile else []
    assignments = (
        list_patient_assignments(clinical_db, profile.patient_ref_id) if profile else []
    )
    recent_sessions = (
        list_patient_sessions_with_metrics(clinical_db, profile.patient_ref_id, limit=6)
        if profile
        else []
    )
    trend_views = (
        build_patient_trend_views(
            clinical_db,
            profile.patient_ref_id,
            metrics=[
                ("tap_count", "Finger-Tapping Count (20s)"),
                ("fatigue_score", "Daily Fatigue Rating (1–5)"),
            ],
        )
        if profile
        else []
    )
    shared_notes = (
        list_clinical_notes(clinical_db, profile.patient_ref_id, shared_only=True, limit=8)
        if profile
        else []
    )
    due_reminders = (
        get_due_reminders_for_patient(clinical_db, profile.patient_ref_id) if profile else []
    )
    adherence_summary = (
        compute_adherence_summary(clinical_db, profile.patient_ref_id) if profile else None
    )
    care_messages = list_care_messages(clinical_db, profile.patient_ref_id) if profile else []
    unread_notifications = list_unread_notifications(clinical_db, patient_user.id)
    retain_raw_audio = (
        has_patient_self_consent(
            clinical_db, profile.patient_ref_id, ConsentScope.RETAIN_RAW_AUDIO
        )
        if profile
        else False
    )
    audit_logs = (
        list(
            clinical_db.scalars(
                select(AuditLog)
                .where(
                    (AuditLog.actor_user_id == patient_user.id)
                    | (AuditLog.resource_id == profile.patient_ref_id)
                )
                .order_by(desc(AuditLog.created_at))
                .limit(12)
            )
        )
        if profile
        else []
    )

    return templates.TemplateResponse(
        request=request,
        name="patient_portal.html",
        context={
            "current_user": patient_user,
            "profile": profile,
            "pii": pii,
            "latest_stage": latest_stage,
            "doctor_name": doctor_name,
            "caregivers": caregivers,
            "assignments": assignments,
            "recent_sessions": recent_sessions,
            "trend_views": trend_views,
            "shared_notes": shared_notes,
            "due_reminders": due_reminders,
            "adherence_summary": adherence_summary,
            "care_messages": care_messages,
            "unread_notifications": unread_notifications,
            "retain_raw_audio": retain_raw_audio,
            "module_labels": MODULE_LABELS,
            "scope_labels": CONSENT_SCOPE_LABELS,
            "audit_logs": audit_logs,
        },
    )


@router.post("/patient/audio-privacy")
def patient_update_audio_privacy(
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    patient_ref_id: Annotated[str, Form()],
    enabled: Annotated[str, Form()],
) -> RedirectResponse:
    patient_user = require_role(current_user, {UserRole.PATIENT})
    set_patient_raw_audio_consent(
        clinical_db,
        patient_user=patient_user,
        patient_ref_id=patient_ref_id,
        enabled=enabled.lower() == "true",
    )
    return RedirectResponse(url="/patient", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/patient/consents")
def patient_update_consent(
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    patient_ref_id: Annotated[str, Form()],
    caregiver_user_id: Annotated[str, Form()],
    scope: Annotated[str, Form()],
    enabled: Annotated[str, Form()],
) -> RedirectResponse:
    patient_user = require_role(current_user, {UserRole.PATIENT})
    set_caregiver_consent(
        clinical_db,
        actor=patient_user,
        patient_ref_id=patient_ref_id,
        caregiver_user_id=caregiver_user_id,
        scope=scope,
        enabled=enabled.lower() == "true",
    )
    return RedirectResponse(url="/patient", status_code=status.HTTP_303_SEE_OTHER)


# ---------------------------------------------------------------------------
# CAREGIVER PORTAL
# ---------------------------------------------------------------------------


@router.get("/caregiver", response_class=HTMLResponse)
def caregiver_portal(
    request: Request,
    current_user: OptionalUser,
    clinical_db: ClinicalDB,
    pii_db: PiiDB,
) -> HTMLResponse:
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    caregiver = require_role(current_user, {UserRole.CAREGIVER})

    patient_refs = list_caregiver_patient_refs(clinical_db, caregiver.id)
    linked_patients: list[dict] = []
    for ref_id in patient_refs:
        pii = pii_db.get(PatientPII, ref_id)
        active_scopes = get_active_consents(clinical_db, ref_id, caregiver.id)
        can_view_stage = has_consent(clinical_db, ref_id, caregiver.id, ConsentScope.VIEW_STAGE)
        can_view_progress = has_consent(
            clinical_db, ref_id, caregiver.id, ConsentScope.VIEW_PROGRESS
        )
        can_assist = has_consent(
            clinical_db, ref_id, caregiver.id, ConsentScope.ASSIST_ASSESSMENTS
        )
        can_view_meds = has_consent(
            clinical_db, ref_id, caregiver.id, ConsentScope.VIEW_MED_REMINDERS
        )
        can_message = has_consent(
            clinical_db, ref_id, caregiver.id, ConsentScope.MESSAGE_DOCTOR
        )
        latest_stage = get_latest_stage(clinical_db, ref_id) if can_view_stage else None
        assignments = list_patient_assignments(clinical_db, ref_id) if can_assist else []
        due_reminders = get_due_reminders_for_patient(clinical_db, ref_id) if can_view_meds else []
        care_messages = list_care_messages(clinical_db, ref_id) if can_message else []
        trend_views = (
            build_patient_trend_views(
                clinical_db,
                ref_id,
                metrics=[("tap_count", "Finger-Tapping Count (20s)")],
            )
            if can_view_progress
            else []
        )
        shared_notes = (
            list_clinical_notes(clinical_db, ref_id, shared_only=True, limit=6)
            if can_view_progress
            else []
        )
        linked_patients.append(
            {
                "patient_ref_id": ref_id,
                "patient_label": pii.full_name if pii else f"Patient {ref_id[:8]}",
                "doctor_name": _get_assigned_doctor_name(clinical_db, ref_id),
                "active_scopes": active_scopes,
                "can_view_stage": can_view_stage,
                "can_view_progress": can_view_progress,
                "can_assist_assessments": can_assist,
                "can_view_meds": can_view_meds,
                "can_message": can_message,
                "latest_stage": latest_stage,
                "assignments": assignments,
                "due_reminders": due_reminders,
                "care_messages": care_messages,
                "trend_views": trend_views,
                "shared_notes": shared_notes,
            }
        )

    return templates.TemplateResponse(
        request=request,
        name="caregiver_portal.html",
        context={
            "current_user": caregiver,
            "linked_patients": linked_patients,
            "unread_notifications": list_unread_notifications(clinical_db, caregiver.id),
            "module_labels": MODULE_LABELS,
            "scope_labels": CONSENT_SCOPE_LABELS,
        },
    )
