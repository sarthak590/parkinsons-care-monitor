"""Consent-scoped Doctor-Patient-Caregiver messaging and in-app notifications.

Strict Access Rules:
- Assigned Doctor -> can read thread & send `doctor_instruction` (notifies Patient +
  consented Caregivers).
- Patient -> can read thread & send `patient_update` (notifies Assigned Doctor).
- Caregiver -> can read thread & send `caregiver_observation` ONLY when active
  `message_doctor` consent is granted (notifies Assigned Doctor + Patient).
"""

from dataclasses import dataclass

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    CareMessage,
    CareTeamLink,
    ConsentScope,
    Notification,
    PatientProfile,
    User,
    UserRole,
)
from pcm_app.core.permissions import (
    has_consent,
    is_assigned_doctor,
    is_patient_owner,
)
from pcm_app.core.security import write_audit_log


@dataclass
class CareMessageView:
    message: CareMessage
    sender_name: str


def _can_access_care_thread(clinical_db: Session, actor: User, patient_ref_id: str) -> bool:
    if actor.role == UserRole.DOCTOR:
        return is_assigned_doctor(clinical_db, actor.id, patient_ref_id)
    if actor.role == UserRole.PATIENT:
        return is_patient_owner(clinical_db, actor.id, patient_ref_id)
    if actor.role == UserRole.CAREGIVER:
        return has_consent(clinical_db, patient_ref_id, actor.id, ConsentScope.MESSAGE_DOCTOR)
    return False


def send_care_message(
    clinical_db: Session,
    *,
    actor: User,
    patient_ref_id: str,
    body: str,
) -> CareMessage:
    """Append a care-team message and dispatch in-app notifications to permitted recipients."""
    if not _can_access_care_thread(clinical_db, actor, patient_ref_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to send messages for this patient.",
        )

    cleaned = body.strip()
    if not cleaned:
        raise ValueError("Message body cannot be empty.")

    if actor.role == UserRole.DOCTOR:
        msg_type = "doctor_instruction"
    elif actor.role == UserRole.CAREGIVER:
        msg_type = "caregiver_observation"
    else:
        msg_type = "patient_update"

    message = CareMessage(
        patient_ref_id=patient_ref_id,
        sender_user_id=actor.id,
        sender_role=actor.role,
        message_type=msg_type,
        body=cleaned[:2000],
    )
    clinical_db.add(message)
    clinical_db.flush()

    # Determine authorized notification recipients
    recipients: set[str] = set()
    profile = clinical_db.get(PatientProfile, patient_ref_id)
    if profile and profile.user_id and profile.user_id != actor.id:
        recipients.add(profile.user_id)

    doc_ids = list(
        clinical_db.scalars(
            select(CareTeamLink.member_user_id).where(
                CareTeamLink.patient_ref_id == patient_ref_id,
                CareTeamLink.relationship_role == UserRole.DOCTOR,
                CareTeamLink.is_active.is_(True),
            )
        )
    )
    for doc_id in doc_ids:
        if doc_id != actor.id:
            recipients.add(doc_id)

    # Notify caregivers ONLY if they currently hold `message_doctor` consent
    cg_ids = list(
        clinical_db.scalars(
            select(CareTeamLink.member_user_id).where(
                CareTeamLink.patient_ref_id == patient_ref_id,
                CareTeamLink.relationship_role == UserRole.CAREGIVER,
                CareTeamLink.is_active.is_(True),
            )
        )
    )
    for cg_id in cg_ids:
        if cg_id != actor.id and has_consent(
            clinical_db, patient_ref_id, cg_id, ConsentScope.MESSAGE_DOCTOR
        ):
            recipients.add(cg_id)

    title_map = {
        "doctor_instruction": f"New instruction from {actor.display_name}",
        "caregiver_observation": f"New caregiver observation from {actor.display_name}",
        "patient_update": f"New update from {actor.display_name}",
    }
    snippet = cleaned[:140] + ("..." if len(cleaned) > 140 else "")
    for recipient_id in recipients:
        clinical_db.add(
            Notification(
                recipient_user_id=recipient_id,
                patient_ref_id=patient_ref_id,
                category=msg_type,
                title=title_map[msg_type],
                body=snippet,
                is_read=False,
            )
        )

    clinical_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=actor.id,
        actor_role=actor.role,
        action="care_message_sent",
        resource_type="care_message",
        resource_id=patient_ref_id,
        detail=f"Sent {msg_type}; notified {len(recipients)} care-team recipient(s).",
    )
    return message


def list_care_messages(
    clinical_db: Session,
    patient_ref_id: str,
    *,
    limit: int = 20,
) -> list[CareMessageView]:
    rows = list(
        clinical_db.scalars(
            select(CareMessage)
            .where(CareMessage.patient_ref_id == patient_ref_id)
            .order_by(desc(CareMessage.created_at), desc(CareMessage.id))
            .limit(limit)
        )
    )
    views: list[CareMessageView] = []
    for row in rows:
        sender = clinical_db.get(User, row.sender_user_id)
        views.append(
            CareMessageView(
                message=row,
                sender_name=sender.display_name if sender else row.sender_role,
            )
        )
    return views


def list_unread_notifications(
    clinical_db: Session,
    user_id: str,
    *,
    limit: int = 10,
) -> list[Notification]:
    user = clinical_db.get(User, user_id)
    rows = list(
        clinical_db.scalars(
            select(Notification)
            .where(
                Notification.recipient_user_id == user_id,
                Notification.is_read.is_(False),
            )
            .order_by(desc(Notification.created_at))
            .limit(limit * 2)
        )
    )
    if user is not None and user.role == UserRole.CAREGIVER:
        filtered: list[Notification] = []
        for notif in rows:
            if notif.category in {
                "doctor_instruction",
                "patient_update",
                "caregiver_observation",
            } and not has_consent(
                clinical_db, notif.patient_ref_id, user_id, ConsentScope.MESSAGE_DOCTOR
            ):
                continue
            filtered.append(notif)
            if len(filtered) >= limit:
                break
        return filtered
    return rows[:limit]


def mark_notification_read(
    clinical_db: Session,
    *,
    actor: User,
    notification_id: str,
) -> Notification:
    notif = clinical_db.get(Notification, notification_id)
    if notif is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found.",
        )
    if notif.recipient_user_id != actor.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only mark your own notifications as read.",
        )
    notif.is_read = True
    clinical_db.commit()
    return notif
