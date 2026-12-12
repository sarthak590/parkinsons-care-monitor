"""Synthetic local development accounts for testing roles safely.

These accounts contain ONLY synthetic placeholder data and are seeded only when
the local development `users` table is empty.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from pcm_app.core.models import (
    CareTeamLink,
    ConsentGrant,
    ConsentScope,
    DiseaseStageRecord,
    PatientPII,
    PatientProfile,
    User,
    UserRole,
)
from pcm_app.core.security import hash_password, write_audit_log

DEMO_ACCOUNTS = [
    ("dr.sharma", "doctor1234", "Dr. A. Sharma (Demo Doctor)", UserRole.DOCTOR),
    ("patient.alex", "patient1234", "Alex M. (Demo Patient)", UserRole.PATIENT),
    ("caregiver.sam", "caregiver1234", "Sam M. (Demo Caregiver)", UserRole.CAREGIVER),
]


def seed_demo_accounts(clinical_db: Session, pii_db: Session) -> bool:
    """Populate 3 synthetic demo accounts if the database has no users yet.

    Returns True if demo data was created, False if users already existed.
    """
    existing = clinical_db.scalar(select(User.id).limit(1))
    if existing is not None:
        return False

    doctor = User(
        username="dr.sharma",
        display_name="Dr. A. Sharma (Demo Doctor)",
        role=UserRole.DOCTOR,
        password_hash=hash_password("doctor1234"),
    )
    patient_user = User(
        username="patient.alex",
        display_name="Alex M. (Demo Patient)",
        role=UserRole.PATIENT,
        password_hash=hash_password("patient1234"),
    )
    caregiver = User(
        username="caregiver.sam",
        display_name="Sam M. (Demo Caregiver)",
        role=UserRole.CAREGIVER,
        password_hash=hash_password("caregiver1234"),
    )
    clinical_db.add_all([doctor, patient_user, caregiver])
    clinical_db.flush()

    profile = PatientProfile(
        user_id=patient_user.id,
        medical_history_summary=(
            "Synthetic demo profile for technical testing only. Not a real patient."
        ),
        created_by_doctor_id=doctor.id,
    )
    clinical_db.add(profile)
    clinical_db.flush()

    # Direct PII lives ONLY in the isolated `patient_pii.db` file.
    pii_row = PatientPII(
        patient_ref_id=profile.patient_ref_id,
        full_name="Alex Mercer (Synthetic Demo)",
        date_of_birth="1961-04-12",
        email="alex.demo@example.invalid",
        phone="555-0100",
        emergency_contact="Sam Mercer (555-0101)",
    )
    pii_db.add(pii_row)

    clinical_db.add_all(
        [
            CareTeamLink(
                patient_ref_id=profile.patient_ref_id,
                member_user_id=doctor.id,
                relationship_role=UserRole.DOCTOR,
            ),
            CareTeamLink(
                patient_ref_id=profile.patient_ref_id,
                member_user_id=caregiver.id,
                relationship_role=UserRole.CAREGIVER,
            ),
            DiseaseStageRecord(
                patient_ref_id=profile.patient_ref_id,
                staging_system="hoehn_and_yahr",
                stage_value="Stage 2 (Demo Placeholder)",
                clinical_notes="Synthetic demo stage record for technical UI testing.",
                recorded_by_doctor_id=doctor.id,
            ),
            ConsentGrant(
                patient_ref_id=profile.patient_ref_id,
                grantee_user_id=caregiver.id,
                scope=ConsentScope.VIEW_PROGRESS,
                granted_by_user_id=patient_user.id,
            ),
            ConsentGrant(
                patient_ref_id=profile.patient_ref_id,
                grantee_user_id=caregiver.id,
                scope=ConsentScope.VIEW_MED_REMINDERS,
                granted_by_user_id=patient_user.id,
            ),
        ]
    )

    clinical_db.commit()
    pii_db.commit()

    write_audit_log(
        clinical_db,
        actor_user_id=doctor.id,
        actor_role="system_seed",
        action="seed_demo_accounts",
        resource_type="patient_profile",
        resource_id=profile.patient_ref_id,
        detail="Initialized synthetic demo doctor, patient, and caregiver accounts.",
    )
    return True
