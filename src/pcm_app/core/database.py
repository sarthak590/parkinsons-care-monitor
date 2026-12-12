"""Dual-SQLite database setup for Privacy-by-Design PII separation.

We intentionally maintain TWO separate SQLite files:
1. `patient_pii.db`  -> Direct personal identifiers (name, DOB, email, phone).
2. `clinical.db`     -> Accounts, disease stages, consents, measurements, and audit logs,
                        keyed ONLY by an opaque UUID (`patient_ref_id`).

Future AI agents and ML scripts will only connect to `clinical.db`, never `patient_pii.db`.
"""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class PiiBase(DeclarativeBase):
    """Base class for tables stored exclusively in `patient_pii.db`."""


class ClinicalBase(DeclarativeBase):
    """Base class for tables stored exclusively in `clinical.db`."""


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create the parent folder (e.g., `data/`) for file-backed SQLite URLs."""
    prefix = "sqlite:///"
    if database_url.startswith(prefix) and ":memory:" not in database_url:
        raw_path = database_url[len(prefix) :]
        Path(raw_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


class DatabaseManager:
    """Holds separate SQLAlchemy engines and session factories for PII and clinical DBs."""

    def __init__(self, pii_database_url: str, clinical_database_url: str) -> None:
        self.pii_database_url = pii_database_url
        self.clinical_database_url = clinical_database_url

        connect_args = {"check_same_thread": False}
        self.pii_engine: Engine = create_engine(
            pii_database_url,
            connect_args=connect_args,
            future=True,
        )
        self.clinical_engine: Engine = create_engine(
            clinical_database_url,
            connect_args=connect_args,
            future=True,
        )

        self.PiiSessionLocal = sessionmaker(
            bind=self.pii_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        self.ClinicalSessionLocal = sessionmaker(
            bind=self.clinical_engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    def init_tables(self) -> None:
        """Ensure data folders exist and create tables in each isolated database."""
        _ensure_sqlite_parent_dir(self.pii_database_url)
        _ensure_sqlite_parent_dir(self.clinical_database_url)

        # Import models here so SQLAlchemy registers every table on its Base.
        from pcm_app.core import models  # noqa: F401

        PiiBase.metadata.create_all(bind=self.pii_engine)
        ClinicalBase.metadata.create_all(bind=self.clinical_engine)

    def get_clinical_session(self) -> Generator[Session, None, None]:
        db = self.ClinicalSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def get_pii_session(self) -> Generator[Session, None, None]:
        db = self.PiiSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def dispose(self) -> None:
        self.pii_engine.dispose()
        self.clinical_engine.dispose()
