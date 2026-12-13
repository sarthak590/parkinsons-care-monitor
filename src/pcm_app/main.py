"""FastAPI entrypoint serving accessible HTML portals, auth, and JSON APIs."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.orm import Session

from pcm_app import __version__
from pcm_app.assessments.routes import router as assessments_router
from pcm_app.assessments.service import purge_expired_raw_media
from pcm_app.clinical.planner import ensure_default_draft_protocol
from pcm_app.clinical.routes import router as portals_router
from pcm_app.config import Settings, get_settings
from pcm_app.coordination.routes import router as coordination_router
from pcm_app.core.database import DatabaseManager
from pcm_app.core.models import User, UserRole
from pcm_app.core.security import (
    authenticate_user,
    create_session,
    get_user_by_session_token,
    revoke_session,
    write_audit_log,
)
from pcm_app.core.seed import DEMO_ACCOUNTS, seed_demo_accounts

PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    database_engine: str


class ClinicalBoundariesResponse(BaseModel):
    intended_use: str
    diagnostic_capability: bool
    autonomous_prescription_capability: bool
    requires_clinician_rule_approval: bool
    ai_outputs_separated_from_clinical_notes: bool
    pii_physically_isolated: bool
    llm_provider: str


class CurrentUserResponse(BaseModel):
    id: str
    username: str
    display_name: str
    role: str


ROLES = [
    {
        "title": "Doctor Portal",
        "description": (
            "Manage patient accounts, record Parkinson's disease stage, review longitudinal "
            "assessment trends, and link caregivers."
        ),
        "milestone": "Active (Milestone 1)",
    },
    {
        "title": "Patient App",
        "description": (
            "View your care profile, grant or revoke caregiver consents anytime, and "
            "complete stage-aware consumer-device assessments."
        ),
        "milestone": "Active (Milestone 1)",
    },
    {
        "title": "Caregiver Portal",
        "description": (
            "View only patient-permitted information, assist with assessments where "
            "consented, and coordinate care."
        ),
        "milestone": "Active (Milestone 1)",
    },
]

ROLE_HOME_PATH = {
    UserRole.DOCTOR: "/doctor",
    UserRole.PATIENT: "/patient",
    UserRole.CAREGIVER: "/caregiver",
}


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or get_settings()
    db_manager = DatabaseManager(
        pii_database_url=settings.pii_database_url,
        clinical_database_url=settings.clinical_database_url,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        db_manager.init_tables()
        with db_manager.ClinicalSessionLocal() as clin_db:
            if settings.app_env == "development" and settings.seed_demo_data:
                with db_manager.PiiSessionLocal() as pii_db:
                    seed_demo_accounts(clin_db, pii_db)
                ensure_default_draft_protocol(clin_db)
            purge_expired_raw_media(clin_db)
        yield
        db_manager.dispose()

    app = FastAPI(
        title="Parkinson's Care & Monitoring",
        version=__version__,
        description=(
            "100% Python monitoring, assessment workflow organisation, and care coordination "
            "application. Not intended for diagnosis or autonomous clinical decision-making."
        ),
        lifespan=lifespan,
    )
    app.state.db_manager = db_manager
    app.state.settings = settings

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    templates = Jinja2Templates(directory=TEMPLATES_DIR)
    app.include_router(portals_router)
    app.include_router(assessments_router)
    app.include_router(coordination_router)

    def get_clinical_db() -> Session:
        yield from db_manager.get_clinical_session()

    ClinicalDB = Annotated[Session, Depends(get_clinical_db)]

    def get_optional_user(
        request: Request,
        clinical_db: ClinicalDB,
    ) -> User | None:
        raw_token = request.cookies.get(settings.session_cookie_name)
        return get_user_by_session_token(clinical_db, raw_token)

    OptionalUser = Annotated[User | None, Depends(get_optional_user)]

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    def home_page(
        request: Request,
        current_user: OptionalUser,
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "app_version": __version__,
                "roles": ROLES,
                "llm_provider": settings.llm_provider,
                "current_user": current_user,
            },
        )

    @app.get("/login", response_class=HTMLResponse, tags=["auth"])
    def login_page(
        request: Request,
        current_user: OptionalUser,
    ) -> HTMLResponse:
        if current_user is not None:
            return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={
                "current_user": None,
                "error_message": None,
                "show_demo_accounts": settings.app_env == "development" and settings.seed_demo_data,
                "demo_accounts": DEMO_ACCOUNTS,
            },
        )

    @app.post("/login", response_class=HTMLResponse, tags=["auth"])
    def login_submit(
        request: Request,
        username: Annotated[str, Form()],
        password: Annotated[str, Form()],
        clinical_db: ClinicalDB,
    ) -> HTMLResponse:
        user = authenticate_user(clinical_db, username, password)
        if user is None:
            write_audit_log(
                clinical_db,
                actor_user_id=None,
                actor_role="anonymous",
                action="login_failed",
                resource_type="auth_session",
                resource_id=username.strip().lower(),
                detail="Invalid username or password.",
            )
            return templates.TemplateResponse(
                request=request,
                name="login.html",
                status_code=status.HTTP_401_UNAUTHORIZED,
                context={
                    "current_user": None,
                    "error_message": "Invalid username or password. Please try again.",
                    "show_demo_accounts": (
                        settings.app_env == "development" and settings.seed_demo_data
                    ),
                    "demo_accounts": DEMO_ACCOUNTS,
                },
            )

        raw_token = create_session(clinical_db, user, ttl_hours=settings.session_ttl_hours)
        write_audit_log(
            clinical_db,
            actor_user_id=user.id,
            actor_role=user.role,
            action="login_success",
            resource_type="auth_session",
            resource_id=user.username,
            detail="Signed in via password session.",
        )

        target_url = ROLE_HOME_PATH.get(UserRole(user.role), "/dashboard")
        response = RedirectResponse(url=target_url, status_code=status.HTTP_303_SEE_OTHER)
        response.set_cookie(
            key=settings.session_cookie_name,
            value=raw_token,
            httponly=True,
            samesite="lax",
            max_age=settings.session_ttl_hours * 3600,
        )
        return response

    @app.post("/logout", tags=["auth"])
    def logout_submit(
        request: Request,
        clinical_db: ClinicalDB,
    ) -> RedirectResponse:
        raw_token = request.cookies.get(settings.session_cookie_name)
        user = get_user_by_session_token(clinical_db, raw_token)
        revoke_session(clinical_db, raw_token)
        if user is not None:
            write_audit_log(
                clinical_db,
                actor_user_id=user.id,
                actor_role=user.role,
                action="logout",
                resource_type="auth_session",
                resource_id=user.username,
                detail="Signed out and revoked server session.",
            )
        response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        response.delete_cookie(key=settings.session_cookie_name)
        return response

    @app.get("/dashboard", tags=["ui"])
    def dashboard_redirect(current_user: OptionalUser) -> RedirectResponse:
        if current_user is None:
            return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        target_url = ROLE_HOME_PATH.get(UserRole(current_user.role), "/login")
        return RedirectResponse(url=target_url, status_code=status.HTTP_303_SEE_OTHER)

    @app.get("/api/v1/auth/me", response_model=CurrentUserResponse, tags=["auth"])
    def current_user_api(
        current_user: OptionalUser,
    ) -> CurrentUserResponse:
        if current_user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return CurrentUserResponse(
            id=current_user.id,
            username=current_user.username,
            display_name=current_user.display_name,
            role=current_user.role,
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=settings.app_name,
            version=__version__,
            environment=settings.app_env,
            database_engine="sqlite",
        )

    @app.get(
        "/api/v1/system/boundaries",
        response_model=ClinicalBoundariesResponse,
        tags=["system"],
    )
    def system_boundaries() -> ClinicalBoundariesResponse:
        return ClinicalBoundariesResponse(
            intended_use="Longitudinal monitoring and care coordination only.",
            diagnostic_capability=False,
            autonomous_prescription_capability=False,
            requires_clinician_rule_approval=True,
            ai_outputs_separated_from_clinical_notes=True,
            pii_physically_isolated=True,
            llm_provider=settings.llm_provider,
        )

    return app


app = create_app()
