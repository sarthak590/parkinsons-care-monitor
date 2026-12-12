"""Password hashing, server-side sessions, and append-only audit logging.

Uses only Python's standard library (`hashlib.scrypt`, `hmac`, `secrets`) so
there are zero paid dependencies or C-extension install hurdles.
"""

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from pcm_app.core.models import AuditLog, User, UserSession, utc_now

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def _as_utc(dt: datetime) -> datetime:
    """Normalize SQLite naive datetimes back to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def hash_password(plain_password: str) -> str:
    """Hash a password with scrypt and a fresh random 16-byte salt."""
    if len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        plain_password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    try:
        algo, n_str, r_str, p_str, salt_hex, expected_hex = stored_hash.split("$")
        if algo != "scrypt":
            return False
        derived = hashlib.scrypt(
            plain_password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=SCRYPT_DKLEN,
        )
        return hmac.compare_digest(derived.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_session(db: Session, user: User, ttl_hours: int = 12) -> str:
    """Create a server-side login session and return the opaque cookie token."""
    raw_token = secrets.token_urlsafe(32)
    now = utc_now()
    session_row = UserSession(
        token_hash=_hash_token(raw_token),
        user_id=user.id,
        created_at=now,
        expires_at=now + timedelta(hours=ttl_hours),
    )
    db.add(session_row)
    db.commit()
    return raw_token


def get_user_by_session_token(db: Session, raw_token: str | None) -> User | None:
    """Resolve an active, unexpired session token into its active User."""
    if not raw_token:
        return None
    token_hash = _hash_token(raw_token)
    session_row = db.scalar(select(UserSession).where(UserSession.token_hash == token_hash))
    if session_row is None or session_row.revoked_at is not None:
        return None
    if _as_utc(session_row.expires_at) <= utc_now():
        return None
    user = db.get(User, session_row.user_id)
    if user is None or not user.is_active:
        return None
    return user


def revoke_session(db: Session, raw_token: str | None) -> bool:
    """Revoke a session on the server so its cookie can never be reused."""
    if not raw_token:
        return False
    token_hash = _hash_token(raw_token)
    session_row = db.scalar(select(UserSession).where(UserSession.token_hash == token_hash))
    if session_row is None or session_row.revoked_at is not None:
        return False
    session_row.revoked_at = utc_now()
    db.commit()
    return True


def authenticate_user(db: Session, username: str, password: str) -> User | None:
    """Look up a user by username and verify their password."""
    normalized = username.strip().lower()
    user = db.scalar(select(User).where(User.username == normalized))
    if user is None or not user.is_active:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user


def write_audit_log(
    db: Session,
    *,
    actor_user_id: str | None,
    actor_role: str,
    action: str,
    resource_type: str,
    resource_id: str = "",
    detail: str = "",
) -> AuditLog:
    """Append an immutable audit log entry to `clinical.db`."""
    entry = AuditLog(
        actor_user_id=actor_user_id,
        actor_role=actor_role,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        detail=detail,
    )
    db.add(entry)
    db.commit()
    return entry
