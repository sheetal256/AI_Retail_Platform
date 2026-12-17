"""Local PBKDF2 authentication and SQLite session management."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database import LocalDatabase

SESSION_COOKIE_NAME = "retail_session"
DEMO_EMAIL = "manager@retailai.local"
DEMO_PASSWORD = "RetailDemo#2026"
SESSION_TTL_HOURS = 24


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte hex salt."""
    chosen_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        chosen_salt.encode("utf-8"),
        120_000,
    ).hex()
    return f"pbkdf2_sha256${chosen_salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt, expected = stored_hash.split("$", 2)
    except ValueError:
        return False
    if scheme != "pbkdf2_sha256":
        return False
    candidate = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate, stored_hash)


def ensure_demo_user(db: LocalDatabase) -> None:
    """Seed one clearly documented local demo manager account on first run."""
    if db.count_users() == 0:
        db.create_user(
            email=DEMO_EMAIL,
            full_name="Store Manager (Demo)",
            role="Store Manager",
            password_hash=hash_password(DEMO_PASSWORD),
        )


def authenticate_user(db: LocalDatabase, email: str, password: str) -> dict[str, Any] | None:
    user = db.get_user_by_email(email)
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return {
        "id": user["id"],
        "email": user["email"],
        "full_name": user["full_name"],
        "role": user["role"],
    }


def issue_session(db: LocalDatabase, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)).isoformat()
    db.create_session(token=token, user_id=user_id, expires_at=expires)
    return token
