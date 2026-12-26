"""
auth.py
Password hashing, JWT issuance/verification, and FastAPI auth dependencies.
"""
from __future__ import annotations

import os
import secrets
import time
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config import DATA_DIR, settings
from database import get_db
from logging_config import get_logger
from models import User

logger = get_logger(__name__)
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


# Values that must never sign tokens: empty (what .env.example ships) and
# published placeholders, which would let anyone forge a token for any user.
_PLACEHOLDER_SECRETS = {"", "insecure-jwt-key", "change-this-too-please"}
_GENERATED_SECRET_FILE = DATA_DIR / ".jwt_secret"
_jwt_secret: str | None = None


def _load_or_create_generated_secret() -> str:
    """Return the random secret kept in DATA_DIR, creating it on first use.

    Stored on disk so every worker process on this host signs with the same
    key and logins survive restarts. O_EXCL makes exactly one process create it.
    """
    try:
        fd = os.open(_GENERATED_SECRET_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        for _ in range(100):  # another worker may still be writing it
            secret = _GENERATED_SECRET_FILE.read_text(encoding="utf-8").strip()
            if secret:
                return secret
            time.sleep(0.05)
        raise RuntimeError(f"{_GENERATED_SECRET_FILE} is empty; delete it and restart.") from None
    secret = secrets.token_urlsafe(48)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(secret)
    return secret


def jwt_secret() -> str:
    """The key that signs and verifies access tokens."""
    global _jwt_secret
    if _jwt_secret is None:
        configured = settings.jwt_secret_key.strip()
        if configured not in _PLACEHOLDER_SECRETS:
            _jwt_secret = configured
        else:
            _jwt_secret = _load_or_create_generated_secret()
            logger.warning(
                "JWT_SECRET_KEY is not set (or is a published placeholder); signing tokens with a "
                "random secret stored in %s. Set JWT_SECRET_KEY to a long random value, "
                "especially if the app runs on more than one host.",
                _GENERATED_SECRET_FILE,
            )
    return _jwt_secret


def create_access_token(subject: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {"sub": subject, "exp": expire, "iat": datetime.now(timezone.utc)}
    return jwt.encode(payload, jwt_secret(), algorithm=settings.jwt_algorithm)


def decode_token(token: str) -> str:
    try:
        payload = jwt.decode(token, jwt_secret(), algorithms=[settings.jwt_algorithm])
        return payload["sub"]
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token") from exc


async def get_current_user(
    token: str | None = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    user_id = decode_token(token)
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found or inactive")
    return user


async def get_optional_user(
    token: str | None = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User | None:
    if not token:
        return None
    try:
        return await get_current_user(token, db)
    except HTTPException:
        return None
