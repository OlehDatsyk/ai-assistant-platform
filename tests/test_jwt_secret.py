"""The JWT signing key is never empty or a published placeholder."""
from __future__ import annotations

import jwt
import pytest
from fastapi import HTTPException

import auth
from config import settings


@pytest.fixture
def secret_file(tmp_path, monkeypatch):
    path = tmp_path / ".jwt_secret"
    monkeypatch.setattr(auth, "_GENERATED_SECRET_FILE", path)
    monkeypatch.setattr(auth, "_jwt_secret", None)
    return path


def test_configured_secret_is_used(secret_file, monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret_key", "a-real-secret-that-is-long-enough-0123456789")

    assert auth.jwt_secret() == "a-real-secret-that-is-long-enough-0123456789"
    assert not secret_file.exists()


@pytest.mark.parametrize("placeholder", ["", "insecure-jwt-key", "change-this-too-please"])
def test_placeholder_secret_is_replaced_by_a_generated_one(secret_file, monkeypatch, placeholder):
    monkeypatch.setattr(settings, "jwt_secret_key", placeholder)

    secret = auth.jwt_secret()

    assert secret not in {"", "insecure-jwt-key", "change-this-too-please"}
    assert len(secret) >= 32
    assert secret_file.read_text(encoding="utf-8") == secret


def test_generated_secret_survives_a_restart(secret_file, monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret_key", "")
    first = auth.jwt_secret()

    monkeypatch.setattr(auth, "_jwt_secret", None)  # as in a new process

    assert auth.jwt_secret() == first


def test_token_forged_with_the_public_default_is_rejected(secret_file, monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret_key", "insecure-jwt-key")
    forged = jwt.encode({"sub": "someone-else"}, "insecure-jwt-key", algorithm="HS256")

    with pytest.raises(HTTPException) as excinfo:
        auth.decode_token(forged)
    assert excinfo.value.status_code == 401


async def test_login_works_with_the_env_example_empty_secret(client, secret_file, monkeypatch):
    monkeypatch.setattr(settings, "jwt_secret_key", "")
    await client.post(
        "/api/auth/register", json={"email": "empty@example.com", "password": "password123"}
    )

    login = await client.post(
        "/api/auth/login", json={"email": "empty@example.com", "password": "password123"}
    )
    assert login.status_code == 200
    token = login.json()["access_token"]

    me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "empty@example.com"
