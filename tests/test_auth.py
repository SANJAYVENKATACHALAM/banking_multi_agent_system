import sqlite3
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from pydantic import SecretStr
from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core import security
from app.database.connection import Base, get_db
from app.main import app
from app.models.banking import User

TEST_JWT_SECRET = "test-only-signing-key-never-use-in-production"
TEST_PASSWORD = "Strong-test-password-2026!"


@pytest.fixture
def auth_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, Engine]]:
    test_engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def enable_foreign_keys(
        dbapi_connection: sqlite3.Connection,
        _: object,
    ) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(test_engine)

    def override_get_db() -> Iterator[Session]:
        with Session(test_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(
        security,
        "settings",
        SimpleNamespace(jwt_secret_key=SecretStr(TEST_JWT_SECRET)),
    )

    try:
        with TestClient(app) as client:
            yield client, test_engine
    finally:
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def register_user(client: TestClient, email: str = "user@example.com") -> dict[str, object]:
    response = client.post(
        "/auth/register",
        json={
            "full_name": "Test User",
            "email": email,
            "password": TEST_PASSWORD,
        },
    )
    assert response.status_code == 201
    return response.json()


def test_registration_hashes_password_and_omits_hash_from_response(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = auth_environment

    response_body = register_user(client)

    assert "hashed_password" not in response_body
    assert "password" not in response_body
    assert TEST_PASSWORD not in str(response_body)

    with Session(test_engine) as db:
        user = db.scalar(select(User).where(User.email == "user@example.com"))

    assert user is not None
    assert user.hashed_password != TEST_PASSWORD
    assert security.verify_password(TEST_PASSWORD, user.hashed_password)


def test_registration_normalizes_email_and_rejects_duplicate(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = auth_environment
    register_user(client, "User@Example.com")

    response = client.post(
        "/auth/register",
        json={
            "full_name": "Second User",
            "email": "user@example.com",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 409
    assert response.json() == {"detail": "Email is already registered."}


def test_short_password_is_rejected_without_echoing_input(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = auth_environment
    short_password = "Abc123!"
    response = client.post(
        "/auth/register",
        json={
            "full_name": "Test User",
            "email": "user@example.com",
            "password": short_password,
        },
    )

    assert response.status_code == 422
    assert short_password not in response.text


def test_login_issues_short_lived_bearer_token_and_me_returns_safe_user(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = auth_environment
    register_user(client)

    login_response = client.post(
        "/auth/login",
        json={"email": "USER@example.com", "password": TEST_PASSWORD},
    )

    assert login_response.status_code == 200
    token_response = login_response.json()
    assert set(token_response) == {"access_token", "token_type", "expires_in"}
    assert token_response["token_type"] == "bearer"
    assert token_response["expires_in"] == 900

    claims = jwt.decode(
        token_response["access_token"],
        TEST_JWT_SECRET,
        algorithms=[security.JWT_ALGORITHM],
        audience=security.JWT_AUDIENCE,
        issuer=security.JWT_ISSUER,
    )
    assert claims["token_type"] == "access"
    assert claims["exp"] - claims["iat"] == 900

    current_user_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token_response['access_token']}"},
    )

    assert current_user_response.status_code == 200
    assert current_user_response.json()["email"] == "user@example.com"
    assert "hashed_password" not in current_user_response.json()


def test_invalid_credentials_have_generic_response(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = auth_environment
    register_user(client)

    wrong_password = client.post(
        "/auth/login",
        json={"email": "user@example.com", "password": "Wrong-password-2026!"},
    )
    unknown_email = client.post(
        "/auth/login",
        json={"email": "missing@example.com", "password": TEST_PASSWORD},
    )

    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json() == unknown_email.json()


def test_missing_bearer_token_is_rejected(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = auth_environment

    response = client.get("/auth/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_invalid_signature_and_expired_tokens_are_rejected(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = auth_environment
    register_user(client)
    login_response = client.post(
        "/auth/login",
        json={"email": "user@example.com", "password": TEST_PASSWORD},
    )
    valid_token = login_response.json()["access_token"]
    token_parts = valid_token.split(".")
    changed_signature = "A" if token_parts[2][0] != "A" else "B"
    tampered_token = ".".join(
        [token_parts[0], token_parts[1], changed_signature + token_parts[2][1:]]
    )

    invalid_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {tampered_token}"},
    )
    expired_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    expired_token = jwt.encode(
        {
            "sub": "1",
            "iat": int((expired_at - timedelta(minutes=1)).timestamp()),
            "exp": int(expired_at.timestamp()),
            "iss": security.JWT_ISSUER,
            "aud": security.JWT_AUDIENCE,
            "token_type": "access",
        },
        TEST_JWT_SECRET,
        algorithm=security.JWT_ALGORITHM,
    )
    expired_response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {expired_token}"},
    )

    assert invalid_response.status_code == 401
    assert expired_response.status_code == 401


def test_inactive_users_cannot_use_access_tokens(
    auth_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = auth_environment
    register_user(client)
    token_response = client.post(
        "/auth/login",
        json={"email": "user@example.com", "password": TEST_PASSWORD},
    )
    access_token = token_response.json()["access_token"]

    with Session(test_engine) as db:
        user = db.scalar(select(User).where(User.email == "user@example.com"))
        assert user is not None
        user.is_active = False
        db.commit()

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "configured_key",
    [None, SecretStr("too-short")],
)
def test_auth_fails_closed_without_a_strong_signing_key(
    auth_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
    configured_key: SecretStr | None,
) -> None:
    client, _ = auth_environment
    monkeypatch.setattr(security.settings, "jwt_secret_key", configured_key)

    response = client.post(
        "/auth/register",
        json={
            "full_name": "Test User",
            "email": "user@example.com",
            "password": TEST_PASSWORD,
        },
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication is not configured."}
