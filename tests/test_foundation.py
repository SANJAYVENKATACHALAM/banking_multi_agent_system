from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app.database import connection as database
from app.main import app

client = TestClient(app)


def test_root_returns_application_information() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "application": "BankMind AI",
        "version": "1.0.0",
        "status": "running",
    }


def test_health_reports_application_as_healthy() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_database_health_reports_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeConnection:
        def __enter__(self) -> "FakeConnection":
            return self

        def __exit__(self, *_: object) -> bool:
            return False

        def execute(self, statement: object) -> None:
            assert str(statement) == "SELECT 1"

    monkeypatch.setattr(database.engine, "connect", FakeConnection)

    response = client.get("/health/database")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "database": "connected"}


def test_database_health_hides_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_connect() -> None:
        raise SQLAlchemyError("private connection detail")

    monkeypatch.setattr(database.engine, "connect", fail_connect)

    response = client.get("/health/database")

    assert response.status_code == 503
    assert response.json() == {"status": "unhealthy", "database": "unavailable"}
    assert "private connection detail" not in response.text


def test_database_dependency_closes_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSession:
        closed = False

        def close(self) -> None:
            self.closed = True

    session = FakeSession()
    monkeypatch.setattr(database, "SessionLocal", lambda: session)

    dependency: Generator[object, None, None] = database.get_db()
    assert next(dependency) is session

    with pytest.raises(StopIteration):
        next(dependency)

    assert session.closed
