import sqlite3
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core import security
from app.database.connection import Base, get_db
from app.main import app
from app.rag.chain import PolicyAnswer, PolicySource
from app.rag.embeddings import EmbeddingInitializationError
from app.rag.llm import LLMConfigurationError, LLMProviderError
from app.rag.pdf_loader import PolicyPDFLoadError
from app.rag.vector_store import VectorStoreLoadError
from app.routers import rag as rag_router

TEST_JWT_SECRET = "test-only-rag-signing-key-never-use-in-production"
TEST_PASSWORD = "Strong-rag-test-password-2026!"


@pytest.fixture
def rag_environment(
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


def _register_and_login(client: TestClient) -> str:
    registration = client.post(
        "/auth/register",
        json={
            "full_name": "RAG Test User",
            "email": "rag-user@example.com",
            "password": TEST_PASSWORD,
        },
    )
    assert registration.status_code == 201
    login = client.post(
        "/auth/login",
        json={"email": "rag-user@example.com", "password": TEST_PASSWORD},
    )
    assert login.status_code == 200
    return login.json()["access_token"]


def test_policy_endpoint_rejects_unauthenticated_requests(
    rag_environment: tuple[TestClient, Engine],
) -> None:
    client, _ = rag_environment

    response = client.post(
        "/rag/policies/ask",
        json={"question": "What does the policy say?"},
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required."}


def test_authenticated_policy_request_returns_answer_and_sources(
    rag_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = rag_environment
    token = _register_and_login(client)
    monkeypatch.setattr(rag_router, "load_policy_documents", lambda: [object()])
    monkeypatch.setattr(rag_router, "split_policy_documents", lambda documents: documents)

    def no_index(chunks: list[object]) -> None:
        assert chunks
        return None

    monkeypatch.setattr(
        rag_router,
        "build_or_load_policy_vector_store",
        no_index,
    )

    def fake_answer(question: str, vector_store: object) -> PolicyAnswer:
        assert vector_store is None
        return PolicyAnswer(
            answer=f"Policy answer for {question}",
            sources=(
                PolicySource(
                    source_filename="transaction_policy.pdf",
                    page_number=2,
                ),
            ),
        )

    monkeypatch.setattr(
        rag_router,
        "answer_policy_question",
        fake_answer,
    )

    response = client.post(
        "/rag/policies/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "  What does the policy say?  "},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Policy answer for What does the policy say?",
        "sources": [
            {"source_filename": "transaction_policy.pdf", "page_number": 2}
        ],
    }


@pytest.mark.parametrize("question", ["", "  "])
def test_policy_endpoint_rejects_blank_questions(
    rag_environment: tuple[TestClient, Engine],
    question: str,
) -> None:
    client, _ = rag_environment
    token = _register_and_login(client)

    response = client.post(
        "/rag/policies/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": question},
    )

    assert response.status_code == 422


def test_policy_endpoint_does_not_return_source_paths(
    rag_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = rag_environment
    token = _register_and_login(client)
    monkeypatch.setattr(rag_router, "load_policy_documents", lambda: [object()])
    monkeypatch.setattr(rag_router, "split_policy_documents", lambda documents: documents)

    def no_index(chunks: list[object]) -> None:
        assert chunks
        return None

    monkeypatch.setattr(
        rag_router,
        "build_or_load_policy_vector_store",
        no_index,
    )

    def fake_answer(question: str, vector_store: object) -> PolicyAnswer:
        assert question == "Question"
        assert vector_store is None
        return PolicyAnswer(
            answer="Safe answer.",
            sources=(
                PolicySource(
                    source_filename="C:\\private\\policy.pdf",
                    page_number=1,
                ),
            ),
        )

    monkeypatch.setattr(
        rag_router,
        "answer_policy_question",
        fake_answer,
    )

    response = client.post(
        "/rag/policies/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Question"},
    )

    assert response.status_code == 502
    assert "private" not in response.text


@pytest.mark.parametrize(
    ("failure_stage", "error", "expected_detail"),
    [
        (
            "pdf",
            FileNotFoundError("C:\\private\\policy.pdf"),
            "Banking policy documents are unavailable.",
        ),
        (
            "pdf",
            PolicyPDFLoadError("C:\\private\\policy.pdf"),
            "Banking policy documents are unavailable.",
        ),
        (
            "index",
            VectorStoreLoadError("C:\\private\\policy_index.json"),
            "Banking policy search is temporarily unavailable.",
        ),
        (
            "index",
            EmbeddingInitializationError("model path or internal details"),
            "Banking policy search is temporarily unavailable.",
        ),
        (
            "answer",
            LLMConfigurationError("API key value must not escape"),
            "Policy answering is not configured.",
        ),
        (
            "answer",
            LLMProviderError("provider credentials or response body"),
            "The policy answer provider is temporarily unavailable.",
        ),
    ],
)
def test_backend_failures_return_safe_meaningful_errors(
    rag_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
    error: Exception,
    expected_detail: str,
) -> None:
    client, _ = rag_environment
    token = _register_and_login(client)

    if failure_stage == "pdf":
        def fail_pdf_load() -> list[object]:
            raise error

        monkeypatch.setattr(rag_router, "load_policy_documents", fail_pdf_load)
    else:
        monkeypatch.setattr(rag_router, "load_policy_documents", lambda: [object()])
        monkeypatch.setattr(rag_router, "split_policy_documents", lambda documents: documents)

        if failure_stage == "index":
            def fail_index_build(chunks: list[object]) -> None:
                assert chunks
                raise error

            monkeypatch.setattr(
                rag_router,
                "build_or_load_policy_vector_store",
                fail_index_build,
            )
        else:
            monkeypatch.setattr(
                rag_router,
                "build_or_load_policy_vector_store",
                lambda chunks: None if chunks else None,
            )

            def fail_answer(question: str, vector_store: object) -> PolicyAnswer:
                assert question == "What does the policy say?"
                assert vector_store is None
                raise error

            monkeypatch.setattr(rag_router, "answer_policy_question", fail_answer)

    response = client.post(
        "/rag/policies/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "What does the policy say?"},
    )

    assert response.status_code == 503
    assert response.json() == {"detail": expected_detail}
    assert "private" not in response.text
    assert "credentials" not in response.text
    assert "API key value" not in response.text


def test_no_retrieved_policy_context_returns_fallback_without_sources(
    rag_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = rag_environment
    token = _register_and_login(client)
    monkeypatch.setattr(rag_router, "load_policy_documents", lambda: [object()])
    monkeypatch.setattr(rag_router, "split_policy_documents", lambda documents: documents)
    monkeypatch.setattr(
        rag_router,
        "build_or_load_policy_vector_store",
        lambda chunks: None if chunks else None,
    )
    fallback = PolicyAnswer(
        answer=(
            "I couldn't find relevant information in the available policy documents, "
            "so I can't provide a supported policy answer.\n\n"
            "These policies are fictional demonstration content, not official banking rules."
        ),
        sources=(),
    )
    def fake_answer(question: str, vector_store: object) -> PolicyAnswer:
        assert question == "Unsupported question"
        assert vector_store is None
        return fallback

    monkeypatch.setattr(rag_router, "answer_policy_question", fake_answer)

    response = client.post(
        "/rag/policies/ask",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "Unsupported question"},
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert "couldn't find relevant information" in response.json()["answer"]
    assert "not official banking rules" in response.json()["answer"]
