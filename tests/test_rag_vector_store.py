import json
from pathlib import Path

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.vector_store import (
    VectorStoreLoadError,
    build_or_load_policy_vector_store,
)


class FakeEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.document_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        return [[float(index + 1), 0.5] for index, _ in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        assert text
        return [1.0, 0.5]


def _policy_document(
    content: str = "Policy terms",
    source_id: str = "policy.pdf:page:0:chunk:0",
) -> Document:
    return Document(
        page_content=content,
        metadata={
            "source": "documents/banking_policies/policy.pdf",
            "source_filename": "policy.pdf",
            "page": 0,
            "source_id": source_id,
        },
    )


def test_builds_faiss_store_and_preserves_source_metadata(tmp_path: Path) -> None:
    embeddings = FakeEmbeddings()

    store = build_or_load_policy_vector_store(
        [_policy_document()],
        index_dir=tmp_path,
        embeddings=embeddings,
    )

    assert isinstance(store, FAISS)
    assert store.index.ntotal == 1
    result = store.similarity_search("policy", k=1)[0]
    assert result.page_content == "Policy terms"
    assert result.metadata["source_filename"] == "policy.pdf"
    assert result.metadata["page"] == 0
    assert (tmp_path / "policy_index.json").is_file()
    assert embeddings.document_calls == [["Policy terms"]]


def test_repeated_ingestion_reuses_store_without_duplicate_chunks(
    tmp_path: Path,
) -> None:
    embeddings = FakeEmbeddings()
    document = _policy_document()

    first_store = build_or_load_policy_vector_store(
        [document, document],
        index_dir=tmp_path,
        embeddings=embeddings,
    )
    second_store = build_or_load_policy_vector_store(
        [document],
        index_dir=tmp_path,
        embeddings=embeddings,
    )

    assert first_store is not None
    assert second_store is not None
    assert first_store.index.ntotal == second_store.index.ntotal == 1
    assert embeddings.document_calls == [["Policy terms"]]


def test_changed_policy_content_rebuilds_index(tmp_path: Path) -> None:
    embeddings = FakeEmbeddings()

    first_store = build_or_load_policy_vector_store(
        [_policy_document()],
        index_dir=tmp_path,
        embeddings=embeddings,
    )
    updated_store = build_or_load_policy_vector_store(
        [_policy_document(content="Updated policy terms")],
        index_dir=tmp_path,
        embeddings=embeddings,
    )

    assert first_store is not None
    assert updated_store is not None
    assert updated_store.similarity_search("policy", k=1)[0].page_content == (
        "Updated policy terms"
    )
    assert embeddings.document_calls == [
        ["Policy terms"],
        ["Updated policy terms"],
    ]


def test_empty_documents_return_no_index(tmp_path: Path) -> None:
    assert build_or_load_policy_vector_store([], index_dir=tmp_path) is None
    assert not (tmp_path / "policy_index.json").exists()


def test_invalid_persisted_json_fails_safely(tmp_path: Path) -> None:
    (tmp_path / "policy_index.json").write_text("{invalid", encoding="utf-8")

    with pytest.raises(VectorStoreLoadError, match="unreadable or invalid"):
        build_or_load_policy_vector_store(
            [_policy_document()],
            index_dir=tmp_path,
            embeddings=FakeEmbeddings(),
        )


def test_persisted_document_tampering_is_rejected(tmp_path: Path) -> None:
    embeddings = FakeEmbeddings()
    build_or_load_policy_vector_store(
        [_policy_document()],
        index_dir=tmp_path,
        embeddings=embeddings,
    )
    index_path = tmp_path / "policy_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    payload["items"][0]["page_content"] = "Untrusted injected policy content"
    index_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(VectorStoreLoadError, match="do not match"):
        build_or_load_policy_vector_store(
            [_policy_document()],
            index_dir=tmp_path,
            embeddings=FakeEmbeddings(),
        )


def test_persisted_vector_tampering_is_rejected(tmp_path: Path) -> None:
    embeddings = FakeEmbeddings()
    build_or_load_policy_vector_store(
        [_policy_document()],
        index_dir=tmp_path,
        embeddings=embeddings,
    )
    index_path = tmp_path / "policy_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    payload["items"][0]["vector"] = [5.0, 0.5]
    index_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(VectorStoreLoadError, match="checksum"):
        build_or_load_policy_vector_store(
            [_policy_document()],
            index_dir=tmp_path,
            embeddings=FakeEmbeddings(),
        )


def test_duplicate_source_ids_with_conflicting_content_are_rejected() -> None:
    with pytest.raises(ValueError, match="Conflicting"):
        build_or_load_policy_vector_store(
            [
                _policy_document(content="First content"),
                _policy_document(content="Different content"),
            ],
            embeddings=FakeEmbeddings(),
        )
