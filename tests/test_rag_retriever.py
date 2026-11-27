from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.retriever import retrieve_policy_documents
from app.rag.vector_store import build_or_load_policy_vector_store


class DirectionalEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.vectors = {
            "matching policy": [1.0, 0.0],
            "related policy": [0.8, 0.6],
            "unrelated policy": [0.0, 1.0],
        }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vectors[text]


def _document(content: str, page: int) -> Document:
    return Document(
        page_content=content,
        metadata={
            "source_filename": "transaction_policy.pdf",
            "page": page,
            "source_id": f"transaction_policy.pdf:page:{page}:chunk:0",
        },
    )


def test_retrieves_top_k_documents_with_source_metadata(tmp_path: Path) -> None:
    embeddings = DirectionalEmbeddings()
    store = build_or_load_policy_vector_store(
        [
            _document("matching policy", 0),
            _document("related policy", 1),
            _document("unrelated policy", 2),
        ],
        index_dir=tmp_path,
        embeddings=embeddings,
    )
    assert store is not None

    results = retrieve_policy_documents(
        "matching policy",
        store,
        top_k=2,
        minimum_similarity=0.5,
    )

    assert [document.page_content for document in results] == [
        "matching policy",
        "related policy",
    ]
    assert [document.metadata["page"] for document in results] == [0, 1]
    assert all(
        document.metadata["source_filename"] == "transaction_policy.pdf"
        for document in results
    )


def test_returns_no_documents_when_similarity_is_below_threshold(
    tmp_path: Path,
) -> None:
    embeddings = DirectionalEmbeddings()
    store = build_or_load_policy_vector_store(
        [_document("unrelated policy", 2)],
        index_dir=tmp_path,
        embeddings=embeddings,
    )
    assert store is not None

    assert retrieve_policy_documents(
        "matching policy",
        store,
        minimum_similarity=0.5,
    ) == []


def test_empty_index_returns_no_documents() -> None:
    assert retrieve_policy_documents("policy question", None) == []


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(top_k: object) -> None:
    with pytest.raises(ValueError, match="top_k"):
        retrieve_policy_documents(
            "policy question",
            None,
            top_k=top_k,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("minimum_similarity", [-1.1, 1.1, float("nan"), True])
def test_rejects_invalid_similarity_threshold(minimum_similarity: object) -> None:
    with pytest.raises(ValueError, match="minimum_similarity"):
        retrieve_policy_documents(
            "policy question",
            None,
            minimum_similarity=minimum_similarity,  # type: ignore[arg-type]
        )


def test_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="query"):
        retrieve_policy_documents("  ", None)
