from collections.abc import Iterator

import pytest

from app.rag import embeddings
from app.rag.embeddings import (
    EMBEDDING_MODEL_NAME,
    EmbeddingInitializationError,
    embed_documents,
    embed_query,
    get_embedding_model,
)


@pytest.fixture(autouse=True)
def clear_embedding_model_cache() -> Iterator[None]:
    get_embedding_model.cache_clear()
    yield
    get_embedding_model.cache_clear()


def test_uses_cached_hugging_face_model_for_documents_and_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEmbeddings:
        def __init__(self, *, model_name: str) -> None:
            assert model_name == EMBEDDING_MODEL_NAME
            self.document_calls: list[list[str]] = []
            self.query_calls: list[str] = []

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.document_calls.append(texts)
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            self.query_calls.append(text)
            return [0.3, 0.4]

    instances: list[FakeEmbeddings] = []

    def create_model(*, model_name: str) -> FakeEmbeddings:
        model = FakeEmbeddings(model_name=model_name)
        instances.append(model)
        return model

    monkeypatch.setattr(embeddings, "HuggingFaceEmbeddings", create_model)

    assert embed_documents(["policy chunk", "another chunk"]) == [
        [0.1, 0.2],
        [0.1, 0.2],
    ]
    assert embed_query("What does the policy say?") == [0.3, 0.4]
    assert get_embedding_model() is instances[0]
    assert len(instances) == 1
    assert instances[0].document_calls == [["policy chunk", "another chunk"]]
    assert instances[0].query_calls == ["What does the policy say?"]


def test_initialization_failure_raises_safe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_initialization(*, model_name: str) -> None:
        assert model_name == EMBEDDING_MODEL_NAME
        raise RuntimeError("backend initialization detail")

    monkeypatch.setattr(embeddings, "HuggingFaceEmbeddings", fail_initialization)

    with pytest.raises(EmbeddingInitializationError) as error:
        get_embedding_model()

    assert str(error.value) == "Unable to initialize the local policy embedding model."
    assert isinstance(error.value.__cause__, RuntimeError)
