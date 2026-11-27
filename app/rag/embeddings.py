from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingInitializationError(RuntimeError):
    """Raised when the local policy embedding model cannot be initialized."""


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    try:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    except Exception as exc:
        raise EmbeddingInitializationError(
            "Unable to initialize the local policy embedding model."
        ) from exc


def embed_documents(texts: list[str]) -> list[list[float]]:
    return get_embedding_model().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    return get_embedding_model().embed_query(text)
