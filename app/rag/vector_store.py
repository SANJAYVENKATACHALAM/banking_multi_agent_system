import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.embeddings import EMBEDDING_MODEL_NAME, get_embedding_model

_FORMAT_VERSION = 2
_INDEX_FILE = "policy_index.json"
_MAX_INDEX_FILE_SIZE = 64 * 1024 * 1024
_DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[2] / "data" / "banking_policy_faiss"


class VectorStoreLoadError(RuntimeError):
    """Raised when a persisted policy vector store is invalid or unreadable."""


def build_or_load_policy_vector_store(
    documents: Iterable[Document],
    index_dir: Path | str | None = None,
    embeddings: Embeddings | None = None,
) -> FAISS | None:
    unique_documents = _deduplicate_documents(documents)
    if not unique_documents:
        return None

    embedding_model = embeddings or get_embedding_model()
    corpus_fingerprint = _fingerprint_documents(unique_documents)
    storage_dir = Path(index_dir) if index_dir is not None else _DEFAULT_INDEX_DIR
    index_path = storage_dir / _INDEX_FILE

    if index_path.exists():
        existing_store = _load_existing_store(
            index_path,
            embedding_model,
            unique_documents,
            corpus_fingerprint,
        )
        if existing_store is not None:
            return existing_store

    texts = [document.page_content for _, document in unique_documents]
    vectors = embedding_model.embed_documents(texts)
    if len(vectors) != len(unique_documents):
        raise VectorStoreLoadError(
            "The embedding model returned an unexpected number of policy vectors."
        )

    normalized_vectors, dimension = _validate_vectors(vectors)
    store = _create_vector_store(
        embedding_model,
        unique_documents,
        normalized_vectors,
        dimension,
    )
    _persist_store(
        index_path,
        unique_documents,
        normalized_vectors,
        dimension,
        corpus_fingerprint,
    )
    return store


def _deduplicate_documents(
    documents: Iterable[Document],
) -> list[tuple[str, Document]]:
    unique: dict[str, Document] = {}
    for document in documents:
        try:
            metadata_json = json.dumps(
                document.metadata,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Policy document metadata must be JSON serializable.") from exc

        source_id = document.metadata.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            identity = json.dumps(
                [document.page_content, metadata_json],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            source_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

        previous = unique.get(source_id)
        if previous is not None:
            if (
                previous.page_content != document.page_content
                or previous.metadata != document.metadata
            ):
                raise ValueError(
                    f"Conflicting policy chunks share source_id '{source_id}'."
                )
            continue
        unique[source_id] = document

    return list(unique.items())


def _fingerprint_documents(documents: list[tuple[str, Document]]) -> str:
    canonical_documents = [
        {
            "id": document_id,
            "page_content": document.page_content,
            "metadata": document.metadata,
        }
        for document_id, document in documents
    ]
    try:
        canonical_json = json.dumps(
            canonical_documents,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Policy documents must be JSON serializable.") from exc
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _fingerprint_vectors(vectors: list[list[float]]) -> str:
    canonical_json = json.dumps(
        vectors,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _validate_vectors(vectors: list[list[float]]) -> tuple[list[list[float]], int]:
    if not vectors:
        raise VectorStoreLoadError("The embedding model returned no policy vectors.")

    if not isinstance(vectors[0], list):
        raise VectorStoreLoadError("The embedding model returned invalid policy vectors.")
    dimension = len(vectors[0])
    if dimension == 0:
        raise VectorStoreLoadError("The embedding model returned empty policy vectors.")

    normalized: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dimension or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or abs(value) > np.finfo(np.float32).max
            or not math.isfinite(value)
            for value in vector
        ):
            raise VectorStoreLoadError(
                "The embedding model returned invalid policy vectors."
            )
        normalized.append([float(value) for value in vector])
    return normalized, dimension


def _create_vector_store(
    embedding_model: Embeddings,
    documents: list[tuple[str, Document]],
    vectors: list[list[float]],
    dimension: int,
) -> FAISS:
    index = faiss.IndexFlatL2(dimension)
    vector_matrix = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(vector_matrix).all():
        raise VectorStoreLoadError("The policy vectors exceed the supported range.")
    if np.any(np.linalg.norm(vector_matrix, axis=1) == 0):
        raise VectorStoreLoadError("The policy vectors contain empty vectors.")
    faiss.normalize_L2(vector_matrix)
    index.add(vector_matrix)
    docstore = InMemoryDocstore(
        {document_id: document for document_id, document in documents}
    )
    index_to_docstore_id = {
        position: document_id
        for position, (document_id, _) in enumerate(documents)
    }
    return FAISS(
        embedding_model,
        index,
        docstore,
        index_to_docstore_id,
        normalize_L2=True,
    )


def _persist_store(
    index_path: Path,
    documents: list[tuple[str, Document]],
    vectors: list[list[float]],
    dimension: int,
    corpus_fingerprint: str,
) -> None:
    payload = {
        "format_version": _FORMAT_VERSION,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "corpus_fingerprint": corpus_fingerprint,
        "vectors_fingerprint": _fingerprint_vectors(vectors),
        "dimension": dimension,
        "items": [
            {
                "id": document_id,
                "page_content": document.page_content,
                "metadata": document.metadata,
                "vector": vector,
            }
            for (document_id, document), vector in zip(documents, vectors, strict=True)
        ],
    }
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Policy vector store data must be JSON serializable.") from exc

    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=index_path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(serialized)
        os.replace(temporary_path, index_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _load_existing_store(
    index_path: Path,
    embedding_model: Embeddings,
    expected_documents: list[tuple[str, Document]],
    expected_fingerprint: str,
) -> FAISS | None:
    try:
        if index_path.stat().st_size > _MAX_INDEX_FILE_SIZE:
            raise VectorStoreLoadError(
                "The persisted policy vector store exceeds the supported size."
            )
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except VectorStoreLoadError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VectorStoreLoadError(
            "The persisted policy vector store is unreadable or invalid."
        ) from exc

    format_version = payload.get("format_version") if isinstance(payload, dict) else None
    if (
        isinstance(format_version, bool)
        or not isinstance(format_version, int)
        or format_version != _FORMAT_VERSION
    ):
        raise VectorStoreLoadError("The persisted policy vector store format is invalid.")

    if payload.get("corpus_fingerprint") != expected_fingerprint:
        return None

    if payload.get("embedding_model") != EMBEDDING_MODEL_NAME:
        return None

    dimension = payload.get("dimension")
    items = payload.get("items")
    if (
        isinstance(dimension, bool)
        or not isinstance(dimension, int)
        or dimension <= 0
        or not isinstance(items, list)
        or len(items) != len(expected_documents)
    ):
        raise VectorStoreLoadError("The persisted policy vector store is invalid.")

    loaded_documents: list[tuple[str, Document]] = []
    loaded_vectors: list[list[float]] = []
    for item in items:
        if not isinstance(item, dict):
            raise VectorStoreLoadError("The persisted policy vector store is invalid.")
        document_id = item.get("id")
        page_content = item.get("page_content")
        metadata = item.get("metadata")
        vector = item.get("vector")
        if (
            not isinstance(document_id, str)
            or not document_id
            or not isinstance(page_content, str)
            or not isinstance(metadata, dict)
            or not isinstance(vector, list)
        ):
            raise VectorStoreLoadError("The persisted policy vector store is invalid.")
        loaded_documents.append(
            (document_id, Document(page_content=page_content, metadata=metadata))
        )
        loaded_vectors.append(vector)

    try:
        loaded_fingerprint = _fingerprint_documents(loaded_documents)
    except ValueError as exc:
        raise VectorStoreLoadError(
            "The persisted policy document metadata is invalid."
        ) from exc
    if loaded_fingerprint != expected_fingerprint:
        raise VectorStoreLoadError(
            "Persisted policy documents do not match the current policy sources."
        )

    try:
        normalized_vectors, vector_dimension = _validate_vectors(loaded_vectors)
    except VectorStoreLoadError as exc:
        raise VectorStoreLoadError(
            "The persisted policy vectors are invalid."
        ) from exc
    if vector_dimension != dimension:
        raise VectorStoreLoadError("The persisted policy vector dimension is invalid.")
    if payload.get("vectors_fingerprint") != _fingerprint_vectors(normalized_vectors):
        raise VectorStoreLoadError("The persisted policy vector checksum is invalid.")

    return _create_vector_store(
        embedding_model,
        loaded_documents,
        normalized_vectors,
        dimension,
    )
