import math

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def retrieve_policy_documents(
    query: str,
    vector_store: FAISS | None,
    top_k: int = 4,
    minimum_similarity: float = 0.35,
) -> list[Document]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if (
        isinstance(minimum_similarity, bool)
        or not isinstance(minimum_similarity, (int, float))
        or not math.isfinite(minimum_similarity)
        or not -1.0 <= minimum_similarity <= 1.0
    ):
        raise ValueError("minimum_similarity must be between -1 and 1")
    if vector_store is None or vector_store.index.ntotal == 0:
        return []

    scored_documents = vector_store.similarity_search_with_score(query, k=top_k)
    return [
        document
        for document, squared_distance in scored_documents
        if 1.0 - float(squared_distance) / 2.0 >= minimum_similarity
    ]
