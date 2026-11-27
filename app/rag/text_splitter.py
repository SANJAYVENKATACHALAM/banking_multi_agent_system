from collections.abc import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_policy_documents(
    documents: Iterable[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be an integer from 0 to chunk_size - 1")

    source_documents = list(documents)
    if not source_documents:
        return []

    for document in source_documents:
        source_filename = document.metadata.get("source_filename")
        page = document.metadata.get("page")
        if not isinstance(source_filename, str) or not source_filename.strip():
            raise ValueError("Each document must have a non-empty source_filename")
        if isinstance(page, bool) or not isinstance(page, int) or page < 0:
            raise ValueError("Each document must have a non-negative integer page")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(source_documents)

    chunk_counts: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        source_filename = chunk.metadata["source_filename"]
        page = chunk.metadata["page"]
        page_key = (source_filename, page)
        chunk_index = chunk_counts.get(page_key, 0)
        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["source_id"] = (
            f"{source_filename}:page:{page}:chunk:{chunk_index}"
        )
        chunk_counts[page_key] = chunk_index + 1

    return chunks
