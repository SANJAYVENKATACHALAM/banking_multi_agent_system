import pytest
from langchain_core.documents import Document

from app.rag.text_splitter import split_policy_documents


def test_splits_documents_with_overlap_and_preserves_metadata() -> None:
    document = Document(
        page_content=(
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
            "nu xi omicron pi rho sigma tau"
        ),
        metadata={
            "source": "C:/policies/sample.pdf",
            "source_filename": "sample.pdf",
            "page": 2,
            "category": "account",
        },
    )

    chunks = split_policy_documents(
        [document],
        chunk_size=24,
        chunk_overlap=8,
    )

    assert len(chunks) > 1
    assert any(
        chunks[index].page_content.split()[-1]
        in chunks[index + 1].page_content.split()
        for index in range(len(chunks) - 1)
    )
    for chunk_index, chunk in enumerate(chunks):
        assert chunk.page_content
        assert chunk.metadata["source"] == "C:/policies/sample.pdf"
        assert chunk.metadata["source_filename"] == "sample.pdf"
        assert chunk.metadata["page"] == 2
        assert chunk.metadata["category"] == "account"
        assert chunk.metadata["chunk_index"] == chunk_index
        assert chunk.metadata["source_id"] == (
            f"sample.pdf:page:2:chunk:{chunk_index}"
        )


def test_chunk_indexes_are_unique_per_source_page() -> None:
    documents = [
        Document(
            page_content="first page content",
            metadata={"source_filename": "policy.pdf", "page": 0},
        ),
        Document(
            page_content="second page content",
            metadata={"source_filename": "policy.pdf", "page": 1},
        ),
    ]

    chunks = split_policy_documents(documents, chunk_size=10, chunk_overlap=2)

    first_page_chunks = [
        chunk for chunk in chunks if chunk.metadata["page"] == 0
    ]
    second_page_chunks = [
        chunk for chunk in chunks if chunk.metadata["page"] == 1
    ]
    assert first_page_chunks[0].metadata["source_id"] == "policy.pdf:page:0:chunk:0"
    assert second_page_chunks[0].metadata["source_id"] == "policy.pdf:page:1:chunk:0"


def test_empty_document_input_returns_empty_list() -> None:
    assert split_policy_documents([]) == []


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_rejects_invalid_chunk_size(chunk_size: object) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        split_policy_documents([], chunk_size=chunk_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("chunk_overlap", [-1, 10, True, 1.5])
def test_rejects_invalid_chunk_overlap(chunk_overlap: object) -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        split_policy_documents(
            [],
            chunk_size=10,
            chunk_overlap=chunk_overlap,  # type: ignore[arg-type]
        )


def test_rejects_document_without_source_filename() -> None:
    document = Document(page_content="policy text", metadata={"page": 0})

    with pytest.raises(ValueError, match="source_filename"):
        split_policy_documents([document])


def test_rejects_document_without_valid_page_number() -> None:
    document = Document(
        page_content="policy text",
        metadata={"source_filename": "policy.pdf", "page": -1},
    )

    with pytest.raises(ValueError, match="page"):
        split_policy_documents([document])
