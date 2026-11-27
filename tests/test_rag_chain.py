import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage

from app.rag import chain
from app.rag.chain import (
    DEMO_POLICY_DISCLAIMER,
    NO_POLICY_CONTEXT_ANSWER,
    PolicyAnswer,
    RAGChainError,
    answer_policy_question,
)


def _policy_document(
    content: str = "Transfers require additional verification.",
    page: int = 1,
) -> Document:
    return Document(
        page_content=content,
        metadata={"source_filename": "transaction_policy.pdf", "page": page},
    )


def test_answers_from_retrieved_context_and_returns_real_source_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _policy_document()
    captured_messages: list[BaseMessage] = []

    def retrieve(
        query: str,
        vector_store: object | None,
        top_k: int = 4,
        minimum_similarity: float = 0.35,
    ) -> list[Document]:
        assert query == "How are transfers verified?"
        assert vector_store is None
        assert top_k == 4
        assert minimum_similarity == 0.35
        return [document]

    monkeypatch.setattr(chain, "retrieve_policy_documents", retrieve)

    def fake_llm(messages: str | list[BaseMessage]) -> AIMessage:
        assert isinstance(messages, list)
        captured_messages.extend(messages)
        return AIMessage(content="The policy requires additional verification.")

    monkeypatch.setattr(chain, "invoke_policy_llm", fake_llm)

    result = answer_policy_question("How are transfers verified?", vector_store=None)

    assert isinstance(result, PolicyAnswer)
    assert result.sources == (
        chain.PolicySource(source_filename="transaction_policy.pdf", page_number=2),
    )
    assert "transaction_policy.pdf (page 2)" in result.answer
    assert DEMO_POLICY_DISCLAIMER in result.answer
    system_prompt = str(captured_messages[0].content)
    assert "cannot authorize, approve, or execute" in system_prompt
    assert "fictional demonstration content" in system_prompt
    assert "Transfers require additional verification." in str(
        captured_messages[1].content
    )


def test_deduplicates_sources_from_chunks_on_the_same_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        chain,
        "retrieve_policy_documents",
        lambda query, vector_store, top_k=4, minimum_similarity=0.35: (
            [
                _policy_document("First passage", page=0),
                _policy_document("Second passage", page=0),
            ]
            if query == "Question" and vector_store is None and top_k == 4
            and minimum_similarity == 0.35
            else []
        ),
    )
    def supported_answer(messages: str | list[BaseMessage]) -> AIMessage:
        assert messages
        return AIMessage(content="Supported answer.")

    monkeypatch.setattr(chain, "invoke_policy_llm", supported_answer)

    result = answer_policy_question("Question", vector_store=None)

    assert len(result.sources) == 1
    assert result.sources[0].page_number == 1


def test_no_retrieved_context_abstains_without_calling_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_called = False

    def no_retrieval(
        query: str,
        vector_store: object | None,
        top_k: int = 4,
        minimum_similarity: float = 0.35,
    ) -> list[Document]:
        assert query == "Unsupported question"
        assert vector_store is None
        assert top_k == 4
        assert minimum_similarity == 0.35
        return []

    monkeypatch.setattr(chain, "retrieve_policy_documents", no_retrieval)

    def unexpected_llm_call(messages: str | list[BaseMessage]) -> AIMessage:
        nonlocal llm_called
        assert messages
        llm_called = True
        raise AssertionError("LLM must not be called without retrieved context")

    monkeypatch.setattr(chain, "invoke_policy_llm", unexpected_llm_call)

    result = answer_policy_question("Unsupported question", vector_store=None)

    assert result.answer.startswith(NO_POLICY_CONTEXT_ANSWER)
    assert DEMO_POLICY_DISCLAIMER in result.answer
    assert result.sources == ()
    assert not llm_called


@pytest.mark.parametrize(
    "document",
    [
        Document(page_content="Missing filename", metadata={"page": 0}),
        Document(
            page_content="Missing page",
            metadata={"source_filename": "policy.pdf"},
        ),
    ],
)
def test_invalid_source_metadata_fails_without_fabricating_citation(
    monkeypatch: pytest.MonkeyPatch,
    document: Document,
) -> None:
    monkeypatch.setattr(
        chain,
        "retrieve_policy_documents",
        lambda query, vector_store, top_k=4, minimum_similarity=0.35: (
            [document]
            if query == "Question" and vector_store is None and top_k == 4
            and minimum_similarity == 0.35
            else []
        ),
    )

    with pytest.raises(RAGChainError, match="source|page"):
        answer_policy_question("Question", vector_store=None)


@pytest.mark.parametrize("content", ["", "  "])
def test_empty_llm_answer_raises_error(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
) -> None:
    monkeypatch.setattr(
        chain,
        "retrieve_policy_documents",
        lambda query, vector_store, top_k=4, minimum_similarity=0.35: (
            [_policy_document()]
            if query == "Question" and vector_store is None and top_k == 4
            and minimum_similarity == 0.35
            else []
        ),
    )

    def empty_answer(messages: str | list[BaseMessage]) -> AIMessage:
        assert messages
        return AIMessage(content=content)

    monkeypatch.setattr(
        chain,
        "invoke_policy_llm",
        empty_answer,
    )

    with pytest.raises(RAGChainError, match="empty answer"):
        answer_policy_question("Question", vector_store=None)


def test_invalid_question_is_rejected() -> None:
    with pytest.raises(ValueError, match="question"):
        answer_policy_question(" ", vector_store=None)
