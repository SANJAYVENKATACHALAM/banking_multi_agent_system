from fastapi import APIRouter, Depends, HTTPException, status
from langchain_community.vectorstores import FAISS

from app.core.auth import get_current_user, require_auth_configuration
from app.rag.chain import (
    PolicyAnswer,
    RAGChainError,
    answer_policy_question,
)
from app.rag.embeddings import EmbeddingInitializationError
from app.rag.llm import LLMConfigurationError, LLMProviderError
from app.rag.pdf_loader import PolicyPDFLoadError, load_policy_documents
from app.rag.text_splitter import split_policy_documents
from app.rag.vector_store import (
    VectorStoreLoadError,
    build_or_load_policy_vector_store,
)
from app.schemas.rag import (
    PolicyQuestionRequest,
    PolicyQuestionResponse,
    PolicySourceReference,
)

router = APIRouter(
    prefix="/rag",
    tags=["policy question answering"],
    dependencies=[
        Depends(require_auth_configuration),
        Depends(get_current_user),
    ],
)


def _build_policy_vector_store() -> FAISS | None:
    documents = load_policy_documents()
    chunks = split_policy_documents(documents)
    return build_or_load_policy_vector_store(chunks)


@router.post(
    "/policies/ask",
    response_model=PolicyQuestionResponse,
)
def ask_policy_question(
    payload: PolicyQuestionRequest,
) -> PolicyQuestionResponse:
    try:
        vector_store = _build_policy_vector_store()
        result: PolicyAnswer = answer_policy_question(
            payload.question,
            vector_store,
        )
        sources: list[PolicySourceReference] = []
        for source in result.sources:
            if (
                not source.source_filename
                or "/" in source.source_filename
                or "\\" in source.source_filename
                or source.source_filename in {".", ".."}
                or source.page_number < 1
            ):
                raise RAGChainError("The policy answer contained an invalid source.")
            sources.append(
                PolicySourceReference(
                    source_filename=source.source_filename,
                    page_number=source.page_number,
                )
            )
    except (FileNotFoundError, NotADirectoryError, PolicyPDFLoadError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Banking policy documents are unavailable.",
        ) from None
    except (EmbeddingInitializationError, VectorStoreLoadError, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Banking policy search is temporarily unavailable.",
        ) from None
    except LLMConfigurationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Policy answering is not configured.",
        ) from None
    except LLMProviderError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The policy answer provider is temporarily unavailable.",
        ) from None
    except RAGChainError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The policy answer provider returned an invalid response.",
        ) from None

    return PolicyQuestionResponse(
        answer=result.answer,
        sources=sources,
    )
