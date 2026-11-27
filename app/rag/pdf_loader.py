from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf.errors import PdfReadError


class PolicyPDFLoadError(RuntimeError):
    """Raised when a banking policy PDF cannot be loaded completely."""


def load_policy_documents(
    policy_dir: Path | str | None = None,
) -> list[Document]:
    directory = (
        Path(policy_dir)
        if policy_dir is not None
        else Path(__file__).resolve().parents[2] / "documents" / "banking_policies"
    )

    if not directory.exists():
        raise FileNotFoundError(
            f"Banking policy directory does not exist: {directory}"
        )
    if not directory.is_dir():
        raise NotADirectoryError(f"Banking policy path is not a directory: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"), key=lambda path: path.name.casefold())
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in banking policy directory: {directory}")

    documents: list[Document] = []
    for pdf_path in pdf_files:
        try:
            pages = PyPDFLoader(str(pdf_path), mode="page").load()
        except (OSError, ValueError, PdfReadError) as exc:
            raise PolicyPDFLoadError(
                f"Unable to load banking policy PDF '{pdf_path.name}'"
            ) from exc

        if not pages:
            raise PolicyPDFLoadError(
                f"Banking policy PDF '{pdf_path.name}' contains no pages"
            )

        for page in pages:
            page.metadata["source_filename"] = pdf_path.name
        documents.extend(pages)

    return documents
