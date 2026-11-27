from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.errors import PdfReadError

from app.rag import pdf_loader
from app.rag.pdf_loader import PolicyPDFLoadError, load_policy_documents


def _write_pdf(path: Path, page_count: int = 1) -> None:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=72, height=72)
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)


def test_loads_all_pdfs_and_preserves_source_and_page_metadata(
    tmp_path: Path,
) -> None:
    _write_pdf(tmp_path / "account_policy.pdf", page_count=2)
    _write_pdf(tmp_path / "loan_policy.pdf")

    documents = load_policy_documents(tmp_path)

    assert [document.metadata["source_filename"] for document in documents] == [
        "account_policy.pdf",
        "account_policy.pdf",
        "loan_policy.pdf",
    ]
    assert [document.metadata["page"] for document in documents] == [0, 1, 0]
    assert all(
        Path(document.metadata["source"]).name == document.metadata["source_filename"]
        for document in documents
    )


def test_missing_policy_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_policy_documents(tmp_path / "missing")


def test_non_directory_policy_path_raises(tmp_path: Path) -> None:
    file_path = tmp_path / "not_a_directory"
    file_path.write_text("not a directory", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="not a directory"):
        load_policy_documents(file_path)


def test_empty_policy_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No PDF files found"):
        load_policy_documents(tmp_path)


def test_invalid_pdf_raises_with_filename_context(tmp_path: Path) -> None:
    invalid_pdf = tmp_path / "invalid_policy.pdf"
    invalid_pdf.write_bytes(b"not a PDF")

    with pytest.raises(PolicyPDFLoadError, match="invalid_policy.pdf") as error:
        load_policy_documents(tmp_path)

    assert isinstance(error.value.__cause__, PdfReadError)


def test_unreadable_pdf_raises_with_filename_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "unreadable_policy.pdf"
    _write_pdf(pdf_path)

    class UnreadableLoader:
        def __init__(self, file_path: str, *, mode: str) -> None:
            assert Path(file_path).name == "unreadable_policy.pdf"
            assert mode == "page"

        def load(self) -> list[object]:
            raise PermissionError("file access denied")

    monkeypatch.setattr(pdf_loader, "PyPDFLoader", UnreadableLoader)

    with pytest.raises(PolicyPDFLoadError, match="unreadable_policy.pdf") as error:
        load_policy_documents(tmp_path)

    assert isinstance(error.value.__cause__, PermissionError)
