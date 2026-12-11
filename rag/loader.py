"""Load documents into a list of pages: {"text", "source", "page"}."""
import io
from pathlib import Path
from typing import BinaryIO, Union

from pypdf import PdfReader

Page = dict  # {"text": str, "source": str, "page": int}


def load_pdf(file: Union[str, Path, BinaryIO], source: str) -> list[Page]:
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"text": text, "source": source, "page": i})
    return pages


def load_text(text: str, source: str) -> list[Page]:
    text = text.strip()
    return [{"text": text, "source": source, "page": 1}] if text else []


def load_path(path: Union[str, Path]) -> list[Page]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path, path.name)
    if suffix in {".txt", ".md"}:
        return load_text(path.read_text(encoding="utf-8", errors="ignore"), path.name)
    raise ValueError(f"Unsupported file type: {path.name} (use .pdf, .txt or .md)")


def load_bytes(name: str, data: bytes) -> list[Page]:
    """Used by the Streamlit uploader."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(io.BytesIO(data), name)
    if suffix in {".txt", ".md"}:
        return load_text(data.decode("utf-8", errors="ignore"), name)
    raise ValueError(f"Unsupported file type: {name} (use .pdf, .txt or .md)")
