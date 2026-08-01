"""Extract plain text from an uploaded file, entirely IN MEMORY.

Nothing is ever written to disk: bytes come in, text goes out, and both are
dropped when the request ends. Supported: PDF (pypdf), DOCX (python-docx),
and plain text / markdown (utf-8, errors replaced).
"""

from __future__ import annotations

import io


class ExtractError(Exception):
    pass


def _from_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception as e:  # pragma: no cover
        raise ExtractError(f"pypdf not available: {e}") from e
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _from_docx(data: bytes) -> str:
    try:
        import docx
    except Exception as e:  # pragma: no cover
        raise ExtractError(f"python-docx not available: {e}") from e
    doc = docx.Document(io.BytesIO(data))
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text(filename: str, data: bytes) -> str:
    """Return extracted text for a supported file. Raises ExtractError."""
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        return _from_pdf(data)
    if name.endswith(".docx") or data[:2] == b"PK":
        # PK is the zip magic for docx; fall through to text on failure
        try:
            return _from_docx(data)
        except Exception as e:
            raise ExtractError(f"could not read docx: {e}") from e
    if name.endswith((".txt", ".md", ".csv", ".log", ".json")) or True:
        return data.decode("utf-8", errors="replace")
