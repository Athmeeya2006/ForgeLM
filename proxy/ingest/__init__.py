"""Universal file ingestion (V2 Section 4).

Dispatch is by MAGIC BYTES, never extension. Everything is processed in memory.
Each extractor returns plain text with `[page N]` markers where meaningful and a
trailing `[metadata]` section (document properties, EXIF), so the existing
detectors and numbering work unchanged. Offset maps let the API tag each entity
with a page number and a body/metadata source.

OCR (scanned PDFs, images) uses pytesseract if the system `tesseract` binary is
present; otherwise those pages are skipped with a warning (fail soft on OCR,
never crash).
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field

# hard limits (Section 4.2)
UPLOAD_CAP = 25 * 1024 * 1024
PDF_PAGE_CAP = 300
OCR_PAGE_CAP = 50
ZIP_MAX_DEPTH = 2
ZIP_MAX_FILES = 50
ZIP_MAX_TOTAL = 100 * 1024 * 1024
ZIP_MAX_RATIO = 100


class IngestError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Ingested:
    text: str = ""
    detected_type: str = "text/plain"
    markers: list = field(default_factory=list)   # [(offset, page)]
    meta_start: int | None = None                 # offset where metadata begins
    stats: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def page_at(self, offset: int):
        page = None
        for off, p in self.markers:
            if off <= offset:
                page = p
            else:
                break
        return page

    def source_at(self, offset: int) -> str:
        return "metadata" if (self.meta_start is not None
                              and offset >= self.meta_start) else "body"


def _ocr_available() -> bool:
    try:
        import shutil
        import pytesseract  # noqa: F401
        return shutil.which("tesseract") is not None
    except Exception:
        return False


# --------------------------- magic-byte sniff ------------------------------

def sniff(data: bytes) -> str:
    if data[:5] == b"%PDF-":
        return "application/pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:2] in (b"II", b"MM") and data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if data[:2] == b"PK":
        # zip container: docx/pptx/xlsx or a plain zip
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = set(z.namelist())
                if "word/document.xml" in names:
                    return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                if any(n.startswith("ppt/") for n in names):
                    return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
                if any(n.startswith("xl/") for n in names):
                    return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            return "application/zip"
        except zipfile.BadZipFile:
            return "application/octet-stream"
    # decode-able text?
    try:
        data[:2048].decode("utf-8")
        return "text/plain"
    except UnicodeDecodeError:
        # printable ratio heuristic
        sample = data[:2048]
        printable = sum(1 for b in sample if 9 <= b <= 126 or b in (10, 13))
        if sample and printable / len(sample) > 0.85:
            return "text/plain"
        return "application/octet-stream"


# ------------------------------ extractors ---------------------------------

def _extract_pdf(data, ing):
    import pdfplumber
    ocr = _ocr_available()
    parts, ocr_pages = [], 0
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        n = len(pdf.pages)
        if n > PDF_PAGE_CAP:
            raise IngestError("invalid_request", f"PDF has {n} pages (cap {PDF_PAGE_CAP})")
        ing.stats["pages"] = n
        for i, page in enumerate(pdf.pages, 1):
            off = sum(len(p) for p in parts)
            ing.markers.append((off, i))
            txt = page.extract_text() or ""
            if len(txt.strip()) < 20 and ocr and ocr_pages < OCR_PAGE_CAP:
                try:
                    import pytesseract
                    im = page.to_image(resolution=150).original
                    txt = pytesseract.image_to_string(im)
                    ocr_pages += 1
                except Exception as e:
                    ing.warnings.append(f"page {i} OCR failed: {e}")
            elif len(txt.strip()) < 20 and not ocr:
                ing.warnings.append(f"page {i} has no text layer and OCR is unavailable")
            parts.append(f"[page {i}]\n{txt}\n")
        ing.stats["ocr_pages"] = ocr_pages
        try:
            md = pdf.metadata or {}
            meta = [f"{k}: {v}" for k, v in md.items()
                    if k in ("Author", "Creator", "Producer", "Title", "Company")]
        except Exception:
            meta = []
    ing.text = "".join(parts)
    _append_metadata(ing, meta)


def _extract_docx(data, ing):
    import docx
    doc = docx.Document(io.BytesIO(data))
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            lines.append("\t".join(c.text for c in row.cells))
    for section in doc.sections:
        for hp in section.header.paragraphs:
            if hp.text:
                lines.append(hp.text)
        for fp in section.footer.paragraphs:
            if fp.text:
                lines.append(fp.text)
    ing.text = "\n".join(lines) + "\n"
    # comments + tracked-change authors via raw XML
    meta = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            if "word/comments.xml" in names:
                import re as _re
                cx = z.read("word/comments.xml").decode("utf-8", "replace")
                for a in set(_re.findall(r'w:author="([^"]+)"', cx)):
                    meta.append(f"comment author: {a}")
            core = "docProps/core.xml"
            if core in names:
                import re as _re
                cx = z.read(core).decode("utf-8", "replace")
                for tag in ("dc:creator", "cp:lastModifiedBy"):
                    for v in _re.findall(rf"<{tag}>([^<]+)</{tag}>", cx):
                        meta.append(f"{tag}: {v}")
    except Exception as e:
        ing.warnings.append(f"docx metadata: {e}")
    _append_metadata(ing, meta)


def _extract_pptx(data, ing):
    from pptx import Presentation
    prs = Presentation(io.BytesIO(data))
    lines = []
    for i, slide in enumerate(prs.slides, 1):
        ing.markers.append((sum(len(x) + 1 for x in lines), i))
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    lines.append("".join(run.text for run in para.runs))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            lines.append(slide.notes_slide.notes_text_frame.text)
    ing.stats["pages"] = len(prs.slides)
    ing.text = "\n".join(lines) + "\n"


def _extract_xlsx(data, ing):
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    lines = []
    for ws in wb.worksheets:
        lines.append(f"[sheet {ws.title}]")
        for row in ws.iter_rows(values_only=True):
            lines.append("\t".join("" if c is None else str(c) for c in row))
    ing.text = "\n".join(lines) + "\n"


def _extract_image(data, ing):
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    meta = []
    try:
        exif = im._getexif() or {}
        from PIL.ExifTags import TAGS, GPSTAGS
        named = {TAGS.get(k, k): v for k, v in exif.items()}
        if "Artist" in named:
            meta.append(f"author: {named['Artist']}")
        if "XPAuthor" in named:
            meta.append(f"author: {named['XPAuthor']}")
        if "BodySerialNumber" in named:
            meta.append(f"serial: {named['BodySerialNumber']}")
        gps = named.get("GPSInfo")
        if gps:
            g = {GPSTAGS.get(k, k): v for k, v in gps.items()}
            lat = _gps_deg(g.get("GPSLatitude"), g.get("GPSLatitudeRef"))
            lon = _gps_deg(g.get("GPSLongitude"), g.get("GPSLongitudeRef"))
            if lat is not None and lon is not None:
                meta.append(f"GPS: {lat:.6f}, {lon:.6f}")
    except Exception as e:
        ing.warnings.append(f"exif: {e}")
    body = ""
    if _ocr_available():
        try:
            import pytesseract
            body = pytesseract.image_to_string(im)
        except Exception as e:
            ing.warnings.append(f"image OCR failed: {e}")
    else:
        ing.warnings.append("image OCR unavailable (no tesseract); EXIF still scanned")
    ing.text = body
    _append_metadata(ing, meta)


def _gps_deg(vals, ref):
    if not vals:
        return None
    try:
        d, m, s = (float(x) for x in vals)
        deg = d + m / 60 + s / 3600
        if ref in ("S", "W"):
            deg = -deg
        return deg
    except Exception:
        return None


def _extract_zip(data, ing, depth=0):
    if depth > ZIP_MAX_DEPTH:
        raise IngestError("archive_limits_exceeded", "zip nesting too deep")
    parts, total, count = [], 0, 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            count += 1
            if count > ZIP_MAX_FILES:
                raise IngestError("archive_limits_exceeded", "too many files in zip")
            if info.compress_size and info.file_size / max(1, info.compress_size) > ZIP_MAX_RATIO:
                raise IngestError("archive_limits_exceeded", "zip compression ratio too high")
            total += info.file_size
            if total > ZIP_MAX_TOTAL:
                raise IngestError("archive_limits_exceeded", "zip too large decompressed")
            sub = z.read(info)
            try:
                child = extract(info.filename, sub, depth=depth + 1)
                parts.append(f"[file {info.filename}]\n{child.text}\n")
                ing.warnings.extend(child.warnings)
            except IngestError:
                raise
            except Exception as e:
                ing.warnings.append(f"{info.filename}: {e}")
    ing.text = "".join(parts)
    ing.stats["archived_files"] = count


def _extract_text(data, ing):
    try:
        ing.text = data.decode("utf-8")
    except UnicodeDecodeError:
        ing.text = data.decode("utf-8", errors="replace")
        ing.warnings.append("non-utf-8 bytes were replaced")


def _append_metadata(ing, meta_lines):
    meta_lines = [m for m in meta_lines if m]
    if not meta_lines:
        return
    if not ing.text.endswith("\n"):
        ing.text += "\n"
    ing.meta_start = len(ing.text) + len("[metadata]\n")
    ing.text += "[metadata]\n" + "\n".join(meta_lines) + "\n"


_DISPATCH = {
    "application/pdf": _extract_pdf,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": _extract_docx,
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": _extract_pptx,
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": _extract_xlsx,
    "image/png": _extract_image, "image/jpeg": _extract_image,
    "image/webp": _extract_image, "image/tiff": _extract_image,
    "application/zip": _extract_zip,
    "text/plain": _extract_text,
}


def extract(filename: str, data: bytes, depth: int = 0) -> Ingested:
    if len(data) > UPLOAD_CAP and depth == 0:
        raise IngestError("payload_too_large", "upload exceeds 25 MB")
    kind = sniff(data)
    ing = Ingested(detected_type=kind)
    fn = _DISPATCH.get(kind)
    if fn is None:
        raise IngestError("unsupported_media_type",
                          f"unsupported type {kind}; supported: pdf, docx, pptx, "
                          "xlsx, images, zip, text")
    try:
        if kind == "application/zip":
            _extract_zip(data, ing, depth=depth)
        else:
            fn(data, ing)
    except IngestError:
        raise
    except Exception as e:
        # a malformed file must never crash the server: report a clean 4xx
        raise IngestError("invalid_request", f"could not parse {kind}: {e}")
    return ing
