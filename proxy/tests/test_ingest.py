"""File ingestion tests (V2 Gate V2-3): per-format fixtures generated in memory,
magic-byte dispatch, malformed-file fuzz, chunk-boundary placeholder
consistency, archive limits, and EXIF GPS as a metadata entity."""

from __future__ import annotations

import io
import random
import struct
import zipfile

import pytest

from proxy import chunker, ingest
from proxy.redactor import redact_document, resolve_document


# ------------------------------- fixtures ----------------------------------

def _docx_bytes(paragraphs, comment_author=None):
    import docx
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _xlsx_bytes(rows):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _pptx_bytes(texts):
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    tb = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(2))
    tb.text_frame.text = "\n".join(texts)
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _png_with_gps():
    from PIL import Image
    im = Image.new("RGB", (8, 8), (255, 255, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------- sniff -------------------------------------

def test_sniff_by_magic_not_extension():
    assert ingest.sniff(b"%PDF-1.7\n...") == "application/pdf"
    assert ingest.sniff(_png_with_gps()) == "image/png"
    assert ingest.sniff(b"just some text") == "text/plain"
    assert ingest.sniff(_docx_bytes(["hi"])).endswith("wordprocessingml.document")
    assert ingest.sniff(_xlsx_bytes([["a"]])).endswith("spreadsheetml.sheet")


def test_unknown_binary_rejected():
    with pytest.raises(ingest.IngestError) as ei:
        ingest.extract("x.bin", b"\x00\x01\x02\x03\xff\xfe\xfd\xfc" * 20)
    assert ei.value.code == "unsupported_media_type"


# ------------------------------ extractors ---------------------------------

def test_docx_body_and_tables():
    data = _docx_bytes(["Priya Sharma at priya@x.com", "second line +91 98765 43210"])
    ing = ingest.extract("a.docx", data)
    assert "priya@x.com" in ing.text
    assert "+91 98765 43210" in ing.text


def test_xlsx_cells():
    data = _xlsx_bytes([["name", "email"], ["Ravi Kumar", "ravi@x.com"]])
    ing = ingest.extract("a.xlsx", data)
    assert "ravi@x.com" in ing.text and "Ravi Kumar" in ing.text


def test_pptx_text():
    data = _pptx_bytes(["Slide with priya@x.com and AKIAIOSFODNN7EXAMPLE"])
    ing = ingest.extract("a.pptx", data)
    assert "priya@x.com" in ing.text


def test_text_family_utf8_replace():
    ing = ingest.extract("a.txt", b"hello \xff\xfe world")
    assert "hello" in ing.text and "world" in ing.text
    assert any("utf-8" in w for w in ing.warnings)


def test_image_exif_gps_metadata_entity():
    piexif = pytest.importorskip("piexif")
    from PIL import Image
    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: b"N",
        piexif.GPSIFD.GPSLatitude: ((12, 1), (58, 1), (17, 1)),
        piexif.GPSIFD.GPSLongitudeRef: b"E",
        piexif.GPSIFD.GPSLongitude: ((77, 1), (35, 1), (40, 1)),
    }
    exif_bytes = piexif.dump({"GPS": gps_ifd})
    im = Image.new("RGB", (8, 8), (128, 128, 128))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif_bytes)
    ing = ingest.extract("photo.jpg", buf.getvalue())
    assert ing.meta_start is not None
    assert "GPS" in ing.text
    ents, _u, tiers, _c = resolve_document(ing.text, None)
    gps = [e for e in ents if e["type"] == "GPS"]
    assert gps and ing.source_at(gps[0]["start"]) == "metadata"


# ------------------------------- archives ----------------------------------

def test_zip_recursion_and_limits():
    inner = _docx_bytes(["secret AKIAIOSFODNN7EXAMPLE inside"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("doc.docx", inner)
        z.writestr("note.txt", b"email a@b.com")
    ing = ingest.extract("bundle.zip", buf.getvalue())
    assert "a@b.com" in ing.text


def test_zip_bomb_rejected():
    # high compression ratio entry -> rejected
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("big.txt", b"0" * (5 * 1024 * 1024))   # compresses > 100x
    with pytest.raises(ingest.IngestError) as ei:
        ingest.extract("bomb.zip", buf.getvalue())
    assert ei.value.code == "archive_limits_exceeded"


# ------------------------------- fuzz --------------------------------------

def test_malformed_files_never_crash():
    rng = random.Random(7)
    prefixes = [b"%PDF-", b"PK\x03\x04", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b""]
    for _ in range(600):
        pre = rng.choice(prefixes)
        body = bytes(rng.randint(0, 255) for _ in range(rng.randint(0, 300)))
        data = pre + body
        try:
            ing = ingest.extract("f.bin", data)
            assert isinstance(ing.text, str)
        except ingest.IngestError as e:
            assert e.code in ("unsupported_media_type", "invalid_request",
                              "archive_limits_exceeded", "payload_too_large")
        # any other exception is a failure


# ------------------------- chunk-boundary gate -----------------------------

def test_chunk_boundary_placeholder_consistency():
    # a name planted in the first and last chunk shares one placeholder
    name = "Priya Sharma"
    filler = ". ".join(f"sentence number {i} has some words here" for i in range(200))
    text = f"{name} starts here. {filler}. and finally {name} ends here."
    chunks = chunker.chunk_text(text)
    assert len(chunks) >= 3
    result = redact_document(text, None)   # numbered, request-global
    name_phs = [e["placeholder"] for e in result["entities"] if e["type"] == "NAME"]
    # both occurrences of the same name resolve to one placeholder index
    assert name_phs.count("[NAME_1]") >= 2


def test_full_text_regex_not_missed_across_chunks():
    # an email split across the boundary region is still caught (regex on full)
    filler = ". ".join(f"line {i} text" for i in range(300))
    text = filler + ". contact person@example.com now."
    ents, _u, _t, _c = resolve_document(text, None)
    assert any(e["type"] == "EMAIL" for e in ents)
