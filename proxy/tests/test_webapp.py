"""Web app: UI route, redaction levels, and in-memory file upload."""

from __future__ import annotations

import io

from proxy import extract, levels


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "ForgeLM Privacy Firewall" in r.text
    assert "<textarea" in r.text


def test_level_filters_types(client):
    text = "Priya Sharma, PAN ABCDE1234F, mail priya@x.com"
    # level 1 (Critical): ID yes, NAME/EMAIL no
    r = client.post("/redact", json={"text": text, "level": 1})
    body = r.json()
    assert "ID" in body["counts"]
    assert "NAME" not in body["counts"]
    assert "EMAIL" not in body["counts"]
    # level 3 (Aggressive): everything
    r3 = client.post("/redact", json={"text": text, "level": 3})
    c3 = r3.json()["counts"]
    assert {"NAME", "ID", "EMAIL"} <= set(c3)


def test_explicit_types_override(client):
    text = "Priya Sharma mail priya@x.com call +91 98765 43210"
    r = client.post("/redact", json={"text": text, "types": ["EMAIL"]})
    counts = r.json()["counts"]
    assert set(counts) == {"EMAIL"}


def test_block_style_irreversible(client):
    r = client.post("/redact", json={"text": "mail priya@x.com", "style": "block"})
    body = r.json()
    assert "█" in body["redacted_text"]
    assert "[EMAIL" not in body["redacted_text"]


def test_redact_file_txt(client):
    content = b"Contact Priya Sharma at priya@x.com about PAN ABCDE1234F"
    r = client.post("/redact_file?profile=standard",
                    files={"file": ("note.txt", content, "text/plain")})
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "note.txt"
    assert body["stats"]["chars"] == len(content)
    assert set(body["counts"]) >= {"NAME", "EMAIL", "ID"}
    assert body["detected_type"] == "text/plain"


def test_redact_file_docx(client):
    try:
        import docx
    except Exception:
        import pytest
        pytest.skip("python-docx not installed")
    doc = docx.Document()
    doc.add_paragraph("Priya Sharma lives at 12 Oak St, Springfield, CA 90210.")
    doc.add_paragraph("Reach her at priya@example.com or +91 98765 43210.")
    buf = io.BytesIO()
    doc.save(buf)
    r = client.post("/redact_file?profile=standard",
                    files={"file": ("resume.docx", buf.getvalue(),
                                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document")})
    assert r.status_code == 200
    counts = r.json()["counts"]
    assert "EMAIL" in counts and "PHONE" in counts


def test_redact_file_empty_400(client):
    r = client.post("/redact_file",
                    files={"file": ("empty.txt", b"   ", "text/plain")})
    assert r.status_code == 400


def test_extract_txt_unit():
    assert extract.extract_text("a.txt", b"hello world") == "hello world"


def test_levels_resolve():
    assert levels.resolve_types(1, None) == {"CARD", "SSN", "ID", "ACCOUNT"}
    assert levels.resolve_types(3, None) == set(levels.ALL_TYPES)
    assert levels.resolve_types(None, ["EMAIL", "BOGUS"]) == {"EMAIL"}
