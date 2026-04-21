"""
tests/test_api.py

Integration tests for the DocuVision API.
Run with: pytest tests/ -v

Most tests use a minimal hand-built PDF so we don't need a real invoice file.
The sample_invoice.pdf tests are skipped if the file doesn't exist.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

TESTS_DIR = Path(__file__).parent
SAMPLE_PDF = TESTS_DIR / "sample_invoice.pdf"


def _minimal_pdf() -> bytes:
    # hand-built minimal PDF with invoice-like text
    # not pretty but avoids needing reportlab/fpdf as a test dep
    return b"""%PDF-1.4
1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj
2 0 obj<</Type /Pages /Kids [3 0 R] /Count 1>>endobj
3 0 obj<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
  /Contents 4 0 R /Resources <</Font <</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 210>>
stream
BT
/F1 12 Tf
50 750 Td (INVOICE) Tj
0 -20 Td (Vendor: Acme Corp) Tj
0 -20 Td (Date: 2024-01-15) Tj
0 -20 Td (Invoice #: INV-2024-001) Tj
0 -20 Td (Total: $1250.00) Tj
0 -20 Td (Tax: $125.00) Tj
0 -20 Td (Subtotal: $1125.00) Tj
ET
endstream
endobj
5 0 obj<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000062 00000 n
0000000119 00000 n
0000000274 00000 n
0000000536 00000 n
trailer<</Size 6 /Root 1 0 R>>
startxref
617
%%EOF"""


class TestHealth:
    def test_returns_ok(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "ocr_ready" in data
        assert "layout_ready" in data


class TestUpload:
    def test_valid_pdf(self):
        pdf = SAMPLE_PDF.read_bytes() if SAMPLE_PDF.exists() else _minimal_pdf()
        r = client.post("/upload", files={"file": ("invoice.pdf", io.BytesIO(pdf), "application/pdf")})
        assert r.status_code == 200
        data = r.json()
        assert data["success"] is True
        assert "document_id" in data
        result = data["result"]
        for field in ("vendor", "date", "total", "line_items", "ocr_confidence", "processing_time_ms"):
            assert field in result

    def test_wrong_content_type(self):
        r = client.post("/upload", files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")})
        assert r.status_code == 415

    def test_missing_file(self):
        r = client.post("/upload")
        assert r.status_code == 422


class TestBatch:
    def test_single_file(self):
        pdf = _minimal_pdf()
        r = client.post("/batch", files=[("files", ("inv1.pdf", io.BytesIO(pdf), "application/pdf"))])
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 1

    def test_too_many_files(self):
        pdf = _minimal_pdf()
        files = [("files", (f"f{i}.pdf", io.BytesIO(pdf), "application/pdf")) for i in range(21)]
        r = client.post("/batch", files=files)
        assert r.status_code == 422


class TestExtractionSchema:
    def test_field_confidence_in_range(self):
        pdf = _minimal_pdf()
        r = client.post("/upload", files={"file": ("inv.pdf", io.BytesIO(pdf), "application/pdf")})
        assert r.status_code == 200
        result = r.json()["result"]

        for fname in ("vendor", "date", "total", "subtotal", "tax"):
            assert fname in result
            assert "value" in result[fname]
            assert "confidence" in result[fname]
            conf = result[fname]["confidence"]
            assert 0.0 <= conf <= 1.0, f"{fname}.confidence out of range: {conf}"
