
import pymupdf

from slrresearch.services.download_eligibility.pdf_validator import (
    PDFValidator,
)


def create_valid_pdf(path):
    """Crée un véritable PDF pour les tests."""

    document = pymupdf.open()

    page = document.new_page()
    page.insert_text((50, 50), "Scientific article test")

    document.save(str(path))
    document.close()


def test_validator_accepts_valid_pdf(tmp_path):
    """Un PDF valide contenant une page est accepté."""

    pdf_path = tmp_path / "valid.pdf"
    create_valid_pdf(pdf_path)

    validator = PDFValidator()
    result = validator.validate(str(pdf_path))

    assert result["valid"] is True
    assert result["page_count"] == 1
    assert result["error"] is None


def test_validator_rejects_missing_file(tmp_path):
    """Un fichier inexistant est rejeté."""

    pdf_path = tmp_path / "missing.pdf"

    validator = PDFValidator()
    result = validator.validate(str(pdf_path))

    assert result["valid"] is False
    assert result["page_count"] == 0


def test_validator_rejects_wrong_extension(tmp_path):
    """Un fichier avec une mauvaise extension est rejeté."""

    file_path = tmp_path / "article.txt"
    file_path.write_text("Some content")

    validator = PDFValidator()
    result = validator.validate(str(file_path))

    assert result["valid"] is False
    assert ".pdf" in result["error"]


def test_validator_rejects_empty_file(tmp_path):
    """Un fichier PDF vide est rejeté."""

    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"")

    validator = PDFValidator()
    result = validator.validate(str(pdf_path))

    assert result["valid"] is False
    assert "vide" in result["error"]


def test_validator_rejects_non_pdf_content(tmp_path):
    """Un fichier qui n'est pas réellement un PDF est rejeté."""

    pdf_path = tmp_path / "fake.pdf"
    pdf_path.write_bytes(b"<html>Not a PDF</html>")

    validator = PDFValidator()
    result = validator.validate(str(pdf_path))

    assert result["valid"] is False
    assert "pas un PDF" in result["error"]


def test_validator_rejects_corrupted_pdf(tmp_path):
    """Un fichier avec une signature PDF mais corrompu est rejeté."""

    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\nThis is not a valid PDF")

    validator = PDFValidator()
    result = validator.validate(str(pdf_path))

    assert result["valid"] is False
    assert "corrompu" in result["error"].lower()


