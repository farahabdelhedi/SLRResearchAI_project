
from unittest.mock import patch

import pymupdf
from PIL import Image
import io
import pymupdf
from unittest.mock import patch, MagicMock

from slrresearch.services.download_eligibility.pdf_text_extractor import (
    PDFTextExtractor,
)


def create_test_pdf(path):
    """Crée un PDF de deux pages avec du texte."""

    document = pymupdf.open()

    page1 = document.new_page()
    page1.insert_text((50, 50), "Artificial Intelligence in Healthcare")

    page2 = document.new_page()
    page2.insert_text((50, 50), "Machine Learning and Medical Diagnosis")

    document.save(str(path))
    document.close()


def test_extracts_text_from_multiple_pages(tmp_path):
    """Vérifie l'extraction du texte de toutes les pages."""

    pdf_path = tmp_path / "article.pdf"
    create_test_pdf(pdf_path)

    extractor = PDFTextExtractor()
    result = extractor.extract("W123", str(pdf_path))

    assert result.success is True
    assert result.paper_id == "W123"
    assert len(result.pages) == 2

    assert "Artificial Intelligence" in result.pages[0].text
    assert "Machine Learning" in result.pages[1].text

    assert "Artificial Intelligence" in result.full_text
    assert "Machine Learning" in result.full_text

    assert result.extraction_method == "direct"
    assert result.ocr_pages == []


def test_extract_succeeds_when_some_pages_have_no_text(tmp_path):
    pdf_path = tmp_path / "partially_extractable.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 50), "Extractable article text")
        document.new_page()
        document.save(str(pdf_path))

    result = PDFTextExtractor().extract("W123", str(pdf_path))

    assert result.success is True
    assert "Extractable article text" in result.full_text
    assert result.pages[0].success is True
    assert result.pages[1].success is False
    assert "Page 2" in result.error


def test_page_numbers_start_at_one(tmp_path):
    """Vérifie que la numérotation des pages commence à 1."""

    pdf_path = tmp_path / "article.pdf"
    create_test_pdf(pdf_path)

    extractor = PDFTextExtractor()
    result = extractor.extract("W123", str(pdf_path))

    assert result.pages[0].page_number == 1
    assert result.pages[1].page_number == 2


def test_returns_error_for_invalid_pdf(tmp_path):
    """Vérifie la gestion d'un fichier PDF invalide."""

    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_bytes(b"This is not a PDF")

    extractor = PDFTextExtractor()
    result = extractor.extract("W123", str(pdf_path))

    assert result.success is False
    assert result.full_text == ""
    assert result.pages == []
    assert result.error is not None


def test_needs_ocr_when_text_is_empty():
    extractor = PDFTextExtractor()

    assert extractor._needs_ocr("") is True


def test_does_not_need_ocr_when_text_is_short_but_readable():
    extractor = PDFTextExtractor()

    assert extractor._needs_ocr("Research Methodology") is False


def test_does_not_need_ocr_when_text_is_long_and_readable():
    extractor = PDFTextExtractor()

    text = (
        "Artificial intelligence is increasingly used in healthcare. "
        "Machine learning helps doctors improve medical diagnosis. "
        "This scientific article presents several applications."
    )

    assert extractor._needs_ocr(text) is False


def test_needs_ocr_when_text_contains_many_incoherent_characters():
    extractor = PDFTextExtractor()

    text = "@" * 100

    assert extractor._needs_ocr(text) is True

def test_detects_images_in_pdf_page():
    extractor = PDFTextExtractor()

    class FakePage:
        def get_images(self, full=True):
            return [(1, 0, 0, 0, 0, 0)]

    page = FakePage()

    assert extractor._page_has_images(page) is True


def test_detects_page_without_images():
    extractor = PDFTextExtractor()

    class FakePage:
        def get_images(self, full=True):
            return []

    page = FakePage()

    assert extractor._page_has_images(page) is False

def test_extracts_text_with_ocr():
    extractor = PDFTextExtractor()

    class FakePixmap:
        def tobytes(self, output):
            return b"fake_image"

    class FakePage:
        def get_pixmap(self, matrix):
            return FakePixmap()

    # On simule Tesseract pour tester notre méthode
    # sans dépendre d'un véritable document scanné.
    from unittest.mock import patch

    with patch(
        "slrresearch.services.download_eligibility.pdf_text_extractor.Image.open"
    ), patch(
        "slrresearch.services.download_eligibility.pdf_text_extractor.pytesseract.image_to_string",
        return_value="Artificial Intelligence in Healthcare",
    ):
        result = extractor._extract_with_ocr(FakePage())

    assert result == "Artificial Intelligence in Healthcare"

def test_extract_keeps_native_text_without_ocr(tmp_path):
    extractor = PDFTextExtractor()

    pdf_path = tmp_path / "native_text.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text(
            (50, 50),
            "Artificial Intelligence in Healthcare",
        )
        document.save(str(pdf_path))

    result = extractor.extract("paper_1", str(pdf_path))

    assert result.success is True
    assert result.extraction_method == "direct"
    assert result.ocr_pages == []
    assert "Artificial Intelligence" in result.full_text

def test_extract_uses_ocr_for_scanned_page(tmp_path):
    from unittest.mock import patch

    extractor = PDFTextExtractor()
    pdf_path = tmp_path / "scanned.pdf"

    # Créer un PDF contenant une image.
    image = Image.new("RGB", (300, 150), "white")

    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_image(
            pymupdf.Rect(50, 50, 350, 200),
            stream=image_bytes.getvalue(),
        )
        document.save(str(pdf_path))

    with patch.object(
        extractor,
        "_extract_embedded_images_text",
        return_value="Scanned scientific article",
    ) as mock_ocr:

        result = extractor.extract("paper_2", str(pdf_path))

    assert result.success is True
    assert result.full_text == "Scanned scientific article"
    assert result.extraction_method == "ocr"
    assert result.ocr_pages == [1]
    mock_ocr.assert_called_once()
def test_extracts_text_from_embedded_image():
    extractor = PDFTextExtractor()

    image_bytes = b"fake image bytes"

    with patch("slrresearch.services.download_eligibility.pdf_text_extractor.Image.open") as mock_open:
        with patch("slrresearch.services.download_eligibility.pdf_text_extractor.pytesseract.image_to_string") as mock_ocr:

            mock_open.return_value = "fake image"
            mock_ocr.return_value = "Extracted text from image"

            result = extractor._extract_image_text(image_bytes)

    assert result == "Extracted text from image"
    mock_ocr.assert_called_once()
def test_extracts_text_from_embedded_images():
    extractor = PDFTextExtractor()

    page = MagicMock()
    page.get_images.return_value = [(10,), (20,)]

    page.parent.extract_image.side_effect = [
        {"image": b"image1"},
        {"image": b"image2"},
    ]

    with patch.object(
        extractor,
        "_extract_image_text",
        side_effect=["Text image 1", "Text image 2"],
    ) as mock_ocr:

        result = extractor._extract_embedded_images_text(page)

    assert result == "Text image 1\n\nText image 2"
    assert mock_ocr.call_count == 2

def test_does_not_process_duplicate_embedded_images():
    extractor = PDFTextExtractor()

    page = MagicMock()
    page.get_images.return_value = [(10,), (10,)]

    page.parent.extract_image.return_value = {
        "image": b"image1"
    }

    with patch.object(
        extractor,
        "_extract_image_text",
        return_value="Extracted text",
    ) as mock_ocr:

        result = extractor._extract_embedded_images_text(page)

    assert result == "Extracted text"
    assert mock_ocr.call_count == 1
def test_extracts_mixed_page_content(tmp_path):
    extractor = PDFTextExtractor()
    pdf_path = tmp_path / "mixed.pdf"

    # Créer une page avec du texte natif et une image.
    image = Image.new("RGB", (300, 150), "white")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (50, 50),
            "Native text from the PDF",
        )

        page.insert_image(
            pymupdf.Rect(50, 80, 350, 230),
            stream=image_bytes.getvalue(),
        )

        document.save(str(pdf_path))

    with patch.object(
        extractor,
        "_extract_embedded_images_text",
        return_value="OCR text from embedded image",
    ) as mock_ocr:

        result = extractor.extract("paper_3", str(pdf_path))

    assert result.success is True
    assert "Native text from the PDF" in result.full_text
    assert "OCR text from embedded image" in result.full_text
    assert result.extraction_method == "mixed"
    assert result.pages[0].extraction_method == "mixed"
    assert result.ocr_pages == [1]

    mock_ocr.assert_called_once()