
from unittest.mock import Mock, patch

from slrresearch.schemas.download_eligibility import PDFRetrievalResult
from slrresearch.services.download_eligibility.pdf_downloader import (
    PDFDownloader,
)


def create_retrieval():
    return PDFRetrievalResult(
        paper_id="W123456",
        status="found",
        pdf_url="https://example.com/paper.pdf",
    )


@patch(
    "slrresearch.services.download_eligibility.pdf_downloader.httpx.stream"
)
def test_downloader_downloads_valid_pdf(mock_stream, tmp_path):
    """Le téléchargement d'un PDF valide réussit."""

    response = Mock()
    response.iter_bytes.return_value = [
        b"%PDF-1.7\n",
        b"Contenu du document",
    ]

    mock_stream.return_value.__enter__.return_value = response

    downloader = PDFDownloader(output_dir=str(tmp_path))
    result = downloader.download(create_retrieval())

    assert result.status == "found"
    assert result.local_path is not None

    pdf_path = tmp_path / "W123456.pdf"

    assert pdf_path.exists()
    assert pdf_path.read_bytes() == (
        b"%PDF-1.7\nContenu du document"
    )


@patch(
    "slrresearch.services.download_eligibility.pdf_downloader.httpx.stream"
)
def test_downloader_rejects_invalid_file(mock_stream, tmp_path):
    """Un fichier qui n'est pas un PDF est rejeté."""

    response = Mock()
    response.iter_bytes.return_value = [
        b"<html>Page not found</html>"
    ]

    mock_stream.return_value.__enter__.return_value = response

    downloader = PDFDownloader(output_dir=str(tmp_path))
    result = downloader.download(create_retrieval())

    assert result.status == "invalid_pdf"
    assert result.local_path is None
    assert not (tmp_path / "W123456.pdf").exists()


def test_downloader_skips_when_pdf_not_found(tmp_path):
    """Aucun téléchargement si aucun PDF n'a été trouvé."""

    retrieval = PDFRetrievalResult(
        paper_id="W123456",
        status="not_found",
        error="Aucun PDF disponible.",
    )

    downloader = PDFDownloader(output_dir=str(tmp_path))
    result = downloader.download(retrieval)

    assert result.status == "not_found"
    assert result.local_path is None
