
from unittest.mock import Mock, patch

from slrresearch.core.react.contracts import PaperRecord
from slrresearch.services.download_eligibility.pdf_source_resolver import (
    PDFSourceResolver,
)


def create_paper():
    return PaperRecord(
        id="W123456",
        title="Artificial Intelligence in Healthcare",
        abstract="A scientific paper about AI.",
        doi="10.1234/example",
        source="openalex",
        url="",
        open_access=True,
    )


def create_pdf_head_response():
    response = Mock()
    response.headers = {"Content-Type": "application/pdf"}
    return response


@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.head"
)
@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.get"
)
def test_resolver_finds_pdf_with_openalex(mock_get, mock_head):
    """OpenAlex trouve un PDF et le serveur confirme son type."""

    response = Mock()
    response.json.return_value = {
        "best_oa_location": {
            "pdf_url": "https://example.com/paper.pdf"
        },
        "locations": [],
    }
    mock_get.return_value = response
    mock_head.return_value = create_pdf_head_response()

    resolver = PDFSourceResolver()
    result = resolver.resolve(create_paper())

    assert result.status == "found"
    assert result.pdf_url == "https://example.com/paper.pdf"
    mock_get.assert_called_once()
    mock_head.assert_called_once()


@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.head"
)
@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.get"
)
def test_resolver_uses_semantic_scholar_if_openalex_fails(
    mock_get,
    mock_head,
):
    """Semantic Scholar est utilisé si OpenAlex ne trouve pas de PDF."""

    openalex_response = Mock()
    openalex_response.json.return_value = {
        "best_oa_location": None,
        "locations": [],
    }

    semantic_response = Mock()
    semantic_response.json.return_value = {
        "openAccessPdf": {
            "url": "https://example.com/semantic-paper.pdf"
        }
    }

    mock_get.side_effect = [
        openalex_response,
        semantic_response,
    ]
    mock_head.return_value = create_pdf_head_response()

    resolver = PDFSourceResolver()
    result = resolver.resolve(create_paper())

    assert result.status == "found"
    assert result.pdf_url == "https://example.com/semantic-paper.pdf"
    assert mock_get.call_count == 2
    mock_head.assert_called_once()


@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.head"
)
@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.get"
)
def test_resolver_returns_not_found_when_no_pdf_exists(
    mock_get,
    mock_head,
):
    """Aucune des deux sources ne trouve de PDF."""

    openalex_response = Mock()
    openalex_response.json.return_value = {
        "best_oa_location": None,
        "locations": [],
    }

    semantic_response = Mock()
    semantic_response.json.return_value = {
        "openAccessPdf": None
    }

    mock_get.side_effect = [
        openalex_response,
        semantic_response,
    ]

    resolver = PDFSourceResolver()
    result = resolver.resolve(create_paper())

    assert result.status == "not_found"
    assert result.pdf_url == ""
    assert mock_get.call_count == 2
    mock_head.assert_not_called()


@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.head"
)
@patch(
    "slrresearch.services.download_eligibility.pdf_source_resolver.httpx.get"
)
def test_resolver_rejects_html_candidate(mock_get, mock_head):
    """Une URL qui annonce une page HTML est rejetée."""

    response = Mock()
    response.json.return_value = {
        "best_oa_location": {
            "pdf_url": "https://example.com/article.pdf"
        },
        "locations": [],
    }

    mock_get.return_value = response

    html_response = Mock()
    html_response.headers = {"Content-Type": "text/html"}
    mock_head.return_value = html_response

    resolver = PDFSourceResolver()
    result = resolver.resolve(create_paper())

    assert result.status == "not_found"
    mock_head.assert_called_once()
