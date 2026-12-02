
import pytest

from slrresearch.rag.chunking import (
    chunk_pages,
    validate_chunking,
)
from slrresearch.schemas.download_eligibility import (
    PDFPageText,
    PDFTextExtractionResult,
)


def make_extraction(pages):
    return PDFTextExtractionResult(
        paper_id="paper_1",
        full_text="\n".join(page.text for page in pages),
        pages=pages,
        extraction_method="direct",
        success=True,
    )


def test_validate_chunking():
    assert validate_chunking(400, 80) == 320


@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, 100),
        (100, 120),
        (100, -1),
    ],
)
def test_validate_chunking_rejects_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        validate_chunking(size, overlap)


def test_chunk_pages_creates_chunks():
    page = PDFPageText(
        page_number=3,
        text="A" * 900,
        extraction_method="direct",
        success=True,
    )
    extraction = make_extraction([page])

    chunks = chunk_pages(extraction, size=400, overlap=80)

    assert len(chunks) == 3
    assert chunks[0].paper_id == "paper_1"
    assert chunks[0].page == 3
    assert chunks[0].chunk_id == "paper_1_p3_c1"
    assert len(chunks[0].text) == 400


def test_chunk_pages_preserves_page_numbers():
    pages = [
        PDFPageText(
            page_number=2,
            text="First page content.",
            extraction_method="direct",
        ),
        PDFPageText(
            page_number=7,
            text="Second page content.",
            extraction_method="direct",
        ),
    ]
    extraction = make_extraction(pages)

    chunks = chunk_pages(extraction)

    assert [chunk.page for chunk in chunks] == [2, 7]


def test_chunk_pages_skips_failed_and_empty_pages():
    pages = [
        PDFPageText(
            page_number=1,
            text="Valid content.",
            extraction_method="direct",
            success=True,
        ),
        PDFPageText(
            page_number=2,
            text="Failed content.",
            extraction_method="direct",
            success=False,
        ),
        PDFPageText(
            page_number=3,
            text="   ",
            extraction_method="direct",
            success=True,
        ),
    ]
    extraction = make_extraction(pages)

    chunks = chunk_pages(extraction)

    assert len(chunks) == 1
    assert chunks[0].page == 1
