from slrresearch.schemas.download_eligibility import PDFTextExtractionResult
from slrresearch.schemas.evidence_extraction import Chunk


def validate_chunking(size: int, overlap: int) -> int:
    if size <= 0 or not (0 <= overlap < size):
        raise ValueError(
            "size must be positive and overlap must be "
            "between 0 and size - 1"
        )

    return size - overlap


def chunk_pages(
    extraction: PDFTextExtractionResult,
    size: int = 400,
    overlap: int = 80,
) -> list[Chunk]:
    step = validate_chunking(size, overlap)
    chunks = []

    for page in extraction.pages:
        if not page.success or not page.text.strip():
            continue

        for chunk_number, start in enumerate(
            range(0, len(page.text), step),
            start=1,
        ):
            text = page.text[start:start + size].strip()

            if not text:
                continue

            chunks.append(
                Chunk(
                    paper_id=extraction.paper_id,
                    chunk_id=(
                        f"{extraction.paper_id}_"
                        f"p{page.page_number}_c{chunk_number}"
                    ),
                    page=page.page_number,
                    text=text,
                )
            )

    return chunks