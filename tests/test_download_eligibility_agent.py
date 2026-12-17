
from unittest.mock import Mock

import pytest

from slrresearch.agents.download_eligibility_agent import (
    DownloadEligibilityAgent,
)
from slrresearch.core.react.contracts import PaperRecord
from slrresearch.schemas.download_eligibility import (
    PDFRetrievalResult,
    PDFPageText,
    PDFTextExtractionResult,
    FullTextEligibilityDecision,
)


@pytest.fixture
def paper():
    return PaperRecord(
        id="paper-001",
        title="Artificial Intelligence in Healthcare",
        abstract="A study about AI.",
        doi="10.1234/example",
        source="openalex",
        url="",
        open_access=True,
    )


@pytest.fixture
def services():
    resolver = Mock()
    downloader = Mock()
    validator = Mock()
    extractor = Mock()
    evaluator = Mock()

    resolver.resolve.return_value = PDFRetrievalResult(
        paper_id="paper-001",
        status="found",
        pdf_url="https://example.com/paper.pdf",
    )

    downloader.download.return_value = PDFRetrievalResult(
        paper_id="paper-001",
        status="found",
        pdf_url="https://example.com/paper.pdf",
        local_path="data/pdfs/paper-001.pdf",
    )

    validator.validate.return_value = {
        "valid": True,
        "error": None,
        "page_count": 10,
    }

    extractor.extract.return_value = PDFTextExtractionResult(
        paper_id="paper-001",
        full_text="Full scientific article text.",
        extraction_method="direct",
        success=True,
    )

    evaluator.evaluate.return_value = FullTextEligibilityDecision(
        paper_id="paper-001",
        decision="include",
        confidence=0.95,
        reasons=["The article satisfies the criteria."],
        evidence=["Machine learning was used."],
        needs_human_review=False,
    )

    return {
        "resolver": resolver,
        "downloader": downloader,
        "validator": validator,
        "extractor": extractor,
        "evaluator": evaluator,
    }


@pytest.fixture
def agent(services):
    return DownloadEligibilityAgent(
        model=object(),
        resolver=services["resolver"],
        downloader=services["downloader"],
        validator=services["validator"],
        extractor=services["extractor"],
        evaluator=services["evaluator"],
    )


def test_agent_processes_and_includes_paper(
    agent, paper, services
):
    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
        exclusion_criteria=[],
    )

    assert len(result.papers) == 1
    assert result.papers[0].status == "completed"
    assert result.papers[0].eligibility.decision == "include"

    assert len(result.included_papers) == 1
    assert result.included_papers[0].id == paper.id
    assert result.excluded_papers == []
    assert result.human_review_queue == []

    services["resolver"].resolve.assert_called_once_with(paper)
    services["downloader"].download.assert_called_once()
    services["validator"].validate.assert_called_once()
    services["extractor"].extract.assert_called_once()
    services["evaluator"].evaluate.assert_called_once()


def test_agent_evaluates_text_from_partially_extracted_pdf(
    agent, paper, services
):
    services["extractor"].extract.return_value = PDFTextExtractionResult(
        paper_id=paper.id,
        full_text="Text from the pages that were extractable.",
        extraction_method="direct",
        pages=[
            PDFPageText(
                page_number=1,
                text="Text from the pages that were extractable.",
                extraction_method="direct",
            ),
            PDFPageText(
                page_number=2,
                text="",
                extraction_method="direct",
                success=False,
            ),
        ],
        success=True,
        error="Page 2: no extractable text.",
    )

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers[0].status == "completed"
    assert result.included_papers == [paper]
    services["evaluator"].evaluate.assert_called_once()
    assert services["evaluator"].evaluate.call_args.kwargs["full_text"] == (
        "Text from the pages that were extractable."
    )


def test_agent_publishes_progress_and_reuses_completed_papers(
    agent, paper, services
):
    previous_result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )
    services["resolver"].reset_mock()
    progress = []

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
        previous_result=previous_result,
        progress_callback=progress.append,
    )

    assert result.papers == previous_result.papers
    assert result.total_papers == 1
    assert result.current_paper_id is None
    assert progress == []
    services["resolver"].resolve.assert_not_called()


def test_agent_publishes_current_and_completed_article_progress(
    agent, paper
):
    progress = []

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
        progress_callback=progress.append,
    )

    assert [item.current_paper_id for item in progress] == [
        paper.id,
        None,
    ]
    assert len(progress[0].papers) == 0
    assert len(progress[1].papers) == 1
    assert result.current_paper_id is None


def test_agent_reprocesses_results_when_criteria_change(
    agent, paper, services
):
    previous_result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )
    services["resolver"].reset_mock()

    agent.run(
        papers=[paper],
        inclusion_criteria=["Uses machine learning"],
        previous_result=previous_result,
    )

    services["resolver"].resolve.assert_called_once_with(paper)


def test_agent_handles_pdf_not_found(agent, paper, services):
    services["resolver"].resolve.return_value = PDFRetrievalResult(
        paper_id=paper.id,
        status="not_found",
        error="No PDF available.",
    )

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers[0].status == "download_failed"
    assert result.papers[0].error is not None
    assert result.included_papers == []
    assert result.excluded_papers == []
    assert result.human_review_queue == [paper.id]

    services["downloader"].download.assert_not_called()
    services["validator"].validate.assert_not_called()
    services["extractor"].extract.assert_not_called()
    services["evaluator"].evaluate.assert_not_called()


def test_agent_handles_invalid_pdf(agent, paper, services):
    services["validator"].validate.return_value = {
        "valid": False,
        "error": "Corrupted PDF.",
        "page_count": 0,
    }

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers[0].status == "download_failed"
    assert result.papers[0].retrieval.status == "invalid_pdf"
    assert result.papers[0].error == "Corrupted PDF."
    assert result.human_review_queue == [paper.id]

    services["extractor"].extract.assert_not_called()
    services["evaluator"].evaluate.assert_not_called()


def test_agent_handles_extraction_failure(agent, paper, services):
    services["extractor"].extract.return_value = (
        PDFTextExtractionResult(
            paper_id=paper.id,
            full_text="",
            extraction_method="direct",
            success=False,
            error="Text extraction failed.",
        )
    )

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers[0].status == "extraction_failed"
    assert result.papers[0].error == "Text extraction failed."
    assert result.human_review_queue == [paper.id]

    services["evaluator"].evaluate.assert_not_called()


def test_agent_handles_excluded_paper(agent, paper, services):
    services["evaluator"].evaluate.return_value = (
        FullTextEligibilityDecision(
            paper_id=paper.id,
            decision="exclude",
            confidence=0.98,
            reasons=["The article does not satisfy the criteria."],
            needs_human_review=False,
        )
    )

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers[0].status == "completed"
    assert result.included_papers == []
    assert result.excluded_papers == [paper.id]
    assert result.human_review_queue == []


def test_agent_sends_uncertain_paper_to_human_review(
    agent, paper, services
):
    services["evaluator"].evaluate.return_value = (
        FullTextEligibilityDecision(
            paper_id=paper.id,
            decision="uncertain",
            confidence=0.55,
            reasons=["The available evidence is insufficient."],
            needs_human_review=True,
        )
    )

    result = agent.run(
        papers=[paper],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers[0].status == "human_review_required"
    assert result.included_papers == []
    assert result.excluded_papers == []
    assert result.human_review_queue == [paper.id]


def test_agent_rejects_empty_inclusion_criteria(agent, paper):
    with pytest.raises(ValueError, match="critère d'inclusion"):
        agent.run(
            papers=[paper],
            inclusion_criteria=[],
        )


def test_agent_accepts_empty_paper_list(agent):
    result = agent.run(
        papers=[],
        inclusion_criteria=["Uses artificial intelligence"],
    )

    assert result.papers == []
    assert result.included_papers == []
    assert result.excluded_papers == []
    assert result.human_review_queue == []
