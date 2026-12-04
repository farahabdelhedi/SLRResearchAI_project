
from unittest.mock import MagicMock, patch

import pytest

from slrresearch.workflows.extraction_workflow import ExtractionWorkflow

from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
    PaperDownloadEligibilityResult,
    PDFRetrievalResult,
    PDFTextExtractionResult,
    PDFPageText,
    FullTextEligibilityDecision,
)

from slrresearch.schemas.evidence_extraction import Chunk

from slrresearch.schemas.research_question import ResearchQuestion

from slrresearch.core.react.contracts import PaperRecord

from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
    ExtractionAgentResult,
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def make_question(identifier: str) -> ResearchQuestion:
    return ResearchQuestion(
        identifier=identifier,
        question=(
            f"What are the main methods used in "
            f"systematic review research {identifier}?"
        ),
    )


def make_facet(facet_id: str) -> EvidenceFacet:
    return EvidenceFacet(
        id=facet_id,
        label=f"Facet {facet_id}",
        keywords=["systematic review", "research methods"],
        query_hint=f"Find information about {facet_id}",
    )


def make_download_result() -> DownloadEligibilityResult:
    """Crée un résultat simulé du Download Agent."""

    paper = PaperRecord(
        id="paper-1",
        title="A study about systematic literature reviews",
        source="openalex",
    )

    retrieval = PDFRetrievalResult(
        paper_id="paper-1",
        status="found",
        pdf_url="https://example.com/paper.pdf",
        local_path="data/paper-1.pdf",
    )

    extraction = PDFTextExtractionResult(
        paper_id="paper-1",
        full_text=(
            "This is a scientific paper about systematic "
            "literature reviews and research methods."
        ),
        pages=[
            PDFPageText(
                page_number=1,
                text=(
                    "This is a scientific text about systematic "
                    "literature reviews and research methods."
                ),
                extraction_method="direct",
                success=True,
            )
        ],
        extraction_method="direct",
        success=True,
    )

    eligibility = FullTextEligibilityDecision(
        paper_id="paper-1",
        decision="include",
        confidence=0.95,
        reasons=["The paper meets the inclusion criteria."],
    )

    paper_result = PaperDownloadEligibilityResult(
        paper_id="paper-1",
        retrieval=retrieval,
        extraction=extraction,
        eligibility=eligibility,
        status="completed",
    )

    return DownloadEligibilityResult(
        papers=[paper_result],
        included_papers=[paper],
        excluded_papers=[],
        human_review_queue=[],
    )


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def chunks():
    return [
        Chunk(
            paper_id="paper-1",
            chunk_id="paper-1_p1_c1",
            page=1,
            text=(
                "This is a scientific text about systematic reviews."
            ),
        ),
        Chunk(
            paper_id="paper-1",
            chunk_id="paper-1_p1_c2",
            page=1,
            text="This text describes research methods.",
        ),
    ]


@pytest.fixture
def workflow_dependencies():
    model = MagicMock()

    embedding_provider = MagicMock()
    embedding_provider.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    vector_store = MagicMock()

    return model, embedding_provider, vector_store


# ---------------------------------------------------------
# Test 1: Successful workflow execution
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.chunk_pages")
@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_success(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    mock_chunk_pages,
    workflow_dependencies,
    chunks,
):
    model, embedding_provider, vector_store = workflow_dependencies

    # Simuler le chunking
    mock_chunk_pages.return_value = chunks

    # Simuler la génération des facettes
    facets_by_question = {
        "RQ1": [make_facet("F1")],
        "RQ2": [make_facet("F2")],
    }

    mock_facet_agent = mock_facet_agent_class.return_value
    mock_facet_agent.run.return_value = facets_by_question

    # Simuler le résultat de l'ExtractionAgent
    fake_extraction_result = ExtractionAgentResult.model_construct(
        results=[]
    )

    mock_extraction_agent = mock_extraction_agent_class.return_value
    mock_extraction_agent.run.return_value = fake_extraction_result

    # Créer le workflow
    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
        top_k=5,
        max_iterations=3,
    )

    download_result = make_download_result()

    questions = [
        make_question("RQ1"),
        make_question("RQ2"),
    ]

    # Exécuter le workflow
    result = workflow.run(
        download_result=download_result,
        questions=questions,
    )

    # Vérifier le résultat
    assert result.project_id == "project-test"
    assert result.processed_papers == ["paper-1"]
    assert result.total_chunks == 2
    assert result.facets_by_question == facets_by_question
    assert result.extraction_result is fake_extraction_result

    # Vérifier le chunking
    mock_chunk_pages.assert_called_once()

    # Vérifier la génération des embeddings
    embedding_provider.embed_documents.assert_called_once_with(
        [chunk.text for chunk in chunks]
    )

    # Vérifier l'indexation dans Qdrant
    vector_store.upsert_chunks.assert_called_once_with(
        project_id="project-test",
        chunks=chunks,
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
    )

    # Vérifier la génération des facettes
    mock_facet_agent.run.assert_called_once_with(
        questions=questions
    )

    # Vérifier l'extraction adaptative
    mock_extraction_agent.run.assert_called_once_with(
        chunks=chunks,
        questions=questions,
        facets_by_question=facets_by_question,
    )


# ---------------------------------------------------------
# Test 2: Reject empty research questions
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_rejects_empty_questions(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    workflow_dependencies,
):
    model, embedding_provider, vector_store = workflow_dependencies

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    download_result = make_download_result()

    with pytest.raises(
        ValueError,
        match="questions de recherche sont obligatoires",
    ):
        workflow.run(
            download_result=download_result,
            questions=[],
        )

    # Aucune indexation ne doit être effectuée
    embedding_provider.embed_documents.assert_not_called()
    vector_store.upsert_chunks.assert_not_called()

    # Les agents ne doivent pas être exécutés
    mock_facet_agent_class.return_value.run.assert_not_called()
    mock_extraction_agent_class.return_value.run.assert_not_called()


# ---------------------------------------------------------
# Test 3: Reject when no included papers exist
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_rejects_no_included_papers(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    workflow_dependencies,
):
    model, embedding_provider, vector_store = workflow_dependencies

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    empty_download_result = DownloadEligibilityResult(
        papers=[],
        included_papers=[],
        excluded_papers=[],
        human_review_queue=[],
    )

    questions = [make_question("RQ1")]

    with pytest.raises(
        ValueError,
        match="Aucun article inclus disponible",
    ):
        workflow.run(
            download_result=empty_download_result,
            questions=questions,
        )

    # Aucune indexation ne doit être effectuée
    embedding_provider.embed_documents.assert_not_called()
    vector_store.upsert_chunks.assert_not_called()


# ---------------------------------------------------------
# Test 4: Reject when included papers have no valid full text
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_rejects_missing_full_text(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    workflow_dependencies,
):
    model, embedding_provider, vector_store = workflow_dependencies

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    paper = PaperRecord(
        id="paper-1",
        title="A scientific paper",
        source="openalex",
    )

    retrieval = PDFRetrievalResult(
        paper_id="paper-1",
        status="found",
        pdf_url="https://example.com/paper.pdf",
        local_path="data/paper-1.pdf",
    )

    paper_result = PaperDownloadEligibilityResult(
        paper_id="paper-1",
        retrieval=retrieval,
        extraction=None,
        eligibility=FullTextEligibilityDecision(
            paper_id="paper-1",
            decision="include",
            confidence=0.95,
        ),
        status="completed",
    )

    download_result = DownloadEligibilityResult(
        papers=[paper_result],
        included_papers=[paper],
        excluded_papers=[],
        human_review_queue=[],
    )

    questions = [make_question("RQ1")]

    with pytest.raises(
        ValueError,
        match="Aucun texte intégral valide",
    ):
        workflow.run(
            download_result=download_result,
            questions=questions,
        )

    # Aucune indexation ne doit être effectuée
    embedding_provider.embed_documents.assert_not_called()
    vector_store.upsert_chunks.assert_not_called()

# ---------------------------------------------------------
# Test 5: Reject when embeddings count does not match chunks
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.chunk_pages")
@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_rejects_wrong_embeddings_count(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    mock_chunk_pages,
    workflow_dependencies,
    chunks,
):
    model, embedding_provider, vector_store = workflow_dependencies

    mock_chunk_pages.return_value = chunks

    # Deux chunks, mais un seul embedding
    embedding_provider.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
    ]

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    with pytest.raises(
        ValueError,
        match="Le nombre d'embeddings ne correspond pas",
    ):
        workflow.run(
            download_result=make_download_result(),
            questions=[make_question("RQ1")],
        )

    # L'indexation ne doit pas être exécutée
    vector_store.upsert_chunks.assert_not_called()

    # Les agents suivants ne doivent pas être exécutés
    mock_facet_agent_class.return_value.run.assert_not_called()
    mock_extraction_agent_class.return_value.run.assert_not_called()


# ---------------------------------------------------------
# Test 6: Ignore papers that are not included
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.chunk_pages")
@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_ignores_excluded_papers(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    mock_chunk_pages,
    workflow_dependencies,
    chunks,
):
    model, embedding_provider, vector_store = workflow_dependencies

    download_result = make_download_result()

    # Créer un deuxième article exclu
    excluded_extraction = PDFTextExtractionResult(
        paper_id="paper-2",
        full_text="This paper has been excluded.",
        pages=[
            PDFPageText(
                page_number=1,
                text="This paper has been excluded.",
                extraction_method="direct",
                success=True,
            )
        ],
        extraction_method="direct",
        success=True,
    )

    excluded_paper = PaperDownloadEligibilityResult(
        paper_id="paper-2",
        retrieval=PDFRetrievalResult(
            paper_id="paper-2",
            status="found",
            pdf_url="https://example.com/paper2.pdf",
        ),
        extraction=excluded_extraction,
        eligibility=FullTextEligibilityDecision(
            paper_id="paper-2",
            decision="exclude",
            confidence=0.95,
        ),
        status="completed",
    )

    download_result.papers.append(excluded_paper)

    # Seul paper-1 doit être traité
    mock_chunk_pages.return_value = chunks

    mock_facet_agent_class.return_value.run.return_value = {
        "RQ1": [make_facet("F1")]
    }

    fake_result = ExtractionAgentResult.model_construct(results=[])
    mock_extraction_agent_class.return_value.run.return_value = fake_result

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    result = workflow.run(
        download_result=download_result,
        questions=[make_question("RQ1")],
    )

    assert result.processed_papers == ["paper-1"]

    # Le chunking ne doit être appelé que pour l'article inclus
    mock_chunk_pages.assert_called_once()

    vector_store.upsert_chunks.assert_called_once()


# ---------------------------------------------------------
# Test 7: Ignore papers whose download failed
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.chunk_pages")
@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_ignores_download_failed_papers(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    mock_chunk_pages,
    workflow_dependencies,
    chunks,
):
    model, embedding_provider, vector_store = workflow_dependencies

    download_result = make_download_result()

    # Ajouter un article dont le téléchargement a échoué
    failed_paper = PaperRecord(
        id="paper-2",
        title="A paper with download failure",
        source="openalex",
    )

    failed_result = PaperDownloadEligibilityResult(
        paper_id="paper-2",
        retrieval=PDFRetrievalResult(
            paper_id="paper-2",
            status="download_error",
            error="Download failed",
        ),
        extraction=None,
        eligibility=None,
        status="download_failed",
        error="Download failed",
    )

    # paper-2 figure dans les articles inclus,
    # mais son téléchargement a échoué.
    download_result.included_papers.append(failed_paper)
    download_result.papers.append(failed_result)

    mock_chunk_pages.return_value = chunks

    mock_facet_agent_class.return_value.run.return_value = {
        "RQ1": [make_facet("F1")]
    }

    fake_result = ExtractionAgentResult.model_construct(results=[])
    mock_extraction_agent_class.return_value.run.return_value = fake_result

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    result = workflow.run(
        download_result=download_result,
        questions=[make_question("RQ1")],
    )

    # Seul paper-1 doit être traité
    assert result.processed_papers == ["paper-1"]

    mock_chunk_pages.assert_called_once()
    vector_store.upsert_chunks.assert_called_once()


# ---------------------------------------------------------
# Test 8: Process multiple included papers
# ---------------------------------------------------------

@patch("slrresearch.workflows.extraction_workflow.chunk_pages")
@patch("slrresearch.workflows.extraction_workflow.FacetGenerationAgent")
@patch("slrresearch.workflows.extraction_workflow.ExtractionAgent")
def test_extraction_workflow_processes_multiple_papers(
    mock_extraction_agent_class,
    mock_facet_agent_class,
    mock_chunk_pages,
    workflow_dependencies,
):
    model, embedding_provider, vector_store = workflow_dependencies

    # Créer deux articles inclus
    papers = [
        PaperRecord(
            id="paper-1",
            title="First scientific paper",
            source="openalex",
        ),
        PaperRecord(
            id="paper-2",
            title="Second scientific paper",
            source="crossref",
        ),
    ]

    paper_results = []

    for paper in papers:
        paper_id = paper.id

        extraction = PDFTextExtractionResult(
            paper_id=paper_id,
            full_text=f"Full text of {paper_id}.",
            pages=[
                PDFPageText(
                    page_number=1,
                    text=f"Scientific content of {paper_id}.",
                    extraction_method="direct",
                    success=True,
                )
            ],
            extraction_method="direct",
            success=True,
        )

        paper_results.append(
            PaperDownloadEligibilityResult(
                paper_id=paper_id,
                retrieval=PDFRetrievalResult(
                    paper_id=paper_id,
                    status="found",
                    pdf_url=f"https://example.com/{paper_id}.pdf",
                ),
                extraction=extraction,
                eligibility=FullTextEligibilityDecision(
                    paper_id=paper_id,
                    decision="include",
                    confidence=0.95,
                ),
                status="completed",
            )
        )

    download_result = DownloadEligibilityResult(
        papers=paper_results,
        included_papers=papers,
        excluded_papers=[],
        human_review_queue=[],
    )

    # Deux chunks pour le premier article,
    # un chunk pour le deuxième.
    chunks_paper_1 = [
        Chunk(
            paper_id="paper-1",
            chunk_id="paper-1_p1_c1",
            page=1,
            text="First paper chunk 1.",
        ),
        Chunk(
            paper_id="paper-1",
            chunk_id="paper-1_p1_c2",
            page=1,
            text="First paper chunk 2.",
        ),
    ]

    chunks_paper_2 = [
        Chunk(
            paper_id="paper-2",
            chunk_id="paper-2_p1_c1",
            page=1,
            text="Second paper chunk 1.",
        ),
    ]

    mock_chunk_pages.side_effect = [
        chunks_paper_1,
        chunks_paper_2,
    ]

    all_chunks = chunks_paper_1 + chunks_paper_2

    embedding_provider.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    mock_facet_agent_class.return_value.run.return_value = {
        "RQ1": [make_facet("F1")]
    }

    fake_result = ExtractionAgentResult.model_construct(results=[])
    mock_extraction_agent_class.return_value.run.return_value = fake_result

    workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        project_id="project-test",
    )

    result = workflow.run(
        download_result=download_result,
        questions=[make_question("RQ1")],
    )

    # Vérifier que les deux articles ont été traités
    assert result.processed_papers == ["paper-1", "paper-2"]

    # Vérifier le nombre total de chunks
    assert result.total_chunks == 3

    # Vérifier que le chunking a été appelé pour chaque article
    assert mock_chunk_pages.call_count == 2

    # Vérifier que les embeddings ont été générés pour les 3 chunks
    embedding_provider.embed_documents.assert_called_once_with(
        [chunk.text for chunk in all_chunks]
    )

    # Vérifier que les 3 chunks ont été indexés dans Qdrant
    vector_store.upsert_chunks.assert_called_once_with(
        project_id="project-test",
        chunks=all_chunks,
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
        ],
    )
