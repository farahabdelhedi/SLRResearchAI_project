
from slrresearch.workflows.writing_workflow import WritingWorkflow
from slrresearch.workflows.extraction_workflow import (
    ExtractionWorkflowResult,
)
from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
    RetrievalProvenance,
    RetrievedChunk,
    ExtractionResult,
    ExtractionAgentResult,
)
from slrresearch.schemas.evidence_extraction import Chunk
import pytest
from slrresearch.schemas.writing_plan import WritingExecutionResult

def make_extraction_result():
    chunk1 = Chunk(
        paper_id="PAPER_01",
        chunk_id="CHUNK_01",
        page=2,
        text="Machine learning is used for software testing.",
    )

    chunk2 = Chunk(
        paper_id="PAPER_02",
        chunk_id="CHUNK_02",
        page=5,
        text="Deep learning improves defect prediction.",
    )

    provenance1 = RetrievalProvenance(
        retriever="semantic",
        query="machine learning software testing",
        iteration=1,
    )

    provenance2 = RetrievalProvenance(
        retriever="lexical",
        query="deep learning defect prediction",
        iteration=1,
    )

    result_rq1 = ExtractionResult(
        question_id="RQ1",
        question="How is machine learning used in software testing?",
        retrieved_chunks=[
            RetrievedChunk(
                chunk=chunk1,
                provenance=[provenance1],
            )
        ],
        covered_facets=["applications"],
        missing_facets=[],
        status="completed",
    )

    result_rq2 = ExtractionResult(
        question_id="RQ2",
        question="How is deep learning used for defect prediction?",
        retrieved_chunks=[
            RetrievedChunk(
                chunk=chunk2,
                provenance=[provenance2],
            )
        ],
        covered_facets=["techniques"],
        missing_facets=[],
        status="completed",
    )

    facet_rq1 = EvidenceFacet(
        id="applications",
        label="Applications",
        keywords=["application"],
        query_hint="Applications of machine learning",
    )

    facet_rq2 = EvidenceFacet(
        id="techniques",
        label="Techniques",
        keywords=["technique"],
        query_hint="Deep learning techniques",
    )

    return ExtractionWorkflowResult(
        project_id="PROJECT_01",
        processed_papers=["PAPER_01", "PAPER_02"],
        total_chunks=2,
        facets_by_question={
            "RQ1": [facet_rq1],
            "RQ2": [facet_rq2],
        },
        extraction_result=ExtractionAgentResult(
            results=[result_rq1, result_rq2]
        ),
    )


def test_build_evidence_catalog():
    extraction = make_extraction_result()

    catalog = WritingWorkflow._build_evidence_catalog(
        extraction_result=extraction,
        required_question_ids={"RQ1", "RQ2"},
    )

    assert len(catalog) == 2

    assert catalog[0]["id"] == "RQ1::PAPER_01::CHUNK_01"
    assert catalog[0]["question_id"] == "RQ1"
    assert catalog[0]["paper_id"] == "PAPER_01"
    assert catalog[0]["page"] == 2

    assert catalog[1]["id"] == "RQ2::PAPER_02::CHUNK_02"
    assert catalog[1]["question_id"] == "RQ2"


def test_build_available_facets():
    extraction = make_extraction_result()

    facets = WritingWorkflow._build_available_facets(
        extraction_result=extraction,
        required_question_ids={"RQ1", "RQ2"},
    )

    assert facets == {
        "RQ1": {"applications"},
        "RQ2": {"techniques"},
    }


def test_catalog_preserves_retrieval_provenance():
    extraction = make_extraction_result()

    catalog = WritingWorkflow._build_evidence_catalog(
        extraction_result=extraction,
        required_question_ids={"RQ1", "RQ2"},
    )

    assert catalog[0]["provenance"][0]["retriever"] == "semantic"
    assert catalog[1]["provenance"][0]["retriever"] == "lexical"

class FakeWritingAgent:
    """Agent simulé pour tester le workflow sans appeler le LLM."""

    def __init__(self):
        self.received_arguments = None
        self.execution_result = WritingExecutionResult.model_construct()

    def run(self, **kwargs):
        self.received_arguments = kwargs
        return self.execution_result


def test_writing_workflow_run_integrates_with_writing_agent():
    extraction = make_extraction_result()
    fake_agent = FakeWritingAgent()

    workflow = WritingWorkflow(
        writing_agent=fake_agent
    )

    questions = [
        {"identifier": "RQ1"},
        {"identifier": "RQ2"},
    ]

    result = workflow.run(
        extraction_result=extraction,
        questions=questions,
        objective="Study machine learning in software testing.",
        max_retries=2,
        max_revisions=3,
        max_actions=8,
    )

    # Vérifier le résultat global
    assert result.project_id == "PROJECT_01"
    assert result.evidence_count == 2
    assert result.source_paper_ids == [
        "PAPER_01",
        "PAPER_02",
    ]

    # Vérifier que le WritingAgent a bien été appelé
    received = fake_agent.received_arguments

    assert received is not None
    assert received["objective"] == (
        "Study machine learning in software testing."
    )

    # Vérifier les preuves transmises
    assert len(received["evidence_catalog"]) == 2

    assert received["evidence_catalog"][0]["id"] == (
        "RQ1::PAPER_01::CHUNK_01"
    )

    # Vérifier les facettes transmises
    assert received["available_facets_by_question"] == {
        "RQ1": {"applications"},
        "RQ2": {"techniques"},
    }

    # Vérifier les paramètres d'exécution
    assert received["max_retries"] == 2
    assert received["max_revisions"] == 3
    assert received["max_actions"] == 8

    # Vérifier que le résultat de l'agent est conservé
    assert result.execution_result is fake_agent.execution_result


def test_writing_workflow_rejects_empty_questions():
    extraction = make_extraction_result()
    fake_agent = FakeWritingAgent()

    workflow = WritingWorkflow(fake_agent)

    with pytest.raises(ValueError, match="Research Question"):
        workflow.run(
            extraction_result=extraction,
            questions=[],
            objective="Study machine learning.",
        )


def test_writing_workflow_rejects_empty_objective():
    extraction = make_extraction_result()
    fake_agent = FakeWritingAgent()

    workflow = WritingWorkflow(fake_agent)

    with pytest.raises(ValueError, match="objectif"):
        workflow.run(
            extraction_result=extraction,
            questions=[
                {"identifier": "RQ1"},
                {"identifier": "RQ2"},
            ],
            objective="   ",
        )


def test_writing_workflow_rejects_unknown_extraction_question():
    extraction = make_extraction_result()

    with pytest.raises(ValueError, match="question inconnue"):
        WritingWorkflow._build_evidence_catalog(
            extraction_result=extraction,
            required_question_ids={"RQ1"},
        )
