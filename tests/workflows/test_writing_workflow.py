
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
from slrresearch.schemas.research_question import ResearchQuestion
import pytest
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
    WritingStepResult,
)
from slrresearch.agents.quality_agent import QualityAgent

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


class FakeStructuredQualityModel:
    def invoke(self, messages):
        return {
            "verdict": "ACCEPT",
            "quality_score": 0.95,
            "feedback": "The report is grounded.",
            "findings": [],
            "recommendation": "",
        }


class FakeQualityModel:
    def with_structured_output(self, schema):
        return FakeStructuredQualityModel()


class WorkflowWritingAgent:
    def run(self, **kwargs):
        catalog = kwargs["evidence_catalog"]
        question_ids = ["RQ1", "RQ2"]
        sections = []
        steps = []
        for index, question_id in enumerate(question_ids):
            evidence = next(
                item for item in catalog
                if item["question_id"] == question_id
            )
            step_id = f"S{index + 1}"
            steps.append(
                WritingPlanStep(
                    id=step_id,
                    question_ids=[question_id],
                    objective=f"Answer {question_id}.",
                    evidence_ids=[evidence["id"]],
                )
            )
            sections.append(
                WritingStepResult(
                    step_id=step_id,
                    status="success",
                    content=f"{evidence['text']} [[{evidence['id']}]]",
                    citations=[evidence["id"]],
                )
            )

        return WritingExecutionResult(
            status="completed",
            plan=WritingPlanCandidate(
                objective=kwargs["objective"],
                steps=steps,
            ),
            plan_metrics=WritingPlanMetrics(
                valid=True,
                question_coverage=1.0,
                evidence_coverage=1.0,
                facet_coverage=1.0,
                dependency_consistency=1.0,
            ),
            sections=sections,
        )


def test_quality_agent_accepts_writing_workflow_execution_context():
    extraction = make_extraction_result()
    questions = [
        ResearchQuestion(
            identifier="RQ1",
            question="How is machine learning used in software testing?",
        ),
        ResearchQuestion(
            identifier="RQ2",
            question="How is deep learning used for defect prediction?",
        ),
    ]
    writing_workflow = WritingWorkflow(WorkflowWritingAgent())
    writing_result = writing_workflow.run(
        extraction_result=extraction,
        questions=questions,
        objective="Study machine learning in software testing.",
    )
    evidence_catalog = WritingWorkflow._build_evidence_catalog(
        extraction_result=extraction,
        required_question_ids={"RQ1", "RQ2"},
    )
    quality_agent = QualityAgent(
        model=FakeQualityModel(),
        provider="test",
    )

    quality_result = quality_agent.evaluate(
        report=writing_result.execution_result,
        evidence_catalog=evidence_catalog,
        questions=questions,
        objective="Study machine learning in software testing.",
        project_id=writing_result.project_id,
        available_facets_by_question=WritingWorkflow._build_available_facets(
            extraction_result=extraction,
            required_question_ids={"RQ1", "RQ2"},
        ),
    )

    assert quality_result.verdict == "ACCEPT"
    assert quality_result.project_id == writing_result.project_id
    assert quality_result.rq_coverage == 1.0
    assert {
        reference.evidence_id
        for reference in quality_result.evidence_traceability
    } == {
        evidence["id"] for evidence in evidence_catalog
    }
