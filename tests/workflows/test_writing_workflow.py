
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
