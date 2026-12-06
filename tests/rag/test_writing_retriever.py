from slrresearch.core.adaptive_rag.contracts import (
    ExtractionAgentResult,
    ExtractionResult,
    RetrievalProvenance,
    RetrievedChunk,
)
from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.rag.writing_retriever import WritingRetriever
from slrresearch.schemas.evidence_extraction import Chunk
from slrresearch.schemas.research_question import ResearchQuestion


class FakeEmbeddingProvider(EmbeddingProvider):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            lower = text.casefold()
            vectors.append(
                [
                    1.0 if "architecture" in lower or "agent" in lower else 0.0,
                    1.0 if "evaluation" in lower or "metric" in lower else 0.0,
                ]
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        lower = text.casefold()
        return [
            1.0 if "architecture" in lower or "agent" in lower else 0.0,
            1.0 if "evaluation" in lower or "metric" in lower else 0.0,
        ]


def test_writing_retriever_returns_top_k_relevant_chunks_and_preserves_provenance():
    rq1 = ResearchQuestion(
        identifier="RQ1",
        question="What are the architectures used in Agentic AI in Education?",
    )

    extraction_data = [
        {
            "article_id": f"article_{i:03d}",
            "research_question_id": "RQ1",
            "extracted_information": [
                {
                    "content": (
                        "Multi-agent architecture in education."
                        if i <= 5
                        else "Unrelated dataset preprocessing step."
                    ),
                    "evidence": (
                        f"Article {i} uses a multi-agent architecture for adaptive education."
                        if i <= 5
                        else "Standard CSV normalization was applied."
                    ),
                    "source": {
                        "article_title": f"Paper {i}",
                        "section": "Methodology",
                        "page": i,
                    },
                }
            ],
        }
        for i in range(1, 8)
    ]

    retriever = WritingRetriever(top_k=5)
    top_chunks = retriever.retrieve(
        research_question=rq1,
        extraction_results=extraction_data,
    )

    assert len(top_chunks) == 5
    assert all(chunk.evidence for chunk in top_chunks)
    assert all(chunk.section == "Methodology" for chunk in top_chunks)
    assert all(chunk.article_title.startswith("Paper ") for chunk in top_chunks)
    assert all(chunk.paper_id in {f"article_00{i}" for i in range(1, 6)} for chunk in top_chunks)


def test_writing_retriever_filters_by_question_id_and_keeps_retrieval_provenance():
    prov = RetrievalProvenance(
        retriever="lexical",
        query="agentic ai architectures",
        iteration=1,
    )
    extraction_result = ExtractionAgentResult(
        results=[
            ExtractionResult(
                question_id="RQ1",
                question="What are the architectures used in Agentic AI in Education?",
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk=Chunk(
                            paper_id="paper_1",
                            chunk_id="p1_c1",
                            page=3,
                            text="Agentic AI systems in education rely on planner and tutor agents.",
                        ),
                        provenance=[prov],
                    )
                ],
                status="completed",
            ),
            ExtractionResult(
                question_id="RQ2",
                question="What evaluation metrics are used in educational AI?",
                retrieved_chunks=[
                    RetrievedChunk(
                        chunk=Chunk(
                            paper_id="paper_2",
                            chunk_id="p2_c1",
                            page=7,
                            text="Accuracy and F1-score are reported.",
                        ),
                        provenance=[prov],
                    )
                ],
                status="completed",
            ),
        ]
    )

    retriever = WritingRetriever(top_k=5)
    rq1_chunks = retriever.retrieve(
        research_question=ResearchQuestion(
            identifier="RQ1",
            question="What are the architectures used in Agentic AI in Education?",
        ),
        extraction_results=extraction_result,
    )

    assert len(rq1_chunks) == 1
    assert rq1_chunks[0].paper_id == "paper_1"
    assert rq1_chunks[0].page == 3
    assert rq1_chunks[0].provenance == [prov]

    # RQ3 has no extracted chunks
    rq3_chunks = retriever.retrieve(
        research_question=ResearchQuestion(
            identifier="RQ3",
            question="What ethical risks exist in Agentic AI in Education?",
        ),
        extraction_results=extraction_result,
    )
    assert rq3_chunks == []


def test_writing_retriever_supports_optional_semantic_embeddings():
    chunks = [
        Chunk(
            paper_id="paper_1",
            chunk_id="c1",
            page=2,
            text="Multi-agent architecture coordinates tutoring agents.",
        ),
        Chunk(
            paper_id="paper_2",
            chunk_id="c2",
            page=5,
            text="Evaluation metrics include precision and recall.",
        ),
    ]

    retriever = WritingRetriever(
        top_k=1,
        embedding_provider=FakeEmbeddingProvider(),
    )
    results = retriever.retrieve(
        research_question="Which architectures are used by agents?",
        extraction_results=chunks,
    )

    assert len(results) == 1
    assert results[0].paper_id == "paper_1"
