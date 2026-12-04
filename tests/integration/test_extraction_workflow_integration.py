
from slrresearch.config import Settings, build_model
from slrresearch.rag.embedding_factory import build_embedding_provider
from slrresearch.rag.vector_store import QdrantVectorStore
from slrresearch.workflows.extraction_workflow import ExtractionWorkflow

from slrresearch.core.react.contracts import PaperRecord

from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
    PaperDownloadEligibilityResult,
    PDFRetrievalResult,
    PDFTextExtractionResult,
    PDFPageText,
    FullTextEligibilityDecision,
)

from slrresearch.schemas.research_question import ResearchQuestion


COLLECTION_NAME = "slr_extraction_integration_test"
PROJECT_ID = "integration-test-project"


def build_test_download_result():
    """
    Construit un DownloadEligibilityResult réaliste.

    Le téléchargement et l'extraction PDF sont simulés :
    le test commence après le Download Agent.
    """

    paper_id = "paper-integration-001"

    page_text = """
    Systematic literature reviews require a rigorous and
    reproducible study selection process. The first stage
    consists of title and abstract screening, where reviewers
    evaluate whether each study is potentially relevant to
    the research questions.

    Title and abstract screening is generally performed using
    predefined inclusion and exclusion criteria. These criteria
    help reviewers identify studies that address the research
    topic, population, intervention, and outcomes.

    Study selection is an important stage in systematic reviews.
    During this process, potentially relevant studies are examined
    in more detail. Reviewers assess the full text of each article
    to determine whether it satisfies the eligibility criteria.

    Screening methods can include manual assessment by human
    reviewers, independent assessment by multiple reviewers,
    and automated approaches based on machine learning.
    Some approaches use natural language processing to support
    title and abstract screening and reduce the manual workload.

    The selection process should be transparent and reproducible.
    Researchers should document the number of identified records,
    screened records, excluded studies, and included studies.
    Disagreements between reviewers can be resolved through
    discussion or consultation with a third reviewer.

    Eligibility criteria are defined before the screening process.
    They specify the characteristics that studies must satisfy
    to be included in the systematic literature review.
    """

    # Répéter le contenu pour produire plusieurs chunks.
    page_text = page_text * 4

    extraction = PDFTextExtractionResult(
        paper_id=paper_id,
        full_text=page_text,
        pages=[
            PDFPageText(
                page_number=1,
                text=page_text,
                extraction_method="direct",
                success=True,
            )
        ],
        extraction_method="direct",
        success=True,
    )

    retrieval = PDFRetrievalResult(
        paper_id=paper_id,
        status="found",
        pdf_url="https://example.com/test-paper.pdf",
        local_path="integration-test-paper.pdf",
    )

    eligibility = FullTextEligibilityDecision(
        paper_id=paper_id,
        decision="include",
        confidence=0.99,
        reasons=["Article admissible pour le test d'intégration."],
    )

    paper_result = PaperDownloadEligibilityResult(
        paper_id=paper_id,
        retrieval=retrieval,
        extraction=extraction,
        eligibility=eligibility,
        status="completed",
    )

    paper_record = PaperRecord(
        id=paper_id,
        title="Methods for Title and Abstract Screening",
        abstract="Study selection in systematic literature reviews.",
        source="integration-test",
    )

    return DownloadEligibilityResult(
        papers=[paper_result],
        included_papers=[paper_record],
    )


def test_extraction_workflow_real_integration():
    """
    Test d'intégration réel :

    - vrai LLM ;
    - vrai modèle d'embeddings ;
    - vrai Qdrant ;
    - vrai chunking ;
    - génération réelle des facettes ;
    - Adaptive RAG réel.
    """

    settings = Settings()

    model = build_model(settings)
    embedding_provider = build_embedding_provider(settings)

    vector_store = QdrantVectorStore(
        collection_name=COLLECTION_NAME,
    )

    # Nettoyer une éventuelle ancienne collection de test.
    if vector_store.client.collection_exists(
        collection_name=COLLECTION_NAME
    ):
        vector_store.client.delete_collection(
            collection_name=COLLECTION_NAME
        )

    try:
        workflow = ExtractionWorkflow(
            model=model,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            project_id=PROJECT_ID,
            top_k=3,
            max_iterations=3,
            chunk_size=400,
            chunk_overlap=80,
        )

        download_result = build_test_download_result()

        questions = [
            ResearchQuestion(
                identifier="RQ1",
                question=(
                    "What methods are used to screen titles and "
                    "abstracts in systematic literature reviews?"
                ),
            )
        ]

        # Exécution complète du workflow.
        result = workflow.run(
            download_result=download_result,
            questions=questions,
        )

        # --------------------------------------------------
        # 1. Vérifier le résultat global du workflow
        # --------------------------------------------------

        assert result.project_id == PROJECT_ID

        assert result.processed_papers == [
            "paper-integration-001"
        ]

        assert result.total_chunks > 0

        # --------------------------------------------------
        # 2. Vérifier la génération des facettes
        # --------------------------------------------------

        assert "RQ1" in result.facets_by_question

        assert len(result.facets_by_question["RQ1"]) > 0

        # --------------------------------------------------
        # 3. Vérifier le résultat de l'Extraction Agent
        # --------------------------------------------------

        extraction_results = result.extraction_result.results

        assert len(extraction_results) == 1

        question_result = extraction_results[0]

        assert question_result.question_id == "RQ1"

        assert question_result.question == questions[0].question

        # --------------------------------------------------
        # 4. Vérifier le retrieval réel
        # --------------------------------------------------

        assert len(question_result.trace) > 0

        assert any(
            event.action == "retrieve"
            for event in question_result.trace
        )

        assert len(question_result.retrieved_chunks) > 0

        for retrieved in question_result.retrieved_chunks:

            assert retrieved.chunk.paper_id == (
                "paper-integration-001"
            )

            assert len(retrieved.provenance) > 0

            for provenance in retrieved.provenance:
                assert provenance.retriever in {
                    "lexical",
                    "semantic",
                }

        # --------------------------------------------------
        # 5. Vérifier l'indexation réelle dans Qdrant
        # --------------------------------------------------

        assert vector_store.client.collection_exists(
            collection_name=COLLECTION_NAME
        )

        query_embedding = embedding_provider.embed_query(
            "title and abstract screening systematic reviews"
        )

        qdrant_results = vector_store.search(
            query_embedding=query_embedding,
            project_id=PROJECT_ID,
            limit=3,
        )

        assert len(qdrant_results) > 0

        print("\n========== INTEGRATION TEST ==========")
        print(f"LLM provider       : {settings.provider}")
        print(f"Embedding provider : {settings.embedding_provider}")
        print(f"Project ID         : {result.project_id}")
        print(f"Processed papers   : {result.processed_papers}")
        print(f"Total chunks       : {result.total_chunks}")
        print(
            f"Generated facets   : "
            f"{len(result.facets_by_question['RQ1'])}"
        )
        print(
            f"Retrieved chunks   : "
            f"{len(question_result.retrieved_chunks)}"
        )
        print(f"RAG status         : {question_result.status}")
        print(
            f"Retrieval calls    : "
            f"{len(question_result.trace)}"
        )
        print("Qdrant indexing    : SUCCESS")
        print("======================================")

    finally:
        # Ne pas conserver les données de test dans Qdrant.
        if vector_store.client.collection_exists(
            collection_name=COLLECTION_NAME
        ):
            vector_store.client.delete_collection(
                collection_name=COLLECTION_NAME
            )
