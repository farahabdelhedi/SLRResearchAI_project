from slrresearch.core.adaptive_rag.contracts import (
    AdaptiveRAGState,
    EvidenceFacet,
    ExtractionResult,
    ExtractionAgentResult,
)

from slrresearch.core.adaptive_rag.engine import (
    run_adaptive_rag,
)

from slrresearch.core.adaptive_rag.policies import (
    build_llm_decider,
)

from slrresearch.core.adaptive_rag.tools import (
    build_retrieval_tools,
)

from slrresearch.rag.qdrant_semantic_retriever import (
    QdrantSemanticRetriever,
)

from slrresearch.schemas.evidence_extraction import Chunk


class ExtractionAgent:
    """
    Agent ReAct responsable du retrieval adaptatif
    des chunks pertinents pour les questions de recherche.

    Le LLM choisit :
    - l'action à effectuer ;
    - le retriever à utiliser ;
    - la query de retrieval.

    Les résultats conservent leur provenance.
    """

    def __init__(
        self,
        model,
        semantic_retriever: QdrantSemanticRetriever,
        top_k: int = 5,
        max_iterations: int = 3,
    ):
        if top_k <= 0:
            raise ValueError("top_k doit être positif.")

        if not 1 <= max_iterations <= 5:
            raise ValueError(
                "max_iterations doit être compris entre 1 et 5."
            )

        self.model = model
        self.semantic_retriever = semantic_retriever
        self.top_k = top_k
        self.max_iterations = max_iterations

        # Décideur LLM avec sortie structurée.
        self.decision_policy = build_llm_decider(model)

    def run(
        self,
        chunks: list[Chunk],
        questions: list[str],
        facets: list[EvidenceFacet],
    ) -> ExtractionAgentResult:
        """
        Exécute l'Adaptive RAG pour chaque question.

        Args:
            chunks: Chunks provenant des articles téléchargés.
            questions: Questions de recherche validées.
            facets: Facettes à couvrir.

        Returns:
            Résultats de retrieval avec provenances.
        """

        if not chunks:
            raise ValueError(
                "Aucun chunk disponible depuis le DownloadAgent."
            )

        if not questions:
            raise ValueError(
                "Au moins une question de recherche est obligatoire."
            )

        if not facets:
            raise ValueError(
                "Au moins une facette est obligatoire."
            )

        if any(not question.strip() for question in questions):
            raise ValueError(
                "Les questions de recherche ne doivent pas être vides."
            )

        # Construire les outils une seule fois.
        tools = build_retrieval_tools(
            chunks=chunks,
            semantic_retriever=self.semantic_retriever,
            top_k=self.top_k,
        )

        results = []

        # Une exécution Adaptive RAG par question.
        for question in questions:

            state = AdaptiveRAGState(
                question=question,
                facets=facets,
                max_iterations=self.max_iterations,
            )

            final_state = run_adaptive_rag(
                state=state,
                tools=tools,
                decision_policy=self.decision_policy,
            )

            results.append(
                ExtractionResult(
                    question=final_state.question,
                    retrieved_chunks=final_state.retrieved_chunks,
                    covered_facets=final_state.covered_facets,
                    missing_facets=final_state.missing_facets,
                    status=final_state.status,
                    trace=final_state.trace,
                )
            )

        return ExtractionAgentResult(
            results=results,
        )