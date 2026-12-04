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
from slrresearch.schemas.research_question import ResearchQuestion


class ExtractionAgent:
    """
    Agent responsable du retrieval adaptatif des chunks
    pertinents pour chaque question de recherche.

    Chaque question possède ses propres facettes.

    Le LLM décide :
    - du retriever à utiliser ;
    - de la requête de retrieval ;
    - de la poursuite ou de l'arrêt du retrieval.

    Les chunks récupérés conservent leur provenance.
    """

    def __init__(
        self,
        model,
        semantic_retriever: QdrantSemanticRetriever,
        top_k: int = 5,
        max_iterations: int = 3,
    ):
        if top_k <= 0:
            raise ValueError(
                "top_k doit être positif."
            )

        if not 1 <= max_iterations <= 5:
            raise ValueError(
                "max_iterations doit être compris entre 1 et 5."
            )

        self.model = model
        self.semantic_retriever = semantic_retriever
        self.top_k = top_k
        self.max_iterations = max_iterations

        self.decision_policy = build_llm_decider(model)

    def run(
        self,
        chunks: list[Chunk],
        questions: list[ResearchQuestion],
        facets_by_question: dict[str, list[EvidenceFacet]],
    ) -> ExtractionAgentResult:
        """
        Exécute un Adaptive RAG indépendant pour chaque question.

        Args:
            chunks:
                Chunks provenant des articles téléchargés.

            questions:
                Questions de recherche validées.
                Chaque question possède un identifier (RQ1, RQ2...).

            facets_by_question:
                Dictionnaire associant chaque identifiant
                de question à sa propre liste de facettes.

        Returns:
            ExtractionAgentResult contenant un résultat
            de retrieval par question.
        """

        # --------------------------------------------------
        # 1. Vérification des entrées
        # --------------------------------------------------

        if not chunks:
            raise ValueError(
                "Aucun chunk disponible depuis le DownloadAgent."
            )

        if not questions:
            raise ValueError(
                "Au moins une question de recherche est obligatoire."
            )

        for question in questions:
            question_id = question.identifier
            question_facets = facets_by_question.get(question_id)

            if not question_facets:
                raise ValueError(
                    f"Aucune facette définie pour {question_id}."
                )

        question_ids = [
            question.identifier
            for question in questions
        ]

        if len(question_ids) != len(set(question_ids)):
            raise ValueError(
                "Les identifiants des questions doivent être uniques."
            )

        # Vérifier que chaque question possède des facettes.
        for question in questions:

            question_id = question.identifier

            question_facets = facets_by_question.get(
                question_id
            )

            if not question_facets:
                raise ValueError(
                    f"Aucune facette définie pour {question_id}."
                )

            facet_ids = [
                facet.id
                for facet in question_facets
            ]

            if len(facet_ids) != len(set(facet_ids)):
                raise ValueError(
                    f"Les identifiants des facettes doivent être "
                    f"uniques pour {question_id}."
                )

        # Vérifier qu'aucune clé ne correspond à une question inconnue.
        unknown_question_ids = (
            set(facets_by_question.keys())
            - set(question_ids)
        )

        if unknown_question_ids:
            raise ValueError(
                "Des facettes sont associées à des questions "
                f"inconnues : {sorted(unknown_question_ids)}"
            )

        # --------------------------------------------------
        # 2. Construction des outils de retrieval
        # --------------------------------------------------

        # Les outils sont construits une seule fois.
        # Chaque question utilise le même registre d'outils.
        tools = build_retrieval_tools(
            chunks=chunks,
            semantic_retriever=self.semantic_retriever,
            top_k=self.top_k,
        )

        # --------------------------------------------------
        # 3. Exécution indépendante pour chaque question
        # --------------------------------------------------

        results = []

        for question in questions:

            question_id = question.identifier
            question_text = question.question

            # Récupérer UNIQUEMENT les facettes de cette question.
            question_facets = facets_by_question[question_id]

            # Créer un état Adaptive RAG indépendant.
            state = AdaptiveRAGState(
                question=question_text,
                facets=question_facets,
                max_iterations=self.max_iterations,
            )

            # Lancer le cycle ReAct.
            final_state = run_adaptive_rag(
                state=state,
                tools=tools,
                decision_policy=self.decision_policy,
            )

            # Construire le résultat de cette question.
            result = ExtractionResult(
                question_id=question_id,
                question=question_text,
                retrieved_chunks=final_state.retrieved_chunks,
                covered_facets=final_state.covered_facets,
                missing_facets=final_state.missing_facets,
                status=final_state.status,
                trace=final_state.trace,
            )

            results.append(result)

        # --------------------------------------------------
        # 4. Résultat global
        # --------------------------------------------------

        return ExtractionAgentResult(
            results=results
        )