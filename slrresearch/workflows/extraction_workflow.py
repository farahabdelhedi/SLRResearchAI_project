
from pydantic import BaseModel, Field

from slrresearch.agents.facet_generation_agent import (
    FacetGenerationAgent,
)

from slrresearch.agents.extraction_agent import (
    ExtractionAgent,
)

from slrresearch.core.adaptive_rag.contracts import (
    EvidenceFacet,
    ExtractionAgentResult,
)

from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
)

from slrresearch.schemas.research_question import (
    ResearchQuestion,
)

from slrresearch.rag.chunking import chunk_pages

from slrresearch.rag.embedding_provider import (
    EmbeddingProvider,
)

from slrresearch.rag.vector_store import (
    QdrantVectorStore,
)

from slrresearch.rag.qdrant_semantic_retriever import (
    QdrantSemanticRetriever,
)


class ExtractionWorkflowResult(BaseModel):
    """Résultat complet du workflow d'extraction."""

    project_id: str

    processed_papers: list[str] = Field(
        default_factory=list
    )

    total_chunks: int = 0

    facets_by_question: dict[
        str, list[EvidenceFacet]
    ] = Field(default_factory=dict)

    extraction_result: ExtractionAgentResult


class ExtractionWorkflow:
    """
    Orchestre le processus complet :

    1. Filtrage des articles inclus.
    2. Chunking des articles.
    3. Génération des embeddings.
    4. Indexation des chunks dans Qdrant.
    5. Génération des facettes par question.
    6. Retrieval adaptatif avec ExtractionAgent.
    """

    def __init__(
        self,
        model,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        project_id: str,
        top_k: int = 5,
        max_iterations: int = 3,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
    ):

        if not project_id.strip():
            raise ValueError(
                "project_id ne doit pas être vide."
            )

        self.model = model
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.project_id = project_id

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Agent de génération des facettes.
        self.facet_agent = FacetGenerationAgent(
            model=model
        )

        # Retriever sémantique connecté à Qdrant.
        self.semantic_retriever = QdrantSemanticRetriever(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            project_id=project_id,
        )

        # Agent Adaptive RAG.
        self.extraction_agent = ExtractionAgent(
            model=model,
            semantic_retriever=self.semantic_retriever,
            top_k=top_k,
            max_iterations=max_iterations,
        )

    def _get_included_extractions(
        self,
        download_result: DownloadEligibilityResult,
    ):
        """
        Récupère les extractions de texte des articles
        réellement inclus dans la revue.
        """

        included_ids = {
            paper.id
            for paper in download_result.included_papers
        }

        if not included_ids:
            raise ValueError(
                "Aucun article inclus disponible après le Download Agent."
            )

        valid_extractions = []

        for paper_result in download_result.papers:

            if paper_result.paper_id not in included_ids:
                continue

            if paper_result.status != "completed":
                continue

            if paper_result.eligibility is None:
                continue

            if paper_result.eligibility.decision != "include":
                continue

            if paper_result.extraction is None:
                continue

            if not paper_result.extraction.full_text.strip():
                continue

            if not paper_result.extraction.pages:
                continue

            valid_extractions.append(
                paper_result.extraction
            )

        if not valid_extractions:
            raise ValueError(
                "Aucun texte intégral valide disponible "
                "pour les articles inclus."
            )

        return valid_extractions

    def _chunk_articles(
        self,
        extractions,
    ):
        """
        Applique le chunking à chaque article
        et regroupe tous les chunks.
        """

        all_chunks = []

        for extraction in extractions:

            article_chunks = chunk_pages(
                extraction=extraction,
                size=self.chunk_size,
                overlap=self.chunk_overlap,
            )

            all_chunks.extend(article_chunks)

        if not all_chunks:
            raise ValueError(
                "Le chunking n'a produit aucun chunk."
            )

        return all_chunks

    def _index_chunks(
        self,
        chunks,
    ):
        """
        Génère les embeddings et enregistre
        tous les chunks dans Qdrant en une opération.
        """

        texts = [
            chunk.text
            for chunk in chunks
        ]

        # Une seule génération groupée des embeddings.
        embeddings = self.embedding_provider.embed_documents(
            texts
        )

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Le nombre d'embeddings ne correspond pas "
                "au nombre de chunks."
            )

        # Une seule opération d'indexation Qdrant.
        self.vector_store.upsert_chunks(
            project_id=self.project_id,
            chunks=chunks,
            embeddings=embeddings,
        )

    def run(
        self,
        download_result: DownloadEligibilityResult,
        questions: list[ResearchQuestion],
    ) -> ExtractionWorkflowResult:
        """
        Exécute le workflow complet d'extraction.

        Args:
            download_result:
                Résultat du DownloadEligibilityAgent.

            questions:
                Questions de recherche approuvées par l'humain.

        Returns:
            Résultat du retrieval adaptatif pour chaque question.
        """

        if not questions:
            raise ValueError(
                "Les questions de recherche sont obligatoires."
            )

        # -----------------------------------------
        # 1. Récupérer les articles inclus
        # -----------------------------------------

        extractions = self._get_included_extractions(
            download_result
        )

        # -----------------------------------------
        # 2. Chunking de chaque article
        # -----------------------------------------

        chunks = self._chunk_articles(
            extractions
        )

        # -----------------------------------------
        # 3. Indexation dans Qdrant
        # -----------------------------------------

        self._index_chunks(chunks)

        # -----------------------------------------
        # 4. Génération des facettes
        # -----------------------------------------

        facets_by_question = self.facet_agent.run(
            questions=questions
        )

        # -----------------------------------------
        # 5. Adaptive RAG par question
        # -----------------------------------------

        extraction_result = self.extraction_agent.run(
            chunks=chunks,
            questions=questions,
            facets_by_question=facets_by_question,
        )

        # -----------------------------------------
        # 6. Résultat global
        # -----------------------------------------

        return ExtractionWorkflowResult(
            project_id=self.project_id,
            processed_papers=[
                extraction.paper_id
                for extraction in extractions
            ],
            total_chunks=len(chunks),
            facets_by_question=facets_by_question,
            extraction_result=extraction_result,
        )
