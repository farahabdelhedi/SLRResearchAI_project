
from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.rag.vector_store import QdrantVectorStore
from slrresearch.schemas.evidence_extraction import Chunk


class QdrantSemanticRetriever:
    """
    Effectue une recherche sémantique dans Qdrant.

    Il calcule l'embedding de la requête, interroge Qdrant
    et convertit les résultats en objets Chunk.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        project_id: str,
    ):
        if not project_id.strip():
            raise ValueError("project_id ne doit pas être vide.")

        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.project_id = project_id

    def retrieve(self, question: str, k: int = 5) -> list[Chunk]:
        """
        Récupère les k chunks les plus pertinents depuis Qdrant.
        """

        if not question.strip():
            raise ValueError("La question ne doit pas être vide.")

        if k <= 0:
            raise ValueError("k doit être positif.")

        # 1. Calculer l'embedding de la requête
        query_embedding = self.embedding_provider.embed_query(question)

        if not query_embedding:
            raise ValueError("L'embedding de la requête est vide.")

        # 2. Effectuer la recherche Top-K dans Qdrant
        results = self.vector_store.search(
            query_embedding=query_embedding,
            project_id=self.project_id,
            limit=k,
        )

        # 3. Convertir les résultats Qdrant en objets Chunk
        chunks = []

        for point in results:
            payload = point.payload or {}

            chunk = Chunk(
                paper_id=payload["paper_id"],
                chunk_id=payload["chunk_id"],
                page=payload["page"],
                text=payload["text"],
            )

            chunks.append(chunk)

        return chunks

    def __call__(self, question: str) -> list[Chunk]:
        """Permet d'utiliser directement le retriever comme un outil."""
        return self.retrieve(question)
