
import math

from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.schemas.evidence_extraction import Chunk


def cosine_similarity(
    left: list[float],
    right: list[float],
) -> float:
    """Calcule la similarité cosinus entre deux embeddings."""

    if len(left) != len(right):
        raise ValueError(
            "Les deux embeddings doivent avoir la même dimension."
        )

    if not left or not right:
        return 0.0

    dot_product = sum(
        a * b for a, b in zip(left, right)
    )

    left_norm = math.sqrt(sum(value**2 for value in left))
    right_norm = math.sqrt(sum(value**2 for value in right))

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    return dot_product / (left_norm * right_norm)


class SemanticRetriever:
    """
    Recherche les chunks les plus pertinents selon leur
    similarité sémantique avec une question.
    """

    def __init__(self, embedding_provider: EmbeddingProvider):
        self.embedding_provider = embedding_provider
        self.chunks: list[Chunk] = []
        self.embeddings: list[list[float]] = []

    def index(self, chunks: list[Chunk]) -> None:
        """
        Génère et conserve les embeddings des chunks.

        Cette opération est effectuée lors de l'indexation,
        et non à chaque recherche.
        """

        if not chunks:
            self.chunks = []
            self.embeddings = []
            return

        texts = [chunk.text for chunk in chunks]

        embeddings = self.embedding_provider.embed_documents(texts)

        if len(embeddings) != len(chunks):
            raise ValueError(
                "Le nombre d'embeddings doit correspondre "
                "au nombre de chunks."
            )

        if any(not embedding for embedding in embeddings):
            raise ValueError(
                "Les embeddings ne doivent pas être vides."
            )

        dimensions = {len(embedding) for embedding in embeddings}

        if len(dimensions) != 1:
            raise ValueError(
                "Tous les embeddings doivent avoir la même dimension."
            )

        self.chunks = list(chunks)
        self.embeddings = embeddings

    def retrieve(
        self,
        question: str,
        k: int = 3,
    ) -> list[Chunk]:
        """
        Retourne les k chunks les plus proches sémantiquement
        de la question.
        """

        if k <= 0 or not self.chunks:
            return []

        if not question.strip():
            return []

        query_embedding = self.embedding_provider.embed_query(question)

        if not query_embedding:
            raise ValueError(
                "L'embedding de la question ne doit pas être vide."
            )

        scored_chunks = []

        for chunk, chunk_embedding in zip(
            self.chunks,
            self.embeddings,
        ):
            score = cosine_similarity(
                query_embedding,
                chunk_embedding,
            )

            scored_chunks.append((score, chunk))

        scored_chunks.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            chunk
            for _, chunk in scored_chunks[:k]
        ]
