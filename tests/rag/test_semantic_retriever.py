
import pytest

from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.rag.semantic_retriever import (
    SemanticRetriever,
    cosine_similarity,
)
from slrresearch.schemas.evidence_extraction import Chunk


class FakeEmbeddingProvider(EmbeddingProvider):
    """Fournisseur fictif utilisé uniquement pour les tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = {
            "Machine learning in healthcare": [1.0, 0.0, 0.0],
            "Deep learning for image classification": [0.9, 0.1, 0.0],
            "Climate change and agriculture": [0.0, 1.0, 0.0],
        }
        return [vectors[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


@pytest.fixture
def chunks():
    return [
        Chunk(
            paper_id="P1",
            chunk_id="P1_c1",
            page=1,
            text="Machine learning in healthcare",
        ),
        Chunk(
            paper_id="P2",
            chunk_id="P2_c1",
            page=2,
            text="Deep learning for image classification",
        ),
        Chunk(
            paper_id="P3",
            chunk_id="P3_c1",
            page=3,
            text="Climate change and agriculture",
        ),
    ]


@pytest.fixture
def retriever():
    return SemanticRetriever(FakeEmbeddingProvider())


def test_cosine_similarity():
    assert cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    ) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    assert cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    ) == pytest.approx(0.0)


def test_cosine_similarity_different_dimensions():
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0])


def test_cosine_similarity_zero_vector():
    assert cosine_similarity(
        [0.0, 0.0],
        [1.0, 0.0],
    ) == 0.0


def test_index_stores_chunks_and_embeddings(retriever, chunks):
    retriever.index(chunks)

    assert len(retriever.chunks) == 3
    assert len(retriever.embeddings) == 3


def test_retrieve_returns_most_similar_chunks(retriever, chunks):
    retriever.index(chunks)

    results = retriever.retrieve(
        "healthcare machine learning",
        k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "P1_c1"
    assert results[1].chunk_id == "P2_c1"


def test_retrieve_respects_k(retriever, chunks):
    retriever.index(chunks)

    results = retriever.retrieve("test", k=1)

    assert len(results) == 1


def test_retrieve_empty_question(retriever, chunks):
    retriever.index(chunks)

    assert retriever.retrieve("   ") == []


def test_retrieve_without_indexed_chunks(retriever):
    assert retriever.retrieve("machine learning") == []


def test_retrieve_non_positive_k(retriever, chunks):
    retriever.index(chunks)

    assert retriever.retrieve("machine learning", k=0) == []
    assert retriever.retrieve("machine learning", k=-1) == []


def test_index_empty_chunks(retriever, chunks):
    retriever.index(chunks)
    retriever.index([])

    assert retriever.chunks == []
    assert retriever.embeddings == []


def test_index_rejects_wrong_number_of_embeddings():
    class InvalidProvider(EmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0]]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    retriever = SemanticRetriever(InvalidProvider())

    chunks = [
        Chunk(paper_id="P1", chunk_id="c1", page=1, text="First"),
        Chunk(paper_id="P2", chunk_id="c2", page=1, text="Second"),
    ]

    with pytest.raises(ValueError):
        retriever.index(chunks)


def test_index_rejects_inconsistent_dimensions():
    class InvalidProvider(EmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0], [1.0, 0.0, 0.0]]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    retriever = SemanticRetriever(InvalidProvider())

    chunks = [
        Chunk(paper_id="P1", chunk_id="c1", page=1, text="First"),
        Chunk(paper_id="P2", chunk_id="c2", page=1, text="Second"),
    ]

    with pytest.raises(ValueError):
        retriever.index(chunks)


def test_index_rejects_empty_embeddings():
    class InvalidProvider(EmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[], []]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    retriever = SemanticRetriever(InvalidProvider())

    chunks = [
        Chunk(paper_id="P1", chunk_id="c1", page=1, text="First"),
        Chunk(paper_id="P2", chunk_id="c2", page=1, text="Second"),
    ]

    with pytest.raises(ValueError):
        retriever.index(chunks)
