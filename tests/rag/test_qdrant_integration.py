
import pytest
from qdrant_client import QdrantClient

from slrresearch.rag.vector_store import QdrantVectorStore
from slrresearch.schemas.evidence_extraction import Chunk


@pytest.fixture
def qdrant_store():
    """
    Utilise le véritable serveur Qdrant local.

    La collection est supprimée avant et après les tests
    pour éviter toute interaction avec les données du projet.
    """

    client = QdrantClient(url="http://localhost:6333")

    collection_name = "slr_integration_test"

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )

    yield store

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.close()


@pytest.fixture
def project_a_chunks():
    return [
        Chunk(
            paper_id="paper_1",
            chunk_id="paper_1_p1_c1",
            page=1,
            text="Artificial intelligence in healthcare.",
        ),
        Chunk(
            paper_id="paper_1",
            chunk_id="paper_1_p1_c2",
            page=1,
            text="Machine learning for medical diagnosis.",
        ),
    ]


def test_qdrant_collection_creation(qdrant_store):
    qdrant_store.ensure_collection(vector_size=3)

    assert qdrant_store.client.collection_exists(
        qdrant_store.collection_name
    )


def test_store_and_retrieve_chunks(
    qdrant_store,
    project_a_chunks,
):
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    qdrant_store.upsert_chunks(
        project_id="project_A",
        chunks=project_a_chunks,
        embeddings=embeddings,
    )

    results = qdrant_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        project_id="project_A",
        limit=2,
    )

    assert len(results) == 2
    assert results[0].payload["text"] == (
        "Artificial intelligence in healthcare."
    )
    assert results[0].score > results[1].score


def test_project_isolation(
    qdrant_store,
    project_a_chunks,
):
    # Enregistrer les chunks du projet A.
    qdrant_store.upsert_chunks(
        project_id="project_A",
        chunks=project_a_chunks,
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    # Enregistrer un chunk du projet B.
    project_b_chunk = Chunk(
        paper_id="paper_2",
        chunk_id="paper_2_p1_c1",
        page=1,
        text="Deep learning in medical imaging.",
    )

    qdrant_store.upsert_chunks(
        project_id="project_B",
        chunks=[project_b_chunk],
        embeddings=[[0.9, 0.1, 0.0]],
    )

    # Rechercher uniquement dans le projet A.
    results_a = qdrant_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        project_id="project_A",
        limit=10,
    )

    # Rechercher uniquement dans le projet B.
    results_b = qdrant_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        project_id="project_B",
        limit=10,
    )

    assert len(results_a) == 2
    assert len(results_b) == 1

    assert all(
        result.payload["project_id"] == "project_A"
        for result in results_a
    )

    assert all(
        result.payload["project_id"] == "project_B"
        for result in results_b
    )


def test_filter_search_by_paper(
    qdrant_store,
    project_a_chunks,
):
    qdrant_store.upsert_chunks(
        project_id="project_A",
        chunks=project_a_chunks,
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    results = qdrant_store.search(
        query_embedding=[1.0, 0.0, 0.0],
        project_id="project_A",
        paper_id="paper_1",
        limit=10,
    )

    assert len(results) == 2
    assert all(
        result.payload["paper_id"] == "paper_1"
        for result in results
    )
def test_existing_collection_rejects_different_vector_size(qdrant_store):
    qdrant_store.ensure_collection(vector_size=3)

    with pytest.raises(ValueError, match="dimension"):
        qdrant_store.ensure_collection(vector_size=4)