
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from slrresearch.rag.vector_store import QdrantVectorStore
from slrresearch.schemas.evidence_extraction import Chunk


@pytest.fixture
def mock_client():
    return MagicMock()


@pytest.fixture
def store(mock_client):
    return QdrantVectorStore(
        client=mock_client,
        collection_name="test_collection",
    )


@pytest.fixture
def chunks():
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


@pytest.fixture
def embeddings():
    return [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]


# -------------------------
# Tests: ensure_collection
# -------------------------

def test_create_collection_when_missing(store, mock_client):
    mock_client.collection_exists.return_value = False

    store.ensure_collection(vector_size=3)

    mock_client.create_collection.assert_called_once()
    assert (
        mock_client.create_collection.call_args.kwargs["collection_name"]
        == "test_collection"
    )


def test_do_not_recreate_existing_collection(store, mock_client):
    mock_client.collection_exists.return_value = True

    mock_client.get_collection.return_value.config.params.vectors.size = 3

    store.ensure_collection(vector_size=3)

    mock_client.get_collection.assert_called_once_with(
        store.collection_name
    )
    mock_client.create_collection.assert_not_called()

def test_reject_invalid_vector_size(store):
    with pytest.raises(ValueError):
        store.ensure_collection(vector_size=0)


# -------------------------
# Tests: upsert_chunks
# -------------------------

def test_upsert_chunks_success(
    store,
    mock_client,
    chunks,
    embeddings,
):
    mock_client.collection_exists.return_value = False

    store.upsert_chunks(
        project_id="project_1",
        chunks=chunks,
        embeddings=embeddings,
    )

    mock_client.upsert.assert_called_once()

    points = mock_client.upsert.call_args.kwargs["points"]

    assert len(points) == 2
    assert points[0].vector == embeddings[0]
    assert points[0].payload["project_id"] == "project_1"
    assert points[0].payload["paper_id"] == "paper_1"
    assert points[0].payload["page"] == 1
    assert points[0].payload["text"] == chunks[0].text


def test_upsert_rejects_empty_project_id(
    store,
    chunks,
    embeddings,
):
    with pytest.raises(ValueError):
        store.upsert_chunks(
            project_id=" ",
            chunks=chunks,
            embeddings=embeddings,
        )


def test_upsert_rejects_different_lengths(
    store,
    chunks,
):
    with pytest.raises(ValueError):
        store.upsert_chunks(
            project_id="project_1",
            chunks=chunks,
            embeddings=[[0.1, 0.2]],
        )


def test_upsert_rejects_inconsistent_dimensions(
    store,
    chunks,
):
    with pytest.raises(ValueError):
        store.upsert_chunks(
            project_id="project_1",
            chunks=chunks,
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.4, 0.5],
            ],
        )


def test_upsert_rejects_non_finite_values(
    store,
    chunks,
):
    with pytest.raises(ValueError):
        store.upsert_chunks(
            project_id="project_1",
            chunks=chunks,
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.4, float("nan"), 0.6],
            ],
        )


def test_upsert_empty_chunks_does_nothing(
    store,
    mock_client,
):
    store.upsert_chunks(
        project_id="project_1",
        chunks=[],
        embeddings=[],
    )

    mock_client.upsert.assert_not_called()


# -------------------------
# Tests: search
# -------------------------

def test_search_success(
    store,
    mock_client,
):
    expected_points = [
        SimpleNamespace(
            id="point_1",
            score=0.95,
            payload={
                "project_id": "project_1",
                "paper_id": "paper_1",
                "text": "Artificial intelligence.",
            },
        )
    ]

    mock_client.collection_exists.return_value = True
    mock_client.query_points.return_value = SimpleNamespace(
        points=expected_points
    )

    results = store.search(
        query_embedding=[0.1, 0.2, 0.3],
        project_id="project_1",
        limit=5,
    )

    assert results == expected_points
    mock_client.query_points.assert_called_once()

    call_args = mock_client.query_points.call_args.kwargs

    assert call_args["collection_name"] == "test_collection"
    assert call_args["query"] == [0.1, 0.2, 0.3]
    assert call_args["limit"] == 5


def test_search_filters_by_project_and_paper(
    store,
    mock_client,
):
    mock_client.collection_exists.return_value = True
    mock_client.query_points.return_value = SimpleNamespace(
        points=[]
    )

    store.search(
        query_embedding=[0.1, 0.2, 0.3],
        project_id="project_1",
        paper_id="paper_1",
    )

    query_filter = (
        mock_client.query_points.call_args.kwargs["query_filter"]
    )

    conditions = query_filter.must

    assert len(conditions) == 2
    assert conditions[0].key == "project_id"
    assert conditions[0].match.value == "project_1"
    assert conditions[1].key == "paper_id"
    assert conditions[1].match.value == "paper_1"


def test_search_returns_empty_if_collection_missing(
    store,
    mock_client,
):
    mock_client.collection_exists.return_value = False

    results = store.search(
        query_embedding=[0.1, 0.2, 0.3],
        project_id="project_1",
    )

    assert results == []
    mock_client.query_points.assert_not_called()


@pytest.mark.parametrize(
    "query_embedding, project_id, limit",
    [
        ([0.1, 0.2], " ", 5),
        ([], "project_1", 5),
        ([0.1, float("inf")], "project_1", 5),
        ([0.1, 0.2], "project_1", 0),
    ],
)
def test_search_rejects_invalid_parameters(
    store,
    query_embedding,
    project_id,
    limit,
):
    with pytest.raises(ValueError):
        store.search(
            query_embedding=query_embedding,
            project_id=project_id,
            limit=limit,
        )
