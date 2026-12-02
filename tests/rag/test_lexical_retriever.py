
import pytest

from slrresearch.rag.lexical_retriever import (
    tokenize,
    _cosine_sparse,
    lexical_retrieve,
)
from slrresearch.schemas.evidence_extraction import Chunk


def make_chunk(
    paper_id: str,
    chunk_id: str,
    text: str,
    page: int = 1,
) -> Chunk:
    return Chunk(
        paper_id=paper_id,
        chunk_id=chunk_id,
        page=page,
        text=text,
    )


def test_tokenize():
    tokens = tokenize("Deep Learning for Image Classification")

    assert tokens == [
        "deep",
        "learning",
        "for",
        "image",
        "classification",
    ]



def test_tokenize_ignores_short_tokens():
    tokens = tokenize("AI is a part of ML")

    assert tokens == ["ai", "is", "part", "of", "ml"]



def test_cosine_sparse_identical_vectors():
    vector = {"deep": 2.0, "learning": 1.0}

    assert _cosine_sparse(vector, vector) == pytest.approx(1.0)


def test_cosine_sparse_orthogonal_vectors():
    left = {"deep": 1.0}
    right = {"robotics": 1.0}

    assert _cosine_sparse(left, right) == 0.0


def test_cosine_sparse_empty_vectors():
    assert _cosine_sparse({}, {"deep": 1.0}) == 0.0
    assert _cosine_sparse({"deep": 1.0}, {}) == 0.0


def test_lexical_retrieve_returns_most_relevant_chunks():
    chunks = [
        make_chunk(
            "paper_1",
            "chunk_1",
            "Deep learning methods for medical image classification.",
        ),
        make_chunk(
            "paper_2",
            "chunk_2",
            "Agricultural economics and international trade.",
        ),
        make_chunk(
            "paper_3",
            "chunk_3",
            "Convolutional neural networks for medical image analysis.",
        ),
    ]

    results = lexical_retrieve(
        chunks=chunks,
        question="deep learning for medical image classification",
        k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "chunk_1"


def test_lexical_retrieve_returns_empty_for_no_match():
    chunks = [
        make_chunk(
            "paper_1",
            "chunk_1",
            "Agricultural economics and international trade.",
        ),
    ]

    results = lexical_retrieve(
        chunks=chunks,
        question="quantum computing algorithms",
    )

    assert results == []


def test_lexical_retrieve_handles_empty_inputs():
    assert lexical_retrieve([], "deep learning") == []

    chunks = [
        make_chunk("paper_1", "chunk_1", "Deep learning."),
    ]

    assert lexical_retrieve(chunks, "") == []
    assert lexical_retrieve(chunks, "deep learning", k=0) == []


def test_lexical_retrieve_respects_k():
    chunks = [
        make_chunk("paper_1", "chunk_1", "Deep learning models."),
        make_chunk("paper_2", "chunk_2", "Deep learning algorithms."),
        make_chunk("paper_3", "chunk_3", "Deep learning techniques."),
    ]

    results = lexical_retrieve(
        chunks=chunks,
        question="deep learning",
        k=2,
    )

    assert len(results) == 2
