
import numpy as np
import pytest

from slrresearch.rag.local_embedding_provider import LocalEmbeddingProvider


class FakeModel:
    def __init__(self):
        self.received_texts = None
        self.received_kwargs = None

    def encode(self, texts, **kwargs):
        self.received_texts = texts
        self.received_kwargs = kwargs

        if isinstance(texts, str):
            return np.array([0.1, 0.2, 0.3])

        return np.array([
            [0.1, 0.2, 0.3]
            for _ in texts
        ])


@pytest.fixture
def fake_model():
    return FakeModel()


@pytest.fixture
def provider(fake_model):
    return LocalEmbeddingProvider(model=fake_model)


def test_embed_documents_adds_passage_prefix(provider, fake_model):
    result = provider.embed_documents([
        "First scientific chunk",
        "Second scientific chunk",
    ])

    assert fake_model.received_texts == [
        "passage: First scientific chunk",
        "passage: Second scientific chunk",
    ]
    assert len(result) == 2
    assert len(result[0]) == 3


def test_embed_query_adds_query_prefix(provider, fake_model):
    result = provider.embed_query("What is semantic search?")

    assert fake_model.received_texts == (
        "query: What is semantic search?"
    )
    assert len(result) == 3


def test_embed_documents_empty_list(provider):
    assert provider.embed_documents([]) == []


def test_embed_documents_rejects_empty_text(provider):
    with pytest.raises(ValueError):
        provider.embed_documents(["Valid text", " "])


@pytest.mark.parametrize("text", ["", " ", None])
def test_embed_query_rejects_invalid_text(provider, text):
    with pytest.raises(ValueError):
        provider.embed_query(text)


def test_embeddings_are_normalized(provider, fake_model):
    provider.embed_documents(["Scientific text"])

    assert fake_model.received_kwargs["normalize_embeddings"] is True


def test_embedding_output_is_python_list(provider):
    result = provider.embed_query("Test question")

    assert isinstance(result, list)
    assert all(isinstance(value, float) for value in result)
