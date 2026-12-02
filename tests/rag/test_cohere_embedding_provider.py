
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from slrresearch.rag.cohere_embedding_provider import CohereEmbeddingProvider


@pytest.fixture
def mock_client():
    client = MagicMock()

    def fake_embed(**kwargs):
        embeddings = [
            [0.1] * kwargs["output_dimension"]
            for _ in kwargs["texts"]
        ]

        return SimpleNamespace(
            embeddings=SimpleNamespace(float=embeddings)
        )

    client.embed.side_effect = fake_embed
    return client


@pytest.fixture
def provider(mock_client):
    return CohereEmbeddingProvider(
        output_dimension=3,
        api_key="fake-test-key",
        client=mock_client,
    )


def test_embed_documents(provider, mock_client):
    result = provider.embed_documents(["chunk 1", "chunk 2"])

    assert len(result) == 2
    assert len(result[0]) == 3

    mock_client.embed.assert_called_once()

    kwargs = mock_client.embed.call_args.kwargs
    assert kwargs["input_type"] == "search_document"


def test_embed_query(provider, mock_client):
    result = provider.embed_query("What is machine learning?")

    assert len(result) == 3

    kwargs = mock_client.embed.call_args.kwargs
    assert kwargs["input_type"] == "search_query"


def test_empty_documents(provider, mock_client):
    assert provider.embed_documents([]) == []
    mock_client.embed.assert_not_called()


def test_empty_query_is_rejected(provider):
    with pytest.raises(ValueError):
        provider.embed_query("")


def test_invalid_document_is_rejected(provider):
    with pytest.raises(ValueError):
        provider.embed_documents(["valid chunk", ""])


def test_documents_are_split_into_batches(provider, mock_client):
    texts = [f"chunk {i}" for i in range(100)]

    result = provider.embed_documents(texts)

    assert len(result) == 100
    assert mock_client.embed.call_count == 2

    first_call = mock_client.embed.call_args_list[0].kwargs
    second_call = mock_client.embed.call_args_list[1].kwargs

    assert len(first_call["texts"]) == 96
    assert len(second_call["texts"]) == 4


def test_missing_api_key():
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        CohereEmbeddingProvider(
            api_key="",
            client=None,
        )
