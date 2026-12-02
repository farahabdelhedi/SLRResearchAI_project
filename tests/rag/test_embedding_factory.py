
from unittest.mock import patch

import pytest

from slrresearch.config import Settings
from slrresearch.rag.embedding_factory import build_embedding_provider


def test_build_local_embedding_provider():
    settings = Settings(embedding_provider="local")

    with patch(
        "slrresearch.rag.local_embedding_provider.LocalEmbeddingProvider"
    ) as mock_provider:
        provider = build_embedding_provider(settings)

        mock_provider.assert_called_once_with(
            model_name=settings.local_embedding_model
        )
        assert provider == mock_provider.return_value


def test_build_cohere_embedding_provider():
    settings = Settings(
        embedding_provider="cohere",
        cohere_api_key="fake-test-key",
    )

    with patch(
        "slrresearch.rag.cohere_embedding_provider.CohereEmbeddingProvider"
    ) as mock_provider:
        provider = build_embedding_provider(settings)

        mock_provider.assert_called_once_with(
            model=settings.cohere_embedding_model,
            api_key="fake-test-key",
        )
        assert provider == mock_provider.return_value


def test_cohere_without_api_key():
    settings = Settings(
        embedding_provider="cohere",
        cohere_api_key="",
    )

    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        build_embedding_provider(settings)


def test_invalid_embedding_provider():
    settings = Settings(embedding_provider="invalid")

    with pytest.raises(ValueError, match="EMBEDDING_PROVIDER"):
        build_embedding_provider(settings)
