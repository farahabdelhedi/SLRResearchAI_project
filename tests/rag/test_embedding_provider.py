
import pytest

from slrresearch.rag.embedding_provider import EmbeddingProvider


def test_embedding_provider_cannot_be_instantiated():
    with pytest.raises(TypeError):
        EmbeddingProvider()


def test_concrete_provider_must_implement_both_methods():

    class IncompleteProvider(EmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return []

    with pytest.raises(TypeError):
        IncompleteProvider()
