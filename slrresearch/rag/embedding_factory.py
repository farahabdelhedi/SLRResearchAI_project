
from slrresearch.config import Settings
from slrresearch.rag.embedding_provider import EmbeddingProvider


def build_embedding_provider(
    settings: Settings,
) -> EmbeddingProvider:

    if settings.embedding_provider == "local":
        from slrresearch.rag.local_embedding_provider import (
            LocalEmbeddingProvider,
        )

        return LocalEmbeddingProvider(
            model_name=settings.local_embedding_model,
        )

    if settings.embedding_provider == "cohere":
        if not settings.cohere_api_key:
            raise ValueError("COHERE_API_KEY manque dans .env")

        from slrresearch.rag.cohere_embedding_provider import (
            CohereEmbeddingProvider,
        )

        return CohereEmbeddingProvider(
            model=settings.cohere_embedding_model,
            api_key=settings.cohere_api_key,
        )

    raise ValueError(
        "EMBEDDING_PROVIDER doit valoir local ou cohere"
    )
