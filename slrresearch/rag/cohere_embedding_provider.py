
import os

import cohere
from dotenv import load_dotenv

from slrresearch.rag.embedding_provider import EmbeddingProvider


class CohereEmbeddingProvider(EmbeddingProvider):
    """Embedding provider using Cohere Embed API."""

    def __init__(
        self,
        model: str = "embed-v5.0-fast",
        output_dimension: int = 1024,
        api_key: str | None = None,
        client=None,
    ):
        load_dotenv()

        self.model = model
        self.output_dimension = output_dimension

        key = api_key if api_key is not None else os.getenv("COHERE_API_KEY")
        if not key and client is None:
            raise ValueError("COHERE_API_KEY is missing.")

        self.client = client or cohere.ClientV2(api_key=key)

    def _embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[list[float]]:

        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Texts must be non-empty strings.")

        all_embeddings = []

        # Cohere accepts at most 96 texts per request.
        for start in range(0, len(texts), 96):
            batch = texts[start:start + 96]

            response = self.client.embed(
                model=self.model,
                texts=batch,
                input_type=input_type,
                embedding_types=["float"],
                output_dimension=self.output_dimension,
            )

            embeddings = response.embeddings.float

            if len(embeddings) != len(batch):
                raise ValueError("Cohere returned an unexpected number of embeddings.")

            for embedding in embeddings:
                vector = [float(value) for value in embedding]

                if len(vector) != self.output_dimension:
                    raise ValueError("Unexpected embedding dimension.")

                all_embeddings.append(vector)

        return all_embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, input_type="search_document")

    def embed_query(self, text: str) -> list[float]:
        embeddings = self._embed([text], input_type="search_query")
        return embeddings[0]
