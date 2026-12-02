
from math import isfinite
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from slrresearch.schemas.evidence_extraction import Chunk


class QdrantVectorStore:
    """
    Gère le stockage et la recherche des embeddings dans Qdrant.

    Cette classe ne calcule pas les embeddings.
    Elle reçoit des vecteurs déjà calculés par un EmbeddingProvider.
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "slr_evidence_chunks",
        client: QdrantClient | None = None,
    ):
        self.client = client or QdrantClient(url=url)
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        """
        Crée la collection si elle n'existe pas.

        Vérifie également que la dimension des vecteurs
        correspond à celle de la collection existante.
        """

        if vector_size <= 0:
            raise ValueError(
                "La dimension des vecteurs doit être positive."
            )

        if self.client.collection_exists(self.collection_name):
            collection_info = self.client.get_collection(
                self.collection_name
            )

            existing_vector_size = (
                collection_info.config.params.vectors.size
            )

            if existing_vector_size != vector_size:
                raise ValueError(
                    f"Incompatible vector dimension: "
                    f"collection dimension is {existing_vector_size}, "
                    f"requested dimension is {vector_size}."
                )

            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )

    def upsert_chunks(
        self,
        project_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """
        Enregistre les chunks et leurs embeddings dans Qdrant.

        Chaque point contient :
        - un identifiant unique ;
        - un embedding ;
        - les métadonnées du chunk.
        """

        if not project_id.strip():
            raise ValueError("project_id ne doit pas être vide.")

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Le nombre de chunks doit correspondre "
                "au nombre d'embeddings."
            )

        if not chunks:
            return

        vector_size = len(embeddings[0])

        if vector_size == 0:
            raise ValueError("Les embeddings ne doivent pas être vides.")

        points = []

        for chunk, embedding in zip(chunks, embeddings):

            if len(embedding) != vector_size:
                raise ValueError(
                    "Tous les embeddings doivent avoir "
                    "la même dimension."
                )

            if any(not isfinite(value) for value in embedding):
                raise ValueError(
                    "Les embeddings doivent contenir "
                    "uniquement des valeurs finies."
                )

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{project_id}:{chunk.paper_id}:{chunk.chunk_id}",
                )
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "project_id": project_id,
                        "paper_id": chunk.paper_id,
                        "chunk_id": chunk.chunk_id,
                        "page": chunk.page,
                        "text": chunk.text,
                    },
                )
            )

        self.ensure_collection(vector_size)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        query_embedding: list[float],
        project_id: str,
        paper_id: str | None = None,
        limit: int = 5,
    ):
        """
        Recherche les chunks les plus proches d'un embedding.

        La recherche est obligatoirement limitée à un projet SLR.
        Un filtre supplémentaire par article est possible.
        """

        if not project_id.strip():
            raise ValueError("project_id ne doit pas être vide.")

        if not query_embedding:
            raise ValueError("L'embedding de recherche est vide.")

        if any(not isfinite(value) for value in query_embedding):
            raise ValueError("L'embedding contient une valeur non finie.")

        if limit <= 0:
            raise ValueError("limit doit être positif.")

        if not self.client.collection_exists(self.collection_name):
            return []

        conditions = [
            FieldCondition(
                key="project_id",
                match=MatchValue(value=project_id),
            )
        ]

        if paper_id is not None:
            if not paper_id.strip():
                raise ValueError("paper_id ne doit pas être vide.")

            conditions.append(
                FieldCondition(
                    key="paper_id",
                    match=MatchValue(value=paper_id),
                )
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=Filter(must=conditions),
            limit=limit,
            with_payload=True,
        )

        return response.points
