
from collections.abc import Callable

from slrresearch.rag.lexical_retriever import lexical_retrieve
from slrresearch.rag.qdrant_semantic_retriever import QdrantSemanticRetriever
from slrresearch.schemas.evidence_extraction import Chunk


RetrievalTool = Callable[[str], list[Chunk]]


def build_retrieval_tools(
    chunks: list[Chunk],
    semantic_retriever: QdrantSemanticRetriever,
    top_k: int = 5,
) -> dict[str, RetrievalTool]:
    """
    Construit le registre des outils de recherche
    utilisés par l'Adaptive RAG.
    """

    if top_k <= 0:
        raise ValueError("top_k doit être positif.")

    if not chunks:
        raise ValueError("La liste des chunks ne doit pas être vide.")

    return {
        "lexical": lambda query: lexical_retrieve(
            chunks=chunks,
            question=query,
            k=top_k,
        ),
        "semantic": lambda query: semantic_retriever.retrieve(
            question=query,
            k=top_k,
        ),
    }
