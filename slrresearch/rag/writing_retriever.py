from pydantic import BaseModel, Field

from slrresearch.core.adaptive_rag.contracts import RetrievalProvenance
from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.rag.lexical_retriever import lexical_retrieve
from slrresearch.rag.semantic_retriever import cosine_similarity
from slrresearch.repositories.writing_repository import WritingRepository
from slrresearch.schemas.evidence_extraction import Chunk
from slrresearch.schemas.research_question import ResearchQuestion


class WritingChunk(BaseModel):
    paper_id: str
    chunk_id: str
    page: int = Field(ge=1)
    text: str = Field(min_length=1)
    evidence: str = ""
    extracted_content: str = ""
    research_question_id: str | None = None
    article_title: str | None = None
    section: str | None = None
    provenance: list[RetrievalProvenance] = Field(default_factory=list)


class WritingRetriever:
    """Retrieve the most relevant extracted evidence for a research question."""

    def __init__(
        self,
        top_k: int = 5,
        embedding_provider: EmbeddingProvider | None = None,
    ):
        self.top_k = top_k
        self.embedding_provider = embedding_provider

    def retrieve(
        self,
        research_question: ResearchQuestion | str,
        extraction_results,
    ) -> list[WritingChunk]:
        if self.top_k <= 0:
            return []

        question_id = (
            research_question.identifier
            if isinstance(research_question, ResearchQuestion)
            else None
        )
        question_text = (
            research_question.question
            if isinstance(research_question, ResearchQuestion)
            else research_question
        )
        if not isinstance(question_text, str):
            raise TypeError("research_question doit être une chaîne ou une RQ.")
        if not question_text.strip():
            return []

        chunks = WritingRepository.load_extraction_chunks(extraction_results)
        if question_id is not None:
            chunks = [
                chunk
                for chunk in chunks
                if chunk.research_question_id in (None, question_id)
            ]

        if not chunks:
            return []

        if self.embedding_provider is not None:
            texts = [
                chunk.evidence or chunk.extracted_content or chunk.text
                for chunk in chunks
            ]
            embeddings = self.embedding_provider.embed_documents(texts)
            if len(embeddings) != len(chunks):
                raise ValueError(
                    "Le nombre d'embeddings doit correspondre "
                    "au nombre de chunks."
                )
            if any(not embedding for embedding in embeddings):
                raise ValueError("Les embeddings ne doivent pas être vides.")

            query_embedding = self.embedding_provider.embed_query(question_text)
            if not query_embedding:
                raise ValueError(
                    "L'embedding de la question ne doit pas être vide."
                )
            scored = [
                (
                    cosine_similarity(query_embedding, embedding),
                    index,
                )
                for index, embedding in enumerate(embeddings)
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            return [chunks[index] for _, index in scored[: self.top_k]]

        lexical_chunks = [
            Chunk(
                paper_id=chunk.paper_id,
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                text=" ".join(
                    part
                    for part in (
                        chunk.evidence,
                        chunk.extracted_content,
                        chunk.text,
                    )
                    if part
                ),
            )
            for chunk in chunks
        ]
        ranked = lexical_retrieve(
            chunks=lexical_chunks,
            question=question_text,
            k=self.top_k,
        )
        ranked_ids = [(chunk.paper_id, chunk.chunk_id) for chunk in ranked]
        return [
            next(
                chunk
                for chunk in chunks
                if (chunk.paper_id, chunk.chunk_id) == ranked_id
            )
            for ranked_id in ranked_ids
        ]
