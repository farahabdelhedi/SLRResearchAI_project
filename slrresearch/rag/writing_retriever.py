from __future__ import annotations

import math
from collections import Counter
from typing import Any

from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.rag.lexical_retriever import _cosine_sparse, tokenize
from slrresearch.rag.semantic_retriever import cosine_similarity
from slrresearch.repositories.writing_repository import WritingRepository
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing import WritingChunk


class WritingRetriever:
    """
    Récupère les Top-K chunks extraits les plus pertinents pour répondre
    à une Research Question tout en préservant leurs preuves et provenances.
    """

    def __init__(
        self,
        top_k: int = 5,
        embedding_provider: EmbeddingProvider | None = None,
    ):
        if top_k <= 0:
            raise ValueError("top_k doit être positif.")

        self.top_k = top_k
        self.embedding_provider = embedding_provider

    @staticmethod
    def _searchable_text(chunk: WritingChunk) -> str:
        parts = [
            chunk.extracted_content,
            chunk.evidence,
            chunk.text,
            chunk.section,
            chunk.article_title,
        ]
        return " ".join(part for part in parts if part).strip()

    @staticmethod
    def _compute_lexical_scores(
        chunks: list[WritingChunk],
        question: str,
    ) -> list[float]:
        query_tokens = tokenize(question)
        if not query_tokens or not chunks:
            return [0.0] * len(chunks)

        documents = [
            tokenize(WritingRetriever._searchable_text(chunk))
            for chunk in chunks
        ]
        doc_freq: Counter[str] = Counter()
        for tokens in documents:
            doc_freq.update(set(tokens))

        total_docs = len(documents)
        query_vector: dict[str, float] = {}
        for term, freq in Counter(query_tokens).items():
            if term in doc_freq:
                idf = math.log((total_docs + 1) / (doc_freq[term] + 1)) + 1.0
                query_vector[term] = freq * idf

        if not query_vector:
            return [0.0] * len(chunks)

        scores: list[float] = []
        for tokens in documents:
            term_freq = Counter(tokens)
            doc_vector: dict[str, float] = {}
            for term, freq in term_freq.items():
                idf = math.log((total_docs + 1) / (doc_freq[term] + 1)) + 1.0
                doc_vector[term] = freq * idf
            scores.append(_cosine_sparse(query_vector, doc_vector))

        return scores

    def _compute_semantic_scores(
        self,
        chunks: list[WritingChunk],
        question: str,
    ) -> list[float]:
        if self.embedding_provider is None or not chunks:
            return [0.0] * len(chunks)

        texts = [self._searchable_text(chunk) for chunk in chunks]
        chunk_embeddings = self.embedding_provider.embed_documents(texts)
        query_embedding = self.embedding_provider.embed_query(question)

        if len(chunk_embeddings) != len(chunks) or not query_embedding:
            return [0.0] * len(chunks)

        return [
            max(0.0, cosine_similarity(query_embedding, emb))
            for emb in chunk_embeddings
        ]

    def retrieve(
        self,
        research_question: ResearchQuestion | str,
        extraction_results: Any,
        question_id: str | None = None,
        top_k: int | None = None,
        paper_titles: dict[str, str] | None = None,
    ) -> list[WritingChunk]:
        """
        Recherche et retourne les Top-K chunks pertinents pour la question donnée.
        """
        limit = self.top_k if top_k is None else top_k
        if limit <= 0:
            raise ValueError("top_k doit être positif.")

        if isinstance(research_question, ResearchQuestion):
            target_qid = question_id or research_question.identifier
            question_text = research_question.question.strip()
        else:
            target_qid = (question_id or "").strip()
            question_text = str(research_question).strip()

        if not question_text:
            raise ValueError("La Research Question ne doit pas être vide.")

        all_chunks = WritingRepository.load_extraction_chunks(
            extraction_results,
            paper_titles=paper_titles,
        )

        if not all_chunks:
            return []

        has_labelled_chunks = any(
            bool(chunk.research_question_id) for chunk in all_chunks
        )

        if target_qid and has_labelled_chunks:
            candidates = [
                chunk
                for chunk in all_chunks
                if chunk.research_question_id in {target_qid, ""}
            ]
        else:
            candidates = list(all_chunks)

        if not candidates:
            return []

        lexical_scores = self._compute_lexical_scores(candidates, question_text)
        semantic_scores = self._compute_semantic_scores(candidates, question_text)

        scored: list[tuple[float, WritingChunk]] = []
        for chunk, lex_score, sem_score in zip(
            candidates,
            lexical_scores,
            semantic_scores,
        ):
            if self.embedding_provider is not None:
                combined = 0.5 * lex_score + 0.5 * sem_score
            else:
                combined = lex_score

            is_targeted = bool(
                target_qid and chunk.research_question_id == target_qid
            )

            # Exclure les chunks non étiquetés sans aucune pertinence
            if not is_targeted and combined <= 0.0:
                continue

            enriched = chunk.model_copy(
                update={"relevance_score": round(float(combined), 6)}
            )
            scored.append((combined, enriched))

        scored.sort(
            key=lambda item: (
                item[0],
                1 if (target_qid and item[1].research_question_id == target_qid) else 0,
            ),
            reverse=True,
        )

        return [chunk for _, chunk in scored[:limit]]
