
import math
import re
from collections import Counter

from slrresearch.schemas.evidence_extraction import Chunk


def tokenize(text: str) -> list[str]:
    """Transforme un texte en une liste de tokens normalisés."""
    return re.findall(r"[a-zA-ZÀ-ÿ0-9]{2,}", text.casefold())


def _cosine_sparse(
    left: dict[str, float],
    right: dict[str, float],
) -> float:
    """Calcule la similarité cosinus entre deux vecteurs creux."""
    if not left or not right:
        return 0.0

    dot_product = sum(
        value * right.get(term, 0.0)
        for term, value in left.items()
    )

    left_norm = math.sqrt(sum(value**2 for value in left.values()))
    right_norm = math.sqrt(sum(value**2 for value in right.values()))

    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0

    return dot_product / (left_norm * right_norm)


def lexical_retrieve(
    chunks: list[Chunk],
    question: str,
    k: int = 3,
) -> list[Chunk]:
    """
    Recherche les chunks les plus pertinents selon une pondération
    lexicale de type TF-IDF et une similarité cosinus.
    """
    if k <= 0 or not chunks:
        return []

    query_tokens = tokenize(question)
    if not query_tokens:
        return []

    documents = [tokenize(chunk.text) for chunk in chunks]
    document_frequency = Counter()

    for tokens in documents:
        document_frequency.update(set(tokens))

    total_documents = len(documents)

    query_vector = {}
    for term, frequency in Counter(query_tokens).items():
        if term in document_frequency:
            idf = math.log(
                (total_documents + 1)
                / (document_frequency[term] + 1)
            ) + 1
            query_vector[term] = frequency * idf

    if not query_vector:
        return []

    scored_chunks = []

    for chunk, tokens in zip(chunks, documents):
        term_frequency = Counter(tokens)
        document_vector = {}

        for term, frequency in term_frequency.items():
            idf = math.log(
                (total_documents + 1)
                / (document_frequency[term] + 1)
            ) + 1
            document_vector[term] = frequency * idf

        score = _cosine_sparse(query_vector, document_vector)

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    return [chunk for _, chunk in scored_chunks[:k]]
