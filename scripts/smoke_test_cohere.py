
from slrresearch.rag.cohere_embedding_provider import CohereEmbeddingProvider


def main():
    provider = CohereEmbeddingProvider()

    # Deux extraits scientifiques de démonstration
    documents = [
        "Retrieval-Augmented Generation combines information retrieval "
        "with text generation using large language models.",

        "Semantic search uses vector embeddings to retrieve documents "
        "based on their meaning rather than exact keywords."
    ]

    print("1. Génération des embeddings des documents...")

    document_vectors = provider.embed_documents(documents)

    print(f"Nombre de vecteurs : {len(document_vectors)}")
    print(f"Dimension : {len(document_vectors[0])}")

    question = "How does semantic search improve information retrieval?"

    print("\n2. Génération de l'embedding de la question...")

    query_vector = provider.embed_query(question)

    print(f"Dimension de la question : {len(query_vector)}")

    print("\nCohere Embedding API fonctionne correctement !")


if __name__ == "__main__":
    main()
