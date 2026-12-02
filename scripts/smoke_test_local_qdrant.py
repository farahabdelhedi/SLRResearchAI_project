
from slrresearch.rag.local_embedding_provider import LocalEmbeddingProvider
from slrresearch.rag.vector_store import QdrantVectorStore
from slrresearch.schemas.evidence_extraction import Chunk


def main():
    # 1. Initialiser le modèle local
    provider = LocalEmbeddingProvider()

    # 2. Initialiser Qdrant avec une collection distincte
    vector_store = QdrantVectorStore(
        url="http://localhost:6333",
        collection_name="slr_local_test",
    )

    # 3. Préparer les chunks de test
    chunks = [
        Chunk(
            paper_id="paper_local_001",
            chunk_id="chunk_001",
            page=1,
            text=(
                "Retrieval-Augmented Generation combines "
                "information retrieval with text generation "
                "using large language models."
            ),
        ),
        Chunk(
            paper_id="paper_local_001",
            chunk_id="chunk_002",
            page=2,
            text=(
                "Semantic search uses vector embeddings to retrieve "
                "documents based on their meaning rather than "
                "exact keywords."
            ),
        ),
    ]

    # 4. Générer les embeddings des documents
    print("1. Génération des embeddings locaux...")
    document_texts = [chunk.text for chunk in chunks]
    embeddings = provider.embed_documents(document_texts)

    print(f"Nombre de vecteurs : {len(embeddings)}")
    print(f"Dimension : {len(embeddings[0])}")

    # 5. Enregistrer les chunks dans Qdrant
    print("\n2. Enregistrement dans Qdrant...")
    vector_store.upsert_chunks(
        project_id="local_test",
        chunks=chunks,
        embeddings=embeddings,
    )
    print("Chunks enregistrés avec succès.")

    # 6. Générer l'embedding de la question
    question = "How does semantic search retrieve relevant documents?"

    print("\n3. Génération de l'embedding de la question...")
    query_vector = provider.embed_query(question)

    print(f"Dimension de la question : {len(query_vector)}")

    # 7. Effectuer la recherche sémantique
    print("\n4. Recherche sémantique dans Qdrant...")
    results = vector_store.search(
        query_embedding=query_vector,
        project_id="local_test",
        limit=2,
    )

    # 8. Afficher les résultats
    print(f"\nNombre de résultats : {len(results)}")

    for index, point in enumerate(results, start=1):
        print(f"\nRésultat {index}")
        print(f"Score : {point.score:.4f}")
        print(f"Paper ID : {point.payload['paper_id']}")
        print(f"Page : {point.payload['page']}")
        print(f"Texte : {point.payload['text']}")

    print("\nLocal Embeddings + Qdrant fonctionne correctement !")


if __name__ == "__main__":
    main()
