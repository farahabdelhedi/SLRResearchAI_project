
from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """
    Interface abstraite pour les fournisseurs d'embeddings.

    Elle permet au RAG d'utiliser différents modèles
    sans dépendre directement d'un fournisseur particulier.
    """
    #transforme les documents en vecteurs pour la recherche sémantique
    @abstractmethod
    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Génère les embeddings d'une liste de documents.

        Args:
            texts: textes des chunks à vectoriser.

        Returns:
            Une liste de vecteurs, un par texte.
        """
        pass
    #transforme le question en vecteur pour la recherche sémantique
    @abstractmethod
    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """
        Génère l'embedding d'une question.

        Args:
            text: question de recherche.

        Returns:
            Le vecteur représentant la question.
        """
        pass
