
from pathlib import Path

import pymupdf


class PDFValidator:
    """
    Vérifie l'intégrité et la lisibilité d'un fichier PDF.
    """

    def validate(self, file_path: str) -> dict:
        """
        Vérifie qu'un fichier existe, qu'il est bien un PDF
        et qu'il contient au moins une page lisible.
        """

        path = Path(file_path)

        # 1. Vérifier l'existence du fichier.
        if not path.exists():
            return {
                "valid": False,
                "error": "Le fichier PDF n'existe pas.",
                "page_count": 0,
            }

        # 2. Vérifier l'extension.
        if path.suffix.lower() != ".pdf":
            return {
                "valid": False,
                "error": "L'extension du fichier n'est pas .pdf.",
                "page_count": 0,
            }

        # 3. Vérifier que le fichier n'est pas vide.
        if path.stat().st_size == 0:
            return {
                "valid": False,
                "error": "Le fichier PDF est vide.",
                "page_count": 0,
            }

        # 4. Vérifier la signature PDF.
        with path.open("rb") as pdf_file:
            signature = pdf_file.read(5)

        if signature != b"%PDF-":
            return {
                "valid": False,
                "error": "Le contenu du fichier n'est pas un PDF.",
                "page_count": 0,
            }

        # 5. Essayer d'ouvrir le document.
        try:
            with pymupdf.open(str(path)) as document:

                if document.is_encrypted:
                    return {
                        "valid": False,
                        "error": "Le PDF est protégé par un mot de passe.",
                        "page_count": 0,
                    }

                page_count = document.page_count

                if page_count == 0:
                    return {
                        "valid": False,
                        "error": "Le PDF ne contient aucune page.",
                        "page_count": 0,
                    }

                return {
                    "valid": True,
                    "error": None,
                    "page_count": page_count,
                }

        except Exception as exc:
            return {
                "valid": False,
                "error": f"PDF corrompu ou illisible : {exc}",
                "page_count": 0,
            }
