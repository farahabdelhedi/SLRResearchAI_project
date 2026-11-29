
from pathlib import Path
import re

import httpx

from slrresearch.schemas.download_eligibility import PDFRetrievalResult


class PDFDownloader:
    """
    Télécharge les PDF Open Access et les sauvegarde localement.
    """

    def __init__(
        self,
        output_dir: str = "data/pdfs",
        timeout: int = 60,
    ):
        self.output_dir = Path(output_dir)
        self.timeout = timeout

    def download(
        self,
        retrieval: PDFRetrievalResult,
    ) -> PDFRetrievalResult:
        """
        Télécharge le PDF associé à un résultat de recherche.

        Si aucun PDF n'a été trouvé, aucun téléchargement n'est effectué.
        """

        if retrieval.status != "found" or not retrieval.pdf_url:
            return retrieval

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Créer un nom de fichier sûr à partir de paper_id.
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", retrieval.paper_id)
        file_path = self.output_dir / f"{safe_id}.pdf"

        try:
            with httpx.stream(
                "GET",
                retrieval.pdf_url,
                follow_redirects=True,
                timeout=self.timeout,
            ) as response:

                response.raise_for_status()

                with file_path.open("wb") as pdf_file:
                    first_chunk = True

                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue

                        # Vérifier la signature PDF dès le premier bloc.
                        if first_chunk:
                            first_chunk = False

                            if not chunk.startswith(b"%PDF-"):
                                raise ValueError(
                                    "Le fichier téléchargé n'est pas un PDF valide."
                                )

                        pdf_file.write(chunk)

            return retrieval.model_copy(
                update={"local_path": str(file_path)}
            )

        except ValueError as exc:
            file_path.unlink(missing_ok=True)

            return retrieval.model_copy(
                update={
                    "status": "invalid_pdf",
                    "local_path": None,
                    "error": str(exc),
                }
            )

        except (httpx.HTTPError, OSError) as exc:
            file_path.unlink(missing_ok=True)

            return retrieval.model_copy(
                update={
                    "status": "download_error",
                    "local_path": None,
                    "error": str(exc),
                }
            )
