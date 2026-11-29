
from urllib.parse import urlparse

import httpx

from slrresearch.core.react.contracts import PaperRecord
from slrresearch.schemas.download_eligibility import PDFRetrievalResult


class PDFSourceResolver:
    """
    Recherche les PDF légalement accessibles d'un article.

    Sources :
    - OpenAlex
    - Semantic Scholar

    Vérifie également si l'URL semble correspondre à un PDF.
    """

    OPENALEX_API = "https://api.openalex.org/works"
    SEMANTIC_SCHOLAR_API = (
        "https://api.semanticscholar.org/graph/v1/paper"
    )

    def __init__(self, timeout: int = 20):
        self.timeout = timeout

    def resolve(self, paper: PaperRecord) -> PDFRetrievalResult:
        errors = []

        # 1. Recherche dans OpenAlex
        try:
            pdf_url = self._resolve_openalex(paper)

            if pdf_url:
                if self._is_pdf_candidate(pdf_url):
                    return PDFRetrievalResult(
                        paper_id=paper.id,
                        status="found",
                        pdf_url=pdf_url,
                    )

        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"OpenAlex : {exc}")

        # 2. Recherche dans Semantic Scholar
        try:
            pdf_url = self._resolve_semantic_scholar(paper)

            if pdf_url:
                if self._is_pdf_candidate(pdf_url):
                    return PDFRetrievalResult(
                        paper_id=paper.id,
                        status="found",
                        pdf_url=pdf_url,
                    )

        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"Semantic Scholar : {exc}")

        # 3. Aucun candidat PDF valide trouvé
        error_message = (
            "Aucun candidat PDF Open Access trouvé pour cet article."
        )

        if errors:
            error_message += " Détails : " + " | ".join(errors)

        return PDFRetrievalResult(
            paper_id=paper.id,
            status="not_found",
            error=error_message,
        )

    def _is_pdf_candidate(self, url: str) -> bool:
        """
        Vérifie les informations disponibles sur une URL
        sans télécharger entièrement le fichier.
        """

        extension = urlparse(url).path.lower()

        try:
            response = httpx.head(
                url,
                follow_redirects=True,
                timeout=self.timeout,
            )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).split(";")[0].strip().lower()

            # Le serveur annonce explicitement un PDF.
            if content_type == "application/pdf":
                return True

            # Le serveur annonce explicitement un autre format.
            if content_type in {
                "text/html",
                "application/xhtml+xml",
                "text/xml",
                "application/xml",
            }:
                return False

            # Le type MIME est inconnu : examiner l'extension.
            if extension.endswith(".pdf"):
                return True

            if extension.endswith((".html", ".htm", ".xml")):
                return False

            # URL ambiguë : on laisse le Downloader vérifier
            # le contenu réel du fichier.
            return True

        except httpx.HTTPError:
            # Certains serveurs ne supportent pas HEAD.
            # On évite de rejeter automatiquement une URL
            # qui pourrait être un PDF valide.
            if extension.endswith((".html", ".htm", ".xml")):
                return False

            return True

    def _resolve_openalex(self, paper: PaperRecord) -> str | None:
        """Recherche le PDF dans OpenAlex."""

        if paper.doi:
            identifier = f"https://doi.org/{paper.doi}"
        elif paper.source.lower() == "openalex" and paper.id.startswith("W"):
            identifier = paper.id
        else:
            return None

        response = httpx.get(
            f"{self.OPENALEX_API}/{identifier}",
            params={"select": "best_oa_location,locations"},
            timeout=self.timeout,
        )

        response.raise_for_status()
        data = response.json()

        best_location = data.get("best_oa_location") or {}
        pdf_url = best_location.get("pdf_url")

        if pdf_url:
            return pdf_url

        for location in data.get("locations") or []:
            pdf_url = location.get("pdf_url")

            if pdf_url:
                return pdf_url

        return None

    def _resolve_semantic_scholar(
        self,
        paper: PaperRecord,
    ) -> str | None:
        """Recherche le PDF dans Semantic Scholar."""

        if paper.doi:
            identifier = f"DOI:{paper.doi}"
        elif paper.source.lower() == "semantic_scholar":
            identifier = paper.id
        else:
            return None

        response = httpx.get(
            f"{self.SEMANTIC_SCHOLAR_API}/{identifier}",
            params={"fields": "openAccessPdf"},
            timeout=self.timeout,
        )

        response.raise_for_status()
        data = response.json()

        pdf_info = data.get("openAccessPdf") or {}

        return pdf_info.get("url") or None
