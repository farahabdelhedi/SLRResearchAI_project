
from collections.abc import Callable

from slrresearch.core.react.contracts import PaperRecord

from slrresearch.schemas.screening import ScreeningResult
from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
    PDFRetrievalResult,
    PaperDownloadEligibilityResult,
)

from slrresearch.services.download_eligibility.pdf_source_resolver import (
    PDFSourceResolver,
)
from slrresearch.services.download_eligibility.pdf_downloader import (
    PDFDownloader,
)
from slrresearch.services.download_eligibility.pdf_validator import (
    PDFValidator,
)
from slrresearch.services.download_eligibility.pdf_text_extractor import (
    PDFTextExtractor,
)
from slrresearch.services.download_eligibility.full_text_eligibility_evaluator import (
    FullTextEligibilityEvaluator,
)


class DownloadEligibilityAgent:
    """
    Agent responsable du téléchargement des articles sélectionnés,
    de l'extraction de leur texte intégral et de l'évaluation
    de leur éligibilité selon les critères de la SLR.
    """

    def __init__(
        self,
        model,
        provider: str = "demo",
        output_dir: str = "data/pdfs",
        resolver=None,
        downloader=None,
        validator=None,
        extractor=None,
        evaluator=None,
    ):
        # Réutilisation des services existants.
        # L'injection de dépendances permet de les remplacer
        # facilement par des mocks pendant les tests.
        self.resolver = resolver or PDFSourceResolver()

        self.downloader = downloader or PDFDownloader(
            output_dir=output_dir
        )

        self.validator = validator or PDFValidator()

        self.extractor = extractor or PDFTextExtractor()

        self.evaluator = evaluator or FullTextEligibilityEvaluator(
            model=model,
            provider=provider,
        )

    def run(
        self,
        papers: list[PaperRecord] | ScreeningResult,
        inclusion_criteria: list[str],
        exclusion_criteria: list[str] | None = None,
        previous_result: DownloadEligibilityResult | None = None,
        progress_callback: (
            Callable[[DownloadEligibilityResult], None] | None
        ) = None,
    ) -> DownloadEligibilityResult:
        """
        Traite les articles sélectionnés lors du screening.

        Le résultat contient :
        - les résultats individuels de chaque article ;
        - les articles inclus ;
        - les articles exclus ;
        - les articles nécessitant une intervention humaine.
        """

        # Accepter directement le résultat du ScreeningAgent
        # ou une liste de PaperRecord.
        if isinstance(papers, ScreeningResult):
            paper_list = papers.selected_papers
        else:
            paper_list = papers

        # Validation des critères d'inclusion.
        if (
            not inclusion_criteria
            or any(
                not criterion.strip()
                for criterion in inclusion_criteria
            )
        ):
            raise ValueError(
                "Au moins un critère d'inclusion valide est obligatoire."
            )

        # Les critères d'exclusion sont facultatifs.
        exclusion_criteria = exclusion_criteria or []

        if any(
            not criterion.strip()
            for criterion in exclusion_criteria
        ):
            raise ValueError(
                "Les critères d'exclusion ne doivent pas être vides."
            )

        paper_ids = {paper.id for paper in paper_list}
        can_reuse_previous = (
            previous_result is not None
            and previous_result.evaluated_inclusion_criteria
            == inclusion_criteria
            and previous_result.evaluated_exclusion_criteria
            == exclusion_criteria
        )
        results_by_id = {
            result.paper_id: result
            for result in (
                previous_result.papers if can_reuse_previous else []
            )
            if result.paper_id in paper_ids
        }

        def build_result(
            current_paper_id: str | None,
        ) -> DownloadEligibilityResult:
            results = [
                results_by_id[paper.id]
                for paper in paper_list
                if paper.id in results_by_id
            ]
            included_papers = []
            excluded_papers = []
            human_review_queue = []

            for paper in paper_list:
                result = results_by_id.get(paper.id)
                if result is None:
                    continue
                if result.status in {
                    "download_failed",
                    "extraction_failed",
                    "human_review_required",
                }:
                    human_review_queue.append(paper.id)
                elif result.status == "completed":
                    decision = result.eligibility
                    if decision is None:
                        human_review_queue.append(paper.id)
                    elif decision.decision == "include":
                        included_papers.append(paper)
                    elif decision.decision == "exclude":
                        excluded_papers.append(paper.id)
                    else:
                        human_review_queue.append(paper.id)

            return DownloadEligibilityResult(
                papers=results,
                included_papers=included_papers,
                excluded_papers=excluded_papers,
                human_review_queue=human_review_queue,
                total_papers=len(paper_list),
                current_paper_id=current_paper_id,
                evaluated_inclusion_criteria=list(inclusion_criteria),
                evaluated_exclusion_criteria=list(exclusion_criteria),
            )

        def publish_progress(current_paper_id: str | None) -> None:
            if progress_callback is not None:
                progress_callback(build_result(current_paper_id))

        for paper in paper_list:
            if paper.id in results_by_id:
                continue

            publish_progress(paper.id)
            result = self._process_paper(
                paper=paper,
                inclusion_criteria=inclusion_criteria,
                exclusion_criteria=exclusion_criteria,
            )
            results_by_id[paper.id] = result
            publish_progress(None)

        return build_result(None)

    def _process_paper(
        self,
        paper: PaperRecord,
        inclusion_criteria: list[str],
        exclusion_criteria: list[str],
    ) -> PaperDownloadEligibilityResult:
        """
        Exécute les étapes de téléchargement, de validation,
        d'extraction et d'évaluation pour un seul article.
        """

        # --------------------------------------------------
        # 1. Recherche d'une source PDF
        # --------------------------------------------------
        try:
            retrieval = self.resolver.resolve(paper)

        except Exception as exc:
            retrieval = PDFRetrievalResult(
                paper_id=paper.id,
                status="not_found",
                error=f"PDF source resolution failed: {exc}",
            )

        if retrieval.status != "found":
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                status="download_failed",
                error=retrieval.error or "No PDF source found.",
            )

        # --------------------------------------------------
        # 2. Téléchargement du PDF
        # --------------------------------------------------
        try:
            retrieval = self.downloader.download(retrieval)

        except Exception as exc:
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                status="download_failed",
                error=f"PDF download failed: {exc}",
            )

        if retrieval.status != "found" or not retrieval.local_path:
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                status="download_failed",
                error=retrieval.error or "PDF download failed.",
            )

        # --------------------------------------------------
        # 3. Validation du fichier PDF
        # --------------------------------------------------
        try:
            validation = self.validator.validate(
                retrieval.local_path
            )

        except Exception as exc:
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                status="download_failed",
                error=f"PDF validation failed: {exc}",
            )

        if not validation.get("valid", False):
            validation_error = (
                validation.get("error")
                or "The downloaded PDF is invalid."
            )

            retrieval = retrieval.model_copy(
                update={
                    "status": "invalid_pdf",
                    "error": validation_error,
                }
            )

            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                status="download_failed",
                error=validation_error,
            )

        # --------------------------------------------------
        # 4. Extraction du texte intégral
        # --------------------------------------------------
        try:
            extraction = self.extractor.extract(
                paper_id=paper.id,
                file_path=retrieval.local_path,
            )

        except Exception as exc:
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                status="extraction_failed",
                error=f"Text extraction failed: {exc}",
            )

        if not extraction.full_text.strip():
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                extraction=extraction,
                status="extraction_failed",
                error=(
                    extraction.error
                    or "The extracted full text is empty."
                ),
            )

        # --------------------------------------------------
        # 5. Évaluation de l'éligibilité par le LLM
        # --------------------------------------------------
        try:
            eligibility = self.evaluator.evaluate(
                paper_id=paper.id,
                title=paper.title,
                full_text=extraction.full_text,
                inclusion_criteria=inclusion_criteria,
                exclusion_criteria=exclusion_criteria,
                pages=extraction.pages,
            )

        except Exception as exc:
            return PaperDownloadEligibilityResult(
                paper_id=paper.id,
                retrieval=retrieval,
                extraction=extraction,
                status="human_review_required",
                error=f"Eligibility evaluation failed: {exc}",
            )

        # --------------------------------------------------
        # 6. Détermination du statut final
        # --------------------------------------------------
        if (
            eligibility.decision == "uncertain"
            or eligibility.needs_human_review
        ):
            status = "human_review_required"
        else:
            status = "completed"

        return PaperDownloadEligibilityResult(
            paper_id=paper.id,
            retrieval=retrieval,
            extraction=extraction,
            eligibility=eligibility,
            status=status,
        )
