from __future__ import annotations

from typing import Any

from slrresearch.agents.writing_agent import WritingAgent
from slrresearch.rag.embedding_provider import EmbeddingProvider
from slrresearch.repositories.writing_repository import WritingRepository
from slrresearch.schemas.download_eligibility import DownloadEligibilityResult
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing import (
    ValidationStatus,
    WritingResult,
    WritingWorkflowResult,
)


class WritingWorkflow:
    """
    Orchestre l'intégration du Writing Agent dans le pipeline SLR :
    Screening Agent -> Extraction Agent -> Writing Agent -> Quality Agent -> Final SLR Report.
    """

    def __init__(
        self,
        model: Any = None,
        provider: str = "demo",
        top_k: int = 5,
        embedding_provider: EmbeddingProvider | None = None,
        writing_agent: WritingAgent | None = None,
        repository: WritingRepository | None = None,
    ):
        if writing_agent is None and model is None:
            raise ValueError(
                "Un modèle LLM ou un WritingAgent configuré est obligatoire."
            )

        self.writing_agent = writing_agent or WritingAgent(
            model=model,
            provider=provider,
            top_k=top_k,
            embedding_provider=embedding_provider,
        )
        self.repository = repository

    @staticmethod
    def _resolve_paper_titles(
        paper_titles: dict[str, str] | None,
        download_result: DownloadEligibilityResult | None,
    ) -> dict[str, str]:
        resolved = dict(paper_titles or {})
        if download_result is not None:
            for paper in download_result.included_papers:
                if paper.id and paper.title and paper.id not in resolved:
                    resolved[paper.id] = paper.title
        return resolved

    @staticmethod
    def _compute_overall_status(
        results: list[WritingResult],
    ) -> ValidationStatus:
        statuses = {res.validation_status for res in results}
        if "invalid" in statuses:
            return "invalid"
        if statuses == {"insufficient_evidence"}:
            return "insufficient_evidence"
        if "partial" in statuses or "insufficient_evidence" in statuses:
            return "partial"
        return "valid"

    @staticmethod
    def _build_markdown_report(
        project_id: str,
        results: list[WritingResult],
    ) -> str:
        lines: list[str] = []
        title = (
            f"# SLR Synthesis Report ({project_id})"
            if project_id
            else "# SLR Synthesis Report"
        )
        lines.append(title)
        lines.append("")

        for res in results:
            lines.append(f"## {res.question_id}: {res.research_question}")
            lines.append("")
            lines.append(res.synthetic_answer)
            lines.append("")

            if res.similarities:
                lines.append("### Similarities across studies")
                for item in res.similarities:
                    lines.append(f"- {item}")
                lines.append("")

            if res.differences:
                lines.append("### Differences across studies")
                for item in res.differences:
                    lines.append(f"- {item}")
                lines.append("")

            if res.findings:
                lines.append("### Verified Findings & Evidence")
                for finding in res.findings:
                    src = finding.source
                    ref_parts = [src.paper_id]
                    if src.article_title:
                        ref_parts.append(src.article_title)
                    if src.section:
                        ref_parts.append(f"Section: {src.section}")
                    ref_parts.append(f"p. {src.page}")
                    ref = ", ".join(ref_parts)
                    lines.append(
                        f"- **{finding.statement}** ({ref}) — *\"{finding.evidence}\"*"
                    )
                lines.append("")

            lines.append(
                f"*Validation status: `{res.validation_status}` "
                f"(confidence: {res.confidence:.2f})*"
            )
            lines.append("")

        return "\n".join(lines).strip()

    def run(
        self,
        questions: list[ResearchQuestion],
        extraction_results: Any,
        project_id: str = "",
        paper_titles: dict[str, str] | None = None,
        download_result: DownloadEligibilityResult | None = None,
        save: bool = False,
    ) -> WritingWorkflowResult:
        """
        Exécute la rédaction structurée pour toutes les Research Questions
        à partir des résultats de l'Extraction Agent.
        """
        if not questions:
            raise ValueError(
                "Au moins une question de recherche est obligatoire pour la rédaction."
            )

        question_ids = [q.identifier for q in questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError(
                "Les identifiants des questions de recherche doivent être uniques."
            )

        resolved_titles = self._resolve_paper_titles(
            paper_titles=paper_titles,
            download_result=download_result,
        )

        results: list[WritingResult] = [
            self.writing_agent.run(
                research_question=question,
                extraction_results=extraction_results,
                paper_titles=resolved_titles,
            )
            for question in questions
        ]

        overall_status = self._compute_overall_status(results)
        report_markdown = self._build_markdown_report(
            project_id=project_id,
            results=results,
        )

        workflow_result = WritingWorkflowResult(
            project_id=project_id,
            results=results,
            report_markdown=report_markdown,
            overall_validation_status=overall_status,
            ready_for_quality_check=(overall_status != "invalid"),
        )

        if save and project_id.strip():
            repo = self.repository or WritingRepository()
            repo.save_result(project_id=project_id.strip(), result=workflow_result)

        return workflow_result
