from dataclasses import dataclass
from time import monotonic
from typing import Literal

from pydantic import BaseModel, Field

from slrresearch.prompts.full_text_eligibility_prompts import (
    build_chunk_evidence_prompt,
    build_evidence_summary_decision_prompt,
    build_full_text_eligibility_prompt,
)
from slrresearch.schemas.download_eligibility import (
    FullTextEligibilityDecision,
    PDFPageText,
)
from slrresearch.services.structured_output import (
    invoke_structured_output,
    output_repair_policy,
)

_MAX_CHUNK_CHARS = 5_000
_MAX_ARTICLE_EVALUATION_SECONDS = 600
_MAX_EVIDENCE_PER_FINDING = 1


class _ChunkCriterionEvidence(BaseModel):
    criterion: str = Field(min_length=1)
    finding: Literal["supports", "contradicts", "not_discussed"]
    quote: str = Field(default="", max_length=320)
    page_number: int | None = None


class _ChunkEvidenceOutput(BaseModel):
    assessments: list[_ChunkCriterionEvidence] = Field(min_length=1)


@dataclass(frozen=True)
class _TextChunk:
    page_texts: list[tuple[int | None, str]]


class FullTextEligibilityEvaluator:
    """Évalue l'éligibilité plein texte avec une entrée bornée par appel LLM."""

    def __init__(self, model, provider: str = "demo"):
        self.model = model
        self.provider = provider

    def evaluate(
        self,
        paper_id: str,
        title: str,
        full_text: str,
        inclusion_criteria: list[str],
        exclusion_criteria: list[str],
        pages: list[PDFPageText] | None = None,
    ) -> FullTextEligibilityDecision:
        if not full_text or not full_text.strip():
            raise ValueError("Le texte intégral de l'article est vide.")
        if not inclusion_criteria:
            raise ValueError("Les critères d'inclusion sont obligatoires.")
        if any(not criterion.strip() for criterion in exclusion_criteria):
            raise ValueError(
                "Les critères d'exclusion ne doivent pas être vides."
            )

        criteria = inclusion_criteria + exclusion_criteria
        if len(criteria) != len(set(criteria)):
            raise ValueError(
                "Les critères d'inclusion et d'exclusion doivent être uniques."
            )

        page_texts = self._page_text_map(pages)
        validate_decision = self._build_decision_validator(
            paper_id=paper_id,
            full_text=full_text,
            page_texts=page_texts,
            inclusion_criteria=inclusion_criteria,
            exclusion_criteria=exclusion_criteria,
        )

        if len(full_text) <= _MAX_CHUNK_CHARS:
            prompt = build_full_text_eligibility_prompt(
                paper_id=paper_id,
                title=title,
                full_text=full_text,
                inclusion_criteria=inclusion_criteria,
                exclusion_criteria=exclusion_criteria,
            )
            return self._invoke_decision(prompt, validate_decision)

        return self._evaluate_in_chunks(
            paper_id=paper_id,
            title=title,
            full_text=full_text,
            pages=pages,
            inclusion_criteria=inclusion_criteria,
            exclusion_criteria=exclusion_criteria,
            validate_decision=validate_decision,
        )

    def _evaluate_in_chunks(
        self,
        *,
        paper_id: str,
        title: str,
        full_text: str,
        pages: list[PDFPageText] | None,
        inclusion_criteria: list[str],
        exclusion_criteria: list[str],
        validate_decision,
    ) -> FullTextEligibilityDecision:
        started = monotonic()
        criteria = inclusion_criteria + exclusion_criteria
        chunks = self._make_chunks(full_text, pages)
        findings: dict[str, dict[str, list[dict]]] = {
            criterion: {"supports": [], "contradicts": []}
            for criterion in criteria
        }

        for chunk in chunks:
            self._check_evaluation_deadline(started)
            prompt = build_chunk_evidence_prompt(
                paper_id=paper_id,
                title=title,
                page_texts=chunk.page_texts,
                inclusion_criteria=inclusion_criteria,
                exclusion_criteria=exclusion_criteria,
            )
            page_map = dict(chunk.page_texts)
            validate_chunk = self._build_chunk_validator(
                criteria=criteria,
                page_map=page_map,
            )

            with output_repair_policy(True):
                result = invoke_structured_output(
                    model=self.model,
                    messages=prompt,
                    output_schema=_ChunkEvidenceOutput,
                    provider=self.provider,
                    output_validator=validate_chunk,
                    repair_all_validation_errors=True,
                )

            for assessment in result.assessments:
                if assessment.finding == "not_discussed":
                    continue
                criterion_findings = findings[assessment.criterion][
                    assessment.finding
                ]
                evidence = {
                    "quote": assessment.quote,
                    "page_number": assessment.page_number,
                }
                if evidence not in criterion_findings:
                    criterion_findings.append(evidence)
                    criterion_findings[:] = criterion_findings[
                        :_MAX_EVIDENCE_PER_FINDING
                    ]

        self._check_evaluation_deadline(started)
        evidence_summary = [
            {
                "criterion": criterion,
                "supporting_evidence": findings[criterion]["supports"],
                "contradicting_evidence": findings[criterion][
                    "contradicts"
                ],
                "not_discussed_in_all_segments": not any(
                    findings[criterion].values()
                ),
            }
            for criterion in criteria
        ]
        prompt = build_evidence_summary_decision_prompt(
            paper_id=paper_id,
            title=title,
            inclusion_criteria=inclusion_criteria,
            exclusion_criteria=exclusion_criteria,
            evidence_summary=evidence_summary,
        )
        self._check_evaluation_deadline(started)
        return self._invoke_decision(prompt, validate_decision)

    def _invoke_decision(
        self,
        prompt: str,
        validator,
    ) -> FullTextEligibilityDecision:
        with output_repair_policy(True):
            return invoke_structured_output(
                model=self.model,
                messages=prompt,
                output_schema=FullTextEligibilityDecision,
                provider=self.provider,
                output_validator=validator,
                repair_all_validation_errors=True,
            )

    @staticmethod
    def _build_chunk_validator(criteria, page_map):
        expected = set(criteria)

        def validate(output: _ChunkEvidenceOutput) -> None:
            received = [item.criterion for item in output.assessments]
            if len(received) != len(set(received)):
                raise ValueError(
                    "Le segment contient plusieurs évaluations du même critère."
                )
            if set(received) != expected:
                raise ValueError(
                    "Les évaluations du segment ne correspondent pas aux "
                    "critères approuvés."
                )

            for item in output.assessments:
                if item.finding == "not_discussed":
                    if item.quote or item.page_number is not None:
                        raise ValueError(
                            "Un critère non discuté ne doit pas inclure de "
                            "citation ni de page."
                        )
                    continue

                if not item.quote.strip():
                    raise ValueError(
                        "Une preuve explicite doit inclure une citation."
                    )
                if item.page_number not in page_map:
                    raise ValueError(
                        "La citation référence une page absente du segment."
                    )
                if item.quote not in page_map[item.page_number]:
                    raise ValueError(
                        "La citation ne correspond pas exactement au texte "
                        "du segment."
                    )

        return validate

    @staticmethod
    def _build_decision_validator(
        *,
        paper_id: str,
        full_text: str,
        page_texts: dict[int, str],
        inclusion_criteria: list[str],
        exclusion_criteria: list[str],
    ):
        expected = set(inclusion_criteria + exclusion_criteria)

        def validate(decision: FullTextEligibilityDecision) -> None:
            if decision.paper_id != paper_id:
                raise ValueError(
                    "L'identifiant de l'article retourné par le LLM "
                    "ne correspond pas à l'article évalué."
                )

            assessments = decision.criterion_assessments
            received = [item.criterion for item in assessments]
            if len(received) != len(set(received)) or set(received) != expected:
                raise ValueError(
                    "Les évaluations retournées ne correspondent pas "
                    "exactement aux critères approuvés."
                )

            by_criterion = {item.criterion: item for item in assessments}
            for item in assessments:
                if item.status != "uncertain" and not item.evidence.strip():
                    raise ValueError(
                        "Une évaluation certaine doit fournir une preuve."
                    )
                if item.evidence and item.evidence not in full_text:
                    raise ValueError(
                        "Une citation d'éligibilité n'est pas présente "
                        "dans le texte intégral."
                    )
                if item.page_number is not None:
                    page_text = page_texts.get(item.page_number)
                    if page_text is None or item.evidence not in page_text:
                        raise ValueError(
                            "Le numéro de page ne correspond pas à la "
                            "citation fournie."
                        )

            if any(
                evidence not in full_text
                for evidence in decision.evidence
            ):
                raise ValueError(
                    "Une preuve globale n'est pas présente dans le texte."
                )

            if decision.decision == "include" and (
                any(
                    by_criterion[item].status != "satisfied"
                    for item in inclusion_criteria
                )
                or any(
                    by_criterion[item].status != "not_satisfied"
                    for item in exclusion_criteria
                )
            ):
                raise ValueError(
                    "La décision include contredit les évaluations des "
                    "critères."
                )

            if decision.decision == "exclude" and not (
                any(
                    by_criterion[item].status == "not_satisfied"
                    for item in inclusion_criteria
                )
                or any(
                    by_criterion[item].status == "satisfied"
                    for item in exclusion_criteria
                )
            ):
                raise ValueError(
                    "La décision exclude n'est pas justifiée par les "
                    "évaluations des critères."
                )

            if (
                decision.decision == "uncertain"
                and not decision.needs_human_review
            ):
                raise ValueError(
                    "Une décision uncertain doit demander une revue humaine."
                )

        return validate

    @staticmethod
    def _page_text_map(
        pages: list[PDFPageText] | None,
    ) -> dict[int, str]:
        if not pages:
            return {}
        return {
            page.page_number: page.text
            for page in pages
            if page.text.strip()
        }

    @classmethod
    def _make_chunks(
        cls,
        full_text: str,
        pages: list[PDFPageText] | None,
    ) -> list[_TextChunk]:
        page_sources = [
            (page.page_number, page.text)
            for page in pages or []
            if page.text.strip()
        ] or [(None, full_text)]

        chunks: list[_TextChunk] = []
        current: list[tuple[int | None, str]] = []
        current_size = 0

        for page_number, text in page_sources:
            for segment in cls._split_text(text):
                if current and current_size + len(segment) > _MAX_CHUNK_CHARS:
                    chunks.append(_TextChunk(page_texts=current))
                    current = []
                    current_size = 0
                current.append((page_number, segment))
                current_size += len(segment)

        if current:
            chunks.append(_TextChunk(page_texts=current))
        return chunks

    @staticmethod
    def _split_text(text: str) -> list[str]:
        segments = []
        start = 0

        while start < len(text):
            end = min(start + _MAX_CHUNK_CHARS, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start + (_MAX_CHUNK_CHARS // 2):
                    end = boundary

            segment = text[start:end].strip()
            if segment:
                segments.append(segment)
            start = end

        return segments

    @staticmethod
    def _check_evaluation_deadline(started: float) -> None:
        if monotonic() - started > _MAX_ARTICLE_EVALUATION_SECONDS:
            raise TimeoutError(
                "L'évaluation plein texte a dépassé la limite de "
                f"{_MAX_ARTICLE_EVALUATION_SECONDS} secondes pour cet article."
            )
