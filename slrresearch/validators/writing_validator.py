from __future__ import annotations

import re

from slrresearch.rag.lexical_retriever import tokenize
from slrresearch.schemas.writing import (
    WritingChunk,
    WritingFinding,
    WritingLLMOutput,
    WritingResult,
    WritingValidationResult,
)


class WritingValidator:
    """
    Contrôle la fiabilité scientifique de la synthèse générée :
    - adéquation à la Research Question ;
    - présence d'une preuve réelle pour chaque affirmation ;
    - exactitude de l'article, de la section et de la page ;
    - absence d'informations non supportées ;
    - conformité au schéma Pydantic.
    """

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.split()).strip()

    @staticmethod
    def _chunk_contains_evidence(chunk: WritingChunk, evidence: str) -> bool:
        norm_evidence = WritingValidator._normalize(evidence)
        if not norm_evidence:
            return False

        candidates = [
            WritingValidator._normalize(chunk.text),
            WritingValidator._normalize(chunk.evidence),
        ]
        return any(
            norm_evidence in candidate
            for candidate in candidates
            if candidate
        )

    @staticmethod
    def _answer_addresses_question(
        research_question: str,
        synthetic_answer: str,
        findings: list[WritingFinding],
        insufficient_information: bool,
    ) -> bool:
        if not synthetic_answer.strip():
            return False

        if insufficient_information:
            return True

        rq_tokens = set(tokenize(research_question))
        if not rq_tokens:
            return True

        combined_text = " ".join(
            [synthetic_answer] + [f.statement for f in findings]
        )
        answer_tokens = set(tokenize(combined_text))

        # Si au moins un mot-clé de la question ou une preuve validée existe,
        # la réponse est considérée dans le périmètre.
        if rq_tokens & answer_tokens:
            return True

        # Tolérance si les synonymes sont différents mais qu'il y a des findings
        # explicitement extraits pour cette question.
        return len(findings) > 0

    def _find_matching_chunk(
        self,
        finding: WritingFinding,
        chunks_by_id: dict[str, WritingChunk],
        chunks_by_paper: dict[str, list[WritingChunk]],
    ) -> tuple[WritingChunk | None, str | None]:
        """
        Retrouve le chunk correspondant à la source du finding
        ou retourne une erreur explicite.
        """
        source = finding.source

        if source.chunk_id:
            chunk = chunks_by_id.get(source.chunk_id)
            if chunk is None:
                return (
                    None,
                    f"chunk_id introuvable dans les chunks récupérés : '{source.chunk_id}'.",
                )
            return chunk, None

        paper_chunks = chunks_by_paper.get(source.paper_id, [])
        if not paper_chunks:
            return (
                None,
                f"Article cité introuvable dans les chunks récupérés : '{source.paper_id}'.",
            )

        for candidate in paper_chunks:
            if (
                candidate.page == source.page
                and self._chunk_contains_evidence(candidate, finding.evidence)
            ):
                return candidate, None

        for candidate in paper_chunks:
            if self._chunk_contains_evidence(candidate, finding.evidence):
                return candidate, None

        return paper_chunks[0], None

    def validate(
        self,
        research_question: str,
        llm_output: WritingLLMOutput | dict,
        retrieved_chunks: list[WritingChunk],
    ) -> WritingValidationResult:
        """Valide la sortie du LLM par rapport aux chunks récupérés."""
        try:
            parsed = (
                llm_output
                if isinstance(llm_output, WritingLLMOutput)
                else WritingLLMOutput.model_validate(llm_output)
            )
        except Exception as error:
            return WritingValidationResult(
                is_valid=False,
                status="invalid",
                confidence=0.0,
                issues=[f"Sortie non conforme au schéma WritingLLMOutput : {error}"],
                verified_findings_count=0,
                total_findings_count=0,
            )

        issues: list[str] = []

        # Cas sans aucun chunk récupéré
        if not retrieved_chunks:
            if parsed.findings:
                issues.append(
                    "Des affirmations ont été générées alors qu'aucun chunk n'a été récupéré."
                )
            if not parsed.insufficient_information:
                issues.append(
                    "Le modèle doit signaler insufficient_information=true lorsqu'aucun chunk n'est disponible."
                )
            if parsed.similarities or parsed.differences:
                issues.append(
                    "Des similitudes ou différences ont été ajoutées sans aucun chunk source."
                )

            if issues:
                return WritingValidationResult(
                    is_valid=False,
                    status="invalid",
                    confidence=0.0,
                    issues=issues,
                    verified_findings_count=0,
                    total_findings_count=len(parsed.findings),
                )

            return WritingValidationResult(
                is_valid=True,
                status="insufficient_evidence",
                confidence=0.0,
                issues=[],
                verified_findings_count=0,
                total_findings_count=0,
            )

        # Vérifier que la réponse adresse bien la Research Question
        if not self._answer_addresses_question(
            research_question=research_question,
            synthetic_answer=parsed.synthetic_answer,
            findings=parsed.findings,
            insufficient_information=parsed.insufficient_information,
        ):
            issues.append(
                "La réponse synthétique ne semble pas répondre à la Research Question."
            )

        if not parsed.insufficient_information and not parsed.findings:
            issues.append(
                "Aucune affirmation appuyée par une preuve (findings) n'a été fournie."
            )

        chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
        chunks_by_paper: dict[str, list[WritingChunk]] = {}
        for chunk in retrieved_chunks:
            chunks_by_paper.setdefault(chunk.paper_id, []).append(chunk)

        verified_count = 0

        for idx, finding in enumerate(parsed.findings, start=1):
            finding_issues: list[str] = []
            source = finding.source

            if source.paper_id not in chunks_by_paper:
                finding_issues.append(
                    f"Finding #{idx} : paper_id '{source.paper_id}' absent des données récupérées."
                )

            matched_chunk, lookup_error = self._find_matching_chunk(
                finding=finding,
                chunks_by_id=chunks_by_id,
                chunks_by_paper=chunks_by_paper,
            )

            if lookup_error is not None:
                finding_issues.append(f"Finding #{idx} : {lookup_error}")

            if matched_chunk is not None:
                # 1. Vérifier que l'article correspond
                if source.paper_id != matched_chunk.paper_id:
                    finding_issues.append(
                        f"Finding #{idx} : article cité incorrect ('{source.paper_id}' "
                        f"au lieu de '{matched_chunk.paper_id}')."
                    )

                if source.article_title.strip() and matched_chunk.article_title.strip():
                    if (
                        self._normalize(source.article_title).casefold()
                        != self._normalize(matched_chunk.article_title).casefold()
                    ):
                        finding_issues.append(
                            f"Finding #{idx} : titre d'article incorrect "
                            f"('{source.article_title}' vs '{matched_chunk.article_title}')."
                        )

                # 2. Vérifier la page source
                if source.page != matched_chunk.page:
                    finding_issues.append(
                        f"Finding #{idx} : page source incorrecte "
                        f"(page {source.page} au lieu de {matched_chunk.page})."
                    )

                # 3. Vérifier la section source
                if source.section.strip():
                    if not matched_chunk.section.strip():
                        finding_issues.append(
                            f"Finding #{idx} : section '{source.section}' non présente dans la source."
                        )
                    elif (
                        self._normalize(source.section).casefold()
                        != self._normalize(matched_chunk.section).casefold()
                    ):
                        finding_issues.append(
                            f"Finding #{idx} : section source incorrecte "
                            f"('{source.section}' au lieu de '{matched_chunk.section}')."
                        )

                # 4. Vérifier que la preuve textuelle existe réellement dans le chunk
                if not self._chunk_contains_evidence(matched_chunk, finding.evidence):
                    finding_issues.append(
                        f"Finding #{idx} : preuve textuelle introuvable dans le chunk "
                        f"'{matched_chunk.chunk_id}'."
                    )

            if finding_issues:
                issues.extend(finding_issues)
            else:
                verified_count += 1

        # Vérifier qu'aucun article inventé n'est mentionné dans le texte (ex: article_999)
        known_papers = set(chunks_by_paper.keys())
        mentioned_article_ids = set(
            re.findall(r"\b(?:article|paper)[_-][A-Za-z0-9_-]+\b", parsed.synthetic_answer)
        )
        unknown_mentions = {
            pid for pid in mentioned_article_ids if pid not in known_papers
        }
        if unknown_mentions:
            issues.append(
                f"Références à des articles absents des chunks récupérés : {sorted(unknown_mentions)}."
            )

        total_findings = len(parsed.findings)

        if issues:
            ratio = (verified_count / total_findings) if total_findings > 0 else 0.0
            return WritingValidationResult(
                is_valid=False,
                status="invalid",
                confidence=round(min(parsed.confidence, ratio), 4),
                issues=issues,
                verified_findings_count=verified_count,
                total_findings_count=total_findings,
            )

        if parsed.insufficient_information and verified_count == 0:
            return WritingValidationResult(
                is_valid=True,
                status="insufficient_evidence",
                confidence=round(min(parsed.confidence, 0.3), 4),
                issues=[],
                verified_findings_count=0,
                total_findings_count=0,
            )

        if parsed.insufficient_information and verified_count > 0:
            return WritingValidationResult(
                is_valid=True,
                status="partial",
                confidence=round(min(parsed.confidence, 0.7), 4),
                issues=[],
                verified_findings_count=verified_count,
                total_findings_count=total_findings,
            )

        return WritingValidationResult(
            is_valid=True,
            status="valid",
            confidence=round(parsed.confidence, 4),
            issues=[],
            verified_findings_count=verified_count,
            total_findings_count=total_findings,
        )

    def validate_result(self, result: WritingResult) -> WritingValidationResult:
        """Re-valide un WritingResult complet contre ses chunks récupérés."""
        llm_output = WritingLLMOutput(
            synthetic_answer=result.synthetic_answer,
            insufficient_information=result.insufficient_information,
            similarities=result.similarities,
            differences=result.differences,
            findings=result.findings,
            confidence=result.confidence,
        )
        return self.validate(
            research_question=result.research_question,
            llm_output=llm_output,
            retrieved_chunks=result.retrieved_chunks,
        )
