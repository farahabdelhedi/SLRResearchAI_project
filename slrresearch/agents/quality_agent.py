import json
import re
from collections.abc import Callable, Sequence

from langchain_core.messages import HumanMessage, SystemMessage

from slrresearch.schemas.quality import (
    Claim,
    RepairTarget,
    QualityEvidenceReference,
    QualityEvaluationRecord,
    QualityJudgeDecision,
    QualityFinding,
    QualityRepairResult,
    QualityReport,
)
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
)
from slrresearch.services.structured_output import (
    invoke_structured_output,
    output_repair_policy,
)


QualityRepairer = Callable[
    [
        RepairTarget,
        WritingExecutionResult,
        list[dict],
        QualityReport,
    ],
    QualityRepairResult,
]


_WORD_PATTERN = re.compile(r"[a-zA-ZÀ-ÿ0-9]{2,}")
_CITATION_PATTERN = re.compile(r"\[\[([^\[\]]+)\]\]")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "because", "been",
    "being", "but", "can", "could", "does", "during", "each",
    "for", "from", "had", "has", "have", "into", "its", "may",
    "more", "most", "not", "our", "out", "over", "same", "should",
    "such", "than", "that", "the", "their", "then", "there", "these",
    "they", "this", "those", "through", "under", "was", "were", "what",
    "when", "where", "which", "while", "with", "would", "les", "des",
    "une", "dans", "pour", "par", "sur", "avec", "est", "sont", "qui",
    "que", "aux", "leur", "leurs", "mais", "plus", "comme", "cette",
    "ces", "son", "ses", "pas", "ont", "été", "être",
}


class QualityAgent:
    """Assess writing outputs against approved questions and source evidence."""

    def __init__(self, model, provider: str = "demo"):
        self.model = model
        self.provider = provider

    @staticmethod
    def _question_data(
        questions: Sequence[ResearchQuestion],
    ) -> dict[str, ResearchQuestion]:
        question_map = {}
        for question in questions:
            if not isinstance(question, ResearchQuestion):
                raise TypeError(
                    "Les questions doivent être des ResearchQuestion validées."
                )
            if question.identifier in question_map:
                raise ValueError(
                    f"Research Question dupliquée : {question.identifier}"
                )
            question_map[question.identifier] = question
        return question_map

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {
            token
            for token in _WORD_PATTERN.findall(text.casefold())
            if token not in _STOP_WORDS
        }

    @classmethod
    def _split_statements(cls, content: str) -> list[tuple[str, list[str]]]:
        statements = []
        for raw_statement in _SENTENCE_BOUNDARY.split(content):
            if raw_statement.lstrip().startswith("#"):
                continue

            citations = [
                citation.strip()
                for citation in _CITATION_PATTERN.findall(raw_statement)
                if citation.strip()
            ]
            statement = _CITATION_PATTERN.sub("", raw_statement)
            statement = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s*", "", statement)
            statement = " ".join(statement.split()).strip()
            statement = re.sub(r"\s+([,.;:!?])", r"\1", statement)

            if statement:
                statements.append((statement, list(dict.fromkeys(citations))))

        return statements

    @classmethod
    def _claim_question_id(
        cls,
        statement: str,
        question_ids: list[str],
        question_map: dict[str, ResearchQuestion],
    ) -> str | None:
        if len(question_ids) == 1:
            return question_ids[0]

        statement_tokens = cls._tokens(statement)
        if not statement_tokens:
            return None

        scored_questions = [
            (
                len(statement_tokens & cls._tokens(question_map[rq_id].question)),
                rq_id,
            )
            for rq_id in question_ids
            if rq_id in question_map
        ]
        if not scored_questions:
            return None

        max_score = max(score for score, _ in scored_questions)
        best_ids = [
            rq_id for score, rq_id in scored_questions
            if score == max_score and score > 0
        ]
        return best_ids[0] if len(best_ids) == 1 else None

    @classmethod
    def parse_claims(
        cls,
        report: WritingExecutionResult,
        questions: Sequence[ResearchQuestion],
    ) -> list[Claim]:
        """Extract cited statements from WritingExecutionResult sections."""
        if not isinstance(report, WritingExecutionResult):
            raise TypeError("report doit être un WritingExecutionResult.")

        question_map = cls._question_data(questions)
        steps_by_id = {step.id: step for step in report.plan.steps}
        claims = []
        seen_claim_ids = set()

        for section in report.sections:
            step = steps_by_id.get(section.step_id)
            if step is None:
                raise ValueError(
                    f"La section {section.step_id} n'existe pas dans le plan."
                )

            statements = cls._split_statements(section.content)
            for index, (text, inline_evidence_ids) in enumerate(
                statements,
                start=1,
            ):
                claim_id = f"{section.step_id}:C{index}"
                if claim_id in seen_claim_ids:
                    raise ValueError(
                        f"Identifiant d'affirmation dupliqué : {claim_id}"
                    )
                seen_claim_ids.add(claim_id)

                evidence_ids = inline_evidence_ids
                if not evidence_ids and len(statements) == 1:
                    evidence_ids = list(section.citations)

                approved_step_questions = [
                    question_id
                    for question_id in step.question_ids
                    if question_id in question_map
                ]
                claims.append(
                    Claim(
                        id=claim_id,
                        text=text,
                        evidence_ids=evidence_ids,
                        rq_id=cls._claim_question_id(
                            text,
                            approved_step_questions,
                            question_map,
                        ),
                        step_id=section.step_id,
                    )
                )

        return claims

    @classmethod
    def _measure_rq_coverage(
        cls,
        report: WritingExecutionResult,
        questions: Sequence[ResearchQuestion],
    ) -> tuple[float, list[str], list[str]]:
        question_map = cls._question_data(questions)
        required_ids = list(question_map)
        if not required_ids:
            return 0.0, [], []

        steps_by_id = {step.id: step for step in report.plan.steps}
        covered_ids = set()
        for section in report.sections:
            if section.status != "success" or not section.content.strip():
                continue

            step = steps_by_id.get(section.step_id)
            if step is None:
                continue

            content_tokens = cls._tokens(section.content)
            for question_id in step.question_ids:
                question = question_map.get(question_id)
                if (
                    question is not None
                    and content_tokens & cls._tokens(question.question)
                ):
                    covered_ids.add(question_id)

        covered = [
            question_id
            for question_id in required_ids
            if question_id in covered_ids
        ]
        missing = [
            question_id
            for question_id in required_ids
            if question_id not in covered_ids
        ]
        return len(covered) / len(required_ids), covered, missing

    @classmethod
    def calculate_rq_coverage(
        cls,
        report: WritingExecutionResult,
        questions: Sequence[ResearchQuestion],
    ) -> float:
        """Return content-grounded RQ coverage, or zero when no RQs are given."""
        return cls._measure_rq_coverage(report, questions)[0]

    @staticmethod
    def _index_evidence(
        evidence_catalog: Sequence[dict],
    ) -> dict[str, dict]:
        evidence_by_id = {}
        for item in evidence_catalog:
            if not isinstance(item, dict):
                raise TypeError("Chaque preuve du catalogue doit être un objet.")
            evidence_id = item.get("id")
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ValueError(
                    "Chaque preuve du catalogue doit posséder un ID valide."
                )
            if evidence_id in evidence_by_id:
                raise ValueError(
                    f"ID de preuve dupliqué dans le catalogue : {evidence_id}"
                )
            evidence_by_id[evidence_id] = item
        return evidence_by_id

    @classmethod
    def _has_lexical_support(cls, claim_text: str, source_text: str) -> bool:
        claim_tokens = cls._tokens(claim_text)
        if not claim_tokens:
            return False
        shared_tokens = claim_tokens & cls._tokens(source_text)
        required_matches = min(2, len(claim_tokens))
        return (
            len(shared_tokens) >= required_matches
            and len(shared_tokens) / len(claim_tokens) >= 0.2
        )

    @classmethod
    def check_claim_grounding(
        cls,
        claims: Sequence[Claim],
        evidence_catalog: Sequence[dict],
    ) -> list[QualityFinding]:
        """Check evidence identity and lexical overlap for each claim.

        Lexical overlap is only a conservative screening heuristic; it cannot
        establish entailment, causality, or scientific correctness.
        """
        evidence_by_id = cls._index_evidence(evidence_catalog)
        findings = []

        for claim in claims:
            unknown_ids = [
                evidence_id
                for evidence_id in claim.evidence_ids
                if evidence_id not in evidence_by_id
            ]
            if unknown_ids:
                findings.append(
                    QualityFinding(
                        claim_id=claim.id,
                        rq_id=claim.rq_id,
                        finding_type="unknown_evidence",
                        support_status="unsupported",
                        evidence_ids=unknown_ids,
                        explanation=(
                            "La claim référence des IDs absents du catalogue "
                            "de preuves."
                        ),
                        recommendation=(
                            "Relancer le retrieval ou supprimer les citations "
                            "inconnues après vérification."
                        ),
                        repair_target="rag",
                    )
                )

            known_ids = [
                evidence_id
                for evidence_id in claim.evidence_ids
                if evidence_id in evidence_by_id
            ]
            if not known_ids:
                if not unknown_ids:
                    findings.append(
                        QualityFinding(
                            claim_id=claim.id,
                            rq_id=claim.rq_id,
                            finding_type="missing_evidence",
                            support_status="unsupported",
                            explanation=(
                                "Aucune preuve n'est associée à cette claim."
                            ),
                            recommendation=(
                                "Associer une preuve récupérée ou reformuler "
                                "la claim comme non établie."
                            ),
                            repair_target="rag",
                        )
                    )
                continue

            supporting_ids = []
            unsupported_ids = []
            for evidence_id in known_ids:
                source_text = evidence_by_id[evidence_id].get("text", "")
                if (
                    isinstance(source_text, str)
                    and source_text.strip()
                    and cls._has_lexical_support(claim.text, source_text)
                ):
                    supporting_ids.append(evidence_id)
                else:
                    unsupported_ids.append(evidence_id)

            if supporting_ids:
                findings.append(
                    QualityFinding(
                        claim_id=claim.id,
                        rq_id=claim.rq_id,
                        finding_type="claim_grounding",
                        support_status="supported",
                        evidence_ids=supporting_ids,
                        explanation=(
                            "Les passages cités présentent un recouvrement "
                            "lexical suffisant avec la claim. Ce contrôle ne "
                            "prouve pas une relation d'implication."
                        ),
                    )
                )
            if unsupported_ids:
                findings.append(
                    QualityFinding(
                        claim_id=claim.id,
                        rq_id=claim.rq_id,
                        finding_type="unsupported_claim",
                        support_status="unsupported",
                        evidence_ids=unsupported_ids,
                        explanation=(
                            "Les passages cités ne contiennent pas assez "
                            "d'éléments lexicaux communs pour étayer la claim."
                        ),
                        recommendation=(
                            "Vérifier la citation et récupérer des passages "
                            "plus directement liés à la claim."
                        ),
                        repair_target="rag",
                    )
                )

        return findings

    @classmethod
    def build_evidence_traceability(
        cls,
        evidence_catalog: Sequence[dict],
        evidence_ids: set[str] | None = None,
    ) -> list[QualityEvidenceReference]:
        """Keep cited source passages and canonical retrieval metadata."""
        evidence_by_id = cls._index_evidence(evidence_catalog)
        references = []
        for evidence_id, item in evidence_by_id.items():
            if evidence_ids is not None and evidence_id not in evidence_ids:
                continue
            references.append(
                QualityEvidenceReference(
                    evidence_id=evidence_id,
                    paper_id=item.get("paper_id", ""),
                    chunk_id=item.get("chunk_id", ""),
                    page=item.get("page", 0),
                    text=item.get("text", ""),
                    provenance=item.get("provenance", []),
                )
            )
        return references

    def build_llm_judge(
        self,
        report: WritingExecutionResult,
        claims: Sequence[Claim],
        deterministic_findings: Sequence[QualityFinding],
        evidence_catalog: Sequence[dict],
        questions: Sequence[ResearchQuestion],
        objective: str,
        rq_coverage: float,
        facet_coverage: float | None = None,
    ) -> QualityJudgeDecision:
        """Ask the injected LLM for a schema-validated quality judgment."""
        referenced_ids = {
            evidence_id
            for claim in claims
            for evidence_id in claim.evidence_ids
        } | {
            evidence_id
            for section in report.sections
            for evidence_id in section.citations
        }
        evidence_by_id = self._index_evidence(evidence_catalog)
        prompt_data = {
            "objective": objective,
            "approved_questions": [
                {
                    "identifier": question.identifier,
                    "question": question.question,
                }
                for question in questions
            ],
            "writing_summary": {
                "status": report.status,
                "plan_metrics": {
                    "valid": report.plan_metrics.valid,
                    "errors": report.plan_metrics.errors,
                },
                "section_count": len(report.sections),
            },
            "claims": [
                claim.model_dump(mode="json") for claim in claims
            ],
            "deterministic_findings": [
                finding.model_dump(mode="json")
                for finding in deterministic_findings
            ],
            "cited_evidence": [
                {
                    key: evidence.get(key)
                    for key in ("id", "paper_id", "chunk_id", "page", "text")
                }
                for evidence_id, evidence in evidence_by_id.items()
                if evidence_id in referenced_ids
            ],
            "rq_coverage": rq_coverage,
            "facet_coverage": facet_coverage,
        }
        messages = [
            SystemMessage(
                content=(
                    "Tu es un juge qualité scientifique pour une revue "
                    "systématique. Évalue le rapport uniquement à partir "
                    "des Research Questions approuvées, des preuves citées "
                    "et des contrôles déterministes."
                )
            ),
            HumanMessage(
                content=f"""
Évalue la qualité scientifique du résultat d'écriture fourni.

DONNÉES À ÉVALUER :
{json.dumps(prompt_data, ensure_ascii=False, separators=(",", ":"))}

RÈGLES :
- N'invente aucune preuve, citation, affirmation ou Research Question.
- Un ID de preuve doit apparaître exactement dans le catalogue.
- Ne transforme jamais un finding déterministe "unsupported" en
  "supported", en particulier pour un ID inconnu ou une preuve absente.
- Le recouvrement lexical n'est qu'un signal, pas une preuve d'implication.
- Distingue les problèmes de grounding des problèmes de rédaction.
- Route un problème d'évidence vers "rag" et un problème de formulation
  vers "writing".
- Retourne uniquement un objet JSON valide conforme au schéma demandé.
- verdict doit être ACCEPT, REVISE ou ESCALATE.
- quality_score doit être un nombre entre 0 et 1.
- feedback doit être une chaîne non vide.
"""
            ),
        ]
        with output_repair_policy(True):
            decision = invoke_structured_output(
                model=self.model,
                messages=messages,
                output_schema=QualityJudgeDecision,
                provider=self.provider,
            )

        known_claim_ids = {claim.id for claim in claims}
        known_evidence_ids = set(
            self._index_evidence(evidence_catalog)
        )
        known_question_ids = {question.identifier for question in questions}
        for finding in decision.findings:
            if (
                finding.claim_id is not None
                and finding.claim_id not in known_claim_ids
            ):
                raise ValueError(
                    "Le juge a retourné un claim_id inconnu : "
                    f"{finding.claim_id}"
                )
            if (
                finding.rq_id is not None
                and finding.rq_id not in known_question_ids
            ):
                raise ValueError(
                    "Le juge a retourné un rq_id inconnu : "
                    f"{finding.rq_id}"
                )
            unknown_ids = (
                set(finding.evidence_ids) - known_evidence_ids
            )
            if unknown_ids:
                raise ValueError(
                    "Le juge a retourné des IDs de preuves inconnus : "
                    f"{sorted(unknown_ids)}"
                )

        return decision

    @classmethod
    def _measure_facet_coverage(
        cls,
        report: WritingExecutionResult,
        available_facets_by_question: dict[str, set[str]] | None,
    ) -> tuple[float | None, list[QualityFinding]]:
        if not available_facets_by_question:
            return None, []

        steps_by_id = {step.id: step for step in report.plan.steps}
        required_pairs = set()
        for step in report.plan.steps:
            for question_id in step.question_ids:
                available = available_facets_by_question.get(
                    question_id,
                    set(),
                )
                required_pairs.update(
                    (question_id, facet_id)
                    for facet_id in step.required_facets
                    if facet_id in available
                )

        if not required_pairs:
            return None, []

        covered_pairs = set()
        sections_by_step = {
            section.step_id: section for section in report.sections
        }
        for step_id, section in sections_by_step.items():
            if section.status != "success":
                continue
            step = steps_by_id.get(step_id)
            if step is None:
                continue
            for question_id in step.question_ids:
                covered_pairs.update(
                    (question_id, facet_id)
                    for facet_id in section.covered_facets
                    if (question_id, facet_id) in required_pairs
                )

        missing_pairs = required_pairs - covered_pairs
        findings = []
        for question_id, facet_id in sorted(missing_pairs):
            section = next(
                (
                    candidate
                    for candidate in report.sections
                    if candidate.step_id in steps_by_id
                    and question_id
                    in steps_by_id[candidate.step_id].question_ids
                    and facet_id
                    in steps_by_id[candidate.step_id].required_facets
                ),
                None,
            )
            target = (
                "rag"
                if section is not None
                and section.status == "insufficient_evidence"
                else "writing"
            )
            findings.append(
                QualityFinding(
                    rq_id=question_id,
                    finding_type="facet_coverage",
                    support_status="unsupported",
                    explanation=(
                        f"La facette obligatoire {facet_id} n'est pas "
                        "marquée comme couverte."
                    ),
                    recommendation=(
                        "Récupérer des preuves pertinentes."
                        if target == "rag"
                        else "Compléter la section avec les preuves disponibles."
                    ),
                    repair_target=target,
                )
            )

        return len(covered_pairs) / len(required_pairs), findings

    @staticmethod
    def _combine_findings(
        deterministic_findings: Sequence[QualityFinding],
        judge_findings: Sequence[QualityFinding],
    ) -> list[QualityFinding]:
        findings = list(deterministic_findings)
        deterministic_unsupported_claims = {
            finding.claim_id
            for finding in deterministic_findings
            if finding.claim_id is not None
            and finding.support_status == "unsupported"
        }
        seen = {
            (
                finding.claim_id,
                finding.rq_id,
                finding.finding_type,
                finding.support_status,
                tuple(finding.evidence_ids),
            )
            for finding in findings
        }

        for finding in judge_findings:
            if (
                finding.claim_id in deterministic_unsupported_claims
                and finding.support_status == "supported"
            ):
                continue
            key = (
                finding.claim_id,
                finding.rq_id,
                finding.finding_type,
                finding.support_status,
                tuple(finding.evidence_ids),
            )
            if key not in seen:
                findings.append(finding)
                seen.add(key)

        return findings

    @staticmethod
    def choose_repair_target(
        findings: Sequence[QualityFinding],
    ) -> RepairTarget | None:
        """Prefer evidence repair when any unsupported finding needs RAG."""
        unsupported = [
            finding
            for finding in findings
            if finding.support_status == "unsupported"
        ]
        if any(finding.repair_target == "rag" for finding in unsupported):
            return "rag"
        if any(finding.repair_target == "writing" for finding in unsupported):
            return "writing"
        if unsupported:
            return "writing"
        return None

    @classmethod
    def _section_citation_findings(
        cls,
        report: WritingExecutionResult,
        claims: Sequence[Claim],
        evidence_catalog: Sequence[dict],
    ) -> list[QualityFinding]:
        evidence_by_id = cls._index_evidence(evidence_catalog)
        claim_evidence_ids = {
            evidence_id
            for claim in claims
            for evidence_id in claim.evidence_ids
        }
        findings = []
        steps_by_id = {step.id: step for step in report.plan.steps}
        for section in report.sections:
            unknown_ids = [
                evidence_id
                for evidence_id in section.citations
                if evidence_id not in evidence_by_id
                and evidence_id not in claim_evidence_ids
            ]
            if not unknown_ids:
                continue
            step = steps_by_id.get(section.step_id)
            rq_id = (
                step.question_ids[0]
                if step is not None and len(step.question_ids) == 1
                else None
            )
            findings.append(
                QualityFinding(
                    rq_id=rq_id,
                    finding_type="unknown_evidence",
                    support_status="unsupported",
                    evidence_ids=unknown_ids,
                    explanation=(
                        "La section référence des IDs absents du catalogue "
                        "de preuves."
                    ),
                    recommendation=(
                        "Vérifier ces citations ou relancer le retrieval."
                    ),
                    repair_target="rag",
                )
            )
        return findings

    def evaluate(
        self,
        report: WritingExecutionResult,
        evidence_catalog: Sequence[dict],
        questions: Sequence[ResearchQuestion],
        objective: str = "",
        project_id: str | None = None,
        available_facets_by_question: dict[str, set[str]] | None = None,
    ) -> QualityReport:
        """Run deterministic controls, then request the structured LLM judgment."""
        if not isinstance(report, WritingExecutionResult):
            raise TypeError("report doit être un WritingExecutionResult.")

        question_map = self._question_data(questions)
        claims = self.parse_claims(report, questions)
        rq_coverage, covered_ids, missing_ids = self._measure_rq_coverage(
            report,
            questions,
        )
        findings = self.check_claim_grounding(claims, evidence_catalog)
        findings.extend(
            self._section_citation_findings(
                report,
                claims,
                evidence_catalog,
            )
        )

        for question_id in missing_ids:
            findings.append(
                QualityFinding(
                    rq_id=question_id,
                    finding_type="rq_coverage",
                    support_status="unsupported",
                    explanation=(
                        "Aucune section réussie ne contient de texte "
                        "suffisamment associé à cette Research Question."
                    ),
                    recommendation=(
                        "Compléter la section correspondante en répondant "
                        "explicitement à la question approuvée."
                    ),
                    repair_target="writing",
                )
            )

        if not question_map:
            findings.append(
                QualityFinding(
                    finding_type="rq_coverage",
                    support_status="unsupported",
                    explanation=(
                        "Aucune Research Question approuvée n'a été fournie "
                        "pour contrôler la couverture."
                    ),
                    recommendation=(
                        "Fournir les Research Questions approuvées avant "
                        "l'évaluation qualité."
                    ),
                    repair_target="writing",
                )
            )

        if not claims:
            findings.append(
                QualityFinding(
                    finding_type="writing_quality",
                    support_status="unsupported",
                    explanation=(
                        "Aucune affirmation exploitable n'a été extraite "
                        "des sections du rapport."
                    ),
                    recommendation=(
                        "Produire des sections rédigées et vérifiables."
                    ),
                    repair_target="writing",
                )
            )

        if report.status != "completed":
            findings.append(
                QualityFinding(
                    finding_type="execution",
                    support_status="unsupported",
                    explanation=(
                        "Le WritingAgent n'a pas terminé son exécution "
                        f"(statut : {report.status})."
                    ),
                    recommendation=(
                        "Compléter ou reprendre l'exécution de la rédaction."
                    ),
                    repair_target="writing",
                )
            )

        successful_step_ids = {
            section.step_id
            for section in report.sections
            if section.status == "success"
        }
        missing_step_ids = {
            step.id
            for step in report.plan.steps
            if step.id not in successful_step_ids
        }
        if missing_step_ids:
            findings.append(
                QualityFinding(
                    finding_type="execution",
                    support_status="unsupported",
                    explanation=(
                        "Certaines étapes prévues ne possèdent pas de "
                        "section réussie : "
                        f"{', '.join(sorted(missing_step_ids))}."
                    ),
                    recommendation=(
                        "Compléter les étapes manquantes avant validation."
                    ),
                    repair_target="writing",
                )
            )

        if not report.plan_metrics.valid:
            findings.append(
                QualityFinding(
                    finding_type="execution",
                    support_status="unsupported",
                    explanation=(
                        "Les métriques du plan de rédaction indiquent un "
                        "plan invalide : "
                        f"{'; '.join(report.plan_metrics.errors)}"
                    ),
                    recommendation=(
                        "Corriger le plan avant de valider le rapport."
                    ),
                    repair_target="writing",
                )
            )

        facet_coverage, facet_findings = self._measure_facet_coverage(
            report,
            available_facets_by_question,
        )
        findings.extend(facet_findings)

        judge = self.build_llm_judge(
            report=report,
            claims=claims,
            deterministic_findings=findings,
            evidence_catalog=evidence_catalog,
            questions=questions,
            objective=objective,
            rq_coverage=rq_coverage,
            facet_coverage=facet_coverage,
        )
        merged_findings = self._combine_findings(findings, judge.findings)

        has_unsupported = any(
            finding.support_status == "unsupported"
            for finding in merged_findings
        )
        if judge.verdict == "ESCALATE":
            verdict = "ESCALATE"
        elif judge.verdict == "REVISE" or has_unsupported:
            verdict = "REVISE"
        else:
            verdict = "ACCEPT"

        claim_support: dict[str, bool] = {}
        for finding in findings:
            if finding.claim_id is None:
                continue
            if finding.support_status == "unsupported":
                claim_support[finding.claim_id] = False
            elif finding.claim_id not in claim_support:
                claim_support[finding.claim_id] = True
        support_coverage = (
            sum(claim_support.values()) / len(claims)
            if claims
            else 0.0
        )
        deterministic_score = (
            rq_coverage + support_coverage
        ) / 2
        quality_score = min(judge.quality_score, deterministic_score)

        repair_target = self.choose_repair_target(merged_findings)
        if judge.verdict == "REVISE" and repair_target is None:
            repair_target = "writing"
        feedback = judge.feedback
        if missing_ids:
            feedback = (
                f"{feedback} Research Questions non couvertes : "
                f"{', '.join(missing_ids)}."
            )

        return QualityReport(
            project_id=project_id,
            objective=objective,
            writing_status=report.status,
            verdict=verdict,
            quality_score=quality_score,
            rq_coverage=rq_coverage,
            covered_rq_ids=covered_ids,
            missing_rq_ids=missing_ids,
            facet_coverage=facet_coverage,
            claims=claims,
            findings=merged_findings,
            feedback=feedback,
            recommendation=judge.recommendation,
            repair_target=repair_target,
            evidence_traceability=self.build_evidence_traceability(
                evidence_catalog,
                evidence_ids=(
                    {
                        evidence_id
                        for claim in claims
                        for evidence_id in claim.evidence_ids
                    }
                    | {
                        evidence_id
                        for section in report.sections
                        for evidence_id in section.citations
                    }
                ),
            ),
        )

    def run_quality_loop(
        self,
        report: WritingExecutionResult,
        evidence_catalog: Sequence[dict],
        questions: Sequence[ResearchQuestion],
        objective: str = "",
        project_id: str | None = None,
        available_facets_by_question: dict[str, set[str]] | None = None,
        max_revisions: int = 1,
        repair_callback: QualityRepairer | None = None,
    ) -> QualityReport:
        """Evaluate, route bounded repairs, and preserve each evaluation."""
        if max_revisions < 0:
            raise ValueError("max_revisions doit être positif ou nul.")

        current_report = report
        current_evidence = list(evidence_catalog)
        revisions = 0
        history: list[QualityEvaluationRecord] = []

        while True:
            evaluation = self.evaluate(
                report=current_report,
                evidence_catalog=current_evidence,
                questions=questions,
                objective=objective,
                project_id=project_id,
                available_facets_by_question=available_facets_by_question,
            )
            history.append(
                QualityEvaluationRecord(
                    iteration=len(history) + 1,
                    verdict=evaluation.verdict,
                    quality_score=evaluation.quality_score,
                    rq_coverage=evaluation.rq_coverage,
                    findings=evaluation.findings,
                    feedback=evaluation.feedback,
                    recommendation=evaluation.recommendation,
                    repair_target=evaluation.repair_target,
                )
            )

            if evaluation.verdict in {"ACCEPT", "ESCALATE"}:
                return evaluation.model_copy(
                    update={
                        "history": history,
                        "revisions": revisions,
                    }
                )

            if revisions >= max_revisions:
                feedback = (
                    f"{evaluation.feedback} Budget de révision épuisé "
                    f"({max_revisions})."
                )
                history[-1] = history[-1].model_copy(
                    update={
                        "verdict": "ESCALATE",
                        "feedback": feedback,
                    }
                )
                return evaluation.model_copy(
                    update={
                        "verdict": "ESCALATE",
                        "feedback": feedback,
                        "history": history,
                        "revisions": revisions,
                    }
                )

            if repair_callback is None:
                feedback = (
                    f"{evaluation.feedback} Aucune fonction de correction "
                    "n'a été fournie; le résultat reste à réviser."
                )
                history[-1] = history[-1].model_copy(
                    update={"feedback": feedback}
                )
                return evaluation.model_copy(
                    update={
                        "feedback": feedback,
                        "history": history,
                        "revisions": revisions,
                    }
                )

            repair_target = evaluation.repair_target or "writing"
            repair_result = repair_callback(
                repair_target,
                current_report,
                current_evidence,
                evaluation,
            )
            if not isinstance(repair_result, QualityRepairResult):
                raise TypeError(
                    "repair_callback doit retourner un QualityRepairResult."
                )

            self._index_evidence(repair_result.evidence_catalog)
            current_report = repair_result.writing_result
            current_evidence = repair_result.evidence_catalog
            revisions += 1
