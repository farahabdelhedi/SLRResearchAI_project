import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from slrresearch.schemas.quality import (
    Claim,
    QualityJudgeDecision,
    QualityFinding,
    QualityRepairResult,
    QualityReport,
)
from slrresearch.agents.quality_agent import QualityAgent
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing_plan import (
    WritingExecutionResult,
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
    WritingStepResult,
)


def make_report(
    sections: list[WritingStepResult],
    steps: list[WritingPlanStep] | None = None,
) -> WritingExecutionResult:
    if steps is None:
        steps = [
            WritingPlanStep(
                id="S1",
                question_ids=["RQ1"],
                objective="Synthesize the evidence.",
                evidence_ids=["RQ1::PAPER_01::CHUNK_01"],
            )
        ]
    return WritingExecutionResult(
        status="completed",
        plan=WritingPlanCandidate(
            objective="Review the evidence.",
            steps=steps,
        ),
        plan_metrics=WritingPlanMetrics(
            valid=True,
            question_coverage=1.0,
            evidence_coverage=1.0,
            facet_coverage=1.0,
            dependency_consistency=1.0,
        ),
        sections=sections,
    )


def make_question(
    identifier: str = "RQ1",
    question: str = "How is machine learning applied in software testing?",
) -> ResearchQuestion:
    return ResearchQuestion(identifier=identifier, question=question)


def make_supported_report() -> WritingExecutionResult:
    return make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content=(
                    "Machine learning improves software testing [[e1]]."
                ),
                citations=["e1"],
            )
        ]
    )


def make_evidence_catalog() -> list[dict]:
    return [
        {
            "id": "e1",
            "question_id": "RQ1",
            "paper_id": "PAPER_01",
            "chunk_id": "CHUNK_01",
            "page": 4,
            "text": "Machine learning improves software testing.",
            "provenance": [
                {
                    "retriever": "semantic",
                    "query": "machine learning software testing",
                    "iteration": 1,
                }
            ],
        }
    ]


class FakeStructuredModel:
    def __init__(self, response, error=None):
        self.response = response
        self.error = error

    def invoke(self, messages):
        if self.error is not None:
            raise self.error
        return self.response


class FakeJudgeModel:
    def __init__(self, response, error=None):
        self.response = response
        self.error = error
        self.schema = None

    def with_structured_output(self, schema):
        self.schema = schema
        return FakeStructuredModel(self.response, self.error)


class SequencedJudgeModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def with_structured_output(self, schema):
        return FakeStructuredModel(next(self.responses))


class RawSequenceJudgeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return SimpleNamespace(content=next(self.responses))


def judge_response(**overrides):
    response = {
        "verdict": "ACCEPT",
        "quality_score": 0.95,
        "feedback": "The report is clear and grounded.",
        "findings": [],
        "recommendation": "",
    }
    response.update(overrides)
    return response


def test_claim_rejects_missing_or_blank_identity_and_text():
    with pytest.raises(ValidationError):
        Claim(id="", text="A scientific statement.", step_id="S1")

    with pytest.raises(ValidationError):
        Claim(id="S1:C1", text="  ", step_id="S1")


def test_judge_decision_validates_verdict_and_score():
    with pytest.raises(ValidationError):
        QualityJudgeDecision(
            verdict="ACCEPT",
            quality_score=1.1,
            feedback="Looks good.",
        )

    with pytest.raises(ValidationError):
        QualityJudgeDecision(
            verdict="MAYBE",
            quality_score=0.8,
            feedback="Needs review.",
        )


def test_quality_report_keeps_scores_in_range():
    with pytest.raises(ValidationError):
        QualityReport(
            writing_status="completed",
            verdict="ACCEPT",
            quality_score=0.8,
            rq_coverage=-0.1,
            feedback="Review complete.",
        )


def test_parse_claims_preserves_inline_citations_and_research_question():
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content=(
                    "Machine learning improves test prioritization "
                    "[[RQ1::PAPER_01::CHUNK_01]]. "
                    "It can reduce manual effort "
                    "[[RQ1::PAPER_02::CHUNK_02]]."
                ),
                citations=[
                    "RQ1::PAPER_01::CHUNK_01",
                    "RQ1::PAPER_02::CHUNK_02",
                ],
            )
        ]
    )

    claims = QualityAgent.parse_claims(report, [make_question()])

    assert len(claims) == 2
    assert claims[0].text == "Machine learning improves test prioritization."
    assert claims[0].evidence_ids == ["RQ1::PAPER_01::CHUNK_01"]
    assert claims[1].evidence_ids == ["RQ1::PAPER_02::CHUNK_02"]
    assert all(claim.rq_id == "RQ1" for claim in claims)


def test_parse_claims_returns_empty_for_report_without_statements():
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="# Summary\n\n",
            )
        ]
    )

    assert QualityAgent.parse_claims(report, [make_question()]) == []


def test_parse_claims_rejects_duplicate_generated_claim_ids():
    section = WritingStepResult(
        step_id="S1",
        status="success",
        content="Machine learning improves software testing.",
    )
    report = make_report([section, section.model_copy(deep=True)])

    with pytest.raises(ValueError, match="dupliqué"):
        QualityAgent.parse_claims(report, [make_question()])


def test_parse_claims_rejects_sections_missing_from_the_plan():
    report = make_report(
        [
            WritingStepResult(
                step_id="unknown-step",
                status="success",
                content="Machine learning improves software testing.",
            )
        ]
    )

    with pytest.raises(ValueError, match="n'existe pas dans le plan"):
        QualityAgent.parse_claims(report, [make_question()])


def test_rq_coverage_requires_relevant_section_content():
    question_one = make_question()
    question_two = make_question(
        identifier="RQ2",
        question="How does deep learning predict software defects?",
    )
    steps = [
        WritingPlanStep(
            id="S1",
            question_ids=["RQ1"],
            objective="Explain machine learning.",
            evidence_ids=["e1"],
        ),
        WritingPlanStep(
            id="S2",
            question_ids=["RQ2"],
            objective="Explain deep learning.",
            evidence_ids=["e2"],
        ),
    ]
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing.",
            ),
            WritingStepResult(
                step_id="S2",
                status="success",
                content="The approach is important for researchers.",
            ),
        ],
        steps=steps,
    )

    assert QualityAgent.calculate_rq_coverage(
        report,
        [question_one, question_two],
    ) == 0.5


def test_rq_coverage_handles_no_questions_and_no_sections():
    report = make_report([])

    assert QualityAgent.calculate_rq_coverage(report, []) == 0.0
    assert QualityAgent.calculate_rq_coverage(
        report,
        [make_question()],
    ) == 0.0


def test_rq_coverage_accepts_content_for_every_approved_question():
    questions = [
        make_question(),
        make_question(
            identifier="RQ2",
            question="How does deep learning predict software defects?",
        ),
    ]
    steps = [
        WritingPlanStep(
            id="S1",
            question_ids=["RQ1"],
            objective="Explain machine learning.",
            evidence_ids=["e1"],
        ),
        WritingPlanStep(
            id="S2",
            question_ids=["RQ2"],
            objective="Explain deep learning.",
            evidence_ids=["e2"],
        ),
    ]
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing.",
            ),
            WritingStepResult(
                step_id="S2",
                status="success",
                content="Deep learning predicts software defects.",
            ),
        ],
        steps=steps,
    )

    assert QualityAgent.calculate_rq_coverage(report, questions) == 1.0


def test_grounding_accepts_lexically_supported_source_as_heuristic():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        evidence_ids=["e1"],
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding(
        [claim],
        [{"id": "e1", "text": "Machine learning improves testing quality."}],
    )

    assert len(findings) == 1
    assert findings[0].support_status == "supported"
    assert findings[0].evidence_ids == ["e1"]
    assert "ne prouve pas" in findings[0].explanation


def test_grounding_preserves_unknown_evidence_ids():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        evidence_ids=["missing-evidence"],
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding([claim], [])

    assert findings[0].finding_type == "unknown_evidence"
    assert findings[0].support_status == "unsupported"
    assert findings[0].evidence_ids == ["missing-evidence"]
    assert findings[0].repair_target == "rag"


def test_grounding_detects_claim_without_evidence():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding([claim], [])

    assert findings[0].finding_type == "missing_evidence"
    assert findings[0].support_status == "unsupported"


def test_grounding_marks_known_evidence_without_text_unsupported():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        evidence_ids=["e1"],
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding(
        [claim],
        [{"id": "e1", "text": "  "}],
    )

    assert findings[0].finding_type == "unsupported_claim"
    assert findings[0].evidence_ids == ["e1"]
    assert findings[0].support_status == "unsupported"


def test_grounding_does_not_ignore_unknown_id_beside_known_source():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        evidence_ids=["e1", "missing"],
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding(
        [claim],
        [{"id": "e1", "text": "Machine learning improves testing quality."}],
    )

    assert any(
        finding.finding_type == "unknown_evidence"
        and finding.evidence_ids == ["missing"]
        and finding.support_status == "unsupported"
        for finding in findings
    )
    assert any(
        finding.finding_type == "claim_grounding"
        and finding.evidence_ids == ["e1"]
        and finding.support_status == "supported"
        for finding in findings
    )


def test_grounding_detects_irrelevant_evidence():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        evidence_ids=["e1"],
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding(
        [claim],
        [{"id": "e1", "text": "The dataset contains demographic fields."}],
    )

    assert findings[0].finding_type == "unsupported_claim"
    assert findings[0].support_status == "unsupported"
    assert findings[0].repair_target == "rag"


def test_grounding_checks_multiple_sources_individually():
    claim = Claim(
        id="S1:C1",
        text="Machine learning improves software testing.",
        evidence_ids=["e1", "e2"],
        rq_id="RQ1",
        step_id="S1",
    )

    findings = QualityAgent.check_claim_grounding(
        [claim],
        [
            {"id": "e1", "text": "Machine learning improves testing quality."},
            {"id": "e2", "text": "The study used a demographic survey."},
        ],
    )

    assert [finding.support_status for finding in findings] == [
        "supported",
        "unsupported",
    ]
    assert findings[0].evidence_ids == ["e1"]
    assert findings[1].evidence_ids == ["e2"]


def test_evidence_traceability_keeps_source_and_retrieval_provenance():
    references = QualityAgent.build_evidence_traceability(
        [
            {
                "id": "RQ1::PAPER_01::CHUNK_01",
                "paper_id": "PAPER_01",
                "chunk_id": "CHUNK_01",
                "page": 4,
                "text": "Source passage.",
                "provenance": [
                    {
                        "retriever": "semantic",
                        "query": "machine learning testing",
                        "iteration": 1,
                    }
                ],
            }
        ]
    )

    assert references[0].evidence_id == "RQ1::PAPER_01::CHUNK_01"
    assert references[0].paper_id == "PAPER_01"
    assert references[0].page == 4
    assert references[0].text == "Source passage."
    assert references[0].provenance[0]["retriever"] == "semantic"


def test_evaluate_accepts_grounded_report_and_uses_structured_judge():
    model = FakeJudgeModel(judge_response())
    agent = QualityAgent(model=model, provider="test")

    result = agent.evaluate(
        report=make_supported_report(),
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        objective="Review methods for software testing.",
        project_id="PROJECT_01",
    )

    assert model.schema is QualityJudgeDecision
    assert result.verdict == "ACCEPT"
    assert result.rq_coverage == 1.0
    assert result.missing_rq_ids == []
    assert result.quality_score == 0.95
    assert result.evidence_traceability[0].paper_id == "PAPER_01"


def test_quality_judge_repairs_empty_json_with_compact_task_context():
    model = RawSequenceJudgeModel(
        [
            "",
            json.dumps(judge_response()),
        ]
    )
    agent = QualityAgent(model=model, provider="test")

    result = agent.evaluate(
        report=make_supported_report(),
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        objective="Review methods for software testing.",
    )

    prompt = model.messages[0][1].content
    assert result.verdict == "ACCEPT"
    assert len(model.messages) == 2
    assert "Machine learning improves software testing." in prompt
    assert '"tool_calls"' not in prompt
    assert "Candidate response" in model.messages[1]


def test_judge_cannot_accept_a_claim_with_unknown_evidence():
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(model=FakeJudgeModel(judge_response()))

    result = agent.evaluate(
        report=report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
    )

    assert result.verdict == "REVISE"
    assert any(
        finding.finding_type == "unknown_evidence"
        and finding.evidence_ids == ["missing"]
        and finding.support_status == "unsupported"
        for finding in result.findings
    )
    assert result.repair_target == "rag"


def test_judge_cannot_upgrade_deterministically_unsupported_claim():
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(
        model=FakeJudgeModel(
            judge_response(
                findings=[
                    {
                        "claim_id": "S1:C1",
                        "rq_id": "RQ1",
                        "finding_type": "claim_grounding",
                        "support_status": "supported",
                        "evidence_ids": ["e1"],
                        "explanation": "The source appears relevant.",
                    }
                ]
            )
        )
    )

    result = agent.evaluate(
        report=report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
    )

    assert result.verdict == "REVISE"
    assert any(
        finding.finding_type == "unknown_evidence"
        and finding.evidence_ids == ["missing"]
        and finding.support_status == "unsupported"
        for finding in result.findings
    )
    assert not any(
        finding.finding_type == "claim_grounding"
        and finding.support_status == "supported"
        for finding in result.findings
    )


def test_judge_cannot_accept_without_approved_questions():
    agent = QualityAgent(model=FakeJudgeModel(judge_response()))

    result = agent.evaluate(
        report=make_supported_report(),
        evidence_catalog=make_evidence_catalog(),
        questions=[],
    )

    assert result.verdict == "REVISE"
    assert result.rq_coverage == 0.0
    assert result.missing_rq_ids == []


def test_judge_cannot_accept_when_an_approved_question_is_uncovered():
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[e1]].",
                citations=["e1"],
            )
        ]
    )
    agent = QualityAgent(model=FakeJudgeModel(judge_response()))

    result = agent.evaluate(
        report=report,
        evidence_catalog=make_evidence_catalog(),
        questions=[
            make_question(),
            make_question(
                identifier="RQ2",
                question="How does deep learning predict software defects?",
            ),
        ],
    )

    assert result.verdict == "REVISE"
    assert result.rq_coverage == 0.5
    assert result.missing_rq_ids == ["RQ2"]


def test_evaluate_fails_closed_on_invalid_judge_output():
    agent = QualityAgent(
        model=FakeJudgeModel(
            {
                "verdict": "ACCEPT",
                "quality_score": 2.0,
                "feedback": "Invalid score.",
            }
        )
    )

    with pytest.raises(ValidationError):
        agent.evaluate(
            report=make_supported_report(),
            evidence_catalog=make_evidence_catalog(),
            questions=[make_question()],
        )


def test_evaluate_surfaces_judge_runtime_error():
    agent = QualityAgent(
        model=FakeJudgeModel(
            None,
            error=RuntimeError("LLM unavailable"),
        )
    )

    with pytest.raises(RuntimeError, match="LLM unavailable"):
        agent.evaluate(
            report=make_supported_report(),
            evidence_catalog=make_evidence_catalog(),
            questions=[make_question()],
        )


def test_judge_findings_cannot_reference_unknown_evidence():
    agent = QualityAgent(
        model=FakeJudgeModel(
            judge_response(
                findings=[
                    {
                        "claim_id": "S1:C1",
                        "finding_type": "claim_grounding",
                        "support_status": "supported",
                        "evidence_ids": ["invented"],
                        "explanation": "Supported.",
                    }
                ]
            )
        )
    )

    with pytest.raises(ValueError, match="IDs de preuves inconnus"):
        agent.evaluate(
            report=make_supported_report(),
            evidence_catalog=make_evidence_catalog(),
            questions=[make_question()],
        )


def test_judge_can_downgrade_but_not_override_deterministic_findings():
    agent = QualityAgent(
        model=FakeJudgeModel(
            judge_response(
                findings=[
                    {
                        "claim_id": "S1:C1",
                        "rq_id": "RQ1",
                        "finding_type": "unsupported_claim",
                        "support_status": "unsupported",
                        "evidence_ids": ["e1"],
                        "explanation": "The wording overstates the source.",
                        "recommendation": "Rephrase the claim.",
                        "repair_target": "writing",
                    }
                ]
            )
        )
    )

    result = agent.evaluate(
        report=make_supported_report(),
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
    )

    assert result.verdict == "REVISE"
    assert result.repair_target == "writing"
    assert any(
        finding.support_status == "supported"
        and finding.finding_type == "claim_grounding"
        for finding in result.findings
    )
    assert any(
        finding.support_status == "unsupported"
        and finding.finding_type == "unsupported_claim"
        for finding in result.findings
    )


def test_optional_facet_coverage_is_separate_from_rq_coverage():
    step = WritingPlanStep(
        id="S1",
        question_ids=["RQ1"],
        objective="Explain machine learning.",
        evidence_ids=["e1"],
        required_facets=["RQ1_F1"],
    )
    report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[e1]].",
                citations=["e1"],
                covered_facets=["RQ1_F1"],
            )
        ],
        steps=[step],
    )
    agent = QualityAgent(model=FakeJudgeModel(judge_response()))

    result = agent.evaluate(
        report=report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        available_facets_by_question={"RQ1": {"RQ1_F1"}},
    )

    assert result.rq_coverage == 1.0
    assert result.facet_coverage == 1.0
    assert result.verdict == "ACCEPT"


def test_repair_target_prioritizes_evidence_problems():
    writing_finding = QualityFinding(
        finding_type="writing_quality",
        support_status="unsupported",
        explanation="The section is unclear.",
        repair_target="writing",
    )
    evidence_finding = QualityFinding(
        finding_type="missing_evidence",
        support_status="unsupported",
        explanation="No source evidence is cited.",
        repair_target="rag",
    )

    assert QualityAgent.choose_repair_target([writing_finding]) == "writing"
    assert QualityAgent.choose_repair_target(
        [writing_finding, evidence_finding]
    ) == "rag"


def test_quality_loop_accepts_first_evaluation_without_repair():
    agent = QualityAgent(
        model=SequencedJudgeModel([judge_response()])
    )

    result = agent.run_quality_loop(
        report=make_supported_report(),
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        max_revisions=2,
    )

    assert result.verdict == "ACCEPT"
    assert result.revisions == 0
    assert len(result.history) == 1


def test_quality_loop_repairs_once_then_accepts():
    bad_report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(
        model=SequencedJudgeModel(
            [
                judge_response(verdict="REVISE", quality_score=0.4),
                judge_response(),
            ]
        )
    )
    repair_targets = []

    def repair(target, current_report, evidence_catalog, quality_report):
        repair_targets.append(target)
        assert current_report is bad_report
        assert quality_report.verdict == "REVISE"
        return QualityRepairResult(
            writing_result=make_supported_report(),
            evidence_catalog=evidence_catalog,
        )

    result = agent.run_quality_loop(
        report=bad_report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        max_revisions=1,
        repair_callback=repair,
    )

    assert result.verdict == "ACCEPT"
    assert result.revisions == 1
    assert len(result.history) == 2
    assert repair_targets == ["rag"]


def test_quality_loop_supports_multiple_bounded_repairs():
    bad_report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(
        model=SequencedJudgeModel(
            [
                judge_response(verdict="REVISE", quality_score=0.3),
                judge_response(verdict="REVISE", quality_score=0.6),
                judge_response(),
            ]
        )
    )
    repairs = []

    def repair(target, current_report, evidence_catalog, quality_report):
        repairs.append(target)
        revised_report = (
            bad_report if len(repairs) == 1 else make_supported_report()
        )
        return QualityRepairResult(
            writing_result=revised_report,
            evidence_catalog=evidence_catalog,
        )

    result = agent.run_quality_loop(
        report=bad_report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        max_revisions=2,
        repair_callback=repair,
    )

    assert result.verdict == "ACCEPT"
    assert result.revisions == 2
    assert len(result.history) == 3
    assert repairs == ["rag", "rag"]


def test_quality_loop_escalates_when_revision_budget_is_exhausted():
    bad_report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(
        model=SequencedJudgeModel(
            [
                judge_response(verdict="REVISE", quality_score=0.4),
                judge_response(verdict="REVISE", quality_score=0.4),
            ]
        )
    )
    repair_calls = []

    def repair(target, current_report, evidence_catalog, quality_report):
        repair_calls.append(target)
        return QualityRepairResult(
            writing_result=bad_report,
            evidence_catalog=evidence_catalog,
        )

    result = agent.run_quality_loop(
        report=bad_report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        max_revisions=1,
        repair_callback=repair,
    )

    assert result.verdict == "ESCALATE"
    assert result.revisions == 1
    assert len(result.history) == 2
    assert result.history[-1].verdict == "ESCALATE"
    assert repair_calls == ["rag"]


def test_quality_loop_does_not_call_repair_when_budget_is_zero():
    bad_report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(
        model=SequencedJudgeModel([judge_response()])
    )

    def forbidden_repair(*args):
        raise AssertionError("Repair must not run with a zero budget.")

    result = agent.run_quality_loop(
        report=bad_report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        max_revisions=0,
        repair_callback=forbidden_repair,
    )

    assert result.verdict == "ESCALATE"
    assert result.revisions == 0
    assert len(result.history) == 1


def test_quality_loop_stays_revise_without_repair_callback():
    bad_report = make_report(
        [
            WritingStepResult(
                step_id="S1",
                status="success",
                content="Machine learning improves software testing [[missing]].",
                citations=["missing"],
            )
        ]
    )
    agent = QualityAgent(
        model=SequencedJudgeModel([judge_response()])
    )

    result = agent.run_quality_loop(
        report=bad_report,
        evidence_catalog=make_evidence_catalog(),
        questions=[make_question()],
        max_revisions=1,
    )

    assert result.verdict == "REVISE"
    assert result.revisions == 0
    assert "Aucune fonction de correction" in result.feedback
