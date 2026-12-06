
import pytest

from slrresearch.core.writing_plan_executor import (
    validate_plan,
    evaluate_plan,
    select_best_plan,
    execute_step,
    run_with_replanning,
)

from slrresearch.schemas.writing_plan import (
    WritingPlanCandidate,
    WritingPlanStep,
    WritingStepResult,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def evidence_catalog():
    return [
        {
            "id": "paper_001",
            "question_id": "RQ1",
            "content": "Evidence about technology performance.",
        },
        {
            "id": "paper_002",
            "question_id": "RQ1",
            "content": "Evidence about technology limitations.",
        },
    ]


@pytest.fixture
def valid_plan():
    return WritingPlanCandidate(
        objective="Analyze technologies in scientific literature.",
        steps=[
            WritingPlanStep(
                id="S1",
                question_ids=["RQ1"],
                objective="Analyze performance.",
                evidence_ids=["paper_001"],
                required_facets=["performance"],
            ),
            WritingPlanStep(
                id="S2",
                question_ids=["RQ1"],
                objective="Analyze limitations.",
                evidence_ids=["paper_002"],
                required_facets=["limitations"],
                depends_on=["S1"],
            ),
        ],
    )


@pytest.fixture
def required_questions():
    return {"RQ1"}


# ============================================================
# 1. Plan validation
# ============================================================

def test_validate_plan_accepts_valid_plan(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    validate_plan(
        plan=valid_plan,
        allowed_evidence_ids={
            "paper_001",
            "paper_002",
        },
        required_question_ids=required_questions,
        evidence_catalog=evidence_catalog,
    )


def test_validate_plan_rejects_unknown_evidence(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].evidence_ids = ["unknown_paper"]

    with pytest.raises(ValueError, match="Preuves non autorisées"):
        validate_plan(
            valid_plan,
            {"paper_001", "paper_002"},
            required_questions,
            evidence_catalog,
        )


def test_validate_plan_rejects_missing_question_coverage(
    valid_plan,
    evidence_catalog,
):
    valid_plan.steps[0].question_ids = []
    valid_plan.steps[1].question_ids = []

    with pytest.raises(ValueError):
        validate_plan(
            valid_plan,
            {"paper_001", "paper_002"},
            {"RQ1"},
            evidence_catalog,
        )


def test_validate_plan_rejects_unknown_dependency(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[1].depends_on = ["UNKNOWN"]

    with pytest.raises(ValueError, match="Dépendance inconnue"):
        validate_plan(
            valid_plan,
            {"paper_001", "paper_002"},
            required_questions,
            evidence_catalog,
        )


def test_validate_plan_rejects_wrong_evidence_question(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].question_ids = ["RQ2"]

    with pytest.raises(ValueError, match="n'est pas associée"):
        validate_plan(
            valid_plan,
            {"paper_001", "paper_002"},
            {"RQ1", "RQ2"},
            evidence_catalog,
        )


def test_validate_plan_rejects_unavailable_facets(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    with pytest.raises(ValueError, match="Facettes non disponibles"):
        validate_plan(
            valid_plan,
            {"paper_001", "paper_002"},
            required_questions,
            evidence_catalog,
            available_facets_by_question={
                "RQ1": {"performance"},
            },
        )


def test_validate_plan_rejects_step_without_evidence_or_dependency(
    evidence_catalog,
    required_questions,
):
    plan = WritingPlanCandidate(
        objective="Analyze technologies.",
        steps=[
            WritingPlanStep(
                id="S1",
                question_ids=["RQ1"],
                objective="Analyze performance.",
            )
        ],
    )

    with pytest.raises(ValueError, match="ni preuve"):
        validate_plan(
            plan,
            {"paper_001", "paper_002"},
            required_questions,
            evidence_catalog,
        )


# ============================================================
# 2. Plan evaluation and selection
# ============================================================

def test_evaluate_plan_returns_valid_metrics(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    metrics = evaluate_plan(
        valid_plan,
        evidence_catalog,
        required_questions,
    )

    assert metrics.valid is True
    assert metrics.question_coverage == 1.0
    assert metrics.evidence_coverage == 1.0
    assert metrics.facet_coverage == 1.0
    assert metrics.errors == []


def test_evaluate_plan_returns_errors_for_invalid_plan(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].evidence_ids = ["unknown"]

    metrics = evaluate_plan(
        valid_plan,
        evidence_catalog,
        required_questions,
    )

    assert metrics.valid is False
    assert len(metrics.errors) > 0


def test_select_best_plan_returns_valid_candidate(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    candidate = valid_plan.model_copy(deep=True)

    best_plan, metrics = select_best_plan(
        candidates=[candidate],
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
    )

    assert best_plan == candidate
    assert metrics.valid is True


def test_select_best_plan_rejects_all_invalid_candidates(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].evidence_ids = ["unknown"]

    with pytest.raises(
        ValueError,
        match="Aucun candidat ToT",
    ):
        select_best_plan(
            candidates=[valid_plan],
            evidence_catalog=evidence_catalog,
            required_question_ids=required_questions,
        )


# ============================================================
# 3. Execute one step
# ============================================================

def test_execute_step_calls_step_runner(
    valid_plan,
    evidence_catalog,
):
    step = valid_plan.steps[0]
    calls = []

    def fake_runner(step, selected_evidence, completed_results):
        calls.append(step.id)

        return WritingStepResult(
            step_id=step.id,
            status="success",
            content="Performance analysis.",
            citations=["paper_001"],
        )

    result = execute_step(
        step=step,
        evidence_by_id={
            item["id"]: item
            for item in evidence_catalog
        },
        completed_steps=set(),
        completed_results={},
        step_runner=fake_runner,
    )

    assert result.status == "success"
    assert calls == ["S1"]


def test_execute_step_blocks_when_dependency_is_not_completed(
    valid_plan,
    evidence_catalog,
):
    step = valid_plan.steps[1]
    calls = []

    def fake_runner(*args):
        calls.append(True)

    result = execute_step(
        step=step,
        evidence_by_id={
            item["id"]: item
            for item in evidence_catalog
        },
        completed_steps=set(),
        completed_results={},
        step_runner=fake_runner,
    )

    assert result.status == "blocked"
    assert calls == []


# ============================================================
# 4. Complete execution
# ============================================================

def test_run_with_replanning_completes_valid_plan(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    def fake_runner(step, selected_evidence, completed_results):
        return WritingStepResult(
            step_id=step.id,
            status="success",
            content=f"Content for {step.id}",
            citations=[
                item["id"]
                for item in selected_evidence
            ],
        )

    result = run_with_replanning(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_runner,
    )

    assert result.status == "completed"
    assert len(result.sections) == 2
    assert result.tool_calls == 2
    assert result.revisions == 0


# ============================================================
# 5. Retry mechanism
# ============================================================

def test_run_with_replanning_retries_failed_step(
    evidence_catalog,
    required_questions,
):
    plan = WritingPlanCandidate(
        objective="Analyze technologies.",
        steps=[
            WritingPlanStep(
                id="S1",
                question_ids=["RQ1"],
                objective="Analyze performance.",
                evidence_ids=["paper_001"],
            )
        ],
    )

    calls = []

    def fake_runner(step, selected_evidence, completed_results):
        calls.append(step.id)

        if len(calls) == 1:
            return WritingStepResult(
                step_id=step.id,
                status="insufficient_evidence",
                missing_facets=["performance"],
            )

        return WritingStepResult(
            step_id=step.id,
            status="success",
            content="Successful analysis.",
            citations=["paper_001"],
        )

    result = run_with_replanning(
        plan=plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_runner,
        max_retries=1,
    )

    assert result.status == "completed"
    assert len(calls) == 2
    assert result.tool_calls == 2
    assert any(event.decision == "retry" for event in result.trace)


# ============================================================
# 6. Abstention
# ============================================================

def test_run_with_replanning_abstains_after_failed_attempt(
    evidence_catalog,
    required_questions,
):
    plan = WritingPlanCandidate(
        objective="Analyze technologies.",
        steps=[
            WritingPlanStep(
                id="S1",
                question_ids=["RQ1"],
                objective="Analyze performance.",
                evidence_ids=["paper_001"],
            )
        ],
    )

    def fake_runner(step, selected_evidence, completed_results):
        return WritingStepResult(
            step_id=step.id,
            status="blocked",
            explanation="Insufficient evidence.",
        )

    result = run_with_replanning(
        plan=plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_runner,
        max_retries=0,
    )

    assert result.status == "abstained"
    assert result.tool_calls == 1
    assert any(event.decision == "abstain" for event in result.trace)


# ============================================================
# 7. Execution budget
# ============================================================

def test_run_with_replanning_respects_action_budget(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    calls = []

    def fake_runner(*args):
        calls.append(True)

    result = run_with_replanning(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_runner,
        max_actions=0,
    )

    assert result.status == "budget_exhausted"
    assert result.tool_calls == 0
    assert calls == []


# ============================================================
# 8. Replanning
# ============================================================

def test_run_with_replanning_preserves_completed_steps(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    calls = {"S1": 0, "S2": 0}

    def fake_runner(step, selected_evidence, completed_results):
        calls[step.id] += 1

        if step.id == "S2" and calls["S2"] == 1:
            return WritingStepResult(
                step_id="S2",
                status="insufficient_evidence",
                missing_facets=["limitations"],
            )

        return WritingStepResult(
            step_id=step.id,
            status="success",
            content=f"Content for {step.id}",
            citations=[
                item["id"]
                for item in selected_evidence
            ],
        )

    def fake_replanner(
        current_plan,
        failed_step,
        completed_steps,
        missing_facets,
    ):
        revised = current_plan.model_copy(deep=True)

        revised.steps[1].objective = (
            "Reanalyze limitations using available evidence."
        )

        return revised

    result = run_with_replanning(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_runner,
        replanner=fake_replanner,
        max_retries=0,
        max_revisions=1,
    )

    assert result.status == "completed"
    assert result.revisions == 1
    assert calls["S1"] == 1
    assert calls["S2"] == 2
    assert any(event.decision == "replan" for event in result.trace)
