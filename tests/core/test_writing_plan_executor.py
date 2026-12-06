
import pytest

from slrresearch.schemas.writing_plan import (
    WritingPlanCandidate,
    WritingPlanStep,
    WritingStepResult,
)

from slrresearch.core.writing_plan_executor import (
    validate_plan,
    evaluate_plan,
    select_best_plan,
    execute_step,
    run_with_replanning,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def evidence_catalog():
    return [
        {
            "id": "CHUNK_1",
            "question_id": "RQ1",
            "text": "Evidence about technology A",
        },
        {
            "id": "CHUNK_2",
            "question_id": "RQ2",
            "text": "Evidence about technology B",
        },
    ]


@pytest.fixture
def required_questions():
    return {"RQ1", "RQ2"}


@pytest.fixture
def valid_plan():
    return WritingPlanCandidate(
        objective="Write the systematic literature review",
        steps=[
            WritingPlanStep(
                id="STEP_1",
                question_ids=["RQ1"],
                objective="Present technology A",
                evidence_ids=["CHUNK_1"],
                required_facets=[],
                depends_on=[],
                mode="synthesis",
            ),
            WritingPlanStep(
                id="STEP_2",
                question_ids=["RQ2"],
                objective="Present technology B",
                evidence_ids=["CHUNK_2"],
                required_facets=[],
                depends_on=["STEP_1"],
                mode="comparison",
            ),
        ],
    )


# ============================================================
# 1. validate_plan
# ============================================================

def test_validate_plan_accepts_valid_plan(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    validate_plan(
        plan=valid_plan,
        allowed_evidence_ids={"CHUNK_1", "CHUNK_2"},
        required_question_ids=required_questions,
        evidence_catalog=evidence_catalog,
    )


def test_validate_plan_rejects_unknown_evidence(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].evidence_ids = ["UNKNOWN_CHUNK"]

    with pytest.raises(ValueError, match="Preuves non autorisées"):
        validate_plan(
            plan=valid_plan,
            allowed_evidence_ids={"CHUNK_1", "CHUNK_2"},
            required_question_ids=required_questions,
            evidence_catalog=evidence_catalog,
        )



def test_validate_plan_rejects_missing_question(
    valid_plan,
    evidence_catalog,
):
    # Retirer RQ2 de la deuxième étape.
    valid_plan.steps[1].question_ids = ["RQ1"]

    # Retirer également la preuve associée à RQ2
    # pour atteindre le contrôle de couverture des questions.
    valid_plan.steps[1].evidence_ids = ["CHUNK_1"]

    with pytest.raises(ValueError, match="Questions non couvertes"):
        validate_plan(
            plan=valid_plan,
            allowed_evidence_ids={"CHUNK_1", "CHUNK_2"},
            required_question_ids={"RQ1", "RQ2"},
            evidence_catalog=evidence_catalog,
        )



def test_validate_plan_rejects_invalid_dependency(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].depends_on = ["STEP_2"]

    with pytest.raises(ValueError, match="Dépendance inconnue"):
        validate_plan(
            plan=valid_plan,
            allowed_evidence_ids={"CHUNK_1", "CHUNK_2"},
            required_question_ids=required_questions,
            evidence_catalog=evidence_catalog,
        )


# ============================================================
# 2. evaluate_plan
# ============================================================

def test_evaluate_plan_returns_valid_metrics(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    metrics = evaluate_plan(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
    )

    assert metrics.valid is True
    assert metrics.question_coverage == 1.0
    assert metrics.evidence_coverage == 1.0


def test_evaluate_plan_detects_invalid_plan(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].evidence_ids = ["UNKNOWN_CHUNK"]

    metrics = evaluate_plan(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
    )

    assert metrics.valid is False
    assert len(metrics.errors) > 0


# ============================================================
# 3. select_best_plan
# ============================================================

def test_select_best_plan_returns_valid_candidate(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    selected_plan, metrics = select_best_plan(
        candidates=[valid_plan],
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
    )

    assert selected_plan.objective == valid_plan.objective
    assert metrics.valid is True


def test_select_best_plan_rejects_all_invalid_candidates(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    valid_plan.steps[0].evidence_ids = ["UNKNOWN_CHUNK"]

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
# 4. execute_step
# ============================================================

def test_execute_step_success(
    valid_plan,
    evidence_catalog,
):
    step = valid_plan.steps[0]

    def fake_step_runner(step, evidence, previous_results):
        assert len(evidence) == 1

        return WritingStepResult(
            step_id=step.id,
            status="success",
            content="Technology A synthesis",
        )

    result = execute_step(
        step=step,
        evidence_by_id={
            item["id"]: item
            for item in evidence_catalog
        },
        completed_steps=set(),
        completed_results={},
        step_runner=fake_step_runner,
    )

    assert result.status == "success"
    assert result.step_id == "STEP_1"


def test_execute_step_blocks_uncompleted_dependency(
    valid_plan,
    evidence_catalog,
):
    step = valid_plan.steps[1]

    def fake_step_runner(step, evidence, previous_results):
        raise AssertionError("The runner should not be called")

    result = execute_step(
        step=step,
        evidence_by_id={
            item["id"]: item
            for item in evidence_catalog
        },
        completed_steps=set(),
        completed_results={},
        step_runner=fake_step_runner,
    )

    assert result.status == "blocked"


# ============================================================
# 5. run_with_replanning
# ============================================================

def test_run_with_replanning_completes_all_steps(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    def fake_step_runner(step, evidence, previous_results):
        return WritingStepResult(
            step_id=step.id,
            status="success",
            content=f"Content for {step.id}",
        )

    result = run_with_replanning(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_step_runner,
    )

    assert result.status == "completed"
    assert len(result.sections) == 2
    assert result.tool_calls == 2


def test_run_with_replanning_abstains_after_failure(
    valid_plan,
    evidence_catalog,
    required_questions,
):
    def fake_step_runner(step, evidence, previous_results):
        return WritingStepResult(
            step_id=step.id,
            status="insufficient_evidence",
            missing_facets=["missing information"],
        )

    result = run_with_replanning(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids=required_questions,
        step_runner=fake_step_runner,
        max_retries=0,
        max_revisions=0,
    )

    assert result.status == "abstained"
    assert len(result.sections) == 0

def test_replanning_rejects_moving_completed_steps(
    valid_plan,
    evidence_catalog,
):
    """Le replanning ne doit pas déplacer une étape déjà terminée."""

    def step_runner(step, evidence, completed_results):
        if step.id == "STEP_1":
            return WritingStepResult(
                step_id=step.id,
                status="success",
                content="Section 1 terminée",
            )

        return WritingStepResult(
            step_id=step.id,
            status="blocked",
            explanation="Impossible de terminer cette étape.",
        )

    def replanner(plan, failed_step, completed_steps, missing_facets):
        # Le replanner tente de placer STEP_2 avant STEP_1.
        return WritingPlanCandidate(
            strategy="tot",
            objective=plan.objective,
            steps=[
                plan.steps[1],
                plan.steps[0],
            ],
        )

    result = run_with_replanning(
        plan=valid_plan,
        evidence_catalog=evidence_catalog,
        required_question_ids={"RQ1", "RQ2"},
        step_runner=step_runner,
        replanner=replanner,
        )

    assert result.status == "abstained"
    assert result.revisions == 0

    assert any(
        event.decision == "abstain"
        and "au début du nouveau plan" in event.reason
        for event in result.trace
 )
