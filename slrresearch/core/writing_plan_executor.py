
from collections.abc import Callable

from slrresearch.schemas.writing_plan import (
    WritingPlanCandidate,
    WritingPlanMetrics,
    WritingPlanStep,
    WritingStepResult,
    WritingExecutionEvent,
    WritingExecutionResult,
)


StepRunner = Callable[
    [WritingPlanStep, list[dict], dict[str, WritingStepResult]],
    WritingStepResult,
]

Replanner = Callable[
    [WritingPlanCandidate, WritingPlanStep, set[str], list[str]],
    WritingPlanCandidate,
]


# ============================================================
# 1. Helpers
# ============================================================

def _normalize_evidence(evidence_catalog: list) -> list[dict]:
    """Normaliser les évidences en dictionnaires."""

    normalized = []

    for item in evidence_catalog:
        if hasattr(item, "model_dump"):
            item = item.model_dump(mode="json")
        elif not isinstance(item, dict):
            raise TypeError("Format d'évidence non supporté.")

        normalized.append(item)

    return normalized


# ============================================================
# 2. Plan validation
# ============================================================

def validate_plan(
    plan: WritingPlanCandidate,
    allowed_evidence_ids: set[str],
    required_question_ids: set[str],
    evidence_catalog: list[dict],
    available_facets_by_question: dict[str, set[str]] | None = None,
) -> None:
    """Valider un plan avant son exécution."""

    if not plan.steps:
        raise ValueError("Le plan ne contient aucune étape.")

    step_ids = [step.id for step in plan.steps]

    if len(step_ids) != len(set(step_ids)):
        raise ValueError("Identifiants d'étapes dupliqués.")

    evidence_by_id = {
        item["id"]: item
        for item in evidence_catalog
    }

    known_steps = set()
    planned_questions = set()

    for step in plan.steps:

        if not step.objective.strip():
            raise ValueError(
                f"L'étape {step.id} ne possède pas d'objectif."
            )

        unknown_questions = (
            set(step.question_ids) - required_question_ids
        )

        if unknown_questions:
            raise ValueError(
                f"Questions inconnues dans {step.id}: "
                f"{unknown_questions}"
            )

        if not step.evidence_ids and not step.depends_on:
            raise ValueError(
                f"L'étape {step.id} ne possède ni preuve "
                "ni dépendance."
            )

        unknown_evidence = (
            set(step.evidence_ids) - allowed_evidence_ids
        )

        if unknown_evidence:
            raise ValueError(
                f"Preuves non autorisées dans {step.id}: "
                f"{unknown_evidence}"
            )

        # Vérifier l'association des preuves aux questions.
        for evidence_id in step.evidence_ids:
            evidence = evidence_by_id.get(evidence_id)

            if evidence is None:
                continue

            question_id = evidence.get("question_id")

            if (
                question_id
                and question_id not in step.question_ids
            ):
                raise ValueError(
                    f"La preuve {evidence_id} n'est pas "
                    f"associée aux questions de {step.id}."
                )

        # Vérifier les facettes au niveau des RQ.
        if available_facets_by_question is not None:
            available_facets = set()

            for question_id in step.question_ids:
                available_facets.update(
                    available_facets_by_question.get(
                        question_id, set()
                    )
                )

            unknown_facets = (
                set(step.required_facets) - available_facets
            )

            if unknown_facets:
                raise ValueError(
                    f"Facettes non disponibles dans {step.id}: "
                    f"{unknown_facets}"
                )

        # Une dépendance doit pointer vers une étape précédente.
        for dependency in step.depends_on:

            if dependency == step.id:
                raise ValueError(
                    "Une étape ne peut pas dépendre d'elle-même."
                )

            if dependency not in known_steps:
                raise ValueError(
                    f"Dépendance inconnue ou située après "
                    f"l'étape {step.id}: {dependency}"
                )

        known_steps.add(step.id)
        planned_questions.update(step.question_ids)

    missing_questions = required_question_ids - planned_questions

    if missing_questions:
        raise ValueError(
            f"Questions non couvertes par le plan: "
            f"{missing_questions}"
        )


# ============================================================
# 3. Plan evaluation
# ============================================================

def evaluate_plan(
    plan: WritingPlanCandidate,
    evidence_catalog: list[dict],
    required_question_ids: set[str],
    available_facets_by_question: dict[str, set[str]] | None = None,
) -> WritingPlanMetrics:
    """Calculer les métriques d'un plan."""

    evidence_catalog = _normalize_evidence(evidence_catalog)

    allowed_ids = {
        item["id"] for item in evidence_catalog
    }

    errors = []

    try:
        validate_plan(
            plan=plan,
            allowed_evidence_ids=allowed_ids,
            required_question_ids=required_question_ids,
            evidence_catalog=evidence_catalog,
            available_facets_by_question=available_facets_by_question,
        )
    except ValueError as error:
        errors.append(str(error))

    planned_questions = {
        question_id
        for step in plan.steps
        for question_id in step.question_ids
    }

    question_coverage = (
        len(planned_questions & required_question_ids)
        / max(1, len(required_question_ids))
    )

    evidence_steps = sum(
        bool(step.evidence_ids)
        for step in plan.steps
    )

    evidence_coverage = (
        evidence_steps / max(1, len(plan.steps))
    )

    required_facets = set()
    available_facets = set()

    for step in plan.steps:
        required_facets.update(step.required_facets)

        if available_facets_by_question is not None:
            for question_id in step.question_ids:
                available_facets.update(
                    available_facets_by_question.get(
                        question_id, set()
                    )
                )
        else:
            available_facets.update(step.required_facets)

    facet_coverage = (
        len(required_facets & available_facets)
        / max(1, len(required_facets))
    )

    # Les dépendances sont validées dans validate_plan.
    dependency_consistency = 1.0

    return WritingPlanMetrics(
        valid=not errors,
        question_coverage=question_coverage,
        evidence_coverage=evidence_coverage,
        facet_coverage=facet_coverage,
        dependency_consistency=dependency_consistency,
        errors=errors,
    )


# ============================================================
# 4. Select the best ToT candidate
# ============================================================


def select_best_plan(
    candidates: list[WritingPlanCandidate],
    evidence_catalog: list[dict],
    required_question_ids: set[str],
    available_facets_by_question: dict[str, set[str]] | None = None,
) -> tuple[WritingPlanCandidate, WritingPlanMetrics]:
    """Valider et comparer les candidats ToT."""

    valid_candidates = []
    rejected_candidates = []

    for index, candidate in enumerate(candidates, start=1):

        metrics = evaluate_plan(
            plan=candidate,
            evidence_catalog=evidence_catalog,
            required_question_ids=required_question_ids,
            available_facets_by_question=available_facets_by_question,
        )

        if metrics.valid:
            score = (
                metrics.facet_coverage,
                metrics.question_coverage,
                metrics.evidence_coverage,
                metrics.dependency_consistency,
            )

            valid_candidates.append(
                (score, candidate, metrics)
            )
        else:
            rejected_candidates.append(
                f"Candidat {index}: {'; '.join(metrics.errors)}"
            )

    if not valid_candidates:
        details = " | ".join(rejected_candidates)

        raise ValueError(
            "Aucun candidat ToT n'a passé la validation. "
            f"Détails des rejets : {details}"
        )

    valid_candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    _, best_plan, best_metrics = valid_candidates[0]

    return best_plan, best_metrics


# ============================================================
# 5. Execute one step
# ============================================================

def execute_step(
    step: WritingPlanStep,
    evidence_by_id: dict[str, dict],
    completed_steps: set[str],
    completed_results: dict[str, WritingStepResult],
    step_runner: StepRunner,
) -> WritingStepResult:
    """Exécuter une étape à travers le Writing LLM."""

    if not set(step.depends_on) <= completed_steps:
        return WritingStepResult(
            step_id=step.id,
            status="blocked",
            explanation="Les dépendances ne sont pas terminées.",
            missing_facets=step.required_facets,
        )

    selected_evidence = [
        evidence_by_id[evidence_id]
        for evidence_id in step.evidence_ids
    ]

    result = step_runner(
        step,
        selected_evidence,
        completed_results,
    )

    if result.step_id != step.id:
        raise ValueError(
            "Le résultat retourné ne correspond pas "
            "à l'étape exécutée."
        )

    return result


# ============================================================
# 6. Execute plan with observation and replanning
# ============================================================

def run_with_replanning(
    plan: WritingPlanCandidate,
    evidence_catalog: list[dict],
    required_question_ids: set[str],
    step_runner: StepRunner,
    replanner: Replanner | None = None,
    available_facets_by_question: dict[str, set[str]] | None = None,
    max_retries: int = 1,
    max_revisions: int = 1,
    max_actions: int = 10,
) -> WritingExecutionResult:
    """
    Exécuter le plan étape par étape.

    Après chaque exécution :
    - Observer le résultat.
    - Continuer si l'étape est réussie.
    - Réessayer si le budget de retry le permet.
    - Replanifier si nécessaire.
    - Préserver les étapes déjà terminées.
    """

    # Vérifier les limites d'exécution.
    if max_retries < 0:
        raise ValueError("max_retries doit être positif ou nul.")

    if max_revisions < 0:
        raise ValueError("max_revisions doit être positif ou nul.")

    if max_actions < 0:
        raise ValueError("max_actions doit être positif ou nul.")

    evidence_catalog = _normalize_evidence(evidence_catalog)

    evidence_by_id = {
        item["id"]: item
        for item in evidence_catalog
    }

    allowed_ids = set(evidence_by_id)

    current_plan = plan.model_copy(deep=True)

    validate_plan(
        current_plan,
        allowed_ids,
        required_question_ids,
        evidence_catalog,
        available_facets_by_question,
    )

    completed_steps = set()
    completed_results = {}
    sections = []
    trace = []

    revisions = 0
    actions = 0
    index = 0

    while index < len(current_plan.steps):

        # ----------------------------
        # Budget exhaustion
        # ----------------------------

        if actions >= max_actions:
            metrics = evaluate_plan(
                current_plan,
                evidence_catalog,
                required_question_ids,
                available_facets_by_question,
            )

            return WritingExecutionResult(
                status="budget_exhausted",
                plan=current_plan,
                plan_metrics=metrics,
                sections=sections,
                trace=trace,
                revisions=revisions,
                tool_calls=actions,
            )

        step = current_plan.steps[index]
        attempt = 0
        result = None

        # ----------------------------
        # Retry loop
        # ----------------------------

        while attempt <= max_retries and actions < max_actions:

            attempt += 1
            actions += 1

            try:
                result = execute_step(
                    step=step,
                    evidence_by_id=evidence_by_id,
                    completed_steps=completed_steps,
                    completed_results=completed_results,
                    step_runner=step_runner,
                )

            except Exception as error:

                trace.append(
                    WritingExecutionEvent(
                        step_id=step.id,
                        attempt=attempt,
                        decision=(
                            "retry"
                            if attempt <= max_retries
                            else "abstain"
                        ),
                        reason=f"Erreur pendant l'exécution : {error}",
                    )
                )

                if attempt <= max_retries:
                    continue

                result = WritingStepResult(
                    step_id=step.id,
                    status="blocked",
                    explanation=str(error),
                    missing_facets=step.required_facets,
                )

            if result.status == "success":
                break

            if attempt <= max_retries:
                trace.append(
                    WritingExecutionEvent(
                        step_id=step.id,
                        attempt=attempt,
                        decision="retry",
                        reason="L'étape nécessite une nouvelle tentative.",
                        missing_facets=result.missing_facets,
                    )
                )

        # ----------------------------
        # Observation
        # ----------------------------

        if result and result.status == "success":

            completed_steps.add(step.id)
            completed_results[step.id] = result
            sections.append(result)

            trace.append(
                WritingExecutionEvent(
                    step_id=step.id,
                    attempt=attempt,
                    decision="continue",
                    reason="Étape exécutée avec succès.",
                    missing_facets=result.missing_facets,
                )
            )

            index += 1
            continue

        # ----------------------------
        # Budget exhaustion
        # ----------------------------

        if actions >= max_actions:
            metrics = evaluate_plan(
                current_plan,
                evidence_catalog,
                required_question_ids,
                available_facets_by_question,
            )

            return WritingExecutionResult(
                status="budget_exhausted",
                plan=current_plan,
                plan_metrics=metrics,
                sections=sections,
                trace=trace,
                revisions=revisions,
                tool_calls=actions,
            )

        # ----------------------------
        # Replanning
        # ----------------------------

        can_replan = (
            replanner is not None
            and revisions < max_revisions
        )

        if can_replan:

            old_plan = current_plan

            completed_order = [
                item.id
                for item in old_plan.steps
                if item.id in completed_steps
            ]

            try:
                revised_plan = replanner(
                    current_plan,
                    step,
                    completed_steps.copy(),
                    result.missing_facets,
                )

                if not isinstance(revised_plan, WritingPlanCandidate):
                    raise TypeError(
                        "Le replanner doit retourner "
                        "un objet WritingPlanCandidate."
                    )

                revised_by_id = {
                    item.id: item
                    for item in revised_plan.steps
                }

                old_by_id = {
                    item.id: item
                    for item in old_plan.steps
                }

                # Vérifier la conservation des étapes terminées.
                for completed_id in completed_order:

                    if completed_id not in revised_by_id:
                        raise ValueError(
                            "Le replanning a supprimé "
                            "une étape terminée."
                        )

                    if (
                        revised_by_id[completed_id].model_dump()
                        != old_by_id[completed_id].model_dump()
                    ):
                        raise ValueError(
                            "Le replanning a modifié "
                            "une étape terminée."
                        )

                # Les étapes terminées doivent rester au début.
                revised_prefix = [
                    item.id
                    for item in revised_plan.steps[
                        :len(completed_order)
                    ]
                ]

                if revised_prefix != completed_order:
                    raise ValueError(
                        "Les étapes terminées doivent rester "
                        "au début du nouveau plan."
                    )

                # Valider le nouveau plan.
                validate_plan(
                    revised_plan,
                    allowed_ids,
                    required_question_ids,
                    evidence_catalog,
                    available_facets_by_question,
                )

                # Accepter le nouveau plan uniquement après validation.
                current_plan = revised_plan
                revisions += 1
                index = len(completed_order)

                trace.append(
                    WritingExecutionEvent(
                        step_id=step.id,
                        attempt=attempt,
                        decision="replan",
                        reason=(
                            "Un nouveau plan a été généré "
                            "et validé."
                        ),
                        missing_facets=result.missing_facets,
                    )
                )

                continue

            except Exception as error:

                trace.append(
                    WritingExecutionEvent(
                        step_id=step.id,
                        attempt=attempt,
                        decision="abstain",
                        reason=(
                            "Le replanning a échoué : "
                            f"{str(error)}"
                        ),
                        missing_facets=result.missing_facets,
                    )
                )

                metrics = evaluate_plan(
                    current_plan,
                    evidence_catalog,
                    required_question_ids,
                    available_facets_by_question,
                )

                return WritingExecutionResult(
                    status="abstained",
                    plan=current_plan,
                    plan_metrics=metrics,
                    sections=sections,
                    trace=trace,
                    revisions=revisions,
                    tool_calls=actions,
                )

        # ----------------------------
        # Abstention
        # ----------------------------

        trace.append(
            WritingExecutionEvent(
                step_id=step.id,
                attempt=attempt,
                decision="abstain",
                reason=(
                    "Impossible de terminer l'étape "
                    "avec les ressources disponibles."
                ),
                missing_facets=result.missing_facets,
            )
        )

        metrics = evaluate_plan(
            current_plan,
            evidence_catalog,
            required_question_ids,
            available_facets_by_question,
        )

        return WritingExecutionResult(
            status="abstained",
            plan=current_plan,
            plan_metrics=metrics,
            sections=sections,
            trace=trace,
            revisions=revisions,
            tool_calls=actions,
        )

    # ----------------------------
    # Finish
    # ----------------------------

    if current_plan.steps:
        trace.append(
            WritingExecutionEvent(
                step_id=current_plan.steps[-1].id,
                attempt=1,
                decision="finish",
                reason="Toutes les étapes du plan sont terminées.",
            )
        )

    metrics = evaluate_plan(
        current_plan,
        evidence_catalog,
        required_question_ids,
        available_facets_by_question,
    )

    return WritingExecutionResult(
        status="completed",
        plan=current_plan,
        plan_metrics=metrics,
        sections=sections,
        trace=trace,
        revisions=revisions,
        tool_calls=actions,
    )
