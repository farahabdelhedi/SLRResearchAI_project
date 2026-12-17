
import json
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from langchain_core.messages import HumanMessage, SystemMessage

from slrresearch.core.writing_plan_executor import (
    run_with_replanning,
    select_best_plan,
)

from slrresearch.prompts.writing_planning_prompts import (
    build_tot_planning_prompt,
)

from slrresearch.schemas.writing_plan import (
    WritingPlanCandidate,
    WritingPlanStep,
    WritingStepResult,
)

from slrresearch.services.structured_output import invoke_structured_output
from slrresearch.services.structured_output import output_repair_policy


class WritingAgent:
    """
    Agent responsable de la planification et de la rédaction
    des sections d'une Systematic Literature Review.

    Architecture :
    1. Génération de trois plans candidats avec ToT.
    2. Évaluation et sélection du meilleur plan.
    3. Exécution séquentielle des étapes.
    4. Observation des résultats.
    5. Retry et replanning si nécessaire.
    """

    def __init__(
        self,
        model,
        provider: str = "demo",
    ):
        self.model = model
        self.provider = provider

    # ========================================================
    # 1. Helpers
    # ========================================================

    @staticmethod
    def _extract_json(content: str) -> dict:
        """Extraire un objet JSON depuis la réponse du LLM."""

        content = content.strip()

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )
        content = re.sub(r"\s*```$", "", content)

        start = content.find("{")
        end = content.rfind("}")

        if start == -1 or end == -1 or end < start:
            raise ValueError(
                "Le LLM n'a pas retourné un objet JSON valide."
            )

        try:
            return json.loads(content[start:end + 1])
        except json.JSONDecodeError as error:
            raise ValueError(
                "Impossible de parser la réponse JSON du LLM."
            ) from error

    @staticmethod
    def _normalize_plan_data(data: dict) -> dict:
        """
        Normaliser la réponse du LLM avant validation Pydantic.

        Cette méthode garantit la compatibilité entre les noms
        de champs générés par le LLM et le schéma WritingPlanCandidate.
        """

        if not isinstance(data, dict):
            raise ValueError(
                "Le candidat généré doit être un objet JSON."
            )

        # 1. Vérifier et normaliser les étapes.
        steps = data.get("steps", [])

        if not isinstance(steps, list):
            raise ValueError(
                "Le champ 'steps' doit être une liste."
            )

        for step in steps:

            if not isinstance(step, dict):
                raise ValueError(
                    "Chaque étape du plan doit être un objet JSON."
                )

            # Compatibilité avec l'ancien nom de champ.
            if "question_ids" not in step:
                step["question_ids"] = step.pop(
                    "research_question_ids",
                    [],
                )
            else:
                step.pop("research_question_ids", None)

        # 2. Normaliser les champs qui doivent être des listes.
        for field in (
            "reasoning_summary",
            "explored_alternatives",
        ):

            value = data.get(field, [])

            if isinstance(value, str):
                data[field] = [value]

            elif value is None:
                data[field] = []

            elif not isinstance(value, list):
                raise ValueError(
                    f"Le champ '{field}' doit être une liste."
                )

        # 3. Le nombre d'appels est contrôlé par l'application.
        data["llm_calls"] = 1

        return data

    @staticmethod
    def _serialize(item):
        """Convertir les objets Pydantic en dictionnaires."""

        if hasattr(item, "model_dump"):
            return item.model_dump(mode="json")

        if isinstance(item, dict):
            return item

        raise TypeError(
            f"Type de données non supporté : {type(item)}"
        )

    @staticmethod
    def _normalize_evidence_catalog(
        evidence_catalog: list,
    ) -> list[dict]:
        """Normaliser et vérifier le catalogue des preuves."""

        if not evidence_catalog:
            raise ValueError(
                "Le catalogue des preuves est vide."
            )

        normalized = []
        seen_ids = set()

        for item in evidence_catalog:

            evidence = WritingAgent._serialize(item)

            evidence_id = evidence.get("id")

            if not evidence_id:
                raise ValueError(
                    "Chaque preuve doit posséder un identifiant 'id'."
                )

            if evidence_id in seen_ids:
                raise ValueError(
                    f"Identifiant de preuve dupliqué : {evidence_id}"
                )

            seen_ids.add(evidence_id)
            normalized.append(evidence)

        return normalized
    
    @staticmethod
    def _normalize_candidate_evidence_ids(
        data: dict,
        evidence_catalog: list[dict],
    ) -> dict:
        """
        Corriger les différences de casse des identifiants
        lorsque la correspondance est unique.

        Les identifiants réellement absents du catalogue
        restent inchangés et seront rejetés par la validation.
        """

        evidence_by_casefold = {}

        for evidence in evidence_catalog:
            evidence_id = evidence["id"]
            key = evidence_id.casefold()

            evidence_by_casefold.setdefault(key, []).append(
                evidence_id
            )

        for step in data.get("steps", []):
            normalized_ids = []

            for evidence_id in step.get("evidence_ids", []):
                matches = evidence_by_casefold.get(
                    evidence_id.casefold(),
                    [],
                )

                if evidence_id in {
                    item["id"] for item in evidence_catalog
                }:
                    normalized_ids.append(evidence_id)

                elif len(matches) == 1:
                    normalized_ids.append(matches[0])

                else:
                    # Ne pas inventer ni deviner un identifiant.
                    normalized_ids.append(evidence_id)

            step["evidence_ids"] = list(dict.fromkeys(normalized_ids))

        return data





    @staticmethod
    def _get_question_id(question) -> str:
        """Récupérer l'identifiant d'une Research Question."""

        if isinstance(question, dict):
            identifier = question.get("identifier")
        else:
            identifier = getattr(question, "identifier", None)

        if not identifier:
            raise ValueError(
                "Une Research Question ne possède pas d'identifiant."
            )

        return identifier

    # ========================================================
    # 2. LLM invocation
    # ========================================================

    def _invoke_json(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
        normalizer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        repair_all_validation_errors: bool = False,
    ) -> dict:
        """Appeler le LLM et récupérer une réponse JSON."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        if repair_all_validation_errors:
            with output_repair_policy(True):
                result = invoke_structured_output(
                    model=self.model,
                    messages=messages,
                    output_schema=output_schema,
                    provider=self.provider,
                    normalizer=normalizer,
                    repair_all_validation_errors=True,
                )
        else:
            result = invoke_structured_output(
                model=self.model,
                messages=messages,
                output_schema=output_schema,
                provider=self.provider,
                normalizer=normalizer,
            )
        return result.model_dump()

    # ========================================================
    # 3. ToT candidate generation
    # ========================================================

    def _generate_candidate(
        self,
        objective: str,
        questions: list,
        evidence_catalog: list[dict],
        candidate_number: int,
        available_facets_by_question: dict[str, set[str]] | None = None,
    ) -> WritingPlanCandidate:
        """Générer un candidat de plan avec une perspective ToT."""

        prompt = build_tot_planning_prompt(
            objective=objective,
            questions=questions,
            evidence_catalog=evidence_catalog,
            candidate_number=candidate_number,
            available_facets_by_question=available_facets_by_question,
        )

        system_prompt = (
            "Tu es un expert en méthodologie des revues "
            "systématiques de littérature scientifique. "
            "Respecte strictement le format JSON demandé."
        )
        allowed_evidence_ids = {
            evidence["id"] for evidence in evidence_catalog
        }

        for attempt in range(2):
            data = self._invoke_json(
                system_prompt=system_prompt,
                user_prompt=prompt,
                output_schema=WritingPlanCandidate,
                repair_all_validation_errors=True,
                normalizer=lambda value: self._normalize_candidate_evidence_ids(
                    data=self._normalize_plan_data(value),
                    evidence_catalog=evidence_catalog,
                ),
            )

            data = self._normalize_plan_data(data)
            data = self._normalize_candidate_evidence_ids(
                data=data,
                evidence_catalog=evidence_catalog,
            )
            candidate = WritingPlanCandidate.model_validate(data)

            unknown_evidence_ids = {
                evidence_id
                for step in candidate.steps
                for evidence_id in step.evidence_ids
                if evidence_id not in allowed_evidence_ids
            }

            unknown_facets_by_step = {}
            if available_facets_by_question is not None:
                for step in candidate.steps:
                    allowed_facets = set()
                    for question_id in step.question_ids:
                        allowed_facets.update(
                            available_facets_by_question.get(
                                question_id,
                                set(),
                            )
                        )
                    unknown_facets = (
                        set(step.required_facets) - allowed_facets
                    )
                    if unknown_facets:
                        unknown_facets_by_step[step.id] = sorted(
                            unknown_facets
                        )

            if (
                not unknown_evidence_ids
                and not unknown_facets_by_step
            ) or attempt == 1:
                return candidate

            corrections = []
            if unknown_evidence_ids:
                corrections.append(
                    "The previous candidate referenced evidence IDs that "
                    "are not in the catalog: "
                    f"{json.dumps(sorted(unknown_evidence_ids), ensure_ascii=False)}.\n"
                    "Use only these exact authorized evidence IDs: "
                    f"{json.dumps(sorted(allowed_evidence_ids), ensure_ascii=False)}."
                )
            if unknown_facets_by_step:
                corrections.append(
                    "The previous candidate used unavailable facets by step: "
                    f"{json.dumps(unknown_facets_by_step, ensure_ascii=False)}.\n"
                    "Use only facet IDs allowed for each Research Question: "
                    f"{json.dumps({key: sorted(value) for key, value in (available_facets_by_question or {}).items()}, ensure_ascii=False)}."
                )

            prompt = (
                f"{prompt}\n\nCORRECTION REQUIRED:\n"
                + "\n".join(corrections)
                + "\nKeep all required research questions covered. "
                "Return only the required JSON object."
            )

        raise RuntimeError("La génération du candidat n'a pas abouti.")

    def _generate_candidates(
        self,
        objective: str,
        questions: list,
        evidence_catalog: list[dict],
        available_facets_by_question: dict[str, set[str]] | None = None,
    ) -> list[WritingPlanCandidate]:
        """Générer les trois candidats ToT."""

        candidates = []
        errors = []

        for candidate_number in range(1, 4):

            try:
                candidate = self._generate_candidate(
                    objective=objective,
                    questions=questions,
                    evidence_catalog=evidence_catalog,
                    candidate_number=candidate_number,
                    available_facets_by_question=(
                        available_facets_by_question
                    ),
                )

                candidates.append(candidate)

            except Exception as error:
                errors.append(
                    f"Candidat {candidate_number} : {str(error)}"
                )

        if not candidates:
            raise ValueError(
                "Impossible de générer un candidat ToT valide. "
                + " | ".join(errors)
            )

        return candidates

    # ========================================================
    # 4. Writing prompt
    # ========================================================

    def _build_writing_prompt(
        self,
        step: WritingPlanStep,
        selected_evidence: list[dict],
        completed_results: dict[str, WritingStepResult],
        questions_by_id: dict[str, dict],
    ) -> str:
        """Construire le prompt de rédaction d'une étape."""

        relevant_questions = [
            questions_by_id[question_id]
            for question_id in step.question_ids
            if question_id in questions_by_id
        ]

        previous_sections = {
            step_id: result.model_dump(mode="json")
            for step_id, result in completed_results.items()
        }

        return f"""
Tu es un expert en rédaction scientifique et en
Systematic Literature Reviews (SLR).

Ta mission est de rédiger une section scientifique
correspondant à une étape d'un plan de rédaction.

OBJECTIF GLOBAL :
{step.objective}

RESEARCH QUESTIONS CONCERNÉES :
{json.dumps(relevant_questions, ensure_ascii=False, indent=2)}

FACETTES À COUVRIR :
{json.dumps(step.required_facets, ensure_ascii=False, indent=2)}

PREUVES SCIENTIFIQUES AUTORISÉES :
{json.dumps(selected_evidence, ensure_ascii=False, indent=2)}

SECTIONS DÉJÀ RÉDIGÉES :
{json.dumps(previous_sections, ensure_ascii=False, indent=2)}

CONSIGNES SCIENTIFIQUES :

1. Rédige un texte académique clair, structuré et cohérent.
2. Utilise uniquement les preuves fournies.
3. Ne fabrique aucune information, statistique ou référence.
4. Ne transforme pas une absence de preuve en conclusion scientifique.
5. Distingue les résultats des interprétations.
6. Utilise les sections précédentes uniquement pour assurer
   la cohérence et éviter les répétitions.
7. Chaque référence utilisée doit correspondre à un identifiant
   présent dans les preuves autorisées.
8. Insère les identifiants des preuves dans le texte sous
   cette forme : [[IDENTIFIANT_PREUVE]].
9. Couvre les facettes demandées lorsque les preuves le permettent.
10. Si les preuves sont insuffisantes, indique précisément
    les facettes qui ne peuvent pas être couvertes.

FORMAT DE SORTIE OBLIGATOIRE :

Retourne uniquement un objet JSON :

{{
    "step_id": "{step.id}",
    "status": "success",
    "content": "Texte scientifique rédigé...",
    "citations": ["IDENTIFIANT_PREUVE"],
    "covered_facets": ["facette couverte"],
    "missing_facets": [],
    "explanation": "Explication concise"
}}

Le champ status doit être l'une des valeurs :
- success
- insufficient_evidence
- blocked

Ne retourne aucun texte en dehors du JSON.
"""

    # ========================================================
    # 5. Execute one writing step
    # ========================================================

    def _run_step(
        self,
        step: WritingPlanStep,
        selected_evidence: list[dict],
        completed_results: dict[str, WritingStepResult],
        questions_by_id: dict[str, dict],
    ) -> WritingStepResult:
        """Rédiger une section et vérifier ses références."""

        prompt = self._build_writing_prompt(
            step=step,
            selected_evidence=selected_evidence,
            completed_results=completed_results,
            questions_by_id=questions_by_id,
        )

        data = self._invoke_json(
            system_prompt=(
                "Tu es un rédacteur scientifique spécialisé "
                "dans les revues systématiques de littérature. "
                "Tu dois respecter les preuves fournies et "
                "ne jamais inventer de citations."
            ),
            user_prompt=prompt,
            output_schema=WritingStepResult,
        )

        result = WritingStepResult.model_validate(data)

        if result.step_id != step.id:
            raise ValueError(
                "L'identifiant de l'étape retournée est incorrect."
            )

        # Les citations autorisées proviennent des preuves
        # sélectionnées et des sections précédentes.
        allowed_citations = {
            evidence["id"]
            for evidence in selected_evidence
        }

        for previous_result in completed_results.values():
            allowed_citations.update(previous_result.citations)

        unknown_citations = (
            set(result.citations) - allowed_citations
        )

        if unknown_citations:
            raise ValueError(
                "Le LLM a utilisé des références non autorisées : "
                f"{unknown_citations}"
            )

        # Vérifier les marqueurs de citation dans le texte.
        inline_citations = set(
            re.findall(
                r"\[\[([^\]]+)\]\]",
                result.content,
            )
        )

        unknown_inline_citations = (
            inline_citations - allowed_citations
        )

        if unknown_inline_citations:
            raise ValueError(
                "Le texte contient des marqueurs de citation "
                "non autorisés : "
                f"{unknown_inline_citations}"
            )

        # Vérifier les facettes réellement couvertes.
        expected_facets = set(step.required_facets)

        covered_facets = (
            set(result.covered_facets) & expected_facets
        )

        missing_facets = expected_facets - covered_facets

        result.covered_facets = sorted(covered_facets)
        result.missing_facets = sorted(missing_facets)

        # Une étape ne peut pas être déclarée réussie
        # si ses facettes obligatoires restent manquantes.
        if (
            result.status == "success"
            and missing_facets
        ):
            result.status = "insufficient_evidence"

        if (
            result.status == "success"
            and not result.content.strip()
        ):
            raise ValueError(
                "Le LLM a retourné un contenu vide."
            )

        if (
            result.status == "success"
            and selected_evidence
            and not result.citations
        ):
            raise ValueError(
                "La section ne contient aucune référence "
                "aux preuves fournies."
            )

        return result

    # ========================================================
    # 6. Replanning
    # ========================================================

    def _replan(
        self,
        objective: str,
        questions: list,
        evidence_catalog: list[dict],
        current_plan: WritingPlanCandidate,
        failed_step: WritingPlanStep,
        completed_steps: set[str],
        missing_facets: list[str],
        available_facets_by_question: dict[str, set[str]] | None = None,
    ) -> WritingPlanCandidate:
        """
        Générer un nouveau plan en préservant les étapes terminées.

        Le moteur d'exécution vérifiera ensuite que les étapes
        terminées sont conservées sans modification.
        """

        locked_steps = [
            step.model_dump(mode="json")
            for step in current_plan.steps
            if step.id in completed_steps
        ]

        base_prompt = build_tot_planning_prompt(
            objective=objective,
            questions=questions,
            evidence_catalog=evidence_catalog,
            candidate_number=1,
            available_facets_by_question=available_facets_by_question,
        )

        replanning_prompt = f"""
{base_prompt}

CONTEXTE DU REPLANNING :

PLAN ACTUEL :
{json.dumps(current_plan.model_dump(mode="json"), ensure_ascii=False, indent=2)}

ÉTAPE QUI A ÉCHOUÉ :
{json.dumps(failed_step.model_dump(mode="json"), ensure_ascii=False, indent=2)}

ÉTAPES DÉJÀ TERMINÉES ET VERROUILLÉES :
{json.dumps(locked_steps, ensure_ascii=False, indent=2)}

IDENTIFIANTS DES ÉTAPES TERMINÉES :
{json.dumps(sorted(completed_steps), ensure_ascii=False)}

FACETTES NON COUVERTES :
{json.dumps(missing_facets, ensure_ascii=False)}

RÈGLES OBLIGATOIRES :

1. Retourne un plan complet, pas uniquement les nouvelles étapes.
2. Conserve exactement les étapes terminées.
3. Ne modifie ni leur objectif, ni leurs preuves,
   ni leurs facettes, ni leurs dépendances.
4. Place toutes les étapes terminées au début du nouveau plan,
   dans le même ordre.
5. Réorganise uniquement les étapes qui ne sont pas terminées.
6. Essaie de résoudre les facettes manquantes.
7. Utilise uniquement les identifiants de preuves autorisés.
8. Utilise uniquement les IDs de facettes autorisés par Research Question.
9. Conserve la couverture de toutes les Research Questions.
10. Utilise "question_ids" pour les identifiants des questions.
11. "reasoning_summary" et "explored_alternatives"
    doivent être des listes de chaînes.
12. Retourne uniquement un objet JSON valide.
"""

        data = self._invoke_json(
            system_prompt=(
                "Tu es un expert en planification de rédaction "
                "scientifique. Tu dois réparer un plan sans "
                "modifier les étapes déjà exécutées."
            ),
            user_prompt=replanning_prompt,
            output_schema=WritingPlanCandidate,
            repair_all_validation_errors=True,
            normalizer=lambda value: self._normalize_candidate_evidence_ids(
                data=self._normalize_plan_data(value),
                evidence_catalog=evidence_catalog,
            ),
        )

        data = self._normalize_plan_data(data)
        data = self._normalize_candidate_evidence_ids(
            data=data,
            evidence_catalog=evidence_catalog,
        )

        return WritingPlanCandidate.model_validate(data)

    # ========================================================
    # 7. Main execution
    # ========================================================

    def run(
        self,
        objective: str,
        questions: list,
        evidence_catalog: list[dict],
        available_facets_by_question: dict[str, set[str]] | None = None,
        max_retries: int = 1,
        max_revisions: int = 1,
        max_actions: int = 10,
    ):
        """
        Exécuter le processus complet de rédaction d'une SLR.

        Args:
            objective:
                Objectif global de la revue.

            questions:
                Research Questions approuvées.

            evidence_catalog:
                Preuves associées aux questions.

            available_facets_by_question:
                Facettes disponibles pour chaque question.

            max_retries:
                Nombre maximal de nouvelles tentatives par étape.

            max_revisions:
                Nombre maximal de replannings acceptés.

            max_actions:
                Nombre maximal de tentatives d'exécution.
        """

        if not objective or not objective.strip():
            raise ValueError(
                "L'objectif de la revue est obligatoire."
            )

        if not questions:
            raise ValueError(
                "Aucune Research Question n'a été fournie."
            )

        # 1. Normaliser les entrées.
        evidence_catalog = self._normalize_evidence_catalog(
            evidence_catalog
        )

        questions_by_id = {}

        for question in questions:

            question_data = self._serialize(question)
            question_id = self._get_question_id(question)

            if question_id in questions_by_id:
                raise ValueError(
                    f"Research Question dupliquée : {question_id}"
                )

            questions_by_id[question_id] = question_data

        required_question_ids = set(questions_by_id)

        if available_facets_by_question is not None:
            available_facets_by_question = {
                question_id: set(facets)
                for question_id, facets
                in available_facets_by_question.items()
            }

        # 2. Générer les candidats ToT.
        candidates = self._generate_candidates(
            objective=objective,
            questions=questions,
            evidence_catalog=evidence_catalog,
            available_facets_by_question=available_facets_by_question,
        )

        # 3. Sélectionner le meilleur plan valide.
        best_plan, _ = select_best_plan(
            candidates=candidates,
            evidence_catalog=evidence_catalog,
            required_question_ids=required_question_ids,
            available_facets_by_question=available_facets_by_question,
        )

        # 4. Préparer le StepRunner.
        def step_runner(
            step,
            selected_evidence,
            completed_results,
        ):
            return self._run_step(
                step=step,
                selected_evidence=selected_evidence,
                completed_results=completed_results,
                questions_by_id=questions_by_id,
            )

        # 5. Préparer le Replanner.
        def replanner(
            current_plan,
            failed_step,
            completed_steps,
            missing_facets,
        ):
            return self._replan(
                objective=objective,
                questions=questions,
                evidence_catalog=evidence_catalog,
                current_plan=current_plan,
                failed_step=failed_step,
                completed_steps=completed_steps,
                missing_facets=missing_facets,
                available_facets_by_question=(
                    available_facets_by_question
                ),
            )

        # 6. Exécuter le plan avec observation et replanning.
        return run_with_replanning(
            plan=best_plan,
            evidence_catalog=evidence_catalog,
            required_question_ids=required_question_ids,
            step_runner=step_runner,
            replanner=replanner,
            available_facets_by_question=available_facets_by_question,
            max_retries=max_retries,
            max_revisions=max_revisions,
            max_actions=max_actions,
        )
