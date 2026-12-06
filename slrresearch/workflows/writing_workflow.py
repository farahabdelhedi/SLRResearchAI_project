
from typing import Literal

from pydantic import BaseModel, Field

from slrresearch.agents.writing_agent import WritingAgent
from slrresearch.schemas.writing_plan import WritingExecutionResult
from slrresearch.workflows.extraction_workflow import (
    ExtractionWorkflowResult,
)


class WritingWorkflowResult(BaseModel):
    """Résultat global du processus de rédaction."""

    project_id: str
    execution_result: WritingExecutionResult
    evidence_count: int = Field(ge=0)
    source_paper_ids: list[str] = Field(default_factory=list)


class WritingWorkflow:
    """
    Workflow responsable de l'orchestration de la rédaction.

    Il réutilise les résultats de l'ExtractionWorkflow :
    - passages récupérés ;
    - Research Questions ;
    - facettes associées à chaque question.

    Il ne relance aucune recherche documentaire.
    """

    def __init__(self, writing_agent: WritingAgent):
        self.writing_agent = writing_agent

    # ========================================================
    # 1. Build evidence catalog
    # ========================================================

    @staticmethod
    def _build_evidence_catalog(
        extraction_result: ExtractionWorkflowResult,
        required_question_ids: set[str],
    ) -> list[dict]:
        """
        Transformer les RetrievedChunk en catalogue de passages.

        Chaque passage reçoit :
        - un identifiant unique ;
        - son Research Question ;
        - son article source ;
        - son identifiant de chunk ;
        - sa page ;
        - son texte ;
        - sa provenance de récupération.
        """

        catalog = []
        seen_ids = set()
        questions_with_evidence = set()

        for question_result in extraction_result.extraction_result.results:

            question_id = question_result.question_id

            if question_id not in required_question_ids:
                raise ValueError(
                    f"Résultat d'extraction associé à une "
                    f"question inconnue : {question_id}"
                )

            for retrieved_item in question_result.retrieved_chunks:

                chunk = retrieved_item.chunk

                # L'identifiant est propre à une question.
                # Un même chunk récupéré pour deux RQ constitue
                # deux associations de preuve distinctes.
                evidence_id = (
                    f"{question_id}::"
                    f"{chunk.paper_id}::"
                    f"{chunk.chunk_id}"
                )

                if evidence_id in seen_ids:
                    continue

                seen_ids.add(evidence_id)

                provenance = [
                    item.model_dump(mode="json")
                    for item in retrieved_item.provenance
                ]

                catalog.append(
                    {
                        "id": evidence_id,
                        "question_id": question_id,
                        "paper_id": chunk.paper_id,
                        "chunk_id": chunk.chunk_id,
                        "page": chunk.page,
                        "text": chunk.text,
                        "provenance": provenance,
                        "evidence_type": "retrieved_chunk",
                    }
                )

                questions_with_evidence.add(question_id)

        missing_questions = (
            required_question_ids - questions_with_evidence
        )

        if missing_questions:
            raise ValueError(
                "Aucun passage récupéré pour les Research "
                f"Questions suivantes : {sorted(missing_questions)}. "
                "La rédaction ne peut pas être lancée sans "
                "passages sources."
            )

        if not catalog:
            raise ValueError(
                "Le catalogue de passages est vide."
            )

        return catalog

    # ========================================================
    # 2. Build available facets
    # ========================================================

    @staticmethod
    def _build_available_facets(
        extraction_result: ExtractionWorkflowResult,
        required_question_ids: set[str],
    ) -> dict[str, set[str]]:
        """
        Construire les facettes disponibles par Research Question.
        """

        available_facets = {}

        for question_id, facets in (
            extraction_result.facets_by_question.items()
        ):

            if question_id not in required_question_ids:
                continue

            available_facets[question_id] = {
                facet.id for facet in facets
            }

        # Garantir la présence de chaque RQ dans le dictionnaire.
        for question_id in required_question_ids:
            available_facets.setdefault(question_id, set())

        return available_facets

    # ========================================================
    # 3. Main workflow
    # ========================================================

    def run(
        self,
        extraction_result: ExtractionWorkflowResult,
        questions: list,
        objective: str,
        max_retries: int = 1,
        max_revisions: int = 1,
        max_actions: int = 10,
    ) -> WritingWorkflowResult:
        """
        Exécuter le workflow complet de rédaction.

        Args:
            extraction_result:
                Résultat du ExtractionWorkflow.

            questions:
                Research Questions approuvées.

            objective:
                Objectif global de la revue.

            max_retries:
                Nombre maximal de nouvelles tentatives par étape.

            max_revisions:
                Nombre maximal de replannings acceptés.

            max_actions:
                Nombre maximal de tentatives d'exécution.
        """

        if not isinstance(
            extraction_result,
            ExtractionWorkflowResult,
        ):
            raise TypeError(
                "extraction_result doit être un "
                "ExtractionWorkflowResult."
            )

        if not objective or not objective.strip():
            raise ValueError(
                "L'objectif de la revue est obligatoire."
            )

        if not questions:
            raise ValueError(
                "Aucune Research Question n'a été fournie."
            )

        if extraction_result.project_id is None:
            raise ValueError(
                "Le résultat d'extraction ne possède pas "
                "de project_id."
            )

        # --------------------------------------------
        # 1. Identifier les Research Questions
        # --------------------------------------------

        required_question_ids = set()

        for question in questions:

            if isinstance(question, dict):
                question_id = question.get("identifier")
            else:
                question_id = getattr(
                    question,
                    "identifier",
                    None,
                )

            if not question_id:
                raise ValueError(
                    "Une Research Question ne possède pas "
                    "d'identifiant."
                )

            if question_id in required_question_ids:
                raise ValueError(
                    f"Research Question dupliquée : {question_id}"
                )

            required_question_ids.add(question_id)

        # --------------------------------------------
        # 2. Construire le catalogue de passages
        # --------------------------------------------

        evidence_catalog = self._build_evidence_catalog(
            extraction_result=extraction_result,
            required_question_ids=required_question_ids,
        )

        # --------------------------------------------
        # 3. Récupérer les facettes disponibles
        # --------------------------------------------

        available_facets_by_question = (
            self._build_available_facets(
                extraction_result=extraction_result,
                required_question_ids=required_question_ids,
            )
        )

        # --------------------------------------------
        # 4. Lancer le Writing Agent
        # --------------------------------------------

        execution_result = self.writing_agent.run(
            objective=objective,
            questions=questions,
            evidence_catalog=evidence_catalog,
            available_facets_by_question=(
                available_facets_by_question
            ),
            max_retries=max_retries,
            max_revisions=max_revisions,
            max_actions=max_actions,
        )

        # --------------------------------------------
        # 5. Construire le résultat final
        # --------------------------------------------

        source_paper_ids = sorted(
            {
                evidence["paper_id"]
                for evidence in evidence_catalog
            }
        )

        return WritingWorkflowResult(
            project_id=extraction_result.project_id,
            execution_result=execution_result,
            evidence_count=len(evidence_catalog),
            source_paper_ids=source_paper_ids,
        )
