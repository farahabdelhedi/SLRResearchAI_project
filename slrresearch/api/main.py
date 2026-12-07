
from threading import RLock
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from slrresearch.config import Settings, build_model
from slrresearch.agents.quality_agent import QualityAgent
from slrresearch.agents.criteria_generation_agent import (
    CriteriaGenerationAgent,
)
from slrresearch.agents.download_eligibility_agent import (
    DownloadEligibilityAgent,
)
from slrresearch.agents.research_question_agent import ResearchQuestionAgent
from slrresearch.workflows.research_question_workflow import (
    ResearchQuestionWorkflow,
)
from slrresearch.agents.technology_extraction_agent import (
    TechnologyExtractionAgent,
)
from slrresearch.workflows.query_construction_workflow import (
    QueryConstructionWorkflow,
)
from slrresearch.agents.search_execution_agent import SearchExecutionAgent
from slrresearch.schemas.query_construction import QueryConstructionResult

from slrresearch.api.session_store import create_session, get_session
from fastapi.middleware.cors import CORSMiddleware
from slrresearch.agents.llm_screening_agent import LLMScreeningAgent
from slrresearch.agents.screening_agent import ScreeningAgent
from slrresearch.schemas.screening import ScreeningCriteria
from slrresearch.core.react.contracts import PaperRecord
from slrresearch.agents.facet_generation_agent import (
    FacetGenerationAgent,
)
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.rag.embedding_factory import build_embedding_provider
from slrresearch.rag.vector_store import QdrantVectorStore
from slrresearch.workflows.writing_workflow import (
    WritingWorkflow,
    WritingWorkflowResult,
)
from slrresearch.schemas.download_eligibility import (
    DownloadEligibilityResult,
    FullTextEligibilityDecision,
)
from slrresearch.schemas.quality import QualityReport
from slrresearch.agents.writing_agent import WritingAgent
from slrresearch.workflows.extraction_workflow import (
    ExtractionWorkflow,
    ExtractionWorkflowResult,
)
from slrresearch.workflows.criteria_generation_workflow import (
    CriteriaGenerationWorkflow,
)
from slrresearch.workflows.research_question_workflow import HumanReview
from slrresearch.core.orchestration import (
    CriteriaGenerationWorker,
    FullTextEligibilityWorker,
    HumanApprovalStatus,
    HumanReviewRecord,
    OrchestrationError,
    OrchestrationStep,
    Orchestrator,
    QueryConstructionWorker,
    RAGExtractionWorker,
    ResearchQuestionsWorker,
    ScreeningWorker,
    SearchWorker,
    SLRExecutionStatus,
    SLRState,
    Supervisor,
    WritingWorker,
    QualityWorker,
    build_worker_registry,
)

app = FastAPI(
    title="SLRResearchAI API",
    description="API de génération et validation des questions de recherche.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# Initialisation du modèle et de l'agent
settings = Settings()
model = build_model(settings)

research_question_agent = ResearchQuestionAgent(
    model=model,
    provider=settings.provider,
)

# Initialisation du workflow de construction des requêtes
technology_extraction_agent = TechnologyExtractionAgent(
    model=model
)

query_construction_workflow = QueryConstructionWorkflow(
    technology_agent=technology_extraction_agent
)

# Initialisation du workflow humain
research_question_workflow = ResearchQuestionWorkflow(
    agent=research_question_agent
)
# Initialisation du Search Execution Agent
search_execution_agent = SearchExecutionAgent(model=model)

# Initialisation du Screening Agent
llm_screening_agent = LLMScreeningAgent(
    model=model,
    provider=settings.provider,
)

screening_agent = ScreeningAgent(
    llm_agent=llm_screening_agent,
)

class ResearchQuestionRequest(BaseModel):
    topic: str
    objective: str
    context: str = ""

class SessionRequest(BaseModel):
    session_id: str

class EditQuestionsRequest(BaseModel):
    session_id: str
    questions_text: str
class SearchExecutionRequest(BaseModel):
    objective: str
    query_result: QueryConstructionResult
    max_steps: int = 5
    target_papers: int = 10
class ScreeningRequest(BaseModel):
    papers: list[PaperRecord]
    criteria: ScreeningCriteria
class FacetGenerationRequest(BaseModel):
    questions: list[ResearchQuestion] = Field(min_length=1)
class ExtractionWorkflowRequest(BaseModel):
    project_id: str = Field(min_length=1)
    download_result: DownloadEligibilityResult
    questions: list[ResearchQuestion] = Field(min_length=1)
    top_k: int = Field(default=5, ge=1)
    max_iterations: int = Field(default=3, ge=1, le=5)
    chunk_size: int = Field(default=400, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)


class WritingWorkflowRequest(BaseModel):
    objective: str = Field(min_length=1)
    questions: list[ResearchQuestion] = Field(min_length=1)
    extraction_result: dict

    max_retries: int = Field(default=1, ge=0)
    max_revisions: int = Field(default=1, ge=0)
    max_actions: int = Field(default=10, ge=1)
    include_quality: bool = Field(
        default=False,
        description=(
            "Évaluer le résultat avec le QualityAgent après la rédaction. "
            "Désactivé par défaut pour éviter un appel LLM supplémentaire."
        ),
    )


class WritingExecutionResponse(WritingWorkflowResult):
    quality_report: QualityReport | None = None


class OrchestrationStartRequest(BaseModel):
    project_id: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    context: str = ""
    max_worker_executions: int = Field(default=100, ge=1, le=500)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_revisions: int = Field(default=2, ge=0, le=10)
    search_max_steps: int = Field(default=5, ge=1, le=20)
    target_papers: int = Field(default=10, ge=1, le=100)
    rag_top_k: int = Field(default=5, ge=1)
    rag_max_iterations: int = Field(default=3, ge=1, le=5)
    chunk_size: int = Field(default=400, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)


class QuestionHumanReviewRequest(BaseModel):
    approve: bool
    questions: list[ResearchQuestion] | None = None
    reason: str = ""


class CriteriaHumanReviewRequest(BaseModel):
    approve: bool
    criteria: ScreeningCriteria | None = None
    reason: str = ""


class PaperHumanDecision(BaseModel):
    paper_id: str = Field(min_length=1)
    decision: Literal["include", "exclude"]
    reason: str = Field(min_length=1)


class PapersHumanReviewRequest(BaseModel):
    decisions: list[PaperHumanDecision] = Field(min_length=1)


_orchestration_sessions: dict[str, tuple[SLRState, Orchestrator]] = {}
_orchestration_sessions_lock = RLock()


class _LazyEmbeddingProvider:
    def __init__(self) -> None:
        self._provider = None

    def _get_provider(self):
        if self._provider is None:
            self._provider = build_embedding_provider(settings)
        return self._provider

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._get_provider().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._get_provider().embed_query(text)


def _build_orchestrator(
    state: SLRState,
    request: OrchestrationStartRequest,
) -> Orchestrator:
    criteria_agent = CriteriaGenerationAgent(
        model=model,
        provider=settings.provider,
    )
    download_agent = DownloadEligibilityAgent(
        model=model,
        provider=settings.provider,
    )
    extraction_workflow = ExtractionWorkflow(
        model=model,
        embedding_provider=_LazyEmbeddingProvider(),
        vector_store=QdrantVectorStore(),
        project_id=state.project_id or request.project_id,
        top_k=request.rag_top_k,
        max_iterations=request.rag_max_iterations,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )
    writing_workflow = WritingWorkflow(
        writing_agent=WritingAgent(
            model=model,
            provider=settings.provider,
        )
    )

    workers = [
        ResearchQuestionsWorker(
            research_question_agent,
            research_question_workflow,
        ),
        QueryConstructionWorker(query_construction_workflow),
        CriteriaGenerationWorker(
            criteria_agent,
            CriteriaGenerationWorkflow(),
        ),
        SearchWorker(
            search_execution_agent,
            max_steps=request.search_max_steps,
            target_papers=request.target_papers,
        ),
        ScreeningWorker(screening_agent),
        FullTextEligibilityWorker(download_agent),
        RAGExtractionWorker(extraction_workflow),
        WritingWorker(writing_workflow),
        QualityWorker(
            QualityAgent(model=model, provider=settings.provider)
        ),
    ]
    return Orchestrator(
        supervisor=Supervisor(),
        worker_registry=build_worker_registry(workers),
        max_steps=request.max_worker_executions,
    )


def _get_orchestration_session(
    session_id: str,
) -> tuple[SLRState, Orchestrator]:
    session = _orchestration_sessions.get(session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session d'orchestration introuvable.",
        )
    return session


def _require_human_review(
    state: SLRState,
    expected_step: OrchestrationStep,
) -> None:
    if (
        state.status != SLRExecutionStatus.WAITING_FOR_HUMAN
        or state.current_step != expected_step
    ):
        raise HTTPException(
            status_code=409,
            detail=(
                f"La session n'attend pas une validation pour "
                f"{expected_step.value}."
            ),
        )


def _resume_orchestration(
    state: SLRState,
    orchestrator: Orchestrator,
) -> SLRState:
    try:
        return orchestrator.resume(state)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _human_review_is_resolved(state: SLRState) -> bool:
    if state.current_step == OrchestrationStep.RESEARCH_QUESTIONS:
        return state.human_question_approval != HumanApprovalStatus.PENDING
    if state.current_step == OrchestrationStep.SCREENING_CRITERIA:
        return state.human_criteria_approval in {
            HumanApprovalStatus.APPROVED,
            HumanApprovalStatus.REJECTED,
        }
    if state.current_step == OrchestrationStep.SCREENING:
        return (
            state.screening_result is not None
            and not state.screening_result.human_review_queue
        )
    if state.current_step == OrchestrationStep.FULL_TEXT_ELIGIBILITY:
        return (
            state.download_eligibility is not None
            and not state.download_eligibility.human_review_queue
        )
    return False


@app.get("/")
def home():
    return {
        "message": "Bienvenue dans l'API SLRResearchAI",
        "status": "running",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ResearchQuestionAgent",
    }


@app.post("/api/orchestration/start", response_model=SLRState)
def start_orchestration(request: OrchestrationStartRequest):
    try:
        state = SLRState(
            project_id=request.project_id,
            topic=request.topic,
            objective=request.objective,
            context=request.context,
            max_retries=request.max_retries,
            max_revisions=request.max_revisions,
        )
        orchestrator = _build_orchestrator(state, request)
        with _orchestration_sessions_lock:
            _orchestration_sessions[state.session_id] = (
                state,
                orchestrator,
            )
            orchestrator.run(state)
        return state
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Impossible de démarrer l'orchestration : {error}",
        ) from error


@app.get(
    "/api/orchestration/{session_id}",
    response_model=SLRState,
)
def get_orchestration_state(session_id: str):
    with _orchestration_sessions_lock:
        state, _ = _get_orchestration_session(session_id)
        return state


@app.post(
    "/api/orchestration/{session_id}/questions/review",
    response_model=SLRState,
)
def review_orchestration_questions(
    session_id: str,
    request: QuestionHumanReviewRequest,
):
    with _orchestration_sessions_lock:
        state, _ = _get_orchestration_session(session_id)
        _require_human_review(state, OrchestrationStep.RESEARCH_QUESTIONS)
        if state.human_question_approval != HumanApprovalStatus.PENDING:
            raise HTTPException(
                status_code=409,
                detail="Les questions ont déjà reçu une décision humaine.",
            )

        if request.approve:
            questions = (
                request.questions
                if request.questions is not None
                else state.validated_questions
            )
            review = HumanReview(
                original_questions=list(state.generated_questions),
                questions=list(questions),
            )
            try:
                research_question_workflow.approve(review)
                state.approved_questions = (
                    research_question_workflow.get_approved_questions(review)
                )
            except ValueError as error:
                raise HTTPException(
                    status_code=422,
                    detail=str(error),
                ) from error
            state.modified_questions = (
                list(review.questions)
                if review.questions != state.generated_questions
                else []
            )
            state.human_question_approval = HumanApprovalStatus.APPROVED
            decision = "approved"
        else:
            state.human_question_approval = HumanApprovalStatus.REJECTED
            state.question_rejection_reason = request.reason.strip() or None
            decision = "rejected"

        state.human_review_history.append(
            HumanReviewRecord(
                step=OrchestrationStep.RESEARCH_QUESTIONS,
                decision=decision,
                reason=request.reason,
            )
        )
        return state


@app.post(
    "/api/orchestration/{session_id}/criteria/review",
    response_model=SLRState,
)
def review_orchestration_criteria(
    session_id: str,
    request: CriteriaHumanReviewRequest,
):
    with _orchestration_sessions_lock:
        state, _ = _get_orchestration_session(session_id)
        _require_human_review(state, OrchestrationStep.SCREENING_CRITERIA)
        if state.human_criteria_approval != HumanApprovalStatus.PENDING:
            raise HTTPException(
                status_code=409,
                detail="Les critères ont déjà reçu une décision humaine.",
            )

        if request.approve:
            if request.criteria is not None:
                state.screening_criteria = request.criteria
            if state.screening_criteria is None:
                raise HTTPException(
                    status_code=422,
                    detail="Aucun critère à approuver n'est disponible.",
                )
            criteria_workflow = CriteriaGenerationWorkflow()
            review = criteria_workflow.start_review(
                state.screening_criteria
            )
            criteria_workflow.approve(review)
            state.screening_criteria = (
                criteria_workflow.get_approved_criteria(review)
            )
            state.human_criteria_approval = HumanApprovalStatus.APPROVED
            decision = "approved"
        else:
            state.human_criteria_approval = HumanApprovalStatus.REJECTED
            decision = "rejected"
            state.errors.append(
                OrchestrationError(
                    step=OrchestrationStep.SCREENING_CRITERIA,
                    message=(
                        request.reason.strip()
                        or "Les critères ont été rejetés par le chercheur."
                    ),
                    error_type="human_rejection",
                )
            )

        state.human_review_history.append(
            HumanReviewRecord(
                step=OrchestrationStep.SCREENING_CRITERIA,
                decision=decision,
                reason=request.reason,
            )
        )
        return state


@app.post(
    "/api/orchestration/{session_id}/screening/review",
    response_model=SLRState,
)
def review_orchestration_screening(
    session_id: str,
    request: PapersHumanReviewRequest,
):
    with _orchestration_sessions_lock:
        state, _ = _get_orchestration_session(session_id)
        _require_human_review(state, OrchestrationStep.SCREENING)
        result = state.screening_result
        if result is None or not result.human_review_queue:
            raise HTTPException(
                status_code=409,
                detail="Aucun article n'attend de décision de screening.",
            )

        decisions = {item.paper_id: item for item in request.decisions}
        if len(decisions) != len(request.decisions):
            raise HTTPException(
                status_code=422,
                detail="La liste contient des paper_id en double.",
            )
        pending_ids = set(result.human_review_queue)
        if set(decisions) != pending_ids:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Une décision est requise pour chaque article en attente, "
                    "sans article supplémentaire."
                ),
            )

        comparisons = {
            comparison.paper_id: comparison
            for comparison in result.title_abstract_decisions
        }
        missing_comparisons = pending_ids - comparisons.keys()
        if missing_comparisons:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Résultats de screening introuvables pour : "
                    f"{sorted(missing_comparisons)}"
                ),
            )

        for paper_id, item in decisions.items():
            comparison = comparisons[paper_id]
            comparison.final_decision = item.decision
            comparison.needs_human_review = False
            state.human_review_history.append(
                HumanReviewRecord(
                    step=OrchestrationStep.SCREENING,
                    decision=item.decision,
                    subject_id=paper_id,
                    reason=item.reason,
                )
            )

        result.human_review_queue = []
        included_ids = {
            comparison.paper_id
            for comparison in result.title_abstract_decisions
            if comparison.final_decision == "include"
            and not comparison.needs_human_review
        }
        result.selected_papers = [
            paper
            for paper in result.deduplication.unique_papers
            if paper.id in included_ids
        ]
        return state


@app.post(
    "/api/orchestration/{session_id}/eligibility/review",
    response_model=SLRState,
)
def review_orchestration_eligibility(
    session_id: str,
    request: PapersHumanReviewRequest,
):
    with _orchestration_sessions_lock:
        state, _ = _get_orchestration_session(session_id)
        _require_human_review(
            state,
            OrchestrationStep.FULL_TEXT_ELIGIBILITY,
        )
        result = state.download_eligibility
        if result is None or not result.human_review_queue:
            raise HTTPException(
                status_code=409,
                detail="Aucun article n'attend de décision d'éligibilité.",
            )

        decisions = {item.paper_id: item for item in request.decisions}
        if len(decisions) != len(request.decisions):
            raise HTTPException(
                status_code=422,
                detail="La liste contient des paper_id en double.",
            )
        pending_ids = set(result.human_review_queue)
        if set(decisions) != pending_ids:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Une décision est requise pour chaque article en attente, "
                    "sans article supplémentaire."
                ),
            )

        papers = {
            paper.paper_id: paper
            for paper in result.papers
        }
        missing_papers = pending_ids - papers.keys()
        if missing_papers:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Résultats plein texte introuvables pour : "
                    f"{sorted(missing_papers)}"
                ),
            )

        updated_result = result.model_copy(deep=True)
        updated_papers = {
            paper.paper_id: paper
            for paper in updated_result.papers
        }
        unusable_inclusions = [
            paper_id
            for paper_id, item in decisions.items()
            if item.decision == "include"
            and (
                updated_papers[paper_id].extraction is None
                or not updated_papers[paper_id].extraction.success
            )
        ]
        if unusable_inclusions:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Inclusion impossible sans texte intégral extrait avec "
                    f"succès : {sorted(unusable_inclusions)}"
                ),
            )

        for paper_id, item in decisions.items():
            paper_result = updated_papers[paper_id]
            old_decision = paper_result.eligibility
            reasons = list(old_decision.reasons) if old_decision else []
            reasons.append(f"Décision humaine : {item.reason}")
            eligibility = FullTextEligibilityDecision(
                paper_id=paper_id,
                decision=item.decision,
                confidence=1.0,
                criterion_assessments=(
                    list(old_decision.criterion_assessments)
                    if old_decision
                    else []
                ),
                reasons=reasons,
                evidence=(
                    list(old_decision.evidence)
                    if old_decision
                    else []
                ),
                needs_human_review=False,
            )
            paper_result.eligibility = eligibility
            paper_result.status = "completed"
            paper_result.error = None

        updated_result.human_review_queue = []
        included_ids = {
            paper.paper_id
            for paper in updated_result.papers
            if paper.status == "completed"
            and paper.eligibility is not None
            and paper.eligibility.decision == "include"
        }
        excluded_ids = {
            paper.paper_id
            for paper in updated_result.papers
            if paper.status == "completed"
            and paper.eligibility is not None
            and paper.eligibility.decision == "exclude"
        }
        screened_papers = (
            state.screening_result.selected_papers
            if state.screening_result is not None
            else []
        )
        updated_result.included_papers = [
            paper for paper in screened_papers if paper.id in included_ids
        ]
        updated_result.excluded_papers = sorted(excluded_ids)
        state.download_eligibility = updated_result
        state.human_review_history.extend(
            HumanReviewRecord(
                step=OrchestrationStep.FULL_TEXT_ELIGIBILITY,
                decision=item.decision,
                subject_id=paper_id,
                reason=item.reason,
            )
            for paper_id, item in decisions.items()
        )
        return state


@app.post(
    "/api/orchestration/{session_id}/resume",
    response_model=SLRState,
)
def resume_orchestration(session_id: str):
    with _orchestration_sessions_lock:
        state, orchestrator = _get_orchestration_session(session_id)
        if state.status != SLRExecutionStatus.WAITING_FOR_HUMAN:
            raise HTTPException(
                status_code=409,
                detail="La session n'attend pas de validation humaine.",
            )
        if not _human_review_is_resolved(state):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Enregistrez d'abord une décision humaine via la route "
                    "de revue correspondant à l'étape en attente."
                ),
            )
        return _resume_orchestration(state, orchestrator)


@app.post("/api/research-questions/generate")
def generate_research_questions(request: ResearchQuestionRequest):
    try:
        # 1. Génération et validation automatique
        result = research_question_agent.run(
            topic=request.topic,
            objective=request.objective,
            context=request.context,
        )

        response = result.model_dump()

        # 2. Créer une session uniquement si les questions
        # ont passé la validation automatique
        if result.status in {"accepted", "repaired"}:
            review = research_question_workflow.start_review(result)
            session_id = create_session(review)

            response["session_id"] = session_id
            response["human_review_status"] = review.status
        else:
            response["session_id"] = None
            response["human_review_status"] = None

        return response

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la génération : {str(error)}",
        )

@app.post("/api/research-questions/approve")
def approve_research_questions(request: SessionRequest):
    try:
        # Retrouver la session
        review = get_session(request.session_id)

        # Accepter les questions sans les modifier
        research_question_workflow.approve(review)

        # Récupérer les questions approuvées
        approved_questions = (
            research_question_workflow.get_approved_questions(review)
        )

        return {
            "session_id": request.session_id,
            "status": review.status,
            "message": "Les questions ont été approuvées par l'utilisateur.",
            "questions": [
                question.model_dump()
                for question in approved_questions
            ],
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

@app.put("/api/research-questions/edit")
def edit_research_questions(request: EditQuestionsRequest):
    try:
        review = get_session(request.session_id)

        research_question_workflow.edit_questions(
            review,
            request.questions_text,
        )

        return {
            "session_id": request.session_id,
            "status": review.status,
            "message": "Les questions ont été modifiées et validées.",
            "questions": [
                question.model_dump()
                for question in review.questions
            ],
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

class RejectQuestionsRequest(BaseModel):
    session_id: str
    reason: str = ""


@app.post("/api/research-questions/reject")
def reject_research_questions(request: RejectQuestionsRequest):
    try:
        review = get_session(request.session_id)

        research_question_workflow.reject(
            review,
            request.reason,
        )

        return {
            "session_id": request.session_id,
            "status": review.status,
            "message": "Les questions ont été rejetées par l'utilisateur.",
            "rejection_reason": review.rejection_reason,
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
@app.post("/api/query-construction/generate")
def generate_queries(request: SessionRequest):
    try:
        # 1. Récupérer la session du chercheur
        review = get_session(request.session_id)

        # 2. Vérifier que les questions ont été approuvées
        approved_questions = (
            research_question_workflow.get_approved_questions(review)
        )

        # 3. Extraire les concepts et construire les requêtes
        result = query_construction_workflow.run(
            approved_questions
        )

        # 4. Retourner le résultat
        return {
            "session_id": request.session_id,
            "status": "success",
            "technologies": result.technologies,
            "domain_concepts": result.domain_concepts,
            "research_tasks": result.research_tasks,
            "queries": result.queries,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la construction des requêtes : {str(error)}",
        )
@app.post("/api/search/execute")
def execute_search(request: SearchExecutionRequest):
    try:
        result = search_execution_agent.run(
            objective=request.objective,
            query_result=request.query_result,
            max_steps=request.max_steps,
            target_papers=request.target_papers,
        )

        return result.model_dump()

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant l'exécution de la recherche : {str(error)}",
        )
@app.post("/api/screening/execute")
def execute_screening(request: ScreeningRequest):
    try:
        result = screening_agent.run(
            papers=request.papers,
            criteria=request.criteria,
        )

        return result.model_dump()

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant le screening : {str(error)}",
        )
@app.post("/api/facets/generate")
def generate_facets(request: FacetGenerationRequest):

    try:
        facet_agent = FacetGenerationAgent(model)

        facets_by_question = facet_agent.run(
            questions=request.questions
        )

        return {
            "status": "success",
            "facets_by_question": {
                question_id: [
                    facet.model_dump()
                    for facet in facets
                ]
                for question_id, facets
                in facets_by_question.items()
            }
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
@app.post("/api/extraction/execute")
def execute_extraction(request: ExtractionWorkflowRequest):

    try:
        # 1. Construire le fournisseur d'embeddings
        embedding_provider = build_embedding_provider(settings)

        # 2. Construire le Vector Store Qdrant
        vector_store = QdrantVectorStore()

        # 3. Initialiser le workflow Extraction
        extraction_workflow = ExtractionWorkflow(
            model=model,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            project_id=request.project_id,
            top_k=request.top_k,
            max_iterations=request.max_iterations,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )

        # 4. Exécuter le workflow complet
        result = extraction_workflow.run(
            download_result=request.download_result,
            questions=request.questions,
        )

        # 5. Retourner le résultat
        return result.model_dump()

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant l'extraction : {str(error)}",
        )



@app.post(
    "/api/writing/execute",
    response_model=WritingExecutionResponse,
    response_model_exclude_none=True,
)
def execute_writing(request: WritingWorkflowRequest):
    phase = "la rédaction"
    try:
        # 1. Reconstruire le résultat de l'extraction.
        extraction_result = ExtractionWorkflowResult.model_validate(
            request.extraction_result
        )

        # 2. Initialiser le Writing Agent.
        writing_agent = WritingAgent(
            model=model,
            provider=settings.provider,
        )

        # 3. Initialiser le Writing Workflow.
        writing_workflow = WritingWorkflow(
            writing_agent=writing_agent,
        )

        # 4. Exécuter la rédaction.
        result = writing_workflow.run(
            extraction_result=extraction_result,
            questions=request.questions,
            objective=request.objective,
            max_retries=request.max_retries,
            max_revisions=request.max_revisions,
            max_actions=request.max_actions,
        )

        # 5. Évaluer le résultat si demandé dans Swagger.
        response = result.model_dump(mode="json")
        if request.include_quality:
            phase = "l'évaluation qualité"
            required_question_ids = {
                question.identifier for question in request.questions
            }
            quality_agent = QualityAgent(
                model=model,
                provider=settings.provider,
            )
            quality_report = quality_agent.evaluate(
                report=result.execution_result,
                evidence_catalog=WritingWorkflow._build_evidence_catalog(
                    extraction_result=extraction_result,
                    required_question_ids=required_question_ids,
                ),
                questions=request.questions,
                objective=request.objective,
                project_id=result.project_id,
                available_facets_by_question=(
                    WritingWorkflow._build_available_facets(
                        extraction_result=extraction_result,
                        required_question_ids=required_question_ids,
                    )
                ),
            )
            response["quality_report"] = quality_report.model_dump(
                mode="json"
            )

        return response

    except ValueError as error:
        if phase != "la rédaction":
            raise HTTPException(
                status_code=500,
                detail=f"Erreur pendant {phase} : {str(error)}",
            )
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant {phase} : {str(error)}",
        )
