
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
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
from slrresearch.core.orchestration.trace_builder import (
    TraceTimelineEvent,
    build_execution_trace,
)
from slrresearch.repositories.orchestration_repository import (
    OrchestrationSessionNotFoundError,
    OrchestrationSessionRepository,
)
from slrresearch.repositories.project_repository import (
    ProjectNotFoundError,
    ProjectRepository,
)
from slrresearch.schemas.project import Project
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
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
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
    project_id: str | None = None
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


class OrchestrationEditQuestionsRequest(BaseModel):
    questions_text: str = Field(min_length=1)


class OrchestrationEditCriteriaRequest(BaseModel):
    inclusion_criteria: list[str] = Field(min_length=1)
    exclusion_criteria: list[str] = Field(min_length=1)
    inclusion_terms: list[str] = Field(default_factory=list)
    exclusion_terms: list[str] = Field(default_factory=list)


class OrchestrationSessionSummary(BaseModel):
    session_id: str
    project_id: str | None = None
    topic: str
    objective: str
    status: SLRExecutionStatus
    current_step: OrchestrationStep
    next_step: OrchestrationStep | None = None
    is_running: bool = False
    created_at: datetime
    updated_at: datetime
    error_message: str | None = None


class OrchestrationTraceResponse(BaseModel):
    session_id: str
    status: SLRExecutionStatus
    current_step: OrchestrationStep
    next_step: OrchestrationStep | None = None
    is_running: bool = False
    events: list[TraceTimelineEvent] = Field(default_factory=list)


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
_project_repository = ProjectRepository()
_orchestration_repository = OrchestrationSessionRepository()
_session_snapshots: dict[str, SLRState] = {}
_session_configs: dict[str, dict[str, Any]] = {}
_session_threads: dict[str, Thread] = {}
_session_locks: dict[str, RLock] = {}
_snapshot_lock = RLock()

_REQUIRED_WORKER_STEPS = (
    OrchestrationStep.RESEARCH_QUESTIONS,
    OrchestrationStep.QUERY_CONSTRUCTION,
    OrchestrationStep.SCREENING_CRITERIA,
    OrchestrationStep.SEARCH,
    OrchestrationStep.SCREENING,
    OrchestrationStep.FULL_TEXT_ELIGIBILITY,
    OrchestrationStep.RAG_EXTRACTION,
    OrchestrationStep.WRITING,
    OrchestrationStep.QUALITY,
)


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
    eligibility_model = build_model(
        settings,
        timeout=180,
        num_ctx=4096 if settings.provider == "ollama" else None,
    )
    download_agent = DownloadEligibilityAgent(
        model=eligibility_model,
        provider=settings.provider,
    )
    quality_model = build_model(
        settings,
        timeout=180,
        num_ctx=8192 if settings.provider == "ollama" else None,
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
            QualityAgent(model=quality_model, provider=settings.provider)
        ),
    ]
    return Orchestrator(
        supervisor=Supervisor(),
        worker_registry=build_worker_registry(workers),
        max_steps=request.max_worker_executions,
    )


def _get_session_lock(session_id: str) -> RLock:
    with _orchestration_sessions_lock:
        lock = _session_locks.get(session_id)
        if lock is None:
            lock = RLock()
            _session_locks[session_id] = lock
        return lock


def _is_session_running(session_id: str) -> bool:
    with _snapshot_lock:
        thread = _session_threads.get(session_id)
        return thread is not None and thread.is_alive()


def _ensure_not_running(session_id: str) -> None:
    if _is_session_running(session_id):
        raise HTTPException(
            status_code=409,
            detail="Une exécution est déjà en cours pour cette session.",
        )


def _resolve_and_persist_project(request: OrchestrationStartRequest) -> str:
    requested_id = (request.project_id or "").strip()
    if requested_id:
        if Path(requested_id).name != requested_id:
            raise ValueError("Identifiant de projet invalide.")
        try:
            project = _project_repository.get(requested_id)
            project.topic = request.topic
            project.objective = request.objective
            project.context = request.context
            project.status = SLRExecutionStatus.IN_PROGRESS.value
            project.updated_at = datetime.now(timezone.utc)
            _project_repository.update(project)
        except ProjectNotFoundError:
            project = Project(
                project_id=requested_id,
                topic=request.topic,
                objective=request.objective,
                context=request.context,
                status=SLRExecutionStatus.IN_PROGRESS.value,
            )
            _project_repository.create(project)
        return project.project_id

    project = Project(
        topic=request.topic,
        objective=request.objective,
        context=request.context,
        status=SLRExecutionStatus.IN_PROGRESS.value,
    )
    _project_repository.create(project)
    return project.project_id


def _sync_project_status(state: SLRState) -> None:
    project_id = (state.project_id or "").strip()
    if not project_id or Path(project_id).name != project_id:
        return
    try:
        project = _project_repository.get(project_id)
        project.status = state.status.value
        project.updated_at = state.updated_at
        _project_repository.update(project)
    except ProjectNotFoundError:
        return


def _persist_session_state(
    state: SLRState,
    config: dict[str, Any] | None = None,
) -> SLRState:
    snapshot = state.model_copy(deep=True)
    with _snapshot_lock:
        _session_snapshots[snapshot.session_id] = snapshot
        if config is not None:
            _session_configs[snapshot.session_id] = dict(config)
        saved_config = _session_configs.get(snapshot.session_id)
    _orchestration_repository.save(snapshot, config=saved_config)
    _sync_project_status(snapshot)
    return snapshot


def _attach_state_callback(
    orchestrator: Orchestrator,
    config: dict[str, Any],
) -> None:
    if not hasattr(orchestrator, "on_state_change"):
        return

    def _on_state_change(updated_state: SLRState) -> None:
        _persist_session_state(updated_state, config=config)

    orchestrator.on_state_change = _on_state_change


def _verify_orchestrator_ready(orchestrator: Orchestrator) -> None:
    if not callable(getattr(orchestrator, "resume", None)):
        raise HTTPException(
            status_code=409,
            detail="L'orchestrateur ne prend pas en charge la reprise.",
        )
    registry = getattr(orchestrator, "worker_registry", None)
    if registry is not None:
        missing = [
            step.value
            for step in _REQUIRED_WORKER_STEPS
            if not registry.has_worker(step)
        ]
        if missing:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Impossible de reconstruire l'orchestrateur : workers "
                    f"manquants {missing}."
                ),
            )


def _build_start_request_from_persisted(
    state: SLRState,
    config: dict[str, Any],
) -> OrchestrationStartRequest:
    payload = {
        **config,
        "project_id": state.project_id,
        "topic": state.topic,
        "objective": state.objective,
        "context": state.context,
        "max_retries": config.get("max_retries", state.max_retries),
        "max_revisions": config.get("max_revisions", state.max_revisions),
    }
    return OrchestrationStartRequest.model_validate(payload)


def _get_orchestration_session(
    session_id: str,
) -> tuple[SLRState, Orchestrator]:
    with _orchestration_sessions_lock:
        session = _orchestration_sessions.get(session_id)
        if session is not None:
            return session

    try:
        persisted = _orchestration_repository.get(session_id)
    except (OrchestrationSessionNotFoundError, ValueError) as error:
        raise HTTPException(
            status_code=404,
            detail="Session d'orchestration introuvable.",
        ) from error

    start_request = _build_start_request_from_persisted(
        persisted.state,
        persisted.config,
    )
    orchestrator = _build_orchestrator(persisted.state, start_request)
    _verify_orchestrator_ready(orchestrator)
    _attach_state_callback(orchestrator, persisted.config)

    with _orchestration_sessions_lock:
        _orchestration_sessions[session_id] = (persisted.state, orchestrator)
    with _snapshot_lock:
        _session_snapshots[session_id] = persisted.state.model_copy(deep=True)
        _session_configs[session_id] = dict(persisted.config)

    return persisted.state, orchestrator


def _get_session_snapshot(session_id: str) -> SLRState:
    with _snapshot_lock:
        snapshot = _session_snapshots.get(session_id)
        if snapshot is not None and _is_session_running(session_id):
            return snapshot.model_copy(deep=True)

    state, _ = _get_orchestration_session(session_id)
    return state.model_copy(deep=True)


def _launch_background_execution(
    session_id: str,
    state: SLRState,
    orchestrator: Orchestrator,
    config: dict[str, Any],
    *,
    resume_mode: bool,
) -> SLRState:
    started_event = Event()
    original_callback = getattr(orchestrator, "on_state_change", None)

    def _background_callback(updated_state: SLRState) -> None:
        _persist_session_state(updated_state, config=config)
        started_event.set()
        if original_callback is not None and original_callback is not _background_callback:
            pass

    if hasattr(orchestrator, "on_state_change"):
        orchestrator.on_state_change = _background_callback

    def _runner() -> None:
        session_lock = _get_session_lock(session_id)
        try:
            with session_lock:
                if resume_mode:
                    if state.status == SLRExecutionStatus.WAITING_FOR_HUMAN:
                        orchestrator.resume(state)
                    else:
                        orchestrator.run(state)
                else:
                    orchestrator.run(state)
                _persist_session_state(state, config=config)
        except Exception as error:
            state.status = SLRExecutionStatus.FAILED
            error_record = OrchestrationError(
                step=state.current_step,
                message=f"Erreur d'exécution asynchrone : {error}",
                error_type="background_execution_error",
                attempt=state.retry_counts.get(state.current_step, 0) + 1,
            )
            state.error = error_record
            state.errors.append(error_record)
            if state.current_step not in state.failed_steps:
                state.failed_steps.append(state.current_step)
            state.next_step = None
            state.updated_at = datetime.now(timezone.utc)
            _persist_session_state(state, config=config)
        finally:
            started_event.set()
            with _snapshot_lock:
                _session_threads.pop(session_id, None)

    thread = Thread(
        target=_runner,
        name=f"slr-orchestrator-{session_id[:8]}",
        daemon=True,
    )
    with _snapshot_lock:
        _session_threads[session_id] = thread
    thread.start()
    started_event.wait(timeout=0.05)
    return _get_session_snapshot(session_id)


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
def start_orchestration(
    request: OrchestrationStartRequest,
    async_run: bool = Query(
        default=False,
        description="Exécuter l'orchestration en arrière-plan pour permettre le suivi par polling.",
    ),
):
    try:
        resolved_project_id = _resolve_and_persist_project(request)
        config = request.model_dump(mode="json")
        config["project_id"] = resolved_project_id

        state = SLRState(
            project_id=resolved_project_id,
            topic=request.topic,
            objective=request.objective,
            context=request.context,
            max_retries=request.max_retries,
            max_revisions=request.max_revisions,
        )
        orchestrator = _build_orchestrator(state, request)
        _attach_state_callback(orchestrator, config)

        with _orchestration_sessions_lock:
            _orchestration_sessions[state.session_id] = (
                state,
                orchestrator,
            )
        _persist_session_state(state, config=config)

        if async_run:
            return _launch_background_execution(
                state.session_id,
                state,
                orchestrator,
                config,
                resume_mode=False,
            )

        with _get_session_lock(state.session_id):
            orchestrator.run(state)
            _persist_session_state(state, config=config)
        return state
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Impossible de démarrer l'orchestration : {error}",
        ) from error


@app.get(
    "/api/orchestration/sessions",
    response_model=list[OrchestrationSessionSummary],
)
def list_orchestration_sessions():
    summaries: dict[str, OrchestrationSessionSummary] = {}

    for persisted in _orchestration_repository.list_all():
        st = persisted.state
        summaries[st.session_id] = OrchestrationSessionSummary(
            session_id=st.session_id,
            project_id=st.project_id,
            topic=st.topic,
            objective=st.objective,
            status=st.status,
            current_step=st.current_step,
            next_step=st.next_step,
            is_running=_is_session_running(st.session_id),
            created_at=st.created_at,
            updated_at=st.updated_at,
            error_message=st.error.message if st.error is not None else None,
        )

    with _orchestration_sessions_lock:
        memory_items = list(_orchestration_sessions.items())

    for session_id, (st, _) in memory_items:
        snapshot = _session_snapshots.get(session_id) or st
        summaries[session_id] = OrchestrationSessionSummary(
            session_id=snapshot.session_id,
            project_id=snapshot.project_id,
            topic=snapshot.topic,
            objective=snapshot.objective,
            status=snapshot.status,
            current_step=snapshot.current_step,
            next_step=snapshot.next_step,
            is_running=_is_session_running(session_id),
            created_at=snapshot.created_at,
            updated_at=snapshot.updated_at,
            error_message=(
                snapshot.error.message if snapshot.error is not None else None
            ),
        )

    return sorted(
        summaries.values(),
        key=lambda item: item.updated_at,
        reverse=True,
    )


@app.get(
    "/api/orchestration/{session_id}",
    response_model=SLRState,
)
def get_orchestration_state(session_id: str):
    return _get_session_snapshot(session_id)


@app.get(
    "/api/orchestration/{session_id}/trace",
    response_model=OrchestrationTraceResponse,
)
def get_orchestration_trace(session_id: str):
    snapshot = _get_session_snapshot(session_id)
    return OrchestrationTraceResponse(
        session_id=snapshot.session_id,
        status=snapshot.status,
        current_step=snapshot.current_step,
        next_step=snapshot.next_step,
        is_running=_is_session_running(session_id),
        events=build_execution_trace(snapshot),
    )


@app.put(
    "/api/orchestration/{session_id}/questions/edit",
    response_model=SLRState,
)
def edit_orchestration_questions(
    session_id: str,
    request: OrchestrationEditQuestionsRequest,
):
    _ensure_not_running(session_id)
    with _get_session_lock(session_id):
        state, _ = _get_orchestration_session(session_id)
        _require_human_review(state, OrchestrationStep.RESEARCH_QUESTIONS)
        if state.human_question_approval != HumanApprovalStatus.PENDING:
            raise HTTPException(
                status_code=409,
                detail="Les questions ont déjà reçu une décision humaine.",
            )

        review = HumanReview(
            original_questions=list(state.generated_questions),
            questions=list(
                state.validated_questions or state.generated_questions
            ),
            status="pending",
        )
        try:
            research_question_workflow.edit_questions(
                review,
                request.questions_text,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

        state.validated_questions = list(review.questions)
        state.modified_questions = list(review.questions)
        recovering_invalid_output = (
            state.output_validation_issue is not None
            and state.output_validation_issue.step
            == OrchestrationStep.RESEARCH_QUESTIONS
        )
        if recovering_invalid_output:
            state.output_validation_issue = None
        if (
            state.error is not None
            and state.error.step == OrchestrationStep.RESEARCH_QUESTIONS
        ):
            state.error = None
        if OrchestrationStep.RESEARCH_QUESTIONS in state.failed_steps:
            state.failed_steps.remove(OrchestrationStep.RESEARCH_QUESTIONS)
        if recovering_invalid_output:
            state.human_review_history.append(
                HumanReviewRecord(
                    step=OrchestrationStep.RESEARCH_QUESTIONS,
                    decision="corrected",
                    reason=(
                        "The researcher corrected questions after output "
                        "validation retries were exhausted."
                    ),
                )
            )
        state.updated_at = datetime.now(timezone.utc)
        _persist_session_state(state)
        return state


@app.post(
    "/api/orchestration/{session_id}/questions/review",
    response_model=SLRState,
)
def review_orchestration_questions(
    session_id: str,
    request: QuestionHumanReviewRequest,
):
    _ensure_not_running(session_id)
    with _get_session_lock(session_id):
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
        state.updated_at = datetime.now(timezone.utc)
        _persist_session_state(state)
        return state


@app.put(
    "/api/orchestration/{session_id}/criteria/edit",
    response_model=SLRState,
)
def edit_orchestration_criteria(
    session_id: str,
    request: OrchestrationEditCriteriaRequest,
):
    _ensure_not_running(session_id)
    with _get_session_lock(session_id):
        state, _ = _get_orchestration_session(session_id)
        _require_human_review(state, OrchestrationStep.SCREENING_CRITERIA)
        if state.human_criteria_approval != HumanApprovalStatus.PENDING:
            raise HTTPException(
                status_code=409,
                detail="Les critères ont déjà reçu une décision humaine.",
            )
        if state.screening_criteria is None:
            if (
                state.output_validation_issue is None
                or state.output_validation_issue.step
                != OrchestrationStep.SCREENING_CRITERIA
            ):
                raise HTTPException(
                    status_code=422,
                    detail="Aucun critère initial à corriger n'est disponible.",
                )
            try:
                state.screening_criteria = ScreeningCriteria(
                    inclusion_criteria=request.inclusion_criteria,
                    exclusion_criteria=request.exclusion_criteria,
                    inclusion_terms=request.inclusion_terms,
                    exclusion_terms=request.exclusion_terms,
                )
            except ValueError as error:
                raise HTTPException(
                    status_code=422,
                    detail=str(error),
                ) from error

            state.output_validation_issue = None
            if (
                state.error is not None
                and state.error.step == OrchestrationStep.SCREENING_CRITERIA
            ):
                state.error = None
            if OrchestrationStep.SCREENING_CRITERIA in state.failed_steps:
                state.failed_steps.remove(
                    OrchestrationStep.SCREENING_CRITERIA
                )
            state.human_review_history.append(
                HumanReviewRecord(
                    step=OrchestrationStep.SCREENING_CRITERIA,
                    decision="corrected",
                    reason=(
                        "The researcher entered criteria after output "
                        "validation retries were exhausted."
                    ),
                )
            )
        else:
            criteria_workflow = CriteriaGenerationWorkflow()
            review = criteria_workflow.start_review(state.screening_criteria)
            try:
                criteria_workflow.edit_criteria(
                    review,
                    inclusion_criteria=request.inclusion_criteria,
                    exclusion_criteria=request.exclusion_criteria,
                    inclusion_terms=request.inclusion_terms,
                    exclusion_terms=request.exclusion_terms,
                )
            except ValueError as error:
                raise HTTPException(
                    status_code=422,
                    detail=str(error),
                ) from error
            state.screening_criteria = review.criteria.model_copy(deep=True)

        state.updated_at = datetime.now(timezone.utc)
        _persist_session_state(state)
        return state


@app.post(
    "/api/orchestration/{session_id}/criteria/review",
    response_model=SLRState,
)
def review_orchestration_criteria(
    session_id: str,
    request: CriteriaHumanReviewRequest,
):
    _ensure_not_running(session_id)
    with _get_session_lock(session_id):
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
        state.updated_at = datetime.now(timezone.utc)
        _persist_session_state(state)
        return state


@app.post(
    "/api/orchestration/{session_id}/screening/review",
    response_model=SLRState,
)
def review_orchestration_screening(
    session_id: str,
    request: PapersHumanReviewRequest,
):
    _ensure_not_running(session_id)
    with _get_session_lock(session_id):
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
        state.updated_at = datetime.now(timezone.utc)
        _persist_session_state(state)
        return state


@app.post(
    "/api/orchestration/{session_id}/eligibility/review",
    response_model=SLRState,
)
def review_orchestration_eligibility(
    session_id: str,
    request: PapersHumanReviewRequest,
):
    _ensure_not_running(session_id)
    with _get_session_lock(session_id):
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
                or not updated_papers[paper_id].extraction.full_text.strip()
            )
        ]
        if unusable_inclusions:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Inclusion impossible sans texte exploitable extrait : "
                    f"{sorted(unusable_inclusions)}"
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
        state.updated_at = datetime.now(timezone.utc)
        _persist_session_state(state)
        return state


@app.post(
    "/api/orchestration/{session_id}/resume",
    response_model=SLRState,
)
def resume_orchestration(
    session_id: str,
    async_run: bool = Query(
        default=False,
        description="Reprendre l'orchestration en arrière-plan pour permettre le suivi par polling.",
    ),
):
    _ensure_not_running(session_id)
    state, orchestrator = _get_orchestration_session(session_id)
    _verify_orchestrator_ready(orchestrator)

    if state.status == SLRExecutionStatus.WAITING_FOR_HUMAN:
        if not _human_review_is_resolved(state):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Enregistrez d'abord une décision humaine via la route "
                    "de revue correspondant à l'étape en attente."
                ),
            )
        resume_mode = True
    elif state.status == SLRExecutionStatus.IN_PROGRESS:
        # Permet la reprise d'une session interrompue après redémarrage du serveur.
        resume_mode = False
    else:
        raise HTTPException(
            status_code=409,
            detail="La session n'attend pas de validation humaine.",
        )

    config = _session_configs.get(session_id, {})
    _attach_state_callback(orchestrator, config)

    if async_run:
        return _launch_background_execution(
            session_id,
            state,
            orchestrator,
            config,
            resume_mode=resume_mode,
        )

    with _get_session_lock(session_id):
        if resume_mode:
            result = _resume_orchestration(state, orchestrator)
        else:
            result = orchestrator.run(state)
        _persist_session_state(result, config=config)
        return result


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


_frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
if _frontend_dir.is_dir():
    app.mount(
        "/ui",
        StaticFiles(directory=str(_frontend_dir), html=True),
        name="frontend",
    )
