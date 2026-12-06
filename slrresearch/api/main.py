
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from slrresearch.config import Settings, build_model
from slrresearch.agents.quality_agent import QualityAgent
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
)
from slrresearch.schemas.quality import QualityReport
from slrresearch.agents.writing_agent import WritingAgent
from slrresearch.workflows.extraction_workflow import (
    ExtractionWorkflow,
    ExtractionWorkflowResult,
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
