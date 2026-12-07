# SLRResearchAI

**An AI-powered Multi-Agent System for Automating Systematic Literature Reviews (SLR).**

SLRResearchAI aims to simplify and automate the main stages of a Systematic Literature Review through a modular architecture based on specialized AI agents.

The system supports researchers throughout the literature review process, from defining research questions and constructing search queries to retrieving scientific papers, screening studies, and evaluating full-text eligibility.

---

## Project Overview

Systematic Literature Reviews require significant time and effort, particularly when researchers need to formulate research questions, search multiple scientific databases, screen papers, and assess their eligibility.

SLRResearchAI addresses these challenges through specialized agents with clearly defined responsibilities.

The project follows a modular and extensible architecture. Each agent can be developed, tested, and improved independently, while future orchestration will coordinate the complete workflow.

## Architecture

| Agent / Component | Responsibility | Status |
|---|---|---|
| Research Question Agent | Generate, validate, and refine research questions | Implemented |
| Criteria Generation Agent | Generate inclusion and exclusion criteria | Implemented |
| Query Construction Agent | Extract research concepts and build Boolean queries | Implemented |
| Search Execution Agent | Search scientific databases using a controlled ReAct architecture | Implemented |
| Deduplication | Identify and manage duplicate paper records | Implemented |
| Screening Agent | Screen papers based on titles, abstracts, and research criteria | Implemented |
| Download Eligibility Agent | Retrieve, download, validate, and extract PDF full texts | Implemented |
| Full-text Eligibility Evaluator | Evaluate papers against inclusion and exclusion criteria | Implemented |
| Information Extraction Agent | Extract structured information from eligible studies | Planned |
| Writing Agent | Assist in generating the SLR document | Planned |
| Quality Agent | Evaluate the quality and consistency of the review | Planned |
| Central Orchestrator | Coordinate agents and manage shared workflow state | Implemented (Swagger API) |

## Current Workflow

### 1. Research Question Generation

- Generate research questions using an LLM.
- Validate their structure.
- Attempt automatic repair when validation fails.
- Allow the researcher to edit, approve, or reject the questions.
- Support manual research question submission.

### 2. Criteria Generation

- Generate inclusion and exclusion criteria from the research objective and approved questions.
- Structure the criteria for use during the screening process.

### 3. Query Construction

- Extract technologies, domain concepts, and research tasks.
- Generate Boolean search queries for scientific databases.

### 4. Scientific Search

- Execute searches using a controlled ReAct architecture.
- Select among authorized scientific search tools.
- Integrate multiple scientific sources:
  - OpenAlex
  - Crossref
  - Semantic Scholar
- Collect and merge scientific paper records.
- Track actions, observations, errors, and execution status.

### 5. Deduplication

- Identify duplicate scientific paper records.
- Prepare a deduplicated collection of papers for screening.

### 6. Title and Abstract Screening

- Evaluate papers according to screening criteria.
- Assess title and abstract information.
- Produce screening decisions and criterion assessments.
- Identify papers requiring human review.

### 7. PDF Retrieval and Full-text Eligibility

- Resolve potential Open Access PDF sources.
- Download available PDF documents.
- Validate downloaded PDF files.
- Extract full text using PyMuPDF.
- Apply OCR when needed for scanned or image-based content.
- Evaluate full-text eligibility against inclusion and exclusion criteria.
- Produce structured decisions: include, exclude, or uncertain.
- Preserve supporting evidence and criterion assessments.
- Send uncertain cases and processing failures to human review.

## Technologies

- **Python** – Main programming language.
- **LangChain** – LLM integration.
- **Pydantic** – Data validation and structured contracts.
- **FastAPI** – Backend API.
- **Swagger / OpenAPI** – API documentation and testing.
- **Ollama** – Local LLM execution.
- **Groq** – Alternative LLM provider.
- **httpx** – HTTP requests to external APIs.
- **PyMuPDF** – PDF processing and text extraction.
- **OCR** – Text extraction from scanned PDF pages when needed.
- **Pytest** – Automated testing.

### Scientific Search Sources

- [OpenAlex](https://openalex.org/)
- [Crossref](https://www.crossref.org/)
- [Semantic Scholar](https://www.semanticscholar.org/)

## Project Structure

```text
SLRResearchAI_Project/
│
├── slrresearch/
│   ├── agents/
│   │   ├── research_question_agent.py
│   │   ├── technology_extraction_agent.py
│   │   ├── search_execution_agent.py
│   │   ├── criteria_generation_agent.py
│   │   ├── screening_agent.py
│   │   └── download_eligibility_agent.py
│   │
│   ├── api/
│   ├── core/
│   │   └── react/
│   ├── prompts/
│   ├── repositories/
│   ├── schemas/
│   ├── services/
│   │   └── download_eligibility/
│   ├── validators/
│   └── workflows/
│
├── tests/
├── frontend/
├── pytest.ini
├── requirements.txt
└── README.md
```

*The project structure may evolve as development progresses.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/farahabdelhedi/SLRResearchAI_project.git
cd SLRResearchAI_project
```

### 2. Create a virtual environment

```bash
py -3.10 -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the LLM provider

The project supports local LLM execution through Ollama and can also be configured to use Groq.

For local execution:

- Install and start Ollama.
- Download the model configured in the project.
- Check the LLM configuration in `slrresearch/config.py`.

If using Groq, configure the required API credentials in your local environment.

## Running the Application

Start the FastAPI application from the project root:

```bash
uvicorn slrresearch.api.main:app --reload
```

Open the Swagger documentation:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Testing the Supervisor–Workers orchestrator

Use the `/api/orchestration` endpoints in Swagger:

1. `POST /api/orchestration/start` with a project ID, topic, objective, and optional run limits.
2. Inspect the returned questions and session ID. Submit the research-question decision with `POST /api/orchestration/{session_id}/questions/review`.
3. Call `POST /api/orchestration/{session_id}/resume`. The workflow runs until its next human review or completion.
4. Approve or reject generated criteria with `POST /api/orchestration/{session_id}/criteria/review`, then resume.
5. If screening or full-text eligibility returns a review queue, submit a decision for every queued paper to the corresponding `/screening/review` or `/eligibility/review` endpoint, then resume.
6. Use `GET /api/orchestration/{session_id}` to inspect the state, worker results, decisions, and human-review history.

Structured LLM outputs are validated against their Pydantic schema. In an orchestration run, the shared repair call is deferred until the final Worker attempt; valid outputs do not trigger an extra LLM call. Service errors and missing/semantically invalid content are not repaired by inventing data. Invalid Research Questions also receive the configured Worker retries before the session pauses for human input. If Screening Criteria still fails validation after retries and repair, enter criteria in the review screen (or `PUT /api/orchestration/{session_id}/criteria/edit`), explicitly approve them with the criteria review endpoint, then resume. The original failures remain in the session error history.

The orchestration session store is in memory. Run one API process for this local test; restarting the server loses active orchestration sessions. Search uses external bibliographic sources, PDF eligibility may download files, and RAG requires a reachable Qdrant service and a configured embedding provider. The API does not expose a human override for a Quality `ESCALATE` verdict.

## Running Tests

Run the complete automated test suite from the project root:

```bash
python -m pytest
```

The tests that call a real LLM or Qdrant require those services to be available.

To run a specific test file:

```bash
python -m pytest tests/test_download_eligibility_agent.py -v
```

## Development Philosophy

SLRResearchAI follows several architectural principles:

- **Modularity:** Each agent has a specialized responsibility.
- **Independent testing:** Agents can be tested separately.
- **Structured communication:** Pydantic models define clear input and output contracts.
- **Controlled execution:** The ReAct engine uses an authorized tool registry.
- **Human-in-the-loop:** Researchers retain control over research question approval and can review uncertain screening and eligibility decisions.
- **Extensibility:** The Supervisor–Workers orchestrator coordinates specialized agents through a shared workflow state.

Agents are designed to communicate through structured inputs and outputs. A central orchestrator and shared workflow state coordinate the workflow through the API.

## Roadmap

- [x] Research Question Agent
- [x] Research Question validation and human approval workflow
- [x] Manual research question submission
- [x] Criteria Generation Agent
- [x] Technology and domain concept extraction
- [x] Boolean Query Construction
- [x] ReAct-based Search Execution Agent
- [x] Integration with OpenAlex, Crossref, and Semantic Scholar
- [x] Deduplication
- [x] Screening Agent
- [x] Screening criteria assessment
- [x] PDF source resolution
- [x] Open Access PDF downloading
- [x] PDF validation
- [x] PDF text extraction with OCR support
- [x] Full-text Eligibility Evaluator
- [x] Human review handling for uncertain eligibility decisions and processing failures
- [ ] Paper Information Extraction Agent
- [ ] RAG-based information extraction
- [ ] Writing Agent
- [ ] Quality Agent
- [x] Central Orchestrator and shared workflow state
- [x] Supervisor–Workers multi-agent integration
- [ ] Web user interface

## Project Goal

The long-term goal is to develop an intelligent, modular, and extensible multi-agent system capable of assisting researchers in conducting complete and reproducible Systematic Literature Reviews.

---

**Project Status:** Under active development 🚀