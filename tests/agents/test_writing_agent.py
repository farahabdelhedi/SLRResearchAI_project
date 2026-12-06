import json
from types import SimpleNamespace

from slrresearch.agents.writing_agent import WritingAgent
from slrresearch.prompts.writing_prompts import build_writing_prompt
from slrresearch.schemas.research_question import ResearchQuestion
from slrresearch.schemas.writing import (
    WritingChunk,
    WritingFinding,
    WritingLLMOutput,
    WritingSource,
)
from slrresearch.validators.writing_validator import WritingValidator


class FakeChatModel:
    """Modèle factice retournant une réponse JSON prédéfinie."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls = 0
        self.last_messages = None

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        return SimpleNamespace(
            content=json.dumps(self.payload, ensure_ascii=False),
            usage_metadata={"input_tokens": 120, "output_tokens": 80},
            response_metadata={"finish_reason": "stop"},
        )


def make_sample_chunks() -> list[WritingChunk]:
    return [
        WritingChunk(
            chunk_id="article_001_RQ1_p4_c1",
            paper_id="article_001",
            research_question_id="RQ1",
            article_title="Multi-Agent Tutoring Systems",
            section="Methodology",
            page=4,
            text="The proposed framework consists of multiple specialized agents.",
            extracted_content="The system uses a multi-agent architecture.",
            evidence="The proposed framework consists of multiple specialized agents.",
        ),
        WritingChunk(
            chunk_id="article_002_RQ1_p6_c1",
            paper_id="article_002",
            research_question_id="RQ1",
            article_title="Single-Agent Pedagogical Assistants",
            section="Architecture",
            page=6,
            text="A centralized LLM agent handles planning and feedback.",
            extracted_content="The system uses a single centralized agent architecture.",
            evidence="A centralized LLM agent handles planning and feedback.",
        ),
    ]


def test_writing_prompt_includes_scientific_synthesis_instructions():
    chunks = make_sample_chunks()
    prompt = build_writing_prompt(
        research_question="What are the architectures used in Agentic AI in Education?",
        chunks=chunks,
        question_id="RQ1",
    )

    assert "RQ1: What are the architectures used in Agentic AI in Education?" in prompt
    assert "similarities" in prompt
    assert "differences" in prompt
    assert "insufficient_information" in prompt
    assert "article_001" in prompt
    assert "Methodology" in prompt
    assert "The proposed framework consists of multiple specialized agents." in prompt


def test_validator_detects_fake_evidence():
    validator = WritingValidator()
    chunks = make_sample_chunks()

    bad_output = WritingLLMOutput(
        synthetic_answer="Systems use multi-agent architectures.",
        insufficient_information=False,
        findings=[
            WritingFinding(
                statement="Multi-agent architecture is used.",
                evidence="This fabricated quote does not exist anywhere in the chunk.",
                source=WritingSource(
                    paper_id="article_001",
                    chunk_id="article_001_RQ1_p4_c1",
                    article_title="Multi-Agent Tutoring Systems",
                    section="Methodology",
                    page=4,
                ),
            )
        ],
        confidence=0.9,
    )

    validation = validator.validate(
        research_question="What architectures are used?",
        llm_output=bad_output,
        retrieved_chunks=chunks,
    )

    assert validation.is_valid is False
    assert validation.status == "invalid"
    assert any("preuve textuelle introuvable" in issue for issue in validation.issues)


def test_validator_detects_incorrect_source_article_section_and_page():
    validator = WritingValidator()
    chunks = make_sample_chunks()

    # 1. Mauvaise page et mauvaise section
    wrong_location = WritingLLMOutput(
        synthetic_answer="Systems use specialized agents.",
        insufficient_information=False,
        findings=[
            WritingFinding(
                statement="The system uses multiple specialized agents.",
                evidence="The proposed framework consists of multiple specialized agents.",
                source=WritingSource(
                    paper_id="article_001",
                    chunk_id="article_001_RQ1_p4_c1",
                    article_title="Multi-Agent Tutoring Systems",
                    section="Conclusion",
                    page=99,
                ),
            )
        ],
        confidence=0.85,
    )

    loc_validation = validator.validate(
        research_question="What architectures are used?",
        llm_output=wrong_location,
        retrieved_chunks=chunks,
    )
    assert loc_validation.is_valid is False
    assert any("page source incorrecte" in issue for issue in loc_validation.issues)
    assert any("section source incorrecte" in issue for issue in loc_validation.issues)

    # 2. Mauvais article cité (paper_id inconnu ou mismatched)
    wrong_paper = WritingLLMOutput(
        synthetic_answer="Systems use specialized agents.",
        insufficient_information=False,
        findings=[
            WritingFinding(
                statement="The system uses multiple specialized agents.",
                evidence="The proposed framework consists of multiple specialized agents.",
                source=WritingSource(
                    paper_id="article_999",
                    chunk_id="article_001_RQ1_p4_c1",
                    article_title="Wrong Title",
                    section="Methodology",
                    page=4,
                ),
            )
        ],
        confidence=0.85,
    )

    paper_validation = validator.validate(
        research_question="What architectures are used?",
        llm_output=wrong_paper,
        retrieved_chunks=chunks,
    )
    assert paper_validation.is_valid is False
    assert any("article_999" in issue for issue in paper_validation.issues)


def test_writing_agent_returns_valid_structured_result():
    extraction_data = [
        {
            "article_id": "article_001",
            "research_question_id": "RQ1",
            "extracted_information": [
                {
                    "content": "The system uses a multi-agent architecture.",
                    "evidence": "The proposed framework consists of multiple specialized agents.",
                    "source": {
                        "article_title": "Multi-Agent Tutoring Systems",
                        "section": "Methodology",
                        "page": 4,
                    },
                }
            ],
        },
        {
            "article_id": "article_002",
            "research_question_id": "RQ1",
            "extracted_information": [
                {
                    "content": "The system uses a single centralized agent architecture.",
                    "evidence": "A centralized LLM agent handles planning and feedback.",
                    "source": {
                        "article_title": "Single-Agent Pedagogical Assistants",
                        "section": "Architecture",
                        "page": 6,
                    },
                }
            ],
        },
    ]

    llm_payload = {
        "synthetic_answer": (
            "Educational agentic AI systems adopt both decentralized multi-agent "
            "architectures with specialized roles and centralized single-agent designs."
        ),
        "insufficient_information": False,
        "similarities": [
            "Both architectures rely on specialized agentic reasoning for tutoring."
        ],
        "differences": [
            "article_001 distributes tasks across specialized agents while article_002 uses a single centralized agent."
        ],
        "findings": [
            {
                "statement": "Multi-agent frameworks coordinate multiple specialized agents.",
                "theme": "Multi-Agent",
                "evidence": "The proposed framework consists of multiple specialized agents.",
                "source": {
                    "paper_id": "article_001",
                    "chunk_id": "article_001_RQ1_p4_c1",
                    "article_title": "Multi-Agent Tutoring Systems",
                    "section": "Methodology",
                    "page": 4,
                },
            },
            {
                "statement": "Centralized architectures rely on one LLM agent for planning and feedback.",
                "theme": "Single-Agent",
                "evidence": "A centralized LLM agent handles planning and feedback.",
                "source": {
                    "paper_id": "article_002",
                    "chunk_id": "article_002_RQ1_p6_c1",
                    "article_title": "Single-Agent Pedagogical Assistants",
                    "section": "Architecture",
                    "page": 6,
                },
            },
        ],
        "confidence": 0.92,
    }

    fake_model = FakeChatModel(llm_payload)
    agent = WritingAgent(model=fake_model, top_k=5)

    result = agent.run(
        research_question=ResearchQuestion(
            identifier="RQ1",
            question="What are the architectures used in Agentic AI in Education?",
        ),
        extraction_results=extraction_data,
    )

    assert fake_model.calls == 1
    assert result.question_id == "RQ1"
    assert result.validation_status == "valid"
    assert result.validation_issues == []
    assert result.insufficient_information is False
    assert result.confidence == 0.92
    assert len(result.findings) == 2
    assert result.referenced_papers == ["article_001", "article_002"]
    assert len(result.similarities) == 1
    assert len(result.differences) == 1


def test_writing_agent_handles_insufficient_information_without_hallucination():
    extraction_data = [
        {
            "article_id": "article_001",
            "research_question_id": "RQ1",
            "extracted_information": [
                {
                    "content": "The system uses a multi-agent architecture.",
                    "evidence": "The proposed framework consists of multiple specialized agents.",
                    "source": {
                        "article_title": "Multi-Agent Tutoring Systems",
                        "section": "Methodology",
                        "page": 4,
                    },
                }
            ],
        }
    ]

    fake_model = FakeChatModel({})
    agent = WritingAgent(model=fake_model, top_k=5)

    # RQ2 n'a aucun chunk correspondant
    result = agent.run(
        research_question=ResearchQuestion(
            identifier="RQ2",
            question="What hardware accelerators are used for edge deployment?",
        ),
        extraction_results=extraction_data,
    )

    # Le LLM n'est même pas appelé pour éviter toute hallucination
    assert fake_model.calls == 0
    assert result.question_id == "RQ2"
    assert result.insufficient_information is True
    assert result.validation_status == "insufficient_evidence"
    assert result.findings == []
    assert result.referenced_papers == []
    assert result.confidence == 0.0
    assert "insuffisantes" in result.synthetic_answer.casefold()


def test_validator_detects_unsupported_claims_when_no_chunks_or_missing_findings():
    validator = WritingValidator()

    # 1. Aucun chunk mais le LLM affirme des findings
    hallucinated = WritingLLMOutput(
        synthetic_answer="Multi-agent systems dominate.",
        insufficient_information=False,
        findings=[
            WritingFinding(
                statement="Multi-agent systems dominate.",
                evidence="Invented evidence.",
                source=WritingSource(paper_id="article_001", page=1),
            )
        ],
        confidence=0.9,
    )
    res_empty = validator.validate(
        research_question="What architectures are used?",
        llm_output=hallucinated,
        retrieved_chunks=[],
    )
    assert res_empty.is_valid is False
    assert res_empty.status == "invalid"

    # 2. Chunks présents mais aucune preuve associée à la synthèse
    chunks = make_sample_chunks()
    unsupported = WritingLLMOutput(
        synthetic_answer="Multi-agent architectures are widely used in education.",
        insufficient_information=False,
        findings=[],
        confidence=0.8,
    )
    res_no_findings = validator.validate(
        research_question="What architectures are used in education?",
        llm_output=unsupported,
        retrieved_chunks=chunks,
    )
    assert res_no_findings.is_valid is False
    assert any("Aucune affirmation appuyée" in issue for issue in res_no_findings.issues)


def test_writing_agent_marks_hallucinated_llm_output_as_invalid():
    extraction_data = [
        {
            "article_id": "article_001",
            "research_question_id": "RQ1",
            "extracted_information": [
                {
                    "content": "The system uses a multi-agent architecture.",
                    "evidence": "The proposed framework consists of multiple specialized agents.",
                    "source": {
                        "article_title": "Multi-Agent Tutoring Systems",
                        "section": "Methodology",
                        "page": 4,
                    },
                }
            ],
        }
    ]

    bad_payload = {
        "synthetic_answer": "The system uses blockchain consensus agents.",
        "insufficient_information": False,
        "similarities": [],
        "differences": [],
        "findings": [
            {
                "statement": "Blockchain consensus is used.",
                "theme": "Architecture",
                "evidence": "Fake quote not in source chunk.",
                "source": {
                    "paper_id": "article_001",
                    "chunk_id": "article_001_RQ1_p4_c1",
                    "article_title": "Multi-Agent Tutoring Systems",
                    "section": "Methodology",
                    "page": 4,
                },
            }
        ],
        "confidence": 0.95,
    }

    agent = WritingAgent(model=FakeChatModel(bad_payload), top_k=5)
    result = agent.run(
        research_question=ResearchQuestion(
            identifier="RQ1",
            question="What are the architectures used in Agentic AI in Education?",
        ),
        extraction_results=extraction_data,
    )

    assert result.validation_status == "invalid"
    assert len(result.validation_issues) >= 1
    assert result.confidence == 0.0
