
import re
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from slrresearch.agents.technology_extraction_agent import (
    TechnologyExtractionAgent
)
from slrresearch.prompts.technology_extraction_prompts import (
    build_technology_extraction_prompt,
)
from slrresearch.schemas.query_construction import TechnologyExtractionResult
from slrresearch.services.structured_output import (
    StructuredOutputValidationError,
    output_repair_policy,
)


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeModel:
    def invoke(self, prompt):
        return FakeResponse("""
        {
            "technologies": [
                "LLM",
                "Artificial Intelligence",
                "LLM"
            ],
            "domain_concepts": [
                "Education",
                "Higher Education"
            ],
            "research_tasks": [
                "Personalized Learning",
                "Personalized Learning"
            ]
        }
        """)


def test_extract_three_categories_and_remove_duplicates():
    agent = TechnologyExtractionAgent(model=FakeModel())

    result = agent.extract([
        type("Question", (), {
            "identifier": "RQ1",
            "question": "How is AI used in education?"
        })()
    ])

    assert result.technologies == [
        "LLM",
        "Artificial Intelligence"
    ]

    assert result.domain_concepts == [
        "Education",
        "Higher Education"
    ]

    assert result.research_tasks == [
        "Personalized Learning"
    ]


def test_extract_unwraps_chat_message_envelope():
    class WrappedMessageModel:
        def invoke(self, prompt):
            return {
                "content": """
                {
                  "technologies": ["Deep Learning", "CNN"],
                  "domain_concepts": ["Medical Imaging"],
                  "research_tasks": ["Disease Detection"]
                }
                """,
                "response_metadata": {"model_provider": "ollama"},
            }

    question = type("Question", (), {
        "identifier": "RQ1",
        "question": "How are CNNs used for disease detection in medical images?",
    })()
    result = TechnologyExtractionAgent(
        model=WrappedMessageModel()
    ).extract([question])

    assert result.technologies == ["Deep Learning", "CNN"]
    assert result.domain_concepts == ["Medical Imaging"]
    assert result.research_tasks == ["Disease Detection"]


def test_extract_reads_content_from_pydantic_chat_message():
    class ChatMessage(BaseModel):
        content: str
        response_metadata: dict

    class PydanticMessageModel:
        def invoke(self, prompt):
            return ChatMessage(
                content="""
                {
                  "technologies": ["Deep Learning"],
                  "domain_concepts": ["Medical Imaging"],
                  "research_tasks": ["Disease Detection"]
                }
                """,
                response_metadata={"model_provider": "ollama"},
            )

    question = SimpleNamespace(
        identifier="RQ1",
        question="How is deep learning used for medical image disease detection?",
    )
    result = TechnologyExtractionAgent(
        model=PydanticMessageModel()
    ).extract([question])

    assert result.technologies == ["Deep Learning"]
    assert result.domain_concepts == ["Medical Imaging"]
    assert result.research_tasks == ["Disease Detection"]


def test_extract_with_empty_category():
    class EmptyCategoryModel:
        def invoke(self, prompt):
            return FakeResponse("""
            {
                "technologies": [],
                "domain_concepts": ["Healthcare"],
                "research_tasks": ["Disease Detection"]
            }
            """)

    agent = TechnologyExtractionAgent(model=EmptyCategoryModel())

    result = agent.extract([
        type("Question", (), {
            "identifier": "RQ1",
            "question": "How is disease detection performed?"
        })()
    ])

    assert result.technologies == []
    assert result.domain_concepts == ["Healthcare"]
    assert result.research_tasks == ["Disease Detection"]


def test_extract_without_questions():
    agent = TechnologyExtractionAgent(model=FakeModel())

    with pytest.raises(ValueError):
        agent.extract([])


def test_prompt_example_matches_output_schema_and_includes_real_questions():
    question = SimpleNamespace(
        identifier="RQ1",
        question="How are models used to detect disease?",
    )

    prompt = build_technology_extraction_prompt([question])
    match = re.search(
        r"Output correspondant\s*:\s*(\{.*?\})\s*"
        r"Cet exemple sert uniquement",
        prompt,
        flags=re.DOTALL,
    )

    assert match is not None
    example = TechnologyExtractionResult.model_validate_json(match.group(1))
    assert example.technologies
    assert example.domain_concepts
    assert example.research_tasks
    assert question.question in prompt
    assert '"identifier": "RQ1"' in prompt
    assert "ne retourne jamais trois listes vides" in re.sub(
        r"\s+",
        " ",
        prompt,
    )


def test_empty_extraction_is_repaired_only_on_final_attempt():
    empty = """
    {
      "technologies": [],
      "domain_concepts": [],
      "research_tasks": []
    }
    """
    repaired = """
    {
      "technologies": ["Large Language Models"],
      "domain_concepts": ["Systematic Literature Review"],
      "research_tasks": ["article screening"]
    }
    """

    class SequenceModel:
        def __init__(self):
            self.responses = iter([empty, empty, repaired])
            self.prompts = []

        def invoke(self, prompt):
            self.prompts.append(prompt)
            return FakeResponse(next(self.responses))

    question = type("Question", (), {
        "identifier": "RQ1",
        "question": "How are LLMs used for screening in systematic reviews?",
    })()
    model = SequenceModel()
    agent = TechnologyExtractionAgent(model=model)

    with output_repair_policy(False):
        with pytest.raises(StructuredOutputValidationError):
            agent.extract([question])

    assert len(model.prompts) == 1

    with output_repair_policy(True):
        result = agent.extract([question])

    assert result.technologies == ["Large Language Models"]
    assert result.domain_concepts == ["Systematic Literature Review"]
    assert result.research_tasks == ["article screening"]
    assert len(model.prompts) == 3
    assert "systematic reviews?" in model.prompts[-1]
