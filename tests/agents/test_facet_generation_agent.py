
import pytest

from slrresearch.agents.facet_generation_agent import (
    FacetGenerationAgent,
    FacetGenerationOutput,
    QuestionFacetGroup,
)

from slrresearch.core.adaptive_rag.contracts import EvidenceFacet
from slrresearch.schemas.research_question import ResearchQuestion


class FakeStructuredModel:
    """Simule la réponse structurée du LLM."""

    def __init__(self, output):
        self.output = output
        self.received_prompt = None

    def with_structured_output(self, schema):
        assert schema == FacetGenerationOutput
        return self

    def invoke(self, prompt):
        self.received_prompt = prompt
        return self.output


class SequenceStructuredModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def create_questions():
    return [
        ResearchQuestion(
            identifier="RQ1",
            question="How is artificial intelligence used in education?",
        ),
        ResearchQuestion(
            identifier="RQ2",
            question="What are the main challenges of AI in education?",
        ),
        ResearchQuestion(
            identifier="RQ3",
            question="How is the effectiveness of AI evaluated in education?",
        ),
    ]


def create_facets_output():
    return FacetGenerationOutput(
        groups=[
            QuestionFacetGroup(
                question_id="RQ1",
                facets=[
                    EvidenceFacet(
                        id="RQ1_F1",
                        label="AI applications",
                        keywords=["personalized learning", "automation"],
                        query_hint="AI applications in education",
                    ),
                    EvidenceFacet(
                        id="RQ1_F2",
                        label="AI techniques",
                        keywords=["machine learning", "deep learning"],
                        query_hint="AI techniques used in education",
                    ),
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ2",
                facets=[
                    EvidenceFacet(
                        id="RQ2_F1",
                        label="Technical challenges",
                        keywords=["data quality", "model bias"],
                        query_hint="Technical challenges of AI in education",
                    ),
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ3",
                facets=[
                    EvidenceFacet(
                        id="RQ3_F1",
                        label="Evaluation metrics",
                        keywords=["accuracy", "precision", "recall"],
                        query_hint="Evaluation metrics for AI in education",
                    ),
                ],
            ),
        ]
    )


def test_facet_generation_agent_generates_facets_for_each_question():
    model = FakeStructuredModel(create_facets_output())

    agent = FacetGenerationAgent(model)

    result = agent.run(create_questions())

    assert len(result) == 3

    assert "RQ1" in result
    assert "RQ2" in result
    assert "RQ3" in result

    assert len(result["RQ1"]) == 2
    assert len(result["RQ2"]) == 1
    assert len(result["RQ3"]) == 1

    assert result["RQ1"][0].id == "RQ1_F1"
    assert result["RQ2"][0].id == "RQ2_F1"
    assert result["RQ3"][0].id == "RQ3_F1"


def test_facet_generation_agent_sends_all_questions_in_one_prompt():
    model = FakeStructuredModel(create_facets_output())

    agent = FacetGenerationAgent(model)

    questions = create_questions()
    agent.run(questions)

    assert "RQ1" in model.received_prompt
    assert "RQ2" in model.received_prompt
    assert "RQ3" in model.received_prompt

    # One invocation receives all three questions.
    assert model.received_prompt.count("How is") == 2
    assert model.received_prompt.count("What are") == 1


def test_facet_generation_agent_rejects_empty_questions():
    model = FakeStructuredModel(create_facets_output())

    agent = FacetGenerationAgent(model)

    with pytest.raises(
        ValueError,
        match="Au moins une question est obligatoire",
    ):
        agent.run([])


def test_facet_generation_agent_rejects_duplicate_question_ids():
    model = FakeStructuredModel(create_facets_output())

    agent = FacetGenerationAgent(model)

    questions = [
        ResearchQuestion(
            identifier="RQ1",
            question="How is artificial intelligence used in education?",
        ),
        ResearchQuestion(
            identifier="RQ1",
            question="What are the challenges of artificial intelligence?",
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Les identifiants des questions doivent être uniques",
    ):
        agent.run(questions)


def test_facet_generation_agent_rejects_missing_question_facets():
    output = FacetGenerationOutput(
        groups=[
            QuestionFacetGroup(
                question_id="RQ1",
                facets=[
                    EvidenceFacet(
                        id="RQ1_F1",
                        label="AI applications",
                        keywords=["machine learning"],
                        query_hint="AI applications",
                    )
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ2",
                facets=[
                    EvidenceFacet(
                        id="RQ2_F1",
                        label="AI challenges",
                        keywords=["bias"],
                        query_hint="AI challenges",
                    )
                ],
            ),
        ]
    )

    model = FakeStructuredModel(output)
    agent = FacetGenerationAgent(model)

    with pytest.raises(
        ValueError,
        match="Questions sans facettes générées",
    ):
        agent.run(create_questions())


def test_facet_generation_agent_rejects_unknown_question_id():
    output = FacetGenerationOutput(
        groups=[
            QuestionFacetGroup(
                question_id="RQ1",
                facets=[
                    EvidenceFacet(
                        id="RQ1_F1",
                        label="AI applications",
                        keywords=["machine learning"],
                        query_hint="AI applications",
                    )
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ2",
                facets=[
                    EvidenceFacet(
                        id="RQ2_F1",
                        label="AI challenges",
                        keywords=["bias"],
                        query_hint="AI challenges",
                    )
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ4",
                facets=[
                    EvidenceFacet(
                        id="RQ4_F1",
                        label="AI evaluation",
                        keywords=["accuracy"],
                        query_hint="AI evaluation",
                    )
                ],
            ),
        ]
    )

    model = FakeStructuredModel(output)
    agent = FacetGenerationAgent(model)

    with pytest.raises(
        ValueError,
        match="Identifiants de questions inconnus",
    ):
        agent.run(create_questions())


def test_facet_generation_agent_rejects_duplicate_facet_ids():
    output = FacetGenerationOutput(
        groups=[
            QuestionFacetGroup(
                question_id="RQ1",
                facets=[
                    EvidenceFacet(
                        id="F1",
                        label="AI applications",
                        keywords=["machine learning"],
                        query_hint="AI applications",
                    ),
                    EvidenceFacet(
                        id="F1",
                        label="AI techniques",
                        keywords=["deep learning"],
                        query_hint="AI techniques",
                    ),
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ2",
                facets=[
                    EvidenceFacet(
                        id="RQ2_F1",
                        label="AI challenges",
                        keywords=["bias"],
                        query_hint="AI challenges",
                    )
                ],
            ),
            QuestionFacetGroup(
                question_id="RQ3",
                facets=[
                    EvidenceFacet(
                        id="RQ3_F1",
                        label="AI evaluation",
                        keywords=["accuracy"],
                        query_hint="AI evaluation",
                    )
                ],
            ),
        ]
    )

    model = FakeStructuredModel(output)
    agent = FacetGenerationAgent(model)

    with pytest.raises(
        ValueError,
        match="IDs de facettes dupliqués pour RQ1",
    ):
        agent.run(create_questions())


def test_facet_generation_agent_repairs_invalid_json():
    model = SequenceStructuredModel([
        "The response is not JSON.",
        create_facets_output(),
    ])
    agent = FacetGenerationAgent(model)

    result = agent.run(create_questions())

    assert len(result) == 3
    assert len(model.prompts) == 2
    assert "Candidate response" in model.prompts[1]


def test_facet_generation_agent_repairs_semantically_invalid_output():
    invalid_output = FacetGenerationOutput(
        groups=[
            group
            for group in create_facets_output().groups
            if group.question_id != "RQ3"
        ]
    )
    model = SequenceStructuredModel([
        invalid_output,
        create_facets_output(),
    ])
    agent = FacetGenerationAgent(model)

    result = agent.run(create_questions())

    assert set(result) == {"RQ1", "RQ2", "RQ3"}
    assert len(model.prompts) == 2
