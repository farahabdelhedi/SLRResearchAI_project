from pydantic import BaseModel

from slrresearch.services.llm_service import invoke_model


class StructuredResponse(BaseModel):
    result: str


class FakeStructuredModel:
    def __init__(self, schema):
        self.schema = schema
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return {"result": "validated"}


class FakeModel:
    def __init__(self):
        self.schema = None
        self.structured_model = None

    def with_structured_output(self, schema):
        self.schema = schema
        self.structured_model = FakeStructuredModel(schema)
        return self.structured_model


def test_invoke_model_validates_and_serializes_structured_output():
    model = FakeModel()

    result = invoke_model(
        model=model,
        messages="Evaluate this report.",
        provider="test",
        output_schema=StructuredResponse,
    )

    assert model.schema is StructuredResponse
    assert StructuredResponse.model_validate_json(result.content).result == (
        "validated"
    )
    assert result.provider == "test"
