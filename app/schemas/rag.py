from pydantic import BaseModel, Field, field_validator


class PolicyQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question cannot be blank.")
        return normalized


class PolicySourceReference(BaseModel):
    source_filename: str = Field(
        min_length=1,
        max_length=255,
        pattern=r"^[^/\\]+$",
    )
    page_number: int = Field(ge=1)


class PolicyQuestionResponse(BaseModel):
    answer: str
    sources: list[PolicySourceReference]
