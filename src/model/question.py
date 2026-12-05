"""Pydantic models for unanswered and answered questions."""

import uuid

from pydantic import BaseModel, Field

from .source import MinimalSource


class UnansweredQuestion(BaseModel):
    """Question that has not yet received an answer."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Question with supporting sources and a generated answer."""

    sources: list[MinimalSource]
    answer: str
