"""Pydantic models for search and answer results."""

from pydantic import BaseModel

from .source import MinimalSource


class MinimalSearchResults(BaseModel):
    """Search results containing sources retrieved for a question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results together with the generated answer."""

    answer: str
