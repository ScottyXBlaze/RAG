"""Pydantic models for student search and answer submissions."""

from pydantic import BaseModel

from .results import MinimalAnswer, MinimalSearchResults


class StudentSearchResults(BaseModel):
    """A student's retrieved sources for each dataset question."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """A student's search results and generated answers."""

    search_results: list[MinimalAnswer]
    k: int
