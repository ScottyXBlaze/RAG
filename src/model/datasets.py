"""Pydantic dataset models used for RAG questions."""

from pydantic import BaseModel

from .question import AnsweredQuestion, UnansweredQuestion


class RagDataset(BaseModel):
    """Collection of answered and unanswered RAG questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]
