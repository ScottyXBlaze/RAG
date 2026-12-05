"""Pydantic models describing indexed sources and document chunks."""

from pydantic import BaseModel


class MinimalSource(BaseModel):
    """Character range identifying content within a source file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSourceContent(BaseModel):
    """Source file chunk with its text and character range."""

    file_path: str
    content: str
    first_character_index: int
    last_character_index: int
