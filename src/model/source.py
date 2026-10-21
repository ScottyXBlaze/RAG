from pydantic import BaseModel


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


class MinimalSourceContent(BaseModel):
    file_path: str
    content: str
    first_character_index: int
    last_character_index: int
