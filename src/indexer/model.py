from pydantic import BaseModel


class LoadedDocument(BaseModel):
    file_path: str
    content: str
    file_type: str
