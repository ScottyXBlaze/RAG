from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)
from .model import LoadedDocument

from ..model import MinimalSource


class Chunker:
    @staticmethod
    def chunk_markdown(
        document: LoadedDocument,
        max_chunk_size: int = 2000,
    ) -> list[MinimalSource]:

        chunks: list[MinimalSource] = []

        splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.MARKDOWN,
            chunk_size=max_chunk_size,
            chunk_overlap=0,
            strip_whitespace=False,
            add_start_index=True,
        )

        docs = splitter.create_documents([document.content])

        for d in docs:
            start = d.metadata["start_index"]
            end = start + len(d.page_content)
            chunks.append(
                MinimalSource(
                    content=d.page_content,
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
        return chunks

    @staticmethod
    def chunk_python(
        document: LoadedDocument,
        max_chunk_size: int = 2000,
    ) -> list[MinimalSource]:

        chunks: list[MinimalSource] = []

        splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=max_chunk_size,
            chunk_overlap=0,
            strip_whitespace=False,
            add_start_index=True,
        )

        docs = splitter.create_documents([document.content])

        for d in docs:
            start = d.metadata["start_index"]
            end = start + len(d.page_content)
            chunks.append(
                MinimalSource(
                    content=d.page_content,
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
        return chunks
