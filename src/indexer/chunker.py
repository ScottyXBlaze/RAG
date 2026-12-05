"""Module that contains the chunker for the RAG."""

from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
)

from ..model import MinimalSourceContent
from .loader import LoadedDocument


class Chunker:
    """Basic chunker for the RAG."""

    @staticmethod
    def chunk_markdown(
        document: LoadedDocument, max_chunk_size: int = 2000
    ) -> list[MinimalSourceContent]:
        """
        Chunk a markdown file.

        Args:
            document (LoadedDocument): The document to chunk.
            max_chunk_size (int = 2000): The maximun chunk size.
        Returns:
            list[MinimalSourceContent]: The chunked file.
        """

        chunks: list[MinimalSourceContent] = []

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
                MinimalSourceContent(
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
    ) -> list[MinimalSourceContent]:
        """
        Chunk a python file.

        Args:
            document (LoadedDocument): The document to chunk.
            max_chunk_size (int = 2000): The maximun chunk size.
        Returns:
            list[MinimalSourceContent]: The chunked file.
        """

        chunks: list[MinimalSourceContent] = []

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
                MinimalSourceContent(
                    content=d.page_content,
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
        return chunks
