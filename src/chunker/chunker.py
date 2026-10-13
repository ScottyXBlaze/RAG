from pathlib import Path
from tqdm import tqdm

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)
from src.chunker.model import LoadedDocument

from .loader import Loader

from ..model import MinimalSource


class Indexer:
    def __init__(self) -> None:
        pass

    def chunk_documents(self, path: Path, max_chunk_size: int = 2000) -> None:
        number_of_documents = Loader.get_nb_documents(path)
        for value in tqdm(
            Loader.load_documents(path),
            "Chunking documents...",
            number_of_documents,
        ):
            if value.file_type == "markdown":
                chunks = self.chunk_markdown(value, max_chunk_size)
            else:
                chunks = self.chunk_python(value, max_chunk_size)
            self.index_documents(chunks)

    def chunk_markdown(
        self,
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
            end = start + len(d.page_content)  # fin exclusive
            chunks.append(
                MinimalSource(
                    content=d.page_content,
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
        return chunks

    def chunk_python(
        self,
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
            end = start + len(d.page_content)  # fin exclusive
            chunks.append(
                MinimalSource(
                    content=d.page_content,
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
        return chunks

    def index_documents(self, document: list[MinimalSource]) -> None:
        pass
