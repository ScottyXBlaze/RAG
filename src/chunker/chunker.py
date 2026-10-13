from pathlib import Path
from tqdm import tqdm

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from src.chunker.model import LoadedDocument

from .loader import Loader

from ..model import MinimalSource


class Chunker:
    def chunk_documents(self, path: Path, max_chunk_size: int = 2000) -> None:
        number_of_documents = Loader.get_nb_documents(path)
        for value in tqdm(
            Loader.load_documents(path),
            "Chunking documents...",
            number_of_documents,
        ):
            if value.file_type == "markdown":
                self.chunk_markdown(value, max_chunk_size)
            else:
                continue

    def chunk_markdown(
        self,
        document: LoadedDocument,
        max_chunk_size: int = 2000,
    ) -> list[MinimalSource]:

        chunks: list[MinimalSource] = []
        header_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=header_to_split_on, strip_headers=False
        )
        md_header_split = markdown_splitter.split_text(document.content)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            keep_separator=True,
            chunk_overlap=0,
        )
        splits = text_splitter.split_documents(md_header_split)
        start = 0
        end = 0
        for text in splits:
            print("================================")
            print(f"Chunking document: {document.file_path}...")
            print(text.page_content)
            print("================================")
            end += len(text.page_content)
            chunks.append(
                MinimalSource(
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
            start = end
        return chunks
