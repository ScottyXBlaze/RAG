from pathlib import Path
from tqdm import tqdm

from src.chunker.model import LoadedDocument

from .loader import Loader

from ..model import MinimalSource


class Chunker:
    def chunk_documents(self, path: Path, max_chunk_size: int = 2000) -> None:
        loaded_documents = list(Loader.load_documents(path))
        for value in tqdm(
            loaded_documents, "Chunking documents...", len(loaded_documents)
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
        length = len(document.content)

        start = 0
        while start < length:
            end = min(start + max_chunk_size, length)
            if end < length:
                last_new_line = document.content.rfind("\n", start, end)
                if last_new_line != 1 and last_new_line > start:
                    end = last_new_line + 1
            chunks.append(
                MinimalSource(
                    file_path=document.file_path,
                    first_character_index=start,
                    last_character_index=end,
                )
            )
            start = end
        return chunks
