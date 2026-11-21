from pathlib import Path


from .chunker import Chunker
from .loader import Loader
from .bm25 import BM25Index

from tqdm import tqdm


class Indexer:
    def __init__(self, path: Path) -> None:
        self.chunker = Chunker()

        self.index = BM25Index(path)

    def index_documents(
        self,
        path: Path,
        max_chunk_size: int = 2000,
    ) -> None:
        number_of_documents = Loader.get_nb_documents(path)
        for value in tqdm(
            Loader.load_documents(path),
            f"Chunking {number_of_documents} documents...",
            number_of_documents,
            unit="files",
            leave=False
        ):
            if value.file_type == "markdown":
                chunks = self.chunker.chunk_markdown(value, max_chunk_size)
            else:
                chunks = self.chunker.chunk_python(value, max_chunk_size)
            if len(chunks) == 0:
                continue
            self.index.add_documents(chunks)
        self.index.rebuild()
