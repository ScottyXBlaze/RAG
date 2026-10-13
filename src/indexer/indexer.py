from pathlib import Path


from .chunker import Chunker
from .loader import Loader
from .bm25 import BM25Index

from tqdm import tqdm


class Indexer:
    def __init__(self) -> None:
        self.chunker = Chunker()

        self.index = BM25Index()

    def index_documents(
        self,
        path: Path,
        max_chunk_size: int = 2000,
        save_path: Path = Path("data", "processed"),
    ) -> None:
        number_of_documents = Loader.get_nb_documents(path)
        for value in tqdm(
            Loader.load_documents(path),
            "Indexing documents...",
            number_of_documents,
        ):
            if value.file_type == "markdown":
                chunks = self.chunker.chunk_markdown(value, max_chunk_size)
            else:
                continue
                chunks = self.chunker.chunk_python(value, max_chunk_size)
            if len(chunks) == 0:
                continue
            self.index.add_documents(chunks, save_path=save_path)
        self.index.rebuild(save_path=save_path)
        values = self.index.search("How to configure OpenAI server?", k=10)
        for _, v in values:
            print(v.file_path)
            print(v.first_character_index)
            print(v.last_character_index)
