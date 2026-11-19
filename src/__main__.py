from ast import Load
from pathlib import Path

from fire import Fire

from src.indexer.loader import Loader

from .utils import print_warning

from .indexer import Indexer
from .search import Search
from .answer import Answer


class RAG:
    def __init__(self) -> None:
        self._path = Path("data", "raw")

    def index(self, max_chunk_size: int = 2000) -> None:
        if not self._validate_chunk_size(max_chunk_size):
            return
        try:
            Indexer(Path("data", "processed")).index_documents(
                self._path, int(max_chunk_size)
            )
        except Exception as e:
            print_warning(f"Failed to index documents: {e}", type="error")
            return

    def _validate_chunk_size(self, max_chunk_size: int) -> bool:
        try:
            max_chunk_size = int(max_chunk_size)
        except ValueError:
            print_warning(
                f"max_chunk_size must be an integer, got {max_chunk_size}",
                type="error",
            )
            return False
        if not 20 <= max_chunk_size <= 2000:
            print_warning(
                "max_chunk_size must be between 20"
                + f" and 2000, got {max_chunk_size}",
                type="error",
            )
            return False
        return True

    def search(self, query: str, k: int = 5) -> None:
        print("Searching for query:", query)
        results = Search().search_query(query, k)
        print("\nResults:")
        for result in results:
            print(
                f"  {result.file_path}",
                f" [{result.first_character_index}",
                f":{result.last_character_index}]",
                sep="",
            )

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
    ) -> None:
        Search().search_dataset(dataset_path, k, save_directory)

    def answer(self, query: str, k: int = 5) -> None:
        print("Searching for query:", query)
        results = Search().search_query(query, k)
        print("\nResults:")
        for result in results:
            print(
                f"  {result.file_path}",
                f" [{result.first_character_index}",
                f":{result.last_character_index}]",
                sep="",
            )

        print(
            Answer("hahah").answer_query(
                query, [a.content for a in Loader.load_sources(results)]
            )
        )

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        # Answer().answer_dataset(student_search_results_path, save_directory)
        pass


if __name__ == "__main__":
    Fire(RAG)
