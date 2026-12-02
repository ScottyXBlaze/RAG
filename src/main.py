from pathlib import Path

from src.evaluate.evaluate import Evaluate

from .utils import print_warning


class RAG:
    def __init__(self) -> None:
        self._path = Path("data", "raw")

    def index(self, max_chunk_size: int = 2000) -> None:
        if not self._validate_chunk_size(max_chunk_size):
            return
        from .indexer import Indexer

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
        if not 50 <= max_chunk_size <= 2000:
            print_warning(
                "max_chunk_size must be between 50"
                + f" and 2000, got {max_chunk_size}",
                type="error",
            )
            return False
        return True

    def search(
        self,
        query: str,
        k: int = 5,
        semantic: bool = False,
        hybrid: bool = False,
    ) -> None:
        if not query:
            print_warning("query cannot be empty", type="error")
            return
        if k < 1:
            print_warning("k must be a positive integer", type="error")
            return
        print(f"Searching for query: '{query}'")
        from .search import Search

        results = Search().search_query(query, k, semantic, hybrid)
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
        semantic: bool = False,
        hybrid: bool = False,
    ) -> None:
        from .search import Search

        Search().search_dataset(
            dataset_path, k, save_directory, semantic, hybrid
        )

    def answer(
        self,
        query: str,
        k: int = 5,
        semantic: bool = False,
        hybrid: bool = False,
    ) -> None:
        from .answer import Answer

        answer = Answer()
        print("-" * 79)
        print(f"Searching for query: '{query}'")
        print("-" * 79)
        from .search import Search

        results = Search().search_query(query, k, semantic, hybrid)
        print("Answer gaved by the LLM:")
        print(
            "->",
            answer.answer_query(query, results),
        )

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        from .answer import Answer

        Answer().answer_datasets(student_search_results_path, save_directory)

    def server(self, port: int = 8000) -> None:
        from .api import serve

        serve(port)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        IoU: float = 0.05,
    ) -> None:
        Evaluate().evaluate(student_search_results_path, dataset_path, IoU)
