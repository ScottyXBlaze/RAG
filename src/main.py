"""Command-facing operations for the RAG application."""

from pathlib import Path

from src.evaluate.evaluate import Evaluate

from .utils import print_warning


class RAG:
    """Run indexing, search, answering, and evaluation operations."""

    def __init__(self) -> None:
        """Initialize the RAG application with its raw data directory."""
        self._path = Path("data", "raw")

    def index(
        self,
        max_chunk_size: int = 2000,
        semantic: bool = False,
    ) -> None:
        """
        Index documents from the configured raw data directory.

        Args:
            max_chunk_size (int = 2000): The maximum number of characters in
                each document chunk.
            semantic (bool = False): Whether to build or update the semantic
                vector index. Lexical indexing always runs.
        """
        if not self._validate_chunk_size(max_chunk_size):
            return
        if type(semantic) is not bool:
            print_warning(
                "semantic must be a boolean",
                type="error",
            )
            return
        from .indexer import Indexer

        try:
            Indexer(Path("data", "processed")).index_documents(
                self._path, int(max_chunk_size), semantic
            )
        except Exception as e:
            print_warning(f"Failed to index documents: {e}", type="error")
            return

    def _validate_chunk_size(self, max_chunk_size: int) -> bool:
        """
        Check that the chunk size is an integer in the supported range.

        Args:
            max_chunk_size (int): The requested maximum chunk size.
        Returns:
            bool: Whether the chunk size is valid.
        """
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
        """
        Search the index for sources related to a query and print them.

        Args:
            query (str): The text to search for.
            k (int = 5): The maximum number of sources to return.
            semantic (bool = False): Whether to use semantic retrieval.
            hybrid (bool = False): Whether to combine lexical and semantic
                retrieval.
        """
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
        """
        Search every question in a dataset and save the results.

        Args:
            dataset_path (str): The path to the input question dataset.
            k (int): The maximum number of sources to retrieve per question.
            save_directory (str): The directory in which to save results.
            semantic (bool = False): Whether to use semantic retrieval.
            hybrid (bool = False): Whether to combine lexical and semantic
                retrieval.
        """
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
        """
        Search for sources and print an LLM-generated answer.

        Args:
            query (str): The question to answer.
            k (int = 5): The maximum number of sources to retrieve.
            semantic (bool = False): Whether to use semantic retrieval.
            hybrid (bool = False): Whether to combine lexical and semantic
                retrieval.
        """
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
        """
        Generate and save answers for search results in a dataset.

        Args:
            student_search_results_path (str): The path to the search-results
                dataset.
            save_directory (str): The directory in which to save answers.
        """
        from .answer import Answer

        Answer().answer_datasets(student_search_results_path, save_directory)

    def server(self, port: int = 8000) -> None:
        """
        Start the local HTTP API server.

        Args:
            port (int = 8000): The port on which the API listens.
        """
        from .api import serve

        serve(port)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        IoU: float = 0.05,
    ) -> None:
        """
        Evaluate generated answers against a reference dataset.

        Args:
            student_search_results_path (str): The path to generated answers.
            dataset_path (str): The path to the reference dataset.
            IoU (float = 0.05): The intersection-over-union threshold used
                during evaluation.
        """
        Evaluate().evaluate(student_search_results_path, dataset_path, IoU)
