from pathlib import Path

from fire import Fire

from .utils import print_warning

from .indexer import Indexer
from .search import Search
from .answer import Answer


class RAG:
    def __init__(self) -> None:
        self._path = Path("data", "raw")

    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Load, chunk and index data.

        Args:
            max_chunk_size (int = 2000): The maximum size of chunk
            for the data.
        """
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
        """
        Validate the chunk size.

        Args:
            max_chunk_size (int): The maximum size of chunk
            for the data.

        Returns:
            bool: True if the chunk size is valid, False otherwise.
        """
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
        """
        Search for the most relevant documents for a given query.

        Args:
            query (str): The query to search for.
            k (int = 5): The number of results to return.
        """
        print("Searching for query:", query)
        results = Search().search_query(query, k)
        print("\nResults:")
        for result in results:
            print(
                f"  {result.file_path}",
                f" [{result.first_character_index}",
                f":{result.last_character_index}]",
                sep=""
            )

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
    ) -> None:
        """
        Search for the most relevant documents for a given dataset.

        Args:
            dataset_path (str): The path to the dataset (Json format).
            k (int): The number of document to retrieve.
            save_directory (str): The directory to save the answer.
        """
        Search().search_dataset(dataset_path, k, save_directory)

    def answer(self, query: str, k: int = 5) -> None:
        """
        Search for the most relevant documents for a given query and
        generate an answer.

        Args:
            query (str): The query to search for.
            k (int = 5): The number of results to return.
        """
        print("Searching for query:", query)
        results = Search().search_query(query, k)
        print("\nResults:")
        for result in results:
            print(
                f"  {result.file_path}",
                f" [{result.first_character_index}",
                f":{result.last_character_index}]",
                sep=""
            )
        print(Answer().answer(query, sources=results))

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """
        Generate answers for a given dataset of student search results.

        Args:
            student_search_results_path (str): The path to the dataset
                of student search results (Json format).
            save_directory (str): The directory to save the answers.
        """
        Answer().answer_dataset(student_search_results_path, save_directory)


if __name__ == "__main__":
    Fire(RAG)
