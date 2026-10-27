import json
from pathlib import Path
import sys

import bm25s
import Stemmer


from ..model import (
    RagDataset,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
)
from ..utils import FileManager, print_warning


class Search:
    """Search class for retrieving relevant documents using BM25 algorithm."""

    def __init__(self) -> None:
        """Search class for retrieving documents using BM25 algorithm."""
        try:
            self.bm25 = bm25s.BM25.load(
                Path("data", "processed"), load_corpus=True
            )
        except FileNotFoundError:
            print_warning(
                "No index found in 'data/processed' or is corrupted.",
                "Please run 'uv run -m src index' to create the BM25 model",
                type="error",
            )
            sys.exit(1)
            self.bm25 = bm25s.BM25()

    def search_query(
        self,
        query: str,
        k: int = 5,
    ) -> list[MinimalSource]:
        """
        Search for the most relevant documents for a given query.

        Args:
            query (str): The query to search for.
            k (int = 5): The number of results to return.

        Returns:
            list[tuple[float, MinimalSource]]: A list of tuples containing
            the score and the content of the most relevant documents.
        """
        result: list[MinimalSource] = []
        if not self.bm25.corpus:
            return []
        query_tokens = bm25s.tokenize(
            query,
            stemmer=Stemmer.Stemmer("english"),
        )
        if k > len(self.bm25.corpus):
            print_warning(
                f"Request '{k}' is too large",
                f"Setting k to {len(self.bm25.corpus)}",
            )
            k = len(self.bm25.corpus)
        results, scores = self.bm25.retrieve(query_tokens, k=k)
        for i in range(results.shape[1]):
            doc, _ = results[0, i], scores[0, i]
            result.append(MinimalSource.model_validate_json((doc["text"])))
        return result

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
    ) -> None:
        """
        Search for the most relevant documents for a given dataset.

        Args:
            dataset_path (str): The path to the dataset.
            k (int): The number of results to return.
            save_directory (str): The path to save the results.
        """
        if not FileManager.check_file(dataset_path):
            return
        search_results: list[MinimalSearchResults] = []
        print("Loading dataset...")
        try:
            with open(dataset_path, "r") as file:
                datasets = RagDataset.model_validate(json.load(file))
        except Exception as e:
            print_warning(
                "Failed to load dataset.",
                str(e),
                type="error",
            )
            return
        print("Searching for relevant documents...")
        file_name = Path(dataset_path).name
        for question in datasets.rag_questions:
            search_results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=self.search_query(question.question, k),
                )
            )
        print(f"Saving results to {save_directory}...")
        result = StudentSearchResults(search_results=search_results, k=k)
        obj = json.dumps(result.model_dump(), indent=4)
        FileManager.create_directory(save_directory)
        try:
            with open(Path(save_directory, file_name), "w") as file:
                file.write(obj)
        except Exception as e:
            print_warning(
                f"Failed to save results to {save_directory}",
                str(e),
                type="error",
            )
            return
        print(f"Search completed and results saved in '{save_directory}/'")
