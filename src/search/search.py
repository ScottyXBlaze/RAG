import json
from pathlib import Path

import bm25s
import Stemmer

from src.model.students import StudentSearchResults

from ..model import RagDataset, MinimalSearchResults, MinimalSource
from ..utils import FileManager, print_warning


class Search:
    def __init__(self) -> None:
        self.bm25 = bm25s.BM25.load(
            Path("data", "processed"), load_corpus=True
        )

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
        with open(dataset_path, "r") as file:
            datasets = RagDataset.model_validate(json.load(file))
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
        with open(Path(save_directory, file_name), "w") as file:
            file.write(obj)
        print(f"Search completed and results saved in '{save_directory}/'")

    def validate_path(self, path: str) -> bool:
        """
        Validate the path to the dataset.

        Args:
            path (str): The path to the dataset.

        Returns:
            bool: True if the path is valid, False otherwise.
        """
        if not Path(path).exists():
            print(f"Path {path} does not exist.")
            return False
        if not Path(path).is_file():
            print(f"Path {path} is not a file.")
            return False
        return True
