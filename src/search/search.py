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
from ..indexer.vector import VectorIndex
from ..utils import FileManager, print_warning


class Search:
    RRF_RANK_CONSTANT = 60

    def __init__(self) -> None:
        index_path = Path("data", "processed")
        try:
            self.bm25 = bm25s.BM25.load(
                index_path, load_corpus=True
            )
        except FileNotFoundError:
            print_warning(
                "No index found in 'data/processed' or is corrupted.",
                "Please run 'uv run -m src index' to create the BM25 model",
                type="error",
            )
            sys.exit(1)
        self.vector_index = VectorIndex(
            index_path / "semantic_vectors.npz"
        )

    def search_query(
        self,
        query: str,
        k: int = 5,
        semantic: bool = False,
        hybrid: bool = False,
    ) -> list[MinimalSource]:
        if semantic and hybrid:
            raise ValueError("Choose either semantic or hybrid retrieval.")
        if k < 1:
            raise ValueError("k must be a positive integer.")
        if semantic:
            return self.vector_index.search(query, k)
        if hybrid:
            lexical_results = self.search_query(query, k)
            semantic_results = self.search_query(
                query, k, semantic=True
            )
            return self._reciprocal_rank_fusion(
                lexical_results, semantic_results, k
            )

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

    def _reciprocal_rank_fusion(
        self,
        lexical_results: list[MinimalSource],
        semantic_results: list[MinimalSource],
        k: int,
    ) -> list[MinimalSource]:
        scores: dict[tuple[str, int, int], float] = {}
        sources: dict[tuple[str, int, int], MinimalSource] = {}
        for ranking in (lexical_results, semantic_results):
            seen: set[tuple[str, int, int]] = set()
            for rank, source in enumerate(ranking, start=1):
                key = (
                    source.file_path,
                    source.first_character_index,
                    source.last_character_index,
                )
                if key in seen:
                    continue
                seen.add(key)
                scores[key] = scores.get(key, 0.0) + (
                    1.0 / (self.RRF_RANK_CONSTANT + rank)
                )
                sources[key] = source

        ranked_keys = sorted(
            scores,
            key=lambda key: scores[key],
            reverse=True,
        )
        return [sources[key] for key in ranked_keys[:k]]

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        semantic: bool = False,
        hybrid: bool = False,
    ) -> None:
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
                    retrieved_sources=self.search_query(
                        question.question, k, semantic, hybrid
                    ),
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
