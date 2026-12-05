"""Search indexed documents using lexical, semantic, or hybrid retrieval."""

import hashlib
import json
import sys
from pathlib import Path

import bm25s
import Stemmer
from tqdm import tqdm

from ..indexer.vector import VectorIndex
from ..model import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from ..utils import FileManager, print_warning
from .cache import QueryCache


class Search:
    """Retrieve relevant sources from the local search index."""

    RRF_RANK_CONSTANT = 60
    INDEX_FILES = (
        "data.csc.index.npy",
        "indices.csc.index.npy",
        "indptr.csc.index.npy",
        "vocab.index.json",
        "params.index.json",
        "corpus.jsonl",
        "semantic_vectors.npz",
        "incremental_manifest.json",
    )

    def __init__(self) -> None:
        """Initialize the search indexes and the query-result cache."""
        index_path = Path("data", "processed")
        self._index_path = index_path
        self._bm25: bm25s.BM25 | None = None
        self.vector_index = VectorIndex(index_path / "semantic_vectors.npz")
        self._index_version = self._get_index_version(index_path)
        self.query_cache = QueryCache(index_path / "query_cache.sqlite3")

    def _get_bm25(self) -> bm25s.BM25:
        """
        Load and return the BM25 index, loading it only once.

        Returns:
            bm25s.BM25: The loaded lexical search index.
        """
        if self._bm25 is not None:
            return self._bm25
        lexical_files = (
            "data.csc.index.npy",
            "indices.csc.index.npy",
            "indptr.csc.index.npy",
            "vocab.index.json",
            "params.index.json",
            "corpus.jsonl",
        )
        if not all(
            (self._index_path / name).is_file() for name in lexical_files
        ):
            print_warning(
                "No lexical index found in 'data/processed'.",
                "Please run 'uv run -m src index' to create the BM25 model",
                type="error",
            )
            sys.exit(1)
        try:
            self._bm25 = bm25s.BM25.load(self._index_path, load_corpus=True)
        except (FileNotFoundError, OSError, ValueError):
            print_warning(
                "No index found in 'data/processed' or is corrupted.",
                "Please run 'uv run -m src index' to create the BM25 model",
                type="error",
            )
            sys.exit(1)
        return self._bm25

    def search_query(
        self,
        query: str,
        k: int = 5,
        semantic: bool = False,
        hybrid: bool = False,
    ) -> list[MinimalSource]:
        """
        Search for sources using the selected retrieval mode.

        Args:
            query (str): The text to search for.
            k (int = 5): The maximum number of sources to return.
            semantic (bool = False): Whether to use semantic retrieval.
            hybrid (bool = False): Whether to combine lexical and semantic
                retrieval.
        Returns:
            list[MinimalSource]: The matching sources, ordered by relevance.
        Raises:
            ValueError: If semantic and hybrid retrieval are both requested,
                or if ``k`` is less than one.
        """
        if not query:
            print_warning("Query must have a word.", type="error")
            return []
        if type(semantic) is not bool or type(hybrid) is not bool:
            raise ValueError("semantic and hybrid must be booleans.")
        if semantic and hybrid:
            raise ValueError("Choose either semantic or hybrid retrieval.")
        if k < 1:
            raise ValueError("k must be a positive integer.")
        mode = "hybrid" if hybrid else "semantic" if semantic else "lexical"
        cached_results = self.query_cache.get(
            query, k, mode, self._index_version
        )
        if cached_results is not None:
            return cached_results
        results = self._search_uncached(query, k, semantic, hybrid)
        self.query_cache.set(query, k, mode, self._index_version, results)
        return results

    def _search_uncached(
        self,
        query: str,
        k: int,
        semantic: bool,
        hybrid: bool,
    ) -> list[MinimalSource]:
        """
        Run retrieval without checking or updating the query cache.

        Args:
            query (str): The text to search for.
            k (int): The maximum number of sources to return.
            semantic (bool): Whether to use semantic retrieval.
            hybrid (bool): Whether to combine lexical and semantic retrieval.
        Returns:
            list[MinimalSource]: The matching sources, ordered by relevance.
        """
        if semantic:
            return self.vector_index.search(query, k)
        if hybrid:
            lexical_results = self.search_query(query, k)
            semantic_results = self.search_query(query, k, semantic=True)
            return self._reciprocal_rank_fusion(
                lexical_results, semantic_results, k
            )

        result: list[MinimalSource] = []
        bm25 = self._get_bm25()
        if not bm25.corpus:
            return []
        query_tokens = bm25s.tokenize(
            query,
            stemmer=Stemmer.Stemmer("english"),
        )
        if k > len(bm25.corpus):
            print_warning(
                f"Request '{k}' is too large",
                f"Setting k to {len(bm25.corpus)}",
            )
            k = len(bm25.corpus)
        results, scores = bm25.retrieve(query_tokens, k=k)
        for i in range(results.shape[1]):
            doc, _ = results[0, i], scores[0, i]
            result.append(MinimalSource.model_validate_json(doc["text"]))
        return result

    def _reciprocal_rank_fusion(
        self,
        lexical_results: list[MinimalSource],
        semantic_results: list[MinimalSource],
        k: int,
    ) -> list[MinimalSource]:
        """
        Combine lexical and semantic rankings using reciprocal rank fusion.

        Args:
            lexical_results (list[MinimalSource]): Sources ranked by lexical
                retrieval.
            semantic_results (list[MinimalSource]): Sources ranked by
                semantic retrieval.
            k (int): The maximum number of combined sources to return.
        Returns:
            list[MinimalSource]: Unique sources ordered by their combined
                reciprocal-rank scores.
        """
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

    @classmethod
    def _get_index_version(cls, index_path: Path) -> str:
        """
        Build a version identifier from the index files' metadata.

        Args:
            index_path (Path): The directory containing the index files.
        Returns:
            str: A SHA-256 digest of the index file signatures.
        """
        signatures: list[tuple[str, int | None, int | None]] = []
        for name in cls.INDEX_FILES:
            try:
                stat = (index_path / name).stat()
            except FileNotFoundError:
                signatures.append((name, None, None))
            else:
                signatures.append((name, stat.st_size, stat.st_mtime_ns))
        value = json.dumps(signatures, separators=(",", ":"))
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str,
        semantic: bool = False,
        hybrid: bool = False,
    ) -> None:
        """
        Search each question in a dataset and save its retrieved sources.

        Args:
            dataset_path (str): The path to the input question dataset.
            k (int): The maximum number of sources to retrieve per question.
            save_directory (str): The directory in which to save results.
            semantic (bool = False): Whether to use semantic retrieval.
            hybrid (bool = False): Whether to combine lexical and semantic
                retrieval.
        """
        if type(semantic) is not bool or type(hybrid) is not bool:
            raise ValueError("semantic and hybrid must be booleans.")
        if semantic and hybrid:
            raise ValueError("Choose either semantic or hybrid retrieval.")
        if k < 1:
            raise ValueError("k must be a positive integer.")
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
        with tqdm(
            datasets.rag_questions,
            total=len(datasets.rag_questions),
            desc="Searching questions",
            unit="questions",
            leave=False,
        ) as questions:
            for question in questions:
                search_results.append(
                    MinimalSearchResults(
                        question_id=question.question_id,
                        question=question.question,
                        retrieved_sources=self.search_query(
                            question.question, k, semantic, hybrid
                        ),
                    ),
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
