"""Module containing the BM25 part of the indexing."""

from pathlib import Path

import bm25s
import Stemmer

from ..model import MinimalSource, MinimalSourceContent


class BM25Index:
    """
    Basic indexer for the RAG using BM25.

    A lexical indexer.
    """

    def __init__(self, path: Path) -> None:
        """
        Indexer for the RAG using BM25.

        Args:
            path (Path): The path to save, load or search the index.
        """
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25()
        self.documents: list[MinimalSourceContent] = []
        self._path = path

    def add_documents(self, new_docs: list[MinimalSourceContent]) -> None:
        """
        Add a document to the indexer.

        Args:
            new_docs (list[MinimalSourceContent]): the new document to use.
        """
        self.documents.extend(new_docs)

    def remove_path(self, path: str) -> None:
        """
        Remove a document to the indexer.

        Args:
            path (list[MinimalSourceContent]): The path of the.
        """
        self.documents = [d for d in self.documents if d.file_path != path]

    def rebuild(self) -> None:
        """Rebuild the indexed dadabase."""
        if not self.documents:
            raise ValueError(
                "Cannot build a BM25 index without document chunks."
            )

        print(f"Tokenizing {len(self.documents)} chunks...")
        tokens = bm25s.tokenize(
            [d.content for d in self.documents],
            stemmer=self.stemmer,
            stopwords="en",
        )
        self.bm25 = bm25s.BM25()
        print(f"Indexing {len(self.documents)} chunks...")
        self.bm25.index(tokens)
        minimal_sources = [
            MinimalSource(
                file_path=d.file_path,
                first_character_index=d.first_character_index,
                last_character_index=d.last_character_index,
            )
            for d in self.documents
        ]
        print(f"Saving indexed data to '{self._path}'...")
        self.bm25.save(
            self._path,
            corpus=[d.model_dump_json() for d in minimal_sources],
        )
        print("Indexing complete.")

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[float, MinimalSource]]:
        """
        Search for query in the datasets.

        Args:
            query (str): The query to ask.
            k (int = 5): The number of answer to get.
        Returns:
            list[tuple[float, MinimalSource]]: The result.
        Raises:
            ValueError: If the query is empty, k is not positive, or the
                BM25 index has no documents.
        """
        if not query.strip():
            raise ValueError("query must contain text.")
        if k < 1:
            raise ValueError("k must be a positive integer.")
        if not self.documents:
            raise ValueError(
                "Cannot search a BM25 index without document chunks."
            )
        print("Searching for query:", query)
        q = bm25s.tokenize(
            query, stemmer=self.stemmer, stopwords="en", show_progress=False
        )
        k = min(k, len(self.documents))
        idx, scores = self.bm25.retrieve(q, k=k, show_progress=False)
        return [
            (float(s), self.documents[i]) for i, s in zip(idx[0], scores[0])
        ]
