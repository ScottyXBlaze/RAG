"""Module containing the basic vector embeeding class."""

from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from tqdm import tqdm

from ..model import MinimalSource, MinimalSourceContent


class VectorIndex:
    """Basic vector index class using sentence_transformer."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    BATCH_SIZE = 64

    def __init__(self, path: Path, model_name: str = MODEL_NAME) -> None:
        """
        Everything starts here.

        Args:
            path (Path): The path to save the indexed data.
            model_name (str = MODEL_NAME): The name of themodel.
        Returns:
            None:: Description of return value.
        """
        self._path = path
        self._model_name = model_name
        self._embedding_model: TextEmbedding | None = None
        self._embeddings: np.ndarray | None = None
        self._sources: list[MinimalSource] | None = None

    def _get_embedding_model(self) -> TextEmbedding:
        if self._embedding_model is None:
            self._embedding_model = TextEmbedding(
                model_name=self._model_name,
                providers=["CPUExecutionProvider"],
            )
        return self._embedding_model

    def build(self, documents: list[MinimalSourceContent]) -> None:
        """
        Build a vector index from document chunks.

        Args:
            documents (list[MinimalSourceContent]): Document chunks to embed.

        Raises:
            ValueError: If no document chunks are provided.
        """
        if not documents:
            raise ValueError(
                "Cannot build a vector index without document chunks."
            )

        embeddings = self._embed_documents(documents)
        sources = [
            MinimalSource(
                file_path=document.file_path,
                first_character_index=document.first_character_index,
                last_character_index=document.last_character_index,
            )
            for document in documents
        ]
        self._save(embeddings, sources)
        self._embeddings = embeddings
        self._sources = sources

    def update(
        self,
        documents: list[MinimalSourceContent],
        changed_paths: set[str],
    ) -> None:
        """
        Update the vector index while retaining unchanged source chunks.

        Args:
            documents (list[MinimalSourceContent]): Current document chunks.
            changed_paths (set[str]): Paths whose chunks must be re-embedded.

        Raises:
            ValueError: If the updated index would contain no chunks.
        """
        if self._path.is_file():
            self._load()
        else:
            self._embeddings = None
            self._sources = None

        current_paths = {document.file_path for document in documents}
        documents_to_embed = (
            documents
            if self._embeddings is None or self._sources is None
            else [
                document
                for document in documents
                if document.file_path in changed_paths
            ]
        )
        new_embeddings = (
            self._embed_documents(documents_to_embed)
            if documents_to_embed
            else None
        )
        new_sources = [
            MinimalSource(
                file_path=document.file_path,
                first_character_index=document.first_character_index,
                last_character_index=document.last_character_index,
            )
            for document in documents_to_embed
        ]

        if self._embeddings is None or self._sources is None:
            if new_embeddings is None:
                raise ValueError(
                    "Cannot build a vector index without document chunks."
                )
            embeddings = new_embeddings
            sources = new_sources
        else:
            keep_indices = [
                index
                for index, source in enumerate(self._sources)
                if source.file_path in current_paths
                and source.file_path not in changed_paths
            ]
            retained_embeddings = self._embeddings[keep_indices]
            retained_sources = [self._sources[index] for index in keep_indices]
            if new_embeddings is None:
                embeddings = retained_embeddings
                sources = retained_sources
            else:
                embeddings = np.concatenate(
                    [retained_embeddings, new_embeddings], axis=0
                )
                sources = retained_sources + new_sources

        if not sources:
            raise ValueError(
                "Cannot build a vector index without document chunks."
            )
        self._save(embeddings, sources)
        self._embeddings = embeddings
        self._sources = sources

    def index_exists(self) -> bool:
        """Return whether the vector index file exists."""
        return self._path.is_file()

    def _embed_documents(
        self,
        documents: list[MinimalSourceContent],
    ) -> np.ndarray:
        print(f"Embedding {len(documents)} chunks on CPU...")
        vectors = list(
            tqdm(
                self._get_embedding_model().embed(
                    (document.content for document in documents),
                    batch_size=self.BATCH_SIZE,
                    parallel=None,
                ),
                total=len(documents),
                desc="Embedding chunks",
                unit="chunks",
                leave=False,
            )
        )
        embeddings = np.asarray(vectors, dtype=np.float32)
        if len(embeddings) != len(documents):
            raise ValueError(
                "The embedding model returned a different number of vectors "
                "than document chunks."
            )
        return self._normalize(embeddings)

    def _save(
        self,
        embeddings: np.ndarray,
        sources: list[MinimalSource],
    ) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self._path.with_name(f"{self._path.name}.tmp")
        try:
            with temporary_path.open("wb") as file:
                np.savez(
                    file,
                    embeddings=embeddings,
                    sources=np.asarray(
                        [source.model_dump_json() for source in sources]
                    ),
                    model_name=np.asarray(self._model_name),
                )
            temporary_path.replace(self._path)
        finally:
            temporary_path.unlink(missing_ok=True)
        print(f"Saved semantic vector index to '{self._path}'.")

    def search(self, query: str, k: int = 5) -> list[MinimalSource]:
        """
        Search the vector index for sources closest to a query.

        Args:
            query (str): Search query text.
            k (int = 5): Maximum number of sources to return.

        Returns:
            list[MinimalSource]: Most relevant indexed sources.

        Raises:
            ValueError: If k is not positive or embedding dimensions differ.
        """
        if k < 1:
            raise ValueError("k must be a positive integer.")
        if not query.strip():
            return []

        self._load()
        if self._embeddings is None or self._sources is None:
            return []

        query_vector = np.asarray(
            next(iter(self._get_embedding_model().query_embed(query))),
            dtype=np.float32,
        )
        query_vector = self._normalize(query_vector.reshape(1, -1))[0]
        if query_vector.shape[0] != self._embeddings.shape[1]:
            raise ValueError(
                "Query embedding dimension does not match the saved index."
            )
        scores = self._embeddings @ query_vector
        result_count = min(k, len(self._sources))
        best_indices = np.argpartition(scores, -result_count)[-result_count:]
        best_indices = best_indices[np.argsort(scores[best_indices])[::-1]]
        return [self._sources[int(index)] for index in best_indices]

    def _load(self) -> None:
        if self._embeddings is not None and self._sources is not None:
            return
        if not self._path.is_file():
            raise FileNotFoundError(
                f"Semantic vector index not found at '{self._path}'. "
                "Run 'uv run -m src index' to create it."
            )

        with np.load(self._path, allow_pickle=False) as index:
            stored_model = str(index["model_name"].item())
            if stored_model != self._model_name:
                raise ValueError(
                    f"Vector index uses '{stored_model}', expected "
                    f"'{self._model_name}'. Rebuild the index."
                )
            embeddings = np.asarray(index["embeddings"], dtype=np.float32)
            sources = [
                MinimalSource.model_validate_json(source)
                for source in index["sources"].tolist()
            ]
        if len(embeddings) != len(sources):
            raise ValueError(
                "Vector index has a different number of vectors and sources."
            )
        self._embeddings = embeddings
        self._sources = sources

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Cannot normalize a zero-length embedding.")
        normalized: np.ndarray = vectors / norms
        return normalized
