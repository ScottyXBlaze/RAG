"""Build and maintain the RAG application's document indexes.

The indexer loads supported source files, splits them into chunks, and stores
the chunks in a BM25 index and a semantic vector index. A manifest of file
content hashes and cached chunks lets subsequent runs reprocess only changed
files and remove chunks for deleted files.
"""

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from ..model import MinimalSourceContent
from ..utils import print_warning
from .bm25 import BM25Index
from .chunker import Chunker
from .loader import LoadedDocument, Loader
from .vector import VectorIndex


class IndexManifest(BaseModel):
    """Persist indexing settings and source-file hashes."""

    version: int = 1
    chunk_size: int
    file_hashes: dict[str, str]


class Indexer:
    """Create and incrementally update BM25 and optional semantic indexes."""

    def __init__(self, path: Path) -> None:
        """
        Initialize index builders and cache path.

        Args:
            path (Path): The directory to save the indexed files.
        """
        self.chunker = Chunker()
        self.path = path
        self.index = BM25Index(path)
        self.vector_index = VectorIndex(path / "semantic_vectors.npz")
        self._manifest_path = path / "incremental_manifest.json"
        self._chunks_path = path / "file_chunks"

    def index_documents(
        self,
        path: Path,
        max_chunk_size: int = 2000,
        semantic: bool = False,
    ) -> None:
        """
        Index supported files, reusing cached chunks when files are unchanged.

        Changed files are rechunked, deleted files are removed from both
        lexical and semantic indexes when semantic indexing is enabled.
        Lexical indexing is always performed.

        Args:
            path (Path): The path of all the file to be indexed.
            max_chunk_size (int = 2000): The chunk size of the chunk.
            semantic (bool = False): Whether to build or update the semantic
                vector index.
        """
        if type(semantic) is not bool:
            raise ValueError("semantic must be a boolean.")

        manifest = self._load_manifest()
        chunk_size_changed = (
            manifest is not None and manifest.chunk_size != max_chunk_size
        )
        old_hashes = manifest.file_hashes if manifest else {}
        previous_hashes = (
            old_hashes if manifest and not chunk_size_changed else {}
        )
        file_hashes: dict[str, str] = {}
        changed_paths: set[str] = set()

        number_of_documents = Loader.get_nb_documents(path)
        for value in tqdm(
            Loader.load_documents(path),
            f"Checking {number_of_documents} source files...",
            number_of_documents,
            unit="files",
            leave=False,
        ):
            file_hash = hashlib.sha256(
                value.content.encode("utf-8")
            ).hexdigest()
            file_hashes[value.file_path] = file_hash

            cache_path = self._cache_path(value.file_path)
            if (
                previous_hashes.get(value.file_path) == file_hash
                and cache_path.is_file()
            ):
                continue

            chunks = self._chunk_document(value, max_chunk_size)
            changed_paths.add(value.file_path)
            self._save_cached_chunks(value.file_path, chunks)

        deleted_paths = set(old_hashes) - set(file_hashes)
        changed_paths.update(deleted_paths)

        bm25_ready = self._has_bm25_index()
        vector_ready = self.vector_index.index_exists()
        indexes_ready = bm25_ready and (vector_ready if semantic else True)
        if not changed_paths and indexes_ready:
            print("No source files changed; indexes are up to date.")
            return

        if changed_paths:
            print(
                f"Re-indexing {len(changed_paths - deleted_paths)} changed "
                f"files and removing {len(deleted_paths)} deleted files."
            )

        for file_path in file_hashes:
            cached_chunks = self._load_cached_chunks(file_path)
            self.index.add_documents(cached_chunks)

        if not bm25_ready or changed_paths:
            if manifest is not None:
                print(
                    "Rebuilding the global BM25 ranking data from cached "
                    "chunks..."
                )
            self.index.rebuild()

        if semantic and (not vector_ready or changed_paths):
            self.vector_index.update(self.index.documents, changed_paths)

        self._save_manifest(
            IndexManifest(
                chunk_size=max_chunk_size,
                file_hashes=file_hashes,
            )
        )
        self._remove_deleted_caches(deleted_paths)

    def _chunk_document(
        self, document: LoadedDocument, max_chunk_size: int
    ) -> list[MinimalSourceContent]:
        """
        Split a loaded document using the splitter for its file type.

        Args:
            document (LoadedDocument): The loaded document.
            max_chunk_size (int): The maximum size of the chunk.
        Returns:
            list[MinimalSourceContent]: The list of the loaded chunk with
                his content.
        """
        if document.file_type == "markdown":
            return self.chunker.chunk_markdown(document, max_chunk_size)
        return self.chunker.chunk_python(document, max_chunk_size)

    def _load_manifest(self) -> IndexManifest | None:
        """Load and validate the incremental manifest, if it exists."""
        if not self._manifest_path.is_file():
            return None
        try:
            with self._manifest_path.open(encoding="utf-8") as file:
                manifest = IndexManifest.model_validate(json.load(file))
        except (OSError, json.JSONDecodeError, ValidationError) as error:
            raise ValueError(
                f"Cannot read incremental index manifest "
                f"'{self._manifest_path}': {error}"
            ) from error
        if manifest.version != 1:
            raise ValueError(
                f"Unsupported incremental index manifest version "
                f"{manifest.version}."
            )
        return manifest

    def _cache_path(self, file_path: str) -> Path:
        """
        Return the cache file path derived from a source path.

        Args:
            file_path (str): The path of the file.
        Returns:
            Path: The cached file.
        """
        file_hash = hashlib.sha256(file_path.encode("utf-8")).hexdigest()
        return self._chunks_path / f"{file_hash}.json"

    def _load_cached_chunks(
        self,
        file_path: str,
    ) -> list[MinimalSourceContent]:
        """Load and validate the cached chunks for a source file."""
        cache_path = self._cache_path(file_path)
        try:
            with cache_path.open(encoding="utf-8") as file:
                cached_chunks = json.load(file)
            return [
                MinimalSourceContent.model_validate(chunk)
                for chunk in cached_chunks
            ]
        except (OSError, json.JSONDecodeError, ValidationError) as error:
            raise ValueError(
                f"Cannot read cached chunks for '{file_path}' at "
                f"'{cache_path}': {error}. Re-run indexing after removing "
                "the incremental manifest and chunk cache."
            ) from error

    def _save_cached_chunks(
        self, file_path: str, chunks: list[MinimalSourceContent]
    ) -> None:
        """
        Atomically save a source file's chunks to the local cache.

        Args:
            file_path (str): The path to the file.
            chunks (list[MinimalSourceContent]): The list of chunks.
        """
        self._chunks_path.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path(file_path)
        temporary_path = cache_path.with_name(f"{cache_path.name}.tmp")
        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    [chunk.model_dump() for chunk in chunks],
                    file,
                    ensure_ascii=False,
                )
            temporary_path.replace(cache_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _save_manifest(self, manifest: IndexManifest) -> None:
        """
        Atomically persist the current incremental indexing manifest.

        Args:
            manifest (IndexManifest): The metadata to save.
        """
        self.path.mkdir(parents=True, exist_ok=True)
        temporary_path = self._manifest_path.with_name(
            f"{self._manifest_path.name}.tmp"
        )
        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                file.write(manifest.model_dump_json(indent=2))
            temporary_path.replace(self._manifest_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def _has_bm25_index(self) -> bool:
        """Return whether all required BM25 index files are present."""
        return all(
            (self.path / name).is_file()
            for name in (
                "data.csc.index.npy",
                "indices.csc.index.npy",
                "indptr.csc.index.npy",
                "vocab.index.json",
                "params.index.json",
                "corpus.jsonl",
            )
        )

    def _remove_deleted_caches(self, deleted_paths: set[str]) -> None:
        """
        Remove cached chunks for deleted files.

        Args:
            deleted_paths (set[str]): The set of paths to be deleted.
        """
        for file_path in deleted_paths:
            try:
                self._cache_path(file_path).unlink(missing_ok=True)
            except OSError as error:
                print_warning(
                    f"Could not remove cached chunks for '{file_path}'.",
                    str(error),
                )
