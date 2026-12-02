"""SQLite-backed cache for search results."""

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ..model import MinimalSource


class QueryCache:
    """Cache search results and evict entries beyond a fixed size."""

    MAX_ENTRIES = 4096
    VERSION = 1

    def __init__(self, path: Path) -> None:
        """
        Initialize the cache database and its results table.

        Args:
            path (Path): The path to the SQLite cache database.
        """
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._path, timeout=30)) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS query_results (
                        cache_key TEXT PRIMARY KEY,
                        results TEXT NOT NULL,
                        accessed_at REAL NOT NULL
                    )
                    """
                )

    def get(
        self,
        query: str,
        k: int,
        mode: str,
        index_version: str,
    ) -> list[MinimalSource] | None:
        """
        Retrieve cached sources and update the entry's access time.

        Args:
            query (str): The search query.
            k (int): The requested number of results.
            mode (str): The retrieval mode.
            index_version (str): The version identifier for the search index.
        Returns:
            list[MinimalSource] | None: The cached sources, or ``None`` if
                there is no matching entry.
        """
        key = self._key(query, k, mode, index_version)
        with closing(sqlite3.connect(self._path, timeout=30)) as connection:
            with connection:
                row = connection.execute(
                    "SELECT results FROM query_results WHERE cache_key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    return None
                connection.execute(
                    """
                    UPDATE query_results
                    SET accessed_at = ?
                    WHERE cache_key = ?
                    """,
                    (time.time(), key),
                )
        return [
            MinimalSource.model_validate(result)
            for result in json.loads(row[0])
        ]

    def set(
        self,
        query: str,
        k: int,
        mode: str,
        index_version: str,
        results: list[MinimalSource],
    ) -> None:
        """
        Store search results and remove entries beyond the cache limit.

        Args:
            query (str): The search query.
            k (int): The requested number of results.
            mode (str): The retrieval mode.
            index_version (str): The version identifier for the search index.
            results (list[MinimalSource]): The sources to cache.
        """
        key = self._key(query, k, mode, index_version)
        serialized_results = json.dumps(
            [result.model_dump(mode="json") for result in results],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with closing(sqlite3.connect(self._path, timeout=30)) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO query_results (cache_key, results, accessed_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        results = excluded.results,
                        accessed_at = excluded.accessed_at
                    """,
                    (key, serialized_results, time.time()),
                )
                connection.execute(
                    """
                    DELETE FROM query_results
                    WHERE cache_key IN (
                        SELECT cache_key
                        FROM query_results
                        ORDER BY accessed_at DESC, rowid DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (self.MAX_ENTRIES,),
                )

    @classmethod
    def _key(
        cls,
        query: str,
        k: int,
        mode: str,
        index_version: str,
    ) -> str:
        """
        Create a stable key for a search request and index version.

        Args:
            query (str): The search query.
            k (int): The requested number of results.
            mode (str): The retrieval mode.
            index_version (str): The version identifier for the search index.
        Returns:
            str: The SHA-256 digest identifying the cache entry.
        """
        value = json.dumps(
            [cls.VERSION, index_version, mode, k, query],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
