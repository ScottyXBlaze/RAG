from pathlib import Path

from fire import Fire

from .utils import print_warning

from .indexer import Indexer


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
        try:
            max_chunk_size = int(max_chunk_size)
        except ValueError:
            print_warning(
                f"max_chunk_size must be an integer, got {max_chunk_size}",
                type="error",
            )
            return
        if not 20 <= max_chunk_size <= 2000:
            print_warning(
                "max_chunk_size must be between 20"
                + f" and 2000, got {max_chunk_size}",
                type="error",
            )
            return
        Indexer(Path("data", "processed")).index_documents(
            self._path, max_chunk_size
        )


if __name__ == "__main__":
    Fire(RAG)
