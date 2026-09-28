from pathlib import Path

from fire import Fire

from .chunker import Chunker


class RAG:
    def __init__(self) -> None:
        self.path = Path("data", "raw")

    def index(self, max_chunk_size: int = 2000) -> None:
        """
        Load, chunk and index data.

        Args:
            max_chunk_size (int = 2000): The maximum size of chunk
            for the data.
        """
        try:
            max_chunk_size = int(max_chunk_size)
            if not 20 <= max_chunk_size <= 2000:
                raise ValueError("can only be between 20 and 2000")
        except ValueError as e:
            print(f"Invalid input for max_size_chunk: '{e}'")
            return
        Chunker().chunk_documents(self.path, max_chunk_size)


if __name__ == "__main__":
    Fire(RAG)
