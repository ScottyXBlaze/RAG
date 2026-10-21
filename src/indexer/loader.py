from pathlib import Path
from typing import Generator

from src.utils import print_warning

from pydantic import BaseModel


class LoadedDocument(BaseModel):
    file_path: str
    content: str
    file_type: str


class Loader:

    SUPPORTED = {
        ".py": "python",
        ".md": "markdown",
        ".txt": "markdown",
    }

    @staticmethod
    def load_documents(
        directory: Path,
    ) -> Generator[LoadedDocument, None, None]:
        if not directory.exists():
            raise FileNotFoundError(f"File {directory.name} cannot be found")

        for file in directory.rglob("*"):
            if not file.is_file():
                continue
            extension = file.suffix.lower()
            if extension not in Loader.SUPPORTED:
                continue
            try:
                with file.open("r") as f:
                    content = f.read()
            except OSError as e:
                print_warning(f"Cannot read the file {file.name}", str(e))
                continue
            yield LoadedDocument(
                file_path=file.as_posix(),
                content=content,
                file_type=Loader.SUPPORTED[extension],
            )

    @staticmethod
    def get_nb_documents(directory: Path) -> int:
        total_files = 0
        if not directory.exists():
            raise FileNotFoundError(f"File {directory.name} cannot be found")
        for file in directory.rglob("*"):
            if not file.is_file():
                continue
            if file.suffix.lower() in Loader.SUPPORTED:
                total_files += 1
        return total_files
