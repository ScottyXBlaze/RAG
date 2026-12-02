from pathlib import Path
from typing import Generator

import sys
from ..model import MinimalSourceContent, MinimalSource
from ..utils import print_warning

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

    @staticmethod
    def load_sources(
        sources: list[MinimalSource],
    ) -> list[MinimalSourceContent]:
        result: list[MinimalSourceContent] = []
        for source in sources:
            try:
                with open(source.file_path) as file:
                    content = file.read()[
                        source.first_character_index : source.last_character_index
                    ]
                result.append(
                    MinimalSourceContent(
                        file_path=source.file_path,
                        first_character_index=source.first_character_index,
                        last_character_index=source.last_character_index,
                        content=content,
                    )
                )
            except OSError:
                print_warning(
                    f"Cannot open file '{source.file_path}'",
                    "abording",
                    type="error",
                )
        return result
