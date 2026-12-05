"""Module containing a loader for all the files."""

from pathlib import Path
from typing import ClassVar, Generator

from pydantic import BaseModel

from ..model import MinimalSource, MinimalSourceContent
from ..utils import print_warning


class LoadedDocument(BaseModel):
    """Model for loaded file."""

    file_path: str
    content: str
    file_type: str


class Loader:
    """Basic loader class."""

    SUPPORTED: ClassVar[dict[str, str]] = {
        ".py": "python",
        ".md": "markdown",
        ".txt": "markdown",
    }

    @staticmethod
    def load_documents(
        directory: Path,
    ) -> Generator[LoadedDocument, None, None]:
        """
        Load all supported document in a directory.

        Args:
            directory (Path): The directory to load.
        Returns:
            Generator[LoadedDocument, None, None]: The loaded file.
        """
        if not directory.exists():
            raise FileNotFoundError(f"File {directory.name} cannot be found")

        for file in directory.rglob("*"):
            if not file.is_file():
                continue
            extension = file.suffix.lower()
            if extension not in Loader.SUPPORTED:
                continue
            try:
                with file.open("r", encoding="utf-8") as f:
                    content = f.read()
            except (OSError, UnicodeError) as e:
                print_warning(f"Cannot read the file {file.name}", str(e))
                continue
            yield LoadedDocument(
                file_path=file.as_posix(),
                content=content,
                file_type=Loader.SUPPORTED[extension],
            )

    @staticmethod
    def get_nb_documents(directory: Path) -> int:
        """
        Get the number of supported document in a directory.

        Args:
            directory (Path): The directory to check.
        Returns:
            int: The number of supported documents.
        """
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
        """
        Load every source and get his content.

        Args:
            sources (list[MinimalSource]): The list of source to get.
        Returns:
            list[MinimalSourceContent]: the loaded sources with content.
        """
        result: list[MinimalSourceContent] = []
        for source in sources:
            try:
                with open(source.file_path, encoding="utf-8") as file:
                    source_slice = slice(
                        source.first_character_index,
                        source.last_character_index,
                    )
                    content = file.read()[source_slice]
                result.append(
                    MinimalSourceContent(
                        file_path=source.file_path,
                        first_character_index=source.first_character_index,
                        last_character_index=source.last_character_index,
                        content=content,
                    )
                )
            except (OSError, UnicodeError) as error:
                print_warning(
                    f"Cannot read file '{source.file_path}'",
                    str(error),
                    type="error",
                )
        return result
