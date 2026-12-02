"""Shared console and filesystem utilities."""

import sys
from typing import Literal
from pathlib import Path


def print_warning(
    *errors: str,
    type: Literal["warning", "error"] = "warning",
) -> None:
    """
    Print a warning or error message to standard error.

    Args:
        *errors (str): Message lines to print.
        type (Literal["warning", "error"] = "warning"): The message severity.
    """
    print(
        (
            "\033[91m {}\033[00m".format("[ERROR]:")
            if type == "error"
            else "\033[93m {}\033[00m".format("[WARNING]:")
        ),
        file=sys.stderr,
    )
    for error in errors:
        print("	", error, file=sys.stderr)


class FileManager:
    """Validate file paths and create directories used by the application."""

    @staticmethod
    def check_file(path: str) -> bool:
        """
        Check that a path exists and refers to a file.

        Args:
            path (str): The path to check.
        Returns:
            bool: Whether the path exists and is a file.
        """
        if not Path(path).exists():
            print_warning(f"Path {path} does not exist.", type="error")
            return False
        if not Path(path).is_file():
            print_warning(f"Path {path} is not a file.", type="error")
            return False
        return True

    @staticmethod
    def create_directory(path: str) -> None:
        """
        Create a directory and any missing parent directories.

        Args:
            path (str): The directory path to create.
        """
        if not Path(path).exists():
            Path(path).mkdir(parents=True, exist_ok=True)
