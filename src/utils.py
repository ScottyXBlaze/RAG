import sys
from typing import Literal
from pathlib import Path


def print_warning(
    *errors: str,
    type: Literal["warning", "error"] = "warning",
) -> None:
    """
    Print a warning or error message to stderr.

    Args:
        type (Literal["warning", "error"] = "warning"): The type of error.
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
    """A class for managing file operations."""

    @staticmethod
    def check_file(path: str) -> bool:
        """
        Check if the file exists and is a file.

        Args:
            path (str): The path to the file.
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
        Create a directory if it does not exist.

        Args:
            path (str): The path to the directory.
        """
        if not Path(path).exists():
            Path(path).mkdir(parents=True, exist_ok=True)
