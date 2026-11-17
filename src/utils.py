import sys
from typing import Literal
from pathlib import Path


def print_warning(
    *errors: str,
    type: Literal["warning", "error"] = "warning",
) -> None:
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
    @staticmethod
    def check_file(path: str) -> bool:
        if not Path(path).exists():
            print_warning(f"Path {path} does not exist.", type="error")
            return False
        if not Path(path).is_file():
            print_warning(f"Path {path} is not a file.", type="error")
            return False
        return True

    @staticmethod
    def create_directory(path: str) -> None:
        if not Path(path).exists():
            Path(path).mkdir(parents=True, exist_ok=True)
