import sys
from typing import Literal


def print_warning(
    *errors: str,
    type: Literal["warning", "error"] = "warning",
) -> None:
    print("[WARNING]:" if type == "warning" else "[ERROR]:", file=sys.stderr)
    for error in errors:
        print("	", error, file=sys.stderr)
