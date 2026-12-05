"""Module to run the RAG project."""

import sys

from .utils import print_warning

if __name__ == "__main__":
    try:
        from fire import Fire

        from .main import RAG

        Fire(RAG)
    except KeyboardInterrupt:
        print("\nProcess ended")
    except Exception as error:
        print_warning("Command failed.", str(error), type="error")
        sys.exit(1)
