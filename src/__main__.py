if __name__ == "__main__":
    try:
        from fire import Fire
        from .main import RAG

        Fire(RAG)
    except KeyboardInterrupt:
        print("\nProcess ended")
