from pathlib import Path
import bm25s
import Stemmer


from ..model import MinimalSourceContent, MinimalSource


class BM25Index:
    def __init__(self, path: Path) -> None:
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25()
        self.documents: list[MinimalSourceContent] = []
        self._path = path

    def add_documents(self, new_docs: list[MinimalSourceContent]) -> None:
        self.documents.extend(new_docs)

    def remove_path(self, path: str) -> None:
        self.documents = [d for d in self.documents if d.file_path != path]

    def rebuild(self) -> None:
        if not self.documents:
            raise ValueError(
                "Cannot build a BM25 index without document chunks."
            )

        print(f"Tokenizing {len(self.documents)} chunks...")
        tokens = bm25s.tokenize(
            [d.content for d in self.documents],
            stemmer=self.stemmer,
            stopwords="en",
        )
        self.bm25 = bm25s.BM25()
        print(f"Indexing {len(self.documents)} chunks...")
        self.bm25.index(tokens)
        minimal_sources = [
            MinimalSource(
                file_path=d.file_path,
                first_character_index=d.first_character_index,
                last_character_index=d.last_character_index,
            )
            for d in self.documents
        ]
        print(f"Saving indexed data to '{self._path}'...")
        self.bm25.save(
            self._path, corpus=[d.model_dump_json() for d in minimal_sources],
        )
        print("Indexing complete.")

    def search(
        self, query: str, k: int = 5
    ) -> list[tuple[float, MinimalSource]]:
        print("Searching for query:", query)
        q = bm25s.tokenize(
            query, stemmer=self.stemmer, stopwords="en", show_progress=False
        )
        k = min(k, len(self.documents))
        idx, scores = self.bm25.retrieve(q, k=k, show_progress=False)
        return [
            (float(s), self.documents[i]) for i, s in zip(idx[0], scores[0])
        ]
