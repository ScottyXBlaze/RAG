import json
from pathlib import Path
import bm25s
import Stemmer

from ..model import MinimalSource


class BM25Index:
    def __init__(self) -> None:
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25()
        self.documents: list[MinimalSource] = []

    def add_documents(
        self, new_docs: list[MinimalSource], save_path: Path
    ) -> None:
        self.documents.extend(new_docs)

    def remove_path(self, path: str, save_path: Path) -> None:
        self.documents = [d for d in self.documents if d.file_path != path]

    def rebuild(self, save_path: Path) -> None:
        tokens = bm25s.tokenize(
            [d.content for d in self.documents],
            stemmer=self.stemmer,
            stopwords="en",
        )
        self.bm25 = bm25s.BM25()  # nouvelle instance, évite tout état résiduel
        self.bm25.index(tokens)
        self.bm25.save(save_path)
        # métadonnées, dans le même ordre que l'index
        (save_path / "documents.json").write_text(
            json.dumps(
                [d.model_dump() for d in self.documents]
            )  # ou d.__dict__ / asdict(d)
        )

    def search(self, query: str, k: int = 5) -> list[tuple[float, MinimalSource]]:
        q = bm25s.tokenize(
            query, stemmer=self.stemmer, stopwords="en", show_progress=False
        )
        k = min(k, len(self.documents))
        idx, scores = self.bm25.retrieve(q, k=k, show_progress=False)
        return [
            (float(s), self.documents[i]) for i, s in zip(idx[0], scores[0])
        ]
