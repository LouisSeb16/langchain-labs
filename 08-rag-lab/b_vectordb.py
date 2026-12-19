import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


class VectorDB:
    def __init__(self):
        self.embedder = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        self.texts: list[str] = []
        self.matrix = np.empty((0, 0))  # one row per chunk
        self.query_cache: dict[str, np.ndarray] = {}
        self.dims: int | None = None  # None means use all 3072 numbers
        self.normalize = True

    def add(self, texts: list[str]) -> None:
        self.texts = texts
        vectors = self.embedder.embed_documents(texts)  # list of lists
        self.matrix = np.array(vectors)  # shape: (num_chunks, 3072)

    def search(self, query: str, k: int = 3, threshold: float = 0.0):
        if query not in self.query_cache:
            self.query_cache[query] = np.array(self.embedder.embed_query(query))
        q = self.query_cache[query]  # shape: (3072,)
        matrix = self.matrix
        if self.dims:
            matrix, q = matrix[:, : self.dims], q[: self.dims]  # keep first N numbers
            if self.normalize:  # divide each vector by its own length
                matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
                q = q / np.linalg.norm(q)
        scores = matrix @ q  # one dot product per chunk
        best_first = np.argsort(scores)[::-1]  # indexes, highest score first
        results = []
        for i in best_first[:k]:
            if scores[i] >= threshold:
                results.append((float(scores[i]), self.texts[i]))
        return results


def load_chunks(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = [p.strip() for p in text.split("\n\n")]
    return [p for p in parts if p and not p.startswith("#")]


if __name__ == "__main__":
    chunks = load_chunks("handbook.md")
    print(f"{len(chunks)} chunks\n")

    db = VectorDB()
    db.add(chunks)
    print("matrix shape:", db.matrix.shape, "\n")

    for question in [
        "How many vacation days do I get?",
        "Can I work from home?",
        "What is the dress code?",
    ]:
        print("Q:", question)
        hits = db.search(question, k=3, threshold=0.70)
        if not hits:
            print("  (nothing above the threshold)")
        for score, text in hits:
            print(f"  {score:.3f}  {text[:70]}...")