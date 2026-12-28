"""Deterministic smoke evaluation with synthetic vectors, not an accuracy claim."""
from tempfile import TemporaryDirectory
from pathlib import Path
from src.ingestion import extract_chunks
from src.retrieval import VectorStore

def main():
    corpus = [
        ("linux.txt", b"System calls connect user space with the kernel.", [1, 0, 0]),
        ("web.txt", b"CSS styles a storefront.", [0, 1, 0]),
        ("rag.txt", b"Retrieval uses document embeddings.", [0, 0, 1]),
    ]
    with TemporaryDirectory() as temp:
        store = VectorStore(Path(temp) / "eval.sqlite3")
        for filename, text, vec in corpus:
            store.add("test", "synthetic", extract_chunks(filename, text), [vec])
        ranks = []
        for filename, _, vec in corpus:
            hits = store.search("test", "synthetic", vec, 3)
            ranks.append(next(i for i, hit in enumerate(hits, 1) if hit.chunk.source == filename))
        print(f"Queries: {len(ranks)} | Recall@1: {sum(r == 1 for r in ranks)/len(ranks):.3f} | MRR: {sum(1/r for r in ranks)/len(ranks):.3f}")

if __name__ == "__main__":
    main()
