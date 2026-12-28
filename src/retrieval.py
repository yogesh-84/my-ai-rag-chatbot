"""SQLite-backed, workspace-isolated local vector retrieval."""
import json
import math
import re
import secrets
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from .embeddings import validate_vector
from .ingestion import Chunk

MAX_COLLECTION_CHUNKS = 5000

def new_workspace() -> str:
    return secrets.token_hex(16)

def workspace_path(root: str | Path, token: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Workspace key must be 32 lowercase hexadecimal characters.")
    return Path(root) / f"{token}.sqlite3"

def collection_name(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,47}", name):
        raise ValueError("Collection names must be 1–48 letters, numbers, spaces, underscores or hyphens.")
    return name

def cosine(left, right) -> float:
    if len(left) != len(right) or not left:
        return -1.0
    ln = math.sqrt(sum(x*x for x in left))
    rn = math.sqrt(sum(y*y for y in right))
    return sum(x*y for x, y in zip(left, right)) / (ln * rn) if ln and rn else -1.0

@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

class VectorStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS chunks (
            collection TEXT NOT NULL, model TEXT NOT NULL, id TEXT NOT NULL,
            document_id TEXT NOT NULL, source TEXT NOT NULL, page INTEGER,
            text TEXT NOT NULL, vector TEXT NOT NULL,
            PRIMARY KEY(collection, model, id))""")

    def collections(self) -> list[str]:
        with closing(sqlite3.connect(self.path)) as db:
            return [row[0] for row in db.execute("SELECT DISTINCT collection FROM chunks ORDER BY collection")]

    def models(self, collection: str) -> list[str]:
        with closing(sqlite3.connect(self.path)) as db:
            return [r[0] for r in db.execute("SELECT DISTINCT model FROM chunks WHERE collection=?", (collection_name(collection),))]

    def add(self, collection: str, model: str, chunks: list[Chunk], vectors: list[list[float]]):
        collection = collection_name(collection)
        if not chunks or len(chunks) != len(vectors):
            raise ValueError("Each chunk must have one embedding.")
        vectors = [validate_vector(v) for v in vectors]
        if len({len(v) for v in vectors}) != 1:
            raise ValueError("Embeddings must use a consistent dimension.")
        documents = {c.document_id for c in chunks}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT DISTINCT model FROM chunks WHERE collection=?", (collection,)).fetchall()
            if current and current != [(model,)]:
                raise ValueError("Choose a new collection for a different embedding model.")
            existing = db.execute("SELECT vector FROM chunks WHERE collection=? AND model=? LIMIT 1", (collection, model)).fetchone()
            if existing and len(json.loads(existing[0])) != len(vectors[0]):
                raise ValueError("Embedding dimension changed; choose a new collection.")
            for doc_id in documents:
                db.execute("DELETE FROM chunks WHERE collection=? AND model=? AND document_id=?", (collection, model, doc_id))
            count = db.execute("SELECT COUNT(*) FROM chunks WHERE collection=?", (collection,)).fetchone()[0]
            if count + len(chunks) > MAX_COLLECTION_CHUNKS:
                raise ValueError("Collection is full. Use a new collection.")
            db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)", [
                (collection, model, c.id, c.document_id, c.source, c.page, c.text, json.dumps(v))
                for c, v in zip(chunks, vectors)])

    def search(self, collection: str, model: str, query: list[float], limit: int = 5) -> list[Hit]:
        query = validate_vector(query)
        if not 1 <= limit <= 20:
            raise ValueError("Limit must be between 1 and 20.")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT id, document_id, source, page, text, vector FROM chunks WHERE collection=? AND model=?", (collection_name(collection), model)).fetchall()
        hits = []
        for *metadata, raw in rows:
            vector = json.loads(raw)
            if len(vector) == len(query):
                hits.append(Hit(Chunk(*metadata), cosine(query, vector)))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:limit]
