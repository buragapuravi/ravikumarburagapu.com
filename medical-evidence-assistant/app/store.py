"""
ChromaDB vector store wrapper.

This module is the only place in the codebase that talks directly to ChromaDB.
Everything above this layer works with our own Chunk / SourceMetadata types.

We use SentenceTransformers to generate embeddings ourselves rather than
handing that responsibility to ChromaDB — it gives us more control and means
we can reuse the same encoder for both ingestion and retrieval without loading
it twice.

Author: Ravikumar Buragapu
"""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from app.models import Chunk, SourceMetadata


# ---------------------------------------------------------------------------
# Embedding model (cached so we only load it once per process)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _encoder(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device=device)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _chunk_to_meta(chunk: Chunk) -> dict:
    """Flatten a Chunk into a dict that ChromaDB can store as metadata.

    ChromaDB metadata values must be str, int, float, or bool.
    page_number uses -1 as a sentinel for "no page number" because ChromaDB
    does not support None.
    """
    d = asdict(chunk.metadata)
    d["page_number"]  = chunk.page_number if chunk.page_number is not None else -1
    d["chunk_index"]  = chunk.chunk_index
    d["chunk_id"]     = chunk.chunk_id
    return d


def _meta_to_source(meta: dict) -> SourceMetadata:
    """Reconstruct a SourceMetadata from ChromaDB metadata dict."""
    known = set(SourceMetadata.__dataclass_fields__)
    return SourceMetadata(**{k: meta.get(k, "") for k in known})


def _meta_to_chunk(chunk_id: str, text: str, meta: dict) -> Chunk:
    """Reconstruct a Chunk from a ChromaDB result row."""
    page = int(meta.get("page_number", -1))
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        metadata=_meta_to_source(meta),
        page_number=None if page < 0 else page,
        chunk_index=int(meta.get("chunk_index", 0)),
    )


# ---------------------------------------------------------------------------
# ChromaStore
# ---------------------------------------------------------------------------

class ChromaStore:
    """Thin wrapper around a persistent ChromaDB collection.

    Uses cosine similarity (hnsw:space=cosine).  Embeddings are generated
    with SentenceTransformers before being handed to ChromaDB so we stay in
    full control of the embedding step.
    """

    def __init__(
        self,
        path: str | Path,
        collection: str,
        embedding_model: str,
        embedding_device: str = "cpu",
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "ChromaDB is not installed.  Run: pip install chromadb"
            ) from exc

        self.path = str(path)
        self.collection_name = collection
        self.embedding_model = embedding_model
        self.embedding_device = embedding_device

        Path(self.path).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.path)
        self._col = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        # Simple in-process cache; invalidated on upsert/clear
        self._cache: list[Chunk] | None = None

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def upsert(self, chunks: list[Chunk]) -> None:
        """Add or update chunks in the collection."""
        if not chunks:
            return
        enc = _encoder(self.embedding_model, self.embedding_device)
        embeddings = enc.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[_chunk_to_meta(c) for c in chunks],
            embeddings=embeddings.tolist(),
        )
        self._cache = None

    def clear(self) -> None:
        """Delete all chunks and recreate the collection."""
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        self._cache = None

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Return (chunk_id, similarity_score) pairs for the top-k results.

        Similarity is converted from cosine distance: score = 1 - distance.
        """
        enc = _encoder(self.embedding_model, self.embedding_device)
        vec = enc.encode(query, normalize_embeddings=True)
        result = self._col.query(
            query_embeddings=[vec.tolist()],
            n_results=min(limit, self.count()),
        )
        ids       = result.get("ids",       [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [
            (cid, max(0.0, 1.0 - float(dist)))
            for cid, dist in zip(ids, distances)
        ]

    def get_by_ids(self, ids: list[str]) -> list[Chunk]:
        """Fetch specific chunks by their IDs."""
        if not ids:
            return []
        result = self._col.get(ids=ids, include=["documents", "metadatas"])
        by_id = {
            cid: _meta_to_chunk(cid, text, meta)
            for cid, text, meta in zip(
                result["ids"], result["documents"], result["metadatas"]
            )
        }
        return [by_id[cid] for cid in ids if cid in by_id]

    def all_chunks(self) -> list[Chunk]:
        """Return every chunk in the collection (cached after first call)."""
        if self._cache is not None:
            return self._cache
        result = self._col.get(include=["documents", "metadatas"])
        self._cache = [
            _meta_to_chunk(cid, text, meta)
            for cid, text, meta in zip(
                result["ids"], result["documents"], result["metadatas"]
            )
        ]
        return self._cache

    def count(self) -> int:
        return self._col.count()
