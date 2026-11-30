"""Chunking, embeddings, FAISS index, and the per-lecture Session object."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from utils import word_count

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim
CHUNK_WORDS = 100
TOP_K = 4

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    return _embedder


def embed(texts):
    v = get_embedder().encode(texts, batch_size=64, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
    return np.ascontiguousarray(v, dtype="float32")


def build_chunks(segments, target_words=CHUNK_WORDS):
    """Group whole Whisper segments until ~target_words. The last segment of each chunk is repeated at the
    start of the next one (one-segment overlap) unless it is long. Each chunk keeps start/end."""
    chunks, cur, n_new = [], [], 0

    def emit():
        chunks.append({"id": len(chunks), "text": " ".join(x["text"] for x in cur),
                       "start": cur[0]["start"], "end": cur[-1]["end"]})

    for seg in segments:
        cur.append(seg)
        n_new += 1
        if sum(word_count(x["text"]) for x in cur) >= target_words:
            emit()
            last = cur[-1]
            cur = [last] if word_count(last["text"]) < target_words // 2 else []
            n_new = 0
    if cur and n_new > 0:
        emit()
    return chunks


def build_index(chunks):
    import faiss
    vecs = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatL2(vecs.shape[1])   # exact search, L2 distance
    index.add(vecs)
    return index


@dataclass
class Session:
    sid: str
    video_path: str
    duration: float | None
    segments: list
    chunks: list
    index: object
    history: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)

    def search(self, query, k=TOP_K):
        """Returns [(chunk, cosine_similarity)] best first. Vectors are unit length, so L2^2 = 2 - 2cos."""
        q = embed([query])
        D, I = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(1 - d / 2)) for d, i in zip(D[0], I[0]) if i >= 0]

    def window(self, t0, t1):
        return [c for c in self.chunks if c["end"] >= t0 and c["start"] <= t1]

    def nearest(self, t):
        return min(self.chunks, key=lambda c: abs((c["start"] + c["end"]) / 2 - t))

    @property
    def end_time(self):
        return self.chunks[-1]["end"] if self.chunks else 0.0


def sample_evenly(chunks, n):
    if len(chunks) <= n:
        return list(chunks)
    idx = sorted(set(int(round(i)) for i in np.linspace(0, len(chunks) - 1, n)))
    return [chunks[i] for i in idx]
