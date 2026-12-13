import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .config import (
    DEFAULT_QDRANT_COLLECTION, DEFAULT_QDRANT_URL, EMBEDDING_DIM, LOCAL_STORE_DIR,
)


class LocalVectorStore:
    """Простое локальное хранилище 128D-векторов без Docker."""

    def __init__(self, directory: str | Path = LOCAL_STORE_DIR):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.vectors_path = self.directory / "vectors.npy"
        self.entries_path = self.directory / "entries.json"
        self.ids: List[str] = []
        self.vectors = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        self.metadata: List[Dict[str, Any]] = []
        self._load()

    def _load(self):
        if self.vectors_path.exists() and self.entries_path.exists():
            try:
                self.vectors = np.load(self.vectors_path).astype(np.float32)
                data = json.loads(self.entries_path.read_text(encoding="utf-8"))
                self.ids = [str(x) for x in data.get("ids", [])]
                self.metadata = list(data.get("metadata", []))
                if len(self.ids) != len(self.vectors) or len(self.metadata) != len(self.ids):
                    raise ValueError("Несогласованный локальный индекс")
            except Exception:
                self.ids, self.vectors, self.metadata = [], np.zeros((0, EMBEDDING_DIM), np.float32), []

    def _save(self):
        np.save(self.vectors_path, self.vectors.astype(np.float32))
        payload = {"ids": self.ids, "metadata": self.metadata}
        self.entries_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add(self, ids, vectors, metadata=None):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        metadata = metadata or [{} for _ in ids]
        for i, vec in enumerate(vectors):
            key = str(ids[i])
            vec = vec.reshape(-1)
            if vec.shape[0] != EMBEDDING_DIM:
                raise ValueError(f"Ожидался вектор {EMBEDDING_DIM}D, получено {vec.shape}")
            if key in self.ids:
                idx = self.ids.index(key)
                self.vectors[idx] = vec
                self.metadata[idx] = metadata[i]
            else:
                self.ids.append(key)
                self.vectors = np.vstack([self.vectors, vec[None, :]])
                self.metadata.append(metadata[i])
        self._save()

    def search(self, query, top_k: int = 5):
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if self.vectors.shape[0] == 0:
            return []
        qn = np.linalg.norm(q)
        if qn < 1e-12:
            return []
        q = q / qn
        vn = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        vn[vn < 1e-12] = 1.0
        normed = self.vectors / vn
        scores = normed @ q
        order = np.argsort(-scores)[:max(1, int(top_k))]
        results = []
        for idx in order:
            results.append({
                "id": self.ids[int(idx)],
                "score": float(scores[int(idx)]),
                "metadata": self.metadata[int(idx)],
            })
        return results

    def list(self):
        return [
            {"id": self.ids[i], "metadata": self.metadata[i]}
            for i in range(len(self.ids))
        ]

    def delete(self, ids):
        ids = {str(x) for x in ids}
        keep = [i for i, x in enumerate(self.ids) if x not in ids]
        self.ids = [self.ids[i] for i in keep]
        self.metadata = [self.metadata[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, EMBEDDING_DIM), np.float32)
        self._save()

    def clear(self):
        self.ids = []
        self.metadata = []
        self.vectors = np.zeros((0, EMBEDDING_DIM), np.float32)
        self._save()

    def count(self):
        return len(self.ids)


class QdrantVectorStore:
    def __init__(self, url: str = DEFAULT_QDRANT_URL, collection: str = DEFAULT_QDRANT_COLLECTION,
                 dim: int = EMBEDDING_DIM):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(url=url)
        self.collection = collection
        self.dim = dim
        from qdrant_client.http import models
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def add(self, ids, vectors, metadata=None):
        from qdrant_client.http import models
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        metadata = metadata or [{} for _ in ids]
        points = []
        for i, raw_id in enumerate(ids):
            key = str(raw_id)
            try:
                uuid.UUID(key)
                point_id = key
            except ValueError:
                point_id = str(uuid.uuid4())
            points.append(models.PointStruct(id=point_id, vector=vectors[i].tolist(), payload=metadata[i]))
        self.client.upsert(collection_name=self.collection, wait=True, points=points)

    def search(self, query, top_k: int = 5):
        q = np.asarray(query, dtype=np.float32).reshape(-1).tolist()
        res = self.client.query_points(collection_name=self.collection, query=q, limit=max(1, int(top_k)))
        out = []
        for p in res.points:
            out.append({"id": str(p.id), "score": float(p.score), "metadata": p.payload or {}})
        return out

    def list(self):
        res, _ = self.client.scroll(collection_name=self.collection, limit=1000, with_vectors=False)
        return [{"id": str(p.id), "metadata": p.payload or {}} for p in res]

    def delete(self, ids):
        from qdrant_client.http import models
        self.client.delete(collection_name=self.collection,
                           points_selector=models.PointIdsList(points=[str(x) for x in ids]))
        self.client.delete(collection_name=self.collection,
                           points_selector=models.PointIdsList(points=[int(x) for x in ids if str(x).isdigit()])) if False else None

    def clear(self):
        from qdrant_client.http import models
        self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
        )

    def count(self):
        try:
            return int(self.client.count(self.collection).count)
        except Exception:
            return 0


def make_store(mode: str = "local", qdrant_url: str = DEFAULT_QDRANT_URL,
               collection: str = DEFAULT_QDRANT_COLLECTION, local_dir=None):
    if mode.lower().startswith("qdrant"):
        return QdrantVectorStore(url=qdrant_url, collection=collection)
    return LocalVectorStore(local_dir or LOCAL_STORE_DIR)
