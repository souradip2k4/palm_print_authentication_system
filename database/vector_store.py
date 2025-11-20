import os
import sqlite3
import json
import numpy as np
from typing import List, Optional, Tuple, Dict, Any


class VectorStore:
    """
    Lightweight SQLite-backed vector store for palmprint embeddings.

    - Stores each embedding as a row with associated metadata.
    - Embeddings are stored as raw bytes (np.ndarray.tobytes) with dtype and dimension saved separately.
    - No external dependencies required beyond the Python standard library and NumPy.
    """

    def __init__(self, db_path: str = "output/embeddings/vector_store.db") -> None:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_db()

    # --- Internal helpers ---
    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_name TEXT,
                    image_name TEXT,
                    metadata TEXT,
                    dtype TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )
            conn.commit()

    # --- Public API ---
    def add_embedding(
        self,
        embedding: np.ndarray,
        user_name: Optional[str] = None,
        image_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        if embedding is None:
            raise ValueError("embedding must not be None")
        if embedding.ndim != 1:
            embedding = embedding.reshape(-1)
        dtype = str(embedding.dtype)
        dim = int(embedding.shape[0])
        blob = embedding.tobytes()
        metadata_json = json.dumps(metadata or {})
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO embeddings (user_name, image_name, metadata, dtype, dim, vector) VALUES (?, ?, ?, ?, ?, ?)",
                (user_name, image_name, metadata_json, dtype, dim, blob),
            )
            conn.commit()
            return int(cur.lastrowid)

    def add_embeddings_batch(
        self,
        embeddings: np.ndarray,
        user_names: Optional[List[Optional[str]]] = None,
        image_names: Optional[List[Optional[str]]] = None,
        metadatas: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> List[int]:
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        n = embeddings.shape[0]
        user_names = user_names or [None] * n
        image_names = image_names or [None] * n
        metadatas = metadatas or [{} for _ in range(n)]
        ids: List[int] = []
        with self._connect() as conn:
            for i in range(n):
                emb = embeddings[i]
                dtype = str(emb.dtype)
                dim = int(emb.shape[0])
                blob = emb.tobytes()
                metadata_json = json.dumps(metadatas[i] or {})
                cur = conn.execute(
                    "INSERT INTO embeddings (user_name, image_name, metadata, dtype, dim, vector) VALUES (?, ?, ?, ?, ?, ?)",
                    (user_names[i], image_names[i], metadata_json, dtype, dim, blob),
                )
                ids.append(int(cur.lastrowid))
            conn.commit()
        return ids

    def count(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("SELECT COUNT(*) FROM embeddings")
            (c,) = cur.fetchone()
            return int(c)

    def get_all(self) -> Tuple[np.ndarray, List[Optional[str]], List[Optional[str]], List[Dict[str, Any]]]:
        """
        Returns a tuple of (embeddings_matrix, user_names, image_names, metadatas)
        - embeddings_matrix shape: (N, D) or (0, 0) if empty
        """
        with self._connect() as conn:
            cur = conn.execute("SELECT user_name, image_name, metadata, dtype, dim, vector FROM embeddings")
            rows = cur.fetchall()
        if not rows:
            return np.empty((0, 0), dtype=np.float32), [], [], []
        user_names: List[Optional[str]] = []
        image_names: List[Optional[str]] = []
        metadatas: List[Dict[str, Any]] = []
        arrays: List[np.ndarray] = []
        for user_name, image_name, metadata_json, dtype_str, dim, blob in rows:
            arr = np.frombuffer(blob, dtype=np.dtype(dtype_str))
            arr = arr.reshape(int(dim))
            arrays.append(arr)
            user_names.append(user_name)
            image_names.append(image_name)
            try:
                metadatas.append(json.loads(metadata_json) if metadata_json else {})
            except Exception:
                metadatas.append({})
        embeddings = np.stack(arrays, axis=0) if arrays else np.empty((0, 0), dtype=np.float32)
        return embeddings, user_names, image_names, metadatas

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM embeddings")
            conn.commit()

    def get_by_user(self, user_name: str) -> Tuple[np.ndarray, List[str]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT image_name, dtype, dim, vector FROM embeddings WHERE user_name = ?",
                (user_name,),
            )
            rows = cur.fetchall()
        if not rows:
            return np.empty((0, 0), dtype=np.float32), []
        arrays = []
        image_names: List[str] = []
        for image_name, dtype_str, dim, blob in rows:
            arr = np.frombuffer(blob, dtype=np.dtype(dtype_str)).reshape(int(dim))
            arrays.append(arr)
            image_names.append(image_name)
        return np.stack(arrays, axis=0), image_names
