"""Qdrant-backed vector gallery for 1:N face enrollment and HNSW similarity search."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

EMBEDDING_DIM = 512


@dataclass(frozen=True)
class GalleryRecord:
    """Internal representation of a persisted gallery face entry."""

    id: str
    name: str
    label: str
    thumbnail_path: Path | None
    created_at: datetime


class FaceGallery:
    """Qdrant vector store supporting embedded local, in-memory, or remote server modes."""

    def __init__(
        self,
        thumbnails_dir: Path,
        qdrant_path: Path | None = None,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        collection_name: str = "face_gallery",
        in_memory: bool = False,
        vector_size: int = EMBEDDING_DIM,
    ) -> None:
        self._thumbnails_dir = thumbnails_dir
        self._thumbnails_dir.mkdir(parents=True, exist_ok=True)
        self._collection = collection_name
        self._vector_size = vector_size
        self._lock = threading.Lock()
        self._in_memory = in_memory
        self._qdrant_url = qdrant_url
        self._qdrant_api_key = qdrant_api_key
        self._qdrant_path = qdrant_path
        self._client: QdrantClient | None = None

        if in_memory:
            self._mode = "qdrant (memory)"
        elif qdrant_url:
            self._mode = f"qdrant ({qdrant_url})"
        else:
            if qdrant_path is None:
                raise ValueError("Provide qdrant_path, qdrant_url, or in_memory=True.")
            self._mode = "qdrant (embedded)"

    def _get_client(self) -> QdrantClient:
        """Lazily initialize the Qdrant client so module imports never lock local storage."""
        if self._client is not None:
            return self._client
        if self._in_memory:
            client = QdrantClient(":memory:")
        elif self._qdrant_url:
            client = QdrantClient(url=self._qdrant_url, api_key=self._qdrant_api_key)
        else:
            assert self._qdrant_path is not None
            self._qdrant_path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(self._qdrant_path))
        if not client.collection_exists(self._collection):
            client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=Distance.COSINE,
                ),
            )
        self._client = client
        return client

    @property
    def mode_description(self) -> str:
        """Human-readable Qdrant deployment mode."""
        return self._mode

    def close(self) -> None:
        """Close the underlying Qdrant client and release local locks if any."""
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def _ensure_collection(self) -> None:
        client = self._get_client()
        if not client.collection_exists(self._collection):
            client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def _payload_to_record(self, point_id: str | int, payload: dict) -> GalleryRecord:
        thumb_name = payload.get("thumbnail_filename")
        thumb_path = self._thumbnails_dir / thumb_name if thumb_name else None
        if thumb_path is not None and not thumb_path.exists():
            thumb_path = None
        return GalleryRecord(
            id=str(point_id),
            name=str(payload.get("name", "")),
            label=str(payload.get("label", "")),
            thumbnail_path=thumb_path,
            created_at=datetime.fromisoformat(str(payload["created_at"])),
        )

    def _scroll_all(self) -> list[GalleryRecord]:
        records: list[GalleryRecord] = []
        next_offset = None
        with self._lock:
            client = self._get_client()
            while True:
                points, next_offset = client.scroll(
                    collection_name=self._collection,
                    limit=256,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in points:
                    if pt.payload:
                        records.append(self._payload_to_record(pt.id, pt.payload))
                if next_offset is None:
                    break
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    @staticmethod
    def _matches_search(record: GalleryRecord, query: str | None) -> bool:
        if not query or not query.strip():
            return True
        needle = query.strip().lower()
        return needle in record.name.lower() or needle in record.label.lower()

    def add(
        self,
        name: str,
        embedding: np.ndarray,
        label: str = "",
        thumbnail_bytes: bytes | None = None,
    ) -> GalleryRecord:
        """Persist a normalized face embedding in Qdrant and optional JPEG thumbnail."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Identity name must not be empty.")

        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm

        entry_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)
        thumb_filename: str | None = None
        thumb_path: Path | None = None

        if thumbnail_bytes:
            thumb_filename = f"{entry_id}.jpg"
            thumb_path = self._thumbnails_dir / thumb_filename
            thumb_path.write_bytes(thumbnail_bytes)

        payload = {
            "name": clean_name,
            "label": label.strip(),
            "thumbnail_filename": thumb_filename,
            "created_at": created_at.isoformat(),
        }
        with self._lock:
            self._get_client().upsert(
                collection_name=self._collection,
                points=[PointStruct(id=entry_id, vector=vec.tolist(), payload=payload)],
            )

        return GalleryRecord(
            id=entry_id,
            name=clean_name,
            label=label.strip(),
            thumbnail_path=thumb_path,
            created_at=created_at,
        )

    def list_entries(
        self,
        search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[GalleryRecord]:
        """Return gallery entries ordered newest first, with optional search & pagination."""
        filtered = [r for r in self._scroll_all() if self._matches_search(r, search)]
        start = max(0, offset)
        if limit is not None:
            return filtered[start : start + limit]
        return filtered[start:]

    def existing_names(self) -> set[str]:
        """Return the set of distinct enrolled identity names."""
        return {r.name for r in self._scroll_all()}

    def get_entry(self, entry_id: str) -> GalleryRecord | None:
        """Fetch a single entry by its UUID."""
        with self._lock:
            try:
                points = self._get_client().retrieve(
                    collection_name=self._collection,
                    ids=[entry_id],
                    with_payload=True,
                    with_vectors=False,
                )
            except ValueError:
                return None
        if not points or not points[0].payload:
            return None
        return self._payload_to_record(points[0].id, points[0].payload)

    def count(self, search: str | None = None) -> int:
        """Return total number of enrolled face entries (optionally filtered)."""
        if search and search.strip():
            return sum(1 for r in self._scroll_all() if self._matches_search(r, search))
        with self._lock:
            result = self._get_client().count(collection_name=self._collection, exact=True)
        return int(result.count)

    def delete_entry(self, entry_id: str) -> bool:
        """Delete an entry from Qdrant and remove its thumbnail file if present."""
        record = self.get_entry(entry_id)
        if record is None:
            return False

        with self._lock:
            self._get_client().delete(
                collection_name=self._collection,
                points_selector=PointIdsList(points=[entry_id]),
            )

        if record.thumbnail_path and record.thumbnail_path.exists():
            record.thumbnail_path.unlink(missing_ok=True)
        return True

    def clear(self) -> int:
        """Recreate the Qdrant collection and delete all stored thumbnails."""
        entries = self._scroll_all()
        with self._lock:
            client = self._get_client()
            client.delete_collection(self._collection)
            self._ensure_collection()
        for entry in entries:
            if entry.thumbnail_path and entry.thumbnail_path.exists():
                entry.thumbnail_path.unlink(missing_ok=True)
        return len(entries)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[tuple[GalleryRecord, float]]:
        """Run Qdrant HNSW cosine similarity search for the top-K closest faces."""
        if top_k <= 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(query))
        if q_norm > 0.0:
            query = query / q_norm

        with self._lock:
            response = self._get_client().query_points(
                collection_name=self._collection,
                query=query.tolist(),
                limit=top_k,
                with_payload=True,
            )

        results: list[tuple[GalleryRecord, float]] = []
        for hit in response.points:
            if hit.payload:
                score = float(np.clip(hit.score, -1.0, 1.0))
                results.append((self._payload_to_record(hit.id, hit.payload), score))
        return results
