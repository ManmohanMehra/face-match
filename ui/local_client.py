"""In-process adapter allowing Streamlit to run standalone (e.g. on Hugging Face Spaces)."""

from typing import Any

import streamlit as st

from face_match.client import FaceMatchAPIError
from face_match.config import get_settings
from face_match.engine import (
    FaceDetection,
    FaceEngine,
    LowQualityFaceError,
    NoFaceDetectedError,
    cosine_distance,
    cosine_similarity,
)
from face_match.gallery import FaceGallery, GalleryRecord
from face_match.image_utils import (
    InvalidImageError,
    crop_face_thumbnail,
    load_image_bytes,
)


@st.cache_resource(show_spinner="Loading SCRFD + ArcFace ONNX models...")
def _get_local_services() -> tuple[FaceEngine, FaceGallery]:
    cfg = get_settings()
    engine = FaceEngine(cfg)
    engine.warmup()
    gallery = FaceGallery(
        thumbnails_dir=cfg.thumbnails_dir,
        qdrant_path=cfg.qdrant_path,
        qdrant_url=cfg.qdrant_url,
        qdrant_api_key=cfg.qdrant_api_key,
        collection_name=cfg.qdrant_collection,
    )
    return engine, gallery


def _serialize_face(det: FaceDetection, index: int = 0) -> dict[str, Any]:
    return {
        "face_index": index,
        "confidence": round(det.confidence, 4),
        "box": det.box.model_dump(),
        "quality": det.quality.model_dump(),
    }


def _serialize_entry(rec: GalleryRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "name": rec.name,
        "label": rec.label,
        "created_at": rec.created_at.isoformat(),
        "thumbnail_url": None,
    }


class LocalFaceMatchClient:
    """Drop-in replacement for FaceMatchClient that runs ONNX + Qdrant in-process."""

    def __init__(self) -> None:
        self._engine, self._gallery = _get_local_services()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_pack": self._engine.model_pack,
            "detector": self._engine.detector_name,
            "embedder": self._engine.embedder_name,
            "device": self._engine.device_name,
            "vector_store": self._gallery.mode_description,
            "model_loaded": self._engine.is_loaded,
            "gallery_size": self._gallery.count(),
        }

    def verify(
        self,
        image_a: tuple[str, bytes, str],
        image_b: tuple[str, bytes, str],
        threshold: float,
        enforce_quality: bool = False,
    ) -> dict[str, Any]:
        try:
            pil_a = load_image_bytes(image_a[1])
            pil_b = load_image_bytes(image_b[1])
            face_a = self._engine.extract_primary_face(pil_a, enforce_quality=enforce_quality)
            face_b = self._engine.extract_primary_face(pil_b, enforce_quality=enforce_quality)
        except (InvalidImageError, NoFaceDetectedError, LowQualityFaceError) as exc:
            raise FaceMatchAPIError(str(exc)) from exc

        sim = cosine_similarity(face_a.embedding, face_b.embedding)
        return {
            "is_match": sim >= threshold,
            "similarity": round(sim, 4),
            "distance": round(cosine_distance(sim), 4),
            "threshold": threshold,
            "face_a": _serialize_face(face_a, 0),
            "face_b": _serialize_face(face_b, 0),
        }

    def enroll(
        self,
        name: str,
        image: tuple[str, bytes, str],
        label: str = "",
        enforce_quality: bool = False,
    ) -> dict[str, Any]:
        try:
            pil_img = load_image_bytes(image[1])
            face = self._engine.extract_primary_face(pil_img, enforce_quality=enforce_quality)
            thumb = crop_face_thumbnail(pil_img, face.box)
            rec = self._gallery.add(
                name=name,
                label=label,
                embedding=face.embedding,
                thumbnail_bytes=thumb,
            )
        except (InvalidImageError, NoFaceDetectedError, LowQualityFaceError, ValueError) as exc:
            raise FaceMatchAPIError(str(exc)) from exc

        return {"entry": _serialize_entry(rec), "face": _serialize_face(face, 0)}

    def search(
        self,
        image: tuple[str, bytes, str],
        top_k: int,
        threshold: float,
        enforce_quality: bool = False,
    ) -> dict[str, Any]:
        try:
            pil_img = load_image_bytes(image[1])
            face = self._engine.extract_primary_face(pil_img, enforce_quality=enforce_quality)
        except (InvalidImageError, NoFaceDetectedError, LowQualityFaceError) as exc:
            raise FaceMatchAPIError(str(exc)) from exc

        ranked = self._gallery.search(face.embedding, top_k=top_k)
        return {
            "query_face": _serialize_face(face, 0),
            "threshold": threshold,
            "total_gallery_entries": self._gallery.count(),
            "matches": [
                {
                    "entry": _serialize_entry(rec),
                    "similarity": round(score, 4),
                    "distance": round(cosine_distance(score), 4),
                    "is_match": score >= threshold,
                }
                for rec, score in ranked
            ],
        }

    def list_entries(
        self,
        search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        total = self._gallery.count(search=search)
        records = self._gallery.list_entries(search=search, limit=limit, offset=offset)
        return {"total": total, "entries": [_serialize_entry(rec) for rec in records]}

    def get_thumbnail(self, entry_id: str) -> bytes | None:
        rec = self._gallery.get_entry(entry_id)
        if rec is None or rec.thumbnail_path is None or not rec.thumbnail_path.exists():
            return None
        return rec.thumbnail_path.read_bytes()

    def delete_entry(self, entry_id: str) -> dict[str, Any]:
        if not self._gallery.delete_entry(entry_id):
            raise FaceMatchAPIError("Gallery entry not found.")
        return {"deleted": 1}

    def clear_gallery(self) -> dict[str, Any]:
        return {"deleted": self._gallery.clear()}
