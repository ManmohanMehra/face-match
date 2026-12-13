"""High-level Python SDK helpers for one-line face detection and verification."""

from pathlib import Path
from typing import Any

from PIL import Image

from face_match.config import Settings, get_settings
from face_match.engine import FaceEngine, cosine_distance, cosine_similarity
from face_match.image_utils import load_image_bytes

_DEFAULT_ENGINE: FaceEngine | None = None


def _get_default_engine(settings: Settings | None = None) -> FaceEngine:
    global _DEFAULT_ENGINE
    if settings is not None:
        return FaceEngine(settings)
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = FaceEngine(get_settings())
    return _DEFAULT_ENGINE


def _to_pil(source: str | Path | bytes | Image.Image, max_bytes: int) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (str, Path)):
        return load_image_bytes(Path(source).read_bytes(), max_bytes=max_bytes)
    return load_image_bytes(source, max_bytes=max_bytes)


def detect_faces(
    image: str | Path | bytes | Image.Image,
    min_confidence: float | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Detect all faces in an image and return boxes, confidences, and quality metrics."""
    cfg = settings or get_settings()
    engine = _get_default_engine(settings)
    pil_img = _to_pil(image, cfg.max_image_bytes)
    detections = engine.detect_and_embed(pil_img, min_confidence=min_confidence)
    return [
        {
            "face_index": idx,
            "confidence": round(det.confidence, 4),
            "box": det.box.model_dump(),
            "quality": det.quality.model_dump(),
        }
        for idx, det in enumerate(detections)
    ]


def verify_faces(
    image_a: str | Path | bytes | Image.Image,
    image_b: str | Path | bytes | Image.Image,
    threshold: float | None = None,
    enforce_quality: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Compare two face images and return match decision, similarity, and quality metrics."""
    cfg = settings or get_settings()
    engine = _get_default_engine(settings)
    pil_a = _to_pil(image_a, cfg.max_image_bytes)
    pil_b = _to_pil(image_b, cfg.max_image_bytes)

    face_a = engine.extract_primary_face(pil_a, enforce_quality=enforce_quality)
    face_b = engine.extract_primary_face(pil_b, enforce_quality=enforce_quality)

    active_threshold = cfg.default_threshold if threshold is None else threshold
    similarity = cosine_similarity(face_a.embedding, face_b.embedding)
    distance = cosine_distance(similarity)

    return {
        "is_match": similarity >= active_threshold,
        "similarity": round(similarity, 4),
        "distance": round(distance, 4),
        "threshold": active_threshold,
        "face_a": {
            "confidence": round(face_a.confidence, 4),
            "box": face_a.box.model_dump(),
            "quality": face_a.quality.model_dump(),
        },
        "face_b": {
            "confidence": round(face_b.confidence, 4),
            "box": face_b.box.model_dump(),
            "quality": face_b.quality.model_dump(),
        },
    }
