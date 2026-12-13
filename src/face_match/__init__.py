"""Face Match service package."""

from face_match.config import Settings, get_settings
from face_match.engine import (
    FaceEngine,
    LowQualityFaceError,
    NoFaceDetectedError,
    cosine_distance,
    cosine_similarity,
)
from face_match.gallery import FaceGallery

__all__ = [
    "FaceEngine",
    "FaceGallery",
    "LowQualityFaceError",
    "NoFaceDetectedError",
    "Settings",
    "cosine_distance",
    "cosine_similarity",
    "get_settings",
]
