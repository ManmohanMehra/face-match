"""Face Match — SCRFD + ArcFace ONNX Runtime face verification & Qdrant identification."""

from face_match.config import Settings, get_settings
from face_match.engine import (
    FaceEngine,
    LowQualityFaceError,
    NoFaceDetectedError,
    cosine_distance,
    cosine_similarity,
)
from face_match.gallery import FaceGallery
from face_match.sdk import detect_faces, verify_faces

__all__ = [
    "FaceEngine",
    "FaceGallery",
    "LowQualityFaceError",
    "NoFaceDetectedError",
    "Settings",
    "cosine_distance",
    "cosine_similarity",
    "detect_faces",
    "get_settings",
    "verify_faces",
]
