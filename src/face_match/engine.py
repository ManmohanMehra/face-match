"""ONNX Runtime face detection (SCRFD) and embedding (ArcFace) engine."""

from dataclasses import dataclass
import threading

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from face_match.config import Settings
from face_match.models import ensure_onnx_models
from face_match.quality import assess_face_quality
from face_match.schemas import BoundingBox, FaceQuality
from face_match.scrfd import SCRFDDetector, align_face_112


class NoFaceDetectedError(ValueError):
    """Raised when an image contains no faces meeting the confidence threshold."""


class LowQualityFaceError(ValueError):
    """Raised when quality gating is enforced and a face fails quality checks."""


@dataclass(frozen=True)
class FaceDetection:
    """Detected face bounding box, confidence, quality metrics, and 512-d embedding."""

    box: BoundingBox
    confidence: float
    quality: FaceQuality
    embedding: np.ndarray


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1, 1] between two 1-D embeddings."""
    norm_a = float(np.linalg.norm(emb_a))
    norm_b = float(np.linalg.norm(emb_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = float(np.dot(emb_a, emb_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, score))


def cosine_distance(similarity: float) -> float:
    """Convert cosine similarity to cosine distance in [0, 2]."""
    return max(0.0, min(2.0, 1.0 - similarity))


def resolve_providers(requested: str) -> list[str]:
    """Select ONNX Runtime execution providers safely."""
    available = ort.get_available_providers()
    if requested == "cuda" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if requested == "auto" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class FaceEngine:
    """Thread-safe SCRFD + ArcFace (w600k_r50) ONNX Runtime inference engine."""

    detector_name = "SCRFD-10G (ONNX)"
    embedder_name = "ArcFace w600k_r50 (ONNX)"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._providers = resolve_providers(settings.device)
        self._detector: SCRFDDetector | None = None
        self._embed_session: ort.InferenceSession | None = None
        self._embed_input_name: str = ""
        self._lock = threading.Lock()

    @property
    def device_name(self) -> str:
        """Primary ONNX Runtime execution provider name."""
        return "cuda" if self._providers[0].startswith("CUDA") else "cpu"

    @property
    def model_pack(self) -> str:
        """Configured InsightFace ONNX model pack name."""
        return self._settings.model_pack

    @property
    def is_loaded(self) -> bool:
        """Return True once both SCRFD and ArcFace ONNX sessions are initialized."""
        return self._detector is not None and self._embed_session is not None

    def _ensure_models_loaded(self) -> tuple[SCRFDDetector, ort.InferenceSession]:
        if self._detector is not None and self._embed_session is not None:
            return self._detector, self._embed_session

        with self._lock:
            if self._detector is None or self._embed_session is None:
                det_path, emb_path = ensure_onnx_models(
                    self._settings.models_dir, self._settings.model_pack
                )
                sess_opts = ort.SessionOptions()
                sess_opts.log_severity_level = 3
                self._detector = SCRFDDetector(
                    model_path=det_path,
                    providers=self._providers,
                    input_size=self._settings.det_input_size,
                    nms_threshold=self._settings.nms_threshold,
                )
                self._embed_session = ort.InferenceSession(
                    str(emb_path), sess_options=sess_opts, providers=self._providers
                )
                self._embed_input_name = self._embed_session.get_inputs()[0].name
        return self._detector, self._embed_session

    def warmup(self) -> None:
        """Eagerly download (if needed) and load ONNX sessions."""
        self._ensure_models_loaded()

    def _embed_aligned_batch(
        self,
        session: ort.InferenceSession,
        aligned_bgr_crops: list[np.ndarray],
    ) -> np.ndarray:
        """Run ArcFace w600k_r50 on a batch of 112x112 BGR aligned face crops."""
        blob = cv2.dnn.blobFromImages(
            aligned_bgr_crops,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        raw_embs = session.run(None, {self._embed_input_name: blob})[0]
        raw_embs = np.asarray(raw_embs, dtype=np.float32)
        norms = np.linalg.norm(raw_embs, axis=1, keepdims=True)
        return np.divide(raw_embs, np.maximum(norms, 1e-12))

    def detect_and_embed(
        self,
        image: Image.Image,
        min_confidence: float | None = None,
    ) -> list[FaceDetection]:
        """Detect all faces in `image`, assess quality, and compute 512-d ArcFace embeddings."""
        detector, embed_session = self._ensure_models_loaded()
        conf_floor = (
            self._settings.min_detection_confidence
            if min_confidence is None
            else min_confidence
        )

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        raw_faces = detector.detect(bgr, min_confidence=conf_floor)
        if not raw_faces:
            return []

        aligned_crops = [align_face_112(bgr, rf.landmarks) for rf in raw_faces]
        embeddings = self._embed_aligned_batch(embed_session, aligned_crops)

        results: list[FaceDetection] = []
        for rf, crop, emb in zip(raw_faces, aligned_crops, embeddings):
            quality = assess_face_quality(crop, rf.box, self._settings)
            results.append(
                FaceDetection(
                    box=rf.box,
                    confidence=rf.confidence,
                    quality=quality,
                    embedding=emb,
                )
            )

        results.sort(key=lambda item: item.box.area, reverse=True)
        return results

    def extract_primary_face(
        self,
        image: Image.Image,
        min_confidence: float | None = None,
        enforce_quality: bool = False,
    ) -> FaceDetection:
        """Return the largest detected face, optionally enforcing face quality checks."""
        detector, embed_session = self._ensure_models_loaded()
        conf_floor = (
            self._settings.min_detection_confidence
            if min_confidence is None
            else min_confidence
        )
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        raw_faces = detector.detect(bgr, min_confidence=conf_floor)
        if not raw_faces:
            raise NoFaceDetectedError(
                "No face detected above the configured confidence threshold."
            )

        # Only align and embed the largest face for 1:1 / 1:N primary-face endpoints.
        raw_primary = max(raw_faces, key=lambda rf: rf.box.area)
        crop = align_face_112(bgr, raw_primary.landmarks)
        embedding = self._embed_aligned_batch(embed_session, [crop])[0]
        quality = assess_face_quality(crop, raw_primary.box, self._settings)

        if enforce_quality and not quality.passed:
            raise LowQualityFaceError("; ".join(quality.issues))

        return FaceDetection(
            box=raw_primary.box,
            confidence=raw_primary.confidence,
            quality=quality,
            embedding=embedding,
        )
