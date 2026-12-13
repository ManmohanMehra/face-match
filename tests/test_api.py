"""Integration tests for the FastAPI endpoints using a deterministic fake engine."""

import io
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from face_match.api import create_app
from face_match.config import Settings
from face_match.engine import FaceDetection, LowQualityFaceError, NoFaceDetectedError
from face_match.gallery import FaceGallery
from face_match.schemas import BoundingBox, FaceQuality


class FakeFaceEngine:
    """Deterministic stub encoding image RGB color into an 8-d unit embedding.

    - Mean pixel < 5 simulates no detectable face.
    - Mean pixel between 5 and 25 simulates a low-quality dark face.
    """

    model_pack = "fake-buffalo_l"
    detector_name = "Fake-SCRFD"
    embedder_name = "Fake-ArcFace"
    device_name = "cpu"
    is_loaded = True

    def warmup(self) -> None:
        return None

    def detect_and_embed(self, image: Image.Image, min_confidence: float | None = None):
        arr = np.asarray(image, dtype=np.float32)
        mean_rgb = arr.mean(axis=(0, 1))
        brightness = float(mean_rgb.mean())
        if float(mean_rgb.max()) < 5.0:
            return []

        vec = np.zeros(8, dtype=np.float32)
        vec[:3] = mean_rgb
        vec /= np.linalg.norm(vec)
        box = BoundingBox(x1=10.0, y1=10.0, x2=90.0, y2=90.0)
        low_q = brightness < 25.0
        quality = FaceQuality(
            passed=not low_q,
            blur_score=15.0 if low_q else 120.0,
            brightness=round(brightness, 2),
            face_size_px=80.0,
            issues=["Face is too dark"] if low_q else [],
        )
        return [FaceDetection(box=box, confidence=0.98, quality=quality, embedding=vec)]

    def extract_primary_face(
        self,
        image: Image.Image,
        min_confidence: float | None = None,
        enforce_quality: bool = False,
    ):
        faces = self.detect_and_embed(image, min_confidence=min_confidence)
        if not faces:
            raise NoFaceDetectedError("No face detected.")
        primary = faces[0]
        if enforce_quality and not primary.quality.passed:
            raise LowQualityFaceError("; ".join(primary.quality.issues))
        return primary


def _color_jpeg(rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (100, 100), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(data_dir=tmp_path)
    gallery = FaceGallery(
        thumbnails_dir=cfg.thumbnails_dir,
        in_memory=True,
        vector_size=8,
    )
    app = create_app(settings=cfg, engine=FakeFaceEngine(), gallery=gallery)  # type: ignore[arg-type]
    return TestClient(app)


def test_health_and_detect(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["detector"] == "Fake-SCRFD"
    assert body["embedder"] == "Fake-ArcFace"
    assert body["vector_store"] == "qdrant (memory)"
    assert body["gallery_size"] == 0

    detect_ok = client.post(
        "/detect",
        files={"image": ("face.jpg", _color_jpeg((200, 50, 50)), "image/jpeg")},
    )
    assert detect_ok.status_code == 200
    assert detect_ok.json()["face_count"] == 1
    assert detect_ok.json()["faces"][0]["quality"]["passed"] is True

    detect_none = client.post(
        "/detect",
        files={"image": ("blank.jpg", _color_jpeg((0, 0, 0)), "image/jpeg")},
    )
    assert detect_none.status_code == 200
    assert detect_none.json()["face_count"] == 0


def test_verify_match_mismatch_quality_gate_and_errors(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    red = _color_jpeg((220, 20, 20))
    blue = _color_jpeg((20, 20, 220))
    dark = _color_jpeg((15, 15, 15))
    black = _color_jpeg((0, 0, 0))

    same = client.post(
        "/verify",
        params={"threshold": 0.9},
        files={
            "image_a": ("a.jpg", red, "image/jpeg"),
            "image_b": ("b.jpg", red, "image/jpeg"),
        },
    )
    assert same.status_code == 200
    assert same.json()["is_match"] is True
    assert same.json()["similarity"] > 0.99

    diff = client.post(
        "/verify",
        params={"threshold": 0.9},
        files={
            "image_a": ("a.jpg", red, "image/jpeg"),
            "image_b": ("b.jpg", blue, "image/jpeg"),
        },
    )
    assert diff.status_code == 200
    assert diff.json()["is_match"] is False

    low_q_rejected = client.post(
        "/verify",
        params={"enforce_quality": True},
        files={
            "image_a": ("a.jpg", dark, "image/jpeg"),
            "image_b": ("b.jpg", red, "image/jpeg"),
        },
    )
    assert low_q_rejected.status_code == 422
    assert "quality gate" in low_q_rejected.json()["detail"]

    no_face = client.post(
        "/verify",
        files={
            "image_a": ("a.jpg", black, "image/jpeg"),
            "image_b": ("b.jpg", red, "image/jpeg"),
        },
    )
    assert no_face.status_code == 422

    bad_img = client.post(
        "/verify",
        files={
            "image_a": ("a.jpg", b"corrupt", "image/jpeg"),
            "image_b": ("b.jpg", red, "image/jpeg"),
        },
    )
    assert bad_img.status_code == 400


def test_gallery_enroll_search_thumbnail_and_delete(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    red = _color_jpeg((230, 15, 15))
    green = _color_jpeg((15, 230, 15))

    enroll_alice = client.post(
        "/gallery/enroll",
        data={"name": "Alice", "label": "ID-01"},
        files={"image": ("alice.jpg", red, "image/jpeg")},
    )
    assert enroll_alice.status_code == 201
    alice_id = enroll_alice.json()["entry"]["id"]

    enroll_bob = client.post(
        "/gallery/enroll",
        data={"name": "Bob"},
        files={"image": ("bob.jpg", green, "image/jpeg")},
    )
    assert enroll_bob.status_code == 201

    listing = client.get("/gallery/entries", params={"search": "Alice"})
    assert listing.status_code == 200
    assert listing.json()["total"] == 1

    thumb = client.get(f"/gallery/entries/{alice_id}/thumbnail")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/jpeg"

    search = client.post(
        "/gallery/search",
        params={"top_k": 2, "threshold": 0.8},
        files={"image": ("probe.jpg", red, "image/jpeg")},
    )
    assert search.status_code == 200
    matches = search.json()["matches"]
    assert len(matches) == 2
    assert matches[0]["entry"]["name"] == "Alice"
    assert matches[0]["is_match"] is True
    assert matches[1]["entry"]["name"] == "Bob"
    assert matches[1]["is_match"] is False

    del_one = client.delete(f"/gallery/entries/{alice_id}")
    assert del_one.status_code == 200
    assert del_one.json()["deleted"] == 1

    del_missing = client.delete(f"/gallery/entries/{alice_id}")
    assert del_missing.status_code == 404

    del_all = client.delete("/gallery/entries")
    assert del_all.status_code == 200
    assert del_all.json()["deleted"] == 1
