"""Unit tests for similarity math, quality gate, ROC metrics, and image utilities."""

import io
import numpy as np
from PIL import Image
import pytest

from face_match.benchmark import compute_roc_metrics
from face_match.config import Settings
from face_match.engine import cosine_distance, cosine_similarity
from face_match.image_utils import (
    InvalidImageError,
    crop_face_thumbnail,
    draw_face_boxes,
    load_image_bytes,
)
from face_match.quality import assess_face_quality
from face_match.schemas import BoundingBox


def _make_jpeg_bytes(size: tuple[int, int] = (200, 200), color=(120, 140, 160)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_cosine_similarity_and_distance() -> None:
    vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(vec, vec) == pytest.approx(1.0)
    assert cosine_distance(1.0) == pytest.approx(0.0)

    ortho_a = np.array([1.0, 0.0], dtype=np.float32)
    ortho_b = np.array([0.0, 1.0], dtype=np.float32)
    assert cosine_similarity(ortho_a, ortho_b) == pytest.approx(0.0)
    assert cosine_distance(0.0) == pytest.approx(1.0)

    assert cosine_similarity(ortho_a, -ortho_a) == pytest.approx(-1.0)
    assert cosine_similarity(np.zeros(3), np.ones(3)) == 0.0


def test_load_image_bytes_valid_and_errors() -> None:
    raw = _make_jpeg_bytes((120, 80))
    img = load_image_bytes(raw)
    assert img.mode == "RGB"
    assert img.size == (120, 80)

    with pytest.raises(InvalidImageError):
        load_image_bytes(b"")

    with pytest.raises(InvalidImageError):
        load_image_bytes(b"not-an-image")

    with pytest.raises(InvalidImageError):
        load_image_bytes(raw, max_bytes=10)


def test_crop_thumbnail_and_draw_boxes() -> None:
    img = Image.new("RGB", (200, 200), color=(50, 60, 70))
    box = BoundingBox(x1=40, y1=40, x2=140, y2=160)

    thumb_bytes = crop_face_thumbnail(img, box, size=(128, 128))
    thumb_img = load_image_bytes(thumb_bytes)
    assert thumb_img.size == (128, 128)

    annotated = draw_face_boxes(img, [(box, "Alice (0.99)", "#16A34A")])
    assert annotated.size == img.size
    assert annotated is not img


def test_quality_gate_pass_and_fail() -> None:
    cfg = Settings()
    rng = np.random.default_rng(0)
    # Sharp textured crop with mid brightness and >= 40px box passes quality gate.
    sharp_crop = rng.integers(60, 200, size=(112, 112, 3), dtype=np.uint8)
    ok_box = BoundingBox(x1=10, y1=10, x2=120, y2=120)
    ok_q = assess_face_quality(sharp_crop, ok_box, cfg)
    assert ok_q.passed is True
    assert ok_q.issues == []

    # Flat dark tiny crop fails sharpness, brightness, and size checks.
    bad_crop = np.full((112, 112, 3), 10, dtype=np.uint8)
    tiny_box = BoundingBox(x1=0, y1=0, x2=20, y2=20)
    bad_q = assess_face_quality(bad_crop, tiny_box, cfg)
    assert bad_q.passed is False
    assert len(bad_q.issues) == 3


def test_compute_roc_metrics_perfect_separation() -> None:
    scores = np.array([0.9, 0.85, 0.8, 0.1, 0.05, -0.1], dtype=np.float32)
    labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int32)
    roc_auc, eer, opt_thr, acc, tar_1e2, tar_1e3 = compute_roc_metrics(scores, labels)
    assert roc_auc == pytest.approx(1.0)
    assert eer == pytest.approx(0.0)
    assert acc == pytest.approx(1.0)
    assert tar_1e2 == pytest.approx(1.0)
    assert tar_1e3 == pytest.approx(1.0)
    assert 0.1 - 1e-6 <= opt_thr <= 0.8 + 1e-6
