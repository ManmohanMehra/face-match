"""Reusable Streamlit UI components for face-match."""

from dataclasses import dataclass
from typing import Any

from PIL import Image
import streamlit as st

from face_match.image_utils import InvalidImageError, draw_face_boxes, load_image_bytes
from face_match.schemas import BoundingBox

MATCH_COLOR = "#16A34A"
NO_MATCH_COLOR = "#DC2626"
INFO_COLOR = "#2563EB"


@dataclass(frozen=True)
class UploadedImagePayload:
    """Validated image payload ready for display and API upload."""

    filename: str
    raw_bytes: bytes
    mime_type: str
    pil_image: Image.Image

    def as_file_tuple(self) -> tuple[str, bytes, str]:
        """Return (filename, bytes, content_type) tuple for httpx multipart upload."""
        return (self.filename, self.raw_bytes, self.mime_type)


def image_input(label: str, key: str) -> UploadedImagePayload | None:
    """Render an Upload / Webcam selector and return a decoded image payload."""
    source = st.radio(
        f"{label} source",
        options=("Upload", "Webcam"),
        horizontal=True,
        key=f"{key}_source",
        label_visibility="collapsed",
    )

    uploaded = None
    if source == "Upload":
        uploaded = st.file_uploader(
            label,
            type=["jpg", "jpeg", "png", "webp"],
            key=f"{key}_uploader",
        )
    else:
        uploaded = st.camera_input(label, key=f"{key}_camera")

    if uploaded is None:
        return None

    raw_bytes = uploaded.getvalue()
    try:
        pil_img = load_image_bytes(raw_bytes)
    except InvalidImageError as exc:
        st.error(str(exc))
        return None

    mime = uploaded.type or "image/jpeg"
    name = getattr(uploaded, "name", f"{key}.jpg") or f"{key}.jpg"
    return UploadedImagePayload(
        filename=name,
        raw_bytes=raw_bytes,
        mime_type=mime,
        pil_image=pil_img,
    )


def render_annotated_face(
    pil_image: Image.Image,
    face_payload: dict[str, Any],
    label: str,
    color: str,
    caption: str | None = None,
) -> None:
    """Overlay a detected face bounding box onto `pil_image` and render it."""
    box = BoundingBox(**face_payload["box"])
    annotated = draw_face_boxes(pil_image, [(box, label, color)])
    st.image(annotated, caption=caption, use_container_width=True)


def render_quality_summary(face_payload: dict[str, Any]) -> None:
    """Render compact KYC face quality gate metrics for a detected face."""
    quality = face_payload.get("quality")
    if not quality:
        return
    passed = bool(quality.get("passed", True))
    blur = float(quality.get("blur_score", 0.0))
    brightness = float(quality.get("brightness", 0.0))
    size_px = float(quality.get("face_size_px", 0.0))
    status_label = "Quality OK" if passed else "Low Quality"
    color = MATCH_COLOR if passed else NO_MATCH_COLOR
    st.markdown(
        f"<span style='color:{color};font-weight:600;font-size:0.85em;'>{status_label}</span> "
        f"&nbsp;·&nbsp; Sharpness `{blur:.0f}` &nbsp;·&nbsp; "
        f"Brightness `{brightness:.0f}` &nbsp;·&nbsp; Size `{size_px:.0f}px`",
        unsafe_allow_html=True,
    )
    for issue in quality.get("issues", []):
        st.caption(f"- {issue}")


def similarity_to_progress(similarity: float) -> float:
    """Clamp cosine similarity to [0.0, 1.0] for Streamlit progress bars."""
    return max(0.0, min(1.0, float(similarity)))
