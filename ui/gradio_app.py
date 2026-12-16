"""Gradio UI wrapper for Hugging Face Spaces (SCRFD + ArcFace ONNX + Qdrant)."""

import os
import sys
from pathlib import Path

from PIL import Image
import gradio as gr

try:
    import spaces

    _gpu = spaces.GPU
except ImportError:

    def _gpu(fn):  # type: ignore[misc]
        return fn

# Ensure `src/` is importable when run directly as `app.py` on Hugging Face Spaces.
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
elif (ROOT_DIR.parent / "src").exists() and str(ROOT_DIR.parent / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR.parent / "src"))

os.environ.setdefault("FACE_MATCH_DATA_DIR", "/tmp/face-match/data")
os.environ.setdefault("FACE_MATCH_MODELS_DIR", "/tmp/face-match/models")

from face_match.config import get_settings  # noqa: E402
from face_match.engine import (  # noqa: E402
    FaceEngine,
    LowQualityFaceError,
    NoFaceDetectedError,
    cosine_distance,
    cosine_similarity,
)
from face_match.gallery import FaceGallery  # noqa: E402
from face_match.image_utils import crop_face_thumbnail, draw_face_boxes  # noqa: E402

MATCH_COLOR = "#16A34A"
NO_MATCH_COLOR = "#DC2626"
INFO_COLOR = "#2563EB"

_CFG = get_settings()
_ENGINE = FaceEngine(_CFG)
_GALLERY = FaceGallery(
    thumbnails_dir=_CFG.thumbnails_dir,
    qdrant_path=_CFG.qdrant_path,
    qdrant_url=_CFG.qdrant_url,
    qdrant_api_key=_CFG.qdrant_api_key,
    collection_name=_CFG.qdrant_collection,
)


def _format_quality(q) -> str:
    tag = "Quality OK" if q.passed else "Low Quality"
    base = f"{tag} (sharpness `{q.blur_score:.0f}`, brightness `{q.brightness:.0f}`, size `{q.face_size_px:.0f}px`)"
    if q.issues:
        return base + " — " + "; ".join(q.issues)
    return base


def _gallery_preview_items() -> tuple[list[tuple[Image.Image, str]], str]:
    entries = _GALLERY.list_entries(limit=48)
    total = _GALLERY.count()
    items: list[tuple[Image.Image, str]] = []
    for rec in entries:
        if rec.thumbnail_path and rec.thumbnail_path.exists():
            caption = f"{rec.name} ({rec.label})" if rec.label else rec.name
            items.append((Image.open(rec.thumbnail_path).convert("RGB"), caption))
    return items, f"**Enrolled faces in Qdrant:** `{total}`"


@_gpu
def run_verify(
    img_a: Image.Image | None,
    img_b: Image.Image | None,
    threshold: float,
    enforce_quality: bool,
):
    if img_a is None or img_b is None:
        return "Upload both Reference Photo A and Comparison Photo B.", None, None

    try:
        face_a = _ENGINE.extract_primary_face(img_a, enforce_quality=enforce_quality)
        face_b = _ENGINE.extract_primary_face(img_b, enforce_quality=enforce_quality)
    except (NoFaceDetectedError, LowQualityFaceError) as exc:
        return f"**Verification rejected:** {exc}", img_a, img_b

    sim = cosine_similarity(face_a.embedding, face_b.embedding)
    dist = cosine_distance(sim)
    is_match = sim >= threshold
    color = MATCH_COLOR if is_match else NO_MATCH_COLOR
    verdict = "MATCH" if is_match else "NO MATCH"

    ann_a = draw_face_boxes(img_a, [(face_a.box, f"A ({face_a.confidence:.2f})", color)])
    ann_b = draw_face_boxes(img_b, [(face_b.box, f"B ({face_b.confidence:.2f})", color)])

    summary = (
        f"### {verdict}\n"
        f"- **Cosine Similarity:** `{sim:.4f}` | **Distance:** `{dist:.4f}` | **Threshold:** `{threshold:.2f}`\n"
        f"- **Photo A:** {_format_quality(face_a.quality)}\n"
        f"- **Photo B:** {_format_quality(face_b.quality)}"
    )
    return summary, ann_a, ann_b


def run_enroll(
    name: str,
    label: str,
    image: Image.Image | None,
    enforce_quality: bool,
):
    clean_name = (name or "").strip()
    if not clean_name or image is None:
        items, count_md = _gallery_preview_items()
        return "Provide both a person name and a face photo.", None, items, count_md

    try:
        face = _ENGINE.extract_primary_face(image, enforce_quality=enforce_quality)
        thumb = crop_face_thumbnail(image, face.box)
        rec = _GALLERY.add(
            name=clean_name,
            label=(label or "").strip(),
            embedding=face.embedding,
            thumbnail_bytes=thumb,
        )
    except (NoFaceDetectedError, LowQualityFaceError, ValueError) as exc:
        items, count_md = _gallery_preview_items()
        return f"**Enrollment failed:** {exc}", image, items, count_md

    ann = draw_face_boxes(image, [(face.box, f"{rec.name} ({face.confidence:.2f})", INFO_COLOR)])
    items, count_md = _gallery_preview_items()
    msg = f"Enrolled **{rec.name}** (`{rec.id[:8]}`) — {_format_quality(face.quality)}"
    return msg, ann, items, count_md


def run_clear_gallery():
    deleted = _GALLERY.clear()
    items, count_md = _gallery_preview_items()
    return f"Cleared **{deleted}** entries from Qdrant gallery.", items, count_md


def run_identify(
    probe: Image.Image | None,
    top_k: int,
    threshold: float,
    enforce_quality: bool,
):
    if probe is None:
        return "Upload a probe photo to search the gallery.", None, []

    total = _GALLERY.count()
    if total == 0:
        return "Gallery is empty. Enroll at least one face in the **Gallery** tab first.", probe, []

    try:
        face = _ENGINE.extract_primary_face(probe, enforce_quality=enforce_quality)
    except (NoFaceDetectedError, LowQualityFaceError) as exc:
        return f"**Search rejected:** {exc}", probe, []

    ranked = _GALLERY.search(face.embedding, top_k=int(top_k))
    best_hit = bool(ranked and ranked[0][1] >= threshold)
    box_color = MATCH_COLOR if best_hit else INFO_COLOR
    box_label = (
        f"{ranked[0][0].name} ({ranked[0][1]:.2f})"
        if best_hit
        else f"Probe ({face.confidence:.2f})"
    )
    ann_probe = draw_face_boxes(probe, [(face.box, box_label, box_color)])

    lines = [
        f"**Probe:** {_format_quality(face.quality)}",
        f"Searched `{total}` enrolled entries in Qdrant:",
        "",
        "| Rank | Name | Status | Similarity | Distance |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    thumbs: list[tuple[Image.Image, str]] = []
    for idx, (rec, score) in enumerate(ranked, start=1):
        status = "MATCH" if score >= threshold else "Below threshold"
        lines.append(
            f"| #{idx} | **{rec.name}** | {status} | `{score:.4f}` | `{cosine_distance(score):.4f}` |"
        )
        if rec.thumbnail_path and rec.thumbnail_path.exists():
            thumbs.append((Image.open(rec.thumbnail_path).convert("RGB"), f"#{idx} {rec.name} ({score:.2f})"))

    return "\n".join(lines), ann_probe, thumbs


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="Face Match") as demo:
        gr.Markdown(
            "# Face Match\n"
            "CPU-first **1:1 Face Verification** and **1:N Vector Identification** powered by "
            "**SCRFD-10G + ArcFace `w600k_r50` (ONNX Runtime)**, **Qdrant**, and a **Face Quality Gate**."
        )

        with gr.Tab("1:1 Verify"):
            with gr.Row():
                v_img_a = gr.Image(type="pil", label="Reference Photo (A)")
                v_img_b = gr.Image(type="pil", label="Comparison Photo (B)")
            with gr.Row():
                v_thr = gr.Slider(0.15, 0.85, value=0.40, step=0.01, label="Match Threshold (Cosine Similarity)")
                v_qual = gr.Checkbox(value=False, label="Enforce Face Quality Gate")
            v_btn = gr.Button("Compare Faces", variant="primary")
            v_out_md = gr.Markdown()
            with gr.Row():
                v_ann_a = gr.Image(type="pil", label="Detected Face A")
                v_ann_b = gr.Image(type="pil", label="Detected Face B")
            v_btn.click(
                run_verify,
                inputs=[v_img_a, v_img_b, v_thr, v_qual],
                outputs=[v_out_md, v_ann_a, v_ann_b],
            )

        with gr.Tab("1:N Identify"):
            with gr.Row():
                with gr.Column(scale=1):
                    s_probe = gr.Image(type="pil", label="Probe Photo")
                    s_topk = gr.Slider(1, 20, value=5, step=1, label="Top-K Results")
                    s_thr = gr.Slider(0.15, 0.85, value=0.40, step=0.01, label="Match Threshold")
                    s_qual = gr.Checkbox(value=False, label="Enforce Face Quality Gate")
                    s_btn = gr.Button("Search Gallery", variant="primary")
                with gr.Column(scale=1):
                    s_ann = gr.Image(type="pil", label="Detected Probe Face")
                    s_md = gr.Markdown()
                    s_gallery = gr.Gallery(label="Top Matches", columns=3, height="auto")
            s_btn.click(
                run_identify,
                inputs=[s_probe, s_topk, s_thr, s_qual],
                outputs=[s_md, s_ann, s_gallery],
            )

        with gr.Tab("Gallery"):
            with gr.Row():
                with gr.Column(scale=1):
                    g_name = gr.Textbox(label="Person Name *", placeholder="e.g., Ada Lovelace")
                    g_label = gr.Textbox(label="Notes / Label (optional)", placeholder="e.g., Front portrait")
                    g_img = gr.Image(type="pil", label="Enrollment Photo")
                    g_qual = gr.Checkbox(value=False, label="Enforce Face Quality Gate")
                    g_btn = gr.Button("Enroll Face", variant="primary")
                    g_msg = gr.Markdown()
                with gr.Column(scale=1):
                    g_ann = gr.Image(type="pil", label="Enrolled Face Preview")
            g_count = gr.Markdown("**Enrolled faces in Qdrant:** `0`")
            g_view = gr.Gallery(label="Enrolled Identities", columns=4, height="auto")
            with gr.Row():
                g_refresh = gr.Button("Refresh Gallery")
                g_clear = gr.Button("Clear Gallery", variant="stop")

            g_btn.click(
                run_enroll,
                inputs=[g_name, g_label, g_img, g_qual],
                outputs=[g_msg, g_ann, g_view, g_count],
            )
            g_refresh.click(lambda: _gallery_preview_items(), outputs=[g_view, g_count])
            g_clear.click(run_clear_gallery, outputs=[g_msg, g_view, g_count])

    return demo


if __name__ == "__main__":
    build_demo().launch()
