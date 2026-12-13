"""1:1 Face Verification tab for the Streamlit UI."""

import streamlit as st

from face_match.client import FaceMatchAPIError, FaceMatchClient
from ui.components import (
    MATCH_COLOR,
    NO_MATCH_COLOR,
    image_input,
    render_annotated_face,
    render_quality_summary,
    similarity_to_progress,
)


def render_verify_tab(
    client: FaceMatchClient,
    threshold: float,
    enforce_quality: bool = False,
) -> None:
    """Render the 1:1 Face Verification workflow."""
    st.subheader("1:1 Face Verification")
    st.caption(
        "Upload or capture two photos to check whether they belong to the same person."
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown("**Reference Photo (A)**")
        img_a = image_input("Choose Reference Photo", key="verify_a")
        if img_a is not None:
            st.image(img_a.pil_image, caption=img_a.filename, use_container_width=True)

    with col_b:
        st.markdown("**Comparison Photo (B)**")
        img_b = image_input("Choose Comparison Photo", key="verify_b")
        if img_b is not None:
            st.image(img_b.pil_image, caption=img_b.filename, use_container_width=True)

    ready = img_a is not None and img_b is not None
    if not st.button(
        "Compare Faces",
        type="primary",
        disabled=not ready,
        use_container_width=True,
    ):
        return

    assert img_a is not None and img_b is not None
    with st.spinner("Detecting faces and computing similarity..."):
        try:
            result = client.verify(
                image_a=img_a.as_file_tuple(),
                image_b=img_b.as_file_tuple(),
                threshold=threshold,
                enforce_quality=enforce_quality,
            )
        except FaceMatchAPIError as exc:
            st.error(f"Verification failed: {exc}")
            return

    is_match = bool(result["is_match"])
    similarity = float(result["similarity"])
    distance = float(result["distance"])
    color = MATCH_COLOR if is_match else NO_MATCH_COLOR

    if is_match:
        st.success(
            f"MATCH — Cosine similarity **{similarity:.4f}** meets threshold **{threshold:.2f}**."
        )
    else:
        st.error(
            f"NO MATCH — Cosine similarity **{similarity:.4f}** is below threshold **{threshold:.2f}**."
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Cosine Similarity", f"{similarity:.4f}")
    m2.metric("Cosine Distance", f"{distance:.4f}")
    m3.metric("Threshold", f"{threshold:.2f}")
    st.progress(similarity_to_progress(similarity), text=f"Similarity: {similarity * 100:.1f}%")

    st.markdown("#### Detected Faces")
    res_a, res_b = st.columns(2, gap="large")
    with res_a:
        conf_a = float(result["face_a"]["confidence"])
        render_annotated_face(
            img_a.pil_image,
            result["face_a"],
            label=f"A ({conf_a:.2f})",
            color=color,
            caption=f"Photo A — detection confidence {conf_a:.2%}",
        )
        render_quality_summary(result["face_a"])
    with res_b:
        conf_b = float(result["face_b"]["confidence"])
        render_annotated_face(
            img_b.pil_image,
            result["face_b"],
            label=f"B ({conf_b:.2f})",
            color=color,
            caption=f"Photo B — detection confidence {conf_b:.2%}",
        )
        render_quality_summary(result["face_b"])
