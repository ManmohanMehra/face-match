"""Streamlit UI entrypoint for the Face Match service (FastAPI or Standalone/HF Spaces)."""

import os
import sys
from pathlib import Path

import streamlit as st

# Ensure the workspace root is importable when launched via `streamlit run ui/app.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from face_match.client import FaceMatchAPIError, FaceMatchClient  # noqa: E402
from ui.local_client import LocalFaceMatchClient  # noqa: E402
from ui.tabs.gallery import render_gallery_tab  # noqa: E402
from ui.tabs.identify import render_identify_tab  # noqa: E402
from ui.tabs.verify import render_verify_tab  # noqa: E402

DEFAULT_API_URL = os.getenv("FACE_MATCH_API_URL", "http://127.0.0.1:8000")
AUTO_STANDALONE = (
    os.getenv("FACE_MATCH_STANDALONE", "").lower() in {"1", "true", "yes"}
    or bool(os.getenv("SPACE_ID"))  # Auto-enable standalone mode on Hugging Face Spaces
)


def main() -> None:
    """Configure page layout, sidebar controls, and feature tabs."""
    st.set_page_config(
        page_title="Face Match",
        page_icon=":bust_in_silhouette:",
        layout="wide",
    )

    st.title("Face Match")
    st.caption(
        "1:1 Face Verification and 1:N Vector Identification powered by "
        "SCRFD-10G + ArcFace w600k_r50 (ONNX Runtime) and Qdrant."
    )

    with st.sidebar:
        st.header("Service Settings")
        mode = st.radio(
            "Execution Mode",
            options=("FastAPI Server", "Standalone (In-Process)"),
            index=1 if AUTO_STANDALONE else 0,
            help=(
                "Use 'Standalone' for single-process demos (e.g. Hugging Face Spaces) "
                "or 'FastAPI Server' to call a running REST backend."
            ),
        )

        if mode == "FastAPI Server":
            api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
            client: FaceMatchClient | LocalFaceMatchClient = FaceMatchClient(
                base_url=api_url
            )
        else:
            client = LocalFaceMatchClient()

        threshold = st.slider(
            "Match Threshold (Cosine Similarity)",
            min_value=0.15,
            max_value=0.85,
            value=0.40,
            step=0.01,
            help=(
                "Higher values are stricter (fewer false matches). "
                "0.35–0.50 is the standard operating range for ArcFace w600k_r50."
            ),
        )
        enforce_quality = st.toggle(
            "Enforce Face Quality Gate",
            value=False,
            help=(
                "Reject blurry, dark/overexposed, or tiny faces before matching or enrollment."
            ),
        )

        st.divider()
        st.subheader("Backend Status")
        try:
            health = client.health()
        except FaceMatchAPIError as exc:
            st.error("API Offline")
            st.caption(str(exc))
            st.code("uv run uvicorn face_match.api:app --reload", language="bash")
        else:
            model_state = "Ready" if health.get("model_loaded") else "Loading weights..."
            st.success(f"Online ({model_state})")
            st.caption(
                f"Detector: `{health['detector']}`  \n"
                f"Embedder: `{health['embedder']}`  \n"
                f"Runtime: `ONNX ({health['device']})`  \n"
                f"Vector DB: `{health['vector_store']}`  \n"
                f"Enrolled faces: **{health['gallery_size']}**"
            )

    tab_verify, tab_identify, tab_gallery = st.tabs(
        ["1:1 Verify", "1:N Identify", "Gallery"]
    )
    with tab_verify:
        render_verify_tab(client, threshold=threshold, enforce_quality=enforce_quality)  # type: ignore[arg-type]
    with tab_identify:
        render_identify_tab(client, threshold=threshold, enforce_quality=enforce_quality)  # type: ignore[arg-type]
    with tab_gallery:
        render_gallery_tab(client, enforce_quality=enforce_quality)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
