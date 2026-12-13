"""1:N Gallery Identification (Search) tab for the Streamlit UI."""

import streamlit as st

from face_match.client import FaceMatchAPIError, FaceMatchClient
from ui.components import (
    INFO_COLOR,
    MATCH_COLOR,
    NO_MATCH_COLOR,
    image_input,
    render_annotated_face,
    render_quality_summary,
    similarity_to_progress,
)


def render_identify_tab(
    client: FaceMatchClient,
    threshold: float,
    enforce_quality: bool = False,
) -> None:
    """Render the 1:N face identification search workflow."""
    st.subheader("1:N Gallery Identification")
    st.caption(
        "Upload or capture a probe photo to find the closest matching identities enrolled in the gallery."
    )

    col_left, col_right = st.columns([1, 1.3], gap="large")
    with col_left:
        probe = image_input("Choose Probe Photo", key="identify_probe")
        top_k = st.slider("Max results (Top-K)", min_value=1, max_value=20, value=5)
        search_clicked = st.button(
            "Search Gallery",
            type="primary",
            disabled=probe is None,
            use_container_width=True,
        )
        if probe is not None and not search_clicked:
            st.image(probe.pil_image, caption=probe.filename, use_container_width=True)

    if not search_clicked or probe is None:
        return

    with st.spinner("Searching enrolled gallery..."):
        try:
            result = client.search(
                image=probe.as_file_tuple(),
                top_k=top_k,
                threshold=threshold,
                enforce_quality=enforce_quality,
            )
        except FaceMatchAPIError as exc:
            st.error(f"Search failed: {exc}")
            return

    matches = result.get("matches", [])
    total_gallery = int(result.get("total_gallery_entries", 0))
    best_is_match = bool(matches and matches[0]["is_match"])

    with col_left:
        conf = float(result["query_face"]["confidence"])
        box_color = MATCH_COLOR if best_is_match else INFO_COLOR
        box_label = (
            f"{matches[0]['entry']['name']} ({matches[0]['similarity']:.2f})"
            if best_is_match
            else f"Probe ({conf:.2f})"
        )
        render_annotated_face(
            probe.pil_image,
            result["query_face"],
            label=box_label,
            color=box_color,
            caption=f"Probe face — detection confidence {conf:.2%}",
        )
        render_quality_summary(result["query_face"])

    with col_right:
        if total_gallery == 0:
            st.info(
                "The gallery is currently empty. Enroll at least one face in the **Gallery** tab first."
            )
            return

        matched_count = sum(1 for item in matches if item["is_match"])
        if matched_count > 0:
            top = matches[0]
            st.success(
                f"Top match: **{top['entry']['name']}** (similarity **{top['similarity']:.4f}**)"
            )
        else:
            st.warning(
                f"No enrolled face met the similarity threshold of **{threshold:.2f}**. "
                "Showing closest candidates below."
            )

        st.caption(f"Searched {total_gallery} enrolled entries (showing top {len(matches)}).")

        for rank, match in enumerate(matches, start=1):
            entry = match["entry"]
            sim = float(match["similarity"])
            dist = float(match["distance"])
            is_hit = bool(match["is_match"])
            badge = "MATCH" if is_hit else "BELOW THRESHOLD"
            badge_color = MATCH_COLOR if is_hit else NO_MATCH_COLOR

            with st.container(border=True):
                c_thumb, c_info = st.columns([1, 3])
                with c_thumb:
                    thumb_bytes = client.get_thumbnail(entry["id"])
                    if thumb_bytes:
                        st.image(thumb_bytes, use_container_width=True)
                with c_info:
                    st.markdown(
                        f"**#{rank} {entry['name']}** &nbsp; "
                        f"<span style='color:{badge_color};font-weight:600;font-size:0.85em;'>"
                        f"[{badge}]</span>",
                        unsafe_allow_html=True,
                    )
                    if entry.get("label"):
                        st.caption(entry["label"])
                    st.write(f"Similarity: `{sim:.4f}` &nbsp;|&nbsp; Distance: `{dist:.4f}`")
                    st.progress(similarity_to_progress(sim))
