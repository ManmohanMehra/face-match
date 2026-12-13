"""Gallery Enrollment & Management tab for the Streamlit UI."""

import streamlit as st

from face_match.client import FaceMatchAPIError, FaceMatchClient
from ui.components import INFO_COLOR, image_input, render_annotated_face, render_quality_summary


def render_gallery_tab(
    client: FaceMatchClient,
    enforce_quality: bool = False,
) -> None:
    """Render face enrollment and enrolled gallery management controls."""
    st.subheader("Gallery Management")
    st.caption(
        "Enroll reference photos into the Qdrant vector gallery for 1:N identification. "
        "You can enroll multiple photos per person to improve recognition across angles and lighting."
    )

    with st.expander("Enroll a New Face", expanded=True):
        col_form, col_preview = st.columns([1.2, 1], gap="large")
        with col_form:
            name = st.text_input("Person Name *", placeholder="e.g., Ada Lovelace")
            label = st.text_input(
                "Notes / Label (optional)",
                placeholder="e.g., Passport photo, Badge #42",
            )
            photo = image_input("Choose Enrollment Photo", key="gallery_enroll")
            enroll_clicked = st.button(
                "Enroll Face",
                type="primary",
                disabled=not (name.strip() and photo is not None),
                use_container_width=True,
            )

        with col_preview:
            if photo is not None and not enroll_clicked:
                st.image(photo.pil_image, caption=photo.filename, use_container_width=True)

        if enroll_clicked and photo is not None:
            with st.spinner("Extracting face embedding and saving to gallery..."):
                try:
                    resp = client.enroll(
                        name=name.strip(),
                        label=label.strip(),
                        image=photo.as_file_tuple(),
                        enforce_quality=enforce_quality,
                    )
                except FaceMatchAPIError as exc:
                    st.error(f"Enrollment failed: {exc}")
                else:
                    entry = resp["entry"]
                    st.success(f"Enrolled **{entry['name']}** (ID: `{entry['id'][:8]}`).")
                    with col_preview:
                        conf = float(resp["face"]["confidence"])
                        render_annotated_face(
                            photo.pil_image,
                            resp["face"],
                            label=f"{entry['name']} ({conf:.2f})",
                            color=INFO_COLOR,
                            caption=f"Enrolled face — detection confidence {conf:.2%}",
                        )
                        render_quality_summary(resp["face"])

    st.divider()
    st.markdown("#### Enrolled Faces")

    filter_col, page_size_col = st.columns([3, 1])
    with filter_col:
        search_query = st.text_input(
            "Filter by name or label",
            placeholder="Search enrolled people...",
            key="gallery_search_query",
        )
    with page_size_col:
        page_size = st.selectbox("Per page", options=[12, 24, 48], index=1, key="gallery_page_size")

    page = int(st.session_state.get("gallery_page", 1))
    offset = (page - 1) * page_size

    try:
        listing = client.list_entries(
            search=search_query or None,
            limit=page_size,
            offset=offset,
        )
    except FaceMatchAPIError as exc:
        st.error(f"Could not load gallery: {exc}")
        return

    total = int(listing.get("total", 0))
    entries = listing.get("entries", [])
    total_pages = max(1, (total + page_size - 1) // page_size)
    if page > total_pages:
        st.session_state["gallery_page"] = 1
        st.rerun()

    if total == 0:
        if search_query:
            st.info(f"No enrolled faces match `{search_query}`.")
        else:
            st.info("No faces enrolled yet. Add your first face above.")
        return

    header_col, clear_col = st.columns([3, 1])
    with header_col:
        st.caption(
            f"Showing **{offset + 1}–{min(offset + len(entries), total)}** of **{total}** enrolled face samples "
            f"(Page {page} of {total_pages})"
        )
    with clear_col:
        confirm_clear = st.checkbox("Confirm clear all", key="confirm_clear_gallery")
        if st.button(
            "Clear Gallery",
            disabled=not confirm_clear,
            use_container_width=True,
        ):
            try:
                client.clear_gallery()
                st.session_state["gallery_page"] = 1
                st.rerun()
            except FaceMatchAPIError as exc:
                st.error(f"Failed to clear gallery: {exc}")

    if total_pages > 1:
        p_prev, p_info, p_next = st.columns([1, 2, 1])
        with p_prev:
            if st.button("Previous", disabled=page <= 1, use_container_width=True):
                st.session_state["gallery_page"] = page - 1
                st.rerun()
        with p_info:
            st.markdown(
                f"<div style='text-align:center;padding-top:6px;'>Page {page} / {total_pages}</div>",
                unsafe_allow_html=True,
            )
        with p_next:
            if st.button("Next", disabled=page >= total_pages, use_container_width=True):
                st.session_state["gallery_page"] = page + 1
                st.rerun()

    cols_per_row = 4
    for row_start in range(0, len(entries), cols_per_row):
        row_items = entries[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, entry in zip(cols, row_items):
            with col:
                with st.container(border=True):
                    thumb = client.get_thumbnail(entry["id"])
                    if thumb:
                        st.image(thumb, use_container_width=True)
                    st.markdown(f"**{entry['name']}**")
                    if entry.get("label"):
                        st.caption(entry["label"])
                    st.caption(f"ID: `{entry['id'][:8]}`")
                    if st.button(
                        "Delete",
                        key=f"del_{entry['id']}",
                        use_container_width=True,
                    ):
                        try:
                            client.delete_entry(entry["id"])
                            st.rerun()
                        except FaceMatchAPIError as exc:
                            st.error(f"Delete failed: {exc}")
