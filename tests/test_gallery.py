"""Unit tests for the Qdrant-backed FaceGallery."""

from pathlib import Path
import numpy as np
import pytest

from face_match.gallery import FaceGallery


def _unit_vec(*values: float) -> np.ndarray:
    arr = np.array(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_gallery_crud_pagination_and_search(tmp_path: Path) -> None:
    gallery = FaceGallery(
        thumbnails_dir=tmp_path / "thumbs",
        in_memory=True,
        vector_size=4,
    )
    try:
        assert gallery.count() == 0

        alice = gallery.add(
            name="Alice",
            label="Badge #1",
            embedding=_unit_vec(1.0, 0.0, 0.0, 0.0),
            thumbnail_bytes=b"fake-jpg-alice",
        )
        bob = gallery.add(
            name="Bob",
            embedding=_unit_vec(0.0, 1.0, 0.0, 0.0),
            thumbnail_bytes=b"fake-jpg-bob",
        )

        assert gallery.count() == 2
        assert gallery.count(search="ali") == 1
        assert len(gallery.list_entries(search="badge")) == 1
        assert len(gallery.list_entries(limit=1, offset=0)) == 1
        assert alice.thumbnail_path is not None and alice.thumbnail_path.exists()

        results = gallery.search(_unit_vec(0.95, 0.05, 0.0, 0.0), top_k=2)
        assert len(results) == 2
        assert results[0][0].id == alice.id
        assert results[0][1] > 0.99
        assert results[1][0].id == bob.id

        assert gallery.delete_entry(alice.id) is True
        assert gallery.delete_entry(alice.id) is False
        assert not alice.thumbnail_path.exists()
        assert gallery.count() == 1

        cleared = gallery.clear()
        assert cleared == 1
        assert gallery.count() == 0
    finally:
        gallery.close()


def test_gallery_rejects_blank_name(tmp_path: Path) -> None:
    gallery = FaceGallery(
        thumbnails_dir=tmp_path / "thumbs",
        in_memory=True,
        vector_size=4,
    )
    try:
        with pytest.raises(ValueError):
            gallery.add(name="   ", embedding=_unit_vec(1.0, 0.0, 0.0, 0.0))
    finally:
        gallery.close()
