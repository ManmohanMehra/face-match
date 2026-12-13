"""Bulk-enroll a directory of person-named subfolders into the FaceGallery."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

from face_match.config import Settings, get_settings
from face_match.engine import FaceEngine, NoFaceDetectedError
from face_match.gallery import FaceGallery
from face_match.image_utils import InvalidImageError, crop_face_thumbnail, load_image_bytes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class EnrollmentSummary:
    """Counts and timing returned by a bulk enrollment run."""

    people_considered: int = 0
    enrolled: int = 0
    skipped_existing: int = 0
    no_face: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0


def _collect_person_folders(
    root_dir: Path,
    sort_by: str = "count",
) -> list[tuple[str, list[Path]]]:
    """Return `(person_name, sorted_image_paths)` for each non-empty person subfolder."""
    folders: list[tuple[str, list[Path]]] = []
    for entry in root_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        images = sorted(
            p
            for p in entry.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            continue
        person_name = entry.name.replace("_", " ").strip()
        folders.append((person_name, images))

    if sort_by == "count":
        folders.sort(key=lambda item: (-len(item[1]), item[0].lower()))
    else:
        folders.sort(key=lambda item: item[0].lower())
    return folders


def enroll_directory(
    root_dir: Path,
    settings: Settings | None = None,
    max_people: int | None = None,
    max_per_person: int = 1,
    sort_by: str = "count",
    skip_existing: bool = True,
    progress_every: int = 50,
) -> EnrollmentSummary:
    """Enroll faces from `<root_dir>/<Person_Name>/*.jpg` into the local FaceGallery."""
    if not root_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

    cfg = settings or get_settings()
    engine = FaceEngine(cfg)
    gallery = FaceGallery(
        thumbnails_dir=cfg.thumbnails_dir,
        qdrant_path=cfg.qdrant_path,
        qdrant_url=cfg.qdrant_url,
        qdrant_api_key=cfg.qdrant_api_key,
        collection_name=cfg.qdrant_collection,
    )

    folders = _collect_person_folders(root_dir, sort_by=sort_by)
    if max_people is not None:
        folders = folders[:max_people]

    try:
        existing = gallery.existing_names() if skip_existing else set()
        summary = EnrollmentSummary(people_considered=len(folders))
        start = time.monotonic()

        print(
            f"Loading {engine.detector_name} + {engine.embedder_name} "
            f"({engine.device_name}) -> {gallery.mode_description} "
            f"for {len(folders)} people from {root_dir}...",
            flush=True,
        )
        engine.warmup()

        dataset_tag = root_dir.name
        for idx, (person_name, image_paths) in enumerate(folders, start=1):
            if skip_existing and person_name in existing:
                summary.skipped_existing += 1
                continue

            selected = image_paths[:max_per_person] if max_per_person > 0 else image_paths
            for img_path in selected:
                try:
                    pil_img = load_image_bytes(
                        img_path.read_bytes(), max_bytes=cfg.max_image_bytes
                    )
                    face = engine.extract_primary_face(pil_img)
                    thumb_bytes = crop_face_thumbnail(pil_img, face.box)
                    gallery.add(
                        name=person_name,
                        label=f"{dataset_tag}/{img_path.name}",
                        embedding=face.embedding,
                        thumbnail_bytes=thumb_bytes,
                    )
                    summary.enrolled += 1
                except NoFaceDetectedError:
                    summary.no_face += 1
                except (InvalidImageError, OSError, ValueError):
                    summary.failed += 1

            if progress_every > 0 and idx % progress_every == 0:
                elapsed = time.monotonic() - start
                print(
                    f"  [{idx}/{len(folders)}] enrolled={summary.enrolled} "
                    f"skipped={summary.skipped_existing} no_face={summary.no_face} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

        summary.elapsed_seconds = time.monotonic() - start
        print(
            f"Done in {summary.elapsed_seconds:.1f}s — enrolled={summary.enrolled}, "
            f"skipped={summary.skipped_existing}, no_face={summary.no_face}, "
            f"failed={summary.failed}, total_gallery={gallery.count()}",
            flush=True,
        )
        return summary
    finally:
        gallery.close()


def main() -> None:
    """CLI entrypoint for bulk folder enrollment."""
    parser = argparse.ArgumentParser(
        description="Enroll a folder of person-named subfolders into the Face Match gallery."
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Root directory containing one subfolder per person.",
    )
    parser.add_argument(
        "--max-people",
        type=int,
        default=None,
        help="Maximum number of people (subfolders) to enroll.",
    )
    parser.add_argument(
        "--max-per-person",
        type=int,
        default=1,
        help="Maximum number of photos to enroll per person (0 = all). Default: 1.",
    )
    parser.add_argument(
        "--sort",
        choices=("count", "name"),
        default="count",
        help="Sort people by photo count descending ('count') or alphabetically ('name').",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Enroll even if a person with the same name is already in the gallery.",
    )
    args = parser.parse_args()

    enroll_directory(
        root_dir=args.directory,
        max_people=args.max_people,
        max_per_person=args.max_per_person,
        sort_by=args.sort,
        skip_existing=not args.no_skip_existing,
    )


if __name__ == "__main__":
    main()
