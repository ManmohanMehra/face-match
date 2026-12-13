"""Image loading, validation, cropping, and annotation utilities."""

import io
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from face_match.schemas import BoundingBox


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


def load_image_bytes(data: bytes, max_bytes: int = 10 * 1024 * 1024) -> Image.Image:
    """Decode raw image bytes into an EXIF-oriented RGB PIL Image."""
    if not data:
        raise InvalidImageError("Uploaded image is empty.")
    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise InvalidImageError(f"Image exceeds the {limit_mb:.1f} MB size limit.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            # Respect camera EXIF orientation so portrait photos are upright for MTCNN.
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("File is not a supported image format.") from exc


def crop_face_thumbnail(
    image: Image.Image,
    box: BoundingBox,
    size: tuple[int, int] = (160, 160),
    padding: float = 0.25,
) -> bytes:
    """Crop a face region with margin and encode it as a compact JPEG thumbnail."""
    width, height = image.size
    box_w = box.x2 - box.x1
    box_h = box.y2 - box.y1
    pad_x = box_w * padding
    pad_y = box_h * padding

    x1 = max(0, int(box.x1 - pad_x))
    y1 = max(0, int(box.y1 - pad_y))
    x2 = min(width, int(box.x2 + pad_x))
    y2 = min(height, int(box.y2 + pad_y))

    crop = image.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
    thumb = ImageOps.fit(crop, size, method=Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def draw_face_boxes(
    image: Image.Image,
    annotations: list[tuple[BoundingBox, str, str]],
) -> Image.Image:
    """Return a copy of `image` with labeled bounding boxes drawn on top.

    Each annotation is a tuple of `(box, label, hex_color)`.
    """
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    line_width = max(2, min(canvas.size) // 180)

    for box, label, color in annotations:
        coords = (box.x1, box.y1, box.x2, box.y2)
        draw.rectangle(coords, outline=color, width=line_width)

        if label:
            text_bbox = draw.textbbox((box.x1, box.y1), label)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            pad = 4
            label_y = max(0.0, box.y1 - text_h - 2 * pad)
            draw.rectangle(
                (box.x1, label_y, box.x1 + text_w + 2 * pad, label_y + text_h + 2 * pad),
                fill=color,
            )
            draw.text((box.x1 + pad, label_y + pad), label, fill="#FFFFFF")

    return canvas
