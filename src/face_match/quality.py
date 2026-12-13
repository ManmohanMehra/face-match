"""KYC face quality gate: sharpness, exposure, and resolution checks."""

import cv2
import numpy as np

from face_match.config import Settings
from face_match.schemas import BoundingBox, FaceQuality


def assess_face_quality(
    aligned_bgr_112: np.ndarray,
    box: BoundingBox,
    settings: Settings,
) -> FaceQuality:
    """Compute blur, brightness, and resolution metrics for a detected face."""
    gray = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    face_size_px = float(min(box.width, box.height))

    issues: list[str] = []
    if face_size_px < settings.min_face_px:
        issues.append(
            f"Face is too small ({face_size_px:.0f}px < {settings.min_face_px:.0f}px minimum)."
        )
    if blur_score < settings.min_blur_score:
        issues.append(
            f"Face appears blurry (sharpness {blur_score:.1f} < {settings.min_blur_score:.1f})."
        )
    if brightness < settings.min_brightness:
        issues.append(
            f"Face is too dark (brightness {brightness:.1f} < {settings.min_brightness:.1f})."
        )
    elif brightness > settings.max_brightness:
        issues.append(
            f"Face is overexposed (brightness {brightness:.1f} > {settings.max_brightness:.1f})."
        )

    return FaceQuality(
        passed=len(issues) == 0,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        face_size_px=round(face_size_px, 1),
        issues=issues,
    )
