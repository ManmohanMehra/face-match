"""Pydantic schemas for the face-match API and domain models."""

from datetime import datetime
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Pixel bounding box for a detected face in (x1, y1, x2, y2) format."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Return bounding box area in square pixels."""
        return self.width * self.height


class FaceQuality(BaseModel):
    """KYC face quality assessment metrics for a detected face."""

    passed: bool
    blur_score: float = Field(ge=0.0, description="Laplacian variance sharpness score")
    brightness: float = Field(ge=0.0, le=255.0, description="Mean grayscale luminance")
    face_size_px: float = Field(ge=0.0, description="Min bounding box side in pixels")
    issues: list[str] = Field(default_factory=list)


class DetectedFace(BaseModel):
    """Metadata for a single detected face."""

    face_index: int = Field(ge=0)
    confidence: float = Field(ge=0.0, le=1.0)
    box: BoundingBox
    quality: FaceQuality


class DetectResponse(BaseModel):
    """Response payload for face detection."""

    face_count: int = Field(ge=0)
    faces: list[DetectedFace]


class VerifyResponse(BaseModel):
    """Response payload for 1:1 face verification."""

    is_match: bool
    similarity: float = Field(ge=-1.0, le=1.0)
    distance: float = Field(ge=0.0, le=2.0)
    threshold: float = Field(ge=-1.0, le=1.0)
    face_a: DetectedFace
    face_b: DetectedFace


class GalleryEntry(BaseModel):
    """Public representation of an enrolled face in the gallery."""

    id: str
    name: str
    label: str = ""
    created_at: datetime
    thumbnail_url: str | None = None


class EnrollResponse(BaseModel):
    """Response payload after enrolling a face into the gallery."""

    entry: GalleryEntry
    face: DetectedFace


class SearchMatch(BaseModel):
    """A single candidate match returned by 1:N gallery search."""

    entry: GalleryEntry
    similarity: float = Field(ge=-1.0, le=1.0)
    distance: float = Field(ge=0.0, le=2.0)
    is_match: bool


class SearchResponse(BaseModel):
    """Response payload for 1:N gallery identification."""

    query_face: DetectedFace
    threshold: float
    total_gallery_entries: int
    matches: list[SearchMatch]


class GalleryListResponse(BaseModel):
    """Response payload listing enrolled gallery entries."""

    total: int
    entries: list[GalleryEntry]


class DeleteResponse(BaseModel):
    """Response payload for gallery deletion operations."""

    deleted: int


class HealthResponse(BaseModel):
    """Service health and runtime metadata."""

    status: str
    model_pack: str
    detector: str
    embedder: str
    device: str
    vector_store: str
    model_loaded: bool
    gallery_size: int
