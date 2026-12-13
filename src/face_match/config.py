"""Configuration settings for the face-match service."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables (FACE_MATCH_*)."""

    model_config = SettingsConfigDict(
        env_prefix="FACE_MATCH_",
        env_file=".env",
        extra="ignore",
    )

    # ONNX model pack (SCRFD det_10g.onnx + ArcFace w600k_r50.onnx)
    model_pack: str = "buffalo_l"
    models_dir: Path = Path.home() / ".cache" / "face-match" / "models"
    det_input_size: int = 640
    min_detection_confidence: float = 0.50
    nms_threshold: float = 0.40

    # Cosine similarity threshold for ArcFace w600k_r50 (typical range: 0.35 - 0.50)
    default_threshold: float = 0.40

    # KYC face quality gate thresholds
    min_face_px: float = 40.0
    min_blur_score: float = 35.0
    min_brightness: float = 35.0
    max_brightness: float = 225.0

    # Image upload limits
    max_image_bytes: int = 10 * 1024 * 1024  # 10 MiB

    # Storage & Qdrant vector database
    data_dir: Path = Path("data")
    qdrant_url: str | None = None  # Set to e.g. http://localhost:6333 for Qdrant server
    qdrant_api_key: str | None = None
    qdrant_collection: str = "face_gallery"

    # Runtime & server
    device: str = "auto"  # "auto", "cpu", or "cuda"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @property
    def qdrant_path(self) -> Path:
        """Directory for embedded local Qdrant storage."""
        return self.data_dir / "qdrant"

    @property
    def thumbnails_dir(self) -> Path:
        """Directory storing cropped face thumbnails for enrolled entries."""
        return self.data_dir / "thumbnails"


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings()
