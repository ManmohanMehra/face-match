"""Model weight management for SCRFD and ArcFace ONNX models."""

import logging
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

logger = logging.getLogger(__name__)

# Official InsightFace buffalo_l release containing SCRFD-10G and ArcFace w600k_r50.
BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)
DETECTOR_FILENAME = "det_10g.onnx"
EMBEDDER_FILENAME = "w600k_r50.onnx"
REQUIRED_FILES = (DETECTOR_FILENAME, EMBEDDER_FILENAME)


def ensure_onnx_models(models_dir: Path, model_pack: str = "buffalo_l") -> tuple[Path, Path]:
    """Ensure SCRFD and ArcFace ONNX files exist locally, downloading once if missing."""
    pack_dir = models_dir / model_pack
    det_path = pack_dir / DETECTOR_FILENAME
    emb_path = pack_dir / EMBEDDER_FILENAME

    if det_path.exists() and emb_path.exists():
        return det_path, emb_path

    if model_pack != "buffalo_l":
        raise ValueError(f"Unsupported model_pack '{model_pack}'. Only 'buffalo_l' is supported.")

    pack_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading InsightFace %s ONNX models to %s...", model_pack, pack_dir)

    with tempfile.TemporaryDirectory(dir=pack_dir) as tmp:
        zip_path = Path(tmp) / f"{model_pack}.zip"
        urllib.request.urlretrieve(BUFFALO_L_URL, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = {Path(name).name: name for name in zf.namelist()}
            for filename in REQUIRED_FILES:
                if filename not in members:
                    raise RuntimeError(
                        f"Expected '{filename}' inside {BUFFALO_L_URL}, found: {sorted(members)}"
                    )
                target = pack_dir / filename
                tmp_target = Path(tmp) / filename
                with zf.open(members[filename]) as src, tmp_target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                shutil.move(str(tmp_target), str(target))

    logger.info("Downloaded %s and %s successfully.", DETECTOR_FILENAME, EMBEDDER_FILENAME)
    return det_path, emb_path
