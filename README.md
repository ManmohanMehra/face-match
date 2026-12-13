# face-match

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20Runtime-005CED)](https://onnxruntime.ai/)
[![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C)](https://qdrant.tech/)
[![Companion MRZ](https://img.shields.io/badge/KYC%20Companion-small--mrz-orange)](https://github.com/ManmohanMehra/small-mrz)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**CPU-first 1:1 Face Verification and 1:N Vector Identification using SCRFD-10G + ArcFace (`w600k_r50`) on ONNX Runtime, Qdrant HNSW vector search, and a KYC face quality gate — in ~64 ms on CPU with zero PyTorch runtime dependency.**

Built as the biometric companion to [**small-mrz**](https://github.com/ManmohanMehra/small-mrz) (ICAO 9303 passport/ID MRZ extraction), pairing document parsing with production-style face verification.

![face-match ONNX Runtime CPU Demo](docs/assets/demo_preview.png)

---

## How Face Matching Works

Modern biometric face matching solves two related problems:

| Mode | Question Answered | Typical Use Case |
| --- | --- | --- |
| **1:1 Verification** | *"Are these two photos the same person?"* | KYC selfie vs. passport/ID photo check |
| **1:N Identification** | *"Who in my gallery matches this photo?"* | Watchlist lookup, attendance, deduplication |

Rather than comparing raw pixels (which break under pose, lighting, or expression changes), `face-match` runs a **4-stage biometric pipeline**:

1. **Detection & 5-Point Landmark Alignment (`SCRFD-10G`)**: Locates every face and predicts 5 facial landmarks (left eye, right eye, nose tip, left/right mouth corners). A similarity transform (`cv2.estimateAffinePartial2D`) warps each face to the canonical `112×112` ArcFace template so eyes and mouth sit at fixed coordinates regardless of head tilt.
2. **KYC Face Quality Gate**: Before matching, computes **Laplacian sharpness** (blur detection), **grayscale luminance** (under/overexposure), and **bounding-box resolution** (`min(width, height)`). Optionally rejects low-quality captures (`enforce_quality=true`).
3. **Angular-Margin Face Embedding (`ArcFace w600k_r50`)**: Maps the aligned `112×112` face to a **512-dimensional L2-normalized vector** on a unit hypersphere. Unlike general-purpose vision embeddings (CLIP/SigLIP), ArcFace is trained with additive angular-margin loss specifically to separate *identities* rather than visual attributes.
4. **Cosine Similarity & Vector Search (`Qdrant`)**: Because vectors are unit-normalized, their dot product equals cosine similarity in `[-1, 1]`:
   - **Same person**: typically `0.45 – 0.85`
   - **Different people**: typically `-0.15 – 0.25`
   - **Default operating threshold**: `0.40` (configurable per request and in the UI)
   - For **1:N search**, embeddings are indexed in **Qdrant** (embedded locally with zero Docker, or connected to a Qdrant server via one env var).

---

## Highlights

- **Zero PyTorch / zero Cython build:** Self-contained SCRFD-10G ONNX decoder + 5-point Umeyama affine aligner + ArcFace `w600k_r50` ONNX inference. Auto-caches models once on first run (`~/.cache/face-match/models`).
- **Fast CPU-first inference:** `63.8 ms` median latency on Apple Silicon CPU with `100.00%` accuracy and `0.00%` EER on a 598-pair LFW benchmark.
- **Qdrant vector database:** Runs embedded locally (`data/qdrant`) for zero-friction demos, and switches to a Qdrant server (`FACE_MATCH_QDRANT_URL`) for production scaling.
- **KYC quality diagnostics:** Every detection returns `blur_score`, `brightness`, `face_size_px`, and actionable `issues`, with optional strict gating.
- **Deploy anywhere:** Ships as a Python library (`verify_faces`, `detect_faces`), CLI (`face-match`), FastAPI server (`face-match-api`), standalone/HF-Spaces-ready Streamlit UI (`ui/app.py`), and `docker compose` stack.

---

## Architecture

```mermaid
flowchart LR
    A[Input Image] --> B[Validate & EXIF Orient]
    B --> C[SCRFD-10G ONNX Detector<br/>Box + 5 Landmarks]
    C --> D[5-Point Affine Alignment<br/>112×112 Canonical Crop]
    D --> E[KYC Quality Gate<br/>Blur · Brightness · Size]
    D --> F[ArcFace w600k_r50 ONNX<br/>512-d Unit Vector]
    F --> G[1:1 Verification<br/>Cosine Similarity]
    F --> H[1:N Identification<br/>Qdrant HNSW Search]
```

---

## Performance (LFW `lfw_funneled` · CPU · ONNX Runtime)

Evaluated with `uv run face-match-benchmark /path/to/lfw_funneled --pos-pairs 300 --neg-pairs 300`:

| Metric | Result |
| --- | ---: |
| Pairs Evaluated | `598` (`298` pos / `300` neg) |
| **ROC-AUC** | **`1.0000`** |
| **Accuracy @ EER** | **`100.00%`** |
| **EER (Equal Error Rate)** | **`0.00%`** |
| Optimal Cosine Threshold | `0.3630` |
| TAR @ FAR = 1% (`1e-2`) | `100.00%` |
| TAR @ FAR = 0.1% (`1e-3`) | `100.00%` |
| Inference Latency (`p50` / `p95`) | `63.8 ms` / `129.2 ms` |

---

## Quickstart

### Install (Core / API / UI Extras)

```bash
# Core library + CLI (ONNX Runtime + OpenCV + Qdrant)
uv add face-match             # or: pip install face-match

# Optional extras:
uv add "face-match[api]"      # FastAPI + Uvicorn server
uv add "face-match[ui]"       # Streamlit interactive UI
uv add "face-match[all]"      # Everything
```

Or clone for local development:

```bash
git clone https://github.com/ManmohanMehra/face-match.git
cd face-match
uv sync --extra all
```

### 1. CLI (Single-Command Verification → JSON)

```bash
uv run face-match verify photo_a.jpg photo_b.jpg --threshold 0.40
uv run face-match detect photo_a.jpg
```

### 2. Python API

```python
from face_match import verify_faces

result = verify_faces("photo_a.jpg", "photo_b.jpg", threshold=0.40)
print(result["is_match"], result["similarity"], result["face_a"]["quality"])
```

### 3. FastAPI REST Server

```bash
uv run uvicorn face_match.api:app --reload
# Interactive OpenAPI docs: http://127.0.0.1:8000/docs
```

Endpoints:
- `GET /health` — runtime, loaded model status, vector store mode, gallery size
- `POST /detect` — detect faces + KYC quality metrics
- `POST /verify` — 1:1 verification (`image_a`, `image_b`, `threshold`, `enforce_quality`)
- `POST /gallery/enroll` — enroll a face into Qdrant with cropped thumbnail
- `POST /gallery/search` — 1:N HNSW vector search (`top_k`, `threshold`, `enforce_quality`)
- `GET /gallery/entries` — searchable, paginated gallery listing (`search`, `limit`, `offset`)

### 4. Interactive Streamlit UI (FastAPI or Standalone / HF Spaces)

```bash
# Connects to FastAPI server (default) or switch to Standalone in the sidebar:
uv run streamlit run ui/app.py

# Or run fully standalone in-process (zero separate API server needed):
FACE_MATCH_STANDALONE=1 uv run streamlit run ui/app.py
```

### 5. Bulk Enrollment & LFW Benchmark CLIs

```bash
# Enroll a folder of person-named subfolders (e.g. LFW):
uv run face-match-enroll /path/to/lfw_funneled --max-people 500 --max-per-person 1 --sort count

# Reproduce LFW ROC-AUC / EER / TAR@FAR / latency metrics:
uv run face-match-benchmark /path/to/lfw_funneled --pos-pairs 300 --neg-pairs 300
```

### 6. Docker Compose (Qdrant Server + FastAPI + Streamlit)

```bash
docker compose up --build
# FastAPI: http://localhost:8000/docs | UI: http://localhost:8501 | Qdrant: http://localhost:6333/dashboard
```

---

## Deploying to Hugging Face Spaces & PyPI

- **Hugging Face Spaces (Docker SDK)**: Use [Dockerfile.hf](Dockerfile.hf) — it runs `ui/app.py` standalone on port `7860` with `FACE_MATCH_STANDALONE=1` and zero external services.
- **PyPI Release**: Build and publish wheel + sdist directly via `uv`:
  ```bash
  uv build
  uv publish
  ```

---

## Roadmap

- [x] Self-contained `SCRFD-10G` + `ArcFace w600k_r50` ONNX Runtime pipeline (zero PyTorch)
- [x] Embedded & server **Qdrant** HNSW vector search + paginated gallery
- [x] KYC face quality gate + reproducible LFW ROC/EER benchmark
- [x] Standalone HF Spaces-ready Streamlit UI & PyPI-ready package extras
- [ ] Publish package to **PyPI** (`pip install face-match`) & live demo on **Hugging Face Spaces**
- [ ] Passive anti-spoofing / liveness ONNX head (e.g., MiniFASNet)
- [ ] Companion Rust ONNX Runtime + Axum server (**`face-match-rs`**) for zero-GIL high-throughput inference — following the [`small-mrz`](https://github.com/ManmohanMehra/small-mrz) → [`small-mrz-rs`](https://github.com/ManmohanMehra/small-mrz-rs) architecture

---

## Project Structure

```text
face-match/
├── src/face_match/
│   ├── __init__.py          # Public API: verify_faces(), detect_faces(), FaceEngine, FaceGallery
│   ├── sdk.py               # High-level one-line Python SDK helpers
│   ├── cli.py               # `face-match` CLI (verify / detect)
│   ├── scrfd.py             # Self-contained SCRFD-10G ONNX detector + 5-point affine alignment
│   ├── engine.py            # ONNX Runtime FaceEngine (SCRFD + ArcFace w600k_r50)
│   ├── quality.py           # KYC face quality gate (blur, brightness, resolution)
│   ├── gallery.py           # Qdrant vector store (embedded / in-memory / remote server)
│   ├── models.py            # Auto-downloader for InsightFace buffalo_l ONNX weights
│   ├── api.py               # FastAPI REST service
│   ├── client.py            # Synchronous HTTP client for FastAPI
│   ├── enroll_dir.py        # Bulk folder enrollment CLI (`face-match-enroll`)
│   ├── benchmark.py         # LFW ROC-AUC / EER / latency CLI (`face-match-benchmark`)
│   ├── image_utils.py       # EXIF decoding, thumbnail cropping, box drawing
│   ├── schemas.py           # Pydantic v2 API & domain schemas
│   └── config.py            # `FACE_MATCH_*` settings
├── ui/                      # Streamlit UI (FastAPI mode + Standalone/HF Spaces mode)
├── docs/assets/             # Demo preview image
├── tests/                   # Unit & FastAPI integration tests
├── Dockerfile               # Full API + UI container
├── Dockerfile.hf            # Standalone Hugging Face Spaces container (port 7860)
├── docker-compose.yml       # Qdrant + FastAPI + Streamlit stack
└── pyproject.toml           # PyPI metadata & optional extras ([api], [ui], [all])
```

---

## Testing

```bash
uv run pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
