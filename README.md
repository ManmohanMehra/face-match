# Face Match — Biometric Verification & Vector Identification Service

A production-oriented **1:1 Face Verification** and **1:N Gallery Identification** service built with **SCRFD-10G + ArcFace (`w600k_r50`)** on **ONNX Runtime**, **Qdrant** HNSW vector search, **KYC face quality gating**, **FastAPI**, and **Streamlit**.

> Zero PyTorch runtime dependency — pure ONNX Runtime inference with self-contained SCRFD 5-point landmark alignment and embedded-or-server Qdrant storage.

## Architecture

```
Upload / Webcam Image
        │
        ▼
  SCRFD-10G (ONNX)  ──►  5-Point Similarity Transform (112×112 Alignment)
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
        KYC Quality Gate             ArcFace w600k_r50 (ONNX)
   (blur, brightness, size)          512-d L2-Normalized Vector
                                               │
                           ┌───────────────────┴───────────────────┐
                           ▼                                       ▼
                  1:1 Verification                        1:N Identification
                 (Cosine Similarity)                    (Qdrant HNSW Search)
```

## Key Features

- **SOTA ONNX Pipeline**: Self-contained `SCRFD-10G` detector + 5-point Umeyama affine alignment + `ArcFace w600k_r50` 512-d embeddings on ONNX Runtime (auto-downloads `buffalo_l` ONNX weights once into `~/.cache/face-match/models`).
- **Qdrant Vector Database**: Runs **embedded locally** (`data/qdrant`) with zero Docker setup for development, or connects to a **Qdrant server** via `FACE_MATCH_QDRANT_URL` in production.
- **KYC Face Quality Gate**: Evaluates Laplacian sharpness, exposure/brightness, and minimum face pixel size on every face, with optional strict rejection (`enforce_quality=true`).
- **FastAPI REST Service (`src/face_match/api.py`)**: Non-blocking threadpool inference, background model warmup, OpenAPI docs at `/docs`, paginated/searchable gallery endpoints, and cropped face thumbnails.
- **Streamlit UI (`ui/app.py`)**: Interactive 1:1 Verify, 1:N Identify, and paginated Gallery Management tabs with Upload & Webcam support and live quality diagnostics.
- **Reproducible Biometric Benchmark (`face-match-benchmark`)**: Computes ROC-AUC, EER, TAR@FAR, optimal threshold, and p50/p95 latency on LFW-style datasets.

## Benchmark Results (LFW `lfw_funneled`, Apple Silicon CPU — ONNX Runtime)

Evaluated with `uv run face-match-benchmark /path/to/lfw_funneled --pos-pairs 300 --neg-pairs 300`:

| Metric | Value |
| --- | --- |
| Pairs Evaluated | 598 (298 pos / 300 neg) |
| **ROC-AUC** | **1.0000** |
| **Accuracy @ EER** | **100.00%** |
| **EER (Equal Error Rate)** | **0.00%** |
| Optimal Cosine Threshold | `0.3630` |
| TAR @ FAR = 1% (1e-2) | `100.00%` |
| TAR @ FAR = 0.1% (1e-3) | `100.00%` |
| Inference Latency (p50 / p95) | `63.8 ms` / `129.2 ms` |

## Quick Start (Local, Zero Docker)

### 1. Install dependencies

```bash
uv sync
```

### 2. Start the FastAPI backend

```bash
uv run uvicorn face_match.api:app --reload
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### 3. Start the Streamlit UI (in a second terminal)

```bash
uv run streamlit run ui/app.py
```

Open `http://localhost:8501`.

## Docker Compose (Qdrant Server + FastAPI + Streamlit)

```bash
docker compose up --build
```

- FastAPI: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`
- Qdrant Dashboard: `http://localhost:6333/dashboard`

## CLI Utilities

### Bulk-enroll a folder of person-named subfolders

```bash
uv run face-match-enroll /path/to/lfw_funneled --max-people 500 --max-per-person 1 --sort count
```

*(Note: When using embedded local Qdrant, stop `uvicorn` while running `face-match-enroll` directly, or point both to a Qdrant server via `FACE_MATCH_QDRANT_URL`.)*

### Run LFW verification benchmark

```bash
uv run face-match-benchmark /path/to/lfw_funneled --pos-pairs 300 --neg-pairs 300
```

## Configuration

All settings use the `FACE_MATCH_` environment prefix (or `.env`):

| Variable | Default | Description |
| --- | --- | --- |
| `FACE_MATCH_DEFAULT_THRESHOLD` | `0.40` | Default ArcFace cosine similarity threshold |
| `FACE_MATCH_QDRANT_URL` | *(none — embedded)* | Set to e.g. `http://localhost:6333` for Qdrant server |
| `FACE_MATCH_QDRANT_API_KEY` | *(none)* | Optional API key for Qdrant Cloud / secured server |
| `FACE_MATCH_DATA_DIR` | `data` | Directory for embedded Qdrant storage & thumbnails |
| `FACE_MATCH_MODELS_DIR` | `~/.cache/face-match/models` | Local cache for `det_10g.onnx` & `w600k_r50.onnx` |
| `FACE_MATCH_DEVICE` | `auto` | ONNX Runtime device (`auto`, `cpu`, `cuda`) |
| `FACE_MATCH_API_URL` | `http://127.0.0.1:8000` | Backend URL used by the Streamlit UI |

## Running Tests

```bash
uv run pytest -v
```
