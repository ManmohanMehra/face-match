"""FastAPI service exposing 1:1 verification and 1:N Qdrant gallery face matching."""

from contextlib import asynccontextmanager
import logging
import threading
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from face_match.config import Settings, get_settings
from face_match.engine import (
    FaceDetection,
    FaceEngine,
    LowQualityFaceError,
    NoFaceDetectedError,
    cosine_distance,
    cosine_similarity,
)
from face_match.gallery import FaceGallery, GalleryRecord
from face_match.image_utils import (
    InvalidImageError,
    crop_face_thumbnail,
    load_image_bytes,
)
from face_match.schemas import (
    DeleteResponse,
    DetectedFace,
    DetectResponse,
    EnrollResponse,
    GalleryEntry,
    GalleryListResponse,
    HealthResponse,
    SearchMatch,
    SearchResponse,
    VerifyResponse,
)

logger = logging.getLogger(__name__)


def _to_detected_face(detection: FaceDetection, index: int = 0) -> DetectedFace:
    return DetectedFace(
        face_index=index,
        confidence=round(detection.confidence, 4),
        box=detection.box,
        quality=detection.quality,
    )


def _to_gallery_entry(record: GalleryRecord) -> GalleryEntry:
    thumb_url = (
        f"/gallery/entries/{record.id}/thumbnail"
        if record.thumbnail_path is not None
        else None
    )
    return GalleryEntry(
        id=record.id,
        name=record.name,
        label=record.label,
        created_at=record.created_at,
        thumbnail_url=thumb_url,
    )


async def _decode_upload(upload: UploadFile, max_bytes: int):
    raw = await upload.read()
    try:
        return load_image_bytes(raw, max_bytes=max_bytes)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def create_app(
    settings: Settings | None = None,
    engine: FaceEngine | None = None,
    gallery: FaceGallery | None = None,
    warmup_on_startup: bool = False,
) -> FastAPI:
    """Create and configure the FastAPI application with injectable dependencies."""
    cfg = settings or get_settings()
    face_engine = engine or FaceEngine(cfg)
    face_gallery = gallery or FaceGallery(
        thumbnails_dir=cfg.thumbnails_dir,
        qdrant_path=cfg.qdrant_path,
        qdrant_url=cfg.qdrant_url,
        qdrant_api_key=cfg.qdrant_api_key,
        collection_name=cfg.qdrant_collection,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if warmup_on_startup:
            def _bg_warmup() -> None:
                try:
                    face_engine.warmup()
                except Exception:
                    logger.exception("Background FaceEngine warmup failed")

            threading.Thread(target=_bg_warmup, daemon=True).start()
        try:
            yield
        finally:
            face_gallery.close()

    app = FastAPI(
        title="Face Match Service",
        description="SCRFD + ArcFace (ONNX Runtime) 1:1 Verification & Qdrant 1:N Identification API",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.engine = face_engine
    app.state.gallery = face_gallery

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_pack=face_engine.model_pack,
            detector=face_engine.detector_name,
            embedder=face_engine.embedder_name,
            device=face_engine.device_name,
            vector_store=face_gallery.mode_description,
            model_loaded=face_engine.is_loaded,
            gallery_size=face_gallery.count(),
        )

    @app.post("/detect", response_model=DetectResponse, tags=["face"])
    async def detect_faces(
        image: UploadFile = File(...),
        min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> DetectResponse:
        pil_img = await _decode_upload(image, cfg.max_image_bytes)
        detections = await run_in_threadpool(
            face_engine.detect_and_embed, pil_img, min_confidence
        )
        faces = [_to_detected_face(det, idx) for idx, det in enumerate(detections)]
        return DetectResponse(face_count=len(faces), faces=faces)

    @app.post("/verify", response_model=VerifyResponse, tags=["face"])
    async def verify_faces(
        image_a: UploadFile = File(...),
        image_b: UploadFile = File(...),
        threshold: float | None = Query(default=None, ge=-1.0, le=1.0),
        enforce_quality: bool = Query(default=False),
    ) -> VerifyResponse:
        img_a = await _decode_upload(image_a, cfg.max_image_bytes)
        img_b = await _decode_upload(image_b, cfg.max_image_bytes)

        try:
            face_a = await run_in_threadpool(
                face_engine.extract_primary_face, img_a, None, enforce_quality
            )
        except NoFaceDetectedError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No face detected in image_a.",
            ) from exc
        except LowQualityFaceError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"image_a failed quality gate: {exc}",
            ) from exc

        try:
            face_b = await run_in_threadpool(
                face_engine.extract_primary_face, img_b, None, enforce_quality
            )
        except NoFaceDetectedError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No face detected in image_b.",
            ) from exc
        except LowQualityFaceError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"image_b failed quality gate: {exc}",
            ) from exc

        active_threshold = cfg.default_threshold if threshold is None else threshold
        similarity = cosine_similarity(face_a.embedding, face_b.embedding)
        distance = cosine_distance(similarity)

        return VerifyResponse(
            is_match=similarity >= active_threshold,
            similarity=round(similarity, 4),
            distance=round(distance, 4),
            threshold=active_threshold,
            face_a=_to_detected_face(face_a, 0),
            face_b=_to_detected_face(face_b, 0),
        )

    @app.post(
        "/gallery/enroll",
        response_model=EnrollResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["gallery"],
    )
    async def enroll_face(
        name: str = Form(..., min_length=1, max_length=120),
        label: str = Form(default="", max_length=240),
        enforce_quality: bool = Query(default=False),
        image: UploadFile = File(...),
    ) -> EnrollResponse:
        pil_img = await _decode_upload(image, cfg.max_image_bytes)
        try:
            face = await run_in_threadpool(
                face_engine.extract_primary_face, pil_img, None, enforce_quality
            )
        except NoFaceDetectedError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No face detected in enrollment image.",
            ) from exc
        except LowQualityFaceError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Enrollment image failed quality gate: {exc}",
            ) from exc

        thumb_bytes = crop_face_thumbnail(pil_img, face.box)
        try:
            record = face_gallery.add(
                name=name,
                label=label,
                embedding=face.embedding,
                thumbnail_bytes=thumb_bytes,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return EnrollResponse(
            entry=_to_gallery_entry(record),
            face=_to_detected_face(face, 0),
        )

    @app.post("/gallery/search", response_model=SearchResponse, tags=["gallery"])
    async def search_gallery(
        image: UploadFile = File(...),
        top_k: int = Query(default=5, ge=1, le=50),
        threshold: float | None = Query(default=None, ge=-1.0, le=1.0),
        enforce_quality: bool = Query(default=False),
    ) -> SearchResponse:
        pil_img = await _decode_upload(image, cfg.max_image_bytes)
        try:
            face = await run_in_threadpool(
                face_engine.extract_primary_face, pil_img, None, enforce_quality
            )
        except NoFaceDetectedError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No face detected in query image.",
            ) from exc
        except LowQualityFaceError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Query image failed quality gate: {exc}",
            ) from exc

        active_threshold = cfg.default_threshold if threshold is None else threshold
        ranked = face_gallery.search(face.embedding, top_k=top_k)

        matches = [
            SearchMatch(
                entry=_to_gallery_entry(record),
                similarity=round(score, 4),
                distance=round(cosine_distance(score), 4),
                is_match=score >= active_threshold,
            )
            for record, score in ranked
        ]

        return SearchResponse(
            query_face=_to_detected_face(face, 0),
            threshold=active_threshold,
            total_gallery_entries=face_gallery.count(),
            matches=matches,
        )

    @app.get("/gallery/entries", response_model=GalleryListResponse, tags=["gallery"])
    def list_gallery_entries(
        search: str | None = Query(default=None),
        limit: int | None = Query(default=None, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> GalleryListResponse:
        total = face_gallery.count(search=search)
        records = face_gallery.list_entries(search=search, limit=limit, offset=offset)
        entries = [_to_gallery_entry(rec) for rec in records]
        return GalleryListResponse(total=total, entries=entries)

    @app.get("/gallery/entries/{entry_id}/thumbnail", tags=["gallery"])
    def get_gallery_thumbnail(entry_id: str) -> FileResponse:
        record = face_gallery.get_entry(entry_id)
        if record is None or record.thumbnail_path is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Thumbnail not found.",
            )
        return FileResponse(record.thumbnail_path, media_type="image/jpeg")

    @app.delete(
        "/gallery/entries/{entry_id}",
        response_model=DeleteResponse,
        tags=["gallery"],
    )
    def delete_gallery_entry(entry_id: str) -> DeleteResponse:
        deleted = face_gallery.delete_entry(entry_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Gallery entry not found.",
            )
        return DeleteResponse(deleted=1)

    @app.delete("/gallery/entries", response_model=DeleteResponse, tags=["gallery"])
    def clear_gallery() -> DeleteResponse:
        count = face_gallery.clear()
        return DeleteResponse(deleted=count)

    return app


app = create_app(warmup_on_startup=True)


def run_server() -> None:
    """CLI entrypoint to start the FastAPI server via uvicorn."""
    import uvicorn

    cfg = get_settings()
    uvicorn.run("face_match.api:app", host=cfg.api_host, port=cfg.api_port, reload=False)
