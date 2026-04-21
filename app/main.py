"""
main.py - DocuVision FastAPI app

POST /upload  - single PDF -> structured JSON
POST /batch   - legacy sync batch (deprecated, use /upload/batch)
POST /upload/batch - async batch with job tracking
GET  /jobs/{id} - check job status
GET  /jobs/{id}/stream - SSE progress stream
GET  /batch/{id} - check batch status
GET  /health  - liveness check
"""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional
from asyncio import Queue

import aiofiles
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, StreamingResponse
from loguru import logger

from app.config import settings
from app.extractor import extract_entities
from app.layout import analyse_layout
from app.mlflow_config import log_run
from app.ocr import run_ocr_pipeline as run_ocr, pdf_to_images
from app.schemas import (
    BatchUploadResponse,
    ExtractionResult,
    HealthResponse,
    Job,
    JobStatus,
    JobResponse,
    BatchResponse,
    ProgressEvent,
    UploadResponse,
    LegacyBatchUploadResponse,
)

APP_VERSION = "1.0.0"
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_CONTENT_TYPES = {"application/pdf", "application/octet-stream"}
MAX_FILE_SIZE_MB = settings.max_upload_mb

job_registry: Dict[str, Job] = {}
batch_registry: Dict[str, List[str]] = {}
job_queues: Dict[str, Queue] = {}
processing_semaphore = asyncio.Semaphore(settings.max_concurrent_jobs)

app = FastAPI(
    title="DocuVision API",
    description="Upload scanned PDFs and extract structured JSON using PaddleOCR + LayoutLMv3.",
    version=APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_upload(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"only PDF files accepted, got: {file.content_type}",
        )
    data = await file.read()
    size_mb = len(data) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"file too large: {size_mb:.1f} MB (max {MAX_FILE_SIZE_MB} MB)",
        )
    return data


def _sync_pipeline(pdf_bytes: bytes, filename: str, progress_callback=None) -> ExtractionResult:
    """the actual processing - runs in a thread pool to avoid blocking the event loop"""
    doc_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    ocr_result = run_ocr(pdf_bytes, progress_callback=progress_callback) if progress_callback else run_ocr(pdf_bytes)

    try:
        page_images = pdf_to_images(pdf_bytes)
    except Exception:
        page_images = None

    layout_result = analyse_layout(ocr_result, page_images, progress_callback=progress_callback)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    result = extract_entities(
        layout_result=layout_result,
        full_text=ocr_result.full_text,
        document_id=doc_id,
        filename=filename,
        page_count=ocr_result.page_count,
        processing_time_ms=elapsed_ms,
        ocr_confidence=ocr_result.mean_confidence,
        progress_callback=progress_callback,
    )

    result.pipeline_metadata["detected_language"] = getattr(ocr_result, "detected_language", None)

    # camelot table extraction - better than our heuristic for structured PDFs
    try:
        from app.table_extractor import extract_tables_with_camelot
        robust_items = extract_tables_with_camelot(pdf_bytes)
        if robust_items:
            result.line_items = robust_items
            result.warnings.append("used Camelot for table extraction")
    except Exception:
        pass

    # detectron2 layout pass if available
    try:
        from app.detectron2_layout import document_segmenter
        if page_images:
            blocks = document_segmenter.analyze_blocks(page_images[0])
            if blocks:
                result.warnings.append("ran Detectron2 visual segmentation")
    except Exception:
        pass

    try:
        log_run(result)
    except Exception as e:
        logger.warning("MLflow logging failed: %s", e)

    logger.info("processed '%s' in %.1f ms | doc_id=%s | model=%s", filename, elapsed_ms, doc_id, layout_result.model_used)
    return result


async def _process_pdf(pdf_bytes: bytes, filename: str) -> ExtractionResult:
    import concurrent.futures
    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        result = await loop.run_in_executor(pool, _sync_pipeline, pdf_bytes, filename)
    return result


async def _process_job_background(job_id: str, pdf_bytes: bytes, filename: str):
    async with processing_semaphore:
        loop = asyncio.get_event_loop()

        def progress_callback(stage: str, page=None, total_pages=None):
            if job_id in job_queues:
                asyncio.run_coroutine_threadsafe(
                    job_queues[job_id].put(ProgressEvent(status=JobStatus.PROCESSING, stage=stage, page=page, total_pages=total_pages)),
                    loop,
                )

        try:
            job_registry[job_id].status = JobStatus.PROCESSING
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                result = await loop.run_in_executor(pool, _sync_pipeline, pdf_bytes, filename, progress_callback)
            job_registry[job_id].status = JobStatus.DONE
            job_registry[job_id].result = result
            if job_id in job_queues:
                await job_queues[job_id].put(ProgressEvent(status=JobStatus.DONE, result=result))
        except Exception as e:
            logger.exception("job %s failed: %s", job_id, e)
            job_registry[job_id].status = JobStatus.FAILED
            job_registry[job_id].error = str(e)
            if job_id in job_queues:
                await job_queues[job_id].put(ProgressEvent(status=JobStatus.FAILED, error=str(e)))
        finally:
            if job_id in job_queues:
                await job_queues[job_id].put(None)  # sentinel to close the stream


@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def serve_ui():
    index_path = Path(__file__).parent / "templates" / "index.html"
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>DocuVision</h1><p>Frontend not found. Try <a href='/docs'>/docs</a></p>"


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    ocr_ready = True
    layout_ready = True
    try:
        import paddleocr  # noqa
    except ImportError:
        ocr_ready = False
    try:
        import transformers  # noqa
    except ImportError:
        layout_ready = False

    return HealthResponse(status="ok", version=APP_VERSION, ocr_ready=ocr_ready, layout_ready=layout_ready)


@app.post("/upload", response_model=UploadResponse, tags=["Extraction"])
async def upload_single(file: UploadFile = File(...)) -> UploadResponse:
    """upload a PDF, get back structured JSON"""
    pdf_bytes = await _read_upload(file)
    filename = file.filename or "upload.pdf"

    try:
        result = await _process_pdf(pdf_bytes, filename)
    except Exception as exc:
        logger.exception("processing failed for '%s': %s", filename, exc)
        raise HTTPException(status_code=500, detail=f"processing failed: {exc}")

    return UploadResponse(success=True, document_id=result.document_id, result=result)


@app.post(
    "/batch",
    response_model=LegacyBatchUploadResponse,
    tags=["Extraction"],
    deprecated=True,
)
async def upload_batch(files: List[UploadFile] = File(...)) -> LegacyBatchUploadResponse:
    """legacy sync batch - use /upload/batch instead"""
    if len(files) > 20:
        raise HTTPException(status_code=422, detail="max 20 files per batch")

    results: List[ExtractionResult] = []
    errors: dict[str, str] = {}

    for file in files:
        try:
            pdf_bytes = await _read_upload(file)
            result = await _process_pdf(pdf_bytes, file.filename or "upload.pdf")
            results.append(result)
        except HTTPException as e:
            errors[file.filename or "unknown"] = e.detail
        except Exception as e:
            logger.exception("batch item failed: %s", e)
            errors[file.filename or "unknown"] = str(e)

    return LegacyBatchUploadResponse(
        success=len(errors) == 0,
        total=len(files),
        processed=len(results),
        failed=len(errors),
        results=results,
        errors=errors,
    )


@app.post("/upload/batch", response_model=BatchUploadResponse, status_code=202, tags=["Async Processing"])
async def upload_batch_async(files: List[UploadFile] = File(...)) -> BatchUploadResponse:
    """async batch - returns job IDs immediately, processes in background"""
    if len(files) > settings.max_batch_size:
        raise HTTPException(status_code=422, detail=f"max {settings.max_batch_size} files per batch")

    batch_id = str(uuid.uuid4())
    batch_jobs = []

    for file in files:
        try:
            pdf_bytes = await _read_upload(file)
            job_id = str(uuid.uuid4())
            filename = file.filename or "upload.pdf"

            job = Job(job_id=job_id, filename=filename, status=JobStatus.QUEUED, created_at=time.time())
            job_registry[job_id] = job
            job_queues[job_id] = Queue()
            batch_jobs.append(job)

            asyncio.create_task(_process_job_background(job_id, pdf_bytes, filename))
        except HTTPException as e:
            logger.warning("batch upload rejected for %s: %s", file.filename, e.detail)
        except Exception as e:
            logger.exception("batch upload failed for %s: %s", file.filename, e)

    batch_registry[batch_id] = [j.job_id for j in batch_jobs]
    return BatchUploadResponse(batch_id=batch_id, jobs=batch_jobs)


@app.get("/jobs/{job_id}", response_model=JobResponse, tags=["Async"])
async def get_job(job_id: str):
    if job_id not in job_registry:
        raise HTTPException(404, "job not found")
    return job_registry[job_id]


@app.get("/jobs/{job_id}/stream", tags=["Async"])
async def stream_job_progress(job_id: str):
    if job_id not in job_registry or job_id not in job_queues:
        raise HTTPException(404, "job not found")

    async def event_generator():
        queue = job_queues[job_id]
        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {event.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/batch/{batch_id}", response_model=BatchResponse, tags=["Async"])
async def get_batch(batch_id: str):
    if batch_id not in batch_registry:
        raise HTTPException(404, "batch not found")

    job_ids = batch_registry[batch_id]
    jobs = [job_registry[jid] for jid in job_ids if jid in job_registry]

    return BatchResponse(
        batch_id=batch_id,
        total=len(job_ids),
        done=sum(1 for j in jobs if j.status == JobStatus.DONE),
        failed=sum(1 for j in jobs if j.status == JobStatus.FAILED),
        jobs=jobs,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
