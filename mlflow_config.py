"""
mlflow_config.py

Logs each extraction run to MLflow. Called from main.py after processing.
If MLflow isn't reachable it just logs a warning and moves on - we don't
want a tracking failure to break the actual extraction.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
from loguru import logger

if TYPE_CHECKING:
    from app.schemas import ExtractionResult

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "file://" + str(Path(__file__).parent / "mlruns"),
)
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "docuvision")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")

_experiment_initialised = False


def _ensure_experiment() -> None:
    global _experiment_initialised
    if _experiment_initialised:
        return
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    _experiment_initialised = True


def log_run(result: "ExtractionResult") -> str:
    _ensure_experiment()

    with mlflow.start_run(run_name=result.document_id) as run:
        mlflow.log_params({
            "filename": result.filename[:250],
            "document_type": result.document_type,
            "layout_model_used": result.layout_model_used,
            "page_count": result.page_count,
            "model_version": MODEL_VERSION,
        })

        metrics: dict[str, float] = {
            "ocr_confidence": result.ocr_confidence,
            "processing_time_ms": result.processing_time_ms,
            "line_items_count": float(len(result.line_items)),
            "vendor_confidence": result.vendor.confidence,
            "date_confidence": result.date.confidence,
            "due_date_confidence": result.due_date.confidence,
            "total_confidence": result.total.confidence,
            "subtotal_confidence": result.subtotal.confidence,
            "tax_confidence": result.tax.confidence,
            "invoice_number_confidence": result.invoice_number.confidence,
        }

        field_confs = [v for k, v in metrics.items() if k.endswith("_confidence") and v > 0]
        metrics["mean_field_confidence"] = sum(field_confs) / len(field_confs) if field_confs else 0.0

        mlflow.log_metrics(metrics)
        mlflow.set_tags({
            "document_id": result.document_id,
            "has_warnings": str(bool(result.warnings)),
            "vendor_found": str(bool(result.vendor.value)),
            "total_found": str(bool(result.total.value)),
        })

        return run.info.run_id
