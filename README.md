# DocuVision

Upload scanned PDFs, get structured JSON back. Built on PaddleOCR + LayoutLMv3.

```
POST /upload  →  { vendor, date, total, line_items, ... }
```

## What it does

1. Rasterises PDF pages with PyMuPDF
2. Runs PaddleOCR for text detection and recognition
3. Passes tokens through LayoutLMv3 to classify them (key, value, header, etc.)
4. Extracts fields using key→value matching, regex, and optionally spaCy NER
5. Logs everything to MLflow

If LayoutLMv3 isn't available or confidence is low, it falls back to heuristic rules. If a field still comes back with low confidence, it can optionally call GPT-4o-mini or Claude Haiku as a last resort.

## Quick start

### Docker (easiest)

```bash
cd docuvision
cp .env.example .env
docker-compose up --build
```

- API: http://localhost:8000
- Swagger docs: http://localhost:8000/docs
- MLflow UI: http://localhost:5000

### Local Python

Requires Python 3.10+ (3.13 works but spaCy wheels aren't available yet, the app handles that gracefully).

```bash
cd docuvision
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
uvicorn app.main:app --reload
```

On first run LayoutLMv3 (~900MB) downloads from HuggingFace. Subsequent runs use the local cache.

## API

### `POST /upload`

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@invoice.pdf"
```

Response:
```json
{
  "success": true,
  "document_id": "3fa85f64-...",
  "result": {
    "vendor":         { "value": "Acme Corp",    "confidence": 0.95 },
    "date":           { "value": "2024-01-15",   "confidence": 0.91 },
    "invoice_number": { "value": "INV-2024-001", "confidence": 0.97 },
    "total":          { "value": "$1250.00",     "confidence": 0.93 },
    "line_items": [...],
    "processing_time_ms": 1240,
    "layout_model_used": "layoutlmv3"
  }
}
```

### `POST /upload/batch` (async)

Upload up to 10 PDFs, get job IDs back immediately. Poll `/jobs/{id}` or stream progress from `/jobs/{id}/stream`.

```bash
curl -X POST http://localhost:8000/upload/batch \
  -F "files=@inv1.pdf" \
  -F "files=@inv2.pdf"
```

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"1.0.0","ocr_ready":true,"layout_ready":true}
```

## Configuration

All settings live in `app/config.py` and can be overridden via environment variables or `.env`.

| Variable | Default | Notes |
|---|---|---|
| `OCR_LANG` | `en` | PaddleOCR language code |
| `OCR_USE_GPU` | `false` | Set true if you have CUDA |
| `PDF_DPI` | `200` | Higher = better quality, slower |
| `PDF_MAX_PAGES` | `20` | Cap to avoid huge PDFs |
| `MLFLOW_TRACKING_URI` | `file:///app/mlruns` | Point to remote MLflow if needed |
| `LLM_FALLBACK_ENABLED` | `false` | Enable GPT/Claude fallback |
| `OPENAI_API_KEY` | - | Required if LLM fallback is on |

## Project structure

```
docuvision/
├── app/
│   ├── main.py              # FastAPI routes
│   ├── ocr.py               # PaddleOCR pipeline
│   ├── layout.py            # LayoutLMv3 + heuristic fallback
│   ├── extractor.py         # field extraction logic
│   ├── normalize.py         # image deskew/binarise
│   ├── table_extractor.py   # Camelot table extraction
│   ├── detectron2_layout.py # Detectron2 adapter (optional)
│   ├── llm_extractor.py     # GPT/Claude fallback
│   ├── language_detector.py # langdetect wrapper
│   ├── schemas.py           # Pydantic models
│   ├── config.py            # settings
│   └── utils.py             # shared helpers
├── training/
│   └── fine_tune_layoutlmv3.py
├── tests/
│   └── test_api.py
├── Dockerfile
├── docker-compose.yml
├── mlflow_config.py
└── requirements.txt
```

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

## Fine-tuning

If you have labelled invoice data, `training/fine_tune_layoutlmv3.py` will fine-tune LayoutLMv3 on your domain. Expects a HuggingFace dataset with `image`, `tokens`, `bboxes`, `ner_tags` columns.

```bash
python training/fine_tune_layoutlmv3.py \
  --dataset path/to/your/dataset \
  --output_dir ./models/layoutlmv3-custom \
  --epochs 30
```

Then update `MODEL_NAME` in `app/layout.py` to point to your trained model.

## Notes

- GPU is optional. CPU-only works fine, just slower (~3-5s per page vs ~0.5s with GPU).
- Camelot needs Ghostscript installed separately. On Windows: https://ghostscript.com/releases/gsdnld.html
- spaCy has no Python 3.13 Windows wheels yet. The app handles the ImportError gracefully.
- LayoutLMv3 weights are ~900MB and download on first run.
