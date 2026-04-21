from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from enum import Enum


class DocumentType(str, Enum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    PURCHASE_ORDER = "purchase_order"
    CONTRACT = "contract"
    UNKNOWN = "unknown"


class ExtractionStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    FALLBACK_USED = "fallback_used"


class ExtractedField(BaseModel):
    value: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source: Optional[str] = None
    bounding_box: Optional[List[float]] = None

    @validator("confidence", pre=True, always=True)
    def round_confidence(cls, v):
        return round(float(v), 4)


class LineItem(BaseModel):
    description: Optional[ExtractedField] = None
    quantity: Optional[ExtractedField] = None
    unit_price: Optional[ExtractedField] = None
    total: Optional[ExtractedField] = None


class AddressField(BaseModel):
    raw: Optional[ExtractedField] = None
    street: Optional[ExtractedField] = None
    city: Optional[ExtractedField] = None
    state: Optional[ExtractedField] = None
    zip: Optional[ExtractedField] = None
    country: Optional[ExtractedField] = None


class TaxField(BaseModel):
    label: Optional[ExtractedField] = None
    rate: Optional[ExtractedField] = None
    amount: Optional[ExtractedField] = None


class PaymentTerms(BaseModel):
    due_date: Optional[ExtractedField] = None
    payment_method: Optional[ExtractedField] = None
    bank_account: Optional[ExtractedField] = None
    terms: Optional[ExtractedField] = None


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


class ExtractionResult(BaseModel):
    document_id: str
    filename: str
    document_type: DocumentType = DocumentType.UNKNOWN
    page_count: int = 0
    vendor: ExtractedField = Field(default_factory=ExtractedField)
    date: ExtractedField = Field(default_factory=ExtractedField)
    due_date: ExtractedField = Field(default_factory=ExtractedField)
    invoice_number: ExtractedField = Field(default_factory=ExtractedField)
    subtotal: ExtractedField = Field(default_factory=ExtractedField)
    tax: ExtractedField = Field(default_factory=ExtractedField)
    total: ExtractedField = Field(default_factory=ExtractedField)
    currency: ExtractedField = Field(default_factory=ExtractedField)
    line_items: List[LineItem] = Field(default_factory=list)
    ocr_confidence: float = 0.0
    layout_model_used: str = "heuristic"
    processing_time_ms: float = 0.0
    raw_text: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    pipeline_metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        use_enum_values = True


class UploadResponse(BaseModel):
    success: bool
    document_id: str
    result: ExtractionResult


class LegacyBatchUploadResponse(BaseModel):
    success: bool
    total: int
    processed: int
    failed: int
    results: List[ExtractionResult]
    errors: Dict[str, str] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    ocr_ready: bool = False
    layout_ready: bool = False


class Job(BaseModel):
    job_id: str
    filename: str
    status: JobStatus
    created_at: float
    result: Optional[ExtractionResult] = None
    error: Optional[str] = None


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    result: Optional[ExtractionResult] = None
    error: Optional[str] = None


class BatchUploadResponse(BaseModel):
    batch_id: str
    jobs: List[Job]


class BatchResponse(BaseModel):
    batch_id: str
    total: int
    done: int
    failed: int
    jobs: List[Job]


class ProgressEvent(BaseModel):
    status: JobStatus
    stage: Optional[str] = None
    page: Optional[int] = None
    total_pages: Optional[int] = None
    result: Optional[ExtractionResult] = None
    error: Optional[str] = None

    def model_dump_json(self) -> str:
        import json
        return json.dumps(self.dict(), default=str)


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: int
