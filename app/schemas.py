"""Pydantic request/response schemas for the NIDS API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: Dict[str, Any] = Field(
        default_factory=dict,
        description="Dictionary of NSL-KDD network connection features.",
    )


class PredictResponse(BaseModel):
    is_attack: bool
    verdict: str
    attack_category: str
    risk_level: str
    binary_confidence: float
    attack_probability: float
    category_probabilities: Dict[str, float]


class BatchSummary(BaseModel):
    total_rows: int
    normal_count: int
    attack_count: int
    attack_rate_pct: float
    category_counts: Dict[str, int]
    ground_truth_accuracy: Optional[float] = None


class BatchPredictResponse(BaseModel):
    summary: BatchSummary
    preview_rows: List[Dict[str, Any]]
    csv_content: str
