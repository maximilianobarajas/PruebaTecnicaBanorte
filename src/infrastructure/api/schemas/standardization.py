from pydantic import BaseModel, Field


class StandardizeRequest(BaseModel):
    input_path: str = Field(default="Dataset_GenAI_reto1.csv")
    output_path: str = Field(default="standardized_output.csv")
    batch_size: int = Field(default=10, ge=1, le=50)
    concurrency: int = Field(default=5, ge=1, le=20)


class StandardizeResponse(BaseModel):
    total: int
    processed: int
    cached: int
    failed: int
    failed_ids: list[str]
    output_path: str


class QualityRequest(BaseModel):
    output_path: str = Field(default="standardized_output.csv")
    sample_size: int = Field(default=30, ge=5, le=200)


class ConfidencePercentiles(BaseModel):
    p25: float
    p50: float
    p75: float


class QualityResponse(BaseModel):
    sample_size: int
    avg_confidence: float
    low_confidence_count: int
    low_confidence_threshold: float
    pct_low_confidence: float
    category_distribution: dict[str, int]
    confidence_percentiles: ConfidencePercentiles
    avg_llm_quality_score: float
