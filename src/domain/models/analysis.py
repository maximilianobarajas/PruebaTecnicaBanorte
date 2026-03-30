from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolCall:
    tool_id: str
    tool_name: str
    arguments: dict


@dataclass(frozen=True)
class LLMToolResponse:
    content: str | None
    tool_calls: list[ToolCall]

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


@dataclass(frozen=True)
class QueryResult:
    tool_name: str
    parameters: dict
    data: list[dict]
    row_count: int
    columns: list[str]


@dataclass(frozen=True)
class AnalysisResponse:
    session_id: str
    answer: str
    queries_executed: list[QueryResult]
    is_out_of_scope: bool = False

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "answer": self.answer,
            "queries_executed": [
                {
                    "tool_name": q.tool_name,
                    "parameters": q.parameters,
                    "row_count": q.row_count,
                    "columns": q.columns,
                    "data": q.data,
                }
                for q in self.queries_executed
            ],
            "is_out_of_scope": self.is_out_of_scope,
        }


@dataclass
class QualityReport:
    sample_size: int
    avg_confidence: float
    low_confidence_count: int
    low_confidence_threshold: float
    category_distribution: dict[str, int]
    confidence_p25: float
    confidence_p50: float
    confidence_p75: float
    llm_quality_scores: list[float] = field(default_factory=list)
    avg_llm_quality_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "sample_size": self.sample_size,
            "avg_confidence": round(self.avg_confidence, 4),
            "low_confidence_count": self.low_confidence_count,
            "low_confidence_threshold": self.low_confidence_threshold,
            "pct_low_confidence": round(
                self.low_confidence_count / self.sample_size * 100, 2
            ) if self.sample_size > 0 else 0,
            "category_distribution": self.category_distribution,
            "confidence_percentiles": {
                "p25": round(self.confidence_p25, 4),
                "p50": round(self.confidence_p50, 4),
                "p75": round(self.confidence_p75, 4),
            },
            "avg_llm_quality_score": round(self.avg_llm_quality_score, 4),
        }
