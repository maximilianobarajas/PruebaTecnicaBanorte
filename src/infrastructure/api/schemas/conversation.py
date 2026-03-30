from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None)
    message: str = Field(..., min_length=1, max_length=2000)
    dataset_path: str = Field(default="standardized_output.csv")


class QueryExecutedSchema(BaseModel):
    tool_name: str
    parameters: dict
    row_count: int
    columns: list[str]
    data: list[dict]


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    queries_executed: list[QueryExecutedSchema]
    is_out_of_scope: bool


class DeleteSessionResponse(BaseModel):
    session_id: str
    deleted: bool


class ReloadDatasetRequest(BaseModel):
    path: str = Field(default="standardized_output.csv")


class ReloadDatasetResponse(BaseModel):
    path: str
    rows_loaded: int
