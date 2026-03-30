import asyncio
from datetime import datetime
from pathlib import Path
import pandas as pd
import structlog

from src.domain.models.analysis import QueryResult
from src.domain.errors import DatasetNotFoundError, DatasetColumnError, DatasetToolError

logger = structlog.get_logger(__name__)

OPERATOR_MAP = {
    "eq": lambda col, val: col == val,
    "ne": lambda col, val: col != val,
    "gt": lambda col, val: col > val,
    "lt": lambda col, val: col < val,
    "gte": lambda col, val: col >= val,
    "lte": lambda col, val: col <= val,
    "contains": lambda col, val: col.str.contains(str(val), case=False, na=False),
    "in": lambda col, val: col.isin(val if isinstance(val, list) else [val]),
}

ALLOWED_FILTER_COLUMNS = frozenset({
    "canal", "pais", "categoria", "merchant_estandarizado", "monto", "confidence",
})

TIME_GROUP_UNITS = frozenset({"month", "week", "day"})


class PandasQueryEngine:
    def __init__(self) -> None:
        self._df: pd.DataFrame | None = None
        self._loaded_path: str | None = None

    def is_loaded(self) -> bool:
        return self._df is not None

    def get_schema(self) -> dict:
        if self._df is None:
            return {}
        return {
            col: str(dtype)
            for col, dtype in self._df.dtypes.items()
        }

    async def reload(self, path: str) -> int:
        file_path = Path(path)
        if not file_path.exists():
            raise DatasetNotFoundError(f"Dataset not found: {path}")

        def _load() -> pd.DataFrame:
            df = pd.read_csv(path, parse_dates=["fecha"])
            if "confidence" in df.columns:
                df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
            if "monto" in df.columns:
                df["monto"] = pd.to_numeric(df["monto"], errors="coerce").fillna(0.0)
            if "canal" in df.columns:
                df["canal"] = df["canal"].str.upper().str.strip()
            if "pais" in df.columns:
                df["pais"] = df["pais"].str.upper().str.strip()
            required = {"merchant_estandarizado", "categoria", "confidence", "monto", "canal", "pais"}
            missing = required - set(df.columns)
            if missing:
                raise DatasetNotFoundError(
                    f"Dataset is missing required columns: {missing}. "
                    "Load the standardized output, not the raw input.",
                    context={"missing_columns": list(missing), "path": path},
                )
            return df

        self._df = await asyncio.to_thread(_load)
        self._loaded_path = path
        count = len(self._df)
        logger.info("dataset_loaded", path=path, rows=count)
        return count

    async def execute_tool(self, tool_name: str, parameters: dict) -> QueryResult:
        if self._df is None:
            raise DatasetNotFoundError("Dataset not loaded. Run standardization first.")

        handler = getattr(self, f"_tool_{tool_name}", None)
        if handler is None:
            raise DatasetToolError(
                f"Unknown tool: {tool_name}",
                context={"tool_name": tool_name},
            )

        try:
            data, columns = await asyncio.to_thread(handler, parameters)
            return QueryResult(
                tool_name=tool_name,
                parameters=parameters,
                data=data,
                row_count=len(data),
                columns=columns,
            )
        except (DatasetColumnError, DatasetToolError):
            raise
        except Exception as exc:
            raise DatasetToolError(
                f"Tool execution failed: {exc}",
                context={"tool_name": tool_name, "parameters": parameters},
            )

    def _tool_aggregate_by_column(self, params: dict) -> tuple[list[dict], list[str]]:
        group_col = params["group_column"]
        agg_col = params["agg_column"]
        agg_func = params["agg_func"]

        self._assert_column(group_col)
        self._assert_column(agg_col)

        if agg_func == "count":
            result = self._df.groupby(group_col)[agg_col].count().reset_index()
        else:
            result = self._df.groupby(group_col)[agg_col].agg(agg_func).reset_index()

        result.columns = [group_col, f"{agg_func}_{agg_col}"]
        result = result.sort_values(f"{agg_func}_{agg_col}", ascending=False)
        result[f"{agg_func}_{agg_col}"] = result[f"{agg_func}_{agg_col}"].round(4)
        return result.to_dict(orient="records"), list(result.columns)

    def _tool_filter_transactions(self, params: dict) -> tuple[list[dict], list[str]]:
        filters = params["filters"]
        limit = params.get("limit", 50)
        df = self._df.copy()

        for f in filters:
            col = f["column"]
            op = f["operator"]
            val = f["value"]

            if col not in ALLOWED_FILTER_COLUMNS:
                raise DatasetColumnError(
                    f"Column '{col}' is not filterable",
                    context={"column": col, "allowed": list(ALLOWED_FILTER_COLUMNS)},
                )

            if op not in OPERATOR_MAP:
                raise DatasetToolError(
                    f"Operator '{op}' is not supported",
                    context={"operator": op, "allowed": list(OPERATOR_MAP.keys())},
                )

            mask = OPERATOR_MAP[op](df[col], val)
            df = df[mask]

        display_cols = [
            "id_transaccion", "descripcion_original", "monto", "canal", "pais", "fecha",
            "merchant_estandarizado", "categoria", "confidence",
        ]
        df = df[display_cols].head(limit)
        df["fecha"] = df["fecha"].dt.isoformat() if hasattr(df["fecha"], "dt") else df["fecha"].astype(str)
        return df.to_dict(orient="records"), display_cols

    def _tool_get_top_n_entities(self, params: dict) -> tuple[list[dict], list[str]]:
        entity_col = params["entity_column"]
        n = params["n"]
        rank_col = params["rank_by_column"]
        rank_func = params["rank_by_func"]
        ascending = params.get("ascending", False)

        self._assert_column(entity_col)

        if rank_func == "count":
            result = self._df.groupby(entity_col)[rank_col].count()
        else:
            result = self._df.groupby(entity_col)[rank_col].agg(rank_func)

        result = result.reset_index()
        metric_col = f"{rank_func}_{rank_col}"
        result.columns = [entity_col, metric_col]
        result = result.sort_values(metric_col, ascending=ascending).head(n)
        result[metric_col] = result[metric_col].round(4)
        return result.to_dict(orient="records"), list(result.columns)

    def _tool_get_column_distribution(self, params: dict) -> tuple[list[dict], list[str]]:
        column = params["column"]
        normalize = params.get("normalize", False)
        self._assert_column(column)
        counts = self._df[column].value_counts(normalize=normalize, dropna=False)
        records = [
            {column: str(k), "value": round(v * 100, 2) if normalize else int(v)}
            for k, v in counts.items()
        ]
        return records, [column, "value"]

    def _tool_get_summary_statistics(self, params: dict) -> tuple[list[dict], list[str]]:
        df = self._df
        total = len(df)
        stats = {
            "total_transactions": total,
            "total_amount": round(df["monto"].sum(), 2),
            "avg_amount": round(df["monto"].mean(), 2),
            "max_amount": round(df["monto"].max(), 2),
            "min_amount": round(df["monto"].min(), 2),
            "avg_confidence": round(df["confidence"].mean(), 4),
            "low_confidence_count": int((df["confidence"] < 0.7).sum()),
            "unique_merchants": int(df["merchant_estandarizado"].nunique()),
            "unique_categories": int(df["categoria"].nunique()),
            "date_range_start": str(df["fecha"].min()),
            "date_range_end": str(df["fecha"].max()),
            "countries": df["pais"].unique().tolist(),
            "channels": df["canal"].unique().tolist(),
        }
        return [stats], list(stats.keys())

    def _tool_analyze_by_time_period(self, params: dict) -> tuple[list[dict], list[str]]:
        start_date = params["start_date"]
        end_date = params["end_date"]
        group_by = params["group_by"]
        agg_col = params["agg_column"]
        agg_func = params["agg_func"]

        try:
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date)
        except Exception as exc:
            raise DatasetToolError(f"Invalid date format: {exc}")

        df = self._df[(self._df["fecha"] >= start) & (self._df["fecha"] <= end)].copy()

        if df.empty:
            return [], [group_by, f"{agg_func}_{agg_col}"]

        if group_by in TIME_GROUP_UNITS:
            freq_map = {"month": "ME", "week": "W", "day": "D"}
            df = df.set_index("fecha")
            if agg_func == "count":
                result = df[agg_col].resample(freq_map[group_by]).count().reset_index()
            else:
                result = df[agg_col].resample(freq_map[group_by]).agg(agg_func).reset_index()
            result.columns = [group_by, f"{agg_func}_{agg_col}"]
            result[group_by] = result[group_by].astype(str)
        else:
            self._assert_column(group_by)
            if agg_func == "count":
                result = df.groupby(group_by)[agg_col].count().reset_index()
            else:
                result = df.groupby(group_by)[agg_col].agg(agg_func).reset_index()
            result.columns = [group_by, f"{agg_func}_{agg_col}"]

        result[f"{agg_func}_{agg_col}"] = result[f"{agg_func}_{agg_col}"].round(4)
        return result.to_dict(orient="records"), list(result.columns)

    def _tool_get_low_confidence_transactions(self, params: dict) -> tuple[list[dict], list[str]]:
        threshold = params["threshold"]
        limit = params.get("limit", 50)

        if not (0.0 <= threshold <= 1.0):
            raise DatasetToolError(
                f"Threshold must be between 0.0 and 1.0, got {threshold}"
            )

        df = self._df[self._df["confidence"] < threshold].copy()
        df = df.sort_values("confidence", ascending=True).head(limit)
        display_cols = [
            "id_transaccion", "descripcion_original", "merchant_estandarizado",
            "categoria", "confidence", "explicacion_corta",
        ]
        df = df[display_cols]
        return df.to_dict(orient="records"), display_cols

    def _assert_column(self, column: str) -> None:
        if column not in self._df.columns:
            raise DatasetColumnError(
                f"Column '{column}' does not exist in dataset",
                context={"column": column, "available": list(self._df.columns)},
            )
