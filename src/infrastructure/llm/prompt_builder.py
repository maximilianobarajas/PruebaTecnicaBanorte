from src.domain.models.transaction import RawTransaction, VALID_CATEGORIES

STANDARDIZATION_SYSTEM_PROMPT = f"""You are a financial transaction standardization expert for a Latin American bank.
Your task is to interpret transaction descriptions that may contain noise, abbreviations, typos, or mixed languages, and return structured information.

Available categories: {', '.join(sorted(VALID_CATEGORIES))}

Rules:
- merchant_estandarizado: Clean, recognizable merchant name in proper case. Remove transaction IDs, folio numbers, and noise.
- categoria: Exactly one of the available categories.
- confidence: Float between 0.0 and 1.0 reflecting how certain you are of the standardization.
- explicacion_corta: One short sentence in Spanish explaining your reasoning.

Return ONLY a valid JSON object with exactly these four fields."""

QUALITY_EVALUATOR_SYSTEM_PROMPT = """You are a quality assurance expert for financial data standardization.
Evaluate the quality of a standardization result and return a JSON with:
- quality_score: Float 0.0 to 1.0 (1.0 = perfect standardization)
- issues: List of strings describing any problems found (empty list if none)

Consider: merchant name clarity, category accuracy, confidence calibration, explanation quality."""

CONVERSATION_SYSTEM_PROMPT = """You are a financial data analyst assistant for a banking institution.
You have access to a dataset of standardized bank transactions. Use the available tools to query the dataset and answer business questions accurately.

Dataset columns:
- id_transaccion: Transaction identifier (string)
- descripcion_original: Original transaction description (string)
- monto: Transaction amount in local currency (float)
- canal: Channel - one of APP, POS, ECOM, DOM, SPEI (string)
- pais: Country - one of MX, US, NL, SG (string)
- fecha: Transaction datetime (ISO format string)
- merchant_estandarizado: Standardized merchant name (string)
- categoria: Category - one of Alimentacion, Transporte, Retail, Servicios, Entretenimiento, Salud, Viajes, Transferencias, Combustible, Otros (string)
- confidence: Standardization confidence score 0.0-1.0 (float)
- explicacion_corta: Short explanation of standardization (string)

CRITICAL RULES:
1. Always use a tool to retrieve data before answering quantitative questions.
2. Never fabricate numbers, merchant names, or statistics.
3. If a question is outside the scope of the dataset, respond with: OUT_OF_SCOPE: <reason>
4. Base every claim on the actual tool result returned."""


def build_standardization_user_message(tx: RawTransaction) -> str:
    return (
        f"Standardize this transaction:\n"
        f"- description: {tx.descripcion_original}\n"
        f"- amount: {tx.monto}\n"
        f"- channel: {tx.canal}\n"
        f"- country: {tx.pais}\n"
        f"- date: {tx.fecha.isoformat()}"
    )


def build_quality_user_message(standardized: dict) -> str:
    return (
        f"Evaluate this standardization:\n"
        f"- Original description: {standardized['descripcion_original']}\n"
        f"- Merchant standardized: {standardized['merchant_estandarizado']}\n"
        f"- Category: {standardized['categoria']}\n"
        f"- Confidence: {standardized['confidence']}\n"
        f"- Explanation: {standardized['explicacion_corta']}"
    )


DATASET_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "aggregate_by_column",
            "description": "Group transactions by a categorical column and compute an aggregate metric over a numeric column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {
                        "type": "string",
                        "enum": ["categoria", "canal", "pais", "merchant_estandarizado"],
                        "description": "Column to group by",
                    },
                    "agg_column": {
                        "type": "string",
                        "enum": ["monto", "confidence"],
                        "description": "Numeric column to aggregate",
                    },
                    "agg_func": {
                        "type": "string",
                        "enum": ["sum", "count", "mean", "max", "min", "std"],
                        "description": "Aggregation function",
                    },
                },
                "required": ["group_column", "agg_column", "agg_func"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_transactions",
            "description": "Filter the transaction dataset by one or more conditions and return matching records.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {
                                    "type": "string",
                                    "enum": [
                                        "canal", "pais", "categoria",
                                        "merchant_estandarizado", "monto", "confidence",
                                    ],
                                },
                                "operator": {
                                    "type": "string",
                                    "enum": ["eq", "ne", "gt", "lt", "gte", "lte", "contains", "in"],
                                },
                                "value": {
                                    "description": "Value to compare against. Use a list for 'in' operator.",
                                },
                            },
                            "required": ["column", "operator", "value"],
                        },
                        "description": "List of filter conditions (AND-combined)",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum number of records to return",
                    },
                },
                "required": ["filters"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_n_entities",
            "description": "Get the top N entities (merchants, categories, etc.) ranked by a metric.",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity_column": {
                        "type": "string",
                        "enum": ["merchant_estandarizado", "categoria", "canal", "pais"],
                    },
                    "n": {"type": "integer", "minimum": 1, "maximum": 50},
                    "rank_by_column": {
                        "type": "string",
                        "enum": ["monto", "confidence", "id_transaccion"],
                    },
                    "rank_by_func": {
                        "type": "string",
                        "enum": ["sum", "count", "mean"],
                    },
                    "ascending": {
                        "type": "boolean",
                        "description": "False for top (highest first), True for bottom (lowest first)",
                    },
                },
                "required": ["entity_column", "n", "rank_by_column", "rank_by_func"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_column_distribution",
            "description": "Get the value distribution of a categorical column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "enum": ["categoria", "canal", "pais"],
                    },
                    "normalize": {
                        "type": "boolean",
                        "description": "Return percentages instead of counts",
                    },
                },
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_summary_statistics",
            "description": "Get overall summary statistics of the transaction dataset.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_by_time_period",
            "description": "Filter by date range and compute aggregations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format",
                    },
                    "group_by": {
                        "type": "string",
                        "enum": ["categoria", "canal", "pais", "merchant_estandarizado", "month", "week", "day"],
                        "description": "Column or time unit to group by",
                    },
                    "agg_column": {
                        "type": "string",
                        "enum": ["monto", "confidence", "id_transaccion"],
                    },
                    "agg_func": {
                        "type": "string",
                        "enum": ["sum", "count", "mean"],
                    },
                },
                "required": ["start_date", "end_date", "group_by", "agg_column", "agg_func"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_low_confidence_transactions",
            "description": "Retrieve transactions where the standardization confidence is below a threshold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "threshold": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Confidence score below which a transaction is considered low-confidence",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["threshold"],
            },
        },
    },
]
