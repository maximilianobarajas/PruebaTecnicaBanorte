import asyncio
import csv
from datetime import datetime
from pathlib import Path
import structlog

from src.domain.models.transaction import RawTransaction, StandardizedTransaction
from src.domain.errors import RepositoryError, DatasetNotFoundError

logger = structlog.get_logger(__name__)

STANDARDIZED_FIELDNAMES = [
    "id_transaccion", "descripcion_original", "monto", "canal", "pais", "fecha",
    "merchant_estandarizado", "categoria", "confidence", "explicacion_corta",
]


class CSVTransactionRepository:
    async def load_raw(self, path: str) -> list[RawTransaction]:
        file_path = Path(path)
        if not file_path.exists():
            raise DatasetNotFoundError(
                f"Input dataset not found: {path}",
                context={"path": path},
            )

        def _read() -> list[RawTransaction]:
            transactions = []
            with file_path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader, start=2):
                    try:
                        transactions.append(
                            RawTransaction(
                                id_transaccion=row["id_transaccion"].strip(),
                                descripcion_original=row["descripcion_original"].strip(),
                                monto=float(row["monto"]),
                                canal=row["canal"].strip().upper(),
                                pais=row["pais"].strip().upper(),
                                fecha=datetime.fromisoformat(row["fecha"].strip()),
                            )
                        )
                    except (KeyError, ValueError) as exc:
                        logger.warning(
                            "csv_row_parse_error",
                            row_number=i,
                            error=str(exc),
                            row=dict(row),
                        )
                        raise RepositoryError(
                            f"Failed to parse row {i}: {exc}",
                            context={"row": i, "data": dict(row)},
                        )
            return transactions

        try:
            return await asyncio.to_thread(_read)
        except RepositoryError:
            raise
        except Exception as exc:
            raise RepositoryError(f"Failed to read CSV: {exc}", context={"path": path})

    async def save_standardized(
        self,
        transactions: list[StandardizedTransaction],
        path: str,
    ) -> int:
        def _write() -> int:
            output_path = Path(path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=STANDARDIZED_FIELDNAMES)
                writer.writeheader()
                for tx in transactions:
                    writer.writerow(tx.to_dict())
            return len(transactions)

        try:
            count = await asyncio.to_thread(_write)
            logger.info("csv_saved", path=path, count=count)
            return count
        except Exception as exc:
            raise RepositoryError(f"Failed to write CSV: {exc}", context={"path": path})

    async def load_standardized(self, path: str) -> list[StandardizedTransaction]:
        file_path = Path(path)
        if not file_path.exists():
            raise DatasetNotFoundError(
                f"Standardized dataset not found: {path}. Run /standardize first.",
                context={"path": path},
            )

        def _read() -> list[StandardizedTransaction]:
            transactions = []
            with file_path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader, start=2):
                    try:
                        transactions.append(
                            StandardizedTransaction(
                                id_transaccion=row["id_transaccion"].strip(),
                                descripcion_original=row["descripcion_original"].strip(),
                                monto=float(row["monto"]),
                                canal=row["canal"].strip().upper(),
                                pais=row["pais"].strip().upper(),
                                fecha=datetime.fromisoformat(row["fecha"].strip()),
                                merchant_estandarizado=row["merchant_estandarizado"].strip(),
                                categoria=row["categoria"].strip(),
                                confidence=float(row["confidence"]),
                                explicacion_corta=row["explicacion_corta"].strip(),
                            )
                        )
                    except (KeyError, ValueError) as exc:
                        logger.warning(
                            "standardized_csv_row_parse_error",
                            row_number=i,
                            error=str(exc),
                        )
            return transactions

        try:
            return await asyncio.to_thread(_read)
        except Exception as exc:
            raise RepositoryError(
                f"Failed to read standardized CSV: {exc}",
                context={"path": path},
            )
