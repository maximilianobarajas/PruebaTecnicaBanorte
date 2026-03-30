from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class RawTransaction:
    id_transaccion: str
    descripcion_original: str
    monto: float
    canal: str
    pais: str
    fecha: datetime


@dataclass(frozen=True)
class StandardizedTransaction:
    id_transaccion: str
    descripcion_original: str
    monto: float
    canal: str
    pais: str
    fecha: datetime
    merchant_estandarizado: str
    categoria: str
    confidence: float
    explicacion_corta: str
    from_cache: bool = False

    def to_dict(self) -> dict:
        return {
            "id_transaccion": self.id_transaccion,
            "descripcion_original": self.descripcion_original,
            "monto": self.monto,
            "canal": self.canal,
            "pais": self.pais,
            "fecha": self.fecha.isoformat(),
            "merchant_estandarizado": self.merchant_estandarizado,
            "categoria": self.categoria,
            "confidence": self.confidence,
            "explicacion_corta": self.explicacion_corta,
        }


VALID_CATEGORIES = frozenset({
    "Alimentacion",
    "Transporte",
    "Retail",
    "Servicios",
    "Entretenimiento",
    "Salud",
    "Viajes",
    "Transferencias",
    "Combustible",
    "Otros",
})
