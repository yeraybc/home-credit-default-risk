"""src.features: limpieza, agregación por cliente, Information Value, selección y pipeline."""

from src.features.eval import EvaluadorSenal
from src.features.selection import obtener_categorias, recomendar_codificacion

__all__: list[str] = ["obtener_categorias", "recomendar_codificacion", "EvaluadorSenal"]
