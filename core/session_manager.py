"""
session_manager.py
--------------------
Guardado y carga de "sesiones" de trabajo: el DataFrame activo (ya con
cualquier limpieza aplicada) más el historial de operaciones realizadas
en el sistema (cargas, limpiezas, cálculos estadísticos, muestreos,
cálculos de distribuciones, simulaciones del TLC), en un único archivo
JSON. Permite cerrar la aplicación y retomar el trabajo más tarde con
todo el registro de lo que se hizo con los datos.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd


class SessionError(Exception):
    """Errores al guardar o cargar una sesión."""


@dataclass
class Sesion:
    version: int
    guardado_en: str
    ruta_origen: Optional[str]
    dataframe: pd.DataFrame
    historial: List[Dict[str, Any]] = field(default_factory=list)


def guardar_sesion(path: str, df: pd.DataFrame, historial: List[Dict[str, Any]],
                    ruta_origen: Optional[str] = None) -> None:
    """Serializa el estado actual (datos + historial de operaciones) a un archivo .json."""
    if df is None:
        raise SessionError("No hay datos cargados; no hay nada que guardar todavía.")

    contenido = {
        "version": 1,
        "guardado_en": datetime.now().isoformat(timespec="seconds"),
        "ruta_origen": ruta_origen,
        "columnas": df.columns.tolist(),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "dataframe": df.to_dict(orient="records"),
        "historial": historial,
    }
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(contenido, f, ensure_ascii=False, indent=2, default=str)
    except OSError as e:
        raise SessionError(f"No se pudo guardar la sesión en '{path}': {e}") from e


def cargar_sesion(path: str) -> Sesion:
    """Lee un archivo de sesión .json y reconstruye el DataFrame y el historial."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            contenido = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise SessionError(f"No se pudo leer la sesión desde '{path}': {e}") from e

    if "dataframe" not in contenido or "historial" not in contenido:
        raise SessionError("El archivo no tiene el formato esperado de una sesión de este sistema.")

    df = pd.DataFrame(contenido["dataframe"])

    # Restaurar tipos de dato originales cuando sea posible (JSON no distingue
    # int/float/fecha; todo llega como texto o número genérico).
    for col, tipo in contenido.get("dtypes", {}).items():
        if col not in df.columns:
            continue
        try:
            if tipo.startswith("int") or tipo.startswith("float"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            elif tipo.startswith("datetime"):
                df[col] = pd.to_datetime(df[col], errors="coerce")
        except Exception:
            pass  # si no se puede convertir, se conserva la columna tal cual

    return Sesion(
        version=contenido.get("version", 1),
        guardado_en=contenido.get("guardado_en", ""),
        ruta_origen=contenido.get("ruta_origen"),
        dataframe=df,
        historial=contenido.get("historial", []),
    )
