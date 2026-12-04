"""
descriptive_stats.py
---------------------
Cálculo de estadísticas descriptivas para variables numéricas y
categóricas de un DataFrame de Pandas.
"""

from __future__ import annotations

from typing import List, Optional, Dict

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


class DescriptiveStats:
    """Calcula estadísticos descriptivos sobre un DataFrame de Pandas."""

    @staticmethod
    def compute_numeric(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calcula, por cada variable numérica: n, media, mediana, moda,
        desviación estándar, varianza, mínimo, máximo, rango, cuartiles
        (Q1, Q3), rango intercuartílico, coeficiente de variación,
        asimetría (skewness) y curtosis.
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        resultados: Dict[str, dict] = {}
        for col in columns:
            serie = df[col].dropna().astype(float)
            if serie.empty:
                continue

            q1, q3 = np.percentile(serie, [25, 75])
            moda = serie.mode()
            desviacion = serie.std(ddof=1) if len(serie) > 1 else 0.0
            media = serie.mean()

            resultados[col] = {
                "n": int(serie.count()),
                "media": media,
                "mediana": serie.median(),
                "moda": float(moda.iloc[0]) if not moda.empty else np.nan,
                "desv_estandar": desviacion,
                "varianza": serie.var(ddof=1) if len(serie) > 1 else 0.0,
                "minimo": serie.min(),
                "maximo": serie.max(),
                "rango": serie.max() - serie.min(),
                "Q1": q1,
                "Q3": q3,
                "IQR": q3 - q1,
                "coef_variacion_%": (desviacion / media * 100) if media != 0 else np.nan,
                "asimetria": float(sp_stats.skew(serie)),
                "curtosis": float(sp_stats.kurtosis(serie)),
            }

        tabla = pd.DataFrame(resultados).T
        tabla.index.name = "variable"
        return tabla

    @staticmethod
    def compute_categorical(df: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Genera tablas de frecuencia (absoluta, relativa y porcentual) para
        columnas categóricas.
        """
        if columns is None:
            columns = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        tablas = {}
        for col in columns:
            conteo = df[col].value_counts(dropna=False)
            relativa = df[col].value_counts(normalize=True, dropna=False)
            tabla = pd.DataFrame({
                "frecuencia": conteo,
                "frecuencia_relativa": relativa,
                "porcentaje": (relativa * 100).round(2),
            })
            tablas[col] = tabla
        return tablas

    @staticmethod
    def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
        """Matriz de correlación entre variables numéricas."""
        numeric_df = df.select_dtypes(include=[np.number])
        return numeric_df.corr(method=method)
