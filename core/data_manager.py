"""
data_manager.py
----------------
Módulo encargado de la lectura, limpieza y preparación de datos tabulares
provenientes de archivos CSV y hojas de cálculo de Microsoft Excel
(.xlsx, .xls, .xlsm).

Es la puerta de entrada de datos para el resto del sistema estadístico
modular. Utiliza Pandas para el manejo de estructuras tabulares y NumPy
para operaciones numéricas vectorizadas durante la limpieza.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd


class UnsupportedFileFormatError(Exception):
    """Se lanza cuando la extensión del archivo no está soportada."""


class EmptyDataError(Exception):
    """Se lanza cuando el archivo se pudo leer pero no contiene datos."""


@dataclass
class DatasetInfo:
    """Resumen estructural de un DataFrame cargado."""
    n_filas: int
    n_columnas: int
    columnas: List[str]
    columnas_numericas: List[str]
    columnas_categoricas: List[str]
    valores_faltantes: Dict[str, int]
    tipos_de_dato: Dict[str, str]
    memoria_kb: float


class DataManager:
    """
    Orquesta la carga y limpieza de archivos CSV / Excel.

    Uso típico
    ----------
    >>> dm = DataManager()
    >>> df = dm.load_file("ventas.xlsx")
    >>> df_limpio = dm.clean_data(df, drop_na=True)
    >>> info = dm.get_summary_info(df_limpio)
    """

    SOPORTADOS_CSV = {".csv"}
    SOPORTADOS_EXCEL = {".xlsx", ".xls", ".xlsm"}

    def __init__(self):
        self.df_original: Optional[pd.DataFrame] = None
        self.df_actual: Optional[pd.DataFrame] = None
        self.ruta_origen: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Carga de archivos
    # ------------------------------------------------------------------ #
    def load_file(self, path: str, **kwargs) -> pd.DataFrame:
        """Detecta la extensión del archivo y delega en el lector adecuado."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No se encontró el archivo: {path}")

        ext = os.path.splitext(path)[1].lower()

        if ext in self.SOPORTADOS_CSV:
            df = self.load_csv(path, **kwargs)
        elif ext in self.SOPORTADOS_EXCEL:
            df = self.load_excel(path, **kwargs)
        else:
            raise UnsupportedFileFormatError(
                f"Extensión '{ext}' no soportada. "
                f"Formatos válidos: {sorted(self.SOPORTADOS_CSV | self.SOPORTADOS_EXCEL)}"
            )

        if df.empty:
            raise EmptyDataError(
                "El archivo se leyó correctamente pero no contiene filas de datos."
            )

        self.ruta_origen = path
        self.df_original = df.copy()
        self.df_actual = df.copy()
        return df

    def load_csv(self, path: str, sep: Optional[str] = None,
                 encoding: str = "utf-8", **kwargs) -> pd.DataFrame:
        """
        Lee un archivo CSV. Si no se especifica separador, se intenta
        inferir automáticamente (sep=None, engine='python').
        """
        try:
            if sep is None:
                df = pd.read_csv(path, sep=None, engine="python",
                                  encoding=encoding, **kwargs)
            else:
                df = pd.read_csv(path, sep=sep, encoding=encoding, **kwargs)
        except UnicodeDecodeError:
            # Reintento con codificación latina, común en datos en español
            df = pd.read_csv(path, sep=sep, encoding="latin-1", **kwargs)
        return df

    def load_excel(self, path: str, sheet_name: Any = 0, **kwargs) -> pd.DataFrame:
        """
        Lee una hoja de un archivo Excel (.xlsx, .xls, .xlsm).
        sheet_name=0 carga la primera hoja; puede pasarse el nombre de la
        hoja, o None para obtener un diccionario {hoja: DataFrame}.
        """
        ext = os.path.splitext(path)[1].lower()
        engine = "openpyxl" if ext in {".xlsx", ".xlsm"} else None  # xlrd para .xls
        df = pd.read_excel(path, sheet_name=sheet_name, engine=engine, **kwargs)
        return df

    def list_excel_sheets(self, path: str) -> List[str]:
        """Devuelve los nombres de las hojas disponibles en un archivo Excel."""
        ext = os.path.splitext(path)[1].lower()
        engine = "openpyxl" if ext in {".xlsx", ".xlsm"} else None
        xls = pd.ExcelFile(path, engine=engine)
        return xls.sheet_names

    # ------------------------------------------------------------------ #
    # Limpieza de datos
    # ------------------------------------------------------------------ #
    def clean_data(
        self,
        df: pd.DataFrame,
        drop_duplicates: bool = True,
        drop_na: bool = False,
        fill_method: Optional[str] = None,  # 'mean' | 'median' | 'mode' | 'zero'
        trim_strings: bool = True,
        drop_empty_columns: bool = True,
    ) -> pd.DataFrame:
        """
        Aplica una rutina estándar de limpieza sobre el DataFrame.

        Parameters
        ----------
        drop_duplicates : elimina filas duplicadas exactas.
        drop_na : si es True elimina filas con cualquier valor nulo.
        fill_method : método de imputación para columnas numéricas
                      ('mean', 'median', 'mode', 'zero'). Ignorado si
                      drop_na=True.
        trim_strings : recorta espacios en blanco en columnas de texto.
        drop_empty_columns : elimina columnas 100% nulas.
        """
        data = df.copy()

        if drop_empty_columns:
            data = data.dropna(axis=1, how="all")

        if trim_strings:
            obj_cols = data.select_dtypes(include=["object"]).columns
            for col in obj_cols:
                data[col] = data[col].astype(str).str.strip()
                data[col] = data[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})

        if drop_duplicates:
            data = data.drop_duplicates()

        if drop_na:
            data = data.dropna()
        elif fill_method is not None:
            num_cols = data.select_dtypes(include=[np.number]).columns
            if fill_method == "mean":
                data[num_cols] = data[num_cols].fillna(data[num_cols].mean())
            elif fill_method == "median":
                data[num_cols] = data[num_cols].fillna(data[num_cols].median())
            elif fill_method == "mode":
                for col in num_cols:
                    moda = data[col].mode()
                    if not moda.empty:
                        data[col] = data[col].fillna(moda.iloc[0])
            elif fill_method == "zero":
                data[num_cols] = data[num_cols].fillna(0)

        data = data.reset_index(drop=True)
        self.df_actual = data
        return data

    # ------------------------------------------------------------------ #
    # Introspección
    # ------------------------------------------------------------------ #
    def detect_numeric_columns(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=[np.number]).columns.tolist()

    def detect_categorical_columns(self, df: pd.DataFrame) -> List[str]:
        return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    def get_summary_info(self, df: pd.DataFrame) -> DatasetInfo:
        return DatasetInfo(
            n_filas=len(df),
            n_columnas=df.shape[1],
            columnas=df.columns.tolist(),
            columnas_numericas=self.detect_numeric_columns(df),
            columnas_categoricas=self.detect_categorical_columns(df),
            valores_faltantes={col: int(df[col].isna().sum()) for col in df.columns},
            tipos_de_dato={col: str(df[col].dtype) for col in df.columns},
            memoria_kb=round(df.memory_usage(deep=True).sum() / 1024, 2),
        )
