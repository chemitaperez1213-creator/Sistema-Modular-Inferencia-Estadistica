"""
pandas_model.py
-----------------
Modelo de tabla (QAbstractTableModel) que permite mostrar un DataFrame de
Pandas directamente en un QTableView de PyQt6.
"""

from __future__ import annotations

import pandas as pd
from PyQt6.QtCore import Qt, QAbstractTableModel, QModelIndex


class PandasModel(QAbstractTableModel):
    """Adaptador de sólo lectura entre un DataFrame y un QTableView."""

    def __init__(self, df: pd.DataFrame = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    def set_dataframe(self, df: pd.DataFrame) -> None:
        self.beginResetModel()
        self._df = df
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return len(self._df.index)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self._df.columns)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            valor = self._df.iat[index.row(), index.column()]
            if pd.isna(valor):
                return ""
            if isinstance(valor, float):
                return f"{valor:.4f}"
            return str(valor)
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return str(self._df.columns[section])
        return str(self._df.index[section])
