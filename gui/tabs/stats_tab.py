"""
stats_tab.py
-------------
Pestaña de estadísticas descriptivas: calcula y muestra estadísticos para
las variables numéricas del dataset activo, junto con histogramas,
boxplots, curvas de densidad (KDE) y violin plots (Matplotlib + Seaborn).
La tabla de estadísticas (la parte superior del panel de resultados)
también se puede exportar a CSV o Excel.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import seaborn as sns

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QTableView,
    QListWidget, QAbstractItemView, QMessageBox, QSplitter, QComboBox,
    QFileDialog
)
from PyQt6.QtCore import Qt

from core.descriptive_stats import DescriptiveStats
from gui.app_state import AppState
from gui.widgets.pandas_model import PandasModel
from gui.widgets.mpl_canvas import MplCanvas


class StatsTab(QWidget):
    """Segunda pestaña: estadística descriptiva y visualización de distribución."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)
        self._ultima_tabla: Optional[pd.DataFrame] = None  # lo último calculado, para poder guardarlo
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- Panel izquierdo: selección de columnas ---
        panel_izq = QWidget()
        v = QVBoxLayout(panel_izq)
        v.addWidget(QLabel("Variables numéricas (selección múltiple):"))
        self.lista_columnas = QListWidget()
        self.lista_columnas.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        v.addWidget(self.lista_columnas)

        self.btn_calcular = QPushButton("📊 Calcular estadísticas")
        self.btn_calcular.clicked.connect(self._on_calcular)
        v.addWidget(self.btn_calcular)

        v.addWidget(QLabel("Variable para gráfico:"))
        self.combo_grafico_var = QComboBox()
        v.addWidget(self.combo_grafico_var)

        self.combo_tipo_grafico = QComboBox()
        self.combo_tipo_grafico.addItems(["Histograma", "Boxplot", "Densidad (KDE)", "Violin"])
        v.addWidget(self.combo_tipo_grafico)

        self.btn_graficar = QPushButton("📈 Graficar")
        self.btn_graficar.clicked.connect(self._on_graficar)
        v.addWidget(self.btn_graficar)
        v.addStretch()

        splitter.addWidget(panel_izq)

        # --- Panel derecho: tabla de resultados + gráfico ---
        panel_der = QWidget()
        v2 = QVBoxLayout(panel_der)

        fila_tabla = QHBoxLayout()
        fila_tabla.addWidget(QLabel("Estadísticas descriptivas:"))
        fila_tabla.addStretch()
        self.btn_guardar_tabla = QPushButton("💾 Guardar tabla…")
        self.btn_guardar_tabla.clicked.connect(self._on_guardar_tabla)
        fila_tabla.addWidget(self.btn_guardar_tabla)
        v2.addLayout(fila_tabla)

        self.tabla_resultados = QTableView()
        self.modelo_resultados = PandasModel()
        self.tabla_resultados.setModel(self.modelo_resultados)
        v2.addWidget(self.tabla_resultados, stretch=1)

        self.canvas = MplCanvas(self, width=6, height=4)
        v2.addWidget(self.canvas, stretch=2)

        splitter.addWidget(panel_der)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter)

    # ------------------------------------------------------------------ #
    def _on_datos_actualizados(self, df) -> None:
        self.lista_columnas.clear()
        self.combo_grafico_var.clear()
        numericas = df.select_dtypes(include="number").columns.tolist()
        self.lista_columnas.addItems(numericas)
        self.combo_grafico_var.addItems(numericas)
        self._ultima_tabla = None
        self.modelo_resultados.set_dataframe(pd.DataFrame())

    def _on_calcular(self) -> None:
        if not self.app_state.has_data():
            QMessageBox.warning(self, "Sin datos", "Primero cargue un archivo en la pestaña 'Datos'.")
            return
        seleccionadas = [item.text() for item in self.lista_columnas.selectedItems()]
        columnas = seleccionadas or None
        tabla = DescriptiveStats.compute_numeric(self.app_state.df, columnas)
        if tabla.empty:
            QMessageBox.information(self, "Sin resultados", "No hay variables numéricas para analizar.")
            return
        tabla_redondeada = tabla.round(4).reset_index()
        self._ultima_tabla = tabla_redondeada
        self.modelo_resultados.set_dataframe(tabla_redondeada)

        self.app_state.log_operacion(
            "Estadística descriptiva", "Calcular estadísticas",
            f"variables={', '.join(columnas) if columnas else 'todas las numéricas'}",
        )

    def _on_guardar_tabla(self) -> None:
        if self._ultima_tabla is None or self._ultima_tabla.empty:
            QMessageBox.warning(
                self, "Nada que guardar",
                "Primero calcule las estadísticas con el botón 'Calcular estadísticas'.",
            )
            return

        ruta, filtro = QFileDialog.getSaveFileName(
            self, "Guardar tabla de estadísticas", "estadisticas_descriptivas.csv",
            "CSV (*.csv);;Excel (*.xlsx)"
        )
        if not ruta:
            return
        try:
            if ruta.lower().endswith(".xlsx") or "Excel" in filtro:
                if not ruta.lower().endswith(".xlsx"):
                    ruta += ".xlsx"
                self._ultima_tabla.to_excel(ruta, index=False, engine="openpyxl")
            else:
                if not ruta.lower().endswith(".csv"):
                    ruta += ".csv"
                self._ultima_tabla.to_csv(ruta, index=False)
        except OSError as e:
            QMessageBox.critical(self, "Error al guardar", f"No se pudo guardar el archivo:\n{e}")
            return

        self.app_state.log_operacion("Estadística descriptiva", "Guardar tabla", ruta)
        QMessageBox.information(self, "Guardado", f"Tabla de estadísticas guardada en:\n{ruta}")

    def _on_graficar(self) -> None:
        if not self.app_state.has_data():
            QMessageBox.warning(self, "Sin datos", "Primero cargue un archivo en la pestaña 'Datos'.")
            return
        var = self.combo_grafico_var.currentText()
        if not var:
            QMessageBox.warning(self, "Seleccione una variable", "Elija una variable numérica para graficar.")
            return

        serie = self.app_state.df[var].dropna()
        tipo = self.combo_tipo_grafico.currentText()

        self.canvas.clear()
        ax = self.canvas.axes
        if tipo == "Histograma":
            sns.histplot(serie, kde=True, ax=ax, color="#4C72B0")
        elif tipo == "Boxplot":
            sns.boxplot(x=serie, ax=ax, color="#55A868")
        elif tipo == "Densidad (KDE)":
            sns.kdeplot(serie, fill=True, ax=ax, color="#C44E52")
        elif tipo == "Violin":
            sns.violinplot(x=serie, ax=ax, color="#8172B2")

        ax.set_title(f"{tipo} — {var}")
        self.canvas.redraw()
        self.app_state.log_operacion("Estadística descriptiva", "Graficar", f"{tipo} de '{var}'")
