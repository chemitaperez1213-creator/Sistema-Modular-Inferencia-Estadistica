"""
data_tab.py
------------
Pestaña de carga de datos: permite importar archivos CSV/Excel, ver una
vista previa tabular completa (todas las filas, no solo una muestra),
aplicar limpieza básica y consultar el resumen estructural del dataset
(filas, columnas, tipos, valores faltantes).
"""

from __future__ import annotations

import pandas as pd

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QTableView,
    QFileDialog, QMessageBox, QGroupBox, QFormLayout, QCheckBox,
    QComboBox, QTextEdit
)

from core.data_manager import DataManager, UnsupportedFileFormatError, EmptyDataError
from gui.app_state import AppState
from gui.widgets.pandas_model import PandasModel


class DataTab(QWidget):
    """Primera pestaña: importación de archivos y limpieza de datos."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.data_manager = DataManager()
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # --- Barra superior: carga de archivo ---
        barra = QHBoxLayout()
        self.btn_abrir = QPushButton("📂 Abrir archivo (CSV / Excel)")
        self.btn_abrir.clicked.connect(self._on_abrir_archivo)
        self.lbl_archivo = QLabel("Ningún archivo cargado.")
        barra.addWidget(self.btn_abrir)
        barra.addWidget(self.lbl_archivo, stretch=1)
        layout.addLayout(barra)

        # --- Opciones de limpieza ---
        grupo_limpieza = QGroupBox("Limpieza de datos")
        form = QFormLayout()
        self.chk_duplicados = QCheckBox("Eliminar filas duplicadas")
        self.chk_duplicados.setChecked(True)
        self.chk_na = QCheckBox("Eliminar filas con valores nulos")
        self.combo_imputacion = QComboBox()
        self.combo_imputacion.addItems(["Sin imputar", "Media", "Mediana", "Moda", "Cero"])
        self.btn_limpiar = QPushButton("🧹 Aplicar limpieza")
        self.btn_limpiar.clicked.connect(self._on_aplicar_limpieza)

        form.addRow(self.chk_duplicados)
        form.addRow(self.chk_na)
        form.addRow("Imputación numérica:", self.combo_imputacion)
        form.addRow(self.btn_limpiar)
        grupo_limpieza.setLayout(form)
        layout.addWidget(grupo_limpieza)

        # --- Vista previa ---
        self.lbl_vista_previa = QLabel("Vista previa de los datos (todos los registros):")
        layout.addWidget(self.lbl_vista_previa)
        self.tabla = QTableView()
        self.modelo = PandasModel()
        self.tabla.setModel(self.modelo)
        layout.addWidget(self.tabla, stretch=1)

        # --- Resumen ---
        layout.addWidget(QLabel("Resumen del dataset:"))
        self.txt_resumen = QTextEdit()
        self.txt_resumen.setReadOnly(True)
        self.txt_resumen.setMaximumHeight(140)
        layout.addWidget(self.txt_resumen)

    # ------------------------------------------------------------------ #
    def _on_abrir_archivo(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo de datos", "",
            "Archivos soportados (*.csv *.xlsx *.xls *.xlsm);;"
            "CSV (*.csv);;Excel (*.xlsx *.xls *.xlsm)"
        )
        if not ruta:
            return
        try:
            df = self.data_manager.load_file(ruta)
        except (UnsupportedFileFormatError, EmptyDataError, FileNotFoundError) as e:
            QMessageBox.critical(self, "Error al cargar archivo", str(e))
            return
        except Exception as e:  # errores de parsing inesperados
            QMessageBox.critical(self, "Error inesperado", f"No se pudo leer el archivo:\n{e}")
            return

        self.lbl_archivo.setText(ruta)
        self.app_state.set_data(df, ruta)
        self._actualizar_vista(df)
        self.app_state.log_operacion(
            "Datos", "Cargar archivo",
            f"{ruta}  →  {df.shape[0]} filas × {df.shape[1]} columnas",
        )

    def _on_aplicar_limpieza(self) -> None:
        if not self.app_state.has_data():
            QMessageBox.warning(self, "Sin datos", "Primero cargue un archivo.")
            return

        # Se vacía la vista previa antes de mostrar el resultado de la
        # limpieza, de modo que los datos que se ven en pantalla siempre
        # correspondan exactamente al dataset ya limpio, nunca a una mezcla
        # visual con el estado anterior.
        self.modelo.set_dataframe(pd.DataFrame())

        metodo_map = {
            "Sin imputar": None, "Media": "mean", "Mediana": "median",
            "Moda": "mode", "Cero": "zero",
        }
        filas_antes = len(self.app_state.df)
        opcion_imputacion = self.combo_imputacion.currentText()
        df_limpio = self.data_manager.clean_data(
            self.app_state.df,
            drop_duplicates=self.chk_duplicados.isChecked(),
            drop_na=self.chk_na.isChecked(),
            fill_method=metodo_map[opcion_imputacion],
        )
        self.app_state.set_data(df_limpio, self.app_state.ruta)
        self._actualizar_vista(df_limpio)

        self.app_state.log_operacion(
            "Datos", "Aplicar limpieza",
            f"duplicados={'sí' if self.chk_duplicados.isChecked() else 'no'}, "
            f"nulos={'eliminados' if self.chk_na.isChecked() else 'conservados'}, "
            f"imputación={opcion_imputacion}  →  {filas_antes} → {len(df_limpio)} filas",
        )

    def _actualizar_vista(self, df: pd.DataFrame) -> None:
        self.modelo.set_dataframe(df)
        self.lbl_vista_previa.setText(
            f"Vista previa de los datos (todos los registros — {len(df)} filas):"
        )
        info = self.data_manager.get_summary_info(df)
        resumen = (
            f"Filas: {info.n_filas}   Columnas: {info.n_columnas}   "
            f"Memoria: {info.memoria_kb} KB\n"
            f"Numéricas ({len(info.columnas_numericas)}): "
            f"{', '.join(info.columnas_numericas) or '—'}\n"
            f"Categóricas ({len(info.columnas_categoricas)}): "
            f"{', '.join(info.columnas_categoricas) or '—'}\n"
            f"Valores faltantes totales: {sum(info.valores_faltantes.values())}"
        )
        self.txt_resumen.setPlainText(resumen)
