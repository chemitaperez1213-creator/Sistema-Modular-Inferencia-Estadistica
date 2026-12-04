"""
sampling_tab.py
-----------------
Pestaña de muestreo: permite ejecutar los distintos métodos de muestreo
probabilístico (aleatorio simple, sistemático, estratificado,
conglomerados) y no probabilístico (conveniencia, cuotas) sobre el
dataset activo, con visualización comparativa población vs. muestra.

Además del tamaño de cada muestra, se puede indicar cuántas muestras
independientes generar (réplicas), útil para observar la variabilidad
del muestreo repitiendo el mismo procedimiento varias veces.
"""

from __future__ import annotations

import numpy as np
import seaborn as sns

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QPushButton, QLabel,
    QTableView, QComboBox, QSpinBox, QMessageBox, QSplitter, QGroupBox, QCheckBox,
    QApplication,
)
from PyQt6.QtCore import Qt

from core.sampling import SamplingEngine, SamplingError, MAX_TAMANO_MUESTRA, MAX_FILAS_TOTALES
from gui.app_state import AppState
from gui.widgets.pandas_model import PandasModel
from gui.widgets.mpl_canvas import MplCanvas


class SamplingTab(QWidget):
    """Tercera pestaña: ejecución y visualización de métodos de muestreo."""

    METODOS = [
        "Aleatorio simple (probabilístico)",
        "Sistemático (probabilístico)",
        "Estratificado (probabilístico)",
        "Conglomerados (probabilístico)",
        "Conveniencia (no probabilístico)",
        "Cuotas (no probabilístico)",
    ]

    # Texto del combo -> clave interna que espera SamplingEngine.generar_multiples_muestras
    CLAVE_METODO = {
        "Aleatorio simple (probabilístico)": "aleatorio_simple",
        "Sistemático (probabilístico)": "sistematico",
        "Estratificado (probabilístico)": "estratificado",
        "Conglomerados (probabilístico)": "conglomerados",
        "Conveniencia (no probabilístico)": "conveniencia",
        "Cuotas (no probabilístico)": "cuotas",
    }

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---------- Panel de configuración ----------
        panel = QWidget()
        v = QVBoxLayout(panel)

        v.addWidget(QLabel("Método de muestreo:"))
        self.combo_metodo = QComboBox()
        self.combo_metodo.addItems(self.METODOS)
        self.combo_metodo.currentIndexChanged.connect(self._on_metodo_cambiado)
        v.addWidget(self.combo_metodo)

        grupo_comunes = QGroupBox("Parámetros generales")
        form = QFormLayout()
        self.spin_n = QSpinBox()
        self.spin_n.setRange(1, MAX_TAMANO_MUESTRA)
        self.spin_n.setGroupSeparatorShown(True)
        self.spin_n.setValue(30)
        form.addRow("Tamaño de cada muestra (n):", self.spin_n)

        self.chk_expandir = QCheckBox("Expandir muestra (permitir n mayor que la población)")
        self.chk_expandir.setToolTip(
            f"Permite que n llegue hasta {MAX_TAMANO_MUESTRA:,} aunque la población tenga menos filas. "
            "Los elementos se vuelven a seleccionar con reemplazo (aleatorio, estratificado y cuotas), "
            "o recorriendo la población de forma repetida (sistemático y conveniencia). "
            "Es lo que se usa para remuestreo (bootstrap) y simulaciones grandes."
        )
        form.addRow(self.chk_expandir)

        self.spin_num_muestras = QSpinBox()
        self.spin_num_muestras.setRange(1, 1_000_000)
        self.spin_num_muestras.setGroupSeparatorShown(True)
        self.spin_num_muestras.setValue(1)
        self.spin_num_muestras.setToolTip(
            "Cuántas muestras independientes generar con el mismo método y "
            "parámetros (útil para ver la variabilidad del muestreo)."
        )
        form.addRow("N° de muestras a generar:", self.spin_num_muestras)
        grupo_comunes.setLayout(form)
        v.addWidget(grupo_comunes)

        grupo_col = QGroupBox("Columna de agrupación (estrato / conglomerado / cuota)")
        form2 = QFormLayout()
        self.combo_columna_grupo = QComboBox()
        form2.addRow("Columna:", self.combo_columna_grupo)
        self.combo_asignacion = QComboBox()
        self.combo_asignacion.addItems(["Proporcional", "Igualitaria"])
        form2.addRow("Asignación (estratificado):", self.combo_asignacion)
        self.spin_n_conglomerados = QSpinBox()
        self.spin_n_conglomerados.setRange(1, 1000)
        self.spin_n_conglomerados.setValue(2)
        form2.addRow("N° de conglomerados a elegir:", self.spin_n_conglomerados)
        grupo_col.setLayout(form2)
        v.addWidget(grupo_col)

        self.btn_ejecutar = QPushButton("🎯 Ejecutar muestreo")
        self.btn_ejecutar.clicked.connect(self._on_ejecutar)
        v.addWidget(self.btn_ejecutar)
        v.addStretch()

        splitter.addWidget(panel)

        # ---------- Panel de resultados ----------
        panel_res = QWidget()
        v2 = QVBoxLayout(panel_res)
        self.lbl_info_muestra = QLabel("—")
        v2.addWidget(self.lbl_info_muestra)

        v2.addWidget(QLabel("Muestra(s) obtenida(s) — la columna 'muestra_n' identifica cada réplica:"))
        self.tabla_muestra = QTableView()
        self.modelo_muestra = PandasModel()
        self.tabla_muestra.setModel(self.modelo_muestra)
        v2.addWidget(self.tabla_muestra, stretch=1)

        self.canvas = MplCanvas(self, width=6, height=3.5)
        v2.addWidget(self.canvas, stretch=1)

        splitter.addWidget(panel_res)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        self._on_metodo_cambiado(0)

    # ------------------------------------------------------------------ #
    def _on_datos_actualizados(self, df) -> None:
        self.combo_columna_grupo.clear()
        categoricas = df.select_dtypes(include=["object", "category"]).columns.tolist()
        self.combo_columna_grupo.addItems(categoricas)

    def _on_metodo_cambiado(self, idx) -> None:
        metodo = self.combo_metodo.currentText()
        requiere_grupo = any(k in metodo for k in ["Estratificado", "Conglomerados", "Cuotas"])
        self.combo_columna_grupo.setEnabled(requiere_grupo)
        self.combo_asignacion.setEnabled("Estratificado" in metodo)
        self.spin_n_conglomerados.setEnabled("Conglomerados" in metodo)
        self.spin_n.setEnabled("Conglomerados" not in metodo)

    def _on_ejecutar(self) -> None:
        if not self.app_state.has_data():
            QMessageBox.warning(self, "Sin datos", "Primero cargue un archivo en la pestaña 'Datos'.")
            return

        df = self.app_state.df
        metodo_texto = self.combo_metodo.currentText()
        metodo_clave = self.CLAVE_METODO[metodo_texto]
        n = self.spin_n.value()
        num_muestras = self.spin_num_muestras.value()
        columna_grupo = self.combo_columna_grupo.currentText()

        kwargs = {}
        try:
            expandir = self.chk_expandir.isChecked() and metodo_clave != "conglomerados"
            if not expandir and metodo_clave in ("aleatorio_simple", "sistematico", "conveniencia") and n > len(df):
                raise SamplingError(
                    f"n={n:,} es mayor que la población ({len(df):,} filas). "
                    "Active «Expandir muestra» para generar una muestra más grande."
                )
            if metodo_clave == "aleatorio_simple":
                kwargs.update(n=n, replace=expandir and n > len(df))
            elif metodo_clave in ("sistematico", "conveniencia"):
                kwargs.update(n=n, expandir=expandir)
            elif metodo_clave == "estratificado":
                if not columna_grupo:
                    raise SamplingError("Seleccione una columna categórica como estrato.")
                asignacion = "proportional" if self.combo_asignacion.currentText() == "Proporcional" else "equal"
                kwargs.update(strata_column=columna_grupo, n=n, allocation=asignacion, expandir=expandir)
            elif metodo_clave == "conglomerados":
                if not columna_grupo:
                    raise SamplingError("Seleccione una columna categórica como conglomerado.")
                kwargs.update(cluster_column=columna_grupo, n_clusters=self.spin_n_conglomerados.value())
            elif metodo_clave == "cuotas":
                if not columna_grupo:
                    raise SamplingError("Seleccione una columna categórica para definir cuotas.")
                categorias = df[columna_grupo].dropna().unique()
                cantidad_por_categoria = max(1, n // max(1, len(categorias)))
                kwargs.update(
                    quota_column=columna_grupo,
                    quotas={cat: cantidad_por_categoria for cat in categorias},
                    expandir=expandir,
                )

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                muestra_total = SamplingEngine.generar_multiples_muestras(
                    metodo_clave, df, num_muestras, base_random_state=42, **kwargs
                )
            finally:
                QApplication.restoreOverrideCursor()
        except SamplingError as e:
            QMessageBox.critical(self, "Error de muestreo", str(e))
            return

        self.modelo_muestra.set_dataframe(muestra_total)
        tamano_por_muestra = len(muestra_total) // num_muestras if num_muestras else len(muestra_total)
        self.lbl_info_muestra.setText(
            f"Población: {len(df):,}   |   Muestras generadas: {num_muestras} × ~{tamano_por_muestra:,} filas "
            f"= {len(muestra_total):,} filas totales   |   Método: {metodo_texto}"
            + ("   |   ⤢ expandida" if self.chk_expandir.isChecked() and n > len(df) else "")
        )
        columna_para_grafico = columna_grupo if self.combo_columna_grupo.isEnabled() else None
        self._graficar_comparacion(df, muestra_total, columna_para_grafico)

        self.app_state.log_operacion(
            "Muestreo", metodo_texto,
            f"n={n}, num_muestras={num_muestras}"
            + (", expandida" if self.chk_expandir.isChecked() and n > len(df) else "")
            + (f", columna={columna_grupo}" if columna_grupo and self.combo_columna_grupo.isEnabled() else ""),
        )

    def _graficar_comparacion(self, df, muestra, columna_grupo) -> None:
        self.canvas.clear()
        ax = self.canvas.axes
        if columna_grupo:
            pob_counts = df[columna_grupo].value_counts(normalize=True).sort_index()
            mue_counts = None
            if columna_grupo in muestra.columns:
                mue_counts = muestra[columna_grupo].value_counts(normalize=True).sort_index()

            ancho = 0.35
            x = np.arange(len(pob_counts))
            ax.bar(x - ancho / 2, pob_counts.values, ancho, label="Población", color="#4C72B0")
            if mue_counts is not None:
                mue_counts = mue_counts.reindex(pob_counts.index, fill_value=0)
                ax.bar(x + ancho / 2, mue_counts.values, ancho, label="Muestra(s)", color="#DD8452")
            ax.set_xticks(x)
            ax.set_xticklabels(pob_counts.index, rotation=30, ha="right")
            ax.set_ylabel("Proporción")
            ax.legend()
            ax.set_title(f"Distribución por '{columna_grupo}': población vs. muestra(s)")
        else:
            numericas = df.select_dtypes(include="number").columns
            if len(numericas) > 0:
                col = numericas[0]
                sns.kdeplot(df[col].dropna(), ax=ax, label="Población", color="#4C72B0", fill=True, alpha=0.3)
                if col in muestra.columns:
                    serie_m = muestra[col].dropna()
                    if len(serie_m) > 50_000:      # el KDE de 1,000,000 de puntos sería muy lento
                        serie_m = serie_m.sample(50_000, random_state=0)
                    sns.kdeplot(serie_m, ax=ax, label="Muestra(s)", color="#DD8452", fill=True, alpha=0.3)
                ax.set_title(f"Distribución de '{col}': población vs. muestra(s)")
                ax.legend()
        self.canvas.redraw()
