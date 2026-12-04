"""
clt_tab.py
-----------
Pestaña del Teorema del Límite Central: genera una población sintética (o
usa una columna real de los datos cargados), simula el muestreo repetido
y compara la distribución muestral resultante contra la normalidad
teórica esperada.
"""

from __future__ import annotations

import numpy as np
import seaborn as sns
from scipy import stats as sp_stats

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QPushButton, QComboBox,
    QSpinBox, QSplitter, QGroupBox, QTextEdit
)
from PyQt6.QtCore import Qt

from core.clt_simulation import CLTSimulator
from gui.app_state import AppState
from gui.widgets.mpl_canvas import MplCanvas


class CLTTab(QWidget):
    """Quinta pestaña: simulación y verificación del Teorema del Límite Central."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.datos_actualizados.connect(self._on_datos_actualizados)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        panel = QWidget()
        v = QVBoxLayout(panel)

        grupo_pob = QGroupBox("Población")
        form = QFormLayout()
        self.combo_origen = QComboBox()
        self.combo_origen.addItems([
            "Sintética: Uniforme", "Sintética: Exponencial",
            "Sintética: Binomial", "Sintética: Log-normal (sesgada)",
            "Columna real de mis datos",
        ])
        self.combo_origen.currentIndexChanged.connect(self._on_origen_cambiado)
        form.addRow("Origen:", self.combo_origen)

        self.combo_columna_real = QComboBox()
        self.combo_columna_real.setEnabled(False)
        form.addRow("Columna:", self.combo_columna_real)

        self.spin_tam_poblacion = QSpinBox()
        self.spin_tam_poblacion.setRange(1000, 1_000_000)
        self.spin_tam_poblacion.setValue(50_000)
        self.spin_tam_poblacion.setSingleStep(1000)
        form.addRow("Tamaño de población sintética:", self.spin_tam_poblacion)
        grupo_pob.setLayout(form)
        v.addWidget(grupo_pob)

        grupo_sim = QGroupBox("Simulación")
        form2 = QFormLayout()
        self.spin_tam_muestra = QSpinBox()
        self.spin_tam_muestra.setRange(2, 10000)
        self.spin_tam_muestra.setValue(30)
        form2.addRow("Tamaño de cada muestra (n):", self.spin_tam_muestra)

        self.spin_num_muestras = QSpinBox()
        self.spin_num_muestras.setRange(10, 100_000)
        self.spin_num_muestras.setValue(2000)
        form2.addRow("N° de muestras a extraer:", self.spin_num_muestras)

        self.combo_estadistico = QComboBox()
        self.combo_estadistico.addItems(["media", "suma", "proporcion"])
        form2.addRow("Estadístico:", self.combo_estadistico)
        grupo_sim.setLayout(form2)
        v.addWidget(grupo_sim)

        self.btn_simular = QPushButton("🎲 Simular Teorema del Límite Central")
        self.btn_simular.clicked.connect(self._on_simular)
        v.addWidget(self.btn_simular)
        v.addStretch()
        splitter.addWidget(panel)

        panel_der = QWidget()
        v2 = QVBoxLayout(panel_der)
        self.txt_resultado = QTextEdit()
        self.txt_resultado.setReadOnly(True)
        self.txt_resultado.setMaximumHeight(140)
        v2.addWidget(self.txt_resultado)
        self.canvas = MplCanvas(self, width=7, height=5)
        v2.addWidget(self.canvas, stretch=1)
        splitter.addWidget(panel_der)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

    def _on_datos_actualizados(self, df) -> None:
        self.combo_columna_real.clear()
        numericas = df.select_dtypes(include="number").columns.tolist()
        self.combo_columna_real.addItems(numericas)

    def _on_origen_cambiado(self, idx) -> None:
        es_real = self.combo_origen.currentText() == "Columna real de mis datos"
        self.combo_columna_real.setEnabled(es_real)
        self.spin_tam_poblacion.setEnabled(not es_real)

    def _obtener_poblacion(self) -> np.ndarray:
        origen = self.combo_origen.currentText()
        tam = self.spin_tam_poblacion.value()

        if origen == "Sintética: Uniforme":
            return CLTSimulator.generate_population("uniforme", size=tam, low=0, high=10, random_state=1)
        elif origen == "Sintética: Exponencial":
            return CLTSimulator.generate_population("exponencial", size=tam, scale=2.0, random_state=1)
        elif origen == "Sintética: Binomial":
            return CLTSimulator.generate_population("binomial", size=tam, n=10, p=0.3, random_state=1)
        elif origen == "Sintética: Log-normal (sesgada)":
            return CLTSimulator.generate_population("sesgada", size=tam, sigma=0.8, random_state=1)
        else:
            if not self.app_state.has_data():
                raise ValueError("No hay datos cargados. Use la pestaña 'Datos' primero.")
            col = self.combo_columna_real.currentText()
            if not col:
                raise ValueError("Seleccione una columna numérica.")
            return CLTSimulator.from_data(self.app_state.df[col].dropna().values)

    def _on_simular(self) -> None:
        try:
            poblacion = self._obtener_poblacion()
        except ValueError as e:
            self.txt_resultado.setPlainText(str(e))
            return

        resultado = CLTSimulator.simulate(
            poblacion,
            sample_size=self.spin_tam_muestra.value(),
            n_samples=self.spin_num_muestras.value(),
            statistic=self.combo_estadistico.currentText(),
            random_state=7,
        )

        self.txt_resultado.setPlainText(
            f"Media poblacional: {resultado.media_poblacional:.4f}   "
            f"Desv. poblacional: {resultado.desv_poblacional:.4f}\n"
            f"Media muestral — teórica: {resultado.media_muestral_teorica:.4f}   "
            f"empírica: {resultado.media_muestral_empirica:.4f}\n"
            f"Error estándar — teórico: {resultado.error_estandar_teorico:.4f}   "
            f"empírico: {resultado.error_estandar_empirico:.4f}\n"
            f"Prueba de normalidad (Shapiro-Wilk): estadístico={resultado.shapiro_stat:.4f}, "
            f"p-valor={resultado.shapiro_p:.4f} "
            f"({'compatible con normalidad' if resultado.shapiro_p > 0.05 else 'se aparta de la normalidad'})"
        )

        self._graficar(resultado)

        self.app_state.log_operacion(
            "Teorema del Límite Central", "Simular",
            f"origen={self.combo_origen.currentText()}, "
            f"n={self.spin_tam_muestra.value()}, num_muestras={self.spin_num_muestras.value()}, "
            f"estadístico={self.combo_estadistico.currentText()}, "
            f"shapiro_p={resultado.shapiro_p:.4f}",
        )

    def _graficar(self, resultado) -> None:
        self.canvas.figure.clear()
        ax1 = self.canvas.figure.add_subplot(211)
        ax2 = self.canvas.figure.add_subplot(212)

        poblacion = resultado.poblacion
        if len(poblacion) > 20000:
            poblacion = np.random.default_rng(0).choice(poblacion, 20000, replace=False)

        sns.histplot(poblacion, kde=False, ax=ax1, color="#8172B2", stat="density")
        ax1.set_title("Distribución de la población (no necesariamente normal)")

        sns.histplot(resultado.muestras_estadistico, kde=True, ax=ax2, color="#4C72B0", stat="density")
        xs = np.linspace(
            resultado.muestras_estadistico.min(), resultado.muestras_estadistico.max(), 200
        )
        ys = sp_stats.norm.pdf(xs, resultado.media_muestral_empirica, resultado.error_estandar_empirico)
        ax2.plot(xs, ys, color="#C44E52", linewidth=2, label="Normal teórica ajustada")
        ax2.legend()
        ax2.set_title("Distribución muestral del estadístico (efecto del TLC)")

        self.canvas.axes = ax2
        self.canvas.redraw()
